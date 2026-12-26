use tract_nnef::internal::*;
use tract_nnef::tract_ndarray::{Array4, ArrayView4, Ix4, s};

mod attend;

pub use attend::Number;
use attend::{Head, Sight, attend};

/// Queries that follow each other, and what they read: arrays as
/// [`FlashSdpaOp::flash_attention_gqa`] takes them.
pub struct Part<'a, T> {
    pub queries: usize,
    pub keys: ArrayView4<'a, T>,
    pub values: ArrayView4<'a, T>,
    pub mask: Option<ArrayView4<'a, f32>>,
}

/// Tract operator wrapper.
#[derive(Clone, Debug, PartialEq)]
pub struct FlashSdpaOp {
    pub causal: bool,
    pub scale: Option<f32>,
}
impl Eq for FlashSdpaOp {}

impl Op for FlashSdpaOp {
    fn name(&self) -> StaticName {
        "FlashSDPA".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("causal={}, scale={:?}", self.causal, self.scale)])
    }

    op_as_typed_op!();
}

impl TypedOp for FlashSdpaOp {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let (q, k, v, opt_m) = match inputs.len() {
            3 => (inputs[0], inputs[1], inputs[2], None),
            4 => (inputs[0], inputs[1], inputs[2], Some(inputs[3])),
            _ => bail!("FlashSDPA expects 3 or 4 inputs (Q,K,V, optional mask), got {inputs:?}"),
        };

        // dtype checks
        ensure!(q.datum_type.is_float(), "Q must be floating point");
        ensure!(k.datum_type.is_float(), "K must be floating point");
        ensure!(v.datum_type.is_float(), "V must be floating point");
        if let Some(m) = opt_m {
            ensure!(m.datum_type.is_float(), "Mask must be floating point");
        }

        // rank checks
        ensure!(
            q.rank() == k.rank()
                && q.rank() == v.rank()
                && opt_m.as_ref().is_none_or(|m| m.rank() == q.rank()),
            "Q, K, V, mask must have the same rank, found {}, {}, {}, {:?} resp.",
            q.rank(),
            k.rank(),
            v.rank(),
            opt_m.as_ref().map(|m| m.rank().to_string())
        );
        ensure!(
            q.rank() == 3 || q.rank() == 4,
            "Inputs must be of rank 3 or 4, found {}",
            q.rank()
        );

        let one = 1.to_dim();

        let ((bq, hq, _tq, dq), (bk, hkv, tk, dk), (bv, hkv2, tk2, dv)) = if q.rank() == 4 {
            (
                (&q.shape[0], &q.shape[1], &q.shape[2], &q.shape[3]),
                (&k.shape[0], &k.shape[1], &k.shape[2], &k.shape[3]),
                (&v.shape[0], &v.shape[1], &v.shape[2], &v.shape[3]),
            )
        } else {
            (
                (&q.shape[0], &one, &q.shape[1], &q.shape[2]),
                (&k.shape[0], &one, &k.shape[1], &k.shape[2]),
                (&v.shape[0], &one, &v.shape[1], &v.shape[2]),
            )
        };

        ensure!(bq == bk && bq == bv, "Batch dims must match for Q/K/V");
        ensure!(hkv == hkv2, "K/V head counts must match");
        ensure!(tk == tk2, "K/V lengths must match");
        ensure!(dq == dk && dq == dv, "Head dims (D) must match across Q/K/V");

        // If heads are fully known, check GQA divisibility (best-effort).
        if let (Ok(hq), Ok(hkv)) = (hq.to_usize(), hkv.to_usize()) {
            ensure!(hq % hkv == 0, "num_q_heads must be a multiple of num_kv_heads for GQA");
        }

        // Output has same shape and dtype as Q.
        Ok(tvec!(q.without_value()))
    }

    as_op!();
}

impl EvalOp for FlashSdpaOp {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        ensure!(inputs.len() == 3 || inputs.len() == 4);
        let [q, k, v] = &inputs[0..3] else {
            bail!("Expects 3 or 4 inptus (Q, K, V, optional mask)")
        };

        let input_dt = q.datum_type();

        let (q, k, v) = (q.cast_to::<f32>()?, k.cast_to::<f32>()?, v.cast_to::<f32>()?);
        let mut q = q.to_plain_array_view::<f32>()?;
        let mut k = k.to_plain_array_view::<f32>()?;
        let mut v = v.to_plain_array_view::<f32>()?;

        let is_3d_case = q.ndim() == 3;

        if is_3d_case {
            q.insert_axis_inplace(tract_ndarray::Axis(1));
            k.insert_axis_inplace(tract_ndarray::Axis(1));
            v.insert_axis_inplace(tract_ndarray::Axis(1));
        }

        let (q, k, v) = (
            q.into_dimensionality::<Ix4>()?,
            k.into_dimensionality::<Ix4>()?,
            v.into_dimensionality::<Ix4>()?,
        );

        let (batch_size, num_q_heads, query_len, head_dim) =
            (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
        let (bk, num_kv_heads, kv_len, hd_k) =
            (k.shape()[0], k.shape()[1], k.shape()[2], k.shape()[3]);

        ensure!(batch_size == bk, "Batch mismatch between Q and K");
        ensure!(head_dim == hd_k, "Head dim mismatch between Q and K");
        ensure!(num_kv_heads == v.shape()[1], "K/V head mismatch");
        ensure!(kv_len == v.shape()[2] && head_dim == v.shape()[3], "K/V shape mismatch");

        // Views as fixed 4-D
        let q4 = q.to_shape((batch_size, num_q_heads, query_len, head_dim))?;
        let k4 = k.to_shape((batch_size, num_kv_heads, kv_len, head_dim))?;
        let v4 = v.to_shape((batch_size, num_kv_heads, kv_len, head_dim))?;

        let m = if let Some(m) = inputs.get(3) {
            Some(
                m.cast_to::<f32>()?.into_owned().into_plain_array::<f32>()?.into_shape_with_order(
                    (m.shape()[0], if m.rank() == 3 { 1 } else { m.shape()[1] }, query_len, kv_len),
                )?,
            )
        } else {
            None
        };

        let mut out = self
            .flash_attention_gqa(q4.view(), k4.view(), v4.view(), m.as_ref().map(|m| m.view()))
            .into_dyn();
        if is_3d_case {
            out.index_axis_inplace(tract_ndarray::Axis(1), 0);
        }

        Ok(tvec!(out.into_tensor().cast_to_dt(input_dt)?.into_owned().into_tvalue()))
    }
}

impl FlashSdpaOp {
    /// Flash Attention forward with Grouped-Query Attention (GQA).
    ///
    /// Shapes:
    ///   Q: (batch_size, num_q_heads, query_len, head_dim)
    ///   K: (batch_size, num_kv_heads, kv_len,   head_dim)
    ///   V: (batch_size, num_kv_heads, kv_len,   head_dim)
    /// Returns O: (batch_size, num_q_heads, query_len, head_dim)
    ///
    /// GQA mapping: each query head qh maps to a key/value head index kh = qh / group_size
    /// where group_size = num_q_heads / num_kv_heads (must divide exactly).
    pub fn flash_attention_gqa(
        &self,
        q: ArrayView4<f32>,
        k: ArrayView4<f32>,
        v: ArrayView4<f32>,
        mask: Option<ArrayView4<f32>>,
    ) -> Array4<f32> {
        let queries = q.shape()[2];
        self.attend_parts(q, &[Part { queries, keys: k, values: v, mask }])
    }

    /// The same, for queries that do not all read the same keys and values: consecutive ones
    /// share a part. Keys and values in f16 are half as much memory to go through.
    pub fn attend_parts<T: Number>(&self, q: ArrayView4<f32>, parts: &[Part<T>]) -> Array4<f32> {
        let (batch_size, num_q_heads, q_len, head_dim) = q.dim();
        assert_eq!(parts.iter().map(|part| part.queries).sum::<usize>(), q_len);
        let scale = self.scale.unwrap_or((head_dim as f32).recip().sqrt());

        let mut out = Array4::<f32>::zeros((batch_size, num_q_heads, q_len, head_dim));
        let head_len = q_len * head_dim;
        if out.is_empty() {
            return out;
        }
        // Heads only share what they read. The keys, then the values, are what takes time to go
        // through.
        let read = parts.iter().map(|part| part.queries * part.keys.shape()[2]).sum::<usize>();
        let work = 2 * batch_size * num_q_heads * read * head_dim;
        let heads = out.as_slice_mut().unwrap();
        let run = |first: usize, heads: &mut [f32]| {
            for (ix, mut out) in heads.chunks_exact_mut(head_len).enumerate() {
                let (b, qh) = ((first + ix) / num_q_heads, (first + ix) % num_q_heads);
                let queries = q.slice(s!(b, qh, .., ..));
                // Nothing to copy unless a caller has them in another order.
                let queries = queries.as_standard_layout();
                let mut queries = queries.as_slice().unwrap();
                for part in parts {
                    let (own, others) = queries.split_at(part.queries * head_dim);
                    let (to, rest) = out.split_at_mut(part.queries * head_dim);
                    self.attend_head(part, b, (qh, num_q_heads), own, scale, to);
                    (queries, out) = (others, rest);
                }
            }
            Ok(())
        };
        tract_core::tract_linalg::multithread::par_chunks_mut(heads, head_len, work, run)
            .expect("no head fails");
        out
    }

    fn attend_head<T: Number>(
        &self,
        part: &Part<T>,
        batch: usize,
        (head, heads): (usize, usize),
        queries: &[f32],
        scale: f32,
        out: &mut [f32],
    ) {
        let (_, kv_heads, len, dim) = part.keys.dim();
        let kv_head = head / (heads / kv_heads);
        let keys = part.keys.slice(s!(batch, kv_head, .., ..));
        let values = part.values.slice(s!(batch, kv_head, .., ..));
        let (keys, values) = (keys.as_standard_layout(), values.as_standard_layout());
        let mask = part
            .mask
            .as_ref()
            .map(|m| m.slice(s!(batch.min(m.shape()[0] - 1), head.min(m.shape()[1] - 1), .., ..)));
        let mask = mask.as_ref().map(|m| m.as_standard_layout());
        let sight = match &mask {
            Some(mask) => Sight::Mask(mask.as_slice().unwrap()),
            None if self.causal => Sight::UpTo(len as isize - part.queries as isize + 1),
            None => Sight::All,
        };
        let (keys, values) = (keys.as_slice().unwrap(), values.as_slice().unwrap());
        attend(&Head { keys, values, dim, len, scale }, queries, &sight, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_nnef::tract_ndarray::Array4;

    fn rng(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            })
            .collect()
    }

    #[test]
    fn flash_sdpa_pv_matches_naive() -> TractResult<()> {
        let (b, h, sq, sk, d) = (1usize, 2, 16, 24, 8); // non-square, multi-head
        let scale = 1.0f32 / (d as f32).sqrt();
        let qv = rng(b * h * sq * d, 1);
        let kv = rng(b * h * sk * d, 2);
        let vv = rng(b * h * sk * d, 3);
        let q = Array4::from_shape_vec((b, h, sq, d), qv.clone())?;
        let k = Array4::from_shape_vec((b, h, sk, d), kv.clone())?;
        let v = Array4::from_shape_vec((b, h, sk, d), vv.clone())?;
        let op = FlashSdpaOp { causal: false, scale: None };
        let got = op.flash_attention_gqa(q.view(), k.view(), v.view(), None);
        let gv: Vec<f32> = got.iter().copied().collect();
        let mut want = vec![0f32; b * h * sq * d];
        for bh in 0..b * h {
            for i in 0..sq {
                let mut sc = vec![0f32; sk];
                for j in 0..sk {
                    let mut a = 0f32;
                    for dd in 0..d {
                        a += qv[(bh * sq + i) * d + dd] * kv[(bh * sk + j) * d + dd];
                    }
                    sc[j] = a * scale;
                }
                let m = sc.iter().copied().fold(f32::MIN, f32::max);
                let mut sum = 0f32;
                for x in sc.iter_mut() {
                    *x = (*x - m).exp();
                    sum += *x;
                }
                for x in sc.iter_mut() {
                    *x /= sum;
                }
                for e in 0..d {
                    let mut a = 0f32;
                    for j in 0..sk {
                        a += sc[j] * vv[(bh * sk + j) * d + e];
                    }
                    want[(bh * sq + i) * d + e] = a;
                }
            }
        }
        let max_abs = gv.iter().zip(want.iter()).map(|(&g, &w)| (g - w).abs()).fold(0f32, f32::max);
        println!("flash_sdpa PV-gemm max_abs={max_abs:.6}");
        ensure!(max_abs < 1e-5, "flash_sdpa PV mismatch: {max_abs}");
        Ok(())
    }

    /// A prompt read in two parts: each query sees the past, and the new positions up to its own.
    #[test]
    fn causal_is_the_mask_it_stands_for() -> TractResult<()> {
        let (hq, hkv, sq, sk, d) = (4, 2, 20, 53, 40);
        let q = Array4::from_shape_vec((1, hq, sq, d), rng(hq * sq * d, 7))?;
        let k = Array4::from_shape_vec((1, hkv, sk, d), rng(hkv * sk * d, 8))?;
        let v = Array4::from_shape_vec((1, hkv, sk, d), rng(hkv * sk * d, 9))?;
        let mask = Array4::from_shape_fn((1, 1, sq, sk), |(_, _, q, k)| {
            if k <= sk - sq + q { 0. } else { f32::NEG_INFINITY }
        });
        let run = |causal: bool, mask: Option<ArrayView4<f32>>| {
            let op = FlashSdpaOp { causal, scale: None };
            op.flash_attention_gqa(q.view(), k.view(), v.view(), mask)
        };
        let (causal, masked) = (run(true, None), run(false, Some(mask.view())));
        let (causal, masked) = (causal.into_dyn().into_tensor(), masked.into_dyn().into_tensor());
        causal.close_enough(&masked, Approximation::Close)
    }

    #[test]
    fn flash_sdpa_eval_f16_matches_f32() -> TractResult<()> {
        let (b, hq, hkv, sq, sk, d) = (1usize, 4, 2, 1, 33, 8);
        let qv = rng(b * hq * sq * d, 4);
        let kv = rng(b * hkv * sk * d, 5);
        let vv = rng(b * hkv * sk * d, 6);
        let q = Tensor::from_shape(&[b, hq, sq, d], &qv)?;
        let k = Tensor::from_shape(&[b, hkv, sk, d], &kv)?;
        let v = Tensor::from_shape(&[b, hkv, sk, d], &vv)?;
        let op = FlashSdpaOp { causal: true, scale: None };
        let f32_out = op
            .eval(
                &EvalContext::out_of_plan(),
                tvec!(q.clone().into_tvalue(), k.clone().into_tvalue(), v.clone().into_tvalue()),
            )?
            .remove(0);
        let (q16, k16, v16) = (
            q.cast_to::<f16>()?.into_owned(),
            k.cast_to::<f16>()?.into_owned(),
            v.cast_to::<f16>()?.into_owned(),
        );
        let f16_out = op
            .eval(
                &EvalContext::out_of_plan(),
                tvec!(q16.into_tvalue(), k16.into_tvalue(), v16.into_tvalue()),
            )?
            .remove(0);
        ensure!(f16_out.datum_type() == f16::datum_type());
        let f16_as_f32 = f16_out.cast_to::<f32>()?;
        let got = f32_out.to_plain_array_view::<f32>()?;
        let via_f16 = f16_as_f32.to_plain_array_view::<f32>()?;
        let max_abs =
            got.iter().zip(via_f16.iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        ensure!(max_abs < 5e-3, "f16 flash eval diverges from f32: {max_abs}");
        Ok(())
    }
}
