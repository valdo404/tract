//! The attention of one head: products of queries by keys, softmax, weighted sum of the values.

mod blocks;
mod vector;

pub use vector::Number;
use vector::Vector;

/// Queries that go through the keys, then through the values, together.
const QUERIES: usize = 16;
/// Positions that stay in the first caches while all these queries go through them.
const POSITIONS: usize = 64;

/// What the head reads. Keys and values are rows of `dim` numbers, `len` of them.
pub(super) struct Head<'a, T> {
    pub keys: &'a [T],
    pub values: &'a [T],
    pub dim: usize,
    pub len: usize,
    pub scale: f32,
}

/// Which positions a query sees.
pub(super) enum Sight<'a> {
    All,
    /// Up to the position given for the first query, and one more for each query after it.
    UpTo(isize),
    /// What to add to the scores, `len` numbers for each query.
    Mask(&'a [f32]),
}

/// Products of a query by eight keys. [`blocks`] adds the same numbers in the same order.
#[inline(always)]
unsafe fn dot_8<V: Vector, T: Number>(query: &[f32], keys: [&[T]; 8]) -> [f32; 8] {
    unsafe {
        // As many sums as it takes for them not to wait for each other.
        let mut sums = [V::zero(); 8];
        let mut at = 0;
        while at + V::LANES <= query.len() {
            let q = V::load(query.as_ptr().add(at));
            for (sum, key) in sums.iter_mut().zip(&keys) {
                *sum = q.mul_add(T::load(key.as_ptr().add(at)), *sum);
            }
            at += V::LANES;
        }
        let mut dots = [0f32; 8];
        for ((dot, sum), key) in dots.iter_mut().zip(sums).zip(&keys) {
            *dot = sum.sum();
            for at in at..query.len() {
                *dot += query[at] * T::load::<f32>(&key[at]);
            }
        }
        dots
    }
}

/// `out += p * row`, for four rows.
#[inline(always)]
unsafe fn add_4<V: Vector, T: Number>(out: &mut [f32], p: [f32; 4], rows: [&[T]; 4]) {
    unsafe {
        let weights = [V::splat(p[0]), V::splat(p[1]), V::splat(p[2]), V::splat(p[3])];
        let mut at = 0;
        while at + V::LANES <= out.len() {
            let to = out.as_mut_ptr().add(at);
            let mut sum = V::load(to);
            for (weight, row) in weights.iter().zip(&rows) {
                sum = weight.mul_add(T::load(row.as_ptr().add(at)), sum);
            }
            sum.store(to);
            at += V::LANES;
        }
        for at in at..out.len() {
            for (p, row) in p.iter().zip(&rows) {
                out[at] += p * T::load::<f32>(&row[at]);
            }
        }
    }
}

/// `e^x` for `x` at most 0, to a few units in the last place. 0 where it would be subnormal.
#[inline(always)]
unsafe fn exp<V: Vector>(x: V) -> V {
    unsafe {
        // 1.5 * 2^23: adding it rounds to an integer, which it leaves in the low bits.
        let shift = V::splat(12582912.);
        let shifted = x.mul_add(V::splat(std::f32::consts::LOG2_E), shift);
        let n = shifted.add(V::splat(-12582912.));
        // The logarithm of 2 in two parts, the first exact once multiplied by an integer.
        let r = n.mul_add(V::splat(-0.693_359_4), x);
        let r = n.mul_add(V::splat(2.121_944_4e-4), r);
        let mut p = V::splat(1.987_569_1e-4);
        for c in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_5e-2, 1.666_666_5e-1, 0.5, 1., 1.] {
            p = p.mul_add(r, V::splat(c));
        }
        p.mul(shifted.power_of_low_bits()).zero_if_at_most(x, -87.)
    }
}

/// The scores times `scale`, then their softmax, in place. All zeros if every score is minus
/// infinity: the query sees nothing.
#[inline(always)]
unsafe fn softmax<V: Vector>(scores: &mut [f32], scale: f32) {
    unsafe {
        let whole = scores.len() / V::LANES * V::LANES;
        // The last scores go through a full vector as well, with nothing in the other lanes.
        let left = scores.len() - whole;
        let mut tail = [f32::NEG_INFINITY; vector::MAX_LANES];
        tail[..left].copy_from_slice(&scores[whole..]);
        let from = scores.as_mut_ptr();

        let factor = V::splat(scale);
        let mut max = V::load(tail.as_ptr()).mul(factor);
        max = max.max(V::splat(f32::NEG_INFINITY));
        for at in (0..whole).step_by(V::LANES) {
            max = V::load(from.add(at)).mul(factor).max(max);
        }
        let max = max.largest();
        if max == f32::NEG_INFINITY {
            // Not for a NaN, which has to come out.
            let nan = scores.iter().any(|x| x.is_nan());
            return scores.fill(if nan { f32::NAN } else { 0. });
        }
        let minus_max = V::splat(-max);
        let last = exp(V::load(tail.as_ptr()).mul_add(factor, minus_max));
        let mut sum = last;
        for at in (0..whole).step_by(V::LANES) {
            let x = exp(V::load(from.add(at)).mul_add(factor, minus_max));
            x.store(from.add(at));
            sum = sum.add(x);
        }
        let inverse = V::splat(sum.sum().recip());
        for at in (0..whole).step_by(V::LANES) {
            V::load(from.add(at)).mul(inverse).store(from.add(at));
        }
        last.mul(inverse).store(tail.as_mut_ptr());
        scores[whole..].copy_from_slice(&tail[..left]);
    }
}

/// Whether a mask hides a position. The smallest f16 is how a model in f16 does.
#[inline(always)]
fn is_hidden(mask: f32) -> bool {
    mask < -65503.
}

/// From the products of a query by the keys it may see to what each of these counts for.
#[inline(always)]
unsafe fn weigh<V: Vector>(
    scores: &mut [f32],
    mut scale: f32,
    sight: &Sight,
    query: usize,
    len: usize,
) {
    if let Sight::Mask(mask) = sight {
        for (score, mask) in scores.iter_mut().zip(&mask[query * len..]) {
            *score = if is_hidden(*mask) { f32::NEG_INFINITY } else { *score * scale + mask };
        }
        scale = 1.;
    }
    unsafe { softmax::<V>(scores, scale) }
}

#[inline(always)]
unsafe fn attend_with<V: Vector, T: Number>(
    head: &Head<T>,
    queries: &[f32],
    sight: &Sight,
    out: &mut [f32],
) {
    let Head { keys, values, dim, len, scale } = *head;
    // How many positions a query has to go through: nothing is visible past them. A mask that
    // hides what comes after each token, as those of language models do, saves half of a prompt.
    let seen = |query: usize| match sight {
        Sight::UpTo(first) => (first + query as isize).clamp(0, len as isize) as usize,
        Sight::Mask(mask) => {
            let mask = &mask[query * len..][..len];
            len - mask.iter().rev().take_while(|mask| is_hidden(**mask)).count()
        }
        Sight::All => len,
    };
    if queries.len() / dim >= blocks::WORTH {
        return unsafe { blocks::attend::<V, T>(head, queries, sight, &seen, out) };
    }
    let mut scores = vec![0f32; QUERIES.min(queries.len() / dim) * len];
    let groups = queries.chunks(QUERIES * dim).zip(out.chunks_mut(QUERIES * dim));
    for (group, (queries, out)) in groups.enumerate() {
        let first = group * QUERIES;
        let mut ends = [0; QUERIES];
        for (ix, end) in ends[..queries.len() / dim].iter_mut().enumerate() {
            *end = seen(first + ix);
        }
        out.fill(0.);
        for start in (0..len).step_by(POSITIONS) {
            for (ix, query) in queries.chunks_exact(dim).enumerate() {
                let end = (start + POSITIONS).min(ends[ix]);
                let scores = &mut scores[ix * len..][..len];
                for at in (start..end).step_by(8) {
                    // Past the end, the last one again.
                    let key = |n: usize| &keys[(at + n).min(end - 1) * dim..][..dim];
                    let dots = unsafe { dot_8::<V, T>(query, std::array::from_fn(key)) };
                    for (score, dot) in scores[at..end].iter_mut().zip(dots) {
                        *score = dot;
                    }
                }
            }
        }
        for ix in 0..queries.len() / dim {
            let scores = &mut scores[ix * len..][..ends[ix]];
            unsafe { weigh::<V>(scores, scale, sight, first + ix, len) };
        }
        for start in (0..len).step_by(POSITIONS) {
            for (ix, out) in out.chunks_exact_mut(dim).enumerate() {
                let end = (start + POSITIONS).min(ends[ix]);
                let scores = &scores[ix * len..][..len];
                for at in (start..end).step_by(4) {
                    let p = |n: usize| if at + n < end { scores[at + n] } else { 0. };
                    let value = |n: usize| &values[(at + n).min(end - 1) * dim..][..dim];
                    let rows = [value(0), value(1), value(2), value(3)];
                    unsafe { add_4::<V, T>(out, [p(0), p(1), p(2), p(3)], rows) };
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn attend_avx512<T: Number>(head: &Head<T>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    unsafe { attend_with::<vector::Avx512, _>(head, queries, sight, out) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
fn attend_avx2<T: Number>(head: &Head<T>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    unsafe { attend_with::<vector::Avx2, _>(head, queries, sight, out) }
}

/// Writes to `out` what the rows of `queries` read in the head, a row for each.
pub(super) fn attend<T: Number>(head: &Head<T>, queries: &[f32], sight: &Sight, out: &mut [f32]) {
    let Head { keys, values, dim, len, .. } = *head;
    if dim == 0 || len == 0 {
        return out.fill(0.);
    }
    assert!(keys.len() == dim * len && values.len() == dim * len && queries.len() == out.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return unsafe { attend_avx512(head, queries, sight, out) };
        }
        if has_avx2() {
            return unsafe { attend_avx2(head, queries, sight, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        attend_with::<vector::Neon, _>(head, queries, sight, out)
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        attend_with::<f32, _>(head, queries, sight, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tract_nnef::prelude::f16;

    #[test]
    fn exponential_is_close() {
        for i in 0..87_000 {
            let x = -(i as f32) / 1000.;
            let got = unsafe { exp::<f32>(x) };
            assert!((got - x.exp()).abs() <= 5e-7 * x.exp(), "{x} {got} {}", x.exp());
        }
        for x in [f32::NEG_INFINITY, -1e9, -87.5] {
            assert_eq!(unsafe { exp::<f32>(x) }, 0.);
        }
        assert!(unsafe { exp::<f32>(f32::NAN) }.is_nan());
    }

    /// Every compiled version against the formula, over sizes around the ones of the loops.
    #[test]
    fn heads_follow_the_formula() {
        let noise = |seed: usize, len: usize| -> Vec<f32> {
            (0..len).map(|i| ((i * 7919 + seed * 104729) % 1009) as f32 / 504. - 1.).collect()
        };
        for (dim, len, count) in
            [(1, 1, 1), (8, 5, 1), (19, 64, 17), (32, 67, 3), (40, 130, 33), (128, 301, 139)]
        {
            let (keys, values) = (noise(1, dim * len), noise(2, dim * len));
            let queries = noise(3, dim * count);
            let mask: Vec<f32> = noise(4, len * count)
                .iter()
                .enumerate()
                .map(|(i, x)| match i % 5 {
                    1 => f32::NEG_INFINITY,
                    2 => -65504.,
                    _ => *x,
                })
                .collect();
            // The end of the rows hidden, less and less of it, then more again.
            let ends: Vec<f32> = (0..count)
                .flat_map(|q| {
                    let end = (q * 13 + len / 2) % (len + 1);
                    (0..len).map(move |k| if k < end { 0.25 } else { f32::NEG_INFINITY })
                })
                .collect();
            // The same in f16, the formula on what is left of them.
            let halves = |x: &[f32]| x.iter().map(|x| f16::from_f32(*x)).collect::<Vec<_>>();
            let back = |x: &[f16]| x.iter().map(|x| x.to_f32()).collect::<Vec<_>>();
            let (keys_16, values_16) = (halves(&keys), halves(&values));
            compare(
                Head { keys: &keys, values: &values, dim, len, scale: 0.7 },
                (&keys, &values),
                &queries,
                count,
                &mask,
                &ends,
            );
            compare(
                Head { keys: &keys_16, values: &values_16, dim, len, scale: 0.7 },
                (&back(&keys_16), &back(&values_16)),
                &queries,
                count,
                &mask,
                &ends,
            );
        }
    }

    fn compare<T: Number>(
        head: Head<T>,
        (keys, values): (&[f32], &[f32]),
        queries: &[f32],
        count: usize,
        mask: &[f32],
        ends: &[f32],
    ) {
        {
            let (dim, len) = (head.dim, head.len);
            let last = len as isize - count as isize;
            for sight in [
                Sight::All,
                Sight::UpTo(last + 1),
                Sight::UpTo(-1),
                Sight::Mask(mask),
                Sight::Mask(ends),
            ] {
                let expected: Vec<f32> = (0..count)
                    .flat_map(|q| {
                        let weights: Vec<f64> = (0..len)
                            .map(|k| {
                                let dot: f64 = (0..dim)
                                    .map(|d| queries[q * dim + d] as f64 * keys[k * dim + d] as f64)
                                    .sum();
                                let mask = match &sight {
                                    Sight::All => 0.,
                                    Sight::UpTo(n) if (k as isize) < n + q as isize => 0.,
                                    Sight::UpTo(_) => f64::NEG_INFINITY,
                                    Sight::Mask(m) if m[q * len + k] < -65503. => f64::NEG_INFINITY,
                                    Sight::Mask(m) => m[q * len + k] as f64,
                                };
                                (dot * 0.7 + mask).exp()
                            })
                            .collect();
                        let total: f64 = weights.iter().sum();
                        let total = if total == 0. { 1. } else { total };
                        (0..dim)
                            .map(|d| {
                                let sum: f64 =
                                    (0..len).map(|k| weights[k] * values[k * dim + d] as f64).sum();
                                (sum / total) as f32
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let check = |name: &str, run: &dyn Fn(&[f32], &Sight, &mut [f32])| {
                    let mut out = vec![f32::NAN; dim * count];
                    run(queries, &sight, &mut out);
                    for (got, expected) in out.iter().zip(&expected) {
                        let error = (got - expected).abs();
                        // Longer sums round more.
                        assert!(
                            error < 2.5e-6 * (dim as f32 / 32.).max(1.),
                            "{name} {dim}x{len}x{count}: {got} {expected}"
                        );
                    }
                    // Each query gets the same numbers alone.
                    for (q, together) in out.chunks_exact(dim).enumerate() {
                        let sight = match &sight {
                            Sight::All => Sight::All,
                            Sight::UpTo(first) => Sight::UpTo(first + q as isize),
                            Sight::Mask(mask) => Sight::Mask(&mask[q * len..][..len]),
                        };
                        let mut alone = vec![f32::NAN; dim];
                        run(&queries[q * dim..][..dim], &sight, &mut alone);
                        assert_eq!(alone, together, "{name} {dim}x{len}x{count}: query {q}");
                    }
                };
                check("dispatched", &|queries, sight, out| attend(&head, queries, sight, out));
                check("plain", &|queries, sight, out| unsafe {
                    attend_with::<f32, _>(&head, queries, sight, out)
                });
                #[cfg(target_arch = "x86_64")]
                if has_avx2() {
                    check("avx2", &|queries, sight, out| unsafe {
                        attend_avx2(&head, queries, sight, out)
                    });
                }
            }
        }
    }

    #[test]
    fn not_a_number_comes_out() {
        let head = Head { keys: &[1., 1.], values: &[1., 2.], dim: 1, len: 2, scale: 1. };
        let mut out = [0f32];
        attend(&head, &[f32::NAN], &Sight::All, &mut out);
        assert!(out[0].is_nan());
    }

    #[test]
    fn a_query_that_sees_nothing_reads_zeros() {
        let head = Head { keys: &[1., 1.], values: &[1., 2.], dim: 1, len: 2, scale: 1. };
        for hidden in [f32::NEG_INFINITY, -65504.] {
            let mut out = [1f32];
            attend(&head, &[1.], &Sight::Mask(&[hidden; 2]), &mut out);
            assert_eq!(out, [0.]);
        }
    }
}
