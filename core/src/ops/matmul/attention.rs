use std::cell::RefCell;

use ndarray::Dimension;
use num_integer::Integer;
use num_traits::One;
use tract_linalg::mmm::{AsInputValue, FusedSpec, MMMInputValue, MatMatMul, Query};
use tract_linalg::multithread::{current_executor_threads, par_jobs};
use tract_linalg::strided_rows::StridedRows;

use crate::internal::*;
use crate::model::Rewriter;
use crate::ops::binary::TypedBinOp;
use crate::ops::einsum::EinSum;
use crate::ops::math::{Add, Mul};
use crate::ops::nn::{Softmax, SoftmaxKind, SoftmaxRowsF32};

crate::declare_knob!(
    prepare TRACT_FUSE_ATTENTION_DISABLE,
    bool,
    false,
    "Lower the two products of an attention and the softmax between them one by one instead of block by block."
);

/// Where the axes of one operand are. An axis of length one may be absent.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Operand {
    /// The two axes of its matrix: rows then depth for the query, keys then depth for the key,
    /// keys then features for the value, rows then features for the output, rows then keys for
    /// the bias.
    matrix: [Option<usize>; 2],
    batch: TVec<Option<usize>>,
}

impl Operand {
    fn len<D: Clone + One>(&self, shape: &[D], axis: Option<usize>) -> D {
        axis.map_or_else(D::one, |axis| shape[axis].clone())
    }

    /// The step along `axis`, none if the operand is broadcast along it.
    fn stride(&self, tensor: &Tensor, axis: Option<usize>) -> isize {
        axis.filter(|axis| tensor.shape()[*axis] > 1).map_or(0, |axis| tensor.strides()[axis])
    }

    fn matrix_strides(&self, tensor: &Tensor) -> [isize; 2] {
        self.matrix.map(|axis| self.stride(tensor, axis))
    }

    /// The first element of the matrix at `coords`, in elements.
    fn offset(&self, tensor: &Tensor, coords: &[usize]) -> usize {
        self.batch
            .iter()
            .zip(coords)
            .map(|(axis, ix)| self.stride(tensor, *axis) as usize * ix)
            .sum()
    }
}

/// `softmax(scale * query . key^T + bias) . value`, a block of rows at a time.
///
/// The scores of all rows are often larger than the caches: computed one op after the other, they
/// go to memory and back at each step. A block of rows of them stays in L2 from the first product
/// to the last one.
#[derive(Debug, Clone, PartialEq)]
pub struct OptAttention {
    query: Operand,
    key: Operand,
    value: Operand,
    output: Operand,
    bias: Option<Operand>,
    output_rank: usize,
    scale: f32,
}

impl Eq for OptAttention {}

impl Op for OptAttention {
    fn name(&self) -> StaticName {
        "OptAttention".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("scale:{} bias:{}", self.scale, self.bias.is_some())])
    }

    op_as_typed_op!();
}

/// Bytes of scores a block holds, for its scores and their packed copy to stay in L2 along with
/// the packed key and value.
fn block_bytes() -> usize {
    let info = tract_linalg::cache::cache_info();
    (info.l2 / info.l2_sharers.max(1) / 8).clamp(64 << 10, 512 << 10)
}

type Picked = (Box<dyn MatMatMul>, usize);

/// The kernel for a product and its packing. Weighing them all takes longer than a small product,
/// so the last picks are kept.
fn pick(m: usize, k: usize, n: usize) -> TractResult<Picked> {
    const KEPT: usize = 16;
    let shape = [m, k, n, current_executor_threads()];
    PICKED.with_borrow_mut(|kept| {
        if let Some((_, picked)) = kept.iter().find(|(of, _)| *of == shape) {
            return Ok(picked.clone());
        }
        let query = Query {
            allow_extractor: false,
            ..Query::plain(DatumType::F32, Some(m), Some(k), Some(n))
        };
        let (mmm, packing, _) =
            tract_linalg::MmmDispatch::native().pick(&query).context("No matmul found")?;
        if kept.len() == KEPT {
            kept.remove(0);
        }
        kept.push((shape, (mmm.clone(), packing)));
        Ok((mmm, packing))
    })
}

thread_local! {
    static SCORES: RefCell<Option<Tensor>> = const { RefCell::new(None) };
    static PICKED: RefCell<Vec<([usize; 4], Picked)>> = const { RefCell::new(vec![]) };
}

/// Runs `f` on a buffer of at least `len` items, kept by the thread for the next call.
fn with_scores<R>(len: usize, f: impl FnOnce(&mut Tensor) -> TractResult<R>) -> TractResult<R> {
    let kept = SCORES.take().filter(|t| t.len() >= len);
    let mut scores = match kept {
        Some(scores) => scores,
        None => Tensor::zero::<f32>(&[len])?,
    };
    let result = f(&mut scores);
    SCORES.set(Some(scores));
    result
}

impl OptAttention {
    fn output_shape<D: Clone + One + PartialEq>(
        &self,
        query: &[D],
        key: &[D],
        value: &[D],
    ) -> TVec<D> {
        let mut shape = tvec!(D::one(); self.output_rank);
        let mut set = |axis: Option<usize>, dim: D| {
            if let Some(axis) = axis {
                shape[axis] = dim
            }
        };
        set(self.output.matrix[0], self.query.len(query, self.query.matrix[0]));
        set(self.output.matrix[1], self.value.len(value, self.value.matrix[1]));
        for (ix, dim) in self.batch_shape(query, key, value).into_iter().enumerate() {
            set(self.output.batch[ix], dim);
        }
        shape
    }

    fn batch_shape<D: Clone + One + PartialEq>(
        &self,
        query: &[D],
        key: &[D],
        value: &[D],
    ) -> TVec<D> {
        (0..self.output.batch.len())
            .map(|ix| {
                [(&self.query, query), (&self.key, key), (&self.value, value)]
                    .into_iter()
                    .map(|(op, shape)| op.len(shape, op.batch[ix]))
                    .find(|dim| *dim != D::one())
                    .unwrap_or_else(D::one)
            })
            .collect()
    }
}

impl EvalOp for OptAttention {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let (query, key, value, bias) = (&inputs[0], &inputs[1], &inputs[2], inputs.get(3));
        for input in &inputs {
            input.try_as_plain_ram()?;
            ensure!(input.datum_type() == DatumType::F32);
        }
        let shape = self.output_shape(query.shape(), key.shape(), value.shape());
        let rows = self.query.len(query.shape(), self.query.matrix[0]);
        let depth = self.query.len(query.shape(), self.query.matrix[1]);
        let keys = self.key.len(key.shape(), self.key.matrix[0]);
        let features = self.value.len(value.shape(), self.value.matrix[1]);
        if depth == 0 || keys == 0 || shape.iter().product::<usize>() == 0 {
            return Ok(tvec!(Tensor::zero::<f32>(&shape)?.into_tvalue()));
        }

        let (score, score_packing) = pick(keys, depth, rows)?;
        let (gather, gather_packing) = pick(features, keys, rows)?;
        let (key_packer, query_packer) = &score.packings()[score_packing];
        let (value_packer, score_packer) = &gather.packings()[gather_packing];
        let rows_packing = StridedRows::instead_of(&*gather, gather_packing);
        let step = score.nr().lcm(&gather.nr());
        let block = (block_bytes() / (keys * size_of::<f32>())).max(1).next_multiple_of(step);
        let blocks = rows.div_ceil(block);

        let batch: Vec<TVec<usize>> = {
            let batch_shape = self.batch_shape(query.shape(), key.shape(), value.shape());
            ndarray::indices(&*batch_shape).into_iter().map(|ix| ix.slice().into()).collect()
        };

        let pack = |operand: &Operand,
                    tensor: &Tensor,
                    packer: &dyn tract_linalg::mmm::MMMInputFormat,
                    offset: usize,
                    shape: [usize; 2]| {
            let strides = operand.matrix_strides(tensor);
            let view = TensorView::from_bytes(tensor, offset * size_of::<f32>(), &shape, &strides)?;
            packer.prepare_one_view(&view, 1, 0)
        };
        type Packs = [Box<dyn MMMInputValue>; 2];
        let packs: Vec<std::sync::OnceLock<Packs>> =
            batch.iter().map(|_| Default::default()).collect();
        par_jobs(batch.len(), |ix| {
            let key_offset = self.key.offset(key, &batch[ix]);
            let value_offset = self.value.offset(value, &batch[ix]);
            let packed = [
                pack(&self.key, key, &**key_packer, key_offset, [keys, depth])?,
                // The value is packed along its features, its keys being summed over.
                {
                    let [along_keys, along_features] = self.value.matrix_strides(value);
                    let shape = [features, keys];
                    let strides = [along_features, along_keys];
                    let offset = value_offset * size_of::<f32>();
                    let view = TensorView::from_bytes(value, offset, &shape, &strides)?;
                    value_packer.prepare_one_view(&view, 1, 0)?
                },
            ];
            let _ = packs[ix].set(packed);
            Ok(())
        })?;

        let mut output = unsafe { Tensor::uninitialized::<f32>(&shape)? };
        let [along_rows, along_features] = self.output.matrix_strides(&output);
        let mut stores = Vec::with_capacity(batch.len() * blocks);
        for coords in &batch {
            let offset = self.output.offset(&output, coords);
            for ix in 0..blocks {
                unsafe {
                    let spec = gather.c_from_data_and_strides(
                        size_of::<f32>(),
                        along_features,
                        along_rows,
                    );
                    let mut view = output.view_mut();
                    let first = offset + ix * block * along_rows as usize;
                    stores.push(spec.wrap_at(&mut view, first * size_of::<f32>()));
                }
            }
        }

        let softmax = SoftmaxRowsF32::new()?;
        let scale = tensor0(self.scale);
        par_jobs(stores.len(), |job| {
            let (batch_ix, block_ix) = job.div_rem(&blocks);
            let coords = &batch[batch_ix];
            let first = block_ix * block;
            let rows = block.min(rows - first);
            let [key, value] = packs[batch_ix].get().context("packed above")?;
            let offset = self.query.offset(query, coords)
                + first * self.query.stride(query, self.query.matrix[0]) as usize;
            let packed = pack(&self.query, query, &**query_packer, offset, [rows, depth])?;
            with_scores(block * keys, |scores| {
                unsafe {
                    let spec = score.c_from_data_and_strides(size_of::<f32>(), 1, keys as isize);
                    let store = spec.wrap(&mut scores.view_mut());
                    let mut specs = tvec!(FusedSpec::AddMatMul {
                        a: AsInputValue::Borrowed(&**key),
                        b: AsInputValue::Borrowed(&*packed),
                        packing: score_packing,
                    });
                    if self.scale != 1.0 {
                        specs.push(FusedSpec::BinScalar(&scale, tract_linalg::BinOp::Mul));
                    }
                    specs.push(FusedSpec::Store(store));
                    score.run(keys, rows, &specs)?;
                }
                {
                    let mut plain = scores.try_as_plain_ram_mut()?;
                    let data = &mut plain.as_slice_mut::<f32>()?[..rows * keys];
                    if let (Some(op), Some(bias)) = (&self.bias, bias) {
                        let offset = op.offset(bias, coords);
                        let [along_rows, along_keys] = op.matrix_strides(bias);
                        let bias = bias.try_as_plain_ram()?.as_slice::<f32>()?;
                        for (ix, row) in data.chunks_exact_mut(keys).enumerate() {
                            let bias = &bias[offset + (first + ix) * along_rows as usize..];
                            match along_keys {
                                0 => row.iter_mut().for_each(|x| *x += bias[0]),
                                1 => row.iter_mut().zip(bias).for_each(|(x, b)| *x += b),
                                step => row
                                    .iter_mut()
                                    .zip(bias.iter().step_by(step as usize))
                                    .for_each(|(x, b)| *x += b),
                            }
                        }
                    }
                    softmax.run(data, keys)?;
                }
                let shape = [rows, keys];
                let strides = [keys as isize, 1];
                let view = TensorView::from_bytes(scores, 0, &shape, &strides)?;
                let (packed, gather_packing) = match rows_packing {
                    Some((packing, format)) => {
                        let rows = unsafe { format.rows_from_view(&view, 1, 0)? };
                        (Box::new(rows) as Box<dyn MMMInputValue>, packing)
                    }
                    None => (score_packer.prepare_one_view(&view, 1, 0)?, gather_packing),
                };
                unsafe {
                    gather.run(
                        features,
                        rows,
                        &[
                            FusedSpec::AddMatMul {
                                a: AsInputValue::Borrowed(&**value),
                                b: AsInputValue::Borrowed(&*packed),
                                packing: gather_packing,
                            },
                            FusedSpec::Store(stores[job]),
                        ],
                    )
                }
            })
        })?;
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for OptAttention {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs.len() == 3 + self.bias.is_some() as usize);
        ensure!(inputs.iter().all(|fact| fact.datum_type == DatumType::F32));
        let shape = self.output_shape(&inputs[0].shape, &inputs[1].shape, &inputs[2].shape);
        Ok(tvec!(DatumType::F32.fact(shape)))
    }

    as_op!();
}

/// The one node that reads `node`, itself not an output of the model.
fn only_reader<'m>(model: &'m TypedModel, node: &TypedNode) -> Option<(&'m TypedNode, usize)> {
    let [reader] = &*node.outputs[0].successors else { return None };
    (!model.outputs.contains(&node.id.into())).then(|| (model.node(reader.node), reader.slot))
}

pub fn fuse_attentions(model: &mut TypedModel) -> TractResult<()> {
    if TRACT_FUSE_ATTENTION_DISABLE.get() {
        return Ok(());
    }
    Rewriter::default().with_rule_for("fuse-attention", fuse).rewrite(&(), model)
}

/// Fuses the attention whose scores `node` computes.
fn fuse(
    _ctx: &(),
    model: &TypedModel,
    node: &TypedNode,
    _node_name: &str,
    op: &EinSum,
) -> TractResult<Option<TypedModelPatch>> {
    let is_f32_product = |node: &TypedNode, op: &EinSum| -> TractResult<bool> {
        Ok(op.compute_dt.is_none_or(|dt| dt == DatumType::F32)
            && op.out_dt == DatumType::F32
            && !op.quantized
            && node.inputs.len() == 2
            && node.outputs[0].fact.datum_type == DatumType::F32
            && model
                .node_input_facts(node.id)?
                .iter()
                .all(|f| f.datum_type == DatumType::F32 && !f.is_exotic()))
    };
    rule_if!(is_f32_product(node, op)?);
    let scores = &node.outputs[0].fact.shape;

    let mut scale = 1f32;
    let mut bias = None;
    let mut last = node;
    let softmax = loop {
        rule_if_some!((next, slot) = only_reader(model, last));
        if let Some(softmax) = next.op_as::<Softmax>() {
            last = next;
            break softmax;
        }
        rule_if_some!(bin = next.op_as::<TypedBinOp>());
        rule_if!(
            bin.1.is_none() && next.inputs.len() == 2 && next.outputs[0].fact.shape == *scores
        );
        let other = next.inputs[1 - slot];
        let fact = model.outlet_fact(other)?;
        rule_if!(fact.datum_type == DatumType::F32 && bias.is_none());
        if bin.0.is::<Mul>() {
            rule_if_some!(uniform = &fact.uniform);
            scale *= uniform.cast_to_scalar::<f32>()?;
        } else if bin.0.is::<Add>() {
            rule_if!(fact.rank() == scores.rank() && !fact.is_exotic());
            bias = Some(other);
        } else {
            return Ok(None);
        }
        last = next;
    };
    rule_if!(softmax.kind == SoftmaxKind::Softmax && softmax.quant_output_dt.is_none());
    rule_if!(softmax.axes.len() == 1);
    let keys = softmax.axes[0];
    rule_if_some!((product, scores_slot) = only_reader(model, last));
    rule_if_some!(gather = product.op_as::<EinSum>());
    rule_if!(is_f32_product(product, gather)?);
    let value_slot = 1 - scores_slot;

    let single = |axes: &[usize]| if axes.len() < 2 { Some(axes.first().copied()) } else { None };
    let facts = model.node_input_facts(node.id)?;
    let value_fact = model.node_input_facts(product.id)?[value_slot];
    // Which of the two factors holds the keys.
    let keys_axis = op.axes.axis((InOut::Out(0), keys))?;
    let key_slot = !keys_axis.inputs[1].is_empty() as usize;
    let query_slot = 1 - key_slot;
    rule_if!(keys_axis.inputs[query_slot].is_empty() && !keys_axis.inputs[key_slot].is_empty());

    // The axis both factors are multiplied along, and any other the scores do not have.
    let mut depth = None;
    for axis in op.axes.iter_all_axes().filter(|axis| axis.outputs[0].is_empty()) {
        rule_if_some!(q = single(&axis.inputs[query_slot]));
        rule_if_some!(k = single(&axis.inputs[key_slot]));
        let unit = q.is_none_or(|q| facts[query_slot].shape[q].is_one())
            && k.is_none_or(|k| facts[key_slot].shape[k].is_one());
        if !unit {
            rule_if!(q.is_some() && k.is_some() && depth.is_none());
            rule_if!(facts[query_slot].shape[q.unwrap()] == facts[key_slot].shape[k.unwrap()]);
            depth = Some((q, k));
        }
    }
    rule_if_some!((query_depth, key_depth) = depth);

    let mut value_keys = None;
    let mut value_features = None;
    for axis in gather.axes.iter_all_axes().filter(|axis| axis.inputs[scores_slot].is_empty()) {
        rule_if_some!(v = single(&axis.inputs[value_slot]));
        rule_if_some!(o = single(&axis.outputs[0]));
        if v.is_some_and(|v| !value_fact.shape[v].is_one()) {
            rule_if!(o.is_some() && value_features.is_none());
            value_features = Some((v, o));
        }
    }
    rule_if_some!((value_features, output_features) = value_features);

    struct BatchAxis {
        axis: usize,
        query: Option<usize>,
        key: Option<usize>,
        value: Option<usize>,
        output: Option<usize>,
    }
    let mut batch: Vec<BatchAxis> = vec![];
    for axis in 0..scores.rank() {
        let of_op = op.axes.axis((InOut::Out(0), axis))?;
        let of_gather = gather.axes.axis((InOut::In(scores_slot), axis))?;
        rule_if!(of_op.outputs[0].len() == 1 && of_gather.inputs[scores_slot].len() == 1);
        rule_if_some!(query = single(&of_op.inputs[query_slot]));
        rule_if_some!(key = single(&of_op.inputs[key_slot]));
        rule_if_some!(value = single(&of_gather.inputs[value_slot]));
        rule_if_some!(output = single(&of_gather.outputs[0]));
        if axis == keys {
            rule_if!(value.is_some() && output.is_none());
            rule_if!(value_fact.shape[value.unwrap()] == scores[keys]);
            value_keys = value;
        } else {
            rule_if!(output.is_some() || scores[axis].is_one());
            batch.push(BatchAxis { axis, query, key, value, output });
        }
    }
    // The rows are an axis that only the query has.
    let rows = batch.iter().rposition(|axis| {
        axis.key.is_none()
            && axis.value.is_none()
            && axis.query.is_some()
            && !scores[axis.axis].is_one()
    });
    rule_if_some!(rows = rows);
    let rows = batch.remove(rows);

    let operand = |matrix: [Option<usize>; 2], of: fn(&BatchAxis) -> Option<usize>| Operand {
        matrix,
        batch: batch.iter().map(of).collect(),
    };
    let fused = OptAttention {
        query: operand([rows.query, query_depth], |axis| axis.query),
        key: operand([keys_axis.inputs[key_slot].first().copied(), key_depth], |axis| axis.key),
        value: operand([value_keys, value_features], |axis| axis.value),
        output: operand([rows.output, output_features], |axis| axis.output),
        bias: bias.map(|_| operand([Some(rows.axis), Some(keys)], |axis| Some(axis.axis))),
        output_rank: product.outputs[0].fact.rank(),
        scale,
    };
    let mut inputs =
        tvec!(node.inputs[query_slot], node.inputs[key_slot], product.inputs[value_slot]);
    inputs.extend(bias);
    let facts = inputs.iter().map(|i| model.outlet_fact(*i)).collect::<TractResult<TVec<_>>>()?;
    rule_if!(fused.output_facts(&facts)?[0].shape == product.outputs[0].fact.shape);
    let mut patch = TypedModelPatch::default();
    let taps = patch.taps(model, &inputs)?;
    let output = patch.wire_node(format!("{}.attention", product.name), fused, &taps)?;
    patch.shunt_outside(model, product.id.into(), output[0])?;
    Ok(Some(patch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::math::{add, mul};

    struct Case {
        scores: &'static str,
        product: &'static str,
        /// Axes of the scores the softmax runs along.
        keys: usize,
        query: &'static [usize],
        key: &'static [usize],
        value: &'static [usize],
        bias: Option<&'static [usize]>,
        scale: Option<f32>,
    }

    fn filled(shape: &[usize], seed: usize) -> Tensor {
        let len = shape.iter().product::<usize>();
        let data: Vec<f32> =
            (0..len).map(|i| (((i + seed) * 7919 % 613) as f32 / 306.0 - 1.0) * 1.3).collect();
        Tensor::from_shape(shape, &data).unwrap()
    }

    fn model(case: &Case) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let q = model.add_source("q", f32::fact(case.query))?;
        let k = model.add_source("k", f32::fact(case.key))?;
        let v = model.add_source("v", f32::fact(case.value))?;
        let op = EinSum::new(case.scores.parse()?, f32::datum_type());
        let mut wire = model.wire_node("scores", op, &[q, k])?[0];
        let rank = model.outlet_fact(wire)?.rank();
        if let Some(scale) = case.scale {
            let scale = tensor0(scale).broadcast_into_rank(rank)?;
            let scale = model.add_const("scale", scale)?;
            wire = model.wire_node("scaled", mul(), &[wire, scale])?[0];
        }
        if let Some(bias) = case.bias {
            let bias = model.add_source("bias", f32::fact(bias))?;
            wire = model.wire_node("biased", add(), &[wire, bias])?[0];
        }
        let softmax = Softmax { axes: tvec!(case.keys), ..Softmax::default() };
        wire = model.wire_node("softmax", softmax, &[wire])?[0];
        let op = EinSum::new(case.product.parse()?, f32::datum_type());
        let wire = model.wire_node("output", op, &[wire, v])?;
        model.select_output_outlets(&wire)?;
        Ok(model)
    }

    fn check(case: Case) -> TractResult<()> {
        let mut inputs = tvec!(
            filled(case.query, 1).into_tvalue(),
            filled(case.key, 2).into_tvalue(),
            filled(case.value, 3).into_tvalue()
        );
        inputs.extend(case.bias.map(|bias| filled(bias, 4).into_tvalue()));
        let model = model(&case)?;
        let reference = model.clone().into_runnable()?.run(inputs.clone())?;
        let optimized = model.into_optimized()?;
        assert!(optimized.nodes.iter().any(|n| n.op_is::<OptAttention>()), "{optimized}");
        let runnable = optimized.into_runnable()?;
        let found = runnable.run(inputs.clone())?;
        found[0].close_enough(&reference[0], Approximation::Approximate)?;
        let executor = tract_linalg::multithread::Executor::multithread(3);
        let threaded =
            tract_linalg::multithread::multithread_tract_scope(executor, || runnable.run(inputs))?;
        threaded[0].close_enough(&reference[0], Approximation::Approximate)
    }

    #[test]
    fn kept_picks_are_those_of_their_shape() -> TractResult<()> {
        let shapes = || (1..=20).map(|i| (32 * i, 16 * i, 7 * i));
        let names = |forget: bool| -> TractResult<Vec<(String, usize)>> {
            let name = |(m, k, n)| {
                if forget {
                    PICKED.take();
                }
                pick(m, k, n).map(|(mmm, packing)| (mmm.name().to_string(), packing))
            };
            shapes().chain(shapes().rev()).map(name).collect()
        };
        ensure!(names(false)? == names(true)?);
        Ok(())
    }

    #[test]
    fn heads_first() -> TractResult<()> {
        for (rows, keys) in [(2, 7), (5, 3), (13, 17), (130, 64), (40, 3000)] {
            let (query, key) = ([2, 3, rows, 16], [2, 3, keys, 16]);
            check(Case {
                scores: "bhqd,bhkd->bhqk",
                product: "bhqk,bhkd->bhqd",
                keys: 3,
                query: Box::leak(Box::new(query)),
                key: Box::leak(Box::new(key)),
                value: Box::leak(Box::new(key)),
                bias: None,
                scale: Some(0.25),
            })?;
        }
        Ok(())
    }

    #[test]
    fn heads_inside() -> TractResult<()> {
        check(Case {
            scores: "qhd,khd->hqk",
            product: "hqk,khe->qhe",
            keys: 2,
            query: &[21, 4, 8],
            key: &[33, 4, 8],
            value: &[33, 4, 5],
            bias: None,
            scale: None,
        })
    }

    #[test]
    fn biased() -> TractResult<()> {
        let biases: [&'static [usize]; 4] =
            [&[2, 3, 14, 18], &[1, 1, 14, 18], &[2, 1, 1, 18], &[1, 3, 14, 1]];
        for bias in biases {
            check(Case {
                scores: "bhqd,bhkd->bhqk",
                product: "bhqk,bhkd->bhqd",
                keys: 3,
                query: &[2, 3, 14, 8],
                key: &[2, 3, 18, 8],
                value: &[2, 3, 18, 8],
                bias: Some(bias),
                scale: Some(0.5),
            })?;
        }
        Ok(())
    }

    /// Scores that are read twice are not fused away.
    #[test]
    fn shared_scores_are_kept() -> TractResult<()> {
        let mut model = model(&Case {
            scores: "hqd,hkd->hqk",
            product: "hqk,hkd->hqd",
            keys: 2,
            query: &[3, 14, 8],
            key: &[3, 18, 8],
            value: &[3, 18, 8],
            bias: None,
            scale: None,
        })?;
        let softmax = model.node_by_name("softmax")?.id;
        let mut outputs = model.outputs.clone();
        outputs.push(softmax.into());
        model.select_output_outlets(&outputs)?;
        let optimized = model.into_optimized()?;
        assert!(!optimized.nodes.iter().any(|n| n.op_is::<OptAttention>()));
        Ok(())
    }
}
