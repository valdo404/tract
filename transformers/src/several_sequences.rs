//! Makes of a model that takes one sequence on a model that takes several on in the same turn.
//!
//! Tokens of different sequences only meet in attention, which [`Sequences`] tells whose they are,
//! provided that it needs no mask made for one sequence. What is left to say then is the position
//! of each token, which the model works out as if they followed each other.
//!
//! [`Sequences`]: crate::ops::inplace_kv_cache::Sequences

use std::collections::HashMap;

use tract_nnef::internal::*;
use tract_nnef::tract_core::ops::array::Range;
use tract_nnef::tract_core::ops::cast::cast;
use tract_nnef::tract_core::ops::source::TypedSource;
use tract_nnef::tract_core::transform::ModelTransform;

use crate::ops::dyn_kv_cache::DynKeyValueCache;
use crate::ops::sdpa::Sdpa;

/// Turns attentions given a causal mask into attentions that are causal by themselves: they have no
/// mask to build, nor to read.
#[derive(Debug, Default)]
pub struct CausalSdpaTransform;

/// Leaves the positions of the tokens for the caller to give, `[S]`, as the last input, and no
/// attention with a mask. Fails if something else depends on the length of the past.
#[derive(Debug, Default)]
pub struct SeveralSequencesTransform;

/// The lengths to compare on, new positions then past ones. Up to a past longer than the window of
/// models which only look back so far: their mask is not a causal one.
fn lengths() -> impl Iterator<Item = (usize, usize)> {
    [(1usize, 0usize), (2, 0), (7, 0), (1, 1), (5, 3)]
        .into_iter()
        .chain((3..=20).map(|n| (2, 1 << n)))
}

/// The value of an outlet that depends on symbols only, `None` if it depends on something else.
fn value(
    model: &TypedModel,
    outlet: OutletId,
    symbols: &SymbolValues,
    known: &mut HashMap<OutletId, TValue>,
) -> TractResult<Option<TValue>> {
    if let Some(value) = known.get(&outlet) {
        return Ok(Some(value.clone()));
    }
    if let Some(konst) = &model.outlet_fact(outlet)?.konst {
        return Ok(Some(konst.clone().into_tvalue()));
    }
    let node = model.node(outlet.node);
    if node.inputs.is_empty() || node.op.state(&EvalContext::out_of_plan())?.is_some() {
        return Ok(None);
    }
    let mut inputs = tvec!();
    for input in &node.inputs {
        let Some(value) = value(model, *input, symbols, known)? else { return Ok(None) };
        inputs.push(value);
    }
    let ctx = EvalContext { symbols, ..EvalContext::out_of_plan() };
    for (slot, value) in node.op.eval(&ctx, inputs)?.into_iter().enumerate() {
        known.insert(OutletId::new(node.id, slot), value);
    }
    Ok(known.get(&outlet).cloned())
}

/// Whether `check` holds of the value of an outlet for all lengths.
fn always(
    model: &TypedModel,
    outlet: OutletId,
    [new, past]: [&Symbol; 2],
    check: impl Fn(&Tensor, usize, usize) -> TractResult<bool>,
) -> TractResult<bool> {
    for (s, p) in lengths() {
        let symbols = SymbolValues::default().with(new, s as i64).with(past, p as i64);
        let value = value(model, outlet, &symbols, &mut HashMap::new())?;
        if !value.map(|value| check(&value, s, p)).transpose()?.unwrap_or(false) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn is_causal(mask: &Tensor, new: usize, past: usize) -> TractResult<bool> {
    if mask.len() != new * (new + past) {
        return Ok(false);
    }
    let rows = |sees: &dyn Fn(usize, bool) -> bool| {
        (0..new)
            .all(|row| (0..new + past).all(|key| sees(row * (new + past) + key, key <= past + row)))
    };
    if mask.datum_type() == bool::datum_type() {
        let mask = mask.try_as_plain_ram()?.as_slice::<bool>()?;
        return Ok(rows(&|ix, seen| mask[ix] == seen));
    }
    if !mask.datum_type().is_float() {
        return Ok(false);
    }
    let mask = mask.cast_to::<f32>()?;
    let mask = mask.try_as_plain_ram()?.as_slice::<f32>()?;
    // The smallest f16 is how a model in f16 hides a position.
    Ok(rows(&|ix, seen| if seen { mask[ix] == 0. } else { mask[ix] <= f16::MIN.to_f32() }))
}

/// The symbols of the new positions and of the past ones.
fn cache_symbols(cache: &DynKeyValueCache) -> Option<[Symbol; 2]> {
    let symbol = |fact: &TypedFact| match &fact.shape[cache.axis] {
        TDim::Sym(symbol) => Some(symbol.clone()),
        _ => None,
    };
    Some([symbol(&cache.input_sequence_fact)?, symbol(&cache.past_sequence_fact)?])
}

impl ModelTransform for CausalSdpaTransform {
    fn name(&self) -> StaticName {
        "causal_sdpa".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        // Layers share their mask.
        let mut causal: HashMap<OutletId, bool> = HashMap::new();
        let mut patches = vec![];
        for node in model.nodes() {
            let (Some(op), 4) = (node.op_as::<Sdpa>(), node.inputs.len()) else { continue };
            let Some(cache) = model.node(node.inputs[1].node).op_as::<DynKeyValueCache>() else {
                continue;
            };
            let Some([new, past]) = cache_symbols(cache) else { continue };
            let mask = node.inputs[3];
            let causal = match causal.get(&mask) {
                Some(causal) => *causal,
                None => {
                    let found = always(model, mask, [&new, &past], is_causal)?;
                    causal.insert(mask, found);
                    found
                }
            };
            if causal {
                let op = Sdpa { is_causal: true, ..op.clone() };
                let inputs = &node.inputs[..3];
                patches.push(TypedModelPatch::replace_single_op(model, node, inputs, op)?);
            }
        }
        for patch in patches {
            patch.apply(model)?;
        }
        model.compact()
    }
}

impl ModelTransform for SeveralSequencesTransform {
    fn name(&self) -> StaticName {
        "several_sequences".into()
    }

    fn transform(&self, model: &mut TypedModel) -> TractResult<()> {
        CausalSdpaTransform.transform(model)?;
        let symbols = model.nodes().iter().find_map(|n| cache_symbols(n.op_as()?));
        let [new, past] = symbols.context("No cache of any length in the model")?;
        let follow = |found: &Tensor, s: usize, p: usize| {
            let found = found.cast_to::<i64>()?;
            let found = found.try_as_plain_ram()?.as_slice::<i64>()?;
            Ok(found.iter().copied().eq(p as i64..(p + s) as i64))
        };
        // Made again node by node: what was known of the values that come from the positions does
        // not hold any more.
        let mut to = TypedModel { symbols: model.symbols.clone(), ..Default::default() };
        let mut wires: HashMap<OutletId, OutletId> = HashMap::new();
        let mut given = None;
        for id in model.eval_order()? {
            let node = model.node(id);
            let outputs = if node.op_is::<TypedSource>() {
                tvec!(to.add_source(&node.name, node.outputs[0].fact.clone())?)
            } else if node.op_is::<Range>() && always(model, id.into(), [&new, &past], follow)? {
                let dt = node.outputs[0].fact.datum_type;
                let given = match given {
                    Some(given) => given,
                    None => *given.insert(to.add_source("positions", dt.fact([new.to_dim()]))?),
                };
                to.wire_node(&node.name, cast(dt), &[given])?
            } else {
                let inputs = node.inputs.iter().map(|input| wires[input]).collect::<TVec<_>>();
                to.wire_node(&node.name, node.op.clone(), &inputs)?
            };
            wires.extend(outputs.iter().enumerate().map(|(slot, w)| (OutletId::new(id, slot), *w)));
        }
        let given = given.context("The model does not tell the positions of its tokens")?;
        to.inputs = model.inputs.iter().map(|input| wires[input]).chain([given]).collect();
        to.outputs = model.outputs.iter().map(|output| wires[output]).collect();
        to.properties = model.properties.clone();
        to.compact()?;
        for node in to.nodes() {
            let caches = |id: usize| to.node(id).op_is::<DynKeyValueCache>();
            if caches(node.id) {
                continue;
            }
            let reads_cache = node.inputs.iter().any(|input| caches(input.node));
            ensure!(
                !reads_cache || node.op_as::<Sdpa>().is_some_and(|_| node.inputs.len() == 3),
                "{node} reads a cache and is not an attention without a mask"
            );
            for output in &node.outputs {
                let shape = output.fact.shape.iter().any(|dim| dim.symbols().contains(&past));
                let konst = match &output.fact.konst {
                    Some(konst) if konst.datum_type().is_tdim() => konst
                        .try_as_plain_ram()?
                        .as_slice::<TDim>()?
                        .iter()
                        .any(|dim| dim.symbols().contains(&past)),
                    _ => false,
                };
                ensure!(!shape && !konst, "{node} depends on the length of the past");
            }
        }
        *model = to;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::inplace_kv_cache::{InPlaceKvSdpa, Sequences};
    use tract_nnef::tract_core::ops::array::Slice;
    use tract_nnef::tract_core::ops::binary::TypedBinOp;
    use tract_nnef::tract_core::ops::change_axes::AxisOp;
    use tract_nnef::tract_core::ops::logic::{comp_gt, comp_lte, or};
    use tract_nnef::tract_core::ops::math;

    /// An attention with its caches over `x: [1, 1, S, 4]`, to which it adds the positions. Tokens
    /// see the `window` before them.
    fn model(window: i64) -> TractResult<TypedModel> {
        let mut model = TypedModel::default();
        let (s, p) = (model.sym("S"), model.sym("P"));
        let total = s.to_dim() + p.to_dim();
        let x = model.add_source("x", f32::fact(dims!(1, 1, s, 4)))?;
        let mut range = |name: &str, start: TDim, end: TDim| -> TractResult<OutletId> {
            let bounds = [("start", start), ("end", end), ("step", 1.to_dim())]
                .map(|(what, value)| model.add_const(format!("{name}.{what}"), tensor0(value)));
            let bounds = bounds.into_iter().collect::<TractResult<TVec<_>>>()?;
            let len = model.outlet_fact(bounds[1])?.konst.clone().unwrap();
            let len = len.try_as_plain_ram()?.to_scalar::<TDim>()?.clone();
            let from = model.outlet_fact(bounds[0])?.konst.clone().unwrap();
            let len = len - from.try_as_plain_ram()?.to_scalar::<TDim>()?;
            Ok(model.wire_node(name, Range::new(len), &bounds)?[0])
        };
        let positions = range("own", p.to_dim(), total.clone())?;
        // One more than needed, then without it, as models do.
        let keys = range("keys", 0.to_dim(), total.clone() + 1)?;
        let keys = model.wire_node("keys.cut", Slice::new(0, 0, total), &[keys])?;
        let keys = model.wire_node("keys.row", AxisOp::Add(0), &keys)?;
        let rows = model.wire_node("rows", AxisOp::Add(1), &[positions])?;
        let hidden = model.wire_node("after", TypedBinOp(comp_gt(), None), &[keys[0], rows[0]])?;
        let first = model.add_const("window", tensor2(&[[window]]))?;
        let first = model.wire_node("first", math::sub(), &[rows[0], first])?;
        let gone = model.wire_node("gone", TypedBinOp(comp_lte(), None), &[keys[0], first[0]])?;
        let hidden = model.wire_node("hidden", or(), &[hidden[0], gone[0]])?;
        let hidden = model.wire_node("hidden.f32", cast(f32::datum_type()), &hidden)?;
        let lowest = model.add_const("lowest", tensor2(&[[-65504f32]]))?;
        let mask = model.wire_node("mask", math::mul(), &[hidden[0], lowest])?;
        let mask = model.wire_node("mask.3", AxisOp::Add(0), &mask)?;
        let mask = model.wire_node("mask.4", AxisOp::Add(0), &mask)?;

        let turn = model.wire_node("turn", cast(f32::datum_type()), &[positions])?;
        let turn = model.wire_node("turn.2", AxisOp::Add(1), &turn)?;
        let turn = model.wire_node("turn.3", AxisOp::Add(0), &turn)?;
        let turn = model.wire_node("turn.4", AxisOp::Add(0), &turn)?;
        let x = model.wire_node("placed", math::add(), &[x, turn[0]])?;
        let cache = |name: &str| DynKeyValueCache {
            name: name.to_string(),
            axis: 2,
            past_sequence_fact: f32::fact(dims!(1, 1, p, 4)),
            input_sequence_fact: f32::fact(dims!(1, 1, s, 4)),
        };
        let k = model.wire_node("k", cache("k"), &x)?;
        let v = model.wire_node("v", cache("v"), &x)?;
        let sdpa = Sdpa {
            scale: Some(tensor0(0.01f32)),
            out_dt: f32::datum_type(),
            compute_dt: Some(f32::datum_type()),
            is_causal: false,
        };
        let out = model.wire_node("sdpa", sdpa, &[x[0], k[0], v[0], mask[0]])?;
        model.select_output_outlets(&out)?;
        Ok(model)
    }

    fn tokens(len: usize, seed: usize) -> TractResult<TValue> {
        let values: Vec<f32> = (0..len * 4).map(|i| ((i * 7 + seed * 13) % 11) as f32).collect();
        Ok(Tensor::from_shape(&[1, 1, len, 4], &values)?.into_tvalue())
    }

    #[test]
    fn causal_masks_go() -> TractResult<()> {
        let before = model(1 << 30)?;
        let mut after = before.clone();
        CausalSdpaTransform.transform(&mut after)?;
        assert!(after.nodes().iter().any(|n| n.op_as::<Sdpa>().is_some_and(|op| op.is_causal)));
        assert!(after.node_by_name("mask").is_err());
        let mut before = before.into_optimized()?.into_runnable()?.spawn()?;
        let mut after = after.into_optimized()?.into_runnable()?.spawn()?;
        for (seed, len) in [5, 1, 1, 3].into_iter().enumerate() {
            let expected = before.run(tvec!(tokens(len, seed)?))?;
            let got = after.run(tvec!(tokens(len, seed)?))?;
            got[0].close_enough(&expected[0], Approximation::Approximate)?;
        }
        Ok(())
    }

    #[test]
    fn masks_with_a_window_stay() -> TractResult<()> {
        for window in [2, 4096] {
            let mut windowed = model(window)?;
            CausalSdpaTransform.transform(&mut windowed)?;
            assert!(windowed.node_by_name("mask").is_ok());
            assert!(SeveralSequencesTransform.transform(&mut windowed).is_err());
        }
        Ok(())
    }

    #[test]
    fn sequences_share_turns() -> TractResult<()> {
        let alone = model(1 << 30)?;
        let mut together = alone.clone();
        SeveralSequencesTransform.transform(&mut together)?;
        assert_eq!(together.inputs.len(), 2);
        let alone = alone.into_optimized()?.into_runnable()?;
        let mut alone = [alone.spawn()?, alone.spawn()?, alone.spawn()?];
        let together = together.into_optimized()?;
        assert!(together.nodes().iter().any(|n| n.op_is::<InPlaceKvSdpa>()));
        let mut together = together.into_runnable()?.spawn()?;
        let mut held = [0; 3];
        let turns: [&[(usize, usize)]; 4] =
            [&[(1, 4)], &[(2, 3), (1, 1), (0, 2)], &[(0, 1), (2, 1)], &[(1, 2), (0, 5), (2, 1)]];
        for (seed, turn) in turns.into_iter().enumerate() {
            let len = turn.iter().map(|(_, len)| len).sum();
            let x = tokens(len, seed)?;
            let mut positions = vec![];
            for (ix, len) in turn {
                positions.extend((held[*ix]..held[*ix] + len).map(|at| at as i64));
                held[*ix] += len;
            }
            together.turn_state.shared.insert(Sequences(turn.to_vec()));
            let got = together.run(tvec!(x.clone(), tensor1(&positions).into_tvalue()))?;
            let mut at = 0;
            for (ix, len) in turn {
                let own = x.slice(2, at, at + len)?.into_tvalue();
                let expected = alone[*ix].run(tvec!(own))?;
                got[0]
                    .slice(2, at, at + len)?
                    .close_enough(&expected[0], Approximation::Approximate)?;
                at += len;
            }
        }
        Ok(())
    }
}
