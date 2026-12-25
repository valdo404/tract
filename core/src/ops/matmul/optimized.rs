use crate::internal::*;
use crate::ops::cast::{Cast, cast};
use crate::ops::nn::LeakyRelu;
use crate::optim::change_axes::{hoist_axis_op, node_axis_op, sink_axis_op};
use ndarray::*;
use tract_itertools::Itertools;

use tract_linalg::mmm::{
    AsInputValue, EagerPackedInput, FusedSpec, MMMInputFormat, MMMInputValue, MatMatMul,
    OutputStore, OutputStoreSpec, PackedMatrixStorage, PanelExtractInput, PanelExtractor,
};
use tract_linalg::multithread::{jobs_fill_executor, par_jobs};
use tract_linalg::pack::PackedFormat;
use tract_linalg::{BinOp, Scaler};
use tract_smallvec::ToSmallVec;

use super::ModePicker;

/// The smallest output of one matmul of a batch, in items, for the batch to be spread over the
/// threads: below, a matmul does not pay for its dispatch.
const MIN_JOB_OUTPUT: usize = 4096;

/// Track an output axis index across the removal of a unit axis. The removed
/// axis can be the m or n axis itself, which is only ever unit-sized here: the
/// store then reads a zero stride for that side, the extent the kernel is given
/// falls back to 1, and both are what a squeezed unit axis means.
fn squeeze_c_axis(current: Option<usize>, removed: usize) -> Option<usize> {
    match current {
        Some(ax) if ax == removed => None,
        Some(ax) => Some(ax - (ax > removed) as usize),
        None => None,
    }
}

/// If `new` is `old` with only size-1 axes dropped (non-unit axes untouched, in
/// order, nothing added or merged), return the removed axis indices; otherwise
/// `None`. Such a reshape is a pure metadata squeeze the matmul store can absorb.
fn pure_squeeze_removed(old: &[usize], new: &[usize]) -> Option<TVec<usize>> {
    let mut removed: TVec<usize> = tvec!();
    let mut j = 0;
    for (i, &d) in old.iter().enumerate() {
        if j < new.len() && d == new[j] {
            j += 1;
        } else if d == 1 {
            removed.push(i);
        } else {
            return None;
        }
    }
    (j == new.len() && !removed.is_empty()).then_some(removed)
}

/// A matmul operand: either an index into the runtime inputs, or a constant
/// packed value baked in at `fuse()` time (its source outlet was `konst`), so
/// it is never re-resolved per call. Only non-batched operands are baked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MatMulOperand {
    Input(usize),
    Const(Box<dyn MMMInputValue>),
}

impl MatMulOperand {
    /// Base packed value for the trivial (non-batched) path.
    #[inline]
    unsafe fn trivial_value<'t>(&'t self, inputs: &'t [TValue]) -> &'t dyn MMMInputValue {
        match self {
            MatMulOperand::Input(i) => unsafe {
                inputs
                    .get_unchecked(*i)
                    .storage_as::<PackedMatrixStorage>()
                    .unwrap_unchecked()
                    .value()
            },
            MatMulOperand::Const(v) => &**v,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtoFusedSpec {
    AddMatMul {
        geo: AddMatMulGeometry,
        a: MatMulOperand,
        b: MatMulOperand,
        packings: Vec<(usize, Option<PanelExtractor>)>,
    },
    BinScalar(usize, BinOp),
    LeakyRelu(usize),
    BinPerRow(usize, BinOp, MapOutputAxisToInput),
    BinPerCol(usize, BinOp, MapOutputAxisToInput),
    AddRowColProducts(usize, usize),
    AddUnicast(OutputStoreSpec, usize, MapOutputAxisToInput),
    Scaler(Scaler),
    /// `max(x as f32 * scale + offset, floor)`, all of them inputs, the offset along n.
    Dequantize {
        scale: Option<usize>,
        /// A scale for each column, in place of `scale`.
        scales: Option<(usize, MapOutputAxisToInput)>,
        offset: Option<(usize, MapOutputAxisToInput)>,
        floor: Option<usize>,
    },
    Store(Vec<OutputStoreSpec>),
}

impl ProtoFusedSpec {
    pub fn format(&self, mmm: &dyn MatMatMul, mode: usize) -> String {
        use ProtoFusedSpec::*;
        match self {
            AddMatMul { geo, packings: packing, .. } => {
                let (a, b) = &mmm.packings()[packing[mode].0];
                match &packing[mode].1 {
                    Some(pe) => format!("matmul(k={}, {}({a:?})•{b:?})", geo.k, pe.name),
                    None => format!("matmul(k={}, {a:?}•{b:?})", geo.k),
                }
            }
            BinScalar(_, op) => format!("scalar{op:?}"),
            LeakyRelu(alpha) => format!("leaky_relu({alpha:?})"),
            BinPerRow(_, op, _) => format!("row{op:?}"),
            BinPerCol(_, op, _) => format!("col{op:?}"),
            AddRowColProducts(_, _) => "add_row_col_product".to_string(),
            AddUnicast(_, _, _) => "add_to_matrix".to_string(),
            Scaler(s) => format!("scale({})", 1f32 * *s),
            Dequantize { scale, scales, offset, floor } => {
                let steps = [
                    Some("dequantize"),
                    scale.as_ref().map(|_| "scale"),
                    scales.as_ref().map(|_| "colScale"),
                    offset.as_ref().map(|_| "offset"),
                    floor.as_ref().map(|_| "floor"),
                ];
                steps.into_iter().flatten().join("+")
            }
            Store(_oss) => "store".to_string(),
        }
    }

    pub fn resolve<'t>(
        &'t self,
        inputs: &'t [TValue],
        output_coords: &[usize],
        output: &mut Tensor,
        mmm: &dyn MatMatMul,
        mode: usize,
    ) -> FusedSpec<'t> {
        #[allow(clippy::let_and_return)]
        let fs = match self {
            ProtoFusedSpec::AddMatMul { geo, a, b, packings } => {
                let resolve =
                    |operand: &'t MatMulOperand, mapping: &MapOutputAxisToInput| match operand {
                        MatMulOperand::Input(i) => {
                            let storage =
                                inputs[*i].try_storage_as::<PackedMatrixStorage>().unwrap();
                            let idx = mapping.flat_index(output_coords, storage.batch_strides());
                            storage.value_at_flat(idx)
                        }
                        MatMulOperand::Const(v) => &**v,
                    };
                let a = resolve(a, &geo.c_to_a_axis_mapping);
                let b = resolve(b, &geo.c_to_b_axis_mapping);

                let (_a_packing, b_packing) = &mmm.packings()[packings[mode].0];
                let pa = if let Some(extractor) = &packings[mode].1 {
                    let data = a.downcast_ref::<EagerPackedInput>().unwrap();
                    AsInputValue::Owned(Box::new(PanelExtractInput {
                        format: extractor.clone(),
                        data: data.clone(),
                    }))
                } else {
                    AsInputValue::Borrowed(a)
                };
                assert!(reads(&**b_packing, b.format()));
                debug_assert!(pa.k().to_dim().compatible_with(&geo.k.to_dim()));
                debug_assert!(b.k().to_dim().compatible_with(&geo.k.to_dim()));
                FusedSpec::AddMatMul {
                    a: pa,
                    b: AsInputValue::Borrowed(b),
                    packing: packings[mode].0,
                }
            }
            ProtoFusedSpec::BinScalar(v, op) => FusedSpec::BinScalar(&inputs[*v], *op),
            ProtoFusedSpec::LeakyRelu(v) => FusedSpec::LeakyRelu(&inputs[*v]),
            ProtoFusedSpec::BinPerRow(v, op, map) => {
                let mut v = inputs[*v].view();
                unsafe { map.translate_view(output_coords, &mut v) };
                FusedSpec::BinPerRow(v, *op)
            }
            ProtoFusedSpec::BinPerCol(v, op, map) => {
                let mut v = inputs[*v].view();
                unsafe { map.translate_view(output_coords, &mut v) };
                FusedSpec::BinPerCol(v, *op)
            }
            ProtoFusedSpec::AddRowColProducts(row, col) => {
                FusedSpec::AddRowColProducts(&inputs[*row], &inputs[*col])
            }
            ProtoFusedSpec::AddUnicast(store, v, map) => unsafe {
                let mut view = inputs[*v].view();
                map.translate_view(output_coords, &mut view);
                FusedSpec::AddUnicast(store.wrap_read(&view))
            },
            ProtoFusedSpec::Scaler(scaler) => scaler.as_fused_spec(),
            ProtoFusedSpec::Dequantize { scale, scales, offset, floor } => {
                let [scales, offset] = [scales, offset].map(|by_col| {
                    by_col.as_ref().map(|(v, map)| {
                        let mut v = inputs[*v].view();
                        unsafe { map.translate_view(output_coords, &mut v) };
                        v
                    })
                });
                dequantize_spec(inputs, *scale, scales, offset, *floor)
            }
            ProtoFusedSpec::Store(oss) => unsafe {
                let mut view = output.view_offsetting_mut_unchecked(output_coords);
                FusedSpec::Store(oss[mode].wrap(&mut view))
            },
        };
        fs
    }

    pub fn is_trivial(&self) -> bool {
        match self {
            ProtoFusedSpec::AddMatMul { geo, .. } => geo.k.as_i64().is_some(),
            _ => true,
        }
    }

    pub fn resolve_trivial<'t>(
        &'t self,
        inputs: &'t [TValue],
        output: &mut Tensor,
        _mmm: &dyn MatMatMul,
        mode: usize,
    ) -> FusedSpec<'t> {
        #[allow(clippy::let_and_return)]
        let fs = match self {
            ProtoFusedSpec::AddMatMul { a, b, packings, .. } => unsafe {
                let a = a.trivial_value(inputs);
                let b = b.trivial_value(inputs);
                debug_assert!(packings.len() == 1);
                debug_assert!(packings[0].1.is_none()); // no panel extraction
                #[cfg(debug_assertions)]
                {
                    let (a_packing, b_packing) = &_mmm.packings()[packings[mode].0];
                    debug_assert!(reads(&**a_packing, a.format()));
                    debug_assert!(reads(&**b_packing, b.format()));
                }
                FusedSpec::AddMatMul {
                    a: AsInputValue::Borrowed(a),
                    b: AsInputValue::Borrowed(b),
                    packing: packings[mode].0,
                }
            },
            ProtoFusedSpec::BinScalar(v, op) => FusedSpec::BinScalar(&inputs[*v], *op),
            ProtoFusedSpec::LeakyRelu(v) => FusedSpec::LeakyRelu(&inputs[*v]),
            ProtoFusedSpec::BinPerRow(v, op, _) => {
                let v = inputs[*v].view();
                FusedSpec::BinPerRow(v, *op)
            }
            ProtoFusedSpec::BinPerCol(v, op, _) => {
                let v = inputs[*v].view();
                FusedSpec::BinPerCol(v, *op)
            }
            ProtoFusedSpec::AddRowColProducts(row, col) => {
                FusedSpec::AddRowColProducts(&inputs[*row], &inputs[*col])
            }
            ProtoFusedSpec::AddUnicast(store, v, _) => unsafe {
                let view = inputs[*v].view();
                FusedSpec::AddUnicast(store.wrap_read(&view))
            },
            ProtoFusedSpec::Scaler(scaler) => scaler.as_fused_spec(),
            ProtoFusedSpec::Dequantize { scale, scales, offset, floor } => {
                let [scales, offset] =
                    [scales, offset].map(|by_col| by_col.as_ref().map(|(v, _)| inputs[*v].view()));
                dequantize_spec(inputs, *scale, scales, offset, *floor)
            }
            ProtoFusedSpec::Store(oss) => unsafe {
                FusedSpec::Store(oss[mode].wrap(&mut output.view_mut()))
            },
        };
        fs
    }

    /// Like [`resolve_trivial`], but a `Store` reuses a cached [`OutputStore`]
    /// whose strides/layout are fixed for the output shape, refreshing only its
    /// base pointer from `output`. Everything else defers to [`resolve_trivial`]
    /// (constant operands are already baked into the op, so no per-call work).
    fn resolve_trivial_cached<'t>(
        &'t self,
        inputs: &'t [TValue],
        output: &mut Tensor,
        mmm: &dyn MatMatMul,
        mode: usize,
        store: Option<OutputStore>,
    ) -> FusedSpec<'t> {
        match self {
            ProtoFusedSpec::Store(oss) => unsafe {
                FusedSpec::Store(match store {
                    Some(cached) => cached.with_tensor(&mut output.view_mut()),
                    None => oss[mode].wrap(&mut output.view_mut()),
                })
            },
            _ => self.resolve_trivial(inputs, output, mmm, mode),
        }
    }

    fn check_inputs(&self, inputs: &[&TypedFact]) -> TractResult<()> {
        use ProtoFusedSpec::*;
        match self {
            AddMatMul { a, b, .. } => {
                for operand in [a, b] {
                    if let MatMulOperand::Input(ix) = operand {
                        ensure!(inputs[*ix].is_exotic());
                    }
                }
            }
            BinScalar(v, _)
            | LeakyRelu(v)
            | BinPerCol(v, _, _)
            | BinPerRow(v, _, _)
            | AddUnicast(_, v, _) => {
                ensure!(inputs[*v].datum_type.is_number());
            }
            AddRowColProducts(row, col) => {
                ensure!(inputs[*row].datum_type.is_number());
                ensure!(inputs[*col].datum_type.is_number());
            }
            Dequantize { scale, scales, offset, floor } => {
                let [scales, offset] =
                    [scales, offset].map(|by_col| by_col.as_ref().map(|(v, _)| *v));
                for v in [*scale, scales, offset, *floor].into_iter().flatten() {
                    ensure!(inputs[v].datum_type == f32::datum_type());
                }
            }
            _ => (),
        };
        Ok(())
    }

    fn cost(&self, m: &TDim, n: &TDim, idt: DatumType) -> TVec<(Cost, TDim)> {
        match self {
            ProtoFusedSpec::AddMatMul { geo, .. } => {
                tvec!((Cost::FMA(idt), m.clone() * n * &geo.k))
            }
            _ => tvec!(), /* FIXME maybe */
        }
    }

    /// Collect the C axes this op reads through an output→input mapping — i.e.
    /// the matmul batch axes. `rm_c_axis` only shifts indices past a removed
    /// axis; it assumes none of these is the one being removed, so a fusion that
    /// folds a C axis away must first check it is absent here.
    fn push_mapped_c_axes(&self, out: &mut TVec<usize>) {
        use ProtoFusedSpec::*;
        match self {
            AddMatMul { geo, .. } => {
                out.extend(geo.c_to_a_axis_mapping.0.iter().map(|(c, _)| *c));
                out.extend(geo.c_to_b_axis_mapping.0.iter().map(|(c, _)| *c));
            }
            BinPerRow(_, _, map) | BinPerCol(_, _, map) | AddUnicast(_, _, map) => {
                out.extend(map.0.iter().map(|(c, _)| *c));
            }
            Dequantize { scales, offset, .. } => {
                let by_col = scales.iter().chain(offset);
                out.extend(by_col.flat_map(|(_, map)| map.0.iter().map(|(c, _)| *c)))
            }
            BinScalar(..) | Scaler(..) | AddRowColProducts(_, _) | LeakyRelu(_) | Store(..) => {}
        }
    }

    fn rm_c_axis(&mut self, axis: usize) {
        use ProtoFusedSpec::*;
        match self {
            AddMatMul { geo, .. } => {
                geo.c_to_a_axis_mapping.rm_c_axis(axis);
                geo.c_to_b_axis_mapping.rm_c_axis(axis);
            }
            BinScalar(..) | Scaler(..) | AddRowColProducts(_, _) | LeakyRelu(_) => {}
            BinPerRow(_, _, map) | BinPerCol(_, _, map) | AddUnicast(_, _, map) => {
                map.rm_c_axis(axis)
            }
            Dequantize { scales, offset, .. } => {
                for (_, map) in scales.iter_mut().chain(offset) {
                    map.rm_c_axis(axis)
                }
            }
            Store(oss, ..) => {
                for oss in oss {
                    rm_store_c_axis(oss, axis);
                }
            }
        }
    }
}

/// Whether a kernel that takes `packing` can read panels of `format`.
fn reads(packing: &dyn MMMInputFormat, format: &dyn MMMInputFormat) -> bool {
    use crate::ops::cnn::conv::LazyIm2colParams;
    packing.dyn_eq(format)
        || (packing.is::<PackedFormat>() && packing.r() == format.r())
        || format.downcast_ref::<LazyIm2colParams>().is_some_and(|p| packing.dyn_eq(&*p.format))
}

fn dequantize_spec<'t>(
    inputs: &[TValue],
    scale: Option<usize>,
    scales: Option<TensorView<'t>>,
    offset: Option<TensorView<'t>>,
    floor: Option<usize>,
) -> FusedSpec<'t> {
    let scalar = |ix: usize| unsafe { inputs[ix].as_slice_unchecked::<f32>()[0] };
    FusedSpec::Dequantize {
        scale: scale.map_or(1., scalar),
        scales,
        offset,
        floor: floor.map(scalar),
    }
}

fn rm_store_c_axis(oss: &mut OutputStoreSpec, axis: usize) {
    match oss {
        OutputStoreSpec::View { m_axis, n_axis, .. } => {
            *m_axis = squeeze_c_axis(*m_axis, axis);
            *n_axis = squeeze_c_axis(*n_axis, axis);
        }
        OutputStoreSpec::Strides { .. } => {}
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MapOutputAxisToInput(pub TVec<(usize, usize)>);

impl MapOutputAxisToInput {
    /// Moves `v`'s origin to the input item `output_coords` maps to.
    ///
    /// # Safety
    /// `output_coords` is inside the output, and the mapped coords inside `v`.
    #[inline]
    unsafe fn translate_view(&self, output_coords: &[usize], v: &mut TensorView) {
        for &(out_axis, in_axis) in &self.0 {
            unsafe { v.offset_axis_unchecked(in_axis, *output_coords.get_unchecked(out_axis)) };
        }
    }

    #[inline]
    fn rm_c_axis(&mut self, axis: usize) {
        self.0.retain(|(c, _)| *c != axis);
        for (c, _) in &mut self.0 {
            *c -= (*c > axis) as usize;
        }
    }

    /// Compute a flat index into a PackedMatrixStorage from output coordinates and batch strides.
    #[inline]
    pub fn flat_index(&self, output_coords: &[usize], batch_strides: &[isize]) -> usize {
        self.0
            .iter()
            .map(|&(out_axis, in_axis)| output_coords[out_axis] * batch_strides[in_axis] as usize)
            .sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddMatMulGeometry {
    pub k: TDim,
    pub c_to_a_axis_mapping: MapOutputAxisToInput,
    pub c_to_b_axis_mapping: MapOutputAxisToInput,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptMatMul {
    pub c_fact: TypedFact,
    pub micro_ops: Vec<ProtoFusedSpec>,
    pub mmm: Vec<Box<dyn MatMatMul>>,
    pub mode_picker: ModePicker,
    pub c_m_axis: Option<usize>,
    pub c_n_axis: Option<usize>,
    pub trivial_packing: bool,
    pub trivial_path: bool,
}

impl Op for OptMatMul {
    fn name(&self) -> StaticName {
        "OptMatMul".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let m = self.c_m_axis.map(|ix| &self.c_fact.shape[ix]).unwrap_or(&TDim::Val(1));
        let n = self.c_n_axis.map(|ix| &self.c_fact.shape[ix]).unwrap_or(&TDim::Val(1));
        let mut infos = vec![format!(
            "c_shape:{:?}, c_m_axis:{:?} c_n_axis:{:?} m:{} n:{}",
            self.c_fact, self.c_m_axis, self.c_n_axis, m, n,
        )];
        if let Some(k) = self.guess_k() {
            infos.push(format!("Mult: m:{} k:{} n:{} with {:?}", m, k, n, self.mmm));
        } else {
            infos.push(format!("Mult: {:?}", self.mmm));
        }
        for (mode, mmm) in self.mmm.iter().enumerate() {
            infos.push(format!(
                "Ops: {}",
                self.micro_ops.iter().map(|o| o.format(&**mmm, mode)).join(" >>> ")
            ));
        }
        Ok(infos)
    }

    op_as_typed_op!();
}

/// Per-execution state for [`OptMatMul`]: on the trivial path it caches each
/// micro-op's `Store` [`OutputStore`] layout (strides fixed for the output
/// shape), so only the base pointer is refreshed per call. Constant operands
/// are baked into the op at `fuse()`, so they need no per-call state here.
///
/// Scratch the op manages itself, per session: `space` is one reusable kernel
/// buffer -- only one op evaluates at a time, and it is reallocated whenever the
/// picked kernel cannot use the one already there -- and `stores` memoizes the
/// trivial path's output-store descriptors per node id, since those depend on that
/// node's micro-ops. Thread-local, so nothing here has to be `Send`; a session's
/// entry goes when the plan calls [`EvalOp::drop_session`] on this thread, and its
/// kernel buffer and its emptied `stores` vector are kept to start the thread's
/// next session, so a caller spawning a state per run does not reallocate them.
/// An entry of a session ended on another thread goes at this thread's next eval.
#[derive(Default)]
struct MmmScratch {
    space: Option<Box<dyn tract_linalg::mmm::ScratchSpace>>,
    stores: Vec<Option<Box<StoreMemo>>>,
}

/// The [`OutputStore`]s of one node, and the output shape and kernel they were
/// built for: their strides come from that shape, so a turn of another shape
/// -- a batch axis of another extent, say -- needs its own.
struct StoreMemo {
    c_shape: TVec<usize>,
    mode: usize,
    stores: TVec<Option<OutputStore>>,
}

thread_local! {
    static MMM_SCRATCH: std::cell::RefCell<Vec<(SessionId, MmmScratch)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static SPARE_SCRATCH: std::cell::RefCell<Option<MmmScratch>> =
        const { std::cell::RefCell::new(None) };
    static SCRATCH_REAPER: std::cell::RefCell<SessionReaper> =
        const { std::cell::RefCell::new(SessionReaper::new()) };
}

impl EvalOp for OptMatMul {
    not_out_of_plan!();

    fn eval(&self, ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        MMM_SCRATCH.with_borrow_mut(|per_session| {
            SCRATCH_REAPER
                .with_borrow_mut(|reaper| reaper.reap(|live| per_session.retain(|s| live(s.0))));
            let ix = match per_session.iter().position(|s| s.0 == ctx.session) {
                Some(ix) => ix,
                None => {
                    per_session.push((ctx.session, SPARE_SCRATCH.take().unwrap_or_default()));
                    per_session.len() - 1
                }
            };
            self.eval_with_scratch(ctx, inputs, &mut per_session[ix].1)
        })
    }

    fn drop_session(&self, session: SessionId, _node_id: usize) {
        let scratch = MMM_SCRATCH.with_borrow_mut(|per_session| {
            let ix = per_session.iter().position(|s| s.0 == session)?;
            Some(per_session.swap_remove(ix).1)
        });
        if let Some(mut scratch) = scratch {
            scratch.stores.clear();
            SPARE_SCRATCH.set(Some(scratch));
        }
    }
}

impl OptMatMul {
    fn eval_with_scratch(
        &self,
        ctx: &EvalContext,
        inputs: TVec<TValue>,
        scratch: &mut MmmScratch,
    ) -> TractResult<TVec<TValue>> {
        unsafe {
            let c_shape = self.c_fact.shape.eval_to_usize(ctx.symbols)?;
            let mut c = Tensor::uninitialized_dt(self.c_fact.datum_type, &c_shape)?;
            let m = self.c_m_axis.map(|c_m| c.shape()[c_m]).unwrap_or(1);
            let n = self.c_n_axis.map(|c_n| c.shape()[c_n]).unwrap_or(1);
            let mode = self.mode_picker.pick(n)?;
            let mmm = &*self.mmm[mode];
            let MmmScratch { space, stores } = scratch;
            if !space.as_ref().is_some_and(|s| mmm.can_use_scratch_space(&**s)) {
                *space = Some(mmm.allocate_scratch_space());
            }
            let scratch = space.as_mut().unwrap();
            if self.trivial_path {
                let memo = || StoreMemo {
                    c_shape: c.shape().into(),
                    mode,
                    stores: self
                        .micro_ops
                        .iter()
                        .map(|o| match o {
                            ProtoFusedSpec::Store(oss) => Some(oss[mode].wrap_read(&c.view())),
                            _ => None,
                        })
                        .collect(),
                };
                if stores.len() <= ctx.node_id {
                    stores.resize_with(ctx.node_id + 1, || None);
                }
                let slot = &mut stores[ctx.node_id];
                if !slot
                    .as_ref()
                    .is_some_and(|s| s.c_shape.as_slice() == c.shape() && s.mode == mode)
                {
                    *slot = Some(Box::new(memo()));
                }
                let stores = slot.as_ref().unwrap();
                let uops: TVec<FusedSpec> = self
                    .micro_ops
                    .iter()
                    .zip(stores.stores.iter())
                    .map(|(o, store)| o.resolve_trivial_cached(&inputs, &mut c, mmm, mode, *store))
                    .collect();
                mmm.run_with_scratch_space(m, n, scratch.as_mut(), &uops)?;
                Ok(tvec!(c.into_tvalue()))
            } else {
                let mut uops = vec![FusedSpec::ShiftLeft(0); self.micro_ops.len()];
                let mut looping_shape: TVec<usize> = c_shape.to_smallvec();
                if let Some(ax) = self.c_m_axis {
                    looping_shape[ax] = 1;
                }
                if let Some(ax) = self.c_n_axis {
                    looping_shape[ax] = 1;
                }
                let batches = looping_shape.iter().product::<usize>();
                if m * n >= MIN_JOB_OUTPUT && jobs_fill_executor(batches) {
                    let mut jobs: Vec<Vec<FusedSpec>> = Vec::with_capacity(batches);
                    for c_coords in indices(&*looping_shape) {
                        let coords = c_coords.slice();
                        let ops = self.micro_ops.iter();
                        jobs.push(
                            ops.map(|op| op.resolve(&inputs, coords, &mut c, mmm, mode)).collect(),
                        );
                    }
                    par_jobs(batches, |job| mmm.run(m, n, &jobs[job])).context("In mmm.run")?;
                    drop(jobs);
                    return Ok(tvec!(c.into_tvalue()));
                }
                for c_coords in indices(&*looping_shape) {
                    for ix in 0..self.micro_ops.len() {
                        *uops.get_unchecked_mut(ix) = self.micro_ops.get_unchecked(ix).resolve(
                            &inputs,
                            c_coords.slice(),
                            &mut c,
                            mmm,
                            mode,
                        );
                    }
                    mmm.run_with_scratch_space(m, n, scratch.as_mut(), &uops)
                        .context("In mmm.run_with_scratch_space")?;
                }
                Ok(tvec!(c.into_tvalue()))
            }
        }
    }
}

impl TypedOp for OptMatMul {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(self.c_m_axis.map(|ax| ax < self.c_fact.rank()).unwrap_or(true));
        ensure!(self.c_n_axis.map(|ax| ax < self.c_fact.rank()).unwrap_or(true));
        ensure!(self.trivial_path == self.can_use_trivial_path());
        ensure!(self.mmm.iter().map(|mmm| mmm.internal_type()).all_equal());
        for op in &self.micro_ops {
            op.check_inputs(inputs)?;
        }
        Ok(tvec!(self.c_fact.clone()))
    }

    fn cost(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let mut sums = HashMap::new();
        for op in &self.micro_ops {
            for (cost, count) in op.cost(self.m(), self.n(), self.mmm[0].internal_type()) {
                *sums.entry(cost).or_default() += count;
            }
        }
        let loops = self
            .c_fact
            .shape
            .iter()
            .enumerate()
            .map(|(ix, d)| {
                if Some(ix) == self.c_m_axis || Some(ix) == self.c_n_axis {
                    1.to_dim()
                } else {
                    d.clone()
                }
            })
            .product::<TDim>();
        for s in &mut sums.values_mut() {
            *s *= &loops;
        }
        Ok(sums.into_iter().collect())
    }

    fn fuse(&self, model: &TypedModel, node: &TypedNode) -> TractResult<Option<TypedModelPatch>> {
        use crate::ops;
        if let Some(patch) = self.bake_const_operands(model, node)? {
            return Ok(Some(patch));
        }
        rule_if!(node.outputs.len() == 1);
        rule_if!(node.outputs[0].successors.len() == 1);
        rule_if!(!model.output_outlets()?.contains(&node.id.into()));
        let succ = model.node(node.outputs[0].successors[0].node);
        let mut patch = TypedModelPatch::new(format!("fusing {succ}"));

        if self.dequantize().is_some() {
            // The accumulators are floats from there: no other micro-op applies to them.
            if let Some(patch) = self.fuse_in_dequantize(model, node, succ)? {
                return Ok(Some(patch));
            }
            rule_if!(node_axis_op(model, succ)?.is_some() || succ.op_is::<IntoShape>());
        }

        if let Some(op) = succ.op_as::<ops::binary::TypedBinOp>() {
            rule_if_some!(mut binop = op.0.as_linalg_binop());
            let flipped = succ.inputs[0].node == node.id;
            if flipped {
                binop = binop.flip();
            }
            let other_outlet = succ.inputs[flipped as usize];
            return self.fuse_binary(model, node, patch, other_outlet, binop);
        }
        if let Some(op) = succ.op_as::<ops::binary::OptBinByScalar>() {
            rule_if_some!(mut binop = op.binop.as_linalg_binop());
            let flipped = succ.inputs[0].node == node.id;
            if flipped {
                binop = binop.flip();
            }
            let other_outlet = succ.inputs[flipped as usize];
            return self.fuse_binary(model, node, patch, other_outlet, binop);
        }

        if let Some(op) = succ.op_as::<ops::element_wise::ElementWiseOp>().map(|ew| ew.0.as_ref()) {
            if let Some(op) = op.downcast_ref::<ops::math::QScale>() {
                return self.fuse_op(
                    model,
                    node,
                    patch,
                    vec![ProtoFusedSpec::Scaler(op.scaler)],
                    &[],
                );
            }
            if let Some(op) = op.downcast_ref::<LeakyRelu>() {
                rule_if!(
                    self.mmm
                        .iter()
                        .all(|mmm| mmm.can_fuse(&FusedSpec::LeakyRelu(&tensor0(op.alpha))))
                );
                let alpha = patch.add_const(
                    node.name.to_string() + ".alpha",
                    tensor0(op.alpha).cast_to_dt(self.mmm[0].internal_type())?.into_owned(),
                )?;
                return self.fuse_op(
                    model,
                    node,
                    patch,
                    vec![ProtoFusedSpec::LeakyRelu(node.inputs.len())],
                    &[alpha],
                );
            }
        }
        if succ.op_as::<Cast>().is_some_and(|cast| cast.to == f32::datum_type())
            && self.c_fact.datum_type == i32::datum_type()
            && self.mmm.iter().all(|mmm| {
                mmm.internal_type() == i32::datum_type()
                    && mmm.can_fuse(&FusedSpec::Dequantize {
                        scale: 1.,
                        scales: None,
                        offset: None,
                        floor: None,
                    })
            })
            && let Some(ProtoFusedSpec::Store(stores)) = self.micro_ops.last()
            && stores.iter().all(|s| matches!(s, OutputStoreSpec::View { .. }))
        {
            let dequantize =
                ProtoFusedSpec::Dequantize { scale: None, scales: None, offset: None, floor: None };
            return self.fuse_op(model, node, patch, vec![dequantize], &[]);
        }
        if let Some(cast_to) = succ.op_as::<ops::cast::Cast>().map(|cast| cast.to)
            && (((cast_to.unquantized() == i8::datum_type()
                || cast_to.unquantized() == u8::datum_type())
                && self.c_fact.datum_type == i32::datum_type())
                || self.mmm.iter().all(|m| m.stores().contains(&cast_to)))
            && let Some(ProtoFusedSpec::Store(stores)) = self.micro_ops.last()
        {
            rule_if!(stores.iter().all(|s| !matches!(s, OutputStoreSpec::Strides { .. })));
            let c_fact = cast_to.fact(self.c_fact.shape.clone());
            let mut patch =
                TypedModelPatch::fuse_with_next(model, node, Self { c_fact, ..self.clone() })?;
            patch.dont_apply_twice = Some(format!("Fuse {succ} into {node}"));
            return Ok(Some(patch));
        }
        if let Some(AxisOp::Rm(axis)) = succ.op_as::<ops::AxisOp>() {
            rule_if!(Some(*axis) != self.c_m_axis);
            rule_if!(Some(*axis) != self.c_n_axis);
            let mut new_op = self.clone();
            new_op.c_fact.shape.remove_axis(*axis)?;
            if let Some(c_m_axis) = &mut new_op.c_m_axis {
                *c_m_axis -= (*c_m_axis > *axis) as usize;
            }
            if let Some(c_n_axis) = &mut new_op.c_n_axis {
                *c_n_axis -= (*c_n_axis > *axis) as usize;
            }
            for uop in &mut new_op.micro_ops {
                uop.rm_c_axis(*axis);
            }
            let mut patch = TypedModelPatch::fuse_with_next(model, node, new_op)?;
            patch.dont_apply_twice = Some(format!("Fuse {succ} into {node}"));
            return Ok(Some(patch));
        }
        if let Some(into) = succ.op_as::<IntoShape>()
            && let Some(new_op) = self.absorb_squeeze(into)
        {
            let mut patch = TypedModelPatch::fuse_with_next(model, node, new_op)?;
            patch.dont_apply_twice = Some(format!("Fuse {succ} into {node}"));
            return Ok(Some(patch));
        }
        if succ.outputs.len() == 1
            && let &[next] = &*succ.outputs[0].successors
        {
            let next_node = model.node(next.node);
            if let Some(into) = next_node.op_as::<IntoShape>()
                && let Some(new_op) = self.absorb_squeeze(into)
                && let Some(squeeze) = node_axis_op(model, next_node)?
                && let Some(mut patch) = hoist_axis_op(model, next_node, |patch, input, op| {
                    rule_if!(input == node.id.into() && op == squeeze);
                    let inputs = patch.taps(model, &node.inputs)?;
                    Ok(Some(patch.wire_node(&node.name, new_op, &inputs)?[0]))
                })?
            {
                patch.dont_apply_twice = Some(format!("Reach {next_node} into {node}"));
                return Ok(Some(patch));
            }
            if node_axis_op(model, succ)?.is_some()
                && (next_node.op_is::<Cast>()
                    || next_node.op_as::<ops::binary::TypedBinOp>().is_some_and(|op| {
                        op.0.as_linalg_binop().is_some_and(|b| b.fuses_into_mmm())
                    }))
            {
                return sink_axis_op(model, succ);
            }
        }
        if let Some(op) = succ.op_as::<ops::binary::OptBinUnicast>() {
            let in_1_fact = model.outlet_fact(succ.inputs[0])?;
            let in_2_fact = model.outlet_fact(succ.inputs[1])?;
            if op.binop.is::<ops::math::Add>()
                && self.mmm.len() == 1
                && in_1_fact.without_value() == in_2_fact.without_value()
            {
                let other_slot = 1 - node.outputs[0].successors[0].slot;
                let other_input = succ.inputs[other_slot];
                let other_input = patch.tap_model(model, other_input)?;
                let other_fact = patch.outlet_fact(other_input)?;

                if other_fact.shape == self.c_fact.shape {
                    let other_storage = unsafe { self.mmm[0].c_view(self.c_m_axis, self.c_n_axis) };
                    let mapping =
                        MapOutputAxisToInput((0..other_fact.rank()).map(|x| (x, x)).collect());
                    return self.fuse_op(
                        model,
                        node,
                        patch,
                        vec![ProtoFusedSpec::AddUnicast(other_storage, node.inputs.len(), mapping)],
                        &[other_input],
                    );
                }
            } else {
                rule_if_some!(mut binop = op.binop.as_linalg_binop());
                let flipped = succ.inputs[0].node == node.id;
                if flipped {
                    binop = binop.flip();
                }
                let other_outlet = succ.inputs[flipped as usize];
                return self.fuse_binary(model, node, patch, other_outlet, binop);
            }
        };
        Ok(None)
    }

    as_op!();
}

impl OptMatMul {
    pub fn new(
        mmm: Vec<Box<dyn MatMatMul>>,
        mode_picker: ModePicker,
        c_fact: TypedFact,
        c_m_axis: Option<usize>,
        c_n_axis: Option<usize>,
        micro_ops: Vec<ProtoFusedSpec>,
        trivial_packing: bool,
    ) -> TractResult<Self> {
        if let Some(m) = c_m_axis {
            ensure!(m < c_fact.rank());
        }
        if let Some(n) = c_n_axis {
            ensure!(n < c_fact.rank());
        }
        let mut it = OptMatMul {
            mmm,
            mode_picker,
            c_fact,
            c_m_axis,
            c_n_axis,
            micro_ops,
            trivial_path: false,
            trivial_packing,
        };
        it.update_trivial_path();
        Ok(it)
    }

    // for auditing only (may return None if no AddMatMul is found)
    pub fn guess_k(&self) -> Option<TDim> {
        self.micro_ops
            .iter()
            .find_map(
                |o| {
                    if let ProtoFusedSpec::AddMatMul { geo, .. } = o { Some(geo) } else { None }
                },
            )
            .map(|geo| geo.k.clone())
    }

    #[inline]
    pub fn m(&self) -> &TDim {
        self.c_m_axis.map(|ax| &self.c_fact.shape[ax]).unwrap_or(&TDim::Val(1))
    }

    #[inline]
    pub fn n(&self) -> &TDim {
        self.c_n_axis.map(|ax| &self.c_fact.shape[ax]).unwrap_or(&TDim::Val(1))
    }

    fn update_trivial_path(&mut self) {
        self.trivial_path = self.can_use_trivial_path();
    }

    /// If `into` is a pure unit-axis squeeze of this op's (concrete) output,
    /// return a clone whose store produces the squeezed shape directly. A
    /// squeezed m or n axis becomes `None` on the clone. `None` when the reshape
    /// can't be absorbed.
    fn absorb_squeeze(&self, into: &IntoShape) -> Option<Self> {
        if into.strides != Tensor::natural_strides(&into.dims) {
            return None;
        }
        let old = self.c_fact.shape.as_concrete()?;
        let removed = pure_squeeze_removed(old, &into.dims)?;
        // A non-unit matmul batch axis (e.g. grouped conv) makes the packed
        // inputs per-batch; folding any axis then desyncs that batch indexing.
        // Only fuse when every batch axis is trivial (size 1).
        let mut batch_axes: TVec<usize> = tvec!();
        self.micro_ops.iter().for_each(|uop| uop.push_mapped_c_axes(&mut batch_axes));
        if batch_axes.iter().any(|ax| old.get(*ax).copied().unwrap_or(1) > 1) {
            return None;
        }
        let mut new_op = self.clone();
        for axis in removed.iter().rev() {
            new_op.c_fact.shape.remove_axis(*axis).ok()?;
            new_op.c_m_axis = squeeze_c_axis(new_op.c_m_axis, *axis);
            new_op.c_n_axis = squeeze_c_axis(new_op.c_n_axis, *axis);
            for uop in &mut new_op.micro_ops {
                uop.rm_c_axis(*axis);
            }
        }
        Some(new_op)
    }

    fn can_use_trivial_path(&self) -> bool {
        self.c_fact.shape.is_concrete()
            && self.c_fact.shape.iter().enumerate().all(|(ax, dim)| {
                Some(ax) == self.c_m_axis || Some(ax) == self.c_n_axis || dim.is_one()
            })
            && self.trivial_packing
            && self.micro_ops.iter().all(|o| o.is_trivial())
    }

    /// Bake matmul operands that are fed by a constant, non-batched input into
    /// the op as [`MatMulOperand::Const`], dropping the corresponding graph
    /// input. Runs once the packing has const-folded so the operand's outlet
    /// carries a packed `konst`. Returns a patch that rewires the node with the
    /// remaining inputs, or `None` if nothing is bakeable.
    fn bake_const_operands(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        let bakeable = |operand: &MatMulOperand, mapping: &MapOutputAxisToInput| -> bool {
            if let MatMulOperand::Input(i) = operand {
                mapping.0.is_empty()
                    && model.outlet_fact(node.inputs[*i]).is_ok_and(|f| {
                        f.konst
                            .as_ref()
                            .and_then(|k| k.try_storage_as::<PackedMatrixStorage>().ok())
                            .is_some()
                    })
            } else {
                false
            }
        };
        let mut baked: TVec<usize> = tvec!();
        for op in &self.micro_ops {
            if let ProtoFusedSpec::AddMatMul { geo, a, b, .. } = op {
                if bakeable(a, &geo.c_to_a_axis_mapping) {
                    let MatMulOperand::Input(i) = a else { unreachable!() };
                    baked.push(*i);
                }
                if bakeable(b, &geo.c_to_b_axis_mapping) {
                    let MatMulOperand::Input(i) = b else { unreachable!() };
                    baked.push(*i);
                }
            }
        }
        if baked.is_empty() {
            return Ok(None);
        }
        baked.sort();
        baked.dedup();
        let remap: Vec<Option<usize>> = {
            let mut ni = 0;
            (0..node.inputs.len())
                .map(|i| {
                    (!baked.contains(&i)).then(|| {
                        let cur = ni;
                        ni += 1;
                        cur
                    })
                })
                .collect()
        };
        let const_value = |i: usize| -> TractResult<Box<dyn MMMInputValue>> {
            let konst = model.outlet_fact(node.inputs[i])?.konst.clone().unwrap();
            Ok(dyn_clone::clone_box(konst.try_storage_as::<PackedMatrixStorage>()?.value()))
        };
        let map_operand = |operand: &MatMulOperand| -> TractResult<MatMulOperand> {
            Ok(match operand {
                MatMulOperand::Input(i) if baked.contains(i) => {
                    MatMulOperand::Const(const_value(*i)?)
                }
                MatMulOperand::Input(i) => MatMulOperand::Input(remap[*i].unwrap()),
                MatMulOperand::Const(v) => MatMulOperand::Const(v.clone()),
            })
        };
        let micro_ops = self
            .micro_ops
            .iter()
            .map(|op| -> TractResult<ProtoFusedSpec> {
                use ProtoFusedSpec::*;
                Ok(match op {
                    AddMatMul { geo, a, b, packings } => AddMatMul {
                        geo: geo.clone(),
                        a: map_operand(a)?,
                        b: map_operand(b)?,
                        packings: packings.clone(),
                    },
                    BinScalar(v, op) => BinScalar(remap[*v].unwrap(), *op),
                    LeakyRelu(v) => LeakyRelu(remap[*v].unwrap()),
                    BinPerRow(v, op, m) => BinPerRow(remap[*v].unwrap(), *op, m.clone()),
                    BinPerCol(v, op, m) => BinPerCol(remap[*v].unwrap(), *op, m.clone()),
                    AddRowColProducts(r, c) => {
                        AddRowColProducts(remap[*r].unwrap(), remap[*c].unwrap())
                    }
                    AddUnicast(s, v, m) => AddUnicast(*s, remap[*v].unwrap(), m.clone()),
                    Scaler(s) => Scaler(*s),
                    Dequantize { scale, scales, offset, floor } => Dequantize {
                        scale: scale.map(|v| remap[v].unwrap()),
                        scales: scales.as_ref().map(|(v, m)| (remap[*v].unwrap(), m.clone())),
                        offset: offset.as_ref().map(|(v, m)| (remap[*v].unwrap(), m.clone())),
                        floor: floor.map(|v| remap[v].unwrap()),
                    },
                    Store(o) => Store(o.clone()),
                })
            })
            .collect::<TractResult<Vec<_>>>()?;
        let new_op = OptMatMul { micro_ops, ..self.clone() };
        let kept: TVec<OutletId> =
            (0..node.inputs.len()).filter(|i| !baked.contains(i)).map(|i| node.inputs[i]).collect();
        let mut patch = TypedModelPatch::new(format!("bake const operands into {}", node.name));
        let taps = patch.taps(model, &kept)?;
        let output = patch.wire_node(&node.name, new_op, &taps)?;
        patch.shunt_outside(model, node.id.into(), output[0])?;
        Ok(Some(patch))
    }

    fn dequantize(&self) -> Option<&ProtoFusedSpec> {
        self.micro_ops
            .iter()
            .rev()
            .nth(1)
            .filter(|o| matches!(o, ProtoFusedSpec::Dequantize { .. }))
    }

    /// Takes in the scale, a single one or one for each column, the offset along n or the floor that
    /// `succ` applies to dequantized items, in that order, or a chain of them. A reshape of the rows
    /// before `succ` goes after the product.
    fn fuse_in_dequantize(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        succ: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        use crate::ops::binary::{OptBinByScalar, OptBinChain, OptBinUnicast, TypedBinOp};
        rule_if_some!(
            ProtoFusedSpec::Dequantize { scale, scales, offset, floor } = self.dequantize()
        );
        let (mut scale, mut floor) = (*scale, *floor);
        let (mut scales, mut offset) = (scales.clone(), offset.clone());
        let mut slot = node.outputs[0].successors[0].slot;
        let mut succ = succ;
        let reshape = succ.op_as::<IntoShape>();
        if let Some(reshape) = reshape {
            rule_if!(reshape.strides == Tensor::natural_strides(&reshape.dims));
            rule_if!(self.c_n_axis == Some(self.c_fact.rank() - 1));
            rule_if!(reshape.dims.last().map(|d| d.to_dim()).as_ref() == self.c_fact.shape.last());
            rule_if!(!model.output_outlets()?.contains(&succ.id.into()));
            rule_if_let!([next] = &*succ.outputs[0].successors);
            slot = next.slot;
            succ = model.node(next.node);
        }
        let shape = model.outlet_fact(succ.inputs[slot])?.shape.clone();
        let steps: TVec<(BinOp, OutletId)> = if let Some(chain) = succ.op_as::<OptBinChain>() {
            rule_if!(slot == 0);
            chain.steps.iter().map(|s| s.linalg_op).zip(succ.inputs[1..].iter().copied()).collect()
        } else {
            let binop = if let Some(op) = succ.op_as::<TypedBinOp>() {
                op.0.as_linalg_binop()
            } else if let Some(op) = succ.op_as::<OptBinByScalar>() {
                op.binop.as_linalg_binop()
            } else if let Some(op) = succ.op_as::<OptBinUnicast>() {
                op.binop.as_linalg_binop()
            } else {
                None
            };
            rule_if_some!(binop = binop);
            tvec!((binop, succ.inputs[1 - slot]))
        };
        rule_if!(succ.outputs[0].fact.shape == shape);
        let n_axis = if reshape.is_some() { Some(shape.rank() - 1) } else { self.c_n_axis };
        let mut others = tvec!();
        for (binop, other) in steps {
            let fact = model.outlet_fact(other)?;
            rule_if!(fact.datum_type == f32::datum_type() && other != succ.inputs[slot]);
            let input = node.inputs.len() + others.len();
            let is_scalar = fact.shape.volume().is_one();
            let by_col = n_axis.filter(|&axis| {
                fact.shape.rank() == shape.rank()
                    && fact.shape[axis] == shape[axis]
                    && fact.shape[axis] == fact.shape.volume()
            });
            let by_col = by_col.zip(self.c_n_axis);
            let by_col =
                by_col.map(|(axis, c_axis)| (input, MapOutputAxisToInput(tvec!((c_axis, axis)))));
            match binop {
                BinOp::Mul => {
                    let first = scale.is_none() && scales.is_none();
                    rule_if!(first && offset.is_none() && floor.is_none());
                    if is_scalar {
                        scale = Some(input);
                    } else {
                        rule_if!(by_col.is_some());
                        scales = by_col;
                    }
                }
                BinOp::Add => {
                    rule_if!(offset.is_none() && floor.is_none() && by_col.is_some());
                    offset = by_col;
                }
                BinOp::Max if is_scalar => {
                    rule_if!(floor.is_none());
                    floor = Some(input);
                }
                _ => return Ok(None),
            }
            others.push(other);
        }
        let mut patch = TypedModelPatch::new(format!("fusing {succ} in dequantization"));
        let others = patch.taps(model, &others)?;
        let mut new_op = self.clone();
        let dequantize = new_op.micro_ops.len() - 2;
        new_op.micro_ops[dequantize] = ProtoFusedSpec::Dequantize { scale, scales, offset, floor };
        new_op.update_trivial_path();
        let mut inputs = patch.taps(model, &node.inputs)?;
        inputs.extend(others);
        let output = if let Some(reshape) = reshape {
            let product = patch.wire_node(&node.name, new_op, &inputs)?;
            patch.wire_node(&succ.name, reshape.clone(), &product)?
        } else {
            patch.wire_node(&succ.name, new_op, &inputs)?
        };
        patch.shunt_outside(model, succ.id.into(), output[0])?;
        Ok(Some(patch))
    }

    fn fuse_op(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        mut patch: TypedModelPatch,
        fused_micro_op: Vec<ProtoFusedSpec>,
        additional_inputs: &[OutletId],
    ) -> TractResult<Option<TypedModelPatch>> {
        let succ = model.node(node.outputs[0].successors[0].node);
        let mut new_op = self.clone();
        let before_last = new_op.micro_ops.len() - 1..new_op.micro_ops.len() - 1;
        new_op.micro_ops.splice(before_last, fused_micro_op);
        new_op.c_fact = succ.outputs[0].fact.clone();
        new_op.update_trivial_path();
        let mut inputs = patch.taps(model, &node.inputs)?;
        inputs.extend(additional_inputs.iter().cloned());
        let output = patch.wire_node(&succ.name, new_op, &inputs)?;
        patch.shunt_outside(model, succ.id.into(), output[0])?;
        Ok(Some(patch))
    }

    fn fuse_binary(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        mut patch: TypedModelPatch,
        value: OutletId,
        binop: BinOp,
    ) -> TractResult<Option<TypedModelPatch>> {
        rule_if!(binop.fuses_into_mmm());
        let fact = model.outlet_fact(value)?;
        let mut v = patch.tap_model(model, value)?;
        if fact.datum_type != self.mmm[0].internal_type() {
            v = patch.wire_node(
                format!("{}.cast-input-{}", node.name, node.inputs.len()),
                cast(self.mmm[0].internal_type()),
                &[v],
            )?[0];
        }
        let value = node.inputs.len();
        let additional_input = tvec!(v);
        if fact.shape.volume() == 1.to_dim() {
            return self.fuse_op(
                model,
                node,
                patch,
                vec![ProtoFusedSpec::BinScalar(value, binop)],
                &additional_input,
            );
        }
        let other_shape = fact.shape.to_owned();
        if self.c_m_axis.is_some_and(|ax| {
            other_shape[ax] == self.c_fact.shape[ax] && other_shape[ax] == other_shape.volume()
        }) {
            return self.fuse_op(
                model,
                node,
                patch,
                vec![ProtoFusedSpec::BinPerRow(
                    value,
                    binop,
                    MapOutputAxisToInput(tvec!((self.c_m_axis.unwrap(), self.c_m_axis.unwrap()))),
                )],
                &additional_input,
            );
        }
        if self.c_n_axis.is_some_and(|ax| {
            other_shape[ax] == self.c_fact.shape[ax] && other_shape[ax] == other_shape.volume()
        }) {
            return self.fuse_op(
                model,
                node,
                patch,
                vec![ProtoFusedSpec::BinPerCol(
                    value,
                    binop,
                    MapOutputAxisToInput(tvec!((self.c_n_axis.unwrap(), self.c_n_axis.unwrap()))),
                )],
                &additional_input,
            );
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::einsum::EinSum;
    use crate::ops::math::{add, max, mul};

    // Large enough for the AMX kernel to be chosen.
    const K: usize = 256;
    const N: usize = 96;

    /// A quantized product cast to floats, then through each of `floats` in turn: "mul" by a
    /// scale, "add" of a bias, "max" with a floor.
    fn dequantized(floats: &[&str], m: usize, bias_shape: &[usize]) -> TractResult<TypedModel> {
        let (k, n) = (K, N);
        let mut model = TypedModel::default();
        let a = model.add_source("a", i8::fact([m, k]))?;
        let scale = model.add_source("scale", f32::fact([1, 1]))?;
        let scales = (0..n).map(|i| 0.001 + i as f32 * 0.0001).collect::<Vec<_>>();
        let scales = model.add_const("scales", Tensor::from_shape(&[1, n], &scales)?)?;
        let b = (0..k * n).map(|i| (i * 31 % 255) as i32 - 127).map(|x| x as i8);
        let b = model.add_const("b", Tensor::from_shape(&[k, n], &b.collect::<Vec<_>>())?)?;
        let bias = (0..bias_shape.iter().product::<usize>()).map(|i| (i % 200) as f32 * 3. - 250.);
        let bias = Tensor::from_shape(bias_shape, &bias.collect::<Vec<_>>())?;
        let bias = model.add_const("bias", bias)?;
        let floor = model.add_const("floor", tensor2(&[[0f32]]))?;
        let op = EinSum::new("mk,kn->mn".parse()?, i32::datum_type());
        let mut wire = model.wire_node("product", op, &[a, b])?[0];
        wire = model.wire_node("cast", cast(f32::datum_type()), &[wire])?[0];
        for name in floats {
            let (op, other) = match *name {
                "mul" => (mul(), scale),
                "mul by column" => (mul(), scales),
                "add" => (add(), bias),
                _ => (max(), floor),
            };
            wire = model.wire_node(*name, op, &[wire, other])?[0];
        }
        model.select_output_outlets(&[wire])?;
        Ok(model)
    }

    #[test]
    fn fused_dequantization_changes_no_result() -> TractResult<()> {
        let mut fused = 0;
        for (floats, m, bias_shape) in [
            (&[][..], 64, [1, N]),
            (&["mul"], 64, [1, N]),
            (&["mul", "add"], 64, [1, N]),
            (&["mul", "add", "max"], 64, [1, N]),
            (&["mul", "add", "max"], 65, [1, N]),
            (&["mul by column"], 64, [1, N]),
            (&["mul by column", "add", "max"], 65, [1, N]),
            // Biases that are not along n.
            (&["mul", "add", "max"], 96, [96, 1]),
            (&["mul", "add", "max"], 64, [1, 1]),
            (&["mul", "add", "max"], 64, [64, N]),
            // Other orders.
            (&["add", "mul"], 64, [1, N]),
            (&["max", "mul"], 64, [1, N]),
            (&["max", "add"], 64, [1, N]),
        ] {
            let a = (0..m * K).map(|i| ((i * 17 % 251) as i32 - 125) as i8).collect::<Vec<_>>();
            let a = Tensor::from_shape(&[m, K], &a)?.into_tvalue();
            let inputs = tvec!(a, tensor2(&[[0.0013f32]]).into_tvalue());
            let model = dequantized(floats, m, &bias_shape)?;
            let expected = model.clone().into_runnable()?.run(inputs.clone())?;
            let optimized = model.into_optimized()?;
            let product = optimized.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).unwrap();
            let takes_it = product.mmm.iter().all(|mmm| {
                mmm.can_fuse(&FusedSpec::Dequantize {
                    scale: 1.,
                    scales: None,
                    offset: None,
                    floor: None,
                })
            });
            ensure!(product.dequantize().is_some() == takes_it);
            fused += takes_it as usize;
            if takes_it
                && bias_shape == [1, N]
                && floats.first().is_none_or(|f| f.starts_with("mul"))
            {
                ensure!(!optimized.nodes.iter().any(|n| n.op.name().starts_with("OptBin")));
            }
            let found = optimized.into_runnable()?.run(inputs)?;
            found[0].close_enough(&expected[0], Approximation::Exact)?;
        }
        if tract_linalg::isa::native().has(tract_linalg::isa::Isa::X86_64AmxInt8) {
            ensure!(fused == 13);
        }
        Ok(())
    }

    /// The rows of a product are often those of several axes, back to them before the floats.
    #[test]
    fn dequantization_is_fused_through_a_reshape_of_rows() -> TractResult<()> {
        const M: usize = 64;
        for (shape, fused) in
            [(&[4, 16, N][..], true), (&[2, 2, 16, N], true), (&[M, 2, N / 2], false)]
        {
            let mut model = dequantized(&[], M, &[1, N])?;
            let product = model.output_outlets()?[0];
            let to = shape.iter().map(|d| d.to_dim()).collect();
            let reshape = AxisOp::Reshape(0, tvec!(M.to_dim(), N.to_dim()), to);
            let mut wire = model.wire_node("reshape", reshape, &[product])?[0];
            let n = *shape.last().unwrap();
            let mut by_column = vec![1; shape.len()];
            *by_column.last_mut().unwrap() = n;
            let scales = (0..n).map(|i| 0.001 + i as f32 * 0.0001).collect::<Vec<_>>();
            let scales = Tensor::from_shape(&by_column, &scales)?.into_tvalue();
            // The reshape would be moved after a constant.
            let by_columns = model.add_source("by column", f32::fact(&by_column))?;
            wire = model.wire_node("mul", mul(), &[wire, by_columns])?[0];
            let bias = (0..n).map(|i| i as f32 - 20.).collect::<Vec<_>>();
            let bias = model.add_const("biases", Tensor::from_shape(&by_column, &bias)?)?;
            wire = model.wire_node("add", add(), &[wire, bias])?[0];
            model.select_output_outlets(&[wire])?;
            let a = (0..M * K).map(|i| ((i * 17 % 251) as i32 - 125) as i8).collect::<Vec<_>>();
            let a = Tensor::from_shape(&[M, K], &a)?.into_tvalue();
            let inputs = tvec!(a, tensor2(&[[0.0013f32]]).into_tvalue(), scales);
            let expected = model.clone().into_runnable()?.run(inputs.clone())?;
            let optimized = model.into_optimized()?;
            let product = optimized.nodes.iter().find_map(|n| n.op_as::<OptMatMul>()).unwrap();
            let takes_them = matches!(
                product.dequantize(),
                Some(ProtoFusedSpec::Dequantize { scales: Some(_), offset: Some(_), .. })
            );
            if tract_linalg::isa::native().has(tract_linalg::isa::Isa::X86_64AmxInt8) {
                ensure!(takes_them == fused);
            }
            let found = optimized.into_runnable()?.run(inputs)?;
            found[0].close_enough(&expected[0], Approximation::Exact)?;
        }
        Ok(())
    }
}
