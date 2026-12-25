use crate::internal::*;

/// How a padded region is filled. A `Constant` value carries a single element
/// in the datum type the model builder gave it, f32 for a float graph, and no
/// pass retypes it: a consumer casts it to the datum type of the tensor it pads.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PadMode {
    Constant(Arc<Tensor>),
    Reflect,
    Edge,
}

impl Default for PadMode {
    fn default() -> PadMode {
        PadMode::Constant(Arc::new(0.0f32.into()))
    }
}

#[derive(Debug, Clone, new, Default, Hash, PartialEq, Eq)]
pub struct Pad {
    pub pads: Vec<(usize, usize)>,
    pub mode: PadMode,
}

impl Pad {
    fn eval_t<T>(&self, input_tensor: TValue) -> TractResult<TValue>
    where
        T: Copy + Datum,
    {
        use tract_ndarray::*;
        let input = input_tensor.to_plain_array_view::<T>()?;
        let output_shape: Vec<usize> =
            input.shape().iter().zip(self.pads.iter()).map(|(&d, &(a, b))| d + a + b).collect();
        let element = match &self.mode {
            PadMode::Constant(f) => f.cast_to_scalar::<T>()?,
            _ => T::default(),
        };
        let mut output = ArrayD::<T>::from_elem(output_shape, element);
        let slice_spec: Vec<SliceInfoElem> = self
            .pads
            .iter()
            .map(|&(a, b)| SliceInfoElem::Slice {
                start: a as isize,
                end: if b != 0 { Some(-(b as isize)) } else { None },
                step: 1,
            })
            .collect();
        let slice_info = SliceInfo::<_, IxDyn, IxDyn>::try_from(slice_spec).unwrap();
        output.slice_mut(slice_info.as_ref()).assign(&input);
        if self.mode == PadMode::Reflect || self.mode == PadMode::Edge {
            for (ax, &(bef, aft)) in self.pads.iter().enumerate() {
                let axis = Axis(ax);
                let dim = output.shape()[ax];
                {
                    let (mut pad, data) = output.view_mut().split_at(axis, bef);
                    for i in 0..bef {
                        let mut target = pad.slice_axis_mut(axis, Slice::from(i..i + 1));
                        let source_slice = match self.mode {
                            PadMode::Edge => 0,
                            PadMode::Reflect => bef - i,
                            _ => panic!(),
                        };
                        let source =
                            data.slice_axis(axis, Slice::from(source_slice..source_slice + 1));
                        target.assign(&source);
                    }
                }
                {
                    let (data, mut pad) = output.view_mut().split_at(axis, dim - aft);
                    for i in 0..aft {
                        let mut target = pad.slice_axis_mut(axis, Slice::from(i..i + 1));
                        let source_slice = match self.mode {
                            PadMode::Edge => dim - aft - 1,
                            PadMode::Reflect => dim - aft - 2 - i,
                            _ => panic!(),
                        };
                        let source =
                            data.slice_axis(axis, Slice::from(source_slice..source_slice + 1));
                        target.assign(&source);
                    }
                }
            }
        }
        let mut output = output.into_tensor();
        unsafe { output.set_datum_type(input_tensor.datum_type()) }
        Ok(output.into_tvalue())
    }

    /// Constant padding of a plain, unquantized copy tensor, row by row across the executor. A
    /// row spans the axes from the innermost padded one on: past its own padding, it is
    /// contiguous on both sides.
    fn eval_constant_runs(&self, input: &Tensor, value: &Tensor) -> TractResult<Tensor> {
        let Some(last) = self.pads.iter().rposition(|&p| p != (0, 0)) else {
            return Ok(input.clone());
        };
        let dt = input.datum_type();
        let shape = input.shape();
        let output_shape: TVec<usize> =
            shape.iter().zip(&self.pads).map(|(&d, &(a, b))| d + a + b).collect();
        let mut output = unsafe { Tensor::uninitialized_dt(dt, &output_shape)? };
        if output.len() == 0 {
            return Ok(output);
        }
        let blank = value.cast_to_dt(dt)?.broadcast_scalar_to_shape(&output_shape[last..])?;
        let blank = blank.as_bytes();
        let item = output_shape[last + 1..].iter().product::<usize>() * dt.size_of();
        let (before, run) = (self.pads[last].0 * item, shape[last] * item);
        let src = input.as_bytes();
        let elems = output.len();
        tract_linalg::multithread::par_chunks_mut(
            output.as_bytes_mut(),
            blank.len(),
            elems,
            |first, chunk| {
                for (ix, dst) in chunk.chunks_exact_mut(blank.len()).enumerate() {
                    let Some(row) = self.input_row(first + ix, &shape[..last]) else {
                        dst.copy_from_slice(blank);
                        continue;
                    };
                    let (head, tail) = (before, before + run);
                    dst[..head].copy_from_slice(&blank[..head]);
                    dst[head..tail].copy_from_slice(&src[row * run..][..run]);
                    dst[tail..].copy_from_slice(&blank[tail..]);
                }
                Ok(())
            },
        )?;
        Ok(output)
    }

    /// The row of the input that goes in row `row` of the output, None if that one is padding.
    /// `outer` is the shape of the input down to the rows.
    fn input_row(&self, mut row: usize, outer: &[usize]) -> Option<usize> {
        let (mut input_row, mut stride) = (0, 1);
        for (&dim, &(before, after)) in outer.iter().zip(&self.pads).rev() {
            let padded = before + dim + after;
            let at = (row % padded).checked_sub(before).filter(|at| *at < dim)?;
            input_row += at * stride;
            stride *= dim;
            row /= padded;
        }
        Some(input_row)
    }
}

impl Op for Pad {
    fn name(&self) -> StaticName {
        "Pad".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("Mode: {:?}, pads: {:?})", self.mode, self.pads,)])
    }

    op_as_typed_op!();
}

impl EvalOp for Pad {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let dt = input.datum_type();
        if let PadMode::Constant(value) = &self.mode
            && value.rank() == 0
            && dt.is_copy()
            && !dt.is_quantized()
            && input.is_plain_ram()
        {
            return Ok(tvec!(self.eval_constant_runs(&input, value)?.into_tvalue()));
        }
        Ok(tvec!(dispatch_numbers!(Self::eval_t(dt)(self, input))?))
    }
}

impl TypedOp for Pad {
    as_op!();

    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        let mut fact = inputs[0].without_value();
        if self.pads.len() != fact.rank() {
            bail!("Inconsistent pad: input of rank {}, pads are: {:?}", fact.rank(), self.pads);
        }
        for (ix, (b, e)) in self.pads.iter().enumerate() {
            fact.shape.set(ix, fact.shape[ix].clone() + *b + *e);
        }
        Ok(tvec!(fact))
    }

    fn input_roi(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TVec<Option<TDim>>>> {
        let output_fact = model.outlet_fact(OutletId::new(node.id, 0))?;
        rule_if_some!(roi = &output_fact.region_of_interest);
        // For each padded axis, substitute 🎯axis → 🎯axis - before
        let mut input_roi = roi.clone();
        for (axis, &(before, _)) in self.pads.iter().enumerate() {
            if before == 0 {
                continue;
            }
            if let Some(sym) = input_roi
                .symbols()
                .into_iter()
                .find(|s| crate::ops::logic::sym_to_coord_axis(s) == Some(axis))
            {
                let shifted = TDim::Sym(sym.clone()) - TDim::Val(before as i64);
                input_roi = input_roi.substitute(&sym, &shifted).unwrap_or(input_roi);
            }
        }
        Ok(Some(tvec![Some(input_roi)]))
    }

    fn axes_mapping(
        &self,
        inputs: &[&TypedFact],
        outputs: &[&TypedFact],
    ) -> TractResult<AxesMapping> {
        let mut result = AxesMapping::disconnected(inputs, outputs)?;
        for (ix, pads) in self.pads.iter().enumerate() {
            if pads == &(0, 0) {
                result = result.linking((InOut::In(0), ix), (InOut::Out(0), ix))?;
            }
        }
        Ok(result)
    }

    fn change_axes(
        &self,
        model: &TypedModel,
        node: &TypedNode,
        io: InOut,
        change: &AxisOp,
    ) -> TractResult<Option<AxisChangeConsequence>> {
        let mut new_op = self.clone();
        if let (InOut::In(0), AxisOp::Rm(ix)) = (io, change)
            && new_op.pads.remove(*ix) == (0, 0)
        {
            return Ok(Some(AxisChangeConsequence::new(
                model,
                node,
                Some(Box::new(new_op)),
                change,
            )));
        }
        if let (InOut::In(0), AxisOp::Add(ix)) = (io, change) {
            new_op.pads.insert(*ix, (0, 0));
            return Ok(Some(AxisChangeConsequence::new(
                model,
                node,
                Some(Box::new(new_op)),
                change,
            )));
        }
        if let AxisOp::Move(from, to) = change {
            let pads = new_op.pads.remove(*from);
            new_op.pads.insert(*to, pads);
            return Ok(Some(AxisChangeConsequence::new(
                model,
                node,
                Some(Box::new(new_op)),
                change,
            )));
        }
        Ok(None)
    }

    fn declutter(
        &self,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<TypedModelPatch>> {
        if self.pads.iter().all(|p| p.0 == 0 && p.1 == 0) {
            TypedModelPatch::shunt_one_op(model, node)
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_carries_an_axis_move() -> TractResult<()> {
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact([1, 4, 5, 3]))?;
        let x = model.wire_node("to_nchw", AxisOp::Move(3, 1), &[x])?;
        let pad = Pad { pads: vec![(0, 0), (0, 2), (1, 0), (0, 1)], mode: PadMode::Edge };
        let x = model.wire_node("pad", pad, &x)?;
        let y = model.wire_node("to_nhwc", AxisOp::Move(1, 3), &x)?;
        model.select_output_outlets(&y)?;
        let decluttered = model.clone().into_decluttered()?;
        assert!(decluttered.nodes.iter().all(|n| !n.op_is::<AxisOp>()), "{decluttered}");
        let pad = decluttered.nodes.iter().find_map(|n| n.op_as::<Pad>()).unwrap();
        assert_eq!(pad.pads, vec![(0, 0), (1, 0), (0, 1), (0, 2)]);
        let input =
            Tensor::from_shape(&[1, 4, 5, 3], &(0..60).map(|i| i as f32).collect::<Vec<_>>())?;
        let expected = model.into_runnable()?.run(tvec![input.clone().into()])?;
        let got = decluttered.into_runnable()?.run(tvec![input.into()])?;
        expected[0].close_enough(&got[0], false)
    }

    #[test]
    fn constant_padding_by_rows_matches_the_general_one() -> TractResult<()> {
        let multithread = tract_linalg::multithread::Executor::multithread(3);
        for (shape, pads) in [
            (&[2, 3, 4, 5][..], vec![(0, 0), (1, 2), (0, 1), (2, 0)]),
            (&[2, 3, 4, 5], vec![(1, 0), (0, 0), (2, 1), (0, 0)]),
            (&[3, 60, 70], vec![(0, 0), (1, 1), (3, 2)]),
            (&[7], vec![(2, 1)]),
            (&[4, 0, 3], vec![(0, 1), (2, 1), (1, 0)]),
            (&[4, 2], vec![(0, 0), (0, 0)]),
        ] {
            let len = shape.iter().product::<usize>();
            let input = Tensor::from_shape(shape, &(0..len as i32).collect::<Vec<_>>())?;
            for value in [0i32, -7] {
                let mode = PadMode::Constant(rctensor0(value));
                let pad = Pad { pads: pads.clone(), mode };
                let expected = pad.eval_t::<i32>(input.clone().into_tvalue())?;
                let found = tract_linalg::multithread::multithread_tract_scope(
                    multithread.clone(),
                    || pad.eval_constant_runs(&input, &tensor0(value)),
                )?;
                assert_eq!(*expected, found, "{shape:?} {pads:?}");
            }
        }
        Ok(())
    }
}
