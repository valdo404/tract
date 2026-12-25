use tract_linalg::sum_i8;

use crate::internal::*;

/// The sum along `axis` of i8 items, quantized or not, as i32 and as they are stored. The axis stays, of length one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SumI8 {
    pub axis: usize,
}

impl Op for SumI8 {
    fn name(&self) -> StaticName {
        "SumI8".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        Ok(vec![format!("axis: {}", self.axis)])
    }

    op_as_typed_op!();
}

impl EvalOp for SumI8 {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let mut shape: TVec<usize> = input.shape().into();
        let len = std::mem::replace(&mut shape[self.axis], 1);
        let inner = shape[self.axis..].iter().product::<usize>();
        let mut output = Tensor::zero::<i32>(&shape)?;
        if len * inner > 0 {
            let input = input.try_as_plain_ram()?;
            let blocks = input.as_slice::<i8>()?.chunks_exact(len * inner);
            let mut output = output.try_as_plain_ram_mut()?;
            for (sums, items) in output.as_slice_mut::<i32>()?.chunks_exact_mut(inner).zip(blocks) {
                if inner == 1 {
                    sums[0] = sum_i8::sum(items);
                } else {
                    sum_i8::add_rows(sums, items, inner, len);
                }
            }
        }
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for SumI8 {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].datum_type.unquantized() == i8::datum_type());
        let mut shape = inputs[0].shape.to_tvec();
        shape[self.axis] = 1.to_dim();
        Ok(tvec!(i32::fact(shape)))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_quantized_items_as_stored() -> TractResult<()> {
        let mut input = tensor2(&[[1i8, -2, 3], [100, 100, 100]]);
        let dt = i8::datum_type().quantize(QParams::ZpScale { zero_point: 3, scale: 0.5 });
        unsafe { input.set_datum_type(dt) };
        let op = SumI8 { axis: 1 };
        let facts = op.output_facts(&[&TypedFact::shape_and_dt_of(&input)])?;
        ensure!(facts[0] == i32::fact([2, 1]));
        let found = op.eval(&EvalContext::out_of_plan(), tvec!(input.into_tvalue()))?;
        ensure!(*found[0] == tensor2(&[[2i32], [300]]));
        Ok(())
    }

    #[test]
    fn sums_along_any_axis() -> TractResult<()> {
        let input = tract_ndarray::Array3::from_shape_fn((3, 5, 7), |(i, j, k)| {
            ((i * 89 + j * 31 + k * 17) % 256) as u8 as i8
        });
        for axis in 0..3 {
            let expected = input.mapv(|x| x as i32).sum_axis(tract_ndarray::Axis(axis));
            let expected = expected.insert_axis(tract_ndarray::Axis(axis)).into_tensor();
            let input = tvec!(input.clone().into_tensor().into_tvalue());
            let found = SumI8 { axis }.eval(&EvalContext::out_of_plan(), input)?;
            ensure!(*found[0] == expected);
        }
        Ok(())
    }
}
