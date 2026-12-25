use crate::internal::*;
use crate::ops::cnn::conv::{Conv, KernelFormat};
use crate::ops::nn::DataFormat;
use tract_linalg::isa::Isa;
use tract_linalg::winograd_f16::Geometry;
use tract_linalg::x86_64::winograd_f32::WinogradF32Conv as Plan;

crate::declare_knob!(
    prepare TRACT_DISABLE_WINOGRAD_F32,
    bool,
    false,
    "Disable the Winograd f32 convolutions, falling back to im2col and a matrix product."
);

crate::declare_knob!(
    prepare TRACT_WINOGRAD_F32_BLOCK_KIB,
    usize,
    2048,
    "Working set for each thread, in KiB, of a block of a Winograd f32 convolution."
);

/// Fewest channels, in input and in output, for the products to outweigh the transforms.
const MIN_CHANNELS: usize = 32;
/// Fewest output points. The transformed kernel is 1.8 times larger than the kernel, at least: it
/// takes that many points to make up for reading it.
const MIN_POINTS: usize = 100;
/// Fewest output points for tiles of 4, whose transformed kernel is 4 times larger than the kernel.
const MIN_POINTS_BY_FOUR: usize = 576;

/// Whether the machine runs Winograd convolutions faster. AMX does the direct ones faster when they
/// may be less precise.
fn enabled() -> bool {
    let two_pieces = tract_linalg::knobs::TRACT_AMX_F32_TWO_PIECES.get()
        && tract_linalg::isa::native().has(Isa::X86_64AmxBf16);
    Plan::supported() && !two_pieces && !TRACT_DISABLE_WINOGRAD_F32.get()
}

/// A Winograd 3x3 convolution of f32 images in NCHW or CHW by a constant kernel and bias.
#[derive(Debug, Clone)]
pub struct WinogradF32Conv {
    plan: Arc<Plan>,
    output_shape: TVec<usize>,
}

impl PartialEq for WinogradF32Conv {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.plan, &other.plan) && self.output_shape == other.output_shape
    }
}

impl Eq for WinogradF32Conv {}

impl WinogradF32Conv {
    /// The Winograd form of `conv`, if it has one that is faster.
    pub(super) fn of(
        conv: &Conv,
        model: &TypedModel,
        node: &TypedNode,
    ) -> TractResult<Option<WinogradF32Conv>> {
        let input = model.outlet_fact(node.inputs[0])?;
        let spec = &conv.pool_spec;
        let f32 = f32::datum_type();
        rule_if!(enabled());
        rule_if!(!conv.quantized && conv.group == 1);
        rule_if!(input.datum_type == f32 && conv.out_dt == f32);
        rule_if!(conv.compute_dt.is_none_or(|dt| dt == f32));
        rule_if!(matches!(spec.data_format, DataFormat::NCHW | DataFormat::CHW));
        rule_if!(spec.kernel_shape.as_slice() == [3, 3]);
        rule_if!(spec.strides().iter().chain(spec.dilations().iter()).all(|s| *s == 1));
        rule_if_some!(shape = input.shape.as_concrete());
        let (ci, co) = (conv.input_channels(), conv.output_channels());
        let data = spec.data_format.shape(shape)?;
        let pads = spec.computed_padding(data.hw_dims());
        let points = pads.iter().map(|p| p.convoluted).product::<usize>();
        rule_if!(ci.min(co) >= MIN_CHANNELS && points >= MIN_POINTS);
        let konst = |ix: usize| model.outlet_fact(node.inputs[ix]).map(|f| f.konst.clone());
        rule_if_some!(kernel = konst(1)?);
        rule_if_some!(bias = konst(2)?);
        rule_if!(kernel.is_plain() && bias.is_plain());
        rule_if!(kernel.datum_type() == f32 && bias.datum_type() == f32);
        let kernel = kernel.to_plain_array_view::<f32>()?;
        let kernel = match conv.kernel_fmt {
            KernelFormat::OIHW => kernel,
            KernelFormat::HWIO => kernel.permuted_axes(vec![3, 2, 0, 1]),
            KernelFormat::OHWI => kernel.permuted_axes(vec![0, 3, 1, 2]),
        };
        let kernel: Vec<f32> = kernel.iter().copied().collect();
        let mut bias = bias.try_as_plain_ram()?.as_slice::<f32>()?.to_vec();
        if let [bias_of_all] = *bias {
            bias = vec![bias_of_all; co];
        }
        rule_if!(bias.len() == co);
        let geo = Geometry {
            in_h: data.hw_dims()[0],
            in_w: data.hw_dims()[1],
            pad_h: pads[0].pad_before,
            pad_w: pads[1].pad_before,
            out_h: pads[0].convoluted,
            out_w: pads[1].convoluted,
        };
        let tile = if points < MIN_POINTS_BY_FOUR { 2 } else { 4 };
        let block_bytes = TRACT_WINOGRAD_F32_BLOCK_KIB.get() << 10;
        let plan = Plan::new(&kernel, &bias, (ci, co), geo, tile, block_bytes)?;
        let output_shape = spec.output_shape(shape)?.shape;
        Ok(Some(WinogradF32Conv { plan: Arc::new(plan), output_shape }))
    }
}

impl Op for WinogradF32Conv {
    fn name(&self) -> StaticName {
        "WinogradF32Conv".into()
    }

    fn info(&self) -> TractResult<Vec<String>> {
        let tile = self.plan.tile();
        Ok(vec![format!("Tiles of {tile}x{tile} on {}", self.plan.kernel_name())])
    }

    fn validation(&self) -> Validation {
        Validation::Rounding
    }

    op_as_typed_op!();
}

impl EvalOp for WinogradF32Conv {
    op_out_of_plan!();

    fn eval(&self, _ctx: &EvalContext, inputs: TVec<TValue>) -> TractResult<TVec<TValue>> {
        let input = args_1!(inputs);
        let mut output = unsafe { Tensor::uninitialized::<f32>(&self.output_shape)? };
        let images = if let [n, _, _, _] = *self.output_shape { n } else { 1 };
        {
            let input = input.try_as_plain_ram()?.as_slice::<f32>()?;
            let mut output = output.try_as_plain_ram_mut()?;
            let output = output.as_slice_mut::<f32>()?;
            let (from, to) = (input.len() / images.max(1), output.len() / images.max(1));
            for image in 0..images {
                self.plan.run(&input[image * from..][..from], &mut output[image * to..][..to])?;
            }
        }
        Ok(tvec!(output.into_tvalue()))
    }
}

impl TypedOp for WinogradF32Conv {
    fn output_facts(&self, inputs: &[&TypedFact]) -> TractResult<TVec<TypedFact>> {
        ensure!(inputs[0].datum_type == f32::datum_type());
        Ok(tvec!(f32::fact(&self.output_shape)))
    }

    fn cost(&self, _inputs: &[&TypedFact]) -> TractResult<TVec<(Cost, TDim)>> {
        let images = if self.output_shape.len() == 4 { self.output_shape[0] } else { 1 };
        Ok(tvec!((Cost::FMA(f32::datum_type()), (images * self.plan.fmas()).to_dim())))
    }

    as_op!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::cnn::{PaddingSpec, PoolSpec};

    fn conv(
        shape: &[usize],
        (kernel_fmt, padding): (KernelFormat, PaddingSpec),
        one_bias: bool,
    ) -> TractResult<TypedModel> {
        let (ci, co) = (shape[shape.len() - 3], 40);
        let data_format = if shape.len() == 4 { DataFormat::NCHW } else { DataFormat::CHW };
        let spec = PoolSpec::new(data_format, tvec!(3, 3), padding, None, None, ci, co);
        let kernel_shape = match kernel_fmt {
            KernelFormat::OIHW => [co, ci, 3, 3],
            KernelFormat::HWIO => [3, 3, ci, co],
            KernelFormat::OHWI => [co, 3, 3, ci],
        };
        let items = |len: usize| (0..len).map(|i| (i * 37 % 101) as f32 / 50. - 1.);
        let kernel = items(ci * co * 9).collect::<Vec<_>>();
        let bias = if one_bias { tensor0(0.3f32) } else { tensor1(&items(co).collect::<Vec<_>>()) };
        let mut model = TypedModel::default();
        let x = model.add_source("x", f32::fact(shape))?;
        let kernel = model.add_const("k", Tensor::from_shape(&kernel_shape, &kernel)?)?;
        let bias = model.add_const("b", bias)?;
        let conv = Conv {
            pool_spec: spec,
            kernel_fmt,
            group: 1,
            quantized: false,
            compute_dt: None,
            out_dt: f32::datum_type(),
        };
        let output = model.wire_node("conv", conv, &[x, kernel, bias])?;
        model.select_output_outlets(&output)?;
        Ok(model)
    }

    #[test]
    fn convolutions_that_go_through_winograd() -> TractResult<()> {
        let explicit = |before: [usize; 2], after: [usize; 2]| {
            PaddingSpec::Explicit(before.as_slice().into(), after.as_slice().into())
        };
        let same = || explicit([1, 1], [1, 1]);
        use KernelFormat::*;
        for (shape, form, one_bias, tile) in [
            (&[1, 48, 28, 30][..], (OIHW, same()), false, Some(4)),
            (&[2, 32, 12, 9], (HWIO, same()), true, Some(2)),
            (&[33, 12, 14], (OHWI, PaddingSpec::Valid), false, Some(2)),
            (&[1, 32, 11, 12], (OIHW, explicit([0, 2], [1, 0])), false, Some(2)),
            (&[1, 32, 11, 10], (OIHW, PaddingSpec::SameUpper), false, Some(2)),
            (&[1, 31, 28, 28], (OIHW, same()), false, None),
            (&[1, 32, 7, 7], (OIHW, same()), false, None),
        ] {
            let model = conv(shape, form, one_bias)?;
            let len = shape.iter().product::<usize>();
            let x = (0..len).map(|i| (i * 53 % 211) as f32 / 100. - 1.).collect::<Vec<_>>();
            let x = tvec!(Tensor::from_shape(shape, &x)?.into_tvalue());
            let expected = model.clone().into_runnable()?.run(x.clone())?;
            let optimized = model.into_optimized()?;
            let op = optimized.nodes.iter().find_map(|n| n.op_as::<WinogradF32Conv>());
            let tile = tile.filter(|_| enabled());
            ensure!(op.map(|op| op.plan.tile()) == tile, "{shape:?}");
            let found = optimized.into_runnable()?.run(x)?;
            found[0].close_enough(&expected[0], Approximation::Approximate)?;
        }
        Ok(())
    }
}
