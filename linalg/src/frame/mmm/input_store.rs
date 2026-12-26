use downcast_rs::{Downcast, impl_downcast};
use dyn_clone::DynClone;
use dyn_hash::DynHash;
use std::alloc::Layout;
use std::fmt::{Debug, Display};
use std::hash::Hash;
use std::ops::Range;
use std::sync::Arc;
use tract_data::dyn_eq::DynEq;
use tract_data::internal::*;

use crate::WeightType;
use crate::pack::PackedFormat;

/// Makes panels out of those of a plain format of the same width.
#[derive(Clone, Debug)]
pub struct FromPlain {
    pub plain: PackedFormat,
    /// Reads [`MMMInputFormat::k_alignment`] values of k of a plain panel, and writes
    /// [`MMMInputFormat::k_stride_bytes`].
    pub convert: unsafe fn(*const u8, *mut u8),
}

pub trait MMMInputFormat:
    Downcast + Debug + DynHash + DynEq + DynClone + Send + Sync + Display
{
    fn prepare_tensor(&self, t: &Tensor, k_axis: usize, mn_axis: usize) -> TractResult<Tensor>;
    /// Pack one matmul out of a possibly strided view — one batch of a batched input, which a
    /// `&Tensor` cannot name. A format whose input is not a strided array of numbers (block
    /// quant, lazy im2col) says so here rather than being silently unreachable.
    fn prepare_one_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>>;
    fn prepare_one(
        &self,
        t: &Tensor,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        self.prepare_one_view(&t.view(), k_axis, mn_axis)
    }
    fn precursor(&self) -> WeightType;
    /// Round `tensor` through the numeric precision this format stores its data
    /// in, so a reference matmul can reproduce the kernel's pack-time precision
    /// loss. Default: identity, for formats that store inputs losslessly.
    fn simulate_precision_loss(&self, tensor: Tensor) -> TractResult<Tensor> {
        Ok(tensor)
    }
    fn r(&self) -> usize;
    fn k_alignment(&self) -> usize;
    fn merge_with<'o, 'a: 'o, 'b: 'o>(
        &'a self,
        other: &'b dyn MMMInputFormat,
    ) -> Option<&'o dyn MMMInputFormat> {
        if self.dyn_eq(other) { Some(other) } else { None }
    }
    fn mem_size(&self, k: TDim, mn: TDim) -> TDim;
    /// Bytes a panel spends on each [`Self::k_alignment`] values of k, if they follow one another
    /// so that a panel may be read from any of them on.
    fn k_stride_bytes(&self) -> Option<usize> {
        None
    }
    /// Whether panels of this format are made on the fly only, by a [`super::PanelExtractor`]:
    /// weights are not to be kept in it.
    fn on_the_fly(&self) -> bool {
        false
    }
    /// How to make panels of this format out of plain ones, for a caller that writes its own.
    fn from_plain(&self) -> Option<FromPlain> {
        None
    }
    fn extract_at_mn_f16(
        &self,
        data: &EagerPackedInput,
        mn: usize,
        slice: &mut [f16],
    ) -> TractResult<()>;
    fn extract_at_mn_f32(
        &self,
        data: &EagerPackedInput,
        mn: usize,
        slice: &mut [f32],
    ) -> TractResult<()>;
}

dyn_clone::clone_trait_object!(MMMInputFormat);
impl_downcast!(MMMInputFormat);
dyn_hash::hash_trait_object!(MMMInputFormat);
tract_data::eq_trait_object!(MMMInputFormat);

pub trait MMMInputValue:
    DynClone + Debug + DynHash + DynEq + Send + Sync + Display + Downcast
{
    fn format(&self) -> &dyn MMMInputFormat;
    fn scratch_panel_buffer_layout(&self) -> Option<Layout>;
    fn panel_bytes(&self, i: usize, buffer: Option<*mut u8>) -> TractResult<*const u8>;
    fn panels_count(&self) -> usize {
        self.mn().divceil(self.format().r())
    }
    fn mn(&self) -> usize;
    fn k(&self) -> usize;
    fn exotic_fact(&self) -> &dyn ExoticFact;
    /// The address of the first panel and the bytes from each to the next, if all are in memory.
    fn eager_panels(&self) -> Option<(*const u8, usize)> {
        None
    }
    /// The same panels over `k` only, which starts at a multiple of the format's alignment.
    fn k_part(&self, _k: Range<usize>) -> Option<Box<dyn MMMInputValue>> {
        None
    }

    fn extract_at_mn_f16(&self, mn: usize, slice: &mut [f16]) -> TractResult<()>;
    fn extract_at_mn_f32(&self, mn: usize, slice: &mut [f32]) -> TractResult<()>;
}
dyn_clone::clone_trait_object!(MMMInputValue);
impl_downcast!(MMMInputValue);
dyn_hash::hash_trait_object!(MMMInputValue);
tract_data::eq_trait_object!(MMMInputValue);

#[allow(clippy::derived_hash_with_manual_eq)]
#[derive(Clone, Hash, Debug)]
pub struct PackedExoticFact {
    pub format: Box<dyn MMMInputFormat>,
    pub mn: TDim,
    pub k: usize,
}

impl Display for PackedExoticFact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Eager {} tensor (mn={} k={})", self.format, self.mn, self.k)
    }
}

impl ExoticFact for PackedExoticFact {
    fn buffer_sizes(&self) -> TVec<TDim> {
        tvec!(self.format.mem_size(self.k.to_dim(), self.mn.clone()))
    }
}

impl PartialEq for PackedExoticFact {
    fn eq(&self, other: &Self) -> bool {
        self.format == other.format && self.mn == other.mn && self.k == other.k
    }
}
impl Eq for PackedExoticFact {}

#[derive(Clone, Hash, PartialEq, Eq)]
pub struct EagerPackedInput {
    pub fact: PackedExoticFact,
    pub packed: Arc<Blob>,
    pub panel_bytes: usize,
    pub mn: usize,
}

impl MMMInputValue for EagerPackedInput {
    fn scratch_panel_buffer_layout(&self) -> Option<Layout> {
        None
    }
    fn panel_bytes(&self, i: usize, _buffer: Option<*mut u8>) -> TractResult<*const u8> {
        unsafe { Ok(self.packed.as_ptr().add(i * self.panel_bytes)) }
    }
    fn k(&self) -> usize {
        self.fact.k
    }
    fn mn(&self) -> usize {
        self.mn
    }
    fn format(&self) -> &dyn MMMInputFormat {
        &*self.fact.format
    }
    fn exotic_fact(&self) -> &dyn ExoticFact {
        &self.fact
    }
    fn eager_panels(&self) -> Option<(*const u8, usize)> {
        Some((self.packed.as_ptr(), self.panel_bytes))
    }
    fn k_part(&self, k: Range<usize>) -> Option<Box<dyn MMMInputValue>> {
        let format = &self.fact.format;
        let stride = format.k_stride_bytes()?;
        debug_assert!(k.start.is_multiple_of(format.k_alignment()) && k.end <= self.k());
        let offset = k.start / format.k_alignment() * stride;
        Some(Box::new(EagerPackedPart { whole: self.clone(), k, offset }))
    }
    fn extract_at_mn_f16(&self, mn: usize, slice: &mut [f16]) -> TractResult<()> {
        ensure!(slice.len() == self.k());
        ensure!(mn < self.mn());
        self.fact.format.extract_at_mn_f16(self, mn, slice)
    }
    fn extract_at_mn_f32(&self, mn: usize, slice: &mut [f32]) -> TractResult<()> {
        ensure!(slice.len() == self.k());
        ensure!(mn < self.mn());
        self.fact.format.extract_at_mn_f32(self, mn, slice)
    }
}

impl Display for EagerPackedInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        (&self.fact as &dyn Display).fmt(f)
    }
}

impl Debug for EagerPackedInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        <Self as Display>::fmt(self, f)
    }
}

/// Eager panels over a range of k.
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
struct EagerPackedPart {
    whole: EagerPackedInput,
    k: Range<usize>,
    /// Bytes from the start of a panel to that of the range.
    offset: usize,
}

impl MMMInputValue for EagerPackedPart {
    fn scratch_panel_buffer_layout(&self) -> Option<Layout> {
        None
    }
    fn panel_bytes(&self, i: usize, buffer: Option<*mut u8>) -> TractResult<*const u8> {
        Ok(self.whole.panel_bytes(i, buffer)?.wrapping_add(self.offset))
    }
    fn k(&self) -> usize {
        self.k.len()
    }
    fn mn(&self) -> usize {
        self.whole.mn
    }
    fn format(&self) -> &dyn MMMInputFormat {
        self.whole.format()
    }
    fn exotic_fact(&self) -> &dyn ExoticFact {
        self.whole.exotic_fact()
    }
    fn eager_panels(&self) -> Option<(*const u8, usize)> {
        let (base, stride) = self.whole.eager_panels()?;
        Some((base.wrapping_add(self.offset), stride))
    }
    fn extract_at_mn_f16(&self, _mn: usize, _slice: &mut [f16]) -> TractResult<()> {
        bail!("no extraction from a part of a packed input")
    }
    fn extract_at_mn_f32(&self, _mn: usize, _slice: &mut [f32]) -> TractResult<()> {
        bail!("no extraction from a part of a packed input")
    }
}

impl Display for EagerPackedPart {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} over k={:?}", self.whole, self.k)
    }
}

#[cfg(test)]
pub mod view_check {
    use super::*;

    /// Packing one batch of a batched tensor through a strided view must give the same bytes as
    /// packing that batch alone: what a dynamic packing op relies on, and what an unimplemented
    /// [`MMMInputFormat::prepare_one_view`] used to break.
    pub fn view_matches_tensor(
        format: &dyn MMMInputFormat,
        k: usize,
        mn: usize,
    ) -> TractResult<()> {
        let WeightType::Plain(dt) = format.precursor() else {
            bail!("{format} does not pack a plain tensor")
        };
        let mut parent = Tensor::zero_dt(dt, &[2, k, mn])?;
        parent.as_bytes_mut().iter_mut().enumerate().for_each(|(ix, b)| *b = (ix % 101) as u8 + 1);
        let batch = parent.slice(0, 1, 2)?.into_shape(&[k, mn])?;
        let from_tensor = format.prepare_one(&batch, 0, 1)?;
        let offset = parent.strides()[0] as usize * dt.size_of();
        let view = TensorView::from_bytes(&parent, offset, parent.shape(), parent.strides())?;
        let from_view = format.prepare_one_view(&view, 1, 2)?;
        let bytes = |v: &dyn MMMInputValue| -> TractResult<Arc<Blob>> {
            Ok(v.downcast_ref::<EagerPackedInput>()
                .with_context(|| format!("{format} did not pack to an EagerPackedInput"))?
                .packed
                .clone())
        };
        ensure!(
            *bytes(&*from_tensor)? == *bytes(&*from_view)?,
            "{format}: packing k={k} mn={mn} from a view differs from packing it from a tensor"
        );
        Ok(())
    }
}
