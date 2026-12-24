//! B panels that a kernel reads in place, each item of `r` rows broadcast from the source.
//!
//! A tile takes the items of B one by one, so nothing requires them to be side by side: `r` rows
//! whose items follow one another along k are read as well from where they are. That spares the
//! pack, which costs most when few tiles read a panel again.

use std::fmt::Display;
use std::sync::Arc;

use tract_data::internal::*;

use crate::WeightType;
use crate::mmm::{EagerPackedInput, MMMInputFormat, MMMInputValue, MatMatMul, PackedMatrixStorage};

/// What a kernel gets as `pb`: its row `i` starts at `ptr + i * row_byte_stride`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RowsDesc {
    ptr: usize,
    row_byte_stride: isize,
}

/// f32 operand whose panels are `r` rows read where they are.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct StridedRows {
    r: usize,
}

impl StridedRows {
    pub const fn new(r: usize) -> Self {
        Self { r }
    }

    /// The packing of `mmm` that takes the same A as `packing` and reads B in place, if any.
    pub fn instead_of(mmm: &dyn MatMatMul, packing: usize) -> Option<(usize, StridedRows)> {
        let a = &mmm.packings()[packing].0;
        mmm.packings().iter().enumerate().find_map(|(ix, (other, b))| {
            let rows = b.downcast_ref::<StridedRows>()?;
            other.dyn_eq(&**a).then_some((ix, *rows))
        })
    }

    /// The matrix of `mn` rows of `k` items that starts `byte_offset` bytes in `tensor`, which
    /// the result keeps alive. The rows are copied if their items are not contiguous.
    pub fn rows_from_arc(
        &self,
        tensor: Arc<Tensor>,
        byte_offset: usize,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<StridedRowsInput> {
        ensure!(k_axis != mn_axis && k_axis < tensor.rank() && mn_axis < tensor.rank());
        ensure!(tensor.datum_type() == f32::datum_type());
        let shape = [tensor.shape()[mn_axis], tensor.shape()[k_axis]];
        let strides = [tensor.strides()[mn_axis], tensor.strides()[k_axis]];
        let view = TensorView::from_bytes(&tensor, byte_offset, &shape, &strides)?;
        let mut rows = unsafe { self.rows_from_view(&view, 1, 0)? };
        rows.source = Some(tensor);
        Ok(rows)
    }

    /// The rows of `view`, whose tensor must neither be dropped nor written to for as long as the
    /// result is in use.
    pub unsafe fn rows_from_view(
        &self,
        view: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<StridedRowsInput> {
        ensure!(view.datum_type() == f32::datum_type());
        let (k, mn) = (view.shape()[k_axis], view.shape()[mn_axis]);
        let (k_stride, mn_stride) = (view.strides()[k_axis], view.strides()[mn_axis]);
        let in_place = if k_stride == 1 || k <= 1 { mn / self.r * self.r } else { 0 };
        let mut copied = Tensor::zero::<f32>(&[(mn - in_place).next_multiple_of(self.r), k])?;
        let ptr = unsafe { view.as_ptr_unchecked::<f32>() };
        if k > 0 {
            let mut plain = copied.try_as_plain_ram_mut()?;
            let copied = plain.as_slice_mut::<f32>()?;
            for (row, copied) in (in_place..mn).zip(copied.chunks_exact_mut(k)) {
                for (ix, item) in copied.iter_mut().enumerate() {
                    let offset = row as isize * mn_stride + ix as isize * k_stride;
                    *item = unsafe { *ptr.offset(offset) };
                }
            }
        }
        let item = size_of::<f32>() as isize;
        let panels = (0..mn.div_ceil(self.r))
            .map(|panel| match (panel * self.r).checked_sub(in_place) {
                None => RowsDesc {
                    ptr: ptr.wrapping_offset((panel * self.r) as isize * mn_stride) as usize,
                    row_byte_stride: mn_stride * item,
                },
                Some(row) => RowsDesc {
                    ptr: unsafe { copied.as_ptr_unchecked::<f32>() }.wrapping_add(row * k) as usize,
                    row_byte_stride: k as isize * item,
                },
            })
            .collect();
        Ok(StridedRowsInput {
            format: *self,
            source: None,
            copied: Arc::new(copied),
            fact: NoFact,
            panels,
            k,
            mn,
        })
    }
}

impl MMMInputFormat for StridedRows {
    fn prepare_tensor(&self, t: &Tensor, k_axis: usize, mn_axis: usize) -> TractResult<Tensor> {
        let rows = self.prepare_one(t, k_axis, mn_axis)?;
        Ok(PackedMatrixStorage::new(rows).into_tensor(t.datum_type()))
    }

    fn prepare_one(
        &self,
        t: &Tensor,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        Ok(Box::new(self.rows_from_arc(Arc::new(t.clone()), 0, k_axis, mn_axis)?))
    }

    fn prepare_one_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        let (k, mn) = (t.shape()[k_axis], t.shape()[mn_axis]);
        let mut owned = Tensor::zero::<f32>(&[mn, k])?;
        {
            ensure!(t.datum_type() == f32::datum_type());
            let mut plain = owned.try_as_plain_ram_mut()?;
            for (ix, item) in plain.as_slice_mut::<f32>()?.iter_mut().enumerate() {
                let (row, col) = ((ix / k) as isize, (ix % k) as isize);
                let offset = row * t.strides()[mn_axis] + col * t.strides()[k_axis];
                *item = unsafe { *t.as_ptr_unchecked::<f32>().offset(offset) };
            }
        }
        Ok(Box::new(self.rows_from_arc(Arc::new(owned), 0, 1, 0)?))
    }

    fn precursor(&self) -> WeightType {
        WeightType::Plain(f32::datum_type())
    }

    fn r(&self) -> usize {
        self.r
    }

    fn k_alignment(&self) -> usize {
        1
    }

    fn mem_size(&self, _k: TDim, _mn: TDim) -> TDim {
        0.to_dim()
    }

    fn extract_at_mn_f16(&self, _: &EagerPackedInput, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("strided f32 rows have no f16 extract")
    }

    fn extract_at_mn_f32(&self, _: &EagerPackedInput, _: usize, _: &mut [f32]) -> TractResult<()> {
        bail!("strided f32 rows are not an EagerPackedInput")
    }
}

impl Display for StridedRows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RowsF32[{}]", self.r)
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct NoFact;

impl ExoticFact for NoFact {
    fn buffer_sizes(&self) -> TVec<TDim> {
        tvec!(0.to_dim())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StridedRowsInput {
    format: StridedRows,
    source: Option<Arc<Tensor>>,
    /// The rows of the last panel if it is not full, or all of them if none can be read in place.
    copied: Arc<Tensor>,
    fact: NoFact,
    panels: Vec<RowsDesc>,
    k: usize,
    mn: usize,
}

impl MMMInputValue for StridedRowsInput {
    fn format(&self) -> &dyn MMMInputFormat {
        &self.format
    }

    fn scratch_panel_buffer_layout(&self) -> Option<std::alloc::Layout> {
        None
    }

    fn panel_bytes(&self, i: usize, _buffer: Option<*mut u8>) -> TractResult<*const u8> {
        self.panels
            .get(i)
            .map(|p| p as *const RowsDesc as *const u8)
            .with_context(|| format!("panel {i} of {}", self.panels.len()))
    }

    fn mn(&self) -> usize {
        self.mn
    }

    fn k(&self) -> usize {
        self.k
    }

    fn exotic_fact(&self) -> &dyn ExoticFact {
        &self.fact
    }

    fn extract_at_mn_f16(&self, _mn: usize, _slice: &mut [f16]) -> TractResult<()> {
        bail!("strided f32 rows have no f16 extract")
    }

    fn extract_at_mn_f32(&self, mn: usize, slice: &mut [f32]) -> TractResult<()> {
        ensure!(slice.len() == self.k && mn < self.mn);
        if self.k == 0 {
            return Ok(());
        }
        let desc = &self.panels[mn / self.format.r];
        let row = desc.ptr as isize + (mn % self.format.r) as isize * desc.row_byte_stride;
        unsafe { slice.as_mut_ptr().copy_from_nonoverlapping(row as *const f32, self.k) };
        Ok(())
    }
}

impl Display for StridedRowsInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} k={} mn={}", self.format, self.k, self.mn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_read_in_place_but_the_last_ones() {
        for (mn, k) in [(12, 5), (30, 7), (5, 3), (24, 1), (13, 0)] {
            let data: Vec<f32> = (0..mn * k).map(|x| x as f32).collect();
            let tensor = Arc::new(Tensor::from_shape(&[mn, k], &data).unwrap());
            let transposed = tensor.clone().into_tensor().move_axis(1, 0).unwrap();
            let start = unsafe { tensor.as_ptr_unchecked::<f32>() } as usize;
            let format = StridedRows::new(12);
            let rows = format.rows_from_arc(tensor.clone(), 0, 1, 0).unwrap();
            for (ix, panel) in rows.panels.iter().enumerate().take(mn / 12) {
                assert_eq!(panel.ptr, start + ix * 12 * k * 4);
            }
            let copied = format.rows_from_arc(Arc::new(transposed), 0, 0, 1).unwrap();
            for row in 0..mn {
                for rows in [&rows, &copied] {
                    let mut found = vec![0f32; k];
                    rows.extract_at_mn_f32(row, &mut found).unwrap();
                    assert_eq!(found, &data[row * k..][..k]);
                }
            }
        }
    }
}
