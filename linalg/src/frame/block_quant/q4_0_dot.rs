//! Q4_0 weights multiplied in integers: the 4-bit codes by activations rounded to 8 bits, over
//! groups of four `k`, which is what one lane of SDOT or of VPDPBUSD sums.
//!
//! The codes stay between 0 and 15, their zero at 8. It comes out as `8 * sum(activations)`,
//! which the packing of the activations computes once by block and column.

use std::ops::Range;

use super::*;
use crate::mmm::{PackedExoticFact, PackedMatrixStorage};

/// Values of `k` which share a scale, in the weights and in the activations.
pub const BLOCK: usize = 32;
/// Values of `k` which one lane sums.
pub const GROUP: usize = 4;

/// Bytes of a block of the weights, for `r` rows: the scales in f16, then the codes.
pub const fn weight_block_bytes(r: usize) -> usize {
    r * 2 + r * BLOCK / 2
}

/// Where the code of (`row`, `k`) is among those of a block: its byte, and whether it is the high half.
///
/// The low halves of the bytes of a group are the first half of the rows, the high ones the rest,
/// so that a mask and a shift give two whole vectors.
pub(super) fn code_at(r: usize, row: usize, k: usize) -> (usize, bool) {
    let half = r / 2;
    (k / GROUP * r * 2 + row % half * GROUP + k % GROUP, row >= half)
}

/// Where the scales and the codes of a block are in a panel of `blocks` of them. By chunks, all the
/// scales of a chunk come first, for kernels to read the panel in order.
fn block_at(format: &PackedBlockQuantFormat, blocks: usize, block: usize) -> (usize, usize) {
    let r = format.r;
    let together = if format.one_scale { CHUNK / BLOCK } else { 1 };
    let first = block / together * together;
    let at = first * weight_block_bytes(r);
    let scales = together.min(blocks - first) * r * 2;
    (at + (block - first) * r * 2, at + scales + (block - first) * r * BLOCK / 2)
}

const Q4_0_BLOCK_BYTES: usize = 2 + BLOCK / 2;

/// `input` is Q4_0 storage, a row after another.
pub(super) fn pack_weights(
    format: &PackedBlockQuantFormat,
    input: &[u8],
    k: usize,
) -> TractResult<EagerPackedInput> {
    let r = format.r;
    ensure!(k % BLOCK == 0 && r % 2 == 0);
    let blocks = k / BLOCK;
    let row_bytes = blocks * Q4_0_BLOCK_BYTES;
    let m = input.len().checked_div(row_bytes).unwrap_or(0);
    let panel_bytes = blocks * weight_block_bytes(r);
    let panels = m.divceil(r);
    let mut blob = unsafe {
        Blob::for_weights(std::alloc::Layout::from_size_align(panel_bytes * panels, 128)?)
    };
    blob.fill(0);
    for row in 0..m {
        let input = &input[row * row_bytes..][..row_bytes];
        let panel = &mut blob[row / r * panel_bytes..][..panel_bytes];
        let row = row % r;
        for (b, quant) in input.chunks_exact(Q4_0_BLOCK_BYTES).enumerate() {
            let (scales, codes) = block_at(format, blocks, b);
            panel[scales + row * 2..][..2].copy_from_slice(&quant[..2]);
            // ggml order: the low halves are the first 16 values, the high halves the others.
            for (ix, byte) in quant[2..].iter().enumerate() {
                for (k, code) in [(ix, byte & 0xf), (ix + BLOCK / 2, byte >> 4)] {
                    let (at, high) = code_at(r, row, k);
                    panel[codes + at] |= if high { code << 4 } else { code };
                }
            }
        }
    }
    Ok(EagerPackedInput {
        fact: PackedExoticFact { format: Box::new(format.clone()), mn: m.to_dim(), k },
        packed: Arc::new(blob),
        panel_bytes,
        mn: m,
    })
}

/// The row `mn` of packed weights, as numbers.
pub(super) fn extract_row(
    format: &PackedBlockQuantFormat,
    value: &EagerPackedInput,
    mn: usize,
    mut write: impl FnMut(usize, f32),
) -> TractResult<()> {
    ensure!(value.fact.k % BLOCK == 0 && mn < value.mn);
    let r = format.r;
    let row = mn % r;
    let panel = &value.packed[mn / r * value.panel_bytes..][..value.panel_bytes];
    let blocks = value.fact.k / BLOCK;
    for b in 0..blocks {
        let (scales, codes) = block_at(format, blocks, b);
        let scale = &panel[scales + row * 2..][..2];
        let scale = f16::from_le_bytes([scale[0], scale[1]]).to_f32();
        let codes = &panel[codes..];
        for k in 0..BLOCK {
            let (at, high) = code_at(r, row, k);
            let code = if high { codes[at] >> 4 } else { codes[at] & 0xf };
            write(b * BLOCK + k, (code as i32 - 8) as f32 * scale);
        }
    }
    Ok(())
}

/// Bytes of a block of `r` columns of activations: a scale in f32 for each, then 8 times the sum
/// of each in i32, then the values, by groups of four `k` or column after column.
pub const fn activation_block_bytes(r: usize) -> usize {
    r * (4 + 4 + BLOCK)
}

/// Values of `k` that kernels sum before they take scales in, when they put the codes of the blocks
/// on one scale first: that of the largest, in 8 bits. This rounds 16 times finer than the 4 bits.
/// The activations of a chunk have one scale too.
pub const CHUNK: usize = 256;
/// Values of `k` in a tile of AMX: those of a chunk are padded to a multiple of it.
pub const PIECE: usize = 64;
/// Columns in a tile of AMX.
pub const COLS: usize = 16;

/// Bytes of the first `k` of `r` rows of weights in 8 bits by chunks: the scales in f32, then the
/// codes.
pub const fn weight_chunks_bytes(r: usize, k: usize) -> usize {
    k.div_ceil(CHUNK) * r * 4 + k.next_multiple_of(PIECE) * r
}

/// Bytes of the first `k` of `r` columns of activations by chunks of `header` bytes a column, then
/// the values.
pub const fn activation_chunks_bytes(r: usize, header: usize, k: usize) -> usize {
    k.div_ceil(CHUNK) * r * header + k.next_multiple_of(PIECE) * r
}

/// By columns: a scale in f32.
pub const COLUMNS_HEADER: usize = 4;
/// By groups of four `k`: the scale, then 128 times the sum in i32, for the zero of the codes.
pub const GROUPS_HEADER: usize = 4 + 4;

/// What weights become in 4 bits, then on one scale by chunk.
pub(super) fn simulate_one_scale(tensor: Tensor) -> TractResult<Tensor> {
    let dt = tensor.datum_type();
    let k = tensor.shape()[tensor.rank() - 1];
    ensure!(k % BLOCK == 0);
    let mut tensor = tensor.cast_to_dt(f32::datum_type())?.into_owned();
    for row in tensor.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?.chunks_mut(k.max(1)) {
        row.chunks_mut(CHUNK).for_each(on_one_scale);
    }
    Ok(tensor.cast_to_dt(dt)?.into_owned())
}

/// Puts a chunk of a row in 4 bits, then on one scale. Kernels have to round as this does.
fn on_one_scale(chunk: &mut [f32]) {
    let mut quant = [0; 2 + BLOCK / 2];
    let blocks = chunk.chunks_exact(BLOCK).map(|block| {
        Q4_0.quant_block_f32(block, &mut quant);
        let codes: [i32; BLOCK] = std::array::from_fn(|k| {
            let byte = quant[2 + k % (BLOCK / 2)];
            (if k < BLOCK / 2 { byte & 0xf } else { byte >> 4 }) as i32 - 8
        });
        (f16::from_le_bytes([quant[0], quant[1]]).to_f32(), codes)
    });
    let blocks: Vec<_> = blocks.collect();
    let max = blocks.iter().fold(0f32, |max, (scale, _)| max.max(scale.abs()));
    let to_ratio = if max > 0. { 127. / 8. / max } else { 0. };
    for (block, (scale, codes)) in chunk.chunks_exact_mut(BLOCK).zip(blocks) {
        let ratio = (scale * to_ratio * 2048.).round_ties_even() as i32;
        for (x, code) in block.iter_mut().zip(codes) {
            // Rounded with 8 bits after the point, then without: products of 16 bits do so.
            let code = (code * 4096 * ratio + (1 << 14)) >> 15;
            *x = ((code + 128) >> 8) as f32 * (max * (8. / 127.));
        }
    }
}

/// Rounds a block to 8 bits. Returns the scale.
///
/// A block with an infinity or a NaN has a NaN for scale, so that the product has one as well.
#[inline(always)]
fn quantize_block<const N: usize>(values: &[f32; N], quant: &mut [i8; N]) -> f32 {
    // The bits of positive floats are in the order of the floats, infinity and the NaNs above all.
    // Integers, for the compiler to be free to look for the maximum in several lanes.
    let max = values.iter().fold(0, |max, v| max.max(v.to_bits() & 0x7fff_ffff));
    let max = f32::from_bits(max);
    if !max.is_finite() {
        *quant = [1; N];
        return f32::NAN;
    }
    let scale = max / 127.;
    if scale < f32::MIN_POSITIVE {
        *quant = [0; N];
        return 0.;
    }
    let inverse = 127. / max;
    for (q, v) in quant.iter_mut().zip(values) {
        // Finite and within 127 by the choice of the scale, give or take a rounding.
        *q = unsafe { (v * inverse).round_ties_even().to_int_unchecked::<i32>() } as i8;
    }
    scale
}

trait Activation: Copy {
    unsafe fn load(src: *const Self, stride: isize, count: usize, values: &mut [f32]);
}

impl Activation for f32 {
    #[inline(always)]
    unsafe fn load(src: *const f32, stride: isize, count: usize, values: &mut [f32]) {
        unsafe {
            if stride == 1 {
                std::ptr::copy_nonoverlapping(src, values.as_mut_ptr(), count);
            } else {
                for (i, v) in values[..count].iter_mut().enumerate() {
                    *v = *src.offset(i as isize * stride);
                }
            }
            values[count..].fill(0.);
        }
    }
}

impl Activation for f16 {
    #[inline(always)]
    unsafe fn load(src: *const f16, stride: isize, count: usize, values: &mut [f32]) {
        use tract_data::half::slice::HalfFloatSliceExt;
        unsafe {
            if stride == 1 {
                std::slice::from_raw_parts(src, count).convert_to_f32_slice(&mut values[..count]);
            } else {
                for (i, v) in values[..count].iter_mut().enumerate() {
                    *v = (*src.offset(i as isize * stride)).to_f32();
                }
            }
            values[count..].fill(0.);
        }
    }
}

struct Source<T> {
    ptr: *const T,
    k_stride: isize,
    mn_stride: isize,
    k: usize,
    mn: usize,
}

#[inline(always)]
unsafe fn pack_activations<T: Activation>(
    src: &Source<T>,
    format: &PackedQ8Activations,
    panels: Range<usize>,
    dst: *mut u8,
) {
    let r = format.r;
    let mut values = [0f32; BLOCK];
    let mut quant = [0i8; BLOCK];
    let blocks = src.k.div_ceil(BLOCK);
    for panel in panels.clone() {
        for b in 0..blocks {
            unsafe {
                let dst =
                    dst.add(((panel - panels.start) * blocks + b) * activation_block_bytes(r));
                let k0 = b * BLOCK;
                for col in 0..r.min(src.mn - panel * r) {
                    let ptr = src
                        .ptr
                        .offset(k0 as isize * src.k_stride)
                        .offset((panel * r + col) as isize * src.mn_stride);
                    T::load(ptr, src.k_stride, BLOCK.min(src.k - k0), &mut values);
                    let scale = quantize_block(&values, &mut quant);
                    let sum: i32 = quant.iter().map(|q| *q as i32).sum();
                    (dst as *mut f32).add(col).write(scale);
                    (dst as *mut i32).add(r + col).write(8 * sum);
                    let groups = dst.add(r * 8) as *mut [i8; GROUP];
                    for (g, group) in quant.as_chunks::<GROUP>().0.iter().enumerate() {
                        groups.add(g * r + col).write(*group);
                    }
                }
            }
        }
    }
}

/// The same by chunks.
#[inline(always)]
unsafe fn pack_chunks<T: Activation>(
    src: &Source<T>,
    format: &PackedQ8Activations,
    panels: Range<usize>,
    dst: *mut u8,
) {
    let (r, header) = (format.r, format.header());
    let mut values = [0f32; CHUNK];
    let mut quant = [0i8; CHUNK];
    for panel in panels.clone() {
        let dst =
            unsafe { dst.add((panel - panels.start) * activation_chunks_bytes(r, header, src.k)) };
        for k0 in (0..src.k).step_by(CHUNK) {
            let count = CHUNK.min(src.k - k0);
            for col in 0..r.min(src.mn - panel * r) {
                unsafe {
                    let dst = dst.add(activation_chunks_bytes(r, header, k0));
                    let ptr = src
                        .ptr
                        .offset(k0 as isize * src.k_stride)
                        .offset((panel * r + col) as isize * src.mn_stride);
                    T::load(ptr, src.k_stride, count, &mut values);
                    let scale = quantize_block(&values, &mut quant);
                    (dst as *mut f32).add(col).write(scale);
                    let quant = &quant[..count.next_multiple_of(PIECE)];
                    if format.layout == Layout::ChunksByColumns {
                        // Those of 16 columns come together, a tile after another.
                        let first = col / COLS * COLS * quant.len() / PIECE;
                        let pieces = dst.add(r * header) as *mut [i8; PIECE];
                        for (ix, piece) in quant.as_chunks::<PIECE>().0.iter().enumerate() {
                            pieces.add(first + ix * COLS + col % COLS).write(*piece);
                        }
                    } else {
                        let sum: i32 = quant.iter().map(|q| *q as i32).sum();
                        (dst as *mut i32).add(r + col).write(128 * sum);
                        let groups = dst.add(r * header) as *mut [i8; GROUP];
                        for (ix, group) in quant.as_chunks::<GROUP>().0.iter().enumerate() {
                            groups.add(ix * r + col).write(*group);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn pack_chunks_avx512<T: Activation>(
    src: &Source<T>,
    format: &PackedQ8Activations,
    panels: Range<usize>,
    dst: *mut u8,
) {
    unsafe { pack_chunks(src, format, panels, dst) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn pack_activations_avx2<T: Activation>(
    src: &Source<T>,
    format: &PackedQ8Activations,
    panels: Range<usize>,
    dst: *mut u8,
) {
    unsafe { pack_activations(src, format, panels, dst) }
}

/// How [`PackedQ8Activations`] go: groups of four `k` of all the columns side by side, or the
/// values of a chunk of 16 columns, in tiles, after those of 16 others.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub enum Layout {
    BlocksByGroups,
    ChunksByGroups,
    ChunksByColumns,
}

/// Activations, in `dt`, rounded to 8 bits by blocks of 32 `k` of a column, or by chunks.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PackedQ8Activations {
    pub dt: DatumType,
    pub r: usize,
    pub layout: Layout,
}

impl PackedQ8Activations {
    pub fn new(dt: DatumType, r: usize, layout: Layout) -> Self {
        PackedQ8Activations { dt, r, layout }
    }

    fn by_chunks(&self) -> bool {
        self.layout != Layout::BlocksByGroups
    }

    /// Bytes for a column before the values of a chunk.
    fn header(&self) -> usize {
        if self.layout == Layout::ChunksByColumns { COLUMNS_HEADER } else { GROUPS_HEADER }
    }

    fn panel_bytes(&self, k: usize) -> usize {
        if self.by_chunks() {
            activation_chunks_bytes(self.r, self.header(), k)
        } else {
            k.div_ceil(BLOCK) * activation_block_bytes(self.r)
        }
    }

    unsafe fn pack<T: Activation + Datum>(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
        dst: &mut [u8],
    ) -> TractResult<()> {
        let panel_bytes = self.panel_bytes(t.shape()[k_axis]);
        let elements = t.shape()[k_axis] * t.shape()[mn_axis];
        crate::multithread::par_chunks_mut(dst, panel_bytes, elements, |first, dst| unsafe {
            let src = Source {
                ptr: t.as_ptr_unchecked::<T>(),
                k_stride: t.strides()[k_axis],
                mn_stride: t.strides()[mn_axis],
                k: t.shape()[k_axis],
                mn: t.shape()[mn_axis],
            };
            let panels = first..first + dst.len() / panel_bytes;
            let dst = dst.as_mut_ptr();
            if self.by_chunks() {
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    pack_chunks_avx512(&src, self, panels, dst);
                    return Ok(());
                }
                pack_chunks(&src, self, panels, dst);
                return Ok(());
            }
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
            {
                pack_activations_avx2(&src, self, panels, dst);
                return Ok(());
            }
            pack_activations(&src, self, panels, dst);
            Ok(())
        })
    }
}

impl Display for PackedQ8Activations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PackedQ8Activations[{:?},{},{:?}]", self.dt, self.r, self.layout)
    }
}

impl MMMInputFormat for PackedQ8Activations {
    fn prepare_tensor(&self, t: &Tensor, k_axis: usize, mn_axis: usize) -> TractResult<Tensor> {
        Ok(PackedMatrixStorage::new(self.prepare_one(t, k_axis, mn_axis)?)
            .into_tensor(t.datum_type()))
    }

    fn prepare_one_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        ensure!(t.datum_type() == self.dt);
        let (k, mn) = (t.shape()[k_axis], t.shape()[mn_axis]);
        let panel_bytes = self.panel_bytes(k);
        let panels = mn.div_ceil(self.r);
        let mut blob = unsafe { Blob::new_for_size_and_align(panels * panel_bytes, 64) };
        if mn % self.r != 0 {
            blob.as_bytes_mut()[(panels - 1) * panel_bytes..].fill(0);
        }
        if k * mn > 0 {
            unsafe {
                match self.dt {
                    DatumType::F32 => self.pack::<f32>(t, k_axis, mn_axis, blob.as_bytes_mut())?,
                    DatumType::F16 => self.pack::<f16>(t, k_axis, mn_axis, blob.as_bytes_mut())?,
                    dt => bail!("Activations in {dt:?} can not be rounded to 8 bits"),
                }
            }
        }
        Ok(Box::new(EagerPackedInput {
            fact: PackedExoticFact { format: Box::new(self.clone()), mn: mn.to_dim(), k },
            packed: blob.into(),
            panel_bytes,
            mn,
        }))
    }

    fn precursor(&self) -> WeightType {
        WeightType::Plain(self.dt)
    }

    fn simulate_precision_loss(&self, tensor: Tensor) -> TractResult<Tensor> {
        let dt = tensor.datum_type();
        let mut tensor = tensor.cast_to_dt(f32::datum_type())?.into_owned();
        ensure!(tensor.rank() == 2 && tensor.shape()[0] % BLOCK == 0);
        let (k, mn) = (tensor.shape()[0], tensor.shape()[1]);
        let mut plain = tensor.try_as_plain_ram_mut()?;
        let slice = plain.as_slice_mut::<f32>()?;
        let step = if self.by_chunks() { CHUNK } else { BLOCK };
        for (col, k0) in (0..mn).cartesian_product((0..k).step_by(step)) {
            let count = step.min(k - k0);
            // Zeros after the last ones change nothing to the scale.
            let mut values = [0f32; CHUNK];
            for (i, v) in values[..count].iter_mut().enumerate() {
                *v = slice[(k0 + i) * mn + col];
            }
            let mut quant = [0; CHUNK];
            let scale = quantize_block(&values, &mut quant);
            for (i, q) in quant[..count].iter().enumerate() {
                slice[(k0 + i) * mn + col] = *q as f32 * scale;
            }
        }
        if dt == f16::datum_type() { Ok(tensor) } else { Ok(tensor.cast_to_dt(dt)?.into_owned()) }
    }

    fn r(&self) -> usize {
        self.r
    }

    fn k_alignment(&self) -> usize {
        BLOCK
    }

    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        let k = if self.by_chunks() {
            k.clone().divceil(CHUNK) * self.r * self.header() + k.divceil(PIECE) * PIECE * self.r
        } else {
            k.divceil(BLOCK) * activation_block_bytes(self.r)
        };
        k * mn.divceil(self.r)
    }

    fn extract_at_mn_f16(&self, _: &EagerPackedInput, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("{self} is not read back")
    }

    fn extract_at_mn_f32(&self, _: &EagerPackedInput, _: usize, _: &mut [f32]) -> TractResult<()> {
        bail!("{self} is not read back")
    }
}

/// The packings every kernel of the family has, after the plain one it is not picked for.
pub const F32: usize = 1;
pub const F16: usize = 2;

/// Declares them on a kernel that reads the weights as they are kept.
pub fn with_packings<const MR: usize, const NR: usize>(
    k: crate::mmm::DynKernel<MR, NR, f32>,
    dt: DatumType,
) -> crate::mmm::DynKernel<MR, NR, f32> {
    let weights = PackedBlockQuantFormat::by_groups(&Q4_0, MR);
    with_weights(k, weights, PackedQ8Activations::new(dt, NR, Layout::BlocksByGroups))
}

/// The same, for a kernel that puts the codes of a chunk on one scale.
pub fn with_chunks<const MR: usize, const NR: usize>(
    k: crate::mmm::DynKernel<MR, NR, f32>,
    bq: &dyn BlockQuant,
    dt: DatumType,
) -> crate::mmm::DynKernel<MR, NR, f32> {
    let weights = PackedBlockQuantFormat::by_chunks(bq, MR);
    with_weights(k, weights, PackedQ8Activations::new(dt, NR, Layout::ChunksByGroups))
}

/// Declares one of them on a kernel that is not picked unless asked for.
pub fn with_weights<const MR: usize, const NR: usize>(
    k: crate::mmm::DynKernel<MR, NR, f32>,
    weights: impl MMMInputFormat,
    activations: PackedQ8Activations,
) -> crate::mmm::DynKernel<MR, NR, f32> {
    let mut k = k.with_packing(weights, activations);
    k.selectable = |packing| packing != 0 && crate::knobs::TRACT_Q40_INT8.get();
    k
}

/// Runs a kernel of the family: `add_blocks` adds the products of some blocks to the accumulators,
/// for as many of the first columns as it is told at least. It is given the packing first.
#[inline(always)]
pub unsafe fn run<const MR: usize, const NR: usize>(
    mut op: *const crate::mmm::FusedKerSpec<f32>,
    add_blocks: impl Fn(usize, *const u8, *const u8, usize, usize, &mut [[f32; NR]; MR]),
) -> isize {
    use crate::mmm::FusedKerSpec;
    let mut ab = [[0f32; NR]; MR];
    unsafe {
        loop {
            match *op {
                FusedKerSpec::Done => return 0,
                FusedKerSpec::AddMatMul { k, pa, pb, packing } if packing & 0xffff != 0 => {
                    // See `MatMatMulKer::live_cols`.
                    let live = match packing >> 16 {
                        0 => NR,
                        live => live,
                    };
                    add_blocks(packing & 0xffff, pa, pb, k.div_ceil(BLOCK), live, &mut ab)
                }
                FusedKerSpec::AddMatMul { k, pa, pb, packing } if packing >> 16 != 0 => {
                    let all = FusedKerSpec::AddMatMul { k, pa, pb, packing: packing & 0xffff };
                    if crate::generic::mmm::apply(&mut ab, &all) != 0 {
                        return 1;
                    }
                }
                _ => {
                    if crate::generic::mmm::apply(&mut ab, &*op) != 0 {
                        return 1;
                    }
                }
            }
            op = op.add(1);
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[cfg(feature = "multithread-mm")]
    #[test]
    fn activations_pack_alike_on_any_number_of_threads() -> TractResult<()> {
        use crate::multithread::{Executor, multithread_tract_scope};
        let (mn, k) = (83, 2048 + 7);
        let values = (0..mn * k).map(|i| ((i * 37) % 1013) as f32 - 500.).collect_vec();
        let input = Tensor::from_shape(&[mn, k], &values)?;
        let format = PackedQ8Activations::new(f32::datum_type(), 8, Layout::BlocksByGroups);
        let pack = |executor| {
            multithread_tract_scope(executor, || format.prepare_one(&input, 1, 0))
                .map(|p| p.downcast_ref::<EagerPackedInput>().unwrap().packed.as_bytes().to_vec())
        };
        let alone = pack(Executor::SingleThread)?;
        ensure!(alone == pack(Executor::multithread(3))?);
        // The scale of the last column of the first panel, then that of the first of the second.
        let scale = |col: usize| {
            values[col * k..][..BLOCK].iter().fold(0f32, |max, v| max.max(v.abs())) / 127.
        };
        let panel = (k.div_ceil(BLOCK)) * activation_block_bytes(8);
        let read = |at: usize| f32::from_le_bytes(alone[at..][..4].try_into().unwrap());
        ensure!((read(7 * 4), read(panel)) == (scale(7), scale(8)));
        Ok(())
    }

    #[test]
    fn weights_are_read_back() -> TractResult<()> {
        let (m, k) = (21, CHUNK + 96);
        let values = (0..m * k).map(|i| ((i * 37) % 101) as f32 - 50.).collect_vec();
        let quant = Q4_0.quant_f32(&values)?;
        let expected = Q4_0.dequant_f32(&quant)?;
        let expected = expected.try_as_plain_ram()?.as_slice::<f32>()?;
        for format in [
            PackedBlockQuantFormat::by_groups(&Q4_0, 16),
            PackedBlockQuantFormat::by_chunks(&Q4_0, 16),
        ] {
            let packed = format.pack(&quant, k)?;
            for mn in 0..m {
                let mut row = vec![0f32; k];
                format.extract_at_mn_f32(&packed, mn, &mut row)?;
                assert_eq!(row, expected[mn * k..][..k]);
                let mut row = vec![f16::ZERO; k];
                format.extract_at_mn_f16(&packed, mn, &mut row)?;
                assert_eq!(row[7], f16::from_f32(expected[mn * k + 7]));
            }
        }
        Ok(())
    }

    #[test]
    fn blocks_that_are_not_numbers() {
        let mut quant = [0; BLOCK];
        assert_eq!(quantize_block(&[0.; BLOCK], &mut quant), 0.);
        assert_eq!(quant, [0; BLOCK]);
        assert_eq!(quantize_block(&[f32::MIN_POSITIVE; BLOCK], &mut quant), 0.);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = [1.; BLOCK];
            values[BLOCK - 1] = bad;
            assert!(quantize_block(&values, &mut quant).is_nan());
        }
    }

    #[test]
    fn largest_value_takes_the_whole_range() {
        let mut quant = [0; BLOCK];
        let values = std::array::from_fn(|i| i as f32 - 31.);
        assert_eq!(quantize_block(&values, &mut quant), 31. / 127.);
        assert_eq!((quant[0], quant[31]), (-127, 0));
    }
}
