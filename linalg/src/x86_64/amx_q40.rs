//! Weights in the formats of ggml by activations in 8 bits, with the tiles of AMX.
//!
//! A group of four `k` of the weights, over 16 rows, is a row of a tile once its codes are bytes:
//! 64 `k` are a tile, which multiplies four tiles of 16 columns: loading them is what the products
//! wait for, and that of the weights then serves four times.
//!
//! Taking sums out of the tiles and scaling them costs more than the products. Blocks of 32 `k` have
//! scales of their own, so that the sums would leave after each: the codes of a chunk of 8 blocks
//! are first put on one scale, in the 8 bits that they are widened to anyway. The kernels of
//! [`super::q40_dot`] do the same, for a column to have the same sums among a few or among many.
//!
//! The weights are kept as [`super::q40_dot`] reads them, and a panel of them is widened once for
//! all the columns it multiplies.

use super::amx_int8_wide::Aligned;
use super::q40_dot::{ChunkScale, FROM_4_BITS, FROM_8_BITS, FROM_Q4_0, weights_bytes};
use crate::block_quant::ggml_dot::read_row_in_8_bits;
use crate::block_quant::q4_0_dot::{
    BLOCK, CHUNK, COLS, COLUMNS_HEADER, F16, F32, GROUP, Layout, PIECE, PackedQ8Activations,
    activation_chunks_bytes, weight_chunks_bytes, with_weights,
};
use crate::block_quant::{PackedBlockQuantFormat, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0};
use crate::generic::mmm::apply;
use crate::mmm::{
    EagerPackedInput, FusedKerSpec, MMMInputFormat, MMMInputValue, OutputStoreKer,
    PackedExoticFact, PackedMatrixStorage,
};
use crate::{WeightType, f16};
use std::arch::asm;
use std::arch::x86_64::*;
use std::fmt::Display;
use std::mem::MaybeUninit;
use tract_data::internal::*;

const MR: usize = 16;
const NR: usize = 64;
/// Tiles of columns.
const TILES: usize = NR / COLS;
/// Groups of four `k` in a block.
const GROUPS: usize = BLOCK / GROUP;
/// Bytes of a tile.
const TILE: usize = MR * PIECE;

/// Weights in panels of 16 rows, their codes as bytes between -127 and 127: chunks laid out as
/// those of the activations, with the groups of four `k` of all the rows side by side. Out of Q4_0
/// when nothing else is said: extractors make it out of the other formats.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PackedWide;

fn kept() -> PackedBlockQuantFormat {
    PackedBlockQuantFormat::by_chunks(&Q4_0, MR)
}

impl PackedWide {
    /// Every panel of `kept`, widened.
    fn widen(&self, kept: &EagerPackedInput) -> TractResult<EagerPackedInput> {
        let k = kept.k();
        let panel_bytes = weight_chunks_bytes(MR, k);
        let mut blob =
            unsafe { Blob::new_for_size_and_align(panel_bytes * kept.mn().div_ceil(MR), 128) };
        if panel_bytes > 0 {
            for (panel, wide) in blob.chunks_exact_mut(panel_bytes).enumerate() {
                unsafe { q40_to_wide_q40.extract(kept, panel, wide.as_mut_ptr())? };
            }
        }
        Ok(EagerPackedInput {
            fact: PackedExoticFact { format: Box::new(self.clone()), mn: kept.mn().to_dim(), k },
            packed: blob.into(),
            panel_bytes,
            mn: kept.mn(),
        })
    }

    fn row(data: &EagerPackedInput, mn: usize, write: impl FnMut(usize, f32)) {
        let panel = &data.packed[mn / MR * data.panel_bytes..][..data.panel_bytes];
        read_row_in_8_bits(panel, MR, mn % MR, data.k(), write);
    }
}

impl Display for PackedWide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PackedWide[{MR}]")
    }
}

impl MMMInputFormat for PackedWide {
    fn prepare_tensor(&self, t: &Tensor, k_axis: usize, mn_axis: usize) -> TractResult<Tensor> {
        Ok(PackedMatrixStorage::new(self.prepare_one(t, k_axis, mn_axis)?)
            .into_tensor(t.datum_type()))
    }

    fn prepare_one_view(
        &self,
        _t: &TensorView,
        _k_axis: usize,
        _mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        bail!("{self} is made out of packed weights")
    }

    fn prepare_one(
        &self,
        t: &Tensor,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<Box<dyn MMMInputValue>> {
        let kept = kept().prepare_one(t, k_axis, mn_axis)?;
        let kept = kept.downcast_ref::<EagerPackedInput>().context("Weights in one piece")?;
        Ok(Box::new(self.widen(kept)?))
    }

    fn precursor(&self) -> WeightType {
        kept().precursor()
    }

    fn on_the_fly(&self) -> bool {
        true
    }

    fn simulate_precision_loss(&self, tensor: Tensor) -> TractResult<Tensor> {
        MMMInputFormat::simulate_precision_loss(&kept(), tensor)
    }

    fn r(&self) -> usize {
        MR
    }

    fn k_alignment(&self) -> usize {
        BLOCK
    }

    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        (k.clone().divceil(CHUNK) * MR * 4 + k.divceil(PIECE) * TILE) * mn.divceil(MR)
    }

    fn extract_at_mn_f16(
        &self,
        data: &EagerPackedInput,
        mn: usize,
        slice: &mut [f16],
    ) -> TractResult<()> {
        ensure!(slice.len() == data.k() && mn < data.mn());
        Self::row(data, mn, |k, x| slice[k] = f16::from_f32(x));
        Ok(())
    }

    fn extract_at_mn_f32(
        &self,
        data: &EagerPackedInput,
        mn: usize,
        slice: &mut [f32],
    ) -> TractResult<()> {
        ensure!(slice.len() == data.k() && mn < data.mn());
        Self::row(data, mn, |k, x| slice[k] = x);
        Ok(())
    }
}

panel_extractor!(x86_64; widen_panel::<FROM_Q4_0> as q40_to_wide_q40(
        Box::new(kept()), PackedWide)
    isa(X86_64Avx512f));
panel_extractor!(x86_64; widen_panel::<FROM_4_BITS> as q41_to_wide(
        Box::new(PackedBlockQuantFormat::by_chunks(&Q4_1, MR)), PackedWide)
    isa(X86_64Avx512f));
panel_extractor!(x86_64; widen_panel::<FROM_4_BITS> as q4k_to_wide(
        Box::new(PackedBlockQuantFormat::by_chunks(&Q4_K, MR)), PackedWide)
    isa(X86_64Avx512f));
panel_extractor!(x86_64; widen_panel::<FROM_8_BITS> as q5k_to_wide(
        Box::new(PackedBlockQuantFormat::by_chunks(&Q5_K, MR)), PackedWide)
    isa(X86_64Avx512f));
panel_extractor!(x86_64; widen_panel::<FROM_8_BITS> as q6k_to_wide(
        Box::new(PackedBlockQuantFormat::by_chunks(&Q6_K, MR)), PackedWide)
    isa(X86_64Avx512f));
panel_extractor!(x86_64; widen_panel::<FROM_8_BITS> as q80_to_wide(
        Box::new(PackedBlockQuantFormat::by_chunks(&Q8_0, MR)), PackedWide)
    isa(X86_64Avx512f));

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn widen_panel<const FROM: usize>(input: *const u8, output: *mut u8, k: usize) {
    unsafe {
        for k0 in (0..k).step_by(CHUNK) {
            let from = input.add(weights_bytes::<FROM>(k0 / BLOCK));
            let to = output.add(weight_chunks_bytes(MR, k0));
            let blocks = CHUNK.min(k - k0) / BLOCK;
            let scale = ChunkScale::<FROM>::new(from, blocks);
            _mm512_storeu_ps(to as *mut f32, scale.rows);
            let from = from.add(ChunkScale::<FROM>::header(blocks));
            let to = to.add(MR * 4) as *mut __m512i;
            for b in 0..blocks {
                let to_one = scale.block::<0>(b);
                for g in b * GROUPS..(b + 1) * GROUPS {
                    let codes = ChunkScale::<FROM>::codes::<0>(from, g, to_one);
                    _mm512_storeu_si512(to.add(g), codes);
                }
            }
            for g in blocks * GROUPS..(blocks * BLOCK).next_multiple_of(PIECE) / GROUP {
                _mm512_storeu_si512(to.add(g), _mm512_setzero_si512());
            }
        }
    }
}

/// Tiles 0 to 3 for the sums, a row of 16 i32 for each column; 4 for the weights, 16 rows of 64
/// bytes; 5 for activations, a row of 64 bytes for each column, and 6 for those of a last tile
/// which is not full.
fn config(cols: usize) -> Aligned<[u8; 64]> {
    let mut config = [0u8; 64];
    config[0] = 1;
    let last = cols - (cols.div_ceil(COLS) - 1) * COLS;
    let mut set = |tile: usize, rows: usize| {
        config[16 + 2 * tile] = 64;
        config[48 + tile] = rows as u8;
    };
    for tile in 0..cols.div_ceil(COLS) {
        set(tile, COLS.min(cols - tile * COLS));
    }
    set(4, PIECE / GROUP);
    set(5, COLS);
    set(6, last);
    Aligned(config)
}

/// The sums, column after column.
type Columns = Aligned<[[f32; MR]; NR]>;

/// Adds the sums of a chunk for the first `live` columns of a tile, times the scales of its rows
/// and of its columns.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn scale_in(
    acc: &mut [[f32; MR]; COLS],
    sums: &[[i32; MR]; COLS],
    rows: __m512,
    cols: *const f32,
    live: usize,
) {
    for (col, (acc, sums)) in acc.iter_mut().zip(sums).enumerate().take(live) {
        unsafe {
            let sums = _mm512_cvtepi32_ps(_mm512_load_si512(sums.as_ptr() as *const __m512i));
            let scale = _mm512_mul_ps(rows, _mm512_set1_ps(*cols.add(col)));
            let sums = _mm512_fmadd_ps(sums, scale, _mm512_load_ps(acc.as_ptr()));
            _mm512_store_ps(acc.as_mut_ptr(), sums);
        }
    }
}

/// An instruction on the tile of sums `$tile`, between `$before` and `$after`.
macro_rules! on_sums {
    ($tile: expr, $before: literal, $after: literal $($args: tt)*) => {
        match $tile {
            0 => asm!(concat!($before, "tmm0", $after) $($args)*),
            1 => asm!(concat!($before, "tmm1", $after) $($args)*),
            2 => asm!(concat!($before, "tmm2", $after) $($args)*),
            _ => asm!(concat!($before, "tmm3", $after) $($args)*),
        }
    };
}

/// The sums of a chunk of `pieces` tiles of weights: `full` tiles of 16 columns, and one more if
/// there is a `last`. The tiles are configured.
#[inline(always)]
unsafe fn sum_chunk(
    a: *const u8,
    b: *const u8,
    pieces: usize,
    (full, last): (usize, bool),
    sums: &mut [Aligned<[[i32; MR]; COLS]>; TILES],
) {
    unsafe {
        for tile in 0..full + last as usize {
            on_sums!(tile, "tilezero ", "", options(nostack, nomem, preserves_flags));
        }
        for piece in 0..pieces {
            asm!(
                "tileloadd tmm4, [{a} + {stride}]",
                a = in(reg) a.add(piece * TILE), stride = in(reg) PIECE,
                options(nostack, preserves_flags, readonly)
            );
            let columns = b.add(piece * TILE);
            for tile in 0..full {
                on_sums!(
                    tile, "tileloadd tmm5, [{b} + {stride}]\ntdpbssd ", ", tmm5, tmm4",
                    b = in(reg) columns.add(tile * pieces * TILE), stride = in(reg) PIECE,
                    options(nostack, preserves_flags, readonly)
                );
            }
            if last {
                on_sums!(
                    full, "tileloadd tmm6, [{b} + {stride}]\ntdpbssd ", ", tmm6, tmm4",
                    b = in(reg) columns.add(full * pieces * TILE), stride = in(reg) PIECE,
                    options(nostack, preserves_flags, readonly)
                );
            }
        }
        for (tile, sums) in sums.iter_mut().enumerate().take(full + last as usize) {
            on_sums!(
                tile, "tilestored [{sums} + {stride}], ", "",
                sums = in(reg) sums.0.as_mut_ptr(), stride = in(reg) PIECE,
                options(nostack, preserves_flags)
            );
        }
    }
}

/// Adds the products of the first `live` columns.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn add_chunks(pa: *const u8, pb: *const u8, k: usize, live: usize, ab: &mut Columns) {
    unsafe {
        let mut sums = [const { Aligned([[0i32; MR]; COLS]) }; TILES];
        let config = config(live);
        asm!("ldtilecfg [{}]", in(reg) &config, options(nostack, preserves_flags, readonly));
        for k0 in (0..k).step_by(CHUNK) {
            let a = pa.add(weight_chunks_bytes(MR, k0));
            let b = pb.add(activation_chunks_bytes(NR, COLUMNS_HEADER, k0));
            let pieces = CHUNK.min(k - k0).div_ceil(PIECE);
            let (codes, columns) = (a.add(MR * 4), b.add(NR * COLUMNS_HEADER));
            if live == NR {
                // Known beforehand, for the compiler to unroll the loops.
                sum_chunk(codes, columns, pieces, (TILES, false), &mut sums);
            } else {
                let tiles = (live / COLS, live % COLS > 0);
                sum_chunk(codes, columns, pieces, tiles, &mut sums);
            }
            let rows = _mm512_loadu_ps(a as *const f32);
            for (tile, sums) in sums.iter().enumerate().take(live.div_ceil(COLS)) {
                let acc = ab.0[tile * COLS..].first_chunk_mut().unwrap();
                let cols = (b as *const f32).add(tile * COLS);
                scale_in(acc, &sums.0, rows, cols, COLS.min(live - tile * COLS));
            }
        }
        asm!("tilerelease", options(nostack, nomem, preserves_flags));
    }
}

/// Stores the columns whole, if C has them in one piece.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn store(ab: &[[f32; MR]], c: &OutputStoreKer) -> bool {
    if c.row_byte_stride != c.item_size as isize || !matches!(c.item_size, 2 | 4) {
        return false;
    }
    unsafe {
        for (col, ab) in ab.iter().enumerate() {
            let to = c.ptr.offset(c.col_byte_stride * col as isize);
            // Columns are far apart: the hardware does not see that the next rows come next.
            _mm_prefetch::<_MM_HINT_ET0>(to.wrapping_add(MR * c.item_size) as *const i8);
            let ab = _mm512_load_ps(ab.as_ptr());
            if c.item_size == 4 {
                _mm512_storeu_ps(to as *mut f32, ab);
            } else {
                let ab = _mm512_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(ab);
                _mm256_storeu_si256(to as *mut __m256i, ab);
            }
        }
    }
    true
}

/// The rare operations, on rows as the portable code has them.
#[inline(never)]
unsafe fn apply_by_rows(ab: &mut Columns, op: &FusedKerSpec<f32>) -> isize {
    let mut rows: [[f32; NR]; MR] =
        std::array::from_fn(|row| std::array::from_fn(|col| ab.0[col][row]));
    let result = unsafe { apply(&mut rows, op) };
    for (col, ab) in ab.0.iter_mut().enumerate() {
        for (row, ab) in ab.iter_mut().enumerate() {
            *ab = rows[row][col];
        }
    }
    result
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn kernel_16x64(mut op: *const FusedKerSpec<f32>) -> isize {
    let mut ab = MaybeUninit::<Columns>::uninit();
    // Columns that `ab` has. Those after are zeros, or not live: a tile of a few columns, which is
    // what every token of an answer takes, has no time for them.
    let mut known = 0;
    unsafe {
        let ab = &mut *ab.as_mut_ptr();
        let know = |ab: &mut Columns, known: &mut usize, cols: usize| {
            for col in *known..cols {
                _mm512_store_ps(ab.0[col].as_mut_ptr(), _mm512_setzero_ps());
            }
            *known = cols.max(*known);
        };
        let mut live = NR;
        loop {
            match &*op {
                FusedKerSpec::Done => return 0,
                FusedKerSpec::Clear => known = 0,
                FusedKerSpec::AddMatMul { k, pa, pb, packing }
                    if matches!(packing & 0xffff, F32 | F16) =>
                {
                    live = match packing >> 16 & 0xff {
                        0 => NR,
                        live => live,
                    };
                    know(ab, &mut known, live);
                    add_chunks(*pa, *pb, *k, live, ab);
                }
                FusedKerSpec::AddMatMul { k, pa, pb, packing } => {
                    know(ab, &mut known, NR);
                    let (k, pa, pb, packing) = (*k, *pa, *pb, packing & 0xffff);
                    let all = FusedKerSpec::AddMatMul { k, pa, pb, packing };
                    if apply_by_rows(ab, &all) != 0 {
                        return 1;
                    }
                }
                FusedKerSpec::Store(c) if known >= live && store(&ab.0[..live], c) => {}
                other => {
                    know(ab, &mut known, NR);
                    if apply_by_rows(ab, other) != 0 {
                        return 1;
                    }
                }
            }
            op = op.add(1);
        }
    }
}

// Above its VNNI counterparts.
MMMRustKernel!(x86_64; kernel_16x64 => avx512amx_mmm_q40_16x64<f32>(16, 64) isa(X86_64Avx512f, X86_64AmxInt8)
    packing[1] = q40f32 => |k| with_weights(k, PackedWide, PackedQ8Activations::new(f32::datum_type(), 64, Layout::ChunksByColumns));
    packing[2] = q40f16 => |k| with_weights(k, PackedWide, PackedQ8Activations::new(f16::datum_type(), 64, Layout::ChunksByColumns));
    boost(|| 2000)
    store(f16)
    live_cols(true)
);

const _: () = assert!(F32 == 1 && F16 == 2 && MR * GROUP == 64 && CHUNK % PIECE == 0);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::mmm::tests::packed_packed::PackedPackedProblem;
    use crate::mmm::{DynKernel, MatMatMulKer};
    use crate::x86_64::q40_dot::{avx512vnni_mmm_q40_16x1, avx512vnni_mmm_q40_16x8};

    /// A last chunk that is not whole, with values far smaller than those before: what is left of
    /// these must weigh neither on its scales nor on its sums.
    #[test]
    fn short_chunks_have_scales_of_their_own() -> TractResult<()> {
        for k in [CHUNK + BLOCK, 2 * CHUNK + 3 * BLOCK] {
            let value = |k: usize, ix: usize| {
                let x = ((k * 7 + ix * 5) % 17) as f32 - 8.;
                if k < CHUNK { x } else { x / 100. }
            };
            let a: Vec<f32> = (0..MR * k).map(|ix| value(ix % k, ix / k)).collect();
            // Nothing from the large values, for the small ones to be all there is in the sums.
            let a = a.into_iter().enumerate();
            let a: Vec<f32> = a.map(|(ix, a)| if ix % k < CHUNK { 0. } else { a }).collect();
            let b: Vec<f32> = (0..NR * k).map(|ix| value(ix / NR, ix % NR)).collect();
            for packing in [F32, F16] {
                PackedPackedProblem::kernel(&*avx512amx_mmm_q40_16x64, packing, &*a, &*b)
                    .check()?;
            }
        }
        Ok(())
    }

    /// The text a model writes must not depend on how many tokens go through it together.
    #[test]
    fn columns_are_the_same_among_any_number() -> TractResult<()> {
        fn columns<const NR: usize>(
            ker: &DynKernel<MR, NR, f32>,
            packing: usize,
        ) -> TractResult<Vec<f32>> {
            // K-quants go by whole chunks.
            let k = 2 * CHUNK + if matches!(packing, 5..=10) { 0 } else { 5 * BLOCK };
            let value = |k: usize, ix: usize| ((k * 7919 + ix * 104_729) % 1009) as f32 / 61. - 8.;
            let a: Vec<f32> = (0..MR * k).map(|ix| value(ix % k, ix / k)).collect();
            // The first column, everywhere.
            let b: Vec<f32> = (0..NR * k).map(|ix| value(ix / NR, 99)).collect();
            let found = PackedPackedProblem::kernel(ker, packing, a, b).run()?;
            Ok(found.try_as_plain_ram()?.as_slice::<f32>()?.to_vec())
        }
        if !avx512amx_mmm_q40_16x64.runnable() {
            return Ok(());
        }
        for packing in 1..avx512vnni_mmm_q40_16x1.packings().len() {
            let one = columns(&avx512vnni_mmm_q40_16x1, packing)?;
            for (ix, x) in columns(&avx512vnni_mmm_q40_16x8, packing)?.iter().enumerate() {
                assert_eq!(*x, one[ix / 8], "{packing}");
            }
            if matches!(packing, F32 | F16) {
                for (ix, x) in columns(&avx512amx_mmm_q40_16x64, packing)?.iter().enumerate() {
                    assert_eq!(*x, one[ix / NR]);
                }
            }
        }
        Ok(())
    }
}
