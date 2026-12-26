//! Q4_0 weights by activations in 8 bits, with VPDPBUSD.
//!
//! As the tiles of AMX want it, blocks of weights are put on one scale as they are read: the time
//! goes to waiting for them anyway, and a column gets the same sums whatever kernel takes it.

use crate::block_quant::q4_0_dot::{
    BLOCK, CHUNK, F16, F32, GROUP, GROUPS_HEADER, activation_chunks_bytes, run, weight_block_bytes,
    with_chunks,
};
use crate::mmm::FusedKerSpec;
use std::arch::x86_64::*;

/// What puts the codes of a chunk of 16 rows on one scale.
pub(super) struct ChunkScale {
    /// The scale of each row.
    pub(super) rows: __m512,
    to_ratio: __m512,
    blocks: *const __m256i,
}

impl ChunkScale {
    /// `pa` is where a chunk starts, with the scales of its `blocks` blocks.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn new(pa: *const u8, blocks: usize) -> ChunkScale {
        unsafe {
            let pa = pa as *const __m256i;
            let mut max = _mm512_setzero_ps();
            for b in 0..blocks {
                let scales = _mm512_cvtph_ps(_mm256_loadu_si256(pa.add(b)));
                max = _mm512_max_ps(max, _mm512_abs_ps(scales));
            }
            let some = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(max, _mm512_setzero_ps());
            // Codes go down to -8, which becomes 127 or -127 in the block with the largest scale.
            ChunkScale {
                rows: _mm512_mul_ps(max, _mm512_set1_ps(8. / 127.)),
                to_ratio: _mm512_maskz_div_ps(some, _mm512_set1_ps(127. / 8.), max),
                blocks: pa,
            }
        }
    }

    /// The scales of a block over those of the chunk, with 11 bits after the point, twice for each
    /// row.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn ratio(&self, block: usize) -> __m512i {
        unsafe {
            let scales = _mm512_cvtph_ps(_mm256_loadu_si256(self.blocks.add(block)));
            let ratio = _mm512_mul_ps(scales, self.to_ratio);
            let ratio = _mm512_cvtps_epi32(_mm512_mul_ps(ratio, _mm512_set1_ps(2048.)));
            _mm512_mask_blend_epi16(0xaaaa_aaaa, ratio, _mm512_slli_epi32::<16>(ratio))
        }
    }
}

/// The codes of 16 rows by 4 values of `k`, in the order of the rows, on the scale of their chunk
/// and plus `ZERO`. As `on_one_scale` of [`crate::block_quant::q4_0_dot`] rounds them.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn on_one_scale<const ZERO: i16>(pa: *const u8, ratio: __m512i) -> __m512i {
    unsafe {
        // The stream of weights is far larger than the caches, and the hardware stops at each page:
        // ask for every line, a page ahead.
        _mm_prefetch::<_MM_HINT_T0>(pa.wrapping_add(4096) as *const i8);
        let bytes = _mm256_loadu_si256(pa as *const __m256i);
        // Each code in the high half of its byte.
        let codes = _mm512_castsi256_si512(_mm256_slli_epi16::<4>(bytes));
        let codes = _mm512_inserti64x4::<1>(codes, bytes);
        // One byte out of two, alone at the top of 16 bits, the highest bit flipped for the zero
        // at 8: (a & b) ^ c.
        let (mask, zero) = (_mm512_set1_epi16(0xf000u16 as i16), _mm512_set1_epi16(i16::MIN));
        let even = _mm512_ternarylogic_epi32::<0x6a>(_mm512_slli_epi16::<8>(codes), mask, zero);
        let odd = _mm512_ternarylogic_epi32::<0x6a>(codes, mask, zero);
        // These have 8 bits after the point. Half a unit, for what cuts them to round.
        let half = _mm512_set1_epi16((ZERO << 8) | 128);
        let even = _mm512_add_epi16(_mm512_mulhrs_epi16(even, ratio), half);
        let odd = _mm512_add_epi16(_mm512_mulhrs_epi16(odd, ratio), half);
        // The high bytes of both: b out of the mask, c in it.
        let high = _mm512_set1_epi16(0xff00u16 as i16);
        _mm512_ternarylogic_epi32::<0xac>(high, _mm512_srli_epi16::<8>(even), odd)
    }
}

/// The first `N` of `NR` columns. A few cost little more than one: the weights are read once, and
/// reading them takes longer than the products.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn add_chunks<const N: usize, const NR: usize, const SUMS: usize>(
    pa: *const u8,
    pb: *const u8,
    blocks: usize,
    ab: &mut [[f32; NR]; 16],
) {
    const BLOCKS: usize = CHUNK / BLOCK;
    unsafe {
        let mut acc = [_mm512_setzero_ps(); N];
        for first in (0..blocks).step_by(BLOCKS) {
            let pa = pa.add(first * weight_block_bytes(16));
            let pb = pb.add(activation_chunks_bytes(NR, GROUPS_HEADER, first * BLOCK));
            let blocks = BLOCKS.min(blocks - first);
            let scale = ChunkScale::new(pa, blocks);
            // Several sums of each column, for them not to wait for each other.
            let mut sums = [[_mm512_setzero_si512(); N]; SUMS];
            let codes = pa.add(blocks * 32);
            for b in 0..blocks {
                let ratio = scale.ratio(b);
                for g in b * 8..(b + 1) * 8 {
                    let codes = codes.add(g * 32);
                    let codes = on_one_scale::<128>(codes, ratio);
                    let groups = pb.add(NR * GROUPS_HEADER + g * NR * GROUP) as *const i32;
                    for (col, sum) in sums[g % SUMS].iter_mut().enumerate() {
                        let group = _mm512_set1_epi32(*groups.add(col));
                        *sum = _mm512_dpbusd_epi32(*sum, codes, group);
                    }
                }
            }
            for col in 0..N {
                let zero = _mm512_set1_epi32(-*(pb as *const i32).add(NR + col));
                let sum = sums.iter().fold(zero, |a, b| _mm512_add_epi32(a, b[col]));
                let scale = _mm512_mul_ps(scale.rows, _mm512_set1_ps(*(pb as *const f32).add(col)));
                acc[col] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), scale, acc[col]);
            }
        }
        let mut by_col = [[0f32; 16]; N];
        for (col, acc) in by_col.iter_mut().zip(acc) {
            _mm512_storeu_ps(col.as_mut_ptr(), acc);
        }
        for (row, ab) in ab.iter_mut().enumerate() {
            for (ab, col) in ab.iter_mut().zip(&by_col) {
                *ab += col[row];
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn kernel_16x1(op: *const FusedKerSpec<f32>) -> isize {
    unsafe { run::<16, 1>(op, |pa, pb, blocks, _, ab| add_chunks::<1, 1, 4>(pa, pb, blocks, ab)) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn kernel_16x8(op: *const FusedKerSpec<f32>) -> isize {
    unsafe {
        run::<16, 8>(op, |pa, pb, blocks, live, ab| match live {
            1 => add_chunks::<1, 8, 2>(pa, pb, blocks, ab),
            2 => add_chunks::<2, 8, 2>(pa, pb, blocks, ab),
            3 => add_chunks::<3, 8, 2>(pa, pb, blocks, ab),
            4 => add_chunks::<4, 8, 2>(pa, pb, blocks, ab),
            5 => add_chunks::<5, 8, 2>(pa, pb, blocks, ab),
            6 => add_chunks::<6, 8, 2>(pa, pb, blocks, ab),
            7 => add_chunks::<7, 8, 2>(pa, pb, blocks, ab),
            _ => add_chunks::<8, 8, 2>(pa, pb, blocks, ab),
        })
    }
}

// Above every kernel that reads these weights as floats, whatever its instruction set.
MMMRustKernel!(x86_64; kernel_16x1 => avx512vnni_mmm_q40_16x1<f32>(16, 1) isa(X86_64Avx512Vnni)
    packing[1] = q40f32 => |k| with_chunks(k, f32::datum_type());
    packing[2] = q40f16 => |k| with_chunks(k, f16::datum_type());
    boost(|| 1000)
    store(f16)
);

MMMRustKernel!(x86_64; kernel_16x8 => avx512vnni_mmm_q40_16x8<f32>(16, 8) isa(X86_64Avx512Vnni)
    packing[1] = q40f32 => |k| with_chunks(k, f32::datum_type());
    packing[2] = q40f16 => |k| with_chunks(k, f16::datum_type());
    boost(|| 1000)
    store(f16)
    live_cols(true)
);

const _: () = assert!(F32 == 1 && F16 == 2);
