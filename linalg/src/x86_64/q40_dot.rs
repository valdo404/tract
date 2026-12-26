//! Weights in the formats of ggml by activations in 8 bits, with VPDPBUSD.
//!
//! As the tiles of AMX want it, blocks of weights are put on one scale as they are read: the time
//! goes to waiting for them anyway, and a column gets the same sums whatever kernel takes it.

use crate::block_quant::ggml_dot::{MAX_RATIO, zeros_block_bytes};
use crate::block_quant::q4_0_dot::{
    BLOCK, CHUNK, F16, F32, GROUP, GROUPS_HEADER, activation_chunks_bytes, run, weight_block_bytes,
    weight_chunks_bytes, with_chunks,
};
use crate::block_quant::{Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0};
use crate::mmm::FusedKerSpec;
use std::arch::x86_64::*;

/// Codes in 4 bits around their zero, and a scale for each block.
pub(super) const FROM_Q4_0: usize = 0;
/// Codes in 4 bits, a scale for each block and what their middle is worth.
pub(super) const FROM_4_BITS: usize = 1;
/// Codes in 8 bits, on the scale of their chunk already.
pub(super) const FROM_8_BITS: usize = 2;

/// Bytes of the first `blocks` of 16 rows.
pub(super) const fn weights_bytes<const FROM: usize>(blocks: usize) -> usize {
    match FROM {
        FROM_Q4_0 => blocks * weight_block_bytes(16),
        FROM_4_BITS => blocks * zeros_block_bytes(16),
        _ => weight_chunks_bytes(16, blocks * BLOCK),
    }
}

/// What puts the codes of a chunk of 16 rows on one scale.
pub(super) struct ChunkScale<const FROM: usize> {
    /// The scale of each row.
    pub(super) rows: __m512,
    to_ratio: __m512,
    scales: *const __m256i,
    zeros: *const __m256i,
}

/// What puts the codes of a block on the scale of its chunk, twice for each row.
#[derive(Clone, Copy)]
pub(super) struct BlockScale {
    /// The scale over that of the chunk, with 11 bits after the point.
    ratio: __m512i,
    /// What is added then, with 8 bits after the point. Half a unit is in it, for what cuts these
    /// bits to round.
    add: __m512i,
}

/// The integers of `x`, each as both halves of its lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn twice(x: __m512) -> __m512i {
    let x = _mm512_cvtps_epi32(x);
    _mm512_mask_blend_epi16(0xaaaa_aaaa, x, _mm512_slli_epi32::<16>(x))
}

impl<const FROM: usize> ChunkScale<FROM> {
    /// Where the codes start, after the scales of a chunk of `blocks` blocks.
    pub(super) const fn header(blocks: usize) -> usize {
        match FROM {
            FROM_Q4_0 => blocks * 32,
            FROM_4_BITS => blocks * 64,
            _ => 64,
        }
    }

    /// `pa` is where a chunk starts, with the scales of its `blocks` blocks.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn new(pa: *const u8, blocks: usize) -> Self {
        unsafe {
            let scales = pa as *const __m256i;
            let zeros = scales.add(blocks);
            let load = |from: *const __m256i, b| _mm512_cvtph_ps(_mm256_loadu_si256(from.add(b)));
            let mut max = _mm512_setzero_ps();
            let (rows, one) = match FROM {
                FROM_Q4_0 => {
                    for b in 0..blocks {
                        max = _mm512_max_ps(max, _mm512_abs_ps(load(scales, b)));
                    }
                    // Codes go down to -8, which becomes 127 or -127 in the block with the largest
                    // scale.
                    (_mm512_mul_ps(max, _mm512_set1_ps(8. / 127.)), _mm512_set1_ps(127. / 8.))
                }
                FROM_4_BITS => {
                    let to_one = _mm512_set1_ps(1. / 127.);
                    let to_ratio = _mm512_set1_ps(1. / MAX_RATIO);
                    for b in 0..blocks {
                        let (scale, zero) = (load(scales, b), load(zeros, b));
                        let first = _mm512_fnmadd_ps(scale, _mm512_set1_ps(8.), zero);
                        let last = _mm512_fmadd_ps(scale, _mm512_set1_ps(7.), zero);
                        let ends = _mm512_max_ps(_mm512_abs_ps(first), _mm512_abs_ps(last));
                        max = _mm512_max_ps(max, _mm512_mul_ps(ends, to_one));
                        max = _mm512_max_ps(max, _mm512_mul_ps(_mm512_abs_ps(scale), to_ratio));
                    }
                    (max, _mm512_set1_ps(1.))
                }
                _ => (_mm512_loadu_ps(pa as *const f32), _mm512_setzero_ps()),
            };
            let some = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(max, _mm512_setzero_ps());
            ChunkScale { rows, to_ratio: _mm512_maskz_div_ps(some, one, max), scales, zeros }
        }
    }

    /// For the codes to be plus `ZERO`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn block<const ZERO: i16>(&self, block: usize) -> BlockScale {
        unsafe {
            let load = |from: *const __m256i| {
                _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256(from.add(block))), self.to_ratio)
            };
            let mut add = _mm512_set1_epi16((ZERO << 8) | 128);
            if FROM == FROM_8_BITS {
                return BlockScale { ratio: _mm512_setzero_si512(), add };
            }
            if FROM == FROM_4_BITS {
                let zeros = twice(_mm512_mul_ps(load(self.zeros), _mm512_set1_ps(256.)));
                add = _mm512_add_epi16(add, zeros);
            }
            let ratio = twice(_mm512_mul_ps(load(self.scales), _mm512_set1_ps(2048.)));
            BlockScale { ratio, add }
        }
    }

    /// Codes of 16 rows by 4 values of `k`, the group `group` of those at `codes`, in the order of
    /// the rows, on the scale of their chunk and plus `ZERO`. As `on_one_scale` of
    /// [`crate::block_quant::q4_0_dot`] and of [`crate::block_quant::ggml_dot`] round them.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn codes<const ZERO: i16>(
        codes: *const u8,
        group: usize,
        scale: BlockScale,
    ) -> __m512i {
        unsafe {
            // The stream of weights is far larger than the caches, and the hardware stops at each
            // page: ask for every line, a page ahead.
            if FROM == FROM_8_BITS {
                let pa = codes.add(group * 64);
                _mm_prefetch::<_MM_HINT_T0>(pa.wrapping_add(4096) as *const i8);
                let codes = _mm512_loadu_si512(pa as *const __m512i);
                return _mm512_xor_si512(codes, _mm512_set1_epi8(ZERO as i8));
            }
            let pa = codes.add(group * 32);
            _mm_prefetch::<_MM_HINT_T0>(pa.wrapping_add(4096) as *const i8);
            let bytes = _mm256_loadu_si256(pa as *const __m256i);
            // Each code in the high half of its byte.
            let codes = _mm512_castsi256_si512(_mm256_slli_epi16::<4>(bytes));
            let codes = _mm512_inserti64x4::<1>(codes, bytes);
            // One byte out of two, alone at the top of 16 bits, the highest bit flipped for the
            // zero at 8: (a & b) ^ c.
            let (mask, zero) = (_mm512_set1_epi16(0xf000u16 as i16), _mm512_set1_epi16(i16::MIN));
            let even = _mm512_ternarylogic_epi32::<0x6a>(_mm512_slli_epi16::<8>(codes), mask, zero);
            let odd = _mm512_ternarylogic_epi32::<0x6a>(codes, mask, zero);
            // These have 8 bits after the point.
            let even = _mm512_add_epi16(_mm512_mulhrs_epi16(even, scale.ratio), scale.add);
            let odd = _mm512_add_epi16(_mm512_mulhrs_epi16(odd, scale.ratio), scale.add);
            // The high bytes of both: b out of the mask, c in it.
            let high = _mm512_set1_epi16(0xff00u16 as i16);
            _mm512_ternarylogic_epi32::<0xac>(high, _mm512_srli_epi16::<8>(even), odd)
        }
    }
}

/// The first `N` of `NR` columns. A few cost little more than one: the weights are read once, and
/// reading them takes longer than the products.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn add_chunks<const FROM: usize, const N: usize, const NR: usize, const SUMS: usize>(
    pa: *const u8,
    pb: *const u8,
    blocks: usize,
    ab: &mut [[f32; NR]; 16],
) {
    const BLOCKS: usize = CHUNK / BLOCK;
    unsafe {
        let mut acc = [_mm512_setzero_ps(); N];
        for first in (0..blocks).step_by(BLOCKS) {
            let pa = pa.add(weights_bytes::<FROM>(first));
            let pb = pb.add(activation_chunks_bytes(NR, GROUPS_HEADER, first * BLOCK));
            let blocks = BLOCKS.min(blocks - first);
            let scale = ChunkScale::<FROM>::new(pa, blocks);
            // Several sums of each column, for them not to wait for each other.
            let mut sums = [[_mm512_setzero_si512(); N]; SUMS];
            let codes = pa.add(ChunkScale::<FROM>::header(blocks));
            for b in 0..blocks {
                let to_one = scale.block::<128>(b);
                for g in b * 8..(b + 1) * 8 {
                    let codes = ChunkScale::<FROM>::codes::<128>(codes, g, to_one);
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

/// By packing, as the kernels below have them: each format by activations in f32, then in f16.
const fn weights_of(packing: usize) -> usize {
    match packing {
        F32 | F16 => FROM_Q4_0,
        3..=6 => FROM_4_BITS,
        _ => FROM_8_BITS,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn kernel_16x1(op: *const FusedKerSpec<f32>) -> isize {
    unsafe {
        run::<16, 1>(op, |packing, pa, pb, blocks, _, ab| match weights_of(packing) {
            FROM_Q4_0 => add_chunks::<FROM_Q4_0, 1, 1, 4>(pa, pb, blocks, ab),
            FROM_4_BITS => add_chunks::<FROM_4_BITS, 1, 1, 4>(pa, pb, blocks, ab),
            _ => add_chunks::<FROM_8_BITS, 1, 1, 4>(pa, pb, blocks, ab),
        })
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn add_live_chunks<const FROM: usize>(
    pa: *const u8,
    pb: *const u8,
    blocks: usize,
    live: usize,
    ab: &mut [[f32; 8]; 16],
) {
    unsafe {
        match live {
            1 => add_chunks::<FROM, 1, 8, 2>(pa, pb, blocks, ab),
            2 => add_chunks::<FROM, 2, 8, 2>(pa, pb, blocks, ab),
            3 => add_chunks::<FROM, 3, 8, 2>(pa, pb, blocks, ab),
            4 => add_chunks::<FROM, 4, 8, 2>(pa, pb, blocks, ab),
            5 => add_chunks::<FROM, 5, 8, 2>(pa, pb, blocks, ab),
            6 => add_chunks::<FROM, 6, 8, 2>(pa, pb, blocks, ab),
            7 => add_chunks::<FROM, 7, 8, 2>(pa, pb, blocks, ab),
            _ => add_chunks::<FROM, 8, 8, 2>(pa, pb, blocks, ab),
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn kernel_16x8(op: *const FusedKerSpec<f32>) -> isize {
    unsafe {
        run::<16, 8>(op, |packing, pa, pb, blocks, live, ab| match weights_of(packing) {
            FROM_Q4_0 => add_live_chunks::<FROM_Q4_0>(pa, pb, blocks, live, ab),
            FROM_4_BITS => add_live_chunks::<FROM_4_BITS>(pa, pb, blocks, live, ab),
            _ => add_live_chunks::<FROM_8_BITS>(pa, pb, blocks, live, ab),
        })
    }
}

// Above every kernel that reads these weights as floats, whatever its instruction set.
MMMRustKernel!(x86_64; kernel_16x1 => avx512vnni_mmm_q40_16x1<f32>(16, 1) isa(X86_64Avx512Vnni)
    packing[1] = q40f32 => |k| with_chunks(k, &Q4_0, f32::datum_type());
    packing[2] = q40f16 => |k| with_chunks(k, &Q4_0, f16::datum_type());
    packing[3] = q41f32 => |k| with_chunks(k, &Q4_1, f32::datum_type());
    packing[4] = q41f16 => |k| with_chunks(k, &Q4_1, f16::datum_type());
    packing[5] = q4kf32 => |k| with_chunks(k, &Q4_K, f32::datum_type());
    packing[6] = q4kf16 => |k| with_chunks(k, &Q4_K, f16::datum_type());
    packing[7] = q5kf32 => |k| with_chunks(k, &Q5_K, f32::datum_type());
    packing[8] = q5kf16 => |k| with_chunks(k, &Q5_K, f16::datum_type());
    packing[9] = q6kf32 => |k| with_chunks(k, &Q6_K, f32::datum_type());
    packing[10] = q6kf16 => |k| with_chunks(k, &Q6_K, f16::datum_type());
    packing[11] = q80f32 => |k| with_chunks(k, &Q8_0, f32::datum_type());
    packing[12] = q80f16 => |k| with_chunks(k, &Q8_0, f16::datum_type());
    boost(|| 1000)
    store(f16)
);

MMMRustKernel!(x86_64; kernel_16x8 => avx512vnni_mmm_q40_16x8<f32>(16, 8) isa(X86_64Avx512Vnni)
    packing[1] = q40f32 => |k| with_chunks(k, &Q4_0, f32::datum_type());
    packing[2] = q40f16 => |k| with_chunks(k, &Q4_0, f16::datum_type());
    packing[3] = q41f32 => |k| with_chunks(k, &Q4_1, f32::datum_type());
    packing[4] = q41f16 => |k| with_chunks(k, &Q4_1, f16::datum_type());
    packing[5] = q4kf32 => |k| with_chunks(k, &Q4_K, f32::datum_type());
    packing[6] = q4kf16 => |k| with_chunks(k, &Q4_K, f16::datum_type());
    packing[7] = q5kf32 => |k| with_chunks(k, &Q5_K, f32::datum_type());
    packing[8] = q5kf16 => |k| with_chunks(k, &Q5_K, f16::datum_type());
    packing[9] = q6kf32 => |k| with_chunks(k, &Q6_K, f32::datum_type());
    packing[10] = q6kf16 => |k| with_chunks(k, &Q6_K, f16::datum_type());
    packing[11] = q80f32 => |k| with_chunks(k, &Q8_0, f32::datum_type());
    packing[12] = q80f16 => |k| with_chunks(k, &Q8_0, f16::datum_type());
    boost(|| 1000)
    store(f16)
    live_cols(true)
);

const _: () = assert!(F32 == 1 && F16 == 2);
