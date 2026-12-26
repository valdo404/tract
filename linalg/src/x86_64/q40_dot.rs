//! Q4_0 weights by activations in 8 bits, with VPDPBUSD.

use crate::block_quant::q4_0_dot::{
    F16, F32, activation_block_bytes, run, weight_block_bytes, with_packings,
};
use crate::mmm::FusedKerSpec;
use std::arch::x86_64::*;

/// The codes of 16 rows by 4 values of `k`, in the order of the rows.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub(super) unsafe fn codes(pa: *const u8) -> __m512i {
    unsafe {
        let bytes = _mm256_loadu_si256(pa as *const __m256i);
        let both =
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(bytes), _mm256_srli_epi16::<4>(bytes));
        _mm512_and_si512(both, _mm512_set1_epi8(0xf))
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn add_blocks_16x1(
    mut pa: *const u8,
    mut pb: *const u8,
    blocks: usize,
    ab: &mut [[f32; 1]; 16],
) {
    unsafe {
        let ab = ab.as_mut_ptr() as *mut f32;
        let mut acc = _mm512_loadu_ps(ab);
        for _ in 0..blocks {
            // Four sums of each row, for them not to wait for each other.
            let mut sums = [_mm512_setzero_si512(); 4];
            for g in 0..8 {
                let group = _mm512_set1_epi32(*(pb.add(8 + g * 4) as *const i32));
                sums[g % 4] = _mm512_dpbusd_epi32(sums[g % 4], codes(pa.add(32 + g * 32)), group);
            }
            let sum = _mm512_add_epi32(
                _mm512_add_epi32(sums[0], sums[1]),
                _mm512_add_epi32(sums[2], sums[3]),
            );
            let sum = _mm512_sub_epi32(sum, _mm512_set1_epi32(*(pb as *const i32).add(1)));
            let scale = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(pa as *const __m256i)),
                _mm512_set1_ps(*(pb as *const f32)),
            );
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), scale, acc);
            // The stream of weights is far larger than the caches: ask for it before the
            // hardware, which stops at each page, does.
            _mm_prefetch::<_MM_HINT_T0>(pa.wrapping_add(1024) as *const i8);
            pa = pa.add(weight_block_bytes(16));
            pb = pb.add(activation_block_bytes(1));
        }
        _mm512_storeu_ps(ab, acc);
    }
}

/// The first `N` of 8 columns. A few cost little more than one: the weights are read once, and
/// reading them takes longer than the products.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn add_blocks_16x8<const N: usize>(
    mut pa: *const u8,
    mut pb: *const u8,
    blocks: usize,
    ab: &mut [[f32; 8]; 16],
) {
    unsafe {
        let mut acc = [_mm512_setzero_ps(); N];
        for _ in 0..blocks {
            // Two sums of each, for them not to wait for each other.
            let mut sums = [[_mm512_setzero_si512(); N]; 2];
            for g in 0..8 {
                let codes = codes(pa.add(32 + g * 32));
                let groups = pb.add(64 + g * 32) as *const i32;
                for (col, sum) in sums[g % 2].iter_mut().enumerate() {
                    *sum = _mm512_dpbusd_epi32(*sum, codes, _mm512_set1_epi32(*groups.add(col)));
                }
            }
            let scales = _mm512_cvtph_ps(_mm256_loadu_si256(pa as *const __m256i));
            for col in 0..N {
                let sum = _mm512_add_epi32(sums[0][col], sums[1][col]);
                let zero = _mm512_set1_epi32(*(pb as *const i32).add(8 + col));
                let scale = _mm512_mul_ps(scales, _mm512_set1_ps(*(pb as *const f32).add(col)));
                let sum = _mm512_cvtepi32_ps(_mm512_sub_epi32(sum, zero));
                acc[col] = _mm512_fmadd_ps(sum, scale, acc[col]);
            }
            _mm_prefetch::<_MM_HINT_T0>(pa.wrapping_add(1024) as *const i8);
            pa = pa.add(weight_block_bytes(16));
            pb = pb.add(activation_block_bytes(8));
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
    unsafe { run::<16, 1>(op, |pa, pb, blocks, _, ab| add_blocks_16x1(pa, pb, blocks, ab)) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn kernel_16x8(op: *const FusedKerSpec<f32>) -> isize {
    unsafe {
        run::<16, 8>(op, |pa, pb, blocks, live, ab| match live {
            1 => add_blocks_16x8::<1>(pa, pb, blocks, ab),
            2 => add_blocks_16x8::<2>(pa, pb, blocks, ab),
            3 => add_blocks_16x8::<3>(pa, pb, blocks, ab),
            4 => add_blocks_16x8::<4>(pa, pb, blocks, ab),
            5 => add_blocks_16x8::<5>(pa, pb, blocks, ab),
            6 => add_blocks_16x8::<6>(pa, pb, blocks, ab),
            7 => add_blocks_16x8::<7>(pa, pb, blocks, ab),
            _ => add_blocks_16x8::<8>(pa, pb, blocks, ab),
        })
    }
}

// Above every kernel that reads these weights as floats, whatever its instruction set.
MMMRustKernel!(x86_64; kernel_16x1 => avx512vnni_mmm_q40_16x1<f32>(16, 1) isa(X86_64Avx512Vnni)
    packing[1] = q40f32 => |k| with_packings(k, f32::datum_type());
    packing[2] = q40f16 => |k| with_packings(k, f16::datum_type());
    boost(|| 1000)
    store(f16)
);

MMMRustKernel!(x86_64; kernel_16x8 => avx512vnni_mmm_q40_16x8<f32>(16, 8) isa(X86_64Avx512Vnni)
    packing[1] = q40f32 => |k| with_packings(k, f32::datum_type());
    packing[2] = q40f16 => |k| with_packings(k, f16::datum_type());
    boost(|| 1000)
    store(f16)
    live_cols(true)
);

const _: () = assert!(F32 == 1 && F16 == 2);
