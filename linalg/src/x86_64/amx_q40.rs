//! Q4_0 weights by activations in 8 bits, with the tiles of AMX.
//!
//! A group of four `k` of the weights, over 16 rows, is a row of a tile once its codes are bytes:
//! a block of 32 `k` is a tile of 8 rows, and one product makes 16 rows by 16 columns out of it.
//! Each block has scales of its own, so that the sums leave the tile after each of them.

use super::amx_int8_wide::Aligned;
use super::q40_dot::codes;
use crate::block_quant::q4_0_dot::{
    BLOCK, F16, F32, GROUP, activation_block_bytes, run, weight_block_bytes, with_column_packings,
};
use crate::mmm::FusedKerSpec;
use std::arch::asm;
use std::arch::x86_64::*;

/// Groups of four `k` in a block.
const GROUPS: usize = BLOCK / GROUP;

/// Tile 0 and 1 for the sums, 16 rows of 16 i32; 2 and 3 for the weights, 8 rows of 64 bytes; 4
/// and 5 for the activations, 16 rows of 32 bytes.
static CONFIG: Aligned<[u8; 64]> = {
    let mut config = [0u8; 64];
    config[0] = 1;
    let tiles = [(16, 64), (16, 64), (GROUPS, 64), (GROUPS, 64), (16, BLOCK), (16, BLOCK)];
    let mut tile = 0;
    while tile < tiles.len() {
        config[16 + 2 * tile] = tiles[tile].1 as u8;
        config[48 + tile] = tiles[tile].0 as u8;
        tile += 1;
    }
    Aligned(config)
};

/// Sums of a block: 16 columns of 16 rows.
type Sums = Aligned<[[i32; 16]; 16]>;

/// The codes of a block, brought between -8 and 7.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn widen(pa: *const u8, to: &mut Aligned<[[u8; 64]; GROUPS]>) {
    unsafe {
        for (g, to) in to.0.iter_mut().enumerate() {
            let codes = codes(pa.add(32 + g * 32));
            _mm512_store_si512(
                to.as_mut_ptr() as *mut __m512i,
                _mm512_sub_epi8(codes, _mm512_set1_epi8(8)),
            );
        }
    }
}

/// Adds the sums of a block, times the scales of its rows and of its columns.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn scale_in(acc: &mut [__m512; 16], sums: &Sums, pa: *const u8, pb: *const u8) {
    unsafe {
        let rows = _mm512_cvtph_ps(_mm256_loadu_si256(pa as *const __m256i));
        for (col, (acc, sums)) in acc.iter_mut().zip(&sums.0).enumerate() {
            let sums = _mm512_cvtepi32_ps(_mm512_load_si512(sums.as_ptr() as *const __m512i));
            let scale = _mm512_mul_ps(rows, _mm512_set1_ps(*(pb as *const f32).add(col)));
            *acc = _mm512_fmadd_ps(sums, scale, *acc);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn add_blocks_16x16(pa: *const u8, pb: *const u8, blocks: usize, ab: &mut [[f32; 16]; 16]) {
    unsafe {
        let mut acc = [_mm512_setzero_ps(); 16];
        let mut weights = [const { Aligned([[0u8; 64]; GROUPS]) }; 2];
        let mut sums = [const { Aligned([[0i32; 16]; 16]) }; 2];
        let a = |block: usize| pa.wrapping_add(block * weight_block_bytes(16));
        let b = |block: usize| pb.wrapping_add(block * activation_block_bytes(16));
        asm!("ldtilecfg [{}]", in(reg) &CONFIG, options(nostack, preserves_flags));
        // Two blocks at a time, for the tiles of one to be loaded while the other multiplies.
        for block in (0..blocks).step_by(2) {
            let two = block + 1 < blocks;
            widen(a(block), &mut weights[0]);
            asm!(
                "tilezero tmm0",
                "tileloadd tmm2, [{a} + {a_stride}]",
                "tileloadd tmm4, [{b} + {b_stride}]",
                "tdpbssd tmm0, tmm4, tmm2",
                a = in(reg) &weights[0], a_stride = in(reg) 64usize,
                b = in(reg) b(block).add(16 * 8), b_stride = in(reg) BLOCK,
                options(nostack, preserves_flags)
            );
            if two {
                widen(a(block + 1), &mut weights[1]);
                asm!(
                    "tilezero tmm1",
                    "tileloadd tmm3, [{a} + {a_stride}]",
                    "tileloadd tmm5, [{b} + {b_stride}]",
                    "tdpbssd tmm1, tmm5, tmm3",
                    a = in(reg) &weights[1], a_stride = in(reg) 64usize,
                    b = in(reg) b(block + 1).add(16 * 8), b_stride = in(reg) BLOCK,
                    options(nostack, preserves_flags)
                );
            }
            asm!(
                "tilestored [{sums} + {stride}], tmm0",
                sums = in(reg) &mut sums[0], stride = in(reg) 64usize,
                options(nostack, preserves_flags)
            );
            scale_in(&mut acc, &sums[0], a(block), b(block));
            if two {
                asm!(
                    "tilestored [{sums} + {stride}], tmm1",
                    sums = in(reg) &mut sums[1], stride = in(reg) 64usize,
                    options(nostack, preserves_flags)
                );
                scale_in(&mut acc, &sums[1], a(block + 1), b(block + 1));
            }
        }
        asm!("tilerelease", options(nostack, nomem, preserves_flags));
        let mut by_col = [[0f32; 16]; 16];
        for (col, acc) in by_col.iter_mut().zip(acc) {
            _mm512_storeu_ps(col.as_mut_ptr(), acc);
        }
        for (row, ab) in ab.iter_mut().enumerate() {
            for (col, ab) in ab.iter_mut().enumerate() {
                *ab += by_col[col][row];
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn kernel_16x16(op: *const FusedKerSpec<f32>) -> isize {
    unsafe { run::<16, 16>(op, |pa, pb, blocks, ab| add_blocks_16x16(pa, pb, blocks, ab)) }
}

// Above its VNNI counterparts.
MMMRustKernel!(x86_64; kernel_16x16 => avx512amx_mmm_q40_16x16<f32>(16, 16) isa(X86_64Avx512f, X86_64AmxInt8)
    packing[1] = q40f32 => |k| with_column_packings(k, f32::datum_type());
    packing[2] = q40f16 => |k| with_column_packings(k, f16::datum_type());
    boost(|| 2000)
    store(f16)
);

const _: () = assert!(F32 == 1 && F16 == 2);
