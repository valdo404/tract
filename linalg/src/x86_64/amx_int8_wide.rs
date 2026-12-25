//! 32x32 AMX int8 kernel: four accumulator tiles, fed by two tiles of A and two of B.
//!
//! Each tile loaded serves two products instead of one, and the fixed cost of a call, mostly the
//! set-up of the tiles, is spread over four times the products of the 16x16 kernel.

use std::arch::asm;
use std::arch::x86_64::*;

use super::amx::PackedAmxA;
use crate::frame::mmm::*;
use crate::generic::mmm::apply;
use crate::pack::PackedI8K4;

/// Bytes of k that a tile row holds.
const K_TILE: usize = 64;
/// Bytes of a panel of B for `K_TILE` values of k.
const B_BLOCK: usize = 32 * K_TILE;

#[repr(C, align(64))]
struct Aligned<T>(T);

type Tile = [[i32; 32]; 32];

/// Palette 1, eight tiles of 16 rows of 64 bytes.
static CONFIG: Aligned<[u8; 64]> = {
    let mut config = [0u8; 64];
    config[0] = 1;
    let mut tile = 0;
    while tile < 8 {
        config[16 + 2 * tile] = 64;
        config[48 + tile] = 16;
        tile += 1;
    }
    Aligned(config)
};

/// Accumulates the product of a panel of A and one of B to `ab`, whose items are all zero if `is_zero`.
#[inline(always)]
unsafe fn add_mat_mul(ab: &mut Tile, is_zero: bool, k: usize, pa: *const u8, pb: *const u8) {
    unsafe {
        let ab = ab.as_mut_ptr() as *mut i32;
        let a_stride = k.next_multiple_of(K_TILE);
        asm!("ldtilecfg [{}]", in(reg) &CONFIG, options(nostack, preserves_flags));
        if is_zero {
            asm!(
                "tilezero tmm0",
                "tilezero tmm1",
                "tilezero tmm2",
                "tilezero tmm3",
                options(nostack, nomem, preserves_flags)
            );
        } else {
            asm!(
                "tileloadd tmm0, [{ab} + {stride}]",
                "tileloadd tmm1, [{ab} + {stride} + 64]",
                "tileloadd tmm2, [{low} + {stride}]",
                "tileloadd tmm3, [{low} + {stride} + 64]",
                ab = in(reg) ab, low = in(reg) ab.add(16 * 32), stride = in(reg) 128usize,
                options(nostack, preserves_flags)
            );
        }
        let mut tail;
        for block in 0..k.div_ceil(K_TILE) {
            let a = pa.add(block * K_TILE);
            let mut b = pb.add(block * B_BLOCK);
            let left = k - block * K_TILE;
            if left < K_TILE {
                // The panel of B ends before the tile does.
                tail = Aligned([0u8; B_BLOCK]);
                tail.0.as_mut_ptr().copy_from_nonoverlapping(b, left.next_multiple_of(4) * 32);
                b = tail.0.as_ptr();
            }
            asm!(
                "tileloadd tmm6, [{b} + {b_stride}]",
                "tileloadd tmm4, [{a} + {a_stride}]",
                "tdpbssd tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{b} + {b_stride} + 64]",
                "tdpbssd tmm1, tmm4, tmm7",
                "tileloadd tmm5, [{a_low} + {a_stride}]",
                "tdpbssd tmm2, tmm5, tmm6",
                "tdpbssd tmm3, tmm5, tmm7",
                a = in(reg) a, a_low = in(reg) a.add(16 * a_stride), a_stride = in(reg) a_stride,
                b = in(reg) b, b_stride = in(reg) 128usize,
                options(nostack, preserves_flags)
            );
        }
        asm!(
            "tilestored [{ab} + {stride}], tmm0",
            "tilestored [{ab} + {stride} + 64], tmm1",
            "tilestored [{low} + {stride}], tmm2",
            "tilestored [{low} + {stride} + 64], tmm3",
            "tilerelease",
            ab = in(reg) ab, low = in(reg) ab.add(16 * 32), stride = in(reg) 128usize,
            options(nostack, preserves_flags)
        );
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_cols(cols: *const i32) -> [__m512i; 2] {
    unsafe { [_mm512_loadu_epi32(cols), _mm512_loadu_epi32(cols.add(16))] }
}

/// Replaces each vector of the tile by `f(vector, row, half of the row)`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn each_vector(ab: &mut Tile, f: impl Fn(__m512i, usize, usize) -> __m512i) {
    for (ix, row) in ab.iter_mut().enumerate() {
        for half in 0..2 {
            unsafe {
                let at = row.as_mut_ptr().add(16 * half);
                _mm512_store_epi32(at, f(_mm512_load_epi32(at), ix, half));
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn kernel_avx512(mut op: *const FusedKerSpec<i32>) -> isize {
    unsafe {
        let mut ab: Aligned<Tile> = Aligned([[0; 32]; 32]);
        let mut is_zero = true;
        loop {
            match &*op {
                FusedKerSpec::Done => return 0,
                FusedKerSpec::Clear if is_zero => {}
                FusedKerSpec::Clear => {
                    ab.0 = [[0; 32]; 32];
                    is_zero = true;
                }
                FusedKerSpec::AddMatMul { k, pa, pb, packing: 1 } => {
                    add_mat_mul(&mut ab.0, is_zero, *k, *pa, *pb);
                    is_zero = false;
                }
                FusedKerSpec::Store(c) if c.item_size == 4 && c.col_byte_stride == 4 => {
                    for (ix, row) in ab.0.iter().enumerate() {
                        let to = c.ptr.offset(ix as isize * c.row_byte_stride) as *mut i32;
                        _mm512_storeu_epi32(to, _mm512_load_epi32(row.as_ptr()));
                        _mm512_storeu_epi32(to.add(16), _mm512_load_epi32(row.as_ptr().add(16)));
                    }
                }
                FusedKerSpec::AddRowColProducts(rows, cols) => {
                    let cols = load_cols(*cols);
                    each_vector(&mut ab.0, |x, row, half| {
                        let row = _mm512_set1_epi32(*rows.add(row));
                        _mm512_add_epi32(x, _mm512_mullo_epi32(row, cols[half]))
                    });
                    is_zero = false;
                }
                FusedKerSpec::PerColAdd(cols) => {
                    let cols = load_cols(*cols);
                    each_vector(&mut ab.0, |x, _, half| _mm512_add_epi32(x, cols[half]));
                    is_zero = false;
                }
                FusedKerSpec::PerColSubF(cols) => {
                    let cols = load_cols(*cols);
                    each_vector(&mut ab.0, |x, _, half| _mm512_sub_epi32(x, cols[half]));
                    is_zero = false;
                }
                FusedKerSpec::PerRowAdd(rows) => {
                    each_vector(&mut ab.0, |x, row, _| {
                        _mm512_add_epi32(x, _mm512_set1_epi32(*rows.add(row)))
                    });
                    is_zero = false;
                }
                FusedKerSpec::PerRowSubF(rows) => {
                    each_vector(&mut ab.0, |x, row, _| {
                        _mm512_sub_epi32(x, _mm512_set1_epi32(*rows.add(row)))
                    });
                    is_zero = false;
                }
                FusedKerSpec::Dequantize { scale, floor, offset } => {
                    let scale = _mm512_set1_ps(*scale);
                    let offsets = (!offset.is_null()).then(|| load_cols(*offset as *const i32));
                    let floor = (*floor > f32::NEG_INFINITY).then(|| _mm512_set1_ps(*floor));
                    each_vector(&mut ab.0, |x, _, half| {
                        let mut x = _mm512_mul_ps(_mm512_cvtepi32_ps(x), scale);
                        if let Some(offsets) = offsets {
                            x = _mm512_add_ps(x, _mm512_castsi512_ps(offsets[half]));
                        }
                        if let Some(floor) = floor {
                            x = _mm512_max_ps(x, floor);
                        }
                        _mm512_castps_si512(x)
                    });
                    is_zero = false;
                }
                op => {
                    is_zero = false;
                    if apply(&mut ab.0, op) != 0 {
                        return 1;
                    }
                }
            }
            op = op.add(1);
        }
    }
}

unsafe fn kernel(op: *const FusedKerSpec<i32>) -> isize {
    unsafe { kernel_avx512(op) }
}

MMMRustKernel! { x86_64; kernel => avx512amx_mmm_i32_32x32<i32>(32, 32)@(64, 64)
    isa(X86_64Avx512f, X86_64AmxInt8)
    dequantizes(true)
    packing[1] = i8i8 => |k| k.with_packing(PackedAmxA::new(32), PackedI8K4::new(32));
    boost(|| 90)
    store(i8)
}
