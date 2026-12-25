//! 32x32 AMX kernel for f32 matmuls, as precise as the AVX-512 ones.
//!
//! AMX multiplies bf16, of 8 significant bits. An f32, of 24, is the exact sum of three of them,
//! each the rounding of what the ones before leave. Of the nine products of two such sums, the
//! six largest are computed: the others weigh less than one unit in the last place of the exact
//! product, and the tiles accumulate in f32. See Henry, Tang and Heinecke, "Leveraging the bfloat16
//! Artificial Intelligence Datatype For Higher-Precision Computations", 2019.
//!
//! Where the caller settles for less, two pieces of 16 bits together and three products do, which
//! leaves a relative error of 2^-16 or so on each product.
//!
//! Tiles take subnormals for zeros, and an infinite item makes NaN where f32 kernels may leave an
//! infinity, as it is multiplied by the null pieces of the other operand.

use std::arch::asm;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use tract_data::internal::*;

use super::amx_int8_wide::{Aligned, CONFIG};
use crate::WeightType;
use crate::frame::mmm::*;
use crate::generic::mmm::apply;
use crate::pack::{PackedFormat, pack_by_panel};

const R: usize = 32;
/// Values of k in a tile.
const K_TILE: usize = 32;
/// Bytes of one of the pieces of `R` x `K_TILE` items.
const PIECE: usize = 2 * R * K_TILE;

/// Panels of 32, each cut along k in blocks of 32 which hold the pieces, three or the first two,
/// one after the other. In each, items are contiguous along k, or along mn and by pairs of k if
/// `pairs`.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct PackedBf16Pieces {
    pub pairs: bool,
    pub pieces: usize,
}

/// `x` as a sum of three bf16, each in the upper half of 32 bits.
#[inline]
#[target_feature(enable = "avx512f")]
fn pieces(x: __m512) -> [__m512i; 3] {
    // To the nearest: ties go away from zero, and what is left is exact either way.
    let round = |x: __m512| {
        let up = _mm512_add_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(0x8000));
        _mm512_and_si512(up, _mm512_set1_epi32(0xffff0000u32 as i32))
    };
    let first = round(x);
    let left = _mm512_sub_ps(x, _mm512_castsi512_ps(first));
    let second = round(left);
    // Of 24 bits, the first piece leaves 15, and the second 7.
    let third = _mm512_sub_ps(left, _mm512_castsi512_ps(second));
    [first, second, _mm512_castps_si512(third)]
}

impl PackedBf16Pieces {
    fn block_bytes(&self) -> usize {
        self.pieces * PIECE
    }

    fn panel_bytes(&self, k: usize) -> usize {
        k.div_ceil(K_TILE) * self.block_bytes()
    }

    /// Packs a block of `R` x `K_TILE` items, contiguous along k if not `pairs`, else along mn,
    /// and `stride` items apart along the other axis.
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn pack_block(&self, from: *const f32, stride: isize, to: *mut u8) {
        // From the upper halves of two vectors of 32 bits.
        let contiguous = _mm512_set_epi16(
            63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33, 31, 29, 27, 25, 23, 21,
            19, 17, 15, 13, 11, 9, 7, 5, 3, 1,
        );
        unsafe {
            if self.pairs {
                for pair in 0..K_TILE / 2 {
                    for half in 0..2 {
                        let at = from.offset(2 * pair as isize * stride).add(16 * half);
                        let even = pieces(_mm512_loadu_ps(at));
                        let odd = pieces(_mm512_loadu_ps(at.offset(stride)));
                        for piece in 0..self.pieces {
                            let both =
                                _mm512_or_si512(_mm512_srli_epi32::<16>(even[piece]), odd[piece]);
                            let to = to.add(piece * PIECE + 128 * pair + 64 * half);
                            _mm512_storeu_si512(to as _, both);
                        }
                    }
                }
            } else {
                for row in 0..R {
                    let at = from.offset(row as isize * stride);
                    let low = pieces(_mm512_loadu_ps(at));
                    let high = pieces(_mm512_loadu_ps(at.add(16)));
                    for piece in 0..self.pieces {
                        let both = _mm512_permutex2var_epi16(low[piece], contiguous, high[piece]);
                        _mm512_storeu_si512(to.add(piece * PIECE + 64 * row) as _, both);
                    }
                }
            }
        }
    }

    fn pack_all(
        &self,
        packed: &mut [u8],
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<()> {
        let (k, mn) = (t.shape()[k_axis], t.shape()[mn_axis]);
        let (k_stride, mn_stride) = (t.strides()[k_axis], t.strides()[mn_axis]);
        let (inner, outer) = if self.pairs { (mn_stride, k_stride) } else { (k_stride, mn_stride) };
        let source = unsafe { t.as_ptr_unchecked::<f32>() } as usize;
        pack_by_panel(packed, self.panel_bytes(k), k * mn * size_of::<f32>(), |panel, to| {
            let mut buffer = Aligned([[0f32; 32]; 32]);
            let width = R.min(mn - panel * R);
            for (block, to) in to.chunks_exact_mut(self.block_bytes()).enumerate() {
                let depth = K_TILE.min(k - block * K_TILE);
                let at = (panel * R) as isize * mn_stride + (block * K_TILE) as isize * k_stride;
                let from = (source as *const f32).wrapping_offset(at);
                unsafe {
                    if inner == 1 && width == R && depth == K_TILE {
                        self.pack_block(from, outer, to.as_mut_ptr());
                        continue;
                    }
                    let (inners, outers) = if self.pairs { (width, depth) } else { (depth, width) };
                    if (inners, outers) != (32, 32) {
                        buffer.0 = [[0f32; 32]; 32];
                    }
                    for (ix, row) in buffer.0.iter_mut().enumerate().take(outers) {
                        let from = from.offset(ix as isize * outer);
                        for (ix, item) in row.iter_mut().enumerate().take(inners) {
                            *item = *from.offset(ix as isize * inner);
                        }
                    }
                    self.pack_block(buffer.0.as_ptr() as *const f32, 32, to.as_mut_ptr());
                }
            }
        })
    }

    fn pack_view(
        &self,
        t: &TensorView,
        k_axis: usize,
        mn_axis: usize,
    ) -> TractResult<EagerPackedInput> {
        ensure!(t.datum_type() == f32::datum_type());
        let (k, mn) = (t.shape()[k_axis], t.shape()[mn_axis]);
        let panel_bytes = self.panel_bytes(k);
        let bytes = mn.div_ceil(R) * panel_bytes;
        let mut packed = unsafe { Blob::new_for_size_and_align(bytes, 64) };
        self.pack_all(packed.as_bytes_mut(), t, k_axis, mn_axis)?;
        Ok(EagerPackedInput {
            fact: PackedExoticFact { format: Box::new(self.clone()), mn: mn.to_dim(), k },
            packed: packed.into(),
            panel_bytes,
            mn,
        })
    }
}

unsafe fn convert_pairs<const PIECES: usize>(plain: *const u8, to: *mut u8) {
    unsafe {
        PackedBf16Pieces { pairs: true, pieces: PIECES }.pack_block(plain as _, R as isize, to)
    }
}

unsafe fn convert_runs<const PIECES: usize>(plain: *const u8, to: *mut u8) {
    let mut block = Aligned([[0f32; K_TILE]; R]);
    unsafe {
        let plain = &*(plain as *const [[f32; R]; K_TILE]);
        for (k, items) in plain.iter().enumerate() {
            for (row, item) in block.0.iter_mut().zip(items) {
                row[k] = *item;
            }
        }
        let from = block.0.as_ptr() as *const f32;
        PackedBf16Pieces { pairs: false, pieces: PIECES }.pack_block(from, K_TILE as isize, to)
    }
}

impl std::fmt::Display for PackedBf16Pieces {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Bf16Pieces[{R}]{}", if self.pairs { "@pairs" } else { "" })
    }
}

impl MMMInputFormat for PackedBf16Pieces {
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
        Ok(Box::new(self.pack_view(t, k_axis, mn_axis)?))
    }
    fn k_alignment(&self) -> usize {
        K_TILE
    }
    fn r(&self) -> usize {
        R
    }
    fn precursor(&self) -> WeightType {
        WeightType::Plain(f32::datum_type())
    }
    fn merge_with<'o, 'a: 'o, 'b: 'o>(
        &'a self,
        o: &'b dyn MMMInputFormat,
    ) -> Option<&'o dyn MMMInputFormat> {
        o.downcast_ref::<PackedBf16Pieces>().filter(|x| *x == self).map(|_| self as _)
    }
    fn mem_size(&self, k: TDim, mn: TDim) -> TDim {
        mn.divceil(R) * k.divceil(K_TILE) * self.block_bytes()
    }
    fn k_stride_bytes(&self) -> Option<usize> {
        Some(self.block_bytes())
    }
    fn from_plain(&self) -> Option<FromPlain> {
        Some(FromPlain {
            plain: PackedFormat::new(f32::datum_type(), R, 64),
            convert: match (self.pairs, self.pieces) {
                (true, 3) => convert_pairs::<3>,
                (false, 3) => convert_runs::<3>,
                (true, _) => convert_pairs::<2>,
                (false, _) => convert_runs::<2>,
            },
        })
    }
    fn extract_at_mn_f16(&self, _: &EagerPackedInput, _: usize, _: &mut [f16]) -> TractResult<()> {
        bail!("no f16 extract")
    }
    fn extract_at_mn_f32(
        &self,
        data: &EagerPackedInput,
        mn: usize,
        slice: &mut [f32],
    ) -> TractResult<()> {
        ensure!(mn < data.mn && slice.len() == data.fact.k);
        let (panel, lane) = (mn / R, mn % R);
        for (k, item) in slice.iter_mut().enumerate() {
            let (block, k) = (k / K_TILE, k % K_TILE);
            let at = if self.pairs { k / 2 * 2 * R + 2 * lane + k % 2 } else { lane * K_TILE + k };
            let at = panel * data.panel_bytes + block * self.block_bytes() + 2 * at;
            *item = (0..self.pieces)
                .rev()
                .map(|piece| {
                    let bytes = &data.packed[at + piece * PIECE..][..2];
                    f32::from_bits((u16::from_ne_bytes([bytes[0], bytes[1]]) as u32) << 16)
                })
                .sum();
        }
        Ok(())
    }
}

/// Accumulates the product of a panel of A and one of B to the 32x32 items at `ab`, contiguous
/// along m, which are taken for zeros and may be uninitialized if `is_zero`. Only the first 16
/// columns are computed if `half`, and the others zeroed.
unsafe fn add_mat_mul<const PIECES: usize>(
    ab: *mut f32,
    is_zero: bool,
    half: bool,
    k: usize,
    pa: *const u8,
    pb: *const u8,
) {
    unsafe {
        let low = ab.add(16 * R);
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
                ab = in(reg) ab, low = in(reg) low, stride = in(reg) 128usize,
                options(nostack, preserves_flags)
            );
        }
        for block in 0..k.div_ceil(K_TILE) {
            let (a, b) = (pa.add(block * PIECES * PIECE), pb.add(block * PIECES * PIECE));
            // Of two pieces each: 1 of A and 0 of B, 0 and 0, 0 and 1.
            if PIECES == 2 && half {
                asm!(
                    "tileloadd tmm6, [{a} + {a_stride} + 2048]",
                    "tileloadd tmm4, [{b} + {b_stride}]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{a} + {a_stride} + 2112]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm6, [{a} + {a_stride}]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{a} + {a_stride} + 64]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm4, [{b} + {b_stride} + 2048]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    a = in(reg) a, a_stride = in(reg) 128usize,
                    b = in(reg) b, b_stride = in(reg) 64usize,
                    options(nostack, preserves_flags)
                );
                continue;
            }
            if PIECES == 2 {
                asm!(
                    "tileloadd tmm6, [{a} + {a_stride} + 2048]",
                    "tileloadd tmm4, [{b} + {b_stride}]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{a} + {a_stride} + 2112]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm5, [{b} + {b_stride} + 1024]",
                    "tdpbf16ps tmm2, tmm5, tmm6",
                    "tdpbf16ps tmm3, tmm5, tmm7",
                    "tileloadd tmm6, [{a} + {a_stride}]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{a} + {a_stride} + 64]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tdpbf16ps tmm2, tmm5, tmm6",
                    "tdpbf16ps tmm3, tmm5, tmm7",
                    "tileloadd tmm4, [{b} + {b_stride} + 2048]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm5, [{b} + {b_stride} + 3072]",
                    "tdpbf16ps tmm2, tmm5, tmm6",
                    "tdpbf16ps tmm3, tmm5, tmm7",
                    a = in(reg) a, a_stride = in(reg) 128usize,
                    b = in(reg) b, b_stride = in(reg) 64usize,
                    options(nostack, preserves_flags)
                );
                continue;
            }
            if half {
                asm!(
                    "tileloadd tmm6, [{a} + {a_stride}]",
                    "tileloadd tmm7, [{a} + {a_stride} + 64]",
                    "tileloadd tmm4, [{b} + {b_stride} + 4096]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm4, [{b} + {b_stride} + 2048]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm6, [{a} + {a_stride} + 2048]",
                    "tileloadd tmm7, [{a} + {a_stride} + 2112]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm4, [{b} + {b_stride}]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm6, [{a} + {a_stride} + 4096]",
                    "tileloadd tmm7, [{a} + {a_stride} + 4160]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm6, [{a} + {a_stride}]",
                    "tileloadd tmm7, [{a} + {a_stride} + 64]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    a = in(reg) a, a_stride = in(reg) 128usize,
                    b = in(reg) b, b_stride = in(reg) 64usize,
                    options(nostack, preserves_flags)
                );
                continue;
            }
            asm!(
                // Pieces 0 of A and 2 of B.
                "tileloadd tmm6, [{a} + {a_stride}]",
                "tileloadd tmm4, [{b} + {b_stride} + 4096]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{a} + {a_stride} + 64]",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tileloadd tmm5, [{b} + {b_stride} + 5120]",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                // 0 and 1.
                "tileloadd tmm4, [{b} + {b_stride} + 2048]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tileloadd tmm5, [{b} + {b_stride} + 3072]",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                // 1 and 1.
                "tileloadd tmm6, [{a} + {a_stride} + 2048]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{a} + {a_stride} + 2112]",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                // 1 and 0.
                "tileloadd tmm4, [{b} + {b_stride}]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tileloadd tmm5, [{b} + {b_stride} + 1024]",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                // 2 and 0.
                "tileloadd tmm6, [{a} + {a_stride} + 4096]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{a} + {a_stride} + 4160]",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                // 0 and 0.
                "tileloadd tmm6, [{a} + {a_stride}]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{a} + {a_stride} + 64]",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                a = in(reg) a, a_stride = in(reg) 128usize,
                b = in(reg) b, b_stride = in(reg) 64usize,
                options(nostack, preserves_flags)
            );
        }
        asm!(
            "tilestored [{ab} + {stride}], tmm0",
            "tilestored [{ab} + {stride} + 64], tmm1",
            "tilestored [{low} + {stride}], tmm2",
            "tilestored [{low} + {stride} + 64], tmm3",
            "tilerelease",
            ab = in(reg) ab, low = in(reg) low, stride = in(reg) 128usize,
            options(nostack, preserves_flags)
        );
    }
}

type Tile = [[f32; R]; R];

/// Applies the operators at `op` that work item by item, up to the first that does not or to a
/// store along m, and returns the one after. Items stay in registers from the first to the last:
/// writing the accumulators back slows the next tiles down.
#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn apply_by_item(ab: &mut Tile, op: *const FusedKerSpec<f32>) -> *const FusedKerSpec<f32> {
    use FusedKerSpec::*;
    unsafe {
        let mut next = op;
        for (ix, col) in ab.iter_mut().enumerate() {
            let col = col.as_mut_ptr();
            let mut x = [_mm512_load_ps(col), _mm512_load_ps(col.add(16))];
            next = op;
            macro_rules! by_item {
                ($with:expr, $f:expr) => {{
                    let with: [__m512; 2] = $with;
                    x = [$f(with[0], x[0]), $f(with[1], x[1])];
                }};
            }
            let scalar = |v: f32| [_mm512_set1_ps(v); 2];
            let rows = |v: *const f32| [_mm512_loadu_ps(v), _mm512_loadu_ps(v.add(16))];
            loop {
                match *next {
                    ScalarMin(v) => by_item!(scalar(v), |v, x| _mm512_min_ps(v, x)),
                    ScalarMax(v) => by_item!(scalar(v), |v, x| _mm512_max_ps(v, x)),
                    ScalarAdd(v) => by_item!(scalar(v), |v, x| _mm512_add_ps(v, x)),
                    ScalarMul(v) => by_item!(scalar(v), |v, x| _mm512_mul_ps(v, x)),
                    ScalarSub(v) => by_item!(scalar(v), |v, x| _mm512_sub_ps(v, x)),
                    ScalarSubF(v) => by_item!(scalar(v), |v, x| _mm512_sub_ps(x, v)),
                    LeakyRelu(v) => by_item!(scalar(v), |v, x| {
                        let positive = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, _mm512_setzero_ps());
                        _mm512_mask_mov_ps(_mm512_mul_ps(v, x), positive, x)
                    }),
                    PerRowMin(v) => by_item!(rows(v), |v, x| _mm512_min_ps(v, x)),
                    PerRowMax(v) => by_item!(rows(v), |v, x| _mm512_max_ps(v, x)),
                    PerRowAdd(v) => by_item!(rows(v), |v, x| _mm512_add_ps(v, x)),
                    PerRowMul(v) => by_item!(rows(v), |v, x| _mm512_mul_ps(v, x)),
                    PerRowSub(v) => by_item!(rows(v), |v, x| _mm512_sub_ps(v, x)),
                    PerRowSubF(v) => by_item!(rows(v), |v, x| _mm512_sub_ps(x, v)),
                    PerColMin(v) => by_item!(scalar(*v.add(ix)), |v, x| _mm512_min_ps(v, x)),
                    PerColMax(v) => by_item!(scalar(*v.add(ix)), |v, x| _mm512_max_ps(v, x)),
                    PerColAdd(v) => by_item!(scalar(*v.add(ix)), |v, x| _mm512_add_ps(v, x)),
                    PerColMul(v) => by_item!(scalar(*v.add(ix)), |v, x| _mm512_mul_ps(v, x)),
                    PerColSub(v) => by_item!(scalar(*v.add(ix)), |v, x| _mm512_sub_ps(v, x)),
                    PerColSubF(v) => by_item!(scalar(*v.add(ix)), |v, x| _mm512_sub_ps(x, v)),
                    AddUnicast(c) if c.item_size == 4 && c.row_byte_stride == 4 => {
                        let c = c.ptr.offset(ix as isize * c.col_byte_stride) as *const f32;
                        by_item!(rows(c), |v, x| _mm512_add_ps(v, x))
                    }
                    Store(c) if c.item_size == 4 && c.row_byte_stride == 4 => {
                        let c = c.ptr.offset(ix as isize * c.col_byte_stride) as *mut f32;
                        _mm512_storeu_ps(c, x[0]);
                        _mm512_storeu_ps(c.add(16), x[1]);
                        next = next.add(1);
                        // The accumulators matter past a store only if something follows it.
                        if !matches!(*next, Done | Clear) {
                            _mm512_store_ps(col, x[0]);
                            _mm512_store_ps(col.add(16), x[1]);
                        }
                        break;
                    }
                    _ => {
                        if next != op {
                            _mm512_store_ps(col, x[0]);
                            _mm512_store_ps(col.add(16), x[1]);
                        }
                        break;
                    }
                }
                next = next.add(1);
            }
        }
        next
    }
}

/// Applies any other spec but a product of pieces to the accumulators, whose rows are columns
/// of C.
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn apply_avx512(ab: &mut Tile, op: &FusedKerSpec<f32>) -> isize {
    use FusedKerSpec::*;
    let swap = |c: &OutputStoreKer| OutputStoreKer {
        row_byte_stride: c.col_byte_stride,
        col_byte_stride: c.row_byte_stride,
        ..*c
    };
    let transposed = match *op {
        Store(c) => Store(swap(&c)),
        AddUnicast(c) => AddUnicast(swap(&c)),
        LoadTile(col_major, row_major) => LoadTile(row_major, col_major),
        AddRowColProducts(rows, cols) => AddRowColProducts(cols, rows),
        AddMatMul { k, pa, pb, packing } if packing & 0xff == 1 => {
            AddMatMul { k, pa: pb, pb: pa, packing: 0 }
        }
        op => op,
    };
    unsafe { apply(ab, &transposed) }
}

unsafe fn kernel<const PIECES: usize>(mut op: *const FusedKerSpec<f32>) -> isize {
    unsafe {
        let mut ab = MaybeUninit::<Aligned<Tile>>::uninit();
        // As long as this holds, the accumulators have yet to be cleared. See the int8 kernel.
        let mut is_zero = true;
        loop {
            match &*op {
                FusedKerSpec::Done => return 0,
                FusedKerSpec::Clear => is_zero = true,
                FusedKerSpec::AddMatMul { k, pa, pb, packing } if packing & 0xff == 0 => {
                    let half = (1..=16).contains(&(packing >> 16 & 0xff));
                    let ab = ab.as_mut_ptr() as *mut f32;
                    add_mat_mul::<PIECES>(ab, is_zero, half, *k, *pa, *pb);
                    is_zero = false;
                }
                _ => {
                    if is_zero {
                        ab = MaybeUninit::zeroed();
                        is_zero = false;
                    }
                    let ab = &mut ab.assume_init_mut().0;
                    let next = apply_by_item(ab, op);
                    if next != op {
                        op = next;
                        continue;
                    }
                    if apply_avx512(ab, &*op) != 0 {
                        return 1;
                    }
                }
            }
            op = op.add(1);
        }
    }
}

MMMRustKernel! { x86_64; kernel::<3> => avx512amx_mmm_f32_32x32<f32>(32, 32)@(64, 64)
    isa(X86_64Avx512f, X86_64AmxBf16)
    packing[1] = pieces => |k| {
        let mut k =
            k.with_packing(PackedBf16Pieces { pairs: true, pieces: 3 }, PackedBf16Pieces { pairs: false, pieces: 3 });
        // Selection takes the first packing that suits.
        k.packings.swap(0, 1);
        k
    };
    boost(|| crate::isa::NEVER_PREFERRED)
    live_cols(true)
}

MMMRustKernel! { x86_64; kernel::<2> => avx512amx_mmm_f32_32x32_2_pieces<f32>(32, 32)@(64, 64)
    isa(X86_64Avx512f, X86_64AmxBf16)
    packing[1] = pieces => |k| {
        let mut k =
            k.with_packing(PackedBf16Pieces { pairs: true, pieces: 2 }, PackedBf16Pieces { pairs: false, pieces: 2 });
        // Selection takes the first packing that suits.
        k.packings.swap(0, 1);
        k
    };
    boost(|| crate::isa::NEVER_PREFERRED)
    live_cols(true)
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::frame::mmm::input_store::view_check::view_matches_tensor;

    /// Items that take all of the bits of an f32, of magnitudes from 2^-10 to 1.
    fn items(shape: [usize; 2], seed: u32) -> Tensor {
        let mut state = seed;
        let items: Vec<f32> = (0..shape[0] * shape[1])
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let one_to_two = f32::from_bits(0x3f800000 | state >> 9);
                let sign = if state & 1 == 0 { 1. } else { -1. };
                sign * one_to_two / (2 << (state >> 1 & 7)) as f32
            })
            .collect();
        Tensor::from_shape(&shape, &items).unwrap()
    }

    #[test]
    fn packs_views_as_tensors() -> TractResult<()> {
        for (pairs, pieces) in [(false, 2), (false, 3), (true, 2), (true, 3)] {
            view_matches_tensor(&PackedBf16Pieces { pairs, pieces }, 64, 48)?;
            view_matches_tensor(&PackedBf16Pieces { pairs, pieces }, 5, 7)?;
        }
        Ok(())
    }

    #[test]
    fn pieces_sum_to_the_items() -> TractResult<()> {
        if !MatMatMulKer::runnable(&*avx512amx_mmm_f32_32x32) {
            return Ok(());
        }
        for (k, mn) in [(64, 64), (37, 45)] {
            for (shape, k_axis) in [([k, mn], 0), ([mn, k], 1)] {
                let t = items(shape, 1);
                let plain = t.try_as_plain_ram()?;
                let items = plain.as_slice::<f32>()?;
                for (pairs, pieces) in [(false, 2), (false, 3), (true, 2), (true, 3)] {
                    let error = if pieces == 3 { 0. } else { (2f32).powi(-16) };
                    let format = PackedBf16Pieces { pairs, pieces };
                    let packed = format.pack_view(&t.view(), k_axis, 1 - k_axis)?;
                    let mut line = vec![0f32; k];
                    for mn_ix in 0..mn {
                        format.extract_at_mn_f32(&packed, mn_ix, &mut line)?;
                        for (k_ix, item) in line.iter().enumerate() {
                            let at = if k_axis == 0 { k_ix * mn + mn_ix } else { mn_ix * k + k_ix };
                            assert!((item - items[at]).abs() <= error * items[at].abs());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The error on a sum of products stays below what bounds that of a loop over f32.
    #[test]
    fn as_precise_as_f32() -> TractResult<()> {
        error_is_below(&*avx512amx_mmm_f32_32x32, f32::EPSILON as f64)
    }

    #[test]
    fn two_pieces_are_precise_to_16_bits() -> TractResult<()> {
        error_is_below(&*avx512amx_mmm_f32_32x32_2_pieces, (2f64).powi(-16))
    }

    fn error_is_below(mmm: &impl MatMatMulKer<Acc = f32>, relative: f64) -> TractResult<()> {
        if !MatMatMulKer::runnable(mmm) {
            return Ok(());
        }
        let (m, k, n) = (64, 200, 64);
        let (a, b) = (items([m, k], 1), items([k, n], 2));
        let (pack_a, pack_b) = &MatMatMulKer::packings(mmm)[0];
        let (pa, pb) = (pack_a.prepare_one(&a, 1, 0)?, pack_b.prepare_one(&b, 0, 1)?);
        let mut c = Tensor::zero::<f32>(&[m, n])?;
        unsafe {
            let store = mmm.c_view(Some(0), Some(1)).wrap(&mut c.view_mut());
            let product = FusedSpec::AddMatMul {
                a: AsInputValue::Borrowed(&*pa),
                b: AsInputValue::Borrowed(&*pb),
                packing: 0,
            };
            mmm.run(m, n, &[product, FusedSpec::Store(store)])?;
        }
        let (a, b, c) = (a.try_as_plain_ram()?, b.try_as_plain_ram()?, c.try_as_plain_ram()?);
        let (a, b, c) = (a.as_slice::<f32>()?, b.as_slice::<f32>()?, c.as_slice::<f32>()?);
        for (ix, c) in c.iter().enumerate() {
            let (i, j) = (ix / n, ix % n);
            let terms = || (0..k).map(|l| a[i * k + l] as f64 * b[l * n + j] as f64);
            let error = (terms().sum::<f64>() - *c as f64).abs();
            let bound = relative * terms().map(f64::abs).sum::<f64>();
            assert!(error < bound, "{i},{j}: {error:e} for {bound:e}");
        }
        Ok(())
    }
    #[cfg(feature = "multithread-mm")]
    #[test]
    fn packs_alike_on_any_number_of_threads() -> TractResult<()> {
        use crate::multithread::{Executor, multithread_tract_scope};
        if !is_x86_feature_detected!("avx512bw") {
            return Ok(());
        }
        let items = (0..515 * 600usize).map(|i| (i * 7919 % 613) as f32 / 97. - 3.);
        let t = Tensor::from_shape(&[515, 600], &items.collect::<Vec<_>>())?;
        for (pairs, k_axis, pieces) in [(false, 0, 3), (false, 1, 2), (true, 0, 2), (true, 1, 3)] {
            let format = PackedBf16Pieces { pairs, pieces };
            let pack = || format.pack_view(&t.view(), k_axis, 1 - k_axis).map(|it| it.packed);
            ensure!(pack()? == multithread_tract_scope(Executor::multithread(4), pack)?);
        }
        Ok(())
    }

    /// Panels converted from plain ones are those the format packs by itself.
    #[test]
    fn conversions_from_plain_panels_pack_alike() -> TractResult<()> {
        if !is_x86_feature_detected!("avx512bw") {
            return Ok(());
        }
        let (k, mn) = (3 * K_TILE, 2 * R);
        let items = (0..k * mn).map(|i| ((i * 7919 % 613) as f32 / 97. - 3.) * 1.0001);
        let t = Tensor::from_shape(&[k, mn], &items.collect::<Vec<_>>())?;
        for (pairs, pieces) in [(false, 2), (false, 3), (true, 2), (true, 3)] {
            let format = PackedBf16Pieces { pairs, pieces };
            let bytes = format.block_bytes();
            let FromPlain { plain, convert } = format.from_plain().unwrap();
            let expected = format.prepare_one(&t, 0, 1)?;
            let from = plain.prepare_one(&t, 0, 1)?;
            for panel in 0..2 {
                let mut to = Aligned([0u8; 9 * PIECE]);
                let from = from.panel_bytes(panel, None)?;
                let expected = expected.panel_bytes(panel, None)?;
                unsafe {
                    for block in 0..3 {
                        let from = from.add(block * K_TILE * plain.k_stride_bytes().unwrap());
                        convert(from, to.0.as_mut_ptr().add(block * bytes));
                    }
                    ensure!(to.0[..3 * bytes] == *std::slice::from_raw_parts(expected, 3 * bytes));
                }
            }
        }
        Ok(())
    }
}
