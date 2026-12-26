//! The other formats of ggml, for the kernels that put the codes of a chunk on one scale to
//! multiply in integers: see [`super::q4_0_dot`].
//!
//! Q4_1 and Q4_K stay in 4 bits. Their blocks do not have their zero at code 8: what it is worth
//! is kept besides the scale, and added to the codes as they are put on one scale.
//!
//! The others would take more memory than they save time, or the other way around, if they were
//! widened as they are read: packing puts them in 8 bits, on one scale by chunk.

use super::opaque::load_f16;
use super::q4_0_dot::{BLOCK, CHUNK, GROUP, code_at, weight_chunks_bytes};
use super::*;
use crate::mmm::PackedExoticFact;

/// Bytes of a block of 4-bit codes, for `r` rows: the scales in f16, what code 8 is worth in f16,
/// then the codes.
pub const fn zeros_block_bytes(r: usize) -> usize {
    r * 2 + r * 2 + r * BLOCK / 2
}

/// How far a scale may go in units of that of the chunk: the ratio has 11 bits after the point in
/// 16 bits.
pub const MAX_RATIO: f32 = 15.9;

/// Whether the format stays in 4 bits. The others are kept in 8.
fn in_4_bits(bq: &dyn BlockQuant) -> bool {
    bq.dyn_eq(&Q4_1) || bq.dyn_eq(&Q4_K)
}

fn panel_bytes(format: &PackedBlockQuantFormat, k: usize) -> usize {
    if in_4_bits(&*format.bq) {
        k / BLOCK * zeros_block_bytes(format.r)
    } else {
        weight_chunks_bytes(format.r, k)
    }
}

pub(super) fn mem_size(format: &PackedBlockQuantFormat, k: TDim, mn: TDim) -> TDim {
    let r = format.r;
    let panel = if in_4_bits(&*format.bq) {
        k.divceil(BLOCK) * zeros_block_bytes(r)
    } else {
        k.clone().divceil(CHUNK) * r * 4 + k.divceil(q4_0_dot::PIECE) * q4_0_dot::PIECE * r
    };
    panel * mn.divceil(r)
}

/// A block of 32 values in 4 bits.
struct Block {
    scale: f16,
    /// What code 8 is worth.
    zero: f16,
    codes: [u8; BLOCK],
}

/// The blocks of 32 values of a block of `bq`, one of the formats in 4 bits.
fn blocks_of(bq: &dyn BlockQuant, quant: &[u8]) -> impl Iterator<Item = Block> {
    let by_256 = bq.dyn_eq(&Q4_K);
    let (scale, min) = (load_f16(quant), load_f16(&quant[2..]));
    (0..bq.block_len() / BLOCK).map(move |ix| {
        let (scale, min, codes) = if by_256 {
            // Two blocks to 32 bytes: one in the low halves, the other in the high ones.
            let (s, m) = ggml_k::scale_min_k4(&quant[4..16], ix);
            let bytes = &quant[16 + ix / 2 * BLOCK..][..BLOCK];
            let codes =
                std::array::from_fn(|k| if ix % 2 == 0 { bytes[k] & 0xf } else { bytes[k] >> 4 });
            (scale * s as f32, -min * m as f32, codes)
        } else {
            let bytes = &quant[4..];
            let codes = std::array::from_fn(|k| {
                let byte = bytes[k % (BLOCK / 2)];
                if k < BLOCK / 2 { byte & 0xf } else { byte >> 4 }
            });
            (scale, min, codes)
        };
        Block { scale: f16::from_f32(scale), zero: f16::from_f32(min + 8. * scale), codes }
    })
}

/// `input` is storage in the order of ggml, a row after another.
pub(super) fn pack_weights(
    format: &PackedBlockQuantFormat,
    input: &[u8],
    k: usize,
) -> TractResult<EagerPackedInput> {
    let (bq, r) = (&*format.bq, format.r);
    ensure!(k % bq.block_len() == 0 && r % 2 == 0);
    let row_bytes = k / bq.block_len() * bq.block_bytes();
    let m = input.len().checked_div(row_bytes).unwrap_or(0);
    let panel_bytes = panel_bytes(format, k);
    let layout = std::alloc::Layout::from_size_align(panel_bytes * m.divceil(r), 128)?;
    let mut blob = unsafe { Blob::for_weights(layout) };
    blob.fill(0);
    for row in 0..m {
        let input = &input[row * row_bytes..][..row_bytes];
        let panel = &mut blob[row / r * panel_bytes..][..panel_bytes];
        if in_4_bits(bq) {
            pack_row_in_4_bits(bq, input, panel, r, row % r);
        } else {
            pack_row_in_8_bits(bq, input, panel, r, row % r, k);
        }
    }
    Ok(EagerPackedInput {
        fact: PackedExoticFact { format: Box::new(format.clone()), mn: m.to_dim(), k },
        packed: Arc::new(blob),
        panel_bytes,
        mn: m,
    })
}

/// Where the scales, the zeros and the codes of a block are in a panel of `blocks` of them.
fn block_at(r: usize, blocks: usize, block: usize) -> [usize; 3] {
    const TOGETHER: usize = CHUNK / BLOCK;
    let (first, ix) = (block / TOGETHER * TOGETHER, block % TOGETHER);
    let at = first * zeros_block_bytes(r);
    let together = TOGETHER.min(blocks - first);
    [at + ix * r * 2, at + (together + ix) * r * 2, at + together * r * 4 + ix * r * BLOCK / 2]
}

fn pack_row_in_4_bits(bq: &dyn BlockQuant, input: &[u8], panel: &mut [u8], r: usize, row: usize) {
    let blocks = panel.len() / zeros_block_bytes(r);
    let input = input.chunks_exact(bq.block_bytes()).flat_map(|quant| blocks_of(bq, quant));
    for (b, block) in input.enumerate() {
        let [scales, zeros, codes] = block_at(r, blocks, b);
        panel[scales + row * 2..][..2].copy_from_slice(&block.scale.to_le_bytes());
        panel[zeros + row * 2..][..2].copy_from_slice(&block.zero.to_le_bytes());
        for (k, code) in block.codes.iter().enumerate() {
            let (at, high) = code_at(r, row, k);
            panel[codes + at] |= if high { code << 4 } else { *code };
        }
    }
}

fn pack_row_in_8_bits(
    bq: &dyn BlockQuant,
    input: &[u8],
    panel: &mut [u8],
    r: usize,
    row: usize,
    k: usize,
) {
    let mut values = [0f32; CHUNK];
    let (len, bytes) = (bq.block_len(), bq.block_bytes());
    for k0 in (0..k).step_by(CHUNK) {
        let values = &mut values[..CHUNK.min(k - k0)];
        for (b, block) in values.chunks_exact_mut(len).enumerate() {
            bq.dequant_block_f32(&input[(k0 / len + b) * bytes..][..bytes], block);
        }
        let max = values.iter().fold(0f32, |max, x| max.max(x.abs()));
        let to_code = if max > 0. { 127. / max } else { 0. };
        let chunk = &mut panel[weight_chunks_bytes(r, k0)..];
        chunk[row * 4..][..4].copy_from_slice(&(max / 127.).to_le_bytes());
        for (group, values) in values.chunks_exact(GROUP).enumerate() {
            let codes = &mut chunk[r * 4 + (group * r + row) * GROUP..][..GROUP];
            for (code, value) in codes.iter_mut().zip(values) {
                *code = (value * to_code).round_ties_even() as i8 as u8;
            }
        }
    }
}

/// The row `mn` of packed weights, as numbers.
pub(super) fn extract_row(
    format: &PackedBlockQuantFormat,
    value: &EagerPackedInput,
    mn: usize,
    mut write: impl FnMut(usize, f32),
) -> TractResult<()> {
    ensure!(value.fact.k % BLOCK == 0 && mn < value.mn);
    let (r, k) = (format.r, value.fact.k);
    let row = mn % r;
    let panel = &value.packed[mn / r * value.panel_bytes..][..value.panel_bytes];
    if !in_4_bits(&*format.bq) {
        read_row_in_8_bits(panel, r, row, k, write);
        return Ok(());
    }
    for b in 0..k / BLOCK {
        let [scales, zeros, codes] = block_at(r, k / BLOCK, b);
        let [scale, zero] = [scales, zeros].map(|at| load_f16(&panel[at + row * 2..]));
        for k in 0..BLOCK {
            let (at, high) = code_at(r, row, k);
            let byte = panel[codes + at];
            let code = if high { byte >> 4 } else { byte & 0xf };
            write(b * BLOCK + k, (code as i32 - 8) as f32 * scale + zero);
        }
    }
    Ok(())
}

/// A row of a panel of weights in 8 bits by chunks, as [`weight_chunks_bytes`] has it.
pub fn read_row_in_8_bits(
    panel: &[u8],
    r: usize,
    row: usize,
    k: usize,
    mut write: impl FnMut(usize, f32),
) {
    for k in 0..k {
        let chunk = &panel[weight_chunks_bytes(r, k / CHUNK * CHUNK)..];
        let scale = f32::from_le_bytes(chunk[row * 4..][..4].try_into().unwrap());
        let k_in = k % CHUNK;
        let code = chunk[r * 4 + (k_in / GROUP * r + row) * GROUP + k_in % GROUP];
        write(k, code as i8 as f32 * scale);
    }
}

/// What weights become in the format, then on one scale by chunk.
pub(super) fn simulate_one_scale(
    format: &PackedBlockQuantFormat,
    tensor: Tensor,
) -> TractResult<Tensor> {
    let dt = tensor.datum_type();
    let k = tensor.shape()[tensor.rank() - 1];
    let mut tensor = tensor.cast_to_dt(f32::datum_type())?.into_owned();
    let bq = &*format.bq;
    for row in tensor.try_as_plain_ram_mut()?.as_slice_mut::<f32>()?.chunks_mut(k.max(1)) {
        let quant = bq.quant_f32(row)?;
        if in_4_bits(bq) {
            let blocks: Vec<Block> = quant
                .chunks_exact(bq.block_bytes())
                .flat_map(|quant| blocks_of(bq, quant))
                .collect();
            for (row, blocks) in row.chunks_mut(CHUNK).zip(blocks.chunks(CHUNK / BLOCK)) {
                on_one_scale(row, blocks);
            }
        } else {
            let packed = pack_weights(format, &quant, k)?;
            extract_row(format, &packed, 0, |k, x| row[k] = x)?;
        }
    }
    Ok(tensor.cast_to_dt(dt)?.into_owned())
}

/// Writes the values of the blocks of a chunk on one scale. Kernels have to round as this does.
fn on_one_scale(chunk: &mut [f32], blocks: &[Block]) {
    let ends = |block: &Block| {
        let (scale, zero) = (block.scale.to_f32(), block.zero.to_f32());
        let (first, last) = (scale.mul_add(-8., zero), scale.mul_add(7., zero));
        (first.abs().max(last.abs()) * (1. / 127.)).max(scale.abs() * (1. / MAX_RATIO))
    };
    let one = blocks.iter().map(ends).fold(0f32, f32::max);
    let to_ratio = if one > 0. { 1. / one } else { 0. };
    for (values, block) in chunk.chunks_exact_mut(BLOCK).zip(blocks) {
        let ratio = (block.scale.to_f32() * to_ratio * 2048.).round_ties_even() as i32;
        let zero = (block.zero.to_f32() * to_ratio * 256.).round_ties_even() as i32;
        for (x, code) in values.iter_mut().zip(block.codes) {
            // Rounded with 8 bits after the point, then without: products of 16 bits do so.
            let code = ((code as i32 - 8) * 4096 * ratio + (1 << 14)) >> 15;
            *x = ((code + zero + 128) >> 8) as f32 * one;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORMATS: [&dyn BlockQuant; 5] = [&Q4_1, &Q4_K, &Q5_K, &Q6_K, &Q8_0];

    /// Blocks far from each other in scale, and not around zero.
    fn values(m: usize, k: usize) -> Vec<f32> {
        let value = |ix: usize| {
            let block = ix % k / BLOCK;
            (((ix * 37) % 101) as f32 / 50. - 0.4) * (1 + block % 5) as f32
        };
        (0..m * k).map(value).collect()
    }

    #[test]
    fn weights_are_read_back() -> TractResult<()> {
        let (m, k) = (21, 3 * CHUNK);
        for bq in FORMATS {
            let quant = bq.quant_f32(&values(m, k))?;
            let expected = bq.dequant_f32(&quant)?;
            let expected = expected.try_as_plain_ram()?.as_slice::<f32>()?;
            let format = PackedBlockQuantFormat::by_chunks(bq, 16);
            let packed = format.pack(&quant, k)?;
            assert_eq!(format.mem_size(k.to_dim(), m.to_dim()), packed.packed.len().to_dim());
            for mn in 0..m {
                let (mut row, mut half) = (vec![0f32; k], vec![f16::ZERO; k]);
                format.extract_at_mn_f32(&packed, mn, &mut row)?;
                format.extract_at_mn_f16(&packed, mn, &mut half)?;
                assert_eq!(half[7], f16::from_f32(row[7]));
                for (chunk, expected) in
                    row.chunks(CHUNK).zip(expected[mn * k..][..k].chunks(CHUNK))
                {
                    let max = expected.iter().fold(0f32, |max, x| max.max(x.abs()));
                    // Half a unit in 8 bits, or what f16 rounds.
                    let error = if in_4_bits(bq) { max / 1000. } else { max / 253. };
                    for (found, expected) in chunk.iter().zip(expected) {
                        assert!((found - expected).abs() <= error, "{bq} {found} {expected}");
                    }
                }
            }
        }
        Ok(())
    }

    /// One scale in 8 bits is finer than the 4 bits it stands for.
    #[test]
    fn one_scale_is_close() -> TractResult<()> {
        let k = 3 * CHUNK;
        for bq in FORMATS {
            let format = PackedBlockQuantFormat::by_chunks(bq, 16);
            let input = tensor1(&values(1, k)).into_shape(&[1, k])?;
            let exact = bq.simulate_precision_loss(input.clone(), 1)?;
            let found = MMMInputFormat::simulate_precision_loss(&format, input)?;
            let [exact, found] = [&exact, &found].map(|t| t.try_as_plain_ram().unwrap());
            let (exact, found) = (exact.as_slice::<f32>()?, found.as_slice::<f32>()?);
            for (found, exact) in found.chunks(CHUNK).zip(exact.chunks(CHUNK)) {
                let max = exact.iter().fold(0f32, |max, x| max.max(x.abs()));
                for (found, exact) in found.iter().zip(exact) {
                    assert!((found - exact).abs() <= max / 200., "{bq} {found} {exact}");
                }
            }
        }
        Ok(())
    }
}
