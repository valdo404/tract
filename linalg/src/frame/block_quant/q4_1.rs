use super::opaque::impl_opaque_block_quant;
use super::opaque::load_f16;
use super::opaque::store_f16;
use super::*;

/// ggml `block_q4_1`: 32 values as an f16 scale and an f16 minimum followed by 32 4-bit levels
/// above it, 20 bytes. The low halves are the first 16 values, the high halves the others.
///
/// The quantizer is llama.cpp `quantize_row_q4_1_ref`.
#[derive(Copy, Clone, Debug, Hash, PartialEq, Eq)]
pub struct Q4_1F;

/// The ggml Q4_1 block format.
pub const Q4_1: Q4_1F = Q4_1F;

fn quant_q4_1(block: &[f32], quant: &mut [u8]) {
    let min = block.iter().copied().fold(f32::MAX, f32::min);
    let max = block.iter().copied().fold(f32::MIN, f32::max);
    let d = (max - min) / 15.0;
    let id = if d == 0.0 { 0.0 } else { 1.0 / d };
    store_f16(&mut quant[..2], d);
    store_f16(&mut quant[2..4], min);
    let level = |v: f32| (((v - min) * id + 0.5) as u8).min(15);
    for (i, q) in quant[4..].iter_mut().enumerate() {
        *q = level(block[i]) | (level(block[i + 16]) << 4);
    }
}

fn dequant_q4_1(quant: &[u8], block: &mut [f32]) {
    let d = load_f16(&quant[..2]);
    let min = load_f16(&quant[2..4]);
    for (i, q) in quant[4..].iter().enumerate() {
        block[i] = (q & 0xF) as f32 * d + min;
        block[i + 16] = (q >> 4) as f32 * d + min;
    }
}

impl_opaque_block_quant!(Q4_1F, "Q4_1", 32, 20, quant_q4_1, dequant_q4_1);

#[cfg(test)]
mod tests {
    use super::super::ggml_k::tests::{assert_ggml_ref, assert_roundtrip, ramp};
    use super::*;

    #[test]
    fn q4_1_roundtrip() {
        assert_roundtrip(&Q4_1, 0.15);
    }

    /// Bytes and values from the `Q4_1` of llama.cpp's `gguf` package, which gives those of
    /// `quantize_row_q4_1_ref` / `dequantize_row_q4_1`.
    #[test]
    fn q4_1_matches_ggml_ref() {
        assert_ggml_ref(
            &Q4_1,
            &ramp(32, 0),
            "29349abfb1278ef55bc2389f067cd34aa0178de4",
            &[(0, 0xbfd1_f800), (8, 0xbeae_4000), (31, 0x3fde_b000)],
        );
        assert_ggml_ref(
            &Q4_1,
            &ramp(32, 8),
            "0e349abfb82888f868c83898067dd34ab0178ef4",
            &[(0, 0x3e02_0000), (8, 0xbec2_8000), (31, 0x3ff3_5000)],
        );
        assert_ggml_ref(&Q4_1, &[0f32; 32], &"00".repeat(20), &[(0, 0)]);
    }
}
