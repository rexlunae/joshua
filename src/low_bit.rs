//! Q1_0 and Q2_0 — the 1-bit and 2-bit block formats Bonsai models ship in
//! (`GGML_TYPE_Q1_0 = 41`, `GGML_TYPE_Q2_0 = 42`) — and TQ1_0 / TQ2_0, the
//! ternary formats of BitNet b1.58 models (`GGML_TYPE_TQ1_0 = 34`,
//! `GGML_TYPE_TQ2_0 = 35`).
//!
//! Candle has no variant for either, so like MXFP4 they are decoded by
//! Joshua through [`crate::raw_block`]: borrowed from the mapping and
//! decoded a block at a time inside an f32-activation matmul.  The layouts
//! are llama.cpp's (`ggml-common.h`, `dequantize_row_q{1,2}_0` in
//! `ggml-quants.c`); both are an f16 scale followed by 16 bytes of codes:
//!
//! * **Q1_0** — 128 elements per block; element `j` is bit `j % 8` of byte
//!   `j / 8`, decoding to `+d` when set and `-d` when clear.
//! * **Q2_0** — 64 elements per block; element `j` is the 2-bit field at
//!   bit `(j % 4) * 2` of byte `j / 4`, decoding to `(q - 1) · d`
//!   (`00 → -1, 01 → 0, 10 → +1, 11 → +2`).
//!
//! llama.cpp's CPU kernels dot these against Q8_0-quantized activations;
//! Joshua keeps activations in f32 (the same contract as every other raw
//! format), so results differ from llama.cpp by that activation rounding.

use candle_core::quantized::GgmlDType;
use half::f16;

use crate::raw_block::RawBlock;

/// Elements per Q1_0 block.
pub const QK1_0: usize = 128;
/// Elements per Q2_0 block.
pub const QK2_0: usize = 64;

/// One Q1_0 block: f16 scale, then one sign bit per element.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BlockQ1_0 {
    pub d: [u8; 2],
    pub qs: [u8; QK1_0 / 8],
}

/// One Q2_0 block: f16 scale, then four 2-bit codes per byte.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BlockQ2_0 {
    pub d: [u8; 2],
    pub qs: [u8; QK2_0 / 4],
}

const _: () = assert!(std::mem::size_of::<BlockQ1_0>() == 18);
const _: () = assert!(std::mem::size_of::<BlockQ2_0>() == 18);

impl RawBlock for BlockQ1_0 {
    const GGML_TYPE: u32 = 41;
    const QK: usize = QK1_0;
    const NAME: &'static str = "q1_0";
    const CANDLE_DTYPE: GgmlDType = GgmlDType::Q2K; // placeholder, see trait docs
    const DECODE_AVX512: bool = true;

    /// Each 16 values' sign bits are one lane mask selecting `+d` or `-d`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
    #[inline]
    unsafe fn decode_avx512(&self, c: usize) -> [std::arch::x86_64::__m512; 2] {
        use std::arch::x86_64::*;
        let d = crate::simd::f16_to_f32_f16c(self.d);
        let (pos, neg) = (_mm512_set1_ps(d), _mm512_set1_ps(-d));
        let q = &self.qs[4 * c..4 * c + 4];
        [
            _mm512_mask_blend_ps(u16::from_le_bytes([q[0], q[1]]), neg, pos),
            _mm512_mask_blend_ps(u16::from_le_bytes([q[2], q[3]]), neg, pos),
        ]
    }

    fn dequantize_block(&self, out: &mut [f32]) {
        let d = f16::from_le_bytes(self.d).to_f32();
        for (bits, chunk) in self.qs.iter().zip(out.chunks_exact_mut(8)) {
            for (i, o) in chunk.iter_mut().enumerate() {
                *o = if bits >> i & 1 == 1 { d } else { -d };
            }
        }
    }
}

impl RawBlock for BlockQ2_0 {
    const GGML_TYPE: u32 = 42;
    const QK: usize = QK2_0;
    const NAME: &'static str = "q2_0";
    const CANDLE_DTYPE: GgmlDType = GgmlDType::Q2K; // placeholder, see trait docs
    const DECODE_AVX512: bool = true;

    /// Each 16 values' 2-bit codes are one u32, broadcast and shifted per
    /// lane; `(q - 1)·d` is one fmsub.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
    #[inline]
    unsafe fn decode_avx512(&self, c: usize) -> [std::arch::x86_64::__m512; 2] {
        use std::arch::x86_64::*;
        let d = _mm512_set1_ps(crate::simd::f16_to_f32_f16c(self.d));
        let shifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let three = _mm512_set1_epi32(3);
        let q = &self.qs[8 * c..8 * c + 8];
        let lane = |codes: [u8; 4]| {
            let q = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(i32::from_le_bytes(codes)), shifts), three);
            _mm512_fmsub_ps(_mm512_cvtepi32_ps(q), d, d)
        };
        [lane([q[0], q[1], q[2], q[3]]), lane([q[4], q[5], q[6], q[7]])]
    }

    fn dequantize_block(&self, out: &mut [f32]) {
        let d = f16::from_le_bytes(self.d).to_f32();
        for (byte, chunk) in self.qs.iter().zip(out.chunks_exact_mut(4)) {
            for (i, o) in chunk.iter_mut().enumerate() {
                *o = ((byte >> (2 * i) & 3) as f32 - 1.0) * d;
            }
        }
    }
}

/// Elements per TQ1_0 / TQ2_0 block.
pub const QK_TQ: usize = 256;

/// One TQ1_0 block (1.6875 bpw, BitNet b1.58 ternary): 48 bytes packing
/// five base-3 digits each, 4 bytes packing four more, then the f16 scale.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BlockTq1_0 {
    pub qs: [u8; (QK_TQ - 4 * QK_TQ / 64) / 5],
    pub qh: [u8; QK_TQ / 64],
    pub d: [u8; 2],
}

/// One TQ2_0 block (2.0625 bpw ternary): four 2-bit codes per byte, then
/// the f16 scale.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct BlockTq2_0 {
    pub qs: [u8; QK_TQ / 4],
    pub d: [u8; 2],
}

const _: () = assert!(std::mem::size_of::<BlockTq1_0>() == 54);
const _: () = assert!(std::mem::size_of::<BlockTq2_0>() == 66);

/// Digit `n` of a TQ1_0 byte: the byte stores `ceil(v · 256 / 243)` for a
/// base-3 number `v`, so multiplying by `3^n` (mod 256) rotates digit `n`
/// to the top and `(q · 3) >> 8` extracts it (llama.cpp
/// `dequantize_row_tq1_0`).
fn tq1_digit(byte: u8, n: usize) -> f32 {
    let q = byte.wrapping_mul(POW3[n]);
    (((q as u16 * 3) >> 8) as i16 - 1) as f32
}

const POW3: [u8; 5] = [1, 3, 9, 27, 81];

/// Sixteen TQ1_0 digits as f32 lanes: lane `i` is digit `pow[i]` (as the
/// power of three `3^n`) of byte `bytes[i]`, times `d` — [`tq1_digit`]'s
/// integer steps per lane, so bit-identical.
///
/// # Safety
/// AVX-512F must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma")]
#[inline]
unsafe fn tq1_digits_avx512(
    bytes: std::arch::x86_64::__m128i,
    pow: std::arch::x86_64::__m512i,
    d: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let q = _mm512_and_si512(_mm512_mullo_epi32(_mm512_cvtepu8_epi32(bytes), pow), _mm512_set1_epi32(0xFF));
    let xi = _mm512_srli_epi32(_mm512_mullo_epi32(q, _mm512_set1_epi32(3)), 8);
    _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(xi, _mm512_set1_epi32(1))), d)
}

impl RawBlock for BlockTq1_0 {
    const GGML_TYPE: u32 = 34;
    const QK: usize = QK_TQ;
    const NAME: &'static str = "tq1_0";
    const CANDLE_DTYPE: GgmlDType = GgmlDType::Q2K; // placeholder, see trait docs

    const DECODE_AVX512: bool = true;

    /// Values `[32c, 32c + 32)` as two runs of 16: the first 160 values are
    /// the five digits of `qs[0..32]` (16 bytes a run), the next 80 the
    /// digits of `qs[32..48]`, and the last 16 the four digits of `qh`
    /// (lane `4n + j`: digit `n` of `qh[j]`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
    #[inline]
    unsafe fn decode_avx512(&self, c: usize) -> [std::arch::x86_64::__m512; 2] {
        use std::arch::x86_64::*;
        let d = _mm512_set1_ps(crate::simd::f16_to_f32_f16c(self.d));
        let mut w = [_mm512_setzero_ps(); 2];
        for (i, wi) in w.iter_mut().enumerate() {
            let h = 2 * c + i;
            let load = |at: usize| _mm_loadu_si128(self.qs[at..at + 16].as_ptr() as *const __m128i);
            *wi = if h < 10 {
                tq1_digits_avx512(load(16 * (h % 2)), _mm512_set1_epi32(POW3[h / 2] as i32), d)
            } else if h < 15 {
                tq1_digits_avx512(load(32), _mm512_set1_epi32(POW3[h - 10] as i32), d)
            } else {
                let qh = _mm_set1_epi32(i32::from_le_bytes(self.qh));
                let pow = _mm512_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27);
                tq1_digits_avx512(qh, pow, d)
            };
        }
        w
    }

    fn dequantize_block(&self, out: &mut [f32]) {
        let d = f16::from_le_bytes(self.d).to_f32();
        let mut y = out.iter_mut();
        // 32 bytes, then 16, each spanning five runs of digits.
        for (start, width) in [(0, 32), (32, 16)] {
            for n in 0..5 {
                for &b in &self.qs[start..start + width] {
                    *y.next().expect("256 values") = tq1_digit(b, n) * d;
                }
            }
        }
        for n in 0..4 {
            for &b in &self.qh {
                *y.next().expect("256 values") = tq1_digit(b, n) * d;
            }
        }
    }
}

impl RawBlock for BlockTq2_0 {
    const GGML_TYPE: u32 = 35;
    const QK: usize = QK_TQ;
    const NAME: &'static str = "tq2_0";
    const CANDLE_DTYPE: GgmlDType = GgmlDType::Q2K; // placeholder, see trait docs

    const DECODE_AVX512: bool = true;

    /// Values `[32c, 32c + 32)` are the 2-bit fields at bit `2·(c % 4)` of
    /// bytes `qs[32·(c / 4)..][..32]`: shifted, masked, `(q − 1)·d`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
    #[inline]
    unsafe fn decode_avx512(&self, c: usize) -> [std::arch::x86_64::__m512; 2] {
        use std::arch::x86_64::*;
        let d = _mm512_set1_ps(crate::simd::f16_to_f32_f16c(self.d));
        let shift = _mm_cvtsi32_si128(2 * (c % 4) as i32);
        let base = 32 * (c / 4);
        let mut w = [_mm512_setzero_ps(); 2];
        for (i, wi) in w.iter_mut().enumerate() {
            let bytes = _mm_loadu_si128(self.qs[base + 16 * i..].as_ptr() as *const __m128i);
            let q = _mm512_and_si512(_mm512_srl_epi32(_mm512_cvtepu8_epi32(bytes), shift), _mm512_set1_epi32(3));
            *wi = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(q, _mm512_set1_epi32(1))), d);
        }
        w
    }

    fn dequantize_block(&self, out: &mut [f32]) {
        let d = f16::from_le_bytes(self.d).to_f32();
        for (j, chunk) in self.qs.chunks_exact(32).enumerate() {
            for l in 0..4 {
                for (m, &b) in chunk.iter().enumerate() {
                    out[128 * j + 32 * l + m] = ((b >> (2 * l) & 3) as f32 - 1.0) * d;
                }
            }
        }
    }
}

/// Quantize `xs` to Q1_0 the way llama.cpp's `quantize_row_q1_0_ref` does
/// (scale = mean |x|, sign bit per element) — for building test fixtures.
pub fn quantize_q1_0(xs: &[f32]) -> Vec<BlockQ1_0> {
    xs.chunks_exact(QK1_0)
        .map(|x| {
            let d = x.iter().map(|v| v.abs()).sum::<f32>() / QK1_0 as f32;
            let mut qs = [0u8; QK1_0 / 8];
            for (j, v) in x.iter().enumerate() {
                if *v >= 0.0 {
                    qs[j / 8] |= 1 << (j % 8);
                }
            }
            BlockQ1_0 {
                d: f16::from_f32(d).to_le_bytes(),
                qs,
            }
        })
        .collect()
}

/// Quantize `xs` to Q2_0 the way llama.cpp's `quantize_row_q2_0_ref` does
/// (scale = max |x|, codes `round(x / d)` clamped to `-1..=2`) — for
/// building test fixtures.
pub fn quantize_q2_0(xs: &[f32]) -> Vec<BlockQ2_0> {
    xs.chunks_exact(QK2_0)
        .map(|x| {
            let d = x.iter().fold(0f32, |a, v| a.max(v.abs()));
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut qs = [0u8; QK2_0 / 4];
            for (j, v) in x.iter().enumerate() {
                let q = ((v * id).round() as i32 + 1).clamp(0, 3) as u8;
                qs[j / 4] |= q << ((j % 4) * 2);
            }
            BlockQ2_0 {
                d: f16::from_f32(d).to_le_bytes(),
                qs,
            }
        })
        .collect()
}

/// The raw bytes of a run of blocks, as written to a GGUF tensor.
pub fn blocks_as_bytes<B: RawBlock>(blocks: &[B]) -> &[u8] {
    // SAFETY: `RawBlock`s are plain byte structs (align 1, no padding).
    unsafe {
        std::slice::from_raw_parts(blocks.as_ptr() as *const u8, std::mem::size_of_val(blocks))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw_block::{blocks_from_bytes, dequantize, testing};

    /// Bit / field order and the value mapping match llama.cpp's
    /// `dequantize_row_q1_0` / `dequantize_row_q2_0`.
    #[test]
    fn decode_matches_llama_cpp_layout() {
        let mut q1 = BlockQ1_0 {
            d: f16::from_f32(0.5).to_le_bytes(),
            qs: [0; 16],
        };
        q1.qs[0] = 0b0000_0101; // elements 0 and 2 set
        q1.qs[15] = 0x80; // element 127 set
        let mut out = [0f32; QK1_0];
        q1.dequantize_block(&mut out);
        assert_eq!(&out[..4], &[0.5, -0.5, 0.5, -0.5]);
        assert_eq!(out[127], 0.5);
        assert_eq!(out[126], -0.5);

        let mut q2 = BlockQ2_0 {
            d: f16::from_f32(3.0).to_le_bytes(),
            qs: [0x55; 16], // every code 01 → 0
        };
        q2.qs[0] = 0b11_10_01_00; // codes 0,1,2,3 for elements 0..4
        let mut out = [0f32; QK2_0];
        q2.dequantize_block(&mut out);
        assert_eq!(&out[..5], &[-3.0, 0.0, 3.0, 6.0, 0.0]);
    }

    /// Golden output of llama.cpp's own `dequantize_row_q1_0` /
    /// `dequantize_row_q2_0` (ggml-quants.c, compiled unchanged) over two
    /// blocks each of deterministic bytes (`i*37+11` / `i*53+7`, scale
    /// 0.75): 256 Q1_0 values, then 128 Q2_0 values.
    #[test]
    fn decode_matches_llama_cpp_reference() {
        let want: Vec<f32> = include_str!("../tests/data/low_bit_ref.txt")
            .lines()
            .map(|l| l.parse().unwrap())
            .collect();
        let bytes = |mul: usize, add: usize| {
            let mut b: Vec<u8> = (0..36).map(|i| (i * mul + add) as u8).collect();
            for k in 0..2 {
                b[k * 18..k * 18 + 2].copy_from_slice(&f16::from_f32(0.75).to_le_bytes());
            }
            b
        };
        let q1 = crate::raw_block::decode_bytes::<BlockQ1_0>(&bytes(37, 11), 256).unwrap();
        let q2 = crate::raw_block::decode_bytes::<BlockQ2_0>(&bytes(53, 7), 128).unwrap();
        assert_eq!([q1, q2].concat(), want);
    }

    #[test]
    fn quantizers_round_trip_their_grids() {
        // Values already on the Q2_0 grid survive exactly.
        let xs: Vec<f32> = (0..QK2_0).map(|j| ((j % 3) as f32 - 1.0) * 0.5).collect();
        let mut back = vec![0f32; QK2_0];
        dequantize(&quantize_q2_0(&xs), &mut back).unwrap();
        assert_eq!(xs, back);
        // Q1_0 keeps every sign and the mean magnitude.
        let xs: Vec<f32> = (0..QK1_0)
            .map(|j| if j % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let mut back = vec![0f32; QK1_0];
        dequantize(&quantize_q1_0(&xs), &mut back).unwrap();
        assert_eq!(xs, back);
    }

    #[test]
    fn bytes_round_trip() {
        let xs: Vec<f32> = (0..2 * QK1_0).map(|j| (j as f32 * 0.37).sin()).collect();
        let blocks = quantize_q1_0(&xs);
        let again: &[BlockQ1_0] = blocks_from_bytes(blocks_as_bytes(&blocks)).unwrap();
        assert_eq!(blocks_as_bytes(again), blocks_as_bytes(&blocks));
        testing::check_blocks_from_bytes::<BlockQ1_0>();
        testing::check_blocks_from_bytes::<BlockQ2_0>();
    }

    #[test]
    fn ternary_formats_decode_llama_cpp_layout() {
        // TQ2_0: element 32·l + m of each 128 is bits 2l.. of byte m.
        let mut b = BlockTq2_0 { qs: [0; 64], d: f16::from_f32(0.5).to_le_bytes() };
        b.qs[0] = 0b10_01_00_10; // elements 0, 32, 64, 96 → codes 2, 0, 1, 2
        let mut out = [0f32; QK_TQ];
        b.dequantize_block(&mut out);
        assert_eq!([out[0], out[32], out[64], out[96]], [0.5, -0.5, 0.0, 0.5]);
        // TQ1_0: a byte holding base-3 digits (d0 d1 d2 d3 d4), most
        // significant first, stores ceil(v · 256 / 243).
        let digits = [2u16, 0, 1, 2, 1];
        let v = digits.iter().fold(0u16, |a, &t| a * 3 + t);
        let byte = ((v * 256).div_ceil(243)) as u8;
        let b = BlockTq1_0 { qs: [byte; 48], qh: [0; 4], d: f16::from_f32(1.0).to_le_bytes() };
        b.dequantize_block(&mut out);
        for (n, &t) in digits.iter().enumerate() {
            assert_eq!(out[32 * n], t as f32 - 1.0, "digit {n}");
        }
        testing::check_matmul(&testing::synthetic::<BlockTq1_0>(6, 3), 512);
        testing::check_matmul(&testing::synthetic::<BlockTq2_0>(6, 3), 512);
        testing::check_decode_avx512(&testing::synthetic::<BlockTq1_0>(8, 3));
        testing::check_decode_avx512(&testing::synthetic::<BlockTq2_0>(8, 3));
        testing::check_blocks_from_bytes::<BlockTq1_0>();
        testing::check_blocks_from_bytes::<BlockTq2_0>();
    }

    #[test]
    fn matmul_matches_dequantized_reference() {
        let w: Vec<f32> = (0..7 * 256)
            .map(|j| ((j * 7919) % 97) as f32 / 48.0 - 1.0)
            .collect();
        testing::check_matmul(&quantize_q1_0(&w), 256);
        testing::check_matmul(&quantize_q2_0(&w), 256);
        testing::check_decode_avx512(&quantize_q1_0(&w));
        testing::check_decode_avx512(&quantize_q2_0(&w));
    }
}
