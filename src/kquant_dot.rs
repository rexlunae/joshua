//! Fused SIMD dequant+dot kernels for candle's k-quant block types used by
//! GGUFs (Q8_0, Q2_K, Q4_K, plus Q6_K on AVX2 and AVX-512 and Q5_K on AVX2 and NEON).
//!
//! The generic fast path in [`crate::quant_matmul`] dequantizes each weight
//! row into an f32 scratch buffer (via candle's scalar `GgmlType::to_float`)
//! and only then SIMD-dots it against the activations.  That materializes
//! k×4 bytes of f32 per row — ~16x the weight's on-disk bytes — and the
//! dequant itself runs scalar.  The kernels here do what llama.cpp's
//! `ggml-cpu` backend does instead: the quantized blocks are read straight
//! from the mmap, decoded *inside* the dot in SIMD registers, and FMA-
//! accumulated against the activations.  No f32 weight row is ever written.
//!
//! Three ISA families are supported, selected by [`try_matmul_fused`] from
//! [`crate::simd::simd_level`]:
//!
//! * **x86_64 AVX-512** — 16 f32 lanes (`zmm`), kernels `fused_row_*_avx512`.
//!   A Q2_K scale group (16 values) or half a Q8_0/Q4_K group widens into
//!   exactly one register, so each group is one dequant + one FMA per
//!   activation row.
//! * **x86_64 AVX2** — AVX2/FMA, 8 f32 lanes (`vfmadd231ps`), kernels
//!   `fused_row_q8_0` / `fused_row_q2k` / `fused_row_q4k` /
//!   `fused_row_q6k` / `fused_row_q5k`, entered only after
//!   `avx2_fma_available()`.
//! * **aarch64** — NEON, 4 f32 lanes (`fmla`), kernels
//!   `fused_row_q8_0_neon` / `fused_row_q2k_neon` / `fused_row_q4k_neon` /
//!   `fused_row_q5k_neon`.
//!   NEON is mandatory in AArch64, so these are always eligible.
//!
//! Block layouts mirror candle's `k_quants` types exactly (the GGUF format
//! is fixed; candle's `to_float`/`vec_dot_unopt` are the reference):
//!
//! * **Q8_0** — 32 i8 values, one f16 scale `d`; `y = d·q`.
//! * **Q2_K** — 256 values in 2-bit fields.  Value `v` of a block lives in
//!   byte `v % 32` (within its 128-value super-group), field
//!   `2·((v/32) mod 4)`.  Each of the 16 scale bytes covers a 16-value
//!   group: `dl = s & 0xF`, `dh = s >> 4`; `y = d·dl·q − dmin·dh`.
//! * **Q4_K** — 256 4-bit values.  Value `v` lives in byte
//!   `32·(v/64) + (v mod 32)`, nibble `(v/32) mod 2`.  Each of the 8 scale
//!   pairs (6 bits each, packed into 12 bytes) covers a 32-value group;
//!   `y = d·sc·q − dmin·m`.
//! * **Q6_K** — 256 signed six-bit values split across low nibbles and
//!   two-bit high fields; each sixteen-value group has a signed scale.
//!   Dequantization is `(d·sc)·(q−32)`, exactly as in candle's row decoder.
//! * **Q5_K** — Q4_K's nibble and scale layout plus a fifth bit per value:
//!   value `v` takes bit `v/32` of `qh[v mod 32]`; `y = d·sc·q − dmin·m`.
//!
//! # Safety model
//!
//! Same contract as the rest of joshua's SIMD matmuls (see `crate::simd`):
//! rows are independent, each worker writes exactly `dst[i·n + row]` for
//! `i in 0..m` through a [`crate::simd::DstPtr`], and every byte pattern is
//! a valid block, so reinterpreting a checked byte slice as blocks is sound.
//! The kernels are only entered after the matching availability check and
//! carry `#[target_feature(enable = ...)]` for their ISA where it is not
//! baseline (NEON needs no attribute on AArch64).

use candle_core::quantized::GgmlDType;
use half::f16;

/// Elements per Q8_0 block (candle `QK8_0`).
const QK8_0: usize = 32;
/// Elements per K-quant super-block (candle `QK_K`).
const QK_K: usize = 256;

/// Raw Q8_0 block — byte-identical to candle's `BlockQ8_0` (`d`, 32 i8).
#[derive(Clone, Copy, Debug)]
#[repr(C, packed)]
pub struct BlockQ8_0Raw {
    /// f16 block scale.
    pub d: [u8; 2],
    /// 32 signed values.
    pub qs: [i8; QK8_0],
}

/// Raw Q2_K block — byte-identical to candle's `BlockQ2K`
/// (`scales[16]`, `qs[64]`, `d`, `dmin`).
#[derive(Clone, Copy, Debug)]
#[repr(C, packed)]
pub struct BlockQ2KRaw {
    /// 16 scale bytes: `dl = s & 0xF`, `dh = s >> 4` per 16-value group.
    pub scales: [u8; 16],
    /// 256 values packed 4 per byte (2-bit fields).
    pub qs: [u8; 64],
    /// f16 super-block scale.
    pub d: [u8; 2],
    /// f16 super-block min.
    pub dmin: [u8; 2],
}

/// Raw Q4_K block — byte-identical to candle's `BlockQ4K`
/// (`d`, `dmin`, `scales[12]`, `qs[128]`).  The 12 scale bytes pack 8
/// scale/min pairs with 6 bits each (llama.cpp's scheme, see
/// `get_scale_min_k4`); each pair covers 32 values.
#[derive(Clone, Copy, Debug)]
#[repr(C, packed)]
pub struct BlockQ4KRaw {
    /// f16 super-block scale.
    pub d: [u8; 2],
    /// f16 super-block min.
    pub dmin: [u8; 2],
    /// 12 packed scale/min bytes (6 bits each, 8 pairs).
    pub scales: [u8; 12],
    /// 256 values packed 2 per byte (4-bit nibbles).
    pub qs: [u8; 128],
}

/// Q6_K: 256 signed six-bit values, sixteen signed group scales and d.
#[derive(Clone, Copy, Debug)]
#[repr(C, packed)]
pub struct BlockQ6KRaw {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: [u8; 2],
}

/// Raw Q5_K block — byte-identical to candle's `BlockQ5K`
/// (`d`, `dmin`, `scales[12]`, `qh[32]`, `qs[128]`).  The low four bits and
/// the scale/min pairs are packed exactly like Q4_K's.
#[derive(Clone, Copy, Debug)]
#[repr(C, packed)]
pub struct BlockQ5KRaw {
    /// f16 super-block scale.
    pub d: [u8; 2],
    /// f16 super-block min.
    pub dmin: [u8; 2],
    /// 12 packed scale/min bytes (6 bits each, 8 pairs).
    pub scales: [u8; 12],
    /// Fifth bits: bit `j` of byte `l` belongs to value `32·j + l`.
    pub qh: [u8; 32],
    /// Low four bits, 2 per byte (Q4_K's nibble layout).
    pub qs: [u8; 128],
}

const _: () = {
    assert!(std::mem::size_of::<BlockQ8_0Raw>() == 34);
    assert!(std::mem::size_of::<BlockQ2KRaw>() == 84);
    assert!(std::mem::size_of::<BlockQ4KRaw>() == 144);
    assert!(std::mem::size_of::<BlockQ6KRaw>() == 210);
    assert!(std::mem::size_of::<BlockQ5KRaw>() == 176);
    // These must stay in lockstep with candle's block structs (the GGUF
    // reader and the streamed loader size reads through these layouts).
    assert!(std::mem::size_of::<BlockQ8_0Raw>() == std::mem::size_of::<candle_core::quantized::k_quants::BlockQ8_0>());
    assert!(std::mem::size_of::<BlockQ2KRaw>() == std::mem::size_of::<candle_core::quantized::k_quants::BlockQ2K>());
    assert!(std::mem::size_of::<BlockQ4KRaw>() == std::mem::size_of::<candle_core::quantized::k_quants::BlockQ4K>());
    assert!(std::mem::size_of::<BlockQ6KRaw>() == std::mem::size_of::<candle_core::quantized::k_quants::BlockQ6K>());
    assert!(std::mem::size_of::<BlockQ5KRaw>() == std::mem::size_of::<candle_core::quantized::k_quants::BlockQ5K>());
};

/// Unpack all 8 `(scale, min)` 6-bit pairs of a Q4_K/Q5_K block branchlessly.
#[inline(always)]
fn q4k_scales_mins(s: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let sc = [
        s[0] & 63,
        s[1] & 63,
        s[2] & 63,
        s[3] & 63,
        (s[8] & 0xF) | ((s[0] >> 6) << 4),
        (s[9] & 0xF) | ((s[1] >> 6) << 4),
        (s[10] & 0xF) | ((s[2] >> 6) << 4),
        (s[11] & 0xF) | ((s[3] >> 6) << 4),
    ];
    let mn = [
        s[4] & 63,
        s[5] & 63,
        s[6] & 63,
        s[7] & 63,
        (s[8] >> 4) | ((s[4] >> 6) << 4),
        (s[9] >> 4) | ((s[5] >> 6) << 4),
        (s[10] >> 4) | ((s[6] >> 6) << 4),
        (s[11] >> 4) | ((s[7] >> 6) << 4),
    ];
    (sc, mn)
}

/// Decode scale pair `j` (0..8) of a Q4_K block's 12 packed scale bytes
/// (candle `get_scale_min_k4`): `(d, m)` with 6 bits each.
fn q4k_scale_min(scales: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        let d = scales[j] & 63;
        let m = scales[j + 4] & 63;
        (d, m)
    } else {
        let d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) const AVX512_VNNI_MIN_K: usize = 512;
#[cfg(target_arch = "x86_64")]
pub(crate) const AVX512_VNNI_MIN_N: usize = 512;

/// Whether `try_matmul_fused` routes an `Avx512Vnni` host to Q8_0-activation
/// `vpdpbusd` kernels instead of exact F32 AVX-512.
///
/// The gate depends solely on weight shape `(k, n)` — never on `m` — so every
/// matrix produces bit-identical results across `m == 1` decode, batched
/// decode, speculative verify, chunked prefill, `kv_truncate`, and full
/// prefill (mixing Q8_0 and F32 activations across `m` breaks chunked/single
/// prefill and KV-truncation parity). Narrow projections (`n < 512`, e.g. MoE
/// routers and LoRA down-projections) and short contractions (`k < 512`) stay
/// on exact F32 AVX-512 where `O(m·k)` activation quantization is not
/// amortized and routing precision matters.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx512_vnni_prefers_vnni(k: usize, n: usize) -> bool {
    k >= AVX512_VNNI_MIN_K && n >= AVX512_VNNI_MIN_N
}

/// Try the fused SIMD matmul for `dtype` on this CPU's SIMD ISA.  Returns
/// `Ok(true)` when a kernel ran and `dst` was fully written, `Ok(false)` when
/// `dtype` has no fused kernel here (the caller keeps its generic fallback).
///
/// `block_bytes` must hold `n · k/BLOCK_ELEMS` raw blocks in GGUF byte
/// order; `lhs`/`dst` are `m×k` / `m×n` f32 row-major.
pub fn try_matmul_fused(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    use crate::simd::SimdLevel;
    #[cfg(target_arch = "x86_64")]
    {
        // Explicit process-wide diagnostic override, including callers from
        // other architectures. Production model qualification does not set it.
        static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if crate::simd::avx2_fma_available() && *WIDE.get_or_init(||
            std::env::var("JOSHUA_CPU_DOT_F64").is_ok_and(|v| v == "1")) {
            if dtype == GgmlDType::Q8_0 {
                return try_fused::<BlockQ8_0Raw, QK8_0>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q8_0_f64);
            }
            if dtype == GgmlDType::Q2K && n == 24 && k == 20480 {
                return try_fused::<BlockQ2KRaw, QK_K>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_hc_f64);
            }
        }
    }
    match crate::simd::simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512Vnni => {
            (avx512_vnni_prefers_vnni(k, n)
                && try_matmul_fused_avx512_vnni(dtype, (m, k, n), lhs, block_bytes, dst, parallel))
                || try_matmul_fused_avx512(dtype, (m, k, n), lhs, block_bytes, dst, parallel)
        }
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => try_matmul_fused_avx512(dtype, (m, k, n), lhs, block_bytes, dst, parallel),
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => try_matmul_fused_avx2(dtype, (m, k, n), lhs, block_bytes, dst, parallel),
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Sme => try_matmul_fused_sme(dtype, (m, k, n), lhs, block_bytes, dst, parallel),
        #[cfg(target_arch = "aarch64")]
        SimdLevel::NeonI8mm => try_matmul_fused_neon_i8mm(dtype, (m, k, n), lhs, block_bytes, dst, parallel),
        #[cfg(target_arch = "aarch64")]
        SimdLevel::NeonDotProd => try_matmul_fused_neon_dotprod(dtype, (m, k, n), lhs, block_bytes, dst, parallel),
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => try_matmul_fused_neon(dtype, (m, k, n), lhs, block_bytes, dst, parallel),
        _ => false,
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn try_matmul_dense_f64(
    dtype: GgmlDType,
    dims: (usize, usize, usize),
    lhs: &[f32],
    bytes: &[u8],
    dst: &mut [f32],
) -> bool {
    if !crate::simd::avx2_fma_available() {
        return false;
    }
    let (m, k, n) = dims;
    match dtype {
        GgmlDType::Q8_0 => {
            try_fused::<BlockQ8_0Raw, QK8_0>(m, k, n, lhs, bytes, dst, true, fused_row_q8_0_f64)
        }
        GgmlDType::Q2K => {
            try_fused::<BlockQ2KRaw, QK_K>(m, k, n, lhs, bytes, dst, true, fused_row_hc_f64)
        }
        GgmlDType::Q4K => try_matmul_q4_f64(dims, lhs, bytes, dst),
        _ => false,
    }
}
#[cfg(target_arch = "x86_64")]
pub(crate) fn grouped_q8_f64(
    groups: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    bytes: &[u8],
    dst: &mut [f32],
) -> bool {
    if !crate::simd::avx2_fma_available()
        || groups == 0
        || k == 0
        || k % 32 != 0
        || n == 0
        || n % groups != 0
        || dst.is_empty()
        || dst.len() % n != 0
        || groups.checked_mul(k).and_then(|v| v.checked_mul(dst.len() / n)) != Some(lhs.len())
    {
        return false;
    }
    let bpr = k / 32;
    if n.checked_mul(bpr)
        .and_then(|v| v.checked_mul(std::mem::size_of::<BlockQ8_0Raw>()))
        != Some(bytes.len())
    {
        return false;
    }
    // Q8_0Raw has byte alignment. Storage is owned by the immutable QTensor
    // for this whole call, and each worker writes disjoint output rows.
    let blocks =
        unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const BlockQ8_0Raw, n * bpr) };
    let dst_rows=dst.len()/n;
    let output = crate::simd::DstPtr::new(dst);
    let rank = n / groups;
    crate::simd::for_each_row_chunks(n, |rows| {
        for row in rows {
            let g = row / rank;
            // Keep four independent temporal rows in registers, with the
            // original four-lane K streams. Inputs stay in [seq,groups,k]
            // order; only the selected diagonal outputs are written.
            for t in (0..dst_rows).step_by(4) {
                let count=(dst_rows-t).min(4);
                let x=&lhs[(t*groups+g)*k..];
                unsafe {
                    let out=output.offset(t*n);
                    fused_row_q8_0_f64_strided(count,k,n,x,groups*k,blocks,bpr,row,&out);
                }
            }
        }
    });
    true
}

/// Wide dot for a dense Q4_K tensor, retaining compact read-only blocks.
#[cfg(target_arch = "x86_64")]
pub(crate) fn try_matmul_q4_f64(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    bytes: &[u8],
    dst: &mut [f32],
) -> bool {
    if !crate::simd::simd_level().is_avx512() {
        return false;
    }
    try_fused::<BlockQ4KRaw, QK_K>(m, k, n, lhs, bytes, dst, true, fused_row_q4k_f64)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
unsafe fn fused_row_q4k_f64(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ4KRaw],
    bpr: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_pd(); 4];
    let mask = _mm256_set1_epi8(15);
    for (bi, b) in blocks[row * bpr..(row + 1) * bpr].iter().enumerate() {
        let d = f16::from_le_bytes(b.d).to_f32();
        let dm = f16::from_le_bytes(b.dmin).to_f32();
        for c in 0..4 {
            let q = _mm256_loadu_si256(b.qs.as_ptr().add(32 * c) as *const __m256i);
            let halves = [
                _mm256_and_si256(q, mask),
                _mm256_and_si256(_mm256_srli_epi16(q, 4), mask),
            ];
            for (r, bytes) in halves.into_iter().enumerate() {
                let (sc, mn) = q4k_scale_min(&b.scales, 2 * c + r);
                for h in 0..2 {
                    let raw = if h == 0 {
                        _mm256_castsi256_si128(bytes)
                    } else {
                        _mm256_extracti128_si256(bytes, 1)
                    };
                    let w = _mm512_fmsub_ps(
                        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(raw)),
                        _mm512_set1_ps(d * sc as f32),
                        _mm512_set1_ps(dm * mn as f32),
                    );
                    let lo = _mm512_cvtps_pd(_mm512_castps512_ps256(w));
                    let hi =
                        _mm512_cvtps_pd(_mm512_castps512_ps256(_mm512_shuffle_f32x4(w, w, 0xee)));
                    let off = bi * 256 + c * 64 + r * 32 + h * 16;
                    for i in 0..m {
                        let x = lhs.as_ptr().add(i * k + off);
                        acc[i] = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x)), lo, acc[i]);
                        acc[i] =
                            _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x.add(8))), hi, acc[i]);
                    }
                }
            }
        }
    }
    for i in 0..m {
        let mut lanes = [0f64; 8];
        _mm512_storeu_pd(lanes.as_mut_ptr(), acc[i]);
        dst.write(i * n + row, lanes.iter().sum::<f64>() as f32);
    }
}

// Diagnostic wide accumulation over compact, borrowed weights. No f64
// weight copy: only the four activation rows and register accumulators widen.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_row_q8_0_f64(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ8_0Raw],
    bpr: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    fused_row_q8_0_f64_strided(m,k,n,lhs,k,blocks,bpr,row,dst)
}

// Same arithmetic for dense and selected-group projections; the latter's
// consecutive temporal rows are separated by groups*K activation elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_row_q8_0_f64_strided(
    m: usize, _k: usize, n: usize, lhs: &[f32], row_stride: usize,
    blocks: &[BlockQ8_0Raw], bpr: usize, row: usize, dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_pd(); 4];
    for (bi, b) in blocks[row * bpr..(row + 1) * bpr].iter().enumerate() {
        let scale = _mm_set1_ps(f16::from_le_bytes(b.d).to_f32());
        for off in (0..32).step_by(4) {
            let bytes = std::ptr::read_unaligned(b.qs.as_ptr().add(off) as *const i32);
            let w = _mm256_cvtps_pd(_mm_mul_ps(
                _mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(bytes))),
                scale,
            ));
            for i in 0..m {
                let x = _mm256_cvtps_pd(_mm_loadu_ps(lhs.as_ptr().add(i * row_stride + bi * 32 + off)));
                acc[i] = _mm256_fmadd_pd(x, w, acc[i]);
            }
        }
    }
    for i in 0..m {
        let mut lanes = [0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), acc[i]);
        dst.write(i * n + row, lanes.iter().sum::<f64>() as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fused_row_hc_f64(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ2KRaw],
    bpr: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    for input in 0..m {
        let x = &lhs[input * k..(input + 1) * k];
        let mut sums = [0f64; 8];
        for (bi, b) in blocks[row * bpr..(row + 1) * bpr].iter().enumerate() {
            let d = f16::from_le_bytes(b.d).to_f32();
            let dm = f16::from_le_bytes(b.dmin).to_f32();
            for sub in 0..8 {
                let hh = sub / 4;
                let shift = 2 * (sub % 4);
                for lane in 0..32 {
                    let sc = b.scales[8 * hh + 2 * (sub % 4) + lane / 16];
                    let q = (b.qs[32 * hh + lane] >> shift) & 3;
                    let w = (d * (sc & 15) as f32) * q as f32 - dm * (sc >> 4) as f32;
                    let v = x[bi * 256 + sub * 32 + lane] as f64;
                    sums[lane % 8] = v.mul_add(w as f64, sums[lane % 8]);
                }
            }
        }
        dst.write(input * n + row, sums.iter().sum::<f64>() as f32);
    }
}

/// x86_64 (AVX-512) fused dispatch — see [`try_matmul_fused`].
#[cfg(target_arch = "x86_64")]
pub fn try_matmul_fused_avx512(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    if !crate::simd::avx512_available() {
        return false;
    }
    if m >= crate::simd::TILED_GEMM_MIN_M && n >= crate::simd::TILED_GEMM_MIN_N {
        if try_tiled_avx512(dtype, (m, k, n), lhs, block_bytes, dst, parallel) {
            return true;
        }
    }
    match dtype {
        GgmlDType::Q8_0 => try_fused_avx512::<BlockQ8_0Raw, QK8_0>(
            m,
            k,
            n,
            lhs,
            block_bytes,
            dst,
            parallel,
            fused_decode_q8_0_avx512,
            fused_chunk_q8_0_avx512,
        ),
        GgmlDType::Q2K => try_fused_avx512::<BlockQ2KRaw, QK_K>(
            m,
            k,
            n,
            lhs,
            block_bytes,
            dst,
            parallel,
            fused_decode_q2k_avx512,
            fused_chunk_q2k_avx512,
        ),
        GgmlDType::Q4K => try_fused_avx512::<BlockQ4KRaw, QK_K>(
            m,
            k,
            n,
            lhs,
            block_bytes,
            dst,
            parallel,
            fused_decode_q4k_avx512,
            fused_chunk_q4k_avx512,
        ),
        GgmlDType::Q6K => try_fused_avx512::<BlockQ6KRaw, QK_K>(
            m,
            k,
            n,
            lhs,
            block_bytes,
            dst,
            parallel,
            fused_decode_q6k_avx512,
            fused_chunk_q6k_avx512,
        ),
        GgmlDType::Q5K => try_fused_avx512::<BlockQ5KRaw, QK_K>(
            m,
            k,
            n,
            lhs,
            block_bytes,
            dst,
            parallel,
            fused_decode_q5k_avx512,
            fused_chunk_q5k_avx512,
        ),
        _ => false,
    }
}

/// Prefill path on AVX-512: dequantize each block once into an L1-resident
/// `[K_PANEL, 32]` column panel via AVX-512 intrinsics and run the `12×32`
/// outer-product FMA microkernel across all `m` activation rows.
#[cfg(target_arch = "x86_64")]
fn try_tiled_avx512(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    macro_rules! dispatch_tiled {
        ($B:ty, $QK:expr, $deq_fn:ident) => {{
            let block_size = std::mem::size_of::<$B>();
            if !block_bytes.len().is_multiple_of(block_size) || k < $QK || !k.is_multiple_of($QK) {
                return false;
            }
            let bpr = k / $QK;
            if block_bytes.len() / block_size != n * bpr {
                return false;
            }
            // SAFETY: packed byte-aligned block layout, immutable borrowed storage.
            let blocks: &[$B] = unsafe {
                std::slice::from_raw_parts(block_bytes.as_ptr() as *const $B, n * bpr)
            };
            let k_step = (crate::simd::TILED_GEMM_K_PANEL / $QK) * $QK;
            crate::simd::try_tiled_gemm_for(
                crate::simd::SimdLevel::Avx512,
                (m, k, n),
                k_step,
                lhs,
                dst,
                parallel,
                |row, k0, out| {
                    let b0 = row * bpr + k0 / $QK;
                    let nb = out.len() / $QK;
                    // SAFETY: `avx512_available()` checked by caller; `out.len() == nb * $QK`.
                    unsafe { $deq_fn(&blocks[b0..b0 + nb], out) };
                },
            )
        }};
    }
    match dtype {
        GgmlDType::Q4K => dispatch_tiled!(BlockQ4KRaw, QK_K, dequant_q4k_blocks_avx512),
        GgmlDType::Q5K => dispatch_tiled!(BlockQ5KRaw, QK_K, dequant_q5k_blocks_avx512),
        GgmlDType::Q6K => dispatch_tiled!(BlockQ6KRaw, QK_K, dequant_q6k_blocks_avx512),
        GgmlDType::Q2K => dispatch_tiled!(BlockQ2KRaw, QK_K, dequant_q2k_blocks_avx512),
        GgmlDType::Q8_0 => dispatch_tiled!(BlockQ8_0Raw, QK8_0, dequant_q8_0_blocks_avx512),
        _ => false,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
unsafe fn dequant_q4k_blocks_avx512(blocks: &[BlockQ4KRaw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    for (bi, block) in blocks.iter().enumerate() {
        let d = crate::simd::f16_to_f32_f16c(block.d);
        let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
        let (sc, mn) = q4k_scales_mins(&block.scales);
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for c in 0..4usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(x, mf);
            let hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mf);
            let d0 = _mm512_set1_ps(d * sc[2 * c] as f32);
            let m0 = _mm512_set1_ps(dmin * mn[2 * c] as f32);
            _mm512_storeu_ps(
                dst.add(64 * c),
                _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(lo))), d0, m0),
            );
            _mm512_storeu_ps(
                dst.add(64 * c + 16),
                _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(lo, 1))), d0, m0),
            );
            let d1 = _mm512_set1_ps(d * sc[2 * c + 1] as f32);
            let m1 = _mm512_set1_ps(dmin * mn[2 * c + 1] as f32);
            _mm512_storeu_ps(
                dst.add(64 * c + 32),
                _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(hi))), d1, m1),
            );
            _mm512_storeu_ps(
                dst.add(64 * c + 48),
                _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(hi, 1))), d1, m1),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
unsafe fn dequant_q5k_blocks_avx512(blocks: &[BlockQ5KRaw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let one = _mm256_set1_epi8(1);
    for (bi, block) in blocks.iter().enumerate() {
        let d = crate::simd::f16_to_f32_f16c(block.d);
        let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
        let (sc, mn) = q4k_scales_mins(&block.scales);
        let mut qh = _mm256_loadu_si256(block.qh.as_ptr() as *const __m256i);
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for c in 0..4usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
            for r in 0..2usize {
                let nib = if r == 0 {
                    _mm256_and_si256(x, mf)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(x, 4), mf)
                };
                let xv = _mm256_or_si256(nib, _mm256_slli_epi16(_mm256_and_si256(qh, one), 4));
                qh = _mm256_srli_epi16(qh, 1);
                let d1 = _mm512_set1_ps(d * sc[2 * c + r] as f32);
                let m1 = _mm512_set1_ps(dmin * mn[2 * c + r] as f32);
                let q0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(xv)));
                let q1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(xv, 1)));
                // Separate mul + sub matches candle's BlockQ5K::to_float bit-for-bit.
                _mm512_storeu_ps(dst.add(64 * c + 32 * r), _mm512_sub_ps(_mm512_mul_ps(d1, q0), m1));
                _mm512_storeu_ps(dst.add(64 * c + 32 * r + 16), _mm512_sub_ps(_mm512_mul_ps(d1, q1), m1));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
unsafe fn dequant_q6k_blocks_avx512(blocks: &[BlockQ6KRaw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let bias8 = _mm256_set1_epi8(32);
    for (bi, block) in blocks.iter().enumerate() {
        let d = crate::simd::f16_to_f32_f16c(block.d);
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for sg in 0..2usize {
            let ql0 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64 + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(block.qh.as_ptr().add(sg * 32) as *const __m256i);
            let qv = [
                _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4)),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4),
                    ),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4),
                    ),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4),
                    ),
                    bias8,
                ),
            ];
            for (j, &q) in qv.iter().enumerate() {
                let s0 = _mm512_set1_ps(d * block.scales[sg * 8 + 2 * j] as f32);
                let s1 = _mm512_set1_ps(d * block.scales[sg * 8 + 2 * j + 1] as f32);
                let w0 = _mm512_mul_ps(s0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q))));
                let w1 = _mm512_mul_ps(s1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q, 1))));
                let base = sg * 128 + 32 * j;
                _mm512_storeu_ps(dst.add(base), w0);
                _mm512_storeu_ps(dst.add(base + 16), w1);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
unsafe fn dequant_q2k_blocks_avx512(blocks: &[BlockQ2KRaw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    for (bi, block) in blocks.iter().enumerate() {
        let d = crate::simd::f16_to_f32_f16c(block.d);
        let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for sg in 0..2usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(sg * 32) as *const __m256i);
            let xf = [
                _mm256_and_si256(x, m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 2), m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 4), m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 6), m3),
            ];
            for j in 0..8usize {
                let sc = block.scales[sg * 8 + j];
                let bytes = if j % 2 == 0 {
                    _mm256_castsi256_si128(xf[j / 2])
                } else {
                    _mm256_extracti128_si256(xf[j / 2], 1)
                };
                let w = _mm512_fmsub_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)),
                    _mm512_set1_ps(d * (sc & 0xF) as f32),
                    _mm512_set1_ps(dmin * (sc >> 4) as f32),
                );
                _mm512_storeu_ps(dst.add(sg * 128 + 16 * j), w);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
unsafe fn dequant_q8_0_blocks_avx512(blocks: &[BlockQ8_0Raw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    for (bi, block) in blocks.iter().enumerate() {
        let d = _mm512_set1_ps(crate::simd::f16_to_f32_f16c(block.d));
        let lo = _mm_loadu_si128(block.qs.as_ptr() as *const __m128i);
        let hi = _mm_loadu_si128(block.qs.as_ptr().add(16) as *const __m128i);
        let dst = out.as_mut_ptr().add(bi * QK8_0);
        _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), d));
        _mm512_storeu_ps(dst.add(16), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), d));
    }
}

/// Dedicated `m == 1` decode chunk-kernel signature on AVX-512.
/// Kept in its own `#[inline(never)]` function so LLVM emits a minimal,
/// zero-spill stack frame separate from the 8-accumulator prefill loop.
#[cfg(target_arch = "x86_64")]
type DecodeKernelAvx512<B> = unsafe fn(
    lhs: &[f32],
    blocks: &[B],
    blocks_per_row: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
);

/// Multi-row (`2 <= m <= 8`) chunk-kernel signature on AVX-512.
#[cfg(target_arch = "x86_64")]
type ChunkKernelAvx512<B> = unsafe fn(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[B],
    blocks_per_row: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
);

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn try_fused_avx512<B: Sync, const BLOCK_ELEMS: usize>(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
    decode_kernel: DecodeKernelAvx512<B>,
    chunk_kernel: ChunkKernelAvx512<B>,
) -> bool {
    let block_size = std::mem::size_of::<B>();
    if !block_bytes.len().is_multiple_of(block_size) {
        return false;
    }
    let blocks_per_row = k / BLOCK_ELEMS;
    if blocks_per_row == 0 {
        return false;
    }
    let blocks: &[B] = unsafe {
        std::slice::from_raw_parts(
            block_bytes.as_ptr() as *const B,
            block_bytes.len() / block_size,
        )
    };
    let dst_ptr = crate::simd::DstPtr::new(dst);
    let worker = |rows: std::ops::Range<usize>| {
        if m == 1 {
            // SAFETY: caller verified `avx512_available()` and disjoint `rows`.
            unsafe { decode_kernel(lhs, blocks, blocks_per_row, rows, &dst_ptr) };
            return;
        }
        // Keep the live 8-row activation tile inside private L2 cache
        // (160 KiB at k=5120, 557 KiB at k=17408), matching the 8-accumulator
        // AVX-512 register tile without spilling zmm registers.
        const TILE: usize = 8;
        for m0 in (0..m).step_by(TILE) {
            let mc = (m - m0).min(TILE);
            let input = &lhs[m0 * k..(m0 + mc) * k];
            let output = unsafe { dst_ptr.offset(m0 * n) };
            // SAFETY: caller verified `avx512_available()` and disjoint `rows`.
            unsafe { chunk_kernel(mc, k, n, input, blocks, blocks_per_row, rows.clone(), &output) };
        }
    };
    if parallel {
        crate::simd::for_each_row_chunks(n, worker);
    } else {
        worker(0..n);
    }
    true
}

/// x86_64 (AVX2/FMA) fused dispatch — see [`try_matmul_fused`].
#[cfg(target_arch = "x86_64")]
pub fn try_matmul_fused_avx2(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    if !crate::simd::avx2_fma_available() {
        return false;
    }
    if m >= crate::simd::TILED_GEMM_MIN_M && n >= crate::simd::TILED_GEMM_MIN_N {
        if try_tiled_avx2(dtype, (m, k, n), lhs, block_bytes, dst, parallel) {
            return true;
        }
    }
    match dtype {
        GgmlDType::Q8_0 => try_fused::<BlockQ8_0Raw, QK8_0>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q8_0),
        GgmlDType::Q2K => try_fused::<BlockQ2KRaw, QK_K>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q2k),
        GgmlDType::Q4K => try_fused::<BlockQ4KRaw, QK_K>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q4k),
        GgmlDType::Q6K => try_fused::<BlockQ6KRaw, QK_K>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q6k),
        GgmlDType::Q5K => try_fused::<BlockQ5KRaw, QK_K>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q5k),
        _ => false,
    }
}

/// Prefill path on AVX2: dequantize each block once into an L1-resident
/// `[K_PANEL, 16]` column panel via AVX2 intrinsics and run the `4×16`
/// outer-product FMA microkernel across all `m` activation rows.
#[cfg(target_arch = "x86_64")]
fn try_tiled_avx2(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    macro_rules! dispatch_tiled {
        ($B:ty, $QK:expr, $deq_fn:ident) => {{
            let block_size = std::mem::size_of::<$B>();
            if !block_bytes.len().is_multiple_of(block_size) || k < $QK || !k.is_multiple_of($QK) {
                return false;
            }
            let bpr = k / $QK;
            if block_bytes.len() / block_size != n * bpr {
                return false;
            }
            let blocks: &[$B] = unsafe {
                std::slice::from_raw_parts(block_bytes.as_ptr() as *const $B, n * bpr)
            };
            let k_step = (crate::simd::TILED_GEMM_K_PANEL / $QK) * $QK;
            crate::simd::try_tiled_gemm_for(
                crate::simd::SimdLevel::Avx2,
                (m, k, n),
                k_step,
                lhs,
                dst,
                parallel,
                |row, k0, out| {
                    let b0 = row * bpr + k0 / $QK;
                    let nb = out.len() / $QK;
                    unsafe { $deq_fn(&blocks[b0..b0 + nb], out) };
                },
            )
        }};
    }
    match dtype {
        GgmlDType::Q4K => dispatch_tiled!(BlockQ4KRaw, QK_K, dequant_q4k_blocks_avx2),
        GgmlDType::Q6K => dispatch_tiled!(BlockQ6KRaw, QK_K, dequant_q6k_blocks_avx2),
        GgmlDType::Q5K => dispatch_tiled!(BlockQ5KRaw, QK_K, dequant_q5k_blocks_avx2),
        GgmlDType::Q2K => dispatch_tiled!(BlockQ2KRaw, QK_K, dequant_q2k_blocks_avx2),
        GgmlDType::Q8_0 => dispatch_tiled!(BlockQ8_0Raw, QK8_0, dequant_q8_0_blocks_avx2),
        _ => false,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_q4k_blocks_avx2(blocks: &[BlockQ4KRaw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    for (bi, block) in blocks.iter().enumerate() {
        let d = f16::from_le_bytes(block.d).to_f32();
        let dmin = f16::from_le_bytes(block.dmin).to_f32();
        let (sc, mn) = q4k_scales_mins(&block.scales);
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for c in 0..4usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
            let halves = [
                _mm256_and_si256(x, mf),
                _mm256_and_si256(_mm256_srli_epi16(x, 4), mf),
            ];
            for (r, xv) in halves.into_iter().enumerate() {
                let d1 = _mm256_set1_ps(d * sc[2 * c + r] as f32);
                let m1 = _mm256_set1_ps(dmin * mn[2 * c + r] as f32);
                let lo = _mm256_castsi256_si128(xv);
                let hi = _mm256_extracti128_si256(xv, 1);
                let p = dst.add(64 * c + 32 * r);
                _mm256_storeu_ps(p, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), d1, m1));
                _mm256_storeu_ps(p.add(8), _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), d1, m1));
                _mm256_storeu_ps(p.add(16), _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), d1, m1));
                _mm256_storeu_ps(p.add(24), _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), d1, m1));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_q6k_blocks_avx2(blocks: &[BlockQ6KRaw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let bias8 = _mm256_set1_epi8(32);
    for (bi, block) in blocks.iter().enumerate() {
        let d = f16::from_le_bytes(block.d).to_f32();
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for sg in 0..2usize {
            let ql0 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64 + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(block.qh.as_ptr().add(sg * 32) as *const __m256i);
            let qv = [
                _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4)),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4),
                    ),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4),
                    ),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4),
                    ),
                    bias8,
                ),
            ];
            for (j, &q) in qv.iter().enumerate() {
                let s0 = _mm256_set1_ps(d * block.scales[sg * 8 + 2 * j] as f32);
                let s1 = _mm256_set1_ps(d * block.scales[sg * 8 + 2 * j + 1] as f32);
                let lo = _mm256_castsi256_si128(q);
                let hi = _mm256_extracti128_si256(q, 1);
                let p = dst.add(sg * 128 + 32 * j);
                _mm256_storeu_ps(p, _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
                _mm256_storeu_ps(p.add(8), _mm256_mul_ps(s0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
                _mm256_storeu_ps(p.add(16), _mm256_mul_ps(s1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
                _mm256_storeu_ps(p.add(24), _mm256_mul_ps(s1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_q5k_blocks_avx2(blocks: &[BlockQ5KRaw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let one = _mm256_set1_epi8(1);
    for (bi, block) in blocks.iter().enumerate() {
        let d = f16::from_le_bytes(block.d).to_f32();
        let dmin = f16::from_le_bytes(block.dmin).to_f32();
        let (sc, mn) = q4k_scales_mins(&block.scales);
        let mut qh = _mm256_loadu_si256(block.qh.as_ptr() as *const __m256i);
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for c in 0..4usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
            for r in 0..2usize {
                let nib = if r == 0 {
                    _mm256_and_si256(x, mf)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(x, 4), mf)
                };
                let xv = _mm256_or_si256(nib, _mm256_slli_epi16(_mm256_and_si256(qh, one), 4));
                qh = _mm256_srli_epi16(qh, 1);
                let d1 = _mm256_set1_ps(d * sc[2 * c + r] as f32);
                let m1 = _mm256_set1_ps(dmin * mn[2 * c + r] as f32);
                let lo = _mm256_castsi256_si128(xv);
                let hi = _mm256_extracti128_si256(xv, 1);
                let p = dst.add(64 * c + 32 * r);
                _mm256_storeu_ps(p, _mm256_sub_ps(_mm256_mul_ps(d1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo))), m1));
                _mm256_storeu_ps(p.add(8), _mm256_sub_ps(_mm256_mul_ps(d1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)))), m1));
                _mm256_storeu_ps(p.add(16), _mm256_sub_ps(_mm256_mul_ps(d1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi))), m1));
                _mm256_storeu_ps(p.add(24), _mm256_sub_ps(_mm256_mul_ps(d1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)))), m1));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_q2k_blocks_avx2(blocks: &[BlockQ2KRaw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    for (bi, block) in blocks.iter().enumerate() {
        let d = f16::from_le_bytes(block.d).to_f32();
        let dmin = f16::from_le_bytes(block.dmin).to_f32();
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for sg in 0..2usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(sg * 32) as *const __m256i);
            let xf = [
                _mm256_and_si256(x, m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 2), m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 4), m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 6), m3),
            ];
            for j in 0..8usize {
                let sc = block.scales[sg * 8 + j];
                let d1 = _mm256_set1_ps(d * (sc & 0xF) as f32);
                let m1 = _mm256_set1_ps(dmin * (sc >> 4) as f32);
                let bytes = if j % 2 == 0 {
                    _mm256_castsi256_si128(xf[j / 2])
                } else {
                    _mm256_extracti128_si256(xf[j / 2], 1)
                };
                let p = dst.add(sg * 128 + 16 * j);
                _mm256_storeu_ps(p, _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)), d1, m1));
                _mm256_storeu_ps(p.add(8), _mm256_fmsub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8))), d1, m1));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dequant_q8_0_blocks_avx2(blocks: &[BlockQ8_0Raw], out: &mut [f32]) {
    use std::arch::x86_64::*;
    for (bi, block) in blocks.iter().enumerate() {
        let d4 = _mm256_set1_ps(f16::from_le_bytes(block.d).to_f32());
        let lo = _mm_loadu_si128(block.qs.as_ptr() as *const __m128i);
        let hi = _mm_loadu_si128(block.qs.as_ptr().add(16) as *const __m128i);
        let p = out.as_mut_ptr().add(bi * QK8_0);
        _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d4));
        _mm256_storeu_ps(p.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), d4));
        _mm256_storeu_ps(p.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d4));
        _mm256_storeu_ps(p.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), d4));
    }
}

/// aarch64 (NEON) fused dispatch — see [`try_matmul_fused`].
#[cfg(target_arch = "aarch64")]
pub fn try_matmul_fused_neon(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    if !crate::simd::neon_available() {
        return false;
    }
    if m >= crate::simd::TILED_GEMM_MIN_M && n >= crate::simd::TILED_GEMM_MIN_N {
        if try_tiled_neon(dtype, (m, k, n), lhs, block_bytes, dst, parallel) {
            return true;
        }
    }
    match dtype {
        GgmlDType::Q8_0 => try_fused::<BlockQ8_0Raw, QK8_0>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q8_0_neon),
        GgmlDType::Q2K => try_fused::<BlockQ2KRaw, QK_K>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q2k_neon),
        GgmlDType::Q4K => try_fused::<BlockQ4KRaw, QK_K>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q4k_neon),
        GgmlDType::Q5K => try_fused::<BlockQ5KRaw, QK_K>(m, k, n, lhs, block_bytes, dst, parallel, fused_row_q5k_neon),
        _ => false,
    }
}

/// Prefill path on AArch64 NEON: dequantize each block once into an L1-resident
/// `[K_PANEL, 16]` column panel via NEON intrinsics and run the `4×16`
/// outer-product FMA microkernel across all `m` activation rows.
#[cfg(target_arch = "aarch64")]
fn try_tiled_neon(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    macro_rules! dispatch_tiled {
        ($B:ty, $QK:expr, $deq_fn:ident) => {{
            let block_size = std::mem::size_of::<$B>();
            if !block_bytes.len().is_multiple_of(block_size) || k < $QK || !k.is_multiple_of($QK) {
                return false;
            }
            let bpr = k / $QK;
            if block_bytes.len() / block_size != n * bpr {
                return false;
            }
            let blocks: &[$B] = unsafe {
                std::slice::from_raw_parts(block_bytes.as_ptr() as *const $B, n * bpr)
            };
            let k_step = (crate::simd::TILED_GEMM_K_PANEL / $QK) * $QK;
            crate::simd::try_tiled_gemm_for(
                crate::simd::SimdLevel::Neon,
                (m, k, n),
                k_step,
                lhs,
                dst,
                parallel,
                |row, k0, out| {
                    let b0 = row * bpr + k0 / $QK;
                    let nb = out.len() / $QK;
                    unsafe { $deq_fn(&blocks[b0..b0 + nb], out) };
                },
            )
        }};
    }
    match dtype {
        GgmlDType::Q4K => dispatch_tiled!(BlockQ4KRaw, QK_K, dequant_q4k_blocks_neon),
        GgmlDType::Q5K => dispatch_tiled!(BlockQ5KRaw, QK_K, dequant_q5k_blocks_neon),
        GgmlDType::Q6K => dispatch_tiled!(BlockQ6KRaw, QK_K, dequant_q6k_blocks_neon),
        GgmlDType::Q2K => dispatch_tiled!(BlockQ2KRaw, QK_K, dequant_q2k_blocks_neon),
        GgmlDType::Q8_0 => dispatch_tiled!(BlockQ8_0Raw, QK8_0, dequant_q8_0_blocks_neon),
        _ => false,
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dequant_q4k_blocks_neon(blocks: &[BlockQ4KRaw], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let mf = vdupq_n_u8(0x0F);
    for (bi, block) in blocks.iter().enumerate() {
        let d = f16::from_le_bytes(block.d).to_f32();
        let dmin = f16::from_le_bytes(block.dmin).to_f32();
        let (sc, mn) = q4k_scales_mins(&block.scales);
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for c in 0..4usize {
            let x0 = vld1q_u8(block.qs.as_ptr().add(c * 32));
            let x1 = vld1q_u8(block.qs.as_ptr().add(c * 32 + 16));
            let lo0 = vandq_u8(x0, mf);
            let lo1 = vandq_u8(x1, mf);
            let hi0 = vshrq_n_u8(x0, 4);
            let hi1 = vshrq_n_u8(x1, 4);
            for (r, (b0, b1)) in [(lo0, lo1), (hi0, hi1)].into_iter().enumerate() {
                let d1 = d * sc[2 * c + r] as f32;
                let neg_m1 = vdupq_n_f32(-(dmin * mn[2 * c + r] as f32));
                let p = dst.add(64 * c + 32 * r);
                for (h, bv) in [b0, b1].into_iter().enumerate() {
                    let lo16 = vmovl_u8(vget_low_u8(bv));
                    let hi16 = vmovl_u8(vget_high_u8(bv));
                    vst1q_f32(p.add(h * 16), vmlaq_n_f32(neg_m1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), d1));
                    vst1q_f32(p.add(h * 16 + 4), vmlaq_n_f32(neg_m1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), d1));
                    vst1q_f32(p.add(h * 16 + 8), vmlaq_n_f32(neg_m1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), d1));
                    vst1q_f32(p.add(h * 16 + 12), vmlaq_n_f32(neg_m1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), d1));
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dequant_q5k_blocks_neon(blocks: &[BlockQ5KRaw], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let mf = vdupq_n_u8(0x0F);
    let one = vdupq_n_u8(1);
    for (bi, block) in blocks.iter().enumerate() {
        let d = f16::from_le_bytes(block.d).to_f32();
        let dmin = f16::from_le_bytes(block.dmin).to_f32();
        let (sc, mn) = q4k_scales_mins(&block.scales);
        let mut qh0 = vld1q_u8(block.qh.as_ptr());
        let mut qh1 = vld1q_u8(block.qh.as_ptr().add(16));
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for c in 0..4usize {
            let x0 = vld1q_u8(block.qs.as_ptr().add(c * 32));
            let x1 = vld1q_u8(block.qs.as_ptr().add(c * 32 + 16));
            for r in 0..2usize {
                let (n0, n1) = if r == 0 {
                    (vandq_u8(x0, mf), vandq_u8(x1, mf))
                } else {
                    (vshrq_n_u8(x0, 4), vshrq_n_u8(x1, 4))
                };
                let b0 = vorrq_u8(n0, vshlq_n_u8(vandq_u8(qh0, one), 4));
                let b1 = vorrq_u8(n1, vshlq_n_u8(vandq_u8(qh1, one), 4));
                qh0 = vshrq_n_u8(qh0, 1);
                qh1 = vshrq_n_u8(qh1, 1);
                let d1 = d * sc[2 * c + r] as f32;
                let m1 = vdupq_n_f32(dmin * mn[2 * c + r] as f32);
                let p = dst.add(64 * c + 32 * r);
                for (h, bv) in [b0, b1].into_iter().enumerate() {
                    let lo16 = vmovl_u8(vget_low_u8(bv));
                    let hi16 = vmovl_u8(vget_high_u8(bv));
                    vst1q_f32(p.add(h * 16), vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), d1), m1));
                    vst1q_f32(p.add(h * 16 + 4), vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), d1), m1));
                    vst1q_f32(p.add(h * 16 + 8), vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), d1), m1));
                    vst1q_f32(p.add(h * 16 + 12), vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), d1), m1));
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dequant_q2k_blocks_neon(blocks: &[BlockQ2KRaw], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let m3 = vdupq_n_u8(3);
    for (bi, block) in blocks.iter().enumerate() {
        let d = f16::from_le_bytes(block.d).to_f32();
        let dmin = f16::from_le_bytes(block.dmin).to_f32();
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for sg in 0..2usize {
            let x0 = vld1q_u8(block.qs.as_ptr().add(sg * 32));
            let x1 = vld1q_u8(block.qs.as_ptr().add(sg * 32 + 16));
            let pairs = [
                (vandq_u8(x0, m3), vandq_u8(x1, m3)),
                (vandq_u8(vshrq_n_u8(x0, 2), m3), vandq_u8(vshrq_n_u8(x1, 2), m3)),
                (vandq_u8(vshrq_n_u8(x0, 4), m3), vandq_u8(vshrq_n_u8(x1, 4), m3)),
                (vandq_u8(vshrq_n_u8(x0, 6), m3), vandq_u8(vshrq_n_u8(x1, 6), m3)),
            ];
            for (k, (f0, f1)) in pairs.into_iter().enumerate() {
                for (h, bv) in [f0, f1].into_iter().enumerate() {
                    let sc = block.scales[sg * 8 + 2 * k + h];
                    let d1 = d * (sc & 0xF) as f32;
                    let neg_m1 = vdupq_n_f32(-(dmin * (sc >> 4) as f32));
                    let p = dst.add(sg * 128 + 32 * k + 16 * h);
                    let lo16 = vmovl_u8(vget_low_u8(bv));
                    let hi16 = vmovl_u8(vget_high_u8(bv));
                    vst1q_f32(p, vmlaq_n_f32(neg_m1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), d1));
                    vst1q_f32(p.add(4), vmlaq_n_f32(neg_m1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))), d1));
                    vst1q_f32(p.add(8), vmlaq_n_f32(neg_m1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), d1));
                    vst1q_f32(p.add(12), vmlaq_n_f32(neg_m1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))), d1));
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dequant_q8_0_blocks_neon(blocks: &[BlockQ8_0Raw], out: &mut [f32]) {
    use std::arch::aarch64::*;
    for (bi, block) in blocks.iter().enumerate() {
        let d4 = vdupq_n_f32(f16::from_le_bytes(block.d).to_f32());
        let lo = vld1q_s8(block.qs.as_ptr());
        let hi = vld1q_s8(block.qs.as_ptr().add(16));
        let p = out.as_mut_ptr().add(bi * QK8_0);
        for (h, bv) in [lo, hi].into_iter().enumerate() {
            let lo16 = vmovl_s8(vget_low_s8(bv));
            let hi16 = vmovl_s8(vget_high_s8(bv));
            vst1q_f32(p.add(h * 16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), d4));
            vst1q_f32(p.add(h * 16 + 4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), d4));
            vst1q_f32(p.add(h * 16 + 8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), d4));
            vst1q_f32(p.add(h * 16 + 12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), d4));
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dequant_q6k_blocks_neon(blocks: &[BlockQ6KRaw], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let m4 = vdupq_n_u8(0x0F);
    let m2 = vdupq_n_u8(0x03);
    let bias = vdupq_n_s8(32);
    for (bi, block) in blocks.iter().enumerate() {
        let d = f16::from_le_bytes(block.d).to_f32();
        let dst = out.as_mut_ptr().add(bi * QK_K);
        for sg in 0..2usize {
            let ql0 = vld1q_u8(block.ql.as_ptr().add(sg * 64));
            let ql1 = vld1q_u8(block.ql.as_ptr().add(sg * 64 + 16));
            let ql2 = vld1q_u8(block.ql.as_ptr().add(sg * 64 + 32));
            let ql3 = vld1q_u8(block.ql.as_ptr().add(sg * 64 + 48));
            let qh0 = vld1q_u8(block.qh.as_ptr().add(sg * 32));
            let qh1 = vld1q_u8(block.qh.as_ptr().add(sg * 32 + 16));
            let groups = [
                (
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m2), 4))), bias),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(qh1, m2), 4))), bias),
                ),
                (
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m2), 4))), bias),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh1, 2), m2), 4))), bias),
                ),
                (
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m2), 4))), bias),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh1, 4), m2), 4))), bias),
                ),
                (
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), bias),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3, 4), vshlq_n_u8(vshrq_n_u8(qh1, 6), 4))), bias),
                ),
            ];
            for (j, (q0, q1)) in groups.into_iter().enumerate() {
                let p = dst.add(sg * 128 + 32 * j);
                for (h, qv) in [q0, q1].into_iter().enumerate() {
                    let s = vdupq_n_f32(d * block.scales[sg * 8 + 2 * j + h] as f32);
                    let lo16 = vmovl_s8(vget_low_s8(qv));
                    let hi16 = vmovl_s8(vget_high_s8(qv));
                    vst1q_f32(p.add(h * 16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), s));
                    vst1q_f32(p.add(h * 16 + 4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), s));
                    vst1q_f32(p.add(h * 16 + 8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), s));
                    vst1q_f32(p.add(h * 16 + 12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), s));
                }
            }
        }
    }
}

/// Quantized Q8_0 activation block used by AArch64 `dotprod` / `i8mm` kernels.
///
/// Keeps an `f32` scale (avoiding `f16` underflow/overflow on extreme activation
/// magnitudes) and two 16-element sums (`bsums`) so both 16-element (`Q2_K`)
/// and 32-element (`Q4_K`/`Q5_K`) asymmetric min terms stay exact in `i32`.
#[cfg(any(target_arch = "aarch64", all(test, target_arch = "x86_64")))]
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ActQ8_0 {
    pub(crate) d: f32,
    pub(crate) qs: [i8; QK8_0],
    pub(crate) bsums: [i16; 2],
}

#[cfg(any(target_arch = "aarch64", all(test, target_arch = "x86_64")))]
impl ActQ8_0 {
    pub(crate) const ZERO: Self = Self {
        d: 0.0,
        qs: [0; QK8_0],
        bsums: [0; 2],
    };
}

/// Scalar reference Q8_0 activation quantizer (symmetric `[-127, 127]`,
/// round-half-away-from-zero matching `vcvtaq_s32_f32` and `f32::round`).
#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(crate) fn quantize_row_q8_0_ref(x: &[f32], out: &mut [ActQ8_0]) {
    debug_assert_eq!(x.len(), out.len() * QK8_0);
    for (chunk, blk) in x.chunks_exact(QK8_0).zip(out.iter_mut()) {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        blk.d = d;
        let mut s0 = 0i16;
        let mut s1 = 0i16;
        for (j, &v) in chunk.iter().enumerate() {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            blk.qs[j] = q;
            if j < 16 {
                s0 += q as i16;
            } else {
                s1 += q as i16;
            }
        }
        blk.bsums = [s0, s1];
    }
}

/// NEON Q8_0 activation quantizer matching [`quantize_row_q8_0_ref`] bit-for-bit.
///
/// Uses `vcvtaq_s32_f32` (round-to-nearest ties away from zero) and explicit
/// clamping to `[-127, 127]`, keeping exact parity with `f32::round().clamp(-127.0, 127.0)`.
///
/// # Safety
/// `x.len() == out.len() * 32` (NEON is baseline on AArch64).
#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn quantize_row_q8_0_neon(x: &[f32], out: &mut [ActQ8_0]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(x.len(), out.len() * QK8_0);
    let min_q = vdupq_n_s32(-127);
    let max_q = vdupq_n_s32(127);
    for (bi, blk) in out.iter_mut().enumerate() {
        let xp = x.as_ptr().add(bi * QK8_0);
        let x0 = vld1q_f32(xp);
        let x1 = vld1q_f32(xp.add(4));
        let x2 = vld1q_f32(xp.add(8));
        let x3 = vld1q_f32(xp.add(12));
        let x4 = vld1q_f32(xp.add(16));
        let x5 = vld1q_f32(xp.add(20));
        let x6 = vld1q_f32(xp.add(24));
        let x7 = vld1q_f32(xp.add(28));
        let m01 = vmaxq_f32(vabsq_f32(x0), vabsq_f32(x1));
        let m23 = vmaxq_f32(vabsq_f32(x2), vabsq_f32(x3));
        let m45 = vmaxq_f32(vabsq_f32(x4), vabsq_f32(x5));
        let m67 = vmaxq_f32(vabsq_f32(x6), vabsq_f32(x7));
        let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let idv = vdupq_n_f32(id);
        let quant4 = |v: float32x4_t| -> int32x4_t {
            vminq_s32(vmaxq_s32(vcvtaq_s32_f32(vmulq_f32(v, idv)), min_q), max_q)
        };
        let q0_16 = vcombine_s16(vqmovn_s32(quant4(x0)), vqmovn_s32(quant4(x1)));
        let q1_16 = vcombine_s16(vqmovn_s32(quant4(x2)), vqmovn_s32(quant4(x3)));
        let q2_16 = vcombine_s16(vqmovn_s32(quant4(x4)), vqmovn_s32(quant4(x5)));
        let q3_16 = vcombine_s16(vqmovn_s32(quant4(x6)), vqmovn_s32(quant4(x7)));
        let ql = vcombine_s8(vqmovn_s16(q0_16), vqmovn_s16(q1_16));
        let qh = vcombine_s8(vqmovn_s16(q2_16), vqmovn_s16(q3_16));
        blk.d = d;
        vst1q_s8(blk.qs.as_mut_ptr(), ql);
        vst1q_s8(blk.qs.as_mut_ptr().add(16), qh);
        blk.bsums = [
            vaddvq_s16(vaddq_s16(q0_16, q1_16)),
            vaddvq_s16(vaddq_s16(q2_16, q3_16)),
        ];
    }
}

/// ARMv9 SME prefill dispatch: executes `fmopa` tiles strictly inside
/// [`crate::simd_sme::fmopa_tile_f32`], delegating decode/narrow shapes
/// (`m < 16 || n < 32`) and `TPIDR2_EL0 != 0` / unsupported-tile fallbacks to
/// [`try_matmul_fused_neon_i8mm`] → [`try_matmul_fused_neon_dotprod`] →
/// [`try_matmul_fused_neon`].
#[cfg(target_arch = "aarch64")]
pub fn try_matmul_fused_sme(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    if m >= crate::simd::TILED_GEMM_MIN_M && n >= crate::simd::TILED_GEMM_MIN_N {
        if try_tiled_sme(dtype, (m, k, n), lhs, block_bytes, dst, parallel) {
            return true;
        }
    }
    if crate::simd::neon_i8mm_available()
        && try_matmul_fused_neon_i8mm(dtype, (m, k, n), lhs, block_bytes, dst, parallel)
    {
        return true;
    }
    if crate::simd::neon_dotprod_available()
        && try_matmul_fused_neon_dotprod(dtype, (m, k, n), lhs, block_bytes, dst, parallel)
    {
        return true;
    }
    try_matmul_fused_neon(dtype, (m, k, n), lhs, block_bytes, dst, parallel)
}

#[cfg(target_arch = "aarch64")]
fn try_tiled_sme(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering};
    let Some(svl) = crate::simd_sme::svl_f32() else {
        return false;
    };
    macro_rules! dispatch_sme {
        ($B:ty, $QK:expr, $deq_fn:ident) => {{
            let block_size = std::mem::size_of::<$B>();
            if !block_bytes.len().is_multiple_of(block_size) || k < $QK || !k.is_multiple_of($QK) {
                return false;
            }
            let bpr = k / $QK;
            if block_bytes.len() / block_size != n * bpr {
                return false;
            }
            let blocks: &[$B] = unsafe {
                std::slice::from_raw_parts(block_bytes.as_ptr() as *const $B, n * bpr)
            };
            let k_step = (crate::simd::TILED_GEMM_K_PANEL / $QK) * $QK;
            if k_step == 0 {
                return false;
            }
            let dst_ptr = crate::simd::DstPtr::new(dst);
            let aborted = AtomicBool::new(false);
            crate::simd::for_each_panel(n, svl, parallel, |n0, nr| {
                if aborted.load(Ordering::Relaxed) {
                    return;
                }
                let mut tmp = vec![0f32; svl * k_step];
                let mut b_panel = vec![0f32; k_step * svl];
                let mut a_panel = vec![0f32; k_step * svl];
                let mut tile_out = vec![0f32; svl * svl];
                let mut k0 = 0;
                while k0 < k {
                    let k_len = (k - k0).min(k_step);
                    // Dequantization stays strictly outside streaming mode.
                    for r in 0..nr {
                        let b0 = (n0 + r) * bpr + k0 / $QK;
                        let nb = k_len / $QK;
                        unsafe {
                            $deq_fn(
                                &blocks[b0..b0 + nb],
                                &mut tmp[r * k_step..r * k_step + k_len],
                            );
                        }
                    }
                    for kk in 0..k_len {
                        let row = &mut b_panel[kk * svl..(kk + 1) * svl];
                        for r in 0..nr {
                            row[r] = tmp[r * k_step + kk];
                        }
                        for r in nr..svl {
                            row[r] = 0.0;
                        }
                    }
                    let mut m0 = 0;
                    while m0 < m {
                        let mr = (m - m0).min(svl);
                        for kk in 0..k_len {
                            let row = &mut a_panel[kk * svl..(kk + 1) * svl];
                            for r in 0..mr {
                                row[r] = lhs[(m0 + r) * k + k0 + kk];
                            }
                            for r in mr..svl {
                                row[r] = 0.0;
                            }
                        }
                        let ran = unsafe {
                            crate::simd_sme::fmopa_tile_f32(
                                a_panel.as_ptr(),
                                b_panel.as_ptr(),
                                tile_out.as_mut_ptr(),
                                mr,
                                nr,
                                k_len,
                                svl,
                            )
                        };
                        if !ran {
                            aborted.store(true, Ordering::Relaxed);
                            return;
                        }
                        for r in 0..mr {
                            let out_base = (m0 + r) * n + n0;
                            let tile_row = &tile_out[r * svl..r * svl + nr];
                            unsafe {
                                if k0 == 0 {
                                    for c in 0..nr {
                                        dst_ptr.write(out_base + c, tile_row[c]);
                                    }
                                } else {
                                    for c in 0..nr {
                                        dst_ptr.add(out_base + c, tile_row[c]);
                                    }
                                }
                            }
                        }
                        m0 += svl;
                    }
                    k0 += k_len;
                }
            });
            !aborted.load(Ordering::Relaxed)
        }};
    }
    match dtype {
        GgmlDType::Q4K => dispatch_sme!(BlockQ4KRaw, QK_K, dequant_q4k_blocks_neon),
        GgmlDType::Q5K => dispatch_sme!(BlockQ5KRaw, QK_K, dequant_q5k_blocks_neon),
        GgmlDType::Q6K => dispatch_sme!(BlockQ6KRaw, QK_K, dequant_q6k_blocks_neon),
        GgmlDType::Q2K => dispatch_sme!(BlockQ2KRaw, QK_K, dequant_q2k_blocks_neon),
        GgmlDType::Q8_0 => dispatch_sme!(BlockQ8_0Raw, QK8_0, dequant_q8_0_blocks_neon),
        _ => false,
    }
}

/// aarch64 (`dotprod` + `fp16`) `vdotq_s32` fused dispatch.
#[cfg(target_arch = "aarch64")]
pub fn try_matmul_fused_neon_dotprod(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    if !crate::simd::neon_dotprod_available() {
        return false;
    }
    macro_rules! dispatch_dp {
        ($B:ty, $QK:expr, $kernel:ident) => {{
            let block_size = std::mem::size_of::<$B>();
            if k == 0 || !k.is_multiple_of($QK) || !block_bytes.len().is_multiple_of(block_size) {
                return false;
            }
            let bpr = k / $QK;
            if block_bytes.len() / block_size != n * bpr {
                return false;
            }
            let blocks: &[$B] = unsafe {
                std::slice::from_raw_parts(block_bytes.as_ptr() as *const $B, n * bpr)
            };
            let act_bpr = k / QK8_0;
            const M_BATCH: usize = 32;
            let mut qact = vec![ActQ8_0::ZERO; m.min(M_BATCH) * act_bpr];
            let dst_ptr = crate::simd::DstPtr::new(dst);
            for m0 in (0..m).step_by(M_BATCH) {
                let mc = (m - m0).min(M_BATCH);
                for r in 0..mc {
                    unsafe {
                        quantize_row_q8_0_neon(
                            &lhs[(m0 + r) * k..(m0 + r + 1) * k],
                            &mut qact[r * act_bpr..(r + 1) * act_bpr],
                        );
                    }
                }
                let qslice = &qact[..mc * act_bpr];
                let out = unsafe { dst_ptr.offset(m0 * n) };
                let worker = |rows: std::ops::Range<usize>| {
                    for row in rows {
                        unsafe { $kernel(mc, act_bpr, n, qslice, blocks, bpr, row, &out) };
                    }
                };
                if parallel {
                    crate::simd::for_each_row_chunks(n, worker);
                } else {
                    worker(0..n);
                }
            }
            true
        }};
    }
    match dtype {
        GgmlDType::Q8_0 => dispatch_dp!(BlockQ8_0Raw, QK8_0, dotprod_row_q8_0_neon),
        GgmlDType::Q4K => dispatch_dp!(BlockQ4KRaw, QK_K, dotprod_row_q4k_neon),
        GgmlDType::Q5K => dispatch_dp!(BlockQ5KRaw, QK_K, dotprod_row_q5k_neon),
        GgmlDType::Q6K => dispatch_dp!(BlockQ6KRaw, QK_K, dotprod_row_q6k_neon),
        GgmlDType::Q2K => dispatch_dp!(BlockQ2KRaw, QK_K, dotprod_row_q2k_neon),
        _ => false,
    }
}

/// aarch64 (`i8mm` + `dotprod` + `fp16`) `vmmlaq_s32` 2×2 microkernel dispatch.
#[cfg(target_arch = "aarch64")]
pub fn try_matmul_fused_neon_i8mm(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    if !crate::simd::neon_i8mm_available() {
        return false;
    }
    if m < 2 || n < 2 {
        return try_matmul_fused_neon_dotprod(dtype, (m, k, n), lhs, block_bytes, dst, parallel);
    }
    macro_rules! dispatch_i8mm {
        ($B:ty, $QK:expr, $pair_kernel:ident, $row_kernel:ident) => {{
            let block_size = std::mem::size_of::<$B>();
            if k == 0 || !k.is_multiple_of($QK) || !block_bytes.len().is_multiple_of(block_size) {
                return false;
            }
            let bpr = k / $QK;
            if block_bytes.len() / block_size != n * bpr {
                return false;
            }
            let blocks: &[$B] = unsafe {
                std::slice::from_raw_parts(block_bytes.as_ptr() as *const $B, n * bpr)
            };
            let act_bpr = k / QK8_0;
            const M_BATCH: usize = 32;
            let mut qact = vec![ActQ8_0::ZERO; m.min(M_BATCH) * act_bpr];
            let dst_ptr = crate::simd::DstPtr::new(dst);
            let n_pairs = n / 2;
            for m0 in (0..m).step_by(M_BATCH) {
                let mc = (m - m0).min(M_BATCH);
                for r in 0..mc {
                    unsafe {
                        quantize_row_q8_0_neon(
                            &lhs[(m0 + r) * k..(m0 + r + 1) * k],
                            &mut qact[r * act_bpr..(r + 1) * act_bpr],
                        );
                    }
                }
                let mc_even = mc & !1;
                let qeven = &qact[..mc_even * act_bpr];
                let out = unsafe { dst_ptr.offset(m0 * n) };
                if mc_even > 0 {
                    let worker = |pairs: std::ops::Range<usize>| {
                        for p in pairs {
                            unsafe {
                                $pair_kernel(mc_even, act_bpr, n, qeven, blocks, bpr, 2 * p, &out);
                            }
                        }
                    };
                    if parallel {
                        crate::simd::for_each_row_chunks(n_pairs, worker);
                    } else {
                        worker(0..n_pairs);
                    }
                    if n & 1 != 0 {
                        unsafe {
                            $row_kernel(mc_even, act_bpr, n, qeven, blocks, bpr, n - 1, &out);
                        }
                    }
                }
                if mc & 1 != 0 {
                    let qtail = &qact[mc_even * act_bpr..mc * act_bpr];
                    let out_tail = unsafe { out.offset(mc_even * n) };
                    let tail_worker = |rows: std::ops::Range<usize>| {
                        for row in rows {
                            unsafe {
                                $row_kernel(1, act_bpr, n, qtail, blocks, bpr, row, &out_tail);
                            }
                        }
                    };
                    if parallel {
                        crate::simd::for_each_row_chunks(n, tail_worker);
                    } else {
                        tail_worker(0..n);
                    }
                }
            }
            true
        }};
    }
    match dtype {
        GgmlDType::Q8_0 => dispatch_i8mm!(BlockQ8_0Raw, QK8_0, i8mm_pair_q8_0_neon, dotprod_row_q8_0_neon),
        GgmlDType::Q4K => dispatch_i8mm!(BlockQ4KRaw, QK_K, i8mm_pair_q4k_neon, dotprod_row_q4k_neon),
        GgmlDType::Q5K => dispatch_i8mm!(BlockQ5KRaw, QK_K, i8mm_pair_q5k_neon, dotprod_row_q5k_neon),
        GgmlDType::Q6K => dispatch_i8mm!(BlockQ6KRaw, QK_K, i8mm_pair_q6k_neon, dotprod_row_q6k_neon),
        GgmlDType::Q2K => dispatch_i8mm!(BlockQ2KRaw, QK_K, i8mm_pair_q2k_neon, dotprod_row_q2k_neon),
        _ => false,
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn dotprod_row_q8_0_neon(
    m: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ8_0Raw],
    bpr: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
    for i in 0..m {
        let arow = &qact[i * act_bpr..(i + 1) * act_bpr];
        let mut acc = 0f32;
        for (wb, ab) in row_blocks.iter().zip(arow.iter()) {
            let w0 = vld1q_s8(wb.qs.as_ptr());
            let w1 = vld1q_s8(wb.qs.as_ptr().add(16));
            let a0 = vld1q_s8(ab.qs.as_ptr());
            let a1 = vld1q_s8(ab.qs.as_ptr().add(16));
            let s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, a0), w1, a1);
            let dw = f16::from_le_bytes(wb.d).to_f32();
            acc = (dw * ab.d).mul_add(vaddvq_s32(s) as f32, acc);
        }
        dst.write(i * n + row, acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn dotprod_row_q4k_neon(
    m: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ4KRaw],
    bpr: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let mf = vdupq_n_u8(0x0F);
    let zero = vdupq_n_s32(0);
    let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
    for i in 0..m {
        let arow = &qact[i * act_bpr..(i + 1) * act_bpr];
        let mut acc = 0f32;
        for (b, wb) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(wb.d).to_f32();
            let dmin = f16::from_le_bytes(wb.dmin).to_f32();
            let (sc, mn) = q4k_scales_mins(&wb.scales);
            for c in 0..4usize {
                let x0 = vld1q_u8(wb.qs.as_ptr().add(c * 32));
                let x1 = vld1q_u8(wb.qs.as_ptr().add(c * 32 + 16));
                let qs = [
                    (vreinterpretq_s8_u8(vandq_u8(x0, mf)), vreinterpretq_s8_u8(vandq_u8(x1, mf))),
                    (vreinterpretq_s8_u8(vshrq_n_u8(x0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(x1, 4))),
                ];
                for (r, (q0, q1)) in qs.into_iter().enumerate() {
                    let g = 2 * c + r;
                    let ab = &arow[b * 8 + g];
                    let a0 = vld1q_s8(ab.qs.as_ptr());
                    let a1 = vld1q_s8(ab.qs.as_ptr().add(16));
                    let isum = vaddvq_s32(vdotq_s32(vdotq_s32(zero, q0, a0), q1, a1));
                    let asum = ab.bsums[0] as i32 + ab.bsums[1] as i32;
                    let term = (d * sc[g] as f32) * (isum as f32) - (dmin * mn[g] as f32) * (asum as f32);
                    acc = ab.d.mul_add(term, acc);
                }
            }
        }
        dst.write(i * n + row, acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn dotprod_row_q5k_neon(
    m: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ5KRaw],
    bpr: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let mf = vdupq_n_u8(0x0F);
    let one = vdupq_n_u8(1);
    let zero = vdupq_n_s32(0);
    let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
    for i in 0..m {
        let arow = &qact[i * act_bpr..(i + 1) * act_bpr];
        let mut acc = 0f32;
        for (b, wb) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(wb.d).to_f32();
            let dmin = f16::from_le_bytes(wb.dmin).to_f32();
            let (sc, mn) = q4k_scales_mins(&wb.scales);
            let mut qh0 = vld1q_u8(wb.qh.as_ptr());
            let mut qh1 = vld1q_u8(wb.qh.as_ptr().add(16));
            for c in 0..4usize {
                let x0 = vld1q_u8(wb.qs.as_ptr().add(c * 32));
                let x1 = vld1q_u8(wb.qs.as_ptr().add(c * 32 + 16));
                for r in 0..2usize {
                    let (n0, n1) = if r == 0 {
                        (vandq_u8(x0, mf), vandq_u8(x1, mf))
                    } else {
                        (vshrq_n_u8(x0, 4), vshrq_n_u8(x1, 4))
                    };
                    let q0 = vreinterpretq_s8_u8(vorrq_u8(n0, vshlq_n_u8(vandq_u8(qh0, one), 4)));
                    let q1 = vreinterpretq_s8_u8(vorrq_u8(n1, vshlq_n_u8(vandq_u8(qh1, one), 4)));
                    qh0 = vshrq_n_u8(qh0, 1);
                    qh1 = vshrq_n_u8(qh1, 1);
                    let g = 2 * c + r;
                    let ab = &arow[b * 8 + g];
                    let a0 = vld1q_s8(ab.qs.as_ptr());
                    let a1 = vld1q_s8(ab.qs.as_ptr().add(16));
                    let isum = vaddvq_s32(vdotq_s32(vdotq_s32(zero, q0, a0), q1, a1));
                    let asum = ab.bsums[0] as i32 + ab.bsums[1] as i32;
                    let term = (d * sc[g] as f32) * (isum as f32) - (dmin * mn[g] as f32) * (asum as f32);
                    acc = ab.d.mul_add(term, acc);
                }
            }
        }
        dst.write(i * n + row, acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn dotprod_row_q6k_neon(
    m: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ6KRaw],
    bpr: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let m4 = vdupq_n_u8(0x0F);
    let m2 = vdupq_n_u8(0x03);
    let bias = vdupq_n_s8(32);
    let zero = vdupq_n_s32(0);
    let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
    for i in 0..m {
        let arow = &qact[i * act_bpr..(i + 1) * act_bpr];
        let mut acc = 0f32;
        for (b, wb) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(wb.d).to_f32();
            for sg in 0..2usize {
                let ql0 = vld1q_u8(wb.ql.as_ptr().add(sg * 64));
                let ql1 = vld1q_u8(wb.ql.as_ptr().add(sg * 64 + 16));
                let ql2 = vld1q_u8(wb.ql.as_ptr().add(sg * 64 + 32));
                let ql3 = vld1q_u8(wb.ql.as_ptr().add(sg * 64 + 48));
                let qh0 = vld1q_u8(wb.qh.as_ptr().add(sg * 32));
                let qh1 = vld1q_u8(wb.qh.as_ptr().add(sg * 32 + 16));
                let groups = [
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m2), 4))), bias),
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(qh1, m2), 4))), bias),
                    ),
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m2), 4))), bias),
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh1, 2), m2), 4))), bias),
                    ),
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m2), 4))), bias),
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh1, 4), m2), 4))), bias),
                    ),
                    (
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), bias),
                        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3, 4), vshlq_n_u8(vshrq_n_u8(qh1, 6), 4))), bias),
                    ),
                ];
                for (j, (q0, q1)) in groups.into_iter().enumerate() {
                    let ab = &arow[b * 8 + sg * 4 + j];
                    let a0 = vld1q_s8(ab.qs.as_ptr());
                    let a1 = vld1q_s8(ab.qs.as_ptr().add(16));
                    let s0 = vaddvq_s32(vdotq_s32(zero, q0, a0));
                    let s1 = vaddvq_s32(vdotq_s32(zero, q1, a1));
                    let sc0 = wb.scales[sg * 8 + 2 * j] as f32;
                    let sc1 = wb.scales[sg * 8 + 2 * j + 1] as f32;
                    acc = (d * ab.d).mul_add(sc0 * s0 as f32 + sc1 * s1 as f32, acc);
                }
            }
        }
        dst.write(i * n + row, acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn dotprod_row_q2k_neon(
    m: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ2KRaw],
    bpr: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let m3 = vdupq_n_u8(3);
    let zero = vdupq_n_s32(0);
    let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
    for i in 0..m {
        let arow = &qact[i * act_bpr..(i + 1) * act_bpr];
        let mut acc = 0f32;
        for (b, wb) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(wb.d).to_f32();
            let dmin = f16::from_le_bytes(wb.dmin).to_f32();
            for sg in 0..2usize {
                let x0 = vld1q_u8(wb.qs.as_ptr().add(sg * 32));
                let x1 = vld1q_u8(wb.qs.as_ptr().add(sg * 32 + 16));
                let pairs = [
                    (vandq_u8(x0, m3), vandq_u8(x1, m3)),
                    (vandq_u8(vshrq_n_u8(x0, 2), m3), vandq_u8(vshrq_n_u8(x1, 2), m3)),
                    (vandq_u8(vshrq_n_u8(x0, 4), m3), vandq_u8(vshrq_n_u8(x1, 4), m3)),
                    (vshrq_n_u8(x0, 6), vshrq_n_u8(x1, 6)),
                ];
                for (kk, (f0, f1)) in pairs.into_iter().enumerate() {
                    let ab = &arow[b * 8 + sg * 4 + kk];
                    let a0 = vld1q_s8(ab.qs.as_ptr());
                    let a1 = vld1q_s8(ab.qs.as_ptr().add(16));
                    let s0 = vaddvq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(f0), a0));
                    let s1 = vaddvq_s32(vdotq_s32(zero, vreinterpretq_s8_u8(f1), a1));
                    let sc0 = wb.scales[sg * 8 + 2 * kk];
                    let sc1 = wb.scales[sg * 8 + 2 * kk + 1];
                    let term0 = (d * (sc0 & 0xF) as f32) * (s0 as f32) - (dmin * (sc0 >> 4) as f32) * (ab.bsums[0] as f32);
                    let term1 = (d * (sc1 & 0xF) as f32) * (s1 as f32) - (dmin * (sc1 >> 4) as f32) * (ab.bsums[1] as f32);
                    acc = ab.d.mul_add(term0 + term1, acc);
                }
            }
        }
        dst.write(i * n + row, acc);
    }
}

/// 2×2 signed `i8` dot product over 16 lanes using ARMv8.6 `SMMLA`
/// (inline asm with `.arch_extension i8mm` so it stays on stable Rust
/// without `#![feature(stdarch_neon_i8mm)]`).
///
/// Output lanes: `[dot(a0, w0), dot(a0, w1), dot(a1, w0), dot(a1, w1)]`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm,dotprod,fp16")]
#[inline]
unsafe fn smmla_s8(
    mut acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    core::arch::asm!(
        ".arch_extension i8mm",
        "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm,dotprod,fp16")]
#[inline]
unsafe fn i8mm_dot16(
    a0: std::arch::aarch64::int8x16_t,
    a1: std::arch::aarch64::int8x16_t,
    w0: std::arch::aarch64::int8x16_t,
    w1: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    let a_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a0), vreinterpretq_s64_s8(a1)));
    let a_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a0), vreinterpretq_s64_s8(a1)));
    let w_lo = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(w0), vreinterpretq_s64_s8(w1)));
    let w_hi = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(w0), vreinterpretq_s64_s8(w1)));
    smmla_s8(smmla_s8(vdupq_n_s32(0), a_lo, w_lo), a_hi, w_hi)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm,dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn i8mm_pair_q8_0_neon(
    m_even: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ8_0Raw],
    bpr: usize,
    r0: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let wrow0 = &blocks[r0 * bpr..(r0 + 1) * bpr];
    let wrow1 = &blocks[(r0 + 1) * bpr..(r0 + 2) * bpr];
    for m0 in (0..m_even).step_by(2) {
        let arow0 = &qact[m0 * act_bpr..(m0 + 1) * act_bpr];
        let arow1 = &qact[(m0 + 1) * act_bpr..(m0 + 2) * act_bpr];
        let (mut c00, mut c01, mut c10, mut c11) = (0f32, 0f32, 0f32, 0f32);
        for bi in 0..bpr {
            let (wb0, wb1) = (&wrow0[bi], &wrow1[bi]);
            let (ab0, ab1) = (&arow0[bi], &arow1[bi]);
            let s_lo = i8mm_dot16(
                vld1q_s8(ab0.qs.as_ptr()),
                vld1q_s8(ab1.qs.as_ptr()),
                vld1q_s8(wb0.qs.as_ptr()),
                vld1q_s8(wb1.qs.as_ptr()),
            );
            let s_hi = i8mm_dot16(
                vld1q_s8(ab0.qs.as_ptr().add(16)),
                vld1q_s8(ab1.qs.as_ptr().add(16)),
                vld1q_s8(wb0.qs.as_ptr().add(16)),
                vld1q_s8(wb1.qs.as_ptr().add(16)),
            );
            let s = vaddq_s32(s_lo, s_hi);
            let dw0 = f16::from_le_bytes(wb0.d).to_f32();
            let dw1 = f16::from_le_bytes(wb1.d).to_f32();
            c00 = (dw0 * ab0.d).mul_add(vgetq_lane_s32(s, 0) as f32, c00);
            c01 = (dw1 * ab0.d).mul_add(vgetq_lane_s32(s, 1) as f32, c01);
            c10 = (dw0 * ab1.d).mul_add(vgetq_lane_s32(s, 2) as f32, c10);
            c11 = (dw1 * ab1.d).mul_add(vgetq_lane_s32(s, 3) as f32, c11);
        }
        dst.write(m0 * n + r0, c00);
        dst.write(m0 * n + r0 + 1, c01);
        dst.write((m0 + 1) * n + r0, c10);
        dst.write((m0 + 1) * n + r0 + 1, c11);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm,dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn i8mm_pair_q4k_neon(
    m_even: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ4KRaw],
    bpr: usize,
    r0: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let mf = vdupq_n_u8(0x0F);
    let wrow0 = &blocks[r0 * bpr..(r0 + 1) * bpr];
    let wrow1 = &blocks[(r0 + 1) * bpr..(r0 + 2) * bpr];
    for m0 in (0..m_even).step_by(2) {
        let arow0 = &qact[m0 * act_bpr..(m0 + 1) * act_bpr];
        let arow1 = &qact[(m0 + 1) * act_bpr..(m0 + 2) * act_bpr];
        let (mut c00, mut c01, mut c10, mut c11) = (0f32, 0f32, 0f32, 0f32);
        for b in 0..bpr {
            let (wb0, wb1) = (&wrow0[b], &wrow1[b]);
            let d0 = f16::from_le_bytes(wb0.d).to_f32();
            let dm0 = f16::from_le_bytes(wb0.dmin).to_f32();
            let (sc0, mn0) = q4k_scales_mins(&wb0.scales);
            let d1 = f16::from_le_bytes(wb1.d).to_f32();
            let dm1 = f16::from_le_bytes(wb1.dmin).to_f32();
            let (sc1, mn1) = q4k_scales_mins(&wb1.scales);
            for c in 0..4usize {
                let x0l = vld1q_u8(wb0.qs.as_ptr().add(c * 32));
                let x0h = vld1q_u8(wb0.qs.as_ptr().add(c * 32 + 16));
                let x1l = vld1q_u8(wb1.qs.as_ptr().add(c * 32));
                let x1h = vld1q_u8(wb1.qs.as_ptr().add(c * 32 + 16));
                for r in 0..2usize {
                    let (q0l, q0h, q1l, q1h) = if r == 0 {
                        (
                            vreinterpretq_s8_u8(vandq_u8(x0l, mf)),
                            vreinterpretq_s8_u8(vandq_u8(x0h, mf)),
                            vreinterpretq_s8_u8(vandq_u8(x1l, mf)),
                            vreinterpretq_s8_u8(vandq_u8(x1h, mf)),
                        )
                    } else {
                        (
                            vreinterpretq_s8_u8(vshrq_n_u8(x0l, 4)),
                            vreinterpretq_s8_u8(vshrq_n_u8(x0h, 4)),
                            vreinterpretq_s8_u8(vshrq_n_u8(x1l, 4)),
                            vreinterpretq_s8_u8(vshrq_n_u8(x1h, 4)),
                        )
                    };
                    let g = 2 * c + r;
                    let (ab0, ab1) = (&arow0[b * 8 + g], &arow1[b * 8 + g]);
                    let s = vaddq_s32(
                        i8mm_dot16(vld1q_s8(ab0.qs.as_ptr()), vld1q_s8(ab1.qs.as_ptr()), q0l, q1l),
                        i8mm_dot16(vld1q_s8(ab0.qs.as_ptr().add(16)), vld1q_s8(ab1.qs.as_ptr().add(16)), q0h, q1h),
                    );
                    let as0 = (ab0.bsums[0] as i32 + ab0.bsums[1] as i32) as f32;
                    let as1 = (ab1.bsums[0] as i32 + ab1.bsums[1] as i32) as f32;
                    let (ds0, ms0) = (d0 * sc0[g] as f32, dm0 * mn0[g] as f32);
                    let (ds1, ms1) = (d1 * sc1[g] as f32, dm1 * mn1[g] as f32);
                    c00 = ab0.d.mul_add(ds0 * vgetq_lane_s32(s, 0) as f32 - ms0 * as0, c00);
                    c01 = ab0.d.mul_add(ds1 * vgetq_lane_s32(s, 1) as f32 - ms1 * as0, c01);
                    c10 = ab1.d.mul_add(ds0 * vgetq_lane_s32(s, 2) as f32 - ms0 * as1, c10);
                    c11 = ab1.d.mul_add(ds1 * vgetq_lane_s32(s, 3) as f32 - ms1 * as1, c11);
                }
            }
        }
        dst.write(m0 * n + r0, c00);
        dst.write(m0 * n + r0 + 1, c01);
        dst.write((m0 + 1) * n + r0, c10);
        dst.write((m0 + 1) * n + r0 + 1, c11);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm,dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn i8mm_pair_q5k_neon(
    m_even: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ5KRaw],
    bpr: usize,
    r0: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let mf = vdupq_n_u8(0x0F);
    let one = vdupq_n_u8(1);
    let wrow0 = &blocks[r0 * bpr..(r0 + 1) * bpr];
    let wrow1 = &blocks[(r0 + 1) * bpr..(r0 + 2) * bpr];
    for m0 in (0..m_even).step_by(2) {
        let arow0 = &qact[m0 * act_bpr..(m0 + 1) * act_bpr];
        let arow1 = &qact[(m0 + 1) * act_bpr..(m0 + 2) * act_bpr];
        let (mut c00, mut c01, mut c10, mut c11) = (0f32, 0f32, 0f32, 0f32);
        for b in 0..bpr {
            let (wb0, wb1) = (&wrow0[b], &wrow1[b]);
            let d0 = f16::from_le_bytes(wb0.d).to_f32();
            let dm0 = f16::from_le_bytes(wb0.dmin).to_f32();
            let (sc0, mn0) = q4k_scales_mins(&wb0.scales);
            let d1 = f16::from_le_bytes(wb1.d).to_f32();
            let dm1 = f16::from_le_bytes(wb1.dmin).to_f32();
            let (sc1, mn1) = q4k_scales_mins(&wb1.scales);
            let mut qh0l = vld1q_u8(wb0.qh.as_ptr());
            let mut qh0h = vld1q_u8(wb0.qh.as_ptr().add(16));
            let mut qh1l = vld1q_u8(wb1.qh.as_ptr());
            let mut qh1h = vld1q_u8(wb1.qh.as_ptr().add(16));
            for c in 0..4usize {
                let x0l = vld1q_u8(wb0.qs.as_ptr().add(c * 32));
                let x0h = vld1q_u8(wb0.qs.as_ptr().add(c * 32 + 16));
                let x1l = vld1q_u8(wb1.qs.as_ptr().add(c * 32));
                let x1h = vld1q_u8(wb1.qs.as_ptr().add(c * 32 + 16));
                for r in 0..2usize {
                    let (n0l, n0h, n1l, n1h) = if r == 0 {
                        (vandq_u8(x0l, mf), vandq_u8(x0h, mf), vandq_u8(x1l, mf), vandq_u8(x1h, mf))
                    } else {
                        (vshrq_n_u8(x0l, 4), vshrq_n_u8(x0h, 4), vshrq_n_u8(x1l, 4), vshrq_n_u8(x1h, 4))
                    };
                    let q0l = vreinterpretq_s8_u8(vorrq_u8(n0l, vshlq_n_u8(vandq_u8(qh0l, one), 4)));
                    let q0h = vreinterpretq_s8_u8(vorrq_u8(n0h, vshlq_n_u8(vandq_u8(qh0h, one), 4)));
                    let q1l = vreinterpretq_s8_u8(vorrq_u8(n1l, vshlq_n_u8(vandq_u8(qh1l, one), 4)));
                    let q1h = vreinterpretq_s8_u8(vorrq_u8(n1h, vshlq_n_u8(vandq_u8(qh1h, one), 4)));
                    qh0l = vshrq_n_u8(qh0l, 1);
                    qh0h = vshrq_n_u8(qh0h, 1);
                    qh1l = vshrq_n_u8(qh1l, 1);
                    qh1h = vshrq_n_u8(qh1h, 1);
                    let g = 2 * c + r;
                    let (ab0, ab1) = (&arow0[b * 8 + g], &arow1[b * 8 + g]);
                    let s = vaddq_s32(
                        i8mm_dot16(vld1q_s8(ab0.qs.as_ptr()), vld1q_s8(ab1.qs.as_ptr()), q0l, q1l),
                        i8mm_dot16(vld1q_s8(ab0.qs.as_ptr().add(16)), vld1q_s8(ab1.qs.as_ptr().add(16)), q0h, q1h),
                    );
                    let as0 = (ab0.bsums[0] as i32 + ab0.bsums[1] as i32) as f32;
                    let as1 = (ab1.bsums[0] as i32 + ab1.bsums[1] as i32) as f32;
                    let (ds0, ms0) = (d0 * sc0[g] as f32, dm0 * mn0[g] as f32);
                    let (ds1, ms1) = (d1 * sc1[g] as f32, dm1 * mn1[g] as f32);
                    c00 = ab0.d.mul_add(ds0 * vgetq_lane_s32(s, 0) as f32 - ms0 * as0, c00);
                    c01 = ab0.d.mul_add(ds1 * vgetq_lane_s32(s, 1) as f32 - ms1 * as0, c01);
                    c10 = ab1.d.mul_add(ds0 * vgetq_lane_s32(s, 2) as f32 - ms0 * as1, c10);
                    c11 = ab1.d.mul_add(ds1 * vgetq_lane_s32(s, 3) as f32 - ms1 * as1, c11);
                }
            }
        }
        dst.write(m0 * n + r0, c00);
        dst.write(m0 * n + r0 + 1, c01);
        dst.write((m0 + 1) * n + r0, c10);
        dst.write((m0 + 1) * n + r0 + 1, c11);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm,dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn i8mm_pair_q6k_neon(
    m_even: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ6KRaw],
    bpr: usize,
    r0: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let m4 = vdupq_n_u8(0x0F);
    let m2 = vdupq_n_u8(0x03);
    let bias = vdupq_n_s8(32);
    let wrow0 = &blocks[r0 * bpr..(r0 + 1) * bpr];
    let wrow1 = &blocks[(r0 + 1) * bpr..(r0 + 2) * bpr];
    unsafe fn unpack_q6k_sg(
        wb: &BlockQ6KRaw,
        sg: usize,
        m4: uint8x16_t,
        m2: uint8x16_t,
        bias: int8x16_t,
    ) -> [(int8x16_t, int8x16_t); 4] {
        let ql0 = vld1q_u8(wb.ql.as_ptr().add(sg * 64));
        let ql1 = vld1q_u8(wb.ql.as_ptr().add(sg * 64 + 16));
        let ql2 = vld1q_u8(wb.ql.as_ptr().add(sg * 64 + 32));
        let ql3 = vld1q_u8(wb.ql.as_ptr().add(sg * 64 + 48));
        let qh0 = vld1q_u8(wb.qh.as_ptr().add(sg * 32));
        let qh1 = vld1q_u8(wb.qh.as_ptr().add(sg * 32 + 16));
        [
            (
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m2), 4))), bias),
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(qh1, m2), 4))), bias),
            ),
            (
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 2), m2), 4))), bias),
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh1, 2), m2), 4))), bias),
            ),
            (
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh0, 4), m2), 4))), bias),
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qh1, 4), m2), 4))), bias),
            ),
            (
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql2, 4), vshlq_n_u8(vshrq_n_u8(qh0, 6), 4))), bias),
                vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql3, 4), vshlq_n_u8(vshrq_n_u8(qh1, 6), 4))), bias),
            ),
        ]
    }
    for m0 in (0..m_even).step_by(2) {
        let arow0 = &qact[m0 * act_bpr..(m0 + 1) * act_bpr];
        let arow1 = &qact[(m0 + 1) * act_bpr..(m0 + 2) * act_bpr];
        let (mut c00, mut c01, mut c10, mut c11) = (0f32, 0f32, 0f32, 0f32);
        for b in 0..bpr {
            let (wb0, wb1) = (&wrow0[b], &wrow1[b]);
            let d0 = f16::from_le_bytes(wb0.d).to_f32();
            let d1 = f16::from_le_bytes(wb1.d).to_f32();
            for sg in 0..2usize {
                let g0 = unpack_q6k_sg(wb0, sg, m4, m2, bias);
                let g1 = unpack_q6k_sg(wb1, sg, m4, m2, bias);
                for j in 0..4usize {
                    let (ab0, ab1) = (&arow0[b * 8 + sg * 4 + j], &arow1[b * 8 + sg * 4 + j]);
                    let s0 = i8mm_dot16(vld1q_s8(ab0.qs.as_ptr()), vld1q_s8(ab1.qs.as_ptr()), g0[j].0, g1[j].0);
                    let s1 = i8mm_dot16(vld1q_s8(ab0.qs.as_ptr().add(16)), vld1q_s8(ab1.qs.as_ptr().add(16)), g0[j].1, g1[j].1);
                    let sc0a = wb0.scales[sg * 8 + 2 * j] as f32;
                    let sc0b = wb0.scales[sg * 8 + 2 * j + 1] as f32;
                    let sc1a = wb1.scales[sg * 8 + 2 * j] as f32;
                    let sc1b = wb1.scales[sg * 8 + 2 * j + 1] as f32;
                    c00 = (d0 * ab0.d).mul_add(sc0a * vgetq_lane_s32(s0, 0) as f32 + sc0b * vgetq_lane_s32(s1, 0) as f32, c00);
                    c01 = (d1 * ab0.d).mul_add(sc1a * vgetq_lane_s32(s0, 1) as f32 + sc1b * vgetq_lane_s32(s1, 1) as f32, c01);
                    c10 = (d0 * ab1.d).mul_add(sc0a * vgetq_lane_s32(s0, 2) as f32 + sc0b * vgetq_lane_s32(s1, 2) as f32, c10);
                    c11 = (d1 * ab1.d).mul_add(sc1a * vgetq_lane_s32(s0, 3) as f32 + sc1b * vgetq_lane_s32(s1, 3) as f32, c11);
                }
            }
        }
        dst.write(m0 * n + r0, c00);
        dst.write(m0 * n + r0 + 1, c01);
        dst.write((m0 + 1) * n + r0, c10);
        dst.write((m0 + 1) * n + r0 + 1, c11);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm,dotprod,fp16")]
#[allow(clippy::too_many_arguments)]
unsafe fn i8mm_pair_q2k_neon(
    m_even: usize,
    act_bpr: usize,
    n: usize,
    qact: &[ActQ8_0],
    blocks: &[BlockQ2KRaw],
    bpr: usize,
    r0: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    let m3 = vdupq_n_u8(3);
    let wrow0 = &blocks[r0 * bpr..(r0 + 1) * bpr];
    let wrow1 = &blocks[(r0 + 1) * bpr..(r0 + 2) * bpr];
    for m0 in (0..m_even).step_by(2) {
        let arow0 = &qact[m0 * act_bpr..(m0 + 1) * act_bpr];
        let arow1 = &qact[(m0 + 1) * act_bpr..(m0 + 2) * act_bpr];
        let (mut c00, mut c01, mut c10, mut c11) = (0f32, 0f32, 0f32, 0f32);
        for b in 0..bpr {
            let (wb0, wb1) = (&wrow0[b], &wrow1[b]);
            let d0 = f16::from_le_bytes(wb0.d).to_f32();
            let dm0 = f16::from_le_bytes(wb0.dmin).to_f32();
            let d1 = f16::from_le_bytes(wb1.d).to_f32();
            let dm1 = f16::from_le_bytes(wb1.dmin).to_f32();
            for sg in 0..2usize {
                let x0l = vld1q_u8(wb0.qs.as_ptr().add(sg * 32));
                let x0h = vld1q_u8(wb0.qs.as_ptr().add(sg * 32 + 16));
                let x1l = vld1q_u8(wb1.qs.as_ptr().add(sg * 32));
                let x1h = vld1q_u8(wb1.qs.as_ptr().add(sg * 32 + 16));
                let p0 = [
                    (vandq_u8(x0l, m3), vandq_u8(x0h, m3)),
                    (vandq_u8(vshrq_n_u8(x0l, 2), m3), vandq_u8(vshrq_n_u8(x0h, 2), m3)),
                    (vandq_u8(vshrq_n_u8(x0l, 4), m3), vandq_u8(vshrq_n_u8(x0h, 4), m3)),
                    (vshrq_n_u8(x0l, 6), vshrq_n_u8(x0h, 6)),
                ];
                let p1 = [
                    (vandq_u8(x1l, m3), vandq_u8(x1h, m3)),
                    (vandq_u8(vshrq_n_u8(x1l, 2), m3), vandq_u8(vshrq_n_u8(x1h, 2), m3)),
                    (vandq_u8(vshrq_n_u8(x1l, 4), m3), vandq_u8(vshrq_n_u8(x1h, 4), m3)),
                    (vshrq_n_u8(x1l, 6), vshrq_n_u8(x1h, 6)),
                ];
                for kk in 0..4usize {
                    let (ab0, ab1) = (&arow0[b * 8 + sg * 4 + kk], &arow1[b * 8 + sg * 4 + kk]);
                    let s0 = i8mm_dot16(
                        vld1q_s8(ab0.qs.as_ptr()),
                        vld1q_s8(ab1.qs.as_ptr()),
                        vreinterpretq_s8_u8(p0[kk].0),
                        vreinterpretq_s8_u8(p1[kk].0),
                    );
                    let s1 = i8mm_dot16(
                        vld1q_s8(ab0.qs.as_ptr().add(16)),
                        vld1q_s8(ab1.qs.as_ptr().add(16)),
                        vreinterpretq_s8_u8(p0[kk].1),
                        vreinterpretq_s8_u8(p1[kk].1),
                    );
                    let sc0a = wb0.scales[sg * 8 + 2 * kk];
                    let sc0b = wb0.scales[sg * 8 + 2 * kk + 1];
                    let sc1a = wb1.scales[sg * 8 + 2 * kk];
                    let sc1b = wb1.scales[sg * 8 + 2 * kk + 1];
                    let t00 = (d0 * (sc0a & 0xF) as f32) * (vgetq_lane_s32(s0, 0) as f32) - (dm0 * (sc0a >> 4) as f32) * (ab0.bsums[0] as f32)
                        + (d0 * (sc0b & 0xF) as f32) * (vgetq_lane_s32(s1, 0) as f32) - (dm0 * (sc0b >> 4) as f32) * (ab0.bsums[1] as f32);
                    let t01 = (d1 * (sc1a & 0xF) as f32) * (vgetq_lane_s32(s0, 1) as f32) - (dm1 * (sc1a >> 4) as f32) * (ab0.bsums[0] as f32)
                        + (d1 * (sc1b & 0xF) as f32) * (vgetq_lane_s32(s1, 1) as f32) - (dm1 * (sc1b >> 4) as f32) * (ab0.bsums[1] as f32);
                    let t10 = (d0 * (sc0a & 0xF) as f32) * (vgetq_lane_s32(s0, 2) as f32) - (dm0 * (sc0a >> 4) as f32) * (ab1.bsums[0] as f32)
                        + (d0 * (sc0b & 0xF) as f32) * (vgetq_lane_s32(s1, 2) as f32) - (dm0 * (sc0b >> 4) as f32) * (ab1.bsums[1] as f32);
                    let t11 = (d1 * (sc1a & 0xF) as f32) * (vgetq_lane_s32(s0, 3) as f32) - (dm1 * (sc1a >> 4) as f32) * (ab1.bsums[0] as f32)
                        + (d1 * (sc1b & 0xF) as f32) * (vgetq_lane_s32(s1, 3) as f32) - (dm1 * (sc1b >> 4) as f32) * (ab1.bsums[1] as f32);
                    c00 = ab0.d.mul_add(t00, c00);
                    c01 = ab0.d.mul_add(t01, c01);
                    c10 = ab1.d.mul_add(t10, c10);
                    c11 = ab1.d.mul_add(t11, c11);
                }
            }
        }
        dst.write(m0 * n + r0, c00);
        dst.write(m0 * n + r0 + 1, c01);
        dst.write((m0 + 1) * n + r0, c10);
        dst.write((m0 + 1) * n + r0 + 1, c11);
    }
}

/// Row-kernel signature: process one output row of the `(m, k, n)` matmul.
type RowKernel<B> = unsafe fn(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[B],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
);

/// Shared driver: reinterpret the bytes as `B` blocks, then run the fused
/// row kernel over `n` rows (parallel across the rayon pool when asked).
///
/// Returns `false` (and writes nothing) if the byte length does not line up
/// with whole blocks — the caller's generic path then takes over.  `k` must
/// be a multiple of `BLOCK_ELEMS` (guaranteed by `quant_matmul::validate`
/// before this is reached).
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
fn try_fused<B: Sync, const BLOCK_ELEMS: usize>(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
    row_kernel: RowKernel<B>,
) -> bool {
    let block_size = std::mem::size_of::<B>();
    if !block_bytes.len().is_multiple_of(block_size) {
        return false;
    }
    let blocks_per_row = k / BLOCK_ELEMS;
    if blocks_per_row == 0 {
        return false;
    }
    // SAFETY: B is packed and every byte pattern is a valid block, so any
    // byte slice of whole-block length is a valid block slice; the caller
    // keeps the underlying buffer (an mmap borrow) alive.  The row kernel
    // only reads.
    let blocks: &[B] = unsafe {
        std::slice::from_raw_parts(
            block_bytes.as_ptr() as *const B,
            block_bytes.len() / block_size,
        )
    };
    let dst_ptr = crate::simd::DstPtr::new(dst);
    let worker = |rows: std::ops::Range<usize>| {
        // Visit a small activation tile across this worker's contiguous
        // weight rows before advancing to the next tile. Otherwise every
        // weight row scans the entire prompt's activations, which can exceed
        // private CPU caches even at ordinary prefill sizes. Four rows bound
        // the hot activation footprint of wide feed-forward projections and
        // match the AVX2/NEON register tiles. Each output retains its block
        // and accumulation order. See docs/performance-2026-10-06.md.
        const INPUT_ROWS: usize = 4;
        for m0 in (0..m).step_by(INPUT_ROWS) {
            let mc = (m - m0).min(INPUT_ROWS);
            let input = &lhs[m0 * k..(m0 + mc) * k];
            // SAFETY: m0 < m, and kernels write i*n + row for i < mc,
            // row < n. Rebasing by m0*n stays in the original m*n output;
            // workers own disjoint output columns at every activation row.
            let output = unsafe { dst_ptr.offset(m0 * n) };
            for row in rows.clone() {
                // SAFETY: the dispatcher checked the SIMD capability and
                // the caller validated the shapes. Each worker owns row.
                unsafe { row_kernel(mc, k, n, input, blocks, blocks_per_row, row, &output) }
            }
        }
    };
    if parallel {
        crate::simd::for_each_row_chunks(n, worker);
    } else {
        worker(0..n);
    }
    true
}

// ─── Row kernels ──────────────────────────────────────────────────────────
//
// Each kernel processes one weight row: loop over the row's blocks, decode
// each block into 8-lane registers, FMA-accumulate against the m-tile of
// activation rows.  Results differ from the scalar dequant+dot path by at
// most FMA rounding (the dequant `d·dl·q − dmin·dh` is a single fmsub
// instead of two rounded ops), far below the tests' tolerances.  Below the
// tiled prefill cutoff (`m < TILED_GEMM_MIN_M || n < TILED_GEMM_MIN_N`), the
// Q6_K and Q5_K row kernels are pinned bit-identical to `dot_row_simd` /
// `dot_row_avx2`; at tiled prefill shapes (`m >= 16 && n >= 32`),
// `try_tiled_*` keeps bit-identical `to_float` weights and accumulates in
// `TILED_GEMM_K_PANEL`-blocked FMA order.

/// # Safety
/// Caller must have verified AVX2+FMA and row-disjointness (see
/// [`try_fused`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn fused_row_q8_0(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ8_0Raw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;

    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [_mm256_setzero_ps(); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            let d4 = _mm256_set1_ps(d);
            // 32 i8 → four 8-lane f32 vectors (cvtepi8_epi32 sign-extends
            // only the low 8 bytes of its 128-bit operand), scaled by d.
            let lo = _mm_loadu_si128(block.qs.as_ptr().add(0) as *const __m128i);
            let hi = _mm_loadu_si128(block.qs.as_ptr().add(16) as *const __m128i);
            let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d4);
            let w1 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))),
                d4,
            );
            let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d4);
            let w3 = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))),
                d4,
            );
            let base = b * QK8_0;
            for i in 0..mcnt {
                let a = lhs[(m0 + i) * k + base..].as_ptr();
                acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(a), w0, acc[i]);
                acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(8)), w1, acc[i]);
                acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(16)), w2, acc[i]);
                acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(24)), w3, acc[i]);
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i (see
            // `crate::simd`); disjoint per row.
            dst.write((m0 + i) * n + row, crate::simd::hsum256(*acc_i));
        }
        m0 += MTILE;
    }
}

/// # Safety
/// See [`fused_row_q8_0`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn fused_row_q2k(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ2KRaw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;

    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let m3 = _mm256_set1_epi8(3);
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [_mm256_setzero_ps(); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            let dmin = f16::from_le_bytes(block.dmin).to_f32();
            let base = b * QK_K;
            for sg in 0..2usize {
                // 32 bytes = 128 values.  Sub-group j (0..8) covers values
                // [16j, 16j+16) with scale byte sg*8+j: shift 2*(j/2),
                // byte window low half for even j, high half for odd j
                // (candle `BlockQ2K::to_float`, matching llama.cpp).
                let x = _mm256_loadu_si256(block.qs[sg * 32..sg * 32 + 32].as_ptr() as *const __m256i);
                // Field extraction: the 16-bit-lane shift trick llama.cpp
                // uses; `& 3` cleans the spill into the adjacent byte.
                let xf = [
                    _mm256_and_si256(x, m3),
                    _mm256_and_si256(_mm256_srli_epi16(x, 2), m3),
                    _mm256_and_si256(_mm256_srli_epi16(x, 4), m3),
                    _mm256_and_si256(_mm256_srli_epi16(x, 6), m3),
                ];
                for j in 0..8usize {
                    let sc = block.scales[sg * 8 + j];
                    let d1 = _mm256_set1_ps(d * (sc & 0xF) as f32);
                    let m1 = _mm256_set1_ps(dmin * (sc >> 4) as f32);
                    let xv = xf[j / 2];
                    let bytes = if j % 2 == 0 {
                        _mm256_castsi256_si128(xv)
                    } else {
                        _mm256_extracti128_si256(xv, 1)
                    };
                    // Widen 16 bytes to 2× 8-lane f32 and dequantize in
                    // registers: w' = d1·q − m1 (one fmsub, no f32 row).
                    let w0 = _mm256_fmsub_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)),
                        d1,
                        m1,
                    );
                    let w1 = _mm256_fmsub_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8))),
                        d1,
                        m1,
                    );
                    let a = base + sg * 128 + 16 * j;
                    for i in 0..mcnt {
                        let p = lhs[(m0 + i) * k + a..].as_ptr();
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p), w0, acc[i]);
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(8)), w1, acc[i]);
                    }
                }
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per row.
            dst.write((m0 + i) * n + row, crate::simd::hsum256(*acc_i));
        }
        m0 += MTILE;
    }
}

/// # Safety
/// See [`fused_row_q8_0`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn fused_row_q4k(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ4KRaw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;

    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let mf = _mm256_set1_epi8(0x0F);
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [_mm256_setzero_ps(); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            let dmin = f16::from_le_bytes(block.dmin).to_f32();
            let base = b * QK_K;
            for c in 0..4usize {
                // 32 bytes = 64 values.  Low nibbles = values [64c, 64c+32)
                // with scale pair 2c; high nibbles = [64c+32, 64c+64) with
                // scale pair 2c+1.
                let x = _mm256_loadu_si256(block.qs[c * 32..c * 32 + 32].as_ptr() as *const __m256i);
                let x_lo = _mm256_and_si256(x, mf);
                let x_hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mf);
                for r in 0..2usize {
                    let xv = if r == 0 { x_lo } else { x_hi };
                    let (sc, m) = q4k_scale_min(&block.scales, 2 * c + r);
                    let d1 = _mm256_set1_ps(d * sc as f32);
                    let m1 = _mm256_set1_ps(dmin * m as f32);
                    // Widen the 32 bytes to 4× 8-lane f32 and dequantize in
                    // registers: w' = d1·q − m1 (one fmsub, no f32 row).
                    let low = _mm256_castsi256_si128(xv);
                    let high = _mm256_extracti128_si256(xv, 1);
                    let w0 = _mm256_fmsub_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(low)),
                        d1,
                        m1,
                    );
                    let w1 = _mm256_fmsub_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(low, 8))),
                        d1,
                        m1,
                    );
                    let w2 = _mm256_fmsub_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(high)),
                        d1,
                        m1,
                    );
                    let w3 = _mm256_fmsub_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(high, 8))),
                        d1,
                        m1,
                    );
                    let a = base + 64 * c + 32 * r;
                    for i in 0..mcnt {
                        let p = lhs[(m0 + i) * k + a..].as_ptr();
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p), w0, acc[i]);
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(8)), w1, acc[i]);
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(16)), w2, acc[i]);
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(24)), w3, acc[i]);
                    }
                }
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per row.
            dst.write((m0 + i) * n + row, crate::simd::hsum256(*acc_i));
        }
        m0 += MTILE;
    }
}

/// Q6_K on AVX2, bit-identical to the generic path it replaces (candle's
/// `to_float` row, then `quant_matmul`'s `dot_row_avx2`).  Each weight is
/// `(d·sc)·(q−32)` as in candle's decoder, and exact in f32 (an f16 scale,
/// an i8 scale and a six-bit value need at most 23 significant bits), so
/// the weights match candle's to the bit.  What fixes the result is the
/// accumulation: each output keeps one 8-lane FMA accumulator walked in
/// ascending column order, then `hsum256`, exactly as `dot_row_avx2` does.
/// Groups are decoded like [`fused_row_q6k_avx512`].
///
/// # Safety
/// See [`fused_row_q8_0`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn fused_row_q6k(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ6KRaw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;

    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let low_mask = _mm_set1_epi8(15);
    let high_mask = _mm_set1_epi8(3);
    let bias = _mm_set1_epi8(32);
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [_mm256_setzero_ps(); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            for sg in 0..2usize {
                // Group g covers values [16g, 16g+16) of this 128-value half:
                // low bits from ql (low nibble for g < 4, high otherwise),
                // two high bits from qh at shift 2·(g/2), scale sg*8+g.
                for group in 0..8usize {
                    let half = group % 2 * 16;
                    let lo_offset = sg * 64 + (group / 2 % 2) * 32 + half;
                    let lo = _mm_loadu_si128(block.ql.as_ptr().add(lo_offset) as *const __m128i);
                    let hi = _mm_loadu_si128(block.qh.as_ptr().add(sg * 32 + half) as *const __m128i);
                    let lo = if group < 4 { lo } else { _mm_srli_epi16(lo, 4) };
                    let hi = match group / 2 {
                        0 => hi,
                        1 => _mm_srli_epi16(hi, 2),
                        2 => _mm_srli_epi16(hi, 4),
                        _ => _mm_srli_epi16(hi, 6),
                    };
                    let q = _mm_or_si128(
                        _mm_and_si128(lo, low_mask),
                        _mm_slli_epi16(_mm_and_si128(hi, high_mask), 4),
                    );
                    // q − 32 fits in i8, as in candle's `as i8 - 32`.
                    let q = _mm_sub_epi8(q, bias);
                    let scale = _mm256_set1_ps(d * block.scales[sg * 8 + group] as f32);
                    let w0 = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)));
                    let w1 = _mm256_mul_ps(
                        scale,
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))),
                    );
                    let a = b * QK_K + sg * 128 + group * 16;
                    for i in 0..mcnt {
                        let p = lhs[(m0 + i) * k + a..].as_ptr();
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p), w0, acc[i]);
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(8)), w1, acc[i]);
                    }
                }
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per row.
            dst.write((m0 + i) * n + row, crate::simd::hsum256(*acc_i));
        }
        m0 += MTILE;
    }
}

/// Q5_K on AVX2, bit-identical to the generic path it replaces (candle's
/// `to_float` row, then `quant_matmul`'s `dot_row_avx2`).  Each weight is
/// `d1·q − m1`, a multiply then a subtract as in candle's decoder; `d1·q`
/// is exact in f32 (an f16 scale, a six-bit scale and a five-bit value), so
/// only the subtract rounds and the weights match candle's to the bit.  Each
/// output keeps one 8-lane FMA accumulator walked in ascending column
/// order, then `hsum256`, exactly as `dot_row_avx2` does.
///
/// # Safety
/// See [`fused_row_q8_0`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn fused_row_q5k(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ5KRaw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;

    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let mf = _mm256_set1_epi8(0x0F);
    let one = _mm256_set1_epi8(1);
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [_mm256_setzero_ps(); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            let dmin = f16::from_le_bytes(block.dmin).to_f32();
            let base = b * QK_K;
            // Group j = 2c + r takes bit j of every qh byte.  Shifting the
            // 16-bit lanes right once per group brings that bit to bit 0 of
            // both bytes; the `& 1` drops what spills in from the high byte.
            let mut qh = _mm256_loadu_si256(block.qh.as_ptr() as *const __m256i);
            for c in 0..4usize {
                // Same nibble layout as Q4_K: low nibbles are values
                // [64c, 64c+32), high nibbles [64c+32, 64c+64).
                let x = _mm256_loadu_si256(block.qs[c * 32..c * 32 + 32].as_ptr() as *const __m256i);
                for r in 0..2usize {
                    let nib = if r == 0 {
                        _mm256_and_si256(x, mf)
                    } else {
                        _mm256_and_si256(_mm256_srli_epi16(x, 4), mf)
                    };
                    let xv = _mm256_or_si256(nib, _mm256_slli_epi16(_mm256_and_si256(qh, one), 4));
                    qh = _mm256_srli_epi16(qh, 1);
                    let (sc, mn) = q4k_scale_min(&block.scales, 2 * c + r);
                    let d1 = _mm256_set1_ps(d * sc as f32);
                    let m1 = _mm256_set1_ps(dmin * mn as f32);
                    let low = _mm256_castsi256_si128(xv);
                    let high = _mm256_extracti128_si256(xv, 1);
                    let deq = |bytes: __m128i| {
                        let q = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
                        _mm256_sub_ps(_mm256_mul_ps(d1, q), m1)
                    };
                    let w0 = deq(low);
                    let w1 = deq(_mm_srli_si128(low, 8));
                    let w2 = deq(high);
                    let w3 = deq(_mm_srli_si128(high, 8));
                    let a = base + 64 * c + 32 * r;
                    for i in 0..mcnt {
                        let p = lhs[(m0 + i) * k + a..].as_ptr();
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p), w0, acc[i]);
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(8)), w1, acc[i]);
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(16)), w2, acc[i]);
                        acc[i] = _mm256_fmadd_ps(_mm256_loadu_ps(p.add(24)), w3, acc[i]);
                    }
                }
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per row.
            dst.write((m0 + i) * n + row, crate::simd::hsum256(*acc_i));
        }
        m0 += MTILE;
    }
}

// ─── AVX-512 chunk kernels (x86_64) ───────────────────────────────────────
//
// Same fused design on 16-lane `zmm` registers, expanded directly inside each
// `#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]`
// function via local macros so LLVM never emits out-of-line block calls or
// `vzeroupper` transitions, and using hardware `vcvtph2ps` (`f16_to_f32_f16c`)
// for block scales.
//
// Each format splits cleanly into a dedicated `m == 1` sequential decode loop
// (one contiguous DRAM stream per thread, 1 `zmm` accumulator) and a
// constant-8 / tail prefill loop (8 `zmm` accumulators, zero stack spills).
// Every output runs the exact same 16-lane FMA chain in ascending block order.

/// Rows [`decode_rows_interleaved`] advances together.
#[cfg(target_arch = "x86_64")]
const DECODE_ROWS: usize = 4;

/// Hint every cache line of `*block` into L1. The hardware streamer follows
/// one sequential walk per page, which interleaved rows are not.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_block<B>(block: *const B) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    for line in (0..std::mem::size_of::<B>()).step_by(64) {
        // SAFETY: a prefetch hint never faults, whatever the address.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(block.cast::<i8>().wrapping_add(line)) };
    }
}

/// The `m == 1` row loop of the AVX-512 k-quant kernels. `$body` adds block
/// `$b` of row `$row` to the accumulator `$acc`.
///
/// One row is a single chain of dependent FMAs, so on its own it runs at one
/// vector per FMA *latency*. Advancing [`DECODE_ROWS`] rows a block at a time
/// lets their independent chains overlap. Each row keeps its own accumulator
/// and visits its blocks in the same order, so every output is bit-identical
/// to the one-row loop.
#[cfg(target_arch = "x86_64")]
macro_rules! decode_rows_interleaved {
    ($rows:expr, $dst:expr, |$row:ident, $b:ident, $acc:ident| $body:block, $bpr:expr, $n_blocks:expr) => {{
        let rows: std::ops::Range<usize> = $rows;
        assert!(rows.is_empty() || rows.end * $bpr <= $n_blocks);
        let mut first = rows.start;
        while first + DECODE_ROWS <= rows.end {
            let mut accs = [_mm512_setzero_ps(); DECODE_ROWS];
            for $b in 0..$bpr {
                for (r, slot) in accs.iter_mut().enumerate() {
                    let $row = first + r;
                    let mut $acc = *slot;
                    $body
                    *slot = $acc;
                }
            }
            for (r, &acc) in accs.iter().enumerate() {
                $dst.write(first + r, crate::simd::hsum512(acc));
            }
            first += DECODE_ROWS;
        }
        for $row in first..rows.end {
            let mut $acc = _mm512_setzero_ps();
            for $b in 0..$bpr {
                $body
            }
            $dst.write($row, crate::simd::hsum512($acc));
        }
    }};
}

#[cfg(target_arch = "x86_64")]
const VNNI_M_BATCH: usize = 64;
#[cfg(target_arch = "x86_64")]
const VNNI_MR: usize = 6;
#[cfg(target_arch = "x86_64")]
const VNNI_SCRATCH_RETAIN_BYTES: usize = 8 * 1024 * 1024;

/// Reusable SoA Q8_0 activation buffer for AVX-512 VNNI kernels.
///
/// Storing `qs` row-major (`mc * k` contiguous `i8` bytes) lets the kernel load
/// 64-byte `__m512i` chunks directly into `_mm512_dpbusd_epi32` without gather
/// or de-interleave instructions.
#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct ActQ8Soa {
    qs: Vec<i8>,
    d: Vec<f32>,
    bsums16: Vec<i32>,
    bsums32: Vec<i32>,
}

#[cfg(target_arch = "x86_64")]
impl ActQ8Soa {
    fn ensure(&mut self, mc: usize, k: usize) {
        let b32 = k / QK8_0;
        let b16 = k / 16;
        let need_qs = mc * k;
        let need_d = mc * b32;
        let need_b16 = mc * b16;
        if self.qs.len() < need_qs {
            self.qs.resize(need_qs, 0);
        }
        if self.d.len() < need_d {
            self.d.resize(need_d, 0.0);
        }
        if self.bsums16.len() < need_b16 {
            self.bsums16.resize(need_b16, 0);
        }
        if self.bsums32.len() < need_d {
            self.bsums32.resize(need_d, 0);
        }
    }

    fn capacity_bytes(&self) -> usize {
        self.qs.capacity()
            + (self.d.capacity() + self.bsums16.capacity() + self.bsums32.capacity())
                * std::mem::size_of::<f32>()
    }

    fn maybe_shrink(&mut self) {
        if self.capacity_bytes() > VNNI_SCRATCH_RETAIN_BYTES {
            self.qs.clear();
            self.qs.shrink_to_fit();
            self.d.clear();
            self.d.shrink_to_fit();
            self.bsums16.clear();
            self.bsums16.shrink_to_fit();
            self.bsums32.clear();
            self.bsums32.shrink_to_fit();
        }
    }
}

#[cfg(target_arch = "x86_64")]
std::thread_local! {
    static VNNI_ACT_SCRATCH: std::cell::RefCell<ActQ8Soa> =
        std::cell::RefCell::new(ActQ8Soa::default());
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn with_vnni_scratch<R>(f: impl FnOnce(&mut ActQ8Soa) -> R) -> R {
    VNNI_ACT_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => {
            let out = f(&mut scratch);
            scratch.maybe_shrink();
            out
        }
        Err(_) => {
            let mut local = ActQ8Soa::default();
            f(&mut local)
        }
    })
}

/// Disjoint-slice raw pointer wrapper for parallel activation quantization.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
#[cfg(target_arch = "x86_64")]
unsafe impl<T> Send for SendMutPtr<T> {}
#[cfg(target_arch = "x86_64")]
unsafe impl<T> Sync for SendMutPtr<T> {}

/// AVX-512 Q8_0 activation quantizer matching `quantize_row_q8_0_ref` bit-for-bit.
///
/// Uses exact round-half-away-from-zero (`fl = floor(mag); inc = (mag - fl) >= 0.5`)
/// and scalar `d = amax / 127.0`, `id = 1.0 / d` so scales, quantized bytes, and
/// block sums match the scalar reference exactly.
///
/// # Safety
/// Caller must have verified `avx512_vnni_available()` and slice lengths:
/// `x.len() == k`, `k % 32 == 0`, `qs.len() >= k`, `d.len() >= k/32`,
/// `bsums16.len() >= k/16`, `bsums32.len() >= k/32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
unsafe fn quantize_row_q8_0_avx512(
    x: &[f32],
    qs: &mut [i8],
    d: &mut [f32],
    bsums16: &mut [i32],
    bsums32: &mut [i32],
) {
    use std::arch::x86_64::*;
    let b32 = x.len() / QK8_0;
    let abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
    let sign_mask = _mm512_set1_ps(-0.0);
    let half = _mm512_set1_ps(0.5);
    let one = _mm512_set1_ps(1.0);
    let lo_c = _mm512_set1_ps(-127.0);
    let hi_c = _mm512_set1_ps(127.0);

    for bi in 0..b32 {
        let xp = x.as_ptr().add(bi * QK8_0);
        let v0 = _mm512_loadu_ps(xp);
        let v1 = _mm512_loadu_ps(xp.add(16));
        let a0 = _mm512_and_ps(v0, abs_mask);
        let a1 = _mm512_and_ps(v1, abs_mask);
        let amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        let scale = amax / 127.0f32;
        let id = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        *d.get_unchecked_mut(bi) = scale;
        let id_v = _mm512_set1_ps(id);

        let quant16 = |v: __m512| -> __m512i {
            let y = _mm512_mul_ps(v, id_v);
            let sign = _mm512_and_ps(y, sign_mask);
            let mag = _mm512_andnot_ps(sign_mask, y);
            let fl = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(mag);
            let frac = _mm512_sub_ps(mag, fl);
            let inc = _mm512_cmp_ps_mask(frac, half, _CMP_GE_OQ);
            let rm = _mm512_mask_add_ps(fl, inc, fl, one);
            let r = _mm512_or_ps(rm, sign);
            let c = _mm512_min_ps(_mm512_max_ps(r, lo_c), hi_c);
            _mm512_cvtps_epi32(c)
        };

        let q0 = quant16(v0);
        let q1 = quant16(v1);
        let qp = qs.as_mut_ptr().add(bi * QK8_0);
        _mm_storeu_si128(qp as *mut __m128i, _mm512_cvtepi32_epi8(q0));
        _mm_storeu_si128(qp.add(16) as *mut __m128i, _mm512_cvtepi32_epi8(q1));
        let s0 = _mm512_reduce_add_epi32(q0);
        let s1 = _mm512_reduce_add_epi32(q1);
        *bsums16.get_unchecked_mut(bi * 2) = s0;
        *bsums16.get_unchecked_mut(bi * 2 + 1) = s1;
        *bsums32.get_unchecked_mut(bi) = s0 + s1;
    }
}

#[cfg(target_arch = "x86_64")]
fn quantize_batch_q8_0_avx512(
    lhs: &[f32],
    mc: usize,
    k: usize,
    act: &mut ActQ8Soa,
    parallel: bool,
) {
    act.ensure(mc, k);
    let b32 = k / QK8_0;
    let b16 = k / 16;
    if parallel && mc >= 16 {
        let qs_p = SendMutPtr(act.qs.as_mut_ptr());
        let d_p = SendMutPtr(act.d.as_mut_ptr());
        let b16_p = SendMutPtr(act.bsums16.as_mut_ptr());
        let b32_p = SendMutPtr(act.bsums32.as_mut_ptr());
        crate::simd::dispatch_indexed(mc, |r| {
            // SAFETY: each index `r in 0..mc` writes strictly disjoint row slices;
            // caller already verified `avx512_vnni_available()`.
            let (qs_p, d_p, b16_p, b32_p) = (qs_p, d_p, b16_p, b32_p);
            unsafe {
                let qs = std::slice::from_raw_parts_mut(qs_p.0.add(r * k), k);
                let d = std::slice::from_raw_parts_mut(d_p.0.add(r * b32), b32);
                let bs16 = std::slice::from_raw_parts_mut(b16_p.0.add(r * b16), b16);
                let bs32 = std::slice::from_raw_parts_mut(b32_p.0.add(r * b32), b32);
                quantize_row_q8_0_avx512(&lhs[r * k..(r + 1) * k], qs, d, bs16, bs32);
            }
        });
    } else {
        for r in 0..mc {
            // SAFETY: caller verified `avx512_vnni_available()` and `ensure(mc, k)`.
            unsafe {
                quantize_row_q8_0_avx512(
                    &lhs[r * k..(r + 1) * k],
                    &mut act.qs[r * k..(r + 1) * k],
                    &mut act.d[r * b32..(r + 1) * b32],
                    &mut act.bsums16[r * b16..(r + 1) * b16],
                    &mut act.bsums32[r * b32..(r + 1) * b32],
                );
            }
        }
    }
}

/// x86_64 AVX-512 VNNI (`vpdpbusd`) fused dispatch for all 5 k-quant dtypes
/// (`Q4_K`, `Q5_K`, `Q6_K`, `Q2_K`, `Q8_0`).
///
/// [`try_matmul_fused`] selects this kernel based solely on weight shape
/// (`k >= 512, n >= 512`, independent of `m`, see [`avx512_vnni_prefers_vnni`])
/// and falls back to exact F32 [`try_matmul_fused_avx512`] below that threshold
/// so decode, chunked prefill, `kv_truncate`, and full prefill stay consistent
/// per matrix while narrow routers/LoRA/short contractions stay exact F32.
/// This entry point accepts any valid `(m, k, n)` directly for testing.
///
/// Quantizes activations once per `M_BATCH = 64` rows into L2-resident SoA
/// Q8_0 storage (`ActQ8Soa`), then runs `dpbusd_epi32` with pre-multiplied
/// floating-point group scales (`permutexvar_ps`) and zero horizontal sums
/// inside the K loop. `m == 1` and row `r` of `m >= 2` use the exact same
/// accumulation order so decode and prefill are bit-identical.
#[cfg(target_arch = "x86_64")]
pub fn try_matmul_fused_avx512_vnni(
    dtype: GgmlDType,
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    block_bytes: &[u8],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    if !crate::simd::avx512_vnni_available() {
        return false;
    }
    macro_rules! dispatch_vnni {
        ($B:ty, $QK:expr, $decode_fn:ident, $chunk_fn:ident) => {{
            let block_size = std::mem::size_of::<$B>();
            if !block_bytes.len().is_multiple_of(block_size) || k < $QK || !k.is_multiple_of($QK) {
                return false;
            }
            let bpr = k / $QK;
            if block_bytes.len() / block_size != n * bpr {
                return false;
            }
            if lhs.len() != m * k || dst.len() != m * n {
                return false;
            }
            if m == 0 || n == 0 {
                return true;
            }
            // SAFETY: packed byte-aligned block layout, immutable borrowed storage.
            let blocks: &[$B] = unsafe {
                std::slice::from_raw_parts(block_bytes.as_ptr() as *const $B, n * bpr)
            };
            with_vnni_scratch(|act| {
                let mut m0 = 0;
                while m0 < m {
                    let mc = (m - m0).min(VNNI_M_BATCH);
                    quantize_batch_q8_0_avx512(&lhs[m0 * k..(m0 + mc) * k], mc, k, act, parallel);
                    let dst_batch = crate::simd::DstPtr::new(&mut dst[m0 * n..(m0 + mc) * n]);
                    let qs = &act.qs[..mc * k];
                    let d = &act.d[..mc * (k / QK8_0)];
                    let bs16 = &act.bsums16[..mc * (k / 16)];
                    let bs32 = &act.bsums32[..mc * (k / QK8_0)];
                    let run_rows = |rows: std::ops::Range<usize>| {
                        if mc == 1 {
                            // SAFETY: `avx512_vnni_available()` verified; rows are disjoint.
                            unsafe { $decode_fn(k, qs, d, bs16, bs32, blocks, bpr, rows, &dst_batch) };
                        } else {
                            let mut r0 = 0;
                            while r0 < mc {
                                let rcnt = (mc - r0).min(VNNI_MR);
                                // SAFETY: `avx512_vnni_available()` verified; rows are disjoint.
                                unsafe {
                                    $chunk_fn(
                                        r0,
                                        rcnt,
                                        k,
                                        n,
                                        qs,
                                        d,
                                        bs16,
                                        bs32,
                                        blocks,
                                        bpr,
                                        rows.clone(),
                                        &dst_batch,
                                    );
                                }
                                r0 += VNNI_MR;
                            }
                        }
                    };
                    if parallel {
                        crate::simd::for_each_row_chunks(n, run_rows);
                    } else {
                        run_rows(0..n);
                    }
                    m0 += VNNI_M_BATCH;
                }
            });
            true
        }};
    }
    match dtype {
        GgmlDType::Q4K => dispatch_vnni!(BlockQ4KRaw, QK_K, vnni_decode_q4k_avx512, vnni_chunk_q4k_avx512),
        GgmlDType::Q5K => dispatch_vnni!(BlockQ5KRaw, QK_K, vnni_decode_q5k_avx512, vnni_chunk_q5k_avx512),
        GgmlDType::Q6K => dispatch_vnni!(BlockQ6KRaw, QK_K, vnni_decode_q6k_avx512, vnni_chunk_q6k_avx512),
        GgmlDType::Q2K => dispatch_vnni!(BlockQ2KRaw, QK_K, vnni_decode_q2k_avx512, vnni_chunk_q2k_avx512),
        GgmlDType::Q8_0 => dispatch_vnni!(BlockQ8_0Raw, QK8_0, vnni_decode_q8_0_avx512, vnni_chunk_q8_0_avx512),
        _ => false,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[inline(always)]
unsafe fn vnni_perm_16() -> [std::arch::x86_64::__m512i; 4] {
    use std::arch::x86_64::_mm512_setr_epi32;
    [
        _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
        _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7),
        _mm512_setr_epi32(8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11),
        _mm512_setr_epi32(12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[inline(always)]
unsafe fn vnni_perm_32() -> [std::arch::x86_64::__m512i; 4] {
    use std::arch::x86_64::_mm512_setr_epi32;
    [
        _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1),
        _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3),
        _mm512_setr_epi32(4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5),
        _mm512_setr_epi32(6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7),
    ]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[inline(always)]
unsafe fn vnni_q4k_scales_f32(
    block: &BlockQ4KRaw,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    let d_w = crate::simd::f16_to_f32_f16c(block.d);
    let dmin_w = crate::simd::f16_to_f32_f16c(block.dmin);
    let (sc, mn) = q4k_scales_mins(&block.scales);
    let sc_v = _mm256_setr_epi32(
        sc[0] as i32, sc[1] as i32, sc[2] as i32, sc[3] as i32,
        sc[4] as i32, sc[5] as i32, sc[6] as i32, sc[7] as i32,
    );
    let mn_v = _mm256_setr_epi32(
        mn[0] as i32, mn[1] as i32, mn[2] as i32, mn[3] as i32,
        mn[4] as i32, mn[5] as i32, mn[6] as i32, mn[7] as i32,
    );
    (
        _mm256_mul_ps(_mm256_set1_ps(d_w), _mm256_cvtepi32_ps(sc_v)),
        _mm256_mul_ps(_mm256_set1_ps(dmin_w), _mm256_cvtepi32_ps(mn_v)),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[inline(always)]
unsafe fn vnni_q5k_scales_f32(
    block: &BlockQ5KRaw,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    let d_w = crate::simd::f16_to_f32_f16c(block.d);
    let dmin_w = crate::simd::f16_to_f32_f16c(block.dmin);
    let (sc, mn) = q4k_scales_mins(&block.scales);
    let sc_v = _mm256_setr_epi32(
        sc[0] as i32, sc[1] as i32, sc[2] as i32, sc[3] as i32,
        sc[4] as i32, sc[5] as i32, sc[6] as i32, sc[7] as i32,
    );
    let mn_v = _mm256_setr_epi32(
        mn[0] as i32, mn[1] as i32, mn[2] as i32, mn[3] as i32,
        mn[4] as i32, mn[5] as i32, mn[6] as i32, mn[7] as i32,
    );
    (
        _mm256_mul_ps(_mm256_set1_ps(d_w), _mm256_cvtepi32_ps(sc_v)),
        _mm256_mul_ps(_mm256_set1_ps(dmin_w), _mm256_cvtepi32_ps(mn_v)),
    )
}

/// Reduce each 4-lane (`16`-element) group of `p` into lanes `0, 4, 8, 12`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[inline(always)]
unsafe fn hsum_i32_4x4(p: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let t1 = _mm512_add_epi32(p, _mm512_shuffle_epi32::<0x4E>(p));
    _mm512_add_epi32(t1, _mm512_shuffle_epi32::<0xB1>(t1))
}

/// Reduce each 8-lane (`32`-element) group of `p` into lanes `0` and `8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[inline(always)]
unsafe fn hsum_i32_8x2(p: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let t = hsum_i32_4x4(p);
    _mm512_add_epi32(t, _mm512_shuffle_i32x4::<0xB1>(t, t))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_decode_q4k_avx512(
    _k: usize,
    qs: &[i8],
    d: &[f32],
    _bs16: &[i32],
    bs32: &[i32],
    blocks: &[BlockQ4KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let perms = vnni_perm_32();
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs32.as_ptr();

    let mut first = rows.start;
    while first + DECODE_ROWS <= rows.end {
        let mut accs = [_mm512_setzero_ps(); DECODE_ROWS];
        let mut mins = [_mm256_setzero_ps(); DECODE_ROWS];
        for b in 0..bpr {
            let base = b * QK_K;
            let da_v = _mm256_loadu_ps(d_ptr.add(b * 8));
            let bs_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(bs_ptr.add(b * 8) as *const __m256i));
            let xs = [
                _mm512_loadu_si512(x_ptr.add(base) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 64) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 128) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 192) as *const __m512i),
            ];
            for r in 0..DECODE_ROWS {
                let row = first + r;
                let block = blocks.get_unchecked(row * bpr + b);
                prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
                let (sc_d, mn_dm) = vnni_q4k_scales_f32(block);
                let da_sc = _mm512_castps256_ps512(_mm256_mul_ps(da_v, sc_d));
                mins[r] = _mm256_fmadd_ps(_mm256_mul_ps(da_v, mn_dm), bs_v, mins[r]);
                let mut a = accs[r];
                for c in 0..4usize {
                    let q = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
                    let lo = _mm256_and_si256(q, mf);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mf);
                    let qp = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    let p = _mm512_dpbusd_epi32(zero, qp, xs[c]);
                    let s_vec = _mm512_permutexvar_ps(perms[c], da_sc);
                    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s_vec, a);
                }
                accs[r] = a;
            }
        }
        for r in 0..DECODE_ROWS {
            dst.write(first + r, crate::simd::hsum512(accs[r]) - crate::simd::hsum256(mins[r]));
        }
        first += DECODE_ROWS;
    }
    for row in first..rows.end {
        let mut a = _mm512_setzero_ps();
        let mut m = _mm256_setzero_ps();
        for b in 0..bpr {
            let block = blocks.get_unchecked(row * bpr + b);
            let base = b * QK_K;
            let da_v = _mm256_loadu_ps(d_ptr.add(b * 8));
            let bs_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(bs_ptr.add(b * 8) as *const __m256i));
            let (sc_d, mn_dm) = vnni_q4k_scales_f32(block);
            let da_sc = _mm512_castps256_ps512(_mm256_mul_ps(da_v, sc_d));
            m = _mm256_fmadd_ps(_mm256_mul_ps(da_v, mn_dm), bs_v, m);
            for c in 0..4usize {
                let q = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
                let lo = _mm256_and_si256(q, mf);
                let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mf);
                let qp = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                let x = _mm512_loadu_si512(x_ptr.add(base + c * 64) as *const __m512i);
                let p = _mm512_dpbusd_epi32(zero, qp, x);
                let s_vec = _mm512_permutexvar_ps(perms[c], da_sc);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s_vec, a);
            }
        }
        dst.write(row, crate::simd::hsum512(a) - crate::simd::hsum256(m));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_chunk_q4k_avx512(
    r0: usize,
    rcnt: usize,
    k: usize,
    n: usize,
    qs: &[i8],
    d: &[f32],
    _bs16: &[i32],
    bs32: &[i32],
    blocks: &[BlockQ4KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let zero = _mm512_setzero_si512();
    let perms = vnni_perm_32();
    let b32 = k / QK8_0;
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs32.as_ptr();
    macro_rules! run {
        ($cnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); VNNI_MR];
                let mut mins = [_mm256_setzero_ps(); VNNI_MR];
                let mut da_sc = [_mm512_setzero_ps(); VNNI_MR];
                for (b, block) in row_blocks.iter().enumerate() {
                    let (sc_d, mn_dm) = vnni_q4k_scales_f32(block);
                    for r in 0..$cnt {
                        let rr = r0 + r;
                        let da_v = _mm256_loadu_ps(d_ptr.add(rr * b32 + b * 8));
                        let bs_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                            bs_ptr.add(rr * b32 + b * 8) as *const __m256i,
                        ));
                        da_sc[r] = _mm512_castps256_ps512(_mm256_mul_ps(da_v, sc_d));
                        mins[r] = _mm256_fmadd_ps(_mm256_mul_ps(da_v, mn_dm), bs_v, mins[r]);
                    }
                    let base = b * QK_K;
                    for c in 0..4usize {
                        let q = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
                        let lo = _mm256_and_si256(q, mf);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), mf);
                        let qp = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                        let off = base + c * 64;
                        for r in 0..$cnt {
                            let x = _mm512_loadu_si512(x_ptr.add((r0 + r) * k + off) as *const __m512i);
                            let p = _mm512_dpbusd_epi32(zero, qp, x);
                            let s_vec = _mm512_permutexvar_ps(perms[c], da_sc[r]);
                            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s_vec, acc[r]);
                        }
                    }
                }
                for r in 0..$cnt {
                    dst.write(
                        (r0 + r) * n + row,
                        crate::simd::hsum512(acc[r]) - crate::simd::hsum256(mins[r]),
                    );
                }
            }
        }};
    }
    if rcnt == VNNI_MR {
        run!(VNNI_MR);
    } else {
        run!(rcnt);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_decode_q5k_avx512(
    _k: usize,
    qs: &[i8],
    d: &[f32],
    _bs16: &[i32],
    bs32: &[i32],
    blocks: &[BlockQ5KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let one = _mm256_set1_epi8(1);
    let zero = _mm512_setzero_si512();
    let perms = vnni_perm_32();
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs32.as_ptr();

    let mut first = rows.start;
    while first + DECODE_ROWS <= rows.end {
        let mut accs = [_mm512_setzero_ps(); DECODE_ROWS];
        let mut mins = [_mm256_setzero_ps(); DECODE_ROWS];
        for b in 0..bpr {
            let base = b * QK_K;
            let da_v = _mm256_loadu_ps(d_ptr.add(b * 8));
            let bs_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(bs_ptr.add(b * 8) as *const __m256i));
            let xs = [
                _mm512_loadu_si512(x_ptr.add(base) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 64) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 128) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 192) as *const __m512i),
            ];
            for r in 0..DECODE_ROWS {
                let row = first + r;
                let block = blocks.get_unchecked(row * bpr + b);
                prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
                let (sc_d, mn_dm) = vnni_q5k_scales_f32(block);
                let da_sc = _mm512_castps256_ps512(_mm256_mul_ps(da_v, sc_d));
                mins[r] = _mm256_fmadd_ps(_mm256_mul_ps(da_v, mn_dm), bs_v, mins[r]);
                let mut qh = _mm256_loadu_si256(block.qh.as_ptr() as *const __m256i);
                let mut a = accs[r];
                for c in 0..4usize {
                    let q = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
                    let lo = _mm256_or_si256(
                        _mm256_and_si256(q, mf),
                        _mm256_slli_epi16(_mm256_and_si256(qh, one), 4),
                    );
                    qh = _mm256_srli_epi16(qh, 1);
                    let hi = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(q, 4), mf),
                        _mm256_slli_epi16(_mm256_and_si256(qh, one), 4),
                    );
                    qh = _mm256_srli_epi16(qh, 1);
                    let qp = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                    let p = _mm512_dpbusd_epi32(zero, qp, xs[c]);
                    let s_vec = _mm512_permutexvar_ps(perms[c], da_sc);
                    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s_vec, a);
                }
                accs[r] = a;
            }
        }
        for r in 0..DECODE_ROWS {
            dst.write(first + r, crate::simd::hsum512(accs[r]) - crate::simd::hsum256(mins[r]));
        }
        first += DECODE_ROWS;
    }
    for row in first..rows.end {
        let mut a = _mm512_setzero_ps();
        let mut m = _mm256_setzero_ps();
        for b in 0..bpr {
            let block = blocks.get_unchecked(row * bpr + b);
            let base = b * QK_K;
            let da_v = _mm256_loadu_ps(d_ptr.add(b * 8));
            let bs_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(bs_ptr.add(b * 8) as *const __m256i));
            let (sc_d, mn_dm) = vnni_q5k_scales_f32(block);
            let da_sc = _mm512_castps256_ps512(_mm256_mul_ps(da_v, sc_d));
            m = _mm256_fmadd_ps(_mm256_mul_ps(da_v, mn_dm), bs_v, m);
            let mut qh = _mm256_loadu_si256(block.qh.as_ptr() as *const __m256i);
            for c in 0..4usize {
                let q = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
                let lo = _mm256_or_si256(
                    _mm256_and_si256(q, mf),
                    _mm256_slli_epi16(_mm256_and_si256(qh, one), 4),
                );
                qh = _mm256_srli_epi16(qh, 1);
                let hi = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(q, 4), mf),
                    _mm256_slli_epi16(_mm256_and_si256(qh, one), 4),
                );
                qh = _mm256_srli_epi16(qh, 1);
                let qp = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                let x = _mm512_loadu_si512(x_ptr.add(base + c * 64) as *const __m512i);
                let p = _mm512_dpbusd_epi32(zero, qp, x);
                let s_vec = _mm512_permutexvar_ps(perms[c], da_sc);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s_vec, a);
            }
        }
        dst.write(row, crate::simd::hsum512(a) - crate::simd::hsum256(m));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_chunk_q5k_avx512(
    r0: usize,
    rcnt: usize,
    k: usize,
    n: usize,
    qs: &[i8],
    d: &[f32],
    _bs16: &[i32],
    bs32: &[i32],
    blocks: &[BlockQ5KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let one = _mm256_set1_epi8(1);
    let zero = _mm512_setzero_si512();
    let perms = vnni_perm_32();
    let b32 = k / QK8_0;
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs32.as_ptr();
    macro_rules! run {
        ($cnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); VNNI_MR];
                let mut mins = [_mm256_setzero_ps(); VNNI_MR];
                let mut da_sc = [_mm512_setzero_ps(); VNNI_MR];
                for (b, block) in row_blocks.iter().enumerate() {
                    let (sc_d, mn_dm) = vnni_q5k_scales_f32(block);
                    for r in 0..$cnt {
                        let rr = r0 + r;
                        let da_v = _mm256_loadu_ps(d_ptr.add(rr * b32 + b * 8));
                        let bs_v = _mm256_cvtepi32_ps(_mm256_loadu_si256(
                            bs_ptr.add(rr * b32 + b * 8) as *const __m256i,
                        ));
                        da_sc[r] = _mm512_castps256_ps512(_mm256_mul_ps(da_v, sc_d));
                        mins[r] = _mm256_fmadd_ps(_mm256_mul_ps(da_v, mn_dm), bs_v, mins[r]);
                    }
                    let mut qh = _mm256_loadu_si256(block.qh.as_ptr() as *const __m256i);
                    let base = b * QK_K;
                    for c in 0..4usize {
                        let q = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
                        let lo = _mm256_or_si256(
                            _mm256_and_si256(q, mf),
                            _mm256_slli_epi16(_mm256_and_si256(qh, one), 4),
                        );
                        qh = _mm256_srli_epi16(qh, 1);
                        let hi = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(q, 4), mf),
                            _mm256_slli_epi16(_mm256_and_si256(qh, one), 4),
                        );
                        qh = _mm256_srli_epi16(qh, 1);
                        let qp = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                        let off = base + c * 64;
                        for r in 0..$cnt {
                            let x = _mm512_loadu_si512(x_ptr.add((r0 + r) * k + off) as *const __m512i);
                            let p = _mm512_dpbusd_epi32(zero, qp, x);
                            let s_vec = _mm512_permutexvar_ps(perms[c], da_sc[r]);
                            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s_vec, acc[r]);
                        }
                    }
                }
                for r in 0..$cnt {
                    dst.write(
                        (r0 + r) * n + row,
                        crate::simd::hsum512(acc[r]) - crate::simd::hsum256(mins[r]),
                    );
                }
            }
        }};
    }
    if rcnt == VNNI_MR {
        run!(VNNI_MR);
    } else {
        run!(rcnt);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_decode_q2k_avx512(
    _k: usize,
    qs: &[i8],
    d: &[f32],
    bs16: &[i32],
    _bs32: &[i32],
    blocks: &[BlockQ2KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    let m_f = _mm512_set1_epi32(0x0F);
    let zero = _mm512_setzero_si512();
    let perm_dup2 = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let perms = vnni_perm_16();
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs16.as_ptr();

    let mut first = rows.start;
    while first + DECODE_ROWS <= rows.end {
        let mut accs = [_mm512_setzero_ps(); DECODE_ROWS];
        let mut mins = [_mm512_setzero_ps(); DECODE_ROWS];
        for b in 0..bpr {
            let base = b * QK_K;
            let da_v = _mm512_permutexvar_ps(perm_dup2, _mm512_castps256_ps512(_mm256_loadu_ps(d_ptr.add(b * 8))));
            let bs_v = _mm512_cvtepi32_ps(_mm512_loadu_si512(bs_ptr.add(b * 16) as *const __m512i));
            let xs = [
                _mm512_loadu_si512(x_ptr.add(base) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 64) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 128) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 192) as *const __m512i),
            ];
            for r in 0..DECODE_ROWS {
                let row = first + r;
                let block = blocks.get_unchecked(row * bpr + b);
                prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
                let d_w = crate::simd::f16_to_f32_f16c(block.d);
                let dmin_w = crate::simd::f16_to_f32_f16c(block.dmin);
                let sc_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(block.scales.as_ptr() as *const __m128i));
                let dl_16 = _mm512_mul_ps(_mm512_set1_ps(d_w), _mm512_cvtepi32_ps(_mm512_and_si512(sc_raw, m_f)));
                let dh_16 = _mm512_mul_ps(_mm512_set1_ps(dmin_w), _mm512_cvtepi32_ps(_mm512_srli_epi32(sc_raw, 4)));
                let da_sc = _mm512_mul_ps(da_v, dl_16);
                mins[r] = _mm512_fmadd_ps(_mm512_mul_ps(da_v, dh_16), bs_v, mins[r]);
                let mut a = accs[r];
                for sg in 0..2usize {
                    let q = _mm256_loadu_si256(block.qs.as_ptr().add(sg * 32) as *const __m256i);
                    let q0 = _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_and_si256(q, m3)),
                        _mm256_and_si256(_mm256_srli_epi16(q, 2), m3),
                        1,
                    );
                    let q1 = _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q, 4), m3)),
                        _mm256_and_si256(_mm256_srli_epi16(q, 6), m3),
                        1,
                    );
                    let p0 = _mm512_dpbusd_epi32(zero, q0, xs[sg * 2]);
                    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_permutexvar_ps(perms[sg * 2], da_sc), a);
                    let p1 = _mm512_dpbusd_epi32(zero, q1, xs[sg * 2 + 1]);
                    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_permutexvar_ps(perms[sg * 2 + 1], da_sc), a);
                }
                accs[r] = a;
            }
        }
        for r in 0..DECODE_ROWS {
            dst.write(first + r, crate::simd::hsum512(accs[r]) - crate::simd::hsum512(mins[r]));
        }
        first += DECODE_ROWS;
    }
    for row in first..rows.end {
        let mut a = _mm512_setzero_ps();
        let mut m = _mm512_setzero_ps();
        for b in 0..bpr {
            let block = blocks.get_unchecked(row * bpr + b);
            let base = b * QK_K;
            let da_v = _mm512_permutexvar_ps(perm_dup2, _mm512_castps256_ps512(_mm256_loadu_ps(d_ptr.add(b * 8))));
            let bs_v = _mm512_cvtepi32_ps(_mm512_loadu_si512(bs_ptr.add(b * 16) as *const __m512i));
            let d_w = crate::simd::f16_to_f32_f16c(block.d);
            let dmin_w = crate::simd::f16_to_f32_f16c(block.dmin);
            let sc_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(block.scales.as_ptr() as *const __m128i));
            let dl_16 = _mm512_mul_ps(_mm512_set1_ps(d_w), _mm512_cvtepi32_ps(_mm512_and_si512(sc_raw, m_f)));
            let dh_16 = _mm512_mul_ps(_mm512_set1_ps(dmin_w), _mm512_cvtepi32_ps(_mm512_srli_epi32(sc_raw, 4)));
            let da_sc = _mm512_mul_ps(da_v, dl_16);
            m = _mm512_fmadd_ps(_mm512_mul_ps(da_v, dh_16), bs_v, m);
            for sg in 0..2usize {
                let q = _mm256_loadu_si256(block.qs.as_ptr().add(sg * 32) as *const __m256i);
                let q0 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_and_si256(q, m3)),
                    _mm256_and_si256(_mm256_srli_epi16(q, 2), m3),
                    1,
                );
                let q1 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q, 4), m3)),
                    _mm256_and_si256(_mm256_srli_epi16(q, 6), m3),
                    1,
                );
                let x0 = _mm512_loadu_si512(x_ptr.add(base + sg * 128) as *const __m512i);
                let p0 = _mm512_dpbusd_epi32(zero, q0, x0);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_permutexvar_ps(perms[sg * 2], da_sc), a);
                let x1 = _mm512_loadu_si512(x_ptr.add(base + sg * 128 + 64) as *const __m512i);
                let p1 = _mm512_dpbusd_epi32(zero, q1, x1);
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_permutexvar_ps(perms[sg * 2 + 1], da_sc), a);
            }
        }
        dst.write(row, crate::simd::hsum512(a) - crate::simd::hsum512(m));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_chunk_q2k_avx512(
    r0: usize,
    rcnt: usize,
    k: usize,
    n: usize,
    qs: &[i8],
    d: &[f32],
    bs16: &[i32],
    _bs32: &[i32],
    blocks: &[BlockQ2KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    let m_f = _mm512_set1_epi32(0x0F);
    let zero = _mm512_setzero_si512();
    let perm_dup2 = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let perms = vnni_perm_16();
    let b32 = k / QK8_0;
    let b16 = k / 16;
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs16.as_ptr();
    macro_rules! run {
        ($cnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); VNNI_MR];
                let mut mins = [_mm512_setzero_ps(); VNNI_MR];
                let mut da_sc = [_mm512_setzero_ps(); VNNI_MR];
                for (b, block) in row_blocks.iter().enumerate() {
                    let d_w = crate::simd::f16_to_f32_f16c(block.d);
                    let dmin_w = crate::simd::f16_to_f32_f16c(block.dmin);
                    let sc_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(block.scales.as_ptr() as *const __m128i));
                    let dl_16 = _mm512_mul_ps(_mm512_set1_ps(d_w), _mm512_cvtepi32_ps(_mm512_and_si512(sc_raw, m_f)));
                    let dh_16 = _mm512_mul_ps(_mm512_set1_ps(dmin_w), _mm512_cvtepi32_ps(_mm512_srli_epi32(sc_raw, 4)));
                    for r in 0..$cnt {
                        let rr = r0 + r;
                        let da_v = _mm512_permutexvar_ps(
                            perm_dup2,
                            _mm512_castps256_ps512(_mm256_loadu_ps(d_ptr.add(rr * b32 + b * 8))),
                        );
                        let bs_v = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                            bs_ptr.add(rr * b16 + b * 16) as *const __m512i,
                        ));
                        da_sc[r] = _mm512_mul_ps(da_v, dl_16);
                        mins[r] = _mm512_fmadd_ps(_mm512_mul_ps(da_v, dh_16), bs_v, mins[r]);
                    }
                    let base = b * QK_K;
                    for sg in 0..2usize {
                        let q = _mm256_loadu_si256(block.qs.as_ptr().add(sg * 32) as *const __m256i);
                        let q0 = _mm512_inserti64x4(
                            _mm512_castsi256_si512(_mm256_and_si256(q, m3)),
                            _mm256_and_si256(_mm256_srli_epi16(q, 2), m3),
                            1,
                        );
                        let q1 = _mm512_inserti64x4(
                            _mm512_castsi256_si512(_mm256_and_si256(_mm256_srli_epi16(q, 4), m3)),
                            _mm256_and_si256(_mm256_srli_epi16(q, 6), m3),
                            1,
                        );
                        let off0 = base + sg * 128;
                        let off1 = off0 + 64;
                        for r in 0..$cnt {
                            let xr = x_ptr.add((r0 + r) * k);
                            let p0 = _mm512_dpbusd_epi32(zero, q0, _mm512_loadu_si512(xr.add(off0) as *const __m512i));
                            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_permutexvar_ps(perms[sg * 2], da_sc[r]), acc[r]);
                            let p1 = _mm512_dpbusd_epi32(zero, q1, _mm512_loadu_si512(xr.add(off1) as *const __m512i));
                            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_permutexvar_ps(perms[sg * 2 + 1], da_sc[r]), acc[r]);
                        }
                    }
                }
                for r in 0..$cnt {
                    dst.write(
                        (r0 + r) * n + row,
                        crate::simd::hsum512(acc[r]) - crate::simd::hsum512(mins[r]),
                    );
                }
            }
        }};
    }
    if rcnt == VNNI_MR {
        run!(VNNI_MR);
    } else {
        run!(rcnt);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_decode_q6k_avx512(
    _k: usize,
    qs: &[i8],
    d: &[f32],
    bs16: &[i32],
    _bs32: &[i32],
    blocks: &[BlockQ6KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let c32 = _mm512_set1_ps(32.0);
    let zero = _mm512_setzero_si512();
    let perm_dup2 = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let perms = vnni_perm_16();
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs16.as_ptr();

    let mut first = rows.start;
    while first + DECODE_ROWS <= rows.end {
        let mut accs = [_mm512_setzero_ps(); DECODE_ROWS];
        let mut mins = [_mm512_setzero_ps(); DECODE_ROWS];
        for b in 0..bpr {
            let base = b * QK_K;
            let da_v = _mm512_permutexvar_ps(perm_dup2, _mm512_castps256_ps512(_mm256_loadu_ps(d_ptr.add(b * 8))));
            let bs_v = _mm512_cvtepi32_ps(_mm512_loadu_si512(bs_ptr.add(b * 16) as *const __m512i));
            let xs = [
                _mm512_loadu_si512(x_ptr.add(base) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 64) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 128) as *const __m512i),
                _mm512_loadu_si512(x_ptr.add(base + 192) as *const __m512i),
            ];
            for r in 0..DECODE_ROWS {
                let row = first + r;
                let block = blocks.get_unchecked(row * bpr + b);
                prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
                let d_w = crate::simd::f16_to_f32_f16c(block.d);
                let sc_16 = _mm512_mul_ps(
                    _mm512_set1_ps(d_w),
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(block.scales.as_ptr() as *const __m128i))),
                );
                let da_sc = _mm512_mul_ps(da_v, sc_16);
                let bias_16 = _mm512_mul_ps(c32, sc_16);
                mins[r] = _mm512_fmadd_ps(_mm512_mul_ps(da_v, bias_16), bs_v, mins[r]);
                let mut a = accs[r];
                for sg in 0..2usize {
                    let ql0 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64) as *const __m256i);
                    let ql1 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64 + 32) as *const __m256i);
                    let qh = _mm256_loadu_si256(block.qh.as_ptr().add(sg * 32) as *const __m256i);
                    let q0_lo = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4));
                    let q0_hi = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4));
                    let q1_lo = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4));
                    let q1_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4));
                    let q0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0_lo), q0_hi, 1);
                    let q1 = _mm512_inserti64x4(_mm512_castsi256_si512(q1_lo), q1_hi, 1);
                    let p0 = _mm512_dpbusd_epi32(zero, q0, xs[sg * 2]);
                    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_permutexvar_ps(perms[sg * 2], da_sc), a);
                    let p1 = _mm512_dpbusd_epi32(zero, q1, xs[sg * 2 + 1]);
                    a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_permutexvar_ps(perms[sg * 2 + 1], da_sc), a);
                }
                accs[r] = a;
            }
        }
        for r in 0..DECODE_ROWS {
            dst.write(first + r, crate::simd::hsum512(accs[r]) - crate::simd::hsum512(mins[r]));
        }
        first += DECODE_ROWS;
    }
    for row in first..rows.end {
        let mut a = _mm512_setzero_ps();
        let mut m = _mm512_setzero_ps();
        for b in 0..bpr {
            let block = blocks.get_unchecked(row * bpr + b);
            let base = b * QK_K;
            let da_v = _mm512_permutexvar_ps(perm_dup2, _mm512_castps256_ps512(_mm256_loadu_ps(d_ptr.add(b * 8))));
            let bs_v = _mm512_cvtepi32_ps(_mm512_loadu_si512(bs_ptr.add(b * 16) as *const __m512i));
            let d_w = crate::simd::f16_to_f32_f16c(block.d);
            let sc_16 = _mm512_mul_ps(
                _mm512_set1_ps(d_w),
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(block.scales.as_ptr() as *const __m128i))),
            );
            let da_sc = _mm512_mul_ps(da_v, sc_16);
            let bias_16 = _mm512_mul_ps(c32, sc_16);
            m = _mm512_fmadd_ps(_mm512_mul_ps(da_v, bias_16), bs_v, m);
            for sg in 0..2usize {
                let ql0 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64 + 32) as *const __m256i);
                let qh = _mm256_loadu_si256(block.qh.as_ptr().add(sg * 32) as *const __m256i);
                let q0_lo = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4));
                let q0_hi = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4));
                let q1_lo = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4));
                let q1_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4));
                let q0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0_lo), q0_hi, 1);
                let q1 = _mm512_inserti64x4(_mm512_castsi256_si512(q1_lo), q1_hi, 1);
                let p0 = _mm512_dpbusd_epi32(zero, q0, _mm512_loadu_si512(x_ptr.add(base + sg * 128) as *const __m512i));
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_permutexvar_ps(perms[sg * 2], da_sc), a);
                let p1 = _mm512_dpbusd_epi32(zero, q1, _mm512_loadu_si512(x_ptr.add(base + sg * 128 + 64) as *const __m512i));
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_permutexvar_ps(perms[sg * 2 + 1], da_sc), a);
            }
        }
        dst.write(row, crate::simd::hsum512(a) - crate::simd::hsum512(m));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_chunk_q6k_avx512(
    r0: usize,
    rcnt: usize,
    k: usize,
    n: usize,
    qs: &[i8],
    d: &[f32],
    bs16: &[i32],
    _bs32: &[i32],
    blocks: &[BlockQ6KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let c32 = _mm512_set1_ps(32.0);
    let zero = _mm512_setzero_si512();
    let perm_dup2 = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let perms = vnni_perm_16();
    let b32 = k / QK8_0;
    let b16 = k / 16;
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs16.as_ptr();
    macro_rules! run {
        ($cnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); VNNI_MR];
                let mut mins = [_mm512_setzero_ps(); VNNI_MR];
                let mut da_sc = [_mm512_setzero_ps(); VNNI_MR];
                for (b, block) in row_blocks.iter().enumerate() {
                    let d_w = crate::simd::f16_to_f32_f16c(block.d);
                    let sc_16 = _mm512_mul_ps(
                        _mm512_set1_ps(d_w),
                        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(block.scales.as_ptr() as *const __m128i))),
                    );
                    let bias_16 = _mm512_mul_ps(c32, sc_16);
                    for r in 0..$cnt {
                        let rr = r0 + r;
                        let da_v = _mm512_permutexvar_ps(
                            perm_dup2,
                            _mm512_castps256_ps512(_mm256_loadu_ps(d_ptr.add(rr * b32 + b * 8))),
                        );
                        let bs_v = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                            bs_ptr.add(rr * b16 + b * 16) as *const __m512i,
                        ));
                        da_sc[r] = _mm512_mul_ps(da_v, sc_16);
                        mins[r] = _mm512_fmadd_ps(_mm512_mul_ps(da_v, bias_16), bs_v, mins[r]);
                    }
                    let base = b * QK_K;
                    for sg in 0..2usize {
                        let ql0 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64) as *const __m256i);
                        let ql1 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64 + 32) as *const __m256i);
                        let qh = _mm256_loadu_si256(block.qh.as_ptr().add(sg * 32) as *const __m256i);
                        let q0_lo = _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4));
                        let q0_hi = _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4));
                        let q1_lo = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4));
                        let q1_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4));
                        let q0 = _mm512_inserti64x4(_mm512_castsi256_si512(q0_lo), q0_hi, 1);
                        let q1 = _mm512_inserti64x4(_mm512_castsi256_si512(q1_lo), q1_hi, 1);
                        let off0 = base + sg * 128;
                        let off1 = off0 + 64;
                        for r in 0..$cnt {
                            let xr = x_ptr.add((r0 + r) * k);
                            let p0 = _mm512_dpbusd_epi32(zero, q0, _mm512_loadu_si512(xr.add(off0) as *const __m512i));
                            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_permutexvar_ps(perms[sg * 2], da_sc[r]), acc[r]);
                            let p1 = _mm512_dpbusd_epi32(zero, q1, _mm512_loadu_si512(xr.add(off1) as *const __m512i));
                            acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_permutexvar_ps(perms[sg * 2 + 1], da_sc[r]), acc[r]);
                        }
                    }
                }
                for r in 0..$cnt {
                    dst.write(
                        (r0 + r) * n + row,
                        crate::simd::hsum512(acc[r]) - crate::simd::hsum512(mins[r]),
                    );
                }
            }
        }};
    }
    if rcnt == VNNI_MR {
        run!(VNNI_MR);
    } else {
        run!(rcnt);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_decode_q8_0_avx512(
    _k: usize,
    qs: &[i8],
    d: &[f32],
    _bs16: &[i32],
    bs32: &[i32],
    blocks: &[BlockQ8_0Raw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let flip = _mm256_set1_epi8(0x80u8 as i8);
    let zero = _mm512_setzero_si512();
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs32.as_ptr();

    let mut first = rows.start;
    while first + DECODE_ROWS <= rows.end {
        let mut accs = [_mm512_setzero_ps(); DECODE_ROWS];
        let mut b = 0;
        while b + 2 <= bpr {
            let x64 = _mm512_loadu_si512(x_ptr.add(b * QK8_0) as *const __m512i);
            let da0 = *d_ptr.add(b);
            let da1 = *d_ptr.add(b + 1);
            let bias = _mm512_mask_blend_epi32(
                0x0100,
                _mm512_set1_epi32(*bs_ptr.add(b) << 7),
                _mm512_set1_epi32(*bs_ptr.add(b + 1) << 7),
            );
            for r in 0..DECODE_ROWS {
                let row = first + r;
                let b0 = blocks.get_unchecked(row * bpr + b);
                let b1 = blocks.get_unchecked(row * bpr + b + 1);
                prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
                prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b + 1));
                let w0 = _mm256_xor_si256(_mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i), flip);
                let w1 = _mm256_xor_si256(_mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i), flip);
                let wp = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                let p = _mm512_sub_epi32(hsum_i32_8x2(_mm512_dpbusd_epi32(zero, wp, x64)), bias);
                let s0 = da0 * crate::simd::f16_to_f32_f16c(b0.d);
                let s1 = da1 * crate::simd::f16_to_f32_f16c(b1.d);
                let s_vec = _mm512_mask_blend_ps(0x0100, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
                accs[r] = _mm512_fmadd_ps(_mm512_maskz_cvtepi32_ps(0x0101, p), s_vec, accs[r]);
            }
            b += 2;
        }
        if b < bpr {
            let x = _mm512_castsi256_si512(_mm256_loadu_si256(x_ptr.add(b * QK8_0) as *const __m256i));
            let da0 = *d_ptr.add(b);
            let bias0 = _mm512_set1_epi32(*bs_ptr.add(b) << 7);
            for r in 0..DECODE_ROWS {
                let row = first + r;
                let b0 = blocks.get_unchecked(row * bpr + b);
                let w0 = _mm256_xor_si256(_mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i), flip);
                let p = _mm512_sub_epi32(hsum_i32_8x2(_mm512_dpbusd_epi32(zero, _mm512_castsi256_si512(w0), x)), bias0);
                let s0 = da0 * crate::simd::f16_to_f32_f16c(b0.d);
                accs[r] = _mm512_fmadd_ps(_mm512_maskz_cvtepi32_ps(0x0001, p), _mm512_set1_ps(s0), accs[r]);
            }
        }
        for r in 0..DECODE_ROWS {
            dst.write(first + r, crate::simd::hsum512(accs[r]));
        }
        first += DECODE_ROWS;
    }
    for row in first..rows.end {
        let mut acc = _mm512_setzero_ps();
        let mut b = 0;
        while b + 2 <= bpr {
            let b0 = blocks.get_unchecked(row * bpr + b);
            let b1 = blocks.get_unchecked(row * bpr + b + 1);
            let w0 = _mm256_xor_si256(_mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i), flip);
            let w1 = _mm256_xor_si256(_mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i), flip);
            let wp = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
            let x64 = _mm512_loadu_si512(x_ptr.add(b * QK8_0) as *const __m512i);
            let bias = _mm512_mask_blend_epi32(
                0x0100,
                _mm512_set1_epi32(*bs_ptr.add(b) << 7),
                _mm512_set1_epi32(*bs_ptr.add(b + 1) << 7),
            );
            let p = _mm512_sub_epi32(hsum_i32_8x2(_mm512_dpbusd_epi32(zero, wp, x64)), bias);
            let s0 = *d_ptr.add(b) * crate::simd::f16_to_f32_f16c(b0.d);
            let s1 = *d_ptr.add(b + 1) * crate::simd::f16_to_f32_f16c(b1.d);
            let s_vec = _mm512_mask_blend_ps(0x0100, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
            acc = _mm512_fmadd_ps(_mm512_maskz_cvtepi32_ps(0x0101, p), s_vec, acc);
            b += 2;
        }
        if b < bpr {
            let b0 = blocks.get_unchecked(row * bpr + b);
            let w0 = _mm256_xor_si256(_mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i), flip);
            let x = _mm512_castsi256_si512(_mm256_loadu_si256(x_ptr.add(b * QK8_0) as *const __m256i));
            let p = _mm512_sub_epi32(
                hsum_i32_8x2(_mm512_dpbusd_epi32(zero, _mm512_castsi256_si512(w0), x)),
                _mm512_set1_epi32(*bs_ptr.add(b) << 7),
            );
            let s0 = *d_ptr.add(b) * crate::simd::f16_to_f32_f16c(b0.d);
            acc = _mm512_fmadd_ps(_mm512_maskz_cvtepi32_ps(0x0001, p), _mm512_set1_ps(s0), acc);
        }
        dst.write(row, crate::simd::hsum512(acc));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn vnni_chunk_q8_0_avx512(
    r0: usize,
    rcnt: usize,
    k: usize,
    n: usize,
    qs: &[i8],
    d: &[f32],
    _bs16: &[i32],
    bs32: &[i32],
    blocks: &[BlockQ8_0Raw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let flip = _mm256_set1_epi8(0x80u8 as i8);
    let zero = _mm512_setzero_si512();
    let x_ptr = qs.as_ptr();
    let d_ptr = d.as_ptr();
    let bs_ptr = bs32.as_ptr();
    macro_rules! run {
        ($cnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); VNNI_MR];
                let mut b = 0;
                while b + 2 <= bpr {
                    let b0 = &row_blocks[b];
                    let b1 = &row_blocks[b + 1];
                    let w0 = _mm256_xor_si256(_mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i), flip);
                    let w1 = _mm256_xor_si256(_mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i), flip);
                    let wp = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                    let dw0 = crate::simd::f16_to_f32_f16c(b0.d);
                    let dw1 = crate::simd::f16_to_f32_f16c(b1.d);
                    let off = b * QK8_0;
                    for r in 0..$cnt {
                        let rr = r0 + r;
                        let x64 = _mm512_loadu_si512(x_ptr.add(rr * k + off) as *const __m512i);
                        let bias = _mm512_mask_blend_epi32(
                            0x0100,
                            _mm512_set1_epi32(*bs_ptr.add(rr * bpr + b) << 7),
                            _mm512_set1_epi32(*bs_ptr.add(rr * bpr + b + 1) << 7),
                        );
                        let p = _mm512_sub_epi32(hsum_i32_8x2(_mm512_dpbusd_epi32(zero, wp, x64)), bias);
                        let s0 = *d_ptr.add(rr * bpr + b) * dw0;
                        let s1 = *d_ptr.add(rr * bpr + b + 1) * dw1;
                        let s_vec = _mm512_mask_blend_ps(0x0100, _mm512_set1_ps(s0), _mm512_set1_ps(s1));
                        acc[r] = _mm512_fmadd_ps(_mm512_maskz_cvtepi32_ps(0x0101, p), s_vec, acc[r]);
                    }
                    b += 2;
                }
                if b < bpr {
                    let b0 = &row_blocks[b];
                    let w0 = _mm256_xor_si256(_mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i), flip);
                    let dw0 = crate::simd::f16_to_f32_f16c(b0.d);
                    let off = b * QK8_0;
                    for r in 0..$cnt {
                        let rr = r0 + r;
                        let x = _mm512_castsi256_si512(_mm256_loadu_si256(x_ptr.add(rr * k + off) as *const __m256i));
                        let p = _mm512_sub_epi32(
                            hsum_i32_8x2(_mm512_dpbusd_epi32(zero, _mm512_castsi256_si512(w0), x)),
                            _mm512_set1_epi32(*bs_ptr.add(rr * bpr + b) << 7),
                        );
                        let s0 = *d_ptr.add(rr * bpr + b) * dw0;
                        acc[r] = _mm512_fmadd_ps(_mm512_maskz_cvtepi32_ps(0x0001, p), _mm512_set1_ps(s0), acc[r]);
                    }
                }
                for r in 0..$cnt {
                    dst.write((r0 + r) * n + row, crate::simd::hsum512(acc[r]));
                }
            }
        }};
    }
    if rcnt == VNNI_MR {
        run!(VNNI_MR);
    } else {
        run!(rcnt);
    }
}

/// Dedicated `m == 1` decode kernel for Q8_0 on AVX-512 (zero spill frame).
///
/// # Safety
/// Caller must have verified `avx512_available()` and row-disjointness.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[inline(never)]
unsafe fn fused_decode_q8_0_avx512(
    lhs: &[f32],
    blocks: &[BlockQ8_0Raw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let x_ptr = lhs.as_ptr();
    decode_rows_interleaved!(rows, dst, |row, b, acc| {
        let block = blocks.get_unchecked(row * bpr + b);
        prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
        let d = _mm512_set1_ps(crate::simd::f16_to_f32_f16c(block.d));
        let lo = _mm_loadu_si128(block.qs.as_ptr() as *const __m128i);
        let hi = _mm_loadu_si128(block.qs.as_ptr().add(16) as *const __m128i);
        let w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), d);
        let w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), d);
        let p = x_ptr.add(b * QK8_0);
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(p), w0, acc);
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), w1, acc);
    }, bpr, blocks.len());
}

/// # Safety
/// Caller must have verified `avx512_available()` and row-disjointness.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn fused_chunk_q8_0_avx512(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ8_0Raw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    macro_rules! run_q8_0 {
        ($mcnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); 8];
                for (b, block) in row_blocks.iter().enumerate() {
                    let d = _mm512_set1_ps(crate::simd::f16_to_f32_f16c(block.d));
                    let lo = _mm_loadu_si128(block.qs.as_ptr() as *const __m128i);
                    let hi = _mm_loadu_si128(block.qs.as_ptr().add(16) as *const __m128i);
                    let w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), d);
                    let w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), d);
                    let col = b * QK8_0;
                    for i in 0..$mcnt {
                        let p = lhs.as_ptr().add(i * k + col);
                        acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p), w0, acc[i]);
                        acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), w1, acc[i]);
                    }
                }
                for (i, &a) in acc.iter().enumerate().take($mcnt) {
                    dst.write(i * n + row, crate::simd::hsum512(a));
                }
            }
        }};
    }
    if m == 8 {
        run_q8_0!(8);
    } else {
        run_q8_0!(m);
    }
}

/// Dedicated `m == 1` decode kernel for Q2_K on AVX-512 (zero spill frame).
///
/// # Safety
/// See [`fused_decode_q8_0_avx512`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[inline(never)]
unsafe fn fused_decode_q2k_avx512(
    lhs: &[f32],
    blocks: &[BlockQ2KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    let x_ptr = lhs.as_ptr();
    decode_rows_interleaved!(rows, dst, |row, b, acc| {
        let block = blocks.get_unchecked(row * bpr + b);
        prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
        let d = crate::simd::f16_to_f32_f16c(block.d);
        let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
        let base = b * QK_K;
        for sg in 0..2usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(sg * 32) as *const __m256i);
            let xf = [
                _mm256_and_si256(x, m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 2), m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 4), m3),
                _mm256_and_si256(_mm256_srli_epi16(x, 6), m3),
            ];
            for j in 0..8usize {
                let sc = block.scales[sg * 8 + j];
                let bytes = if j % 2 == 0 {
                    _mm256_castsi256_si128(xf[j / 2])
                } else {
                    _mm256_extracti128_si256(xf[j / 2], 1)
                };
                let w = _mm512_fmsub_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)),
                    _mm512_set1_ps(d * (sc & 0xF) as f32),
                    _mm512_set1_ps(dmin * (sc >> 4) as f32),
                );
                let p = x_ptr.add(base + sg * 128 + 16 * j);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(p), w, acc);
            }
        }
    }, bpr, blocks.len());
}

/// # Safety
/// See [`fused_chunk_q8_0_avx512`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn fused_chunk_q2k_avx512(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ2KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    macro_rules! run_q2k {
        ($mcnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); 8];
                for (b, block) in row_blocks.iter().enumerate() {
                    let d = crate::simd::f16_to_f32_f16c(block.d);
                    let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
                    let base = b * QK_K;
                    for sg in 0..2usize {
                        let x = _mm256_loadu_si256(block.qs.as_ptr().add(sg * 32) as *const __m256i);
                        let xf = [
                            _mm256_and_si256(x, m3),
                            _mm256_and_si256(_mm256_srli_epi16(x, 2), m3),
                            _mm256_and_si256(_mm256_srli_epi16(x, 4), m3),
                            _mm256_and_si256(_mm256_srli_epi16(x, 6), m3),
                        ];
                        for j in 0..8usize {
                            let sc = block.scales[sg * 8 + j];
                            let bytes = if j % 2 == 0 {
                                _mm256_castsi256_si128(xf[j / 2])
                            } else {
                                _mm256_extracti128_si256(xf[j / 2], 1)
                            };
                            let w = _mm512_fmsub_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(bytes)),
                                _mm512_set1_ps(d * (sc & 0xF) as f32),
                                _mm512_set1_ps(dmin * (sc >> 4) as f32),
                            );
                            let col = base + sg * 128 + 16 * j;
                            for i in 0..$mcnt {
                                let p = lhs.as_ptr().add(i * k + col);
                                acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p), w, acc[i]);
                            }
                        }
                    }
                }
                for (i, &a) in acc.iter().enumerate().take($mcnt) {
                    dst.write(i * n + row, crate::simd::hsum512(a));
                }
            }
        }};
    }
    if m == 8 {
        run_q2k!(8);
    } else {
        run_q2k!(m);
    }
}

/// Dedicated `m == 1` decode kernel for Q4_K on AVX-512 (zero spill frame).
///
/// # Safety
/// See [`fused_decode_q8_0_avx512`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[inline(never)]
unsafe fn fused_decode_q4k_avx512(
    lhs: &[f32],
    blocks: &[BlockQ4KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let x_ptr = lhs.as_ptr();
    decode_rows_interleaved!(rows, dst, |row, b, acc| {
        let block = blocks.get_unchecked(row * bpr + b);
        prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
        let d = crate::simd::f16_to_f32_f16c(block.d);
        let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
        let (sc, mn) = q4k_scales_mins(&block.scales);
        let base = b * QK_K;
        for c in 0..4usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
            let lo = _mm256_and_si256(x, mf);
            let hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mf);

            let d0 = _mm512_set1_ps(d * sc[2 * c] as f32);
            let m0v = _mm512_set1_ps(dmin * mn[2 * c] as f32);
            let w0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(lo))), d0, m0v);
            let w1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(lo, 1))), d0, m0v);
            let p0 = x_ptr.add(base + 64 * c);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p0), w0, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p0.add(16)), w1, acc);

            let d1 = _mm512_set1_ps(d * sc[2 * c + 1] as f32);
            let m1v = _mm512_set1_ps(dmin * mn[2 * c + 1] as f32);
            let w2 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(hi))), d1, m1v);
            let w3 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(hi, 1))), d1, m1v);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p0.add(32)), w2, acc);
            acc = _mm512_fmadd_ps(_mm512_loadu_ps(p0.add(48)), w3, acc);
        }
    }, bpr, blocks.len());
}

/// # Safety
/// See [`fused_chunk_q8_0_avx512`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn fused_chunk_q4k_avx512(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ4KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    macro_rules! run_q4k {
        ($mcnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); 8];
                for (b, block) in row_blocks.iter().enumerate() {
                    let d = crate::simd::f16_to_f32_f16c(block.d);
                    let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
                    let (sc, mn) = q4k_scales_mins(&block.scales);
                    let base = b * QK_K;
                    for c in 0..4usize {
                        let x = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
                        let lo = _mm256_and_si256(x, mf);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mf);

                        let d0 = _mm512_set1_ps(d * sc[2 * c] as f32);
                        let m0v = _mm512_set1_ps(dmin * mn[2 * c] as f32);
                        let w0 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(lo))), d0, m0v);
                        let w1 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(lo, 1))), d0, m0v);
                        let col0 = base + 64 * c;
                        for i in 0..$mcnt {
                            let p = lhs.as_ptr().add(i * k + col0);
                            acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p), w0, acc[i]);
                            acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), w1, acc[i]);
                        }

                        let d1 = _mm512_set1_ps(d * sc[2 * c + 1] as f32);
                        let m1v = _mm512_set1_ps(dmin * mn[2 * c + 1] as f32);
                        let w2 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(hi))), d1, m1v);
                        let w3 = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(hi, 1))), d1, m1v);
                        let col1 = col0 + 32;
                        for i in 0..$mcnt {
                            let p = lhs.as_ptr().add(i * k + col1);
                            acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p), w2, acc[i]);
                            acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), w3, acc[i]);
                        }
                    }
                }
                for (i, &a) in acc.iter().enumerate().take($mcnt) {
                    dst.write(i * n + row, crate::simd::hsum512(a));
                }
            }
        }};
    }
    if m == 8 {
        run_q4k!(8);
    } else {
        run_q4k!(m);
    }
}

/// Dedicated `m == 1` decode kernel for Q5_K on AVX-512 (zero spill frame,
/// bit-identical to `to_float` + `dot_row_avx512`).
///
/// # Safety
/// AVX-512 must be available and output columns must be disjoint.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[inline(never)]
unsafe fn fused_decode_q5k_avx512(
    lhs: &[f32],
    blocks: &[BlockQ5KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let one = _mm256_set1_epi8(1);
    let x_ptr = lhs.as_ptr();
    decode_rows_interleaved!(rows, dst, |row, b, acc| {
        let block = blocks.get_unchecked(row * bpr + b);
        prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
        let d = crate::simd::f16_to_f32_f16c(block.d);
        let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
        let (sc, mn) = q4k_scales_mins(&block.scales);
        let mut qh = _mm256_loadu_si256(block.qh.as_ptr() as *const __m256i);
        let base = b * QK_K;
        for c in 0..4usize {
            let x = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
            for r in 0..2usize {
                let nib = if r == 0 {
                    _mm256_and_si256(x, mf)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(x, 4), mf)
                };
                let xv = _mm256_or_si256(nib, _mm256_slli_epi16(_mm256_and_si256(qh, one), 4));
                qh = _mm256_srli_epi16(qh, 1);
                let d1 = _mm512_set1_ps(d * sc[2 * c + r] as f32);
                let m1 = _mm512_set1_ps(dmin * mn[2 * c + r] as f32);
                let w0 = _mm512_sub_ps(
                    _mm512_mul_ps(d1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(xv)))),
                    m1,
                );
                let w1 = _mm512_sub_ps(
                    _mm512_mul_ps(d1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(xv, 1)))),
                    m1,
                );
                let p = x_ptr.add(base + 64 * c + 32 * r);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(p), w0, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), w1, acc);
            }
        }
    }, bpr, blocks.len());
}

/// Multi-row Q5_K chunk kernel on AVX-512 (bit-identical to `to_float` + `dot_row_avx512`).
///
/// # Safety
/// AVX-512 must be available and output columns must be disjoint.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn fused_chunk_q5k_avx512(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ5KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let mf = _mm256_set1_epi8(0x0F);
    let one = _mm256_set1_epi8(1);
    macro_rules! run_q5k {
        ($mcnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); 8];
                for (b, block) in row_blocks.iter().enumerate() {
                    let d = crate::simd::f16_to_f32_f16c(block.d);
                    let dmin = crate::simd::f16_to_f32_f16c(block.dmin);
                    let (sc, mn) = q4k_scales_mins(&block.scales);
                    let mut qh = _mm256_loadu_si256(block.qh.as_ptr() as *const __m256i);
                    let base = b * QK_K;
                    for c in 0..4usize {
                        let x = _mm256_loadu_si256(block.qs.as_ptr().add(c * 32) as *const __m256i);
                        for r in 0..2usize {
                            let nib = if r == 0 {
                                _mm256_and_si256(x, mf)
                            } else {
                                _mm256_and_si256(_mm256_srli_epi16(x, 4), mf)
                            };
                            let xv = _mm256_or_si256(nib, _mm256_slli_epi16(_mm256_and_si256(qh, one), 4));
                            qh = _mm256_srli_epi16(qh, 1);
                            let d1 = _mm512_set1_ps(d * sc[2 * c + r] as f32);
                            let m1 = _mm512_set1_ps(dmin * mn[2 * c + r] as f32);
                            let w0 = _mm512_sub_ps(
                                _mm512_mul_ps(d1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(xv)))),
                                m1,
                            );
                            let w1 = _mm512_sub_ps(
                                _mm512_mul_ps(d1, _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(xv, 1)))),
                                m1,
                            );
                            let col = base + 64 * c + 32 * r;
                            for i in 0..$mcnt {
                                let p = lhs.as_ptr().add(i * k + col);
                                acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p), w0, acc[i]);
                                acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), w1, acc[i]);
                            }
                        }
                    }
                }
                for (i, &a) in acc.iter().enumerate().take($mcnt) {
                    dst.write(i * n + row, crate::simd::hsum512(a));
                }
            }
        }};
    }
    if m == 8 {
        run_q5k!(8);
    } else {
        run_q5k!(m);
    }
}

/// Dedicated `m == 1` decode kernel for Q6_K on AVX-512 (zero spill frame,
/// hoisted 256-bit `ql`/`qh` loads, bit-identical to the generic SIMD dot).
///
/// # Safety
/// AVX-512 must be available and output columns must be disjoint.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[inline(never)]
unsafe fn fused_decode_q6k_avx512(
    lhs: &[f32],
    blocks: &[BlockQ6KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let bias8 = _mm256_set1_epi8(32);
    let x_ptr = lhs.as_ptr();
    decode_rows_interleaved!(rows, dst, |row, b, acc| {
        let block = blocks.get_unchecked(row * bpr + b);
        prefetch_block(blocks.as_ptr().wrapping_add((row + DECODE_ROWS) * bpr + b));
        let d = crate::simd::f16_to_f32_f16c(block.d);
        let base = b * QK_K;
        for sg in 0..2usize {
            let ql0 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64 + 32) as *const __m256i);
            let qh = _mm256_loadu_si256(block.qh.as_ptr().add(sg * 32) as *const __m256i);
            let qv = [
                _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4)),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4),
                    ),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4),
                    ),
                    bias8,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                        _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4),
                    ),
                    bias8,
                ),
            ];
            for (j, &q) in qv.iter().enumerate() {
                let s0 = _mm512_set1_ps(d * block.scales[sg * 8 + 2 * j] as f32);
                let s1 = _mm512_set1_ps(d * block.scales[sg * 8 + 2 * j + 1] as f32);
                let w0 = _mm512_mul_ps(s0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q))));
                let w1 = _mm512_mul_ps(s1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q, 1))));
                let p = x_ptr.add(base + sg * 128 + 32 * j);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(p), w0, acc);
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), w1, acc);
            }
        }
    }, bpr, blocks.len());
}

/// Q6_K dequantization follows candle's `(d * scale) * signed_value`,
/// with two rounded multiplications before the dot's FMA. Visit groups in
/// contiguous value order, matching the generic dequantized-row SIMD dot.
///
/// # Safety
/// AVX-512 must be available and output columns must be disjoint.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn fused_chunk_q6k_avx512(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ6KRaw],
    bpr: usize,
    rows: std::ops::Range<usize>,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;
    let m4 = _mm256_set1_epi8(15);
    let m2 = _mm256_set1_epi8(3);
    let bias8 = _mm256_set1_epi8(32);
    macro_rules! run_q6k {
        ($mcnt:expr) => {{
            for row in rows {
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut acc = [_mm512_setzero_ps(); 8];
                for (b, block) in row_blocks.iter().enumerate() {
                    let d = crate::simd::f16_to_f32_f16c(block.d);
                    let base = b * QK_K;
                    for sg in 0..2usize {
                        let ql0 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64) as *const __m256i);
                        let ql1 = _mm256_loadu_si256(block.ql.as_ptr().add(sg * 64 + 32) as *const __m256i);
                        let qh = _mm256_loadu_si256(block.qh.as_ptr().add(sg * 32) as *const __m256i);
                        let qv = [
                            _mm256_sub_epi8(
                                _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4)),
                                bias8,
                            ),
                            _mm256_sub_epi8(
                                _mm256_or_si256(
                                    _mm256_and_si256(ql1, m4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4),
                                ),
                                bias8,
                            ),
                            _mm256_sub_epi8(
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4),
                                ),
                                bias8,
                            ),
                            _mm256_sub_epi8(
                                _mm256_or_si256(
                                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4),
                                ),
                                bias8,
                            ),
                        ];
                        for (j, &q) in qv.iter().enumerate() {
                            let s0 = _mm512_set1_ps(d * block.scales[sg * 8 + 2 * j] as f32);
                            let s1 = _mm512_set1_ps(d * block.scales[sg * 8 + 2 * j + 1] as f32);
                            let w0 = _mm512_mul_ps(s0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q))));
                            let w1 = _mm512_mul_ps(s1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q, 1))));
                            let col = base + sg * 128 + 32 * j;
                            for i in 0..$mcnt {
                                let p = lhs.as_ptr().add(i * k + col);
                                acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p), w0, acc[i]);
                                acc[i] = _mm512_fmadd_ps(_mm512_loadu_ps(p.add(16)), w1, acc[i]);
                            }
                        }
                    }
                }
                for (i, &a) in acc.iter().enumerate().take($mcnt) {
                    dst.write(i * n + row, crate::simd::hsum512(a));
                }
            }
        }};
    }
    if m == 8 {
        run_q6k!(8);
    } else {
        run_q6k!(m);
    }
}

// ─── NEON row kernels (aarch64) ───────────────────────────────────────────
//
// Same fused design as the AVX2 kernels, on 128-bit vectors (4 f32 lanes).
// NEON is baseline on AArch64, so no `#[target_feature]` attribute is
// needed.  Widen-and-dot helpers keep the per-block code readable.
//
// `fmla` (`vfmaq_f32`) fuses the multiply-add with a single rounding; the
// dequant `d1·q − m1` is computed as `fmla(−m1, q, d1)` — one fused op,
// mirroring the AVX2 `fmsub`.

/// # Safety
/// Caller must have verified NEON availability (always true on aarch64) and
/// row-disjointness (see [`try_fused`]).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn fused_row_q8_0_neon(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ8_0Raw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;

    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [vdupq_n_f32(0.0); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            let d4 = vdupq_n_f32(d);
            // 32 i8 → four f32x4 (sign-extend through i16/i32).
            let lo = vld1q_s8(block.qs.as_ptr().add(0));
            let hi = vld1q_s8(block.qs.as_ptr().add(16));
            let w0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(lo))))), d4);
            let w1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vget_low_s8(lo))))), d4);
            let w2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_high_s8(lo))))), d4);
            let w3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vget_high_s8(lo))))), d4);
            let w4 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(hi))))), d4);
            let w5 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vget_low_s8(hi))))), d4);
            let w6 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_high_s8(hi))))), d4);
            let w7 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vget_high_s8(hi))))), d4);
            let base = b * QK8_0;
            for i in 0..mcnt {
                let a = lhs[(m0 + i) * k + base..].as_ptr();
                let a0 = vld1q_f32(a);
                let a1 = vld1q_f32(a.add(4));
                let a2 = vld1q_f32(a.add(8));
                let a3 = vld1q_f32(a.add(12));
                let a4 = vld1q_f32(a.add(16));
                let a5 = vld1q_f32(a.add(20));
                let a6 = vld1q_f32(a.add(24));
                let a7 = vld1q_f32(a.add(28));
                acc[i] = vfmaq_f32(acc[i], a0, w0);
                acc[i] = vfmaq_f32(acc[i], a1, w1);
                acc[i] = vfmaq_f32(acc[i], a2, w2);
                acc[i] = vfmaq_f32(acc[i], a3, w3);
                acc[i] = vfmaq_f32(acc[i], a4, w4);
                acc[i] = vfmaq_f32(acc[i], a5, w5);
                acc[i] = vfmaq_f32(acc[i], a6, w6);
                acc[i] = vfmaq_f32(acc[i], a7, w7);
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i (see
            // `crate::simd`); disjoint per row.
            dst.write((m0 + i) * n + row, crate::simd::hsum128(*acc_i));
        }
        m0 += MTILE;
    }
}

/// # Safety
/// See [`fused_row_q8_0_neon`].
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn fused_row_q2k_neon(
    m: usize,
    _k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ2KRaw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;

    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [vdupq_n_f32(0.0); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            let dmin = f16::from_le_bytes(block.dmin).to_f32();
            let base = b * QK_K;
            for sg in 0..2usize {
                // Two 16-byte halves of the 32-byte super-group.  Byte `t`
                // of the super-group holds values {t, t+32, t+64, t+96} in
                // fields 0,2,4,6 — so the k-th field of byte t is value
                // t + 32k.  NEON's byte-lane shift extracts a field with
                // `(x >> 2k) & 3` directly (the AVX2 version needs 16-bit
                // lanes because x86 has no byte-lane shift).
                let x0 = vld1q_u8(block.qs[sg * 32..sg * 32 + 16].as_ptr());
                let x1 = vld1q_u8(block.qs[sg * 32 + 16..sg * 32 + 32].as_ptr());
                let m3 = vdupq_n_u8(3);
                // `vshrq_n_u8` needs a const shift in 1..=8 (0 is invalid),
                // so the four fields are expanded as literals (macro_rules
                // keeps `$sh` constant at the call site).
                macro_rules! fields {
                    (0) => {{
                        (vandq_u8(x0, m3), vandq_u8(x1, m3))
                    }};
                    ($sh:literal) => {{
                        (
                            vandq_u8(vshrq_n_u8(x0, $sh), m3),
                            vandq_u8(vshrq_n_u8(x1, $sh), m3),
                        )
                    }};
                }
                let (f0_0, f1_0) = fields!(0);
                let (f0_1, f1_1) = fields!(2);
                let (f0_2, f1_2) = fields!(4);
                let (f0_3, f1_3) = fields!(6);
                let f0s = [f0_0, f0_1, f0_2, f0_3];
                let f1s = [f1_0, f1_1, f1_2, f1_3];
                for k in 0..4usize {
                    // 16 u8 lanes: values [32k..32k+16) (from x0) and
                    // [32k+16..32k+32) (from x1).
                    let f0 = f0s[k];
                    let f1 = f1s[k];
                    for h in 0..2usize {
                        // Sub-group j = 2k + h covers 16 values with scale
                        // byte sg*8 + j; y = d·(sc&0xF)·q − dmin·(sc>>4).
                        let sc = block.scales[sg * 8 + 2 * k + h];
                        let d1 = d * (sc & 0xF) as f32;
                        let m1 = dmin * (sc >> 4) as f32;
                        let fv = if h == 0 { f0 } else { f1 };
                        let neg_m1 = vdupq_n_f32(-m1);
                        // 16 u8 → two f32x4, dequantized in registers.
                        let w0 = vmlaq_n_f32(
                            neg_m1,
                            vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(fv))))),
                            d1,
                        );
                        let w1 = vmlaq_n_f32(
                            neg_m1,
                            vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(vget_low_u8(fv))))),
                            d1,
                        );
                        let w2 = vmlaq_n_f32(
                            neg_m1,
                            vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vget_high_u8(fv))))),
                            d1,
                        );
                        let w3 = vmlaq_n_f32(
                            neg_m1,
                            vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(vget_high_u8(fv))))),
                            d1,
                        );
                        let a = base + sg * 128 + 32 * k + 16 * h;
                        for i in 0..mcnt {
                            // NB: `_k` is the row length — the inner `k`
                            // (0..4) shadows it, so the stride must use `_k`.
                            let p = lhs[(m0 + i) * _k + a..].as_ptr();
                            acc[i] = vfmaq_f32(acc[i], vld1q_f32(p), w0);
                            acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(4)), w1);
                            acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(8)), w2);
                            acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(12)), w3);
                        }
                    }
                }
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per row.
            dst.write((m0 + i) * n + row, crate::simd::hsum128(*acc_i));
        }
        m0 += MTILE;
    }
}

/// # Safety
/// See [`fused_row_q8_0_neon`].
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn fused_row_q4k_neon(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ4KRaw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;

    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let mf = vdupq_n_u8(0x0F);
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [vdupq_n_f32(0.0); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            let dmin = f16::from_le_bytes(block.dmin).to_f32();
            let base = b * QK_K;
            for c in 0..4usize {
                // 32 bytes = 64 values.  Low nibbles = values [64c, 64c+32)
                // with scale pair 2c; high nibbles = [64c+32, 64c+64) with
                // scale pair 2c+1 (mirrors the AVX2 kernel).
                let x0 = vld1q_u8(block.qs[c * 32..c * 32 + 16].as_ptr());
                let x1 = vld1q_u8(block.qs[c * 32 + 16..c * 32 + 32].as_ptr());
                let lo0 = vandq_u8(x0, mf);
                let lo1 = vandq_u8(x1, mf);
                let hi0 = vandq_u8(vshrq_n_u8(x0, 4), mf);
                let hi1 = vandq_u8(vshrq_n_u8(x1, 4), mf);
                for r in 0..2usize {
                    let (sc, m) = q4k_scale_min(&block.scales, 2 * c + r);
                    let d1 = d * sc as f32;
                    let m1 = dmin * m as f32;
                    let neg_m1 = vdupq_n_f32(-m1);
                    let (e0, e1) = if r == 0 { (lo0, lo1) } else { (hi0, hi1) };
                    // 32 u8 → four f32x4, dequantized in registers.
                    let w0 = vmlaq_n_f32(
                        neg_m1,
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(e0))))),
                        d1,
                    );
                    let w1 = vmlaq_n_f32(
                        neg_m1,
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(vget_low_u8(e0))))),
                        d1,
                    );
                    let w2 = vmlaq_n_f32(
                        neg_m1,
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vget_high_u8(e0))))),
                        d1,
                    );
                    let w3 = vmlaq_n_f32(
                        neg_m1,
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(vget_high_u8(e0))))),
                        d1,
                    );
                    let w4 = vmlaq_n_f32(
                        neg_m1,
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(e1))))),
                        d1,
                    );
                    let w5 = vmlaq_n_f32(
                        neg_m1,
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(vget_low_u8(e1))))),
                        d1,
                    );
                    let w6 = vmlaq_n_f32(
                        neg_m1,
                        vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vget_high_u8(e1))))),
                        d1,
                    );
                    let w7 = vmlaq_n_f32(
                        neg_m1,
                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(vmovl_u8(vget_high_u8(e1))))),
                        d1,
                    );
                    let a = base + 64 * c + 32 * r;
                    for i in 0..mcnt {
                        let p = lhs[(m0 + i) * k + a..].as_ptr();
                        acc[i] = vfmaq_f32(acc[i], vld1q_f32(p), w0);
                        acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(4)), w1);
                        acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(8)), w2);
                        acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(12)), w3);
                        acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(16)), w4);
                        acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(20)), w5);
                        acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(24)), w6);
                        acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(28)), w7);
                    }
                }
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per row.
            dst.write((m0 + i) * n + row, crate::simd::hsum128(*acc_i));
        }
        m0 += MTILE;
    }
}

/// Q5_K on NEON, bit-identical to candle's dequantized row followed by
/// `dot_row_neon`. The separate multiply and subtraction are intentional:
/// fusing them into `vmlaq_n_f32` would change the dequantization rounding.
/// Each output keeps one four-lane FMA accumulator in ascending column order.
///
/// # Safety
/// See [`fused_row_q8_0_neon`].
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_row_q5k_neon(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[BlockQ5KRaw],
    blocks_per_row: usize,
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;
    const MTILE: usize = 4;
    let row_blocks = &blocks[row * blocks_per_row..(row + 1) * blocks_per_row];
    let mf = vdupq_n_u8(0x0f);
    let one = vdupq_n_u8(1);
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [vdupq_n_f32(0.0); MTILE];
        for (b, block) in row_blocks.iter().enumerate() {
            let d = f16::from_le_bytes(block.d).to_f32();
            let dmin = f16::from_le_bytes(block.dmin).to_f32();
            let mut qh0 = vld1q_u8(block.qh.as_ptr());
            let mut qh1 = vld1q_u8(block.qh.as_ptr().add(16));
            for c in 0..4usize {
                let x0 = vld1q_u8(block.qs[c * 32..c * 32 + 16].as_ptr());
                let x1 = vld1q_u8(block.qs[c * 32 + 16..c * 32 + 32].as_ptr());
                for r in 0..2usize {
                    let (e0, e1) = if r == 0 {
                        (vandq_u8(x0, mf), vandq_u8(x1, mf))
                    } else {
                        (vandq_u8(vshrq_n_u8(x0, 4), mf), vandq_u8(vshrq_n_u8(x1, 4), mf))
                    };
                    let e0 = vorrq_u8(e0, vshlq_n_u8(vandq_u8(qh0, one), 4));
                    let e1 = vorrq_u8(e1, vshlq_n_u8(vandq_u8(qh1, one), 4));
                    qh0 = vshrq_n_u8(qh0, 1);
                    qh1 = vshrq_n_u8(qh1, 1);
                    let (sc, mn) = q4k_scale_min(&block.scales, 2 * c + r);
                    let d1 = d * sc as f32;
                    let m1 = vdupq_n_f32(dmin * mn as f32);
                    let deq = |q: uint32x4_t| vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(q), d1), m1);
                    let q00 = vmovl_u8(vget_low_u8(e0));
                    let q01 = vmovl_u8(vget_high_u8(e0));
                    let q10 = vmovl_u8(vget_low_u8(e1));
                    let q11 = vmovl_u8(vget_high_u8(e1));
                    let w = [
                        deq(vmovl_u16(vget_low_u16(q00))),
                        deq(vmovl_u16(vget_high_u16(q00))),
                        deq(vmovl_u16(vget_low_u16(q01))),
                        deq(vmovl_u16(vget_high_u16(q01))),
                        deq(vmovl_u16(vget_low_u16(q10))),
                        deq(vmovl_u16(vget_high_u16(q10))),
                        deq(vmovl_u16(vget_low_u16(q11))),
                        deq(vmovl_u16(vget_high_u16(q11))),
                    ];
                    let a = b * QK_K + 64 * c + 32 * r;
                    for i in 0..mcnt {
                        let p = lhs[(m0 + i) * k + a..].as_ptr();
                        for (j, w) in w.iter().enumerate() {
                            acc[i] = vfmaq_f32(acc[i], vld1q_f32(p.add(4 * j)), *w);
                        }
                    }
                }
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            dst.write((m0 + i) * n + row, crate::simd::hsum128(*acc_i));
        }
        m0 += MTILE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::k_quants::{BlockQ2K, BlockQ4K, BlockQ5K, BlockQ8_0, GgmlType};
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    /// Interleaving rows must not change a bit: a lone row takes the plain
    /// loop, so compare each against its value inside a longer range.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn interleaved_decode_rows_match_lone_rows_bitwise() {
        if !crate::simd::avx512_available() {
            return;
        }
        fn check<B>(dtype: GgmlDType, bpr: usize, kernel: DecodeKernelAvx512<B>) {
            let (k, n) = (768usize, 2 * DECODE_ROWS + 3);
            let bytes = quantized_block_bytes(n, k, dtype);
            assert_eq!(bytes.len() % std::mem::size_of::<B>(), 0);
            let blocks = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const B, bytes.len() / std::mem::size_of::<B>())
            };
            let x: Vec<f32> = (0..k).map(|i| ((i * 7919) % 1000) as f32 / 333.0 - 1.4).collect();
            let run = |ranges: &[std::ops::Range<usize>]| -> Vec<u32> {
                let mut out = vec![0f32; n];
                let dst = crate::simd::DstPtr::new(&mut out);
                for r in ranges {
                    unsafe { kernel(&x, blocks, bpr, r.clone(), &dst) };
                }
                out.iter().map(|v| v.to_bits()).collect()
            };
            let lone: Vec<_> = (0..n).map(|r| r..r + 1).collect();
            assert_eq!(run(&[0..n]), run(&lone), "{dtype:?}");
            assert_eq!(run(&[0..5, 5..n]), run(&lone), "{dtype:?} split");
        }
        check::<BlockQ4KRaw>(GgmlDType::Q4K, 768 / QK_K, fused_decode_q4k_avx512);
        check::<BlockQ5KRaw>(GgmlDType::Q5K, 768 / QK_K, fused_decode_q5k_avx512);
        check::<BlockQ6KRaw>(GgmlDType::Q6K, 768 / QK_K, fused_decode_q6k_avx512);
        check::<BlockQ2KRaw>(GgmlDType::Q2K, 768 / QK_K, fused_decode_q2k_avx512);
        check::<BlockQ8_0Raw>(GgmlDType::Q8_0, 768 / QK8_0, fused_decode_q8_0_avx512);
    }

    /// Quantize a random `[n, k]` f32 tensor with `dtype` and return the raw
    /// block bytes (mirrors `quant_matmul`'s test helper).
    fn quantized_block_bytes(n: usize, k: usize, dtype: GgmlDType) -> Vec<u8> {
        let data: Vec<f32> = (0..n * k)
            .map(|i| ((((i as u64) * 2654435761) % 100000) as f32 / 1000.0) - 50.0)
            .collect();
        let t = Tensor::from_vec(data, (n, k), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, dtype).unwrap();
        qt.data().unwrap().to_vec()
    }

    /// A fused kernel family's entry point and accumulator lane width.
    type Family = (
        &'static str,
        fn(GgmlDType, (usize, usize, usize), &[f32], &[u8], &mut [f32], bool) -> bool,
        usize,
    );

    /// Every fused kernel family this CPU can run.
    fn families() -> Vec<Family> {
        let mut out: Vec<Family> = Vec::new();
        #[cfg(target_arch = "x86_64")]
        {
            if crate::simd::avx2_fma_available() {
                out.push(("avx2", try_matmul_fused_avx2, 8));
            }
            if crate::simd::avx512_available() {
                out.push(("avx512", try_matmul_fused_avx512, 16));
            }
        }
        #[cfg(target_arch = "aarch64")]
        out.push(("neon", try_matmul_fused_neon, 4));
        out
    }

    fn run_case(dtype: GgmlDType, m: usize, k: usize, n: usize) {
        for family in families() {
            run_case_on(family, dtype, m, k, n);
        }
        // The dispatcher runs whichever family the process selected (none at
        // `JOSHUA_SIMD=scalar`, which turns the fused kernels off).
        let block_bytes = quantized_block_bytes(n, k, dtype);
        let lhs = vec![0.5f32; m * k];
        let mut out = vec![0f32; m * n];
        let ran = try_matmul_fused(dtype, (m, k, n), &lhs, &block_bytes, &mut out, false);
        assert_eq!(ran, crate::simd::simd_level() != crate::simd::SimdLevel::Scalar);
    }

    fn run_case_on((name, fused, lanes): Family, dtype: GgmlDType, m: usize, k: usize, n: usize) {
        let block_bytes = quantized_block_bytes(n, k, dtype); // any GgmlType works
        let lhs: Vec<f32> = (0..m * k)
            .map(|i| (((i * 40503) % 1000) as f32 / 100.0) - 5.0)
            .collect();
        let mut fast = vec![0f32; m * n];
        let ran = fused(dtype, (m, k, n), &lhs, &block_bytes, &mut fast, false);
        assert!(ran, "{name} {dtype:?}: fused kernel must handle this dtype");

        // Reference weights: candle's own dequant (the authoritative GGUF
        // decode).
        let w = match dtype {
            GgmlDType::Q8_0 => {
                let blocks = blocks_of::<BlockQ8_0>(&block_bytes);
                let mut w = vec![0f32; n * k];
                BlockQ8_0::to_float(&blocks, &mut w);
                w
            }
            GgmlDType::Q2K => {
                let blocks = blocks_of::<BlockQ2K>(&block_bytes);
                let mut w = vec![0f32; n * k];
                BlockQ2K::to_float(&blocks, &mut w);
                w
            }
            GgmlDType::Q4K => {
                let blocks = blocks_of::<BlockQ4K>(&block_bytes);
                let mut w = vec![0f32; n * k];
                BlockQ4K::to_float(&blocks, &mut w);
                w
            }
            GgmlDType::Q5K => {
                let blocks = blocks_of::<BlockQ5K>(&block_bytes);
                let mut w = vec![0f32; n * k];
                BlockQ5K::to_float(&blocks, &mut w);
                w
            }
            _ => unreachable!(),
        };

        // Reference A — exact accumulation order.  Below the tiled GEMM cutoff
        // the fused kernels keep one `lanes`-wide FMA accumulator per m-row and
        // hsum at the end.  At `m >= TILED_GEMM_MIN_M && n >= TILED_GEMM_MIN_N`,
        // the outer-product tiled GEMM accumulates each `TILED_GEMM_K_PANEL`
        // panel with sequential `mul_add` and adds the panel sums into `dst`.
        // Replicating the exact order pins the residual difference to dequant
        // rounding (≤ 1 ulp per element) without relaxing tolerances.
        let tiled = m >= crate::simd::TILED_GEMM_MIN_M && n >= crate::simd::TILED_GEMM_MIN_N;
        for (i, fastv) in fast.iter().enumerate() {
            let (ii, jj) = (i / n, i % n);
            let s = if tiled {
                let mut total = 0f32;
                let mut k0 = 0;
                while k0 < k {
                    let k_end = (k0 + crate::simd::TILED_GEMM_K_PANEL).min(k);
                    let mut psum = 0f32;
                    for kk in k0..k_end {
                        psum = lhs[ii * k + kk].mul_add(w[jj * k + kk], psum);
                    }
                    total = if k0 == 0 { psum } else { total + psum };
                    k0 = k_end;
                }
                total
            } else {
                let mut acc = [0f32; 16];
                let mut c = 0;
                while c + lanes <= k {
                    for l in 0..lanes {
                        acc[l] = lhs[ii * k + c + l].mul_add(w[jj * k + c + l], acc[l]);
                    }
                    c += lanes;
                }
                acc[..lanes].iter().sum::<f32>()
            };
            let tol = 1e-3 * s.abs().max(1.0);
            assert!(
                (fastv - s).abs() <= tol,
                "{name} {dtype:?}: dst[{i}] fused={} same-order-dot={} (tol {tol})",
                fast[i],
                s
            );
        }

        // Reference B — true f32 GEMM over the dequantised weights, a decode
        // sanity check.  Its accumulation order differs (scalar sequential),
        // so the comparison absorbs the order-dependent rounding; a decode
        // bug shifts results by ≳1%, far beyond the 2% tolerance.
        for (i, fastv) in fast.iter().enumerate() {
            let mut acc = 0f32;
            let (ii, jj) = (i / n, i % n);
            for (kk, wv) in w[jj * k..(jj + 1) * k].iter().enumerate() {
                acc += lhs[ii * k + kk] * wv;
            }
            let tol = 2e-2 * acc.abs().max(1.0);
            assert!(
                (fastv - acc).abs() <= tol,
                "{name} {dtype:?}: dst[{i}] fused={} f32-gemm={} (tol {tol})",
                fast[i],
                acc
            );
        }
    }

    /// Q5_K must reproduce the old dequantize-then-dot path bit for bit.
    /// Arbitrary block bytes cover scale/min and high-bit combinations that
    /// quantizing an ordinary tensor may never produce.
    #[test]
    fn fused_q5k_matches_dequantized_row_dot_bit_exact() {
        let (m, k, n) = (11, 512, 7);
        let mut bytes = vec![0u8; n * k / QK_K * std::mem::size_of::<BlockQ5KRaw>()];
        let mut state = 0x9e3779b97f4a7c15u64;
        for byte in &mut bytes {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *byte = state as u8;
        }
        let lhs: Vec<f32> = (0..m * k)
            .map(|i| (((i * 40503) % 1000) as f32 / 100.0) - 5.0)
            .collect();
        let mut weights = vec![0f32; n * k];
        BlockQ5K::to_float(&blocks_of::<BlockQ5K>(&bytes), &mut weights);
        for (name, fused, lanes) in families() {
            let mut got = vec![0f32; m * n];
            assert!(fused(GgmlDType::Q5K, (m, k, n), &lhs, &bytes, &mut got, true));
            for (index, &actual) in got.iter().enumerate() {
                let (input, output) = (index / n, index % n);
                let mut acc = [0f32; 16];
                for c in (0..k).step_by(lanes) {
                    for lane in 0..lanes {
                        acc[lane] = lhs[input * k + c + lane]
                            .mul_add(weights[output * k + c + lane], acc[lane]);
                    }
                }
                let expected = match name {
                    #[cfg(target_arch = "x86_64")]
                    "avx512" => unsafe {
                        crate::simd::hsum512(std::arch::x86_64::_mm512_loadu_ps(acc.as_ptr()))
                    },
                    "avx2" => {
                        let paired: Vec<f32> = (0..4).map(|i| acc[i] + acc[i + 4]).collect();
                        (paired[0] + paired[2]) + (paired[1] + paired[3])
                    }
                    "neon" => (acc[0] + acc[1]) + (acc[2] + acc[3]),
                    _ => acc[..lanes].iter().sum::<f32>(),
                };
                assert_eq!(actual.to_bits(), expected.to_bits(), "{name} output {index}: {actual} != {expected}");
            }
        }
    }

    fn blocks_of<T: Clone>(bytes: &[u8]) -> Vec<T> {
        let size = std::mem::size_of::<T>();
        assert!(bytes.len().is_multiple_of(size));
        let ptr = bytes.as_ptr() as *const T;
        let len = bytes.len() / size;
        let blocks = unsafe { std::slice::from_raw_parts(ptr, len) };
        blocks.to_vec()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn wide_q8_and_hc_dots_match_independent_f64_dequantized_reference() {
        if !crate::simd::avx2_fma_available() { return; }
        for (dtype, k, n) in [(GgmlDType::Q8_0, 1280, 17), (GgmlDType::Q2K, 20480, 24), (GgmlDType::Q4K, 5120, 17)] {
            if dtype == GgmlDType::Q4K && !crate::simd::simd_level().is_avx512() {
                continue;
            }
            let bytes = quantized_block_bytes(n, k, dtype);
            let mut weights = vec![0f32; n*k];
            match dtype {
                GgmlDType::Q8_0 => BlockQ8_0::to_float(&blocks_of::<BlockQ8_0>(&bytes), &mut weights),
                GgmlDType::Q2K => BlockQ2K::to_float(&blocks_of::<BlockQ2K>(&bytes), &mut weights),
                GgmlDType::Q4K => BlockQ4K::to_float(&blocks_of::<BlockQ4K>(&bytes), &mut weights),
                _ => unreachable!(),
            }
            for m in [1, 2, 4, 5, 16, 33] {
                let lhs: Vec<f32> = (0..m*k).map(|i| ((i*31%127) as f32 - 63.)/16.).collect();
                let mut got = vec![0f32; m*n];
                let ran = if dtype == GgmlDType::Q8_0 {
                    try_fused::<BlockQ8_0Raw, QK8_0>(m,k,n,&lhs,&bytes,&mut got,true,fused_row_q8_0_f64)
                } else if dtype==GgmlDType::Q4K {
                    try_matmul_q4_f64((m,k,n),&lhs,&bytes,&mut got)
                } else {
                    try_fused::<BlockQ2KRaw, QK_K>(m,k,n,&lhs,&bytes,&mut got,true,fused_row_hc_f64)
                };
                assert!(ran);
                for i in 0..m { for j in 0..n {
                    let reference = lhs[i*k..(i+1)*k].iter().zip(&weights[j*k..(j+1)*k])
                        .map(|(&x,&w)| x as f64*w as f64).sum::<f64>() as f32;
                    assert_eq!(got[i*n+j],reference,"{dtype:?} M={m} output ({i},{j})");
                }}
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn fused_matches_f32_gemm() {
        run_case(GgmlDType::Q8_0, 1, 256, 40);
        run_case(GgmlDType::Q8_0, 3, 512, 17);
        run_case(GgmlDType::Q2K, 1, 256, 40);
        run_case(GgmlDType::Q2K, 3, 512, 11);
        run_case(GgmlDType::Q2K, 5, 768, 9);
        run_case(GgmlDType::Q4K, 1, 256, 40);
        run_case(GgmlDType::Q4K, 3, 512, 13);
        run_case(GgmlDType::Q4K, 4, 768, 25);
        // More activation rows than one m-tile, with a partial last tile.
        run_case(GgmlDType::Q8_0, 11, 512, 7);
        run_case(GgmlDType::Q2K, 11, 512, 7);
        run_case(GgmlDType::Q4K, 11, 512, 7);
    }
    /// The real model's shapes: decode m=1 and m=32 against f32 GEMM.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn fused_matches_f32_gemm_at_model_shapes() {
        // expert gate/up: k=7680 (30 Q2_K blocks), n=2048; down: k=2048.
        run_case(GgmlDType::Q2K, 1, 7680, 2048);
        run_case(GgmlDType::Q2K, 1, 7680, 2048);
        run_case(GgmlDType::Q4K, 1, 2048, 7680);
        // attention: k=4096 Q8_0.
        run_case(GgmlDType::Q8_0, 1, 4096, 4096);
        run_case(GgmlDType::Q8_0, 32, 4096, 4096);
    }
    /// Prefill batches: a long prompt hands each expert up to a whole
    /// prefill chunk of rows (512 by default), far past the decode shapes
    /// above.  The m-tiling must stay exact for tails and many tiles.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn fused_matches_f32_gemm_at_prefill_batches() {
        for m in [37, 300, 512] {
            run_case(GgmlDType::Q2K, m, 512, 19);
            run_case(GgmlDType::Q4K, m, 512, 19);
            run_case(GgmlDType::Q8_0, m, 512, 19);
        }
    }
    /// Parallel and serial fused execution must agree bit-for-bit.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn fused_parallel_matches_serial_bit_exact() {
        for (name, fused, _) in families() {
            // Q6_K and Q5_K are fused on both x86_64 families.
            let more: &[GgmlDType] = &[GgmlDType::Q6K, GgmlDType::Q5K];
            for &dtype in [GgmlDType::Q8_0, GgmlDType::Q2K, GgmlDType::Q4K].iter().chain(more) {
                // m = 11 covers a full and a partial m-tile on every family.
                let block_bytes = quantized_block_bytes(24, 256, dtype);
                let lhs: Vec<f32> = (0..11 * 256).map(|i| (i as f32) * 0.01 - 1.0).collect();
                let mut par = vec![0f32; 11 * 24];
                assert!(fused(dtype, (11, 256, 24), &lhs, &block_bytes, &mut par, true));
                let mut ser = vec![0f32; 11 * 24];
                assert!(fused(dtype, (11, 256, 24), &lhs, &block_bytes, &mut ser, false));
                assert_eq!(par, ser, "{name} {dtype:?}: parallel and serial must be bit-identical");
            }
        }
    }

    /// Dtypes without a fused kernel must be declined (caller falls back).
    #[test]
    fn unknown_dtype_is_declined() {
        let block_bytes = quantized_block_bytes(2, 256, GgmlDType::Q8_0);
        let mut dst = vec![0f32; 2];
        // Q3K has no fused kernel here.
        assert!(!try_matmul_fused(
            GgmlDType::Q3K,
            (1, 256, 2),
            &vec![0f32; 256],
            &block_bytes,
            &mut dst,
            false
        ));
    }

    /// Bad byte length must be declined, not panic.
    #[test]
    fn mismatched_byte_length_is_declined() {
        let mut dst = vec![0f32; 8];
        assert!(!try_matmul_fused(
            GgmlDType::Q8_0,
            (1, 256, 8),
            &vec![0f32; 256],
            &[0u8; 7], // not a whole number of 34-byte blocks
            &mut dst,
            false
        ));
    }

    /// NEON fused kernels must match the f32 GEMM over candle's dequantised
    /// weights — the same reference as the AVX2 tests (run on aarch64).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_fused_matches_f32_gemm() {
        run_case(GgmlDType::Q8_0, 1, 256, 40);
        run_case(GgmlDType::Q8_0, 3, 512, 17);
        run_case(GgmlDType::Q2K, 1, 256, 40);
        run_case(GgmlDType::Q2K, 3, 512, 11);
        run_case(GgmlDType::Q2K, 5, 768, 9);
        run_case(GgmlDType::Q4K, 1, 256, 40);
        run_case(GgmlDType::Q4K, 3, 512, 13);
        run_case(GgmlDType::Q4K, 4, 768, 25);
        run_case(GgmlDType::Q5K, 1, 256, 40);
        run_case(GgmlDType::Q5K, 3, 512, 13);
        run_case(GgmlDType::Q5K, 11, 768, 7);
    }

    /// The real model's shapes against f32 GEMM (aarch64).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_fused_matches_f32_gemm_at_model_shapes() {
        run_case(GgmlDType::Q2K, 1, 7680, 2048);
        run_case(GgmlDType::Q4K, 1, 2048, 7680);
        run_case(GgmlDType::Q8_0, 1, 4096, 4096);
        run_case(GgmlDType::Q8_0, 32, 4096, 4096);
    }

    /// Parallel and serial NEON execution must agree bit-for-bit.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_fused_parallel_matches_serial_bit_exact() {
        for dtype in [GgmlDType::Q8_0, GgmlDType::Q2K, GgmlDType::Q4K, GgmlDType::Q5K] {
            let block_bytes = quantized_block_bytes(24, 256, dtype);
            let lhs: Vec<f32> = (0..3 * 256).map(|i| (i as f32) * 0.01 - 1.0).collect();
            let mut par = vec![0f32; 3 * 24];
            assert!(try_matmul_fused_neon(dtype, (3, 256, 24), &lhs, &block_bytes, &mut par, true));
            let mut ser = vec![0f32; 3 * 24];
            assert!(try_matmul_fused_neon(dtype, (3, 256, 24), &lhs, &block_bytes, &mut ser, false));
            assert_eq!(par, ser, "{dtype:?}: parallel and serial must be bit-identical");
        }
    }

    /// The unified dispatcher runs a fused kernel at every SIMD level and
    /// declines at the scalar one. Q6_K is fused on both x86_64 levels and
    /// Q5_K on AVX2 and NEON; elsewhere they keep the generic path.
    #[test]
    fn unified_dispatcher_runs_fused_kernels() {
        use crate::simd::SimdLevel;
        let level = crate::simd::simd_level();
        let simd = level != SimdLevel::Scalar;
        for (dtype, fused) in [
            (GgmlDType::Q8_0, simd),
            (GgmlDType::Q2K, simd),
            (GgmlDType::Q4K, simd),
            (
                GgmlDType::Q6K,
                matches!(
                    level,
                    SimdLevel::Avx2
                        | SimdLevel::Avx512
                        | SimdLevel::Avx512Vnni
                        | SimdLevel::NeonDotProd
                        | SimdLevel::NeonI8mm
                ),
            ),
            // Q5_K has fused kernels on AVX-512, AVX-512 VNNI, AVX2, and all AArch64 SIMD tiers.
            (
                GgmlDType::Q5K,
                matches!(
                    level,
                    SimdLevel::Avx512
                        | SimdLevel::Avx512Vnni
                        | SimdLevel::Avx2
                        | SimdLevel::Neon
                        | SimdLevel::NeonDotProd
                        | SimdLevel::NeonI8mm
                        | SimdLevel::Sme
                ),
            ),
        ] {
            let block_bytes = quantized_block_bytes(8, 256, dtype);
            let lhs: Vec<f32> = (0..2 * 256).map(|i| (i as f32) * 0.01 - 1.0).collect();
            let mut dst = vec![0f32; 2 * 8];
            let ran = try_matmul_fused(dtype, (2, 256, 8), &lhs, &block_bytes, &mut dst, false);
            assert_eq!(ran, fused, "{dtype:?} at {level:?}");
        }
        #[cfg(target_arch = "x86_64")]
        if level.is_avx512() {
            let block_bytes = quantized_block_bytes(8, 256, GgmlDType::Q5K);
            let lhs = vec![0.0f32; 2 * 256];
            let mut dst = vec![0.0f32; 2 * 8];
            assert!(try_matmul_fused_avx512(
                GgmlDType::Q5K,
                (2, 256, 8),
                &lhs,
                &block_bytes,
                &mut dst,
                false,
            ));
        }
    }

    #[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn dequant_weights(dtype: GgmlDType, bytes: &[u8], n: usize, k: usize) -> Vec<f32> {
        use candle_core::quantized::k_quants::BlockQ6K;
        let mut w = vec![0f32; n * k];
        match dtype {
            GgmlDType::Q8_0 => BlockQ8_0::to_float(&blocks_of::<BlockQ8_0>(bytes), &mut w),
            GgmlDType::Q2K => BlockQ2K::to_float(&blocks_of::<BlockQ2K>(bytes), &mut w),
            GgmlDType::Q4K => BlockQ4K::to_float(&blocks_of::<BlockQ4K>(bytes), &mut w),
            GgmlDType::Q5K => BlockQ5K::to_float(&blocks_of::<BlockQ5K>(bytes), &mut w),
            GgmlDType::Q6K => BlockQ6K::to_float(&blocks_of::<BlockQ6K>(bytes), &mut w),
            _ => unreachable!(),
        }
        w
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    fn q8_0_act_ref_matmul(
        (m, k, n): (usize, usize, usize),
        lhs: &[f32],
        weights: &[f32],
    ) -> Vec<f32> {
        let mut qact = vec![ActQ8_0::ZERO; m * (k / QK8_0)];
        for i in 0..m {
            quantize_row_q8_0_ref(&lhs[i * k..(i + 1) * k], &mut qact[i * (k / QK8_0)..(i + 1) * (k / QK8_0)]);
        }
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            let row_q = &qact[i * (k / QK8_0)..(i + 1) * (k / QK8_0)];
            for j in 0..n {
                let mut acc = 0f32;
                for (bi, ab) in row_q.iter().enumerate() {
                    let mut s = 0f32;
                    for t in 0..QK8_0 {
                        s += ab.qs[t] as f32 * weights[j * k + bi * QK8_0 + t];
                    }
                    acc += ab.d * s;
                }
                out[i * n + j] = acc;
            }
        }
        out
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn quantize_row_q8_0_neon_matches_ref_exact() {
        let k = 256usize;
        let mut x: Vec<f32> = (0..k).map(|i| ((i * 7919) % 1000) as f32 / 100.0 - 5.0).collect();
        // Exercise exact half-way ties (positive and negative) and zeros.
        x[0] = 0.0;
        x[32..64].fill(0.0);
        x[64..96].fill(0.0);
        x[64] = 127.0;
        x[65] = 0.5;
        x[66] = -0.5;
        x[67] = 1.5;
        x[68] = -1.5;
        let mut got = vec![ActQ8_0::ZERO; k / QK8_0];
        let mut want = vec![ActQ8_0::ZERO; k / QK8_0];
        unsafe { quantize_row_q8_0_neon(&x, &mut got) };
        quantize_row_q8_0_ref(&x, &mut want);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.d.to_bits(), w.d.to_bits(), "block {i} scale");
            assert_eq!(g.qs, w.qs, "block {i} qs");
            assert_eq!(g.bsums, w.bsums, "block {i} bsums");
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_dotprod_i8mm_and_sme_parity() {
        let dtypes = [
            GgmlDType::Q8_0,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q2K,
        ];
        for (m, k, n) in [(1, 256, 7), (3, 512, 13), (17, 512, 33), (35, 512, 33)] {
            let lhs: Vec<f32> = (0..m * k)
                .map(|i| (((i * 40503) % 1000) as f32 / 100.0) - 5.0)
                .collect();
            for dtype in dtypes {
                let bytes = quantized_block_bytes(n, k, dtype);
                let weights = dequant_weights(dtype, &bytes, n, k);
                let q8_ref = q8_0_act_ref_matmul((m, k, n), &lhs, &weights);
                let mut f32_ref = vec![0f32; m * n];
                let mut f32_mag = vec![0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0f64;
                        let mut mag = 0f64;
                        for kk in 0..k {
                            let term = lhs[i * k + kk] as f64 * weights[j * k + kk] as f64;
                            acc += term;
                            mag += term.abs();
                        }
                        f32_ref[i * n + j] = acc as f32;
                        f32_mag[i * n + j] = mag as f32;
                    }
                }

                if crate::simd::neon_dotprod_available() {
                    let mut got = vec![0f32; m * n];
                    assert!(try_matmul_fused_neon_dotprod(dtype, (m, k, n), &lhs, &bytes, &mut got, true));
                    for idx in 0..m * n {
                        let qtol = 1e-5 * q8_ref[idx].abs().max(1.0);
                        assert!((got[idx] - q8_ref[idx]).abs() <= qtol, "dotprod {dtype:?} {idx}");
                        let ftol = 2e-3 * f32_mag[idx].max(f32_ref[idx].abs()).max(1.0);
                        assert!((got[idx] - f32_ref[idx]).abs() <= ftol, "dotprod f32 {dtype:?} {idx}");
                    }
                }
                if crate::simd::neon_i8mm_available() {
                    let mut got = vec![0f32; m * n];
                    assert!(try_matmul_fused_neon_i8mm(dtype, (m, k, n), &lhs, &bytes, &mut got, true));
                    for idx in 0..m * n {
                        let qtol = 1e-5 * q8_ref[idx].abs().max(1.0);
                        assert!((got[idx] - q8_ref[idx]).abs() <= qtol, "i8mm {dtype:?} {idx}");
                        let ftol = 2e-3 * f32_mag[idx].max(f32_ref[idx].abs()).max(1.0);
                        assert!((got[idx] - f32_ref[idx]).abs() <= ftol, "i8mm f32 {dtype:?} {idx}");
                    }
                }
                if crate::simd::sme_available() {
                    let mut got = vec![0f32; m * n];
                    assert!(try_matmul_fused_sme(dtype, (m, k, n), &lhs, &bytes, &mut got, true));
                    let tiled_sme = m >= crate::simd::TILED_GEMM_MIN_M
                        && n >= crate::simd::TILED_GEMM_MIN_N
                        && crate::simd_sme::svl_f32().is_some();
                    if !tiled_sme
                        && (crate::simd::neon_i8mm_available()
                            || crate::simd::neon_dotprod_available())
                    {
                        for idx in 0..m * n {
                            let qtol = 1e-5 * q8_ref[idx].abs().max(1.0);
                            assert!((got[idx] - q8_ref[idx]).abs() <= qtol, "sme->q8 {dtype:?} m={m} {idx}");
                            let ftol = 2e-3 * f32_mag[idx].max(f32_ref[idx].abs()).max(1.0);
                            assert!((got[idx] - f32_ref[idx]).abs() <= ftol, "sme->q8 f32 {dtype:?} m={m} {idx}");
                        }
                    } else {
                        for idx in 0..m * n {
                            let ftol = 1e-4 * f32_ref[idx].abs().max(1.0);
                            assert!((got[idx] - f32_ref[idx]).abs() <= ftol, "sme {dtype:?} m={m} {idx}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn quantize_row_q8_0_avx512_matches_ref() {
        if !crate::simd::avx512_vnni_available() {
            return;
        }
        let k = 256usize;
        let mut x: Vec<f32> = (0..k).map(|i| ((i * 7919) % 1000) as f32 / 100.0 - 5.0).collect();
        // Exercise exact half-way ties, near-half values, zeros, and -0.0.
        x[0] = -0.0;
        x[32..64].fill(0.0);
        x[64..96].fill(0.0);
        x[64] = 127.0;
        x[65] = 0.5;
        x[66] = -0.5;
        x[67] = 1.5;
        x[68] = -1.5;
        x[69] = 0.49999997;
        x[70] = -0.49999997;
        x[71] = 126.5;
        x[72] = -126.5;
        let mut want = vec![ActQ8_0::ZERO; k / QK8_0];
        quantize_row_q8_0_ref(&x, &mut want);
        let mut qs = vec![0i8; k];
        let mut d = vec![0.0f32; k / QK8_0];
        let mut bs16 = vec![0i32; k / 16];
        let mut bs32 = vec![0i32; k / QK8_0];
        unsafe { quantize_row_q8_0_avx512(&x, &mut qs, &mut d, &mut bs16, &mut bs32) };
        for (bi, w) in want.iter().enumerate() {
            assert_eq!(d[bi].to_bits(), w.d.to_bits(), "block {bi} scale");
            assert_eq!(&qs[bi * QK8_0..(bi + 1) * QK8_0], &w.qs[..], "block {bi} qs");
            assert_eq!(bs16[bi * 2], w.bsums[0] as i32, "block {bi} bsum16[0]");
            assert_eq!(bs16[bi * 2 + 1], w.bsums[1] as i32, "block {bi} bsum16[1]");
            assert_eq!(bs32[bi], w.bsums[0] as i32 + w.bsums[1] as i32, "block {bi} bsum32");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx512_vnni_parity_all_dtypes_and_shapes() {
        if !crate::simd::avx512_vnni_available() {
            return;
        }
        let dtypes = [
            GgmlDType::Q8_0,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q2K,
        ];
        for (m, k, n) in [
            (1usize, 256usize, 7usize),
            (2, 256, 13),
            (5, 512, 13),
            (6, 256, 33),
            (7, 512, 33),
            (13, 256, 13),
            (16, 512, 33),
            (33, 256, 7),
            (67, 512, 13),
        ] {
            let lhs: Vec<f32> = (0..m * k)
                .map(|i| (((i * 40503) % 1000) as f32 / 100.0) - 5.0)
                .collect();
            for dtype in dtypes {
                let bytes = quantized_block_bytes(n, k, dtype);
                let weights = dequant_weights(dtype, &bytes, n, k);
                let mut q8_ref = vec![0f64; m * n];
                let mut q8_mag = vec![0f64; m * n];
                {
                    let mut qact = vec![ActQ8_0::ZERO; m * (k / QK8_0)];
                    for i in 0..m {
                        quantize_row_q8_0_ref(
                            &lhs[i * k..(i + 1) * k],
                            &mut qact[i * (k / QK8_0)..(i + 1) * (k / QK8_0)],
                        );
                    }
                    for i in 0..m {
                        let row_q = &qact[i * (k / QK8_0)..(i + 1) * (k / QK8_0)];
                        for j in 0..n {
                            let mut acc = 0f64;
                            let mut mag = 0f64;
                            for (bi, ab) in row_q.iter().enumerate() {
                                let mut s = 0f64;
                                let mut s_mag = 0f64;
                                for t in 0..QK8_0 {
                                    let term = ab.qs[t] as f64 * weights[j * k + bi * QK8_0 + t] as f64;
                                    s += term;
                                    s_mag += term.abs();
                                }
                                acc += ab.d as f64 * s;
                                mag += ab.d as f64 * s_mag;
                            }
                            q8_ref[i * n + j] = acc;
                            q8_mag[i * n + j] = mag;
                        }
                    }
                }
                let mut f32_ref = vec![0f32; m * n];
                let mut f32_mag = vec![0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        let mut acc = 0f64;
                        let mut mag = 0f64;
                        for kk in 0..k {
                            let term = lhs[i * k + kk] as f64 * weights[j * k + kk] as f64;
                            acc += term;
                            mag += term.abs();
                        }
                        f32_ref[i * n + j] = acc as f32;
                        f32_mag[i * n + j] = mag as f32;
                    }
                }
                let mut got_par = vec![0f32; m * n];
                let mut got_ser = vec![0f32; m * n];
                assert!(try_matmul_fused_avx512_vnni(dtype, (m, k, n), &lhs, &bytes, &mut got_par, true));
                assert!(try_matmul_fused_avx512_vnni(dtype, (m, k, n), &lhs, &bytes, &mut got_ser, false));
                for idx in 0..m * n {
                    assert_eq!(
                        got_par[idx].to_bits(),
                        got_ser[idx].to_bits(),
                        "vnni par vs ser {dtype:?} ({m},{k},{n}) idx={idx}"
                    );
                    let qtol = 1e-5 * q8_mag[idx].max(q8_ref[idx].abs()).max(1.0);
                    assert!(
                        (got_par[idx] as f64 - q8_ref[idx]).abs() <= qtol,
                        "vnni q8_ref {dtype:?} ({m},{k},{n}) idx={idx}: got={} ref={} tol={qtol}",
                        got_par[idx], q8_ref[idx]
                    );
                    let ftol = 2e-3 * f32_mag[idx].max(f32_ref[idx].abs()).max(1.0);
                    assert!(
                        (got_par[idx] - f32_ref[idx]).abs() <= ftol,
                        "vnni f32_ref {dtype:?} ({m},{k},{n}) idx={idx}: got={} ref={} tol={ftol}",
                        got_par[idx], f32_ref[idx]
                    );
                }
                if m > 1 {
                    let mut got_m1 = vec![0f32; n];
                    assert!(try_matmul_fused_avx512_vnni(dtype, (1, k, n), &lhs[..k], &bytes, &mut got_m1, false));
                    for j in 0..n {
                        assert_eq!(
                            got_m1[j].to_bits(),
                            got_par[j].to_bits(),
                            "vnni m==1 vs m>1 row 0 {dtype:?} ({m},{k},{n}) col={j}"
                        );
                    }
                }
            }
        }
    }
}
