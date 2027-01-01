//! Threaded + SIMD-accelerated matmuls for candle's k-quant block types
//! (Q8_0, Q2_K, Q4_K, …).
//!
//! Candle's own `k_quants::matmul` is a scalar, single-threaded kernel, and
//! its block fields (`BlockQ8_0.d`, `BlockQ2K.qs`, …) are `pub(crate)` — so
//! the per-block dequantization has to stay candle's `GgmlType::to_float`.
//! What this module adds on top is exactly what llama.cpp's `ggml-cpu`
//! backend adds over a naive loop:
//!
//!   * the dequantized weight row is dot-producted against the activations
//!     with SIMD FMA instructions instead of scalar multiply-adds (8-lane
//!     AVX2/FMA on x86_64, 4-lane NEON on aarch64),
//!   * independent output rows are spread across the rayon pool.
//!
//! `T::to_float` (dequant) is reused untouched, so the numerics differ from
//! candle's scalar path only by FMA rounding (≤ 1 ulp), which the engine's
//! tolerance-based parity tests absorb.  On CPUs without a SIMD path, or for
//! shapes the SIMD path does not accept, the call is forwarded to
//! `k_quants::matmul` unchanged — bit-identical to joshua's previous
//! behavior.

use candle_core::quantized::k_quants::{
    self, BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ4_1, BlockQ5K, BlockQ5_0, BlockQ5_1,
    BlockQ6K, BlockQ8K, BlockQ8_0, BlockQ8_1, GgmlType,
};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{bail, Device, DType, Result, Storage, Tensor};
use half::f16;

/// Decode raw GGUF tensor bytes to f32, for the streamed (non-mmap) load
/// path.  The mmap path borrows the quantized blocks and dequantizes inside
/// its matmul kernel with f32 activations; decoding weights to f32 here gives
/// the streamed path the *same* f32-activation semantics (candle's own
/// `k_quants::matmul` quantizes activations to Q8_0 before the dot, which
/// would make the two load paths diverge by ~1% per layer).
///
/// Returns `Ok(None)` for dtypes that should keep candle's own reader (F32,
/// and anything without a decoder here — e.g. the I32 routed-id tables, which
/// the engine reads through a separate path).
pub fn decode_raw_to_f32(dtype: u32, bytes: &[u8], elems: usize) -> Result<Option<Vec<f32>>> {
    use candle_core::quantized::k_quants::{
        BlockQ2K, BlockQ3K, BlockQ4K, BlockQ4_0, BlockQ4_1, BlockQ5K, BlockQ5_0, BlockQ5_1, BlockQ6K,
        BlockQ8_0, BlockQ8_1, BlockQ8K,
    };

    macro_rules! kquant {
        ($ty:ty) => {{
            let block_bytes = std::mem::size_of::<$ty>();
            let blck = <$ty as GgmlType>::BLCK_SIZE;
            if elems % blck != 0 || bytes.len() != elems / blck * block_bytes {
                bail!(
                    "dtype {dtype}: {} bytes for {elems} elements ({} per {blck}-block)",
                    bytes.len(),
                    block_bytes
                );
            }
            // SAFETY: `bytes` comes from a fresh heap read (malloc-aligned),
            // `block_bytes` divides it exactly, and every byte pattern is a
            // valid block (the same reinterpretation candle's own reader does).
            let blocks = unsafe {
                std::slice::from_raw_parts(bytes.as_ptr() as *const $ty, bytes.len() / block_bytes)
            };
            let mut out = vec![0f32; elems];
            <$ty as GgmlType>::to_float(blocks, &mut out);
            out
        }};
    }

    if let Some(out) = crate::with_raw_block!(dtype, B => crate::raw_block::decode_bytes::<B>(bytes, elems)) {
        return out.map(Some);
    }
    let out = match dtype {
        0 => return Ok(None), // F32: candle's reader keeps it exact.
        1 => {
            if bytes.len() != elems * 2 {
                bail!("dtype F16: {} bytes for {elems} elements", bytes.len());
            }
            bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }
        2 => kquant!(BlockQ4_0),
        3 => kquant!(BlockQ4_1),
        6 => kquant!(BlockQ5_0),
        7 => kquant!(BlockQ5_1),
        8 => kquant!(BlockQ8_0),
        9 => kquant!(BlockQ8_1),
        10 => kquant!(BlockQ2K),
        11 => kquant!(BlockQ3K),
        12 => kquant!(BlockQ4K),
        13 => kquant!(BlockQ5K),
        14 => kquant!(BlockQ6K),
        15 => kquant!(BlockQ8K),
        _ => return Ok(None),
    };
    Ok(Some(out))
}

/// Fast CPU forward for a quantized weight that candle would otherwise run
/// through its own (scalar, single-threaded) kernel.
///
/// `qt` is the untouched quantized tensor behind a `QMatMul::QTensor` weight
/// and `xs` the f32 activations.  Returns:
///
/// * `None` — this input has no fast path here (non-CPU device, non-f32
///   activations, non-contiguous activations, or a dtype without a kernel);
///   the caller should fall back to candle unchanged,
/// * `Some(Ok(t))` — the matmul ran through Joshua's SIMD path,
///   `t = xs · qtᵀ` with `xs`'s leading dims flattened to rows,
/// * `Some(Err(e))` — the input was accepted but something failed; surface
///   the error rather than silently retrying.
///
/// Dtype routing: `Q8_0` / `Q2_K` / `Q4_K` / `Q5_K` / `Q6_K` go to the fused
/// dequant-in-registers kernels ([`crate::kquant_dot::try_matmul_fused`])
/// across AVX-512 VNNI, AVX-512, AVX2, SME, and NEON I8MM/DotProd/NEON.
/// Other k-quants use candle's `to_float` dequant per row plus the SIMD dot
/// and rayon row parallelism.
///
/// Activation precision:
/// * `Avx512`, `Avx2`, `Neon`, tiled `Sme`, `Scalar`, and `Avx512Vnni` below
///   the weight-shape threshold (`k < 512 || n < 512`) dot **f32 activations**,
///   matching candle's dequantize-then-gemm semantics up to FMA rounding.
/// * Integer dot-product tiers (`Avx512Vnni` for `k >= 512 && n >= 512`,
///   independent of `m`; `NeonDotProd`; and `NeonI8mm`) quantize activations
///   to `Q8_0`, matching candle / llama.cpp k-quant matmul semantics. On VNNI
///   hosts, `JOSHUA_SIMD=avx512` selects exact f32 activations.
pub fn try_fast_cpu_qmatmul(qt: &QTensor, xs: &Tensor) -> Option<Result<Tensor>> {
    if !matches!(xs.device(), Device::Cpu) || xs.dtype() != DType::F32 {
        return None;
    }
    let [n, k] = qt.shape().dims() else {
        return None;
    };
    let (k, n) = (*k, *n);
    let xs_dims = xs.dims();
    if xs_dims.len() < 2 || xs_dims[xs_dims.len() - 1] != k || !xs.is_contiguous() {
        return None;
    }
    let dtype = qt.dtype();
    let covered = matches!(
        dtype,
        GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q4K
            | GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_1
            | GgmlDType::Q3K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
            | GgmlDType::Q8K
    );
    if !covered || k == 0 || n == 0 {
        return None;
    }
    let m: usize = xs_dims[..xs_dims.len() - 1].iter().product();

    // ── Dispatch policy (measured, see `examples/bench_neon.rs`) ────────────
    //
    // aarch64, when this build has candle's dotprod support compiled in
    // (`target-cpu=native` or similar):
    //
    // * **Q4_K, n%8==0** — candle's repacked `BlockQ4Kx8` SDOT kernel wins at
    //   every batch size (≈5× our fused NEON kernels at m=1 and m=32);
    //   defer.
    // * **small batches (decode)** — candle's NEON vec_dots win for the
    //   remaining k-quants too; defer.
    // * **larger batches (prefill)** — Joshua's row-parallel dequant+dot
    //   spreads across all cores and overtakes candle's single-threaded
    //   kernel (measured crossover below m≈8); take over.
    //
    // On x86_64 the AVX2 fused kernels stay first-choice (candle has no
    // comparable repacked path there).
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    if dtype == GgmlDType::Q4K && n.is_multiple_of(8) {
        return None;
    }
    // Small batches: candle wins across the board here, but only in the
    // same dotprod builds where that was measured.
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    if m < 8 {
        return None;
    }

    // Committed from here on: errors are returned, not swallowed.  The
    // activations are borrowed straight out of candle's storage instead of
    // copied into an owned Vec: `xs` is CPU, f32 and contiguous (all checked
    // above), so the flat rows are `buf[start..start + m * k]` — identical
    // values with zero copies.  (`flatten_all().to_vec1()` here malloc'd and
    // memcpy'd all m·k activations on every call; the read guard is held for
    // the kernels below, which only read `lhs` — `dst` is a separate buffer —
    // so no aliasing.)
    let (storage, layout) = xs.storage_and_layout();
    let cpu = match &*storage {
        Storage::Cpu(cpu) => cpu,
        // The device was checked above; this arm is unreachable.
        _ => return None,
    };
    let buf = match cpu.as_slice::<f32>() {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let start = layout.start_offset();
    let lhs = &buf[start..start + m * k];
    let bytes = match qt.data() {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };

    let mut dst = vec![0f32; m * n];
    let mkn = (m, k, n);
    // Every covered k-quant goes through `matmul_kquant`, which tries the
    // fused kernels first (the dtypes fused at each SIMD level are listed
    // at `try_simd_kquant`) and otherwise dequantizes a row and dots it —
    // f32 activations at every SIMD level, scalar included.
    // Reinterpreting the bytes as candle blocks is the same cast candle's
    // own reader performs (every byte pattern is a valid block).
    macro_rules! kquant {
        ($ty:ty) => {{
            let block_bytes = std::mem::size_of::<$ty>();
            if !bytes.len().is_multiple_of(block_bytes) {
                false
            } else {
                let blocks = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const $ty, bytes.len() / block_bytes)
                };
                matmul_kquant::<$ty>(mkn, &lhs, blocks, &mut dst).is_ok()
            }
        }};
    }
    let ran = match dtype {
        GgmlDType::Q8_0 => kquant!(BlockQ8_0),
        GgmlDType::Q2K => kquant!(BlockQ2K),
        GgmlDType::Q4K => kquant!(BlockQ4K),
        GgmlDType::Q4_0 => kquant!(BlockQ4_0),
        GgmlDType::Q4_1 => kquant!(BlockQ4_1),
        GgmlDType::Q5_0 => kquant!(BlockQ5_0),
        GgmlDType::Q5_1 => kquant!(BlockQ5_1),
        GgmlDType::Q8_1 => kquant!(BlockQ8_1),
        GgmlDType::Q3K => kquant!(BlockQ3K),
        GgmlDType::Q5K => kquant!(BlockQ5K),
        GgmlDType::Q6K => kquant!(BlockQ6K),
        GgmlDType::Q8K => kquant!(BlockQ8K),
        // IQ2_XXS on the CPU is `RawBlocks` (not `covered` above);
        // candle's block type is the reference form and never lands here.
        _ => false,
    };
    if !ran {
        return None;
    }

    let rank = xs_dims.len();
    let out_shape = if rank <= 4 {
        let mut dims = [0usize; 4];
        dims[..rank - 1].copy_from_slice(&xs_dims[..rank - 1]);
        dims[rank - 1] = n;
        candle_core::Shape::from_dims(&dims[..rank])
    } else {
        let mut dims = Vec::with_capacity(rank);
        dims.extend_from_slice(&xs_dims[..rank - 1]);
        dims.push(n);
        candle_core::Shape::from_dims(&dims)
    };
    Some(Tensor::from_vec(dst, out_shape, &Device::Cpu))
}

/// `dst[m, n] = lhs[m, k] · rhs[n, k]ᵀ` over candle k-quant blocks.
///
/// Contract and result layout match `k_quants::matmul` exactly: `rhs` holds
/// `n` weight rows of `k / T::BLCK_SIZE` blocks each, and `dst[i*n + j]` is
/// the dot of activation row `i` with weight row `j`.
pub fn matmul_kquant<T: GgmlType>(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    blocks: &[T],
    dst: &mut [f32],
) -> Result<()> {
    let blocks_per_row = validate(m, k, n, lhs, blocks, dst)?;
    matmul_kquant_impl((m, k, n), blocks_per_row, lhs, blocks, dst, true)
}

/// Same as [`matmul_kquant`] with a serial row loop — used by the
/// determinism tests.
#[cfg(test)]
pub fn matmul_kquant_serial<T: GgmlType>(
    (m, k, n): (usize, usize, usize),
    lhs: &[f32],
    blocks: &[T],
    dst: &mut [f32],
) -> Result<()> {
    let blocks_per_row = validate(m, k, n, lhs, blocks, dst)?;
    matmul_kquant_impl((m, k, n), blocks_per_row, lhs, blocks, dst, false)
}

fn validate<T: GgmlType>(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    blocks: &[T],
    dst: &mut [f32],
) -> Result<usize> {
    if !k.is_multiple_of(T::BLCK_SIZE) {
        bail!(
            "quantized matmul: k={k} is not a multiple of the block size {}",
            T::BLCK_SIZE
        );
    }
    let blocks_per_row = k / T::BLCK_SIZE;
    if blocks.len() != n * blocks_per_row {
        bail!(
            "quantized matmul: rhs holds {} blocks, expected {}",
            blocks.len(),
            n * blocks_per_row
        );
    }
    if lhs.len() != m * k || dst.len() != m * n {
        bail!(
            "quantized matmul: lhs/dst sized {}/{} expected {}/{}",
            lhs.len(),
            dst.len(),
            m * k,
            m * n
        );
    }
    Ok(blocks_per_row)
}

fn matmul_kquant_impl<T: GgmlType>(
    mkn: (usize, usize, usize),
    blocks_per_row: usize,
    lhs: &[f32],
    blocks: &[T],
    dst: &mut [f32],
    parallel: bool,
) -> Result<()> {
    let (m, k, n) = mkn;
    if m == 0 || n == 0 {
        return Ok(());
    }
    if try_simd_kquant(mkn, blocks_per_row, lhs, blocks, dst, parallel) {
        return Ok(());
    }
    // Fallback for shapes the SIMD row dots cannot take (`k % 8 != 0`):
    // candle's own kernel.
    k_quants::matmul((m, k, n), lhs, blocks, dst)
}

/// SIMD fast path for [`matmul_kquant_impl`]: for the block types the
/// model actually uses this delegates to the *fused* kernels in
/// [`crate::kquant_dot`] — Q8_0, Q2_K and Q4_K on AVX-512, AVX2 and NEON,
/// Q6_K on AVX-512 and AVX2, Q5_K on AVX2, and none at the scalar level.
/// The quantized blocks are decoded inside the dot in SIMD registers, so no
/// f32 weight row is ever materialized (the same design as the IQ2_XXS
/// path).  Other k-quant types fall back to the generic path below:
/// dequantize each weight row once into an f32 scratch, then dot it against
/// every activation row with SIMD FMA.  Returns `true` if a kernel ran.
///
/// Follows [`crate::simd::simd_level`]: AVX-512 or AVX2/FMA on x86_64, NEON
/// on aarch64, and a sequential scalar dot at the scalar level — the same
/// f32-activation semantics everywhere.
fn try_simd_kquant<T: GgmlType>(
    mkn: (usize, usize, usize),
    blocks_per_row: usize,
    lhs: &[f32],
    blocks: &[T],
    dst: &mut [f32],
    parallel: bool,
) -> bool {
    let (m, k, n) = mkn;
    // The SIMD row dots consume `k` in 8-lane chunks with no tail; the
    // scalar level handles any `k`.
    let scalar = crate::simd::simd_level() == crate::simd::SimdLevel::Scalar;
    if !(scalar || k.is_multiple_of(8)) {
        return false;
    }
    // SAFETY: `blocks` is `n * blocks_per_row` T-blocks; reinterpreting it
    // as bytes is always sound (the fused kernels re-cast to their own
    // packed block structs, whose sizes are asserted to match candle's).
    let block_bytes = unsafe {
        std::slice::from_raw_parts(
            blocks.as_ptr() as *const u8,
            std::mem::size_of_val(blocks),
        )
    };
    if crate::kquant_dot::try_matmul_fused(T::DTYPE, mkn, lhs, block_bytes, dst, parallel) {
        return true;
    }
    if m >= crate::simd::TILED_GEMM_MIN_M
        && n >= crate::simd::TILED_GEMM_MIN_N
        && T::BLCK_SIZE <= crate::simd::TILED_GEMM_K_PANEL
    {
        let k_step = (crate::simd::TILED_GEMM_K_PANEL / T::BLCK_SIZE) * T::BLCK_SIZE;
        if crate::simd::try_tiled_gemm(mkn, k_step, lhs, dst, parallel, |row, k0, out| {
            let b0 = row * blocks_per_row + k0 / T::BLCK_SIZE;
            let nb = out.len() / T::BLCK_SIZE;
            T::to_float(&blocks[b0..b0 + nb], out);
        }) {
            return true;
        }
    }
    let dst_ptr = crate::simd::DstPtr::new(dst);
    let worker = move |rows: std::ops::Range<usize>| {
        // One dequantization scratch per task, reused across the task's
        // rows (the weight row is fully dequantized before the SIMD dot).
        let mut wrow = vec![0f32; k];
        for row in rows {
            T::to_float(&blocks[row * blocks_per_row..(row + 1) * blocks_per_row], &mut wrow);
            // SAFETY: `simd_level` only reports levels this CPU supports and
            // `k % 8 == 0` was checked for the SIMD ones, so the
            // target_feature kernel may run; row `row` writes exactly
            // dst[i*n + row] for i in 0..m, disjoint from every other row
            // (see `crate::simd`).
            unsafe { dot_row_simd(m, k, n, lhs, &wrow, row, &dst_ptr) }
        }
    };
    if parallel {
        crate::simd::for_each_row_chunks(n, worker);
    } else {
        worker(0..n);
    }
    true
}

/// SIMD dot of one dequantized weight row against all m activation rows,
/// a tile of lhs rows at a time.  Dispatches on [`crate::simd::simd_level`].
///
/// # Safety
/// At a SIMD level `k % 8 == 0` (the AVX2 / NEON loops consume `k` in 8- /
/// 4-lane chunks with no tail), and only disjoint rows may be handed out
/// per [`crate::simd::DstPtr`].
unsafe fn dot_row_simd(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    wrow: &[f32],
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use crate::simd::SimdLevel;
    match crate::simd::simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => dot_row_avx512(m, k, n, lhs, wrow, row, dst),
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => dot_row_avx2(m, k, n, lhs, wrow, row, dst),
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon | SimdLevel::NeonDotProd | SimdLevel::NeonI8mm | SimdLevel::Sme => {
            dot_row_neon(m, k, n, lhs, wrow, row, dst)
        }
        _ => {
            for i in 0..m {
                let mut acc = 0f32;
                for (a, w) in lhs[i * k..(i + 1) * k].iter().zip(wrow) {
                    acc += a * w;
                }
                dst.write(i * n + row, acc);
            }
        }
    }
}

/// AVX-512 dot of one dequantized weight row against all m activation rows,
/// 8 lhs rows at a time; a `k` tail below 16 columns uses masked loads.
///
/// # Safety
/// The caller must have verified `avx512_available()` and must only hand
/// out disjoint rows per [`crate::simd::DstPtr`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn dot_row_avx512(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    wrow: &[f32],
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;

    const MTILE: usize = 8;
    let tail = k % 16;
    let mask: __mmask16 = ((1u32 << tail) - 1) as u16;
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [_mm512_setzero_ps(); MTILE];
        let mut c = 0;
        while c + 16 <= k {
            let wv = _mm512_loadu_ps(wrow.as_ptr().add(c));
            for (i, a) in acc.iter_mut().enumerate().take(mcnt) {
                *a = _mm512_fmadd_ps(_mm512_loadu_ps(lhs.as_ptr().add((m0 + i) * k + c)), wv, *a);
            }
            c += 16;
        }
        if tail != 0 {
            let wv = _mm512_maskz_loadu_ps(mask, wrow.as_ptr().add(c));
            for (i, a) in acc.iter_mut().enumerate().take(mcnt) {
                let x = _mm512_maskz_loadu_ps(mask, lhs.as_ptr().add((m0 + i) * k + c));
                *a = _mm512_fmadd_ps(x, wv, *a);
            }
        }
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per
            // row (see `crate::simd`).
            dst.write((m0 + i) * n + row, crate::simd::hsum512(*acc_i));
        }
        m0 += MTILE;
    }
}

/// AVX2/FMA dot of one dequantized weight row against all m activation rows,
/// 4 lhs rows at a time.
///
/// # Safety
/// The caller must have verified `avx2_fma_available()` and `k % 8 == 0`
/// (the loop consumes `k` in 8-lane chunks with no tail), and must only
/// hand out disjoint rows per [`crate::simd::DstPtr`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn dot_row_avx2(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    wrow: &[f32],
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::x86_64::*;

    const MTILE: usize = 4;
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [_mm256_setzero_ps(); MTILE];
        let mut c = 0;
        while c + 8 <= k {
            let wv = _mm256_loadu_ps(wrow[c..c + 8].as_ptr());
            for i in 0..mcnt {
                let a = _mm256_loadu_ps(lhs[(m0 + i) * k + c..].as_ptr());
                acc[i] = _mm256_fmadd_ps(a, wv, acc[i]);
            }
            c += 8;
        }
        // `mcnt` can be < MTILE at the tail; iterate only the live lanes.
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per
            // row (see `crate::simd`).
            dst.write((m0 + i) * n + row, crate::simd::hsum256(*acc_i));
        }
        m0 += MTILE;
    }
}

/// NEON dot of one dequantized weight row against all m activation rows,
/// 4 lhs rows at a time.
///
/// # Safety
/// The caller must have verified `neon_available()` and `k % 8 == 0`
/// (the loop consumes `k` in 4-lane chunks with no tail), and must only
/// hand out disjoint rows per [`crate::simd::DstPtr`].
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)] // (m, k, n) is the matmul shape; kept flat for the hot loop
unsafe fn dot_row_neon(
    m: usize,
    k: usize,
    n: usize,
    lhs: &[f32],
    wrow: &[f32],
    row: usize,
    dst: &crate::simd::DstPtr,
) {
    use std::arch::aarch64::*;

    const MTILE: usize = 4;
    let mut m0 = 0;
    while m0 < m {
        let mcnt = (m - m0).min(MTILE);
        let mut acc = [vdupq_n_f32(0.0); MTILE];
        let mut c = 0;
        while c + 8 <= k {
            let w0 = vld1q_f32(wrow[c..c + 4].as_ptr());
            let w1 = vld1q_f32(wrow[c + 4..c + 8].as_ptr());
            for i in 0..mcnt {
                let a = lhs[(m0 + i) * k + c..].as_ptr();
                acc[i] = vfmaq_f32(acc[i], vld1q_f32(a), w0);
                acc[i] = vfmaq_f32(acc[i], vld1q_f32(a.add(4)), w1);
            }
            c += 8;
        }
        // `mcnt` can be < MTILE at the tail; iterate only the live lanes.
        for (i, acc_i) in acc.iter().enumerate().take(mcnt) {
            // SAFETY: row `row` owns dst[i*n + row] for all i; disjoint per
            // row (see `crate::simd`).
            dst.write((m0 + i) * n + row, crate::simd::hsum128(*acc_i));
        }
        m0 += MTILE;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::k_quants::{BlockQ2K, BlockQ4K, BlockQ8_0};
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Tensor};

    /// Quantize a random `[n, k]` f32 tensor with `dtype` and return a
    /// borrowed view of its blocks.
    fn quantized_blocks<T: GgmlType>(n: usize, k: usize, dtype: GgmlDType) -> Vec<T> {
        let data: Vec<f32> = (0..n * k)
            .map(|i| ((((i as u64) * 2654435761) % 100000) as f32 / 1000.0) - 50.0)
            .collect();
        let t = Tensor::from_vec(data, (n, k), &Device::Cpu).unwrap();
        let qt = QTensor::quantize(&t, dtype).unwrap();
        // `data()` exposes the raw block bytes of candle's quantized storage,
        // which is a `Vec<T>` allocation — T-aligned by construction, so the
        // reinterpret below is sound (every byte pattern is a valid block).
        let bytes = qt.data().unwrap();
        assert!(bytes.len().is_multiple_of(std::mem::size_of::<T>()));
        let ptr = bytes.as_ptr() as *const T;
        let len = bytes.len() / std::mem::size_of::<T>();
        let blocks = unsafe { std::slice::from_raw_parts(ptr, len) };
        blocks.to_vec()
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn uses_q8_act_fallback(dtype: GgmlDType, m: usize, k: usize, n: usize) -> bool {
        let q8_supported = matches!(
            dtype,
            GgmlDType::Q8_0
                | GgmlDType::Q4K
                | GgmlDType::Q5K
                | GgmlDType::Q6K
                | GgmlDType::Q2K
        );
        match crate::simd::simd_level() {
            #[cfg(target_arch = "x86_64")]
            crate::simd::SimdLevel::Avx512Vnni => {
                q8_supported && crate::kquant_dot::avx512_vnni_prefers_vnni(k, n)
            }
            #[cfg(target_arch = "aarch64")]
            crate::simd::SimdLevel::NeonDotProd | crate::simd::SimdLevel::NeonI8mm => true,
            #[cfg(target_arch = "aarch64")]
            crate::simd::SimdLevel::Sme => {
                let tiled_sme = m >= crate::simd::TILED_GEMM_MIN_M
                    && n >= crate::simd::TILED_GEMM_MIN_N
                    && q8_supported
                    && crate::simd_sme::svl_f32().is_some();
                q8_supported
                    && !tiled_sme
                    && (crate::simd::neon_i8mm_available()
                        || crate::simd::neon_dotprod_available())
            }
            _ => {
                let _ = (m, k, n);
                false
            }
        }
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn assert_q8_and_f32_parity(
        label: &str,
        (m, k, n): (usize, usize, usize),
        lhs: &[f32],
        weights: &[f32],
        got: &[f32],
    ) {
        let act_bpr = k / 32;
        let mut qact = vec![crate::kquant_dot::ActQ8_0::ZERO; m * act_bpr];
        for i in 0..m {
            crate::kquant_dot::quantize_row_q8_0_ref(
                &lhs[i * k..(i + 1) * k],
                &mut qact[i * act_bpr..(i + 1) * act_bpr],
            );
        }
        for (i, fastv) in got.iter().enumerate() {
            let (ii, jj) = (i / n, i % n);
            let mut q8_ref = 0f64;
            let mut q8_mag = 0f64;
            let mut f32_ref = 0f64;
            let mut f32_mag = 0f64;
            for bi in 0..act_bpr {
                let ab = &qact[ii * act_bpr + bi];
                let mut s = 0f64;
                let mut s_mag = 0f64;
                for t in 0..32 {
                    let wv = weights[jj * k + bi * 32 + t];
                    let qterm = ab.qs[t] as f64 * wv as f64;
                    s += qterm;
                    s_mag += qterm.abs();
                    let term = lhs[ii * k + bi * 32 + t] as f64 * wv as f64;
                    f32_ref += term;
                    f32_mag += term.abs();
                }
                q8_ref += ab.d as f64 * s;
                q8_mag += ab.d as f64 * s_mag;
            }
            let qtol = 1e-5 * q8_mag.max(q8_ref.abs()).max(1.0);
            assert!(
                (*fastv as f64 - q8_ref).abs() <= qtol,
                "{label}: dst[{i}] fast={fastv} q8-ref={q8_ref} (tol {qtol})"
            );
            let ftol = 2e-3 * f32_mag.max(f32_ref.abs()).max(1.0);
            assert!(
                (*fastv as f64 - f32_ref).abs() <= ftol,
                "{label}: dst[{i}] fast={fastv} f32-gemm={f32_ref} (tol {ftol})"
            );
        }
    }

    fn run_case<T: GgmlType>(dtype: GgmlDType, m: usize, k: usize, n: usize) {
        let blocks = quantized_blocks::<T>(n, k, dtype);
        // Activation rows, overlapping ranges so no accidental zero rows.
        let lhs: Vec<f32> = (0..m * k)
            .map(|i| (((i * 40503) % 1000) as f32 / 100.0) - 5.0)
            .collect();

        let mut fast = vec![0f32; m * n];
        matmul_kquant::<T>((m, k, n), &lhs, &blocks, &mut fast).unwrap();

        // Reference: a true f32 GEMM over the dequantised weights.  (Candle's
        // own `k_quants::matmul` quantises the activations to Q8_0 before the
        // dot, so it is NOT the right reference for this kernel — joshua dots
        // f32 activations, the same semantics as its IQ2_XXS path.)
        //
        // Accumulation order: when a SIMD fused kernel is active, replicate
        // its exact lane order with `mul_add` (single rounding) so the
        // comparison is pinned at FMA-rounding level.  AVX-512 kernels are
        // 16-lane, AVX2 8-lane; the NEON kernels accumulate in a float32x4_t
        // (4 lanes) for every dtype.  Without SIMD the scalar kernel accumulates
        // sequentially with two roundings per term.
        let mut w = vec![0f32; n * k];
        T::to_float(&blocks, &mut w);
        let level = crate::simd::simd_level();
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        if uses_q8_act_fallback(dtype, m, k, n) {
            assert_q8_and_f32_parity(
                &format!("{dtype:?} ({level:?})"),
                (m, k, n),
                &lhs,
                &w,
                &fast,
            );
            return;
        }
        let lanes: usize = match level {
            crate::simd::SimdLevel::Avx512 | crate::simd::SimdLevel::Avx512Vnni => 16,
            crate::simd::SimdLevel::Avx2 => 8,
            crate::simd::SimdLevel::Neon
            | crate::simd::SimdLevel::NeonDotProd
            | crate::simd::SimdLevel::NeonI8mm
            | crate::simd::SimdLevel::Sme => 4,
            crate::simd::SimdLevel::Scalar => 1,
        };
        for (i, fastv) in fast.iter().enumerate() {
            let (ii, jj) = (i / n, i % n);
            let mut acc = 0f32;
            if lanes == 1 {
                for (kk, wv) in w[jj * k..(jj + 1) * k].iter().enumerate() {
                    acc += lhs[ii * k + kk] * wv;
                }
            } else {
                let mut accv = [0f32; 16];
                let mut c = 0;
                while c + lanes <= k {
                    for l in 0..lanes {
                        accv[l] = lhs[ii * k + c + l].mul_add(w[jj * k + c + l], accv[l]);
                    }
                    c += lanes;
                }
                acc = accv[..lanes].iter().sum::<f32>();
            }
            let tol = 1e-4 * acc.abs().max(1.0);
            assert!(
                (fastv - acc).abs() <= tol,
                "{dtype:?}: dst[{i}] fast={} f32-gemm={} (tol {tol})",
                fast[i],
                acc
            );
        }
    }

    /// Smoke test against candle's own kernel: both dequantise the same
    /// weights, so a decode bug would blow past this tolerance even though
    /// candle's activation quantisation (Q8_0) makes the two disagree by
    /// ~0.1-0.5%.
    #[test]
    fn still_close_to_candle_quantised_activation_path() {
        let (m, k, n) = (2, 256, 9);
        let lhs: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.01 - 1.0).collect();
        macro_rules! check {
            ($ty:ty, $dt:expr) => {{
                let blocks = quantized_blocks::<$ty>(n, k, $dt);
                let mut fast = vec![0f32; m * n];
                matmul_kquant::<$ty>((m, k, n), &lhs, &blocks, &mut fast).unwrap();
                let mut candle = vec![0f32; m * n];
                k_quants::matmul((m, k, n), &lhs, &blocks, &mut candle).unwrap();
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                let skip_candle_tol = if uses_q8_act_fallback($dt, m, k, n) {
                    let mut weights = vec![0f32; n * k];
                    <$ty>::to_float(&blocks, &mut weights);
                    assert_q8_and_f32_parity(
                        &format!("{:?} candle-cmp", $dt),
                        (m, k, n),
                        &lhs,
                        &weights,
                        &fast,
                    );
                    true
                } else {
                    false
                };
                #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                let skip_candle_tol = false;
                if !skip_candle_tol {
                    for (i, v) in fast.iter().enumerate() {
                        // Candle's activation quantisation shifts individual dots
                        // by up to ~5% on adversarial data; 1e-1 still catches any
                        // decode/scale bug (those blow past 2x, like the original
                        // IQ2_XXS block-offset bug did).
                        let tol = 1e-1 * candle[i].abs().max(1.0);
                        assert!(
                            (v - candle[i]).abs() <= tol,
                            "{:?}: dst[{i}] fast={} candle={} (tol {tol})",
                            $dt,
                            fast[i],
                            candle[i]
                        );
                    }
                }
            }};
        }
        check!(BlockQ8_0, GgmlDType::Q8_0);
        check!(BlockQ2K, GgmlDType::Q2K);
        check!(BlockQ4K, GgmlDType::Q4K);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q8_0_matches_candle_scalar() {
        run_case::<BlockQ8_0>(GgmlDType::Q8_0, 3, 512, 17);
        run_case::<BlockQ8_0>(GgmlDType::Q8_0, 1, 256, 64);
        run_case::<BlockQ8_0>(GgmlDType::Q8_0, 5, 128, 9);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q2k_matches_candle_scalar() {
        run_case::<BlockQ2K>(GgmlDType::Q2K, 3, 512, 11);
        run_case::<BlockQ2K>(GgmlDType::Q2K, 1, 256, 40);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q4k_matches_candle_scalar() {
        run_case::<BlockQ4K>(GgmlDType::Q4K, 3, 512, 13);
        run_case::<BlockQ4K>(GgmlDType::Q4K, 4, 768, 25);
    }

    /// The same correctness checks through the NEON path (aarch64).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_matches_candle_scalar() {
        run_case::<BlockQ8_0>(GgmlDType::Q8_0, 3, 512, 17);
        run_case::<BlockQ8_0>(GgmlDType::Q8_0, 1, 256, 64);
        run_case::<BlockQ8_0>(GgmlDType::Q8_0, 5, 128, 9);
        run_case::<BlockQ2K>(GgmlDType::Q2K, 3, 512, 11);
        run_case::<BlockQ2K>(GgmlDType::Q2K, 1, 256, 40);
        run_case::<BlockQ4K>(GgmlDType::Q4K, 3, 512, 13);
        run_case::<BlockQ4K>(GgmlDType::Q4K, 4, 768, 25);
        // The real model's shapes.
        run_case::<BlockQ2K>(GgmlDType::Q2K, 1, 7680, 2048);
        run_case::<BlockQ4K>(GgmlDType::Q4K, 1, 2048, 7680);
        run_case::<BlockQ8_0>(GgmlDType::Q8_0, 32, 4096, 4096);
    }

    /// `decode_raw_to_f32` must decode every K-quant GGUF id (10..=15) from
    /// raw file bytes: the streamed loader sizes reads through
    /// `gguf_ext::type_size_bytes`, and this decoder must agree with candle's
    /// block layouts element-for-element.
    #[test]
    fn decode_raw_to_f32_handles_all_k_quants() {
        use candle_core::quantized::k_quants::{
            BlockQ2K, BlockQ3K, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8K,
        };
        macro_rules! check {
            ($id:expr, $ty:ty) => {{
                let n = 3usize;
                let k = 256usize; // QK_K
                let blocks = quantized_blocks::<$ty>(n, k, <$ty as GgmlType>::DTYPE);
                let elems = n * k;
                let block_bytes = std::mem::size_of::<$ty>();
                let mut bytes = Vec::with_capacity(blocks.len() * block_bytes);
                for b in &blocks {
                    let ptr = b as *const $ty as *const u8;
                    bytes.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(ptr, block_bytes)
                    });
                }
                let decoded = decode_raw_to_f32($id, &bytes, elems)
                    .unwrap()
                    .unwrap_or_else(|| panic!("dtype {} must decode", $id));
                let mut w = vec![0f32; elems];
                <$ty as GgmlType>::to_float(&blocks, &mut w);
                for (i, (x, y)) in decoded.iter().zip(w.iter()).enumerate() {
                    let tol = 1e-6 * y.abs().max(1.0);
                    assert!(
                        (x - y).abs() <= tol,
                        "dtype {} elem {i}: decoded={x} to_float={y} (tol {tol})",
                        $id
                    );
                }
            }};
        }
        check!(10, BlockQ2K);
        check!(11, BlockQ3K);
        check!(12, BlockQ4K);
        check!(13, BlockQ5K);
        check!(14, BlockQ6K);
        check!(15, BlockQ8K);
    }

    /// Parallel and serial execution must agree bit-for-bit (rows are
    /// computed independently with identical operations).
    #[test]
    fn threaded_matches_serial_bit_exact() {
        let blocks = quantized_blocks::<BlockQ8_0>(24, 256, GgmlDType::Q8_0);
        let lhs: Vec<f32> = (0..3 * 256).map(|i| (i as f32) * 0.01 - 1.0).collect();

        let mut par = vec![0f32; 3 * 24];
        matmul_kquant::<BlockQ8_0>((3, 256, 24), &lhs, &blocks, &mut par).unwrap();

        let mut ser = vec![0f32; 3 * 24];
        matmul_kquant_serial::<BlockQ8_0>((3, 256, 24), &lhs, &blocks, &mut ser).unwrap();

        assert_eq!(par, ser, "parallel and serial matmul must be bit-identical");
    }

    #[test]
    fn single_row_matches_batched_fused_kernel_bit_exact() {
        let (k, n) = (1024, 17);
        macro_rules! check {
            ($ty:ty, $dt:expr) => {{
                let blocks = quantized_blocks::<$ty>(n, k, $dt);
                let mut single = vec![0.0; n];
                for m in [2, 8, 9, 17] {
                    let lhs: Vec<f32> = (0..m * k)
                        .map(|i| ((i * 40503 % 1000) as f32 - 500.0) / 100.0).collect();
                    let mut batch = vec![0.0; m * n];
                    matmul_kquant::<$ty>((m, k, n), &lhs, &blocks, &mut batch).unwrap();
                    for (input, got) in lhs.chunks_exact(k).zip(batch.chunks_exact(n)) {
                        matmul_kquant::<$ty>((1, k, n), input, &blocks, &mut single).unwrap();
                        assert_eq!(single, got, "{:?}, m={m}", $dt);
                    }
                }
            }};
        }
        check!(BlockQ8_0, GgmlDType::Q8_0);
        check!(BlockQ2K, GgmlDType::Q2K);
        check!(BlockQ4K, GgmlDType::Q4K);
    }

    /// Below the L1-tiled prefill cutoff (`m < TILED_GEMM_MIN_M || n < TILED_GEMM_MIN_N`),
    /// the fused Q6_K and Q5_K row kernels must reproduce the dequantize-then-dot
    /// path (candle's `to_float` row, then [`dot_row_simd`]) bit for bit: through
    /// the dispatcher at whatever SIMD level this process selected, and on x86_64
    /// also through the AVX2 kernels directly against [`dot_row_avx2`], so an
    /// AVX-512 host still checks them.  k = 6144 and 14336 are the real model's
    /// Q5_K `ssm_out` and a Q6_K `ffn_down`-sized row.
    fn assert_fused_matches_dequantized_row_dot<T: GgmlType>(dtype: GgmlDType) {
        let n = 17;
        for k in [256, 1024, 6144, 14336] {
            let blocks = quantized_blocks::<T>(n, k, dtype);
            let mut weights = vec![0f32; n * k];
            T::to_float(&blocks, &mut weights);
            for m in [1, 3, 4, 5, 8, 9, 17] {
                let lhs: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 40503 % 997) as f32 - 500.0) / 100.0).collect();
                let mut got = vec![0f32; m * n];
                matmul_kquant::<T>((m, k, n), &lhs, &blocks, &mut got).unwrap();
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                if uses_q8_act_fallback(dtype, m, k, n) {
                    assert_q8_and_f32_parity(
                        &format!("{dtype:?} fused m={m} k={k} n={n}"),
                        (m, k, n),
                        &lhs,
                        &weights,
                        &got,
                    );
                    continue;
                }
                let mut want = vec![0f32; m * n];
                let dst = crate::simd::DstPtr::new(&mut want);
                for row in 0..n {
                    // Reference is exactly the previous generic path.
                    unsafe {
                        dot_row_simd(m, k, n, &lhs, &weights[row * k..(row + 1) * k], row, &dst);
                    }
                }
                assert_eq!(got, want, "{dtype:?} m={m}, k={k}");

                #[cfg(target_arch = "x86_64")]
                if crate::simd::avx2_fma_available() {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            blocks.as_ptr() as *const u8,
                            std::mem::size_of_val(blocks.as_slice()),
                        )
                    };
                    let mut want = vec![0f32; m * n];
                    let dst = crate::simd::DstPtr::new(&mut want);
                    for row in 0..n {
                        // SAFETY: AVX2/FMA checked above, k % 8 == 0.
                        unsafe {
                            dot_row_avx2(m, k, n, &lhs, &weights[row * k..(row + 1) * k], row, &dst);
                        }
                    }
                    for parallel in [false, true] {
                        let mut got = vec![0f32; m * n];
                        assert!(crate::kquant_dot::try_matmul_fused_avx2(
                            dtype, (m, k, n), &lhs, bytes, &mut got, parallel
                        ));
                        assert_eq!(got, want, "AVX2 {dtype:?} m={m}, k={k}, parallel={parallel}");
                    }
                }
            }
        }
    }

    #[test]
    fn fused_q6k_matches_dequantized_row_dot_bit_exact() {
        assert_fused_matches_dequantized_row_dot::<BlockQ6K>(GgmlDType::Q6K);
    }

    #[test]
    fn fused_q5k_matches_dequantized_row_dot_bit_exact() {
        assert_fused_matches_dequantized_row_dot::<BlockQ5K>(GgmlDType::Q5K);
    }

    /// At tiled prefill shapes (`m >= TILED_GEMM_MIN_M && n >= TILED_GEMM_MIN_N`),
    /// Q6_K and Q5_K still decode bit-identical weights to `to_float` and
    /// accumulate in `TILED_GEMM_K_PANEL`-blocked FMA order.  Verify bit-exact
    /// agreement with that blocked reference (and tight f32 parity with
    /// [`dot_row_simd`]) across full panels, +1 masked tail columns, and
    /// multi-panel widths (`n = 32, 33, 48`, `m = 16, 17, 32`), both serial
    /// and parallel.
    fn assert_tiled_matches_blocked_to_float<T: GgmlType>(dtype: GgmlDType) {
        use crate::simd::{SimdLevel, TILED_GEMM_K_PANEL};

        let is_simd = crate::simd::simd_level() != SimdLevel::Scalar;
        for n in [32usize, 33, 48] {
            for k in [256usize, 768] {
                let blocks = quantized_blocks::<T>(n, k, dtype);
                let mut weights = vec![0f32; n * k];
                T::to_float(&blocks, &mut weights);
                for m in [16usize, 17, 32] {
                    let lhs: Vec<f32> = (0..m * k)
                        .map(|i| ((i * 40503 % 997) as f32 - 500.0) / 100.0)
                        .collect();
                    let mut got = vec![0f32; m * n];
                    matmul_kquant::<T>((m, k, n), &lhs, &blocks, &mut got).unwrap();

                    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                    if uses_q8_act_fallback(dtype, m, k, n) {
                        assert_q8_and_f32_parity(
                            &format!("{dtype:?} tiled m={m} k={k} n={n}"),
                            (m, k, n),
                            &lhs,
                            &weights,
                            &got,
                        );
                        continue;
                    }

                    let mut blocked = vec![0f32; m * n];
                    for ii in 0..m {
                        for jj in 0..n {
                            let mut total = 0f32;
                            let mut k0 = 0;
                            while k0 < k {
                                let k_end = (k0 + TILED_GEMM_K_PANEL).min(k);
                                let mut psum = 0f32;
                                for kk in k0..k_end {
                                    psum = lhs[ii * k + kk].mul_add(weights[jj * k + kk], psum);
                                }
                                total = if k0 == 0 { psum } else { total + psum };
                                k0 = k_end;
                            }
                            blocked[ii * n + jj] = total;
                        }
                    }

                    let mut row_dot = vec![0f32; m * n];
                    let dst = crate::simd::DstPtr::new(&mut row_dot);
                    for row in 0..n {
                        unsafe {
                            dot_row_simd(m, k, n, &lhs, &weights[row * k..(row + 1) * k], row, &dst);
                        }
                    }

                    if is_simd {
                        assert_eq!(got, blocked, "tiled {dtype:?} m={m}, k={k}, n={n}");
                    } else {
                        assert_eq!(got, row_dot, "scalar {dtype:?} m={m}, k={k}, n={n}");
                    }
                    for (idx, (&g, &r)) in got.iter().zip(&row_dot).enumerate() {
                        let tol = 1e-3 * r.abs().max(1.0);
                        assert!(
                            (g - r).abs() <= tol,
                            "tiled {dtype:?} m={m}, k={k}, n={n} dst[{idx}]: {g} vs {r} (tol {tol})"
                        );
                    }

                    #[cfg(target_arch = "x86_64")]
                    if crate::simd::avx2_fma_available() {
                        let bytes = unsafe {
                            std::slice::from_raw_parts(
                                blocks.as_ptr() as *const u8,
                                std::mem::size_of_val(blocks.as_slice()),
                            )
                        };
                        for parallel in [false, true] {
                            let mut avx2_got = vec![0f32; m * n];
                            assert!(crate::kquant_dot::try_matmul_fused_avx2(
                                dtype,
                                (m, k, n),
                                &lhs,
                                bytes,
                                &mut avx2_got,
                                parallel
                            ));
                            assert_eq!(
                                avx2_got, blocked,
                                "AVX2 tiled {dtype:?} m={m}, k={k}, n={n}, parallel={parallel}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tiled_q6k_matches_blocked_to_float_bit_exact() {
        assert_tiled_matches_blocked_to_float::<BlockQ6K>(GgmlDType::Q6K);
    }

    #[test]
    fn tiled_q5k_matches_blocked_to_float_bit_exact() {
        assert_tiled_matches_blocked_to_float::<BlockQ5K>(GgmlDType::Q5K);
    }

    /// The row splitter behind `crate::simd::for_each_row_chunks` must not
    /// change a single bit of the result.  Run at every awkward row count —
    /// below the `n < 8` serial cutoff, exactly on a chunk boundary and not
    /// on one — for a dtype that reaches the chunked dequant+dot route
    /// (Q4_0 everywhere, Q6_K on NEON, Q5_K on NEON and AVX-512, and every
    /// dtype here at the scalar level) and for the fused route's
    /// `for_each_row` (Q8_0 at every SIMD level, Q6_K on x86_64, Q5_K on
    /// AVX2).
    ///
    /// The chunked path only engages when the pool has more than one thread
    /// (`available_parallelism` on the test host: 16); on a single-core host
    /// the assertions still hold, they just exercise the serial fast path.
    #[test]
    fn chunked_row_split_matches_serial_bit_exact_at_awkward_n() {
        const M: usize = 3;
        const K: usize = 256;
        macro_rules! parity {
            ($ty:ty, $dtype:expr) => {{
                for n in [1usize, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 129, 1000] {
                    let blocks = quantized_blocks::<$ty>(n, K, $dtype);
                    let lhs: Vec<f32> = (0..M * K)
                        .map(|i| (((i * 40503) % 997) as f32 / 317.0) - 1.5)
                        .collect();

                    let mut par = vec![0f32; M * n];
                    matmul_kquant::<$ty>((M, K, n), &lhs, &blocks, &mut par).unwrap();

                    let mut ser = vec![0f32; M * n];
                    matmul_kquant_serial::<$ty>((M, K, n), &lhs, &blocks, &mut ser).unwrap();

                    assert_eq!(
                        par, ser,
                        "{}: parallel and serial must be bit-identical at n={n}",
                        stringify!($dtype)
                    );
                }
            }};
        }
        parity!(BlockQ6K, GgmlDType::Q6K);
        parity!(BlockQ5K, GgmlDType::Q5K);
        parity!(BlockQ4_0, GgmlDType::Q4_0);
        parity!(BlockQ8_0, GgmlDType::Q8_0);
    }

    #[test]
    fn rejects_bad_shapes() {
        let blocks = quantized_blocks::<BlockQ8_0>(2, 256, GgmlDType::Q8_0);
        let lhs = vec![0f32; 256];
        let mut dst = vec![0f32; 2];
        // k not a multiple of the block size.
        assert!(matmul_kquant::<BlockQ8_0>((1, 100, 2), &lhs, &blocks, &mut dst).is_err());
        // Wrong block count for (m, k, n).
        assert!(matmul_kquant::<BlockQ8_0>((1, 256, 4), &lhs, &blocks, &mut dst).is_err());
        // Mismatched lhs/dst lengths.
        assert!(matmul_kquant::<BlockQ8_0>((1, 256, 2), &[0.0], &blocks, &mut dst).is_err());
    }

    // ── try_fast_cpu_qmatmul (the QMatMul::QTensor forward hook) ────────────

    /// Build a quantized `[n, k]` QTensor and matching activations.
    fn qtensor_and_xs(
        n: usize,
        k: usize,
        dtype: GgmlDType,
        m: usize,
    ) -> (candle_core::quantized::QTensor, Tensor) {
        let data: Vec<f32> = (0..n * k)
            .map(|i| ((((i as u64) * 2654435761) % 100000) as f32 / 1000.0) - 50.0)
            .collect();
        let t = Tensor::from_vec(data, (n, k), &Device::Cpu).unwrap();
        let qt = candle_core::quantized::QTensor::quantize(&t, dtype).unwrap();
        let xs: Vec<f32> = (0..m * k).map(|i| (((i * 40503) % 997) as f32 / 317.0) - 1.5).collect();
        let xs = Tensor::from_vec(xs, (m, k), &Device::Cpu).unwrap();
        (qt, xs)
    }

    /// The dispatch policy's documented deferrals (see
    /// [`try_fast_cpu_qmatmul`]): on aarch64 dotprod builds Q4_K with
    /// `n % 8 == 0` goes to candle's repacked kernel, and anything below
    /// `m = 8` goes to candle's NEON vec_dots.  Every other input takes the
    /// fast path on every architecture.
    fn deferred_by_policy(dtype: GgmlDType, m: usize, n: usize) -> bool {
        #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
        {
            dtype == GgmlDType::Q4K && n.is_multiple_of(8) || m < 8
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
        {
            let _ = (dtype, m, n);
            false
        }
    }

    /// Run the same kernel the hook runs, straight off raw weight bytes, with
    /// `lhs` supplied by the caller.  Mirrors the hook's own dtype dispatch, so
    /// a reference arm differs from the hook only in where `lhs` came from.
    fn kernel_from_bytes(
        dtype: GgmlDType,
        (m, k, n): (usize, usize, usize),
        lhs: &[f32],
        dst: &mut [f32],
        bytes: &[u8],
    ) {
        macro_rules! kquant {
            ($ty:ty) => {{
                let block_bytes = std::mem::size_of::<$ty>();
                assert!(bytes.len().is_multiple_of(block_bytes), "{dtype:?}: bytes");
                // SAFETY: candle's QStorage holds whole blocks, so the byte
                // length is a multiple of the block size; every byte pattern
                // is a valid block (the same cast candle's own reader makes).
                let blocks = unsafe {
                    std::slice::from_raw_parts(
                        bytes.as_ptr() as *const $ty,
                        bytes.len() / block_bytes,
                    )
                };
                matmul_kquant::<$ty>((m, k, n), lhs, blocks, dst).unwrap();
            }};
        }
        match dtype {
            GgmlDType::Q8_0 => kquant!(BlockQ8_0),
            GgmlDType::Q2K => kquant!(BlockQ2K),
            GgmlDType::Q4K => kquant!(BlockQ4K),
            GgmlDType::Q4_0 => kquant!(BlockQ4_0),
            GgmlDType::Q5K => kquant!(BlockQ5K),
            GgmlDType::Q6K => kquant!(BlockQ6K),
            other => panic!("{other:?} is not in this test's dtype list"),
        }
    }

    /// The fast path must reproduce candle's dequantize-then-gemm for every
    /// dtype it accepts — including Q5_K and Q6_K, whether fused (x86_64) or
    /// on the generic dequant+dot route (NEON).  Tolerances absorb
    /// accumulation-order and FMA rounding only (same contract as `run_case`
    /// above).
    ///
    /// Policy-aware: under the measured dispatch policy some inputs are
    /// deferred to candle (`None`); when that happens we just assert the
    /// deferral is the documented one instead of checking numerics.
    #[test]
    fn fast_cpu_qmatmul_matches_candle_dequantized_gemm() {
        let dev = Device::Cpu;
        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q4K,
            GgmlDType::Q6K,
            GgmlDType::Q5K,
            GgmlDType::Q4_0,
        ] {
            let (qt, xs) = qtensor_and_xs(48, 256, dtype, 3);
            match try_fast_cpu_qmatmul(&qt, &xs) {
                None => assert!(
                    deferred_by_policy(dtype, 3, 48),
                    "{dtype:?}: unexpected deferral"
                ),
                Some(out) => {
                    let out = out.unwrap();
                    assert_eq!(out.dims(), &[3, 48]);
                    let w = qt.dequantize(&dev).unwrap(); // [n, k] f32
                    let reference = xs.matmul(&w.t().unwrap()).unwrap();
                    let fast = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    let refr =
                        reference.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                    if uses_q8_act_fallback(dtype, 3, 256, 48) {
                        let lhs = xs.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                        let weights = w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                        assert_q8_and_f32_parity(
                            &format!("{dtype:?} fast_cpu_qmatmul"),
                            (3, 256, 48),
                            &lhs,
                            &weights,
                            &fast,
                        );
                        continue;
                    }
                    for (i, (a, b)) in fast.iter().zip(refr.iter()).enumerate() {
                        let tol = 2e-2 * b.abs().max(1.0);
                        assert!(
                            (a - b).abs() <= tol,
                            "{dtype:?}: dst[{i}] fast={a} candle-gemm={b} (tol {tol})"
                        );
                    }
                }
            }
        }
    }

    /// Issue #118 (candidate 1): `try_fast_cpu_qmatmul` borrows the activations
    /// out of candle's storage instead of materializing them per call.  The
    /// borrow must be a *strict* optimization — same bytes, same kernel, so the
    /// hook's output must be bit-identical to the owned-copy path it replaced.
    ///
    /// `check` pins three things for one `(qt, xs)` pair, with `owned` holding
    /// what the pre-borrow code handed the kernel (`flatten_all().to_vec1()`):
    ///
    /// 1. `buf[start..start + m·k]` is bit-identical to that copy — compared
    ///    on `to_bits()`, so `-0.0` and `0.0` cannot pass as equal;
    /// 2. the hook, fed `xs`, is bit-identical to the same kernel fed `owned`;
    /// 3. a deferral is a documented policy deferral, never a silent one.
    ///
    /// It runs on both a plain tensor (`start_offset == 0`) and a contiguous
    /// view *with* a non-zero `start_offset` (row 1 of a `[2, k]` tensor) —
    /// the case the offset arithmetic exists for, and the one that would go
    /// unnoticed if only offset-0 inputs were checked.
    ///
    /// Plus the load-bearing part of the gate: a strided view holds the same
    /// element count in a different memory order, so the hook must refuse it
    /// rather than read it row-major.
    #[test]
    fn borrowed_activations_are_bit_identical_to_the_owned_copy() {
        let check = |tag: &str,
                     qt: &QTensor,
                     xs: &Tensor,
                     owned: &[f32],
                     m: usize,
                     k: usize,
                     n: usize| {
            assert!(xs.is_contiguous(), "{tag}: activations must be contiguous");
            assert_eq!(owned.len(), m * k, "{tag}: activation count");

            // (1) The borrow, inlined exactly as the hook does it.
            let (storage, layout) = xs.storage_and_layout();
            let cpu = match &*storage {
                Storage::Cpu(c) => c,
                other => panic!("{tag}: expected CPU storage, got {other:?}"),
            };
            let buf = cpu.as_slice::<f32>().unwrap();
            let start = layout.start_offset();
            let borrowed = &buf[start..start + owned.len()];
            for (i, (a, b)) in owned.iter().zip(borrowed).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{tag}: activation {i}");
            }

            // (2)+(3) The hook itself, through the same kernel fed `owned`.
            match try_fast_cpu_qmatmul(qt, xs) {
                Some(hook) => {
                    let got = hook.unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    let mut want = vec![0f32; m * n];
                    kernel_from_bytes(qt.dtype(), (m, k, n), owned, &mut want, &qt.data().unwrap());
                    assert_eq!(got.len(), want.len(), "{tag}");
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{tag}: dst[{i}]");
                    }
                }
                None => assert!(
                    deferred_by_policy(qt.dtype(), m, n),
                    "{tag}: unexpected deferral"
                ),
            }
        };

        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q4K,
            GgmlDType::Q6K,
            GgmlDType::Q5K,
            GgmlDType::Q4_0,
        ] {
            // n=100 is not a multiple of 8, so Q4_K is not deferred even on a
            // dotprod build; m sweeps the decode (1) and prefill (16) regimes.
            for m in [1usize, 16] {
                let (k, n) = (256usize, 100usize);
                let (qt, xs) = qtensor_and_xs(n, k, dtype, m);
                let owned: Vec<f32> = xs.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                check(&format!("{dtype:?} m={m}"), &qt, &xs, &owned, m, k, n);

                // Contiguous view whose elements do *not* start at offset 0.
                let wide: Vec<f32> = (0..2 * k).map(|i| i as f32 * 0.01 - 3.0).collect();
                let wide = Tensor::from_vec(wide, (2, k), &Device::Cpu).unwrap();
                let view = wide.narrow(0, 1, 1).unwrap();
                {
                    let (_storage, layout) = view.storage_and_layout();
                    assert_ne!(layout.start_offset(), 0, "{dtype:?}: view must be offset");
                }
                let owned_view: Vec<f32> = view.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                check(&format!("{dtype:?} offset view"), &qt, &view, &owned_view, 1, k, n);

                // The gate: same element count, different memory order.
                let wide = Tensor::from_vec(
                    (0..4 * k).map(|i| i as f32 * 0.01 - 3.0).collect::<Vec<_>>(),
                    (2, 2 * k),
                    &Device::Cpu,
                )
                .unwrap();
                let strided = wide.narrow(1, k, k).unwrap();
                assert!(!strided.is_contiguous(), "{dtype:?}: strided view");
                assert!(try_fast_cpu_qmatmul(&qt, &strided).is_none(), "{dtype:?}");
            }
        }
    }

    /// Real model shapes from the Qwen3-Coder-30B-A3B Q4_K_M GGUF: expert
    /// gate/up [768, 2048] Q4_K, early-layer ffn_down/attn_v [2048, 768] /
    /// [512, 2048] Q6_K — in the prefill regime (m=16), where the parallel
    /// path is supposed to run.
    #[test]
    fn fast_cpu_qmatmul_at_model_shapes() {
        for (dtype, n, k) in [
            (GgmlDType::Q4K, 768usize, 2048usize),
            (GgmlDType::Q6K, 2048, 768),
            (GgmlDType::Q6K, 512, 2048),
            (GgmlDType::Q4K, 4096, 2048),
        ] {
            let (qt, xs) = qtensor_and_xs(n, k, dtype, 16);
            let res = try_fast_cpu_qmatmul(&qt, &xs);
            #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
            if dtype == GgmlDType::Q4K && n.is_multiple_of(8) {
                assert!(
                    res.is_none(),
                    "{dtype:?}: Q4K defers to candle's repacked path"
                );
                continue;
            }
            let out = res
                .unwrap_or_else(|| panic!("{dtype:?} must be covered"))
                .unwrap();
            assert_eq!(out.dims(), &[16, n]);
        }
    }

    /// Inputs without a fast path must return `None` (caller falls back to
    /// candle), and 3-D activations must flatten correctly.
    #[test]
    fn fast_cpu_qmatmul_fallbacks_and_flattening() {
        // F32 weights are never routed here (candle keeps them exact).
        let data = vec![0.5f32; 4 * 256];
        let bytes_f32: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let storage = candle_core::quantized::QStorage::from_data(
            std::borrow::Cow::Owned(bytes_f32),
            &Device::Cpu,
            GgmlDType::F32,
        )
        .unwrap();
        let qt_f32 = candle_core::quantized::QTensor::new(storage, 4 * 256).unwrap();
        let xs = Tensor::zeros((2, 1024), DType::F32, &Device::Cpu).unwrap();
        assert!(try_fast_cpu_qmatmul(&qt_f32, &xs).is_none());

        // Non-f32 activations fall back.
        let (qt, _) = qtensor_and_xs(4, 256, GgmlDType::Q4K, 2);
        let xs_h = Tensor::zeros((2, 256), DType::F16, &Device::Cpu).unwrap();
        assert!(try_fast_cpu_qmatmul(&qt, &xs_h).is_none());

        // Non-contiguous activations fall back.
        let wide = Tensor::from_vec(
            (0..2 * 512).map(|i| i as f32 * 0.01).collect::<Vec<_>>(),
            (2, 512),
            &Device::Cpu,
        )
        .unwrap();
        let xs_nc = wide.narrow(1, 128, 256).unwrap(); // strided view
        assert!(!xs_nc.is_contiguous());
        assert!(try_fast_cpu_qmatmul(&qt, &xs_nc).is_none());

        // Last-dim mismatch falls back.
        let xs_bad = Tensor::zeros((2, 128), DType::F32, &Device::Cpu).unwrap();
        assert!(try_fast_cpu_qmatmul(&qt, &xs_bad).is_none());

        // 3-D contiguous activations flatten to rows and reshape back
        // (m=12: above the parallel-amortization threshold; Q6_K because
        // Q4_K always defers to candle on dotprod builds).
        let (qt8, xs_flat) = qtensor_and_xs(8, 256, GgmlDType::Q6K, 12);
        let xs_3d = xs_flat.reshape((2, 6, 256)).unwrap();
        let out = try_fast_cpu_qmatmul(&qt8, &xs_3d)
            .expect("covered dtype")
            .unwrap();
        assert_eq!(out.dims(), &[2, 6, 8]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_vnni_model_shape_dispatch_parity() {
        let (m, k, n) = (16usize, 512usize, 512usize);
        let dev = Device::Cpu;
        for dtype in [
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q2K,
            GgmlDType::Q8_0,
        ] {
            let (qt, xs) = qtensor_and_xs(n, k, dtype, m);
            let xs1 = xs.narrow(0, 0, 1).unwrap().contiguous().unwrap();
            let out = try_fast_cpu_qmatmul(&qt, &xs)
                .unwrap_or_else(|| panic!("{dtype:?} must be covered"))
                .unwrap();
            let out1 = try_fast_cpu_qmatmul(&qt, &xs1)
                .unwrap_or_else(|| panic!("{dtype:?} must be covered at m=1"))
                .unwrap();
            assert_eq!(out.dims(), &[m, n]);
            assert_eq!(out1.dims(), &[1, n]);
            let w = qt.dequantize(&dev).unwrap();
            let lhs = xs.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let lhs1 = xs1.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let weights = w.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let fast = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let fast1 = out1.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            if crate::simd::simd_level() == crate::simd::SimdLevel::Avx512Vnni {
                assert_q8_and_f32_parity(
                    &format!("{dtype:?} vnni-m16"),
                    (m, k, n),
                    &lhs,
                    &weights,
                    &fast,
                );
                assert_q8_and_f32_parity(
                    &format!("{dtype:?} vnni-m1"),
                    (1, k, n),
                    &lhs1,
                    &weights,
                    &fast1,
                );
                // Decode (`m == 1`) and row 0 of batched (`m == 16`) must be bit-identical.
                for j in 0..n {
                    assert_eq!(
                        fast1[j].to_bits(),
                        fast[j].to_bits(),
                        "{dtype:?}: col {j} m=1 ({}) != m=16 row 0 ({})",
                        fast1[j],
                        fast[j]
                    );
                }
            } else {
                let reference = xs.matmul(&w.t().unwrap()).unwrap();
                let refr = reference.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                for (i, (a, b)) in fast.iter().zip(refr.iter()).enumerate() {
                    let tol = 2e-2 * b.abs().max(1.0);
                    assert!(
                        (a - b).abs() <= tol,
                        "{dtype:?} model shape: dst[{i}] fast={a} candle-gemm={b} (tol {tol})"
                    );
                }
            }
        }
    }
}
