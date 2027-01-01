//! On-device CUDA `argmax_f32` fast path for unconstrained greedy decode
//! (see `vendor/candle-kernels/src/argmax.cu`).
//!
//! Copies only a single 4-byte `u32` token index from device to host instead
//! of transferring the full `[1, vocab]` f32 logits tensor and scanning on CPU.
//! When `reject_non_finite` is enabled (the live decode path), any NaN or
//! ±inf sets the sentinel `u32::MAX`, causing the caller to fall back to the
//! CPU path so error reporting matches `check_finite_logits` verbatim.

use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::{kernels, CudaDevice, DeviceId, WrapErr};
use candle_core::{DType, Result, Storage, Tensor};

const ARGMAX_BLOCK_SIZE: u32 = 256;
const ARGMAX_ITEMS_PER_THREAD: u32 = 4;
const ARGMAX_MAX_BLOCKS: u32 = 256;
const ARGMAX_DEFAULT_BATCH_CAP: usize = 16;
pub(crate) const ARGMAX_INVALID_IDX: u32 = u32::MAX;

/// Reusable per-session device scratch buffers (~3 KiB total) for the
/// two-stage CUDA `argmax_f32` reduction across one or more rows.
pub(crate) struct ArgmaxScratch {
    device_id: DeviceId,
    partial_vals: CudaSlice<f32>,
    partial_idxs: CudaSlice<u32>,
    partial_flags: CudaSlice<u32>,
    out_idxs: CudaSlice<u32>,
    out_cap: usize,
}

impl ArgmaxScratch {
    pub(crate) fn new(dev: &CudaDevice) -> Result<Self> {
        let cap = ARGMAX_MAX_BLOCKS as usize;
        // SAFETY: all buffers are overwritten before being read by stage 2 / D2H.
        let partial_vals = unsafe { dev.alloc::<f32>(cap)? };
        let partial_idxs = unsafe { dev.alloc::<u32>(cap)? };
        let partial_flags = unsafe { dev.alloc::<u32>(cap)? };
        let out_idxs = unsafe { dev.alloc::<u32>(ARGMAX_DEFAULT_BATCH_CAP)? };
        Ok(Self {
            device_id: dev.id(),
            partial_vals,
            partial_idxs,
            partial_flags,
            out_idxs,
            out_cap: ARGMAX_DEFAULT_BATCH_CAP,
        })
    }

    fn ensure_out_cap(&mut self, dev: &CudaDevice, rows: usize) -> Result<()> {
        if self.out_cap >= rows {
            return Ok(());
        }
        let next = rows.max(self.out_cap * 2);
        // SAFETY: all slots written before D2H copy.
        self.out_idxs = unsafe { dev.alloc::<u32>(next)? };
        self.out_cap = next;
        Ok(())
    }

    /// View of the 1-element `u32` result slot after [`launch_argmax_f32_into_scratch`].
    pub(crate) fn result_slice(&self, single_block: bool) -> CudaView<'_, u32> {
        if single_block {
            self.partial_idxs.slice(0..1)
        } else {
            self.out_idxs.slice(0..1)
        }
    }
}

/// Launch stage 1 (and stage 2 when `num_blocks > 1`) for one contiguous
/// row view `src` of length `vocab`, writing the result to `dst_idx` (must
/// have length >= 1).
#[allow(clippy::too_many_arguments)]
fn launch_row_argmax(
    dev: &CudaDevice,
    src: &CudaView<'_, f32>,
    vocab: u32,
    partial_vals: &mut CudaSlice<f32>,
    partial_idxs: &mut CudaSlice<u32>,
    partial_flags: &mut CudaSlice<u32>,
    dst_idx: &mut candle_core::cuda_backend::cudarc::driver::CudaViewMut<'_, u32>,
    reject_non_finite: bool,
    single_block_direct_dst: bool,
) -> Result<bool> {
    let elems_per_block = ARGMAX_BLOCK_SIZE * ARGMAX_ITEMS_PER_THREAD;
    let num_blocks = vocab.div_ceil(elems_per_block).clamp(1, ARGMAX_MAX_BLOCKS);
    let reject_u: u32 = reject_non_finite.into();

    let stage1 = dev.get_or_load_func("argmax_f32_stage1", &kernels::ARGMAX)?;
    let cfg1 = LaunchConfig {
        grid_dim: (num_blocks, 1, 1),
        block_dim: (ARGMAX_BLOCK_SIZE, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args1 = stage1.builder();
    args1.arg(src).arg(&mut *partial_vals);
    if num_blocks == 1 && single_block_direct_dst {
        args1.arg(&mut *dst_idx);
    } else {
        args1.arg(&mut *partial_idxs);
    }
    args1.arg(&mut *partial_flags).arg(&vocab).arg(&reject_u);
    // SAFETY: shapes, dtypes, and buffer capacities checked by caller.
    unsafe { args1.launch(cfg1) }.w()?;

    if num_blocks > 1 {
        let stage2 = dev.get_or_load_func("argmax_f32_stage2", &kernels::ARGMAX)?;
        let cfg2 = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (ARGMAX_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args2 = stage2.builder();
        args2
            .arg(src)
            .arg(&*partial_vals)
            .arg(&*partial_idxs)
            .arg(&*partial_flags)
            .arg(&vocab)
            .arg(&num_blocks)
            .arg(&reject_u)
            .arg(&mut *dst_idx);
        // SAFETY: `num_blocks <= ARGMAX_MAX_BLOCKS` and scratch buffers hold `ARGMAX_MAX_BLOCKS`.
        unsafe { args2.launch(cfg2) }.w()?;
    }
    Ok(num_blocks == 1)
}

/// Whether `vocab` completes in a single stage-1 kernel launch.
pub(crate) fn argmax_is_single_block(vocab: usize) -> bool {
    let elems_per_block = ARGMAX_BLOCK_SIZE * ARGMAX_ITEMS_PER_THREAD;
    (vocab as u32).div_ceil(elems_per_block).clamp(1, ARGMAX_MAX_BLOCKS) == 1
}

/// Launch the CUDA `argmax_f32` reduction for a contiguous CUDA F32 `[1, vocab]`
/// tensor into `scratch` on `dev`'s active stream (graph-capture safe when
/// `argmax_f32_stage1`/`stage2` are pre-loaded).
///
/// Returns `Ok(Some(single_block))` on launch, or `Ok(None)` when ineligible.
pub(crate) fn launch_argmax_f32_into_scratch(
    dev: &CudaDevice,
    logits: &Tensor,
    scratch: &mut ArgmaxScratch,
    reject_non_finite: bool,
) -> Result<Option<bool>> {
    if !logits.device().is_cuda() || logits.dtype() != DType::F32 || !logits.is_contiguous() {
        return Ok(None);
    }
    let dims = logits.dims();
    if dims.len() != 2 || dims[0] != 1 {
        return Ok(None);
    }
    let vocab = dims[1];
    if vocab == 0 || vocab >= ARGMAX_INVALID_IDX as usize {
        return Ok(None);
    }

    let (storage, layout) = logits.storage_and_layout();
    let Storage::Cuda(cuda_storage) = &*storage else {
        unreachable!("checked logits.device().is_cuda()");
    };
    let src = cuda_storage
        .as_cuda_slice::<f32>()?
        .slice(layout.start_offset()..);

    let mut dst = scratch.out_idxs.slice_mut(0..1);
    let single_block = launch_row_argmax(
        dev,
        &src,
        vocab as u32,
        &mut scratch.partial_vals,
        &mut scratch.partial_idxs,
        &mut scratch.partial_flags,
        &mut dst,
        reject_non_finite,
        false,
    )?;
    Ok(Some(single_block))
}

/// Compute per-row `argmax` of a contiguous CUDA F32 `[n_rows, vocab]` tensor
/// with a SINGLE `4 * n_rows`-byte D2H copy.
///
/// Returns `Ok(None)` when ineligible (non-CUDA, non-F32, non-contiguous,
/// rank != 2, `vocab >= u32::MAX`). Rows containing non-finite logits (NaN /
/// ±inf) hold [`ARGMAX_INVALID_IDX`] in the returned vector so callers can
/// fall back to CPU `check_finite_logits` verbatim.
pub(crate) fn cuda_argmax_rows_with_scratch(
    logits: &Tensor,
    scratch: &mut Option<ArgmaxScratch>,
) -> Result<Option<Vec<u32>>> {
    if !logits.device().is_cuda() || logits.dtype() != DType::F32 || !logits.is_contiguous() {
        return Ok(None);
    }
    let dims = logits.dims();
    if dims.len() != 2 {
        return Ok(None);
    }
    let (n_rows, vocab) = (dims[0], dims[1]);
    if n_rows == 0 {
        return Ok(Some(Vec::new()));
    }
    if vocab == 0 {
        return Ok(Some(vec![0u32; n_rows]));
    }
    if vocab >= ARGMAX_INVALID_IDX as usize {
        return Ok(None);
    }

    let dev = logits.device().as_cuda_device()?;
    let needs_alloc = match scratch.as_ref() {
        Some(s) => s.device_id != dev.id(),
        None => true,
    };
    if needs_alloc {
        *scratch = Some(ArgmaxScratch::new(dev)?);
    }
    let scratch = scratch.as_mut().expect("scratch initialized");
    scratch.ensure_out_cap(dev, n_rows)?;

    let (storage, layout) = logits.storage_and_layout();
    let Storage::Cuda(cuda_storage) = &*storage else {
        unreachable!("checked logits.device().is_cuda()");
    };
    let base = cuda_storage.as_cuda_slice::<f32>()?;
    let start = layout.start_offset();
    for r in 0..n_rows {
        let row_src = base.slice(start + r * vocab..start + (r + 1) * vocab);
        let mut dst = scratch.out_idxs.slice_mut(r..r + 1);
        launch_row_argmax(
            dev,
            &row_src,
            vocab as u32,
            &mut scratch.partial_vals,
            &mut scratch.partial_idxs,
            &mut scratch.partial_flags,
            &mut dst,
            true,
            true,
        )?;
    }
    let mut out = vec![0u32; n_rows];
    dev.memcpy_dtoh(&scratch.out_idxs.slice(0..n_rows), &mut out)?;
    Ok(Some(out))
}

/// Compute `argmax` of a contiguous CUDA F32 `[1, vocab]` logits tensor,
/// copying only 4 bytes D2H.
///
/// Returns `Ok(None)` when the tensor is not eligible (non-CUDA, non-F32,
/// non-contiguous, shape != `[1, vocab]`, `vocab >= u32::MAX`) or when any
/// logit is non-finite (NaN / ±inf) so the caller falls back to CPU error
/// reporting.
#[allow(dead_code)]
pub(crate) fn cuda_argmax_last_row(logits: &Tensor) -> Result<Option<u32>> {
    let mut scratch = None;
    cuda_argmax_last_row_with_scratch(logits, &mut scratch)
}

/// Same as [`cuda_argmax_last_row`], reusing `scratch` across decode steps to
/// avoid per-token device allocations.
pub(crate) fn cuda_argmax_last_row_with_scratch(
    logits: &Tensor,
    scratch: &mut Option<ArgmaxScratch>,
) -> Result<Option<u32>> {
    cuda_argmax_run(logits, scratch, true)
}

/// Exact GPU `argmax` matching CPU [`crate::engine::argmax`] bit-for-bit on
/// ties, signed zeros, infinities, and arbitrary NaN patterns.
#[cfg(test)]
pub(crate) fn cuda_argmax_exact(
    logits: &Tensor,
    scratch: &mut Option<ArgmaxScratch>,
) -> Result<Option<u32>> {
    cuda_argmax_run(logits, scratch, false)
}

fn cuda_argmax_run(
    logits: &Tensor,
    scratch: &mut Option<ArgmaxScratch>,
    reject_non_finite: bool,
) -> Result<Option<u32>> {
    if !logits.device().is_cuda() || logits.dtype() != DType::F32 || !logits.is_contiguous() {
        return Ok(None);
    }
    let dims = logits.dims();
    if dims.len() != 2 || dims[0] != 1 {
        return Ok(None);
    }
    let vocab = dims[1];
    if vocab == 0 {
        return Ok(Some(0));
    }
    if vocab >= ARGMAX_INVALID_IDX as usize {
        return Ok(None);
    }

    let dev = logits.device().as_cuda_device()?;
    let needs_alloc = match scratch.as_ref() {
        Some(s) => s.device_id != dev.id(),
        None => true,
    };
    if needs_alloc {
        *scratch = Some(ArgmaxScratch::new(dev)?);
    }
    let scratch = scratch.as_mut().expect("scratch initialized");

    let Some(single_block) =
        launch_argmax_f32_into_scratch(dev, logits, scratch, reject_non_finite)?
    else {
        return Ok(None);
    };

    let mut out = [0u32; 1];
    dev.memcpy_dtoh(&scratch.result_slice(single_block), &mut out)?;

    if reject_non_finite && out[0] == ARGMAX_INVALID_IDX {
        return Ok(None);
    }
    Ok(Some(out[0]))
}

// ── Two-stage CUDA radix Top-K candidate extraction ─────────────────────────

const TOPK_BLOCK_SIZE: u32 = 256;
const TOPK_ITEMS_PER_BLOCK: u32 = 2048;
const TOPK_MAX_BLOCKS: u32 = 64;
const TOPK_DEFAULT_BATCH_CAP: usize = 16;
/// Maximum candidate count `m` supported by `topk_f32_stage1`/`stage2`
/// (`top_k <= 128` + 1 tie sentinel + up to 64 distinct recent penalty tokens).
pub(crate) const CUDA_TOPK_MAX_M: usize = 193;

/// Reusable per-session device scratch buffers (~120 KiB) for the two-stage
/// CUDA radix `topk_f32` kernels. Allocated lazily only on non-greedy requests.
pub(crate) struct TopKScratch {
    device_id: DeviceId,
    partial_vals: CudaSlice<f32>,
    partial_idxs: CudaSlice<u32>,
    partial_flags: CudaSlice<u32>,
    out_packed: CudaSlice<u32>,
    out_packed_cap: usize,
    host_buf: Vec<u32>,
}

impl TopKScratch {
    fn new(dev: &CudaDevice) -> Result<Self> {
        let partial_cap = (TOPK_MAX_BLOCKS as usize) * CUDA_TOPK_MAX_M;
        let out_packed_cap = TOPK_DEFAULT_BATCH_CAP * (1 + 2 * CUDA_TOPK_MAX_M);
        // SAFETY: all slots written by kernels before stage 2 / D2H read.
        let partial_vals = unsafe { dev.alloc::<f32>(partial_cap)? };
        let partial_idxs = unsafe { dev.alloc::<u32>(partial_cap)? };
        let partial_flags = unsafe { dev.alloc::<u32>(TOPK_MAX_BLOCKS as usize)? };
        let out_packed = unsafe { dev.alloc::<u32>(out_packed_cap)? };
        Ok(Self {
            device_id: dev.id(),
            partial_vals,
            partial_idxs,
            partial_flags,
            out_packed,
            out_packed_cap,
            host_buf: Vec::with_capacity(1 + 2 * CUDA_TOPK_MAX_M),
        })
    }

    fn ensure_out_cap(&mut self, dev: &CudaDevice, len: usize) -> Result<()> {
        if self.out_packed_cap >= len {
            return Ok(());
        }
        let next = len.max(self.out_packed_cap * 2);
        // SAFETY: all slots written before D2H copy.
        self.out_packed = unsafe { dev.alloc::<u32>(next)? };
        self.out_packed_cap = next;
        Ok(())
    }
}

fn ensure_topk_scratch<'a>(
    dev: &CudaDevice,
    scratch: &'a mut Option<TopKScratch>,
) -> Result<&'a mut TopKScratch> {
    let needs_alloc = match scratch.as_ref() {
        Some(s) => s.device_id != dev.id(),
        None => true,
    };
    if needs_alloc {
        *scratch = Some(TopKScratch::new(dev)?);
    }
    Ok(scratch.as_mut().expect("topk scratch initialized"))
}

fn launch_row_topk(
    dev: &CudaDevice,
    src: &CudaView<'_, f32>,
    vocab: u32,
    m: u32,
    partial_vals: &mut CudaSlice<f32>,
    partial_idxs: &mut CudaSlice<u32>,
    partial_flags: &mut CudaSlice<u32>,
    out_packed: &mut candle_core::cuda_backend::cudarc::driver::CudaViewMut<'_, u32>,
) -> Result<()> {
    // Ensure single block when `vocab <= m` so stage 1 writes directly to `out_packed`.
    let num_blocks = if vocab <= m {
        1
    } else {
        vocab.div_ceil(TOPK_ITEMS_PER_BLOCK).clamp(1, TOPK_MAX_BLOCKS)
    };
    let stage1 = dev.get_or_load_func("topk_f32_stage1", &kernels::ARGMAX)?;
    let cfg1 = LaunchConfig {
        grid_dim: (num_blocks, 1, 1),
        block_dim: (TOPK_BLOCK_SIZE, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args1 = stage1.builder();
    args1
        .arg(src)
        .arg(&mut *partial_vals)
        .arg(&mut *partial_idxs)
        .arg(&mut *partial_flags)
        .arg(&mut *out_packed)
        .arg(&vocab)
        .arg(&m);
    // SAFETY: shapes, dtypes, `m <= CUDA_TOPK_MAX_M`, and scratch capacities checked by caller.
    unsafe { args1.launch(cfg1) }.w()?;

    if num_blocks > 1 {
        let stage2 = dev.get_or_load_func("topk_f32_stage2", &kernels::ARGMAX)?;
        let cfg2 = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (TOPK_BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args2 = stage2.builder();
        args2
            .arg(&*partial_vals)
            .arg(&*partial_idxs)
            .arg(&*partial_flags)
            .arg(&mut *out_packed)
            .arg(&num_blocks)
            .arg(&m);
        // SAFETY: `num_blocks <= TOPK_MAX_BLOCKS` and scratch buffers hold `TOPK_MAX_BLOCKS * CUDA_TOPK_MAX_M`.
        unsafe { args2.launch(cfg2) }.w()?;
    }
    Ok(())
}

/// Extract the `m` largest `(logit, token_id)` pairs from a contiguous CUDA
/// F32 `[1, vocab]` tensor with a single `4 * (1 + 2 * m)`-byte D2H copy.
///
/// Returns `Ok(None)` when ineligible (non-CUDA, non-F32, non-contiguous,
/// `dims != [1, vocab]`, `m == 0`, `m > CUDA_TOPK_MAX_M`, `vocab < m`, or
/// `vocab >= u32::MAX`) or when any logit in the row is non-finite (NaN / ±inf).
pub(crate) fn cuda_topk_last_row_with_scratch(
    logits: &Tensor,
    m: usize,
    scratch: &mut Option<TopKScratch>,
) -> Result<Option<Vec<(f32, u32)>>> {
    if !logits.device().is_cuda()
        || logits.dtype() != DType::F32
        || !logits.is_contiguous()
        || m == 0
        || m > CUDA_TOPK_MAX_M
    {
        return Ok(None);
    }
    let dims = logits.dims();
    if dims.len() != 2 || dims[0] != 1 {
        return Ok(None);
    }
    let vocab = dims[1];
    if vocab < m || vocab >= ARGMAX_INVALID_IDX as usize {
        return Ok(None);
    }

    let dev = logits.device().as_cuda_device()?;
    let scratch = ensure_topk_scratch(dev, scratch)?;
    let packed_len = 1 + 2 * m;
    scratch.ensure_out_cap(dev, packed_len)?;

    let (storage, layout) = logits.storage_and_layout();
    let Storage::Cuda(cuda_storage) = &*storage else {
        unreachable!("checked logits.device().is_cuda()");
    };
    let src = cuda_storage
        .as_cuda_slice::<f32>()?
        .slice(layout.start_offset()..layout.start_offset() + vocab);
    let mut dst = scratch.out_packed.slice_mut(0..packed_len);
    launch_row_topk(
        dev,
        &src,
        vocab as u32,
        m as u32,
        &mut scratch.partial_vals,
        &mut scratch.partial_idxs,
        &mut scratch.partial_flags,
        &mut dst,
    )?;

    scratch.host_buf.resize(packed_len, 0);
    dev.memcpy_dtoh(&scratch.out_packed.slice(0..packed_len), &mut scratch.host_buf)?;
    let host = &scratch.host_buf;
    if host[0] != 0 {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(m);
    for j in 0..m {
        out.push((f32::from_bits(host[1 + 2 * j]), host[2 + 2 * j]));
    }
    Ok(Some(out))
}

/// Extract per-row top-`row_ms[r]` `(logit, token_id)` pairs from a contiguous
/// CUDA F32 `[n_rows, vocab]` tensor in a SINGLE D2H copy.
///
/// Rows with `row_ms[r] == 0` are skipped and return `None`. Rows with any
/// non-finite logit also return `None`.
pub(crate) fn cuda_topk_rows_with_scratch(
    logits: &Tensor,
    row_ms: &[usize],
    scratch: &mut Option<TopKScratch>,
) -> Result<Option<crate::gpu_argmax::TopKRows>> {
    if !logits.device().is_cuda() || logits.dtype() != DType::F32 || !logits.is_contiguous() {
        return Ok(None);
    }
    let dims = logits.dims();
    if dims.len() != 2 || dims[0] != row_ms.len() {
        return Ok(None);
    }
    let (n_rows, vocab) = (dims[0], dims[1]);
    if n_rows == 0 {
        return Ok(Some(Vec::new()));
    }
    let max_m = row_ms.iter().copied().max().unwrap_or(0);
    if max_m == 0 || max_m > CUDA_TOPK_MAX_M || vocab < max_m || vocab >= ARGMAX_INVALID_IDX as usize
    {
        return Ok(None);
    }

    let dev = logits.device().as_cuda_device()?;
    let scratch = ensure_topk_scratch(dev, scratch)?;
    let stride = 1 + 2 * max_m;
    let total_u32 = n_rows * stride;
    scratch.ensure_out_cap(dev, total_u32)?;

    let (storage, layout) = logits.storage_and_layout();
    let Storage::Cuda(cuda_storage) = &*storage else {
        unreachable!("checked logits.device().is_cuda()");
    };
    let base = cuda_storage.as_cuda_slice::<f32>()?;
    let start = layout.start_offset();
    for (r, &m) in row_ms.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let row_src = base.slice(start + r * vocab..start + (r + 1) * vocab);
        let mut dst = scratch.out_packed.slice_mut(r * stride..r * stride + 1 + 2 * m);
        launch_row_topk(
            dev,
            &row_src,
            vocab as u32,
            m as u32,
            &mut scratch.partial_vals,
            &mut scratch.partial_idxs,
            &mut scratch.partial_flags,
            &mut dst,
        )?;
    }

    let mut host = vec![0u32; total_u32];
    dev.memcpy_dtoh(&scratch.out_packed.slice(0..total_u32), &mut host)?;

    let mut outs = Vec::with_capacity(n_rows);
    for (r, &m) in row_ms.iter().enumerate() {
        if m == 0 {
            outs.push(None);
            continue;
        }
        let row = &host[r * stride..r * stride + 1 + 2 * m];
        if row[0] != 0 {
            outs.push(None);
            continue;
        }
        let mut pairs = Vec::with_capacity(m);
        for j in 0..m {
            pairs.push((f32::from_bits(row[1 + 2 * j]), row[2 + 2 * j]));
        }
        outs.push(Some(pairs));
    }
    Ok(Some(outs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::argmax as cpu_argmax;
    use candle_core::backend::BackendDevice;
    use candle_core::Device;
    use std::time::Instant;

    fn cuda_dev() -> Device {
        Device::new_cuda(0).expect("CUDA device 0 required for argmax tests")
    }

    fn tensor_from_slice(dev: &Device, data: &[f32]) -> Tensor {
        Tensor::from_slice(data, (1, data.len()), dev).expect("upload logits")
    }

    fn assert_parity(dev: &Device, scratch: &mut Option<ArgmaxScratch>, data: &[f32], label: &str) {
        let expected = cpu_argmax(data);
        let t = tensor_from_slice(dev, data);

        let exact = cuda_argmax_exact(&t, scratch)
            .expect("cuda_argmax_exact failed")
            .expect("expected Some(idx)");
        assert_eq!(exact, expected, "exact mismatch for {label} (len={})", data.len());

        let has_non_finite = data.iter().any(|v| !v.is_finite());
        let fast = cuda_argmax_last_row_with_scratch(&t, scratch)
            .expect("cuda_argmax_last_row_with_scratch failed");
        if has_non_finite {
            assert_eq!(
                fast, None,
                "expected None (non-finite fallback) for {label} (len={})",
                data.len()
            );
        } else {
            assert_eq!(
                fast,
                Some(expected),
                "fast mismatch for {label} (len={})",
                data.len()
            );
        }
    }

    #[test]
    fn cuda_argmax_vocab_sizes_and_ties() {
        let dev = cuda_dev();
        let mut scratch = None;
        let sizes = [1usize, 2, 33, 255, 256, 1024, 32000, 151936];

        for &n in &sizes {
            // All equal -> highest index wins.
            let all_eq = vec![1.5f32; n];
            assert_parity(&dev, &mut scratch, &all_eq, "all_equal");

            // All negative -> highest index wins.
            let all_neg = vec![-42.0f32; n];
            assert_parity(&dev, &mut scratch, &all_neg, "all_negative");

            // Strictly descending negatives -> index 0 wins.
            let desc_neg: Vec<f32> = (0..n).map(|i| -1.0 - (i as f32) * 1e-4).collect();
            assert_parity(&dev, &mut scratch, &desc_neg, "desc_neg");

            // Tie at start/middle/end.
            let mut ties = vec![-5.0f32; n];
            ties[0] = 7.25;
            ties[n / 2] = 7.25;
            ties[n - 1] = 7.25;
            assert_parity(&dev, &mut scratch, &ties, "ties_start_mid_end");

            // Tie at start/middle only.
            if n >= 3 {
                let mut ties_sm = vec![-5.0f32; n];
                ties_sm[0] = 7.25;
                ties_sm[n / 2] = 7.25;
                assert_parity(&dev, &mut scratch, &ties_sm, "ties_start_mid");
            }

            // Ties across CUDA block boundaries (block = 256, elems_per_block = 1024).
            if n >= 1024 {
                let mut blk_ties = vec![-100.0f32; n];
                for pos in [0, 255, 256, 511, 512, 1023, 1024, 2047, 2048, n - 1] {
                    if pos < n {
                        blk_ties[pos] = 3.5;
                    }
                }
                assert_parity(&dev, &mut scratch, &blk_ties, "block_boundary_ties");

                // Max strictly at boundary - 1 and boundary.
                for b in [255usize, 256, 1023, 1024] {
                    if b < n {
                        let mut one_max = vec![-10.0f32; n];
                        one_max[b] = 99.0;
                        assert_parity(&dev, &mut scratch, &one_max, "single_max_boundary");
                    }
                }
            }

            // Signed zeros: -0.0 == +0.0, highest index wins regardless of order.
            let mut z1 = vec![-1.0f32; n];
            z1[0] = -0.0;
            z1[n - 1] = 0.0;
            assert_parity(&dev, &mut scratch, &z1, "neg0_then_pos0");

            let mut z2 = vec![-1.0f32; n];
            z2[0] = 0.0;
            z2[n - 1] = -0.0;
            assert_parity(&dev, &mut scratch, &z2, "pos0_then_neg0");
        }
    }

    #[test]
    fn cuda_argmax_special_floats_and_nans() {
        let dev = cuda_dev();
        let mut scratch = None;

        for n in [1usize, 2, 3, 33, 255, 256, 1024, 4096, 32000] {
            // All -inf.
            assert_parity(&dev, &mut scratch, &vec![f32::NEG_INFINITY; n], "all_neg_inf");

            // All +inf.
            assert_parity(&dev, &mut scratch, &vec![f32::INFINITY; n], "all_pos_inf");

            // -inf with one finite value at 0.
            let mut neg_inf_one = vec![f32::NEG_INFINITY; n];
            neg_inf_one[0] = -1e30;
            assert_parity(&dev, &mut scratch, &neg_inf_one, "neg_inf_one_finite");

            // +inf ties.
            if n >= 2 {
                let mut pos_inf_tie = vec![0.0f32; n];
                pos_inf_tie[0] = f32::INFINITY;
                pos_inf_tie[n / 2] = f32::INFINITY;
                assert_parity(&dev, &mut scratch, &pos_inf_tie, "pos_inf_tie");
            }

            // All NaN.
            assert_parity(&dev, &mut scratch, &vec![f32::NAN; n], "all_nan");

            // NaN at first.
            let mut nan_first = vec![1.0f32; n];
            nan_first[0] = f32::NAN;
            assert_parity(&dev, &mut scratch, &nan_first, "nan_first");

            // NaN at middle (preceded by larger max to catch non-associativity!).
            if n >= 3 {
                let mut nan_mid = vec![1.0f32; n];
                nan_mid[0] = 100.0;
                nan_mid[n / 2] = f32::NAN;
                nan_mid[n - 1] = 5.0;
                assert_parity(&dev, &mut scratch, &nan_mid, "nan_mid_resets_max");
            }

            // NaN at last.
            let mut nan_last = vec![1.0f32; n];
            nan_last[0] = 100.0;
            nan_last[n - 1] = f32::NAN;
            assert_parity(&dev, &mut scratch, &nan_last, "nan_last");

            // Multiple NaNs across blocks.
            if n > 1024 {
                let mut multi_nan = vec![0.0f32; n];
                multi_nan[10] = 500.0;
                multi_nan[500] = f32::NAN;
                multi_nan[900] = 200.0;
                multi_nan[1023] = f32::NAN;
                multi_nan[1024] = 3.0;
                multi_nan[n - 1] = 2.0;
                assert_parity(&dev, &mut scratch, &multi_nan, "multi_nan_cross_block");
            }
        }
    }

    #[test]
    fn cuda_argmax_unaligned_slice_and_ineligible_guards() {
        let dev = cuda_dev();
        let mut scratch = None;

        // 4-byte aligned but NOT 16-byte aligned tensor view (start_offset = 1).
        let raw: Vec<f32> = (0..2050).map(|i| if i == 1500 { 99.0 } else { (i % 17) as f32 }).collect();
        let full = Tensor::from_slice(&raw, (1, raw.len()), &dev).unwrap();
        let unaligned = full.narrow(1, 1, 2049).unwrap();
        // Narrowing along dim 1 of [1, N] keeps it contiguous with start_offset = 1.
        assert!(unaligned.is_contiguous());
        let expected = cpu_argmax(&raw[1..]);
        let got = cuda_argmax_last_row_with_scratch(&unaligned, &mut scratch)
            .unwrap()
            .expect("unaligned contiguous CUDA F32 should succeed");
        assert_eq!(got, expected);

        // Non-CUDA tensor -> None.
        let cpu_t = Tensor::from_slice(&[1.0f32, 3.0, 2.0], (1, 3), &Device::Cpu).unwrap();
        assert_eq!(cuda_argmax_last_row_with_scratch(&cpu_t, &mut scratch).unwrap(), None);

        // Wrong dtype -> None.
        let f16_t = Tensor::from_slice(&[1.0f32, 3.0, 2.0], (1, 3), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        assert_eq!(cuda_argmax_last_row_with_scratch(&f16_t, &mut scratch).unwrap(), None);

        // Wrong shape (batch > 1 and rank != 2) -> None.
        let b2 = Tensor::from_slice(&[1.0f32, 3.0, 2.0, 4.0], (2, 2), &dev).unwrap();
        assert_eq!(cuda_argmax_last_row_with_scratch(&b2, &mut scratch).unwrap(), None);
        let r1 = Tensor::from_slice(&[1.0f32, 3.0, 2.0], 3, &dev).unwrap();
        assert_eq!(cuda_argmax_last_row_with_scratch(&r1, &mut scratch).unwrap(), None);

        // Empty vocab -> Some(0).
        let empty = Tensor::zeros((1, 0), DType::F32, &dev).unwrap();
        assert_eq!(cuda_argmax_last_row_with_scratch(&empty, &mut scratch).unwrap(), Some(0));
    }

    #[test]
    fn cuda_argmax_microbenchmark_151936() {
        let dev = cuda_dev();
        let cuda = dev.as_cuda_device().unwrap();
        let n = 151_936usize;
        let data: Vec<f32> = (0..n).map(|i| ((i * 2654435761usize) % 10000) as f32 * 0.001).collect();
        let expected = cpu_argmax(&data);
        let logits = tensor_from_slice(&dev, &data);
        let mut scratch = None;

        // Warmup.
        for _ in 0..20 {
            assert_eq!(
                cuda_argmax_last_row_with_scratch(&logits, &mut scratch).unwrap(),
                Some(expected)
            );
            let cpu_vec = logits.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(cpu_argmax(&cpu_vec), expected);
        }
        cuda.synchronize().unwrap();

        let iters = 200usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let tok = cuda_argmax_last_row_with_scratch(&logits, &mut scratch)
                .unwrap()
                .unwrap();
            std::hint::black_box(tok);
        }
        cuda.synchronize().unwrap();
        let gpu_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            let v = logits.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
            let tok = cpu_argmax(&v);
            std::hint::black_box(tok);
        }
        cuda.synchronize().unwrap();
        let cpu_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        eprintln!(
            "[bench] vocab={n} iters={iters}: gpu_argmax_4B_d2h={gpu_us:.2} us, \
             d2h_608KiB+cpu_argmax={cpu_us:.2} us, speedup={:.2}x",
            cpu_us / gpu_us
        );
        assert!(gpu_us > 0.0 && cpu_us > 0.0);
    }

    #[test]
    fn cuda_argmax_rows_batched_parity_ties_and_non_finite() {
        let dev = cuda_dev();
        let mut scratch = None;
        for &n_rows in &[1usize, 4, 8, 9, 20] {
            for &vocab in &[128usize, 4096] {
                let mut data = Vec::with_capacity(n_rows * vocab);
                let mut expected = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let mut row: Vec<f32> = (0..vocab)
                        .map(|i| -5.0 + (((r * 131 + i * 17) % 97) as f32) * 0.05)
                        .collect();
                    if r % 3 == 0 {
                        // Tie: highest index must win.
                        row[0] = 9.0;
                        row[vocab - 1] = 9.0;
                    } else if r % 3 == 1 && vocab >= 4 {
                        // Signed zeros: -0.0 == +0.0, highest index wins.
                        row.fill(-1.0);
                        row[1] = 0.0;
                        row[vocab - 2] = -0.0;
                    }
                    expected.push(cpu_argmax(&row));
                    data.extend_from_slice(&row);
                }
                let t = Tensor::from_slice(&data, (n_rows, vocab), &dev).unwrap();
                let got = cuda_argmax_rows_with_scratch(&t, &mut scratch)
                    .unwrap()
                    .expect("batched argmax should run");
                assert_eq!(got, expected, "n_rows={n_rows} vocab={vocab}");
            }
        }

        // Only the row containing a non-finite value reports ARGMAX_INVALID_IDX.
        let vocab = 2048usize;
        let mut data = vec![-1.0f32; 4 * vocab];
        data[10] = 5.0;
        data[1 * vocab + 777] = f32::NAN;
        data[2 * vocab + 1900] = 8.0;
        data[3 * vocab + 5] = f32::INFINITY;
        let t = Tensor::from_slice(&data, (4, vocab), &dev).unwrap();
        let got = cuda_argmax_rows_with_scratch(&t, &mut scratch)
            .unwrap()
            .expect("batched argmax should run");
        assert_eq!(
            got,
            vec![10, ARGMAX_INVALID_IDX, 1900, ARGMAX_INVALID_IDX]
        );
    }

    fn assert_topk_matches_cpu(data: &[f32], m: usize, got: &[(f32, u32)], label: &str) {
        assert_eq!(got.len(), m, "{label}: len mismatch");
        let mut seen = std::collections::HashSet::with_capacity(m);
        for &(v, idx) in got {
            let idx = idx as usize;
            assert!(idx < data.len(), "{label}: idx {idx} out of bounds");
            assert!(seen.insert(idx), "{label}: duplicate idx {idx}");
            assert_eq!(
                v.to_bits(),
                data[idx].to_bits(),
                "{label}: value mismatch at idx {idx}"
            );
        }
        let mut cpu_vals = data.to_vec();
        cpu_vals.sort_by(|a, b| b.total_cmp(a));
        let mut got_vals: Vec<f32> = got.iter().map(|&(v, _)| v).collect();
        got_vals.sort_by(|a, b| b.total_cmp(a));
        for i in 0..m {
            // Canonicalize -0.0 == +0.0 for order check.
            let a = if got_vals[i] == 0.0 { 0.0 } else { got_vals[i] };
            let b = if cpu_vals[i] == 0.0 { 0.0 } else { cpu_vals[i] };
            assert_eq!(
                a, b,
                "{label}: rank {i} value mismatch (got={got_vals:?}, want={:?})",
                &cpu_vals[..m]
            );
        }
    }

    #[test]
    fn cuda_topk_parity_sizes_edge_cases_and_non_finite() {
        let dev = cuda_dev();
        let mut scratch = None;
        let sizes = [21usize, 100, 2048, 2049, 4096, 151936, 256000];
        let ms = [2usize, 21, 41, 105, 129, 193];
        for &n in &sizes {
            let mut data = Vec::with_capacity(n);
            let mut s: u64 = 0x9E37_79B9_7F4A_7C15 ^ (n as u64);
            for _ in 0..n {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
                data.push((u - 0.5) * 30.0);
            }
            let t = tensor_from_slice(&dev, &data);
            for &m in &ms {
                if m > n {
                    continue;
                }
                let got = cuda_topk_last_row_with_scratch(&t, m, &mut scratch)
                    .expect("cuda_topk failed")
                    .expect("expected Some");
                assert_topk_matches_cpu(&data, m, &got, &format!("n={n} m={m}"));
            }
        }

        // Edge cases: all-equal, ties inside top-k and at k/k+1 boundary, signed zeros,
        // subnormals, ±FLT_MAX, negative-only.
        let n = 4099usize;
        let all_eq = vec![1.25f32; n];
        let t = tensor_from_slice(&dev, &all_eq);
        let got = cuda_topk_last_row_with_scratch(&t, 41, &mut scratch).unwrap().unwrap();
        assert_topk_matches_cpu(&all_eq, 41, &got, "all_eq");

        let mut tied = vec![-10.0f32; n];
        for i in 0..30 {
            tied[i * 100] = 5.0;
        }
        for i in 0..5 {
            tied[50 + i * 200] = 12.0;
        }
        let t = tensor_from_slice(&dev, &tied);
        let got = cuda_topk_last_row_with_scratch(&t, 21, &mut scratch).unwrap().unwrap();
        assert_topk_matches_cpu(&tied, 21, &got, "boundary_tie");

        let mut signed_zero = vec![-1.0f32; n];
        for i in 0..50 {
            signed_zero[i * 70] = if i % 2 == 0 { 0.0 } else { -0.0 };
        }
        let t = tensor_from_slice(&dev, &signed_zero);
        let got = cuda_topk_last_row_with_scratch(&t, 41, &mut scratch).unwrap().unwrap();
        assert_topk_matches_cpu(&signed_zero, 41, &got, "signed_zero");

        let mut extremes = vec![-f32::MAX; n];
        extremes[0] = f32::MAX;
        extremes[1] = -f32::from_bits(1);
        extremes[2] = f32::from_bits(1);
        extremes[3] = 0.0;
        extremes[4] = -0.0;
        extremes[5] = -1e-30;
        extremes[6] = 1e-30;
        extremes[7] = -f32::MAX * 0.5;
        let t = tensor_from_slice(&dev, &extremes);
        let got = cuda_topk_last_row_with_scratch(&t, 21, &mut scratch).unwrap().unwrap();
        assert_topk_matches_cpu(&extremes, 21, &got, "extremes");

        // Non-finite values at start, middle, end must return Ok(None).
        for &(pos, bad) in &[
            (0usize, f32::NAN),
            (n / 2, f32::INFINITY),
            (n - 1, f32::NEG_INFINITY),
            (17, f32::NAN),
        ] {
            let mut v = vec![1.0f32; n];
            v[pos] = bad;
            let t = tensor_from_slice(&dev, &v);
            assert_eq!(
                cuda_topk_last_row_with_scratch(&t, 21, &mut scratch).unwrap(),
                None,
                "expected None for bad={bad} at pos={pos}"
            );
        }

        // Unaligned start offset (exercises scalar fallback).
        let unaligned_src: Vec<f32> = (0..n + 1).map(|i| ((i as f32) * 0.13).sin() * 20.0).collect();
        let flat = Tensor::from_slice(&unaligned_src, n + 1, &dev).unwrap();
        let view = flat.narrow(0, 1, n).unwrap().reshape((1, n)).unwrap();
        let got = cuda_topk_last_row_with_scratch(&view, 41, &mut scratch).unwrap().unwrap();
        assert_topk_matches_cpu(&unaligned_src[1..], 41, &got, "unaligned");

        // Batched multi-row with mixed m, skipped row (0), and one NaN row.
        let vocab = 4096usize;
        let mut batch_data = Vec::with_capacity(4 * vocab);
        for r in 0..4 {
            let mut row: Vec<f32> = (0..vocab)
                .map(|i| (((r * 1009 + i * 37) % 1000) as f32) * 0.01 - 5.0)
                .collect();
            if r == 2 {
                row[1234] = f32::NAN;
            }
            batch_data.extend_from_slice(&row);
        }
        let bt = Tensor::from_slice(&batch_data, (4, vocab), &dev).unwrap();
        let got_rows = cuda_topk_rows_with_scratch(&bt, &[21, 0, 41, 105], &mut scratch)
            .unwrap()
            .expect("batched topk should run");
        assert_eq!(got_rows.len(), 4);
        assert_topk_matches_cpu(&batch_data[0..vocab], 21, got_rows[0].as_ref().unwrap(), "batch_r0");
        assert!(got_rows[1].is_none());
        assert!(got_rows[2].is_none());
        assert_topk_matches_cpu(
            &batch_data[3 * vocab..4 * vocab],
            105,
            got_rows[3].as_ref().unwrap(),
            "batch_r3",
        );
    }

    #[test]
    #[ignore]
    fn cuda_topk_microbenchmark_151936() {
        let dev = cuda_dev();
        let cuda = dev.as_cuda_device().unwrap();
        let n = 151_936usize;
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.0173).sin() * 12.0 + ((i as f32) * 0.0031).cos() * 4.0)
            .collect();
        let logits = tensor_from_slice(&dev, &data);
        let mut scratch = None;
        let iters = 200usize;

        for &m in &[21usize, 105, 129] {
            for _ in 0..20 {
                let _ = cuda_topk_last_row_with_scratch(&logits, m, &mut scratch).unwrap();
            }
            cuda.synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                let p = cuda_topk_last_row_with_scratch(&logits, m, &mut scratch).unwrap();
                std::hint::black_box(p);
            }
            cuda.synchronize().unwrap();
            let gpu_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            for _ in 0..20 {
                let v = logits.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
                std::hint::black_box(v);
            }
            cuda.synchronize().unwrap();
            let t1 = Instant::now();
            for _ in 0..iters {
                let v = logits.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
                std::hint::black_box(v);
            }
            cuda.synchronize().unwrap();
            let d2h_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            eprintln!(
                "[bench] vocab={n} m={m:3} iters={iters}: gpu_topk={}B_d2h={gpu_us:.2} us, \
                 full_608KiB_d2h_only={d2h_us:.2} us, speedup_vs_d2h={:.2}x",
                4 * (1 + 2 * m),
                d2h_us / gpu_us
            );
        }
    }
}
