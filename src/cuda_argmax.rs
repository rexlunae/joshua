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
        data[0 * vocab + 10] = 5.0;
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
}
