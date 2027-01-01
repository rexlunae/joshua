//! Shared on-device GPU `argmax_f32` fast path for unconstrained greedy decode
//! across CUDA, Vulkan, and Metal.
//!
//! Copies only a single 4-byte `u32` token index from device to host instead
//! of transferring the full `[1, vocab]` f32 logits tensor and scanning on CPU.
//! All backends preserve exact tie-breaking (highest index wins, `-0.0 == +0.0`)
//! and return `Ok(None)` whenever any logit is non-finite (NaN / ±inf) so the
//! caller falls back to CPU `check_finite_logits` with verbatim error messages.

use candle_core::{Result, Tensor};

#[cfg(any(feature = "vulkan", feature = "metal"))]
use candle_core::{DType, Storage};

/// Per-session reusable scratch buffers for whichever GPU backend produces
/// the decode logits. Zero-sized when no GPU argmax backend is compiled in.
#[derive(Default)]
pub(crate) struct GpuArgmaxScratch {
    #[cfg(feature = "cuda")]
    cuda: Option<crate::cuda_argmax::ArgmaxScratch>,
    #[cfg(feature = "cuda")]
    cuda_topk: Option<crate::cuda_argmax::TopKScratch>,
    #[cfg(feature = "vulkan")]
    vulkan: Option<candle_core::vulkan_backend::VulkanArgmaxScratch>,
    #[cfg(feature = "metal")]
    metal: Option<metal_imp::MetalArgmaxScratch>,
}

/// Maximum candidate count `m` supported by [`gpu_topk_last_row_with_scratch`]
/// and [`gpu_topk_rows_with_scratch`].
pub(crate) const GPU_TOPK_MAX_M: usize = 193;

/// Extract the `m` largest `(logit, token_id)` pairs from a contiguous F32
/// `[1, vocab]` GPU logits tensor with a single small D2H copy (currently CUDA).
///
/// Returns `Ok(None)` when unsupported, ineligible, or when any logit is
/// non-finite (NaN / ±inf).
pub(crate) fn gpu_topk_last_row_with_scratch(
    logits: &Tensor,
    m: usize,
    scratch: &mut GpuArgmaxScratch,
) -> Result<Option<Vec<(f32, u32)>>> {
    #[cfg(not(feature = "cuda"))]
    let _ = (logits, m, scratch);

    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        return crate::cuda_argmax::cuda_topk_last_row_with_scratch(
            logits,
            m,
            &mut scratch.cuda_topk,
        );
    }
    Ok(None)
}

/// Per-row top-k candidate rows: `None` indicates a skipped or non-finite row.
pub(crate) type TopKRows = Vec<Option<Vec<(f32, u32)>>>;

/// Extract per-row top-`row_ms[r]` `(logit, token_id)` pairs from a contiguous
/// F32 `[n_rows, vocab]` GPU logits tensor in a single D2H copy (currently CUDA).
///
/// Rows with `row_ms[r] == 0` or non-finite logits return `None`.
pub(crate) fn gpu_topk_rows_with_scratch(
    logits: &Tensor,
    row_ms: &[usize],
    scratch: &mut GpuArgmaxScratch,
) -> Result<Option<TopKRows>> {
    #[cfg(not(feature = "cuda"))]
    let _ = (logits, row_ms, scratch);

    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        return crate::cuda_argmax::cuda_topk_rows_with_scratch(
            logits,
            row_ms,
            &mut scratch.cuda_topk,
        );
    }
    Ok(None)
}

/// Compute `argmax` of a contiguous F32 `[1, vocab]` GPU logits tensor, copying
/// only 4 bytes D2H.
///
/// Returns `Ok(None)` when the tensor is not on an accelerated backend with a
/// GPU argmax kernel, is not contiguous F32 `[1, vocab]`, `vocab >= u32::MAX`,
/// or contains any non-finite logit (NaN / ±inf).
pub(crate) fn gpu_argmax_last_row_with_scratch(
    logits: &Tensor,
    scratch: &mut GpuArgmaxScratch,
) -> Result<Option<u32>> {
    #[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "metal")))]
    let _ = (logits, scratch);

    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        return crate::cuda_argmax::cuda_argmax_last_row_with_scratch(logits, &mut scratch.cuda);
    }
    #[cfg(feature = "vulkan")]
    if logits.device().is_vulkan() {
        return vulkan_argmax_run(logits, &mut scratch.vulkan, true);
    }
    #[cfg(feature = "metal")]
    if logits.device().is_metal() {
        return metal_imp::metal_argmax_run(logits, &mut scratch.metal, true);
    }
    Ok(None)
}

/// Sentinel returned by [`gpu_argmax_rows_with_scratch`] for any row that
/// contains a non-finite logit (NaN / ±inf).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const GPU_ARGMAX_INVALID_IDX: u32 = u32::MAX;

/// Compute per-row `argmax` of a contiguous F32 `[n_rows, vocab]` GPU logits
/// tensor in a single D2H transfer (currently CUDA).
///
/// Returns `Ok(None)` when unsupported or ineligible. Individual rows with
/// non-finite logits carry [`GPU_ARGMAX_INVALID_IDX`].
pub(crate) fn gpu_argmax_rows_with_scratch(
    logits: &Tensor,
    scratch: &mut GpuArgmaxScratch,
) -> Result<Option<Vec<u32>>> {
    #[cfg(not(feature = "cuda"))]
    let _ = (logits, scratch);

    #[cfg(feature = "cuda")]
    if logits.device().is_cuda() {
        return crate::cuda_argmax::cuda_argmax_rows_with_scratch(logits, &mut scratch.cuda);
    }
    Ok(None)
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
fn check_logits_1d_row(logits: &Tensor) -> Option<usize> {
    if logits.dtype() != DType::F32 || !logits.is_contiguous() {
        return None;
    }
    let dims = logits.dims();
    if dims.len() != 2 || dims[0] != 1 {
        return None;
    }
    let vocab = dims[1];
    if vocab >= u32::MAX as usize {
        return None;
    }
    Some(vocab)
}

#[cfg(feature = "vulkan")]
fn vulkan_argmax_run(
    logits: &Tensor,
    scratch: &mut Option<candle_core::vulkan_backend::VulkanArgmaxScratch>,
    reject_non_finite: bool,
) -> Result<Option<u32>> {
    if !logits.device().is_vulkan() {
        return Ok(None);
    }
    let Some(vocab) = check_logits_1d_row(logits) else {
        return Ok(None);
    };
    if vocab == 0 {
        return Ok(Some(0));
    }
    let dev = logits.device().as_vulkan_device()?;
    let (storage, layout) = logits.storage_and_layout();
    let Storage::Vulkan(vk_storage) = &*storage else {
        unreachable!("checked logits.device().is_vulkan()");
    };
    dev.argmax_f32(vk_storage, layout.start_offset(), vocab, reject_non_finite, scratch)
}

#[cfg(feature = "metal")]
mod metal_imp {
    use super::check_logits_1d_row;
    use candle_core::metal_backend::DeviceId;
    use candle_core::{DType, MetalDevice, Result, Storage, Tensor};
    use candle_metal_kernels::metal::Buffer;
    use candle_metal_kernels::{call_argmax_f32_stage1, call_argmax_f32_stage2, BufferOffset};
    use std::sync::Arc;

    const ARGMAX_WG: usize = 256;
    const ARGMAX_ITEMS_PER_THREAD: usize = 4;
    const ARGMAX_MAX_BLOCKS: usize = 256;
    const ARGMAX_INVALID_IDX: u32 = u32::MAX;

    pub(crate) struct MetalArgmaxScratch {
        device_id: DeviceId,
        partial_vals: Arc<Buffer>,
        partial_idxs: Arc<Buffer>,
        partial_flags: Arc<Buffer>,
        out_idx: Arc<Buffer>,
    }

    impl MetalArgmaxScratch {
        fn new(dev: &MetalDevice) -> Result<Self> {
            let partial_vals = dev
                .new_buffer_builder()
                .with_size_for(ARGMAX_MAX_BLOCKS, DType::U32)
                .with_label("argmax_partial_vals")
                .build()?;
            // Shared storage so `num_blocks == 1` can read `partial_idxs[0]` directly
            // without a blit copy; `out_idx` is shared for the `num_blocks > 1` path.
            let partial_idxs = dev
                .new_buffer_builder()
                .with_size(ARGMAX_MAX_BLOCKS * std::mem::size_of::<u32>())
                .with_label("argmax_partial_idxs")
                .build()?;
            let partial_flags = dev
                .new_buffer_builder()
                .with_size_for(ARGMAX_MAX_BLOCKS, DType::U32)
                .with_label("argmax_partial_flags")
                .build()?;
            let out_idx = dev
                .new_buffer_builder()
                .with_size(std::mem::size_of::<u32>())
                .with_label("argmax_out_idx")
                .build()?;
            Ok(Self {
                device_id: dev.id(),
                partial_vals,
                partial_idxs,
                partial_flags,
                out_idx,
            })
        }
    }

    pub(crate) fn metal_argmax_run(
        logits: &Tensor,
        scratch: &mut Option<MetalArgmaxScratch>,
        reject_non_finite: bool,
    ) -> Result<Option<u32>> {
        if !logits.device().is_metal() {
            return Ok(None);
        }
        let Some(vocab) = check_logits_1d_row(logits) else {
            return Ok(None);
        };
        if vocab == 0 {
            return Ok(Some(0));
        }

        let dev = logits.device().as_metal_device()?;
        let needs_alloc = match scratch.as_ref() {
            Some(s) => s.device_id != dev.id(),
            None => true,
        };
        if needs_alloc {
            *scratch = Some(MetalArgmaxScratch::new(dev)?);
        }
        let sc = scratch.as_mut().expect("scratch initialized");

        let n = vocab as u32;
        let elems_per_block = (ARGMAX_WG * ARGMAX_ITEMS_PER_THREAD) as u32;
        let num_blocks = n.div_ceil(elems_per_block).clamp(1, ARGMAX_MAX_BLOCKS as u32);
        let reject_u = u32::from(reject_non_finite);

        // Scope both `storage_and_layout()` and `command_encoder()` so the
        // `CommandsGuard` mutex is released before `flush_and_wait_current()`.
        {
            let (storage, layout) = logits.storage_and_layout();
            let Storage::Metal(metal_storage) = &*storage else {
                unreachable!("checked logits.device().is_metal()");
            };
            let src_bo = BufferOffset {
                buffer: metal_storage.buffer(),
                offset_in_bytes: layout.start_offset() * DType::F32.size_in_bytes(),
            };
            let encoder = dev.command_encoder()?;
            call_argmax_f32_stage1(
                dev.metal_device(),
                &encoder,
                dev.kernels(),
                src_bo,
                &sc.partial_vals,
                &sc.partial_idxs,
                &sc.partial_flags,
                n,
                num_blocks,
                reject_u,
            )
            .map_err(candle_core::Error::wrap)?;

            if num_blocks > 1 {
                let src_bo2 = BufferOffset {
                    buffer: metal_storage.buffer(),
                    offset_in_bytes: layout.start_offset() * DType::F32.size_in_bytes(),
                };
                call_argmax_f32_stage2(
                    dev.metal_device(),
                    &encoder,
                    dev.kernels(),
                    src_bo2,
                    &sc.partial_vals,
                    &sc.partial_idxs,
                    &sc.partial_flags,
                    n,
                    num_blocks,
                    reject_u,
                    &sc.out_idx,
                )
                .map_err(candle_core::Error::wrap)?;
            }
        }

        dev.flush_and_wait_current()?;
        let res_buf: &Buffer = if num_blocks == 1 {
            &sc.partial_idxs
        } else {
            &sc.out_idx
        };
        let ptr = res_buf.contents() as *const u32;
        if ptr.is_null() {
            candle_core::bail!("metal argmax_f32: null shared result buffer pointer");
        }
        // SAFETY: `res_buf` is a StorageModeShared buffer of >= 4 bytes whose
        // preceding GPU work has completed via `flush_and_wait_current()`.
        let idx = unsafe { ptr.read() };
        if reject_non_finite && idx == ARGMAX_INVALID_IDX {
            return Ok(None);
        }
        Ok(Some(idx))
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod vulkan_tests {
    use super::*;
    use crate::engine::argmax as cpu_argmax;
    use candle_core::Device;
    use std::time::Instant;

    fn vulkan_dev() -> Option<Device> {
        let ordinal: usize = std::env::var("JOSHUA_TEST_VULKAN_GPU")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        match Device::new_vulkan(ordinal) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("skipping vulkan argmax test: no device {ordinal} ({e})");
                None
            }
        }
    }

    fn tensor_from_slice(dev: &Device, data: &[f32]) -> Tensor {
        Tensor::from_slice(data, (1, data.len()), dev).expect("upload logits")
    }

    fn assert_parity(dev: &Device, scratch: &mut GpuArgmaxScratch, data: &[f32], label: &str) {
        let expected = cpu_argmax(data);
        let t = tensor_from_slice(dev, data);

        let exact = vulkan_argmax_run(&t, &mut scratch.vulkan, false)
            .expect("vulkan_argmax_run(exact) failed")
            .expect("expected Some(idx)");
        assert_eq!(exact, expected, "exact mismatch for {label} (len={})", data.len());

        let has_non_finite = data.iter().any(|v| !v.is_finite());
        let fast = gpu_argmax_last_row_with_scratch(&t, scratch)
            .expect("gpu_argmax_last_row_with_scratch failed");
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
    fn vulkan_argmax_vocab_sizes_and_ties() {
        let Some(dev) = vulkan_dev() else {
            return;
        };
        let mut scratch = GpuArgmaxScratch::default();
        let sizes = [1usize, 2, 33, 255, 256, 1024, 32000, 151936];

        for &n in &sizes {
            assert_parity(&dev, &mut scratch, &vec![1.5f32; n], "all_equal");
            assert_parity(&dev, &mut scratch, &vec![-42.0f32; n], "all_negative");

            let desc_neg: Vec<f32> = (0..n).map(|i| -1.0 - (i as f32) * 1e-4).collect();
            assert_parity(&dev, &mut scratch, &desc_neg, "desc_neg");

            let mut ties = vec![-5.0f32; n];
            ties[0] = 7.25;
            ties[n / 2] = 7.25;
            ties[n - 1] = 7.25;
            assert_parity(&dev, &mut scratch, &ties, "ties_start_mid_end");

            if n >= 3 {
                let mut ties_sm = vec![-5.0f32; n];
                ties_sm[0] = 7.25;
                ties_sm[n / 2] = 7.25;
                assert_parity(&dev, &mut scratch, &ties_sm, "ties_start_mid");
            }

            if n >= 1024 {
                let mut blk_ties = vec![-100.0f32; n];
                for pos in [0, 255, 256, 511, 512, 1023, 1024, 2047, 2048, n - 1] {
                    if pos < n {
                        blk_ties[pos] = 3.5;
                    }
                }
                assert_parity(&dev, &mut scratch, &blk_ties, "block_boundary_ties");

                for b in [255usize, 256, 1023, 1024] {
                    if b < n {
                        let mut one_max = vec![-10.0f32; n];
                        one_max[b] = 99.0;
                        assert_parity(&dev, &mut scratch, &one_max, "single_max_boundary");
                    }
                }
            }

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
    fn vulkan_argmax_special_floats_and_nans() {
        let Some(dev) = vulkan_dev() else {
            return;
        };
        let mut scratch = GpuArgmaxScratch::default();

        for n in [1usize, 2, 3, 33, 255, 256, 1024, 4096, 32000] {
            assert_parity(&dev, &mut scratch, &vec![f32::NEG_INFINITY; n], "all_neg_inf");
            assert_parity(&dev, &mut scratch, &vec![f32::INFINITY; n], "all_pos_inf");

            let mut neg_inf_one = vec![f32::NEG_INFINITY; n];
            neg_inf_one[0] = -1e30;
            assert_parity(&dev, &mut scratch, &neg_inf_one, "neg_inf_one_finite");

            if n >= 2 {
                let mut pos_inf_tie = vec![0.0f32; n];
                pos_inf_tie[0] = f32::INFINITY;
                pos_inf_tie[n / 2] = f32::INFINITY;
                assert_parity(&dev, &mut scratch, &pos_inf_tie, "pos_inf_tie");
            }

            assert_parity(&dev, &mut scratch, &vec![f32::NAN; n], "all_nan");

            let mut nan_first = vec![1.0f32; n];
            nan_first[0] = f32::NAN;
            assert_parity(&dev, &mut scratch, &nan_first, "nan_first");

            if n >= 3 {
                let mut nan_mid = vec![1.0f32; n];
                nan_mid[0] = 100.0;
                nan_mid[n / 2] = f32::NAN;
                nan_mid[n - 1] = 5.0;
                assert_parity(&dev, &mut scratch, &nan_mid, "nan_mid_resets_max");
            }

            let mut nan_last = vec![1.0f32; n];
            nan_last[0] = 100.0;
            nan_last[n - 1] = f32::NAN;
            assert_parity(&dev, &mut scratch, &nan_last, "nan_last");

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
    fn vulkan_argmax_unaligned_slice_and_ineligible_guards() {
        let Some(dev) = vulkan_dev() else {
            return;
        };
        let mut scratch = GpuArgmaxScratch::default();

        let raw: Vec<f32> = (0..2050)
            .map(|i| if i == 1500 { 99.0 } else { (i % 17) as f32 })
            .collect();
        let full = Tensor::from_slice(&raw, (1, raw.len()), &dev).unwrap();
        let unaligned = full.narrow(1, 1, 2049).unwrap();
        assert!(unaligned.is_contiguous());
        let expected = cpu_argmax(&raw[1..]);
        let got = gpu_argmax_last_row_with_scratch(&unaligned, &mut scratch)
            .unwrap()
            .expect("unaligned contiguous Vulkan F32 should succeed");
        assert_eq!(got, expected);

        // Non-GPU tensor -> None.
        let cpu_t = Tensor::from_slice(&[1.0f32, 3.0, 2.0], (1, 3), &Device::Cpu).unwrap();
        assert_eq!(gpu_argmax_last_row_with_scratch(&cpu_t, &mut scratch).unwrap(), None);

        // Wrong dtype -> None.
        let f16_t = Tensor::from_slice(&[1.0f32, 3.0, 2.0], (1, 3), &dev)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        assert_eq!(gpu_argmax_last_row_with_scratch(&f16_t, &mut scratch).unwrap(), None);

        // Wrong shape -> None.
        let b2 = Tensor::from_slice(&[1.0f32, 3.0, 2.0, 4.0], (2, 2), &dev).unwrap();
        assert_eq!(gpu_argmax_last_row_with_scratch(&b2, &mut scratch).unwrap(), None);
        let r1 = Tensor::from_slice(&[1.0f32, 3.0, 2.0], 3, &dev).unwrap();
        assert_eq!(gpu_argmax_last_row_with_scratch(&r1, &mut scratch).unwrap(), None);

        // Empty vocab -> Some(0).
        let empty = Tensor::zeros((1, 0), DType::F32, &dev).unwrap();
        assert_eq!(gpu_argmax_last_row_with_scratch(&empty, &mut scratch).unwrap(), Some(0));
    }

    #[test]
    fn vulkan_argmax_microbenchmark_151936() {
        let Some(dev) = vulkan_dev() else {
            return;
        };
        let vk = dev.as_vulkan_device().unwrap();
        let n = 151_936usize;
        let data: Vec<f32> = (0..n)
            .map(|i| ((i * 2654435761usize) % 10000) as f32 * 0.001)
            .collect();
        let expected = cpu_argmax(&data);
        let logits = tensor_from_slice(&dev, &data);
        let mut scratch = GpuArgmaxScratch::default();

        for _ in 0..10 {
            assert_eq!(
                gpu_argmax_last_row_with_scratch(&logits, &mut scratch).unwrap(),
                Some(expected)
            );
            let cpu_vec = logits.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(cpu_argmax(&cpu_vec), expected);
        }

        let iters = 100usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let tok = gpu_argmax_last_row_with_scratch(&logits, &mut scratch)
                .unwrap()
                .unwrap();
            assert_eq!(tok, expected);
        }
        let gpu_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            let cpu_vec = logits.squeeze(0).unwrap().to_vec1::<f32>().unwrap();
            let tok = cpu_argmax(&cpu_vec);
            assert_eq!(tok, expected);
        }
        let cpu_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        eprintln!(
            "vulkan_argmax ({}) vocab={n}: gpu_4B_d2h={gpu_us:.1} us vs full_d2h+cpu={cpu_us:.1} us ({:.2}x)",
            vk.name(),
            cpu_us / gpu_us
        );
    }
}
