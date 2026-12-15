//! Fused CUDA kernels for the qwen4exp hyper-connection mixers.
//!
//! Each kernel replaces a sequence of small candle ops (a dozen kernel
//! launches for tensors of a few KiB during a single-token decode) with one
//! launch.  They reproduce the replaced ops' arithmetic in the same precision
//! and order — the unary/binary formulas of candle's kernels and `fast_sum`'s
//! block-strided sum with its binary tree — so the results are bit-identical
//! to the unfused path (tests in `qwen4exp.rs`).

use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::{kernels, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::{CudaStorage, Device, Layout, Result, Storage, Tensor};

/// The block size candle's `fast_sum` uses for `n` summed elements.
fn reduce_block(n: usize) -> u32 {
    n.clamp(1, 1024).next_power_of_two() as u32
}

fn view<'a>(storage: &'a Storage, layout: &Layout) -> Result<CudaView<'a, f32>> {
    let Storage::Cuda(s) = storage else {
        candle_core::bail!("expected CUDA f32 storage");
    };
    Ok(s.as_cuda_slice::<f32>()?.slice(layout.start_offset()..))
}

fn wrap(buf: CudaSlice<f32>, shape: (usize, usize), dev: &Device) -> Result<Tensor> {
    let dev = dev.as_cuda_device()?;
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(buf, dev.clone())),
        candle_core::Shape::from(shape),
        BackpropOp::none(),
        false,
    ))
}

/// `y[r, j] = (x[r, j] / sqrt(mean_j(x[r, :]^2) + eps)) * w[(r % hc) * n + j]`
/// for `x: [rows, n]`, `w: [hc, n]`, `rows = t * hc`.
pub(super) fn rms_w(x: &Tensor, w: &Tensor, hc: usize, eps: f32) -> Result<Tensor> {
    let (rows, n) = x.dims2()?;
    if w.dims() != [hc, n] || rows % hc != 0 || !x.is_contiguous() || !w.is_contiguous() {
        candle_core::bail!("invalid grouped RMS layout");
    }
    let dev = x.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4hc_rms_w", &kernels::QWEN4HC)?;
    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = w.storage_and_layout();
    let xv = view(&xs, &xl)?;
    let wv = view(&ws, &wl)?;
    let mut y = unsafe { dev.alloc::<f32>(rows * n)? };
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (reduce_block(n), 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&xv)
        .arg(&wv)
        .arg(&mut y)
        .arg(&n)
        .arg(&hc)
        .arg(&eps);
    // SAFETY: one block per row; shapes and devices checked above.
    unsafe { args.launch(cfg) }.w()?;
    wrap(y, (rows, n), x.device())
}

/// `out[ti, j] = (sum_h x[ti, h, j] * sigmoid(gate[ti, h, j])) * (1 / hc)` for
/// `x`, `gate: [t, hc, n]`; returns `[t, n]`.
pub(super) fn gate_mean(x: &Tensor, gate: &Tensor, hc: usize, n: usize) -> Result<Tensor> {
    let t = x.elem_count() / (hc * n);
    if x.dims() != [t, hc, n]
        || gate.dims() != [t, hc, n]
        || !x.is_contiguous()
        || !gate.is_contiguous()
    {
        candle_core::bail!("invalid hyper-connection gate layout");
    }
    let dev = x.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4hc_gate_mean", &kernels::QWEN4HC)?;
    let (xs, xl) = x.storage_and_layout();
    let (gs, gl) = gate.storage_and_layout();
    let xv = view(&xs, &xl)?;
    let gv = view(&gs, &gl)?;
    let mut out = unsafe { dev.alloc::<f32>(t * n)? };
    let cfg = LaunchConfig {
        grid_dim: ((t * n) as u32, 1, 1),
        block_dim: (reduce_block(hc), 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&xv).arg(&gv).arg(&mut out).arg(&hc).arg(&n);
    // SAFETY: one block per output; shapes and devices checked above.
    unsafe { args.launch(cfg) }.w()?;
    wrap(out, (t, n), x.device())
}

/// `y[t, h, j] = res[t, h, j] + out[t, j] * (2 * sigmoid(inject[t, h]))`
/// for `res: [t, hc, n]`, `out: [t, n]`, `inject: [t, hc]`.
pub(super) fn combine(
    res: &Tensor,
    out: &Tensor,
    inject: &Tensor,
    t: usize,
    hc: usize,
    n: usize,
) -> Result<Tensor> {
    if res.dims() != [t, hc, n]
        || out.dims() != [t, n]
        || inject.dims() != [t, hc]
        || !res.is_contiguous()
        || !out.is_contiguous()
        || !inject.is_contiguous()
    {
        candle_core::bail!("invalid hyper-connection combine layout");
    }
    let dev = res.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4hc_combine", &kernels::QWEN4HC)?;
    let (rs, rl) = res.storage_and_layout();
    let (os, ol) = out.storage_and_layout();
    let (is, il) = inject.storage_and_layout();
    let rv = view(&rs, &rl)?;
    let ov = view(&os, &ol)?;
    let iv = view(&is, &il)?;
    let total = t * hc * n;
    let mut y = unsafe { dev.alloc::<f32>(total)? };
    let cfg = LaunchConfig::for_num_elems(total as u32);
    let mut args = func.builder();
    args.arg(&rv)
        .arg(&ov)
        .arg(&iv)
        .arg(&mut y)
        .arg(&t)
        .arg(&hc)
        .arg(&n);
    // SAFETY: element counts checked above; all buffers live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    wrap(y, (t, hc * n), res.device())
}

/// `lo[t, j] = silu(both[t, j] * inv_hc)` for `both: [t, cols]`, `j < low_rank`;
/// returns `[t, low_rank]`.
pub(super) fn silu_scale(both: &Tensor, low_rank: usize, inv_hc: f32) -> Result<Tensor> {
    let (t, cols) = both.dims2()?;
    if low_rank > cols || !both.is_contiguous() {
        candle_core::bail!("invalid hyper-connection silu layout");
    }
    let dev = both.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4hc_silu_scale", &kernels::QWEN4HC)?;
    let (bs, bl) = both.storage_and_layout();
    let bv = view(&bs, &bl)?;
    let total = t * low_rank;
    let mut lo = unsafe { dev.alloc::<f32>(total)? };
    let cfg = LaunchConfig::for_num_elems(total as u32);
    let mut args = func.builder();
    args.arg(&bv)
        .arg(&mut lo)
        .arg(&t)
        .arg(&cols)
        .arg(&low_rank)
        .arg(&inv_hc);
    // SAFETY: element counts checked above; the input stays live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    wrap(lo, (t, low_rank), both.device())
}

/// `out[ti, h] = both[ti, low_rank + h] * inv_hc` for `both: [t, cols]`;
/// returns `[t, hc]`.
pub(super) fn inject(both: &Tensor, low_rank: usize, hc: usize, inv_hc: f32) -> Result<Tensor> {
    let (t, cols) = both.dims2()?;
    if low_rank + hc > cols || !both.is_contiguous() {
        candle_core::bail!("invalid hyper-connection inject layout");
    }
    let dev = both.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4hc_inject", &kernels::QWEN4HC)?;
    let (bs, bl) = both.storage_and_layout();
    let bv = view(&bs, &bl)?;
    let total = t * hc;
    let mut out = unsafe { dev.alloc::<f32>(total)? };
    let cfg = LaunchConfig::for_num_elems(total as u32);
    let mut args = func.builder();
    args.arg(&bv)
        .arg(&mut out)
        .arg(&t)
        .arg(&cols)
        .arg(&low_rank)
        .arg(&hc)
        .arg(&inv_hc);
    // SAFETY: element counts checked above; the input stays live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    wrap(out, (t, hc), both.device())
}
