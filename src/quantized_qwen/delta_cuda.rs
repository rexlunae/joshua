//! Fused CUDA kernels for the qwen4exp Gated DeltaNet layer's small-op chains
//! (see `GatedDeltaNet` in `quantized_qwen.rs`): the gate computation, the
//! causal depthwise conv and the L2 norms.
//!
//! They reproduce the candle op sequences they replace bit-for-bit (the
//! unary/binary formulas of candle's kernels and `fast_sum`'s block-strided
//! reduction), checked in `quantized_qwen.rs`'s tests.

use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::{kernels, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::{CudaStorage, DType, Device, Layout, Result, Storage, Tensor};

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

/// `y` is the `ssm_beta_alpha` projection `[rows, 2 * nv]` (beta then alpha):
/// returns `(beta, g)` `[rows, nv]` each.
pub(super) fn gates(
    y: &Tensor,
    dt_bias: &Tensor,
    a: &Tensor,
    rows: usize,
    nv: usize,
) -> Result<(Tensor, Tensor)> {
    if y.dims() != [rows, 2 * nv]
        || dt_bias.dims() != [nv]
        || a.dims() != [nv]
        || ![y, dt_bias, a].iter().all(|t| t.is_contiguous())
    {
        candle_core::bail!("invalid DeltaNet gate layout");
    }
    let dev = y.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4delta_gates", &kernels::QWEN4DELTA)?;
    let (ys, yl) = y.storage_and_layout();
    let (ds, dl) = dt_bias.storage_and_layout();
    let (as_, al) = a.storage_and_layout();
    let yv = view(&ys, &yl)?;
    let dv = view(&ds, &dl)?;
    let av = view(&as_, &al)?;
    let total = rows * nv;
    let mut beta = unsafe { dev.alloc::<f32>(total)? };
    let mut g = unsafe { dev.alloc::<f32>(total)? };
    let cfg = LaunchConfig::for_num_elems(total as u32);
    let mut args = func.builder();
    args.arg(&yv)
        .arg(&dv)
        .arg(&av)
        .arg(&mut beta)
        .arg(&mut g)
        .arg(&rows)
        .arg(&nv);
    // SAFETY: element counts checked above; inputs stay live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    Ok((
        wrap(beta, (rows, nv), y.device())?,
        wrap(g, (rows, nv), y.device())?,
    ))
}

/// Causal depthwise conv over `qkv` `[t, dim]` from `state` `[dim, k - 1]`
/// (replaced by the next state), followed by SiLU.  Returns `[t, dim]`.
pub(super) fn conv(
    qkv: &Tensor,
    w: &Tensor,
    state: &mut Tensor,
    t: usize,
    dim: usize,
    k: usize,
) -> Result<Tensor> {
    if qkv.dims() != [t, dim]
        || w.dims() != [dim, k]
        || state.dims() != [dim, k - 1]
        || ![qkv, w, state].iter().all(|x| x.is_contiguous())
    {
        candle_core::bail!("invalid DeltaNet conv layout");
    }
    let dev = qkv.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4delta_conv", &kernels::QWEN4DELTA)?;
    let (qs, ql) = qkv.storage_and_layout();
    let (ws, wl) = w.storage_and_layout();
    let (ss, sl) = state.storage_and_layout();
    let qv = view(&qs, &ql)?;
    let wv = view(&ws, &wl)?;
    let sv = view(&ss, &sl)?;
    let mut out = unsafe { dev.alloc::<f32>(t * dim)? };
    let cfg = LaunchConfig::for_num_elems((t * dim) as u32);
    let mut args = func.builder();
    args.arg(&qv)
        .arg(&wv)
        .arg(&sv)
        .arg(&mut out)
        .arg(&t)
        .arg(&dim)
        .arg(&k);
    // SAFETY: element counts checked above; inputs stay live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    // The next state goes to a fresh buffer: snapshots of this state (taken
    // before the pass for verification rollback) share its storage and must
    // keep seeing the old rows.
    let state_fn = dev.get_or_load_func("qwen4delta_conv_state", &kernels::QWEN4DELTA)?;
    let mut next_state = unsafe { dev.alloc::<f32>(dim * (k - 1))? };
    let mut sargs = state_fn.builder();
    sargs
        .arg(&qv)
        .arg(&sv)
        .arg(&mut next_state)
        .arg(&t)
        .arg(&dim)
        .arg(&k);
    let cfg_state = LaunchConfig {
        grid_dim: ((dim as u64).div_ceil(256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: one thread per channel; the buffers are `[dim, k - 1]` f32.
    unsafe { sargs.launch(cfg_state) }.w()?;
    drop(sv);
    drop(ss);
    *state = wrap(next_state, (dim, k - 1), qkv.device())?;
    wrap(out, (t, dim), qkv.device())
}

/// Single-token (`t == 1`) causal depthwise conv + SiLU that shifts `state`
/// (`[dim, k - 1]`) in place, keeping its device address fixed for CUDA Graph
/// capture/replay.  Caller guarantees `state` is uniquely owned (no shared
/// snapshots or checkpoints).
pub(super) fn conv_inplace_t1(
    qkv: &Tensor,
    w: &Tensor,
    state: &mut Tensor,
    dim: usize,
    k: usize,
) -> Result<Tensor> {
    if k < 2
        || qkv.dims() != [1, dim]
        || w.dims() != [dim, k]
        || state.dims() != [dim, k - 1]
        || ![qkv, w, state].iter().all(|x| x.is_contiguous())
    {
        candle_core::bail!("invalid DeltaNet in-place conv layout");
    }
    let dev = qkv.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4delta_conv_inplace_t1", &kernels::QWEN4DELTA)?;
    let mut out = unsafe { dev.alloc::<f32>(dim)? };
    {
        let (qs, ql) = qkv.storage_and_layout();
        let (ws, wl) = w.storage_and_layout();
        let (mut ss, sl) = state.storage_mut_and_layout();
        let qv = view(&qs, &ql)?;
        let wv = view(&ws, &wl)?;
        let Storage::Cuda(sc) = &mut *ss else {
            candle_core::bail!("expected CUDA f32 storage for conv state");
        };
        let mut sv = sc.as_cuda_slice_mut::<f32>()?.slice_mut(sl.start_offset()..);
        let cfg = LaunchConfig {
            grid_dim: ((dim as u64).div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = func.builder();
        args.arg(&qv)
            .arg(&wv)
            .arg(&mut sv)
            .arg(&mut out)
            .arg(&dim)
            .arg(&k);
        // SAFETY: one thread per channel; shapes and unique ownership checked by caller.
        unsafe { args.launch(cfg) }.w()?;
    }
    wrap(out, (1, dim), qkv.device())
}

/// L2 norm over the last dim of `nk` heads `dk` wide, read from
/// `mixed[ti * row_stride + offset + head * dk + j]`.  Returns `[t * nk, dk]`.
pub(super) fn l2(
    mixed: &Tensor,
    t: usize,
    nk: usize,
    dk: usize,
    row_stride: usize,
    offset: usize,
    eps: f32,
) -> Result<Tensor> {
    if mixed.elem_count() != t * row_stride
        || offset + nk * dk > row_stride
        || !mixed.is_contiguous()
    {
        candle_core::bail!("invalid DeltaNet l2 layout");
    }
    let dev = mixed.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4delta_l2", &kernels::QWEN4DELTA)?;
    let (ms, ml) = mixed.storage_and_layout();
    let mv = view(&ms, &ml)?;
    let rows = t * nk;
    let mut out = unsafe { dev.alloc::<f32>(rows * dk)? };
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (reduce_block(dk), 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&mv)
        .arg(&mut out)
        .arg(&nk)
        .arg(&dk)
        .arg(&row_stride)
        .arg(&offset)
        .arg(&eps);
    // SAFETY: one block per row; sizes checked above.
    unsafe { args.launch(cfg) }.w()?;
    wrap(out, (rows, dk), mixed.device())
}

/// Gated RMS norm over each head of `o` and `z` (`[rows, ncols]` f32
/// contiguous CUDA), with the norm weight `alpha` (`[ncols]`):
/// `y = rms_norm(o, alpha, eps) * gate(z)` in one kernel.  `None` unless the
/// tensors are CUDA f32 contiguous with matching shapes.
pub(super) fn norm_gate(
    o: &Tensor,
    alpha: &Tensor,
    z: &Tensor,
    rows: usize,
    ncols: usize,
    eps: f32,
    silu_gate: bool,
) -> Result<Option<Tensor>> {
    if ![o, alpha, z].iter().all(|t| t.is_contiguous())
        || !o.device().is_cuda()
        || o.dtype() != DType::F32
        || alpha.dtype() != DType::F32
        || z.dtype() != DType::F32
        || o.dims() != [rows, ncols]
        || z.dims() != [rows, ncols]
        || alpha.dims() != [ncols]
    {
        return Ok(None);
    }
    let dev = o.device().as_cuda_device()?;
    let func = dev.get_or_load_func("qwen4delta_norm_gate", &kernels::QWEN4DELTA)?;
    let (os, ol) = o.storage_and_layout();
    let (as_, al) = alpha.storage_and_layout();
    let (zs, zl) = z.storage_and_layout();
    let ov = view(&os, &ol)?;
    let av = view(&as_, &al)?;
    let zv = view(&zs, &zl)?;
    let mut out = unsafe { dev.alloc::<f32>(rows * ncols)? };
    let block_size: u32 = if ncols < 1024 { 32 } else { 1024 };
    let silu: u32 = silu_gate.into();
    let ncols_i = ncols as i32;
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&ov)
        .arg(&av)
        .arg(&zv)
        .arg(&mut out)
        .arg(&ncols_i)
        .arg(&eps)
        .arg(&silu);
    // SAFETY: one block per row; shapes and dtypes checked above.
    unsafe { args.launch(cfg) }.w()?;
    Ok(Some(wrap(out, (rows, ncols), o.device())?))
}
