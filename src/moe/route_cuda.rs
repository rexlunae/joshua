//! Fused CUDA routing weights: gather the selected scores, optionally
//! renormalise and scale them, in one launch (see `routing_weights.cu`).

use candle_core::cuda_backend::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::{kernels, CudaStorageSlice, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::{CudaStorage, Device, DType, Layout, Result, Storage, Tensor};

fn reduce_block(n: usize) -> u32 {
    n.clamp(1, 1024).next_power_of_two() as u32
}

/// `scores` `[n_tokens, n_expert]` f32 contiguous CUDA, `idx` `[n_tokens, k]`
/// u32 contiguous CUDA.  Returns `None` when the inputs are not in that form
/// (the caller runs the generic op sequence).
pub(super) fn routing_weights(
    scores: &Tensor,
    idx: &Tensor,
    norm: bool,
    scale: f64,
) -> Result<Option<Tensor>> {
    if !scores.device().is_cuda()
        || scores.dtype() != DType::F32
        || idx.dtype() != DType::U32
        || !scores.is_contiguous()
        || !idx.is_contiguous()
        || !scores.device().same_device(idx.device())
    {
        return Ok(None);
    }
    let (n_tokens, n_expert) = scores.dims2()?;
    let (it, k) = idx.dims2()?;
    if it != n_tokens || k == 0 || n_tokens == 0 {
        return Ok(None);
    }
    let dev = scores.device().as_cuda_device()?;
    let func = dev.get_or_load_func("routing_weights_f32", &kernels::ROUTING_WEIGHTS)?;
    let (ss, sl) = scores.storage_and_layout();
    let Storage::Cuda(s) = &*ss else {
        unreachable!()
    };
    let sv = s.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
    let (is, il) = idx.storage_and_layout();
    let Storage::Cuda(i) = &*is else {
        unreachable!()
    };
    let CudaStorageSlice::U32(ids) = &i.slice else {
        return Ok(None);
    };
    let iw = ids.slice(il.start_offset()..);
    let mut out = unsafe { dev.alloc::<f32>(n_tokens * k)? };
    // The gather of the routing weights used to obtain a device pointer for
    // `idx` (a stream sync); this launch needs none.
    let scale_f = if scale != 0.0 && scale != 1.0 { scale as f32 } else { 1.0f32 };
    let norm_u: u32 = norm.into();
    let cfg = LaunchConfig {
        grid_dim: (n_tokens as u32, 1, 1),
        block_dim: (reduce_block(k), 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&sv)
        .arg(&iw)
        .arg(&mut out)
        .arg(&n_expert)
        .arg(&k)
        .arg(&norm_u)
        .arg(&scale_f);
    // SAFETY: one block per token; sizes and dtypes checked above.
    unsafe { args.launch(cfg) }.w()?;
    let dev = scores.device().as_cuda_device()?;
    Ok(Some(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        candle_core::Shape::from((n_tokens, k)),
        BackpropOp::none(),
        false,
    )))
}
