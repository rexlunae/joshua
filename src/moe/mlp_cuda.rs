//! Fused CUDA elementwise ops for the SwiGLU MLP and the shared expert
//! (see `mlp_ops.cu`).

use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::{kernels, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::{CudaStorage, DType, Result, Storage, Tensor};

fn view<'a>(storage: &'a Storage, layout: &candle_core::Layout) -> Result<CudaView<'a, f32>> {
    let Storage::Cuda(s) = storage else {
        candle_core::bail!("expected CUDA f32 storage");
    };
    Ok(s.as_cuda_slice::<f32>()?.slice(layout.start_offset()..))
}

fn wrap(buf: CudaSlice<f32>, shape: candle_core::Shape, dev: &Tensor) -> Result<Tensor> {
    let dev = dev.device().as_cuda_device()?;
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(buf, dev.clone())),
        shape,
        BackpropOp::none(),
        false,
    ))
}

fn ready(t: &Tensor) -> bool {
    t.device().is_cuda() && t.dtype() == DType::F32 && t.is_contiguous()
}

/// `act[i] = silu(gate[i]) * up[i]` in one kernel when `gate` and `up` are
/// contiguous CUDA f32 tensors of the same shape; `None` otherwise.
pub(super) fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    if !ready(gate) || !ready(up) || gate.dims() != up.dims() {
        return Ok(None);
    }
    let n = gate.elem_count();
    let dev = gate.device().as_cuda_device()?;
    let func = dev.get_or_load_func("silu_mul_f32", &kernels::MLP_OPS)?;
    let (gs, gl) = gate.storage_and_layout();
    let (us, ul) = up.storage_and_layout();
    let gv = view(&gs, &gl)?;
    let uv = view(&us, &ul)?;
    let mut out = unsafe { dev.alloc::<f32>(n)? };
    let cfg = LaunchConfig::for_num_elems(n as u32);
    let mut args = func.builder();
    args.arg(&gv).arg(&uv).arg(&mut out).arg(&n);
    // SAFETY: equal element counts checked above; inputs stay live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    Ok(Some(wrap(out, gate.shape().clone(), gate)?))
}

/// `y[r, j] = out[r, j] * sigmoid(logit[r])` for `out: [rows, n]` and
/// `logit: [rows]` (`[rows, 1]` flattened) in one kernel when both are
/// contiguous CUDA f32; `None` otherwise.
pub(super) fn mul_sigmoid(out: &Tensor, logit: &Tensor) -> Result<Option<Tensor>> {
    if !ready(out) || !ready(logit) {
        return Ok(None);
    }
    let n = out.dim(candle_core::D::Minus1)?;
    let rows = out.elem_count() / n.max(1);
    if rows == 0 || n == 0 || logit.elem_count() != rows {
        return Ok(None);
    }
    let dev = out.device().as_cuda_device()?;
    let func = dev.get_or_load_func("mul_sigmoid_f32", &kernels::MLP_OPS)?;
    let (os, ol) = out.storage_and_layout();
    let (gs, gl) = logit.storage_and_layout();
    let ov = view(&os, &ol)?;
    let gv = view(&gs, &gl)?;
    let mut y = unsafe { dev.alloc::<f32>(rows * n)? };
    let cfg = LaunchConfig::for_num_elems((rows * n) as u32);
    let mut args = func.builder();
    args.arg(&ov).arg(&gv).arg(&mut y).arg(&n).arg(&rows);
    // SAFETY: element counts checked above; inputs stay live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    Ok(Some(wrap(y, out.shape().clone(), out)?))
}
