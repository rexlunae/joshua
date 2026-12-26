//! Shared CUDA kernel launchers and sibling-projection helpers reused across
//! quantized model loaders (`quantized_qwen`, `quantized_deepseek2`,
//! `quantized_deepseek4`, `quantized_nemotron`) and `moe` without duplicating
//! kernel glue.
//!
//! Every helper returns `Ok(None)` when inputs are ineligible (non-CUDA,
//! mismatched devices/dtypes/shapes, non-contiguous, or unsupported quant
//! layout) so callers fall back cleanly to their standard tensor path.

use candle_core::cuda_backend::cudarc::driver::{CudaView, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::{kernels, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::quantized::{fast_mmq, fast_mmvq, QMatMul, QStorage};
use candle_core::{CudaStorage, DType, Layout, Result, Shape, Storage, Tensor, D};
use candle_transformers::quantized_nn::RmsNorm;

fn f32_view<'a>(storage: &'a Storage, layout: &Layout) -> Result<CudaView<'a, f32>> {
    let Storage::Cuda(s) = storage else {
        candle_core::bail!("expected CUDA f32 storage");
    };
    Ok(s.as_cuda_slice::<f32>()?.slice(layout.start_offset()..))
}

/// Fused vectorized dense SwiGLU: `out[i] = silu(gate[i]) * up[i]` in a single
/// CUDA launch (`swiglu.cu::swiglu_f32`).
///
/// Matches Candle's CUDA `silu_fwd * up` bitwise. Returns `Ok(None)` for
/// non-CUDA, mismatched, non-F32, non-contiguous, or empty tensors so callers
/// fall back cleanly.
pub(crate) fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    if !gate.device().is_cuda()
        || !up.device().same_device(gate.device())
        || gate.dtype() != DType::F32
        || up.dtype() != DType::F32
        || !gate.is_contiguous()
        || !up.is_contiguous()
        || gate.dims() != up.dims()
    {
        return Ok(None);
    }
    let n = gate.elem_count();
    if n == 0 {
        return Ok(None);
    }
    let dev = gate.device().as_cuda_device()?;
    let func = dev.get_or_load_func("swiglu_f32", &kernels::SWIGLU)?;
    let (gs, gl) = gate.storage_and_layout();
    let (us, ul) = up.storage_and_layout();
    let gv = f32_view(&gs, &gl)?;
    let uv = f32_view(&us, &ul)?;
    // SAFETY: kernel writes every element in 0..n before return.
    let mut out = unsafe { dev.alloc::<f32>(n)? };
    const BLOCK: u32 = 256;
    let vec_elems = n.div_ceil(4);
    let grid = u32::try_from(vec_elems.div_ceil(BLOCK as usize)).map_err(candle_core::Error::wrap)?;
    let cfg = LaunchConfig {
        grid_dim: (grid.max(1), 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&gv).arg(&uv).arg(&mut out).arg(&n);
    // SAFETY: equal lengths, same CUDA device, contiguous F32 checked above;
    // inputs stay live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    Ok(Some(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        gate.shape().clone(),
        BackpropOp::none(),
        false,
    )))
}

/// Fused `out_sum = x + h`, `out_norm = rms_norm(out_sum, norm.weight(), norm.eps())`
/// in a single CUDA launch (`mlp_ops.cu::residual_add_rms_norm_f32`).
///
/// Returns `Ok(None)` when ineligible so callers fall back cleanly.
pub(crate) fn residual_add_rms_norm(
    x: &Tensor,
    h: &Tensor,
    norm: &RmsNorm,
) -> Result<Option<(Tensor, Tensor)>> {
    let w = norm.weight();
    if !x.device().is_cuda()
        || !h.device().same_device(x.device())
        || !w.device().same_device(x.device())
        || x.dtype() != DType::F32
        || h.dtype() != DType::F32
        || w.dtype() != DType::F32
        || !x.is_contiguous()
        || !h.is_contiguous()
        || !w.is_contiguous()
        || x.dims() != h.dims()
    {
        return Ok(None);
    }
    let Some(&ncols) = x.dims().last() else {
        return Ok(None);
    };
    let n = x.elem_count();
    if n == 0 || ncols == 0 || w.dims() != [ncols] {
        return Ok(None);
    }
    let rows = n / ncols;
    let Ok(grid_x) = u32::try_from(rows) else {
        return Ok(None);
    };
    let dev = x.device().as_cuda_device()?;
    let func = dev.get_or_load_func("residual_add_rms_norm_f32", &kernels::MLP_OPS)?;
    let (xs, xl) = x.storage_and_layout();
    let (hs, hl) = h.storage_and_layout();
    let (ws, wl) = w.storage_and_layout();
    let xv = f32_view(&xs, &xl)?;
    let hv = f32_view(&hs, &hl)?;
    let wv = f32_view(&ws, &wl)?;
    // SAFETY: kernel writes every element in 0..n of both outputs before return.
    let mut out_sum = unsafe { dev.alloc::<f32>(n)? };
    let mut out_norm = unsafe { dev.alloc::<f32>(n)? };
    let eps = norm.eps() as f32;
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&xv)
        .arg(&hv)
        .arg(&wv)
        .arg(&mut out_sum)
        .arg(&mut out_norm)
        .arg(&rows)
        .arg(&ncols)
        .arg(&eps);
    // SAFETY: shapes, dtypes, and capacities validated above; inputs live
    // through the launch.
    unsafe { args.launch(cfg) }.w()?;
    let shape = x.shape().clone();
    Ok(Some((
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out_sum, dev.clone())),
            shape.clone(),
            BackpropOp::none(),
            false,
        ),
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out_norm, dev.clone())),
            shape,
            BackpropOp::none(),
            false,
        ),
    )))
}

/// Fused `y[r, j] = out[r, j] * sigmoid(logit[r])` for `out: [rows, n]` and
/// `logit: [rows]` (`[rows, 1]` flattened) in one CUDA launch
/// (`mlp_ops.cu::mul_sigmoid_f32`).
///
/// Returns `Ok(None)` when ineligible so callers fall back cleanly.
pub(crate) fn mul_sigmoid(out: &Tensor, logit: &Tensor) -> Result<Option<Tensor>> {
    if !out.device().is_cuda()
        || !logit.device().same_device(out.device())
        || out.dtype() != DType::F32
        || logit.dtype() != DType::F32
        || !out.is_contiguous()
        || !logit.is_contiguous()
    {
        return Ok(None);
    }
    let n = out.dim(D::Minus1)?;
    let rows = out.elem_count() / n.max(1);
    if rows == 0 || n == 0 || logit.elem_count() != rows {
        return Ok(None);
    }
    let dev = out.device().as_cuda_device()?;
    let func = dev.get_or_load_func("mul_sigmoid_f32", &kernels::MLP_OPS)?;
    let (os, ol) = out.storage_and_layout();
    let (gs, gl) = logit.storage_and_layout();
    let ov = f32_view(&os, &ol)?;
    let gv = f32_view(&gs, &gl)?;
    // SAFETY: kernel writes every element in 0..rows*n before return.
    let mut y = unsafe { dev.alloc::<f32>(rows * n)? };
    let cfg = LaunchConfig::for_num_elems((rows * n) as u32);
    let mut args = func.builder();
    args.arg(&ov).arg(&gv).arg(&mut y).arg(&n).arg(&rows);
    // SAFETY: element counts, device, dtype, and contiguity validated above.
    unsafe { args.launch(cfg) }.w()?;
    Ok(Some(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(y, dev.clone())),
        out.shape().clone(),
        BackpropOp::none(),
        false,
    )))
}

/// Run `N` sibling quantized projections (`Q/K/V`, `gate/up`, `q_a/wkv`, etc.)
/// on a shared activation while quantizing `xs` once on CUDA:
/// - Batch 1..=8 (`fast_mmvq`): quantizes to `Q8_1` once and dispatches fused
///   2-/3-output sibling kernels when dtypes match (with clean per-weight
///   fallback when dtypes differ).
/// - Batch > 8 (`fast_mmq`): quantizes to `Q8_1_mmq` once per distinct
///   `DsLayout` (casting non-F32 input to F32 once when layouts are mixed).
///
/// Returns `Ok(None)` when ineligible (non-CUDA, non-contiguous, non-`QTensor`,
/// mismatched device/width, or unsupported quant dtype) so callers fall back
/// cleanly to per-weight `QMatMul::forward`.
pub(crate) fn shared_mmvq_qmatmuls<const N: usize>(
    xs: &Tensor,
    weights: [&QMatMul; N],
) -> Result<Option<[Tensor; N]>> {
    if !xs.device().is_cuda() || !xs.is_contiguous() {
        return Ok(None);
    }
    let k = match xs.dims().last() {
        Some(&k) if k > 0 => k,
        _ => return Ok(None),
    };
    let mut qtensors = [const { None::<&candle_core::quantized::QTensor> }; N];
    for (i, w) in weights.iter().enumerate() {
        let QMatMul::QTensor(q) = w else {
            return Ok(None);
        };
        let QStorage::Cuda(_) = q.storage() else {
            return Ok(None);
        };
        let Ok((_, ncols)) = q.shape().dims2() else {
            return Ok(None);
        };
        if ncols != k || !q.device().same_device(xs.device()) {
            return Ok(None);
        }
        qtensors[i] = Some(q.as_ref());
    }
    let dev = xs.device().as_cuda_device()?;
    let (s, l) = xs.storage_and_layout();
    let Storage::Cuda(xs_cuda) = &*s else {
        return Ok(None);
    };

    // Small-batch path: fast_mmvq (fused 2-/3-output sibling launch when dtypes match).
    let mmvq_supported = qtensors.iter().all(|q| {
        matches!(q.expect("checked").storage(), QStorage::Cuda(qs) if fast_mmvq::supports_qstorage(qs))
    });
    if mmvq_supported {
        if let Some(preq) = fast_mmvq::quantize_input_q8_1(dev, xs_cuda, l)? {
            let mut outs: [Option<(CudaStorage, Shape)>; N] = [const { None }; N];
            let qs_at = |idx: usize| -> (&candle_core::quantized::cuda::QCudaStorage, &Shape) {
                let q = qtensors[idx].expect("checked above");
                let QStorage::Cuda(qs) = q.storage() else {
                    unreachable!()
                };
                (qs, q.shape())
            };
            let mut done = false;
            if N == 3 {
                let (q0, s0) = qs_at(0);
                let (q1, s1) = qs_at(1);
                let (q2, s2) = qs_at(2);
                if let Some([o0, o1, o2]) = preq.fwd_fused3(q0, s0, q1, s1, q2, s2)? {
                    outs[0] = Some(o0);
                    outs[1] = Some(o1);
                    outs[2] = Some(o2);
                    done = true;
                } else if q0.dtype() == q1.dtype() {
                    if let (Some([o0, o1]), Some(o2)) =
                        (preq.fwd_fused2(q0, s0, q1, s1)?, preq.fwd(q2, s2)?)
                    {
                        outs[0] = Some(o0);
                        outs[1] = Some(o1);
                        outs[2] = Some(o2);
                        done = true;
                    }
                } else if q1.dtype() == q2.dtype() {
                    if let (Some(o0), Some([o1, o2])) =
                        (preq.fwd(q0, s0)?, preq.fwd_fused2(q1, s1, q2, s2)?)
                    {
                        outs[0] = Some(o0);
                        outs[1] = Some(o1);
                        outs[2] = Some(o2);
                        done = true;
                    }
                } else if q0.dtype() == q2.dtype() {
                    if let (Some([o0, o2]), Some(o1)) =
                        (preq.fwd_fused2(q0, s0, q2, s2)?, preq.fwd(q1, s1)?)
                    {
                        outs[0] = Some(o0);
                        outs[1] = Some(o1);
                        outs[2] = Some(o2);
                        done = true;
                    }
                }
            } else if N == 2 {
                let (q0, s0) = qs_at(0);
                let (q1, s1) = qs_at(1);
                if let Some([o0, o1]) = preq.fwd_fused2(q0, s0, q1, s1)? {
                    outs[0] = Some(o0);
                    outs[1] = Some(o1);
                    done = true;
                }
            }
            if !done {
                for i in 0..N {
                    let (qs, sh) = qs_at(i);
                    let Some(res) = preq.fwd(qs, sh)? else {
                        return Ok(None);
                    };
                    outs[i] = Some(res);
                }
            }
            // Release the MMVQ workspace mutex before wrapping or running LoRA/bias ops.
            drop(preq);
            drop(s);
            let res = outs.map(|entry| {
                let (st, sh) = entry.expect("populated above");
                Tensor::from_storage(Storage::Cuda(st), sh, BackpropOp::none(), false)
            });
            return Ok(Some(res));
        }
    }

    // Prefill path (batch > 8): fast_mmq with shared PreQuantizedQ8_1Mmq.
    let mut layouts = [None::<fast_mmq::DsLayout>; N];
    for i in 0..N {
        let q = qtensors[i].expect("checked above");
        let QStorage::Cuda(qs) = q.storage() else {
            unreachable!()
        };
        if !fast_mmq::supports_qstorage(qs) {
            return Ok(None);
        }
        let Some(dl) = fast_mmq::ds_layout_for(qs.dtype()) else {
            return Ok(None);
        };
        layouts[i] = Some(dl);
    }
    let first_layout = layouts[0].expect("N > 0");
    if layouts.iter().all(|&dl| dl == Some(first_layout)) {
        let Some(preq) = fast_mmq::quantize_input_q8_1_mmq(dev, xs_cuda, l, first_layout)? else {
            return Ok(None);
        };
        let mut outs: [Option<(CudaStorage, Shape)>; N] = [const { None }; N];
        for i in 0..N {
            let q = qtensors[i].expect("checked above");
            let QStorage::Cuda(qs) = q.storage() else {
                unreachable!()
            };
            let Some(res) = preq.fwd(qs, q.shape())? else {
                return Ok(None);
            };
            outs[i] = Some(res);
        }
        drop(preq);
        drop(s);
        let res = outs.map(|entry| {
            let (st, sh) = entry.expect("populated above");
            Tensor::from_storage(Storage::Cuda(st), sh, BackpropOp::none(), false)
        });
        return Ok(Some(res));
    }

    // Mixed DsLayout (e.g. Q4_K_M where Q/K are Q4_K [DS4] and V is Q6_K [D4]):
    // cast BF16/F16 -> F32 once and quantize once per distinct DsLayout.
    let orig_dtype = xs.dtype();
    if !matches!(orig_dtype, DType::BF16 | DType::F16 | DType::F32) {
        return Ok(None);
    }
    drop(s);
    let xs_f32 = if orig_dtype != DType::F32 {
        xs.to_dtype(DType::F32)?
    } else {
        xs.clone()
    };
    let (sf, lf) = xs_f32.storage_and_layout();
    let Storage::Cuda(xf_cuda) = &*sf else {
        return Ok(None);
    };
    let mut outs: [Option<(CudaStorage, Shape)>; N] = [const { None }; N];
    let mut done_mask = [false; N];
    for start in 0..N {
        if done_mask[start] {
            continue;
        }
        let dl = layouts[start].expect("checked above");
        let Some(preq) = fast_mmq::quantize_input_q8_1_mmq(dev, xf_cuda, lf, dl)? else {
            return Ok(None);
        };
        for i in start..N {
            if !done_mask[i] && layouts[i] == Some(dl) {
                let q = qtensors[i].expect("checked above");
                let QStorage::Cuda(qs) = q.storage() else {
                    unreachable!()
                };
                let Some(res) = preq.fwd(qs, q.shape())? else {
                    return Ok(None);
                };
                outs[i] = Some(res);
                done_mask[i] = true;
            }
        }
        drop(preq);
    }
    drop(sf);
    let mut tensors = outs.map(|entry| {
        let (st, sh) = entry.expect("populated above");
        Tensor::from_storage(Storage::Cuda(st), sh, BackpropOp::none(), false)
    });
    if orig_dtype != DType::F32 {
        for t in &mut tensors {
            *t = t.to_dtype(orig_dtype)?;
        }
    }
    Ok(Some(tensors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{Device, Module};

    fn cuda_dev() -> Option<Device> {
        Device::new_cuda(0).ok()
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= tol, "{label}: max_diff={max_diff} > tol={tol}");
    }

    #[test]
    fn swiglu_f32_matches_candle_and_fallbacks() -> Result<()> {
        let cpu = Device::Cpu;
        let g_cpu = Tensor::from_vec(vec![-2.0f32, 0.0, 1.5, 3.0], (1, 4), &cpu)?;
        let u_cpu = Tensor::from_vec(vec![0.5f32, -1.0, 2.0, -0.5], (1, 4), &cpu)?;
        assert!(swiglu(&g_cpu, &u_cpu)?.is_none(), "CPU must fall back");

        let Some(dev) = cuda_dev() else {
            return Ok(());
        };
        // Edge values, tails, and >BLOCK lengths (bitwise exact).
        let edges: [f32; 18] = [
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 10.0, -10.0, 25.0, -25.0, 88.0, -88.0, 100.0, -100.0,
            1e-6, -1e-6, 1e-37, -1e-37,
        ];
        for &n in &[1usize, 2, 3, 4, 7, 16, 18, 257, 1025, 4096] {
            let g_data: Vec<f32> = (0..n).map(|i| edges[i % edges.len()]).collect();
            let u_data: Vec<f32> = (0..n)
                .map(|i| edges[(i * 5 + 3) % edges.len()] * 0.75 + 0.125)
                .collect();
            let g = Tensor::from_vec(g_data, (1, n), &dev)?;
            let u = Tensor::from_vec(u_data, (1, n), &dev)?;
            let got = swiglu(&g, &u)?
                .expect("swiglu_f32 eligible")
                .to_vec2::<f32>()?;
            let want = (candle_nn::ops::silu(&g)? * &u)?.to_vec2::<f32>()?;
            assert_eq!(got[0].len(), want[0].len());
            for (i, (&a, &b)) in got[0].iter().zip(&want[0]).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "swiglu n={n} idx={i}: gpu={a} ref={b}");
            }
        }
        // Unaligned offset (narrow by 1 f32 so ptr % 16 != 0).
        let g_base = Tensor::from_vec((0..65).map(|i| i as f32 * 0.2 - 6.5).collect(), 65, &dev)?;
        let u_base = Tensor::from_vec((0..65).map(|i| i as f32 * -0.1 + 3.2).collect(), 65, &dev)?;
        let g_un = g_base.narrow(0, 1, 61)?;
        let u_un = u_base.narrow(0, 1, 61)?;
        let got = swiglu(&g_un, &u_un)?
            .expect("unaligned swiglu eligible")
            .to_vec1::<f32>()?;
        let want = (candle_nn::ops::silu(&g_un)? * &u_un)?.to_vec1::<f32>()?;
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "swiglu unaligned idx={i}: gpu={a} ref={b}");
        }
        // Non-contiguous / mismatched shape fallbacks.
        let nc = Tensor::randn(0f32, 1f32, (4, 8), &dev)?.t()?;
        let c = Tensor::randn(0f32, 1f32, (8, 4), &dev)?;
        assert!(swiglu(&nc, &c)?.is_none());
        let g_bad = Tensor::zeros((1, 4), DType::F32, &dev)?;
        let u_bad = Tensor::zeros((1, 8), DType::F32, &dev)?;
        assert!(swiglu(&g_bad, &u_bad)?.is_none());
        Ok(())
    }

    #[test]
    fn mul_sigmoid_f32_matches_candle_bitwise() -> Result<()> {
        let Some(dev) = cuda_dev() else {
            return Ok(());
        };
        for &(t, n) in &[(1usize, 512usize), (3, 512), (2, 37)] {
            let out = Tensor::randn(0f32, 1f32, (t, n), &dev)?;
            let logit = Tensor::randn(0f32, 1f32, (t, 1), &dev)?;
            let want = out.broadcast_mul(&candle_nn::ops::sigmoid(&logit)?)?;
            let got = mul_sigmoid(&out, &logit)?.expect("mul_sigmoid eligible");
            assert_eq!(
                got.flatten_all()?.to_vec1::<f32>()?,
                want.flatten_all()?.to_vec1::<f32>()?,
                "mul_sigmoid t={t} n={n}"
            );
        }
        let cpu = Tensor::zeros((1, 8), DType::F32, &Device::Cpu)?;
        let cpu_l = Tensor::zeros((1, 1), DType::F32, &Device::Cpu)?;
        assert!(mul_sigmoid(&cpu, &cpu_l)?.is_none());
        Ok(())
    }

    #[test]
    fn residual_add_rms_norm_matches_candle_and_fallbacks() -> Result<()> {
        let Some(dev) = cuda_dev() else {
            return Ok(());
        };
        for &(rows, ncols) in &[(1usize, 3usize), (1, 128), (3, 130), (2, 512), (4, 1024)] {
            let n = rows * ncols;
            let x_data: Vec<f32> = (0..n).map(|i| ((i * 19) % 89) as f32 * 0.05 - 2.2).collect();
            let h_data: Vec<f32> = (0..n).map(|i| ((i * 29) % 83) as f32 * 0.04 - 1.6).collect();
            let w_data: Vec<f32> = (0..ncols).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
            let x = Tensor::from_vec(x_data, (1, rows, ncols), &dev)?;
            let h = Tensor::from_vec(h_data, (1, rows, ncols), &dev)?;
            let w = Tensor::from_vec(w_data, ncols, &dev)?;
            let norm = RmsNorm::from_qtensor(QTensor::quantize(&w, GgmlDType::F32)?, 1e-5)?;

            let (got_sum, got_norm) = residual_add_rms_norm(&x, &h, &norm)?
                .expect("residual_add_rms_norm eligible");
            let want_sum = (&x + &h)?;
            let want_norm = norm.forward(&want_sum)?;
            assert_close(
                &got_sum.flatten_all()?.to_vec1::<f32>()?,
                &want_sum.flatten_all()?.to_vec1::<f32>()?,
                0.0,
                &format!("res_sum {rows}x{ncols}"),
            );
            assert_close(
                &got_norm.flatten_all()?.to_vec1::<f32>()?,
                &want_norm.flatten_all()?.to_vec1::<f32>()?,
                1e-5,
                &format!("res_norm {rows}x{ncols}"),
            );
        }
        Ok(())
    }

    #[test]
    fn shared_mmvq_matches_individual_forwards_and_fallbacks() -> Result<()> {
        let Some(dev) = cuda_dev() else {
            return Ok(());
        };
        let make_q = |rows: usize, cols: usize, dt: GgmlDType, seed: u32| -> Result<QMatMul> {
            let mut s = seed;
            let data: Vec<f32> = (0..rows * cols)
                .map(|_| {
                    s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    ((s >> 16) as f32 / 65535.0) - 0.5
                })
                .collect();
            let t = Tensor::from_vec(data, (rows, cols), &dev)?;
            QMatMul::from_qtensor(QTensor::quantize(&t, dt)?)
        };
        let q = make_q(128, 256, GgmlDType::Q4K, 1)?;
        let k = make_q(64, 256, GgmlDType::Q8_0, 2)?;
        let v = make_q(64, 256, GgmlDType::Q6K, 3)?;

        for &b in &[1usize, 3, 16] {
            let xs_data: Vec<f32> = (0..b * 256)
                .map(|i| ((i * 17) % 103) as f32 * 0.02 - 1.0)
                .collect();
            let xs = Tensor::from_vec(xs_data, (1, b, 256), &dev)?;
            let [gy, ky, vy] = shared_mmvq_qmatmuls(&xs, [&q, &k, &v])?
                .expect("shared_mmvq 3-way eligible");
            assert_close(
                &gy.flatten_all()?.to_vec1::<f32>()?,
                &q.forward(&xs)?.flatten_all()?.to_vec1::<f32>()?,
                1e-5,
                &format!("shared_mmvq q b={b}"),
            );
            assert_close(
                &ky.flatten_all()?.to_vec1::<f32>()?,
                &k.forward(&xs)?.flatten_all()?.to_vec1::<f32>()?,
                1e-5,
                &format!("shared_mmvq k b={b}"),
            );
            assert_close(
                &vy.flatten_all()?.to_vec1::<f32>()?,
                &v.forward(&xs)?.flatten_all()?.to_vec1::<f32>()?,
                1e-5,
                &format!("shared_mmvq v b={b}"),
            );
        }
        // Same-layout prefill fast_mmq path (Q4K + Q4K, b = 16).
        let q2 = make_q(64, 256, GgmlDType::Q4K, 4)?;
        let xs_pre = Tensor::from_vec(
            (0..16 * 256).map(|i| ((i * 13) % 97) as f32 * 0.02 - 0.9).collect(),
            (1, 16, 256),
            &dev,
        )?;
        let [p0, p1] = shared_mmvq_qmatmuls(&xs_pre, [&q, &q2])?
            .expect("shared_mmq same-layout eligible");
        assert_close(
            &p0.flatten_all()?.to_vec1::<f32>()?,
            &q.forward(&xs_pre)?.flatten_all()?.to_vec1::<f32>()?,
            1e-5,
            "shared_mmq same q0",
        );
        assert_close(
            &p1.flatten_all()?.to_vec1::<f32>()?,
            &q2.forward(&xs_pre)?.flatten_all()?.to_vec1::<f32>()?,
            1e-5,
            "shared_mmq same q1",
        );
        // Dense tensor weight, non-contiguous input, and CPU input fall back cleanly.
        let dense = QMatMul::Tensor(Tensor::zeros((64, 256), DType::F32, &dev)?);
        let xs = Tensor::zeros((1, 1, 256), DType::F32, &dev)?;
        assert!(shared_mmvq_qmatmuls(&xs, [&q, &dense])?.is_none());
        let xs_nc = Tensor::zeros((256, 2), DType::F32, &dev)?.t()?;
        assert!(shared_mmvq_qmatmuls(&xs_nc, [&q, &k])?.is_none());
        let xs_cpu = Tensor::zeros((1, 1, 256), DType::F32, &Device::Cpu)?;
        assert!(shared_mmvq_qmatmuls(&xs_cpu, [&q, &k])?.is_none());
        Ok(())
    }
}
