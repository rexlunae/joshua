//! Fused Vulkan decode helpers mirroring [`super::cuda`] for `quantized_qwen`.
//!
//! Uses portable WGSL kernels in `candle_core::vulkan_backend::fusions` so they
//! run across Intel ANV, NVIDIA, AMD RADV, and llvmpipe without requiring
//! `shader_f16` or subgroup extensions.

use candle_core::op::BackpropOp;
use candle_core::vulkan_backend::kernels::f64_rms_enabled_on;
use candle_core::{DType, Result, Storage, Tensor};

/// Fused dense SwiGLU: `out[i] = silu(gate[i]) * up[i]` in a single Vulkan
/// dispatch, returning `Ok(None)` for non-Vulkan, mismatched, non-F32,
/// non-contiguous, or empty tensors so callers fall back cleanly.
pub(super) fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    if !gate.device().is_vulkan()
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
    let dev = gate.device().as_vulkan_device()?;
    let (gs, gl) = gate.storage_and_layout();
    let (us, ul) = up.storage_and_layout();
    let (Storage::Vulkan(gs), Storage::Vulkan(us)) = (&*gs, &*us) else {
        return Ok(None);
    };
    let out = dev.swiglu_f32(gs, gl.start_offset(), us, ul.start_offset(), n)?;
    Ok(Some(Tensor::from_storage(
        Storage::Vulkan(out),
        gate.shape().clone(),
        BackpropOp::none(),
        false,
    )))
}

/// Fused `out_sum = x + h`, `out_norm = rms_norm(out_sum, norm.weight(), norm.eps())`
/// in a single Vulkan dispatch. Skips when `f64_rms_enabled_on(dev)` is true
/// (e.g. B50 precise-math mode) so the F64 RMSNorm path stays intact.
pub(super) fn residual_add_rms_norm(
    x: &Tensor,
    h: &Tensor,
    norm: &candle_transformers::quantized_nn::RmsNorm,
) -> Result<Option<(Tensor, Tensor)>> {
    let w = norm.weight();
    if !x.device().is_vulkan()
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
    let dev = x.device().as_vulkan_device()?;
    if f64_rms_enabled_on(dev) {
        return Ok(None);
    }
    let rows = n / ncols;
    if rows > dev.limits().max_groups_x as usize {
        return Ok(None);
    }
    let (xs, xl) = x.storage_and_layout();
    let (hs, hl) = h.storage_and_layout();
    let (ws, wl) = w.storage_and_layout();
    let (Storage::Vulkan(xs), Storage::Vulkan(hs), Storage::Vulkan(ws)) = (&*xs, &*hs, &*ws) else {
        return Ok(None);
    };
    let (out_sum, out_norm) = dev.residual_add_rms_norm_f32(
        xs,
        xl.start_offset(),
        hs,
        hl.start_offset(),
        ws,
        wl.start_offset(),
        rows,
        ncols,
        norm.eps() as f32,
    )?;
    let shape = x.shape().clone();
    Ok(Some((
        Tensor::from_storage(
            Storage::Vulkan(out_sum),
            shape.clone(),
            BackpropOp::none(),
            false,
        ),
        Tensor::from_storage(
            Storage::Vulkan(out_norm),
            shape,
            BackpropOp::none(),
            false,
        ),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn test_dev() -> Option<Device> {
        let ordinal: usize = std::env::var("JOSHUA_TEST_VULKAN_GPU")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        match Device::new_vulkan(ordinal) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("skipping vulkan fusion test: no device {ordinal} ({e})");
                None
            }
        }
    }

    fn max_abs(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len());
        Ok(av
            .iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max))
    }

    #[test]
    fn vulkan_swiglu_f32_matches_candle_silu_mul_and_edges() -> Result<()> {
        let Some(dev) = test_dev() else {
            return Ok(());
        };
        for &n in &[1usize, 7, 63, 64, 255, 256, 257, 4096] {
            let g_vec: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17 - 10.0) * 0.5).collect();
            let u_vec: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).sin() * 2.0).collect();
            let g = Tensor::from_vec(g_vec, n, &dev)?;
            let u = Tensor::from_vec(u_vec, n, &dev)?;
            let got = swiglu(&g, &u)?.expect("vulkan swiglu fast path");
            let want = (candle_nn::ops::silu(&g)? * &u)?;
            let diff = max_abs(&got, &want)?;
            assert!(diff <= 1e-5, "n={n}: max_abs_diff={diff}");
        }
        // Extreme negative input stays finite (no exp overflow).
        let g_ext = Tensor::from_vec(vec![-100.0f32, -500.0, 0.0, 20.0], 4, &dev)?;
        let u_ext = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], 4, &dev)?;
        let got = swiglu(&g_ext, &u_ext)?.expect("vulkan swiglu extreme");
        let vals = got.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
        assert!(vals.iter().all(|v| v.is_finite()), "got non-finite: {vals:?}");
        assert!(vals[0].abs() < 1e-6 && vals[1] == 0.0 && vals[2] == 0.0);
        assert!((vals[3] - 80.0).abs() < 1e-4);

        // Non-contiguous / CPU / mismatched return Ok(None).
        let cpu = Tensor::zeros(8, DType::F32, &Device::Cpu)?;
        assert!(swiglu(&cpu, &cpu)?.is_none());
        let g = Tensor::zeros((2, 4), DType::F32, &dev)?;
        let nc = g.t()?;
        assert!(swiglu(&nc, &g)?.is_none());
        Ok(())
    }

    #[test]
    fn vulkan_residual_add_rms_norm_matches_separate() -> Result<()> {
        let Some(dev) = test_dev() else {
            return Ok(());
        };
        for &(rows, ncols) in &[(1usize, 64usize), (3, 127), (2, 256), (4, 1024)] {
            let n = rows * ncols;
            let xv: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).sin() * 1.5).collect();
            let hv: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).cos() * 0.8).collect();
            let wv: Vec<f32> = (0..ncols).map(|i| 0.5 + (i as f32) * 0.002).collect();
            let x = Tensor::from_vec(xv, (1, rows, ncols), &dev)?;
            let h = Tensor::from_vec(hv, (1, rows, ncols), &dev)?;
            let w = Tensor::from_vec(wv.clone(), ncols, &dev)?;
            let want_sum = (&x + &h)?;
            let want_norm = {
                let sq = want_sum.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
                let inv = (sq + 1e-5)?.recip()?.sqrt()?;
                want_sum.broadcast_mul(&inv)?.broadcast_mul(&w)?
            };
            let qnorm = {
                let bytes: Vec<u8> = wv.iter().flat_map(|x| x.to_le_bytes()).collect();
                let storage = candle_core::quantized::QStorage::from_data(
                    std::borrow::Cow::Owned(bytes),
                    &dev,
                    candle_core::quantized::GgmlDType::F32,
                )?;
                candle_transformers::quantized_nn::RmsNorm::from_qtensor(
                    candle_core::quantized::QTensor::new(storage, ncols)?,
                    1e-5,
                )?
            };
            let (got_sum, got_norm) =
                residual_add_rms_norm(&x, &h, &qnorm)?.expect("vulkan fused res+norm");
            let d_sum = max_abs(&got_sum, &want_sum)?;
            let d_norm = max_abs(&got_norm, &want_norm)?;
            assert!(d_sum <= 1e-6, "({rows},{ncols}): sum diff={d_sum}");
            assert!(d_norm <= 1e-5, "({rows},{ncols}): norm diff={d_norm}");
        }
        Ok(())
    }
}
