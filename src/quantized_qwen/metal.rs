//! Metal fused decode & MoE execution paths for the Qwen loader.
//!
//! Covers:
//! - Indexed multi-expert GEMV (`kernel_mul_mv_id_*`) over contiguous zero-copy
//!   Metal expert stacks so all `k` routed MoE experts execute in 1 Metal
//!   dispatch per projection (reading `x` once into L2/SLC), followed by fused
//!   SwiGLU and weighted sum reduction with zero GPU->CPU synchronization.
//! - Fused Metal dense SwiGLU (`swiglu_f32`: `silu(gate) * up`).
//! - Fused Metal residual add + RMSNorm (`residual_add_rms_norm_f32`).
//!
//! Pure-Rust alignment, packing, and geometry validation helpers stay
//! unconditionally compiled so CPU unit tests on Linux exercise the exact
//! dispatch invariants even without a Metal GPU.

use candle_core::quantized::GgmlDType;

/// Output-row alignment (rows per threadgroup) required by Metal's
/// `kernel_mul_mv_id_*` kernels, or `None` when the dtype is unsupported.
///
/// Mirrors `candle_metal_kernels::mul_mv_id_align`.
#[cfg_attr(not(any(feature = "metal", test)), allow(dead_code))]
pub(super) fn mul_mv_id_row_align(dt: GgmlDType) -> Option<usize> {
    match dt {
        GgmlDType::Q4_0
        | GgmlDType::Q4_1
        | GgmlDType::Q5_0
        | GgmlDType::Q5_1
        | GgmlDType::Q8_0
        | GgmlDType::Q2K => Some(8),
        GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K => Some(4),
        GgmlDType::Q6K => Some(2),
        GgmlDType::F16 | GgmlDType::F32 => Some(1),
        GgmlDType::Q8_1 | GgmlDType::Q8K | GgmlDType::BF16 | GgmlDType::Iq2Xxs => None,
    }
}

/// Validates that a contiguous 3D expert stack `[n_experts, n, k]` with dtype
/// `dt` and per-expert byte stride `expert_stride_bytes` satisfies every
/// alignment and layout invariant of Metal `kernel_mul_mv_id_*`.
#[cfg_attr(not(any(feature = "metal", test)), allow(dead_code))]
pub(super) fn mul_mv_id_layout_supported(
    dt: GgmlDType,
    n_experts: usize,
    n: usize,
    k: usize,
    expert_stride_bytes: usize,
) -> bool {
    let Some(align) = mul_mv_id_row_align(dt) else {
        return false;
    };
    if n_experts == 0 || n == 0 || k == 0 {
        return false;
    }
    let bs = dt.block_size();
    if bs == 0 || !k.is_multiple_of(bs) || !n.is_multiple_of(align) {
        return false;
    }
    if matches!(dt, GgmlDType::F16 | GgmlDType::F32) && k >= 128 && !k.is_multiple_of(4) {
        return false;
    }
    let Some(row_bytes) = (k / bs).checked_mul(dt.type_size()) else {
        return false;
    };
    let Some(min_expert_bytes) = n.checked_mul(row_bytes) else {
        return false;
    };
    expert_stride_bytes >= min_expert_bytes
}

/// Checks whether a sequence of expert byte offsets inside a single buffer
/// forms a uniform strided stack `(base_offset, stride)` with
/// `offsets[e] == base_offset + e * stride` for every `e`.
#[cfg_attr(not(any(feature = "metal", test)), allow(dead_code))]
pub(super) fn uniform_expert_stride(
    offsets: &[usize],
    min_expert_bytes: usize,
) -> Option<(usize, usize)> {
    let &base = offsets.first()?;
    if offsets.len() == 1 {
        return Some((base, min_expert_bytes));
    }
    let stride = offsets[1].checked_sub(base)?;
    if stride < min_expert_bytes {
        return None;
    }
    for (e, &off) in offsets.iter().enumerate() {
        let expected = base.checked_add(e.checked_mul(stride)?)?;
        if off != expected {
            return None;
        }
    }
    Some((base, stride))
}

#[cfg(feature = "metal")]
mod imp {
    use super::{mul_mv_id_layout_supported, uniform_expert_stride};
    use super::super::{Mlp, Weight};
    use crate::zero_copy_metal::{ZcContext, ZcWeight};
    use candle_core::metal_backend::MetalStorage;
    use candle_core::op::BackpropOp;
    use candle_core::quantized::GgmlDType;
    use candle_core::{DType, Result, Shape, Storage, Tensor};
    use candle_metal_kernels::{
        call_moe_weighted_sum_f32, call_quantized_matmul_mv_id_zc,
        call_residual_add_rms_norm_f32, call_swiglu_f32, BufferOffset,
    };
    use std::sync::Arc;

    /// Fused Metal SwiGLU: `out[i] = silu(gate[i]) * up[i]` in a single dispatch.
    /// Returns `Ok(None)` when inputs are not eligible so callers fall back cleanly.
    pub(crate) fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
        if !gate.device().is_metal()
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
        if n == 0 || n > u32::MAX as usize {
            return Ok(None);
        }
        let dev = gate.device().as_metal_device()?;
        let out_buf = dev
            .new_buffer_builder()
            .with_size_for(n, DType::F32)
            .with_label("metal_swiglu_f32")
            .build()?;
        {
            let (gs, gl) = gate.storage_and_layout();
            let (us, ul) = up.storage_and_layout();
            let (Storage::Metal(gs), Storage::Metal(us)) = (&*gs, &*us) else {
                return Ok(None);
            };
            let g_bo = BufferOffset {
                buffer: gs.buffer(),
                offset_in_bytes: gl.start_offset() * DType::F32.size_in_bytes(),
            };
            let u_bo = BufferOffset {
                buffer: us.buffer(),
                offset_in_bytes: ul.start_offset() * DType::F32.size_in_bytes(),
            };
            let encoder = dev.command_encoder()?;
            call_swiglu_f32(
                dev.metal_device(),
                &encoder,
                dev.kernels(),
                n,
                g_bo,
                u_bo,
                &out_buf,
            )
            .map_err(candle_core::Error::wrap)?;
        }
        Ok(Some(Tensor::from_storage(
            Storage::Metal(MetalStorage::new(out_buf, dev.clone(), n, DType::F32)),
            gate.shape().clone(),
            BackpropOp::none(),
            false,
        )))
    }

    /// Fused Metal residual add + RMSNorm:
    /// `out_sum = x + h`, `out_norm = rms_norm(out_sum, norm.weight(), norm.eps())`
    /// in a single Metal dispatch.  Returns `Ok(None)` when ineligible.
    pub(crate) fn residual_add_rms_norm(
        x: &Tensor,
        h: &Tensor,
        norm: &candle_transformers::quantized_nn::RmsNorm,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let w = norm.weight();
        if !x.device().is_metal()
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
        let dev = x.device().as_metal_device()?;
        let sum_buf = dev
            .new_buffer_builder()
            .with_size_for(n, DType::F32)
            .with_label("metal_res_add_sum")
            .build()?;
        let norm_buf = dev
            .new_buffer_builder()
            .with_size_for(n, DType::F32)
            .with_label("metal_res_add_norm")
            .build()?;
        {
            let (xs, xl) = x.storage_and_layout();
            let (hs, hl) = h.storage_and_layout();
            let (ws, wl) = w.storage_and_layout();
            let (Storage::Metal(xs), Storage::Metal(hs), Storage::Metal(ws)) =
                (&*xs, &*hs, &*ws)
            else {
                return Ok(None);
            };
            let x_bo = BufferOffset {
                buffer: xs.buffer(),
                offset_in_bytes: xl.start_offset() * DType::F32.size_in_bytes(),
            };
            let h_bo = BufferOffset {
                buffer: hs.buffer(),
                offset_in_bytes: hl.start_offset() * DType::F32.size_in_bytes(),
            };
            let w_bo = BufferOffset {
                buffer: ws.buffer(),
                offset_in_bytes: wl.start_offset() * DType::F32.size_in_bytes(),
            };
            let encoder = dev.command_encoder()?;
            call_residual_add_rms_norm_f32(
                dev.metal_device(),
                &encoder,
                dev.kernels(),
                rows,
                ncols,
                norm.eps() as f32,
                x_bo,
                h_bo,
                w_bo,
                &sum_buf,
                &norm_buf,
            )
            .map_err(candle_core::Error::wrap)?;
        }
        let shape = x.shape().clone();
        Ok(Some((
            Tensor::from_storage(
                Storage::Metal(MetalStorage::new(sum_buf, dev.clone(), n, DType::F32)),
                shape.clone(),
                BackpropOp::none(),
                false,
            ),
            Tensor::from_storage(
                Storage::Metal(MetalStorage::new(norm_buf, dev.clone(), n, DType::F32)),
                shape,
                BackpropOp::none(),
                false,
            ),
        )))
    }

    /// Descriptor for one contiguous 3D expert projection (`[n_experts, n, k]`)
    /// inside a zero-copy Metal mmap chunk buffer.  Holds zero additional weight
    /// bytes beyond the already-mapped [`ZcContext`].
    struct ZcExpertStack {
        ctx: Arc<ZcContext>,
        chunk: usize,
        base_offset: usize,
        expert_stride_bytes: usize,
        dtype: GgmlDType,
        n_experts: usize,
        n: usize,
        k: usize,
    }

    impl ZcExpertStack {
        fn from_zc_slice(weights: &[&Arc<ZcWeight>]) -> Option<Self> {
            let first = weights.first()?;
            let ctx = first.ctx();
            let chunk = first.chunk();
            let dtype = first.dtype();
            let [n, k] = first.dims();
            let bs = dtype.block_size();
            if bs == 0 || !k.is_multiple_of(bs) {
                return None;
            }
            let min_expert_bytes = n.checked_mul((k / bs).checked_mul(dtype.type_size())?)?;
            let mut offsets = Vec::with_capacity(weights.len());
            for w in weights {
                if !Arc::ptr_eq(w.ctx(), ctx)
                    || w.chunk() != chunk
                    || w.dtype() != dtype
                    || w.dims() != [n, k]
                {
                    return None;
                }
                offsets.push(w.offset());
            }
            let (base_offset, expert_stride_bytes) =
                uniform_expert_stride(&offsets, min_expert_bytes)?;
            if !mul_mv_id_layout_supported(dtype, weights.len(), n, k, expert_stride_bytes) {
                return None;
            }
            Some(Self {
                ctx: ctx.clone(),
                chunk,
                base_offset,
                expert_stride_bytes,
                dtype,
                n_experts: weights.len(),
                n,
                k,
            })
        }

        fn mul_mv_id(
            &self,
            x: &Tensor,   // [batch, 1 or topk, k] f32 contiguous on Metal
            ids: &Tensor, // [batch, topk] u32 contiguous on Metal
        ) -> Result<Tensor> {
            let (batch, x_dim1, in_k) = x.dims3()?;
            let (ids_batch, topk) = ids.dims2()?;
            if batch != ids_batch || in_k != self.k || (x_dim1 != 1 && x_dim1 != topk) {
                candle_core::bail!(
                    "Metal mul_mv_id shape mismatch: stack=[{}, {}, {}], x={:?}, ids={:?}",
                    self.n_experts,
                    self.n,
                    self.k,
                    x.dims(),
                    ids.dims()
                );
            }
            let dev = self.ctx.device();
            let out_elems = batch * topk * self.n;
            let dst = dev
                .new_buffer_builder()
                .with_size_for(out_elems, DType::F32)
                .with_label("metal_moe_mul_mv_id")
                .build()?;
            {
                let (xs, xl) = x.storage_and_layout();
                let (is, il) = ids.storage_and_layout();
                let (Storage::Metal(xs), Storage::Metal(is)) = (&*xs, &*is) else {
                    candle_core::bail!("Metal mul_mv_id requires Metal input and ids");
                };
                let encoder = dev.command_encoder()?;
                call_quantized_matmul_mv_id_zc(
                    dev.metal_device(),
                    &encoder,
                    dev.kernels(),
                    self.dtype.into(),
                    (self.n_experts, self.n, self.k),
                    (batch, x_dim1, topk),
                    self.ctx.buffer(self.chunk),
                    self.base_offset,
                    self.expert_stride_bytes,
                    xs.buffer(),
                    xl.start_offset() * DType::F32.size_in_bytes(),
                    is.buffer(),
                    il.start_offset() * DType::U32.size_in_bytes(),
                    il.stride()[0] * DType::U32.size_in_bytes(),
                    &dst,
                    0,
                )
                .map_err(candle_core::Error::wrap)?;
            }
            Ok(Tensor::from_storage(
                Storage::Metal(MetalStorage::new(dst, dev.clone(), out_elems, DType::F32)),
                Shape::from((batch, topk, self.n)),
                BackpropOp::none(),
                false,
            ))
        }
    }

    /// Contiguous zero-copy Metal stacks for all three routed MoE projections
    /// (`gate`, `up`, `down`) of one MoE layer.
    pub(crate) struct MetalStackedExperts {
        gate: ZcExpertStack,
        up: ZcExpertStack,
        down: ZcExpertStack,
    }

    impl MetalStackedExperts {
        /// Inspect `experts` built by `load_moe` and construct a zero-overhead
        /// stacked descriptor when every expert's `gate`, `up`, and `down`
        /// weights are contiguous [`ZcWeight`] slices inside single chunk buffers
        /// with `kernel_mul_mv_id`-supported dtypes and shapes.
        pub(crate) fn from_experts(experts: &[Mlp]) -> Option<Self> {
            if experts.is_empty() {
                return None;
            }
            let mut gates = Vec::with_capacity(experts.len());
            let mut ups = Vec::with_capacity(experts.len());
            let mut downs = Vec::with_capacity(experts.len());
            for e in experts {
                let Some(Weight::Zc(g)) = &e.gate else {
                    return None;
                };
                let Weight::Zc(u) = &e.up else {
                    return None;
                };
                let Weight::Zc(d) = &e.down else {
                    return None;
                };
                gates.push(g);
                ups.push(u);
                downs.push(d);
            }
            let gate = ZcExpertStack::from_zc_slice(&gates)?;
            let up = ZcExpertStack::from_zc_slice(&ups)?;
            let down = ZcExpertStack::from_zc_slice(&downs)?;
            if gate.n != up.n || gate.k != up.k || down.k != gate.n || down.n != gate.k {
                return None;
            }
            Some(Self { gate, up, down })
        }

        /// Execute single-token MoE decode (`n_tokens == 1`) in 5 Metal
        /// dispatches with zero GPU->CPU synchronization:
        ///   1. `gate = mul_mv_id(gate_exps, x[1,1,h], topk_idx[1,k])`
        ///   2. `up   = mul_mv_id(up_exps,   x[1,1,h], topk_idx[1,k])`
        ///   3. `act  = swiglu(gate, up)`
        ///   4. `down = mul_mv_id(down_exps, act[1,k,inter], topk_idx[1,k])`
        ///   5. `out  = moe_weighted_sum(down, weights[1,k]) -> [1, h]`
        pub(crate) fn decode_row(
            &self,
            x2: &Tensor,
            topk_idx: &Tensor,
            weights: &Tensor,
        ) -> Result<Option<(Tensor, Vec<u32>)>> {
            if !x2.device().is_metal()
                || !topk_idx.device().same_device(x2.device())
                || !weights.device().same_device(x2.device())
                || x2.dtype() != DType::F32
                || topk_idx.dtype() != DType::U32
                || weights.dtype() != DType::F32
            {
                return Ok(None);
            }
            let (batch, h) = x2.dims2()?;
            let (ib, topk) = topk_idx.dims2()?;
            let (wb, wk) = weights.dims2()?;
            if batch != 1 || ib != 1 || wb != 1 || wk != topk || topk == 0 || h != self.gate.k {
                return Ok(None);
            }
            let x_3d = x2.contiguous()?.reshape((1, 1, h))?;
            let ids = topk_idx.contiguous()?;
            let weights = weights.contiguous()?;

            let gate_out = self.gate.mul_mv_id(&x_3d, &ids)?;
            let up_out = self.up.mul_mv_id(&x_3d, &ids)?;
            let act = match swiglu(&gate_out, &up_out)? {
                Some(a) => a,
                None => (candle_nn::ops::silu(&gate_out)? * up_out)?,
            };
            let down_out = self.down.mul_mv_id(&act, &ids)?;

            let dev = x2.device().as_metal_device()?;
            let out_elems = batch * h;
            let out_buf = dev
                .new_buffer_builder()
                .with_size_for(out_elems, DType::F32)
                .with_label("metal_moe_weighted_sum")
                .build()?;
            {
                let (ds, dl) = down_out.storage_and_layout();
                let (ws, wl) = weights.storage_and_layout();
                let (Storage::Metal(ds), Storage::Metal(ws)) = (&*ds, &*ws) else {
                    return Ok(None);
                };
                let x_bo = BufferOffset {
                    buffer: ds.buffer(),
                    offset_in_bytes: dl.start_offset() * DType::F32.size_in_bytes(),
                };
                let w_bo = BufferOffset {
                    buffer: ws.buffer(),
                    offset_in_bytes: wl.start_offset() * DType::F32.size_in_bytes(),
                };
                let encoder = dev.command_encoder()?;
                call_moe_weighted_sum_f32(
                    dev.metal_device(),
                    &encoder,
                    dev.kernels(),
                    batch,
                    topk,
                    h,
                    x_bo,
                    w_bo,
                    &out_buf,
                )
                .map_err(candle_core::Error::wrap)?;
            }
            let out = Tensor::from_storage(
                Storage::Metal(MetalStorage::new(out_buf, dev.clone(), out_elems, DType::F32)),
                Shape::from((batch, h)),
                BackpropOp::none(),
                false,
            );
            // Keep routing ids on device (zero host synchronization per layer).
            Ok(Some((out, Vec::new())))
        }
    }
}

#[cfg(feature = "metal")]
pub(super) use imp::{residual_add_rms_norm, swiglu, MetalStackedExperts};

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU reference of overflow-safe `swiglu_f32` (`silu(g) * u`).
    fn ref_swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter()
            .zip(up)
            .map(|(&g, &u)| {
                let s = if g >= 0.0 {
                    g / (1.0f32 + (-g).exp())
                } else {
                    let eg = g.exp();
                    if eg == 0.0 {
                        0.0
                    } else {
                        (g * eg) / (1.0f32 + eg)
                    }
                };
                s * u
            })
            .collect()
    }

    /// CPU reference of `moe_weighted_sum_f32`.
    fn ref_moe_weighted_sum(x: &[f32], weights: &[f32], batch: usize, topk: usize, h: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * h];
        for b in 0..batch {
            for c in 0..h {
                let mut acc = 0.0f32;
                for s in 0..topk {
                    acc += x[(b * topk + s) * h + c] * weights[b * topk + s];
                }
                out[b * h + c] = acc;
            }
        }
        out
    }

    /// CPU reference of `residual_add_rms_norm_f32`.
    fn ref_residual_add_rms_norm(
        x: &[f32],
        h: &[f32],
        alpha: &[f32],
        rows: usize,
        ncols: usize,
        eps: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut out_sum = vec![0.0f32; rows * ncols];
        let mut out_norm = vec![0.0f32; rows * ncols];
        for r in 0..rows {
            let mut sq = 0.0f32;
            for c in 0..ncols {
                let s = x[r * ncols + c] + h[r * ncols + c];
                out_sum[r * ncols + c] = s;
                sq += s * s;
            }
            let scale = 1.0f32 / (sq / ncols as f32 + eps).sqrt();
            for c in 0..ncols {
                out_norm[r * ncols + c] = out_sum[r * ncols + c] * scale * alpha[c];
            }
        }
        (out_sum, out_norm)
    }

    #[test]
    fn mul_mv_id_alignment_matches_metal_shader_geometry() {
        // N_SIMDGROUP=2, N_DST=4 -> 8 rows/tg for Q4_0..Q8_0 & Q2K
        for dt in [
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
        ] {
            assert_eq!(mul_mv_id_row_align(dt), Some(8), "{dt:?}");
        }
        // Q3K/Q5K: 2*2=4; Q4K: 1*4=4
        for dt in [GgmlDType::Q3K, GgmlDType::Q4K, GgmlDType::Q5K] {
            assert_eq!(mul_mv_id_row_align(dt), Some(4), "{dt:?}");
        }
        // Q6K: 2*1=2
        assert_eq!(mul_mv_id_row_align(GgmlDType::Q6K), Some(2));
        // F16/F32: 1 row/tg
        assert_eq!(mul_mv_id_row_align(GgmlDType::F16), Some(1));
        assert_eq!(mul_mv_id_row_align(GgmlDType::F32), Some(1));
        // Unsupported dtypes fall back cleanly
        for dt in [
            GgmlDType::Q8_1,
            GgmlDType::Q8K,
            GgmlDType::BF16,
            GgmlDType::Iq2Xxs,
        ] {
            assert_eq!(mul_mv_id_row_align(dt), None, "{dt:?}");
        }
    }

    #[test]
    fn mul_mv_id_layout_validation_accepts_valid_and_rejects_misaligned() {
        let q4k_row = (2048 / GgmlDType::Q4K.block_size()) * GgmlDType::Q4K.type_size();
        assert!(mul_mv_id_layout_supported(GgmlDType::Q4K, 128, 768, 2048, 768 * q4k_row));
        // Misaligned n for Q4K (not multiple of 4)
        assert!(!mul_mv_id_layout_supported(GgmlDType::Q4K, 128, 770, 2048, 770 * q4k_row));
        // Misaligned n for Q2K (must be multiple of 8, not 4!)
        let q2k_row = (2048 / GgmlDType::Q2K.block_size()) * GgmlDType::Q2K.type_size();
        assert!(mul_mv_id_layout_supported(GgmlDType::Q2K, 16, 768, 2048, 768 * q2k_row));
        assert!(!mul_mv_id_layout_supported(GgmlDType::Q2K, 16, 764, 2048, 764 * q2k_row));
        // Stride smaller than one expert
        assert!(!mul_mv_id_layout_supported(GgmlDType::Q4K, 16, 768, 2048, 768 * q4k_row - 1));
        // F32/F16 >= 128 requires k % 4 == 0
        assert!(mul_mv_id_layout_supported(GgmlDType::F16, 8, 64, 128, 64 * 128 * 2));
        assert!(!mul_mv_id_layout_supported(GgmlDType::F16, 8, 64, 130, 64 * 130 * 2));
        // Unsupported dtype
        assert!(!mul_mv_id_layout_supported(GgmlDType::BF16, 8, 64, 128, 64 * 128 * 2));
    }

    #[test]
    fn uniform_expert_stride_detects_contiguous_and_rejects_gaps() {
        assert_eq!(uniform_expert_stride(&[1024, 2048, 3072], 1024), Some((1024, 1024)));
        assert_eq!(uniform_expert_stride(&[512], 256), Some((512, 256)));
        assert_eq!(uniform_expert_stride(&[1024, 2048, 4096], 1024), None);
        assert_eq!(uniform_expert_stride(&[1024, 1536], 1024), None);
        assert_eq!(uniform_expert_stride(&[], 1024), None);
    }

    #[test]
    fn cpu_reference_fusions_match_candle_ops() -> candle_core::Result<()> {
        use candle_core::{Device, Module, Tensor};
        let dev = Device::Cpu;
        let gate_v: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.13).collect();
        let up_v: Vec<f32> = (0..64).map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.21).collect();
        let gate = Tensor::from_slice(&gate_v, (1, 8, 8), &dev)?;
        let up = Tensor::from_slice(&up_v, (1, 8, 8), &dev)?;
        let expected = (candle_nn::ops::silu(&gate)? * &up)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let got = ref_swiglu(&gate_v, &up_v);
        for (a, b) in expected.iter().zip(&got) {
            assert!((a - b).abs() < 1e-6, "swiglu diff: {a} vs {b}");
        }

        // Weighted sum with duplicate expert slots
        let down_v: Vec<f32> = (0..4 * 16).map(|i| (i as f32) * 0.05 - 1.2).collect();
        let w_v = vec![0.4f32, 0.25, 0.2, 0.15];
        let down = Tensor::from_slice(&down_v, (1, 4, 16), &dev)?;
        let w = Tensor::from_slice(&w_v, (1, 4, 1), &dev)?;
        let expected_sum = down.broadcast_mul(&w)?.sum(1)?.flatten_all()?.to_vec1::<f32>()?;
        let got_sum = ref_moe_weighted_sum(&down_v, &w_v, 1, 4, 16);
        for (a, b) in expected_sum.iter().zip(&got_sum) {
            assert!((a - b).abs() < 1e-6, "moe_weighted_sum diff: {a} vs {b}");
        }

        // Residual add + RMSNorm
        let x_v: Vec<f32> = (0..3 * 32).map(|i| (i as f32 - 48.0) * 0.07).collect();
        let h_v: Vec<f32> = (0..3 * 32).map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.09).collect();
        let alpha_v: Vec<f32> = (0..32).map(|i| 0.8 + (i as f32) * 0.02).collect();
        let x_t = Tensor::from_slice(&x_v, (3, 32), &dev)?;
        let h_t = Tensor::from_slice(&h_v, (3, 32), &dev)?;
        let alpha_t = Tensor::from_slice(&alpha_v, 32, &dev)?;
        let norm = candle_transformers::quantized_nn::RmsNorm::from_qtensor(
            candle_core::quantized::QTensor::quantize(&alpha_t, GgmlDType::F32)?,
            1e-5,
        )?;
        let expected_s = (&x_t + &h_t)?;
        let expected_n = norm.forward(&expected_s)?;
        let (got_s, got_n) = ref_residual_add_rms_norm(&x_v, &h_v, &alpha_v, 3, 32, 1e-5);
        for (a, b) in expected_s.flatten_all()?.to_vec1::<f32>()?.iter().zip(&got_s) {
            assert!((a - b).abs() < 1e-6, "res_sum diff: {a} vs {b}");
        }
        for (a, b) in expected_n.flatten_all()?.to_vec1::<f32>()?.iter().zip(&got_n) {
            assert!((a - b).abs() < 1e-5, "res_norm diff: {a} vs {b}");
        }
        Ok(())
    }
}
