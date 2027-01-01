use candle_core::{bail, DType, Result, Storage, Tensor};

use crate::kv_compress::{q8_blocks, KvCacheType};
use super::kv_cache::{copy_rows, KvCache, SeqKvCache};
use super::rope::{Rope, RopeStyle};
use super::{ensure_decode_qk_fused_cache, qk_norm_rope_inputs_eligible_on};

#[cfg(all(feature = "vulkan", test))]
thread_local! {
    pub(super) static VULKAN_SDPA_DISPATCHES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_vulkan_decode(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    kv_scales: Option<(&Tensor, &Tensor)>,
    scratch: &mut Option<candle_core::vulkan_backend::VulkanSplitScratch>,
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Result<Tensor> {
    use candle_core::op::BackpropOp;
    let dev = q.device().as_vulkan_device()?;
    let cap = k_buf.dim(2)?;
    let v_cap = v_buf.dim(2)?;
    if v_cap != cap {
        bail!("vulkan sdpa decode: k cap ({cap}) != v cap ({v_cap})");
    }
    let q = q.contiguous()?;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_buf.storage_and_layout();
    let (vs, vl) = v_buf.storage_and_layout();
    let (Storage::Vulkan(qs), Storage::Vulkan(ks), Storage::Vulkan(vs)) = (&*qs, &*ks, &*vs) else {
        bail!("expected Vulkan storage for fused SDPA decode attention");
    };
    let out = if let Some((k_sc, v_sc)) = kv_scales {
        let k_nb = q8_blocks(dk);
        let v_nb = q8_blocks(dv);
        if k_sc.dims() != [1, n_kv, cap, k_nb] || v_sc.dims() != [1, n_kv, cap, v_nb] {
            bail!(
                "Q8 KV scale shape mismatch in vulkan sdpa decode: k_scale={:?}, v_scale={:?}",
                k_sc.dims(),
                v_sc.dims()
            );
        }
        let (kss, ksl) = k_sc.storage_and_layout();
        let (vss, vsl) = v_sc.storage_and_layout();
        let (Storage::Vulkan(kss), Storage::Vulkan(vss)) = (&*kss, &*vss) else {
            bail!("expected Vulkan scale storage for sdpa_decode_q8");
        };
        dev.sdpa_decode_q8(
            qs,
            ql.start_offset(),
            ks,
            kl.start_offset(),
            kss,
            ksl.start_offset(),
            vs,
            vl.start_offset(),
            vss,
            vsl.start_offset(),
            scratch,
            n_head,
            n_kv,
            seq_total,
            cap,
            dk,
            dv,
            k_nb,
            v_nb,
            scale,
        )?
    } else {
        dev.sdpa_decode(
            qs,
            ql.start_offset(),
            ks,
            kl.start_offset(),
            vs,
            vl.start_offset(),
            scratch,
            n_head,
            n_kv,
            seq_total,
            cap,
            dk,
            dv,
            scale,
        )?
    };
    #[cfg(test)]
    VULKAN_SDPA_DISPATCHES.with(|c| c.set(c.get() + 1));
    Ok(Tensor::from_storage(
        Storage::Vulkan(out),
        candle_core::Shape::from((1, 1, n_head * dv)),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_vulkan_prefill(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    kv_scales: Option<(&Tensor, &Tensor)>,
    b: usize,
    n_head: usize,
    n_kv: usize,
    seq_len: usize,
    seq_total: usize,
    dk: usize,
    dv: usize,
    scale: f32,
    causal: bool,
) -> Result<Tensor> {
    use candle_core::op::BackpropOp;
    let dev = q.device().as_vulkan_device()?;
    let cap = k_buf.dim(2)?;
    let v_cap = v_buf.dim(2)?;
    if v_cap != cap {
        bail!("vulkan sdpa prefill: k cap ({cap}) != v cap ({v_cap})");
    }
    let past = seq_total.saturating_sub(seq_len);
    let q = q.contiguous()?;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_buf.storage_and_layout();
    let (vs, vl) = v_buf.storage_and_layout();
    let (Storage::Vulkan(qs), Storage::Vulkan(ks), Storage::Vulkan(vs)) = (&*qs, &*ks, &*vs) else {
        bail!("expected Vulkan storage for fused SDPA prefill attention");
    };
    let out = if let Some((k_sc, v_sc)) = kv_scales {
        let k_nb = q8_blocks(dk);
        let v_nb = q8_blocks(dv);
        if k_sc.dims() != [b, n_kv, cap, k_nb] || v_sc.dims() != [b, n_kv, cap, v_nb] {
            bail!(
                "Q8 KV scale shape mismatch in vulkan sdpa prefill: k_scale={:?}, v_scale={:?}",
                k_sc.dims(),
                v_sc.dims()
            );
        }
        let (kss, ksl) = k_sc.storage_and_layout();
        let (vss, vsl) = v_sc.storage_and_layout();
        let (Storage::Vulkan(kss), Storage::Vulkan(vss)) = (&*kss, &*vss) else {
            bail!("expected Vulkan scale storage for sdpa_prefill_q8");
        };
        dev.sdpa_prefill_q8(
            qs,
            ql.start_offset(),
            ks,
            kl.start_offset(),
            kss,
            ksl.start_offset(),
            vs,
            vl.start_offset(),
            vss,
            vsl.start_offset(),
            b,
            n_head,
            n_kv,
            seq_len,
            past,
            cap,
            dk,
            dv,
            k_nb,
            v_nb,
            scale,
            causal,
        )?
    } else {
        dev.sdpa_prefill(
            qs,
            ql.start_offset(),
            ks,
            kl.start_offset(),
            vs,
            vl.start_offset(),
            b,
            n_head,
            n_kv,
            seq_len,
            past,
            cap,
            dk,
            dv,
            scale,
            causal,
        )?
    };
    #[cfg(test)]
    VULKAN_SDPA_DISPATCHES.with(|c| c.set(c.get() + 1));
    Ok(Tensor::from_storage(
        Storage::Vulkan(out),
        candle_core::Shape::from((b, seq_len, n_head * dv)),
        BackpropOp::none(),
        false,
    ))
}

/// Eager single-token Vulkan decode fast path fusing `qk_norm + rope + kv_append`
/// into 1 launch (F32 or F16 KV), followed by `sdpa_decode`. Returns `Ok(None)`
/// without mutating `kv_cache` when ineligible so callers fall back cleanly.
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cached_attention_vulkan_decode_qk_fused(
    kv_cache: &mut KvCache,
    ty: KvCacheType,
    q_in: &Tensor,
    k_in: &Tensor,
    v_in: &Tensor,
    q_norm: Option<(&Tensor, f32)>,
    k_norm: Option<(&Tensor, f32)>,
    rope: &Rope,
    offset: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    q_head_stride: usize,
    softmax_scale: f64,
) -> Result<Option<Tensor>> {
    use candle_core::op::BackpropOp;
    use candle_core::vulkan_backend::kernels::f64_rms_enabled_on;

    if !q_in.device().is_vulkan()
        || !n_head.is_multiple_of(n_kv)
        || ty == KvCacheType::Q8
        || offset >= rope.max_seq()?
        || !candle_core::vulkan_backend::sdpa_enabled()
        || !qk_norm_rope_inputs_eligible_on(
            q_in,
            k_in,
            v_in,
            q_norm,
            k_norm,
            rope,
            n_head,
            n_kv,
            hd,
            q_head_stride,
            q_in.device().is_vulkan(),
            256,
        )?
    {
        return Ok(None);
    }
    let dev = q_in.device().as_vulkan_device()?;
    // 10 shader storage buffers + 1 parameter storage buffer in `create_layouts`.
    if !dev.limits().subgroup_arithmetic
        || dev.limits().max_storage_buffers < 11
        || ((q_norm.is_some() || k_norm.is_some()) && f64_rms_enabled_on(dev))
    {
        return Ok(None);
    }
    let n_rot = rope.n_rot()?;
    let Some(cache) =
        ensure_decode_qk_fused_cache(kv_cache, ty, q_in, k_in, v_in, offset, n_kv, hd, false)?
    else {
        return Ok(None);
    };
    if cache.k.dtype() == DType::F16
        && (!cache.k.layout().start_offset().is_multiple_of(2)
            || !cache.v.layout().start_offset().is_multiple_of(2))
    {
        return Ok(None);
    }
    let cap = cache.k.dim(2)?;
    let interleaved = rope.style == RopeStyle::Interleaved;

    let q_roped = {
        let (qs, ql) = q_in.storage_and_layout();
        let (ks, kl) = k_in.storage_and_layout();
        let (vs, vl) = v_in.storage_and_layout();
        let (cs, cl) = rope.cos.storage_and_layout();
        let (ss, sl) = rope.sin.storage_and_layout();
        let (mut kds, kdl) = cache.k.storage_mut_and_layout();
        let (mut vds, vdl) = cache.v.storage_mut_and_layout();
        let qn_guard = q_norm.map(|(w, e)| (w.storage_and_layout(), e));
        let kn_guard = k_norm.map(|(w, e)| (w.storage_and_layout(), e));
        let (
            Storage::Vulkan(qs),
            Storage::Vulkan(ks),
            Storage::Vulkan(vs),
            Storage::Vulkan(cs),
            Storage::Vulkan(ss),
            Storage::Vulkan(kds),
            Storage::Vulkan(vds),
        ) = (&*qs, &*ks, &*vs, &*cs, &*ss, &mut *kds, &mut *vds)
        else {
            return Ok(None);
        };
        let qn_arg = match &qn_guard {
            Some(((s, l), eps)) => match &**s {
                Storage::Vulkan(ws) => Some((ws, l.start_offset(), *eps)),
                _ => return Ok(None),
            },
            None => None,
        };
        let kn_arg = match &kn_guard {
            Some(((s, l), eps)) => match &**s {
                Storage::Vulkan(ws) => Some((ws, l.start_offset(), *eps)),
                _ => return Ok(None),
            },
            None => None,
        };
        let out = dev.qk_norm_rope_kv_append(
            qs,
            ql.start_offset(),
            ks,
            kl.start_offset(),
            vs,
            vl.start_offset(),
            qn_arg,
            kn_arg,
            cs,
            cl.start_offset(),
            ss,
            sl.start_offset(),
            kds,
            kdl.start_offset(),
            vds,
            vdl.start_offset(),
            n_head,
            n_kv,
            cap,
            offset,
            hd,
            q_head_stride,
            n_rot,
            interleaved,
        )?;
        Tensor::from_storage(
            Storage::Vulkan(out),
            candle_core::Shape::from((1, n_head, 1, hd)),
            BackpropOp::none(),
            false,
        )
    };
    cache.advance(1);
    let seq_total = cache.len;
    let out = cached_attention_vulkan_decode(
        &q_roped,
        &cache.k,
        &cache.v,
        None,
        &mut cache.vulkan_split_scratch,
        n_head,
        n_kv,
        seq_total,
        hd,
        hd,
        softmax_scale as f32,
    )?;
    Ok(Some(out))
}


impl SeqKvCache {
    #[cfg(feature = "vulkan")]
    pub(super) fn dequant_q8_vulkan(codes: &Tensor, scales: &Tensor, seq_total: usize) -> Result<Tensor> {
        use candle_core::op::BackpropOp;
        let (b, n_kv, cap, d) = codes.dims4()?;
        let nb = q8_blocks(d);
        if scales.dims() != [b, n_kv, cap, nb] {
            bail!(
                "Q8 KV scale shape mismatch in vulkan dequant: codes={:?}, scales={:?}",
                codes.dims(),
                scales.dims()
            );
        }
        let heads = b * n_kv;
        if heads * seq_total * d == 0 {
            return Tensor::zeros((b, n_kv, seq_total, d), DType::F32, codes.device());
        }
        let dev = codes.device().as_vulkan_device()?;
        let codes = codes.contiguous()?;
        let scales = scales.contiguous()?;
        let (cs, cl) = codes.storage_and_layout();
        let (ss, sl) = scales.storage_and_layout();
        let (Storage::Vulkan(cs), Storage::Vulkan(ss)) = (&*cs, &*ss) else {
            bail!("expected Vulkan storage for kv_dequant_q8_f32");
        };
        let out = dev.kv_dequant_q8_f32(
            cs,
            cl.start_offset(),
            ss,
            sl.start_offset(),
            heads,
            cap,
            seq_total,
            d,
            nb,
        )?;
        Ok(Tensor::from_storage(
            Storage::Vulkan(out),
            candle_core::Shape::from((b, n_kv, seq_total, d)),
            BackpropOp::none(),
            false,
        ))
    }

    #[cfg(feature = "vulkan")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_q8_vulkan(
        src: &Tensor,
        dst_codes: &Tensor,
        dst_scales: &Tensor,
        heads: usize,
        src_seq: usize,
        dst_cap: usize,
        dst_row: usize,
        d: usize,
    ) -> Result<()> {
        let total = heads * src_seq * d;
        if total == 0 {
            return Ok(());
        }
        let nb = q8_blocks(d);
        let dev = src.device().as_vulkan_device()?;
        let (ss, sl) = src.storage_and_layout();
        let (mut cs, cl) = dst_codes.storage_mut_and_layout();
        let (mut scs, scl) = dst_scales.storage_mut_and_layout();
        let (Storage::Vulkan(ss), Storage::Vulkan(cs), Storage::Vulkan(scs)) =
            (&*ss, &mut *cs, &mut *scs)
        else {
            bail!("expected Vulkan storage for kv_append_q8");
        };
        dev.kv_append_q8(
            ss,
            sl.start_offset(),
            cs,
            cl.start_offset(),
            scs,
            scl.start_offset(),
            heads,
            src_seq,
            dst_cap,
            dst_row,
            d,
            nb,
        )
    }

    #[cfg(feature = "vulkan")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_f16_vulkan(
        src: &Tensor,
        dst: &Tensor,
        heads: usize,
        src_seq: usize,
        dst_cap: usize,
        dst_row: usize,
        d: usize,
    ) -> Result<()> {
        let total = heads * src_seq * d;
        if total == 0 {
            return Ok(());
        }
        let dev = src.device().as_vulkan_device()?;
        let dst_off = dst.layout().start_offset();
        if d.is_multiple_of(2) && dst_off.is_multiple_of(2) {
            let (ss, sl) = src.storage_and_layout();
            let (mut ds, dl) = dst.storage_mut_and_layout();
            let (Storage::Vulkan(ss), Storage::Vulkan(ds)) = (&*ss, &mut *ds) else {
                bail!("expected Vulkan storage for kv_append_f16");
            };
            return dev.kv_append_f16(
                ss,
                sl.start_offset(),
                ds,
                dl.start_offset(),
                heads,
                src_seq,
                dst_cap,
                dst_row,
                d,
            );
        }
        // Odd head dim or odd storage offset: convert contiguous F32 -> F16 with
        // NaN-preserving ±65504 clamp, then scatter rows via `copy_rows` (which
        // safely handles shared u32 words across row boundaries).
        let f16_tmp = {
            use candle_core::op::BackpropOp;
            let (ss, sl) = src.storage_and_layout();
            let Storage::Vulkan(ss) = &*ss else {
                bail!("expected Vulkan storage for cast_f32_to_f16_clamped");
            };
            let out = dev.cast_f32_to_f16_clamped(ss, sl.start_offset(), total)?;
            Tensor::from_storage(
                Storage::Vulkan(out),
                src.shape().clone(),
                BackpropOp::none(),
                false,
            )
        };
        copy_rows(&f16_tmp, src_seq, dst, dst_cap, dst_row, src_seq)
    }

}
