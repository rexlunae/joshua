#[cfg(feature = "metal")]
use candle_core::{bail, DType, Result, Storage, Tensor};

use crate::kv_compress::q8_blocks;
#[cfg(feature = "metal")]
use crate::kv_compress::KvCacheType;
#[cfg(feature = "metal")]
use super::kv_cache::{KvCache, SeqKvCache};
#[cfg(feature = "metal")]
use super::rope::{Rope, RopeStyle};
#[cfg(feature = "metal")]
use super::cpu::cached_attention_gemm;
#[cfg(feature = "metal")]
use super::{ensure_decode_qk_fused_cache, qk_norm_rope_inputs_eligible_on};

/// Metal SDPA decode (`sdpa_vector` / `sdpa_vector_q8`) supported head dims.
#[cfg_attr(not(any(feature = "metal", test)), allow(dead_code))]
pub(crate) fn metal_sdpa_decode_head_dim_supported(d: usize) -> bool {
    matches!(d, 32 | 64 | 96 | 128 | 256)
}

/// Metal SDPA prefill (`steel_attention` / `sdpa_prefill_q8`) supported head dims.
#[cfg_attr(not(any(feature = "metal", test)), allow(dead_code))]
pub(crate) fn metal_sdpa_prefill_head_dim_supported(d: usize) -> bool {
    matches!(d, 32 | 64 | 72 | 80 | 96 | 128 | 256)
}

/// Threadgroup memory bytes required by Metal `sdpa_prefill_q8` (`BK = 32`)
/// for head dim `d`, guaranteed `<= 32_768` for every supported prefill dim.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn metal_sdpa_prefill_q8_smem_bytes(d: usize) -> usize {
    const BK: usize = 32;
    let nb = q8_blocks(d);
    2 * (BK * d + BK * nb * 4)
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_metal_sdpa_q8(
    q: &Tensor,
    k_buf: &Tensor,
    k_scale: &Tensor,
    v_buf: &Tensor,
    v_scale: &Tensor,
    b: usize,
    n_head: usize,
    seq_len: usize,
    seq_total: usize,
    dv: usize,
    scale: f32,
    do_causal: bool,
) -> Result<Tensor> {
    use candle_core::metal_backend::MetalStorage;
    use candle_core::op::BackpropOp;

    let dev = q.device().as_metal_device()?;
    let q_c = q.contiguous()?;
    let k_view = k_buf.narrow(2, 0, seq_total)?;
    let ks_view = k_scale.narrow(2, 0, seq_total)?;
    let v_view = v_buf.narrow(2, 0, seq_total)?;
    let vs_view = v_scale.narrow(2, 0, seq_total)?;

    let out_elems = b * seq_len * n_head * dv;
    let out_buf = dev
        .new_buffer_builder()
        .with_size_for(out_elems, DType::F32)
        .with_label("metal_sdpa_q8_out")
        .build()?;

    if seq_len == 1 {
        const TWO_PASS_K_THRESHOLD: usize = 1024;
        if seq_total >= TWO_PASS_K_THRESHOLD {
            let bh = b * n_head;
            let blocks = candle_metal_kernels::SDPA_2PASS_BLOCKS;
            let intermediate = dev
                .new_buffer_builder()
                .with_size_for(bh * blocks * dv, DType::F32)
                .with_label("metal_sdpa_q8_2pass_inter")
                .build()?;
            let sums = dev
                .new_buffer_builder()
                .with_size_for(bh * blocks, DType::F32)
                .with_label("metal_sdpa_q8_2pass_sums")
                .build()?;
            let maxs = dev
                .new_buffer_builder()
                .with_size_for(bh * blocks, DType::F32)
                .with_label("metal_sdpa_q8_2pass_maxs")
                .build()?;
            let (qs, ql) = q_c.storage_and_layout();
            let (ks, kl) = k_view.storage_and_layout();
            let (kss, ksl) = ks_view.storage_and_layout();
            let (vs, vl) = v_view.storage_and_layout();
            let (vss, vsl) = vs_view.storage_and_layout();
            let (
                Storage::Metal(qs),
                Storage::Metal(ks),
                Storage::Metal(kss),
                Storage::Metal(vs),
                Storage::Metal(vss),
            ) = (&*qs, &*ks, &*kss, &*vs, &*vss)
            else {
                bail!("expected Metal storage for sdpa_vector_2pass_q8");
            };
            let encoder = dev.command_encoder()?;
            candle_metal_kernels::call_sdpa_vector_2pass_q8(
                dev.metal_device(),
                &encoder,
                dev.kernels(),
                ql.start_offset() * DType::F32.size_in_bytes(),
                ql.dims(),
                qs.buffer(),
                kl.start_offset() * DType::U8.size_in_bytes(),
                kl.dims(),
                kl.stride(),
                ks.buffer(),
                ksl.start_offset() * DType::F32.size_in_bytes(),
                ksl.stride(),
                kss.buffer(),
                vl.start_offset() * DType::U8.size_in_bytes(),
                vl.stride(),
                vs.buffer(),
                vsl.start_offset() * DType::F32.size_in_bytes(),
                vsl.stride(),
                vss.buffer(),
                &out_buf,
                &intermediate,
                &sums,
                &maxs,
                scale,
                1.0,
            )
            .map_err(candle_core::Error::wrap)?;
        } else {
            let (qs, ql) = q_c.storage_and_layout();
            let (ks, kl) = k_view.storage_and_layout();
            let (kss, ksl) = ks_view.storage_and_layout();
            let (vs, vl) = v_view.storage_and_layout();
            let (vss, vsl) = vs_view.storage_and_layout();
            let (
                Storage::Metal(qs),
                Storage::Metal(ks),
                Storage::Metal(kss),
                Storage::Metal(vs),
                Storage::Metal(vss),
            ) = (&*qs, &*ks, &*kss, &*vs, &*vss)
            else {
                bail!("expected Metal storage for sdpa_vector_q8");
            };
            let encoder = dev.command_encoder()?;
            candle_metal_kernels::call_sdpa_vector_q8(
                dev.metal_device(),
                &encoder,
                dev.kernels(),
                ql.start_offset() * DType::F32.size_in_bytes(),
                ql.dims(),
                qs.buffer(),
                kl.start_offset() * DType::U8.size_in_bytes(),
                kl.dims(),
                kl.stride(),
                ks.buffer(),
                ksl.start_offset() * DType::F32.size_in_bytes(),
                ksl.stride(),
                kss.buffer(),
                vl.start_offset() * DType::U8.size_in_bytes(),
                vl.stride(),
                vs.buffer(),
                vsl.start_offset() * DType::F32.size_in_bytes(),
                vsl.stride(),
                vss.buffer(),
                &out_buf,
                scale,
                1.0,
            )
            .map_err(candle_core::Error::wrap)?;
        }
    } else {
        // Write directly in `[b, seq_len, n_head * dv]` layout (zero transpose copy).
        let o_strides = [seq_len * n_head * dv, dv, n_head * dv];
        let (qs, ql) = q_c.storage_and_layout();
        let (ks, kl) = k_view.storage_and_layout();
        let (kss, ksl) = ks_view.storage_and_layout();
        let (vs, vl) = v_view.storage_and_layout();
        let (vss, vsl) = vs_view.storage_and_layout();
        let (
            Storage::Metal(qs),
            Storage::Metal(ks),
            Storage::Metal(kss),
            Storage::Metal(vs),
            Storage::Metal(vss),
        ) = (&*qs, &*ks, &*kss, &*vs, &*vss)
        else {
            bail!("expected Metal storage for sdpa_prefill_q8");
        };
        let encoder = dev.command_encoder()?;
        candle_metal_kernels::call_sdpa_prefill_q8(
            dev.metal_device(),
            &encoder,
            dev.kernels(),
            ql.start_offset() * DType::F32.size_in_bytes(),
            ql.dims(),
            ql.stride(),
            qs.buffer(),
            kl.start_offset() * DType::U8.size_in_bytes(),
            kl.dims(),
            kl.stride(),
            ks.buffer(),
            ksl.start_offset() * DType::F32.size_in_bytes(),
            ksl.stride(),
            kss.buffer(),
            vl.start_offset() * DType::U8.size_in_bytes(),
            vl.stride(),
            vs.buffer(),
            vsl.start_offset() * DType::F32.size_in_bytes(),
            vsl.stride(),
            vss.buffer(),
            &out_buf,
            &o_strides,
            scale,
            do_causal,
        )
        .map_err(candle_core::Error::wrap)?;
    }

    Ok(Tensor::from_storage(
        Storage::Metal(MetalStorage::new(out_buf, dev.clone(), out_elems, DType::F32)),
        candle_core::Shape::from((b, seq_len, n_head * dv)),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_metal_sdpa(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    b: usize,
    n_head: usize,
    seq_len: usize,
    seq_total: usize,
    dv: usize,
    scale: f32,
    do_causal: bool,
) -> Result<Tensor> {
    let q_dtype = q.dtype();
    let kv_dtype = k_buf.dtype();
    let k_view = k_buf.narrow(2, 0, seq_total)?;
    let v_view = v_buf.narrow(2, 0, seq_total)?;
    let q_in = if q_dtype != kv_dtype {
        // Cast tiny `q` to F16 so Metal SDPA runs natively against F16 KV.
        // `to_dtype` on Metal always outputs a contiguous tensor.
        q.to_dtype(kv_dtype)?
    } else {
        q.contiguous()?
    };
    let out = candle_nn::ops::sdpa(&q_in, &k_view, &v_view, None, do_causal, scale, 1.0)?;
    if seq_len == 1 {
        let out = out.reshape((b, 1, n_head * dv))?;
        if out.dtype() != q_dtype {
            out.to_dtype(q_dtype)
        } else {
            Ok(out)
        }
    } else {
        let out = out.transpose(1, 2)?;
        let out = if out.dtype() != q_dtype {
            // `to_dtype` on a strided Metal tensor runs `cast_f16_f32_strided`,
            // fusing the transpose copy and cast back to F32 into one dispatch.
            out.to_dtype(q_dtype)?
        } else {
            out.contiguous()?
        };
        out.reshape((b, seq_len, n_head * dv))
    }
}

/// Eager single-token Metal decode fast path fusing `qk_norm + rope + kv_append`
/// (supporting F32, F16, and Q8 KV caches) into 1 Metal dispatch, followed by
/// Metal SDPA decode (or GEMM fallback for non-SDPA head dims).  Returns
/// `Ok(None)` without mutating `kv_cache` when ineligible.
#[cfg(feature = "metal")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cached_attention_metal_decode_qk_fused(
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
    use candle_core::metal_backend::MetalStorage;
    use candle_core::op::BackpropOp;
    use candle_metal_kernels::BufferOffset;

    if !n_head.is_multiple_of(n_kv)
        || offset >= rope.max_seq()?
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
            q_in.device().is_metal(),
            256,
        )?
    {
        return Ok(None);
    }
    let Some(cache) =
        ensure_decode_qk_fused_cache(kv_cache, ty, q_in, k_in, v_in, offset, n_kv, hd, true)?
    else {
        return Ok(None);
    };
    let cap = cache.k.dim(2)?;
    if offset >= cap {
        return Ok(None);
    }
    let nb = q8_blocks(hd);
    let n_rot = rope.n_rot()?;
    let interleaved = rope.style == RopeStyle::Interleaved;
    let has_q_norm = q_norm.is_some();
    let has_k_norm = k_norm.is_some();
    let q_eps = q_norm.map_or(0.0f32, |(_, e)| e);
    let k_eps = k_norm.map_or(0.0f32, |(_, e)| e);

    let dev = q_in.device().as_metal_device()?;
    let q_out_elems = n_head * hd;
    let q_out_buf = dev
        .new_buffer_builder()
        .with_size_for(q_out_elems, DType::F32)
        .with_label("metal_qk_norm_rope_q_out")
        .build()?;
    {
        let (qs, ql) = q_in.storage_and_layout();
        let (ks, kl) = k_in.storage_and_layout();
        let (vs, vl) = v_in.storage_and_layout();
        let (cs, cl) = rope.cos.storage_and_layout();
        let (ss, sl) = rope.sin.storage_and_layout();
        let qn_guard = q_norm.map(|(w, _)| w.storage_and_layout());
        let kn_guard = k_norm.map(|(w, _)| w.storage_and_layout());
        let (mut kds, kdl) = cache.k.storage_mut_and_layout();
        let (mut vds, vdl) = cache.v.storage_mut_and_layout();

        let (
            Storage::Metal(qs),
            Storage::Metal(ks),
            Storage::Metal(vs),
            Storage::Metal(cs),
            Storage::Metal(ss),
            Storage::Metal(kds),
            Storage::Metal(vds),
        ) = (&*qs, &*ks, &*vs, &*cs, &*ss, &mut *kds, &mut *vds)
        else {
            return Ok(None);
        };
        let q_bo = BufferOffset {
            buffer: qs.buffer(),
            offset_in_bytes: ql.start_offset() * DType::F32.size_in_bytes(),
        };
        let k_bo = BufferOffset {
            buffer: ks.buffer(),
            offset_in_bytes: kl.start_offset() * DType::F32.size_in_bytes(),
        };
        let v_bo = BufferOffset {
            buffer: vs.buffer(),
            offset_in_bytes: vl.start_offset() * DType::F32.size_in_bytes(),
        };
        // Bind a valid live buffer when norm is absent (gated by `has_*_norm == false`).
        let qn_bo = match &qn_guard {
            Some((s, l)) => match &**s {
                Storage::Metal(ms) => BufferOffset {
                    buffer: ms.buffer(),
                    offset_in_bytes: l.start_offset() * DType::F32.size_in_bytes(),
                },
                _ => return Ok(None),
            },
            None => BufferOffset {
                buffer: qs.buffer(),
                offset_in_bytes: ql.start_offset() * DType::F32.size_in_bytes(),
            },
        };
        let kn_bo = match &kn_guard {
            Some((s, l)) => match &**s {
                Storage::Metal(ms) => BufferOffset {
                    buffer: ms.buffer(),
                    offset_in_bytes: l.start_offset() * DType::F32.size_in_bytes(),
                },
                _ => return Ok(None),
            },
            None => BufferOffset {
                buffer: ks.buffer(),
                offset_in_bytes: kl.start_offset() * DType::F32.size_in_bytes(),
            },
        };
        let cos_bo = BufferOffset {
            buffer: cs.buffer(),
            offset_in_bytes: cl.start_offset() * DType::F32.size_in_bytes(),
        };
        let sin_bo = BufferOffset {
            buffer: ss.buffer(),
            offset_in_bytes: sl.start_offset() * DType::F32.size_in_bytes(),
        };

        match cache.ty {
            KvCacheType::F32 | KvCacheType::F16 => {
                let is_f16 = cache.ty == KvCacheType::F16;
                let elem_bytes = if is_f16 {
                    DType::F16.size_in_bytes()
                } else {
                    DType::F32.size_in_bytes()
                };
                let kd_bo = BufferOffset {
                    buffer: kds.buffer(),
                    offset_in_bytes: kdl.start_offset() * elem_bytes,
                };
                let vd_bo = BufferOffset {
                    buffer: vds.buffer(),
                    offset_in_bytes: vdl.start_offset() * elem_bytes,
                };
                let encoder = dev.command_encoder()?;
                candle_metal_kernels::call_qk_norm_rope_kv_append_dense(
                    dev.metal_device(),
                    &encoder,
                    dev.kernels(),
                    is_f16,
                    q_bo,
                    k_bo,
                    v_bo,
                    qn_bo,
                    kn_bo,
                    cos_bo,
                    sin_bo,
                    &q_out_buf,
                    kd_bo,
                    vd_bo,
                    offset,
                    n_head,
                    n_kv,
                    cap,
                    hd,
                    q_head_stride,
                    n_rot,
                    interleaved,
                    has_q_norm,
                    has_k_norm,
                    q_eps,
                    k_eps,
                )
                .map_err(candle_core::Error::wrap)?;
            }
            KvCacheType::Q8 => {
                let k_sc = cache
                    .k_scale
                    .as_ref()
                    .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing k_scale".into()))?;
                let v_sc = cache
                    .v_scale
                    .as_ref()
                    .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing v_scale".into()))?;
                let (mut kss, ksl) = k_sc.storage_mut_and_layout();
                let (mut vss, vsl) = v_sc.storage_mut_and_layout();
                let (Storage::Metal(kss), Storage::Metal(vss)) = (&mut *kss, &mut *vss) else {
                    return Ok(None);
                };
                let kc_bo = BufferOffset {
                    buffer: kds.buffer(),
                    offset_in_bytes: kdl.start_offset() * DType::U8.size_in_bytes(),
                };
                let ks_bo = BufferOffset {
                    buffer: kss.buffer(),
                    offset_in_bytes: ksl.start_offset() * DType::F32.size_in_bytes(),
                };
                let vc_bo = BufferOffset {
                    buffer: vds.buffer(),
                    offset_in_bytes: vdl.start_offset() * DType::U8.size_in_bytes(),
                };
                let vs_bo = BufferOffset {
                    buffer: vss.buffer(),
                    offset_in_bytes: vsl.start_offset() * DType::F32.size_in_bytes(),
                };
                let encoder = dev.command_encoder()?;
                candle_metal_kernels::call_qk_norm_rope_kv_append_q8(
                    dev.metal_device(),
                    &encoder,
                    dev.kernels(),
                    q_bo,
                    k_bo,
                    v_bo,
                    qn_bo,
                    kn_bo,
                    cos_bo,
                    sin_bo,
                    &q_out_buf,
                    kc_bo,
                    ks_bo,
                    vc_bo,
                    vs_bo,
                    offset,
                    n_head,
                    n_kv,
                    cap,
                    hd,
                    nb,
                    q_head_stride,
                    n_rot,
                    interleaved,
                    has_q_norm,
                    has_k_norm,
                    q_eps,
                    k_eps,
                )
                .map_err(candle_core::Error::wrap)?;
            }
        }
    }

    cache.advance(1);
    let seq_total = cache.len;
    let q_roped = Tensor::from_storage(
        Storage::Metal(MetalStorage::new(
            q_out_buf,
            dev.clone(),
            q_out_elems,
            DType::F32,
        )),
        candle_core::Shape::from((1, n_head, 1, hd)),
        BackpropOp::none(),
        false,
    );

    let out = if metal_sdpa_decode_head_dim_supported(hd) {
        match cache.ty {
            KvCacheType::Q8 => {
                let k_sc = cache.k_scale.as_ref().expect("checked above");
                let v_sc = cache.v_scale.as_ref().expect("checked above");
                cached_attention_metal_sdpa_q8(
                    &q_roped,
                    &cache.k,
                    k_sc,
                    &cache.v,
                    v_sc,
                    1,
                    n_head,
                    1,
                    seq_total,
                    hd,
                    softmax_scale as f32,
                    false,
                )?
            }
            KvCacheType::F32 | KvCacheType::F16 => cached_attention_metal_sdpa(
                &q_roped,
                &cache.k,
                &cache.v,
                1,
                n_head,
                1,
                seq_total,
                hd,
                softmax_scale as f32,
                false,
            )?,
        }
    } else {
        cached_attention_gemm(cache, &q_roped, 1, n_head, n_kv, 1, hd, hd, None, softmax_scale)?
    };
    Ok(Some(out))
}


#[cfg(feature = "metal")]
impl SeqKvCache {
    #[cfg(feature = "metal")]
    pub(super) fn dequant_q8_metal(codes: &Tensor, scales: &Tensor, seq_total: usize) -> Result<Tensor> {
        use candle_core::metal_backend::MetalStorage;
        use candle_core::op::BackpropOp;
        use candle_metal_kernels::BufferOffset;

        let (b, n_kv, cap, d) = codes.dims4()?;
        let nb = q8_blocks(d);
        if scales.dims() != [b, n_kv, cap, nb] {
            bail!(
                "Q8 KV scale shape mismatch in dequant: codes={:?}, scales={:?}",
                codes.dims(),
                scales.dims()
            );
        }
        let heads = b * n_kv;
        let total = heads * seq_total * d;
        if total == 0 {
            return Tensor::zeros((b, n_kv, seq_total, d), DType::F32, codes.device());
        }
        let dev = codes.device().as_metal_device()?;
        let codes = codes.contiguous()?;
        let scales = scales.contiguous()?;
        let out_buf = dev
            .new_buffer_builder()
            .with_size_for(total, DType::F32)
            .with_label("metal_kv_dequant_q8")
            .build()?;
        {
            let (cs, cl) = codes.storage_and_layout();
            let (ss, sl) = scales.storage_and_layout();
            let (Storage::Metal(cs), Storage::Metal(ss)) = (&*cs, &*ss) else {
                bail!("expected Metal storage for kv_dequant_q8_f32");
            };
            let codes_bo = BufferOffset {
                buffer: cs.buffer(),
                offset_in_bytes: cl.start_offset() * DType::U8.size_in_bytes(),
            };
            let scales_bo = BufferOffset {
                buffer: ss.buffer(),
                offset_in_bytes: sl.start_offset() * DType::F32.size_in_bytes(),
            };
            let encoder = dev.command_encoder()?;
            candle_metal_kernels::call_kv_dequant_q8_f32(
                dev.metal_device(),
                &encoder,
                dev.kernels(),
                heads,
                cap,
                seq_total,
                d,
                nb,
                codes_bo,
                scales_bo,
                &out_buf,
            )
            .map_err(candle_core::Error::wrap)?;
        }
        Ok(Tensor::from_storage(
            Storage::Metal(MetalStorage::new(out_buf, dev.clone(), total, DType::F32)),
            candle_core::Shape::from((b, n_kv, seq_total, d)),
            BackpropOp::none(),
            false,
        ))
    }

    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_f16_metal(
        src: &Tensor,
        dst: &Tensor,
        heads: usize,
        src_seq: usize,
        dst_cap: usize,
        dst_row: usize,
        d: usize,
    ) -> Result<()> {
        use candle_metal_kernels::BufferOffset;
        let total = heads * src_seq * d;
        if total == 0 {
            return Ok(());
        }
        let dev = src.device().as_metal_device()?;
        let (ss, sl) = src.storage_and_layout();
        let (mut ds, dl) = dst.storage_mut_and_layout();
        let (Storage::Metal(ss), Storage::Metal(ds)) = (&*ss, &mut *ds) else {
            bail!("expected Metal storage for kv_append_f16");
        };
        let src_bo = BufferOffset {
            buffer: ss.buffer(),
            offset_in_bytes: sl.start_offset() * DType::F32.size_in_bytes(),
        };
        let dst_bo = BufferOffset {
            buffer: ds.buffer(),
            offset_in_bytes: dl.start_offset() * DType::F16.size_in_bytes(),
        };
        let encoder = dev.command_encoder()?;
        candle_metal_kernels::call_kv_append_f16(
            dev.metal_device(),
            &encoder,
            dev.kernels(),
            heads,
            src_seq,
            dst_cap,
            dst_row,
            d,
            src_bo,
            dst_bo,
        )
        .map_err(candle_core::Error::wrap)?;
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_q8_single_metal(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        n_kv: usize,
        cap: usize,
        dst_row: usize,
        dk: usize,
        dv: usize,
    ) -> Result<()> {
        use candle_metal_kernels::BufferOffset;
        let k_nb = q8_blocks(dk);
        let v_nb = q8_blocks(dv);
        if dst_row >= cap {
            bail!("Metal Q8 KV append row {dst_row} out of bounds for capacity {cap}");
        }
        let k_scale = self
            .k_scale
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing k_scale".into()))?;
        let v_scale = self
            .v_scale
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing v_scale".into()))?;
        if self.k.dims() != [1, n_kv, cap, dk]
            || self.v.dims() != [1, n_kv, cap, dv]
            || k_scale.dims() != [1, n_kv, cap, k_nb]
            || v_scale.dims() != [1, n_kv, cap, v_nb]
        {
            bail!(
                "Metal Q8 KV append shape mismatch: k={:?}, v={:?}, k_scale={:?}, v_scale={:?}",
                self.k.dims(),
                self.v.dims(),
                k_scale.dims(),
                v_scale.dims()
            );
        }
        let dev = k_new.device().as_metal_device()?;
        let (ks, kl) = k_new.storage_and_layout();
        let (vs, vl) = v_new.storage_and_layout();
        let (mut kcs, kcl) = self.k.storage_mut_and_layout();
        let (mut kss, ksl) = k_scale.storage_mut_and_layout();
        let (mut vcs, vcl) = self.v.storage_mut_and_layout();
        let (mut vss, vsl) = v_scale.storage_mut_and_layout();
        let (
            Storage::Metal(ks),
            Storage::Metal(vs),
            Storage::Metal(kcs),
            Storage::Metal(kss),
            Storage::Metal(vcs),
            Storage::Metal(vss),
        ) = (&*ks, &*vs, &mut *kcs, &mut *kss, &mut *vcs, &mut *vss)
        else {
            bail!("expected Metal storage for kv_append_q8");
        };
        let encoder = dev.command_encoder()?;
        candle_metal_kernels::call_kv_append_q8(
            dev.metal_device(),
            &encoder,
            dev.kernels(),
            n_kv,
            cap,
            dst_row,
            dk,
            dv,
            k_nb,
            v_nb,
            BufferOffset {
                buffer: ks.buffer(),
                offset_in_bytes: kl.start_offset() * DType::F32.size_in_bytes(),
            },
            BufferOffset {
                buffer: vs.buffer(),
                offset_in_bytes: vl.start_offset() * DType::F32.size_in_bytes(),
            },
            BufferOffset {
                buffer: kcs.buffer(),
                offset_in_bytes: kcl.start_offset() * DType::U8.size_in_bytes(),
            },
            BufferOffset {
                buffer: kss.buffer(),
                offset_in_bytes: ksl.start_offset() * DType::F32.size_in_bytes(),
            },
            BufferOffset {
                buffer: vcs.buffer(),
                offset_in_bytes: vcl.start_offset() * DType::U8.size_in_bytes(),
            },
            BufferOffset {
                buffer: vss.buffer(),
                offset_in_bytes: vsl.start_offset() * DType::F32.size_in_bytes(),
            },
        )
        .map_err(candle_core::Error::wrap)?;
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_bulk_q8_metal(
        src: &Tensor,
        dst_codes: &Tensor,
        dst_scales: &Tensor,
        heads: usize,
        src_seq: usize,
        dst_cap: usize,
        dst_row: usize,
        d: usize,
    ) -> Result<()> {
        use candle_metal_kernels::BufferOffset;
        let nb = q8_blocks(d);
        let total_blocks = heads * src_seq * nb;
        if total_blocks == 0 || d == 0 {
            return Ok(());
        }
        let (b, n_kv, cap, cd) = dst_codes.dims4()?;
        if b * n_kv != heads
            || cap != dst_cap
            || cd != d
            || !dst_row
                .checked_add(src_seq)
                .is_some_and(|end| end <= dst_cap)
            || dst_scales.dims() != [b, n_kv, dst_cap, nb]
        {
            bail!(
                "Metal Q8 KV bulk append shape mismatch: codes={:?}, scales={:?}, heads={heads}, dst_cap={dst_cap}, dst_row={dst_row}, src_seq={src_seq}, d={d}, nb={nb}",
                dst_codes.dims(),
                dst_scales.dims()
            );
        }
        let dev = src.device().as_metal_device()?;
        let (ss, sl) = src.storage_and_layout();
        let (mut dcs, dcl) = dst_codes.storage_mut_and_layout();
        let (mut dss, dsl) = dst_scales.storage_mut_and_layout();
        let (Storage::Metal(ss), Storage::Metal(dcs), Storage::Metal(dss)) =
            (&*ss, &mut *dcs, &mut *dss)
        else {
            bail!("expected Metal storage for kv_append_bulk_q8");
        };
        let encoder = dev.command_encoder()?;
        candle_metal_kernels::call_kv_append_bulk_q8(
            dev.metal_device(),
            &encoder,
            dev.kernels(),
            heads,
            src_seq,
            dst_cap,
            dst_row,
            d,
            nb,
            BufferOffset {
                buffer: ss.buffer(),
                offset_in_bytes: sl.start_offset() * DType::F32.size_in_bytes(),
            },
            BufferOffset {
                buffer: dcs.buffer(),
                offset_in_bytes: dcl.start_offset() * DType::U8.size_in_bytes(),
            },
            BufferOffset {
                buffer: dss.buffer(),
                offset_in_bytes: dsl.start_offset() * DType::F32.size_in_bytes(),
            },
        )
        .map_err(candle_core::Error::wrap)?;
        Ok(())
    }

}
