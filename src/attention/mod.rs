//! Attention building blocks shared by Joshua's native loaders: the RoPE
//! sin/cos table, GQA head repetition, and the cached scaled-dot-product
//! kernel over a per-layer KV cache.
//!
//! Every loader used to build its own rotary table from the same inverse
//! frequencies and carry its own `repeat_kv`; the differences that remain
//! (pairing style, partial rotation, M-RoPE sections, YaRN) are parameters
//! of [`Rope`].

#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
use candle_core::DType;
use candle_core::{bail, Device, Result, Tensor, D};

pub use crate::kv_compress::KvCacheType;
use crate::kv_compress::q8_blocks;

mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
mod kv_cache;
mod metal;
mod rope;
#[cfg(feature = "vulkan")]
mod vulkan;
#[cfg(test)]
mod tests;

use cpu::{
    cached_attention_cpu_decode, cached_attention_cpu_decode_qk_fused,
    cached_attention_cpu_flash_prefill, cached_attention_gemm,
};
#[cfg(feature = "cuda")]
use cuda::{
    cached_attention_cuda_decode, cached_attention_cuda_flash_prefill,
    q8_kv_scales,
};
#[cfg(feature = "cuda")]
pub(crate) use cuda::{
    cached_attention_cuda_decode_pos, cached_attention_cuda_decode_qk_fused,
    qk_norm_rope_kv_append_cuda_pos, select_gqa_decode_tile, select_gqa_pos_splits,
};
pub use kv_cache::{
    compact_copy, fork_kv, fork_kv_with_headroom, kv_bytes, rows_on, tensor_bytes, truncate_kv,
    KvCache, SeqKvCache,
};
pub(crate) use kv_cache::restore_headroom;
#[cfg(feature = "metal")]
pub(crate) use metal::{
    metal_sdpa_decode_head_dim_supported, metal_sdpa_prefill_head_dim_supported,
    metal_sdpa_prefill_q8_smem_bytes,
};
#[cfg(feature = "metal")]
use metal::{cached_attention_metal_sdpa, cached_attention_metal_sdpa_q8};
#[cfg(feature = "metal")]
pub(crate) use metal::cached_attention_metal_decode_qk_fused;
pub use rope::{inv_freq, mrope_text_mask, Rope, RopeStyle};
#[cfg(feature = "vulkan")]
use vulkan::{cached_attention_vulkan_decode, cached_attention_vulkan_prefill};
#[cfg(feature = "vulkan")]
pub(crate) use vulkan::cached_attention_vulkan_decode_qk_fused;

/// Repeat KV heads `n_rep` times along the head axis (GQA): `[b, n_kv, s, d]`
/// → `[b, n_kv * n_rep, s, d]`, query head `h` reading KV head `h / n_rep`.
pub fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b, n_kv, seq, hd) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, n_kv, n_rep, seq, hd))?
        .reshape((b, n_kv * n_rep, seq, hd))
}


/// Append this step's keys/values to `kv_cache` and attend `q` over the whole
/// cached context.
///
/// * `q`: `[b, n_head, seq, dk]`
/// * `k_new`: `[b, n_kv, seq, dk]`, `v_new`: `[b, n_kv, seq, dv]` (head
///   layout; the cache stores the same rows and attention reads them
///   through views, without copying)
///
/// `n_head` must be a multiple of `n_kv`; query head `h` reads KV head
/// `h / (n_head / n_kv)`.  Returns the attention context
/// `[b, seq, n_head * dv]`, ready for the output projection.
///
/// The cache lives head-major so an append is one contiguous run per head;
/// `q · k_cacheᵀ` reads the cached keys through a transposed view and the
/// context step reads the cached values in place (`probs · v` on the CPU,
/// `vᵀ · probsᵀ` on accelerators), strides the gemm backends take
/// A causal mask sized for the attention actually being computed.
///
/// Callers build the mask from their own notion of position, which can disagree with the KV cache
/// the layer holds: a pooled or rewound session keeps more context than the caller is prefilling.
/// A mask of the wrong width cannot be broadcast onto the scores, so rebuild it from the real
/// cache length instead of failing the whole turn (issue #264).
fn mask_for(
    mask: Option<&Tensor>,
    seq_len: usize,
    seq_total: usize,
    device: &Device,
) -> Result<Option<Tensor>> {
    let Some(m) = mask else { return Ok(None) };
    let matches = m
        .dims4()
        .map(|(_, _, s, w)| s == seq_len && w == seq_total)
        .unwrap_or(false);
    if matches {
        return Ok(Some(m.clone()));
    }
    let past = seq_total.saturating_sub(seq_len);
    tracing::warn!(
        mask_width = m.dim(3).unwrap_or(0),
        seq_len,
        seq_total,
        "attention mask does not match the KV cache; rebuilding the causal mask"
    );
    Ok(Some(crate::moe::causal_mask(seq_len, past, device)?))
}

/// directly.  Grouped query heads are folded into the row dimension of their
/// KV head instead of repeating K/V per query head.
pub fn cached_attention(
    kv_cache: &mut KvCache,
    q: &Tensor,
    k_new: Tensor,
    v_new: Tensor,
    mask: Option<&Tensor>,
    softmax_scale: f64,
) -> Result<Tensor> {
    cached_attention_typed(kv_cache, KvCacheType::F32, q, k_new, v_new, mask, softmax_scale)
}

/// Attention mask passed to [`cached_attention_with_mask`].
///
/// Signalling [`AttentionMask::Causal`] lets fused kernels evaluate the causal
/// condition `k_pos <= past + q_row` on the fly without materializing or
/// reading an `[seq_len, seq_total]` mask tensor.
pub enum AttentionMask<'a> {
    /// No mask: every cached position may be attended.
    None,
    /// Standard causal mask: query row `r` (`0..seq_len`) may attend to key
    /// positions `k <= past + r`, where `past = seq_total - seq_len`.
    Causal,
    /// Arbitrary caller-supplied additive mask tensor.
    Explicit(&'a Tensor),
}

/// [`cached_attention`] for a layer whose cache, when this call creates it,
/// stores its rows as `ty` (see [`crate::kv_compress`]; an existing cache
/// keeps the format it was built with).
pub fn cached_attention_typed(
    kv_cache: &mut KvCache,
    ty: KvCacheType,
    q: &Tensor,
    k_new: Tensor,
    v_new: Tensor,
    mask: Option<&Tensor>,
    softmax_scale: f64,
) -> Result<Tensor> {
    let attn_mask = match mask {
        Some(m) => AttentionMask::Explicit(m),
        None => AttentionMask::None,
    };
    cached_attention_with_mask(kv_cache, ty, q, k_new, v_new, attn_mask, softmax_scale)
}

/// [`cached_attention_typed`] with an explicit [`AttentionMask`] so standard
/// causal prefill can dispatch directly to fused FlashAttention kernels while
/// arbitrary masks continue through [`cached_attention_gemm`].
pub fn cached_attention_with_mask(
    kv_cache: &mut KvCache,
    ty: KvCacheType,
    q: &Tensor,
    k_new: Tensor,
    v_new: Tensor,
    mask: AttentionMask<'_>,
    softmax_scale: f64,
) -> Result<Tensor> {
    let (b, n_head, seq_len, dk) = q.dims4()?;
    let n_kv = k_new.dim(1)?;
    let dv = v_new.dim(3)?;

    if kv_cache.is_none() {
        *kv_cache = Some(SeqKvCache::new_typed(&k_new, &v_new, ty)?);
    }
    let cache = kv_cache.as_mut().expect("cache just built");
    cache.append(&k_new, &v_new)?;
    let seq_total = cache.len;
    let unmasked_decode_seq1 =
        seq_len == 1 && matches!(mask, AttentionMask::None | AttentionMask::Causal);
    let unmasked_decode = b == 1 && unmasked_decode_seq1;
    // Fast path for single-token CPU decode (`b == 1, seq_len == 1, no mask`,
    // f32 query): avoids `q.contiguous()`, two Candle `gemm` dispatches,
    // intermediate score/prob tensors, global-rayon softmax, and final
    // `permute().contiguous()`.  It also reads a compressed cache's rows in
    // place, decoding one row at a time.
    if q.device().is_cpu()
        && unmasked_decode
        && q.dtype() == candle_core::DType::F32
        && !crate::activation_trace::enabled()
    {
        if let Some(res) =
            cached_attention_cpu_decode(q, cache, n_head, n_kv, seq_total, dk, dv, softmax_scale as f32)
        {
            return res;
        }
    }
    // FlashAttention-2 tiled CPU prefill (`b == 1, seq_len > 1`, F32 queries):
    // avoids `O(seq_len * seq_total)` score/prob tensors, full compressed-cache
    // F32 expansion, global-rayon softmax, and the final permute.
    if q.device().is_cpu()
        && b == 1
        && seq_len > 1
        && q.dtype() == candle_core::DType::F32
        && !crate::activation_trace::enabled()
    {
        let offset = seq_total.saturating_sub(seq_len);
        let causal = match mask {
            AttentionMask::None => Some(false),
            AttentionMask::Causal => Some(true),
            AttentionMask::Explicit(m) => {
                (matches!(m.dims4(), Ok((1, 1, s, w)) if s == seq_len && w == seq_total)
                    && crate::moe::is_causal_mask(m, seq_len, offset))
                .then_some(true)
            }
        };
        if let Some(causal) = causal {
            if let Some(res) = cached_attention_cpu_flash_prefill(
                q,
                cache,
                n_head,
                n_kv,
                seq_len,
                seq_total,
                dk,
                dv,
                softmax_scale as f32,
                causal,
            ) {
                return res;
            }
        }
    }
    #[cfg(feature = "cuda")]
    if q.device().is_cuda()
        && b >= 1
        && b <= 65535
        && unmasked_decode_seq1
        && n_kv > 0
        && n_head > 0
        && n_head.is_multiple_of(n_kv)
        && dk > 0
        && dk <= 256
        && dv > 0
        && dv <= 256
        && q.dtype() == DType::F32
        && cache.k.is_contiguous()
        && cache.v.is_contiguous()
        && !crate::activation_trace::enabled()
    {
        if b == 1
            && cache.ty == KvCacheType::Q8
            && cache.k.dtype() == DType::U8
            && cache.v.dtype() == DType::U8
            && cache.k_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && cache.v_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
        {
            return cached_attention_cuda_decode(
                q,
                &cache.k,
                &cache.v,
                Some((cache.k_scale.as_ref().unwrap(), cache.v_scale.as_ref().unwrap())),
                &mut cache.split_scratch,
                1,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                softmax_scale as f32,
            );
        }
        if (cache.k.dtype() == DType::F32 && cache.v.dtype() == DType::F32)
            || (cache.k.dtype() == DType::F16 && cache.v.dtype() == DType::F16)
        {
            return cached_attention_cuda_decode(
                q,
                &cache.k,
                &cache.v,
                None,
                &mut cache.split_scratch,
                b,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                softmax_scale as f32,
            );
        }
    }
    #[cfg(feature = "cuda")]
    if q.device().is_cuda()
        && b == 1
        && seq_len > 1
        && n_kv > 0
        && n_head > 0
        && n_head.is_multiple_of(n_kv)
        && dk > 0
        && dk <= 256
        && dv > 0
        && dv <= 256
        && q.dtype() == DType::F32
        && cache.k.is_contiguous()
        && cache.v.is_contiguous()
        && !crate::activation_trace::enabled()
    {
        let kv_scales = q8_kv_scales(cache);
        let dense_kv = (cache.k.dtype() == DType::F32 && cache.v.dtype() == DType::F32)
            || (cache.k.dtype() == DType::F16 && cache.v.dtype() == DType::F16);
        if dense_kv || kv_scales.is_some() {
            let offset = seq_total - seq_len;
            let is_standard_causal = match mask {
                AttentionMask::Causal => true,
                AttentionMask::Explicit(m) => {
                    matches!(m.dims4(), Ok((1, 1, s, w)) if s == seq_len && w == seq_total)
                        && crate::moe::is_causal_mask(m, seq_len, offset)
                }
                AttentionMask::None => false,
            };
            if is_standard_causal {
                return cached_attention_cuda_flash_prefill(
                    q,
                    &cache.k,
                    &cache.v,
                    kv_scales,
                    n_head,
                    n_kv,
                    seq_len,
                    offset,
                    dk,
                    dv,
                    softmax_scale as f32,
                );
            }
        }
    }
    #[cfg(feature = "vulkan")]
    if q.device().is_vulkan()
        && matches!(cache.ty, KvCacheType::F32 | KvCacheType::F16 | KvCacheType::Q8)
        && n_kv > 0
        && n_head > 0
        && n_head.is_multiple_of(n_kv)
        && dk > 0
        && dk <= 256
        && dv > 0
        && dv <= 256
        && q.dtype() == DType::F32
        && cache.k.is_contiguous()
        && cache.v.is_contiguous()
        && !crate::activation_trace::enabled()
        && candle_core::vulkan_backend::sdpa_enabled()
    {
        let has_q8_scales = cache.ty == KvCacheType::Q8
            && cache.k.dtype() == DType::U8
            && cache.v.dtype() == DType::U8
            && cache.k_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && cache.v_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous());
        let dense_kv = (cache.k.dtype() == DType::F32 && cache.v.dtype() == DType::F32)
            || (cache.k.dtype() == DType::F16 && cache.v.dtype() == DType::F16);
        if dense_kv || has_q8_scales {
            let kv_scales = has_q8_scales.then(|| {
                (
                    cache.k_scale.as_ref().expect("checked"),
                    cache.v_scale.as_ref().expect("checked"),
                )
            });
    let need_bufs = if has_q8_scales {
        if unmasked_decode { 8 } else { 7 }
    } else if unmasked_decode {
        6
    } else {
        5
    };
    if unmasked_decode {
        let dev = q.device().as_vulkan_device()?;
        if dev.limits().subgroup_arithmetic
            && dev.limits().max_storage_buffers >= need_bufs
        {
            return cached_attention_vulkan_decode(
                q,
                &cache.k,
                &cache.v,
                kv_scales,
                &mut cache.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                softmax_scale as f32,
            );
        }
    } else if matches!(mask, AttentionMask::None | AttentionMask::Causal) {
        let dev = q.device().as_vulkan_device()?;
        let wg = if dv.div_ceil(32) <= 4 { 128 } else { 256 };
        if dev.limits().supports_workgroup([wg, 1, 1])
            && dev.limits().max_storage_buffers >= need_bufs
        {
            let causal = matches!(mask, AttentionMask::Causal);
            return cached_attention_vulkan_prefill(
                        q,
                        &cache.k,
                        &cache.v,
                        kv_scales,
                        b,
                        n_head,
                        n_kv,
                        seq_len,
                        seq_total,
                        dk,
                        dv,
                        softmax_scale as f32,
                        causal,
                    );
                }
            }
        }
    }
    #[cfg(feature = "metal")]
    if q.device().is_metal()
        && cache.ty == KvCacheType::Q8
        && n_kv > 0
        && n_head > 0
        && n_head.is_multiple_of(n_kv)
        && dk == dv
        && q.dtype() == DType::F32
        && cache.k.dtype() == DType::U8
        && cache.v.dtype() == DType::U8
        && cache.k.is_contiguous()
        && cache.v.is_contiguous()
        && cache
            .k_scale
            .as_ref()
            .is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
        && cache
            .v_scale
            .as_ref()
            .is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
        && !crate::activation_trace::enabled()
    {
        let k_sc = cache.k_scale.as_ref().expect("checked above");
        let v_sc = cache.v_scale.as_ref().expect("checked above");
        if unmasked_decode_seq1 && metal_sdpa_decode_head_dim_supported(dk) {
            return cached_attention_metal_sdpa_q8(
                q,
                &cache.k,
                k_sc,
                &cache.v,
                v_sc,
                b,
                n_head,
                seq_len,
                seq_total,
                dv,
                softmax_scale as f32,
                false,
            );
        } else if seq_len > 1 && metal_sdpa_prefill_head_dim_supported(dk) {
            let offset = seq_total - seq_len;
            let do_causal = match mask {
                AttentionMask::None => Some(false),
                AttentionMask::Causal => Some(true),
                AttentionMask::Explicit(m) if b == 1 => {
                    (matches!(m.dims4(), Ok((1, 1, s, w)) if s == seq_len && w == seq_total)
                        && crate::moe::is_causal_mask(m, seq_len, offset))
                    .then_some(true)
                }
                AttentionMask::Explicit(_) => None,
            };
            if let Some(do_causal) = do_causal {
                return cached_attention_metal_sdpa_q8(
                    q,
                    &cache.k,
                    k_sc,
                    &cache.v,
                    v_sc,
                    b,
                    n_head,
                    seq_len,
                    seq_total,
                    dv,
                    softmax_scale as f32,
                    do_causal,
                );
            }
        }
    }
    #[cfg(feature = "metal")]
    if q.device().is_metal()
        && matches!(cache.ty, KvCacheType::F32 | KvCacheType::F16)
        && n_kv > 0
        && n_head > 0
        && n_head.is_multiple_of(n_kv)
        && dk == dv
        && matches!(q.dtype(), DType::F32 | DType::F16)
        && ((cache.k.dtype() == DType::F32 && cache.v.dtype() == DType::F32)
            || (cache.k.dtype() == DType::F16 && cache.v.dtype() == DType::F16))
        && cache.k.is_contiguous()
        && cache.v.is_contiguous()
        && !crate::activation_trace::enabled()
    {
        // Metal `sdpa_vector` / `sdpa_vector_2pass` use `elem_per_thread = D / 32`,
        // so single-token decode supports `{32, 64, 96, 128, 256}` (multiples of 32).
        // `steel_attention` (`sdpa_full`, `seq_len > 1`) supports `{32, 64, 72, 80, 96, 128, 256}`.
        if unmasked_decode && metal_sdpa_decode_head_dim_supported(dk) {
            return cached_attention_metal_sdpa(
                q,
                &cache.k,
                &cache.v,
                b,
                n_head,
                seq_len,
                seq_total,
                dv,
                softmax_scale as f32,
                false,
            );
        // `steel_attention` (`sdpa_full`, `seq_len > 1`) supports `{32, 64, 72, 80, 96, 128, 256}`.
        // For `dk == 256` with F32 KV, `steel_attention` needs 53,760 B of threadgroup memory,
        // exceeding Apple GPUs' 32 KiB limit; fall back to GEMM there (F16 fits in 26,880 B).
        } else if seq_len > 1
            && metal_sdpa_prefill_head_dim_supported(dk)
            && !(cache.k.dtype() == DType::F32 && dk >= 256)
        {
            let offset = seq_total - seq_len;
            let do_causal = match mask {
                AttentionMask::None => Some(false),
                AttentionMask::Causal => Some(true),
                AttentionMask::Explicit(m) if b == 1 => {
                    (matches!(m.dims4(), Ok((1, 1, s, w)) if s == seq_len && w == seq_total)
                        && crate::moe::is_causal_mask(m, seq_len, offset))
                    .then_some(true)
                }
                AttentionMask::Explicit(_) => None,
            };
            if let Some(do_causal) = do_causal {
                return cached_attention_metal_sdpa(
                    q,
                    &cache.k,
                    &cache.v,
                    b,
                    n_head,
                    seq_len,
                    seq_total,
                    dv,
                    softmax_scale as f32,
                    do_causal,
                );
            }
        }
    }
    match mask {
        AttentionMask::None => {
            cached_attention_gemm(cache, q, b, n_head, n_kv, seq_len, dk, dv, None, softmax_scale)
        }
        AttentionMask::Causal if seq_len <= 1 => {
            cached_attention_gemm(cache, q, b, n_head, n_kv, seq_len, dk, dv, None, softmax_scale)
        }
        AttentionMask::Causal => {
            let causal = crate::moe::causal_mask(
                seq_len,
                seq_total.saturating_sub(seq_len),
                q.device(),
            )?;
            cached_attention_gemm(
                cache,
                q,
                b,
                n_head,
                n_kv,
                seq_len,
                dk,
                dv,
                Some(&causal),
                softmax_scale,
            )
        }
        AttentionMask::Explicit(m) => {
            cached_attention_gemm(cache, q, b, n_head, n_kv, seq_len, dk, dv, Some(m), softmax_scale)
        }
    }
}


/// Validate inputs shared by the CPU, CUDA, Metal, and Vulkan fused single-token
/// `qk_norm + rope + kv_append` paths (`b == 1, seq == 1`, `hd <= max_hd`,
/// even `hd` / `n_rot <= hd`).
#[allow(clippy::too_many_arguments)]
fn qk_norm_rope_inputs_eligible_on(
    q_in: &Tensor,
    k_in: &Tensor,
    v_in: &Tensor,
    q_norm: Option<(&Tensor, f32)>,
    k_norm: Option<(&Tensor, f32)>,
    rope: &Rope,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    q_head_stride: usize,
    device_ok: bool,
    max_hd: usize,
) -> Result<bool> {
    if hd == 0
        || hd > max_hd
        || !hd.is_multiple_of(2)
        || n_head == 0
        || n_kv == 0
        || !n_head.is_multiple_of(n_kv)
        || q_head_stride < hd
        || !device_ok
        || !k_in.device().same_device(q_in.device())
        || !v_in.device().same_device(q_in.device())
        || q_in.dtype() != candle_core::DType::F32
        || k_in.dtype() != candle_core::DType::F32
        || v_in.dtype() != candle_core::DType::F32
        || !q_in.is_contiguous()
        || !k_in.is_contiguous()
        || !v_in.is_contiguous()
        || q_in.elem_count() < n_head.saturating_sub(1) * q_head_stride + hd
        || k_in.elem_count() != n_kv * hd
        || v_in.elem_count() != n_kv * hd
        || !rope.cos.is_contiguous()
        || !rope.sin.is_contiguous()
        || rope.cos.dtype() != candle_core::DType::F32
        || rope.sin.dtype() != candle_core::DType::F32
        || !rope.cos.device().same_device(q_in.device())
        || !rope.sin.device().same_device(q_in.device())
    {
        return Ok(false);
    }
    for norm in [q_norm, k_norm].into_iter().flatten() {
        let (w, _) = norm;
        if !w.is_contiguous()
            || w.dtype() != candle_core::DType::F32
            || w.elem_count() != hd
            || !w.device().same_device(q_in.device())
        {
            return Ok(false);
        }
    }
    let n_rot = rope.n_rot()?;
    Ok(n_rot <= hd && n_rot.is_multiple_of(2))
}


/// Validate or initialize `kv_cache` for a single-token fused
/// `qk_norm + rope + kv_append` step and reserve space for 1 new row.
/// Returns `Ok(None)` without mutating `kv_cache` when incompatible.
#[allow(clippy::too_many_arguments)]
pub(super) fn ensure_decode_qk_fused_cache<'a>(
    kv_cache: &'a mut KvCache,
    ty: KvCacheType,
    q_in: &Tensor,
    k_in: &Tensor,
    v_in: &Tensor,
    offset: usize,
    n_kv: usize,
    hd: usize,
    allow_q8: bool,
) -> Result<Option<&'a mut SeqKvCache>> {
    use candle_core::DType;
    let nb = q8_blocks(hd);
    match kv_cache.as_ref() {
        None if offset != 0 => return Ok(None),
        Some(c) => {
            let cap = c.k.dim(2)?;
            let dtype_ok = match c.ty {
                KvCacheType::F32 => c.k.dtype() == DType::F32 && c.v.dtype() == DType::F32,
                KvCacheType::F16 => c.k.dtype() == DType::F16 && c.v.dtype() == DType::F16,
                KvCacheType::Q8 if allow_q8 => {
                    c.k.dtype() == DType::U8
                        && c.v.dtype() == DType::U8
                        && c.k_scale.as_ref().is_some_and(|s| {
                            s.dtype() == DType::F32
                                && s.is_contiguous()
                                && s.device().same_device(q_in.device())
                                && s.dims() == [1, n_kv, cap, nb]
                        })
                        && c.v_scale.as_ref().is_some_and(|s| {
                            s.dtype() == DType::F32
                                && s.is_contiguous()
                                && s.device().same_device(q_in.device())
                                && s.dims() == [1, n_kv, cap, nb]
                        })
                }
                KvCacheType::Q8 => false,
            };
            if c.len != offset
                || !dtype_ok
                || !c.k.is_contiguous()
                || !c.v.is_contiguous()
                || !c.k.device().same_device(q_in.device())
                || c.k.dims() != [1, n_kv, cap, hd]
                || c.v.dims() != [1, n_kv, cap, hd]
            {
                return Ok(None);
            }
        }
        None => {}
    }
    if kv_cache.is_none() {
        let k_shape = k_in.reshape((1, n_kv, 1, hd))?;
        let v_shape = v_in.reshape((1, n_kv, 1, hd))?;
        *kv_cache = Some(SeqKvCache::new_typed(&k_shape, &v_shape, ty)?);
    }
    let cache = kv_cache.as_mut().expect("cache just built");
    cache.reserve(1)?;
    Ok(Some(cache))
}

/// Dispatch single-token fused `qk_norm + rope + kv_append + decode` across
/// CPU and enabled GPU backends (CUDA, Metal, Vulkan), returning `Ok(None)`
/// without mutating `kv_cache` when ineligible.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cached_attention_decode_qk_fused(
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
    if q_in.device().is_cpu() {
        return cached_attention_cpu_decode_qk_fused(
            kv_cache, ty, q_in, k_in, v_in, q_norm, k_norm, rope, offset, n_head, n_kv, hd,
            q_head_stride, softmax_scale,
        );
    }
    #[cfg(feature = "cuda")]
    if q_in.device().is_cuda() {
        return cached_attention_cuda_decode_qk_fused(
            kv_cache, ty, q_in, k_in, v_in, q_norm, k_norm, rope, offset, n_head, n_kv, hd,
            q_head_stride, softmax_scale,
        );
    }
    #[cfg(feature = "metal")]
    if q_in.device().is_metal() {
        return cached_attention_metal_decode_qk_fused(
            kv_cache, ty, q_in, k_in, v_in, q_norm, k_norm, rope, offset, n_head, n_kv, hd,
            q_head_stride, softmax_scale,
        );
    }
    #[cfg(feature = "vulkan")]
    if q_in.device().is_vulkan() {
        return cached_attention_vulkan_decode_qk_fused(
            kv_cache, ty, q_in, k_in, v_in, q_norm, k_norm, rope, offset, n_head, n_kv, hd,
            q_head_stride, softmax_scale,
        );
    }
    let _ = (kv_cache, ty, q_in, k_in, v_in, q_norm, k_norm, rope, offset, n_head, n_kv, hd, q_head_stride, softmax_scale);
    Ok(None)
}

/// Project each head group with its diagonal block of a packed weight matrix.
/// The native decode path reads the original input/weights and writes only the
/// selected outputs. Qualified precise prefill uses the same compensated
/// streams as its full projection; unsupported paths retain matmul/gather.
pub fn grouped_output_projection(
    weight: &candle_core::quantized::QMatMul,
    x: &Tensor,
    groups: usize,
    rank: usize,
) -> Result<Tensor> {
    use candle_core::Module;
    let (seq, actual_groups, k) = x.dims3()?;
    if groups == 0 || actual_groups != groups || rank == 0 {
        bail!("invalid grouped projection shape {:?}", x.shape());
    }
    if seq == 1 {
        if let Some(y) = weight.try_grouped_q8(&x.reshape((groups, k))?, groups)? {
            if y.dims() != [1, groups * rank] {
                bail!("grouped projection weight/output shape mismatch");
            }
            return Ok(y);
        }
    } else if let Some(y) = weight.try_grouped_q8(x, groups)? {
        if y.dims() != [seq, groups * rank] {
            bail!("grouped projection weight/output shape mismatch");
        }
        return Ok(y);
    }
    let oa = weight.forward(&x.reshape((seq * groups, k))?)?
        .reshape((seq, groups, groups * rank))?;
    let blocks: Vec<Tensor> = (0..groups).map(|g| {
        oa.narrow(1, g, 1)?.narrow(D::Minus1, g * rank, rank)?.squeeze(1)
    }).collect::<Result<_>>()?;
    Tensor::cat(&blocks, 1)?.contiguous()
}
