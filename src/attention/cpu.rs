use candle_core::{CpuStorage, DType, Result, Storage, Tensor};
use candle_nn::ops::softmax_last_dim;

use crate::kv_compress::{q8_blocks, KvCacheType, KvRows};
use super::kv_cache::SeqKvCache;
use super::mask_for;

#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_gemm(
    cache: &SeqKvCache,
    q: &Tensor,
    b: usize,
    n_head: usize,
    n_kv: usize,
    seq_len: usize,
    dk: usize,
    dv: usize,
    mask: Option<&Tensor>,
    softmax_scale: f64,
) -> Result<Tensor> {
    let rep = n_head / n_kv;
    let seq_total = cache.len;
    let q_dtype = q.dtype();
    // On CUDA and Metal with F16 KV caches, keep K/V in their compact F16
    // buffers and run the matmuls against narrowed F16 views (scaling Q in F32
    // before casting to F16 so scores stay in normal range, and keeping
    // masking + softmax in F32).  Other compressed caches expand transiently
    // via `f32_rows()`.
    let accel_f16_kv = (q.device().is_cuda() || q.device().is_metal())
        && cache.k.dtype() == DType::F16
        && cache.v.dtype() == DType::F16;
    let (k_rows, v_rows) = if accel_f16_kv {
        (cache.k.narrow(2, 0, seq_total)?, cache.v.narrow(2, 0, seq_total)?)
    } else {
        cache.f32_rows()?
    };
    let k_cache = k_rows.transpose(2, 3)?;

    // Scaled dot-product attention over the whole cached context.
    let q = q.contiguous()?.reshape((b, n_kv, rep * seq_len, dk))?;
    let scores = if accel_f16_kv {
        let q_scaled = (q * softmax_scale)?.to_dtype(DType::F16)?;
        q_scaled.matmul(&k_cache)?.to_dtype(DType::F32)?
    } else {
        (q.matmul(&k_cache)? * softmax_scale)?
    }
    .reshape((b, n_head, seq_len, seq_total))?;
    let device = scores.device().clone();
    let scores = match mask_for(mask, seq_len, seq_total, &device)? {
        Some(m) => scores.broadcast_add(&m)?,
        None => scores,
    };
    crate::activation_trace::record("attn-scores", &scores)?;
    let probs = softmax_last_dim(&scores)?.reshape((b, n_kv, rep * seq_len, seq_total))?;
    crate::activation_trace::record("attn-probs", &probs)?;
    if probs.device().is_cpu() {
        // probs · v straight from the cached rows.  The context comes out
        // with dv innermost, so there is no transposed copy of probs (a
        // single-threaded strided gather the size of the scores, every layer
        // and chunk) and the final permute moves whole dv rows.  gemm runs
        // this and the vᵀ · probsᵀ form below as the same FMA chain over
        // seq_total per output, so the context is bit-identical.
        return probs
            .matmul(&v_rows)? // [b, n_kv, rep*seq, dv]
            .reshape((b, n_kv, rep, seq_len, dv))?
            .permute((0, 3, 1, 2, 4))? // [b, seq, n_kv, rep, dv]
            .contiguous()?
            .reshape((b, seq_len, n_head * dv));
    }
    // Accelerators keep this form: their transposed copy is a device kernel
    // rather than the CPU gather above, and other operand layouts could
    // change their kernels' summation order.
    let v_cache = v_rows.transpose(2, 3)?; // [b, n_kv, dv, seq_total]
    let probs_t = probs.transpose(2, 3)?.contiguous()?;
    let ctx = if accel_f16_kv {
        v_cache
            .matmul(&probs_t.to_dtype(DType::F16)?)?
            .to_dtype(q_dtype)?
    } else {
        v_cache.matmul(&probs_t)?
    };
    ctx.reshape((b, n_kv, dv, rep, seq_len))?
        .permute((0, 4, 1, 3, 2))? // [b, seq, n_kv, rep, dv]
        .contiguous()?
        .reshape((b, seq_len, n_head * dv))
}

/// Shared GQA decode attention inner loop over contiguous CPU KV cache rows
/// and a caller-supplied query buffer (`q_data[h * q_head_stride + ..dk]`).
#[allow(clippy::too_many_arguments)]
fn cpu_gqa_decode_slice(
    q_data: &[f32],
    q_head_stride: usize,
    k_rows: &KvRows<'_>,
    v_rows: &KvRows<'_>,
    k_cap: usize,
    v_cap: usize,
    is_compressed: bool,
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Vec<f32> {
    let rep = n_head / n_kv;
    let mut out = vec![0f32; n_head * dv];
    let out_ptr = crate::simd::DstPtr::new(&mut out);
    let dot = crate::simd::dot_fn();
    let axpy = crate::simd::axpy_fn();
    let parallel = n_kv > 1 && seq_total.saturating_mul(n_kv).saturating_mul(dk + dv) >= 65_536;

    crate::simd::for_each_head(n_kv, parallel, |kv| {
        // Row decode scratch for a compressed cache (f32 rows are
        // borrowed in place and never touch it).
        let mut k_buf = vec![0f32; if is_compressed { dk } else { 0 }];
        let mut v_buf = vec![0f32; if is_compressed { dv } else { 0 }];
        let k0 = kv * k_cap;
        let v0 = kv * v_cap;

        let needed = rep * seq_total;
        const STACK_SCORES: usize = 4096;
        let mut stack_buf = [0f32; STACK_SCORES];
        let mut heap_buf = Vec::new();
        let scores: &mut [f32] = if needed <= STACK_SCORES {
            &mut stack_buf[..needed]
        } else {
            heap_buf.resize(needed, 0f32);
            &mut heap_buf
        };

        // Pass 1: score each cached key row once against all `rep` query
        // heads sharing this KV head.
        let h0 = kv * rep;
        if rep == 1 {
            let q_row = &q_data[h0 * q_head_stride..h0 * q_head_stride + dk];
            for t in 0..seq_total {
                let k_row = k_rows.row(k0 + t, dk, &mut k_buf);
                scores[t] = dot(q_row, k_row) * scale;
            }
        } else {
            for t in 0..seq_total {
                let k_row = k_rows.row(k0 + t, dk, &mut k_buf);
                for r in 0..rep {
                    let q_start = (h0 + r) * q_head_stride;
                    let q_row = &q_data[q_start..q_start + dk];
                    scores[r * seq_total + t] = dot(q_row, k_row) * scale;
                }
            }
        }

        // Pass 2: max-shifted softmax per query head.
        for r in 0..rep {
            let s = &mut scores[r * seq_total..(r + 1) * seq_total];
            let mut max_v = f32::NEG_INFINITY;
            for &v in s.iter() {
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum = 0f32;
            for v in s.iter_mut() {
                let e = (*v - max_v).exp();
                *v = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for v in s.iter_mut() {
                *v *= inv;
            }
        }

        // Pass 3: stream each cached value row once across all `rep`
        // output heads belonging to this KV head (disjoint across `kv`).
        if rep == 1 {
            let out_h = unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr_at(h0 * dv), dv) };
            for t in 0..seq_total {
                let p = scores[t];
                if p != 0.0 {
                    let v_row = v_rows.row(v0 + t, dv, &mut v_buf);
                    axpy(out_h, p, v_row);
                }
            }
        } else {
            for t in 0..seq_total {
                let v_row = v_rows.row(v0 + t, dv, &mut v_buf);
                for r in 0..rep {
                    let p = scores[r * seq_total + t];
                    if p != 0.0 {
                        let out_h = unsafe {
                            std::slice::from_raw_parts_mut(out_ptr.ptr_at((h0 + r) * dv), dv)
                        };
                        axpy(out_h, p, v_row);
                    }
                }
            }
        }
    });
    out
}

/// Fused single-token (`b = 1, seq_len = 1`) CPU GQA decode attention.
///
/// Streams each cached `K` and `V` row once across all `rep = n_head / n_kv`
/// query heads that share a KV head (cutting KV DRAM traffic by `rep`×),
/// computes softmax in-register / L1 without allocating intermediate tensors
/// or waking Candle's global rayon pool, and writes the `[1, 1, n_head * dv]`
/// output directly in final head order.
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_cpu_decode(
    q: &Tensor,
    cache: &SeqKvCache,
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Option<Result<Tensor>> {
    if n_kv == 0 || n_head == 0 || n_head % n_kv != 0 || seq_total == 0 {
        return None;
    }
    let out = {
        let (q_s, q_l) = q.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(q_data)) = &*q_s else {
            return None;
        };
        let (k_s, k_l) = cache.k.storage_and_layout();
        let (v_s, v_l) = cache.v.storage_and_layout();
        if !k_l.is_contiguous() || !v_l.is_contiguous() {
            return None;
        }
        let k_sc = cache.k_scale.as_ref().map(|t| t.storage_and_layout());
        let v_sc = cache.v_scale.as_ref().map(|t| t.storage_and_layout());
        // The cache's rows from the start of its buffers (`start_offset` is 0
        // for every buffer the cache allocates; anything else falls back).
        if k_l.start_offset() != 0 || v_l.start_offset() != 0 {
            return None;
        }
        let k_rows = kv_rows(cache.ty, &k_s, k_sc.as_ref().map(|(s, _)| &**s), dk)?;
        let v_rows = kv_rows(cache.ty, &v_s, v_sc.as_ref().map(|(s, _)| &**s), dv)?;
        // `q` is `[1, n_head, 1, dk]`. Accept contiguous or any head-strided
        // layout whose innermost `dk` dimension is unit-stride.
        let q_stride = q_l.stride();
        if dk > 1 && q_stride[3] != 1 {
            return None;
        }
        let q_off = q_l.start_offset();
        let q_head_stride = q_stride[1];
        if q_off + (n_head - 1) * q_head_stride + dk > q_data.len() {
            return None;
        }
        let k_cap = k_l.dims()[2];
        let v_cap = v_l.dims()[2];
        if seq_total > k_cap || seq_total > v_cap {
            return None;
        }
        if n_kv * k_cap * dk > k_rows.len(dk) || n_kv * v_cap * dv > v_rows.len(dv) {
            return None;
        }
        cpu_gqa_decode_slice(
            &q_data[q_off..],
            q_head_stride,
            &k_rows,
            &v_rows,
            k_cap,
            v_cap,
            cache.ty.is_compressed(),
            n_head,
            n_kv,
            seq_total,
            dk,
            dv,
            scale,
        )
    };
    Some(Tensor::from_vec(out, (1, 1, n_head * dv), q.device()))
}

/// Fused CPU FlashAttention-2 tiled prefill (`b = 1, seq_len > 1`, F32 queries).
///
/// Streams `K` and `V` directly from the cache in `BK = 64` blocks per
/// `(kv_head, q_block)` tile (`BQ = 32`), avoiding `O(seq_len * seq_total)`
/// score/probability allocations, global-rayon softmax wakeups, full
/// compressed-cache F32 expansion, and the final `permute().contiguous()`.
///
/// When a query row attends to at most `BK` keys (`valid_len <= BK`), it uses
/// the exact same normalized single-pass softmax order as
/// [`cached_attention_cpu_decode`] so short contexts stay bit-identical to
/// single-token decode. Longer contexts use online softmax across `BK` tiles.
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_cpu_flash_prefill(
    q: &Tensor,
    cache: &SeqKvCache,
    n_head: usize,
    n_kv: usize,
    seq_len: usize,
    seq_total: usize,
    dk: usize,
    dv: usize,
    scale: f32,
    causal: bool,
) -> Option<Result<Tensor>> {
    const BQ: usize = 32;
    const BK: usize = 64;

    if n_kv == 0
        || n_head == 0
        || !n_head.is_multiple_of(n_kv)
        || seq_len <= 1
        || seq_total < seq_len
        || dk == 0
        || dv == 0
    {
        return None;
    }

    let out = {
        let (q_s, q_l) = q.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(q_data)) = &*q_s else {
            return None;
        };
        let (k_s, k_l) = cache.k.storage_and_layout();
        let (v_s, v_l) = cache.v.storage_and_layout();
        if !k_l.is_contiguous() || !v_l.is_contiguous() {
            return None;
        }
        if k_l.start_offset() != 0 || v_l.start_offset() != 0 {
            return None;
        }
        let k_sc = cache.k_scale.as_ref().map(|t| t.storage_and_layout());
        let v_sc = cache.v_scale.as_ref().map(|t| t.storage_and_layout());
        let k_rows = kv_rows(cache.ty, &k_s, k_sc.as_ref().map(|(s, _)| &**s), dk)?;
        let v_rows = kv_rows(cache.ty, &v_s, v_sc.as_ref().map(|(s, _)| &**s), dv)?;
        let q_stride = q_l.stride();
        if dk > 1 && q_stride[3] != 1 {
            return None;
        }
        let q_off = q_l.start_offset();
        let q_head_stride = q_stride[1];
        let q_seq_stride = q_stride[2];
        if q_off + (n_head - 1) * q_head_stride + (seq_len - 1) * q_seq_stride + dk > q_data.len() {
            return None;
        }
        let k_cap = k_l.dims()[2];
        let v_cap = v_l.dims()[2];
        if seq_total > k_cap || seq_total > v_cap {
            return None;
        }
        if n_kv * k_cap * dk > k_rows.len(dk) || n_kv * v_cap * dv > v_rows.len(dv) {
            return None;
        }

        let is_compressed = cache.ty.is_compressed();
        let rep = n_head / n_kv;
        let past = seq_total - seq_len;
        let n_q_blocks = seq_len.div_ceil(BQ);
        let total_tasks = n_kv * n_q_blocks;
        let parallel = total_tasks > 1
            && seq_len
                .saturating_mul(n_head)
                .saturating_mul(seq_total)
                .saturating_mul(dk + dv)
                >= 65_536;

        let mut out = vec![0f32; seq_len * n_head * dv];
        let out_ptr = crate::simd::DstPtr::new(&mut out);
        let dot = crate::simd::dot_fn();
        let axpy = crate::simd::axpy_fn();

        let run_task = |task: usize| {
            let kv = task / n_q_blocks;
            let qb = task % n_q_blocks;
            let q_start = qb * BQ;
            let q_end = (q_start + BQ).min(seq_len);
            let q_cnt = q_end - q_start;
            let h0 = kv * rep;
            let k0_base = kv * k_cap;
            let v0_base = kv * v_cap;

            let max_valid = if causal { past + q_end } else { seq_total };
            let n_qr = q_cnt * rep;
            let mut m_state = vec![f32::NEG_INFINITY; n_qr];
            let mut l_state = vec![0f32; n_qr];
            let mut scores = [0f32; BK];
            // Decode compressed K/V rows once per BK tile and reuse across all
            // `q_cnt * rep` query heads sharing this KV head.
            let mut k_tile = vec![0f32; if is_compressed { BK * dk } else { 0 }];
            let mut v_tile = vec![0f32; if is_compressed { BK * dv } else { 0 }];
            let mut k_scratch = vec![0f32; if is_compressed { dk } else { 0 }];
            let mut v_scratch = vec![0f32; if is_compressed { dv } else { 0 }];

            let mut k0 = 0;
            while k0 < max_valid {
                let k1 = (k0 + BK).min(max_valid);
                let tile_len = k1 - k0;
                if is_compressed {
                    for t in 0..tile_len {
                        let dst_k = &mut k_tile[t * dk..(t + 1) * dk];
                        let src_k = k_rows.row(k0_base + k0 + t, dk, &mut k_scratch);
                        dst_k.copy_from_slice(src_k);
                        let dst_v = &mut v_tile[t * dv..(t + 1) * dv];
                        let src_v = v_rows.row(v0_base + k0 + t, dv, &mut v_scratch);
                        dst_v.copy_from_slice(src_v);
                    }
                }
                let k_row_slice = |t: usize| -> &[f32] {
                    if is_compressed {
                        &k_tile[t * dk..(t + 1) * dk]
                    } else {
                        match &k_rows {
                            KvRows::F32(s) => {
                                let off = (k0_base + k0 + t) * dk;
                                &s[off..off + dk]
                            }
                            _ => unreachable!(),
                        }
                    }
                };
                let v_row_slice = |t: usize| -> &[f32] {
                    if is_compressed {
                        &v_tile[t * dv..(t + 1) * dv]
                    } else {
                        match &v_rows {
                            KvRows::F32(s) => {
                                let off = (v0_base + k0 + t) * dv;
                                &s[off..off + dv]
                            }
                            _ => unreachable!(),
                        }
                    }
                };

                for qi in 0..q_cnt {
                    let q_row = q_start + qi;
                    let valid_len = if causal { past + q_row + 1 } else { seq_total };
                    let k_end_row = k1.min(valid_len);
                    if k0 >= k_end_row {
                        continue;
                    }
                    let blen = k_end_row - k0;
                    let single_tile = valid_len <= BK;
                    for r in 0..rep {
                        let qr = qi * rep + r;
                        let h = h0 + r;
                        let q_idx = q_off + h * q_head_stride + q_row * q_seq_stride;
                        let q_vec = &q_data[q_idx..q_idx + dk];
                        let mut block_max = f32::NEG_INFINITY;
                        for t in 0..blen {
                            let s = dot(q_vec, k_row_slice(t)) * scale;
                            scores[t] = s;
                            if s > block_max {
                                block_max = s;
                            }
                        }
                        if !block_max.is_finite() && block_max == f32::NEG_INFINITY {
                            continue;
                        }
                        let out_h = unsafe {
                            std::slice::from_raw_parts_mut(out_ptr.ptr_at((q_row * n_head + h) * dv), dv)
                        };
                        if single_tile {
                            // Bit-exact match with `cached_attention_cpu_decode`.
                            let mut sum = 0f32;
                            for s in &mut scores[..blen] {
                                let e = (*s - block_max).exp();
                                *s = e;
                                sum += e;
                            }
                            let inv = 1.0 / sum;
                            for t in 0..blen {
                                let p = scores[t] * inv;
                                if p != 0.0 {
                                    axpy(out_h, p, v_row_slice(t));
                                }
                            }
                            m_state[qr] = block_max;
                            l_state[qr] = 1.0;
                        } else {
                            let m_old = m_state[qr];
                            let m_new = if m_old > block_max { m_old } else { block_max };
                            if m_old.is_finite() {
                                let alpha = (m_old - m_new).exp();
                                if alpha != 1.0 {
                                    for v in out_h.iter_mut() {
                                        *v *= alpha;
                                    }
                                    l_state[qr] *= alpha;
                                }
                            }
                            let mut l_add = 0f32;
                            for t in 0..blen {
                                let p = (scores[t] - m_new).exp();
                                l_add += p;
                                if p != 0.0 {
                                    axpy(out_h, p, v_row_slice(t));
                                }
                            }
                            m_state[qr] = m_new;
                            l_state[qr] += l_add;
                        }
                    }
                }
                k0 += BK;
            }

            // Finalize online-softmax rows (`valid_len <= BK` rows were already normalized).
            for qi in 0..q_cnt {
                let q_row = q_start + qi;
                let valid_len = if causal { past + q_row + 1 } else { seq_total };
                if valid_len <= BK {
                    continue;
                }
                for r in 0..rep {
                    let qr = qi * rep + r;
                    let l = l_state[qr];
                    if l > 0.0 && l.is_finite() {
                        let inv = 1.0 / l;
                        let out_h = unsafe {
                            std::slice::from_raw_parts_mut(
                                out_ptr.ptr_at((q_row * n_head + h0 + r) * dv),
                                dv,
                            )
                        };
                        for v in out_h.iter_mut() {
                            *v *= inv;
                        }
                    }
                }
            }
        };
        if parallel {
            crate::simd::dispatch_indexed(total_tasks, run_task);
        } else {
            for task in 0..total_tasks {
                run_task(task);
            }
        }
        out
    };
    Some(Tensor::from_vec(out, (1, seq_len, n_head * dv), q.device()))
}

/// Fused single-token CPU `qk_norm + rope + kv_append + GQA decode attention`.
///
/// Writes normalized/rotated `K` and raw `V` directly into `cache` at `offset`
/// (handling `F32`, `F16`, and `Q8`) and runs [`cpu_gqa_decode_slice`] on the
/// in-memory rotated query buffer with zero intermediate tensors or Candle
/// global-pool wakeups.
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_cpu_decode_qk_fused(
    kv_cache: &mut super::kv_cache::KvCache,
    ty: KvCacheType,
    q_in: &Tensor,
    k_in: &Tensor,
    v_in: &Tensor,
    q_norm: Option<(&Tensor, f32)>,
    k_norm: Option<(&Tensor, f32)>,
    rope: &super::rope::Rope,
    offset: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    q_head_stride: usize,
    softmax_scale: f64,
) -> Result<Option<Tensor>> {
    if !super::qk_norm_rope_inputs_eligible_on(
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
        q_in.device().is_cpu(),
        512,
    )? {
        return Ok(None);
    }
    let max_seq = rope.cos.dim(0)?;
    if offset >= max_seq {
        return Ok(None);
    }
    let Some(cache) = super::ensure_decode_qk_fused_cache(
        kv_cache, ty, q_in, k_in, v_in, offset, n_kv, hd, true,
    )? else {
        return Ok(None);
    };
    let n_rot = rope.n_rot()?;
    let half_rot = n_rot / 2;
    let style = rope.style();
    let cache_ty = cache.ty;
    let cap = cache.k.dim(2)?;
    let nb = q8_blocks(hd);

    // Ensure cache storage starts at offset 0 before direct writes.
    if cache.k.storage_and_layout().1.start_offset() != 0
        || cache.v.storage_and_layout().1.start_offset() != 0
    {
        return Ok(None);
    }

    let q_rot = {
        let (q_s, q_l) = q_in.storage_and_layout();
        let (cos_s, cos_l) = rope.cos.storage_and_layout();
        let (sin_s, sin_l) = rope.sin.storage_and_layout();
        let (
            Storage::Cpu(CpuStorage::F32(q_data)),
            Storage::Cpu(CpuStorage::F32(cos_data)),
            Storage::Cpu(CpuStorage::F32(sin_data)),
        ) = (&*q_s, &*cos_s, &*sin_s)
        else {
            return Ok(None);
        };
        let qn_guard = q_norm.map(|(w, eps)| (w.storage_and_layout(), eps));
        let qn_slice: Option<(&[f32], f32)> = match &qn_guard {
            Some(((s, l), eps)) => match &**s {
                Storage::Cpu(CpuStorage::F32(w)) => {
                    Some((&w[l.start_offset()..l.start_offset() + hd], *eps))
                }
                _ => return Ok(None),
            },
            None => None,
        };
        let q_off = q_l.start_offset();
        let cos_row = &cos_data[cos_l.start_offset() + offset * half_rot..cos_l.start_offset() + (offset + 1) * half_rot];
        let sin_row = &sin_data[sin_l.start_offset() + offset * half_rot..sin_l.start_offset() + (offset + 1) * half_rot];

        let mut q_rot = vec![0f32; n_head * hd];
        for h in 0..n_head {
            let src = &q_data[q_off + h * q_head_stride..q_off + h * q_head_stride + hd];
            let dst = &mut q_rot[h * hd..(h + 1) * hd];
            dst.copy_from_slice(src);
            if let Some((w, eps)) = qn_slice {
                crate::simd::rms_norm_row_inplace(dst, w, eps);
            }
            super::rope::apply_rope_row_inplace(dst, cos_row, sin_row, style);
        }
        q_rot
    };

    // Transform K (norm + rope) and encode/write K and V directly into `cache` at `offset`.
    let k_tmp = {
        let (k_s, k_l) = k_in.storage_and_layout();
        let (cos_s, cos_l) = rope.cos.storage_and_layout();
        let (sin_s, sin_l) = rope.sin.storage_and_layout();
        let (
            Storage::Cpu(CpuStorage::F32(k_data)),
            Storage::Cpu(CpuStorage::F32(cos_data)),
            Storage::Cpu(CpuStorage::F32(sin_data)),
        ) = (&*k_s, &*cos_s, &*sin_s)
        else {
            return Ok(None);
        };
        let kn_guard = k_norm.map(|(w, eps)| (w.storage_and_layout(), eps));
        let kn_slice: Option<(&[f32], f32)> = match &kn_guard {
            Some(((s, l), eps)) => match &**s {
                Storage::Cpu(CpuStorage::F32(w)) => {
                    Some((&w[l.start_offset()..l.start_offset() + hd], *eps))
                }
                _ => return Ok(None),
            },
            None => None,
        };
        let k_off = k_l.start_offset();
        let cos_row = &cos_data[cos_l.start_offset() + offset * half_rot..cos_l.start_offset() + (offset + 1) * half_rot];
        let sin_row = &sin_data[sin_l.start_offset() + offset * half_rot..sin_l.start_offset() + (offset + 1) * half_rot];

        let mut k_tmp = vec![0f32; n_kv * hd];
        for kv in 0..n_kv {
            let src = &k_data[k_off + kv * hd..k_off + (kv + 1) * hd];
            let dst = &mut k_tmp[kv * hd..(kv + 1) * hd];
            dst.copy_from_slice(src);
            if let Some((w, eps)) = kn_slice {
                crate::simd::rms_norm_row_inplace(dst, w, eps);
            }
            super::rope::apply_rope_row_inplace(dst, cos_row, sin_row, style);
        }
        k_tmp
    };

    // Write rotated K and raw V directly into cache storage at position `offset`.
    let write_rows = |dst_t: &Tensor, dst_sc: Option<&Tensor>, src: &[f32]| -> Result<()> {
        let mut st = dst_t.storage_mut_and_layout().0;
        match (cache_ty, &mut *st, dst_sc) {
            (KvCacheType::F32, Storage::Cpu(CpuStorage::F32(dst)), None) => {
                for kv in 0..n_kv {
                    let row_off = (kv * cap + offset) * hd;
                    dst[row_off..row_off + hd].copy_from_slice(&src[kv * hd..(kv + 1) * hd]);
                }
            }
            (KvCacheType::F16, Storage::Cpu(CpuStorage::F16(dst)), None) => {
                for kv in 0..n_kv {
                    let row_off = (kv * cap + offset) * hd;
                    crate::kv_compress::encode_f16(&src[kv * hd..(kv + 1) * hd], &mut dst[row_off..row_off + hd]);
                }
            }
            (KvCacheType::Q8, Storage::Cpu(CpuStorage::U8(codes)), Some(sc_t)) => {
                let mut sc_st = sc_t.storage_mut_and_layout().0;
                let Storage::Cpu(CpuStorage::F32(scales)) = &mut *sc_st else {
                    candle_core::bail!("Q8 KV cache scales have unexpected storage");
                };
                for kv in 0..n_kv {
                    let r = kv * cap + offset;
                    crate::kv_compress::encode_q8(
                        &src[kv * hd..(kv + 1) * hd],
                        &mut codes[r * hd..(r + 1) * hd],
                        &mut scales[r * nb..(r + 1) * nb],
                    );
                }
            }
            _ => candle_core::bail!("unexpected CPU KV cache storage for {cache_ty}"),
        }
        Ok(())
    };

    write_rows(&cache.k, cache.k_scale.as_ref(), &k_tmp)?;
    {
        let (v_s, v_l) = v_in.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(v_data)) = &*v_s else {
            return Ok(None);
        };
        let v_off = v_l.start_offset();
        write_rows(&cache.v, cache.v_scale.as_ref(), &v_data[v_off..v_off + n_kv * hd])?;
    }
    cache.len = offset + 1;
    let seq_total = cache.len;

    let out = {
        let (k_s, _) = cache.k.storage_and_layout();
        let (v_s, _) = cache.v.storage_and_layout();
        let k_sc = cache.k_scale.as_ref().map(|t| t.storage_and_layout());
        let v_sc = cache.v_scale.as_ref().map(|t| t.storage_and_layout());
        let Some(k_rows) = kv_rows(cache_ty, &k_s, k_sc.as_ref().map(|(s, _)| &**s), hd) else {
            return Ok(None);
        };
        let Some(v_rows) = kv_rows(cache_ty, &v_s, v_sc.as_ref().map(|(s, _)| &**s), hd) else {
            return Ok(None);
        };
        cpu_gqa_decode_slice(
            &q_rot,
            hd,
            &k_rows,
            &v_rows,
            cap,
            cap,
            cache_ty.is_compressed(),
            n_head,
            n_kv,
            seq_total,
            hd,
            hd,
            softmax_scale as f32,
        )
    };
    Ok(Some(Tensor::from_vec(out, (1, 1, n_head * hd), q_in.device())?))
}

/// Borrow a CPU cache buffer (and its Q8 scales) as [`KvRows`] of width `d`;
/// `None` when the storage does not match `ty`.
pub(super) fn kv_rows<'a>(ty: KvCacheType, data: &'a Storage, scales: Option<&'a Storage>, d: usize) -> Option<KvRows<'a>> {
    match (ty, data, scales) {
        (KvCacheType::F32, Storage::Cpu(CpuStorage::F32(x)), None) => Some(KvRows::F32(x)),
        (KvCacheType::F16, Storage::Cpu(CpuStorage::F16(x)), None) => Some(KvRows::F16(x)),
        (KvCacheType::Q8, Storage::Cpu(CpuStorage::U8(codes)), Some(Storage::Cpu(CpuStorage::F32(scales)))) => {
            Some(KvRows::Q8 { codes, scales, nb: q8_blocks(d) })
        }
        _ => None,
    }
}

