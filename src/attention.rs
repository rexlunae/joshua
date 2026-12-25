//! Attention building blocks shared by Joshua's native loaders: the RoPE
//! sin/cos table, GQA head repetition, and the cached scaled-dot-product
//! kernel over a per-layer KV cache.
//!
//! Every loader used to build its own rotary table from the same inverse
//! frequencies and carry its own `repeat_kv`; the differences that remain
//! (pairing style, partial rotation, M-RoPE sections, YaRN) are parameters
//! of [`Rope`].

use candle_core::backend::BackendStorage;
use candle_core::{bail, CpuStorage, DType, Device, Layout, Result, Storage, Tensor, D};

pub use crate::kv_compress::KvCacheType;
use crate::kv_compress::{q8_blocks, KvRows};
use candle_nn::ops::softmax_last_dim;

/// How rotated dimensions are paired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// llama.cpp `NEOX` (and `MROPE` / `IMROPE`): dimension `i` pairs with
    /// `i + n_rot/2` — candle's `rotary_emb::rope`.
    Neox,
    /// llama.cpp `NORM`: adjacent dimensions `(2i, 2i+1)` pair — candle's
    /// `rotary_emb::rope_i`.
    Interleaved,
}

/// Standard RoPE inverse frequencies `1 / theta^(2i / n_rot)` for an
/// `n_rot`-wide rotary slice (`n_rot / 2` entries).
pub fn inv_freq(n_rot: usize, theta: f32) -> Vec<f32> {
    (0..n_rot)
        .step_by(2)
        .map(|i| 1f32 / theta.powf(i as f32 / n_rot as f32))
        .collect()
}

/// Zero the inverse frequencies that llama.cpp's multi-section RoPE
/// (`MROPE` for Qwen2-VL, interleaved `IMROPE` for Qwen3-VL / Qwen3.5) drives
/// from the 4th ("extra") position component.
///
/// For text tokens llama.cpp feeds positions `[p, p, p, 0]`: the temporal,
/// height and width sections all see `p`, so they rotate exactly like 1-D
/// RoPE, while any frequency assigned to the extra section sees position 0
/// and is not rotated at all.  Zeroing those frequencies reproduces that
/// with an ordinary table.  Sections index frequency pairs (`n_rot / 2` of
/// them) and wrap every `sum(sections)` pairs, as in `ggml_mrope_cache_init`.
pub fn mrope_text_mask(inv_freq: &mut [f32], sections: [usize; 4], interleaved: bool) {
    let total: usize = sections.iter().sum();
    if total == 0 {
        return;
    }
    let [t, h, w, _] = sections;
    for (i, f) in inv_freq.iter_mut().enumerate() {
        let sector = i % total;
        let extra = if interleaved {
            // Sectors cycle t, h, w; each section claims its first
            // `3 * len` sectors of that residue.
            let len = match sector % 3 {
                0 => t,
                1 => h,
                _ => w,
            };
            sector >= 3 * len
        } else {
            sector >= t + h + w
        };
        if extra {
            *f = 0.0;
        }
    }
}

/// A precomputed RoPE table over positions `[0, max_seq)` for a rotary
/// slice of `2 * inv_freq.len()` dimensions.
pub struct Rope {
    sin: Tensor, // [max_seq, n_rot / 2]
    cos: Tensor,
    style: RopeStyle,
}

impl Rope {
    /// Build the table from inverse frequencies; `mscale` scales both sin
    /// and cos (YaRN attention temperature, 1 otherwise).
    pub fn from_inv_freq(
        inv_freq: Vec<f32>,
        max_seq: usize,
        mscale: f32,
        style: RopeStyle,
        dev: &Device,
    ) -> Result<Self> {
        let max_seq = max_seq.max(1);
        let n = inv_freq.len();
        // These are immutable load-time constants. GPU native trig can round
        // small nonzero angles to cos=1 (including on B50), which changes
        // attention scores. Evaluate the phase and trig in f64 on the host,
        // round once to the storage dtype, and upload each completed table.
        let len = max_seq.checked_mul(n).ok_or_else(|| {
            candle_core::Error::Msg("RoPE table size overflow".into())
        })?;
        let mut sin = Vec::with_capacity(len);
        let mut cos = Vec::with_capacity(len);
        for position in 0..max_seq {
            for &frequency in &inv_freq {
                let phase = position as f64 * frequency as f64;
                let (s, c) = phase.sin_cos();
                sin.push((s * mscale as f64) as f32);
                cos.push((c * mscale as f64) as f32);
            }
        }
        let sin = Tensor::from_vec(sin, (max_seq, n), dev)?;
        let cos = Tensor::from_vec(cos, (max_seq, n), dev)?;
        Ok(Self { sin, cos, style })
    }

    /// Plain (unscaled) RoPE over an `n_rot`-wide slice.
    pub fn new(
        n_rot: usize,
        theta: f32,
        max_seq: usize,
        style: RopeStyle,
        dev: &Device,
    ) -> Result<Self> {
        Self::from_inv_freq(inv_freq(n_rot, theta), max_seq, 1.0, style, dev)
    }

    /// The `[max_seq, n_rot / 2]` cos and sin tables (for fused kernels
    /// that apply the rotation themselves).
    pub fn tables(&self) -> (&Tensor, &Tensor) {
        (&self.cos, &self.sin)
    }

    pub fn style(&self) -> RopeStyle {
        self.style
    }

    /// Width of the rotated slice.
    pub fn n_rot(&self) -> Result<usize> {
        Ok(self.sin.dim(1)? * 2)
    }

    fn rotate(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let x = x.contiguous()?;
        match self.style {
            RopeStyle::Neox => candle_nn::rotary_emb::rope(&x, cos, sin),
            RopeStyle::Interleaved => candle_nn::rotary_emb::rope_i(&x, cos, sin),
        }
    }

    /// Rotate `x` (`[b, heads, seq, n_rot]`) for positions starting at
    /// `offset`.
    pub fn apply(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let seq = x.dim(2)?;
        let sin = self.sin.narrow(0, offset, seq)?;
        let cos = self.cos.narrow(0, offset, seq)?;
        self.rotate(x, &cos, &sin)
    }

    /// The inverse rotation of [`Self::apply`] (`ggml_rope_ext_back`).
    pub fn apply_inverse(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let seq = x.dim(2)?;
        let sin = (self.sin.narrow(0, offset, seq)? * -1.0)?;
        let cos = self.cos.narrow(0, offset, seq)?;
        self.rotate(x, &cos, &sin)
    }

    /// Rotate `q` and `k` (possibly with different head counts) together.
    pub fn apply_pair(&self, q: &Tensor, k: &Tensor, offset: usize) -> Result<(Tensor, Tensor)> {
        Ok((self.apply(q, offset)?, self.apply(k, offset)?))
    }

    /// Rotate only the *leading* `n_rot` dims of `x`'s last axis, passing the
    /// rest through (llama.cpp partial rotary: `n_rot < head_dim`).
    pub fn apply_leading(&self, x: &Tensor, offset: usize) -> Result<Tensor> {
        let d = x.dim(D::Minus1)?;
        let n_rot = self.n_rot()?;
        if n_rot >= d {
            return self.apply(x, offset);
        }
        let rot = self.apply(&x.narrow(D::Minus1, 0, n_rot)?, offset)?;
        let pass = x.narrow(D::Minus1, n_rot, d - n_rot)?.contiguous()?;
        Tensor::cat(&[&rot, &pass], D::Minus1)
    }

    fn apply_leading_with_cs(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let d = x.dim(D::Minus1)?;
        let n_rot = self.n_rot()?;
        if n_rot >= d {
            return self.rotate(x, cos, sin);
        }
        let rot = self.rotate(&x.narrow(D::Minus1, 0, n_rot)?, cos, sin)?;
        let pass = x.narrow(D::Minus1, n_rot, d - n_rot)?.contiguous()?;
        Tensor::cat(&[&rot, &pass], D::Minus1)
    }

    /// Rotate single-token `q` (`[b, n_head, 1, d]`) and `k` (`[b, n_kv, 1, d]`)
    /// at ragged per-sequence positions `offsets` (`offsets.len() == b`).
    ///
    /// When every sequence shares the same offset, avoids gathering `cos`/`sin`
    /// and delegates directly to [`Self::apply_leading`]. Otherwise gathers
    /// `[b, 1, n_rot/2]` once and rotates both `q` and `k` through candle's
    /// 3D batched rotary kernel.
    pub fn apply_leading_pair_ragged(
        &self,
        q: &Tensor,
        k: &Tensor,
        offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let b = offsets.len();
        if b == 0 {
            bail!("apply_leading_pair_ragged requires non-empty offsets");
        }
        let (qb, _, qseq, _) = q.dims4()?;
        let (kb, _, kseq, _) = k.dims4()?;
        if qb != b || kb != b || qseq != 1 || kseq != 1 {
            bail!(
                "apply_leading_pair_ragged expects [b, heads, 1, d] matching offsets.len()={b}, got q={:?}, k={:?}",
                q.dims(),
                k.dims()
            );
        }
        if b == 1 || offsets.iter().all(|&o| o == offsets[0]) {
            return Ok((
                self.apply_leading(q, offsets[0])?,
                self.apply_leading(k, offsets[0])?,
            ));
        }
        let max_seq = self.sin.dim(0)?;
        let mut pos_u32 = Vec::with_capacity(b);
        for &o in offsets {
            if o >= max_seq {
                bail!("RoPE position {o} out of bounds for table length {max_seq}");
            }
            pos_u32.push(
                u32::try_from(o)
                    .map_err(|_| candle_core::Error::Msg(format!("RoPE offset overflow: {o}")))?,
            );
        }
        let idx = Tensor::from_vec(pos_u32, b, self.cos.device())?;
        let cos = self.cos.index_select(&idx, 0)?.unsqueeze(1)?;
        let sin = self.sin.index_select(&idx, 0)?.unsqueeze(1)?;
        Ok((
            self.apply_leading_with_cs(q, &cos, &sin)?,
            self.apply_leading_with_cs(k, &cos, &sin)?,
        ))
    }

    /// Device-position-indirect single-token RoPE (`[1, n_head, 1, hd]`) for
    /// CUDA Graph capture/replay, reading `pos = *pos_dev` on the GPU.
    #[cfg(feature = "cuda")]
    pub(crate) fn apply_leading_cuda_pos(
        &self,
        x: &Tensor,
        pos_dev: &candle_core::cuda_backend::cudarc::driver::CudaSlice<u32>,
    ) -> Result<Tensor> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        use candle_core::op::BackpropOp;
        use candle_core::CudaStorage;

        let (b, n_head, seq, hd) = x.dims4()?;
        if b != 1 || seq != 1 || !x.device().is_cuda() || x.dtype() != candle_core::DType::F32 {
            bail!("apply_leading_cuda_pos requires CUDA f32 [1, n_head, 1, hd]");
        }
        let n_rot = self.n_rot()?;
        if n_rot > hd || !n_rot.is_multiple_of(2) {
            bail!("apply_leading_cuda_pos invalid n_rot={n_rot} for hd={hd}");
        }
        let x = x.contiguous()?;
        let dev = x.device().as_cuda_device()?;
        let (xs, xl) = x.storage_and_layout();
        let (cs, cl) = self.cos.storage_and_layout();
        let (ss, sl) = self.sin.storage_and_layout();
        let (Storage::Cuda(xs), Storage::Cuda(cs), Storage::Cuda(ss)) = (&*xs, &*cs, &*ss) else {
            bail!("expected CUDA storage for rope_single_pos_f32");
        };
        let xv = xs.as_cuda_slice::<f32>()?.slice(xl.start_offset()..);
        let cv = cs.as_cuda_slice::<f32>()?.slice(cl.start_offset()..);
        let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
        let interleaved: i32 = i32::from(self.style == RopeStyle::Interleaved);
        let func = dev.get_or_load_func("rope_single_pos_f32", &kernels::MLP_OPS)?;
        // SAFETY: kernel writes every element in 0..n_head * hd before use.
        let mut out = unsafe { dev.alloc::<f32>(n_head * hd)? };
        let cfg = LaunchConfig::for_num_elems((n_head * hd) as u32);
        let mut args = func.builder();
        args.arg(&xv)
            .arg(&cv)
            .arg(&sv)
            .arg(pos_dev)
            .arg(&mut out)
            .arg(&n_head)
            .arg(&hd)
            .arg(&n_rot)
            .arg(&interleaved);
        // SAFETY: shapes validated above; caller guarantees *pos_dev < max_seq.
        unsafe { args.launch(cfg) }.w()?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            candle_core::Shape::from((1, n_head, 1, hd)),
            BackpropOp::none(),
            false,
        ))
    }

    /// Maximum sequence length covered by the precomputed sin/cos table.
    #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
    pub(crate) fn max_seq(&self) -> Result<usize> {
        self.cos.dim(0)
    }

    /// Rotate rows of `x` (`[n, d]`, `d >= n_rot`) at explicit per-row
    /// `positions` (`[n]` u32); like [`Self::apply_leading`], only the
    /// leading `n_rot` dims turn.
    pub fn apply_at(&self, x: &Tensor, positions: &Tensor) -> Result<Tensor> {
        let (n, d) = x.dims2()?;
        let n_rot = self.n_rot()?;
        let rot = x.narrow(1, 0, n_rot)?.contiguous()?.reshape((n, 1, 1, n_rot))?;
        // rope / rope_i accept 3-D cos/sin as [b, t, d], one row per batch item.
        let cos = self.cos.index_select(positions, 0)?.unsqueeze(1)?;
        let sin = self.sin.index_select(positions, 0)?.unsqueeze(1)?;
        let rot = self.rotate(&rot, &cos, &sin)?.reshape((n, n_rot))?;
        if n_rot >= d {
            return Ok(rot);
        }
        Tensor::cat(&[&rot, &x.narrow(1, n_rot, d - n_rot)?.contiguous()?], 1)
    }
}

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

/// One layer's KV cache.
///
/// The cache owns preallocated `[b, n_kv, cap, d]` key/value buffers plus a
/// logical length: each step's `[b, n_kv, seq, d]` block is written into the
/// buffers at rows `len..len + seq` (one contiguous run per batch/head
/// through the storage backend) and attention reads `narrow(2, 0, len)`
/// views of them.  A decode step therefore copies only its own rows instead
/// of re-copying the whole accumulated context the way a `Tensor::cat`
/// append did — O(seq_total) per step, O(T²) over a generation.
///
/// The matmuls consume the `narrow` views directly (keys transposed; values
/// as stored on the CPU, transposed on accelerators; the gemm backends
/// accept either stride order), and the buffers grow geometrically, so a
/// generation pays the O(T) total of the doubling copies instead of O(T²).
///
/// Clones share the `Arc`-backed buffers: a clone is a read-only snapshot
/// only while nobody appends to it.  Appending to any clone rewrites rows
/// the other clones still read — truncating a clone and appending then
/// corrupts the original's history — so fork session state by building
/// fresh caches, never by cloning; the loaders never clone layer state.
///
/// The rows are f32 unless the cache was built with a compressed
/// [`KvCacheType`] (CPU caches only; see [`crate::kv_compress`]): then `k`/`v`
/// hold f16 values or int8 codes, and Q8 keeps per-block scales beside them.
pub struct SeqKvCache {
    k: Tensor, // [b, n_kv, cap, dk]
    v: Tensor, // [b, n_kv, cap, dv]
    /// Q8 scales, `[b, n_kv, cap, q8_blocks(d)]` f32; `None` otherwise.
    k_scale: Option<Tensor>,
    v_scale: Option<Tensor>,
    /// The storage format actually in use.
    ty: KvCacheType,
    len: usize,
    #[cfg(feature = "cuda")]
    split_scratch: Option<CudaSplitScratch>,
    #[cfg(feature = "vulkan")]
    vulkan_split_scratch: Option<candle_core::vulkan_backend::VulkanSplitScratch>,
}

impl Clone for SeqKvCache {
    fn clone(&self) -> Self {
        Self {
            k: self.k.clone(),
            v: self.v.clone(),
            k_scale: self.k_scale.clone(),
            v_scale: self.v_scale.clone(),
            ty: self.ty,
            len: self.len,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        }
    }
}

/// One layer's optional KV cache, created on the layer's first forward.
pub type KvCache = Option<SeqKvCache>;

/// Capacity floor for a freshly created cache: the first block reserves
/// twice its length (room for the first decode steps), but at least this
/// many rows, and growth doubles from there — so a short session does not
/// reserve a fixed context per layer.
const KV_CACHE_MIN_CAP: usize = 16;

/// Keep only the first `keep` cached positions; `keep == 0` drops the cache.
/// The buffers stay allocated (subsequent appends overwrite the freed tail),
/// so truncation copies nothing.
pub fn truncate_kv(kv_cache: &mut KvCache, keep: usize) {
    match kv_cache {
        Some(_) if keep == 0 => *kv_cache = None,
        Some(cache) => cache.len = cache.len.min(keep),
        None => {}
    }
}

/// A detached copy of the first `keep` cached positions on `device`: fresh
/// buffers sized to exactly those rows, so appends to the copy or to the
/// original never disturb the other (a plain clone shares the buffers; see
/// [`SeqKvCache`]).  `None` when nothing is cached or `keep == 0`.
pub fn fork_kv(kv_cache: &KvCache, keep: usize, device: &Device) -> Result<KvCache> {
    match kv_cache {
        Some(cache) if keep > 0 => cache.fork(keep, device).map(Some),
        _ => Ok(None),
    }
}

/// Bytes the cache's cached rows hold: what [`fork_kv`] copies (a live cache's
/// buffers have room for more rows, which a fork leaves behind).
pub fn kv_bytes(kv_cache: &KvCache) -> u64 {
    kv_cache.as_ref().map_or(0, |c| {
        let rows = |t: &Tensor| {
            let cap = t.dims().get(2).copied().unwrap_or(0).max(1) as u64;
            tensor_bytes(t) * c.len.min(cap as usize) as u64 / cap
        };
        let scales = |t: &Option<Tensor>| t.as_ref().map_or(0, rows);
        rows(&c.k) + rows(&c.v) + scales(&c.k_scale) + scales(&c.v_scale)
    })
}

/// A copy of `t` in a buffer of exactly its own size.  `Tensor::copy` (and
/// `to_device`) carry a view's whole backing storage along, so a cut-down
/// view copied that way would keep the full buffer alive.
pub fn compact_copy(t: &Tensor) -> Result<Tensor> {
    if !t.is_contiguous() {
        // A strided copy into a fresh buffer of `t`'s size.
        return t.contiguous();
    }
    let out = Tensor::zeros(t.shape(), t.dtype(), t.device())?;
    out.slice_set(t, 0, 0)?;
    Ok(out)
}

/// The first `keep` rows (dim 0) of `t` on `device`: shared when that is all
/// of `t` and it is already there, else in a buffer of their own (see
/// [`compact_copy`]).
pub fn rows_on(t: &Tensor, keep: usize, device: &Device) -> Result<Tensor> {
    if t.dim(0)? <= keep {
        return crate::native_session::tensor_on(t, device);
    }
    let rows = compact_copy(&t.narrow(0, 0, keep)?)?;
    if rows.device().same_device(device) {
        Ok(rows)
    } else {
        rows.to_device(device)
    }
}

/// Bytes a tensor's elements occupy.
pub fn tensor_bytes(t: &Tensor) -> u64 {
    (t.elem_count() * t.dtype().size_in_bytes()) as u64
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

#[cfg(all(feature = "vulkan", test))]
thread_local! {
    static VULKAN_SDPA_DISPATCHES: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(feature = "cuda")]
fn q8_kv_scales(cache: &SeqKvCache) -> Option<(&Tensor, &Tensor)> {
    if cache.ty == KvCacheType::Q8
        && cache.k.dtype() == DType::U8
        && cache.v.dtype() == DType::U8
    {
        match (&cache.k_scale, &cache.v_scale) {
            (Some(ks), Some(vs))
                if ks.dtype() == DType::F32
                    && vs.dtype() == DType::F32
                    && ks.is_contiguous()
                    && vs.is_contiguous() =>
            {
                Some((ks, vs))
            }
            _ => None,
        }
    } else {
        None
    }
}

#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn cached_attention_vulkan_decode(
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
fn cached_attention_vulkan_prefill(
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
fn cached_attention_metal_sdpa_q8(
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
fn cached_attention_metal_sdpa(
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

#[cfg(feature = "cuda")]
struct CudaSplitScratch {
    device_id: candle_core::cuda_backend::DeviceId,
    stream_ptr: usize,
    thread_id: std::thread::ThreadId,
    ml: candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    v: candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    ml_cap: usize,
    v_cap: usize,
}

#[cfg(all(feature = "cuda", test))]
thread_local! {
    static CUDA_SPLIT_SCRATCH_ALLOCS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(feature = "cuda")]
fn split_scratch_lens(b: usize, n_head: usize, n_splits: usize, dv: usize) -> (usize, usize) {
    if n_splits > 1 {
        (
            (b * n_head * n_splits * 2).max(2),
            (b * n_head * n_splits * dv).max(1),
        )
    } else {
        (2, 1)
    }
}

#[cfg(feature = "cuda")]
fn select_gqa_decode_tile(b: usize, n_head: usize, n_kv: usize, seq_total: usize) -> usize {
    let rep = n_head / n_kv;
    if rep <= 1 {
        return 1;
    }
    // For single-request short contexts that fit comfortably in L2, keep one
    // query head per CTA so all `n_head` CTAs fill SMs without split-K launch
    // overhead. At longer contexts or batched decode (`b >= 2`), group query
    // heads sharing one KV head into the same CTA so each K/V row is read once
    // instead of `rep` times.
    if b == 1 && seq_total <= 512 {
        return 1;
    }
    if rep >= 5 { 8 } else { 4 }
}

#[cfg(feature = "cuda")]
fn gqa_decode_grid_x(n_head: usize, n_kv: usize, g_tile: usize) -> usize {
    if g_tile <= 1 {
        n_head
    } else {
        let rep = n_head / n_kv;
        n_kv * rep.div_ceil(g_tile)
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_gqa_decode_split(
    dev: &candle_core::CudaDevice,
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    b: usize,
    n_head: usize,
    n_kv: usize,
    pos_arg: GqaPosArg<'_>,
    dk: usize,
    dv: usize,
    g_tile: usize,
    n_splits: usize,
    scale: f32,
    ml_buf: &mut candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    pv_buf: &mut candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{kernels, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::CudaStorage;

    if n_kv == 0 || n_head == 0 || !n_head.is_multiple_of(n_kv) {
        bail!("fused GQA decode requires n_head ({n_head}) % n_kv ({n_kv}) == 0");
    }
    if dk == 0 || dv == 0 || dk > 256 || dv > 256 {
        bail!("fused GQA decode supports 1..=256 head dims, got dk={dk}, dv={dv}");
    }
    if !k_buf.is_contiguous() || !v_buf.is_contiguous() {
        bail!("fused GQA decode requires contiguous K and V cache buffers");
    }
    let cap = k_buf.dim(2)?;
    if v_buf.dim(2)? != cap || q.dim(0)? != b || k_buf.dim(0)? != b || v_buf.dim(0)? != b {
        bail!(
            "mismatched batch or KV cache capacity for fused GQA decode: b={b}, q={:?}, k={:?}, v={:?}",
            q.dims(),
            k_buf.dims(),
            v_buf.dims()
        );
    }
    let q = q.contiguous()?;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_buf.storage_and_layout();
    let (vs, vl) = v_buf.storage_and_layout();
    let (Storage::Cuda(qs), Storage::Cuda(ks), Storage::Cuda(vs)) = (&*qs, &*ks, &*vs) else {
        bail!("expected CUDA storage for fused GQA decode attention");
    };
    if k_buf.dtype() != v_buf.dtype() {
        bail!(
            "mismatched KV cache dtypes for fused GQA decode: k={:?}, v={:?}",
            k_buf.dtype(),
            v_buf.dtype()
        );
    }
    let qv = qs.as_cuda_slice::<f32>()?.slice(ql.start_offset()..);
    let (need_ml, need_v) = split_scratch_lens(b, n_head, n_splits, dv);
    let d128 = dk <= 128 && dv <= 128;
    let (kname, eff_tile) = match (k_buf.dtype(), &pos_arg, g_tile, d128) {
        (DType::F32, GqaPosArg::Device(_), _, _) => ("gqa_decode_split_pos_f32", 1),
        (DType::F16, GqaPosArg::Device(_), _, _) => ("gqa_decode_split_pos_f16", 1),
        (DType::F32, GqaPosArg::Host(_), 1, _) => ("gqa_decode_split_f32", 1),
        (DType::F32, GqaPosArg::Host(_), 4, true) => ("gqa_decode_split_g4_d128_f32", 4),
        (DType::F32, GqaPosArg::Host(_), 4, false) => ("gqa_decode_split_g4_f32", 4),
        (DType::F32, GqaPosArg::Host(_), 8, true) => ("gqa_decode_split_g8_d128_f32", 8),
        (DType::F32, GqaPosArg::Host(_), 8, false) => ("gqa_decode_split_g8_f32", 8),
        (DType::F16, GqaPosArg::Host(_), 1, _) => ("gqa_decode_split_f16", 1),
        (DType::F16, GqaPosArg::Host(_), 4, true) => ("gqa_decode_split_g4_d128_f16", 4),
        (DType::F16, GqaPosArg::Host(_), 4, false) => ("gqa_decode_split_g4_f16", 4),
        (DType::F16, GqaPosArg::Host(_), 8, true) => ("gqa_decode_split_g8_d128_f16", 8),
        (DType::F16, GqaPosArg::Host(_), 8, false) => ("gqa_decode_split_g8_f16", 8),
        (dt, _, _, _) => bail!("unsupported KV cache dtype/tile for fused GQA decode: {dt:?}, g_tile={g_tile}"),
    };
    let grid_x = gqa_decode_grid_x(n_head, n_kv, eff_tile);

    // SAFETY: kernel writes every element in 0..b * n_head * dv before use.
    let mut out = unsafe { dev.alloc::<f32>(b * n_head * dv)? };
    {
        let mut ml_view = ml_buf.slice_mut(0..need_ml);
        let mut pv_view = pv_buf.slice_mut(0..need_v);
        let cfg = LaunchConfig {
            grid_dim: (grid_x as u32, n_splits as u32, b as u32),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_func(kname, &kernels::MLP_OPS)?;
        let host_seq = match pos_arg {
            GqaPosArg::Host(seq_total) => seq_total,
            GqaPosArg::Device(_) => 0,
        };
        let mut args = func.builder();
        args.arg(&qv);
        match k_buf.dtype() {
            DType::F32 => {
                let kv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
                let vv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
                args.arg(&kv).arg(&vv);
                args.arg(&mut out)
                    .arg(&mut ml_view)
                    .arg(&mut pv_view)
                    .arg(&n_head)
                    .arg(&n_kv);
                match pos_arg {
                    GqaPosArg::Host(_) => {
                        args.arg(&host_seq);
                    }
                    GqaPosArg::Device(pos_dev) => {
                        args.arg(pos_dev);
                    }
                }
                args.arg(&cap)
                    .arg(&dk)
                    .arg(&dv)
                    .arg(&n_splits)
                    .arg(&scale);
                // SAFETY: dimensions validated (`dk <= 256`, `dv <= 256`, `seq_len == 1`).
                unsafe { args.launch(cfg) }.w()?;
            }
            DType::F16 => {
                let kv = ks.as_cuda_slice::<half::f16>()?.slice(kl.start_offset()..);
                let vv = vs.as_cuda_slice::<half::f16>()?.slice(vl.start_offset()..);
                args.arg(&kv).arg(&vv);
                args.arg(&mut out)
                    .arg(&mut ml_view)
                    .arg(&mut pv_view)
                    .arg(&n_head)
                    .arg(&n_kv);
                match pos_arg {
                    GqaPosArg::Host(_) => {
                        args.arg(&host_seq);
                    }
                    GqaPosArg::Device(pos_dev) => {
                        args.arg(pos_dev);
                    }
                }
                args.arg(&cap)
                    .arg(&dk)
                    .arg(&dv)
                    .arg(&n_splits)
                    .arg(&scale);
                // SAFETY: dimensions validated (`dk <= 256`, `dv <= 256`, `seq_len == 1`).
                unsafe { args.launch(cfg) }.w()?;
            }
            dt => bail!("unsupported KV cache dtype for fused GQA decode: {dt:?}"),
        }
    }
    if n_splits > 1 {
        let ml_in = ml_buf.slice(0..need_ml);
        let pv_in = pv_buf.slice(0..need_v);
        let reduce = dev.get_or_load_func("gqa_decode_reduce_f32", &kernels::MLP_OPS)?;
        let cfg = LaunchConfig {
            grid_dim: (n_head as u32, 1, b as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = reduce.builder();
        args.arg(&ml_in)
            .arg(&pv_in)
            .arg(&mut out)
            .arg(&n_head)
            .arg(&n_splits)
            .arg(&dv);
        // SAFETY: `partial_ml` and `partial_v` populated by the preceding launch.
        unsafe { args.launch(cfg) }.w()?;
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        candle_core::Shape::from((b, 1, n_head * dv)),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_gqa_decode_split_q8(
    dev: &candle_core::CudaDevice,
    q: &Tensor,
    k_buf: &Tensor,
    k_scale: &Tensor,
    v_buf: &Tensor,
    v_scale: &Tensor,
    n_head: usize,
    n_kv: usize,
    pos_arg: GqaPosArg<'_>,
    dk: usize,
    dv: usize,
    n_splits: usize,
    scale: f32,
    ml_buf: &mut candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    pv_buf: &mut candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{kernels, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::CudaStorage;

    let cap = k_buf.dim(2)?;
    let v_cap = v_buf.dim(2)?;
    if v_cap != cap {
        bail!(
            "Q8 KV cache capacity mismatch: k_cap={cap}, v_cap={v_cap}"
        );
    }
    let k_nb = q8_blocks(dk);
    let v_nb = q8_blocks(dv);
    if k_scale.dims() != [k_buf.dim(0)?, n_kv, cap, k_nb]
        || v_scale.dims() != [v_buf.dim(0)?, n_kv, v_cap, v_nb]
    {
        bail!(
            "Q8 KV scale shape mismatch: k_scale={:?}, v_scale={:?}",
            k_scale.dims(),
            v_scale.dims()
        );
    }
    let q = q.contiguous()?;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_buf.storage_and_layout();
    let (kss, ksl) = k_scale.storage_and_layout();
    let (vs, vl) = v_buf.storage_and_layout();
    let (vss, vsl) = v_scale.storage_and_layout();
    let (
        Storage::Cuda(qs),
        Storage::Cuda(ks),
        Storage::Cuda(kss),
        Storage::Cuda(vs),
        Storage::Cuda(vss),
    ) = (&*qs, &*ks, &*kss, &*vs, &*vss)
    else {
        bail!("expected CUDA storage for fused Q8 GQA decode attention");
    };
    let qv = qs.as_cuda_slice::<f32>()?.slice(ql.start_offset()..);
    let kv = ks.as_cuda_slice::<u8>()?.slice(kl.start_offset()..);
    let ksv = kss.as_cuda_slice::<f32>()?.slice(ksl.start_offset()..);
    let vv = vs.as_cuda_slice::<u8>()?.slice(vl.start_offset()..);
    let vsv = vss.as_cuda_slice::<f32>()?.slice(vsl.start_offset()..);
    let (need_ml, need_v) = split_scratch_lens(1, n_head, n_splits, dv);

    // SAFETY: kernel writes every element in 0..n_head * dv before use.
    let mut out = unsafe { dev.alloc::<f32>(n_head * dv)? };
    {
        let mut ml_view = ml_buf.slice_mut(0..need_ml);
        let mut pv_view = pv_buf.slice_mut(0..need_v);
        let cfg = LaunchConfig {
            grid_dim: (n_head as u32, n_splits as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let kname = match &pos_arg {
            GqaPosArg::Host(_) => "gqa_decode_split_q8",
            GqaPosArg::Device(_) => "gqa_decode_split_pos_q8",
        };
        let func = dev.get_or_load_func(kname, &kernels::MLP_OPS)?;
        let host_seq = match pos_arg {
            GqaPosArg::Host(seq_total) => seq_total,
            GqaPosArg::Device(_) => 0,
        };
        let mut args = func.builder();
        args.arg(&qv)
            .arg(&kv)
            .arg(&ksv)
            .arg(&vv)
            .arg(&vsv)
            .arg(&mut out)
            .arg(&mut ml_view)
            .arg(&mut pv_view)
            .arg(&n_head)
            .arg(&n_kv);
        match pos_arg {
            GqaPosArg::Host(_) => {
                args.arg(&host_seq);
            }
            GqaPosArg::Device(pos_dev) => {
                args.arg(pos_dev);
            }
        }
        args.arg(&cap)
            .arg(&dk)
            .arg(&dv)
            .arg(&k_nb)
            .arg(&v_nb)
            .arg(&n_splits)
            .arg(&scale);
        // SAFETY: dimensions and scale shapes validated above.
        unsafe { args.launch(cfg) }.w()?;
    }
    if n_splits > 1 {
        let ml_in = ml_buf.slice(0..need_ml);
        let pv_in = pv_buf.slice(0..need_v);
        let reduce = dev.get_or_load_func("gqa_decode_reduce_f32", &kernels::MLP_OPS)?;
        let cfg = LaunchConfig {
            grid_dim: (n_head as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = reduce.builder();
        args.arg(&ml_in)
            .arg(&pv_in)
            .arg(&mut out)
            .arg(&n_head)
            .arg(&n_splits)
            .arg(&dv);
        // SAFETY: `partial_ml` and `partial_v` populated by the preceding launch.
        unsafe { args.launch(cfg) }.w()?;
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        candle_core::Shape::from((1, 1, n_head * dv)),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "cuda")]
enum GqaPosArg<'a> {
    Host(usize),
    Device(&'a candle_core::cuda_backend::cudarc::driver::CudaSlice<u32>),
}

/// Validate inputs shared by the CUDA, Metal, and Vulkan fused single-token
/// `qk_norm + rope + kv_append` paths (`b == 1, seq == 1`, `hd <= 256`,
/// even `hd` / `n_rot <= hd`).
#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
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
) -> Result<bool> {
    if hd == 0
        || hd > 256
        || !hd.is_multiple_of(2)
        || n_head == 0
        || n_kv == 0
        || !n_head.is_multiple_of(n_kv)
        || q_head_stride < hd
        || !device_ok
        || !k_in.device().same_device(q_in.device())
        || !v_in.device().same_device(q_in.device())
        || q_in.dtype() != DType::F32
        || k_in.dtype() != DType::F32
        || v_in.dtype() != DType::F32
        || !q_in.is_contiguous()
        || !k_in.is_contiguous()
        || !v_in.is_contiguous()
        || q_in.elem_count() < n_head.saturating_sub(1) * q_head_stride + hd
        || k_in.elem_count() != n_kv * hd
        || v_in.elem_count() != n_kv * hd
        || !rope.cos.is_contiguous()
        || !rope.sin.is_contiguous()
        || rope.cos.dtype() != DType::F32
        || rope.sin.dtype() != DType::F32
        || !rope.cos.device().same_device(q_in.device())
        || !rope.sin.device().same_device(q_in.device())
    {
        return Ok(false);
    }
    for norm in [q_norm, k_norm].into_iter().flatten() {
        let (w, _) = norm;
        if !w.is_contiguous()
            || w.dtype() != DType::F32
            || w.elem_count() != hd
            || !w.device().same_device(q_in.device())
        {
            return Ok(false);
        }
    }
    let n_rot = rope.n_rot()?;
    Ok(n_rot <= hd && n_rot.is_multiple_of(2))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn qk_norm_rope_inputs_eligible(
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
) -> Result<bool> {
    qk_norm_rope_inputs_eligible_on(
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
        q_in.device().is_cuda(),
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_qk_norm_rope_kv_append_cuda(
    kv: &mut SeqKvCache,
    q_in: &Tensor,
    k_in: &Tensor,
    v_in: &Tensor,
    q_norm: Option<(&Tensor, f32)>,
    k_norm: Option<(&Tensor, f32)>,
    rope: &Rope,
    pos_arg: GqaPosArg<'_>,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    q_head_stride: usize,
) -> Result<Option<Tensor>> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{kernels, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::CudaStorage;

    if !q_in.device().is_cuda()
        || !qk_norm_rope_inputs_eligible(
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
    )? || kv.k.dtype() != kv.v.dtype()
        || !matches!(kv.k.dtype(), DType::F32 | DType::F16)
        || !kv.k.is_contiguous()
        || !kv.v.is_contiguous()
        || !kv.k.device().same_device(q_in.device())
    {
        return Ok(None);
    }
    let n_rot = rope.n_rot()?;
    let cap = kv.k.dim(2)?;
    if kv.k.dims() != [1, n_kv, cap, hd] || kv.v.dims() != [1, n_kv, cap, hd] {
        return Ok(None);
    }
    let (host_pos, is_pos_dev) = match pos_arg {
        GqaPosArg::Host(p) => {
            if p >= cap || p >= rope.max_seq()? {
                return Ok(None);
            }
            (p, false)
        }
        GqaPosArg::Device(_) => (0usize, true),
    };

    let dev = q_in.device().as_cuda_device()?;
    let kname = match (kv.k.dtype(), is_pos_dev) {
        (DType::F32, false) => "qk_norm_rope_kv_append_f32",
        (DType::F32, true) => "qk_norm_rope_kv_append_pos_f32",
        (DType::F16, false) => "qk_norm_rope_kv_append_f16",
        (DType::F16, true) => "qk_norm_rope_kv_append_pos_f16",
        _ => unreachable!(),
    };
    let func = dev.get_or_load_func(kname, &kernels::MLP_OPS)?;
    // SAFETY: kernel writes every element in 0..n_head * hd before return.
    let mut q_out = unsafe { dev.alloc::<f32>(n_head * hd)? };

    let (qs, ql) = q_in.storage_and_layout();
    let (ks, kl) = k_in.storage_and_layout();
    let (vs, vl) = v_in.storage_and_layout();
    let (cs, cl) = rope.cos.storage_and_layout();
    let (ss, sl) = rope.sin.storage_and_layout();
    let (mut kds, kdl) = kv.k.storage_mut_and_layout();
    let (mut vds, vdl) = kv.v.storage_mut_and_layout();
    let qn_guard = q_norm.map(|(w, _)| w.storage_and_layout());
    let kn_guard = k_norm.map(|(w, _)| w.storage_and_layout());
    let q_eps = q_norm.map_or(0.0f32, |(_, e)| e);
    let k_eps = k_norm.map_or(0.0f32, |(_, e)| e);
    let interleaved: i32 = i32::from(rope.style == RopeStyle::Interleaved);

    let (
        Storage::Cuda(qs),
        Storage::Cuda(ks),
        Storage::Cuda(vs),
        Storage::Cuda(cs),
        Storage::Cuda(ss),
        Storage::Cuda(kds),
        Storage::Cuda(vds),
    ) = (&*qs, &*ks, &*vs, &*cs, &*ss, &mut *kds, &mut *vds)
    else {
        return Ok(None);
    };
    let qv = qs.as_cuda_slice::<f32>()?.slice(ql.start_offset()..);
    let kv_in = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
    let vv_in = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
    let cv = cs.as_cuda_slice::<f32>()?.slice(cl.start_offset()..);
    let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
    let qn_view = match &qn_guard {
        Some((s, l)) => match &**s {
            Storage::Cuda(cs) => Some(cs.as_cuda_slice::<f32>()?.slice(l.start_offset()..)),
            _ => return Ok(None),
        },
        None => None,
    };
    let kn_view = match &kn_guard {
        Some((s, l)) => match &**s {
            Storage::Cuda(cs) => Some(cs.as_cuda_slice::<f32>()?.slice(l.start_offset()..)),
            _ => return Ok(None),
        },
        None => None,
    };
    let null_ptr: u64 = 0;
    let cfg = LaunchConfig {
        grid_dim: ((n_head + n_kv) as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&qv).arg(&kv_in).arg(&vv_in);
    match &qn_view {
        Some(v) => {
            args.arg(v);
        }
        None => {
            args.arg(&null_ptr);
        }
    }
    match &kn_view {
        Some(v) => {
            args.arg(v);
        }
        None => {
            args.arg(&null_ptr);
        }
    }
    args.arg(&cv).arg(&sv);
    match pos_arg {
        GqaPosArg::Host(_) => {
            args.arg(&host_pos);
        }
        GqaPosArg::Device(pos_dev) => {
            args.arg(pos_dev);
        }
    }
    args.arg(&mut q_out);
    match kv.k.dtype() {
        DType::F32 => {
            let mut kdv = kds.as_cuda_slice_mut::<f32>()?.slice_mut(kdl.start_offset()..);
            let mut vdv = vds.as_cuda_slice_mut::<f32>()?.slice_mut(vdl.start_offset()..);
            args.arg(&mut kdv)
                .arg(&mut vdv)
                .arg(&n_head)
                .arg(&n_kv)
                .arg(&cap)
                .arg(&hd)
                .arg(&q_head_stride)
                .arg(&n_rot)
                .arg(&interleaved)
                .arg(&q_eps)
                .arg(&k_eps);
            // SAFETY: shapes, alignments, dtypes, and capacities validated above.
            unsafe { args.launch(cfg) }.w()?;
        }
        DType::F16 => {
            let mut kdv = kds
                .as_cuda_slice_mut::<half::f16>()?
                .slice_mut(kdl.start_offset()..);
            let mut vdv = vds
                .as_cuda_slice_mut::<half::f16>()?
                .slice_mut(vdl.start_offset()..);
            args.arg(&mut kdv)
                .arg(&mut vdv)
                .arg(&n_head)
                .arg(&n_kv)
                .arg(&cap)
                .arg(&hd)
                .arg(&q_head_stride)
                .arg(&n_rot)
                .arg(&interleaved)
                .arg(&q_eps)
                .arg(&k_eps);
            // SAFETY: shapes, alignments, dtypes, and capacities validated above.
            unsafe { args.launch(cfg) }.w()?;
        }
        _ => unreachable!(),
    }

    Ok(Some(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(q_out, dev.clone())),
        candle_core::Shape::from((1, n_head, 1, hd)),
        BackpropOp::none(),
        false,
    )))
}

/// Device-position-indirect fused `qk_norm + rope + kv_append` for CUDA Graph
/// capture/replay. Does not modify `kv.len`; caller reserves before and
/// advances after.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn qk_norm_rope_kv_append_cuda_pos(
    kv: &mut SeqKvCache,
    q_in: &Tensor,
    k_in: &Tensor,
    v_in: &Tensor,
    q_norm: Option<(&Tensor, f32)>,
    k_norm: Option<(&Tensor, f32)>,
    rope: &Rope,
    pos_dev: &candle_core::cuda_backend::cudarc::driver::CudaSlice<u32>,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    q_head_stride: usize,
) -> Result<Option<Tensor>> {
    launch_qk_norm_rope_kv_append_cuda(
        kv,
        q_in,
        k_in,
        v_in,
        q_norm,
        k_norm,
        rope,
        GqaPosArg::Device(pos_dev),
        n_head,
        n_kv,
        hd,
        q_head_stride,
    )
}

/// Eager single-token CUDA decode fast path fusing `qk_norm + rope + kv_append`
/// into 1 launch, followed by `gqa_decode_split`. Returns `Ok(None)` without
/// mutating `kv_cache` when ineligible so callers fall back cleanly.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cached_attention_cuda_decode_qk_fused(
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
    if ty == KvCacheType::Q8
        || !q_in.device().is_cuda()
        || offset >= rope.max_seq()?
        || !qk_norm_rope_inputs_eligible(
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
        )?
    {
        return Ok(None);
    }
    match kv_cache.as_ref() {
        None if offset != 0 => return Ok(None),
        Some(c)
            if c.len != offset
                || !matches!(c.k.dtype(), DType::F32 | DType::F16)
                || c.k.dtype() != c.v.dtype()
                || !c.k.is_contiguous()
                || !c.v.is_contiguous()
                || !c.k.device().same_device(q_in.device())
                || c.k.dims() != [1, n_kv, c.k.dim(2)?, hd]
                || c.v.dims() != [1, n_kv, c.k.dim(2)?, hd] =>
        {
            return Ok(None);
        }
        _ => {}
    }
    if kv_cache.is_none() {
        let k_shape = k_in.reshape((1, n_kv, 1, hd))?;
        let v_shape = v_in.reshape((1, n_kv, 1, hd))?;
        *kv_cache = Some(SeqKvCache::new_typed(&k_shape, &v_shape, ty)?);
    }
    let cache = kv_cache.as_mut().expect("cache just built");
    cache.reserve(1)?;
    let Some(q_roped) = launch_qk_norm_rope_kv_append_cuda(
        cache,
        q_in,
        k_in,
        v_in,
        q_norm,
        k_norm,
        rope,
        GqaPosArg::Host(offset),
        n_head,
        n_kv,
        hd,
        q_head_stride,
    )?
    else {
        return Ok(None);
    };
    cache.advance(1);
    let seq_total = cache.len;
    let out = cached_attention_cuda_decode(
        &q_roped,
        &cache.k,
        &cache.v,
        None,
        &mut cache.split_scratch,
        1,
        n_head,
        n_kv,
        seq_total,
        hd,
        hd,
        softmax_scale as f32,
    )?;
    Ok(Some(out))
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
        )?
    {
        return Ok(None);
    }
    let nb = q8_blocks(hd);
    match kv_cache.as_ref() {
        None if offset != 0 => return Ok(None),
        Some(c) => {
            let cap = c.k.dim(2)?;
            let dtype_ok = match c.ty {
                KvCacheType::F32 => c.k.dtype() == DType::F32 && c.v.dtype() == DType::F32,
                KvCacheType::F16 => c.k.dtype() == DType::F16 && c.v.dtype() == DType::F16,
                KvCacheType::Q8 => {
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
    let cap = cache.k.dim(2)?;
    if offset >= cap {
        return Ok(None);
    }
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
    match kv_cache.as_ref() {
        None if offset != 0 => return Ok(None),
        Some(c)
            if c.len != offset
                || !matches!(c.k.dtype(), DType::F32 | DType::F16)
                || c.k.dtype() != c.v.dtype()
                || !c.k.is_contiguous()
                || !c.v.is_contiguous()
                || !c.k.device().same_device(q_in.device())
                || c.k.dims() != [1, n_kv, c.k.dim(2)?, hd]
                || c.v.dims() != [1, n_kv, c.k.dim(2)?, hd] =>
        {
            return Ok(None);
        }
        _ => {}
    }
    if kv_cache.is_none() {
        let k_shape = k_in.reshape((1, n_kv, 1, hd))?;
        let v_shape = v_in.reshape((1, n_kv, 1, hd))?;
        *kv_cache = Some(SeqKvCache::new_typed(&k_shape, &v_shape, ty)?);
    }
    let cache = kv_cache.as_mut().expect("cache just built");
    if cache.k.dtype() == DType::F16
        && (!cache.k.layout().start_offset().is_multiple_of(2)
            || !cache.v.layout().start_offset().is_multiple_of(2))
    {
        return Ok(None);
    }
    cache.reserve(1)?;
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

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cached_attention_cuda_decode_pos(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    kv_scales: Option<(&Tensor, &Tensor)>,
    n_head: usize,
    n_kv: usize,
    pos_dev: &candle_core::cuda_backend::cudarc::driver::CudaSlice<u32>,
    n_splits: usize,
    dk: usize,
    dv: usize,
    scale: f32,
    ml_scratch: &mut candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    v_scratch: &mut candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
) -> Result<Tensor> {
    let dev = q.device().as_cuda_device()?;
    if let Some((ks, vs)) = kv_scales {
        launch_gqa_decode_split_q8(
            dev,
            q,
            k_buf,
            ks,
            v_buf,
            vs,
            n_head,
            n_kv,
            GqaPosArg::Device(pos_dev),
            dk,
            dv,
            n_splits,
            scale,
            ml_scratch,
            v_scratch,
        )
    } else {
        launch_gqa_decode_split(
            dev,
            q,
            k_buf,
            v_buf,
            1,
            n_head,
            n_kv,
            GqaPosArg::Device(pos_dev),
            dk,
            dv,
            1,
            n_splits,
            scale,
            ml_scratch,
            v_scratch,
        )
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cached_attention_cuda_decode(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    kv_scales: Option<(&Tensor, &Tensor)>,
    scratch: &mut Option<CudaSplitScratch>,
    b: usize,
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Result<Tensor> {
    let dev = q.device().as_cuda_device()?;
    let g_tile = if kv_scales.is_some() {
        1
    } else {
        select_gqa_decode_tile(b, n_head, n_kv, seq_total)
    };
    let grid_x = gqa_decode_grid_x(n_head, n_kv, g_tile);
    let total_blocks_x = b * grid_x;
    let n_splits = if seq_total <= 128 {
        1
    } else if b == 1 && g_tile == 1 {
        256usize
            .div_ceil(n_head)
            .clamp(2, 32)
            .min(seq_total.div_ceil(64))
            .max(1)
    } else {
        let target = 256usize.div_ceil(total_blocks_x);
        if target <= 1 {
            if seq_total >= 1024 {
                seq_total.div_ceil(1024).clamp(2, 8)
            } else {
                1
            }
        } else {
            target.clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
        }
    };
    let (need_ml, need_v) = split_scratch_lens(b, n_head, n_splits, dv);

    let stream_ptr = dev.cuda_stream().cu_stream() as usize;
    let thread_id = std::thread::current().id();
    let reuse = scratch.as_ref().is_some_and(|s| {
        s.device_id == dev.id()
            && s.stream_ptr == stream_ptr
            && s.thread_id == thread_id
            && s.ml_cap >= need_ml
            && s.v_cap >= need_v
    });
    if !reuse {
        let (old_ml, old_v) = scratch
            .as_ref()
            .filter(|s| {
                s.device_id == dev.id()
                    && s.stream_ptr == stream_ptr
                    && s.thread_id == thread_id
            })
            .map_or((0, 0), |s| (s.ml_cap, s.v_cap));
        let ml_cap = need_ml.max(old_ml);
        let v_cap = need_v.max(old_v);
        // Allocate both buffers before replacing the existing entry so an error
        // leaves the previously cached scratch intact.
        // SAFETY: written completely before read on the ordered CUDA stream.
        let ml = unsafe { dev.alloc::<f32>(ml_cap)? };
        let v = unsafe { dev.alloc::<f32>(v_cap)? };
        #[cfg(test)]
        CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.set(c.get() + 1));
        *scratch = Some(CudaSplitScratch {
            device_id: dev.id(),
            stream_ptr,
            thread_id,
            ml,
            v,
            ml_cap,
            v_cap,
        });
    }
    let s_ref = scratch.as_mut().unwrap();
    if let Some((ks, vs)) = kv_scales {
        if b != 1 {
            bail!("batched Q8 CUDA decode (b={b}) is not yet supported");
        }
        launch_gqa_decode_split_q8(
            dev,
            q,
            k_buf,
            ks,
            v_buf,
            vs,
            n_head,
            n_kv,
            GqaPosArg::Host(seq_total),
            dk,
            dv,
            n_splits,
            scale,
            &mut s_ref.ml,
            &mut s_ref.v,
        )
    } else {
        launch_gqa_decode_split(
            dev,
            q,
            k_buf,
            v_buf,
            b,
            n_head,
            n_kv,
            GqaPosArg::Host(seq_total),
            dk,
            dv,
            g_tile,
            n_splits,
            scale,
            &mut s_ref.ml,
            &mut s_ref.v,
        )
    }
}

#[cfg(feature = "cuda")]
const FLASH_ATTN_TC_MIN_SEQ: usize = 32;

#[cfg(feature = "cuda")]
fn cuda_device_supports_flash_attn_tc(dev: &candle_core::CudaDevice) -> bool {
    use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute;
    use candle_core::cuda_backend::kernels;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<usize, bool>>> = OnceLock::new();
    let stream = dev.cuda_stream();
    let ctx = stream.context();
    let ordinal = ctx.ordinal();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&supported) = guard.get(&ordinal) {
            return supported;
        }
    }
    let ptx = kernels::FLASH_ATTN_TC.ptx();
    let ptx_has_kernels = [
        "flash_attn_tc_prefill_f32_d64",
        "flash_attn_tc_prefill_f32_d128",
        "flash_attn_tc_prefill_f32_d256",
        "flash_attn_tc_prefill_f16_d64",
        "flash_attn_tc_prefill_f16_d128",
        "flash_attn_tc_prefill_f16_d256",
        "flash_attn_tc_prefill_q8_d64",
        "flash_attn_tc_prefill_q8_d128",
        "flash_attn_tc_prefill_q8_d256",
    ]
    .iter()
    .all(|name| ptx.contains(name));
    let supported = ptx_has_kernels
        && ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .is_ok_and(|major| major >= 8)
        && dev
            .get_or_load_func("flash_attn_tc_prefill_f32_d64", &kernels::FLASH_ATTN_TC)
            .is_ok();
    if let Ok(mut guard) = cache.lock() {
        guard.insert(ordinal, supported);
    }
    supported
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cached_attention_cuda_flash_tc_prefill(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    kv_scales: Option<(&Tensor, &Tensor)>,
    n_head: usize,
    n_kv: usize,
    seq_len: usize,
    offset: usize,
    d: usize,
    scale: f32,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{kernels, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::CudaStorage;

    if !k_buf.is_contiguous() || !v_buf.is_contiguous() {
        bail!("flash_attn_tc requires contiguous K and V cache buffers");
    }
    if q.dim(0)? != 1 || k_buf.dim(0)? != 1 || v_buf.dim(0)? != 1 {
        bail!(
            "flash_attn_tc supports b == 1, got q={:?}, k={:?}, v={:?}",
            q.dims(),
            k_buf.dims(),
            v_buf.dims()
        );
    }
    let cap = k_buf.dim(2)?;
    let v_cap = v_buf.dim(2)?;
    let seq_total = offset
        .checked_add(seq_len)
        .ok_or_else(|| candle_core::Error::Msg("flash attention seq_total overflow".into()))?;
    if cap < seq_total || v_cap < seq_total || v_cap != cap {
        bail!(
            "flash attention KV cache cap ({cap}, {v_cap}) invalid for seq_total ({seq_total})"
        );
    }
    if n_kv == 0 || n_head == 0 || !n_head.is_multiple_of(n_kv) {
        bail!("flash attention requires n_head ({n_head}) % n_kv ({n_kv}) == 0");
    }
    if !matches!(d, 64 | 128 | 256) {
        bail!("flash_attn_tc supports dk == dv in {{64, 128, 256}}, got d={d}");
    }
    let is_q8 = kv_scales.is_some();
    let kv_dtype = k_buf.dtype();
    if is_q8 {
        if kv_dtype != DType::U8 || v_buf.dtype() != DType::U8 {
            bail!(
                "flash_attn_tc Q8 requires U8 K/V codes, got k={kv_dtype:?}, v={:?}",
                v_buf.dtype()
            );
        }
    } else if kv_dtype != v_buf.dtype() || !matches!(kv_dtype, DType::F32 | DType::F16) {
        bail!(
            "flash attention requires matching F32 or F16 KV dtypes, got k={kv_dtype:?}, v={:?}",
            v_buf.dtype()
        );
    }
    let dev = q.device().as_cuda_device()?;
    let q = q.contiguous()?;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_buf.storage_and_layout();
    let (vs, vl) = v_buf.storage_and_layout();
    let (Storage::Cuda(qs), Storage::Cuda(ks), Storage::Cuda(vs)) = (&*qs, &*ks, &*vs) else {
        bail!("expected CUDA storage for flash_attn_tc_prefill");
    };
    let qv = qs.as_cuda_slice::<f32>()?.slice(ql.start_offset()..);

    let kname: &str = match (is_q8, kv_dtype, d) {
        (true, _, 64) => "flash_attn_tc_prefill_q8_d64",
        (true, _, 128) => "flash_attn_tc_prefill_q8_d128",
        (true, _, 256) => "flash_attn_tc_prefill_q8_d256",
        (false, DType::F32, 64) => "flash_attn_tc_prefill_f32_d64",
        (false, DType::F32, 128) => "flash_attn_tc_prefill_f32_d128",
        (false, DType::F32, 256) => "flash_attn_tc_prefill_f32_d256",
        (false, DType::F16, 64) => "flash_attn_tc_prefill_f16_d64",
        (false, DType::F16, 128) => "flash_attn_tc_prefill_f16_d128",
        (false, DType::F16, 256) => "flash_attn_tc_prefill_f16_d256",
        _ => unreachable!(),
    };
    const WARPS: usize = 4;
    const BLOCK_M: usize = WARPS * 16;
    let rep = n_head / n_kv;
    let total_qr = seq_len * rep;
    let grid_x = total_qr.div_ceil(BLOCK_M) as u32;
    // D=64/128 keep Q in registers and overlap s_q with [s_k, s_v] (BC=64);
    // D=256 keeps s_q in smem and streams K then V through a shared [32, 256] tile (48 KiB).
    let shared_mem_bytes = if d == 256 {
        ((BLOCK_M + 32) * d * std::mem::size_of::<u16>()) as u32
    } else {
        (BLOCK_M.max(2 * 64) * d * std::mem::size_of::<u16>()) as u32
    };

    let func = dev.get_or_load_func(kname, &kernels::FLASH_ATTN_TC)?;
    // SAFETY: kernel writes every element in 0..seq_len * n_head * d before use.
    let mut out = unsafe { dev.alloc::<f32>(seq_len * n_head * d)? };
    let cfg = LaunchConfig {
        grid_dim: (grid_x, n_kv as u32, 1),
        block_dim: ((WARPS * 32) as u32, 1, 1),
        shared_mem_bytes,
    };
    let mut args = func.builder();
    args.arg(&qv);
    if let Some((k_scale, v_scale)) = kv_scales {
        let nb = q8_blocks(d);
        debug_assert_eq!(nb, d / 32);
        if !k_scale.is_contiguous() || !v_scale.is_contiguous() {
            bail!("flash_attn_tc Q8 requires contiguous K and V scale tensors");
        }
        if k_scale.dims() != [k_buf.dim(0)?, n_kv, cap, nb]
            || v_scale.dims() != [v_buf.dim(0)?, n_kv, v_cap, nb]
        {
            bail!(
                "Q8 KV scale shape mismatch in flash_attn_tc_prefill: k_scale={:?}, v_scale={:?}",
                k_scale.dims(),
                v_scale.dims()
            );
        }
        let (kss, ksl) = k_scale.storage_and_layout();
        let (vss, vsl) = v_scale.storage_and_layout();
        let (Storage::Cuda(kss), Storage::Cuda(vss)) = (&*kss, &*vss) else {
            bail!("expected CUDA scale storage for flash_attn_tc_prefill_q8");
        };
        let kv = ks.as_cuda_slice::<u8>()?.slice(kl.start_offset()..);
        let ksv = kss.as_cuda_slice::<f32>()?.slice(ksl.start_offset()..);
        let vv = vs.as_cuda_slice::<u8>()?.slice(vl.start_offset()..);
        let vsv = vss.as_cuda_slice::<f32>()?.slice(vsl.start_offset()..);
        args.arg(&kv)
            .arg(&ksv)
            .arg(&vv)
            .arg(&vsv)
            .arg(&mut out)
            .arg(&n_head)
            .arg(&n_kv)
            .arg(&seq_len)
            .arg(&offset)
            .arg(&cap)
            .arg(&scale);
        // SAFETY: shapes, head dims, scale shapes, alignment, and capacity validated above.
        unsafe { args.launch(cfg) }.w()?;
    } else {
        match kv_dtype {
            DType::F32 => {
                let kv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
                let vv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
                args.arg(&kv)
                    .arg(&vv)
                    .arg(&mut out)
                    .arg(&n_head)
                    .arg(&n_kv)
                    .arg(&seq_len)
                    .arg(&offset)
                    .arg(&cap)
                    .arg(&scale);
                // SAFETY: shapes, head dims, alignment, and capacity validated above.
                unsafe { args.launch(cfg) }.w()?;
            }
            DType::F16 => {
                let kv = ks.as_cuda_slice::<half::f16>()?.slice(kl.start_offset()..);
                let vv = vs.as_cuda_slice::<half::f16>()?.slice(vl.start_offset()..);
                args.arg(&kv)
                    .arg(&vv)
                    .arg(&mut out)
                    .arg(&n_head)
                    .arg(&n_kv)
                    .arg(&seq_len)
                    .arg(&offset)
                    .arg(&cap)
                    .arg(&scale);
                // SAFETY: shapes, head dims, alignment, and capacity validated above.
                unsafe { args.launch(cfg) }.w()?;
            }
            dt => bail!("unsupported KV cache dtype for flash_attn_tc_prefill: {dt:?}"),
        }
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        candle_core::Shape::from((1, seq_len, n_head * d)),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "cuda")]
fn should_use_cuda_flash_attn_tc(
    dev: &candle_core::CudaDevice,
    seq_len: usize,
    dk: usize,
    dv: usize,
) -> bool {
    seq_len >= FLASH_ATTN_TC_MIN_SEQ
        && dk == dv
        && matches!(dk, 64 | 128 | 256)
        && cuda_device_supports_flash_attn_tc(dev)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cached_attention_cuda_flash_prefill(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    kv_scales: Option<(&Tensor, &Tensor)>,
    n_head: usize,
    n_kv: usize,
    seq_len: usize,
    offset: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Result<Tensor> {
    if should_use_cuda_flash_attn_tc(q.device().as_cuda_device()?, seq_len, dk, dv) {
        return cached_attention_cuda_flash_tc_prefill(
            q, k_buf, v_buf, kv_scales, n_head, n_kv, seq_len, offset, dk, scale,
        );
    }
    cached_attention_cuda_flash_scalar_prefill(
        q, k_buf, v_buf, kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale,
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cached_attention_cuda_flash_scalar_prefill(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    kv_scales: Option<(&Tensor, &Tensor)>,
    n_head: usize,
    n_kv: usize,
    seq_len: usize,
    offset: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{kernels, WrapErr};
    use candle_core::op::BackpropOp;
    use candle_core::CudaStorage;

    let cap = k_buf.dim(2)?;
    let v_cap = v_buf.dim(2)?;
    let seq_total = offset
        .checked_add(seq_len)
        .ok_or_else(|| candle_core::Error::Msg("flash attention seq_total overflow".into()))?;
    if cap < seq_total || v_cap < seq_total || v_cap != cap {
        bail!(
            "flash attention KV cache cap ({cap}, {v_cap}) invalid for seq_total ({seq_total})"
        );
    }
    if n_kv == 0 || n_head == 0 || !n_head.is_multiple_of(n_kv) {
        bail!("flash attention requires n_head ({n_head}) % n_kv ({n_kv}) == 0");
    }
    if dk == 0 || dv == 0 || dk > 256 || dv > 256 {
        bail!("flash attention supports 1..=256 head dims, got dk={dk}, dv={dv}");
    }
    let is_q8 = kv_scales.is_some();
    let kv_dtype = k_buf.dtype();
    if is_q8 {
        if kv_dtype != DType::U8 || v_buf.dtype() != DType::U8 {
            bail!(
                "flash attention Q8 requires U8 K/V codes, got k={kv_dtype:?}, v={:?}",
                v_buf.dtype()
            );
        }
    } else if kv_dtype != v_buf.dtype() || !matches!(kv_dtype, DType::F32 | DType::F16) {
        bail!(
            "flash attention requires matching F32 or F16 KV dtypes, got k={kv_dtype:?}, v={:?}",
            v_buf.dtype()
        );
    }
    let dev = q.device().as_cuda_device()?;
    let q = q.contiguous()?;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_buf.storage_and_layout();
    let (vs, vl) = v_buf.storage_and_layout();
    let (Storage::Cuda(qs), Storage::Cuda(ks), Storage::Cuda(vs)) = (&*qs, &*ks, &*vs) else {
        bail!("expected CUDA storage for flash_attn_prefill");
    };
    let qv = qs.as_cuda_slice::<f32>()?.slice(ql.start_offset()..);

    let (kname, warps, r_rows, bc): (&str, usize, usize, usize) =
        match (is_q8, kv_dtype, dk <= 64 && dv <= 64, dk <= 128 && dv <= 128) {
            (true, _, true, _) => ("flash_attn_prefill_q8_d64", 4, 4, 32),
            (true, _, false, true) => ("flash_attn_prefill_q8_d128", 4, 4, 32),
            (true, _, false, false) => ("flash_attn_prefill_q8_d256", 4, 2, 16),
            (false, DType::F32, true, _) => ("flash_attn_prefill_f32_d64", 4, 4, 32),
            (false, DType::F32, false, true) => ("flash_attn_prefill_f32_d128", 4, 4, 32),
            (false, DType::F32, false, false) => ("flash_attn_prefill_f32_d256", 4, 2, 16),
            (false, DType::F16, true, _) => ("flash_attn_prefill_f16_d64", 4, 4, 32),
            (false, DType::F16, false, true) => ("flash_attn_prefill_f16_d128", 4, 4, 32),
            (false, DType::F16, false, false) => ("flash_attn_prefill_f16_d256", 4, 2, 16),
            _ => unreachable!(),
        };
    let rep = n_head / n_kv;
    let total_qr = seq_len * rep;
    let block_q = warps * r_rows;
    let grid_x = total_qr.div_ceil(block_q) as u32;
    let sk_stride = bc + 1;
    let sv_off = (dk * sk_stride + 3) & !3;
    let sq_off = sv_off + bc * dv;
    let shared_mem_bytes = ((sq_off + block_q * dk) * std::mem::size_of::<f32>()) as u32;

    let func = dev.get_or_load_func(kname, &kernels::FLASH_ATTN)?;
    // SAFETY: kernel writes every element in 0..seq_len * n_head * dv before use.
    let mut out = unsafe { dev.alloc::<f32>(seq_len * n_head * dv)? };
    let cfg = LaunchConfig {
        grid_dim: (grid_x, n_kv as u32, 1),
        block_dim: ((warps * 32) as u32, 1, 1),
        shared_mem_bytes,
    };
    let mut args = func.builder();
    args.arg(&qv);
    if let Some((k_scale, v_scale)) = kv_scales {
        let k_nb = q8_blocks(dk);
        let v_nb = q8_blocks(dv);
        if k_scale.dims() != [k_buf.dim(0)?, n_kv, cap, k_nb]
            || v_scale.dims() != [v_buf.dim(0)?, n_kv, v_cap, v_nb]
        {
            bail!(
                "Q8 KV scale shape mismatch in flash_attn_prefill: k_scale={:?}, v_scale={:?}",
                k_scale.dims(),
                v_scale.dims()
            );
        }
        let (kss, ksl) = k_scale.storage_and_layout();
        let (vss, vsl) = v_scale.storage_and_layout();
        let (Storage::Cuda(kss), Storage::Cuda(vss)) = (&*kss, &*vss) else {
            bail!("expected CUDA scale storage for flash_attn_prefill_q8");
        };
        let kv = ks.as_cuda_slice::<u8>()?.slice(kl.start_offset()..);
        let ksv = kss.as_cuda_slice::<f32>()?.slice(ksl.start_offset()..);
        let vv = vs.as_cuda_slice::<u8>()?.slice(vl.start_offset()..);
        let vsv = vss.as_cuda_slice::<f32>()?.slice(vsl.start_offset()..);
        args.arg(&kv)
            .arg(&ksv)
            .arg(&vv)
            .arg(&vsv)
            .arg(&mut out)
            .arg(&n_head)
            .arg(&n_kv)
            .arg(&seq_len)
            .arg(&offset)
            .arg(&cap)
            .arg(&dk)
            .arg(&dv)
            .arg(&k_nb)
            .arg(&v_nb)
            .arg(&scale);
        // SAFETY: shapes, head dims, scale shapes, and capacity validated above.
        unsafe { args.launch(cfg) }.w()?;
    } else {
        match kv_dtype {
            DType::F32 => {
                let kv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
                let vv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
                args.arg(&kv)
                    .arg(&vv)
                    .arg(&mut out)
                    .arg(&n_head)
                    .arg(&n_kv)
                    .arg(&seq_len)
                    .arg(&offset)
                    .arg(&cap)
                    .arg(&dk)
                    .arg(&dv)
                    .arg(&scale);
                // SAFETY: shapes, head dims, alignment, and capacity validated above.
                unsafe { args.launch(cfg) }.w()?;
            }
            DType::F16 => {
                let kv = ks.as_cuda_slice::<half::f16>()?.slice(kl.start_offset()..);
                let vv = vs.as_cuda_slice::<half::f16>()?.slice(vl.start_offset()..);
                args.arg(&kv)
                    .arg(&vv)
                    .arg(&mut out)
                    .arg(&n_head)
                    .arg(&n_kv)
                    .arg(&seq_len)
                    .arg(&offset)
                    .arg(&cap)
                    .arg(&dk)
                    .arg(&dv)
                    .arg(&scale);
                // SAFETY: shapes, head dims, alignment, and capacity validated above.
                unsafe { args.launch(cfg) }.w()?;
            }
            dt => bail!("unsupported KV cache dtype for flash_attn_prefill: {dt:?}"),
        }
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        candle_core::Shape::from((1, seq_len, n_head * dv)),
        BackpropOp::none(),
        false,
    ))
}

#[allow(clippy::too_many_arguments)]
fn cached_attention_gemm(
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

/// Fused single-token (`b = 1, seq_len = 1`) CPU GQA decode attention.
///
/// Streams each cached `K` and `V` row once across all `rep = n_head / n_kv`
/// query heads that share a KV head (cutting KV DRAM traffic by `rep`×),
/// computes softmax in-register / L1 without allocating intermediate tensors
/// or waking Candle's global rayon pool, and writes the `[1, 1, n_head * dv]`
/// output directly in final head order.
#[allow(clippy::too_many_arguments)]
fn cached_attention_cpu_decode(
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
    let rep = n_head / n_kv;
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

        let mut out = vec![0f32; n_head * dv];
        let out_ptr = crate::simd::DstPtr::new(&mut out);
        let dot = crate::simd::dot_fn();
        let axpy = crate::simd::axpy_fn();
        let parallel = n_kv > 1 && seq_total.saturating_mul(n_kv).saturating_mul(dk + dv) >= 65_536;

        crate::simd::for_each_head(n_kv, parallel, |kv| {
            // Row decode scratch for a compressed cache (f32 rows are
            // borrowed in place and never touch it).
            let mut k_buf = vec![0f32; if cache.ty.is_compressed() { dk } else { 0 }];
            let mut v_buf = vec![0f32; if cache.ty.is_compressed() { dv } else { 0 }];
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
                let q_row = &q_data[q_off + h0 * q_head_stride..q_off + h0 * q_head_stride + dk];
                for t in 0..seq_total {
                    let k_row = k_rows.row(k0 + t, dk, &mut k_buf);
                    scores[t] = dot(q_row, k_row) * scale;
                }
            } else {
                for t in 0..seq_total {
                    let k_row = k_rows.row(k0 + t, dk, &mut k_buf);
                    for r in 0..rep {
                        let q_start = q_off + (h0 + r) * q_head_stride;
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
    };
    Some(Tensor::from_vec(out, (1, 1, n_head * dv), q.device()))
}

/// Borrow a CPU cache buffer (and its Q8 scales) as [`KvRows`] of width `d`;
/// `None` when the storage does not match `ty`.
fn kv_rows<'a>(ty: KvCacheType, data: &'a Storage, scales: Option<&'a Storage>, d: usize) -> Option<KvRows<'a>> {
    match (ty, data, scales) {
        (KvCacheType::F32, Storage::Cpu(CpuStorage::F32(x)), None) => Some(KvRows::F32(x)),
        (KvCacheType::F16, Storage::Cpu(CpuStorage::F16(x)), None) => Some(KvRows::F16(x)),
        (KvCacheType::Q8, Storage::Cpu(CpuStorage::U8(codes)), Some(Storage::Cpu(CpuStorage::F32(scales)))) => {
            Some(KvRows::Q8 { codes, scales, nb: q8_blocks(d) })
        }
        _ => None,
    }
}

impl SeqKvCache {
    /// Create a cache sized for `k_new`/`v_new` (`[b, n_kv, seq, d]`); the
    /// caller appends positions through [`Self::append`].
    pub fn new(k_new: &Tensor, v_new: &Tensor) -> Result<Self> {
        Self::new_typed(k_new, v_new, KvCacheType::F32)
    }

    /// [`Self::new`] storing the rows as `ty`.  CPU, CUDA, Metal, and Vulkan
    /// support `F16` and `Q8`.  Any other
    /// combination keeps the inputs' dtype, as [`Self::new`] does (see
    /// [`crate::kv_compress`]).
    pub fn new_typed(k_new: &Tensor, v_new: &Tensor, ty: KvCacheType) -> Result<Self> {
        let (b, n_kv, seq, dk) = k_new.dims4()?;
        let (_, _, _, dv) = v_new.dims4()?;
        let dev = k_new.device();
        let supported_dev = dev.is_cpu()
            || (cfg!(feature = "cuda")
                && dev.is_cuda()
                && matches!(ty, KvCacheType::F16 | KvCacheType::Q8))
            || (cfg!(feature = "metal")
                && dev.is_metal()
                && matches!(ty, KvCacheType::F16 | KvCacheType::Q8))
            || (cfg!(feature = "vulkan")
                && dev.is_vulkan()
                && matches!(ty, KvCacheType::F16 | KvCacheType::Q8));
        let ty = if ty.is_compressed()
            && supported_dev
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
        {
            ty
        } else {
            if ty.is_compressed() {
                warn_kv_type_unsupported(ty, dev);
            }
            KvCacheType::F32
        };
        let cap = (seq * 2).max(KV_CACHE_MIN_CAP);
        let (k_dt, v_dt) = match ty {
            KvCacheType::F32 => (k_new.dtype(), v_new.dtype()),
            KvCacheType::F16 => (DType::F16, DType::F16),
            KvCacheType::Q8 => (DType::U8, DType::U8),
        };
        let scales = |d: usize| -> Result<Option<Tensor>> {
            match ty {
                KvCacheType::Q8 => Tensor::zeros((b, n_kv, cap, q8_blocks(d)), DType::F32, dev).map(Some),
                _ => Ok(None),
            }
        };
        Ok(Self {
            k: Tensor::zeros((b, n_kv, cap, dk), k_dt, dev)?,
            v: Tensor::zeros((b, n_kv, cap, dv), v_dt, dev)?,
            k_scale: scales(dk)?,
            v_scale: scales(dv)?,
            ty,
            len: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        })
    }

    /// The number of cached positions (the rows attention reads).
    pub fn len(&self) -> usize {
        self.len
    }

    /// The format the rows are stored in.
    pub fn cache_type(&self) -> KvCacheType {
        self.ty
    }

    /// The cached keys `[b, n_kv, len, dk]` and values `[b, n_kv, len, dv]`
    /// as f32: views of the buffers for an f32 cache, an expanded copy for a
    /// compressed one (dequantized on device for CUDA Q8 caches).
    fn f32_rows(&self) -> Result<(Tensor, Tensor)> {
        let seq = self.len;
        if !self.ty.is_compressed() {
            return Ok((self.k.narrow(2, 0, seq)?, self.v.narrow(2, 0, seq)?));
        }
        #[cfg(feature = "cuda")]
        if self.ty == KvCacheType::Q8 && self.k.device().is_cuda() {
            let k_sc = self
                .k_scale
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing k_scale".into()))?;
            let v_sc = self
                .v_scale
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing v_scale".into()))?;
            return Ok((
                Self::dequant_q8_cuda(&self.k, k_sc, seq)?,
                Self::dequant_q8_cuda(&self.v, v_sc, seq)?,
            ));
        }
        #[cfg(feature = "metal")]
        if self.ty == KvCacheType::Q8 && self.k.device().is_metal() {
            let k_sc = self
                .k_scale
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing k_scale".into()))?;
            let v_sc = self
                .v_scale
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing v_scale".into()))?;
            return Ok((
                Self::dequant_q8_metal(&self.k, k_sc, seq)?,
                Self::dequant_q8_metal(&self.v, v_sc, seq)?,
            ));
        }
        #[cfg(feature = "vulkan")]
        if self.ty == KvCacheType::Q8 && self.k.device().is_vulkan() {
            let k_sc = self
                .k_scale
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing k_scale".into()))?;
            let v_sc = self
                .v_scale
                .as_ref()
                .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing v_scale".into()))?;
            return Ok((
                Self::dequant_q8_vulkan(&self.k, k_sc, seq)?,
                Self::dequant_q8_vulkan(&self.v, v_sc, seq)?,
            ));
        }
        if self.ty == KvCacheType::F16 && !self.k.device().is_cpu() {
            return Ok((
                self.k.narrow(2, 0, seq)?.to_dtype(DType::F32)?,
                self.v.narrow(2, 0, seq)?.to_dtype(DType::F32)?,
            ));
        }
        let expand = |t: &Tensor, sc: &Option<Tensor>| -> Result<Tensor> {
            let (b, h, cap, d) = t.dims4()?;
            let (st, _) = t.storage_and_layout();
            let sc = sc.as_ref().map(|s| s.storage_and_layout());
            let rows = kv_rows(self.ty, &st, sc.as_ref().map(|(s, _)| &**s), d)
                .ok_or_else(|| candle_core::Error::Msg("compressed KV cache has unexpected storage".into()))?;
            Tensor::from_vec(rows.expand(b * h, cap, seq, d), (b, h, seq, d), t.device())
        };
        Ok((expand(&self.k, &self.k_scale)?, expand(&self.v, &self.v_scale)?))
    }

    #[cfg(feature = "cuda")]
    fn dequant_q8_cuda(codes: &Tensor, scales: &Tensor, seq_total: usize) -> Result<Tensor> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        use candle_core::op::BackpropOp;
        use candle_core::CudaStorage;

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
        let dev = codes.device().as_cuda_device()?;
        if total == 0 {
            return Tensor::zeros((b, n_kv, seq_total, d), DType::F32, codes.device());
        }
        let codes = codes.contiguous()?;
        let scales = scales.contiguous()?;
        let (cs, cl) = codes.storage_and_layout();
        let (ss, sl) = scales.storage_and_layout();
        let (Storage::Cuda(cs), Storage::Cuda(ss)) = (&*cs, &*ss) else {
            bail!("expected CUDA storage for kv_dequant_q8_f32");
        };
        let cv = cs.as_cuda_slice::<u8>()?.slice(cl.start_offset()..);
        let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
        let func = dev.get_or_load_func("kv_dequant_q8_f32", &kernels::MLP_OPS)?;
        // SAFETY: kernel writes every element in 0..heads * seq_total * d before use.
        let mut out = unsafe { dev.alloc::<f32>(total)? };
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let mut args = func.builder();
        args.arg(&cv)
            .arg(&sv)
            .arg(&mut out)
            .arg(&heads)
            .arg(&cap)
            .arg(&seq_total)
            .arg(&d)
            .arg(&nb);
        // SAFETY: shapes and capacity (`seq_total <= cap`) validated by caller.
        unsafe { args.launch(cfg) }.w()?;
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            candle_core::Shape::from((b, n_kv, seq_total, d)),
            BackpropOp::none(),
            false,
        ))
    }

    #[cfg(feature = "metal")]
    fn dequant_q8_metal(codes: &Tensor, scales: &Tensor, seq_total: usize) -> Result<Tensor> {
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

    #[cfg(feature = "vulkan")]
    fn dequant_q8_vulkan(codes: &Tensor, scales: &Tensor, seq_total: usize) -> Result<Tensor> {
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

    /// The key buffer `[b, n_kv, cap, dk]`: `cap` rows allocated, the first
    /// [`Self::len`] holding the cached positions.  Crate-visible for the
    /// loader tests and diagnostics; clones share storage (see the type
    /// docs).
    #[cfg_attr(not(any(feature = "sycl", feature = "cuda")), allow(dead_code))]
    pub(crate) fn k(&self) -> &Tensor {
        &self.k
    }

    /// The value buffer `[b, n_kv, cap, dv]`.
    #[cfg_attr(not(any(feature = "sycl", feature = "cuda")), allow(dead_code))]
    pub(crate) fn v(&self) -> &Tensor {
        &self.v
    }

    /// The Q8 key scale buffer `[b, n_kv, cap, q8_blocks(dk)]` f32, if present.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn k_scale(&self) -> Option<&Tensor> {
        self.k_scale.as_ref()
    }

    /// The Q8 value scale buffer `[b, n_kv, cap, q8_blocks(dv)]` f32, if present.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    pub(crate) fn v_scale(&self) -> Option<&Tensor> {
        self.v_scale.as_ref()
    }

    /// Append `k_new`/`v_new` (`[b, n_kv, seq, d]`) at the tail, growing the
    /// buffers geometrically when they are full.
    ///
    /// The inputs must not alias (a clone of) the cache's own buffers: the
    /// copy holds a read lock on the source storage while holding the write
    /// lock on the destination, so the same lock twice would deadlock.
    /// Shapes are validated before any row is written, so a mismatch leaves
    /// the cache untouched.
    pub fn append(&mut self, k_new: &Tensor, v_new: &Tensor) -> Result<()> {
        let (b, n_kv, seq, dk) = k_new.dims4()?;
        let (vb, vn_kv, vseq, vd) = v_new.dims4()?;
        let (cb, cn_kv, _, ck_d) = self.k.dims4()?;
        let (_, _, _, cv_d) = self.v.dims4()?;
        if (vb, vn_kv, vseq) != (b, n_kv, seq)
            || (cb, cn_kv) != (b, n_kv)
            || ck_d != dk
            || cv_d != vd
        {
            bail!(
                "KV cache shape mismatch: k {k_new:?}, v {v_new:?}, cache k {:?} v {:?}",
                self.k.dims(),
                self.v.dims()
            )
        }
        let k_new = k_new.contiguous()?;
        let v_new = v_new.contiguous()?;
        let cap = self.k.dim(2)?;
        if self.len + seq > cap {
            self.grow(self.len + seq)?;
        }
        let cap = self.k.dim(2)?;
        #[cfg(feature = "cuda")]
        if b >= 1
            && seq == 1
            && k_new.device().is_cuda()
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
            && ((self.k.dtype() == DType::F32 && self.v.dtype() == DType::F32)
                || (self.k.dtype() == DType::F16 && self.v.dtype() == DType::F16))
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            self.append_single_row_cuda(&k_new, &v_new, b * n_kv, cap, dk, vd)?;
            self.len += 1;
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if b == 1
            && seq == 1
            && k_new.device().is_cuda()
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
            && self.ty == KvCacheType::Q8
            && self.k.dtype() == DType::U8
            && self.v.dtype() == DType::U8
            && self.k_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && self.v_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            self.launch_kv_append_q8_cuda(&k_new, &v_new, n_kv, cap, GqaPosArg::Host(self.len), dk, vd)?;
            self.len += 1;
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if self.ty == KvCacheType::F16
            && k_new.device().is_cuda()
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
            && self.k.dtype() == DType::F16
            && self.v.dtype() == DType::F16
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            let heads = b * n_kv;
            Self::append_bulk_f16_cuda(&k_new, &self.k, heads, seq, cap, self.len, dk)?;
            Self::append_bulk_f16_cuda(&v_new, &self.v, heads, seq, cap, self.len, vd)?;
            self.len += seq;
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        if self.ty == KvCacheType::Q8
            && k_new.device().is_cuda()
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
            && self.k.dtype() == DType::U8
            && self.v.dtype() == DType::U8
            && self.k_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && self.v_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            let heads = b * n_kv;
            let k_sc = self.k_scale.as_ref().expect("checked above");
            let v_sc = self.v_scale.as_ref().expect("checked above");
            Self::append_bulk_q8_cuda(&k_new, &self.k, k_sc, heads, seq, cap, self.len, dk)?;
            Self::append_bulk_q8_cuda(&v_new, &self.v, v_sc, heads, seq, cap, self.len, vd)?;
            self.len += seq;
            return Ok(());
        }
        #[cfg(feature = "vulkan")]
        if self.ty == KvCacheType::F16
            && k_new.device().is_vulkan()
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
            && self.k.dtype() == DType::F16
            && self.v.dtype() == DType::F16
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            let heads = b * n_kv;
            Self::append_f16_vulkan(&k_new, &self.k, heads, seq, cap, self.len, dk)?;
            Self::append_f16_vulkan(&v_new, &self.v, heads, seq, cap, self.len, vd)?;
            self.len += seq;
            return Ok(());
        }
        #[cfg(feature = "vulkan")]
        if self.ty == KvCacheType::Q8
            && k_new.device().is_vulkan()
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
            && self.k.dtype() == DType::U8
            && self.v.dtype() == DType::U8
            && self.k_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && self.v_scale.as_ref().is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            let heads = b * n_kv;
            let k_sc = self.k_scale.as_ref().expect("checked above");
            let v_sc = self.v_scale.as_ref().expect("checked above");
            Self::append_q8_vulkan(&k_new, &self.k, k_sc, heads, seq, cap, self.len, dk)?;
            Self::append_q8_vulkan(&v_new, &self.v, v_sc, heads, seq, cap, self.len, vd)?;
            self.len += seq;
            return Ok(());
        }
        #[cfg(feature = "metal")]
        if self.ty == KvCacheType::F16
            && k_new.device().is_metal()
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
            && self.k.dtype() == DType::F16
            && self.v.dtype() == DType::F16
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            let heads = b * n_kv;
            Self::append_f16_metal(&k_new, &self.k, heads, seq, cap, self.len, dk)?;
            Self::append_f16_metal(&v_new, &self.v, heads, seq, cap, self.len, vd)?;
            self.len += seq;
            return Ok(());
        }
        #[cfg(feature = "metal")]
        if self.ty == KvCacheType::Q8
            && k_new.device().is_metal()
            && k_new.dtype() == DType::F32
            && v_new.dtype() == DType::F32
            && self.k.dtype() == DType::U8
            && self.v.dtype() == DType::U8
            && self
                .k_scale
                .as_ref()
                .is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && self
                .v_scale
                .as_ref()
                .is_some_and(|t| t.dtype() == DType::F32 && t.is_contiguous())
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            if b == 1 && seq == 1 {
                self.append_q8_single_metal(&k_new, &v_new, n_kv, cap, self.len, dk, vd)?;
            } else {
                let heads = b * n_kv;
                let k_sc = self.k_scale.as_ref().expect("checked above");
                let v_sc = self.v_scale.as_ref().expect("checked above");
                Self::append_bulk_q8_metal(&k_new, &self.k, k_sc, heads, seq, cap, self.len, dk)?;
                Self::append_bulk_q8_metal(&v_new, &self.v, v_sc, heads, seq, cap, self.len, vd)?;
            }
            self.len += seq;
            return Ok(());
        }
        if self.ty.is_compressed() {
            let heads = b * n_kv;
            encode_rows(self.ty, &k_new, &self.k, self.k_scale.as_ref(), heads, cap, self.len, seq, dk)?;
            encode_rows(self.ty, &v_new, &self.v, self.v_scale.as_ref(), heads, cap, self.len, seq, vd)?;
            self.len += seq;
            return Ok(());
        }
        copy_rows(&k_new, seq, &self.k, cap, self.len, seq)?;
        copy_rows(&v_new, seq, &self.v, cap, self.len, seq)?;
        self.len += seq;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn append_bulk_f16_cuda(
        src: &Tensor,
        dst: &Tensor,
        heads: usize,
        src_seq: usize,
        dst_cap: usize,
        dst_row: usize,
        d: usize,
    ) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let total = heads * src_seq * d;
        if total == 0 {
            return Ok(());
        }
        let dev = src.device().as_cuda_device()?;
        let (ss, sl) = src.storage_and_layout();
        let (mut ds, dl) = dst.storage_mut_and_layout();
        let (Storage::Cuda(ss), Storage::Cuda(ds)) = (&*ss, &mut *ds) else {
            bail!("expected CUDA storage for kv_append_bulk_f16");
        };
        let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
        let mut dv = ds
            .as_cuda_slice_mut::<half::f16>()?
            .slice_mut(dl.start_offset()..);
        let func = dev.get_or_load_func("kv_append_bulk_f16", &kernels::MLP_OPS)?;
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let mut args = func.builder();
        args.arg(&sv)
            .arg(&mut dv)
            .arg(&heads)
            .arg(&src_seq)
            .arg(&dst_cap)
            .arg(&dst_row)
            .arg(&d);
        // SAFETY: shapes validated in `append` and `dst_cap >= dst_row + src_seq`.
        unsafe { args.launch(cfg) }.w()?;
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[allow(clippy::too_many_arguments)]
    fn append_q8_vulkan(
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
    fn append_f16_vulkan(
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

    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    fn append_f16_metal(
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
    fn append_q8_single_metal(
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
    fn append_bulk_q8_metal(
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

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn append_bulk_q8_cuda(
        src: &Tensor,
        dst_codes: &Tensor,
        dst_scales: &Tensor,
        heads: usize,
        src_seq: usize,
        dst_cap: usize,
        dst_row: usize,
        d: usize,
    ) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let nb = q8_blocks(d);
        let total_blocks = heads * src_seq * nb;
        if total_blocks == 0 || d == 0 {
            return Ok(());
        }
        let (b, n_kv, cap, cd) = dst_codes.dims4()?;
        if b * n_kv != heads
            || cap != dst_cap
            || cd != d
            || !dst_row.checked_add(src_seq).is_some_and(|end| end <= dst_cap)
            || dst_scales.dims() != [b, n_kv, dst_cap, nb]
        {
            bail!(
                "Q8 KV bulk append shape mismatch: codes={:?}, scales={:?}, heads={heads}, dst_cap={dst_cap}, dst_row={dst_row}, src_seq={src_seq}, d={d}, nb={nb}",
                dst_codes.dims(),
                dst_scales.dims()
            );
        }
        if !src.is_contiguous() || !dst_codes.is_contiguous() || !dst_scales.is_contiguous() {
            bail!("Q8 KV bulk append requires contiguous src, codes, and scales");
        }
        let dev = src.device().as_cuda_device()?;
        let (ss, sl) = src.storage_and_layout();
        let (mut dcs, dcl) = dst_codes.storage_mut_and_layout();
        let (mut dss, dsl) = dst_scales.storage_mut_and_layout();
        let (Storage::Cuda(ss), Storage::Cuda(dcs), Storage::Cuda(dss)) =
            (&*ss, &mut *dcs, &mut *dss)
        else {
            bail!("expected CUDA storage for kv_append_bulk_q8");
        };
        let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
        let mut dcv = dcs.as_cuda_slice_mut::<u8>()?.slice_mut(dcl.start_offset()..);
        let mut dsv = dss.as_cuda_slice_mut::<f32>()?.slice_mut(dsl.start_offset()..);
        let func = dev.get_or_load_func("kv_append_bulk_q8", &kernels::MLP_OPS)?;
        let grid_x = total_blocks.div_ceil(4).clamp(1, 65535) as u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = func.builder();
        args.arg(&sv)
            .arg(&mut dcv)
            .arg(&mut dsv)
            .arg(&heads)
            .arg(&src_seq)
            .arg(&dst_cap)
            .arg(&dst_row)
            .arg(&d)
            .arg(&nb);
        // SAFETY: shapes validated in `append` and `dst_cap >= dst_row + src_seq`.
        unsafe { args.launch(cfg) }.w()?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn launch_kv_append_q8_cuda(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        n_kv: usize,
        cap: usize,
        pos_arg: GqaPosArg<'_>,
        dk: usize,
        dv: usize,
    ) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let k_nb = q8_blocks(dk);
        let v_nb = q8_blocks(dv);
        let k_scale = self
            .k_scale
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing k_scale".into()))?;
        let v_scale = self
            .v_scale
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing v_scale".into()))?;
        let host_row = match pos_arg {
            GqaPosArg::Host(r) => {
                if r >= cap {
                    bail!("Q8 KV append row {r} out of bounds for capacity {cap}");
                }
                r
            }
            GqaPosArg::Device(_) => 0,
        };
        if self.k.dims() != [1, n_kv, cap, dk]
            || self.v.dims() != [1, n_kv, cap, dv]
            || k_scale.dims() != [1, n_kv, cap, k_nb]
            || v_scale.dims() != [1, n_kv, cap, v_nb]
        {
            bail!(
                "Q8 KV append shape mismatch: k={:?}, v={:?}, k_scale={:?}, v_scale={:?} (expected cap={cap}, n_kv={n_kv})",
                self.k.dims(),
                self.v.dims(),
                k_scale.dims(),
                v_scale.dims()
            );
        }
        if !k_new.is_contiguous()
            || !v_new.is_contiguous()
            || !self.k.is_contiguous()
            || !self.v.is_contiguous()
            || !k_scale.is_contiguous()
            || !v_scale.is_contiguous()
        {
            bail!("Q8 KV append requires contiguous inputs, codes, and scales");
        }
        let dev = k_new.device().as_cuda_device()?;
        let (ks, kl) = k_new.storage_and_layout();
        let (vs, vl) = v_new.storage_and_layout();
        let (mut kcs, kcl) = self.k.storage_mut_and_layout();
        let (mut kss, ksl) = k_scale.storage_mut_and_layout();
        let (mut vcs, vcl) = self.v.storage_mut_and_layout();
        let (mut vss, vsl) = v_scale.storage_mut_and_layout();
        let (
            Storage::Cuda(ks),
            Storage::Cuda(vs),
            Storage::Cuda(kcs),
            Storage::Cuda(kss),
            Storage::Cuda(vcs),
            Storage::Cuda(vss),
        ) = (&*ks, &*vs, &mut *kcs, &mut *kss, &mut *vcs, &mut *vss)
        else {
            bail!("expected CUDA storage for kv_append_q8");
        };
        let ksv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
        let vsv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
        let mut kcv = kcs.as_cuda_slice_mut::<u8>()?.slice_mut(kcl.start_offset()..);
        let mut kscv = kss.as_cuda_slice_mut::<f32>()?.slice_mut(ksl.start_offset()..);
        let mut vcv = vcs.as_cuda_slice_mut::<u8>()?.slice_mut(vcl.start_offset()..);
        let mut vscv = vss.as_cuda_slice_mut::<f32>()?.slice_mut(vsl.start_offset()..);
        let kname = match &pos_arg {
            GqaPosArg::Host(_) => "kv_append_q8",
            GqaPosArg::Device(_) => "kv_append_pos_q8",
        };
        let func = dev.get_or_load_func(kname, &kernels::MLP_OPS)?;
        let total_blocks = n_kv * (k_nb + v_nb);
        let grid_x = total_blocks.div_ceil(4).clamp(1, 65535) as u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut args = func.builder();
        args.arg(&ksv)
            .arg(&vsv)
            .arg(&mut kcv)
            .arg(&mut kscv)
            .arg(&mut vcv)
            .arg(&mut vscv)
            .arg(&n_kv)
            .arg(&cap);
        match pos_arg {
            GqaPosArg::Host(_) => {
                args.arg(&host_row);
            }
            GqaPosArg::Device(pos_dev) => {
                args.arg(pos_dev);
            }
        }
        args.arg(&dk).arg(&dv).arg(&k_nb).arg(&v_nb);
        // SAFETY: shapes validated and capacity >= dst_row + 1.
        unsafe { args.launch(cfg) }.w()?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    fn launch_kv_append_cuda(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        n_kv: usize,
        cap: usize,
        pos_arg: GqaPosArg<'_>,
        dk: usize,
        dv: usize,
    ) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        if self.k.dtype() != self.v.dtype() {
            bail!(
                "mismatched KV cache dtypes for kv_append: k={:?}, v={:?}",
                self.k.dtype(),
                self.v.dtype()
            );
        }
        let dev = k_new.device().as_cuda_device()?;
        let (ks, kl) = k_new.storage_and_layout();
        let (vs, vl) = v_new.storage_and_layout();
        let (mut kds, kdl) = self.k.storage_mut_and_layout();
        let (mut vds, vdl) = self.v.storage_mut_and_layout();
        let (
            Storage::Cuda(ks),
            Storage::Cuda(vs),
            Storage::Cuda(kds),
            Storage::Cuda(vds),
        ) = (&*ks, &*vs, &mut *kds, &mut *vds)
        else {
            bail!("expected CUDA storage for kv_append");
        };
        let ksv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
        let vsv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
        let kname = match (self.k.dtype(), &pos_arg) {
            (DType::F32, GqaPosArg::Host(_)) => "kv_append_f32",
            (DType::F32, GqaPosArg::Device(_)) => "kv_append_pos_f32",
            (DType::F16, GqaPosArg::Host(_)) => "kv_append_f16",
            (DType::F16, GqaPosArg::Device(_)) => "kv_append_pos_f16",
            (dt, _) => bail!("unsupported KV cache dtype for kv_append: {dt:?}"),
        };
        let func = dev.get_or_load_func(kname, &kernels::MLP_OPS)?;
        let total = (n_kv * dk.max(dv)) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let host_row = match pos_arg {
            GqaPosArg::Host(r) => r,
            GqaPosArg::Device(_) => 0,
        };
        let mut args = func.builder();
        args.arg(&ksv).arg(&vsv);
        match self.k.dtype() {
            DType::F32 => {
                let mut kdv = kds.as_cuda_slice_mut::<f32>()?.slice_mut(kdl.start_offset()..);
                let mut vdv = vds.as_cuda_slice_mut::<f32>()?.slice_mut(vdl.start_offset()..);
                args.arg(&mut kdv).arg(&mut vdv).arg(&n_kv).arg(&cap);
                match pos_arg {
                    GqaPosArg::Host(_) => {
                        args.arg(&host_row);
                    }
                    GqaPosArg::Device(pos_dev) => {
                        args.arg(pos_dev);
                    }
                }
                args.arg(&dk).arg(&dv);
                // SAFETY: shapes validated and capacity >= dst_row + 1.
                unsafe { args.launch(cfg) }.w()?;
            }
            DType::F16 => {
                let mut kdv = kds
                    .as_cuda_slice_mut::<half::f16>()?
                    .slice_mut(kdl.start_offset()..);
                let mut vdv = vds
                    .as_cuda_slice_mut::<half::f16>()?
                    .slice_mut(vdl.start_offset()..);
                args.arg(&mut kdv).arg(&mut vdv).arg(&n_kv).arg(&cap);
                match pos_arg {
                    GqaPosArg::Host(_) => {
                        args.arg(&host_row);
                    }
                    GqaPosArg::Device(pos_dev) => {
                        args.arg(pos_dev);
                    }
                }
                args.arg(&dk).arg(&dv);
                // SAFETY: shapes validated and capacity >= dst_row + 1.
                unsafe { args.launch(cfg) }.w()?;
            }
            dt => bail!("unsupported KV cache dtype for kv_append: {dt:?}"),
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn append_single_row_cuda(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        n_kv: usize,
        cap: usize,
        dk: usize,
        dv: usize,
    ) -> Result<()> {
        let dst_row = self.len;
        self.launch_kv_append_cuda(k_new, v_new, n_kv, cap, GqaPosArg::Host(dst_row), dk, dv)
    }

    /// Device-position-indirect single-row KV append for CUDA Graph capture.
    /// Does not modify `self.len`; caller reserves before and advances after.
    #[cfg(feature = "cuda")]
    pub(crate) fn append_single_row_cuda_pos(
        &mut self,
        k_new: &Tensor,
        v_new: &Tensor,
        pos_dev: &candle_core::cuda_backend::cudarc::driver::CudaSlice<u32>,
    ) -> Result<()> {
        let (b, n_kv, seq, dk) = k_new.dims4()?;
        let dv = v_new.dim(3)?;
        let cap = self.k.dim(2)?;
        if b != 1 || seq != 1 {
            bail!("append_single_row_cuda_pos requires b == 1, seq == 1");
        }
        let k_new = k_new.contiguous()?;
        let v_new = v_new.contiguous()?;
        if self.ty == KvCacheType::Q8 {
            self.launch_kv_append_q8_cuda(&k_new, &v_new, n_kv, cap, GqaPosArg::Device(pos_dev), dk, dv)
        } else {
            self.launch_kv_append_cuda(&k_new, &v_new, n_kv, cap, GqaPosArg::Device(pos_dev), dk, dv)
        }
    }

    /// Make room for `n` more rows past [`Self::len`] without writing them,
    /// for a kernel that writes the rows itself (the decode megakernel);
    /// [`Self::advance`] then counts them.
    #[cfg_attr(not(any(feature = "sycl", feature = "cuda")), allow(dead_code))]
    pub(crate) fn reserve(&mut self, n: usize) -> Result<()> {
        let cap = self.k.dim(2)?;
        if self.len + n > cap {
            self.grow(self.len + n)?;
        }
        Ok(())
    }

    /// Count `n` rows past [`Self::len`] that were written in place.
    #[cfg_attr(not(any(feature = "sycl", feature = "cuda")), allow(dead_code))]
    pub(crate) fn advance(&mut self, n: usize) {
        self.len += n;
    }

    /// A cache holding a private copy of the first `keep` positions on
    /// `device`, with buffers of exactly `keep` rows (the next append grows
    /// them).  See [`fork_kv`].
    fn fork(&self, keep: usize, device: &Device) -> Result<Self> {
        let keep = keep.min(self.len);
        let rows = |t: &Tensor| -> Result<Tensor> {
            // Fresh buffers of exactly `keep` rows, sharing nothing with the
            // live cache, which is written in place.
            let rows = compact_copy(&t.narrow(2, 0, keep)?)?;
            if rows.device().same_device(device) {
                Ok(rows)
            } else {
                rows.to_device(device)
            }
        };
        let scales = |t: &Option<Tensor>| t.as_ref().map(rows).transpose();
        Ok(Self {
            k: rows(&self.k)?,
            v: rows(&self.v)?,
            k_scale: scales(&self.k_scale)?,
            v_scale: scales(&self.v_scale)?,
            ty: self.ty,
            len: keep,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        })
    }

    /// Reallocate the buffers with room for `needed` rows (geometric
    /// growth), carrying the cached rows over.
    fn grow(&mut self, needed: usize) -> Result<()> {
        let (b, n_kv, old_cap, dk) = self.k.dims4()?;
        let (vb, vn_kv, old_v_cap, dv) = self.v.dims4()?;
        if vb != b || vn_kv != n_kv || old_v_cap != old_cap {
            bail!(
                "KV cache capacity mismatch in grow: k={:?}, v={:?}",
                self.k.dims(),
                self.v.dims()
            );
        }
        let cap = needed.max(old_cap * 2);
        let dev = self.k.device().clone();
        let (dt_k, dt_v) = (self.k.dtype(), self.v.dtype());
        let grow_scale = |sc: &Option<Tensor>, label: &str| -> Result<Option<Tensor>> {
            let Some(old) = sc else {
                return Ok(None);
            };
            let (sb, sn_kv, old_sc_cap, nb) = old.dims4()?;
            if sb != b || sn_kv != n_kv || old_sc_cap != old_cap {
                bail!(
                    "KV cache {label} shape mismatch in grow: {label}={:?}, expected=({b}, {n_kv}, {old_cap}, {nb})",
                    old.dims()
                );
            }
            let grown = Tensor::zeros((b, n_kv, cap, nb), DType::F32, &dev)?;
            copy_rows(old, old_cap, &grown, cap, 0, self.len)?;
            Ok(Some(grown))
        };
        // Allocate and populate all replacement buffers before mutating `self`
        // so a failed allocation leaves existing capacities consistent.
        let k = Tensor::zeros((b, n_kv, cap, dk), dt_k, &dev)?;
        let v = Tensor::zeros((b, n_kv, cap, dv), dt_v, &dev)?;
        copy_rows(&self.k, old_cap, &k, cap, 0, self.len)?;
        copy_rows(&self.v, old_cap, &v, cap, 0, self.len)?;
        let k_scale = grow_scale(&self.k_scale, "k_scale")?;
        let v_scale = grow_scale(&self.v_scale, "v_scale")?;
        self.k = k;
        self.v = v;
        self.k_scale = k_scale;
        self.v_scale = v_scale;
        Ok(())
    }
}

/// Encode `src` (`[b, n_kv, seq, d]` contiguous f32 on the CPU) into the
/// compressed buffer `dst` (and, for Q8, `scales`) at rows `row..row + seq`
/// of each of the `heads` head runs pitched at `cap` rows.
#[allow(clippy::too_many_arguments)]
fn encode_rows(
    ty: KvCacheType,
    src: &Tensor,
    dst: &Tensor,
    scales: Option<&Tensor>,
    heads: usize,
    cap: usize,
    row: usize,
    seq: usize,
    d: usize,
) -> Result<()> {
    let (src_s, src_l) = src.storage_and_layout();
    let Storage::Cpu(CpuStorage::F32(src_data)) = &*src_s else {
        bail!("compressed KV cache: appended rows must be f32 on the CPU, got {:?}", src.dtype());
    };
    let src_data = &src_data[src_l.start_offset()..src_l.start_offset() + heads * seq * d];
    let (mut dst_s, dst_l) = dst.storage_mut_and_layout();
    let dst_off = dst_l.start_offset();
    let src_row = |h: usize, t: usize| &src_data[(h * seq + t) * d..(h * seq + t + 1) * d];
    let dst_at = |h: usize, t: usize| dst_off + (h * cap + row + t) * d;
    match (ty, &mut *dst_s) {
        (KvCacheType::F16, Storage::Cpu(CpuStorage::F16(out))) => {
            for h in 0..heads {
                for t in 0..seq {
                    let at = dst_at(h, t);
                    crate::kv_compress::encode_f16(src_row(h, t), &mut out[at..at + d]);
                }
            }
        }
        (KvCacheType::Q8, Storage::Cpu(CpuStorage::U8(out))) => {
            let scales = scales.ok_or_else(|| candle_core::Error::Msg("Q8 KV cache without scales".into()))?;
            let nb = q8_blocks(d);
            let (mut sc_s, sc_l) = scales.storage_mut_and_layout();
            let Storage::Cpu(CpuStorage::F32(sc)) = &mut *sc_s else {
                bail!("Q8 KV cache scales must be f32 on the CPU");
            };
            let sc_off = sc_l.start_offset();
            for h in 0..heads {
                for t in 0..seq {
                    let at = dst_at(h, t);
                    let s_at = sc_off + (h * cap + row + t) * nb;
                    crate::kv_compress::encode_q8(src_row(h, t), &mut out[at..at + d], &mut sc[s_at..s_at + nb]);
                }
            }
        }
        _ => bail!("compressed KV cache storage does not match its type {ty}"),
    }
    Ok(())
}

/// Log once per process that a compressed KV cache type was asked for on a
/// device that keeps f32 caches.
fn warn_kv_type_unsupported(ty: KvCacheType, dev: &Device) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        tracing::warn!(
            kv_cache_type = %ty,
            device = ?dev.location(),
            "compressed KV cache type is unsupported on this device/dtype; this cache stays f32"
        );
    });
}

/// Copy the `rows × d` block of every (batch, head) from `src` (rows pitched
/// at `src_pitch`) into `dst` (rows pitched at `dst_pitch`) at destination
/// row `dst_row`: one contiguous run per (batch, head) through the storage
/// backend's copy.  `src` and `dst` must be different buffers — their read
/// and write locks are held simultaneously.
fn copy_rows(
    src: &Tensor,
    src_pitch: usize,
    dst: &Tensor,
    dst_pitch: usize,
    dst_row: usize,
    rows: usize,
) -> Result<()> {
    let (b, h, _, hd) = src.dims4()?;
    let run = rows * hd;
    if run == 0 || b * h == 0 {
        return Ok(());
    }
    let (src_storage, src_layout) = src.storage_and_layout();
    let (mut dst_storage, dst_layout) = dst.storage_mut_and_layout();
    let src_start = src_layout.start_offset();
    let dst_start = dst_layout.start_offset();
    let heads = b * h;
    match (&mut *dst_storage, &*src_storage) {
        (Storage::Cpu(d), Storage::Cpu(s)) => {
            copy_rows_runs(s, d, heads, src_pitch, dst_pitch, dst_row, src_start, dst_start, run, hd)
        }
        (Storage::Cuda(d), Storage::Cuda(s)) => {
            copy_rows_runs(s, d, heads, src_pitch, dst_pitch, dst_row, src_start, dst_start, run, hd)
        }
        (Storage::Metal(d), Storage::Metal(s)) => {
            copy_rows_runs(s, d, heads, src_pitch, dst_pitch, dst_row, src_start, dst_start, run, hd)
        }
        (Storage::OpenCl(d), Storage::OpenCl(s)) => {
            copy_rows_runs(s, d, heads, src_pitch, dst_pitch, dst_row, src_start, dst_start, run, hd)
        }
        (Storage::Sycl(d), Storage::Sycl(s)) => {
            copy_rows_runs(s, d, heads, src_pitch, dst_pitch, dst_row, src_start, dst_start, run, hd)
        }
        (Storage::Vulkan(d), Storage::Vulkan(s)) => {
            copy_rows_runs(s, d, heads, src_pitch, dst_pitch, dst_row, src_start, dst_start, run, hd)
        }
        _ => bail!("unsupported storage pair for the in-place KV append"),
    }
}

/// One contiguous copy per (batch, head): the source run sits at
/// `src_start + bh * src_pitch * hd`, the destination run at
/// `dst_start + bh * dst_pitch * hd + dst_row * hd`.
fn copy_rows_runs<S: BackendStorage>(
    src: &S,
    dst: &mut S,
    heads: usize,
    src_pitch: usize,
    dst_pitch: usize,
    dst_row: usize,
    src_start: usize,
    dst_start: usize,
    run: usize,
    hd: usize,
) -> Result<()> {
    for bh in 0..heads {
        let src_l = Layout::new(run.into(), vec![1], src_start + bh * src_pitch * hd);
        src.copy_strided_src(
            dst,
            dst_start + bh * dst_pitch * hd + dst_row * hd,
            &src_l,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mask_that_does_not_match_the_cache_is_rebuilt() -> Result<()> {
        let dev = Device::Cpu;
        let (seq_len, seq_total) = (4usize, 10usize);

        // What a rewound/pooled session hands over: a mask for 6 positions while the cache
        // holds 10.  Adding it to the scores used to fail the whole turn (issue #264).
        let stale = crate::moe::causal_mask(seq_len, 2, &dev)?;
        let fixed = mask_for(Some(&stale), seq_len, seq_total, &dev)?.expect("rebuilt mask");
        assert_eq!(fixed.dims4()?, (1, 1, seq_len, seq_total));

        // Causal, so row i sees 0..=i+past and nothing after it.
        let values = fixed.flatten_all()?.to_vec1::<f32>()?;
        let past = seq_total - seq_len;
        for row in 0..seq_len {
            for col in 0..seq_total {
                let allowed = col <= row + past;
                let value = values[row * seq_total + col];
                assert_eq!(value.is_finite(), allowed, "row {row} col {col}: {value}");
            }
        }

        // A mask that already matches is passed through untouched.
        let matching = crate::moe::causal_mask(seq_len, past, &dev)?;
        let kept = mask_for(Some(&matching), seq_len, seq_total, &dev)?.expect("kept mask");
        assert_eq!(kept.dims4()?, matching.dims4()?);

        // No mask stays no mask.
        assert!(mask_for(None, seq_len, seq_total, &dev)?.is_none());
        Ok(())
    }

    #[test]
    fn interleaved_rope_rotation_matches_f64_and_cache_chunks() -> Result<()> {
        let (batch, heads, seq, dim, offset) = (2, 4, 33, 64, 17);
        let data: Vec<f32> = (0..batch*heads*seq*dim)
            .map(|i| ((i%251) as f32-125.)*0.25).collect();
        #[allow(unused_mut)] // accelerator builds push their devices
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "vulkan")]
        if let Ok(dev) = Device::new_vulkan(0) { devices.push(dev); }
        for dev in devices {
            let rope = Rope::new(dim, 10000., offset+seq, RopeStyle::Interleaved, &dev)?;
            let (cos,sin) = rope.tables();
            let cos = cos.to_vec2::<f32>()?;
            let sin = sin.to_vec2::<f32>()?;
            let x = Tensor::from_vec(data.clone(), (batch,heads,seq,dim), &dev)?;
            let whole = rope.apply(&x, offset)?.flatten_all()?.to_vec1::<f32>()?;
            let mut chunks = Vec::with_capacity(seq);
            for t in 0..seq {
                chunks.push(rope.apply(&x.narrow(2,t,1)?.contiguous()?, offset+t)?);
            }
            let chunked = Tensor::cat(&chunks,2)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(whole, chunked, "{dev:?} prefill/decode");
            let wide = if dev.is_cpu() {
                std::env::var("JOSHUA_CPU_DOT_F64").is_ok_and(|v| v=="1")
            } else {
                std::env::var("JOSHUA_VULKAN_DOT_F64").is_ok_and(|v| v=="1")
            };
            for bh in 0..batch*heads { for t in 0..seq { for pair in 0..dim/2 {
                let i = (bh*seq+t)*dim+2*pair;
                let (a,b,c,s) = (data[i] as f64, data[i+1] as f64,
                    cos[offset+t][pair] as f64, sin[offset+t][pair] as f64);
                for (got,want) in [(whole[i],(a*c-b*s) as f32),(whole[i+1],(a*s+b*c) as f32)] {
                    if wide { assert_eq!(got,want,"{dev:?} bh={bh} t={t} pair={pair}"); }
                    else { assert!((got-want).abs()<=1e-5); }
                }
            }}}
        }
        Ok(())
    }

    #[test]
    fn rope_tables_match_independent_high_precision_reference() -> Result<()> {
        // 80-decimal-digit mpmath evaluation of position * exact f32 frequency.
        // Include B50's small-angle failure and phases where f32 multiplication
        // loses enough precision to affect a long-context rotation.
        let cases = [
            (1, 0, 0.008001041911156768, 0.9999679911518847),
            (249, 0, 0.9124826688588965, -0.4091153615206173),
            (65535, 0, 0.2879608746577615, -0.9576421746489328),
            (65535, 1, 0.9813275592311402, 0.19234401860586398),
            (65535, 2, 0.06548809955881085, 0.9978533503557401),
        ];
        #[allow(unused_mut)] // accelerator builds push their devices
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "vulkan")]
        if let Ok(dev) = Device::new_vulkan(0) {
            devices.push(dev);
        }
        #[cfg(feature = "sycl")]
        if let Ok(dev) = Device::new_sycl(0) {
            devices.push(dev);
        }
        for dev in &devices {
            for scale in [1f32, 1.25] {
                let rope = Rope::from_inv_freq(
                    vec![0.008001127280294895f32, 1., 1e-6],
                    65536, scale, RopeStyle::Interleaved, dev,
                )?;
                let (cos, sin) = rope.tables();
                let sin = sin.to_vec2::<f32>()?;
                let cos = cos.to_vec2::<f32>()?;
                for &(pos, freq, s, c) in &cases {
                    assert_eq!(sin[pos][freq], (s * scale as f64) as f32);
                    assert_eq!(cos[pos][freq], (c * scale as f64) as f32);
                }
            }
        }
        Ok(())
    }

    /// The bytes charged for a cache are its cached rows, and a fork holds
    /// exactly those rows in a buffer of their own, so the two agree even
    /// when the live cache has room for more.
    #[test]
    fn kv_bytes_count_cached_rows_and_forks_are_exact() -> Result<()> {
        let dev = Device::Cpu;
        let row = |i: usize| Tensor::full(i as f32, (1, 2, 1, 3), &dev);
        // `new` only sizes the buffers; the rows come from `append`.
        let mut cache = SeqKvCache::new(&row(0)?, &row(0)?)?;
        for i in 0..5 {
            cache.append(&row(i)?, &row(i)?)?;
        }
        let kv = Some(cache);
        let cap = kv.as_ref().unwrap().k().dim(2)?;
        assert!(cap > 5, "the buffer grew past the rows used ({cap})");
        let per_row = 2 * 3 * 4 * 2; // heads × dim × f32 × (k and v)
        assert_eq!(kv_bytes(&kv), 5 * per_row);
        let fork = fork_kv(&kv, 3, &dev)?;
        let f = fork.as_ref().unwrap();
        assert_eq!((f.len(), f.k().dim(2)?), (3, 3));
        assert_eq!(kv_bytes(&fork), 3 * per_row);
        let rows: Vec<f32> = f.k().narrow(1, 0, 1)?.narrow(3, 0, 1)?.flatten_all()?.to_vec1()?;
        assert_eq!(rows, [0.0, 1.0, 2.0]);
        // A compact copy of a view owns only the view's elements.
        let view = kv.as_ref().unwrap().k().narrow(2, 0, 2)?;
        let copy = compact_copy(&view)?;
        assert_eq!(copy.storage_and_layout().1.start_offset(), 0);
        assert_eq!(copy.dims(), view.dims());
        Ok(())
    }

    /// Run a prefill of `prefill` rows then single-token decode steps (which
    /// take the fused CPU decode kernel, crossing several `grow`s) with a
    /// cache of type `ty`; returns every step's context, concatenated.
    fn run_typed(ty: KvCacheType, q: &Tensor, k: &Tensor, v: &Tensor, prefill: usize) -> Result<(Tensor, KvCache)> {
        let total = q.dim(2)?;
        let mut kv: KvCache = None;
        let mut out = vec![cached_attention_typed(
            &mut kv,
            ty,
            &q.narrow(2, 0, prefill)?,
            k.narrow(2, 0, prefill)?,
            v.narrow(2, 0, prefill)?,
            Some(&crate::moe::causal_mask(prefill, 0, q.device())?),
            0.3,
        )?];
        for t in prefill..total {
            out.push(cached_attention_typed(
                &mut kv,
                ty,
                &q.narrow(2, t, 1)?,
                k.narrow(2, t, 1)?,
                v.narrow(2, t, 1)?,
                None,
                0.3,
            )?);
        }
        Ok((Tensor::cat(&out, 1)?, kv))
    }

    /// Deterministic pseudo-normal values (sum of uniforms), so tolerances
    /// below are fixed rather than tuned against a random draw.
    fn det_normal(n: usize, seed: u64, dims: (usize, usize, usize, usize), dev: &Device) -> Result<Tensor> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut uni = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 11) as f32 / (1u64 << 53) as f32
        };
        let vals: Vec<f32> = (0..n).map(|_| (0..4).map(|_| uni()).sum::<f32>() * 1.732 - 3.464).collect();
        Tensor::from_vec(vals, dims, dev)
    }

    fn kv_sample(dev: &Device, total: usize) -> Result<(Tensor, Tensor, Tensor)> {
        let (n_head, n_kv, dk, dv) = (4usize, 2usize, 64usize, 32usize);
        let q = det_normal(n_head * total * dk, 1, (1, n_head, total, dk), dev)?;
        // A large-magnitude key channel, the case per-block scales are for.
        let spike = Tensor::zeros((1, n_kv, total, dk), DType::F32, dev)?
            .slice_assign(&[0..1, 0..n_kv, 0..total, 5..6], &Tensor::full(20f32, (1, n_kv, total, 1), dev)?)?;
        let k = (det_normal(n_kv * total * dk, 2, (1, n_kv, total, dk), dev)? + spike)?;
        let v = det_normal(n_kv * total * dv, 3, (1, n_kv, total, dv), dev)?;
        Ok((q, k, v))
    }

    /// F16 and Q8 caches stay close to the f32 cache through prefill and
    /// decode, and an f32 "typed" cache is the plain one, bit for bit.
    #[test]
    fn compressed_kv_cache_tracks_f32() -> Result<()> {
        let dev = Device::Cpu;
        let (q, k, v) = kv_sample(&dev, 70)?;
        let (want, _) = run_typed(KvCacheType::F32, &q, &k, &v, 7)?;
        let mut plain: KvCache = None;
        let first = cached_attention(&mut plain, &q.narrow(2, 0, 7)?, k.narrow(2, 0, 7)?, v.narrow(2, 0, 7)?,
            Some(&crate::moe::causal_mask(7, 0, &dev)?), 0.3)?;
        assert_eq!(max_abs_diff(&first, &want.narrow(1, 0, 7)?)?, 0.0);
        // Round-trip K/V through the format by hand: an f32 cache fed those
        // rows must give the compressed cache's output (up to summation
        // order), so the only change is the rounding of the stored rows.
        let round_trip = |t: &Tensor, ty: KvCacheType| -> Result<Tensor> {
            let d = t.dim(3)?;
            let mut x: Vec<f32> = t.flatten_all()?.to_vec1()?;
            for row in x.chunks_mut(d) {
                let src = row.to_vec();
                if ty == KvCacheType::F16 {
                    let mut h = vec![half::f16::ZERO; d];
                    crate::kv_compress::encode_f16(&src, &mut h);
                    let _ = KvRows::F16(&h).row(0, d, row);
                } else {
                    let nb = q8_blocks(d);
                    let (mut c, mut sc) = (vec![0u8; d], vec![0f32; nb]);
                    crate::kv_compress::encode_q8(&src, &mut c, &mut sc);
                    KvRows::Q8 { codes: &c, scales: &sc, nb }.row(0, d, row).len();
                }
            }
            Tensor::from_vec(x, t.shape(), t.device())
        };
        // Bounds on the drift from the exact f32 output for these inputs
        // (unit-normal q/k/v plus a ±20 key channel, the hard case for Q8).
        for (ty, tol) in [(KvCacheType::F16, 1e-2), (KvCacheType::Q8, 0.35)] {
            let (got, kv) = run_typed(ty, &q, &k, &v, 7)?;
            let c = kv.as_ref().unwrap();
            assert_eq!(c.cache_type(), ty);
            assert_eq!(c.len(), 70);
            let (same, _) = run_typed(KvCacheType::F32, &q, &round_trip(&k, ty)?, &round_trip(&v, ty)?, 7)?;
            let exact = max_abs_diff(&got, &same)?;
            assert!(exact < 1e-5, "{ty}: differs from f32 over its own rounded rows by {exact}");
            let err = max_abs_diff(&got, &want)?;
            assert!(err < tol, "{ty}: max |Δ| {err} >= {tol}");
        }
        Ok(())
    }

    /// The fused decode kernel and the expand-then-gemm path read a
    /// compressed cache the same way.
    #[test]
    fn compressed_kv_decode_kernel_matches_gemm_path() -> Result<()> {
        let dev = Device::Cpu;
        let (q, k, v) = kv_sample(&dev, 40)?;
        for ty in [KvCacheType::F16, KvCacheType::Q8] {
            let (_, mut kv) = run_typed(ty, &q, &k, &v, 39)?;
            let mut kv2 = fork_kv(&kv, 39, &dev)?;
            let (q1, k1, v1) = (q.narrow(2, 39, 1)?, k.narrow(2, 39, 1)?, v.narrow(2, 39, 1)?);
            truncate_kv(&mut kv, 39);
            let fused = cached_attention_typed(&mut kv, ty, &q1, k1.clone(), v1.clone(), None, 0.3)?;
            // An all-zero mask of the right width forces the gemm path.
            let zero = Tensor::zeros((1, 1, 1, 40), DType::F32, &dev)?;
            let gemm = cached_attention_typed(&mut kv2, ty, &q1, k1, v1, Some(&zero), 0.3)?;
            let err = max_abs_diff(&fused, &gemm)?;
            assert!(err < 1e-5, "{ty}: fused vs gemm {err}");
        }
        Ok(())
    }

    /// Compressed caches count their codes and scales, fork with them, and
    /// keep decoding after a fork exactly like the original.
    #[test]
    fn compressed_kv_bytes_and_forks() -> Result<()> {
        let dev = Device::Cpu;
        let (q, k, v) = kv_sample(&dev, 30)?;
        for ty in [KvCacheType::F16, KvCacheType::Q8] {
            let (_, kv) = run_typed(ty, &q, &k, &v, 20)?;
            // 2 KV heads, dk 64, dv 32.
            let per_row = 2 * (ty.row_bytes(64) + ty.row_bytes(32)) as u64;
            assert_eq!(kv_bytes(&kv), 30 * per_row, "{ty}");
            let mut fork = fork_kv(&kv, 25, &dev)?;
            assert_eq!(kv_bytes(&fork), 25 * per_row, "{ty}");
            let mut orig = kv;
            truncate_kv(&mut orig, 25);
            for t in 25..30 {
                let step = |c: &mut KvCache| {
                    cached_attention_typed(c, ty, &q.narrow(2, t, 1)?, k.narrow(2, t, 1)?, v.narrow(2, t, 1)?, None, 0.3)
                };
                let a = step(&mut orig)?;
                let b = step(&mut fork)?;
                assert_eq!(max_abs_diff(&a, &b)?, 0.0, "{ty} step {t}");
            }
        }
        Ok(())
    }

    /// Grouped attention must equal the textbook form: K/V repeated per query
    /// head, softmax(q·kᵀ·scale + mask)·v — over a prefill followed by decode
    /// steps appended one token at a time.
    #[test]
    fn gqa_cached_attention_matches_repeated_kv_reference() -> Result<()> {
        let dev = Device::Cpu;
        let (b, n_head, n_kv, d, dv) = (1usize, 4usize, 2usize, 6usize, 5usize);
        let rep = n_head / n_kv;
        let scale = 0.37;

        let reference = |q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor| -> Result<Tensor> {
            let (k, v) = (repeat_kv(k.clone(), rep)?, repeat_kv(v.clone(), rep)?);
            let scores = (q.matmul(&k.t()?)? * scale)?.broadcast_add(mask)?;
            let ctx = softmax_last_dim(&scores)?.matmul(&v)?; // [b, h, s, dv]
            let s = ctx.dim(2)?;
            ctx.transpose(1, 2)?
                .contiguous()?
                .reshape((b, s, n_head * dv))
        };

        let total = 10usize;
        let prefill = 3usize;
        let q = Tensor::randn(0f32, 1f32, (b, n_head, total, d), &dev)?;
        let k = Tensor::randn(0f32, 1f32, (b, n_kv, total, d), &dev)?;
        let v = Tensor::randn(0f32, 1f32, (b, n_kv, total, dv), &dev)?;

        let mut kv: KvCache = None;
        let mut got = cached_attention(
            &mut kv,
            &q.narrow(2, 0, prefill)?,
            k.narrow(2, 0, prefill)?,
            v.narrow(2, 0, prefill)?,
            Some(&crate::moe::causal_mask(prefill, 0, &dev)?),
            scale,
        )?;
        for i in prefill..total {
            let ctx = cached_attention(
                &mut kv,
                &q.narrow(2, i, 1)?,
                k.narrow(2, i, 1)?,
                v.narrow(2, i, 1)?,
                None,
                scale,
            )?;
            got = Tensor::cat(&[got, ctx], 1)?;
        }
        let want = reference(&q, &k, &v, &crate::moe::causal_mask(total, 0, &dev)?)?;

        let max = (got - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(
            max < 1e-5,
            "grouped attention diverges from reference: {max}"
        );
        let cache = kv.as_ref().unwrap();
        assert_eq!(cache.len(), total, "cache tracks the appended positions");
        assert_eq!(
            cache.k.dims(),
            &[b, n_kv, KV_CACHE_MIN_CAP, d],
            "the cache keeps the un-repeated KV heads in preallocated buffers"
        );
        assert_eq!(cache.v.dims(), &[b, n_kv, KV_CACHE_MIN_CAP, dv]);
        Ok(())
    }

    /// The CPU context step (`probs · v` from the cached rows) must equal the
    /// `vᵀ · probsᵀ` form accelerators run bit for bit, over chunked
    /// prefill and decode through a cache that grows.  The shapes cover each
    /// way gemm dispatches the product: single-row decode (gemv), contexts
    /// of one or two positions (k ≤ 2), small and large tiles, contexts long
    /// enough to split the reduction into k blocks, dk ≠ dv, and a batch of
    /// two (the batch stride gemm skips between products).
    ///
    /// The identity rests on gemm's internals: it runs both forms as one
    /// column-major problem whose k blocking depends only on k and the
    /// kernel shape.  If this fails after a gemm or candle upgrade, the CPU
    /// `probs · v` branch no longer matches the accelerator form: re-justify
    /// that branch or remove it.  Do not relax this test to a tolerance.
    #[test]
    fn cpu_context_is_bit_identical_to_transposed_probs_form() -> Result<()> {
        let dev = Device::Cpu;
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            Ok(t.flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .map(|x| x.to_bits())
                .collect())
        };
        // (b, n_head, n_kv, dk, dv, chunk lengths); a chunk of 1 is a decode
        // step.
        let cases: [(usize, usize, usize, usize, usize, &[usize]); 7] = [
            (1, 4, 4, 64, 64, &[3, 1, 2, 1]),
            (1, 16, 8, 128, 128, &[5, 1, 70, 1]),
            (1, 32, 2, 64, 96, &[1, 1, 1, 9]),
            (1, 8, 1, 192, 128, &[7, 1]),
            (1, 4, 2, 64, 128, &[520, 600, 1]),
            (1, 4, 2, 64, 64, &[600, 16, 1]),
            (2, 8, 2, 64, 96, &[1, 40, 1, 600, 1]),
        ];
        let scale = 0.125;
        for (b, n_head, n_kv, dk, dv, chunks) in cases {
            let rep = n_head / n_kv;
            let total: usize = chunks.iter().sum();
            let fill = |shape: (usize, usize, usize, usize), salt: f32| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                let data: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7 + salt).sin()).collect();
                Tensor::from_vec(data, shape, &dev)
            };
            let q = fill((b, n_head, total, dk), 0.1)?;
            let k = fill((b, n_kv, total, dk), 0.2)?;
            let v = fill((b, n_kv, total, dv), 0.3)?;
            let mut kv: KvCache = None;
            let mut offset = 0;
            for &seq in chunks {
                let mask = if seq > 1 {
                    Some(crate::moe::causal_mask(seq, offset, &dev)?)
                } else {
                    None
                };
                let q = q.narrow(2, offset, seq)?;
                let k_new = k.narrow(2, offset, seq)?;
                let v_new = v.narrow(2, offset, seq)?;
                let got_decode = cached_attention(
                    &mut kv,
                    &q,
                    k_new,
                    v_new,
                    mask.as_ref(),
                    scale,
                )?;
                offset += seq;

                // The gemm CPU `probs · v` form must stay bit-identical to the
                // accelerator `vᵀ · probsᵀ` form across every shape.
                let cache = kv.as_ref().unwrap();
                let got = cached_attention_gemm(
                    cache,
                    &q,
                    b,
                    n_head,
                    n_kv,
                    seq,
                    dk,
                    dv,
                    mask.as_ref(),
                    scale,
                )?;
                let k_cache = cache.k.narrow(2, 0, offset)?.transpose(2, 3)?;
                let v_cache = cache.v.narrow(2, 0, offset)?.transpose(2, 3)?;
                let q = q.contiguous()?.reshape((b, n_kv, rep * seq, dk))?;
                let scores = (q.matmul(&k_cache)? * scale)?.reshape((b, n_head, seq, offset))?;
                let scores = match &mask {
                    Some(m) => scores.broadcast_add(m)?,
                    None => scores,
                };
                let probs = softmax_last_dim(&scores)?.reshape((b, n_kv, rep * seq, offset))?;
                let want = v_cache
                    .matmul(&probs.transpose(2, 3)?.contiguous()?)?
                    .reshape((b, n_kv, dv, rep, seq))?
                    .permute((0, 4, 1, 3, 2))?
                    .contiguous()?
                    .reshape((b, seq, n_head * dv))?;
                assert_eq!(got.dims(), want.dims());
                assert!(
                    bits(&got)? == bits(&want)?,
                    "context differs: b {b}, n_head {n_head}, n_kv {n_kv}, dk {dk}, \
                     dv {dv}, seq {seq}, seq_total {offset}"
                );
                // And the fused CPU decode path (`b = 1, seq = 1, mask = None`)
                // must agree with the gemm path to tight f32 rounding parity.
                assert_eq!(got_decode.dims(), want.dims());
                let max_err = (&got_decode - &want)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    max_err < 1e-5,
                    "fused decode attention diverged ({max_err}): b {b}, n_head {n_head}, \
                     n_kv {n_kv}, dk {dk}, dv {dv}, seq {seq}, seq_total {offset}"
                );
            }
        }
        Ok(())
    }

    /// Appending past the capacity grows the buffers geometrically and
    /// carries the cached rows over; truncation lowers the logical length
    /// without copying, and later appends overwrite the freed tail.
    #[test]
    fn kv_cache_grows_and_truncates_in_place() -> Result<()> {
        let dev = Device::Cpu;
        let (b, n_kv, d) = (1usize, 2usize, 4usize);
        let mut cache = SeqKvCache {
            k: Tensor::zeros((b, n_kv, 3, d), DType::F32, &dev)?,
            v: Tensor::zeros((b, n_kv, 3, d), DType::F32, &dev)?,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        // Five single-row appends: capacity 3 doubles to 6 on the 4th.
        for i in 0..5usize {
            let row: Vec<f32> = (0..b * n_kv * d).map(|x| (i * 100 + x) as f32).collect();
            let k = Tensor::from_vec(row.clone(), (b, n_kv, 1, d), &dev)?;
            let v = Tensor::from_vec(row, (b, n_kv, 1, d), &dev)?;
            cache.append(&k, &v)?;
        }
        assert_eq!(cache.len(), 5);
        assert_eq!(cache.k.dims(), &[b, n_kv, 6, d], "capacity doubled past 3");
        for i in 0..5usize {
            let got: Vec<f32> = cache
                .k
                .narrow(2, i, 1)?
                .flatten_all()?
                .to_vec1()?;
            let want: Vec<f32> = (0..b * n_kv * d).map(|x| (i * 100 + x) as f32).collect();
            assert_eq!(got, want, "row {i} survived the growth");
        }

        let mut kv = Some(cache);
        truncate_kv(&mut kv, 2);
        let cache = kv.as_mut().unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.k.dims(), &[b, n_kv, 6, d], "buffers stay allocated");

        // The next append lands at row 2, overwriting the truncated tail.
        let row: Vec<f32> = (0..b * n_kv * d).map(|x| (999 + x) as f32).collect();
        let k = Tensor::from_vec(row.clone(), (b, n_kv, 1, d), &dev)?;
        let v = Tensor::from_vec(row, (b, n_kv, 1, d), &dev)?;
        cache.append(&k, &v)?;
        assert_eq!(cache.len(), 3);
        let tail: Vec<f32> = cache.k.narrow(2, 2, 1)?.flatten_all()?.to_vec1()?;
        let want: Vec<f32> = (0..b * n_kv * d).map(|x| (999 + x) as f32).collect();
        assert_eq!(tail, want, "the new row overwrote the freed tail");
        Ok(())
    }

    /// Append, growth, truncate, and grouped attention on a supported
    /// accelerator — the same checks as the CPU tests, per enabled backend
    /// feature (nothing runs on the CPU-only default build).
    #[cfg(any(feature = "metal", feature = "cuda", feature = "vulkan"))]
    fn device_cache_checks(dev: &Device) -> Result<()> {
        let cpu = Device::Cpu;
        let (b, n_head, n_kv, d, dv) = (1usize, 4usize, 2usize, 6usize, 5usize);
        let rep = n_head / n_kv;
        let scale = 0.37;
        let total = 5usize;
        let prefill = 3usize;
        let q = Tensor::randn(0f32, 1f32, (b, n_head, total, d), &cpu)?.to_device(dev)?;
        let k = Tensor::randn(0f32, 1f32, (b, n_kv, total, d), &cpu)?.to_device(dev)?;
        let v = Tensor::randn(0f32, 1f32, (b, n_kv, total, dv), &cpu)?.to_device(dev)?;

        let mut kv: KvCache = None;
        let mut got = cached_attention(
            &mut kv,
            &q.narrow(2, 0, prefill)?,
            k.narrow(2, 0, prefill)?,
            v.narrow(2, 0, prefill)?,
            Some(&crate::moe::causal_mask(prefill, 0, dev)?),
            scale,
        )?;
        for i in prefill..total {
            let ctx = cached_attention(
                &mut kv,
                &q.narrow(2, i, 1)?,
                k.narrow(2, i, 1)?,
                v.narrow(2, i, 1)?,
                None,
                scale,
            )?;
            got = Tensor::cat(&[got, ctx], 1)?;
        }
        let (kr, vr) = (repeat_kv(k.clone(), rep)?, repeat_kv(v.clone(), rep)?);
        let scores = (q.matmul(&kr.t()?)? * scale)?
            .broadcast_add(&crate::moe::causal_mask(total, 0, dev)?)?;
        let want = softmax_last_dim(&scores)?
            .matmul(&vr)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, total, n_head * dv))?;
        let max = (got - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(max < 1e-4, "grouped attention diverges on {dev:?}: {max}");

        // Growth past the initial capacity, then truncate-then-overwrite.
        let mut cache = Some(SeqKvCache::new(&k.narrow(2, 0, 1)?, &v.narrow(2, 0, 1)?)?);
        let c = cache.as_mut().unwrap();
        assert_eq!(c.k().dims()[2], KV_CACHE_MIN_CAP);
        for i in 1..KV_CACHE_MIN_CAP + 2 {
            c.append(&k.narrow(2, i % total, 1)?, &v.narrow(2, i % total, 1)?)?;
        }
        assert_eq!(c.len(), KV_CACHE_MIN_CAP + 1);
        let cap_before = c.k().dims()[2];
        assert!(cap_before >= c.len(), "buffers grew past the initial capacity");
        let kept: Vec<f32> = c
            .k()
            .narrow(2, 0, 2)?
            .flatten_all()?
            .to_vec1()?;
        truncate_kv(&mut cache, 2);
        let c = cache.as_mut().unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.k().dims()[2], cap_before, "buffers stay allocated");
        c.append(&k.narrow(2, 0, 1)?, &v.narrow(2, 0, 1)?)?;
        assert_eq!(c.len(), 3);
        let kept_after: Vec<f32> = c
            .k()
            .narrow(2, 0, 2)?
            .flatten_all()?
            .to_vec1()?;
        assert_eq!(kept, kept_after, "truncate kept the kept rows");
        Ok(())
    }

    // The engine accepts hosts whose accelerator feature is compiled in but
    // whose device is absent (it falls back to the CPU), so these tests skip
    // on device-creation failure instead of blocking such test runs.
    #[cfg(feature = "metal")]
    #[test]
    fn cache_ops_on_metal() -> Result<()> {
        match Device::new_metal(0) {
            Ok(dev) => device_cache_checks(&dev),
            Err(e) => {
                eprintln!("skipping cache_ops_on_metal: no device ({e})");
                Ok(())
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cache_ops_on_cuda() -> Result<()> {
        match Device::new_cuda(0) {
            Ok(dev) => device_cache_checks(&dev),
            Err(e) => {
                eprintln!("skipping cache_ops_on_cuda: no device ({e})");
                Ok(())
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn cache_ops_on_vulkan() -> Result<()> {
        match Device::new_vulkan(0) {
            Ok(dev) => device_cache_checks(&dev),
            Err(e) => {
                eprintln!("skipping cache_ops_on_vulkan: no device ({e})");
                Ok(())
            }
        }
    }

    /// Qwen3-VL sections `[24, 20, 20, 0]` over 64 frequency pairs: the
    /// interleaved layout leaves pairs 61 and 62 to the (zero) extra
    /// position, and nothing else.
    #[test]
    fn imrope_text_positions_only_zero_the_extra_sector() {
        let mut f = vec![1.0f32; 64];
        mrope_text_mask(&mut f, [24, 20, 20, 0], true);
        let zeroed: Vec<usize> = (0..64).filter(|&i| f[i] == 0.0).collect();
        assert_eq!(zeroed, vec![61, 62]);

        // Plain M-RoPE covering every pair is exactly 1-D RoPE.
        let mut g = vec![1.0f32; 64];
        mrope_text_mask(&mut g, [16, 24, 24, 0], false);
        assert!(g.iter().all(|&x| x == 1.0));
        // …and a short section list leaves the tail to the extra position.
        let mut g = vec![1.0f32; 8];
        mrope_text_mask(&mut g, [2, 1, 1, 0], false);
        assert_eq!(g, vec![1.0; 8], "sections wrap every sum(sections) pairs");
        let mut g = vec![1.0f32; 8];
        mrope_text_mask(&mut g, [2, 1, 1, 2], false);
        assert_eq!(g, vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    }

    /// Partial rotation leaves the trailing dims untouched and rotates the
    /// leading slice exactly like a full-width table over it.
    #[test]
    fn partial_rope_rotates_only_the_leading_slice() -> Result<()> {
        let dev = Device::Cpu;
        let rope = Rope::new(4, 10_000.0, 16, RopeStyle::Neox, &dev)?;
        let x = Tensor::randn(0f32, 1f32, (1, 2, 3, 8), &dev)?;
        let y = rope.apply_leading(&x, 5)?;
        let tail_diff = (y.narrow(3, 4, 4)? - x.narrow(3, 4, 4)?)?
            .abs()?
            .flatten_all()?
            .max(0)?;
        assert_eq!(tail_diff.to_scalar::<f32>()?, 0.0);
        let head = rope.apply(&x.narrow(3, 0, 4)?.contiguous()?, 5)?;
        let head_diff = (y.narrow(3, 0, 4)? - head)?.abs()?.flatten_all()?.max(0)?;
        assert_eq!(head_diff.to_scalar::<f32>()?, 0.0);
        Ok(())
    }

    fn run_multi_chunk_kv(dev: &Device) -> Result<(Tensor, Tensor, Vec<Tensor>)> {
        let cpu = Device::Cpu;
        let (b, n_head, n_kv, d) = (1usize, 16usize, 8usize, 16usize);
        let chunks = [16usize, 12usize, 16usize];
        let total: usize = chunks.iter().sum();
        // Deterministic inputs built on CPU so both backends see identical bits.
        let make_tensor = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let len = shape.0 * shape.1 * shape.2 * shape.3;
            let data: Vec<f32> = (0..len)
                .map(|i| ((i as f32) * 0.13 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(data, shape, &cpu)?.to_device(dev)
        };
        let q_all = make_tensor((b, n_head, total, d), 1.0)?;
        let k_all = make_tensor((b, n_kv, total, d), 2.0)?;
        let v_all = make_tensor((b, n_kv, total, d), 3.0)?;
        let scale = 1.0 / (d as f64).sqrt();

        let mut kv: KvCache = None;
        let mut outs = Vec::with_capacity(chunks.len());
        let mut pos = 0usize;
        for &len in &chunks {
            let q = q_all.narrow(2, pos, len)?;
            let k = k_all.narrow(2, pos, len)?;
            let v = v_all.narrow(2, pos, len)?;
            let mask = crate::moe::causal_mask(len, pos, dev)?;
            let out = cached_attention(&mut kv, &q, k, v, Some(&mask), scale)?;
            outs.push(out.to_device(&cpu)?);
            pos += len;
        }
        let cache = kv.expect("kv populated");
        let k_fin = cache.k().narrow(2, 0, cache.len())?.contiguous()?.to_device(&cpu)?;
        let v_fin = cache.v().narrow(2, 0, cache.len())?.contiguous()?.to_device(&cpu)?;
        Ok((k_fin, v_fin, outs))
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
    }

    #[test]
    fn kv_cache_multi_chunk_append_and_grow_cpu() -> Result<()> {
        let (k, v, outs) = run_multi_chunk_kv(&Device::Cpu)?;
        assert_eq!(k.dims(), &[1, 8, 44, 16]);
        assert_eq!(v.dims(), &[1, 8, 44, 16]);
        assert_eq!(outs.len(), 3);
        Ok(())
    }

    /// Regression test for contiguous CUDA `copy_strided_src` overrunning
    /// past `src_l.shape().elem_count()` into adjacent KV-cache heads:
    /// chunk 1 (16 rows -> cap 32), chunk 2 (12 rows; 8 * 12 = 96 > 16),
    /// chunk 3 (16 rows -> triggers `grow()`).
    #[cfg(feature = "cuda")]
    #[test]
    fn kv_cache_multi_chunk_append_and_grow_matches_cpu_on_cuda() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (k_cpu, v_cpu, outs_cpu) = run_multi_chunk_kv(&Device::Cpu)?;
        let (k_gpu, v_gpu, outs_gpu) = run_multi_chunk_kv(&dev)?;
        let dk = max_abs_diff(&k_cpu, &k_gpu)?;
        let dv = max_abs_diff(&v_cpu, &v_gpu)?;
        assert!(dk < 1e-4, "cached K max_abs_diff={dk}");
        assert!(dv < 1e-4, "cached V max_abs_diff={dv}");
        for (i, (oc, og)) in outs_cpu.iter().zip(outs_gpu.iter()).enumerate() {
            let d = max_abs_diff(oc, og)?;
            assert!(d < 1e-4, "chunk {i} attn out max_abs_diff={d}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_matches_gemm_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, &[usize])] = &[
            (32, 8, 128, 128, &[1, 7, 16, 129, 1025, 3223]),
            (16, 4, 192, 128, &[33, 257]),
            (8, 4, 70, 66, &[17, 300]),
        ];
        for &(n_head, n_kv, dk, dv, lens) in cases {
            let max_len = *lens.iter().max().unwrap();
            let scale = 1.0 / (dk as f64).sqrt();
            let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5).collect();
                Tensor::from_vec(v, shape, &cpu)
            };
            let k_all = make((1, n_kv, max_len, dk), 1.3)?;
            let v_all = make((1, n_kv, max_len, dv), 2.7)?;
            let q_step = make((1, n_head, 1, dk), 4.1)?;
            let q_gpu = q_step.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in lens {
                // Append in a mix of prefill bulk and single-token steps so
                // `kv_append_f32` and `grow()` are both exercised.
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new(&k_bulk, &v_bulk)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all.narrow(2, pos, 1)?.to_device(&dev)?;
                let got = cached_attention(&mut kv_gpu, &q_gpu, k_one, v_one, None, scale)?
                    .to_device(&cpu)?;
                pos += 1;
                assert_eq!(pos, target_len);

                let ref_cache = SeqKvCache {
                    k: k_all.narrow(2, 0, target_len)?.contiguous()?,
                    v: v_all.narrow(2, 0, target_len)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_cache, &q_step, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff = max_abs_diff(&got, &want)?;
                assert!(
                    diff < 1e-4,
                    "shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_scratch_grows_and_reuses_across_split_threshold() -> Result<()> {
        let Ok(dev) = candle_core::Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        let (n_head, n_kv, dk, dv, cap) = (32usize, 8usize, 64usize, 64usize, 320usize);
        let scale = 1.0f32 / (dk as f32).sqrt();
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.071 + seed).sin() * 0.4).collect();
            Tensor::from_vec(v, shape, &candle_core::Device::Cpu)?.to_device(&dev)
        };
        let q = make((1, n_head, 1, dk), 0.5)?;
        let k = make((1, n_kv, cap, dk), 1.1)?;
        let v = make((1, n_kv, cap, dv), 2.3)?;

        // Start from an empty session-owned scratch slot.
        let mut scratch: Option<CudaSplitScratch> = None;
        CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.set(0));

        // Below split threshold (n_splits == 1): allocates initial small scratch.
        let _ = cached_attention_cuda_decode(
            &q, &k, &v, None, &mut scratch, 1, n_head, n_kv, 32, dk, dv, scale,
        )?;
        let after_small = CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.get());
        assert_eq!(after_small, 1, "expected 1 allocation for small context");

        // Above split threshold (n_splits == 5): must grow and replace the cached slot.
        let _ = cached_attention_cuda_decode(
            &q, &k, &v, None, &mut scratch, 1, n_head, n_kv, 257, dk, dv, scale,
        )?;
        let after_grow = CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.get());
        assert_eq!(after_grow, 2, "expected 1 growth allocation across split threshold");

        // Next call at larger seq_total with the same n_splits (5) must reuse the grown slot.
        let _ = cached_attention_cuda_decode(
            &q, &k, &v, None, &mut scratch, 1, n_head, n_kv, 300, dk, dv, scale,
        )?;
        let after_reuse = CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.get());
        assert_eq!(after_reuse, 2, "expected grown scratch slot to be reused");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_concurrent_threads_sharing_device_match_isolated() -> Result<()> {
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = candle_core::Device::Cpu;
        let (n_head, n_kv, dk, dv, seq_total) = (16usize, 4usize, 128usize, 128usize, 512usize);
        let scale = 1.0f32 / (dk as f32).sqrt();
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.097 + seed).sin() * 0.5).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        let inputs = [
            (
                make((1, n_head, 1, dk), 0.3)?,
                make((1, n_kv, seq_total, dk), 1.7)?,
                make((1, n_kv, seq_total, dv), 2.9)?,
            ),
            (
                make((1, n_head, 1, dk), 4.1)?,
                make((1, n_kv, seq_total, dk), 5.3)?,
                make((1, n_kv, seq_total, dv), 6.7)?,
            ),
        ];
        let mut ref_scratch: Option<CudaSplitScratch> = None;
        let refs = [
            cached_attention_cuda_decode(
                &inputs[0].0, &inputs[0].1, &inputs[0].2, None, &mut ref_scratch, 1, n_head, n_kv, seq_total, dk, dv, scale,
            )?
            .to_device(&cpu)?,
            cached_attention_cuda_decode(
                &inputs[1].0, &inputs[1].1, &inputs[1].2, None, &mut ref_scratch, 1, n_head, n_kv, seq_total, dk, dv, scale,
            )?
            .to_device(&cpu)?,
        ];
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let handles: Vec<_> = inputs
            .into_iter()
            .zip(refs)
            .map(|((q, k, v), expected)| {
                let barrier = std::sync::Arc::clone(&barrier);
                let cpu = cpu.clone();
                std::thread::spawn(move || -> Result<()> {
                    let mut scratch: Option<CudaSplitScratch> = None;
                    barrier.wait();
                    for iter in 0..32 {
                        let got = cached_attention_cuda_decode(
                            &q, &k, &v, None, &mut scratch, 1, n_head, n_kv, seq_total, dk, dv, scale,
                        )?
                        .to_device(&cpu)?;
                        let diff = max_abs_diff(&got, &expected)?;
                        assert!(diff < 1e-4, "iter {iter}: max_abs_diff={diff}");
                    }
                    Ok(())
                })
            })
            .collect();
        for h in handles {
            h.join().expect("worker thread panicked")?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_f16_kv_cache_type_bytes_clamp_and_fork() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (b, n_kv, dk, dv) = (1usize, 2usize, 8usize, 6usize);
        let mk = |seq: usize, d: usize, val: f32| -> Result<Tensor> {
            Tensor::full(val, (b, n_kv, seq, d), &cpu)?.to_device(&dev)
        };
        let k0 = mk(4, dk, 1.5)?;
        let v0 = mk(4, dv, -0.5)?;

        let mut kv_f32 = Some(SeqKvCache::new_typed(&k0, &v0, KvCacheType::F32)?);
        let mut kv_f16 = Some(SeqKvCache::new_typed(&k0, &v0, KvCacheType::F16)?);
        let kv_q8 = SeqKvCache::new_typed(&k0, &v0, KvCacheType::Q8)?;

        assert_eq!(kv_f16.as_ref().unwrap().cache_type(), KvCacheType::F16);
        assert_eq!(kv_f16.as_ref().unwrap().k().dtype(), DType::F16);
        assert_eq!(kv_f16.as_ref().unwrap().v().dtype(), DType::F16);
        // Q8 is now natively supported on CUDA with U8 codes + F32 scales.
        assert_eq!(kv_q8.cache_type(), KvCacheType::Q8);
        assert_eq!(kv_q8.k().dtype(), DType::U8);
        assert_eq!(kv_q8.v().dtype(), DType::U8);
        assert_eq!(kv_q8.k_scale().unwrap().dtype(), DType::F32);
        assert_eq!(kv_q8.v_scale().unwrap().dtype(), DType::F32);

        // Bulk append with values beyond ±65504 and a NaN to verify clamping
        // matches CPU `encode_f16` (finite clamp + NaN preservation).
        let k_vals = [1.5f32, -0.333, 1e6, -1e6, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0];
        let mut k_bulk_vec = Vec::with_capacity(b * n_kv * 2 * dk);
        for _ in 0..b * n_kv * 2 {
            k_bulk_vec.extend_from_slice(&k_vals);
        }
        let k_bulk = Tensor::from_vec(k_bulk_vec, (b, n_kv, 2, dk), &cpu)?.to_device(&dev)?;
        let v_bulk = mk(2, dv, 2.25)?;
        kv_f32.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
        kv_f16.as_mut().unwrap().append(&k_bulk, &v_bulk)?;

        // Single-row append with extreme values as well (`kv_append_f16`).
        let k_one = Tensor::from_vec([k_vals, k_vals].concat(), (b, n_kv, 1, dk), &cpu)?.to_device(&dev)?;
        let v_one = mk(1, dv, -1.75)?;
        kv_f32.as_mut().unwrap().append(&k_one, &v_one)?;
        kv_f16.as_mut().unwrap().append(&k_one, &v_one)?;

        assert_eq!(kv_f16.as_ref().unwrap().len(), 3);
        assert_eq!(kv_bytes(&kv_f16) * 2, kv_bytes(&kv_f32));

        let k_got = kv_f16
            .as_ref()
            .unwrap()
            .k()
            .narrow(2, 0, 3)?
            .to_dtype(DType::F32)?
            .to_device(&cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for row in k_got.chunks_exact(dk) {
            assert_eq!(row[0], 1.5);
            assert!((row[1] + 0.333).abs() < 1e-3);
            assert_eq!(row[2], 65504.0);
            assert_eq!(row[3], -65504.0);
            assert_eq!(row[4], 65504.0);
            assert_eq!(row[5], -65504.0);
            assert!(row[6].is_nan());
            assert_eq!(row[7], 0.0);
        }

        let forked = fork_kv(&kv_f16, 2, &dev)?;
        assert_eq!(forked.as_ref().unwrap().cache_type(), KvCacheType::F16);
        assert_eq!(forked.as_ref().unwrap().k().dtype(), DType::F16);
        assert_eq!(kv_bytes(&forked) * 2, kv_bytes(&fork_kv(&kv_f32, 2, &dev)?));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_f16_matches_f32_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let round_f16 = |t: &Tensor| -> Result<Tensor> {
            let d = t.dim(3)?;
            let mut x: Vec<f32> = t.flatten_all()?.to_vec1()?;
            for row in x.chunks_mut(d) {
                let src = row.to_vec();
                let mut h = vec![half::f16::ZERO; d];
                crate::kv_compress::encode_f16(&src, &mut h);
                let _ = KvRows::F16(&h).row(0, d, row);
            }
            Tensor::from_vec(x, t.shape(), &cpu)
        };
        let cases: &[(usize, usize, usize, usize, &[usize])] = &[
            (32, 8, 128, 128, &[16, 128, 129, 256, 513]),
            (16, 4, 192, 128, &[33, 257]),
            (8, 4, 70, 66, &[17, 300]),
        ];
        for &(n_head, n_kv, dk, dv, lens) in cases {
            let max_len = *lens.iter().max().unwrap();
            let scale = 1.0 / (dk as f64).sqrt();
            let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5).collect();
                Tensor::from_vec(v, shape, &cpu)
            };
            let k_all = make((1, n_kv, max_len, dk), 1.3)?;
            let v_all = make((1, n_kv, max_len, dv), 2.7)?;
            let k_f16_ref = round_f16(&k_all)?;
            let v_f16_ref = round_f16(&v_all)?;
            let q_step = make((1, n_head, 1, dk), 4.1)?;
            let q_gpu = q_step.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in lens {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, KvCacheType::F16)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all.narrow(2, pos, 1)?.to_device(&dev)?;
                let got = cached_attention_typed(
                    &mut kv_gpu,
                    KvCacheType::F16,
                    &q_gpu,
                    k_one,
                    v_one,
                    None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;
                assert_eq!(pos, target_len);

                let ref_exact = SeqKvCache {
                    k: k_all.narrow(2, 0, target_len)?.contiguous()?,
                    v: v_all.narrow(2, 0, target_len)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want_f32 = cached_attention_gemm(
                    &ref_exact, &q_step, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let ref_rounded = SeqKvCache {
                    k: k_f16_ref.narrow(2, 0, target_len)?.contiguous()?,
                    v: v_f16_ref.narrow(2, 0, target_len)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want_rounded = cached_attention_gemm(
                    &ref_rounded, &q_step, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff_rounded = max_abs_diff(&got, &want_rounded)?;
                let diff_f32 = max_abs_diff(&got, &want_f32)?;
                assert!(
                    diff_rounded < 1e-4,
                    "shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: vs rounded F32 max_abs_diff={diff_rounded}"
                );
                assert!(
                    diff_f32 < 5e-3,
                    "shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: vs exact F32 max_abs_diff={diff_f32}"
                );
            }

            // Also verify the device-position-indirect `gqa_decode_split_pos_f16` kernel
            // for both `n_splits == 1` and `n_splits > 1`.
            let c = kv_gpu.as_ref().unwrap();
            let cuda_dev = dev.as_cuda_device()?;
            for &seq_check in &[16usize, max_len] {
                let n_splits = if seq_check <= 128 { 1 } else { 4 };
                let (need_ml, need_v) = split_scratch_lens(1, n_head, n_splits, dv);
                let mut ml = cuda_dev.alloc_zeros::<f32>(need_ml)?;
                let mut pv = cuda_dev.alloc_zeros::<f32>(need_v)?;
                let pos_dev = cuda_dev.cuda_stream().clone_htod(&[(seq_check - 1) as u32]).map_err(candle_core::Error::wrap)?;
                let got_pos = cached_attention_cuda_decode_pos(
                    &q_gpu, c.k(), c.v(), None, n_head, n_kv, &pos_dev, n_splits, dk, dv, scale as f32, &mut ml, &mut pv,
                )?.to_device(&cpu)?;
                let ref_rounded = SeqKvCache {
                    k: k_f16_ref.narrow(2, 0, seq_check)?.contiguous()?,
                    v: v_f16_ref.narrow(2, 0, seq_check)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: seq_check,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_rounded, &q_step, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff = max_abs_diff(&got_pos, &want)?;
                assert!(
                    diff < 1e-4,
                    "pos kernel shape=({n_head},{n_kv},{dk},{dv}) seq={seq_check} n_splits={n_splits}: max_abs_diff={diff}"
                );
            }
        }

        // Verify bulk prefill (`cached_attention_gemm` path with mask) on CUDA F16 KV.
        let (n_head, n_kv, dk, dv, seq) = (8usize, 2usize, 64usize, 64usize, 24usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.131 + seed).sin() * 0.5).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        let q = make((1, n_head, seq, dk), 0.7)?;
        let k = make((1, n_kv, seq, dk), 1.9)?;
        let v = make((1, n_kv, seq, dv), 3.1)?;
        let mask = crate::moe::causal_mask(seq, 0, &dev)?;
        let mut kv_f32: KvCache = None;
        let mut kv_f16: KvCache = None;
        let out_f32 = cached_attention_typed(&mut kv_f32, KvCacheType::F32, &q, k.clone(), v.clone(), Some(&mask), scale)?.to_device(&cpu)?;
        let out_f16 = cached_attention_typed(&mut kv_f16, KvCacheType::F16, &q, k, v, Some(&mask), scale)?.to_device(&cpu)?;
        assert_eq!(kv_f16.as_ref().unwrap().cache_type(), KvCacheType::F16);
        assert_eq!(kv_bytes(&kv_f16) * 2, kv_bytes(&kv_f32));
        let prefill_diff = max_abs_diff(&out_f16, &out_f32)?;
        assert!(prefill_diff < 5e-3, "CUDA F16 prefill max_abs_diff={prefill_diff}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_batched_f32_and_f16_matches_gemm_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let round_f16 = |t: &Tensor| -> Result<Tensor> {
            let d = t.dim(3)?;
            let mut x: Vec<f32> = t.flatten_all()?.to_vec1()?;
            for row in x.chunks_mut(d) {
                let src = row.to_vec();
                let mut h = vec![half::f16::ZERO; d];
                crate::kv_compress::encode_f16(&src, &mut h);
                let _ = KvRows::F16(&h).row(0, d, row);
            }
            Tensor::from_vec(x, t.shape(), &cpu)
        };
        // Cover b = 2, 4, 8 across both vec4-aligned and unaligned dims,
        // both single-split (seq_total <= 128) and multi-split (n_splits > 1),
        // and both F32 and F16 KV caches.
        let shapes: &[(usize, usize, usize, usize, &[usize])] = &[
            (16, 4, 128, 128, &[17, 128, 257]),
            (8, 4, 70, 66, &[15, 260]),
            (32, 8, 128, 128, &[33, 1025]),
        ];
        for &b in &[2usize, 4, 8] {
            for &(n_head, n_kv, dk, dv, lens) in shapes {
                let max_len = *lens.iter().max().unwrap();
                let scale = 1.0 / (dk as f64).sqrt();
                let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
                    let n = shape.0 * shape.1 * shape.2 * shape.3;
                    let v: Vec<f32> = (0..n)
                        .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                        .collect();
                    Tensor::from_vec(v, shape, &cpu)
                };
                let k_all = make((b, n_kv, max_len, dk), 1.3 + b as f32)?;
                let v_all = make((b, n_kv, max_len, dv), 2.7 + b as f32)?;
                let k_f16_ref = round_f16(&k_all)?;
                let v_f16_ref = round_f16(&v_all)?;
                let q_step = make((b, n_head, 1, dk), 4.1 + b as f32)?;
                let q_gpu = q_step.to_device(&dev)?;

                for &ty in &[KvCacheType::F32, KvCacheType::F16] {
                    let mut kv_gpu: KvCache = None;
                    let mut pos = 0usize;
                    for &target_len in lens {
                        let need = target_len - pos;
                        if need > 1 {
                            let k_bulk = k_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                            let v_bulk = v_all.narrow(2, pos, need - 1)?.to_device(&dev)?;
                            if kv_gpu.is_none() {
                                kv_gpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, ty)?);
                            }
                            kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                            pos += need - 1;
                        }
                        let k_one = k_all.narrow(2, pos, 1)?.to_device(&dev)?;
                        let v_one = v_all.narrow(2, pos, 1)?.to_device(&dev)?;
                        let got = cached_attention_typed(
                            &mut kv_gpu,
                            ty,
                            &q_gpu,
                            k_one,
                            v_one,
                            None,
                            scale,
                        )?
                        .to_device(&cpu)?;
                        pos += 1;
                        assert_eq!(got.dims(), &[b, 1, n_head * dv]);

                        let (rk, rv) = if ty == KvCacheType::F16 {
                            (&k_f16_ref, &v_f16_ref)
                        } else {
                            (&k_all, &v_all)
                        };
                        let ref_cache = SeqKvCache {
                            k: rk.narrow(2, 0, target_len)?.contiguous()?,
                            v: rv.narrow(2, 0, target_len)?.contiguous()?,
                            k_scale: None,
                            v_scale: None,
                            ty: KvCacheType::F32,
                            len: target_len,
                            #[cfg(feature = "cuda")]
                            split_scratch: None,
                            #[cfg(feature = "vulkan")]
                            vulkan_split_scratch: None,
                        };
                        let want = cached_attention_gemm(
                            &ref_cache, &q_step, b, n_head, n_kv, 1, dk, dv, None, scale,
                        )?;
                        let diff = max_abs_diff(&got, &want)?;
                        assert!(
                            diff < 1e-4,
                            "b={b} ty={ty:?} shape=({n_head},{n_kv},{dk},{dv}) seq={target_len}: max_abs_diff={diff}"
                        );
                    }

                    // Explicitly test both single-split (n_splits=1) and multi-split (n_splits=4)
                    // across ungrouped (`g_tile=1`) and grouped (`g_tile=4, 8`) kernels.
                    let c = kv_gpu.as_ref().unwrap();
                    let cuda_dev = dev.as_cuda_device()?;
                    let (rk, rv) = if ty == KvCacheType::F16 {
                        (&k_f16_ref, &v_f16_ref)
                    } else {
                        (&k_all, &v_all)
                    };
                    let ref_cache = SeqKvCache {
                        k: rk.contiguous()?,
                        v: rv.contiguous()?,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: max_len,
                        #[cfg(feature = "cuda")]
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_gemm(
                        &ref_cache, &q_step, b, n_head, n_kv, 1, dk, dv, None, scale,
                    )?;
                    for &g_tile in &[1usize, 4, 8] {
                        for &n_splits in &[1usize, 4] {
                            let (need_ml, need_v) = split_scratch_lens(b, n_head, n_splits, dv);
                            let mut ml = cuda_dev.alloc_zeros::<f32>(need_ml)?;
                            let mut pv = cuda_dev.alloc_zeros::<f32>(need_v)?;
                            let got = launch_gqa_decode_split(
                                cuda_dev,
                                &q_gpu,
                                c.k(),
                                c.v(),
                                b,
                                n_head,
                                n_kv,
                                GqaPosArg::Host(max_len),
                                dk,
                                dv,
                                g_tile,
                                n_splits,
                                scale as f32,
                                &mut ml,
                                &mut pv,
                            )?
                            .to_device(&cpu)?;
                            let diff = max_abs_diff(&got, &want)?;
                            assert!(
                                diff < 1e-4,
                                "direct b={b} ty={ty:?} g_tile={g_tile} n_splits={n_splits} shape=({n_head},{n_kv},{dk},{dv}): max_abs_diff={diff}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_grouped_tiles_match_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Exercise arbitrary GQA ratios (rep = 1, 2, 3, 5, 7, 8, 12), d <= 128 and d > 128
        // (including d=256 and asymmetric 192/128 and non-vec4 70/66), across b = 1 and b = 4.
        let cases: &[(usize, usize, usize, usize, usize, usize)] = &[
            (1, 4, 4, 64, 64, 300),     // rep=1 (MHA)
            (1, 8, 4, 128, 128, 300),   // rep=2
            (1, 12, 4, 128, 128, 300),  // rep=3 (partial g4/g8 tile)
            (1, 20, 4, 128, 128, 300),  // rep=5 (partial g8 tile, 2 g4 tiles)
            (1, 28, 4, 128, 128, 300),  // rep=7 (Qwen2.5-7B shape)
            (1, 32, 4, 128, 128, 300),  // rep=8 (exact g8 tile)
            (1, 24, 2, 256, 256, 300),  // rep=12 (multi-tile g4 & g8, d=256)
            (4, 16, 4, 192, 128, 260),  // rep=4, b=4, asymmetric dk/dv > 128
            (4, 14, 2, 70, 66, 130),    // rep=7, b=4, non-vec4 scalar fallback
        ];
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.107 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };
        let cuda_dev = dev.as_cuda_device()?;
        for &(b, n_head, n_kv, dk, dv, seq_total) in cases {
            let scale = 1.0 / (dk as f64).sqrt();
            let q_cpu = make((b, n_head, 1, dk), 0.7)?;
            let k_cpu = make((b, n_kv, seq_total, dk), 1.9)?;
            let v_cpu = make((b, n_kv, seq_total, dv), 3.1)?;
            let q_gpu = q_cpu.to_device(&dev)?;
            for &ty in &[KvCacheType::F32, KvCacheType::F16] {
                let mut kv_gpu = SeqKvCache::new_typed(&k_cpu.to_device(&dev)?, &v_cpu.to_device(&dev)?, ty)?;
                kv_gpu.append(&k_cpu.to_device(&dev)?, &v_cpu.to_device(&dev)?)?;
                let (k_ref, v_ref) = kv_gpu.f32_rows()?;
                let ref_cache = SeqKvCache {
                    k: k_ref.to_device(&cpu)?,
                    v: v_ref.to_device(&cpu)?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: seq_total,
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_cache, &q_cpu, b, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let mut scratch = None;
                let got_dispatch = cached_attention_cuda_decode(
                    &q_gpu,
                    kv_gpu.k(),
                    kv_gpu.v(),
                    None,
                    &mut scratch,
                    b,
                    n_head,
                    n_kv,
                    seq_total,
                    dk,
                    dv,
                    scale as f32,
                )?
                .to_device(&cpu)?;
                let diff_d = max_abs_diff(&got_dispatch, &want)?;
                assert!(
                    diff_d < 1e-4,
                    "dispatch b={b} ty={ty:?} ({n_head},{n_kv},{dk},{dv}) seq={seq_total}: diff={diff_d}"
                );
                for &g_tile in &[1usize, 4, 8] {
                    for &n_splits in &[1usize, 4] {
                        let (need_ml, need_v) = split_scratch_lens(b, n_head, n_splits, dv);
                        let mut ml = cuda_dev.alloc_zeros::<f32>(need_ml)?;
                        let mut pv = cuda_dev.alloc_zeros::<f32>(need_v)?;
                        let got = launch_gqa_decode_split(
                            cuda_dev,
                            &q_gpu,
                            kv_gpu.k(),
                            kv_gpu.v(),
                            b,
                            n_head,
                            n_kv,
                            GqaPosArg::Host(seq_total),
                            dk,
                            dv,
                            g_tile,
                            n_splits,
                            scale as f32,
                            &mut ml,
                            &mut pv,
                        )?
                        .to_device(&cpu)?;
                        let diff = max_abs_diff(&got, &want)?;
                        assert!(
                            diff < 1e-4,
                            "grouped b={b} ty={ty:?} g_tile={g_tile} n_splits={n_splits} ({n_head},{n_kv},{dk},{dv}): diff={diff}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_cuda_prefill_matches_gemm_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };

        // Cover all three head-dim buckets (d64, d128, d256), GQA ratios,
        // asymmetric (192, 128), non-multiple tail (70, 66), and chunked offsets.
        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (16, 4, 128, 128),
            (32, 8, 128, 128),
            (8, 2, 256, 256),
            (16, 4, 192, 128),
            (4, 4, 192, 128),
            (8, 2, 70, 66),
        ];
        let seq_lens = [2usize, 17, 64, 129, 256];
        let offsets = [0usize, 33, 256];

        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let max_total = offsets.iter().max().unwrap() + seq_lens.iter().max().unwrap();
            let k_cpu = make((1, n_kv, max_total, dk), 1.3)?;
            let v_cpu = make((1, n_kv, max_total, dv), 2.7)?;
            let k_gpu = k_cpu.to_device(&dev)?;
            let v_gpu = v_cpu.to_device(&dev)?;

            let mut mask_builder = crate::moe::CausalMask::new(&dev);
            for &offset in &offsets {
                for &seq_len in &seq_lens {
                    let seq_total = offset + seq_len;
                    let q_cpu = make((1, n_head, seq_len, dk), 0.7 + offset as f32 * 0.01)?;
                    let q_gpu = q_cpu.to_device(&dev)?;
                    let mask_gpu = mask_builder.mask(seq_len, offset)?;

                    // 1) Direct kernel launch against oversized cache buffer (cap > seq_total).
                    let got_direct = cached_attention_cuda_flash_prefill(
                        &q_gpu,
                        &k_gpu,
                        &v_gpu,
                        None,
                        n_head,
                        n_kv,
                        seq_len,
                        offset,
                        dk,
                        dv,
                        scale as f32,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(got_direct.dims(), &[1, seq_len, n_head * dv]);

                    // 2) Full `cached_attention` dispatch (via CausalMask) on GPU.
                    let mut kv_gpu: KvCache = None;
                    if offset > 0 {
                        let k_pre = k_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let v_pre = v_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new(&k_pre, &v_pre)?;
                        c.append(&k_pre, &v_pre)?;
                        kv_gpu = Some(c);
                    }
                    let k_new = k_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let v_new = v_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let got_dispatch = cached_attention(
                        &mut kv_gpu,
                        &q_gpu,
                        k_new,
                        v_new,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(got_dispatch.dims(), &[1, seq_len, n_head * dv]);

                    // Reference: `cached_attention_gemm` on GPU (same math & precision).
                    let ref_cache = SeqKvCache {
                        k: k_gpu.clone(),
                        v: v_gpu.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_gemm(
                        &ref_cache,
                        &q_gpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(want.dims(), &[1, seq_len, n_head * dv]);

                    let diff_direct = max_abs_diff(&got_direct, &want)?;
                    let diff_dispatch = max_abs_diff(&got_dispatch, &want)?;
                    let uses_tc = should_use_cuda_flash_attn_tc(
                        dev.as_cuda_device()?,
                        seq_len,
                        dk,
                        dv,
                    );
                    let tol = if uses_tc { 2e-3 } else { 1e-4 };
                    assert!(
                        diff_direct < tol,
                        "direct shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_direct} (tol={tol})"
                    );
                    assert!(
                        diff_dispatch < tol,
                        "dispatch shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_dispatch} (tol={tol})"
                    );
                    if uses_tc {
                        let got_scalar = cached_attention_cuda_flash_scalar_prefill(
                            &q_gpu,
                            &k_gpu,
                            &v_gpu,
                            None,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        let diff_scalar = max_abs_diff(&got_scalar, &want)?;
                        assert!(
                            diff_scalar < 1e-4,
                            "scalar shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_scalar}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_cuda_prefill_falls_back_for_non_causal_masks() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (n_head, n_kv, dk, dv, seq_len, offset) = (8usize, 2usize, 64usize, 64usize, 17usize, 9usize);
        let seq_total = seq_len + offset;
        let scale = 1.0 / (dk as f64).sqrt();
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.091 + seed).sin() * 0.5).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        let q = make((1, n_head, seq_len, dk), 0.3)?;
        let k = make((1, n_kv, seq_total, dk), 1.7)?;
        let v = make((1, n_kv, seq_total, dv), 2.9)?;

        let build_cache = || -> Result<SeqKvCache> {
            let mut c = SeqKvCache::new(&k, &v)?;
            c.append(&k, &v)?;
            Ok(c)
        };
        let ref_c = build_cache()?;
        let k_pre = k.narrow(2, 0, offset)?;
        let v_pre = v.narrow(2, 0, offset)?;
        let k_new = k.narrow(2, offset, seq_len)?;
        let v_new = v.narrow(2, offset, seq_len)?;
        let reset_kv = || -> Result<KvCache> {
            let mut c = SeqKvCache::new(&k_pre, &v_pre)?;
            c.append(&k_pre, &v_pre)?;
            Ok(Some(c))
        };

        // All-zero mask (bidirectional).
        let zero = Tensor::zeros((1, 1, seq_len, seq_total), DType::F32, &dev)?;
        assert!(!crate::moe::is_causal_mask(&zero, seq_len, offset));

        // Sliding-window mask (window = 4).
        let mut sw = vec![0f32; seq_len * seq_total];
        for i in 0..seq_len {
            let qi = i + offset;
            for j in 0..seq_total {
                if j > qi || qi - j >= 4 {
                    sw[i * seq_total + j] = f32::NEG_INFINITY;
                }
            }
        }
        let sliding = Tensor::from_vec(sw, (1, 1, seq_len, seq_total), &dev)?;
        assert!(!crate::moe::is_causal_mask(&sliding, seq_len, offset));

        // Causal mask built for a DIFFERENT offset must not match.
        let wrong_offset = crate::moe::causal_mask(seq_len, offset + 1, &dev)?;
        assert!(!crate::moe::is_causal_mask(&wrong_offset, seq_len, offset));

        for m in [None, Some(&zero), Some(&sliding)] {
            let mut kv_test = reset_kv()?;
            let got = cached_attention(&mut kv_test, &q, k_new.clone(), v_new.clone(), m, scale)?
                .to_device(&cpu)?;
            let want = cached_attention_gemm(&ref_c, &q, 1, n_head, n_kv, seq_len, dk, dv, m, scale)?
                .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert_eq!(diff, 0.0, "non-causal mask must match cached_attention_gemm bit-for-bit");
        }
        // Sanity: the sliding-window output genuinely differs from full causal.
        let causal = crate::moe::causal_mask(seq_len, offset, &dev)?;
        assert!(crate::moe::is_causal_mask(&causal, seq_len, offset));
        let out_causal = cached_attention(&mut reset_kv()?, &q, k_new.clone(), v_new.clone(), Some(&causal), scale)?
            .to_device(&cpu)?;
        let out_sliding = cached_attention(&mut reset_kv()?, &q, k_new, v_new, Some(&sliding), scale)?
            .to_device(&cpu)?;
        assert!(max_abs_diff(&out_causal, &out_sliding)? > 1e-2);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_cuda_prefill_f16_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };

        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (16, 4, 128, 128),
            (32, 8, 128, 128),
            (8, 2, 256, 256),
            (16, 4, 192, 128),
            (4, 4, 192, 128),
            (8, 2, 70, 66),
        ];
        let seq_lens = [2usize, 17, 64, 129, 256];
        let offsets = [0usize, 33, 256];

        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let max_total = offsets.iter().max().unwrap() + seq_lens.iter().max().unwrap();
            let k_cpu = make((1, n_kv, max_total, dk), 1.3)?;
            let v_cpu = make((1, n_kv, max_total, dv), 2.7)?;
            let k_f16_cpu = k_cpu.to_dtype(DType::F16)?;
            let v_f16_cpu = v_cpu.to_dtype(DType::F16)?;
            let k_f16_gpu = k_f16_cpu.to_device(&dev)?;
            let v_f16_gpu = v_f16_cpu.to_device(&dev)?;
            let k_ref_gpu = k_f16_cpu.to_dtype(DType::F32)?.to_device(&dev)?;
            let v_ref_gpu = v_f16_cpu.to_dtype(DType::F32)?.to_device(&dev)?;

            let mut mask_builder = crate::moe::CausalMask::new(&dev);
            for &offset in &offsets {
                for &seq_len in &seq_lens {
                    let seq_total = offset + seq_len;
                    let q_cpu = make((1, n_head, seq_len, dk), 0.7 + offset as f32 * 0.01)?;
                    let q_gpu = q_cpu.to_device(&dev)?;
                    let mask_gpu = mask_builder.mask(seq_len, offset)?;

                    // 1) Direct kernel launch against oversized F16 buffer (cap > seq_total).
                    let got_direct = cached_attention_cuda_flash_prefill(
                        &q_gpu,
                        &k_f16_gpu,
                        &v_f16_gpu,
                        None,
                        n_head,
                        n_kv,
                        seq_len,
                        offset,
                        dk,
                        dv,
                        scale as f32,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(got_direct.dims(), &[1, seq_len, n_head * dv]);

                    // 2) Full `cached_attention` dispatch via F16 `SeqKvCache`.
                    let mut kv_gpu: KvCache = None;
                    if offset > 0 {
                        let k_pre = k_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let v_pre = v_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, KvCacheType::F16)?;
                        c.append(&k_pre, &v_pre)?;
                        kv_gpu = Some(c);
                    }
                    let k_new = k_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let v_new = v_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let got_dispatch = cached_attention_typed(
                        &mut kv_gpu,
                        KvCacheType::F16,
                        &q_gpu,
                        k_new,
                        v_new,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(kv_gpu.as_ref().unwrap().k.dtype(), DType::F16);
                    assert_eq!(got_dispatch.dims(), &[1, seq_len, n_head * dv]);

                    // Reference: F32 `cached_attention_gemm` over dequantized F16 K/V.
                    let ref_cache = SeqKvCache {
                        k: k_ref_gpu.clone(),
                        v: v_ref_gpu.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_gemm(
                        &ref_cache,
                        &q_gpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    let diff_direct = max_abs_diff(&got_direct, &want)?;
                    let diff_dispatch = max_abs_diff(&got_dispatch, &want)?;
                    let uses_tc = should_use_cuda_flash_attn_tc(
                        dev.as_cuda_device()?,
                        seq_len,
                        dk,
                        dv,
                    );
                    let tol = if uses_tc { 2e-3 } else { 1e-4 };
                    assert!(
                        diff_direct < tol,
                        "f16 direct shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_direct} (tol={tol})"
                    );
                    assert!(
                        diff_dispatch < tol,
                        "f16 dispatch shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_dispatch} (tol={tol})"
                    );
                    if uses_tc {
                        let got_scalar = cached_attention_cuda_flash_scalar_prefill(
                            &q_gpu,
                            &k_f16_gpu,
                            &v_f16_gpu,
                            None,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        let diff_scalar = max_abs_diff(&got_scalar, &want)?;
                        assert!(
                            diff_scalar < 1e-4,
                            "f16 scalar shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_scalar}"
                        );
                    }
                }
            }
        }

        // Unaligned F16 start offset (addr % 8 == 2) exercises scalar `kv_to_f32<__half>`
        // even when `dk % 4 == 0` and `dv % 4 == 0`.
        let (n_head, n_kv, dk, dv, seq_len, offset) = (8usize, 2usize, 64usize, 64usize, 19usize, 7usize);
        let seq_total = offset + seq_len;
        let scale = 1.0 / (dk as f64).sqrt();
        let q_gpu = make((1, n_head, seq_len, dk), 0.5)?.to_device(&dev)?;
        let n_kv_elems = n_kv * seq_total * dk;
        let k_vals: Vec<f32> = (0..n_kv_elems + 1)
            .map(|i| ((i as f32) * 0.071 + 1.1).sin() * 0.5)
            .collect();
        let v_vals: Vec<f32> = (0..n_kv_elems + 1)
            .map(|i| ((i as f32) * 0.083 + 2.2).sin() * 0.5)
            .collect();
        let k_flat = Tensor::from_vec(k_vals, n_kv_elems + 1, &cpu)?.to_dtype(DType::F16)?.to_device(&dev)?;
        let v_flat = Tensor::from_vec(v_vals, n_kv_elems + 1, &cpu)?.to_dtype(DType::F16)?.to_device(&dev)?;
        let k_unaligned = k_flat.narrow(0, 1, n_kv_elems)?.reshape((1, n_kv, seq_total, dk))?;
        let v_unaligned = v_flat.narrow(0, 1, n_kv_elems)?.reshape((1, n_kv, seq_total, dv))?;
        let got_unaligned = cached_attention_cuda_flash_prefill(
            &q_gpu, &k_unaligned, &v_unaligned, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
        )?
        .to_device(&cpu)?;
        let mask_gpu = crate::moe::causal_mask(seq_len, offset, &dev)?;
        let ref_unaligned = SeqKvCache {
            k: k_unaligned.to_dtype(DType::F32)?,
            v: v_unaligned.to_dtype(DType::F32)?,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: seq_total,
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let want_unaligned = cached_attention_gemm(
            &ref_unaligned, &q_gpu, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask_gpu), scale,
        )?
        .to_device(&cpu)?;
        let diff_unaligned = max_abs_diff(&got_unaligned, &want_unaligned)?;
        assert!(diff_unaligned < 1e-4, "f16 unaligned offset diff={diff_unaligned}");

        // Non-causal masks must still fall back to `cached_attention_gemm` on F16 KV.
        let k_nc = make((1, n_kv, seq_total, dk), 1.9)?.to_device(&dev)?;
        let v_nc = make((1, n_kv, seq_total, dv), 3.1)?.to_device(&dev)?;
        let mut ref_nc = SeqKvCache::new_typed(&k_nc, &v_nc, KvCacheType::F16)?;
        ref_nc.append(&k_nc, &v_nc)?;
        let k_pre = k_nc.narrow(2, 0, offset)?;
        let v_pre = v_nc.narrow(2, 0, offset)?;
        let k_new = k_nc.narrow(2, offset, seq_len)?;
        let v_new = v_nc.narrow(2, offset, seq_len)?;
        let zero = Tensor::zeros((1, 1, seq_len, seq_total), DType::F32, &dev)?;
        let mut sw = vec![0f32; seq_len * seq_total];
        for i in 0..seq_len {
            let qi = i + offset;
            for j in 0..seq_total {
                if j > qi || qi - j >= 4 {
                    sw[i * seq_total + j] = f32::NEG_INFINITY;
                }
            }
        }
        let sliding = Tensor::from_vec(sw, (1, 1, seq_len, seq_total), &dev)?;
        for m in [None, Some(&zero), Some(&sliding)] {
            let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, KvCacheType::F16)?;
            c.append(&k_pre, &v_pre)?;
            let mut kv_test: KvCache = Some(c);
            let got = cached_attention_typed(
                &mut kv_test,
                KvCacheType::F16,
                &q_gpu,
                k_new.clone(),
                v_new.clone(),
                m,
                scale,
            )?
            .to_device(&cpu)?;
            let want = cached_attention_gemm(
                &ref_nc, &q_gpu, 1, n_head, n_kv, seq_len, dk, dv, m, scale,
            )?
            .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert_eq!(diff, 0.0, "f16 non-causal mask must match cached_attention_gemm bit-for-bit");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_q8_kv_cache_type_bytes_edge_cases_and_fork() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Test both block-32 width (dk=64 -> 2 blocks) and odd width (dv=12 -> 1 block).
        let (b, n_kv, dk, dv) = (1usize, 2usize, 64usize, 12usize);
        let mk = |seq: usize, d: usize, val: f32| -> Result<Tensor> {
            Tensor::full(val, (b, n_kv, seq, d), &cpu)?.to_device(&dev)
        };
        let k0 = mk(4, dk, 1.5)?;
        let v0 = mk(4, dv, -0.5)?;

        let mut kv_cpu = Some(SeqKvCache::new_typed(
            &k0.to_device(&cpu)?,
            &v0.to_device(&cpu)?,
            KvCacheType::Q8,
        )?);
        let mut kv_cuda = Some(SeqKvCache::new_typed(&k0, &v0, KvCacheType::Q8)?);
        assert_eq!(kv_cuda.as_ref().unwrap().cache_type(), KvCacheType::Q8);
        assert_eq!(kv_cuda.as_ref().unwrap().k().dtype(), DType::U8);
        assert_eq!(kv_cuda.as_ref().unwrap().v().dtype(), DType::U8);
        assert_eq!(kv_cuda.as_ref().unwrap().k_scale().unwrap().dtype(), DType::F32);
        assert_eq!(kv_cuda.as_ref().unwrap().v_scale().unwrap().dtype(), DType::F32);

        // Bulk append with:
        //   row 0: all zeros
        //   row 1: block 0 mixed outliers + exact half-way rounding, block 1 with NaN/Inf/-Inf
        let mut k_bulk_vec = vec![0f32; b * n_kv * 2 * dk];
        for h in 0..n_kv {
            let r1 = (h * 2 + 1) * dk;
            for j in 0..32 {
                k_bulk_vec[r1 + j] = ((j as f32) * 0.37 - 5.5) + if j == 7 { 19.0 } else { 0.0 };
            }
            k_bulk_vec[r1 + 32] = 0.0;
            k_bulk_vec[r1 + 33] = 1.5;
            k_bulk_vec[r1 + 34] = f32::NAN;
            k_bulk_vec[r1 + 35] = -2.25;
            k_bulk_vec[r1 + 36] = f32::INFINITY;
            k_bulk_vec[r1 + 37] = f32::NEG_INFINITY;
        }
        let k_bulk_cpu = Tensor::from_vec(k_bulk_vec, (b, n_kv, 2, dk), &cpu)?;
        let v_bulk_cpu = Tensor::from_vec(
            (0..b * n_kv * 2 * dv)
                .map(|i| if i < dv { 0.0 } else { ((i as f32) * 0.29).sin() * 3.0 })
                .collect(),
            (b, n_kv, 2, dv),
            &cpu,
        )?;
        kv_cpu.as_mut().unwrap().append(&k_bulk_cpu, &v_bulk_cpu)?;
        kv_cuda.as_mut().unwrap().append(&k_bulk_cpu.to_device(&dev)?, &v_bulk_cpu.to_device(&dev)?)?;

        // Single-row append (`kv_append_q8`) with normal + zero block + all-NaN block.
        let mut k_one_vec = vec![0f32; b * n_kv * dk];
        for j in 0..32 {
            k_one_vec[j] = ((j as f32) * 0.19).cos() * 4.0;
        }
        // Leave head 0 block 1 as all zeros; fill head 1 block 0 with all NaNs.
        for j in 0..32 {
            k_one_vec[dk + j] = f32::NAN;
        }
        let k_one_cpu = Tensor::from_vec(k_one_vec, (b, n_kv, 1, dk), &cpu)?;
        let v_one_cpu = Tensor::from_vec(
            (0..b * n_kv * dv).map(|i| (i as f32) * 0.5 - 3.0).collect(),
            (b, n_kv, 1, dv),
            &cpu,
        )?;
        kv_cpu.as_mut().unwrap().append(&k_one_cpu, &v_one_cpu)?;
        kv_cuda.as_mut().unwrap().append(&k_one_cpu.to_device(&dev)?, &v_one_cpu.to_device(&dev)?)?;

        assert_eq!(kv_cuda.as_ref().unwrap().len(), 3);
        assert_eq!(kv_bytes(&kv_cuda), kv_bytes(&kv_cpu));

        // Compare raw codes and scales between CUDA and CPU byte-for-byte.
        let ck = kv_cpu.as_ref().unwrap();
        let gk = kv_cuda.as_ref().unwrap();
        let ck_codes = ck.k().narrow(2, 0, 3)?.flatten_all()?.to_vec1::<u8>()?;
        let gk_codes = gk.k().narrow(2, 0, 3)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let ck_sc = ck.k_scale().unwrap().narrow(2, 0, 3)?.flatten_all()?.to_vec1::<f32>()?;
        let gk_sc = gk.k_scale().unwrap().narrow(2, 0, 3)?.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(gk_sc, ck_sc, "CUDA vs CPU Q8 K scales differ");
        // Verify all-NaN block on head 1 row 2 encoded to scale 0.0 and codes 0.
        assert_eq!(gk_sc[(3 + 2) * 2], 0.0, "all-NaN block must have scale 0.0");
        assert!(gk_codes[(3 + 2) * dk..(3 + 2) * dk + 32].iter().all(|&x| x == 0));
        for (i, (&g, &c)) in gk_codes.iter().zip(&ck_codes).enumerate() {
            assert!(
                (g as i8 - c as i8).abs() <= 1,
                "Q8 K code[{i}] mismatch: cuda={} cpu={}",
                g as i8,
                c as i8
            );
        }
        // Check zero block, NaN, and Inf specifically produced code 0.
        for h in 0..n_kv {
            let r0 = h * 3 * dk;
            assert!(gk_codes[r0..r0 + dk].iter().all(|&x| x == 0));
            assert_eq!(gk_sc[h * 3 * 2], 0.0);
            assert_eq!(gk_sc[h * 3 * 2 + 1], 0.0);
            let r1_b1 = (h * 3 + 1) * dk + 32;
            assert_eq!(gk_codes[r1_b1 + 2], 0, "NaN must encode to 0");
            assert_eq!(gk_codes[r1_b1 + 4], 0, "+Inf must encode to 0");
            assert_eq!(gk_codes[r1_b1 + 5], 0, "-Inf must encode to 0");
        }
        let cv_codes = ck.v().narrow(2, 0, 3)?.flatten_all()?.to_vec1::<u8>()?;
        let gv_codes = gk.v().narrow(2, 0, 3)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?;
        let cv_sc = ck.v_scale().unwrap().narrow(2, 0, 3)?.flatten_all()?.to_vec1::<f32>()?;
        let gv_sc = gk.v_scale().unwrap().narrow(2, 0, 3)?.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(gv_sc, cv_sc, "CUDA vs CPU Q8 V scales differ");
        assert_eq!(gv_codes, cv_codes, "CUDA vs CPU Q8 V codes differ");

        // Verify device `f32_rows` dequantization matches CPU `f32_rows`.
        let (ck_f32, cv_f32) = ck.f32_rows()?;
        let (gk_f32, gv_f32) = gk.f32_rows()?;
        assert!(max_abs_diff(&gk_f32.to_device(&cpu)?, &ck_f32)? < 0.25);
        assert_eq!(max_abs_diff(&gv_f32.to_device(&cpu)?, &cv_f32)?, 0.0);

        // Exercise `grow()` and `fork_kv()`.
        let mut grow_vec = vec![0f32; b * n_kv * 20 * dk];
        for (i, x) in grow_vec.iter_mut().enumerate() {
            *x = ((i as f32) * 0.13).sin() * 2.0;
        }
        let k_grow = Tensor::from_vec(grow_vec, (b, n_kv, 20, dk), &cpu)?;
        let v_grow = Tensor::from_vec(
            (0..b * n_kv * 20 * dv).map(|i| ((i as f32) * 0.17).cos() * 2.0).collect(),
            (b, n_kv, 20, dv),
            &cpu,
        )?;
        kv_cpu.as_mut().unwrap().append(&k_grow, &v_grow)?;
        kv_cuda.as_mut().unwrap().append(&k_grow.to_device(&dev)?, &v_grow.to_device(&dev)?)?;
        assert_eq!(kv_cuda.as_ref().unwrap().len(), 23);

        let forked = fork_kv(&kv_cuda, 5, &dev)?;
        let forked_cpu = fork_kv(&kv_cpu, 5, &cpu)?;
        assert_eq!(forked.as_ref().unwrap().cache_type(), KvCacheType::Q8);
        assert_eq!(forked.as_ref().unwrap().k().dtype(), DType::U8);
        assert_eq!(forked.as_ref().unwrap().k_scale().unwrap().dtype(), DType::F32);
        assert_eq!(kv_bytes(&forked), kv_bytes(&forked_cpu));
        Ok(())
    }

    #[test]
    fn cpu_q8_kv_grow_rejects_mismatched_scale_without_mutating_cache() -> Result<()> {
        let cpu = Device::Cpu;
        let (b, n_kv, cap, d) = (1usize, 2usize, 8usize, 32usize);
        let nb = q8_blocks(d);
        let mut cache = SeqKvCache {
            k: Tensor::zeros((b, n_kv, cap, d), DType::U8, &cpu)?,
            v: Tensor::zeros((b, n_kv, cap, d), DType::U8, &cpu)?,
            k_scale: Some(Tensor::zeros((b, n_kv, cap, nb), DType::F32, &cpu)?),
            v_scale: Some(Tensor::zeros((b, n_kv, cap / 2, nb), DType::F32, &cpu)?),
            ty: KvCacheType::Q8,
            len: 2,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let err = cache.grow(cap * 2).unwrap_err();
        assert!(err.to_string().contains("v_scale"), "unexpected err: {err}");
        // All four buffers must keep their original capacities after failure.
        assert_eq!(cache.k.dims(), &[b, n_kv, cap, d]);
        assert_eq!(cache.v.dims(), &[b, n_kv, cap, d]);
        assert_eq!(cache.k_scale.as_ref().unwrap().dims(), &[b, n_kv, cap, nb]);
        assert_eq!(cache.v_scale.as_ref().unwrap().dims(), &[b, n_kv, cap / 2, nb]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_q8_kv_rejects_mismatched_scale_capacity() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (n_kv, code_cap, scale_cap, d) = (2usize, 16usize, 8usize, 64usize);
        let nb = q8_blocks(d);
        let mut cache = SeqKvCache {
            k: Tensor::zeros((1, n_kv, code_cap, d), DType::U8, &dev)?,
            v: Tensor::zeros((1, n_kv, code_cap, d), DType::U8, &dev)?,
            k_scale: Some(Tensor::zeros((1, n_kv, scale_cap, nb), DType::F32, &dev)?),
            v_scale: Some(Tensor::zeros((1, n_kv, scale_cap, nb), DType::F32, &dev)?),
            ty: KvCacheType::Q8,
            len: 8,
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let k1 = Tensor::zeros((1, n_kv, 1, d), DType::F32, &dev)?;
        let v1 = Tensor::zeros((1, n_kv, 1, d), DType::F32, &dev)?;
        let k2 = Tensor::zeros((1, n_kv, 2, d), DType::F32, &dev)?;
        let v2 = Tensor::zeros((1, n_kv, 2, d), DType::F32, &dev)?;
        // Single-row append must reject mismatched scale cap before launching.
        assert!(cache.append(&k1, &v1).is_err());
        // Bulk multi-row append must reject mismatched scale cap before launching.
        assert!(cache.append(&k2, &v2).is_err());
        // Device-pos single-row append must reject mismatched scale cap before launching.
        let pos_dev = dev.as_cuda_device()?.clone_htod(&[8u32])?;
        assert!(cache.append_single_row_cuda_pos(&k1, &v1, &pos_dev).is_err());
        // grow() must fail without mutating any of the four buffers.
        assert!(cache.grow(code_cap * 2).is_err());
        assert_eq!(cache.k.dims(), &[1, n_kv, code_cap, d]);
        assert_eq!(cache.v.dims(), &[1, n_kv, code_cap, d]);
        assert_eq!(cache.k_scale.as_ref().unwrap().dims(), &[1, n_kv, scale_cap, nb]);
        assert_eq!(cache.v_scale.as_ref().unwrap().dims(), &[1, n_kv, scale_cap, nb]);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gqa_cuda_decode_q8_matches_cpu_and_dequant_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, &[usize])] = &[
            (32, 8, 128, 128, &[16, 128, 129, 256, 513]),
            (16, 4, 192, 128, &[33, 257]),
            (8, 4, 70, 66, &[17, 300]),
        ];
        for &(n_head, n_kv, dk, dv, lens) in cases {
            let max_len = *lens.iter().max().unwrap();
            let scale = 1.0 / (dk as f64).sqrt();
            let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
                let n = shape.0 * shape.1 * shape.2 * shape.3;
                let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5).collect();
                Tensor::from_vec(v, shape, &cpu)
            };
            let k_all = make((1, n_kv, max_len, dk), 1.3)?;
            let v_all = make((1, n_kv, max_len, dv), 2.7)?;
            let q_step = make((1, n_head, 1, dk), 4.1)?;
            let q_gpu = q_step.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut kv_cpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in lens {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all.narrow(2, pos, need - 1)?;
                    let v_bulk = v_all.narrow(2, pos, need - 1)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new_typed(
                            &k_bulk.to_device(&dev)?,
                            &v_bulk.to_device(&dev)?,
                            KvCacheType::Q8,
                        )?);
                        kv_cpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, KvCacheType::Q8)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk.to_device(&dev)?, &v_bulk.to_device(&dev)?)?;
                    kv_cpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all.narrow(2, pos, 1)?;
                let v_one = v_all.narrow(2, pos, 1)?;
                let got = cached_attention_typed(
                    &mut kv_gpu,
                    KvCacheType::Q8,
                    &q_gpu,
                    k_one.to_device(&dev)?,
                    v_one.to_device(&dev)?,
                    None,
                    scale,
                )?
                .to_device(&cpu)?;
                let want_cpu_q8 = cached_attention_typed(
                    &mut kv_cpu,
                    KvCacheType::Q8,
                    &q_step,
                    k_one,
                    v_one,
                    None,
                    scale,
                )?;
                let want_dequant = cached_attention_gemm(
                    kv_gpu.as_ref().unwrap(),
                    &q_gpu,
                    1,
                    n_head,
                    n_kv,
                    1,
                    dk,
                    dv,
                    None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;
                assert_eq!(pos, target_len);

                let diff_deq = max_abs_diff(&got, &want_dequant)?;
                let diff_cpu = max_abs_diff(&got, &want_cpu_q8)?;
                assert!(
                    diff_deq < 1e-4,
                    "q8 decode shape=({n_head},{n_kv},{dk},{dv}) seq={target_len}: vs dequant gemm={diff_deq}"
                );
                assert!(
                    diff_cpu < 1e-3,
                    "q8 decode shape=({n_head},{n_kv},{dk},{dv}) seq={target_len}: vs cpu q8={diff_cpu}"
                );
            }

            // Also verify the device-position-indirect `gqa_decode_split_pos_q8` kernel
            // for both `n_splits == 1` and `n_splits > 1`.
            let c = kv_gpu.as_ref().unwrap();
            let cuda_dev = dev.as_cuda_device()?;
            for &seq_check in &[16usize, max_len] {
                let n_splits = if seq_check <= 128 { 1 } else { 4 };
                let (need_ml, need_v) = split_scratch_lens(1, n_head, n_splits, dv);
                let mut ml = cuda_dev.alloc_zeros::<f32>(need_ml)?;
                let mut pv = cuda_dev.alloc_zeros::<f32>(need_v)?;
                let pos_dev = cuda_dev
                    .cuda_stream()
                    .clone_htod(&[(seq_check - 1) as u32])
                    .map_err(candle_core::Error::wrap)?;
                let got_pos = cached_attention_cuda_decode_pos(
                    &q_gpu,
                    c.k(),
                    c.v(),
                    Some((c.k_scale().unwrap(), c.v_scale().unwrap())),
                    n_head,
                    n_kv,
                    &pos_dev,
                    n_splits,
                    dk,
                    dv,
                    scale as f32,
                    &mut ml,
                    &mut pv,
                )?
                .to_device(&cpu)?;
                let ref_slice = SeqKvCache {
                    k: c.k().clone(),
                    v: c.v().clone(),
                    k_scale: c.k_scale().cloned(),
                    v_scale: c.v_scale().cloned(),
                    ty: KvCacheType::Q8,
                    len: seq_check,
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_slice, &q_gpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?
                .to_device(&cpu)?;
                let diff = max_abs_diff(&got_pos, &want)?;
                assert!(
                    diff < 1e-4,
                    "q8 pos kernel shape=({n_head},{n_kv},{dk},{dv}) seq={seq_check} n_splits={n_splits}: max_abs_diff={diff}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_cuda_prefill_q8_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };

        // Cover all three head-dim buckets (d64, d128, d256), asymmetric (192, 128),
        // non-multiple odd tail (70, 66), and chunked offsets.
        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (16, 4, 128, 128),
            (32, 8, 128, 128),
            (8, 2, 256, 256),
            (16, 4, 192, 128),
            (4, 4, 192, 128),
            (8, 2, 70, 66),
        ];
        let seq_lens = [2usize, 17, 64, 129, 256];
        let offsets = [0usize, 33, 256];

        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let max_total = offsets.iter().max().unwrap() + seq_lens.iter().max().unwrap();
            let k_cpu = make((1, n_kv, max_total, dk), 1.3)?;
            let v_cpu = make((1, n_kv, max_total, dv), 2.7)?;
            let k_gpu = k_cpu.to_device(&dev)?;
            let v_gpu = v_cpu.to_device(&dev)?;
            let mut full_q8 = SeqKvCache::new_typed(&k_gpu, &v_gpu, KvCacheType::Q8)?;
            full_q8.append(&k_gpu, &v_gpu)?;
            let (k_ref_gpu, v_ref_gpu) = full_q8.f32_rows()?;

            let mut mask_builder = crate::moe::CausalMask::new(&dev);
            for &offset in &offsets {
                for &seq_len in &seq_lens {
                    let seq_total = offset + seq_len;
                    let q_cpu = make((1, n_head, seq_len, dk), 0.7 + offset as f32 * 0.01)?;
                    let q_gpu = q_cpu.to_device(&dev)?;
                    let mask_gpu = mask_builder.mask(seq_len, offset)?;

                    // 1) Direct kernel launch against oversized Q8 buffer.
                    let got_direct = cached_attention_cuda_flash_prefill(
                        &q_gpu,
                        full_q8.k(),
                        full_q8.v(),
                        Some((full_q8.k_scale().unwrap(), full_q8.v_scale().unwrap())),
                        n_head,
                        n_kv,
                        seq_len,
                        offset,
                        dk,
                        dv,
                        scale as f32,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(got_direct.dims(), &[1, seq_len, n_head * dv]);

                    // 2) Full `cached_attention_typed` dispatch via Q8 `SeqKvCache`.
                    let mut kv_gpu: KvCache = None;
                    if offset > 0 {
                        let k_pre = k_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let v_pre = v_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, KvCacheType::Q8)?;
                        c.append(&k_pre, &v_pre)?;
                        kv_gpu = Some(c);
                    }
                    let k_new = k_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let v_new = v_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                    let got_dispatch = cached_attention_typed(
                        &mut kv_gpu,
                        KvCacheType::Q8,
                        &q_gpu,
                        k_new,
                        v_new,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    assert_eq!(kv_gpu.as_ref().unwrap().cache_type(), KvCacheType::Q8);
                    assert_eq!(got_dispatch.dims(), &[1, seq_len, n_head * dv]);

                    // Reference: F32 `cached_attention_gemm` over dequantized Q8 K/V.
                    let ref_cache = SeqKvCache {
                        k: k_ref_gpu.clone(),
                        v: v_ref_gpu.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let want = cached_attention_gemm(
                        &ref_cache,
                        &q_gpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask_gpu),
                        scale,
                    )?
                    .to_device(&cpu)?;
                    let diff_direct = max_abs_diff(&got_direct, &want)?;
                    let diff_dispatch = max_abs_diff(&got_dispatch, &want)?;
                    let uses_tc = should_use_cuda_flash_attn_tc(
                        dev.as_cuda_device()?,
                        seq_len,
                        dk,
                        dv,
                    );
                    let tol = if uses_tc { 2e-3 } else { 1e-4 };
                    assert!(
                        diff_direct < tol,
                        "q8 direct shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_direct} (tol={tol})"
                    );
                    assert!(
                        diff_dispatch < tol,
                        "q8 dispatch shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_dispatch} (tol={tol})"
                    );
                    if uses_tc {
                        let got_scalar = cached_attention_cuda_flash_scalar_prefill(
                            &q_gpu,
                            full_q8.k(),
                            full_q8.v(),
                            Some((full_q8.k_scale().unwrap(), full_q8.v_scale().unwrap())),
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            dk,
                            dv,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        let diff_scalar = max_abs_diff(&got_scalar, &want)?;
                        assert!(
                            diff_scalar < 1e-4,
                            "q8 scalar shape=({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset}: {diff_scalar}"
                        );
                    }
                }
            }
        }

        // Unaligned U8 start offset (addr % 4 == 1) exercises scalar `kv_load1_q8`
        // even when `dk % 32 == 0` and `dv % 32 == 0`.
        let (n_head, n_kv, dk, dv, seq_len, offset) = (8usize, 2usize, 64usize, 64usize, 19usize, 7usize);
        let seq_total = offset + seq_len;
        let scale = 1.0 / (dk as f64).sqrt();
        let q_gpu = make((1, n_head, seq_len, dk), 0.5)?.to_device(&dev)?;
        let k_src = make((1, n_kv, seq_total, dk), 1.9)?.to_device(&dev)?;
        let v_src = make((1, n_kv, seq_total, dv), 3.1)?.to_device(&dev)?;
        let mut src_q8 = SeqKvCache::new_typed(&k_src, &v_src, KvCacheType::Q8)?;
        src_q8.append(&k_src, &v_src)?;
        let n_kv_elems = n_kv * seq_total * dk;
        let mut k_pad = vec![0u8; 1 + n_kv_elems];
        k_pad[1..].copy_from_slice(&src_q8.k().narrow(2, 0, seq_total)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?);
        let mut v_pad = vec![0u8; 1 + n_kv_elems];
        v_pad[1..].copy_from_slice(&src_q8.v().narrow(2, 0, seq_total)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?);
        let k_unaligned = Tensor::from_vec(k_pad, 1 + n_kv_elems, &dev)?
            .narrow(0, 1, n_kv_elems)?
            .reshape((1, n_kv, seq_total, dk))?;
        let v_unaligned = Tensor::from_vec(v_pad, 1 + n_kv_elems, &dev)?
            .narrow(0, 1, n_kv_elems)?
            .reshape((1, n_kv, seq_total, dv))?;
        let ks_tight = src_q8.k_scale().unwrap().narrow(2, 0, seq_total)?.contiguous()?;
        let vs_tight = src_q8.v_scale().unwrap().narrow(2, 0, seq_total)?.contiguous()?;
        let got_unaligned = cached_attention_cuda_flash_prefill(
            &q_gpu,
            &k_unaligned,
            &v_unaligned,
            Some((&ks_tight, &vs_tight)),
            n_head,
            n_kv,
            seq_len,
            offset,
            dk,
            dv,
            scale as f32,
        )?
        .to_device(&cpu)?;
        let mask_gpu = crate::moe::causal_mask(seq_len, offset, &dev)?;
        let want_unaligned = cached_attention_gemm(
            &src_q8, &q_gpu, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask_gpu), scale,
        )?
        .to_device(&cpu)?;
        let diff_unaligned = max_abs_diff(&got_unaligned, &want_unaligned)?;
        assert!(diff_unaligned < 1e-4, "q8 unaligned offset diff={diff_unaligned}");

        // Non-causal masks must fall back to `cached_attention_gemm` (via `kv_dequant_q8_f32`).
        let k_pre = k_src.narrow(2, 0, offset)?;
        let v_pre = v_src.narrow(2, 0, offset)?;
        let k_new = k_src.narrow(2, offset, seq_len)?;
        let v_new = v_src.narrow(2, offset, seq_len)?;
        let zero = Tensor::zeros((1, 1, seq_len, seq_total), DType::F32, &dev)?;
        let mut sw = vec![0f32; seq_len * seq_total];
        for i in 0..seq_len {
            let qi = i + offset;
            for j in 0..seq_total {
                if j > qi || qi - j >= 4 {
                    sw[i * seq_total + j] = f32::NEG_INFINITY;
                }
            }
        }
        let sliding = Tensor::from_vec(sw, (1, 1, seq_len, seq_total), &dev)?;
        for m in [None, Some(&zero), Some(&sliding)] {
            let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, KvCacheType::Q8)?;
            c.append(&k_pre, &v_pre)?;
            let mut kv_test: KvCache = Some(c);
            let got = cached_attention_typed(
                &mut kv_test,
                KvCacheType::Q8,
                &q_gpu,
                k_new.clone(),
                v_new.clone(),
                m,
                scale,
            )?
            .to_device(&cpu)?;
            let want = cached_attention_gemm(
                &src_q8, &q_gpu, 1, n_head, n_kv, seq_len, dk, dv, m, scale,
            )?
            .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert_eq!(diff, 0.0, "q8 non-causal mask must match cached_attention_gemm bit-for-bit");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn flash_attn_cuda_prefill_microbench() -> Result<()> {
        use candle_core::backend::BackendDevice;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, usize, usize)] = &[
            (16, 4, 128, 128, 128, 0),
            (16, 4, 128, 128, 256, 0),
            (16, 4, 128, 128, 256, 256),
            (32, 8, 128, 128, 256, 256),
            (32, 8, 128, 128, 512, 0),
        ];
        let iters = 20;
        let warmups = 5;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.073 + seed).sin() * 0.4).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        eprintln!("dtype shape(nh,nkv,dk,dv) seq off | gemm_us | flash_us | speedup | max_diff");
        for &kv_ty in &[KvCacheType::F32, KvCacheType::F16] {
            let kv_dt = match kv_ty {
                KvCacheType::F32 => DType::F32,
                KvCacheType::F16 => DType::F16,
                KvCacheType::Q8 => unreachable!(),
            };
            let label = match kv_ty {
                KvCacheType::F32 => "f32",
                KvCacheType::F16 => "f16",
                KvCacheType::Q8 => unreachable!(),
            };
            for &(n_head, n_kv, dk, dv, seq_len, offset) in cases {
                let seq_total = offset + seq_len;
                let scale = 1.0 / (dk as f64).sqrt();
                let q = make((1, n_head, seq_len, dk), 0.3)?;
                let k = make((1, n_kv, seq_total, dk), 1.1)?.to_dtype(kv_dt)?;
                let v = make((1, n_kv, seq_total, dv), 2.3)?.to_dtype(kv_dt)?;
                let mask = crate::moe::causal_mask(seq_len, offset, &dev)?;
                let cache = SeqKvCache {
                    k,
                    v,
                    k_scale: None,
                    v_scale: None,
                    ty: kv_ty,
                    len: seq_total,
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let ref_cache = if kv_ty == KvCacheType::F16 {
                    SeqKvCache {
                        k: cache.k.to_dtype(DType::F32)?,
                        v: cache.v.to_dtype(DType::F32)?,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    }
                } else {
                    SeqKvCache {
                        k: cache.k.clone(),
                        v: cache.v.clone(),
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    }
                };
                let out_ref = cached_attention_gemm(
                    &ref_cache, &q, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask), scale,
                )?;
                let out_flash = cached_attention_cuda_flash_prefill(
                    &q, &cache.k, &cache.v, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                )?;
                let diff = max_abs_diff(&out_ref.to_device(&cpu)?, &out_flash.to_device(&cpu)?)?;

                let cu_dev = dev.as_cuda_device()?;
                for _ in 0..warmups {
                    let _ = cached_attention_gemm(
                        &cache, &q, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask), scale,
                    )?;
                }
                cu_dev.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_gemm(
                        &cache, &q, 1, n_head, n_kv, seq_len, dk, dv, Some(&mask), scale,
                    )?;
                }
                cu_dev.synchronize()?;
                let gemm_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                for _ in 0..warmups {
                    let _ = cached_attention_cuda_flash_prefill(
                        &q, &cache.k, &cache.v, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_flash_prefill(
                        &q, &cache.k, &cache.v, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let flash_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!(
                    "{label:5} ({n_head:2},{n_kv:2},{dk:3},{dv:3}) {seq_len:3} {offset:3} | {gemm_us:7.1} | {flash_us:8.1} | {:6.2}x | {diff:.2e}",
                    gemm_us / flash_us
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn flash_attn_tc_cuda_prefill_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        if !cuda_device_supports_flash_attn_tc(dev.as_cuda_device()?) {
            return Ok(());
        }
        let cpu = Device::Cpu;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
                .collect();
            Tensor::from_vec(v, shape, &cpu)
        };

        let shapes: &[(usize, usize, usize)] = &[
            (4, 4, 64),   // MHA d=64
            (8, 2, 64),   // GQA 4x d=64
            (16, 4, 128), // GQA 4x d=128
            (32, 4, 128), // GQA 8x d=128
            (8, 2, 256),  // GQA 4x d=256
            (4, 4, 256),  // MHA d=256
        ];
        let seq_lens = [FLASH_ATTN_TC_MIN_SEQ, FLASH_ATTN_TC_MIN_SEQ + 1, 193, 512];
        let offsets = [0usize, 33, 256];

        for &kv_ty in &[KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
            for &(n_head, n_kv, d) in shapes {
                let scale = 1.0 / (d as f64).sqrt();
                let max_total = offsets.iter().max().unwrap() + seq_lens.iter().max().unwrap();
                let k_cpu = make((1, n_kv, max_total, d), 1.3)?;
                let v_cpu = make((1, n_kv, max_total, d), 2.7)?;
                let k_gpu_f32 = k_cpu.to_device(&dev)?;
                let v_gpu_f32 = v_cpu.to_device(&dev)?;
                let mut full_cache = SeqKvCache::new_typed(&k_gpu_f32, &v_gpu_f32, kv_ty)?;
                full_cache.append(&k_gpu_f32, &v_gpu_f32)?;
                let (k_ref_gpu, v_ref_gpu) = full_cache.f32_rows()?;

                let mut mask_builder = crate::moe::CausalMask::new(&dev);
                for &offset in &offsets {
                    for &seq_len in &seq_lens {
                        let seq_total = offset + seq_len;
                        let q_cpu = make((1, n_head, seq_len, d), 0.7 + offset as f32 * 0.01)?;
                        let q_gpu = q_cpu.to_device(&dev)?;
                        let mask_gpu = mask_builder.mask(seq_len, offset)?;

                        // 1) Direct TC kernel launch against oversized buffer (cap > seq_total).
                        let full_scales = match (full_cache.k_scale(), full_cache.v_scale()) {
                            (Some(ks), Some(vs)) => Some((ks, vs)),
                            _ => None,
                        };
                        let got_direct = cached_attention_cuda_flash_tc_prefill(
                            &q_gpu,
                            full_cache.k(),
                            full_cache.v(),
                            full_scales,
                            n_head,
                            n_kv,
                            seq_len,
                            offset,
                            d,
                            scale as f32,
                        )?
                        .to_device(&cpu)?;
                        assert_eq!(got_direct.dims(), &[1, seq_len, n_head * d]);

                        // 2) Full `cached_attention_typed` dispatch (hits TC path for seq_len >= FLASH_ATTN_TC_MIN_SEQ).
                        let mut kv_gpu: KvCache = None;
                        if offset > 0 {
                            let k_pre = k_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                            let v_pre = v_cpu.narrow(2, 0, offset)?.to_device(&dev)?;
                            let mut c = SeqKvCache::new_typed(&k_pre, &v_pre, kv_ty)?;
                            c.append(&k_pre, &v_pre)?;
                            kv_gpu = Some(c);
                        }
                        let k_new = k_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                        let v_new = v_cpu.narrow(2, offset, seq_len)?.to_device(&dev)?;
                        let got_dispatch = cached_attention_typed(
                            &mut kv_gpu,
                            kv_ty,
                            &q_gpu,
                            k_new,
                            v_new,
                            Some(&mask_gpu),
                            scale,
                        )?
                        .to_device(&cpu)?;
                        assert_eq!(got_dispatch.dims(), &[1, seq_len, n_head * d]);

                        // Reference: F32 `cached_attention_gemm` over dequantized K/V.
                        let ref_cache = SeqKvCache {
                            k: k_ref_gpu.clone(),
                            v: v_ref_gpu.clone(),
                            k_scale: None,
                            v_scale: None,
                            ty: KvCacheType::F32,
                            len: seq_total,
                            split_scratch: None,
                            #[cfg(feature = "vulkan")]
                            vulkan_split_scratch: None,
                        };
                        let want = cached_attention_gemm(
                            &ref_cache,
                            &q_gpu,
                            1,
                            n_head,
                            n_kv,
                            seq_len,
                            d,
                            d,
                            Some(&mask_gpu),
                            scale,
                        )?
                        .to_device(&cpu)?;
                        let diff_direct = max_abs_diff(&got_direct, &want)?;
                        let diff_dispatch = max_abs_diff(&got_dispatch, &want)?;
                        assert!(
                            diff_direct < 2e-3,
                            "tc direct kv={kv_ty:?} shape=({n_head},{n_kv},{d}) seq={seq_len} off={offset}: {diff_direct}"
                        );
                        assert!(
                            diff_dispatch < 2e-3,
                            "tc dispatch kv={kv_ty:?} shape=({n_head},{n_kv},{d}) seq={seq_len} off={offset}: {diff_dispatch}"
                        );
                        // Direct TC and dispatched TC must match bit-for-bit.
                        assert_eq!(
                            max_abs_diff(&got_direct, &got_dispatch)?,
                            0.0,
                            "tc dispatch must match direct TC launch for kv={kv_ty:?} d={d} seq={seq_len} off={offset}"
                        );
                    }
                }
            }
        }

        // Unaligned F32, F16, and Q8 start offsets exercise scalar load fallback in `load_kv_chunk8` / `load_q8_chunk8`.
        for kv_dt in [DType::F32, DType::F16] {
            let (n_head, n_kv, d, seq_len, offset) = (8usize, 2usize, 64usize, 131usize, 19usize);
            let seq_total = offset + seq_len;
            let scale = 1.0 / (d as f64).sqrt();
            let q_gpu = make((1, n_head, seq_len, d), 0.5)?.to_device(&dev)?;
            let n_kv_elems = n_kv * seq_total * d;
            let k_vals: Vec<f32> = (0..n_kv_elems + 1)
                .map(|i| ((i as f32) * 0.071 + 1.1).sin() * 0.5)
                .collect();
            let v_vals: Vec<f32> = (0..n_kv_elems + 1)
                .map(|i| ((i as f32) * 0.083 + 2.2).sin() * 0.5)
                .collect();
            let k_flat = Tensor::from_vec(k_vals, n_kv_elems + 1, &cpu)?
                .to_dtype(kv_dt)?
                .to_device(&dev)?;
            let v_flat = Tensor::from_vec(v_vals, n_kv_elems + 1, &cpu)?
                .to_dtype(kv_dt)?
                .to_device(&dev)?;
            let k_unaligned = k_flat.narrow(0, 1, n_kv_elems)?.reshape((1, n_kv, seq_total, d))?;
            let v_unaligned = v_flat.narrow(0, 1, n_kv_elems)?.reshape((1, n_kv, seq_total, d))?;
            let got = cached_attention_cuda_flash_tc_prefill(
                &q_gpu, &k_unaligned, &v_unaligned, None, n_head, n_kv, seq_len, offset, d, scale as f32,
            )?
            .to_device(&cpu)?;
            let mask_gpu = crate::moe::causal_mask(seq_len, offset, &dev)?;
            let ref_cache = SeqKvCache {
                k: k_unaligned.to_dtype(DType::F32)?,
                v: v_unaligned.to_dtype(DType::F32)?,
                k_scale: None,
                v_scale: None,
                ty: KvCacheType::F32,
                len: seq_total,
                split_scratch: None,
                #[cfg(feature = "vulkan")]
                vulkan_split_scratch: None,
            };
            let want = cached_attention_gemm(
                &ref_cache, &q_gpu, 1, n_head, n_kv, seq_len, d, d, Some(&mask_gpu), scale,
            )?
            .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert!(diff < 2e-3, "tc unaligned kv={kv_dt:?} diff={diff}");
        }
        // Unaligned Q8 offset (addr % 8 == 1) for both d=64 and d=256.
        for &d in &[64usize, 256usize] {
            let (n_head, n_kv, seq_len, offset) = (8usize, 2usize, 67usize, 19usize);
            let seq_total = offset + seq_len;
            let scale = 1.0 / (d as f64).sqrt();
            let q_gpu = make((1, n_head, seq_len, d), 0.5)?.to_device(&dev)?;
            let k_src = make((1, n_kv, seq_total, d), 1.9)?.to_device(&dev)?;
            let v_src = make((1, n_kv, seq_total, d), 3.1)?.to_device(&dev)?;
            let mut src_q8 = SeqKvCache::new_typed(&k_src, &v_src, KvCacheType::Q8)?;
            src_q8.append(&k_src, &v_src)?;
            let n_kv_elems = n_kv * seq_total * d;
            let mut k_pad = vec![0u8; 1 + n_kv_elems];
            k_pad[1..].copy_from_slice(&src_q8.k().narrow(2, 0, seq_total)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?);
            let mut v_pad = vec![0u8; 1 + n_kv_elems];
            v_pad[1..].copy_from_slice(&src_q8.v().narrow(2, 0, seq_total)?.to_device(&cpu)?.flatten_all()?.to_vec1::<u8>()?);
            let k_unaligned = Tensor::from_vec(k_pad, 1 + n_kv_elems, &dev)?
                .narrow(0, 1, n_kv_elems)?
                .reshape((1, n_kv, seq_total, d))?;
            let v_unaligned = Tensor::from_vec(v_pad, 1 + n_kv_elems, &dev)?
                .narrow(0, 1, n_kv_elems)?
                .reshape((1, n_kv, seq_total, d))?;
            let ks_tight = src_q8.k_scale().unwrap().narrow(2, 0, seq_total)?.contiguous()?;
            let vs_tight = src_q8.v_scale().unwrap().narrow(2, 0, seq_total)?.contiguous()?;
            let got = cached_attention_cuda_flash_tc_prefill(
                &q_gpu,
                &k_unaligned,
                &v_unaligned,
                Some((&ks_tight, &vs_tight)),
                n_head,
                n_kv,
                seq_len,
                offset,
                d,
                scale as f32,
            )?
            .to_device(&cpu)?;
            let mask_gpu = crate::moe::causal_mask(seq_len, offset, &dev)?;
            let want = cached_attention_gemm(
                &src_q8, &q_gpu, 1, n_head, n_kv, seq_len, d, d, Some(&mask_gpu), scale,
            )?
            .to_device(&cpu)?;
            let diff = max_abs_diff(&got, &want)?;
            assert!(diff < 2e-3, "tc unaligned q8 d={d} diff={diff}");
        }

        // Dispatch fallback cases (seq_len < FLASH_ATTN_TC_MIN_SEQ, asymmetric dk != dv,
        // non-64/128/256 head dim) must route to scalar `flash_attn.cu` bitwise.
        let below_min = FLASH_ATTN_TC_MIN_SEQ - 1;
        let fallback_cases: &[(usize, usize, usize, usize, usize, usize)] = &[
            (8, 2, 64, 64, below_min, 17),
            (16, 4, 128, 128, below_min, 0),
            (8, 2, 256, 256, below_min, 9),
            (16, 4, 192, 128, 129, 33),
            (8, 2, 96, 96, 129, 11),
        ];
        for &(n_head, n_kv, dk, dv, seq_len, offset) in fallback_cases {
            let seq_total = offset + seq_len;
            let scale = 1.0 / (dk as f64).sqrt();
            let q_gpu = make((1, n_head, seq_len, dk), 0.9)?.to_device(&dev)?;
            let k_gpu = make((1, n_kv, seq_total, dk), 1.7)?.to_device(&dev)?;
            let v_gpu = make((1, n_kv, seq_total, dv), 2.5)?.to_device(&dev)?;
            let got = cached_attention_cuda_flash_prefill(
                &q_gpu, &k_gpu, &v_gpu, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
            )?
            .to_device(&cpu)?;
            let want_scalar = cached_attention_cuda_flash_scalar_prefill(
                &q_gpu, &k_gpu, &v_gpu, None, n_head, n_kv, seq_len, offset, dk, dv, scale as f32,
            )?
            .to_device(&cpu)?;
            assert_eq!(
                max_abs_diff(&got, &want_scalar)?,
                0.0,
                "fallback case ({n_head},{n_kv},{dk},{dv}) seq={seq_len} off={offset} must hit scalar kernel bitwise"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn flash_attn_tc_cuda_prefill_microbench() -> Result<()> {
        use candle_core::backend::BackendDevice;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            (16, 4, 64, 16, 0),
            (16, 4, 64, 32, 0),
            (16, 4, 64, 48, 0),
            (16, 4, 64, 64, 0),
            (16, 4, 64, 128, 0),
            (16, 4, 64, 512, 0),
            (16, 4, 128, 16, 0),
            (16, 4, 128, 32, 0),
            (16, 4, 128, 48, 0),
            (16, 4, 128, 64, 0),
            (16, 4, 128, 128, 0),
            (16, 4, 128, 256, 0),
            (16, 4, 128, 512, 0),
            (32, 8, 128, 32, 256),
            (32, 8, 128, 64, 256),
            (32, 8, 128, 512, 0),
            (32, 8, 128, 1536, 0),
            (16, 4, 256, 32, 0),
            (16, 4, 256, 64, 0),
            (16, 4, 256, 256, 0),
            (16, 4, 256, 512, 0),
        ];
        let warmups = 3;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.073 + seed).sin() * 0.4).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        eprintln!(
            "dtype shape(nh,nkv,d)   seq  off |   gemm_us | scalar_us |     tc_us | tc/gemm | tc/scal | max_diff"
        );
        for &kv_ty in &[KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
            let label = match kv_ty {
                KvCacheType::F32 => "f32",
                KvCacheType::F16 => "f16",
                KvCacheType::Q8 => "q8",
            };
            for &(n_head, n_kv, d, seq_len, offset) in cases {
                let iters = if seq_len >= 4096 { 5 } else if seq_len >= 1536 { 10 } else { 20 };
                let seq_total = offset + seq_len;
                let scale = 1.0 / (d as f64).sqrt();
                let q = make((1, n_head, seq_len, d), 0.3)?;
                let k_f32 = make((1, n_kv, seq_total, d), 1.1)?;
                let v_f32 = make((1, n_kv, seq_total, d), 2.3)?;
                let mask = crate::moe::causal_mask(seq_len, offset, &dev)?;
                let mut cache = SeqKvCache::new_typed(&k_f32, &v_f32, kv_ty)?;
                cache.append(&k_f32, &v_f32)?;
                let (k_ref, v_ref) = cache.f32_rows()?;
                let ref_cache = SeqKvCache {
                    k: k_ref,
                    v: v_ref,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: seq_total,
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let kv_scales = match (cache.k_scale(), cache.v_scale()) {
                    (Some(ks), Some(vs)) => Some((ks, vs)),
                    _ => None,
                };
                let out_ref = cached_attention_gemm(
                    &ref_cache, &q, 1, n_head, n_kv, seq_len, d, d, Some(&mask), scale,
                )?;
                let out_tc = cached_attention_cuda_flash_tc_prefill(
                    &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, scale as f32,
                )?;
                let diff = max_abs_diff(&out_ref.to_device(&cpu)?, &out_tc.to_device(&cpu)?)?;

                let cu_dev = dev.as_cuda_device()?;

                for _ in 0..warmups {
                    let _ = cached_attention_gemm(
                        &cache, &q, 1, n_head, n_kv, seq_len, d, d, Some(&mask), scale,
                    )?;
                }
                cu_dev.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_gemm(
                        &cache, &q, 1, n_head, n_kv, seq_len, d, d, Some(&mask), scale,
                    )?;
                }
                cu_dev.synchronize()?;
                let gemm_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                for _ in 0..warmups {
                    let _ = cached_attention_cuda_flash_scalar_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_flash_scalar_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let scalar_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

                for _ in 0..warmups {
                    let _ = cached_attention_cuda_flash_tc_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t2 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_flash_tc_prefill(
                        &q, cache.k(), cache.v(), kv_scales, n_head, n_kv, seq_len, offset, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let tc_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

                eprintln!(
                    "{label:5} ({n_head:2},{n_kv:2},{d:3}) {seq_len:4} {offset:4} | {gemm_us:9.1} | {scalar_us:9.1} | {tc_us:9.1} | {:6.2}x | {:6.2}x | {diff:.2e}",
                    gemm_us / tc_us,
                    scalar_us / tc_us
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn gqa_cuda_decode_grouped_microbench() -> Result<()> {
        use candle_core::backend::BackendDevice;
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let cu_dev = dev.as_cuda_device()?;
        let cpu = Device::Cpu;
        let cases: &[(usize, usize, usize, usize, usize)] = &[
            (1, 32, 8, 128, 128),
            (1, 32, 8, 128, 256),
            (1, 32, 8, 128, 512),
            (1, 32, 8, 128, 1024),
            (1, 32, 8, 128, 2048),
            (1, 32, 8, 128, 4096),
            (4, 32, 8, 128, 256),
            (4, 32, 8, 128, 1024),
            (4, 32, 8, 128, 2048),
            (8, 32, 8, 128, 1024),
            (8, 32, 8, 128, 2048),
            (4, 32, 4, 128, 1024),
            (8, 32, 4, 128, 1024),
        ];
        let warmups = 10;
        let iters = 50;
        let make = |shape: (usize, usize, usize, usize), seed: f32| -> Result<Tensor> {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.073 + seed).sin() * 0.4).collect();
            Tensor::from_vec(v, shape, &cpu)?.to_device(&dev)
        };
        eprintln!("dtype  b (nh,nkv,d)   seq | ungrp_us |  grp_us | speedup | tile splits");
        for &kv_ty in &[KvCacheType::F16, KvCacheType::F32] {
            let label = if kv_ty == KvCacheType::F16 { "f16" } else { "f32" };
            for &(b, n_head, n_kv, d, seq_total) in cases {
                let scale = 1.0 / (d as f64).sqrt();
                let q = make((b, n_head, 1, d), 0.3)?;
                let k = make((b, n_kv, seq_total, d), 1.1)?;
                let v = make((b, n_kv, seq_total, d), 2.3)?;
                let mut cache = SeqKvCache::new_typed(&k, &v, kv_ty)?;
                cache.append(&k, &v)?;

                // Baseline ungrouped (`g_tile = 1`) with previous n_splits policy.
                let total_heads = b * n_head;
                let base_splits = if seq_total <= 128 {
                    1
                } else if b == 1 {
                    256usize.div_ceil(n_head).clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
                } else {
                    let target = 256usize.div_ceil(total_heads);
                    if target <= 1 {
                        if seq_total >= 1024 { seq_total.div_ceil(1024).clamp(2, 8) } else { 1 }
                    } else {
                        target.clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
                    }
                };
                let (need_ml, need_v) = split_scratch_lens(b, n_head, base_splits, d);
                let mut ml = cu_dev.alloc_zeros::<f32>(need_ml)?;
                let mut pv = cu_dev.alloc_zeros::<f32>(need_v)?;
                for _ in 0..warmups {
                    let _ = launch_gqa_decode_split(
                        cu_dev, &q, cache.k(), cache.v(), b, n_head, n_kv,
                        GqaPosArg::Host(seq_total), d, d, 1, base_splits, scale as f32,
                        &mut ml, &mut pv,
                    )?;
                }
                cu_dev.synchronize()?;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = launch_gqa_decode_split(
                        cu_dev, &q, cache.k(), cache.v(), b, n_head, n_kv,
                        GqaPosArg::Host(seq_total), d, d, 1, base_splits, scale as f32,
                        &mut ml, &mut pv,
                    )?;
                }
                cu_dev.synchronize()?;
                let ungrp_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

                let mut scratch = None;
                for _ in 0..warmups {
                    let _ = cached_attention_cuda_decode(
                        &q, cache.k(), cache.v(), None, &mut scratch,
                        b, n_head, n_kv, seq_total, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let t1 = std::time::Instant::now();
                for _ in 0..iters {
                    let _ = cached_attention_cuda_decode(
                        &q, cache.k(), cache.v(), None, &mut scratch,
                        b, n_head, n_kv, seq_total, d, d, scale as f32,
                    )?;
                }
                cu_dev.synchronize()?;
                let grp_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

                let tile = select_gqa_decode_tile(b, n_head, n_kv, seq_total);
                let grid_x = gqa_decode_grid_x(n_head, n_kv, tile);
                let total_bx = b * grid_x;
                let grp_splits = if seq_total <= 128 {
                    1
                } else if b == 1 && tile == 1 {
                    256usize.div_ceil(n_head).clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
                } else {
                    let target = 256usize.div_ceil(total_bx);
                    if target <= 1 {
                        if seq_total >= 1024 { seq_total.div_ceil(1024).clamp(2, 8) } else { 1 }
                    } else {
                        target.clamp(2, 32).min(seq_total.div_ceil(64)).max(1)
                    }
                };
                eprintln!(
                    "{label:5} {b:2} ({n_head:2},{n_kv:2},{d:3}) {seq_total:4} | {ungrp_us:8.1} | {grp_us:7.1} | {:6.2}x | g={tile} s={grp_splits}",
                    ungrp_us / grp_us
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    fn vulkan_test_device() -> Option<Device> {
        let ordinal: usize = std::env::var("JOSHUA_TEST_VULKAN_GPU")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        match Device::new_vulkan(ordinal) {
            Ok(dev) => Some(dev),
            Err(e) => {
                eprintln!("skipping vulkan sdpa test: no device {ordinal} ({e})");
                None
            }
        }
    }

    #[cfg(feature = "vulkan")]
    fn det_trig_tensor(
        shape: (usize, usize, usize, usize),
        seed: f32,
        dev: &Device,
    ) -> Result<Tensor> {
        let n = shape.0 * shape.1 * shape.2 * shape.3;
        let vals: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.113 + seed).sin() * 0.5)
            .collect();
        Tensor::from_vec(vals, shape, &Device::Cpu)?.to_device(dev)
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_decode_matches_gemm_short_and_split_k() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let seq_totals = [1usize, 31, 512, 513, 1024, 2048];
        // GQA ratios 1x, 4x, 8x across dk in {64, 96, 128, 256} and dv != dk (192, 128).
        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 8, 64, 64),   // 1x, dk=64
            (8, 2, 96, 96),   // 4x, dk=96
            (8, 1, 128, 128), // 8x, dk=128
            (4, 1, 256, 256), // 4x, dk=256
            (8, 2, 192, 128), // 4x, dv != dk
        ];
        let max_len = *seq_totals.iter().max().unwrap();
        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let k_all_cpu = det_trig_tensor((1, n_kv, max_len, dk), 1.3, &cpu)?;
            let v_all_cpu = det_trig_tensor((1, n_kv, max_len, dv), 2.7, &cpu)?;
            let q_cpu = det_trig_tensor((1, n_head, 1, dk), 4.1, &cpu)?;
            let q_gpu = q_cpu.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in &seq_totals {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new(&k_bulk, &v_bulk)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                let got = cached_attention_with_mask(
                    &mut kv_gpu,
                    KvCacheType::F32,
                    &q_gpu,
                    k_one,
                    v_one,
                    AttentionMask::None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;

                let expect_sdpa = candle_core::vulkan_backend::sdpa_enabled()
                    && dev.as_vulkan_device()?.limits().subgroup_arithmetic;
                if !expect_sdpa || target_len <= 512 {
                    assert!(
                        kv_gpu.as_ref().unwrap().vulkan_split_scratch.is_none(),
                        "seq_total={target_len} (expect_sdpa={expect_sdpa}) must not allocate split scratch"
                    );
                } else {
                    assert!(
                        kv_gpu.as_ref().unwrap().vulkan_split_scratch.is_some(),
                        "seq_total={target_len} must allocate split scratch"
                    );
                }

                let ref_cache = SeqKvCache {
                    k: k_all_cpu.narrow(2, 0, target_len)?.contiguous()?,
                    v: v_all_cpu.narrow(2, 0, target_len)?.contiguous()?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want = cached_attention_gemm(
                    &ref_cache, &q_cpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff = max_abs_diff(&got, &want)?;
                assert!(
                    diff <= 1e-4,
                    "vulkan decode shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_prefill_causal_with_nonzero_past_matches_gemm() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let seq_lens = [2usize, 7, 33, 64];
        let pasts = [0usize, 19, 128];
        let shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (4, 4, 96, 96),
            (8, 1, 192, 128),
            (4, 2, 256, 256),
        ];
        for &(n_head, n_kv, dk, dv) in shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            for &past in &pasts {
                for &seq_len in &seq_lens {
                    let seq_total = past + seq_len;
                    let k_all_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 0.7, &cpu)?;
                    let v_all_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 1.9, &cpu)?;
                    let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 3.1, &cpu)?;

                    let mut kv_gpu: KvCache = None;
                    if past > 0 {
                        let k_past = k_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let v_past = v_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new(&k_past, &v_past)?;
                        c.append(&k_past, &v_past)?;
                        kv_gpu = Some(c);
                    }
                    let q_gpu = q_cpu.to_device(&dev)?;
                    let k_new = k_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?;
                    let v_new = v_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?;
                    let got = cached_attention_with_mask(
                        &mut kv_gpu,
                        KvCacheType::F32,
                        &q_gpu,
                        k_new,
                        v_new,
                        AttentionMask::Causal,
                        scale,
                    )?
                    .to_device(&cpu)?;

                    let ref_cache = SeqKvCache {
                        k: k_all_cpu,
                        v: v_all_cpu,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        #[cfg(feature = "cuda")]
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let mask = crate::moe::causal_mask(seq_len, past, &cpu)?;
                    let want = cached_attention_gemm(
                        &ref_cache,
                        &q_cpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask),
                        scale,
                    )?;
                    let diff = max_abs_diff(&got, &want)?;
                    assert!(
                        diff <= 1e-4,
                        "vulkan prefill shape=({n_head},{n_kv},{dk},{dv}) past={past} seq_len={seq_len}: max_abs_diff={diff}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_fallback_on_explicit_mask_or_wide_head() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Case 1: AttentionMask::Explicit (non-causal: masks out column 0 on all rows).
        let (n_head, n_kv, dk, dv, seq_len, past) = (4usize, 2usize, 64usize, 64usize, 4usize, 4usize);
        let seq_total = past + seq_len;
        let scale = 1.0 / (dk as f64).sqrt();
        let k_all_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 0.3, &cpu)?;
        let v_all_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 1.1, &cpu)?;
        let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 2.3, &cpu)?;
        let mut mask_vals = vec![0f32; seq_len * seq_total];
        for r in 0..seq_len {
            mask_vals[r * seq_total] = f32::NEG_INFINITY;
        }
        let mask_cpu = Tensor::from_vec(mask_vals, (1, 1, seq_len, seq_total), &cpu)?;
        let mask_gpu = mask_cpu.to_device(&dev)?;

        let k_past = k_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
        let v_past = v_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
        let mut c = SeqKvCache::new(&k_past, &v_past)?;
        c.append(&k_past, &v_past)?;
        let mut kv_gpu: KvCache = Some(c);
        VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
        let got_exp = cached_attention_with_mask(
            &mut kv_gpu,
            KvCacheType::F32,
            &q_cpu.to_device(&dev)?,
            k_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
            v_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
            AttentionMask::Explicit(&mask_gpu),
            scale,
        )?
        .to_device(&cpu)?;
        assert_eq!(
            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
            0,
            "Explicit mask must fall back to cached_attention_gemm"
        );
        let ref_cache = SeqKvCache {
            k: k_all_cpu,
            v: v_all_cpu,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: seq_total,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let want_exp = cached_attention_gemm(
            &ref_cache,
            &q_cpu,
            1,
            n_head,
            n_kv,
            seq_len,
            dk,
            dv,
            Some(&mask_cpu),
            scale,
        )?;
        let diff_exp = max_abs_diff(&got_exp, &want_exp)?;
        assert!(diff_exp <= 1e-4, "explicit mask fallback diff={diff_exp}");

        // Case 2: dk = 320 (exceeds 256 limit) for both decode and causal prefill.
        let (n_head, n_kv, dk, dv) = (4usize, 2usize, 320usize, 128usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let k_wide = det_trig_tensor((1, n_kv, 16, dk), 0.5, &cpu)?;
        let v_wide = det_trig_tensor((1, n_kv, 16, dv), 1.5, &cpu)?;
        let q_dec = det_trig_tensor((1, n_head, 1, dk), 2.5, &cpu)?;
        let mut c = SeqKvCache::new(&k_wide.narrow(2, 0, 15)?.to_device(&dev)?, &v_wide.narrow(2, 0, 15)?.to_device(&dev)?)?;
        c.append(&k_wide.narrow(2, 0, 15)?.to_device(&dev)?, &v_wide.narrow(2, 0, 15)?.to_device(&dev)?)?;
        let mut kv_wide: KvCache = Some(c);
        VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
        let got_wide = cached_attention_with_mask(
            &mut kv_wide,
            KvCacheType::F32,
            &q_dec.to_device(&dev)?,
            k_wide.narrow(2, 15, 1)?.to_device(&dev)?,
            v_wide.narrow(2, 15, 1)?.to_device(&dev)?,
            AttentionMask::None,
            scale,
        )?
        .to_device(&cpu)?;
        assert_eq!(
            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
            0,
            "dk=320 decode must fall back to cached_attention_gemm"
        );
        let ref_wide = SeqKvCache {
            k: k_wide,
            v: v_wide,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: 16,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let want_wide = cached_attention_gemm(
            &ref_wide, &q_dec, 1, n_head, n_kv, 1, dk, dv, None, scale,
        )?;
        let diff_wide = max_abs_diff(&got_wide, &want_wide)?;
        assert!(diff_wide <= 1e-4, "wide head decode fallback diff={diff_wide}");

        // Wide head causal prefill fallback.
        let q_pre = det_trig_tensor((1, n_head, 4, dk), 3.5, &cpu)?;
        let k_pre = det_trig_tensor((1, n_kv, 4, dk), 4.5, &cpu)?;
        let v_pre = det_trig_tensor((1, n_kv, 4, dv), 5.5, &cpu)?;
        let mut kv_wide_pre: KvCache = None;
        VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
        let got_wide_pre = cached_attention_with_mask(
            &mut kv_wide_pre,
            KvCacheType::F32,
            &q_pre.to_device(&dev)?,
            k_pre.to_device(&dev)?,
            v_pre.to_device(&dev)?,
            AttentionMask::Causal,
            scale,
        )?
        .to_device(&cpu)?;
        assert_eq!(
            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
            0,
            "dk=320 prefill must fall back to cached_attention_gemm"
        );
        let ref_wide_pre = SeqKvCache {
            k: k_pre,
            v: v_pre,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: 4,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let mask_pre = crate::moe::causal_mask(4, 0, &cpu)?;
        let want_wide_pre = cached_attention_gemm(
            &ref_wide_pre, &q_pre, 1, n_head, n_kv, 4, dk, dv, Some(&mask_pre), scale,
        )?;
        let diff_wide_pre = max_abs_diff(&got_wide_pre, &want_wide_pre)?;
        assert!(diff_wide_pre <= 1e-4, "wide head prefill fallback diff={diff_wide_pre}");
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_f16_kv_cache_append_clamp_nan_grow_fork_and_bytes() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Exercise both even (64) and odd (65) head dims.
        for &d in &[64usize, 65usize] {
            let (b, n_kv) = (1usize, 2usize);
            let mut vals0 = vec![0.25f32; b * n_kv * 2 * d];
            vals0[0] = 1e6;
            vals0[1] = -1e6;
            vals0[2] = f32::INFINITY;
            vals0[3] = f32::NEG_INFINITY;
            vals0[4] = f32::NAN;
            vals0[5] = -0.333;
            let k0_cpu = Tensor::from_vec(vals0.clone(), (b, n_kv, 2, d), &cpu)?;
            let v0_cpu = det_trig_tensor((b, n_kv, 2, d), 0.9, &cpu)?;
            let k0_gpu = k0_cpu.to_device(&dev)?;
            let v0_gpu = v0_cpu.to_device(&dev)?;

            let mut kv_f16 = Some(SeqKvCache::new_typed(&k0_gpu, &v0_gpu, KvCacheType::F16)?);
            let mut kv_f32 = Some(SeqKvCache::new_typed(&k0_gpu, &v0_gpu, KvCacheType::F32)?);
            assert_eq!(kv_f16.as_ref().unwrap().cache_type(), KvCacheType::F16);
            assert_eq!(kv_f16.as_ref().unwrap().k.dtype(), DType::F16);
            assert_eq!(kv_f16.as_ref().unwrap().v.dtype(), DType::F16);

            kv_f16.as_mut().unwrap().append(&k0_gpu, &v0_gpu)?;
            kv_f32.as_mut().unwrap().append(&k0_gpu, &v0_gpu)?;
            assert_eq!(kv_bytes(&kv_f16) * 2, kv_bytes(&kv_f32), "d={d}: F16 cache must halve bytes");

            // Check clamp to ±65504 and NaN preservation on GPU F16 buffer.
            let (k_back, _) = kv_f16.as_ref().unwrap().f32_rows()?;
            let k_vals = k_back.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(k_vals[0], 65504.0, "d={d}: +1e6 clamped to +65504");
            assert_eq!(k_vals[1], -65504.0, "d={d}: -1e6 clamped to -65504");
            assert_eq!(k_vals[2], 65504.0, "d={d}: +inf clamped to +65504");
            assert_eq!(k_vals[3], -65504.0, "d={d}: -inf clamped to -65504");
            assert!(k_vals[4].is_nan(), "d={d}: NaN must be preserved");
            assert!((k_vals[5] + 0.333).abs() < 1e-3, "d={d}: normal value round-trip");

            // Trigger geometric grow past initial capacity (16) and verify fork_kv.
            let k_more = det_trig_tensor((b, n_kv, 20, d), 1.5, &cpu)?;
            let v_more = det_trig_tensor((b, n_kv, 20, d), 2.5, &cpu)?;
            kv_f16.as_mut().unwrap().append(&k_more.to_device(&dev)?, &v_more.to_device(&dev)?)?;
            assert_eq!(kv_f16.as_ref().unwrap().len(), 22);

            let forked = fork_kv(&kv_f16, 10, &dev)?;
            assert_eq!(forked.as_ref().unwrap().cache_type(), KvCacheType::F16);
            assert_eq!(forked.as_ref().unwrap().len(), 10);
            let (fk, _) = forked.as_ref().unwrap().f32_rows()?;
            let fk_vals = fk.to_device(&cpu)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(fk_vals[0], 65504.0);
            assert!(fk_vals[4].is_nan());
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_f16_decode_and_prefill_matches_f32_ref() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let seq_totals = [1usize, 31, 512, 513, 1024];
        // Include GQA 1x/4x/8x, dv != dk, and odd dk/dv (65).
        let decode_shapes: &[(usize, usize, usize, usize)] = &[
            (8, 8, 64, 64),
            (8, 2, 96, 96),
            (8, 1, 128, 128),
            (4, 1, 256, 256),
            (8, 2, 192, 128),
            (4, 2, 65, 65),
        ];
        let max_len = *seq_totals.iter().max().unwrap();
        for &(n_head, n_kv, dk, dv) in decode_shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let k_all_cpu = det_trig_tensor((1, n_kv, max_len, dk), 1.3, &cpu)?;
            let v_all_cpu = det_trig_tensor((1, n_kv, max_len, dv), 2.7, &cpu)?;
            let q_cpu = det_trig_tensor((1, n_head, 1, dk), 4.1, &cpu)?;
            let q_gpu = q_cpu.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in &seq_totals {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, KvCacheType::F16)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
                let got = cached_attention_with_mask(
                    &mut kv_gpu,
                    KvCacheType::F16,
                    &q_gpu,
                    k_one,
                    v_one,
                    AttentionMask::None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;

                assert_eq!(kv_gpu.as_ref().unwrap().cache_type(), KvCacheType::F16);
                let expect_sdpa = candle_core::vulkan_backend::sdpa_enabled()
                    && dev.as_vulkan_device()?.limits().subgroup_arithmetic;
                if expect_sdpa {
                    assert_eq!(
                        VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
                        1,
                        "expected Vulkan F16 SDPA decode dispatch"
                    );
                }

                // 1) Exact SDPA kernel parity against CPU GEMM on the exact stored F16 KV rows.
                let (k_f32_gpu, v_f32_gpu) = kv_gpu.as_ref().unwrap().f32_rows()?;
                let exact_kv = SeqKvCache {
                    k: k_f32_gpu.to_device(&cpu)?,
                    v: v_f32_gpu.to_device(&cpu)?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want_exact = cached_attention_gemm(
                    &exact_kv, &q_cpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff_exact = max_abs_diff(&got, &want_exact)?;
                assert!(
                    diff_exact <= 1e-4,
                    "vulkan f16 decode kernel parity shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff_exact}"
                );

                // 2) End-to-end parity against CPU F16 cache (allows 1 F16 ULP for SPIR-V
                //    `PackHalf2x16` RTZ rounding on RADV vs IEEE RTE on CPU).
                let mut ref_kv = SeqKvCache::new_typed(
                    &k_all_cpu.narrow(2, 0, target_len)?,
                    &v_all_cpu.narrow(2, 0, target_len)?,
                    KvCacheType::F16,
                )?;
                ref_kv.append(
                    &k_all_cpu.narrow(2, 0, target_len)?,
                    &v_all_cpu.narrow(2, 0, target_len)?,
                )?;
                let want = cached_attention_gemm(
                    &ref_kv, &q_cpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff = max_abs_diff(&got, &want)?;
                assert!(
                    diff <= 5e-4,
                    "vulkan f16 decode e2e shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff}"
                );
            }
        }

        // Prefill causal parity with past == 0 and past > 0, plus non-causal explicit fallback.
        let prefill_shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (4, 4, 96, 96),
            (8, 1, 192, 128),
            (4, 2, 256, 256),
            (4, 2, 65, 65),
        ];
        for &(n_head, n_kv, dk, dv) in prefill_shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            for &past in &[0usize, 19usize] {
                for &seq_len in &[7usize, 33usize] {
                    let seq_total = past + seq_len;
                    let k_all_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 0.7, &cpu)?;
                    let v_all_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 1.9, &cpu)?;
                    let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 3.1, &cpu)?;

                    let mut kv_gpu: KvCache = None;
                    if past > 0 {
                        let k_past = k_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let v_past = v_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new_typed(&k_past, &v_past, KvCacheType::F16)?;
                        c.append(&k_past, &v_past)?;
                        kv_gpu = Some(c);
                    }
                    VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
                    let got = cached_attention_with_mask(
                        &mut kv_gpu,
                        KvCacheType::F16,
                        &q_cpu.to_device(&dev)?,
                        k_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
                        v_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
                        AttentionMask::Causal,
                        scale,
                    )?
                    .to_device(&cpu)?;

                    if candle_core::vulkan_backend::sdpa_enabled()
                        && dev.as_vulkan_device()?.limits().supports_workgroup([256, 1, 1])
                    {
                        assert_eq!(
                            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
                            1,
                            "expected Vulkan F16 SDPA prefill dispatch"
                        );
                    }

                    let (k_f32_gpu, v_f32_gpu) = kv_gpu.as_ref().unwrap().f32_rows()?;
                    let exact_kv = SeqKvCache {
                        k: k_f32_gpu.to_device(&cpu)?,
                        v: v_f32_gpu.to_device(&cpu)?,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        #[cfg(feature = "cuda")]
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let mask = crate::moe::causal_mask(seq_len, past, &cpu)?;
                    let want_exact = cached_attention_gemm(
                        &exact_kv,
                        &q_cpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask),
                        scale,
                    )?;
                    let diff_exact = max_abs_diff(&got, &want_exact)?;
                    assert!(
                        diff_exact <= 1e-4,
                        "vulkan f16 prefill kernel parity shape=({n_head},{n_kv},{dk},{dv}) past={past} seq_len={seq_len}: max_abs_diff={diff_exact}"
                    );

                    let mut ref_kv = SeqKvCache::new_typed(&k_all_cpu, &v_all_cpu, KvCacheType::F16)?;
                    ref_kv.append(&k_all_cpu, &v_all_cpu)?;
                    let want = cached_attention_gemm(
                        &ref_kv,
                        &q_cpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask),
                        scale,
                    )?;
                    let diff = max_abs_diff(&got, &want)?;
                    assert!(
                        diff <= 5e-4,
                        "vulkan f16 prefill e2e shape=({n_head},{n_kv},{dk},{dv}) past={past} seq_len={seq_len}: max_abs_diff={diff}"
                    );
                }
            }
        }

        // Explicit non-causal mask with F16 KV cache must fall back to cached_attention_gemm cleanly.
        let (n_head, n_kv, dk, dv, seq_len) = (4usize, 2usize, 64usize, 64usize, 6usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let k_cpu = det_trig_tensor((1, n_kv, seq_len, dk), 0.4, &cpu)?;
        let v_cpu = det_trig_tensor((1, n_kv, seq_len, dv), 1.4, &cpu)?;
        let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 2.4, &cpu)?;
        let mut mask_vals = vec![0f32; seq_len * seq_len];
        for r in 0..seq_len {
            mask_vals[r * seq_len] = f32::NEG_INFINITY;
        }
        let mask_cpu = Tensor::from_vec(mask_vals, (1, 1, seq_len, seq_len), &cpu)?;
        let mask_gpu = mask_cpu.to_device(&dev)?;
        let mut kv_exp: KvCache = None;
        VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
        let got_exp = cached_attention_with_mask(
            &mut kv_exp,
            KvCacheType::F16,
            &q_cpu.to_device(&dev)?,
            k_cpu.to_device(&dev)?,
            v_cpu.to_device(&dev)?,
            AttentionMask::Explicit(&mask_gpu),
            scale,
        )?
        .to_device(&cpu)?;
        assert_eq!(VULKAN_SDPA_DISPATCHES.with(|c| c.get()), 0);
        let (k_f32_exp, v_f32_exp) = kv_exp.as_ref().unwrap().f32_rows()?;
        let exact_exp = SeqKvCache {
            k: k_f32_exp.to_device(&cpu)?,
            v: v_f32_exp.to_device(&cpu)?,
            k_scale: None,
            v_scale: None,
            ty: KvCacheType::F32,
            len: seq_len,
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        };
        let want_exp_exact = cached_attention_gemm(
            &exact_exp,
            &q_cpu,
            1,
            n_head,
            n_kv,
            seq_len,
            dk,
            dv,
            Some(&mask_cpu),
            scale,
        )?;
        let diff_exp_exact = max_abs_diff(&got_exp, &want_exp_exact)?;
        assert!(diff_exp_exact <= 1e-4, "vulkan f16 explicit mask exact diff={diff_exp_exact}");

        let mut ref_exp = SeqKvCache::new_typed(&k_cpu, &v_cpu, KvCacheType::F16)?;
        ref_exp.append(&k_cpu, &v_cpu)?;
        let want_exp = cached_attention_gemm(
            &ref_exp,
            &q_cpu,
            1,
            n_head,
            n_kv,
            seq_len,
            dk,
            dv,
            Some(&mask_cpu),
            scale,
        )?;
        let diff_exp = max_abs_diff(&got_exp, &want_exp)?;
        assert!(diff_exp <= 5e-4, "vulkan f16 explicit mask e2e diff={diff_exp}");
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_q8_kv_cache_append_grow_fork_bytes_and_dequant() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        // Exercise both aligned (64, 128) and unaligned atomic (65) head dims.
        for &d in &[64usize, 65usize, 128usize] {
            let (b, n_kv) = (1usize, 2usize);
            let k0_cpu = det_trig_tensor((b, n_kv, 3, d), 0.7, &cpu)?;
            let v0_cpu = det_trig_tensor((b, n_kv, 3, d), 1.9, &cpu)?;
            let k0_gpu = k0_cpu.to_device(&dev)?;
            let v0_gpu = v0_cpu.to_device(&dev)?;

            let mut kv_gpu = Some(SeqKvCache::new_typed(&k0_gpu, &v0_gpu, KvCacheType::Q8)?);
            let mut kv_cpu = SeqKvCache::new_typed(&k0_cpu, &v0_cpu, KvCacheType::Q8)?;
            assert_eq!(kv_gpu.as_ref().unwrap().cache_type(), KvCacheType::Q8);
            assert_eq!(kv_gpu.as_ref().unwrap().k.dtype(), DType::U8);
            assert_eq!(kv_gpu.as_ref().unwrap().v.dtype(), DType::U8);

            kv_gpu.as_mut().unwrap().append(&k0_gpu, &v0_gpu)?;
            kv_cpu.append(&k0_cpu, &v0_cpu)?;
            let expected_bytes = (b * n_kv * 3 * (d + q8_blocks(d) * 4) * 2) as u64;
            assert_eq!(kv_bytes(&kv_gpu), expected_bytes, "d={d}: Q8 kv_bytes mismatch");

            // GPU dequant must match CPU encode_q8 round-trip closely.
            let (kg, vg) = kv_gpu.as_ref().unwrap().f32_rows()?;
            let (kc, vc) = kv_cpu.f32_rows()?;
            let dk_diff = max_abs_diff(&kg.to_device(&cpu)?, &kc)?;
            let dv_diff = max_abs_diff(&vg.to_device(&cpu)?, &vc)?;
            assert!(dk_diff <= 1e-4, "d={d}: Q8 key dequant diff={dk_diff}");
            assert!(dv_diff <= 1e-4, "d={d}: Q8 val dequant diff={dv_diff}");

            // Trigger geometric grow past initial capacity (16) and verify fork_kv.
            let k_more = det_trig_tensor((b, n_kv, 20, d), 2.3, &cpu)?;
            let v_more = det_trig_tensor((b, n_kv, 20, d), 3.1, &cpu)?;
            kv_gpu.as_mut().unwrap().append(&k_more.to_device(&dev)?, &v_more.to_device(&dev)?)?;
            kv_cpu.append(&k_more, &v_more)?;
            assert_eq!(kv_gpu.as_ref().unwrap().len(), 23);

            let forked = fork_kv(&kv_gpu, 11, &dev)?;
            assert_eq!(forked.as_ref().unwrap().cache_type(), KvCacheType::Q8);
            assert_eq!(forked.as_ref().unwrap().len(), 11);
            let (fk, _) = forked.as_ref().unwrap().f32_rows()?;
            let (ck, _) = kv_cpu.f32_rows()?;
            let fdiff = max_abs_diff(&fk.to_device(&cpu)?, &ck.narrow(2, 0, 11)?)?;
            assert!(fdiff <= 1e-4, "d={d}: Q8 fork dequant diff={fdiff}");
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_q8_decode_and_prefill_matches_exact_ref() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let seq_totals = [1usize, 31, 512, 513, 1024];
        let decode_shapes: &[(usize, usize, usize, usize)] = &[
            (8, 8, 64, 64),
            (8, 2, 96, 96),
            (8, 1, 128, 128),
            (4, 1, 256, 256),
            (8, 2, 192, 128),
            (4, 2, 65, 65),
        ];
        let max_len = *seq_totals.iter().max().unwrap();
        for &(n_head, n_kv, dk, dv) in decode_shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            let k_all_cpu = det_trig_tensor((1, n_kv, max_len, dk), 1.3, &cpu)?;
            let v_all_cpu = det_trig_tensor((1, n_kv, max_len, dv), 2.7, &cpu)?;
            let q_cpu = det_trig_tensor((1, n_head, 1, dk), 4.1, &cpu)?;
            let q_gpu = q_cpu.to_device(&dev)?;

            let mut kv_gpu: KvCache = None;
            let mut pos = 0usize;
            for &target_len in &seq_totals {
                let need = target_len - pos;
                if need > 1 {
                    let k_bulk = k_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    let v_bulk = v_all_cpu.narrow(2, pos, need - 1)?.to_device(&dev)?;
                    if kv_gpu.is_none() {
                        kv_gpu = Some(SeqKvCache::new_typed(&k_bulk, &v_bulk, KvCacheType::Q8)?);
                    }
                    kv_gpu.as_mut().unwrap().append(&k_bulk, &v_bulk)?;
                    pos += need - 1;
                }
                let k_one = k_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                let v_one = v_all_cpu.narrow(2, pos, 1)?.to_device(&dev)?;
                VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
                let got = cached_attention_with_mask(
                    &mut kv_gpu,
                    KvCacheType::Q8,
                    &q_gpu,
                    k_one,
                    v_one,
                    AttentionMask::None,
                    scale,
                )?
                .to_device(&cpu)?;
                pos += 1;

                assert_eq!(kv_gpu.as_ref().unwrap().cache_type(), KvCacheType::Q8);
                let expect_sdpa = candle_core::vulkan_backend::sdpa_enabled()
                    && dev.as_vulkan_device()?.limits().subgroup_arithmetic;
                if expect_sdpa {
                    assert_eq!(
                        VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
                        1,
                        "expected Vulkan Q8 SDPA decode dispatch"
                    );
                }

                let (k_f32_gpu, v_f32_gpu) = kv_gpu.as_ref().unwrap().f32_rows()?;
                let exact_kv = SeqKvCache {
                    k: k_f32_gpu.to_device(&cpu)?,
                    v: v_f32_gpu.to_device(&cpu)?,
                    k_scale: None,
                    v_scale: None,
                    ty: KvCacheType::F32,
                    len: target_len,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
                    #[cfg(feature = "vulkan")]
                    vulkan_split_scratch: None,
                };
                let want_exact = cached_attention_gemm(
                    &exact_kv, &q_cpu, 1, n_head, n_kv, 1, dk, dv, None, scale,
                )?;
                let diff_exact = max_abs_diff(&got, &want_exact)?;
                assert!(
                    diff_exact <= 1e-4,
                    "vulkan q8 decode shape=({n_head},{n_kv},{dk},{dv}) seq_total={target_len}: max_abs_diff={diff_exact}"
                );
            }
        }

        // Prefill causal with non-zero past, including 2-row (<=128), 1-row (>128), and odd (65).
        let prefill_shapes: &[(usize, usize, usize, usize)] = &[
            (8, 2, 64, 64),
            (4, 4, 96, 96),
            (8, 1, 192, 128),
            (4, 2, 256, 256),
            (4, 2, 65, 65),
        ];
        for &(n_head, n_kv, dk, dv) in prefill_shapes {
            let scale = 1.0 / (dk as f64).sqrt();
            for &past in &[0usize, 19, 128] {
                for &seq_len in &[2usize, 7, 33, 64] {
                    let seq_total = past + seq_len;
                    let k_all_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 0.7, &cpu)?;
                    let v_all_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 1.9, &cpu)?;
                    let q_cpu = det_trig_tensor((1, n_head, seq_len, dk), 3.1, &cpu)?;

                    let mut kv_gpu: KvCache = None;
                    if past > 0 {
                        let k_past = k_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let v_past = v_all_cpu.narrow(2, 0, past)?.to_device(&dev)?;
                        let mut c = SeqKvCache::new_typed(&k_past, &v_past, KvCacheType::Q8)?;
                        c.append(&k_past, &v_past)?;
                        kv_gpu = Some(c);
                    }
                    VULKAN_SDPA_DISPATCHES.with(|c| c.set(0));
                    let got = cached_attention_with_mask(
                        &mut kv_gpu,
                        KvCacheType::Q8,
                        &q_cpu.to_device(&dev)?,
                        k_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
                        v_all_cpu.narrow(2, past, seq_len)?.to_device(&dev)?,
                        AttentionMask::Causal,
                        scale,
                    )?
                    .to_device(&cpu)?;

                    if candle_core::vulkan_backend::sdpa_enabled()
                        && dev.as_vulkan_device()?.limits().supports_workgroup([256, 1, 1])
                    {
                        assert_eq!(
                            VULKAN_SDPA_DISPATCHES.with(|c| c.get()),
                            1,
                            "expected Vulkan Q8 SDPA prefill dispatch"
                        );
                    }

                    let (k_f32_gpu, v_f32_gpu) = kv_gpu.as_ref().unwrap().f32_rows()?;
                    let exact_kv = SeqKvCache {
                        k: k_f32_gpu.to_device(&cpu)?,
                        v: v_f32_gpu.to_device(&cpu)?,
                        k_scale: None,
                        v_scale: None,
                        ty: KvCacheType::F32,
                        len: seq_total,
                        #[cfg(feature = "cuda")]
                        split_scratch: None,
                        #[cfg(feature = "vulkan")]
                        vulkan_split_scratch: None,
                    };
                    let mask = crate::moe::causal_mask(seq_len, past, &cpu)?;
                    let want_exact = cached_attention_gemm(
                        &exact_kv,
                        &q_cpu,
                        1,
                        n_head,
                        n_kv,
                        seq_len,
                        dk,
                        dv,
                        Some(&mask),
                        scale,
                    )?;
                    let diff_exact = max_abs_diff(&got, &want_exact)?;
                    assert!(
                        diff_exact <= 1e-4,
                        "vulkan q8 prefill shape=({n_head},{n_kv},{dk},{dv}) past={past} seq_len={seq_len}: max_abs_diff={diff_exact}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_qk_norm_rope_kv_append_matches_separate() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let cases: &[(KvCacheType, RopeStyle, bool, bool, usize, usize)] = &[
            (KvCacheType::F32, RopeStyle::Neox, true, false, 64, 64),
            (KvCacheType::F16, RopeStyle::Neox, true, false, 64, 64),
            (KvCacheType::F32, RopeStyle::Interleaved, true, true, 64, 32),
            (KvCacheType::F16, RopeStyle::Interleaved, false, true, 128, 64),
        ];
        let (n_head, n_kv, pos) = (8usize, 2usize, 13usize);
        for &(ty, style, use_norms, gated, hd, n_rot) in cases {
            let scale = 1.0 / (hd as f64).sqrt();
            let q_stride = if gated { 2 * hd } else { hd };
            let q_in = det_trig_tensor((1, 1, n_head, q_stride), 0.3, &dev)?;
            let k_in = det_trig_tensor((1, 1, n_kv, hd), 1.1, &dev)?;
            let v_in = det_trig_tensor((1, 1, n_kv, hd), 2.2, &dev)?;
            let q_w_vec: Vec<f32> = (0..hd).map(|i| 0.8 + (i as f32) * 0.005).collect();
            let k_w_vec: Vec<f32> = (0..hd).map(|i| 1.1 - (i as f32) * 0.003).collect();
            let q_w = Tensor::from_vec(q_w_vec, hd, &dev)?;
            let k_w = Tensor::from_vec(k_w_vec, hd, &dev)?;
            let rope = Rope::new(n_rot, 10000.0, pos + 4, style, &dev)?;

            // Seed both caches with `pos` identical rows.
            let k_past = det_trig_tensor((1, n_kv, pos, hd), 3.3, &dev)?;
            let v_past = det_trig_tensor((1, n_kv, pos, hd), 4.4, &dev)?;
            let mut kv_ref = Some(SeqKvCache::new_typed(&k_past, &v_past, ty)?);
            let mut kv_got = Some(SeqKvCache::new_typed(&k_past, &v_past, ty)?);
            kv_ref.as_mut().unwrap().append(&k_past, &v_past)?;
            kv_got.as_mut().unwrap().append(&k_past, &v_past)?;

            // Reference path: narrow/transpose -> rms_norm -> rope -> cached_attention.
            let q_slice = if gated {
                q_in.narrow(3, 0, hd)?.contiguous()?
            } else {
                q_in.clone()
            };
            let mut q_ref = q_slice.transpose(1, 2)?.contiguous()?;
            let mut k_ref = k_in.transpose(1, 2)?.contiguous()?;
            let v_ref = v_in.transpose(1, 2)?.contiguous()?;
            let rms = |t: &Tensor, w: &Tensor, eps: f64| -> Result<Tensor> {
                let sq = t.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
                let inv = (sq + eps)?.recip()?.sqrt()?;
                t.broadcast_mul(&inv)?.broadcast_mul(w)
            };
            if use_norms {
                q_ref = rms(&q_ref, &q_w, 1e-5)?;
                k_ref = rms(&k_ref, &k_w, 1e-5)?;
            }
            q_ref = rope.apply_leading(&q_ref, pos)?;
            k_ref = rope.apply_leading(&k_ref, pos)?;
            let ctx_ref = cached_attention_with_mask(
                &mut kv_ref,
                ty,
                &q_ref,
                k_ref,
                v_ref,
                AttentionMask::None,
                scale,
            )?
            .to_device(&cpu)?;

            // Fused path.
            let qn_arg = use_norms.then_some((&q_w, 1e-5f32));
            let kn_arg = use_norms.then_some((&k_w, 1e-5f32));
            let ctx_got = cached_attention_vulkan_decode_qk_fused(
                &mut kv_got,
                ty,
                &q_in,
                &k_in,
                &v_in,
                qn_arg,
                kn_arg,
                &rope,
                pos,
                n_head,
                n_kv,
                hd,
                q_stride,
                scale,
            )?
            .expect("expected vulkan fused qk_norm_rope_kv_append path")
            .to_device(&cpu)?;

            let tol = if ty == KvCacheType::F16 { 5e-4 } else { 1e-4 };
            let diff = max_abs_diff(&ctx_got, &ctx_ref)?;
            assert!(
                diff <= tol,
                "vulkan qk fused ty={ty:?} style={style:?} norms={use_norms} gated={gated} hd={hd} n_rot={n_rot}: diff={diff} > {tol}"
            );
            assert_eq!(kv_got.as_ref().unwrap().len(), pos + 1);
            let (kg, vg) = kv_got.as_ref().unwrap().f32_rows()?;
            let (kr, vr) = kv_ref.as_ref().unwrap().f32_rows()?;
            let kd = max_abs_diff(&kg.to_device(&cpu)?, &kr.to_device(&cpu)?)?;
            let vd = max_abs_diff(&vg.to_device(&cpu)?, &vr.to_device(&cpu)?)?;
            assert!(kd <= tol && vd <= tol, "kv diff k={kd} v={vd} (tol={tol})");
        }
        Ok(())
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_sdpa_f16_microbench() -> Result<()> {
        let Some(dev) = vulkan_test_device() else {
            return Ok(());
        };
        let vk = dev.as_vulkan_device()?;
        if !vk.limits().subgroup_arithmetic || !candle_core::vulkan_backend::sdpa_enabled() {
            return Ok(());
        }
        let cpu = Device::Cpu;
        let (n_head, n_kv, dk, dv, seq_total) = (32usize, 8usize, 128usize, 128usize, 2048usize);
        let scale = 1.0 / (dk as f64).sqrt();
        let k_cpu = det_trig_tensor((1, n_kv, seq_total, dk), 1.1, &cpu)?;
        let v_cpu = det_trig_tensor((1, n_kv, seq_total, dv), 2.3, &cpu)?;
        let q_cpu = det_trig_tensor((1, n_head, 1, dk), 3.7, &cpu)?;
        let q_gpu = q_cpu.to_device(&dev)?;

        let k_gpu = k_cpu.to_device(&dev)?;
        let v_gpu = v_cpu.to_device(&dev)?;
        let mut kv_f32 = SeqKvCache::new_typed(&k_gpu, &v_gpu, KvCacheType::F32)?;
        kv_f32.append(&k_gpu, &v_gpu)?;
        let mut kv_f16 = SeqKvCache::new_typed(&k_gpu, &v_gpu, KvCacheType::F16)?;
        kv_f16.append(&k_gpu, &v_gpu)?;

        let out_f32 = cached_attention_vulkan_decode(
            &q_gpu,
            &kv_f32.k,
            &kv_f32.v,
            None,
            &mut kv_f32.vulkan_split_scratch,
            n_head,
            n_kv,
            seq_total,
            dk,
            dv,
            scale as f32,
        )?
        .to_device(&cpu)?;
        let out_f16 = cached_attention_vulkan_decode(
            &q_gpu,
            &kv_f16.k,
            &kv_f16.v,
            None,
            &mut kv_f16.vulkan_split_scratch,
            n_head,
            n_kv,
            seq_total,
            dk,
            dv,
            scale as f32,
        )?
        .to_device(&cpu)?;
        let diff = max_abs_diff(&out_f32, &out_f16)?;
        assert!(diff <= 2e-3, "F16 vs F32 decode diff too high: {diff}");

        let iters = 30usize;
        for _ in 0..5 {
            let _ = cached_attention_vulkan_decode(
                &q_gpu,
                &kv_f32.k,
                &kv_f32.v,
                None,
                &mut kv_f32.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                scale as f32,
            )?;
            let _ = cached_attention_vulkan_decode(
                &q_gpu,
                &kv_f16.k,
                &kv_f16.v,
                None,
                &mut kv_f16.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                scale as f32,
            )?;
        }
        vk.flush()?;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = cached_attention_vulkan_decode(
                &q_gpu,
                &kv_f32.k,
                &kv_f32.v,
                None,
                &mut kv_f32.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                scale as f32,
            )?;
        }
        vk.flush()?;
        let f32_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = cached_attention_vulkan_decode(
                &q_gpu,
                &kv_f16.k,
                &kv_f16.v,
                None,
                &mut kv_f16.vulkan_split_scratch,
                n_head,
                n_kv,
                seq_total,
                dk,
                dv,
                scale as f32,
            )?;
        }
        vk.flush()?;
        let f16_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "vulkan_sdpa_decode ({}) nh={n_head} nkv={n_kv} d={dk} seq={seq_total}: f32={f32_us:.1} us f16={f16_us:.1} us ({:.2}x) max_diff={diff:.2e}",
            vk.name(),
            f32_us / f16_us
        );
        Ok(())
    }

    #[test]
    fn metal_q8_sdpa_head_dim_gates_and_smem_budget() {
        const METAL_TG_MEM_LIMIT: usize = 32 * 1024;
        for d in [32usize, 64, 96, 128, 256] {
            assert!(metal_sdpa_decode_head_dim_supported(d), "decode d={d}");
            assert!(metal_sdpa_prefill_head_dim_supported(d), "prefill d={d}");
            let smem = metal_sdpa_prefill_q8_smem_bytes(d);
            assert!(
                smem <= METAL_TG_MEM_LIMIT,
                "sdpa_prefill_q8 d={d} smem={smem} exceeds 32 KiB"
            );
        }
        // Non-multiple-of-32 prefill-only dims (72, 80): decode rejects, prefill accepts.
        for d in [72usize, 80] {
            assert!(!metal_sdpa_decode_head_dim_supported(d), "decode must reject d={d}");
            assert!(metal_sdpa_prefill_head_dim_supported(d), "prefill must accept d={d}");
            assert_eq!(q8_blocks(d), 1);
            let smem = metal_sdpa_prefill_q8_smem_bytes(d);
            assert!(smem <= METAL_TG_MEM_LIMIT, "sdpa_prefill_q8 d={d} smem={smem}");
        }
        // Unsupported dims rejected cleanly for both.
        for d in [0usize, 16, 48, 60, 192, 512] {
            assert!(!metal_sdpa_decode_head_dim_supported(d), "d={d}");
            assert!(!metal_sdpa_prefill_head_dim_supported(d), "d={d}");
        }
        // Exact peak threadgroup memory for BD=256 is 18,432 B (56.25% of 32 KiB).
        assert_eq!(metal_sdpa_prefill_q8_smem_bytes(256), 18_432);
    }

    #[test]
    fn metal_q8_sdpa_prefill_and_decode_reference_matches_cached_attention() -> Result<()> {
        // Simulates the exact indexing, Q8 block-index formula `(NB == 1 ? 0 : e)`,
        // and online softmax of `sdpa_prefill_q8` / `sdpa_vector_q8` on CPU and
        // verifies parity against `cached_attention_with_mask` (`KvCacheType::Q8`).
        let cpu = Device::Cpu;
        for &(d, seq_past, seq_new, causal) in &[
            (32usize, 0usize, 7usize, true),
            (64, 5, 11, true),
            (72, 3, 9, true),
            (80, 0, 12, false),
            (96, 4, 10, true),
            (128, 7, 15, true),
            (256, 2, 6, true),
        ] {
            let (b, n_head, n_kv) = (1, 4, 2);
            let gqa = n_head / n_kv;
            let scale = 1.0f32 / (d as f32).sqrt();
            let make = |n: usize, seed: f32| -> Vec<f32> {
                (0..n)
                    .map(|i| ((i as f32) * 0.137 + seed).sin() * 0.75)
                    .collect()
            };
            let mut cache: KvCache = None;
            if seq_past > 0 {
                let kp = Tensor::from_vec(make(b * n_kv * seq_past * d, 0.3), (b, n_kv, seq_past, d), &cpu)?;
                let vp = Tensor::from_vec(make(b * n_kv * seq_past * d, 1.1), (b, n_kv, seq_past, d), &cpu)?;
                let qp = Tensor::from_vec(make(b * n_head * seq_past * d, 2.0), (b, n_head, seq_past, d), &cpu)?;
                let _ = cached_attention_with_mask(
                    &mut cache,
                    KvCacheType::Q8,
                    &qp,
                    kp,
                    vp,
                    AttentionMask::Causal,
                    scale as f64,
                )?;
            }
            let q_vec = make(b * n_head * seq_new * d, 3.3);
            let k_new = Tensor::from_vec(make(b * n_kv * seq_new * d, 4.1), (b, n_kv, seq_new, d), &cpu)?;
            let v_new = Tensor::from_vec(make(b * n_kv * seq_new * d, 5.7), (b, n_kv, seq_new, d), &cpu)?;
            let q = Tensor::from_vec(q_vec.clone(), (b, n_head, seq_new, d), &cpu)?;
            let mask = if causal { AttentionMask::Causal } else { AttentionMask::None };
            let want = cached_attention_with_mask(
                &mut cache,
                KvCacheType::Q8,
                &q,
                k_new,
                v_new,
                mask,
                scale as f64,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;

            let c = cache.as_ref().unwrap();
            let kl = c.len;
            let cap = c.k.dim(2)?;
            let nb = q8_blocks(d);
            let k_codes = c.k.flatten_all()?.to_vec1::<u8>()?;
            let k_scales = c.k_scale.as_ref().unwrap().flatten_all()?.to_vec1::<f32>()?;
            let v_codes = c.v.flatten_all()?.to_vec1::<u8>()?;
            let v_scales = c.v_scale.as_ref().unwrap().flatten_all()?.to_vec1::<f32>()?;

            // Exact simulation of `sdpa_prefill_q8<BD>`:
            let ql_off = kl - seq_new;
            let mut got = vec![0.0f32; seq_new * n_head * d];
            let e_cnt = d.div_ceil(32);
            for h in 0..n_head {
                let kv_h = h / gqa;
                for qr in 0..seq_new {
                    let q_pos = qr + ql_off;
                    let k_end = if causal { (q_pos + 1).min(kl) } else { kl };
                    let q_off = (h * seq_new + qr) * d;
                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0f32;
                    let mut acc = vec![0.0f32; d];
                    for k_idx in 0..k_end {
                        let row_k = (kv_h * cap + k_idx) * d;
                        let row_ks = (kv_h * cap + k_idx) * nb;
                        let mut score = 0.0f32;
                        for e in 0..e_cnt {
                            let bi = if nb == 1 { 0 } else { e };
                            let ks = k_scales[row_ks + bi];
                            for lane in 0..32 {
                                let dim = e * 32 + lane;
                                if dim < d {
                                    let kv = (k_codes[row_k + dim] as i8) as f32 * ks;
                                    score += (q_vec[q_off + dim] * scale) * kv;
                                }
                            }
                        }
                        let new_max = m.max(score);
                        let factor = if m == f32::NEG_INFINITY { 0.0 } else { (m - new_max).exp() };
                        let exp_s = (score - new_max).exp();
                        m = new_max;
                        l = l * factor + exp_s;
                        for e in 0..e_cnt {
                            let bi = if nb == 1 { 0 } else { e };
                            let vs = v_scales[row_ks + bi];
                            for lane in 0..32 {
                                let dim = e * 32 + lane;
                                if dim < d {
                                    let vv = (v_codes[row_k + dim] as i8) as f32 * vs;
                                    acc[dim] = acc[dim] * factor + exp_s * vv;
                                }
                            }
                        }
                    }
                    let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                    for dim in 0..d {
                        got[(qr * n_head + h) * d + dim] = acc[dim] * inv;
                    }
                }
            }
            let max_diff = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "Metal Q8 prefill reference mismatch for d={d} past={seq_past} new={seq_new} causal={causal}: max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn metal_q8_fast_math_safe_encode_handles_special_values() {
        // Mirrors `f32_to_q8_code` / `finite_abs_or_zero` in `fused_ops.metal`.
        let finite_abs_or_zero = |x: f32| -> f32 {
            let abs_bits = x.to_bits() & 0x7FFF_FFFFu32;
            if abs_bits > 0x7F80_0000u32 { 0.0 } else { f32::from_bits(abs_bits) }
        };
        let f32_to_q8_code = |x: f32, inv: f32| -> u8 {
            let scaled = x * inv;
            let abs_bits = scaled.to_bits() & 0x7FFF_FFFFu32;
            if abs_bits > 0x7F80_0000u32 {
                return 0u8;
            }
            let q = scaled.round();
            if q >= 127.0 {
                127i8 as u8
            } else if q <= -127.0 {
                (-127i8) as u8
            } else {
                (q as i32 as i8) as u8
            }
        };
        assert_eq!(finite_abs_or_zero(f32::NAN), 0.0);
        assert_eq!(finite_abs_or_zero(-3.5), 3.5);
        assert_eq!(f32_to_q8_code(f32::NAN, 1.0), 0u8);
        assert_eq!(f32_to_q8_code(f32::INFINITY, 0.0), 0u8);
        assert_eq!(f32_to_q8_code(1000.0, 1.0), 127i8 as u8);
        assert_eq!(f32_to_q8_code(-1000.0, 1.0), (-127i8) as u8);
        // Round-halfway-away-from-zero matches `encode_q8`.
        assert_eq!(f32_to_q8_code(1.5, 1.0), 2i8 as u8);
        assert_eq!(f32_to_q8_code(-1.5, 1.0), (-2i8) as u8);
    }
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
