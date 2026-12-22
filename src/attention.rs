//! Attention building blocks shared by Joshua's native loaders: the RoPE
//! sin/cos table, GQA head repetition, and the cached scaled-dot-product
//! kernel over a per-layer KV cache.
//!
//! Every loader used to build its own rotary table from the same inverse
//! frequencies and carry its own `repeat_kv`; the differences that remain
//! (pairing style, partial rotation, M-RoPE sections, YaRN) are parameters
//! of [`Rope`].

use candle_core::backend::BackendStorage;
use candle_core::{bail, Device, Layout, Result, Storage, Tensor, D};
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
    #[cfg(feature = "cuda")]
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
pub struct SeqKvCache {
    k: Tensor, // [b, n_kv, cap, dk]
    v: Tensor, // [b, n_kv, cap, dv]
    len: usize,
    #[cfg(feature = "cuda")]
    split_scratch: Option<CudaSplitScratch>,
}

impl Clone for SeqKvCache {
    fn clone(&self) -> Self {
        Self {
            k: self.k.clone(),
            v: self.v.clone(),
            len: self.len,
            #[cfg(feature = "cuda")]
            split_scratch: None,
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
        rows(&c.k) + rows(&c.v)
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
    let (b, n_head, seq_len, dk) = q.dims4()?;
    let n_kv = k_new.dim(1)?;
    let dv = v_new.dim(3)?;

    if kv_cache.is_none() {
        *kv_cache = Some(SeqKvCache::new(&k_new, &v_new)?);
    }
    let cache = kv_cache.as_mut().expect("cache just built");
    cache.append(&k_new, &v_new)?;
    let seq_total = cache.len;
    // Fast path for single-token CPU decode (`b == 1, seq_len == 1, no mask`,
    // f32): avoids `q.contiguous()`, two Candle `gemm` dispatches, intermediate
    // score/prob tensors, global-rayon softmax, and final `permute().contiguous()`.
    if q.device().is_cpu()
        && b == 1
        && seq_len == 1
        && mask.is_none()
        && q.dtype() == candle_core::DType::F32
        && cache.k.dtype() == candle_core::DType::F32
        && cache.v.dtype() == candle_core::DType::F32
        && !crate::activation_trace::enabled()
    {
        if let Some(res) =
            cached_attention_cpu_decode(q, &cache.k, &cache.v, n_head, n_kv, seq_total, dk, dv, softmax_scale as f32)
        {
            return res;
        }
    }
    #[cfg(feature = "cuda")]
    if q.device().is_cuda()
        && b == 1
        && seq_len == 1
        && mask.is_none()
        && dk <= 256
        && dv <= 256
        && q.dtype() == candle_core::DType::F32
        && cache.k.dtype() == candle_core::DType::F32
        && cache.v.dtype() == candle_core::DType::F32
        && cache.k.is_contiguous()
        && cache.v.is_contiguous()
        && !crate::activation_trace::enabled()
    {
        return cached_attention_cuda_decode(
            q,
            &cache.k,
            &cache.v,
            &mut cache.split_scratch,
            n_head,
            n_kv,
            seq_total,
            dk,
            dv,
            softmax_scale as f32,
        );
    }
    cached_attention_gemm(cache, q, b, n_head, n_kv, seq_len, dk, dv, mask, softmax_scale)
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
fn split_scratch_lens(n_head: usize, n_splits: usize, dv: usize) -> (usize, usize) {
    if n_splits > 1 {
        ((n_head * n_splits * 2).max(2), (n_head * n_splits * dv).max(1))
    } else {
        (2, 1)
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_gqa_decode_split(
    dev: &candle_core::CudaDevice,
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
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
    let q = q.contiguous()?;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k_buf.storage_and_layout();
    let (vs, vl) = v_buf.storage_and_layout();
    let (Storage::Cuda(qs), Storage::Cuda(ks), Storage::Cuda(vs)) = (&*qs, &*ks, &*vs) else {
        bail!("expected CUDA storage for fused GQA decode attention");
    };
    let qv = qs.as_cuda_slice::<f32>()?.slice(ql.start_offset()..);
    let kv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
    let vv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
    let (need_ml, need_v) = split_scratch_lens(n_head, n_splits, dv);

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
        let kname = match pos_arg {
            GqaPosArg::Host(_) => "gqa_decode_split_f32",
            GqaPosArg::Device(_) => "gqa_decode_split_pos_f32",
        };
        let func = dev.get_or_load_func(kname, &kernels::MLP_OPS)?;
        let host_seq = match pos_arg {
            GqaPosArg::Host(seq_total) => seq_total,
            GqaPosArg::Device(_) => 0,
        };
        let mut args = func.builder();
        args.arg(&qv)
            .arg(&kv)
            .arg(&vv)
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
            .arg(&n_splits)
            .arg(&scale);
        // SAFETY: dimensions validated (`dk <= 256`, `dv <= 256`, `b == 1`, `seq_len == 1`).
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

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn cached_attention_cuda_decode_pos(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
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
    launch_gqa_decode_split(
        dev,
        q,
        k_buf,
        v_buf,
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
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn cached_attention_cuda_decode(
    q: &Tensor,
    k_buf: &Tensor,
    v_buf: &Tensor,
    scratch: &mut Option<CudaSplitScratch>,
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Result<Tensor> {
    let dev = q.device().as_cuda_device()?;
    let n_splits = if seq_total <= 128 {
        1
    } else {
        256usize
            .div_ceil(n_head)
            .clamp(2, 32)
            .min(seq_total.div_ceil(64))
            .max(1)
    };
    let (need_ml, need_v) = split_scratch_lens(n_head, n_splits, dv);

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
    launch_gqa_decode_split(
        dev,
        q,
        k_buf,
        v_buf,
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
    // Views over the cached rows: keys transposed to [b, n_kv, dk, seq_total],
    // values as stored, [b, n_kv, seq_total, dv].  The gemm backends take
    // these strides directly, so no copy of the cached context is made here.
    let k_cache = cache.k.narrow(2, 0, seq_total)?.transpose(2, 3)?;
    let v_rows = cache.v.narrow(2, 0, seq_total)?;

    // Scaled dot-product attention over the whole cached context.
    let q = q.contiguous()?.reshape((b, n_kv, rep * seq_len, dk))?;
    let scores = (q.matmul(&k_cache)? * softmax_scale)?.reshape((b, n_head, seq_len, seq_total))?;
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
    let ctx = v_cache.matmul(&probs.transpose(2, 3)?.contiguous()?)?; // [b, n_kv, dv, rep*seq]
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
    k_buf: &Tensor,
    v_buf: &Tensor,
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Option<Result<Tensor>> {
    use candle_core::CpuStorage;

    if n_kv == 0 || n_head == 0 || n_head % n_kv != 0 || seq_total == 0 {
        return None;
    }
    let rep = n_head / n_kv;
    let out = {
        let (q_s, q_l) = q.storage_and_layout();
        let (k_s, k_l) = k_buf.storage_and_layout();
        let (v_s, v_l) = v_buf.storage_and_layout();
        let Storage::Cpu(CpuStorage::F32(q_data)) = &*q_s else {
            return None;
        };
        let Storage::Cpu(CpuStorage::F32(k_data)) = &*k_s else {
            return None;
        };
        let Storage::Cpu(CpuStorage::F32(v_data)) = &*v_s else {
            return None;
        };
        if !k_l.is_contiguous() || !v_l.is_contiguous() {
            return None;
        }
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
        let k_off = k_l.start_offset();
        let v_off = v_l.start_offset();
        let k_kv_stride = k_cap * dk;
        let v_kv_stride = v_cap * dv;
        if k_off + n_kv * k_kv_stride > k_data.len() || v_off + n_kv * v_kv_stride > v_data.len() {
            return None;
        }

        let mut out = vec![0f32; n_head * dv];
        let out_ptr = crate::simd::DstPtr::new(&mut out);
        let dot = crate::simd::dot_fn();
        let axpy = crate::simd::axpy_fn();
        let parallel = n_kv > 1 && seq_total.saturating_mul(n_kv).saturating_mul(dk + dv) >= 65_536;

        crate::simd::for_each_head(n_kv, parallel, |kv| {
            let k_kv = &k_data[k_off + kv * k_kv_stride..k_off + kv * k_kv_stride + seq_total * dk];
            let v_kv = &v_data[v_off + kv * v_kv_stride..v_off + kv * v_kv_stride + seq_total * dv];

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
                    let k_row = &k_kv[t * dk..(t + 1) * dk];
                    scores[t] = dot(q_row, k_row) * scale;
                }
            } else {
                for t in 0..seq_total {
                    let k_row = &k_kv[t * dk..(t + 1) * dk];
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
                        let v_row = &v_kv[t * dv..(t + 1) * dv];
                        axpy(out_h, p, v_row);
                    }
                }
            } else {
                for t in 0..seq_total {
                    let v_row = &v_kv[t * dv..(t + 1) * dv];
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

impl SeqKvCache {
    /// Create a cache sized for `k_new`/`v_new` (`[b, n_kv, seq, d]`); the
    /// caller appends positions through [`Self::append`].
    pub fn new(k_new: &Tensor, v_new: &Tensor) -> Result<Self> {
        let (b, n_kv, seq, dk) = k_new.dims4()?;
        let (_, _, _, dv) = v_new.dims4()?;
        let dev = k_new.device();
        let cap = (seq * 2).max(KV_CACHE_MIN_CAP);
        Ok(Self {
            k: Tensor::zeros((b, n_kv, cap, dk), k_new.dtype(), dev)?,
            v: Tensor::zeros((b, n_kv, cap, dv), v_new.dtype(), dev)?,
            len: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
        })
    }

    /// The number of cached positions (the rows attention reads).
    pub fn len(&self) -> usize {
        self.len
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
        if b == 1
            && seq == 1
            && k_new.device().is_cuda()
            && k_new.dtype() == candle_core::DType::F32
            && v_new.dtype() == candle_core::DType::F32
            && self.k.dtype() == candle_core::DType::F32
            && self.v.dtype() == candle_core::DType::F32
            && self.k.is_contiguous()
            && self.v.is_contiguous()
        {
            self.append_single_row_cuda(&k_new, &v_new, n_kv, cap, dk, vd)?;
            self.len += 1;
            return Ok(());
        }
        copy_rows(&k_new, seq, &self.k, cap, self.len, seq)?;
        copy_rows(&v_new, seq, &self.v, cap, self.len, seq)?;
        self.len += seq;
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
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let dst_row = self.len;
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
            bail!("expected CUDA storage for kv_append_f32");
        };
        let ksv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
        let vsv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
        let mut kdv = kds.as_cuda_slice_mut::<f32>()?.slice_mut(kdl.start_offset()..);
        let mut vdv = vds.as_cuda_slice_mut::<f32>()?.slice_mut(vdl.start_offset()..);
        let func = dev.get_or_load_func("kv_append_f32", &kernels::MLP_OPS)?;
        let total = (n_kv * dk.max(dv)) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let mut args = func.builder();
        args.arg(&ksv)
            .arg(&vsv)
            .arg(&mut kdv)
            .arg(&mut vdv)
            .arg(&n_kv)
            .arg(&cap)
            .arg(&dst_row)
            .arg(&dk)
            .arg(&dv);
        // SAFETY: shapes validated in `append` and capacity >= dst_row + 1.
        unsafe { args.launch(cfg) }.w()?;
        Ok(())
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
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let (b, n_kv, seq, dk) = k_new.dims4()?;
        let dv = v_new.dim(3)?;
        let cap = self.k.dim(2)?;
        if b != 1 || seq != 1 {
            bail!("append_single_row_cuda_pos requires b == 1, seq == 1");
        }
        let k_new = k_new.contiguous()?;
        let v_new = v_new.contiguous()?;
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
            bail!("expected CUDA storage for kv_append_pos_f32");
        };
        let ksv = ks.as_cuda_slice::<f32>()?.slice(kl.start_offset()..);
        let vsv = vs.as_cuda_slice::<f32>()?.slice(vl.start_offset()..);
        let mut kdv = kds.as_cuda_slice_mut::<f32>()?.slice_mut(kdl.start_offset()..);
        let mut vdv = vds.as_cuda_slice_mut::<f32>()?.slice_mut(vdl.start_offset()..);
        let func = dev.get_or_load_func("kv_append_pos_f32", &kernels::MLP_OPS)?;
        let total = (n_kv * dk.max(dv)) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let mut args = func.builder();
        args.arg(&ksv)
            .arg(&vsv)
            .arg(&mut kdv)
            .arg(&mut vdv)
            .arg(&n_kv)
            .arg(&cap)
            .arg(pos_dev)
            .arg(&dk)
            .arg(&dv);
        // SAFETY: caller reserved `cap >= *pos_dev + 1`.
        unsafe { args.launch(cfg) }.w()?;
        Ok(())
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
        Ok(Self {
            k: rows(&self.k)?,
            v: rows(&self.v)?,
            len: keep,
            #[cfg(feature = "cuda")]
            split_scratch: None,
        })
    }

    /// Reallocate the buffers with room for `needed` rows (geometric
    /// growth), carrying the cached rows over.
    fn grow(&mut self, needed: usize) -> Result<()> {
        let (b, n_kv, old_cap, dk) = self.k.dims4()?;
        let (_, _, _, dv) = self.v.dims4()?;
        let cap = needed.max(old_cap * 2);
        let dev = self.k.device();
        let (dt_k, dt_v) = (self.k.dtype(), self.v.dtype());
        let k = Tensor::zeros((b, n_kv, cap, dk), dt_k, dev)?;
        let v = Tensor::zeros((b, n_kv, cap, dv), dt_v, dev)?;
        copy_rows(&self.k, old_cap, &k, cap, 0, self.len)?;
        copy_rows(&self.v, old_cap, &v, cap, 0, self.len)?;
        self.k = k;
        self.v = v;
        Ok(())
    }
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
    use candle_core::DType;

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
            len: 0,
            #[cfg(feature = "cuda")]
            split_scratch: None,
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

    #[cfg(feature = "cuda")]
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
                    len: target_len,
                    #[cfg(feature = "cuda")]
                    split_scratch: None,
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
            &q, &k, &v, &mut scratch, n_head, n_kv, 32, dk, dv, scale,
        )?;
        let after_small = CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.get());
        assert_eq!(after_small, 1, "expected 1 allocation for small context");

        // Above split threshold (n_splits == 5): must grow and replace the cached slot.
        let _ = cached_attention_cuda_decode(
            &q, &k, &v, &mut scratch, n_head, n_kv, 257, dk, dv, scale,
        )?;
        let after_grow = CUDA_SPLIT_SCRATCH_ALLOCS.with(|c| c.get());
        assert_eq!(after_grow, 2, "expected 1 growth allocation across split threshold");

        // Next call at larger seq_total with the same n_splits (5) must reuse the grown slot.
        let _ = cached_attention_cuda_decode(
            &q, &k, &v, &mut scratch, n_head, n_kv, 300, dk, dv, scale,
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
                &inputs[0].0, &inputs[0].1, &inputs[0].2, &mut ref_scratch, n_head, n_kv, seq_total, dk, dv, scale,
            )?
            .to_device(&cpu)?,
            cached_attention_cuda_decode(
                &inputs[1].0, &inputs[1].1, &inputs[1].2, &mut ref_scratch, n_head, n_kv, seq_total, dk, dv, scale,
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
                            &q, &k, &v, &mut scratch, n_head, n_kv, seq_total, dk, dv, scale,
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
