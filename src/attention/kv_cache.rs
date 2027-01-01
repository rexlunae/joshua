use candle_core::backend::BackendStorage;
use candle_core::{bail, CpuStorage, DType, Device, Layout, Result, Storage, Tensor};

use crate::kv_compress::{q8_blocks, KvCacheType};
#[cfg(feature = "cuda")]
use super::cuda::{CudaSplitScratch, GqaPosArg};
use super::cpu::kv_rows;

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
    pub(super) k: Tensor, // [b, n_kv, cap, dk]
    pub(super) v: Tensor, // [b, n_kv, cap, dv]
    /// Q8 scales, `[b, n_kv, cap, q8_blocks(d)]` f32; `None` otherwise.
    pub(super) k_scale: Option<Tensor>,
    pub(super) v_scale: Option<Tensor>,
    /// The storage format actually in use.
    pub(super) ty: KvCacheType,
    pub(super) len: usize,
    /// Unpadded row count used as the doubling base on the first `grow()` after
    /// `fork_with_headroom`, so restore headroom never inflates subsequent
    /// reallocations (`0` means double `old_cap` as usual).
    pub(super) grow_base: usize,
    #[cfg(feature = "cuda")]
    pub(super) split_scratch: Option<CudaSplitScratch>,
    #[cfg(feature = "vulkan")]
    pub(super) vulkan_split_scratch: Option<candle_core::vulkan_backend::VulkanSplitScratch>,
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
            grow_base: self.grow_base,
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
pub(super) const KV_CACHE_MIN_CAP: usize = 16;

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
    fork_kv_with_headroom(kv_cache, keep, device, 0)
}

/// Default headroom added when restoring a compact snapshot onto the active
/// compute device so the first suffix prompt / decode tokens do not immediately
/// trigger [`SeqKvCache::grow`].
pub(crate) fn restore_headroom(keep: usize) -> usize {
    if keep == 0 {
        0
    } else {
        (keep / 4).clamp(64, 512)
    }
}

/// Like [`fork_kv`], reserving `headroom` extra rows beyond `keep` in the
/// destination buffers on `device`.
pub fn fork_kv_with_headroom(
    kv_cache: &KvCache,
    keep: usize,
    device: &Device,
    headroom: usize,
) -> Result<KvCache> {
    match kv_cache {
        Some(cache) if keep > 0 => cache.fork_with_headroom(keep, device, headroom).map(Some),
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
        let supported_dev = crate::kv_compress::device_supports_kv_cache_type(dev, ty);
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
            grow_base: 0,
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

    #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
    fn require_q8_scales(&self) -> Result<(&Tensor, &Tensor)> {
        let k_sc = self
            .k_scale
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing k_scale".into()))?;
        let v_sc = self
            .v_scale
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("Q8 KV cache missing v_scale".into()))?;
        Ok((k_sc, v_sc))
    }

    /// The cached keys `[b, n_kv, len, dk]` and values `[b, n_kv, len, dv]`
    /// as f32: views of the buffers for an f32 cache, an expanded copy for a
    /// compressed one (dequantized on device for CUDA Q8 caches).
    pub(super) fn f32_rows(&self) -> Result<(Tensor, Tensor)> {
        let seq = self.len;
        if !self.ty.is_compressed() {
            return Ok((self.k.narrow(2, 0, seq)?, self.v.narrow(2, 0, seq)?));
        }
        #[cfg(feature = "cuda")]
        if self.ty == KvCacheType::Q8 && self.k.device().is_cuda() {
            let (k_sc, v_sc) = self.require_q8_scales()?;
            return Ok((
                Self::dequant_q8_cuda(&self.k, k_sc, seq)?,
                Self::dequant_q8_cuda(&self.v, v_sc, seq)?,
            ));
        }
        #[cfg(feature = "metal")]
        if self.ty == KvCacheType::Q8 && self.k.device().is_metal() {
            let (k_sc, v_sc) = self.require_q8_scales()?;
            return Ok((
                Self::dequant_q8_metal(&self.k, k_sc, seq)?,
                Self::dequant_q8_metal(&self.v, v_sc, seq)?,
            ));
        }
        #[cfg(feature = "vulkan")]
        if self.ty == KvCacheType::Q8 && self.k.device().is_vulkan() {
            let (k_sc, v_sc) = self.require_q8_scales()?;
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
    /// `device`, with buffers of `keep + headroom` rows (`headroom == 0`
    /// keeps snapshots compact; restoring onto a compute device passes
    /// [`restore_headroom`] so the first appended token skips `grow()`).
    fn fork_with_headroom(&self, keep: usize, device: &Device, headroom: usize) -> Result<Self> {
        let keep = keep.min(self.len);
        let cap = keep.saturating_add(headroom);
        let rows = |t: &Tensor| -> Result<Tensor> {
            let (b, n_kv, src_cap, d) = t.dims4()?;
            if headroom == 0 {
                // Fresh buffers of exactly `keep` rows, sharing nothing with
                // the live cache, which is written in place.
                let rows = compact_copy(&t.narrow(2, 0, keep)?)?;
                return if rows.device().same_device(device) {
                    Ok(rows)
                } else {
                    rows.to_device(device)
                };
            }
            let dst = Tensor::zeros((b, n_kv, cap, d), t.dtype(), device)?;
            if t.device().same_device(device) {
                copy_rows(t, src_cap, &dst, cap, 0, keep)?;
            } else {
                let on_dev = if src_cap == keep && t.is_contiguous() {
                    t.to_device(device)?
                } else {
                    compact_copy(&t.narrow(2, 0, keep)?)?.to_device(device)?
                };
                copy_rows(&on_dev, keep, &dst, cap, 0, keep)?;
            }
            Ok(dst)
        };
        let scales = |t: &Option<Tensor>| t.as_ref().map(rows).transpose();
        Ok(Self {
            k: rows(&self.k)?,
            v: rows(&self.v)?,
            k_scale: scales(&self.k_scale)?,
            v_scale: scales(&self.v_scale)?,
            ty: self.ty,
            len: keep,
            grow_base: if headroom > 0 { keep } else { 0 },
            #[cfg(feature = "cuda")]
            split_scratch: None,
            #[cfg(feature = "vulkan")]
            vulkan_split_scratch: None,
        })
    }

    /// Reallocate the buffers with room for `needed` rows (geometric
    /// growth), carrying the cached rows over.
    pub(super) fn grow(&mut self, needed: usize) -> Result<()> {
        let (b, n_kv, old_cap, dk) = self.k.dims4()?;
        let (vb, vn_kv, old_v_cap, dv) = self.v.dims4()?;
        if vb != b || vn_kv != n_kv || old_v_cap != old_cap {
            bail!(
                "KV cache capacity mismatch in grow: k={:?}, v={:?}",
                self.k.dims(),
                self.v.dims()
            );
        }
        let base = if self.grow_base > 0 {
            self.grow_base
        } else {
            old_cap
        };
        let cap = needed.max(base * 2);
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
        self.grow_base = 0;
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
pub(super) fn copy_rows(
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
    fn effective_kv_cache_type_matches_requested_on_cpu() -> Result<()> {
        let dev = Device::Cpu;
        let k = Tensor::zeros((1, 2, 4, 8), DType::F32, &dev)?;
        let v = Tensor::zeros((1, 2, 4, 8), DType::F32, &dev)?;
        for ty in [KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
            let cache = SeqKvCache::new_typed(&k, &v, ty)?;
            assert_eq!(cache.cache_type(), ty);
        }
        // Non-F32 input rows fall back to F32 storage.
        let k_f16 = Tensor::zeros((1, 2, 4, 8), DType::F16, &dev)?;
        let v_f16 = Tensor::zeros((1, 2, 4, 8), DType::F16, &dev)?;
        let fallback = SeqKvCache::new_typed(&k_f16, &v_f16, KvCacheType::Q8)?;
        assert_eq!(fallback.cache_type(), KvCacheType::F32);
        Ok(())
    }

    #[test]
    fn fork_with_headroom_avoids_grow_on_append_while_fork_stays_compact() -> Result<()> {
        let dev = Device::Cpu;
        let k = Tensor::randn(0f32, 1.0, (1, 2, 16, 8), &dev)?;
        let v = Tensor::randn(0f32, 1.0, (1, 2, 16, 8), &dev)?;
        let mut live = SeqKvCache::new_typed(&k, &v, KvCacheType::F32)?;
        live.append(&k, &v)?;
        let kv = Some(live);

        let compact = fork_kv(&kv, 10, &dev)?.expect("compact fork");
        assert_eq!(compact.len, 10);
        assert_eq!(compact.k.dim(2)?, 10);

        let hr = restore_headroom(10);
        assert!(hr >= 64);
        let mut restored = fork_kv_with_headroom(&kv, 10, &dev, hr)?.expect("headroom fork");
        assert_eq!(restored.len, 10);
        assert_eq!(restored.k.dim(2)?, 10 + hr);

        let k_ptr_before = {
            let (s, _) = restored.k.storage_and_layout();
            let Storage::Cpu(CpuStorage::F32(data)) = &*s else {
                unreachable!()
            };
            data.as_ptr()
        };
        let one_k = Tensor::randn(0f32, 1.0, (1, 2, 1, 8), &dev)?;
        let one_v = Tensor::randn(0f32, 1.0, (1, 2, 1, 8), &dev)?;
        restored.append(&one_k, &one_v)?;
        assert_eq!(restored.len, 11);
        assert_eq!(restored.k.dim(2)?, 10 + hr);
        let k_ptr_after = {
            let (s, _) = restored.k.storage_and_layout();
            let Storage::Cpu(CpuStorage::F32(data)) = &*s else {
                unreachable!()
            };
            data.as_ptr()
        };
        assert_eq!(k_ptr_before, k_ptr_after, "append should not reallocate");

        // Overflowing restore headroom must grow from the unpadded `keep` base,
        // never doubling the reserved headroom rows.
        let mut big_live = SeqKvCache::new_typed(
            &Tensor::zeros((1, 2, 2048, 8), DType::F32, &dev)?,
            &Tensor::zeros((1, 2, 2048, 8), DType::F32, &dev)?,
            KvCacheType::F32,
        )?;
        big_live.len = 2048;
        let big_kv = Some(big_live);
        let mut compact_2k = fork_kv(&big_kv, 2048, &dev)?.expect("compact 2k fork");
        let hr_2k = restore_headroom(2048);
        assert_eq!(hr_2k, 512);
        let mut restored_2k =
            fork_kv_with_headroom(&big_kv, 2048, &dev, hr_2k)?.expect("headroom 2k fork");
        assert_eq!(restored_2k.k.dim(2)?, 2560);
        let suffix_k = Tensor::zeros((1, 2, hr_2k + 1, 8), DType::F32, &dev)?;
        let suffix_v = Tensor::zeros((1, 2, hr_2k + 1, 8), DType::F32, &dev)?;
        compact_2k.append(&suffix_k, &suffix_v)?;
        restored_2k.append(&suffix_k, &suffix_v)?;
        assert_eq!(compact_2k.k.dim(2)?, 4096);
        assert_eq!(restored_2k.k.dim(2)?, 4096);
        Ok(())
    }
}

