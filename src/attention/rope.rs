#[cfg(feature = "cuda")]
use candle_core::Storage;
use candle_core::{bail, Device, Result, Tensor, D};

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
    pub(super) sin: Tensor, // [max_seq, n_rot / 2]
    pub(super) cos: Tensor,
    pub(super) style: RopeStyle,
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
        if x.device().is_cpu() && x.dtype() == candle_core::DType::F32 {
            if let Some(res) = self.apply_leading_cpu(x, offset, n_rot, d) {
                return res;
            }
        }
        if n_rot >= d {
            return self.apply(x, offset);
        }
        let rot = self.apply(&x.narrow(D::Minus1, 0, n_rot)?, offset)?;
        let pass = x.narrow(D::Minus1, n_rot, d - n_rot)?.contiguous()?;
        Tensor::cat(&[&rot, &pass], D::Minus1)
    }

    /// Single-pass CPU RoPE (full or partial `n_rot <= d`) writing directly
    /// into one output buffer with zero intermediate `narrow`/`contiguous`/`cat`
    /// allocations and no wakeup on Candle's global Rayon pool.
    fn apply_leading_cpu(&self, x: &Tensor, offset: usize, n_rot: usize, d: usize) -> Option<Result<Tensor>> {
        use candle_core::{CpuStorage, DType, Storage};
        if !x.is_contiguous() || !self.cos.is_contiguous() || !self.sin.is_contiguous() {
            return None;
        }
        if self.cos.dtype() != DType::F32 || self.sin.dtype() != DType::F32 {
            return None;
        }
        let (b, heads, seq, hd) = x.dims4().ok()?;
        if hd != d || n_rot > d || !n_rot.is_multiple_of(2) {
            return None;
        }
        let half = n_rot / 2;
        let max_seq = self.cos.dim(0).ok()?;
        if offset.checked_add(seq)? > max_seq {
            return None;
        }
        let out = {
            let (xs, xl) = x.storage_and_layout();
            let (cs, cl) = self.cos.storage_and_layout();
            let (ss, sl) = self.sin.storage_and_layout();
            let (
                Storage::Cpu(CpuStorage::F32(xdata)),
                Storage::Cpu(CpuStorage::F32(cdata)),
                Storage::Cpu(CpuStorage::F32(sdata)),
            ) = (&*xs, &*cs, &*ss)
            else {
                return None;
            };
            let xoff = xl.start_offset();
            let coff = cl.start_offset();
            let soff = sl.start_offset();
            let n_rows = b * heads * seq;
            let style = self.style;
            let mut out = vec![0f32; n_rows * d];
            let out_ptr = crate::simd::DstPtr::new(&mut out);
            let run_row = |row: usize| {
                let t = row % seq;
                let pos = offset + t;
                let src = &xdata[xoff + row * d..xoff + (row + 1) * d];
                // SAFETY: each row writes a disjoint `d`-element slice.
                let dst = unsafe { out_ptr.slice_mut(row * d, d) };
                let cos = &cdata[coff + pos * half..coff + (pos + 1) * half];
                let sin = &sdata[soff + pos * half..soff + (pos + 1) * half];
                dst.copy_from_slice(src);
                apply_rope_row_inplace(dst, cos, sin, style);
            };
            if n_rows * d < 32_768 {
                for row in 0..n_rows {
                    run_row(row);
                }
            } else {
                crate::simd::dispatch_indexed(n_rows, run_row);
            }
            out
        };
        Some(Tensor::from_vec(out, (b, heads, seq, d), x.device()))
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

/// Apply RoPE rotation in place to the leading `2 * cos.len()` elements of `row`.
#[inline]
pub(super) fn apply_rope_row_inplace(
    row: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    style: RopeStyle,
) {
    let half = cos.len();
    debug_assert!(sin.len() == half && row.len() >= 2 * half);
    match style {
        RopeStyle::Neox => {
            for i in 0..half {
                let x0 = row[i];
                let x1 = row[i + half];
                let c = cos[i];
                let s = sin[i];
                row[i] = x0 * c - x1 * s;
                row[i + half] = x0 * s + x1 * c;
            }
        }
        RopeStyle::Interleaved => {
            for i in 0..half {
                let x0 = row[2 * i];
                let x1 = row[2 * i + 1];
                let c = cos[i];
                let s = sin[i];
                row[2 * i] = x0 * c - x1 * s;
                row[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

