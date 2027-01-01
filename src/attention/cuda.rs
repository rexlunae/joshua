use candle_core::{bail, DType, Result, Storage, Tensor};

use crate::kv_compress::{q8_blocks, KvCacheType};
use super::kv_cache::{KvCache, SeqKvCache};
use super::rope::{Rope, RopeStyle};
use super::{ensure_decode_qk_fused_cache, qk_norm_rope_inputs_eligible_on};

#[cfg(feature = "cuda")]
pub(super) fn q8_kv_scales(cache: &SeqKvCache) -> Option<(&Tensor, &Tensor)> {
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

#[cfg(feature = "cuda")]
pub(super) struct CudaSplitScratch {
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
    pub(super) static CUDA_SPLIT_SCRATCH_ALLOCS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(feature = "cuda")]
pub(super) fn split_scratch_lens(b: usize, n_head: usize, n_splits: usize, dv: usize) -> (usize, usize) {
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
pub(crate) fn select_gqa_decode_tile(b: usize, n_head: usize, n_kv: usize, seq_total: usize) -> usize {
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
pub(super) fn gqa_decode_grid_x(n_head: usize, n_kv: usize, g_tile: usize) -> usize {
    if g_tile <= 1 {
        n_head
    } else {
        let rep = n_head / n_kv;
        n_kv * rep.div_ceil(g_tile)
    }
}

/// Choose `n_splits` for single-request CUDA Graph decode so grouped-GQA CTAs
/// (`grid_x < n_head`) keep SMs saturated once `seq_total > 512`.
#[cfg(feature = "cuda")]
pub(crate) fn select_gqa_pos_splits(
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    is_q8: bool,
    max_splits: usize,
) -> usize {
    if seq_total <= 128 {
        return 1;
    }
    let g_tile = if is_q8 {
        1
    } else {
        select_gqa_decode_tile(1, n_head, n_kv, seq_total)
    };
    let grid_x = gqa_decode_grid_x(n_head, n_kv, g_tile).max(1);
    256usize.div_ceil(grid_x).clamp(2, max_splits)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn launch_gqa_decode_reduce(
    dev: &candle_core::CudaDevice,
    ml_buf: &candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    pv_buf: &candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    out: &mut candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    b: usize,
    n_head: usize,
    n_splits: usize,
    dv: usize,
) -> Result<()> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::{kernels, WrapErr};
    let (need_ml, need_v) = split_scratch_lens(b, n_head, n_splits, dv);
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
        .arg(out)
        .arg(&n_head)
        .arg(&n_splits)
        .arg(&dv);
    // SAFETY: `partial_ml` and `partial_v` populated by the preceding launch.
    unsafe { args.launch(cfg) }.w()?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_gqa_decode_split(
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
        (DType::F32, GqaPosArg::Device(_), 1, _) => ("gqa_decode_split_pos_f32", 1),
        (DType::F32, GqaPosArg::Device(_), 4, true) => ("gqa_decode_split_pos_g4_d128_f32", 4),
        (DType::F32, GqaPosArg::Device(_), 4, false) => ("gqa_decode_split_pos_g4_f32", 4),
        (DType::F32, GqaPosArg::Device(_), 8, true) => ("gqa_decode_split_pos_g8_d128_f32", 8),
        (DType::F32, GqaPosArg::Device(_), 8, false) => ("gqa_decode_split_pos_g8_f32", 8),
        (DType::F16, GqaPosArg::Device(_), 1, _) => ("gqa_decode_split_pos_f16", 1),
        (DType::F16, GqaPosArg::Device(_), 4, true) => ("gqa_decode_split_pos_g4_d128_f16", 4),
        (DType::F16, GqaPosArg::Device(_), 4, false) => ("gqa_decode_split_pos_g4_f16", 4),
        (DType::F16, GqaPosArg::Device(_), 8, true) => ("gqa_decode_split_pos_g8_d128_f16", 8),
        (DType::F16, GqaPosArg::Device(_), 8, false) => ("gqa_decode_split_pos_g8_f16", 8),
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
        macro_rules! launch_split {
            ($ty:ty) => {{
                let kv = ks.as_cuda_slice::<$ty>()?.slice(kl.start_offset()..);
                let vv = vs.as_cuda_slice::<$ty>()?.slice(vl.start_offset()..);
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
                // SAFETY: caller validated shapes, dtypes, and capacities (`dk/dv <= 256`, `seq_len == 1`).
                unsafe { args.launch(cfg) }.w()?;
            }};
        }
        match k_buf.dtype() {
            DType::F32 => launch_split!(f32),
            DType::F16 => launch_split!(half::f16),
            dt => bail!("unsupported KV cache dtype for fused GQA decode: {dt:?}"),
        }
    }
    if n_splits > 1 {
        launch_gqa_decode_reduce(dev, ml_buf, pv_buf, &mut out, b, n_head, n_splits, dv)?;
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
        launch_gqa_decode_reduce(dev, ml_buf, pv_buf, &mut out, 1, n_head, n_splits, dv)?;
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        candle_core::Shape::from((1, 1, n_head * dv)),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "cuda")]
pub(super) enum GqaPosArg<'a> {
    Host(usize),
    Device(&'a candle_core::cuda_backend::cudarc::driver::CudaSlice<u32>),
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
        256,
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
    let Some(cache) =
        ensure_decode_qk_fused_cache(kv_cache, ty, q_in, k_in, v_in, offset, n_kv, hd, false)?
    else {
        return Ok(None);
    };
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
    g_tile: usize,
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
            g_tile,
            n_splits,
            scale,
            ml_scratch,
            v_scratch,
        )
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_cuda_decode(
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
pub(super) const FLASH_ATTN_TC_MIN_SEQ: usize = 32;

#[cfg(feature = "cuda")]
pub(super) fn cuda_device_supports_flash_attn_tc(dev: &candle_core::CudaDevice) -> bool {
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
        "flash_attn_tc_prefill_f32_dk192_dv128",
        "flash_attn_tc_prefill_f16_d64",
        "flash_attn_tc_prefill_f16_d128",
        "flash_attn_tc_prefill_f16_d256",
        "flash_attn_tc_prefill_f16_dk192_dv128",
        "flash_attn_tc_prefill_q8_d64",
        "flash_attn_tc_prefill_q8_d128",
        "flash_attn_tc_prefill_q8_d256",
        "flash_attn_tc_prefill_q8_dk192_dv128",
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
pub(super) fn cached_attention_cuda_flash_tc_prefill(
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
    if !((dk == dv && matches!(dk, 64 | 128 | 256)) || (dk == 192 && dv == 128)) {
        bail!(
            "flash_attn_tc supports (dk, dv) in {{(64,64), (128,128), (256,256), (192,128)}}, got ({dk}, {dv})"
        );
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

    let kname: &str = match (is_q8, kv_dtype, dk, dv) {
        (true, _, 64, 64) => "flash_attn_tc_prefill_q8_d64",
        (true, _, 128, 128) => "flash_attn_tc_prefill_q8_d128",
        (true, _, 256, 256) => "flash_attn_tc_prefill_q8_d256",
        (true, _, 192, 128) => "flash_attn_tc_prefill_q8_dk192_dv128",
        (false, DType::F32, 64, 64) => "flash_attn_tc_prefill_f32_d64",
        (false, DType::F32, 128, 128) => "flash_attn_tc_prefill_f32_d128",
        (false, DType::F32, 256, 256) => "flash_attn_tc_prefill_f32_d256",
        (false, DType::F32, 192, 128) => "flash_attn_tc_prefill_f32_dk192_dv128",
        (false, DType::F16, 64, 64) => "flash_attn_tc_prefill_f16_d64",
        (false, DType::F16, 128, 128) => "flash_attn_tc_prefill_f16_d128",
        (false, DType::F16, 256, 256) => "flash_attn_tc_prefill_f16_d256",
        (false, DType::F16, 192, 128) => "flash_attn_tc_prefill_f16_dk192_dv128",
        _ => unreachable!(),
    };
    const WARPS: usize = 4;
    const BLOCK_M: usize = WARPS * 16;
    let rep = n_head / n_kv;
    let total_qr = seq_len * rep;
    let grid_x = total_qr.div_ceil(BLOCK_M) as u32;
    // D=64/128 and MLA (192, 128) keep Q in registers and overlap s_q with [s_k, s_v] (BC=64);
    // D=256 keeps s_q in smem and streams K then V through a shared [32, 256] tile (48 KiB).
    let shared_mem_bytes = if dk == 256 && dv == 256 {
        ((BLOCK_M + 32) * dk * std::mem::size_of::<u16>()) as u32
    } else {
        ((BLOCK_M * dk).max(64 * (dk + dv)) * std::mem::size_of::<u16>()) as u32
    };

    let func = dev.get_or_load_func(kname, &kernels::FLASH_ATTN_TC)?;
    // SAFETY: kernel writes every element in 0..seq_len * n_head * dv before use.
    let mut out = unsafe { dev.alloc::<f32>(seq_len * n_head * dv)? };
    let cfg = LaunchConfig {
        grid_dim: (grid_x, n_kv as u32, 1),
        block_dim: ((WARPS * 32) as u32, 1, 1),
        shared_mem_bytes,
    };
    let mut args = func.builder();
    args.arg(&qv);
    if let Some((k_scale, v_scale)) = kv_scales {
        let nb_k = q8_blocks(dk);
        let nb_v = q8_blocks(dv);
        debug_assert_eq!(nb_k, dk / 32);
        debug_assert_eq!(nb_v, dv / 32);
        if !k_scale.is_contiguous() || !v_scale.is_contiguous() {
            bail!("flash_attn_tc Q8 requires contiguous K and V scale tensors");
        }
        if k_scale.dims() != [k_buf.dim(0)?, n_kv, cap, nb_k]
            || v_scale.dims() != [v_buf.dim(0)?, n_kv, v_cap, nb_v]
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
        candle_core::Shape::from((1, seq_len, n_head * dv)),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(feature = "cuda")]
pub(super) fn should_use_cuda_flash_attn_tc(
    dev: &candle_core::CudaDevice,
    seq_len: usize,
    dk: usize,
    dv: usize,
) -> bool {
    seq_len >= FLASH_ATTN_TC_MIN_SEQ
        && ((dk == dv && matches!(dk, 64 | 128 | 256)) || (dk == 192 && dv == 128))
        && cuda_device_supports_flash_attn_tc(dev)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_cuda_flash_prefill(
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
            q, k_buf, v_buf, kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale,
        );
    }
    cached_attention_cuda_flash_scalar_prefill(
        q, k_buf, v_buf, kv_scales, n_head, n_kv, seq_len, offset, dk, dv, scale,
    )
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn cached_attention_cuda_flash_scalar_prefill(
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


impl SeqKvCache {
    #[cfg(feature = "cuda")]
    pub(super) fn dequant_q8_cuda(codes: &Tensor, scales: &Tensor, seq_total: usize) -> Result<Tensor> {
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

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_bulk_f16_cuda(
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

    #[cfg(feature = "cuda")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_bulk_q8_cuda(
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
    pub(super) fn launch_kv_append_q8_cuda(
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
    pub(super) fn append_single_row_cuda(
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

}
