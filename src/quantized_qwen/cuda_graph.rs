//! CUDA Graph capture and replay for dense single-token Qwen decode.
//!
//! Eliminates per-op CPU launch overhead (~300–400 kernel launches per decode
//! token on dense Qwen3) by capturing the full layer stack + output head on a
//! non-blocking CUDA stream, with position-indirect RoPE, KV append, and
//! FlashDecoding split-K attention reading the current token position from a
//! single device-side `u32`.
//!
//! Opt out with `JOSHUA_CUDA_GRAPH=0`. Re-captures only when KV buffers
//! reallocate (`SeqKvCache::grow`) or when crossing the split-K threshold
//! (`seq_total <= 128` vs `> 128`).

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::ThreadId;

use candle_core::cuda_backend::cudarc::cublas::CudaBlas;
use candle_core::cuda_backend::cudarc::driver::sys::{
    CUgraphInstantiate_flags_enum, CUstreamCaptureMode,
};
use candle_core::cuda_backend::cudarc::driver::{
    result as cuda_result, CudaGraph, CudaSlice, CudaStream, DevicePtr, DriverError,
};
use candle_core::cuda_backend::WrapErr;
use candle_core::op::BackpropOp;
use candle_core::quantized::QMatMul;
use candle_core::{CudaDevice, CudaStorage, DType, Module, Result, Shape, Storage, Tensor};
use candle_nn::ops::sigmoid;

use super::{
    cuda, per_head_norm, FeedForward, HeadNorm, LayerState, Mixer, Residual, Weight, Weights,
};
use crate::attention::{
    cached_attention_cuda_decode_pos, qk_norm_rope_kv_append_cuda_pos, truncate_kv,
};
use crate::cuda_argmax::{
    argmax_is_single_block, launch_argmax_f32_into_scratch, ArgmaxScratch, ARGMAX_INVALID_IDX,
};
use crate::kv_compress::KvCacheType;
use crate::native_session::FusedDecodeOut;

const MAX_SPLITS: usize = 32;

fn requested() -> bool {
    !matches!(std::env::var("JOSHUA_CUDA_GRAPH").as_deref(), Ok("0"))
}

fn linear_dims(w: &Weight) -> Option<(usize, usize)> {
    match w {
        Weight::Candle(QMatMul::QTensor(q)) => q.shape().dims2().ok(),
        Weight::Candle(QMatMul::Tensor(t)) | Weight::Candle(QMatMul::TensorF16(t)) => {
            t.dims2().ok()
        }
        _ => None,
    }
}

#[derive(Clone, PartialEq, Eq)]
struct KvKey {
    k_ptr: u64,
    v_ptr: u64,
    k_scale_ptr: u64,
    v_scale_ptr: u64,
    cap: usize,
    ty: KvCacheType,
}

#[derive(Clone, PartialEq, Eq)]
struct GraphKey {
    kv: Vec<KvKey>,
    n_splits: usize,
    greedy: bool,
}

struct Captured {
    key: GraphKey,
    graph: CudaGraph,
}

struct GraphState {
    // Keep `captured` first so `CudaGraph` is always dropped before the capture
    // stream and the fixed device buffers referenced by its nodes.
    captured: Option<Captured>,
    disabled: bool,
    warmed_threads: HashSet<ThreadId>,
    dev: CudaDevice,
    main_stream: Arc<CudaStream>,
    capture_stream: Arc<CudaStream>,
    capture_blas: Arc<CudaBlas>,
    pos_dev: CudaSlice<u32>,
    input_tensor: Tensor,
    logits_buf: CudaSlice<f32>,
    argmax: Option<ArgmaxScratch>,
    split_ml: CudaSlice<f32>,
    split_v: CudaSlice<f32>,
    hidden: usize,
    vocab: usize,
    max_n_head: usize,
    max_pos: usize,
}

fn is_transient_capture_invalidation(err: &candle_core::Error) -> bool {
    err.to_string().contains("CUDA_ERROR_STREAM_CAPTURE_INVALIDATED")
}

fn upload_on_stream(graph: &CudaGraph, stream: &CudaStream) -> std::result::Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    // SAFETY: `graph` stays alive for the call and targets `stream` on the same context.
    unsafe { cuda_result::graph::upload(graph.cu_graph_exec(), stream.cu_stream()) }
}

fn launch_on_stream(graph: &CudaGraph, stream: &CudaStream) -> std::result::Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    // SAFETY: caller ensures referenced buffers stay valid until `stream` completes.
    unsafe { cuda_result::graph::launch(graph.cu_graph_exec(), stream.cu_stream()) }
}

/// Captures and replays a full dense Qwen decode step as one CUDA Graph.
pub(super) struct CudaDecodeGraph {
    state: Mutex<GraphState>,
    replays: AtomicUsize,
}

impl Drop for GraphState {
    fn drop(&mut self) {
        let _ = self.main_stream.synchronize();
        let _ = self.capture_stream.synchronize();
        self.captured = None;
        candle_core::quantized::fast_mmvq::release_stream_workspace(
            &self.dev,
            &self.capture_stream,
        );
    }
}

// `CudaGraph` is not internally synchronized, and every access goes through
// `Mutex<GraphState>` so it is never shared across threads concurrently.
unsafe impl Send for GraphState {}

impl CudaDecodeGraph {
    pub(super) fn try_new(weights: &Weights) -> Option<Self> {
        if !requested() || !weights.device.is_cuda() || weights.streams != 1 {
            return None;
        }
        if !matches!(weights.norm, HeadNorm::Rms(_)) || weights.layers.is_empty() {
            return None;
        }
        let mut max_n_head = 0usize;
        let mut max_dv = 0usize;
        let mut max_pos = usize::MAX;
        for layer in &weights.layers {
            let Mixer::Attention(a) = &layer.mixer else {
                return None;
            };
            if a.qsa.is_some() || a.head_dim > 256 || !a.head_dim.is_multiple_of(2) {
                return None;
            }
            if !matches!(layer.residual, Residual::PreNorm { .. }) {
                return None;
            }
            if !matches!(layer.ffn, FeedForward::Dense(_)) {
                return None;
            }
            max_n_head = max_n_head.max(a.n_head);
            max_dv = max_dv.max(a.head_dim);
            max_pos = max_pos.min(a.rope.max_seq().ok()?);
        }
        let (vocab, hidden) = linear_dims(&weights.output.w)?;
        if max_n_head == 0 || max_dv == 0 || hidden == 0 || vocab == 0 {
            return None;
        }
        let dev = weights.device.as_cuda_device().ok()?;
        // Pre-existing slices with cudarc read/write events would record those
        // events into the captured graph and fail subsequent waits/drops.
        if dev.is_event_tracking() {
            return None;
        }
        // Keep stream capture on a private non-blocking stream so concurrent
        // requests sharing `dev`'s main stream never hit capture-mode errors.
        let capture_stream = dev.cuda_stream().context().new_stream().ok()?;
        let capture_blas = CudaDevice::new_cublas_for_stream(capture_stream.clone()).ok()?;
        let pos_dev = dev.alloc_zeros::<u32>(1).ok()?;
        let input_buf = dev.alloc_zeros::<f32>(hidden).ok()?;
        let input_tensor = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(input_buf, dev.clone())),
            Shape::from((1, 1, hidden)),
            BackpropOp::none(),
            false,
        );
        let logits_buf = dev.alloc_zeros::<f32>(vocab).ok()?;
        let argmax = if vocab < ARGMAX_INVALID_IDX as usize {
            ArgmaxScratch::new(dev).ok()
        } else {
            None
        };
        let split_ml = dev.alloc_zeros::<f32>((max_n_head * MAX_SPLITS * 2).max(2)).ok()?;
        let split_v = dev.alloc_zeros::<f32>((max_n_head * MAX_SPLITS * max_dv).max(1)).ok()?;
        // Pre-load kernels before stream capture (`cuModuleLoadData` is forbidden
        // while a stream is capturing).
        let mlp_ops = &candle_core::cuda_backend::kernels::MLP_OPS;
        for name in [
            "residual_add_rms_norm_f32",
            "qk_norm_rope_kv_append_pos_f32",
            "qk_norm_rope_kv_append_pos_f16",
            "rope_single_pos_f32",
            "kv_append_pos_f32",
            "kv_append_pos_f16",
            "kv_append_pos_q8",
            "gqa_decode_split_pos_f32",
            "gqa_decode_split_pos_f16",
            "gqa_decode_split_pos_q8",
            "gqa_decode_reduce_f32",
        ] {
            if dev.get_or_load_func(name, mlp_ops).is_err() {
                return None;
            }
        }
        if dev
            .get_or_load_func("swiglu_f32", &candle_core::cuda_backend::kernels::SWIGLU)
            .is_err()
        {
            return None;
        }
        let argmax_ptx = &candle_core::cuda_backend::kernels::ARGMAX;
        for name in ["argmax_f32_stage1", "argmax_f32_stage2"] {
            if dev.get_or_load_func(name, argmax_ptx).is_err() {
                return None;
            }
        }
        tracing::info!(
            "CUDA Graph decode enabled ({} layers, hidden={hidden}, vocab={vocab}, max_pos={max_pos})",
            weights.layers.len()
        );
        Some(Self {
            state: Mutex::new(GraphState {
                captured: None,
                disabled: false,
                warmed_threads: HashSet::new(),
                dev: dev.clone(),
                main_stream: dev.cuda_stream(),
                capture_stream,
                capture_blas,
                pos_dev,
                input_tensor,
                logits_buf,
                argmax,
                split_ml,
                split_v,
                hidden,
                vocab,
                max_n_head,
                max_pos,
            }),
            replays: AtomicUsize::new(0),
        })
    }

    #[cfg(test)]
    pub(super) fn replays(&self) -> usize {
        self.replays.load(Ordering::Relaxed)
    }

    pub(super) fn decode(
        &self,
        weights: &Weights,
        states: &mut [LayerState],
        xs: &Tensor,
        offset: usize,
    ) -> Result<Option<Tensor>> {
        match self.decode_inner(weights, states, xs, offset, false)? {
            Some(FusedDecodeOut::Logits(t)) => Ok(Some(t)),
            _ => Ok(None),
        }
    }

    /// Capture/replay a greedy decode step with in-graph `argmax_f32`, copying
    /// only 4 bytes D2H on finite logits. On non-finite sentinel (`u32::MAX`),
    /// rewinds KV cache length to `offset` and replays the non-greedy path so
    /// CPU `check_finite_logits` runs verbatim.
    pub(super) fn decode_greedy(
        &self,
        weights: &Weights,
        states: &mut [LayerState],
        xs: &Tensor,
        offset: usize,
    ) -> Result<Option<FusedDecodeOut>> {
        match self.decode_inner(weights, states, xs, offset, true)? {
            Some(FusedDecodeOut::Token(ARGMAX_INVALID_IDX)) => {
                for s in states.iter_mut() {
                    truncate_kv(&mut s.kv, offset);
                }
                Ok(self
                    .decode(weights, states, xs, offset)?
                    .map(FusedDecodeOut::Logits))
            }
            other => Ok(other),
        }
    }

    fn decode_inner(
        &self,
        weights: &Weights,
        states: &mut [LayerState],
        xs: &Tensor,
        offset: usize,
        greedy: bool,
    ) -> Result<Option<FusedDecodeOut>> {
        if crate::activation_trace::enabled() || offset == 0 || !xs.device().is_cuda() {
            return Ok(None);
        }
        if xs.dtype() != DType::F32 || states.len() != weights.layers.len() {
            return Ok(None);
        }
        let mut st = self
            .state
            .lock()
            .map_err(|_| candle_core::Error::Msg("CUDA graph mutex poisoned".into()))?;
        if st.disabled || offset >= st.max_pos || xs.dims() != [1, 1, st.hidden] {
            return Ok(None);
        }
        if greedy && st.argmax.is_none() {
            return Ok(None);
        }
        for s in states.iter() {
            match &s.kv {
                Some(c)
                    if c.len() == offset
                        && c.k().is_contiguous()
                        && c.v().is_contiguous()
                        && c.k().device().is_cuda()
                        && match c.cache_type() {
                            KvCacheType::F32 => {
                                c.k().dtype() == DType::F32 && c.v().dtype() == DType::F32
                            }
                            KvCacheType::F16 => {
                                c.k().dtype() == DType::F16 && c.v().dtype() == DType::F16
                            }
                            KvCacheType::Q8 => {
                                c.k().dtype() == DType::U8
                                    && c.v().dtype() == DType::U8
                                    && c.k_scale().is_some_and(|t| {
                                        t.dtype() == DType::F32
                                            && t.is_contiguous()
                                            && t.device().is_cuda()
                                    })
                                    && c.v_scale().is_some_and(|t| {
                                        t.dtype() == DType::F32
                                            && t.is_contiguous()
                                            && t.device().is_cuda()
                                    })
                            }
                        } => {}
                _ => return Ok(None),
            }
        }
        let dev = weights.device.as_cuda_device()?;
        let main_stream = dev.cuda_stream();

        let mut kv_sig = Vec::with_capacity(states.len());
        for s in states.iter_mut() {
            let c = s.kv.as_mut().expect("checked above");
            c.reserve(1)?;
            let cap = c.k().dim(2)?;
            let k_ptr = kv_ptr(c.k(), &main_stream)?;
            let v_ptr = kv_ptr(c.v(), &main_stream)?;
            let (k_scale_ptr, v_scale_ptr) = if c.cache_type() == KvCacheType::Q8 {
                (
                    kv_ptr(c.k_scale().expect("checked above"), &main_stream)?,
                    kv_ptr(c.v_scale().expect("checked above"), &main_stream)?,
                )
            } else {
                (0, 0)
            };
            kv_sig.push(KvKey {
                k_ptr,
                v_ptr,
                k_scale_ptr,
                v_scale_ptr,
                cap,
                ty: c.cache_type(),
            });
        }

        let n_splits = if offset + 1 <= 128 {
            1
        } else {
            256usize.div_ceil(st.max_n_head).clamp(2, MAX_SPLITS)
        };
        let key = GraphKey {
            kv: kv_sig,
            n_splits,
            greedy,
        };

        // Update device-side position and copy input into the fixed-address buffer.
        main_stream.memcpy_htod(&[offset as u32], &mut st.pos_dev).w()?;
        copy_tensor_to_tensor(dev, xs, &st.input_tensor, st.hidden)?;

        let tid = std::thread::current().id();
        if st.captured.as_ref().is_some_and(|c| c.key == key) {
            let graph = &st.captured.as_ref().unwrap().graph;
            launch_on_stream(graph, &main_stream).w()?;
            self.replays.fetch_add(1, Ordering::Relaxed);
        } else if !st.warmed_threads.contains(&tid) {
            // Order the private capture stream after `main_stream` so `pos_dev`,
            // `input_tensor`, and KV writes are visible to warmup kernels.
            let ev = main_stream.record_event(None).w()?;
            st.capture_stream.wait(&ev).w()?;
            // Run one eager decode step on the private capture stream with the
            // thread-local H2D param cache enabled so layout/stride vectors and
            // cuBLAS workspace exist on this thread/stream before capture.
            let cap_stream = st.capture_stream.clone();
            let cap_blas = st.capture_blas.clone();
            let _stream_guard = dev.push_capture_stream(cap_stream.clone(), cap_blas);
            let _htod_guard = dev.enable_cuda_graph_htod_cache();
            self.run_forward(dev, weights, states, &mut st, n_splits, greedy)?;
            cap_stream.synchronize().w()?;
            st.warmed_threads.insert(tid);
        } else {
            // Finish any previous graph replay before destroying and capturing
            // over the same buffers.
            if st.captured.is_some() {
                main_stream.synchronize().w()?;
                st.captured = None;
            }

            let mut captured = self.capture(dev, weights, states, &mut st, n_splits, greedy);
            if matches!(&captured, Err(e) if is_transient_capture_invalidation(e)) {
                captured = self.capture(dev, weights, states, &mut st, n_splits, greedy);
            }
            match captured {
                Ok(Some(graph)) => {
                    if let Err(e) = upload_on_stream(&graph, &main_stream)
                        .and_then(|()| launch_on_stream(&graph, &main_stream))
                    {
                        tracing::warn!("CUDA Graph upload/launch failed, disabling: {e}");
                        st.disabled = true;
                        return Ok(None);
                    }
                    st.captured = Some(Captured { key, graph });
                }
                Ok(None) => return Ok(None),
                Err(e) => {
                    tracing::warn!("CUDA Graph capture failed, falling back to eager decode: {e}");
                    st.disabled = true;
                    return Ok(None);
                }
            }
        }

        if greedy {
            let mut out = [0u32; 1];
            let single_block = argmax_is_single_block(st.vocab);
            let src = st.argmax.as_ref().expect("checked above").result_slice(single_block);
            main_stream.memcpy_dtoh(&src, &mut out).w()?;
            for s in states.iter_mut() {
                s.kv.as_mut().expect("checked above").advance(1);
            }
            return Ok(Some(FusedDecodeOut::Token(out[0])));
        }

        // Copy logits out into a fresh owned `[1, vocab]` CUDA tensor.
        let mut out_buf = unsafe { dev.alloc::<f32>(st.vocab)? };
        {
            let src = st.logits_buf.slice(0..st.vocab);
            let mut dst = out_buf.slice_mut(0..st.vocab);
            dev.memcpy_dtod(&src, &mut dst)?;
        }
        for s in states.iter_mut() {
            s.kv.as_mut().expect("checked above").advance(1);
        }
        Ok(Some(FusedDecodeOut::Logits(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out_buf, dev.clone())),
            Shape::from((1, st.vocab)),
            BackpropOp::none(),
            false,
        ))))
    }

    fn capture(
        &self,
        dev: &CudaDevice,
        weights: &Weights,
        states: &mut [LayerState],
        st: &mut GraphState,
        n_splits: usize,
        greedy: bool,
    ) -> Result<Option<CudaGraph>> {
        let cap_stream = st.capture_stream.clone();
        let cap_blas = st.capture_blas.clone();
        let _cap_gate = dev.acquire_capture_gate();
        let _stream_guard = dev.push_capture_stream(cap_stream.clone(), cap_blas);
        let _htod_guard = dev.enable_cuda_graph_htod_cache();

        if let Err(e) =
            cap_stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        {
            tracing::warn!("CUDA Graph begin_capture failed (non-capturable stream?): {e}");
            st.disabled = true;
            return Ok(None);
        }

        let body = self.run_forward(dev, weights, states, st, n_splits, greedy);

        let flags = CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
        let ended = cap_stream.end_capture(flags);
        if body.is_err() || !matches!(ended, Ok(Some(_))) {
            // Drain any stashed error recorded by Drop/SyncOnDrop during the
            // aborted capture so it does not poison subsequent CUDA calls.
            let _ = cap_stream.context().check_err();
        }
        match (body, ended) {
            (Ok(()), Ok(Some(graph))) => Ok(Some(graph)),
            (Err(e), _) => Err(e),
            (Ok(()), Ok(None)) => Ok(None),
            (Ok(()), Err(e)) => Err(candle_core::Error::wrap(e)),
        }
    }

    fn run_forward(
        &self,
        dev: &CudaDevice,
        weights: &Weights,
        states: &mut [LayerState],
        st: &mut GraphState,
        n_splits: usize,
        greedy: bool,
    ) -> Result<()> {
        let mut xs = st.input_tensor.clone();
        let mut next_normed: Option<Tensor> = None;
        let n_layers = weights.layers.len();
        for (idx, (layer, state)) in weights.layers.iter().zip(states.iter_mut()).enumerate() {
            let Residual::PreNorm { attn_norm, ffn_norm } = &layer.residual else {
                candle_core::bail!("CUDA Graph requires pre-norm residual");
            };
            let Mixer::Attention(a) = &layer.mixer else {
                candle_core::bail!("CUDA Graph requires dense attention");
            };
            let FeedForward::Dense(mlp) = &layer.ffn else {
                candle_core::bail!("CUDA Graph requires dense FFN");
            };

            let normed = match next_normed.take() {
                Some(n) => n,
                None => attn_norm.forward(&xs)?,
            };
            let (b, seq_len, _) = normed.dims3()?;
            let (q, k, v) = a.qkv.forward(&normed, None)?;
            let hd = a.head_dim;
            let (gate, q_head_stride) = if a.gated {
                let g = q
                    .reshape((b, seq_len, a.n_head, 2 * hd))?
                    .narrow(3, hd, hd)?
                    .reshape((b, seq_len, a.n_head * hd))?;
                (Some(g), 2 * hd)
            } else {
                (None, hd)
            };
            let kv = state.kv.as_mut().expect("checked above");
            let q_norm = a.q_norm.as_ref().map(|n| (n.weight(), n.eps() as f32));
            let k_norm = a.k_norm.as_ref().map(|n| (n.weight(), n.eps() as f32));
            let q = match qk_norm_rope_kv_append_cuda_pos(
                kv,
                &q,
                &k,
                &v,
                q_norm,
                k_norm,
                &a.rope,
                &st.pos_dev,
                a.n_head,
                a.n_kv_head,
                hd,
                q_head_stride,
            )? {
                Some(q_roped) => q_roped,
                None => {
                    let q = if a.gated {
                        q.reshape((b, seq_len, a.n_head, 2 * hd))?.narrow(3, 0, hd)?
                    } else {
                        q.reshape((b, seq_len, a.n_head, hd))?
                    };
                    let heads = |x: Tensor| -> Result<Tensor> { x.transpose(1, 2)?.contiguous() };
                    let mut q = heads(q)?;
                    let mut k = heads(k.reshape((b, seq_len, a.n_kv_head, hd))?)?;
                    let v = heads(v.reshape((b, seq_len, a.n_kv_head, hd))?)?;
                    if let Some(n) = &a.q_norm {
                        q = per_head_norm(n, &q)?;
                    }
                    if let Some(n) = &a.k_norm {
                        k = per_head_norm(n, &k)?;
                    }
                    let q = a.rope.apply_leading_cuda_pos(&q, &st.pos_dev)?;
                    let k = a.rope.apply_leading_cuda_pos(&k, &st.pos_dev)?;
                    kv.append_single_row_cuda_pos(&k, &v, &st.pos_dev)?;
                    q
                }
            };
            let kv_scales = match (kv.k_scale(), kv.v_scale()) {
                (Some(ks), Some(vs)) if kv.cache_type() == KvCacheType::Q8 => Some((ks, vs)),
                _ => None,
            };
            let mut ctx_out = cached_attention_cuda_decode_pos(
                &q,
                kv.k(),
                kv.v(),
                kv_scales,
                a.n_head,
                a.n_kv_head,
                &st.pos_dev,
                n_splits,
                hd,
                hd,
                a.scale as f32,
                &mut st.split_ml,
                &mut st.split_v,
            )?;
            if let Some(gate) = gate {
                ctx_out = (ctx_out * sigmoid(&gate)?)?;
            }
            let h = a.o.forward_lora(&ctx_out, None)?;
            let (xs_mid, ffn_in) = match cuda::residual_add_rms_norm(&xs, &h, ffn_norm)? {
                Some(pair) => pair,
                None => {
                    let s = (xs + h)?;
                    let n = ffn_norm.forward(&s)?;
                    (s, n)
                }
            };
            let ffn_out = mlp.forward_lora(&ffn_in, [None, None, None])?;
            let next_norm_mod = if idx + 1 < n_layers {
                match &weights.layers[idx + 1].residual {
                    Residual::PreNorm { attn_norm, .. } => attn_norm,
                    _ => candle_core::bail!("CUDA Graph requires pre-norm residual"),
                }
            } else {
                match &weights.norm {
                    HeadNorm::Rms(n) => n,
                    _ => candle_core::bail!("CUDA Graph requires RMS head norm"),
                }
            };
            let (xs_next, normed_next) =
                match cuda::residual_add_rms_norm(&xs_mid, &ffn_out, next_norm_mod)? {
                    Some(pair) => pair,
                    None => {
                        let s = (xs_mid + ffn_out)?;
                        let n = next_norm_mod.forward(&s)?;
                        (s, n)
                    }
                };
            xs = xs_next;
            next_normed = Some(normed_next);
        }
        let head_normed = next_normed.expect("non-empty layers").squeeze(1)?;
        let logits = weights.output.forward(&head_normed)?.to_dtype(DType::F32)?;
        if greedy {
            let scratch = st.argmax.as_mut().expect("checked greedy argmax scratch");
            if launch_argmax_f32_into_scratch(dev, &logits, scratch, true)?.is_none() {
                candle_core::bail!("CUDA Graph greedy argmax ineligible for logits shape/dtype");
            }
        } else {
            copy_tensor_to_slice(dev, &logits, &mut st.logits_buf, st.vocab)?;
        }
        Ok(())
    }
}

fn kv_ptr(t: &Tensor, stream: &CudaStream) -> Result<u64> {
    let (s, _) = t.storage_and_layout();
    let Storage::Cuda(s) = &*s else {
        candle_core::bail!("expected CUDA KV cache storage");
    };
    Ok(match t.dtype() {
        DType::F32 => s.as_cuda_slice::<f32>()?.device_ptr(stream).0,
        DType::F16 => s.as_cuda_slice::<half::f16>()?.device_ptr(stream).0,
        DType::U8 => s.as_cuda_slice::<u8>()?.device_ptr(stream).0,
        dt => candle_core::bail!("unsupported KV cache dtype for CUDA graph: {dt:?}"),
    })
}

fn copy_tensor_to_tensor(dev: &CudaDevice, src: &Tensor, dst: &Tensor, n: usize) -> Result<()> {
    let src = src.contiguous()?;
    let (ss, sl) = src.storage_and_layout();
    let (mut ds, dl) = dst.storage_mut_and_layout();
    let (Storage::Cuda(ss), Storage::Cuda(ds)) = (&*ss, &mut *ds) else {
        candle_core::bail!("expected CUDA f32 storage");
    };
    let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..sl.start_offset() + n);
    let mut dv = ds.as_cuda_slice_mut::<f32>()?.slice_mut(dl.start_offset()..dl.start_offset() + n);
    dev.memcpy_dtod(&sv, &mut dv)
}

fn copy_tensor_to_slice(
    dev: &CudaDevice,
    src: &Tensor,
    dst: &mut CudaSlice<f32>,
    n: usize,
) -> Result<()> {
    let src = src.contiguous()?;
    let (ss, sl) = src.storage_and_layout();
    let Storage::Cuda(ss) = &*ss else {
        candle_core::bail!("expected CUDA f32 storage");
    };
    let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..sl.start_offset() + n);
    let mut dv = dst.slice_mut(0..n);
    dev.memcpy_dtod(&sv, &mut dv)
}
