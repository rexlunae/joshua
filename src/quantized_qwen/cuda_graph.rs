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
use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::quantized::QMatMul;
use candle_core::{CudaDevice, CudaStorage, DType, Module, Result, Shape, Storage, Tensor};
use candle_nn::ops::sigmoid;

use super::{
    cuda, delta_cuda, hc_cuda_ready, l2_norm, per_head_norm, weight_is_cuda, Attention,
    DeltaMatrix, FeedForward, GatedDeltaNet, HeadNorm, Layer, LayerState, Mixer, Mlp, Moe,
    Residual, Weight, Weights,
};
use crate::attention::{
    cached_attention_cuda_decode_pos, qk_norm_rope_kv_append_cuda_pos, truncate_kv,
};
use crate::cuda_argmax::{
    argmax_is_single_block, launch_argmax_f32_into_scratch, ArgmaxScratch, ARGMAX_INVALID_IDX,
};
use crate::kv_compress::KvCacheType;
use crate::native_session::{FusedDecodeOut, LayerInput, LayerStack};

const MAX_SPLITS: usize = 32;

pub fn requested() -> bool {
    super::cuda_graph_requested()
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
    g_long: bool,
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
    captures: AtomicUsize,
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
        candle_core::quantized::fast_mmq::release_stream_workspace(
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
            "gqa_decode_split_pos_g4_d128_f32",
            "gqa_decode_split_pos_g4_f32",
            "gqa_decode_split_pos_g8_d128_f32",
            "gqa_decode_split_pos_g8_f32",
            "gqa_decode_split_pos_f16",
            "gqa_decode_split_pos_g4_d128_f16",
            "gqa_decode_split_pos_g4_f16",
            "gqa_decode_split_pos_g8_d128_f16",
            "gqa_decode_split_pos_g8_f16",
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
            captures: AtomicUsize::new(0),
        })
    }

    pub(super) fn replays(&self) -> usize {
        self.replays.load(Ordering::Relaxed)
    }

    pub(super) fn captures(&self) -> usize {
        self.captures.load(Ordering::Relaxed)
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
        let g_long = offset + 1 > 512;
        let key = GraphKey {
            kv: kv_sig,
            n_splits,
            g_long,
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
            self.run_forward(dev, weights, states, &mut st, n_splits, g_long, greedy)?;
            cap_stream.synchronize().w()?;
            st.warmed_threads.insert(tid);
        } else {
            // Finish any previous graph replay before destroying and capturing
            // over the same buffers.
            if st.captured.is_some() {
                main_stream.synchronize().w()?;
                st.captured = None;
            }

            let mut captured = self.capture(dev, weights, states, &mut st, n_splits, g_long, greedy);
            if matches!(&captured, Err(e) if is_transient_capture_invalidation(e)) {
                captured = self.capture(dev, weights, states, &mut st, n_splits, g_long, greedy);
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
                    self.captures.fetch_add(1, Ordering::Relaxed);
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
        g_long: bool,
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

        let body = self.run_forward(dev, weights, states, st, n_splits, g_long, greedy);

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
        g_long: bool,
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
            let kv = state.kv.as_mut().expect("checked above");
            let h = run_attn_pos(
                a,
                kv,
                &normed,
                &st.pos_dev,
                n_splits,
                g_long,
                &mut st.split_ml,
                &mut st.split_v,
            )?;
            let (xs_mid, ffn_in) = match crate::cuda_fusions::residual_add_rms_norm(&xs, &h, ffn_norm)? {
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
                match crate::cuda_fusions::residual_add_rms_norm(&xs_mid, &ffn_out, next_norm_mod)? {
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

#[allow(clippy::too_many_arguments)]
fn run_attn_pos(
    a: &Attention,
    kv: &mut crate::attention::SeqKvCache,
    normed: &Tensor,
    pos_dev: &CudaSlice<u32>,
    n_splits: usize,
    g_long: bool,
    split_ml: &mut CudaSlice<f32>,
    split_v: &mut CudaSlice<f32>,
) -> Result<Tensor> {
    let (b, seq_len, _) = normed.dims3()?;
    let (q, k, v) = a.qkv.forward(normed, None)?;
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
        pos_dev,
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
            let q = a.rope.apply_leading_cuda_pos(&q, pos_dev)?;
            let k = a.rope.apply_leading_cuda_pos(&k, pos_dev)?;
            kv.append_single_row_cuda_pos(&k, &v, pos_dev)?;
            q
        }
    };
    let kv_scales = match (kv.k_scale(), kv.v_scale()) {
        (Some(ks), Some(vs)) if kv.cache_type() == KvCacheType::Q8 => Some((ks, vs)),
        _ => None,
    };
    let n_splits = crate::attention::select_gqa_pos_splits(
        a.n_head,
        a.n_kv_head,
        if g_long {
            513
        } else if n_splits > 1 {
            129
        } else {
            1
        },
        kv_scales.is_some(),
        MAX_SPLITS,
    );
    let g_tile = if kv_scales.is_some() {
        1
    } else {
        crate::attention::select_gqa_decode_tile(
            1,
            a.n_head,
            a.n_kv_head,
            if g_long { 513 } else { 1 },
        )
    };
    let mut ctx_out = cached_attention_cuda_decode_pos(
        &q,
        kv.k(),
        kv.v(),
        kv_scales,
        a.n_head,
        a.n_kv_head,
        pos_dev,
        n_splits,
        g_tile,
        hd,
        hd,
        a.scale as f32,
        split_ml,
        split_v,
    )?;
    if let Some(gate) = gate {
        ctx_out = (ctx_out * sigmoid(&gate)?)?;
    }
    a.o.forward_lora(&ctx_out, None)
}

fn run_deltanet_inplace(
    d: &GatedDeltaNet,
    state: &mut super::DeltaState,
    xs: &Tensor,
) -> Result<Tensor> {
    let c = &d.ssm;
    let (b, t, h) = xs.dims3()?;
    if b != 1 || t != 1 {
        candle_core::bail!("CUDA Graph DeltaNet requires [1, 1, hidden]");
    }
    let x2 = xs.reshape((1, h))?;
    let (qkv, z) = d.project(&x2)?;
    let (beta, g) = d.gates(&x2)?;
    let mixed = delta_cuda::conv_inplace_t1(&qkv, &d.conv_w, &mut state.conv, c.conv_dim(), c.d_conv)?;
    let (kd, vd) = (c.key_dim(), c.value_dim());
    let (q, k) = if hc_cuda_ready(&mixed) && mixed.dims() == [1, c.conv_dim()] {
        let l2 = |offset: usize| -> Result<Tensor> {
            delta_cuda::l2(&mixed, 1, c.n_k_heads, c.head_k_dim, c.conv_dim(), offset, d.eps as f32)?
                .reshape((1, c.n_k_heads, c.head_k_dim))
        };
        (l2(0)?, l2(kd)?)
    } else {
        (
            l2_norm(&mixed.narrow(1, 0, kd)?.reshape((1, c.n_k_heads, c.head_k_dim))?, d.eps)?,
            l2_norm(&mixed.narrow(1, kd, kd)?.reshape((1, c.n_k_heads, c.head_k_dim))?, d.eps)?,
        )
    };
    let v = mixed.narrow(1, 2 * kd, vd)?;
    let DeltaMatrix::Cuda(ssm) = &mut state.ssm else {
        candle_core::bail!("CUDA Graph DeltaNet requires CUDA recurrent state");
    };
    let o = cuda::delta_rule_inplace(c, &q, &k, &v, &g, &beta, ssm, 1)?;
    let zo = z.reshape((1, c.n_v_heads, c.head_v_dim))?;
    if let Some(y) = delta_cuda::norm_gate(
        &o.reshape((c.n_v_heads, c.head_v_dim))?,
        d.norm.weight(),
        &zo.reshape((c.n_v_heads, c.head_v_dim))?,
        c.n_v_heads,
        c.head_v_dim,
        d.eps as f32,
        !d.sigmoid_gate,
    )? {
        return d.out.forward(&y.reshape((1, 1, vd))?);
    }
    let z = if d.sigmoid_gate {
        sigmoid(&zo)?
    } else {
        candle_nn::ops::silu(&zo)?
    };
    let o = (d.norm.forward(&o)? * z)?.reshape((1, 1, vd))?;
    d.out.forward(&o)
}

fn mlp_is_cuda_resident(m: &Mlp) -> bool {
    m.gate.as_ref().is_none_or(weight_is_cuda)
        && weight_is_cuda(&m.up)
        && weight_is_cuda(&m.down)
}

fn layer_graph_supported(layer: &Layer) -> bool {
    let res_ok = match &layer.residual {
        Residual::PreNorm { .. } => true,
        Residual::Hyper { attn, ffn, .. } => attn.is_cuda_resident() && ffn.is_cuda_resident(),
        Residual::Sandwich { .. } => false,
    };
    if !res_ok {
        return false;
    }
    let mixer_ok = match &layer.mixer {
        Mixer::Attention(a) => {
            let qkv_ok = match &a.qkv {
                super::Qkv::Fused { qkv, .. } => weight_is_cuda(&qkv.w),
                super::Qkv::Split { q, k, v } => {
                    weight_is_cuda(&q.w) && weight_is_cuda(&k.w) && weight_is_cuda(&v.w)
                }
            };
            qkv_ok
                && weight_is_cuda(&a.o.w)
                && a.head_dim > 0
                && a.head_dim <= 256
                && a.head_dim.is_multiple_of(2)
                && a.rope.max_seq().is_ok()
        }
        Mixer::DeltaNet(d) => {
            let in_ok = match &d.input {
                super::DeltaInput::Fused(w) | super::DeltaInput::Legacy(w) => weight_is_cuda(w),
                super::DeltaInput::Split { qkv, z } => weight_is_cuda(qkv) && weight_is_cuda(z),
            };
            let ba_ok = match &d.ba {
                super::BetaAlpha::Fused(w) | super::BetaAlpha::Cat(w) => weight_is_cuda(w),
                super::BetaAlpha::Split { beta, alpha } => {
                    weight_is_cuda(beta) && weight_is_cuda(alpha)
                }
            };
            in_ok
                && ba_ok
                && weight_is_cuda(&d.out)
                && d.ssm.d_conv >= 2
                && hc_cuda_ready(&d.conv_w)
                && hc_cuda_ready(&d.dt_bias)
                && hc_cuda_ready(&d.a)
        }
    };
    if !mixer_ok {
        return false;
    }
    match &layer.ffn {
        FeedForward::Dense(m) => mlp_is_cuda_resident(m),
        FeedForward::Moe(m) => {
            m.n_expert_used > 0
                && m.gate_t.device().is_cuda()
                && m.gate_bias.as_ref().is_none_or(|b| b.device().is_cuda())
                && m.shared.as_ref().is_none_or(|s| {
                    mlp_is_cuda_resident(&s.mlp)
                        && s.gate.as_ref().is_none_or(|g| g.device().is_cuda())
                })
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum SegmentKind {
    DeltaNet,
    DenseAttn,
    QsaDenseAttn,
    PostMixer,
}

#[derive(Clone, PartialEq, Eq)]
enum StateKey {
    Delta {
        conv_ptr: u64,
        ssm_ptr: u64,
    },
    Kv {
        k_ptr: u64,
        v_ptr: u64,
        k_scale_ptr: u64,
        v_scale_ptr: u64,
        cap: usize,
        ty: KvCacheType,
        n_splits: usize,
        g_long: bool,
    },
    None,
}

#[derive(Clone, PartialEq, Eq)]
struct LayerGraphKey {
    kind: SegmentKind,
    state: StateKey,
    include_route: bool,
    gpu_moe_dispatch: bool,
}

struct LayerCaptured {
    key: LayerGraphKey,
    graph: CudaGraph,
}

struct LayerGraphSlot {
    // Keep `captured` first so its `CudaGraph` drops before shared buffers.
    captured: Option<LayerCaptured>,
    warmed: HashSet<(ThreadId, SegmentKind, bool, bool)>,
    supported: bool,
    disabled: bool,
    max_pos: usize,
    n_head: usize,
}

struct HybridGraphState {
    // Keep `slots` and `head_graph` first so every `CudaGraph` drops before the
    // capture stream and fixed device buffers referenced by its nodes.
    slots: Vec<LayerGraphSlot>,
    head_graph: Option<CudaGraph>,
    head_warmed: HashSet<ThreadId>,
    head_supported: bool,
    head_disabled: bool,
    dev: CudaDevice,
    main_stream: Arc<CudaStream>,
    capture_stream: Arc<CudaStream>,
    capture_blas: Arc<CudaBlas>,
    pos_dev: CudaSlice<u32>,
    res_in: Tensor,
    h_in: Tensor,
    inject_in: Tensor,
    out_f32: CudaSlice<f32>,
    out_u32: CudaSlice<u32>,
    split_ml: CudaSlice<f32>,
    split_v: CudaSlice<f32>,
    moe_scratch: Option<cuda::GpuSlotScratch>,
    argmax: Option<ArgmaxScratch>,
    hidden: usize,
    vocab: usize,
    streams: usize,
    wide: usize,
}

impl Drop for HybridGraphState {
    fn drop(&mut self) {
        let _ = self.main_stream.synchronize();
        let _ = self.capture_stream.synchronize();
        self.head_graph = None;
        self.slots.clear();
        candle_core::quantized::fast_mmvq::release_stream_workspace(
            &self.dev,
            &self.capture_stream,
        );
        candle_core::quantized::fast_mmq::release_stream_workspace(
            &self.dev,
            &self.capture_stream,
        );
    }
}

// `CudaGraph` is not internally synchronized; all access goes through
// `Mutex<HybridGraphState>`.
unsafe impl Send for HybridGraphState {}

/// Packed layout of `out_f32` / `out_u32` written by a captured segment.
struct PackedLayout {
    wide: usize,
    hidden: usize,
    has_shared: bool,
    hc: usize,
    include_route: bool,
    gpu_moe_dispatch: bool,
    k: usize,
    n_expert: usize,
    is_moe: bool,
}

impl PackedLayout {
    fn f32_len(&self) -> usize {
        if !self.is_moe {
            return self.wide;
        }
        let mut n = self.wide + self.hidden;
        if self.gpu_moe_dispatch {
            // Prefix `[0..wide]` holds the in-graph all-hit layer output;
            // `[wide..]` holds fallback tensors (`res_mid`, `x2`, ...).
            n += self.wide;
        }
        if self.has_shared {
            n += self.hidden;
        }
        n += self.hc;
        n += if self.include_route {
            self.k
        } else {
            self.n_expert
        };
        n
    }

    fn u32_len(&self) -> usize {
        if self.is_moe && self.include_route {
            if self.gpu_moe_dispatch {
                1 + self.k
            } else {
                self.k
            }
        } else {
            0
        }
    }
}

enum SegmentOutput {
    Dense(Tensor),
    MoeHit {
        out: Tensor,
        ids: Vec<u32>,
    },
    Moe {
        res_mid: Tensor,
        x2: Tensor,
        shared: Option<Tensor>,
        inject_ffn: Option<Tensor>,
        topk_and_weights: Option<(Tensor, Tensor)>,
        miss_ids_and_weights: Option<(Vec<u32>, Tensor)>,
        scores: Option<Tensor>,
    },
}

/// Segment-level CUDA Graph capture/replay for hybrid/MoE/Hyper-Connection
/// Qwen decode (`Qwen4-35B-A3B`, `Qwen3.5-MoE`, `Qwen3-Next`, `Qwen3.5`).
pub(super) struct HybridCudaGraph {
    state: Mutex<HybridGraphState>,
    replays: AtomicUsize,
    captures: AtomicUsize,
}

impl HybridCudaGraph {
    pub(super) fn try_new(weights: &Weights) -> Option<Self> {
        if !requested() || !weights.device.is_cuda() || weights.layers.is_empty() {
            return None;
        }
        let dev = weights.device.as_cuda_device().ok()?;
        if dev.is_event_tracking() {
            return None;
        }
        let hidden = weights.tok_embeddings.hidden().ok()?;
        let streams = weights.streams;
        let wide = hidden.checked_mul(streams)?;
        if hidden == 0 || wide == 0 {
            return None;
        }

        let mut max_n_head = 0usize;
        let mut max_dv = 0usize;
        let mut max_k = 0usize;
        let mut max_n_expert = 0usize;
        let mut any_supported = false;
        let mut moe_slot_dims: Option<(usize, usize)> = None;
        let mut indirect_kernels: HashSet<&'static str> = HashSet::new();
        let mut slots = Vec::with_capacity(weights.layers.len());
        for layer in &weights.layers {
            let supported = layer_graph_supported(layer);
            any_supported |= supported;
            let (max_pos, n_head) = match &layer.mixer {
                Mixer::Attention(a) => {
                    if supported {
                        max_n_head = max_n_head.max(a.n_head);
                        max_dv = max_dv.max(a.head_dim);
                    }
                    (a.rope.max_seq().unwrap_or(0), a.n_head)
                }
                Mixer::DeltaNet(_) => (usize::MAX, 0),
            };
            if supported {
                if let FeedForward::Moe(m) = &layer.ffn {
                    max_k = max_k.max(m.n_expert_used);
                    max_n_expert = max_n_expert.max(m.experts.len());
                    if let Some(cache) = &m.gate_up_cache {
                        if cache.supports_gpu_slot_lookup(m.layer) {
                            if let Some((gu_k, down_k)) = cache.layer_indirect_kernels(m.layer) {
                                indirect_kernels.insert(gu_k);
                                indirect_kernels.insert(down_k);
                                moe_slot_dims = Some(cache.dims());
                            }
                        }
                    }
                }
            }
            slots.push(LayerGraphSlot {
                captured: None,
                warmed: HashSet::new(),
                supported,
                disabled: false,
                max_pos,
                n_head,
            });
        }
        if !any_supported {
            return None;
        }

        let (vocab, head_supported) = match linear_dims(&weights.output.w) {
            Some((v, h))
                if h == hidden
                    && v > 0
                    && v < ARGMAX_INVALID_IDX as usize
                    && weight_is_cuda(&weights.output.w)
                    && weights
                        .output
                        .b
                        .as_ref()
                        .is_none_or(|b| b.device().is_cuda())
                    && match &weights.norm {
                        HeadNorm::Rms(n) => n.weight().device().is_cuda(),
                        HeadNorm::Hyper(hm) => hm.is_cuda_resident(),
                    } =>
            {
                (v, true)
            }
            _ => (0, false),
        };

        let capture_stream = dev.cuda_stream().context().new_stream().ok()?;
        let capture_blas = CudaDevice::new_cublas_for_stream(capture_stream.clone()).ok()?;
        let pos_dev = dev.alloc_zeros::<u32>(1).ok()?;
        let res_in = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(
                dev.alloc_zeros::<f32>(wide).ok()?,
                dev.clone(),
            )),
            Shape::from((1, 1, wide)),
            BackpropOp::none(),
            false,
        );
        let h_in = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(
                dev.alloc_zeros::<f32>(hidden).ok()?,
                dev.clone(),
            )),
            Shape::from((1, 1, hidden)),
            BackpropOp::none(),
            false,
        );
        let inject_in = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(
                dev.alloc_zeros::<f32>(streams.max(1)).ok()?,
                dev.clone(),
            )),
            Shape::from((1, 1, streams.max(1))),
            BackpropOp::none(),
            false,
        );
        // Reserve room for optional in-graph all-hit output prefix `[0..wide]`
        // followed by fallback MoE tensors `[wide..]`.
        let out_f32_len = 2 * wide + 2 * hidden + streams + max_n_expert.max(max_k).max(1);
        let out_f32 = dev.alloc_zeros::<f32>(out_f32_len).ok()?;
        let out_u32 = dev.alloc_zeros::<u32>((1 + max_k).max(1)).ok()?;
        let split_ml = dev
            .alloc_zeros::<f32>((max_n_head * MAX_SPLITS * 2).max(2))
            .ok()?;
        let split_v = dev
            .alloc_zeros::<f32>((max_n_head * MAX_SPLITS * max_dv).max(1))
            .ok()?;

        // Pre-load all custom CUDA modules/kernels before any stream capture.
        let preload = [
            (&candle_core::cuda_backend::kernels::MLP_OPS, "residual_add_rms_norm_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "qk_norm_rope_kv_append_pos_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "qk_norm_rope_kv_append_pos_f16"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "silu_mul_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "mul_sigmoid_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "rope_single_pos_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "kv_append_pos_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "kv_append_pos_f16"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "kv_append_pos_q8"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_g4_d128_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_g4_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_g8_d128_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_g8_f32"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_f16"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_g4_d128_f16"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_g4_f16"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_g8_d128_f16"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_g8_f16"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_split_pos_q8"),
            (&candle_core::cuda_backend::kernels::MLP_OPS, "gqa_decode_reduce_f32"),
            (&candle_core::cuda_backend::kernels::SWIGLU, "swiglu_f32"),
            (&candle_core::cuda_backend::kernels::QWEN4HC, "qwen4hc_rms_w"),
            (&candle_core::cuda_backend::kernels::QWEN4HC, "qwen4hc_gate_mean"),
            (&candle_core::cuda_backend::kernels::QWEN4HC, "qwen4hc_combine"),
            (&candle_core::cuda_backend::kernels::QWEN4HC, "qwen4hc_silu_scale"),
            (&candle_core::cuda_backend::kernels::QWEN4HC, "qwen4hc_inject"),
            (&candle_core::cuda_backend::kernels::QWEN4DELTA, "qwen4delta_gates"),
            (&candle_core::cuda_backend::kernels::QWEN4DELTA, "qwen4delta_conv_inplace_t1"),
            (&candle_core::cuda_backend::kernels::QWEN4DELTA, "qwen4delta_l2"),
            (&candle_core::cuda_backend::kernels::QWEN4DELTA, "qwen4delta_norm_gate"),
            (&candle_core::cuda_backend::kernels::GATED_DELTA, "gated_delta_inplace_f32"),
            (&candle_core::cuda_backend::kernels::ROUTING_WEIGHTS, "routing_weights_f32"),
            (&candle_core::cuda_backend::kernels::SORT, "asort_desc_f32"),
        ];
        for (module, name) in preload {
            if dev.get_or_load_func(name, module).is_err() {
                return None;
            }
        }

        let argmax = if head_supported {
            let argmax_ptx = &candle_core::cuda_backend::kernels::ARGMAX;
            let loaded = dev.get_or_load_func("argmax_f32_stage1", argmax_ptx).is_ok()
                && dev.get_or_load_func("argmax_f32_stage2", argmax_ptx).is_ok();
            if loaded {
                ArgmaxScratch::new(dev).ok()
            } else {
                None
            }
        } else {
            None
        };
        let head_supported = head_supported && argmax.is_some();

        let moe_scratch = if let Some((rows, h)) = moe_slot_dims {
            let qptx = &candle_core::cuda_backend::kernels::QUANTIZED;
            let base_ok = [
                "quantize_q8_1",
                "routed_table_lookup",
                "routed_silu_mul_q8_1_pred",
                "routed_weighted_sum_f32_pred",
            ]
            .iter()
            .all(|name| dev.get_or_load_func(name, qptx).is_ok());
            let ind_ok = indirect_kernels
                .iter()
                .all(|name| dev.get_or_load_func(name, qptx).is_ok());
            if base_ok && ind_ok {
                cuda::GpuSlotScratch::new(dev, rows, h, max_k).ok()
            } else {
                None
            }
        } else {
            None
        };

        let supported_layers = slots.iter().filter(|s| s.supported).count();
        tracing::info!(
            "Hybrid segment CUDA Graph decode enabled ({supported_layers}/{} layers, hidden={hidden}, streams={streams}, head_argmax={head_supported}, gpu_moe_table={})",
            weights.layers.len(),
            moe_scratch.is_some()
        );
        Some(Self {
            state: Mutex::new(HybridGraphState {
                slots,
                head_graph: None,
                head_warmed: HashSet::new(),
                head_supported,
                head_disabled: false,
                dev: dev.clone(),
                main_stream: dev.cuda_stream(),
                capture_stream,
                capture_blas,
                pos_dev,
                res_in,
                h_in,
                inject_in,
                out_f32,
                out_u32,
                split_ml,
                split_v,
                moe_scratch,
                argmax,
                hidden,
                vocab,
                streams,
                wide,
            }),
            replays: AtomicUsize::new(0),
            captures: AtomicUsize::new(0),
        })
    }

    pub(super) fn replays(&self) -> usize {
        self.replays.load(Ordering::Relaxed)
    }

    pub(super) fn captures(&self) -> usize {
        self.captures.load(Ordering::Relaxed)
    }

    /// Captured final-head (`HeadNorm` + `output` + `argmax_f32`) for greedy
    /// single-token decode, transferring only 4 bytes D2H. Returns `Ok(None)`
    /// on ineligibility or non-finite sentinel (`u32::MAX`) so the caller falls
    /// back cleanly to eager `weights.head(&xs)`.
    pub(super) fn head_greedy(
        &self,
        weights: &Weights,
        xs: &Tensor,
    ) -> Result<Option<FusedDecodeOut>> {
        if crate::activation_trace::enabled() || !xs.device().is_cuda() || xs.dtype() != DType::F32
        {
            return Ok(None);
        }
        let dev = weights.device.as_cuda_device()?;
        let main_stream = dev.cuda_stream();
        let mut st = self
            .state
            .lock()
            .map_err(|_| candle_core::Error::Msg("hybrid CUDA graph mutex poisoned".into()))?;
        if !st.head_supported || st.head_disabled || st.argmax.is_none() {
            return Ok(None);
        }
        if xs.elem_count() != st.wide {
            return Ok(None);
        }
        copy_tensor_to_tensor(dev, xs, &st.res_in, st.wide)?;

        let tid = std::thread::current().id();
        if let Some(graph) = &st.head_graph {
            launch_on_stream(graph, &main_stream).w()?;
            self.replays.fetch_add(1, Ordering::Relaxed);
        } else if !st.head_warmed.contains(&tid) {
            let ev = main_stream.record_event(None).w()?;
            st.capture_stream.wait(&ev).w()?;
            let cap_stream = st.capture_stream.clone();
            let cap_blas = st.capture_blas.clone();
            let _stream_guard = dev.push_capture_stream(cap_stream.clone(), cap_blas);
            let _htod_guard = dev.enable_cuda_graph_htod_cache();
            run_head_greedy(dev, weights, &mut st)?;
            cap_stream.synchronize().w()?;
            st.head_warmed.insert(tid);
        } else {
            let mut captured = capture_head_greedy(dev, weights, &mut st);
            if matches!(&captured, Err(e) if is_transient_capture_invalidation(e)) {
                captured = capture_head_greedy(dev, weights, &mut st);
            }
            match captured {
                Ok(Some(graph)) => {
                    if let Err(e) = upload_on_stream(&graph, &main_stream)
                        .and_then(|()| launch_on_stream(&graph, &main_stream))
                    {
                        tracing::warn!("Hybrid head CUDA Graph upload/launch failed, disabling: {e}");
                        st.head_disabled = true;
                        return Ok(None);
                    }
                    st.head_graph = Some(graph);
                    self.captures.fetch_add(1, Ordering::Relaxed);
                }
                Ok(None) => {
                    st.head_disabled = true;
                    return Ok(None);
                }
                Err(e) => {
                    tracing::warn!("Hybrid head CUDA Graph capture failed, falling back: {e}");
                    st.head_disabled = true;
                    return Ok(None);
                }
            }
        }

        let mut out = [0u32; 1];
        let single_block = argmax_is_single_block(st.vocab);
        let src = st
            .argmax
            .as_ref()
            .expect("checked above")
            .result_slice(single_block);
        main_stream.memcpy_dtoh(&src, &mut out).w()?;
        if out[0] == ARGMAX_INVALID_IDX {
            return Ok(None);
        }
        Ok(Some(FusedDecodeOut::Token(out[0])))
    }

    /// Zero-per-layer-sync full-stack greedy decode for hybrid models whose
    /// layers are all graph-supported, PLE-free, and either Dense or backed by
    /// a permanently all-resident GPU slot table. Only a single 4-byte argmax
    /// token is copied D2H at the very end; on non-finite logits, returns
    /// `FusedDecodeOut::Logits` directly from the final hidden state with no
    /// state rewind needed.
    pub(super) fn decode_greedy(
        &self,
        weights: &Weights,
        states: &mut [LayerState],
        xs: &Tensor,
        offset: usize,
    ) -> Result<Option<FusedDecodeOut>> {
        if offset == 0
            || crate::activation_trace::enabled()
            || crate::moe::cached_draft()
            || !xs.device().is_cuda()
            || xs.dtype() != DType::F32
            || states.len() != weights.layers.len()
        {
            return Ok(None);
        }
        let wide = {
            let st = self
                .state
                .lock()
                .map_err(|_| candle_core::Error::Msg("hybrid CUDA graph mutex poisoned".into()))?;
            if !st.head_supported || st.head_disabled {
                return Ok(None);
            }
            for (slot, (layer, state)) in st
                .slots
                .iter()
                .zip(weights.layers.iter().zip(states.iter()))
            {
                if !slot.supported || slot.disabled {
                    return Ok(None);
                }
                if matches!(layer.residual, Residual::Hyper { ple: Some(_), .. }) {
                    return Ok(None);
                }
                match &layer.ffn {
                    FeedForward::Dense(_) => {}
                    FeedForward::Moe(m) => {
                        if m.cache_aware.get().is_some()
                            || st.moe_scratch.is_none()
                            || !m.gate_up_cache.as_ref().is_some_and(|c| {
                                c.supports_gpu_slot_lookup(m.layer)
                                    && c.all_experts_permanently_resident()
                            })
                        {
                            return Ok(None);
                        }
                    }
                }
                if !mixer_state_ready(layer, state, offset, slot.max_pos) {
                    return Ok(None);
                }
            }
            st.wide
        };
        if xs.dims() != [1, 1, wide] {
            return Ok(None);
        }

        let input = LayerInput {
            mask: None,
            offset,
            tokens: &[],
            verify: false,
            lora: None,
        };
        let mut cur = xs.clone();
        for l in 0..weights.layers.len() {
            let next = match self.decode_layer_inner(weights, l, &mut states[l], &cur, &input, true)? {
                Some((out, _)) => out,
                None => weights.layers[l].forward(&mut states[l], &cur, &input, None)?.0,
            };
            cur = next;
        }
        match self.head_greedy(weights, &cur)? {
            Some(tok) => Ok(Some(tok)),
            None => {
                // Non-finite sentinel or head fallback: compute logits directly
                // from `cur` without rewinding recurrent/KV state.
                let logits = weights.head(&cur)?.squeeze(1)?;
                Ok(Some(FusedDecodeOut::Logits(logits)))
            }
        }
    }

    /// Execute one decode layer (`seq_len == 1, b == 1`, no verify/LoRA/draft)
    /// using captured segment CUDA Graphs. Returns `Ok(None)` when the layer
    /// should run on the standard eager path (with no state mutated yet).
    pub(super) fn decode_layer(
        &self,
        weights: &Weights,
        layer_idx: usize,
        state: &mut LayerState,
        xs: &Tensor,
        input: &LayerInput<'_>,
    ) -> Result<Option<(Tensor, Vec<u32>)>> {
        self.decode_layer_inner(weights, layer_idx, state, xs, input, false)
    }

    fn decode_layer_inner(
        &self,
        weights: &Weights,
        layer_idx: usize,
        state: &mut LayerState,
        xs: &Tensor,
        input: &LayerInput<'_>,
        skip_route_readback: bool,
    ) -> Result<Option<(Tensor, Vec<u32>)>> {
        if input.offset == 0
            || input.verify
            || input.lora.is_some()
            || crate::activation_trace::enabled()
            || crate::moe::cached_draft()
            || !xs.device().is_cuda()
            || xs.dtype() != DType::F32
        {
            return Ok(None);
        }
        let layer = &weights.layers[layer_idx];
        let offset = input.offset;
        let (hidden, streams, wide, supported, max_pos, has_moe_scratch) = {
            let st = self
                .state
                .lock()
                .map_err(|_| candle_core::Error::Msg("hybrid CUDA graph mutex poisoned".into()))?;
            let slot = &st.slots[layer_idx];
            if !slot.supported || slot.disabled {
                return Ok(None);
            }
            (
                st.hidden,
                st.streams,
                st.wide,
                slot.supported,
                slot.max_pos,
                st.moe_scratch.is_some(),
            )
        };
        if !supported || xs.dims() != [1, 1, wide] {
            return Ok(None);
        }

        // Validate mixer state preconditions BEFORE mutating PLE or QSA state.
        if !mixer_state_ready(layer, state, offset, max_pos) {
            return Ok(None);
        }

        // Step 1: Optional PLE runs eagerly before the layer's captured segment
        // (only 1 layer in Qwen4-35B-A3B has PLE; reads host token history).
        let (res, ple_ran) = match &layer.residual {
            Residual::Hyper { ple: Some(p), .. } => {
                let _p = super::prof::Phase::start(super::prof::Slot::Ple);
                (
                    p.forward(xs, input.tokens, &mut state.ple_conv, &mut state.capture)?,
                    true,
                )
            }
            _ => (xs.clone(), false),
        };

        let include_route = match &layer.ffn {
            FeedForward::Moe(m) => m.cache_aware.get().is_none(),
            FeedForward::Dense(_) => false,
        };
        let gpu_moe_dispatch = match &layer.ffn {
            FeedForward::Moe(m) => {
                include_route
                    && has_moe_scratch
                    && m.gate_up_cache
                        .as_ref()
                        .is_some_and(|c| c.supports_gpu_slot_lookup(m.layer))
            }
            FeedForward::Dense(_) => false,
        };
        let layout = match &layer.ffn {
            FeedForward::Dense(_) => PackedLayout {
                wide,
                hidden,
                has_shared: false,
                hc: 0,
                include_route: false,
                gpu_moe_dispatch: false,
                k: 0,
                n_expert: 0,
                is_moe: false,
            },
            FeedForward::Moe(m) => PackedLayout {
                wide,
                hidden,
                has_shared: m.shared.is_some(),
                hc: if matches!(layer.residual, Residual::Hyper { .. }) {
                    streams
                } else {
                    0
                },
                include_route,
                gpu_moe_dispatch,
                k: m.n_expert_used,
                n_expert: m.experts.len(),
                is_moe: true,
            },
        };

        let dev = weights.device.as_cuda_device()?;

        // Step 2: Dispatch by mixer type. For QSA layers, run `attn_mix` and
        // `qsa.mask` eagerly first, then capture either `QsaDenseAttn` (when
        // `sparse.is_none()`) or `PostMixer` (after sparse attention).
        let seg_out = match &layer.mixer {
            Mixer::DeltaNet(_) => {
                match self.run_or_capture_segment(
                    dev,
                    layer_idx,
                    layer,
                    state,
                    SegmentKind::DeltaNet,
                    &res,
                    None,
                    None,
                    offset,
                    include_route,
                    gpu_moe_dispatch,
                    skip_route_readback,
                    &layout,
                )? {
                    Some(out) => out,
                    None if !ple_ran => return Ok(None),
                    None => return self.finish_eager_from_res(layer, state, &res, input).map(Some),
                }
            }
            Mixer::Attention(a) if a.qsa.is_none() => {
                match self.run_or_capture_segment(
                    dev,
                    layer_idx,
                    layer,
                    state,
                    SegmentKind::DenseAttn,
                    &res,
                    None,
                    None,
                    offset,
                    include_route,
                    gpu_moe_dispatch,
                    skip_route_readback,
                    &layout,
                )? {
                    Some(out) => out,
                    None if !ple_ran => return Ok(None),
                    None => return self.finish_eager_from_res(layer, state, &res, input).map(Some),
                }
            }
            Mixer::Attention(a) => {
                let (h_in_t, inject_attn) = match &layer.residual {
                    Residual::Hyper { attn, .. } => {
                        let (h, inj) = attn.mix(&res)?;
                        (h, Some(inj.expect("layer mixers inject")))
                    }
                    Residual::PreNorm { attn_norm, .. } => (attn_norm.forward(&res)?, None),
                    Residual::Sandwich { .. } => unreachable!(),
                };
                let sparse = {
                    let _p = super::prof::Phase::start(super::prof::Slot::Qsa);
                    a.qsa
                        .as_ref()
                        .expect("checked is_some")
                        .mask(&mut state.index, &h_in_t, offset)?
                };
                if let Some(sparse_mask) = sparse {
                    // Sparse QSA regime (`offset + 1 > top_k + r - 1`): run
                    // variable-width sparse attention eagerly, then capture
                    // the static post-mixer segment (combine + ffn_mix + shared + router).
                    let h_out =
                        run_attn_eager_with_mask(a, state, &h_in_t, Some(&sparse_mask), offset)?;
                    match self.run_or_capture_segment(
                        dev,
                        layer_idx,
                        layer,
                        state,
                        SegmentKind::PostMixer,
                        &res,
                        Some(&h_out),
                        inject_attn.as_ref(),
                        offset,
                        include_route,
                        gpu_moe_dispatch,
                        skip_route_readback,
                        &layout,
                    )? {
                        Some(out) => out,
                        None => {
                            return finish_eager_after_mixer(
                                layer,
                                &res,
                                &h_out,
                                inject_attn.as_ref(),
                                input.verify,
                            )
                            .map(Some);
                        }
                    }
                } else {
                    // Dense QSA regime (`offset + 1 <= top_k + r - 1`): capture
                    // QKV -> RoPE -> KV append -> GQA -> gate -> O -> combine -> ffn_mix -> shared -> router.
                    match self.run_or_capture_segment(
                        dev,
                        layer_idx,
                        layer,
                        state,
                        SegmentKind::QsaDenseAttn,
                        &res,
                        Some(&h_in_t),
                        inject_attn.as_ref(),
                        offset,
                        include_route,
                        gpu_moe_dispatch,
                        skip_route_readback,
                        &layout,
                    )? {
                        Some(out) => out,
                        None => {
                            let h_out = run_attn_eager_with_mask(a, state, &h_in_t, None, offset)?;
                            return finish_eager_after_mixer(
                                layer,
                                &res,
                                &h_out,
                                inject_attn.as_ref(),
                                input.verify,
                            )
                            .map(Some);
                        }
                    }
                }
            }
        };

        // Step 3: Complete dynamic MoE dispatch + final combine outside the graph mutex.
        match seg_out {
            SegmentOutput::Dense(out) => Ok(Some((out, Vec::new()))),
            SegmentOutput::MoeHit { out, ids } => {
                if let FeedForward::Moe(m) = &layer.ffn {
                    if let Some(cache) = &m.gate_up_cache {
                        cache.record_gpu_hits(m.layer, &ids);
                    }
                }
                Ok(Some((out, ids)))
            }
            SegmentOutput::Moe {
                res_mid,
                x2,
                shared,
                inject_ffn,
                topk_and_weights,
                miss_ids_and_weights,
                scores,
            } => {
                let FeedForward::Moe(m) = &layer.ffn else {
                    unreachable!("Moe segment output only produced for Moe layers");
                };
                let (mut ffn_out, ids) = if let Some((ids, route_weights)) = miss_ids_and_weights {
                    let cache = m
                        .gate_up_cache
                        .as_ref()
                        .expect("miss fallback requires GateUpCache");
                    cache.decode_row_with_ids(m, &x2, ids, &route_weights)?
                } else {
                    let (topk_idx, route_weights) = match topk_and_weights {
                        Some(pair) => pair,
                        None => {
                            let scores = scores.expect("scores present when route excluded");
                            finish_moe_route(m, &scores)?
                        }
                    };
                    m.dispatch(&x2, &topk_idx, &route_weights, 1, false)?
                };
                if let Some(shared_out) = shared {
                    ffn_out = (ffn_out + shared_out)?;
                }
                let ffn_out = ffn_out.reshape((1, 1, hidden))?;
                let out = match &layer.residual {
                    Residual::Hyper { ffn, .. } => {
                        ffn.combine(&res_mid, &ffn_out, &inject_ffn.expect("Hyper inject"))?
                    }
                    Residual::PreNorm { .. } => (&res_mid + &ffn_out)?,
                    Residual::Sandwich { .. } => unreachable!(),
                };
                Ok(Some((out, ids)))
            }
        }
    }

    fn finish_eager_from_res(
        &self,
        layer: &Layer,
        state: &mut LayerState,
        res: &Tensor,
        input: &LayerInput<'_>,
    ) -> Result<(Tensor, Vec<u32>)> {
        let (h, inject_attn) = match &layer.residual {
            Residual::Hyper { attn, .. } => {
                let (h, inj) = attn.mix(res)?;
                (h, Some(inj.expect("layer mixers inject")))
            }
            Residual::PreNorm { attn_norm, .. } => (attn_norm.forward(res)?, None),
            Residual::Sandwich { .. } => unreachable!(),
        };
        let h_out = layer.mixer_forward(state, &h, input.mask, input.offset, None)?;
        finish_eager_after_mixer(layer, res, &h_out, inject_attn.as_ref(), input.verify)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_or_capture_segment(
        &self,
        dev: &CudaDevice,
        layer_idx: usize,
        layer: &Layer,
        state: &mut LayerState,
        kind: SegmentKind,
        res: &Tensor,
        h_extra: Option<&Tensor>,
        inject_extra: Option<&Tensor>,
        offset: usize,
        include_route: bool,
        gpu_moe_dispatch: bool,
        skip_route_readback: bool,
        layout: &PackedLayout,
    ) -> Result<Option<SegmentOutput>> {
        let main_stream = dev.cuda_stream();
        // Flush any pending GPU slot table updates on `main_stream` BEFORE
        // launching or warming a graph that reads the slot table.
        if gpu_moe_dispatch {
            if let FeedForward::Moe(m) = &layer.ffn {
                if let Some(cache) = &m.gate_up_cache {
                    cache.sync_slot_table(&main_stream)?;
                }
            }
        }

        let mut st = self
            .state
            .lock()
            .map_err(|_| candle_core::Error::Msg("hybrid CUDA graph mutex poisoned".into()))?;
        if st.slots[layer_idx].disabled {
            return Ok(None);
        }

        // Build state key (performing CoW detach for DeltaNet or reserve(1) for KV).
        let (state_key, n_splits, g_long, advances_kv) = match kind {
            SegmentKind::DeltaNet => {
                let delta = state.delta.as_mut().expect("checked above");
                delta.ensure_unique_cuda()?;
                let conv_ptr = kv_ptr(&delta.conv, &main_stream)?;
                let DeltaMatrix::Cuda(ssm) = &delta.ssm else {
                    return Ok(None);
                };
                let ssm_ptr = kv_ptr(ssm, &main_stream)?;
                (StateKey::Delta { conv_ptr, ssm_ptr }, 1, false, false)
            }
            SegmentKind::DenseAttn | SegmentKind::QsaDenseAttn => {
                let kv = state.kv.as_mut().expect("checked above");
                kv.reserve(1)?;
                let cap = kv.k().dim(2)?;
                let k_ptr = kv_ptr(kv.k(), &main_stream)?;
                let v_ptr = kv_ptr(kv.v(), &main_stream)?;
                let ty = kv.cache_type();
                let (k_scale_ptr, v_scale_ptr) = if ty == KvCacheType::Q8 {
                    (
                        kv_ptr(kv.k_scale().expect("checked above"), &main_stream)?,
                        kv_ptr(kv.v_scale().expect("checked above"), &main_stream)?,
                    )
                } else {
                    (0, 0)
                };
                let n_head = st.slots[layer_idx].n_head.max(1);
                let n_splits = if offset + 1 <= 128 {
                    1
                } else {
                    256usize.div_ceil(n_head).clamp(2, MAX_SPLITS)
                };
                let g_long = offset + 1 > 512;
                (
                    StateKey::Kv {
                        k_ptr,
                        v_ptr,
                        k_scale_ptr,
                        v_scale_ptr,
                        cap,
                        ty,
                        n_splits,
                        g_long,
                    },
                    n_splits,
                    g_long,
                    true,
                )
            }
            SegmentKind::PostMixer => (StateKey::None, 1, false, false),
        };
        let key = LayerGraphKey {
            kind,
            state: state_key,
            include_route,
            gpu_moe_dispatch,
        };

        // Copy inputs into fixed-address device buffers on `main_stream`.
        if advances_kv {
            main_stream.memcpy_htod(&[offset as u32], &mut st.pos_dev).w()?;
        }
        copy_tensor_to_tensor(dev, res, &st.res_in, st.wide)?;
        if let Some(h) = h_extra {
            copy_tensor_to_tensor(dev, h, &st.h_in, st.hidden)?;
        }
        if let Some(inj) = inject_extra {
            copy_tensor_to_tensor(dev, inj, &st.inject_in, st.streams)?;
        }

        let tid = std::thread::current().id();
        let warm_key = (tid, kind, include_route, gpu_moe_dispatch);
        if st.slots[layer_idx]
            .captured
            .as_ref()
            .is_some_and(|c| c.key == key)
        {
            let graph = &st.slots[layer_idx].captured.as_ref().unwrap().graph;
            launch_on_stream(graph, &main_stream).w()?;
            self.replays.fetch_add(1, Ordering::Relaxed);
        } else if !st.slots[layer_idx].warmed.contains(&warm_key) {
            let _warmup_pin = if gpu_moe_dispatch {
                if let FeedForward::Moe(m) = &layer.ffn {
                    m.gate_up_cache
                        .as_ref()
                        .and_then(|c| c.pin_slot_table_warmup())
                } else {
                    None
                }
            } else {
                None
            };
            let ev = main_stream.record_event(None).w()?;
            st.capture_stream.wait(&ev).w()?;
            let cap_stream = st.capture_stream.clone();
            let cap_blas = st.capture_blas.clone();
            let _stream_guard = dev.push_capture_stream(cap_stream.clone(), cap_blas);
            let _htod_guard = dev.enable_cuda_graph_htod_cache();
            run_layer_segment(
                dev,
                layer,
                state,
                &mut st,
                kind,
                n_splits,
                g_long,
                include_route,
                gpu_moe_dispatch,
                layout,
            )?;
            cap_stream.synchronize().w()?;
            drop(_warmup_pin);
            st.slots[layer_idx].warmed.insert(warm_key);
        } else {
            if st.slots[layer_idx].captured.is_some() {
                main_stream.synchronize().w()?;
                st.slots[layer_idx].captured = None;
            }
            let mut captured = capture_layer_segment(
                dev,
                layer,
                state,
                &mut st,
                kind,
                n_splits,
                g_long,
                include_route,
                gpu_moe_dispatch,
                layout,
            );
            if matches!(&captured, Err(e) if is_transient_capture_invalidation(e)) {
                captured = capture_layer_segment(
                    dev,
                    layer,
                    state,
                    &mut st,
                    kind,
                    n_splits,
                    g_long,
                    include_route,
                    gpu_moe_dispatch,
                    layout,
                );
            }
            match captured {
                Ok(Some(graph)) => {
                    if let Err(e) = upload_on_stream(&graph, &main_stream)
                        .and_then(|()| launch_on_stream(&graph, &main_stream))
                    {
                        tracing::warn!(
                            "Hybrid CUDA Graph layer {layer_idx} upload/launch failed, disabling layer: {e}"
                        );
                        st.slots[layer_idx].disabled = true;
                        return Ok(None);
                    }
                    st.slots[layer_idx].captured = Some(LayerCaptured { key, graph });
                    self.captures.fetch_add(1, Ordering::Relaxed);
                }
                Ok(None) => {
                    st.slots[layer_idx].disabled = true;
                    return Ok(None);
                }
                Err(e) => {
                    tracing::warn!(
                        "Hybrid CUDA Graph layer {layer_idx} capture failed, falling back to eager: {e}"
                    );
                    st.slots[layer_idx].disabled = true;
                    return Ok(None);
                }
            }
        }

        if advances_kv {
            state.kv.as_mut().expect("checked above").advance(1);
        }

        // Fast path for GPU-side slot-table MoE dispatch:
        // - When `skip_route_readback` (all experts permanently resident),
        //   perform ZERO DtoH sync and copy only the final `[0..wide]` output!
        // - Otherwise read `[miss_flag, topk_idx[0..k]]` in one tiny DtoH;
        //   on hit (`miss_flag == 0`), copy only `[0..wide]` and skip fallback.
        if layout.is_moe && layout.gpu_moe_dispatch {
            if skip_route_readback {
                let mut owned_out = unsafe { dev.alloc::<f32>(layout.wide)? };
                {
                    let src = st.out_f32.slice(0..layout.wide);
                    let mut dst = owned_out.slice_mut(0..layout.wide);
                    dev.memcpy_dtod(&src, &mut dst)?;
                }
                drop(st);
                let out = Tensor::from_storage(
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(owned_out, dev.clone())),
                    Shape::from((1, 1, layout.wide)),
                    BackpropOp::none(),
                    false,
                );
                return Ok(Some(SegmentOutput::Dense(out)));
            }
            let u32_len = layout.u32_len();
            let mut host_u32 = vec![0u32; u32_len];
            main_stream
                .memcpy_dtoh(&st.out_u32.slice(0..u32_len), &mut host_u32)
                .w()?;
            let miss = host_u32[0];
            let ids = host_u32[1..1 + layout.k].to_vec();
            if miss == 0 {
                let mut owned_out = unsafe { dev.alloc::<f32>(layout.wide)? };
                {
                    let src = st.out_f32.slice(0..layout.wide);
                    let mut dst = owned_out.slice_mut(0..layout.wide);
                    dev.memcpy_dtod(&src, &mut dst)?;
                }
                drop(st);
                let out = Tensor::from_storage(
                    Storage::Cuda(CudaStorage::wrap_cuda_slice(owned_out, dev.clone())),
                    Shape::from((1, 1, layout.wide)),
                    BackpropOp::none(),
                    false,
                );
                return Ok(Some(SegmentOutput::MoeHit { out, ids }));
            }
            // Miss fallback: copy `[wide..f32_len]` fallback tensors out and
            // run `decode_row_with_ids` outside the graph mutex.
            let tail_len = layout.f32_len() - layout.wide;
            let mut owned_f32 = unsafe { dev.alloc::<f32>(tail_len)? };
            {
                let src = st.out_f32.slice(layout.wide..layout.f32_len());
                let mut dst = owned_f32.slice_mut(0..tail_len);
                dev.memcpy_dtod(&src, &mut dst)?;
            }
            drop(st);
            let f32_tensor = Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(owned_f32, dev.clone())),
                Shape::from((tail_len,)),
                BackpropOp::none(),
                false,
            );
            let mut off = 0usize;
            let res_mid = f32_tensor
                .narrow(0, off, layout.wide)?
                .reshape((1, 1, layout.wide))?;
            off += layout.wide;
            let x2 = f32_tensor
                .narrow(0, off, layout.hidden)?
                .reshape((1, layout.hidden))?;
            off += layout.hidden;
            let shared = if layout.has_shared {
                let t = f32_tensor
                    .narrow(0, off, layout.hidden)?
                    .reshape((1, layout.hidden))?;
                off += layout.hidden;
                Some(t)
            } else {
                None
            };
            let inject_ffn = if layout.hc > 0 {
                let t = f32_tensor
                    .narrow(0, off, layout.hc)?
                    .reshape((1, 1, layout.hc))?;
                off += layout.hc;
                Some(t)
            } else {
                None
            };
            let route_weights = f32_tensor
                .narrow(0, off, layout.k)?
                .reshape((1, layout.k))?;
            return Ok(Some(SegmentOutput::Moe {
                res_mid,
                x2,
                shared,
                inject_ffn,
                topk_and_weights: None,
                miss_ids_and_weights: Some((ids, route_weights)),
                scores: None,
            }));
        }

        // Copy packed outputs out with at most 1 F32 DtoD + 1 U32 DtoD so the
        // mutex can be released immediately before dynamic MoE dispatch.
        let f32_len = layout.f32_len();
        let mut owned_f32 = unsafe { dev.alloc::<f32>(f32_len)? };
        {
            let src = st.out_f32.slice(0..f32_len);
            let mut dst = owned_f32.slice_mut(0..f32_len);
            dev.memcpy_dtod(&src, &mut dst)?;
        }
        let f32_tensor = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(owned_f32, dev.clone())),
            Shape::from((f32_len,)),
            BackpropOp::none(),
            false,
        );
        let u32_len = layout.u32_len();
        let u32_tensor = if u32_len > 0 {
            let mut owned_u32 = unsafe { dev.alloc::<u32>(u32_len)? };
            {
                let src = st.out_u32.slice(0..u32_len);
                let mut dst = owned_u32.slice_mut(0..u32_len);
                dev.memcpy_dtod(&src, &mut dst)?;
            }
            Some(Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(owned_u32, dev.clone())),
                Shape::from((1, u32_len)),
                BackpropOp::none(),
                false,
            ))
        } else {
            None
        };
        drop(st);

        if !layout.is_moe {
            return Ok(Some(SegmentOutput::Dense(
                f32_tensor.reshape((1, 1, layout.wide))?,
            )));
        }
        let mut off = 0usize;
        let res_mid = f32_tensor.narrow(0, off, layout.wide)?.reshape((1, 1, layout.wide))?;
        off += layout.wide;
        let x2 = f32_tensor.narrow(0, off, layout.hidden)?.reshape((1, layout.hidden))?;
        off += layout.hidden;
        let shared = if layout.has_shared {
            let t = f32_tensor.narrow(0, off, layout.hidden)?.reshape((1, layout.hidden))?;
            off += layout.hidden;
            Some(t)
        } else {
            None
        };
        let inject_ffn = if layout.hc > 0 {
            let t = f32_tensor.narrow(0, off, layout.hc)?.reshape((1, 1, layout.hc))?;
            off += layout.hc;
            Some(t)
        } else {
            None
        };
        let (topk_and_weights, scores) = if layout.include_route {
            let w = f32_tensor.narrow(0, off, layout.k)?.reshape((1, layout.k))?;
            (Some((u32_tensor.expect("u32 topk_idx"), w)), None)
        } else {
            let s = f32_tensor
                .narrow(0, off, layout.n_expert)?
                .reshape((1, layout.n_expert))?;
            (None, Some(s))
        };
        Ok(Some(SegmentOutput::Moe {
            res_mid,
            x2,
            shared,
            inject_ffn,
            topk_and_weights,
            miss_ids_and_weights: None,
            scores,
        }))
    }
}

fn mixer_state_ready(layer: &Layer, state: &LayerState, offset: usize, max_pos: usize) -> bool {
    match &layer.mixer {
        Mixer::DeltaNet(_) => {
            let Some(delta) = state.delta.as_ref() else {
                return false;
            };
            hc_cuda_ready(&delta.conv)
                && matches!(&delta.ssm, DeltaMatrix::Cuda(s) if hc_cuda_ready(s))
        }
        Mixer::Attention(_) => {
            if offset >= max_pos {
                return false;
            }
            matches!(
                &state.kv,
                Some(c)
                    if c.len() == offset
                        && c.k().dim(0).ok() == Some(1)
                        && c.v().dim(0).ok() == Some(1)
                        && c.k().dim(2).ok() == c.v().dim(2).ok()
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
                        }
            )
        }
    }
}

fn run_head_greedy(dev: &CudaDevice, weights: &Weights, st: &mut HybridGraphState) -> Result<()> {
    let normed = match &weights.norm {
        HeadNorm::Rms(n) => n.forward(&st.res_in)?,
        HeadNorm::Hyper(h) => h.mix(&st.res_in)?.0,
    };
    let normed2 = normed.reshape((1, st.hidden))?;
    let logits = weights.output.forward(&normed2)?.to_dtype(DType::F32)?;
    let scratch = st.argmax.as_mut().expect("checked greedy argmax scratch");
    if launch_argmax_f32_into_scratch(dev, &logits, scratch, true)?.is_none() {
        candle_core::bail!("Hybrid CUDA Graph greedy argmax ineligible for logits shape/dtype");
    }
    Ok(())
}

fn capture_head_greedy(
    dev: &CudaDevice,
    weights: &Weights,
    st: &mut HybridGraphState,
) -> Result<Option<CudaGraph>> {
    let cap_stream = st.capture_stream.clone();
    let cap_blas = st.capture_blas.clone();
    let _cap_gate = dev.acquire_capture_gate();
    let _stream_guard = dev.push_capture_stream(cap_stream.clone(), cap_blas);
    let _htod_guard = dev.enable_cuda_graph_htod_cache();

    if let Err(e) =
        cap_stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
    {
        tracing::warn!("Hybrid head CUDA Graph begin_capture failed: {e}");
        return Ok(None);
    }

    let body = run_head_greedy(dev, weights, st);
    let flags = CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
    let ended = cap_stream.end_capture(flags);
    if body.is_err() || !matches!(ended, Ok(Some(_))) {
        let _ = cap_stream.context().check_err();
    }
    match (body, ended) {
        (Ok(()), Ok(Some(graph))) => Ok(Some(graph)),
        (Err(e), _) => Err(e),
        (Ok(()), Ok(None)) => Ok(None),
        (Ok(()), Err(e)) => Err(candle_core::Error::wrap(e)),
    }
}

#[allow(clippy::too_many_arguments)]
fn capture_layer_segment(
    dev: &CudaDevice,
    layer: &Layer,
    state: &mut LayerState,
    st: &mut HybridGraphState,
    kind: SegmentKind,
    n_splits: usize,
    g_long: bool,
    include_route: bool,
    gpu_moe_dispatch: bool,
    layout: &PackedLayout,
) -> Result<Option<CudaGraph>> {
    let cap_stream = st.capture_stream.clone();
    let cap_blas = st.capture_blas.clone();
    let _cap_gate = dev.acquire_capture_gate();
    let _stream_guard = dev.push_capture_stream(cap_stream.clone(), cap_blas);
    let _htod_guard = dev.enable_cuda_graph_htod_cache();

    if let Err(e) =
        cap_stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
    {
        tracing::warn!("Hybrid CUDA Graph begin_capture failed: {e}");
        return Ok(None);
    }

    let body = run_layer_segment(
        dev,
        layer,
        state,
        st,
        kind,
        n_splits,
        g_long,
        include_route,
        gpu_moe_dispatch,
        layout,
    );

    let flags = CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
    let ended = cap_stream.end_capture(flags);
    if body.is_err() || !matches!(ended, Ok(Some(_))) {
        let _ = cap_stream.context().check_err();
    }
    match (body, ended) {
        (Ok(()), Ok(Some(graph))) => Ok(Some(graph)),
        (Err(e), _) => Err(e),
        (Ok(()), Ok(None)) => Ok(None),
        (Ok(()), Err(e)) => Err(candle_core::Error::wrap(e)),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_layer_segment(
    dev: &CudaDevice,
    layer: &Layer,
    state: &mut LayerState,
    st: &mut HybridGraphState,
    kind: SegmentKind,
    n_splits: usize,
    g_long: bool,
    include_route: bool,
    gpu_moe_dispatch: bool,
    layout: &PackedLayout,
) -> Result<()> {
    let (h_out, inject_attn) = match kind {
        SegmentKind::DeltaNet => {
            let (h, inj) = match &layer.residual {
                Residual::Hyper { attn, .. } => {
                    let (h, inj) = attn.mix(&st.res_in)?;
                    (h, Some(inj.expect("layer mixers inject")))
                }
                Residual::PreNorm { attn_norm, .. } => (attn_norm.forward(&st.res_in)?, None),
                Residual::Sandwich { .. } => unreachable!(),
            };
            let Mixer::DeltaNet(d) = &layer.mixer else {
                candle_core::bail!("expected DeltaNet mixer");
            };
            let delta = state.delta.as_mut().expect("checked above");
            let h_out = run_deltanet_inplace(d, delta, &h)?;
            (h_out, inj)
        }
        SegmentKind::DenseAttn => {
            let (h, inj) = match &layer.residual {
                Residual::Hyper { attn, .. } => {
                    let (h, inj) = attn.mix(&st.res_in)?;
                    (h, Some(inj.expect("layer mixers inject")))
                }
                Residual::PreNorm { attn_norm, .. } => (attn_norm.forward(&st.res_in)?, None),
                Residual::Sandwich { .. } => unreachable!(),
            };
            let Mixer::Attention(a) = &layer.mixer else {
                candle_core::bail!("expected Attention mixer");
            };
            let kv = state.kv.as_mut().expect("checked above");
            let h_out = run_attn_pos(
                a,
                kv,
                &h,
                &st.pos_dev,
                n_splits,
                g_long,
                &mut st.split_ml,
                &mut st.split_v,
            )?;
            (h_out, inj)
        }
        SegmentKind::QsaDenseAttn => {
            let Mixer::Attention(a) = &layer.mixer else {
                candle_core::bail!("expected Attention mixer");
            };
            let kv = state.kv.as_mut().expect("checked above");
            let h_out = run_attn_pos(
                a,
                kv,
                &st.h_in,
                &st.pos_dev,
                n_splits,
                g_long,
                &mut st.split_ml,
                &mut st.split_v,
            )?;
            let inj = matches!(layer.residual, Residual::Hyper { .. }).then(|| st.inject_in.clone());
            (h_out, inj)
        }
        SegmentKind::PostMixer => {
            let inj = matches!(layer.residual, Residual::Hyper { .. }).then(|| st.inject_in.clone());
            (st.h_in.clone(), inj)
        }
    };

    // Post-mixer residual combine + FFN norm/mix (using fused residual_add_rms_norm for PreNorm).
    let (res_mid, h_ffn, inject_ffn) = match &layer.residual {
        Residual::Hyper { attn, ffn, .. } => {
            let res_mid = attn.combine(&st.res_in, &h_out, &inject_attn.expect("Hyper inject"))?;
            let (h_ffn, inj) = ffn.mix(&res_mid)?;
            (res_mid, h_ffn, Some(inj.expect("layer mixers inject")))
        }
        Residual::PreNorm { ffn_norm, .. } => {
            let (res_mid, h_ffn) =
                match crate::cuda_fusions::residual_add_rms_norm(&st.res_in, &h_out, ffn_norm)? {
                Some(pair) => pair,
                None => {
                    let s = (&st.res_in + &h_out)?;
                    let n = ffn_norm.forward(&s)?;
                    (s, n)
                }
            };
            (res_mid, h_ffn, None)
        }
        Residual::Sandwich { .. } => unreachable!(),
    };

    match &layer.ffn {
        FeedForward::Dense(mlp) => {
            let ffn_out = mlp.forward_lora(&h_ffn, [None, None, None])?;
            let out = match &layer.residual {
                Residual::Hyper { ffn, .. } => {
                    ffn.combine(&res_mid, &ffn_out, &inject_ffn.expect("Hyper inject"))?
                }
                Residual::PreNorm { .. } => (&res_mid + &ffn_out)?,
                Residual::Sandwich { .. } => unreachable!(),
            };
            copy_tensor_to_slice_at(dev, &out, &mut st.out_f32, 0, layout.wide)?;
        }
        FeedForward::Moe(m) => {
            let x2 = h_ffn.reshape((1, layout.hidden))?;
            let shared_out = match &m.shared {
                Some(s) => Some(s.forward(&x2, None)?),
                None => None,
            };
            let scores = m.gating.scores(&crate::moe::router_logits(&x2, &m.gate_t)?)?;
            if gpu_moe_dispatch {
                let selection = match &m.gate_bias {
                    Some(b) => scores.broadcast_add(&b.reshape((1, ()))?)?,
                    None => scores.clone(),
                };
                let topk_idx = crate::moe::topk_indices(&selection, m.n_expert_used)?.contiguous()?;
                let weights = crate::moe::routing_weights(
                    &scores,
                    &topk_idx,
                    m.weights_norm,
                    m.weights_scale,
                )?
                .contiguous()?;
                let x2_c = x2.contiguous()?;
                let cache = m
                    .gate_up_cache
                    .as_ref()
                    .expect("gpu_moe_dispatch requires GateUpCache");
                let moe_scratch = st
                    .moe_scratch
                    .as_mut()
                    .expect("gpu_moe_dispatch requires moe_scratch");
                {
                    let (xs, xl) = x2_c.storage_and_layout();
                    let xv = cuda::view(&xs, xl)?;
                    let (ts, tl) = topk_idx.storage_and_layout();
                    let tv = cuda::view_u32(&ts, tl)?;
                    let (ws, wl) = weights.storage_and_layout();
                    let wv = cuda::view(&ws, wl)?;
                    cache.launch_gpu_slot_dispatch(
                        dev,
                        m.layer,
                        m.n_expert_used,
                        &xv,
                        &tv,
                        &wv,
                        moe_scratch,
                    )?;
                }
                let mut ffn_out = moe_scratch.out_tensor.clone();
                if let Some(s_out) = &shared_out {
                    ffn_out = (ffn_out + s_out)?;
                }
                let ffn_out = ffn_out.reshape((1, 1, layout.hidden))?;
                let out = match &layer.residual {
                    Residual::Hyper { ffn, .. } => {
                        ffn.combine(&res_mid, &ffn_out, inject_ffn.as_ref().expect("Hyper inject"))?
                    }
                    Residual::PreNorm { .. } => (&res_mid + &ffn_out)?,
                    Residual::Sandwich { .. } => unreachable!(),
                };
                // Pack: `[0..wide]` = all-hit layer output; `[wide..]` = fallback tensors.
                let mut off = 0usize;
                copy_tensor_to_slice_at(dev, &out, &mut st.out_f32, off, layout.wide)?;
                off += layout.wide;
                copy_tensor_to_slice_at(dev, &res_mid, &mut st.out_f32, off, layout.wide)?;
                off += layout.wide;
                copy_tensor_to_slice_at(dev, &x2_c, &mut st.out_f32, off, layout.hidden)?;
                off += layout.hidden;
                if let Some(s_out) = &shared_out {
                    copy_tensor_to_slice_at(dev, s_out, &mut st.out_f32, off, layout.hidden)?;
                    off += layout.hidden;
                }
                if let Some(inj) = &inject_ffn {
                    copy_tensor_to_slice_at(dev, inj, &mut st.out_f32, off, layout.hc)?;
                    off += layout.hc;
                }
                copy_tensor_to_slice_at(dev, &weights, &mut st.out_f32, off, layout.k)?;
                // Pack `out_u32`: `[0] = miss_flag`, `[1..1+k] = topk_idx`.
                {
                    let src = moe_scratch.miss_flag.slice(0..1);
                    let mut dst = st.out_u32.slice_mut(0..1);
                    dev.memcpy_dtod(&src, &mut dst)?;
                }
                copy_u32_tensor_to_slice_at(dev, &topk_idx, &mut st.out_u32, 1, layout.k)?;
            } else {
                let mut off = 0usize;
                copy_tensor_to_slice_at(dev, &res_mid, &mut st.out_f32, off, layout.wide)?;
                off += layout.wide;
                copy_tensor_to_slice_at(dev, &x2, &mut st.out_f32, off, layout.hidden)?;
                off += layout.hidden;
                if let Some(s_out) = &shared_out {
                    copy_tensor_to_slice_at(dev, s_out, &mut st.out_f32, off, layout.hidden)?;
                    off += layout.hidden;
                }
                if let Some(inj) = &inject_ffn {
                    copy_tensor_to_slice_at(dev, inj, &mut st.out_f32, off, layout.hc)?;
                    off += layout.hc;
                }
                if include_route {
                    let selection = match &m.gate_bias {
                        Some(b) => scores.broadcast_add(&b.reshape((1, ()))?)?,
                        None => scores.clone(),
                    };
                    let topk_idx = crate::moe::topk_indices(&selection, m.n_expert_used)?;
                    let weights = crate::moe::routing_weights(
                        &scores,
                        &topk_idx,
                        m.weights_norm,
                        m.weights_scale,
                    )?;
                    copy_tensor_to_slice_at(dev, &weights, &mut st.out_f32, off, layout.k)?;
                    copy_u32_tensor_to_slice_at(dev, &topk_idx, &mut st.out_u32, 0, layout.k)?;
                } else {
                    copy_tensor_to_slice_at(dev, &scores, &mut st.out_f32, off, layout.n_expert)?;
                }
            }
        }
    }
    Ok(())
}

fn finish_moe_route(m: &Moe, scores: &Tensor) -> Result<(Tensor, Tensor)> {
    let cache_aware = m.cache_aware.get();
    let resident = cache_aware
        .as_ref()
        .and_then(|cfg| Some((cfg, m.resident_predicate(1, false)?)));
    crate::moe::route_cached(
        scores,
        m.gate_bias.as_ref(),
        m.n_expert_used,
        m.weights_norm,
        m.weights_scale,
        Ok,
        resident.as_ref().map(|(cfg, r)| (*cfg, r.as_ref())),
    )
}

fn run_attn_eager_with_mask(
    a: &Attention,
    state: &mut LayerState,
    xs: &Tensor,
    sparse_mask: Option<&Tensor>,
    offset: usize,
) -> Result<Tensor> {
    let (b, seq_len, _) = xs.dims3()?;
    let hd = a.head_dim;
    let attn_mask = match sparse_mask {
        Some(m) => crate::attention::AttentionMask::Explicit(m),
        None => crate::attention::AttentionMask::None,
    };
    let (q, k, v) = a.qkv.forward(xs, None)?;
    let (q, gate) = if a.gated {
        let q = q.reshape((b, seq_len, a.n_head, 2 * hd))?;
        let gate = q.narrow(3, hd, hd)?.reshape((b, seq_len, a.n_head * hd))?;
        (q.narrow(3, 0, hd)?, Some(gate))
    } else {
        (q.reshape((b, seq_len, a.n_head, hd))?, None)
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
    let q = a.rope.apply_leading(&q, offset)?;
    let k = a.rope.apply_leading(&k, offset)?;
    let mut ctx = crate::attention::cached_attention_with_mask(
        &mut state.kv,
        a.kv_type,
        &q,
        k,
        v,
        attn_mask,
        a.scale,
    )?;
    if let Some(gate) = gate {
        ctx = (ctx * sigmoid(&gate)?)?;
    }
    a.o.forward_lora(&ctx, None)
}

fn finish_eager_after_mixer(
    layer: &Layer,
    res: &Tensor,
    h_out: &Tensor,
    inject_attn: Option<&Tensor>,
    verify: bool,
) -> Result<(Tensor, Vec<u32>)> {
    match &layer.residual {
        Residual::Hyper { attn, ffn, .. } => {
            let res_mid = attn.combine(res, h_out, inject_attn.expect("Hyper inject"))?;
            let (h, inj) = ffn.mix(&res_mid)?;
            let (h, routed) = layer.ffn.forward(&h, None, verify)?;
            Ok((ffn.combine(&res_mid, &h, &inj.expect("layer mixers inject"))?, routed))
        }
        Residual::PreNorm { ffn_norm, .. } => {
            let res_mid = (res + h_out)?;
            let (h, routed) = layer.ffn.forward(&ffn_norm.forward(&res_mid)?, None, verify)?;
            Ok(((res_mid + h)?, routed))
        }
        Residual::Sandwich { .. } => unreachable!(),
    }
}

fn kv_ptr(t: &Tensor, stream: &CudaStream) -> Result<u64> {
    let (s, l) = t.storage_and_layout();
    let Storage::Cuda(s) = &*s else {
        candle_core::bail!("expected CUDA KV cache storage");
    };
    let base = match t.dtype() {
        DType::F32 => s.as_cuda_slice::<f32>()?.device_ptr(stream).0,
        DType::F16 => s.as_cuda_slice::<half::f16>()?.device_ptr(stream).0,
        DType::U8 => s.as_cuda_slice::<u8>()?.device_ptr(stream).0,
        dt => candle_core::bail!("unsupported KV cache dtype for CUDA graph: {dt:?}"),
    };
    Ok(base + (l.start_offset() * t.dtype().size_in_bytes()) as u64)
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
    copy_tensor_to_slice_at(dev, src, dst, 0, n)
}

fn copy_tensor_to_slice_at(
    dev: &CudaDevice,
    src: &Tensor,
    dst: &mut CudaSlice<f32>,
    dst_offset: usize,
    n: usize,
) -> Result<()> {
    let src = src.contiguous()?;
    let (ss, sl) = src.storage_and_layout();
    let Storage::Cuda(ss) = &*ss else {
        candle_core::bail!("expected CUDA f32 storage");
    };
    let sv = ss.as_cuda_slice::<f32>()?.slice(sl.start_offset()..sl.start_offset() + n);
    let mut dv = dst.slice_mut(dst_offset..dst_offset + n);
    dev.memcpy_dtod(&sv, &mut dv)
}

fn copy_u32_tensor_to_slice_at(
    dev: &CudaDevice,
    src: &Tensor,
    dst: &mut CudaSlice<u32>,
    dst_offset: usize,
    n: usize,
) -> Result<()> {
    let src = src.contiguous()?;
    let (ss, sl) = src.storage_and_layout();
    let Storage::Cuda(ss) = &*ss else {
        candle_core::bail!("expected CUDA u32 storage");
    };
    let CudaStorageSlice::U32(s) = &ss.slice else {
        candle_core::bail!("expected CUDA u32 slice");
    };
    let sv = s.slice(sl.start_offset()..sl.start_offset() + n);
    let mut dv = dst.slice_mut(dst_offset..dst_offset + n);
    dev.memcpy_dtod(&sv, &mut dv)
}
