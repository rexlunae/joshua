use super::{
    DeltaInputs, FeedForward, KeyHeadShare, Layer, Moe, SsmConfig, Weight, MAX_CACHED_ROUTES,
};
use crate::residency::{
    CompositeResidency, CpuResidency, DeviceCacheReport, DeviceExpertSlot, DeviceResidency,
    ExpertResidency, ExpertUploader,
};
use crate::simd::{simd_level, SimdLevel};
use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, CudaView, CudaViewMut, DeviceRepr, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::{kernels, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{CudaDevice, CudaStorage, DType, Device, Layout, Result, Storage, Tensor};
use rayon::prelude::*;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};

fn view<'a>(storage: &'a Storage, layout: &Layout) -> Result<CudaView<'a, f32>> {
    let Storage::Cuda(s) = storage else {
        candle_core::bail!("expected CUDA f32 storage");
    };
    Ok(s.as_cuda_slice::<f32>()?.slice(layout.start_offset()..))
}

/// Fused vectorized dense SwiGLU: `out[i] = silu(gate[i]) * up[i]` in a single
/// CUDA launch (`swiglu.cu`), returning `Ok(None)` for non-CUDA, mismatched,
/// non-F32, non-contiguous, or empty tensors so callers fall back cleanly.
pub(super) fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    if !gate.device().is_cuda()
        || !up.device().same_device(gate.device())
        || gate.dtype() != DType::F32
        || up.dtype() != DType::F32
        || !gate.is_contiguous()
        || !up.is_contiguous()
        || gate.dims() != up.dims()
    {
        return Ok(None);
    }
    let n = gate.elem_count();
    if n == 0 {
        return Ok(None);
    }
    let dev = gate.device().as_cuda_device()?;
    let func = dev.get_or_load_func("swiglu_f32", &kernels::SWIGLU)?;
    let (gs, gl) = gate.storage_and_layout();
    let (us, ul) = up.storage_and_layout();
    let gv = view(&gs, &gl)?;
    let uv = view(&us, &ul)?;
    // SAFETY: kernel writes every element in 0..n before return.
    let mut out = unsafe { dev.alloc::<f32>(n)? };
    const BLOCK: u32 = 256;
    let vec_elems = n.div_ceil(4);
    let grid = u32::try_from(vec_elems.div_ceil(BLOCK as usize)).map_err(candle_core::Error::wrap)?;
    let cfg = LaunchConfig {
        grid_dim: (grid.max(1), 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(&gv).arg(&uv).arg(&mut out).arg(&n);
    // SAFETY: equal lengths, same CUDA device, contiguous F32 checked above;
    // inputs stay live through the launch.
    unsafe { args.launch(cfg) }.w()?;
    Ok(Some(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        gate.shape().clone(),
        BackpropOp::none(),
        false,
    )))
}

pub(super) fn delta_rule(
    c: &SsmConfig,
    inputs: &DeltaInputs,
    state: &mut Tensor,
    tokens: usize,
) -> Result<Tensor> {
    let dev = state.device().as_cuda_device()?;
    let (nk, nv, dk, dv) = (c.n_k_heads, c.n_v_heads, c.head_k_dim, c.head_v_dim);
    let DeltaInputs {
        q, k, v, g, beta, ..
    } = inputs;
    let rows = q.dim(0)?;
    if tokens == 0
        || tokens > rows
        || nk == 0
        || nv == 0
        || !nv.is_multiple_of(nk)
        || dk == 0
        || dv == 0
        || q.dims() != [rows, nk, dk]
        || k.dims() != q.dims()
        || v.dims() != [rows, nv * dv]
        || v.stride()[1] != 1
        || g.dims() != [rows, nv]
        || beta.dims() != g.dims()
        || state.dims() != [nv * dk * dv]
        || [q, k, g, beta, state].iter().any(|x| !x.is_contiguous())
        || [q, k, v, g, beta]
            .iter()
            .any(|x| !x.device().same_device(state.device()))
    {
        candle_core::bail!("invalid CUDA DeltaNet input layout");
    }
    // V is a column slice of the mixed QKV projection, not a packed matrix.
    let v_stride = v.stride()[0];
    // Host expf and CUDA exp differ by an ulp for some gates. That is enough
    // to change later quantized projections and even the greedy token stream.
    let mut decay = g.narrow(0, 0, tokens)?.flatten_all()?.to_vec1::<f32>()?;
    decay.iter_mut().for_each(|v| *v = v.exp());
    let decay = dev.clone_htod(&decay)?;
    let tiled = u32::from(c.share == KeyHeadShare::Tiled);
    // The host SIMD loop uses FMA, but its scalar tail rounds twice.
    let fused_cols = match simd_level() {
        SimdLevel::Avx512 => dv / 16 * 16,
        SimdLevel::Avx2 => dv / 8 * 8,
        SimdLevel::Neon | SimdLevel::NeonDotProd | SimdLevel::NeonI8mm | SimdLevel::Sme => {
            dv / 4 * 4
        }
        SimdLevel::Scalar => 0,
    };
    let scale = 1.0 / (dk as f32).sqrt();
    let grid = u32::try_from((nv * dv).div_ceil(32)).map_err(candle_core::Error::wrap)?;
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    let func = dev.get_or_load_func("gated_delta_f32", &kernels::GATED_DELTA)?;
    // The kernel writes every output and replaces rather than mutating S:
    // checkpoints, other sessions and pending verification may share it.
    let mut next = unsafe { dev.alloc::<f32>(state.elem_count())? };
    let mut out = unsafe { dev.alloc::<f32>(tokens * nv * dv)? };
    {
        let guards = [q, k, v, beta, state].map(Tensor::storage_and_layout);
        let slices = guards.each_ref().map(|(s, l)| view(s, l));
        let [q, k, v, beta, prev] = slices;
        let (q, k, v, beta, prev) = (q?, k?, v?, beta?, prev?);
        let mut args = func.builder();
        args.arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&decay)
            .arg(&beta)
            .arg(&prev)
            .arg(&mut next)
            .arg(&mut out)
            .arg(&tokens)
            .arg(&nk)
            .arg(&nv)
            .arg(&dk)
            .arg(&dv)
            .arg(&v_stride)
            .arg(&fused_cols)
            .arg(&tiled)
            .arg(&scale);
        // SAFETY: sizes, layouts and device checked above; one writer per column.
        unsafe { args.launch(cfg) }.w()?;
    }
    let wrap = |buf: CudaSlice<f32>, shape| {
        Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(buf, dev.clone())),
            shape,
            BackpropOp::none(),
            false,
        )
    };
    let output = wrap(out, (tokens, nv, dv).into());
    *state = wrap(next, state.shape().clone());
    Ok(output)
}

// Full slots run SwiGLU (`routed_silu_mul_f32`) and all-hit reduction on-device;
// gate/up-only slots run SwiGLU on the host alongside the host down projection.
struct GateUp {
    weights: [QStorage; 2],
    down: Option<(GgmlDType, QStorage)>,
    bytes: u64,
}

impl DeviceExpertSlot for GateUp {
    fn device_bytes(&self) -> u64 {
        self.bytes
    }

    fn held_through_readback() -> bool {
        true
    }
}

/// Full slots (gate/up + down) are the default: the down projection is a third
/// of a cached expert's work and measured ~25% faster decode on a 5060 Ti.
/// `JOSHUA_QWEN4_CUDA_DOWN=0` keeps gate/up only.
fn full_slots_default(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

struct Scratch {
    pairs: CudaSlice<f32>,
    acts: CudaSlice<f32>,
    down: CudaSlice<f32>,
}

impl Scratch {
    fn new(dev: &CudaDevice, rows: usize, hidden: usize) -> Result<Self> {
        // SAFETY: written completely before any read on the CUDA stream.
        Ok(Self {
            pairs: unsafe { dev.alloc::<f32>(2 * MAX_CACHED_ROUTES * rows)? },
            acts: unsafe { dev.alloc::<f32>(MAX_CACHED_ROUTES * rows)? },
            down: unsafe { dev.alloc::<f32>(MAX_CACHED_ROUTES * hidden)? },
        })
    }
}

struct ScratchGuard<'a> {
    cache: &'a GateUpCache,
    buf: Option<Scratch>,
}

impl Deref for ScratchGuard<'_> {
    type Target = Scratch;
    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("scratch present until Drop")
    }
}

impl DerefMut for ScratchGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("scratch present until Drop")
    }
}

impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            if let Ok(mut slot) = self.cache.scratch.lock() {
                if slot.is_none() {
                    *slot = Some(buf);
                }
            }
        }
    }
}

type RoutedPartition = (
    Vec<(usize, Arc<GateUp>)>,
    Vec<(usize, Arc<dyn crate::moe::Expert + Send + Sync>)>,
    Vec<usize>,
);

pub(super) struct GateUpCache {
    uploader: Arc<ExpertUploader<GateUp>>,
    rows: usize,
    hidden: usize,
    pub(super) full: bool,
    scratch: Mutex<Option<Scratch>>,
}

#[repr(C)]
struct Pairs([u64; 2 * MAX_CACHED_ROUTES]);
// SAFETY: matches the by-value array of device pointers in routed_weights.
unsafe impl DeviceRepr for Pairs {}

pub(super) fn attach(
    layers: &mut [Layer],
    device: &Device,
    budget: u64,
    cpu: CpuResidency,
) -> Arc<dyn ExpertResidency> {
    let full = full_slots_default(std::env::var_os("JOSHUA_QWEN4_CUDA_DOWN").as_deref());
    let cache = GateUpCache::new(layers, device, budget, full);
    let cache = if full && cache.is_none() {
        tracing::warn!("qwen4exp: full CUDA slots unavailable (down weights not cacheable here or budget smaller than one slot); trying gate/up only");
        GateUpCache::new(layers, device, budget, false)
    } else {
        cache
    };
    let Some(cache) = cache else {
        tracing::warn!("qwen4exp: CUDA cache needs AVX-512 host decode, up to 8 routes, matching Q4_K gate/up weights and at least one slot; using host experts");
        return Arc::new(cpu);
    };
    let cache = Arc::new(cache);
    for layer in layers {
        if let FeedForward::Moe(m) = &mut layer.ffn {
            m.gate_up_cache = Some(cache.clone());
        }
    }
    Arc::new(
        CompositeResidency::with_device_pool(
            cpu,
            cache.uploader.pool().clone(),
            cache.uploader.clone(),
        )
        .advise_device_resident(true),
    )
}

impl GateUpCache {
    pub(super) fn new(layers: &[Layer], device: &Device, budget: u64, full: bool) -> Option<Self> {
        if simd_level() != SimdLevel::Avx512 {
            return None;
        }
        let mut shape = None;
        let mut max_down = 0;
        let mut projections = Vec::with_capacity(layers.len());
        for layer in layers {
            let FeedForward::Moe(m) = &layer.ffn else {
                projections.push(Vec::new());
                continue;
            };
            if !m.parallel_decode || m.n_expert_used > MAX_CACHED_ROUTES
                || m.layer as usize != projections.len()
            {
                return None;
            }
            let mut pairs = Vec::with_capacity(m.experts.len());
            let mut layer_dtype = None;
            for expert in &m.experts {
                let mut weight = |w: &Weight| {
                    let Weight::Candle(QMatMul::QTensor(q)) = w else {
                        return None;
                    };
                    let dims = q.shape().dims2().ok()?;
                    if q.dtype() != GgmlDType::Q4K
                        || !q.device().is_cpu()
                        || dims.0 == 0
                        || dims.1 == 0
                        || !dims.1.is_multiple_of(256)
                        || *shape.get_or_insert(dims) != dims
                    {
                        return None;
                    }
                    Some(q.clone())
                };
                let pair = [weight(expert.gate.as_ref()?)?, weight(&expert.up)?];
                let down = if full {
                    let Weight::Candle(QMatMul::QTensor(q)) = &expert.down else {
                        return None;
                    };
                    let (rows, hidden) = pair[0].shape().dims2().ok()?;
                    if !q.device().is_cpu()
                        || !matches!(q.dtype(), GgmlDType::Q4K | GgmlDType::Q6K)
                        || *layer_dtype.get_or_insert(q.dtype()) != q.dtype()
                        || !rows.is_multiple_of(256)
                        || q.shape().dims2().ok()? != (hidden, rows)
                    {
                        return None;
                    }
                    max_down = max_down.max(q.dtype().type_size());
                    Some(q.clone())
                } else {
                    None
                };
                pairs.push((pair, down));
            }
            projections.push(pairs);
        }
        let (rows, hidden) = shape?;
        let dtype = GgmlDType::Q4K;
        let elements = rows.checked_mul(hidden)?;
        let blocks = elements / dtype.block_size();
        let padded = blocks.checked_add(candle_core::quantized::cuda::MATRIX_ROW_PADDING / dtype.block_size())?;
        // Reserve the largest layer's slot before upload, settle actual bytes afterwards.
        let pair_size = 2 * dtype.type_size();
        let bytes = padded.checked_mul(pair_size + max_down)? as u64;
        if bytes > budget {
            return None;
        }
        let scratch = device
            .as_cuda_device()
            .ok()
            .and_then(|d| Scratch::new(d, rows, hidden).ok());
        let device = device.clone();
        let upload = move |l: u32, e: u32| {
            let ([gate, up], down) = projections.get(l as usize)?.get(e as usize)?;
            let transfer = |q: &QTensor| {
                let data = q.data()?;
                let raw = blocks * q.dtype().type_size();
                if data.len() != raw {
                    candle_core::bail!("projection has {} bytes, expected {raw}", data.len());
                }
                QStorage::from_data_transfer(data, &device, q.dtype())
            };
            let upload_slot = || -> Result<GateUp> {
                let weights = [transfer(gate)?, transfer(up)?];
                let down = down.as_ref().map(|q| transfer(q).map(|w| (q.dtype(), w))).transpose()?;
                let size = pair_size + down.as_ref().map_or(0, |(dt, _)| dt.type_size());
                Ok(GateUp { weights, down, bytes: (padded * size) as u64 })
            };
            match upload_slot() {
                Ok(slot) => Some(Arc::new(slot)),
                Err(err) => {
                    tracing::warn!("qwen4exp: CUDA gate/up upload ({l}, {e}) failed: {err}");
                    None
                }
            }
        };
        let pool = Arc::new(DeviceResidency::new(budget, bytes, Arc::new(upload)));
        Some(Self {
            uploader: Arc::new(ExpertUploader::spawn(pool)),
            rows,
            hidden,
            full,
            scratch: Mutex::new(scratch),
        })
    }

    pub(super) fn report(&self) -> DeviceCacheReport {
        DeviceCacheReport::of(self.uploader.pool(), Some(&self.uploader))
    }

    /// Whether `(layer, id)` has a slot, without touching recency or the
    /// hit/miss counters (cache-aware routing's residency check).
    pub(super) fn contains(&self, layer: u32, id: u32) -> bool {
        self.uploader.pool().contains(layer, id)
    }

    /// "Is `(layer, id)` resident" over the slot pool alone, for a Tier-2
    /// overflow cache's admission check: unlike the cache, the pool does not
    /// own Tier-1's uploader, so Tier-2 never keeps that alive.
    pub(super) fn pool_contains(&self) -> Arc<dyn Fn(u32, u32) -> bool + Send + Sync> {
        let pool = Arc::clone(self.uploader.pool());
        Arc::new(move |layer, id| pool.contains(layer, id))
    }

    /// "Is every slot taken" over the slot pool alone (see
    /// [`Self::pool_contains`]).
    pub(super) fn pool_full(&self) -> Arc<dyn Fn() -> bool + Send + Sync> {
        let pool = Arc::clone(self.uploader.pool());
        Arc::new(move || pool.resident() >= pool.capacity())
    }

    pub(super) fn set_on_publish(&self, cb: Arc<dyn Fn(u32, u32) + Send + Sync>) {
        self.uploader.pool().set_on_publish(cb);
    }

    #[cfg(test)]
    pub(super) fn acquire(&self, layer: u32, id: u32) {
        self.uploader.pool().acquire(layer, id);
        self.uploader.wait_idle();
    }

    pub(super) fn verify(
        &self,
        moe: &Moe,
        x: &Tensor,
        indices: &Tensor,
        weights: &Tensor,
    ) -> Result<(Tensor, Vec<u32>)> {
        let (tokens, h) = x.dims2()?;
        let k = moe.n_expert_used;
        let routes = crate::moe::Routing::read(indices, weights)?;
        if k == 0 || k > MAX_CACHED_ROUTES || routes.ids.len() != tokens * k
            || routes.weights.len() != tokens * k
        {
            candle_core::bail!("invalid CUDA verification routes");
        }
        let mut y = vec![0f32; tokens * h];
        for (t, ids) in routes.ids.chunks_exact(k).enumerate() {
            for (s, &id) in ids.iter().enumerate() {
                crate::moe::check_expert_id(moe.arch, id as usize, moe.experts.len(), t, s)?;
            }
            let outputs = self.decode(moe, ids, &x.narrow(0, t, 1)?)?;
            // Match prefill's expert-major reduction, including duplicate routes.
            let mut order: [usize; MAX_CACHED_ROUTES] = std::array::from_fn(|s| s);
            order[..k].sort_unstable_by_key(|&s| (ids[s], s));
            for &s in &order[..k] {
                crate::moe::accumulate_cpu_expert(
                    &outputs[s], h, std::iter::once((t as u32, routes.weights[t * k + s])), &mut y,
                )?;
            }
        }
        Ok((Tensor::from_vec(y, (tokens, h), x.device())?, routes.ids))
    }

    pub(super) fn decode(&self, moe: &Moe, ids: &[u32], x: &Tensor) -> Result<Vec<Tensor>> {
        self.decode_with(moe, ids, x, false)
    }

    /// Whether expert `e` of `moe` counts as cached for a cached-experts
    /// draft pass: its slot is resident, and with gate/up-only slots the
    /// host `down` projection it still runs has all its pages in RAM.
    pub(super) fn draft_cached(&self, moe: &Moe, e: usize) -> bool {
        if !self.uploader.pool().contains(moe.layer, e as u32) {
            return moe
                .overflow_cache
                .as_ref()
                .is_some_and(|t2| t2.pool.contains(moe.layer, e as u32));
        }
        self.full
            || moe
                .experts
                .get(e)
                .and_then(|m| m.prefetch.as_ref())
                .and_then(|h| crate::mmap_tensor::MmapPrefetch::mapped_range(&*h.down))
                .and_then(|r| r.resident_pages())
                .is_none_or(|(resident, total)| resident == total)
    }

    fn acquire_scratch(&self, dev: &CudaDevice) -> Result<ScratchGuard<'_>> {
        let buf = self
            .scratch
            .lock()
            .ok()
            .and_then(|mut s| s.take());
        let buf = match buf {
            Some(b) => b,
            None => Scratch::new(dev, self.rows, self.hidden)?,
        };
        Ok(ScratchGuard {
            cache: self,
            buf: Some(buf),
        })
    }

    fn partition_routes(&self, moe: &Moe, ids: &[u32], draft: bool) -> RoutedPartition {
        let pool = self.uploader.pool();
        let t1_full = pool.resident() >= pool.capacity();
        let mut hits = Vec::with_capacity(ids.len());
        let mut t2_hits = Vec::with_capacity(ids.len());
        let mut misses = Vec::with_capacity(ids.len());
        for (slot, &id) in ids.iter().enumerate() {
            let hit = if draft { pool.peek(moe.layer, id) } else { pool.lookup(moe.layer, id) };
            if let Some(weights) = hit {
                hits.push((slot, weights));
                continue;
            }
            if !draft && (!t1_full || pool.is_hot(moe.layer, id)) {
                self.uploader.request(moe.layer, id);
            }
            if let Some(t2) = &moe.overflow_cache {
                let handles = moe.experts.get(id as usize).and_then(|m| m.prefetch.as_ref());
                let t2_hit = if draft {
                    if t2.tier_order == crate::placement::ResolvedOverflowTierOrder::AfterRam
                        && crate::moe::host_expert_confirmed_resident(handles)
                    {
                        t2.ram_hits
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        None
                    } else {
                        t2.pool
                            .peek(moe.layer, id)
                            .map(|d| d as Arc<dyn crate::moe::Expert + Send + Sync>)
                    }
                } else {
                    t2.lookup_overflow(moe.layer, id, t1_full, handles)
                };
                if let Some(dev) = t2_hit {
                    t2_hits.push((slot, dev));
                    continue;
                }
            }
            misses.push(slot);
        }
        (hits, t2_hits, misses)
    }

    /// Decode a single MoE row directly against `topk_idx` and `weights`.
    /// When every active expert hits full Tier-1 CUDA slots, SwiGLU and the
    /// weighted reduction stay on-device with zero DtoH/HtoD transfers.
    pub(super) fn decode_row(
        &self,
        moe: &Moe,
        x: &Tensor,
        topk_idx: &Tensor,
        weights: &Tensor,
    ) -> Result<(Tensor, Vec<u32>)> {
        let ids: Vec<u32> = topk_idx.flatten_all()?.to_vec1()?;
        for (s, &e) in ids.iter().enumerate() {
            crate::moe::check_expert_id(moe.arch, e as usize, moe.experts.len(), 0, s)?;
        }
        let (hits, t2_hits, misses) = self.partition_routes(moe, &ids, false);
        if self.full
            && !hits.is_empty()
            && hits.len() <= MAX_CACHED_ROUTES
            && misses.is_empty()
            && t2_hits.is_empty()
            && x.device().is_cuda()
            && x.dtype() == DType::F32
            && x.dims() == [1, self.hidden]
            && x.is_contiguous()
            && weights.device().is_cuda()
            && weights.dtype() == DType::F32
            && weights.elem_count() == hits.len()
        {
            let dev = x.device().as_cuda_device()?;
            let mut scratch = self.acquire_scratch(dev)?;
            let (xs, xl) = x.storage_and_layout();
            let xv = view(&xs, xl)?;
            let n_hits = hits.len();
            self.run_full_on_device(dev, &hits, &xv, &mut scratch)?;
            let w_contig = weights.contiguous()?;
            let (ws, wl) = w_contig.storage_and_layout();
            let wv = view(&ws, wl)?;
            let down_v = scratch.down.slice(0..n_hits * self.hidden);
            // SAFETY: kernel writes every element in 0..self.hidden before use.
            let mut out_buf = unsafe { dev.alloc::<f32>(self.hidden)? };
            let func = dev.get_or_load_func("routed_weighted_sum_f32", &kernels::QUANTIZED)?;
            let cfg = LaunchConfig::for_num_elems(self.hidden as u32);
            let mut args = func.builder();
            args.arg(&down_v)
                .arg(&wv)
                .arg(&mut out_buf)
                .arg(&self.hidden)
                .arg(&n_hits);
            unsafe { args.launch(cfg) }.w()?;
            let out_tensor = Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(out_buf, dev.clone())),
                candle_core::Shape::from((1, self.hidden)),
                BackpropOp::none(),
                false,
            );
            return Ok((out_tensor, ids));
        }
        let outs = self.run_partitioned(moe, &ids, hits, t2_hits, misses, x, false)?;
        let out = Tensor::stack(&outs, 0)?;
        let out = crate::moe::on_device(&out, x.device())?;
        let w = weights.reshape((moe.n_expert_used, 1, 1))?;
        let y = out.broadcast_mul(&w)?.sum(0)?;
        Ok((y, ids))
    }

    /// [`Self::decode`]; `draft` (a cached-experts draft pass) reads the
    /// pool without refreshing recency and requests no uploads.
    pub(super) fn decode_with(&self, moe: &Moe, ids: &[u32], x: &Tensor, draft: bool) -> Result<Vec<Tensor>> {
        let (hits, t2_hits, misses) = self.partition_routes(moe, ids, draft);
        self.run_partitioned(moe, ids, hits, t2_hits, misses, x, draft)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_partitioned(
        &self,
        moe: &Moe,
        ids: &[u32],
        hits: Vec<(usize, Arc<GateUp>)>,
        t2_hits: Vec<(usize, Arc<dyn crate::moe::Expert + Send + Sync>)>,
        misses: Vec<usize>,
        x: &Tensor,
        draft: bool,
    ) -> Result<Vec<Tensor>> {
        let mut out = vec![None; ids.len()];
        // Stage host / Tier-2 input copies BEFORE launching Tier-1 expert
        // kernels: `on_device(x, Cpu)` runs on the same FIFO CUDA stream as
        // Tier-1 and would otherwise block until those kernels finish.
        let t0 = std::time::Instant::now();
        let host = if misses.is_empty() {
            None
        } else {
            Some(crate::moe::on_device(x, &Device::Cpu)?)
        };
        let x_t2 = if t2_hits.is_empty() {
            None
        } else {
            let t2 = moe.overflow_cache.as_ref().expect("t2_hits implies overflow_cache");
            Some(crate::moe::on_device(x, &t2.device)?)
        };
        let t1 = std::time::Instant::now();

        // Enqueue Tier-1 CUDA hit experts asynchronously FIRST so the GPU
        // executes while the host runs CPU miss experts (and Tier-2 runs).
        // `scratch` and `hits` stay alive until after `clone_dtoh` completes.
        let pending = if hits.is_empty() {
            None
        } else {
            let dev = x.device().as_cuda_device()?;
            if x.dims() != [1, self.hidden] || !x.is_contiguous() {
                candle_core::bail!("invalid CUDA gate/up decode layout");
            }
            let mut scratch = self.acquire_scratch(dev)?;
            {
                let (xs, xl) = x.storage_and_layout();
                let xv = view(&xs, xl)?;
                if self.full {
                    self.run_full_on_device(dev, &hits, &xv, &mut scratch)?;
                } else {
                    let mut pairs_out = scratch.pairs.slice_mut(0..2 * hits.len() * self.rows);
                    self.launch_routed(dev, &hits, &xv, &mut pairs_out, false)?;
                }
            }
            Some((dev, scratch, hits))
        };

        // Run Tier-2 hits and CPU misses using the full matmul pool (no worker
        // thread wasted blocking in Tier-1 `clone_dtoh`).
        let rest_res = (|| -> Result<Vec<(usize, Tensor)>> {
            if t2_hits.is_empty() {
                let Some(host) = host.as_ref() else {
                    return Ok(Vec::new());
                };
                let _busy = moe
                    .overflow_cache
                    .as_ref()
                    .and_then(|t2| t2.busy_guard_indexed(moe.layer, ids, &misses));
                return crate::simd::in_matmul_pool(|| {
                    misses
                        .par_iter()
                        .map(|&slot| {
                            let y = moe.experts[ids[slot] as usize].forward(host)?;
                            Ok((slot, y))
                        })
                        .collect::<Result<Vec<_>>>()
                });
            }
            let t2 = moe.overflow_cache.as_ref().expect("t2_hits implies overflow_cache");
            let x_t2 = x_t2.as_ref().expect("x_t2 staged for non-empty t2_hits");
            let grouped = if t2_hits.len() > 1 {
                let t2_refs: Vec<&(dyn crate::moe::Expert + Send + Sync)> =
                    t2_hits.iter().map(|(_, dev)| dev.as_ref()).collect();
                super::DeviceExpert::forward_group(x_t2, &t2_refs)?
            } else {
                None
            };
            let t2_outs = if grouped.is_none() {
                let mut outs = Vec::with_capacity(t2_hits.len());
                for (_, dev) in &t2_hits {
                    outs.push(dev.forward(x_t2)?);
                }
                outs
            } else {
                Vec::new()
            };
            let t2_t = std::time::Instant::now();
            let mut combined = match &host {
                Some(h) => {
                    let _busy = t2.busy_guard_indexed(moe.layer, ids, &misses);
                    crate::simd::in_matmul_pool(|| {
                        misses
                            .par_iter()
                            .map(|&slot| {
                                let y = moe.experts[ids[slot] as usize].forward(h)?;
                                Ok((slot, y))
                            })
                            .collect::<Result<Vec<_>>>()
                    })?
                }
                None => Vec::with_capacity(t2_hits.len()),
            };
            let t3 = std::time::Instant::now();
            let rows = match grouped {
                Some(g) => g,
                None if t2_outs.len() == 1 => t2_outs[0].clone(),
                None => Tensor::cat(&t2_outs, 0)?,
            };
            let rows = crate::moe::on_device(&rows, &Device::Cpu)?;
            if t2_hits.len() == 1 && rows.dim(0)? == 1 {
                combined.push((t2_hits[0].0, rows.into_owned()));
            } else if !t2_outs.is_empty() {
                let mut start = 0usize;
                for (i, (slot, _)) in t2_hits.iter().enumerate() {
                    let n = t2_outs[i].dim(0)?;
                    combined.push((*slot, rows.narrow(0, start, n)?));
                    start += n;
                }
            } else {
                for (i, (slot, _)) in t2_hits.iter().enumerate() {
                    combined.push((*slot, rows.narrow(0, i, 1)?));
                }
            }
            let t4 = std::time::Instant::now();
            if !draft {
                t2.timing
                    .record(true, [t0, t1, t2_t, t3, t4], t2_hits.len(), misses.len());
            }
            Ok(combined)
        })();

        // Synchronize/read back Tier-1 only after CPU misses and Tier-2 launch
        // have finished. On CPU/T2 error, drain the stream before dropping
        // `scratch` and `hits`.
        let rest = match rest_res {
            Ok(r) => r,
            Err(e) => {
                if let Some((dev, _scratch, _hits)) = pending {
                    let _ = candle_core::backend::BackendDevice::synchronize(dev);
                }
                return Err(e);
            }
        };

        let gpu = if let Some((dev, scratch, hits)) = pending {
            if self.full {
                let ys = dev.clone_dtoh(&scratch.down.slice(0..hits.len() * self.hidden))?;
                drop(scratch);
                let ys = Tensor::from_vec(ys, (hits.len(), self.hidden), &Device::Cpu)?;
                hits.iter()
                    .enumerate()
                    .map(|(i, (slot, _))| Ok((*slot, ys.narrow(0, i, 1)?)))
                    .collect::<Result<Vec<_>>>()?
            } else {
                let pairs = dev.clone_dtoh(&scratch.pairs.slice(0..2 * hits.len() * self.rows))?;
                drop(scratch);
                crate::simd::in_matmul_pool(|| {
                    hits.par_iter()
                        .zip(pairs.par_chunks_exact(2 * self.rows))
                        .map(|(&(slot, _), pair)| {
                            let (gate, up) = pair.split_at(self.rows);
                            let act = crate::simd::fused_swiglu_f32(gate, up);
                            let act = Tensor::from_vec(act, (1, self.rows), &Device::Cpu)?;
                            let y = moe.experts[ids[slot] as usize].down.forward(&act)?;
                            Ok((slot, y))
                        })
                        .collect::<Result<Vec<_>>>()
                })?
            }
        } else {
            Vec::new()
        };

        for (slot, y) in gpu.into_iter().chain(rest) {
            out[slot] = Some(y);
        }
        Ok(out
            .into_iter()
            .map(|y| y.expect("every route is a hit or a miss"))
            .collect())
    }

    fn launch_routed(
        &self,
        dev: &CudaDevice,
        hits: &[(usize, Arc<GateUp>)],
        x: &CudaView<'_, f32>,
        out: &mut CudaViewMut<'_, f32>,
        down: bool,
    ) -> Result<()> {
        let (rows, cols, stride) = if down {
            (self.hidden, self.rows, self.rows)
        } else {
            (self.rows, self.hidden, 0)
        };
        if hits.is_empty() || hits.len() > MAX_CACHED_ROUTES {
            candle_core::bail!("invalid CUDA gate/up decode layout");
        }
        let stream = dev.cuda_stream();
        let mut pairs = Pairs([0; 2 * MAX_CACHED_ROUTES]);
        let mut guards = Vec::with_capacity(2 * hits.len());
        let mut kernel = "routed_q4k_f32";
        for (_, hit) in hits {
            let weights = if down {
                let (dtype, w) = hit.down.as_ref().expect("validated full slot");
                if *dtype == GgmlDType::Q6K {
                    kernel = "routed_q6k_f32";
                }
                std::slice::from_ref(w)
            } else {
                hit.weights.as_slice()
            };
            for w in weights {
                let (ptr, guard) = w.device_ptr_with_guard(&stream)?;
                pairs.0[guards.len()] = ptr as u64;
                guards.push(guard);
            }
        }
        let blocks = cols / 256;
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows.div_ceil(8)).map_err(candle_core::Error::wrap)?,
                guards.len() as u32,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_func(kernel, &kernels::QUANTIZED)?;
        let mut args = func.builder();
        args.arg(&pairs)
            .arg(x)
            .arg(out)
            .arg(&rows)
            .arg(&blocks)
            .arg(&stride);
        // SAFETY: every half warp writes one row; guards keep weights live
        // through kernel launch on the ordered CUDA stream.
        unsafe { args.launch(cfg) }.w()?;
        Ok(())
    }

    fn run_full_on_device(
        &self,
        dev: &CudaDevice,
        hits: &[(usize, Arc<GateUp>)],
        x: &CudaView<'_, f32>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let n_hits = hits.len();
        {
            let mut pairs_out = scratch.pairs.slice_mut(0..2 * n_hits * self.rows);
            self.launch_routed(dev, hits, x, &mut pairs_out, false)?;
        }
        {
            let pairs_in = scratch.pairs.slice(0..2 * n_hits * self.rows);
            let mut acts_out = scratch.acts.slice_mut(0..n_hits * self.rows);
            let func = dev.get_or_load_func("routed_silu_mul_f32", &kernels::QUANTIZED)?;
            let cfg = LaunchConfig::for_num_elems((n_hits * self.rows) as u32);
            let mut args = func.builder();
            args.arg(&pairs_in)
                .arg(&mut acts_out)
                .arg(&self.rows)
                .arg(&n_hits);
            // SAFETY: equal lengths sized from n_hits * rows on the ordered stream.
            unsafe { args.launch(cfg) }.w()?;
        }
        {
            let acts_in = scratch.acts.slice(0..n_hits * self.rows);
            let mut down_out = scratch.down.slice_mut(0..n_hits * self.hidden);
            self.launch_routed(dev, hits, &acts_in, &mut down_out, true)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::full_slots_default;
    use std::ffi::OsStr;

    #[test]
    fn swiglu_f32_matches_candle_silu_mul_and_edges() -> candle_core::Result<()> {
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let edges: [f32; 18] = [
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 10.0, -10.0, 25.0, -25.0, 88.0, -88.0, 100.0, -100.0,
            1e-6, -1e-6, 1e-37, -1e-37,
        ];
        // Test aligned lengths (including non-multiple-of-4 tails and >BLOCK).
        for n in [1usize, 2, 3, 4, 7, 16, 18, 257, 1024] {
            let g_vec: Vec<f32> = (0..n).map(|i| edges[i % edges.len()]).collect();
            let u_vec: Vec<f32> = (0..n)
                .map(|i| edges[(i * 5 + 3) % edges.len()] * 0.75 + 0.125)
                .collect();
            let g = candle_core::Tensor::from_vec(g_vec, (1, n), &dev)?;
            let u = candle_core::Tensor::from_vec(u_vec, (1, n), &dev)?;
            let want = (candle_nn::ops::silu(&g)? * &u)?;
            let got = super::swiglu(&g, &u)?.expect("swiglu_f32 fast path");
            let gv = got.flatten_all()?.to_vec1::<f32>()?;
            let wv = want.flatten_all()?.to_vec1::<f32>()?;
            for (i, (&a, &b)) in gv.iter().zip(&wv).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "n={n} idx={i}: gpu={a} ref={b}");
            }
        }
        // Unaligned start offset (narrow by 1 float so ptr % 16 != 0).
        let g_big = candle_core::Tensor::randn(0f32, 3f32, 65, &dev)?;
        let u_big = candle_core::Tensor::randn(0f32, 3f32, 65, &dev)?;
        let g_un = g_big.narrow(0, 1, 61)?;
        let u_un = u_big.narrow(0, 1, 61)?;
        let want = (candle_nn::ops::silu(&g_un)? * &u_un)?;
        let got = super::swiglu(&g_un, &u_un)?.expect("unaligned swiglu_f32");
        let gv = got.to_vec1::<f32>()?;
        let wv = want.to_vec1::<f32>()?;
        for (i, (&a, &b)) in gv.iter().zip(&wv).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "unaligned idx={i}: gpu={a} ref={b}");
        }
        // Non-contiguous / CPU / mismatched fallbacks return Ok(None).
        let nc = candle_core::Tensor::randn(0f32, 1f32, (4, 8), &dev)?.t()?;
        let c = candle_core::Tensor::randn(0f32, 1f32, (8, 4), &dev)?;
        assert!(super::swiglu(&nc, &c)?.is_none());
        let cpu = candle_core::Tensor::zeros((1, 8), candle_core::DType::F32, &candle_core::Device::Cpu)?;
        assert!(super::swiglu(&cpu, &cpu)?.is_none());
        let wrong = candle_core::Tensor::zeros((1, 4), candle_core::DType::F32, &dev)?;
        assert!(super::swiglu(&c, &wrong)?.is_none());
        Ok(())
    }

    #[test]
    fn full_slots_are_the_default_unless_explicitly_disabled() {
        assert!(full_slots_default(None));
        assert!(full_slots_default(Some(OsStr::new("1"))));
        assert!(full_slots_default(Some(OsStr::new(""))));
        assert!(!full_slots_default(Some(OsStr::new("0"))));
    }

    #[test]
    fn routed_silu_mul_matches_host_bitwise() -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        let rows = 16usize;
        let n_hits = 2usize;
        let vals: Vec<f32> = vec![
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 10.0, -10.0,
            25.0, -25.0, 88.0, -88.0, 1e-6, -1e-6, 1e-37, -1e-37,
        ];
        let mut pairs = Vec::with_capacity(2 * n_hits * rows);
        for h in 0..n_hits {
            for r in 0..rows {
                pairs.push(vals[(r + h * 3) % vals.len()]);
            }
            for r in 0..rows {
                pairs.push(vals[(r * 5 + h + 1) % vals.len()] * 0.75 + 0.125);
            }
        }
        let mut expected = vec![0f32; n_hits * rows];
        for h in 0..n_hits {
            let g = &pairs[(2 * h) * rows..(2 * h + 1) * rows];
            let u = &pairs[(2 * h + 1) * rows..(2 * h + 2) * rows];
            let dst = &mut expected[h * rows..(h + 1) * rows];
            crate::simd::fused_swiglu_into(g, u, dst);
        }
        let d_pairs_t = candle_core::Tensor::from_vec(pairs, (n_hits * 2, rows), &dev)?;
        let (ps, pl) = d_pairs_t.storage_and_layout();
        let d_pairs = super::view(&ps, pl)?;
        let mut d_acts = unsafe { cuda.alloc::<f32>(n_hits * rows)? };
        let func = cuda.get_or_load_func("routed_silu_mul_f32", &kernels::QUANTIZED)?;
        let cfg = LaunchConfig::for_num_elems((n_hits * rows) as u32);
        let mut args = func.builder();
        args.arg(&d_pairs).arg(&mut d_acts).arg(&rows).arg(&n_hits);
        unsafe { args.launch(cfg) }.w()?;
        let got = cuda.clone_dtoh(&d_acts)?;
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "idx {i}: gpu={a} cpu={b}");
        }
        Ok(())
    }

    #[test]
    fn routed_weighted_sum_matches_broadcast_mul_sum_bitwise() -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        let (n_hits, hidden) = (4usize, 256usize);
        let down_data: Vec<f32> = (0..n_hits * hidden)
            .map(|i| ((i as f32) * 0.173 + 0.5).sin() * 2.0)
            .collect();
        let w_data = vec![0.43f32, 0.29, 0.19, 0.09];
        let down_t = candle_core::Tensor::from_vec(down_data.clone(), (n_hits, hidden), &dev)?;
        let w_t = candle_core::Tensor::from_vec(w_data.clone(), n_hits, &dev)?;
        // Bit-exact against the sequential `dispatch_decode_rows` order (`0..n_hits`).
        let mut seq_want = vec![0f32; hidden];
        for h in 0..n_hits {
            let w = w_data[h];
            for c in 0..hidden {
                seq_want[c] += down_data[h * hidden + c] * w;
            }
        }
        // Within 1e-6 of Candle's CUDA `sum(0)` (which may reduce in tree order).
        let tree_want = down_t
            .reshape((n_hits, 1, hidden))?
            .broadcast_mul(&w_t.reshape((n_hits, 1, 1))?)?
            .sum(0)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (ds, dl) = down_t.storage_and_layout();
        let dv = super::view(&ds, dl)?;
        let (ws, wl) = w_t.storage_and_layout();
        let wv = super::view(&ws, wl)?;
        let mut d_out = unsafe { cuda.alloc::<f32>(hidden)? };
        let func = cuda.get_or_load_func("routed_weighted_sum_f32", &kernels::QUANTIZED)?;
        let cfg = LaunchConfig::for_num_elems(hidden as u32);
        let mut args = func.builder();
        args.arg(&dv).arg(&wv).arg(&mut d_out).arg(&hidden).arg(&n_hits);
        unsafe { args.launch(cfg) }.w()?;
        let got = cuda.clone_dtoh(&d_out)?;
        for (i, ((a, b), t)) in got.iter().zip(&seq_want).zip(&tree_want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "seq mismatch idx {i}: gpu={a} ref={b}");
            assert!((a - t).abs() <= 1e-6, "tree mismatch idx {i}: gpu={a} tree={t}");
        }
        Ok(())
    }
}
