use super::{
    DeltaInputs, FeedForward, KeyHeadShare, Layer, Moe, SsmConfig, Weight, MAX_CACHED_ROUTES,
};
use crate::residency::{
    CompositeResidency, CpuResidency, DeviceCacheReport, DeviceExpertSlot, DeviceResidency,
    ExpertResidency, ExpertUploader,
};
use crate::simd::{simd_level, SimdLevel};
use candle_core::cuda_backend::cudarc::driver::{
    CudaSlice, CudaView, DeviceRepr, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::{kernels, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{CudaStorage, Device, Layout, Result, Storage, Tensor};
use rayon::prelude::*;
use std::sync::Arc;

fn view<'a>(storage: &'a Storage, layout: &Layout) -> Result<CudaView<'a, f32>> {
    let Storage::Cuda(s) = storage else {
        candle_core::bail!("expected CUDA f32 storage");
    };
    Ok(s.as_cuda_slice::<f32>()?.slice(layout.start_offset()..))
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
        SimdLevel::Neon => dv / 4 * 4,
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

// SwiGLU stays on the host for exact expf rounding.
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

pub(super) struct GateUpCache {
    uploader: Arc<ExpertUploader<GateUp>>,
    rows: usize,
    hidden: usize,
    pub(super) full: bool,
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

    /// [`Self::decode`]; `draft` (a cached-experts draft pass) reads the
    /// pool without refreshing recency and requests no uploads.
    pub(super) fn decode_with(&self, moe: &Moe, ids: &[u32], x: &Tensor, draft: bool) -> Result<Vec<Tensor>> {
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
        let mut out = vec![None; ids.len()];
        crate::simd::in_matmul_pool(|| -> Result<()> {
            let (gpu, rest) = rayon::join(
                || -> Result<Vec<_>> {
                    if hits.is_empty() {
                        return Ok(Vec::new());
                    }
                    let pairs = self.project(&hits, x, false)?;
                    if self.full {
                        let mut acts = vec![0f32; hits.len() * self.rows];
                        for (pair, dst) in pairs
                            .chunks_exact(2 * self.rows)
                            .zip(acts.chunks_exact_mut(self.rows))
                        {
                            let (gate, up) = pair.split_at(self.rows);
                            crate::simd::fused_swiglu_into(gate, up, dst);
                        }
                        let acts = Tensor::from_vec(acts, (hits.len(), self.rows), x.device())?;
                        let ys = self.project(&hits, &acts, true)?;
                        let ys = Tensor::from_vec(ys, (hits.len(), self.hidden), &Device::Cpu)?;
                        return hits.iter().enumerate()
                            .map(|(i, (slot, _))| Ok((*slot, ys.narrow(0, i, 1)?)))
                            .collect();
                    }
                    hits.par_iter()
                        .zip(pairs.par_chunks_exact(2 * self.rows))
                        .map(|(&(slot, _), pair)| {
                            let (gate, up) = pair.split_at(self.rows);
                            let act = crate::simd::fused_swiglu_f32(gate, up);
                            let act = Tensor::from_vec(act, (1, self.rows), &Device::Cpu)?;
                            let y = moe.experts[ids[slot] as usize].down.forward(&act)?;
                            Ok((slot, y))
                        })
                        .collect()
                },
                || -> Result<Vec<_>> {
                    if t2_hits.is_empty() {
                        if misses.is_empty() {
                            return Ok(Vec::new());
                        }
                        let host = crate::moe::on_device(x, &Device::Cpu)?;
                        let _busy = moe
                            .overflow_cache
                            .as_ref()
                            .and_then(|t2| t2.busy_guard_indexed(moe.layer, ids, &misses));
                        return misses
                            .par_iter()
                            .map(|&slot| {
                                let y = moe.experts[ids[slot] as usize].forward(&host)?;
                                Ok((slot, y))
                            })
                            .collect::<Result<Vec<_>>>();
                    }
                    let t2 = moe.overflow_cache.as_ref().expect("t2_hits implies overflow_cache");
                    let t0 = std::time::Instant::now();
                    let host = if misses.is_empty() {
                        None
                    } else {
                        Some(crate::moe::on_device(x, &Device::Cpu)?)
                    };
                    let t1 = std::time::Instant::now();
                    let x_t2 = crate::moe::on_device(x, &t2.device)?;
                    let grouped = if t2_hits.len() > 1 {
                        let t2_refs: Vec<&(dyn crate::moe::Expert + Send + Sync)> =
                            t2_hits.iter().map(|(_, dev)| dev.as_ref()).collect();
                        super::DeviceExpert::forward_group(&x_t2, &t2_refs)?
                    } else {
                        None
                    };
                    let t2_outs = if grouped.is_none() {
                        let mut outs = Vec::with_capacity(t2_hits.len());
                        for (_, dev) in &t2_hits {
                            outs.push(dev.forward(&x_t2)?);
                        }
                        outs
                    } else {
                        Vec::new()
                    };
                    let t2_t = std::time::Instant::now();
                    let mut combined = match &host {
                        Some(h) => {
                            let _busy = t2.busy_guard_indexed(moe.layer, ids, &misses);
                            misses
                                .par_iter()
                                .map(|&slot| {
                                    let y = moe.experts[ids[slot] as usize].forward(h)?;
                                    Ok((slot, y))
                                })
                                .collect::<Result<Vec<_>>>()?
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
                },
            );
            for (slot, y) in gpu?.into_iter().chain(rest?) {
                out[slot] = Some(y);
            }
            Ok(())
        })?;
        Ok(out
            .into_iter()
            .map(|y| y.expect("every route is a hit or a miss"))
            .collect())
    }

    fn project(&self, hits: &[(usize, Arc<GateUp>)], x: &Tensor, down: bool) -> Result<Vec<f32>> {
        let (rows, cols, inputs, stride) = if down {
            (self.hidden, self.rows, hits.len(), self.rows)
        } else {
            (self.rows, self.hidden, 1, 0)
        };
        if hits.is_empty()
            || hits.len() > MAX_CACHED_ROUTES
            || x.dims() != [inputs, cols]
            || !x.is_contiguous()
        {
            candle_core::bail!("invalid CUDA gate/up decode layout");
        }
        let dev = x.device().as_cuda_device()?;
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
        let (s, l) = x.storage_and_layout();
        let x = view(&s, l)?;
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
        // SAFETY: every half warp writes one row, all weights have the same
        // checked shape and dtype per layer and stay live through the readback.
        let mut out = unsafe { dev.alloc::<f32>(guards.len() * rows)? };
        let mut args = func.builder();
        args.arg(&pairs)
            .arg(&x)
            .arg(&mut out)
            .arg(&rows)
            .arg(&blocks)
            .arg(&stride);
        unsafe { args.launch(cfg) }.w()?;
        dev.clone_dtoh(&out)
    }
}

#[cfg(test)]
mod tests {
    use super::full_slots_default;
    use std::ffi::OsStr;

    #[test]
    fn full_slots_are_the_default_unless_explicitly_disabled() {
        assert!(full_slots_default(None));
        assert!(full_slots_default(Some(OsStr::new("1"))));
        assert!(full_slots_default(Some(OsStr::new(""))));
        assert!(!full_slots_default(Some(OsStr::new("0"))));
    }
}
