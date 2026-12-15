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

// Keep SwiGLU (including host expf) and the mixed Q4_K/Q6_K down projection
// on the CPU. Only the two uniform Q4_K matrices occupy a device slot.
struct GateUp {
    weights: [QStorage; 2],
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

pub(super) struct GateUpCache {
    uploader: Arc<ExpertUploader<GateUp>>,
    rows: usize,
    hidden: usize,
}

#[repr(C)]
struct Pairs([u64; 2 * MAX_CACHED_ROUTES]);
// SAFETY: matches the by-value array of device pointers in q4k_pairs.
unsafe impl DeviceRepr for Pairs {}

pub(super) fn attach(
    layers: &mut [Layer],
    device: &Device,
    budget: u64,
    cpu: CpuResidency,
) -> Arc<dyn ExpertResidency> {
    let Some(cache) = GateUpCache::new(layers, device, budget) else {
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
    fn new(layers: &[Layer], device: &Device, budget: u64) -> Option<Self> {
        if simd_level() != SimdLevel::Avx512 {
            return None;
        }
        let mut shape = None;
        let mut projections = Vec::with_capacity(layers.len());
        for layer in layers {
            let FeedForward::Moe(m) = &layer.ffn else {
                projections.push(Vec::new());
                continue;
            };
            if !m.parallel_decode || m.n_expert_used > MAX_CACHED_ROUTES {
                return None;
            }
            let mut pairs = Vec::with_capacity(m.experts.len());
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
                pairs.push([weight(expert.gate.as_ref()?)?, weight(&expert.up)?]);
            }
            projections.push(pairs);
        }
        let (rows, hidden) = shape?;
        let dtype = GgmlDType::Q4K;
        let elements = rows.checked_mul(hidden)?;
        let raw = elements / dtype.block_size() * dtype.type_size();
        let padding = candle_core::quantized::cuda::MATRIX_ROW_PADDING / dtype.block_size()
            * dtype.type_size();
        let bytes = raw.checked_add(padding)?.checked_mul(2)? as u64;
        if bytes > budget {
            return None;
        }
        let device = device.clone();
        let upload = move |l: u32, e: u32| {
            let [gate, up] = projections.get(l as usize)?.get(e as usize)?;
            let transfer = |q: &QTensor| {
                let data = q.data()?;
                if data.len() != raw {
                    candle_core::bail!("Q4_K projection has {} bytes, expected {raw}", data.len());
                }
                QStorage::from_data_transfer(data, &device, dtype)
            };
            let pair = || -> Result<_> { Ok([transfer(gate)?, transfer(up)?]) };
            match pair() {
                Ok(weights) => Some(Arc::new(GateUp { weights, bytes })),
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
        })
    }

    pub(super) fn report(&self) -> DeviceCacheReport {
        DeviceCacheReport::of(self.uploader.pool(), Some(&self.uploader))
    }

    #[cfg(test)]
    pub(super) fn wait_idle(&self) {
        self.uploader.wait_idle();
    }

    pub(super) fn decode(&self, moe: &Moe, ids: &[u32], x: &Tensor) -> Result<Vec<Tensor>> {
        let pool = self.uploader.pool();
        let mut hits = Vec::with_capacity(ids.len());
        let mut misses = Vec::with_capacity(ids.len());
        for (slot, &id) in ids.iter().enumerate() {
            if let Some(weights) = pool.lookup(moe.layer, id) {
                hits.push((slot, weights));
            } else {
                misses.push(slot);
                // Fill free space from actual routes, then admit only hot
                // replacements rather than streaming every miss over PCIe.
                if pool.resident() < pool.capacity() || pool.is_hot(moe.layer, id) {
                    self.uploader.request(moe.layer, id);
                }
            }
        }
        let mut out = vec![None; ids.len()];
        crate::simd::in_matmul_pool(|| -> Result<()> {
            let (gpu, cpu) = rayon::join(
                || -> Result<Vec<_>> {
                    if hits.is_empty() {
                        return Ok(Vec::new());
                    }
                    let pairs = self.project(&hits, x)?;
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
                || {
                    if misses.is_empty() {
                        return Ok(Vec::new());
                    }
                    let host = crate::moe::on_device(x, &Device::Cpu)?;
                    misses
                        .par_iter()
                        .map(|&slot| {
                            let y = moe.experts[ids[slot] as usize].forward(&host)?;
                            Ok((slot, y))
                        })
                        .collect::<Result<Vec<_>>>()
                },
            );
            for (slot, y) in gpu?.into_iter().chain(cpu?) {
                out[slot] = Some(y);
            }
            Ok(())
        })?;
        Ok(out
            .into_iter()
            .map(|y| y.expect("every route is a hit or a miss"))
            .collect())
    }

    fn project(&self, hits: &[(usize, Arc<GateUp>)], x: &Tensor) -> Result<Vec<f32>> {
        if hits.is_empty()
            || hits.len() > MAX_CACHED_ROUTES
            || x.dims() != [1, self.hidden]
            || !x.is_contiguous()
        {
            candle_core::bail!("invalid CUDA gate/up decode layout");
        }
        let dev = x.device().as_cuda_device()?;
        let stream = dev.cuda_stream();
        let mut pairs = Pairs([0; 2 * MAX_CACHED_ROUTES]);
        let mut guards = Vec::with_capacity(2 * hits.len());
        for (_, hit) in hits {
            for w in &hit.weights {
                let (ptr, guard) = w.device_ptr_with_guard(&stream)?;
                pairs.0[guards.len()] = ptr as u64;
                guards.push(guard);
            }
        }
        let (s, l) = x.storage_and_layout();
        let x = view(&s, l)?;
        let blocks = self.hidden / 256;
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(self.rows.div_ceil(8)).map_err(candle_core::Error::wrap)?,
                guards.len() as u32,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_func("q4k_pairs_f32", &kernels::QUANTIZED)?;
        // SAFETY: every half warp writes one row, all weights have the same
        // checked Q4_K shape and the slots stay live through the readback.
        let mut out = unsafe { dev.alloc::<f32>(guards.len() * self.rows)? };
        let mut args = func.builder();
        args.arg(&pairs)
            .arg(&x)
            .arg(&mut out)
            .arg(&self.rows)
            .arg(&blocks);
        unsafe { args.launch(cfg) }.w()?;
        dev.clone_dtoh(&out)
    }
}
