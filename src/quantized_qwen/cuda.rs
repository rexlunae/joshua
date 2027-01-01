use super::{
    DeltaInputs, FeedForward, KeyHeadShare, Layer, Moe, SsmConfig, Weight, MAX_CACHED_ROUTES,
};
use crate::residency::{
    CompositeResidency, CpuResidency, DeviceCacheReport, DeviceExpertSlot, DeviceResidency,
    ExpertResidency, ExpertUploader, SlotChange,
};
use crate::simd::{simd_level, SimdLevel};
use candle_core::cuda_backend::cudarc::driver::{
    CudaEvent, CudaSlice, CudaStream, CudaView, CudaViewMut, DeviceRepr, LaunchConfig,
    PushKernelArg,
};
use candle_core::cuda_backend::{kernels, CudaStorageSlice, WrapErr};
use candle_core::op::BackpropOp;
use candle_core::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{CudaDevice, CudaStorage, DType, Device, Layout, Result, Storage, Tensor};
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub(super) fn view<'a>(storage: &'a Storage, layout: &Layout) -> Result<CudaView<'a, f32>> {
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
    let tiled = u32::from(c.share == KeyHeadShare::Tiled);
    // The host SIMD loop uses FMA, but its scalar tail rounds twice.
    let fused_cols = match simd_level() {
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => dv / 16 * 16,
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
    // Compute `exp(g)` on-device in FP64 rounded to FP32 (matching
    // `gated_delta_inplace_f32`) to avoid a blocking DtoH + HtoD sync per layer.
    let func = dev.get_or_load_func("gated_delta_raw_g_f32", &kernels::GATED_DELTA)?;
    // The kernel writes every output and replaces rather than mutating S:
    // checkpoints, other sessions and pending verification may share it.
    let mut next = unsafe { dev.alloc::<f32>(state.elem_count())? };
    let mut out = unsafe { dev.alloc::<f32>(tokens * nv * dv)? };
    {
        let guards = [q, k, v, g, beta, state].map(Tensor::storage_and_layout);
        let slices = guards.each_ref().map(|(s, l)| view(s, l));
        let [q, k, v, g, beta, prev] = slices;
        let (q, k, v, g, beta, prev) = (q?, k?, v?, g?, beta?, prev?);
        let mut args = func.builder();
        args.arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&g)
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

/// In-place CUDA DeltaNet recurrence with on-device FP64-rounded `exp(g)` for
/// CUDA Graph capture/replay (zero host syncs, fixed `state` device address).
/// Caller guarantees `state` is uniquely owned (no shared snapshots/checkpoints).
#[allow(clippy::too_many_arguments)]
pub(super) fn delta_rule_inplace(
    c: &SsmConfig,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
    tokens: usize,
) -> Result<Tensor> {
    let dev = state.device().as_cuda_device()?;
    let (nk, nv, dk, dv) = (c.n_k_heads, c.n_v_heads, c.head_k_dim, c.head_v_dim);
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
        candle_core::bail!("invalid CUDA in-place DeltaNet input layout");
    }
    let v_stride = v.stride()[0];
    let tiled = u32::from(c.share == KeyHeadShare::Tiled);
    let fused_cols = match simd_level() {
        SimdLevel::Avx512 | SimdLevel::Avx512Vnni => dv / 16 * 16,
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
    let func = dev.get_or_load_func("gated_delta_inplace_f32", &kernels::GATED_DELTA)?;
    let mut out = unsafe { dev.alloc::<f32>(tokens * nv * dv)? };
    {
        let guards = [q, k, v, g, beta].map(Tensor::storage_and_layout);
        let slices = guards.each_ref().map(|(s, l)| view(s, l));
        let [q, k, v, g, beta] = slices;
        let (q, k, v, g, beta) = (q?, k?, v?, g?, beta?);
        let (mut ss, sl) = state.storage_mut_and_layout();
        let Storage::Cuda(sc) = &mut *ss else {
            candle_core::bail!("expected CUDA f32 storage for DeltaNet state");
        };
        let mut st = sc.as_cuda_slice_mut::<f32>()?.slice_mut(sl.start_offset()..);
        let mut args = func.builder();
        args.arg(&q)
            .arg(&k)
            .arg(&v)
            .arg(&g)
            .arg(&beta)
            .arg(&mut st)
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
        // SAFETY: sizes, layouts, unique state ownership, and device checked above.
        unsafe { args.launch(cfg) }.w()?;
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
        (tokens, nv, dv),
        BackpropOp::none(),
        false,
    ))
}

enum GateUpWeight {
    Owned(QStorage),
    Resident(Arc<QTensor>),
}

impl GateUpWeight {
    fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a CudaStream,
    ) -> Result<(
        *const u8,
        candle_core::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        match self {
            Self::Owned(s) => s.device_ptr_with_guard(stream),
            Self::Resident(q) => q.device_ptr_with_guard(stream),
        }
    }
}

// Full slots run SwiGLU (`routed_silu_mul_q8_1`) and all-hit reduction on-device;
// gate/up-only slots run SwiGLU on the host alongside the host down projection.
struct GateUp {
    gate_up_dtype: GgmlDType,
    weights: [GateUpWeight; 2],
    down: Option<(GgmlDType, GateUpWeight)>,
    /// Cached device addresses `[gate, up, down_or_0]`, valid for the lifetime
    /// of this slot (captured after `load_quantized_transfer` synchronizes).
    ptrs: [u64; 3],
    bytes: u64,
}

const Q8_1_WORDS_PER_BLOCK: usize = 9; // sizeof(block_q8_1) == 36
const ROUTED_Q8_1_ROWS_PER_WARP: usize = 4;
const ROUTED_Q8_1_WARPS_PER_BLOCK: usize = 4;
const ROUTED_Q8_1_ROWS_PER_BLOCK: usize = ROUTED_Q8_1_ROWS_PER_WARP * ROUTED_Q8_1_WARPS_PER_BLOCK;
const ROUTED_BATCH_MAX_TOKENS: usize = 4;
const ROUTED_BATCH_ROWS_PER_WARP: usize = 2;
const ROUTED_BATCH_WARPS_PER_BLOCK: usize = 4;
const ROUTED_BATCH_ROWS_PER_BLOCK: usize =
    ROUTED_BATCH_ROWS_PER_WARP * ROUTED_BATCH_WARPS_PER_BLOCK;
const MAX_VERIFY_TOKENS: usize = crate::speculative::MAX_VERIFY_TOKENS;
const MAX_VERIFY_ROUTES: usize = MAX_VERIFY_TOKENS * MAX_CACHED_ROUTES;
const MAX_IN_FLIGHT_SLOT_DROPS: usize = 4;

fn routed_q8_1_kernel(dt: GgmlDType) -> Option<&'static str> {
    match dt {
        GgmlDType::Q4K => Some("routed_q4k_q8_1"),
        GgmlDType::Q5K => Some("routed_q5k_q8_1"),
        GgmlDType::Q6K => Some("routed_q6k_q8_1"),
        GgmlDType::Q2K => Some("routed_q2k_q8_1"),
        GgmlDType::Q3K => Some("routed_q3k_q8_1"),
        GgmlDType::Q8_0 => Some("routed_q8_0_q8_1"),
        _ => None,
    }
}

pub(super) fn routed_q8_1_indirect_kernel(dt: GgmlDType) -> Option<&'static str> {
    match dt {
        GgmlDType::Q4K => Some("routed_q4k_q8_1_indirect"),
        GgmlDType::Q5K => Some("routed_q5k_q8_1_indirect"),
        GgmlDType::Q6K => Some("routed_q6k_q8_1_indirect"),
        GgmlDType::Q2K => Some("routed_q2k_q8_1_indirect"),
        GgmlDType::Q3K => Some("routed_q3k_q8_1_indirect"),
        GgmlDType::Q8_0 => Some("routed_q8_0_q8_1_indirect"),
        _ => None,
    }
}

fn routed_q8_1_batch_kernel(dt: GgmlDType) -> Option<&'static str> {
    match dt {
        GgmlDType::Q4K => Some("routed_q4k_q8_1_batch"),
        GgmlDType::Q5K => Some("routed_q5k_q8_1_batch"),
        GgmlDType::Q6K => Some("routed_q6k_q8_1_batch"),
        GgmlDType::Q2K => Some("routed_q2k_q8_1_batch"),
        GgmlDType::Q3K => Some("routed_q3k_q8_1_batch"),
        GgmlDType::Q8_0 => Some("routed_q8_0_q8_1_batch"),
        _ => None,
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RoutedBatchTask {
    weight: u64,
    in_idx: [u32; ROUTED_BATCH_MAX_TOKENS],
    out_idx: [u32; ROUTED_BATCH_MAX_TOKENS],
    count: u32,
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<RoutedBatchTask>() == 48);

fn tasks_as_bytes(tasks: &[RoutedBatchTask]) -> &[u8] {
    // SAFETY: `RoutedBatchTask` is `#[repr(C)]` with all-initialized fields (no padding bytes).
    unsafe {
        std::slice::from_raw_parts(
            tasks.as_ptr() as *const u8,
            std::mem::size_of_val(tasks),
        )
    }
}

pub(super) fn view_u32<'a>(storage: &'a Storage, layout: &Layout) -> Result<CudaView<'a, u32>> {
    let Storage::Cuda(s) = storage else {
        candle_core::bail!("expected CUDA u32 storage");
    };
    let CudaStorageSlice::U32(slice) = &s.slice else {
        candle_core::bail!("expected CUDA u32 slice");
    };
    Ok(slice.slice(layout.start_offset()..))
}

fn matrix_padded_bytes(elements: usize, dt: GgmlDType) -> Option<u64> {
    let block_size = dt.block_size();
    if !elements.is_multiple_of(block_size) {
        return None;
    }
    let blocks = elements / block_size;
    let raw = blocks.checked_mul(dt.type_size())?;
    let pad = (candle_core::quantized::cuda::MATRIX_ROW_PADDING / block_size)
        .checked_mul(dt.type_size())?;
    Some(raw.checked_add(pad)? as u64)
}

fn quantize_q8_1_rows(
    dev: &CudaDevice,
    x: &CudaView<'_, f32>,
    out_q8: &mut CudaViewMut<'_, u32>,
    cols: usize,
    n_rows: usize,
) -> Result<()> {
    debug_assert!(cols.is_multiple_of(256));
    let func = dev.get_or_load_func("quantize_q8_1", &kernels::QUANTIZED)?;
    let kx = i32::try_from(cols).map_err(candle_core::Error::wrap)?;
    let cfg = LaunchConfig {
        grid_dim: (
            u32::try_from(cols.div_ceil(128)).map_err(candle_core::Error::wrap)?,
            u32::try_from(n_rows).map_err(candle_core::Error::wrap)?,
            1,
        ),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut args = func.builder();
    args.arg(x).arg(out_q8).arg(&kx).arg(&kx);
    // SAFETY: cols is a multiple of 256 (exact warps, no padding); out_q8
    // holds n_rows * (cols / 32) * Q8_1_WORDS_PER_BLOCK u32 words.
    unsafe { args.launch(cfg) }.w()?;
    Ok(())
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

/// Reusable fixed-address device scratch for GPU-side slot lookup + indirect
/// MoE dispatch. Shared by eager `GateUpCache::decode_row` and captured
/// `HybridCudaGraph` layer segments.
pub(super) struct GpuSlotScratch {
    gu_ptrs: CudaSlice<u64>,
    down_ptrs: CudaSlice<u64>,
    pub(super) miss_flag: CudaSlice<u32>,
    q8_x: CudaSlice<u32>,
    pairs: CudaSlice<f32>,
    q8_acts: CudaSlice<u32>,
    down: CudaSlice<f32>,
    pub(super) out_tensor: Tensor,
}

impl GpuSlotScratch {
    pub(super) fn new(dev: &CudaDevice, rows: usize, hidden: usize, max_k: usize) -> Result<Self> {
        let max_k = max_k.clamp(1, MAX_CACHED_ROUTES);
        let q8_x_words = (hidden / 32) * Q8_1_WORDS_PER_BLOCK;
        let q8_acts_words = (max_k * (rows / 32) * Q8_1_WORDS_PER_BLOCK).max(1);
        let out_slice = dev.alloc_zeros::<f32>(hidden)?;
        let out_tensor = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out_slice, dev.clone())),
            candle_core::Shape::from((1, hidden)),
            BackpropOp::none(),
            false,
        );
        Ok(Self {
            gu_ptrs: dev.alloc_zeros::<u64>(2 * max_k)?,
            down_ptrs: dev.alloc_zeros::<u64>(max_k)?,
            // `[0]` holds `miss_flag`; `[1..1 + max_k]` holds packed `topk_idx`
            // so `decode_row` reads both in one DtoH sync.
            miss_flag: dev.alloc_zeros::<u32>(1 + max_k)?,
            q8_x: unsafe { dev.alloc::<u32>(q8_x_words)? },
            pairs: unsafe { dev.alloc::<f32>(2 * max_k * rows)? },
            q8_acts: unsafe { dev.alloc::<u32>(q8_acts_words)? },
            down: unsafe { dev.alloc::<f32>(max_k * hidden)? },
            out_tensor,
        })
    }
}

/// Pure host-side generation & liveness tracker for [`DeviceSlotTable`].
struct SlotTableTracker {
    n_layers: usize,
    max_experts: usize,
    last_gen: Vec<u64>,
    live: Vec<bool>,
    live_count: usize,
    pending_updates: Vec<(u32, u32, [u64; 3])>,
}

impl SlotTableTracker {
    fn new(n_layers: usize, max_experts: usize) -> Option<Self> {
        let entries = n_layers.checked_mul(max_experts)?;
        if entries == 0 {
            return None;
        }
        Some(Self {
            n_layers,
            max_experts,
            last_gen: vec![0u64; entries],
            live: vec![false; entries],
            live_count: 0,
            pending_updates: Vec::new(),
        })
    }

    fn record_publish(&mut self, layer: u32, expert: u32, generation: u64, ptrs: [u64; 3]) -> bool {
        let (l, e) = (layer as usize, expert as usize);
        if l >= self.n_layers || e >= self.max_experts {
            return false;
        }
        let idx = l * self.max_experts + e;
        // Ignore stale publishes superseded by a concurrent remove/re-upload
        // or slots missing a full down pointer.
        if generation > self.last_gen[idx] && ptrs[2] != 0 {
            self.last_gen[idx] = generation;
            if !self.live[idx] {
                self.live[idx] = true;
                self.live_count += 1;
            }
            self.pending_updates.push((layer, expert, ptrs));
            return true;
        }
        false
    }

    fn record_remove(&mut self, layer: u32, expert: u32, generation: u64) {
        let (l, e) = (layer as usize, expert as usize);
        if l < self.n_layers && e < self.max_experts {
            let idx = l * self.max_experts + e;
            // Removed beats Published of the same generation, but never
            // clobbers a newer upload.
            if generation >= self.last_gen[idx] {
                self.last_gen[idx] = generation;
                if self.live[idx] {
                    self.live[idx] = false;
                    self.live_count -= 1;
                }
                self.pending_updates.push((layer, expert, [0, 0, 0]));
            }
        }
    }
}

struct SlotTableHost {
    dev_table: CudaSlice<u64>,
    tracker: SlotTableTracker,
    deferred_drop: Vec<Arc<GateUp>>,
    in_flight_drops: Vec<(CudaEvent, Vec<Arc<GateUp>>)>,
}

/// GPU-side `(layer, expert_id) -> [gate_ptr, up_ptr, down_ptr]` pointer table.
///
/// Updated asynchronously on the active compute stream before dispatch so
/// captured CUDA graphs see live slot additions/evictions without re-capture.
/// Removed slots are held behind a CUDA event recorded AFTER their device table
/// entry is zeroed, preventing any GPU use-after-free under background eviction.
struct DeviceSlotTable {
    dev: CudaDevice,
    max_experts: usize,
    dirty: AtomicBool,
    /// Number of capture-stream graph warmups currently executing against this
    /// table. While non-zero, retired payloads stay deferred instead of being
    /// fenced solely on `main_stream` and freed.
    warmups_in_flight: AtomicUsize,
    host: Mutex<SlotTableHost>,
}

pub(super) struct WarmupPinGuard<'a>(&'a AtomicUsize);

impl Drop for WarmupPinGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Drop for DeviceSlotTable {
    fn drop(&mut self) {
        let _ = self.dev.cuda_stream().synchronize();
        if let Ok(mut h) = self.host.lock() {
            h.deferred_drop.clear();
            h.in_flight_drops.clear();
        }
    }
}

impl DeviceSlotTable {
    fn new(dev: &CudaDevice, n_layers: usize, max_experts: usize) -> Option<Self> {
        let tracker = SlotTableTracker::new(n_layers, max_experts)?;
        let words = n_layers.checked_mul(max_experts)?.checked_mul(3)?;
        let dev_table = dev.alloc_zeros::<u64>(words).ok()?;
        Some(Self {
            dev: dev.clone(),
            max_experts,
            dirty: AtomicBool::new(false),
            warmups_in_flight: AtomicUsize::new(0),
            host: Mutex::new(SlotTableHost {
                dev_table,
                tracker,
                deferred_drop: Vec::new(),
                in_flight_drops: Vec::new(),
            }),
        })
    }

    fn pin_warmup(&self) -> WarmupPinGuard<'_> {
        self.warmups_in_flight.fetch_add(1, Ordering::AcqRel);
        WarmupPinGuard(&self.warmups_in_flight)
    }

    fn on_change(&self, change: SlotChange<GateUp>) {
        let mut h = self.host.lock().unwrap_or_else(|p| p.into_inner());
        match change {
            SlotChange::Published {
                layer,
                expert,
                generation,
                payload,
            } => {
                if h.tracker
                    .record_publish(layer, expert, generation, payload.ptrs)
                {
                    self.dirty.store(true, Ordering::Release);
                }
            }
            SlotChange::Removed {
                layer,
                expert,
                generation,
                payload,
            } => {
                h.tracker.record_remove(layer, expert, generation);
                // Always keep removed payloads alive until synced on stream.
                h.deferred_drop.push(payload);
                self.dirty.store(true, Ordering::Release);
            }
        }
    }

    /// Apply any pending publish/evict pointer updates to `dev_table` on
    /// `stream`, and reclaim previously evicted slots whose CUDA fence event
    /// has completed. Zero-lock fast path when nothing changed.
    fn sync_on_stream(&self, stream: &CudaStream) -> Result<()> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut h = self.host.lock().unwrap_or_else(|p| p.into_inner());
        let updates = std::mem::take(&mut h.tracker.pending_updates);
        let warmup_active = self.warmups_in_flight.load(Ordering::Acquire) > 0;
        let dropped = if warmup_active {
            Vec::new()
        } else {
            std::mem::take(&mut h.deferred_drop)
        };

        // Drain completed deferred drops first (unless a capture-stream warmup
        // may still be reading retired slot pointers).
        let mut reclaimed: Vec<Arc<GateUp>> = Vec::new();
        if !warmup_active {
            let mut i = 0;
            while i < h.in_flight_drops.len() {
                if h.in_flight_drops[i].0.is_complete() {
                    let (_, payloads) = h.in_flight_drops.swap_remove(i);
                    reclaimed.extend(payloads);
                } else {
                    i += 1;
                }
            }
        }

        for (idx, &(layer, expert, ptrs)) in updates.iter().enumerate() {
            let base = (layer as usize * self.max_experts + expert as usize) * 3;
            let mut dst = h.dev_table.slice_mut(base..base + 3);
            if let Err(err) = self.dev.memcpy_htod(&ptrs, &mut dst) {
                // Restore unapplied updates and unfenced payloads so nothing is
                // lost or prematurely freed on error. `dirty` remains true.
                h.tracker.pending_updates.extend_from_slice(&updates[idx..]);
                h.deferred_drop.extend(dropped);
                drop(h);
                drop(reclaimed);
                return Err(err);
            }
        }

        if !dropped.is_empty() {
            let ev = match stream.record_event(None).w() {
                Ok(ev) => ev,
                Err(err) => {
                    h.deferred_drop.extend(dropped);
                    drop(h);
                    drop(reclaimed);
                    return Err(err);
                }
            };
            h.in_flight_drops.push((ev, dropped));
            // Bound VRAM held by retired evicted slots.
            while h.in_flight_drops.len() > MAX_IN_FLIGHT_SLOT_DROPS {
                if let Err(err) = h.in_flight_drops[0].0.synchronize().w() {
                    drop(h);
                    drop(reclaimed);
                    return Err(err);
                }
                let (_, payloads) = h.in_flight_drops.remove(0);
                reclaimed.extend(payloads);
            }
        }
        // Keep `dirty` set across all copies/fences and only clear it while
        // still holding the mutex when no pending updates or retired payloads
        // remain. Any concurrent `on_change` blocks on `host` and sets `dirty`
        // again after we unlock.
        if h.tracker.pending_updates.is_empty()
            && h.deferred_drop.is_empty()
            && h.in_flight_drops.is_empty()
        {
            self.dirty.store(false, Ordering::Release);
        }
        drop(h);
        drop(reclaimed);
        Ok(())
    }

    fn all_live_and_clean(&self, total_experts: usize) -> bool {
        let h = self.host.lock().unwrap_or_else(|p| p.into_inner());
        h.tracker.live_count == total_experts && h.deferred_drop.is_empty()
    }
}

struct Scratch {
    pairs: CudaSlice<f32>,
    down: CudaSlice<f32>,
    q8_x: CudaSlice<u32>,
    q8_acts: CudaSlice<u32>,
    draft_w: CudaSlice<f32>,
    gpu_slot: Option<GpuSlotScratch>,
}

impl Scratch {
    fn new(dev: &CudaDevice, rows: usize, hidden: usize, full: bool) -> Result<Self> {
        let q8_x_words = (hidden / 32) * Q8_1_WORDS_PER_BLOCK;
        let q8_acts_words = if full {
            (MAX_CACHED_ROUTES * (rows / 32) * Q8_1_WORDS_PER_BLOCK).max(1)
        } else {
            1
        };
        let gpu_slot = if full {
            Some(GpuSlotScratch::new(dev, rows, hidden, MAX_CACHED_ROUTES)?)
        } else {
            None
        };
        // SAFETY: written completely before any read on the CUDA stream.
        Ok(Self {
            pairs: unsafe { dev.alloc::<f32>(2 * MAX_CACHED_ROUTES * rows)? },
            down: unsafe { dev.alloc::<f32>(MAX_CACHED_ROUTES * hidden)? },
            q8_x: unsafe { dev.alloc::<u32>(q8_x_words)? },
            q8_acts: unsafe { dev.alloc::<u32>(q8_acts_words)? },
            draft_w: unsafe { dev.alloc::<f32>(MAX_CACHED_ROUTES)? },
            gpu_slot,
        })
    }
}

struct VerifyScratch {
    pairs: CudaSlice<f32>,
    down: CudaSlice<f32>,
    q8_x: CudaSlice<u32>,
    q8_acts: CudaSlice<u32>,
    tasks: CudaSlice<u8>,
    out_indices: CudaSlice<u32>,
    weights: CudaSlice<f32>,
}

impl VerifyScratch {
    fn new(dev: &CudaDevice, rows: usize, hidden: usize) -> Result<Self> {
        let q8_x_words = MAX_VERIFY_TOKENS * (hidden / 32) * Q8_1_WORDS_PER_BLOCK;
        let q8_acts_words = MAX_VERIFY_ROUTES * (rows / 32) * Q8_1_WORDS_PER_BLOCK;
        let max_tasks = 2 * MAX_VERIFY_ROUTES;
        // SAFETY: written completely before any read on the CUDA stream.
        Ok(Self {
            pairs: unsafe { dev.alloc::<f32>(2 * MAX_VERIFY_ROUTES * rows)? },
            down: unsafe { dev.alloc::<f32>(MAX_VERIFY_ROUTES * hidden)? },
            q8_x: unsafe { dev.alloc::<u32>(q8_x_words)? },
            q8_acts: unsafe { dev.alloc::<u32>(q8_acts_words)? },
            tasks: unsafe { dev.alloc::<u8>(max_tasks * std::mem::size_of::<RoutedBatchTask>())? },
            out_indices: unsafe { dev.alloc::<u32>(MAX_VERIFY_ROUTES)? },
            weights: unsafe { dev.alloc::<f32>(MAX_VERIFY_ROUTES)? },
        })
    }
}

struct VerifyScratchGuard<'a> {
    cache: &'a GateUpCache,
    buf: Option<VerifyScratch>,
}

impl Deref for VerifyScratchGuard<'_> {
    type Target = VerifyScratch;
    fn deref(&self) -> &Self::Target {
        self.buf.as_ref().expect("verify scratch present until Drop")
    }
}

impl DerefMut for VerifyScratchGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.buf.as_mut().expect("verify scratch present until Drop")
    }
}

impl Drop for VerifyScratchGuard<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            if let Ok(mut slot) = self.cache.verify_scratch.lock() {
                if slot.is_none() {
                    *slot = Some(buf);
                }
            }
        }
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
    // Declared before `uploader` / `resident_slots` so `DeviceSlotTable::drop`
    // synchronizes the CUDA stream before cached or resident weight allocations drop.
    slot_table: Option<Arc<DeviceSlotTable>>,
    uploader: Option<Arc<ExpertUploader<GateUp>>>,
    /// Pre-populated zero-copy CUDA expert slots when all experts already live on the dense GPU.
    resident_slots: Option<Vec<Vec<Arc<GateUp>>>>,
    rows: usize,
    hidden: usize,
    pub(super) full: bool,
    layer_dtypes: Vec<Option<(GgmlDType, Option<GgmlDType>)>>,
    layer_experts: Vec<usize>,
    total_experts: usize,
    scratch: Mutex<Option<Scratch>>,
    verify_scratch: Mutex<Option<VerifyScratch>>,
}

#[repr(C)]
struct Pairs([u64; 2 * MAX_CACHED_ROUTES]);
// SAFETY: matches the by-value array of device pointers in routed_weights.
unsafe impl DeviceRepr for Pairs {}

pub(super) fn try_attach(
    layers: &mut [Layer],
    device: &Device,
    budget: u64,
    cpu: CpuResidency,
) -> std::result::Result<Arc<dyn ExpertResidency>, CpuResidency> {
    let full = full_slots_default(std::env::var_os("JOSHUA_QWEN4_CUDA_DOWN").as_deref());
    let cache = GateUpCache::new(layers, device, budget, full);
    let cache = if full && cache.is_none() {
        tracing::warn!("qwen MoE: full CUDA slots unavailable (down weights not cacheable here or budget smaller than one slot); trying gate/up only");
        GateUpCache::new(layers, device, budget, false)
    } else {
        cache
    };
    let Some(cache) = cache else {
        tracing::debug!("qwen MoE: fused CUDA GateUpCache ineligible (needs up to 8 routes, matching Q4_K/Q5_K/Q6_K/Q2_K/Q3_K/Q8_0 gate/up weights and at least one slot); falling back");
        return Err(cpu);
    };
    let cache = Arc::new(cache);
    for layer in layers {
        if let FeedForward::Moe(m) = &mut layer.ffn {
            m.gate_up_cache = Some(cache.clone());
        }
    }
    let uploader = cache
        .uploader
        .as_ref()
        .expect("dynamic GateUpCache owns uploader");
    Ok(Arc::new(
        CompositeResidency::with_device_pool(
            cpu,
            uploader.pool().clone(),
            uploader.clone(),
        )
        .advise_device_resident(true),
    ))
}

/// Attach a zero-copy [`GateUpCache`] wrapping already-resident CUDA MoE
/// experts so all-VRAM Qwen MoE models use fused GPU-slot dispatch and CUDA
/// Graph capture without duplicating expert weights.
pub(super) fn attach_resident(layers: &mut [Layer], device: &Device) -> bool {
    let Some(cache) = GateUpCache::from_resident_cuda(layers, device) else {
        return false;
    };
    let cache = Arc::new(cache);
    for layer in layers {
        if let FeedForward::Moe(m) = &mut layer.ffn {
            m.gate_up_cache = Some(cache.clone());
        }
    }
    true
}

impl GateUpCache {
    pub(super) fn new(layers: &[Layer], device: &Device, budget: u64, full: bool) -> Option<Self> {
        let mut shape = None;
        let mut max_slot_bytes = 0u64;
        let mut projections = Vec::with_capacity(layers.len());
        let mut layer_dtypes = Vec::with_capacity(layers.len());
        let mut layer_experts = Vec::with_capacity(layers.len());
        let mut max_experts = 0usize;
        let mut total_experts = 0usize;
        for layer in layers {
            let FeedForward::Moe(m) = &layer.ffn else {
                projections.push(Vec::new());
                layer_dtypes.push(None);
                layer_experts.push(0);
                continue;
            };
            if !m.expert_device.is_cpu()
                || m.n_expert_used == 0
                || m.n_expert_used > MAX_CACHED_ROUTES
                || m.layer as usize != projections.len()
            {
                return None;
            }
            let mut pairs = Vec::with_capacity(m.experts.len());
            let mut layer_gu_dtype = None;
            let mut layer_down_dtype = None;
            for expert in &m.experts {
                let mut weight = |w: &Weight| {
                    let Weight::Candle(QMatMul::QTensor(q)) = w else {
                        return None;
                    };
                    let dims = q.shape().dims2().ok()?;
                    let dt = q.dtype();
                    if !crate::moe::device_decodable(q)
                        || !super::is_routed_cuda_dtype(dt)
                        || *layer_gu_dtype.get_or_insert(dt) != dt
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
                    let dt = q.dtype();
                    if !q.device().is_cpu()
                        || !crate::moe::device_decodable(q)
                        || !super::is_routed_cuda_dtype(dt)
                        || *layer_down_dtype.get_or_insert(dt) != dt
                        || !rows.is_multiple_of(256)
                        || q.shape().dims2().ok()? != (hidden, rows)
                    {
                        return None;
                    }
                    Some(q.clone())
                } else {
                    None
                };
                pairs.push((pair, down));
            }
            if let (Some((rows, hidden)), Some(gu_dt)) = (shape, layer_gu_dtype) {
                let elems = rows.checked_mul(hidden)?;
                let gu_bytes = matrix_padded_bytes(elems, gu_dt)?.checked_mul(2)?;
                let down_bytes = match layer_down_dtype {
                    Some(dt) => matrix_padded_bytes(elems, dt)?,
                    None => 0,
                };
                max_slot_bytes = max_slot_bytes.max(gu_bytes.checked_add(down_bytes)?);
            }
            let n_exp = pairs.len();
            max_experts = max_experts.max(n_exp);
            total_experts = total_experts.saturating_add(n_exp);
            layer_dtypes.push(layer_gu_dtype.map(|gu| (gu, layer_down_dtype)));
            layer_experts.push(n_exp);
            projections.push(pairs);
        }
        let (rows, hidden) = shape?;
        let elements = rows.checked_mul(hidden)?;
        let bytes = max_slot_bytes;
        if bytes == 0 || bytes > budget {
            return None;
        }
        let cuda_dev = device.as_cuda_device().ok();
        let scratch = cuda_dev.and_then(|d| Scratch::new(d, rows, hidden, full).ok());
        let slot_table = if full {
            cuda_dev
                .and_then(|d| DeviceSlotTable::new(d, layers.len(), max_experts))
                .map(Arc::new)
        } else {
            None
        };
        let device = device.clone();
        let upload = move |l: u32, e: u32| {
            let ([gate, up], down) = projections.get(l as usize)?.get(e as usize)?;
            let transfer = |q: &QTensor| {
                let dt = q.dtype();
                let data = q.data()?;
                let raw = (elements / dt.block_size()) * dt.type_size();
                if data.len() != raw {
                    candle_core::bail!("projection has {} bytes, expected {raw}", data.len());
                }
                QStorage::from_data_transfer(data, &device, dt)
            };
            let upload_slot = || -> Result<GateUp> {
                let gate_up_dtype = gate.dtype();
                let weights = [
                    GateUpWeight::Owned(transfer(gate)?),
                    GateUpWeight::Owned(transfer(up)?),
                ];
                let down = down
                    .as_ref()
                    .map(|q| transfer(q).map(|w| (q.dtype(), GateUpWeight::Owned(w))))
                    .transpose()?;
                let gu_bytes = matrix_padded_bytes(elements, gate_up_dtype)
                    .ok_or_else(|| candle_core::Error::Msg("invalid gate/up slot size".into()))?
                    * 2;
                let down_bytes = match &down {
                    Some((dt, _)) => matrix_padded_bytes(elements, *dt)
                        .ok_or_else(|| candle_core::Error::Msg("invalid down slot size".into()))?,
                    None => 0,
                };
                // Extract fixed device virtual addresses on the transfer stream
                // (already synchronized by `from_data_transfer`) so the GPU
                // slot table listener never needs to touch CUDA streams.
                let ptrs = if let Ok(cdev) = device.as_cuda_device() {
                    let tstream = cdev.cuda_transfer_stream()?;
                    let (g_ptr, _g_guard) = weights[0].device_ptr_with_guard(&tstream)?;
                    let (u_ptr, _u_guard) = weights[1].device_ptr_with_guard(&tstream)?;
                    let d_ptr = match &down {
                        Some((_, w)) => {
                            let (p, _d_guard) = w.device_ptr_with_guard(&tstream)?;
                            p as u64
                        }
                        None => 0,
                    };
                    [g_ptr as u64, u_ptr as u64, d_ptr]
                } else {
                    [0, 0, 0]
                };
                Ok(GateUp {
                    gate_up_dtype,
                    weights,
                    down,
                    ptrs,
                    bytes: gu_bytes + down_bytes,
                })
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
        if let Some(table) = &slot_table {
            let weak = Arc::downgrade(table);
            pool.set_on_slot_change(Arc::new(move |change| {
                if let Some(t) = weak.upgrade() {
                    t.on_change(change);
                }
            }));
        }
        Some(Self {
            uploader: Some(Arc::new(ExpertUploader::spawn(pool))),
            resident_slots: None,
            rows,
            hidden,
            full,
            layer_dtypes,
            layer_experts,
            total_experts,
            slot_table,
            scratch: Mutex::new(scratch),
            verify_scratch: Mutex::new(None),
        })
    }

    /// Build a zero-copy full-slot cache over experts already resident on CUDA `device`.
    pub(super) fn from_resident_cuda(layers: &[Layer], device: &Device) -> Option<Self> {
        let cuda_dev = device.as_cuda_device().ok()?;
        let stream = cuda_dev.cuda_stream();
        let mut shape = None;
        let mut layer_dtypes = Vec::with_capacity(layers.len());
        let mut layer_experts = Vec::with_capacity(layers.len());
        let mut raw_slots: Vec<Vec<Arc<GateUp>>> = Vec::with_capacity(layers.len());
        let mut max_experts = 0usize;
        let mut total_experts = 0usize;
        for (layer_idx, layer) in layers.iter().enumerate() {
            let FeedForward::Moe(m) = &layer.ffn else {
                layer_dtypes.push(None);
                layer_experts.push(0);
                raw_slots.push(Vec::new());
                continue;
            };
            if !m.expert_device.same_device(device)
                || m.n_expert_used == 0
                || m.n_expert_used > MAX_CACHED_ROUTES
                || m.layer as usize != layer_idx
                || m.experts.is_empty()
            {
                return None;
            }
            let mut layer_gu_dtype = None;
            let mut layer_down_dtype = None;
            let mut slots = Vec::with_capacity(m.experts.len());
            for expert in &m.experts {
                let mut check = |w: &Weight, is_down: bool| -> Option<Arc<QTensor>> {
                    let Weight::Candle(QMatMul::QTensor(q)) = w else {
                        return None;
                    };
                    let dims = q.shape().dims2().ok()?;
                    let dt = q.dtype();
                    if !q.device().same_device(device)
                        || !crate::moe::device_decodable(q)
                        || !super::is_routed_cuda_dtype(dt)
                        || dims.0 == 0
                        || dims.1 == 0
                        || !dims.0.is_multiple_of(256)
                        || !dims.1.is_multiple_of(256)
                    {
                        return None;
                    }
                    if is_down {
                        let (rows, hidden) = shape?;
                        if dims != (hidden, rows) || *layer_down_dtype.get_or_insert(dt) != dt {
                            return None;
                        }
                    } else if *shape.get_or_insert(dims) != dims
                        || *layer_gu_dtype.get_or_insert(dt) != dt
                    {
                        return None;
                    }
                    Some(Arc::clone(q))
                };
                let gate = check(expert.gate.as_ref()?, false)?;
                let up = check(&expert.up, false)?;
                let down = check(&expert.down, true)?;
                let (rows, hidden) = shape?;
                let elems = rows.checked_mul(hidden)?;
                let gu_dt = gate.dtype();
                let down_dt = down.dtype();
                let gu_bytes = matrix_padded_bytes(elems, gu_dt)?.checked_mul(2)?;
                let down_bytes = matrix_padded_bytes(elems, down_dt)?;
                let g_ptr = gate.device_ptr_with_guard(&stream).ok()?.0 as u64;
                let u_ptr = up.device_ptr_with_guard(&stream).ok()?.0 as u64;
                let d_ptr = down.device_ptr_with_guard(&stream).ok()?.0 as u64;
                slots.push(Arc::new(GateUp {
                    gate_up_dtype: gu_dt,
                    weights: [GateUpWeight::Resident(gate), GateUpWeight::Resident(up)],
                    down: Some((down_dt, GateUpWeight::Resident(down))),
                    ptrs: [g_ptr, u_ptr, d_ptr],
                    bytes: gu_bytes.checked_add(down_bytes)?,
                }));
            }
            let n_exp = slots.len();
            max_experts = max_experts.max(n_exp);
            total_experts = total_experts.saturating_add(n_exp);
            layer_dtypes.push(layer_gu_dtype.map(|gu| (gu, layer_down_dtype)));
            layer_experts.push(n_exp);
            raw_slots.push(slots);
        }
        let (rows, hidden) = shape?;
        let scratch = Scratch::new(cuda_dev, rows, hidden, true).ok();
        let slot_table = Arc::new(DeviceSlotTable::new(cuda_dev, layers.len(), max_experts)?);
        for (l, slots) in raw_slots.iter().enumerate() {
            for (e, payload) in slots.iter().enumerate() {
                slot_table.on_change(SlotChange::Published {
                    layer: l as u32,
                    expert: e as u32,
                    generation: 1,
                    payload: Arc::clone(payload),
                });
            }
        }
        slot_table.sync_on_stream(&stream).ok()?;
        Some(Self {
            uploader: None,
            resident_slots: Some(raw_slots),
            rows,
            hidden,
            full: true,
            layer_dtypes,
            layer_experts,
            total_experts,
            slot_table: Some(slot_table),
            scratch: Mutex::new(scratch),
            verify_scratch: Mutex::new(None),
        })
    }

    pub(super) fn report(&self) -> DeviceCacheReport {
        if let Some(uploader) = &self.uploader {
            DeviceCacheReport::of(uploader.pool(), Some(uploader))
        } else {
            let bytes: u64 = self
                .resident_slots
                .iter()
                .flat_map(|ls| ls.iter())
                .flat_map(|es| es.iter())
                .map(|g| g.bytes)
                .sum();
            DeviceCacheReport {
                slots: self.total_experts,
                budget_bytes: bytes,
                resident: self.total_experts,
                resident_bytes: bytes,
                stats: Default::default(),
                upload_requests: 0,
                upload_drops: 0,
                host_releases: 0,
            }
        }
    }

    fn resident_slot(&self, layer: u32, id: u32) -> Option<Arc<GateUp>> {
        self.resident_slots
            .as_ref()?
            .get(layer as usize)?
            .get(id as usize)
            .cloned()
    }

    /// Whether `(layer, id)` has a slot, without touching recency or the
    /// hit/miss counters (cache-aware routing's residency check).
    pub(super) fn contains(&self, layer: u32, id: u32) -> bool {
        if let Some(slots) = &self.resident_slots {
            return slots
                .get(layer as usize)
                .is_some_and(|es| (id as usize) < es.len());
        }
        self.uploader
            .as_ref()
            .is_some_and(|u| u.pool().contains(layer, id))
    }

    /// "Is `(layer, id)` resident" over the slot pool alone, for a Tier-2
    /// overflow cache's admission check: unlike the cache, the pool does not
    /// own Tier-1's uploader, so Tier-2 never keeps that alive.
    pub(super) fn pool_contains(&self) -> Arc<dyn Fn(u32, u32) -> bool + Send + Sync> {
        if let Some(slots) = &self.resident_slots {
            let counts: Vec<usize> = slots.iter().map(|es| es.len()).collect();
            return Arc::new(move |layer, id| {
                counts
                    .get(layer as usize)
                    .is_some_and(|&n| (id as usize) < n)
            });
        }
        let pool = Arc::clone(
            self.uploader
                .as_ref()
                .expect("dynamic GateUpCache owns uploader")
                .pool(),
        );
        Arc::new(move |layer, id| pool.contains(layer, id))
    }

    /// "Is every slot taken" over the slot pool alone (see
    /// [`Self::pool_contains`]).
    pub(super) fn pool_full(&self) -> Arc<dyn Fn() -> bool + Send + Sync> {
        if self.resident_slots.is_some() {
            return Arc::new(|| true);
        }
        let pool = Arc::clone(
            self.uploader
                .as_ref()
                .expect("dynamic GateUpCache owns uploader")
                .pool(),
        );
        Arc::new(move || pool.resident() >= pool.capacity())
    }

    pub(super) fn set_on_publish(&self, cb: Arc<dyn Fn(u32, u32) + Send + Sync>) {
        if let Some(uploader) = &self.uploader {
            uploader.pool().set_on_publish(cb);
        }
    }

    #[cfg(test)]
    pub(super) fn acquire(&self, layer: u32, id: u32) {
        if let Some(uploader) = &self.uploader {
            uploader.pool().acquire(layer, id);
            uploader.wait_idle();
        }
    }

    pub(super) fn dims(&self) -> (usize, usize) {
        (self.rows, self.hidden)
    }

    pub(super) fn supports_gpu_slot_lookup(&self, layer: u32) -> bool {
        self.full
            && self.slot_table.is_some()
            && self.layer_indirect_kernels(layer).is_some()
            && self
                .layer_experts
                .get(layer as usize)
                .is_some_and(|&n| n > 0)
    }

    pub(super) fn layer_indirect_kernels(&self, layer: u32) -> Option<(&'static str, &'static str)> {
        let (gu_dt, down_dt) = (*self.layer_dtypes.get(layer as usize)?)?;
        let down_dt = down_dt?;
        Some((
            routed_q8_1_indirect_kernel(gu_dt)?,
            routed_q8_1_indirect_kernel(down_dt)?,
        ))
    }

    /// Whether every expert across every MoE layer is resident in Tier-1 VRAM,
    /// published into the GPU slot table (`live_count == total_experts`), AND
    /// the pool's capacity holds all of them without eviction.
    pub(super) fn all_experts_permanently_resident(&self) -> bool {
        let table_live = self
            .slot_table
            .as_ref()
            .is_some_and(|t| t.all_live_and_clean(self.total_experts));
        if self.resident_slots.is_some() {
            return self.full && self.total_experts > 0 && table_live;
        }
        let Some(uploader) = &self.uploader else {
            return false;
        };
        let pool = uploader.pool();
        self.full
            && self.total_experts > 0
            && pool.capacity() >= self.total_experts
            && pool.resident() == self.total_experts
            && table_live
    }

    pub(super) fn sync_slot_table(&self, stream: &CudaStream) -> Result<()> {
        if let Some(table) = &self.slot_table {
            table.sync_on_stream(stream)?;
        }
        Ok(())
    }

    pub(super) fn pin_slot_table_warmup(&self) -> Option<WarmupPinGuard<'_>> {
        self.slot_table.as_ref().map(|t| t.pin_warmup())
    }

    pub(super) fn record_gpu_hits(&self, layer: u32, ids: &[u32]) {
        if let Some(uploader) = &self.uploader {
            uploader.pool().record_gpu_hits(layer, ids);
        }
    }

    /// Launch GPU-side slot lookup + predicated indirect routed MoE dispatch
    /// (`lookup -> quantize_q8_1 -> gate/up -> silu_mul_q8_1 -> down -> weighted_sum`)
    /// entirely on `dev`'s active stream with zero allocations (CUDA Graph capture-safe).
    ///
    /// On any miss or out-of-range expert id, `scratch.miss_flag` is set to `1`
    /// and all downstream routed kernels exit immediately.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_gpu_slot_dispatch(
        &self,
        dev: &CudaDevice,
        layer: u32,
        k: usize,
        x: &CudaView<'_, f32>,
        topk_idx: &CudaView<'_, u32>,
        weights: &CudaView<'_, f32>,
        scratch: &mut GpuSlotScratch,
    ) -> Result<()> {
        let Some(table) = &self.slot_table else {
            candle_core::bail!("GPU slot table not initialized");
        };
        let Some((gu_dt, Some(down_dt))) = self
            .layer_dtypes
            .get(layer as usize)
            .copied()
            .flatten()
        else {
            candle_core::bail!("layer {layer} missing full GateUpCache dtypes");
        };
        let gu_kernel = routed_q8_1_indirect_kernel(gu_dt).ok_or_else(|| {
            candle_core::Error::Msg(format!("unsupported indirect routed dtype {gu_dt:?}"))
        })?;
        let down_kernel = routed_q8_1_indirect_kernel(down_dt).ok_or_else(|| {
            candle_core::Error::Msg(format!("unsupported indirect routed dtype {down_dt:?}"))
        })?;
        let n_experts = *self.layer_experts.get(layer as usize).unwrap_or(&0);
        if k == 0 || k > MAX_CACHED_ROUTES || n_experts == 0 {
            candle_core::bail!("invalid GPU slot lookup geometry: k={k}, n_experts={n_experts}");
        }
        let n_experts_u32 = u32::try_from(n_experts).map_err(candle_core::Error::wrap)?;
        let k_u32 = u32::try_from(k).map_err(candle_core::Error::wrap)?;

        // 1. Resolve `(layer, topk_idx[0..k])` against the fixed-address GPU slot table.
        {
            let h = table.host.lock().unwrap_or_else(|p| p.into_inner());
            let base = layer as usize * table.max_experts * 3;
            let layer_slice = h.dev_table.slice(base..base + n_experts * 3);
            let mut gu_ptrs = scratch.gu_ptrs.slice_mut(0..2 * k);
            let mut down_ptrs = scratch.down_ptrs.slice_mut(0..k);
            let mut miss_flag = scratch.miss_flag.slice_mut(0..1);
            let f_lookup = dev.get_or_load_func("routed_table_lookup", &kernels::QUANTIZED)?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = f_lookup.builder();
            args.arg(&layer_slice)
                .arg(topk_idx)
                .arg(&mut gu_ptrs)
                .arg(&mut down_ptrs)
                .arg(&mut miss_flag)
                .arg(&n_experts_u32)
                .arg(&k_u32);
            // SAFETY: `layer_slice` stays valid for the lifetime of `DeviceSlotTable`,
            // and scratch buffers are sized for up to `MAX_CACHED_ROUTES`.
            unsafe { args.launch(cfg) }.w()?;
        }

        let q8_x_words = (self.hidden / 32) * Q8_1_WORDS_PER_BLOCK;
        let q8_acts_words = k * (self.rows / 32) * Q8_1_WORDS_PER_BLOCK;

        // 2. Quantize input row to Q8_1.
        {
            let mut q8_x_out = scratch.q8_x.slice_mut(0..q8_x_words);
            quantize_q8_1_rows(dev, x, &mut q8_x_out, self.hidden, 1)?;
        }

        // 3. Predicated indirect Gate + Up projections.
        {
            let gu_ptrs = scratch.gu_ptrs.slice(0..2 * k);
            let miss_flag = scratch.miss_flag.slice(0..1);
            let q8_x_in = scratch.q8_x.slice(0..q8_x_words);
            let mut pairs_out = scratch.pairs.slice_mut(0..2 * k * self.rows);
            let blocks = self.hidden / gu_dt.block_size();
            let x_stride_blocks = 0usize;
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(self.rows.div_ceil(ROUTED_Q8_1_ROWS_PER_BLOCK))
                        .map_err(candle_core::Error::wrap)?,
                    (2 * k) as u32,
                    1,
                ),
                block_dim: ((ROUTED_Q8_1_WARPS_PER_BLOCK * 32) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = dev.get_or_load_func(gu_kernel, &kernels::QUANTIZED)?;
            let mut args = func.builder();
            args.arg(&gu_ptrs)
                .arg(&miss_flag)
                .arg(&q8_x_in)
                .arg(&mut pairs_out)
                .arg(&self.rows)
                .arg(&blocks)
                .arg(&x_stride_blocks);
            unsafe { args.launch(cfg) }.w()?;
        }

        // 4. Predicated fused SwiGLU + Q8_1 quantization.
        {
            let pairs_in = scratch.pairs.slice(0..2 * k * self.rows);
            let miss_flag = scratch.miss_flag.slice(0..1);
            let mut q8_acts_out = scratch.q8_acts.slice_mut(0..q8_acts_words);
            let total_blocks = k * (self.rows / 32);
            let func = dev.get_or_load_func("routed_silu_mul_q8_1_pred", &kernels::QUANTIZED)?;
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(total_blocks.div_ceil(4)).map_err(candle_core::Error::wrap)?,
                    1,
                    1,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = func.builder();
            args.arg(&pairs_in)
                .arg(&miss_flag)
                .arg(&mut q8_acts_out)
                .arg(&self.rows)
                .arg(&k);
            unsafe { args.launch(cfg) }.w()?;
        }

        // 5. Predicated indirect Down projections.
        {
            let down_ptrs = scratch.down_ptrs.slice(0..k);
            let miss_flag = scratch.miss_flag.slice(0..1);
            let q8_acts_in = scratch.q8_acts.slice(0..q8_acts_words);
            let mut down_out = scratch.down.slice_mut(0..k * self.hidden);
            let blocks = self.rows / down_dt.block_size();
            let x_stride_blocks = self.rows / 32;
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(self.hidden.div_ceil(ROUTED_Q8_1_ROWS_PER_BLOCK))
                        .map_err(candle_core::Error::wrap)?,
                    k as u32,
                    1,
                ),
                block_dim: ((ROUTED_Q8_1_WARPS_PER_BLOCK * 32) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = dev.get_or_load_func(down_kernel, &kernels::QUANTIZED)?;
            let mut args = func.builder();
            args.arg(&down_ptrs)
                .arg(&miss_flag)
                .arg(&q8_acts_in)
                .arg(&mut down_out)
                .arg(&self.hidden)
                .arg(&blocks)
                .arg(&x_stride_blocks);
            unsafe { args.launch(cfg) }.w()?;
        }

        // 6. Predicated weighted sum across the `k` routed outputs.
        {
            let down_v = scratch.down.slice(0..k * self.hidden);
            let miss_flag = scratch.miss_flag.slice(0..1);
            let (mut os, ol) = scratch.out_tensor.storage_mut_and_layout();
            let Storage::Cuda(oc) = &mut *os else {
                candle_core::bail!("expected CUDA f32 storage for GPU slot output");
            };
            let mut out_v = oc
                .as_cuda_slice_mut::<f32>()?
                .slice_mut(ol.start_offset()..ol.start_offset() + self.hidden);
            let func = dev.get_or_load_func("routed_weighted_sum_f32_pred", &kernels::QUANTIZED)?;
            let cfg = LaunchConfig::for_num_elems(self.hidden as u32);
            let mut args = func.builder();
            args.arg(&down_v)
                .arg(weights)
                .arg(&miss_flag)
                .arg(&mut out_v)
                .arg(&self.hidden)
                .arg(&k);
            unsafe { args.launch(cfg) }.w()?;
        }
        Ok(())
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
        if k == 0
            || k > MAX_CACHED_ROUTES
            || routes.ids.len() != tokens * k
            || routes.weights.len() != tokens * k
        {
            candle_core::bail!("invalid CUDA verification routes");
        }
        for (t, ids) in routes.ids.chunks_exact(k).enumerate() {
            for (s, &id) in ids.iter().enumerate() {
                crate::moe::check_expert_id(moe.arch, id as usize, moe.experts.len(), t, s)?;
            }
        }
        if x.device().is_cuda() {
            let dev = x.device().as_cuda_device()?;
            self.sync_slot_table(&dev.cuda_stream())?;
        }
        if !self.full
            || tokens == 0
            || tokens > MAX_VERIFY_TOKENS
            || h != self.hidden
            || !x.device().is_cuda()
            || x.dtype() != DType::F32
        {
            return self.verify_serial(moe, x, &routes, tokens, h, k);
        }

        // Partition every (t, s) route to preserve exact per-route hit/miss stats
        // and upload requests, while coalescing duplicate (expert_id, token) work.
        let pool = self.uploader.as_ref().map(|u| u.pool());
        let t1_full = pool.is_none_or(|p| p.resident() >= p.capacity());
        let total_routes = tokens * k;
        #[derive(Clone, Copy)]
        enum RouteSource {
            Tier1(usize),
            Tier2(usize),
            Cpu(usize),
        }
        let mut route_src = vec![RouteSource::Cpu(0); total_routes];

        // Unique Tier-1 experts -> (Arc<GateUp>, Vec<(token_idx, unique_pair_idx)>)
        let mut t1_expert_map: HashMap<u32, usize> = HashMap::new();
        let mut t1_groups: Vec<(Arc<GateUp>, Vec<(usize, usize)>)> = Vec::new();
        let mut t1_pair_map: HashMap<(u32, usize), usize> = HashMap::new();
        let mut n_t1_pairs = 0usize;

        // Unique Tier-2 hits -> (Arc<Expert>, Vec<(token_idx, unique_out_idx)>)
        let mut t2_expert_map: HashMap<u32, usize> = HashMap::new();
        let mut t2_groups: Vec<(Arc<dyn crate::moe::Expert + Send + Sync>, Vec<(usize, usize)>)> =
            Vec::new();
        let mut t2_pair_map: HashMap<(u32, usize), usize> = HashMap::new();
        let mut n_t2_pairs = 0usize;

        // Unique CPU misses -> (expert_id, Vec<(token_idx, unique_out_idx)>)
        let mut cpu_expert_map: HashMap<u32, usize> = HashMap::new();
        let mut cpu_groups: Vec<(u32, Vec<(usize, usize)>)> = Vec::new();
        let mut cpu_pair_map: HashMap<(u32, usize), usize> = HashMap::new();
        let mut n_cpu_pairs = 0usize;
        let mut cpu_miss_ids: Vec<u32> = Vec::new();

        for t in 0..tokens {
            for s in 0..k {
                let r = t * k + s;
                let id = routes.ids[r];
                let hit = if let Some(slot) = self.resident_slot(moe.layer, id) {
                    Some(slot)
                } else {
                    pool.and_then(|p| p.lookup(moe.layer, id))
                };
                if let Some(slot) = hit {
                    let u_idx = *t1_pair_map.entry((id, t)).or_insert_with(|| {
                        let idx = n_t1_pairs;
                        n_t1_pairs += 1;
                        let g_idx = *t1_expert_map.entry(id).or_insert_with(|| {
                            let gi = t1_groups.len();
                            t1_groups.push((slot, Vec::new()));
                            gi
                        });
                        t1_groups[g_idx].1.push((t, idx));
                        idx
                    });
                    route_src[r] = RouteSource::Tier1(u_idx);
                    continue;
                }
                if let (Some(u), Some(p)) = (&self.uploader, pool) {
                    if !t1_full || p.is_hot(moe.layer, id) {
                        u.request(moe.layer, id);
                    }
                }
                if let Some(t2) = &moe.overflow_cache {
                    let handles = moe.experts.get(id as usize).and_then(|m| m.prefetch.as_ref());
                    if let Some(dev_exp) = t2.lookup_overflow(moe.layer, id, t1_full, handles) {
                        let u_idx = *t2_pair_map.entry((id, t)).or_insert_with(|| {
                            let idx = n_t2_pairs;
                            n_t2_pairs += 1;
                            let g_idx = *t2_expert_map.entry(id).or_insert_with(|| {
                                let gi = t2_groups.len();
                                t2_groups.push((dev_exp, Vec::new()));
                                gi
                            });
                            t2_groups[g_idx].1.push((t, idx));
                            idx
                        });
                        route_src[r] = RouteSource::Tier2(u_idx);
                        continue;
                    }
                }
                let u_idx = *cpu_pair_map.entry((id, t)).or_insert_with(|| {
                    let idx = n_cpu_pairs;
                    n_cpu_pairs += 1;
                    let g_idx = *cpu_expert_map.entry(id).or_insert_with(|| {
                        let gi = cpu_groups.len();
                        cpu_groups.push((id, Vec::new()));
                        cpu_miss_ids.push(id);
                        gi
                    });
                    cpu_groups[g_idx].1.push((t, idx));
                    idx
                });
                route_src[r] = RouteSource::Cpu(u_idx);
            }
        }

        let dev = x.device().as_cuda_device()?;
        let x_contig = x.contiguous()?;

        // Fast path: ALL routes across ALL `tokens` hit Tier-1 CUDA slots.
        // Quantizes all `T` rows once, runs coalesced Gate+Up / SwiGLU+Q8_1 /
        // Down across all tokens, and reduces on-device in exact expert-major
        // order with zero activation DtoH or output HtoD transfers.
        if cpu_groups.is_empty() && t2_groups.is_empty() && n_t1_pairs > 0 {
            let mut scratch = self.acquire_verify_scratch(dev)?;
            {
                let (xs, xl) = x_contig.storage_and_layout();
                let xv = view(&xs, xl)?;
                self.run_verify_t1_on_device(
                    dev,
                    &t1_groups,
                    n_t1_pairs,
                    tokens,
                    &xv,
                    &mut scratch,
                )?;
            }
            // Build per-token expert-major reduction indices & weights (matching
            // prefill's `(expert_id, slot)` order including duplicate routes).
            let mut out_indices = Vec::with_capacity(total_routes);
            let mut sorted_weights = Vec::with_capacity(total_routes);
            for t in 0..tokens {
                let ids = &routes.ids[t * k..(t + 1) * k];
                let mut order: [usize; MAX_CACHED_ROUTES] = std::array::from_fn(|s| s);
                order[..k].sort_unstable_by_key(|&s| (ids[s], s));
                for &s in &order[..k] {
                    let RouteSource::Tier1(u_idx) = route_src[t * k + s] else {
                        unreachable!("checked all Tier-1");
                    };
                    out_indices.push(u_idx as u32);
                    sorted_weights.push(routes.weights[t * k + s]);
                }
            }
            {
                let mut idx_dst = scratch.out_indices.slice_mut(0..total_routes);
                dev.memcpy_htod(&out_indices, &mut idx_dst)?;
                let mut w_dst = scratch.weights.slice_mut(0..total_routes);
                dev.memcpy_htod(&sorted_weights, &mut w_dst)?;
            }
            let down_v = scratch.down.slice(0..n_t1_pairs * h);
            let idx_v = scratch.out_indices.slice(0..total_routes);
            let w_v = scratch.weights.slice(0..total_routes);
            // SAFETY: kernel writes every element in `0..tokens * h`.
            let mut out_buf = unsafe { dev.alloc::<f32>(tokens * h)? };
            let func = dev.get_or_load_func("routed_batch_weighted_sum_f32", &kernels::QUANTIZED)?;
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(h.div_ceil(256)).map_err(candle_core::Error::wrap)?,
                    u32::try_from(tokens).map_err(candle_core::Error::wrap)?,
                    1,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = func.builder();
            args.arg(&down_v)
                .arg(&idx_v)
                .arg(&w_v)
                .arg(&mut out_buf)
                .arg(&h)
                .arg(&tokens)
                .arg(&k);
            unsafe { args.launch(cfg) }.w()?;
            let out_tensor = Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(out_buf, dev.clone())),
                candle_core::Shape::from((tokens, h)),
                BackpropOp::none(),
                false,
            );
            return Ok((out_tensor, routes.ids));
        }

        // Mixed path: stage host / Tier-2 inputs BEFORE launching Tier-1 GPU
        // kernels so copies never stall behind the GPU expert queue.
        let host_x = if cpu_groups.is_empty() {
            None
        } else {
            Some(crate::moe::on_device(&x_contig, &Device::Cpu)?)
        };
        let t2_x = if t2_groups.is_empty() {
            None
        } else {
            let t2 = moe
                .overflow_cache
                .as_ref()
                .expect("t2_groups implies overflow_cache");
            Some(crate::moe::on_device(&x_contig, &t2.device)?)
        };

        // Enqueue ALL batched Tier-1 GPU work asynchronously across all `tokens`.
        let pending_t1 = if n_t1_pairs > 0 {
            let mut scratch = self.acquire_verify_scratch(dev)?;
            {
                let (xs, xl) = x_contig.storage_and_layout();
                let xv = view(&xs, xl)?;
                self.run_verify_t1_on_device(
                    dev,
                    &t1_groups,
                    n_t1_pairs,
                    tokens,
                    &xv,
                    &mut scratch,
                )?;
            }
            Some((scratch, t1_groups))
        } else {
            None
        };

        // Run Tier-2 hits and CPU misses while the GPU executes Tier-1.
        let host_and_t2 = (|| -> Result<(Vec<Option<Tensor>>, Vec<Option<Tensor>>)> {
            let mut t2_outs: Vec<Option<Tensor>> = vec![None; n_t2_pairs];
            if let Some(x_t2) = t2_x.as_ref() {
                for (exp, toks) in &t2_groups {
                    if toks.len() == 1 {
                        let (t, u_idx) = toks[0];
                        let y = exp.forward(&x_t2.narrow(0, t, 1)?)?;
                        t2_outs[u_idx] = Some(crate::moe::on_device(&y, &Device::Cpu)?.into_owned());
                    } else {
                        let rows: Vec<Tensor> = toks
                            .iter()
                            .map(|&(t, _)| x_t2.narrow(0, t, 1))
                            .collect::<Result<_>>()?;
                        let bx = Tensor::cat(&rows, 0)?;
                        let by_dev = exp.forward(&bx)?;
                        let by = crate::moe::on_device(&by_dev, &Device::Cpu)?;
                        for (i, &(_, u_idx)) in toks.iter().enumerate() {
                            t2_outs[u_idx] = Some(by.narrow(0, i, 1)?);
                        }
                    }
                }
            }

            let mut cpu_outs: Vec<Option<Tensor>> = vec![None; n_cpu_pairs];
            if let Some(hx) = host_x.as_ref() {
                let _busy = moe
                    .overflow_cache
                    .as_ref()
                    .and_then(|t2| t2.busy_guard(moe.layer, &cpu_miss_ids));
                let computed: Vec<Vec<(usize, Tensor)>> = crate::simd::in_matmul_pool(|| {
                    cpu_groups
                        .par_iter()
                        .map(|(eid, toks)| -> Result<Vec<(usize, Tensor)>> {
                            let expert = &moe.experts[*eid as usize];
                            if toks.len() == 1 {
                                let (t, u_idx) = toks[0];
                                let y = expert.forward(&hx.narrow(0, t, 1)?)?;
                                Ok(vec![(u_idx, y)])
                            } else {
                                let rows: Vec<Tensor> = toks
                                    .iter()
                                    .map(|&(t, _)| hx.narrow(0, t, 1))
                                    .collect::<Result<_>>()?;
                                let bx = Tensor::cat(&rows, 0)?;
                                let by = expert.forward(&bx)?;
                                let mut out = Vec::with_capacity(toks.len());
                                for (i, &(_, u_idx)) in toks.iter().enumerate() {
                                    out.push((u_idx, by.narrow(0, i, 1)?));
                                }
                                Ok(out)
                            }
                        })
                        .collect::<Result<Vec<_>>>()
                })?;
                for group in computed {
                    for (u_idx, y) in group {
                        cpu_outs[u_idx] = Some(y);
                    }
                }
            }
            Ok((cpu_outs, t2_outs))
        })();

        let (cpu_outs, t2_outs) = match host_and_t2 {
            Ok(v) => v,
            Err(e) => {
                if let Some((_scratch, _groups)) = pending_t1 {
                    let _ = candle_core::backend::BackendDevice::synchronize(dev);
                }
                return Err(e);
            }
        };

        let t1_host = if let Some((scratch, _groups)) = pending_t1 {
            let ys = dev.clone_dtoh(&scratch.down.slice(0..n_t1_pairs * h))?;
            drop(scratch);
            ys
        } else {
            Vec::new()
        };

        // Accumulate every token's routes in exact expert-major `(expert_id, s)` order.
        let mut y = vec![0f32; tokens * h];
        for t in 0..tokens {
            let ids = &routes.ids[t * k..(t + 1) * k];
            let mut order: [usize; MAX_CACHED_ROUTES] = std::array::from_fn(|s| s);
            order[..k].sort_unstable_by_key(|&s| (ids[s], s));
            for &s in &order[..k] {
                let w = routes.weights[t * k + s];
                match route_src[t * k + s] {
                    RouteSource::Tier1(u_idx) => {
                        let dst = &mut y[t * h..(t + 1) * h];
                        let src = &t1_host[u_idx * h..(u_idx + 1) * h];
                        for (d, &v) in dst.iter_mut().zip(src) {
                            *d += v * w;
                        }
                    }
                    RouteSource::Tier2(u_idx) => {
                        let ten = t2_outs[u_idx].as_ref().expect("T2 output computed");
                        crate::moe::accumulate_cpu_expert(
                            ten,
                            h,
                            std::iter::once((t as u32, w)),
                            &mut y,
                        )?;
                    }
                    RouteSource::Cpu(u_idx) => {
                        let ten = cpu_outs[u_idx].as_ref().expect("CPU output computed");
                        crate::moe::accumulate_cpu_expert(
                            ten,
                            h,
                            std::iter::once((t as u32, w)),
                            &mut y,
                        )?;
                    }
                }
            }
        }
        Ok((Tensor::from_vec(y, (tokens, h), x.device())?, routes.ids))
    }

    fn verify_serial(
        &self,
        moe: &Moe,
        x: &Tensor,
        routes: &crate::moe::Routing,
        tokens: usize,
        h: usize,
        k: usize,
    ) -> Result<(Tensor, Vec<u32>)> {
        let mut y = vec![0f32; tokens * h];
        for (t, ids) in routes.ids.chunks_exact(k).enumerate() {
            let outputs = self.decode(moe, ids, &x.narrow(0, t, 1)?)?;
            let mut order: [usize; MAX_CACHED_ROUTES] = std::array::from_fn(|s| s);
            order[..k].sort_unstable_by_key(|&s| (ids[s], s));
            for &s in &order[..k] {
                crate::moe::accumulate_cpu_expert(
                    &outputs[s],
                    h,
                    std::iter::once((t as u32, routes.weights[t * k + s])),
                    &mut y,
                )?;
            }
        }
        Ok((Tensor::from_vec(y, (tokens, h), x.device())?, routes.ids.clone()))
    }

    fn acquire_verify_scratch(&self, dev: &CudaDevice) -> Result<VerifyScratchGuard<'_>> {
        let buf = self.verify_scratch.lock().ok().and_then(|mut s| s.take());
        let buf = match buf {
            Some(b) => b,
            None => VerifyScratch::new(dev, self.rows, self.hidden)?,
        };
        Ok(VerifyScratchGuard {
            cache: self,
            buf: Some(buf),
        })
    }

    fn run_verify_t1_on_device(
        &self,
        dev: &CudaDevice,
        groups: &[(Arc<GateUp>, Vec<(usize, usize)>)],
        n_pairs: usize,
        n_tokens: usize,
        x: &CudaView<'_, f32>,
        scratch: &mut VerifyScratch,
    ) -> Result<()> {
        let stream = dev.cuda_stream();
        let gu_dt = groups[0].0.gate_up_dtype;
        let down_dt = groups[0]
            .0
            .down
            .as_ref()
            .expect("full slot required for batched verify")
            .0;
        let gu_kernel = routed_q8_1_batch_kernel(gu_dt).ok_or_else(|| {
            candle_core::Error::Msg(format!("unsupported batched routed dtype {gu_dt:?}"))
        })?;
        let down_kernel = routed_q8_1_batch_kernel(down_dt).ok_or_else(|| {
            candle_core::Error::Msg(format!("unsupported batched routed dtype {down_dt:?}"))
        })?;

        let mut gu_tasks = Vec::with_capacity(groups.len() * 2);
        let mut down_tasks = Vec::with_capacity(groups.len());
        let mut guards = Vec::with_capacity(groups.len() * 3);
        for (slot, toks) in groups {
            if slot.gate_up_dtype != gu_dt {
                candle_core::bail!(
                    "mismatched batched gate/up dtypes: {:?} vs {gu_dt:?}",
                    slot.gate_up_dtype
                );
            }
            let (dt_d, w_down) = slot.down.as_ref().expect("full slot required");
            if *dt_d != down_dt {
                candle_core::bail!("mismatched batched down dtypes: {dt_d:?} vs {down_dt:?}");
            }
            let (g_ptr, g_guard) = slot.weights[0].device_ptr_with_guard(&stream)?;
            let (u_ptr, u_guard) = slot.weights[1].device_ptr_with_guard(&stream)?;
            let (d_ptr, d_guard) = w_down.device_ptr_with_guard(&stream)?;
            guards.push(g_guard);
            guards.push(u_guard);
            guards.push(d_guard);

            for chunk in toks.chunks(ROUTED_BATCH_MAX_TOKENS) {
                let mut g_task = RoutedBatchTask {
                    weight: g_ptr as u64,
                    in_idx: [0; ROUTED_BATCH_MAX_TOKENS],
                    out_idx: [0; ROUTED_BATCH_MAX_TOKENS],
                    count: chunk.len() as u32,
                    _pad: 0,
                };
                let mut u_task = RoutedBatchTask {
                    weight: u_ptr as u64,
                    in_idx: [0; ROUTED_BATCH_MAX_TOKENS],
                    out_idx: [0; ROUTED_BATCH_MAX_TOKENS],
                    count: chunk.len() as u32,
                    _pad: 0,
                };
                let mut d_task = RoutedBatchTask {
                    weight: d_ptr as u64,
                    in_idx: [0; ROUTED_BATCH_MAX_TOKENS],
                    out_idx: [0; ROUTED_BATCH_MAX_TOKENS],
                    count: chunk.len() as u32,
                    _pad: 0,
                };
                for (j, &(tok, u_idx)) in chunk.iter().enumerate() {
                    g_task.in_idx[j] = tok as u32;
                    g_task.out_idx[j] = (2 * u_idx) as u32;
                    u_task.in_idx[j] = tok as u32;
                    u_task.out_idx[j] = (2 * u_idx + 1) as u32;
                    d_task.in_idx[j] = u_idx as u32;
                    d_task.out_idx[j] = u_idx as u32;
                }
                gu_tasks.push(g_task);
                gu_tasks.push(u_task);
                down_tasks.push(d_task);
            }
        }

        let q8_x_words = n_tokens * (self.hidden / 32) * Q8_1_WORDS_PER_BLOCK;
        let q8_acts_words = n_pairs * (self.rows / 32) * Q8_1_WORDS_PER_BLOCK;

        // 1. Batched T-token Q8_1 quantization in one launch.
        {
            let mut q8_x_out = scratch.q8_x.slice_mut(0..q8_x_words);
            quantize_q8_1_rows(dev, x, &mut q8_x_out, self.hidden, n_tokens)?;
        }

        // 2. Coalesced Gate+Up across all unique (expert, token) pairs.
        {
            let bytes = tasks_as_bytes(&gu_tasks);
            let mut t_dst = scratch.tasks.slice_mut(0..bytes.len());
            dev.memcpy_htod(bytes, &mut t_dst)?;
            let tasks_v = scratch.tasks.slice(0..bytes.len());
            let q8_x_in = scratch.q8_x.slice(0..q8_x_words);
            let mut pairs_out = scratch.pairs.slice_mut(0..2 * n_pairs * self.rows);
            let blocks = self.hidden / gu_dt.block_size();
            let x_stride_blocks = self.hidden / 32;
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(self.rows.div_ceil(ROUTED_BATCH_ROWS_PER_BLOCK))
                        .map_err(candle_core::Error::wrap)?,
                    u32::try_from(gu_tasks.len()).map_err(candle_core::Error::wrap)?,
                    1,
                ),
                block_dim: ((ROUTED_BATCH_WARPS_PER_BLOCK * 32) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = dev.get_or_load_func(gu_kernel, &kernels::QUANTIZED)?;
            let mut args = func.builder();
            args.arg(&tasks_v)
                .arg(&q8_x_in)
                .arg(&mut pairs_out)
                .arg(&self.rows)
                .arg(&blocks)
                .arg(&x_stride_blocks);
            unsafe { args.launch(cfg) }.w()?;
        }

        // 3. Fused SwiGLU + Q8_1 quantization across all unique pairs in one launch.
        {
            let pairs_in = scratch.pairs.slice(0..2 * n_pairs * self.rows);
            let mut q8_acts_out = scratch.q8_acts.slice_mut(0..q8_acts_words);
            let total_blocks = n_pairs * (self.rows / 32);
            let func = dev.get_or_load_func("routed_silu_mul_q8_1", &kernels::QUANTIZED)?;
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(total_blocks.div_ceil(4)).map_err(candle_core::Error::wrap)?,
                    1,
                    1,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = func.builder();
            args.arg(&pairs_in)
                .arg(&mut q8_acts_out)
                .arg(&self.rows)
                .arg(&n_pairs);
            unsafe { args.launch(cfg) }.w()?;
        }

        // 4. Coalesced Down projection across all unique (expert, token) pairs.
        {
            let bytes = tasks_as_bytes(&down_tasks);
            let mut t_dst = scratch.tasks.slice_mut(0..bytes.len());
            dev.memcpy_htod(bytes, &mut t_dst)?;
            let tasks_v = scratch.tasks.slice(0..bytes.len());
            let q8_acts_in = scratch.q8_acts.slice(0..q8_acts_words);
            let mut down_out = scratch.down.slice_mut(0..n_pairs * self.hidden);
            let blocks = self.rows / down_dt.block_size();
            let x_stride_blocks = self.rows / 32;
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(self.hidden.div_ceil(ROUTED_BATCH_ROWS_PER_BLOCK))
                        .map_err(candle_core::Error::wrap)?,
                    u32::try_from(down_tasks.len()).map_err(candle_core::Error::wrap)?,
                    1,
                ),
                block_dim: ((ROUTED_BATCH_WARPS_PER_BLOCK * 32) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = dev.get_or_load_func(down_kernel, &kernels::QUANTIZED)?;
            let mut args = func.builder();
            args.arg(&tasks_v)
                .arg(&q8_acts_in)
                .arg(&mut down_out)
                .arg(&self.hidden)
                .arg(&blocks)
                .arg(&x_stride_blocks);
            unsafe { args.launch(cfg) }.w()?;
        }

        drop(guards);
        Ok(())
    }

    pub(super) fn decode(&self, moe: &Moe, ids: &[u32], x: &Tensor) -> Result<Vec<Tensor>> {
        self.decode_with(moe, ids, x, false)
    }

    fn down_resident(&self, moe: &Moe, e: usize) -> bool {
        self.full
            || moe
                .experts
                .get(e)
                .and_then(|m| m.prefetch.as_ref())
                .and_then(|h| crate::mmap_tensor::MmapPrefetch::mapped_range(&*h.down))
                .and_then(|r| r.resident_pages())
                .is_none_or(|(resident, total)| resident == total)
    }

    /// Whether expert `e` of `moe` counts as cached for a cached-experts
    /// draft pass: its slot is resident, and with gate/up-only slots the
    /// host `down` projection it still runs has all its pages in RAM.
    pub(super) fn draft_cached(&self, moe: &Moe, e: usize) -> bool {
        if !self.contains(moe.layer, e as u32) {
            return moe
                .overflow_cache
                .as_ref()
                .is_some_and(|t2| t2.pool.contains(moe.layer, e as u32));
        }
        self.down_resident(moe, e)
    }

    /// Batched cached-experts draft row: peeks and holds every selected
    /// Tier-1 / Tier-2 slot up front (closing eviction TOCTOU races and
    /// avoiding `AfterRam` CPU fallbacks during drafts), and runs all full
    /// Tier-1 hits in a single on-device launch + weighted sum with zero
    /// activation D2H/H2D round-trips.
    pub(super) fn decode_cached_row(
        &self,
        moe: &Moe,
        x2: &Tensor,
        topk_idx: &Tensor,
        weights: &Tensor,
    ) -> Result<(Tensor, Vec<u32>)> {
        let ids: Vec<u32> = topk_idx.flatten_all()?.to_vec1()?;
        let w: Vec<f32> = weights.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
        for (s, &e) in ids.iter().enumerate() {
            crate::moe::check_expert_id(moe.arch, e as usize, moe.experts.len(), 0, s)?;
        }
        let pool = self.uploader.as_ref().map(|u| u.pool());
        let t1_picked = std::cell::RefCell::new(Vec::<(u32, Arc<GateUp>)>::with_capacity(ids.len()));
        let t2_picked = std::cell::RefCell::new(
            Vec::<(u32, Arc<dyn crate::moe::Expert + Send + Sync>)>::with_capacity(ids.len()),
        );
        let kept = crate::moe::cached_routes(&ids, &w, |e| {
            if self.down_resident(moe, e) {
                let hit = if let Some(slot) = self.resident_slot(moe.layer, e as u32) {
                    Some(slot)
                } else {
                    pool.and_then(|p| p.peek(moe.layer, e as u32))
                };
                if let Some(slot) = hit {
                    t1_picked.borrow_mut().push((e as u32, slot));
                    return true;
                }
            }
            if let Some(t2) = &moe.overflow_cache {
                if let Some(slot) = t2.pool.peek(moe.layer, e as u32) {
                    t2_picked.borrow_mut().push((
                        e as u32,
                        slot as Arc<dyn crate::moe::Expert + Send + Sync>,
                    ));
                    return true;
                }
            }
            false
        });
        if kept.is_empty() {
            return Ok((
                Tensor::zeros((1, self.hidden), x2.dtype(), x2.device())?,
                Vec::new(),
            ));
        }
        let mut t1_pool = t1_picked.into_inner();
        let mut t2_pool = t2_picked.into_inner();
        let mut kept_ids = Vec::with_capacity(kept.len());
        let mut kept_w = Vec::with_capacity(kept.len());
        let mut t1_hits = Vec::with_capacity(kept.len());
        let mut t2_hits = Vec::with_capacity(kept.len());
        for (slot, &(e, wt)) in kept.iter().enumerate() {
            kept_ids.push(e);
            kept_w.push(wt);
            if let Some(pos) = t1_pool.iter().position(|(id, _)| *id == e) {
                let (_, handle) = t1_pool.swap_remove(pos);
                t1_hits.push((slot, handle));
            } else if let Some(pos) = t2_pool.iter().position(|(id, _)| *id == e) {
                let (_, handle) = t2_pool.swap_remove(pos);
                t2_hits.push((slot, handle));
            } else {
                candle_core::bail!("{}: cached draft expert {e} handle missing", moe.arch);
            }
        }
        if self.full
            && !t1_hits.is_empty()
            && t1_hits.len() <= MAX_CACHED_ROUTES
            && t2_hits.is_empty()
            && x2.device().is_cuda()
            && x2.dtype() == DType::F32
            && x2.dims() == [1, self.hidden]
            && x2.is_contiguous()
        {
            let dev = x2.device().as_cuda_device()?;
            let mut scratch = self.acquire_scratch(dev)?;
            let n_hits = t1_hits.len();
            {
                let (xs, xl) = x2.storage_and_layout();
                let xv = view(&xs, xl)?;
                self.run_full_on_device(dev, &t1_hits, &xv, &mut scratch)?;
            }
            let mut w_dst = scratch.draft_w.slice_mut(0..n_hits);
            dev.memcpy_htod(&kept_w, &mut w_dst)?;
            let wv = scratch.draft_w.slice(0..n_hits);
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
            return Ok((out_tensor, kept_ids));
        }
        let outs = self.run_partitioned(moe, &kept_ids, t1_hits, t2_hits, Vec::new(), x2, true)?;
        let out = Tensor::stack(&outs, 0)?;
        let out = crate::moe::on_device(&out, x2.device())?;
        let wt = Tensor::from_vec(kept_w, (kept_ids.len(), 1, 1), x2.device())?;
        let y = out.broadcast_mul(&wt)?.sum(0)?;
        Ok((y, kept_ids))
    }

    fn acquire_scratch(&self, dev: &CudaDevice) -> Result<ScratchGuard<'_>> {
        let buf = self
            .scratch
            .lock()
            .ok()
            .and_then(|mut s| s.take());
        let buf = match buf {
            Some(b) => b,
            None => Scratch::new(dev, self.rows, self.hidden, self.full)?,
        };
        Ok(ScratchGuard {
            cache: self,
            buf: Some(buf),
        })
    }

    fn partition_routes(&self, moe: &Moe, ids: &[u32], draft: bool) -> RoutedPartition {
        if let Some(slots) = &self.resident_slots {
            let mut hits = Vec::with_capacity(ids.len());
            let mut misses = Vec::new();
            if let Some(layer_slots) = slots.get(moe.layer as usize) {
                for (slot, &id) in ids.iter().enumerate() {
                    if let Some(weights) = layer_slots.get(id as usize) {
                        hits.push((slot, Arc::clone(weights)));
                    } else {
                        misses.push(slot);
                    }
                }
            } else {
                misses.extend(0..ids.len());
            }
            return (hits, Vec::new(), misses);
        }
        let uploader = self
            .uploader
            .as_ref()
            .expect("dynamic GateUpCache owns uploader");
        let pool = uploader.pool();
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
                uploader.request(moe.layer, id);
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
    /// When the GPU-side slot table is active, launches slot lookup + indirect
    /// routed experts directly on-device before any `topk_idx` DtoH sync,
    /// falling back cleanly on any miss.
    pub(super) fn decode_row(
        &self,
        moe: &Moe,
        x: &Tensor,
        topk_idx: &Tensor,
        weights: &Tensor,
    ) -> Result<(Tensor, Vec<u32>)> {
        let k = moe.n_expert_used;
        if self.supports_gpu_slot_lookup(moe.layer)
            && k > 0
            && k <= MAX_CACHED_ROUTES
            && x.device().is_cuda()
            && x.dtype() == DType::F32
            && x.dims() == [1, self.hidden]
            && x.is_contiguous()
            && topk_idx.device().is_cuda()
            && topk_idx.dtype() == DType::U32
            && topk_idx.elem_count() == k
            && topk_idx.is_contiguous()
            && weights.device().is_cuda()
            && weights.dtype() == DType::F32
            && weights.elem_count() == k
        {
            let dev = x.device().as_cuda_device()?;
            self.sync_slot_table(&dev.cuda_stream())?;
            let w_contig = weights.contiguous()?;
            let mut scratch = self.acquire_scratch(dev)?;
            if let Some(gpu_slot) = scratch.gpu_slot.as_mut() {
                {
                    let (xs, xl) = x.storage_and_layout();
                    let xv = view(&xs, xl)?;
                    let (ts, tl) = topk_idx.storage_and_layout();
                    let tv = view_u32(&ts, tl)?;
                    let (ws, wl) = w_contig.storage_and_layout();
                    let wv = view(&ws, wl)?;
                    // Pack `topk_idx` right after `miss_flag` so both read back
                    // in one single blocking DtoH transfer instead of two.
                    let mut packed_ids = gpu_slot.miss_flag.slice_mut(1..1 + k);
                    dev.memcpy_dtod(&tv.slice(0..k), &mut packed_ids)?;
                    self.launch_gpu_slot_dispatch(dev, moe.layer, k, &xv, &tv, &wv, gpu_slot)?;
                }
                let mut host_u32 = vec![0u32; 1 + k];
                dev.memcpy_dtoh(&gpu_slot.miss_flag.slice(0..1 + k), &mut host_u32)?;
                let miss = host_u32[0];
                let ids = host_u32[1..1 + k].to_vec();
                if miss == 0 {
                    // Copy result out before releasing scratch.
                    let mut out_buf = unsafe { dev.alloc::<f32>(self.hidden)? };
                    {
                        let (os, ol) = gpu_slot.out_tensor.storage_and_layout();
                        let src = view(&os, ol)?;
                        let mut dst = out_buf.slice_mut(0..self.hidden);
                        dev.memcpy_dtod(&src, &mut dst)?;
                    }
                    drop(scratch);
                    self.record_gpu_hits(moe.layer, &ids);
                    let out_tensor = Tensor::from_storage(
                        Storage::Cuda(CudaStorage::wrap_cuda_slice(out_buf, dev.clone())),
                        candle_core::Shape::from((1, self.hidden)),
                        BackpropOp::none(),
                        false,
                    );
                    return Ok((out_tensor, ids));
                }
                drop(scratch);
                return self.decode_row_with_ids(moe, x, ids, weights);
            }
        }
        let ids: Vec<u32> = topk_idx.flatten_all()?.to_vec1()?;
        self.decode_row_with_ids(moe, x, ids, weights)
    }

    /// Fallback single-row decode when routed expert `ids` have already been
    /// read to host (avoids a redundant `topk_idx` DtoH sync after a GPU-table miss).
    pub(super) fn decode_row_with_ids(
        &self,
        moe: &Moe,
        x: &Tensor,
        ids: Vec<u32>,
        weights: &Tensor,
    ) -> Result<(Tensor, Vec<u32>)> {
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
                    {
                        let mut q8_x = scratch.q8_x.slice_mut(0..(self.hidden / 32) * Q8_1_WORDS_PER_BLOCK);
                        quantize_q8_1_rows(dev, &xv, &mut q8_x, self.hidden, 1)?;
                    }
                    let s: &mut Scratch = &mut scratch;
                    let q8_x_v = s.q8_x.slice(0..(self.hidden / 32) * Q8_1_WORDS_PER_BLOCK);
                    let mut pairs_out = s.pairs.slice_mut(0..2 * hits.len() * self.rows);
                    self.launch_routed_q8_1(dev, &hits, &q8_x_v, &mut pairs_out, false)?;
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

    fn launch_routed_q8_1(
        &self,
        dev: &CudaDevice,
        hits: &[(usize, Arc<GateUp>)],
        y_q8: &CudaView<'_, u32>,
        out: &mut CudaViewMut<'_, f32>,
        down: bool,
    ) -> Result<()> {
        let (rows, cols, x_stride_blocks) = if down {
            (self.hidden, self.rows, self.rows / 32)
        } else {
            (self.rows, self.hidden, 0)
        };
        if hits.is_empty() || hits.len() > MAX_CACHED_ROUTES {
            candle_core::bail!("invalid CUDA gate/up decode layout");
        }
        let stream = dev.cuda_stream();
        let mut pairs = Pairs([0; 2 * MAX_CACHED_ROUTES]);
        let mut guards = Vec::with_capacity(2 * hits.len());
        let first_dt = if down {
            hits[0].1.down.as_ref().expect("validated full slot").0
        } else {
            hits[0].1.gate_up_dtype
        };
        let kernel = routed_q8_1_kernel(first_dt).ok_or_else(|| {
            candle_core::Error::Msg(format!("unsupported routed CUDA dtype {first_dt:?}"))
        })?;
        for (_, hit) in hits {
            let weights = if down {
                let (dt, w) = hit.down.as_ref().expect("validated full slot");
                if *dt != first_dt {
                    candle_core::bail!("mismatched routed down dtypes: {dt:?} vs {first_dt:?}");
                }
                std::slice::from_ref(w)
            } else {
                if hit.gate_up_dtype != first_dt {
                    candle_core::bail!(
                        "mismatched routed gate/up dtypes: {:?} vs {first_dt:?}",
                        hit.gate_up_dtype
                    );
                }
                hit.weights.as_slice()
            };
            for w in weights {
                let (ptr, guard) = w.device_ptr_with_guard(&stream)?;
                pairs.0[guards.len()] = ptr as u64;
                guards.push(guard);
            }
        }
        let blocks = cols / first_dt.block_size();
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(rows.div_ceil(ROUTED_Q8_1_ROWS_PER_BLOCK))
                    .map_err(candle_core::Error::wrap)?,
                guards.len() as u32,
                1,
            ),
            block_dim: ((ROUTED_Q8_1_WARPS_PER_BLOCK * 32) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let func = dev.get_or_load_func(kernel, &kernels::QUANTIZED)?;
        let mut args = func.builder();
        args.arg(&pairs)
            .arg(y_q8)
            .arg(out)
            .arg(&rows)
            .arg(&blocks)
            .arg(&x_stride_blocks);
        // SAFETY: every warp writes up to ROUTED_Q8_1_ROWS_PER_WARP rows;
        // guards keep weights live through launch on the ordered CUDA stream.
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
        let q8_x_words = (self.hidden / 32) * Q8_1_WORDS_PER_BLOCK;
        let q8_acts_words = n_hits * (self.rows / 32) * Q8_1_WORDS_PER_BLOCK;
        {
            let mut q8_x_out = scratch.q8_x.slice_mut(0..q8_x_words);
            quantize_q8_1_rows(dev, x, &mut q8_x_out, self.hidden, 1)?;
        }
        {
            let q8_x_in = scratch.q8_x.slice(0..q8_x_words);
            let mut pairs_out = scratch.pairs.slice_mut(0..2 * n_hits * self.rows);
            self.launch_routed_q8_1(dev, hits, &q8_x_in, &mut pairs_out, false)?;
        }
        {
            let pairs_in = scratch.pairs.slice(0..2 * n_hits * self.rows);
            let mut q8_acts_out = scratch.q8_acts.slice_mut(0..q8_acts_words);
            let total_blocks = n_hits * (self.rows / 32);
            let func = dev.get_or_load_func("routed_silu_mul_q8_1", &kernels::QUANTIZED)?;
            let cfg = LaunchConfig {
                grid_dim: (
                    u32::try_from(total_blocks.div_ceil(4)).map_err(candle_core::Error::wrap)?,
                    1,
                    1,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = func.builder();
            args.arg(&pairs_in)
                .arg(&mut q8_acts_out)
                .arg(&self.rows)
                .arg(&n_hits);
            // SAFETY: self.rows is a multiple of 256 (exact warps); q8_acts_out
            // holds n_hits * (rows / 32) * Q8_1_WORDS_PER_BLOCK u32 words.
            unsafe { args.launch(cfg) }.w()?;
        }
        {
            let q8_acts_in = scratch.q8_acts.slice(0..q8_acts_words);
            let mut down_out = scratch.down.slice_mut(0..n_hits * self.hidden);
            self.launch_routed_q8_1(dev, hits, &q8_acts_in, &mut down_out, true)?;
        }
        Ok(())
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

    #[test]
    fn slot_table_tracker_generation_order_and_live_count() {
        let mut tr = super::SlotTableTracker::new(2, 3).unwrap();
        assert_eq!(tr.live_count, 0);
        // Zero down pointer (gate/up-only) must not count as live.
        assert!(!tr.record_publish(0, 1, 1, [10, 20, 0]));
        assert_eq!(tr.live_count, 0);
        // Publish valid slot -> live_count becomes 1.
        assert!(tr.record_publish(0, 1, 2, [10, 20, 30]));
        assert_eq!(tr.live_count, 1);
        // Re-publishing with a newer generation updates ptrs without double-counting.
        assert!(tr.record_publish(0, 1, 5, [11, 21, 31]));
        assert_eq!(tr.live_count, 1);
        // Stale remove (gen 2 < 5) must NOT clobber newer publish or decrement live_count.
        tr.record_remove(0, 1, 2);
        assert_eq!(tr.live_count, 1);
        // Out-of-order remove arriving BEFORE publish of same gen 7 blocks the stale publish.
        tr.record_remove(1, 2, 7);
        assert_eq!(tr.live_count, 1);
        assert!(!tr.record_publish(1, 2, 7, [40, 50, 60]));
        assert_eq!(tr.live_count, 1);
        // Remove matching current gen 5 decrements live_count and emits [0, 0, 0].
        tr.record_remove(0, 1, 5);
        assert_eq!(tr.live_count, 0);
        assert_eq!(tr.pending_updates.last(), Some(&(0, 1, [0, 0, 0])));
    }

    #[test]
    fn slot_table_defers_drop_during_warmup_and_keeps_dirty_until_drained()
    -> candle_core::Result<()> {
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        let table = super::DeviceSlotTable::new(cuda, 1, 2).expect("slot table");
        let stream = cuda.cuda_stream();
        let mk_payload = || -> candle_core::Result<std::sync::Arc<super::GateUp>> {
            let aligned = [0f32; 32];
            let bytes = unsafe {
                std::slice::from_raw_parts(aligned.as_ptr() as *const u8, aligned.len() * 4)
            };
            let mk_s = || {
                candle_core::quantized::QStorage::from_data(
                    std::borrow::Cow::Borrowed(bytes),
                    &dev,
                    candle_core::quantized::GgmlDType::F32,
                )
            };
            Ok(std::sync::Arc::new(super::GateUp {
                gate_up_dtype: candle_core::quantized::GgmlDType::F32,
                weights: [
                    super::GateUpWeight::Owned(mk_s()?),
                    super::GateUpWeight::Owned(mk_s()?),
                ],
                down: None,
                ptrs: [10, 20, 30],
                bytes: 0,
            }))
        };
        let p = mk_payload()?;
        let weak = std::sync::Arc::downgrade(&p);
        table.on_change(crate::residency::SlotChange::Published {
            layer: 0,
            expert: 0,
            generation: 1,
            payload: p.clone(),
        });
        table.on_change(crate::residency::SlotChange::Removed {
            layer: 0,
            expert: 0,
            generation: 1,
            payload: p,
        });

        // While a capture-stream warmup is pinned, sync must retain the
        // retired payload and keep `dirty == true`.
        let pin = table.pin_warmup();
        table.sync_on_stream(&stream)?;
        assert!(table.dirty.load(std::sync::atomic::Ordering::Acquire));
        assert!(weak.upgrade().is_some(), "payload freed while warmup pinned");
        assert_eq!(table.host.lock().unwrap().deferred_drop.len(), 1);
        drop(pin);

        // Once the warmup pin drops, sync fences the retired payload on the
        // main stream, keeping `dirty == true` until the event completes.
        table.sync_on_stream(&stream)?;
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        // A second sync drains the completed fence and clears `dirty`.
        table.sync_on_stream(&stream)?;
        assert!(!table.dirty.load(std::sync::atomic::Ordering::Acquire));
        assert!(weak.upgrade().is_none(), "payload should be reclaimed after fence");
        Ok(())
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

    #[test]
    fn routed_silu_mul_q8_1_matches_unfused_bitwise() -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        let (rows, n_hits) = (256usize, 4usize);
        let pairs: Vec<f32> = (0..2 * n_hits * rows)
            .map(|i| ((i as f32) * 0.217 - 0.4).sin() * 4.0)
            .collect();
        let d_pairs_t = candle_core::Tensor::from_vec(pairs, (2 * n_hits, rows), &dev)?;
        let (ps, pl) = d_pairs_t.storage_and_layout();
        let d_pairs = super::view(&ps, pl)?;
        let mut d_acts = unsafe { cuda.alloc::<f32>(n_hits * rows)? };
        let q8_words = n_hits * (rows / 32) * super::Q8_1_WORDS_PER_BLOCK;
        let mut d_q8_ref = unsafe { cuda.alloc::<u32>(q8_words)? };
        let mut d_q8_fused = unsafe { cuda.alloc::<u32>(q8_words)? };
        // Unfused reference: routed_silu_mul_f32 -> quantize_q8_1.
        let f_silu = cuda.get_or_load_func("routed_silu_mul_f32", &kernels::QUANTIZED)?;
        let mut a1 = f_silu.builder();
        a1.arg(&d_pairs).arg(&mut d_acts).arg(&rows).arg(&n_hits);
        unsafe { a1.launch(LaunchConfig::for_num_elems((n_hits * rows) as u32)) }.w()?;
        {
            let acts_v = d_acts.slice(0..);
            let mut ref_mut = d_q8_ref.slice_mut(0..);
            super::quantize_q8_1_rows(cuda, &acts_v, &mut ref_mut, rows, n_hits)?;
        }
        // Fused: routed_silu_mul_q8_1.
        let f_fused = cuda.get_or_load_func("routed_silu_mul_q8_1", &kernels::QUANTIZED)?;
        let total_blocks = n_hits * (rows / 32);
        let cfg = LaunchConfig {
            grid_dim: (total_blocks.div_ceil(4) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut a2 = f_fused.builder();
        a2.arg(&d_pairs).arg(&mut d_q8_fused).arg(&rows).arg(&n_hits);
        unsafe { a2.launch(cfg) }.w()?;
        let r = cuda.clone_dtoh(&d_q8_ref)?;
        let f = cuda.clone_dtoh(&d_q8_fused)?;
        assert_eq!(f, r, "routed_silu_mul_q8_1 must match unfused silu_mul + quantize_q8_1 bitwise");
        Ok(())
    }

    #[test]
    fn routed_q8_1_matches_reference_all_dtypes() -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        use candle_core::quantized::{GgmlDType, QStorage, QTensor};
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let dtypes = [
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q8_0,
        ];
        // Test both shared-memory path (cols=512 -> 576B) and stride>0 (down mode).
        for (rows, cols, n_hits, stride_mode) in [(256usize, 512usize, 4usize, false), (128, 512, 3, true)] {
            let x_data: Vec<f32> = (0..n_hits * cols)
                .map(|i| ((i as f32) * 0.137 + 0.3).sin() * 1.5)
                .collect();
            let n_x_rows = if stride_mode { n_hits } else { 1 };
            let x_t = candle_core::Tensor::from_vec(
                x_data[..n_x_rows * cols].to_vec(),
                (n_x_rows, cols),
                &dev,
            )?;
            let mut q8_buf = unsafe {
                cuda.alloc::<u32>(n_x_rows * (cols / 32) * super::Q8_1_WORDS_PER_BLOCK)?
            };
            {
                let (xs, xl) = x_t.storage_and_layout();
                let xv = super::view(&xs, xl)?;
                let mut q8_mut = q8_buf.slice_mut(0..);
                super::quantize_q8_1_rows(cuda, &xv, &mut q8_mut, cols, n_x_rows)?;
            }
            let q8_v = q8_buf.slice(0..);
            let x_stride_blocks = if stride_mode { cols / 32 } else { 0 };

            for dt in dtypes {
                let mut q_storages = Vec::with_capacity(n_hits);
                let mut ref_out = vec![0f32; n_hits * rows];
                for h in 0..n_hits {
                    let w_cpu = candle_core::Tensor::randn(
                        0f32,
                        0.05f32,
                        (rows, cols),
                        &candle_core::Device::Cpu,
                    )?;
                    let qt = QTensor::quantize(&w_cpu, dt)?;
                    let w_deq = qt.dequantize(&candle_core::Device::Cpu)?.to_vec2::<f32>()?;
                    let x_row = if stride_mode {
                        &x_data[h * cols..(h + 1) * cols]
                    } else {
                        &x_data[0..cols]
                    };
                    for r in 0..rows {
                        let mut acc = 0.0f32;
                        for c in 0..cols {
                            acc += w_deq[r][c] * x_row[c];
                        }
                        ref_out[h * rows + r] = acc;
                    }
                    let qdev = QStorage::from_data_transfer(qt.data()?, &dev, dt)?;
                    q_storages.push(qdev);
                }
                let mut pairs = super::Pairs([0; 2 * super::MAX_CACHED_ROUTES]);
                let mut guards = Vec::with_capacity(n_hits);
                for (i, w) in q_storages.iter().enumerate() {
                    let (ptr, guard) = w.device_ptr_with_guard(&stream)?;
                    pairs.0[i] = ptr as u64;
                    guards.push(guard);
                }
                let blocks = cols / dt.block_size();
                let mut d_out = unsafe { cuda.alloc::<f32>(n_hits * rows)? };
                let kernel = super::routed_q8_1_kernel(dt).unwrap();
                let func = cuda.get_or_load_func(kernel, &kernels::QUANTIZED)?;
                let cfg = LaunchConfig {
                    grid_dim: (
                        rows.div_ceil(super::ROUTED_Q8_1_ROWS_PER_BLOCK) as u32,
                        n_hits as u32,
                        1,
                    ),
                    block_dim: ((super::ROUTED_Q8_1_WARPS_PER_BLOCK * 32) as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut args = func.builder();
                args.arg(&pairs)
                    .arg(&q8_v)
                    .arg(&mut d_out)
                    .arg(&rows)
                    .arg(&blocks)
                    .arg(&x_stride_blocks);
                unsafe { args.launch(cfg) }.w()?;
                let got = cuda.clone_dtoh(&d_out)?;
                drop(guards);

                let ref_norm = ref_out.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let err_norm = got
                    .iter()
                    .zip(&ref_out)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt();
                let rel_err = err_norm / ref_norm;
                assert!(
                    rel_err < 2e-2,
                    "dt={dt:?} stride_mode={stride_mode}: Q8_1 rel_err={rel_err} >= 2e-2"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn routed_q8_1_microbench() -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        use candle_core::quantized::{GgmlDType, QStorage, QTensor};
        use std::time::Instant;
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        // Qwen4-35B-A3B routed MoE shape: hidden=2048, inter=512, top-k=8.
        let configs = [
            ("gate_up_q4k", GgmlDType::Q4K, 512usize, 2048usize, 16usize, 0usize),
            ("down_q4k", GgmlDType::Q4K, 2048usize, 512usize, 8usize, 512usize),
            ("down_q6k", GgmlDType::Q6K, 2048usize, 512usize, 8usize, 512usize),
        ];
        let warmups = 20usize;
        let iters = 100usize;
        for (label, dt, rows, cols, n_mats, stride) in configs {
            let n_x_rows = if stride == 0 { 1 } else { n_mats };
            let x_t = candle_core::Tensor::randn(0f32, 1f32, (n_x_rows, cols), &dev)?;
            let mut weights = Vec::with_capacity(n_mats);
            for _ in 0..n_mats {
                let w = candle_core::Tensor::randn(
                    0f32,
                    0.05f32,
                    (rows, cols),
                    &candle_core::Device::Cpu,
                )?;
                let qt = QTensor::quantize(&w, dt)?;
                weights.push(QStorage::from_data_transfer(qt.data()?, &dev, dt)?);
            }
            let mut pairs = super::Pairs([0; 2 * super::MAX_CACHED_ROUTES]);
            let mut guards = Vec::with_capacity(n_mats);
            for (i, w) in weights.iter().enumerate() {
                let (ptr, guard) = w.device_ptr_with_guard(&stream)?;
                pairs.0[i] = ptr as u64;
                guards.push(guard);
            }
            let mut d_out_old = unsafe { cuda.alloc::<f32>(n_mats * rows)? };
            let mut d_out_new = unsafe { cuda.alloc::<f32>(n_mats * rows)? };
            let mut q8_buf = unsafe {
                cuda.alloc::<u32>(n_x_rows * (cols / 32) * super::Q8_1_WORDS_PER_BLOCK)?
            };
            let (xs, xl) = x_t.storage_and_layout();
            let xv = super::view(&xs, xl)?;

            let blocks = cols / dt.block_size();
            let old_name = if dt == GgmlDType::Q4K { "routed_q4k_f32" } else { "routed_q6k_f32" };
            let f_old = cuda.get_or_load_func(old_name, &kernels::QUANTIZED)?;
            let cfg_old = LaunchConfig {
                grid_dim: (rows.div_ceil(8) as u32, n_mats as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            for _ in 0..warmups {
                let mut args = f_old.builder();
                args.arg(&pairs).arg(&xv).arg(&mut d_out_old).arg(&rows).arg(&blocks).arg(&stride);
                unsafe { args.launch(cfg_old) }.w()?;
            }
            candle_core::backend::BackendDevice::synchronize(cuda)?;
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut args = f_old.builder();
                args.arg(&pairs).arg(&xv).arg(&mut d_out_old).arg(&rows).arg(&blocks).arg(&stride);
                unsafe { args.launch(cfg_old) }.w()?;
            }
            candle_core::backend::BackendDevice::synchronize(cuda)?;
            let old_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let new_name = super::routed_q8_1_kernel(dt).unwrap();
            let f_new = cuda.get_or_load_func(new_name, &kernels::QUANTIZED)?;
            let cfg_new = LaunchConfig {
                grid_dim: (
                    rows.div_ceil(super::ROUTED_Q8_1_ROWS_PER_BLOCK) as u32,
                    n_mats as u32,
                    1,
                ),
                block_dim: ((super::ROUTED_Q8_1_WARPS_PER_BLOCK * 32) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let x_stride_blocks = if stride == 0 { 0 } else { cols / 32 };
            for _ in 0..warmups {
                let mut q8_mut = q8_buf.slice_mut(0..);
                super::quantize_q8_1_rows(cuda, &xv, &mut q8_mut, cols, n_x_rows)?;
                let q8_v = q8_buf.slice(0..);
                let mut args = f_new.builder();
                args.arg(&pairs)
                    .arg(&q8_v)
                    .arg(&mut d_out_new)
                    .arg(&rows)
                    .arg(&blocks)
                    .arg(&x_stride_blocks);
                unsafe { args.launch(cfg_new) }.w()?;
            }
            candle_core::backend::BackendDevice::synchronize(cuda)?;
            let t1 = Instant::now();
            for _ in 0..iters {
                let mut q8_mut = q8_buf.slice_mut(0..);
                super::quantize_q8_1_rows(cuda, &xv, &mut q8_mut, cols, n_x_rows)?;
                let q8_v = q8_buf.slice(0..);
                let mut args = f_new.builder();
                args.arg(&pairs)
                    .arg(&q8_v)
                    .arg(&mut d_out_new)
                    .arg(&rows)
                    .arg(&blocks)
                    .arg(&x_stride_blocks);
                unsafe { args.launch(cfg_new) }.w()?;
            }
            candle_core::backend::BackendDevice::synchronize(cuda)?;
            let new_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            drop(guards);

            let o = cuda.clone_dtoh(&d_out_old)?;
            let n = cuda.clone_dtoh(&d_out_new)?;
            let ref_norm = o.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            let err_norm = o.iter().zip(&n).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
            let rel_err = err_norm / ref_norm;
            eprintln!(
                "{label} ({rows}x{cols} x{n_mats}): f32={old_us:.1}us q8_1={new_us:.1}us speedup={:.2}x rel_err={rel_err:.5}",
                old_us / new_us
            );
        }
        Ok(())
    }

    #[test]
    fn routed_q8_1_batch_matches_reference_all_dtypes() -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        use candle_core::quantized::{GgmlDType, QStorage, QTensor};
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let dtypes = [
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q8_0,
        ];
        // Test all counts 1, 2, 3, 4 in one grouped launch (total 10 outputs).
        let (rows, cols, n_tokens) = (130usize, 512usize, 6usize);
        let x_data: Vec<f32> = (0..n_tokens * cols)
            .map(|i| ((i as f32) * 0.137 + 0.3).sin() * 1.5)
            .collect();
        let x_t = candle_core::Tensor::from_vec(x_data.clone(), (n_tokens, cols), &dev)?;
        let mut q8_buf = unsafe {
            cuda.alloc::<u32>(n_tokens * (cols / 32) * super::Q8_1_WORDS_PER_BLOCK)?
        };
        {
            let (xs, xl) = x_t.storage_and_layout();
            let xv = super::view(&xs, xl)?;
            let mut q8_mut = q8_buf.slice_mut(0..);
            super::quantize_q8_1_rows(cuda, &xv, &mut q8_mut, cols, n_tokens)?;
        }
        let q8_v = q8_buf.slice(0..);
        let x_stride_blocks = cols / 32;
        let groups: [&[usize]; 4] = [&[0], &[1, 3], &[0, 2, 5], &[1, 2, 4, 5]];
        let n_outs: usize = groups.iter().map(|g| g.len()).sum();

        for dt in dtypes {
            let mut q_storages = Vec::with_capacity(groups.len());
            let mut ref_out = vec![0f32; n_outs * rows];
            let mut tasks = Vec::with_capacity(groups.len());
            let mut out_cursor = 0usize;
            for toks in groups {
                let w_cpu = candle_core::Tensor::randn(
                    0f32,
                    0.05f32,
                    (rows, cols),
                    &candle_core::Device::Cpu,
                )?;
                let qt = QTensor::quantize(&w_cpu, dt)?;
                let w_deq = qt.dequantize(&candle_core::Device::Cpu)?.to_vec2::<f32>()?;
                for &tok in toks {
                    let x_row = &x_data[tok * cols..(tok + 1) * cols];
                    for r in 0..rows {
                        let mut acc = 0.0f32;
                        for c in 0..cols {
                            acc += w_deq[r][c] * x_row[c];
                        }
                        ref_out[out_cursor * rows + r] = acc;
                    }
                    out_cursor += 1;
                }
                q_storages.push(QStorage::from_data_transfer(qt.data()?, &dev, dt)?);
            }
            let mut guards = Vec::with_capacity(groups.len());
            let mut out_cursor = 0usize;
            for (g_idx, toks) in groups.iter().enumerate() {
                let (ptr, guard) = q_storages[g_idx].device_ptr_with_guard(&stream)?;
                guards.push(guard);
                let mut task = super::RoutedBatchTask {
                    weight: ptr as u64,
                    in_idx: [0; super::ROUTED_BATCH_MAX_TOKENS],
                    out_idx: [0; super::ROUTED_BATCH_MAX_TOKENS],
                    count: toks.len() as u32,
                    _pad: 0,
                };
                for (j, &tok) in toks.iter().enumerate() {
                    task.in_idx[j] = tok as u32;
                    task.out_idx[j] = out_cursor as u32;
                    out_cursor += 1;
                }
                tasks.push(task);
            }
            let task_bytes = super::tasks_as_bytes(&tasks);
            let mut d_tasks = unsafe { cuda.alloc::<u8>(task_bytes.len())? };
            cuda.memcpy_htod(task_bytes, &mut d_tasks)?;
            let tasks_v = d_tasks.slice(0..task_bytes.len());
            let mut d_out = unsafe { cuda.alloc::<f32>(n_outs * rows)? };
            let blocks = cols / dt.block_size();
            let kernel = super::routed_q8_1_batch_kernel(dt).unwrap();
            let func = cuda.get_or_load_func(kernel, &kernels::QUANTIZED)?;
            let cfg = LaunchConfig {
                grid_dim: (
                    rows.div_ceil(super::ROUTED_BATCH_ROWS_PER_BLOCK) as u32,
                    tasks.len() as u32,
                    1,
                ),
                block_dim: ((super::ROUTED_BATCH_WARPS_PER_BLOCK * 32) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args = func.builder();
            args.arg(&tasks_v)
                .arg(&q8_v)
                .arg(&mut d_out)
                .arg(&rows)
                .arg(&blocks)
                .arg(&x_stride_blocks);
            unsafe { args.launch(cfg) }.w()?;
            let got = cuda.clone_dtoh(&d_out)?;
            drop(guards);

            let ref_norm = ref_out.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            let err_norm = got
                .iter()
                .zip(&ref_out)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            let rel_err = err_norm / ref_norm;
            assert!(
                rel_err < 2e-2,
                "dt={dt:?}: batched Q8_1 rel_err={rel_err} >= 2e-2"
            );
        }
        Ok(())
    }

    #[test]
    fn routed_table_lookup_sets_hit_and_miss_flags() -> candle_core::Result<()> {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        let Ok(dev) = candle_core::Device::new_cuda(0) else {
            return Ok(());
        };
        let cuda = dev.as_cuda_device()?;
        // 4 experts: experts 1 and 3 resident, 0 and 2 absent.
        let table_host: Vec<u64> = vec![
            0, 0, 0, // expert 0: miss
            11, 12, 13, // expert 1: hit
            0, 0, 0, // expert 2: miss
            31, 32, 33, // expert 3: hit
        ];
        let mut d_table = cuda.alloc_zeros::<u64>(table_host.len())?;
        cuda.memcpy_htod(&table_host, &mut d_table)?;
        let mut d_gu = cuda.alloc_zeros::<u64>(6)?;
        let mut d_down = cuda.alloc_zeros::<u64>(3)?;
        let mut d_miss = cuda.alloc_zeros::<u32>(1)?;
        let func = cuda.get_or_load_func("routed_table_lookup", &kernels::QUANTIZED)?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_experts = 4u32;
        let k = 3u32;

        // Case 1: all hit (with duplicate route [3, 1, 3]).
        let mut d_topk = cuda.alloc_zeros::<u32>(3)?;
        cuda.memcpy_htod(&[3u32, 1, 3], &mut d_topk)?;
        {
            let mut args = func.builder();
            args.arg(&d_table)
                .arg(&d_topk)
                .arg(&mut d_gu)
                .arg(&mut d_down)
                .arg(&mut d_miss)
                .arg(&n_experts)
                .arg(&k);
            unsafe { args.launch(cfg) }.w()?;
        }
        assert_eq!(cuda.clone_dtoh(&d_miss)?, vec![0]);
        assert_eq!(cuda.clone_dtoh(&d_gu)?, vec![31, 32, 11, 12, 31, 32]);
        assert_eq!(cuda.clone_dtoh(&d_down)?, vec![33, 13, 33]);

        // Case 2: one miss ([3, 2, 1]).
        cuda.memcpy_htod(&[3u32, 2, 1], &mut d_topk)?;
        {
            let mut args = func.builder();
            args.arg(&d_table)
                .arg(&d_topk)
                .arg(&mut d_gu)
                .arg(&mut d_down)
                .arg(&mut d_miss)
                .arg(&n_experts)
                .arg(&k);
            unsafe { args.launch(cfg) }.w()?;
        }
        assert_eq!(cuda.clone_dtoh(&d_miss)?, vec![1]);

        // Case 3: out-of-bounds expert id ([1, 99, 3]).
        cuda.memcpy_htod(&[1u32, 99, 3], &mut d_topk)?;
        {
            let mut args = func.builder();
            args.arg(&d_table)
                .arg(&d_topk)
                .arg(&mut d_gu)
                .arg(&mut d_down)
                .arg(&mut d_miss)
                .arg(&n_experts)
                .arg(&k);
            unsafe { args.launch(cfg) }.w()?;
        }
        assert_eq!(cuda.clone_dtoh(&d_miss)?, vec![1]);
        Ok(())
    }
}
