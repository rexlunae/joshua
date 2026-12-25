//! CUDA fast path for GGUF tiled matmul (prompt/prefill phase).
//! Handles batch > 8 (complement to fast_mmvq which handles batch 1-8).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::cuda::{QCudaStorage, MATRIX_ROW_PADDING};
use super::GgmlDType;
use crate::cuda_backend::DeviceId;
use crate::{backend::BackendStorage, CudaDevice, CudaStorage, DType, Result, Shape};

use cudarc::driver::{CudaSlice, DevicePtr};

const QK8_1: usize = 32;
const BLOCK_Q8_1_MMQ_SIZE: usize = 4 * QK8_1 + 4 * 4; // 128 qs + 16 scale bytes = 144
const MMQ_X_MAX: usize = 128;
const MMQ_Y_MAX: usize = 128;

#[inline]
fn pad(p: usize, q: usize) -> usize {
    p.div_ceil(q) * q
}

/// Quant types supported by MMQ kernels (same as MMVQ).
fn supports(dtype: GgmlDType) -> bool {
    matches!(
        dtype,
        GgmlDType::Q4_0
            | GgmlDType::Q4_1
            | GgmlDType::Q5_0
            | GgmlDType::Q5_1
            | GgmlDType::Q8_0
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
    )
}

/// Whether `qstorage` can run through the fast MMQ kernels (respects `FORCE_DMMV`).
pub fn supports_qstorage(qstorage: &QCudaStorage) -> bool {
    !super::cuda::FORCE_DMMV.load(std::sync::atomic::Ordering::Relaxed)
        && supports(qstorage.dtype())
}

/// qk (block quantization size) per dtype.
fn qk_for(dtype: GgmlDType) -> usize {
    match dtype {
        GgmlDType::Q4_0 | GgmlDType::Q4_1 | GgmlDType::Q5_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0 => {
            32
        }
        GgmlDType::Q2K | GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K => 256,
        _ => unreachable!(),
    }
}

/// `Q8_1_mmq` scale/sum layout required by a weight quantization type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DsLayout {
    D4,
    DS4,
    D2S6,
}

/// Returns the `Q8_1_mmq` scale layout required by `dtype`, or `None` if unsupported by MMQ.
pub fn ds_layout_for(dtype: GgmlDType) -> Option<DsLayout> {
    let layout = match dtype {
        GgmlDType::Q4_0 | GgmlDType::Q4_1 => DsLayout::DS4,
        GgmlDType::Q5_0 => DsLayout::D4,
        GgmlDType::Q5_1 => DsLayout::DS4,
        GgmlDType::Q8_0 => DsLayout::D4,
        GgmlDType::Q2K => DsLayout::D2S6,
        GgmlDType::Q3K => DsLayout::D4,
        GgmlDType::Q4K | GgmlDType::Q5K => DsLayout::DS4,
        GgmlDType::Q6K => DsLayout::D4,
        _ => return None,
    };
    Some(layout)
}

type QuantizeLauncher = unsafe extern "C" fn(
    x: *const std::ffi::c_void,
    ids: *const i32,
    vy: *mut std::ffi::c_void,
    type_x: i32,
    ne00: i64,
    s01: i64,
    s02: i64,
    s03: i64,
    ne0: i64,
    ne1: i64,
    ne2: i64,
    ne3: i64,
    stream: *mut std::ffi::c_void,
);

fn quantize_launcher(layout: DsLayout) -> QuantizeLauncher {
    use candle_kernels::ffi;
    match layout {
        DsLayout::D4 => ffi::launch_mmq_quantize_q8_1_D4,
        DsLayout::DS4 => ffi::launch_mmq_quantize_q8_1_DS4,
        DsLayout::D2S6 => ffi::launch_mmq_quantize_q8_1_D2S6,
    }
}

type MmqLauncher = unsafe extern "C" fn(
    tmp_fixup: *mut std::ffi::c_void,
    x: *const std::ffi::c_void,
    y: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
    ncols_x: i64,
    nrows_x: i64,
    ncols_y: i64,
    stride_row_x: i64,
    stride_col_dst: i64,
    cc: i32,
    nsm: i32,
    smpbo: i64,
    warp_size: i32,
    stream: *mut std::ffi::c_void,
);

fn mmq_launcher(dtype: GgmlDType) -> Option<MmqLauncher> {
    use candle_kernels::ffi;
    let f: MmqLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmq_gguf_q4_0,
        GgmlDType::Q4_1 => ffi::launch_mmq_gguf_q4_1,
        GgmlDType::Q5_0 => ffi::launch_mmq_gguf_q5_0,
        GgmlDType::Q5_1 => ffi::launch_mmq_gguf_q5_1,
        GgmlDType::Q8_0 => ffi::launch_mmq_gguf_q8_0,
        GgmlDType::Q2K => ffi::launch_mmq_gguf_q2_k,
        GgmlDType::Q3K => ffi::launch_mmq_gguf_q3_k,
        GgmlDType::Q4K => ffi::launch_mmq_gguf_q4_k,
        GgmlDType::Q5K => ffi::launch_mmq_gguf_q5_k,
        GgmlDType::Q6K => ffi::launch_mmq_gguf_q6_k,
        _ => return None,
    };
    Some(f)
}

// ---------------------------------------------------------------------------
// Per-(device, stream) workspaces (grows-only, retains retired slices so
// pointers captured into CUDA Graphs stay valid across growth and concurrent
// streams never overwrite each other's quantized activations or fixup tiles).
// Lock order when acquiring both: MMQ_WORKSPACE first, then FIXUP_WORKSPACE.
// ---------------------------------------------------------------------------

struct WorkspaceSlot {
    slice: CudaSlice<u8>,
    cap: usize,
    retired: Vec<CudaSlice<u8>>,
}

type WorkspaceKey = (DeviceId, usize);
type WorkspaceMap = HashMap<WorkspaceKey, WorkspaceSlot>;

static MMQ_WORKSPACE: OnceLock<Mutex<WorkspaceMap>> = OnceLock::new();
static FIXUP_WORKSPACE: OnceLock<Mutex<WorkspaceMap>> = OnceLock::new();

fn workspace_ensure(
    ws: &'static OnceLock<Mutex<WorkspaceMap>>,
    dev: &CudaDevice,
    bytes: usize,
) -> Result<(u64, std::sync::MutexGuard<'static, WorkspaceMap>)> {
    let map = ws.get_or_init(|| Mutex::new(HashMap::new()));
    let stream_key = dev.cuda_stream().cu_stream() as usize;
    let key = (dev.id(), stream_key);
    let mut guard = map.lock().unwrap();
    let needed = bytes.max(1);
    let slot = match guard.entry(key) {
        std::collections::hash_map::Entry::Occupied(entry) => {
            let slot = entry.into_mut();
            if slot.cap < needed {
                let new_slice = unsafe { dev.alloc::<u8>(needed)? };
                let old_slice = std::mem::replace(&mut slot.slice, new_slice);
                // Only retain replaced buffers when a CUDA Graph capture stream
                // may still reference the old pointer; on the ordinary model
                // stream, drop `old_slice` so variable-length prefill never
                // strands previous scratch allocations.
                if dev.is_capture_stream_active() {
                    slot.retired.push(old_slice);
                } else {
                    drop(old_slice);
                }
                slot.cap = needed;
            }
            slot
        }
        std::collections::hash_map::Entry::Vacant(entry) => {
            let slice = unsafe { dev.alloc::<u8>(needed)? };
            entry.insert(WorkspaceSlot {
                slice,
                cap: needed,
                retired: Vec::new(),
            })
        }
    };
    let ptr = slot.slice.device_ptr(slot.slice.stream()).0;
    Ok((ptr, guard))
}

/// Drops the cached `Q8_1_mmq` and stream-K fixup scratch workspaces (and any
/// retired allocations) for `(dev.id(), stream)`. Callers must synchronize all
/// streams that may still reference buffers from these workspaces and destroy
/// any CUDA Graphs captured against them first.
pub fn release_stream_workspace(dev: &CudaDevice, stream: &cudarc::driver::CudaStream) {
    let key = (dev.id(), stream.cu_stream() as usize);
    if let Some(map) = MMQ_WORKSPACE.get() {
        if let Ok(mut guard) = map.lock() {
            guard.remove(&key);
        }
    }
    if let Some(map) = FIXUP_WORKSPACE.get() {
        if let Ok(mut guard) = map.lock() {
            guard.remove(&key);
        }
    }
}

/// Drops all cached `Q8_1_mmq` and stream-K fixup scratch workspaces for
/// `dev_id`. Called automatically when the last `CudaDevice` clone drops.
pub(crate) fn release_device_workspaces(dev_id: DeviceId) {
    for ws in [&MMQ_WORKSPACE, &FIXUP_WORKSPACE] {
        if let Some(map) = ws.get() {
            if let Ok(mut guard) = map.lock() {
                guard.retain(|&(id, _), _| id != dev_id);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Per-device info cache (compute capability, SM count, etc.)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct DeviceInfo {
    cc: i32,
    nsm: i32,
    smpbo: i64,
    warp_size: i32,
}

static DEVICE_INFO: OnceLock<Mutex<HashMap<DeviceId, DeviceInfo>>> = OnceLock::new();

fn get_device_info(dev: &CudaDevice) -> DeviceInfo {
    use cudarc::driver::{result, sys};
    let map = DEVICE_INFO.get_or_init(|| Mutex::new(HashMap::new()));
    let key = dev.id();
    let mut guard = map.lock().unwrap();
    if let Some(info) = guard.get(&key) {
        return *info;
    }
    let cu_device = dev.cuda_stream().context().cu_device();
    let major = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )
    }
    .unwrap_or(8);
    let minor = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        )
    }
    .unwrap_or(0);
    let nsm = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )
    }
    .unwrap_or(1);
    let smpbo = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )
    }
    .unwrap_or(49152);
    let warp_size = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE,
        )
    }
    .unwrap_or(32);
    let info = DeviceInfo {
        cc: major * 100 + minor * 10,
        nsm,
        smpbo: smpbo as i64,
        warp_size,
    };
    guard.insert(key, info);
    info
}

// ---------------------------------------------------------------------------
// Internal helpers shared by try_fwd and PreQuantizedQ8_1Mmq
// ---------------------------------------------------------------------------

fn check_rhs_layout(
    rhs: &CudaStorage,
    rhs_l: &crate::Layout,
) -> Option<(DType, usize, usize, usize, usize, [usize; 3], u8)> {
    let input_dtype = rhs.dtype();
    if !matches!(input_dtype, DType::BF16 | DType::F16 | DType::F32) {
        return None;
    }
    let (b_size, k, out_dims, out_rank) = match rhs_l.shape().dims() {
        [b, m, k] => (b * m, *k, [*b, *m, 0], 3u8),
        [b, k] => (*b, *k, [*b, 0, 0], 2u8),
        _ => return None,
    };
    if b_size == 0 || k == 0 {
        return None;
    }
    let (o1, o2) = rhs_l.contiguous_offsets()?;
    Some((input_dtype, b_size, k, o1, o2, out_dims, out_rank))
}

#[inline]
fn k_padded_for(k: usize) -> usize {
    // Must be a multiple of MATRIX_ROW_PADDING and 4*QK8_1 (128) for block_q8_1_mmq.
    pad(pad(k, MATRIX_ROW_PADDING), 4 * QK8_1)
}

#[inline]
fn mmq_workspace_bytes(b_size: usize, k_padded: usize) -> usize {
    let blocks_per_row = k_padded / (4 * QK8_1);
    let workspace_main = b_size * blocks_per_row * BLOCK_Q8_1_MMQ_SIZE;
    // Extra padding for mmq_x_max (128 for MMA path)
    let workspace_extra = MMQ_X_MAX * BLOCK_Q8_1_MMQ_SIZE;
    workspace_main + workspace_extra
}

#[inline]
fn fixup_workspace_bytes(nsm: i32) -> usize {
    // Stream-K launches grid_sk = (nsm, 1, 1); each CTA can write one mmq_x * mmq_y tile.
    (nsm.max(1) as usize) * MMQ_X_MAX * MMQ_Y_MAX * std::mem::size_of::<f32>()
}

unsafe fn launch_quantize_mmq(
    input_dtype: DType,
    rhs: &CudaStorage,
    rhs_l: &crate::Layout,
    o1: usize,
    o2: usize,
    scratch_ptr: *mut std::ffi::c_void,
    ds_layout: DsLayout,
    k: usize,
    k_padded: usize,
    b_size: usize,
    stream: &cudarc::driver::CudaStream,
    stream_ptr: *mut std::ffi::c_void,
) -> Result<()> {
    // MMQ quantize expects f32 input. Convert if needed.
    let rhs_f32_storage: Option<CudaStorage> = if input_dtype != DType::F32 {
        let layout_for_cast =
            crate::Layout::contiguous_with_offset(rhs_l.shape(), rhs_l.start_offset());
        Some(rhs.to_dtype(&layout_for_cast, DType::F32)?)
    } else {
        None
    };

    let rhs_f32_ref = rhs_f32_storage.as_ref().unwrap_or(rhs);
    let rhs_f32_slice = rhs_f32_ref.as_cuda_slice::<f32>()?;
    let rhs_f32_slice = if rhs_f32_storage.is_some() {
        rhs_f32_slice.slice(..b_size * k)
    } else {
        rhs_f32_slice.slice(o1..o2)
    };
    let rhs_ptr = rhs_f32_slice.device_ptr(stream).0 as *const std::ffi::c_void;

    let quantize = quantize_launcher(ds_layout);
    quantize(
        rhs_ptr,
        std::ptr::null(),
        scratch_ptr,
        0,
        k as i64,
        k as i64,
        0,
        0,
        k_padded as i64,
        b_size as i64,
        1,
        1,
        stream_ptr,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn launch_mmq(
    dev: &CudaDevice,
    qstorage: &QCudaStorage,
    self_shape: &Shape,
    input_dtype: DType,
    scratch_ptr: u64,
    fixup_ptr: u64,
    k: usize,
    b_size: usize,
    out_dims: [usize; 3],
    out_rank: u8,
    di: DeviceInfo,
    stream: &cudarc::driver::CudaStream,
    stream_ptr: *mut std::ffi::c_void,
) -> Result<Option<(CudaStorage, Shape)>> {
    let w_dtype = qstorage.dtype();
    if !supports(w_dtype) {
        return Ok(None);
    }
    let (nrows, ncols) = self_shape.dims2()?;
    if ncols != k {
        return Ok(None);
    }
    let qk = qk_for(w_dtype);
    if k % qk != 0 {
        return Ok(None);
    }

    let weight_ptr = qstorage.device_ptr()? as *const std::ffi::c_void;
    let stride_row_x = (k / qk) as i64;
    let stride_col_dst = nrows as i64;

    let out = unsafe { dev.alloc::<f32>(nrows * b_size)? };
    let out_ptr = out.device_ptr(stream).0 as *mut std::ffi::c_void;

    unsafe {
        let launcher = mmq_launcher(w_dtype).expect("supports() checked");
        launcher(
            fixup_ptr as *mut std::ffi::c_void,
            weight_ptr,
            scratch_ptr as *const std::ffi::c_void,
            out_ptr,
            k as i64,
            nrows as i64,
            b_size as i64,
            stride_row_x,
            stride_col_dst,
            di.cc,
            di.nsm,
            di.smpbo,
            di.warp_size,
            stream_ptr,
        );
    }

    let out_shape: Shape = if out_rank == 3 {
        Shape::from((out_dims[0], out_dims[1], nrows))
    } else {
        Shape::from((out_dims[0], nrows))
    };
    let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());

    if input_dtype == DType::F32 {
        Ok(Some((out_storage, out_shape)))
    } else {
        let out_layout = crate::Layout::contiguous(out_shape.clone());
        let cast_storage = out_storage.to_dtype(&out_layout, input_dtype)?;
        Ok(Some((cast_storage, out_shape)))
    }
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Caller-scoped `Q8_1_mmq`-quantized input buffer held in the per-(device,
/// stream) MMQ workspace. Holding this value keeps the MMQ and fixup workspace
/// mutexes locked so sibling prefill projections sharing the same normed
/// activation and [`DsLayout`] (Q/K/V, gate/up) can call [`Self::fwd`] on the
/// exact same stream without re-quantizing or racing with another thread.
///
/// Drop this value before calling any unrelated tensor op that might re-enter
/// `fast_mmq::try_fwd` (which also locks the same workspace mutexes).
pub struct PreQuantizedQ8_1Mmq<'a> {
    dev: &'a CudaDevice,
    scratch_ptr: u64,
    fixup_ptr: u64,
    _workspace_guard: std::sync::MutexGuard<'static, WorkspaceMap>,
    _fixup_guard: std::sync::MutexGuard<'static, WorkspaceMap>,
    ds_layout: DsLayout,
    input_dtype: DType,
    b_size: usize,
    k: usize,
    out_dims: [usize; 3],
    out_rank: u8,
    di: DeviceInfo,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
    stream_ptr: *mut std::ffi::c_void,
}

/// Quantize `rhs` once into `dev`'s MMQ `Q8_1_mmq` scratch workspace for
/// `ds_layout` on the currently active stream (respecting
/// `CUDA_GRAPH_CAPTURE_OVERRIDE`).
/// Returns `Ok(None)` when `rhs` is ineligible or `FORCE_DMMV` is enabled.
pub fn quantize_input_q8_1_mmq<'a>(
    dev: &'a CudaDevice,
    rhs: &CudaStorage,
    rhs_l: &crate::Layout,
    ds_layout: DsLayout,
) -> Result<Option<PreQuantizedQ8_1Mmq<'a>>> {
    if super::cuda::FORCE_DMMV.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(None);
    }
    let Some((input_dtype, b_size, k, o1, o2, out_dims, out_rank)) = check_rhs_layout(rhs, rhs_l)
    else {
        return Ok(None);
    };
    let stream = dev.cuda_stream();
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = k_padded_for(k);
    let di = get_device_info(dev);

    let (scratch_ptr, workspace_guard) =
        workspace_ensure(&MMQ_WORKSPACE, dev, mmq_workspace_bytes(b_size, k_padded))?;
    let (fixup_ptr, fixup_guard) =
        workspace_ensure(&FIXUP_WORKSPACE, dev, fixup_workspace_bytes(di.nsm))?;

    unsafe {
        launch_quantize_mmq(
            input_dtype,
            rhs,
            rhs_l,
            o1,
            o2,
            scratch_ptr as *mut std::ffi::c_void,
            ds_layout,
            k,
            k_padded,
            b_size,
            &stream,
            stream_ptr,
        )?;
    }

    Ok(Some(PreQuantizedQ8_1Mmq {
        dev,
        scratch_ptr,
        fixup_ptr,
        _workspace_guard: workspace_guard,
        _fixup_guard: fixup_guard,
        ds_layout,
        input_dtype,
        b_size,
        k,
        out_dims,
        out_rank,
        di,
        stream,
        stream_ptr,
    }))
}

impl PreQuantizedQ8_1Mmq<'_> {
    /// The `Q8_1_mmq` scale layout currently materialized in this workspace buffer.
    #[inline]
    pub fn ds_layout(&self) -> DsLayout {
        self.ds_layout
    }

    /// Multiply `qstorage` against the already-quantized `Q8_1_mmq` activation
    /// on the same device and stream used by [`quantize_input_q8_1_mmq`].
    /// Returns `Ok(None)` if `qstorage` is unsupported, requires a different
    /// [`DsLayout`], lives on another device, or has an incompatible shape.
    pub fn fwd(
        &self,
        qstorage: &QCudaStorage,
        self_shape: &Shape,
    ) -> Result<Option<(CudaStorage, Shape)>> {
        if !supports_qstorage(qstorage) {
            return Ok(None);
        }
        if ds_layout_for(qstorage.dtype()) != Some(self.ds_layout) {
            return Ok(None);
        }
        if self.dev.id() != qstorage.device().id() {
            return Ok(None);
        }
        let current_stream = self.dev.cuda_stream().cu_stream() as *mut std::ffi::c_void;
        if current_stream != self.stream_ptr {
            crate::bail!("PreQuantizedQ8_1Mmq::fwd called on a different CUDA stream than quantize");
        }
        launch_mmq(
            self.dev,
            qstorage,
            self_shape,
            self.input_dtype,
            self.scratch_ptr,
            self.fixup_ptr,
            self.k,
            self.b_size,
            self.out_dims,
            self.out_rank,
            self.di,
            &self.stream,
            self.stream_ptr,
        )
    }
}

/// Try the fast MMQ path. Returns `Ok(None)` when the fast path is not applicable:
/// - unsupported quant dtype
/// - batch size 0
/// - non-BF16/F16/F32 input
/// - non-contiguous input
pub fn try_fwd(
    qstorage: &QCudaStorage,
    self_shape: &Shape,
    rhs: &CudaStorage,
    rhs_l: &crate::Layout,
) -> Result<Option<(CudaStorage, Shape)>> {
    let w_dtype = qstorage.dtype();
    let Some(ds_layout) = ds_layout_for(w_dtype) else {
        return Ok(None);
    };
    let Some((input_dtype, b_size, k, o1, o2, out_dims, out_rank)) = check_rhs_layout(rhs, rhs_l)
    else {
        return Ok(None);
    };
    let (_, ncols) = self_shape.dims2()?;
    if ncols != k || k % qk_for(w_dtype) != 0 {
        return Ok(None);
    }

    let dev = qstorage.device();
    let stream = dev.cuda_stream();
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = k_padded_for(k);
    let di = get_device_info(dev);

    let (scratch_ptr, _workspace_guard) =
        workspace_ensure(&MMQ_WORKSPACE, dev, mmq_workspace_bytes(b_size, k_padded))?;
    let (fixup_ptr, _fixup_guard) =
        workspace_ensure(&FIXUP_WORKSPACE, dev, fixup_workspace_bytes(di.nsm))?;

    unsafe {
        launch_quantize_mmq(
            input_dtype,
            rhs,
            rhs_l,
            o1,
            o2,
            scratch_ptr as *mut std::ffi::c_void,
            ds_layout,
            k,
            k_padded,
            b_size,
            &stream,
            stream_ptr,
        )?;
    }

    launch_mmq(
        dev,
        qstorage,
        self_shape,
        input_dtype,
        scratch_ptr,
        fixup_ptr,
        k,
        b_size,
        out_dims,
        out_rank,
        di,
        &stream,
        stream_ptr,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::k_quants::{BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0, GgmlType};
    use crate::quantized::QStorage;
    use crate::{Device, Tensor};

    #[test]
    fn prequantized_q8_1_mmq_matches_try_fwd_bitwise() -> Result<()> {
        let Ok(dev_enum) = Device::new_cuda(0) else {
            return Ok(());
        };
        let dev = dev_enum.as_cuda_device()?;
        let k = 256usize;
        let n1 = 128usize;
        let n2 = 64usize;
        let w1_f32: Vec<f32> = (0..n1 * k)
            .map(|i| ((i as f32) * 0.071 + 0.3).sin() * 0.4)
            .collect();
        let w2_f32: Vec<f32> = (0..n2 * k)
            .map(|i| ((i as f32) * 0.053 - 0.2).cos() * 0.35)
            .collect();

        let mut b_q4k: Vec<BlockQ4K> = (0..(n1 * k / 256))
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut b_q5k: Vec<BlockQ5K> = (0..(n2 * k / 256))
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut b_q8_0: Vec<BlockQ8_0> = (0..(n1 * k / 32))
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut b_q6k: Vec<BlockQ6K> = (0..(n2 * k / 256))
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        BlockQ4K::from_float(&w1_f32, &mut b_q4k);
        BlockQ5K::from_float(&w2_f32, &mut b_q5k);
        BlockQ8_0::from_float(&w1_f32, &mut b_q8_0);
        BlockQ6K::from_float(&w2_f32, &mut b_q6k);

        let QStorage::Cuda(w_q4k) = super::super::cuda::load_quantized(dev, &b_q4k)? else {
            unreachable!()
        };
        let QStorage::Cuda(w_q5k) = super::super::cuda::load_quantized(dev, &b_q5k)? else {
            unreachable!()
        };
        let QStorage::Cuda(w_q8_0) = super::super::cuda::load_quantized(dev, &b_q8_0)? else {
            unreachable!()
        };
        let QStorage::Cuda(w_q6k) = super::super::cuda::load_quantized(dev, &b_q6k)? else {
            unreachable!()
        };
        let s1 = Shape::from((n1, k));
        let s2 = Shape::from((n2, k));

        let to_host = |st: CudaStorage, sh: Shape| -> Result<Vec<f32>> {
            Tensor::from_storage(
                crate::Storage::Cuda(st),
                sh,
                crate::op::BackpropOp::none(),
                false,
            )
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()
        };

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for batch in [16usize, 33] {
                let x_host: Vec<f32> = (0..batch * k)
                    .map(|i| ((i as f32) * 0.137).sin() * 0.8)
                    .collect();
                let x = Tensor::from_vec(x_host, (1, batch, k), &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_device(&dev_enum)?;
                let (xs, xl) = x.storage_and_layout();
                let crate::Storage::Cuda(xc) = &*xs else {
                    unreachable!()
                };

                // DS4 group: Q4K + Q5K
                let (r1, rs1) = try_fwd(&w_q4k, &s1, xc, xl)?.expect("try_fwd q4k");
                let (r2, rs2) = try_fwd(&w_q5k, &s2, xc, xl)?.expect("try_fwd q5k");
                let preq = quantize_input_q8_1_mmq(dev, xc, xl, DsLayout::DS4)?
                    .expect("quantize DS4");
                assert!(preq.fwd(&w_q6k, &s2)?.is_none(), "mismatched layout must return None");
                let (g1, gs1) = preq.fwd(&w_q4k, &s1)?.expect("preq q4k");
                let (g2, gs2) = preq.fwd(&w_q5k, &s2)?.expect("preq q5k");
                drop(preq);
                assert_eq!(gs1, rs1);
                assert_eq!(gs2, rs2);
                let r1_v = to_host(r1, rs1)?;
                let g1_v = to_host(g1, gs1)?;
                let r2_v = to_host(r2, rs2)?;
                let g2_v = to_host(g2, gs2)?;
                assert!(r1_v.iter().any(|v| v.abs() > 1e-3));
                assert!(r2_v.iter().any(|v| v.abs() > 1e-3));
                assert_eq!(r1_v, g1_v, "q4k mismatch for {dtype:?} batch={batch}");
                assert_eq!(r2_v, g2_v, "q5k mismatch for {dtype:?} batch={batch}");

                // D4 group: Q8_0 + Q6K
                let (r3, rs3) = try_fwd(&w_q8_0, &s1, xc, xl)?.expect("try_fwd q8_0");
                let (r4, rs4) = try_fwd(&w_q6k, &s2, xc, xl)?.expect("try_fwd q6k");
                let preq = quantize_input_q8_1_mmq(dev, xc, xl, DsLayout::D4)?
                    .expect("quantize D4");
                let (g3, gs3) = preq.fwd(&w_q8_0, &s1)?.expect("preq q8_0");
                let (g4, gs4) = preq.fwd(&w_q6k, &s2)?.expect("preq q6k");
                drop(preq);
                assert_eq!(gs3, rs3);
                assert_eq!(gs4, rs4);
                let r3_v = to_host(r3, rs3)?;
                let g3_v = to_host(g3, gs3)?;
                let r4_v = to_host(r4, rs4)?;
                let g4_v = to_host(g4, gs4)?;
                assert!(r3_v.iter().any(|v| v.abs() > 1e-3));
                assert!(r4_v.iter().any(|v| v.abs() > 1e-3));
                assert_eq!(r3_v, g3_v, "q8_0 mismatch for {dtype:?} batch={batch}");
                assert_eq!(r4_v, g4_v, "q6k mismatch for {dtype:?} batch={batch}");
            }
        }
        Ok(())
    }

    #[test]
    fn mmq_quantize_zero_block_produces_finite_zeros() -> Result<()> {
        let Ok(dev_enum) = Device::new_cuda(0) else {
            return Ok(());
        };
        let dev = dev_enum.as_cuda_device()?;
        let k = 256usize;
        let n = 64usize;
        let batch = 16usize;
        let w_f32: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let mut b_q4k: Vec<BlockQ4K> = (0..(n * k / 256))
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        BlockQ4K::from_float(&w_f32, &mut b_q4k);
        let QStorage::Cuda(w) = super::super::cuda::load_quantized(dev, &b_q4k)? else {
            unreachable!()
        };
        let x = Tensor::zeros((batch, k), DType::F32, &dev_enum)?;
        let (xs, xl) = x.storage_and_layout();
        let crate::Storage::Cuda(xc) = &*xs else {
            unreachable!()
        };
        let (out, sh) = try_fwd(&w, &Shape::from((n, k)), xc, xl)?.expect("try_fwd zeros");
        let vals = Tensor::from_storage(
            crate::Storage::Cuda(out),
            sh,
            crate::op::BackpropOp::none(),
            false,
        )
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()?;
        assert!(vals.iter().all(|v| v.is_finite() && *v == 0.0));
        Ok(())
    }

    #[test]
    fn release_stream_workspace_removes_only_target_stream() -> Result<()> {
        let Ok(dev_enum) = Device::new_cuda(0) else {
            return Ok(());
        };
        let dev = dev_enum.as_cuda_device()?;
        let main_stream = dev.cuda_stream();
        let main_key = (dev.id(), main_stream.cu_stream() as usize);
        drop(workspace_ensure(&MMQ_WORKSPACE, dev, 256)?);
        drop(workspace_ensure(&FIXUP_WORKSPACE, dev, 256)?);

        let private_stream = main_stream
            .context()
            .new_stream()
            .map_err(crate::Error::wrap)?;
        let private_key = (dev.id(), private_stream.cu_stream() as usize);
        let blas = CudaDevice::new_cublas_for_stream(private_stream.clone())
            .map_err(crate::Error::wrap)?;
        {
            let _guard = dev.push_capture_stream(private_stream.clone(), blas);
            drop(workspace_ensure(&MMQ_WORKSPACE, dev, 256)?);
            drop(workspace_ensure(&FIXUP_WORKSPACE, dev, 256)?);
        }
        private_stream.synchronize().map_err(crate::Error::wrap)?;

        for ws in [&MMQ_WORKSPACE, &FIXUP_WORKSPACE] {
            let guard = ws.get().expect("workspace initialized").lock().unwrap();
            assert!(guard.contains_key(&main_key), "main stream entry missing");
            assert!(guard.contains_key(&private_key), "private stream entry missing");
        }

        release_stream_workspace(dev, &private_stream);

        for ws in [&MMQ_WORKSPACE, &FIXUP_WORKSPACE] {
            let guard = ws.get().expect("workspace initialized").lock().unwrap();
            assert!(guard.contains_key(&main_key), "main stream entry must remain");
            assert!(
                !guard.contains_key(&private_key),
                "private stream entry must be removed"
            );
        }
        Ok(())
    }

    #[test]
    fn default_stream_growth_drops_old_and_device_drop_releases_workspaces() -> Result<()> {
        let Ok(dev_enum) = Device::new_cuda(0) else {
            return Ok(());
        };
        let dev = dev_enum.as_cuda_device()?;
        let dev_id = dev.id();
        let main_key = (dev_id, dev.cuda_stream().cu_stream() as usize);

        // Growing on the non-capture default stream must NOT accumulate retired buffers.
        drop(workspace_ensure(&MMQ_WORKSPACE, dev, 256)?);
        drop(workspace_ensure(&MMQ_WORKSPACE, dev, 4096)?);
        drop(workspace_ensure(&FIXUP_WORKSPACE, dev, 256)?);
        {
            let guard = MMQ_WORKSPACE.get().unwrap().lock().unwrap();
            let slot = guard.get(&main_key).expect("mmq slot present");
            assert!(slot.cap >= 4096);
            assert!(
                slot.retired.is_empty(),
                "non-capture growth must not retain retired buffers"
            );
        }

        // Dropping the last clone of `CudaDevice` must remove all entries for `dev_id`.
        drop(dev_enum);
        for ws in [&MMQ_WORKSPACE, &FIXUP_WORKSPACE] {
            if let Some(map) = ws.get() {
                let guard = map.lock().unwrap();
                assert!(
                    !guard.keys().any(|&(id, _)| id == dev_id),
                    "workspaces for dropped DeviceId must be removed"
                );
            }
        }
        Ok(())
    }
}
