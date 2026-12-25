//! CUDA fast path for GGUF matmul with BF16/F32 activations.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::cuda::{QCudaStorage, MATRIX_ROW_PADDING};
use super::GgmlDType;
use crate::cuda_backend::DeviceId;
use crate::{backend::BackendStorage, CudaDevice, CudaStorage, DType, Result, Shape};

use cudarc::driver::{CudaSlice, DevicePtr};

const Q8_1_BLOCK_SIZE: usize = 32;
const Q8_1_TYPE_SIZE: usize = 36; // 2 halves (4 bytes) + QK8_1 int8 = 4 + 32 = 36

#[inline]
fn pad(p: usize, q: usize) -> usize {
    p.div_ceil(q) * q
}

/// Quant types supported by the fast MMVQ kernels.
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

/// Whether `qstorage` can run through the fast MMVQ kernels (respects `FORCE_DMMV`).
pub fn supports_qstorage(qstorage: &QCudaStorage) -> bool {
    !super::cuda::FORCE_DMMV.load(std::sync::atomic::Ordering::Relaxed)
        && supports(qstorage.dtype())
}

const MMVQ_MAX_BATCH: usize = 8;

// ---------------------------------------------------------------------------
// Per-(device, stream) Q8_1 scratch workspace (grows-only, retains retired
// slices so pointers captured into CUDA Graphs stay valid across growth and
// concurrent streams never overwrite each other's quantized activations).
// ---------------------------------------------------------------------------

struct WorkspaceSlot {
    slice: CudaSlice<u8>,
    cap: usize,
    retired: Vec<CudaSlice<u8>>,
}

type WorkspaceKey = (DeviceId, usize);
type WorkspaceMap = HashMap<WorkspaceKey, WorkspaceSlot>;

static WORKSPACE: OnceLock<Mutex<WorkspaceMap>> = OnceLock::new();

/// Returns a device pointer to the scratch workspace for `dev`'s currently
/// active stream (respecting `CUDA_GRAPH_CAPTURE_OVERRIDE`), growing it if
/// needed while retaining any previous buffer so captured CUDA Graphs never
/// hold dangling pointers. The returned `MutexGuard` must be held alive until
/// the kernels using this pointer have been launched.
fn workspace_ensure(
    dev: &CudaDevice,
    bytes: usize,
) -> Result<(u64, std::sync::MutexGuard<'static, WorkspaceMap>)> {
    let map = WORKSPACE.get_or_init(|| Mutex::new(HashMap::new()));
    let stream_key = dev.cuda_stream().cu_stream() as usize;
    let key = (dev.id(), stream_key);
    let mut guard = map.lock().unwrap();
    let slot = match guard.entry(key) {
        std::collections::hash_map::Entry::Occupied(entry) => {
            let slot = entry.into_mut();
            if slot.cap < bytes {
                let new_slice = unsafe { dev.alloc::<u8>(bytes)? };
                let old_slice = std::mem::replace(&mut slot.slice, new_slice);
                slot.retired.push(old_slice);
                slot.cap = bytes;
            }
            slot
        }
        std::collections::hash_map::Entry::Vacant(entry) => {
            let slice = unsafe { dev.alloc::<u8>(bytes)? };
            entry.insert(WorkspaceSlot {
                slice,
                cap: bytes,
                retired: Vec::new(),
            })
        }
    };
    let ptr = slot.slice.device_ptr(slot.slice.stream()).0;
    Ok((ptr, guard))
}

/// Drops the cached Q8_1 scratch workspace (and any retired allocations)
/// for `(dev.id(), stream)`. Callers must synchronize all streams that may
/// still reference buffers from this workspace and destroy any CUDA Graphs
/// captured against it first.
pub fn release_stream_workspace(dev: &CudaDevice, stream: &cudarc::driver::CudaStream) {
    if let Some(map) = WORKSPACE.get() {
        let key = (dev.id(), stream.cu_stream() as usize);
        if let Ok(mut guard) = map.lock() {
            guard.remove(&key);
        }
    }
}

/// Drops all cached Q8_1 scratch workspaces for `dev_id`. Called automatically
/// when the last `CudaDevice` clone drops.
pub(crate) fn release_device_workspaces(dev_id: DeviceId) {
    if let Some(map) = WORKSPACE.get() {
        if let Ok(mut guard) = map.lock() {
            guard.retain(|&(id, _), _| id != dev_id);
        }
    }
}

// ---------------------------------------------------------------------------
// Launcher dispatch by weight dtype and output dtype.
// ---------------------------------------------------------------------------

type PlainLauncher = unsafe extern "C" fn(
    vx: *const std::ffi::c_void,
    vy: *const std::ffi::c_void,
    dst: *mut std::ffi::c_void,
    ncols_x: i32,
    nrows_x: i32,
    stride_col_y: i32,
    stride_col_dst: i32,
    b_size: i32,
    stream: *mut std::ffi::c_void,
);

fn plain_launcher_bf16(dtype: GgmlDType) -> Option<PlainLauncher> {
    use candle_kernels::ffi;
    let f: PlainLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmvq_gguf_q4_0_bf16_plain,
        GgmlDType::Q4_1 => ffi::launch_mmvq_gguf_q4_1_bf16_plain,
        GgmlDType::Q5_0 => ffi::launch_mmvq_gguf_q5_0_bf16_plain,
        GgmlDType::Q5_1 => ffi::launch_mmvq_gguf_q5_1_bf16_plain,
        GgmlDType::Q8_0 => ffi::launch_mmvq_gguf_q8_0_bf16_plain,
        GgmlDType::Q2K => ffi::launch_mmvq_gguf_q2_k_bf16_plain,
        GgmlDType::Q3K => ffi::launch_mmvq_gguf_q3_k_bf16_plain,
        GgmlDType::Q4K => ffi::launch_mmvq_gguf_q4_k_bf16_plain,
        GgmlDType::Q5K => ffi::launch_mmvq_gguf_q5_k_bf16_plain,
        GgmlDType::Q6K => ffi::launch_mmvq_gguf_q6_k_bf16_plain,
        _ => return None,
    };
    Some(f)
}

fn plain_launcher_f16(dtype: GgmlDType) -> Option<PlainLauncher> {
    use candle_kernels::ffi;
    let f: PlainLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmvq_gguf_q4_0_f16_plain,
        GgmlDType::Q4_1 => ffi::launch_mmvq_gguf_q4_1_f16_plain,
        GgmlDType::Q5_0 => ffi::launch_mmvq_gguf_q5_0_f16_plain,
        GgmlDType::Q5_1 => ffi::launch_mmvq_gguf_q5_1_f16_plain,
        GgmlDType::Q8_0 => ffi::launch_mmvq_gguf_q8_0_f16_plain,
        GgmlDType::Q2K => ffi::launch_mmvq_gguf_q2_k_f16_plain,
        GgmlDType::Q3K => ffi::launch_mmvq_gguf_q3_k_f16_plain,
        GgmlDType::Q4K => ffi::launch_mmvq_gguf_q4_k_f16_plain,
        GgmlDType::Q5K => ffi::launch_mmvq_gguf_q5_k_f16_plain,
        GgmlDType::Q6K => ffi::launch_mmvq_gguf_q6_k_f16_plain,
        _ => return None,
    };
    Some(f)
}

fn plain_launcher_f32(dtype: GgmlDType) -> Option<PlainLauncher> {
    use candle_kernels::ffi;
    let f: PlainLauncher = match dtype {
        GgmlDType::Q4_0 => ffi::launch_mmvq_gguf_q4_0_f32_plain,
        GgmlDType::Q4_1 => ffi::launch_mmvq_gguf_q4_1_f32_plain,
        GgmlDType::Q5_0 => ffi::launch_mmvq_gguf_q5_0_f32_plain,
        GgmlDType::Q5_1 => ffi::launch_mmvq_gguf_q5_1_f32_plain,
        GgmlDType::Q8_0 => ffi::launch_mmvq_gguf_q8_0_f32_plain,
        GgmlDType::Q2K => ffi::launch_mmvq_gguf_q2_k_f32_plain,
        GgmlDType::Q3K => ffi::launch_mmvq_gguf_q3_k_f32_plain,
        GgmlDType::Q4K => ffi::launch_mmvq_gguf_q4_k_f32_plain,
        GgmlDType::Q5K => ffi::launch_mmvq_gguf_q5_k_f32_plain,
        GgmlDType::Q6K => ffi::launch_mmvq_gguf_q6_k_f32_plain,
        _ => return None,
    };
    Some(f)
}

type Fused2Launcher = unsafe extern "C" fn(
    vx0: *const std::ffi::c_void,
    vx1: *const std::ffi::c_void,
    vy: *const std::ffi::c_void,
    dst0: *mut std::ffi::c_void,
    dst1: *mut std::ffi::c_void,
    ncols_x: i32,
    nrows_0: i32,
    nrows_1: i32,
    stride_col_y: i32,
    stride_col_dst0: i32,
    stride_col_dst1: i32,
    b_size: i32,
    stream: *mut std::ffi::c_void,
);

type Fused3Launcher = unsafe extern "C" fn(
    vx0: *const std::ffi::c_void,
    vx1: *const std::ffi::c_void,
    vx2: *const std::ffi::c_void,
    vy: *const std::ffi::c_void,
    dst0: *mut std::ffi::c_void,
    dst1: *mut std::ffi::c_void,
    dst2: *mut std::ffi::c_void,
    ncols_x: i32,
    nrows_0: i32,
    nrows_1: i32,
    nrows_2: i32,
    stride_col_y: i32,
    stride_col_dst0: i32,
    stride_col_dst1: i32,
    stride_col_dst2: i32,
    b_size: i32,
    stream: *mut std::ffi::c_void,
);

fn fused2_launcher(w_dtype: GgmlDType, input_dtype: DType) -> Option<Fused2Launcher> {
    use candle_kernels::ffi;
    let f: Fused2Launcher = match (input_dtype, w_dtype) {
        (DType::BF16, GgmlDType::Q4_0) => ffi::launch_mmvq_gguf_q4_0_bf16_fused2,
        (DType::BF16, GgmlDType::Q4_1) => ffi::launch_mmvq_gguf_q4_1_bf16_fused2,
        (DType::BF16, GgmlDType::Q5_0) => ffi::launch_mmvq_gguf_q5_0_bf16_fused2,
        (DType::BF16, GgmlDType::Q5_1) => ffi::launch_mmvq_gguf_q5_1_bf16_fused2,
        (DType::BF16, GgmlDType::Q8_0) => ffi::launch_mmvq_gguf_q8_0_bf16_fused2,
        (DType::BF16, GgmlDType::Q2K) => ffi::launch_mmvq_gguf_q2_k_bf16_fused2,
        (DType::BF16, GgmlDType::Q3K) => ffi::launch_mmvq_gguf_q3_k_bf16_fused2,
        (DType::BF16, GgmlDType::Q4K) => ffi::launch_mmvq_gguf_q4_k_bf16_fused2,
        (DType::BF16, GgmlDType::Q5K) => ffi::launch_mmvq_gguf_q5_k_bf16_fused2,
        (DType::BF16, GgmlDType::Q6K) => ffi::launch_mmvq_gguf_q6_k_bf16_fused2,
        (DType::F16, GgmlDType::Q4_0) => ffi::launch_mmvq_gguf_q4_0_f16_fused2,
        (DType::F16, GgmlDType::Q4_1) => ffi::launch_mmvq_gguf_q4_1_f16_fused2,
        (DType::F16, GgmlDType::Q5_0) => ffi::launch_mmvq_gguf_q5_0_f16_fused2,
        (DType::F16, GgmlDType::Q5_1) => ffi::launch_mmvq_gguf_q5_1_f16_fused2,
        (DType::F16, GgmlDType::Q8_0) => ffi::launch_mmvq_gguf_q8_0_f16_fused2,
        (DType::F16, GgmlDType::Q2K) => ffi::launch_mmvq_gguf_q2_k_f16_fused2,
        (DType::F16, GgmlDType::Q3K) => ffi::launch_mmvq_gguf_q3_k_f16_fused2,
        (DType::F16, GgmlDType::Q4K) => ffi::launch_mmvq_gguf_q4_k_f16_fused2,
        (DType::F16, GgmlDType::Q5K) => ffi::launch_mmvq_gguf_q5_k_f16_fused2,
        (DType::F16, GgmlDType::Q6K) => ffi::launch_mmvq_gguf_q6_k_f16_fused2,
        (DType::F32, GgmlDType::Q4_0) => ffi::launch_mmvq_gguf_q4_0_f32_fused2,
        (DType::F32, GgmlDType::Q4_1) => ffi::launch_mmvq_gguf_q4_1_f32_fused2,
        (DType::F32, GgmlDType::Q5_0) => ffi::launch_mmvq_gguf_q5_0_f32_fused2,
        (DType::F32, GgmlDType::Q5_1) => ffi::launch_mmvq_gguf_q5_1_f32_fused2,
        (DType::F32, GgmlDType::Q8_0) => ffi::launch_mmvq_gguf_q8_0_f32_fused2,
        (DType::F32, GgmlDType::Q2K) => ffi::launch_mmvq_gguf_q2_k_f32_fused2,
        (DType::F32, GgmlDType::Q3K) => ffi::launch_mmvq_gguf_q3_k_f32_fused2,
        (DType::F32, GgmlDType::Q4K) => ffi::launch_mmvq_gguf_q4_k_f32_fused2,
        (DType::F32, GgmlDType::Q5K) => ffi::launch_mmvq_gguf_q5_k_f32_fused2,
        (DType::F32, GgmlDType::Q6K) => ffi::launch_mmvq_gguf_q6_k_f32_fused2,
        _ => return None,
    };
    Some(f)
}

fn fused3_launcher(w_dtype: GgmlDType, input_dtype: DType) -> Option<Fused3Launcher> {
    use candle_kernels::ffi;
    let f: Fused3Launcher = match (input_dtype, w_dtype) {
        (DType::BF16, GgmlDType::Q4_0) => ffi::launch_mmvq_gguf_q4_0_bf16_fused3,
        (DType::BF16, GgmlDType::Q4_1) => ffi::launch_mmvq_gguf_q4_1_bf16_fused3,
        (DType::BF16, GgmlDType::Q5_0) => ffi::launch_mmvq_gguf_q5_0_bf16_fused3,
        (DType::BF16, GgmlDType::Q5_1) => ffi::launch_mmvq_gguf_q5_1_bf16_fused3,
        (DType::BF16, GgmlDType::Q8_0) => ffi::launch_mmvq_gguf_q8_0_bf16_fused3,
        (DType::BF16, GgmlDType::Q2K) => ffi::launch_mmvq_gguf_q2_k_bf16_fused3,
        (DType::BF16, GgmlDType::Q3K) => ffi::launch_mmvq_gguf_q3_k_bf16_fused3,
        (DType::BF16, GgmlDType::Q4K) => ffi::launch_mmvq_gguf_q4_k_bf16_fused3,
        (DType::BF16, GgmlDType::Q5K) => ffi::launch_mmvq_gguf_q5_k_bf16_fused3,
        (DType::BF16, GgmlDType::Q6K) => ffi::launch_mmvq_gguf_q6_k_bf16_fused3,
        (DType::F16, GgmlDType::Q4_0) => ffi::launch_mmvq_gguf_q4_0_f16_fused3,
        (DType::F16, GgmlDType::Q4_1) => ffi::launch_mmvq_gguf_q4_1_f16_fused3,
        (DType::F16, GgmlDType::Q5_0) => ffi::launch_mmvq_gguf_q5_0_f16_fused3,
        (DType::F16, GgmlDType::Q5_1) => ffi::launch_mmvq_gguf_q5_1_f16_fused3,
        (DType::F16, GgmlDType::Q8_0) => ffi::launch_mmvq_gguf_q8_0_f16_fused3,
        (DType::F16, GgmlDType::Q2K) => ffi::launch_mmvq_gguf_q2_k_f16_fused3,
        (DType::F16, GgmlDType::Q3K) => ffi::launch_mmvq_gguf_q3_k_f16_fused3,
        (DType::F16, GgmlDType::Q4K) => ffi::launch_mmvq_gguf_q4_k_f16_fused3,
        (DType::F16, GgmlDType::Q5K) => ffi::launch_mmvq_gguf_q5_k_f16_fused3,
        (DType::F16, GgmlDType::Q6K) => ffi::launch_mmvq_gguf_q6_k_f16_fused3,
        (DType::F32, GgmlDType::Q4_0) => ffi::launch_mmvq_gguf_q4_0_f32_fused3,
        (DType::F32, GgmlDType::Q4_1) => ffi::launch_mmvq_gguf_q4_1_f32_fused3,
        (DType::F32, GgmlDType::Q5_0) => ffi::launch_mmvq_gguf_q5_0_f32_fused3,
        (DType::F32, GgmlDType::Q5_1) => ffi::launch_mmvq_gguf_q5_1_f32_fused3,
        (DType::F32, GgmlDType::Q8_0) => ffi::launch_mmvq_gguf_q8_0_f32_fused3,
        (DType::F32, GgmlDType::Q2K) => ffi::launch_mmvq_gguf_q2_k_f32_fused3,
        (DType::F32, GgmlDType::Q3K) => ffi::launch_mmvq_gguf_q3_k_f32_fused3,
        (DType::F32, GgmlDType::Q4K) => ffi::launch_mmvq_gguf_q4_k_f32_fused3,
        (DType::F32, GgmlDType::Q5K) => ffi::launch_mmvq_gguf_q5_k_f32_fused3,
        (DType::F32, GgmlDType::Q6K) => ffi::launch_mmvq_gguf_q6_k_f32_fused3,
        _ => return None,
    };
    Some(f)
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Caller-scoped `Q8_1`-quantized input buffer held in the per-device MMVQ
/// workspace.  Holding this value keeps the workspace mutex locked so sibling
/// projections sharing the same normed activation (Q/K/V, gate/up) can call
/// [`Self::fwd`] on the exact same stream without re-quantizing or racing with
/// another thread.
///
/// Drop this value before calling any unrelated tensor op that might re-enter
/// `fast_mmvq::try_fwd` (which also locks the per-device workspace).
pub struct PreQuantizedQ8_1<'a> {
    dev: &'a CudaDevice,
    scratch_ptr: u64,
    _workspace_guard: std::sync::MutexGuard<'static, WorkspaceMap>,
    input_dtype: DType,
    b_size: usize,
    k: usize,
    k_padded: usize,
    out_dims: [usize; 3],
    out_rank: u8,
    stream: std::sync::Arc<cudarc::driver::CudaStream>,
    stream_ptr: *mut std::ffi::c_void,
}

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
    if b_size == 0 || b_size > MMVQ_MAX_BATCH || k == 0 {
        return None;
    }
    let (o1, o2) = rhs_l.contiguous_offsets()?;
    Some((input_dtype, b_size, k, o1, o2, out_dims, out_rank))
}

unsafe fn launch_quantize_q8_1(
    input_dtype: DType,
    rhs: &CudaStorage,
    o1: usize,
    o2: usize,
    scratch_ptr: *mut std::ffi::c_void,
    k: usize,
    k_padded: usize,
    b_size: usize,
    stream: &cudarc::driver::CudaStream,
    stream_ptr: *mut std::ffi::c_void,
) -> Result<()> {
    use candle_kernels::ffi;
    match input_dtype {
        DType::BF16 => {
            let rhs_slice = rhs.as_cuda_slice::<half::bf16>()?.slice(o1..o2);
            let rhs_ptr = rhs_slice.device_ptr(stream).0 as *const std::ffi::c_void;
            ffi::launch_mmvq_gguf_quantize_q8_1_bf16(
                rhs_ptr,
                scratch_ptr,
                k as i32,
                k_padded as i32,
                b_size as i32,
                stream_ptr,
            );
        }
        DType::F16 => {
            let rhs_slice = rhs.as_cuda_slice::<half::f16>()?.slice(o1..o2);
            let rhs_ptr = rhs_slice.device_ptr(stream).0 as *const std::ffi::c_void;
            ffi::launch_mmvq_gguf_quantize_q8_1_f16(
                rhs_ptr,
                scratch_ptr,
                k as i32,
                k_padded as i32,
                b_size as i32,
                stream_ptr,
            );
        }
        DType::F32 => {
            let rhs_slice = rhs.as_cuda_slice::<f32>()?.slice(o1..o2);
            let rhs_ptr = rhs_slice.device_ptr(stream).0 as *const std::ffi::c_void;
            ffi::launch_mmvq_gguf_quantize_q8_1_f32(
                rhs_ptr,
                scratch_ptr,
                k as i32,
                k_padded as i32,
                b_size as i32,
                stream_ptr,
            );
        }
        _ => unreachable!("checked input_dtype"),
    }
    Ok(())
}

fn launch_plain_mmvq(
    dev: &CudaDevice,
    qstorage: &QCudaStorage,
    self_shape: &Shape,
    input_dtype: DType,
    scratch_ptr: u64,
    k: usize,
    k_padded: usize,
    b_size: usize,
    out_dims: [usize; 3],
    out_rank: u8,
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
    let weight_ptr = qstorage.device_ptr()? as *const std::ffi::c_void;
    let scratch_ptr = scratch_ptr as *const std::ffi::c_void;
    let stride_col_y = (k_padded / Q8_1_BLOCK_SIZE) as i32;
    let stride_col_dst = nrows as i32;

    let out_shape: Shape = if out_rank == 3 {
        Shape::from((out_dims[0], out_dims[1], nrows))
    } else {
        Shape::from((out_dims[0], nrows))
    };

    let out_storage = match input_dtype {
        DType::BF16 => {
            let out = unsafe { dev.alloc::<half::bf16>(nrows * b_size)? };
            let out_ptr = out.device_ptr(stream).0 as *mut std::ffi::c_void;
            let launcher = plain_launcher_bf16(w_dtype).unwrap();
            unsafe {
                launcher(
                    weight_ptr,
                    scratch_ptr,
                    out_ptr,
                    k as i32,
                    nrows as i32,
                    stride_col_y,
                    stride_col_dst,
                    b_size as i32,
                    stream_ptr,
                );
            }
            CudaStorage::wrap_cuda_slice(out, dev.clone())
        }
        DType::F16 => {
            let out = unsafe { dev.alloc::<half::f16>(nrows * b_size)? };
            let out_ptr = out.device_ptr(stream).0 as *mut std::ffi::c_void;
            let launcher = plain_launcher_f16(w_dtype).unwrap();
            unsafe {
                launcher(
                    weight_ptr,
                    scratch_ptr,
                    out_ptr,
                    k as i32,
                    nrows as i32,
                    stride_col_y,
                    stride_col_dst,
                    b_size as i32,
                    stream_ptr,
                );
            }
            CudaStorage::wrap_cuda_slice(out, dev.clone())
        }
        DType::F32 => {
            let out = unsafe { dev.alloc::<f32>(nrows * b_size)? };
            let out_ptr = out.device_ptr(stream).0 as *mut std::ffi::c_void;
            let launcher = plain_launcher_f32(w_dtype).unwrap();
            unsafe {
                launcher(
                    weight_ptr,
                    scratch_ptr,
                    out_ptr,
                    k as i32,
                    nrows as i32,
                    stride_col_y,
                    stride_col_dst,
                    b_size as i32,
                    stream_ptr,
                );
            }
            CudaStorage::wrap_cuda_slice(out, dev.clone())
        }
        _ => return Ok(None),
    };
    Ok(Some((out_storage, out_shape)))
}

/// Quantize `rhs` once into `dev`'s MMVQ `Q8_1` scratch workspace on the
/// currently active stream (respecting `CUDA_GRAPH_CAPTURE_OVERRIDE`).
/// Returns `Ok(None)` when `rhs` is ineligible or `FORCE_DMMV` is enabled.
pub fn quantize_input_q8_1<'a>(
    dev: &'a CudaDevice,
    rhs: &CudaStorage,
    rhs_l: &crate::Layout,
) -> Result<Option<PreQuantizedQ8_1<'a>>> {
    if super::cuda::FORCE_DMMV.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(None);
    }
    let Some((input_dtype, b_size, k, o1, o2, out_dims, out_rank)) = check_rhs_layout(rhs, rhs_l)
    else {
        return Ok(None);
    };
    let stream = dev.cuda_stream();
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = pad(k, MATRIX_ROW_PADDING);
    let num_blocks_per_row = k_padded / Q8_1_BLOCK_SIZE;
    let scratch_bytes = b_size * num_blocks_per_row * Q8_1_TYPE_SIZE;
    let (scratch_ptr, workspace_guard) = workspace_ensure(dev, scratch_bytes)?;
    unsafe {
        launch_quantize_q8_1(
            input_dtype,
            rhs,
            o1,
            o2,
            scratch_ptr as *mut std::ffi::c_void,
            k,
            k_padded,
            b_size,
            &stream,
            stream_ptr,
        )?;
    }
    Ok(Some(PreQuantizedQ8_1 {
        dev,
        scratch_ptr,
        _workspace_guard: workspace_guard,
        input_dtype,
        b_size,
        k,
        k_padded,
        out_dims,
        out_rank,
        stream,
        stream_ptr,
    }))
}

impl PreQuantizedQ8_1<'_> {
    /// Multiply `qstorage` against the already-quantized `Q8_1` activation on
    /// the same device and stream used by [`quantize_input_q8_1`].
    pub fn fwd(
        &self,
        qstorage: &QCudaStorage,
        self_shape: &Shape,
    ) -> Result<Option<(CudaStorage, Shape)>> {
        if !supports_qstorage(qstorage) {
            return Ok(None);
        }
        if self.dev.id() != qstorage.device().id() {
            return Ok(None);
        }
        let current_stream = self.dev.cuda_stream().cu_stream() as *mut std::ffi::c_void;
        if current_stream != self.stream_ptr {
            crate::bail!("PreQuantizedQ8_1::fwd called on a different CUDA stream than quantize");
        }
        launch_plain_mmvq(
            self.dev,
            qstorage,
            self_shape,
            self.input_dtype,
            self.scratch_ptr,
            self.k,
            self.k_padded,
            self.b_size,
            self.out_dims,
            self.out_rank,
            &self.stream,
            self.stream_ptr,
        )
    }

    #[inline]
    fn out_shape(&self, nrows: usize) -> Shape {
        if self.out_rank == 3 {
            Shape::from((self.out_dims[0], self.out_dims[1], nrows))
        } else {
            Shape::from((self.out_dims[0], nrows))
        }
    }

    /// Multiply two sibling quantized weights of the same [`GgmlDType`] against
    /// the already-quantized `Q8_1` activation in a single fused kernel launch.
    /// Returns `Ok(None)` when dtypes differ, are unsupported, or shapes/devices
    /// do not match so callers can fall back to [`Self::fwd`].
    pub fn fwd_fused2(
        &self,
        q0: &QCudaStorage,
        s0: &Shape,
        q1: &QCudaStorage,
        s1: &Shape,
    ) -> Result<Option<[(CudaStorage, Shape); 2]>> {
        let w_dtype = q0.dtype();
        if q1.dtype() != w_dtype || !supports_qstorage(q0) || !supports_qstorage(q1) {
            return Ok(None);
        }
        if self.dev.id() != q0.device().id() || self.dev.id() != q1.device().id() {
            return Ok(None);
        }
        let current_stream = self.dev.cuda_stream().cu_stream() as *mut std::ffi::c_void;
        if current_stream != self.stream_ptr {
            crate::bail!(
                "PreQuantizedQ8_1::fwd_fused2 called on a different CUDA stream than quantize"
            );
        }
        let (nrows0, ncols0) = s0.dims2()?;
        let (nrows1, ncols1) = s1.dims2()?;
        if ncols0 != self.k || ncols1 != self.k || nrows0 == 0 || nrows1 == 0 {
            return Ok(None);
        }
        let Some(launcher) = fused2_launcher(w_dtype, self.input_dtype) else {
            return Ok(None);
        };
        let vx0 = q0.device_ptr()? as *const std::ffi::c_void;
        let vx1 = q1.device_ptr()? as *const std::ffi::c_void;
        let vy = self.scratch_ptr as *const std::ffi::c_void;
        let stride_col_y = (self.k_padded / Q8_1_BLOCK_SIZE) as i32;

        macro_rules! launch_typed {
            ($t:ty) => {{
                let out0 = unsafe { self.dev.alloc::<$t>(nrows0 * self.b_size)? };
                let out1 = unsafe { self.dev.alloc::<$t>(nrows1 * self.b_size)? };
                let dst0 = out0.device_ptr(&self.stream).0 as *mut std::ffi::c_void;
                let dst1 = out1.device_ptr(&self.stream).0 as *mut std::ffi::c_void;
                unsafe {
                    launcher(
                        vx0,
                        vx1,
                        vy,
                        dst0,
                        dst1,
                        self.k as i32,
                        nrows0 as i32,
                        nrows1 as i32,
                        stride_col_y,
                        nrows0 as i32,
                        nrows1 as i32,
                        self.b_size as i32,
                        self.stream_ptr,
                    );
                }
                [
                    (
                        CudaStorage::wrap_cuda_slice(out0, self.dev.clone()),
                        self.out_shape(nrows0),
                    ),
                    (
                        CudaStorage::wrap_cuda_slice(out1, self.dev.clone()),
                        self.out_shape(nrows1),
                    ),
                ]
            }};
        }

        let res = match self.input_dtype {
            DType::BF16 => launch_typed!(half::bf16),
            DType::F16 => launch_typed!(half::f16),
            DType::F32 => launch_typed!(f32),
            _ => return Ok(None),
        };
        Ok(Some(res))
    }

    /// Multiply three sibling quantized weights of the same [`GgmlDType`]
    /// against the already-quantized `Q8_1` activation in a single fused kernel
    /// launch. Returns `Ok(None)` when dtypes differ, are unsupported, or
    /// shapes/devices do not match so callers can fall back to `fwd_fused2` / `fwd`.
    #[allow(clippy::too_many_arguments)]
    pub fn fwd_fused3(
        &self,
        q0: &QCudaStorage,
        s0: &Shape,
        q1: &QCudaStorage,
        s1: &Shape,
        q2: &QCudaStorage,
        s2: &Shape,
    ) -> Result<Option<[(CudaStorage, Shape); 3]>> {
        let w_dtype = q0.dtype();
        if q1.dtype() != w_dtype
            || q2.dtype() != w_dtype
            || !supports_qstorage(q0)
            || !supports_qstorage(q1)
            || !supports_qstorage(q2)
        {
            return Ok(None);
        }
        if self.dev.id() != q0.device().id()
            || self.dev.id() != q1.device().id()
            || self.dev.id() != q2.device().id()
        {
            return Ok(None);
        }
        let current_stream = self.dev.cuda_stream().cu_stream() as *mut std::ffi::c_void;
        if current_stream != self.stream_ptr {
            crate::bail!(
                "PreQuantizedQ8_1::fwd_fused3 called on a different CUDA stream than quantize"
            );
        }
        let (nrows0, ncols0) = s0.dims2()?;
        let (nrows1, ncols1) = s1.dims2()?;
        let (nrows2, ncols2) = s2.dims2()?;
        if ncols0 != self.k
            || ncols1 != self.k
            || ncols2 != self.k
            || nrows0 == 0
            || nrows1 == 0
            || nrows2 == 0
        {
            return Ok(None);
        }
        let Some(launcher) = fused3_launcher(w_dtype, self.input_dtype) else {
            return Ok(None);
        };
        let vx0 = q0.device_ptr()? as *const std::ffi::c_void;
        let vx1 = q1.device_ptr()? as *const std::ffi::c_void;
        let vx2 = q2.device_ptr()? as *const std::ffi::c_void;
        let vy = self.scratch_ptr as *const std::ffi::c_void;
        let stride_col_y = (self.k_padded / Q8_1_BLOCK_SIZE) as i32;

        macro_rules! launch_typed {
            ($t:ty) => {{
                let out0 = unsafe { self.dev.alloc::<$t>(nrows0 * self.b_size)? };
                let out1 = unsafe { self.dev.alloc::<$t>(nrows1 * self.b_size)? };
                let out2 = unsafe { self.dev.alloc::<$t>(nrows2 * self.b_size)? };
                let dst0 = out0.device_ptr(&self.stream).0 as *mut std::ffi::c_void;
                let dst1 = out1.device_ptr(&self.stream).0 as *mut std::ffi::c_void;
                let dst2 = out2.device_ptr(&self.stream).0 as *mut std::ffi::c_void;
                unsafe {
                    launcher(
                        vx0,
                        vx1,
                        vx2,
                        vy,
                        dst0,
                        dst1,
                        dst2,
                        self.k as i32,
                        nrows0 as i32,
                        nrows1 as i32,
                        nrows2 as i32,
                        stride_col_y,
                        nrows0 as i32,
                        nrows1 as i32,
                        nrows2 as i32,
                        self.b_size as i32,
                        self.stream_ptr,
                    );
                }
                [
                    (
                        CudaStorage::wrap_cuda_slice(out0, self.dev.clone()),
                        self.out_shape(nrows0),
                    ),
                    (
                        CudaStorage::wrap_cuda_slice(out1, self.dev.clone()),
                        self.out_shape(nrows1),
                    ),
                    (
                        CudaStorage::wrap_cuda_slice(out2, self.dev.clone()),
                        self.out_shape(nrows2),
                    ),
                ]
            }};
        }

        let res = match self.input_dtype {
            DType::BF16 => launch_typed!(half::bf16),
            DType::F16 => launch_typed!(half::f16),
            DType::F32 => launch_typed!(f32),
            _ => return Ok(None),
        };
        Ok(Some(res))
    }
}

/// Try the fast MMVQ path. Returns `Ok(None)` when the fast path is not applicable:
/// - unsupported quant dtype
/// - batch too large
/// - non-BF16/F16/F32 input
pub fn try_fwd(
    qstorage: &QCudaStorage,
    self_shape: &Shape,
    rhs: &CudaStorage,
    rhs_l: &crate::Layout,
) -> Result<Option<(CudaStorage, Shape)>> {
    if !supports(qstorage.dtype()) {
        return Ok(None);
    }
    let Some((input_dtype, b_size, k, o1, o2, out_dims, out_rank)) = check_rhs_layout(rhs, rhs_l)
    else {
        return Ok(None);
    };
    let (_, ncols) = self_shape.dims2()?;
    if ncols != k {
        return Ok(None);
    }
    let dev = qstorage.device();
    let stream = dev.cuda_stream();
    let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
    let k_padded = pad(k, MATRIX_ROW_PADDING);
    let num_blocks_per_row = k_padded / Q8_1_BLOCK_SIZE;
    let scratch_bytes = b_size * num_blocks_per_row * Q8_1_TYPE_SIZE;

    let (scratch_ptr, _workspace_guard) = workspace_ensure(dev, scratch_bytes)?;
    unsafe {
        launch_quantize_q8_1(
            input_dtype,
            rhs,
            o1,
            o2,
            scratch_ptr as *mut std::ffi::c_void,
            k,
            k_padded,
            b_size,
            &stream,
            stream_ptr,
        )?;
    }
    launch_plain_mmvq(
        dev,
        qstorage,
        self_shape,
        input_dtype,
        scratch_ptr,
        k,
        k_padded,
        b_size,
        out_dims,
        out_rank,
        &stream,
        stream_ptr,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::k_quants::{BlockQ4K, BlockQ6K};
    use crate::quantized::QStorage;
    use crate::{Device, Tensor};

    #[test]
    fn prequantized_q8_1_matches_try_fwd_bitwise() -> Result<()> {
        use crate::quantized::k_quants::GgmlType;

        let Ok(dev_enum) = Device::new_cuda(0) else {
            return Ok(());
        };
        let dev = dev_enum.as_cuda_device()?;
        let k = 256usize;
        let n1 = 16usize;
        let n2 = 32usize;
        let w1_f32: Vec<f32> = (0..n1 * k)
            .map(|i| ((i as f32) * 0.071 + 0.3).sin() * 0.4)
            .collect();
        let w2_f32: Vec<f32> = (0..n2 * k)
            .map(|i| ((i as f32) * 0.053 - 0.2).cos() * 0.35)
            .collect();
        let mut b1_blocks: Vec<BlockQ4K> = (0..(n1 * k / 256))
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        let mut b2_blocks: Vec<BlockQ6K> = (0..(n2 * k / 256))
            .map(|_| unsafe { std::mem::zeroed() })
            .collect();
        BlockQ4K::from_float(&w1_f32, &mut b1_blocks);
        BlockQ6K::from_float(&w2_f32, &mut b2_blocks);
        let QStorage::Cuda(w1) = super::super::cuda::load_quantized(dev, &b1_blocks)? else {
            unreachable!()
        };
        let QStorage::Cuda(w2) = super::super::cuda::load_quantized(dev, &b2_blocks)? else {
            unreachable!()
        };
        let s1 = Shape::from((n1, k));
        let s2 = Shape::from((n2, k));

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for batch in [1usize, 3] {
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
                let (ref1, rs1) = try_fwd(&w1, &s1, xc, xl)?.expect("try_fwd w1");
                let (ref2, rs2) = try_fwd(&w2, &s2, xc, xl)?.expect("try_fwd w2");

                let preq = quantize_input_q8_1(dev, xc, xl)?.expect("quantize_input_q8_1");
                let (got1, gs1) = preq.fwd(&w1, &s1)?.expect("preq.fwd w1");
                let (got2, gs2) = preq.fwd(&w2, &s2)?.expect("preq.fwd w2");
                drop(preq);

                assert_eq!(gs1, rs1);
                assert_eq!(gs2, rs2);
                let ref1_t = Tensor::from_storage(
                    crate::Storage::Cuda(ref1),
                    rs1,
                    crate::op::BackpropOp::none(),
                    false,
                )
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
                let got1_t = Tensor::from_storage(
                    crate::Storage::Cuda(got1),
                    gs1,
                    crate::op::BackpropOp::none(),
                    false,
                )
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
                assert!(
                    ref1_t.iter().any(|v| v.abs() > 1e-3),
                    "expected non-zero w1 output for {dtype:?} batch={batch}"
                );
                assert_eq!(ref1_t, got1_t, "w1 mismatch for {dtype:?} batch={batch}");
                let ref2_t = Tensor::from_storage(
                    crate::Storage::Cuda(ref2),
                    rs2,
                    crate::op::BackpropOp::none(),
                    false,
                )
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
                let got2_t = Tensor::from_storage(
                    crate::Storage::Cuda(got2),
                    gs2,
                    crate::op::BackpropOp::none(),
                    false,
                )
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
                assert!(
                    ref2_t.iter().any(|v| v.abs() > 1e-3),
                    "expected non-zero w2 output for {dtype:?} batch={batch}"
                );
                assert_eq!(ref2_t, got2_t, "w2 mismatch for {dtype:?} batch={batch}");
            }
        }
        Ok(())
    }

    #[test]
    fn fused2_and_fused3_match_try_fwd_bitwise() -> Result<()> {
        use crate::quantized::k_quants::GgmlType;

        let Ok(dev_enum) = Device::new_cuda(0) else {
            return Ok(());
        };
        let dev = dev_enum.as_cuda_device()?;
        let k = 256usize;
        let mk_q4k = |nrows: usize, seed: f32| -> Result<QCudaStorage> {
            let wf: Vec<f32> = (0..nrows * k)
                .map(|i| ((i as f32) * 0.061 + seed).sin() * 0.4)
                .collect();
            let mut blks: Vec<BlockQ4K> = (0..(nrows * k / 256))
                .map(|_| unsafe { std::mem::zeroed() })
                .collect();
            BlockQ4K::from_float(&wf, &mut blks);
            let QStorage::Cuda(q) = super::super::cuda::load_quantized(dev, &blks)? else {
                unreachable!()
            };
            Ok(q)
        };
        let mk_q6k = |nrows: usize, seed: f32| -> Result<QCudaStorage> {
            let wf: Vec<f32> = (0..nrows * k)
                .map(|i| ((i as f32) * 0.047 + seed).cos() * 0.35)
                .collect();
            let mut blks: Vec<BlockQ6K> = (0..(nrows * k / 256))
                .map(|_| unsafe { std::mem::zeroed() })
                .collect();
            BlockQ6K::from_float(&wf, &mut blks);
            let QStorage::Cuda(q) = super::super::cuda::load_quantized(dev, &blks)? else {
                unreachable!()
            };
            Ok(q)
        };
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

        // Test both equal-row (Gate+Up), GQA unequal-row, and odd-row shapes.
        let cases = [
            (32usize, 32usize, 32usize),
            (64, 16, 16),
            (33, 17, 15),
        ];
        let q4_sets = cases
            .iter()
            .map(|&(n0, n1, n2)| {
                Ok((
                    (mk_q4k(n0, 0.1)?, Shape::from((n0, k))),
                    (mk_q4k(n1, 1.3)?, Shape::from((n1, k))),
                    (mk_q4k(n2, 2.7)?, Shape::from((n2, k))),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let q6_pair = (
            (mk_q6k(32, 0.4)?, Shape::from((32, k))),
            (mk_q6k(16, 1.9)?, Shape::from((16, k))),
        );

        for dtype in [DType::F32, DType::F16, DType::BF16] {
            for batch in [1usize, 2, 4, 5, 8] {
                let x_host: Vec<f32> = (0..batch * k)
                    .map(|i| ((i as f32) * 0.113).sin() * 0.8)
                    .collect();
                let x = Tensor::from_vec(x_host, (1, batch, k), &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_device(&dev_enum)?;
                let (xs, xl) = x.storage_and_layout();
                let crate::Storage::Cuda(xc) = &*xs else {
                    unreachable!()
                };

                for ((w0, s0), (w1, s1), (w2, s2)) in &q4_sets {
                    let (r0, rs0) = try_fwd(w0, s0, xc, xl)?.expect("ref0");
                    let (r1, rs1) = try_fwd(w1, s1, xc, xl)?.expect("ref1");
                    let (r2, rs2) = try_fwd(w2, s2, xc, xl)?.expect("ref2");
                    let r0v = to_host(r0, rs0.clone())?;
                    let r1v = to_host(r1, rs1.clone())?;
                    let r2v = to_host(r2, rs2.clone())?;

                    let preq = quantize_input_q8_1(dev, xc, xl)?.expect("preq");
                    // Mismatched dtype must fall back cleanly with None.
                    assert!(preq.fwd_fused2(w0, s0, &q6_pair.0 .0, &q6_pair.0 .1)?.is_none());
                    assert!(preq.fwd_fused3(w0, s0, w1, s1, &q6_pair.0 .0, &q6_pair.0 .1)?.is_none());

                    let [(g0, gs0), (g1, gs1)] = preq.fwd_fused2(w0, s0, w1, s1)?.expect("fused2");
                    let [(h0, hs0), (h1, hs1), (h2, hs2)] =
                        preq.fwd_fused3(w0, s0, w1, s1, w2, s2)?.expect("fused3");
                    drop(preq);

                    assert_eq!(gs0, rs0);
                    assert_eq!(gs1, rs1);
                    assert_eq!(hs0, rs0);
                    assert_eq!(hs1, rs1);
                    assert_eq!(hs2, rs2);
                    assert_eq!(r0v, to_host(g0, gs0)?, "fused2[0] {dtype:?} b={batch}");
                    assert_eq!(r1v, to_host(g1, gs1)?, "fused2[1] {dtype:?} b={batch}");
                    assert_eq!(r0v, to_host(h0, hs0)?, "fused3[0] {dtype:?} b={batch}");
                    assert_eq!(r1v, to_host(h1, hs1)?, "fused3[1] {dtype:?} b={batch}");
                    assert_eq!(r2v, to_host(h2, hs2)?, "fused3[2] {dtype:?} b={batch}");
                }

                // Also verify Q6K fused2.
                let (r0, rs0) = try_fwd(&q6_pair.0 .0, &q6_pair.0 .1, xc, xl)?.expect("q6 ref0");
                let (r1, rs1) = try_fwd(&q6_pair.1 .0, &q6_pair.1 .1, xc, xl)?.expect("q6 ref1");
                let preq = quantize_input_q8_1(dev, xc, xl)?.expect("preq q6");
                let [(g0, gs0), (g1, gs1)] = preq
                    .fwd_fused2(&q6_pair.0 .0, &q6_pair.0 .1, &q6_pair.1 .0, &q6_pair.1 .1)?
                    .expect("q6 fused2");
                drop(preq);
                assert_eq!(to_host(r0, rs0)?, to_host(g0, gs0)?, "q6 fused2[0] {dtype:?} b={batch}");
                assert_eq!(to_host(r1, rs1)?, to_host(g1, gs1)?, "q6 fused2[1] {dtype:?} b={batch}");
            }
        }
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
        drop(workspace_ensure(dev, 256)?);

        let private_stream = main_stream
            .context()
            .new_stream()
            .map_err(crate::Error::wrap)?;
        let private_key = (dev.id(), private_stream.cu_stream() as usize);
        let blas = CudaDevice::new_cublas_for_stream(private_stream.clone())
            .map_err(crate::Error::wrap)?;
        {
            let _guard = dev.push_capture_stream(private_stream.clone(), blas);
            drop(workspace_ensure(dev, 256)?);
        }
        private_stream.synchronize().map_err(crate::Error::wrap)?;

        {
            let guard = WORKSPACE.get().expect("workspace initialized").lock().unwrap();
            assert!(guard.contains_key(&main_key), "main stream entry missing");
            assert!(guard.contains_key(&private_key), "private stream entry missing");
        }

        release_stream_workspace(dev, &private_stream);

        {
            let guard = WORKSPACE.get().expect("workspace initialized").lock().unwrap();
            assert!(guard.contains_key(&main_key), "main stream entry must remain");
            assert!(
                !guard.contains_key(&private_key),
                "private stream entry must be removed"
            );
        }
        Ok(())
    }
}
