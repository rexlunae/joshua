use crate::backend::{BackendDevice, BackendStorage};
use crate::{CpuStorage, CpuStorageRef, DType, Layout, Result, Shape};
pub use candle_kernels as kernels;
pub use cudarc;
use cudarc::driver::CudaFunction;
use float8::F8E4M3;
use half::{bf16, f16};
use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock, Weak};

use super::{CudaError, CudaStorage, CudaStorageSlice, WrapErr};

/// Unique identifier for cuda devices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(usize);

impl DeviceId {
    fn new() -> Self {
        // https://users.rust-lang.org/t/idiomatic-rust-way-to-generate-unique-id/33805
        use std::sync::atomic;
        static COUNTER: atomic::AtomicUsize = atomic::AtomicUsize::new(1);
        Self(COUNTER.fetch_add(1, atomic::Ordering::Relaxed))
    }
}

struct CudaRng(Option<cudarc::curand::CudaRng>);
unsafe impl Send for CudaRng {}

impl Drop for CudaRng {
    fn drop(&mut self) {
        if self.0.is_some() {
            let _gate = CUDA_CAPTURE_MODULE_GATE
                .read()
                .unwrap_or_else(|p| p.into_inner());
            self.0 = None;
        }
    }
}

const CUDA_GRAPH_HTOD_CACHE_MAX_BYTES: usize = 4096;

type CudaGraphHtodCacheKey = (DeviceId, usize, TypeId, Vec<u8>);
type CudaGraphHtodCache = HashMap<CudaGraphHtodCacheKey, Box<dyn Any>>;
type CudaCaptureOverride = (
    DeviceId,
    Arc<cudarc::driver::CudaStream>,
    Arc<cudarc::cublas::CudaBlas>,
);

static CUDA_CAPTURE_MODULE_GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());

thread_local! {
    static CUDA_GRAPH_HTOD_CACHE: RefCell<CudaGraphHtodCache> =
        RefCell::new(HashMap::new());
    static CUDA_GRAPH_HTOD_CACHE_DEPTH: Cell<usize> = const { Cell::new(0) };
    static CUDA_GRAPH_CAPTURE_OVERRIDE: RefCell<Option<CudaCaptureOverride>> =
        const { RefCell::new(None) };
}

#[must_use]
pub struct CudaGraphHtodCacheGuard;

impl Drop for CudaGraphHtodCacheGuard {
    fn drop(&mut self) {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| {
            debug_assert!(depth.get() > 0);
            depth.set(depth.get().saturating_sub(1));
        });
    }
}

#[must_use]
pub struct CudaCaptureStreamGuard {
    prev: Option<CudaCaptureOverride>,
}

impl Drop for CudaCaptureStreamGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        CUDA_GRAPH_CAPTURE_OVERRIDE.with(|slot| {
            *slot.borrow_mut() = prev;
        });
    }
}

pub struct ModuleStore {
    mdls: [Option<Arc<cudarc::driver::CudaModule>>; kernels::ALL_IDS.len()],
}

impl Drop for ModuleStore {
    fn drop(&mut self) {
        let _gate = CUDA_CAPTURE_MODULE_GATE
            .read()
            .unwrap_or_else(|p| p.into_inner());
        for slot in &mut self.mdls {
            *slot = None;
        }
    }
}

struct CustomModuleStore(HashMap<String, Arc<cudarc::driver::CudaModule>>);

impl Drop for CustomModuleStore {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            let _gate = CUDA_CAPTURE_MODULE_GATE
                .read()
                .unwrap_or_else(|p| p.into_inner());
            self.0.clear();
        }
    }
}

#[cfg(feature = "sycl")]
/// Page-locked portable host staging buffer freed via `cuMemFreeHost` before
/// its owning CUDA context drops. Avoids `WRITECOMBINED` so both GPUs can read
/// and write efficiently.
struct PortablePinnedBuffer {
    ptr: *mut u8,
    len: usize,
    ctx: Arc<cudarc::driver::CudaContext>,
}

#[cfg(feature = "sycl")]
unsafe impl Send for PortablePinnedBuffer {}
#[cfg(feature = "sycl")]
unsafe impl Sync for PortablePinnedBuffer {}

#[cfg(feature = "sycl")]
impl PortablePinnedBuffer {
    fn alloc(ctx: &Arc<cudarc::driver::CudaContext>, len: usize) -> Result<Self> {
        ctx.bind_to_thread().w()?;
        let ptr = unsafe {
            cudarc::driver::result::malloc_host(
                len,
                cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE,
            )
        }
        .w()? as *mut u8;
        if ptr.is_null() {
            crate::bail!("cuda: cuMemHostAlloc returned null");
        }
        // Zero once so `from_raw_parts_mut` never exposes uninitialized bytes.
        unsafe { std::ptr::write_bytes(ptr, 0, len) };
        Ok(Self {
            ptr,
            len,
            ctx: ctx.clone(),
        })
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

#[cfg(feature = "sycl")]
impl Drop for PortablePinnedBuffer {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let _ = unsafe { cudarc::driver::result::free_host(self.ptr.cast()) };
    }
}

struct DeviceWorkspaceGuard(DeviceId);

impl Drop for DeviceWorkspaceGuard {
    fn drop(&mut self) {
        crate::quantized::fast_mmq::release_device_workspaces(self.0);
        crate::quantized::fast_mmvq::release_device_workspaces(self.0);
    }
}

#[derive(Clone)]
pub struct CudaDevice {
    id: DeviceId,
    // Declared before `context` so cached MMQ/MMVQ workspaces and pinned host
    // allocations drop before context teardown once the last clone drops.
    _workspaces: Arc<DeviceWorkspaceGuard>,
    #[cfg(feature = "sycl")]
    pinned_staging: Arc<Mutex<Option<PortablePinnedBuffer>>>,
    peer_access: Arc<Mutex<Vec<(Weak<cudarc::driver::CudaContext>, bool)>>>,
    context: Arc<cudarc::driver::CudaContext>,
    modules: Arc<std::sync::RwLock<ModuleStore>>,
    custom_modules: Arc<std::sync::RwLock<CustomModuleStore>>,
    stream: Arc<cudarc::driver::CudaStream>,
    transfer_stream: Arc<Mutex<Option<Arc<cudarc::driver::CudaStream>>>>,
    pub(crate) blas: Arc<cudarc::cublas::CudaBlas>,
    curand: Arc<Mutex<CudaRng>>,
    seed_value: Arc<RwLock<u64>>,
}

impl std::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CudaDevice({:?})", self.id)
    }
}

impl CudaDevice {
    fn active_stream(&self) -> Arc<cudarc::driver::CudaStream> {
        CUDA_GRAPH_CAPTURE_OVERRIDE.with(|slot| {
            if let Some((id, stream, _)) = slot.borrow().as_ref() {
                if *id == self.id {
                    return stream.clone();
                }
            }
            self.stream.clone()
        })
    }

    pub(crate) fn is_capture_stream_active(&self) -> bool {
        CUDA_GRAPH_CAPTURE_OVERRIDE.with(|slot| {
            matches!(slot.borrow().as_ref(), Some((id, _, _)) if *id == self.id)
        })
    }

    pub fn push_capture_stream(
        &self,
        stream: Arc<cudarc::driver::CudaStream>,
        blas: Arc<cudarc::cublas::CudaBlas>,
    ) -> CudaCaptureStreamGuard {
        let prev = CUDA_GRAPH_CAPTURE_OVERRIDE
            .with(|slot| slot.borrow_mut().replace((self.id, stream, blas)));
        CudaCaptureStreamGuard { prev }
    }

    /// Block cold CUDA module/library loads (`cuModuleLoadData`, `cublasCreate`,
    /// `curandCreate`) on the shared primary context while a CUDA Graph is capturing.
    pub fn acquire_capture_gate(&self) -> std::sync::RwLockWriteGuard<'static, ()> {
        CUDA_CAPTURE_MODULE_GATE
            .write()
            .unwrap_or_else(|p| p.into_inner())
    }

    pub fn new_cublas_for_stream(
        stream: Arc<cudarc::driver::CudaStream>,
    ) -> Result<Arc<cudarc::cublas::CudaBlas>> {
        let _gate = CUDA_CAPTURE_MODULE_GATE
            .read()
            .unwrap_or_else(|p| p.into_inner());
        Ok(Arc::new(cudarc::cublas::CudaBlas::new(stream).w()?))
    }

    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn alloc<T: cudarc::driver::DeviceRepr>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        self.active_stream().alloc::<T>(len).w()
    }

    pub fn alloc_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        len: usize,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        self.active_stream().alloc_zeros::<T>(len).w()
    }

    pub fn enable_cuda_graph_htod_cache(&self) -> CudaGraphHtodCacheGuard {
        CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| depth.set(depth.get() + 1));
        CudaGraphHtodCacheGuard
    }

    pub fn memcpy_htod<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            return self.memcpy_htod_capture_cached(src, dst);
        }
        self.active_stream().memcpy_htod(src, dst).w()
    }

    pub fn clone_dtoh<T: cudarc::driver::DeviceRepr, Src: cudarc::driver::DevicePtr<T>>(
        &self,
        src: &Src,
    ) -> Result<Vec<T>> {
        self.check_capture_copy("clone_dtoh")?;
        self.active_stream().clone_dtoh(src).w()
    }

    pub fn memcpy_dtod<
        T,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        self.active_stream().memcpy_dtod(src, dst).w()
    }

    pub fn memcpy_dtoh<
        T: cudarc::driver::DeviceRepr,
        Src: cudarc::driver::DevicePtr<T>,
        Dst: cudarc::driver::HostSlice<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        self.check_capture_copy("memcpy_dtoh")?;
        self.active_stream().memcpy_dtoh(src, dst).w()
    }

    pub fn clone_htod<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        if cuda_graph_htod_cache_enabled() && !src.is_empty() {
            return self.clone_htod_capture_cached(src);
        }
        self.active_stream().clone_htod(src).w()
    }

    fn check_capture_copy(&self, op: &str) -> Result<()> {
        if cuda_graph_htod_cache_enabled() {
            let is_capturing = self.cuda_graph_capture_active();
            if is_capturing {
                crate::bail!(
                    "{op} during CUDA graph capture: host/device copies are not \
                     permitted while capturing (use param cache for kernel parameters)"
                );
            }
        }
        Ok(())
    }

    fn memcpy_htod_capture_cached<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
        Dst: cudarc::driver::DevicePtrMut<T>,
    >(
        &self,
        src: &Src,
        dst: &mut Dst,
    ) -> Result<()> {
        assert!(dst.len() >= src.len());
        let stream = self.active_stream();
        if let Some(cached) = self.cached_htod_slice(&stream, src)? {
            return stream.memcpy_dtod(&cached, dst).w();
        }
        stream.memcpy_htod(src, dst).w()
    }

    fn clone_htod_capture_cached<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        src: &Src,
    ) -> Result<cudarc::driver::CudaSlice<T>> {
        let stream = self.active_stream();
        if let Some(cached) = self.cached_htod_slice(&stream, src)? {
            return Ok(cached);
        }
        stream.clone_htod(src).w()
    }

    fn cached_htod_slice<
        T: cudarc::driver::DeviceRepr + 'static,
        Src: cudarc::driver::HostSlice<T> + ?Sized,
    >(
        &self,
        stream: &Arc<cudarc::driver::CudaStream>,
        src: &Src,
    ) -> Result<Option<cudarc::driver::CudaSlice<T>>> {
        let (src_slice, _sync) = unsafe { src.stream_synced_slice(stream) };
        let byte_len = std::mem::size_of_val(src_slice);
        if byte_len > CUDA_GRAPH_HTOD_CACHE_MAX_BYTES {
            if self.cuda_graph_capture_active() {
                crate::bail!("CUDA graph capture cannot upload uncached host data");
            }
            return Ok(None);
        }

        let bytes =
            unsafe { std::slice::from_raw_parts(src_slice.as_ptr().cast::<u8>(), byte_len) }
                .to_vec();
        let key = (self.id, stream.cu_stream() as usize, TypeId::of::<T>(), bytes);
        if let Some(cached) = CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow().get(&key).and_then(|cached| {
                cached
                    .downcast_ref::<cudarc::driver::CudaSlice<T>>()
                    .cloned()
            })
        }) {
            return Ok(Some(cached));
        }
        if self.cuda_graph_capture_active() {
            crate::bail!("CUDA graph capture missing cached host data");
        }

        let cached = stream.clone_htod(src).w()?;
        CUDA_GRAPH_HTOD_CACHE.with(|cache| {
            cache.borrow_mut().insert(key, Box::new(cached.clone()));
        });
        Ok(Some(cached))
    }

    fn cuda_graph_capture_active(&self) -> bool {
        matches!(
            self.active_stream().capture_status(),
            Ok(status) if status != cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        )
    }
}

pub(crate) fn cuda_graph_htod_cache_enabled() -> bool {
    CUDA_GRAPH_HTOD_CACHE_DEPTH.with(|depth| depth.get() > 0)
}

pub struct CudaFunc {
    func: CudaFunction,
    stream: Arc<cudarc::driver::CudaStream>,
}

impl std::ops::Deref for CudaFunc {
    type Target = CudaFunction;

    fn deref(&self) -> &Self::Target {
        &self.func
    }
}

impl CudaFunc {
    pub fn into_cuda_function(self) -> CudaFunction {
        self.func
    }
}

#[macro_export]
macro_rules! builder_arg {
    ($b:ident, $($arg:expr),*) => {
        $(
            let __arg = $arg;
            $b.arg(&__arg);
        )*
    };
}

impl CudaFunc {
    pub fn builder(&self) -> cudarc::driver::LaunchArgs<'_> {
        self.stream.launch_builder(&self.func)
    }
}

impl CudaDevice {
    pub fn cuda_stream(&self) -> Arc<cudarc::driver::CudaStream> {
        self.active_stream()
    }

    #[cfg(feature = "sycl")]
    pub(crate) fn cuda_context(&self) -> &Arc<cudarc::driver::CudaContext> {
        &self.context
    }

    /// Whether this device can directly access `peer`'s memory over PCIe/NVLink.
    pub fn can_access_peer(&self, peer: &CudaDevice) -> bool {
        if self.context.ordinal() == peer.context.ordinal() {
            return true;
        }
        let mut can_access: std::ffi::c_int = 0;
        let rc = unsafe {
            cudarc::driver::sys::cuDeviceCanAccessPeer(
                &mut can_access,
                self.context.cu_device(),
                peer.context.cu_device(),
            )
        };
        rc == cudarc::driver::sys::CUresult::CUDA_SUCCESS && can_access != 0
    }

    /// Enable direct P2P access from this device to `peer`, caching the result
    /// for the lifetime of both CUDA contexts. Transient driver errors are not cached.
    pub fn enable_peer_access(&self, peer: &CudaDevice) -> bool {
        if self.context.ordinal() == peer.context.ordinal()
            || Arc::ptr_eq(&self.context, &peer.context)
        {
            return true;
        }
        let peer_ptr = Arc::as_ptr(&peer.context);
        {
            let mut cache = self.peer_access.lock().unwrap_or_else(|p| p.into_inner());
            cache.retain(|(w, _)| w.strong_count() > 0);
            if let Some((_, enabled)) = cache.iter().find(|(w, _)| w.as_ptr() == peer_ptr) {
                return *enabled;
            }
        }
        let mut can_access: std::ffi::c_int = 0;
        let query_rc = unsafe {
            cudarc::driver::sys::cuDeviceCanAccessPeer(
                &mut can_access,
                self.context.cu_device(),
                peer.context.cu_device(),
            )
        };
        if query_rc != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return false;
        }
        let enabled = if can_access == 0 {
            false
        } else {
            if self.context.bind_to_thread().is_err() {
                return false;
            }
            let rc = unsafe { cudarc::driver::sys::cuCtxEnablePeerAccess(peer.context.cu_ctx(), 0) };
            match rc {
                cudarc::driver::sys::CUresult::CUDA_SUCCESS
                | cudarc::driver::sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED => true,
                _ => return false,
            }
        };
        let mut cache = self.peer_access.lock().unwrap_or_else(|p| p.into_inner());
        cache.retain(|(w, _)| w.strong_count() > 0);
        if !cache.iter().any(|(w, _)| w.as_ptr() == peer_ptr) {
            cache.push((Arc::downgrade(&peer.context), enabled));
        }
        enabled
    }

    /// Whether the driver reports `dma-buf` sharing support for this device.
    pub fn dma_buf_supported(&self) -> bool {
        self.context
            .attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED)
            .is_ok_and(|v| v != 0)
    }

    /// Borrow a reusable portable pinned host staging slice capped at `max_chunk`.
    #[cfg(feature = "sycl")]
    pub(crate) fn with_pinned_staging<R>(
        &self,
        total_bytes: usize,
        max_chunk: usize,
        f: impl FnOnce(&mut [u8]) -> Result<R>,
    ) -> Result<R> {
        self.check_capture_copy("cross_device_transfer")?;
        let chunk_len = total_bytes.min(max_chunk);
        let needed = chunk_len.max(1);
        let mut guard = self
            .pinned_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let needs_alloc = guard.as_ref().is_none_or(|buf| buf.len < needed);
        if needs_alloc {
            *guard = Some(PortablePinnedBuffer::alloc(&self.context, needed)?);
        }
        let slice = guard.as_mut().unwrap().as_mut_slice();
        f(&mut slice[..chunk_len])
    }

    /// Lazily create the non-blocking stream shared by background weight uploads.
    pub fn cuda_transfer_stream(&self) -> Result<Arc<cudarc::driver::CudaStream>> {
        let mut stream = self.transfer_stream.lock().map_err(|_| {
            crate::Error::Msg("CUDA transfer stream lock poisoned".into())
        })?;
        if let Some(stream) = stream.as_ref() {
            return Ok(stream.clone());
        }
        // Fork from `self.stream` rather than `context.new_stream()` so creating
        // the background upload stream never calls `cuCtxSynchronize()` against
        // another stream's active CUDA Graph capture.
        let created = self.stream.fork().w()?;
        *stream = Some(created.clone());
        Ok(created)
    }

    /// When turned on, all cuda tensors **created after calling this function** will
    /// not track uses via cuda events.
    ///
    /// # Safety
    ///
    /// It is up to the user to ensure proper synchronization between multiple streams:
    /// - Ensure that no tensor is freed before a use on another stream is finished.
    /// - Ensure that a tensor is not used on another stream before allocation on the
    ///   allocating stream finishes.
    /// - Ensure that a tensor is not written two concurrently by multiple streams.
    pub unsafe fn disable_event_tracking(&self) {
        self.context.disable_event_tracking()
    }

    pub fn is_event_tracking(&self) -> bool {
        self.context.is_event_tracking()
    }

    #[cfg(all(feature = "ug", not(target_arch = "wasm32")))]
    pub fn compile(
        &self,
        func_name: &'static str,
        kernel: candle_ug::lang::ssa::Kernel,
    ) -> Result<CudaFunc> {
        let mut buf = vec![];
        candle_ug::cuda::code_gen::gen(&mut buf, func_name, &kernel)?;
        let cuda_code = String::from_utf8(buf)?;
        // NVRTC is needed only here, not by the precompiled kernels, so a
        // device does not require it; compiling without it is an error.
        // SAFETY: the probe only tries to open the library by its names.
        if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
            crate::bail!("CUDA kernel compilation is unavailable: cannot open the NVRTC library");
        }
        let opts = cudarc::nvrtc::CompileOptions {
            use_fast_math: Some(true),
            ..Default::default()
        };
        let ptx = cudarc::nvrtc::safe::compile_ptx_with_opts(cuda_code, opts).w()?;
        let _gate = CUDA_CAPTURE_MODULE_GATE
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let module = self.context.load_module(ptx).w()?;
        let func = module.load_function(func_name).w()?;
        Ok(CudaFunc {
            func,
            stream: self.active_stream(),
        })
    }

    pub fn id(&self) -> DeviceId {
        self.id
    }

    pub fn get_or_load_custom_func(
        &self,
        fn_name: &str,
        module_name: &str,
        ptx: &str,
    ) -> Result<CudaFunc> {
        let ms = self.custom_modules.read().unwrap();
        if let Some(mdl) = ms.0.get(module_name).as_ref() {
            let func = mdl.load_function(fn_name).w()?;
            return Ok(CudaFunc {
                func,
                stream: self.active_stream(),
            });
        }
        drop(ms);
        if self.cuda_graph_capture_active() {
            crate::bail!("cannot load CUDA module '{module_name}' during CUDA graph capture");
        }
        let _gate = CUDA_CAPTURE_MODULE_GATE
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let mut ms = self.custom_modules.write().unwrap();
        let cuda_module = if let Some(mdl) = ms.0.get(module_name) {
            mdl.clone()
        } else {
            let mdl = self.context.load_module(ptx.into()).w()?;
            ms.0.insert(module_name.to_string(), mdl.clone());
            mdl
        };
        let func = cuda_module.load_function(fn_name).w()?;
        Ok(CudaFunc {
            func,
            stream: self.active_stream(),
        })
    }

    pub fn get_or_load_func(&self, fn_name: &str, mdl: &kernels::Module) -> Result<CudaFunc> {
        let ms = self.modules.read().unwrap();
        if let Some(mdl) = ms.mdls[mdl.index()].as_ref() {
            let func = mdl.load_function(fn_name).w()?;
            return Ok(CudaFunc {
                func,
                stream: self.active_stream(),
            });
        }
        drop(ms);
        if self.cuda_graph_capture_active() {
            crate::bail!("cannot load CUDA module '{}' during CUDA graph capture", mdl.index());
        }
        let _gate = CUDA_CAPTURE_MODULE_GATE
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let mut ms = self.modules.write().unwrap();
        let cuda_module = if let Some(existing) = ms.mdls[mdl.index()].as_ref() {
            existing.clone()
        } else {
            let loaded = self.context.load_module(mdl.ptx().into()).w()?;
            ms.mdls[mdl.index()] = Some(loaded.clone());
            loaded
        };
        let func = cuda_module.load_function(fn_name).w()?;
        Ok(CudaFunc {
            func,
            stream: self.active_stream(),
        })
    }

    pub fn cublas_handle(&self) -> Arc<cudarc::cublas::CudaBlas> {
        CUDA_GRAPH_CAPTURE_OVERRIDE.with(|slot| {
            if let Some((id, _, blas)) = slot.borrow().as_ref() {
                if *id == self.id {
                    return blas.clone();
                }
            }
            self.blas.clone()
        })
    }
}

/// The CUDA libraries a device opens, by the names cudarc looks for, and
/// whether each can be opened. cudarc opens them at run time and panics on
/// one it cannot open, so a device checks first and returns an error
/// instead: automatic device selection then falls back to the CPU, and an
/// explicit CUDA choice fails its model load with a reason.
fn require_libraries() -> Result<()> {
    // SAFETY: each probe only tries to open the library by its known names
    // (running its initializers), as the first CUDA call would anyway.
    let present = unsafe {
        [
            ("driver (libcuda)", cudarc::driver::sys::is_culib_present()),
            ("cuBLAS", cudarc::cublas::sys::is_culib_present()),
            ("cuBLASLt", cudarc::cublaslt::sys::is_culib_present()),
            ("cuRAND", cudarc::curand::sys::is_culib_present()),
        ]
    };
    let missing: Vec<&str> = present
        .iter()
        .filter(|(_, found)| !found)
        .map(|(name, _)| *name)
        .collect();
    if !missing.is_empty() {
        crate::bail!(
            "CUDA is unavailable: cannot open the {} library",
            missing.join(", ")
        );
    }
    Ok(())
}

impl CudaDevice {
    pub fn new_with_stream(ordinal: usize) -> Result<Self> {
        require_libraries()?;
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        // The fresh context handle has submitted no work yet; temporarily
        // disable event tracking around `new_stream()` so cudarc skips
        // `cuCtxSynchronize()`, which collides with concurrent graph captures
        // on the shared primary context.
        unsafe { context.disable_event_tracking() };
        let stream = context.new_stream().w()?;
        unsafe { context.enable_event_tracking() };
        Self::from_context_and_stream(context, stream)
    }

    fn from_context_and_stream(
        context: Arc<cudarc::driver::CudaContext>,
        stream: Arc<cudarc::driver::CudaStream>,
    ) -> Result<Self> {
        let _gate = CUDA_CAPTURE_MODULE_GATE
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let blas = cudarc::cublas::CudaBlas::new(stream.clone()).w()?;
        let curand = cudarc::curand::CudaRng::new(299792458, stream.clone()).w()?;
        let module_store = ModuleStore {
            mdls: [const { None }; kernels::ALL_IDS.len()],
        };
        let id = DeviceId::new();
        Ok(Self {
            id,
            _workspaces: Arc::new(DeviceWorkspaceGuard(id)),
            #[cfg(feature = "sycl")]
            pinned_staging: Arc::new(Mutex::new(None)),
            peer_access: Arc::new(Mutex::new(Vec::new())),
            context,
            stream,
            transfer_stream: Arc::new(Mutex::new(None)),
            blas: Arc::new(blas),
            curand: Arc::new(Mutex::new(CudaRng(Some(curand)))),
            modules: Arc::new(std::sync::RwLock::new(module_store)),
            custom_modules: Arc::new(std::sync::RwLock::new(CustomModuleStore(HashMap::new()))),
            seed_value: Arc::new(RwLock::new(299792458)),
        })
    }
}

impl BackendDevice for CudaDevice {
    type Storage = CudaStorage;

    fn new(ordinal: usize) -> Result<Self> {
        require_libraries()?;
        let context = cudarc::driver::CudaContext::new(ordinal).w()?;
        let stream = context.per_thread_stream();
        Self::from_context_and_stream(context, stream)
    }

    fn set_seed(&self, seed: u64) -> Result<()> {
        // We do not call set_seed but instead create a new curand object. This ensures that the
        // state will be identical and the same random numbers will be generated.
        let _gate = CUDA_CAPTURE_MODULE_GATE
            .read()
            .unwrap_or_else(|p| p.into_inner());
        let mut curand = self.curand.lock().unwrap();
        curand.0 = Some(cudarc::curand::CudaRng::new(seed, self.stream.clone()).w()?);
        *self.seed_value.write().unwrap() = seed;
        Ok(())
    }

    fn get_current_seed(&self) -> Result<u64> {
        Ok(*self.seed_value.read().unwrap())
    }

    fn location(&self) -> crate::DeviceLocation {
        crate::DeviceLocation::Cuda {
            gpu_id: self.context.ordinal(),
        }
    }

    fn same_device(&self, rhs: &Self) -> bool {
        self.id == rhs.id
    }

    fn zeros_impl(&self, shape: &Shape, dtype: DType) -> Result<CudaStorage> {
        let elem_count = shape.elem_count();
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc_zeros::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc_zeros::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc_zeros::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc_zeros::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc_zeros::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc_zeros::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc_zeros::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc_zeros::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc_zeros::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc_zeros::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_uniform(&self, shape: &Shape, dtype: DType, lo: f64, up: f64) -> Result<CudaStorage> {
        let elem_count = shape.elem_count();
        let curand = self.curand.lock().unwrap();
        let slice = match dtype {
            // TODO: Add support for F16 and BF16 though this is likely to require some upstream
            // cudarc changes.
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_uniform",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count)? };
                curand.0.as_ref().unwrap().fill_with_uniform(&mut data).w()?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count)? };
                curand.0.as_ref().unwrap().fill_with_uniform(&mut data).w()?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_uniform",
                })
                .w()?
            }
        };
        let slice = if lo == 0. && up == 1.0 {
            slice
        } else {
            use super::utils::Map1;
            let layout = Layout::contiguous(shape);
            super::Affine(up - lo, lo).map(&slice, self, &layout)?
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn rand_normal(&self, shape: &Shape, dtype: DType, mean: f64, std: f64) -> Result<CudaStorage> {
        // TODO: Add support for F16 and BF16 though this is likely to require some upstream
        // cudarc changes.
        let elem_count = shape.elem_count();
        let curand = self.curand.lock().unwrap();
        // curand can only generate an odd number of values.
        // https://github.com/huggingface/candle/issues/734
        let elem_count_round = if elem_count % 2 == 1 {
            elem_count + 1
        } else {
            elem_count
        };
        let slice = match dtype {
            DType::U8
            | DType::U32
            | DType::I16
            | DType::I32
            | DType::I64
            | DType::F16
            | DType::BF16 => Err(CudaError::UnsupportedDtype {
                dtype,
                op: "rand_normal",
            })
            .w()?,
            DType::F32 => {
                let mut data = unsafe { self.alloc::<f32>(elem_count_round)? };
                curand
                    .0
                    .as_ref()
                    .unwrap()
                    .fill_with_normal(&mut data, mean as f32, std as f32)
                    .w()?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let mut data = unsafe { self.alloc::<f64>(elem_count_round)? };
                curand.0.as_ref().unwrap().fill_with_normal(&mut data, mean, std).w()?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 | DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                Err(CudaError::UnsupportedDtype {
                    dtype,
                    op: "rand_normal",
                })
                .w()?
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    unsafe fn alloc_uninit(&self, shape: &Shape, dtype: DType) -> Result<Self::Storage> {
        let elem_count = shape.elem_count();
        let slice = match dtype {
            DType::U8 => {
                let data = self.alloc::<u8>(elem_count)?;
                CudaStorageSlice::U8(data)
            }
            DType::U32 => {
                let data = self.alloc::<u32>(elem_count)?;
                CudaStorageSlice::U32(data)
            }
            DType::I16 => {
                let data = self.alloc::<i16>(elem_count)?;
                CudaStorageSlice::I16(data)
            }
            DType::I32 => {
                let data = self.alloc::<i32>(elem_count)?;
                CudaStorageSlice::I32(data)
            }
            DType::I64 => {
                let data = self.alloc::<i64>(elem_count)?;
                CudaStorageSlice::I64(data)
            }
            DType::BF16 => {
                let data = self.alloc::<bf16>(elem_count)?;
                CudaStorageSlice::BF16(data)
            }
            DType::F16 => {
                let data = self.alloc::<f16>(elem_count)?;
                CudaStorageSlice::F16(data)
            }
            DType::F32 => {
                let data = self.alloc::<f32>(elem_count)?;
                CudaStorageSlice::F32(data)
            }
            DType::F64 => {
                let data = self.alloc::<f64>(elem_count)?;
                CudaStorageSlice::F64(data)
            }
            DType::F8E4M3 => {
                let data = self.alloc::<F8E4M3>(elem_count)?;
                CudaStorageSlice::F8E4M3(data)
            }
            DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                return Err(
                    CudaError::InternalError("Dummy types not supported in CUDA backend").into(),
                )
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_slice<T: crate::WithDType>(&self, s: &[T]) -> Result<Self::Storage> {
        let slice = match T::cpu_storage_ref(s) {
            CpuStorageRef::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorageRef::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorageRef::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorageRef::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorageRef::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorageRef::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorageRef::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorageRef::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorageRef::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorageRef::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorageRef::F4(_)
            | CpuStorageRef::F6E2M3(_)
            | CpuStorageRef::F6E3M2(_)
            | CpuStorageRef::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: T::DTYPE,
                    op: "storage_from_slice",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_cpu_storage(&self, storage: &CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn storage_from_cpu_storage_owned(&self, storage: CpuStorage) -> Result<CudaStorage> {
        let slice = match storage {
            CpuStorage::U8(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U8(data)
            }
            CpuStorage::U32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::U32(data)
            }
            CpuStorage::I16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I16(data)
            }
            CpuStorage::I32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I32(data)
            }
            CpuStorage::I64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::I64(data)
            }
            CpuStorage::BF16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::BF16(data)
            }
            CpuStorage::F16(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F16(data)
            }
            CpuStorage::F32(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F32(data)
            }
            CpuStorage::F64(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F64(data)
            }
            CpuStorage::F8E4M3(storage) => {
                let data = self.clone_htod(&storage)?;
                CudaStorageSlice::F8E4M3(data)
            }
            CpuStorage::F4(_)
            | CpuStorage::F6E2M3(_)
            | CpuStorage::F6E3M2(_)
            | CpuStorage::F8E8M0(_) => {
                return Err(CudaError::UnsupportedDtype {
                    dtype: storage.dtype(),
                    op: "storage_from_cpu_storage_owned",
                }
                .into());
            }
        };
        Ok(CudaStorage {
            slice,
            device: self.clone(),
        })
    }

    fn synchronize(&self) -> Result<()> {
        self.active_stream().synchronize().map_err(crate::Error::wrap)?;
        Ok(())
    }
}
