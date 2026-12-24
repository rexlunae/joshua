//! Dynamic loader and safe wrapper for `joshuaswarren/omarchy-ane`'s
//! `libane/ane.h` C ABI.

use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;

/// Input/source binding direction for `ane_chan_map`.
pub const ANE_CHAN_DIR_SRC: c_int = 0;
/// Output/destination binding direction for `ane_chan_map`.
pub const ANE_CHAN_DIR_DST: c_int = 1;

/// Exact `#[repr(C)]` layout of `struct ane_dev_info` from `libane/ane.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AneDevInfo {
    /// `DRM_IOCTL_VERSION` major version.
    pub abi_major: c_int,
    /// `GET_CAPS` chip family (`0` if unsupported).
    pub chip_family: u32,
    /// Opened DRM fd; caller owns it and closes it via `libc::close`.
    pub fd: c_int,
}

type AneInitFn = unsafe extern "C" fn(*const c_char, c_int) -> *mut c_void;
type AneInitShiftFn = unsafe extern "C" fn(*const c_char, c_int, u32) -> *mut c_void;
type AneFreeFn = unsafe extern "C" fn(*mut c_void);
type AneSizeFn = unsafe extern "C" fn(*mut c_void, u32) -> u64;
type AneTransferFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u32);
type AneExecFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type AneDeviceInfoFn = unsafe extern "C" fn(c_int, *mut AneDevInfo) -> c_int;
type AneChanMapFn =
    unsafe extern "C" fn(*mut c_void, c_int, u32, *mut *mut c_void, *mut u64) -> c_int;

/// Dynamically loaded `libane.so` symbol table.
pub struct LibAne {
    ane_init: AneInitFn,
    ane_free: AneFreeFn,
    ane_src_size: AneSizeFn,
    ane_dst_size: AneSizeFn,
    ane_send: AneTransferFn,
    ane_read: AneTransferFn,
    ane_exec: AneExecFn,
    ane_device_info: Option<AneDeviceInfoFn>,
    ane_init_shift: Option<AneInitShiftFn>,
    ane_chan_map: Option<AneChanMapFn>,
    // Keep the loaded shared object alive for as long as the function pointers above exist.
    _lib: Library,
}

impl LibAne {
    /// Load `libane.so` using `JOSHUA_ANE_LIB` (if set and non-empty), else
    /// probing `libane.so`, `/usr/lib/libane.so`, and `/usr/local/lib/libane.so`.
    pub fn open() -> Result<Self, String> {
        let candidates: Vec<PathBuf> = match std::env::var_os("JOSHUA_ANE_LIB") {
            Some(val) if !val.is_empty() => vec![PathBuf::from(val)],
            _ => vec![
                PathBuf::from("libane.so"),
                PathBuf::from("/usr/lib/libane.so"),
                PathBuf::from("/usr/local/lib/libane.so"),
            ],
        };

        let mut errors = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            // SAFETY: loading `libane.so` executes its dynamic initializers;
            // callers opt into this runtime dependency via configuration or system install.
            match unsafe { Library::new(&candidate) } {
                Ok(lib) => return Self::from_library(lib, &candidate),
                Err(e) => errors.push(format!("{candidate:?}: {e}")),
            }
        }
        Err(format!("failed to load libane ({})", errors.join("; ")))
    }

    fn from_library(lib: Library, path: &Path) -> Result<Self, String> {
        let ane_init: AneInitFn = unsafe {
            *lib.get(b"__ane_init\0")
                .map_err(|e| format!("libane {path:?} missing required symbol __ane_init: {e}"))?
        };
        let ane_free: AneFreeFn = unsafe {
            *lib.get(b"__ane_free\0")
                .map_err(|e| format!("libane {path:?} missing required symbol __ane_free: {e}"))?
        };
        let ane_src_size: AneSizeFn = unsafe {
            *lib.get(b"__ane_src_size\0").map_err(|e| {
                format!("libane {path:?} missing required symbol __ane_src_size: {e}")
            })?
        };
        let ane_dst_size: AneSizeFn = unsafe {
            *lib.get(b"__ane_dst_size\0").map_err(|e| {
                format!("libane {path:?} missing required symbol __ane_dst_size: {e}")
            })?
        };
        let ane_send: AneTransferFn = unsafe {
            *lib.get(b"__ane_send\0")
                .map_err(|e| format!("libane {path:?} missing required symbol __ane_send: {e}"))?
        };
        let ane_read: AneTransferFn = unsafe {
            *lib.get(b"__ane_read\0")
                .map_err(|e| format!("libane {path:?} missing required symbol __ane_read: {e}"))?
        };
        let ane_exec: AneExecFn = unsafe {
            *lib.get(b"ane_exec\0")
                .map_err(|e| format!("libane {path:?} missing required symbol ane_exec: {e}"))?
        };

        // Optional symbols: clean `None` fallback if absent.
        let ane_device_info: Option<AneDeviceInfoFn> =
            unsafe { lib.get(b"ane_device_info\0").ok().map(|s| *s) };
        let ane_init_shift: Option<AneInitShiftFn> =
            unsafe { lib.get(b"__ane_init_shift\0").ok().map(|s| *s) };
        let ane_chan_map: Option<AneChanMapFn> =
            unsafe { lib.get(b"ane_chan_map\0").ok().map(|s| *s) };

        Ok(Self {
            ane_init,
            ane_free,
            ane_src_size,
            ane_dst_size,
            ane_send,
            ane_read,
            ane_exec,
            ane_device_info,
            ane_init_shift,
            ane_chan_map,
            _lib: lib,
        })
    }

    /// Probe `ane_device_info(dev_id)` if exported, closing any returned fd immediately.
    pub fn probe_device_info(&self, dev_id: i32) -> Option<Result<AneDevInfo, i32>> {
        let f = self.ane_device_info?;
        let mut info = AneDevInfo {
            abi_major: 0,
            chip_family: 0,
            fd: -1,
        };
        // SAFETY: `info` is valid for writes for the duration of the call.
        let rc = unsafe { f(dev_id as c_int, &mut info) };
        if info.fd >= 0 {
            #[cfg(unix)]
            // SAFETY: `libane.h` specifies the caller owns `info.fd` and must close it.
            unsafe {
                libc::close(info.fd);
            }
            info.fd = -1;
        }
        if rc == 0 {
            Some(Ok(info))
        } else {
            Some(Err(rc))
        }
    }
}

/// Returns the process-global mutex serializing `ane_exec` calls on `dev_id`.
fn dev_mutex(dev_id: i32) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<i32, Arc<Mutex<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(guard.entry(dev_id).or_insert_with(|| Arc::new(Mutex::new(()))))
}

/// Owned handle to a loaded `.anec` network on a `libane` device.
pub struct AneNetwork {
    lib: Arc<LibAne>,
    nn: *mut c_void,
    dev_lock: Arc<Mutex<()>>,
}

// SAFETY: `nn` is exclusively owned by one session handle and only used via
// `&mut` (and `ane_exec` is additionally serialized per `dev_id`).
unsafe impl Send for AneNetwork {}

impl AneNetwork {
    /// Load `anec_path` on `dev_id`, using `__ane_init_shift` when `tile_shift`
    /// is specified and the optional symbol is present.
    pub fn init(
        lib: Arc<LibAne>,
        anec_path: &std::path::Path,
        dev_id: i32,
        tile_shift: Option<u32>,
    ) -> Result<Self, String> {
        #[cfg(unix)]
        let cpath = {
            use std::os::unix::ffi::OsStrExt;
            CString::new(anec_path.as_os_str().as_bytes())
                .map_err(|_| "anec_path contains a NUL byte".to_string())?
        };
        #[cfg(not(unix))]
        let cpath = CString::new(anec_path.to_string_lossy().as_bytes())
            .map_err(|_| "anec_path contains a NUL byte".to_string())?;

        // Probe device metadata and ensure any returned DRM fd is closed.
        let _ = lib.probe_device_info(dev_id);

        // SAFETY: `cpath` is NUL-terminated and valid for the duration of the call.
        let nn = unsafe {
            match (tile_shift, lib.ane_init_shift) {
                (Some(shift), Some(init_shift)) => init_shift(cpath.as_ptr(), dev_id as c_int, shift),
                _ => (lib.ane_init)(cpath.as_ptr(), dev_id as c_int),
            }
        };
        if nn.is_null() {
            return Err(format!(
                "libane failed to initialize {anec_path:?} on dev_id {dev_id}"
            ));
        }

        Ok(Self {
            lib,
            nn,
            dev_lock: dev_mutex(dev_id),
        })
    }

    pub fn src_size(&self, idx: u32) -> u64 {
        // SAFETY: `self.nn` is a live handle returned by `__ane_init`/`__ane_init_shift`.
        unsafe { (self.lib.ane_src_size)(self.nn, idx) }
    }

    pub fn dst_size(&self, idx: u32) -> u64 {
        // SAFETY: `self.nn` is a live handle.
        unsafe { (self.lib.ane_dst_size)(self.nn, idx) }
    }

    /// Copy the full `__ane_src_size(nn, idx)` bytes from `from` into input channel `idx`.
    ///
    /// # Safety
    /// `from` must be valid for reads of at least `self.src_size(idx)` bytes.
    pub unsafe fn send(&self, idx: u32, from: *mut u8) {
        (self.lib.ane_send)(self.nn, from.cast::<c_void>(), idx);
    }

    /// Copy the full `__ane_dst_size(nn, idx)` bytes from output channel `idx` into `to`.
    ///
    /// # Safety
    /// `to` must be valid for writes of at least `self.dst_size(idx)` bytes.
    pub unsafe fn read(&self, idx: u32, to: *mut u8) {
        (self.lib.ane_read)(self.nn, to.cast::<c_void>(), idx);
    }

    /// Attempt to zero-copy map channel `idx` (`ANE_CHAN_DIR_SRC` or `ANE_CHAN_DIR_DST`).
    ///
    /// Returns `Some(ptr)` only if `ane_chan_map` is exported, returns `0`,
    /// yields a non-null pointer, and reports at least `min_bytes`.
    pub fn chan_map(&self, dir: c_int, idx: u32, min_bytes: usize) -> Option<*mut u8> {
        let f = self.lib.ane_chan_map?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut bytes: u64 = 0;
        // SAFETY: `out_ptr` and `out_bytes` are valid writable pointers.
        let rc = unsafe { f(self.nn, dir, idx, &mut ptr, &mut bytes) };
        if rc != 0 || ptr.is_null() {
            return None;
        }
        let mapped = usize::try_from(bytes).ok()?;
        if mapped < min_bytes {
            return None;
        }
        Some(ptr.cast::<u8>())
    }

    /// Execute the network while holding the per-`dev_id` serialization mutex.
    pub fn exec(&self) -> Result<(), i32> {
        let _guard = self.dev_lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `self.nn` is a live handle and `dev_lock` serializes per-device execution.
        let rc = unsafe { (self.lib.ane_exec)(self.nn) };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }
}

impl Drop for AneNetwork {
    fn drop(&mut self) {
        if !self.nn.is_null() {
            // SAFETY: `self.nn` is live and `self.lib` is still alive during `Drop`.
            unsafe { (self.lib.ane_free)(self.nn) };
            self.nn = std::ptr::null_mut();
        }
    }
}
