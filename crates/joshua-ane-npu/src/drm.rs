//! Safe Rust transport abstraction and `/dev/accel/accel0..63` discovery for
//! the Linux DRM ANE drivers.

use std::ffi::CString;
use std::io::Read;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};

use crate::uapi::{
    AneH18ResCallMultiIo, AneH18ResOneReq, AneH18ResRetainMemReq, AneH18ResRetainReq, AneV3GetCaps,
    DrmAneBoFree, DrmAneBoInit, DrmAneExec, DrmAneH16Exec, DrmAneH16Load, DrmAneProcCreate,
    DrmAneProgLoad, DrmAneProgLookup, DrmAneProgRelease, DrmAneSubmit, DrmAneSubmitSync,
    DrmVersion, ANE_H18_RES_ABI_VERSION, ANE_V3_GET_CAPS_IOCTL, DRM_IOCTL_ANE_BO_FREE,
    DRM_IOCTL_ANE_BO_INIT, DRM_IOCTL_ANE_EXEC, DRM_IOCTL_ANE_H16_EXEC, DRM_IOCTL_ANE_H16_LOAD,
    DRM_IOCTL_ANE_H18_ACCEL_CALL_MULTI_IO, DRM_IOCTL_ANE_H18_ACCEL_FREE,
    DRM_IOCTL_ANE_H18_ACCEL_RETAIN, DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM, DRM_IOCTL_ANE_PROC_CREATE,
    DRM_IOCTL_ANE_PROG_LOAD, DRM_IOCTL_ANE_PROG_LOOKUP, DRM_IOCTL_ANE_PROG_RELEASE,
    DRM_IOCTL_ANE_SUBMIT, DRM_IOCTL_ANE_SUBMIT_SYNC, DRM_IOCTL_VERSION,
};

/// Maximum logical ANE device index matching `omarchy-ane/libane/ane.c`.
pub const MAX_ANE_DEVICES: i32 = 2;
/// Number of `/dev/accel/accelN` nodes scanned during discovery.
pub const MAX_NODE_COUNT: u32 = 64;
const MAX_DRIVER_NAME_LEN: usize = 4096;
const MAX_UEVENT_BYTES: u64 = 4096;

/// Parsed metadata returned by `DRM_IOCTL_VERSION`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DrmVersionInfo {
    pub major: i32,
    pub minor: i32,
    pub patchlevel: i32,
    pub name: String,
}

/// Discovery metadata for an opened ANE DRM node.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceInfo {
    pub abi_major: i32,
    pub abi_minor: i32,
    pub chip_family: u32,
    pub node_index: u32,
}

mod mmap_buf {
    /// Uniquely owned `libc::mmap` allocation; cannot be fabricated outside `drm`.
    pub struct MmapBuf {
        ptr: *mut u8,
        len: usize,
        writable: bool,
    }

    // SAFETY: `MmapBuf` uniquely owns its mapping.
    unsafe impl Send for MmapBuf {}

    impl MmapBuf {
        /// # Safety
        /// `ptr` must be a non-null mapping returned by `libc::mmap` valid for
        /// `len` bytes (`len <= isize::MAX`), and `writable` must only be `true`
        /// when mapped with `PROT_WRITE`.
        pub(super) unsafe fn from_raw(ptr: *mut u8, len: usize, writable: bool) -> Self {
            debug_assert!(!ptr.is_null());
            debug_assert!(isize::try_from(len).is_ok());
            Self { ptr, len, writable }
        }

        pub fn len(&self) -> usize {
            self.len
        }

        pub fn as_slice(&self) -> &[u8] {
            if self.len == 0 {
                &[]
            } else {
                // SAFETY: `ptr` is valid for `len <= isize::MAX` bytes for `&self`.
                unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
            }
        }

        pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
            if !self.writable {
                return None;
            }
            if self.len == 0 {
                Some(&mut [])
            } else {
                // SAFETY: `writable` guarantees `PROT_WRITE`, and `&mut self`
                // guarantees unique access to `len <= isize::MAX` bytes.
                Some(unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) })
            }
        }
    }

    impl Drop for MmapBuf {
        fn drop(&mut self) {
            if self.len > 0 {
                // SAFETY: `ptr` and `len` come from a successful `libc::mmap`.
                unsafe {
                    libc::munmap(self.ptr.cast::<libc::c_void>(), self.len);
                }
            }
        }
    }
}

pub use mmap_buf::MmapBuf;

/// Mapped GEM/surface memory or owned host staging buffer.
pub enum MappedRegion {
    Mmap(MmapBuf),
    Owned(Vec<u8>),
}

impl MappedRegion {
    pub fn len(&self) -> usize {
        match self {
            Self::Mmap(buf) => buf.len(),
            Self::Owned(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(buf) => buf.as_slice(),
            Self::Owned(v) => v.as_slice(),
        }
    }

    /// Returns `None` for read-only (`PROT_READ`) mappings.
    pub fn as_mut_slice(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::Mmap(buf) => buf.as_mut_slice(),
            Self::Owned(v) => Some(v.as_mut_slice()),
        }
    }

    /// Map `len` bytes starting at `offset` from an open descriptor using `MAP_SHARED`.
    ///
    /// # Safety
    /// - The backing object referenced by `fd` must cover at least
    ///   `offset + len` bytes and must not be truncated or shrunk while the
    ///   returned `MappedRegion` is alive (otherwise accessing it can raise
    ///   `SIGBUS` and cause UB).
    /// - Callers must ensure no external or concurrent access violates Rust's
    ///   aliasing rules for the slice views returned by `as_slice` and
    ///   `as_mut_slice` (e.g., no overlapping mutable references to the same
    ///   `MAP_SHARED` bytes, and device DMA synchronized around accesses).
    pub unsafe fn mmap_fd(
        fd: BorrowedFd<'_>,
        offset: u64,
        len: usize,
        writable: bool,
    ) -> Result<Self, String> {
        if len == 0 {
            return Err("mmap_region: length must be non-zero".into());
        }
        isize::try_from(len)
            .map_err(|_| format!("mmap_region: length {len} exceeds isize::MAX"))?;
        let off = libc::off_t::try_from(offset)
            .map_err(|_| format!("mmap_region: offset {offset:#x} overflows off_t"))?;
        let prot = if writable {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };
        // SAFETY: `fd` is a valid open descriptor borrowed for this call.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                prot,
                libc::MAP_SHARED,
                fd.as_raw_fd(),
                off,
            )
        };
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            return Err(format!("mmap(len={len}, offset={offset:#x}) failed: {err}"));
        }
        if ptr.is_null() {
            // SAFETY: kernel unexpectedly returned address 0 for a valid mapping.
            unsafe {
                libc::munmap(ptr, len);
            }
            return Err(format!("mmap(len={len}, offset={offset:#x}) returned null"));
        }
        // SAFETY: `ptr` is non-null, valid for `len <= isize::MAX` bytes from
        // `libc::mmap`, and `writable` matches `PROT_WRITE`.
        let buf = unsafe { MmapBuf::from_raw(ptr.cast::<u8>(), len, writable) };
        Ok(Self::Mmap(buf))
    }
}

/// Abstract transport covering all four Linux DRM ANE kernel ABIs.
pub trait AneTransport: Send {
    fn version(&self) -> Result<DrmVersionInfo, String>;
    fn get_caps(&self) -> Result<AneV3GetCaps, String>;
    fn bo_init(&self, size: u64) -> Result<DrmAneBoInit, String>;
    fn bo_free(&self, handle: u32) -> Result<(), String>;
    fn submit(&self, req: &mut DrmAneSubmit) -> Result<(), String>;
    fn submit_sync(&self, req: &mut DrmAneSubmitSync) -> Result<(), String>;
    /// # Safety
    /// All user-space pointer/count pairs inside `req` (`sections_ptr`,
    /// `generic_ptr`) must remain valid for the duration of the ioctl.
    unsafe fn prog_load(&self, req: &mut DrmAneProgLoad) -> Result<(), String>;
    fn proc_create(&self, prog_id: u32) -> Result<u32, String>;
    /// # Safety
    /// All user-space pointer/count pairs inside `req` (`io_ptr`, `count`)
    /// must remain valid for the duration of the ioctl.
    unsafe fn exec_m2(&self, req: &mut DrmAneExec) -> Result<(), String>;
    /// # Safety
    /// `digest` must remain valid and readable for all 32 bytes for the
    /// duration of the ioctl (its raw address is passed in `digest_ptr`).
    unsafe fn prog_lookup(&self, digest: &[u8; 32]) -> Result<Option<u32>, String>;
    fn prog_release(&self, prog_id: u32) -> Result<bool, String>;
    /// # Safety
    /// All user-space pointer/length pairs inside `req` (`hwx_ptr`/`hwx_size`,
    /// `sections_ptr`/`section_count`, and every referenced
    /// `DrmAneH16Section::data_ptr`/`size`) must remain valid for the duration
    /// of the ioctl.
    unsafe fn h16_load(&self, req: &mut DrmAneH16Load) -> Result<(), String>;
    /// # Safety
    /// All user-space pointer/length pairs inside `req` (`buffers_ptr`/`count`
    /// and every referenced `DrmAneH16Buffer::ptr`/`size`) must remain valid
    /// for the duration of the ioctl.
    unsafe fn h16_exec(&self, req: &DrmAneH16Exec) -> Result<(), String>;
    fn h18_retain(&self, req: &mut AneH18ResRetainReq) -> Result<(), String>;
    /// # Safety
    /// `req.prog_ptr` must remain valid and readable for `req.prog_size` bytes
    /// for the duration of the ioctl.
    unsafe fn h18_retain_mem(&self, req: &mut AneH18ResRetainMemReq) -> Result<(), String>;
    /// # Safety
    /// All active `inputs[..in_count]` and `outputs[..out_count]` `ptr`/`len`
    /// pairs inside `req` must remain valid (and outputs writable) for the
    /// duration of the ioctl.
    unsafe fn h18_call_multi_io(&self, req: &mut AneH18ResCallMultiIo) -> Result<(), String>;
    fn h18_free(&self, handle: u64) -> Result<(), String>;
    fn mmap_region(&self, offset: u64, len: usize, writable: bool) -> Result<MappedRegion, String>;
    fn raw_fd_id(&self) -> i32;
}

/// True when `name` matches the in-tree `ane` driver or a suffixed bring-up
/// module (`ane_t6021`, `ane_h18`, ...).
pub fn is_ane_driver_name(name: &str) -> bool {
    name == "ane" || name.starts_with("ane_")
}

/// True when `major` is one of the supported Linux DRM ANE ABIs (0..=3).
pub fn is_supported_abi_major(major: i32) -> bool {
    matches!(major, 0..=3)
}

/// True when a sysfs `uevent` file binds the accel node to an ANE driver.
pub fn uevent_binds_ane_driver(contents: &str) -> bool {
    contents
        .lines()
        .any(|line| line.strip_prefix("DRIVER=").is_some_and(is_ane_driver_name))
}

fn accel_busy_is_ane(index: u32) -> bool {
    let path = format!("/sys/class/accel/accel{index}/device/uevent");
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let mut contents = String::new();
    if file.take(MAX_UEVENT_BYTES).read_to_string(&mut contents).is_err() {
        return false;
    }
    uevent_binds_ane_driver(&contents)
}

/// Production [`AneTransport`] backed by an open Linux `/dev/accel/accelN` fd.
pub struct LinuxDrmTransport {
    fd: OwnedFd,
}

impl LinuxDrmTransport {
    fn ioctl_mut<T>(&self, req: u32, arg: &mut T, label: &str) -> Result<(), String> {
        loop {
            // SAFETY: `self.fd` is valid and `arg` matches the exact kernel UAPI
            // struct encoded into `req`.
            let rc = unsafe {
                libc::ioctl(
                    self.fd.as_raw_fd(),
                    req as libc::Ioctl,
                    arg as *mut T,
                )
            };
            if rc == 0 {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(format!("{label} ioctl failed: {err}"));
        }
    }
}

impl AneTransport for LinuxDrmTransport {
    fn version(&self) -> Result<DrmVersionInfo, String> {
        let mut ver = DrmVersion::default();
        self.ioctl_mut(DRM_IOCTL_VERSION, &mut ver, "DRM_IOCTL_VERSION(probe)")?;
        if ver.name_len == 0 {
            return Err("DRM_IOCTL_VERSION returned empty driver name".into());
        }
        if ver.name_len > MAX_DRIVER_NAME_LEN {
            return Err(format!(
                "DRM_IOCTL_VERSION returned oversized name_len {}",
                ver.name_len
            ));
        }
        let requested_len = ver.name_len;
        let mut name_buf = vec![0u8; requested_len + 1];
        ver.name = name_buf.as_mut_ptr().cast::<libc::c_char>();
        ver.date_len = 0;
        ver.date = std::ptr::null_mut();
        ver.desc_len = 0;
        ver.desc = std::ptr::null_mut();
        self.ioctl_mut(DRM_IOCTL_VERSION, &mut ver, "DRM_IOCTL_VERSION(read)")?;
        let actual_len = ver.name_len.min(requested_len);
        let raw = &name_buf[..actual_len];
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        let name = String::from_utf8_lossy(&raw[..end]).into_owned();
        Ok(DrmVersionInfo {
            major: ver.version_major,
            minor: ver.version_minor,
            patchlevel: ver.version_patchlevel,
            name,
        })
    }

    fn get_caps(&self) -> Result<AneV3GetCaps, String> {
        // Matches `omarchy-ane/libane/ane.c::ane_read_chip_family`: zero-initialize
        // `ane_v3_get_caps` (including `size = 0`) and validate `caps.size >= sizeof(caps)`
        // on return.
        let mut caps = AneV3GetCaps::default();
        self.ioctl_mut(ANE_V3_GET_CAPS_IOCTL, &mut caps, "ANE_V3_GET_CAPS")?;
        Ok(caps)
    }

    fn bo_init(&self, size: u64) -> Result<DrmAneBoInit, String> {
        let mut req = DrmAneBoInit {
            handle: 0,
            pad: 0,
            size,
            offset: 0,
        };
        self.ioctl_mut(DRM_IOCTL_ANE_BO_INIT, &mut req, "DRM_IOCTL_ANE_BO_INIT")?;
        Ok(req)
    }

    fn bo_free(&self, handle: u32) -> Result<(), String> {
        let mut req = DrmAneBoFree { handle, pad: 0 };
        self.ioctl_mut(DRM_IOCTL_ANE_BO_FREE, &mut req, "DRM_IOCTL_ANE_BO_FREE")
    }

    fn submit(&self, req: &mut DrmAneSubmit) -> Result<(), String> {
        self.ioctl_mut(DRM_IOCTL_ANE_SUBMIT, req, "DRM_IOCTL_ANE_SUBMIT")
    }

    fn submit_sync(&self, req: &mut DrmAneSubmitSync) -> Result<(), String> {
        self.ioctl_mut(DRM_IOCTL_ANE_SUBMIT_SYNC, req, "DRM_IOCTL_ANE_SUBMIT_SYNC")
    }

    unsafe fn prog_load(&self, req: &mut DrmAneProgLoad) -> Result<(), String> {
        self.ioctl_mut(DRM_IOCTL_ANE_PROG_LOAD, req, "DRM_IOCTL_ANE_PROG_LOAD")
    }

    fn proc_create(&self, prog_id: u32) -> Result<u32, String> {
        let mut req = DrmAneProcCreate {
            prog_id,
            proc_id_out: 0,
        };
        self.ioctl_mut(
            DRM_IOCTL_ANE_PROC_CREATE,
            &mut req,
            "DRM_IOCTL_ANE_PROC_CREATE",
        )?;
        Ok(req.proc_id_out)
    }

    unsafe fn exec_m2(&self, req: &mut DrmAneExec) -> Result<(), String> {
        self.ioctl_mut(DRM_IOCTL_ANE_EXEC, req, "DRM_IOCTL_ANE_EXEC")
    }

    unsafe fn prog_lookup(&self, digest: &[u8; 32]) -> Result<Option<u32>, String> {
        let mut req = DrmAneProgLookup {
            digest_ptr: digest.as_ptr() as u64,
            digest_len: 32,
            pad: 0,
            found_out: 0,
            prog_id_out: 0,
        };
        self.ioctl_mut(
            DRM_IOCTL_ANE_PROG_LOOKUP,
            &mut req,
            "DRM_IOCTL_ANE_PROG_LOOKUP",
        )?;
        Ok((req.found_out != 0).then_some(req.prog_id_out))
    }

    fn prog_release(&self, prog_id: u32) -> Result<bool, String> {
        let mut req = DrmAneProgRelease {
            prog_id,
            pad: 0,
            held_out: 0,
        };
        self.ioctl_mut(
            DRM_IOCTL_ANE_PROG_RELEASE,
            &mut req,
            "DRM_IOCTL_ANE_PROG_RELEASE",
        )?;
        Ok(req.held_out != 0)
    }

    unsafe fn h16_load(&self, req: &mut DrmAneH16Load) -> Result<(), String> {
        self.ioctl_mut(DRM_IOCTL_ANE_H16_LOAD, req, "DRM_IOCTL_ANE_H16_LOAD")
    }

    unsafe fn h16_exec(&self, req: &DrmAneH16Exec) -> Result<(), String> {
        let mut copy = *req;
        self.ioctl_mut(DRM_IOCTL_ANE_H16_EXEC, &mut copy, "DRM_IOCTL_ANE_H16_EXEC")
    }

    fn h18_retain(&self, req: &mut AneH18ResRetainReq) -> Result<(), String> {
        self.ioctl_mut(
            DRM_IOCTL_ANE_H18_ACCEL_RETAIN,
            req,
            "DRM_IOCTL_ANE_H18_ACCEL_RETAIN",
        )
    }

    unsafe fn h18_retain_mem(&self, req: &mut AneH18ResRetainMemReq) -> Result<(), String> {
        self.ioctl_mut(
            DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM,
            req,
            "DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM",
        )
    }

    unsafe fn h18_call_multi_io(&self, req: &mut AneH18ResCallMultiIo) -> Result<(), String> {
        self.ioctl_mut(
            DRM_IOCTL_ANE_H18_ACCEL_CALL_MULTI_IO,
            req,
            "DRM_IOCTL_ANE_H18_ACCEL_CALL_MULTI_IO",
        )
    }

    fn h18_free(&self, handle: u64) -> Result<(), String> {
        let mut req = AneH18ResOneReq {
            version: ANE_H18_RES_ABI_VERSION,
            flags: 0,
            handle,
            latency_ns: 0,
            digest: 0,
            reserved: 0,
        };
        self.ioctl_mut(
            DRM_IOCTL_ANE_H18_ACCEL_FREE,
            &mut req,
            "DRM_IOCTL_ANE_H18_ACCEL_FREE",
        )
    }

    fn mmap_region(&self, offset: u64, len: usize, writable: bool) -> Result<MappedRegion, String> {
        // SAFETY: `self.fd` is an open ANE DRM node whose GEM/surface mappings
        // are kernel-pinned for the requested range and never truncated while
        // mapped; callers synchronize device access around ioctls.
        unsafe { MappedRegion::mmap_fd(self.fd.as_fd(), offset, len, writable) }
    }

    fn raw_fd_id(&self) -> i32 {
        self.fd.as_raw_fd()
    }
}

fn read_chip_family(transport: &dyn AneTransport, abi_major: i32) -> u32 {
    // DRM dispatches driver-private ioctls on `_IOC_NR(cmd)` (`0x40`), which on
    // ABI 0 (`ane_h18`) belongs to `DRM_ANE_H18_ACCEL_CALL_IO`, not `GET_CAPS`.
    if !matches!(abi_major, 1..=3) {
        return 0;
    }
    match transport.get_caps() {
        Ok(caps) if caps.size as usize >= std::mem::size_of::<AneV3GetCaps>() => caps.chip_family,
        _ => 0,
    }
}

/// Walk `/dev/accel/accel0..63` and open the `dev_id`-th ANE DRM node.
///
/// Nodes held exclusively by another process (`EBUSY`) still count toward
/// `dev_id` when `/sys/class/accel/accelN/device/uevent` binds them to an ANE
/// driver, matching `omarchy-ane/libane/ane.c`.
pub fn open_ane_device(dev_id: i32) -> Result<(LinuxDrmTransport, DeviceInfo), String> {
    if !(0..MAX_ANE_DEVICES).contains(&dev_id) {
        return Err(format!(
            "invalid dev_id {dev_id}; expected 0..{}",
            MAX_ANE_DEVICES
        ));
    }

    let mut found = 0i32;
    for i in 0..MAX_NODE_COUNT {
        let Ok(node) = CString::new(format!("/dev/accel/accel{i}")) else {
            continue;
        };
        // SAFETY: `node` is NUL-terminated; `O_CLOEXEC` prevents fd inheritance.
        let raw_fd = unsafe { libc::open(node.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC, 0o600) };
        if raw_fd < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EBUSY)
                && accel_busy_is_ane(i)
            {
                found += 1;
            }
            continue;
        }
        // SAFETY: `open` returned a new valid descriptor owned exclusively here.
        let transport = LinuxDrmTransport {
            fd: unsafe { OwnedFd::from_raw_fd(raw_fd) },
        };
        let Ok(ver) = transport.version() else {
            continue;
        };
        if !is_ane_driver_name(&ver.name) || !is_supported_abi_major(ver.major) {
            continue;
        }
        if found == dev_id {
            let chip_family = read_chip_family(&transport, ver.major);
            return Ok((
                transport,
                DeviceInfo {
                    abi_major: ver.major,
                    abi_minor: ver.minor,
                    chip_family,
                    node_index: i,
                },
            ));
        }
        found += 1;
    }

    Err(format!("failed to find ANE device with dev_id {dev_id}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CapsSpyTransport {
        calls: AtomicUsize,
        family: u32,
    }

    impl AneTransport for CapsSpyTransport {
        fn version(&self) -> Result<DrmVersionInfo, String> {
            unimplemented!()
        }
        fn get_caps(&self) -> Result<AneV3GetCaps, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(AneV3GetCaps {
                size: std::mem::size_of::<AneV3GetCaps>() as u32,
                chip_family: self.family,
                ..Default::default()
            })
        }
        fn bo_init(&self, _size: u64) -> Result<DrmAneBoInit, String> {
            unimplemented!()
        }
        fn bo_free(&self, _handle: u32) -> Result<(), String> {
            unimplemented!()
        }
        fn submit(&self, _req: &mut DrmAneSubmit) -> Result<(), String> {
            unimplemented!()
        }
        fn submit_sync(&self, _req: &mut DrmAneSubmitSync) -> Result<(), String> {
            unimplemented!()
        }
        unsafe fn prog_load(&self, _req: &mut DrmAneProgLoad) -> Result<(), String> {
            unimplemented!()
        }
        fn proc_create(&self, _prog_id: u32) -> Result<u32, String> {
            unimplemented!()
        }
        unsafe fn exec_m2(&self, _req: &mut DrmAneExec) -> Result<(), String> {
            unimplemented!()
        }
        unsafe fn prog_lookup(&self, _digest: &[u8; 32]) -> Result<Option<u32>, String> {
            unimplemented!()
        }
        fn prog_release(&self, _prog_id: u32) -> Result<bool, String> {
            unimplemented!()
        }
        unsafe fn h16_load(&self, _req: &mut DrmAneH16Load) -> Result<(), String> {
            unimplemented!()
        }
        unsafe fn h16_exec(&self, _req: &DrmAneH16Exec) -> Result<(), String> {
            unimplemented!()
        }
        fn h18_retain(&self, _req: &mut AneH18ResRetainReq) -> Result<(), String> {
            unimplemented!()
        }
        unsafe fn h18_retain_mem(&self, _req: &mut AneH18ResRetainMemReq) -> Result<(), String> {
            unimplemented!()
        }
        unsafe fn h18_call_multi_io(&self, _req: &mut AneH18ResCallMultiIo) -> Result<(), String> {
            unimplemented!()
        }
        fn h18_free(&self, _handle: u64) -> Result<(), String> {
            unimplemented!()
        }
        fn mmap_region(
            &self,
            _offset: u64,
            _len: usize,
            _writable: bool,
        ) -> Result<MappedRegion, String> {
            unimplemented!()
        }
        fn raw_fd_id(&self) -> i32 {
            -1
        }
    }

    #[test]
    fn ane_driver_name_matching() {
        assert!(is_ane_driver_name("ane"));
        assert!(is_ane_driver_name("ane_t6021"));
        assert!(is_ane_driver_name("ane_h18"));
        assert!(!is_ane_driver_name("amdgpu"));
        assert!(!is_ane_driver_name("ane2"));
        assert!(!is_ane_driver_name(""));
    }

    #[test]
    fn supported_abi_major_check() {
        for major in 0..=3 {
            assert!(is_supported_abi_major(major));
        }
        assert!(!is_supported_abi_major(-1));
        assert!(!is_supported_abi_major(4));
    }

    #[test]
    fn uevent_driver_matching() {
        assert!(uevent_binds_ane_driver("MAJOR=261\nMINOR=0\nDRIVER=ane\n"));
        assert!(uevent_binds_ane_driver("DRIVER=ane_t6021\nSUBSYSTEM=accel\n"));
        assert!(uevent_binds_ane_driver("DRIVER=ane_h18"));
        assert!(!uevent_binds_ane_driver("DRIVER=amdgpu\n"));
        assert!(!uevent_binds_ane_driver("FOO_DRIVER=ane\n"));
        assert!(!uevent_binds_ane_driver("DRIVER=ane2\n"));
    }

    #[test]
    fn mapped_region_owned_slice_roundtrip() {
        let mut region = MappedRegion::Owned(vec![0u8; 8]);
        assert_eq!(region.len(), 8);
        assert!(!region.is_empty());
        region
            .as_mut_slice()
            .expect("owned buffer is writable")
            .copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(region.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn mapped_region_mmap_enforces_writable_flag() {
        let page_len = 4096usize;
        // SAFETY: anonymous private mapping for unit test; owned and unmapped by `MmapBuf`.
        let ro_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                page_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(ro_ptr, libc::MAP_FAILED);
        assert!(!ro_ptr.is_null());
        let mut ro_region =
            MappedRegion::Mmap(unsafe { MmapBuf::from_raw(ro_ptr.cast::<u8>(), page_len, false) });
        assert_eq!(ro_region.as_slice().len(), page_len);
        assert!(ro_region.as_mut_slice().is_none());

        // SAFETY: anonymous private writable mapping for unit test; unmapped on drop.
        let rw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                page_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(rw_ptr, libc::MAP_FAILED);
        assert!(!rw_ptr.is_null());
        let mut rw_region =
            MappedRegion::Mmap(unsafe { MmapBuf::from_raw(rw_ptr.cast::<u8>(), page_len, true) });
        let dst = rw_region
            .as_mut_slice()
            .expect("writable mapping should return Some");
        dst[..4].copy_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        assert_eq!(&rw_region.as_slice()[..4], &[0xde, 0xad, 0xbe, 0xef]);
    }

    #[test]
    fn read_chip_family_skips_get_caps_on_abi0() {
        let spy = CapsSpyTransport {
            calls: AtomicUsize::new(0),
            family: crate::uapi::ANE_CHIP_H17,
        };
        assert_eq!(read_chip_family(&spy, 0), 0);
        assert_eq!(spy.calls.load(Ordering::SeqCst), 0);

        assert_eq!(read_chip_family(&spy, 1), crate::uapi::ANE_CHIP_H17);
        assert_eq!(read_chip_family(&spy, 2), crate::uapi::ANE_CHIP_H17);
        assert_eq!(read_chip_family(&spy, 3), crate::uapi::ANE_CHIP_H17);
        assert_eq!(spy.calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn open_ane_device_rejects_out_of_range_dev_id() {
        assert!(open_ane_device(-1).is_err());
        assert!(open_ane_device(MAX_ANE_DEVICES).is_err());
    }
}
