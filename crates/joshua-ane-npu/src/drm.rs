//! Safe Rust transport abstraction and `/dev/accel/accel0..63` discovery for
//! the Linux DRM ANE drivers.

use std::ffi::CString;
use std::io::Read;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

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

/// Mapped GEM/surface memory or owned host staging buffer.
pub enum MappedRegion {
    Mmap { ptr: *mut u8, len: usize },
    Owned(Vec<u8>),
}

// SAFETY: `MappedRegion` uniquely owns its mapping or Vec buffer.
unsafe impl Send for MappedRegion {}

impl Drop for MappedRegion {
    fn drop(&mut self) {
        if let Self::Mmap { ptr, len } = *self {
            if !ptr.is_null() && len > 0 {
                // SAFETY: `ptr` and `len` come from a successful `libc::mmap`.
                unsafe {
                    libc::munmap(ptr.cast::<libc::c_void>(), len);
                }
            }
        }
    }
}

impl MappedRegion {
    pub fn len(&self) -> usize {
        match self {
            Self::Mmap { len, .. } => *len,
            Self::Owned(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap { ptr, len } => {
                if *len == 0 || ptr.is_null() {
                    &[]
                } else {
                    // SAFETY: `ptr` is valid for `len` mapped bytes for `&self`.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
            Self::Owned(v) => v.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Mmap { ptr, len } => {
                if *len == 0 || ptr.is_null() {
                    &mut []
                } else {
                    // SAFETY: `ptr` is uniquely owned and valid for `len` writable bytes.
                    unsafe { std::slice::from_raw_parts_mut(*ptr, *len) }
                }
            }
            Self::Owned(v) => v.as_mut_slice(),
        }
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
    fn prog_load(&self, req: &mut DrmAneProgLoad) -> Result<(), String>;
    fn proc_create(&self, prog_id: u32) -> Result<u32, String>;
    fn exec_m2(&self, req: &mut DrmAneExec) -> Result<(), String>;
    fn prog_lookup(&self, digest: &[u8; 32]) -> Result<Option<u32>, String>;
    fn prog_release(&self, prog_id: u32) -> Result<bool, String>;
    fn h16_load(&self, req: &mut DrmAneH16Load) -> Result<(), String>;
    fn h16_exec(&self, req: &DrmAneH16Exec) -> Result<(), String>;
    fn h18_retain(&self, req: &mut AneH18ResRetainReq) -> Result<(), String>;
    fn h18_retain_mem(&self, req: &mut AneH18ResRetainMemReq) -> Result<(), String>;
    fn h18_call_multi_io(&self, req: &mut AneH18ResCallMultiIo) -> Result<(), String>;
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

    fn prog_load(&self, req: &mut DrmAneProgLoad) -> Result<(), String> {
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

    fn exec_m2(&self, req: &mut DrmAneExec) -> Result<(), String> {
        self.ioctl_mut(DRM_IOCTL_ANE_EXEC, req, "DRM_IOCTL_ANE_EXEC")
    }

    fn prog_lookup(&self, digest: &[u8; 32]) -> Result<Option<u32>, String> {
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

    fn h16_load(&self, req: &mut DrmAneH16Load) -> Result<(), String> {
        self.ioctl_mut(DRM_IOCTL_ANE_H16_LOAD, req, "DRM_IOCTL_ANE_H16_LOAD")
    }

    fn h16_exec(&self, req: &DrmAneH16Exec) -> Result<(), String> {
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

    fn h18_retain_mem(&self, req: &mut AneH18ResRetainMemReq) -> Result<(), String> {
        self.ioctl_mut(
            DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM,
            req,
            "DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM",
        )
    }

    fn h18_call_multi_io(&self, req: &mut AneH18ResCallMultiIo) -> Result<(), String> {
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
        if len == 0 {
            return Err("mmap_region: length must be non-zero".into());
        }
        let off = libc::off_t::try_from(offset)
            .map_err(|_| format!("mmap_region: offset {offset:#x} overflows off_t"))?;
        let prot = if writable {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };
        // SAFETY: `self.fd` is a valid open DRM accel descriptor.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                prot,
                libc::MAP_SHARED,
                self.fd.as_raw_fd(),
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
            return Err(format!(
                "mmap(len={len}, offset={offset:#x}) returned null"
            ));
        }
        Ok(MappedRegion::Mmap {
            ptr: ptr.cast::<u8>(),
            len,
        })
    }

    fn raw_fd_id(&self) -> i32 {
        self.fd.as_raw_fd()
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
            let chip_family = match transport.get_caps() {
                Ok(caps) if caps.size as usize >= std::mem::size_of::<AneV3GetCaps>() => {
                    caps.chip_family
                }
                _ => 0,
            };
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
        region.as_mut_slice().copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(region.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
