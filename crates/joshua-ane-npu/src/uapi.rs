//! Exact `#[repr(C)]` Linux DRM UAPI structs and ioctl request codes for all
//! four Apple Silicon ANE kernel ABIs:
//! - ABI 0: M6 / H18 resident-call (`ane_h18_res_uapi.h`)
//! - ABI 1: M1 / H13 (`ane_accel.h`)
//! - ABI 2: M2 / H14 / T6021 (`ane_accel.h`)
//! - ABI 3: M3–M5 / H15–H17 (`ane_accel.h`)

use std::ffi::{c_char, c_int};

// ── Linux asm-generic/ioctl.h encoding ──────────────────────────────────────

pub const IOC_NRBITS: u32 = 8;
pub const IOC_TYPEBITS: u32 = 8;
pub const IOC_SIZEBITS: u32 = 14;
pub const IOC_DIRBITS: u32 = 2;

pub const IOC_NRSHIFT: u32 = 0;
pub const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
pub const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
pub const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;

pub const IOC_NONE: u32 = 0;
pub const IOC_WRITE: u32 = 1;
pub const IOC_READ: u32 = 2;

pub const fn ioc(dir: u32, ty: u32, nr: u32, size: usize) -> u32 {
    debug_assert!(dir < (1 << IOC_DIRBITS));
    debug_assert!(ty < (1 << IOC_TYPEBITS));
    debug_assert!(nr < (1 << IOC_NRBITS));
    debug_assert!(size < (1 << IOC_SIZEBITS));
    (dir << IOC_DIRSHIFT)
        | (ty << IOC_TYPESHIFT)
        | (nr << IOC_NRSHIFT)
        | ((size as u32) << IOC_SIZESHIFT)
}

pub const fn iow<T>(ty: u32, nr: u32) -> u32 {
    ioc(IOC_WRITE, ty, nr, std::mem::size_of::<T>())
}

pub const fn iowr<T>(ty: u32, nr: u32) -> u32 {
    ioc(IOC_READ | IOC_WRITE, ty, nr, std::mem::size_of::<T>())
}

// ── DRM base constants ──────────────────────────────────────────────────────

pub const DRM_IOCTL_BASE: u32 = b'd' as u32;
pub const DRM_COMMAND_BASE: u32 = 0x40;

pub const fn drm_iow<T>(nr: u32) -> u32 {
    iow::<T>(DRM_IOCTL_BASE, nr)
}

pub const fn drm_iowr<T>(nr: u32) -> u32 {
    iowr::<T>(DRM_IOCTL_BASE, nr)
}

// ── ANE ABI & chip constants (ane_accel.h) ──────────────────────────────────

pub const ANE_TILE_COUNT: usize = 0x20;
pub const ANE_FIFO_NID: u32 = 0x40;
pub const ANE_CMD_GRAN: usize = 0x10;

pub const ANE_ABI_MAJOR: i32 = 1;
pub const ANE_ABI_M2_MAJOR: i32 = 2;
pub const ANE_ABI_V3_MAJOR: i32 = 3;

pub const ANE_M2_MAX_SECTIONS: usize = 16;
pub const ANE_M2_MAX_BINDS: usize = 64;
pub const ANE_M2_EXEC_LIST_MAX: usize = 16;

pub const ANE_CHIP_H13: u32 = 13;
pub const ANE_CHIP_H14: u32 = 14;
pub const ANE_CHIP_H15: u32 = 15;
pub const ANE_CHIP_H16: u32 = 16;
pub const ANE_CHIP_H17: u32 = 17;

pub const ANE_SUBMIT_SYNC_OUT_FENCE: u32 = 1 << 0;
pub const DRM_ANE_SUBMIT_BATCH_MAX: usize = 64;

pub const DRM_ANE_H16_SECTION_GENERIC: u32 = 1;
pub const DRM_ANE_H16_SECTION_OPERATION: u32 = 2;
pub const DRM_ANE_H16_SECTION_PROCEDURE: u32 = 3;
pub const DRM_ANE_H16_SECTION_TEXT_PROPERTIES: u32 = 4;
pub const DRM_ANE_H16_SECTIONS: usize = 4;
pub const DRM_ANE_H16_SECTION_MIN: usize = 0x28;
pub const DRM_ANE_H16_SECTION_MAX: usize = 0x10000;

pub const DRM_ANE_H16_RESOURCE_GENERIC: u32 = 1002;
pub const DRM_ANE_H16_RESOURCE_OPERATION: u32 = 1003;
pub const DRM_ANE_H16_RESOURCE_PROCEDURE: u32 = 1004;
pub const DRM_ANE_H16_RESOURCE_TEXT_PROPERTIES: u32 = 1005;
pub const DRM_ANE_H16_RESOURCE_TEXT: u32 = 1006;
pub const DRM_ANE_H16_RESOURCE_KERNEL: u32 = 1007;
pub const DRM_ANE_H16_SURFACES: usize = 4;
pub const DRM_ANE_H16_EXEC_IN_PLACE: u32 = 1 << 0;

pub const fn drm_ane_h16_mmap_offset(i: u32) -> u64 {
    ((i as u64) + 1) << 32
}

// ── ANE H18 resident-call constants (ane_h18_res_uapi.h) ────────────────────

pub const ANE_H18_RES_ABI_VERSION: u32 = 1;
pub const ANE_H18_RES_IOC_MAGIC: u32 = b'H' as u32;
pub const ANE_H18_RES_MAX_USER_IO: usize = 8;
pub const ANE_H18_RES_MAX_PROG_BLOB: usize = 64 * 1024 * 1024;
pub const ANE_H18_RES_CALLM_MAX: usize = 16;

// ── Command numbers ─────────────────────────────────────────────────────────

pub const ANE_V3_GET_CAPS: u32 = 0x00;
pub const DRM_ANE_BO_INIT: u32 = 0x01;
pub const DRM_ANE_BO_FREE: u32 = 0x02;
pub const DRM_ANE_SUBMIT: u32 = 0x03;
pub const DRM_ANE_PROG_LOAD: u32 = 0x04;
pub const DRM_ANE_PROC_CREATE: u32 = 0x05;
pub const DRM_ANE_EXEC: u32 = 0x06;
pub const DRM_ANE_PROG_LOOKUP: u32 = 0x07;
pub const DRM_ANE_H16_LOAD: u32 = 0x07;
pub const DRM_ANE_H16_EXEC: u32 = 0x08;
pub const DRM_ANE_PROG_RELEASE: u32 = 0x09;
pub const DRM_ANE_SUBMIT_SYNC: u32 = 0x0b;
pub const DRM_ANE_SUBMIT_BATCH: u32 = 0x0c;
pub const DRM_ANE_EXEC_LIST: u32 = 0x0d;

pub const DRM_ANE_H18_ACCEL_CALL_IO: u32 = 0x00;
pub const DRM_ANE_H18_ACCEL_CALL_MULTI_IO: u32 = 0x01;
pub const DRM_ANE_H18_ACCEL_RETAIN: u32 = 0x02;
pub const DRM_ANE_H18_ACCEL_CALL_ONE: u32 = 0x03;
pub const DRM_ANE_H18_ACCEL_FREE: u32 = 0x04;
pub const DRM_ANE_H18_ACCEL_RETAIN_MEM: u32 = 0x05;
pub const DRM_ANE_H18_ACCEL_CALLM: u32 = 0x06;

// ── UAPI structs ────────────────────────────────────────────────────────────

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DrmVersion {
    pub version_major: c_int,
    pub version_minor: c_int,
    pub version_patchlevel: c_int,
    pub name_len: usize,
    pub name: *mut c_char,
    pub date_len: usize,
    pub date: *mut c_char,
    pub desc_len: usize,
    pub desc: *mut c_char,
}

impl Default for DrmVersion {
    fn default() -> Self {
        Self {
            version_major: 0,
            version_minor: 0,
            version_patchlevel: 0,
            name_len: 0,
            name: std::ptr::null_mut(),
            date_len: 0,
            date: std::ptr::null_mut(),
            desc_len: 0,
            desc: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AneV3GetCaps {
    pub flags: u32,
    pub size: u32,
    pub abi_version: u32,
    pub chip_family: u32,
    pub section_size: u32,
    pub bind_size: u32,
    pub exec_io_size: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneBoInit {
    pub handle: u32,
    pub pad: u32,
    pub size: u64,
    pub offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneBoFree {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneSubmit {
    pub tsk_size: u64,
    pub td_count: u32,
    pub td_size: u32,
    pub handles: [u32; ANE_TILE_COUNT],
    pub btsp_handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneSubmitSync {
    pub submit: DrmAneSubmit,
    pub flags: u32,
    pub in_fence_fd: i32,
    pub out_fence_fd: i32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneSubmitBatch {
    pub submits_ptr: u64,
    pub count: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneSection {
    pub id: u32,
    pub bo_handle: u32,
    pub size: u64,
    pub offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneGenericBind {
    pub buffer_id: u32,
    pub bo_handle: u32,
    pub ty: u32,
    pub pad: u32,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneProgLoad {
    pub sections_ptr: u64,
    pub generic_ptr: u64,
    pub section_count: u32,
    pub generic_count: u32,
    pub prog_id_out: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneProcCreate {
    pub prog_id: u32,
    pub proc_id_out: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneExecIo {
    pub buffer_id: u32,
    pub bo_handle: u32,
    pub ty: u32,
    pub flags: u32,
    pub dma: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneExec {
    pub prog_id: u32,
    pub proc_id: u32,
    pub priority: u32,
    pub timeout_ms: u32,
    pub count: u32,
    pub pad: u32,
    pub io_ptr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneExecList {
    pub execs_ptr: u64,
    pub count: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneProgLookup {
    pub digest_ptr: u64,
    pub digest_len: u32,
    pub pad: u32,
    pub found_out: u32,
    pub prog_id_out: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneProgRelease {
    pub prog_id: u32,
    pub pad: u32,
    pub held_out: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneH16Section {
    pub kind: u32,
    pub size: u32,
    pub data_ptr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneH16Load {
    pub hwx_ptr: u64,
    pub hwx_size: u64,
    pub sections_ptr: u64,
    pub section_count: u32,
    pub flags: u32,
    pub surface_count: u32,
    pub pad: u32,
    pub surface_size: [u64; DRM_ANE_H16_SURFACES],
    pub surface_direction: [u32; DRM_ANE_H16_SURFACES],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneH16Buffer {
    pub ptr: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAneH16Exec {
    pub buffers_ptr: u64,
    pub count: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AneH18ResCallIo {
    pub version: u32,
    pub flags: u32,
    pub handle: u64,
    pub in_surface_id: u32,
    pub out_surface_id: u32,
    pub in_len: u32,
    pub out_len: u32,
    pub in_ptr: u64,
    pub out_ptr: u64,
    pub latency_ns: u64,
    pub digest: u64,
    pub output_bytes: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AneH18ResBufDesc {
    pub surface_id: u32,
    pub len: u32,
    pub ptr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AneH18ResCallMultiIo {
    pub version: u32,
    pub flags: u32,
    pub handle: u64,
    pub in_count: u32,
    pub out_count: u32,
    pub inputs: [AneH18ResBufDesc; ANE_H18_RES_MAX_USER_IO],
    pub outputs: [AneH18ResBufDesc; ANE_H18_RES_MAX_USER_IO],
    pub latency_ns: u64,
    pub digest: u64,
    pub reserved: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AneH18ResRetainReq {
    pub version: u32,
    pub flags: u32,
    pub iova_bufs: u64,
    pub iova_text: u64,
    pub iova_kern: u64,
    pub handle: u64,
    pub text_const: u32,
    pub kern_slot: u32,
    pub name: [u8; 64],
    pub reserved: [u64; 2],
}

impl Default for AneH18ResRetainReq {
    fn default() -> Self {
        Self {
            version: 0,
            flags: 0,
            iova_bufs: 0,
            iova_text: 0,
            iova_kern: 0,
            handle: 0,
            text_const: 0,
            kern_slot: 0,
            name: [0u8; 64],
            reserved: [0u64; 2],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AneH18ResOneReq {
    pub version: u32,
    pub flags: u32,
    pub handle: u64,
    pub latency_ns: u64,
    pub digest: u64,
    pub reserved: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AneH18ResRetainMemReq {
    pub version: u32,
    pub flags: u32,
    pub iova_bufs: u64,
    pub iova_text: u64,
    pub iova_kern: u64,
    pub handle: u64,
    pub text_const: u32,
    pub kern_slot: u32,
    pub prog_ptr: u64,
    pub prog_size: u64,
    pub reserved: [u64; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AneH18ResCallmIo {
    pub version: u32,
    pub flags: u32,
    pub n: u32,
    pub reserved0: u32,
    pub handles: [u64; ANE_H18_RES_CALLM_MAX],
    pub latency_ns: u64,
    pub digest: u64,
    pub done: u32,
    pub reserved1: u32,
}

// ── ioctl request codes ─────────────────────────────────────────────────────

pub const DRM_IOCTL_VERSION: u32 = drm_iowr::<DrmVersion>(0x00);
pub const ANE_V3_GET_CAPS_IOCTL: u32 = drm_iowr::<AneV3GetCaps>(DRM_COMMAND_BASE + ANE_V3_GET_CAPS);

pub const DRM_IOCTL_ANE_BO_INIT: u32 = drm_iowr::<DrmAneBoInit>(DRM_COMMAND_BASE + DRM_ANE_BO_INIT);
pub const DRM_IOCTL_ANE_BO_FREE: u32 = drm_iowr::<DrmAneBoFree>(DRM_COMMAND_BASE + DRM_ANE_BO_FREE);
pub const DRM_IOCTL_ANE_SUBMIT: u32 = drm_iowr::<DrmAneSubmit>(DRM_COMMAND_BASE + DRM_ANE_SUBMIT);
pub const DRM_IOCTL_ANE_SUBMIT_SYNC: u32 =
    drm_iowr::<DrmAneSubmitSync>(DRM_COMMAND_BASE + DRM_ANE_SUBMIT_SYNC);
pub const DRM_IOCTL_ANE_SUBMIT_BATCH: u32 =
    drm_iowr::<DrmAneSubmitBatch>(DRM_COMMAND_BASE + DRM_ANE_SUBMIT_BATCH);

pub const DRM_IOCTL_ANE_PROG_LOAD: u32 =
    drm_iowr::<DrmAneProgLoad>(DRM_COMMAND_BASE + DRM_ANE_PROG_LOAD);
pub const DRM_IOCTL_ANE_PROC_CREATE: u32 =
    drm_iowr::<DrmAneProcCreate>(DRM_COMMAND_BASE + DRM_ANE_PROC_CREATE);
pub const DRM_IOCTL_ANE_EXEC: u32 = drm_iowr::<DrmAneExec>(DRM_COMMAND_BASE + DRM_ANE_EXEC);
pub const DRM_IOCTL_ANE_EXEC_LIST: u32 =
    drm_iowr::<DrmAneExecList>(DRM_COMMAND_BASE + DRM_ANE_EXEC_LIST);
pub const DRM_IOCTL_ANE_PROG_LOOKUP: u32 =
    drm_iowr::<DrmAneProgLookup>(DRM_COMMAND_BASE + DRM_ANE_PROG_LOOKUP);
pub const DRM_IOCTL_ANE_PROG_RELEASE: u32 =
    drm_iowr::<DrmAneProgRelease>(DRM_COMMAND_BASE + DRM_ANE_PROG_RELEASE);

pub const DRM_IOCTL_ANE_H16_LOAD: u32 =
    drm_iowr::<DrmAneH16Load>(DRM_COMMAND_BASE + DRM_ANE_H16_LOAD);
pub const DRM_IOCTL_ANE_H16_EXEC: u32 =
    drm_iow::<DrmAneH16Exec>(DRM_COMMAND_BASE + DRM_ANE_H16_EXEC);

pub const DRM_IOCTL_ANE_H18_ACCEL_CALL_IO: u32 =
    drm_iowr::<AneH18ResCallIo>(DRM_COMMAND_BASE + DRM_ANE_H18_ACCEL_CALL_IO);
pub const DRM_IOCTL_ANE_H18_ACCEL_CALL_MULTI_IO: u32 =
    drm_iowr::<AneH18ResCallMultiIo>(DRM_COMMAND_BASE + DRM_ANE_H18_ACCEL_CALL_MULTI_IO);
pub const DRM_IOCTL_ANE_H18_ACCEL_RETAIN: u32 =
    drm_iowr::<AneH18ResRetainReq>(DRM_COMMAND_BASE + DRM_ANE_H18_ACCEL_RETAIN);
pub const DRM_IOCTL_ANE_H18_ACCEL_CALL_ONE: u32 =
    drm_iowr::<AneH18ResOneReq>(DRM_COMMAND_BASE + DRM_ANE_H18_ACCEL_CALL_ONE);
pub const DRM_IOCTL_ANE_H18_ACCEL_FREE: u32 =
    drm_iowr::<AneH18ResOneReq>(DRM_COMMAND_BASE + DRM_ANE_H18_ACCEL_FREE);
pub const DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM: u32 =
    drm_iowr::<AneH18ResRetainMemReq>(DRM_COMMAND_BASE + DRM_ANE_H18_ACCEL_RETAIN_MEM);
pub const DRM_IOCTL_ANE_H18_ACCEL_CALLM: u32 =
    drm_iowr::<AneH18ResCallmIo>(DRM_COMMAND_BASE + DRM_ANE_H18_ACCEL_CALLM);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    const fn expected_ioc(dir: u32, ty: u32, nr: u32, size: u32) -> u32 {
        (dir << 30) | (size << 16) | (ty << 8) | nr
    }

    #[test]
    fn uapi_struct_sizes_and_offsets_match_linux_headers() {
        assert_eq!(size_of::<DrmVersion>(), 64);
        assert_eq!(offset_of!(DrmVersion, version_major), 0);
        assert_eq!(offset_of!(DrmVersion, version_minor), 4);
        assert_eq!(offset_of!(DrmVersion, version_patchlevel), 8);
        assert_eq!(offset_of!(DrmVersion, name_len), 16);
        assert_eq!(offset_of!(DrmVersion, name), 24);
        assert_eq!(offset_of!(DrmVersion, date_len), 32);
        assert_eq!(offset_of!(DrmVersion, date), 40);
        assert_eq!(offset_of!(DrmVersion, desc_len), 48);
        assert_eq!(offset_of!(DrmVersion, desc), 56);

        assert_eq!(size_of::<AneV3GetCaps>(), 32);
        assert_eq!(offset_of!(AneV3GetCaps, chip_family), 12);
        assert_eq!(offset_of!(AneV3GetCaps, exec_io_size), 24);

        assert_eq!(size_of::<DrmAneBoInit>(), 24);
        assert_eq!(offset_of!(DrmAneBoInit, size), 8);
        assert_eq!(offset_of!(DrmAneBoInit, offset), 16);

        assert_eq!(size_of::<DrmAneBoFree>(), 8);

        assert_eq!(size_of::<DrmAneSubmit>(), 152);
        assert_eq!(offset_of!(DrmAneSubmit, handles), 16);
        assert_eq!(offset_of!(DrmAneSubmit, btsp_handle), 144);

        assert_eq!(size_of::<DrmAneSubmitSync>(), 168);
        assert_eq!(offset_of!(DrmAneSubmitSync, flags), 152);
        assert_eq!(offset_of!(DrmAneSubmitSync, in_fence_fd), 156);
        assert_eq!(offset_of!(DrmAneSubmitSync, out_fence_fd), 160);

        assert_eq!(size_of::<DrmAneSubmitBatch>(), 16);

        assert_eq!(size_of::<DrmAneSection>(), 24);
        assert_eq!(offset_of!(DrmAneSection, size), 8);
        assert_eq!(offset_of!(DrmAneSection, offset), 16);

        assert_eq!(size_of::<DrmAneGenericBind>(), 24);
        assert_eq!(offset_of!(DrmAneGenericBind, ty), 8);
        assert_eq!(offset_of!(DrmAneGenericBind, size), 16);

        assert_eq!(size_of::<DrmAneProgLoad>(), 32);
        assert_eq!(offset_of!(DrmAneProgLoad, generic_ptr), 8);
        assert_eq!(offset_of!(DrmAneProgLoad, section_count), 16);
        assert_eq!(offset_of!(DrmAneProgLoad, prog_id_out), 24);

        assert_eq!(size_of::<DrmAneProcCreate>(), 8);

        assert_eq!(size_of::<DrmAneExecIo>(), 32);
        assert_eq!(offset_of!(DrmAneExecIo, dma), 16);
        assert_eq!(offset_of!(DrmAneExecIo, size), 24);

        assert_eq!(size_of::<DrmAneExec>(), 32);
        assert_eq!(offset_of!(DrmAneExec, io_ptr), 24);

        assert_eq!(size_of::<DrmAneExecList>(), 16);

        assert_eq!(size_of::<DrmAneProgLookup>(), 24);
        assert_eq!(offset_of!(DrmAneProgLookup, found_out), 16);
        assert_eq!(offset_of!(DrmAneProgLookup, prog_id_out), 20);

        assert_eq!(size_of::<DrmAneProgRelease>(), 12);
        assert_eq!(offset_of!(DrmAneProgRelease, held_out), 8);

        assert_eq!(size_of::<DrmAneH16Section>(), 16);
        assert_eq!(offset_of!(DrmAneH16Section, data_ptr), 8);

        assert_eq!(size_of::<DrmAneH16Load>(), 88);
        assert_eq!(offset_of!(DrmAneH16Load, sections_ptr), 16);
        assert_eq!(offset_of!(DrmAneH16Load, surface_count), 32);
        assert_eq!(offset_of!(DrmAneH16Load, surface_size), 40);
        assert_eq!(offset_of!(DrmAneH16Load, surface_direction), 72);

        assert_eq!(size_of::<DrmAneH16Buffer>(), 16);
        assert_eq!(size_of::<DrmAneH16Exec>(), 16);

        assert_eq!(size_of::<AneH18ResCallIo>(), 72);
        assert_eq!(offset_of!(AneH18ResCallIo, in_ptr), 32);
        assert_eq!(offset_of!(AneH18ResCallIo, latency_ns), 48);
        assert_eq!(offset_of!(AneH18ResCallIo, output_bytes), 64);

        assert_eq!(size_of::<AneH18ResBufDesc>(), 16);
        assert_eq!(offset_of!(AneH18ResBufDesc, ptr), 8);

        assert_eq!(size_of::<AneH18ResCallMultiIo>(), 304);
        assert_eq!(offset_of!(AneH18ResCallMultiIo, inputs), 24);
        assert_eq!(offset_of!(AneH18ResCallMultiIo, outputs), 152);
        assert_eq!(offset_of!(AneH18ResCallMultiIo, latency_ns), 280);
        assert_eq!(offset_of!(AneH18ResCallMultiIo, digest), 288);
        assert_eq!(offset_of!(AneH18ResCallMultiIo, reserved), 296);

        assert_eq!(size_of::<AneH18ResRetainReq>(), 128);
        assert_eq!(offset_of!(AneH18ResRetainReq, handle), 32);
        assert_eq!(offset_of!(AneH18ResRetainReq, name), 48);
        assert_eq!(offset_of!(AneH18ResRetainReq, reserved), 112);

        assert_eq!(size_of::<AneH18ResOneReq>(), 40);
        assert_eq!(offset_of!(AneH18ResOneReq, reserved), 32);

        assert_eq!(size_of::<AneH18ResRetainMemReq>(), 80);
        assert_eq!(offset_of!(AneH18ResRetainMemReq, prog_ptr), 48);
        assert_eq!(offset_of!(AneH18ResRetainMemReq, prog_size), 56);
        assert_eq!(offset_of!(AneH18ResRetainMemReq, reserved), 64);

        assert_eq!(size_of::<AneH18ResCallmIo>(), 168);
        assert_eq!(offset_of!(AneH18ResCallmIo, handles), 16);
        assert_eq!(offset_of!(AneH18ResCallmIo, latency_ns), 144);
        assert_eq!(offset_of!(AneH18ResCallmIo, done), 160);
    }

    #[test]
    fn uapi_ioctl_codes_match_linux_encoding() {
        let d = b'd' as u32;
        assert_eq!(DRM_IOCTL_VERSION, expected_ioc(3, d, 0x00, 64));
        assert_eq!(ANE_V3_GET_CAPS_IOCTL, expected_ioc(3, d, 0x40, 32));
        assert_eq!(DRM_IOCTL_ANE_BO_INIT, expected_ioc(3, d, 0x41, 24));
        assert_eq!(DRM_IOCTL_ANE_BO_FREE, expected_ioc(3, d, 0x42, 8));
        assert_eq!(DRM_IOCTL_ANE_SUBMIT, expected_ioc(3, d, 0x43, 152));
        assert_eq!(DRM_IOCTL_ANE_PROG_LOAD, expected_ioc(3, d, 0x44, 32));
        assert_eq!(DRM_IOCTL_ANE_PROC_CREATE, expected_ioc(3, d, 0x45, 8));
        assert_eq!(DRM_IOCTL_ANE_EXEC, expected_ioc(3, d, 0x46, 32));
        assert_eq!(DRM_IOCTL_ANE_PROG_LOOKUP, expected_ioc(3, d, 0x47, 24));
        assert_eq!(DRM_IOCTL_ANE_H16_LOAD, expected_ioc(3, d, 0x47, 88));
        assert_eq!(DRM_IOCTL_ANE_H16_EXEC, expected_ioc(1, d, 0x48, 16));
        assert_eq!(DRM_IOCTL_ANE_PROG_RELEASE, expected_ioc(3, d, 0x49, 12));
        assert_eq!(DRM_IOCTL_ANE_SUBMIT_SYNC, expected_ioc(3, d, 0x4b, 168));
        assert_eq!(DRM_IOCTL_ANE_SUBMIT_BATCH, expected_ioc(3, d, 0x4c, 16));
        assert_eq!(DRM_IOCTL_ANE_EXEC_LIST, expected_ioc(3, d, 0x4d, 16));

        assert_eq!(
            DRM_IOCTL_ANE_H18_ACCEL_CALL_IO,
            expected_ioc(3, d, 0x40, 72)
        );
        assert_eq!(
            DRM_IOCTL_ANE_H18_ACCEL_CALL_MULTI_IO,
            expected_ioc(3, d, 0x41, 304)
        );
        assert_eq!(
            DRM_IOCTL_ANE_H18_ACCEL_RETAIN,
            expected_ioc(3, d, 0x42, 128)
        );
        assert_eq!(
            DRM_IOCTL_ANE_H18_ACCEL_CALL_ONE,
            expected_ioc(3, d, 0x43, 40)
        );
        assert_eq!(DRM_IOCTL_ANE_H18_ACCEL_FREE, expected_ioc(3, d, 0x44, 40));
        assert_eq!(
            DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM,
            expected_ioc(3, d, 0x45, 80)
        );
        assert_eq!(DRM_IOCTL_ANE_H18_ACCEL_CALLM, expected_ioc(3, d, 0x46, 168));

        assert_eq!(drm_ane_h16_mmap_offset(0), 1u64 << 32);
        assert_eq!(drm_ane_h16_mmap_offset(3), 4u64 << 32);
    }
}
