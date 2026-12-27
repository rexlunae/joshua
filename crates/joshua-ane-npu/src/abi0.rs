//! Pure-Rust ABI 0 (M6 / H18) ANEP resident-call parser and Linux DRM ioctl
//! driver.
//!
//! Faithfully mirrors `joshuaswarren/omarchy-ane`'s `libane/ane_h18res.h` and
//! `libane/ane_h18res.c` in safe Rust.

use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use crate::drm::AneTransport;
use crate::uapi::{
    AneH18ResBufDesc, AneH18ResCallMultiIo, AneH18ResRetainMemReq, AneH18ResRetainReq,
    ANE_H18_RES_ABI_VERSION, ANE_H18_RES_MAX_PROG_BLOB, ANE_H18_RES_MAX_USER_IO,
};

pub const ANE_H18RES_MAX_SEC: usize = 16;
pub const ANE_H18RES_MAX_IO: usize = ANE_H18_RES_MAX_USER_IO;

pub const ANEP_MAGIC: u32 = 0x5045_4e41; // "ANEP" little-endian
pub const ANEP_CONST_BYTES: u64 = 0x4000;
pub const ANEP_HEADER_SIZE: usize = 0x20;
pub const ANEP_REC_SIZE: usize = 0x20;
pub const ANEP_MAX_BLOB: usize = ANE_H18_RES_MAX_PROG_BLOB;
/// Record-count caps matching the kernel parser in `ane_h18_main.c`.
pub const ANEP_MAX_SECS: u32 = 9;
pub const ANEP_MAX_IOS: u32 = 16;

pub const RES_BUFS_BASE: u64 = 0x3000_0000;
pub const RES_TEXT_CONST: u32 = 0x140;

const TILE_ALIGN: u64 = 0x4000;
const TEXT_ALIGN: u64 = 0x8000;
const TEXT_CONST_ALIGN: u64 = 0x80;
const MAX_FW_NAME_LEN: usize = 63;
const FW_DIR: &str = "/lib/firmware/";

fn rd_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..)
        .and_then(|s| s.get(..4))
        .ok_or_else(|| format!("ANEP truncated reading u32 at offset {off:#x}"))?;
    let bytes: [u8; 4] = slice
        .try_into()
        .map_err(|_| format!("ANEP short u32 at offset {off:#x}"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn rd_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let slice = buf
        .get(off..)
        .and_then(|s| s.get(..8))
        .ok_or_else(|| format!("ANEP truncated reading u64 at offset {off:#x}"))?;
    let bytes: [u8; 8] = slice
        .try_into()
        .map_err(|_| format!("ANEP short u64 at offset {off:#x}"))?;
    Ok(u64::from_le_bytes(bytes))
}

fn wr_u64(buf: &mut [u8], off: usize, value: u64) -> Result<(), String> {
    let dst = buf
        .get_mut(off..)
        .and_then(|s| s.get_mut(..8))
        .ok_or_else(|| format!("ANEP write u64 out of bounds at offset {off:#x}"))?;
    dst.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn align_up(v: u64, align: u64) -> Result<u64, String> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    v.checked_add(mask)
        .map(|n| n & !mask)
        .ok_or_else(|| format!("ANEP alignment overflow for value {v:#x} align {align:#x}"))
}

fn parse_anep_header(bytes: &[u8]) -> Result<(u32, u32), String> {
    if bytes.len() < ANEP_HEADER_SIZE {
        return Err(format!(
            "ANEP pack truncated: got {} bytes, need at least {ANEP_HEADER_SIZE}",
            bytes.len()
        ));
    }
    if bytes.len() > ANEP_MAX_BLOB {
        return Err(format!(
            "ANEP pack size {} exceeds maximum {ANEP_MAX_BLOB}",
            bytes.len()
        ));
    }
    let magic = rd_u32(bytes, 0)?;
    if magic != ANEP_MAGIC {
        return Err(format!(
            "invalid ANEP magic {magic:#010x} (expected {ANEP_MAGIC:#010x})"
        ));
    }
    let declared_size = rd_u64(bytes, 16)?;
    if declared_size != bytes.len() as u64 {
        return Err(format!(
            "ANEP declared size {declared_size} does not match blob length {}",
            bytes.len()
        ));
    }
    let nsec = rd_u32(bytes, 8)?;
    let nio = rd_u32(bytes, 12)?;
    if nsec == 0 || nsec > ANEP_MAX_SECS || nio == 0 || nio > ANEP_MAX_IOS {
        return Err(format!(
            "invalid ANEP record counts: nsec={nsec} (1..={ANEP_MAX_SECS}), nio={nio} (1..={ANEP_MAX_IOS})"
        ));
    }
    let table_bytes = (nsec as usize)
        .checked_add(nio as usize)
        .and_then(|n| n.checked_mul(ANEP_REC_SIZE))
        .and_then(|n| n.checked_add(ANEP_HEADER_SIZE))
        .ok_or_else(|| "ANEP table size overflow".to_string())?;
    if table_bytes > bytes.len() {
        return Err(format!(
            "ANEP table ({table_bytes} bytes) exceeds blob length {}",
            bytes.len()
        ));
    }
    Ok((nsec, nio))
}

fn is_retain_fallback_err(msg: &str) -> bool {
    msg.contains("os error 1)")
        || msg.contains("os error 2)")
        || msg.contains("Operation not permitted")
        || msg.contains("No such file or directory")
}

fn matching_fw_name(path: Option<&Path>, anep_bytes: &[u8], fw_dir: &Path) -> Option<[u8; 64]> {
    let file_name = path?.file_name()?;
    let name_bytes = file_name.as_bytes();
    if name_bytes.is_empty() || name_bytes.len() > MAX_FW_NAME_LEN || name_bytes.contains(&0) {
        return None;
    }
    let file = std::fs::File::open(fw_dir.join(file_name)).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() != anep_bytes.len() as u64 {
        return None;
    }
    let limit = (anep_bytes.len() as u64).checked_add(1)?;
    let mut fw_bytes = Vec::new();
    file.take(limit).read_to_end(&mut fw_bytes).ok()?;
    if fw_bytes != anep_bytes {
        return None;
    }
    let mut name = [0u8; 64];
    name[..name_bytes.len()].copy_from_slice(name_bytes);
    Some(name)
}

fn validate_surface_size(size: u64, label: &str) -> Result<usize, String> {
    let sz_u32 = u32::try_from(size)
        .map_err(|_| format!("ANEP {label} surface size {size} exceeds u32::MAX"))?;
    let sz = usize::try_from(sz_u32)
        .map_err(|_| format!("ANEP {label} surface size {size} overflows usize"))?;
    isize::try_from(sz)
        .map_err(|_| format!("ANEP {label} surface size {size} exceeds isize::MAX"))?;
    Ok(sz)
}

fn alloc_stage(size: u64, label: &str) -> Result<Vec<u8>, String> {
    let sz = validate_surface_size(size, label)?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(sz)
        .map_err(|e| format!("failed to allocate ANEP {label} staging ({sz} bytes): {e}"))?;
    buf.resize(sz, 0);
    Ok(buf)
}

/// One IO surface entry extracted from an ANEP container's IO table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnepSurface {
    pub id: u32,
    pub size: u64,
    /// `true` when `dir == 0 && dsize > 0` in the ANEP IO table.
    pub embedded: bool,
}

/// Device IOVA link layout derived from an ANEP pack's IO ladder and sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResLayout {
    pub bufs: u64,
    pub text: u64,
    pub kern: u64,
    pub text_const: u32,
    pub kern_slot: u32,
}

/// Parsed ANEP container metadata (sections and ordered `src`/`dst` surfaces).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnepPack {
    pub src: Vec<AnepSurface>,
    pub dst: Vec<AnepSurface>,
    pub io_ladder: u64,
    pub sec_size: [u64; ANE_H18RES_MAX_SEC],
}

impl AnepPack {
    /// Returns `true` if any input surface (`dir == 0`) carries embedded data.
    pub fn has_embedded_input(&self) -> bool {
        self.src.iter().any(|s| s.embedded)
    }

    /// Derive the H18 resident-call IOVA layout from this pack.
    pub fn derive_layout(&self) -> Result<ResLayout, String> {
        let kern_slot = u32::from(self.sec_size[2] > ANEP_CONST_BYTES);
        let ladder_end = RES_BUFS_BASE
            .checked_add(self.io_ladder)
            .ok_or_else(|| "ANEP IO ladder overflows device address space".to_string())?;
        let text = align_up(ladder_end, TEXT_ALIGN)?;

        // Kernel appends the 0x4000 const window inside the text surface at
        // `text_const` and rejects `text_const < sec_size[3]`.
        let sec3 = self.sec_size[3];
        if sec3 > TEXT_ALIGN - ANEP_CONST_BYTES {
            return Err(format!(
                "ANEP task stream size ({sec3:#x}) exceeds const window limit ({:#x})",
                TEXT_ALIGN - ANEP_CONST_BYTES
            ));
        }
        let text_const_u64 = if sec3 <= RES_TEXT_CONST as u64 {
            RES_TEXT_CONST as u64
        } else {
            align_up(sec3, TEXT_CONST_ALIGN)?
        };
        let text_const_end = text_const_u64
            .checked_add(ANEP_CONST_BYTES)
            .ok_or_else(|| "ANEP text_const + const window overflow".to_string())?;
        if text_const_end > TEXT_ALIGN {
            return Err(format!(
                "ANEP text_const ({text_const_u64:#x}) + const window exceeds {TEXT_ALIGN:#x}"
            ));
        }
        let text_const = u32::try_from(text_const_u64)
            .map_err(|_| format!("ANEP text_const {text_const_u64:#x} overflows u32"))?;

        let kern = if kern_slot != 0 {
            let kern_off = align_up(sec3, TEXT_ALIGN)?;
            text.checked_add(kern_off)
                .ok_or_else(|| "ANEP kernel IOVA overflows u64".to_string())?
        } else {
            0
        };

        Ok(ResLayout {
            bufs: RES_BUFS_BASE,
            text,
            kern,
            text_const,
            kern_slot,
        })
    }
}

/// Parse and validate an ANEP container header, section table, and IO table.
pub fn parse_anep(bytes: &[u8]) -> Result<AnepPack, String> {
    let (nsec, nio) = parse_anep_header(bytes)?;

    let mut sec_size = [0u64; ANE_H18RES_MAX_SEC];
    for i in 0..(nsec as usize) {
        let r = ANEP_HEADER_SIZE + i * ANEP_REC_SIZE;
        let sid = rd_u32(bytes, r)?;
        let sz = rd_u64(bytes, r + 8)?;
        if let Some(slot) = sec_size.get_mut(sid as usize) {
            *slot = sz;
        }
    }

    let mut src = Vec::new();
    let mut dst = Vec::new();
    let mut io_ladder = 0u64;
    for i in 0..(nio as usize) {
        let r = ANEP_HEADER_SIZE + ((nsec as usize) + i) * ANEP_REC_SIZE;
        let id = rd_u32(bytes, r)?;
        let dir = rd_u32(bytes, r + 4)?;
        let size = rd_u64(bytes, r + 8)?;
        let dsize = rd_u64(bytes, r + 24)?;
        if size == 0 || dir > 1 {
            return Err(format!(
                "invalid ANEP IO record {i}: dir={dir}, size={size}"
            ));
        }
        let aligned = align_up(size, TILE_ALIGN)?;
        io_ladder = io_ladder
            .checked_add(aligned)
            .ok_or_else(|| format!("ANEP IO ladder overflow at record {i}"))?;
        if dir == 0 {
            if src.len() >= ANE_H18RES_MAX_IO {
                return Err(format!(
                    "ANEP pack has more than {ANE_H18RES_MAX_IO} input surfaces"
                ));
            }
            src.push(AnepSurface {
                id,
                size,
                embedded: dsize != 0,
            });
        } else {
            if dst.len() >= ANE_H18RES_MAX_IO {
                return Err(format!(
                    "ANEP pack has more than {ANE_H18RES_MAX_IO} output surfaces"
                ));
            }
            dst.push(AnepSurface {
                id,
                size,
                embedded: false,
            });
        }
    }

    Ok(AnepPack {
        src,
        dst,
        io_ladder,
        sec_size,
    })
}

/// Zero `(doff, dsize)` on every embedded input (`dir == 0 && dsize > 0`) record
/// so the bound-call ABI (`CALL_MULTI_IO`) can bind those surfaces after
/// `RETAIN_MEM`.
pub fn unembed_inputs(blob: &mut [u8]) -> Result<(), String> {
    let (nsec, nio) = parse_anep_header(blob)?;
    for i in 0..(nio as usize) {
        let r = ANEP_HEADER_SIZE + ((nsec as usize) + i) * ANEP_REC_SIZE;
        if rd_u32(blob, r + 4)? == 0 && rd_u64(blob, r + 24)? != 0 {
            wr_u64(blob, r + 16, 0)?;
            wr_u64(blob, r + 24, 0)?;
        }
    }
    Ok(())
}

fn retain_pack(
    transport: &dyn AneTransport,
    anep_bytes: &[u8],
    path: Option<&Path>,
    fw_dir: &Path,
    pack: &mut AnepPack,
    layout: &ResLayout,
) -> Result<u64, String> {
    let embedded = pack.has_embedded_input();
    if !embedded {
        if let Some(name) = matching_fw_name(path, anep_bytes, fw_dir) {
            let mut req = AneH18ResRetainReq {
                version: ANE_H18_RES_ABI_VERSION,
                flags: 0,
                iova_bufs: layout.bufs,
                iova_text: layout.text,
                iova_kern: layout.kern,
                handle: 0,
                text_const: layout.text_const,
                kern_slot: layout.kern_slot,
                name,
                reserved: [0u64; 2],
            };
            match transport.h18_retain(&mut req) {
                Ok(()) => return Ok(req.handle),
                Err(err) if is_retain_fallback_err(&err) => {}
                Err(err) => return Err(format!("H18 RETAIN failed: {err}")),
            }
        }
    }

    let mut unembedded;
    let blob: &[u8] = if embedded {
        unembedded = Vec::new();
        unembedded
            .try_reserve_exact(anep_bytes.len())
            .map_err(|e| format!("failed to allocate ANEP un-embed buffer: {e}"))?;
        unembedded.extend_from_slice(anep_bytes);
        unembed_inputs(&mut unembedded)?;
        &unembedded
    } else {
        anep_bytes
    };

    let mut req = AneH18ResRetainMemReq {
        version: ANE_H18_RES_ABI_VERSION,
        flags: 0,
        iova_bufs: layout.bufs,
        iova_text: layout.text,
        iova_kern: layout.kern,
        handle: 0,
        text_const: layout.text_const,
        kern_slot: layout.kern_slot,
        prog_ptr: blob.as_ptr() as u64,
        prog_size: blob.len() as u64,
        reserved: [0u64; 2],
    };
    // SAFETY: `blob` (`unembedded` or `anep_bytes`) remains alive and
    // unmodified for the entire duration of `h18_retain_mem`.
    let res = unsafe { transport.h18_retain_mem(&mut req) };
    if let Err(err) = res {
        if err.contains("os error 1)") || err.contains("Operation not permitted") {
            return Err(format!(
                "H18 RETAIN_MEM failed (pack is not staged under {FW_DIR} and RETAIN_MEM needs CAP_SYS_ADMIN): {err}"
            ));
        }
        return Err(format!("H18 RETAIN_MEM failed: {err}"));
    }
    if embedded {
        for surf in &mut pack.src {
            surf.embedded = false;
        }
    }
    Ok(req.handle)
}

/// RAII owner for a retained H18 resident-call handle.
///
/// Calls `transport.h18_free(handle)` on drop before `transport` drops and
/// closes the DRM file descriptor.
struct RetainedHandle {
    handle: u64,
    transport: Box<dyn AneTransport>,
}

impl Drop for RetainedHandle {
    fn drop(&mut self) {
        if self.handle != 0 {
            let _ = self.transport.h18_free(self.handle);
        }
    }
}

/// Loaded ABI 0 (M6 / H18) resident-call ANEP program with persistent host
/// staging buffers.
pub struct Abi0Program {
    pack: AnepPack,
    layout: ResLayout,
    in_stage: Vec<Option<Vec<u8>>>,
    out_stage: Vec<Vec<u8>>,
    latency_ns: u64,
    digest: u64,
    retained: RetainedHandle,
}

impl Abi0Program {
    /// Parse `anep_bytes`, derive its IOVA layout, retain it via firmware
    /// basename `RETAIN` (when byte-identical under `/lib/firmware/` and free
    /// of embedded inputs) or un-embedded `RETAIN_MEM`, and allocate persistent
    /// staging buffers.
    pub fn open(
        transport: Box<dyn AneTransport>,
        anep_bytes: &[u8],
        path: Option<&Path>,
    ) -> Result<Self, String> {
        Self::open_with_fw_dir(transport, anep_bytes, path, Path::new(FW_DIR))
    }

    fn open_with_fw_dir(
        transport: Box<dyn AneTransport>,
        anep_bytes: &[u8],
        path: Option<&Path>,
        fw_dir: &Path,
    ) -> Result<Self, String> {
        let mut pack = parse_anep(anep_bytes)?;
        let layout = pack.derive_layout()?;

        // Validate every surface fits in CALL_MULTI_IO's u32 length and host
        // address space before retaining a kernel engine slot.
        for surf in &pack.src {
            validate_surface_size(surf.size, "input")?;
        }
        for surf in &pack.dst {
            validate_surface_size(surf.size, "output")?;
        }

        let handle = retain_pack(&*transport, anep_bytes, path, fw_dir, &mut pack, &layout)?;
        let retained = RetainedHandle { handle, transport };

        // Any failure past this point automatically drops `retained`, freeing
        // the kernel handle before closing the DRM fd.
        let mut in_stage = Vec::with_capacity(pack.src.len());
        for surf in &pack.src {
            if surf.embedded {
                in_stage.push(None);
            } else {
                in_stage.push(Some(alloc_stage(surf.size, "input")?));
            }
        }
        let mut out_stage = Vec::with_capacity(pack.dst.len());
        for surf in &pack.dst {
            out_stage.push(alloc_stage(surf.size, "output")?);
        }

        Ok(Self {
            pack,
            layout,
            in_stage,
            out_stage,
            latency_ns: 0,
            digest: 0,
            retained,
        })
    }

    pub fn pack(&self) -> &AnepPack {
        &self.pack
    }

    pub fn layout(&self) -> &ResLayout {
        &self.layout
    }

    pub fn src_count(&self) -> u32 {
        self.pack.src.len() as u32
    }

    pub fn dst_count(&self) -> u32 {
        self.pack.dst.len() as u32
    }

    pub fn src_size(&self, idx: u32) -> u64 {
        self.pack.src.get(idx as usize).map(|s| s.size).unwrap_or(0)
    }

    pub fn dst_size(&self, idx: u32) -> u64 {
        self.pack.dst.get(idx as usize).map(|d| d.size).unwrap_or(0)
    }

    pub fn src_mut(&mut self, idx: u32) -> Option<&mut [u8]> {
        if self.pack.src.get(idx as usize)?.embedded {
            return None;
        }
        self.in_stage
            .get_mut(idx as usize)?
            .as_mut()
            .map(Vec::as_mut_slice)
    }

    pub fn dst_slice(&self, idx: u32) -> Option<&[u8]> {
        self.out_stage.get(idx as usize).map(Vec::as_slice)
    }

    pub fn last_latency_ns(&self) -> u64 {
        self.latency_ns
    }

    pub fn last_digest(&self) -> u64 {
        self.digest
    }

    /// Execute the retained program via `DRM_IOCTL_ANE_H18_ACCEL_CALL_MULTI_IO`,
    /// preserving staged input bytes across calls and updating output staging,
    /// `last_latency_ns()`, and `last_digest()`.
    ///
    /// Single-direction packs (zero non-embedded inputs or zero outputs) require
    /// `DRM_IOCTL_ANE_H18_ACCEL_CALL_ONE`, which is not exposed on `AneTransport`.
    pub fn exec(&mut self) -> Result<(), String> {
        let mut req = AneH18ResCallMultiIo {
            version: ANE_H18_RES_ABI_VERSION,
            flags: 0,
            handle: self.retained.handle,
            ..Default::default()
        };

        let mut n_in = 0usize;
        for (surf, stage) in self.pack.src.iter().zip(self.in_stage.iter()) {
            if surf.embedded {
                continue;
            }
            let Some(buf) = stage.as_deref() else {
                continue;
            };
            let len = u32::try_from(buf.len()).map_err(|_| {
                format!(
                    "input surface {} length {} overflows u32",
                    surf.id,
                    buf.len()
                )
            })?;
            let slot = req
                .inputs
                .get_mut(n_in)
                .ok_or_else(|| "H18 CALL_MULTI_IO input array overflow".to_string())?;
            *slot = AneH18ResBufDesc {
                surface_id: surf.id,
                len,
                ptr: buf.as_ptr() as u64,
            };
            n_in += 1;
        }

        let mut n_out = 0usize;
        for (surf, buf) in self.pack.dst.iter().zip(self.out_stage.iter_mut()) {
            let len = u32::try_from(buf.len()).map_err(|_| {
                format!(
                    "output surface {} length {} overflows u32",
                    surf.id,
                    buf.len()
                )
            })?;
            let slot = req
                .outputs
                .get_mut(n_out)
                .ok_or_else(|| "H18 CALL_MULTI_IO output array overflow".to_string())?;
            *slot = AneH18ResBufDesc {
                surface_id: surf.id,
                len,
                ptr: buf.as_mut_ptr() as u64,
            };
            n_out += 1;
        }

        if n_in == 0 || n_out == 0 {
            return Err(
                "H18 single-direction ANEP packs require CALL_ONE, which is not exposed on AneTransport"
                    .into(),
            );
        }

        req.in_count = n_in as u32;
        req.out_count = n_out as u32;

        // SAFETY: Every active `req.inputs[..n_in]` and `req.outputs[..n_out]`
        // points into a distinct `Vec<u8>` owned by `self` (exclusively borrowed
        // via `&mut self`) that remains alive and un-reallocated for the ioctl.
        unsafe { self.retained.transport.h18_call_multi_io(&mut req)? };

        self.latency_ns = req.latency_ns;
        self.digest = req.digest;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drm::{DrmVersionInfo, MappedRegion};
    use crate::uapi::{
        AneH18ResCallMultiIo, AneH18ResRetainMemReq, AneH18ResRetainReq, AneV3GetCaps,
        DrmAneBoInit, DrmAneExec, DrmAneH16Exec, DrmAneH16Load, DrmAneProgLoad, DrmAneSubmit,
        DrmAneSubmitSync, ANE_H18_RES_ABI_VERSION,
    };
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    struct AnepSecSpec {
        id: u32,
        size: u64,
    }

    struct AnepIoSpec {
        id: u32,
        dir: u32,
        size: u64,
        doff: u64,
        dsize: u64,
    }

    fn build_anep(secs: &[AnepSecSpec], ios: &[AnepIoSpec], payload: &[u8]) -> Vec<u8> {
        let header_and_table = ANEP_HEADER_SIZE + (secs.len() + ios.len()) * ANEP_REC_SIZE;
        let total_size = header_and_table + payload.len();
        let mut buf = vec![0u8; total_size];

        buf[0..4].copy_from_slice(&ANEP_MAGIC.to_le_bytes());
        buf[8..12].copy_from_slice(&(secs.len() as u32).to_le_bytes());
        buf[12..16].copy_from_slice(&(ios.len() as u32).to_le_bytes());
        buf[16..24].copy_from_slice(&(total_size as u64).to_le_bytes());

        for (i, sec) in secs.iter().enumerate() {
            let r = ANEP_HEADER_SIZE + i * ANEP_REC_SIZE;
            buf[r..r + 4].copy_from_slice(&sec.id.to_le_bytes());
            buf[r + 8..r + 16].copy_from_slice(&sec.size.to_le_bytes());
        }

        for (i, io) in ios.iter().enumerate() {
            let r = ANEP_HEADER_SIZE + (secs.len() + i) * ANEP_REC_SIZE;
            buf[r..r + 4].copy_from_slice(&io.id.to_le_bytes());
            buf[r + 4..r + 8].copy_from_slice(&io.dir.to_le_bytes());
            buf[r + 8..r + 16].copy_from_slice(&io.size.to_le_bytes());
            buf[r + 16..r + 24].copy_from_slice(&io.doff.to_le_bytes());
            buf[r + 24..r + 32].copy_from_slice(&io.dsize.to_le_bytes());
        }

        buf[header_and_table..].copy_from_slice(payload);
        buf
    }

    fn rd_u64_le(buf: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    #[derive(Clone, Debug)]
    struct CapturedIoCall {
        version: u32,
        handle: u64,
        inputs: Vec<(u32, Vec<u8>)>,
        outputs: Vec<(u32, usize)>,
    }

    #[derive(Default)]
    struct MockState {
        events: Vec<String>,
        retain_reqs: Vec<AneH18ResRetainReq>,
        retain_mem_reqs: Vec<(AneH18ResRetainMemReq, Vec<u8>)>,
        multi_io_calls: Vec<CapturedIoCall>,
        freed_handles: Vec<u64>,
        retain_err: Option<String>,
        retain_mem_err: Option<String>,
        next_handle: u64,
        exec_count: u64,
    }

    struct MockTransport {
        state: Arc<Mutex<MockState>>,
    }

    impl Drop for MockTransport {
        fn drop(&mut self) {
            self.state
                .lock()
                .unwrap()
                .events
                .push("transport_drop".into());
        }
    }

    impl AneTransport for MockTransport {
        fn version(&self) -> Result<DrmVersionInfo, String> {
            Ok(DrmVersionInfo {
                major: 0,
                minor: 0,
                patchlevel: 0,
                name: "ane_h18".into(),
            })
        }
        fn get_caps(&self) -> Result<AneV3GetCaps, String> {
            unimplemented!()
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
        fn h18_retain(&self, req: &mut AneH18ResRetainReq) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            st.events.push("h18_retain".into());
            st.retain_reqs.push(*req);
            if let Some(err) = st.retain_err.clone() {
                return Err(err);
            }
            st.next_handle += 1;
            req.handle = st.next_handle;
            Ok(())
        }
        unsafe fn h18_retain_mem(&self, req: &mut AneH18ResRetainMemReq) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            st.events.push("h18_retain_mem".into());
            let blob =
                std::slice::from_raw_parts(req.prog_ptr as *const u8, req.prog_size as usize)
                    .to_vec();
            st.retain_mem_reqs.push((*req, blob));
            if let Some(err) = st.retain_mem_err.clone() {
                return Err(err);
            }
            st.next_handle += 1;
            req.handle = st.next_handle;
            Ok(())
        }
        unsafe fn h18_call_multi_io(&self, req: &mut AneH18ResCallMultiIo) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            st.events.push("h18_call_multi_io".into());
            st.exec_count += 1;
            let call_num = st.exec_count;

            let mut inputs = Vec::new();
            for i in 0..req.in_count as usize {
                let d = req.inputs[i];
                let bytes = std::slice::from_raw_parts(d.ptr as *const u8, d.len as usize).to_vec();
                inputs.push((d.surface_id, bytes));
            }
            let mut outputs = Vec::new();
            for i in 0..req.out_count as usize {
                let d = req.outputs[i];
                let out = std::slice::from_raw_parts_mut(d.ptr as *mut u8, d.len as usize);
                for (j, slot) in out.iter_mut().enumerate() {
                    let src_byte = inputs
                        .first()
                        .and_then(|(_, b)| b.get(j))
                        .copied()
                        .unwrap_or(0);
                    *slot = src_byte.wrapping_add(call_num as u8).wrapping_add(i as u8);
                }
                outputs.push((d.surface_id, d.len as usize));
            }
            st.multi_io_calls.push(CapturedIoCall {
                version: req.version,
                handle: req.handle,
                inputs,
                outputs,
            });
            req.latency_ns = 1_000 * call_num;
            req.digest = 0xfeed_0000 + call_num;
            Ok(())
        }
        fn h18_free(&self, handle: u64) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            st.events.push(format!("h18_free:{handle}"));
            st.freed_handles.push(handle);
            Ok(())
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

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let id = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "joshua_abi0_test_{}_{}_{}",
                std::process::id(),
                tag,
                id
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn parse_anep_plain_extracts_src_dst_and_layout() {
        let secs = [
            AnepSecSpec {
                id: 2,
                size: 0x4000,
            },
            AnepSecSpec { id: 3, size: 0x100 },
            AnepSecSpec {
                id: 99,
                size: 0x555,
            }, // ignored (>= ANE_H18RES_MAX_SEC)
        ];
        let ios = [
            AnepIoSpec {
                id: 10,
                dir: 0,
                size: 0x100,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 20,
                dir: 1,
                size: 0x5000,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 11,
                dir: 0,
                size: 0x4000,
                doff: 0,
                dsize: 0,
            },
        ];
        let blob = build_anep(&secs, &ios, &[]);
        let pack = parse_anep(&blob).expect("valid plain ANEP pack");

        assert_eq!(pack.src.len(), 2);
        assert_eq!(
            pack.src[0],
            AnepSurface {
                id: 10,
                size: 0x100,
                embedded: false
            }
        );
        assert_eq!(
            pack.src[1],
            AnepSurface {
                id: 11,
                size: 0x4000,
                embedded: false
            }
        );
        assert_eq!(pack.dst.len(), 1);
        assert_eq!(
            pack.dst[0],
            AnepSurface {
                id: 20,
                size: 0x5000,
                embedded: false
            }
        );
        assert!(!pack.has_embedded_input());
        assert_eq!(pack.sec_size[2], 0x4000);
        assert_eq!(pack.sec_size[3], 0x100);
        assert_eq!(pack.io_ladder, 0x4000 + 0x8000 + 0x4000);

        let layout = pack.derive_layout().expect("valid layout");
        assert_eq!(layout.bufs, RES_BUFS_BASE);
        assert_eq!(layout.text, RES_BUFS_BASE + 0x10000);
        assert_eq!(layout.text_const, RES_TEXT_CONST);
        assert_eq!(layout.kern_slot, 0);
        assert_eq!(layout.kern, 0);
    }

    #[test]
    fn parse_anep_large_text_and_kern_slot_layout() {
        let secs = [
            AnepSecSpec {
                id: 2,
                size: 0x4001,
            },
            AnepSecSpec { id: 3, size: 0x24c },
        ];
        let ios = [
            AnepIoSpec {
                id: 1,
                dir: 0,
                size: 0x4000,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 2,
                dir: 1,
                size: 0x4000,
                doff: 0,
                dsize: 0,
            },
        ];
        let blob = build_anep(&secs, &ios, &[]);
        let pack = parse_anep(&blob).unwrap();
        let layout = pack.derive_layout().unwrap();

        assert_eq!(layout.text, RES_BUFS_BASE + 0x8000);
        assert_eq!(layout.text_const, 0x280);
        assert_eq!(layout.kern_slot, 1);
        assert_eq!(layout.kern, layout.text + 0x8000);
    }

    #[test]
    fn parse_anep_embedded_input_marks_only_src_with_dsize() {
        let secs = [AnepSecSpec { id: 3, size: 0x80 }];
        let ios = [
            AnepIoSpec {
                id: 5,
                dir: 0,
                size: 64,
                doff: 0x80,
                dsize: 64,
            },
            AnepIoSpec {
                id: 6,
                dir: 0,
                size: 64,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 7,
                dir: 1,
                size: 64,
                doff: 0xc0,
                dsize: 32,
            },
        ];
        let blob = build_anep(&secs, &ios, &[0xaa; 96]);
        let pack = parse_anep(&blob).unwrap();

        assert!(pack.has_embedded_input());
        assert!(pack.src[0].embedded);
        assert!(!pack.src[1].embedded);
        assert!(!pack.dst[0].embedded);
    }

    #[test]
    fn parse_anep_rejects_malformed_and_overflowing_packs() {
        assert!(parse_anep(&[]).is_err());
        assert!(parse_anep(&[0u8; 31]).is_err());

        let secs = [AnepSecSpec { id: 3, size: 0x80 }];
        let ios = [AnepIoSpec {
            id: 1,
            dir: 0,
            size: 16,
            doff: 0,
            dsize: 0,
        }];

        // Bad magic
        let mut bad_magic = build_anep(&secs, &ios, &[]);
        bad_magic[0] ^= 1;
        assert!(parse_anep(&bad_magic).is_err());

        // Mismatched total size header
        let mut bad_size = build_anep(&secs, &ios, &[]);
        bad_size[16..24].copy_from_slice(&999u64.to_le_bytes());
        assert!(parse_anep(&bad_size).is_err());

        // nsec == 0 / nsec > ANEP_MAX_SECS / nio == 0 / nio > ANEP_MAX_IOS
        for (nsec, nio) in [
            (0u32, 1u32),
            (ANEP_MAX_SECS + 1, 1),
            (1, 0),
            (1, ANEP_MAX_IOS + 1),
        ] {
            let mut hdr = vec![0u8; ANEP_HEADER_SIZE];
            hdr[0..4].copy_from_slice(&ANEP_MAGIC.to_le_bytes());
            hdr[8..12].copy_from_slice(&nsec.to_le_bytes());
            hdr[12..16].copy_from_slice(&nio.to_le_bytes());
            hdr[16..24].copy_from_slice(&(ANEP_HEADER_SIZE as u64).to_le_bytes());
            assert!(parse_anep(&hdr).is_err());
        }

        // Truncated table
        let mut trunc = build_anep(&secs, &ios, &[]);
        trunc.pop();
        let new_len = trunc.len() as u64;
        trunc[16..24].copy_from_slice(&new_len.to_le_bytes());
        assert!(parse_anep(&trunc).is_err());

        // Invalid dir
        let bad_dir = build_anep(
            &secs,
            &[AnepIoSpec {
                id: 1,
                dir: 2,
                size: 16,
                doff: 0,
                dsize: 0,
            }],
            &[],
        );
        assert!(parse_anep(&bad_dir).is_err());

        // Zero io size
        let zero_sz = build_anep(
            &secs,
            &[AnepIoSpec {
                id: 1,
                dir: 0,
                size: 0,
                doff: 0,
                dsize: 0,
            }],
            &[],
        );
        assert!(parse_anep(&zero_sz).is_err());

        // io.size overflowing align_up
        let huge_sz = build_anep(
            &secs,
            &[AnepIoSpec {
                id: 1,
                dir: 0,
                size: u64::MAX - 0x3ffe,
                doff: 0,
                dsize: 0,
            }],
            &[],
        );
        assert!(parse_anep(&huge_sz).is_err());

        // io_ladder overflowing u64 across two records
        let ladder_ovf = build_anep(
            &secs,
            &[
                AnepIoSpec {
                    id: 1,
                    dir: 0,
                    size: u64::MAX - 0x7fff,
                    doff: 0,
                    dsize: 0,
                },
                AnepIoSpec {
                    id: 2,
                    dir: 1,
                    size: 0x8000,
                    doff: 0,
                    dsize: 0,
                },
            ],
            &[],
        );
        assert!(parse_anep(&ladder_ovf).is_err());

        // More than 8 src surfaces
        let nine_src: Vec<_> = (0..9)
            .map(|i| AnepIoSpec {
                id: i,
                dir: 0,
                size: 16,
                doff: 0,
                dsize: 0,
            })
            .collect();
        assert!(parse_anep(&build_anep(&secs, &nine_src, &[])).is_err());

        // More than 8 dst surfaces
        let nine_dst: Vec<_> = (0..9)
            .map(|i| AnepIoSpec {
                id: i,
                dir: 1,
                size: 16,
                doff: 0,
                dsize: 0,
            })
            .collect();
        assert!(parse_anep(&build_anep(&secs, &nine_dst, &[])).is_err());

        // Task stream too large for const window layout
        let big_text = build_anep(
            &[AnepSecSpec {
                id: 3,
                size: 0x4001,
            }],
            &ios,
            &[],
        );
        assert!(parse_anep(&big_text).unwrap().derive_layout().is_err());

        // unembed_inputs must not panic on malformed slices
        let mut short = vec![0u8; 4];
        assert!(unembed_inputs(&mut short).is_err());
        assert!(unembed_inputs(&mut bad_magic).is_err());
    }

    #[test]
    fn abi0_open_embedded_unembeds_before_retain_mem_and_skips_name_retain() {
        let secs = [AnepSecSpec { id: 3, size: 0x100 }];
        let payload_off = (ANEP_HEADER_SIZE + 4 * ANEP_REC_SIZE) as u64;
        let ios = [
            AnepIoSpec {
                id: 10,
                dir: 0,
                size: 32,
                doff: payload_off,
                dsize: 32,
            },
            AnepIoSpec {
                id: 11,
                dir: 0,
                size: 16,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 20,
                dir: 1,
                size: 32,
                doff: payload_off + 32,
                dsize: 16,
            },
        ];
        let blob = build_anep(&secs, &ios, &[0x55; 48]);

        // Even when byte-identical under fw_dir, embedded inputs must use RETAIN_MEM.
        let tmp = TempDir::new("embedded");
        let fw_file = tmp.0.join("model.anep");
        std::fs::write(&fw_file, &blob).unwrap();

        let state = Arc::new(Mutex::new(MockState::default()));
        let transport = Box::new(MockTransport {
            state: Arc::clone(&state),
        });
        let mut prog = Abi0Program::open_with_fw_dir(transport, &blob, Some(&fw_file), &tmp.0)
            .expect("embedded ANEP should retain via RETAIN_MEM");

        assert_eq!(prog.src_count(), 2);
        assert_eq!(prog.dst_count(), 1);
        assert_eq!(prog.src_size(0), 32);
        assert_eq!(prog.src_size(1), 16);
        assert_eq!(prog.dst_size(0), 32);
        assert!(!prog.pack().has_embedded_input());
        assert!(prog.src_mut(0).is_some());

        let st = state.lock().unwrap();
        assert!(
            st.retain_reqs.is_empty(),
            "must skip RETAIN on embedded packs"
        );
        assert_eq!(st.retain_mem_reqs.len(), 1);
        let (req, retained_blob) = &st.retain_mem_reqs[0];
        assert_eq!(req.version, ANE_H18_RES_ABI_VERSION);
        assert_eq!(req.prog_size, blob.len() as u64);

        // dir==0 embedded record has (doff, dsize) zeroed.
        let r0 = ANEP_HEADER_SIZE + ANEP_REC_SIZE;
        assert_eq!(rd_u64_le(retained_blob, r0 + 16), 0);
        assert_eq!(rd_u64_le(retained_blob, r0 + 24), 0);
        // dir==1 record is untouched.
        let r2 = ANEP_HEADER_SIZE + 3 * ANEP_REC_SIZE;
        assert_eq!(rd_u64_le(retained_blob, r2 + 16), payload_off + 32);
        assert_eq!(rd_u64_le(retained_blob, r2 + 24), 16);
        // Original caller bytes remain untouched.
        assert_eq!(rd_u64_le(&blob, r0 + 16), payload_off);
        assert_eq!(rd_u64_le(&blob, r0 + 24), 32);
    }

    #[test]
    fn abi0_open_firmware_retain_and_fallback_behavior() {
        let secs = [AnepSecSpec { id: 3, size: 0x80 }];
        let ios = [
            AnepIoSpec {
                id: 1,
                dir: 0,
                size: 16,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 2,
                dir: 1,
                size: 16,
                doff: 0,
                dsize: 0,
            },
        ];
        let blob = build_anep(&secs, &ios, &[]);
        let tmp = TempDir::new("fw");
        let fw_file = tmp.0.join("relu.anep");
        std::fs::write(&fw_file, &blob).unwrap();

        // 1. Byte-identical firmware file uses RETAIN (ioctl 0x02).
        {
            let state = Arc::new(Mutex::new(MockState::default()));
            let transport = Box::new(MockTransport {
                state: Arc::clone(&state),
            });
            let _prog = Abi0Program::open_with_fw_dir(transport, &blob, Some(&fw_file), &tmp.0)
                .expect("fw match should succeed via RETAIN");
            let st = state.lock().unwrap();
            assert_eq!(st.retain_reqs.len(), 1);
            assert!(st.retain_mem_reqs.is_empty());
            assert_eq!(&st.retain_reqs[0].name[..9], b"relu.anep");
            assert_eq!(st.retain_reqs[0].name[9], 0);
            assert_eq!(st.retain_reqs[0].iova_bufs, RES_BUFS_BASE);
            assert_eq!(st.retain_reqs[0].text_const, RES_TEXT_CONST);
        }

        // 2. EPERM and ENOENT from RETAIN fall back to RETAIN_MEM.
        for err_code in [libc::EPERM, libc::ENOENT] {
            let state = Arc::new(Mutex::new(MockState {
                retain_err: Some(format!(
                    "DRM_IOCTL_ANE_H18_ACCEL_RETAIN ioctl failed: {}",
                    std::io::Error::from_raw_os_error(err_code)
                )),
                ..Default::default()
            }));
            let transport = Box::new(MockTransport {
                state: Arc::clone(&state),
            });
            let _prog = Abi0Program::open_with_fw_dir(transport, &blob, Some(&fw_file), &tmp.0)
                .expect("EPERM/ENOENT should fall back to RETAIN_MEM");
            let st = state.lock().unwrap();
            assert_eq!(st.retain_reqs.len(), 1);
            assert_eq!(st.retain_mem_reqs.len(), 1);
        }

        // 3. Other errors (e.g. EINVAL) from RETAIN do NOT fall back to RETAIN_MEM.
        {
            let state = Arc::new(Mutex::new(MockState {
                retain_err: Some(format!(
                    "DRM_IOCTL_ANE_H18_ACCEL_RETAIN ioctl failed: {}",
                    std::io::Error::from_raw_os_error(libc::EINVAL)
                )),
                ..Default::default()
            }));
            let transport = Box::new(MockTransport {
                state: Arc::clone(&state),
            });
            assert!(
                Abi0Program::open_with_fw_dir(transport, &blob, Some(&fw_file), &tmp.0).is_err()
            );
            let st = state.lock().unwrap();
            assert_eq!(st.retain_reqs.len(), 1);
            assert!(st.retain_mem_reqs.is_empty());
        }

        // 4. RETAIN_MEM EPERM returns CAP_SYS_ADMIN hint.
        {
            let state = Arc::new(Mutex::new(MockState {
                retain_mem_err: Some(format!(
                    "DRM_IOCTL_ANE_H18_ACCEL_RETAIN_MEM ioctl failed: {}",
                    std::io::Error::from_raw_os_error(libc::EPERM)
                )),
                ..Default::default()
            }));
            let transport = Box::new(MockTransport {
                state: Arc::clone(&state),
            });
            let err = Abi0Program::open_with_fw_dir(transport, &blob, None, &tmp.0)
                .err()
                .expect("RETAIN_MEM EPERM should fail");
            assert!(err.contains("CAP_SYS_ADMIN"));
        }

        // 5. Mismatched firmware bytes, path=None, or basename > 63 bytes skip RETAIN.
        let mut modified = blob.clone();
        modified.push(0);
        let new_len = modified.len() as u64;
        modified[16..24].copy_from_slice(&new_len.to_le_bytes());

        let long_name = format!("{}.anep", "a".repeat(60)); // 65 bytes
        let long_path = tmp.0.join(&long_name);
        std::fs::write(&long_path, &blob).unwrap();

        for (b, p) in [
            (modified.as_slice(), Some(fw_file.as_path())),
            (blob.as_slice(), None),
            (blob.as_slice(), Some(long_path.as_path())),
        ] {
            let state = Arc::new(Mutex::new(MockState::default()));
            let transport = Box::new(MockTransport {
                state: Arc::clone(&state),
            });
            let _prog = Abi0Program::open_with_fw_dir(transport, b, p, &tmp.0).unwrap();
            let st = state.lock().unwrap();
            assert!(st.retain_reqs.is_empty());
            assert_eq!(st.retain_mem_reqs.len(), 1);
        }
    }

    #[test]
    fn abi0_exec_persists_staging_across_calls_and_frees_on_drop() {
        let secs = [AnepSecSpec { id: 3, size: 0x80 }];
        let ios = [
            AnepIoSpec {
                id: 3,
                dir: 0,
                size: 8,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 5,
                dir: 0,
                size: 4,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 7,
                dir: 1,
                size: 8,
                doff: 0,
                dsize: 0,
            },
        ];
        let blob = build_anep(&secs, &ios, &[]);
        let state = Arc::new(Mutex::new(MockState::default()));

        {
            let transport = Box::new(MockTransport {
                state: Arc::clone(&state),
            });
            let mut prog = Abi0Program::open(transport, &blob, None).unwrap();
            assert_eq!(prog.last_latency_ns(), 0);
            assert_eq!(prog.last_digest(), 0);
            assert!(prog.src_mut(2).is_none());
            assert!(prog.dst_slice(1).is_none());
            assert_eq!(prog.src_size(2), 0);
            assert_eq!(prog.dst_size(1), 0);

            prog.src_mut(0)
                .unwrap()
                .copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
            prog.src_mut(1).unwrap().copy_from_slice(&[9, 10, 11, 12]);
            prog.exec().expect("first exec");

            assert_eq!(prog.last_latency_ns(), 1_000);
            assert_eq!(prog.last_digest(), 0xfeed_0001);
            assert_eq!(prog.dst_slice(0).unwrap(), &[2, 3, 4, 5, 6, 7, 8, 9]);

            // Update only src 0; src 1 must persist into the second CALL_MULTI_IO.
            prog.src_mut(0)
                .unwrap()
                .copy_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
            prog.exec().expect("second exec");

            assert_eq!(prog.last_latency_ns(), 2_000);
            assert_eq!(prog.last_digest(), 0xfeed_0002);
            assert_eq!(
                prog.dst_slice(0).unwrap(),
                &[12, 22, 32, 42, 52, 62, 72, 82]
            );
        }

        let st = state.lock().unwrap();
        assert_eq!(st.multi_io_calls.len(), 2);
        assert_eq!(st.multi_io_calls[0].version, ANE_H18_RES_ABI_VERSION);
        assert_eq!(st.multi_io_calls[0].handle, 1);
        assert_eq!(
            st.multi_io_calls[0].inputs[0],
            (3, vec![1, 2, 3, 4, 5, 6, 7, 8])
        );
        assert_eq!(st.multi_io_calls[0].inputs[1], (5, vec![9, 10, 11, 12]));
        assert_eq!(st.multi_io_calls[0].outputs, vec![(7, 8)]);
        assert_eq!(st.multi_io_calls[1].version, ANE_H18_RES_ABI_VERSION);
        assert_eq!(st.multi_io_calls[1].handle, 1);
        assert_eq!(
            st.multi_io_calls[1].inputs[0],
            (3, vec![10, 20, 30, 40, 50, 60, 70, 80])
        );
        assert_eq!(st.multi_io_calls[1].inputs[1], (5, vec![9, 10, 11, 12]));
        assert_eq!(st.freed_handles, vec![1]);

        let free_pos = st.events.iter().position(|e| e == "h18_free:1").unwrap();
        let drop_pos = st
            .events
            .iter()
            .position(|e| e == "transport_drop")
            .unwrap();
        assert!(
            free_pos < drop_pos,
            "h18_free must run before transport closes fd"
        );
    }

    #[test]
    fn abi0_exec_rejects_single_direction_pack_without_call_multi_io() {
        let secs = [AnepSecSpec { id: 3, size: 0x80 }];
        let ios = [AnepIoSpec {
            id: 1,
            dir: 0,
            size: 16,
            doff: 0,
            dsize: 0,
        }];
        let blob = build_anep(&secs, &ios, &[]);
        let state = Arc::new(Mutex::new(MockState::default()));
        let transport = Box::new(MockTransport {
            state: Arc::clone(&state),
        });

        let mut prog = Abi0Program::open(transport, &blob, None).unwrap();
        let err = prog
            .exec()
            .expect_err("single-direction pack requires CALL_ONE");
        assert!(err.contains("CALL_ONE"));
        drop(prog);

        let st = state.lock().unwrap();
        assert!(st.multi_io_calls.is_empty());
        assert_eq!(st.freed_handles, vec![1]);
    }

    #[test]
    fn abi0_open_rejects_oversized_surface_for_u32_call_multi_io() {
        let secs = [AnepSecSpec { id: 3, size: 0x80 }];
        let ios = [
            AnepIoSpec {
                id: 1,
                dir: 0,
                size: (u32::MAX as u64) + 1,
                doff: 0,
                dsize: 0,
            },
            AnepIoSpec {
                id: 2,
                dir: 1,
                size: 16,
                doff: 0,
                dsize: 0,
            },
        ];
        let blob = build_anep(&secs, &ios, &[]);
        let state = Arc::new(Mutex::new(MockState::default()));
        let transport = Box::new(MockTransport {
            state: Arc::clone(&state),
        });

        assert!(Abi0Program::open(transport, &blob, None).is_err());
        let st = state.lock().unwrap();
        assert!(st.retain_mem_reqs.is_empty());
    }

    #[test]
    fn abi0_retained_handle_frees_before_transport_drop_on_mid_open_error() {
        let state = Arc::new(Mutex::new(MockState::default()));
        let res: Result<(), String> = (|| {
            let transport = Box::new(MockTransport {
                state: Arc::clone(&state),
            });
            let _guard = RetainedHandle {
                handle: 42,
                transport,
            };
            Err("simulated staging allocation failure".into())
        })();
        assert!(res.is_err());

        let st = state.lock().unwrap();
        let free_pos = st.events.iter().position(|e| e == "h18_free:42").unwrap();
        let drop_pos = st
            .events
            .iter()
            .position(|e| e == "transport_drop")
            .unwrap();
        assert!(free_pos < drop_pos);
    }
}
