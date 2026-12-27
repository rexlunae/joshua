//! Pure-Rust ABI 3 (M3 / M4 / M5 — H15 / H16 / H17) HWX parser, 4-section
//! builder, and Linux DRM ioctl driver.
//!
//! Faithfully mirrors `joshuaswarren/omarchy-ane`'s `libane/ane_v3.c` and
//! `libane/ane_v3.h` without unsafe pointer arithmetic or C dependencies.

use crate::drm::{AneTransport, MappedRegion};
use crate::uapi::{
    drm_ane_h16_mmap_offset, DrmAneH16Buffer, DrmAneH16Exec, DrmAneH16Load, DrmAneH16Section,
    DRM_ANE_H16_EXEC_IN_PLACE, DRM_ANE_H16_RESOURCE_KERNEL, DRM_ANE_H16_SECTIONS,
    DRM_ANE_H16_SECTION_GENERIC, DRM_ANE_H16_SECTION_MAX, DRM_ANE_H16_SECTION_MIN,
    DRM_ANE_H16_SURFACES,
};

pub const ANE_V3_HWX_SUBTYPE_H15: u32 = 6;
pub const ANE_V3_HWX_SUBTYPE_H16: u32 = 7;
pub const ANE_V3_HWX_SUBTYPE_H17: u32 = 9;

const ANE_V3_HWX_MAGIC: u32 = 0xbeefface;
const ANE_V3_HWX_CPUTYPE: u32 = 0x80;
const ANE_V3_HWX_MAX_BYTES: usize = 64 * 1024 * 1024;
const ANE_V3_HWX_MAX_CMDS: u32 = 64;
const ANE_V3_HWX_PROG_MIN: u32 = 0x890;

const ANE_V3_GENERIC_MAGIC: u32 = 1;
const ANE_V3_GENERIC_VERSION: u32 = 0x10;
const ANE_V3_GENERIC_HEADER: usize = 0x208;
const ANE_V3_GENERIC_ENTRY: usize = 0x30;
const ANE_V3_GENERIC_ENTRY_TAIL: u32 = 0xffff;
const ANE_V3_FIRST_OUTPUT_ID: u32 = 4;
const ANE_V3_MAX_BUFFER_ID: u32 = 0x3d;

const ANE_V3_OPERATION_RECORD: usize = 0x40c;
const ANE_V3_OPERATION_REFS_MAX: usize = (ANE_V3_OPERATION_RECORD - 0x0c) / 8;
const ANE_V3_PROCEDURE_SIZE: usize = 0x38;
const ANE_V3_PROPERTIES_SIZE: usize = 0x28;
const ANE_V3_DMA_SLOTS: usize = 64;

const LC_SEGMENT_64: u32 = 0x19;
const LC_PROG_DESC: u32 = 4;
const SURFACE_DIR_INPUT: u32 = 1;
const SURFACE_DIR_OUTPUT: u32 = 2;

const PROC_CALL: [u32; 8] = [1, 3, 0, 0, 1, 0, 0xffff_ffff, 4];

/// Valid byte ranges `[start, end)` of the H15/H16/H17 register image.
const VALID_REGISTER_BLOCKS: [(u32, u32); 9] = [
    (0x0000, 0x005c),
    (0x4100, 0x41a4),
    (0x44d0, 0x44d4),
    (0x4500, 0x453c),
    (0x4900, 0x4930),
    (0x4d00, 0x4e44),
    (0x5100, 0x5154),
    (0x5500, 0x5620),
    (0x5900, 0x5930),
];

/// Parsed H15/H16/H17 metadata and the four host sections for
/// `DRM_IOCTL_ANE_H16_LOAD`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Abi3Sections {
    pub generic: Vec<u8>,
    pub operation: Vec<u8>,
    pub procedure: Vec<u8>,
    pub text_properties: Vec<u8>,
    pub subtype: u32,
    pub tasks: u32,
    pub surface_count: u32,
    pub surface_direction: [u32; DRM_ANE_H16_SURFACES],
    pub surface_size: [u64; DRM_ANE_H16_SURFACES],
    pub surface_id: [u32; DRM_ANE_H16_SURFACES],
    pub has_scratch: bool,
    pub scratch_id: u32,
    pub scratch_size: u64,
}

#[derive(Clone, Copy)]
struct SurfaceSpec {
    vm: u64,
    alloc: u64,
    dir: u32,
    id: u32,
}

fn rd_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..)
        .and_then(|s| s.get(..4))
        .ok_or_else(|| format!("HWX truncated reading u32 at offset {off:#x}"))?;
    let bytes: [u8; 4] = slice
        .try_into()
        .map_err(|_| format!("HWX short u32 at offset {off:#x}"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn rd_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let slice = buf
        .get(off..)
        .and_then(|s| s.get(..8))
        .ok_or_else(|| format!("HWX truncated reading u64 at offset {off:#x}"))?;
    let bytes: [u8; 8] = slice
        .try_into()
        .map_err(|_| format!("HWX short u64 at offset {off:#x}"))?;
    Ok(u64::from_le_bytes(bytes))
}

fn wr_u32(buf: &mut [u8], off: usize, value: u32) -> Result<(), String> {
    let dst = buf
        .get_mut(off..)
        .and_then(|s| s.get_mut(..4))
        .ok_or_else(|| format!("section write u32 out of bounds at offset {off:#x}"))?;
    dst.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn wr_u64(buf: &mut [u8], off: usize, value: u64) -> Result<(), String> {
    let dst = buf
        .get_mut(off..)
        .and_then(|s| s.get_mut(..8))
        .ok_or_else(|| format!("section write u64 out of bounds at offset {off:#x}"))?;
    dst.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn fits(start: usize, len: usize, total: usize) -> bool {
    start <= total && len <= total - start
}

fn name_eq(field: &[u8], want: &str) -> bool {
    let want_bytes = want.as_bytes();
    if field.len() < 16 || want_bytes.len() >= 16 {
        return false;
    }
    let field = &field[..16];
    &field[..want_bytes.len()] == want_bytes && field[want_bytes.len()..].iter().all(|&b| b == 0)
}

fn zero_bytes(slice: &[u8]) -> bool {
    slice.iter().all(|&b| b == 0)
}

fn register_valid(word: u32) -> bool {
    let Some(addr) = word.checked_mul(4) else {
        return false;
    };
    VALID_REGISTER_BLOCKS
        .iter()
        .any(|&(start, end)| addr >= start && addr < end)
}

/// Walk an H15 (8-word header) or H16/H17 (9-word header) task stream.
fn walk_task_stream(
    stream: &[u8],
    header_words: u32,
    allow_zero_prologue: bool,
) -> Result<(u32, u64), String> {
    let size = stream.len();
    if size < 16 || (size & 3) != 0 {
        return Err(format!("invalid task stream size {size}"));
    }
    let prologue = rd_u32(stream, 0)?;
    if prologue != 1 && !(allow_zero_prologue && prologue == 0) {
        return Err(format!("unexpected task stream prologue {prologue:#x}"));
    }
    if !zero_bytes(&stream[4..16]) {
        return Err("non-zero reserved bytes in task stream prologue".into());
    }

    let mut tasks = 0u32;
    let mut slots = 0u64;
    let mut pos = 16usize;

    while pos < size {
        if size - pos < 16 {
            return Err("truncated task stream entry".into());
        }
        let words = (rd_u32(stream, pos)? >> 16) & 0x7ff;
        if words == 0 {
            let pad = stream
                .get(pos..pos + 16)
                .ok_or_else(|| "truncated zero block in task stream".to_string())?;
            if !zero_bytes(pad) {
                return Err(format!("non-zero words=0 block at stream offset {pos:#x}"));
            }
            pos += 16;
            continue;
        }

        let mut hdr = header_words;
        if words < hdr || (words as usize) > (size - pos) / 4 {
            return Err(format!(
                "invalid task word count {words} at stream offset {pos:#x}"
            ));
        }
        let end = pos
            .checked_add((words as usize) * 4)
            .ok_or_else(|| "task end offset overflow".to_string())?;
        let ext_off = pos
            .checked_add(((hdr - 1) as usize) * 4)
            .ok_or_else(|| "task header extension offset overflow".to_string())?;
        if (rd_u32(stream, ext_off)? & 3) == 3 {
            hdr += 1;
        }
        if words < hdr {
            return Err(format!(
                "task word count {words} smaller than extended header {hdr}"
            ));
        }

        let mut rec = pos + (hdr as usize) * 4;
        while rec < end {
            let h = rd_u32(stream, rec)?;
            let base = h & 0x7fff;
            rec += 4;
            let count = if (h & (1 << 31)) != 0 {
                let mask = (h >> 15) & 0xffff;
                let count = 1 + mask.count_ones();
                if (count as usize) > (end - rec) / 4 || !register_valid(base) {
                    return Err(format!(
                        "invalid masked register record at stream offset {:#x}",
                        rec - 4
                    ));
                }
                for i in 0..16u32 {
                    if (mask & (1 << i)) != 0 && !register_valid(base + i + 1) {
                        return Err(format!(
                            "invalid masked register address word {:#x}",
                            base + i + 1
                        ));
                    }
                }
                count
            } else {
                let count = ((h >> 15) & 0x3f) + 1;
                if (count as usize) > (end - rec) / 4 || !register_valid(base) {
                    return Err(format!(
                        "invalid register run record at stream offset {:#x}",
                        rec - 4
                    ));
                }
                for i in 1..count {
                    if !register_valid(base + i) {
                        return Err(format!("invalid register run address word {:#x}", base + i));
                    }
                }
                if (h & (1 << 29)) != 0 {
                    let slot = (h >> 23) & 0x3f;
                    slots |= 1u64 << slot;
                }
                count
            };
            rec += (count as usize) * 4;
        }

        let next = if end == size {
            size
        } else {
            end.checked_add(15)
                .map(|v| v & !15usize)
                .ok_or_else(|| "task alignment offset overflow".to_string())?
        };
        let tail = stream
            .get(end..next)
            .ok_or_else(|| "task alignment padding exceeds stream bounds".to_string())?;
        if !zero_bytes(tail) {
            return Err(format!(
                "non-zero task alignment padding at stream offset {end:#x}"
            ));
        }
        pos = next;
        tasks = tasks
            .checked_add(1)
            .ok_or_else(|| "task count overflow".to_string())?;
    }

    if tasks == 0 {
        return Err("task stream contains no tasks".into());
    }
    Ok((tasks, slots))
}

/// Parse an H15/H16/H17 HWX container and build the four ABI 3 load sections.
pub fn build_sections(hwx: &[u8]) -> Result<Abi3Sections, String> {
    if hwx.len() < 32 || hwx.len() > ANE_V3_HWX_MAX_BYTES {
        return Err(format!("invalid HWX size {}", hwx.len()));
    }
    if rd_u32(hwx, 0)? != ANE_V3_HWX_MAGIC || rd_u32(hwx, 4)? != ANE_V3_HWX_CPUTYPE {
        return Err("not an HWX container".into());
    }

    let subtype = rd_u32(hwx, 8)?;
    let (header_words, allow_zero_prologue) = match subtype {
        ANE_V3_HWX_SUBTYPE_H15 => (8u32, true),
        ANE_V3_HWX_SUBTYPE_H16 => (9u32, false),
        ANE_V3_HWX_SUBTYPE_H17 => (9u32, true),
        other => {
            return Err(format!("unsupported HWX subtype {other} (expected 6/7/9)"));
        }
    };

    let ncmds = rd_u32(hwx, 16)?;
    let sizeofcmds = rd_u32(hwx, 20)?;
    let sizeofcmds_usize =
        usize::try_from(sizeofcmds).map_err(|_| "HWX sizeofcmds overflows usize".to_string())?;
    if ncmds == 0 || ncmds > ANE_V3_HWX_MAX_CMDS || !fits(32, sizeofcmds_usize, hwx.len()) {
        return Err("invalid HWX load command table".into());
    }
    let cmd_end = 32 + sizeofcmds_usize;

    let mut surfaces: Vec<SurfaceSpec> = Vec::with_capacity(DRM_ANE_H16_SURFACES);
    let mut output_count = 0u32;
    let mut text_info: Option<(u32, u64)> = None;
    let mut kernel_vm: Option<u64> = None;
    let mut scratch_info: Option<(u64, u64)> = None;
    let mut desc_info: Option<(usize, usize)> = None;

    let mut pos = 32usize;
    for _ in 0..ncmds {
        if !fits(pos, 8, cmd_end) {
            return Err("HWX load command header exceeds command table".into());
        }
        let cmd = rd_u32(hwx, pos)?;
        let len = rd_u32(hwx, pos + 4)?;
        let len_usize = usize::try_from(len)
            .map_err(|_| "HWX load command length overflows usize".to_string())?;
        if len < 8 || (len & 7) != 0 || !fits(pos, len_usize, cmd_end) {
            return Err("invalid HWX load command length".into());
        }

        if cmd == LC_SEGMENT_64 {
            if len < 72 {
                return Err("HWX LC_SEGMENT_64 command truncated".into());
            }
            let seg = hwx
                .get(pos + 8..pos + 24)
                .ok_or_else(|| "HWX segment name out of bounds".to_string())?;
            let vmsize = rd_u64(hwx, pos + 32)?;
            let prot = rd_u32(hwx, pos + 60)?;
            let nsects = rd_u32(hwx, pos + 64)?;
            let expected_len = (nsects as usize)
                .checked_mul(80)
                .and_then(|v| v.checked_add(72))
                .ok_or_else(|| "HWX section table size overflow".to_string())?;
            if nsects > 16 || len_usize != expected_len {
                return Err("invalid HWX segment section count or length".into());
            }

            for j in 0..nsects {
                let at = pos + 72 + (j as usize) * 80;
                let sect_name = hwx
                    .get(at..at + 16)
                    .ok_or_else(|| "HWX section name out of bounds".to_string())?;
                let svm = rd_u64(hwx, at + 32)?;
                let ssz = rd_u64(hwx, at + 40)?;
                let soff = rd_u32(hwx, at + 48)?;

                if name_eq(seg, "__FVMLIB") {
                    if (prot != SURFACE_DIR_INPUT && prot != SURFACE_DIR_OUTPUT)
                        || surfaces.len() >= DRM_ANE_H16_SURFACES
                        || vmsize == 0
                    {
                        return Err("invalid __FVMLIB surface segment in HWX".into());
                    }
                    if prot == SURFACE_DIR_OUTPUT {
                        output_count += 1;
                    }
                    surfaces.push(SurfaceSpec {
                        vm: svm,
                        alloc: vmsize,
                        dir: prot,
                        id: 0,
                    });
                } else if name_eq(seg, "__TEXT") && name_eq(sect_name, "__text") {
                    if text_info.is_some() || ssz == 0 {
                        return Err("duplicate or empty __TEXT/__text section in HWX".into());
                    }
                    text_info = Some((soff, ssz));
                } else if name_eq(seg, "__KERN_0") && name_eq(sect_name, "__kern_0") {
                    if kernel_vm.is_some() || ssz == 0 {
                        return Err("duplicate or empty __KERN_0/__kern_0 section in HWX".into());
                    }
                    kernel_vm = Some(svm);
                } else if name_eq(seg, "__DATA") && name_eq(sect_name, "__bss") {
                    if scratch_info.is_some() || prot != 3 || ssz == 0 {
                        return Err("invalid __DATA/__bss scratch section in HWX".into());
                    }
                    scratch_info = Some((svm, ssz));
                }
            }
        } else if cmd == LC_PROG_DESC {
            if len < 16 {
                return Err("HWX descriptor command truncated".into());
            }
            if rd_u32(hwx, pos + 8)? == 4 {
                if desc_info.is_some() || len < ANE_V3_HWX_PROG_MIN {
                    return Err("duplicate or short HWX program descriptor".into());
                }
                desc_info = Some((pos, len_usize));
            }
        }

        pos += len_usize;
    }

    let (Some((text_off, text_size)), Some((desc_off, desc_len))) = (text_info, desc_info) else {
        return Err("HWX missing required __text or descriptor command".into());
    };
    if pos != cmd_end || surfaces.len() < 2 || output_count != 1 {
        return Err("HWX missing required text/descriptor/surfaces".into());
    }

    let text_off_usize =
        usize::try_from(text_off).map_err(|_| "HWX __text offset overflows usize".to_string())?;
    let text_size_usize =
        usize::try_from(text_size).map_err(|_| "HWX __text size overflows usize".to_string())?;
    if !fits(text_off_usize, text_size_usize, hwx.len()) {
        return Err("HWX task stream outside file bounds".into());
    }
    let text_slice = &hwx[text_off_usize..text_off_usize + text_size_usize];
    let (tasks, slots) = walk_task_stream(text_slice, header_words, allow_zero_prologue)?;

    // Assign buffer IDs: output = 4, inputs = 5, 6, ..., optional scratch last.
    let mut next_in_id = ANE_V3_FIRST_OUTPUT_ID + 1;
    for surf in &mut surfaces {
        if surf.dir == SURFACE_DIR_OUTPUT {
            surf.id = ANE_V3_FIRST_OUTPUT_ID;
        } else {
            if next_in_id >= ANE_V3_MAX_BUFFER_ID {
                return Err("HWX buffer ID space exhausted".into());
            }
            surf.id = next_in_id;
            next_in_id += 1;
        }
    }
    let (has_scratch, scratch_id, scratch_size) = match scratch_info {
        Some((_, ssz)) => {
            if next_in_id >= ANE_V3_MAX_BUFFER_ID {
                return Err("HWX buffer ID space exhausted for scratch".into());
            }
            let id = next_in_id;
            (true, id, ssz)
        }
        None => (false, 0, 0),
    };

    let entries = surfaces.len() + usize::from(has_scratch);
    let generic_size = ANE_V3_GENERIC_HEADER
        .checked_add(
            entries
                .checked_mul(ANE_V3_GENERIC_ENTRY)
                .ok_or_else(|| "generic section size overflow".to_string())?,
        )
        .ok_or_else(|| "generic section size overflow".to_string())?;
    if !(DRM_ANE_H16_SECTION_MIN..=DRM_ANE_H16_SECTION_MAX).contains(&generic_size) {
        return Err(format!("generic section size {generic_size} out of bounds"));
    }

    // 1. Generic section
    let mut generic = vec![0u8; generic_size];
    wr_u32(&mut generic, 0x00, ANE_V3_GENERIC_MAGIC)?;
    wr_u32(&mut generic, 0x04, ANE_V3_GENERIC_VERSION)?;
    wr_u32(&mut generic, 0x204, entries as u32)?;
    for i in 0..entries {
        let e = ANE_V3_GENERIC_HEADER + i * ANE_V3_GENERIC_ENTRY;
        let (id, dir, sz) = if let Some(surf) = surfaces.get(i) {
            (surf.id, surf.dir, surf.alloc)
        } else {
            (scratch_id, SURFACE_DIR_INPUT, scratch_size)
        };
        wr_u32(&mut generic, e, 1)?;
        wr_u32(&mut generic, e + 0x04, id)?;
        wr_u32(&mut generic, e + 0x08, dir - 1)?;
        wr_u32(&mut generic, e + 0x10, dir)?;
        wr_u64(&mut generic, e + 0x20, sz)?;
        wr_u32(&mut generic, e + 0x28, ANE_V3_GENERIC_ENTRY_TAIL)?;
    }

    // 2. Operation section: bind every nonzero BAR slot referenced in text
    let mut operation = vec![0u8; 4 + ANE_V3_OPERATION_RECORD];
    wr_u32(&mut operation, 0x00, 1)?;
    let mut ref_count = 0usize;
    for slot in 0..ANE_V3_DMA_SLOTS {
        if (slots & (1u64 << slot)) == 0 {
            continue;
        }
        let boff = 0x10usize * (slot + 1);
        if boff + 8 > desc_len {
            return Err(format!("BAR slot {slot} outside descriptor bounds"));
        }
        let base = rd_u64(hwx, desc_off + boff)?;
        if base == 0 {
            continue;
        }
        let tag = surfaces
            .iter()
            .find(|s| s.vm == base)
            .map(|s| s.id)
            .or_else(|| {
                scratch_info
                    .filter(|&(vm, _)| vm == base)
                    .map(|_| scratch_id)
            })
            .or_else(|| {
                kernel_vm
                    .filter(|&vm| vm == base)
                    .map(|_| DRM_ANE_H16_RESOURCE_KERNEL)
            })
            .ok_or_else(|| {
                format!("BAR slot {slot} base {base:#x} names no surface, scratch, or kernel")
            })?;
        if ref_count >= ANE_V3_OPERATION_REFS_MAX {
            return Err("too many BAR slot references in operation section".into());
        }
        wr_u32(&mut operation, 4 + 0x0c + ref_count * 8, slot as u32)?;
        wr_u32(&mut operation, 4 + 0x10 + ref_count * 8, tag)?;
        ref_count += 1;
    }
    if ref_count == 0 {
        return Err("task stream binds no buffer through a BAR slot".into());
    }
    wr_u32(&mut operation, 4 + 0x08, ref_count as u32)?;

    // 3. Procedure section (fixed single-procedure form)
    let mut procedure = vec![0u8; ANE_V3_PROCEDURE_SIZE];
    wr_u32(&mut procedure, 0x00, 1)?;
    wr_u64(&mut procedure, 0x08, 0x18)?;
    wr_u64(&mut procedure, 0x10, (PROC_CALL.len() * 4) as u64)?;
    for (i, &w) in PROC_CALL.iter().enumerate() {
        wr_u32(&mut procedure, 0x18 + i * 4, w)?;
    }

    // 4. Text properties section
    let mut text_properties = vec![0u8; ANE_V3_PROPERTIES_SIZE];
    wr_u32(&mut text_properties, 0x00, 1)?;
    wr_u32(&mut text_properties, 0x0c, tasks)?;
    wr_u64(&mut text_properties, 0x20, text_size)?;

    let mut surface_direction = [0u32; DRM_ANE_H16_SURFACES];
    let mut surface_size = [0u64; DRM_ANE_H16_SURFACES];
    let mut surface_id = [0u32; DRM_ANE_H16_SURFACES];
    for (i, surf) in surfaces.iter().enumerate() {
        surface_direction[i] = surf.dir;
        surface_size[i] = surf.alloc;
        surface_id[i] = surf.id;
    }

    Ok(Abi3Sections {
        generic,
        operation,
        procedure,
        text_properties,
        subtype,
        tasks,
        surface_count: surfaces.len() as u32,
        surface_direction,
        surface_size,
        surface_id,
        has_scratch,
        scratch_id,
        scratch_size,
    })
}

/// Loaded ABI 3 ANE program supporting zero-copy `mmap` in-place execution on
/// ABI minor >= 1 and automatic copy-mode fallback otherwise.
pub struct Abi3Program {
    transport: Box<dyn AneTransport>,
    surface_count: u32,
    surface_size: [u64; DRM_ANE_H16_SURFACES],
    src_surfaces: Vec<usize>,
    dst_surfaces: Vec<usize>,
    surfaces: Vec<MappedRegion>,
    in_place: bool,
}

impl Abi3Program {
    /// Parse `hwx_bytes`, issue `DRM_IOCTL_ANE_H16_LOAD`, and map surfaces
    /// in-place when `abi_minor >= 1` (falling back cleanly to copy-mode
    /// host buffers if `abi_minor == 0` or any `mmap` fails).
    pub fn open(
        transport: Box<dyn AneTransport>,
        hwx_bytes: &[u8],
        abi_minor: i32,
    ) -> Result<Self, String> {
        let secs = build_sections(hwx_bytes)?;
        let section_slices = [
            secs.generic.as_slice(),
            secs.operation.as_slice(),
            secs.procedure.as_slice(),
            secs.text_properties.as_slice(),
        ];
        let mut ksecs = [DrmAneH16Section::default(); DRM_ANE_H16_SECTIONS];
        for (i, data) in section_slices.iter().enumerate() {
            let size = u32::try_from(data.len())
                .map_err(|_| format!("ABI 3 section {i} size {} overflows u32", data.len()))?;
            ksecs[i] = DrmAneH16Section {
                kind: DRM_ANE_H16_SECTION_GENERIC + i as u32,
                size,
                data_ptr: data.as_ptr() as u64,
            };
        }

        let mut load = DrmAneH16Load {
            hwx_ptr: hwx_bytes.as_ptr() as u64,
            hwx_size: hwx_bytes.len() as u64,
            sections_ptr: ksecs.as_ptr() as u64,
            section_count: DRM_ANE_H16_SECTIONS as u32,
            ..Default::default()
        };
        // SAFETY: `hwx_bytes`, `ksecs`, and every `secs.*` Vec remain alive and
        // unmodified for the duration of `h16_load`.
        unsafe { transport.h16_load(&mut load)? };

        let surface_count = load.surface_count as usize;
        if !(2..=DRM_ANE_H16_SURFACES).contains(&surface_count) {
            return Err(format!(
                "unexpected surface_count {} from H16_LOAD",
                load.surface_count
            ));
        }

        let mut surface_size = [0u64; DRM_ANE_H16_SURFACES];
        let mut src_surfaces = Vec::with_capacity(surface_count);
        let mut dst_surfaces = Vec::with_capacity(surface_count);
        for i in 0..surface_count {
            let raw_size = load.surface_size[i];
            let sz = usize::try_from(raw_size)
                .map_err(|_| format!("H16_LOAD surface {i} size {raw_size} overflows usize"))?;
            if sz == 0 || isize::try_from(sz).is_err() {
                return Err(format!("H16_LOAD surface {i} has invalid size {raw_size}"));
            }
            surface_size[i] = raw_size;
            match load.surface_direction[i] {
                SURFACE_DIR_INPUT => src_surfaces.push(i),
                SURFACE_DIR_OUTPUT => dst_surfaces.push(i),
                dir => {
                    return Err(format!("H16_LOAD surface {i} has invalid direction {dir}"));
                }
            }
        }

        let mut surfaces = Vec::with_capacity(surface_count);
        let mut in_place = false;

        // Prefer zero-copy mmap + EXEC_IN_PLACE on ABI 3 minor >= 1; fall back
        // cleanly to copy-mode buffers when minor == 0 or any mmap fails.
        if abi_minor >= 1 && std::mem::size_of::<libc::off_t>() >= 8 {
            let mut all_mapped = true;
            for i in 0..surface_count {
                let writable = load.surface_direction[i] == SURFACE_DIR_INPUT;
                let sz = surface_size[i] as usize;
                let offset = drm_ane_h16_mmap_offset(i as u32);
                match transport.mmap_region(offset, sz, writable) {
                    Ok(mut region) => {
                        if region.len() < sz || (writable && region.as_mut_slice().is_none()) {
                            all_mapped = false;
                            break;
                        }
                        surfaces.push(region);
                    }
                    Err(_) => {
                        all_mapped = false;
                        break;
                    }
                }
            }
            if all_mapped {
                in_place = true;
            } else {
                // Drop every previously mapped `MappedRegion` via RAII before falling back.
                surfaces.clear();
            }
        }

        if !in_place {
            for (i, &raw_size) in surface_size[..surface_count].iter().enumerate() {
                let sz = raw_size as usize;
                let mut buf = Vec::new();
                buf.try_reserve_exact(sz).map_err(|e| {
                    format!("failed to allocate copy-mode surface {i} ({sz} bytes): {e}")
                })?;
                buf.resize(sz, 0);
                surfaces.push(MappedRegion::Owned(buf));
            }
        }

        Ok(Self {
            transport,
            surface_count: load.surface_count,
            surface_size,
            src_surfaces,
            dst_surfaces,
            surfaces,
            in_place,
        })
    }

    pub fn is_in_place(&self) -> bool {
        self.in_place
    }

    pub fn src_count(&self) -> u32 {
        self.src_surfaces.len() as u32
    }

    pub fn dst_count(&self) -> u32 {
        self.dst_surfaces.len() as u32
    }

    pub fn src_size(&self, idx: u32) -> u64 {
        self.src_surfaces
            .get(idx as usize)
            .map(|&s| self.surface_size[s])
            .unwrap_or(0)
    }

    pub fn dst_size(&self, idx: u32) -> u64 {
        self.dst_surfaces
            .get(idx as usize)
            .map(|&s| self.surface_size[s])
            .unwrap_or(0)
    }

    pub fn src_mut(&mut self, idx: u32) -> Option<&mut [u8]> {
        let &s = self.src_surfaces.get(idx as usize)?;
        let len = self.surface_size[s] as usize;
        self.surfaces.get_mut(s)?.as_mut_slice()?.get_mut(..len)
    }

    pub fn dst_slice(&self, idx: u32) -> Option<&[u8]> {
        let &s = self.dst_surfaces.get(idx as usize)?;
        let len = self.surface_size[s] as usize;
        self.surfaces.get(s)?.as_slice().get(..len)
    }

    /// Execute the loaded network via `DRM_IOCTL_ANE_H16_EXEC`.
    pub fn exec(&mut self) -> Result<(), String> {
        if self.in_place {
            let req = DrmAneH16Exec {
                buffers_ptr: 0,
                count: self.surface_count,
                flags: DRM_ANE_H16_EXEC_IN_PLACE,
            };
            // SAFETY: `buffers_ptr` is null and `DRM_ANE_H16_EXEC_IN_PLACE`
            // tells the kernel to operate directly on its mapped surfaces.
            unsafe { self.transport.h16_exec(&req) }
        } else {
            let mut bufs = [DrmAneH16Buffer::default(); DRM_ANE_H16_SURFACES];
            for (i, region) in self.surfaces.iter_mut().enumerate() {
                let expected = self.surface_size[i] as usize;
                let slice = region
                    .as_mut_slice()
                    .ok_or_else(|| format!("copy-mode surface {i} is unexpectedly read-only"))?;
                if slice.len() < expected {
                    return Err(format!(
                        "copy-mode surface {i} length {} smaller than expected {expected}",
                        slice.len()
                    ));
                }
                bufs[i] = DrmAneH16Buffer {
                    ptr: slice.as_mut_ptr() as u64,
                    size: self.surface_size[i],
                };
            }
            let req = DrmAneH16Exec {
                buffers_ptr: bufs.as_ptr() as u64,
                count: self.surface_count,
                flags: 0,
            };
            // SAFETY: `bufs` and every backing buffer in `self.surfaces` remain
            // alive and exclusively borrowed via `&mut self` for the ioctl.
            unsafe { self.transport.h16_exec(&req) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drm::DrmVersionInfo;
    use crate::uapi::{
        drm_ane_h16_mmap_offset, AneH18ResCallMultiIo, AneH18ResRetainMemReq, AneH18ResRetainReq,
        AneV3GetCaps, DrmAneBoInit, DrmAneExec, DrmAneH16Buffer, DrmAneH16Exec, DrmAneH16Load,
        DrmAneH16Section, DrmAneProgLoad, DrmAneSubmit, DrmAneSubmitSync,
        DRM_ANE_H16_EXEC_IN_PLACE, DRM_ANE_H16_RESOURCE_KERNEL, DRM_ANE_H16_SECTIONS,
        DRM_ANE_H16_SECTION_GENERIC,
    };
    use std::sync::{Arc, Mutex};

    const HWX_MAGIC: u32 = 0xbeefface;
    const HWX_CPUTYPE: u32 = 0x80;
    const PROG_DESC_LEN: usize = 0x890;

    fn put_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn get_u32(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn get_u64(buf: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    fn put_name16(buf: &mut [u8], off: usize, name: &str) {
        buf[off..off + 16].fill(0);
        let bytes = name.as_bytes();
        buf[off..off + bytes.len()].copy_from_slice(bytes);
    }

    fn build_segment_cmd(
        seg_name: &str,
        vmsize: u64,
        prot: u32,
        sections: &[(&str, u64, u64, u32)],
    ) -> Vec<u8> {
        let len = 72 + sections.len() * 80;
        let mut cmd = vec![0u8; len];
        put_u32(&mut cmd, 0, 0x19); // LC_SEGMENT_64
        put_u32(&mut cmd, 4, len as u32);
        put_name16(&mut cmd, 8, seg_name);
        put_u64(&mut cmd, 32, vmsize);
        put_u32(&mut cmd, 60, prot);
        put_u32(&mut cmd, 64, sections.len() as u32);
        for (idx, &(sect_name, svm, ssz, soff)) in sections.iter().enumerate() {
            let at = 72 + idx * 80;
            put_name16(&mut cmd, at, sect_name);
            put_u64(&mut cmd, at + 32, svm);
            put_u64(&mut cmd, at + 40, ssz);
            put_u32(&mut cmd, at + 48, soff);
        }
        cmd
    }

    fn build_desc_cmd(bar_bases: &[(usize, u64)]) -> Vec<u8> {
        let mut cmd = vec![0u8; PROG_DESC_LEN];
        put_u32(&mut cmd, 0, 4);
        put_u32(&mut cmd, 4, PROG_DESC_LEN as u32);
        put_u32(&mut cmd, 8, 4);
        for &(slot, base) in bar_bases {
            put_u64(&mut cmd, 0x10 * (slot + 1), base);
        }
        cmd
    }

    /// Encode a non-masked register-write record:
    /// bit 31 = 0, bit 29 = dma flag, bits 28..23 = slot, bits 20..15 = count-1, bits 14..0 = base_word.
    fn encode_reg_run(base_addr: u32, count: u32, dma_slot: Option<u32>) -> u32 {
        assert_eq!(base_addr % 4, 0);
        assert!(count >= 1 && count <= 64);
        let mut h = (base_addr / 4) | ((count - 1) << 15);
        if let Some(slot) = dma_slot {
            h |= (1 << 29) | ((slot & 0x3f) << 23);
        }
        h
    }

    /// Encode a masked register-write record (bit 31 = 1).
    fn encode_reg_mask(base_addr: u32, mask: u16) -> u32 {
        assert_eq!(base_addr % 4, 0);
        (1 << 31) | ((mask as u32) << 15) | (base_addr / 4)
    }

    fn encode_task(header_words: usize, extended: bool, records: &[u32]) -> Vec<u8> {
        let hdr = header_words + usize::from(extended);
        let total_words = hdr + records.len();
        let mut words = vec![0u32; total_words];
        words[0] = (total_words as u32) << 16;
        if extended {
            words[header_words - 1] = 3;
        }
        words[hdr..].copy_from_slice(records);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    fn pad_to_16(buf: &mut Vec<u8>) {
        let rem = buf.len() % 16;
        if rem != 0 {
            buf.resize(buf.len() + (16 - rem), 0);
        }
    }

    fn build_hwx(subtype: u32, cmds: Vec<Vec<u8>>, text_stream: &[u8]) -> Vec<u8> {
        let sizeofcmds: usize = cmds.iter().map(Vec::len).sum();
        let text_off = 32 + sizeofcmds;
        let mut hwx = vec![0u8; text_off + text_stream.len()];
        put_u32(&mut hwx, 0, HWX_MAGIC);
        put_u32(&mut hwx, 4, HWX_CPUTYPE);
        put_u32(&mut hwx, 8, subtype);
        put_u32(&mut hwx, 16, cmds.len() as u32);
        put_u32(&mut hwx, 20, sizeofcmds as u32);

        let mut pos = 32;
        for cmd in cmds {
            hwx[pos..pos + cmd.len()].copy_from_slice(&cmd);
            pos += cmd.len();
        }
        hwx[text_off..].copy_from_slice(text_stream);
        hwx
    }

    fn synthetic_h17_hwx() -> (Vec<u8>, usize) {
        // Task stream: zero prologue (allowed on H17), 16B zero skip, extended task with DMA refs,
        // non-extended task with masked register write.
        let mut stream = Vec::new();
        stream.extend_from_slice(&0u32.to_le_bytes()); // prologue = 0
        stream.extend_from_slice(&[0u8; 12]);
        stream.extend_from_slice(&[0u8; 16]); // words == 0 skipped block

        let mut recs1 = Vec::new();
        // 5 nonzero BAR slots + 1 zero BAR slot (slot 5)
        for slot in 0..6u32 {
            recs1.push(encode_reg_run(0x4100, 1, Some(slot)));
            recs1.push(0xdead_0000 + slot);
        }
        // Multi-register run inside 0x4d00..0x4e44
        recs1.push(encode_reg_run(0x4d00, 2, None));
        recs1.push(1);
        recs1.push(2);
        stream.extend_from_slice(&encode_task(9, true, &recs1));
        pad_to_16(&mut stream);

        // Second task with masked register write: base 0x0000, mask 0b0101 -> offsets +4 and +12 bytes.
        let mut recs2 = Vec::new();
        recs2.push(encode_reg_mask(0x0000, 0b0101));
        recs2.push(10);
        recs2.push(20);
        recs2.push(30);
        stream.extend_from_slice(&encode_task(9, false, &recs2));
        pad_to_16(&mut stream);

        let text_len = stream.len();
        let in0_cmd = build_segment_cmd("__FVMLIB", 4096, 1, &[("__in0", 0x1000_0000, 4096, 0)]);
        let out_cmd = build_segment_cmd("__FVMLIB", 2048, 2, &[("__out0", 0x2000_0000, 2048, 0)]);
        let in1_cmd = build_segment_cmd("__FVMLIB", 8192, 1, &[("__in1", 0x3000_0000, 8192, 0)]);
        let scratch_cmd = build_segment_cmd("__DATA", 1024, 3, &[("__bss", 0x4000_0000, 1024, 0)]);
        let kern_cmd = build_segment_cmd("__KERN_0", 512, 1, &[("__kern_0", 0x5000_0000, 512, 0)]);
        let desc_cmd = build_desc_cmd(&[
            (0, 0x1000_0000),
            (1, 0x2000_0000),
            (2, 0x3000_0000),
            (3, 0x4000_0000),
            (4, 0x5000_0000),
            (5, 0),
        ]);
        let prelim_cmds_len = in0_cmd.len()
            + out_cmd.len()
            + in1_cmd.len()
            + scratch_cmd.len()
            + kern_cmd.len()
            + desc_cmd.len()
            + (72 + 80); // __TEXT/__text
        let text_off = (32 + prelim_cmds_len) as u32;
        let text_cmd = build_segment_cmd(
            "__TEXT",
            text_len as u64,
            1,
            &[("__text", 0, text_len as u64, text_off)],
        );

        let hwx = build_hwx(
            ANE_V3_HWX_SUBTYPE_H17,
            vec![
                in0_cmd,
                out_cmd,
                in1_cmd,
                scratch_cmd,
                kern_cmd,
                text_cmd,
                desc_cmd,
            ],
            &stream,
        );
        (hwx, text_len)
    }

    fn synthetic_h15_hwx() -> (Vec<u8>, usize) {
        let mut stream = Vec::new();
        stream.extend_from_slice(&1u32.to_le_bytes()); // prologue = 1
        stream.extend_from_slice(&[0u8; 12]);
        let recs = vec![
            encode_reg_run(0x4500, 1, Some(0)),
            0x1111,
            encode_reg_run(0x4504, 1, Some(1)),
            0x2222,
        ];
        stream.extend_from_slice(&encode_task(8, false, &recs));
        // Deliberately leave unpadded to 16 bytes at end of stream (allowed when end == size).
        let text_len = stream.len();

        let in_cmd = build_segment_cmd("__FVMLIB", 1024, 1, &[("__in", 0x1000_0000, 1024, 0)]);
        let out_cmd = build_segment_cmd("__FVMLIB", 512, 2, &[("__out", 0x2000_0000, 512, 0)]);
        let desc_cmd = build_desc_cmd(&[(0, 0x1000_0000), (1, 0x2000_0000)]);
        let prelim_cmds_len = in_cmd.len() + out_cmd.len() + desc_cmd.len() + (72 + 80);
        let text_off = (32 + prelim_cmds_len) as u32;
        let text_cmd = build_segment_cmd(
            "__TEXT",
            text_len as u64,
            1,
            &[("__text", 0, text_len as u64, text_off)],
        );
        let hwx = build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![in_cmd, out_cmd, text_cmd, desc_cmd],
            &stream,
        );
        (hwx, text_len)
    }

    #[derive(Default)]
    struct MockState {
        load_called: usize,
        loaded_hwx: Vec<u8>,
        loaded_sections: Vec<(u32, Vec<u8>)>,
        load_surfaces: Vec<(u64, u32)>,
        load_err: Option<String>,
        mmap_calls: Vec<(u64, usize, bool)>,
        fail_mmap_at: Option<usize>,
        mmap_fill: u8,
        exec_calls: Vec<(u32, u32, u64)>,
        exec_inputs: Vec<Vec<u8>>,
        exec_output_pattern: u8,
    }

    struct MockDrmTransport {
        state: Arc<Mutex<MockState>>,
    }

    impl AneTransport for MockDrmTransport {
        fn version(&self) -> Result<DrmVersionInfo, String> {
            unimplemented!()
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
        unsafe fn h16_load(&self, req: &mut DrmAneH16Load) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            st.load_called += 1;
            if let Some(err) = st.load_err.clone() {
                return Err(err);
            }
            let hwx = std::slice::from_raw_parts(req.hwx_ptr as *const u8, req.hwx_size as usize);
            st.loaded_hwx = hwx.to_vec();
            let ksecs = std::slice::from_raw_parts(
                req.sections_ptr as *const DrmAneH16Section,
                req.section_count as usize,
            );
            st.loaded_sections = ksecs
                .iter()
                .map(|s| {
                    let bytes =
                        std::slice::from_raw_parts(s.data_ptr as *const u8, s.size as usize);
                    (s.kind, bytes.to_vec())
                })
                .collect();
            req.surface_count = st.load_surfaces.len() as u32;
            for (i, &(sz, dir)) in st
                .load_surfaces
                .iter()
                .take(DRM_ANE_H16_SURFACES)
                .enumerate()
            {
                req.surface_size[i] = sz;
                req.surface_direction[i] = dir;
            }
            Ok(())
        }
        unsafe fn h16_exec(&self, req: &DrmAneH16Exec) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            st.exec_calls.push((req.count, req.flags, req.buffers_ptr));
            if req.flags == 0 && req.buffers_ptr != 0 {
                let bufs = std::slice::from_raw_parts(
                    req.buffers_ptr as *const DrmAneH16Buffer,
                    req.count as usize,
                );
                st.exec_inputs.clear();
                for (i, b) in bufs.iter().enumerate() {
                    let dir = st.load_surfaces[i].1;
                    if dir == 1 {
                        let s = std::slice::from_raw_parts(b.ptr as *const u8, b.size as usize);
                        st.exec_inputs.push(s.to_vec());
                    } else if dir == 2 {
                        let s = std::slice::from_raw_parts_mut(b.ptr as *mut u8, b.size as usize);
                        s.fill(st.exec_output_pattern);
                    }
                }
            }
            Ok(())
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
            offset: u64,
            len: usize,
            writable: bool,
        ) -> Result<MappedRegion, String> {
            let mut st = self.state.lock().unwrap();
            let call_idx = st.mmap_calls.len();
            st.mmap_calls.push((offset, len, writable));
            if st.fail_mmap_at == Some(call_idx) {
                return Err(format!("mock mmap failure at surface {call_idx}"));
            }
            Ok(MappedRegion::Owned(vec![st.mmap_fill; len]))
        }
        fn raw_fd_id(&self) -> i32 {
            42
        }
    }

    #[test]
    fn build_sections_valid_h17_with_scratch_and_kernel() {
        let (hwx, text_len) = synthetic_h17_hwx();
        let secs = build_sections(&hwx).expect("valid H17 HWX should parse");

        assert_eq!(secs.subtype, ANE_V3_HWX_SUBTYPE_H17);
        assert_eq!(secs.tasks, 2);
        assert_eq!(secs.surface_count, 3);
        assert_eq!(&secs.surface_direction[..3], &[1, 2, 1]);
        assert_eq!(&secs.surface_size[..3], &[4096, 2048, 8192]);
        assert_eq!(&secs.surface_id[..3], &[5, 4, 6]);
        assert!(secs.has_scratch);
        assert_eq!(secs.scratch_id, 7);
        assert_eq!(secs.scratch_size, 1024);

        // 1. Generic section
        assert_eq!(secs.generic.len(), 0x208 + 4 * 0x30);
        assert_eq!(get_u32(&secs.generic, 0x00), 1);
        assert_eq!(get_u32(&secs.generic, 0x04), 0x10);
        assert_eq!(get_u32(&secs.generic, 0x204), 4);
        let expected_entries = [
            (5u32, 1u32, 4096u64),
            (4, 2, 2048),
            (6, 1, 8192),
            (7, 1, 1024),
        ];
        for (i, (id, dir, sz)) in expected_entries.into_iter().enumerate() {
            let e = 0x208 + i * 0x30;
            assert_eq!(get_u32(&secs.generic, e), 1);
            assert_eq!(get_u32(&secs.generic, e + 0x04), id);
            assert_eq!(get_u32(&secs.generic, e + 0x08), dir - 1);
            assert_eq!(get_u32(&secs.generic, e + 0x10), dir);
            assert_eq!(get_u64(&secs.generic, e + 0x20), sz);
            assert_eq!(get_u32(&secs.generic, e + 0x28), 0xffff);
        }

        // 2. Operation section (5 nonzero BAR refs; slot 5 had base 0 so skipped)
        assert_eq!(secs.operation.len(), 4 + 0x40c);
        assert_eq!(get_u32(&secs.operation, 0x00), 1);
        assert_eq!(get_u32(&secs.operation, 0x0c), 5);
        let expected_refs = [
            (0u32, 5u32),
            (1, 4),
            (2, 6),
            (3, 7),
            (4, DRM_ANE_H16_RESOURCE_KERNEL),
        ];
        for (i, (slot, tag)) in expected_refs.into_iter().enumerate() {
            assert_eq!(get_u32(&secs.operation, 0x10 + i * 8), slot);
            assert_eq!(get_u32(&secs.operation, 0x14 + i * 8), tag);
        }

        // 3. Procedure section
        assert_eq!(secs.procedure.len(), 0x38);
        assert_eq!(get_u32(&secs.procedure, 0x00), 1);
        assert_eq!(get_u64(&secs.procedure, 0x08), 0x18);
        assert_eq!(get_u64(&secs.procedure, 0x10), 32);
        let expected_proc = [1u32, 3, 0, 0, 1, 0, 0xffff_ffff, 4];
        for (i, w) in expected_proc.into_iter().enumerate() {
            assert_eq!(get_u32(&secs.procedure, 0x18 + i * 4), w);
        }

        // 4. Text properties section
        assert_eq!(secs.text_properties.len(), 0x28);
        assert_eq!(get_u32(&secs.text_properties, 0x00), 1);
        assert_eq!(get_u32(&secs.text_properties, 0x0c), 2);
        assert_eq!(get_u64(&secs.text_properties, 0x20), text_len as u64);
    }

    #[test]
    fn build_sections_valid_h15() {
        let (hwx, text_len) = synthetic_h15_hwx();
        let secs = build_sections(&hwx).expect("valid H15 HWX should parse");

        assert_eq!(secs.subtype, ANE_V3_HWX_SUBTYPE_H15);
        assert_eq!(secs.tasks, 1);
        assert_eq!(secs.surface_count, 2);
        assert_eq!(&secs.surface_direction[..2], &[1, 2]);
        assert_eq!(&secs.surface_size[..2], &[1024, 512]);
        assert_eq!(&secs.surface_id[..2], &[5, 4]);
        assert!(!secs.has_scratch);
        assert_eq!(secs.generic.len(), 0x208 + 2 * 0x30);
        assert_eq!(get_u32(&secs.operation, 0x0c), 2);
        assert_eq!(get_u32(&secs.operation, 0x10), 0);
        assert_eq!(get_u32(&secs.operation, 0x14), 5);
        assert_eq!(get_u32(&secs.operation, 0x18), 1);
        assert_eq!(get_u32(&secs.operation, 0x1c), 4);
        assert_eq!(get_u32(&secs.text_properties, 0x0c), 1);
        assert_eq!(get_u64(&secs.text_properties, 0x20), text_len as u64);
    }

    #[test]
    fn build_sections_h16_prologue_rules() {
        let (mut hwx, _) = synthetic_h17_hwx();
        put_u32(&mut hwx, 8, ANE_V3_HWX_SUBTYPE_H16);
        // H16 forbids prologue == 0.
        assert!(build_sections(&hwx).is_err());

        // Set prologue to 1 at start of __text.
        let text_off = hwx.len()
            - get_u64(
                &build_sections(&synthetic_h17_hwx().0)
                    .unwrap()
                    .text_properties,
                0x20,
            ) as usize;
        put_u32(&mut hwx, text_off, 1);
        let secs = build_sections(&hwx).expect("H16 with prologue == 1 should parse");
        assert_eq!(secs.subtype, ANE_V3_HWX_SUBTYPE_H16);
    }

    #[test]
    fn build_sections_rejects_malformed_and_truncated_hwx() {
        // Empty / too small
        assert!(build_sections(&[]).is_err());
        assert!(build_sections(&[0u8; 31]).is_err());

        let (base, text_len) = synthetic_h15_hwx();
        let text_off = base.len() - text_len;

        // Bad magic
        let mut bad = base.clone();
        put_u32(&mut bad, 0, 0xdeadbeef);
        assert!(build_sections(&bad).is_err());

        // Bad cputype
        let mut bad = base.clone();
        put_u32(&mut bad, 4, 0x81);
        assert!(build_sections(&bad).is_err());

        // Unsupported subtype
        let mut bad = base.clone();
        put_u32(&mut bad, 8, 8);
        assert!(build_sections(&bad).is_err());

        // ncmds == 0 / > 64 / sizeofcmds OOB
        let mut bad = base.clone();
        put_u32(&mut bad, 16, 0);
        assert!(build_sections(&bad).is_err());
        let mut bad = base.clone();
        put_u32(&mut bad, 16, 65);
        assert!(build_sections(&bad).is_err());
        let mut bad = base.clone();
        put_u32(&mut bad, 20, 0x0fff_ffff);
        assert!(build_sections(&bad).is_err());

        // Truncated before end of __text
        assert!(build_sections(&base[..base.len() - 4]).is_err());

        // Out-of-bounds __text offset/size (overflow test)
        let mut bad_stream = vec![1u8; 16];
        bad_stream[1..16].fill(0);
        let in_cmd = build_segment_cmd("__FVMLIB", 1024, 1, &[("__in", 0x1000_0000, 1024, 0)]);
        let out_cmd = build_segment_cmd("__FVMLIB", 512, 2, &[("__out", 0x2000_0000, 512, 0)]);
        let desc_cmd = build_desc_cmd(&[(0, 0x1000_0000), (1, 0x2000_0000)]);
        let oob_text =
            build_segment_cmd("__TEXT", u64::MAX, 1, &[("__text", 0, u64::MAX, u32::MAX)]);
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![in_cmd.clone(), out_cmd.clone(), oob_text, desc_cmd.clone()],
            &bad_stream,
        ))
        .is_err());

        // Empty task stream (only prologue)
        let text_cmd_empty = build_segment_cmd(
            "__TEXT",
            16,
            1,
            &[(
                "__text",
                0,
                16,
                (32 + in_cmd.len() + out_cmd.len() + desc_cmd.len() + 152) as u32,
            )],
        );
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![
                in_cmd.clone(),
                out_cmd.clone(),
                text_cmd_empty,
                desc_cmd.clone()
            ],
            &bad_stream,
        ))
        .is_err());

        // Invalid register address in task stream (0x2000 is outside valid ranges)
        let mut bad = base.clone();
        let bad_reg = encode_reg_run(0x2000, 1, None);
        put_u32(&mut bad, text_off + 16 + 8 * 4, bad_reg);
        assert!(build_sections(&bad).is_err());

        // Masked register with invalid offset (+4 from 0x44d0 hits 0x44d4 which is exclusive end)
        let mut bad = base.clone();
        let bad_mask = encode_reg_mask(0x44d0, 1);
        put_u32(&mut bad, text_off + 16 + 8 * 4, bad_mask);
        assert!(build_sections(&bad).is_err());

        // Non-zero prologue reserved bytes
        let mut bad = base.clone();
        put_u32(&mut bad, text_off + 4, 1);
        assert!(build_sections(&bad).is_err());

        // Two outputs rejected
        let out2_cmd = build_segment_cmd("__FVMLIB", 512, 2, &[("__out2", 0x3000_0000, 512, 0)]);
        let t_off = (32 + out_cmd.len() + out2_cmd.len() + desc_cmd.len() + 152) as u32;
        let t_cmd = build_segment_cmd("__TEXT", 16, 1, &[("__text", 0, 16, t_off)]);
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![out_cmd.clone(), out2_cmd, t_cmd, desc_cmd.clone()],
            &bad_stream,
        ))
        .is_err());

        // Unmatched BAR slot base
        let bad_desc = build_desc_cmd(&[(0, 0x9999_0000), (1, 0x2000_0000)]);
        let mut stream = vec![0u8; 16];
        put_u32(&mut stream, 0, 1);
        stream.extend_from_slice(&encode_task(
            8,
            false,
            &[encode_reg_run(0x4500, 1, Some(0)), 0],
        ));
        let t_off = (32 + in_cmd.len() + out_cmd.len() + bad_desc.len() + 152) as u32;
        let t_cmd = build_segment_cmd(
            "__TEXT",
            stream.len() as u64,
            1,
            &[("__text", 0, stream.len() as u64, t_off)],
        );
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![in_cmd.clone(), out_cmd.clone(), t_cmd, bad_desc],
            &stream,
        ))
        .is_err());

        // Task stream with zero BAR slot references
        let mut stream = vec![0u8; 16];
        put_u32(&mut stream, 0, 1);
        stream.extend_from_slice(&encode_task(
            8,
            false,
            &[encode_reg_run(0x4500, 1, None), 0],
        ));
        let t_off = (32 + in_cmd.len() + out_cmd.len() + desc_cmd.len() + 152) as u32;
        let t_cmd = build_segment_cmd(
            "__TEXT",
            stream.len() as u64,
            1,
            &[("__text", 0, stream.len() as u64, t_off)],
        );
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![
                in_cmd.clone(),
                out_cmd.clone(),
                t_cmd.clone(),
                desc_cmd.clone()
            ],
            &stream,
        ))
        .is_err());

        // Non-zero task alignment padding between two tasks
        let mut padded_stream = vec![0u8; 16];
        put_u32(&mut padded_stream, 0, 1);
        padded_stream.extend_from_slice(&encode_task(
            8,
            false,
            &[encode_reg_run(0x4500, 1, Some(0)), 0],
        ));
        let pad_at = padded_stream.len();
        pad_to_16(&mut padded_stream);
        padded_stream[pad_at] = 0x01;
        padded_stream.extend_from_slice(&encode_task(
            8,
            false,
            &[encode_reg_run(0x4500, 1, Some(1)), 0],
        ));
        let pt_cmd = build_segment_cmd(
            "__TEXT",
            padded_stream.len() as u64,
            1,
            &[("__text", 0, padded_stream.len() as u64, t_off)],
        );
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![in_cmd.clone(), out_cmd.clone(), pt_cmd, desc_cmd.clone()],
            &padded_stream,
        ))
        .is_err());

        // Short descriptor command (< 0x890)
        let mut short_desc = vec![0u8; 0x888];
        put_u32(&mut short_desc, 0, 4);
        put_u32(&mut short_desc, 4, 0x888);
        put_u32(&mut short_desc, 8, 4);
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![in_cmd.clone(), out_cmd.clone(), t_cmd.clone(), short_desc],
            &stream,
        ))
        .is_err());

        // Invalid __FVMLIB prot (3) and zero vmsize
        let bad_fvmlib_prot =
            build_segment_cmd("__FVMLIB", 1024, 3, &[("__in", 0x1000_0000, 1024, 0)]);
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![
                bad_fvmlib_prot,
                out_cmd.clone(),
                t_cmd.clone(),
                desc_cmd.clone()
            ],
            &stream,
        ))
        .is_err());
        let bad_fvmlib_sz = build_segment_cmd("__FVMLIB", 0, 1, &[("__in", 0x1000_0000, 0, 0)]);
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![
                bad_fvmlib_sz,
                out_cmd.clone(),
                t_cmd.clone(),
                desc_cmd.clone()
            ],
            &stream,
        ))
        .is_err());

        // __DATA/__bss with wrong prot (must be 3)
        let bad_bss = build_segment_cmd("__DATA", 1024, 1, &[("__bss", 0x4000_0000, 1024, 0)]);
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            vec![
                in_cmd.clone(),
                out_cmd.clone(),
                bad_bss,
                t_cmd.clone(),
                desc_cmd.clone()
            ],
            &stream,
        ))
        .is_err());

        // Trailing bytes inside load command table (sizeofcmds > sum of cmd lengths)
        let mut bad_cmd_end = base.clone();
        let orig_sz = get_u32(&bad_cmd_end, 20);
        put_u32(&mut bad_cmd_end, 20, orig_sz + 8);
        assert!(build_sections(&bad_cmd_end).is_err());

        // Unaligned command length
        let mut bad_align = base;
        put_u32(&mut bad_align, 36, 76);
        assert!(build_sections(&bad_align).is_err());

        // Over 4 __FVMLIB surfaces rejected
        let mut five = vec![
            in_cmd.clone(),
            in_cmd.clone(),
            in_cmd.clone(),
            in_cmd,
            out_cmd,
            t_cmd,
            desc_cmd,
        ];
        assert!(build_sections(&build_hwx(
            ANE_V3_HWX_SUBTYPE_H15,
            std::mem::take(&mut five),
            &stream,
        ))
        .is_err());
    }

    #[test]
    fn abi3_program_in_place_mmap_mode() {
        let (hwx, _) = synthetic_h17_hwx();
        let expected_secs = build_sections(&hwx).unwrap();
        let state = Arc::new(Mutex::new(MockState {
            load_surfaces: vec![(4096, 1), (2048, 2), (8192, 1)],
            mmap_fill: 0x5a,
            ..Default::default()
        }));
        let transport = Box::new(MockDrmTransport {
            state: Arc::clone(&state),
        });

        let mut prog = Abi3Program::open(transport, &hwx, 1).expect("open in-place should succeed");
        assert!(prog.is_in_place());
        assert_eq!(prog.src_count(), 2);
        assert_eq!(prog.dst_count(), 1);
        assert_eq!(prog.src_size(0), 4096);
        assert_eq!(prog.src_size(1), 8192);
        assert_eq!(prog.src_size(2), 0);
        assert_eq!(prog.dst_size(0), 2048);
        assert_eq!(prog.dst_size(1), 0);
        assert!(prog.src_mut(2).is_none());
        assert!(prog.dst_slice(1).is_none());

        // Write inputs and inspect output slice
        prog.src_mut(0).unwrap()[..4].copy_from_slice(&[1, 2, 3, 4]);
        prog.src_mut(1).unwrap()[..4].copy_from_slice(&[5, 6, 7, 8]);
        assert_eq!(&prog.dst_slice(0).unwrap()[..4], &[0x5a; 4]);

        prog.exec().expect("in-place exec should succeed");

        let st = state.lock().unwrap();
        assert_eq!(st.load_called, 1);
        assert_eq!(st.loaded_hwx, hwx);
        assert_eq!(st.loaded_sections.len(), DRM_ANE_H16_SECTIONS);
        assert_eq!(
            st.loaded_sections[0],
            (DRM_ANE_H16_SECTION_GENERIC, expected_secs.generic)
        );
        assert_eq!(
            st.loaded_sections[1],
            (DRM_ANE_H16_SECTION_GENERIC + 1, expected_secs.operation)
        );
        assert_eq!(
            st.loaded_sections[2],
            (DRM_ANE_H16_SECTION_GENERIC + 2, expected_secs.procedure)
        );
        assert_eq!(
            st.loaded_sections[3],
            (
                DRM_ANE_H16_SECTION_GENERIC + 3,
                expected_secs.text_properties
            )
        );
        assert_eq!(
            st.mmap_calls,
            vec![
                (drm_ane_h16_mmap_offset(0), 4096, true),
                (drm_ane_h16_mmap_offset(1), 2048, false),
                (drm_ane_h16_mmap_offset(2), 8192, true),
            ]
        );
        assert_eq!(st.exec_calls, vec![(3, DRM_ANE_H16_EXEC_IN_PLACE, 0)]);
    }

    #[test]
    fn abi3_program_copy_mode_when_abi_minor_zero() {
        let (hwx, _) = synthetic_h15_hwx();
        let state = Arc::new(Mutex::new(MockState {
            load_surfaces: vec![(1024, 1), (512, 2), (256, 1)],
            exec_output_pattern: 0xc3,
            ..Default::default()
        }));
        let transport = Box::new(MockDrmTransport {
            state: Arc::clone(&state),
        });

        let mut prog =
            Abi3Program::open(transport, &hwx, 0).expect("copy-mode open should succeed");
        assert!(!prog.is_in_place());
        prog.src_mut(0).unwrap()[..4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        prog.src_mut(1).unwrap()[..4].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);
        prog.exec().expect("copy-mode exec should succeed");

        assert!(prog.dst_slice(0).unwrap().iter().all(|&b| b == 0xc3));
        let st = state.lock().unwrap();
        assert!(st.mmap_calls.is_empty());
        assert_eq!(st.exec_calls.len(), 1);
        assert_eq!(st.exec_calls[0].0, 3);
        assert_eq!(st.exec_calls[0].1, 0);
        assert_ne!(st.exec_calls[0].2, 0);
        assert_eq!(&st.exec_inputs[0][..4], &[0x11, 0x22, 0x33, 0x44]);
        assert_eq!(&st.exec_inputs[1][..4], &[0x55, 0x66, 0x77, 0x88]);
    }

    #[test]
    fn abi3_program_partial_mmap_failure_falls_back_to_copy_mode() {
        let (hwx, _) = synthetic_h17_hwx();
        let state = Arc::new(Mutex::new(MockState {
            load_surfaces: vec![(4096, 1), (2048, 2), (8192, 1)],
            fail_mmap_at: Some(1),
            mmap_fill: 0xaa,
            exec_output_pattern: 0x77,
            ..Default::default()
        }));
        let transport = Box::new(MockDrmTransport {
            state: Arc::clone(&state),
        });

        let mut prog = Abi3Program::open(transport, &hwx, 2).expect("fallback open should succeed");
        assert!(!prog.is_in_place());
        // Fresh copy-mode buffers must NOT contain the 0xaa sentinel from the dropped partial mmap.
        assert!(prog.src_mut(0).unwrap().iter().all(|&b| b == 0));
        assert!(prog.dst_slice(0).unwrap().iter().all(|&b| b == 0));
        assert!(prog.src_mut(1).unwrap().iter().all(|&b| b == 0));

        prog.exec().expect("fallback copy-mode exec should succeed");
        assert!(prog.dst_slice(0).unwrap().iter().all(|&b| b == 0x77));

        let st = state.lock().unwrap();
        assert_eq!(
            st.mmap_calls,
            vec![
                (drm_ane_h16_mmap_offset(0), 4096, true),
                (drm_ane_h16_mmap_offset(1), 2048, false),
            ]
        );
        assert_eq!(st.exec_calls.len(), 1);
        assert_eq!(st.exec_calls[0].1, 0);
        assert_ne!(st.exec_calls[0].2, 0);
        assert!(st.exec_inputs[0].iter().all(|&b| b == 0));
    }

    #[test]
    fn abi3_program_validates_h16_load_response() {
        let (hwx, _) = synthetic_h15_hwx();
        let bad_cases: Vec<MockState> = vec![
            MockState {
                load_err: Some("ioctl EIO".into()),
                ..Default::default()
            },
            MockState {
                load_surfaces: vec![(1024, 1)],
                ..Default::default()
            },
            MockState {
                load_surfaces: vec![(1024, 1), (512, 2), (256, 1), (256, 1), (256, 1)],
                ..Default::default()
            },
            MockState {
                load_surfaces: vec![(0, 1), (512, 2)],
                ..Default::default()
            },
            MockState {
                load_surfaces: vec![(1024, 1), (512, 3)],
                ..Default::default()
            },
        ];

        for case in bad_cases {
            let state = Arc::new(Mutex::new(case));
            let transport = Box::new(MockDrmTransport { state });
            assert!(Abi3Program::open(transport, &hwx, 1).is_err());
        }
    }
}
