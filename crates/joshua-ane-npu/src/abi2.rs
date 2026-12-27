//! Pure-Rust ABI 2 (M2 / H14 / T6021) `.anec` parser, 6-section builder, and
//! Linux DRM ioctl driver.
//!
//! Faithfully mirrors `joshuaswarren/omarchy-ane`'s `libane/ane_m2.h` and
//! `libane/ane_m2.c` in safe Rust, using `sha2::Sha256` for the `PROG_LOAD`
//! deduplication digest.

use std::collections::BTreeMap;
use std::sync::Mutex;

use sha2::{Digest, Sha256};

use crate::abi1::{parse_anec_header, ANEC_HEADER_SIZE};
use crate::drm::{AneTransport, MappedRegion};
use crate::uapi::{
    DrmAneExec, DrmAneExecIo, DrmAneGenericBind, DrmAneProgLoad, DrmAneSection, ANE_M2_MAX_BINDS,
    ANE_TILE_COUNT,
};

pub const ANE_M2_PRIORITY_DEFAULT: u32 = 2;
pub const ANE_M2_EXEC_TIMEOUT_MS: u32 = 30_000;
pub const ANE_M2_TILE_UNIT_SHIFT: u32 = 14;
pub const ANE_M2_GUARD_BYTES: u64 = 0x4000;
pub const ANE_M2_SCRATCH_BUFID: u32 = 0x40;
pub const ANE_M2_MAX_CALLS: usize = 128;

pub const ANE_M2_SEC_GENERIC: usize = 0;
pub const ANE_M2_SEC_KERNEL: usize = 1;
pub const ANE_M2_SEC_DESCRIPTOR: usize = 2;
pub const ANE_M2_SEC_OPERATION: usize = 3;
pub const ANE_M2_SEC_PROCEDURE: usize = 4;
pub const ANE_M2_SEC_TDPROP: usize = 5;
pub const ANE_M2_SEC_COUNT: usize = 6;

pub const ANE_M2_SECTION_IDS: [u32; ANE_M2_SEC_COUNT] = [1, 2, 3, 4, 5, 7];

const FRAME_BYTES: usize = 16;
const BAR_SLOTS: usize = 0x40;
const MAX_IO_TILES: u32 = 1 << 20;
const TILE_ALIGN_MASK: u64 = 0x3fff;

const TD_KDMA_LO: u32 = 0x1900;
const TD_KDMA_HI: u32 = 0x1a40;
const TD_DST: u32 = 0x1508;
const TD_SRC_A: u32 = 0x1110;
const TD_SRC_B: u32 = 0x1128;

const GENERIC_HEADER_SIZE: usize = 0x208;
const GENERIC_ENTRY_SIZE: usize = 0x30;
const OPERATION_RECORD_SIZE: usize = 0x40c;
const PROCEDURE_SIZE: usize = 0x18 + 0x20;
const TDPROP_SIZE: usize = 40;

/// Process-wide `(raw_fd_id, prog_id)` refcount matching `ane_m2_prog_refs` in
/// `omarchy-ane/libane/ane_m2.c`. The kernel tracks each `prog_id` once per DRM
/// file description, so only the last dropping handle calls `PROG_RELEASE`.
static PROG_REFS: Mutex<BTreeMap<(i32, u32), u32>> = Mutex::new(BTreeMap::new());

fn prog_ref_add(fd_id: i32, prog_id: u32) -> Result<(), String> {
    let mut map = PROG_REFS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = map.entry((fd_id, prog_id)).or_insert(0);
    *entry = entry
        .checked_add(1)
        .ok_or_else(|| format!("prog_id {prog_id} refcount overflow on fd {fd_id}"))?;
    Ok(())
}

fn prog_ref_drop(fd_id: i32, prog_id: u32) -> bool {
    let mut map = PROG_REFS.lock().unwrap_or_else(|e| e.into_inner());
    match map.get_mut(&(fd_id, prog_id)) {
        Some(count) if *count > 1 => {
            *count -= 1;
            false
        }
        Some(_) => {
            map.remove(&(fd_id, prog_id));
            true
        }
        None => true,
    }
}

/// One runtime buffer entry in the H14 model (`dir`: 0=input, 1=output, 2=scratch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct M2Io {
    pub buffer_id: u32,
    pub dir: u32,
    pub size: u64,
}

/// One operation-section BAR reference `{slot, tag}` plus metadata used during derivation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct M2Ref {
    pub slot: u32,
    pub tag: u32,
    pub addr: u32,
    pub payload0: u32,
}

/// Parsed H14 IO table and per-call operation references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct M2Model {
    pub io: Vec<M2Io>,
    pub scratch_io_index: Option<usize>,
    pub call_refs: Vec<Vec<M2Ref>>,
}

/// Six built firmware sections (`GENERIC`, `KERNEL`, `DESCRIPTOR`, `OPERATION`,
/// `PROCEDURE`, `TDPROP`) in [`ANE_M2_SECTION_IDS`] order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct M2Sections {
    pub sec: [Vec<u8>; ANE_M2_SEC_COUNT],
}

#[derive(Clone, Copy)]
struct H14Task {
    off: usize,
    words: u32,
}

fn rd_u16(buf: &[u8], off: usize) -> Result<u16, String> {
    let slice = buf
        .get(off..)
        .and_then(|s| s.get(..2))
        .ok_or_else(|| format!("H14 data truncated reading u16 at offset {off:#x}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn rd_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..)
        .and_then(|s| s.get(..4))
        .ok_or_else(|| format!("H14 data truncated reading u32 at offset {off:#x}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn wr_u32(buf: &mut [u8], off: usize, value: u32) -> Result<(), String> {
    let dst = buf
        .get_mut(off..)
        .and_then(|s| s.get_mut(..4))
        .ok_or_else(|| format!("H14 section write u32 out of bounds at offset {off:#x}"))?;
    dst.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn wr_u64(buf: &mut [u8], off: usize, value: u64) -> Result<(), String> {
    let dst = buf
        .get_mut(off..)
        .and_then(|s| s.get_mut(..8))
        .ok_or_else(|| format!("H14 section write u64 out of bounds at offset {off:#x}"))?;
    dst.copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn refuse(why: &str) -> String {
    format!("{why}; refusing to build (outside the proven envelope)")
}

fn record_payload_words(header: u32) -> usize {
    if (header & 0x8000_0000) != 0 {
        1 + ((header >> 15) & 0xffff).count_ones() as usize
    } else {
        (((header >> 15) & 0x3f) + 1) as usize
    }
}

fn split_h14_tasks(stream: &[u8], cap: usize) -> Result<Vec<H14Task>, String> {
    let mut tasks = Vec::new();
    let mut off = 0usize;

    while off < stream.len() {
        let rem = stream.len() - off;
        if rem < 4 {
            if stream[off..].iter().any(|&b| b != 0) {
                return Err(refuse("nonzero trailing bytes after the last task"));
            }
            break;
        }
        let words = u32::from(rd_u16(stream, off + 2)? & 0x7ff);
        if words == 0 {
            off = off.saturating_add(FRAME_BYTES).min(stream.len());
            continue;
        }
        if words < 8 {
            return Err(refuse(
                "task declares fewer words than the 8-word H14 header",
            ));
        }
        let task_bytes = (words as usize)
            .checked_mul(4)
            .ok_or_else(|| refuse("task byte length overflow"))?;
        if task_bytes > rem {
            return Err(refuse(
                "task declares more words than the task stream holds",
            ));
        }
        let task_end = off
            .checked_add(task_bytes)
            .ok_or_else(|| refuse("task end offset overflow"))?;
        let end = task_end
            .checked_add(15)
            .map(|v| v & !15usize)
            .unwrap_or(stream.len())
            .min(stream.len());
        if stream[task_end..end].iter().any(|&b| b != 0) {
            return Err(refuse("nonzero bytes in a 16-byte task alignment gap"));
        }
        if tasks.len() == cap {
            return Err(refuse("more tasks than the builder envelope holds"));
        }
        tasks.push(H14Task { off, words });
        off = end;
    }

    Ok(tasks)
}

fn task_slice<'a>(stream: &'a [u8], task: H14Task) -> Result<&'a [u8], String> {
    let len = (task.words as usize)
        .checked_mul(4)
        .ok_or_else(|| refuse("task byte length overflow"))?;
    stream
        .get(task.off..)
        .and_then(|s| s.get(..len))
        .ok_or_else(|| refuse("task slice out of stream bounds"))
}

fn pick_smallest_fit_channel(model: &M2Model, dir: u32, reach: u64) -> Option<u32> {
    let mut best: Option<(u64, u32)> = None;
    for io in &model.io {
        if io.dir != dir || io.size < reach {
            continue;
        }
        match best {
            None => best = Some((io.size, io.buffer_id)),
            Some((best_sz, best_id))
                if io.size < best_sz || (io.size == best_sz && io.buffer_id < best_id) =>
            {
                best = Some((io.size, io.buffer_id));
            }
            Some(_) => {}
        }
    }
    best.map(|(_, id)| id)
}

fn pick_unique_fit_channel(model: &M2Model, dir: u32, reach: u64) -> Option<u32> {
    let mut found = None;
    let mut matches = 0u32;
    for io in &model.io {
        if io.dir != dir || io.size < reach {
            continue;
        }
        found = Some(io.buffer_id);
        matches += 1;
    }
    (matches == 1).then_some(found).flatten()
}

fn input_channel_covers_offset(model: &M2Model, bufid: u32, max_offset: u32) -> bool {
    model
        .io
        .iter()
        .any(|io| io.dir == 0 && io.buffer_id == bufid && u64::from(max_offset) < io.size)
}

fn scratch_eligible_addr(addr: u32) -> bool {
    addr == TD_DST
        || (TD_KDMA_LO..TD_KDMA_HI).contains(&addr)
        || addr == TD_SRC_A
        || addr == TD_SRC_B
}

#[allow(clippy::too_many_arguments)]
fn bar_ref_tag_extents(
    addr: u32,
    slot: usize,
    max_offset_dst: u32,
    max_offset_src: u32,
    is_matmul: bool,
    src_a_count: u32,
    src_a_rank: Option<u32>,
    slot_is_dst: bool,
    slot_scratch_init: bool,
    scratch_bufid: u32,
    model: &M2Model,
) -> Result<u32, String> {
    if (TD_KDMA_LO..TD_KDMA_HI).contains(&addr) {
        return Ok(2);
    }
    if addr == TD_DST {
        if let Some(tag) = pick_smallest_fit_channel(model, 1, u64::from(max_offset_dst) + 1) {
            return Ok(tag);
        }
        if scratch_bufid != 0 && slot_scratch_init {
            return Ok(scratch_bufid);
        }
        return Err(refuse(
            "BAR-ref dst slot has no bound output channel covering its offset",
        ));
    }
    if addr == TD_SRC_A || addr == TD_SRC_B {
        if slot <= 1 {
            return Ok(2);
        }
        if is_matmul {
            if let Some(rank) = src_a_rank {
                let candidate = 5u32.saturating_add(rank);
                if !input_channel_covers_offset(model, candidate, max_offset_src) {
                    return Err(refuse(
                        "BAR-ref ranked src register's offset overflows its bound input channel",
                    ));
                }
                return Ok(candidate);
            }
            if addr == TD_SRC_B && !slot_is_dst {
                if (slot as u32) < 5u32.saturating_add(src_a_count) {
                    return Err(refuse(
                        "BAR-ref matmul srcB slot aliases a ranked srcA input channel",
                    ));
                }
                if !input_channel_covers_offset(model, slot as u32, max_offset_src) {
                    return Err(refuse(
                        "BAR-ref matmul srcB register's offset overflows its bound input channel",
                    ));
                }
                return Ok(slot as u32);
            }
        }
        if !slot_is_dst {
            if let Some(tag) = pick_unique_fit_channel(model, 0, u64::from(max_offset_src) + 1) {
                return Ok(tag);
            }
            return Err(refuse(
                "BAR-ref pure-read src register has no unique bound input channel covering its offset",
            ));
        }
        if slot_scratch_init && scratch_bufid != 0 {
            return Ok(scratch_bufid);
        }
        return Err(refuse(
            "BAR-ref src register's slot requires scratch merge (read-after-write) which is disabled or uninitialized",
        ));
    }
    if matches!(addr, 0x1120 | 0x1124 | 0x112c) {
        return Err(refuse(
            "BAR-ref record sits between the two known source bases; its surface is not identified",
        ));
    }
    Err(refuse(
        "BAR-ref record outside the known register roles (sources 0x1110/0x1128, destination 0x1508, KernelDMA 0x1900..0x1a40)",
    ))
}

fn bar_ref_tag_legacy(addr: u32, slot: usize) -> Result<u32, String> {
    if (TD_KDMA_LO..TD_KDMA_HI).contains(&addr) {
        return Ok(2);
    }
    if addr == TD_DST {
        return Ok(4);
    }
    if addr == TD_SRC_A || addr == TD_SRC_B {
        if slot <= 1 {
            return Ok(2);
        }
        if slot <= 3 {
            return Err(refuse(
                "BAR slot 2/3 on a TileDMA source base collides with the section-tag namespace",
            ));
        }
        return Ok(if addr == TD_SRC_A { 5 } else { 6 });
    }
    if matches!(addr, 0x1120 | 0x1124 | 0x112c) {
        return Err(refuse(
            "BAR-ref record sits between the two known source bases; its surface is not identified",
        ));
    }
    Err(refuse(
        "BAR-ref record outside the known register roles (sources 0x1110/0x1128, destination 0x1508, KernelDMA 0x1900..0x1a40)",
    ))
}

struct SlotScan {
    max_offset_dst: [u32; BAR_SLOTS],
    max_offset_src: [u32; BAR_SLOTS],
    has_dst: [bool; BAR_SLOTS],
    scratch_init: [bool; BAR_SLOTS],
    rank_src_a: [Option<u32>; BAR_SLOTS],
    rank_blend: [Option<u32>; BAR_SLOTS],
    src_a_count: u32,
    is_matmul: bool,
    blend_mode: bool,
}

fn scan_slots(stream: &[u8], tasks: &[H14Task]) -> Result<SlotScan, String> {
    let mut max_offset_dst = [0u32; BAR_SLOTS];
    let mut max_offset_src = [0u32; BAR_SLOTS];
    let mut has_dst = [false; BAR_SLOTS];
    let mut first_dst_task = [None::<usize>; BAR_SLOTS];
    let mut first_src_task = [None::<usize>; BAR_SLOTS];
    let mut seen_src_a = [false; BAR_SLOTS];
    let mut seen_src_b = [false; BAR_SLOTS];

    for (t, &task) in tasks.iter().enumerate() {
        let tp = task_slice(stream, task)?;
        let words = task.words as usize;
        let mut idx = if (rd_u32(tp, 28)? & 3) == 3 { 9 } else { 8 };

        while idx < words {
            let h = rd_u32(tp, idx * 4)?;
            let rec_count = record_payload_words(h);
            let next_idx = idx
                .checked_add(1)
                .and_then(|v| v.checked_add(rec_count))
                .ok_or_else(|| refuse("record index overflow"))?;
            if next_idx > words {
                return Err(refuse(
                    "record declares more payload words than its task holds",
                ));
            }
            if (h & 0x8000_0000) == 0 && (h & 0x2000_0000) != 0 {
                if (h & 0x1000_0000) != 0 {
                    return Err(refuse(
                        "BAR-ref header has bit 28 set; the slot field width (28:23 vs 27:23) is not decided by any decoded case",
                    ));
                }
                let slot = ((h >> 23) & 0x3f) as usize;
                let addr = (h & 0x7fff) * 4;
                let p0 = rd_u32(tp, (idx + 1) * 4)?;
                if addr == TD_DST {
                    has_dst[slot] = true;
                    first_dst_task[slot].get_or_insert(t);
                    max_offset_dst[slot] = max_offset_dst[slot].max(p0);
                } else if addr == TD_SRC_A {
                    first_src_task[slot].get_or_insert(t);
                    max_offset_src[slot] = max_offset_src[slot].max(p0);
                    seen_src_a[slot] = true;
                } else if addr == TD_SRC_B {
                    first_src_task[slot].get_or_insert(t);
                    max_offset_src[slot] = max_offset_src[slot].max(p0);
                    seen_src_b[slot] = true;
                } else if (TD_KDMA_LO..TD_KDMA_HI).contains(&addr) {
                    first_src_task[slot].get_or_insert(t);
                }
            }
            idx = next_idx;
        }
    }

    let mut scratch_init = [false; BAR_SLOTS];
    for i in 0..BAR_SLOTS {
        if let (Some(dst_t), Some(src_t)) = (first_dst_task[i], first_src_task[i]) {
            scratch_init[i] = dst_t < src_t;
        }
    }

    let mut rank_src_a = [None; BAR_SLOTS];
    let mut src_a_slots = Vec::new();
    let mut src_b_only_slots = Vec::new();
    for i in 2..BAR_SLOTS {
        if seen_src_a[i] && !has_dst[i] {
            rank_src_a[i] = Some(src_a_slots.len() as u32);
            src_a_slots.push(i);
        }
        if seen_src_b[i] && !seen_src_a[i] && !has_dst[i] {
            src_b_only_slots.push(i);
        }
    }

    let is_matmul = src_a_slots.len() >= 2;
    let mut rank_blend = [None; BAR_SLOTS];
    let mut blend_mode = false;
    if !is_matmul {
        let src_b_lo = src_b_only_slots.iter().copied().filter(|&s| s > 1).min();
        let src_a_hi = src_a_slots.iter().copied().max().unwrap_or(0);
        if let Some(lo) = src_b_lo {
            if src_a_hi != 0 && lo < src_a_hi {
                blend_mode = true;
                let mut rank = 0u32;
                for &s in src_b_only_slots.iter().rev() {
                    if s > 1 {
                        rank_blend[s] = Some(5 + rank);
                        rank += 1;
                    }
                }
                for &s in &src_a_slots {
                    rank_blend[s] = Some(5 + rank);
                    rank += 1;
                }
            }
        }
    }

    Ok(SlotScan {
        max_offset_dst,
        max_offset_src,
        has_dst,
        scratch_init,
        rank_src_a,
        rank_blend,
        src_a_count: src_a_slots.len() as u32,
        is_matmul,
        blend_mode,
    })
}

fn refs_of_task(
    tp: &[u8],
    words: u32,
    scan: &SlotScan,
    model: &M2Model,
    in_channels: u32,
    scratch_bufid: u32,
) -> Result<Vec<M2Ref>, String> {
    let mut out: Vec<M2Ref> = Vec::new();
    let word_count = words as usize;
    let mut idx = if (rd_u32(tp, 28)? & 3) == 3 { 9 } else { 8 };

    while idx < word_count {
        let h = rd_u32(tp, idx * 4)?;
        let rec_count = record_payload_words(h);
        let next_idx = idx
            .checked_add(1)
            .and_then(|v| v.checked_add(rec_count))
            .ok_or_else(|| refuse("record index overflow"))?;
        if next_idx > word_count {
            return Err(refuse(
                "record declares more payload words than its task holds",
            ));
        }
        if (h & 0x8000_0000) == 0 && (h & 0x2000_0000) != 0 {
            if (h & 0x1000_0000) != 0 {
                return Err(refuse(
                    "BAR-ref header has bit 28 set; the slot field width (28:23 vs 27:23) is not decided by any decoded case",
                ));
            }
            let slot = ((h >> 23) & 0x3f) as usize;
            let addr = (h & 0x7fff) * 4;
            let p0 = rd_u32(tp, (idx + 1) * 4)?;

            let is_src = addr == TD_SRC_A || addr == TD_SRC_B;
            let tag = if scan.blend_mode && is_src && slot > 1 {
                if let Some(blend_tag) = scan.rank_blend[slot] {
                    if !input_channel_covers_offset(model, blend_tag, scan.max_offset_src[slot]) {
                        return Err(refuse(
                            "BAR-ref blend src register's offset overflows its bound input channel",
                        ));
                    }
                    blend_tag
                } else {
                    if !scan.scratch_init[slot] || scratch_bufid == 0 {
                        return Err(refuse(
                            "blend-program scratch slot read without prior write or with scratch disabled",
                        ));
                    }
                    scratch_bufid
                }
            } else if scan.is_matmul
                || scan.blend_mode
                || addr == TD_DST
                || (is_src
                    && (((slot == 2 || slot == 3) && scan.has_dst[slot])
                        || (slot > 1 && !scan.has_dst[slot] && in_channels == 1)))
            {
                bar_ref_tag_extents(
                    addr,
                    slot,
                    scan.max_offset_dst[slot],
                    scan.max_offset_src[slot],
                    scan.is_matmul,
                    scan.src_a_count,
                    scan.rank_src_a[slot],
                    scan.has_dst[slot],
                    scan.scratch_init[slot],
                    scratch_bufid,
                    model,
                )?
            } else {
                bar_ref_tag_legacy(addr, slot)?
            };

            if let Some(existing) = out.iter_mut().find(|r| r.slot == slot as u32) {
                if existing.tag != tag {
                    if scratch_bufid != 0
                        && scan.scratch_init[slot]
                        && scratch_eligible_addr(existing.addr)
                        && scratch_eligible_addr(addr)
                    {
                        existing.tag = scratch_bufid;
                    } else {
                        return Err(refuse(
                            "same-task BAR slot conflict across incompatible register tags",
                        ));
                    }
                }
            } else {
                if out.len() == ANE_M2_MAX_BINDS {
                    return Err(refuse("more refs in one task than the model holds"));
                }
                out.push(M2Ref {
                    slot: slot as u32,
                    tag,
                    addr,
                    payload0: p0,
                });
            }
        }
        idx = next_idx;
    }

    Ok(out)
}

fn derive_refs(
    stream: &[u8],
    tasks: &[H14Task],
    model: &mut M2Model,
    scratch_bufid: u32,
) -> Result<bool, String> {
    let in_channels = model.io.iter().filter(|io| io.dir == 0).count() as u32;
    let scan = scan_slots(stream, tasks)?;

    let mut union_tag = [None::<u32>; BAR_SLOTS];
    let mut union_addr_any = [0u32; BAR_SLOTS];
    let mut union_slots = Vec::new();
    let mut scratch_used = false;

    for (t, &task) in tasks.iter().enumerate() {
        let tp = task_slice(stream, task)?;
        let task_refs = refs_of_task(tp, task.words, &scan, model, in_channels, scratch_bufid)?;
        for r in task_refs {
            let s = r.slot as usize;
            match union_tag[s] {
                None => {
                    union_tag[s] = Some(r.tag);
                    union_addr_any[s] = r.addr;
                    union_slots.push(s);
                }
                Some(prev) if prev == r.tag => {}
                Some(prev) => {
                    if scratch_bufid != 0 {
                        let prev_addr = union_addr_any[s];
                        if !scan.scratch_init[s]
                            || !scratch_eligible_addr(prev_addr)
                            || !scratch_eligible_addr(r.addr)
                        {
                            return Err(refuse(&format!(
                                "task {t}: BAR slot {s} has a non-mergeable mix (refs at {prev_addr:#x} and {:#x} are not both TileDMA dst or KernelDMA); scratch merge is unsafe",
                                r.addr
                            )));
                        }
                        union_tag[s] = Some(scratch_bufid);
                        scratch_used = true;
                    } else {
                        return Err(refuse(&format!(
                            "task {t}: BAR slot {s} resolves to tag {} here and tag {prev} in an earlier task; slot must be unique across the whole program",
                            r.tag
                        )));
                    }
                }
            }
        }
    }

    union_slots.sort_unstable();
    if union_slots.len() > ANE_M2_MAX_BINDS {
        return Err(refuse("more union refs than the model holds"));
    }

    let mut unified = Vec::with_capacity(union_slots.len());
    let mut scratch_slots = 0u32;
    for s in union_slots {
        let tag = union_tag[s].unwrap_or(0);
        let mut known = tag == 2;
        if scratch_bufid != 0 && tag == scratch_bufid {
            known = true;
            scratch_used = true;
            scratch_slots += 1;
            if scratch_slots > 1 {
                return Err(refuse(
                    "multiple BAR slots resolved to scratch_bufid; only one scratch slot is supported",
                ));
            }
        }
        if !known {
            known = model.io.iter().any(|io| io.buffer_id == tag);
        }
        if !known {
            return Err(refuse(
                "a ref names a tag outside the kernel section, the scratch buffer, and the bound channels",
            ));
        }
        unified.push(M2Ref {
            slot: s as u32,
            tag,
            addr: 0,
            payload0: 0,
        });
    }

    if unified.is_empty() {
        return Err(refuse("the task stream holds no BAR-ref record"));
    }

    model.call_refs = vec![unified];
    Ok(scratch_used)
}

fn scratch_size_bytes(
    stream: &[u8],
    tasks: &[H14Task],
    scratch_slot: u32,
    output_size: u64,
) -> Result<u64, String> {
    let mut max_payload = 0u64;
    for &task in tasks {
        let tp = task_slice(stream, task)?;
        let words = task.words as usize;
        let mut idx = if (rd_u32(tp, 28)? & 3) == 3 { 9 } else { 8 };
        while idx < words {
            let h = rd_u32(tp, idx * 4)?;
            let rec_count = record_payload_words(h);
            let next_idx = idx
                .checked_add(1)
                .and_then(|v| v.checked_add(rec_count))
                .ok_or_else(|| refuse("record index overflow"))?;
            if next_idx > words {
                return Err(refuse(
                    "record declares more payload words than its task holds",
                ));
            }
            if (h & 0x8000_0000) == 0 && (h & 0x2000_0000) != 0 {
                let slot = (h >> 23) & 0x3f;
                if slot == scratch_slot && rec_count >= 1 {
                    let p0 = u64::from(rd_u32(tp, (idx + 1) * 4)?);
                    max_payload = max_payload.max(p0);
                }
            }
            idx = next_idx;
        }
    }
    let total = max_payload
        .checked_add(output_size)
        .and_then(|v| v.checked_add(TILE_ALIGN_MASK))
        .ok_or_else(|| refuse("scratch buffer size overflow"))?;
    Ok(total & !TILE_ALIGN_MASK)
}

fn tdprop_block_count(desc: &[u8]) -> Result<u32, String> {
    if desc.len() < 4 {
        return Err(refuse("tdprop header is truncated"));
    }
    let w0 = rd_u32(desc, 0)?;
    let stride = if (w0 & 4) != 0 { 0x30usize } else { 0x10usize };
    let mut cur = stride;
    let mut last = 0usize;
    let mut walked = 0u32;

    while cur < desc.len() {
        if desc.len() - cur < 4 {
            return Err(refuse("tdprop block header is truncated"));
        }
        let blk = u32::from(rd_u16(desc, cur + 2)? & 0x7ff);
        last = cur;
        if blk == 0 {
            return Err(refuse("tdprop walk hit a zero block word"));
        }
        let step = (((blk << 2) + 0xf) & 0x3ff0) as usize;
        cur = cur
            .checked_add(step)
            .ok_or_else(|| refuse("tdprop block offset overflow"))?;
        walked += 1;
    }

    if (w0 & 1) != 0 && desc.len() > stride {
        if desc.len() - last < 0x1c {
            return Err(refuse("tdprop tail word is truncated"));
        }
        if rd_u32(desc, last + 0x18)? != 0 {
            return Err(refuse("tdprop tail word not zero"));
        }
    }

    Ok(walked)
}

fn emit_io_sections(model: &M2Model, desc: Vec<u8>, kern: Vec<u8>) -> Result<M2Sections, String> {
    // GENERIC section: 0x208-byte header + 0x30-byte entries.
    let gen_size = model
        .io
        .len()
        .checked_mul(GENERIC_ENTRY_SIZE)
        .and_then(|n| n.checked_add(GENERIC_HEADER_SIZE))
        .ok_or_else(|| refuse("generic section size overflow"))?;
    let mut gen = vec![0u8; gen_size];
    wr_u32(&mut gen, 0x00, 1)?;
    wr_u32(&mut gen, 0x04, 0x10)?;
    wr_u32(&mut gen, 0x204, model.io.len() as u32)?;
    for (k, io) in model.io.iter().enumerate() {
        let e = GENERIC_HEADER_SIZE + GENERIC_ENTRY_SIZE * k;
        let (type_field, dir_field) = if io.dir == 2 {
            (0, 1)
        } else {
            (io.dir, if io.dir != 0 { 2 } else { 1 })
        };
        wr_u32(&mut gen, e, 1)?;
        wr_u32(&mut gen, e + 0x04, io.buffer_id)?;
        wr_u32(&mut gen, e + 0x08, type_field)?;
        wr_u32(&mut gen, e + 0x10, dir_field)?;
        wr_u64(&mut gen, e + 0x20, io.size)?;
        wr_u32(&mut gen, e + 0x28, 0xffff)?;
    }

    // OPERATION section: u32 count + N * 0x40c-byte records.
    let calls = model.call_refs.len();
    let oper_size = calls
        .checked_mul(OPERATION_RECORD_SIZE)
        .and_then(|n| n.checked_add(4))
        .ok_or_else(|| refuse("operation section size overflow"))?;
    let mut oper = vec![0u8; oper_size];
    wr_u32(&mut oper, 0, calls as u32)?;
    for (k, refs) in model.call_refs.iter().enumerate() {
        let rec = 4 + OPERATION_RECORD_SIZE * k;
        wr_u32(&mut oper, rec + 0x08, refs.len() as u32)?;
        for (j, r) in refs.iter().enumerate() {
            wr_u32(&mut oper, rec + 0x0c + 8 * j, r.slot)?;
            wr_u32(&mut oper, rec + 0x0c + 8 * j + 4, r.tag)?;
        }
    }

    // PROCEDURE section: fixed 0x38 bytes mirroring h14conv procedure.bin.
    let mut proc = vec![0u8; PROCEDURE_SIZE];
    wr_u32(&mut proc, 0x00, 1)?;
    wr_u64(&mut proc, 0x08, 0x18)?;
    wr_u64(&mut proc, 0x10, 0x20)?;
    wr_u32(&mut proc, 0x18, 1)?;
    wr_u32(&mut proc, 0x1c, 3)?;
    wr_u32(&mut proc, 0x20, 0)?;
    wr_u32(&mut proc, 0x24, 0)?;
    wr_u32(&mut proc, 0x28, 1)?;
    wr_u32(&mut proc, 0x2c, 0)?;
    wr_u32(&mut proc, 0x30, 0xffff_ffff)?;
    wr_u32(&mut proc, 0x34, 4)?;

    // TDPROP section: one segment covering the whole descriptor.
    let blocks = tdprop_block_count(&desc)?;
    if blocks == 0 {
        return Err(refuse(
            "tdprop walk found no block; the firmware deep check would reject the descriptor",
        ));
    }
    let mut tdp = vec![0u8; TDPROP_SIZE];
    wr_u32(&mut tdp, 0x00, 1)?;
    wr_u32(&mut tdp, 0x08, 0)?;
    wr_u32(&mut tdp, 0x0c, blocks)?;
    wr_u64(&mut tdp, 0x10, 0)?;
    wr_u64(&mut tdp, 0x18, 0)?;
    wr_u64(&mut tdp, 0x20, desc.len() as u64)?;

    Ok(M2Sections {
        sec: [gen, kern, desc, oper, proc, tdp],
    })
}

/// Compute `logical_size + ANE_M2_GUARD_BYTES` with overflow checking.
pub fn bo_size(logical_size: u64) -> Result<u64, String> {
    let total = logical_size
        .checked_add(ANE_M2_GUARD_BYTES)
        .ok_or_else(|| {
            format!("BO size overflow for {logical_size} + guard {ANE_M2_GUARD_BYTES}")
        })?;
    let len = usize::try_from(total).map_err(|_| format!("BO size {total} overflows usize"))?;
    isize::try_from(len).map_err(|_| format!("BO size {total} exceeds isize::MAX"))?;
    Ok(total)
}

/// Parse an H14 `.anec` image and build its [`M2Model`] and six [`M2Sections`].
pub fn build_program(anec: &[u8]) -> Result<(M2Model, M2Sections), String> {
    build_program_with_scratch(anec, ANE_M2_SCRATCH_BUFID)
}

fn build_program_with_scratch(
    anec: &[u8],
    scratch_bufid: u32,
) -> Result<(M2Model, M2Sections), String> {
    if anec.len() < ANEC_HEADER_SIZE {
        return Err(refuse("anec shorter than the H14 header layout"));
    }
    let header = parse_anec_header(anec)?;
    let payload = header.size;
    let first_task = header.td_size;
    let task_count = header.td_count;
    let tsk_size = header.tsk_size;
    let krn_size = header.krn_size;
    let input_count = header.src_count;
    let version = header.dst_count;

    if payload != (anec.len() - ANEC_HEADER_SIZE) as u64 {
        return Err(refuse("header payload size disagrees with file size"));
    }
    if version != 1 {
        return Err(refuse("anec header version word is not the emitted 1"));
    }
    if !(1..=3).contains(&input_count) {
        return Err(refuse("inputCount outside [1,3]"));
    }
    if krn_size > payload {
        return Err(refuse("constant region is larger than the payload"));
    }
    let const_off = payload - krn_size;
    if (const_off & 0x3f) != 0 {
        return Err(refuse(
            "constant region is not 64-byte aligned (the encoder emits align_up(stream, 64))",
        ));
    }
    if tsk_size > const_off {
        return Err(refuse("task stream reaches into the constant region"));
    }

    // H14 channel contract: inputs at 5..5+input_count (dir 0), output at 4 (dir 1).
    let io_count = (input_count + 1) as usize;
    let mut io = Vec::with_capacity(io_count);
    for k in 0..io_count {
        let (b, dir) = if k < input_count as usize {
            (5u32 + k as u32, 0u32)
        } else {
            (4u32, 1u32)
        };
        if (b as usize) >= TILE_COUNT || b == 2 || b == 3 {
            return Err(refuse("io channel id collides with a section id"));
        }
        let tiles = header.tiles[b as usize];
        if tiles == 0 || tiles > MAX_IO_TILES {
            return Err(refuse("unusable tile count for an io channel"));
        }
        io.push(M2Io {
            buffer_id: b,
            dir,
            size: u64::from(tiles) << ANE_M2_TILE_UNIT_SHIFT,
        });
    }

    if tsk_size < FRAME_BYTES as u64 {
        return Err(refuse("task stream is shorter than one frame"));
    }
    let tsk_len =
        usize::try_from(tsk_size).map_err(|_| refuse("task stream size overflows usize"))?;
    let desc = anec
        .get(ANEC_HEADER_SIZE..)
        .and_then(|s| s.get(..tsk_len))
        .ok_or_else(|| refuse("task stream out of anec bounds"))?
        .to_vec();
    if desc[..FRAME_BYTES].iter().any(|&b| b != 0) {
        return Err(refuse("task frame not zero"));
    }

    let tasks = split_h14_tasks(&desc, ANE_M2_MAX_CALLS)?;
    if tasks.is_empty() {
        return Err(refuse("the task stream holds no task"));
    }
    if tasks.len() as u32 != task_count {
        return Err(refuse(
            "walked task count disagrees with the header taskCount",
        ));
    }
    let walked_first_bytes = tasks[0]
        .words
        .checked_mul(4)
        .ok_or_else(|| refuse("first task byte size overflow"))?;
    if first_task != walked_first_bytes {
        return Err(refuse(
            "firstTaskBytes disagrees with the walked first task",
        ));
    }

    let mut model = M2Model {
        io,
        scratch_io_index: None,
        call_refs: Vec::new(),
    };
    let scratch_used = derive_refs(&desc, &tasks, &mut model, scratch_bufid)?;
    if scratch_used {
        let scratch_slot = model.call_refs[0]
            .iter()
            .find(|r| r.tag == ANE_M2_SCRATCH_BUFID)
            .map(|r| r.slot)
            .ok_or_else(|| refuse("scratch merge requested but no ref uses scratch_bufid 0x40"))?;
        let output_size = model.io[input_count as usize].size;
        let walked = scratch_size_bytes(&desc, &tasks, scratch_slot, output_size)?;
        let declared_scratch = u64::from(header.tiles[3]) << ANE_M2_TILE_UNIT_SHIFT;
        let scratch_bytes = walked
            .max(declared_scratch)
            .checked_add(ANE_M2_GUARD_BYTES)
            .ok_or_else(|| refuse("scratch buffer size overflows uint64"))?;
        if model.io.len() >= ANE_M2_MAX_BINDS {
            return Err(refuse("io table full; cannot add scratch entry"));
        }
        model.scratch_io_index = Some(model.io.len());
        model.io.push(M2Io {
            buffer_id: ANE_M2_SCRATCH_BUFID,
            dir: 2,
            size: scratch_bytes,
        });
    }

    let const_off_usize =
        usize::try_from(const_off).map_err(|_| refuse("constant region offset overflows usize"))?;
    let krn_len =
        usize::try_from(krn_size).map_err(|_| refuse("kernel section size overflows usize"))?;
    let kern_start = ANEC_HEADER_SIZE
        .checked_add(const_off_usize)
        .ok_or_else(|| refuse("kernel section start overflow"))?;
    let kern = anec
        .get(kern_start..)
        .and_then(|s| s.get(..krn_len))
        .ok_or_else(|| refuse("kernel section out of anec bounds"))?
        .to_vec();

    let secs = emit_io_sections(&model, desc, kern)?;
    Ok((model, secs))
}

/// Compute the driver's `PROG_LOAD` dedup key: SHA-256 over
/// `(u64 id LE, u64 size LE, bytes)` for each section in [`ANE_M2_SECTION_IDS`] order.
pub fn program_digest(secs: &M2Sections) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for (idx, &id) in ANE_M2_SECTION_IDS.iter().enumerate() {
        let bytes = secs.sec[idx].as_slice();
        hasher.update(u64::from(id).to_le_bytes());
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    hasher.finalize().into()
}

struct BoHandle {
    region: MappedRegion,
    handle: u32,
}

impl BoHandle {
    fn release(self, transport: &dyn AneTransport) {
        drop(self.region);
        let _ = transport.bo_free(self.handle);
    }
}

/// RAII owner ensuring `prog_release` (via process-wide refcount), `munmap`,
/// and `bo_free` execute before `transport` drops and closes the DRM fd — on
/// both normal drop and mid-`open` error unwinds.
struct Abi2Resources {
    prog_id: Option<u32>,
    sec_bos: [Option<BoHandle>; ANE_M2_SEC_COUNT],
    io_bos: Vec<BoHandle>,
    transport: Box<dyn AneTransport>,
}

impl Abi2Resources {
    fn new(transport: Box<dyn AneTransport>) -> Self {
        Self {
            prog_id: None,
            sec_bos: std::array::from_fn(|_| None),
            io_bos: Vec::new(),
            transport,
        }
    }

    fn alloc_bo(&self, logical_size: u64) -> Result<BoHandle, String> {
        let alloc_size = bo_size(logical_size)?;
        let alloc_len = usize::try_from(alloc_size)
            .map_err(|_| format!("BO size {alloc_size} overflows usize"))?;
        let init = self.transport.bo_init(alloc_size)?;
        let mut region = match self.transport.mmap_region(init.offset, alloc_len, true) {
            Ok(r) => r,
            Err(err) => {
                let _ = self.transport.bo_free(init.handle);
                return Err(err);
            }
        };
        let region_len = region.len();
        let writable = region.as_mut_slice().is_some();
        if region_len < alloc_len || !writable {
            drop(region);
            let _ = self.transport.bo_free(init.handle);
            return Err(format!(
                "GEM BO handle {} mmap invalid (got {region_len} bytes, writable={writable}, need {alloc_len})",
                init.handle
            ));
        }
        Ok(BoHandle {
            region,
            handle: init.handle,
        })
    }

    fn release_section_bos(&mut self) {
        for slot in &mut self.sec_bos {
            if let Some(bo) = slot.take() {
                bo.release(&*self.transport);
            }
        }
    }
}

impl Drop for Abi2Resources {
    fn drop(&mut self) {
        if let Some(prog_id) = self.prog_id.take() {
            if prog_ref_drop(self.transport.raw_fd_id(), prog_id) {
                let _ = self.transport.prog_release(prog_id);
            }
        }
        self.release_section_bos();
        for bo in self.io_bos.drain(..) {
            bo.release(&*self.transport);
        }
    }
}

const TILE_COUNT: usize = ANE_TILE_COUNT;

/// Loaded ABI 2 (M2 / H14) ANE program owning its IO GEM BOs, mappings, and
/// process-wide `(fd, prog_id)` program reference.
pub struct Abi2Program {
    res: Abi2Resources,
    model: M2Model,
    prog_id: u32,
    proc_id: u32,
}

impl Abi2Program {
    /// Parse `anec_bytes`, attempt `PROG_LOOKUP` reuse by SHA-256 section
    /// digest, otherwise allocate section BOs largest-first and call
    /// `PROG_LOAD`, allocate zero-initialized IO BOs with a +16 KiB DART guard
    /// page, create a procedure handle via `PROC_CREATE`, and drop client
    /// section BO copies immediately after `PROC_CREATE`.
    pub fn open(transport: Box<dyn AneTransport>, anec_bytes: &[u8]) -> Result<Self, String> {
        let (model, secs) = build_program(anec_bytes)?;
        let mut res = Abi2Resources::new(transport);
        let fd_id = res.transport.raw_fd_id();

        let mut found = false;
        let mut prog_id = 0u32;
        if secs.sec.iter().all(|s| !s.is_empty()) {
            let digest = program_digest(&secs);
            // SAFETY: `digest` stays live on the stack for the entire ioctl call.
            if let Ok(Some(existing_id)) = unsafe { res.transport.prog_lookup(&digest) } {
                prog_ref_add(fd_id, existing_id)?;
                res.prog_id = Some(existing_id);
                prog_id = existing_id;
                found = true;
            }
        }

        if !found {
            // Allocate largest section first to minimize dma32 fragmentation.
            let mut order: [usize; ANE_M2_SEC_COUNT] = [0, 1, 2, 3, 4, 5];
            order.sort_by(|&a, &b| secs.sec[b].len().cmp(&secs.sec[a].len()));
            for slot in order {
                let data = &secs.sec[slot];
                let mut bo = res.alloc_bo(data.len() as u64)?;
                let dst = bo
                    .region
                    .as_mut_slice()
                    .and_then(|s| s.get_mut(..data.len()))
                    .ok_or_else(|| format!("section BO {slot} shorter than section payload"))?;
                dst.copy_from_slice(data);
                res.sec_bos[slot] = Some(bo);
            }
        }

        for io in &model.io {
            let logical_len = usize::try_from(io.size)
                .map_err(|_| format!("IO buffer size {} overflows usize", io.size))?;
            let mut bo = res.alloc_bo(io.size)?;
            let dst = bo
                .region
                .as_mut_slice()
                .and_then(|s| s.get_mut(..logical_len))
                .ok_or_else(|| format!("IO BO {} shorter than logical size", io.buffer_id))?;
            dst.fill(0);
            res.io_bos.push(bo);
        }

        if !found {
            let mut sec_args = [DrmAneSection::default(); ANE_M2_SEC_COUNT];
            for (i, sec_arg) in sec_args.iter_mut().enumerate() {
                let handle = res.sec_bos[i]
                    .as_ref()
                    .ok_or_else(|| format!("section BO {i} missing before PROG_LOAD"))?
                    .handle;
                *sec_arg = DrmAneSection {
                    id: ANE_M2_SECTION_IDS[i],
                    bo_handle: handle,
                    size: secs.sec[i].len() as u64,
                    offset: 0,
                };
            }
            let binds: Vec<DrmAneGenericBind> = model
                .io
                .iter()
                .zip(res.io_bos.iter())
                .map(|(io, bo)| DrmAneGenericBind {
                    buffer_id: io.buffer_id,
                    bo_handle: bo.handle,
                    ty: if io.dir == 2 { 0 } else { io.dir },
                    pad: 0,
                    size: io.size,
                })
                .collect();
            let mut load = DrmAneProgLoad {
                sections_ptr: sec_args.as_ptr() as u64,
                generic_ptr: binds.as_ptr() as u64,
                section_count: ANE_M2_SEC_COUNT as u32,
                generic_count: binds.len() as u32,
                prog_id_out: 0,
                pad: 0,
            };
            // SAFETY: `sec_args` and `binds` remain live for the entire ioctl call.
            unsafe {
                res.transport.prog_load(&mut load)?;
            }
            prog_id = load.prog_id_out;
            prog_ref_add(fd_id, prog_id)?;
            res.prog_id = Some(prog_id);
        }

        let proc_id = res.transport.proc_create(prog_id)?;
        res.release_section_bos();

        Ok(Self {
            res,
            model,
            prog_id,
            proc_id,
        })
    }

    pub fn model(&self) -> &M2Model {
        &self.model
    }

    pub fn src_count(&self) -> u32 {
        self.model.io.iter().filter(|io| io.dir == 0).count() as u32
    }

    pub fn dst_count(&self) -> u32 {
        self.model.io.iter().filter(|io| io.dir == 1).count() as u32
    }

    fn nth_io(&self, dir: u32, idx: u32) -> Option<(usize, &M2Io)> {
        self.model
            .io
            .iter()
            .enumerate()
            .filter(|(_, io)| io.dir == dir)
            .nth(idx as usize)
    }

    pub fn src_size(&self, idx: u32) -> u64 {
        self.nth_io(0, idx).map(|(_, io)| io.size).unwrap_or(0)
    }

    pub fn dst_size(&self, idx: u32) -> u64 {
        self.nth_io(1, idx).map(|(_, io)| io.size).unwrap_or(0)
    }

    pub fn src_mut(&mut self, idx: u32) -> Option<&mut [u8]> {
        let (pos, io) = self.nth_io(0, idx)?;
        let len = usize::try_from(io.size).ok()?;
        self.res
            .io_bos
            .get_mut(pos)?
            .region
            .as_mut_slice()?
            .get_mut(..len)
    }

    pub fn dst_slice(&self, idx: u32) -> Option<&[u8]> {
        let (pos, io) = self.nth_io(1, idx)?;
        let len = usize::try_from(io.size).ok()?;
        self.res.io_bos.get(pos)?.region.as_slice().get(..len)
    }

    /// Execute the loaded H14 program via `DRM_IOCTL_ANE_EXEC`.
    pub fn exec(&mut self) -> Result<(), String> {
        let io: Vec<DrmAneExecIo> = self
            .model
            .io
            .iter()
            .zip(self.res.io_bos.iter())
            .map(|(m_io, bo)| DrmAneExecIo {
                buffer_id: m_io.buffer_id,
                bo_handle: bo.handle,
                ty: if m_io.dir == 2 { 0 } else { m_io.dir },
                flags: 0,
                dma: 0,
                size: m_io.size,
            })
            .collect();
        let mut req = DrmAneExec {
            prog_id: self.prog_id,
            proc_id: self.proc_id,
            priority: ANE_M2_PRIORITY_DEFAULT,
            timeout_ms: ANE_M2_EXEC_TIMEOUT_MS,
            count: io.len() as u32,
            pad: 0,
            io_ptr: io.as_ptr() as u64,
        };
        // SAFETY: `io` remains live for the entire ioctl call.
        unsafe { self.res.transport.exec_m2(&mut req) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drm::DrmVersionInfo;
    use crate::uapi::{
        AneH18ResCallMultiIo, AneH18ResRetainMemReq, AneH18ResRetainReq, AneV3GetCaps,
        DrmAneBoInit, DrmAneExec, DrmAneExecIo, DrmAneGenericBind, DrmAneH16Exec, DrmAneH16Load,
        DrmAneProgLoad, DrmAneSection, DrmAneSubmit, DrmAneSubmitSync,
    };
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::Arc;

    static NEXT_FD_ID: AtomicI32 = AtomicI32::new(10_000);

    fn fresh_fd_id() -> i32 {
        NEXT_FD_ID.fetch_add(1, Ordering::SeqCst)
    }

    fn rd_u32_t(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn rd_u64_t(buf: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    fn put_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn bar_ref_word(slot: u32, addr: u32, payload_words: u32) -> u32 {
        assert!((1..=64).contains(&payload_words));
        assert!(slot < 0x40);
        assert_eq!(addr & 3, 0);
        0x2000_0000 | (slot << 23) | ((payload_words - 1) << 15) | ((addr / 4) & 0x7fff)
    }

    fn encode_task(refs: &[(u32, u32, u32)], extra_hdr_word: bool) -> Vec<u8> {
        let hdr_words = if extra_hdr_word { 9 } else { 8 };
        let mut words = vec![0u32; hdr_words];
        if extra_hdr_word {
            words[7] = 3;
        }
        for &(slot, addr, payload0) in refs {
            words.push(bar_ref_word(slot, addr, 1));
            words.push(payload0);
        }
        let word_count = words.len() as u32;
        assert!((8..=0x7ff).contains(&word_count));
        words[0] = word_count << 16;
        let aligned_len = (words.len() * 4 + 15) & !15;
        let mut bytes = vec![0u8; aligned_len];
        for (i, w) in words.into_iter().enumerate() {
            put_u32(&mut bytes, i * 4, w);
        }
        bytes
    }

    fn build_anec(
        input_count: u32,
        tiles: &[(usize, u32)],
        tasks: &[Vec<u8>],
        kernel: &[u8],
        pad_gap: usize,
    ) -> Vec<u8> {
        let mut stream = vec![0u8; 16]; // 16-byte zero prologue frame
        for task in tasks {
            stream.extend_from_slice(task);
        }
        let tsk_size = stream.len();
        let pre_const = tsk_size + pad_gap;
        let aligned_const = (pre_const + 63) & !63;
        let payload_len = aligned_const + kernel.len();

        let mut file = vec![0u8; ANEC_HEADER_SIZE + payload_len];
        let first_task_words = (rd_u32_t(&tasks[0], 0) >> 16) & 0x7ff;
        put_u64(&mut file, 0x00, payload_len as u64);
        put_u32(&mut file, 0x08, first_task_words * 4);
        put_u32(&mut file, 0x0c, tasks.len() as u32);
        put_u64(&mut file, 0x10, tsk_size as u64);
        put_u64(&mut file, 0x18, kernel.len() as u64);
        put_u32(&mut file, 0x20, input_count);
        put_u32(&mut file, 0x24, 1); // H14 header version = 1
        for &(ch, count) in tiles {
            put_u32(&mut file, 0x28 + ch * 4, count);
        }
        file[ANEC_HEADER_SIZE..ANEC_HEADER_SIZE + tsk_size].copy_from_slice(&stream);
        file[ANEC_HEADER_SIZE + aligned_const..ANEC_HEADER_SIZE + aligned_const + kernel.len()]
            .copy_from_slice(kernel);
        file
    }

    fn synthetic_add_anec() -> Vec<u8> {
        // Two inputs (ch5, ch6 = 2 tiles = 0x8000), output (ch4 = 2 tiles = 0x8000),
        // refs intentionally out of order: slot 6, slot 4, slot 5, slot 1.
        let t0 = encode_task(
            &[
                (6, TD_SRC_B, 0),
                (4, TD_SRC_A, 0),
                (5, TD_DST, 0),
                (1, TD_KDMA_LO, 0),
            ],
            false,
        );
        let kernel = vec![0xab; 0x80];
        build_anec(2, &[(4, 2), (5, 2), (6, 2)], &[t0], &kernel, 0)
    }

    fn synthetic_scratch_anec(tiles3: u32, dst_p0: u32, read_p0: u32) -> Vec<u8> {
        let t0 = encode_task(&[(4, TD_SRC_A, 0), (3, TD_DST, dst_p0)], false);
        let t1 = encode_task(&[(3, TD_SRC_A, read_p0), (5, TD_DST, 0)], true);
        let mut tiles = vec![(4, 2), (5, 2)];
        if tiles3 != 0 {
            tiles.push((3, tiles3));
        }
        build_anec(1, &tiles, &[t0, t1], &[0x55; 0x40], 0)
    }

    struct RecordedLoad {
        sections: Vec<DrmAneSection>,
        binds: Vec<DrmAneGenericBind>,
    }

    struct RecordedExec {
        prog_id: u32,
        proc_id: u32,
        priority: u32,
        timeout_ms: u32,
        ios: Vec<DrmAneExecIo>,
    }

    struct MockState {
        next_handle: u32,
        next_offset: u64,
        next_prog_id: u32,
        next_proc_id: u32,
        events: Vec<String>,
        bo_inits: Vec<(u32, u64)>,
        bo_frees: Vec<u32>,
        lookup_result: Result<Option<u32>, String>,
        lookup_digests: Vec<[u8; 32]>,
        loads: Vec<RecordedLoad>,
        proc_creates: Vec<u32>,
        releases: Vec<u32>,
        execs: Vec<RecordedExec>,
        fail_bo_init_at: Option<usize>,
        fail_mmap_at: Option<usize>,
        fail_proc_create: bool,
        bo_init_calls: usize,
        mmap_calls: usize,
    }

    impl Default for MockState {
        fn default() -> Self {
            Self {
                next_handle: 0,
                next_offset: 0,
                next_prog_id: 0,
                next_proc_id: 0,
                events: Vec::new(),
                bo_inits: Vec::new(),
                bo_frees: Vec::new(),
                lookup_result: Ok(None),
                lookup_digests: Vec::new(),
                loads: Vec::new(),
                proc_creates: Vec::new(),
                releases: Vec::new(),
                execs: Vec::new(),
                fail_bo_init_at: None,
                fail_mmap_at: None,
                fail_proc_create: false,
                bo_init_calls: 0,
                mmap_calls: 0,
            }
        }
    }

    struct MockTransport {
        fd_id: i32,
        state: Arc<Mutex<MockState>>,
    }

    impl MockTransport {
        fn new(fd_id: i32, state: Arc<Mutex<MockState>>) -> Self {
            Self { fd_id, state }
        }
    }

    impl AneTransport for MockTransport {
        fn version(&self) -> Result<DrmVersionInfo, String> {
            unimplemented!()
        }
        fn get_caps(&self) -> Result<AneV3GetCaps, String> {
            unimplemented!()
        }
        fn bo_init(&self, size: u64) -> Result<DrmAneBoInit, String> {
            let mut st = self.state.lock().unwrap();
            let call_idx = st.bo_init_calls;
            st.bo_init_calls += 1;
            if st.fail_bo_init_at == Some(call_idx) {
                st.events.push(format!("bo_init_fail:{size}"));
                return Err("injected bo_init failure".into());
            }
            st.next_handle += 1;
            let handle = st.next_handle;
            let offset = st.next_offset;
            st.next_offset += (size + 0xfff) & !0xfff;
            st.bo_inits.push((handle, size));
            st.events.push(format!("bo_init:{handle}:{size}"));
            Ok(DrmAneBoInit {
                handle,
                pad: 0,
                size,
                offset,
            })
        }
        fn bo_free(&self, handle: u32) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            st.bo_frees.push(handle);
            st.events.push(format!("bo_free:{handle}"));
            Ok(())
        }
        fn submit(&self, _req: &mut DrmAneSubmit) -> Result<(), String> {
            unimplemented!()
        }
        fn submit_sync(&self, _req: &mut DrmAneSubmitSync) -> Result<(), String> {
            unimplemented!()
        }
        unsafe fn prog_load(&self, req: &mut DrmAneProgLoad) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            let secs = std::slice::from_raw_parts(
                req.sections_ptr as *const DrmAneSection,
                req.section_count as usize,
            )
            .to_vec();
            let binds = std::slice::from_raw_parts(
                req.generic_ptr as *const DrmAneGenericBind,
                req.generic_count as usize,
            )
            .to_vec();
            st.next_prog_id += 1;
            let prog_id = st.next_prog_id;
            req.prog_id_out = prog_id;
            st.loads.push(RecordedLoad {
                sections: secs,
                binds,
            });
            st.events.push(format!("prog_load:{prog_id}"));
            Ok(())
        }
        fn proc_create(&self, prog_id: u32) -> Result<u32, String> {
            let mut st = self.state.lock().unwrap();
            st.proc_creates.push(prog_id);
            if st.fail_proc_create {
                st.events.push(format!("proc_create_fail:{prog_id}"));
                return Err("injected proc_create failure".into());
            }
            st.next_proc_id += 1;
            let proc_id = st.next_proc_id;
            st.events.push(format!("proc_create:{prog_id}->{proc_id}"));
            Ok(proc_id)
        }
        unsafe fn exec_m2(&self, req: &mut DrmAneExec) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            let ios =
                std::slice::from_raw_parts(req.io_ptr as *const DrmAneExecIo, req.count as usize)
                    .to_vec();
            st.execs.push(RecordedExec {
                prog_id: req.prog_id,
                proc_id: req.proc_id,
                priority: req.priority,
                timeout_ms: req.timeout_ms,
                ios,
            });
            st.events
                .push(format!("exec:{}:{}", req.prog_id, req.proc_id));
            Ok(())
        }
        unsafe fn prog_lookup(&self, digest: &[u8; 32]) -> Result<Option<u32>, String> {
            let mut st = self.state.lock().unwrap();
            st.lookup_digests.push(*digest);
            st.events.push("prog_lookup".into());
            st.lookup_result.clone()
        }
        fn prog_release(&self, prog_id: u32) -> Result<bool, String> {
            let mut st = self.state.lock().unwrap();
            st.releases.push(prog_id);
            st.events.push(format!("prog_release:{prog_id}"));
            Ok(false)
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
            len: usize,
            writable: bool,
        ) -> Result<MappedRegion, String> {
            let mut st = self.state.lock().unwrap();
            let call_idx = st.mmap_calls;
            st.mmap_calls += 1;
            if st.fail_mmap_at == Some(call_idx) {
                st.events.push(format!("mmap_fail:{len}"));
                return Err("injected mmap failure".into());
            }
            if !writable {
                return Err("expected writable mapping".into());
            }
            Ok(MappedRegion::Owned(vec![0xaa; len]))
        }
        fn raw_fd_id(&self) -> i32 {
            self.fd_id
        }
    }

    #[test]
    fn build_program_emits_exact_six_sections_and_sorted_refs() {
        let anec = synthetic_add_anec();
        let (model, secs) = build_program(&anec).expect("build_program should succeed");

        assert_eq!(model.scratch_io_index, None);
        assert_eq!(
            model.io,
            vec![
                M2Io {
                    buffer_id: 5,
                    dir: 0,
                    size: 0x8000,
                },
                M2Io {
                    buffer_id: 6,
                    dir: 0,
                    size: 0x8000,
                },
                M2Io {
                    buffer_id: 4,
                    dir: 1,
                    size: 0x8000,
                },
            ]
        );

        assert_eq!(model.call_refs.len(), 1);
        let pairs: Vec<(u32, u32)> = model.call_refs[0].iter().map(|r| (r.slot, r.tag)).collect();
        assert_eq!(pairs, vec![(1, 2), (4, 5), (5, 4), (6, 6)]);

        let gen = &secs.sec[ANE_M2_SEC_GENERIC];
        assert_eq!(gen.len(), 0x208 + 3 * 0x30);
        assert_eq!(rd_u32_t(gen, 0x00), 1);
        assert_eq!(rd_u32_t(gen, 0x04), 0x10);
        assert_eq!(rd_u32_t(gen, 0x204), 3);
        let expected_entries = [(5u32, 0u32, 1u32), (6, 0, 1), (4, 1, 2)];
        for (k, &(buf_id, ty, dir)) in expected_entries.iter().enumerate() {
            let e = 0x208 + 0x30 * k;
            assert_eq!(rd_u32_t(gen, e), 1);
            assert_eq!(rd_u32_t(gen, e + 0x04), buf_id);
            assert_eq!(rd_u32_t(gen, e + 0x08), ty);
            assert_eq!(rd_u32_t(gen, e + 0x10), dir);
            assert_eq!(rd_u64_t(gen, e + 0x20), 0x8000);
            assert_eq!(rd_u32_t(gen, e + 0x28), 0xffff);
        }

        assert_eq!(secs.sec[ANE_M2_SEC_KERNEL], vec![0xab; 0x80]);

        let desc = &secs.sec[ANE_M2_SEC_DESCRIPTOR];
        assert_eq!(&desc[..16], &[0u8; 16]);
        assert_eq!(desc.len(), 16 + 0x40);

        let oper = &secs.sec[ANE_M2_SEC_OPERATION];
        assert_eq!(oper.len(), 4 + 0x40c);
        assert_eq!(rd_u32_t(oper, 0), 1);
        assert_eq!(rd_u32_t(oper, 4 + 0x08), 4);
        for (j, &(slot, tag)) in pairs.iter().enumerate() {
            assert_eq!(rd_u32_t(oper, 4 + 0x0c + 8 * j), slot);
            assert_eq!(rd_u32_t(oper, 4 + 0x0c + 8 * j + 4), tag);
        }

        let proc = &secs.sec[ANE_M2_SEC_PROCEDURE];
        assert_eq!(proc.len(), 0x38);
        assert_eq!(rd_u32_t(proc, 0x00), 1);
        assert_eq!(rd_u64_t(proc, 0x08), 0x18);
        assert_eq!(rd_u64_t(proc, 0x10), 0x20);
        assert_eq!(rd_u32_t(proc, 0x18), 1);
        assert_eq!(rd_u32_t(proc, 0x1c), 3);
        assert_eq!(rd_u32_t(proc, 0x20), 0);
        assert_eq!(rd_u32_t(proc, 0x24), 0);
        assert_eq!(rd_u32_t(proc, 0x28), 1);
        assert_eq!(rd_u32_t(proc, 0x2c), 0);
        assert_eq!(rd_u32_t(proc, 0x30), 0xffff_ffff);
        assert_eq!(rd_u32_t(proc, 0x34), 4);

        let tdp = &secs.sec[ANE_M2_SEC_TDPROP];
        assert_eq!(tdp.len(), 40);
        assert_eq!(rd_u32_t(tdp, 0x00), 1);
        assert_eq!(rd_u32_t(tdp, 0x08), 0);
        assert_eq!(rd_u32_t(tdp, 0x0c), 1);
        assert_eq!(rd_u64_t(tdp, 0x10), 0);
        assert_eq!(rd_u64_t(tdp, 0x18), 0);
        assert_eq!(rd_u64_t(tdp, 0x20), desc.len() as u64);
    }

    #[test]
    fn bar_ref_derivation_handles_matmul_blend_single_input_and_refusals() {
        let t_mm = encode_task(
            &[(4, TD_SRC_A, 0x100), (6, TD_SRC_A, 0x100), (5, TD_DST, 0)],
            false,
        );
        let mm_anec = build_anec(2, &[(4, 2), (5, 2), (6, 2)], &[t_mm], &[1; 0x40], 0);
        let (mm_model, _) = build_program(&mm_anec).expect("matmul build should succeed");
        let mm_pairs: Vec<(u32, u32)> = mm_model.call_refs[0]
            .iter()
            .map(|r| (r.slot, r.tag))
            .collect();
        assert_eq!(mm_pairs, vec![(4, 5), (5, 4), (6, 6)]);

        let t_bl = encode_task(
            &[
                (6, TD_SRC_A, 0),
                (5, TD_SRC_B, 0),
                (4, TD_SRC_B, 0),
                (7, TD_DST, 0),
            ],
            false,
        );
        let bl_anec = build_anec(3, &[(4, 2), (5, 2), (6, 2), (7, 2)], &[t_bl], &[2; 0x40], 0);
        let (bl_model, _) = build_program(&bl_anec).expect("blend build should succeed");
        let bl_pairs: Vec<(u32, u32)> = bl_model.call_refs[0]
            .iter()
            .map(|r| (r.slot, r.tag))
            .collect();
        assert_eq!(bl_pairs, vec![(4, 6), (5, 5), (6, 7), (7, 4)]);

        let t_s1 = encode_task(&[(2, TD_SRC_B, 0x100), (4, TD_DST, 0)], false);
        let s1_anec = build_anec(1, &[(4, 2), (5, 2)], &[t_s1], &[3; 0x40], 0);
        let (s1_model, _) = build_program(&s1_anec).expect("single-input slot 2 should succeed");
        let s1_pairs: Vec<(u32, u32)> = s1_model.call_refs[0]
            .iter()
            .map(|r| (r.slot, r.tag))
            .collect();
        assert_eq!(s1_pairs, vec![(2, 5), (4, 4)]);

        // TD_KDMA_HI - 4 is valid tag 2; TD_KDMA_HI is rejected.
        let t_kdma_ok = encode_task(&[(1, TD_KDMA_HI - 4, 0), (4, TD_DST, 0)], false);
        let kdma_ok = build_anec(1, &[(4, 2), (5, 2)], &[t_kdma_ok], &[4; 0x40], 0);
        assert!(build_program(&kdma_ok).is_ok());
        let t_kdma_bad = encode_task(&[(1, TD_KDMA_HI, 0), (4, TD_DST, 0)], false);
        let kdma_bad = build_anec(1, &[(4, 2), (5, 2)], &[t_kdma_bad], &[4; 0x40], 0);
        assert!(build_program(&kdma_bad).is_err());

        // Ambiguous register between TD_SRC_A and TD_SRC_B (0x1120) must refuse.
        let t_mid = encode_task(&[(4, 0x1120, 0), (5, TD_DST, 0)], false);
        let mid = build_anec(1, &[(4, 2), (5, 2)], &[t_mid], &[4; 0x40], 0);
        assert!(build_program(&mid).is_err());

        // BAR-ref header bit 28 set must refuse.
        let mut t_bit28 = encode_task(&[(4, TD_SRC_A, 0), (5, TD_DST, 0)], false);
        let h = rd_u32_t(&t_bit28, 32) | 0x1000_0000;
        put_u32(&mut t_bit28, 32, h);
        let bit28 = build_anec(1, &[(4, 2), (5, 2)], &[t_bit28], &[4; 0x40], 0);
        assert!(build_program(&bit28).is_err());

        // TD_DST offset equal to output allocation size must refuse.
        let t_dst_oob = encode_task(&[(4, TD_SRC_A, 0), (5, TD_DST, 0x8000)], false);
        let dst_oob = build_anec(1, &[(4, 2), (5, 2)], &[t_dst_oob], &[4; 0x40], 0);
        assert!(build_program(&dst_oob).is_err());
    }

    #[test]
    fn scratch_merge_appends_0x40_entry_and_honors_tiles3_and_disabled_mode() {
        let anec = synthetic_scratch_anec(0, 0x4100, 0x100);
        let (model, secs) = build_program(&anec).expect("scratch merge should succeed");
        assert_eq!(model.scratch_io_index, Some(2));
        assert_eq!(
            model.io[2],
            M2Io {
                buffer_id: ANE_M2_SCRATCH_BUFID,
                dir: 2,
                size: 0x14000,
            }
        );
        let pairs: Vec<(u32, u32)> = model.call_refs[0].iter().map(|r| (r.slot, r.tag)).collect();
        assert_eq!(pairs, vec![(3, 0x40), (4, 5), (5, 4)]);

        let gen = &secs.sec[ANE_M2_SEC_GENERIC];
        let e = 0x208 + 2 * 0x30;
        assert_eq!(rd_u32_t(gen, e + 0x04), 0x40);
        assert_eq!(rd_u32_t(gen, e + 0x08), 0);
        assert_eq!(rd_u32_t(gen, e + 0x10), 1);
        assert_eq!(rd_u64_t(gen, e + 0x20), 0x14000);

        let anec_tiles3 = synthetic_scratch_anec(8, 0x100, 0x100);
        let (model_t3, _) = build_program(&anec_tiles3).expect("tiles[3] scratch should succeed");
        assert_eq!(model_t3.io[2].size, 0x24000);

        assert!(build_program_with_scratch(&anec, 0).is_err());

        let t0_rbw = encode_task(&[(3, TD_SRC_A, 0), (5, TD_DST, 0)], false);
        let t1_rbw = encode_task(&[(4, TD_SRC_A, 0), (3, TD_DST, 0)], false);
        let rbw_anec = build_anec(1, &[(4, 2), (5, 2)], &[t0_rbw, t1_rbw], &[7; 0x40], 0);
        assert!(build_program(&rbw_anec).is_err());
    }

    #[test]
    fn program_digest_matches_sha256_of_id_size_bytes_in_id_order() {
        let anec = synthetic_add_anec();
        let (_, secs) = build_program(&anec).unwrap();

        let mut expected = Sha256::new();
        for (i, &id) in ANE_M2_SECTION_IDS.iter().enumerate() {
            expected.update((id as u64).to_le_bytes());
            expected.update((secs.sec[i].len() as u64).to_le_bytes());
            expected.update(&secs.sec[i]);
        }
        let expected: [u8; 32] = expected.finalize().into();
        assert_eq!(program_digest(&secs), expected);
    }

    #[test]
    fn build_program_rejects_malformed_inputs_without_panicking() {
        assert!(build_program(&[]).is_err());
        assert!(build_program(&vec![0u8; 0xfff]).is_err());

        let valid = synthetic_add_anec();

        let mut bad = valid.clone();
        put_u32(&mut bad, 0x24, 2);
        assert!(build_program(&bad).is_err());

        let mut bad = valid.clone();
        put_u64(&mut bad, 0x00, 123);
        assert!(build_program(&bad).is_err());

        let mut bad = valid.clone();
        put_u32(&mut bad, 0x20, 0);
        assert!(build_program(&bad).is_err());
        let mut bad = valid.clone();
        put_u32(&mut bad, 0x20, 4);
        assert!(build_program(&bad).is_err());

        let mut bad = valid.clone();
        bad[ANEC_HEADER_SIZE + 7] = 1;
        assert!(build_program(&bad).is_err());

        let mut bad = valid.clone();
        let orig_payload = rd_u64_t(&bad, 0x00);
        put_u64(&mut bad, 0x00, orig_payload + 16);
        bad.extend_from_slice(&[0u8; 16]);
        assert!(build_program(&bad).is_err());

        let mut bad = valid.clone();
        put_u32(&mut bad, 0x08, 32);
        assert!(build_program(&bad).is_err());

        let mut bad = valid.clone();
        put_u32(&mut bad, 0x0c, 2);
        assert!(build_program(&bad).is_err());

        // Nonzero gap byte after a 15-word (60-byte) task inside 64-byte frame.
        let mut task = vec![0u8; 64];
        put_u32(&mut task, 0, 15u32 << 16);
        task[63] = 0x01;
        let bad_gap = build_anec(1, &[(4, 2), (5, 2)], &[task], &[0; 0x40], 0);
        assert!(build_program(&bad_gap).is_err());

        assert!(bo_size(u64::MAX).is_err());
        assert_eq!(bo_size(0x8000).unwrap(), 0x8000 + 16384);
    }

    #[test]
    fn open_miss_allocates_guard_pages_sorts_sections_and_execs_cleanly() {
        let anec = synthetic_scratch_anec(0, 0x4100, 0x100);
        let (_, expected_secs) = build_program(&anec).unwrap();
        let expected_digest = program_digest(&expected_secs);

        let state = Arc::new(Mutex::new(MockState::default()));
        let transport = Box::new(MockTransport::new(fresh_fd_id(), Arc::clone(&state)));
        let mut prog = Abi2Program::open(transport, &anec).expect("open miss should succeed");

        assert_eq!(prog.src_count(), 1);
        assert_eq!(prog.dst_count(), 1);
        assert_eq!(prog.src_size(0), 0x8000);
        assert_eq!(prog.dst_size(0), 0x8000);
        assert_eq!(prog.src_size(1), 0);
        assert_eq!(prog.dst_size(1), 0);
        assert_eq!(prog.src_mut(0).unwrap().len(), 0x8000);
        assert_eq!(prog.dst_slice(0).unwrap().len(), 0x8000);
        assert!(prog.dst_slice(0).unwrap().iter().all(|&b| b == 0));

        {
            let st = state.lock().unwrap();
            assert_eq!(st.lookup_digests, vec![expected_digest]);
            assert_eq!(st.loads.len(), 1);
            assert_eq!(st.proc_creates, vec![1]);
            assert_eq!(st.bo_inits.len(), 9);
            let mut expected_sec_sizes: Vec<u64> = expected_secs
                .sec
                .iter()
                .map(|s| s.len() as u64 + ANE_M2_GUARD_BYTES)
                .collect();
            expected_sec_sizes.sort_by(|a, b| b.cmp(a));
            let actual_sec_sizes: Vec<u64> = st.bo_inits[..6].iter().map(|&(_, s)| s).collect();
            assert_eq!(actual_sec_sizes, expected_sec_sizes);
            let actual_io_sizes: Vec<u64> = st.bo_inits[6..].iter().map(|&(_, s)| s).collect();
            assert_eq!(actual_io_sizes, vec![0xc000, 0xc000, 0x18000]);

            let load = &st.loads[0];
            let sec_ids: Vec<u32> = load.sections.iter().map(|s| s.id).collect();
            assert_eq!(sec_ids, ANE_M2_SECTION_IDS.to_vec());
            assert_eq!(load.binds.len(), 3);
            assert_eq!(load.binds[2].buffer_id, 0x40);
            assert_eq!(load.binds[2].ty, 0);

            assert_eq!(st.bo_frees.len(), 6);
            assert!(st.releases.is_empty());
        }

        prog.exec().expect("exec should succeed");
        {
            let st = state.lock().unwrap();
            assert_eq!(st.execs.len(), 1);
            let ex = &st.execs[0];
            assert_eq!(ex.prog_id, 1);
            assert_eq!(ex.proc_id, 1);
            assert_eq!(ex.priority, ANE_M2_PRIORITY_DEFAULT);
            assert_eq!(ex.timeout_ms, ANE_M2_EXEC_TIMEOUT_MS);
            assert_eq!(ex.ios.len(), 3);
            assert_eq!(ex.ios[0].size, 0x8000);
            assert_eq!(ex.ios[1].size, 0x8000);
            assert_eq!(ex.ios[2].buffer_id, 0x40);
            assert_eq!(ex.ios[2].ty, 0);
            assert_eq!(ex.ios[2].size, 0x14000);
        }

        drop(prog);
        let st = state.lock().unwrap();
        assert_eq!(st.releases, vec![1]);
        assert_eq!(st.bo_frees.len(), 9);
        let rel_pos = st
            .events
            .iter()
            .position(|e| e == "prog_release:1")
            .unwrap();
        let last_io_free = st
            .events
            .iter()
            .rposition(|e| e.starts_with("bo_free:"))
            .unwrap();
        assert!(rel_pos < last_io_free);
    }

    #[test]
    fn open_lookup_hit_skips_section_bos_and_prog_load() {
        let anec = synthetic_add_anec();
        let state = Arc::new(Mutex::new(MockState {
            lookup_result: Ok(Some(77)),
            ..Default::default()
        }));
        let fd_id = fresh_fd_id();
        let mut prog = Abi2Program::open(
            Box::new(MockTransport::new(fd_id, Arc::clone(&state))),
            &anec,
        )
        .expect("open hit should succeed");

        {
            let st = state.lock().unwrap();
            assert!(st.loads.is_empty());
            assert_eq!(st.bo_inits.len(), 3);
            assert_eq!(
                st.bo_inits.iter().map(|&(_, s)| s).collect::<Vec<_>>(),
                vec![0xc000, 0xc000, 0xc000]
            );
            assert_eq!(st.proc_creates, vec![77]);
            assert!(st.bo_frees.is_empty());
        }

        prog.exec().expect("exec on lookup hit should succeed");
        assert_eq!(state.lock().unwrap().execs[0].prog_id, 77);
        drop(prog);
        assert_eq!(state.lock().unwrap().releases, vec![77]);
    }

    #[test]
    fn open_lookup_error_falls_back_to_prog_load() {
        let anec = synthetic_add_anec();
        let state = Arc::new(Mutex::new(MockState {
            lookup_result: Err("ENOTTY".into()),
            ..Default::default()
        }));
        let prog = Abi2Program::open(
            Box::new(MockTransport::new(fresh_fd_id(), Arc::clone(&state))),
            &anec,
        )
        .expect("lookup ENOTTY should fall back to PROG_LOAD");
        assert_eq!(state.lock().unwrap().loads.len(), 1);
        drop(prog);
    }

    #[test]
    fn shared_fd_prog_id_refcount_releases_only_on_last_drop() {
        let anec = synthetic_add_anec();
        let fd_a = fresh_fd_id();
        let fd_b = fresh_fd_id();
        let state = Arc::new(Mutex::new(MockState {
            lookup_result: Ok(Some(42)),
            ..Default::default()
        }));

        let p1 = Abi2Program::open(
            Box::new(MockTransport::new(fd_a, Arc::clone(&state))),
            &anec,
        )
        .unwrap();
        let p2 = Abi2Program::open(
            Box::new(MockTransport::new(fd_a, Arc::clone(&state))),
            &anec,
        )
        .unwrap();
        let p3 = Abi2Program::open(
            Box::new(MockTransport::new(fd_b, Arc::clone(&state))),
            &anec,
        )
        .unwrap();

        drop(p1);
        assert!(
            state.lock().unwrap().releases.is_empty(),
            "dropping 1st of 2 sessions sharing (fd_a, 42) must not call PROG_RELEASE"
        );

        drop(p2);
        assert_eq!(
            state.lock().unwrap().releases,
            vec![42],
            "dropping 2nd session sharing (fd_a, 42) must call PROG_RELEASE"
        );

        drop(p3);
        assert_eq!(
            state.lock().unwrap().releases,
            vec![42, 42],
            "different fd has its own independent refcount"
        );
    }

    #[test]
    fn proc_create_failure_releases_prog_and_all_bos_cleanly() {
        let anec = synthetic_add_anec();
        let state = Arc::new(Mutex::new(MockState {
            fail_proc_create: true,
            ..Default::default()
        }));
        let res = Abi2Program::open(
            Box::new(MockTransport::new(fresh_fd_id(), Arc::clone(&state))),
            &anec,
        );
        assert!(res.is_err());
        let st = state.lock().unwrap();
        assert_eq!(st.loads.len(), 1);
        assert_eq!(st.releases, vec![1]);
        assert_eq!(st.bo_inits.len(), 9);
        assert_eq!(st.bo_frees.len(), 9);
        let rel_pos = st
            .events
            .iter()
            .position(|e| e == "prog_release:1")
            .unwrap();
        let first_free = st
            .events
            .iter()
            .position(|e| e.starts_with("bo_free:"))
            .unwrap();
        assert!(rel_pos < first_free);
    }

    #[test]
    fn proc_create_failure_on_shared_lookup_hit_keeps_live_prog_ref() {
        let anec = synthetic_add_anec();
        let fd_id = fresh_fd_id();
        let state = Arc::new(Mutex::new(MockState {
            lookup_result: Ok(Some(99)),
            ..Default::default()
        }));
        let p1 = Abi2Program::open(
            Box::new(MockTransport::new(fd_id, Arc::clone(&state))),
            &anec,
        )
        .unwrap();
        state.lock().unwrap().fail_proc_create = true;
        assert!(Abi2Program::open(
            Box::new(MockTransport::new(fd_id, Arc::clone(&state))),
            &anec
        )
        .is_err());
        {
            let st = state.lock().unwrap();
            assert!(st.releases.is_empty());
            assert_eq!(st.bo_inits.len(), 6);
            assert_eq!(st.bo_frees.len(), 3);
        }
        drop(p1);
        let st = state.lock().unwrap();
        assert_eq!(st.releases, vec![99]);
        assert_eq!(st.bo_frees.len(), 6);
    }

    #[test]
    fn mid_open_bo_init_and_mmap_failures_unwind_all_allocated_bos() {
        let anec = synthetic_add_anec();

        let state = Arc::new(Mutex::new(MockState {
            fail_bo_init_at: Some(7),
            ..Default::default()
        }));
        assert!(Abi2Program::open(
            Box::new(MockTransport::new(fresh_fd_id(), Arc::clone(&state))),
            &anec
        )
        .is_err());
        {
            let st = state.lock().unwrap();
            assert_eq!(st.bo_inits.len(), 7);
            assert_eq!(st.bo_frees.len(), 7);
            assert!(st.loads.is_empty());
            assert!(st.releases.is_empty());
        }

        let state = Arc::new(Mutex::new(MockState {
            fail_mmap_at: Some(2),
            ..Default::default()
        }));
        assert!(Abi2Program::open(
            Box::new(MockTransport::new(fresh_fd_id(), Arc::clone(&state))),
            &anec
        )
        .is_err());
        let st = state.lock().unwrap();
        assert_eq!(st.bo_inits.len(), 3);
        assert_eq!(st.bo_frees.len(), 3);
        assert!(st.loads.is_empty());
    }
}
