//! Pure-Rust ABI 1 (M1 / H13) `.anec` header parser, task-stream DMA channel
//! binder, and Linux DRM ioctl driver.
//!
//! Faithfully mirrors `joshuaswarren/omarchy-ane`'s `libane/ane.h`,
//! `libane/ane_bind.h`, and `libane/ane.c` ABI-1 path in safe Rust.

use std::collections::HashSet;

use crate::drm::{AneTransport, MappedRegion};
use crate::uapi::{DrmAneSubmit, ANE_FIFO_NID, ANE_TILE_COUNT};

pub const TILE_COUNT: usize = ANE_TILE_COUNT;
pub const ANEC_STRUCT_SIZE: usize = 1704;
pub const ANEC_HEADER_SIZE: usize = 0x1000;
pub const TILE_SHIFT_DEFAULT: u32 = 0x0e;
pub const TILE_ALIGN: u64 = 0x4000;

pub const ANE_BIND_FIRST_SURFACE: usize = 4;
pub const ANE_BIND_DMA_DISABLED: u32 = 0x0000_8880;
pub const ANE_BIND_DST_REGISTER: u32 = 0x17800;
pub const ANE_BIND_SELECTOR_MASK: u32 = 0x1f;
pub const ANE_BIND_MIN_TASK_BYTES: usize = 40;

const ANE_BIND_SELECTORS: [[u32; 4]; 3] = [
    [0x13800, 0, 0x13814, 0x13818],                // source 1
    [0x13804, 6, 0, 0],                            // source 2
    [ANE_BIND_DST_REGISTER, 12, 0x17810, 0x17814], // destination
];

const MAX_TILE_SHIFT: u32 = 20;
const MAX_SURFACE_COUNT: usize = TILE_COUNT - ANE_BIND_FIRST_SURFACE;

fn rd_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let slice = buf
        .get(off..)
        .and_then(|s| s.get(..4))
        .ok_or_else(|| format!("ANEC truncated reading u32 at offset {off:#x}"))?;
    let bytes: [u8; 4] = slice
        .try_into()
        .map_err(|_| format!("ANEC short u32 at offset {off:#x}"))?;
    Ok(u32::from_le_bytes(bytes))
}

fn rd_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let slice = buf
        .get(off..)
        .and_then(|s| s.get(..8))
        .ok_or_else(|| format!("ANEC truncated reading u64 at offset {off:#x}"))?;
    let bytes: [u8; 8] = slice
        .try_into()
        .map_err(|_| format!("ANEC short u64 at offset {off:#x}"))?;
    Ok(u64::from_le_bytes(bytes))
}

fn validate_tile_shift(tile_shift: u32) -> Result<(), String> {
    if tile_shift == 0 || tile_shift > MAX_TILE_SHIFT {
        return Err(format!(
            "refusing tile shift {tile_shift} (must be 1..={MAX_TILE_SHIFT})"
        ));
    }
    Ok(())
}

fn tile_align(size: u64) -> Result<u64, String> {
    let mask = TILE_ALIGN - 1;
    size.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| format!("tile_align overflow for size {size:#x}"))
}

fn set_nid(td: &mut [u8], nid: u32) -> Result<(), String> {
    let dst = td
        .get_mut(..4)
        .ok_or_else(|| "bootstrap task descriptor shorter than 4 bytes".to_string())?;
    let hdr0 = u32::from_le_bytes([dst[0], dst[1], dst[2], dst[3]]);
    let patched = (hdr0 & 0x0f00_ffff) | ((nid & 0xff) << 16);
    dst.copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

/// Parsed fields of the packed `struct anec` header at offset 0 of an `.anec` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnecHeader {
    pub size: u64,
    pub td_size: u32,
    pub td_count: u32,
    pub tsk_size: u64,
    pub krn_size: u64,
    pub src_count: u32,
    pub dst_count: u32,
    pub tiles: [u32; TILE_COUNT],
    pub nchw: [[u64; 6]; TILE_COUNT],
}

impl AnecHeader {
    /// Byte size allocated for tile channel `bdx` under `tile_shift`.
    pub fn tile_size(&self, bdx: usize, tile_shift: u32) -> Result<u64, String> {
        validate_tile_shift(tile_shift)?;
        let count = *self
            .tiles
            .get(bdx)
            .ok_or_else(|| format!("tile channel index {bdx} out of range"))?;
        (count as u64)
            .checked_shl(tile_shift)
            .ok_or_else(|| format!("tile size overflow for channel {bdx} shift {tile_shift}"))
    }
}

/// Role-to-channel map derived from the H13 task stream (or positional fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AneBind {
    pub src: [u8; TILE_COUNT],
    pub dst: [u8; TILE_COUNT],
    pub derived: bool,
}

fn positional_bind(anec: &AnecHeader) -> AneBind {
    let mut dst = [0u8; TILE_COUNT];
    let mut src = [0u8; TILE_COUNT];
    let dst_count = anec.dst_count as usize;
    for idx in 0..TILE_COUNT {
        dst[idx] = ANE_BIND_FIRST_SURFACE
            .saturating_add(idx)
            .min(u8::MAX as usize) as u8;
        src[idx] = ANE_BIND_FIRST_SURFACE
            .saturating_add(dst_count)
            .saturating_add(idx)
            .min(u8::MAX as usize) as u8;
    }
    AneBind {
        src,
        dst,
        derived: false,
    }
}

/// Parse and validate a packed `struct anec` header from `bytes`.
pub fn parse_anec_header(bytes: &[u8]) -> Result<AnecHeader, String> {
    if bytes.len() < ANEC_STRUCT_SIZE {
        return Err(format!(
            "ANEC header truncated: got {} bytes, need at least {ANEC_STRUCT_SIZE}",
            bytes.len()
        ));
    }
    if bytes.get(..4) == Some(b"ANEP") {
        return Err("ANEP resident packs load on ABI 0 (ane_h18) nodes only".into());
    }

    let size = rd_u64(bytes, 0)?;
    let td_size = rd_u32(bytes, 8)?;
    let td_count = rd_u32(bytes, 12)?;
    let tsk_size = rd_u64(bytes, 16)?;
    let krn_size = rd_u64(bytes, 24)?;
    let src_count = rd_u32(bytes, 32)?;
    let dst_count = rd_u32(bytes, 36)?;

    if size == 0 {
        return Err("invalid ANEC header: program size is zero".into());
    }
    let total_surfaces = src_count
        .checked_add(dst_count)
        .ok_or_else(|| "ANEC surface count overflow".to_string())?;
    if src_count as usize > MAX_SURFACE_COUNT
        || dst_count as usize > MAX_SURFACE_COUNT
        || total_surfaces as usize > MAX_SURFACE_COUNT
    {
        return Err(format!(
            "ANEC surface counts ({src_count} src, {dst_count} dst) exceed {MAX_SURFACE_COUNT} channels"
        ));
    }
    if (td_size as u64) > size {
        return Err(format!(
            "ANEC td_size ({td_size}) exceeds program size ({size})"
        ));
    }

    let mut tiles = [0u32; TILE_COUNT];
    for (i, slot) in tiles.iter_mut().enumerate() {
        *slot = rd_u32(bytes, 40 + i * 4)?;
    }

    let mut nchw = [[0u64; 6]; TILE_COUNT];
    for (ch, dims) in nchw.iter_mut().enumerate() {
        for (d, slot) in dims.iter_mut().enumerate() {
            *slot = rd_u64(bytes, 168 + (ch * 6 + d) * 8)?;
        }
    }

    Ok(AnecHeader {
        size,
        td_size,
        td_count,
        tsk_size,
        krn_size,
        src_count,
        dst_count,
        tiles,
        nchw,
    })
}

fn bind_task_dma(task: &[u8]) -> Result<([u32; 3], [u32; 3]), String> {
    let mut dma = [ANE_BIND_DMA_DISABLED; 3];
    let mut extent = [0u32; 3];

    if task.len() < ANE_BIND_MIN_TASK_BYTES || (task.len() % 4) != 0 {
        return Err(format!("invalid H13 task descriptor length {}", task.len()));
    }
    let words = task.len() / 4;
    let mut index = 10 + usize::from((rd_u32(task, 9 * 4)? & 3) == 3);

    while index < words {
        let header = rd_u32(task, index * 4)?;
        let count = ((header >> 26) as usize) + 1;
        let base = header & 0x03ff_ffff;
        let last_word = index
            .checked_add(count)
            .ok_or_else(|| "H13 register record index overflow".to_string())?;
        if last_word >= words {
            return Err(format!(
                "H13 register record at word {index} (count {count}) exceeds descriptor ({words} words)"
            ));
        }

        for offset in 0..count {
            let reg = base + (offset as u32) * 4;
            let value = rd_u32(task, (index + 1 + offset) * 4)?;
            for (slot, sel) in ANE_BIND_SELECTORS.iter().enumerate() {
                if reg == sel[0] {
                    dma[slot] = value;
                } else if sel[2] != 0 && (reg == sel[2] || reg == sel[3]) && value > extent[slot] {
                    extent[slot] = value;
                }
            }
        }
        index = last_word + 1;
    }

    Ok((dma, extent))
}

fn bind_walk(
    anec: &AnecHeader,
    stream: &[u8],
) -> Result<([bool; TILE_COUNT], [bool; TILE_COUNT], [u64; TILE_COUNT]), String> {
    if anec.td_count == 0 {
        return Err("ANEC header has zero task descriptors".into());
    }

    let mut is_src = [false; TILE_COUNT];
    let mut is_dst = [false; TILE_COUNT];
    let mut extent = [0u64; TILE_COUNT];
    let mut visited = HashSet::new();

    let mut offset = 0usize;
    let mut bytes = anec.td_size as usize;

    for index in 0..anec.td_count {
        if !visited.insert(offset) {
            return Err(format!(
                "H13 task stream contains a cycle at descriptor {index} (offset {offset:#x})"
            ));
        }
        if bytes < ANE_BIND_MIN_TASK_BYTES || offset > stream.len() || bytes > stream.len() - offset
        {
            return Err(format!(
                "H13 task descriptor {index} (offset {offset:#x}, size {bytes}) out of stream bounds ({})",
                stream.len()
            ));
        }
        let task = stream
            .get(offset..offset + bytes)
            .ok_or_else(|| format!("H13 task descriptor {index} slice out of bounds"))?;
        let (dma, size) = bind_task_dma(task)?;
        let selectors = rd_u32(task, 8 * 4)?;

        for (slot, sel) in ANE_BIND_SELECTORS.iter().enumerate() {
            let channel = ((selectors >> sel[1]) & ANE_BIND_SELECTOR_MASK) as usize;
            if dma[slot] == ANE_BIND_DMA_DISABLED {
                continue;
            }
            if !(ANE_BIND_FIRST_SURFACE..TILE_COUNT).contains(&channel) {
                continue;
            }
            if (size[slot] as u64) > extent[channel] {
                extent[channel] = size[slot] as u64;
            }
            if anec.tiles[channel] == 0 {
                continue;
            }
            if sel[0] == ANE_BIND_DST_REGISTER {
                is_dst[channel] = true;
            } else {
                is_src[channel] = true;
            }
        }

        if index + 1 == anec.td_count {
            break;
        }
        let next = rd_u32(task, 7 * 4)? as usize;
        bytes = ((((rd_u32(task, 4)? >> 16) & 0x1ff) as usize) + 1) * 4;
        if (next % 4) != 0 || next > stream.len() {
            return Err(format!(
                "H13 task descriptor {index} has invalid next offset {next:#x} (stream len {})",
                stream.len()
            ));
        }
        offset = next;
    }

    Ok((is_src, is_dst, extent))
}

fn bind_channels_with_extents(
    anec: &AnecHeader,
    stream: &[u8],
) -> Result<(AneBind, [u64; TILE_COUNT]), String> {
    let (is_src, is_dst, extent) = bind_walk(anec, stream)?;
    let mut bind = positional_bind(anec);

    if anec.src_count as usize > TILE_COUNT || anec.dst_count as usize > TILE_COUNT {
        return Ok((bind, extent));
    }

    let mut derived_src = [0u8; TILE_COUNT];
    let mut derived_dst = [0u8; TILE_COUNT];
    let mut srcs = 0usize;
    let mut dsts = 0usize;

    for channel in ANE_BIND_FIRST_SURFACE..TILE_COUNT {
        if is_dst[channel] {
            if dsts == TILE_COUNT {
                return Ok((bind, extent));
            }
            derived_dst[dsts] = channel as u8;
            dsts += 1;
        } else if is_src[channel] {
            if srcs == TILE_COUNT {
                return Ok((bind, extent));
            }
            derived_src[srcs] = channel as u8;
            srcs += 1;
        }
    }

    let want_dst = anec.dst_count as usize;
    let want_src = anec.src_count as usize;
    for channel in ANE_BIND_FIRST_SURFACE..TILE_COUNT {
        if dsts >= want_dst && srcs >= want_src {
            break;
        }
        if is_dst[channel] || is_src[channel] || anec.tiles[channel] == 0 {
            continue;
        }
        if dsts < want_dst {
            derived_dst[dsts] = channel as u8;
            dsts += 1;
        } else {
            derived_src[srcs] = channel as u8;
            srcs += 1;
        }
    }

    if srcs != want_src || dsts != want_dst {
        return Ok((bind, extent));
    }

    bind.src[..srcs].copy_from_slice(&derived_src[..srcs]);
    bind.dst[..dsts].copy_from_slice(&derived_dst[..dsts]);
    bind.derived = true;
    Ok((bind, extent))
}

/// Walk the linked H13 task stream to bind runtime src/dst roles to tile channels.
pub fn bind_channels(anec: &AnecHeader, stream: &[u8]) -> Result<AneBind, String> {
    let (bind, _extent) = bind_channels_with_extents(anec, stream)?;
    Ok(bind)
}

fn check_overrun(
    anec: &AnecHeader,
    extent: &[u64; TILE_COUNT],
    tile_shift: u32,
) -> Result<(), String> {
    for (ch, &need) in extent.iter().enumerate().skip(ANE_BIND_FIRST_SURFACE) {
        let have = anec.tile_size(ch, tile_shift)?;
        if need > have {
            return Err(format!(
                "surface channel {ch} needs {need} bytes but is allocated {have} bytes"
            ));
        }
    }
    Ok(())
}

struct BoHandle {
    region: MappedRegion,
    handle: u32,
    size: u64,
}

impl BoHandle {
    /// Explicitly unmap the mapping before releasing the kernel GEM handle.
    fn release(self, transport: &dyn AneTransport) {
        drop(self.region);
        let _ = transport.bo_free(self.handle);
    }
}

/// RAII owner for all ABI 1 GEM BOs and the DRM transport.
/// Field order guarantees `btsp_chan` and `chans` are unmapped and freed
/// before `transport` drops and closes the DRM file descriptor.
struct BoTable {
    btsp_chan: Option<BoHandle>,
    chans: [Option<BoHandle>; TILE_COUNT],
    transport: Box<dyn AneTransport>,
}

impl BoTable {
    fn new(transport: Box<dyn AneTransport>) -> Self {
        Self {
            btsp_chan: None,
            chans: std::array::from_fn(|_| None),
            transport,
        }
    }

    fn alloc_bo(&self, size: u64) -> Result<BoHandle, String> {
        if size == 0 {
            return Err("cannot allocate zero-sized GEM BO".into());
        }
        let len =
            usize::try_from(size).map_err(|_| format!("GEM BO size {size} overflows usize"))?;
        isize::try_from(len).map_err(|_| format!("GEM BO size {size} exceeds isize::MAX"))?;

        let init = self.transport.bo_init(size)?;
        let mut region = match self.transport.mmap_region(init.offset, len, true) {
            Ok(r) => r,
            Err(err) => {
                let _ = self.transport.bo_free(init.handle);
                return Err(err);
            }
        };
        let region_len = region.len();
        let writable = region.as_mut_slice().is_some();
        if region_len < len || !writable {
            drop(region);
            let _ = self.transport.bo_free(init.handle);
            return Err(format!(
                "GEM BO handle {} mmap invalid (got {region_len} bytes, writable={writable}, need {len})",
                init.handle,
            ));
        }

        Ok(BoHandle {
            region,
            handle: init.handle,
            size,
        })
    }
}

impl Drop for BoTable {
    fn drop(&mut self) {
        if let Some(bo) = self.btsp_chan.take() {
            bo.release(&*self.transport);
        }
        for slot in &mut self.chans {
            if let Some(bo) = slot.take() {
                bo.release(&*self.transport);
            }
        }
    }
}

/// Loaded ABI 1 (M1 / H13) ANE program owning its GEM BOs and mappings.
pub struct Abi1Program {
    bos: BoTable,
    header: AnecHeader,
    bind: AneBind,
    tile_shift: u32,
}

impl Abi1Program {
    /// Parse `anec_bytes`, validate task-stream channel bindings and DMA
    /// extents, allocate and `mmap` tile channels plus bootstrap channel, and
    /// copy the program stream with `ANE_FIFO_NID` patched into `btsp`.
    pub fn open(
        transport: Box<dyn AneTransport>,
        anec_bytes: &[u8],
        tile_shift: u32,
    ) -> Result<Self, String> {
        validate_tile_shift(tile_shift)?;
        let header = parse_anec_header(anec_bytes)?;
        let chan0_size = header.tile_size(0, tile_shift)?;
        if header.size > chan0_size {
            return Err(format!(
                "ANEC program size ({} bytes) exceeds chans[0] tile size ({chan0_size} bytes)",
                header.size
            ));
        }
        let prog_size = usize::try_from(header.size)
            .map_err(|_| format!("ANEC program size {} overflows usize", header.size))?;

        let payload = anec_bytes
            .get(ANEC_HEADER_SIZE..)
            .filter(|p| !p.is_empty())
            .ok_or_else(|| "ANEC file missing payload after 0x1000-byte header".to_string())?;
        let td_size = header.td_size as usize;
        if payload.len() < td_size {
            return Err(format!(
                "ANEC payload ({} bytes) shorter than td_size ({td_size} bytes)",
                payload.len()
            ));
        }
        let copy_len = payload.len().min(prog_size);
        let stream = &payload[..copy_len];

        let (bind, extent) = bind_channels_with_extents(&header, stream)?;
        check_overrun(&header, &extent, tile_shift)?;

        let btsp_size = tile_align(header.td_size as u64)?;
        let btsp_len = usize::try_from(btsp_size)
            .map_err(|_| format!("bootstrap BO size {btsp_size} overflows usize"))?;

        let mut bos = BoTable::new(transport);
        for bdx in 0..TILE_COUNT {
            if header.tiles[bdx] != 0 {
                let sz = header.tile_size(bdx, tile_shift)?;
                bos.chans[bdx] = Some(bos.alloc_bo(sz)?);
            }
        }
        bos.btsp_chan = Some(bos.alloc_bo(btsp_size)?);

        // Copy program payload into chans[0] and zero any short-file tail.
        let chan0 = bos.chans[0]
            .as_mut()
            .ok_or_else(|| "ABI 1 channel 0 not allocated".to_string())?
            .region
            .as_mut_slice()
            .ok_or_else(|| "ABI 1 channel 0 mapping is read-only".to_string())?;
        chan0[..copy_len].copy_from_slice(stream);
        if copy_len < prog_size {
            chan0[copy_len..prog_size].fill(0);
        }

        // Copy first task descriptor into bootstrap channel and patch FIFO NID.
        let btsp = bos
            .btsp_chan
            .as_mut()
            .ok_or_else(|| "ABI 1 bootstrap channel not allocated".to_string())?
            .region
            .as_mut_slice()
            .ok_or_else(|| "ABI 1 bootstrap mapping is read-only".to_string())?;
        btsp[..td_size].copy_from_slice(&stream[..td_size]);
        if td_size < btsp_len {
            btsp[td_size..btsp_len].fill(0);
        }
        set_nid(&mut btsp[..td_size], ANE_FIFO_NID)?;

        Ok(Self {
            bos,
            header,
            bind,
            tile_shift,
        })
    }

    /// Load an `.anec` artifact from `path` directly into the mapped `chans[0]`
    /// GEM BO without staging the entire file in a separate heap allocation.
    /// Channel bindings and DMA extents are validated on the same mapped
    /// payload bytes that will be submitted to the accelerator.
    pub fn open_file(
        transport: Box<dyn AneTransport>,
        path: &std::path::Path,
        tile_shift: u32,
    ) -> Result<Self, String> {
        use std::io::Read;

        validate_tile_shift(tile_shift)?;
        let mut file = std::fs::File::open(path)
            .map_err(|e| format!("failed to open ANEC artifact {:?}: {e}", path))?;
        let mut header_buf = [0u8; ANEC_HEADER_SIZE];
        file.read_exact(&mut header_buf).map_err(|e| {
            format!(
                "failed to read {ANEC_HEADER_SIZE}-byte ANEC header from {:?}: {e}",
                path
            )
        })?;
        let header = parse_anec_header(&header_buf)?;
        let chan0_size = header.tile_size(0, tile_shift)?;
        if header.size > chan0_size {
            return Err(format!(
                "ANEC program size ({} bytes) exceeds chans[0] tile size ({chan0_size} bytes)",
                header.size
            ));
        }
        let prog_size = usize::try_from(header.size)
            .map_err(|_| format!("ANEC program size {} overflows usize", header.size))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("failed to stat ANEC artifact {:?}: {e}", path))?
            .len();
        if file_len <= ANEC_HEADER_SIZE as u64 {
            return Err("ANEC file missing payload after 0x1000-byte header".to_string());
        }
        let payload_len = usize::try_from(file_len - ANEC_HEADER_SIZE as u64)
            .map_err(|_| format!("ANEC payload size overflows usize for {:?}", path))?;
        let td_size = header.td_size as usize;
        if payload_len < td_size {
            return Err(format!(
                "ANEC payload ({payload_len} bytes) shorter than td_size ({td_size} bytes)"
            ));
        }
        let copy_len = payload_len.min(prog_size);

        let btsp_size = tile_align(header.td_size as u64)?;
        let btsp_len = usize::try_from(btsp_size)
            .map_err(|_| format!("bootstrap BO size {btsp_size} overflows usize"))?;
        if header.tiles[0] == 0 {
            return Err("ABI 1 channel 0 not allocated".to_string());
        }

        // Allocate only chans[0] first so truncated or malformed task streams
        // fail before zero-filling the tail or allocating auxiliary/bootstrap BOs.
        let mut bos = BoTable::new(transport);
        bos.chans[0] = Some(bos.alloc_bo(chan0_size)?);

        // Read program payload directly into chans[0], validate the exact
        // mapped bytes, and only then zero any short-file tail.
        let bind = {
            let chan0 = bos.chans[0]
                .as_mut()
                .ok_or_else(|| "ABI 1 channel 0 not allocated".to_string())?
                .region
                .as_mut_slice()
                .ok_or_else(|| "ABI 1 channel 0 mapping is read-only".to_string())?;
            file.read_exact(&mut chan0[..copy_len]).map_err(|e| {
                format!(
                    "failed to read ANEC payload ({copy_len} bytes) from {:?}: {e}",
                    path
                )
            })?;
            let (bind, extent) = bind_channels_with_extents(&header, &chan0[..copy_len])?;
            check_overrun(&header, &extent, tile_shift)?;
            if copy_len < prog_size {
                chan0[copy_len..prog_size].fill(0);
            }
            bind
        };

        for bdx in 1..TILE_COUNT {
            if header.tiles[bdx] != 0 {
                let sz = header.tile_size(bdx, tile_shift)?;
                bos.chans[bdx] = Some(bos.alloc_bo(sz)?);
            }
        }
        bos.btsp_chan = Some(bos.alloc_bo(btsp_size)?);

        // Copy first task descriptor from chans[0] into bootstrap channel and patch FIFO NID.
        {
            let chan0 = bos.chans[0]
                .as_ref()
                .ok_or_else(|| "ABI 1 channel 0 not allocated".to_string())?
                .region
                .as_slice();
            let btsp = bos
                .btsp_chan
                .as_mut()
                .ok_or_else(|| "ABI 1 bootstrap channel not allocated".to_string())?
                .region
                .as_mut_slice()
                .ok_or_else(|| "ABI 1 bootstrap mapping is read-only".to_string())?;
            btsp[..td_size].copy_from_slice(&chan0[..td_size]);
            if td_size < btsp_len {
                btsp[td_size..btsp_len].fill(0);
            }
            set_nid(&mut btsp[..td_size], ANE_FIFO_NID)?;
        }

        Ok(Self {
            bos,
            header,
            bind,
            tile_shift,
        })
    }

    pub fn header(&self) -> &AnecHeader {
        &self.header
    }

    pub fn bind(&self) -> &AneBind {
        &self.bind
    }

    pub fn tile_shift(&self) -> u32 {
        self.tile_shift
    }

    pub fn src_count(&self) -> u32 {
        self.header.src_count
    }

    pub fn dst_count(&self) -> u32 {
        self.header.dst_count
    }

    pub fn src_size(&self, idx: u32) -> u64 {
        if idx >= self.header.src_count {
            return 0;
        }
        let Some(&bdx) = self.bind.src.get(idx as usize) else {
            return 0;
        };
        self.bos
            .chans
            .get(bdx as usize)
            .and_then(Option::as_ref)
            .map(|bo| bo.size)
            .unwrap_or(0)
    }

    pub fn dst_size(&self, idx: u32) -> u64 {
        if idx >= self.header.dst_count {
            return 0;
        }
        let Some(&bdx) = self.bind.dst.get(idx as usize) else {
            return 0;
        };
        self.bos
            .chans
            .get(bdx as usize)
            .and_then(Option::as_ref)
            .map(|bo| bo.size)
            .unwrap_or(0)
    }

    pub fn src_mut(&mut self, idx: u32) -> Option<&mut [u8]> {
        if idx >= self.header.src_count {
            return None;
        }
        let bdx = *self.bind.src.get(idx as usize)? as usize;
        let bo = self.bos.chans.get_mut(bdx)?.as_mut()?;
        let len = bo.size as usize;
        bo.region.as_mut_slice()?.get_mut(..len)
    }

    pub fn dst_slice(&self, idx: u32) -> Option<&[u8]> {
        if idx >= self.header.dst_count {
            return None;
        }
        let bdx = *self.bind.dst.get(idx as usize)? as usize;
        let bo = self.bos.chans.get(bdx)?.as_ref()?;
        let len = bo.size as usize;
        bo.region.as_slice().get(..len)
    }

    /// Execute the loaded H13 program via `DRM_IOCTL_ANE_SUBMIT`.
    pub fn exec(&mut self) -> Result<(), String> {
        let mut req = DrmAneSubmit {
            tsk_size: self.header.tsk_size,
            td_count: self.header.td_count,
            td_size: self.header.td_size,
            handles: [0u32; TILE_COUNT],
            btsp_handle: self
                .bos
                .btsp_chan
                .as_ref()
                .ok_or_else(|| "ABI 1 bootstrap channel not allocated".to_string())?
                .handle,
            pad: 0,
        };
        for (bdx, slot) in self.bos.chans.iter().enumerate() {
            if self.header.tiles[bdx] != 0 {
                req.handles[bdx] = slot
                    .as_ref()
                    .ok_or_else(|| format!("ABI 1 tile channel {bdx} not allocated"))?
                    .handle;
            }
        }
        self.bos.transport.submit(&mut req)
    }

    #[cfg(test)]
    fn bos_btsp_bytes_for_test(&self) -> Option<&[u8]> {
        self.bos.btsp_chan.as_ref().map(|bo| bo.region.as_slice())
    }

    #[cfg(test)]
    fn bos_chan0_bytes_for_test(&self) -> Option<&[u8]> {
        self.bos.chans[0].as_ref().map(|bo| bo.region.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drm::{DrmVersionInfo, MappedRegion};
    use crate::uapi::{
        AneH18ResCallMultiIo, AneH18ResRetainMemReq, AneH18ResRetainReq, AneV3GetCaps,
        DrmAneBoInit, DrmAneExec, DrmAneH16Exec, DrmAneH16Load, DrmAneProgLoad, DrmAneSubmit,
        DrmAneSubmitSync, ANE_FIFO_NID,
    };
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    fn put_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn put_u64(buf: &mut [u8], off: usize, v: u64) {
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn encode_h13_reg_record(reg_addr: u32, values: &[u32]) -> Vec<u32> {
        assert!(!values.is_empty() && values.len() <= 64);
        assert_eq!(reg_addr & !0x03ff_ffff, 0);
        let header = (((values.len() as u32) - 1) << 26) | reg_addr;
        let mut out = Vec::with_capacity(1 + values.len());
        out.push(header);
        out.extend_from_slice(values);
        out
    }

    fn encode_h13_task(
        hdr0: u32,
        selectors_word8: u32,
        extended_word9: bool,
        next_info: Option<(usize, usize)>,
        records: &[u32],
    ) -> Vec<u8> {
        let hdr_words = 10 + usize::from(extended_word9);
        let mut words = vec![0u32; hdr_words + records.len()];
        words[0] = hdr0;
        if let Some((next_off, next_bytes)) = next_info {
            assert_eq!(next_bytes % 4, 0);
            let next_word_count_minus_one = (next_bytes / 4 - 1) as u32;
            words[1] = next_word_count_minus_one << 16;
            words[7] = next_off as u32;
        }
        words[8] = selectors_word8;
        if extended_word9 {
            words[9] = 0x3;
        }
        words[hdr_words..].copy_from_slice(records);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    fn pack_selectors(src1: u32, src2: u32, dst: u32) -> u32 {
        (src1 & 0x1f) | ((src2 & 0x1f) << 6) | ((dst & 0x1f) << 12)
    }

    fn write_anec_header(header: &AnecHeader) -> Vec<u8> {
        let mut buf = vec![0u8; ANEC_STRUCT_SIZE];
        put_u64(&mut buf, 0, header.size);
        put_u32(&mut buf, 8, header.td_size);
        put_u32(&mut buf, 12, header.td_count);
        put_u64(&mut buf, 16, header.tsk_size);
        put_u64(&mut buf, 24, header.krn_size);
        put_u32(&mut buf, 32, header.src_count);
        put_u32(&mut buf, 36, header.dst_count);
        for (i, &t) in header.tiles.iter().enumerate() {
            put_u32(&mut buf, 40 + i * 4, t);
        }
        for (ch, dims) in header.nchw.iter().enumerate() {
            for (d, &v) in dims.iter().enumerate() {
                put_u64(&mut buf, 168 + (ch * 6 + d) * 8, v);
            }
        }
        buf
    }

    fn build_anec_file(header: &AnecHeader, payload: &[u8]) -> Vec<u8> {
        let mut file = vec![0u8; ANEC_HEADER_SIZE + payload.len()];
        let hdr = write_anec_header(header);
        file[..hdr.len()].copy_from_slice(&hdr);
        file[ANEC_HEADER_SIZE..].copy_from_slice(payload);
        file
    }

    fn synthetic_h13_container(
        src1_extent: u32,
        dst_extent: u32,
        tile_count_io: u32,
    ) -> (AnecHeader, Vec<u8>, Vec<u8>) {
        // Task 2: 11-word extended descriptor enabling src1 on channel 5, with
        // src2 disabled (0x8880) and dst pointing at channel 0 (ignored).
        let mut t2_recs = Vec::new();
        t2_recs.extend(encode_h13_reg_record(0x13800, &[0x0000_00c1]));
        t2_recs.extend(encode_h13_reg_record(0x13814, &[src1_extent]));
        t2_recs.extend(encode_h13_reg_record(0x13818, &[src1_extent]));
        t2_recs.extend(encode_h13_reg_record(0x13804, &[ANE_BIND_DMA_DISABLED]));
        t2_recs.extend(encode_h13_reg_record(0x17800, &[0x0000_00c1]));
        let task2 = encode_h13_task(0x0200_0001, pack_selectors(5, 3, 0), true, None, &t2_recs);

        // Task 1: 10-word descriptor enabling src2 on channel 6 and dst on channel 4,
        // with src1 on channel 1 (kernel BAR, ignored). Also includes a multi-word
        // record covering 0x17810 and 0x17814 for dst extent verification.
        let mut t1_recs = Vec::new();
        t1_recs.extend(encode_h13_reg_record(0x13800, &[0x0000_00c1]));
        t1_recs.extend(encode_h13_reg_record(0x13804, &[0x0000_00c0]));
        t1_recs.extend(encode_h13_reg_record(0x17800, &[0x0400_00c1]));
        t1_recs.extend(encode_h13_reg_record(
            0x17810,
            &[dst_extent, dst_extent / 2],
        ));

        let t1_len = (10 + t1_recs.len()) * 4;
        // Align task 2 at offset `t1_len` (already 4-byte aligned).
        let task1 = encode_h13_task(
            0xfa23_1234,
            pack_selectors(1, 6, 4),
            false,
            Some((t1_len, task2.len())),
            &t1_recs,
        );
        assert_eq!(task1.len(), t1_len);

        let mut stream = Vec::with_capacity(task1.len() + task2.len());
        stream.extend_from_slice(&task1);
        stream.extend_from_slice(&task2);

        let mut tiles = [0u32; TILE_COUNT];
        tiles[0] = 1; // command/program channel
        tiles[4] = tile_count_io; // dst
        tiles[5] = tile_count_io; // src 0
        tiles[6] = tile_count_io; // src 1

        let header = AnecHeader {
            size: (stream.len() + 32) as u64,
            td_size: task1.len() as u32,
            td_count: 2,
            tsk_size: stream.len() as u64,
            krn_size: 32,
            src_count: 2,
            dst_count: 1,
            tiles,
            nchw: [[0u64; 6]; TILE_COUNT],
        };
        let file = build_anec_file(&header, &stream);
        (header, stream, file)
    }

    #[derive(Default)]
    struct MockState {
        next_handle: u32,
        next_offset: u64,
        allocated: BTreeMap<u32, (u64, u64)>, // handle -> (size, offset)
        freed: Vec<u32>,
        mmap_calls: Vec<(u64, usize, bool)>,
        submits: Vec<DrmAneSubmit>,
        fail_bo_init_on_call: Option<usize>,
        fail_mmap_on_call: Option<usize>,
        bo_init_calls: usize,
        mmap_call_count: usize,
    }

    struct MockTransport {
        state: Arc<Mutex<MockState>>,
    }

    impl AneTransport for MockTransport {
        fn version(&self) -> Result<DrmVersionInfo, String> {
            Ok(DrmVersionInfo {
                major: 1,
                minor: 0,
                patchlevel: 0,
                name: "ane".into(),
            })
        }

        fn get_caps(&self) -> Result<AneV3GetCaps, String> {
            unimplemented!()
        }

        fn bo_init(&self, size: u64) -> Result<DrmAneBoInit, String> {
            let mut st = self.state.lock().unwrap();
            st.bo_init_calls += 1;
            if st.fail_bo_init_on_call == Some(st.bo_init_calls) {
                return Err(format!(
                    "injected bo_init failure on call {}",
                    st.bo_init_calls
                ));
            }
            st.next_handle += 1;
            let handle = st.next_handle;
            let offset = st.next_offset;
            st.next_offset += 0x10_0000;
            st.allocated.insert(handle, (size, offset));
            Ok(DrmAneBoInit {
                handle,
                pad: 0,
                size,
                offset,
            })
        }

        fn bo_free(&self, handle: u32) -> Result<(), String> {
            let mut st = self.state.lock().unwrap();
            st.freed.push(handle);
            Ok(())
        }

        fn submit(&self, req: &mut DrmAneSubmit) -> Result<(), String> {
            self.state.lock().unwrap().submits.push(*req);
            Ok(())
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
            offset: u64,
            len: usize,
            writable: bool,
        ) -> Result<MappedRegion, String> {
            let mut st = self.state.lock().unwrap();
            st.mmap_call_count += 1;
            st.mmap_calls.push((offset, len, writable));
            if st.fail_mmap_on_call == Some(st.mmap_call_count) {
                return Err(format!(
                    "injected mmap failure on call {}",
                    st.mmap_call_count
                ));
            }
            Ok(MappedRegion::Owned(vec![0u8; len]))
        }

        fn raw_fd_id(&self) -> i32 {
            7
        }
    }

    #[test]
    fn parse_anec_header_roundtrips_all_fields() {
        let mut tiles = [0u32; TILE_COUNT];
        tiles[0] = 2;
        tiles[4] = 1;
        tiles[5] = 3;
        let mut nchw = [[0u64; 6]; TILE_COUNT];
        nchw[4] = [1, 16, 8, 4, 256, 32];
        nchw[5] = [1, 32, 4, 8, 512, 64];
        let want = AnecHeader {
            size: 4096,
            td_size: 128,
            td_count: 3,
            tsk_size: 1024,
            krn_size: 2048,
            src_count: 1,
            dst_count: 1,
            tiles,
            nchw,
        };
        let raw = write_anec_header(&want);
        let got = parse_anec_header(&raw).expect("valid header should parse");
        assert_eq!(got, want);
    }

    #[test]
    fn parse_anec_header_rejects_malformed_inputs() {
        let valid_header = synthetic_h13_container(64, 64, 1).0;
        let valid_raw = write_anec_header(&valid_header);

        // Truncated header
        assert!(parse_anec_header(&valid_raw[..ANEC_STRUCT_SIZE - 1]).is_err());
        assert!(parse_anec_header(&[]).is_err());

        // ANEP resident pack magic
        let mut anep = valid_raw.clone();
        anep[..4].copy_from_slice(b"ANEP");
        assert!(parse_anec_header(&anep).is_err());

        // Zero program size
        let mut zero_size = valid_raw.clone();
        put_u64(&mut zero_size, 0, 0);
        assert!(parse_anec_header(&zero_size).is_err());

        // td_size > size
        let mut bad_td = valid_raw.clone();
        put_u32(&mut bad_td, 8, (valid_header.size as u32) + 4);
        assert!(parse_anec_header(&bad_td).is_err());

        // Surface counts exceeding TILE_COUNT - 4 (28)
        let mut too_many_src = valid_raw.clone();
        put_u32(&mut too_many_src, 32, 29);
        assert!(parse_anec_header(&too_many_src).is_err());

        let mut too_many_dst = valid_raw.clone();
        put_u32(&mut too_many_dst, 36, 29);
        assert!(parse_anec_header(&too_many_dst).is_err());

        let mut too_many_total = valid_raw.clone();
        put_u32(&mut too_many_total, 32, 15);
        put_u32(&mut too_many_total, 36, 14);
        assert!(parse_anec_header(&too_many_total).is_err());
    }

    #[test]
    fn bind_channels_assigns_ascending_order_for_linked_h13_descriptors() {
        let (header, stream, _) = synthetic_h13_container(256, 512, 1);
        let bind = bind_channels(&header, &stream).expect("valid H13 stream should bind");
        assert!(bind.derived);
        assert_eq!(bind.dst[0], 4);
        assert_eq!(bind.src[0], 5);
        assert_eq!(bind.src[1], 6);

        // Swap src1/src2 selector order: channel numbers still decide role order.
        let swapped_sel = pack_selectors(6, 5, 4);
        let t1_recs = [
            encode_h13_reg_record(0x13800, &[0x0000_00c1]),
            encode_h13_reg_record(0x13804, &[0x0000_00c0]),
            encode_h13_reg_record(0x17800, &[0x0000_00c1]),
        ]
        .concat();
        let swapped = encode_h13_task(0x1, swapped_sel, false, None, &t1_recs);
        let mut h2 = header.clone();
        h2.td_count = 1;
        h2.td_size = swapped.len() as u32;
        let bind2 = bind_channels(&h2, &swapped).expect("swapped selector task should bind");
        assert!(bind2.derived);
        assert_eq!(bind2.dst[0], 4);
        assert_eq!(bind2.src[0], 5);
        assert_eq!(bind2.src[1], 6);
    }

    #[test]
    fn bind_channels_fills_unnamed_allocated_channels_and_falls_back_positional() {
        let mut t_recs = Vec::new();
        t_recs.extend(encode_h13_reg_record(0x17800, &[0x0000_00c1]));
        let task = encode_h13_task(0x1, pack_selectors(0, 0, 4), false, None, &t_recs);
        let mut tiles = [0u32; TILE_COUNT];
        tiles[0] = 1;
        tiles[4] = 1;
        tiles[7] = 1; // unnamed allocated channel -> should be assigned as src[0]
        let header = AnecHeader {
            size: task.len() as u64,
            td_size: task.len() as u32,
            td_count: 1,
            tsk_size: task.len() as u64,
            krn_size: 0,
            src_count: 1,
            dst_count: 1,
            tiles,
            nchw: [[0u64; 6]; TILE_COUNT],
        };
        let bind = bind_channels(&header, &task).expect("should bind unnamed channel");
        assert!(bind.derived);
        assert_eq!(bind.dst[0], 4);
        assert_eq!(bind.src[0], 7);

        // Remove tile 7 so counts do not match -> positional fallback (derived = false).
        let mut missing = header;
        missing.tiles[7] = 0;
        let fallback = bind_channels(&missing, &task).expect("fallback should succeed");
        assert!(!fallback.derived);
        assert_eq!(fallback.dst[0], 4);
        assert_eq!(fallback.src[0], 5);
    }

    #[test]
    fn bind_channels_rejects_malformed_task_streams() {
        let (header, stream, _) = synthetic_h13_container(64, 64, 1);

        // Zero td_count
        let mut zero_td = header.clone();
        zero_td.td_count = 0;
        assert!(bind_channels(&zero_td, &stream).is_err());

        // td_size < 40
        let mut short_td = header.clone();
        short_td.td_size = 36;
        assert!(bind_channels(&short_td, &stream).is_err());

        // td_size not multiple of 4
        let mut unaligned_td = header.clone();
        unaligned_td.td_size = 42;
        assert!(bind_channels(&unaligned_td, &stream).is_err());

        // OOB register record: header asks for 8 values (count = 8), exceeding descriptor len.
        let mut oob_task = vec![0u32; 11];
        oob_task[10] = (7u32 << 26) | 0x13800;
        let mut oob_bytes = Vec::new();
        for w in oob_task {
            oob_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mut oob_hdr = header.clone();
        oob_hdr.td_count = 1;
        oob_hdr.td_size = oob_bytes.len() as u32;
        assert!(bind_channels(&oob_hdr, &oob_bytes).is_err());

        // Next descriptor offset out of bounds
        let mut bad_next = stream.clone();
        put_u32(&mut bad_next, 7 * 4, (stream.len() as u32) + 4);
        assert!(bind_channels(&header, &bad_next).is_err());

        // Next descriptor offset misaligned
        let mut unaligned_next = stream.clone();
        put_u32(&mut unaligned_next, 7 * 4, 42);
        assert!(bind_channels(&header, &unaligned_next).is_err());
    }

    #[test]
    fn bind_channels_rejects_cyclic_task_stream() {
        let (mut header, mut stream, _) = synthetic_h13_container(64, 64, 1);
        put_u32(&mut stream, 7 * 4, 0);
        header.td_count = u32::MAX;
        let err =
            bind_channels(&header, &stream).expect_err("cyclic H13 task stream must be rejected");
        assert!(
            err.contains("cycle"),
            "expected cycle error message, got: {err}"
        );
    }

    #[test]
    fn open_exec_drop_lifecycle_and_btsp_nid_patching() {
        let state = Arc::new(Mutex::new(MockState::default()));
        let (header, stream, file) = synthetic_h13_container(256, 512, 2);
        let expected_tile = 2u64 << 0x09; // 1024 bytes with tile_shift=0x09
        let transport = Box::new(MockTransport {
            state: Arc::clone(&state),
        });

        let mut prog =
            Abi1Program::open(transport, &file, 0x09).expect("valid ABI 1 program should open");
        assert!(prog.bind().derived);
        assert_eq!(prog.tile_shift(), 0x09);
        assert_eq!(prog.src_count(), 2);
        assert_eq!(prog.dst_count(), 1);
        assert_eq!(prog.src_size(0), expected_tile);
        assert_eq!(prog.src_size(1), expected_tile);
        assert_eq!(prog.src_size(2), 0);
        assert_eq!(prog.dst_size(0), expected_tile);
        assert_eq!(prog.dst_size(1), 0);

        // Verify src_mut / dst_slice bounds and read/write
        prog.src_mut(0).expect("src 0 writable")[..4].copy_from_slice(&[1, 2, 3, 4]);
        assert!(prog.src_mut(2).is_none());
        assert_eq!(
            prog.dst_slice(0).expect("dst 0 readable").len(),
            expected_tile as usize
        );
        assert!(prog.dst_slice(1).is_none());

        // Verify bootstrap channel allocation size (aligned to 0x4000) and NID patch
        let expected_hdr0 = (0xfa23_1234u32 & 0x0f00_ffff) | ((ANE_FIFO_NID & 0xff) << 16);
        {
            let chan0 = prog
                .bos_chan0_bytes_for_test()
                .expect("chan0 mapped for verification");
            assert_eq!(&chan0[..stream.len()], stream.as_slice());
            assert!(chan0[stream.len()..header.size as usize]
                .iter()
                .all(|&b| b == 0));

            let btsp_slice = prog
                .bos_btsp_bytes_for_test()
                .expect("btsp mapped for verification");
            assert_eq!(btsp_slice.len(), TILE_ALIGN as usize);
            assert_eq!(
                u32::from_le_bytes(btsp_slice[..4].try_into().unwrap()),
                expected_hdr0
            );
            assert_eq!(
                &btsp_slice[4..header.td_size as usize],
                &stream[4..header.td_size as usize]
            );
            assert!(btsp_slice[header.td_size as usize..]
                .iter()
                .all(|&b| b == 0));
        }

        prog.exec().expect("exec should succeed");
        let allocated_handles: Vec<u32> = {
            let st = state.lock().unwrap();
            assert_eq!(st.submits.len(), 1);
            let sub = &st.submits[0];
            assert_eq!(sub.tsk_size, header.tsk_size);
            assert_eq!(sub.td_count, header.td_count);
            assert_eq!(sub.td_size, header.td_size);
            assert_eq!(sub.handles[0], 1);
            assert_eq!(sub.handles[4], 2);
            assert_eq!(sub.handles[5], 3);
            assert_eq!(sub.handles[6], 4);
            assert_eq!(sub.handles[1], 0);
            assert_eq!(sub.btsp_handle, 5);
            assert_eq!(st.allocated.len(), 5);
            assert!(st.freed.is_empty());
            st.allocated.keys().copied().collect()
        };

        drop(prog);
        let st = state.lock().unwrap();
        // btsp (handle 5) freed first, followed by tile channels (1, 2, 3, 4).
        assert_eq!(st.freed, vec![5, 1, 2, 3, 4]);
        assert_eq!(st.freed.len(), allocated_handles.len());
    }

    #[test]
    fn open_rejects_invalid_tile_shift_and_overrun_and_truncated_payload() {
        let (_hdr, _stream, file) = synthetic_h13_container(256, 512, 1);

        // tile_shift 0 and 21 are out of range (1..=20)
        for bad_shift in [0u32, 21u32] {
            let st = Arc::new(Mutex::new(MockState::default()));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(Abi1Program::open(t, &file, bad_shift).is_err());
            assert!(st.lock().unwrap().allocated.is_empty());
        }

        // size > tile_size(0, tile_shift): tiles[0] == 1, shift 1 -> 2 bytes
        {
            let st = Arc::new(Mutex::new(MockState::default()));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(Abi1Program::open(t, &file, 1).is_err());
            assert!(st.lock().unwrap().allocated.is_empty());
        }

        // DMA overrun on channel 4 (tiles[4] = 1, shift = 9 -> 512 bytes, extent = 1024 bytes)
        {
            let (_, _, overrun_file) = synthetic_h13_container(256, 1024, 1);
            let st = Arc::new(Mutex::new(MockState::default()));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(Abi1Program::open(t, &overrun_file, 0x09).is_err());
            assert!(st.lock().unwrap().allocated.is_empty());
        }

        // Truncated file missing payload past 0x1000
        {
            let st = Arc::new(Mutex::new(MockState::default()));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(Abi1Program::open(t, &file[..ANEC_HEADER_SIZE], TILE_SHIFT_DEFAULT).is_err());
        }

        // Payload shorter than td_size
        {
            let st = Arc::new(Mutex::new(MockState::default()));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(
                Abi1Program::open(t, &file[..ANEC_HEADER_SIZE + 8], TILE_SHIFT_DEFAULT).is_err()
            );
        }
    }

    #[test]
    fn open_partial_init_failure_frees_every_allocated_bo() {
        let (_, _, file) = synthetic_h13_container(256, 512, 1);

        // Fail bo_init on the 3rd BO (channel 5, after channels 0 and 4 succeeded)
        {
            let st = Arc::new(Mutex::new(MockState {
                fail_bo_init_on_call: Some(3),
                ..Default::default()
            }));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(Abi1Program::open(t, &file, TILE_SHIFT_DEFAULT).is_err());
            let guard = st.lock().unwrap();
            assert_eq!(guard.allocated.len(), 2);
            assert_eq!(guard.freed, vec![1, 2]);
        }

        // Fail mmap on the 3rd BO (channel 5, after bo_init succeeded for 0, 4, and 5)
        {
            let st = Arc::new(Mutex::new(MockState {
                fail_mmap_on_call: Some(3),
                ..Default::default()
            }));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(Abi1Program::open(t, &file, TILE_SHIFT_DEFAULT).is_err());
            let guard = st.lock().unwrap();
            assert_eq!(guard.allocated.len(), 3);
            assert!(guard.freed.contains(&1));
            assert!(guard.freed.contains(&2));
            assert!(guard.freed.contains(&3));
            assert_eq!(guard.freed.len(), 3);
        }

        // Fail mmap on btsp (5th BO) -> all 5 handles freed
        {
            let st = Arc::new(Mutex::new(MockState {
                fail_mmap_on_call: Some(5),
                ..Default::default()
            }));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(Abi1Program::open(t, &file, TILE_SHIFT_DEFAULT).is_err());
            let guard = st.lock().unwrap();
            assert_eq!(guard.allocated.len(), 5);
            for h in 1..=5 {
                assert!(guard.freed.contains(&h), "handle {h} leaked");
            }
            assert_eq!(guard.freed.len(), 5);
        }
    }

    #[test]
    fn open_file_matches_open_and_rejects_truncated_files() {
        struct RemoveOnDrop(std::path::PathBuf);
        impl Drop for RemoveOnDrop {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let (_, _, file) = synthetic_h13_container(256, 512, 1);
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let valid_path = dir.join(format!("joshua-abi1-valid-{pid}.anec"));
        let trunc_path = dir.join(format!("joshua-abi1-trunc-{pid}.anec"));
        let short_path = dir.join(format!("joshua-abi1-short-{pid}.anec"));
        let _guards = (
            RemoveOnDrop(valid_path.clone()),
            RemoveOnDrop(trunc_path.clone()),
            RemoveOnDrop(short_path.clone()),
        );
        std::fs::write(&valid_path, &file).unwrap();
        std::fs::write(&trunc_path, &file[..ANEC_HEADER_SIZE]).unwrap();
        std::fs::write(&short_path, &file[..ANEC_HEADER_SIZE + 8]).unwrap();

        let st_slice = Arc::new(Mutex::new(MockState::default()));
        let p_slice = Abi1Program::open(
            Box::new(MockTransport {
                state: Arc::clone(&st_slice),
            }),
            &file,
            TILE_SHIFT_DEFAULT,
        )
        .unwrap();

        let st_file = Arc::new(Mutex::new(MockState::default()));
        let p_file = Abi1Program::open_file(
            Box::new(MockTransport {
                state: Arc::clone(&st_file),
            }),
            &valid_path,
            TILE_SHIFT_DEFAULT,
        )
        .unwrap();

        assert_eq!(p_file.src_count(), p_slice.src_count());
        assert_eq!(p_file.dst_count(), p_slice.dst_count());
        for i in 0..p_slice.src_count() {
            assert_eq!(p_file.src_size(i), p_slice.src_size(i));
        }
        for i in 0..p_slice.dst_count() {
            assert_eq!(p_file.dst_size(i), p_slice.dst_size(i));
        }
        assert_eq!(
            p_file.bos.chans[0].as_ref().unwrap().region.as_slice(),
            p_slice.bos.chans[0].as_ref().unwrap().region.as_slice()
        );
        assert_eq!(
            p_file.bos.btsp_chan.as_ref().unwrap().region.as_slice(),
            p_slice.bos.btsp_chan.as_ref().unwrap().region.as_slice()
        );
        drop(p_file);
        drop(p_slice);

        for bad in [&trunc_path, &short_path] {
            let st = Arc::new(Mutex::new(MockState::default()));
            let t = Box::new(MockTransport {
                state: Arc::clone(&st),
            });
            assert!(Abi1Program::open_file(t, bad, TILE_SHIFT_DEFAULT).is_err());
            assert!(st.lock().unwrap().allocated.is_empty());
        }

        // Multi-task artifact truncated after the first task descriptor must
        // fail validation before allocating auxiliary/bootstrap BOs.
        let (two_hdr, _, two_file) = synthetic_h13_container(256, 512, 2);
        let cut_path = dir.join(format!("joshua-abi1-cut2-{pid}.anec"));
        let _cut_guard = RemoveOnDrop(cut_path.clone());
        std::fs::write(
            &cut_path,
            &two_file[..ANEC_HEADER_SIZE + two_hdr.td_size as usize],
        )
        .unwrap();
        let st_cut = Arc::new(Mutex::new(MockState::default()));
        let t_cut = Box::new(MockTransport {
            state: Arc::clone(&st_cut),
        });
        assert!(Abi1Program::open_file(t_cut, &cut_path, TILE_SHIFT_DEFAULT).is_err());
        let cut_guard = st_cut.lock().unwrap();
        assert_eq!(cut_guard.allocated.len(), 1);
        assert_eq!(cut_guard.freed, vec![1]);
    }
}
