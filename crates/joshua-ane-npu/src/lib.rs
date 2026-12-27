//! Pure-Rust Linux DRM ANE driver plugin bridging Joshua's `joshua_npu_*`
//! C ABI directly to Apple Silicon ANE kernel nodes (`/dev/accel/accel*`)
//! across all four kernel ABIs:
//! - ABI 0: M6 / H18 ANEP resident-call (`abi0`)
//! - ABI 1: M1 / H13 `.anec` (`abi1`)
//! - ABI 2: M2 / H14 / T6021 `.anec` (`abi2`)
//! - ABI 3: M3–M5 / H15–H17 HWX (`abi3`)
//!
//! All four C ABI entry points wrap their body in `std::panic::catch_unwind`
//! so a Rust panic can never unwind across the FFI boundary.

pub mod abi0;
pub mod abi1;
pub mod abi2;
pub mod abi3;
pub mod drm;
pub mod manifest;
pub mod uapi;

use std::collections::HashMap;
use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use drm::{open_ane_device, AneTransport, DeviceInfo};
use manifest::{KvStatePair, LogitsDtype, ResolvedManifest, ScalarDtype};

const ERR_INVALID_ARG: i32 = -1;
const ERR_MANIFEST: i32 = -2;
const ERR_OPEN_DEVICE: i32 = -3;
const ERR_INIT_NETWORK: i32 = -4;
const ERR_CHANNEL_SIZE: i32 = -5;
const ERR_BAD_POS: i32 = -6;
const ERR_CTX_OVERFLOW: i32 = -7;
const ERR_EXEC: i32 = -8;
const ERR_ENCODE: i32 = -9;
const ERR_PANIC: i32 = -100;

struct SessionErr {
    code: i32,
    message: String,
}

impl SessionErr {
    fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Returns the process-global mutex serializing `exec` calls on `dev_id`.
fn dev_mutex(dev_id: i32) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<i32, Arc<Mutex<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(
        guard
            .entry(dev_id)
            .or_insert_with(|| Arc::new(Mutex::new(()))),
    )
}

/// Unified pure-Rust handle over all four Linux DRM ANE kernel ABIs.
pub enum AneProgram {
    Abi0(abi0::Abi0Program),
    Abi1(abi1::Abi1Program),
    Abi2(abi2::Abi2Program),
    Abi3(abi3::Abi3Program),
}

impl AneProgram {
    /// Dispatch program loading on `info.abi_major` (`0..=3`).
    pub fn open(
        transport: Box<dyn AneTransport>,
        info: DeviceInfo,
        artifact_bytes: &[u8],
        artifact_path: Option<&Path>,
        tile_shift: Option<u32>,
    ) -> Result<Self, String> {
        match info.abi_major {
            0 => Ok(Self::Abi0(abi0::Abi0Program::open(
                transport,
                artifact_bytes,
                artifact_path,
            )?)),
            1 => Ok(Self::Abi1(abi1::Abi1Program::open(
                transport,
                artifact_bytes,
                tile_shift.unwrap_or(abi1::TILE_SHIFT_DEFAULT),
            )?)),
            2 => Ok(Self::Abi2(abi2::Abi2Program::open(
                transport,
                artifact_bytes,
            )?)),
            3 => Ok(Self::Abi3(abi3::Abi3Program::open(
                transport,
                artifact_bytes,
                info.abi_minor,
            )?)),
            other => Err(format!(
                "unsupported ANE DRM ABI major {other} (expected 0..=3)"
            )),
        }
    }

    /// Load an artifact from `artifact_path`, avoiding a full heap copy on
    /// ABI 1 by reading directly into the mapped program BO.
    pub fn open_file(
        transport: Box<dyn AneTransport>,
        info: DeviceInfo,
        artifact_path: &Path,
        tile_shift: Option<u32>,
    ) -> Result<Self, String> {
        if info.abi_major == 1 {
            return Ok(Self::Abi1(abi1::Abi1Program::open_file(
                transport,
                artifact_path,
                tile_shift.unwrap_or(abi1::TILE_SHIFT_DEFAULT),
            )?));
        }
        let artifact_bytes = std::fs::read(artifact_path)
            .map_err(|e| format!("failed to read ANE artifact {artifact_path:?}: {e}"))?;
        Self::open(
            transport,
            info,
            &artifact_bytes,
            Some(artifact_path),
            tile_shift,
        )
    }

    pub fn src_count(&self) -> u32 {
        match self {
            Self::Abi0(p) => p.src_count(),
            Self::Abi1(p) => p.src_count(),
            Self::Abi2(p) => p.src_count(),
            Self::Abi3(p) => p.src_count(),
        }
    }

    pub fn dst_count(&self) -> u32 {
        match self {
            Self::Abi0(p) => p.dst_count(),
            Self::Abi1(p) => p.dst_count(),
            Self::Abi2(p) => p.dst_count(),
            Self::Abi3(p) => p.dst_count(),
        }
    }

    pub fn src_size(&self, idx: u32) -> u64 {
        match self {
            Self::Abi0(p) => p.src_size(idx),
            Self::Abi1(p) => p.src_size(idx),
            Self::Abi2(p) => p.src_size(idx),
            Self::Abi3(p) => p.src_size(idx),
        }
    }

    pub fn dst_size(&self, idx: u32) -> u64 {
        match self {
            Self::Abi0(p) => p.dst_size(idx),
            Self::Abi1(p) => p.dst_size(idx),
            Self::Abi2(p) => p.dst_size(idx),
            Self::Abi3(p) => p.dst_size(idx),
        }
    }

    pub fn src_mut(&mut self, idx: u32) -> Option<&mut [u8]> {
        match self {
            Self::Abi0(p) => p.src_mut(idx),
            Self::Abi1(p) => p.src_mut(idx),
            Self::Abi2(p) => p.src_mut(idx),
            Self::Abi3(p) => p.src_mut(idx),
        }
    }

    pub fn dst_slice(&self, idx: u32) -> Option<&[u8]> {
        match self {
            Self::Abi0(p) => p.dst_slice(idx),
            Self::Abi1(p) => p.dst_slice(idx),
            Self::Abi2(p) => p.dst_slice(idx),
            Self::Abi3(p) => p.dst_slice(idx),
        }
    }

    pub fn exec(&mut self) -> Result<(), String> {
        match self {
            Self::Abi0(p) => p.exec(),
            Self::Abi1(p) => p.exec(),
            Self::Abi2(p) => p.exec(),
            Self::Abi3(p) => p.exec(),
        }
    }
}

fn write_scalar(
    program: &mut AneProgram,
    idx: u32,
    dtype: ScalarDtype,
    value: u32,
) -> Result<(), SessionErr> {
    let mut encoded = [0u8; 4];
    let width = dtype
        .encode_u32(value, &mut encoded)
        .map_err(|msg| SessionErr::new(ERR_ENCODE, msg))?;
    let dst = program.src_mut(idx).ok_or_else(|| {
        SessionErr::new(ERR_ENCODE, format!("input channel {idx} is not writable"))
    })?;
    if dst.len() < width {
        return Err(SessionErr::new(
            ERR_ENCODE,
            format!(
                "input channel {idx} too small (need {width} bytes, got {})",
                dst.len()
            ),
        ));
    }
    dst[..width].copy_from_slice(&encoded[..width]);
    Ok(())
}

/// Stateful inference session wrapping a loaded [`AneProgram`].
pub struct AneSession {
    program: AneProgram,
    dev_lock: Arc<Mutex<()>>,
    vocab_size: usize,
    effective_max_ctx: u32,
    cur_pos: u32,
    token_input_idx: u32,
    token_dtype: ScalarDtype,
    pos_input: Option<(u32, ScalarDtype)>,
    logits_output_idx: u32,
    logits_dtype: LogitsDtype,
    kv_channels: Vec<(KvStatePair, usize)>,
    kv_scratch: Vec<u8>,
}

impl AneSession {
    /// Open a session from `model_path` (or its `.anec.json` sidecar) over an
    /// explicit [`AneTransport`], dispatching on `info.abi_major`.
    pub fn open_with_transport(
        model_path: &Path,
        n_ctx: u32,
        transport: Box<dyn AneTransport>,
        info: DeviceInfo,
    ) -> Result<Self, String> {
        if n_ctx == 0 {
            return Err("n_ctx must be greater than zero".into());
        }
        let resolved = manifest::load_manifest(model_path)?;
        Self::open_resolved(resolved, n_ctx, transport, info).map_err(|e| e.message)
    }

    fn open_resolved(
        resolved: ResolvedManifest,
        n_ctx: u32,
        transport: Box<dyn AneTransport>,
        info: DeviceInfo,
    ) -> Result<Self, SessionErr> {
        let program = AneProgram::open_file(
            transport,
            info,
            &resolved.anec_path,
            resolved.manifest.tile_shift,
        )
        .map_err(|msg| SessionErr::new(ERR_INIT_NETWORK, msg))?;

        let sizes = resolved
            .manifest
            .validate_channel_sizes(|idx| program.src_size(idx), |idx| program.dst_size(idx))
            .map_err(|msg| SessionErr::new(ERR_CHANNEL_SIZE, msg))?;

        let max_kv_bytes = sizes.kv_bytes.iter().copied().max().unwrap_or(0);
        let mut kv_scratch = Vec::new();
        if max_kv_bytes > 0 {
            kv_scratch.try_reserve_exact(max_kv_bytes).map_err(|e| {
                SessionErr::new(
                    ERR_CHANNEL_SIZE,
                    format!("failed to allocate KV scratch buffer ({max_kv_bytes} bytes): {e}"),
                )
            })?;
            kv_scratch.resize(max_kv_bytes, 0);
        }

        let kv_channels = resolved
            .manifest
            .kv_state_pairs
            .iter()
            .copied()
            .zip(sizes.kv_bytes)
            .collect();
        let pos_input = resolved
            .manifest
            .pos_input_idx
            .map(|idx| (idx, resolved.manifest.pos_dtype));
        let vocab_size = resolved.manifest.vocab_size as usize;
        let effective_max_ctx = std::cmp::min(n_ctx, resolved.manifest.max_ctx);

        Ok(Self {
            program,
            dev_lock: dev_mutex(resolved.manifest.dev_id),
            vocab_size,
            effective_max_ctx,
            cur_pos: 0,
            token_input_idx: resolved.manifest.token_input_idx,
            token_dtype: resolved.manifest.token_dtype,
            pos_input,
            logits_output_idx: resolved.manifest.logits_output_idx,
            logits_dtype: resolved.manifest.logits_dtype,
            kv_channels,
            kv_scratch,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn program(&self) -> &AneProgram {
        &self.program
    }

    /// Step `tokens` sequentially starting at contiguous position `pos` and
    /// decode the last token's logits into `out_logits`.
    pub fn forward(
        &mut self,
        tokens: &[u32],
        pos: u32,
        out_logits: &mut [f32],
    ) -> Result<(), String> {
        self.forward_inner(tokens, pos, out_logits)
            .map_err(|e| e.message)
    }

    fn forward_inner(
        &mut self,
        tokens: &[u32],
        pos: u32,
        out_logits: &mut [f32],
    ) -> Result<(), SessionErr> {
        if tokens.is_empty() || out_logits.len() != self.vocab_size {
            return Err(SessionErr::new(
                ERR_INVALID_ARG,
                "tokens must be non-empty and out_logits must match vocab_size",
            ));
        }
        if pos != self.cur_pos {
            return Err(SessionErr::new(
                ERR_BAD_POS,
                format!("expected contiguous pos {}, got {pos}", self.cur_pos),
            ));
        }
        let n_tokens_u32 = u32::try_from(tokens.len())
            .map_err(|_| SessionErr::new(ERR_CTX_OVERFLOW, "token batch length overflows u32"))?;
        let end_pos = pos
            .checked_add(n_tokens_u32)
            .ok_or_else(|| SessionErr::new(ERR_CTX_OVERFLOW, "position overflow"))?;
        if end_pos > self.effective_max_ctx {
            return Err(SessionErr::new(
                ERR_CTX_OVERFLOW,
                format!(
                    "sequence end position {end_pos} exceeds effective max_ctx {}",
                    self.effective_max_ctx
                ),
            ));
        }

        for (offset, &token) in tokens.iter().enumerate() {
            let step_pos = pos + offset as u32;
            write_scalar(
                &mut self.program,
                self.token_input_idx,
                self.token_dtype,
                token,
            )?;
            if let Some((pos_idx, pos_dtype)) = self.pos_input {
                write_scalar(&mut self.program, pos_idx, pos_dtype, step_pos)?;
            }
            {
                let _guard = self.dev_lock.lock().unwrap_or_else(|e| e.into_inner());
                self.program
                    .exec()
                    .map_err(|msg| SessionErr::new(ERR_EXEC, msg))?;
            }
            for &(pair, byte_len) in &self.kv_channels {
                let src = self.program.dst_slice(pair.dst_idx).ok_or_else(|| {
                    SessionErr::new(
                        ERR_CHANNEL_SIZE,
                        format!("kv output channel {} not readable", pair.dst_idx),
                    )
                })?;
                if src.len() < byte_len {
                    return Err(SessionErr::new(
                        ERR_CHANNEL_SIZE,
                        format!(
                            "kv output channel {} truncated ({} < {byte_len})",
                            pair.dst_idx,
                            src.len()
                        ),
                    ));
                }
                self.kv_scratch[..byte_len].copy_from_slice(&src[..byte_len]);

                let dst = self.program.src_mut(pair.src_idx).ok_or_else(|| {
                    SessionErr::new(
                        ERR_CHANNEL_SIZE,
                        format!("kv input channel {} not writable", pair.src_idx),
                    )
                })?;
                if dst.len() < byte_len {
                    return Err(SessionErr::new(
                        ERR_CHANNEL_SIZE,
                        format!(
                            "kv input channel {} truncated ({} < {byte_len})",
                            pair.src_idx,
                            dst.len()
                        ),
                    ));
                }
                dst[..byte_len].copy_from_slice(&self.kv_scratch[..byte_len]);
            }
            self.cur_pos = step_pos + 1;
        }

        let logits_raw = self
            .program
            .dst_slice(self.logits_output_idx)
            .ok_or_else(|| {
                SessionErr::new(
                    ERR_CHANNEL_SIZE,
                    format!(
                        "logits output channel {} not readable",
                        self.logits_output_idx
                    ),
                )
            })?;
        self.logits_dtype
            .decode_into(logits_raw, out_logits)
            .map_err(|msg| SessionErr::new(ERR_CHANNEL_SIZE, msg))
    }

    /// Zero every KV-state `src_idx` buffer and reset `cur_pos` to `0`.
    pub fn reset(&mut self) -> Result<(), String> {
        self.reset_inner().map_err(|e| e.message)
    }

    fn reset_inner(&mut self) -> Result<(), SessionErr> {
        for &(pair, byte_len) in &self.kv_channels {
            let dst = self.program.src_mut(pair.src_idx).ok_or_else(|| {
                SessionErr::new(
                    ERR_CHANNEL_SIZE,
                    format!("kv input channel {} not writable on reset", pair.src_idx),
                )
            })?;
            if dst.len() < byte_len {
                return Err(SessionErr::new(
                    ERR_CHANNEL_SIZE,
                    format!(
                        "kv input channel {} truncated ({} < {byte_len})",
                        pair.src_idx,
                        dst.len()
                    ),
                ));
            }
            dst[..byte_len].fill(0);
        }
        self.cur_pos = 0;
        Ok(())
    }
}

fn init_inner(model_path: &Path, n_ctx: u32) -> Result<(u32, Box<AneSession>), i32> {
    if n_ctx == 0 {
        return Err(ERR_INVALID_ARG);
    }
    let resolved = manifest::load_manifest(model_path).map_err(|_| ERR_MANIFEST)?;
    let (transport, info) =
        open_ane_device(resolved.manifest.dev_id).map_err(|_| ERR_OPEN_DEVICE)?;
    let session = AneSession::open_resolved(resolved, n_ctx, Box::new(transport), info)
        .map_err(|e| e.code)?;
    Ok((session.vocab_size as u32, Box::new(session)))
}

/// Initialise a pure-Rust Linux DRM ANE session from `model_path` (or its
/// `.anec.json` sidecar).
///
/// # Safety
/// `model_path` must be a valid NUL-terminated string; `out_vocab` and
/// `out_handle` must be valid for writes.
#[no_mangle]
pub unsafe extern "C" fn joshua_npu_init(
    model_path: *const c_char,
    n_ctx: u32,
    out_vocab: *mut u32,
    out_handle: *mut *mut c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if model_path.is_null() || out_vocab.is_null() || out_handle.is_null() {
            return ERR_INVALID_ARG;
        }
        let Ok(path_str) = CStr::from_ptr(model_path).to_str() else {
            return ERR_MANIFEST;
        };
        match init_inner(Path::new(path_str), n_ctx) {
            Ok((vocab, session)) => {
                *out_vocab = vocab;
                *out_handle = Box::into_raw(session).cast::<c_void>();
                0
            }
            Err(code) => code,
        }
    }))
    .unwrap_or(ERR_PANIC)
}

/// Step `n_tokens` sequentially starting at contiguous position `pos` and write
/// last-token `f32` logits into `out_logits`.
///
/// # Safety
/// `handle` must come from `joshua_npu_init`; `tokens` must be valid for
/// `n_tokens` reads; `out_logits` must be valid for `vocab_size` writes.
#[no_mangle]
pub unsafe extern "C" fn joshua_npu_forward(
    handle: *mut c_void,
    tokens: *const u32,
    n_tokens: u32,
    pos: u32,
    out_logits: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() || tokens.is_null() || out_logits.is_null() || n_tokens == 0 {
            return ERR_INVALID_ARG;
        }
        let session = &mut *handle.cast::<AneSession>();
        let token_slice = std::slice::from_raw_parts(tokens, n_tokens as usize);
        let logit_slice = std::slice::from_raw_parts_mut(out_logits, session.vocab_size);
        match session.forward_inner(token_slice, pos, logit_slice) {
            Ok(()) => 0,
            Err(e) => e.code,
        }
    }))
    .unwrap_or(ERR_PANIC)
}

/// Zero every KV-state `src_idx` buffer and reset `cur_pos` to `0`.
///
/// # Safety
/// `handle` must come from `joshua_npu_init`.
#[no_mangle]
pub unsafe extern "C" fn joshua_npu_reset(handle: *mut c_void) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if handle.is_null() {
            return ERR_INVALID_ARG;
        }
        let session = &mut *handle.cast::<AneSession>();
        match session.reset_inner() {
            Ok(()) => 0,
            Err(e) => e.code,
        }
    }))
    .unwrap_or(ERR_PANIC)
}

/// Release a session created by `joshua_npu_init`.
///
/// # Safety
/// `handle` must come from `joshua_npu_init` and must not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn joshua_npu_free(handle: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle.cast::<AneSession>()));
        }
    }));
}
