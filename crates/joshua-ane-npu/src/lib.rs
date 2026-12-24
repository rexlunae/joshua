//! Pure-Rust NPU plugin bridging Joshua's `joshua_npu_*` C ABI to
//! `joshuaswarren/omarchy-ane`'s `libane.so` runtime.
//!
//! All four C ABI entry points wrap their body in `std::panic::catch_unwind`
//! so a Rust panic can never unwind across the FFI boundary.

pub mod abi0;
pub mod abi1;
pub mod abi2;
pub mod abi3;
pub mod drm;
pub mod libane;
pub mod manifest;
pub mod uapi;

use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::Arc;

use libane::{AneNetwork, LibAne, ANE_CHAN_DIR_DST, ANE_CHAN_DIR_SRC};
use manifest::{LogitsDtype, ScalarDtype};

const ERR_INVALID_ARG: i32 = -1;
const ERR_MANIFEST: i32 = -2;
const ERR_LOAD_LIBANE: i32 = -3;
const ERR_INIT_NETWORK: i32 = -4;
const ERR_CHANNEL_SIZE: i32 = -5;
const ERR_BAD_POS: i32 = -6;
const ERR_CTX_OVERFLOW: i32 = -7;
const ERR_EXEC: i32 = -8;
const ERR_ENCODE: i32 = -9;
const ERR_PANIC: i32 = -100;

/// Backing storage for one ANE input or output channel.
enum ChannelBuf {
    /// Zero-copy pointer returned by `ane_chan_map`; valid for the lifetime of `AneNetwork`.
    Mapped { ptr: *mut u8, len: usize },
    /// Full-channel host buffer sized strictly to `__ane_src_size` / `__ane_dst_size`.
    Staged(Vec<u8>),
}

// SAFETY: `ChannelBuf` is exclusively owned by a single `AneSession` handle
// accessed via `&mut` across the C ABI boundary.
unsafe impl Send for ChannelBuf {}

impl ChannelBuf {
    fn open_src(network: &AneNetwork, idx: u32, size: usize) -> Self {
        match network.chan_map(ANE_CHAN_DIR_SRC, idx, size) {
            Some(ptr) => Self::Mapped { ptr, len: size },
            None => Self::Staged(vec![0u8; size]),
        }
    }

    fn open_dst(network: &AneNetwork, idx: u32, size: usize) -> Self {
        match network.chan_map(ANE_CHAN_DIR_DST, idx, size) {
            Some(ptr) => Self::Mapped { ptr, len: size },
            None => Self::Staged(vec![0u8; size]),
        }
    }

    fn write_scalar_and_send(
        &mut self,
        network: &AneNetwork,
        idx: u32,
        dtype: ScalarDtype,
        value: u32,
    ) -> Result<(), String> {
        let mut encoded = [0u8; 4];
        let width = dtype.encode_u32(value, &mut encoded)?;
        match self {
            Self::Mapped { ptr, len } => {
                debug_assert!(*len >= width);
                // SAFETY: `ptr` is valid for `len >= width` bytes for `network`'s lifetime.
                unsafe {
                    std::ptr::copy_nonoverlapping(encoded.as_ptr(), *ptr, width);
                }
            }
            Self::Staged(buf) => {
                buf[..width].copy_from_slice(&encoded[..width]);
                // SAFETY: `buf` is allocated to the full `__ane_src_size(nn, idx)`.
                unsafe {
                    network.send(idx, buf.as_mut_ptr());
                }
            }
        }
        Ok(())
    }

    fn read_logits(
        &mut self,
        network: &AneNetwork,
        idx: u32,
        dtype: LogitsDtype,
        out: &mut [f32],
    ) -> Result<(), String> {
        match self {
            Self::Mapped { ptr, len } => {
                // SAFETY: `ptr` is valid for `len` bytes for `network`'s lifetime.
                let slice = unsafe { std::slice::from_raw_parts(*ptr, *len) };
                dtype.decode_into(slice, out)
            }
            Self::Staged(buf) => {
                // SAFETY: `buf` is allocated to the full `__ane_dst_size(nn, idx)`.
                unsafe {
                    network.read(idx, buf.as_mut_ptr());
                }
                dtype.decode_into(buf, out)
            }
        }
    }

    fn zero_src(&mut self, network: &AneNetwork, idx: u32) {
        match self {
            Self::Mapped { ptr, len } => {
                // SAFETY: `ptr` is valid for `len` writable bytes.
                unsafe {
                    std::ptr::write_bytes(*ptr, 0, *len);
                }
            }
            Self::Staged(buf) => {
                buf.fill(0);
                // SAFETY: `buf` is allocated to the full `__ane_src_size(nn, idx)`.
                unsafe {
                    network.send(idx, buf.as_mut_ptr());
                }
            }
        }
    }
}

struct KvChannel {
    src_idx: u32,
    dst_idx: u32,
    byte_len: usize,
    src: ChannelBuf,
    dst: ChannelBuf,
}

impl KvChannel {
    fn propagate(&mut self, network: &AneNetwork) {
        let n = self.byte_len;
        match (&mut self.src, &mut self.dst) {
            (
                ChannelBuf::Mapped { ptr: src_ptr, .. },
                ChannelBuf::Mapped { ptr: dst_ptr, .. },
            ) => {
                // SAFETY: both mapped pointers cover at least `n` bytes; `copy` tolerates overlap.
                unsafe {
                    std::ptr::copy(*dst_ptr as *const u8, *src_ptr, n);
                }
            }
            (ChannelBuf::Mapped { ptr: src_ptr, .. }, ChannelBuf::Staged(dst_buf)) => {
                // SAFETY: `dst_buf` has full `__ane_dst_size`, `src_ptr` covers at least `n` bytes.
                unsafe {
                    network.read(self.dst_idx, dst_buf.as_mut_ptr());
                    std::ptr::copy_nonoverlapping(dst_buf.as_ptr(), *src_ptr, n);
                }
            }
            (ChannelBuf::Staged(src_buf), ChannelBuf::Mapped { ptr: dst_ptr, .. }) => {
                // SAFETY: `src_buf` has full `__ane_src_size`, `dst_ptr` covers at least `n` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(*dst_ptr as *const u8, src_buf.as_mut_ptr(), n);
                    network.send(self.src_idx, src_buf.as_mut_ptr());
                }
            }
            (ChannelBuf::Staged(src_buf), ChannelBuf::Staged(dst_buf)) => {
                // SAFETY: both buffers are allocated to their full channel sizes (`n`).
                unsafe {
                    network.read(self.dst_idx, dst_buf.as_mut_ptr());
                    src_buf[..n].copy_from_slice(&dst_buf[..n]);
                    network.send(self.src_idx, src_buf.as_mut_ptr());
                }
            }
        }
    }
}

struct AneSession {
    network: AneNetwork,
    vocab_size: usize,
    effective_max_ctx: u32,
    cur_pos: u32,
    token_input_idx: u32,
    token_dtype: ScalarDtype,
    token_buf: ChannelBuf,
    pos_input: Option<(u32, ScalarDtype, ChannelBuf)>,
    logits_output_idx: u32,
    logits_dtype: LogitsDtype,
    logits_buf: ChannelBuf,
    kv_channels: Vec<KvChannel>,
}

fn init_inner(model_path: &Path, n_ctx: u32) -> Result<(u32, Box<AneSession>), i32> {
    if n_ctx == 0 {
        return Err(ERR_INVALID_ARG);
    }
    let resolved = manifest::load_manifest(model_path).map_err(|_| ERR_MANIFEST)?;
    let lib = Arc::new(LibAne::open().map_err(|_| ERR_LOAD_LIBANE)?);
    let network = AneNetwork::init(
        lib,
        &resolved.anec_path,
        resolved.manifest.dev_id,
        resolved.manifest.tile_shift,
    )
    .map_err(|_| ERR_INIT_NETWORK)?;

    let sizes = resolved
        .manifest
        .validate_channel_sizes(|idx| network.src_size(idx), |idx| network.dst_size(idx))
        .map_err(|_| ERR_CHANNEL_SIZE)?;

    let token_buf = ChannelBuf::open_src(
        &network,
        resolved.manifest.token_input_idx,
        sizes.token_src,
    );
    let pos_input = match (resolved.manifest.pos_input_idx, sizes.pos_src) {
        (Some(idx), Some(sz)) => Some((
            idx,
            resolved.manifest.pos_dtype,
            ChannelBuf::open_src(&network, idx, sz),
        )),
        _ => None,
    };
    let logits_buf = ChannelBuf::open_dst(
        &network,
        resolved.manifest.logits_output_idx,
        sizes.logits_dst,
    );
    let kv_channels = resolved
        .manifest
        .kv_state_pairs
        .iter()
        .zip(sizes.kv_bytes.iter())
        .map(|(pair, &byte_len)| KvChannel {
            src_idx: pair.src_idx,
            dst_idx: pair.dst_idx,
            byte_len,
            src: ChannelBuf::open_src(&network, pair.src_idx, byte_len),
            dst: ChannelBuf::open_dst(&network, pair.dst_idx, byte_len),
        })
        .collect();

    let vocab = resolved.manifest.vocab_size;
    let effective_max_ctx = std::cmp::min(n_ctx, resolved.manifest.max_ctx);
    let session = Box::new(AneSession {
        network,
        vocab_size: vocab as usize,
        effective_max_ctx,
        cur_pos: 0,
        token_input_idx: resolved.manifest.token_input_idx,
        token_dtype: resolved.manifest.token_dtype,
        token_buf,
        pos_input,
        logits_output_idx: resolved.manifest.logits_output_idx,
        logits_dtype: resolved.manifest.logits_dtype,
        logits_buf,
        kv_channels,
    });
    Ok((vocab, session))
}

impl AneSession {
    fn forward(&mut self, tokens: &[u32], pos: u32, out_logits: &mut [f32]) -> i32 {
        if tokens.is_empty() || out_logits.len() != self.vocab_size {
            return ERR_INVALID_ARG;
        }
        if pos != self.cur_pos {
            return ERR_BAD_POS;
        }
        let Ok(n_tokens_u32) = u32::try_from(tokens.len()) else {
            return ERR_CTX_OVERFLOW;
        };
        let Some(end_pos) = pos.checked_add(n_tokens_u32) else {
            return ERR_CTX_OVERFLOW;
        };
        if end_pos > self.effective_max_ctx {
            return ERR_CTX_OVERFLOW;
        }

        for (offset, &token) in tokens.iter().enumerate() {
            let step_pos = pos + offset as u32;
            if self
                .token_buf
                .write_scalar_and_send(&self.network, self.token_input_idx, self.token_dtype, token)
                .is_err()
            {
                return ERR_ENCODE;
            }
            if let Some((pos_idx, pos_dtype, pos_buf)) = &mut self.pos_input {
                if pos_buf
                    .write_scalar_and_send(&self.network, *pos_idx, *pos_dtype, step_pos)
                    .is_err()
                {
                    return ERR_ENCODE;
                }
            }
            if self.network.exec().is_err() {
                return ERR_EXEC;
            }
            for kv in &mut self.kv_channels {
                kv.propagate(&self.network);
            }
            self.cur_pos = step_pos + 1;
        }

        if self
            .logits_buf
            .read_logits(
                &self.network,
                self.logits_output_idx,
                self.logits_dtype,
                out_logits,
            )
            .is_err()
        {
            return ERR_CHANNEL_SIZE;
        }
        0
    }

    fn reset(&mut self) -> i32 {
        for kv in &mut self.kv_channels {
            kv.src.zero_src(&self.network, kv.src_idx);
        }
        self.cur_pos = 0;
        0
    }
}

/// Initialise an `omarchy-ane` session from `model_path` (or its `.anec.json` sidecar).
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
        session.forward(token_slice, pos, logit_slice)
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
        session.reset()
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
