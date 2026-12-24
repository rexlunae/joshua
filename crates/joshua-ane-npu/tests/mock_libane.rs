//! Standalone pure-Rust mock `libane.so` fixture implementing the exact
//! `joshuaswarren/omarchy-ane` `libane/ane.h` ABI.
//!
//! Compile directly with `rustc --edition 2021 --crate-type cdylib` for the
//! full-featured variant (exports `ane_device_info`, `__ane_init_shift`, and
//! `ane_chan_map`), or additionally pass `--cfg mock_libane_legacy` for the
//! legacy variant exporting only the seven required symbols.

use std::ffi::CStr;
use std::fs;
use std::os::raw::{c_char, c_int, c_void};

#[cfg(not(mock_libane_legacy))]
#[repr(C)]
pub struct AneDevInfo {
    pub abi_major: c_int,
    pub chip_family: u32,
    pub fd: c_int,
}

#[derive(Clone, Copy)]
enum MockLogitsDtype {
    F16,
    F32,
}

struct MockConfig {
    vocab: usize,
    logits_dtype: MockLogitsDtype,
    token_src_bytes: usize,
    pos_src_bytes: usize,
    kv_src_bytes: usize,
    kv_dst_bytes: usize,
    logits_dst_bytes: usize,
    has_pos: bool,
    exec_fail: bool,
    chan_map_fail: bool,
    expected_shift: Option<u32>,
    init_null: bool,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            vocab: 16,
            logits_dtype: MockLogitsDtype::F16,
            token_src_bytes: 4,
            pos_src_bytes: 4,
            kv_src_bytes: 16,
            kv_dst_bytes: 16,
            logits_dst_bytes: 32,
            has_pos: true,
            exec_fail: false,
            chan_map_fail: false,
            expected_shift: None,
            init_null: false,
        }
    }
}

impl MockConfig {
    fn parse(text: &str) -> Self {
        let mut cfg = Self::default();
        let mut custom_logits_bytes = false;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let k = k.trim();
            let v = v.trim();
            match k {
                "vocab" => {
                    if let Ok(n) = v.parse() {
                        cfg.vocab = n;
                    }
                }
                "logits_dtype" => {
                    cfg.logits_dtype = match v {
                        "f32" => MockLogitsDtype::F32,
                        _ => MockLogitsDtype::F16,
                    };
                }
                "token_src_bytes" => {
                    if let Ok(n) = v.parse() {
                        cfg.token_src_bytes = n;
                    }
                }
                "pos_src_bytes" => {
                    if let Ok(n) = v.parse() {
                        cfg.pos_src_bytes = n;
                    }
                }
                "kv_src_bytes" => {
                    if let Ok(n) = v.parse() {
                        cfg.kv_src_bytes = n;
                    }
                }
                "kv_dst_bytes" => {
                    if let Ok(n) = v.parse() {
                        cfg.kv_dst_bytes = n;
                    }
                }
                "logits_dst_bytes" => {
                    if let Ok(n) = v.parse() {
                        cfg.logits_dst_bytes = n;
                        custom_logits_bytes = true;
                    }
                }
                "has_pos" => cfg.has_pos = v != "0" && v != "false",
                "exec_fail" => cfg.exec_fail = v == "1" || v == "true",
                "chan_map_fail" => cfg.chan_map_fail = v == "1" || v == "true",
                "expected_shift" => cfg.expected_shift = v.parse().ok(),
                "init_null" => cfg.init_null = v == "1" || v == "true",
                _ => {}
            }
        }
        if !custom_logits_bytes {
            let elem = match cfg.logits_dtype {
                MockLogitsDtype::F16 => 2,
                MockLogitsDtype::F32 => 4,
            };
            cfg.logits_dst_bytes = cfg.vocab * elem;
        }
        cfg
    }
}

struct MockAneHandle {
    cfg: MockConfig,
    src_token: Vec<u8>,
    src_pos: Vec<u8>,
    src_kv: Vec<u8>,
    dst_logits: Vec<u8>,
    dst_kv: Vec<u8>,
}

impl MockAneHandle {
    fn src_buf(&self, idx: u32) -> Option<&[u8]> {
        match idx {
            0 => Some(&self.src_token),
            1 if self.cfg.has_pos => Some(&self.src_pos),
            2 => Some(&self.src_kv),
            _ => None,
        }
    }

    fn src_buf_mut(&mut self, idx: u32) -> Option<&mut [u8]> {
        match idx {
            0 => Some(&mut self.src_token),
            1 if self.cfg.has_pos => Some(&mut self.src_pos),
            2 => Some(&mut self.src_kv),
            _ => None,
        }
    }

    fn dst_buf(&self, idx: u32) -> Option<&[u8]> {
        match idx {
            0 => Some(&self.dst_logits),
            1 => Some(&self.dst_kv),
            _ => None,
        }
    }

    #[cfg(not(mock_libane_legacy))]
    fn dst_buf_mut(&mut self, idx: u32) -> Option<&mut [u8]> {
        match idx {
            0 => Some(&mut self.dst_logits),
            1 => Some(&mut self.dst_kv),
            _ => None,
        }
    }
}

/// Convert finite positive/zero normal `f32` values (specifically the exact
/// `k / 64.0` and `10.0` logits emitted by this mock) to IEEE 754 binary16.
fn f32_to_f16_bits(val: f32) -> u16 {
    if val == 0.0 {
        return 0;
    }
    let bits = val.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        0
    } else if exp >= 31 {
        (sign << 15) | 0x7c00
    } else {
        (sign << 15) | ((exp as u16) << 10) | ((frac >> 13) as u16)
    }
}

unsafe fn init_impl(path: *const c_char, _dev_id: c_int, tile_shift: Option<u32>) -> *mut c_void {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(path_str) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    let text = fs::read_to_string(path_str).unwrap_or_default();
    let cfg = MockConfig::parse(&text);
    if cfg.init_null {
        return std::ptr::null_mut();
    }
    if let Some(expected) = cfg.expected_shift {
        if tile_shift != Some(expected) {
            return std::ptr::null_mut();
        }
    }
    let handle = Box::new(MockAneHandle {
        src_token: vec![0u8; cfg.token_src_bytes],
        src_pos: vec![0u8; cfg.pos_src_bytes],
        src_kv: vec![0u8; cfg.kv_src_bytes],
        // Fill trailing dst bytes with a non-zero sentinel so tests catch
        // undersized staging buffers immediately.
        dst_logits: vec![0xa5u8; cfg.logits_dst_bytes],
        dst_kv: vec![0u8; cfg.kv_dst_bytes],
        cfg,
    });
    Box::into_raw(handle) as *mut c_void
}

#[cfg(not(mock_libane_legacy))]
#[no_mangle]
pub unsafe extern "C" fn ane_device_info(_dev_id: c_int, info: *mut AneDevInfo) -> c_int {
    if info.is_null() {
        return -22; // -EINVAL
    }
    #[cfg(unix)]
    let fd = {
        use std::os::unix::io::IntoRawFd;
        fs::File::open("/dev/null")
            .map(|f| f.into_raw_fd() as c_int)
            .unwrap_or(-1)
    };
    #[cfg(not(unix))]
    let fd = -1;
    *info = AneDevInfo {
        abi_major: 1,
        chip_family: 0x6040,
        fd,
    };
    0
}

#[no_mangle]
pub unsafe extern "C" fn __ane_init(path: *const c_char, dev_id: c_int) -> *mut c_void {
    init_impl(path, dev_id, None)
}

#[cfg(not(mock_libane_legacy))]
#[no_mangle]
pub unsafe extern "C" fn __ane_init_shift(
    path: *const c_char,
    dev_id: c_int,
    tile_shift: u32,
) -> *mut c_void {
    init_impl(path, dev_id, Some(tile_shift))
}

#[no_mangle]
pub unsafe extern "C" fn __ane_free(nn: *mut c_void) {
    if !nn.is_null() {
        drop(Box::from_raw(nn as *mut MockAneHandle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn __ane_src_size(nn: *mut c_void, idx: u32) -> u64 {
    if nn.is_null() {
        return 0;
    }
    let h = &*(nn as *const MockAneHandle);
    h.src_buf(idx).map(|b| b.len() as u64).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn __ane_dst_size(nn: *mut c_void, idx: u32) -> u64 {
    if nn.is_null() {
        return 0;
    }
    let h = &*(nn as *const MockAneHandle);
    h.dst_buf(idx).map(|b| b.len() as u64).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn __ane_send(nn: *mut c_void, from: *mut c_void, idx: u32) {
    if nn.is_null() || from.is_null() {
        return;
    }
    let h = &mut *(nn as *mut MockAneHandle);
    if let Some(buf) = h.src_buf_mut(idx) {
        std::ptr::copy_nonoverlapping(from as *const u8, buf.as_mut_ptr(), buf.len());
    }
}

#[no_mangle]
pub unsafe extern "C" fn __ane_read(nn: *mut c_void, to: *mut c_void, idx: u32) {
    if nn.is_null() || to.is_null() {
        return;
    }
    let h = &*(nn as *const MockAneHandle);
    if let Some(buf) = h.dst_buf(idx) {
        std::ptr::copy_nonoverlapping(buf.as_ptr(), to as *mut u8, buf.len());
    }
}

#[cfg(not(mock_libane_legacy))]
#[no_mangle]
pub unsafe extern "C" fn ane_chan_map(
    nn: *mut c_void,
    dir: c_int,
    idx: u32,
    out_ptr: *mut *mut c_void,
    out_bytes: *mut u64,
) -> c_int {
    if nn.is_null() || out_ptr.is_null() || out_bytes.is_null() {
        return -22; // -EINVAL
    }
    let h = &mut *(nn as *mut MockAneHandle);
    if h.cfg.chan_map_fail {
        return -95; // -EOPNOTSUPP
    }
    let buf = match dir {
        0 => h.src_buf_mut(idx),
        1 => h.dst_buf_mut(idx),
        _ => return -22,
    };
    let Some(buf) = buf else {
        return -22;
    };
    *out_ptr = buf.as_mut_ptr() as *mut c_void;
    *out_bytes = buf.len() as u64;
    0
}

#[no_mangle]
pub unsafe extern "C" fn ane_exec(nn: *mut c_void) -> c_int {
    if nn.is_null() {
        return -22;
    }
    let h = &mut *(nn as *mut MockAneHandle);
    if h.cfg.exec_fail {
        return -5; // -EIO
    }

    let token = if h.src_token.len() >= 4 {
        u32::from_le_bytes(h.src_token[0..4].try_into().unwrap())
    } else {
        0
    };
    let pos = if h.cfg.has_pos && h.src_pos.len() >= 4 {
        u32::from_le_bytes(h.src_pos[0..4].try_into().unwrap())
    } else {
        0
    };

    let (prev_sum, prev_count) = if h.src_kv.len() >= 16 {
        (
            u64::from_le_bytes(h.src_kv[0..8].try_into().unwrap()),
            u64::from_le_bytes(h.src_kv[8..16].try_into().unwrap()),
        )
    } else {
        (0, 0)
    };

    let new_sum = prev_sum
        .wrapping_add(token as u64)
        .wrapping_add((pos as u64) * 100);
    let new_count = prev_count + 1;

    if h.dst_kv.len() >= 16 {
        h.dst_kv[0..8].copy_from_slice(&new_sum.to_le_bytes());
        h.dst_kv[8..16].copy_from_slice(&new_count.to_le_bytes());
    }

    let vocab = h.cfg.vocab;
    let argmax = ((new_sum + new_count) % vocab as u64) as usize;
    for i in 0..vocab {
        let val = if i == argmax {
            10.0f32
        } else {
            ((new_sum
                .wrapping_mul(17)
                .wrapping_add(new_count.wrapping_mul(7))
                .wrapping_add(i as u64))
                % 64) as f32
                / 64.0
        };
        match h.cfg.logits_dtype {
            MockLogitsDtype::F16 => {
                let at = i * 2;
                if at + 2 <= h.dst_logits.len() {
                    h.dst_logits[at..at + 2].copy_from_slice(&f32_to_f16_bits(val).to_le_bytes());
                }
            }
            MockLogitsDtype::F32 => {
                let at = i * 4;
                if at + 4 <= h.dst_logits.len() {
                    h.dst_logits[at..at + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
    }
    0
}
