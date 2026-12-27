//! End-to-end integration tests for the pure-Rust `joshua-ane-npu` driver:
//! - Exercises `AneSession::open_with_transport` across all four Linux DRM
//!   kernel ABIs (`Abi0`, `Abi1`, `Abi2`, `Abi3` mmap and copy modes) with
//!   `f16` logits, `pos_input_idx`, multi-token prefill, `kv_state_pairs`
//!   propagation, `reset`, and error handling.
//! - Exercises `InProcessBackend` and `ShimBackend` loading
//!   `libjoshua_ane_npu.so` directly on hosts without `/dev/accel/accel*` ANE
//!   hardware (clean `Err`, zero panics, bad manifest rejection).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use half::f16;
use joshua::npu::{InProcessBackend, NpuBackend, ShimBackend};
use joshua_ane_npu::abi0::{ANEP_HEADER_SIZE, ANEP_MAGIC, ANEP_REC_SIZE};
use joshua_ane_npu::abi1::{ANEC_HEADER_SIZE, ANE_BIND_DMA_DISABLED, TILE_COUNT};
use joshua_ane_npu::abi3::ANE_V3_HWX_SUBTYPE_H17;
use joshua_ane_npu::drm::{AneTransport, DeviceInfo, DrmVersionInfo, MappedRegion};
use joshua_ane_npu::uapi::{
    drm_ane_h16_mmap_offset, AneH18ResCallMultiIo, AneH18ResRetainMemReq, AneH18ResRetainReq,
    AneV3GetCaps, DrmAneBoInit, DrmAneExec, DrmAneExecIo, DrmAneH16Buffer, DrmAneH16Exec,
    DrmAneH16Load, DrmAneProgLoad, DrmAneSubmit, DrmAneSubmitSync, DRM_ANE_H16_EXEC_IN_PLACE,
};
use joshua_ane_npu::{AneProgram, AneSession};

const VOCAB: usize = 16;

static NEXT_FD_ID: AtomicI32 = AtomicI32::new(50_000);

fn fresh_fd_id() -> i32 {
    NEXT_FD_ID.fetch_add(1, Ordering::SeqCst)
}

fn temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "joshua-ane-npu-test-{label}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

struct BuiltPlugin {
    plugin_so: PathBuf,
    shim_bin: PathBuf,
}

fn built_plugin() -> &'static BuiltPlugin {
    static PLUGIN: OnceLock<BuiltPlugin> = OnceLock::new();
    PLUGIN.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let workspace_dir = manifest_dir
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let target_dir = std::env::var("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| workspace_dir.join("target"));

        let status = Command::new(env!("CARGO"))
            .current_dir(workspace_dir)
            .args(["build", "-p", "joshua-ane-npu", "--lib"])
            .status()
            .expect("run cargo build for joshua-ane-npu");
        assert!(status.success(), "building joshua-ane-npu cdylib failed");

        let status = Command::new(env!("CARGO"))
            .current_dir(workspace_dir)
            .args(["build", "--bin", "joshua-npu-shim"])
            .status()
            .expect("run cargo build for joshua-npu-shim");
        assert!(status.success(), "building joshua-npu-shim failed");

        let plugin_so = target_dir.join("debug").join("libjoshua_ane_npu.so");
        assert!(plugin_so.exists(), "missing plugin at {plugin_so:?}");

        let shim_bin = target_dir.join("debug").join("joshua-npu-shim");
        assert!(shim_bin.exists(), "missing shim at {shim_bin:?}");

        BuiltPlugin {
            plugin_so,
            shim_bin,
        }
    })
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn rd_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
}

fn rd_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
}

fn expected_logits_from_state(vocab: usize, sum: u64, count: u64) -> Vec<f32> {
    let argmax = ((sum + count) % vocab as u64) as usize;
    (0..vocab)
        .map(|i| {
            if i == argmax {
                10.0
            } else {
                ((sum
                    .wrapping_mul(17)
                    .wrapping_add(count.wrapping_mul(7))
                    .wrapping_add(i as u64))
                    % 64) as f32
                    / 64.0
            }
        })
        .collect()
}

fn expected_logits(vocab: usize, history: &[u32], use_pos: bool) -> Vec<f32> {
    let mut sum = 0u64;
    let mut count = 0u64;
    for (pos, &tok) in history.iter().enumerate() {
        let p = if use_pos { pos as u64 } else { 0 };
        sum = sum.wrapping_add(tok as u64).wrapping_add(p * 100);
        count += 1;
    }
    expected_logits_from_state(vocab, sum, count)
}

fn encode_f16_logits(logits: &[f32], dst: &mut [u8]) {
    for (i, &val) in logits.iter().enumerate() {
        let bytes = f16::from_f32(val).to_le_bytes();
        dst[i * 2..i * 2 + 2].copy_from_slice(&bytes);
    }
}

fn encode_f32_logits(logits: &[f32], dst: &mut [u8]) {
    for (i, &val) in logits.iter().enumerate() {
        dst[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
}

fn write_model_bundle(
    dir: &Path,
    artifact_name: &str,
    bytes: &[u8],
    manifest_json: &str,
) -> PathBuf {
    fs::write(dir.join(artifact_name), bytes).expect("write artifact");
    let model_path = dir.join("model.gguf");
    fs::write(dir.join("model.gguf.anec.json"), manifest_json).expect("write manifest");
    model_path
}

// ── Synthetic container builders for ABI 0, 1, 2, 3 ─────────────────────────

/// ABI 0 (M6 / H18) ANEP pack: 3 inputs (token=4B, pos=4B, kv=16B) and
/// 2 outputs (logits=32B or 64B, kv=16B).
fn build_synthetic_anep(logits_bytes: u64) -> Vec<u8> {
    let secs = [(3u32, 0x100u64)];
    let ios = [
        (0u32, 0u32, 4u64),         // src 0: token
        (1u32, 0u32, 4u64),         // src 1: pos
        (2u32, 0u32, 16u64),        // src 2: kv_in
        (3u32, 1u32, logits_bytes), // dst 0: logits
        (4u32, 1u32, 16u64),        // dst 1: kv_out
    ];
    let total = ANEP_HEADER_SIZE + (secs.len() + ios.len()) * ANEP_REC_SIZE;
    let mut buf = vec![0u8; total];
    put_u32(&mut buf, 0, ANEP_MAGIC);
    put_u32(&mut buf, 8, secs.len() as u32);
    put_u32(&mut buf, 12, ios.len() as u32);
    put_u64(&mut buf, 16, total as u64);
    for (i, &(id, size)) in secs.iter().enumerate() {
        let r = ANEP_HEADER_SIZE + i * ANEP_REC_SIZE;
        put_u32(&mut buf, r, id);
        put_u64(&mut buf, r + 8, size);
    }
    for (i, &(id, dir, size)) in ios.iter().enumerate() {
        let r = ANEP_HEADER_SIZE + (secs.len() + i) * ANEP_REC_SIZE;
        put_u32(&mut buf, r, id);
        put_u32(&mut buf, r + 4, dir);
        put_u64(&mut buf, r + 8, size);
    }
    buf
}

fn encode_h13_reg_record(reg_addr: u32, values: &[u32]) -> Vec<u32> {
    let header = (((values.len() as u32) - 1) << 26) | reg_addr;
    let mut out = Vec::with_capacity(1 + values.len());
    out.push(header);
    out.extend_from_slice(values);
    out
}

fn encode_h13_task(
    hdr0: u32,
    selectors_word8: u32,
    next_info: Option<(usize, usize)>,
    records: &[u32],
) -> Vec<u8> {
    let mut words = vec![0u32; 10 + records.len()];
    words[0] = hdr0;
    if let Some((next_off, next_bytes)) = next_info {
        words[1] = ((next_bytes / 4 - 1) as u32) << 16;
        words[7] = next_off as u32;
    }
    words[8] = selectors_word8;
    words[10..].copy_from_slice(records);
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn pack_h13_selectors(src1: u32, src2: u32, dst: u32) -> u32 {
    (src1 & 0x1f) | ((src2 & 0x1f) << 6) | ((dst & 0x1f) << 12)
}

/// ABI 1 (M1 / H13) `.anec`: 3 inputs (ch 6, 7, 8) and 2 outputs (ch 4, 5).
fn build_synthetic_h13_anec() -> Vec<u8> {
    let mut t2_recs = Vec::new();
    t2_recs.extend(encode_h13_reg_record(0x13800, &[0x0000_00c1]));
    t2_recs.extend(encode_h13_reg_record(0x13814, &[16]));
    t2_recs.extend(encode_h13_reg_record(0x13804, &[ANE_BIND_DMA_DISABLED]));
    t2_recs.extend(encode_h13_reg_record(0x17800, &[0x0400_00c1]));
    t2_recs.extend(encode_h13_reg_record(0x17810, &[16]));
    let task2 = encode_h13_task(0x0200_0001, pack_h13_selectors(8, 3, 5), None, &t2_recs);

    let mut t1_recs = Vec::new();
    t1_recs.extend(encode_h13_reg_record(0x13800, &[0x0000_00c1]));
    t1_recs.extend(encode_h13_reg_record(0x13804, &[0x0000_00c0]));
    t1_recs.extend(encode_h13_reg_record(0x17800, &[0x0400_00c1]));
    t1_recs.extend(encode_h13_reg_record(0x17810, &[32]));
    let t1_len = (10 + t1_recs.len()) * 4;
    let task1 = encode_h13_task(
        0xfa23_1234,
        pack_h13_selectors(6, 7, 4),
        Some((t1_len, task2.len())),
        &t1_recs,
    );

    let mut stream = Vec::with_capacity(task1.len() + task2.len());
    stream.extend_from_slice(&task1);
    stream.extend_from_slice(&task2);

    let mut file = vec![0u8; ANEC_HEADER_SIZE + stream.len()];
    put_u64(&mut file, 0, stream.len() as u64);
    put_u32(&mut file, 8, task1.len() as u32);
    put_u32(&mut file, 12, 2);
    put_u64(&mut file, 16, stream.len() as u64);
    put_u64(&mut file, 24, 0);
    put_u32(&mut file, 32, 3); // src_count
    put_u32(&mut file, 36, 2); // dst_count
    let mut tiles = [0u32; TILE_COUNT];
    tiles[0] = 1;
    tiles[4] = 1; // dst 0: logits
    tiles[5] = 1; // dst 1: kv_out
    tiles[6] = 1; // src 0: token
    tiles[7] = 1; // src 1: pos
    tiles[8] = 1; // src 2: kv_in
    for (i, &t) in tiles.iter().enumerate() {
        put_u32(&mut file, 40 + i * 4, t);
    }
    file[ANEC_HEADER_SIZE..].copy_from_slice(&stream);
    file
}

/// ABI 2 (M2 / H14) `.anec`: 3 inputs (ch 5, 6, 7) and 1 output (ch 4).
fn build_synthetic_h14_anec() -> Vec<u8> {
    let bar_ref = |slot: u32, addr: u32| 0x2000_0000 | (slot << 23) | ((addr / 4) & 0x7fff);
    let mut words = vec![0u32; 8];
    for &(slot, addr) in &[
        (5u32, 0x1110u32), // src 0 (TD_SRC_A, rank 0 -> ch5)
        (6u32, 0x1110u32), // src 1 (TD_SRC_A, rank 1 -> ch6)
        (7u32, 0x1128u32), // src 2 (TD_SRC_B -> ch7)
        (4u32, 0x1508u32), // dst 0 (TD_DST -> ch4)
    ] {
        words.push(bar_ref(slot, addr));
        words.push(0);
    }
    let word_count = words.len() as u32;
    words[0] = word_count << 16;
    let task_bytes_aligned = (words.len() * 4 + 15) & !15;
    let mut stream = vec![0u8; 16 + task_bytes_aligned];
    for (i, w) in words.into_iter().enumerate() {
        put_u32(&mut stream, 16 + i * 4, w);
    }

    let tsk_size = stream.len();
    let const_off = (tsk_size + 63) & !63;
    let kernel = [0xab_u8; 0x80];
    let payload_len = const_off + kernel.len();

    let mut file = vec![0u8; ANEC_HEADER_SIZE + payload_len];
    put_u64(&mut file, 0x00, payload_len as u64);
    put_u32(&mut file, 0x08, word_count * 4);
    put_u32(&mut file, 0x0c, 1);
    put_u64(&mut file, 0x10, tsk_size as u64);
    put_u64(&mut file, 0x18, kernel.len() as u64);
    put_u32(&mut file, 0x20, 3); // input_count = 3
    put_u32(&mut file, 0x24, 1); // H14 header version = 1
    for &(ch, count) in &[(4usize, 1u32), (5, 1), (6, 1), (7, 1)] {
        put_u32(&mut file, 0x28 + ch * 4, count);
    }
    file[ANEC_HEADER_SIZE..ANEC_HEADER_SIZE + tsk_size].copy_from_slice(&stream);
    file[ANEC_HEADER_SIZE + const_off..ANEC_HEADER_SIZE + const_off + kernel.len()]
        .copy_from_slice(&kernel);
    file
}

fn build_hwx_segment_cmd(
    segname: &str,
    vmsize: u64,
    prot: u32,
    sections: &[(&str, u64, u64, u32)],
) -> Vec<u8> {
    let len = 72 + sections.len() * 80;
    let mut cmd = vec![0u8; len];
    put_u32(&mut cmd, 0, 0x19); // LC_SEGMENT_64
    put_u32(&mut cmd, 4, len as u32);
    cmd[8..8 + segname.len()].copy_from_slice(segname.as_bytes());
    put_u64(&mut cmd, 32, vmsize);
    put_u32(&mut cmd, 60, prot);
    put_u32(&mut cmd, 64, sections.len() as u32);
    for (i, &(sname, addr, size, offset)) in sections.iter().enumerate() {
        let at = 72 + i * 80;
        cmd[at..at + sname.len()].copy_from_slice(sname.as_bytes());
        put_u64(&mut cmd, at + 32, addr);
        put_u64(&mut cmd, at + 40, size);
        put_u32(&mut cmd, at + 48, offset);
    }
    cmd
}

/// ABI 3 (M5 / H17) HWX: 3 inputs (64B each) and 1 output (64B: 32B logits + 32B KV state).
fn build_synthetic_h17_hwx() -> Vec<u8> {
    let mut stream = vec![0u8; 16];
    put_u32(&mut stream, 0, 1); // prologue
    let bar_rec = |slot: u32| (1u32 << 29) | (slot << 23) | (0x4500u32 / 4);
    let mut words = vec![0u32; 9]; // H17 uses 9-word header
    for slot in 0..4u32 {
        words.push(bar_rec(slot));
        words.push(0);
    }
    words[0] = (words.len() as u32) << 16;
    for w in words {
        stream.extend_from_slice(&w.to_le_bytes());
    }

    let desc_len = 0x890usize;
    let mut desc = vec![0u8; desc_len];
    put_u32(&mut desc, 0, 4); // LC_PROG_DESC
    put_u32(&mut desc, 4, desc_len as u32);
    put_u32(&mut desc, 8, 4);
    put_u64(&mut desc, 0x10, 0x1000_0000);
    put_u64(&mut desc, 0x20, 0x2000_0000);
    put_u64(&mut desc, 0x30, 0x3000_0000);
    put_u64(&mut desc, 0x40, 0x4000_0000);

    let in0 = build_hwx_segment_cmd("__FVMLIB", 64, 1, &[("__in0", 0x1000_0000, 64, 0)]);
    let in1 = build_hwx_segment_cmd("__FVMLIB", 64, 1, &[("__in1", 0x2000_0000, 64, 0)]);
    let in2 = build_hwx_segment_cmd("__FVMLIB", 64, 1, &[("__in2", 0x3000_0000, 64, 0)]);
    let out0 = build_hwx_segment_cmd("__FVMLIB", 64, 2, &[("__out0", 0x4000_0000, 64, 0)]);
    let text_placeholder = build_hwx_segment_cmd(
        "__TEXT",
        stream.len() as u64,
        1,
        &[("__text", 0, stream.len() as u64, 0)],
    );
    let cmds = vec![in0, in1, in2, out0, text_placeholder, desc];
    let sizeofcmds: usize = cmds.iter().map(Vec::len).sum();
    let text_off = (32 + sizeofcmds) as u32;

    let mut hwx = vec![0u8; 32 + sizeofcmds + stream.len()];
    put_u32(&mut hwx, 0, 0xbeefface);
    put_u32(&mut hwx, 4, 0x80);
    put_u32(&mut hwx, 8, ANE_V3_HWX_SUBTYPE_H17);
    put_u32(&mut hwx, 16, cmds.len() as u32);
    put_u32(&mut hwx, 20, sizeofcmds as u32);

    let mut pos = 32usize;
    for (i, cmd) in cmds.iter().enumerate() {
        hwx[pos..pos + cmd.len()].copy_from_slice(cmd);
        if i == 4 {
            // Patch __text section file offset.
            put_u32(&mut hwx, pos + 72 + 48, text_off);
        }
        pos += cmd.len();
    }
    hwx[pos..].copy_from_slice(&stream);
    hwx
}

// ── Unified MockDrmTransport covering ABI 0, 1, 2, 3 ────────────────────────

#[derive(Default)]
struct MockState {
    next_handle: u32,
    next_offset: u64,
    next_prog_id: u32,
    next_proc_id: u32,
    next_h18_handle: u64,
    next_file_id: u64,
    h18_calls: usize,
    h18_freed: Vec<u64>,
    abi1_submits: Vec<DrmAneSubmit>,
    abi2_bo_sizes: Vec<u64>,
    abi2_execs: usize,
    abi2_releases: Vec<u32>,
    abi3_loads: usize,
    abi3_mmap_calls: Vec<(u64, usize, bool)>,
    abi3_exec_flags: Vec<u32>,
    bo_frees: Vec<u32>,
    use_pos: bool,
    f32_logits: bool,
    exec_err: Option<String>,
    backing_dir: Option<PathBuf>,
    bo_files: BTreeMap<u32, File>,
    offset_to_handle: BTreeMap<u64, u32>,
    abi3_surface_files: Vec<File>,
    abi3_surfaces: Vec<(u64, u32)>,
    allocated_handles: BTreeMap<u32, u64>,
}

impl MockState {
    fn create_backing_file(&mut self, size: u64) -> Result<File, String> {
        let dir = self
            .backing_dir
            .as_ref()
            .ok_or_else(|| "MockState missing backing_dir for MAP_SHARED backing".to_string())?;
        let id = self.next_file_id;
        self.next_file_id += 1;
        let path = dir.join(format!("bo-{id}.bin"));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| format!("create backing file {path:?}: {e}"))?;
        file.set_len(size)
            .map_err(|e| format!("size backing file {path:?} to {size}: {e}"))?;
        Ok(file)
    }
}

fn read_u32_at(file: &File, off: u64) -> Result<u32, String> {
    let mut buf = [0u8; 4];
    file.read_exact_at(&mut buf, off)
        .map_err(|e| format!("read_exact_at u32@{off}: {e}"))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64_at(file: &File, off: u64) -> Result<u64, String> {
    let mut buf = [0u8; 8];
    file.read_exact_at(&mut buf, off)
        .map_err(|e| format!("read_exact_at u64@{off}: {e}"))?;
    Ok(u64::from_le_bytes(buf))
}

fn step_shared_files(
    token_file: &File,
    pos_file: &File,
    kv_in_file: &File,
    kv_in_off: u64,
    logits_file: &File,
    kv_out_file: &File,
    kv_out_off: u64,
    use_pos: bool,
    f32_logits: bool,
) -> Result<(), String> {
    let token = read_u32_at(token_file, 0)?;
    let pos = if use_pos {
        read_u32_at(pos_file, 0)?
    } else {
        0
    };
    let sum = read_u64_at(kv_in_file, kv_in_off)?
        .wrapping_add(token as u64)
        .wrapping_add((pos as u64) * 100);
    let count = read_u64_at(kv_in_file, kv_in_off + 8)? + 1;
    let logits = expected_logits_from_state(VOCAB, sum, count);
    if f32_logits {
        let mut raw = vec![0u8; VOCAB * 4];
        encode_f32_logits(&logits, &mut raw);
        logits_file
            .write_all_at(&raw, 0)
            .map_err(|e| format!("write f32 logits: {e}"))?;
    } else {
        let mut raw = vec![0u8; VOCAB * 2];
        encode_f16_logits(&logits, &mut raw);
        logits_file
            .write_all_at(&raw, 0)
            .map_err(|e| format!("write f16 logits: {e}"))?;
    }
    let mut kv = [0u8; 16];
    put_u64(&mut kv, 0, sum);
    put_u64(&mut kv, 8, count);
    kv_out_file
        .write_all_at(&kv, kv_out_off)
        .map_err(|e| format!("write kv state: {e}"))
}

struct MockDrmTransport {
    fd_id: i32,
    abi_major: i32,
    abi_minor: i32,
    state: Arc<Mutex<MockState>>,
}

impl MockDrmTransport {
    fn new(abi_major: i32, abi_minor: i32, state: Arc<Mutex<MockState>>) -> Self {
        Self {
            fd_id: fresh_fd_id(),
            abi_major,
            abi_minor,
            state,
        }
    }
}

impl AneTransport for MockDrmTransport {
    fn version(&self) -> Result<DrmVersionInfo, String> {
        Ok(DrmVersionInfo {
            major: self.abi_major,
            minor: self.abi_minor,
            patchlevel: 0,
            name: match self.abi_major {
                0 => "ane_h18",
                2 => "ane_t6021",
                _ => "ane",
            }
            .into(),
        })
    }

    fn get_caps(&self) -> Result<AneV3GetCaps, String> {
        Ok(AneV3GetCaps {
            size: std::mem::size_of::<AneV3GetCaps>() as u32,
            ..Default::default()
        })
    }

    fn bo_init(&self, size: u64) -> Result<DrmAneBoInit, String> {
        let mut st = self.state.lock().unwrap();
        st.next_handle += 1;
        let handle = st.next_handle;
        let offset = st.next_offset;
        st.next_offset += (size + 0xfff) & !0xfff;
        let file = st.create_backing_file(size)?;
        st.bo_files.insert(handle, file);
        st.offset_to_handle.insert(offset, handle);
        st.allocated_handles.insert(handle, size);
        if self.abi_major == 2 {
            st.abi2_bo_sizes.push(size);
        }
        Ok(DrmAneBoInit {
            handle,
            pad: 0,
            size,
            offset,
        })
    }

    fn bo_free(&self, handle: u32) -> Result<(), String> {
        self.state.lock().unwrap().bo_frees.push(handle);
        Ok(())
    }

    fn submit(&self, req: &mut DrmAneSubmit) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.exec_err.clone() {
            return Err(err);
        }
        // Synthetic H13 channel binding: dst=[4(logits), 5(kv_out)], src=[6(tok), 7(pos), 8(kv_in)].
        let tok_file = st
            .bo_files
            .get(&req.handles[6])
            .ok_or("missing H13 src 0 BO")?;
        let pos_file = st
            .bo_files
            .get(&req.handles[7])
            .ok_or("missing H13 src 1 BO")?;
        let kv_in_file = st
            .bo_files
            .get(&req.handles[8])
            .ok_or("missing H13 src 2 BO")?;
        let logits_file = st
            .bo_files
            .get(&req.handles[4])
            .ok_or("missing H13 dst 0 BO")?;
        let kv_out_file = st
            .bo_files
            .get(&req.handles[5])
            .ok_or("missing H13 dst 1 BO")?;
        step_shared_files(
            tok_file,
            pos_file,
            kv_in_file,
            0,
            logits_file,
            kv_out_file,
            0,
            st.use_pos,
            st.f32_logits,
        )?;
        st.abi1_submits.push(*req);
        Ok(())
    }

    fn submit_sync(&self, _req: &mut DrmAneSubmitSync) -> Result<(), String> {
        unimplemented!()
    }

    unsafe fn prog_load(&self, req: &mut DrmAneProgLoad) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        st.next_prog_id += 1;
        req.prog_id_out = st.next_prog_id;
        Ok(())
    }

    fn proc_create(&self, _prog_id: u32) -> Result<u32, String> {
        let mut st = self.state.lock().unwrap();
        st.next_proc_id += 1;
        Ok(st.next_proc_id)
    }

    unsafe fn exec_m2(&self, req: &mut DrmAneExec) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.exec_err.clone() {
            return Err(err);
        }
        let ios = std::slice::from_raw_parts(req.io_ptr as *const DrmAneExecIo, req.count as usize);
        let bo_for = |buf_id: u32| -> Result<&File, String> {
            let io = ios
                .iter()
                .find(|entry| entry.buffer_id == buf_id)
                .ok_or_else(|| format!("missing H14 IO buffer_id {buf_id}"))?;
            st.bo_files
                .get(&io.bo_handle)
                .ok_or_else(|| format!("missing H14 BO handle {}", io.bo_handle))
        };
        // Synthetic H14 channel contract: inputs 5(tok), 6(pos), 7(kv_in), output 4(logits + kv@32).
        step_shared_files(
            bo_for(5)?,
            bo_for(6)?,
            bo_for(7)?,
            32,
            bo_for(4)?,
            bo_for(4)?,
            32,
            st.use_pos,
            st.f32_logits,
        )?;
        st.abi2_execs += 1;
        Ok(())
    }

    unsafe fn prog_lookup(&self, _digest: &[u8; 32]) -> Result<Option<u32>, String> {
        Ok(None)
    }

    fn prog_release(&self, prog_id: u32) -> Result<bool, String> {
        self.state.lock().unwrap().abi2_releases.push(prog_id);
        Ok(false)
    }

    unsafe fn h16_load(&self, req: &mut DrmAneH16Load) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        st.abi3_loads += 1;
        req.surface_count = st.abi3_surfaces.len() as u32;
        st.abi3_surface_files.clear();
        let surfaces = st.abi3_surfaces.clone();
        for (i, &(sz, dir)) in surfaces.iter().enumerate() {
            req.surface_size[i] = sz;
            req.surface_direction[i] = dir;
            if self.abi_minor >= 1 {
                let file = st.create_backing_file(sz)?;
                st.abi3_surface_files.push(file);
            }
        }
        Ok(())
    }

    unsafe fn h16_exec(&self, req: &DrmAneH16Exec) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.exec_err.clone() {
            return Err(err);
        }
        st.abi3_exec_flags.push(req.flags);
        if (req.flags & DRM_ANE_H16_EXEC_IN_PLACE) != 0 {
            if st.abi3_surface_files.len() < 4 {
                return Err("missing ABI 3 in-place shared surface files".into());
            }
            step_shared_files(
                &st.abi3_surface_files[0],
                &st.abi3_surface_files[1],
                &st.abi3_surface_files[2],
                32,
                &st.abi3_surface_files[3],
                &st.abi3_surface_files[3],
                32,
                st.use_pos,
                st.f32_logits,
            )?;
        } else {
            let bufs = std::slice::from_raw_parts(
                req.buffers_ptr as *const DrmAneH16Buffer,
                req.count as usize,
            );
            let src0 = std::slice::from_raw_parts(bufs[0].ptr as *const u8, bufs[0].size as usize);
            let src1 = std::slice::from_raw_parts(bufs[1].ptr as *const u8, bufs[1].size as usize);
            let src2 = std::slice::from_raw_parts(bufs[2].ptr as *const u8, bufs[2].size as usize);
            let token = rd_u32(src0, 0);
            let pos = if st.use_pos { rd_u32(src1, 0) } else { 0 };
            let sum = rd_u64(src2, 32)
                .wrapping_add(token as u64)
                .wrapping_add((pos as u64) * 100);
            let count = rd_u64(src2, 40) + 1;
            let dst0 =
                std::slice::from_raw_parts_mut(bufs[3].ptr as *mut u8, bufs[3].size as usize);
            let logits = expected_logits_from_state(VOCAB, sum, count);
            if st.f32_logits {
                encode_f32_logits(&logits, dst0);
            } else {
                encode_f16_logits(&logits, dst0);
            }
            put_u64(dst0, 32, sum);
            put_u64(dst0, 40, count);
        }
        Ok(())
    }

    fn h18_retain(&self, _req: &mut AneH18ResRetainReq) -> Result<(), String> {
        Err("not staged in /lib/firmware (os error 2)".into())
    }

    unsafe fn h18_retain_mem(&self, req: &mut AneH18ResRetainMemReq) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        st.next_h18_handle += 1;
        req.handle = st.next_h18_handle;
        Ok(())
    }

    unsafe fn h18_call_multi_io(&self, req: &mut AneH18ResCallMultiIo) -> Result<(), String> {
        let mut st = self.state.lock().unwrap();
        if let Some(err) = st.exec_err.clone() {
            return Err(err);
        }
        st.h18_calls += 1;
        let in0 =
            std::slice::from_raw_parts(req.inputs[0].ptr as *const u8, req.inputs[0].len as usize);
        let in1 =
            std::slice::from_raw_parts(req.inputs[1].ptr as *const u8, req.inputs[1].len as usize);
        let in2 =
            std::slice::from_raw_parts(req.inputs[2].ptr as *const u8, req.inputs[2].len as usize);
        let token = rd_u32(in0, 0);
        let pos = if st.use_pos { rd_u32(in1, 0) } else { 0 };
        let sum = rd_u64(in2, 0)
            .wrapping_add(token as u64)
            .wrapping_add((pos as u64) * 100);
        let count = rd_u64(in2, 8) + 1;

        let out0 = std::slice::from_raw_parts_mut(
            req.outputs[0].ptr as *mut u8,
            req.outputs[0].len as usize,
        );
        let out1 = std::slice::from_raw_parts_mut(
            req.outputs[1].ptr as *mut u8,
            req.outputs[1].len as usize,
        );
        let logits = expected_logits_from_state(VOCAB, sum, count);
        if st.f32_logits {
            encode_f32_logits(&logits, out0);
        } else {
            encode_f16_logits(&logits, out0);
        }
        put_u64(out1, 0, sum);
        put_u64(out1, 8, count);
        Ok(())
    }

    fn h18_free(&self, handle: u64) -> Result<(), String> {
        self.state.lock().unwrap().h18_freed.push(handle);
        Ok(())
    }

    fn mmap_region(&self, offset: u64, len: usize, writable: bool) -> Result<MappedRegion, String> {
        let mut st = self.state.lock().unwrap();
        if self.abi_major == 3 {
            st.abi3_mmap_calls.push((offset, len, writable));
            let idx = st
                .abi3_surface_files
                .iter()
                .enumerate()
                .find(|(i, _)| drm_ane_h16_mmap_offset(*i as u32) == offset)
                .map(|(i, _)| i)
                .ok_or_else(|| format!("unknown ABI 3 mmap offset {offset:#x}"))?;
            // SAFETY: `abi3_surface_files[idx]` is an exclusive test-owned
            // backing file sized for the surface and never truncated or
            // externally aliased while mapped.
            return unsafe {
                MappedRegion::mmap_fd(st.abi3_surface_files[idx].as_fd(), 0, len, writable)
            };
        }
        let handle = st
            .offset_to_handle
            .get(&offset)
            .copied()
            .ok_or_else(|| format!("unknown BO mmap offset {offset:#x}"))?;
        let file = st
            .bo_files
            .get(&handle)
            .ok_or_else(|| format!("missing backing file for BO handle {handle}"))?;
        // SAFETY: `file` is an exclusive test-owned BO backing file sized for
        // `len` and never truncated or externally aliased while mapped.
        unsafe { MappedRegion::mmap_fd(file.as_fd(), 0, len, writable) }
    }

    fn raw_fd_id(&self) -> i32 {
        self.fd_id
    }
}

fn run_stateful_sequence(session: &mut AneSession, use_pos: bool, label: &str) {
    assert_eq!(session.vocab_size(), VOCAB, "{label}: vocab size mismatch");
    let mut out = vec![0.0f32; VOCAB];

    // Multi-token prefill.
    let prefill = [2u32, 5, 3];
    session
        .forward(&prefill, 0, &mut out)
        .unwrap_or_else(|e| panic!("{label}: prefill failed: {e}"));
    assert_eq!(
        out,
        expected_logits(VOCAB, &prefill, use_pos),
        "{label}: prefill logits"
    );

    // Sequential decode with KV-state propagation.
    let mut history = prefill.to_vec();
    for &tok in &[7u32, 4, 11] {
        let pos = history.len() as u32;
        history.push(tok);
        session
            .forward(&[tok], pos, &mut out)
            .unwrap_or_else(|e| panic!("{label}: decode at pos {pos} failed: {e}"));
        assert_eq!(
            out,
            expected_logits(VOCAB, &history, use_pos),
            "{label}: decode logits at pos {pos}"
        );
    }

    // Reset zeroes KV state and cur_pos.
    session
        .reset()
        .unwrap_or_else(|e| panic!("{label}: reset failed: {e}"));
    session
        .forward(&prefill, 0, &mut out)
        .unwrap_or_else(|e| panic!("{label}: prefill after reset failed: {e}"));
    assert_eq!(
        out,
        expected_logits(VOCAB, &prefill, use_pos),
        "{label}: logits after reset must match fresh session"
    );
}

#[test]
fn ane_session_all_four_abis_end_to_end() {
    let dir = temp_dir("all-abis");

    // 1. ABI 0 (M6 / H18 ANEP resident-call): full stateful KV + pos + f16 logits + reset.
    let abi0_dir = dir.join("abi0");
    fs::create_dir_all(&abi0_dir).unwrap();
    let abi0_manifest = r#"{
        "version": 1,
        "anec_path": "model.anep",
        "dev_id": 0,
        "vocab_size": 16,
        "max_ctx": 32,
        "token_input_idx": 0,
        "token_dtype": "u32",
        "pos_input_idx": 1,
        "pos_dtype": "u32",
        "logits_output_idx": 0,
        "logits_dtype": "f16",
        "kv_state_pairs": [
            { "src_idx": 2, "dst_idx": 1 }
        ]
    }"#;
    let abi0_model = write_model_bundle(
        &abi0_dir,
        "model.anep",
        &build_synthetic_anep(32),
        abi0_manifest,
    );
    let abi0_state = Arc::new(Mutex::new(MockState {
        use_pos: true,
        ..Default::default()
    }));
    let mut abi0_session = AneSession::open_with_transport(
        &abi0_model,
        32,
        Box::new(MockDrmTransport::new(0, 0, Arc::clone(&abi0_state))),
        DeviceInfo {
            abi_major: 0,
            abi_minor: 0,
            chip_family: 0,
            node_index: 0,
        },
    )
    .expect("ABI 0 session open");
    assert!(matches!(abi0_session.program(), AneProgram::Abi0(_)));
    run_stateful_sequence(&mut abi0_session, true, "abi0-f16-pos-kv");
    drop(abi0_session);
    {
        let st = abi0_state.lock().unwrap();
        assert_eq!(st.h18_calls, 9, "3 prefill + 3 decode + 3 post-reset");
        assert_eq!(st.h18_freed, vec![1]);
    }

    // 2. ABI 1 (M1 / H13 .anec): full dynamic stateful f16 logits + pos + prefill + kv + reset.
    let abi1_dir = dir.join("abi1");
    fs::create_dir_all(&abi1_dir).unwrap();
    let abi1_bo_dir = abi1_dir.join("bos");
    fs::create_dir_all(&abi1_bo_dir).unwrap();
    let abi1_manifest = r#"{
        "version": 1,
        "anec_path": "model.anec",
        "dev_id": 0,
        "tile_shift": 14,
        "vocab_size": 16,
        "max_ctx": 32,
        "token_input_idx": 0,
        "token_dtype": "u32",
        "pos_input_idx": 1,
        "pos_dtype": "u32",
        "logits_output_idx": 0,
        "logits_dtype": "f16",
        "kv_state_pairs": [
            { "src_idx": 2, "dst_idx": 1 }
        ]
    }"#;
    let abi1_model = write_model_bundle(
        &abi1_dir,
        "model.anec",
        &build_synthetic_h13_anec(),
        abi1_manifest,
    );
    let abi1_state = Arc::new(Mutex::new(MockState {
        use_pos: true,
        backing_dir: Some(abi1_bo_dir),
        ..Default::default()
    }));
    let mut abi1_session = AneSession::open_with_transport(
        &abi1_model,
        32,
        Box::new(MockDrmTransport::new(1, 0, Arc::clone(&abi1_state))),
        DeviceInfo {
            abi_major: 1,
            abi_minor: 0,
            chip_family: 13,
            node_index: 0,
        },
    )
    .expect("ABI 1 session open");
    assert!(matches!(abi1_session.program(), AneProgram::Abi1(_)));
    run_stateful_sequence(&mut abi1_session, true, "abi1-f16-pos-kv");
    drop(abi1_session);
    {
        let st = abi1_state.lock().unwrap();
        assert_eq!(st.abi1_submits.len(), 9);
        assert_eq!(st.bo_frees.len(), st.allocated_handles.len());
    }

    // 3. ABI 2 (M2 / H14 .anec): guard-page BO sizing + full dynamic stateful f16 logits + pos + prefill + kv + reset.
    let abi2_dir = dir.join("abi2");
    fs::create_dir_all(&abi2_dir).unwrap();
    let abi2_bo_dir = abi2_dir.join("bos");
    fs::create_dir_all(&abi2_bo_dir).unwrap();
    let abi2_manifest = r#"{
        "version": 1,
        "anec_path": "model.anec",
        "dev_id": 0,
        "vocab_size": 16,
        "max_ctx": 32,
        "token_input_idx": 0,
        "token_dtype": "u32",
        "pos_input_idx": 1,
        "pos_dtype": "u32",
        "logits_output_idx": 0,
        "logits_dtype": "f16",
        "kv_state_pairs": [
            { "src_idx": 2, "dst_idx": 0 }
        ]
    }"#;
    let abi2_model = write_model_bundle(
        &abi2_dir,
        "model.anec",
        &build_synthetic_h14_anec(),
        abi2_manifest,
    );
    let abi2_state = Arc::new(Mutex::new(MockState {
        use_pos: true,
        backing_dir: Some(abi2_bo_dir),
        ..Default::default()
    }));
    let mut abi2_session = AneSession::open_with_transport(
        &abi2_model,
        32,
        Box::new(MockDrmTransport::new(2, 0, Arc::clone(&abi2_state))),
        DeviceInfo {
            abi_major: 2,
            abi_minor: 0,
            chip_family: 14,
            node_index: 0,
        },
    )
    .expect("ABI 2 session open");
    assert!(matches!(abi2_session.program(), AneProgram::Abi2(_)));
    run_stateful_sequence(&mut abi2_session, true, "abi2-f16-pos-kv");
    drop(abi2_session);
    {
        let st = abi2_state.lock().unwrap();
        assert_eq!(st.abi2_execs, 9);
        assert_eq!(st.abi2_releases, vec![1]);
        assert_eq!(st.bo_frees.len(), st.abi2_bo_sizes.len());
        // Last 4 BOs are the IO channels (16 KiB logical + 16 KiB DART guard page).
        let io_sizes = &st.abi2_bo_sizes[st.abi2_bo_sizes.len() - 4..];
        assert_eq!(io_sizes, &[0x8000, 0x8000, 0x8000, 0x8000]);
    }

    // 4a. ABI 3 (M5 / H17 HWX) mmap in-place mode (abi_minor = 1): full dynamic stateful f16 + pos + kv + reset.
    let abi3_dir = dir.join("abi3");
    fs::create_dir_all(&abi3_dir).unwrap();
    let abi3_bo_dir = abi3_dir.join("surfaces");
    fs::create_dir_all(&abi3_bo_dir).unwrap();
    let abi3_manifest = r#"{
        "version": 1,
        "anec_path": "model.hwx",
        "dev_id": 0,
        "vocab_size": 16,
        "max_ctx": 32,
        "token_input_idx": 0,
        "token_dtype": "u32",
        "pos_input_idx": 1,
        "pos_dtype": "u32",
        "logits_output_idx": 0,
        "logits_dtype": "f16",
        "kv_state_pairs": [
            { "src_idx": 2, "dst_idx": 0 }
        ]
    }"#;
    let abi3_model = write_model_bundle(
        &abi3_dir,
        "model.hwx",
        &build_synthetic_h17_hwx(),
        abi3_manifest,
    );
    let abi3_mmap_state = Arc::new(Mutex::new(MockState {
        abi3_surfaces: vec![(64, 1), (64, 1), (64, 1), (64, 2)],
        use_pos: true,
        backing_dir: Some(abi3_bo_dir),
        ..Default::default()
    }));
    let mut abi3_mmap = AneSession::open_with_transport(
        &abi3_model,
        32,
        Box::new(MockDrmTransport::new(3, 1, Arc::clone(&abi3_mmap_state))),
        DeviceInfo {
            abi_major: 3,
            abi_minor: 1,
            chip_family: 17,
            node_index: 0,
        },
    )
    .expect("ABI 3 mmap session open");
    assert!(matches!(
        abi3_mmap.program(),
        AneProgram::Abi3(p) if p.is_in_place()
    ));
    run_stateful_sequence(&mut abi3_mmap, true, "abi3-mmap-f16-pos-kv");
    {
        let st = abi3_mmap_state.lock().unwrap();
        assert_eq!(st.abi3_mmap_calls.len(), 4);
        assert_eq!(st.abi3_exec_flags.len(), 9);
        assert!(st
            .abi3_exec_flags
            .iter()
            .all(|&f| f == DRM_ANE_H16_EXEC_IN_PLACE));
    }

    // 4b. ABI 3 (M5 / H17 HWX) copy mode (abi_minor = 0): full stateful KV + pos + f16 + reset.
    let abi3_copy_state = Arc::new(Mutex::new(MockState {
        abi3_surfaces: vec![(64, 1), (64, 1), (64, 1), (64, 2)],
        use_pos: true,
        ..Default::default()
    }));
    let mut abi3_copy = AneSession::open_with_transport(
        &abi3_model,
        32,
        Box::new(MockDrmTransport::new(3, 0, Arc::clone(&abi3_copy_state))),
        DeviceInfo {
            abi_major: 3,
            abi_minor: 0,
            chip_family: 17,
            node_index: 0,
        },
    )
    .expect("ABI 3 copy session open");
    assert!(matches!(
        abi3_copy.program(),
        AneProgram::Abi3(p) if !p.is_in_place()
    ));
    run_stateful_sequence(&mut abi3_copy, true, "abi3-copy-f16-pos-kv");
    {
        let st = abi3_copy_state.lock().unwrap();
        assert!(st.abi3_mmap_calls.is_empty());
        assert_eq!(st.abi3_exec_flags.len(), 9);
        assert!(st.abi3_exec_flags.iter().all(|&f| f == 0));
    }

    // 5. Unsupported ABI major fails cleanly.
    let bad_abi = AneSession::open_with_transport(
        &abi0_model,
        32,
        Box::new(MockDrmTransport::new(
            4,
            0,
            Arc::new(Mutex::new(MockState::default())),
        )),
        DeviceInfo {
            abi_major: 4,
            abi_minor: 0,
            chip_family: 99,
            node_index: 0,
        },
    );
    assert!(bad_abi.is_err(), "unsupported ABI major must return Err");

    // 6. Direct .anec.json path, f32 logits, pos_input_idx=null, exec error, and bad pos.
    let direct_dir = dir.join("direct");
    fs::create_dir_all(&direct_dir).unwrap();
    fs::write(direct_dir.join("model.anep"), build_synthetic_anep(64)).unwrap();
    let direct_manifest = direct_dir.join("custom.anec.json");
    fs::write(
        &direct_manifest,
        r#"{
            "version": 1,
            "anec_path": "model.anep",
            "dev_id": 0,
            "vocab_size": 16,
            "max_ctx": 8,
            "token_input_idx": 0,
            "token_dtype": "u32",
            "pos_input_idx": null,
            "logits_output_idx": 0,
            "logits_dtype": "f32",
            "kv_state_pairs": [
                { "src_idx": 2, "dst_idx": 1 }
            ]
        }"#,
    )
    .unwrap();
    let direct_state = Arc::new(Mutex::new(MockState {
        use_pos: false,
        f32_logits: true,
        ..Default::default()
    }));
    let mut direct_session = AneSession::open_with_transport(
        &direct_manifest,
        16,
        Box::new(MockDrmTransport::new(0, 0, Arc::clone(&direct_state))),
        DeviceInfo::default(),
    )
    .expect("direct f32 nopos session open");
    run_stateful_sequence(&mut direct_session, false, "abi0-direct-f32-nopos");

    let mut out = vec![0.0f32; VOCAB];
    direct_session.reset().unwrap();
    assert!(direct_session.forward(&[1], 1, &mut out).is_err());
    assert!(direct_session.forward(&[1, 2], 0, &mut out).is_ok());
    assert!(direct_session.forward(&[3], 5, &mut out).is_err());
    assert!(direct_session
        .forward(&[3, 4, 5, 6, 7, 8, 9], 2, &mut out)
        .is_err());
    direct_state.lock().unwrap().exec_err = Some("injected exec failure".into());
    assert!(direct_session.forward(&[3], 2, &mut out).is_err());

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn in_process_and_shim_clean_errors_without_ane_hardware() {
    let fx = built_plugin();
    let dir = temp_dir("no-hw");

    let inproc = InProcessBackend::load(&fx.plugin_so).expect("load pure-Rust plugin in-process");
    let shim = ShimBackend::new(&fx.shim_bin, &fx.plugin_so)
        .init_timeout(Duration::from_secs(30))
        .forward_timeout(Duration::from_secs(30));

    let valid_manifest = r#"{
        "version": 1,
        "anec_path": "model.hwx",
        "dev_id": 0,
        "vocab_size": 16,
        "max_ctx": 32,
        "token_input_idx": 0,
        "token_dtype": "u32",
        "pos_input_idx": 1,
        "pos_dtype": "u32",
        "logits_output_idx": 0,
        "logits_dtype": "f16",
        "kv_state_pairs": []
    }"#;
    let model = write_model_bundle(
        &dir,
        "model.hwx",
        &build_synthetic_h17_hwx(),
        valid_manifest,
    );

    // On Kleya (no /dev/accel/accel* ANE node), init returns a clean Err with zero panics.
    assert!(
        inproc.create_session(&model, 32).is_err(),
        "InProcessBackend must return Err when no ANE device exists"
    );
    assert!(
        shim.create_session(&model, 32).is_err(),
        "ShimBackend must return Err when no ANE device exists"
    );

    // Zero context size rejected cleanly.
    assert!(inproc.create_session(&model, 0).is_err());

    // Invalid JSON manifest rejected cleanly by both hosting modes.
    let bad_json_dir = dir.join("bad-json");
    fs::create_dir_all(&bad_json_dir).unwrap();
    let bad_json_model = write_model_bundle(&bad_json_dir, "model.hwx", b"", "{ not valid json");
    assert!(inproc.create_session(&bad_json_model, 32).is_err());
    assert!(shim.create_session(&bad_json_model, 32).is_err());

    // Missing manifest rejected cleanly.
    let missing_model = dir.join("nonexistent.gguf");
    assert!(inproc.create_session(&missing_model, 32).is_err());
    assert!(shim.create_session(&missing_model, 32).is_err());

    // Unsupported manifest version rejected cleanly.
    let bad_ver_dir = dir.join("bad-ver");
    fs::create_dir_all(&bad_ver_dir).unwrap();
    let bad_ver_model = write_model_bundle(
        &bad_ver_dir,
        "model.hwx",
        b"",
        &valid_manifest.replace("\"version\": 1", "\"version\": 2"),
    );
    assert!(inproc.create_session(&bad_ver_model, 32).is_err());

    // Out-of-range dev_id rejected cleanly.
    let bad_dev_dir = dir.join("bad-dev");
    fs::create_dir_all(&bad_dev_dir).unwrap();
    let bad_dev_model = write_model_bundle(
        &bad_dev_dir,
        "model.hwx",
        &build_synthetic_h17_hwx(),
        &valid_manifest.replace("\"dev_id\": 0", "\"dev_id\": 99"),
    );
    assert!(inproc.create_session(&bad_dev_model, 32).is_err());

    fs::remove_dir_all(&dir).ok();
}
