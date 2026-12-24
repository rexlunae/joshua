//! Integration tests for `joshua-ane-npu` exercising both `InProcessBackend`
//! and `ShimBackend` against full-featured and legacy mock `libane.so` builds.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use joshua::npu::{InProcessBackend, NpuBackend, ShimBackend};

/// Serialize tests that mutate `JOSHUA_ANE_LIB`.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// RAII guard that removes an environment variable on drop (including panics).
struct ClearEnvOnDrop(&'static str);
impl Drop for ClearEnvOnDrop {
    fn drop(&mut self) {
        std::env::remove_var(self.0);
    }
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

struct BuiltFixtures {
    plugin_so: PathBuf,
    shim_bin: PathBuf,
    libane_full: PathBuf,
    libane_legacy: PathBuf,
    _fixtures_dir: PathBuf,
}

fn fixtures() -> &'static BuiltFixtures {
    static FIXTURES: OnceLock<BuiltFixtures> = OnceLock::new();
    FIXTURES.get_or_init(|| {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let workspace_dir = manifest_dir
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let target_dir = std::env::var("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| workspace_dir.join("target"));

        // Ensure cdylib plugin and shim subprocess are freshly built.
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

        let fixtures_dir = temp_dir("mock-libane");
        let mock_src = manifest_dir.join("tests").join("mock_libane.rs");

        let libane_full = fixtures_dir.join("libane_full.so");
        let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
        let status = Command::new(&rustc)
            .args(["--edition", "2021", "--crate-type", "cdylib"])
            .arg(&mock_src)
            .arg("-o")
            .arg(&libane_full)
            .status()
            .expect("compile full mock libane.so");
        assert!(status.success(), "compiling full mock libane.so failed");

        let libane_legacy = fixtures_dir.join("libane_legacy.so");
        let status = Command::new(&rustc)
            .args([
                "--edition",
                "2021",
                "--crate-type",
                "cdylib",
                "--cfg",
                "mock_libane_legacy",
            ])
            .arg(&mock_src)
            .arg("-o")
            .arg(&libane_legacy)
            .status()
            .expect("compile legacy mock libane.so");
        assert!(status.success(), "compiling legacy mock libane.so failed");

        BuiltFixtures {
            plugin_so,
            shim_bin,
            libane_full,
            libane_legacy,
            _fixtures_dir: fixtures_dir,
        }
    })
}

fn expected_logits(vocab: usize, history: &[u32], use_pos: bool) -> Vec<f32> {
    let mut sum = 0u64;
    let mut count = 0u64;
    for (pos, &tok) in history.iter().enumerate() {
        let p = if use_pos { pos as u64 } else { 0 };
        sum = sum.wrapping_add(tok as u64).wrapping_add(p * 100);
        count += 1;
    }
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

fn write_model_bundle(dir: &Path, anec_cfg: &str, manifest_json: &str) -> PathBuf {
    fs::write(dir.join("model.anec"), anec_cfg).expect("write model.anec");
    let model_path = dir.join("model.gguf");
    fs::write(dir.join("model.gguf.anec.json"), manifest_json).expect("write manifest");
    model_path
}

fn run_session_sequence(
    backend: &dyn NpuBackend,
    model_path: &Path,
    vocab: usize,
    use_pos: bool,
    label: &str,
) {
    let mut session = backend
        .create_session(model_path, 32)
        .unwrap_or_else(|e| panic!("{label}: create_session failed: {e}"));
    assert_eq!(session.vocab_size(), vocab, "{label}: vocab size mismatch");

    // Multi-token prefill.
    let prefill = [2u32, 5, 3];
    let got = session
        .forward(&prefill, 0)
        .unwrap_or_else(|e| panic!("{label}: prefill failed: {e}"));
    assert_eq!(
        got,
        expected_logits(vocab, &prefill, use_pos),
        "{label}: prefill logits"
    );

    // Sequential decode with KV-state propagation.
    let mut history = prefill.to_vec();
    for &tok in &[7u32, 4, 11] {
        let pos = history.len();
        history.push(tok);
        let got = session
            .forward(&[tok], pos)
            .unwrap_or_else(|e| panic!("{label}: decode at pos {pos} failed: {e}"));
        assert_eq!(
            got,
            expected_logits(vocab, &history, use_pos),
            "{label}: decode logits at pos {pos}"
        );
    }

    // Reset zeroes KV state and cur_pos.
    assert!(session.reset(), "{label}: reset failed");
    let after_reset = session
        .forward(&prefill, 0)
        .unwrap_or_else(|e| panic!("{label}: prefill after reset failed: {e}"));
    assert_eq!(
        after_reset,
        expected_logits(vocab, &prefill, use_pos),
        "{label}: logits after reset must match fresh session"
    );
}

fn count_open_fds() -> Option<usize> {
    fs::read_dir("/proc/self/fd").ok().map(|rd| rd.count())
}

#[test]
fn ane_plugin_in_process_and_shim_end_to_end() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env_cleanup = ClearEnvOnDrop("JOSHUA_ANE_LIB");
    let fx = fixtures();
    let dir = temp_dir("e2e");

    // 1. Full-featured mock libane.so (ane_chan_map + ane_device_info + __ane_init_shift).
    let full_manifest = r#"{
        "version": 1,
        "anec_path": "model.anec",
        "dev_id": 0,
        "tile_shift": 2,
        "vocab_size": 16,
        "max_ctx": 64,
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
    let model = write_model_bundle(
        &dir,
        "vocab=16\nlogits_dtype=f16\nexpected_shift=2\n",
        full_manifest,
    );

    std::env::set_var("JOSHUA_ANE_LIB", &fx.libane_full);
    let inproc = InProcessBackend::load(&fx.plugin_so).expect("load plugin in-process");
    let shim = ShimBackend::new(&fx.shim_bin, &fx.plugin_so)
        .init_timeout(Duration::from_secs(30))
        .forward_timeout(Duration::from_secs(30));

    run_session_sequence(&inproc, &model, 16, true, "full-inproc");
    run_session_sequence(&shim, &model, 16, true, "full-shim");

    // Verify ane_device_info's returned fd is always closed across init/drop.
    let before_fds = count_open_fds();
    for _ in 0..16 {
        let s = inproc.create_session(&model, 32).expect("fd check session");
        drop(s);
    }
    if let (Some(before), Some(after)) = (before_fds, count_open_fds()) {
        assert!(
            after <= before + 2,
            "file descriptor leak detected: before={before}, after={after}"
        );
    }

    // 2. Full mock where ane_chan_map returns -EOPNOTSUPP (staging fallback).
    let fallback_dir = temp_dir("chan-map-fallback");
    let fallback_model = write_model_bundle(
        &fallback_dir,
        "vocab=16\nlogits_dtype=f16\nchan_map_fail=1\ntoken_src_bytes=64\npos_src_bytes=64\nlogits_dst_bytes=128\nkv_src_bytes=64\nkv_dst_bytes=64\n",
        full_manifest.replace("\"tile_shift\": 2,", "\"tile_shift\": null,").as_str(),
    );
    run_session_sequence(&inproc, &fallback_model, 16, true, "chan-map-fallback-inproc");

    // 3. Legacy mock libane.so (no ane_chan_map / ane_device_info / __ane_init_shift)
    //    with oversized channels to exercise full-channel staging buffers.
    let legacy_dir = temp_dir("legacy");
    let legacy_manifest = r#"{
        "version": 1,
        "anec_path": "model.anec",
        "dev_id": 0,
        "tile_shift": 3,
        "vocab_size": 16,
        "max_ctx": 64,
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
    let legacy_model = write_model_bundle(
        &legacy_dir,
        "vocab=16\nlogits_dtype=f16\ntoken_src_bytes=64\npos_src_bytes=64\nlogits_dst_bytes=128\nkv_src_bytes=64\nkv_dst_bytes=64\n",
        legacy_manifest,
    );

    std::env::set_var("JOSHUA_ANE_LIB", &fx.libane_legacy);
    let legacy_inproc = InProcessBackend::load(&fx.plugin_so).expect("load plugin (legacy)");
    let legacy_shim = ShimBackend::new(&fx.shim_bin, &fx.plugin_so)
        .init_timeout(Duration::from_secs(30))
        .forward_timeout(Duration::from_secs(30));

    run_session_sequence(&legacy_inproc, &legacy_model, 16, true, "legacy-inproc");
    run_session_sequence(&legacy_shim, &legacy_model, 16, true, "legacy-shim");

    // 4. Direct .anec.json path, logits_dtype="f32", and pos_input_idx=null.
    let direct_dir = temp_dir("direct-manifest");
    fs::write(
        direct_dir.join("model.anec"),
        "vocab=12\nlogits_dtype=f32\nhas_pos=0\n",
    )
    .unwrap();
    let direct_manifest = direct_dir.join("custom.anec.json");
    fs::write(
        &direct_manifest,
        r#"{
            "version": 1,
            "anec_path": "model.anec",
            "dev_id": 0,
            "vocab_size": 12,
            "max_ctx": 32,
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
    run_session_sequence(
        &legacy_inproc,
        &direct_manifest,
        12,
        false,
        "direct-f32-nopos",
    );

    fs::remove_dir_all(&dir).ok();
    fs::remove_dir_all(&fallback_dir).ok();
    fs::remove_dir_all(&legacy_dir).ok();
    fs::remove_dir_all(&direct_dir).ok();
}

#[test]
fn ane_plugin_rejects_bad_manifest_missing_lib_and_bad_pos() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _env_cleanup = ClearEnvOnDrop("JOSHUA_ANE_LIB");
    let fx = fixtures();
    let dir = temp_dir("errors");
    let inproc = InProcessBackend::load(&fx.plugin_so).expect("load plugin");

    let valid_manifest = r#"{
        "version": 1,
        "anec_path": "model.anec",
        "dev_id": 0,
        "vocab_size": 16,
        "max_ctx": 8,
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

    // 1. Missing libane.so.
    let missing_dir = dir.join("missing-lib");
    fs::create_dir_all(&missing_dir).unwrap();
    let model = write_model_bundle(&missing_dir, "vocab=16\nlogits_dtype=f16\n", valid_manifest);
    std::env::set_var("JOSHUA_ANE_LIB", "/nonexistent/does_not_exist_libane.so");
    assert!(
        inproc.create_session(&model, 16).is_err(),
        "missing libane.so must fail init cleanly"
    );

    // Switch to full mock for manifest and runtime contract checks.
    std::env::set_var("JOSHUA_ANE_LIB", &fx.libane_full);

    // 2. Invalid JSON manifest.
    let bad_json_dir = dir.join("bad-json");
    fs::create_dir_all(&bad_json_dir).unwrap();
    let model = write_model_bundle(&bad_json_dir, "vocab=16\n", "{ not valid json");
    assert!(
        inproc.create_session(&model, 16).is_err(),
        "invalid JSON manifest must fail init"
    );

    // 3. Mismatched kv_state_pairs sizes.
    let bad_kv_dir = dir.join("bad-kv");
    fs::create_dir_all(&bad_kv_dir).unwrap();
    let model = write_model_bundle(
        &bad_kv_dir,
        "vocab=16\nlogits_dtype=f16\nkv_src_bytes=16\nkv_dst_bytes=32\n",
        valid_manifest,
    );
    assert!(
        inproc.create_session(&model, 16).is_err(),
        "mismatched kv_state_pairs sizes must fail init"
    );

    // 4. Undersized output channel (16 f16 logits need 32 bytes, channel has 16).
    let small_out_dir = dir.join("small-out");
    fs::create_dir_all(&small_out_dir).unwrap();
    let model = write_model_bundle(
        &small_out_dir,
        "vocab=16\nlogits_dtype=f16\nlogits_dst_bytes=16\n",
        valid_manifest,
    );
    assert!(
        inproc.create_session(&model, 16).is_err(),
        "undersized logits output channel must fail init"
    );

    // 5. Undersized input channel (u32 token needs 4 bytes, channel has 2).
    let small_in_dir = dir.join("small-in");
    fs::create_dir_all(&small_in_dir).unwrap();
    let model = write_model_bundle(
        &small_in_dir,
        "vocab=16\nlogits_dtype=f16\ntoken_src_bytes=2\n",
        valid_manifest,
    );
    assert!(
        inproc.create_session(&model, 16).is_err(),
        "undersized token input channel must fail init"
    );

    // 6. ane_exec failure returns clean error.
    let exec_fail_dir = dir.join("exec-fail");
    fs::create_dir_all(&exec_fail_dir).unwrap();
    let model = write_model_bundle(
        &exec_fail_dir,
        "vocab=16\nlogits_dtype=f16\nexec_fail=1\n",
        valid_manifest,
    );
    let mut failing = inproc
        .create_session(&model, 16)
        .expect("exec-fail session should init");
    assert!(
        failing.forward(&[1], 0).is_err(),
        "ane_exec error must return Err"
    );

    // 7. Non-contiguous pos and context overflow.
    let ok_dir = dir.join("ok");
    fs::create_dir_all(&ok_dir).unwrap();
    let model = write_model_bundle(&ok_dir, "vocab=16\nlogits_dtype=f16\n", valid_manifest);
    let mut session = inproc.create_session(&model, 16).expect("valid session");
    assert!(
        session.forward(&[1], 1).is_err(),
        "starting at pos 1 instead of 0 must fail"
    );
    assert!(session.forward(&[1, 2], 0).is_ok());
    assert!(
        session.forward(&[3], 5).is_err(),
        "jumping from pos 2 to pos 5 must fail"
    );
    assert!(
        session.forward(&[3, 4, 5, 6, 7, 8, 9], 2).is_err(),
        "exceeding manifest max_ctx=8 must fail"
    );

    fs::remove_dir_all(&dir).ok();
}
