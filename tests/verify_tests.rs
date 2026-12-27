//! End-to-end CLI tests for `joshua verify` (Tier 2 verification).

mod common;

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn joshua_bin() -> &'static str {
    env!("CARGO_BIN_EXE_joshua")
}

fn setup_tiny_qwen_model(name: &str) -> (PathBuf, PathBuf) {
    let dir = common::model_dir(name);
    let model = dir.join("model.gguf");
    common::write_tiny_qwen_gguf(&model, "qwen3");
    (dir, model)
}

fn run_verify(args: &[&str]) -> Output {
    Command::new(joshua_bin())
        .arg("verify")
        .args(args)
        .output()
        .expect("spawn joshua verify")
}

fn parse_stdout_json(output: &Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!(
            "failed to parse stdout as JSON: {e}\nstatus: {:?}\nstdout:\n{stdout}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn mutate_first_f32(path: &Path, f: impl FnOnce(f32) -> f32) {
    let mut bytes = std::fs::read(path).expect("read logits.f32");
    assert!(bytes.len() >= 4, "logits.f32 must contain at least one f32");
    let orig = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let updated = f(orig);
    bytes[0..4].copy_from_slice(&updated.to_le_bytes());
    std::fs::write(path, bytes).expect("write mutated logits.f32");
}

fn uncompiled_or_unavailable_device() -> &'static str {
    if !cfg!(feature = "metal") {
        "metal"
    } else if !cfg!(feature = "sycl") {
        "sycl"
    } else if !cfg!(feature = "opencl") {
        "opencl"
    } else if !cfg!(feature = "vulkan") {
        "vulkan"
    } else {
        "cuda"
    }
}

#[test]
fn verify_save_and_compare_ref_roundtrip() {
    let (dir, model) = setup_tiny_qwen_model("verify-ref-roundtrip");
    let ref_dir = dir.join("ref");
    let model_s = model.to_string_lossy().to_string();
    let ref_s = ref_dir.to_string_lossy().to_string();

    let save_out = run_verify(&[
        "--model",
        &model_s,
        "--device",
        "cpu",
        "--n-ctx",
        "128",
        "--decode-tokens",
        "8",
        "--save-ref",
        &ref_s,
        "--runs",
        "2",
        "--json",
    ]);
    assert_eq!(
        save_out.status.code(),
        Some(0),
        "save-ref failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&save_out.stdout),
        String::from_utf8_lossy(&save_out.stderr)
    );

    let save_report = parse_stdout_json(&save_out);
    assert_eq!(save_report["schema_version"], 1);
    assert!(save_report["metadata"].is_object());
    assert!(save_report["correctness"].is_object());
    assert!(save_report["performance"].is_object());
    assert!(
        save_report["performance"]["host_memory_kib"]["private_rss_growth_kib"].is_number(),
        "missing performance.host_memory_kib.private_rss_growth_kib: {save_report}"
    );
    assert_eq!(save_report["metadata"]["backend_resolved"], "cpu");
    assert_eq!(save_report["metadata"]["decode_tokens"], 8);
    assert_eq!(save_report["performance"]["warmup_runs"], 1);
    assert_eq!(save_report["performance"]["measured_runs"], 1);
    assert_eq!(save_report["correctness"]["reference_kind"], "none");
    assert_eq!(save_report["correctness"]["verdict"], "pass");
    assert!(save_report["correctness"]["ppl"].is_object());

    // Reference directory layout: meta.json, trace.json, logits.f32
    assert!(ref_dir.join("meta.json").is_file());
    assert!(ref_dir.join("trace.json").is_file());
    let logits_bytes = std::fs::read(ref_dir.join("logits.f32")).unwrap();
    // tiny qwen3 fixture has vocab = 16, decode_tokens = 8 => (1 + 8) * 16 * 4 = 576 bytes
    assert_eq!(logits_bytes.len(), (1 + 8) * 16 * std::mem::size_of::<f32>());

    let trace: Value =
        serde_json::from_str(&std::fs::read_to_string(ref_dir.join("trace.json")).unwrap()).unwrap();
    assert!(trace["prompt_tokens"].is_array());
    assert_eq!(trace["decode_tokens"].as_array().unwrap().len(), 8);

    // Compare against the saved reference.
    let cmp_out = run_verify(&[
        "--model",
        &model_s,
        "--device",
        "cpu",
        "--n-ctx",
        "128",
        "--decode-tokens",
        "8",
        "--ref",
        &ref_s,
        "--runs",
        "2",
        "--json",
    ]);
    assert_eq!(
        cmp_out.status.code(),
        Some(0),
        "ref compare failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&cmp_out.stdout),
        String::from_utf8_lossy(&cmp_out.stderr)
    );

    let cmp_report = parse_stdout_json(&cmp_out);
    assert_eq!(cmp_report["schema_version"], 1);
    assert_eq!(cmp_report["correctness"]["reference_kind"], "saved_ref");
    assert_eq!(cmp_report["correctness"]["verdict"], "pass");
    assert_eq!(cmp_report["correctness"]["logit_metrics"]["kl_div_max"], 0.0);
    assert_eq!(
        cmp_report["correctness"]["logit_metrics"]["top1_agree_rate"],
        1.0
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_compare_cpu_and_check_modes() {
    let (dir, model) = setup_tiny_qwen_model("verify-compare-cpu-modes");
    let model_s = model.to_string_lossy().to_string();

    let out = run_verify(&[
        "--model",
        &model_s,
        "--device",
        "cpu",
        "--n-ctx",
        "128",
        "--decode-tokens",
        "8",
        "--compare-cpu",
        "--check-modes",
        "--runs",
        "2",
        "--json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "compare-cpu + check-modes failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let report = parse_stdout_json(&out);
    assert_eq!(report["schema_version"], 1);
    assert_eq!(report["correctness"]["reference_kind"], "cpu_in_process");
    assert_eq!(report["correctness"]["verdict"], "pass");

    let mode_checks = report["correctness"]["mode_checks"]
        .as_array()
        .expect("mode_checks array");
    let multi = mode_checks
        .iter()
        .find(|m| m["name"] == "multi_chunk_prefill")
        .expect("multi_chunk_prefill check present");
    assert_eq!(multi["status"], "passed", "mode check: {multi}");

    let graph_checks: Vec<_> = mode_checks
        .iter()
        .filter(|m| m["name"] == "cuda_graph_vs_eager")
        .collect();
    assert_eq!(
        graph_checks.len(),
        1,
        "expected exactly one cuda_graph_vs_eager entry: {mode_checks:?}"
    );
    assert_eq!(graph_checks[0]["status"], "unsupported");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_detects_injected_divergence_and_nan() {
    let (dir, model) = setup_tiny_qwen_model("verify-injected-fail");
    let ref_dir = dir.join("ref");
    let model_s = model.to_string_lossy().to_string();
    let ref_s = ref_dir.to_string_lossy().to_string();

    let save_out = run_verify(&[
        "--model",
        &model_s,
        "--device",
        "cpu",
        "--n-ctx",
        "128",
        "--decode-tokens",
        "8",
        "--save-ref",
        &ref_s,
        "--runs",
        "2",
        "--json",
    ]);
    assert_eq!(save_out.status.code(), Some(0));

    let logits_path = ref_dir.join("logits.f32");

    // 1. Inject +10.0 divergence.
    mutate_first_f32(&logits_path, |v| v + 10.0);
    let div_out = run_verify(&[
        "--model",
        &model_s,
        "--device",
        "cpu",
        "--n-ctx",
        "128",
        "--decode-tokens",
        "8",
        "--ref",
        &ref_s,
        "--runs",
        "2",
        "--json",
    ]);
    assert_eq!(
        div_out.status.code(),
        Some(1),
        "expected exit 1 on divergence:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&div_out.stdout),
        String::from_utf8_lossy(&div_out.stderr)
    );
    let div_report = parse_stdout_json(&div_out);
    assert_eq!(div_report["correctness"]["verdict"], "fail");
    assert!(
        !div_report["correctness"]["fail_reasons"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected non-empty fail_reasons on divergence"
    );

    // 2. Inject NaN.
    mutate_first_f32(&logits_path, |_| f32::NAN);
    let nan_out = run_verify(&[
        "--model",
        &model_s,
        "--device",
        "cpu",
        "--n-ctx",
        "128",
        "--decode-tokens",
        "8",
        "--ref",
        &ref_s,
        "--runs",
        "2",
        "--json",
    ]);
    assert_eq!(
        nan_out.status.code(),
        Some(1),
        "expected exit 1 on NaN:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&nan_out.stdout),
        String::from_utf8_lossy(&nan_out.stderr)
    );
    let nan_report = parse_stdout_json(&nan_out);
    assert_eq!(nan_report["correctness"]["verdict"], "fail");
    assert!(
        !nan_report["correctness"]["fail_reasons"]
            .as_array()
            .unwrap()
            .is_empty(),
        "expected non-empty fail_reasons on NaN"
    );
    assert_eq!(
        nan_report["correctness"]["logit_metrics"]["non_finite_reference"],
        1
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_exit_codes_for_missing_device_vs_missing_model() {
    let dev = uncompiled_or_unavailable_device();
    let bad_dev_out = run_verify(&["--model", "/nope.gguf", "--device", dev, "--json"]);
    assert_eq!(
        bad_dev_out.status.code(),
        Some(2),
        "expected exit 2 for unavailable/uncompiled device '{dev}':\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bad_dev_out.stdout),
        String::from_utf8_lossy(&bad_dev_out.stderr)
    );

    let bad_model_out = run_verify(&["--model", "/nope.gguf", "--device", "cpu", "--json"]);
    assert_eq!(
        bad_model_out.status.code(),
        Some(1),
        "expected exit 1 for missing model:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&bad_model_out.stdout),
        String::from_utf8_lossy(&bad_model_out.stderr)
    );
}
