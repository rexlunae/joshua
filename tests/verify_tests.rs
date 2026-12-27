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
    let mut entries: Vec<String> = std::fs::read_dir(&ref_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    entries.sort();
    assert_eq!(
        entries,
        vec!["logits.f32", "meta.json", "trace.json"],
        "atomic save must not leave temporary files"
    );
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
fn verify_same_dir_save_ref_preserves_baseline_on_failure() {
    let (dir, model) = setup_tiny_qwen_model("verify-same-dir-save-ref");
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
        "initial save-ref failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&save_out.stdout),
        String::from_utf8_lossy(&save_out.stderr)
    );

    // Corrupt the baseline so the same-dir comparison must fail.
    let logits_path = ref_dir.join("logits.f32");
    mutate_first_f32(&logits_path, |v| v + 10.0);
    let mutated = std::fs::read(&logits_path).unwrap();

    let out = run_verify(&[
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
        "--save-ref",
        &ref_s,
        "--runs",
        "2",
        "--json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(1),
        "expected comparison failure:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::fs::read(&logits_path).unwrap(),
        mutated,
        "failing same-dir --save-ref must not clobber the baseline"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_scores_full_ppl_corpus_beyond_score_rows() {
    let (dir, model) = setup_tiny_qwen_model("verify-full-ppl");
    let model_s = model.to_string_lossy().to_string();
    let ppl_path = dir.join("ppl.txt");
    let mut corpus = String::new();
    for _ in 0..200 {
        corpus.push_str("hello world ");
    }
    std::fs::write(&ppl_path, &corpus).unwrap();
    let ppl_s = ppl_path.to_string_lossy().to_string();

    let out = run_verify(&[
        "--model",
        &model_s,
        "--device",
        "cpu",
        "--n-ctx",
        "128",
        "--decode-tokens",
        "8",
        "--ppl-file",
        &ppl_s,
        "--runs",
        "1",
        "--json",
    ]);
    assert_eq!(
        out.status.code(),
        Some(0),
        "full-corpus PPL verify failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report = parse_stdout_json(&out);
    let scored = report["correctness"]["ppl"]["tokens_scored"]
        .as_u64()
        .expect("tokens_scored");
    // 400 corpus tokens scored in n_ctx=128 windows: 3*127 + 15 = 396.
    assert_eq!(report["metadata"]["ppl_tokens"], 400);
    assert!(
        report["metadata"]["ppl_sha256"].is_string(),
        "PPL corpus hash must be recorded"
    );
    assert_eq!(
        scored, 396,
        "expected the full 400-token corpus to be scored, got {scored}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_prompt_scope_wraps_only_prefill() {
    let prefill_is_prompt =
        joshua::engine::with_prompt_scope(|| Ok(joshua::moe::prompt_pass(1, false)))
            .expect("prompt scope closure should succeed");
    assert!(
        prefill_is_prompt,
        "prefill must run inside the prompt scope"
    );
    assert!(
        !joshua::moe::prompt_pass(1, false),
        "single-token decode must stay outside the prompt scope"
    );
    assert!(
        !joshua::moe::prompt_pass(4, true),
        "verification decode must stay outside the prompt scope"
    );
}

#[test]
fn verify_saved_trace_prefers_teacher_forced_tokens() {
    let greedy = [1u32, 2, 3];
    let teacher_forced = [9u32, 8, 7];
    assert_eq!(
        joshua::verify::reference_trace_tokens(Some(&teacher_forced), &greedy),
        &teacher_forced
    );
    assert_eq!(
        joshua::verify::reference_trace_tokens(None, &greedy),
        &greedy
    );
}

#[test]
fn verify_graph_check_requires_attach_and_activity() {
    assert_eq!(
        joshua::verify::graph_activity_failure(false, 0, 0, 8).map(|(status, _)| status),
        Some("unsupported"),
        "a model that ignores the CUDA graph toggle must be unsupported"
    );
    assert_eq!(
        joshua::verify::graph_activity_failure(true, 0, 0, 8).map(|(status, _)| status),
        Some("failed"),
        "an attached graph that never launches must fail"
    );
    assert_eq!(
        joshua::verify::graph_activity_failure(true, 0, 0, 2).map(|(status, _)| status),
        Some("unsupported"),
        "a probe too short to capture a graph must be unsupported"
    );
    assert!(joshua::verify::graph_activity_failure(true, 6, 0, 8).is_none());
    assert!(
        joshua::verify::graph_activity_failure(true, 0, 2, 3).is_none(),
        "a recapture-only probe launches the graph and must not be a false failure"
    );
}

#[test]
fn verify_cuda_graph_probe_flags_non_finite_logits() {
    let finite = vec![vec![0.0f32, 1.0]];
    assert!(joshua::verify::graph_probe_non_finite_failure(&finite, &finite).is_none());
    let graph_nan = vec![vec![0.0f32, f32::NAN]];
    let reasons = joshua::verify::graph_probe_non_finite_failure(&finite, &graph_nan)
        .expect("non-finite graph logits must fail before graph-activity classification");
    assert!(
        reasons.iter().any(|r| r.contains("graph")),
        "reasons: {reasons:?}"
    );
    let eager_inf = vec![vec![f32::INFINITY, 0.0]];
    let reasons = joshua::verify::graph_probe_non_finite_failure(&eager_inf, &finite)
        .expect("non-finite eager logits must fail");
    assert!(
        reasons.iter().any(|r| r.contains("eager")),
        "reasons: {reasons:?}"
    );
}

#[test]
fn verify_cuda_graph_activity_is_scoped_to_decode() {
    // Prefill-only graph activity must not satisfy the decode requirement.
    let prefill_only =
        joshua::engine::cuda_graph_decode_activity(Some((true, 4, 1)), Some((true, 4, 1)));
    assert_eq!(
        prefill_only,
        (true, 0, 0),
        "prefill graph launches must be excluded from decode activity"
    );
    assert_eq!(
        joshua::verify::graph_activity_failure(prefill_only.0, prefill_only.1, prefill_only.2, 0)
            .map(|(status, _)| status),
        Some("unsupported"),
        "--decode-tokens 0 must not pass on prefill graph activity"
    );

    let decode_activity =
        joshua::engine::cuda_graph_decode_activity(Some((true, 4, 1)), Some((true, 6, 1)));
    assert_eq!(decode_activity, (true, 2, 0));

    let recapture =
        joshua::engine::cuda_graph_decode_activity(Some((true, 0, 0)), Some((true, 0, 2)));
    assert_eq!(recapture, (true, 0, 2));
    assert!(
        joshua::verify::graph_activity_failure(recapture.0, recapture.1, recapture.2, 3).is_none()
    );
}

#[test]
fn verify_probe_validates_non_finite_logits_in_every_run() {
    assert!(
        joshua::verify::probe_non_finite_failure(0, false, &[vec![0.0, 1.0]]).is_none(),
        "finite logits must not fail"
    );
    let warmup_nan = vec![vec![0.0f32, f32::NAN]];
    let reason = joshua::verify::probe_non_finite_failure(0, true, &warmup_nan)
        .expect("warmup NaN must be flagged");
    assert!(reason.contains("warmup"), "reason: {reason}");
    assert!(reason.contains("=1"), "reason: {reason}");

    let measured_inf = vec![vec![0.0f32, f32::INFINITY]];
    let reason = joshua::verify::probe_non_finite_failure(2, false, &measured_inf)
        .expect("measured Inf must be flagged");
    assert!(reason.contains("run 2"), "reason: {reason}");
    assert!(reason.contains("measured"), "reason: {reason}");
}

#[test]
fn verify_ppl_scores_strictly_reject_non_finite_rows() {
    use joshua::ppl::{nll, Accumulator};
    assert!(
        nll(&[1.0, f32::NEG_INFINITY, 0.0], 0).is_none(),
        "a -inf in a non-target column must poison the row"
    );
    assert!(nll(&[1.0, f32::INFINITY, 0.0], 0).is_none());
    assert!(nll(&[0.0, 0.0], 0).is_some());
    let mut acc = Accumulator::new();
    assert_eq!(
        acc.push_window(&[1u32, 0], &[vec![1.0, f32::NEG_INFINITY, 0.0]]),
        0
    );
    assert_eq!(acc.scored(), 0);
    assert_eq!(acc.skipped(), 1);
    assert!(acc.perplexity().is_none());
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
