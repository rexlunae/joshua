//! Cross-backend parity matrix: every architecture fixture × every backend
//! (`cpu`, `cuda`, `metal`, `vulkan`, `opencl`, `sycl`), over the 8 operational
//! modes that guard inference correctness:
//!
//! 1. Short prefill (5 tokens)
//! 2. Long multi-chunk prefill (200 tokens: single-pass vs. chunk=64)
//! 3. Teacher-forced decode continuation (8 steps)
//! 4. KV cache compression (`F32`, `F16`, `Q8` via `with_kv_cache_type`,
//!    verifying `model.effective_kv_cache_type() == Some(ty)`)
//! 5. Prefix rewind / KV truncation (`prefill(A+B) -> truncate(A) -> decode(C)`
//!    vs. fresh `prefill(A+C)`)
//! 6. Batched decode parity (`forward_sequences` on `deepseek4`;
//!    `forward_batch_decode` `b=2` and `b=4` vs. serial `b=1` on `qwen3`)
//! 7. CUDA Graph vs. eager parity (CUDA only, `qwen3` and `qwen4exp`)
//! 8. MTP draft rollback & LoRA device isolation
//!
//! All logit comparisons go through [`joshua::correctness`] (`LogitAccumulator`
//! + `evaluate_logits`).  A structured summary table is printed to stdout, and
//! when `JOSHUA_MATRIX_JSON=<path>` is set, the full report (with explicit
//! `counts` and per-cell `status`/`profile`/`metrics`/`reasons`) is written
//! as JSON.

mod common;
use candle_core::{Device, Tensor};
use joshua::correctness::{
    evaluate_logits, GateVerdict, LogitAccumulator, LogitMetrics, ProfileName, ToleranceProfile,
};
use joshua::kv_compress::{device_supports_kv_cache_type, with_kv_cache_type, KvCacheType};
use joshua::model::QuantizedModel;
use joshua::quantized_qwen::with_cuda_graph;
use serde::Serialize;
use std::path::Path;

const ALL_BACKENDS: &[&str] = &["cpu", "cuda", "metal", "vulkan", "opencl", "sycl"];
const LONG_CHUNK_SIZE: usize = 64;
const DECODE_STEPS: usize = 8;

#[derive(Serialize, Clone, Copy, Debug, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
enum CellStatus {
    Passed,
    Failed,
    SkippedNoDevice,
    SkippedNotCompiled,
    Unsupported,
}

impl CellStatus {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::SkippedNoDevice => "skipped_no_device",
            Self::SkippedNotCompiled => "skipped_not_compiled",
            Self::Unsupported => "unsupported",
        }
    }
}

#[derive(Serialize, Clone, Debug)]
struct MatrixCell {
    arch: String,
    backend: String,
    mode: String,
    status: CellStatus,
    profile: Option<String>,
    metrics: Option<LogitMetrics>,
    reasons: Vec<String>,
}

#[derive(Serialize, Default, Debug)]
struct MatrixCounts {
    passed: usize,
    failed: usize,
    skipped_no_device: usize,
    skipped_not_compiled: usize,
    unsupported: usize,
    total: usize,
}

#[derive(Serialize, Debug)]
struct MatrixReport {
    counts: MatrixCounts,
    cells: Vec<MatrixCell>,
}

impl MatrixReport {
    fn new() -> Self {
        Self {
            counts: MatrixCounts::default(),
            cells: Vec::new(),
        }
    }

    fn push(&mut self, cell: MatrixCell) {
        match cell.status {
            CellStatus::Passed => self.counts.passed += 1,
            CellStatus::Failed => self.counts.failed += 1,
            CellStatus::SkippedNoDevice => self.counts.skipped_no_device += 1,
            CellStatus::SkippedNotCompiled => self.counts.skipped_not_compiled += 1,
            CellStatus::Unsupported => self.counts.unsupported += 1,
        }
        self.counts.total += 1;
        self.cells.push(cell);
    }

    fn extend(&mut self, cells: impl IntoIterator<Item = MatrixCell>) {
        for cell in cells {
            self.push(cell);
        }
    }

    fn print_summary(&self) {
        println!(
            "\n{:<15} {:<8} {:<24} {:<20} {:<28} {:<10} {:<10} {:<10} {:<8} {}",
            "arch", "backend", "mode", "status", "profile", "max_abs", "kl_max", "js_mean",
            "top1", "reason"
        );
        println!("{}", "-".repeat(150));
        for c in &self.cells {
            let (max_abs, kl_max, js_mean, top1) = match &c.metrics {
                Some(m) => (
                    format!("{:.2e}", m.max_abs_diff),
                    format!("{:.2e}", m.kl_div_max),
                    format!("{:.2e}", m.js_div_mean),
                    format!("{:.3}", m.top1_agree_rate),
                ),
                None => ("-".into(), "-".into(), "-".into(), "-".into()),
            };
            let reason = c.reasons.join("; ");
            println!(
                "{:<15} {:<8} {:<24} {:<20} {:<28} {:<10} {:<10} {:<10} {:<8} {}",
                c.arch,
                c.backend,
                c.mode,
                c.status.as_str(),
                c.profile.as_deref().unwrap_or("-"),
                max_abs,
                kl_max,
                js_mean,
                top1,
                reason
            );
        }
        println!(
            "\nmatrix counts: total={} passed={} failed={} skipped_no_device={} skipped_not_compiled={} unsupported={}",
            self.counts.total,
            self.counts.passed,
            self.counts.failed,
            self.counts.skipped_no_device,
            self.counts.skipped_not_compiled,
            self.counts.unsupported
        );
    }

    fn maybe_write_json(&self) {
        let Ok(path) = std::env::var("JOSHUA_MATRIX_JSON") else {
            return;
        };
        if path.trim().is_empty() {
            return;
        }
        let out_path = Path::new(&path);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).unwrap_or_else(|e| {
                    panic!("failed to create parent dir for {}: {e}", out_path.display())
                });
            }
        }
        let json = serde_json::to_string_pretty(self).expect("serialize MatrixReport");
        std::fs::write(out_path, json)
            .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
        println!("matrix json written to {}", out_path.display());
    }

    fn assert_no_failures(&self) {
        if self.counts.failed == 0 {
            return;
        }
        let details: Vec<String> = self
            .cells
            .iter()
            .filter(|c| c.status == CellStatus::Failed)
            .map(|c| {
                format!(
                    "[{} × {}] {} ({}): {}",
                    c.arch,
                    c.backend,
                    c.mode,
                    c.profile.as_deref().unwrap_or("-"),
                    c.reasons.join("; ")
                )
            })
            .collect();
        panic!(
            "backend matrix had {} failed cell(s):\n  {}",
            self.counts.failed,
            details.join("\n  ")
        );
    }
}

fn load_mmap(model: &Path, device: &Device) -> QuantizedModel {
    let bytes = std::fs::read(model).unwrap();
    let mut cursor = std::io::Cursor::new(&bytes[..]);
    let header = joshua::gguf_ext::read_header(&mut cursor).unwrap();
    let content = header.to_candle_content().unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&std::fs::File::open(model).unwrap()) }
        .ok()
        .map(std::sync::Arc::new);
    let mut cursor = std::io::Cursor::new(&bytes[..]);
    QuantizedModel::from_gguf_mmap(content, &mut cursor, device, mmap, None, 0).unwrap()
}

fn logits(model: &mut QuantizedModel, tokens: &[u32], offset: usize, device: &Device) -> Vec<f32> {
    let input = Tensor::new(tokens, device).unwrap().unsqueeze(0).unwrap();
    model
        .forward(&input, offset)
        .unwrap()
        .squeeze(0)
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn logits_chunked(
    model: &mut QuantizedModel,
    tokens: &[u32],
    chunk_size: usize,
    device: &Device,
) -> Vec<f32> {
    let mut out = Vec::new();
    let mut offset = 0;
    for chunk in tokens.chunks(chunk_size) {
        out = logits(model, chunk, offset, device);
        offset += chunk.len();
    }
    out
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn score_cell(
    arch: &str,
    backend: &str,
    mode: &str,
    profile_name: ProfileName,
    acc: LogitAccumulator,
    extra_reasons: Vec<String>,
) -> MatrixCell {
    let metrics = acc.finish();
    let profile = ToleranceProfile::for_name(profile_name);
    let mut reasons = extra_reasons;
    let status = match evaluate_logits(&metrics, &profile) {
        GateVerdict::Pass if reasons.is_empty() => CellStatus::Passed,
        GateVerdict::Pass => CellStatus::Failed,
        GateVerdict::Fail { reasons: mut r } => {
            reasons.append(&mut r);
            CellStatus::Failed
        }
    };
    MatrixCell {
        arch: arch.to_string(),
        backend: backend.to_string(),
        mode: mode.to_string(),
        status,
        profile: Some(profile_name.as_str().to_string()),
        metrics: Some(metrics),
        reasons,
    }
}

fn score_rows_cell(
    arch: &str,
    backend: &str,
    mode: &str,
    profile_name: ProfileName,
    reference: &[f32],
    candidate: &[f32],
) -> MatrixCell {
    let mut acc = LogitAccumulator::new();
    let mut extra = Vec::new();
    if let Err(e) = acc.push_row(reference, candidate, None) {
        extra.push(e.to_string());
    }
    score_cell(arch, backend, mode, profile_name, acc, extra)
}

fn skip_or_unsupported_cell(
    arch: &str,
    backend: &str,
    mode: &str,
    status: CellStatus,
    reason: impl Into<String>,
) -> MatrixCell {
    MatrixCell {
        arch: arch.to_string(),
        backend: backend.to_string(),
        mode: mode.to_string(),
        status,
        profile: None,
        metrics: None,
        reasons: vec![reason.into()],
    }
}

struct Backend {
    name: &'static str,
    device: Device,
}

enum BackendProbe {
    Available(Backend),
    #[cfg_attr(
        not(any(
            feature = "cuda",
            feature = "metal",
            feature = "vulkan",
            feature = "opencl",
            feature = "sycl"
        )),
        allow(dead_code)
    )]
    SkippedNoDevice(&'static str, String),
    SkippedNotCompiled(&'static str, String),
}

impl BackendProbe {
    fn name(&self) -> &'static str {
        match self {
            Self::Available(b) => b.name,
            Self::SkippedNoDevice(n, _) | Self::SkippedNotCompiled(n, _) => n,
        }
    }

    fn skip_status_and_reason(&self) -> Option<(CellStatus, &str)> {
        match self {
            Self::Available(_) => None,
            Self::SkippedNoDevice(_, r) => Some((CellStatus::SkippedNoDevice, r.as_str())),
            Self::SkippedNotCompiled(_, r) => Some((CellStatus::SkippedNotCompiled, r.as_str())),
        }
    }
}

fn probe_backends() -> Vec<BackendProbe> {
    let mut probes = Vec::with_capacity(ALL_BACKENDS.len());
    probes.push(BackendProbe::Available(Backend {
        name: "cpu",
        device: Device::Cpu,
    }));

    #[cfg(feature = "cuda")]
    match Device::cuda_if_available(0) {
        Ok(d) if !d.is_cpu() => probes.push(BackendProbe::Available(Backend {
            name: "cuda",
            device: d,
        })),
        Ok(_) => probes.push(BackendProbe::SkippedNoDevice(
            "cuda",
            "no CUDA device available".into(),
        )),
        Err(e) => probes.push(BackendProbe::SkippedNoDevice(
            "cuda",
            format!("CUDA unavailable: {e}"),
        )),
    }
    #[cfg(not(feature = "cuda"))]
    probes.push(BackendProbe::SkippedNotCompiled(
        "cuda",
        "feature 'cuda' not enabled".into(),
    ));

    #[cfg(feature = "metal")]
    match Device::metal_if_available(0) {
        Ok(d) if !d.is_cpu() => probes.push(BackendProbe::Available(Backend {
            name: "metal",
            device: d,
        })),
        Ok(_) => probes.push(BackendProbe::SkippedNoDevice(
            "metal",
            "no Metal device available".into(),
        )),
        Err(e) => probes.push(BackendProbe::SkippedNoDevice(
            "metal",
            format!("Metal unavailable: {e}"),
        )),
    }
    #[cfg(not(feature = "metal"))]
    probes.push(BackendProbe::SkippedNotCompiled(
        "metal",
        "feature 'metal' not enabled".into(),
    ));

    #[cfg(feature = "vulkan")]
    match Device::vulkan_if_available(0) {
        Ok(d) if !d.is_cpu() => probes.push(BackendProbe::Available(Backend {
            name: "vulkan",
            device: d,
        })),
        Ok(_) => probes.push(BackendProbe::SkippedNoDevice(
            "vulkan",
            "no Vulkan device available".into(),
        )),
        Err(e) => probes.push(BackendProbe::SkippedNoDevice(
            "vulkan",
            format!("Vulkan unavailable: {e}"),
        )),
    }
    #[cfg(not(feature = "vulkan"))]
    probes.push(BackendProbe::SkippedNotCompiled(
        "vulkan",
        "feature 'vulkan' not enabled".into(),
    ));

    #[cfg(feature = "opencl")]
    match Device::opencl_if_available(0) {
        Ok(d) if !d.is_cpu() => probes.push(BackendProbe::Available(Backend {
            name: "opencl",
            device: d,
        })),
        Ok(_) => probes.push(BackendProbe::SkippedNoDevice(
            "opencl",
            "no OpenCL device available".into(),
        )),
        Err(e) => probes.push(BackendProbe::SkippedNoDevice(
            "opencl",
            format!("OpenCL unavailable: {e}"),
        )),
    }
    #[cfg(not(feature = "opencl"))]
    probes.push(BackendProbe::SkippedNotCompiled(
        "opencl",
        "feature 'opencl' not enabled".into(),
    ));

    #[cfg(feature = "sycl")]
    match Device::new_sycl(0) {
        Ok(d) => probes.push(BackendProbe::Available(Backend {
            name: "sycl",
            device: d,
        })),
        Err(e) => probes.push(BackendProbe::SkippedNoDevice(
            "sycl",
            format!("SYCL unavailable: {e}"),
        )),
    }
    #[cfg(not(feature = "sycl"))]
    probes.push(BackendProbe::SkippedNotCompiled(
        "sycl",
        "feature 'sycl' not enabled".into(),
    ));

    probes
}

struct Fixture {
    arch: &'static str,
    write: fn(&Path),
    is_moe: bool,
}

fn write_qwen3(path: &Path) {
    common::write_tiny_qwen_gguf(path, "qwen3");
}

fn write_qwen3_q4k(path: &Path) {
    common::write_tiny_qwen3_q4k_layers(path, 2);
}

fn write_qwen4exp(path: &Path) {
    common::write_tiny_qwen4exp_merged_gguf(path, false);
}

fn fixtures() -> Vec<Fixture> {
    vec![
        Fixture {
            arch: "llama",
            write: common::write_tiny_llama_gguf,
            is_moe: false,
        },
        Fixture {
            arch: "qwen3",
            write: write_qwen3,
            is_moe: false,
        },
        Fixture {
            arch: "qwen3_q4k",
            write: write_qwen3_q4k,
            is_moe: false,
        },
        Fixture {
            arch: "qwen3moe",
            write: common::write_tiny_qwen3moe_gguf,
            is_moe: true,
        },
        Fixture {
            arch: "qwen4exp",
            write: write_qwen4exp,
            is_moe: true,
        },
        Fixture {
            arch: "qwen4exp_dense",
            write: common::write_tiny_qwen4exp_dense_gguf,
            is_moe: false,
        },
        Fixture {
            arch: "deepseek2",
            write: common::write_tiny_deepseek2_gguf,
            is_moe: true,
        },
        Fixture {
            arch: "deepseek4",
            write: common::write_tiny_deepseek4_gguf,
            is_moe: true,
        },
        Fixture {
            arch: "nemotron",
            write: common::write_tiny_nemotron_h_gguf,
            is_moe: true,
        },
    ]
}

fn cross_backend_profile(is_moe: bool) -> ProfileName {
    if is_moe {
        ProfileName::SyntheticMoeCrossBackend
    } else {
        ProfileName::CrossBackendF32
    }
}

fn kv_compress_mode_name(ty: KvCacheType) -> &'static str {
    match ty {
        KvCacheType::F32 => "kv_compress_f32",
        KvCacheType::F16 => "kv_compress_f16",
        KvCacheType::Q8 => "kv_compress_q8",
    }
}

fn kv_compress_profile(ty: KvCacheType) -> ProfileName {
    match ty {
        KvCacheType::F32 => ProfileName::ExactSameBackend,
        KvCacheType::F16 => ProfileName::CompressedKvF16,
        KvCacheType::Q8 => ProfileName::CompressedKvQ8,
    }
}

fn kv_compress_unsupported_reason(arch: &str, backend: &Backend, ty: KvCacheType) -> Option<String> {
    if matches!(backend.name, "opencl" | "sycl") {
        return Some(format!(
            "backend '{}' does not support KV cache compression",
            backend.name
        ));
    }
    if arch == "deepseek4" {
        return Some("deepseek4 does not use SeqKvCache".into());
    }
    if arch == "llama" {
        return Some("candle stock Llama loader does not use SeqKvCache".into());
    }
    if !device_supports_kv_cache_type(&backend.device, ty) {
        return Some(format!(
            "backend '{}' does not support KV cache type {:?}",
            backend.name, ty
        ));
    }
    None
}

fn kv_truncate_unsupported_reason(arch: &str, model: &QuantizedModel) -> Option<String> {
    match arch {
        "qwen4exp" => Some("qwen4exp carries recurrent DeltaNet/PLE state".into()),
        "qwen4exp_dense" => Some("qwen4exp_dense carries recurrent DeltaNet/PLE state".into()),
        "deepseek4" => {
            Some("deepseek4 only rewinds pending verification checkpoints".into())
        }
        "nemotron" => Some("nemotron tiny fixture carries recurrent Mamba state".into()),
        "llama" => Some("candle stock Llama loader does not support truncate_kv_cache".into()),
        _ if !model.supports_kv_truncate() => {
            Some("architecture does not support arbitrary KV truncation".into())
        }
        _ => None,
    }
}

fn run_batch_decode_qwen3(
    model_path: &Path,
    backend: &Backend,
    batch_size: usize,
) -> MatrixCell {
    let mode = match batch_size {
        2 => "batch_decode_b2",
        4 => "batch_decode_b4",
        _ => unreachable!(),
    };
    let profile = if backend.device.is_cpu() {
        ProfileName::ExactSameBackend
    } else {
        ProfileName::BatchedDecodeGpuF32
    };

    let prompts: &[&[u32]] = match batch_size {
        2 => &[
            &[1, 4, 2, 7, 5],
            &[3, 6, 9, 1, 4, 2, 8, 11, 5, 7, 10],
        ],
        4 => &[
            &[1, 4, 2, 7, 5],
            &[3, 6, 9, 1, 4, 2, 8, 11, 5, 7, 10],
            &[2, 5, 8, 11, 14, 1, 4, 7],
            &[9, 8, 7, 6, 5, 4, 3, 2, 1, 12, 13, 14, 15, 2, 4, 6, 8],
        ],
        _ => unreachable!(),
    };
    let step_tokens: &[&[u32]] = match batch_size {
        2 => &[&[12, 13], &[14, 15]],
        4 => &[&[12, 13], &[14, 15], &[3, 9], &[10, 11]],
        _ => unreachable!(),
    };

    let base = load_mmap(model_path, &backend.device);

    // Serial b=1 reference on the same backend.
    let mut serial_models: Vec<QuantizedModel> = (0..batch_size)
        .map(|_| base.new_session().unwrap())
        .collect();
    let mut serial_steps: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 2];
    for i in 0..batch_size {
        let p = prompts[i];
        logits(&mut serial_models[i], p, 0, &backend.device);
        for s in 0..2 {
            let row = logits(
                &mut serial_models[i],
                &[step_tokens[i][s]],
                p.len() + s,
                &backend.device,
            );
            serial_steps[s].push(row);
        }
    }
    drop(serial_models);

    // Batched decode on the same backend (shared weights via new_session).
    let mut batch_models: Vec<QuantizedModel> = (0..batch_size)
        .map(|_| base.new_session().unwrap())
        .collect();
    for i in 0..batch_size {
        logits(&mut batch_models[i], prompts[i], 0, &backend.device);
    }

    let mut acc = LogitAccumulator::new();
    let mut extra = Vec::new();
    for s in 0..2 {
        let tokens: Vec<u32> = (0..batch_size).map(|i| step_tokens[i][s]).collect();
        let offsets: Vec<usize> = (0..batch_size).map(|i| prompts[i].len() + s).collect();
        let mut refs: Vec<&mut QuantizedModel> = batch_models.iter_mut().collect();
        let batch_out = match QuantizedModel::forward_batch_decode(&mut refs, &tokens, &offsets) {
            Ok(t) => t.to_vec2::<f32>().unwrap(),
            Err(e) => {
                extra.push(format!("forward_batch_decode failed: {e}"));
                break;
            }
        };
        for i in 0..batch_size {
            if let Err(e) = acc.push_row(&serial_steps[s][i], &batch_out[i], None) {
                extra.push(e.to_string());
            }
        }
    }

    score_cell("qwen3", backend.name, mode, profile, acc, extra)
}

fn run_cuda_graph_mode(probes: &[BackendProbe]) -> Vec<MatrixCell> {
    let mut cells = Vec::new();
    let cuda_arches: &[(&str, fn(&Path))] = &[("qwen3", write_qwen3), ("qwen4exp", write_qwen4exp)];

    for (arch, write) in cuda_arches {
        let dir = common::model_dir(&format!("matrix-cudagraph-{arch}"));
        let model_path = dir.join("model.gguf");
        write(&model_path);

        for probe in probes {
            if probe.name() != "cuda" {
                continue;
            }
            match probe {
                BackendProbe::SkippedNotCompiled(_, r) => {
                    cells.push(skip_or_unsupported_cell(
                        arch,
                        "cuda",
                        "cuda_graph",
                        CellStatus::SkippedNotCompiled,
                        r.clone(),
                    ));
                }
                BackendProbe::SkippedNoDevice(_, r) => {
                    cells.push(skip_or_unsupported_cell(
                        arch,
                        "cuda",
                        "cuda_graph",
                        CellStatus::SkippedNoDevice,
                        r.clone(),
                    ));
                }
                BackendProbe::Available(backend) => {
                    let prompt: &[u32] = &[1, 4, 2, 7, 5, 9, 3, 6];
                    let decode_toks: &[u32] = &[11, 4, 2, 8, 6, 13];
                    let eager = with_cuda_graph(false, || {
                        let mut m = load_mmap(&model_path, &backend.device);
                        let mut rows = Vec::with_capacity(decode_toks.len());
                        logits(&mut m, prompt, 0, &backend.device);
                        for (s, &tok) in decode_toks.iter().enumerate() {
                            rows.push(logits(&mut m, &[tok], prompt.len() + s, &backend.device));
                        }
                        rows
                    });
                    let graphed = with_cuda_graph(true, || {
                        let mut m = load_mmap(&model_path, &backend.device);
                        let mut rows = Vec::with_capacity(decode_toks.len());
                        logits(&mut m, prompt, 0, &backend.device);
                        for (s, &tok) in decode_toks.iter().enumerate() {
                            rows.push(logits(&mut m, &[tok], prompt.len() + s, &backend.device));
                        }
                        rows
                    });
                    let mut acc = LogitAccumulator::new();
                    let mut extra = Vec::new();
                    for (r, g) in eager.iter().zip(&graphed) {
                        if let Err(e) = acc.push_row(r, g, None) {
                            extra.push(e.to_string());
                        }
                    }
                    cells.push(score_cell(
                        arch,
                        "cuda",
                        "cuda_graph",
                        ProfileName::ExactSameBackend,
                        acc,
                        extra,
                    ));
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
    cells
}

fn run_mtp_mode(probes: &[BackendProbe]) -> Vec<MatrixCell> {
    let dir = common::model_dir("matrix-mtp-qwen3moe");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen_mtp_gguf(&model, "qwen3moe");
    let prompt: Vec<u32> = vec![1, 4, 2, 7, 5, 9, 3, 6];
    let n = prompt.len();
    let mut cells = Vec::new();

    for probe in probes {
        let name = probe.name();
        if let Some((status, reason)) = probe.skip_status_and_reason() {
            cells.push(skip_or_unsupported_cell(
                "qwen3moe_mtp",
                name,
                "mtp_draft_rollback",
                status,
                reason,
            ));
            continue;
        }
        let BackendProbe::Available(backend) = probe else {
            unreachable!()
        };
        let mut extra = Vec::new();
        let mut m =
            joshua::quantized_qwen::with_mtp_block(|| load_mmap(&model, &backend.device));
        if !m.set_mtp(true) {
            extra.push("NextN block failed to load".to_string());
        }
        let vocab = logits(&mut m, &prompt, 0, &backend.device).len();
        let draft = m.mtp_draft(11, n, 4).unwrap();
        if draft.len() != 4 {
            extra.push(format!("draft len {} != 4", draft.len()));
        }
        if !draft.iter().all(|&t| (t as usize) < vocab) {
            extra.push(format!("draft out of vocab: {draft:?}"));
        }
        let draft_again = m.mtp_draft(11, n, 4).unwrap();
        if draft_again != draft {
            extra.push(format!(
                "draft not side-effect free: {draft:?} vs {draft_again:?}"
            ));
        }

        let after = logits(&mut m, &[11], n, &backend.device);
        let mut plain = load_mmap(&model, &backend.device);
        logits(&mut plain, &prompt, 0, &backend.device);
        let want = logits(&mut plain, &[11], n, &backend.device);

        let mut acc = LogitAccumulator::new();
        if let Err(e) = acc.push_row(&want, &after, None) {
            extra.push(e.to_string());
        }
        let cell = score_cell(
            "qwen3moe_mtp",
            name,
            "mtp_draft_rollback",
            ProfileName::ExactSameBackend,
            acc,
            extra,
        );
        cells.push(cell);
    }

    std::fs::remove_dir_all(&dir).ok();
    cells
}

fn run_lora_mode(probes: &[BackendProbe]) -> Vec<MatrixCell> {
    use joshua::lora::{ActiveSet, LoraAdapter, LoraLimits};
    use std::sync::Arc;

    let dir = common::model_dir("matrix-lora-qwen3");
    let model = dir.join("model.gguf");
    common::write_tiny_qwen_gguf(&model, "qwen3");
    let prompt: Vec<u32> = vec![1, 4, 2, 7, 5, 9];
    let n = prompt.len();
    let limits = LoraLimits::default();
    let mut cpu = load_mmap(&model, &Device::Cpu);
    let table = cpu.lora_slots().expect("the qwen loader applies LoRA");
    let specs: Vec<_> = table
        .iter()
        .enumerate()
        .map(|(i, (k, n_out, n_in))| {
            common::LoraSpec::new(&k.tensor_name(), 4, n_out, n_in, 1300 + 13 * i as u32)
        })
        .collect();
    let adapter = dir.join("adapter.gguf");
    common::write_lora_gguf(&adapter, table.arch(), 8.0, &specs, common::LoraDtype::F32);
    let load_lora = |m: &QuantizedModel| {
        let table = m.lora_slots().expect("the qwen loader applies LoRA");
        Arc::new(LoraAdapter::load(&adapter, &table, &limits).unwrap())
    };
    let set = |selection: &[(Arc<LoraAdapter>, f32)]| {
        ActiveSet::new(selection, &limits).map(|s| s.map(Arc::new))
    };
    let alone = |a: &Arc<LoraAdapter>| set(&[(Arc::clone(a), 1.0)]).unwrap();
    let max_diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };

    let cpu_lora = load_lora(&cpu);
    let base = logits(&mut cpu.new_session().unwrap(), &prompt, 0, &Device::Cpu);
    cpu.set_adapters(alone(&cpu_lora)).unwrap();
    let want = logits(&mut cpu, &prompt, 0, &Device::Cpu);
    let want_next = logits(&mut cpu, &[3], n, &Device::Cpu);
    let shift = max_diff(&want, &base);
    assert!(shift > 1e-3, "the adapter moves the logits by {shift}");

    let mut cells = Vec::new();
    for probe in probes {
        let name = probe.name();
        if let Some((status, reason)) = probe.skip_status_and_reason() {
            cells.push(skip_or_unsupported_cell(
                "qwen3_lora",
                name,
                "lora_device_isolation",
                status,
                reason,
            ));
            continue;
        }
        let BackendProbe::Available(backend) = probe else {
            unreachable!()
        };
        if backend.device.is_cpu() {
            // Verify session cloning with the same adapter set reproduces logits.
            let mut again = cpu.new_session().unwrap();
            assert!(again.set_adapters(alone(&cpu_lora)).unwrap());
            let got = logits(&mut again, &prompt, 0, &Device::Cpu);
            let got_next = logits(&mut again, &[3], n, &Device::Cpu);
            let mut acc = LogitAccumulator::new();
            let mut extra = Vec::new();
            if let Err(e) = acc.push_row(&want, &got, None) {
                extra.push(e.to_string());
            }
            if let Err(e) = acc.push_row(&want_next, &got_next, None) {
                extra.push(e.to_string());
            }
            cells.push(score_cell(
                "qwen3_lora",
                "cpu",
                "lora_device_isolation",
                ProfileName::ExactSameBackend,
                acc,
                extra,
            ));
            continue;
        }

        let mut extra = Vec::new();
        let mut m = load_mmap(&model, &backend.device);
        let dev_lora = load_lora(&m);
        if !dev_lora.device().same_device(&backend.device) {
            extra.push("dev_lora landed on wrong device".into());
        }

        // Base model continuation for refused-set state preservation check.
        let mut plain = m.new_session().unwrap();
        logits(&mut plain, &prompt, 0, &backend.device);
        let base_next = logits(&mut plain, &[3], n, &backend.device);

        // CPU set must be refused without disturbing the base prefill.
        logits(&mut m, &prompt, 0, &backend.device);
        match m.set_adapters(alone(&cpu_lora)) {
            Ok(_) => extra.push("accepted CPU adapter on non-CPU device".into()),
            Err(e) if !e.to_string().contains("another device") => {
                extra.push(format!("unexpected error on cross-device set: {e}"))
            }
            Err(_) => {}
        }
        if m.adapter_key().is_some() {
            extra.push("adapter_key changed after refused set".into());
        }
        let next = logits(&mut m, &[3], n, &backend.device);
        let kept = max_diff(&next, &base_next);
        if kept > 1e-5 {
            extra.push(format!("decode after refused set drifted by {kept}"));
        }

        // This device's set on CPU, and mixed sets, must also be refused.
        let mut c = cpu.new_session().unwrap();
        if c.set_adapters(alone(&dev_lora)).is_ok() {
            extra.push("CPU accepted non-CPU adapter".into());
        }
        if set(&[(Arc::clone(&cpu_lora), 1.0), (Arc::clone(&dev_lora), 0.5)]).is_ok() {
            extra.push("combined adapters on two devices".into());
        }

        // Device's own set runs there and agrees with the CPU reference.
        if !m.set_adapters(alone(&dev_lora)).unwrap() {
            extra.push("failed to activate device adapter".into());
        }
        let got = logits(&mut m, &prompt, 0, &backend.device);
        let got_next = logits(&mut m, &[3], n, &backend.device);
        let mut acc = LogitAccumulator::new();
        for (step, g, w) in [("prefill", &got, &want), ("decode", &got_next, &want_next)] {
            if let Err(e) = acc.push_row(w, g, None) {
                extra.push(format!("{step}: {e}"));
            }
            let d = max_diff(g, w);
            if d >= shift / 20.0 {
                extra.push(format!("{step}: {d} off, shift {shift}"));
            }
        }
        cells.push(score_cell(
            "qwen3_lora",
            name,
            "lora_device_isolation",
            ProfileName::CrossBackendF32,
            acc,
            extra,
        ));
    }

    std::fs::remove_dir_all(&dir).ok();
    cells
}

/// The full arch × backend × 8-mode matrix.
#[test]
fn backend_matrix_parity() {
    let probes = probe_backends();
    let available: Vec<&Backend> = probes
        .iter()
        .filter_map(|p| match p {
            BackendProbe::Available(b) => Some(b),
            _ => None,
        })
        .collect();
    println!(
        "backend matrix available: {}",
        available.iter().map(|b| b.name).collect::<Vec<_>>().join(" + ")
    );

    let mut report = MatrixReport::new();
    let short: Vec<u32> = vec![1, 4, 2, 7, 5];
    let long: Vec<u32> = (0..200).map(|i| 1 + (i % 15) as u32).collect();
    let prefix_a: Vec<u32> = vec![1, 4, 2, 7, 5, 9, 3, 6, 8, 11, 10, 12];
    let branch_b: Vec<u32> = vec![13, 14, 15, 2, 4, 6, 8, 10];
    let branch_c: Vec<u32> = vec![5, 3, 1, 7, 9, 11];
    let ab: Vec<u32> = prefix_a.iter().chain(&branch_b).copied().collect();
    let ac: Vec<u32> = prefix_a.iter().chain(&branch_c).copied().collect();

    for fixture in fixtures() {
        let arch = fixture.arch;
        let dir = common::model_dir(&format!("matrix-{arch}"));
        let model = dir.join("model.gguf");
        (fixture.write)(&model);

        // CPU references (fresh model instance per phase).
        let mut cpu_short_m = load_mmap(&model, &Device::Cpu);
        let ref_short = logits(&mut cpu_short_m, &short, 0, &Device::Cpu);
        drop(cpu_short_m);

        let mut cpu_long_m = load_mmap(&model, &Device::Cpu);
        let ref_long = logits(&mut cpu_long_m, &long, 0, &Device::Cpu);

        // Mode 3 CPU greedy teacher-forced reference (DECODE_STEPS steps).
        let mut ref_last = ref_long.clone();
        let mut ref_greedy = Vec::with_capacity(DECODE_STEPS);
        let mut ref_step_logits = Vec::with_capacity(DECODE_STEPS);
        for step in 0..DECODE_STEPS {
            let next = argmax(&ref_last);
            ref_last = logits(&mut cpu_long_m, &[next], long.len() + step, &Device::Cpu);
            ref_greedy.push(next);
            ref_step_logits.push(ref_last.clone());
        }
        drop(cpu_long_m);

        // Mode 2 CPU chunked reference check (chunk=64 vs single-pass).
        let mut cpu_chunk_m = load_mmap(&model, &Device::Cpu);
        let cpu_chunked = logits_chunked(&mut cpu_chunk_m, &long, LONG_CHUNK_SIZE, &Device::Cpu);
        drop(cpu_chunk_m);

        // Mode 6 `forward_sequences` CPU reference (deepseek4 only: one token per sequence).
        let cpu_seq_ref = if arch == "deepseek4" {
            let mut m = load_mmap(&model, &Device::Cpu);
            let t0 = Tensor::new(&[long[0]], &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
            let t1 = Tensor::new(&[long[1]], &Device::Cpu)
                .unwrap()
                .unsqueeze(0)
                .unwrap();
            let batched = m.forward_sequences(&[(&t0, 0), (&t1, 0)]).unwrap();
            drop(m);
            let mut m0 = load_mmap(&model, &Device::Cpu);
            let serial0 = logits(&mut m0, &[long[0]], 0, &Device::Cpu);
            drop(m0);
            let mut m1 = load_mmap(&model, &Device::Cpu);
            let serial1 = logits(&mut m1, &[long[1]], 0, &Device::Cpu);
            drop(m1);
            Some((batched, vec![serial0, serial1]))
        } else {
            None
        };

        for probe in &probes {
            let bname = probe.name();
            let arch_backend_unsupported = if arch == "nemotron" && matches!(bname, "cuda" | "metal")
            {
                Some((
                    CellStatus::Unsupported,
                    "conv1d has no CUDA/Metal kernel (src/conv1d.rs implements cpu/opencl/vulkan)",
                ))
            } else {
                None
            };
            if let Some((status, reason)) =
                probe.skip_status_and_reason().or(arch_backend_unsupported)
            {
                for mode in [
                    "short_prefill",
                    "long_prefill_single",
                    "long_prefill_chunked",
                    "teacher_forced_decode",
                    "kv_compress_f32",
                    "kv_compress_f16",
                    "kv_compress_q8",
                    "kv_truncate",
                ] {
                    report.push(skip_or_unsupported_cell(arch, bname, mode, status, reason));
                }
                if arch == "deepseek4" {
                    report.push(skip_or_unsupported_cell(
                        arch,
                        bname,
                        "forward_sequences",
                        status,
                        reason,
                    ));
                } else if arch == "qwen3" {
                    report.push(skip_or_unsupported_cell(
                        arch,
                        bname,
                        "batch_decode_b2",
                        status,
                        reason,
                    ));
                    report.push(skip_or_unsupported_cell(
                        arch,
                        bname,
                        "batch_decode_b4",
                        status,
                        reason,
                    ));
                }
                continue;
            }

            let BackendProbe::Available(backend) = probe else {
                unreachable!()
            };
            let is_cpu = backend.device.is_cpu();
            let x_profile = cross_backend_profile(fixture.is_moe);

            // Mode 1: Short prefill (5 tokens).
            if is_cpu {
                let mut m2 = load_mmap(&model, &Device::Cpu);
                let got_short = logits(&mut m2, &short, 0, &Device::Cpu);
                report.push(score_rows_cell(
                    arch,
                    bname,
                    "short_prefill",
                    ProfileName::ExactSameBackend,
                    &ref_short,
                    &got_short,
                ));
            } else {
                let mut m = load_mmap(&model, &backend.device);
                let got_short = logits(&mut m, &short, 0, &backend.device);
                report.push(score_rows_cell(
                    arch,
                    bname,
                    "short_prefill",
                    x_profile,
                    &ref_short,
                    &got_short,
                ));
            }

            // Mode 2: Long multi-chunk prefill (200 tokens: single-pass vs chunk=64).
            let backend_long_single = if is_cpu {
                report.push(score_rows_cell(
                    arch,
                    bname,
                    "long_prefill_chunked",
                    ProfileName::ExactSameBackend,
                    &ref_long,
                    &cpu_chunked,
                ));
                ref_long.clone()
            } else {
                let mut m_single = load_mmap(&model, &backend.device);
                let got_single = logits(&mut m_single, &long, 0, &backend.device);
                report.push(score_rows_cell(
                    arch,
                    bname,
                    "long_prefill_single",
                    x_profile,
                    &ref_long,
                    &got_single,
                ));
                let mut m_chunk = load_mmap(&model, &backend.device);
                let got_chunk =
                    logits_chunked(&mut m_chunk, &long, LONG_CHUNK_SIZE, &backend.device);
                report.push(score_rows_cell(
                    arch,
                    bname,
                    "long_prefill_chunked",
                    ProfileName::ExactSameBackend,
                    &got_single,
                    &got_chunk,
                ));
                got_single
            };

            // Mode 3: Teacher-forced decode continuation (DECODE_STEPS steps).
            if is_cpu {
                let mut m = load_mmap(&model, &Device::Cpu);
                logits(&mut m, &long, 0, &Device::Cpu);
                let mut acc = LogitAccumulator::new();
                let mut extra = Vec::new();
                for step in 0..DECODE_STEPS {
                    let got = logits(&mut m, &[ref_greedy[step]], long.len() + step, &Device::Cpu);
                    if let Err(e) = acc.push_row(
                        &ref_step_logits[step],
                        &got,
                        ref_greedy.get(step + 1).copied(),
                    ) {
                        extra.push(e.to_string());
                    }
                }
                report.push(score_cell(
                    arch,
                    bname,
                    "teacher_forced_decode",
                    ProfileName::ExactSameBackend,
                    acc,
                    extra,
                ));
            } else {
                let mut m = load_mmap(&model, &backend.device);
                logits(&mut m, &long, 0, &backend.device);
                let mut acc = LogitAccumulator::new();
                let mut extra = Vec::new();
                for step in 0..DECODE_STEPS {
                    let got = logits(
                        &mut m,
                        &[ref_greedy[step]],
                        long.len() + step,
                        &backend.device,
                    );
                    if let Err(e) = acc.push_row(
                        &ref_step_logits[step],
                        &got,
                        ref_greedy.get(step + 1).copied(),
                    ) {
                        extra.push(e.to_string());
                    }
                }
                report.push(score_cell(
                    arch,
                    bname,
                    "teacher_forced_decode",
                    x_profile,
                    acc,
                    extra,
                ));
            }

            // Mode 4: KV cache compression (F32, F16, Q8).
            // Same-backend F32 reference isolates KV compression error.
            let mut backend_kv_f32_rows: Option<Vec<Vec<f32>>> = None;
            let kv_decode_steps = 4usize;
            for ty in [KvCacheType::F32, KvCacheType::F16, KvCacheType::Q8] {
                let mode = kv_compress_mode_name(ty);
                if let Some(reason) = kv_compress_unsupported_reason(arch, backend, ty) {
                    report.push(skip_or_unsupported_cell(
                        arch,
                        bname,
                        mode,
                        CellStatus::Unsupported,
                        reason,
                    ));
                    continue;
                }
                let mut m = with_kv_cache_type(ty, || load_mmap(&model, &backend.device));
                let first = logits(&mut m, &long, 0, &backend.device);
                let effective = m.effective_kv_cache_type();
                let mut extra = Vec::new();
                if effective != Some(ty) {
                    extra.push(format!(
                        "effective_kv_cache_type={effective:?}, expected Some({ty:?})"
                    ));
                }
                let mut rows = Vec::with_capacity(1 + kv_decode_steps);
                rows.push(first);
                for step in 0..kv_decode_steps {
                    rows.push(logits(
                        &mut m,
                        &[ref_greedy[step]],
                        long.len() + step,
                        &backend.device,
                    ));
                }
                if ty == KvCacheType::F32 {
                    let mut acc = LogitAccumulator::new();
                    if let Err(e) = acc.push_row(&backend_long_single, &rows[0], None) {
                        extra.push(e.to_string());
                    }
                    backend_kv_f32_rows = Some(rows);
                    report.push(score_cell(
                        arch,
                        bname,
                        mode,
                        kv_compress_profile(ty),
                        acc,
                        extra,
                    ));
                } else {
                    let ref_rows = backend_kv_f32_rows
                        .as_ref()
                        .expect("F32 KV reference runs first");
                    let mut acc = LogitAccumulator::new();
                    for (r, g) in ref_rows.iter().zip(&rows) {
                        if let Err(e) = acc.push_row(r, g, None) {
                            extra.push(e.to_string());
                        }
                    }
                    report.push(score_cell(
                        arch,
                        bname,
                        mode,
                        kv_compress_profile(ty),
                        acc,
                        extra,
                    ));
                }
            }

            // Mode 5: Prefix rewind / KV truncation.
            {
                let mut m = load_mmap(&model, &backend.device);
                if let Some(reason) = kv_truncate_unsupported_reason(arch, &m) {
                    report.push(skip_or_unsupported_cell(
                        arch,
                        bname,
                        "kv_truncate",
                        CellStatus::Unsupported,
                        reason,
                    ));
                } else {
                    let mut extra = Vec::new();
                    logits(&mut m, &ab, 0, &backend.device);
                    match m.truncate_kv_cache(prefix_a.len()) {
                        Ok(true) => {}
                        Ok(false) => extra.push("truncate_kv_cache returned false".into()),
                        Err(e) => extra.push(format!("truncate_kv_cache failed: {e}")),
                    }
                    let mut rewound_last = Vec::new();
                    for (i, &tok) in branch_c.iter().enumerate() {
                        rewound_last = logits(&mut m, &[tok], prefix_a.len() + i, &backend.device);
                    }
                    drop(m);

                    let mut fresh = load_mmap(&model, &backend.device);
                    let fresh_last = logits(&mut fresh, &ac, 0, &backend.device);
                    let mut acc = LogitAccumulator::new();
                    if let Err(e) = acc.push_row(&fresh_last, &rewound_last, None) {
                        extra.push(e.to_string());
                    }
                    report.push(score_cell(
                        arch,
                        bname,
                        "kv_truncate",
                        ProfileName::ExactSameBackend,
                        acc,
                        extra,
                    ));
                }
            }

            // Mode 6: Batched decode parity.
            if arch == "deepseek4" {
                let (cpu_batched, cpu_serials) = cpu_seq_ref.as_ref().unwrap();
                if is_cpu {
                    let mut acc = LogitAccumulator::new();
                    let mut extra = Vec::new();
                    for (ser, row) in cpu_serials.iter().zip(cpu_batched) {
                        if let Err(e) = acc.push_row(ser, row, None) {
                            extra.push(e.to_string());
                        }
                    }
                    report.push(score_cell(
                        arch,
                        bname,
                        "forward_sequences",
                        ProfileName::ExactSameBackend,
                        acc,
                        extra,
                    ));
                } else {
                    let mut m = load_mmap(&model, &backend.device);
                    let t0 = Tensor::new(&[long[0]], &backend.device)
                        .unwrap()
                        .unsqueeze(0)
                        .unwrap();
                    let t1 = Tensor::new(&[long[1]], &backend.device)
                        .unwrap()
                        .unsqueeze(0)
                        .unwrap();
                    let mut acc = LogitAccumulator::new();
                    let mut extra = Vec::new();
                    match m.forward_sequences(&[(&t0, 0), (&t1, 0)]) {
                        Ok(got_rows) => {
                            for (r, g) in cpu_batched.iter().zip(&got_rows) {
                                if let Err(e) = acc.push_row(r, g, None) {
                                    extra.push(e.to_string());
                                }
                            }
                        }
                        Err(e) => extra.push(format!("forward_sequences failed: {e}")),
                    }
                    report.push(score_cell(
                        arch,
                        bname,
                        "forward_sequences",
                        x_profile,
                        acc,
                        extra,
                    ));
                }
            } else if arch == "qwen3" {
                report.push(run_batch_decode_qwen3(&model, backend, 2));
                report.push(run_batch_decode_qwen3(&model, backend, 4));
            }
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    // Mode 7: CUDA Graph vs. eager parity (CUDA only, qwen3 and qwen4exp).
    report.extend(run_cuda_graph_mode(&probes));

    // Mode 8: MTP draft rollback & LoRA device isolation.
    report.extend(run_mtp_mode(&probes));
    report.extend(run_lora_mode(&probes));

    report.print_summary();
    report.maybe_write_json();
    report.assert_no_failures();
}

/// MTP drafting keeps each pick on the device and embeds it directly for the
/// next draft row.  On every backend in the matrix, plus CUDA: a full-length
/// draft of in-vocabulary tokens that is the same when drafted twice
/// (drafting rolls the block back), with the trunk's next logits unchanged
/// by it.
#[test]
fn mtp_draft_runs_on_every_backend() {
    let probes = probe_backends();
    let mut report = MatrixReport::new();
    report.extend(run_mtp_mode(&probes));
    report.assert_no_failures();
}

/// LoRA adapters on every backend in the matrix, plus CUDA.  An adapter's
/// weights live on the device of the model it was loaded against: there it
/// runs and agrees with the CPU's run of the same file, prefill and decode.
/// A set loaded onto one device is refused by a model on another (and two
/// such adapters do not combine into one set) before the session's state is
/// touched, instead of failing in the middle of the next forward pass.
#[test]
fn lora_adapters_run_on_the_device_they_were_loaded_onto() {
    let probes = probe_backends();
    let mut report = MatrixReport::new();
    report.extend(run_lora_mode(&probes));
    report.assert_no_failures();
}
