//! Tier 2 verification harness: `joshua verify`.
//!
//! Runs bounded prefill + decode probes, optional perplexity scoring, optional
//! mode-invariance checks (`--check-modes`), and reference comparisons
//! (`--save-ref`, `--ref`, `--compare-cpu`), emitting a `schema_version: 1`
//! JSON artifact consumed by `scripts/regression_gate.py`.

use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use candle_core::Device;
use clap::Args;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::batch_decode::default_max_decode_batch;
use crate::correctness::{
    evaluate_logits, GateVerdict, LogitAccumulator, LogitMetrics, ProfileName, ToleranceProfile,
};
use crate::engine::{device as engine_device, ComputeBackend};
use crate::kv_compress::KvCacheType;
use crate::serve_cli::{load_engine, DeviceArg, ExpertCacheSizeArg, ModelLoadArgs};
use crate::ExpertPlacement;

/// Current JSON artifact schema version for [`VerifyReport`].
pub const SCHEMA_VERSION: u32 = 1;

const DEFAULT_PROMPT: &str = "The memory-mapped inference engine loads quantized weights \
directly from storage without duplicating the model pool into heap buffers. \
During prefill the prompt tokens are processed in bounded chunks while the \
key-value cache records each layer state for subsequent decode steps. \
Verification compares candidate logits against a saved reference using \
KL divergence, Jensen-Shannon divergence, cosine similarity, and top-k overlap.";

const DEFAULT_PPL_CORPUS: &str = "hello world a b c d e f g h i j k l \
The quick brown fox jumps over the lazy dog while numerical kernels verify \
floating point parity across CPU and accelerator execution paths. \
Bounded KV caches and deterministic token traces keep memory usage predictable \
across repeated sessions and multi-chunk prefill boundaries. \
hello world a b c d e f g h i j k l";

/// CLI flags for `joshua verify`.
#[derive(Args, Debug, Clone)]
pub struct VerifyArgs {
    /// Path to the GGUF model file.
    #[arg(short, long, env = "JOSHUA_MODEL_PATH")]
    pub model: PathBuf,

    #[command(flatten)]
    pub load: ModelLoadArgs,

    /// Total probe runs (when > 1, run 0 is warmup and excluded from timing stats).
    #[arg(long, default_value_t = 3)]
    pub runs: usize,

    /// UTF-8 prompt file to tokenize instead of the built-in deterministic prompt.
    #[arg(long)]
    pub prompt_file: Option<PathBuf>,

    /// Target prompt token count (truncates or repeats the tokenized prompt).
    #[arg(long)]
    pub prompt_tokens: Option<usize>,

    /// Number of decode steps to run and capture logits for.
    #[arg(long, default_value_t = 32)]
    pub decode_tokens: usize,

    /// UTF-8 corpus file for perplexity scoring instead of the built-in mini-corpus.
    #[arg(long)]
    pub ppl_file: Option<PathBuf>,

    /// Skip perplexity scoring.
    #[arg(long, default_value_t = false)]
    pub no_ppl: bool,

    /// Save reference directory (`meta.json`, `trace.json`, `logits.f32`).
    #[arg(long)]
    pub save_ref: Option<PathBuf>,

    /// Compare candidate logits against a saved reference directory.
    #[arg(long = "ref", conflicts_with = "compare_cpu")]
    pub ref_dir: Option<PathBuf>,

    /// Run an in-process CPU reference pass after dropping the device engine.
    #[arg(long, default_value_t = false, conflicts_with = "ref_dir")]
    pub compare_cpu: bool,

    /// Run internal mode-invariance checks (`multi_chunk_prefill`,
    /// `cuda_graph_vs_eager`, `batch_decode_b1_vs_b2`).
    #[arg(long, default_value_t = false)]
    pub check_modes: bool,

    /// Override tolerance profile (default auto-inferred from load options and arch).
    #[arg(long, value_enum)]
    pub profile: Option<ProfileName>,

    /// Write the JSON artifact to this path.
    #[arg(long)]
    pub output: Option<PathBuf>,

    /// Emit the JSON artifact to stdout.
    #[arg(long, default_value_t = false)]
    pub json: bool,
}

/// Outcome returned by [`run`], carrying the report (if produced) and process exit code.
#[derive(Debug, Clone)]
pub struct VerifyOutcome {
    pub report: Option<VerifyReport>,
    /// `0` = pass, `1` = correctness/NaN failure or runtime error,
    /// `2` = explicitly requested backend unavailable or not compiled in.
    pub exit_code: i32,
    pub error: Option<String>,
}

/// Top-level `schema_version: 1` JSON artifact for `joshua verify`.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VerifyReport {
    pub schema_version: u32,
    pub metadata: VerifyMetadata,
    pub correctness: VerifyCorrectness,
    pub performance: VerifyPerformance,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VerifyMetadata {
    pub binary_sha256: String,
    pub host_os: String,
    pub host_arch: String,
    pub backend_resolved: String,
    pub device_name: String,
    pub model_name: String,
    pub model_bytes: u64,
    pub load_options: VerifyLoadOptions,
    pub prompt_sha256: String,
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
    /// SHA-256 of the tokenized PPL corpus (`None` when `--no-ppl`).
    #[serde(default)]
    pub ppl_sha256: Option<String>,
    /// Number of tokens in the PPL corpus (`None` when `--no-ppl`).
    #[serde(default)]
    pub ppl_tokens: Option<usize>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VerifyLoadOptions {
    pub n_ctx: u32,
    pub kv_cache_type: String,
    pub prefill_chunk: usize,
    pub expert_placement: String,
    pub vram_expert_cache: String,
    pub cuda_graph: bool,
    pub max_decode_batch: usize,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VerifyCorrectness {
    pub reference_kind: String,
    pub profile: String,
    pub logit_metrics: Option<LogitMetrics>,
    pub greedy_tokens: Vec<u32>,
    pub greedy_sha256: String,
    pub ppl: Option<PplSummary>,
    pub mode_checks: Vec<ModeCheckResult>,
    pub verdict: String,
    pub fail_reasons: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct PplSummary {
    pub tokens_scored: u64,
    pub nll_mean: f64,
    pub perplexity: f64,
    pub non_finite: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct ModeCheckResult {
    pub name: String,
    pub status: String,
    pub metrics: Option<LogitMetrics>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasons: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VerifyPerformance {
    pub warmup_runs: usize,
    pub measured_runs: usize,
    pub prefill_tps: MetricSummary,
    pub decode_tps: MetricSummary,
    pub ttft_ms: MetricSummary,
    pub total_ms: MetricSummary,
    pub host_memory_kib: HostMemoryReport,
    pub device_memory_bytes: Option<DeviceMemoryReport>,
    pub cpu_fallback_count: Option<usize>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct MetricSummary {
    pub samples: Vec<f64>,
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub iqr: f64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct HostMemorySample {
    pub rss_anon: u64,
    pub vm_rss: u64,
    pub vm_swap: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct HostMemoryReport {
    pub sessions: Vec<HostMemorySample>,
    pub private_rss_growth_kib: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct DeviceMemorySample {
    pub used_bytes: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct DeviceMemoryReport {
    pub sessions: Vec<DeviceMemorySample>,
    pub monotonic_growth_bytes: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct RefMeta {
    schema_version: u32,
    backend_resolved: String,
    device_name: String,
    model_name: String,
    model_bytes: u64,
    vocab_size: usize,
    prompt_sha256: String,
    prompt_token_count: usize,
    decode_token_count: usize,
    kv_cache_type: String,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
struct RefTrace {
    prompt_tokens: Vec<u32>,
    decode_tokens: Vec<u32>,
}

struct LoadedRef {
    meta: RefMeta,
    trace: RefTrace,
    logits: Vec<Vec<f32>>,
}

/// Execute `joshua verify` and return the report and explicit exit code.
pub fn run(args: VerifyArgs) -> VerifyOutcome {
    // Check explicit non-auto/non-cpu backend availability BEFORE calling
    // load_engine so missing hardware or uncompiled features exit 2 cleanly.
    let requested_backend: ComputeBackend = args.load.device.into();
    if !matches!(requested_backend, ComputeBackend::Auto | ComputeBackend::Cpu) {
        if let Err(e) = engine_device::resolve_device(requested_backend) {
            return VerifyOutcome {
                report: None,
                exit_code: 2,
                error: Some(e.to_string()),
            };
        }
    }

    match run_inner(args) {
        Ok(report) => {
            let exit_code = if report.correctness.verdict == "pass" {
                0
            } else {
                1
            };
            VerifyOutcome {
                report: Some(report),
                exit_code,
                error: None,
            }
        }
        Err(err) => VerifyOutcome {
            report: None,
            exit_code: 1,
            error: Some(err.to_string()),
        },
    }
}

fn run_inner(args: VerifyArgs) -> anyhow::Result<VerifyReport> {
    let loaded_ref = if let Some(ref_dir) = &args.ref_dir {
        Some(load_reference(ref_dir, args.decode_tokens)?)
    } else {
        None
    };

    let engine = load_engine(&args.model, &args.load)?;
    let n_ctx = engine.n_ctx() as usize;
    let model_name = engine.model_name().to_string();
    let model_bytes = fs::metadata(engine.model_path())
        .map(|m| m.len())
        .unwrap_or(0);
    let backend_resolved = backend_label(engine.dense_device()).to_string();
    let device_name = device_display_name(engine.dense_device());
    let is_moe = engine.gguf_facts().expert_count.is_some();
    let vocab_size = engine.vocab_size();
    let cuda_graph = backend_resolved == "cuda" && crate::quantized_qwen::cuda_graph_requested();
    let max_decode_batch = default_max_decode_batch();
    let prefill_chunk = if args.load.prefill_chunk == 0 {
        1024
    } else {
        args.load.prefill_chunk
    };

    // Determine prompt tokens.
    let prompt_tokens = if let Some(ref_data) = &loaded_ref {
        ref_data.trace.prompt_tokens.clone()
    } else {
        let prompt_text = match &args.prompt_file {
            Some(p) => fs::read_to_string(p)
                .map_err(|e| anyhow::anyhow!("reading prompt file {}: {e}", p.display()))?,
            None => DEFAULT_PROMPT.to_string(),
        };
        let mut tokens = engine.tokenize(&prompt_text, false)?;
        if tokens.is_empty() {
            anyhow::bail!("tokenized prompt is empty");
        }
        if let Some(target_len) = args.prompt_tokens {
            if target_len == 0 {
                anyhow::bail!("--prompt-tokens must be >= 1");
            }
            tokens = resize_tokens(&tokens, target_len);
        } else {
            let max_prompt = n_ctx.saturating_sub(args.decode_tokens).max(1);
            if tokens.len() > max_prompt {
                tokens.truncate(max_prompt);
            }
        }
        tokens
    };

    if prompt_tokens.len().saturating_add(args.decode_tokens) > n_ctx {
        anyhow::bail!(
            "prompt ({}) + decode_tokens ({}) exceeds context window ({n_ctx})",
            prompt_tokens.len(),
            args.decode_tokens
        );
    }

    let prompt_sha256 = sha256_u32_le(&prompt_tokens);
    let teacher_forced = loaded_ref
        .as_ref()
        .map(|r| r.trace.decode_tokens.as_slice());

    let runs = args.runs.max(1);
    let warmup_runs = if runs > 1 { 1 } else { 0 };
    let measured_runs = runs - warmup_runs;

    let mut prefill_tps_samples = Vec::with_capacity(measured_runs);
    let mut decode_tps_samples = Vec::with_capacity(measured_runs);
    let mut ttft_ms_samples = Vec::with_capacity(measured_runs);
    let mut total_ms_samples = Vec::with_capacity(measured_runs);
    let mut host_sessions = Vec::with_capacity(runs);
    let mut device_sessions = Vec::with_capacity(runs);
    let mut device_mem_supported = true;
    let mut cpu_fallback_count: Option<usize> = None;

    let mut captured_logits: Option<Vec<Vec<f32>>> = None;
    let mut captured_greedy: Option<Vec<u32>> = None;
    let mut effective_kv: Option<KvCacheType> = None;
    let mut fail_reasons = Vec::new();
    let mut probe_non_finite_rows = 0usize;

    for run_idx in 0..runs {
        let is_warmup = warmup_runs > 0 && run_idx == 0;
        let is_first_measured = run_idx == warmup_runs;
        let probe = engine.verify_probe_run(
            &prompt_tokens,
            args.decode_tokens,
            teacher_forced,
            is_first_measured,
        )?;
        probe_non_finite_rows += non_finite_logit_rows(&probe.logits);
        if let Some(reason) = probe_non_finite_failure(run_idx, is_warmup, &probe.logits) {
            fail_reasons.push(reason);
        }
        if is_first_measured {
            cpu_fallback_count = probe.cpu_fallback_delta;
        }
        if effective_kv.is_none() {
            effective_kv = probe.effective_kv_cache_type;
        }
        if !is_warmup {
            prefill_tps_samples.push(probe.prefill_tps);
            decode_tps_samples.push(probe.decode_tps);
            ttft_ms_samples.push(probe.ttft_ms);
            total_ms_samples.push(probe.total_ms);
        }
        if run_idx + 1 == runs {
            captured_logits = Some(probe.logits);
            captured_greedy = Some(probe.greedy_tokens);
        }
        host_sessions.push(sample_host_memory_kib());
        if device_mem_supported {
            match sample_device_memory_bytes(engine.dense_device()) {
                Some(used_bytes) => device_sessions.push(DeviceMemorySample { used_bytes }),
                None => {
                    device_mem_supported = false;
                    device_sessions.clear();
                }
            }
        }
    }

    let candidate_logits = captured_logits.expect("at least one probe run");
    let greedy_tokens = captured_greedy.expect("at least one probe run");
    let greedy_sha256 = sha256_u32_le(&greedy_tokens);
    // What the probe actually fed during decode: teacher-forced reference
    // tokens when `--ref` is active, otherwise the greedy trace.
    let trace_decode_tokens = reference_trace_tokens(teacher_forced, &greedy_tokens).to_vec();

    let effective_kv_type = effective_kv.unwrap_or(args.load.kv_cache_type);
    let kv_cache_type_str = kv_cache_type_label(effective_kv_type).to_string();

    // Optional PPL scoring on the target device before dropping the device engine.
    let mut ppl_corpus_sha256: Option<String> = None;
    let mut ppl_corpus_tokens: Option<usize> = None;
    let ppl = if args.no_ppl {
        None
    } else {
        let ppl_text = match &args.ppl_file {
            Some(p) => fs::read_to_string(p)
                .map_err(|e| anyhow::anyhow!("reading ppl file {}: {e}", p.display()))?,
            None => DEFAULT_PPL_CORPUS.to_string(),
        };
        let ppl_tokens = engine.tokenize(&ppl_text, false)?;
        if ppl_tokens.len() < 2 {
            anyhow::bail!(
                "PPL corpus produced fewer than 2 tokens ({})",
                ppl_tokens.len()
            );
        }
        // `Engine::perplexity` bounds the rows materialised per pass through
        // `SCORE_ROWS_PER_PASS`; score the whole corpus in n_ctx-wide windows.
        ppl_corpus_sha256 = Some(sha256_u32_le(&ppl_tokens));
        ppl_corpus_tokens = Some(ppl_tokens.len());
        let window = ppl_tokens.len().clamp(2, n_ctx.max(2));
        let acc = engine.perplexity(&ppl_tokens, window)?;
        let non_finite = acc.skipped();
        if non_finite > 0 {
            fail_reasons.push(format!("ppl non_finite={non_finite} (must be 0)"));
        }
        let nll_mean = acc.mean_nll().unwrap_or(0.0);
        let perplexity = acc.perplexity().unwrap_or(0.0);
        if !nll_mean.is_finite() || !perplexity.is_finite() {
            fail_reasons.push("ppl produced non-finite summary value".to_string());
        }
        Some(PplSummary {
            tokens_scored: acc.scored(),
            nll_mean,
            perplexity,
            non_finite,
        })
    };

    // Optional internal mode-invariance checks on the target device.
    let mut mode_checks = if args.check_modes {
        let raw_checks = engine.verify_mode_checks(&prompt_tokens, args.decode_tokens)?;
        let mut out = Vec::with_capacity(raw_checks.len() + 1);
        for c in raw_checks {
            if c.status == "failed" {
                let reason = if c.reasons.is_empty() {
                    format!("mode check '{}' failed", c.name)
                } else {
                    format!("mode check '{}' failed: {}", c.name, c.reasons.join("; "))
                };
                fail_reasons.push(reason);
            }
            out.push(ModeCheckResult {
                name: c.name,
                status: c.status,
                metrics: c.metrics,
                reasons: c.reasons,
            });
        }
        out
    } else {
        Vec::new()
    };

    // Explicitly drop the device engine BEFORE running fresh eager/graph loads
    // for `cuda_graph_vs_eager` or loading CPU for `--compare-cpu`, so two full
    // model instances never coexist in memory.
    drop(engine);

    // `cuda_graph_vs_eager` must load fresh `Engine` instances sequentially so
    // `Weights::with_megakernel()` runs under each `with_cuda_graph` override
    // instead of reusing `self.weights_template` via `new_session()`.
    if args.check_modes {
        let graph_check = run_cuda_graph_vs_eager(
            &args,
            &backend_resolved,
            &prompt_tokens,
        )?;
        if graph_check.status == "failed" {
            let reason = if graph_check.reasons.is_empty() {
                "mode check 'cuda_graph_vs_eager' failed".to_string()
            } else {
                format!(
                    "mode check 'cuda_graph_vs_eager' failed: {}",
                    graph_check.reasons.join("; ")
                )
            };
            fail_reasons.push(reason);
        }
        let insert_at = usize::from(!mode_checks.is_empty());
        mode_checks.insert(insert_at, graph_check);
    }

    // Obtain reference logits (saved ref or in-process CPU pass).
    let (reference_kind, ref_backend, ref_logits_opt, ref_targets_opt) =
        if let Some(ref_data) = loaded_ref {
            (
                "saved_ref".to_string(),
                Some(ref_data.meta.backend_resolved),
                Some(ref_data.logits),
                Some(ref_data.trace.decode_tokens),
            )
        } else if args.compare_cpu {
            let mut cpu_load = args.load.clone();
            cpu_load.device = DeviceArg::Cpu;
            cpu_load.kv_cache_type = KvCacheType::F32;
            cpu_load.expert_cache_device = None;
            cpu_load.overflow_expert_cache_device = None;
            cpu_load.vram_expert_cache = ExpertCacheSizeArg::MiB(0);
            cpu_load.overflow_vram_expert_cache = ExpertCacheSizeArg::MiB(0);
            cpu_load.expert_placement = ExpertPlacement::Auto;
            let cpu_engine = load_engine(&args.model, &cpu_load)?;
            let cpu_probe = cpu_engine.verify_probe_run(
                &prompt_tokens,
                args.decode_tokens,
                Some(&greedy_tokens),
                false,
            )?;
            drop(cpu_engine);
            (
                "cpu_in_process".to_string(),
                Some("cpu".to_string()),
                Some(cpu_probe.logits),
                Some(greedy_tokens.clone()),
            )
        } else {
            ("none".to_string(), None, None, None)
        };

    let profile_name = args.profile.unwrap_or_else(|| {
        infer_profile(
            &reference_kind,
            ref_backend.as_deref(),
            &backend_resolved,
            effective_kv_type,
            is_moe,
        )
    });

    let logit_metrics = if let Some(ref_logits) = &ref_logits_opt {
        if ref_logits.len() != candidate_logits.len() {
            fail_reasons.push(format!(
                "logit row count mismatch: ref={} candidate={}",
                ref_logits.len(),
                candidate_logits.len()
            ));
            None
        } else {
            let mut acc = LogitAccumulator::new();
            for (i, (r, c)) in ref_logits.iter().zip(candidate_logits.iter()).enumerate() {
                let target = ref_targets_opt.as_ref().and_then(|t| t.get(i).copied());
                if let Err(e) = acc.push_row(r, c, target) {
                    fail_reasons.push(format!("row {i}: {e}"));
                }
            }
            let mut metrics = acc.finish();
            // Preserve non-finite rows observed in any probe run (including
            // warmup) so downstream gates cannot miss them.
            if probe_non_finite_rows > metrics.non_finite_candidate {
                metrics.non_finite_candidate = probe_non_finite_rows;
            }
            if let GateVerdict::Fail { mut reasons } =
                evaluate_logits(&metrics, &ToleranceProfile::for_name(profile_name))
            {
                fail_reasons.append(&mut reasons);
            }
            Some(metrics)
        }
    } else {
        // Non-finite logits were validated for every probe run above.
        None
    };

    // Save the reference directory only after the comparison has run, and only
    // for a passing candidate, so `--ref`/`--save-ref` on the same directory
    // cannot overwrite a baseline with a failing run.  `save_reference` writes
    // each file atomically.
    if fail_reasons.is_empty() {
        if let Some(save_dir) = &args.save_ref {
            save_reference(
                save_dir,
                &RefMeta {
                    schema_version: SCHEMA_VERSION,
                    backend_resolved: backend_resolved.clone(),
                    device_name: device_name.clone(),
                    model_name: model_name.clone(),
                    model_bytes,
                    vocab_size,
                    prompt_sha256: prompt_sha256.clone(),
                    prompt_token_count: prompt_tokens.len(),
                    decode_token_count: trace_decode_tokens.len(),
                    kv_cache_type: kv_cache_type_str.clone(),
                },
                &RefTrace {
                    prompt_tokens: prompt_tokens.clone(),
                    decode_tokens: trace_decode_tokens.clone(),
                },
                &candidate_logits,
            )?;
        }
    }

    let verdict = if fail_reasons.is_empty() {
        "pass".to_string()
    } else {
        "fail".to_string()
    };

    let private_rss_growth_kib = host_rss_growth_kib(&host_sessions, warmup_runs);
    let device_memory_bytes = if device_mem_supported && !device_sessions.is_empty() {
        let monotonic_growth_bytes = device_monotonic_growth_bytes(&device_sessions, warmup_runs);
        Some(DeviceMemoryReport {
            sessions: device_sessions,
            monotonic_growth_bytes,
        })
    } else {
        None
    };

    let report = VerifyReport {
        schema_version: SCHEMA_VERSION,
        metadata: VerifyMetadata {
            binary_sha256: current_exe_sha256(),
            host_os: std::env::consts::OS.to_string(),
            host_arch: std::env::consts::ARCH.to_string(),
            backend_resolved,
            device_name,
            model_name,
            model_bytes,
            load_options: VerifyLoadOptions {
                n_ctx: n_ctx as u32,
                kv_cache_type: kv_cache_type_str,
                prefill_chunk,
                expert_placement: expert_placement_label(args.load.expert_placement).to_string(),
                vram_expert_cache: vram_cache_label(args.load.vram_expert_cache),
                cuda_graph,
                max_decode_batch,
            },
            prompt_sha256,
            prompt_tokens: prompt_tokens.len(),
            decode_tokens: args.decode_tokens,
            ppl_sha256: ppl_corpus_sha256,
            ppl_tokens: ppl_corpus_tokens,
        },
        correctness: VerifyCorrectness {
            reference_kind,
            profile: profile_name.as_str().to_string(),
            logit_metrics,
            greedy_tokens,
            greedy_sha256,
            ppl,
            mode_checks,
            verdict,
            fail_reasons,
        },
        performance: VerifyPerformance {
            warmup_runs,
            measured_runs,
            prefill_tps: MetricSummary::from_samples(prefill_tps_samples),
            decode_tps: MetricSummary::from_samples(decode_tps_samples),
            ttft_ms: MetricSummary::from_samples(ttft_ms_samples),
            total_ms: MetricSummary::from_samples(total_ms_samples),
            host_memory_kib: HostMemoryReport {
                sessions: host_sessions,
                private_rss_growth_kib,
            },
            device_memory_bytes,
            cpu_fallback_count,
        },
    };

    let json = serde_json::to_string_pretty(&report)?;
    if let Some(out_path) = &args.output {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(out_path, &json)?;
    }

    if args.json {
        println!("{json}");
    } else {
        print_summary(&report);
    }

    Ok(report)
}

impl MetricSummary {
    fn from_samples(samples: Vec<f64>) -> Self {
        if samples.is_empty() {
            return Self {
                samples,
                median: 0.0,
                min: 0.0,
                max: 0.0,
                iqr: 0.0,
            };
        }
        let mut sorted = samples.clone();
        sorted.sort_by(f64::total_cmp);
        let min = sorted[0];
        let max = sorted[sorted.len() - 1];
        let median = percentile(&sorted, 0.5);
        let q25 = percentile(&sorted, 0.25);
        let q75 = percentile(&sorted, 0.75);
        Self {
            samples,
            median,
            min,
            max,
            iqr: (q75 - q25).max(0.0),
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }
}

fn run_cuda_graph_vs_eager(
    args: &VerifyArgs,
    backend_resolved: &str,
    prompt_tokens: &[u32],
) -> anyhow::Result<ModeCheckResult> {
    #[cfg(feature = "cuda")]
    {
        if backend_resolved != "cuda" {
            return Ok(ModeCheckResult {
                name: "cuda_graph_vs_eager".to_string(),
                status: "unsupported".to_string(),
                metrics: None,
                reasons: vec!["active device is not CUDA".to_string()],
            });
        }
        let same_backend_profile = ProfileName::ExactSameBackend;
        let (eager, steps) = crate::quantized_qwen::with_cuda_graph(false, || -> anyhow::Result<_> {
            let eager_engine = load_engine(&args.model, &args.load)?;
            let steps = args
                .decode_tokens
                .min(8)
                .min((eager_engine.n_ctx() as usize).saturating_sub(prompt_tokens.len()));
            let probe = eager_engine.verify_probe_run(prompt_tokens, steps, None, false)?;
            drop(eager_engine);
            Ok((probe, steps))
        })?;
        let graph = crate::quantized_qwen::with_cuda_graph(true, || -> anyhow::Result<_> {
            let graph_engine = load_engine(&args.model, &args.load)?;
            let probe = graph_engine.verify_probe_run(
                prompt_tokens,
                steps,
                Some(&eager.greedy_tokens),
                false,
            )?;
            drop(graph_engine);
            Ok(probe)
        })?;
        if let Some(reasons) = graph_probe_non_finite_failure(&eager.logits, &graph.logits) {
            return Ok(ModeCheckResult {
                name: "cuda_graph_vs_eager".to_string(),
                status: "failed".to_string(),
                metrics: None,
                reasons,
            });
        }
        if let Some((status, reason)) = graph_activity_failure(
            graph.cuda_graph_attached,
            graph.cuda_graph_replays,
            graph.cuda_graph_captures,
            steps,
        ) {
            return Ok(ModeCheckResult {
                name: "cuda_graph_vs_eager".to_string(),
                status: status.to_string(),
                metrics: None,
                reasons: vec![reason],
            });
        }
        let mut acc = LogitAccumulator::new();
        let mut extra = Vec::new();
        for (i, (r, c)) in eager.logits.iter().zip(graph.logits.iter()).enumerate() {
            if let Err(e) = acc.push_row(r, c, eager.greedy_tokens.get(i).copied()) {
                extra.push(e.to_string());
            }
        }
        let metrics = acc.finish();
        let (status, mut reasons) = match evaluate_logits(
            &metrics,
            &ToleranceProfile::for_name(same_backend_profile),
        ) {
            GateVerdict::Pass if extra.is_empty() => ("passed", Vec::new()),
            GateVerdict::Pass => ("failed", Vec::new()),
            GateVerdict::Fail { reasons } => ("failed", reasons),
        };
        reasons.extend(extra);
        Ok(ModeCheckResult {
            name: "cuda_graph_vs_eager".to_string(),
            status: status.to_string(),
            metrics: Some(metrics),
            reasons,
        })
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (args, backend_resolved, prompt_tokens);
        Ok(ModeCheckResult {
            name: "cuda_graph_vs_eager".to_string(),
            status: "unsupported".to_string(),
            metrics: None,
            reasons: vec!["CUDA feature not compiled in".to_string()],
        })
    }
}

/// Failure reasons when the eager or graph probe used by
/// `cuda_graph_vs_eager` produced non-finite logits.
///
/// Checked before graph-activity classification so a probe that is too short
/// or does not attach a graph cannot mask invalid output as `unsupported`.
pub fn graph_probe_non_finite_failure(
    eager_logits: &[Vec<f32>],
    graph_logits: &[Vec<f32>],
) -> Option<Vec<String>> {
    let mut reasons = Vec::new();
    for (label, logits) in [("eager", eager_logits), ("graph", graph_logits)] {
        let rows = non_finite_logit_rows(logits);
        if rows > 0 {
            reasons.push(format!(
                "{label} probe produced non_finite={rows} row(s) (must be 0)"
            ));
        }
    }
    (!reasons.is_empty()).then_some(reasons)
}

/// Decide whether the CUDA graph comparison actually exercised a graph.
///
/// Returns `Some((status, reason))` when no graph attached (`unsupported`) or
/// an attached graph neither replayed nor launched from a successful capture
/// during the probe (`failed`). A probe too short to warm up, capture, and
/// launch a graph is `unsupported` rather than a failure.
pub fn graph_activity_failure(
    attached: bool,
    replays: usize,
    captures: usize,
    decode_steps: usize,
) -> Option<(&'static str, String)> {
    if !attached {
        return Some((
            "unsupported",
            "CUDA graph did not attach for this model/configuration".to_string(),
        ));
    }
    if replays == 0 && captures == 0 {
        if decode_steps < 3 {
            return Some((
                "unsupported",
                format!(
                    "decode probe too short ({decode_steps} step(s)) to warm up, capture, and launch a CUDA graph"
                ),
            ));
        }
        return Some((
            "failed",
            format!(
                "CUDA graph attached but launched 0 times across {decode_steps} decode step(s)"
            ),
        ));
    }
    None
}

fn infer_profile(
    reference_kind: &str,
    ref_backend: Option<&str>,
    cand_backend: &str,
    kv_cache_type: KvCacheType,
    is_moe: bool,
) -> ProfileName {
    if reference_kind == "none" {
        return ProfileName::ExactSameBackend;
    }
    let same_backend = ref_backend == Some(cand_backend);
    match kv_cache_type {
        KvCacheType::F16 => ProfileName::CompressedKvF16,
        KvCacheType::Q8 => ProfileName::CompressedKvQ8,
        KvCacheType::F32 if same_backend => ProfileName::ExactSameBackend,
        KvCacheType::F32 if is_moe => ProfileName::MoeCrossBackend,
        KvCacheType::F32 => ProfileName::CrossBackendF32,
    }
}

fn backend_label(device: &Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        #[cfg(feature = "cuda")]
        Device::Cuda(_) => "cuda",
        #[cfg(feature = "metal")]
        Device::Metal(_) => "metal",
        #[cfg(feature = "opencl")]
        Device::OpenCl(_) => "opencl",
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => "vulkan",
        #[cfg(feature = "sycl")]
        Device::Sycl(_) => "sycl",
        #[cfg(not(all(
            feature = "cuda",
            feature = "metal",
            feature = "opencl",
            feature = "vulkan",
            feature = "sycl"
        )))]
        _ => "unknown",
    }
}

fn device_display_name(device: &Device) -> String {
    if let Some(name) = engine_device::adapter_name(device) {
        return name;
    }
    match device {
        Device::Cpu => "cpu".to_string(),
        other => format!("{:?}", other.location()),
    }
}

fn kv_cache_type_label(ty: KvCacheType) -> &'static str {
    match ty {
        KvCacheType::F32 => "f32",
        KvCacheType::F16 => "f16",
        KvCacheType::Q8 => "q8",
    }
}

fn expert_placement_label(p: ExpertPlacement) -> &'static str {
    match p {
        ExpertPlacement::Auto => "auto",
        ExpertPlacement::Device => "device",
        ExpertPlacement::Host => "host",
    }
}

fn vram_cache_label(v: ExpertCacheSizeArg) -> String {
    match v {
        ExpertCacheSizeArg::Auto => "auto".to_string(),
        ExpertCacheSizeArg::MiB(m) => m.to_string(),
    }
}

fn resize_tokens(tokens: &[u32], target_len: usize) -> Vec<u32> {
    if tokens.len() >= target_len {
        tokens[..target_len].to_vec()
    } else {
        tokens.iter().copied().cycle().take(target_len).collect()
    }
}

fn sha256_u32_le(ids: &[u32]) -> String {
    let mut h = Sha256::new();
    for &id in ids {
        h.update(id.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

/// Tokens to record in a saved reference trace: the teacher-forced tokens the
/// probe actually fed when `--ref` supplied them, otherwise the greedy trace.
pub fn reference_trace_tokens<'a>(
    teacher_forced: Option<&'a [u32]>,
    greedy: &'a [u32],
) -> &'a [u32] {
    teacher_forced.unwrap_or(greedy)
}

/// Number of logit rows containing a non-finite value.
fn non_finite_logit_rows(logits: &[Vec<f32>]) -> usize {
    logits
        .iter()
        .filter(|row| !row.iter().all(|v| v.is_finite()))
        .count()
}

/// Failure reason when a probe run (warmup or measured) produced non-finite
/// logits.  Every run is validated so a warmup NaN cannot be masked by a clean
/// final run.
pub fn probe_non_finite_failure(
    run_idx: usize,
    is_warmup: bool,
    logits: &[Vec<f32>],
) -> Option<String> {
    let rows = non_finite_logit_rows(logits);
    if rows == 0 {
        return None;
    }
    let kind = if is_warmup { "warmup" } else { "measured" };
    Some(format!(
        "non_finite_candidate={rows} in run {run_idx} ({kind}) (must be 0)"
    ))
}

fn current_exe_sha256() -> String {
    let Ok(exe) = std::env::current_exe() else {
        return String::new();
    };
    let Ok(file) = File::open(exe) else {
        return String::new();
    };
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(_) => return String::new(),
        }
    }
    format!("{:x}", hasher.finalize())
}

fn save_reference(
    dir: &Path,
    meta: &RefMeta,
    trace: &RefTrace,
    logits: &[Vec<f32>],
) -> anyhow::Result<()> {
    fs::create_dir_all(dir)?;
    let pid = std::process::id();
    let meta_tmp = dir.join(format!(".meta.json.tmp-{pid}"));
    let trace_tmp = dir.join(format!(".trace.json.tmp-{pid}"));
    let logits_tmp = dir.join(format!(".logits.f32.tmp-{pid}"));
    let result = (|| -> anyhow::Result<()> {
        fs::write(&meta_tmp, serde_json::to_vec_pretty(meta)?)?;
        fs::write(&trace_tmp, serde_json::to_vec_pretty(trace)?)?;
        {
            let mut file = File::create(&logits_tmp)?;
            for row in logits {
                for &val in row {
                    file.write_all(&val.to_le_bytes())?;
                }
            }
            file.sync_all()?;
        }
        // Rename into place only after every file is fully written; meta.json
        // is renamed last as the commit marker.  Each rename is atomic on the
        // same filesystem.
        fs::rename(&logits_tmp, dir.join("logits.f32"))?;
        fs::rename(&trace_tmp, dir.join("trace.json"))?;
        fs::rename(&meta_tmp, dir.join("meta.json"))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&meta_tmp);
        let _ = fs::remove_file(&trace_tmp);
        let _ = fs::remove_file(&logits_tmp);
    }
    result
}

fn load_reference(dir: &Path, expected_decode_tokens: usize) -> anyhow::Result<LoadedRef> {
    let meta: RefMeta = serde_json::from_str(&fs::read_to_string(dir.join("meta.json"))?)?;
    let trace: RefTrace = serde_json::from_str(&fs::read_to_string(dir.join("trace.json"))?)?;
    if trace.decode_tokens.len() != expected_decode_tokens {
        anyhow::bail!(
            "reference trace has {} decode_tokens, but --decode-tokens is {expected_decode_tokens}",
            trace.decode_tokens.len()
        );
    }
    let expected_rows = 1 + trace.decode_tokens.len();
    let expected_elems = expected_rows
        .checked_mul(meta.vocab_size)
        .ok_or_else(|| anyhow::anyhow!("reference logits dimensions overflow"))?;
    let expected_bytes = expected_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| anyhow::anyhow!("reference logits byte length overflow"))?;
    let bytes = fs::read(dir.join("logits.f32"))?;
    if bytes.len() != expected_bytes {
        anyhow::bail!(
            "reference logits.f32 has {} bytes, expected {expected_bytes} ({expected_rows} x {} x 4)",
            bytes.len(),
            meta.vocab_size
        );
    }
    let mut logits = Vec::with_capacity(expected_rows);
    for row_bytes in bytes.chunks_exact(meta.vocab_size * std::mem::size_of::<f32>()) {
        let mut row = Vec::with_capacity(meta.vocab_size);
        for chunk in row_bytes.chunks_exact(4) {
            row.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        logits.push(row);
    }
    Ok(LoadedRef {
        meta,
        trace,
        logits,
    })
}

fn sample_host_memory_kib() -> HostMemorySample {
    #[cfg(target_os = "linux")]
    {
        let mut rss_anon = 0u64;
        let mut vm_rss = 0u64;
        let mut vm_swap = 0u64;
        if let Ok(text) = fs::read_to_string("/proc/self/status") {
            for line in text.lines() {
                if let Some((key, rest)) = line.split_once(':') {
                    let val = rest
                        .split_whitespace()
                        .next()
                        .and_then(|s| s.parse::<u64>().ok());
                    if let Some(v) = val {
                        match key.trim() {
                            "RssAnon" => rss_anon = v,
                            "VmRSS" => vm_rss = v,
                            "VmSwap" => vm_swap = v,
                            _ => {}
                        }
                    }
                }
            }
        }
        HostMemorySample {
            rss_anon,
            vm_rss,
            vm_swap,
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        HostMemorySample {
            rss_anon: 0,
            vm_rss: 0,
            vm_swap: 0,
        }
    }
}

fn host_rss_growth_kib(sessions: &[HostMemorySample], warmup_runs: usize) -> u64 {
    let slice = if sessions.len() > warmup_runs + 1 {
        &sessions[warmup_runs..]
    } else {
        sessions
    };
    match (slice.first(), slice.last()) {
        (Some(first), Some(last)) => last.rss_anon.saturating_sub(first.rss_anon),
        _ => 0,
    }
}

fn device_monotonic_growth_bytes(sessions: &[DeviceMemorySample], warmup_runs: usize) -> u64 {
    let slice = if sessions.len() > warmup_runs + 1 {
        &sessions[warmup_runs..]
    } else {
        sessions
    };
    match (slice.first(), slice.last()) {
        (Some(first), Some(last)) => last.used_bytes.saturating_sub(first.used_bytes),
        _ => 0,
    }
}

fn sample_device_memory_bytes(device: &Device) -> Option<u64> {
    if device.is_cpu() {
        return None;
    }
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        return crate::placement::device_memory_info(device)
            .map(|(free, total)| total.saturating_sub(free));
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(bytes) = sample_drm_resident_vram_bytes() {
            return Some(bytes);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn parse_drm_vram_value(rest: &str) -> Option<u64> {
    let mut parts = rest.split_whitespace();
    let num = parts.next()?.parse::<u64>().ok()?;
    let mult = match parts.next() {
        Some("KiB") => 1024u64,
        Some("MiB") => 1024 * 1024,
        Some("GiB") => 1024 * 1024 * 1024,
        _ => 1,
    };
    Some(num.saturating_mul(mult))
}

#[cfg(target_os = "linux")]
fn parse_drm_resident_vram_bytes<'a>(texts: impl IntoIterator<Item = &'a str>) -> Option<u64> {
    use std::collections::HashMap;
    // Per client: (max from drm-resident-vram:, max from drm-resident-vram0:).
    // Prefer drm-resident-vram: whenever present for a client to avoid double counting.
    let mut by_client: HashMap<String, (Option<u64>, Option<u64>)> = HashMap::new();
    for text in texts {
        let mut client_id: Option<String> = None;
        let mut vram_bytes: Option<u64> = None;
        let mut vram0_bytes: Option<u64> = None;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("drm-client-id:") {
                client_id = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("drm-resident-vram:") {
                vram_bytes = parse_drm_vram_value(rest);
            } else if let Some(rest) = line.strip_prefix("drm-resident-vram0:") {
                vram0_bytes = parse_drm_vram_value(rest);
            }
        }
        if let Some(id) = client_id {
            if vram_bytes.is_some() || vram0_bytes.is_some() {
                let slot = by_client.entry(id).or_insert((None, None));
                if let Some(b) = vram_bytes {
                    slot.0 = Some(slot.0.map_or(b, |prev| prev.max(b)));
                }
                if let Some(b) = vram0_bytes {
                    slot.1 = Some(slot.1.map_or(b, |prev| prev.max(b)));
                }
            }
        }
    }
    (!by_client.is_empty()).then(|| {
        by_client
            .values()
            .filter_map(|(vram, vram0)| vram.or(*vram0))
            .sum()
    })
}

#[cfg(target_os = "linux")]
fn sample_drm_resident_vram_bytes() -> Option<u64> {
    let entries = fs::read_dir("/proc/self/fdinfo").ok()?;
    let texts: Vec<String> = entries
        .flatten()
        .filter_map(|entry| fs::read_to_string(entry.path()).ok())
        .collect();
    parse_drm_resident_vram_bytes(texts.iter().map(String::as_str))
}

fn print_summary(report: &VerifyReport) {
    println!(
        "verify verdict={} backend={} device={} profile={} ref={}",
        report.correctness.verdict,
        report.metadata.backend_resolved,
        report.metadata.device_name,
        report.correctness.profile,
        report.correctness.reference_kind,
    );
    println!(
        "prompt={} tok  decode={} tok  prefill={:.1} t/s  decode={:.1} t/s  ttft={:.2} ms",
        report.metadata.prompt_tokens,
        report.metadata.decode_tokens,
        report.performance.prefill_tps.median,
        report.performance.decode_tps.median,
        report.performance.ttft_ms.median,
    );
    if let Some(ppl) = &report.correctness.ppl {
        println!(
            "ppl={:.4}  nll_mean={:.4}  scored={}  non_finite={}",
            ppl.perplexity, ppl.nll_mean, ppl.tokens_scored, ppl.non_finite
        );
    }
    if let Some(m) = &report.correctness.logit_metrics {
        println!(
            "logits rows={} kl_max={:.3e} js_mean={:.3e} cos_min={:.6} top1={:.3} non_finite={}/{}",
            m.rows_scored,
            m.kl_div_max,
            m.js_div_mean,
            m.cosine_sim_min,
            m.top1_agree_rate,
            m.non_finite_reference,
            m.non_finite_candidate,
        );
    }
    if !report.correctness.fail_reasons.is_empty() {
        for r in &report.correctness.fail_reasons {
            eprintln!("fail: {r}");
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::{
        graph_activity_failure, graph_probe_non_finite_failure, non_finite_logit_rows,
        parse_drm_resident_vram_bytes, probe_non_finite_failure, reference_trace_tokens,
    };

    #[test]
    fn drm_fdinfo_matches_vram_and_vram0_without_double_counting() {
        let texts = [
            "drm-client-id:\t1\ndrm-resident-vram:\t10 MiB\ndrm-resident-vram0:\t4 MiB\n",
            "drm-client-id:\t2\ndrm-resident-vram0:\t2048 KiB\n",
            "drm-client-id:\t2\ndrm-resident-vram:\t3 MiB\n",
            "drm-client-id:\t3\ndrm-resident-vram0:\t512 KiB\n",
        ];
        let got = parse_drm_resident_vram_bytes(texts).unwrap();
        let expected = 10 * 1024 * 1024 + 3 * 1024 * 1024 + 512 * 1024;
        assert_eq!(got, expected);
    }

    #[test]
    fn saved_reference_trace_prefers_teacher_forced_tokens() {
        let greedy = [1u32, 2, 3];
        let teacher = [9u32, 8, 7];
        assert_eq!(reference_trace_tokens(Some(&teacher), &greedy), &teacher);
        assert_eq!(reference_trace_tokens(None, &greedy), &greedy);
    }

    #[test]
    fn probe_validation_flags_non_finite_in_warmup_and_measured_runs() {
        assert_eq!(non_finite_logit_rows(&[vec![0.0, 1.0]]), 0);
        let warmup_nan = vec![vec![0.0f32, f32::NAN]];
        let reason =
            probe_non_finite_failure(0, true, &warmup_nan).expect("warmup NaN must be flagged");
        assert!(reason.contains("warmup"), "reason: {reason}");
        let measured_inf = vec![vec![0.0f32, f32::INFINITY]];
        let reason = probe_non_finite_failure(1, false, &measured_inf)
            .expect("measured Inf must be flagged");
        assert!(reason.contains("measured"), "reason: {reason}");
        assert!(probe_non_finite_failure(1, false, &[vec![0.0, 1.0]]).is_none());
    }

    #[test]
    fn graph_check_requires_attach_and_replay() {
        // No graph attached (e.g. Llama ignores the toggle, or Qwen try_new
        // returned None): never report passed.
        assert_eq!(
            graph_activity_failure(false, 0, 0, 8).map(|(status, _)| status),
            Some("unsupported")
        );
        // Attached but never launched during a full probe: fail.
        assert_eq!(
            graph_activity_failure(true, 0, 0, 8).map(|(status, _)| status),
            Some("failed")
        );
        // Too short to warm up, capture, and launch: unsupported.
        assert_eq!(
            graph_activity_failure(true, 0, 0, 2).map(|(status, _)| status),
            Some("unsupported")
        );
        // Active graph attached and replayed: proceed with parity check.
        assert!(graph_activity_failure(true, 6, 0, 8).is_none());
        // Recapture-only probe: graph launches on capture without replaying.
        assert!(graph_activity_failure(true, 0, 2, 3).is_none());
    }

    #[test]
    fn graph_comparison_flags_non_finite_in_either_probe() {
        let finite = vec![vec![0.0f32, 1.0]];
        assert!(graph_probe_non_finite_failure(&finite, &finite).is_none());
        let graph_nan = vec![vec![0.0f32, f32::NAN]];
        let reasons =
            graph_probe_non_finite_failure(&finite, &graph_nan).expect("graph NaN must fail");
        assert!(
            reasons.iter().any(|r| r.contains("graph")),
            "reasons: {reasons:?}"
        );
        let eager_inf = vec![vec![f32::INFINITY, 0.0]];
        let reasons =
            graph_probe_non_finite_failure(&eager_inf, &finite).expect("eager Inf must fail");
        assert!(
            reasons.iter().any(|r| r.contains("eager")),
            "reasons: {reasons:?}"
        );
    }
}
