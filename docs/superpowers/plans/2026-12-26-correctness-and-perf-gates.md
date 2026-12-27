# Cross-Backend Correctness Metrics & Performance Regression Gates Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the two-tier correctness metrics and performance regression gate suite — shared `src/correctness.rs` math core, upgraded `tests/backend_matrix.rs` across all 6 backends/7 arches/8 modes, `joshua verify` CLI subcommand, and stdlib `scripts/regression_gate.py` comparator wired into CI.

**Architecture:** Tier 1 evaluates synthetic `tests/common` GGUF fixtures through `src/correctness.rs` and emits an explicit pass/fail/skip/unsupported matrix; Tier 2 adds `joshua verify` (reusing `ModelLoadArgs` and `Engine::perplexity`) producing a `schema_version: 1` JSON artifact compared against per-host baselines by a zero-dependency Python 3.10+ gate script returning deterministic exit codes (`0` pass, `1` fail, `2` inconclusive). Scoped thread-local CUDA Graph toggling and effective `KvCacheType` inspection keep parallel tests sound without mutating process-global environment variables or masking silent `F32` fallbacks.

**Tech Stack:** Rust 1.89+, `candle-core`, `serde` / `serde_json` 1, `sha2` 0.10, `clap` 4, Python 3.10+ stdlib (`unittest`, `argparse`, `json`, `statistics`), GitHub Actions (`.github/workflows/ci.yml`).

**Spec:** [docs/superpowers/specs/2026-12-26-correctness-and-perf-gates-design.md](../specs/2026-12-26-correctness-and-perf-gates-design.md)

## Global Constraints

- **Pure-Rust default build (Rust ≥ 1.89):** reuse existing Cargo deps (`sha2 = "0.10"`, `serde_json = "1"`, `clap = "4"`); no new C/C++ or third-party Python dependencies.
- **Bounded memory during `joshua verify`:** reuse `Engine::perplexity` (`crate::ppl::SCORE_ROWS_PER_PASS = 256`); capture probe-position `f32` logits only (last prefill token + `decode_tokens` steps, not full `[seq_len, vocab]`).
- **Shared CLI flags:** `joshua verify` flattens `ModelLoadArgs` (`src/serve_cli.rs:359`).
- **Zero-dependency Python comparator:** `scripts/regression_gate.py` and `scripts/test_regression_gate.py` use Python 3.10+ stdlib only (no `numpy`).
- **Explicit skip/unsupported statuses:** never report `skipped_no_device`, `skipped_not_compiled`, or `unsupported` as `passed`.
- **Unconditional NaN/Inf hard fail:** any non-finite logit or PPL value fails immediately (`exit 1`) and overrides `INCONCLUSIVE`.
- **No process-global env mutation in parallel tests:** use scoped thread-local guards for `kv_compress` and `cuda_graph`.
- **Deterministic exit codes:** `0` = pass (or warn without `--strict`), `1` = fail, `2` = inconclusive / missing or uncompiled requested backend.

## Review Focus

1. **Degenerate / extreme-magnitude logits in `LogitMetrics`** — all-equal rows, `±1e30` values (must not overflow `exp`), zero-norm cosine vectors, and lowest-ID tie-breaking argmax for `greedy_sha256` → pinned in Task 1 (`degenerate_and_extreme_logits`).
2. **Silent `KvCacheType::F32` fallback on unsupported backends/layers** — `SeqKvCache::new_typed` warns and falls back to `F32`; Mode 4 must detect this rather than reporting `passed` → pinned in Task 2 (`device_supports_kv_cache_type_and_effective_type`) and Task 3 (Mode 4 assertion).
3. **Thread-local CUDA Graph override leaking across panic or concurrent tests** — RAII guard must restore the prior value on unwind → pinned in Task 2 (`with_cuda_graph_restores_on_panic`).
4. **`joshua verify` exit-code discrimination** — explicit unavailable/uncompiled backend exits `2`, missing model file exits `1`, and numerical/NaN failure exits `1` → pinned in Task 4 (`tests/verify_tests.rs`).
5. **`regression_gate.py` precedence & noise-floor edge cases** — NaN hard-fail overrides `< 2` measured runs (`INCONCLUSIVE`); zero-IQR baseline never divides by zero; baseline with `ppl` vs. candidate with `--no-ppl` exits `2` (not silent pass); `IQR/median > 0.05` warns even when drop is small → pinned in Task 5 (`scripts/test_regression_gate.py`).

---

### Task 1: Shared Correctness Metrics Core (`src/correctness.rs`)

**Files:**
- Create: `src/correctness.rs`
- Modify: `src/lib.rs` (add `pub mod correctness;`)

**Interfaces:**
- Consumes: `crate::ppl::nll(&[f32], u32) -> Option<f64>`, `sha2::{Digest, Sha256}`, `serde::{Deserialize, Serialize}`.
- Produces:
  - `pub struct LogitMetrics` (all `Serialize, Deserialize, Debug, Clone, PartialEq`): `rows_scored: usize`, `non_finite_candidate: usize`, `non_finite_reference: usize`, `kl_div_mean: f64`, `kl_div_max: f64`, `js_div_mean: f64`, `js_div_max: f64`, `cosine_sim_min: f64`, `cosine_sim_mean: f64`, `max_abs_diff: f64`, `rms_diff_max: f64`, `top1_agree_rate: f64`, `top5_overlap_rate: f64`, `delta_nll_mean: Option<f64>`, `delta_nll_max: Option<f64>`, `greedy_sha256: String`.
  - `pub struct LogitAccumulator` with `pub fn new() -> Self`, `pub fn push_row(&mut self, reference: &[f32], candidate: &[f32], target: Option<u32>) -> Result<(), &'static str>`, `pub fn finish(self) -> LogitMetrics`.
  - `pub enum ProfileName { ExactSameBackend, BatchedDecodeGpuF32, BatchedDecodeGpuCompressed, CrossBackendF32, CompressedKvF16, CompressedKvQ8, MoeCrossBackend, SyntheticMoeCrossBackend }` (`Serialize, Deserialize, Copy, Clone, Debug, Eq, PartialEq, clap::ValueEnum` with kebab/snake parsing via `as_str()`).
  - `pub struct ToleranceProfile` (`Serialize, Deserialize, Clone, Debug, PartialEq`) with `pub name: ProfileName`, `pub max_abs_diff: Option<f64>`, `pub kl_div_mean: Option<f64>`, `pub kl_div_max: Option<f64>`, `pub js_div_mean: Option<f64>`, `pub cosine_sim_min: Option<f64>`, `pub top1_agree_rate: Option<f64>`, `pub delta_ppl_rel: Option<f64>`, and `pub fn for_name(name: ProfileName) -> Self`.
  - `pub enum GateVerdict { Pass, Fail { reasons: Vec<String> } }` (`Serialize, Deserialize, Clone, Debug, PartialEq`).
  - `pub fn evaluate_logits(metrics: &LogitMetrics, profile: &ToleranceProfile) -> GateVerdict`.

- [ ] **Step 1: Write failing unit tests in `src/correctness.rs` (`#[cfg(test)] mod tests`)**

  Cover:
  - `identical_rows_zero_divergence`: `kl_div_mean == 0.0`, `js_div_mean == 0.0`, `cosine_sim_min == 1.0`, `max_abs_diff == 0.0`, `top1_agree_rate == 1.0`, `top5_overlap_rate == 1.0`, `delta_nll_mean == Some(0.0)`, deterministic `greedy_sha256`.
  - `nan_and_inf_always_fail_every_profile`: inject `f32::NAN` and `f32::INFINITY`; assert `non_finite_candidate > 0` and `evaluate_logits` returns `GateVerdict::Fail` for every `ProfileName` (including `SyntheticMoeCrossBackend`).
  - `degenerate_and_extreme_logits` (Review Focus #1): all-equal `[2.0; 8]`, shifted extreme `[1e30, 1e30 - 1.0, 1e30 - 2.0, ...]`, zero-norm `[0.0; 4]` (cosine defined cleanly as `1.0` if both zero else `0.0`, never `NaN`), and tied argmax `[1.0, 1.0, 0.0]` picks lowest index `0` for `greedy_sha256`.
  - `tolerance_profile_thresholds`: assert `ExactSameBackend` (`max_abs_diff: 1e-4`, `kl_div_max: 1e-6`, `top1_agree_rate: 1.0`), `BatchedDecodeGpuF32` (`1e-3`, `1e-4`, `cosine_sim_min: 0.999`), `BatchedDecodeGpuCompressed` (`2e-3`, `1e-4`, `cosine_sim_min: 0.999`), `CrossBackendF32` (`kl: 1e-4/1e-3`, `cosine: 0.999`, `top1: 0.95`, `delta_ppl_rel: 0.001`), `CompressedKvF16` (`1e-3/1e-2`, `0.995`, `0.002`), `CompressedKvQ8` (`5e-3/5e-2`, `0.99`, `0.01`), `MoeCrossBackend` (`js_div_mean: 2e-2`, `cosine: 0.985`, `delta_ppl_rel: 0.015`).

- [ ] **Step 2: Run test to verify it fails**

  Run: `cargo test --lib correctness::`
  Expected: FAIL (`module correctness not found` / unresolved imports).

- [ ] **Step 3: Implement `src/correctness.rs` and export `pub mod correctness;` in `src/lib.rs`**

  - Compute row-wise `log_softmax` in `f64` shifted by row max; `kl_div` = $\sum p_{\mathrm{ref}} (\ln p_{\mathrm{ref}} - \ln p_{\mathrm{cand}})$ clamped to `>= 0.0`; `js_div` = $\tfrac{1}{2} (D_{\mathrm{KL}}(P_{\mathrm{ref}} \| M) + D_{\mathrm{KL}}(P_{\mathrm{cand}} \| M))$ with $M = \tfrac{1}{2}(P_{\mathrm{ref}} + P_{\mathrm{cand}})$.
  - `top5_overlap_rate` = $|T_5(\text{ref}) \cap T_5(\text{cand})| / \min(5, V)$ with lowest-ID tie-break.
  - `delta_nll_*` reuses `crate::ppl::nll` (`cand_nll - ref_nll`, informational-only in `evaluate_logits`).
  - `greedy_sha256` hashes little-endian `u32` candidate argmax IDs across all finite-ref/cand rows.
  - `SyntheticMoeCrossBackend` uses `js_div_mean: Some(0.15)` and `cosine_sim_min: Some(0.85)` explicitly for tiny synthetic router-tie fixtures (never used for real models).
  - Return `Err` on row length mismatch or empty rows.

- [ ] **Step 4: Run test to verify it passes**

  Run: `cargo test --lib correctness::`
  Expected: PASS (all unit tests green).

- [ ] **Step 5: Commit**

  ```bash
  git add src/correctness.rs src/lib.rs
  git commit -m "feat(correctness): add shared LogitMetrics and ToleranceProfile core"
  ```

---

### Task 2: Scoped Hooks for CUDA Graph Toggle & Effective KV Cache Inspection

**Files:**
- Modify: `src/kv_compress.rs`
- Modify: `src/attention/kv_cache.rs:153-179`
- Modify: `src/model.rs`
- Modify: `src/quantized_qwen/cuda_graph.rs:47-49`

**Interfaces:**
- Produces:
  - `pub fn device_supports_kv_cache_type(dev: &candle_core::Device, ty: KvCacheType) -> bool` in `src/kv_compress.rs`.
  - `pub fn effective_kv_cache_type(&self) -> Option<crate::kv_compress::KvCacheType>` on `QuantizedModel` in `src/model.rs` (queries allocated layer-0 `SeqKvCache::cache_type()`, returning `None` if unallocated or architecture does not use `SeqKvCache`).
  - `pub fn with_cuda_graph<T>(enabled: bool, f: impl FnOnce() -> T) -> T` and `pub fn requested() -> bool` in `src/quantized_qwen/cuda_graph.rs` (thread-local `Cell<Option<bool>>` restored via RAII `Drop` guard; consulted before `JOSHUA_CUDA_GRAPH` env var).

- [ ] **Step 1: Write failing unit tests**

  - In `src/kv_compress.rs`: `device_supports_kv_cache_type_cpu_and_feature_matrix` — asserts `F32` supported everywhere, `F16`/`Q8` supported on CPU, and returns `bool` matching `cfg!(feature = ...)`.
  - In `src/quantized_qwen/cuda_graph.rs` (or behind `#[cfg(test)]` in `src/quantized_qwen.rs` if `cuda_graph` is `#[cfg(feature = "cuda")]`): `with_cuda_graph_restores_on_panic` (Review Focus #3) — nests `with_cuda_graph(false, ...)` and `std::panic::catch_unwind(|| with_cuda_graph(true, || panic!("boom")))` and asserts `requested()` restores to `false` then original default.
  - In `src/attention/kv_cache.rs`: `effective_kv_cache_type_matches_requested_on_cpu` — asserts `SeqKvCache::new_typed(..., F16/Q8/F32)?.cache_type()` matches requested type on CPU (Review Focus #2).

- [ ] **Step 2: Run tests to verify they fail**

  Run: `cargo test --lib kv_compress:: && cargo test --lib attention::kv_cache::`
  Expected: FAIL (`device_supports_kv_cache_type` not defined).

- [ ] **Step 3: Implement the three helpers**

  - Extract `device_supports_kv_cache_type` in `src/kv_compress.rs` using the exact predicate from `src/attention/kv_cache.rs:157-166`, and call it from `SeqKvCache::new_typed` (no behavior change, removes duplication).
  - Add `QuantizedModel::effective_kv_cache_type(&self) -> Option<KvCacheType>` delegating to `Session` / `LayerStack` layer-0 KV cache where backed by `SeqKvCache` (returns `None` on `deepseek4` or before first forward pass).
  - Add `CUDA_GRAPH_OVERRIDE: Cell<Option<bool>>` + RAII restore guard + `with_cuda_graph` in `src/quantized_qwen/cuda_graph.rs` (and expose `pub fn with_cuda_graph<T>(enabled: bool, f: impl FnOnce() -> T) -> T` on `src/quantized_qwen.rs` so non-CUDA builds compile it as a clean passthrough `f()`).

- [ ] **Step 4: Run tests to verify they pass**

  Run: `cargo test --lib kv_compress:: && cargo test --lib attention::kv_cache:: && cargo check --release --all-targets --features opencl,vulkan,sycl,distributed`
  Expected: PASS; multi-feature check succeeds with zero errors.

- [ ] **Step 5: Commit**

  ```bash
  git add src/kv_compress.rs src/attention/kv_cache.rs src/model.rs src/quantized_qwen.rs src/quantized_qwen/cuda_graph.rs
  git commit -m "feat(verify): add scoped CUDA Graph toggle and effective KV cache helpers"
  ```

---

### Task 3: Tier 1 — Upgraded Cross-Backend Parity Matrix (`tests/backend_matrix.rs`)

**Files:**
- Modify: `tests/backend_matrix.rs`

**Interfaces:**
- Consumes: `joshua::correctness::{LogitAccumulator, LogitMetrics, ProfileName, ToleranceProfile, GateVerdict, evaluate_logits}` (Task 1); `joshua::kv_compress::{KvCacheType, device_supports_kv_cache_type, with_kv_cache_type}` and `QuantizedModel::effective_kv_cache_type` and `joshua::quantized_qwen::with_cuda_graph` (Task 2); `tests/common` fixture builders.
- Produces: Structured stdout summary table + optional JSON matrix written to `JOSHUA_MATRIX_JSON=<path>` with `CellStatus` (`passed`, `failed`, `skipped_no_device`, `skipped_not_compiled`, `unsupported`).

- [ ] **Step 1: Update `tests/backend_matrix.rs` helpers for explicit `CellStatus`, JSON reporting, and expanded fixtures**

  - Replace loose `assert_spread_close*` with `LogitAccumulator` + `evaluate_logits`.
  - Switch `backend_matrix_parity` to `backends_and_cuda()` and emit `skipped_not_compiled` / `skipped_no_device` rows for any compiled-out or absent backend among `cpu`, `cuda`, `metal`, `vulkan`, `opencl`, `sycl`.
  - Expand `fixtures()` to include: `llama` (`write_tiny_llama_gguf`), `qwen3` (`write_tiny_qwen_gguf(_, "qwen3")`), `qwen3_q4k` (`write_tiny_qwen3_q4k_layers`), `qwen3moe` (`write_tiny_qwen3moe_gguf`), `qwen4exp` (`write_tiny_qwen4exp_merged_gguf(_, false)`), `qwen4exp_dense` (`write_tiny_qwen4exp_dense_gguf`), `deepseek2` (`write_tiny_deepseek2_gguf`), `deepseek4` (`write_tiny_deepseek4_gguf`), `nemotron` (`write_tiny_nemotron_h_gguf`).

- [ ] **Step 2: Add all 8 operational modes**

  1. Short prefill (5 tokens)
  2. Long multi-chunk prefill (200 tokens; single-pass vs. chunk=64, `ExactSameBackend` on CPU and `CrossBackendF32` / `SyntheticMoeCrossBackend` cross-backend)
  3. Teacher-forced decode continuation (6–8 steps)
  4. KV cache compression (`F32`, `F16`, `Q8` via `with_kv_cache_type`): check `device_supports_kv_cache_type` and **assert `model.effective_kv_cache_type() == Some(ty)`** (Review Focus #2); mark `opencl`, `sycl`, and `deepseek4` as `unsupported` rather than `passed`; score compressed runs with `CompressedKvF16` / `CompressedKvQ8`.
  5. Prefix rewind / KV truncation (`prefill(A+B) -> truncate(A) -> decode(C)` vs. fresh `prefill(A+C)`, `ExactSameBackend`); explicitly mark `qwen4exp` and `deepseek4` as `unsupported`.
  6. Batched decode parity (`forward_sequences` on `deepseek4`; `forward_batch_decode` `b=2` and `b=4` vs. serial `b=1` on `qwen3`, `ExactSameBackend` on CPU and `BatchedDecodeGpuF32` on GPU).
  7. CUDA Graph vs. eager parity (CUDA only, `with_cuda_graph(true/false)` on `qwen3` and `qwen4exp`, `ExactSameBackend`; `skipped_not_compiled` / `skipped_no_device` otherwise).
  8. Existing MTP draft rollback & LoRA device isolation tests upgraded to record `LogitMetrics` via `src/correctness.rs`.

- [ ] **Step 3: Run Tier 1 matrix and inspect JSON output**

  Run: `JOSHUA_MATRIX_JSON=/tmp/matrix-cpu.json cargo test --release --test backend_matrix -- --nocapture && python3 -c "import json; d=json.load(open('/tmp/matrix-cpu.json')); assert d['counts']['failed']==0; print(d['counts'])"`
  Expected: PASS; `failed == 0`, explicit `skipped_not_compiled` entries for uncompiled backends, explicit `unsupported` entries for `qwen4exp`/`deepseek4` Mode 5 and `deepseek4` Mode 4. (Run `--features cuda --test backend_matrix` too if on a CUDA host.)

- [ ] **Step 4: Commit**

  ```bash
  git add tests/backend_matrix.rs
  git commit -m "test(matrix): add CUDA, qwen3/qwen4exp/nemotron, 8 modes, and JSON status report"
  ```

---

### Task 4: Tier 2 — Built-In `joshua verify` CLI Subcommand (`src/verify.rs`, `src/main.rs`)

**Files:**
- Create: `src/verify.rs`
- Modify: `src/lib.rs` (add `pub mod verify;`)
- Modify: `src/main.rs` (add `Commands::Verify` variant & dispatch returning explicit process exit code `0`/`1`/`2`)
- Create: `tests/verify_tests.rs`

**Interfaces:**
- Consumes: `src/correctness.rs` (Task 1), `with_cuda_graph` & `effective_kv_cache_type` (Task 2), `ModelLoadArgs` (`src/serve_cli.rs:359`), `Engine::perplexity` (`src/engine.rs:3788`), `crate::ppl::SCORE_ROWS_PER_PASS`.
- Produces:
  - `pub const SCHEMA_VERSION: u32 = 1;`
  - `pub struct VerifyArgs` (`#[command(flatten)] pub load: ModelLoadArgs`, `--runs` default `3`, `--prompt-file`, `--prompt-tokens`, `--decode-tokens` default `32`, `--ppl-file`, `--no-ppl`, `--save-ref <DIR>`, `--ref <DIR>`, `--compare-cpu`, `--check-modes`, `--profile <ProfileName>`, `--output <PATH>`, `--json`).
  - `pub struct VerifyReport` matching spec §5.3 JSON schema (`schema_version: 1`, `metadata`, `correctness`, `performance` with structured `host_memory_kib` & `device_memory_bytes: Option<DeviceMemoryReport>` `{ sessions, monotonic_growth_bytes }`, single-measured-run-delta `cpu_fallback_count: Option<usize>`).
  - `pub fn run(args: VerifyArgs) -> VerifyOutcome` (`VerifyOutcome { report: Option<VerifyReport>, exit_code: i32, error: Option<String> }` where `0` = pass, `1` = correctness/NaN fail or runtime error, `2` = explicitly requested backend unavailable or not compiled in).
  - Reference directory layout: `meta.json`, `trace.json` (`prompt_tokens`, `decode_tokens`), `logits.f32` (little-endian `f32`, `(1 + decode_tokens) * vocab`).

- [ ] **Step 1: Write failing integration tests in `tests/verify_tests.rs`**

  Using `tests/common::write_tiny_qwen_gguf`:
  - `verify_save_and_compare_ref_roundtrip`: run `joshua verify --save-ref <dir> --runs 2 --json`, validate `schema_version == 1` and required keys (`metadata`, `correctness`, `performance`, `host_memory_kib.private_rss_growth_kib`), then rerun with `--ref <dir>` and assert exit `0`, `verdict == "pass"`, `kl_div_max == 0.0`, `top1_agree_rate == 1.0`.
  - `verify_compare_cpu_and_check_modes`: assert exit `0`, `reference_kind == "cpu_in_process"`, and `mode_checks` contains `multi_chunk_prefill` with `status == "passed"`.
  - `verify_detects_injected_divergence_and_nan`: corrupt one `f32` in saved `logits.f32` (first by `+10.0`, then `f32::NAN`), rerun `--ref <dir>`, assert exit `1`, `verdict == "fail"`, and non-empty `fail_reasons`.
  - `verify_exit_codes_for_missing_device_vs_missing_model` (Review Focus #4): pass `--device metal` on a non-metal build (or unavailable explicit device) → assert exit `2`; pass a nonexistent `--model /nope.gguf` → assert exit `1`.

- [ ] **Step 2: Run tests to verify they fail**

  Run: `cargo test --release --test verify_tests`
  Expected: FAIL (`unknown subcommand 'verify'`).

- [ ] **Step 3: Implement `src/verify.rs`, export in `src/lib.rs`, and wire `Commands::Verify` in `src/main.rs`**

  - Before calling `load_engine`, inspect `args.load.device` for an explicit non-`auto`/non-`cpu` backend request; if uncompiled or unavailable, return `exit_code: 2` cleanly without changing `resolve_device`'s existing `JoshuaError::ModelLoad` behavior.
  - Capture bounded probe logits (last prefill token + `decode_tokens` steps) using teacher-forced tokens from `--ref` when present.
  - When `--compare-cpu` is set, complete device runs, PPL, and `--check-modes` first, **drop the device `Engine`**, and only then load the CPU engine for the reference pass (never hold two full models simultaneously).
  - Sample host memory via `/proc/self/status` on Linux (`RssAnon`, `VmRSS`, `VmSwap`; `null`/0 fallback on non-Linux). Sample `device_memory_bytes` per session via `cudaMemGetInfo` used-bytes on CUDA or DRM `drm-resident-vram` when available, else `None`.
  - Capture `cpu_fallback_count` as the **delta over one measured prefill+decode run** (after warmup, excluding PPL, `--check-modes`, and `--compare-cpu`) on Vulkan/OpenCL/SYCL builds, else `None`.
  - Compute `{ samples, median, min, max, iqr }` over non-warmup runs (`run 0` is warmup when `runs > 1`).

- [ ] **Step 4: Run tests to verify they pass**

  Run: `cargo test --release --test verify_tests && cargo check --release --all-targets --features opencl,vulkan,sycl,distributed`
  Expected: PASS (all exit-code, schema, mode-check, and ref roundtrip tests green).

- [ ] **Step 5: Commit**

  ```bash
  git add src/verify.rs src/lib.rs src/main.rs tests/verify_tests.rs
  git commit -m "feat(cli): add joshua verify correctness and perf verification subcommand"
  ```

---

### Task 5: Stdlib Baseline Comparator & CI Integration (`scripts/regression_gate.py`)

**Files:**
- Create: `scripts/regression_gate.py`
- Create: `scripts/test_regression_gate.py`
- Modify: `.github/workflows/ci.yml` (`benchmark-tools` job)

**Interfaces:**
- Consumes: `VerifyReport` JSON schema (`schema_version: 1`) from Task 4.
- Produces: CLI `python3 scripts/regression_gate.py --baseline <path> --candidate <path> [--max-perf-regression 0.07] [--warn-perf-regression 0.03] [--max-rss-growth-kib 4096] [--max-vram-growth-bytes 4194304] [--profile <name>] [--require-correctness] [--allow-cross-backend] [--strict] [--json-out <path>] [--markdown-out <path>]` returning exit `0` (pass/warn), `1` (hard fail, or warn with `--strict`), or `2` (inconclusive).

- [ ] **Step 1: Write failing unit tests in `scripts/test_regression_gate.py` (stdlib `unittest`)**

  Cover:
  - `test_identical_reports_pass`: exit `0`.
  - `test_significant_throughput_drop_fails`: 12% drop with 1% IQR → exit `1`.
  - `test_noisy_throughput_drop_does_not_hard_fail`: 8% drop with 6% IQR (`rel_drop <= 2 * max_iqr_rel`) → exit `0` with noise warning (and `1` with `--strict`).
  - `test_high_jitter_warns_even_with_small_drop` (Review Focus #5): 1% drop with 8% IQR → warning emitted, exit `0` (`1` with `--strict`).
  - `test_zero_iqr_baseline_no_div_by_zero` (Review Focus #5): `iqr == 0.0` with 10% drop → exit `1`; with 0% drop → exit `0`.
  - `test_nan_overrides_inconclusive_run_count` (Review Focus #5): `measured_runs == 1` + `non_finite_candidate == 1` → exit `1` (not `2`).
  - `test_missing_ppl_in_candidate_when_baseline_has_ppl_is_inconclusive` (Review Focus #5): exit `2` (and `"skipped"` when missing in both without `--require-correctness`).
  - `test_rss_and_vram_growth_and_fallback_delta_fail`: each breaches → exit `1`.
  - `test_cross_backend_and_profile_override`: mismatched `backend_resolved` exits `2` without `--allow-cross-backend`; passes correctness with `--allow-cross-backend` (skipping perf gates); candidate profile governs unless `--profile` overrides.
  - `test_markdown_and_json_outputs_written`.

- [ ] **Step 2: Run test to verify it fails**

  Run: `python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v`
  Expected: FAIL (`regression_gate` module not found).

- [ ] **Step 3: Implement `scripts/regression_gate.py` (Python 3.10+ stdlib only) and wire into `.github/workflows/ci.yml`**

  - Follow exact comparability checks, hard-fail / warn / inconclusive precedence, and embedded `ToleranceProfile` table mirroring `src/correctness.rs` (kept in sync by a test asserting table parity or documented single mapping).
  - Add `python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v` to the `benchmark-tools` job in `.github/workflows/ci.yml`.

- [ ] **Step 4: Run test to verify it passes**

  Run: `python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v`
  Expected: PASS (all unit tests green).

- [ ] **Step 5: Commit**

  ```bash
  git add scripts/regression_gate.py scripts/test_regression_gate.py .github/workflows/ci.yml
  git commit -m "feat(ci): add stdlib regression_gate.py comparator and CI unit tests"
  ```

---

### Task 6: Documentation Sync & Phase 2 Automated PM Handoff

**Files:**
- Modify: `docs/cli-reference.md` (regenerate via `scripts/gen-cli-reference.sh`)
- Modify: `docs/SPEC.md`
- Modify: `docs/PLAN.md`
- Modify: `docs/superpowers/specs/2026-12-26-correctness-and-perf-gates-design.md`

- [ ] **Step 1: Regenerate `docs/cli-reference.md` and update `docs/SPEC.md` / `docs/PLAN.md` / spec header**

  - Run `scripts/gen-cli-reference.sh` so `joshua verify` appears in `docs/cli-reference.md`.
  - Document `src/correctness.rs`, `joshua verify`, `tests/backend_matrix.rs` (8 modes + `JOSHUA_MATRIX_JSON`), and `scripts/regression_gate.py` in `docs/SPEC.md`.
  - Mark `E1` as `MERGED` (with PR/SHA) in `docs/PLAN.md` and confirm Phase 2 items `E2`–`E7` are ready for automated PM tracking.
  - Update `**Status:**` in `docs/superpowers/specs/2026-12-26-correctness-and-perf-gates-design.md` to `Implemented & Merged`.

- [ ] **Step 2: Verify docs & commit**

  Run: `git diff --stat && python3 -c "import pathlib; assert 'verify' in pathlib.Path('docs/cli-reference.md').read_text()"`
  Expected: clean doc updates including `joshua verify` in `docs/cli-reference.md`.

  ```bash
  git add docs/cli-reference.md docs/SPEC.md docs/PLAN.md docs/superpowers/specs/2026-12-26-correctness-and-perf-gates-design.md
  git commit -m "docs: sync SPEC, PLAN, and cli-reference for correctness & perf gates"
  ```

---

## Final Whole-Branch Verification

- `cargo test --lib correctness:: kv_compress:: attention::kv_cache::`
- `JOSHUA_MATRIX_JSON=/tmp/matrix-cpu.json cargo test --release --test backend_matrix -- --nocapture`
- `cargo test --release --test verify_tests`
- `cargo check --release --all-targets --features opencl,vulkan,sycl,distributed`
- `python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v`
- On CUDA / Metal / Vulkan hosts (Track `E2`): run `cargo test --release --features <backend> --test backend_matrix` and capture initial `joshua verify` baselines.
