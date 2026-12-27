# Cross-Backend Correctness Metrics & Performance Regression Gates Design (Approach C)

**Date:** 2026-12-26
**Status:** Implemented (on `feat/correctness-and-perf-gates`; pending merge) — ([2026-12-26-correctness-and-perf-gates.md](../plans/2026-12-26-correctness-and-perf-gates.md))
**Companion documents:**
- [docs/SPEC.md](../../SPEC.md) — current architecture, capability matrix, and CI/hardware-gate boundaries
- [docs/PLAN.md](../../PLAN.md) — completed-work ledger, active backlog, and automated project manager guardrails
- [AGENTS.md](../../../AGENTS.md) — standing engineering rules (performance, memory, DRY, verification)

---

## 1. Intent and Why

Joshua now runs across six compute backends (`cpu`, `cuda`, `metal`, `vulkan`, `opencl`, `sycl`), three KV-cache formats (`f32`, `f16`, `q8`), fused attention/decode kernels, CUDA Graphs (`CudaDecodeGraph` and `HybridCudaGraph`), iteration-level continuous batching decode (`b <= 8`), speculative/MTP rollback, and LoRA adapters. Today, however, correctness and performance verification are fragmented across four narrow pieces:

1. **`tests/backend_matrix.rs` misses critical backends, architectures, and modes:**
   - `backend_matrix_parity` calls `backends()`, which **omits CUDA** (only `mtp_draft_runs_on_every_backend` and `lora_adapters_run_on_the_device_they_were_loaded_onto` call `backends_and_cuda()`).
   - `fixtures()` covers only `llama`, `qwen3moe`, `deepseek2`, and `deepseek4` — omitting dense `qwen3`, `qwen4exp`, and `nemotron`.
   - Only `f32` KV caches are tested in the matrix; it does not cover `f16`/`q8` KV, multi-chunk prefill, prefix rewind/KV truncation, `CudaDecodeGraph`/`HybridCudaGraph` vs. eager, or `forward_batch_decode` (`b > 1`).
   - Assertions use a coarse spread check (`0.08` dense / `0.6` MoE) with no distribution-level metrics (KL/JS divergence, cosine similarity, top-k overlap, ΔNLL) and emit skips as free-form `eprintln!` lines rather than a structured status table.
2. **`kernels-cubecl/benchmarks/compare_backends.py` + `examples/bench_cubecl_real.rs` are too rigid and backend-scoped:**
   - `compare_backends.py` enforces a single binary `1e-5` absolute logit diff (which breaks valid `f16`/`q8` KV, Tensor Core `mma.sync`, `dp4a`, and MoE tie-breaks) and does not cover CUDA or Metal.
3. **`joshua bench --json` (`src/main.rs`) and `joshua ppl --json` (`src/ppl.rs`) are disconnected:**
   - Both reuse `ModelLoadArgs` (`src/serve_cli.rs`) and support every backend/cache flag, but there is no combined correctness + throughput + memory artifact, no saved-reference comparison, and no noise-aware baseline regression gate.
4. **Automated PM safety:**
   - An automated project manager needs deterministic exit codes (`0` pass, `1` fail, `2` inconclusive / missing hardware), explicit distinction between `passed` and `skipped_no_device`, and a clean split between CI-runnable work and harder/hardware-gated items staged in `docs/PLAN.md`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Catch functional breaks and numerical regressions across all six compute backends (`cpu`, `cuda`, `metal`, `vulkan`, `opencl`, `sycl`) and failure-prone modes (`f32`/`f16`/`q8` KV, short & multi-chunk prefill, prefix rewind/rollback, eager vs. CUDA Graph, serial `b=1` vs. continuous batching `b=2..4`, speculative/MTP rollback, LoRA).
- Catch significant throughput and memory regressions (`prefill_tps`, `decode_tps`, `ttft_ms`, repeated-session RSS/VRAM growth, unexpected CPU fallback increases) against pinned per-host/per-backend baselines with noise-aware thresholds.
- Emit machine-readable JSON artifacts and deterministic exit codes (`0` pass, `1` fail, `2` inconclusive) for CI and the automated PM.
- Keep Tier 1 fast on synthetic `tests/common` GGUF fixtures (zero external model downloads in CI).
- Reuse existing building blocks: `ModelLoadArgs` (`src/serve_cli.rs`), `src/ppl.rs`, `Engine::perplexity`, `QuantizedModel`, `tests/backend_matrix.rs`, and the stability-gate semantics already established in `kernels-cubecl/benchmarks/compare_backends.py`.

### Non-Goals
- General LLM capability benchmarks (MMLU, GSM8K, HumanEval).
- Replacing `joshua bench` or `joshua ppl` as standalone CLI commands.
- Running multi-GB real-model GPU benchmarks on GitHub-hosted CPU CI runners.
- Adding C/C++ build dependencies or third-party Python dependencies (`scripts/regression_gate.py` is Python 3 stdlib-only).

### Anti-Goals
- Treating missing devices or uncompiled features as passes (`skipped_no_device`, `skipped_not_compiled`, and `unsupported` must always be explicit).
- Flaky performance gates firing on minor clock jitter, thermal variation, or cold page-cache warmup runs.
- One-size-fits-all numerical tolerances (`1e-5` rejecting valid `f16`/`q8`, or `0.6` hiding dense regressions).
- Ever masking NaN/Inf logits (always an unconditional hard fail).

---

## 3. Constraints

- **Pure-Rust default build (Rust ≥ 1.89):** `src/correctness.rs` and `src/verify.rs` reuse existing dependencies already in `Cargo.toml` (`sha2 = "0.10"`, `serde_json = "1"`, `clap = "4"`).
- **Bounded memory during `joshua verify`:** PPL scoring reuses `Engine::perplexity` (`crate::ppl::SCORE_ROWS_PER_PASS = 256` rows per pass). Teacher-forced logit capture stores only probe rows (last prefill token + `decode_tokens` steps; e.g., 33 rows × vocab, ~16 MiB for a 128k vocab) rather than materializing full `[seq_len, vocab]` tensors.
- **Zero-dependency Python comparator:** `scripts/regression_gate.py` and `scripts/test_regression_gate.py` use Python 3.10+ stdlib only (no `numpy` required, unlike `compare_backends.py`).
- **Shared CLI flags:** `joshua verify` flattens `ModelLoadArgs` from `src/serve_cli.rs` per `AGENTS.md` rather than duplicating model-load flags.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Outcome |
|---|---|---|---|
| **A — Rust `backend_matrix.rs` only** | Expand `tests/backend_matrix.rs` with CUDA, missing arches/modes, and KL/cosine/top-k metrics. | Fast and runs in `cargo test`, but synthetic fixtures cannot catch real-model throughput regressions, memory leaks, or long-context quant bugs like `#269`. | Rejected (incomplete for perf/real models) |
| **B — External Python harness only** | Generalize `evaluate_backends.py` / `compare_backends.py` around `joshua bench`, `joshua ppl`, and `joshua serve`. | Good for real-model throughput and ΔPPL, but cannot inspect internal mode logits (chunk boundaries, CUDA Graph vs. eager, batch decode) without binary hooks, and cannot run in PR CI without GGUF files. | Rejected (blind to internal modes & CI) |
| **C — Two-tier unified suite (Rust core + `joshua verify` + baseline gate)** | Shared `src/correctness.rs` math core, expanded Tier 1 `tests/backend_matrix.rs`, Tier 2 `joshua verify` subcommand, and stdlib `scripts/regression_gate.py`. | Covers both automated PR backend parity (Tier 1) and real-model numerical/perf/memory regression gating (Tier 2), while reusing existing CLI/engine code. Slightly more surface area, mitigated by staging hardware-gated work in `docs/PLAN.md`. | **Selected by user** |

---

## 5. Detailed Design

### 5.1 Shared Rust Correctness Metrics Core (`src/correctness.rs`, exported from `src/lib.rs`)

A pure math module (no model loading or device dependencies) reused by both Tier 1 (`tests/backend_matrix.rs`) and Tier 2 (`src/verify.rs`).

#### `LogitMetrics`
Computed row-wise using `f64` numerically stable `log_softmax` (shift by row max, mirroring `src/ppl.rs::nll`):

- `rows_scored: usize`
- `non_finite_candidate: usize` (count of NaN/±Inf elements in candidate rows)
- `non_finite_reference: usize` (count of NaN/±Inf elements in reference rows)
- `kl_div_mean: f64`, `kl_div_max: f64` — forward KL $D_{\mathrm{KL}}(P_{\mathrm{ref}} \| P_{\mathrm{cand}})$
- `js_div_mean: f64`, `js_div_max: f64` — symmetric Jensen-Shannon divergence, bounded in $[0, \ln 2]$
- `cosine_sim_min: f64`, `cosine_sim_mean: f64` — cosine similarity over raw logit vectors
- `max_abs_diff: f64`, `rms_diff_max: f64`
- `top1_agree_rate: f64`, `top5_overlap_rate: f64` (top-5 Jaccard or recall@5; builder settles exact formula, consistently named `top5_overlap_rate` in $[0, 1]$)
- `delta_nll_mean: Option<f64>`, `delta_nll_max: Option<f64>` — computed via `crate::ppl::nll` when ground-truth next-token IDs are supplied *(informational-only in Phase 1; `delta_ppl_rel` is the gated counterpart — builder call)*
- `greedy_sha256: String` — SHA-256 hex digest of little-endian `u32` argmax IDs across scored rows (deterministic tie-break: lowest token ID)

#### `ToleranceProfile`
Explicit per-regime thresholds (JSON-serializable, overridable in baselines or via `--profile`):

| Profile | Intended Regime | `non_finite` | `max_abs_diff` | `kl_div_mean` / `kl_div_max` | `js_div_mean` | `cosine_sim_min` | `top1_agree_rate` | `delta_ppl_rel` |
|---|---|---|---|---|---|---|---|---|
| `exact_same_backend` | Eager vs. CUDA Graph, CPU `b=1` vs. `b=2..4`, rewind vs. fresh, MTP rollback, chunked vs. single-pass on same backend | `0` | `<= 1e-4` | `—` / `<= 1e-6` | `—` | `—` | `== 1.0` | `—` |
| `batched_decode_gpu` | GPU `forward_batch_decode` `b=2..4` vs. serial `b=1` *(builder call: matches `tests/batch_decode_tests.rs` — `1e-3` F32, `2e-3` F16/Q8 — without weakening `exact_same_backend`)* | `0` | `<= 1e-3` (F32) / `<= 2e-3` (F16/Q8) | `—` / `<= 1e-4` | `—` | `>= 0.999` | `—` | `—` |
| `cross_backend_f32` | Dense `f32` KV across backends | `0` | `—` | `<= 1e-4` / `<= 1e-3` | `—` | `>= 0.999` | `>= 0.95` | `<= 0.001` |
| `compressed_kv_f16` | `f16` KV cache / Tensor Core `mma.sync` | `0` | `—` | `<= 1e-3` / `<= 1e-2` | `—` | `>= 0.995` | `—` | `<= 0.002` |
| `compressed_kv_q8` | `q8` KV cache / `dp4a` / Mali `int8` GEMV | `0` | `—` | `<= 5e-3` / `<= 5e-2` | `—` | `>= 0.99` | `—` | `<= 0.01` |
| `moe_cross_backend` | Sparse MoE across backends (real models) | `0` | `—` | `—` | `<= 2e-2` | `>= 0.985` | `—` | `<= 0.015` |

- `evaluate_logits(&LogitMetrics, &ToleranceProfile) -> GateVerdict` returns `Pass` or `Fail { reasons: Vec<String> }`.
- Tiny synthetic MoE fixtures in Tier 1 can have near-tied router scores that flip experts on tiny rounding differences; Tier 1 explicitly records a `synthetic_moe_cross_backend` profile variant rather than loosening the real-model `moe_cross_backend` profile.

---

### 5.2 Tier 1 — Upgraded Cross-Backend Parity Matrix (`tests/backend_matrix.rs`)

#### Backend & Architecture Coverage
- Switch `backend_matrix_parity` to `backends_and_cuda()` so all six backends (`cpu`, `cuda`, `metal`, `vulkan`, `opencl`, `sycl`) run whenever compiled in and a device is available.
- Expand `fixtures()` to reuse existing `tests/common` builders:
  - `llama` → `common::write_tiny_llama_gguf`
  - `qwen3` (dense) → `common::write_tiny_qwen_gguf(&path, "qwen3")` (and Q4_K variant via `common::write_tiny_qwen3_q4k_layers`)
  - `qwen3moe` → `common::write_tiny_qwen3moe_gguf`
  - `qwen4exp` (merged & dense) → `common::write_tiny_qwen4exp_merged_gguf(&path, false)` and `common::write_tiny_qwen4exp_dense_gguf`
  - `deepseek2` → `common::write_tiny_deepseek2_gguf`
  - `deepseek4` → `common::write_tiny_deepseek4_gguf`
  - `nemotron` → `common::write_tiny_nemotron_h_gguf`

#### Operational Modes
1. **Short prefill** (5 tokens)
2. **Long multi-chunk prefill** (200+ tokens; compare single-pass vs. chunked e.g. chunk=64)
3. **Teacher-forced decode continuation** (6–8 steps from the long prefill state)
4. **KV cache compression** (`KvCacheType::F32`, `F16`, `Q8` via `kv_compress::with_kv_cache_type` across CPU, CUDA, Metal, Vulkan). *(Builder call: expose the effective `KvCacheType` on `QuantizedModel` / `SeqKvCache` so Mode 4 catches accidental silent fallback to `F32` — `SeqKvCache::new_typed` warns and falls back on unsupported backends — and explicitly marks `opencl`, `sycl`, and `deepseek4` as `unsupported` instead of falsely `passed`.)*
5. **Prefix rewind / KV truncation parity** (`prefill(A+B) -> truncate(A) -> decode(C)` vs. fresh `prefill(A+C)`, scored with `exact_same_backend`). *(Builder call: explicitly mark `unsupported` on `qwen4exp` and `deepseek4`, which do not support arbitrary backward `truncate_kv_cache(A)`; speculative/MTP rollback on those architectures stays covered by Mode 8 and existing checkpoint tests.)*
6. **Batched decode parity** (`forward_sequences` on `deepseek4`; `forward_batch_decode` `b=2` and `b=4` vs. serial `b=1` on `qwen3`, scored with `exact_same_backend` on CPU and `batched_decode_gpu` on GPU)
7. **CUDA Graph vs. eager parity** (CUDA only: dense `qwen3` and hybrid `qwen4exp`, scored with `exact_same_backend`). *(Builder call: add a scoped thread-local toggle matching `kv_compress::with_kv_cache_type` in `src/quantized_qwen/cuda_graph.rs` so `--check-modes` and parallel tests never mutate the process-global `JOSHUA_CUDA_GRAPH` env var.)*
8. **MTP draft rollback & LoRA device isolation** (existing tests upgraded to report `LogitMetrics` via `src/correctness.rs`)

#### Explicit Machine-Readable Status Matrix
Every `(arch, backend, mode)` cell records one of five explicit statuses:
- `passed`
- `failed` (with violation reasons and metrics)
- `skipped_no_device` (compiled in, runtime device unavailable)
- `skipped_not_compiled` (Cargo feature disabled in this build)
- `unsupported` (architecture/backend intentionally lacks that mode, e.g., `forward_batch_decode` on non-Qwen)

The test prints a human-readable summary table to stdout and, when `JOSHUA_MATRIX_JSON=<path>` is set, writes the full JSON matrix (including per-cell `LogitMetrics` and status counts) so CI or the automated PM can ingest coverage gaps explicitly.

---

### 5.3 Tier 2 — Built-In `joshua verify` Subcommand (`src/verify.rs`, wired in `src/main.rs`)

#### CLI Surface
```text
joshua verify --model <PATH> [ModelLoadArgs...]
  --runs <N>             (default: 3; run 0 is warmup when N > 1)
  --prompt-file <PATH>   (optional; deterministic built-in prompt otherwise)
  --prompt-tokens <N>    (optional; truncate/repeat prompt to target token count)
  --decode-tokens <N>    (default: 32; teacher-forced steps when --ref is set, else greedy)
  --ppl-file <PATH>      (optional; deterministic built-in mini-corpus otherwise)
  --no-ppl               (skip perplexity scoring)
  --save-ref <DIR>       (save reference meta.json + logits.f32 + trace tokens)
  --ref <DIR>            (compare against a saved reference directory)
  --compare-cpu          (run in-process CPU reference pass on same tokens)
  --check-modes          (run internal invariance checks: multi-chunk prefill, CUDA Graph vs. eager, b=1 vs. b=2 batch decode where supported)
  --profile <NAME>       (override ToleranceProfile; default auto-inferred from load options & arch)
  --output <PATH>        (write JSON artifact to file)
  --json                 (emit JSON artifact to stdout)
```

- Flattens `ModelLoadArgs` from `src/serve_cli.rs` so `--device`, `--kv-cache-type`, `--prefill-chunk`, `--expert-placement`, `--vram-expert-cache`, `--n-ctx`, etc. match `serve`, `run`, `bench`, and `ppl`.
- Reuses `Engine::perplexity` for PPL scoring and captures bounded `f32` logits for the last prefill token plus all `decode_tokens` decode steps (teacher-forced with the reference's token sequence when `--ref` or `--compare-cpu` is active).

#### JSON Artifact Schema (`schema_version: 1`)
```json
{
  "schema_version": 1,
  "metadata": {
    "binary_sha256": "...",
    "host_os": "linux",
    "host_arch": "x86_64",
    "backend_resolved": "cuda",
    "device_name": "...",
    "model_name": "Qwen3-8B-Q4_K_M.gguf",
    "model_bytes": 5027783488,
    "load_options": {
      "n_ctx": 4096,
      "kv_cache_type": "f32",
      "prefill_chunk": 1024,
      "expert_placement": "auto",
      "vram_expert_cache": "auto",
      "cuda_graph": true,
      "max_decode_batch": 4
    },
    "prompt_sha256": "...",
    "prompt_tokens": 512,
    "decode_tokens": 32
  },
  "correctness": {
    "reference_kind": "saved_ref",
    "profile": "cross_backend_f32",
    "logit_metrics": { ... },
    "greedy_tokens": [ ... ],
    "greedy_sha256": "...",
    "ppl": { "tokens_scored": 256, "nll_mean": 2.13, "perplexity": 8.41, "non_finite": 0 },
    "mode_checks": [
      { "name": "multi_chunk_prefill", "status": "passed", "metrics": { ... } }
    ],
    "verdict": "pass",
    "fail_reasons": []
  },
  "performance": {
    "warmup_runs": 1,
    "measured_runs": 2,
    "prefill_tps": { "samples": [ ... ], "median": 0.0, "min": 0.0, "max": 0.0, "iqr": 0.0 },
    "decode_tps": { "samples": [ ... ], "median": 0.0, "min": 0.0, "max": 0.0, "iqr": 0.0 },
    "ttft_ms": { "samples": [ ... ], "median": 0.0, "min": 0.0, "max": 0.0, "iqr": 0.0 },
    "total_ms": { "samples": [ ... ], "median": 0.0, "min": 0.0, "max": 0.0, "iqr": 0.0 },
    "host_memory_kib": {
      "sessions": [{ "rss_anon": 0, "vm_rss": 0, "vm_swap": 0 }],
      "private_rss_growth_kib": 0
    },
    "device_memory_bytes": {
      "sessions": [{ "used_bytes": 0 }],
      "monotonic_growth_bytes": 0
    },
    "cpu_fallback_count": null
  }
}
```
- **Memory & fallback probes:**
  - Host memory reads `/proc/self/status` on Linux (`RssAnon`, `VmRSS`, `VmSwap`, matching `examples/bench_cubecl_real.rs`).
  - *(Builder call)* `device_memory_bytes` mirrors `host_memory_kib` as a structured object (or `null` when unavailable), recording per-session `used_bytes` via `cudaMemGetInfo` on CUDA or DRM `drm-resident-vram` on Linux so monotonic growth across repeated sessions is directly measurable.
  - *(Builder call)* `cpu_fallback_count` records the **delta over a single measured prefill+decode run** (after warmup, excluding PPL, `--check-modes`, and `--compare-cpu`) from Vulkan/OpenCL/SYCL fallback counters so changing `--runs` or toggling `--no-ppl`/`--check-modes` never causes spurious fallback regressions.
- **`--compare-cpu` memory lifetime *(builder call)*:** Run and capture the target device pass (and `--check-modes` / PPL) first, drop the device `Engine`, then load the CPU engine for the reference pass so unified-memory hosts and large MoE models never hold two full model copies simultaneously.
- **Exit codes of `joshua verify` *(builder call)*:** `0` on `pass`, `1` on correctness `fail` (including any NaN/Inf) or unexpected runtime error, and `2` when the explicitly requested backend/device is unavailable or not compiled in (so the automated PM distinguishes missing hardware from regression failures).

---

### 5.4 Baseline Comparator & Regression Gate (`scripts/regression_gate.py` + `scripts/test_regression_gate.py`)

Stdlib-only Python 3.10+ CLI:
```text
python3 scripts/regression_gate.py \
  --baseline <baseline.json> \
  --candidate <candidate.json> \
  [--max-perf-regression 0.07] \
  [--warn-perf-regression 0.03] \
  [--max-rss-growth-kib 4096] \
  [--max-vram-growth-bytes 4194304] \
  [--profile <name>] \
  [--require-correctness] \
  [--allow-cross-backend] \
  [--strict] \
  [--json-out <path>] \
  [--markdown-out <path>]
```

#### Comparability Checks (exit `2` = `INCONCLUSIVE` on mismatch)
- `schema_version`, `model_bytes`, `prompt_sha256`, `prompt_tokens`, `decode_tokens`, `load_options.n_ctx` must match.
- `metadata.backend_resolved` must match unless `--allow-cross-backend` is passed (for cross-backend parity comparisons, perf gates are skipped unless requested).

#### Gate Decision Rules
*(Builder call)* When baseline and candidate differ in profile (e.g., `f32` baseline vs. `q8` candidate), the candidate's `correctness.profile` governs unless `--profile` overrides it. When `logit_metrics` or `ppl` is absent in both artifacts (e.g., `--no-ppl` or no `--ref`), that sub-check is marked `"skipped"`; when present in baseline but missing in candidate (or `--require-correctness` is set), the gate exits `2` (`INCONCLUSIVE`).

1. **Hard Fail (`exit 1`):**
   - Any `non_finite_candidate > 0` or `ppl.non_finite > 0`.
   - Any `LogitMetrics` field or `delta_ppl_rel = (cand_ppl - base_ppl) / base_ppl` breaches the active `ToleranceProfile`.
   - Any `mode_checks` entry has `status == "failed"`.
   - `host_memory_kib.private_rss_growth_kib > max_rss_growth_kib`, or `device_memory_bytes.monotonic_growth_bytes > max_vram_growth_bytes` (when reported).
   - `cpu_fallback_count` (single measured run delta) increased vs. baseline (when both are non-null).
   - **Noise-aware throughput regression:** for `decode_tps.median` or `prefill_tps.median`, fail iff:
     $$\text{rel\_drop} > \text{max\_perf\_regression} \quad \text{AND} \quad \text{rel\_drop} > 2.0 \cdot \max(\text{baseline\_iqr\_rel},\, \text{candidate\_iqr\_rel})$$
     where $\text{rel\_drop} = (\text{base} - \text{cand}) / \text{base}$ and $\text{iqr\_rel} = \text{iqr} / \text{median}$.
2. **Warn (`exit 0`, or `exit 1` with `--strict`):**
   - Throughput drop between `warn_perf_regression` and `max_perf_regression`.
   - High noise: `iqr_rel > 0.05` on baseline or candidate.
   - `ttft_ms.median` regression exceeding `max_perf_regression` (warn by default until calibrated across hosts).
3. **Inconclusive (`exit 2`):**
   - Fewer than 2 measured runs (`measured_runs < 2`) in candidate or baseline.
   - Missing/skipped run or incompatible metadata.
   - Note: correctness hard fails (e.g., NaN/Inf) always take precedence over `INCONCLUSIVE` so crashes/NaNs are never downgraded.

- **CI integration:** Add `python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v` to the existing `benchmark-tools` job in `.github/workflows/ci.yml`.

---

### 5.5 Phased Rollout & Staging Hard Problems for the Automated PM

#### Phase 1 — CI-Ready Foundation (implement first, safe without special hardware)
1. `src/correctness.rs` + unit tests (`f64` stability, NaN/Inf counting, KL/JS/cosine/top-k, `ToleranceProfile`, `greedy_sha256`).
2. Tier 1 `tests/backend_matrix.rs` expansion (CUDA wired into main parity test, `qwen3`/`qwen4exp`/`nemotron` fixtures, modes 1–8, `JOSHUA_MATRIX_JSON` output).
3. `src/verify.rs` + `Commands::Verify` in `src/main.rs` + CPU integration tests using tiny GGUF fixtures (`--save-ref`, `--ref`, `--compare-cpu`, `--check-modes`, JSON schema validation).
4. `scripts/regression_gate.py` + `scripts/test_regression_gate.py` + `benchmark-tools` CI step in `.github/workflows/ci.yml`.

#### Phase 2 — Hard / Hardware-Gated Items (stage in `docs/PLAN.md` for the Automated PM)
Once Phase 1 lands, track these explicitly in `docs/PLAN.md` rather than blocking Phase 1:
1. **Per-host real-model baseline capture & threshold calibration** (`needs-hardware`): capture initial `joshua verify` baselines on Kleya (RTX 5060 Ti CUDA, Arc B50 Vulkan/SYCL, CPU) and M5 Pro (Metal) across dense Qwen3 and MoE Qwen4-35B-A3B (`f32`/`f16`/`q8` KV), and refine `ToleranceProfile` thresholds from measured drift/noise.
2. **Long-context (`16k`) multi-chunk & KV-compression stress profile** (`needs-hardware`): catch `#269`-class chunk-boundary and `SeqKvCache::grow` regressions on real models.
3. **External reference (`llama.cpp`) adapter** (`backlog`): script or converter emitting `--ref` directories (`meta.json` + `logits.f32` + trace) from `llama.cpp` for cross-engine numerical parity.
4. **Concurrent continuous-batching (`b=2, 4`) throughput & tail-latency (`p95`) gate** (`backlog`): extend `joshua verify` or a sibling mode to stress `src/batch_decode.rs` under concurrent load.
5. **Multi-GPU / two-tier MoE expert cache & P2P DMA profile** (`needs-hardware`): verify hit rate, bounded VRAM, and parity across dual-GPU setups.
6. **Aurora Silicon (`aarch64` AGX + pure-Rust DRM ANE) baseline profile** (`needs-hardware`): run `joshua verify` on real Apple Silicon Linux hardware once available.

---

## 6. What's Left to the Builder

- Internal helper decomposition within `src/correctness.rs` and `src/verify.rs` (including sharing any `log_softmax` helper cleanly with `src/ppl.rs` without changing `ppl` output).
- Exact deterministic built-in prompt and mini-PPL corpus text for `joshua verify`.
- Exact `--save-ref` file layout inside `<DIR>` (e.g., `meta.json`, `trace.json`, `logits.f32`).
- Platform-specific host/device memory sampling details (Linux `/proc/self/status` + optional DRM fdinfo; graceful `null` fallback on macOS/other OSes where unavailable).
- Exact `top5_overlap_rate` formula (recall@5 vs. Jaccard@5) documented in code and JSON field description.

---

## 7. Verification Plan

- **Unit & core metrics:** `cargo test --lib correctness::`
- **Tier 1 parity matrix (CPU + compiled backends):**
  - Default CI: `JOSHUA_MATRIX_JSON=/tmp/matrix-cpu.json cargo test --release --test backend_matrix`
  - CUDA host: `JOSHUA_MATRIX_JSON=/tmp/matrix-cuda.json cargo test --release --features cuda --test backend_matrix`
  - Vulkan/OpenCL/SYCL: `cargo check --release --all-targets --features opencl,vulkan,sycl,distributed` (and runtime test where device exists)
  - Metal (macOS host): `cargo test --release --features metal --test backend_matrix`
- **Tier 2 CLI verify (synthetic GGUF end-to-end):** `cargo test --release --test verify_tests` (covers `--save-ref`, `--ref`, `--compare-cpu`, `--check-modes`, JSON schema, and exit code `1` on injected divergence/NaN).
- **Regression gate comparator:** `python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v`
- **CI:** All gating jobs in `.github/workflows/ci.yml` pass, including `benchmark-tools` running `test_regression_gate.py`.
