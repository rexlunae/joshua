# Joshua Execution Plan & Automated Project Manager Runbook

**Repository state:** `main` @ `ce770f5` (2026-12-27); merged on `main`: `E1` correctness & perf gates (`#375`, `bea0079`), unified local pre-push quality gate (`#378`, `76d2fc3`), and pure-Rust ANE driver rustfmt alignment (`#377`, `ce770f5`)
**Companion documents:**
- [SPEC.md](SPEC.md) — current architecture, capability matrix, and summary of delivered work
- [AGENTS.md](../AGENTS.md) — standing engineering rules (mandatory for every task)
- [.github/workflows/ci.yml](../.github/workflows/ci.yml) — automated CI checks

---

## 1. Automated Project Manager Operating Protocol & Safety Guardrails

This document is the canonical backlog and safety contract for an automated project manager (PM) operating on `rexlunae/joshua`.

### Source-of-Truth Hierarchy

When sources disagree, resolve in this order:
1. [AGENTS.md](../AGENTS.md) — standing engineering, memory, DRY, and verification rules.
2. [SPEC.md](SPEC.md) — current implemented behavior on `main` and CI/hardware-gate boundaries.
3. This file (`docs/PLAN.md`) — completed-work ledger, active priorities, and task statuses.
4. Open GitHub issues (`#269`, `#254`) and subsystem design notes (`docs/*.md`).

### Do-Not-Redo Rule

Before creating a task or PR, **always check Section 2 (Completed Work Ledger)**. Historical design specs and plans in `docs/superpowers/specs/` and `docs/superpowers/plans/` are kept as architecture records — **do not** treat them as unstarted work when Section 2 marks them `MERGED`.

### Mandatory Human Escalation Triggers

An automated PM **must stop and request human review** (do not auto-merge or silently skip) when any of the following applies:
- **macOS / Metal changes:** Any edit touching `#[cfg(feature = "metal")]`, `src/attention/metal.rs`, `src/quantized_qwen/metal.rs`, or `vendor/candle-metal-kernels/` (CI has no macOS runner).
- **Hardware-gated sign-off:** Closing items that require real hardware execution (Aurora Silicon AGX/ANE, dual-GPU PCIe P2P, Intel Arc B50 SYCL megakernel, `Qwen3-14B` CUDA repro, or end-to-end throughput benchmarks).
- **Numerical tolerances / API surface:** Loosening parity tolerances, changing default CLI/HTTP behavior, changing public Rust API signatures, or editing default sampling/placement policies.
- **Security / auth / network / dependencies:** Non-trivial changes to auth, TLS, `--allow-private-pull`, or adding any dependency that introduces C/C++ into the default pure-Rust build.
- **Destructive repo hygiene:** Deleting remote branches, cleaning up worktrees, or closing GitHub issues with partial evidence.
- **Formatting-only churn:** Running tree-wide `cargo fmt` (avoid whole-file formatting churn per `AGENTS.md` unless explicitly approved).

### Standard Task Lifecycle & Definition of Done

1. Pick the highest-priority task in Section 3 whose status is `ready` (do not start `needs-hardware` or `needs-human` tasks unless the required host/approval is available).
2. Branch from up-to-date `main`; keep changes focused on one task.
3. Run focused tests for affected modules/architectures (including prefill vs. decode, cache continuation, batched routing, and speculative all-row logits where relevant, using tiny GGUF fixtures in `tests/common`).
4. Run build checks covering affected feature flags:
   - `cargo check --release`
   - `cargo check --release --all-targets --features opencl,vulkan,sycl,distributed`
   - `cargo test --release --features distributed --tests` (when touching distributed or shared code)
   - `cargo test --features cuda ...` (when running on a CUDA host and touching CUDA/shared code)
5. Confirm all gating CI jobs in `.github/workflows/ci.yml` pass and all automated/human review findings are resolved.
6. Update `docs/SPEC.md` and `docs/PLAN.md` (and regenerate `docs/cli-reference.md` if CLI flags changed) **in the same PR** whenever capabilities or task statuses change.
7. Never report unverified hardware paths or unmeasured benchmarks as passing; record exact commands and outputs.

### Status Vocabulary

| Status | Meaning | Automated PM Action |
|---|---|---|
| `MERGED` | Implemented and merged on `main` | Do not redo |
| `ready` | Self-contained, testable without special hardware or sign-off | Safe to pick up and PR |
| `needs-hardware` | Requires macOS Metal, CUDA GPU, Aurora Silicon, Intel Arc B50, or specific model weights | Schedule only on a matching runner/host; otherwise skip |
| `needs-human` | Requires policy, budget, or closure decision by a maintainer | Surface question; wait for confirmation |
| `backlog` | Valid future enhancement; start only after Tracks A–C or when requested | Hold until prioritized |

---

## 2. Completed Work Ledger (Do Not Re-Implement)

All items below are already **merged on `main`** (`ce770f5`).

| Milestone / Historical Doc | PRs / Merge SHA | Status | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B full support** ([spec](superpowers/specs/2026-12-09-qwen4-35b-a3b-design.md), [plan](superpowers/plans/2026-12-09-qwen4-35b-a3b.md)) | `#303`–`#315` | `MERGED` | Split GGUFs, `--ple`, merged tensors, host PLE, Qwen4 template/`reasoning_effort`, built-in MTP, CUDA HC/DeltaNet/routing/MLP fusions |
| **Multi-GPU expert cache, P2P DMA & cache-aware routing** | `#322`–`#332`, `#340` | `MERGED` | DeepSeek-V4 placement fix, `--cache-aware-routing` (decode-only), PCIe P2P DMA, secondary/two-tier GPU expert cache, gate/up on CUDA |
| **CUDA KV multi-chunk append fix** | `#339` (`d406724`) | `MERGED` | Bounded `memcpy_dtod` in `SeqKvCache::append`; see Task `B1` for final `#269` closure |
| **CUDA fused GQA decode & dense `CudaDecodeGraph`** | `#341` (`f257b7d`), `#342` (`b3cc313`) | `MERGED` | Superseded/extended by `#358`, `#362`, `#369` |
| **DeepSeek-V4 prefetch & cost-aware MTP** | `#345`, `#346`, `#347`, `#349` | `MERGED` | Cross-layer prefetch, 32k-id MTP draft head, parallel preads, prefill read-ahead |
| **Compressed KV cache (`--kv-cache-type f16\|q8`)** | `#348`, `#350`, `#355`, `#356`, `#359`, `#360`, `#364`, `#365` | `MERGED` | CPU, CUDA (incl. Graphs & FlashAttn-2), Metal, Vulkan; atomic Q8 grow (`#360`) |
| **Aurora Silicon (Apple Silicon Linux) & pure-Rust DRM ANE** ([spec](superpowers/specs/2026-12-23-aurora-silicon-acceleration-design.md), [plan](superpowers/plans/2026-12-23-aurora-silicon-acceleration.md), [ANE plan](superpowers/plans/2026-12-23-pure-rust-ane-driver.md)) | `#354` (`b49ba91`) | `MERGED` | Passed Kleya Vulkan/mock-ANE/cross-compile tests; real hardware qualification tracked in `A3` |
| **CUDA performance Wave 1–3** | `#351`–`#353`, `#357`–`#358`, `#361`–`#363`, `#366`–`#367`, `#369` | `MERGED` | FlashAttn-2 (`mma.sync` `sm_80+` Q8/`d=256`/`min_seq=32`), grouped-GQA decode, `dp4a` MoE, `sm_120` MMQ & fused sibling MMVQ, `HybridCudaGraph` + GPU slot table, batched `GateUpCache::verify`, `O(1)` `NgramDrafter`, DeepSeek/Nemotron shared fusions |
| **Metal `mul_mat_id`, fusions & encoder drop fix** | `#365` (`823ce97`), `#371` (`97d2e2e`) | `MERGED` | macOS compile/runtime verification tracked in `A1` |
| **Vulkan decode fusions, Q8 KV & SDPA prefill** | `#364` (`9d1e4db`) | `MERGED` | Verified on Kleya Intel ANV during merge |
| **Iteration-level continuous batching decode (`b <= 8`)** | `#368` (`afa2f23`) | `MERGED` | Leader-follower rendezvous in `src/batch_decode.rs`; default cap 4 (`JOSHUA_MAX_DECODE_BATCH`) |
| **Non-cache MoE `expert_device` alignment fix** | `#370` (`1eff759`) | `MERGED` | Aligns `expert_device` to CPU when dense weights resolve to CPU |
| **DRY CUDA fusions & modular `src/attention/` refactor** | `#372` (`fb0599b`) | `MERGED` | Consolidated `src/cuda_fusions.rs`; deleted `src/moe/mlp_cuda.rs`; split `src/attention.rs` → `src/attention/` |
| **Correctness & perf regression gates (`E1`)** ([spec](superpowers/specs/2026-12-26-correctness-and-perf-gates-design.md), [plan](superpowers/plans/2026-12-26-correctness-and-perf-gates.md)) | `#375` (`bea0079`) | `MERGED` | Two-tier gates: shared `src/correctness.rs` (`LogitMetrics`, `ToleranceProfile`, `evaluate_logits`); 9-fixture / 8-mode `tests/backend_matrix.rs` matrix (incl. CUDA & `JOSHUA_MATRIX_JSON`); `joshua verify` (`src/verify.rs`, `schema_version: 1`, exit `0`/`1`/`2`); stdlib `scripts/regression_gate.py` + `benchmark-tools` CI hook; docs (`SPEC.md`, `PLAN.md`, `cli-reference.md`) |
| **Unified local pre-push quality gate** | `#378` (`76d2fc3`) | `MERGED` | `just check` / `scripts/pre-push-check.sh` (scoped rustfmt on changed Rust files, scoped `cargo clippy --no-deps`, `cargo test --lib`, Python regression-gate tests, optional `cargo audit`), `.githooks/pre-push` hook, documented in `AGENTS.md` and `README.md` |
| **Pure-Rust ANE driver rustfmt alignment** | `#377` (`ce770f5`) | `MERGED` | rustfmt-only alignment of the pure-Rust DRM ANE driver files (`crates/joshua-ane-npu/`, ABIs 0/1/2/3 and `AneProgram` wiring already merged via `#354`) plus recorded verification |

---

## 3. Active Backlog & Prioritized Workstreams

### Track A — Hardware Qualification & Benchmark Baseline

| ID | Priority | Status | Owner / Host | Target Files / Scope | Acceptance Criteria & Verification |
|---|---|---|---|---|---|
| **A1** | `P0` | `needs-hardware` | macOS Apple Silicon (M5 Pro) | `src/attention/metal.rs`, `src/quantized_qwen/metal.rs`, `vendor/candle-metal-kernels/` | Compile- and runtime-verify PRs `#365`, `#371`, `#372` on macOS: `cargo check --features metal --all-targets`, `cargo test --features metal --lib -- attention:: quantized_qwen::`, plus tiny-GGUF Metal parity check (F32/F16/Q8 KV and `mul_mat_id`). Record results here and in `SPEC.md`. |
| **A2** | `P1` | `needs-hardware` | Kleya (RTX 5060 Ti, Arc B50, CPU) & M5 Pro | End-to-end serving & decode benchmarks | Establish post-Wave-3 / PR `#372` baseline using `joshua bench --json` across dense Qwen3 and MoE Qwen4-35B-A3B: `--kv-cache-type f32\|f16\|q8`, CUDA Graph on/off, `b=1` vs. continuous batching `b=2..4`. Record backend, model quant, prompt/decode lengths, tok/s, and memory. |
| **A3** | `P1` | `needs-hardware` | Apple Silicon running Aurora Silicon Linux (`aarch64`) | PR `#354` subsystems: `vulkan_backend`, `src/simd.rs`, `src/engine/mmap.rs`, `crates/joshua-ane-npu/` | Qualify on real hardware: Apple AGX (`0x106B`) subgroup GEMV, `VK_KHR_cooperative_matrix`, fused SDPA, `VK_EXT_external_memory_host`, 16 KiB/32 MiB huge pages, native `aarch64` `dotprod`/`i8mm`/SME unit tests, and pure-Rust DRM ANE driver on `/dev/accel/accel*`. |
| **A4** | `P2` | `needs-hardware` | Kleya (Intel Arc Pro B50, SYCL) | `src/megakernel.rs`, `vendor/candle-core/src/sycl_backend/`, `scripts/sycl-megakernel-hw-check.sh` | Run `scripts/sycl-megakernel-hw-check.sh` to validate persistent kernel cross-work-group ticket/counter sync on real hardware and compare latency against op-at-a-time decode. |

### Track B — Open GitHub Issues Closure

| ID | Priority | Status | Owner / Host | Target Files / Scope | Acceptance Criteria & Verification |
|---|---|---|---|---|---|
| **B1** | `P1` | `needs-hardware` / `needs-human` | Kleya + maintainer decision | Issue `#269` (`Qwen3-14B-Q4_K_M` non-finite logits at pos 1610) | PR `#339` already fixed the multi-chunk CUDA `SeqKvCache::append` `memcpy_dtod` corruption and passed on `Qwen3-8B-Q4_K_M` and `Qwen3-1.7B-Q8_0`. Either verify directly on `Qwen3-14B-Q4_K_M.gguf` (160× fox prompt, `--n-ctx 16384 --device cuda`) or obtain human confirmation to close `#269` as fixed by `#339`. |
| **B2** | `P1` | `needs-hardware` / `needs-human` | Kleya + human tester | Issue `#254` (API compatibility parity — final 2 unchecked items) | Complete remaining checkboxes in `#254`: (1) finish LoRA accelerator and real-model validation (building on partial Kleya CUDA run already posted in `#254` comments), and (2) complete manual LAN run and `ollama` CLI check. Close `#254` once verified. |

### Track C — CI Hygiene & Automation Readiness

| ID | Priority | Status | Owner / Host | Target Files / Scope | Acceptance Criteria & Verification |
|---|---|---|---|---|---|
| **C1** | `P1` | `ready` | Automated PM / Linux runner | `src/distributed/shard.rs`, `.github/workflows/ci.yml` | Fix the pre-existing clippy `error` in `src/distributed/shard.rs` documented in `ci.yml` without unrelated formatting churn. Verify `cargo clippy --release --all-targets --features distributed` reports zero errors (note: keep `cargo fmt` drift as a separate human decision). |
| **C2** | `P2` | `needs-human` | Maintainer (CI runner budget) | `.github/workflows/ci.yml` | Decide whether to add a macOS `cargo check --features metal` CI job to eliminate the blind spot behind `A1`, or record it as an explicit non-goal due to runner cost. |
| **C3** | `P2` | `needs-human` | Maintainer | Git branches / worktrees & `docs/cli-reference.md` | Approve pruning stale merged local/remote branches and obsolete worktrees (e.g., `/tmp/joshua-qwen4-rest-baseline-20261215`). For automated PM runs going forward, regenerate `docs/cli-reference.md` whenever `src/serve_cli.rs` flags change. |

### Track D — Deferred Performance & Architecture Enhancements

Start only after Tracks A–C are triaged or when explicitly requested by a maintainer.

| ID | Priority | Status | Target Files / Scope | Summary & Acceptance Criteria |
|---|---|---|---|---|
| **D1** | `P2` | `backlog` | `src/residency.rs`, `vendor/candle-core/src/cuda_backend/` | Implement CUDA async transfer-stream pending-slot/event handoff for `DeviceResidency` (noted in `docs/device-expert-cache.md`) to avoid blocking upload workers on stream sync before publication. Verify with `tests/cuda_expert_cache_tests.rs`. |
| **D2** | `P2` | `backlog` | `src/quantized_qwen.rs`, `src/quantized_deepseek2.rs`, `src/residency.rs` | Unify `qwen3moe` and `deepseek2` device expert caches onto the model-wide host-source/device-destination pattern used by `deepseek4` (audit in `docs/device-expert-cache.md`). Verify exact slot accounting and real CUDA cache hits/parity. |
| **D3** | `P2` | `backlog` | `src/batch_decode.rs`, `src/attention/`, `src/quantized_qwen/cuda_graph.rs` | Evaluate extending iteration-level continuous batching decode (`b > 1`) to Metal and Vulkan where beneficial, and evaluate batched `b > 1` CUDA Graph capture with parity checks vs. serial `b == 1`. |
| **D4** | `P3` | `backlog` | `src/residency.rs`, `src/engine/cache_plan.rs` | Implement Phase 5 runtime adaptive VRAM cache budget feedback loop (feeding live hit-ratio and bus-bytes metrics into `adaptive_budget`, as sketched in `docs/device-expert-cache.md`). |
| **D5** | `P3` | `backlog` | `src/conv1d.rs` | Implement CUDA and Metal `conv1d` kernels (`cuda_fwd`, `metal_fwd`) so `nemotron` runs on CUDA/Metal instead of being marked unsupported in `tests/backend_matrix.rs` (currently only `cpu_fwd`, `opencl_fwd`, and `vulkan_fwd` exist). |

### Track E — Correctness Metrics & Performance Regression Gates

Design: [2026-12-26-correctness-and-perf-gates-design.md](superpowers/specs/2026-12-26-correctness-and-perf-gates-design.md) · Plan: [2026-12-26-correctness-and-perf-gates.md](superpowers/plans/2026-12-26-correctness-and-perf-gates.md)

**Track status:** `E1` is **done and merged** on `main` (`#375`, `bea0079`). `E2`–`E7` remain hardware-gated (or `backlog`) and are scheduled only on matching hosts.

| ID | Priority | Status | Owner / Host | Target Files / Scope | Acceptance Criteria & Verification |
|---|---|---|---|---|---|
| **E1** | `P0` | `MERGED` (`#375`, `bea0079`) | Automated PM / Linux runner | Tasks 1–6 in `2026-12-26-correctness-and-perf-gates.md` (`src/correctness.rs`, `tests/backend_matrix.rs`, `src/verify.rs`, `scripts/regression_gate.py`, `.github/workflows/ci.yml`) | **Done and merged on `main`** (`#375`, `bea0079`): `LogitMetrics` + `ToleranceProfile`, 9-fixture / 8-mode Tier 1 parity matrix (incl. CUDA & `JOSHUA_MATRIX_JSON`), `joshua verify` (`schema_version: 1`, exit `0`/`1`/`2`), stdlib `scripts/regression_gate.py` + `benchmark-tools` CI hook, and docs sync (`SPEC.md`, `PLAN.md`, `cli-reference.md`). |
| **E2** | `P1` | `needs-hardware` | Kleya (RTX 5060 Ti, Arc B50, CPU) & M5 Pro (Metal) | Real-model baselines (unblocked: `E1` merged) | Ready for automated PM scheduling on matching hosts (`E1` merged): capture initial `joshua verify` baselines across dense Qwen3 and MoE Qwen4-35B-A3B (`f32`/`f16`/`q8` KV), verify `regression_gate.py` self-check passes, and calibrate `ToleranceProfile` thresholds from measured drift/noise. |
| **E3** | `P1` | `needs-hardware` | Kleya (RTX 5060 Ti CUDA) | Long-context stress profile (unblocked: `E1` merged) | Ready for automated PM scheduling on CUDA host (`E1` merged): run `joshua verify` at `16k` context with multi-chunk prefill and compressed KV caches (`f16`/`q8`) to catch `#269`-class chunk-boundary and `SeqKvCache::grow` regressions. |
| **E4** | `P2` | `backlog` | Automated PM / Linux runner | External `llama.cpp` reference adapter (unblocked: `E1` merged) | Tracked for Phase 2 (`E1` merged): add a thin script/converter emitting `joshua verify --ref` directories (`meta.json`, `trace.json`, `logits.f32`) from `llama.cpp` for cross-engine numerical parity checks. |
| **E5** | `P2` | `backlog` | Kleya (CUDA) | Concurrent batching perf gate (unblocked: `E1` merged) | Tracked for Phase 2 (`E1` merged): extend `joshua verify` or add a sibling mode measuring aggregate tok/s and `p95` tail latency under concurrent continuous batching (`b=2, 4` in `src/batch_decode.rs`). |
| **E6** | `P2` | `needs-hardware` | Kleya (dual-GPU) | Multi-GPU MoE expert cache & P2P DMA profile (unblocked: `E1` merged) | Ready for automated PM scheduling on dual-GPU host (`E1` merged): capture `joshua verify` baseline covering hit rate, bounded VRAM growth, and parity on two-tier GPU expert cache + PCIe P2P DMA configurations. |
| **E7** | `P2` | `needs-hardware` | Apple Silicon Linux (`aarch64`) | Aurora Silicon baseline profile (unblocked: `E1` merged; still gated on `A3`) | Ready for automated PM scheduling on Aurora Silicon hardware once `A3` lands (`E1` merged): run `joshua verify` on real Aurora Silicon hardware (AGX `0x106B` Vulkan + pure-Rust DRM ANE driver) and store its pinned baseline. |
