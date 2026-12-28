# Joshua Engine Specification & Architecture Reference

**Repository state:** `main` @ `ce770f5` (2026-12-27); merged on `main`: `E1` correctness & perf gates (`#375`, `bea0079`), unified local pre-push quality gate (`#378`, `76d2fc3`), and pure-Rust ANE driver rustfmt alignment (`#377`, `ce770f5`)
**Companion documents:**
- [PLAN.md](PLAN.md) — completed-work ledger, active backlog, and automated project manager operating protocol
- [AGENTS.md](../AGENTS.md) — standing engineering rules (performance, memory, DRY, verification)
- [README.md](../README.md) — user-facing quick start, CLI, and HTTP API reference

---

## 1. Purpose, Core Invariants & Non-Goals

Joshua is a Rust LLM inference engine designed for local and edge execution across CPU, mmap, and optional GPU/NPU accelerators, exposing OpenAI-, Anthropic-, llama.cpp-, vLLM-, and Ollama-compatible HTTP APIs.

### Core Invariants

1. **Pure-Rust default build.** `cargo build` requires only a Rust toolchain (minimum **1.89**, set by stabilized AVX-512 intrinsics in `core::arch`) and zero C/C++ dependencies. Optional C++ exists only outside the default build (`crates/joshua-llamacpp-npu`, runtime-loaded SYCL bridge `libjoshua_sycl`, and CUDA kernel PTX compilation when `--features cuda` is enabled).
2. **Bounded memory & mmap weight sharing.** GGUF weights stay memory-mapped in the OS page cache and shared across engine clones/sessions. MoE expert pools, large PLE n-gram tables, and quantized token-embedding tables are **never** materialized wholesale as F32 or copied privately per session. Streamed-load fallbacks and backend capability checks must remain intact.
3. **Numerical parity & accumulation stability.** Optimizations, fusions, KV compression, CUDA Graph capture, and batched decode must preserve tensor shapes, dtypes, device placement, expert order, and accumulation order where possible. Any rounding change requires explicit parity verification on the tiny GGUF fixtures in `tests/common` (plus an accelerator test when device code changes) before tolerances are ever adjusted.
4. **Shared abstractions over duplicated glue.**
   - HTTP API layers (OpenAI, Anthropic, Ollama, llama.cpp-native, Responses) share one request-to-`GenerationOptions` mapping, one model-name resolver, one streaming framer per wire format, and one error-envelope builder per wire format.
   - Binaries and subcommands share one model-load flag definition (`src/serve_cli.rs`, incl. `joshua verify`).
   - Loaders and verification reuse shared modules: `src/attention/`, `src/correctness.rs`, `src/cuda_fusions.rs`, `src/moe/`, `src/mhc.rs`, `src/token_embedding.rs`, `src/raw_block.rs`, `src/stream_prefill.rs`, `src/batch_decode.rs`, `src/kv_compress.rs`, and `src/native_session.rs`.

### Non-Goals

- Changing model attention geometry (sliding-window size, RoPE/YaRN scaling, sparse-attention top-k) per request; geometry is fixed from GGUF metadata at load.
- Unbounded VRAM or RAM allocation per session.
- Replacing the pure-Rust CPU/default path with mandatory native runtime dependencies.

---

## 2. Supported Models, Quantizations & Protocols

### Model Families & Loaders

| Family / Architecture | Loader Path | Notes |
|---|---|---|
| Qwen 1 / 1.5 / 2 / 2.5 (incl. MoE, VL text), Qwen3, Qwen3-MoE, Qwen3-Next, Qwen3.5 (dense/MoE) | `src/quantized_qwen.rs`, `src/quantized_qwen/` | Native shared-weight loader; prefix-rewindable KV and recurrent state checkpoints; CUDA/Metal/Vulkan fast paths |
| **Qwen4-35B-A3B (`qwen4exp`)** | `src/quantized_qwen.rs`, `src/quantized_qwen/qwen4exp.rs` | N-part split GGUFs, `--ple` (`JOSHUA_PLE_PATH`) host-resident engram table, merged projections, dense `qwen4exp`, raw-dtype `token_embd`, built-in MTP (`blk.40` / `nextn.*`), CUDA DeltaNet/HC/routing fusions, `HybridCudaGraph` |
| DeepSeek-MoE, V2 / V2.5 / V3 / R1, Kimi-K2 / K2.5, Moonlight, Kimi-Linear, Kimi K3, GLM-4.5–5.3-Flash | `src/quantized_deepseek2.rs` | MLA compressed latent cache, KDA / attention residuals, shared CUDA fusions |
| DeepSeek-V4 / V4-Flash / V4.1-Flash | `src/quantized_deepseek4.rs` | Hyper-connections, CSA/HCA KV compression, IQ2_XXS/MXFP4 experts, bounded VRAM expert cache, parallel pread & cross-layer expert prefetch, shared CUDA fusions |
| Nemotron | `src/quantized_nemotron.rs` | Native loader with shared CUDA fusions |
| Llama / Mistral / Mixtral, Gemma 1–3, LFM2, Phi-2 / Phi-3, ChatGLM | Vendored `candle-transformers` loaders + `src/raw_block.rs` | Generic `RawBlock` quant support; embeddings on `llama`/`qwen2`/`qwen3` |
| Whisper (STT) | Pure-Rust pipeline | CPU-only transcription (`/v1/audio/transcriptions`, `joshua transcribe`) |

### Quantization Formats

- Floating-point: `F32`, `F16`, `BF16`
- Standard & K-quants: `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`
- I-quants, ternary & micro-scaling: `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0` (kept in block form in mmap on CPU; decoded or handled per backend capability matrix below)

### HTTP Protocols & Serving Features

- **OpenAI:** `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (bounded in-memory store), `/v1/embeddings`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/models` (`/models`), `/v1/models/{id}`
- **Anthropic:** `/v1/messages`, `/v1/messages/count_tokens`
- **llama.cpp (`llama-server`):** `/health`, `/v1/health`, `/props`, `/slots`, `/metrics`, `/tokenize`, `/detokenize`, `/chat/completions`, `/completion`, `/infill`, `/embedding`, `/apply-template`
- **vLLM:** `/load`, `/ping`, `/version`, `/metrics`, `/v1/tokenize`, `/v1/detokenize`, `/v1/score`, `/v1/rerank` (`/rerank`, `/v2/rerank`, `/reranking`)
- **Ollama:** `HEAD /`, `/api/chat`, `/api/generate`, `/api/embed` (`/api/embeddings`), `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/tokens`, pull/blobs/create/delete/copy (behind default `pull` feature)
- **Joshua control:** `/v1/models/load`, `/v1/models/unload`, `/v1/worker/info`, `/status`, `/metrics/json`
- **Cross-cutting:** MessagePack content negotiation (`src/msgpack.rs`), Jinja chat templates via `minijinja` (incl. Qwen4 `{% generation %}` tags), family-specific tool-call parsing & streaming, reasoning/thinking extraction & budgets, JSON Schema structured outputs, LoRA adapters (GGUF, Hugging Face PEFT, Ollama), optional TLS (`--features tls`), bearer API-key auth (`--api-key`), and optional distributed sharding/routing (`--features distributed`).

See [client-compatibility.md](client-compatibility.md) and [cli-reference.md](cli-reference.md) for endpoint- and flag-level details.

---

## 3. Backend & Kernel Capability Matrix

| Capability | CPU | CUDA (`--features cuda`) | Metal (`--features metal`) | Vulkan (`--features vulkan`) | OpenCL (`--features opencl`) | SYCL (`--features sycl`) | NPU / ANE |
|---|---|---|---|---|---|---|---|
| **Quantized GEMV / GEMM & SIMD** | AVX-512, AVX2 (`x86_64`), NEON, `dotprod`, `i8mm`, ARMv9 `SME` (`aarch64`); scalar fallback (`JOSHUA_SIMD`) | `fast_mmvq` / `fast_mmq` (incl. `sm_120` MMQ audit + zero-amax fix, `PreQuantizedQ8_1Mmq`, fused sibling MMVQ); `dp4a` routed MoE | Standard GGUF quants + indexed multi-expert `mul_mat_id` | Generic, Mali (`0x13B5`), Mali `int8` dot product, Apple AGX (`0x106B`) subgroup GEMV (`JOSHUA_VULKAN_QGEMV`); fused tile-dequant QMM; pure-Rust SPIR-V `VK_KHR_cooperative_matrix` prefill | Native device kernels for block-quantized GGUF weights + IQ2_XXS | Native bridge (`libjoshua_sycl`, `dlopen`ed at runtime); opt-in decode megakernel (`JOSHUA_MEGAKERNEL=1`) | Crash-isolated shim (`crates/joshua-llamacpp-npu`, `crates/joshua-mock-npu`); pure-Rust Linux DRM ANE driver (`crates/joshua-ane-npu`, ABIs 0/1/2/3) |
| **KV cache formats (`--kv-cache-type`)** | `f32`, `f16`, `q8` | Native `f32`, `f16`, `q8` (incl. CUDA Graphs & FlashAttention-2) | Native `f32`, `f16`, `q8` | Native `f32`, `f16`, `q8` | `f32` (fallback otherwise) | `f32` (fallback otherwise) | Plugin-managed |
| **Fused Attention** | Fused CPU decode path (`src/attention/cpu.rs`) | Split-K GQA decode (grouped-GQA CTA tiling); tiled FlashAttention-2 prefill (`F32`/`F16`/`Q8`); Tensor Core `mma.sync` (`sm_80+`) for `dk == dv in {64, 128, 256}` & `min_seq = 32` | Fused SDPA decode & prefill (`F32`/`F16`/`Q8`), head dims ≥ 32 | Tiled/subgroup SDPA decode & causal prefill (`F32`/`F16`/`Q8`, `JOSHUA_VULKAN_SDPA=0` opt-out) | Standard device ops | Standard device ops | N/A |
| **Decode Fusions & GPU Argmax** | Fused SIMD dequant+dot | `src/cuda_fusions.rs`: shared `Q8_1` quant, `swiglu_f32`, `mul_sigmoid`, `residual_add_rms_norm`, `qk_norm+rope+kv_append` (Qwen, DeepSeek, Nemotron); `argmax_f32` (`src/cuda_argmax.rs`) | Metal decode fusions; shared GPU argmax (`src/gpu_argmax.rs`) | Vulkan decode fusions; shared GPU argmax (`src/gpu_argmax.rs`); hazard-tracked barriers (`JOSHUA_VULKAN_STRICT_BARRIERS=1` override) | Async queue | Async queue + transfer queue | N/A |
| **CUDA Graphs / Batched Decode** | N/A (single-row host path) | `CudaDecodeGraph` (dense) & `HybridCudaGraph` (Qwen4/hybrid segments + GPU-side `(layer, expert_id) -> slot` table; `JOSHUA_CUDA_GRAPH=0` opt-out); batched GQA decode (`b > 1`) | Serial + standard Metal dispatch | Serial + standard Vulkan dispatch | Serial | Opt-in persistent decode megakernel (dense Qwen-family) | N/A |
| **Zero-Copy / Huge Pages** | mmap + `MADV_WILLNEED` + THP / 2 MiB / 1 GiB / 16 KiB / 32 MiB huge pages | Host experts borrowed from mmap; pinned/transfer stream uploads | Unified memory zero-copy Metal mmap | `VK_EXT_external_memory_host` zero-copy mmap; 128 MiB sub-allocated pools | `CL_MEM_USE_HOST_PTR` zero-copy on unified memory | Device buffer upload | `MAP_SHARED` DRM BOs (ANE) |

### Cross-Backend Execution Features

- **Iteration-level continuous batching decode (`src/batch_decode.rs`).** Leader-follower rendezvous groups concurrent single-token decode steps from independent requests into one batched forward pass (no background worker thread). At `b == 1` it bypasses queueing/coalescing to preserve serial CUDA Graph / in-graph argmax latency. `DEFAULT_DECODE_BATCH = 4` (matching `mmvq_gguf.cu`'s 4-warp path for exact greedy parity); `MAX_DECODE_BATCH = 8` (configurable via `JOSHUA_MAX_DECODE_BATCH`).
- **MoE placement & multi-tier caching (`src/moe/`, `src/quantized_qwen/cuda.rs`, `src/residency.rs`).**
  - `--expert-placement auto|device|host` and `--vram-expert-cache auto|0|<MiB>`.
  - Two-tier GPU expert cache (Tier-1 CUDA + overflow secondary GPU) and same-vendor PCIe P2P DMA + pinned cross-backend transfers (`vendor/candle-core/src/cuda_backend/`, `vendor/candle-core/src/sycl_backend/`, `vendor/candle-core/src/tensor.rs`; PRs `#327`, `#328`, `#331`).
  - `GateUpCache` overlaps Tier-1 CUDA hits with CPU misses (`run_partitioned`), defaults Qwen4 CUDA cache to full gate/up/down slots (`JOSHUA_QWEN4_CUDA_DOWN=0` keeps gate/up only), and batches multi-token speculative verification (`GateUpCache::verify`).
  - Opt-in `--cache-aware-routing` swaps near-tie decode misses to resident experts (never during prefill).
- **Speculative decoding (`src/speculative.rs`, `src/native_session.rs`).**
  - `O(1)` `NgramDrafter` for prompt-lookup drafting (`--speculative N`).
  - Built-in MTP drafting (`--mtp`) incl. Qwen4 `blk.40` / `nextn.*` with cost-aware draft length & 32k-id draft head.
  - `--draft-cached N` (batched cached-experts drafting) and `--draft-model PATH`.

> **Unverified status notice:** PRs `#365` (Metal `mul_mat_id`, fusions, Q8 KV), `#371` (Metal encoder drop fix), and `#372` (modularized `src/attention/metal.rs`) have **not** been compile- or runtime-tested on macOS because CI has no macOS runner. Aurora Silicon (`#354`) has passed Kleya Vulkan/mock-ANE/cross-compile tests, not real Apple Silicon Linux hardware qualification. See Section 6 and [PLAN.md](PLAN.md).

---

## 4. Codebase Architecture Map

```text
src/
├── attention/                  # Modularized in PR #372 (split from 9,625-line attention.rs)
│   ├── mod.rs                  # Public API, cached_attention*, repeat_kv, mask_for, unified decode dispatch
│   ├── cpu.rs                  # CPU decode & GEMM attention fallback
│   ├── cuda.rs                 # CUDA fused GQA decode, FlashAttn-2 & Tensor Core mma.sync prefill, pos-indirect append
│   ├── metal.rs                # Metal fused SDPA (F32/F16/Q8)
│   ├── vulkan.rs               # Vulkan tiled/subgroup SDPA (F32/F16/Q8)
│   ├── kv_cache.rs             # KvCache, SeqKvCache (atomic Q8 grow, fork/truncate/compact)
│   ├── rope.rs                 # Rope, RopeStyle, inv_freq, mrope_text_mask
│   └── tests.rs                # Shared attention parity tests
├── batch_decode.rs             # Iteration-level continuous batching decode coordinator (b <= 8)
├── correctness.rs              # Shared LogitMetrics, ToleranceProfile presets, and evaluate_logits gate
├── cuda_argmax.rs              # CUDA single-block / in-graph argmax_f32
├── cuda_fusions.rs             # Shared CUDA launchers: swiglu, mul_sigmoid, residual+rmsnorm, shared_mmvq_qmatmuls
├── engine.rs & src/engine/     # Engine lifecycle, admission, cache_plan, device, external_draft, footprint, metadata, mmap
├── gpu_argmax.rs               # Shared Metal/Vulkan GPU argmax
├── kv_compress.rs              # --kv-cache-type f32|f16|q8 definitions & load-scope guard
├── moe.rs & src/moe/           # Shared MoE routing, cache_aware.rs, predict.rs, route_cuda.rs
├── native_session.rs           # Shared LayerStack execution, checkpoints, MTP/speculative rollback
├── quantized_qwen.rs           # Qwen 1–4 loader + forward paths
├── quantized_qwen/
│   ├── cuda.rs                 # GateUpCache (overlap + batched verify), DeltaNet CUDA helpers
│   ├── cuda_graph.rs           # CudaDecodeGraph & HybridCudaGraph (GPU slot table)
│   ├── delta_cuda.rs           # Gated DeltaNet CUDA kernels
│   ├── hc_cuda.rs              # Hyper-connection CUDA kernels
│   ├── metal.rs                # Metal fast paths
│   ├── qwen4exp.rs             # Qwen4-35B-A3B hyper-connections, QSA, host PLE, MTP
│   └── vulkan.rs               # Vulkan fast paths
├── quantized_deepseek2.rs      # DeepSeek V2/V3/R1, Kimi-K2/Linear/K3, GLM-4.5+
├── quantized_deepseek4.rs      # DeepSeek-V4/V4.1-Flash
├── quantized_nemotron.rs       # Nemotron
├── serve_cli.rs                # Shared CLI model-load flags
├── speculative.rs              # O(1) NgramDrafter & speculative verification helpers
├── verify.rs                   # Tier 2 `joshua verify` subcommand (schema_version: 1 JSON, exit 0/1/2)
└── distributed/                # --features distributed (discovery, multicast, shard.rs, collective.rs)

crates/
├── joshua-ane-npu/             # Pure-Rust Linux DRM ANE driver (ABIs 0/1/2/3, no libane.so)
├── joshua-llamacpp-npu/        # Non-default C++ llama.cpp/mtmd adapter plugin
├── joshua-mock-npu/            # Mock NPU plugin for shim tests
└── joshua-ui/                  # Web UI frontend (host + wasm32-unknown-unknown)

vendor/
├── candle-core/                # Vendored candle with cuda/metal/opencl/vulkan/sycl backends, fast_mmq, fast_mmvq
├── candle-kernels/src/         # CUDA kernels: flash_attn.cu, flash_attn_tc.cu, mmq_gguf/, mmvq_gguf.cu, moe/, swiglu.cu, qwen4*.cu, gated_delta.cu, argmax.cu, ...
└── candle-metal-kernels/       # Metal kernels (incl. mul_mat_id, SDPA, Q8 KV)
```

---

## 5. Summary of Delivered Engineering Work (December 2026)

This section summarizes what was delivered on `main` between `2026-12-09` and `2026-12-27` (PRs `#303`–`#378`) so reviewers and automated project managers have a complete record without mining chat history:

1. **Qwen4-35B-A3B Full Support & Kernel Tuning (PRs `#303`–`#315`).** Implemented Approach 3 from the [2026-12-09 design spec](superpowers/specs/2026-12-09-qwen4-35b-a3b-design.md): multi-part split GGUFs, `--ple` host-resident engram sidecar, merged `qwen4exp` tensors, dense support, raw-dtype `token_embd`, Qwen4 Jinja `{% generation %}` tags & `reasoning_effort`, built-in `blk.40` MTP speculative decoding, prefill workspace reservation (`#315`), default prefill chunk 1024 (`#314`), full CUDA expert cache slots by default (`#307`), QSA mask slab reuse (`#308`), and fused CUDA kernels for hyper-connections (`#309`), DeltaNet (`#310`, `#313`), MoE routing (`#311`), and MLP elementwise ops (`#312`).
2. **Multi-GPU Expert Caching, P2P DMA & Cache-Aware Routing (PRs `#322`–`#332`, `#340`).** Fixed DeepSeek-V4 VRAM cache placement (`#322`), added opt-in `--cache-aware-routing` (disabled during prefill, `#325`/`#329`), PCIe P2P DMA (`#327`), secondary GPU expert cache (`#328`), two-tier GPU overflow cache (`#331`), Qwen prefill/cache separation & B50 matmul tuning (`#332`), and CUDA gate/up-on-device (`#340`).
3. **Correctness & Stability Fixes (PRs `#339`, `#360`, `#370`, `#371`).** Bounded contiguous `memcpy_dtod` in `SeqKvCache::append` to fix multi-chunk CUDA KV corruption (`#339`), made Q8 KV cache growth atomic with CUDA scale-shape validation (`#360`), aligned non-cache MoE `expert_device` to CPU when dense weights resolve to CPU (`#370`), and dropped the Metal command encoder before moving `MetalStorage` device (`#371`).
4. **Aurora Silicon (Apple Silicon Linux) Acceleration & Pure-Rust ANE Driver (PR `#354`).** Implemented Approach C from the [2026-12-23 design spec](superpowers/specs/2026-12-23-aurora-silicon-acceleration-design.md): 16 KiB / 32 MiB huge pages, Vulkan 1.3/1.4 negotiation, `VK_EXT_external_memory_host` zero-copy mmap weights, Apple AGX (`0x106B`) subgroup GEMV, fused tile-dequant QMM, pure-Rust SPIR-V `VK_KHR_cooperative_matrix` prefill GEMM, fused Vulkan SDPA, hazard-tracked barriers, `aarch64` `dotprod`/`i8mm`/ARMv9 `SME` SIMD kernels, and a pure-Rust Linux DRM ANE driver (`crates/joshua-ane-npu`) supporting all four ABIs (0/1/2/3) with `libloading`/`libane.so` removed.
5. **Performance Waves 1–3 (PRs `#341`–`#342`, `#345`–`#353`, `#355`–`#369`).**
   - *KV cache & attention:* Opt-in `--kv-cache-type f16|q8` (`#348`) extended natively across CUDA (incl. CUDA Graphs, `#350`, `#356`), Metal (`#359`, `#365`), and Vulkan (`#359`, `#364`); CUDA fused GQA decode (`#341`), tiled FlashAttention-2 prefill (`#352`, `#355`), Tensor Core `mma.sync` FlashAttention-2 (`#361`), and Q8 / `d=256` / `min_seq=32` + grouped-GQA decode tiling (`#367`).
   - *Decode fusions & CUDA Graphs:* Dense `CudaDecodeGraph` (`#342`), MoE Tier-1 CUDA/CPU overlap + vectorized `swiglu_f32` (`#351`), GPU `argmax_f32` (`#353`), Q8_1 `__dp4a` routed MoE + fused `SwiGLU+Q8_1` + batched `draft_cached` (`#357`), dense decode fusions (`#358`), batched GQA decode + `HybridCudaGraph` (`#362`), shared CUDA fusions for DeepSeek & Nemotron (`#363`), `sm_120` MMQ audit + zero-amax fix + `PreQuantizedQ8_1Mmq` + fused sibling MMVQ (`#366`), and batched `GateUpCache::verify` + fused `HybridCudaGraph` with GPU-side slot table + `O(1)` `NgramDrafter` (`#369`).
   - *Serving & prefetch:* DeepSeek-V4 cross-layer expert prefetch (`#345`), parallel pread (`#347`), prefill layer read-ahead (`#349`), cost-aware MTP draft length & 32k-id head (`#346`), and iteration-level continuous batching decode (`b <= 8`, `#368`).
   - *Cross-backend parity:* Metal `mul_mat_id` MoE + fusions + native Q8 KV (`#365`); Vulkan decode fusions + native Q8 KV + tiled/subgroup SDPA prefill (`#364`).
6. **Refactor & DRY Consolidation (PR `#372`).** Consolidated CUDA fusions (`mul_sigmoid`, `swiglu`, `residual_add_rms_norm`, `shared_mmvq_qmatmuls<const N: usize>`) into `src/cuda_fusions.rs`, deleted `src/moe/mlp_cuda.rs` and duplicate wrappers, unified fused attention decode dispatch (`attention::cached_attention_decode_qk_fused`), and split the 9,625-line `src/attention.rs` into the `src/attention/` module directory.

---

## 6. Verification & Hardware-Gate Matrix

### Automated GitHub Actions CI (`.github/workflows/ci.yml`)

| Job Name | Gating? | What It Verifies |
|---|---|---|
| `GGUF source parity diagnostic` | Yes | Python unit tests for `scripts/test_gguf_source_parity.py` |
| `benchmark evaluation gates` | Yes | Python unit tests for `kernels-cubecl/benchmarks/test_*.py`, `scripts/test_prefix_locality.py`, and `scripts/test_regression_gate.py` |
| `test (default features)` | Yes | `cargo check --release` and `cargo test --release --tests` (pure-Rust build, Rust `1.89.0`) |
| `real-client tests (openai, ollama)` | Yes | `scripts/client-tests.sh` (Python & Node OpenAI/Ollama SDKs against live `joshua serve`) |
| `joshua-ui (host + wasm32)` | Yes | `fmt`, `check`, `test`, and `clippy -D warnings` on host and `wasm32-unknown-unknown` |
| `check (--features opencl,vulkan,sycl)` | Yes | `cargo check --release --all-targets --features opencl,vulkan,sycl,distributed` (compile-only, no GPU) |
| `test (--features distributed)` | Yes | `cargo check/test --release --features distributed` (loopback tests + `cluster_linear` example) |
| `multicast loopback (needs IPv4 multicast permission)` | No | `--ignored multicast` loopback test (`continue-on-error: true`) |
| `lint (non-blocking)` | No | `cargo fmt --all -- --check` and `cargo clippy --release --all-targets --features distributed` (pre-existing drift + `src/distributed/shard.rs` clippy error) |

### Correctness Metrics & Performance Regression Gates

1. **Shared correctness core (`src/correctness.rs`).** Pure-Rust math module reused by both Tier 1 and Tier 2. Computes row-wise `f64` `log_softmax` metrics (`LogitMetrics`: forward `kl_div_mean`/`kl_div_max`, symmetric `js_div_mean`/`js_div_max`, `cosine_sim_min`/`cosine_sim_mean`, `max_abs_diff`, `rms_diff_max`, `top1_agree_rate`, `top5_overlap_rate`, optional `delta_nll_mean`/`delta_nll_max`, `greedy_sha256`, and unconditional non-finite counts) and checks them via `evaluate_logits` against eight `ToleranceProfile` presets (`exact-same-backend`, `batched-decode-gpu-f32`, `batched-decode-gpu-compressed`, `cross-backend-f32`, `compressed-kv-f16`, `compressed-kv-q8`, `moe-cross-backend`, and `synthetic-moe-cross-backend`).
2. **Tier 1 cross-backend parity matrix (`tests/backend_matrix.rs`).** Exercises all six backends (`cpu`, `cuda`, `metal`, `vulkan`, `opencl`, `sycl`) across nine tiny GGUF fixtures (`llama`, `qwen3`, `qwen3_q4k`, `qwen3moe`, `qwen4exp`, `qwen4exp_dense`, `deepseek2`, `deepseek4`, `nemotron`) and eight operational modes: (1) short prefill, (2) long multi-chunk prefill (`chunk=64` vs. single-pass), (3) teacher-forced decode continuation (`8` steps), (4) KV cache compression (`f32`/`f16`/`q8` via `with_kv_cache_type` and `effective_kv_cache_type()`), (5) prefix rewind / KV truncation, (6) batched decode (`forward_sequences` / `forward_batch_decode` `b=2,4` vs. `b=1`), (7) CUDA Graph vs. eager parity via scoped `with_cuda_graph`, and (8) MTP draft rollback & LoRA device isolation. Every cell emits an explicit status (`passed`, `failed`, `skipped_no_device`, `skipped_not_compiled`, `unsupported`); setting `JOSHUA_MATRIX_JSON=<path>` writes the full report and counts as JSON.
3. **Tier 2 CLI verification (`joshua verify` in `src/verify.rs`).** Flattens `ModelLoadArgs` (`src/serve_cli.rs`), runs warmup + measured prefill/decode probes, optional `Engine::perplexity` scoring, optional `--check-modes`, and `--save-ref` / `--ref` / `--compare-cpu` reference comparisons, emitting a `schema_version: 1` JSON artifact with host RSS (`host_memory_kib`), device VRAM (`device_memory_bytes`), and single-run `cpu_fallback_count` delta. Exits `0` on pass, `1` on correctness/NaN/runtime failure, and `2` when an explicitly requested backend is unavailable or not compiled in. See [cli-reference.md](cli-reference.md#joshua-verify).
4. **Baseline regression gate (`scripts/regression_gate.py`).** Python 3 stdlib-only comparator consuming baseline and candidate `VerifyReport` (`schema_version: 1`) JSON artifacts. Enforces metadata comparability (`backend_resolved` unless `--allow-cross-backend`, `model_bytes`, `prompt_sha256`, `prompt_tokens`, `decode_tokens`, `ppl_sha256`, `ppl_tokens`, `n_ctx`), `ToleranceProfile` + `delta_ppl_rel` checks, zero non-finite tolerance, RSS/VRAM/fallback growth caps, and IQR-gated throughput regression checks (`decode_tps`, `prefill_tps`, warning on `ttft_ms`). Exits `0` (pass, or warn without `--strict`), `1` (hard fail or warn with `--strict`), or `2` (inconclusive).

### Gaps NOT Covered by Automated CI

An automated project manager must **never** assume CI passing covers these surfaces:

1. **CUDA compile & runtime tests** (e.g., `cargo test --features cuda`, `sm_80`/`sm_120` kernels, CUDA Graphs, `GateUpCache`, FlashAttention-2).
2. **Real Vulkan GPU execution** (Intel ANV, AMD RADV, Apple AGX `0x106B`, Mali `0x13B5`).
3. **macOS / Metal compile & runtime** (`#[cfg(feature = "metal")]`, `vendor/candle-metal-kernels/`, `src/attention/metal.rs`).
4. **Aurora Silicon real-hardware qualification** (`aarch64` `dotprod`/`i8mm`/SME execution, 16 KiB/32 MiB huge pages, `VK_EXT_external_memory_host`, DRM ANE `/dev/accel/accel*`).
5. **SYCL real-GPU execution** (persistent megakernel cross-work-group sync via `scripts/sycl-megakernel-hw-check.sh`).
6. **Real-model throughput, memory, and numerical parity benchmarks** (e.g., Qwen3-14B, Qwen4-35B-A3B, DeepSeek-V4).
