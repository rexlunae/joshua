# joshua

A pure-Rust LLM inference engine — a Rust clone of [Cactus](https://github.com/cactus-compute/cactus).

No C or C++ dependencies.  CPU inference runs entirely in safe Rust via
[candle](https://github.com/huggingface/candle) (HuggingFace's native Rust ML
framework) and [tokenizers](https://github.com/huggingface/tokenizers).

---

## Features

| Feature | Details |
|---|---|
| **Pure Rust** | Zero C/C++ dependencies — `cargo build` requires only a Rust toolchain |
| **mmap loading** | The GGUF file is memory-mapped like llama.cpp: weights live in the OS page cache, shared across engine clones — and a model that fits in RAM is prefetched whole at load (`MADV_WILLNEED`), so inference never re-reads weights from disk |
| **Huge pages** | Transparent 2 MiB pages (`MADV_HUGEPAGE`, default on Linux) or explicit 2 MiB / 1 GiB (`MAP_HUGETLB`) backing to cut TLB misses on large models |
| **OpenAI-compatible** | Drop-in replacement for `/v1/chat/completions`, `/v1/embeddings`, `/v1/models` |
| **Streaming** | Server-Sent Events (SSE) for token-by-token streaming |
| **GGUF support** | Llama/Mistral/Mixtral, Gemma 1–3, every GLM generation (ChatGLM2/3, GLM-4, GLM-4.1V text, GLM-OCR, GLM-4.5/4.6/4.7 incl. Air and Flash, GLM-5/5.1/5.2, GLM-5.3-Flash), LFM2, Phi-2, Phi-3, every Qwen generation (Qwen 1, Qwen1.5/2/2.5 incl. MoE, Qwen2/2.5-VL and Qwen3-VL text, Qwen3, Qwen3-MoE, Qwen3-Next, Qwen3.5 dense/MoE, Qwen3.8-Flash-Next / `qwen4exp`, Bonsai 1-bit / 2-bit), DeepSeek-MoE, DeepSeek-V2/V2.5/V3/R1, DeepSeek-V4 / V4-Flash, DeepSeek-V4.1-Flash, every Kimi generation (Kimi-K2 / K2.5, Moonlight, Kimi-VL text, Kimi-Linear, Kimi K3) (dense DeepSeek-LLM / Coder / R1-Distill load as `llama` / `qwen2`) |
| **Quant formats** | Every GGUF weight format llama.cpp writes: F32/F16/BF16, Q4_0…Q8_1 and the k-quants (candle's kernels), plus in-mapping decoders for the i-quants small-model GGUFs use (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS), BitNet's ternary TQ1_0 / TQ2_0, MXFP4 / NVFP4 and Bonsai's Q1_0 / Q2_0 — each bit-identical to llama.cpp's `dequantize_row_*`, with matmuls that keep the blocks in the mmap instead of materialising f32.  One generic `RawBlock` layer serves every loader, candle's stock ones (Llama, Gemma, Phi, …) included |
| **Fused SIMD kernels** | AVX-512 and AVX2 (x86-64) and NEON (aarch64) dequant+dot fusion — the weights decode inside the dot in registers — for Q8_0/Q2_K/Q4_K, IQ2_XXS, MXFP4 and Bonsai's Q1_0/Q2_0 (also Q6_K on x86-64 and Q5_K on AVX2; the other i-quants, TQ1_0/TQ2_0 and NVFP4 on AVX-512), plus parallel SIMD matmuls for the other k-quants; the widest ISA the CPU has is picked at startup (`JOSHUA_SIMD` overrides) |
| **Chat templates** | Renders the model's own `tokenizer.chat_template` from the GGUF (Jinja via pure-Rust minijinja); ChatML fallback |
| **Tool calling** | OpenAI-compatible `tools` / `tool_calls` (streamed as argument deltas) and Anthropic `tool_use`, parsing each family's own call format — Hermes / Qwen / Qwen3-Coder, Mistral, Llama 3.x JSON, pythonic (Llama 3.2 / 4, LFM2), Nemotron, Phi-4-mini, DeepSeek V3 / R1 / V3.1 / V3.2 / V4 / V4.1, Kimi K2 / K3, GLM-4.5+, gpt-oss harmony and FunctionGemma — picked from the chat template (see [Tool calling](#tool-calling)) |
| **Embeddings** | Dense sentence embeddings for llama / qwen2 / qwen3 embedding models, with GGUF pooling metadata |
| **KV-cache reuse** | Multi-turn requests continue from a warm model pool and prefill only the new suffix — including across *context edits*: when an agent harness truncates or replaces middle blocks, the pooled session's KV state is rewound to the longest common token prefix instead of being cleared (Qwen and DeepSeek-V2/V3/K2 loaders; models with recurrent layers — Qwen3-Next, Qwen3.5, DeepSeek-V4/V4.1 — rewind to a state checkpoint at a prefill or turn boundary and re-prefill only the divergence). DeepSeek MLA caches the compressed latent (`c_kv` + `k_pe`) instead of the reconstructed per-head K/V, cutting KV memory ~70× |
| **Speculative decoding** | `--speculative N` drafts up to N tokens per step by prompt lookup and verifies them in one forward pass, rolling the KV cache back past the first rejection — output unchanged (token-identical when greedy, same distribution when sampling), fewer weight sweeps on repetitive output; `--draft-model PATH` drafts with a small model sharing the tokenizer instead (qwen-family, `deepseek2`-family and `deepseek4` loaders with a rewound-able KV cache, including the recurrent DeltaNet and KDA hybrids, whose running state is snapshotted before a pass and replayed on rollback; on `qwen4exp`'s PLE convolutions and candle's stock loaders the flag warns and is ignored) |
| **Speculative expert prefetch** | Decode fires `MADV_WILLNEED` for each MoE layer's *predicted* experts (the ids its router chose last step — routing is temporally local) before any layer runs, so expert pages stream in behind compute instead of faulting on demand (`deepseek4` loader) |
| **GPU (optional)** | `--features cuda`, `metal`, `opencl`, `vulkan` or `sycl` route inference through candle's GPU backends |
| **NPU / llama.cpp interop (optional)** | Vendor plugins run in a crash-isolated shim process; a llama.cpp adapter brings every ggml backend (Hexagon NPU, CANN, CUDA, Vulkan, …) |
| **Vision (optional)** | OpenAI-style image messages routed through llama.cpp's `mtmd` (Qwen2.5-VL, Gemma 3, LLaVA, …) via the same isolated plugin |
| **Speech-to-text** | Whisper transcription in pure Rust: `/v1/audio/transcriptions` + `joshua transcribe` |
| **Sampling** | Temperature, top-k, min-p, top-p (nucleus), greedy — all in Rust |
| **HTTPS (optional)** | `--features tls` terminates TLS in-process via rustls — no reverse proxy needed |
| **API-key auth** | Optional `--api-key` guards the `/v1` routes with OpenAI-style bearer authentication |

---

For read-only GGUF versus HF safetensors diagnostics (including DeepSeek-V4.1
FP4 adjacent-column checks), see [GGUF source parity](docs/gguf-source-parity.md).

## Architecture

```
┌──────────────────────────┐
│  Joshua  (Rust crate)    │  ← OpenAI-compatible REST API (axum)
└──────────────────────────┘    Chat completions, embeddings, streaming
           │
┌──────────────────────────┐
│  candle  (pure Rust)     │  ← Tensor operations + quantized GGUF inference
└──────────────────────────┘    Llama / Gemma / LFM2 / Phi / Qwen2 loaders
           │
┌──────────────────────────┐
│  tokenizers (pure Rust)  │  ← BPE tokenisation from tokenizer.json
└──────────────────────────┘    HuggingFace tokenizers library
```

For the canonical specification and architecture map, see
[`docs/SPEC.md`](docs/SPEC.md). For the completed-work ledger, active backlog,
hardware-qualification gates, and automated project manager guardrails, see
[`docs/PLAN.md`](docs/PLAN.md).

---

## Requirements

| Tool | Minimum version |
|---|---|
| Rust toolchain | 1.89 |

The minimum is set by the AVX-512 kernels, whose `core::arch` intrinsics
were stabilized in Rust 1.89 (the dependency tree alone needs 1.88, for
`zip 8.6.0`).

No CMake, no C++ compiler, no CUDA toolkit required.

---

## Quick start

### 1 — Add to `Cargo.toml`

```toml
[dependencies]
joshua = { git = "https://github.com/rexlunae/joshua" }
```

### 2 — Download a model

Any GGUF model with a supported architecture works (see
[Supported models](#supported-models) below).  You also need the
`tokenizer.json` from the same HuggingFace repository — place it alongside the
`.gguf` file.

```bash
# Using the Hugging Face CLI
pip install huggingface-hub

# Download GGUF weights + tokenizer into ./weights/
huggingface-cli download \
    bartowski/google_gemma-3-1b-it-GGUF \
    gemma-3-1b-it-Q4_K_M.gguf \
    --local-dir ./weights

huggingface-cli download \
    google/gemma-3-1b-it \
    tokenizer.json \
    --local-dir ./weights
```

The layout Joshua expects:

```
weights/
├── gemma-3-1b-it-Q4_K_M.gguf   ← quantised weights
└── tokenizer.json               ← HuggingFace tokenizer
```

### 3 — Library usage

```rust
use joshua::{Engine, GenerationOptions, ChatMessage};

fn main() -> anyhow::Result<()> {
    let engine = Engine::new("./weights/gemma-3-1b-it-Q4_K_M.gguf")?;

    let messages = vec![ChatMessage::text("user", "What is Rust?")];

    let opts = GenerationOptions {
        max_tokens:  128,
        temperature: 0.7,
        ..Default::default()
    };

    let (text, usage, prefill_tps, decode_tps) = engine.complete(&messages, &opts)?;
    println!("{text}");
    eprintln!("tokens: {}/{} | prefill {prefill_tps:.0}t/s decode {decode_tps:.0}t/s",
        usage.prompt_tokens, usage.completion_tokens);
    Ok(())
}
```

### 4 — CLI

```bash
# Build (no C++ compiler needed)
cargo build --release

# One-shot completion
./target/release/joshua run \
    --model ./weights/gemma-3-1b-it-Q4_K_M.gguf \
    "Explain memory-mapped I/O in one paragraph"

# Embed texts (dense vectors, llama/qwen2/qwen3 embedding models)
./target/release/joshua embed \
    --model ./weights/nomic-embed-text-v1.5.Q8_0.gguf \
    "first text" "second text"

# Transcribe speech (Whisper model directory, pure Rust)
./target/release/joshua transcribe \
    --model ./weights/whisper-tiny \
    --language en speech.wav

# Repeatable throughput benchmark (JSON for scripts)
./target/release/joshua bench \
    --model ./weights/gemma-3-1b-it-Q4_K_M.gguf \
    --max-tokens 128 --json

# Host/build/model report to attach to a benchmark result
./target/release/joshua report --model ./weights/gemma-3-1b-it-Q4_K_M.gguf --json

# Score a corpus: perplexity / bits-per-token (the quality measurement)
# Compare a compressed checkpoint against its source on the SAME file, window
# and --bos setting — shorter windows score strictly worse, so hold them fixed.
./target/release/joshua ppl \
    --model ./weights/gemma-3-1b-it-Q4_K_M.gguf \
    --file held-out.txt --n-ctx 512 --json

# Reasoning models: switch thinking off / pick an effort, reproducible sampling
./target/release/joshua run --model ./weights/Qwen3-8B-Q4_K_M.gguf \
    --enable-thinking false --seed 7 "What is 17 * 23?"

# Start the API server (--n-ctx sets the context window; requests may narrow it).
# It binds localhost; set --api-key (and ideally TLS) before binding 0.0.0.0.
./target/release/joshua serve \
    --model ./weights/gemma-3-1b-it-Q4_K_M.gguf \
    --n-ctx 8192 \
    --addr 127.0.0.1:8080
```

`serve`, `run`, `bench` and `ppl` take the same model-load flags (`--n-ctx`,
`--device`, `--huge-pages`, the page-cache, expert-cache and placement flags,
`--speculative` / `--mtp` / `--draft-model`, `--npu-plugin`, …), so a
benchmark or perplexity run loads the model exactly as the server would.
Every subcommand and flag, with its environment variable, is listed in the
[CLI reference](docs/cli-reference.md) (generated from `--help`).

### 5 — GPU acceleration (Metal / CUDA / OpenCL / Vulkan / SYCL)

Joshua runs inference on the CPU by default, but a single build can also run
on a GPU, chosen per invocation.  Add the backend feature **at build time**
(candle compiles the kernels in):

```bash
# Apple Silicon Mac: Metal
cargo build --release --features metal

# NVIDIA GPU: CUDA (needs a CUDA toolkit; Linux/Windows)
cargo build --release --features cuda

# Any OpenCL ICD (Intel iGPU/Arc, pocl, NVIDIA): needs libOpenCL at link time
cargo build --release --features opencl

# Any Vulkan ICD (AMD RADV, Intel ANV, llvmpipe): loads libvulkan.so at runtime
cargo build --release --features vulkan

# SYCL 2020 (Intel oneAPI/LLVM): the Rust crate compiles without a SYCL
# toolchain; build the bridge with a SYCL compiler, then run with JOSHUA_SYCL_LIBRARY set
cargo build --release --features sycl
```

Then pick the device at runtime — `auto` (the default) uses the best backend
this build was compiled with and degrades to CPU with a warning; an explicit
request is strict and fails the load if the device is missing:

```bash
./target/release/joshua serve --model m.gguf --device metal      # force Metal
./target/release/joshua serve --model m.gguf --device cpu        # force CPU
./target/release/joshua serve --model m.gguf --device auto       # default
```

`--device` also accepts `cuda`, `opencl`, `vulkan` and `sycl`, and the same
selection is available as `JOSHUA_DEVICE` for the server.  The resolved device is logged at startup;
library callers use [`EngineOptions::backend`]:

```rust
use joshua::{Engine, EngineOptions, ComputeBackend};

let engine = Engine::with_options("m.gguf",
    EngineOptions::with_n_ctx(4096).backend(ComputeBackend::Metal))?;
```

**What runs on Metal.** Candle's Metal kernels cover every standard GGUF
quantisation (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1 and the k-quants Q2_K…Q8_K), so
the dense architectures, **Qwen3-MoE**, and Joshua's own **DeepSeek-V2/V3 /
Kimi-K2** loader all run quantized on the GPU — experts stay in their
on-disk quantisation rather than being dequantised to f32.  A model that
fits in unified memory (e.g. DeepSeek-V2-Lite Q4_K_M or Qwen3-30B-A3B on a
16 GB Mac) works end to end; weights are copied into Metal buffers at load,
so the file is still mmap'd but the zero-copy borrowing and huge-page tricks
are CPU-only by design.

One kernel constraint: candle's Metal backend routes single-token *decode*
through its fused attention kernel, which supports head dims ≥ 32 — every
real model (llama 64/128, Qwen 128, Gemma 256, DeepSeek MLA 64/128)
qualifies; only toy embeddings with head dim 4 need the CPU.

**What stays on CPU.** `deepseek4` (DeepSeek-V4-Flash) keeps its IQ2_XXS
routed experts on the CPU (no Metal/CUDA kernel exists for them) and runs
only the dense set on the device.  Dense weights in the formats candle has
no device kernel for (the i-quants, TQ1_0 / TQ2_0, MXFP4 / NVFP4, Q1_0 /
Q2_0) are decoded to f32 when loaded onto an accelerator, so an IQ-quant
file runs there at f32 size; on the CPU they stay in their blocks.  Whisper transcription is CPU-only.

**OpenCL and Vulkan (integrated GPUs).** Both backends run every operator
as a device kernel, keep block-quantized weights in their GGUF format on
the device (dequantized inside the matmul, for every quantisation) and
execute asynchronously; on a device with host-unified memory the OpenCL
backend aliases the memory-mapped file instead of copying it.  The routed
experts of an MoE model stay on the CPU expert kernels, and
`--dense-placement auto` measures whether the device beats the CPU on the
quantized matmul before moving the dense set there.  On Arm Mali /
Immortalis GPUs (e.g. the Orange Pi 6's Immortalis-G720) Vulkan runs a
Mali-shaped quantized GEMV, on packed int8 dot products when the driver
offers them.  See
[`docs/accelerator-backends.md`](docs/accelerator-backends.md) for the
design, the environment variables and the limits.

**SYCL (Intel oneAPI / LLVM).** The Rust crate always compiles without a
SYCL toolchain; the kernels live in a separate `libjoshua_sycl` shared
library (built from `vendor/candle-core/src/sycl_backend/bridge.cpp` with
a SYCL compiler via `cmake`), which joshua `dlopen`s at first use.  Without
`JOSHUA_SYCL_LIBRARY` it is searched for on the system library path, then as
`~/joshua-sycl/build/libjoshua_sycl.so` and `~/joshua-sycl/libjoshua_sycl.so`;
the bridge must come from the same tree as the binary, so point
`JOSHUA_SYCL_LIBRARY` at the one you built (the startup log names the file it
loaded).  Use `JOSHUA_SYCL_NATIVE=0` to
force the CPU round-trip, and `JOSHUA_SYCL_TRACE=1` to log every native
kernel and fallback.  Supported operations run as native SYCL kernels
(f32 GEMM, RMSNorm, RoPE, softmax, reductions, index/gather/scatter), and
block-quantized weights stay in their GGUF format on the device.
On Linux, `JOSHUA_SYCL_RUNTIME` can point to `libsycl.so.9` to preload
the oneAPI runtime when it is not on the system library path.

**SYCL decode megakernel (opt-in).** `JOSHUA_MEGAKERNEL=1` runs each
single-token decode step of a dense Qwen-family model (`qwen3`, `qwen`,
`qwen3vl`, `chatglm`: pre-norm attention layers with a SwiGLU MLP, every
weight on the device) as one persistent SYCL kernel launch instead of ~30
launches per layer; prefill, speculative verification and every other model
keep the op-at-a-time path, and the loader logs why a model does not
qualify.  Its GEMVs reduce each row over one sub-group instead of the
op-at-a-time kernels' work-group tree, so logits agree to rounding, not bit
for bit; `tests/sycl_megakernel_tests.rs` checks the two paths step by step
through prefill, KV-cache growth, a multi-token chunk and a rollback.  The
f32 fixtures use a 1e-5 absolute tolerance and the block-quantized fixture
1e-3; set `JOSHUA_MEGAKERNEL_GGUF=/path/model.gguf` (and optionally
`JOSHUA_MEGAKERNEL_GGUF_TOL`) to run the same comparison on a real model and
log the largest logit difference.  The persistent kernel's cross-work-group
ticket/counter synchronization has only been exercised under host emulation;
run `scripts/sycl-megakernel-hw-check.sh` on a SYCL GPU to validate it
there.  It is not yet faster than the op-at-a-time path on the Arc Pro B50.
The bridge must be built from the same tree.  Without a SYCL GPU,
`vendor/candle-core/src/sycl_backend/emu/` builds the bridge against a host
emulation of SYCL, which runs the SYCL tests (slowly) on the CPU:
`c++ -std=c++20 -O2 -fPIC -shared -DJOSHUA_SYCL_EMU_IMPL -Iemu bridge.cpp -o libjoshua_sycl.so`.

**Linux bring-up checklist.** The most common failure is
`sycl open: no SYCL devices visible` (previously the same condition was
reported misleadingly as `device ordinal out of range`) when the machine has
an Intel GPU installed. That error fires when *no* SYCL device is
enumerable at all. The usual cause is the oneAPI UR (Unified Runtime)
`level_zero` adapter's own dependencies being missing: the Level Zero driver
itself (`libze_intel_gpu.so.1`, part of the NEO package) is present, but
nothing loads it without these three:

- **Level Zero loader** `libze_loader.so.1` — no distro package on some
  releases; grab the `libze1` deb from the
  [level-zero releases](https://github.com/oneapi-src/level-zero/releases).
- **UMF** `libumf.so.1` — bundled under
  `/opt/intel/oneapi/umf/<ver>/lib` but not ldconfig-indexed.
- **hwloc** `libhwloc.so.15` — bundled under
  `/opt/intel/oneapi/tcm/<ver>/lib`.

Preflight before blaming `JOSHUA_SYCL_LIBRARY` or the runtime path:

```bash
sycl-ls --verbose   # prints every failed UR adapter with its missing .so
export LD_LIBRARY_PATH=/opt/intel/oneapi/umf/1.1/lib:/opt/intel/oneapi/tcm/1.5/lib:$LD_LIBRARY_PATH
source /opt/intel/oneapi/compiler/latest/env/vars.sh
sycl-ls             # -> [level_zero:gpu] Intel Arc ...
```

Less often, `ONEAPI_DEVICE_SELECTOR` (or a restricted filter) can hide
every device; unset it and re-run `sycl-ls` to rule that out. Once `sycl-ls`
lists the card, joshua works unchanged.

### Models larger than VRAM

A sparse MoE model is mostly routed experts, and a GPU that cannot hold all
of them can still run the model well: the *dense* set (embeddings, norms,
attention, routers, shared experts, output) is what every token touches and
what benefits from the device, while each token touches only a handful of
experts.  `--expert-placement` chooses where the routed experts of a
Qwen-family MoE or `deepseek2` model live:

| Value | Effect |
|---|---|
| `auto` (default) | `device` when `dense + experts + 1 GiB` fits the GPU's free memory (`cudaMemGetInfo` on CUDA, or `--vram-budget`), else `host`. On OpenCL and Vulkan always `host`. With neither a probe nor a budget, `device`. |
| `device` | Upload the experts too — the whole model must fit. DeepSeek-V4/V4.1 uses a bounded cache instead on supported accelerators. |
| `host` | Keep the experts in host RAM, borrowed in place from the mapping. Supported loaders can still cache hot weights on the GPU. |

`--vram-expert-cache auto` is the default for every model. Supported caches
use the VRAM left after dense weights, headroom, scratch and KV reserves.
Without a known budget, spare memory or a compatible accelerator path, no
cache is created. Use `--vram-expert-cache 2048` for a fixed 2 GiB budget or
`--vram-expert-cache 0` to disable caching without changing expert placement.

On x86-64, Qwen-family models with Q4_K/Q6_K host experts run a token's
selected experts together on the CPU matmul pool. The GPU still waits for
their outputs at each layer. To distinguish cold page faults from steady
decode, use `JOSHUA_PROFILE=1 joshua bench --model MODEL --device cuda
--expert-placement host --runs 3` and compare the first run with the repeats.

On CUDA, Qwen hybrid models keep the DeltaNet matrices on the GPU. Only the
small decay vector goes through host `expf` to preserve host rounding. Allow
60 MiB per live set of recurrent matrices on Qwen4-35B-A3B, including any
saved prefix checkpoints; a verification pass also retains its starting state.

For mmap-backed `qwen4exp` with CUDA dense layers and AVX-512 host experts,
the cache holds Q4_K gate/up pairs and their Q4_K/Q6_K down projection across
all layers and sessions. Single-token decode batches the cached projections
on CUDA while misses run on the CPU, and MTP verification passes reuse the
same cached experts one token at a time. SwiGLU and batched expert prefill
stay on the CPU. Unsupported layouts or budgets smaller than one slot fall
back to gate/up-only slots, then to the host path. Set
`JOSHUA_QWEN4_CUDA_DOWN=0` to keep gate/up-only slots on CUDA.

`--vram-budget <MiB>` (or `JOSHUA_VRAM_BUDGET`) states the memory the model
may use when there is no probe (Metal's unified memory, OpenCL, Vulkan) or
when the card is shared.  Placement can only move the routed experts: the
dense set always goes to the device, so a budget (or probed free memory) it
does not fit with 1 GiB of headroom fails the load with the two numbers
instead of running out of device memory on the first request.  The figures
are the on-disk (quantized) sizes on every backend.  `deepseek4` always
keeps its IQ2_XXS experts on the host whatever is requested.  The decision is logged at startup:

```text
INFO joshua: expert placement: host RAM — experts borrowed from the mapping,
     dense set on the device (dense 1.1 GiB, experts 17.5 GiB, device budget
     11.6 GiB, requested Auto)
```

Two things make a second concurrent conversation cheap on the device.
Weights of a Qwen-family / `deepseek2` / `deepseek4` model are loaded (and
uploaded) once and shared by every session: a new session is one
reference-count bump plus an empty KV cache, never a second copy.  And the token-embedding table is
kept quantized and gathered per row instead of being dequantized to a
private f32 copy per session (1.2 GB on Qwen3-30B-A3B, 4.7 GB on Kimi-K2).
For architectures whose sessions still own their weights, the default
concurrency and the warm-session pool are sized from the device's free
memory.  See `docs/memory-analysis.md` for the full accounting.

---

## HTTP API

One server speaks several client protocols over the same engine and model
registry:

| Protocol | Endpoints |
|---|---|
| OpenAI | `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses` (with `GET`/`DELETE /v1/responses/{id}` and `/input_items`), `POST /v1/embeddings`, `POST /v1/audio/transcriptions`, `POST /v1/audio/translations`, `GET /v1/models` (also `/models`), `GET /v1/models/{id}` |
| Anthropic | `POST /v1/messages`, `POST /v1/messages/count_tokens` |
| llama.cpp (`llama-server`) | `GET /health` (also `/v1/health`), `GET /props`, `GET /slots`, `GET /metrics`, `POST /tokenize`, `POST /detokenize`, `POST /chat/completions` |
| vLLM | `GET /load`, `GET /ping`, `GET /version`, `GET /metrics`, `POST /v1/tokenize`, `POST /v1/detokenize`, `POST /v1/score`, `POST /v1/rerank` (also `/rerank`, `/v2/rerank` and llama-server's `/reranking`) |
| Ollama | `HEAD /` heartbeat, `/api/chat`, `/api/generate`, `/api/embed` (and `/api/embeddings`), `/api/tags`, `/api/ps`, `/api/show`, `/api/version`, `/api/tokens`, and model management (`/api/pull`, `/api/blobs`, `/api/create`, `/api/delete`, `/api/copy`) against the model directory |
| joshua | `POST /v1/models/load`, `POST /v1/models/unload`, `GET /v1/worker/info`, `GET /status`, `GET /metrics/json` |

[docs/client-compatibility.md](docs/client-compatibility.md) records what
each route supports and what it does not (for example Ollama's Modelfile
settings).  The sections below cover the OpenAI and Anthropic routes in detail.

### MessagePack bodies

Every route that takes or returns JSON also speaks
[MessagePack](https://msgpack.org), negotiated per request; JSON stays the
default.  The same request and response shapes apply, encoded as MessagePack
maps instead of JSON objects.

- **Requests:** send the body with `Content-Type: application/msgpack`
  (`application/x-msgpack` and `application/vnd.msgpack` are accepted too).
  A body that is not one well-formed MessagePack value with string map keys
  is refused with 400; an empty body passes through, so bodyless GETs work
  with the same headers.  Bodies are decoded after the API-key check.
- **Responses:** send `Accept: application/msgpack` (repeated `Accept`
  fields count as one list).  MessagePack is chosen
  only when `Accept` ranks it above JSON (by q-value, an explicit type
  beating a wildcard at the same q), so `*/*`, no `Accept`, or
  `application/json, application/msgpack` all still answer JSON.  The reply
  carries the MessagePack type the client named, and `Vary: Accept`.
  Errors follow the same rule.
- **Streams** (`"stream": true`): instead of SSE (or Ollama's NDJSON), the
  body is a sequence of MessagePack values, one per event, with no extra
  framing: MessagePack values are self-delimiting, so any library's
  streaming unpacker reads them as they arrive (Python
  `msgpack.Unpacker`, JavaScript msgpackr's `unpackMultiple`/`UnpackrStream`,
  Rust `rmp_serde::Deserializer` over a reader).  Each value is the event's
  JSON `data` payload; OpenAI's terminal `[DONE]` arrives as the string
  `"[DONE]"`.  SSE event names are not sent separately because every named
  event (Anthropic, Responses) repeats its name in the payload's `type`.
  Keep-alive comments are dropped.  A client that ranks `text/event-stream`
  at least as high as MessagePack keeps SSE.

```sh
# Python: msgpack in, msgpack out.
python - <<'PY'
import msgpack, urllib.request
body = msgpack.packb({"model": "model", "messages": [{"role": "user", "content": "hi"}]})
req = urllib.request.Request("http://localhost:8080/v1/chat/completions", body,
    {"Content-Type": "application/msgpack", "Accept": "application/msgpack"})
print(msgpack.unpackb(urllib.request.urlopen(req).read()))
PY
```

The conversion happens in middleware around every route
(`src/msgpack.rs`), and `joshua route` applies it at the router too, so the
handlers themselves (and the router's traffic to its workers) stay JSON.

### `POST /v1/chat/completions`

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma-3-1b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "temperature": 0.7
  }'
```

**Streaming** — add `"stream": true` and consume SSE events:

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma","messages":[{"role":"user","content":"Count to 5"}],"stream":true}'
```

#### Request parameters

Besides `model`, `messages`, `stream` and `tools`:

| Field | Notes |
|---|---|
| `max_tokens` / `max_completion_tokens` / `n_predict` | Generation cap (`n_predict` wins, then `max_completion_tokens`); absent or `-1` generates until end of sequence or of the context; always clamped to `--max-output-tokens` and the remaining context |
| `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty` (alias `repeat_penalty`), `stop` | Unset values come from [sampling defaults](#sampling-defaults) |
| `presence_penalty`, `frequency_penalty` | OpenAI penalties, `-2.0..=2.0` |
| `repeat_last_n` | Penalty window (default 64; `0` off, `-1` the whole context) |
| `typical_p`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`, `mirostat`, `mirostat_tau`, `mirostat_eta`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` | llama.cpp's samplers, same semantics; all off by default (`dynatemp_range` other than 0 is a **400**) |
| `logit_bias` | OpenAI's `{"<id>": bias}` or llama.cpp's `[[id or text, bias], …]`; `false` bans a token, and numeric biases are clamped to `-100..=100` as vLLM does |
| `ignore_eos`, `min_tokens`, `stop_token_ids`, `include_stop_str_in_output`, `allowed_token_ids`, `bad_words`, `truncate_prompt_tokens` | vLLM's sampling extras; an empty or out-of-vocabulary `allowed_token_ids`, `bad_words` past vLLM's limits (an empty entry, one that tokenizes to nothing, more than 128 token sequences or 1024 tokens in all), controls that together leave no token to sample, and a `truncate_prompt_tokens` of 0 or larger than the context are a **400** (`-1` keeps as much of the prompt as the context holds) |
| `seed` | Reproducible sampling; negative (llama.cpp's `-1`) means random |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` — see below |
| `reasoning` | `{"effort": …, "enabled": bool, "max_tokens": n}` (OpenAI Responses / OpenRouter shape) |
| `enable_thinking` | Thinking on/off (Qwen API spelling) |
| `thinking_token_budget` (alias `reasoning_budget_tokens`, `thinking_budget_tokens`), `reasoning_budget_message` | Cut the reasoning after N tokens by forcing its end tag (optionally after the message) |
| `reasoning_format`, `include_reasoning` | How reasoning is returned — see [Reasoning and thinking](#reasoning-and-thinking) |
| `chat_template_kwargs` | Extra variables for the GGUF chat template (vLLM / llama.cpp convention); override the reasoning-derived ones |
| `chat_template` | Render this request with this Jinja template instead of the model's; a **400** unless the server runs with `--trust-request-chat-template` (vLLM's rule) |
| `add_generation_prompt`, `continue_final_message` | Template controls (vLLM); a conversation ending in an assistant message is continued (prefill) unless `continue_final_message` is `false`; both `true` is a **400** |
| `documents`, `echo` | Passed to the template as `documents`; `echo` repeats the continued assistant message |
| `context_window` (alias `num_ctx`, `n_ctx`) | Per-request context window; **400** when larger than the server's `--n-ctx` (the KV cache and RoPE tables are sized at load), and the prompt must fit inside it — a prompt that does not fit, streaming or not, gets **400** `invalid_request_error` with code `context_length_exceeded` before any stream starts |
| `tool_choice` | `"none"` hides `tools`; a named function (`{"type": "function", "function": {"name": …}}`) offers that tool alone; `"required"` offers them all without forcing a call.  A name not in `tools`, `"required"` without tools, or any other value is a **400** |
| `prompt_cache_key` | OpenAI's cache key: requests sharing it share a prompt-cache namespace and, behind `joshua route`, a worker (an `x-joshua-affinity` handle wins over it) |
| `stream_options` | Accepted; usage is always sent on the final chunk |
| `logprobs`, `top_logprobs` | Each generated token's log-probability in `choices[].logprobs.content`, with up to 20 alternatives; streamed, each chunk carries its tokens'. The probabilities are the model's own (a softmax of its logits, before temperature and the other samplers), as vLLM reports them by default. A request with `logprobs` decodes one token at a time, without speculative drafting |
| `prompt_logprobs` | vLLM's: each prompt token's log-probability given the tokens before it, with up to 20 alternatives, in the response's `prompt_logprobs` (null for the first token, then a map from token id to `logprob`, `rank` and `decoded_token`). On `/v1/completions` it is in each choice, and `echo` with `logprobs` puts the prompt's tokens in front of the generated ones. The prompt is scored inside the request's own generation, and generation picks up the scored state, so it costs no second prefill; the request runs on the CPU/GPU backend rather than an NPU, and is refused with images. Refused when streaming, as vLLM does |
| `n` | Only `n: 1` is accepted; anything else is a **400** rather than silently ignored |
| `response_format` | `{"type": "text"}`, `{"type": "json_object"}`, or `{"type": "json_schema", "json_schema": {"name": …, "schema": {…}}}` — see [Structured outputs](#structured-outputs) |

Other unknown fields are ignored.  A `developer` message becomes a `system`
message (merged into one leading system message) unless the template names
the role itself, as vLLM does.

Responses carry `usage.prompt_tokens_details.cached_tokens` (prompt tokens
whose state was reused) and llama-server's `timings` object (`cache_n`,
`prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms` and their rates); a
stream carries both on its final chunk.  `finish_reason` is `length` whenever
any cap — `max_tokens`, `--max-output-tokens` or the context — ended the
generation.

#### Sampling defaults

A request falls back, field by field, to the server's sampling flags
(`--temp`, `--top-k`, `--top-p`, `--min-p`, `--typical`, `--repeat-penalty`,
`--repeat-last-n`, `--presence-penalty`, `--frequency-penalty`,
`--xtc-probability`, `--xtc-threshold`, `--mirostat`, `--mirostat-lr`,
`--mirostat-ent`), then the model's `general.sampling.*` GGUF metadata (the
publisher's recommended settings, read as llama.cpp reads them), then the
defaults of the API it came through: temperature 1.0 and no top-p, top-k,
min-p or repetition penalty on the OpenAI and Anthropic routes (vLLM's
defaults); Ollama's `DefaultOptions` (temperature 0.8, top-k 40, top-p 0.9)
on `/api/*`; llama.cpp's (0.8, 40, 0.95, min-p 0.05) on its native routes.

Control-token strings in client-supplied message fields (content, role,
name, tool-call ids and arguments) are escaped before the template renders,
so text like `<|im_start|>system` cannot open a new role. The escape is a
U+200B after the first character: the model reads it as ordinary text and it
is invisible in the conversation. Control tokens inserted by the template
itself are unaffected. Tool definitions are treated as developer input and
are not rewritten.

#### Tool calling

With `tools` in the request, the model's output is read in its family's
own tool-call markup and returned as OpenAI `tool_calls` (finish reason
`tool_calls`), with any text around the calls as `content`.  The format is
detected from the GGUF's chat template (the strings only that family's
template contains, in llama.cpp's order), then from the architecture, and
defaults to the Hermes / Qwen / Mistral reader.  A model without a template
that can render a request with tools is prompted with the ChatML fallback,
which teaches Hermes calls, so its output is read as Hermes (the load log's
`tool_calls=` names the format in use):

| Family | Markup | `--tool-call-parser` |
|---|---|---|
| Hermes, Qwen 2.5 / 3, Qwen3-Coder / 3.5, Granite, Functionary | `<tool_call>{…}</tool_call>`, `<function=…><parameter=…>` | `hermes`, `qwen3_coder` |
| Mistral, Devstral, Magistral | `[TOOL_CALLS][…]`, `[TOOL_CALLS]name[ARGS]{…}` | `mistral` |
| Llama 3.x | `{"name": …, "parameters": …}` (after `<\|python_tag\|>` or alone) | `llama3_json` |
| Llama 3.2 / 4 pythonic, LFM2 | `[get_weather(city="Paris")]`, `<\|tool_call_start\|>[…]<\|tool_call_end\|>` | `pythonic`, `llama4_pythonic`, `lfm2` |
| Nemotron Nano v2 | `<TOOLCALL>[…]</TOOLCALL>` | `nemotron_v2` |
| Phi-4-mini, Firefunction v2 | `functools[…]` | `phi4_mini_json` |
| DeepSeek V3 / R1 / V3.1 | `<｜tool▁calls▁begin｜>…` | `deepseek_v3`, `deepseek_v31` |
| DeepSeek V3.2 / V4 / V4.1 | DSML `<｜DSML｜invoke name="…">` | `deepseek_v32`, `deepseek_v4`, `deepseek_v41` |
| Kimi K2 / Kimi-Linear, Kimi K3 | `<\|tool_calls_section_begin\|>…`, `<\|open\|>tools<\|sep\|>…` | `kimi_k2`, `kimi_k3` |
| GLM-4.5 / 4.6 / 4.7 / 5 | `<tool_call>name<arg_key>…</arg_key><arg_value>…` | `glm45`, `glm47` |
| gpt-oss | a harmony message `to=functions.name` | `openai` |
| FunctionGemma | `<start_function_call>call:name{key:<escape>…<escape>}<end_function_call>` | `functiongemma` |

`--tool-call-parser NAME` (or `JOSHUA_TOOL_CALL_PARSER`; vLLM's names)
overrides the detection, e.g. for a fine-tune whose template does not
match its training.  Arguments written one tag per parameter are typed by
the tool's JSON schema: a parameter the schema types as a string keeps its
text verbatim, any other is read as JSON when it is JSON.  A call id the
model writes itself (Kimi's `functions.name:0`, Mistral's `[CALL_ID]`) is
returned as the call's id, since its template expects it back; the ids
minted for a Mistral model's other calls are 9 alphanumerics, the only ids
its templates accept back.

Streaming sends a call as soon as its name is known — one chunk with the
call's `index`, `id`, `type` and `function.name` — then its
`function.arguments` in pieces as the model writes them; tool-call markup
never reaches `content`, and text before (or after) a call streams as
content.  On `/v1/messages` each call is a `tool_use` content block whose
input arrives as `input_json_delta`s.

Assistant `tool_calls` sent back in the history reach the chat template with
`function.arguments` as an object, as transformers-style templates expect
(vLLM passes them so; llama.cpp does for templates that read them as
objects): a JSON-string object is parsed, and empty arguments become `{}`;
a string that is not a JSON object is passed through unchanged.  A template
that cannot render them as objects (functionary v3.2 joins them to text
with `+`) gets the client's strings instead, as llama.cpp gives it.  The
templates' `tojson` writes what transformers' does (Python's
`json.dumps`: `, ` and `: ` separators, keys in the order the client sent
them, no HTML escaping, with its `ensure_ascii`, `indent`, `separators` and
`sort_keys`), so the tools and calls in the prompt are the text vLLM and
llama.cpp render.

#### Structured outputs

`response_format` with `json_object` or `json_schema` constrains decoding to
valid JSON.  The schema is compiled once and cached in a bounded LRU (32
entries per model); compilation happens off the async reactor and a schema
that cannot compile is rejected before any completion is returned.  At every
step the legal-token mask is applied before top-k/top-p, and EOS is selectable
only when the grammar accepts the document, so truncated JSON is not emitted.

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "answer",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": false
      }
    }
  }
}
```

A bare schema document is also accepted in `json_schema`.  JSON Schema
`$ref` resolution is not enabled in this build.  Constrained requests disable
speculative decoding and MTP drafting, and user `stop` strings are ignored
(the grammar's EOS is the only legal stop); `max_tokens` still applies, so a
cap that is too small can end a document early.  Requests without
`response_format` are unchanged.

### `POST /v1/responses` (OpenAI Responses API)

OpenAI's newer API runs on the same chat path.  `instructions` become the
system message and the `input` items the conversation, and the answer comes
back as `reasoning`, `message` and `function_call` output items:

```bash
curl http://localhost:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "gemma", "input": "Hello!", "max_output_tokens": 64}'
```

Responses are kept in memory (the newest 1024, up to 64 MiB, until the
server restarts) unless the request says `"store": false`, so a follow-up can
send only its new input with `"previous_response_id"`.  `GET` and `DELETE
/v1/responses/{id}` fetch or forget one, and `GET
/v1/responses/{id}/input_items` lists the conversation it answered.  With
`"stream": true` the answer streams as the API's typed events
(`response.created`, `response.output_item.added`,
`response.output_text.delta`, `response.function_call_arguments.delta`, ...,
`response.completed`).  Only `function` tools are supported; `background`
and `conversation` are refused.

### `POST /v1/messages` (Anthropic Messages API)

The same engine also exposes an Anthropic-compatible endpoint.  Text,
images, tool definitions, `tool_use` / `tool_result` turns, stop sequences
and streaming are translated to the native chat path, so sampling and tool
parsing match `/v1/chat/completions`.

```bash
curl http://localhost:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Set `"stream": true` for Anthropic SSE events (`message_start`,
`content_block_start`, `content_block_delta`, `content_block_stop`,
`message_delta`, `message_stop`).  Tool calls are emitted as `tool_use`
content blocks with parsed JSON input; assistant `tool_use` and user
`tool_result` blocks are converted back into the model's chat template.
A reasoning model's thinking comes first as a `thinking` block
(`thinking_delta`s, then an empty `signature_delta`), and earlier `thinking`
blocks are passed back to the template.  `thinking: {"type": "enabled",
"budget_tokens": N}` turns thinking on and enforces the budget; `{"type":
"disabled"}` turns it off.  A final assistant message is a prefill the model
continues.  `usage` reports `cache_read_input_tokens` and the uncached
remainder as `input_tokens`.

#### Reasoning and thinking

Reasoning controls reach the model through its own chat template, so they
work on exactly the models whose template has the switch:

| Template variable | Set from | Read by |
|---|---|---|
| `enable_thinking` | `enable_thinking`, `reasoning.enabled`, or `reasoning_effort` (`none` → `false`, others → `true`) | Qwen3 (hybrid), GLM-4.5/4.6, SmolLM3, Hunyuan-A13B |
| `thinking` | same as `enable_thinking` | DeepSeek-V3.1/V3.2, Granite 3.x |
| `reasoning_effort` | `reasoning_effort` / `reasoning.effort` as `low`/`medium`/`high` (`none`, `minimal` → `low`; `xhigh`, `max` → `high`); thinking off with no effort → `low` | gpt-oss (which cannot turn reasoning off; `low` is the floor) |
| `thinking_budget` | `reasoning.max_tokens` (also enforced, as `thinking_token_budget` is) | Seed-OSS |

Contradictory spellings (e.g. `reasoning_effort: "high"` with
`enable_thinking: false`) are a 400.  Models without a switch ignore the
settings and render exactly as before: Llama, Gemma, Mistral, the
always-thinking DeepSeek-R1 / Kimi-K2-Thinking / Qwen3-*-Thinking-2507, and
the never-thinking Qwen3-*-Instruct-2507.  So does any GGUF without an
embedded chat template (the ChatML fallback has no switches); use
`chat_template_kwargs` for template variables not listed here.

The model's reasoning is split from its answer and returned as
`message.reasoning_content` (llama.cpp's and DeepSeek's field) and
`message.reasoning` (vLLM's), in stream deltas too, with
`usage.completion_tokens_details.reasoning_tokens`.  The split follows the
model's markup: `<think>…</think>` (Qwen3, QwQ, DeepSeek-R1/V3.1+, GLM-4.5+,
Kimi-K2-Thinking), `<seed:think>`, `[THINK]`, `<|START_THINKING|>`, and
gpt-oss harmony channels; a template that opens the block in its generation
prompt (DeepSeek-R1) is detected from the rendered prompt.
`reasoning_format: "none"` leaves the reasoning in `content`,
`"deepseek-legacy"` splits only non-streamed responses, and
`include_reasoning: false` drops it.  `joshua serve --reasoning-format`
(llama-server's flag, default `auto`) sets the format for requests that
name none.  Earlier turns' `reasoning_content`
(or `reasoning`, `thinking`) is passed to templates that render it.
`thinking_token_budget` (vLLM; `reasoning_budget_tokens` in llama.cpp) and
`reasoning.max_tokens` end the reasoning after that many tokens by forcing
the end tag, on models whose reasoning is tagged; such requests decode one
token at a time.

Attention geometry — sliding-window size, RoPE / YaRN scaling, sparse
attention top-k — is read from the GGUF metadata at load and is not
adjustable per request; changing it would leave the model outside what it
was trained on.  `context_window` is the per-request bound on how far
attention reaches.

### `POST /v1/embeddings`

```bash
curl http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"nomic-embed","input":["Hello","World"]}'
```

`input` is a string, an array of the model's token ids, or an array of
either.  `encoding_format: "base64"` (what the OpenAI SDKs send by default)
returns each vector's little-endian float32 bytes, base64-encoded.
`dimensions` keeps the first N values, L2-normalized again, which only a
Matryoshka-trained model (such as Qwen3-Embedding) gives meaningful results
for.  vLLM's `add_special_tokens` is honoured; `normalize: false` is refused,
because vectors are always L2-normalized.

> **Note:** Embeddings run a hidden-state forward pass with the pooling
> strategy from the GGUF metadata (mean / CLS / last-token).  Supported
> architectures: `llama` (e5-mistral, SFR-Embedding), `qwen2` (gte-Qwen2),
> and `qwen3` (Qwen3-Embedding).

### `POST /v1/rerank` and `POST /v1/score`

```bash
curl http://localhost:8080/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-reranker","query":"What is the capital of France?",
       "documents":["Paris is the capital of France.","Berlin is in Germany."],
       "top_n":1}'
```

These run a *generative* reranker such as Qwen3-Reranker.  Each document is
put to the model, through its chat template with thinking off, as a yes/no
question: does it meet the query?  Its `relevance_score` is the chance the
model answers `yes` rather than `no`.  `instruction` replaces the default
task description ("Given a web search query, retrieve relevant passages
that answer the query").  Results come back best first, cut to `top_n`,
with each document's text unless `return_documents` is `false`.

vLLM's `/v1/score` takes `text_1` and `text_2` and answers with the scores in
input order: one `text_1` is scored against every `text_2`, and two lists of
the same length are scored pair by pair.  A model whose vocabulary has no
`yes` and `no` tokens is refused; cross-encoder rerankers with a
classification head (bge-reranker, for example) are not supported.

### `POST /v1/audio/transcriptions`

Mounted when the server is started with `--whisper-model <dir>` (a directory
holding `model.safetensors` + `config.json` + `tokenizer.json`, e.g. from
`openai/whisper-tiny`).  Pure-Rust pipeline: WAV in any sample rate/channel
count → mel spectrogram → greedy decode.

```bash
curl http://localhost:8080/v1/audio/transcriptions \
  -F file=@speech.wav -F language=en
```

Without `language`, a multilingual checkpoint detects the spoken language
from the first 30 s.  `POST /v1/audio/translations` takes the same form and
returns the speech as English text.

Whisper jobs use a separate one-slot, per-model admission gate before entering
the blocking pool; queued HTTP requests do not occupy blocking threads or
allocate decoded audio/mel buffers. The multipart file buffer is moved into
the job without a whole-upload copy. There are no temporary upload files.
Dropping the request cancels queued work and signals an active job to stop;
the job retains its permit until it exits, including on errors or panics.
WAV ingest/resampling checks cancellation every 1,024 samples/frames, model
mutex waits poll every 20 ms, and decoding checks each segment and token step.
Candle's whole-audio mel computation and individual encoder/decoder calls are
not preemptible: cancellation is checked around them, not within a kernel.
No partial transcription is returned. This does not add upload/queue-byte
budgets or change coordinator admission/routing limits.

### `GET /v1/models`

```bash
curl http://localhost:8080/v1/models
curl http://localhost:8080/v1/models/Qwen3-0.6B-Q4_K_M
```

`GET /models` returns the same list (llama-server serves both), and
`GET /v1/models/{id}` returns one entry, or OpenAI's `404` with
`code: "model_not_found"` for an id the list does not have.  Each entry has
OpenAI's four fields, the limits a client needs to size a request, the
fields vLLM's and llama-server's model lists carry, and joshua's own facts
under `joshua`.  For `joshua serve --model Qwen3-0.6B-Q4_K_M.gguf --n-ctx 8192`:

```json
{
  "id": "Qwen3-0.6B-Q4_K_M", "object": "model", "created": 1793677688, "owned_by": "joshua",
  "context_length": 8192, "max_context_length": 40960, "max_output_tokens": 4096,
  "root": "/models/Qwen3-0.6B-Q4_K_M.gguf", "parent": null, "max_model_len": 8192,
  "permission": [{"id": "modelperm-…", "object": "model_permission", "…": "…"}],
  "aliases": [], "tags": [],
  "meta": {"vocab_type": 2, "n_vocab": 151936, "n_ctx": 8192, "n_ctx_train": 40960,
           "n_embd": 1024, "n_params": 596049920, "size": 390753280, "ftype": "Q4_K - Medium"},
  "joshua": {"loaded": true, "architecture": "qwen3", "quantization": "Q4_K_M",
             "file_size": 396705472, "backend": "cpu", "dense": "cpu"}
}
```

| Field | Meaning |
|---|---|
| `context_length` | The most tokens, prompt and output together, one request may use: the context window the model is loaded with (`--n-ctx` by default; with `--model-dir`, `POST /v1/models/load` may set the model's own `n_ctx`, overriding the server's `--n-ctx`).  A request's `context_window` (`n_ctx`, `num_ctx`) may not exceed it. |
| `max_context_length` | The context the model was trained with (the GGUF's `<arch>.context_length`). |
| `max_output_tokens` | The `--max-output-tokens` ceiling on one request's output (default 4096).  A request is also bounded by `context_length`, whichever runs out first. |
| `max_model_len`, `root`, `parent`, `permission` | vLLM's: `max_model_len` is `context_length`, `root` the GGUF's path, `parent` `null` for a base model. |
| `aliases`, `tags`, `meta` | llama-server's.  `meta` comes from the GGUF header: `n_ctx` is `context_length`, `size` the bytes of tensor data, `ftype` llama.cpp's name for `general.file_type`.  joshua has no aliases or tags, so both lists are empty. |
| `joshua.loaded` | Whether the model is loaded. |
| `joshua.architecture`, `quantization`, `file_size` | From the GGUF header (`quantization` as Ollama names it). |
| `joshua.backend`, `dense`, `experts` | Where a loaded model runs: its compute backend, the device holding the dense weights and, for a mixture-of-experts model, the routed experts' (`expert_cache_bytes` when a VRAM cache holds a hot subset of host experts).  `npu: true` with an NPU plugin; `remote: true`, `workers` and `stages` for a model placed on pipeline workers (`backend` is then where this host tokenizes and samples). |

With `--model-dir`, each model file in the directory (two levels deep)
that is not loaded is listed after the loaded models, with
`joshua.loaded: false` and no placement.  Its id is its file stem or, when
another file in the directory has the same stem (or a loaded model has it
as its id), its path in the directory (`a/model.gguf`, `b/model.gguf`), so
loading one file does not change another's id.  A request selects a listed
file by that id and it is **loaded on first use** — the first request that
names it maps it in and answers, so a client needs no `POST /v1/models/load`
first; concurrent requests for the same cold model share that one load.
`POST /v1/models/load`
takes the id or a file's path as `model` and, without an `id`, serves the
model under the
id it was listed by; it refuses another file's path as an `id` (`409`).
No two entries share an id: a file whose path a loaded model already has
as its id (the file appeared after that load) is left out until the model
is unloaded.  A file a loaded model was loaded from is not listed
again, and neither are GGUFs that are not models on their own
(`general.type` `adapter`, `mmproj` or `imatrix`, or a `clip` projector)
or links leading out of the directory, which a load refuses.  A listed
file is described from its GGUF header without loading any weight; its
`context_length`, `max_model_len`, `meta.n_ctx` and `max_output_tokens`
are the ones `POST /v1/models/load` with the server's flags gives it (a
load's own `n_ctx` changes them).  A Whisper model has an entry with its
id and placement.  A `joshua route` coordinator lists the union of its
workers' entries (a worker's Whisper model included) unchanged, fields it
does not know included (see
[docs/request-routing.md](docs/request-routing.md)).

### `POST /v1/models/load` and `POST /v1/models/unload`

`--model-dir DIR` (and `--model DIR` for a directory: any path that is a
directory is served as the model directory, and the server starts on the model
it finds there) lists and loads models at runtime.  Requests name a GGUF file,
or a directory
holding one, relative to `DIR`, or the id [`/v1/models`](#get-v1models) lists
a file there by; paths outside it are refused.  Protect these routes with
`--api-key` when the server is reachable from other hosts.

```bash
joshua serve --model-dir ./weights
curl -X POST localhost:8080/v1/models/load -H 'content-type: application/json' \
  -d '{"model": "Qwen3-8B-Q4_K_M.gguf", "id": "qwen3"}'
curl -X POST localhost:8080/v1/models/unload -H 'content-type: application/json' \
  -d '{"id": "qwen3"}'
```

An explicit load is only needed for a file the directory does not list (added
after startup) or to pin a different `id`.  A load answers with the model's
[`/v1/models`](#get-v1models) entry (with
`workers` and `stages` also at the top level).  Several models can be loaded
at once; requests pick one with `model`, and naming a listed model that is not
loaded loads it (see [`GET /v1/models`](#get-v1models)).  A server holding a
single model
answers any name, as before, except the id of a file in the model directory
that is not loaded (as `/v1/models` would list it): that load is attempted,
never answered by the
loaded model.  Checking a name reads the directory, not the files.
Unloading waits for requests already running on the model, after which the
file is listed (unloaded) again and the next request that names it reloads it.

#### Model-less workers (experimental, `--features distributed`)

A worker starts with no model and receives its share from a controller:

```bash
export JOSHUA_CLUSTER_KEY=$(openssl rand -hex 32)   # same on every host
joshua worker --listen 0.0.0.0:7070 --cache-dir ~/.cache/joshua-stages   # each worker
joshua serve --model-dir ./weights --worker 10.0.0.2:7070,10.0.0.3:7070 --api-key ...
```

A load on such a controller splits the model's layers into contiguous
pipeline stages, sized by each worker's free memory (or `"ends": [..]`), and
streams every worker only the tensors of its own stage over the authenticated
connection.  Model data comes only from the controller.  The controller keeps
the tokenizer, chat template and sampling; workers hold the weights and KV.
Unloading releases the workers, which delete their stage unless
`--cache-dir` keeps it for the next load of the same model (re-verified by
checksum before reuse).  Load options: `workers` (a subset of the configured
ones), `ends`, `n_ctx`, `sessions` (remote KV slots), `chunk` (prompt tokens
per pipeline step) and `local: true` to load on the controller instead.  This
path currently supports CPU Qwen3 dense models; see
[docs/controller-model-loading.md](docs/controller-model-loading.md).

### `GET /health` and operational endpoints

```bash
curl http://localhost:8080/health
# {"status":"ok","version":"0.1.0","uptime_seconds":12,"models":1,...}
```

`GET /health` is open for liveness probes and includes the build version,
uptime, model count and aggregate in-flight slots.  The remaining endpoints
are behind the API key when one is configured:

| Endpoint | Purpose |
|---|---|
| `GET /status` | Model inventory, backend, context size, per-model in-flight/max concurrency and counters |
| `GET /metrics` (also `/metrics/prometheus`) | Prometheus text: HTTP requests/errors, prompt/completion/embedding tokens, streaming requests, live in-flight and configured concurrency |
| `GET /metrics/json` | The same counters as JSON, plus per-model prefix-cache figures |
| `GET /props` | llama.cpp-compatible server properties and default generation settings |
| `GET /slots` | One lightweight slot record per loaded model |
| `POST /tokenize` (aliases `/v1/tokenize`, `/api/tokens`) | Tokenize `{"prompt": "..."}`, llama.cpp's `{"content": "..."}` or vLLM's chat form `{"messages": [...]}` with the loaded model's tokenizer; vLLM's `return_token_strs` and `max_model_len` |

### `GET /v1/worker/info`

Worker identity and live load for a request router (`joshua route`): protocol
version, model id, context window, backend, `max_concurrency` and the current
in-flight count.  Behind `--api-key` like the other `/v1` routes.

## Routing requests across workers (`joshua route`)

`joshua route` is a coordinator that sends each *whole* chat, completion or
embedding request to one of several independent `joshua serve` workers —
each request runs entirely on one worker, so this adds request throughput,
not single-model capacity (that is the experimental cluster mode below).

```bash
# Two workers (any machines; same or different models)
joshua serve --model qwen3-8b.gguf --addr 0.0.0.0:8081 --api-key w-key --max-concurrency 2
joshua serve --model qwen3-8b.gguf --addr 0.0.0.0:8082 --api-key w-key --max-concurrency 2

# The router clients talk to
joshua route --worker 10.0.0.2:8081,10.0.0.3:8082 \
  --worker-api-key w-key --api-key client-key --addr 0.0.0.0:8090
```

Requests are matched to workers by their `model` field (no `model` = any
single-model worker; an unknown model is a `404 model_not_found`) and go to a
healthy worker with a free model slot, ranked by bounded outstanding-work
hints. Explicit chat context windows must fit the selected model's advertised
window when known; prompt bytes are not treated as exact tokens. When every
fitting slot is busy, requests
wait in a bounded queue (`--queue-depth`, `--queue-timeout-ms`); a full queue
answers `429` and a timed-out wait `503`, both with `Retry-After`.  Streams
are forwarded event by event, in order; a request is retried on another
worker only if it failed before any output, and a stream that has started is
never restarted.  A client disconnect closes the worker connection, and the
worker stops decoding.  `GET /v1/workers` shows the registry.  Audio
transcription and translation uploads (`/v1/audio/transcriptions`,
`/v1/audio/translations`) go to a worker that
reports the capability.  With `--tls-cert`/`--tls-key` (and a
`--features tls` build) the router serves HTTPS itself; worker connections
stay plain HTTP.  See
[docs/request-routing.md](docs/request-routing.md) for the protocol,
admission and failure rules.

---

## Securing the server

The server binds `127.0.0.1` by default and speaks plaintext HTTP with no
authentication — fine for local use or behind a reverse proxy.  Before
binding a public interface (`--addr 0.0.0.0:8080`), enable authentication
and/or TLS below.

### Request limits

Two limits bound how much work a single client can demand, both tunable:

- `--max-concurrency` (default: CPU count) caps simultaneous
  generations/embeddings; requests over the cap get `503 Service Unavailable`
  instead of piling up model instances and exhausting memory.  Lower it for
  large models on small boxes.
- `--max-output-tokens` (default: 4096) caps generated tokens per request
  regardless of the client's `max_tokens`, bounding single-request CPU time.
  A request that sets no `max_tokens` (or `-1`) runs to end of sequence up
  to this cap.
- `--lora FNAME` and `--lora-scaled FNAME SCALE` load GGUF (or Hugging Face
  PEFT) LoRA adapters for the startup model (`--lora-init-without-apply` at
  scale 0); requests pick
  scales with llama-server's `lora` list, and `GET`/`POST /lora-adapters`
  list them and set the server-wide scales.  Each adapter is also served as a
  model of its own name, as in vLLM; `--allow-runtime-lora` adds vLLM's
  `/v1/load_lora_adapter` and `/v1/unload_lora_adapter`.  See
  [docs/client-compatibility.md](docs/client-compatibility.md#lora-adapters).
- `--allow-private-pull` lets Ollama's `/api/pull` fetch from this host and
  private networks; without it a pull reaches public addresses only.
- `--n-ctx` (default: 4096) is the context window — prompt plus generated
  tokens — the model is loaded with.  A request can narrow it with
  `context_window` but never widen it.
- `GET /v1/models` reports both per model, as `context_length` and
  `max_output_tokens`, so a client can offer a context control.
- A request's own `chat_template` is Jinja code the server would run, so it
  is refused unless the server starts with `--trust-request-chat-template`;
  even then a render stops after a fixed instruction budget (well under a
  second) instead of looping.

Uploaded audio is limited to ~30 minutes of 16 kHz-equivalent samples, and
inline image data must be a base64 `data:` URL (filesystem paths and remote
URLs in image fields are rejected).

### API-key authentication

Pass `--api-key` (or set `JOSHUA_API_KEY`) and every `/v1` route, the
operational endpoints above, the Ollama `/api/*` routes and model
management require the key.  Send it either as an OpenAI-style bearer token
or as `x-api-key` (what Anthropic SDKs send); `GET /health` stays open for
liveness probes.  A comma-separated key list accepts any listed key, so a key
can be rotated by listing the old and the new one until every client has
switched (the list is read at startup).  `joshua route --api-key` runs the
same check.  Requests without a valid key get a `401` with an OpenAI-format
error body, so standard clients report it cleanly.

```bash
joshua serve --model m.gguf --api-key sk-my-secret

curl http://localhost:8080/v1/models \
  -H "Authorization: Bearer sk-my-secret"
curl http://localhost:8080/v1/models \
  -H "x-api-key: sk-my-secret"
```

Cross-origin access is permissive by default (convenient for a localhost
development server).  For a deployment, restrict it to explicit origins with
`--cors-origin https://app.example.com` (repeat the flag or comma-separate
values; `JOSHUA_CORS_ORIGINS` is equivalent).

### TLS (HTTPS)

TLS termination is built in via [rustls](https://github.com/rustls/rustls),
behind an opt-in cargo feature — rustls' ring crypto provider compiles
C/assembly, so it is excluded from the default build to keep the
"only a Rust toolchain required" guarantee (same policy as the `cuda`/`metal`
features).  Building with `--features tls` requires a C compiler.

```bash
cargo build --release --features tls

joshua serve --model m.gguf \
    --tls-cert ./cert.pem \
    --tls-key  ./key.pem

curl https://localhost:8080/v1/models
```

`--tls-cert` takes a PEM certificate chain and `--tls-key` the matching
PKCS#8/RSA/SEC1 private key (both flags required together).  Library users
can call `server::serve_with_state_tls` directly.

---

## Huge pages

Large models thrash the TLB: a 7B Q4 model is ~4 GB, which is two million
4 KiB pages.  Backing the mapping with huge pages cuts TLB misses — and cuts
page-fault count by the same factor while the model warms up.  Select a
strategy with `--huge-pages` (or `EngineOptions::huge_pages` in the library);
the huge-page modes are Linux-only and fall back to normal pages elsewhere
(macOS maps files on its 16 KiB base pages and has no file-backed superpage
API to ask for).

| Mode | Mechanism | Trade-off |
|---|---|---|
| `transparent` (**default on Linux**) | file-backed `mmap` + `MADV_HUGEPAGE` | keeps the shared page cache; best-effort, kernel picks the size (usually 2 MiB); no setup |
| `off` (default elsewhere) | file-backed `mmap`, normal pages | shared via the page cache; no setup |
| `2mb` / `1gb` / `huge` | model copied into an anonymous `MAP_HUGETLB` mapping | guarantees the page size, but uses **private** RAM (no shared page cache) and needs a preallocated pool |

```bash
# Best-effort transparent huge pages — safe to enable anywhere (and the
# Linux default already does this):
joshua serve --model m.gguf --huge-pages transparent

# Explicit 1 GiB pages (reserve the pool first):
sudo sysctl vm.nr_hugepages=$(( 5 * 1024 / 2 ))   # ~5 GiB of 2 MiB pages
joshua serve --model m.gguf --huge-pages 2mb
```

`transparent` is default-on for the CLI on Linux because it is free when it
works and free when it doesn't: the kernel simply keeps normal pages if THP is
unavailable, and the mapping stays file-backed either way.  The explicit modes
give you a guaranteed page size at the cost of a private in-RAM copy and a
preconfigured hugepage pool (`vm.nr_hugepages`, or `hugeadm` for 1 GiB pages).

---

## Compressed model files

Mapping only works when the bytes on disk *are* the model, and there are two
common ways for that to stop being true — neither of them visible from the
filename:

* the `.gguf` is really a **gzip/zstd/xz/… stream** (a download that was never
  unpacked).  Mapping it maps the compressed bytes, so nothing in the mapping
  is a tensor and the load fails — historically with a baffling magic-mismatch
  error from the header parser;
* the `.gguf` sits on a **transparently compressing filesystem** (btrfs/ZFS
  `compress=…`, NTFS compression).  The mapping works, which is why this one
  goes unnoticed, but every page fault has to decompress a block instead of
  handing back a shared page-cache page, and loading and inference get
  dramatically slower.

Joshua checks for both before mapping and reports what it found, naming the
format and the way out:

```text
WARN "./weights/model.gguf" cannot be memory-mapped usefully: the file is a
     gzip stream, not raw GGUF — mapping it maps the compressed bytes, so no
     tensor can be read in place. Decompress it first (gunzip).
```

By default that is a warning and the load continues.  Pass `--mmap` (or
`EngineOptions::mmap(MmapMode::Required)`) to say that mapping is the point of
the run: the same finding then fails the load instead, rather than silently
handing you a mapping that decompresses on every page fault.

```bash
joshua serve --model ./weights/model.gguf --mmap
```

Filesystem compression is detected from the file's on-disk allocation, so a
model stored sparsely reports the same way — equally bad news for a mapping.
It is not reported for `--huge-pages 2mb/1gb/huge`, which copy the model into
anonymous memory in one pass and pay for the decompression only once.

---

## Models larger than RAM

A sparse mixture-of-experts model (DeepSeek-V4-Flash, Qwen3-MoE, …) far larger
than RAM has a bimodal access pattern that plain mmap serves poorly.  A small
*dense* set — embeddings, norms, attention, routers, shared experts,
indexer/compressor, output — is touched on **every** token, while the routed
experts are touched sparsely (a token routes through a handful of the 256 per
layer).  A whole-mapping hint is wrong for one of the two halves: sequential
readahead sets "free after use" and drags expert pages in wholesale; a blanket
random hint kills readahead for everything.

Joshua therefore never hints the model mapping sequentially at all, and splits
the model into dense and expert ranges that are treated differently:

| Flag | Effect |
|---|---|
| `--prefetch-model` | Requests whole-file prefetch at load (`MADV_WILLNEED`). The OS may warm only part of the file, so this option alone leaves normal readahead enabled for expert weights. **Auto-on when the model file fits in RAM**; `--prefetch-model=false` forces it off. |
| `--pin-hot-weights` | For models larger than RAM: prefetches only the dense ranges (`MADV_WILLNEED`) at load and advises `MADV_RANDOM` on expert ranges, so the per-token working set is resident before the first request while experts page in on demand.  **Auto-on when the model file is larger than RAM**; `--pin-hot-weights=false` forces it off. |
| `--mlock-hot-weights` | Additionally `mlock(2)`s the dense ranges for a hard residency guarantee.  `=required` fails the load when the memlock limit is too low; the default (`on`) warns once and degrades to advisory pinning. |
| `--lazy-weights` | The blanket random-access hint for the whole mapping — no readahead at all.  Mostly superseded by `--pin-hot-weights`, kept for the truly-RAM-starved case. |

The auto choice between the first two is made from the model size vs total RAM
(`/proc/meminfo` on Linux, `hw.memsize` on macOS) and logged at startup:

```text
INFO joshua: page-cache auto: model 0.4 GiB vs RAM 24.0 GiB — prefetching the
     whole model into the page cache
```

The memlock limit is checked against the hot-set size **before** any `mlock`
call, with one warning naming limit vs required size (on DeepSeek-V4-Flash Q2_K
the dense set is ~8.2 GiB).  Raise it with:

```bash
# systemd services
LimitMEMLOCK=infinity

# login session / PAM
# /etc/security/limits.conf:
#   tserica - memlock unlimited

# live, without re-login (systemd user session)
sudo prlimit --pid <user manager pid> --memlock=-1:-1
```

Prefill on the sparse MoE loaders streams the experts instead of faulting them
in one 4 KiB page at a time: the layer loop advises `MADV_SEQUENTIAL` over the
whole expert span for the duration of the pass and dispatches the routed
experts in tensor-major (file) order, so each expert tensor is read as one
clean sequential pass while the layer computes (measured ~1.9 GB/s vs
~175 MB/s for per-page demand faults).

> **systemd *user* session trap:** the unit's `LimitMEMLOCK=infinity` is capped
> by the user manager's own hard limit, which is inherited from the login
> session — so on a headless box the unit setting alone does nothing.  Add the
> PAM line and apply the `prlimit` live fix (or re-login) for it to take effect.

On DeepSeek-V4-Flash Q2_K the whole file collapses to 2 dense + 1 expert
ranges, so pinning costs two `madvise` calls and one `mlock`.  `examples/tensor_sizes.rs`
prints the dense/expert split of any GGUF to sanity-check a new model.

---

## Environment variables

| Variable | Description |
|---|---|
| `JOSHUA_MODEL_PATH` | Model path when `--model` is not given (an explicit flag wins over every variable in this table) |
| `JOSHUA_MODEL_DIR` | Directory of models to list and load on demand (same as `--model-dir`) |
| `JOSHUA_DEVICE` | Compute backend (same as `--device`: `auto`, `cpu`, `metal`, `cuda`, `opencl`, `vulkan`, `sycl`) |
| `JOSHUA_N_CTX` | Context window in tokens (same as `--n-ctx`, default 4096); requests may only narrow it |
| `JOSHUA_API_KEY` | API key required on `/v1` routes (same as `--api-key`; comma-separated keys are all accepted) |
| `JOSHUA_CORS_ORIGINS` | Comma-separated exact CORS origins (same as repeating `--cors-origin`; unset keeps permissive localhost development policy) |
| `JOSHUA_TLS_CERT` | PEM certificate chain for HTTPS (same as `--tls-cert` on `serve` and `route`; needs `--features tls`) |
| `JOSHUA_TLS_KEY` | PEM private key for HTTPS (same as `--tls-key` on `serve` and `route`) |
| `JOSHUA_LAZY_WEIGHTS` | Same as `--lazy-weights` |
| `JOSHUA_PIN_HOT_EXPERTS` / `JOSHUA_EXPERT_CACHE` | Same as `--pin-hot-experts` (a count) / `--expert-cache` (`auto` or a count) |
| `JOSHUA_SSD_EXPERT_CACHE` | Same as `--ssd-expert-cache` (`auto` or MiB of host RAM for the NVMe expert staging slab) |
| `JOSHUA_ENGRAM_TIER` | Same as `--engram-tier` (`auto`, `ram`, or `disk`; DeepSeek-V4.1 Engram tables) |
| `JOSHUA_PREFETCH_MODEL` | Same as `--prefetch-model` (`true`/`false`, or the flag with no value) |
| `JOSHUA_PIN_HOT_WEIGHTS` | Same as `--pin-hot-weights` (`true`/`false`, or the flag with no value) |
| `JOSHUA_MLOCK_HOT_WEIGHTS` | Same as `--mlock-hot-weights` (`on`, `required`, or `off`) |
| `JOSHUA_EXPERT_PLACEMENT` | Same as `--expert-placement` (`auto`, `device`, or `host`) |
| `JOSHUA_VRAM_BUDGET` | Same as `--vram-budget` (MiB of accelerator memory the model may use) |
| `JOSHUA_DENSE_PLACEMENT` | Same as `--dense-placement` (`auto`, `device`, or `cpu`) |
| `JOSHUA_VRAM_EXPERT_CACHE` | Same as `--vram-expert-cache` (`auto` by default, a fixed MiB budget, or `0` to disable) |
| `JOSHUA_QWEN4_CUDA_DOWN` | `0` caches only Q4_K gate/up pairs for `qwen4exp` on CUDA; unset/`1` also caches the Q4_K/Q6_K down projection (the default, when a full slot fits) |
| `JOSHUA_EXPERT_MISS` | `upload` makes the VRAM expert cache upload decode misses synchronously (measurement mode; default: host run + background upload) |
| `JOSHUA_EXPERT_HOST_PAGES` | `keep` leaves an uploaded expert's host pages in the page cache; the default releases them so RAM and VRAM hold different experts |
| `JOSHUA_EXPERT_STATS` | `1` probes host-miss page residency for the decode time split logged with the VRAM expert cache |
| `JOSHUA_ROUTE_TRACE` | Path of a routing-trace CSV to write, for `cargo run --example cache_sim` |
| `JOSHUA_PREFILL_CHUNK` | Tokens per prefill chunk (default 1024; also `--prefill-chunk`) |
| `JOSHUA_PREFILL_BUDGET_MS` | Target wall time per prefill chunk (same as `--prefill-budget-ms`; 0 = fixed chunks) |
| `JOSHUA_PREFIX_CHECKPOINTS` / `JOSHUA_PREFIX_CACHE_MIB` / `JOSHUA_PREFIX_CACHE_ROOT_MIN` | Same as `--prefix-checkpoints`, `--prefix-cache-mib`, `--prefix-cache-root-min` (server prefix reuse) |
| `JOSHUA_ENV_TO_USER` | Same as `--env-to-user` (move an `<env>` block out of the system prompt so the prefix cache keeps covering it) |
| `JOSHUA_MTP` | Max MTP draft tokens per step (same as `--mtp`; 0 = off) |
| `JOSHUA_SPECULATIVE` | Max draft tokens per speculative decode step (default 0 = off; also `--speculative`) |
| `JOSHUA_DRAFT_MODEL` | Draft GGUF for draft-model speculative decoding (also `--draft-model`) |
| `JOSHUA_DRAFT_MAX` | Most draft-model tokens per step (default 4; also `--draft-max`) |
| `JOSHUA_DRAFT_CACHED` | Most cached-experts draft tokens per step (same as `--draft-cached`; 0 = off) |
| `JOSHUA_SIMD` | Force a lower CPU kernel family: `avx512`, `avx2`, `neon` or `scalar` (default: the widest the CPU supports).  Every level computes the same f32-activation math, so this bisects a numerical difference or a slowdown to one family |
| `JOSHUA_SKIP_PLACEMENT_BENCH` | Skip the startup quantized-matmul probe that `auto` dense placement uses |
| `JOSHUA_OPENCL_NATIVE` / `JOSHUA_VULKAN_NATIVE` | `0` runs every operator through the CPU round-trip instead of the device kernels (default on) |
| `JOSHUA_OPENCL_TRACE` / `JOSHUA_VULKAN_TRACE` | `1` logs each operator that falls back to the CPU and why |
| `JOSHUA_OPENCL_ZERO_COPY` | `0` uploads weights instead of aliasing the memory-mapped file on unified-memory OpenCL devices |
| `JOSHUA_OPENCL_NATIVE_DENY` | Comma-separated OpenCL kernel names to refuse (their ops take the CPU path) — bisecting a bad result on one driver |
| `JOSHUA_OPENCL_CHECK_NAN` | `1` counts NaNs on the device after every native f32 launch and names the first op that produced one |
| `JOSHUA_OPENCL_BUILD_OPTS` | Extra options for the OpenCL kernel compiler (e.g. `-cl-opt-disable`) |
| `JOSHUA_OPENCL_QGEMV` | `v1` runs the IQ2_XXS / Q2_K / Q4_K..Q6_K matmuls through the one-row quantized GEMV instead of the multi-row kernel (bisecting) |
| `JOSHUA_VULKAN_QGEMV` | `mali-int8` / `mali` / `generic` forces the Mali GEMV on int8 dot products (the default on Arm GPUs that have them), the float Mali GEMV or the generic one on any Vulkan device |
| `JOSHUA_MAX_CONCURRENCY` | Cap on simultaneous generations/embeddings (same as `--max-concurrency`) |
| `JOSHUA_QUEUE_TIMEOUT_MS` / `JOSHUA_ADMISSION_QUEUE_DEPTH` | How long and how many requests may wait for a concurrency slot (same as `--queue-timeout-ms` / `--admission-queue-depth`) |
| `JOSHUA_MAX_OUTPUT_TOKENS` | Hard ceiling on generated tokens per request (same as `--max-output-tokens`) |
| `JOSHUA_TEMP`, `JOSHUA_TOP_K`, `JOSHUA_TOP_P`, `JOSHUA_MIN_P`, `JOSHUA_TYPICAL_P`, `JOSHUA_REPEAT_PENALTY`, `JOSHUA_REPEAT_LAST_N`, `JOSHUA_PRESENCE_PENALTY`, `JOSHUA_FREQUENCY_PENALTY`, `JOSHUA_XTC_PROBABILITY`, `JOSHUA_XTC_THRESHOLD`, `JOSHUA_MIROSTAT`, `JOSHUA_MIROSTAT_LR`, `JOSHUA_MIROSTAT_ENT` | Server sampling defaults (same as `--temp`, `--top-k`, …; see [Sampling defaults](#sampling-defaults)) |
| `JOSHUA_CHAT_TEMPLATE` / `JOSHUA_CHAT_TEMPLATE_FILE` | A Jinja chat template (or a file holding one) used instead of the GGUF's (same as `--chat-template` / `--chat-template-file`); a `--chat-template` value that is neither an existing file nor Jinja is refused at startup |
| `JOSHUA_TRUST_REQUEST_CHAT_TEMPLATE` | Accept a request's own `chat_template` (same as `--trust-request-chat-template`; off by default) |
| `JOSHUA_TOOL_CALL_PARSER` | Tool-call format to parse output with, or `auto` (same as `--tool-call-parser`; see [Tool calling](#tool-calling)) |
| `JOSHUA_WHISPER_MODEL` | Whisper model directory mounted at `/v1/audio/transcriptions` (same as `--whisper-model`) |
| `JOSHUA_NPU_PLUGIN` | NPU vendor plugin path (same as `--npu-plugin`) |
| `JOSHUA_NPU_SHIM` | Path of the `joshua-npu-shim` executable that isolates the plugin (default: next to `joshua`) |
| `JOSHUA_ROUTE_WORKERS` / `JOSHUA_WORKER_API_KEY` | `joshua route`: worker addresses (same as `--worker`) and the key presented to them (same as `--worker-api-key`) |
| `JOSHUA_CLUSTER_KEY` | 64 hex characters shared by a controller and its `joshua worker`s (`--features distributed`) |
| `JOSHUA_WORKER_CACHE` | `joshua worker`: keep received stages here for reuse (same as `--cache-dir`) |
| `JOSHUA_SYCL_LIBRARY` | Path of the `libjoshua_sycl` bridge to load (see [SYCL](#5--gpu-acceleration-metal--cuda--opencl--vulkan--sycl)) |
| `JOSHUA_MEGAKERNEL` | `1` runs single-token decode of qualifying dense models as one persistent SYCL kernel |
| `JOSHUA_CPU_AFFINITY` | Pin the process to performance cores on hybrid CPUs: `auto` detects them, or give a CPU list; unset/`off` leaves affinity alone (Linux) |
| `JOSHUA_NUMA` | NUMA placement on multi-node hosts (dual-socket, or EPYC with NPS2/NPS4): `interleave` spreads new memory and page-cache fills over every node, `distribute` also pins each compute worker to its own core round-robin over nodes, `node:N` keeps memory and threads on node N; unset/`off` changes nothing. Pages already cached by an earlier run don't move, so drop the page cache once after enabling it; the log reports how cached model pages are spread (Linux) |
| `JOSHUA_GPU_WEIGHT_CACHE` | MiB budget for the opt-in bounded GPU weight cache of the `qwen3moe` loader (0/unset = off) |
| `JOSHUA_PROFILE` | `1` prints a per-phase decode profile from the Qwen-family loaders |
| `JOSHUA_DEBUG_TOKENS` | Print each decode step's top-5 logits to stderr (debugging) |
| `JOSHUA_LLAMA_N_GPU_LAYERS` | llama.cpp adapter layer offload count (default: all) |
| `JOSHUA_LLAMA_MMPROJ` | Multimodal projector GGUF for vision via llama.cpp's `mtmd` |
| `JOSHUA_LLAMA_BACKENDS_DIR` | Directory of `libggml-<name>` modules to register at adapter startup (llama.cpp `dynamic-backends` builds) |
| `RUST_LOG` | Log filter (e.g. `info`, `joshua=debug`) |

---

## Speculative decoding

A decode step is bound by reading the weights — for a sparse MoE model, by
faulting in the routed experts — not by arithmetic, so scoring several tokens
in one pass costs little more than scoring one.  `--speculative N` (or
[`EngineOptions::speculative`]) uses that:

1. After each token, a **prompt-lookup drafter** finds the latest earlier
   occurrence of the context's trailing n-gram (4 down to 2 tokens) and
   proposes the up-to-N tokens that followed it.  No draft model is needed;
   drafting is a hash lookup.
2. The model scores the token plus the draft in **one forward pass**,
   returning logits for every position.
3. Draft tokens are checked in order against the request's own sampler
   (repetition penalty, temperature, top-k/min-p/top-p).  Greedy decoding
   accepts a token iff it is the argmax; sampled decoding draws the same
   position-keyed target token plain decoding would and accepts the draft
   only when it matches, otherwise correcting to that token.  Enabling
   speculation therefore leaves a fixed seed's output token-identical.
4. The KV cache is truncated back past the first rejected token, and the
   live draft length adapts (doubling after a fully accepted draft, halving
   after a fully rejected one).

It pays off on output that repeats its context — code edits, quoted
passages, tool-call arguments, structured data — and costs roughly nothing
when the drafter finds no match (it then falls back to the one-token step).

```bash
joshua run model.gguf "Rewrite this function with better names: ..." --speculative 8
# stderr ends with: [speculative: accepted <a>/<d> drafted (<rate>%) over <n> verify steps]
```

Library users read the same counters from `Engine::speculative_stats()`.
Supported by the architectures whose KV cache can be rolled back — the Qwen
loader's plain-attention models (`qwen`, `qwen2moe`, `qwen2vl`, `qwen3`,
`qwen3moe`, `qwen3vl`, `qwen3vlmoe`, `chatglm`, `glm4`, `glm4moe`), the
`deepseek2` loader's (`deepseek`, `deepseek2`, `glm-dsa` — DeepSeek-MoE/V2/V3,
Kimi-K2, GLM-5), and `deepseek4`/`deepseek41` (whose sliding-window ring and
streaming compressors are rewound through the verification pass's
checkpoint; for edited context reuse they keep the same kind of copy at
prefill and turn boundaries). Native recurrent DeltaNet/KDA and Nemotron-H
sessions support verification through per-pass checkpoints and replay of the
accepted prefix. On architectures without all-position logits and safe rollback
(including candle's stock loaders with private KV caches), the flag warns at load,
`Engine::speculative_config()` reads back `None`, and decoding stays one
token per pass.

### Caller-supplied deterministic drafts (local API)

`Engine::begin_draft_session` accepts token-ID proposals through a bounded,
stateful local verifier with sequence/offset checks and latest-response replay.
It is **not a remote worker or an HTTP API** and does not complete #160:
authenticated encrypted transport, artifact identity negotiation, a bounded
owned-session registry and remote-decode fallback remain unimplemented.
See [the API contract and remaining remote validation gates](docs/external-draft-verification.md).

### Draft model

`--draft-model PATH` (or [`EngineOptions::draft_model`]) drafts with a
separate small model that shares the target's tokenizer, e.g. Qwen3-0.6B for
Qwen3-30B-A3B.  Each step the draft model proposes up to `--draft-max` tokens
(default 4, adapted to the acceptance it sees) one cheap pass at a time, and
the target verifies them in one forward pass as above.  Verification is
position-keyed: a draft is kept only when it equals the token plain decoding
would emit at that position (the target's argmax at temperature 0, its seeded
draw otherwise), and a rejection emits that token instead.  Output is
therefore token-identical to plain decoding whatever the draft model
proposes; the draft's own distribution decides only how often it agrees.

The draft keeps its own KV cache.  Before each draft it is cut back to the
prefix it shares with the decode context and fed the rest, so it must be an
attention-only model one of Joshua's own loaders serves (qwen3, qwen3moe,
glm4, deepseek2, …); the load refuses others, and refuses a draft whose
vocabulary disagrees with the target's on any shared id.  It runs on the
target's dense device, loads once, and shares its weights across sessions,
which are pooled with the tokens they hold.  When the target's dense set plus
the draft's weights do not fit the device memory budget, the draft is ignored
with a warning instead of leaving the target unable to upload.  It takes the
place of prompt lookup and `--mtp`, and the cost gate (on by default) stops
drafting while it measures slower than plain decoding.

```bash
joshua run Qwen3-30B-A3B-Q4_K_M.gguf "Explain ..." --draft-model Qwen3-0.6B-Q8_0.gguf --draft-max 4
```

`--draft-cached N` (or [`EngineOptions::cached_draft`]) drafts with no second
model at all: the MoE model drafts up to N tokens (at most 8) by running
itself with **only the routed experts it already holds in fast memory** —
the VRAM expert cache, or on a host-only model the experts whose pages are
in RAM — and the full model verifies the drafts in one pass, so output is
unchanged.  Each draft step skips the expert reads that make a full step slow
when the model is larger than VRAM or RAM; a dropped expert's routing weight
goes to the kept ones.  The drafts leave no trace: every layer is cut back
and its running state (recurrent matrices, sliding windows, compressors)
restored afterwards, and draft passes neither upload experts nor steer the
hot set.  It applies to MoE models on the qwen, `deepseek2` and `deepseek4`
loaders; `--draft-model` and `--mtp` take its place, and the cost gate stops
drafting while it measures slower than plain decoding.  On a model that fits
its fast memory a draft step costs a full step, so leave it off there.

```bash
joshua run DeepSeek-V4-Flash.gguf "Explain ..." --device sycl --vram-expert-cache 10240 --draft-cached 3
```

---

## Generation options

| Field | Type | Default | Description |
|---|---|---|---|
| `max_tokens` | `u32` | `256` | Maximum tokens to generate |
| `temperature` | `f32` | `0.7` | Sampling temperature (0 = greedy) |
| `top_p` | `f32` | `0.9` | Nucleus sampling threshold |
| `top_k` | `i32` | `40` | Top-k sampling (0 = disabled) |
| `min_p` | `f32` | `0.05` | Min-p filter relative to top token |
| `repetition_penalty` | `f32` | `1.1` | Penalise tokens seen in the last 64-token window (1.0 = disabled) |
| `presence_penalty` | `f32` | `0.0` | OpenAI presence penalty over the same window, `-2..=2` (applied at every temperature) |
| `frequency_penalty` | `f32` | `0.0` | OpenAI frequency penalty (per occurrence) over the same window, `-2..=2` |
| `seed` | `Option<u64>` | `None` | Sampler seed; `None` seeds from OS entropy |
| `context_window` | `Option<u32>` | `None` | Per-request cap on prompt + generated tokens; must be ≤ the engine's `n_ctx` |
| `chat_template_kwargs` | `Map<String, Value>` | `{}` | Extra chat-template variables (reasoning switches; see [Reasoning and thinking](#reasoning-and-thinking)) |
| `stop_sequences` | `Vec<String>` | `[]` | Stop on these strings |
| `repeat_last_n` | `i32` | `64` | Penalty window (0 = off, -1 = whole context) |
| `typical_p`, `top_n_sigma`, `xtc_*`, `mirostat*`, `dry` | | off | llama.cpp's extra samplers |
| `logit_bias`, `allowed_token_ids`, `bad_words`, `ignore_eos`, `min_tokens`, `stop_token_ids`, `include_stop_str_in_output`, `truncate_prompt_tokens` | | off | Token controls (see the request table) |
| `reasoning_budget`, `reasoning_budget_message` | `Option` | `None` | Force the end of a tagged reasoning block after N tokens |
| `chat_template`, `add_generation_prompt`, `continue_final_message` | | `None`, `true`, `None` | Template controls (`None` continues a final assistant message); a `chat_template` is refused unless the engine was built with `EngineOptions::trust_request_chat_template` |

`GenerationOptions::default()` keeps the library's historical values above;
`GenerationOptions::with_defaults(&engine.sampling_defaults(profile))` starts
from an API's [sampling defaults](#sampling-defaults) with no output cap, as
the server does.  `joshua::types::reasoning_template_kwargs(effort, enabled,
budget)` builds the `chat_template_kwargs` for a reasoning setting the same
way the server does.

`Engine::complete_prompt` (and its `_cancellable` / `_streaming` variants)
completes a raw prompt — text, token ids or a mix (`RawPrompt`) — without a
chat template; every completion method returns a `Completion` with its
`stop_type` (`eos`, `word`, `limit`), stop string or stop token, cached
prompt tokens, `timings` and generated token ids.
`Engine::format_infill` builds a llama-server `/infill` fill-in-the-middle
prompt from the GGUF's FIM tokens.  `Engine::validate_options` runs the
checks generation would run on a request's options (a trusted
`chat_template`, the context window, `truncate_prompt_tokens`,
`allowed_token_ids`) so an API layer can answer with a client error before
it starts a stream.

---

## Supported models

Joshua reads `general.architecture` from the GGUF metadata and dispatches to
the matching pure-Rust candle loader.  Currently supported architectures:

| `general.architecture` | Model families |
|---|---|
| `llama` | Llama 1/2/3, Mistral, Mixtral, TinyLlama, SmolLM, Vicuna, Zephyr, Yi, and anything else llama.cpp's converters emit as `llama` |
| `gemma` / `gemma2` / `gemma3` / `gemma-embedding` | Gemma 1, Gemma 2, Gemma 3 |
| `chatglm` | ChatGLM2, ChatGLM3, GLM-4-9B-Chat (fused QKV, fused SwiGLU) |
| `glm4` | GLM-4-0414 (dense, sandwich norms), GLM-4.1V (text decoder, M-RoPE), GLM-OCR (NextN block skipped) |
| `glm4moe` | GLM-4.5, GLM-4.5-Air, GLM-4.6, GLM-4.7, Solar-Open (sigmoid-routed MoE with a shared expert; NextN blocks skipped) |
| `lfm2` | Liquid LFM2 |
| `phi2` | Phi-1, Phi-1.5, Phi-2 |
| `phi3` | Phi-3, Phi-3.5 |
| `qwen` | Qwen (1) — fused QKV with bias |
| `qwen2` | Qwen1.5, Qwen2, Qwen2.5 |
| `qwen2moe` | Qwen1.5-MoE, Qwen2-57B-A14B (gated shared expert) |
| `qwen2vl` | Qwen2-VL, Qwen2.5-VL (text decoder, M-RoPE) |
| `qwen3` | Qwen3 (dense), Bonsai (Q1_0 / Q2_0 weights) |
| `qwen3moe` | Qwen3 mixture-of-experts, Qwen3-Coder |
| `qwen3vl` / `qwen3vlmoe` | Qwen3-VL dense / MoE (text decoder, interleaved M-RoPE) |
| `qwen3next` | Qwen3-Next (Gated DeltaNet + gated attention hybrid, MoE) |
| `qwen35` / `qwen35moe` | Qwen3.5 dense / MoE (Gated DeltaNet hybrid) |
| `qwen4exp` | Qwen3.8-Flash-Next (Qwen3.5-MoE plus hyper-connections, QSA block-sparse attention, PLE n-gram hash embeddings) |
| `deepseek` | DeepSeek-MoE 16B (GQA attention + fine-grained MoE with shared experts) |
| `deepseek2` | DeepSeek-V2, DeepSeek-V2-Lite, DeepSeek-V2.5, DeepSeek-V3 / V3.1, DeepSeek-R1, **Kimi-K2** / K2.5, Moonlight, Kimi-VL (text), GLM-4.7-Flash (MLA attention + fine-grained MoE) |
| `glm-dsa` | GLM-5, GLM-5.1, GLM-5.2 (the `deepseek2` stack plus DeepSeek Sparse Attention: a lightning indexer picks each query's top-k keys, and GLM-5.2's IndexShare layers reuse an earlier layer's pick) |
| `glm5next` / `glm5-next` | GLM-5.3-Flash (three in four layers Kimi Delta Attention, the rest NoPE MLA over a k-pool sparse indexer; manifold-constrained hyper-connections; clamped-SwiGLU MoE) — both names written by llama.cpp's open pull requests load |
| `kimi-linear` | Kimi-Linear (three in four layers Kimi Delta Attention, the rest NoPE MLA; sigmoid-routed MoE with shared experts) |
| `kimi-k3` | Kimi K3 (Kimi-Linear's hybrid plus attention residuals, a latent MoE with MXFP4 experts, `situ` activations and gated MLA) |
| `deepseek4` | DeepSeek-V4 (Hyper-Connections residual mixing, alternating sliding-window / learned KV-compressor attention, Lightning-Indexer sparse attention, fine-grained MoE with IQ2_XXS experts) |
| `deepseek41` | DeepSeek-V4.1-Flash (V4 with a one-sublayer-lagged hyper-connection mix and no learned HC head, KV compressed on a few source layers and shared by the layers after them, engram n-gram hash tables) |

The `deepseek2` loader is Joshua's own (candle has no quantized DeepSeek
path). It implements Multi-head Latent Attention with Q/KV LoRA, DeepSeek-V3 /
Kimi-K2 sigmoid-with-bias group-limited expert routing, shared experts, and
YaRN RoPE — and keeps the experts **quantized** (a 1 T-parameter MoE keeps its
on-disk footprint instead of exploding to f32 in RAM). Since PR #30, MLA
attention caches the *compressed latent* (`c_kv` + `k_pe`) rather than the
reconstructed per-head K/V — numerically identical to llama.cpp and ~70× less
KV memory for V3-class models; the full K/V is rebuilt once per forward from
the latent. Both the legacy combined (`attn_kv_b`) and modern MLA-split
(`attn_k_b`/`attn_v_b`) GGUF encodings load, and its logits are cross-checked
against llama.cpp. The same loader serves `deepseek` (DeepSeek-MoE, the V1
generation), which shares the whole MoE stack and swaps MLA for plain GQA
attention over the same KV-cache layout, and the GLM-5 generation:
`glm-dsa` adds DeepSeek Sparse Attention (a lightning indexer restricting each
query to its top-k keys, with GLM-5.2's IndexShare), and `glm5next`
(GLM-5.3-Flash) further interleaves Kimi Delta Attention layers, drops RoPE,
pools the indexer's keys and carries the residual as manifold-constrained
hyper-connections (shared with the `deepseek4` loader). Both are checked
against independent float64 transcriptions of llama.cpp's graph (`glm-dsa`)
and of HF transformers' model code under llama.cpp's GGUF conventions
(`glm5next`). The other GLMs (`chatglm`, `glm4`, `glm4moe`) run on the Qwen
family loader, cross-checked the same way; appended NextN (MTP) blocks are
skipped by every GLM loader. The Kimi hybrids run on the same loader too:
`kimi-linear` interleaves Kimi Delta Attention with MLA whose rope slice is
never rotated, and `kimi-k3` adds a full-rank KDA output gate, a sigmoid
output gate on MLA, `situ` activations, a latent MoE (routed experts in a
narrower space, MXFP4 blocks borrowed from the mapping) and attention
residuals (every few layers the residual stream is banked and restarted, and
each sublayer reads a softmax mix of the bank). Both are checked against an
independent float64 transcription of llama.cpp's `kimi-linear.cpp` /
`kimi-k3.cpp`.

The dense DeepSeek releases — DeepSeek-LLM, DeepSeek-Coder V1 and the
DeepSeek-R1 distills — are converted by llama.cpp as `llama` or `qwen2` and
load through those rows.

The `deepseek4` loader handles the architecture's three additions over V3:
Hyper-Connections mix the residual stream to `hc_mult` parallel copies with
Sinkhorn-normalised per-token weights, CSA/HCA compressor layers pool blocks of
4 / 128 tokens into a compressed KV, and the Lightning Indexer picks the
`index_topk` compressed positions each query attends to. The routed experts
stay quantized as IQ2_XXS trellis blocks decoded in-mapping during the matmul,
so a 162 B model keeps its on-disk footprint. Activations run in f32 on CPU.

DeepSeek-V4.1 (`deepseek41`) is a separate GGUF architecture served by the
same loader.  Each sublayer collapses the hyper-connection copies with the
mix the *previous* sublayer computed, and the last one's mix replaces V4's
learned head.  Only the layers that carry a compressor pool KV (at ratio 1
or 2, no overlap); the layers after each source read its rows, and index
keys come from that shared latent rather than from a second compressor.  A
few layers first add engram rows: each token's preceding n-grams are
hashed (after case/accent folding) into buckets of a huge table, which stays
paged in the mapping, and gated into every copy.  llama.cpp's own support is
still an unmerged runtime branch (behind ggml-org/llama.cpp#28696), which
leaves its two-level candidate mask unimplemented; that mask selects every
block below ~16K tokens of compressed context.  Joshua follows the same
graph, and its logits are pinned to an independent NumPy transcription of it.

Every Qwen architecture except the dense `qwen2` (candle's loader) goes
through Joshua's own `quantized_qwen` loader: one decoder layer
whose parts are optional — fused or split QKV with biases, per-head Q/K norm,
the Qwen3-Next generation's sigmoid output gate and partial RoPE, dense or
MoE FFN with a sigmoid-gated shared expert, and Gated DeltaNet linear
attention (causal conv + gated delta rule) for the hybrid models.  The VL
models' multi-section RoPE reduces, for text positions, to 1-D RoPE with the
"extra"-section frequencies frozen, exactly as llama.cpp computes it; image
input goes through the llama.cpp `mtmd` plugin below.  `qwen4exp` adds three
pieces: hyper-connections (the residual is several parallel streams mixed
by low-rank sigmoid gates, and the final mixer is the output norm), QSA
block-sparse attention (an indexer scores mean-pooled blocks of cached keys
and each query attends only to its best `indexer.top_k` cells plus its
incomplete tail block — dense until the context outgrows that budget), and
PLE n-gram hash embeddings (each token hashes its preceding n-grams into
rows of a shared table, gated into every stream through a dilated causal
conv).  Bonsai models are `qwen3` GGUFs in the 1-bit Q1_0 (`±d` per
element, 128-element blocks) and 2-bit Q2_0 (`{-1, 0, 1, 2}·d`, 64-element
blocks) formats candle cannot parse; the native loaders read such tensors
from the raw GGUF header, borrowing the blocks from the mapping and decoding
them inside an f32-activation matmul (on an accelerator, or without a
mapping, they are decoded to f32 at load).  Each architecture's logits are
pinned to an independent NumPy transcription of llama.cpp's graphs.  Recurrent layers cannot rewind to an arbitrary prefix, so Qwen3-Next,
Qwen3.5 and DeepSeek-V4/V4.1 resume edited contexts from a state checkpoint
and re-prefill only the divergence.  Not
loadable: `qwen3tts` (speech codec output) and `rwkv6qwen2` (an RWKV-6
distillation, not a Qwen decoder).

Example models:

- `google/gemma-3-270m-it` / `1b-it` / `4b-it`
- `Qwen/Qwen3-0.6B` / `1.7B`, `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3-Next-80B-A3B-Instruct`, `Qwen/Qwen3.5-9B` (as GGUF)
- `LiquidAI/LFM2-1.2B`
- `microsoft/Phi-3-mini-4k-instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`
- `THUDM/GLM-4-9B-0414`, `zai-org/GLM-4.5-Air`, `zai-org/GLM-4.7-Flash`, `zai-org/GLM-5.2`, `zai-org/GLM-5.3-Flash` (as GGUF)
- `deepseek-ai/deepseek-moe-16b-chat`, `deepseek-ai/DeepSeek-V2-Lite`, `moonshotai/Kimi-K2-Instruct` (as GGUF)
- `deepseek-ai/DeepSeek-V4-Flash-162B` (as GGUF)

Every other architecture name in llama.cpp's registry (Mamba, RWKV, GPT-2,
Granite, OLMo, StarCoder2, and ~70 more) is recognised at load time
and rejected with an error that names the architecture and lists what is
supported — so an unsupported model fails fast with a clear message instead
of a cryptic missing-tensor error.  Coverage grows as candle gains loaders;
adding one is a small patch to `src/model.rs`.

---

## NPU & llama.cpp backend interop (experimental)

Vendor NPU runtimes are proprietary C/C++ stacks, so Joshua contains them
behind three safety layers instead of linking them into the pure-Rust core:

1. **Trait boundary** — generation transparently falls back to the candle
   CPU/GPU path when a backend is missing or failing; a circuit breaker
   disables a backend after repeated failures.
2. **Plugin ABI, loaded at runtime** — a backend is any shared library
   exporting the four-function `joshua_npu_*` C ABI (`init` / `forward` /
   `reset` / `free`, documented in `joshua::npu`).  Nothing is linked at
   build time; the default build stays pure Rust.
3. **Process isolation** — by default the plugin runs inside the small
   `joshua-npu-shim` subprocess: control over pipes, tensors over shared
   memory, timeouts enforced, child killed on any violation.  A crashing or
   hanging vendor runtime costs one request, never the server.

```bash
# Isolated by default:
joshua serve --model m.gguf --npu-plugin /path/to/libvendor.so
# Opt into in-process loading (faster, but a plugin crash is fatal):
joshua serve --model m.gguf --npu-plugin /path/to/libvendor.so --npu-in-process
```

### Vision / multimodal

Vision rides the same plugin mechanism: an optional fifth ABI symbol,
`joshua_npu_media_prefill`, lets a plugin tokenise-and-prefill a prompt whose
`<__media__>` markers correspond to attached images.  The llama.cpp adapter
implements it with llama.cpp's `mtmd` — covering Qwen2.5-VL, Gemma 3 vision,
LLaVA, and the rest of its multimodal zoo:

```bash
# Point the adapter at the model's multimodal projector:
JOSHUA_LLAMA_MMPROJ=./weights/mmproj.gguf \
joshua serve --model ./weights/qwen2.5-vl.gguf \
    --npu-plugin target/release/libjoshua_llamacpp_npu.so
```

Clients send standard OpenAI vision messages (content parts with
`image_url` data URLs) or `ChatMessage.images` paths; decoding, sampling,
streaming, and tool calling work unchanged after the multimodal prefill.
Requests with images and no media-capable plugin fail fast with a clear
error.

### The llama.cpp adapter

No vendor ships Joshua plugins — they ship **llama.cpp/ggml backends**.  The
`joshua-llamacpp-npu` crate bridges that: it implements the plugin ABI by
driving llama.cpp itself, so every backend llama.cpp supports (Qualcomm
Hexagon NPU, Huawei CANN, CUDA, Vulkan, OpenCL, Metal, …) works through the
same isolated shim, against the same GGUF file, with no model conversion:

```bash
# Compiles llama.cpp — needs CMake + a C++ toolchain, which is exactly why
# it is NOT part of the default build; the C++ only ever runs in the shim.
cargo build --release -p joshua-llamacpp-npu

joshua serve --model m.gguf \
    --npu-plugin target/release/libjoshua_llamacpp_npu.so
```

Layer offload is controlled with `JOSHUA_LLAMA_N_GPU_LAYERS` (default: all).
NPU backends are enabled the same way as in llama.cpp itself — build it with
the vendor SDK (see llama.cpp's Snapdragon/CANN backend docs).  With
llama.cpp's `dynamic-backends` feature, ready-built `libggml-<name>` modules
are picked up at startup from `JOSHUA_LLAMA_BACKENDS_DIR` (when unset, the
compile-time default directory is scanned), so a cross-compiled Hexagon/CANN
backend drops in with no code change.

The test suite proves the stack end to end without real hardware: a mock
vendor plugin exercises determinism, crash containment (the plugin aborts —
the server survives), hang timeouts, and engine fallback; the llama.cpp
adapter is verified to produce byte-identical greedy output to Joshua's own
candle path on the same weights.

---

## Experimental DeepSeek V4 clustering (#86–91)

The `distributed` Cargo feature adds **CPU-only, static-cluster DeepSeek V4
generation** through `joshua cluster-run`, plus the building blocks below.
DeepSeek V4 Flash is the first full-model target. This is not a distributed
`Engine::complete` or OpenAI server mode; existing single-node inference is
unchanged. The library exposes:

- `distributed::deepseek4::DeepSeekCluster`: one ordered DeepSeek V4 request
  with routed-expert tensor parallelism, replicated attention and KV caches.
- `distributed::session::ClusterSession`: fixed authenticated membership,
  input/configuration agreement, chunked reductions and rank-zero broadcasts.
- `distributed::shard`: checked, block-aligned input-column slices of GGUF
  matrices, local mmap ownership, shard-only prefetch, and partial matvecs.
- `distributed::collective` (feature-gated): authenticated UDP multicast
  summation for a fixed set of ranks, with bounded retries/timeouts.
- `distributed::tcp` (feature-gated): authenticated TCP ring summation for
  explicitly configured ranks on networks without multicast.
- `distributed::discovery` (feature-gated): advisory `_joshua._tcp.local.`
  discovery and coordinator selection. Discovered nodes are **not** automatically
  trusted or admitted to a collective.
- `distributed::pipeline` (feature-gated): experimental CPU Qwen3 dense
  contiguous-layer stages with local KV, bounded scheduling and authenticated TCP.
- `distributed::partition`: deterministic, memory-constrained block allocation
  using caller-supplied capacity and topology observations.

### Correctness and memory model

Joshua stores a linear weight as `[output, input]` and computes `y = W x`.
For an all-reduce, split the **input/reduction dimension**: each rank computes
`W[:, start..end] x[start..end]`, then sums full-length output vectors. These
columns form a separate byte range in **every output row**, not one contiguous
slice of the tensor. Splitting output rows instead requires an all-gather,
not an all-reduce.

Boundaries are whole quantization blocks. Q8_0, Q4_K, Q2_K, IQ2_XXS and MXFP4
are covered by the sharding tests; invalid and empty shards are rejected.
Byte reconstruction is exact, but floating-point sums can differ with reduction
grouping, so numerical comparisons use tolerances rather than promising
bit-identical logits or generated tokens.

Pre-sync the **same immutable GGUF** to each node's local SSD, for example with
`rsync --partial model.gguf node:/srv/models/`, and compare `sha256sum` on each
copy before launch. Do not overwrite or truncate a file while mapped.
The shard path maps the local file lazily and only accesses/prefetches local
row slices; it does not call the engine's full-file prefetch. Mapping the whole
file reserves virtual addresses, not that amount of physical RAM. OS page
granularity, readahead, metadata, activations and runtime allocations mean RSS
is **not exactly** the encoded shard size; reserve additional RAM accordingly.
NFS does not share a page cache across machines and is not required.

### Run DeepSeek V4 Flash on a static cluster

Build the **same revision** on every node:

```bash
cargo build --release -p joshua --features distributed
```

Pre-sync the GGUF and `tokenizer.json` to each node's local SSD and verify
their checksums before launching. Startup checks GGUF headers, file lengths,
context limits, input tokens and generation settings; it deliberately **does
not hash all weight bytes**, which would read off-rank weights. Equal headers
do not prove equal weights.

Create a fresh job UUID and a random 32-byte key once, and securely distribute
the same values to every rank. For example:

```bash
export SESSION=$(python3 -c 'import uuid; print(uuid.uuid4())')
export JOSHUA_CLUSTER_KEY=$(openssl rand -hex 32)
```

On node 0 (`10.0.0.1`), with the model under `/srv/models/`:

```bash
./target/release/joshua cluster-run \
  --model /srv/models/deepseek-v4-flash.gguf \
  --rank 0 --world-size 2 --transport tcp \
  --peers 10.0.0.1:48888,10.0.0.2:48888 --session "$SESSION" \
  --n-ctx 4096 --prefill-chunk 32 --max-tokens 64 \
  "Explain how a hash table works."
```

Run the identical command on node 1, changing only `--rank 0` to `--rank 1`
and, if necessary, the local model/tokenizer paths. Launch all ranks together.
Only rank zero prints the completion; all ranks must participate until the job
finishes. The GGUF chat template is used by default. Use `--raw-prompt` for
already-formatted model input, or `--tokens 1,4,2` instead of a text prompt to
test pre-tokenized input and receive generated token IDs as JSON.

TCP is the default. To use multicast, omit `--peers`, select `--transport udp`,
and set the same `--group`/`--port` on every node with a per-node `--interface`
LAN address. For local testing, TCP peers can be
`127.0.0.1:48888,127.0.0.1:48889`. Open only the selected ports on a trusted
network: HMAC authenticates traffic but does **not encrypt it**. mDNS does not
automatically admit machines to the job.

Each routed MLP splits its intermediate dimension: gate/up **output rows**
and matching down-projection **input columns**. The elementwise SwiGLU stays
local; the weighted routed outputs are reduced before adding the replicated
shared expert. Boundaries respect down-projection quantization blocks. Too
many ranks for a nonempty aligned shard are rejected. Router decisions and
generated tokens are coordinated across ranks; sampling is greedy.

The encoded routed-expert byte totals printed at startup are **not RSS**.
Dense weights, embeddings, shared experts, attention/compression state and KV
are replicated on every node. Only local routed-expert ranges are read or
prefetched; whole-layer expert prefetch and the device expert cache are
disabled on this path. Short down-projection rows can put local and off-rank
columns on **every same OS page**, so that projection's residency can remain
near its unsharded size even though only local columns are decoded. Do not
budget physical RAM from the encoded shard ratio alone.
This first implementation uses CPU reference shard
matvecs, not the optimized accelerator or fused quantized kernels. It is a
correctness bring-up path, **not a throughput promise**.

The cluster handles one request at a time, with fixed membership and equal
block-balanced expert shards. It does not yet consume the heterogeneous
partition planner. A mismatch, timeout or failed rank invalidates the job;
restart **every** rank with a fresh UUID. There is no partial-result
degradation, mid-request transport switch, live repartitioning or automatic
failover. `--timeout-seconds` (default 120, maximum 120) applies to each
transport exchange, not the total inference time.

### Offline acceptance checks and issue status

Local regression tests compare tiny DeepSeek V4 IQ2_XXS/I32 hash and regular
MoE inference against a single-node reference, including prefill and decode.
Run the clustering and model tests with:

```bash
cargo test -p joshua --features distributed --lib distributed
cargo test -p joshua --features distributed --test deepseek4_tests
cargo test -p joshua --features distributed --bin joshua cluster_cli
```

Before treating the RFC as complete, validate the real Flash GGUF offline:

1. Compare a one-rank `cluster-run` baseline with two ranks using identical
   token input and greedy decoding. Record revision, GGUF checksum, quantization,
   context/chunk size, generated IDs and per-rank encoded shard bytes.
2. Inspect each process's `/proc/<pid>/smaps_rollup` after prefill and decode.
   Include replicated weights/KV and page overhead when interpreting residency.
3. Repeat on the LAN with both TCP and UDP; record end-to-end throughput
   (including prefill), interconnect speed and packet-loss behavior. Kill a rank
   and confirm peers fail within their configured exchange deadlines rather
   than emitting a successful incomplete completion.
4. Separately validate discovery join/leave timing and a 100-node discovery
   load. A tiny loopback test is not evidence for the LAN scalability targets.

Issues #86–91 are **not all complete**: #87 still needs LAN/scalability
verification; #88 needs real-network loss/throughput validation and its remaining
protocol optimizations; #89 has local shard/model coverage but does not promise
bit-exact floating-point results; #90 needs real-model residency measurements;
#91 still needs live topology measurement, runtime scheduling/repartitioning and
wall-clock balance validation. These gaps must not be marked complete merely
because the local inference path works.

### Experimental Qwen3 layer pipeline (#158)

The `distributed::pipeline` library and `pipeline_qwen3` example implement a
**CPU-only Qwen3 dense** prototype with static, contiguous layer stages. Each
worker loads only its assigned layers, retains its own per-session KV, and shares
immutable weights between sessions. Stage zero owns embeddings; the final stage
owns normalization and the output head (including tied-head fallback). Both local
mmap borrowing and the streamed/copying loader are supported. Other architectures,
accelerator stages, speculative all-row logits and `Engine`/HTTP integration are
not implemented by this prototype.

The coordinator forwards binary little-endian f32 residuals between workers.
It runs one RPC at a time on each stage connection, with bounded FIFO channels
between stages: independent requests and ordered prefill chunks overlap across
workers, while each session's absolute position and sequence number remain
strictly ordered. This scheduler does not batch a stage's matrix kernels or
change the existing layer-major `stream_prefill` algorithm. Autoregressive decode
still traverses every stage, so an isolated sequence can become slower.

A versioned manifest fixes model SHA-256, tensor schema, layer ownership, context,
chunk/session/batch/queue limits and memory reservations. Model hashing scans the
entire local GGUF with a bounded buffer at startup; this proves weight identity
but adds startup I/O and can warm unrelated pages. Selective weight construction
is still lazy when mmap is enabled. Keep each local GGUF immutable while running.
Every stage needs access to the identical file; physical per-stage GGUF packaging
is future work.

Worker budgets reserve compact weights (expanded norms/floating weights where
required, and dense matrices under `CANDLE_DEQUANTIZE_ALL`/`_F16`), loader scratch, geometric KV growth, repeated KV and attention/FFN
workspace, RoPE and wire buffers. The coordinator has a separate buffer budget.
These are conservative tensor planning estimates, **not enforced RSS quotas**:
allocator/thread overhead, file-page residency and backend-specific scratch still
need real-model measurement. Inputs, sessions, queues and frames have hard count
limits; over-budget plans are rejected before loading weights.

TCP frames bind job UUID, stage, direction and monotonic frame counter with
HMAC-SHA256. Authentication **does not encrypt** prompts or activations: use a
trusted private network or an encrypted tunnel. Each worker accepts exactly one
authenticated coordinator connection; a connection whose first frame is not an
authenticated handshake for that plan and stage is dropped and the worker keeps
listening. After the
handshake the worker exits on shutdown/disconnect/protocol error. A partial
forward is never retried. Worker loss invalidates the entire coordinator and all
its sessions; restart every worker with a fresh job UUID. `Pipeline::close`
releases an idle session, and `Pipeline::abort_handle` allows out-of-band active
cancellation of the whole job. Frame read/write deadlines prevent a stalled or
trickling peer from keeping transport alive indefinitely; the deadline starts at
a frame's first byte, so idle sessions between commands do not expire (TCP
keepalive detects a vanished coordinator). CPU compute itself is not preempted
by network cancellation.

Build and create a manifest (replace the layer ends and budgets for your model):

```bash
cargo build --release --features distributed --example pipeline_qwen3
./target/release/examples/pipeline_qwen3 plan \
  --model /models/qwen3.gguf --output /tmp/pipeline.json \
  --ends 16,32 --budgets-mib 8192,8192 \
  --context 4096 --chunk 128 --sessions 4 --batch 8 --queue-depth 2
```

Copy the manifest and identical model to both machines. Generate a fresh shared
job UUID and a secret key of at least 32 bytes out of band. Export the key as
`JOSHUA_PIPELINE_KEY` on coordinator and workers. Run each worker in its own
terminal (addresses below are examples):

```bash
./target/release/examples/pipeline_qwen3 worker \
  --model /models/qwen3.gguf --plan /tmp/pipeline.json --rank 0 \
  --listen 192.168.1.10:48900 --job "$job"
./target/release/examples/pipeline_qwen3 worker \
  --model /models/qwen3.gguf --plan /tmp/pipeline.json --rank 1 \
  --listen 192.168.1.11:48901 --job "$job"
./target/release/examples/pipeline_qwen3 run \
  --plan /tmp/pipeline.json --peers 192.168.1.10:48900,192.168.1.11:48901 \
  --job "$job" --tokens 1,4,2,7,5 --decode 16 --requests 4
```

`run` consumes model token IDs and returns generated IDs plus prefill/decode batch
time and per-stage compute/RPC/codec/input-wait/downstream-wait time and wire byte
counts. It is a fixed-length greedy proof, with no tokenizer or EOS/stop handling.
Use `worker --no-mmap` to exercise the streamed fallback. Timings exclude model
load, hashing and session admission; RPC time includes worker compute and network
wait, and wait counters describe this bounded scheduler rather than hardware
utilization.

Validation and reproducible diagnostics:

```bash
cargo test --features distributed --test pipeline_tests
cargo test --release --features distributed --test pipeline_tests \
  benchmark_pipeline_loopback -- --ignored --nocapture
JOSHUA_PIPELINE_EXAMPLE="$PWD/target/release/examples/pipeline_qwen3" \
  cargo test --release --features distributed --test pipeline_tests \
  pipeline_example_runs_three_separate_worker_processes -- --ignored --nocapture
```

F32 and Q8_0 fixtures cover two/three stages, both mmap/streamed loads, uneven stage
boundaries, interleaved sessions/chunks, causal masks, continuation through KV
buffer growth, context exhaustion, admission/cancellation, stale/duplicate
requests, malformed activation shapes, authentication and worker failure.
Pipeline logits match the same local path bit for bit. Qwen3's full-attention path
does not exercise sliding-window wraparound, and no accelerator stage is claimed.
The separate-process test checks three actual worker processes and greedy parity.

An initial release microbenchmark on an Apple M5 Pro (CPU, TCP loopback, F32 tiny
fixture: 3 layers, hidden 8, vocab 16, 32 prompt tokens in two 16-token chunks,
8 decode forwards per request) produced these medians after one warmup and five
measured runs. Local execution processes requests serially; pipeline stages
execute concurrently. Numbers are whole-batch milliseconds, not latency percentiles:

| Requests | Execution | Prefill ms | Decode ms |
|---|---|---:|---:|
| 1 | Local | 0.923 | 1.034 |
| 1 | 2 stages | 0.994 | 2.208 |
| 1 | 3 stages | 1.137 | 3.020 |
| 4 | Local | 3.557 | 4.635 |
| 4 | 2 stages | 3.200 | 6.834 |
| 4 | 3 stages | 2.485 | 6.790 |

This demonstrates prefill overlap and decode overhead on a tiny workload. It does
not establish a production speedup or aggregate model-capacity gain. Real LAN
RTT/bandwidth, model-sized residency/peak RSS, larger concurrency, per-request
TTFT/inter-token percentiles and comparisons with optimized local scheduling
remain unmeasured. Existing tensor-sharded clustering supports DeepSeek V4, not
Qwen3, so this is not a same-model comparison with `DeepSeekCluster`. Issue #158
remains open for those measurements and follow-on architecture/device work.

### Run the linear-layer proof

The example generates deterministic activations and accepts any supported 2-D
GGUF weight via `--model` / `--tensor`. A small Q8_0 fixture avoids downloading
a model:

```bash
cargo build --features distributed --example cluster_linear
./target/debug/examples/cluster_linear fixture --output /tmp/joshua-linear.gguf
./target/debug/examples/cluster_linear local --model /tmp/joshua-linear.gguf --shards 3

# Generate once per job; share these out of band with the other ranks.
export JOSHUA_CLUSTER_KEY="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
session="$(cat /proc/sys/kernel/random/uuid)"

# Two independent processes, three consecutive collectives, on Linux loopback.
./target/debug/examples/cluster_linear rank --model /tmp/joshua-linear.gguf \
  --rank 0 --world-size 2 --session "$session" --steps 3 --verify &
rank0=$!
./target/debug/examples/cluster_linear rank --model /tmp/joshua-linear.gguf \
  --rank 1 --world-size 2 --session "$session" --steps 3 --verify &
rank1=$!
wait "$rank0"
wait "$rank1"
unset JOSHUA_CLUSTER_KEY
```

The fixture command refuses to overwrite existing files. `--verify` deliberately
reads the full weight on each rank; omit it when evaluating shard-only residency.
For two machines, use the same key, fresh session, tensor and GGUF on both,
distinct ranks, and `--interface <local-LAN-IPv4>` instead of loopback. Permit the
chosen multicast group/UDP port through the firewall. Launch all ranks within
the configured deadline (`--timeout-seconds`, default 10); rank output is one
JSON vector per step. This proves a **linear layer**, not token generation.

### TCP fallback without multicast (#88)

Select `--transport tcp` explicitly before starting the job. Supply the same
`--peers` list on every rank, ordered by rank number, with exactly `--world-size`
distinct IP:port addresses. Each rank listens on its own listed address and
connects to its successor in the ring; the last rank connects to rank zero.
Use reachable local-interface addresses, not wildcard addresses. For a
same-machine test, assign a different loopback port to each process:

```bash
export JOSHUA_CLUSTER_KEY="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
session="$(cat /proc/sys/kernel/random/uuid)"
peers="127.0.0.1:48888,127.0.0.1:48889"

./target/debug/examples/cluster_linear rank --model /tmp/joshua-linear.gguf \
  --transport tcp --peers "$peers" --rank 0 --world-size 2 \
  --session "$session" --steps 3 --verify &
rank0=$!
./target/debug/examples/cluster_linear rank --model /tmp/joshua-linear.gguf \
  --transport tcp --peers "$peers" --rank 1 --world-size 2 \
  --session "$session" --steps 3 --verify &
rank1=$!
wait "$rank0"
wait "$rank1"
unset JOSHUA_CLUSTER_KEY
```

On separate machines, replace loopback with each machine's LAN address and
permit inbound TCP on the listed ports. The UDP `--group`, `--port` and
`--interface` settings do not configure TCP. All ranks still require the same
immutable local GGUF, tensor, fresh session and key. TCP does not perform
discovery, model synchronization or automatic cluster admission.

The library's `TcpAllReduceGroup` binds its listener on construction and
establishes ring connections during the first collective. Connections persist
across steps. Input vectors circulate around the ring and are summed in rank
order, with the same tensor/aggregate storage bounds as UDP. This is a
correctness-first ring exchange, not an optimized reduce-scatter implementation.
Authentication binds messages to the session and ordered membership; it does
**not encrypt** activations. Connection setup and I/O share a bounded deadline.
An exchange failure leaves the caller's input unchanged and poisons the group.
Restart **all ranks** with a new session after failure; never switch transports
mid-job. TCP does not guarantee globally atomic success during a partition.

### Discovery and planning

For advisory discovery, run `cluster_linear discover --node-id <persistent-UUID>`
on each machine. Save each node's UUID in its configuration and reuse it on
restart. The advertised port is reserved for future control-plane integration;
the example does not implement a TCP inference service.

`cluster_linear plan --model <GGUF> --tensor <name> --nodes <nodes.json>`
prints a static allocation. `nodes.json` is an array of `NodeCapacity` records
(`id`, `available_bytes`, `reserved_bytes`, `compute_weight`);
`--links <links.json>` accepts measured `LinkObservation` records (`from`, `to`,
`latency_seconds`, `bandwidth_bytes_per_second`). These records are operator
inputs, not automatically collected probes. Library callers can apply the
returned column ranges with `ShardedTensor::with_input_range`; the `rank`
example intentionally uses equal block partitions rather than consuming a plan.

### Operational limits and remaining work

Use an isolated, trusted LAN. Collective participants must share a fresh
session ID and a strong pre-shared key; authentication does not encrypt
activations or protect against a malicious key holder. Never reuse a session
ID after restarting ranks. mDNS advertisements are untrusted hints, not an
authorization or resource-verification mechanism.

A missing rank causes an error, never a silently incomplete activation sum.
After a failed collective, stop the entire job and restart all ranks with a new
session; dynamic membership/remapping is not implemented. A network partition
can cause participants to observe different success/failure outcomes.

These issues remain **partially addressed**: full-model forward/KV-cache
integration, authenticated cluster admission and live topology probes,
automatic model sync, FEC, draining/repartitioning, and hardware
acceptance tests are future work. Neither two-machine/100-node discovery,
10% real-network packet-loss tolerance, `/proc/self/smaps` scaling, nor the
80%-throughput and <10%-imbalance targets have been established. The planner
is a heuristic, not an optimal P99 scheduler.

Validation includes quantized shard/reference comparisons, deterministic
membership/election and memory-planning tests, real loopback UDP retry
tests with injected packet loss, and TCP ring tests. The example tests also
compare three TCP ranks' quantized partial matvecs with an unsharded reference:

```bash
cargo test -p joshua --features distributed --lib distributed
cargo test -p joshua --features distributed --example cluster_linear
```

The multicast integration test is explicitly
ignored by default and can be run on a multicast-enabled host:

```bash
cargo test -p joshua --features distributed --lib distributed::collective -- --ignored
```

The development sandbox rejected multicast sends with `EPERM`, including the
two-process example above; unicast loopback protocol tests do not establish
multicast interoperability or LAN throughput.

---

## Pre-push checks

`just` is the preferred local entrypoint; the same checks run standalone
through the script:

```bash
just check                 # or: scripts/pre-push-check.sh
just check-full            # or: scripts/pre-push-check.sh --full
```

`check` runs, in order:

1. `cargo fmt --check`, reported informationally per the `docs/SPEC.md`
   non-blocking lint policy because `origin/main` has pre-existing rustfmt
   drift across the tree, then `rustfmt --check` on only the Rust files
   changed since the merge base with `origin/main`, using the edition from
   each file's owning `Cargo.toml` (strict; do not reformat unrelated files)
2. `cargo clippy --all-targets --no-deps` (scoped variant: `-D warnings` is
   blocked by pre-existing findings on `origin/main`, so warnings are reported
   and errors still fail)
3. `cargo test --lib` (focused library subset; `check-full` runs
   `cargo test --tests` instead)
4. `python3 -m unittest discover -s scripts -p 'test_regression_gate.py' -v`
   when `scripts/test_regression_gate.py` is present (skipped otherwise, since
   unittest exits 5 when it matches zero tests)
5. `scripts/test_pre_push_check.sh` (focused gate and hook tests)
6. `cargo audit` when `cargo-audit` is on `PATH`, otherwise a non-fatal SKIP
   (`cargo install cargo-audit` to enable it)

Enable the pre-push hook with:

```bash
git config core.hooksPath .githooks
```

The hook reads git's pre-push stdin and refuses pushes whose local SHA is not
the checked-out `HEAD` or that come from a dirty working tree, so the gate
validates the exact pushed commit. Deletion-only pushes skip the gate.

## CPU kernel checks

IQ2_XXS and MXFP4 keep weights compressed and reuse decoded vectors across
prompt rows on NEON and AVX2. AVX-512 remains the preferred path when available;
`JOSHUA_SIMD=scalar` selects the portable fallback for comparison.

```bash
cargo test --release --lib iq2xxs
cargo test --release --lib mxfp4
cargo test --release --lib bench_ -- --ignored --nocapture --test-threads=1
```

The ignored benchmarks compare isolated, in-memory kernels with the portable
worker using the same inputs and serial row scheduling. Sampling benchmarks
also compare full sorting with top-k selection and fresh with reused speculative
workspaces. They do not measure full-model generation or disk paging. Run them
separately from other workloads.

## Roadmap

- [x] Chat completions (non-streaming)
- [x] Chat completions (SSE streaming)
- [x] Anthropic Messages API (`/v1/messages`, streaming and tool use)
- [x] Operational endpoints (`/status`, `/metrics`, `/props`, `/slots`, `/tokenize`)
- [x] Repeatable `bench` and `report` commands
- [x] Compressed KV cache, opt-in (`--kv-cache-type f16|q8`, CPU, CUDA incl. CUDA Graphs & FlashAttention-2, Metal, and Vulkan; `src/kv_compress.rs`, `src/attention/`)
- [x] Legacy text completions
- [x] OpenAI-compatible model list
- [x] mmap-based model loading
- [x] Multi-architecture GGUF dispatch (all candle quantized loaders)
- [x] Per-model chat templates from GGUF metadata
- [x] Dense embeddings (llama / qwen2 / qwen3 embedding models, GGUF pooling metadata)
- [x] Tool / function calling (OpenAI-compatible, Hermes/Mistral/Llama-3 formats)
- [x] GPU acceleration (`cuda` / `metal` cargo features)
- [x] KV-cache sharing across requests (warm model pool with prefix reuse)
- [x] Speculative decoding (prompt-lookup drafts, lossless verification with KV rollback)
- [x] DeepSeek-V4 sparse-attention MoE loader (Hyper-Connections, CSA/HCA KV compression, Lightning Indexer, IQ2_XXS experts)
- [x] DeepSeek-V2/V3 MLA latent cache (~70× smaller KV cache, prefill == incremental)
- [x] Fused AVX2 k-quant kernels and SIMD quantized matmuls (CPU prefill/decode speed-ups)
- [x] AVX-512 backend: 16-lane fused kernels for every CPU quant format (the k-quants, every i-quant, TQ1_0/TQ2_0, MXFP4/NVFP4, Q1_0/Q2_0)
- [x] Every llama.cpp weight format, including the i-quants and ternary formats, for every loader
- [x] Sparse-MoE weight management (hot-weight pinning, mlock with memlock-limit check, prefill streaming)
- [x] Models larger than VRAM (host-resident experts with the dense set on the GPU, weights shared across sessions, quantized embedding table)
- [x] Vision / multimodal support (OpenAI image messages via llama.cpp `mtmd` through the plugin shim)
- [x] Speech-to-text (Whisper — pure-Rust pipeline, `/v1/audio/transcriptions`)
- [x] NPU backend architecture (isolated vendor-plugin shim + llama.cpp adapter for Hexagon/CANN/…)
- [x] Kimi-Linear and Kimi K3 (Kimi Delta Attention, attention residuals, latent MoE, `situ`, MXFP4 experts)
- [x] Qwen4-35B-A3B (`qwen4exp`) full support (N-part split GGUFs, `--ple` host-resident engram sidecar, merged tensors, dense support, raw-dtype `token_embd`, built-in MTP, CUDA DeltaNet/HC/routing fusions)
- [x] CUDA, Metal & Vulkan attention and decode fusions (CUDA FlashAttention-2 & Tensor Core `mma.sync`, `CudaDecodeGraph` & `HybridCudaGraph` with GPU slot table, `sm_120` MMQ & fused sibling MMVQ, Metal `mul_mat_id` + SDPA fusions, Vulkan tiled/subgroup SDPA + decode fusions, shared `src/cuda_fusions.rs`, modular `src/attention/`)
- [x] Iteration-level continuous batching decode (`b <= 8`, `src/batch_decode.rs`)
- [x] Aurora Silicon (Apple Silicon Linux) acceleration stack (Vulkan 1.3/1.4, Apple AGX GEMV, `VK_KHR_cooperative_matrix`, `VK_EXT_external_memory_host`, 16 KiB/32 MiB huge pages, `aarch64` `dotprod`/`i8mm`/SME, pure-Rust Linux DRM ANE driver covering ABIs 0/1/2/3 — real hardware qualification pending)

See [`docs/PLAN.md`](docs/PLAN.md) for active backlog items, open issues, and pending hardware qualification.

---

## License

MITNC — see [LICENSE](LICENSE)