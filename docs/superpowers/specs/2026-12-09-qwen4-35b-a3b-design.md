# Qwen4-35B-A3B Full Support Design (Approach 3)

**Date:** 2026-12-09
**Status:** Implemented & Merged (historical spec — see [docs/SPEC.md](../../SPEC.md) and [docs/PLAN.md](../../PLAN.md) for current status)
**Target Hardware:**
- **Kleya** — Linux x86_64, AMD Ryzen 9 9950X, 74–80 GB RAM, RTX 5060 Ti (16 GB VRAM, CUDA), Intel Arc B50 (16 GB VRAM, Vulkan/SYCL), NVMe SSD
- **MacBook Pro M5 Pro** — macOS arm64, Apple M5 Pro, Metal 4 unified memory (zero-copy Metal mmap)

---

## 1. Intent and Why

Joshua already implements the core `qwen4exp` architecture (`src/quantized_qwen.rs` + `src/quantized_qwen/qwen4exp.rs`) from September 2026's Qwen3.8-Flash-Next preview: hyper-connections (`HyperMix`), Gated DeltaNet with `sigmoid(z)` output gating, QSA block-sparse attention, and PLE n-gram hash embeddings.

However, the released **Qwen4-35B-A3B** model (`Qwen/Qwen4-35B-A3B`, `unsloth/Qwen4-35B-A3B-GGUF`, upstream `llama.cpp` PRs #29761, #31028, #32476, #32669, #33626, #33702, #33778, #33853) cannot currently load or run in Joshua due to six concrete gaps:

1. **Multi-part split GGUFs & `--ple` sidecar**: Every Unsloth Qwen4-35B-A3B quant ships as a 2-part split GGUF (`-00001-of-00002.gguf` holding 911 model+MTP tensors; `-00002-of-00002.gguf` holding the 11.5–41 GB `per_layer_token_embd.weight` engram table) with optional swappable engram `.gguf_file` sidecars. Joshua currently refuses split GGUFs (`split.count > 1`) in `gguf_ext::GgufHeader::validate_layout`.
2. **Merged `qwen4exp` tensors**: Conversions after llama.cpp #31028 merge shared-input projections into `hc_attn_down_inject`, `hc_ffn_down_inject`, `attn_qkv_gate`, and `ssm_beta_alpha` (plus optional fused full-attention `attn_qkv` in #33853). Joshua only loads the legacy unmerged names.
3. **Host-resident PLE & raw-dtype `token_embd`**: `per_layer_token_embd.weight` is 20.5B parameters (`160,003,584 × 128`, 11.5 GB in `IQ4_NL` to 41 GB in `BF16`). Today `Ple::load` loads it onto the accelerator device and `engine.rs` counts it in GPU VRAM (`QUANTIZED_STEMS`). On Kleya (16 GB VRAM) this OOMs immediately — and for `IQ4_NL`, `gguf_ext::raw_qtensor` would attempt to decode 20.5B weights into ~82 GB of F32 RAM. Similarly, `UD-Q4_K_XL` stores `token_embd.weight` (`248,320 × 2048`) as `IQ4_NL`, which would blow up to 2.0 GB of F32 on GPU VRAM if decoded eagerly instead of gathered from CPU mmap.
4. **Qwen4 chat template, reasoning effort, and tokenizer discovery**: `Qwen4-35B-A3B.jinja` uses `{%- generation -%}` / `{%- endgeneration -%}` tags (which `minijinja` rejects), restricts `reasoning_effort` to `('xhigh', 'high', 'low', 'off')` and raises on conflicting `enable_thinking=false` + `reasoning_effort='low'` (which Joshua's `reasoning_template_kwargs` currently emits), uses compact `<think>...</think>` without newlines, and uses `<|im_start|>tool\n`. Furthermore, `Qwen/Qwen4-35B-A3B` places `tokenizer.json` under `tokenizer-compat/tokenizer.json`.
5. **Qwen4 built-in MTP speculative decoding (`blk.40` / `nextn.*`)**: `Mtp::load` currently returns `None` when `cfg.hyper.is_some()`, `QsaConfig::from_meta` drops index `n_layer` of `attention.compress_ratios`, and `native_session.rs` assumes MTP seeds are single-stream normed hidden states rather than Qwen4's un-normed `hc`-wide residual streams with full-width `hnorm`, per-stream `eh_proj`, QSA indexer cache, and `nextn.hc_head_*` output collapse.
6. **Dense `qwen4exp` (`n_expert == 0`) & FP8 PLE scale**: llama.cpp PR #33626 added dense `qwen4exp` support and #32476/#32669 added `per_layer_token_embd.scale`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Load and run real `Qwen4-35B-A3B` GGUFs (including Unsloth 2-part split quants such as `UD-Q4_K_XL`, `UD-IQ4_XS`, `UD-Q3_K_XL`, `Q8_0`, and single-file merged GGUFs) on Kleya (CPU, CUDA, Vulkan, SYCL) and MacBook Pro M5 Pro (CPU, Metal zero-copy).
- Support general N-part split GGUFs automatically on `TensorSource`-backed loaders (`quantized_qwen`, `quantized_deepseek2`, `quantized_nemotron`) from shard 1 (or a directory containing the shards), plus `--ple <path>` (`JOSHUA_PLE_PATH`) to attach or override the `per_layer_token_embd` table from a standalone `.gguf` / `.gguf_file` (even when shard 2 is absent on disk).
- Support raw-dtype routed experts (`IQ4_XS`, `IQ3_S`, `IQ4_NL`, `IQ2_*`, `MXFP4`, etc.) in `quantized_qwen` (matching `quantized_deepseek2` and `quantized_nemotron`) with host expert placement on accelerators while keeping zero-copy Metal (`ZcContext`) enabled for dense weights on M5 Pro.
- Load both merged (`hc_attn_down_inject`, `hc_ffn_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`, fused full-attention `attn_qkv`) and legacy unmerged `qwen4exp` tensors with exact numerical parity against `llama.cpp`'s `qwen4exp.cpp`.
- Keep `per_layer_token_embd.weight` CPU-mmap'd (`Residency::Host`) across all backends, honoring `--engram-tier` (`auto` / `ram` / `disk`) and reporting residency separately via `engram_residency()`, matching DeepSeek-V4.1's engram policy.
- Keep raw-dtype `token_embd.weight` (e.g. `IQ4_NL`) CPU-mmap'd on accelerators so row gather copies only `[b, t, hidden]` per step instead of decoding to multi-GB F32 VRAM.
- Render `Qwen4-35B-A3B.jinja` cleanly (including `{%- generation -%}` tags, `reasoning_effort` / `enable_thinking`, compact `<think>...</think>`, `<|im_start|>tool\n`, and `qwen3_coder` XML tool calls) and discover `tokenizer-compat/tokenizer.json` automatically.
- Support Qwen4's built-in 1-layer QSA + Hyper-Connection + MoE MTP speculative drafter (`--mtp N`), matching `llama.cpp`'s `graph_mtp` with exact numerical parity, verification rollback (including MTP's `QsaCache`), prefix-cache snapshots, and zero impact on trunk logits.

### Non-Goals
- Multimodal vision/video projector support (`--mmproj` / `Qwen4ExpVisionModel`).
- Fused `ffn_gate_up_exps` expert packing (not emitted by `conversion/qwen4exp.py` or Unsloth Qwen4-35B-A3B GGUFs; keep explicit unsupported error).
- New raw GGUF `F8_E4M3` block dequantization kernels (not used by Unsloth/llama.cpp standard quants; `per_layer_token_embd.scale` will still be applied if present on any supported dtype).
- Constructing a tokenizer directly from GGUF vocab arrays without `tokenizer.json`.
- Multi-shard split-GGUF refactoring for `quantized_deepseek4` (including its Tier-3 SSD `pread` cache) or candle's 6 stock loaders (`Llama`, `Gemma`, `Lfm2`, `Phi2`, `Phi3`, `Qwen2`), and multi-shard `JOSHUA_GPU_WEIGHT_CACHE` (`paged_weights::WeightCache`). *(Builder call: scoped to `TensorSource`-backed loaders; split GGUFs on other architectures return a clear error pointing to `llama-gguf-split --merge`.)*

### Anti-Goals
- Never upload `per_layer_token_embd.weight` to GPU VRAM or eagerly dequantize it to F32 RAM.
- Never break existing `qwen4exp` (unmerged), `qwen35moe`, `qwen3moe`, `glm4moe`, or `deepseek41` output parity, residency accounting, or MTP tests.
- Never duplicate CLI model-load flags across subcommands or duplicate shared logic from `ngram`, `token_embedding`, `attention`, `placement`, or `moe` (`AGENTS.md`).

---

## 3. Constraints

- **VRAM ceiling on Kleya**: 16 GB per GPU (RTX 5060 Ti CUDA, Arc B50 Vulkan/SYCL). Dense non-expert, non-PLE weights of Qwen4-35B-A3B (~2–4 GB) must stay comfortably inside 16 GB VRAM alongside KV cache and optional VRAM expert cache (`--device-expert-cache`), while the 256 routed experts (~20 GB in Q4) use existing expert placement and the 11.5–41 GB PLE table stays on CPU mmap (`Residency::Host`).
- **Unified memory on M5 Pro**: Zero-copy Metal (`ZcContext` / `ZcWeight`) must continue binding quantized weights directly from the mmap without duplicating buffers, and `per_layer_token_embd` must stay CPU-mmap'd (demand-paged from SSD) rather than wrapped into Metal GPU buffers.
- **MTP memory opt-in**: Loading `blk.40` (which carries its own 256 routed experts, ~0.5–1 GB) remains opt-in via `--mtp N` / `with_mtp_block`, matching existing Joshua MTP loaders.
- **Exact parity**: All `qwen4exp` math (trunk + MTP) must match `llama.cpp` `src/models/qwen4exp.cpp` on tiny GGUF fixtures within `1e-5`–`1e-6` against an independent float64 NumPy reference.

---

## 4. Approaches Considered

1. **Native split-GGUF loading + optional `--ple` sidecar, trunk inference only**
   - *Pros*: Out-of-the-box support for Unsloth 2-part Qwen4 GGUFs and swappable engrams; smaller scope by deferring MTP.
   - *Cons*: Leaves Qwen4's bundled MTP draft head unused.
2. **Single-file GGUF + `--ple` sidecar only (require `llama-gguf-split --merge`)**
   - *Pros*: Minimal changes to GGUF loading.
   - *Cons*: Forces an offline merge or manual `--ple` flag for every downloaded multi-part quant.
3. **Approach 1 + built-in Qwen4 MTP speculative decoding (`blk.40` / `nextn.*`) — SELECTED**
   - *Pros*: Complete out-of-the-box support for Unsloth/HuggingFace Qwen4-35B-A3B GGUFs including self-speculative MTP speedup on Kleya and M5 Pro.
   - *Cons*: Largest scope (four coordinated subsystems: multi-shard GGUF + `--ple`, `qwen4exp` merged tensors + host PLE/token_embd, Qwen4 template/reasoning/tokenizer, and hyper-connection + QSA MTP).

The user explicitly selected **Approach 3**.

---

## 5. Detailed Design

### 5.1 Split-GGUF and `--ple` Sidecar Loading

#### Shard Discovery and Validation (`src/gguf_ext.rs`, `src/engine.rs`)
- Define a `GgufShardSet` / multi-shard opening path:
  - When `find_gguf_in_dir(dir)` scans a directory containing split shards (`*-00001-of-NNNNN.gguf`, `*-00002-of-NNNNN.gguf`, …), ignore `.gguf_file` and `mmproj*.gguf` files as model candidates, and select shard 1 (`-00001-of-`) as the primary entry point instead of failing or picking an arbitrary shard.
  - When opening a GGUF file whose header has `split.count > 1`:
    - If `split.no != 0`, derive shard 1's path (or return a clear error pointing at `-00001-of-NNNNN.gguf`).
    - Derive sibling paths `<prefix>-{:05}-of-{:05}.gguf` for `idx in 1..split_count`.
    - Validate each shard's internal tensor bounds (`validate_shard_layout(file_len)` — same span/overlap/EOF check as `validate_layout`, minus the unconditional `split.count > 1` rejection).
    - Verify `split.no == idx`, `split.count == split_count`, no duplicate tensor names across shards, and total tensor count matches `split.tensors.count` (when present).
  - **Interaction with `--ple <path>`**:
    - Add `--ple <path>` (`JOSHUA_PLE_PATH`) to the shared CLI model-load flags and `EngineOptions::ple_path: Option<PathBuf>`.
    - Open the `--ple` file (accepting both `.gguf` and `.gguf_file`), run per-file span/overlap validation (`validate_shard_layout`), and ignore `split.no`/`split.count` on the sidecar itself (since Unsloth's standalone `engram/*.gguf_file` files carry `split.no=1, split.count=2`).
    - Validate that the `--ple` file provides `per_layer_token_embd.weight` (and optionally `per_layer_token_embd.scale`).
    - Register the `--ple` shard as an override for `per_layer_token_embd.*` tensors.
    - **Missing shard-2 tolerance when `--ple` is given**: If a 2-part split GGUF has shard 1 (`split.count == 2`) with `n_tensors == split.tensors.count - 1` (or `split.tensors.count - 2` with `.scale`), shard 2 is absent on disk, and `--ple` supplies the remaining `per_layer_token_embd.*` tensor(s) matching `split.tensors.count`, accept the load cleanly without requiring shard 2 on disk. If any other shard is missing, fail with a clear error listing the missing shard path.

#### Multi-Shard `TensorSource` and Mappings (`src/tensor_source.rs`, `src/engine.rs`, `src/model.rs`)
- Introduce a `Shard<R>` entry holding `(GgufHeader, gguf_file::Content, Option<Arc<Mmap>>, R)` (or an `ExtraShard` table inside `TensorSource` so single-file callers pay zero overhead and keep existing APIs working):
  - Shard 0 holds all GGUF metadata (`ct.metadata`) plus shard 0's tensors.
  - Extra shards (`1..n`, plus optional `--ple` override shard) are indexed by a `HashMap<String, usize>` (`tensor_name -> shard_index`, with `--ple` overriding `per_layer_token_embd.*`).
  - `TensorSource::has`, `raw_dtype`, `qtensor`, `qtensor_on_cpu`, `expert_tensor`, and `qtensor_prefetch` (for `MmapPrefetch` handles) dispatch transparently to the owning shard's `(ct, raw, mmap, reader)`.
  - For **zero-copy Metal** (`ZcContext`): create a `ZcContext` per mmap'd non-PLE shard (or map each shard that holds GPU weights); `Reader::qmatmul` looks up the tensor in its owning shard's `ZcContext` when present. The PLE shard is never wrapped into Metal buffers because `per_layer_token_embd` stays CPU-mmap'd.
  - For **hot-weight pinning / memory accounting (`GgufFacts`, `device_weight_bytes`, `weight_ranges`)**: construct a merged logical header view (all shards' `RawTensorInfo` for size/residency accounting; per-shard byte ranges for `madvise` / `mlock`). Explicit huge pages apply only to non-PLE shards (or fall back to normal file-backed mmap for the PLE shard so a 20–40 GB PLE table is never copied into anonymous huge pages).
  - **Loader scope (builder call)**: Multi-shard GGUFs are supported on all `TensorSource`-backed loaders (`quantized_qwen`, `quantized_deepseek2`, `quantized_nemotron`). Opening a split GGUF for `deepseek4` or stock candle loaders (`llama`, `gemma`, `lfm2`, `phi2`, `phi3`, `qwen2`) fails cleanly with a clear error pointing to `llama-gguf-split --merge`. `JOSHUA_GPU_WEIGHT_CACHE` (`paged_weights::WeightCache`) remains single-shard (if enabled on a multi-shard model, warn and disable or bind shard 0 only if all routed experts reside in shard 0).
  - **Backward compatibility for single-file callers** (`ModelWeights::from_gguf`, `from_gguf_mmap`, `tests/common`): keep existing single-file signatures working unchanged, delegating to the multi-shard loader with `extra_shards = &[]`.

---

### 5.2 `qwen4exp` Merged Tensors, Dense Support, Host PLE, and Raw-Dtype `token_embd`

#### Merged Tensors (`src/quantized_qwen/qwen4exp.rs`, `src/quantized_qwen.rs`)
Follow `llama.cpp`'s `src/models/qwen4exp.cpp` (`create_merged`): always check for the merged tensor first, falling back to the separate tensors for older GGUFs and existing tiny fixtures.

1. **`HyperMix` (`hc_attn_down_inject` / `hc_ffn_down_inject`)**:
   - Represent the projection as:
     ```rust
     enum HyperDown {
         Merged { w: Weight, low_rank: usize },
         Split { down: Weight, inject: Option<Weight> },
     }
     ```
   - When `{prefix}_down_inject.weight` exists (dimensions `[low_rank + hc, hc * n_embd]`):
     - One matmul: `let out = (w.forward(&xn)? / self.hc as f64)?;`
     - `lo = silu(&out.narrow(D::Minus1, 0, low_rank)?)?`
     - `inject = Some(out.narrow(D::Minus1, low_rank, self.hc)?)` (already scaled by `1 / hc`!)
   - For the unmerged `Split` path: scale `inject` by `1 / hc` inside `mix()` as well (`(w.forward(&xn)? / self.hc as f64)?`), and simplify `combine()` to `(sigmoid(inject)? * 2.0)?` so both paths execute the exact same math and cannot double-scale.
   - Output mixers (`output_hc_*`, `blk.{n_layer}.nextn.hc_head_*`) have no `inject` and always use `Split { down, inject: None }`.

2. **`DeltaInput` (`attn_qkv_gate`)**:
   - Add `Fused(Weight)` variant to `DeltaInput` when `{p}.attn_qkv_gate.weight` exists (`[conv_dim + value_dim, n_embd]`):
     - Single matmul `y = w.forward(xs)?`
     - `qkv = y.narrow(D::Minus1, 0, conv_dim)?`, `z = y.narrow(D::Minus1, conv_dim, value_dim)?`.

3. **`BetaAlpha` (`ssm_beta_alpha`)**:
   - Add `Cat(Weight)` variant to `BetaAlpha` when `{p}.ssm_beta_alpha.weight` exists (`[2 * n_v_heads, n_embd]`):
     - Single matmul `y = w.forward(xs)?`
     - `beta = y.narrow(D::Minus1, 0, n_v_heads)?`, `alpha = y.narrow(D::Minus1, n_v_heads, n_v_heads)?`.
   - Note: distinguish `ssm_beta_alpha.weight` (concatenated `[beta | alpha]`, Qwen3.5/Qwen4) from `ssm_ba.weight` (grouped per key head, Qwen3-Next).

4. **Full-Attention Fused QKV & Dense `qwen4exp`**:
   - `Qkv::load` in `src/quantized_qwen.rs` already supports `{p}.attn_qkv.weight` with `q_dim = n_head * head_dim * 2` when `gated_attn = true`; verify with a `qwen4exp` fused-QKV test.
   - `load_layer` already selects `FeedForward::Dense` when `cfg.n_expert == 0`; verify `Config::from_metadata` permits `expert_count == 0` on `qwen4exp` (matching llama.cpp PR #33626).

5. **Residency Stem Table (`src/engine.rs`)**:
   - Add `"hc_attn_down_inject"`, `"hc_ffn_down_inject"`, `"attn_qkv_gate"`, `"ssm_beta_alpha"` to `QUANTIZED_STEMS`.
   - Move `"per_layer_token_embd"` out of `QUANTIZED_STEMS` and classify it as `Residency::Host` (alongside `"engram_embd"`).
   - Classify `"per_layer_token_embd.scale"` as `Residency::F32` (4-byte scalar).
   - Classify `nextn.*` tensors (`nextn.eh_proj`, `nextn.hc_head_down`, `nextn.hc_head_up`, `nextn.enorm`, `nextn.hnorm`, `nextn.hc_head_norm`) cleanly so `device_weight_bytes` accounts for MTP when enabled (and excludes `blk.{n_layer}.*` when `--mtp == 0`, as `engine.rs` already does for NextN blocks).

#### Host-Resident PLE (`src/quantized_qwen/qwen4exp.rs`, `src/quantized_qwen.rs`, `src/model.rs`)
- Load `per_layer_token_embd.weight` on `Device::Cpu` via `TensorSource::qtensor_on_cpu("per_layer_token_embd.weight")`:
  - Uses mmap-borrowed `MmapBlocks` (for candle dtypes: `Q8_0`, `Q5_1`, `BF16`, `F16`, `F32`, …) or mmap-borrowed `RawBlocks` (for `IQ4_NL`, `IQ4_XS`, …) directly on CPU, with zero heap copy and zero GPU upload.
  - Also capture an optional `Arc<dyn MmapPrefetch>` handle for the table's mapped byte range (reusing `mmap_tensor::MmapPrefetch`, identical to `quantized_deepseek4::Engram`).
  - Load optional `scale: Option<f32>` from `per_layer_token_embd.scale` (scalar f32, default `None`).
- In `Ple::forward`:
  - Build the `u32` row indices tensor on `Device::Cpu`: `let rows = Tensor::new(self.hash.rows(history, t), &Device::Cpu)?;`
  - Gather on CPU: `let mut emb = self.table.forward(&rows)?;` (`[t * n_heads, ple_dim]` f32).
  - If `let Some(s) = self.scale`, multiply `emb = (emb * s as f64)?;`.
  - Reshape to `(b, t, n_heads * ple_dim)` and transfer to `dev` (`if !dev.is_cpu() { emb = emb.to_device(dev)?; }`).
  - Run `self.key`, `self.value`, `grouped_rms`, `keyed_gate`, and the dilated conv on `dev` as before.
- Wire `engram_tier: crate::placement::EngramTier` into `quantized_qwen::ModelWeights` loading (threaded from `QuantizedModel::from_gguf_mmap_placed_with_ssd`):
  - Resolve `EngramResidency` using `crate::placement::resolve_engram_residency` (shared with `deepseek41`).
  - If `PromoteToRam`, call `prefetch.prefetch()` at load time; if `ResolveFromMmap`, leave demand-paged from disk.
  - Expose `engram_residency(&self) -> Option<EngramResidencyReport>` on `quantized_qwen::ModelWeights` (reusing `EngramResidencyReport`, moving the struct to `crate::placement` or `crate::ngram` so `deepseek4` and `qwen` share one definition without duplication!).

#### Raw-Dtype `token_embd.weight` on Accelerators (`src/token_embedding.rs`, `src/quantized_qwen.rs`, `src/engine.rs`)
- In Unsloth's `UD-Q4_K_XL` (and lower quants), `token_embd.weight` (`248,320 × 2048`) has GGUF dtype `20` (`IQ4_NL`).
- When `rd.raw_dtype("token_embd.weight").is_some()` and `!device.is_cpu()`:
  - Load `token_embd.weight` on `Device::Cpu` via `rd.qtensor_on_cpu("token_embd.weight")?` (borrowing `RawBlocks<BlockIq4Nl>` directly from mmap, ~280 MB mapped, 0 B VRAM!).
  - Add a `HostQuantized { table: Arc<QTensor>, target: Device }` variant (or `target: Device` field on `TokenEmbedding::Quantized`) in `src/token_embedding.rs`:
    - `TokenEmbedding::forward(&self, ids: &Tensor)` moves small `ids` to CPU if needed, gathers rows via `table.embedding(&ids_cpu)?.to_dtype(DType::F32)?`, and transfers `[..., hidden]` back to `target` (8 KB per decode token!).
    - Note: only when `ids` is already on CPU or a tiny `[1, t]` token-id tensor; in `native_session.rs::mtp_draft`, `ids` is a 1-element `u32` tensor so moving 4 bytes to CPU + 8 KB back is negligible compared to saving 2.0 GB of F32 VRAM!
  - Update `engine.rs` residency estimation so a raw-dtype `token_embd` on an accelerator is counted as `Residency::Host` (0 VRAM) rather than F32 VRAM.
  - Note: if `output.weight` is tied to `token_embd.weight` (not the case on Qwen4-35B-A3B where `tie_word_embeddings = false` and `output.weight` is `Q6_K`), `output` still loads through `rd.qmatmul("token_embd.weight")` on `device` as before.

#### Raw-Dtype Routed Experts & Zero-Copy Metal Decoupling (builder call) (`src/quantized_qwen.rs`, `src/engine.rs`)
- Inspection of real Unsloth `Qwen4-35B-A3B` quants shows that `UD-IQ4_XS` and `UD-Q3_K_XL` (popular on 24–36 GB M5 Pro and 16 GB VRAM Kleya) store routed experts (`ffn_*_exps.weight`) in raw dtypes `IQ4_XS` (23) and `IQ3_S` (21).
- Wire `crate::moe::split_raw_experts` into `quantized_qwen::split_experts` (matching `quantized_deepseek2` and `quantized_nemotron`) when `rd.raw_dtype(name).is_some()`, borrowing raw expert blocks from the owning shard's mmap on CPU.
- In `engine.rs` auto-placement (`experts_host_only` / `ExpertPlacement::Auto`), inspect routed-expert dtypes via `raw` header: if any routed expert tensor uses a non-candle raw dtype, force `ExpertPlacement::Host` on accelerators (since `split_raw_experts` runs on CPU).
- In `quantized_qwen.rs`, decouple `ZcContext` creation for dense weights from `!expert_device.is_cpu()` — create `ZcContext` on Metal whenever `device` is Metal and an mmap exists, using it for dense `Reader::qmatmul` weights even when `expert_device` is CPU (`split_experts` already gates its `ZcWeight::expert` branch on `!host_experts`), so M5 Pro keeps zero-copy Metal on dense weights with host-resident experts.

---

### 5.3 Qwen4 Chat Template, Reasoning Effort, Tool Calls, and Tokenizer Discovery

#### `{% generation %}` Tag Support & Jinja Feature Audit (`src/template.rs`)
- Verbatim template source: `models/templates/Qwen4-35B-A3B.jinja` from upstream `ggml-org/llama.cpp` (PR #33626, matching `Qwen/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja`), which will be checked into `tests/fixtures/chat_templates/Qwen4-35B-A3B.jinja`.
- Audit of every tag/filter/test/method in `Qwen4-35B-A3B.jinja`:
  - Tags: `if`/`elif`/`else`/`endif`, `for`/`endfor`, `macro`/`endmacro`, `set`, plus HuggingFace's **`generation` / `endgeneration`** (the only non-standard tag).
  - Filters: `default`, `items`, `sort(attribute='position')`, `string`, `tojson`, `trim` — all already supported by `minijinja` and `src/template.rs`.
  - Tests/methods/functions: `is iterable`, `is mapping`, `is none`, `is boolean`, `is string`, `.get(...)`, `namespace(...)`, `raise_exception(...)` — all already supported.
- Add a clean template preprocessor in `ChatTemplate::new` (or before `env.add_template`) that rewrites `{%-? generation -?%}` → `{%-? if true -?%}` and `{%-? endgeneration -?%}` → `{%-? endif -?%}` outside Jinja comments/strings, preserving exact Jinja `-` whitespace-trim semantics automatically.

#### `reasoning_effort` Compatibility with `Qwen4-35B-A3B.jinja` (builder call) (`src/template.rs`, `src/types.rs`, `src/engine.rs`)
- `Qwen4-35B-A3B.jinja` validates:
  - `reasoning_effort` must be `none` or one of `('xhigh', 'high', 'low', 'off')`; anything else calls `raise_exception(...)`.
  - `enable_thinking=false` with any non-`none`, non-`'off'` `reasoning_effort` calls `raise_exception(...)`.
- **API contract decision (builder call)**: Preserve `pub fn reasoning_template_kwargs` (`src/types.rs`) and all its existing tests/callers unchanged. To avoid losing `Xhigh`/`Max`/`None` fidelity before template inspection:
  - Add an optional `reasoning: Option<RenderReasoning>` (carrying raw `effort: Option<ReasoningEffort>` and `enabled: Option<bool>`, populated by `Engine` alongside explicit `chat_template_kwargs`) to `RenderOptions` in `src/template.rs`.
  - Detect Qwen4's 4-level effort vocabulary from `self.source` (checking `'off'` and `'xhigh'` in `reasoning_effort` checks).
  - For Qwen4-vocabulary templates:
    - When `RenderOptions::reasoning` is present (and the caller did not explicitly override `reasoning_effort` in `chat_template_kwargs`): map `None` → `"off"`, `Minimal | Low` → `"low"`, `Medium | High` → `"high"`, `Xhigh | Max` → `"xhigh"`; and when `enabled == Some(false)` with no explicit effort, emit `reasoning_effort = "off"`.
    - Also normalize direct `render_with_vars` callers that pass pre-built `reasoning_template_kwargs` (where `enable_thinking == false` paired with `reasoning_effort == "low"` or `"medium"`): normalize `enable_thinking == false` + `"low"` → `"off"` and `"medium"` → `"high"` so direct callers do not hit `raise_exception`.
  - For non-Qwen4 templates (`gpt-oss`, `Qwen3`, `DeepSeek-V3.1`, `Seed-OSS`), existing behavior is 100% unchanged.

#### Compact `<think>...</think>` Reasoning & Tool Calls (`src/reasoning.rs`, `src/tools/`)
- Verify `ReasoningFormat::detect` detects `<think>` / `</think>` on `Qwen4-35B-A3B.jinja`.
- Verify `ReasoningFormat::prompt_opens_reasoning`:
  - Effort on (`low`/`high`/`xhigh`): prompt ends with `<|im_start|>assistant\n<think>` → `prompt_opens_reasoning` returns `true` → splitter starts in `State::Reasoning`, splits at `</think>` with **no required leading/trailing newlines** (e.g., `I'm\nthinking</think>Hello, world!`).
  - Effort off (`off`): prompt ends with `<|im_start|>assistant\n<think></think>` → last `</think>` is after `<think>` → `prompt_opens_reasoning` returns `false` → splitter treats output directly as answer content.
- Verify `ToolCallFormat::from_template` detects `ToolCallFormat::Generic` (which parses `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>`), and verify `<|im_start|>tool\n` tool-result turns render and round-trip cleanly (including `tool_call_id` sorting in `Qwen4-35B-A3B.jinja`).

#### Tokenizer Discovery (`src/engine.rs`)
- In `Engine::with_options`: if `model_dir.join("tokenizer.json")` does not exist, check `model_dir.join("tokenizer-compat").join("tokenizer.json")` before failing, and update the error message to mention both paths.
- Verify `tokenizers` crate loads `Qwen/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json` (which has `model.ignore_merges = true`) accurately.

---

### 5.4 Qwen4 Built-in MTP Speculative Decoding (`blk.40` / `nextn.*`)

Matching `llama.cpp`'s `src/models/qwen4exp.cpp::graph_mtp` (including PRs #29761, #33702, #33778):

#### Config and Loading (`src/quantized_qwen.rs`, `src/quantized_qwen/qwen4exp.rs`)
1. **Per-layer arrays include MTP**:
   - `QsaConfig::from_meta(&m, block_count)` reads `block_count` (`n_layer + n_nextn`) entries of `attention.compress_ratios`, so `blk.{n_layer}` (`blk.40`) gets its `compress_ratio` (`4`) and loads its QSA indexer (`indexer.q_proj`, `indexer.k_proj`, `indexer.q_norm`, `indexer.k_norm`).
   - `recurrent` is already `false` for `layer_idx >= n_layer` (confirming `load_layer` builds `Mixer::Attention` with QSA for `blk.{n_layer}`).
2. **Hyper-connection MTP representation**:
   - Remove the `cfg.hyper.is_some()` bail in `Mtp::load`.
   - Extend `Mtp`:
     ```rust
     enum MtpHeadNorm {
         Rms(Option<RmsNorm>), // standard models: nextn.shared_head_norm or fallback to trunk norm
         Hyper(HyperMix),      // qwen4exp: blk.{n_layer}.nextn.hc_head_{norm,down,up}
     }
     struct Mtp {
         enorm: RmsNorm,       // [n_embd]
         hnorm: RmsNorm,       // [n_embd] (standard) or [hc * n_embd] (qwen4exp)
         eh_proj: Linear,      // [n_embd, 2 * n_embd]
         layer: Layer,         // blk.{n_layer} (HyperMix + QSA Attention + MoE for qwen4exp)
         head_norm: MtpHeadNorm,
         streams: usize,       // 1 (standard) or hc (qwen4exp)
     }
     ```
   - For `cfg.hyper == Some(hc)`:
     - Load `enorm` (`{p}.nextn.enorm.weight`, `[n_embd]`), `hnorm` (`{p}.nextn.hnorm.weight`, `[hc * n_embd]`), `eh_proj` (`{p}.nextn.eh_proj.weight`, `[n_embd, 2 * n_embd]`).
     - Load `head_norm = MtpHeadNorm::Hyper(HyperMix::load(rd, &format!("{p}.nextn.hc_head"), hc, n_embd, cfg.rms_eps)?)`.
     - Load `layer = load_layer(rd, cfg, cfg.n_layer, n_embd, rope)?` (which loads `blk.{n_layer}.hc_attn_*`, `hc_ffn_*`, QSA full attention, and MoE/dense FFN; `ple` is `None` because `pc.layer < cfg.n_layer`).

#### MTP Forward Math (`qwen4exp`)
Given `emb: [b, t, n_embd]` (token embeddings) and `seeds: [b, t, hc * n_embd]` (un-normed `hc`-wide trunk or prior-MTP residual):
1. `h_norm = self.hnorm.forward(seeds)?.reshape((b, t, hc, n_embd))?` — **one RMS norm over the full `hc * n_embd` dimension**, then reshaped into `hc` streams (matching llama.cpp #33778!).
2. `e_norm = self.enorm.forward(emb)?.unsqueeze(2)?.broadcast_as((b, t, hc, n_embd))?`
3. `eh_in = Tensor::cat(&[&e_norm, &h_norm], 3)?.reshape((b, t * hc, 2 * n_embd))?`
4. `res_hc = self.eh_proj.forward(&eh_in)?.reshape((b, t, hc * n_embd))?` (single matmul over all `t * hc` rows, matching llama.cpp #33702!).
5. `(res_hc, _routed) = self.layer.forward(state, &res_hc, input, None)?` (runs HyperMix + QSA full attention + HyperMix + MoE/dense FFN, updating `state.kv` and `state.index`).
6. Return `res_hc` (`[b, t, hc * n_embd]`) as the **next chained seed**; to obtain **draft logits**, collapse `res_hc` through `MtpHeadNorm::Hyper(hc_head).mix(&res_hc)?.0` (`[b, t, n_embd]`) and project through the trunk's `self.output`.

#### `LayerStack` & `native_session.rs` Integration
- Cleanly separate **MTP seed** from **trunk head input** in `LayerStack` (`src/native_session.rs`):
  - Add `fn mtp_seed(&self, raw_hidden: &Tensor, normed_hidden: &Tensor) -> Tensor` (default: `normed_hidden.clone()`; `quantized_qwen` overrides to return `raw_hidden.clone()` when `self.streams > 1`).
  - Add `fn mtp_seed_dim(&self) -> Result<usize>` (default: `self.tok_embeddings().hidden()`; `quantized_qwen` returns `self.streams * hidden`).
  - Add `fn mtp_logits(&self, mtp_out: &Tensor) -> Result<Tensor>` (default: `self.head_logits(mtp_out)`; `quantized_qwen` applies `MtpHeadNorm::Hyper` collapse when `self.streams > 1`, then `self.output.forward(...)`).
  - Update `run_mtp` in `native_session.rs`:
    - Receives both `raw_hidden` (trunk output before `head_norm`) and `normed` (or computes `seed_rows = w.mtp_seed(raw_hidden, normed)`).
    - Position-0 fallback seed uses `Tensor::zeros((1, 1, w.mtp_seed_dim()?), DType::F32, w.device())?`.
    - Stores `m.seed = Some(seed_rows.narrow(1, n - 1, 1)?.copy()?)` and `m.verify_rows = verify.then(|| (offset, seed_rows.clone()))`.
  - Update `mtp_draft` in `native_session.rs`:
    - Uses `w.mtp_logits(&out)` for greedy argmax, and passes `out` directly as `seed` for the next chained draft step.
    - Uses `w.mtp_seed_dim()?` for the `seed == None` zero tensor.
    - Rolls back `m.state` to `pos` after drafting via `W::truncate_state(&mut m.state, pos)?`.
- **QSA cache truncation on MTP rollback (`src/quantized_qwen/qwen4exp.rs`, `src/quantized_qwen.rs`)**:
  - Add `QsaCache::truncate(&mut self, keep: usize) -> Result<()>`:
    - If `keep == 0`, `*self = QsaCache::default()`.
    - Otherwise narrow `keys` to `min(keys.dim(0), keep)` and cut `pooled` to `min(pooled_to, keep) / r` blocks with `pooled_to = new_blocks * r` (exact same invariant as `QsaCache::fork`).
  - Call `state.index.truncate(keep)?` inside `Weights::truncate_state`.
  - Note: `can_truncate()` for the trunk remains `false` on `qwen4exp` (because trunk layers have DeltaNet + PLE), while `truncate_state` is specifically called on the MTP layer (`MtpState::truncate` / `mtp_draft`), which is a pure full-attention QSA layer whose KV + QSA cache truncates cleanly and exactly!
  - Verify `MtpState::snapshot` / `fork_state` already forks both `state.kv` and `state.index` (`QsaCache::fork`), so prefix caching works seamlessly with Qwen4 MTP enabled.

---

## 6. What's Left to the Builder

- Exact struct/module decomposition for multi-shard `TensorSource` vs `GgufHeader` (so long as single-file callers, `zero_copy_metal`, `hot_pinning`, and `GgufFacts` stay clean and duplication-free).
- Exact helper design for stripping/rewriting `{% generation %}` tags in `src/template.rs`.
- Structuring the tiny `qwen4exp` GGUF fixture extensions in `tests/common/mod.rs` (merged tensors, split 2-part fixture, `--ple` sidecar fixture, `IQ4_NL` PLE/`token_embd` fixture, and `qwen4exp` MTP fixture + float64 NumPy reference generator).
- Exact error message wording for missing shards / mismatched `--ple` files.

---

## 7. Verification Plan

1. **Unit & Parity Tests (`cargo test`)**:
   - **Merged vs unmerged parity**: tiny `qwen4exp` fixture with merged tensors (`hc_attn_down_inject`, `hc_ffn_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`, plus fused full-attention `attn_qkv`) matches `tests/data/qwen4exp_reference_logits.txt` to `< 1e-6`.
   - **Dense `qwen4exp`**: tiny dense (`n_expert = 0`) `qwen4exp` loads and matches prefill vs incremental decode.
   - **Split-GGUF & `--ple`**:
     - 2-part split GGUF (shard 1 = weights, shard 2 = `per_layer_token_embd.weight` in `IQ4_NL` and `Q8_0`) matches single-file logits identically.
     - `--ple` sidecar swaps/overrides `per_layer_token_embd.weight` (both with shard 2 present and with shard 2 omitted on disk).
     - Missing non-PLE shard, overlapping spans, duplicate tensors across shards, and mismatched `split.count` all fail cleanly with descriptive errors.
     - `per_layer_token_embd.scale` multiplies gathered PLE rows accurately.
   - **Host PLE & raw-dtype `token_embd` residency**:
     - `device_weight_bytes` / `residency` reports `per_layer_token_embd` as `Host` (0 GPU bytes), merged stems as `Quantized`, and raw-dtype `token_embd` as `Host` on accelerators.
     - `engram_residency()` reports mapped PLE bytes and tier (`disk`/`ram`) on `qwen4exp`.
     - `TokenEmbedding` host-backed gather produces bit-identical rows to CPU gather on `IQ4_NL`.
   - **Chat template, reasoning, tools, tokenizer**:
     - Add verbatim `tests/fixtures/chat_templates/Qwen4-35B-A3B.jinja`.
     - Test rendering with `reasoning_effort` = `off` / `low` / `medium` / `high` / `xhigh` and `enable_thinking` = `true` / `false`, multi-turn tools (`<|im_start|>tool\n`), `tool_call_id` sorting, and `preserve_thinking`.
     - Test compact `<think>...</think>` reasoning split + `qwen3_coder` tool parsing (streaming and complete).
     - Test `tokenizer-compat/tokenizer.json` fallback discovery.
   - **`qwen4exp` MTP parity & lifecycle**:
     - Independent float64 NumPy reference of `llama.cpp`'s `graph_mtp` (covering `hnorm` over `hc*n_embd`, `enorm`, `eh_proj`, QSA sparse selection active on MTP layer, hyper-connections, MoE, `nextn.hc_head_*` logits, and 2+ chained draft steps).
     - Add `"qwen4exp"` to `tests/mtp_tests.rs` (`mtp_block_follows_the_trunk_however_it_is_fed`, `mtp_block_rolls_back_with_a_verification_pass`, `mtp_block_state_travels_with_a_snapshot`, `mtp_leaves_the_trunk_output_unchanged`), specifically exercising QSA sparse selection active (`len > top_k + r - 1`) on the MTP layer during drafting and rollback!
2. **Accelerator & Real-Model Checks (post-implementation)**:
   - Run `cargo test` for CPU + available accelerator feature gates (`cuda` / `vulkan` / `metal` where available).
   - Smoke-test against real `Qwen4-35B-A3B` GGUFs on Kleya (RTX 5060 Ti CUDA / Arc B50 Vulkan) and MacBook Pro M5 Pro (Metal) if accessible, verifying coherent output, VRAM footprint, `--ple` swap, and `--mtp` acceptance rate.
