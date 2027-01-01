//! Core LLM inference engine for Joshua.
//!
//! The engine loads a GGUF model file and tokenises input using a
//! `tokenizer.json` file placed alongside the model.  Both the GGUF weights
//! and the tokenizer are loaded entirely in pure Rust — no C or C++ runtime
//! is required.
//!
//! # Memory mapping
//!
//! The GGUF file is memory-mapped (`mmap`) once when the engine is created,
//! exactly like llama.cpp's default loading strategy.  Weight data lives in
//! the OS page cache, so it is shared between engine clones and across
//! requests and never copied through a `read()` syscall path.
//!
//! How much of the model is resident up front is a choice:
//!
//! * [`EngineOptions::prefetch_whole_model`] issues a best-effort
//!   `MADV_WILLNEED` over the whole mapping at load. The kernel may warm
//!   only part of it, so normal readahead stays enabled. This is the CLI
//!   default whenever the model file fits in RAM.
//! * Without it, nothing is read until inference touches a weight: pages
//!   fault in on first use and the kernel evicts them under memory pressure
//!   like any clean file-backed page.  The mapping is never hinted
//!   `MADV_SEQUENTIAL` — that would mean "free after use" and evict weight
//!   pages right after each token, which is the opposite of what an engine
//!   that re-reads every weight on every token wants.
//!
//! The page size is selectable via [`EngineOptions::huge_pages`]: the default
//! keeps this file-backed mapping on normal pages; [`HugePages::Transparent`]
//! adds a `MADV_HUGEPAGE` hint (2 MiB pages where the kernel can manage it —
//! the CLI default on Linux) while preserving the shared page cache; and
//! [`HugePages::Explicit`] copies the weights into an anonymous `MAP_HUGETLB`
//! mapping of a chosen size (2 MiB / 1 GiB) for guaranteed huge pages at the
//! cost of private RAM.  File-backed huge pages are Linux-only: macOS maps
//! files on its 16 KiB base pages and has no file-backed superpage API.
//!
//! For a sparse mixture-of-experts model far larger than RAM, the access
//! pattern is bimodal and neither of the two whole-mapping strategies above is
//! right: the dense weights are touched on every token, while routed experts
//! are touched sparsely.  [`EngineOptions::pin_hot_weights`] prefetches
//! the dense ranges (`MADV_WILLNEED`) at load and advises `MADV_RANDOM` on the
//! expert ranges so they page in on demand without evicting the hot set;
//! [`EngineOptions::mlock_hot_weights`] additionally locks the dense ranges
//! into RAM for a hard residency guarantee.  The CLI turns this on by default
//! when the model file is larger than RAM.
//!
//! Because that mapping is the whole loading strategy, the file is checked
//! before it is mapped: a model that is really a gzip/zstd/… stream, or one
//! the filesystem stores compressed, cannot be paged in usefully (see
//! [`crate::compression`]).  It is reported as a warning by default and as a
//! load error when the caller asked for mapping explicitly via
//! [`EngineOptions::mmap`].
//!
//! # KV-cache sharing
//!
//! Finished requests park their model instance — including its populated KV
//! cache — in a small pool.  A follow-up request whose prompt extends a
//! parked instance's token history (the normal multi-turn chat pattern)
//! reuses it and prefills only the new suffix, skipping recomputation of the
//! shared prefix entirely.  Unrelated prompts reuse a pooled instance with a
//! cleared cache where the architecture supports it, or build a fresh
//! instance from the mapping (no disk I/O after first load).  Requests never
//! observe each other's cache contents: an instance is owned by exactly one
//! request at a time, and reuse requires an exact token-prefix match.
//!
//! The engine auto-detects the model architecture from the GGUF
//! `general.architecture` metadata and dispatches to the correct candle
//! quantized loader.  Supported architectures:
//!
//! | `general.architecture` | Model family
//! |------------------------|-------------
//! | `llama`                | Llama 1/2/3, Mistral, Mixtral, TinyLlama, SmolLM, Yi, …
//! | `gemma` / `gemma2` / `gemma3` / `gemma-embedding` | Gemma 1/2/3
//! | `chatglm` / `glm4` / `glm4moe` | ChatGLM2/3, GLM-4, GLM-4.5 – 4.7
//! | `glm-dsa` / `glm5next` | GLM-5 / 5.1 / 5.2, GLM-5.3-Flash
//! | `kimi-linear` / `kimi-k3` | Kimi-Linear, Kimi K3
//! | `lfm2`                 | LFM2
//! | `phi2`                 | Phi-1, Phi-1.5, Phi-2
//! | `phi3`                 | Phi-3 / Phi-3.5
//! | `qwen2`                | Qwen1.5 / Qwen2 / Qwen2.5
//! | `qwen3`                | Qwen3
//! | `qwen3moe`             | Qwen3 MoE
//!
//! Any other architecture in llama.cpp's registry is recognised by name and
//! rejected with an error explaining that no pure-Rust loader exists yet.
//!
//! # Model directory layout
//!
//! ```text
//! my-model/
//! ├── model.gguf          ← quantised weights (any GGUF-compatible architecture)
//! └── tokenizer.json      ← HuggingFace tokenizer (download from the model card)
//! ```
//!
//! You can also point directly at a `.gguf` file; `tokenizer.json` is then
//! looked up in the same directory.

use std::fs::File;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use llguidance::Matcher;
use memmap2::Mmap;
use rand::rngs::StdRng;
use rand::{thread_rng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::embedding::EmbeddingModel;
use crate::model::{Architecture, ModelSnapshot, QuantizedModel};
use crate::npu::{NpuBackend, NpuSession};
use crate::constraints::{ConstraintEngine, SimpleVob};
use crate::speculative::{
    next_draft_len, DraftPlanner, NgramDrafter, SpeculationGate, SpeculativeConfig, SpeculativeStats,
    TokenDistRef, Verdict,
};
pub use crate::placement::{DensePlacement, EngramTier, ExpertPlacement, SsdExpertCache, VramExpertCache};
use crate::template::ChatTemplate;

use crate::error::{JoshuaError, Result};
use crate::types::{
    ChatMessage, GenerationOptions, PromptTokensDetails, Timings, TokenRef, Tool, UsageInfo,
};

mod admission;
mod cache_plan;
pub(crate) mod device;
pub mod external_draft;
mod footprint;
mod metadata;
mod mmap;

pub use admission::DEFAULT_ADMISSION_QUEUE_DEPTH;
use admission::{AdmissionGate, InFlightGuard, LOW_MEM_FLOOR};
use cache_plan::{
    expert_cache_diagnostics_json, log_primary_cache_plan, resolve_secondary_cache_plan,
    resolve_vram_cache_placement, VramCachePlacementInput, AUTO_EXPERT_HEADROOM,
    DEVICE_KV_RESERVE_BYTES,
};
use device::{
    backend_matches_device, resolve_device, resolve_overflow_device, same_physical_device,
};
pub use device::{ComputeBackend, DeviceSelector};
use footprint::has_raw_routed_experts;
pub(crate) use footprint::{base_page_size, device_weight_bytes};
#[allow(unused_imports)]
pub(crate) use footprint::DeviceFootprint;
use metadata::{
    detect_reasoning, extract_chat_template, extract_eos_ids, has_media, mark_message_media,
    resolve_message_media, sanitize_model_name, token_str_from_metadata, tool_call_format,
};
pub(crate) use metadata::read_gguf_header;
use mmap::{
    apply_hot_weight_pinning_shards, find_model_in_dir_excluding, map_and_validate_extra_shard,
    map_model, resolve_tokenizer_path,
};
pub(crate) use mmap::default_hugepage_bytes;
pub use mmap::{
    find_gguf_in_dir, find_gguf_in_dir_excluding, find_model_in_dir, is_sllm_path,
    read_huge_pools, select_huge_page, thp_eligible_for, HugePages, HugePool, MlockMode, MmapMode,
    PageSize,
};

/// The system prompt a Qwen3-Reranker is trained to judge relevance under.
const RERANK_JUDGE: &str = "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".";

/// Qwen3-Reranker's default instruction, for a request that gives none.
pub const RERANK_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";


/// Construction options for [`Engine`].
///
/// Use [`Engine::with_options`] for full control; [`Engine::new`] and
/// [`Engine::with_n_ctx`] are convenience wrappers over the defaults.
#[derive(Debug, Clone, Default)]
pub struct EngineOptions {
    /// Context-window size in tokens (0 selects [`DEFAULT_N_CTX`]).
    pub n_ctx: u32,
    /// Compute backend to run inference on.  See [`ComputeBackend`].
    pub backend: ComputeBackend,
    /// Physical-memory backing strategy for the model mapping.
    pub huge_pages: HugePages,
    /// Optimise the mapping for models far larger than RAM.
    ///
    /// For a sparse mixture-of-experts model that does not fit in RAM, a
    /// given token touches a handful of experts and whole-file readahead
    /// drags in hundreds of megabytes that are immediately evicted.  Setting
    /// this advises `MADV_RANDOM` on the whole mapping, so pages fault in
    /// only as weights are genuinely touched and clean pages stay evictable.
    ///
    /// Without it the mapping gets no blanket hint at all (the kernel's
    /// default readahead and normal page-cache retention apply), which is
    /// right for models that fit in RAM — see
    /// [`EngineOptions::prefetch_whole_model`] for warming those in at load.
    /// This does not conflict with `prefetch_whole_model`: the explicit
    /// whole-file prefetch wins and the random hint is skipped.
    ///
    /// Only meaningful for architectures whose loaders borrow from the mapping
    /// (see [`crate::mmap_tensor`]); the readahead hint never affects
    /// correctness.
    ///
    /// This does conflict with [`HugePages::Explicit`], which copies the whole
    /// model into an anonymous huge-page region up front — the opposite of
    /// paging in on demand, and impossible for a model larger than RAM.  When
    /// both are requested this one wins and the huge-page request is ignored
    /// with a warning; [`HugePages::Transparent`] has no such conflict, since
    /// it keeps the mapping file-backed.
    pub lazy_weights: bool,
    /// Whether memory mapping was explicitly requested.
    ///
    /// The mapping itself is unconditional either way; setting this to
    /// [`MmapMode::Required`] turns "this file cannot usefully be mapped" from
    /// a warning into a load error.
    pub mmap: MmapMode,
    /// Prefetch the whole model file into the OS page cache at load.
    ///
    /// Issues a best-effort `MADV_WILLNEED` over the entire mapping right
    /// after it is created. The OS can limit the amount it reads ahead or
    /// evict clean pages under memory pressure. Engine clones share the
    /// same cached pages.
    ///
    /// Right for models whose file fits comfortably in RAM; wasteful for
    /// models far larger than RAM, where the whole file could never be
    /// resident and the eager read only thrashes the cache (use
    /// [`EngineOptions::pin_hot_weights`] there instead — the CLI auto-picks
    /// between the two from the model size vs RAM).
    ///
    /// Redundant for [`HugePages::Explicit`], which copies the whole model
    /// into anonymous RAM up front; the request is then ignored with a
    /// warning.  On non-Unix platforms there is no `madvise` and the request
    /// is a no-op.
    pub prefetch_whole_model: bool,
    /// Prefetch the always-touched weights at load and advise random access
    /// on routed-expert weights.
    ///
    /// A mixture-of-experts model far larger than RAM has two very different
    /// access patterns.  A small "dense" set — embeddings, norms, attention,
    /// routers, shared experts, indexer/compressor, output — is touched on
    /// every token, while the routed experts are touched sparsely (a token
    /// routes through a handful of the 256 per layer).  Plain mmap leaves both
    /// to the page cache: the dense set faults in on first use, and the
    /// experts fault in per touch (the per-range `MADV_RANDOM` advice here
    /// stops whole-file readahead from dragging them in wholesale).
    ///
    /// With this set, the dense ranges are prefetched (`MADV_WILLNEED`) so the
    /// per-token working set is resident before the first request, and the
    /// expert ranges get `MADV_RANDOM` so sparse access does not evict it.  The
    /// blanket hint is skipped in favour of these per-range hints.  The
    /// prefetch is best-effort (the kernel decides); combine with
    /// [`EngineOptions::mlock_hot_weights`] for a hard guarantee.
    ///
    /// Meaningless for [`HugePages::Explicit`], which copies the whole model
    /// into anonymous RAM up front; the request is then ignored with a warning.
    pub pin_hot_weights: bool,
    /// Lock the always-touched weight ranges into RAM with `mlock(2)`.
    ///
    /// Same dense/expert split as [`EngineOptions::pin_hot_weights`]: the dense
    /// ranges are locked (which both faults them in and keeps them resident no
    /// matter what the page cache does), and expert ranges still get
    /// `MADV_RANDOM`.  Implies the pinning advice split even when
    /// `pin_hot_weights` is unset.
    ///
    /// Requires the process memlock limit to cover the dense set — a few GiB on
    /// typical MoE models.  The limit is checked against the hot-set size
    /// before any `mlock` call: [`MlockMode::On`] warns once and degrades to
    /// advisory pinning when it is too low, [`MlockMode::Required`] fails the
    /// load.  Raise it with `LimitMEMLOCK=infinity` (systemd) or
    /// `ulimit -l unlimited`; on a systemd **user** session the hard limit is
    /// inherited from the login session, so a unit's `LimitMEMLOCK` alone is
    /// silently capped — apply `sudo prlimit --pid <user manager> --memlock=-1:-1`
    /// for a live fix, or re-login.
    pub mlock_hot_weights: MlockMode,
    /// Optional byte cap on the mapped weight pages locked by
    /// `mlock_hot_weights`. This permits a resident subset when even the
    /// dense weights exceed RAM. Whole pages are selected in file order;
    /// routed experts and an untied input embedding are excluded. Leave
    /// room outside this budget for activations, KV state and disk staging.
    /// The cap is reduced when necessary to leave at least 3 GiB of detected
    /// available RAM at load; longer contexts can require more headroom.
    /// `None` preserves locking the full dense set; `Some(0)` locks nothing.
    pub mlock_weight_budget_bytes: Option<u64>,
    /// Keep the `N` most frequently routed experts resident (a
    /// routing-frequency LRU cache).
    ///
    /// Sparse MoE models far larger than RAM (DeepSeek-V2/V3/V4,
    /// Qwen3-MoE, …) demand-fault their routed-expert weights from the
    /// mapping on every token; routing is temporally local, so a small
    /// fraction of experts carries most of the traffic.  When this is
    /// non-zero, the engine records which experts each token routes through
    /// and, every [`crate::hot_experts::REFRESH_STEPS`] decode steps,
    /// re-selects the `N` most-used experts (recency as the tie-break)
    /// and issues a best-effort `MADV_WILLNEED` on their weight pages, so the
    /// hot set stays resident in the page cache instead of faulting from disk
    /// on every step.  Advisory: under memory pressure the kernel may still
    /// evict clean pages, so size the budget below the free RAM.
    ///
    /// `0` disables the cache.  Wired for the joshua-native MoE loaders
    /// (`deepseek2`, `deepseek4`, `qwen3moe`), which carry per-expert
    /// prefetch handles; other architectures — including Mixtral through the
    /// vendored candle `llama` loader — ignore the setting.
    pub pin_hot_experts: usize,
    /// Size the hot-expert cache automatically at load (phase 5 of the
    /// device expert cache design): the budget is computed from available
    /// memory, the model's per-expert bytes and the residency backend's
    /// capacity via [`crate::placement::expert_budget_for_memory`], instead
    /// of taking [`EngineOptions::pin_hot_experts`] verbatim.  `auto` sizing
    /// wins when set; `pin_hot_experts` remains the explicit override.
    pub expert_cache_auto: bool,
    /// Bounded VRAM expert cache over the host expert pool (#62): upload a
    /// subset of the routed experts onto the device and run them there,
    /// falling back to the host expert kernels for the rest.
    ///
    /// [`VramExpertCache::Auto`] (the default) sizes supported accelerator
    /// caches from the device memory left after dense weights and reserves.
    /// This also applies to host-placed experts. [`VramExpertCache::Bytes`]
    /// fixes the budget; [`VramExpertCache::Disabled`] opts out.
    pub device_expert_cache: VramExpertCache,
    /// Optional separate accelerator backend for the VRAM expert cache
    /// (`--expert-cache-device`, e.g., `--device sycl --expert-cache-device cuda`).
    /// `None` keeps the cache on `--device`.
    pub device_expert_cache_backend: Option<ComputeBackend>,
    /// Optional distinct secondary GPU hosting a Tier-2 overflow VRAM expert
    /// cache alongside Tier-1 (`--overflow-expert-cache-device`).
    pub overflow_expert_cache_backend: Option<DeviceSelector>,
    /// Byte budget policy for the Tier-2 overflow VRAM expert cache
    /// (`--overflow-vram-expert-cache`).
    pub overflow_expert_cache: VramExpertCache,
    /// Ordering between host RAM and the overflow GPU
    /// (`--overflow-tier-order`).
    pub overflow_tier_order: crate::placement::OverflowTierOrder,
    /// Tier-3 NVMe/SSD staging slab over the routed experts (`--ssd-expert-cache`):
    /// a bounded host-RAM slab that `pread(2)`-streams a hot subset of the
    /// routed experts off the SSD (see [`crate::residency::NvmeResidency`]).
    ///
    /// [`SsdExpertCache::Unset`] (the default) leaves the decision to the
    /// engine; [`SsdExpertCache::Auto`] (`--ssd-expert-cache auto`) sizes the
    /// slab from the host's available RAM at load, [`SsdExpertCache::Bytes(n)`]
    /// fixes the budget, and [`SsdExpertCache::Disabled`] (`--ssd-expert-cache 0`)
    /// is the explicit opt-out.
    pub ssd_expert_cache: SsdExpertCache,
    /// Opt-in cache-aware expert routing (`--cache-aware-routing`): on a
    /// near tie, route to an expert already in the VRAM expert cache.
    /// Changes outputs slightly; `None` (the default) keeps exact routing.
    /// Per engine: it applies to the models this engine loads, never to
    /// another engine's in the same process.  See [`crate::moe::cache_aware`].
    pub cache_aware_routing: Option<crate::moe::cache_aware::CacheAwareRouting>,
    /// Storage format of the attention KV cache (`--kv-cache-type`).
    /// [`crate::kv_compress::KvCacheType::F32`] (the default) leaves outputs
    /// unchanged; `F16` and `Q8` shrink CPU caches 2x / ~3.6x and change
    /// outputs slightly.  Applies to the qwen, deepseek2 and nemotron loaders'
    /// attention layers on the CPU; accelerator caches stay f32.  Per engine,
    /// like [`EngineOptions::cache_aware_routing`].  See [`crate::kv_compress`].
    pub kv_cache_type: crate::kv_compress::KvCacheType,
    /// Tokens per prefill chunk; `0` selects [`DEFAULT_PREFILL_CHUNK`].
    ///
    /// A prompt is prefilled in chunks of this many tokens.  The chunk bounds
    /// the per-layer transient workspace (attention scores, MoE dispatch
    /// buffers) and, for the MoE loaders, sets how many prompt rows each
    /// routed expert sees per matmul: a larger chunk batches more rows per
    /// expert (fewer, wider kernel launches on a device expert cache) at the
    /// cost of a larger per-layer workspace.  The joshua-native MoE loaders
    /// stream the prefill layer by layer, so each layer's weights are read
    /// once per prefill whatever the chunk; on the other architectures every
    /// chunk re-reads the whole model, so a larger chunk also means fewer
    /// passes over the weights.
    pub prefill_chunk: usize,
    /// Target wall time for one prefill chunk, in milliseconds; `0` (the
    /// default) keeps the fixed [`EngineOptions::prefill_chunk`] size.
    ///
    /// When set, architectures that prefill chunk by chunk (the ones without
    /// a layer-streaming path) measure each completed chunk and pick the next
    /// size from an online cost model, aiming for this budget.  Chunk sizes
    /// chosen from wall time can change floating-point results between runs
    /// for the same prompt and seed, so this is opt-in.  The configured
    /// `prefill_chunk` is the ceiling and the size used for the first probe.
    pub prefill_budget_ms: u64,
    /// How long a request may wait for a concurrency permit before returning
    /// the overloaded error, in milliseconds; `0` (the default) rejects
    /// immediately.
    ///
    /// A short wait smooths bursts instead of failing them, but a queue only
    /// delays the error when the engine is genuinely saturated: the wait is
    /// bounded per request and the concurrency cap still bounds memory.
    pub queue_timeout_ms: u64,
    /// How many requests may wait for a concurrency permit when
    /// [`EngineOptions::queue_timeout_ms`] is non-zero; `0` selects
    /// [`DEFAULT_ADMISSION_QUEUE_DEPTH`].
    ///
    /// The concurrency cap bounds inference memory, but every parked request
    /// occupies a server thread; a finite queue keeps a burst from exhausting
    /// the blocking pool.  A request that finds the queue full gets the same
    /// overloaded error as one that times out.
    pub admission_queue_depth: usize,
    /// Prefix checkpoints each session of a model with recurrent layers
    /// keeps (Qwen3-Next, Qwen3.5, `qwen4exp`, the KDA hybrids, and
    /// DeepSeek-V4/V4.1); `None` selects
    /// [`crate::native_session::DEFAULT_PREFIX_CHECKPOINTS`] and `Some(0)`
    /// turns them off.
    ///
    /// Such a model's running state cannot be cut back to an arbitrary
    /// prefix, so an edited conversation (an agent replacing its last
    /// message or an old tool result) used to re-read the whole prompt.
    /// Each checkpoint is a copy of every recurrent layer's state at the end
    /// of a prefill — a turn boundary — that the edit resumes from instead.
    /// Each costs one copy of that state per pooled session.
    pub prefix_checkpoints: Option<usize>,
    /// Host RAM the prefix cache may hold, in bytes; `None` sizes it from free
    /// RAM at start ([`auto_prefix_cache_bytes`]) and `Some(0)` turns it off.
    ///
    /// The cache keeps detached copies of conversation state between
    /// requests (see [`crate::prefix_cache`]): the state at the end of each
    /// client's system prompt, so a new chat skips re-reading it, and the
    /// state of conversations evicted from the warm session pool, so they
    /// resume later.  Qwen-family and `deepseek2` models only.
    pub prefix_cache_bytes: Option<u64>,
    /// Shortest shared prompt head, in tokens, worth keeping as a prefix-cache
    /// root; `None` selects [`DEFAULT_PREFIX_CACHE_ROOT_MIN`].  Below it the
    /// head is cheaper to read again than its copy costs.
    pub prefix_cache_root_min: Option<usize>,
    /// Move an `<env>…</env>` block (working directory, today's date — what
    /// opencode writes near the start of its system prompt) out of the system
    /// message into the front of the first user message.  Off by default: it
    /// changes the prompt.  With it, a new folder or a new day leaves the
    /// system prompt, and so the prefix cache's root, unchanged; Strata
    /// measured opencode's first request going from 11.9 s to 1.1 s.
    pub env_to_user: bool,
    /// Where a sparse MoE model's routed experts live when inference runs on
    /// an accelerator: uploaded to the device, or kept in host RAM (borrowed
    /// from the mapping, run on the CPU expert kernels, activations hopping
    /// across per layer).  [`ExpertPlacement::Auto`] (the default) uploads
    /// them only when the whole model fits the device's free memory with
    /// headroom — probed with `cudaMemGetInfo` on CUDA, or taken from
    /// [`EngineOptions::device_memory_budget`] — and otherwise keeps them on
    /// the host, which is what runs a model larger than VRAM.  Ignored on the
    /// CPU device.  Wired for `qwen3moe` and `deepseek2`; `deepseek4` always
    /// keeps a mapped model's experts on the host.
    pub expert_placement: ExpertPlacement,
    /// Where the dense set (embeddings, norms, attention, routers, shared
    /// experts, output) lives on an accelerator: the device itself, or the CPU.
    /// [`DensePlacement::Auto`] (the default) keeps dense on the device —
    /// right for a real accelerator whose GEMM beats CPU-BLAS.  On a weak
    /// iGPU / software OpenCL backend the device GEMM can be ~50x *slower*
    /// than CPU-BLAS, so [`DensePlacement::Cpu`] keeps the dense set on the
    /// host (the routed-expert placement is unaffected).  Ignored on the CPU
    /// device.
    pub dense_placement: DensePlacement,
    /// Where the DeepSeek-V4.1 Engram / Qwen4 PLE n-gram tables are resident.
    /// A separate placement policy from the routed experts (see
    /// [`crate::placement::EngramTier`]): the tables are always resolved
    /// straight from the mmap mapping — never a Tier-1 VRAM slot or a Tier-2
    /// host hot-expert slot — and this only controls whether a working subset
    /// is additionally promoted to RAM (`--engram-tier ram` / ample RAM on
    /// `auto`) or pinned to disk (the default, `--engram-tier disk`).
    pub engram_tier: EngramTier,
    /// Optional path to a standalone PLE / engram GGUF sidecar (e.g.,
    /// `Qwen4-35B-A3B-engram-Q8_0.gguf_file`), overriding any
    /// `per_layer_token_embd.*` tensors from the primary or split GGUF files.
    pub ple_path: Option<PathBuf>,
    /// Bytes of accelerator memory the model may use, overriding the probe
    /// for the [`ExpertPlacement::Auto`] decision and the per-device session
    /// cap.  `None` uses the probe where one exists.  This is the knob for
    /// backends without a probe (Metal's unified memory, OpenCL) and for
    /// sharing a card with other processes.
    pub device_memory_budget: Option<u64>,
    /// Speculative token generation (draft-and-verify decoding).  `None`
    /// (the default) decodes one token per forward pass.
    ///
    /// With `Some(config)`, each decode step drafts up to
    /// [`SpeculativeConfig::max_draft`] tokens by prompt lookup (the
    /// continuation of the latest earlier occurrence of the context's
    /// trailing n-gram), scores them all in one forward pass and keeps the
    /// prefix the model agrees with, rolling the KV cache back past the
    /// first rejection.  Output is unchanged — token-identical under greedy
    /// decoding, identically distributed under sampling — while repetitive
    /// output (code edits, quoted context, tool-call arguments) needs far
    /// fewer weight sweeps.  See [`crate::speculative`].
    ///
    /// Applies to the architectures whose loaders can score every position
    /// and roll their KV cache back (`qwen3moe`, `deepseek2`, `deepseek4` —
    /// see [`crate::model::Architecture::supports_speculative_decoding`]);
    /// on the others — candle's stock loaders and the recurrent DeltaNet /
    /// KDA hybrids — the request warns at load and is ignored.
    pub speculative: Option<SpeculativeConfig>,
    /// MTP drafting: up to this many draft tokens per decode step from the
    /// model's own NextN / MTP block (the `blk.<n_layer>.nextn.*` tensors
    /// GLM-4.5+ and Qwen3.5/3.6 GGUFs carry), verified like prompt-lookup
    /// drafts, so output is unchanged.  `0` (the default) turns it off.  On a
    /// model with the block it replaces prompt lookup; elsewhere it is
    /// ignored with a warning.  Each forward pass also runs its rows through
    /// the block (one more layer) to keep the block's KV current.  The cost
    /// gate of [`Self::speculative`] (on unless that config turns it off)
    /// holds drafting off while it measures slower than plain decoding.
    pub mtp: usize,
    /// Cached-experts drafting: up to this many draft tokens per decode step
    /// from the model itself run with **only the routed experts it already
    /// holds in fast memory** (the VRAM expert cache, or on a host-only model
    /// the experts whose pages are in RAM), verified by the full model in one
    /// pass, so output is unchanged (CCAMoE-style self-speculation).  For MoE
    /// models larger than fast memory, where a full step waits on expert
    /// reads that a draft step skips.  `0` (the default) turns it off.
    /// Applies to the `qwen`-family, `deepseek2` and `deepseek4` loaders; a
    /// separate draft model or MTP takes its place.  The cost gate of
    /// [`Self::speculative`] (on unless that config turns it off) holds
    /// drafting off while it measures slower than plain decoding.
    pub cached_draft: usize,
    /// A separate draft model for speculative decoding: a small GGUF that
    /// shares this model's tokenizer proposes up to [`Self::draft_max`]
    /// tokens per step, which this model verifies in one forward pass.
    /// Output is token-identical to plain decoding: a sampled draft is kept
    /// only when it equals the target's own draw at that position, and a
    /// rejection emits that draw, so the draft model can change how many
    /// tokens are accepted but never which tokens are produced.  The draft
    /// must be an attention-only model one of Joshua's own loaders serves
    /// (qwen3,
    /// qwen3moe, glm4, deepseek2, …).  Takes the place of prompt lookup and
    /// MTP; the cost gate of [`Self::speculative`] (on unless that config
    /// turns it off) applies.  See [`crate::draft_model`].
    pub draft_model: Option<PathBuf>,
    /// Most draft-model tokens per step (`0`: the default,
    /// [`crate::draft_model::DEFAULT_DRAFT_MODEL_MAX`]).  The live length
    /// adapts between 1 and this bound from the acceptance observed.
    pub draft_max: usize,
    /// The server's sampling flags (see [`Engine::with_sampling_overrides`]).
    pub sampling: crate::sampling::SamplingOverrides,
    /// A chat template replacing the GGUF's (see
    /// [`Engine::with_chat_template`]).
    pub chat_template: Option<String>,
    /// Render a request's own [`GenerationOptions::chat_template`] (see
    /// [`Engine::with_trust_request_chat_template`]).
    pub trust_request_chat_template: bool,
    /// The tool-call format to parse model output with (the server's
    /// `--tool-call-parser`).  `None` detects it from the chat template and
    /// the architecture (see [`Engine::tool_call_format`]).
    pub tool_call_parser: Option<crate::tools::ToolCallFormat>,
    /// Skip the dense/expert placement throughput probe at load
    /// (`--skip-placement-bench`).  `None` leaves it to the legacy
    /// `JOSHUA_SKIP_PLACEMENT_BENCH` variable; a set value, `false`
    /// included, wins over it.  See [`crate::auto_placement::probe_enabled`].
    pub skip_placement_bench: Option<bool>,
}

impl EngineOptions {
    /// Skip the placement throughput probe at load.  See
    /// [`EngineOptions::skip_placement_bench`].
    pub fn skip_placement_bench(mut self, skip: bool) -> Self {
        self.skip_placement_bench = Some(skip);
        self
    }

    /// Set the server's sampling flags.  See
    /// [`Engine::with_sampling_overrides`].
    pub fn sampling(mut self, overrides: crate::sampling::SamplingOverrides) -> Self {
        self.sampling = overrides;
        self
    }

    /// Render chats with this Jinja template instead of the GGUF's.  See
    /// [`Engine::with_chat_template`].
    pub fn chat_template(mut self, source: Option<String>) -> Self {
        self.chat_template = source;
        self
    }

    /// Accept per-request chat templates.  See
    /// [`Engine::with_trust_request_chat_template`].
    pub fn trust_request_chat_template(mut self, trust: bool) -> Self {
        self.trust_request_chat_template = trust;
        self
    }

    /// Default options with an explicit context-window size.
    pub fn with_n_ctx(n_ctx: u32) -> Self {
        Self {
            n_ctx,
            ..Self::default()
        }
    }

    /// The context window an engine built from these options gets (see
    /// [`resolve_n_ctx`]).
    pub fn resolved_n_ctx(&self) -> u32 {
        resolve_n_ctx(self.n_ctx)
    }

    /// Select the compute backend.  See [`ComputeBackend`].
    pub fn backend(mut self, backend: ComputeBackend) -> Self {
        self.backend = backend;
        self
    }

    /// Select the huge-page strategy.
    pub fn huge_pages(mut self, huge_pages: HugePages) -> Self {
        self.huge_pages = huge_pages;
        self
    }

    /// Optimise the mapping for a model much larger than RAM.
    pub fn lazy_weights(mut self, lazy: bool) -> Self {
        self.lazy_weights = lazy;
        self
    }

    /// Ask for memory mapping explicitly, making an unmappable model file an
    /// error instead of a warning.
    pub fn mmap(mut self, mmap: MmapMode) -> Self {
        self.mmap = mmap;
        self
    }

    /// Prefetch the whole model into the OS page cache at load.  See
    /// [`EngineOptions::prefetch_whole_model`].
    pub fn prefetch_whole_model(mut self, prefetch: bool) -> Self {
        self.prefetch_whole_model = prefetch;
        self
    }

    /// Prefetch the always-touched weights at load and advise random access on
    /// routed experts.  See [`EngineOptions::pin_hot_weights`].
    pub fn pin_hot_weights(mut self, pin: bool) -> Self {
        self.pin_hot_weights = pin;
        self
    }

    /// Lock the always-touched weight ranges into RAM.  See
    /// [`EngineOptions::mlock_hot_weights`] and [`MlockMode`].
    pub fn mlock_hot_weights(mut self, mode: MlockMode) -> Self {
        self.mlock_hot_weights = mode;
        self
    }

    /// Cap the resident mapped weight subset in bytes. See
    /// [`EngineOptions::mlock_weight_budget_bytes`].
    pub fn mlock_weight_budget(mut self, bytes: Option<u64>) -> Self {
        self.mlock_weight_budget_bytes = bytes;
        self
    }

    /// Keep the `n` most frequently routed experts resident.  See
    /// [`EngineOptions::pin_hot_experts`].
    pub fn pin_hot_experts(mut self, n: usize) -> Self {
        self.pin_hot_experts = n;
        self
    }

    /// Size the hot-expert cache automatically at load.  See
    /// [`EngineOptions::expert_cache_auto`].
    pub fn expert_cache_auto(mut self, auto: bool) -> Self {
        self.expert_cache_auto = auto;
        self
    }

    /// Set the bounded VRAM expert-cache setting.  See
    /// [`EngineOptions::device_expert_cache`].
    pub fn vram_expert_cache(mut self, setting: VramExpertCache) -> Self {
        self.device_expert_cache = setting;
        self
    }

    /// Place the VRAM expert cache on a separate accelerator backend. See
    /// [`EngineOptions::device_expert_cache_backend`].
    pub fn vram_expert_cache_backend(mut self, backend: Option<ComputeBackend>) -> Self {
        self.device_expert_cache_backend = backend;
        self
    }

    /// Place a Tier-2 overflow VRAM expert cache on a distinct secondary GPU.
    /// See [`EngineOptions::overflow_expert_cache_backend`].
    pub fn overflow_expert_cache_backend(mut self, backend: Option<DeviceSelector>) -> Self {
        self.overflow_expert_cache_backend = backend;
        self
    }

    /// Set the Tier-2 overflow VRAM expert-cache budget setting.
    /// See [`EngineOptions::overflow_expert_cache`].
    pub fn overflow_expert_cache(mut self, setting: VramExpertCache) -> Self {
        self.overflow_expert_cache = setting;
        self
    }

    /// Set ordering between host RAM and the overflow GPU.
    /// See [`EngineOptions::overflow_tier_order`].
    pub fn overflow_tier_order(mut self, order: crate::placement::OverflowTierOrder) -> Self {
        self.overflow_tier_order = order;
        self
    }

    /// Set the cache-aware routing policy.  See
    /// [`EngineOptions::cache_aware_routing`].
    pub fn cache_aware_routing(mut self, setting: Option<crate::moe::cache_aware::CacheAwareRouting>) -> Self {
        self.cache_aware_routing = setting;
        self
    }

    /// Set the KV cache storage format.  See [`EngineOptions::kv_cache_type`].
    pub fn kv_cache_type(mut self, ty: crate::kv_compress::KvCacheType) -> Self {
        self.kv_cache_type = ty;
        self
    }

    /// Set the Tier-3 NVMe/SSD staging-slab setting.  See
    /// [`EngineOptions::ssd_expert_cache`].
    pub fn ssd_expert_cache(mut self, setting: SsdExpertCache) -> Self {
        self.ssd_expert_cache = setting;
        self
    }

    /// Set the tokens per prefill chunk (`0` = the default).  See
    /// [`EngineOptions::prefill_chunk`].
    pub fn prefill_chunk(mut self, tokens: usize) -> Self {
        self.prefill_chunk = tokens;
        self
    }
    /// Set the target wall time for one prefill chunk (`0` = fixed size).
    /// See [`EngineOptions::prefill_budget_ms`].
    pub fn prefill_budget_ms(mut self, millis: u64) -> Self {
        self.prefill_budget_ms = millis;
        self
    }

    /// Set how long a request may wait for a concurrency permit (`0` =
    /// reject immediately).  See [`EngineOptions::queue_timeout_ms`].
    pub fn queue_timeout_ms(mut self, millis: u64) -> Self {
        self.queue_timeout_ms = millis;
        self
    }

    /// Set the admission queue depth (`0` = the default).  See
    /// [`EngineOptions::admission_queue_depth`].
    pub fn admission_queue_depth(mut self, depth: usize) -> Self {
        self.admission_queue_depth = depth;
        self
    }

    /// Set how many prefix checkpoints a recurrent model's session keeps
    /// (`0` = off).  See [`EngineOptions::prefix_checkpoints`].
    pub fn prefix_checkpoints(mut self, n: usize) -> Self {
        self.prefix_checkpoints = Some(n);
        self
    }

    /// [`Self::prefix_checkpoints`] when `n` is set; `None` keeps the default.
    pub fn prefix_checkpoints_opt(mut self, n: Option<usize>) -> Self {
        self.prefix_checkpoints = n.or(self.prefix_checkpoints);
        self
    }

    /// Set the prefix cache's byte budget (`0` = off).  See
    /// [`EngineOptions::prefix_cache_bytes`].
    pub fn prefix_cache_bytes(mut self, bytes: u64) -> Self {
        self.prefix_cache_bytes = Some(bytes);
        self
    }

    /// Set the shortest prompt head kept as a prefix-cache root.  See
    /// [`EngineOptions::prefix_cache_root_min`].
    pub fn prefix_cache_root_min(mut self, tokens: usize) -> Self {
        self.prefix_cache_root_min = Some(tokens);
        self
    }

    /// [`Self::prefix_cache_bytes`] in MiB when set; `None` keeps the default.
    pub fn prefix_cache_mib_opt(mut self, mib: Option<u64>) -> Self {
        if let Some(mib) = mib {
            self.prefix_cache_bytes = Some(mib.saturating_mul(1024 * 1024));
        }
        self
    }

    /// [`Self::prefix_cache_root_min`] when set; `None` keeps the default.
    pub fn prefix_cache_root_min_opt(mut self, tokens: Option<usize>) -> Self {
        self.prefix_cache_root_min = tokens.or(self.prefix_cache_root_min);
        self
    }

    /// Move an `<env>` block out of the system prompt.  See
    /// [`EngineOptions::env_to_user`].
    pub fn env_to_user(mut self, on: bool) -> Self {
        self.env_to_user = on;
        self
    }

    /// Choose where the routed experts of a MoE model live on an
    /// accelerator.  See [`EngineOptions::expert_placement`].
    pub fn expert_placement(mut self, placement: ExpertPlacement) -> Self {
        self.expert_placement = placement;
        self
    }

    /// Choose where the dense set lives on an accelerator.  See
    /// [`EngineOptions::dense_placement`].
    pub fn dense_placement(mut self, placement: DensePlacement) -> Self {
        self.dense_placement = placement;
        self
    }

    /// Choose where the DeepSeek-V4.1 Engram n-gram tables are resident.  See
    /// [`EngineOptions::engram_tier`].
    pub fn engram_tier(mut self, tier: EngramTier) -> Self {
        self.engram_tier = tier;
        self
    }

    /// [`EngineOptions::ple_path`].
    pub fn ple_path(mut self, path: Option<PathBuf>) -> Self {
        self.ple_path = path;
        self
    }

    /// Cap the accelerator memory the model may use (bytes).  See
    /// [`EngineOptions::device_memory_budget`].
    pub fn device_memory_budget(mut self, bytes: Option<u64>) -> Self {
        self.device_memory_budget = bytes;
        self
    }

    /// Enable (or, with `None`, disable) speculative token generation.  See
    /// [`EngineOptions::speculative`].
    pub fn speculative(mut self, config: Option<SpeculativeConfig>) -> Self {
        self.speculative = config;
        self
    }

    /// Draft up to `n` tokens per step with the model's MTP block (`0`: off).
    /// See [`EngineOptions::mtp`].
    pub fn mtp(mut self, n: usize) -> Self {
        self.mtp = n;
        self
    }

    /// Draft up to `n` tokens per step with the model's own cached experts
    /// (`0`: off).  See [`EngineOptions::cached_draft`].
    pub fn cached_draft(mut self, n: usize) -> Self {
        self.cached_draft = n;
        self
    }

    /// Draft with a separate small model (`None`: off).  See
    /// [`EngineOptions::draft_model`].
    pub fn draft_model(mut self, path: Option<PathBuf>) -> Self {
        self.draft_model = path;
        self
    }

    /// Most draft-model tokens per step (`0`: the default).  See
    /// [`EngineOptions::draft_max`].
    pub fn draft_max(mut self, n: usize) -> Self {
        self.draft_max = n;
        self
    }

    /// Parse tool calls in `format` instead of detecting it.  See
    /// [`EngineOptions::tool_call_parser`].
    pub fn tool_call_parser(mut self, format: Option<crate::tools::ToolCallFormat>) -> Self {
        self.tool_call_parser = format;
        self
    }
}

// ─── Env flags ───────────────────────────────────────────────────────────────

/// Debug logging of every sampled token.  Read once: this sits on the
/// per-token decode path, and an `env::var_os` lookup there would lock the
/// environment and allocate on every sample.
fn debug_tokens() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| std::env::var_os("JOSHUA_DEBUG_TOKENS").is_some())
}

/// Whether temperature-0 sampling applies the repetition penalty (the
/// pre-legacy behaviour).  Read once: this sits on the per-sample path.
fn legacy_reppen() -> bool {
    static L: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *L.get_or_init(|| std::env::var_os("JOSHUA_LEGACY_REPPEN").is_some())
}

// ─── Engine ───────────────────────────────────────────────────────────────────

/// The Joshua inference engine.
///
/// Instances are cheaply clonable (the tokenizer is `Arc`-wrapped) and are
/// `Send + Sync`, so a single `Arc<Engine>` can be shared across threads.
pub struct Engine {
    cache_epoch: String,
    /// Path to the GGUF file or SLLM descriptor.
    model_path: PathBuf,
    /// Shared GGUF mapping and tokenizer, or the persistent SLLM worker.
    mmap: Option<Arc<Mmap>>,
    /// Additional mmap-backed shards (split GGUF parts `2..=N` and/or an
    /// explicit `--ple` engram sidecar), paired with `overrides` (`true` for
    /// `--ple`).
    /// Additional mmap-backed GGUF shards `(mmap, file, overrides)`.
    extra_mmaps: Vec<(Arc<Mmap>, Option<Arc<File>>, bool)>,
    /// Kept as a field for the internal draft helper; SLLM never uses it.
    tokenizer: Arc<Tokenizer>,
    /// Present only for SLLM checkpoints, which have neither GGUF weights nor
    /// a Joshua tokenizer.
    sllm: Option<crate::sllm::SllmBackend>,
    /// The model file itself, kept so the deepseek4 prefill can run a
    /// layer-ahead `pread` prefetch thread against it.  `None` when the model
    /// was loaded into anonymous huge pages (nothing to prefetch).
    model_file: Option<Arc<File>>,
    /// The `tokenizer.json` this engine was loaded from; used to build the
    /// structured-output grammar environment lazily.
    tokenizer_path: PathBuf,
    /// Compiled JSON grammars, built on first constrained request.
    constraints: std::sync::OnceLock<Result<ConstraintEngine, String>>,
    /// Whether the tokenizer uses a byte-level decoder (`ByteLevel`).
    ///
    /// Byte-level BPE tokenizers (DeepSeek-V2/V3, Kimi-K2, Qwen, ...) store
    /// raw bytes in their vocab and can split a multi-byte UTF-8 character
    /// across two tokens — a lone byte such as `0xE4` is invalid UTF-8 on its
    /// own.  Those tokenizers need whole-buffer decoding so the byte state
    /// carries across tokens; decoder-less/word-level tokenizers must instead
    /// be decoded token-by-token (batch decoding them would insert spaces).
    byte_level_decode: bool,
    /// EOS token IDs derived from the GGUF metadata and common special tokens.
    eos_token_ids: Vec<u32>,
    /// The model's chat template from GGUF metadata, if it ships one.
    chat_template: Option<ChatTemplate>,
    /// Whether a request may bring its own chat template.
    trust_request_chat_template: bool,
    /// The tokenizer's control-token strings, longest first.
    ///
    /// Message text is escaped against these before rendering so a user or
    /// tool message cannot inject a turn boundary (see
    /// [`crate::template::sanitize_messages`]).
    special_tokens: Vec<String>,
    /// BOS and EOS token strings a chat template interpolates.
    template_tokens: (String, String),
    /// How the model marks its reasoning, from its chat template and vocab.
    reasoning_format: crate::reasoning::ReasoningFormat,
    /// The reasoning start and end tags as token ids, when
    /// `reasoning_format` has tags that tokenize cleanly.
    reasoning_tags: Option<(Vec<u32>, Vec<u32>)>,
    /// The model's recommended sampling (`general.sampling.*` metadata).
    gguf_sampling: crate::sampling::SamplingOverrides,
    /// The server's sampling flags, which win over the GGUF's values.
    cli_sampling: crate::sampling::SamplingOverrides,
    /// Fill-in-the-middle token ids.
    fim: crate::fim::FimTokens,
    /// Every token's decoded text, built on the first DRY request.
    vocab_pieces: std::sync::OnceLock<Vec<String>>,
    /// The vocabulary size, counted on first use (see
    /// [`Engine::vocab_size`]).
    vocab_len: std::sync::OnceLock<usize>,
    /// The tokenizer with added special tokens treated as plain text, built
    /// on first use (FIM text, which llama-server tokenizes without
    /// special-token parsing).
    plain_tokenizer: std::sync::OnceLock<Tokenizer>,
    /// Lazily built embedding model (stateless, shared by all embed calls).
    embed_model: Mutex<Option<Arc<EmbeddingModel>>>,
    /// Pool of loaded model instances with warm KV caches.
    ///
    /// A finished request parks its model here together with the exact token
    /// sequence its KV cache holds.  A later request whose prompt extends
    /// that sequence (the normal multi-turn chat pattern) picks the instance
    /// up and prefills only the new suffix.
    model_cache: Mutex<Vec<CachedModel>>,
    /// Number of requests that continued from a cached KV prefix.
    kv_reuses: AtomicU64,
    kv_tokens_reused: AtomicU64,
    /// Number of requests that continued from a cached KV prefix recovered
    /// across an *edit* of the conversation — the prompt shares only a
    /// prefix with the cached history (agent harnesses truncate or replace
    /// middle blocks), so the session state was rewound to that prefix
    /// instead of being cleared.  A subset of [`Engine::kv_reuse_count`].
    kv_edit_reuses: AtomicU64,
    /// Optional NPU backend with its circuit breaker.
    npu: Option<NpuState>,
    /// Number of generations/embeddings currently executing.
    ///
    /// Each in-flight request holds a full model instance (weights + KV
    /// cache), so this is capped at `max_concurrency` to bound peak memory.
    /// A request over the cap may wait up to `queue_timeout` for a permit
    /// and is then rejected.
    in_flight: AdmissionGate,
    /// Maximum concurrent generations/embeddings.
    max_concurrency: usize,
    /// How long a request waits for a permit (zero = reject immediately).
    queue_timeout: Duration,
    /// How many requests may wait for a permit at once.
    admission_queue_depth: usize,
    /// Upper bound on tokens generated per request, regardless of the
    /// client-supplied `max_tokens`.
    max_output_tokens: u32,
    /// Stem of the model file (used as the model identifier in API responses).
    model_name: String,
    /// What the GGUF header says about the model (see
    /// [`Engine::gguf_facts`]).
    gguf_facts: crate::model_info::GgufFacts,
    /// Context-window size in tokens.
    n_ctx: u32,
    /// Routing-frequency hot-expert cache budget (see
    /// [`EngineOptions::pin_hot_experts`]).
    pin_hot_experts: usize,
    /// Whether the budget is sized automatically at load (see
    /// [`EngineOptions::expert_cache_auto`]).
    expert_cache_auto: bool,
    /// Resolved bounded VRAM expert-cache byte budget the loaders get (see
    /// [`EngineOptions::device_expert_cache`]); `None` disables.
    device_expert_cache: Option<u64>,
    /// Separate accelerator hosting the VRAM expert cache when distinct from
    /// `dense_device` (see [`EngineOptions::device_expert_cache_backend`]).
    cache_device: Option<Device>,
    /// Optional overflow VRAM expert cache spec on a distinct physical GPU
    /// (see [`EngineOptions::overflow_expert_cache_backend`]).
    overflow_cache: Option<crate::model::OverflowCacheSpec>,
    /// The Tier-3 `--ssd-expert-cache` policy the loader resolves into an NVMe
    /// staging-slab budget at load (see [`EngineOptions::ssd_expert_cache`]).
    ssd_expert_cache: crate::placement::SsdExpertCache,
    /// This engine's cache-aware routing (see
    /// [`EngineOptions::cache_aware_routing`]), set on each model it loads.
    cache_aware_routing: Option<crate::moe::cache_aware::CacheAwareRouting>,
    /// This engine's KV cache storage format (see
    /// [`EngineOptions::kv_cache_type`]), applied to each model it loads.
    kv_cache_type: crate::kv_compress::KvCacheType,
    /// Where a DeepSeek-V4.1 model's Engram n-gram tables are resident (a
    /// separate placement policy from the routed experts; see
    /// [`EngineOptions::engram_tier`]).
    engram_tier: EngramTier,
    /// Tokens per prefill chunk (see [`EngineOptions::prefill_chunk`]),
    /// resolved to at least one token.
    prefill_chunk: usize,
    /// Target prefill-chunk time (see [`EngineOptions::prefill_budget_ms`]);
    /// zero keeps the fixed chunk size.
    prefill_budget: Duration,
    /// Online fit used to choose adaptive prefill chunks.
    prefill_cost: Mutex<crate::prefill_cost::PrefillCostModel>,
    /// Prefix checkpoints per recurrent-model session (see
    /// [`EngineOptions::prefix_checkpoints`]).
    prefix_checkpoints: usize,
    /// Parked conversation state (see [`EngineOptions::prefix_cache_bytes`]).
    /// Prefix cache of detached snapshots keyed by their token prefix.
    /// Wrapped in `Arc` so taking a root hit under the mutex is a refcount
    /// increment instead of a full KV-cache copy.
    prefix_cache: Mutex<crate::prefix_cache::PrefixCache<Arc<ModelSnapshot>>>,
    /// Shortest prompt head kept as a prefix-cache root (see
    /// [`EngineOptions::prefix_cache_root_min`]).
    prefix_cache_root_min: usize,
    /// The order each recently seen tool set first came in (see
    /// [`crate::prompt_stability::ToolOrders`]).
    tool_orders: crate::prompt_stability::ToolOrders,
    /// See [`EngineOptions::env_to_user`].
    env_to_user: bool,
    /// Whether the routed experts page in on demand (the model was loaded as
    /// larger than RAM: [`EngineOptions::pin_hot_weights`] or
    /// [`EngineOptions::lazy_weights`]), so decode prefetches each layer's
    /// predicted experts.
    predict_experts: bool,
    /// Compute device: CUDA or Metal when built with the matching feature
    /// (falling back to CPU if unavailable at runtime), CPU otherwise.
    device: Device,
    /// Device the dense set runs on: `device`, or the CPU when the operator
    /// forced [`EngineOptions::dense_placement`] to `Cpu` (e.g. a weak iGPU
    /// whose accelerator GEMM is slower than CPU-BLAS).  The dense weights are
    /// laid out on this device and the accelerator is unused for them.
    dense_device: Device,
    /// Backend used to reconstruct non-resettable model instances for
    /// independent perplexity windows.
    /// Device the routed-expert pool of a MoE model is built on: `device`,
    /// or the CPU when the experts stay in host RAM (see
    /// [`EngineOptions::expert_placement`]).
    expert_device: Device,
    /// The one fully loaded instance of a weight-sharing architecture
    /// (`qwen3moe`, `deepseek2`, `deepseek4`), never used for inference
    /// itself: every session is derived from it with
    /// [`QuantizedModel::new_session`] and shares its weights, so concurrent
    /// requests cost one KV cache each rather than one copy — on an
    /// accelerator, one upload — of the model.  `None` until the first load,
    /// and always for architectures whose instances own their weights.
    weights_template: Mutex<Option<QuantizedModel>>,
    /// Iteration-level continuous-batching coordinator grouping concurrent
    /// single-token decode steps (up to [`crate::batch_decode::MAX_DECODE_BATCH`])
    /// into one batched forward pass across weight-sharing sessions.
    batch_decode: crate::batch_decode::BatchDecodeCoordinator<Box<QuantizedModel>>,
    /// The LoRA adapters loaded for this model (see [`crate::lora_registry`]).
    lora: crate::lora_registry::Registry,
    /// The projections LoRA adapters are validated against, read from the
    /// first model instance that needs them; `None` inside for a loader that
    /// applies no adapters.
    lora_slots: std::sync::OnceLock<Option<crate::lora::SlotTable>>,
    /// Cap on idle sessions kept warm for architectures whose sessions each
    /// carry a full copy of the weights on an accelerator, sized from the
    /// device's memory at load (see [`crate::placement::instances_for_memory`]).
    /// `None` leaves the pool on the RAM-adaptive rule.
    device_session_cap: Option<usize>,
    /// Pooled-session cap for a remote backend, whose sessions occupy
    /// bounded worker capacity (see [`Engine::with_remote_backend`]).
    remote_pool_cap: Option<usize>,
    /// Sessions a remote backend holds at once.
    remote_capacity: Option<usize>,
    /// The model's architecture, when candle has a loader for it (see
    /// [`Self::arch_error`]).  Gates per-architecture capabilities at
    /// construction time.
    arch: Option<crate::model::Architecture>,
    /// Speculative decoding settings (see [`EngineOptions::speculative`]).
    speculative: Option<SpeculativeConfig>,
    /// MTP drafts per step (see [`EngineOptions::mtp`]).
    mtp: usize,
    /// Cached-experts drafts per step (see [`EngineOptions::cached_draft`]).
    cached_draft: usize,
    /// The separate draft model, when one is loaded (see
    /// [`EngineOptions::draft_model`]).
    draft: Option<crate::draft_model::DraftModel>,
    /// Most draft-model tokens per step.
    draft_max: usize,
    /// The operator's tool-call format, over the detected one (see
    /// [`EngineOptions::tool_call_parser`]).
    tool_call_parser: Option<crate::tools::ToolCallFormat>,
    /// Draft tokens verified by speculative decoding.
    spec_drafted: AtomicU64,
    /// Draft tokens the model accepted.
    spec_accepted: AtomicU64,
    /// Multi-token verification passes run.
    spec_verify_steps: AtomicU64,
    /// Why the candle path cannot load this model, if it cannot.
    ///
    /// `Engine` construction succeeds even for architectures candle has no
    /// loader for (e.g. `deepseek4`) so an NPU backend configured afterwards
    /// via [`Engine::with_npu_backend`] can still serve the model.  The error
    /// is surfaced only when the candle path is actually needed — see
    /// [`Engine::load_model`].
    arch_error: Option<String>,
}

// `PathBuf`, `Arc<Mmap>`, `Arc<Tokenizer>`, `Vec<u32>`, `String`, `u32`,
// `Mutex<…>`, and `AtomicU64` are all `Send + Sync`, so Engine is
// automatically `Send + Sync`.


/// Default tokens per prefill chunk ([`EngineOptions::prefill_chunk`]),
/// bounding the transient activation tensor for a long prompt (finding #4).
/// 1024 keeps memory flat for a huge prompt while giving each routed expert
/// enough prompt rows per matmul to amortise its weight read: on a 6.4k-token
/// Qwen4 prompt with `--expert-placement host` (RTX 5060 Ti, AVX-512 host
/// experts) prefill measured 271 tok/s at 512, 285 at 1024, 271 at 2048 and
/// 288 at 4096 (512: 270.8 / 270.6, 1024: 281.7 / 289.1 in a paired rerun).
pub const DEFAULT_PREFILL_CHUNK: usize = 1024;

/// Context window ([`EngineOptions::n_ctx`]) when none is given.
pub const DEFAULT_N_CTX: u32 = 4096;

/// The context window an `n_ctx` setting gives: `n_ctx`, or
/// [`DEFAULT_N_CTX`] when it is 0.
pub fn resolve_n_ctx(n_ctx: u32) -> u32 {
    match n_ctx {
        0 => DEFAULT_N_CTX,
        n => n,
    }
}

/// Default [`EngineOptions::prefix_cache_root_min`]: a shared prompt head of
/// fewer tokens is not kept as a prefix-cache root.  Strata uses 2,048 on a
/// GPU; a weak CPU box reads a prompt an order of magnitude slower, so a
/// shorter head already pays for its copy.
pub const DEFAULT_PREFIX_CACHE_ROOT_MIN: usize = 1024;

/// Shortest conversation, in tokens, the prefix cache parks when the warm
/// pool lets it go: a shorter one is cheaper to read again.  A lower
/// [`EngineOptions::prefix_cache_root_min`] lowers it too.
const PREFIX_CACHE_PARK_MIN: usize = 256;

/// Most host RAM [`auto_prefix_cache_bytes`] gives the prefix cache.
const PREFIX_CACHE_AUTO_MAX: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB

/// The prefix cache's budget when the operator sets none: an eighth of the
/// RAM free at start, at most [`PREFIX_CACHE_AUTO_MAX`], and nothing when the
/// box is already short of memory or cannot say.  Each store also checks the
/// free RAM at that moment (see [`Engine::park_snapshot`]).
fn auto_prefix_cache_bytes(free: Option<u64>) -> u64 {
    match free {
        Some(free) if free > LOW_MEM_FLOOR * 4 => (free / 8).min(PREFIX_CACHE_AUTO_MAX),
        _ => 0,
    }
}

/// Maximum number of idle model instances kept warm in the pool.
///
/// Each instance holds the (quantized) weights plus its KV cache, so this
/// bounds memory: two instances cover the common "one active conversation
/// plus one concurrent request" pattern without tripling residency.
const MAX_CACHED_MODELS: usize = 2;

/// Upper pool cap used only when free RAM is ample, so several concurrent
/// requests reuse one loaded model (and one device upload) instead of each
/// loading its own (#5).  `release_model` picks between 0 / 1 / MAX_CACHED_MODELS
/// / MAX_CACHED_MODELS_MEM by free RAM.
const MAX_CACHED_MODELS_MEM: usize = 4;

/// Free RAM (bytes) above which the pool keeps `MAX_CACHED_MODELS_MEM` warm
/// sessions; below it degrades toward the baseline and then to 0.
const MAX_CACHED_MODELS_MEM_HEADROOM: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB

/// Consecutive NPU failures before the backend is disabled for the rest of
/// the engine's lifetime (all requests then run on the candle path).
const NPU_MAX_FAILURES: u32 = 3;

/// Default ceiling on tokens generated per request (independent of the
/// client-supplied `max_tokens`), bounding single-request CPU/time cost.
pub const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 4096;

/// The ceiling on tokens per request an engine gets from
/// `--max-output-tokens`: the value (at least 1), or
/// [`DEFAULT_MAX_OUTPUT_TOKENS`] without one.
pub fn output_cap(max_output_tokens: Option<u32>) -> u32 {
    max_output_tokens.map_or(DEFAULT_MAX_OUTPUT_TOKENS, |max| max.max(1))
}


/// A parked generation session whose state holds exactly `tokens`.
struct CachedModel {
    scope: Option<crate::affinity::Scope>,
    parked_at: Instant,
    session: GenSession,
    tokens: Vec<u32>,
}

/// A generation session: either a candle model on CPU/GPU or a vendor NPU
/// session behind the [`crate::npu`] plugin interface.  Both follow the same
/// contract: feed tokens at an absolute position, get last-token logits.
enum GenSession {
    Candle(Box<QuantizedModel>),
    Npu(Box<dyn NpuSession>),
}

/// Output of a speculative verification forward pass.
enum VerifyOut {
    /// On-device greedy argmax token ids (`4 * tokens.len()`-byte D2H).
    Argmax(Vec<u32>),
    /// Full `[tokens.len(), vocab]` f32 logits on host.
    Logits(Vec<Vec<f32>>),
}

enum DecodeStepOut {
    Logits(Vec<f32>),
    Argmax(u32),
    TopK(Vec<(u32, f32)>),
}

enum GpuNext {
    Token(u32),
    TopK(Vec<(u32, f32)>),
}

/// Feed `tokens` through a Candle model at `pos`, returning last-token host logits.
fn forward_candle_tokens(
    model: &mut QuantizedModel,
    tokens: &[u32],
    pos: usize,
    device: &Device,
) -> Result<Vec<f32>> {
    let input_dev = model.input_device(device);
    let input = Tensor::new(tokens, &input_dev)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| JoshuaError::Inference(e.to_string()))?;
    let logits = model
        .forward(&input, pos)
        .map_err(|e| JoshuaError::Inference(e.to_string()))?;
    squeeze_batch_logits(&logits)
}

/// Feed a single decode token through a Candle model on the unconstrained
/// greedy path, taking the on-device GPU `argmax_f32` fast path when eligible.
fn forward_candle_tokens_greedy(
    model: &mut QuantizedModel,
    tokens: &[u32],
    pos: usize,
    device: &Device,
    scratch: &mut crate::gpu_argmax::GpuArgmaxScratch,
) -> Result<DecodeStepOut> {
    let input_dev = model.input_device(device);
    let input = Tensor::new(tokens, &input_dev)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| JoshuaError::Inference(e.to_string()))?;
    let logits = match model
        .forward_greedy(&input, pos)
        .map_err(|e| JoshuaError::Inference(e.to_string()))?
    {
        #[cfg(feature = "cuda")]
        crate::native_session::FusedDecodeOut::Token(tok) => {
            return Ok(DecodeStepOut::Argmax(tok));
        }
        #[cfg(not(feature = "cuda"))]
        crate::native_session::FusedDecodeOut::Token(_) => {
            unreachable!("non-CUDA builds never return FusedDecodeOut::Token")
        }
        crate::native_session::FusedDecodeOut::Logits(logits) => logits,
    };
    if let Some(tok) = crate::gpu_argmax::gpu_argmax_last_row_with_scratch(&logits, scratch)
        .map_err(|e| JoshuaError::Inference(e.to_string()))?
    {
        return Ok(DecodeStepOut::Argmax(tok));
    }
    squeeze_batch_logits(&logits).map(DecodeStepOut::Logits)
}

/// Feed a single decode token through a Candle model on the eligible non-greedy
/// top-k path, taking the on-device GPU radix top-k fast path when eligible.
/// Falls back seamlessly to full host logits on any ineligible tensor,
/// non-finite logit, boundary tie, or filter underflow.
fn forward_candle_tokens_topk(
    model: &mut QuantizedModel,
    tokens: &[u32],
    pos: usize,
    device: &Device,
    spec: &crate::batch_decode::GpuTopKSpec,
    scratch: &mut crate::gpu_argmax::GpuArgmaxScratch,
) -> Result<DecodeStepOut> {
    let input_dev = model.input_device(device);
    let input = Tensor::new(tokens, &input_dev)
        .and_then(|t| t.unsqueeze(0))
        .map_err(|e| JoshuaError::Inference(e.to_string()))?;
    let logits = model
        .forward(&input, pos)
        .map_err(|e| JoshuaError::Inference(e.to_string()))?;
    if let Some(mut cands) =
        crate::gpu_argmax::gpu_topk_last_row_with_scratch(&logits, spec.fetch_m, scratch)
            .map_err(|e| JoshuaError::Inference(e.to_string()))?
    {
        if let Some(pairs) = finalize_gpu_top_k_candidates(&mut cands, spec) {
            return Ok(DecodeStepOut::TopK(pairs));
        }
    }
    squeeze_batch_logits(&logits).map(DecodeStepOut::Logits)
}

impl GenSession {
    /// Feed `tokens` at absolute position `pos`, returning last-token logits.
    fn forward_tokens(&mut self, tokens: &[u32], pos: usize, device: &Device) -> Result<Vec<f32>> {
        match self {
            Self::Candle(model) => forward_candle_tokens(model, tokens, pos, device),
            Self::Npu(session) => session.forward(tokens, pos).map_err(JoshuaError::Inference),
        }
    }

    /// CUDA graph attachment, replay, and capture-launch counts for this
    /// session's model, when the loader exposes a graph path.
    fn cuda_graph_status(&self) -> Option<(bool, usize, usize)> {
        match self {
            Self::Candle(model) => model.cuda_graph_status(),
            Self::Npu(_) => None,
        }
    }

    /// Feed a single decode token on the unconstrained greedy path, taking the
    /// on-device GPU `argmax_f32` fast path (4-byte D2H) when available on
    /// CUDA, Vulkan, or Metal and all logits are finite.
    fn forward_tokens_greedy(
        &mut self,
        tokens: &[u32],
        pos: usize,
        device: &Device,
        scratch: &mut crate::gpu_argmax::GpuArgmaxScratch,
    ) -> Result<DecodeStepOut> {
        match self {
            Self::Candle(model) => {
                forward_candle_tokens_greedy(model, tokens, pos, device, scratch)
            }
            Self::Npu(session) => session
                .forward(tokens, pos)
                .map(DecodeStepOut::Logits)
                .map_err(JoshuaError::Inference),
        }
    }

    /// Feed a single decode token on an eligible non-greedy top-k path, taking
    /// the on-device GPU radix top-k fast path when available and all logits
    /// are finite without a boundary tie.
    fn forward_tokens_topk(
        &mut self,
        tokens: &[u32],
        pos: usize,
        device: &Device,
        spec: &crate::batch_decode::GpuTopKSpec,
        scratch: &mut crate::gpu_argmax::GpuArgmaxScratch,
    ) -> Result<DecodeStepOut> {
        match self {
            Self::Candle(model) => {
                forward_candle_tokens_topk(model, tokens, pos, device, spec, scratch)
            }
            Self::Npu(session) => session
                .forward(tokens, pos)
                .map(DecodeStepOut::Logits)
                .map_err(JoshuaError::Inference),
        }
    }

    /// Feed `tokens` at absolute position `pos`, returning the logits of
    /// every fed position (row `i` predicts the token after `tokens[i]`).
    /// Only valid when [`GenSession::supports_speculative`] holds.
    ///
    /// `verify`: a speculative verification pass (see
    /// [`crate::model::QuantizedModel::forward_verify`]) rather than bulk
    /// scoring.
    fn forward_tokens_all(
        &mut self,
        tokens: &[u32],
        pos: usize,
        device: &Device,
        verify: bool,
    ) -> Result<Vec<Vec<f32>>> {
        match self.forward_tokens_all_inner(tokens, pos, device, verify, None)? {
            VerifyOut::Logits(rows) => Ok(rows),
            VerifyOut::Argmax(_) => unreachable!("argmax requested without scratch"),
        }
    }

    /// Like [`Self::forward_tokens_all`], taking a single-D2H batched GPU
    /// argmax fast path (`4 * tokens.len()` bytes) when `argmax_scratch` is
    /// `Some` and every row is finite on CUDA.
    fn forward_tokens_all_inner(
        &mut self,
        tokens: &[u32],
        pos: usize,
        device: &Device,
        verify: bool,
        argmax_scratch: Option<&mut crate::gpu_argmax::GpuArgmaxScratch>,
    ) -> Result<VerifyOut> {
        match self {
            Self::Candle(model) => {
                let input_dev = model.input_device(device);
                let input = Tensor::new(tokens, &input_dev)
                    .and_then(|t| t.unsqueeze(0))
                    .map_err(|e| JoshuaError::Inference(e.to_string()))?;
                let logits = (if verify {
                    model.forward_verify(&input, pos)
                } else {
                    model.forward_all_logits(&input, pos)
                })
                .and_then(|l| l.squeeze(0))
                .map_err(|e| JoshuaError::Inference(e.to_string()))?;
                if let Some(scratch) = argmax_scratch {
                    if let Some(ids) =
                        crate::gpu_argmax::gpu_argmax_rows_with_scratch(&logits, scratch)
                            .map_err(|e| JoshuaError::Inference(e.to_string()))?
                    {
                        if ids
                            .iter()
                            .all(|&id| id != crate::gpu_argmax::GPU_ARGMAX_INVALID_IDX)
                        {
                            return Ok(VerifyOut::Argmax(ids));
                        }
                    }
                }
                logits
                    .to_vec2::<f32>()
                    .map(VerifyOut::Logits)
                    .map_err(|e| JoshuaError::Inference(e.to_string()))
            }
            Self::Npu(_) => Err(JoshuaError::Inference(
                "speculative verification is not supported on the NPU session".into(),
            )),
        }
    }

    /// Whether MTP drafting is on for this session.
    fn mtp_enabled(&self) -> bool {
        match self {
            Self::Candle(model) => model.mtp_enabled(),
            Self::Npu(_) => false,
        }
    }

    /// Up to `n` MTP drafts after `next`, the token about to be fed at `pos`.
    fn mtp_draft(&mut self, next: u32, pos: usize, n: usize) -> Result<Vec<u32>> {
        match self {
            Self::Candle(model) => model
                .mtp_draft(next, pos, n)
                .map_err(|e| JoshuaError::Inference(e.to_string())),
            Self::Npu(_) => Ok(Vec::new()),
        }
    }

    /// Whether this session can draft with its own cached experts.
    fn supports_cached_draft(&self) -> bool {
        match self {
            Self::Candle(model) => model.supports_cached_draft(),
            Self::Npu(_) => false,
        }
    }

    /// Up to `n` cached-experts drafts after `next`, the token about to be
    /// fed at `pos`.
    fn cached_draft(&mut self, next: u32, pos: usize, n: usize) -> Result<Vec<u32>> {
        match self {
            Self::Candle(model) => model
                .cached_draft(next, pos, n)
                .map_err(|e| JoshuaError::Inference(e.to_string())),
            Self::Npu(_) => Ok(Vec::new()),
        }
    }

    /// Whether this session can verify drafts (all-position logits plus KV
    /// truncation) — see [`crate::speculative`].
    fn supports_speculative(&self) -> bool {
        match self {
            Self::Candle(model) => model.supports_speculative(),
            Self::Npu(_) => false,
        }
    }

    /// Layer-streaming prefill over bounded chunks (`None` on architectures
    /// without a native streaming path, so callers fall back to the standard
    /// chunked loop).  Returns the prefill logits vector.
    fn prefill_streamed(
        &mut self,
        chunks: &[crate::stream_prefill::Chunk],
        device: &Device,
    ) -> std::result::Result<Option<Vec<f32>>, JoshuaError> {
        let model = match self {
            Self::Candle(m) => m,
            Self::Npu(_) => return Ok(None),
        };
        if !model.supports_streaming() {
            return Ok(None);
        }
        let logits = model
            .prefill_streamed(chunks, device)
            .map_err(|e| JoshuaError::Inference(e.to_string()))?;
        Ok(Some(
            squeeze_batch_logits(&logits).map_err(|e| JoshuaError::Inference(e.to_string()))?,
        ))
    }

    /// Clear internal state for reuse with an unrelated prompt.
    ///
    /// Returns `false` when the session cannot be reset and must be dropped.
    fn clear_state(&mut self) -> bool {
        match self {
            Self::Candle(model) => model.clear_kv_cache(),
            Self::Npu(session) => session.reset(),
        }
    }

    fn supports_cache_clear(&self) -> bool {
        match self {
            Self::Candle(model) => model.supports_kv_clear(),
            Self::Npu(_) => true,
        }
    }

    /// The longest prefix of at most `keep` tokens [`Self::truncate_to`] can
    /// rewind this session to (`0`: none).  `keep` itself for an
    /// attention-only model; the latest prefix checkpoint at or before it
    /// for one with recurrent layers.
    fn rewind_target(&self, keep: usize) -> usize {
        match self {
            Self::Candle(model) => model.kv_rewind_target(keep),
            Self::Npu(_) => 0,
        }
    }

    /// Keep only the first `keep` fed tokens of the session's KV state.
    ///
    /// This is what makes *edited-context* prefix reuse sound: positions
    /// `[0..keep)` were produced by exactly the tokens both conversations
    /// share, so they stay valid; everything after is recomputed when the
    /// caller prefills from absolute position `keep`.  Returns `false` when
    /// the architecture cannot truncate or the operation failed — callers
    /// fall back to the plain clear/fresh-load paths.
    fn truncate_to(&mut self, keep: usize) -> bool {
        match self {
            Self::Candle(model) => match model.truncate_kv_cache(keep) {
                Ok(supported) => supported,
                Err(e) => {
                    tracing::debug!(error = %e, keep, "KV truncation failed");
                    false
                }
            },
            Self::Npu(_) => false,
        }
    }

    /// A detached host copy of the state after `keep` of the `len` tokens fed
    /// (see [`QuantizedModel::snapshot`]); `None` where none can be had.
    fn snapshot(&self, keep: usize, len: usize) -> Option<ModelSnapshot> {
        match self {
            Self::Candle(model) => match model.snapshot(keep, len, &Device::Cpu) {
                Ok(snap) => snap,
                Err(e) => {
                    tracing::debug!(error = %e, keep, "prefix cache: snapshot failed");
                    None
                }
            },
            Self::Npu(_) => None,
        }
    }

    /// Whether [`Self::snapshot`] can detach this session's state.
    fn supports_snapshot(&self) -> bool {
        match self {
            Self::Candle(model) => model.supports_snapshot(),
            Self::Npu(_) => false,
        }
    }

    /// Bytes the session's state holds: what a snapshot copies at most.
    fn state_bytes(&self) -> u64 {
        match self {
            Self::Candle(model) => model.state_bytes(),
            Self::Npu(_) => 0,
        }
    }

    /// Continue from `snap`; `false` when the session cannot take it.  A
    /// failure part-way leaves the state unknown, so the caller clears it.
    fn restore(&mut self, snap: ModelSnapshot) -> bool {
        match self {
            Self::Candle(model) => match model.restore_snapshot(snap) {
                Ok(ok) => ok,
                Err(e) => {
                    tracing::debug!(error = %e, "prefix cache: restore failed");
                    false
                }
            },
            Self::Npu(_) => false,
        }
    }

    /// Continue from a borrowed snapshot, copying directly onto the model's
    /// device in a single hop.
    fn restore_shared(&mut self, snap: &ModelSnapshot) -> bool {
        match self {
            Self::Candle(model) => match model.restore_shared_snapshot(snap) {
                Ok(ok) => ok,
                Err(e) => {
                    tracing::debug!(error = %e, "prefix cache: shared restore failed");
                    false
                }
            },
            Self::Npu(_) => false,
        }
    }

    /// Run every later forward pass with `set`'s LoRA deltas, or the base
    /// model for `None` (see [`QuantizedModel::set_adapters`]).  `Ok(true)`
    /// when the set changed and the session's state was cleared.
    fn set_adapters(&mut self, set: Option<Arc<crate::lora::ActiveSet>>) -> Result<bool> {
        match (self, set) {
            (Self::Candle(model), set) => model
                .set_adapters(set)
                .map_err(|e| JoshuaError::InvalidRequest(e.to_string())),
            (Self::Npu(_), None) => Ok(false),
            (Self::Npu(_), Some(_)) => Err(JoshuaError::InvalidRequest(
                "LoRA adapters do not run on the NPU plugin".to_string(),
            )),
        }
    }

    /// The LoRA adapter set this session runs (`None`: the base model).
    fn adapters(&self) -> Option<Arc<crate::lora::ActiveSet>> {
        match self {
            Self::Candle(model) => model.adapters(),
            Self::Npu(_) => None,
        }
    }

    /// Take a recurrent model's prefix checkpoint at `pos` (see
    /// [`QuantizedModel::checkpoint_prefix`]).
    fn checkpoint_prefix(&mut self, pos: usize) {
        if let Self::Candle(model) = self {
            model.checkpoint_prefix(pos);
        }
    }

    /// Whether every layer's state can be cut back to an arbitrary prefix
    /// (an attention-only model), so a snapshot can be taken behind the
    /// current position without a checkpoint there.
    fn supports_truncate(&self) -> bool {
        match self {
            Self::Candle(model) => model.supports_kv_truncate(),
            Self::Npu(_) => false,
        }
    }

    /// Release the pending verification checkpoint once the decode loop is done
    /// with the step, so a pooled session does not hold a full copy of every
    /// recurrent layer's state (see [`crate::native_session::Session::discard_verify`]).
    fn discard_verify(&mut self) {
        match self {
            Self::Candle(model) => model.discard_verify(),
            Self::Npu(_) => {}
        }
    }

    fn is_npu(&self) -> bool {
        matches!(self, Self::Npu(_))
    }

    /// Compatibility key for grouping this session into batched decode steps,
    /// or `None` when the session must run serial `b == 1`.
    fn batch_decode_key(&self) -> Option<crate::batch_decode::BatchKey> {
        match self {
            Self::Candle(model) => model.batch_decode_key(),
            Self::Npu(_) => None,
        }
    }

    /// Whether this session can prefill multimodal prompts.
    fn supports_media(&self) -> bool {
        match self {
            Self::Candle(_) => false,
            Self::Npu(session) => session.supports_media(),
        }
    }

    /// Tokenise-and-prefill a multimodal prompt (NPU sessions only).
    fn media_prefill(&mut self, prompt: &str, images: &[Vec<u8>]) -> Result<(usize, Vec<f32>)> {
        match self {
            Self::Candle(_) => Err(JoshuaError::InvalidRequest(
                "the candle path does not support multimodal input".to_string(),
            )),
            Self::Npu(session) => session
                .media_prefill(prompt, images)
                .map_err(JoshuaError::Inference),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PplWindowAction {
    UseFresh,
    Reset,
    Reload,
}

fn ppl_window_action(first_window: bool, supports_reset: bool) -> PplWindowAction {
    if first_window {
        PplWindowAction::UseFresh
    } else if supports_reset {
        PplWindowAction::Reset
    } else {
        PplWindowAction::Reload
    }
}

/// Result of a decode loop.
struct DecodeOutcome {
    response: String,
    n_decoded: u32,
    /// Tokens actually fed to the model during decode (KV-state delta).
    fed_tokens: Vec<u32>,
    decode_tps: f64,
    /// Wall time of the decode loop.
    decode_ms: f64,
    /// The configured stop sequence that ended generation, if any.
    stop_sequence: Option<String>,
    stop_type: StopType,
    stop_token: Option<u32>,
    /// Every generated token, in order.
    token_ids: Vec<u32>,
    /// Each generated token's log-probability, when the request asked.
    logprobs: Vec<crate::types::TokenLogprob>,
    reasoning_tokens: Option<u32>,
}

/// Why a generation ended — llama-server's `stop_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StopType {
    /// An end-of-sequence token, or one of the request's stop token ids.
    Eos,
    /// One of the request's stop strings.
    Word,
    /// A length cap: the request's `max_tokens`, the server's
    /// `--max-output-tokens`, or the end of the context window.
    Limit,
    /// The caller cancelled the generation.
    Cancelled,
}

impl StopType {
    /// The OpenAI `finish_reason`: `stop` for an end of sequence or a stop
    /// string, `length` for any cap (llama-server reports a generation that
    /// ended without either as `length` too).
    pub fn finish_reason(self) -> &'static str {
        match self {
            Self::Eos | Self::Word => "stop",
            Self::Limit | Self::Cancelled => "length",
        }
    }

    /// [`StopType::finish_reason`] for a chat answer that may have called
    /// tools (`has_calls`): `tool_calls` when the turn ended on its own,
    /// while a call cut off by a cap stays `length` (llama-server, vLLM).
    pub fn chat_finish_reason(self, has_calls: bool) -> &'static str {
        match self {
            Self::Eos | Self::Word if has_calls => "tool_calls",
            _ => self.finish_reason(),
        }
    }

    /// llama-server's `stop_type` string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eos => "eos",
            Self::Word => "word",
            Self::Limit => "limit",
            Self::Cancelled => "none",
        }
    }
}

/// A completed generation, including why and where it stopped.
///
/// The tuple-returning completion helpers on [`Engine`] are thin wrappers
/// around this type; callers that need to report Anthropic's
/// `stop_reason`/`stop_sequence` fields, cached prompt tokens or timings use
/// the `*_detailed` methods and the raw-prompt API.
#[derive(Debug, Clone)]
pub struct Completion {
    /// Generated text, with any matched stop sequence removed (unless the
    /// request kept it, `include_stop_str_in_output`).
    pub text: String,
    /// Token accounting for the request.  `prompt_tokens_details` carries
    /// the cached prompt tokens.
    pub usage: UsageInfo,
    /// Prefill throughput in tokens per second.
    pub prefill_tps: f64,
    /// Decode throughput in tokens per second.
    pub decode_tps: f64,
    /// The configured stop sequence that ended generation, if any
    /// (llama-server's `stopping_word`).
    pub stop_sequence: Option<String>,
    /// Why generation ended.
    pub stop_type: StopType,
    /// The request stop token id that ended generation (vLLM's
    /// `stop_reason`), if one did; `None` for the model's own EOS.
    pub stop_token: Option<u32>,
    /// Prompt tokens whose state was reused from an earlier request
    /// (llama-server's `tokens_cached`).
    pub cached_tokens: u32,
    /// llama-server-style prompt and generation timings.
    pub timings: Timings,
    /// The generated token ids (vLLM's `return_token_ids`).
    pub token_ids: Vec<u32>,
    /// Whether the prompt opened a reasoning block, so the output starts
    /// inside it (see [`crate::reasoning::ReasoningFormat::prompt_opens_reasoning`]).
    pub reasoning_open: bool,
    /// Generated tokens inside the model's reasoning, for models whose
    /// reasoning is tagged.
    pub reasoning_tokens: Option<u32>,
    /// Each generated token's log-probability, when
    /// [`GenerationOptions::logprobs`] asked for them.
    pub logprobs: Vec<crate::types::TokenLogprob>,
    /// Each prompt token's log-probability given the tokens before it,
    /// when [`GenerationOptions::prompt_logprobs`] asked for them: the
    /// prompt as generation saw it (templated, truncated).  Nothing
    /// predicts the first token, so its entry carries only the token and
    /// renderers write it as null.  Entries are placed in the prompt's text
    /// with special tokens left out ([`Engine::place_prompt`] places them
    /// otherwise).
    pub prompt_logprobs: Vec<crate::types::TokenLogprob>,
}

impl Completion {
    /// A completion holding `text`, for tests of response formatting.
    #[cfg(test)]
    pub(crate) fn for_tests(text: &str, stop_type: StopType) -> Self {
        Self {
            text: text.to_string(),
            ..Self::empty(stop_type)
        }
    }

    /// A generation that produced nothing.
    fn empty(stop_type: StopType) -> Self {
        Self {
            text: String::new(),
            usage: UsageInfo::default(),
            prefill_tps: 0.0,
            decode_tps: 0.0,
            stop_sequence: None,
            stop_type,
            stop_token: None,
            cached_tokens: 0,
            timings: Timings::default(),
            token_ids: Vec::new(),
            reasoning_open: false,
            reasoning_tokens: None,
            logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
        }
    }

    /// The OpenAI `finish_reason` (see [`StopType::finish_reason`]).
    pub fn finish_reason(&self) -> &'static str {
        self.stop_type.finish_reason()
    }

    /// Split into the historical `(text, usage, prefill_tps, decode_tps)`
    /// tuple shape.
    fn into_tuple(self) -> (String, UsageInfo, f64, f64) {
        (
            self.text,
            self.usage,
            self.prefill_tps,
            self.decode_tps,
        )
    }
}

/// One piece of a [`RawPrompt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptPart {
    /// Text, tokenized as it is (no chat template).
    Text(String),
    /// Token ids, used verbatim.
    Tokens(Vec<u32>),
}

/// A prompt for raw completion — no chat template — as text, token ids or
/// a mix of both (llama-server's `prompt` forms, vLLM's `prompt` and
/// `prompt_token_ids`).  See [`Engine::tokenize_prompt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawPrompt {
    /// The pieces, in order.
    pub parts: Vec<PromptPart>,
    /// Let the tokenizer add its special tokens (BOS) to a leading text
    /// part, as vLLM's `add_special_tokens` and llama-server do by default.
    pub add_special_tokens: bool,
}

impl RawPrompt {
    /// A text prompt, with the tokenizer's special tokens.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            parts: vec![PromptPart::Text(text.into())],
            add_special_tokens: true,
        }
    }

    /// A token-id prompt, used exactly as given.
    pub fn tokens(ids: impl Into<Vec<u32>>) -> Self {
        Self {
            parts: vec![PromptPart::Tokens(ids.into())],
            add_special_tokens: false,
        }
    }

    /// Text and token pieces in order; a leading text piece gets the
    /// tokenizer's special tokens.
    pub fn mixed(parts: Vec<PromptPart>) -> Self {
        Self {
            parts,
            add_special_tokens: true,
        }
    }

    /// Set [`RawPrompt::add_special_tokens`].
    pub fn with_special_tokens(mut self, add: bool) -> Self {
        self.add_special_tokens = add;
        self
    }
}

/// A chat rendered to its prompt text.
struct RenderedChat {
    text: String,
    /// Whether the tokenizer should still add special tokens (only the
    /// ChatML fallback needs them).
    add_special_tokens: bool,
    /// The format taught by the template that actually rendered this request.
    /// ChatML fallback explicitly teaches the generic Hermes format.
    tool_call_format: Option<crate::tools::ToolCallFormat>,
}

/// What [`Engine::complete_with`] generates from.
enum PromptSource<'a> {
    /// Prompt text to tokenize; `root_chars` marks the end of the shared
    /// chat head for the prefix cache (see [`Engine::prompt_root_chars`]).
    Text {
        text: &'a str,
        add_special_tokens: bool,
        root_chars: Option<usize>,
    },
    /// An already tokenized prompt.
    Tokens(Vec<u32>),
}

/// Where a streaming generation's output goes.
enum TextSink<'a> {
    /// Decoded text as it comes.
    Text(&'a mut (dyn FnMut(&str) + 'a)),
    /// The text split into reasoning and answer as it comes.
    Split(&'a mut (dyn FnMut(crate::reasoning::Split) + 'a)),
}

/// Default repetition-penalty window: the last this-many tokens are
/// penalised (see [`GenerationOptions::repeat_last_n`]).
const REP_WINDOW: usize = 64;

/// The most token sequences a request's `bad_words` may ban, and the most
/// tokens across them: vLLM's `VLLM_MAX_NUM_BAD_WORDS` and
/// `VLLM_MAX_BAD_WORDS_TOTAL_TOKENS` defaults.
const MAX_BAD_WORDS: usize = 128;
const MAX_BAD_WORD_TOKENS: usize = 1024;

/// The penalty window for `repeat_last_n` (-1 = the context window).
fn penalty_window(repeat_last_n: i32, n_ctx: usize) -> usize {
    match repeat_last_n {
        n if n < 0 => n_ctx,
        n => n as usize,
    }
}

/// A request's use of the separate draft model (see
/// [`crate::draft_model`]): the session, the decode context it drafts from,
/// and the penalty window extended with its drafts.
struct DraftModelState {
    session: crate::draft_model::DraftSession,
    /// The prompt followed by every emitted token.
    context: Vec<u32>,
    sampler: SamplingWorkspace,
    /// The penalty window extended with the tokens drafted so far.
    window: Vec<u32>,
    /// The penalty window's length.
    window_len: usize,
}

impl DraftModelState {
    fn new(session: crate::draft_model::DraftSession, context: &[u32], window_len: usize) -> Self {
        Self {
            session,
            context: context.to_vec(),
            sampler: SamplingWorkspace::default(),
            window: Vec::with_capacity(window_len.min(REP_WINDOW)),
            window_len,
        }
    }
}

/// Concrete stream decoder for the engine's tokenizer.
type TextDecodeStream<'a> = tokenizers::tokenizer::DecodeStream<
    'a,
    tokenizers::models::ModelWrapper,
    tokenizers::normalizers::NormalizerWrapper,
    tokenizers::pre_tokenizers::PreTokenizerWrapper,
    tokenizers::processors::PostProcessorWrapper,
    tokenizers::decoders::DecoderWrapper,
>;

/// Output text and repetition history for one decode loop.
struct DecodeText<'a> {
    response: String,
    /// Generated ids: the completion's token ids, and the whole buffer for
    /// byte-level fallback decoding.
    decoded_ids: Vec<u32>,
    /// Incremental byte-level decode state (see [`ByteWindowDecoder`]).
    byte_window: ByteWindowDecoder,
    /// Decoder state for ByteFallback, Metaspace and other explicit decoders.
    stream: TextDecodeStream<'a>,
    /// Sliding repetition-penalty window.
    recent_tokens: Vec<u32>,
    /// The window's length (0 turns the penalties off).
    window: usize,
    n_decoded: u32,
    /// How much of `response` (bytes) the latest token left as it was: the
    /// response before it, less any tail the token rewrote (a byte-level
    /// decode can complete a character across tokens).
    stable: usize,
}

impl<'a> DecodeText<'a> {
    /// Fresh state whose penalty window of `window` tokens is seeded with
    /// the tail of `seed`.
    fn new(seed: &[u32], tokenizer: &'a tokenizers::Tokenizer, window: usize) -> Self {
        Self {
            response: String::new(),
            decoded_ids: Vec::new(),
            byte_window: ByteWindowDecoder::default(),
            stream: tokenizer.decode_stream(false),
            recent_tokens: seed[seed.len().saturating_sub(window)..].to_vec(),
            window,
            n_decoded: 0,
            stable: 0,
        }
    }
}

/// Follows a tagged reasoning block (`<think>…</think>`) through the
/// generated token ids: counts the tokens inside it and, with a budget,
/// hands out the end tag to force once the budget is spent (vLLM's
/// `thinking_token_budget`, llama.cpp's reasoning budget).
struct ReasoningTracker<'a> {
    start: &'a [u32],
    end: &'a [u32],
    /// Inside the block now.
    inside: bool,
    /// The block has closed; nothing more to track.
    closed: bool,
    /// Tokens generated inside the block.
    count: u32,
    budget: Option<u32>,
    /// What to force when the budget runs out (an optional message, then
    /// the end tag); taken once.
    forced: Option<Vec<u32>>,
}

impl<'a> ReasoningTracker<'a> {
    fn new(
        start: &'a [u32],
        end: &'a [u32],
        open: bool,
        budget: Option<u32>,
        forced: Option<Vec<u32>>,
    ) -> Self {
        Self {
            start,
            end,
            inside: open,
            closed: false,
            count: 0,
            budget,
            forced,
        }
    }

    /// Record the newest token (the last of `generated`).
    fn observe(&mut self, generated: &[u32]) {
        if self.closed {
            return;
        }
        if self.inside {
            if generated.ends_with(self.end) {
                self.inside = false;
                self.closed = true;
            } else {
                self.count += 1;
            }
        } else if generated.ends_with(self.start) {
            self.inside = true;
        }
    }

    /// The tokens to force now, once: the budget is spent inside the block.
    fn take_forced(&mut self) -> Option<Vec<u32>> {
        if self.inside && self.budget.is_some_and(|b| self.count >= b) {
            return self.forced.take();
        }
        None
    }
}

/// Reports decoded text to a streaming caller without leaking a stop
/// sequence.  A tail as long as the longest stop sequence is withheld until
/// the sequence either completes (and is trimmed from `response`) or
/// decoding ends.
struct StreamGate {
    sent: usize,
    holdback: usize,
    /// Log-probabilities released along with their tokens' text.
    logprobs: Option<crate::types::LogprobSink>,
}

impl StreamGate {
    fn new(stop_sequences: &[String], logprobs: Option<crate::types::LogprobSink>) -> Self {
        Self {
            sent: 0,
            holdback: stop_sequences
                .iter()
                .map(String::len)
                .max()
                .unwrap_or(0),
            logprobs,
        }
    }

    /// Release every log-probability entry, text or not: decoding ended
    /// without a stop sequence trimming anything.
    fn release_all(&self) {
        if let Some(sink) = &self.logprobs {
            sink.release(usize::MAX);
        }
    }

    fn push(
        &mut self,
        response: &str,
        stopped: bool,
        on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) {
        let end = if stopped {
            response.len()
        } else {
            floor_char_boundary(response, response.len().saturating_sub(self.holdback))
        };
        self.emit_to(response, end, on_text);
    }

    fn finish(
        &mut self,
        response: &str,
        on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) {
        self.emit_to(response, response.len(), on_text);
    }

    fn emit_to(
        &mut self,
        response: &str,
        end: usize,
        on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) {
        let end = end.min(response.len());
        // Before the text goes out, so its caller finds the entries there.
        if let Some(sink) = &self.logprobs {
            sink.release(end);
        }
        if end <= self.sent {
            // A stop sequence can trim the response below text already sent
            // only if it is longer than the holdback, which `new` prevents.
            return;
        }
        if let Some(on_text) = on_text {
            on_text(&response[self.sent..end]);
        }
        self.sent = end;
    }
}

/// Largest char boundary at or below `index` (the standard-library
/// `floor_char_boundary` is still unstable).
fn floor_char_boundary(s: &str, mut index: usize) -> usize {
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// NPU backend state: the backend plus its circuit breaker.
struct NpuState {
    backend: Arc<dyn NpuBackend>,
    failures: AtomicU32,
    disabled: AtomicBool,
    /// The only place this engine runs generations (a remote pipeline):
    /// failures surface to the caller and never fall back to loading the
    /// model locally.
    exclusive: bool,
}

impl NpuState {
    /// Record a failure; disable the backend once the limit is reached.
    fn record_failure(&self, backend_name: &str, error: &str) {
        if self.exclusive {
            tracing::warn!("{backend_name} failure: {error}");
            return;
        }
        let failures = self.failures.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::warn!("NPU backend {backend_name} failure {failures}/{NPU_MAX_FAILURES}: {error}");
        if failures >= NPU_MAX_FAILURES && !self.disabled.swap(true, Ordering::Relaxed) {
            tracing::error!(
                "NPU backend {backend_name} disabled after {failures} failures; \
                 all requests will use the candle CPU/GPU path"
            );
        }
    }

    fn usable(&self) -> bool {
        self.exclusive || !self.disabled.load(Ordering::Relaxed)
    }
}

/// Whether the tokenizer at `path` uses a byte-level decoder.
///
/// Byte-level BPE tokenizers (DeepSeek-V2/V3, Kimi-K2, Qwen, ...) map raw
/// bytes through their own table and can split a multi-byte UTF-8 sequence
/// across two tokens, so generated text must be decoded from the whole
/// accumulated token buffer rather than one token at a time.  Detected from
/// the `decoder.type` in `tokenizer.json`; everything else (word-level,
/// decoder-less, BPE with explicit decoders) uses the fallback paths in `emit_token`.
fn tokenizer_is_byte_level(path: &std::path::Path) -> Result<bool, JoshuaError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| JoshuaError::ModelLoad(format!("tokenizer read failed: {e}")))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| JoshuaError::ModelLoad(format!("tokenizer parse failed: {e}")))?;
    Ok(matches!(
        value.pointer("/decoder/type").and_then(|v| v.as_str()),
        Some("ByteLevel")
    ))
}

/// Incremental decoder for byte-level tokenizers (GPT-2 style, where a
/// token's text is a byte-unicode string and may be a *lone* byte).
///
/// Byte-level BPE splits multi-byte UTF-8 across token boundaries — a single
/// generated token can carry one raw byte (e.g. DeepSeek's vocab entries
/// `¡`..`ÿ`), so byte state must survive across tokens.  Re-decoding the
/// whole accumulated buffer every step did that at O(n²) in output length;
/// instead keep only a small trailing window:
///
/// * within a window whose boundary does not split a codepoint, decoding is
///   per-character, so a prefix-stable extension adds exactly the suffix a
///   whole-buffer decode would add;
/// * whenever stability breaks, fall back to one whole-buffer decode of all
///   ids so far — reproducing the previous behaviour verbatim.
///
/// A codepoint spans at most 4 bytes, so an 8-token window always contains
/// every not-yet-final byte.
#[derive(Default)]
struct ByteWindowDecoder {
    tail: Vec<u32>,
    tail_text: String,
}

impl ByteWindowDecoder {
    const WINDOW: usize = 8;

    /// Feed one token, returning the updated output text (`response`) and
    /// how many of its leading bytes the token left unchanged.
    fn push(
        &mut self,
        tokenizer: &Tokenizer,
        token: u32,
        response: String,
        all_ids: &[u32],
    ) -> Result<(String, usize)> {
        let decode = |ids: &[u32]| -> Result<String> {
            tokenizer
                .decode(ids, false)
                .map_err(|e| JoshuaError::Inference(e.to_string()))
        };

        self.tail.push(token);
        let new_text = decode(&self.tail)?;
        let (response, stable) = if new_text.starts_with(&self.tail_text) {
            // Stable extension: append just the new suffix.
            let mut response = response;
            let stable = response.len();
            response.push_str(&new_text[self.tail_text.len()..]);
            (response, stable)
        } else {
            // A codepoint completed across the boundary: take the oracle.
            let new = decode(all_ids)?;
            let common = response
                .bytes()
                .zip(new.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            let stable = floor_char_boundary(&new, common);
            (new, stable)
        };
        self.tail_text = new_text;

        if self.tail.len() > Self::WINDOW {
            // Slide.  `response` already holds every decoded byte — the head
            // token's text was appended when it was pushed — so sliding only
            // shrinks the window to keep future steps cheap; appending here
            // would duplicate output (and slicing `tail_text` at a byte
            // offset could split a codepoint).  Just refresh the window text
            // to match the shrunken window.
            let shrunk = decode(&self.tail[1..])?;
            self.tail.remove(0);
            self.tail_text = shrunk;
        }
        Ok((response, stable))
    }
}

impl Engine {
    /// Load a GGUF model or an SLLM descriptor.
    ///
    /// `model_path` can be either the path to a `.gguf` file or a directory
    /// that contains one. A `tokenizer.json` must exist beside a GGUF file;
    /// SLLM descriptors use the worker's native context window.
    pub fn new(model_path: impl AsRef<Path>) -> Result<Self> {
        Self::with_options(model_path, EngineOptions::default())
    }

    /// Load a GGUF model or SLLM descriptor with the supplied context size.
    pub fn with_n_ctx(model_path: impl AsRef<Path>, n_ctx: u32) -> Result<Self> {
        Self::with_options(model_path, EngineOptions::with_n_ctx(n_ctx))
    }

    /// Load a GGUF model or SLLM descriptor with full [`EngineOptions`].
    pub fn with_options(model_path: impl AsRef<Path>, options: EngineOptions) -> Result<Self> {
        crate::moe::cache_aware::log_setting(options.cache_aware_routing);
        if options.kv_cache_type.is_compressed() {
            tracing::info!(
                kv_cache_type = %options.kv_cache_type,
                "compressed KV cache on (CPU attention caches; outputs may change slightly)"
            );
        }
        let raw_path = if model_path.as_ref().is_dir() {
            find_model_in_dir_excluding(model_path.as_ref(), options.ple_path.as_deref())?
        } else {
            model_path.as_ref().to_path_buf()
        };
        if is_sllm_path(&raw_path) {
            let backend = crate::sllm::SllmBackend::load(&raw_path)?;
            return Self::with_sllm_backend(raw_path, options, backend);
        }
        let n_ctx = options.resolved_n_ctx();
        let pin_hot_experts = options.pin_hot_experts;
        let expert_cache_auto = options.expert_cache_auto;
        let prefill_chunk = match options.prefill_chunk {
            0 => DEFAULT_PREFILL_CHUNK,
            n => n,
        };
        let prefill_budget = Duration::from_millis(options.prefill_budget_ms);
        let prefill_cost = Mutex::new(crate::prefill_cost::PrefillCostModel::new(
            crate::prefill_cost::MIN_CHUNK,
            prefill_chunk,
        ));
        let prefix_checkpoints = options
            .prefix_checkpoints
            .unwrap_or(crate::native_session::DEFAULT_PREFIX_CHECKPOINTS);
        let prefix_cache_bytes = options
            .prefix_cache_bytes
            .unwrap_or_else(|| auto_prefix_cache_bytes(crate::placement::available_ram_bytes()));
        let prefix_cache_root_min = options
            .prefix_cache_root_min
            .unwrap_or(DEFAULT_PREFIX_CACHE_ROOT_MIN)
            .max(1);
        // A model loaded as larger than RAM faults its routed experts in on
        // demand; only then is a speculative expert prefetch worth its advice
        // calls (on a resident model every hint would be a no-op syscall).
        let predict_experts = options.pin_hot_weights || options.lazy_weights;
        // Resolve the actual .gguf file path.
        let gguf_path = raw_path;

        tracing::info!("Loading model from {:?}", gguf_path);

        // Locate tokenizer.json in the same directory as the GGUF file (or under
        // `tokenizer-compat/tokenizer.json`, as Qwen4-35B-A3B ships it).
        let model_dir = gguf_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let tokenizer_path = resolve_tokenizer_path(&model_dir)?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| JoshuaError::ModelLoad(format!("tokenizer load failed: {e}")))?;
        let byte_level_decode = tokenizer_is_byte_level(&tokenizer_path)?;
        // Map the GGUF file into memory using the configured backing.
        //
        // Whole-model prefetch alone must not also set MADV_RANDOM on
        // experts: the kernel can cap WILLNEED at its readahead window.
        let hot_pinning = options.pin_hot_weights || options.mlock_hot_weights != MlockMode::Off;
        let (mmap, model_file) = map_model(
            &gguf_path,
            options.huge_pages,
            options.lazy_weights,
            options.mmap,
            hot_pinning,
            options.prefetch_whole_model,
        )?;
        let anon_copy =
            matches!(options.huge_pages, HugePages::Explicit(_)) && !options.lazy_weights;
        crate::numa::report_mapping(&mmap, (!anon_copy).then_some(&model_file));
        // Explicit huge pages copy the model into anonymous RAM — there is no
        // file to prefetch from, so drop the handle.  With `lazy_weights` the
        // copy is skipped and the mapping stays file-backed, so keep it.
        let model_file = if anon_copy {
            None
        } else {
            Some(Arc::new(model_file))
        };

        // Read GGUF metadata once to validate the architecture up front and
        // extract EOS token IDs.  The tolerant reader keeps dtypes candle
        // cannot represent (IQ2_XXS, I32, MXFP4), so files using them reach
        // arch detection instead of dying on the first unknown dtype.
        let gguf = read_gguf_header(&mmap)
            .map_err(|e| JoshuaError::ModelLoad(format!("GGUF read failed: {e}")))?;

        // The raw header keeps every tensor's dtype id, so tensors in dtypes
        // candle cannot name (IQ2_XXS, I32, MXFP4, IQ4_NL, IQ4_XS) are still
        // classified into the dense / routed-expert split that hot-weight
        // pinning and the expert placement below both need; the projected
        // `Content` above drops them.
        let primary_raw = crate::gguf_ext::read_header(&mut Cursor::new(&mmap[..]))
            .map_err(|e| JoshuaError::ModelLoad(format!("GGUF header re-read failed: {e}")))?;
        // Check the layout against the file's own length, not the mapping's:
        // the mapping is rounded up to a page, and a tensor cut short inside
        // that last page would otherwise read its missing bytes as zeros.
        let file_len = std::fs::metadata(&gguf_path)
            .map_err(|e| JoshuaError::ModelLoad(format!("stat of GGUF file failed: {e}")))?
            .len();
        primary_raw
            .validate_shard_layout(file_len)
            .map_err(|e| JoshuaError::ModelLoad(format!("GGUF layout check failed: {e}")))?;

        // Open any sibling split-GGUF shards (`split.count > 1`) and/or an
        // explicit `--ple` engram sidecar.
        let mut total_file_len = file_len;
        let mut extra_shards: Vec<(Arc<Mmap>, Arc<File>, crate::gguf_ext::GgufHeader, bool)> =
            Vec::new();
        let mut missing_shard2_for_ple = false;
        let split_info = primary_raw.split_info();
        if let Some(split) = split_info {
            if split.no != 0 {
                return Err(JoshuaError::ModelLoad(format!(
                    "GGUF layout check failed: {:?} is part {} of a {}-part split GGUF; \
                     pass part 1 (`*-00001-of-{:05}.gguf`) instead",
                    gguf_path,
                    split.no + 1,
                    split.count,
                    split.count
                )));
            }
            let siblings = crate::gguf_ext::sibling_split_paths(&gguf_path, split.count)
                .map_err(|e| JoshuaError::ModelLoad(format!("split GGUF discovery failed: {e}")))?;
            for (idx, sibling_path) in siblings.into_iter().enumerate() {
                let part_no = (idx + 1) as u32;
                if !sibling_path.exists() {
                    // Unsloth's Qwen4-35B-A3B layout puts `per_layer_token_embd`
                    // alone in shard 2 of 2 so users can download shard 1 + a
                    // chosen `--ple` sidecar without shard 2.
                    if split.count == 2 && part_no == 1 && options.ple_path.is_some() {
                        tracing::info!(
                            "split shard 2 ({:?}) absent on disk; satisfying PLE from --ple {:?}",
                            sibling_path,
                            options.ple_path.as_ref().unwrap()
                        );
                        missing_shard2_for_ple = true;
                        continue;
                    }
                    return Err(JoshuaError::ModelLoad(format!(
                        "missing split GGUF part {} of {}: {:?}",
                        part_no + 1,
                        split.count,
                        sibling_path
                    )));
                }
                let (s_mmap, s_file, s_raw, s_len) = map_and_validate_extra_shard(&sibling_path)?;
                match s_raw.split_info() {
                    Some(si) if si.no == part_no && si.count == split.count => {}
                    other => {
                        return Err(JoshuaError::ModelLoad(format!(
                            "split GGUF shard {:?} has unexpected split metadata {:?} \
                             (expected split.no={part_no}, split.count={})",
                            sibling_path, other, split.count
                        )));
                    }
                }
                total_file_len = total_file_len.saturating_add(s_len);
                extra_shards.push((s_mmap, s_file, s_raw, false));
            }
        }
        // Validate the original split shard set's tensor count BEFORE applying
        // `--ple` overrides so a sidecar that adds or removes the optional
        // `per_layer_token_embd.scale` scalar is never rejected against the
        // original split's `split.tensors.count`.
        let base_merged = if extra_shards.is_empty() {
            primary_raw.clone()
        } else {
            let split_refs: Vec<(&crate::gguf_ext::GgufHeader, bool)> = extra_shards
                .iter()
                .map(|(_, _, h, ov)| (h, *ov))
                .collect();
            crate::gguf_ext::merge_shard_headers(&primary_raw, &split_refs)
                .map_err(|e| JoshuaError::ModelLoad(format!("GGUF shard merge failed: {e}")))?
        };
        if let Some(expected) = split_info.and_then(|s| s.tensors_count) {
            let got = base_merged.tensors.len() as u64;
            if missing_shard2_for_ple {
                // Shard 2 of a 2-part split holds the PLE table (1 tensor, or 2
                // with `per_layer_token_embd.scale`) that `--ple` replaces.
                let missing = expected.saturating_sub(got);
                let ok = !base_merged.tensors.contains_key("per_layer_token_embd.weight")
                    && (missing == 1 || missing == 2);
                if !ok {
                    return Err(JoshuaError::ModelLoad(format!(
                        "split GGUF tensor count mismatch: part 1 has {got} tensors and \
                         split.tensors.count={expected}, so missing part 2 cannot be \
                         satisfied by --ple alone"
                    )));
                }
            } else if got != expected {
                return Err(JoshuaError::ModelLoad(format!(
                    "split GGUF tensor count mismatch: loaded {got} tensors across shards, \
                     expected split.tensors.count={expected}"
                )));
            }
        }
        let raw = if let Some(ple_path) = &options.ple_path {
            let (p_mmap, p_file, p_raw, p_len) = map_and_validate_extra_shard(ple_path)?;
            if !p_raw.tensors.contains_key("per_layer_token_embd.weight") {
                return Err(JoshuaError::ModelLoad(format!(
                    "--ple file {:?} does not contain `per_layer_token_embd.weight`",
                    ple_path
                )));
            }
            if let Some(non_ple) = p_raw
                .tensors
                .keys()
                .find(|k| !crate::gguf_ext::is_ple_tensor(k))
            {
                tracing::warn!(
                    "--ple sidecar {:?} contains non-PLE tensor `{non_ple}`; ignoring all non-PLE entries",
                    ple_path
                );
            }
            tracing::info!("Attaching --ple engram sidecar from {:?}", ple_path);
            total_file_len = total_file_len.saturating_add(p_len);
            let merged =
                crate::gguf_ext::merge_shard_headers(&base_merged, &[(&p_raw, true)])
                    .map_err(|e| JoshuaError::ModelLoad(format!("GGUF shard merge failed: {e}")))?;
            extra_shards.push((p_mmap, p_file, p_raw, true));
            merged
        } else {
            base_merged
        };
        let gguf_facts = crate::model_info::GgufFacts::from_header(&raw, total_file_len);

        // Prefetch and/or lock the always-touched weights, and advise random
        // access on routed experts, when requested.
        if hot_pinning || options.prefetch_whole_model {
            if matches!(options.huge_pages, HugePages::Explicit(_)) {
                tracing::warn!(
                    "ignoring hot-weight pinning and whole-model prefetch: explicit huge pages \
                     already copy the whole model into anonymous RAM, so every range is \
                     resident. Use --huge-pages transparent (or none) for either to matter."
                );
            } else if hot_pinning {
                // Collect all non-PLE shards so `--mlock-weight-budget` and
                // `RLIMIT_MEMLOCK` are enforced across the whole model rather
                // than per shard.
                let mut pin_targets: Vec<(&Mmap, &crate::gguf_ext::GgufHeader)> =
                    vec![(&mmap, &primary_raw)];
                for (s_mmap, _, s_raw, is_ple_override) in &extra_shards {
                    let ple_only = *is_ple_override
                        || s_raw
                            .tensors
                            .keys()
                            .all(|k| crate::gguf_ext::is_ple_tensor(k));
                    if !ple_only {
                        pin_targets.push((s_mmap, s_raw));
                    }
                }
                apply_hot_weight_pinning_shards(
                    &pin_targets,
                    options.pin_hot_weights && !options.prefetch_whole_model,
                    options.mlock_hot_weights,
                    options.mlock_weight_budget_bytes,
                )?;
            }
        }
        let extra_mmaps: Vec<(Arc<Mmap>, Option<Arc<File>>, bool)> = extra_shards
            .into_iter()
            .map(|(m, f, _, ov)| (m, Some(f), ov))
            .collect();

        // The API identifier is the file stem — the documented contract on
        // `model_name` (see the field and accessor docs) — so clients keyed
        // on it see no change.  The model's own `general.name` is sanitized
        // (model-supplied metadata is attacker-controlled) and used only for
        // the operator log line below.
        let model_name = gguf_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let display_name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.to_string().ok().cloned())
            .and_then(|s| sanitize_model_name(&s))
            .unwrap_or_else(|| model_name.clone());

        // Defer architectures candle cannot load (e.g. `deepseek4`) instead of
        // failing construction: an NPU backend may still serve them.  The
        // reason is remembered and returned by `load_model` when the candle
        // path is actually needed.
        let (arch, arch_error) = match Architecture::detect(&gguf.metadata) {
            Ok(arch) => (Some(arch), None),
            Err(e) => {
                tracing::warn!("{e} (continuing; an NPU backend may still serve this model)");
                (None, Some(e))
            }
        };
        if !extra_mmaps.is_empty() {
            if let Some(a) = arch.filter(|a| !a.is_native() || a.is_deepseek4()) {
                return Err(JoshuaError::ModelLoad(format!(
                    "{} does not support multi-part split GGUFs yet; merge the parts first with \
                     `llama-gguf-split --merge <first part> <output>`",
                    a.display_name()
                )));
            }
        }

        // Speculative decoding is per-architecture: it needs a verification
        // pass (all-position logits) plus a KV rollback past the rejected
        // draft tokens.  The loaded instance is re-checked at decode time;
        // this static check is what keeps the flag from being silently
        // ignored — an unsupported request warns here, decoding proceeds
        // plainly, and the effective configuration (`speculative_config`)
        // reads back `None`.
        let speculative = match (options.speculative, arch) {
            (Some(config), Some(arch)) => match arch.unsupported_speculative_reason() {
                Some(reason) => {
                    tracing::warn!(
                        "--speculative requested, but speculative decoding is not available on \
                         {}: {reason}; the flag is ignored for this model",
                        arch.display_name(),
                    );
                    None
                }
                None => Some(SpeculativeConfig::normalized(config)),
            },
            (Some(_), None) => {
                tracing::warn!(
                    "--speculative requested, but no candle loader was detected for this model \
                     (unsupported architecture or NPU-only); the flag is ignored"
                );
                None
            }
            (None, _) => None,
        };

        let eos_token_ids = extract_eos_ids(&gguf, &tokenizer);
        let special_tokens = crate::template::special_token_strings(&tokenizer);
        let chat_template = extract_chat_template(&gguf, &tokenizer);
        let template_tokens = (
            token_str_from_metadata(&gguf, "tokenizer.ggml.bos_token_id", &tokenizer)
                .unwrap_or_default(),
            token_str_from_metadata(&gguf, "tokenizer.ggml.eos_token_id", &tokenizer)
                .unwrap_or_default(),
        );
        let (reasoning_format, reasoning_tags) =
            detect_reasoning(chat_template.as_ref().map(ChatTemplate::source), &tokenizer);
        let gguf_sampling = crate::sampling::SamplingOverrides::from_gguf(&gguf.metadata);
        if !gguf_sampling.is_empty() {
            tracing::info!("GGUF recommends sampling settings: {gguf_sampling:?}");
        }
        let fim = crate::fim::FimTokens::from_gguf(&gguf.metadata, &|t| tokenizer.token_to_id(t));
        let target_vocab = crate::draft_model::gguf_tokens(&gguf.metadata);
        let device = resolve_device(options.backend)?;
        #[cfg(feature = "sycl")]
        let qwen_b50_shape = crate::auto_placement::validated_b50_qwen_shape(&raw, n_ctx as usize, prefill_chunk);
        #[cfg(feature = "sycl")]
        let profile_budget_fits = options.device_memory_budget.is_none_or(|budget| {
            crate::placement::dense_set_fits(device_weight_bytes(&raw, arch).dense_lower,
                crate::placement::DEVICE_PLACEMENT_HEADROOM, budget)
        });
        #[cfg(feature = "sycl")]
        let device = if qwen_b50_shape && matches!(options.backend, ComputeBackend::Auto)
            && profile_budget_fits
            && options.dense_placement != crate::placement::DensePlacement::Cpu
            && (options.dense_placement != crate::placement::DensePlacement::Auto
                || crate::auto_placement::probe_enabled(options.skip_placement_bench)) {
            device::prefer_validated_qwen_sycl(device)
        } else { device };
        #[cfg(feature = "sycl")]
        let validated_sycl_qwen = qwen_b50_shape && device::validated_b50_sycl(&device);
        #[cfg(not(feature = "sycl"))]
        let validated_sycl_qwen = false;

        // Memory placement on an accelerator: where the routed experts live,
        // and how many full weight copies the device can hold for the
        // architectures whose sessions cannot share one.
        let device_budget = options
            .device_memory_budget
            .or_else(|| crate::placement::device_memory_info(&device).map(|(free, _)| free));
        // Device footprint of the dense and routed-expert sets, as the
        // loaders leave them resident on the *resolved* device (see
        // `device_weight_bytes`).  The dense set comes as two bounds: the
        // lower one assumes every tensor whose residency is not known for
        // certain stays quantized, the upper one assumes it is dequantized
        // to f32.  A hard refusal to load needs certainty, so it uses the
        // lower bound; the soft decisions (expert placement, per-session
        // caps) err on the safe side with the upper bound.
        let footprint = device_weight_bytes(&raw, arch);
        // Whether the dense set can live on the device at all.  It is the
        // same test the hard refusal below applies, so an `Auto` placement
        // can never pick a device that would then reject the model: expert
        // placement cannot shrink the dense set, and `--expert-placement
        // cpu` is the documented remedy for a model too large for the card
        // (#176).  Without a budget or a candle loader nothing is known, and
        // the gate stays open.
        let dense_fits = match (device_budget, arch) {
            (Some(budget), Some(_)) => crate::placement::dense_set_fits(
                footprint.dense_lower,
                crate::placement::DEVICE_PLACEMENT_HEADROOM,
                budget,
            ),
            _ => true,
        };
        let dense_device_bytes = footprint.dense_upper;
        let expert_device_bytes = footprint.experts;
        let expert_bytes = expert_device_bytes;
        // Architectures whose loader keeps the experts on the CPU no matter
        // what (deepseek4 off OpenCL, or any native loader whose routed experts
        // use a raw GGUF dtype such as IQ4_XS/IQ3_S/MXFP4 that runs through
        // `split_raw_experts` on CPU) are resolved as host placement so the
        // device accounting below matches what the loader actually uploads.
        let raw_routed_experts = arch.is_some_and(|a| a.is_native() && !a.is_deepseek4())
            && has_raw_routed_experts(&raw);
        let experts_host_only =
            arch.is_some_and(|a| a.experts_always_on_host_for(&device)) || raw_routed_experts;
        let requested_placement = if experts_host_only {
            if !device.is_cpu() && options.expert_placement == ExpertPlacement::Device {
                tracing::info!(
                    "expert placement `device` requested, but this architecture always keeps its \
                     routed experts in host RAM; only the dense set goes to the device"
                );
            }
            ExpertPlacement::Host
        } else {
            options.expert_placement
        };
        let placement = crate::placement::resolve_expert_placement(
            requested_placement,
            crate::placement::DeviceProfile {
                is_cpu: device.is_cpu(),
                dense_only: device.is_opencl() || device.is_vulkan() || device.is_sycl_cpu(),
                free_bytes: device_budget,
            },
            dense_device_bytes,
            expert_device_bytes,
            crate::placement::DEVICE_PLACEMENT_HEADROOM,
        );
        let mut expert_device = match placement {
            crate::placement::ResolvedPlacement::Host => Device::Cpu,
            crate::placement::ResolvedPlacement::Device => device.clone(),
        };
        // Where the dense set runs.  A real accelerator (fast GEMM) wants dense
        // on-device; a weak iGPU / software OpenCL-Vulkan path is far slower
        // than CPU-BLAS and wants dense on the CPU.  `Auto` (the default)
        // runs a quick probe and picks by measured throughput; an explicit
        // `Device` / `Cpu` request is honoured as-is.  The same probe gates
        // the auto-engaged VRAM expert cache (#110) on the device's decode
        // throughput, so the bench runs once when either decision wants it.
        let cache_capable = arch.is_some_and(|a| a.device_experts_are_a_cache(&device));
        let cache_candidate = !device.is_cpu()
            && matches!(
                options.device_expert_cache,
                crate::placement::VramExpertCache::Unset
            )
            && requested_placement == ExpertPlacement::Auto
            && placement == crate::placement::ResolvedPlacement::Host
            && cache_capable;
        let validated_dense = validated_sycl_qwen && dense_fits
            && options.dense_placement == crate::placement::DensePlacement::Auto
            && crate::auto_placement::probe_enabled(options.skip_placement_bench);
        let dense_probe = !validated_dense && !device.is_cpu()
            && options.dense_placement == crate::placement::DensePlacement::Auto
            && crate::auto_placement::probe_enabled(options.skip_placement_bench);
        let bench = if dense_probe || (cache_candidate && crate::auto_placement::probe_enabled(options.skip_placement_bench))
        {
            let bench = crate::auto_placement::benchmark(&device);
            tracing::info!(
                "dense placement probe: device decode {:.1} GFLOPS / prefill {:.1}; \
                 cpu decode {:.1} GFLOPS / prefill {:.1}; decode speedup {:.2}x / prefill {:.2}x",
                bench.dev_decode_gflops,
                bench.dev_prefill_gflops,
                bench.cpu_decode_gflops,
                bench.cpu_prefill_gflops,
                bench.decode_speedup(),
                bench.prefill_speedup(),
            );
            Some(bench)
        } else {
            None
        };
        let resolved_dense = if validated_dense {
            tracing::info!("dense placement: validated B50 Qwen3-8B Q4_K_M SYCL profile");
            crate::placement::ResolvedDense::Device
        } else if dense_probe {
            crate::auto_placement::recommend_dense(
                options.dense_placement,
                bench.as_ref().expect("the dense probe ran the bench"),
                false,
                dense_fits,
            )
        } else {
            crate::auto_placement::resolve_dense_without_probe(
                options.dense_placement,
                device.is_cpu(),
                dense_fits,
            )
        };
        let mut dense_device = match resolved_dense {
            crate::placement::ResolvedDense::Device => device.clone(),
            crate::placement::ResolvedDense::Cpu => Device::Cpu,
        };
        // Dense-only loaders still validate the expert-device argument. Keep
        // it with dense when there is no routed pool to place separately.
        if expert_bytes == 0 {
            expert_device = dense_device.clone();
        } else if expert_device_follows_cpu_dense(
            dense_device.is_cpu(),
            expert_device.is_cpu(),
            expert_bytes,
            cache_capable,
        ) {
            tracing::info!(
                "dense weights placed on CPU; moving routed experts from {:?} to CPU \
                 because this architecture requires routed experts on the model device or CPU",
                expert_device,
            );
            expert_device = Device::Cpu;
        }
        // A dense set placed on the device cannot be shrunk by any expert
        // placement, so a budget it does not fit is refused here, with the
        // numbers, rather than deferred to an out-of-memory upload on the
        // first request.  Only for architectures the candle path loads: a
        // model candle cannot load (`arch == None`) allocates nothing on the
        // device and may still be served by an NPU backend attached after
        // construction, so its deferred `arch_error` path is left alone.
        if !dense_device.is_cpu() && arch.is_some() {
            if let Some(budget) = device_budget {
                if !crate::placement::dense_set_fits(
                    footprint.dense_lower,
                    crate::placement::DEVICE_PLACEMENT_HEADROOM,
                    budget,
                ) {
                    return Err(JoshuaError::ModelLoad(format!(
                        "the model's dense set (at least {:.2} GiB on {:?}, plus {:.1} GiB headroom) does not fit \
                         the device memory budget of {:.2} GiB ({}). Expert placement can only move \
                         the routed experts off the device; run with --device cpu or --dense-placement cpu, \
                         free device memory, or raise --vram-budget if the budget was set by hand.",
                        footprint.dense_lower as f64 / 2f64.powi(30),
                        device,
                        crate::placement::DEVICE_PLACEMENT_HEADROOM as f64 / 2f64.powi(30),
                        budget as f64 / 2f64.powi(30),
                        if options.device_memory_budget.is_some() {
                            "--vram-budget"
                        } else {
                            "probed free memory"
                        },
                    )));
                }
            }
        }
        // The KV reserve must cover a live session at the configured context:
        // the full-context KV/indexer state plus one prefill chunk's dense
        // attention workspace, which scales with prefill_chunk x n_ctx and is
        // what the auto cache used to squeeze out of the card (a 1024-token
        // chunk at a 4k context needs ~1.25 GiB on Qwen4, against the 1 GiB
        // floor the cache left).  Non-Qwen headers keep the floor.
        let geometry = crate::placement::session_device_geometry(&raw);
        let session_reserve = crate::placement::session_device_reserve_bytes(
            geometry,
            prefill_chunk as u64,
            n_ctx as u64,
            DEVICE_KV_RESERVE_BYTES,
        );
        let explicit_cache_device = match options.device_expert_cache_backend {
            Some(cb) => {
                let candidate = if backend_matches_device(cb, &device) {
                    device.clone()
                } else {
                    resolve_device(cb)?
                };
                if candidate.is_cpu() || candidate.is_sycl_cpu() {
                    return Err(JoshuaError::ModelLoad(
                        "--expert-cache-device requires an accelerator GPU, not CPU".into(),
                    ));
                }
                if same_physical_device(&candidate, &dense_device) {
                    None
                } else {
                    Some(candidate)
                }
            }
            None => None,
        };
        let (
            dense_on_cpu_from_cache,
            expert_on_device_from_cache,
            device_expert_cache,
            cache_plan_log,
        ) = if let Some(cd) = &explicit_cache_device {
            let shares_main_device = same_physical_device(cd, &device);
            let cache_dev_budget = if shares_main_device {
                device_budget
            } else {
                crate::placement::device_memory_info(cd).map(|(free, _)| free)
            };
            let free_memory_measured = (shares_main_device && options.device_memory_budget.is_some())
                || crate::placement::device_reports_free_memory(cd);
            let qwen_host_cache_capable = expert_bytes > 0
                && arch.is_some_and(|a| a.is_qwen_loader())
                && expert_device.is_cpu()
                && crate::quantized_qwen::supports_whole_expert_cache(&raw, cd);
            let budget = resolve_secondary_cache_plan(
                qwen_host_cache_capable,
                cache_dev_budget,
                free_memory_measured,
                options.device_expert_cache,
            )?;
            if let Some(b) = budget {
                tracing::info!(
                    "vram-expert-cache on secondary device {cd:?}: {:.2} GiB (budget {:?}, free_measured={free_memory_measured})",
                    b as f64 / 2f64.powi(30),
                    cache_dev_budget.map(|v| format!("{:.2} GiB", v as f64 / 2f64.powi(30))),
                );
            } else if !qwen_host_cache_capable {
                tracing::warn!(
                    "--expert-cache-device {cd:?} requested, but this model has no uploadable whole-expert Qwen cache layers on {cd:?}; keeping experts on host"
                );
            } else if !free_memory_measured
                && matches!(
                    options.device_expert_cache,
                    crate::placement::VramExpertCache::Auto
                        | crate::placement::VramExpertCache::Unset
                )
            {
                tracing::warn!(
                    "--expert-cache-device {cd:?} cannot probe live free VRAM; pass an explicit \
                     --vram-expert-cache <MiB> budget to enable it"
                );
            }
            (false, false, budget, None)
        } else {
            let qwen4_cuda_cache_capable = arch.is_some_and(|a| a.is_qwen_loader())
                && dense_device.is_cuda()
                && expert_device.is_cpu()
                && crate::quantized_qwen::supports_gate_up_cache(&raw);
            let qwen_host_cache_capable = expert_bytes > 0
                && arch.is_some_and(|a| a.is_qwen_loader())
                && !dense_device.is_cpu()
                && !dense_device.is_sycl_cpu()
                && expert_device.is_cpu()
                && crate::quantized_qwen::supports_whole_expert_cache(&raw, &dense_device);
            let cache_plan = resolve_vram_cache_placement(&VramCachePlacementInput {
                requested_placement,
                placement,
                cache_capable,
                qwen4_cuda_cache_capable,
                qwen_host_cache_capable,
                dense_on_cpu: dense_device.is_cpu(),
                expert_on_cpu: expert_device.is_cpu(),
                expert_bytes,
                dense_upper: footprint.dense_upper,
                device_budget,
                device_budget_explicit: options.device_memory_budget.is_some(),
                session_reserve,
                probe_decode_speedup: bench.as_ref().map(|b| b.decode_speedup()),
                setting: options.device_expert_cache,
            })?;
            (
                cache_plan.dense_on_cpu,
                cache_plan.expert_on_device,
                cache_plan.device_expert_cache,
                Some(cache_plan),
            )
        };
        if let Some(cache_plan) = cache_plan_log.as_ref() {
            log_primary_cache_plan(
                options.device_expert_cache,
                cache_plan,
                &device,
                footprint.dense_upper,
                device_budget,
                bench.as_ref().map(|b| b.decode_speedup()),
            );
        }
        if dense_on_cpu_from_cache {
            dense_device = Device::Cpu;
        }
        if expert_on_device_from_cache {
            expert_device = device.clone();
        }
        if expert_device_follows_cpu_dense(
            dense_device.is_cpu(),
            expert_device.is_cpu(),
            expert_bytes,
            cache_capable,
        ) {
            expert_device = Device::Cpu;
        }
        let overflow_cache = match options.overflow_expert_cache_backend {
            Some(sel) => {
                let candidate = resolve_overflow_device(
                    sel,
                    &device,
                    &dense_device,
                    explicit_cache_device.as_ref(),
                )?;
                let overflow_capable = device_expert_cache.is_some_and(|b| b > 0)
                    && expert_bytes > 0
                    && arch.is_some_and(|a| a.is_qwen_loader())
                    && expert_device.is_cpu()
                    && crate::quantized_qwen::supports_whole_expert_cache(&raw, &candidate);
                let ov_budget_info =
                    crate::placement::device_memory_info(&candidate).map(|(free, _)| free);
                let ov_free_measured = crate::placement::device_reports_free_memory(&candidate);
                let ov_budget = resolve_secondary_cache_plan(
                    overflow_capable,
                    ov_budget_info,
                    ov_free_measured,
                    options.overflow_expert_cache,
                )?;
                if let Some(b) = ov_budget {
                    let drop_host_pages = if model_file.is_none() {
                        if matches!(
                            std::env::var("JOSHUA_EXPERT_HOST_PAGES").as_deref(),
                            Ok("drop") | Ok("1")
                        ) {
                            tracing::warn!(
                                "JOSHUA_EXPERT_HOST_PAGES=drop ignored for anonymous huge-page mapping \
                                 (MADV_DONTNEED would discard model weights)"
                            );
                        }
                        false
                    } else {
                        match std::env::var("JOSHUA_EXPERT_HOST_PAGES").as_deref() {
                            Ok("keep") | Ok("0") => false,
                            Ok("drop") | Ok("1") => true,
                            _ => crate::placement::host_ram_overcommitted_for_experts(
                                expert_bytes,
                                device_expert_cache.unwrap_or(0),
                                crate::placement::available_ram_bytes(),
                            ),
                        }
                    };
                    tracing::info!(
                        "overflow VRAM expert cache on {candidate:?}: {:.2} GiB (budget {:?}, free_measured={ov_free_measured}, tier_order={:?}, drop_host_pages={drop_host_pages})",
                        b as f64 / 2f64.powi(30),
                        ov_budget_info.map(|v| format!("{:.2} GiB", v as f64 / 2f64.powi(30))),
                        options.overflow_tier_order,
                    );
                    Some(crate::model::OverflowCacheSpec {
                        device: candidate,
                        budget_bytes: b,
                        tier_order: options.overflow_tier_order,
                        drop_host_pages,
                        skip_probe: options.skip_placement_bench.unwrap_or(false),
                    })
                } else {
                    if !overflow_capable {
                        tracing::warn!(
                            "--overflow-expert-cache-device {candidate:?} ignored: requires a Qwen \
                             MoE model with an active Tier-1 VRAM expert cache and uploadable layers"
                        );
                    } else if !ov_free_measured
                        && matches!(
                            options.overflow_expert_cache,
                            crate::placement::VramExpertCache::Auto
                                | crate::placement::VramExpertCache::Unset
                        )
                    {
                        tracing::warn!(
                            "--overflow-expert-cache-device {candidate:?} cannot probe live free \
                             VRAM; pass an explicit --overflow-vram-expert-cache <MiB> budget"
                        );
                    }
                    None
                }
            }
            None => None,
        };
        if !device.is_cpu() && dense_device.is_cpu() {
            if !dense_fits && options.dense_placement == crate::placement::DensePlacement::Auto {
                if !expert_device.is_cpu() {
                    tracing::info!(
                        "dense placement: cpu — the dense set (at least {:.2} GiB plus {:.1} GiB \
                         headroom) does not fit the device memory budget of {:.2} GiB. Running \
                         with the dense set on CPU-BLAS and using {:?} for the VRAM expert cache.",
                        footprint.dense_lower as f64 / 2f64.powi(30),
                        crate::placement::DEVICE_PLACEMENT_HEADROOM as f64 / 2f64.powi(30),
                        device_budget.unwrap_or(0) as f64 / 2f64.powi(30),
                        expert_device,
                    );
                } else {
                    tracing::info!(
                        "dense placement: cpu — the dense set (at least {:.2} GiB plus {:.1} GiB \
                         headroom) does not fit the device memory budget of {:.2} GiB, so the model \
                         cannot be held on the {:?} accelerator; expert placement does not change \
                         this. Running with the dense set on CPU-BLAS.",
                        footprint.dense_lower as f64 / 2f64.powi(30),
                        crate::placement::DEVICE_PLACEMENT_HEADROOM as f64 / 2f64.powi(30),
                        device_budget.unwrap_or(0) as f64 / 2f64.powi(30),
                        device,
                    );
                }
            } else if cache_plan_log.as_ref().is_some_and(|p| p.dense_for_cache) {
                tracing::info!(
                    "dense placement: cpu — moved the dense set to CPU-BLAS to expand the VRAM \
                     expert cache on {:?}",
                    expert_device,
                );
            } else if !expert_device.is_cpu() {
                tracing::info!(
                    "dense placement: cpu — keeping the dense set on CPU-BLAS (requested {:?}); \
                     using {:?} for the VRAM expert cache",
                    options.dense_placement,
                    expert_device,
                );
            } else {
                tracing::info!(
                    "dense placement: cpu — keeping the dense set on CPU-BLAS (requested {:?}); \
                     the {:?} accelerator is reserved but unused for weights",
                    options.dense_placement,
                    device,
                );
            }
        } else {
            tracing::info!("dense placement: device ({device:?})",);
        }
        let shares_weights = arch.is_some_and(|a| a.shares_weights());
        // Device memory one session's weights occupy (0 when sessions share
        // the template's weights and only add a KV cache).
        let instance_device_bytes = if device.is_cpu() || shares_weights {
            0
        } else if expert_device.is_cpu() {
            dense_device_bytes
        } else {
            dense_device_bytes.saturating_add(expert_device_bytes)
        };
        let device_session_cap = match (device_budget, instance_device_bytes) {
            (Some(free), bytes) if bytes > 0 => Some(crate::placement::instances_for_memory(
                free,
                bytes,
                crate::placement::DEVICE_PLACEMENT_HEADROOM,
                MAX_CACHED_MODELS,
            )),
            _ => None,
        };
        if !device.is_cpu() && expert_bytes > 0 {
            tracing::info!(
                "expert placement: {} (dense {:.1}–{:.1} GiB, experts {:.1} GiB, device budget {}, requested {:?}{})",
                match placement {
                    crate::placement::ResolvedPlacement::Host if dense_device.is_cpu() =>
                        "host RAM — experts borrowed from the mapping, dense set on CPU-BLAS",
                    crate::placement::ResolvedPlacement::Host =>
                        "host RAM — experts borrowed from the mapping, dense set on the device",
                    crate::placement::ResolvedPlacement::Device => "device",
                },
                footprint.dense_lower as f64 / 2f64.powi(30),
                footprint.dense_upper as f64 / 2f64.powi(30),
                expert_device_bytes as f64 / 2f64.powi(30),
                match device_budget {
                    Some(b) => format!("{:.1} GiB", b as f64 / 2f64.powi(30)),
                    None => "unknown".to_string(),
                },
                requested_placement,
                match device_expert_cache {
                    Some(b) if b > 0 => {
                        let cache_device = if let Some(cd) = &explicit_cache_device {
                            cd
                        } else if !expert_device.is_cpu() {
                            &expert_device
                        } else {
                            &dense_device
                        };
                        format!(
                            "; VRAM expert cache {:.2} GiB on {cache_device:?}",
                            b as f64 / 2f64.powi(30)
                        )
                    }
                    _ => String::new(),
                },
            );
        }

        tracing::info!(
            "Model '{}' ready (arch={}, ctx={}, eos_ids={:?}, chat_template={}, tool_calls={}, device={:?})",
            display_name,
            arch.as_ref()
                .map(|a| a.display_name())
                .unwrap_or("unknown (NPU-only)"),
            n_ctx,
            eos_token_ids,
            if chat_template.is_some() {
                "from GGUF"
            } else {
                "ChatML fallback"
            },
            tool_call_format(options.tool_call_parser, chat_template.as_ref(), arch),
            device
        );

        // Default the concurrency cap to the machine's parallelism: running
        // more heavyweight generations at once than the CPU can serve gains
        // no throughput and only multiplies peak memory.  Operators tune it
        // with `with_max_concurrency`.  On an accelerator where every session
        // carries its own copy of the weights, the device's memory is the
        // real bound: a CPU-count of concurrent uploads would exhaust it.
        let cpu_parallelism = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let max_concurrency = match (device_budget, instance_device_bytes) {
            (Some(free), bytes) if bytes > 0 => {
                let n = crate::placement::instances_for_memory(
                    free,
                    bytes,
                    crate::placement::DEVICE_PLACEMENT_HEADROOM,
                    cpu_parallelism,
                );
                if n < cpu_parallelism {
                    tracing::info!(
                        "device memory fits {n} model instance(s) of {:.1} GiB — capping \
                         concurrency at {n} (override with --max-concurrency)",
                        bytes as f64 / 2f64.powi(30)
                    );
                }
                n
            }
            _ => cpu_parallelism,
        };

        // A separate draft model.  It needs a target that can verify and
        // roll back; it replaces MTP drafting, so the NextN block is not
        // loaded alongside it.
        let mut mtp = options.mtp.min(crate::speculative::MAX_MTP_DRAFT);
        let draft = match (&options.draft_model, arch) {
            (Some(path), Some(a)) if a.supports_speculative_decoding() => {
                // Both models share the dense device, so their weights must
                // fit together — the target's dense set and any routed
                // experts or VRAM expert cache it keeps on the card; the
                // target's own check ran before the draft existed.  A pairing
                // that cannot fit falls back to plain decoding instead of
                // leaving the target unable to upload.
                let draft_bytes = crate::draft_model::resident_bytes(path).unwrap_or(0);
                // Qwen4 can cache gate/up on the dense CUDA device while
                // keeping the expert pool on the host. Count the requested
                // budget conservatively before the loader checks block types.
                let accel = |d: &Device| d.is_opencl() || d.is_sycl() || d.is_vulkan() || d.is_cuda();
                let ds4 = a.is_deepseek4();
                let cache = if explicit_cache_device.is_some() {
                    None
                } else {
                    device_expert_cache.filter(|&b| b > 0)
                };
                let pool_on_device = !ds4 && !expert_device.is_cpu();
                let cache_on_device = if ds4 {
                    cache.filter(|_| accel(&expert_device) || accel(&dense_device))
                } else {
                    cache.filter(|_| !expert_device.is_cpu()
                        || (a == Architecture::Qwen4Exp && dense_device.is_cuda()))
                };
                let target_bytes = crate::placement::target_device_weight_bytes(
                    footprint.dense_upper,
                    expert_device_bytes,
                    pool_on_device,
                    cache_on_device,
                );
                let fits = dense_device.is_cpu()
                    || device_budget.is_none_or(|budget| {
                        crate::placement::dense_set_fits(
                            target_bytes.saturating_add(draft_bytes),
                            crate::placement::DEVICE_PLACEMENT_HEADROOM,
                            budget,
                        )
                    });
                if !fits {
                    tracing::warn!(
                        "--draft-model {} ignored: the target's {:.2} GiB of device weights plus \
                         the draft's {:.2} GiB do not fit the device memory budget; decoding plainly",
                        path.display(),
                        target_bytes as f64 / 2f64.powi(30),
                        draft_bytes as f64 / 2f64.powi(30),
                    );
                    None
                } else {
                    let draft = crate::draft_model::DraftModel::load(
                        path,
                        &dense_device,
                        n_ctx as usize,
                        target_vocab.as_deref(),
                    )?;
                    if mtp > 0 {
                        tracing::warn!("--mtp is ignored while --draft-model drafts");
                        mtp = 0;
                    }
                    Some(draft)
                }
            }
            (Some(_), arch) => {
                tracing::warn!(
                    "--draft-model requested, but {} cannot verify drafts; the flag is ignored",
                    arch.map_or("this model", |a| a.display_name()),
                );
                None
            }
            (None, _) => None,
        };
        let draft_max = match options.draft_max {
            0 => crate::draft_model::DEFAULT_DRAFT_MODEL_MAX,
            n => n,
        };
        // Cached-experts drafting gives way to a draft model and to MTP; it
        // needs a MoE architecture that can verify and roll back.
        let mut cached_draft = options.cached_draft.min(crate::speculative::MAX_CACHED_DRAFT);
        if cached_draft > 0 {
            let reason = if draft.is_some() {
                Some("--draft-model drafts")
            } else if mtp > 0 {
                Some("--mtp drafts")
            } else if !arch.is_some_and(|a| a.supports_speculative_decoding()) {
                Some("this model's loader cannot draft with its cached experts")
            } else {
                None
            };
            if let Some(reason) = reason {
                tracing::warn!("--draft-cached is ignored: {reason}");
                cached_draft = 0;
            }
        }

        let cli_sampling = options.sampling.clone();
        let template_override = options.chat_template.clone();
        let engine = Self {
            model_path: gguf_path,
            mmap: Some(Arc::new(mmap)),
            extra_mmaps,
            tokenizer: Arc::new(tokenizer),
            sllm: None,
            model_file,
            tokenizer_path,
            constraints: std::sync::OnceLock::new(),
            byte_level_decode,
            eos_token_ids,
            chat_template,
            trust_request_chat_template: options.trust_request_chat_template,
            special_tokens,
            template_tokens,
            reasoning_format,
            reasoning_tags,
            gguf_sampling,
            cli_sampling,
            fim,
            vocab_pieces: std::sync::OnceLock::new(),
            vocab_len: std::sync::OnceLock::new(),
            plain_tokenizer: std::sync::OnceLock::new(),
            embed_model: Mutex::new(None),
            model_cache: Mutex::new(Vec::new()),
            cache_epoch: uuid::Uuid::new_v4().to_string(),
            kv_reuses: AtomicU64::new(0),
            kv_tokens_reused: AtomicU64::new(0),
            kv_edit_reuses: AtomicU64::new(0),
            npu: None,
            in_flight: AdmissionGate::new(),
            max_concurrency,
            queue_timeout: Duration::from_millis(options.queue_timeout_ms),
            admission_queue_depth: if options.admission_queue_depth == 0 {
                DEFAULT_ADMISSION_QUEUE_DEPTH
            } else {
                options.admission_queue_depth
            },
            max_output_tokens: output_cap(None),
            model_name,
            gguf_facts,
            n_ctx,
            pin_hot_experts,
            expert_cache_auto,
            device_expert_cache,
            cache_device: explicit_cache_device,
            overflow_cache,
            ssd_expert_cache: options.ssd_expert_cache,
            cache_aware_routing: options.cache_aware_routing,
            kv_cache_type: options.kv_cache_type,
            engram_tier: options.engram_tier,
            prefill_chunk,
            prefill_budget,
            prefill_cost,
            prefix_checkpoints,
            prefix_cache: Mutex::new(crate::prefix_cache::PrefixCache::new(prefix_cache_bytes)),
            prefix_cache_root_min,
            tool_orders: Default::default(),
            env_to_user: options.env_to_user,
            predict_experts,
            device,
            dense_device,
            expert_device,
            weights_template: Mutex::new(None),
            batch_decode: crate::batch_decode::BatchDecodeCoordinator::default(),
            lora: Default::default(),
            lora_slots: Default::default(),
            device_session_cap,
            remote_pool_cap: None,
            remote_capacity: None,
            speculative,
            mtp,
            cached_draft,
            draft,
            draft_max,
            tool_call_parser: options.tool_call_parser,
            spec_drafted: AtomicU64::new(0),
            spec_accepted: AtomicU64::new(0),
            spec_verify_steps: AtomicU64::new(0),
            arch,
            arch_error,
        };
        Ok(match template_override {
            Some(source) => engine.with_chat_template(source),
            None => engine,
        })
    }

    /// Load an SLLM descriptor with an explicit worker executable.
    pub fn with_sllm_runner(
        model_path: impl AsRef<Path>,
        options: EngineOptions,
        runner: impl AsRef<Path>,
        timeout: Duration,
    ) -> Result<Self> {
        let path = model_path.as_ref().to_path_buf();
        let backend = crate::sllm::SllmBackend::load_with_runner(&path, runner.as_ref(), timeout)?;
        Self::with_sllm_backend(path, options, backend)
    }

    fn with_sllm_backend(
        model_path: PathBuf,
        options: EngineOptions,
        backend: crate::sllm::SllmBackend,
    ) -> Result<Self> {
        if !matches!(options.backend, ComputeBackend::Auto | ComputeBackend::Cpu) {
            return Err(JoshuaError::InvalidRequest(
                "SLLM checkpoints use the SLLM worker's CPU backend; select --device cpu or auto"
                    .into(),
            ));
        }
        if options.chat_template.is_some() {
            return Err(JoshuaError::InvalidRequest(
                "SLLM checkpoints use native prompt conditioning and do not support chat templates"
                    .into(),
            ));
        }
        if options.speculative.is_some()
            || options.mtp != 0
            || options.cached_draft != 0
            || options.draft_model.is_some()
        {
            return Err(JoshuaError::InvalidRequest(
                "SLLM checkpoints do not support token speculative decoding".into(),
            ));
        }
        if backend.metadata().device != "cpu" {
            return Err(JoshuaError::InvalidRequest(
                "this Joshua SLLM integration requires a CPU sllm-worker build".into(),
            ));
        }
        let model_name = sanitize_model_name(backend.model_name())
            .ok_or_else(|| JoshuaError::ModelLoad("SLLM model name is empty".into()))?;
        let n_ctx = backend.context_window();
        let max_output_tokens = DEFAULT_MAX_OUTPUT_TOKENS.min(backend.metadata().max_nodes);
        Ok(Self {
            cache_epoch: uuid::Uuid::new_v4().to_string(),
            model_path,
            mmap: None,
            extra_mmaps: Vec::new(),
            tokenizer: Arc::new(Tokenizer::new(tokenizers::models::bpe::BPE::default())),
            sllm: Some(backend),
            model_file: None,
            tokenizer_path: PathBuf::new(),
            constraints: std::sync::OnceLock::new(),
            byte_level_decode: false,
            eos_token_ids: Vec::new(),
            chat_template: None,
            trust_request_chat_template: false,
            special_tokens: Vec::new(),
            template_tokens: (String::new(), String::new()),
            reasoning_format: crate::reasoning::ReasoningFormat::None,
            reasoning_tags: None,
            gguf_sampling: Default::default(),
            cli_sampling: options.sampling,
            fim: Default::default(),
            vocab_pieces: std::sync::OnceLock::new(),
            vocab_len: std::sync::OnceLock::new(),
            plain_tokenizer: std::sync::OnceLock::new(),
            embed_model: Mutex::new(None),
            model_cache: Mutex::new(Vec::new()),
            kv_reuses: AtomicU64::new(0),
            kv_tokens_reused: AtomicU64::new(0),
            kv_edit_reuses: AtomicU64::new(0),
            npu: None,
            in_flight: AdmissionGate::new(),
            max_concurrency: 1,
            queue_timeout: Duration::from_millis(options.queue_timeout_ms),
            admission_queue_depth: if options.admission_queue_depth == 0 {
                DEFAULT_ADMISSION_QUEUE_DEPTH
            } else {
                options.admission_queue_depth
            },
            max_output_tokens,
            model_name,
            gguf_facts: Default::default(),
            n_ctx,
            pin_hot_experts: 0,
            expert_cache_auto: false,
            device_expert_cache: None,
            cache_device: None,
            overflow_cache: None,
            ssd_expert_cache: options.ssd_expert_cache,
            cache_aware_routing: options.cache_aware_routing,
            kv_cache_type: options.kv_cache_type,
            engram_tier: options.engram_tier,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            prefill_budget: Duration::ZERO,
            prefill_cost: Mutex::new(crate::prefill_cost::PrefillCostModel::new(
                crate::prefill_cost::MIN_CHUNK,
                DEFAULT_PREFILL_CHUNK,
            )),
            prefix_checkpoints: 0,
            prefix_cache: Mutex::new(crate::prefix_cache::PrefixCache::new(0)),
            prefix_cache_root_min: DEFAULT_PREFIX_CACHE_ROOT_MIN,
            tool_orders: Default::default(),
            env_to_user: false,
            predict_experts: false,
            device: Device::Cpu,
            dense_device: Device::Cpu,
            expert_device: Device::Cpu,
            weights_template: Mutex::new(None),
            batch_decode: crate::batch_decode::BatchDecodeCoordinator::default(),
            lora: Default::default(),
            lora_slots: std::sync::OnceLock::new(),
            device_session_cap: None,
            remote_pool_cap: None,
            remote_capacity: None,
            arch: None,
            speculative: None,
            mtp: 0,
            cached_draft: 0,
            draft: None,
            draft_max: 0,
            tool_call_parser: None,
            spec_drafted: AtomicU64::new(0),
            spec_accepted: AtomicU64::new(0),
            spec_verify_steps: AtomicU64::new(0),
            arch_error: Some("SLLM checkpoints use tree generation".into()),
        })
    }

    /// Whether this engine is backed by an SLLM descriptor.
    pub fn is_sllm(&self) -> bool {
        self.sllm.is_some()
    }

    /// Confine SLLM checkpoint loads, including worker restarts, to this directory.
    pub fn with_model_directory(mut self, root: impl AsRef<Path>) -> Result<Self> {
        if let Some(backend) = &mut self.sllm {
            backend.set_model_directory(root.as_ref())?;
        }
        Ok(self)
    }

    /// Generation defaults compatible with the SLLM worker's sampling API.
    pub fn default_generation_options(&self) -> GenerationOptions {
        if self.is_sllm() {
            GenerationOptions {
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: 1.0,
                ..GenerationOptions::default()
            }
        } else {
            GenerationOptions::default()
        }
    }

    fn tokenizer(&self) -> Result<&Tokenizer> {
        if self.is_sllm() {
            Err(JoshuaError::InvalidRequest(
                "SLLM generates tree actions and has no text-tokenizer API".into(),
            ))
        } else {
            Ok(&self.tokenizer)
        }
    }

    fn mmap(&self) -> Result<&Arc<Mmap>> {
        if self.is_sllm() {
            Err(JoshuaError::InvalidRequest(
                "SLLM checkpoints are not GGUF tensor models".into(),
            ))
        } else {
            self.mmap
                .as_ref()
                .ok_or_else(|| JoshuaError::ModelLoad("GGUF model mapping is unavailable".into()))
        }
    }

    /// Set the maximum number of concurrent generations/embeddings.
    ///
    /// Requests beyond this cap are rejected with [`JoshuaError::Overloaded`]
    /// (HTTP 503) rather than queued, bounding peak memory from concurrent
    /// model instances.  Values below 1 are treated as 1.
    pub fn with_max_concurrency(mut self, max: usize) -> Self {
        self.max_concurrency = if self.is_sllm() { 1 } else { max.max(1) };
        self.fit_remote_capacity();
        self
    }

    /// Set how long a request may wait for a concurrency permit before it
    /// returns [`JoshuaError::Overloaded`].  `Duration::ZERO` (the default)
    /// rejects immediately.  See [`EngineOptions::queue_timeout_ms`].
    pub fn with_queue_timeout(mut self, timeout: Duration) -> Self {
        self.queue_timeout = timeout;
        self
    }

    /// Set how many requests may wait for a permit (`0` = the default).  See
    /// [`EngineOptions::admission_queue_depth`].
    pub fn with_admission_queue_depth(mut self, depth: usize) -> Self {
        self.admission_queue_depth = if depth == 0 {
            DEFAULT_ADMISSION_QUEUE_DEPTH
        } else {
            depth
        };
        self
    }

    /// Set the hard ceiling on tokens generated per request, applied on top
    /// of the client-supplied `max_tokens`.  Values below 1 are treated as 1
    /// (see [`output_cap`]).
    pub fn with_max_output_tokens(mut self, max: u32) -> Self {
        self.max_output_tokens = output_cap(Some(max)).min(
            self.sllm
                .as_ref()
                .map_or(u32::MAX, |backend| backend.metadata().max_nodes),
        );
        self
    }

    /// Set the server's sampling flags (`--temp`, `--top-k`, …): they win
    /// over the GGUF's `general.sampling.*` values and every API's own
    /// defaults (see [`Engine::sampling_defaults`]); a request's explicit
    /// values still win over them.
    pub fn with_sampling_overrides(
        mut self,
        overrides: crate::sampling::SamplingOverrides,
    ) -> Self {
        self.cli_sampling = overrides;
        self
    }

    /// Render chats with this Jinja template instead of the GGUF's own (the
    /// server's `--chat-template`).
    pub fn with_chat_template(mut self, source: impl Into<String>) -> Self {
        let (bos, eos) = self.template_tokens.clone();
        let template =
            ChatTemplate::new(source, bos, eos).with_special_tokens(self.special_tokens.clone());
        let (format, tags) = match self.tokenizer() {
            Ok(tokenizer) => detect_reasoning(Some(template.source()), tokenizer),
            Err(_) => (crate::reasoning::ReasoningFormat::None, None),
        };
        self.chat_template = Some(template);
        self.reasoning_format = format;
        self.reasoning_tags = tags;
        self
    }

    /// Render a request's own [`GenerationOptions::chat_template`] (the
    /// server's `--trust-request-chat-template`, off by default as in
    /// vLLM).  A template is code the server runs, so an untrusted one is
    /// refused; a trusted one still stops after
    /// [`crate::template::REQUEST_TEMPLATE_FUEL`] instructions.
    pub fn with_trust_request_chat_template(mut self, trust: bool) -> Self {
        self.trust_request_chat_template = trust;
        self
    }

    /// The sampler settings a request through `profile`'s API falls back
    /// to: the server's flags, then the GGUF's `general.sampling.*` values,
    /// then the API's upstream defaults.
    pub fn sampling_defaults(
        &self,
        profile: crate::sampling::SamplingProfile,
    ) -> crate::sampling::SamplingDefaults {
        let mut defaults = profile.defaults();
        if self.is_sllm() {
            defaults.top_k = 0;
            defaults.top_p = 1.0;
            defaults.min_p = 0.0;
            defaults.typical_p = 1.0;
            defaults.repetition_penalty = 1.0;
            defaults.presence_penalty = 0.0;
            defaults.frequency_penalty = 0.0;
            defaults.xtc_probability = 0.0;
            defaults.mirostat = 0;
        } else {
            self.gguf_sampling.apply(&mut defaults);
        }
        self.cli_sampling.apply(&mut defaults);
        defaults
    }

    /// The model's `general.sampling.*` recommendations.
    pub fn gguf_sampling(&self) -> &crate::sampling::SamplingOverrides {
        &self.gguf_sampling
    }

    /// How the model marks its reasoning (see [`crate::reasoning`]).
    pub fn reasoning_format(&self) -> &crate::reasoning::ReasoningFormat {
        &self.reasoning_format
    }

    /// The model's fill-in-the-middle token ids.
    pub fn fim_tokens(&self) -> &crate::fim::FimTokens {
        &self.fim
    }

    /// The stem of the loaded model file name.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// Identity of this loaded engine, including its immutable execution configuration.
    pub fn cache_epoch(&self) -> &str {
        &self.cache_epoch
    }

    /// Bounded, point-in-time residency across the warm pool and detached snapshots.
    pub fn cache_residency(&self, limit: usize) -> crate::affinity::CacheResidency {
        let mut entries = std::collections::BTreeMap::<crate::affinity::Scope, usize>::new();
        let mut complete = true;
        let mut visit = |scope, tokens| {
            if let Some(length) = entries.get_mut(&scope) {
                *length = (*length).max(tokens);
            } else if entries.len() < limit {
                entries.insert(scope, tokens);
            } else {
                complete = false;
            }
        };
        let mut pool = self.model_pool();
        pool.retain(|entry| {
            entry.scope.is_none() || entry.parked_at.elapsed() < crate::affinity::TTL
        });
        for entry in pool.iter().filter(|entry| !entry.tokens.is_empty()) {
            if let Some(scope) = entry.scope {
                visit(scope, entry.tokens.len());
            }
        }
        self.prefix_cache().visit_residency(&mut visit);
        crate::affinity::CacheResidency {
            entries: entries
                .into_iter()
                .map(|(scope, tokens)| crate::affinity::ResidentScope {
                    scope: crate::affinity::encode(scope),
                    tokens,
                })
                .collect(),
            complete,
        }
    }

    /// Absolute path of the loaded GGUF file or SLLM descriptor.
    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub(crate) fn embedding_revision(&self) -> Option<String> {
        use sha2::{Digest, Sha256};
        let tokenizer = self.tokenizer().ok()?.to_string(false).ok()?;
        let mut digest = Sha256::new();
        digest.update(b"joshua-embedding-v1");
        digest.update(&self.mmap().ok()?[..]);
        digest.update(tokenizer.as_bytes());
        digest.update(self.n_ctx.to_le_bytes());
        Some(format!("{:x}", digest.finalize()))
    }

    pub(crate) fn supports_embeddings(&self) -> bool {
        use crate::model::Architecture;
        !self.is_sllm()
            && !self.remote_only()
            && matches!(
                self.arch,
                Some(Architecture::Llama | Architecture::Qwen2 | Architecture::Qwen3)
            )
    }

    /// Context-window size in tokens.
    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    /// The ceiling on tokens one request generates (see
    /// [`Engine::with_max_output_tokens`]).
    pub fn max_output_tokens(&self) -> u32 {
        self.max_output_tokens
    }

    /// What the model's GGUF header says about it, read once at load.
    pub fn gguf_facts(&self) -> &crate::model_info::GgufFacts {
        &self.gguf_facts
    }

    /// The context a request may use, the context the model was trained
    /// with and the output cap, as `/v1/models` reports them.
    pub fn limits(&self) -> crate::model_info::ModelLimits {
        crate::model_info::ModelLimits::new(
            self.n_ctx,
            self.gguf_facts.n_ctx_train,
            self.max_output_tokens,
        )
    }

    /// Tokenize `text` with the model's tokenizer.  `add_special_tokens`
    /// controls the tokenizer's BOS/EOS wrapper; chat prompts formatted by
    /// the engine already contain their special tokens.
    pub fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.tokenizer()?
            .encode(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|e| JoshuaError::Tokenization(e.to_string()))
    }

    /// Score `tokens` and return the running cross-entropy
    /// ([`crate::ppl::Accumulator`]): perplexity, mean NLL in nats, bits per
    /// token.
    ///
    /// Windows are non-overlapping and `window` tokens wide (a shorter tail is
    /// kept), and inside a window every token but the first is scored, because
    /// position `i` predicts token `i + 1`. Each window runs on a **cleared** KV
    /// cache, so it is scored with exactly the context it declares — that is
    /// what makes the number comparable across checkpoints, and to llama.cpp.
    ///
    /// Score in bounded slices with context continuity inside each window.
    pub fn perplexity(&self, tokens: &[u32], window: usize) -> Result<crate::ppl::Accumulator> {
        if window == 0 || window > self.n_ctx as usize {
            return Err(JoshuaError::InvalidRequest(format!(
                "perplexity window {window} must be in 1..={} (configured context)",
                self.n_ctx
            )));
        }
        let device = &self.dense_device;
        let (session, _) = self.acquire_session(&[], false, None, None)?;
        let mut session = Some(session);
        let all_positions = session
            .as_ref()
            .expect("initial session")
            .supports_speculative();
        let supports_reset = session
            .as_ref()
            .expect("initial session")
            .supports_cache_clear();
        let mut acc = crate::ppl::Accumulator::new();
        let mut outcome: Result<()> = Ok(());
        let mut first_window = true;
        let mut session_available = true;
        for (start, end) in crate::ppl::windows(tokens.len(), window) {
            let action = ppl_window_action(first_window, supports_reset);
            match action {
                PplWindowAction::UseFresh => {}
                PplWindowAction::Reset => {
                    if !session.as_mut().expect("active session").clear_state() {
                        // A failed reset cannot safely reuse the cache. Drop
                        // the session first so non-sharing models never need
                        // two full device copies to start the next window.
                        drop(session.take());
                        session_available = false;
                        session = match self.load_model() {
                            Ok(model) => Some(GenSession::Candle(Box::new(model))),
                            Err(error) => {
                                outcome = Err(error);
                                break;
                            }
                        };
                        session_available = true;
                    }
                }
                PplWindowAction::Reload => {
                    // Stock Candle sessions own their full weights. Drop the
                    // prior instance before loading the next so one-model GPUs
                    // do not temporarily need room for two copies.
                    drop(session.take());
                    session_available = false;
                    session = match self.load_model() {
                        Ok(model) => Some(GenSession::Candle(Box::new(model))),
                        Err(error) => {
                            outcome = Err(error);
                            break;
                        }
                    };
                    session_available = true;
                }
            }
            first_window = false;
            if let Err(error) = score_window(
                session.as_mut().expect("active session"),
                &tokens[start..end],
                all_positions,
                device,
                &mut |_, targets, rows| {
                    acc.push_window(targets, rows);
                },
            ) {
                outcome = Err(error);
            }
            if outcome.is_err() {
                break;
            }
        }
        if session_available {
            self.release_model(session.expect("available session"), Vec::new(), None);
        }
        outcome.map(|_| acc)
    }

    /// Run one prefill + decode verification probe on a fresh/cleared session,
    /// capturing bounded `f32` logits for the last prefill token plus each of
    /// `decode_tokens` steps.
    pub(crate) fn verify_probe_run(
        &self,
        prompt: &[u32],
        decode_tokens: usize,
        teacher_forced: Option<&[u32]>,
        measure_fallback: bool,
    ) -> Result<VerifyProbeRun> {
        if prompt.is_empty() {
            return Err(JoshuaError::InvalidRequest(
                "verification prompt must contain at least 1 token".into(),
            ));
        }
        if prompt.len().saturating_add(decode_tokens) > self.n_ctx as usize {
            return Err(JoshuaError::InvalidRequest(format!(
                "prompt ({}) + decode_tokens ({decode_tokens}) exceeds context window ({})",
                prompt.len(),
                self.n_ctx
            )));
        }
        if let Some(tf) = teacher_forced {
            if tf.len() < decode_tokens {
                return Err(JoshuaError::InvalidRequest(format!(
                    "teacher-forced trace has {} token(s), need {decode_tokens}",
                    tf.len()
                )));
            }
        }

        let device = &self.dense_device;
        let (mut session, _) = self.acquire_session(&[], false, None, None)?;
        let fallback_before = if measure_fallback {
            backend_fallback_count(device)
        } else {
            None
        };

        let result = (|| -> Result<VerifyProbeRun> {
            let chunk = self.prefill_chunk.max(1);
            let prefill_start = Instant::now();
            let last_logits = with_prompt_scope(|| {
                let mut last_logits = Vec::new();
                let mut pos = 0usize;
                for piece in prompt.chunks(chunk) {
                    last_logits = session.forward_tokens(piece, pos, device)?;
                    pos += piece.len();
                }
                Ok(last_logits)
            })?;
            let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
            let effective_kv_cache_type = match &session {
                GenSession::Candle(m) => m.effective_kv_cache_type(),
                GenSession::Npu(_) => None,
            };

            let mut logits = Vec::with_capacity(1 + decode_tokens);
            let mut greedy_tokens = Vec::with_capacity(decode_tokens);
            logits.push(last_logits);

            // Scope graph activity to the decode loop: sample before decode so
            // prefill chunks (which can also launch graphs) cannot satisfy the
            // decode-activity check.
            let graph_before_decode = session.cuda_graph_status();
            let decode_start = Instant::now();
            for step in 0..decode_tokens {
                let pred = argmax(logits.last().expect("at least prefill logits"));
                greedy_tokens.push(pred);
                let next_tok = teacher_forced.map_or(pred, |tf| tf[step]);
                let row = session.forward_tokens(
                    std::slice::from_ref(&next_tok),
                    prompt.len() + step,
                    device,
                )?;
                logits.push(row);
            }
            let (cuda_graph_attached, cuda_graph_replays, cuda_graph_captures) =
                cuda_graph_decode_activity(graph_before_decode, session.cuda_graph_status());
            let decode_ms = if decode_tokens > 0 {
                decode_start.elapsed().as_secs_f64() * 1000.0
            } else {
                0.0
            };

            let fallback_delta = fallback_before.and_then(|before| {
                backend_fallback_count(device).map(|after| after.saturating_sub(before))
            });
            let prefill_tps = prompt.len() as f64 / (prefill_ms / 1000.0).max(1e-9);
            let decode_tps = if decode_tokens > 0 {
                decode_tokens as f64 / (decode_ms / 1000.0).max(1e-9)
            } else {
                0.0
            };

            Ok(VerifyProbeRun {
                logits,
                greedy_tokens,
                prefill_tps,
                decode_tps,
                ttft_ms: prefill_ms,
                total_ms: prefill_ms + decode_ms,
                effective_kv_cache_type,
                cpu_fallback_delta: fallback_delta,
                cuda_graph_attached,
                cuda_graph_replays,
                cuda_graph_captures,
            })
        })();

        self.release_model(session, Vec::new(), None);
        result
    }

    /// Run internal mode-invariance checks that share the active engine
    /// (`multi_chunk_prefill`, `batch_decode_b1_vs_b2`).
    ///
    /// `cuda_graph_vs_eager` runs in `verify.rs` after dropping this engine
    /// so eager and graph-enabled `Weights` are loaded fresh sequentially.
    pub(crate) fn verify_mode_checks(
        &self,
        prompt: &[u32],
        decode_tokens: usize,
    ) -> Result<Vec<VerifyModeCheck>> {
        use crate::correctness::{evaluate_logits, GateVerdict, LogitAccumulator, ProfileName, ToleranceProfile};

        let mut checks = Vec::new();
        let device = &self.dense_device;
        let same_backend_profile = ProfileName::ExactSameBackend;

        // 1. multi_chunk_prefill: single-pass vs multi-chunk prefill + short decode.
        if prompt.len() < 2 {
            checks.push(VerifyModeCheck {
                name: "multi_chunk_prefill".to_string(),
                status: "skipped".to_string(),
                metrics: None,
                reasons: vec!["prompt shorter than 2 tokens".to_string()],
            });
        } else {
            let chunk_size = if prompt.len() > 64 {
                64
            } else {
                (prompt.len() / 2).max(1)
            };
            let decode_steps = decode_tokens
                .min(4)
                .min((self.n_ctx as usize).saturating_sub(prompt.len()));
            let run_with_chunk = |chunk: usize, tf: Option<&[u32]>| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
                let (mut session, _) = self.acquire_session(&[], false, None, None)?;
                let out = (|| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
                    let mut last = Vec::new();
                    let mut pos = 0usize;
                    with_prompt_scope(|| {
                        for piece in prompt.chunks(chunk) {
                            last = session.forward_tokens(piece, pos, device)?;
                            pos += piece.len();
                        }
                        Ok(())
                    })?;
                    let mut rows = Vec::with_capacity(1 + decode_steps);
                    let mut greedy = Vec::with_capacity(decode_steps);
                    rows.push(last);
                    for step in 0..decode_steps {
                        let pred = argmax(rows.last().unwrap());
                        greedy.push(pred);
                        let tok = tf.map_or(pred, |t| t[step]);
                        rows.push(session.forward_tokens(
                            std::slice::from_ref(&tok),
                            prompt.len() + step,
                            device,
                        )?);
                    }
                    Ok((rows, greedy))
                })();
                self.release_model(session, Vec::new(), None);
                out
            };

            let (single_rows, single_greedy) = run_with_chunk(prompt.len(), None)?;
            let (chunked_rows, _) = run_with_chunk(chunk_size, Some(&single_greedy))?;
            let mut acc = LogitAccumulator::new();
            let mut extra = Vec::new();
            for (i, (r, c)) in single_rows.iter().zip(chunked_rows.iter()).enumerate() {
                let target = single_greedy.get(i).copied();
                if let Err(e) = acc.push_row(r, c, target) {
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
            checks.push(VerifyModeCheck {
                name: "multi_chunk_prefill".to_string(),
                status: status.to_string(),
                metrics: Some(metrics),
                reasons,
            });
        }

        // 2. batch_decode_b1_vs_b2: serial b=1 vs ragged forward_batch_decode b=2 when supported.
        let batch_check = (|| -> Result<VerifyModeCheck> {
            if prompt.len() < 2 || prompt.len() + 1 > self.n_ctx as usize {
                return Ok(VerifyModeCheck {
                    name: "batch_decode_b1_vs_b2".to_string(),
                    status: "skipped".to_string(),
                    metrics: None,
                    reasons: vec!["prompt length incompatible with b=2 decode check".to_string()],
                });
            }
            let (base_session, _) = self.acquire_session(&[], false, None, None)?;
            let mut m1 = match base_session {
                GenSession::Candle(m) => m,
                GenSession::Npu(npu) => {
                    self.release_model(GenSession::Npu(npu), Vec::new(), None);
                    return Ok(VerifyModeCheck {
                        name: "batch_decode_b1_vs_b2".to_string(),
                        status: "unsupported".to_string(),
                        metrics: None,
                        reasons: vec!["NPU sessions do not support batched decode".to_string()],
                    });
                }
            };
            if !m1.supports_batch_decode() {
                self.release_model(GenSession::Candle(m1), Vec::new(), None);
                return Ok(VerifyModeCheck {
                    name: "batch_decode_b1_vs_b2".to_string(),
                    status: "unsupported".to_string(),
                    metrics: None,
                    reasons: vec!["architecture does not support forward_batch_decode".to_string()],
                });
            }
            let Some(mut m2) = m1.new_session() else {
                self.release_model(GenSession::Candle(m1), Vec::new(), None);
                return Ok(VerifyModeCheck {
                    name: "batch_decode_b1_vs_b2".to_string(),
                    status: "unsupported".to_string(),
                    metrics: None,
                    reasons: vec!["model cannot share weights across sessions".to_string()],
                });
            };
            let batch_profile = if device.is_cpu() {
                ProfileName::ExactSameBackend
            } else if matches!(
                m1.effective_kv_cache_type(),
                Some(ty) if ty != crate::kv_compress::KvCacheType::F32
            ) {
                ProfileName::BatchedDecodeGpuCompressed
            } else {
                ProfileName::BatchedDecodeGpuF32
            };
            let p1 = prompt;
            let p2 = &prompt[..prompt.len() - 1];
            let last1 = forward_candle_tokens(&mut m1, p1, 0, device)?;
            let last2 = forward_candle_tokens(&mut m2, p2, 0, device)?;
            let tok1 = argmax(&last1);
            let tok2 = argmax(&last2);
            let ref1 = forward_candle_tokens(&mut m1, std::slice::from_ref(&tok1), p1.len(), device)?;
            let ref2 = forward_candle_tokens(&mut m2, std::slice::from_ref(&tok2), p2.len(), device)?;

            // Reset both sessions (sharing weights) for the b=2 pass.
            let ok1 = m1.clear_kv_cache();
            let ok2 = m2.clear_kv_cache();
            if !ok1 || !ok2 {
                drop(m2);
                self.release_model(GenSession::Candle(m1), Vec::new(), None);
                return Ok(VerifyModeCheck {
                    name: "batch_decode_b1_vs_b2".to_string(),
                    status: "unsupported".to_string(),
                    metrics: None,
                    reasons: vec!["session cache cannot be cleared for b=2 check".to_string()],
                });
            }
            let _ = forward_candle_tokens(&mut m1, p1, 0, device)?;
            let _ = forward_candle_tokens(&mut m2, p2, 0, device)?;
            let batch_logits = QuantizedModel::forward_batch_decode(
                &mut [m1.as_mut(), &mut m2],
                &[tok1, tok2],
                &[p1.len(), p2.len()],
            )
            .map_err(|e| JoshuaError::Inference(e.to_string()))?;
            let batch_rows = batch_logits
                .to_device(&Device::Cpu)
                .and_then(|t| t.to_vec2::<f32>())
                .map_err(|e| JoshuaError::Inference(e.to_string()))?;

            drop(m2);
            self.release_model(GenSession::Candle(m1), Vec::new(), None);

            let mut acc = LogitAccumulator::new();
            let mut extra = Vec::new();
            if batch_rows.len() != 2 {
                extra.push(format!("expected 2 batch logit rows, got {}", batch_rows.len()));
            } else {
                if let Err(e) = acc.push_row(&ref1, &batch_rows[0], None) {
                    extra.push(e.to_string());
                }
                if let Err(e) = acc.push_row(&ref2, &batch_rows[1], None) {
                    extra.push(e.to_string());
                }
            }
            let metrics = acc.finish();
            let (status, mut reasons) = match evaluate_logits(
                &metrics,
                &ToleranceProfile::for_name(batch_profile),
            ) {
                GateVerdict::Pass if extra.is_empty() => ("passed", Vec::new()),
                GateVerdict::Pass => ("failed", Vec::new()),
                GateVerdict::Fail { reasons } => ("failed", reasons),
            };
            reasons.extend(extra);
            Ok(VerifyModeCheck {
                name: "batch_decode_b1_vs_b2".to_string(),
                status: status.to_string(),
                metrics: Some(metrics),
                reasons,
            })
        })()?;
        checks.push(batch_check);

        Ok(checks)
    }
}

pub(crate) struct VerifyProbeRun {
    pub logits: Vec<Vec<f32>>,
    pub greedy_tokens: Vec<u32>,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub ttft_ms: f64,
    pub total_ms: f64,
    pub effective_kv_cache_type: Option<crate::kv_compress::KvCacheType>,
    pub cpu_fallback_delta: Option<usize>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub cuda_graph_attached: bool,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub cuda_graph_replays: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub cuda_graph_captures: usize,
}

/// Decode-scoped CUDA graph activity derived from session status snapshots
/// taken after prefill and after the decode loop.
///
/// Returns `(attached, replays, captures)` where the counts are the deltas
/// between the two snapshots, so graph launches during prefill never count as
/// decode activity.
pub fn cuda_graph_decode_activity(
    before: Option<(bool, usize, usize)>,
    after: Option<(bool, usize, usize)>,
) -> (bool, usize, usize) {
    match after {
        Some((attached, replays_after, captures_after)) => {
            let (replays_before, captures_before) = before
                .map(|(_, replays, captures)| (replays, captures))
                .unwrap_or((0, 0));
            (
                attached,
                replays_after.saturating_sub(replays_before),
                captures_after.saturating_sub(captures_before),
            )
        }
        None => (false, 0, 0),
    }
}

/// Run `f` inside a [`crate::moe::PromptScope`] so the passes it makes are
/// treated as prompt work.  Callers wrap only prefill loops: decode steps run
/// after the scope drops so cache-aware routing and device dispatch stay on.
pub fn with_prompt_scope<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    let _prompt = crate::moe::PromptScope::enter();
    f()
}

pub(crate) struct VerifyModeCheck {
    pub name: String,
    pub status: String,
    pub metrics: Option<crate::correctness::LogitMetrics>,
    pub reasons: Vec<String>,
}

fn backend_fallback_count(device: &Device) -> Option<usize> {
    #[cfg(feature = "vulkan")]
    if device.is_vulkan() {
        return Some(candle_core::vulkan_backend::kernels::fallback_count());
    }
    #[cfg(feature = "opencl")]
    if device.is_opencl() {
        return Some(candle_core::opencl_backend::kernels::fallback_count());
    }
    #[cfg(feature = "sycl")]
    if device.is_sycl() {
        return Some(candle_core::sycl_backend::kernels::fallback_count());
    }
    let _ = device;
    None
}

impl Engine {

    /// Score how well each `(query, document)` pair matches, as a
    /// generative reranker (Qwen3-Reranker and its fine-tunes) does: the
    /// pair is put to the model as a yes/no judgement through its chat
    /// template, with thinking turned off, and the score is the chance it
    /// answers `yes` rather than `no`, `sigmoid(logit(yes) - logit(no))`.
    ///
    /// `instruction` says what counts as relevant; the reranker's own
    /// default (web search) is used without one.  Pairs that share a
    /// query share a prompt head, which the session pool's prefix reuse
    /// reads once.  Returns the scores in `pairs` order and the number of
    /// prompt tokens read.  A model whose vocabulary has no `yes` and `no`
    /// tokens is refused, as is a set `cancel`.
    pub fn rerank(
        &self,
        pairs: &[(&str, &str)],
        instruction: Option<&str>,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
    ) -> Result<(Vec<f32>, u32)> {
        if self.remote_only() {
            return Err(JoshuaError::InvalidRequest(
                "reranking is not available for a model served by remote workers".into(),
            ));
        }
        if self.arch_error.is_some() {
            return Err(JoshuaError::InvalidRequest(
                "reranking needs the CPU/GPU backend, which this model has none of".into(),
            ));
        }
        if self.is_sllm() {
            return Err(JoshuaError::InvalidRequest(
                "SLLM checkpoints do not support reranking".into(),
            ));
        }
        let tokenizer = self.tokenizer()?;
        let (Some(yes), Some(no)) = (tokenizer.token_to_id("yes"), tokenizer.token_to_id("no"))
        else {
            return Err(JoshuaError::InvalidRequest(
                "this model cannot rerank: its vocabulary has no `yes` and `no` tokens".into(),
            ));
        };
        let _permit = InFlightGuard::acquire_with(
            &self.in_flight,
            self.max_concurrency,
            self.admission_queue_depth,
            self.queue_timeout,
            cancel,
        )?;
        let instruction = instruction.unwrap_or(RERANK_INSTRUCTION);
        let mut options = options.clone();
        options
            .chat_template_kwargs
            .extend(crate::types::reasoning_template_kwargs(None, Some(false), None));
        options.adapters = self.lora_set(&options)?;
        let scope = options.cache_namespace();
        let mut scores = Vec::with_capacity(pairs.len());
        let mut total_tokens: u32 = 0;
        for (query, document) in pairs {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(JoshuaError::Cancelled);
            }
            let messages = [
                ChatMessage::text("system", RERANK_JUDGE),
                ChatMessage::text(
                    "user",
                    format!("<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"),
                ),
            ];
            let tokens = self.tokenize_chat(&messages, None, &options)?;
            if tokens.is_empty() {
                return Err(JoshuaError::InvalidRequest("a rerank prompt has no tokens".into()));
            }
            if tokens.len() >= self.n_ctx as usize {
                return Err(JoshuaError::PromptTooLong(tokens.len(), self.n_ctx as usize));
            }
            total_tokens = total_tokens.saturating_add(tokens.len() as u32);
            // The pool never reuses a whole prompt, so at least the last
            // token is fed and its logits come back.
            let (mut session, n_reused) =
                self.acquire_session(&tokens, false, scope, options.adapters.as_ref())?;
            if n_reused > 0 {
                session.checkpoint_prefix(n_reused);
            }
            match self.prefill(&mut session, &tokens[n_reused..], n_reused) {
                Ok(logits) => {
                    self.release_model(session, tokens, scope);
                    let (Some(&y), Some(&n)) =
                        (logits.get(yes as usize), logits.get(no as usize))
                    else {
                        return Err(JoshuaError::Inference(
                            "the model's logits do not cover its `yes`/`no` tokens".into(),
                        ));
                    };
                    scores.push(1.0 / (1.0 + (n - y).exp()));
                }
                Err(e) => {
                    if session.clear_state() {
                        self.release_model(session, Vec::new(), scope);
                    }
                    return Err(e);
                }
            }
        }
        Ok((scores, total_tokens))
    }

    /// Each of `tokens`' log-probability given the tokens before it, with
    /// the `top` likeliest alternatives at each position (see
    /// [`Completion::prompt_logprobs`]).  Runs inside a generation's
    /// admission permit: the prompt is fed from position 0 on a fresh
    /// candle session in the bounded slices [`Engine::perplexity`] uses,
    /// and the session is parked holding all but the prompt's last token,
    /// so generation picks it up with only that token left to feed.  The
    /// prompt's shared head (`root`) still becomes a prefix-cache root,
    /// though generation then starts past it.
    fn score_prompt(
        &self,
        tokens: &[u32],
        root: Option<usize>,
        top: u32,
        scope: Option<crate::affinity::Scope>,
        adapters: Option<&Arc<crate::lora::ActiveSet>>,
    ) -> Result<Vec<crate::types::TokenLogprob>> {
        if self.arch_error.is_some() {
            return Err(JoshuaError::InvalidRequest(
                "`prompt_logprobs` needs the CPU/GPU backend, which this model has none of"
                    .to_string(),
            ));
        }
        let mut entries: Vec<crate::types::TokenLogprob> = tokens
            .iter()
            .map(|&token| crate::types::TokenLogprob {
                token,
                ..Default::default()
            })
            .collect();
        let (mut session, _) = self.acquire_session(&[], false, scope, adapters)?;
        let all_positions = session.supports_speculative();
        let scored = score_window(
            &mut session,
            tokens,
            all_positions,
            &self.dense_device,
            &mut |from, targets, rows| {
                for (i, row) in rows.iter().enumerate() {
                    if let Some(&target) = targets.get(i + 1) {
                        let scored = token_logprob(row, target, top);
                        let entry = &mut entries[from + i + 1];
                        entry.logprob = scored.logprob;
                        entry.top = scored.top;
                        entry.rank = scored.rank;
                    }
                }
            },
        );
        // A recurrent session cannot be cut back to the prompt's shared head,
        // so when that head's prefix-cache root is wanted the session is
        // cleared and generation reads the prompt again, storing the root.
        let reread = root.is_some_and(|r| {
            r < tokens.len()
                && !session.supports_truncate()
                && session.supports_snapshot()
                && self.root_wanted(&tokens[..r], scope)
                // A root the cache cannot hold is not worth a second read.
                && self.root_may_fit(&session, r, tokens.len())
        });
        match scored {
            // All but the last token, which generation feeds for its logits.
            Ok(fed) if !reread && (fed < tokens.len() || session.truncate_to(fed - 1)) => {
                let kept = fed.min(tokens.len() - 1);
                // Generation starts past the shared head, so its root is
                // stored here, from the session cut back to the head.
                let root = root.filter(|&r| {
                    r <= kept
                        && session.supports_snapshot()
                        && session.supports_truncate()
                        && self.root_wanted(&tokens[..r], scope)
                });
                if let Some(r) = root {
                    self.store_root(&session, &tokens[..r], kept, scope);
                }
                self.release_model(session, tokens[..kept].to_vec(), scope);
            }
            Ok(_) => {
                if session.clear_state() {
                    self.release_model(session, Vec::new(), scope);
                }
            }
            Err(e) => {
                if session.clear_state() {
                    self.release_model(session, Vec::new(), scope);
                }
                return Err(e);
            }
        }
        self.place_prompt(&mut entries, true);
        Ok(entries)
    }

    /// Place prompt entries in the prompt's text (each entry's `start` and
    /// `offset`), decoding with special tokens left out or, unless
    /// `skip_special`, written out; returns the text's length in
    /// characters.
    pub fn place_prompt(
        &self,
        entries: &mut [crate::types::TokenLogprob],
        skip_special: bool,
    ) -> usize {
        let Ok(tokenizer) = self.tokenizer() else {
            return 0;
        };
        let mut text = tokenizer.decode_stream(skip_special);
        let (mut bytes, mut chars) = (0, 0);
        for entry in entries {
            entry.start = bytes;
            entry.offset = chars;
            entry.answer = true;
            if let Ok(Some(piece)) = text.step(entry.token) {
                bytes += piece.len();
                chars += piece.chars().count();
            }
        }
        chars
    }

    /// Detokenize `tokens` back to text — the inverse of
    /// [`Engine::tokenize`], and what a vLLM / llama.cpp client expects from
    /// `POST /v1/detokenize`.
    ///
    /// `skip_special_tokens` matches the convention of the same name on the
    /// tokenizer: `true` drops BOS/EOS/padding, `false` keeps whatever the
    /// ids decode to.  Ids outside the vocabulary are rejected by the
    /// tokenizer rather than silently skipped, so a caller that passed the
    /// wrong model gets an error instead of plausible-looking text.
    pub fn detokenize(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer()?
            .decode(tokens, skip_special_tokens)
            .map_err(|e| JoshuaError::Tokenization(e.to_string()))
    }

    /// One token's bytes on its own, out of context (a logprob entry's
    /// `token` and `bytes`): byte-fallback and byte-level tokens give
    /// their byte, a word-initial marker gives its space, and a special
    /// token gives its name.
    pub fn token_piece(&self, id: u32) -> Vec<u8> {
        self.tokenizer()
            .ok()
            .and_then(|tokenizer| tokenizer.id_to_token(id))
            .map(|token| token_bytes(&token))
            .unwrap_or_default()
    }

    /// Each token's piece: the bytes it adds to the decoded text
    /// (llama-server's `/tokenize` `with_pieces`).  A piece is decoded in
    /// the context of the few tokens before it, so a word-initial space
    /// stays on the token that carries it; a token that is not whole UTF-8
    /// on its own (a byte-fallback or byte-level fragment) gives its bytes.
    pub fn token_pieces(&self, ids: &[u32]) -> Result<Vec<Vec<u8>>> {
        const CONTEXT: usize = 4;
        (0..ids.len())
            .map(|i| {
                let start = i.saturating_sub(CONTEXT);
                let before = self.detokenize(&ids[start..i], false)?;
                let with = self.detokenize(&ids[start..=i], false)?;
                Ok(match with.strip_prefix(before.as_str()) {
                    Some(piece) if !piece.contains('\u{FFFD}') => piece.as_bytes().to_vec(),
                    _ => self
                        .tokenizer()?
                        .id_to_token(ids[i])
                        .map(|token| token_bytes(&token))
                        .unwrap_or_default(),
                })
            })
            .collect()
    }

    /// The vocabulary size, for the tokenizer endpoints that report it and
    /// the checks on requested token ids.  Counted once: the tokenizer
    /// builds its whole vocabulary map to count it.
    pub fn vocab_size(&self) -> usize {
        if self.is_sllm() {
            0
        } else {
            *self
                .vocab_len
                .get_or_init(|| self.tokenizer.get_vocab_size(true))
        }
    }

    /// Count the prompt tokens a chat request will use, without running the
    /// model.  Useful for API usage figures and admission checks; media
    /// messages count only their text portion.
    pub fn count_chat_tokens(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<u32> {
        if self.is_sllm() {
            self.validate_generation_request(messages, tools, options)?;
            let count = messages
                .iter()
                .map(|message| message.content.split_whitespace().count())
                .sum::<usize>();
            return u32::try_from(count)
                .map_err(|_| JoshuaError::InvalidRequest("prompt is too large".into()));
        }
        self.tokenize_chat(messages, tools, options)
            .map(|tokens| tokens.len() as u32)
    }

    /// The prompt tokens a chat request renders to (vLLM's chat
    /// `/tokenize`), without running the model.
    pub fn tokenize_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<Vec<u32>> {
        let (messages, tools) = self.stable_chat(messages, tools, false);
        let rendered = self.render_chat(&messages, tools.as_deref(), options)?;
        self.tokenize(&rendered.text, rendered.add_special_tokens)
    }

    /// [`Engine::tokenize_chat`] for a turn that continues earlier tokens
    /// (Ollama's `context`, which ends inside the last answer): what the
    /// chat template puts after an answer and before the new turn's
    /// generation prompt, so the earlier answer is closed as a whole
    /// conversation would close it.  It is rendered after a stand-in
    /// exchange and cut after the stand-in answer, so a new system message
    /// stays in the turn.  A template that does not show that answer, or
    /// will not render a system message there, gets the turn alone, without
    /// the BOS its template puts first (the earlier tokens already start
    /// with it).  The tokenizer adds no special tokens either way.
    pub fn tokenize_chat_turn(
        &self,
        messages: &[ChatMessage],
        options: &GenerationOptions,
    ) -> Result<Vec<u32>> {
        const ANSWER: &str = "\u{E000}joshua-earlier-answer\u{E000}";
        let mut conversation = vec![
            ChatMessage::text("user", "\u{E000}"),
            ChatMessage::text("assistant", ANSWER),
        ];
        conversation.extend(messages.iter().cloned());
        let (conversation, tools) = self.stable_chat(&conversation, None, false);
        if let Ok(rendered) = self.render_chat(&conversation, tools.as_deref(), options) {
            if let Some(at) = rendered.text.find(ANSWER) {
                return self.tokenize(&rendered.text[at + ANSWER.len()..], false);
            }
        }
        let (messages, tools) = self.stable_chat(messages, None, false);
        let rendered = self.render_chat(&messages, tools.as_deref(), options)?;
        let bos = self.template_tokens.0.as_str();
        let text = match rendered.text.strip_prefix(bos) {
            Some(rest) if !bos.is_empty() => rest,
            _ => rendered.text.as_str(),
        };
        self.tokenize(text, false)
    }

    /// The BOS token the chat template starts a conversation with, if the
    /// model has one.
    pub fn bos_token(&self) -> Option<u32> {
        let bos = self.template_tokens.0.as_str();
        (!bos.is_empty())
            .then(|| self.tokenizer().ok()?.token_to_id(bos))
            .flatten()
    }

    /// Each token's vocabulary entry as the tokenizer spells it (vLLM's
    /// `/tokenize` `token_strs`), e.g. `Ġhello` for a byte-level BPE.
    pub fn token_strings(&self, ids: &[u32]) -> Vec<String> {
        let Ok(tokenizer) = self.tokenizer() else {
            return Vec::new();
        };
        ids.iter()
            .map(|&id| tokenizer.id_to_token(id).unwrap_or_default())
            .collect()
    }

    /// The conversation a chat request's prompt is rendered from: its tools
    /// in the order this set was first seen and, with
    /// [`EngineOptions::env_to_user`], the system prompt's `<env>` block
    /// moved to the first user message, so cached prompt state still matches
    /// where the client varies the prompt's head for no semantic reason (see
    /// [`crate::prompt_stability`]).  Only a prompt that is generated from
    /// (`run`) records a new tool order; one that is only rendered or
    /// counted looks it up.
    fn stable_chat<'a>(
        &self,
        messages: &'a [ChatMessage],
        tools: Option<&'a [Tool]>,
        run: bool,
    ) -> (
        std::borrow::Cow<'a, [ChatMessage]>,
        Option<std::borrow::Cow<'a, [Tool]>>,
    ) {
        use std::borrow::Cow;
        let reordered = tools.and_then(|t| {
            if run {
                self.tool_orders.stable(t)
            } else {
                self.tool_orders.peek(t)
            }
        });
        let tools = match reordered {
            Some(tools) => Some(Cow::Owned(tools)),
            None => tools.map(Cow::Borrowed),
        };
        let moved = if self.env_to_user {
            crate::prompt_stability::env_to_user(messages)
        } else {
            None
        };
        let messages = match moved {
            Some(messages) => Cow::Owned(messages),
            None => Cow::Borrowed(messages),
        };
        (messages, tools)
    }

    /// Tokenize a raw prompt: text parts are encoded without a chat
    /// template, token parts are taken as they are (llama-server's
    /// `tokenize_mixed`).  Only the first part, when it is text, gets the
    /// tokenizer's special tokens, and only if
    /// [`RawPrompt::add_special_tokens`] is set.  Token ids outside the
    /// vocabulary are rejected.
    pub fn tokenize_prompt(&self, prompt: &RawPrompt) -> Result<Vec<u32>> {
        if self.is_sllm() {
            return Err(JoshuaError::InvalidRequest(
                "SLLM checkpoints do not expose tokenization".into(),
            ));
        }
        let has_ids = prompt
            .parts
            .iter()
            .any(|p| matches!(p, PromptPart::Tokens(_)));
        let vocab = if has_ids { self.vocab_size() } else { 0 };
        let mut tokens = Vec::new();
        for (i, part) in prompt.parts.iter().enumerate() {
            match part {
                PromptPart::Text(text) => {
                    let special = i == 0 && prompt.add_special_tokens;
                    tokens.extend(self.tokenize(text, special)?);
                }
                PromptPart::Tokens(ids) => {
                    if let Some(bad) = ids.iter().find(|&&id| id as usize >= vocab) {
                        return Err(JoshuaError::InvalidRequest(format!(
                            "prompt token {bad} is outside the vocabulary of {vocab} tokens"
                        )));
                    }
                    tokens.extend_from_slice(ids);
                }
            }
        }
        Ok(tokens)
    }

    /// Build a fill-in-the-middle prompt the way llama-server's `/infill`
    /// does (see [`crate::fim::format_infill`]), for this model's FIM
    /// tokens and context window.  The prefix, suffix, extra files and
    /// prompt are tokenized as plain text (special-token strings in them
    /// stay text).  `n_predict` of -1 means no output limit.  `add_bos`
    /// puts the tokenizer's BOS (when it has one) in front of the prefix,
    /// as llama-server does; vLLM's `add_special_tokens: false` turns it
    /// off.
    #[allow(clippy::too_many_arguments)]
    pub fn format_infill(
        &self,
        input_prefix: &str,
        input_suffix: &str,
        input_extra: &[crate::fim::InfillChunk],
        prompt: &str,
        n_predict: i64,
        spm: bool,
        add_bos: bool,
    ) -> Result<Vec<u32>> {
        let tokenizer = self.tokenizer()?;
        let plain = self.plain_tokenizer.get_or_init(|| {
            let mut t = tokenizer.clone();
            t.set_encode_special_tokens(true);
            t
        });
        let tokenize = |s: &str| -> Vec<u32> {
            plain
                .encode(s, false)
                .map(|e| e.get_ids().to_vec())
                .unwrap_or_default()
        };
        // The tokenizer adds a BOS when its special-token wrapper puts one
        // in front of ordinary text.
        let bos = if !add_bos {
            None
        } else {
            let with = self.tokenize("a", true)?;
            let without = self.tokenize("a", false)?;
            (with.len() > without.len() && with.first() != without.first()).then(|| with[0])
        };
        crate::fim::format_infill(
            &self.fim,
            &tokenize,
            tokenize(input_prefix),
            tokenize(input_suffix),
            input_extra,
            &tokenize(prompt),
            crate::fim::InfillLimits {
                n_batch: crate::fim::DEFAULT_INFILL_BATCH,
                n_predict,
                n_ctx: self.n_ctx as usize,
            },
            spm,
            bos,
        )
        .map_err(JoshuaError::InvalidRequest)
    }

    /// The prompt a chat request renders to, without running the model
    /// (llama-server's `/apply-template`): the chat template with the
    /// request's template controls — generation prompt, assistant prefill,
    /// its own template, the `developer` role mapping — over the same
    /// tool order and messages generation uses.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<String> {
        let (messages, tools) = self.stable_chat(messages, tools, false);
        self.render_chat(&messages, tools.as_deref(), options)
            .map(|r| r.text)
    }

    /// Whether `prompt` leaves the model inside a reasoning block, so its
    /// output starts there ([`Completion::reasoning_open`]): the one rule
    /// for every prompt, [`crate::reasoning::ReasoningFormat::prompt_opens_reasoning`]
    /// on the prompt's text, with token ids decoded first.  The text is the
    /// whole prompt, so a `truncate_prompt_tokens` cut does not change it.
    fn prompt_opens_reasoning(&self, prompt: &PromptSource<'_>) -> bool {
        if !self.reasoning_format.is_some() {
            return false;
        }
        match prompt {
            PromptSource::Text { text, .. } => self.reasoning_format.prompt_opens_reasoning(text),
            PromptSource::Tokens(tokens) => self
                .detokenize(tokens, false)
                .is_ok_and(|text| self.reasoning_format.prompt_opens_reasoning(&text)),
        }
    }

    /// Device the routed-expert pool of a MoE model lives on: the compute
    /// device, or the CPU when the experts stay in host RAM (see
    /// [`EngineOptions::expert_placement`]).
    pub fn expert_device(&self) -> &Device {
        &self.expert_device
    }

    /// Device holding the dense projections after automatic placement.
    pub fn dense_device(&self) -> &Device {
        &self.dense_device
    }

    /// The resolved bounded VRAM expert-cache byte budget the loaders get:
    /// what [`EngineOptions::device_expert_cache`] asked for, after the
    /// `auto` sizing and the #110 engagement decision.  `None` disables.
    pub fn device_expert_cache(&self) -> Option<u64> {
        self.device_expert_cache
    }

    /// Counters of the loaded model's device expert cache and, for a Qwen
    /// whole-expert cache, the split dispatch's phase timing (diagnostics;
    /// `None` without a cache or before a weight-sharing model is loaded).
    pub fn expert_cache_diagnostics(&self) -> Option<serde_json::Value> {
        let template = self.weights_template.lock().unwrap_or_else(|p| p.into_inner());
        let model = template.as_ref()?;
        expert_cache_diagnostics_json(model)
    }

    /// Number of sessions currently sharing the loaded weights of a
    /// weight-sharing architecture (the template counts as one), or 0 when
    /// no such template has been loaded.  Diagnostics.
    pub fn shared_weight_sessions(&self) -> usize {
        self.weights_template
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(QuantizedModel::shared_session_count)
            .unwrap_or(0)
    }

    /// The compute device inference runs on (CPU, or Metal/CUDA when the
    /// matching feature is enabled and a device is available).
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Generations/embeddings executing right now (admitted and holding a
    /// concurrency permit).  Reported to request routers as live load.
    pub fn in_flight(&self) -> usize {
        self.in_flight.active()
    }

    /// The admission cap: requests beyond this many in flight are rejected
    /// with [`JoshuaError::Overloaded`] (see [`Engine::with_max_concurrency`]).
    pub fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Snapshot of iteration-level continuous-batching decode counters.
    pub fn batch_decode_stats(&self) -> crate::batch_decode::BatchDecodeStats {
        self.batch_decode.stats()
    }

    // ─── Prompt formatting ────────────────────────────────────────────────────

    /// Whether the loaded GGUF ships its own chat template.
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    /// What this model's reasoning controls do (see
    /// [`crate::reasoning::ReasoningSupport::of`]): each `reasoning_effort`
    /// rendered through its chat template the way a request's would be.
    pub fn reasoning_support(&self) -> crate::reasoning::ReasoningSupport {
        use crate::reasoning::ReasoningSupport;
        let messages = [ChatMessage::text("user", "Hi")];
        // Without a usable template a prompt is ChatML, which has no
        // switches: nothing to choose (and no fallback warning per probe).
        ReasoningSupport::of(&self.reasoning_format, |effort| {
            let options = ReasoningSupport::probe(effort);
            let render = crate::template::RenderOptions::for_request(&options, false);
            self.chat_template
                .as_ref()?
                .render_with_options(&messages, None, &options.chat_template_kwargs, render)
                .ok()
        })
    }

    /// The source of the chat template the model renders prompts with,
    /// when it has one (the GGUF's own or `--chat-template`).
    pub fn chat_template_source(&self) -> Option<&str> {
        self.chat_template.as_ref().map(ChatTemplate::source)
    }

    /// The default model-level tool-call format: the operator's
    /// `--tool-call-parser`, else the family its embedded chat template
    /// teaches, else its architecture's, else the generic Hermes / Qwen /
    /// Mistral reader (see [`crate::tools::ToolCallFormat::select`]).
    /// For a particular request, use [`Engine::tool_call_format_for_request`]
    /// because an unusable template falls back to ChatML.
    pub fn tool_call_format(&self) -> crate::tools::ToolCallFormat {
        tool_call_format(
            self.tool_call_parser,
            self.chat_template.as_ref(),
            self.arch,
        )
    }

    /// Select the parser from the template that renders these exact messages
    /// and request variables. Use this with [`Engine::complete_chat`] when
    /// parsing its result; an unusable template falls back to the generic
    /// Hermes format. The render is repeated when generation starts.
    pub fn tool_call_format_for_request(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<crate::tools::ToolCallFormat> {
        if self.tool_call_parser.is_some() {
            return Ok(self.tool_call_format());
        }
        let rendered = if has_media(messages) {
            self.render_chat_marked(messages, tools, options)?
        } else {
            let (messages, tools) = self.stable_chat(messages, tools, false);
            self.render_chat(&messages, tools.as_deref(), options)?
        };
        Ok(crate::tools::ToolCallFormat::select(
            self.tool_call_parser,
            rendered.tool_call_format,
            self.arch,
        ))
    }

    /// Render `messages` with media markers inserted (without decoding image
    /// bytes) and tools in their stable order, for callers that only need the
    /// template's output (prompt preflight and tool-call parser selection).
    fn render_chat_marked(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<RenderedChat> {
        let marked = mark_message_media(messages);
        let (marked, tools) = self.stable_chat(&marked, tools, false);
        self.render_chat(&marked, tools.as_deref(), options)
    }

    /// Format messages as a ChatML prompt and end it as `render` asks: with
    /// the assistant turn header (the default), with nothing, or with the
    /// final message left open for the model to continue.
    ///
    /// When tools are supplied, a Hermes-style system block advertising them
    /// is prepended — the same convention our tool-call parser understands.
    fn format_chatml_prompt(
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        render: crate::template::RenderOptions,
    ) -> String {
        let mut prompt = String::new();
        if let Some(tools) = tools.filter(|t| !t.is_empty()) {
            prompt.push_str(
                "<|im_start|>system\n\
                 # Tools\n\n\
                 You may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n\
                 <tools>\n",
            );
            for tool in tools {
                if let Ok(json) = serde_json::to_string(tool) {
                    prompt.push_str(&json);
                    prompt.push('\n');
                }
            }
            prompt.push_str(
                "</tools>\n\n\
                 For each function call, return a json object with function name and arguments \
                 within <tool_call></tool_call> XML tags:\n\
                 <tool_call>\n\
                 {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
                 </tool_call><|im_end|>\n",
            );
        }
        let open = render.continue_final_message && !messages.is_empty();
        for (i, msg) in messages.iter().enumerate() {
            prompt.push_str("<|im_start|>");
            prompt.push_str(&msg.role);
            prompt.push('\n');
            prompt.push_str(&msg.content);
            if open && i + 1 == messages.len() {
                return prompt;
            }
            prompt.push_str("<|im_end|>\n");
        }
        if render.add_generation_prompt || render.continue_final_message {
            prompt.push_str("<|im_start|>assistant\n");
        }
        prompt
    }

    /// Whether a chat request continues its final message: what
    /// [`GenerationOptions::continue_final_message`] says, or — left unset —
    /// whether the conversation ends with an assistant message that has no
    /// tool calls (llama-server's and Anthropic's assistant prefill).
    fn continues_final_message(messages: &[ChatMessage], options: &GenerationOptions) -> bool {
        match options.continue_final_message {
            Some(continues) => continues,
            None => messages
                .last()
                .is_some_and(|m| m.role == "assistant" && m.tool_calls.is_none()),
        }
    }

    /// Format messages into the prompt the model was trained on.
    ///
    /// Uses the request's own template ([`GenerationOptions::chat_template`],
    /// when the server trusts them, with render errors the client's), else
    /// the GGUF-embedded chat template, else (or if that template fails to
    /// render) ChatML.  [`GenerationOptions::chat_template_kwargs`] are
    /// extra template variables; the ChatML fallback has no switches and
    /// ignores them.
    fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<RenderedChat> {
        self.check_request_template(options)?;
        let continues = Self::continues_final_message(messages, options);
        let render = crate::template::RenderOptions::for_request(options, continues);
        let vars = &options.chat_template_kwargs;
        // A rendered chat template already contains every special token
        // (including BOS), so the tokenizer must not add them again.
        if let Some(source) = &options.chat_template {
            let (bos, eos) = self.template_tokens.clone();
            let template = ChatTemplate::new(source.clone(), bos, eos)
                .with_special_tokens(self.special_tokens.clone())
                .with_fuel(Some(crate::template::REQUEST_TEMPLATE_FUEL));
            return template
                .render_with_options(messages, tools, vars, render)
                .map(|text| RenderedChat {
                    text,
                    add_special_tokens: false,
                    tool_call_format: template.tool_call_format(),
                })
                .map_err(JoshuaError::InvalidRequest);
        }
        if let Some(template) = &self.chat_template {
            match template.render_with_options(messages, tools, vars, render) {
                Ok(text) => {
                    return Ok(RenderedChat {
                        text,
                        add_special_tokens: false,
                        tool_call_format: template.tool_call_format(),
                    })
                }
                Err(e) => {
                    tracing::warn!("GGUF chat template unusable, falling back to ChatML: {e}");
                }
            }
        }
        let mapped = crate::template::map_developer_role(messages, None);
        let sanitized = crate::template::sanitize_messages(&mapped, &self.special_tokens);
        Ok(RenderedChat {
            text: Self::format_chatml_prompt(&sanitized, tools, render),
            add_special_tokens: true,
            tool_call_format: Some(crate::tools::ToolCallFormat::Generic),
        })
    }
    // ─── Completion ───────────────────────────────────────────────────────────

    /// Run a chat completion.
    ///
    /// Messages are formatted with the model's own chat template when the
    /// GGUF provides one (`tokenizer.chat_template` metadata), with ChatML as
    /// the fallback.  Returns `(generated_text, usage, prefill_tps, decode_tps)`.
    pub fn complete(
        &self,
        messages: &[ChatMessage],
        options: &GenerationOptions,
    ) -> Result<(String, UsageInfo, f64, f64)> {
        self.complete_chat(messages, None, options)
    }

    /// Run a chat completion with optional tool definitions.
    ///
    /// Tools are exposed to the chat template as the standard `tools`
    /// variable so the model is instructed how to emit calls; parse the
    /// generated text with [`crate::tools::parse_tool_calls`] using
    /// [`Engine::tool_call_format_for_request`] to extract them.
    pub fn complete_chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<(String, UsageInfo, f64, f64)> {
        self.complete_chat_detailed(messages, tools, options)
            .map(Completion::into_tuple)
    }

    /// [`Engine::complete_chat`] with the matched stop sequence included.
    pub fn complete_chat_detailed(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<Completion> {
        self.complete_chat_inner(messages, tools, options, None, None)
    }

    /// [`Engine::complete_chat`] that reports text as it is decoded.
    ///
    /// `on_text` receives newly decoded text, not raw token ids: byte-level
    /// tokenizers may hold back a partial UTF-8 character until the next
    /// token completes it.  When `stop_sequences` is non-empty the engine
    /// withholds a tail as long as the longest stop sequence, so a sequence
    /// that spans token boundaries is never sent to the caller; the tail is
    /// flushed when decoding ends normally.
    ///
    /// The callback runs on the decoding thread.  It should hand the text to
    /// another thread or channel rather than block, because every call sits
    /// on the per-token path.
    pub fn complete_chat_streaming(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<(String, UsageInfo, f64, f64)> {
        self.complete_chat_streaming_detailed(messages, tools, options, cancel, on_text)
            .map(Completion::into_tuple)
    }

    /// [`Engine::complete_chat_streaming`] with the matched stop sequence.
    pub fn complete_chat_streaming_detailed(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Completion> {
        self.complete_chat_inner(
            messages,
            tools,
            options,
            Some(cancel),
            Some(TextSink::Text(on_text)),
        )
    }

    /// [`Engine::complete_chat_streaming_detailed`] with the text split into
    /// reasoning and answer as it is decoded (see [`crate::reasoning`]):
    /// `on_split` gets each step's [`crate::reasoning::Split`], and a last
    /// one with whatever the splitter held back once decoding ends.  The
    /// split starts from the prompt state the returned
    /// [`Completion::reasoning_open`] reports, so it matches
    /// [`crate::reasoning::split`] of the whole text.  For a model without
    /// a reasoning format everything is answer.
    pub fn complete_chat_streaming_split(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        cancel: &AtomicBool,
        on_split: &mut dyn FnMut(crate::reasoning::Split),
    ) -> Result<Completion> {
        self.complete_chat_inner(
            messages,
            tools,
            options,
            Some(cancel),
            Some(TextSink::Split(on_split)),
        )
    }

    /// [`Engine::complete_chat`] that stops decoding once `cancel` is set.
    ///
    /// The flag is checked before every decoded token, so a caller whose
    /// client has gone away (the HTTP server sets it when the request is
    /// dropped) frees its permit and session after at most one more step
    /// instead of generating up to `max_tokens` for nobody.  A cancelled
    /// generation returns the text decoded so far; the pooled session is
    /// left exactly as after a `max_tokens` stop, so it stays reusable.
    pub fn complete_chat_cancellable(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        cancel: &AtomicBool,
    ) -> Result<(String, UsageInfo, f64, f64)> {
        self.complete_chat_cancellable_detailed(messages, tools, options, cancel)
            .map(Completion::into_tuple)
    }

    /// [`Engine::complete_chat_cancellable`] with the matched stop sequence.
    pub fn complete_chat_cancellable_detailed(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        cancel: &AtomicBool,
    ) -> Result<Completion> {
        self.complete_chat_inner(messages, tools, options, Some(cancel), None)
    }

    pub fn validate_generation_request(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<()> {
        if !self.is_sllm() {
            return Ok(());
        }
        if self.npu.is_some() || self.speculative.is_some() {
            return Err(JoshuaError::InvalidRequest(
                "SLLM generation cannot use GGUF NPU or speculative backends".into(),
            ));
        }
        if tools.is_some_and(|tools| !tools.is_empty())
            || messages.iter().any(|message| {
                message
                    .images
                    .as_ref()
                    .is_some_and(|images| !images.is_empty())
                    || message.tool_calls.as_ref().is_some_and(|calls| {
                        !calls.is_null() && calls.as_array().is_none_or(|calls| !calls.is_empty())
                    })
                    || message.tool_call_id.is_some()
                    || message.name.is_some()
                    || message.reasoning_content.is_some()
                    || !matches!(
                        message.role.as_str(),
                        "system" | "developer" | "user" | "assistant"
                    )
            })
        {
            return Err(JoshuaError::InvalidRequest(
                "SLLM supports text role/content messages; media and tool calls are unsupported"
                    .into(),
            ));
        }
        if messages.is_empty()
            || messages
                .iter()
                .all(|message| message.content.trim().is_empty())
        {
            return Err(JoshuaError::InvalidRequest(
                "a non-empty SLLM prompt is required".into(),
            ));
        }
        let Some(backend) = &self.sllm else {
            unreachable!("SLLM validation only runs for SLLM engines");
        };
        let effective_budget = options
            .max_tokens
            .min(self.max_output_tokens)
            .min(backend.metadata().max_nodes);
        let mut effective_options = options.clone();
        effective_options.max_tokens = effective_budget;
        backend.validate_generation_options(&effective_options)?;
        if effective_options.top_p != 1.0
            || effective_options.top_k != 0
            || effective_options.min_p != 0.0
            || effective_options.repetition_penalty != 1.0
            || effective_options.presence_penalty != 0.0
            || effective_options.frequency_penalty != 0.0
        {
            return Err(JoshuaError::InvalidRequest(
                "SLLM supports temperature sampling only: use top_p=1, top_k=0, min_p=0, \
                 repetition_penalty=1 and zero presence/frequency penalties"
                    .into(),
            ));
        }
        if effective_options.context_window.is_some() {
            return Err(JoshuaError::InvalidRequest(
                "SLLM does not support stop sequences, token grammars, context-window overrides \
                 or chat-template options"
                    .into(),
            ));
        }
        Ok(())
    }

    fn complete_sllm(
        &self,
        backend: &crate::sllm::SllmBackend,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        mut on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) -> Result<Completion> {
        self.validate_generation_request(messages, tools, options)?;
        let _permit = InFlightGuard::acquire_with(
            &self.in_flight,
            self.max_concurrency,
            self.admission_queue_depth,
            self.queue_timeout,
            cancel,
        )?;
        if cancel.is_some_and(|cancel| cancel.load(Ordering::Relaxed)) {
            return Err(JoshuaError::Cancelled);
        }
        let mut options = options.clone();
        options.max_tokens = options
            .max_tokens
            .min(self.max_output_tokens)
            .min(backend.metadata().max_nodes);
        let generated = backend.generate(messages, tools, &options, cancel)?;
        if cancel.is_some_and(|cancel| cancel.load(Ordering::Relaxed)) {
            return Err(JoshuaError::Cancelled);
        }
        let total_tokens = generated
            .prompt_tokens
            .checked_add(generated.completion_tokens)
            .ok_or_else(|| JoshuaError::Inference("SLLM usage overflow".into()))?;
        if let Some(on_text) = on_text.as_deref_mut() {
            on_text(&generated.text);
        }
        let stop_type = match generated.finish_reason {
            crate::sllm::SllmFinishReason::Stop => StopType::Eos,
            crate::sllm::SllmFinishReason::Length => StopType::Limit,
        };
        let mut completion = Completion::empty(stop_type);
        completion.text = generated.text;
        completion.usage = UsageInfo {
            prompt_tokens: generated.prompt_tokens,
            completion_tokens: generated.completion_tokens,
            total_tokens,
            ..UsageInfo::default()
        };
        completion.decode_tps =
            generated.completion_tokens as f64 / generated.decode_seconds.max(f64::MIN_POSITIVE);
        completion.timings = Timings::new(
            0,
            generated.prompt_tokens,
            0.0,
            generated.completion_tokens,
            generated.decode_seconds * 1000.0,
        );
        Ok(completion)
    }

    fn complete_chat_inner(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        sink: Option<TextSink<'_>>,
    ) -> Result<Completion> {
        if let Some(backend) = &self.sllm {
            return self.stream_to(sink, false, |on_text| {
                self.complete_sllm(backend, messages, tools, options, cancel, on_text)
            });
        }
        let (messages, tools) = self.stable_chat(messages, tools, true);
        let (messages, tools) = (&*messages, tools.as_deref());
        // Multimodal branch: messages carrying images go through a
        // media-capable NPU/llama.cpp plugin session.
        if messages
            .iter()
            .any(|m| m.images.as_ref().is_some_and(|i| !i.is_empty()))
        {
            let (marked_messages, images) = resolve_message_media(messages)?;
            let rendered = self.render_chat(&marked_messages, tools, options)?;
            // The plugin tokenizes this text, so the rule reads it directly.
            let reasoning_open = self.reasoning_format.prompt_opens_reasoning(&rendered.text);
            return self.stream_to(sink, reasoning_open, |on_text| {
                self.complete_media(
                    &rendered.text,
                    &images,
                    reasoning_open,
                    options,
                    cancel,
                    on_text,
                )
            });
        }
        let rendered = self.render_chat(messages, tools, options)?;
        let root = self.prompt_root_chars(messages, tools, options, &rendered.text);
        self.complete_source(
            PromptSource::Text {
                text: &rendered.text,
                add_special_tokens: rendered.add_special_tokens,
                root_chars: root,
            },
            options,
            cancel,
            sink,
        )
    }

    /// [`Engine::complete_with`] for a prompt whose reasoning state is
    /// worked out here, once, for both the decode loop and a split stream.
    fn complete_source(
        &self,
        prompt: PromptSource<'_>,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        sink: Option<TextSink<'_>>,
    ) -> Result<Completion> {
        let reasoning_open = self.prompt_opens_reasoning(&prompt);
        self.stream_to(sink, reasoning_open, |on_text| {
            self.complete_with(prompt, reasoning_open, options, cancel, on_text)
        })
    }

    /// Run `generate` with `sink`'s text callback.  A split sink gets the
    /// text through a [`crate::reasoning::ReasoningSplitter`] that starts
    /// from `reasoning_open`, flushed once generation succeeds.
    fn stream_to(
        &self,
        sink: Option<TextSink<'_>>,
        reasoning_open: bool,
        generate: impl FnOnce(Option<&mut (dyn FnMut(&str) + '_)>) -> Result<Completion>,
    ) -> Result<Completion> {
        match sink {
            None => generate(None),
            Some(TextSink::Text(on_text)) => generate(Some(on_text)),
            Some(TextSink::Split(on_split)) => {
                let mut splitter = crate::reasoning::ReasoningSplitter::new(
                    self.reasoning_format.clone(),
                    reasoning_open,
                );
                let result = {
                    let on_text: &mut dyn FnMut(&str) =
                        &mut |delta: &str| on_split(splitter.push(delta));
                    generate(Some(on_text))
                };
                if result.is_ok() {
                    on_split(splitter.finish());
                }
                result
            }
        }
    }

    // ─── Raw-prompt completion ────────────────────────────────────────────────

    /// Complete a raw prompt — text, token ids or both, with no chat
    /// template (see [`RawPrompt`]).  This is the generation behind
    /// `/v1/completions`, llama-server's `/completion` and `/infill`, and
    /// Ollama's `raw` generate.  The result carries the same metadata as a
    /// chat completion: stop type, cached tokens, timings, token ids.
    pub fn complete_prompt(
        &self,
        prompt: &RawPrompt,
        options: &GenerationOptions,
    ) -> Result<Completion> {
        self.complete_prompt_inner(prompt, options, None, None)
    }

    /// [`Engine::complete_prompt`] that stops decoding once `cancel` is set
    /// (see [`Engine::complete_chat_cancellable`]).
    pub fn complete_prompt_cancellable(
        &self,
        prompt: &RawPrompt,
        options: &GenerationOptions,
        cancel: &AtomicBool,
    ) -> Result<Completion> {
        self.complete_prompt_inner(prompt, options, Some(cancel), None)
    }

    /// [`Engine::complete_prompt`] that reports text as it is decoded, with
    /// the same contract as [`Engine::complete_chat_streaming`]: `on_text`
    /// gets decoded text on the decoding thread, a stop sequence is never
    /// sent, and decoding stops once `cancel` is set.
    pub fn complete_prompt_streaming(
        &self,
        prompt: &RawPrompt,
        options: &GenerationOptions,
        cancel: &AtomicBool,
        on_text: &mut dyn FnMut(&str),
    ) -> Result<Completion> {
        self.complete_prompt_inner(prompt, options, Some(cancel), Some(TextSink::Text(on_text)))
    }

    /// [`Engine::complete_prompt_streaming`] with the text split into
    /// reasoning and answer as it is decoded, from where the prompt leaves
    /// the reasoning (open when it ends inside a reasoning block), as
    /// [`Engine::complete_chat_streaming_split`] does for a chat.
    pub fn complete_prompt_streaming_split(
        &self,
        prompt: &RawPrompt,
        options: &GenerationOptions,
        cancel: &AtomicBool,
        on_split: &mut dyn FnMut(crate::reasoning::Split),
    ) -> Result<Completion> {
        self.complete_prompt_inner(prompt, options, Some(cancel), Some(TextSink::Split(on_split)))
    }

    fn complete_prompt_inner(
        &self,
        prompt: &RawPrompt,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        sink: Option<TextSink<'_>>,
    ) -> Result<Completion> {
        if self.is_sllm() {
            let [PromptPart::Text(text)] = prompt.parts.as_slice() else {
                return Err(JoshuaError::InvalidRequest(
                    "SLLM raw completion accepts one text prompt; token-id prompts are unsupported"
                        .into(),
                ));
            };
            let messages = [ChatMessage::text("user", text.clone())];
            return self.complete_chat_inner(&messages, None, options, cancel, sink);
        }
        // A single text part keeps the text path (identical to
        // `complete_raw`); anything with token ids is tokenized here.
        let source = match prompt.parts.as_slice() {
            [PromptPart::Text(text)] => PromptSource::Text {
                text,
                add_special_tokens: prompt.add_special_tokens,
                root_chars: None,
            },
            _ => PromptSource::Tokens(self.tokenize_prompt(prompt)?),
        };
        self.complete_source(source, options, cancel, sink)
    }

    /// Run a multimodal completion: the plugin tokenises and prefills the
    /// marked prompt together with the media, then decode proceeds normally.
    fn complete_media(
        &self,
        prompt: &str,
        images: &[Vec<u8>],
        reasoning_open: bool,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) -> Result<Completion> {
        if options.prompt_logprobs.is_some() {
            // The images' embeddings are not tokens to score.
            return Err(JoshuaError::InvalidRequest(
                "`prompt_logprobs` is not supported with images".to_string(),
            ));
        }
        // Bound concurrent heavyweight generations before doing any work.
        let _permit = InFlightGuard::acquire_with(
            &self.in_flight,
            self.max_concurrency,
            self.admission_queue_depth,
            self.queue_timeout,
            cancel,
        )?;
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            // A generation cancelled before any work is an empty completion,
            // matching the decode loop's stop path (and the test contract).
            return Ok(Completion::empty(StopType::Cancelled));
        }
        let n_ctx = self.request_n_ctx(options)?;
        self.check_token_controls(options)?;
        // The plugin owns tokenisation, so the prompt length is unknown here;
        // clamp only to the server ceiling. The prompt is checked against the
        // request's window once prefill reports its length, and the decode
        // loop's in-context guard bounds the total length.
        let options = &self.clamp_options(options, None)?;
        if options.adapters.is_some() {
            return Err(JoshuaError::InvalidRequest(
                "LoRA adapters do not apply to requests with images, which run on the NPU \
                 plugin"
                    .to_string(),
            ));
        }

        // Acquire an NPU session (never by token prefix — the plugin owns
        // tokenisation here, so no history to match).
        let (mut session, _) = self.acquire_session(&[], true, options.cache_namespace(), None)?;
        if !session.supports_media() {
            // Repool the (text-capable) session before failing.
            if session.clear_state() {
                self.release_model(session, Vec::new(), options.cache_namespace());
            }
            return Err(JoshuaError::InvalidRequest(
                "this request contains images, which require a multimodal NPU plugin — \
                 run with --npu-plugin pointing at the llama.cpp adapter built with an \
                 mmproj (JOSHUA_LLAMA_MMPROJ) or another media-capable plugin"
                    .to_string(),
            ));
        }

        let prefill_start = Instant::now();
        let mut session_slot = Some(session);
        let result = session_slot
            .as_mut()
            .expect("session present")
            .media_prefill(prompt, images)
            .and_then(|(n_past, logits)| {
                // Only now is the prompt's length (text plus media positions)
                // known: reject it as the text path does rather than
                // returning an empty completion from a full window.
                if n_past >= n_ctx {
                    return Err(JoshuaError::PromptTooLong(n_past, n_ctx));
                }
                let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
                let s = session_slot.take().expect("session present");
                let (s, outcome) = self.decode_loop(
                    s,
                    logits,
                    n_past,
                    &[],
                    reasoning_open,
                    options,
                    cancel,
                    on_text,
                );
                session_slot = Some(s);
                let outcome = outcome?;
                Ok((n_past, prefill_ms, outcome))
            });
        let mut session = session_slot.expect("session restored");

        match result {
            Ok((n_past, prefill_ms, outcome)) => {
                // The session's token history is plugin-internal; repool only
                // after a clean reset.
                if session.clear_state() {
                    self.release_model(session, Vec::new(), options.cache_namespace());
                }
                let prefill_tps = if prefill_ms > 0.0 {
                    n_past as f64 / (prefill_ms / 1000.0)
                } else {
                    0.0
                };
                // Positions consumed by text tokens + media embeddings.
                Ok(Self::finished(
                    outcome,
                    n_past,
                    0,
                    prefill_ms,
                    prefill_tps,
                    reasoning_open,
                ))
            }
            Err(e @ (JoshuaError::PromptTooLong(..) | JoshuaError::InvalidRequest(_))) => {
                // A request error (such as token controls that leave nothing
                // to sample), not a backend fault: keep the session and
                // leave the circuit breaker alone.
                if session.clear_state() {
                    self.release_model(session, Vec::new(), options.cache_namespace());
                }
                Err(e)
            }
            Err(e) => {
                if let Some(npu) = &self.npu {
                    npu.record_failure(&npu.backend.name(), &e.to_string());
                }
                // No candle fallback exists for vision — propagate.
                Err(e)
            }
        }
    }

    /// Run completion from an arbitrary raw prompt string.  See
    /// [`Engine::complete_prompt`] for token-id prompts, cancellation,
    /// streaming and the full [`Completion`].
    pub fn complete_raw(
        &self,
        prompt: &str,
        options: &GenerationOptions,
    ) -> Result<(String, UsageInfo, f64, f64)> {
        self.complete_prompt(&RawPrompt::text(prompt), options)
            .map(Completion::into_tuple)
    }

    /// Assemble a [`Completion`] from a finished decode loop over a prompt of
    /// `n_prompt` tokens, `n_cached` of them reused.
    fn finished(
        outcome: DecodeOutcome,
        n_prompt: usize,
        n_cached: usize,
        prefill_ms: f64,
        prefill_tps: f64,
        reasoning_open: bool,
    ) -> Completion {
        let (n_prompt, n_cached) = (n_prompt as u32, n_cached as u32);
        let n_decoded = outcome.n_decoded;
        Completion {
            usage: UsageInfo {
                prompt_tokens: n_prompt,
                completion_tokens: n_decoded,
                total_tokens: n_prompt + n_decoded,
                prompt_tokens_details: Some(PromptTokensDetails {
                    cached_tokens: n_cached,
                }),
                completion_tokens_details: outcome.reasoning_tokens.map(|reasoning_tokens| {
                    crate::types::CompletionTokensDetails { reasoning_tokens }
                }),
            },
            text: outcome.response,
            prefill_tps,
            decode_tps: outcome.decode_tps,
            stop_sequence: outcome.stop_sequence,
            stop_type: outcome.stop_type,
            stop_token: outcome.stop_token,
            cached_tokens: n_cached,
            timings: Timings::new(
                n_cached,
                n_prompt - n_cached,
                prefill_ms,
                n_decoded,
                outcome.decode_ms,
            ),
            token_ids: outcome.token_ids,
            reasoning_open,
            reasoning_tokens: outcome.reasoning_tokens,
            logprobs: outcome.logprobs,
            prompt_logprobs: Vec::new(),
        }
    }

    /// The context window a request may use: its
    /// [`GenerationOptions::context_window`], which must lie within the
    /// engine's `n_ctx` (the KV cache and RoPE tables are sized at load, so a
    /// request cannot widen it), or the whole window when unset.
    fn request_n_ctx(&self, options: &GenerationOptions) -> Result<usize> {
        match options.context_window {
            None => Ok(self.n_ctx as usize),
            Some(0) => Err(JoshuaError::InvalidRequest(
                "context_window must be at least 1".to_string(),
            )),
            Some(w) if w > self.n_ctx => Err(JoshuaError::InvalidRequest(format!(
                "context_window {w} exceeds the loaded context window of {} tokens \
                 (raise the server's --n-ctx)",
                self.n_ctx
            ))),
            Some(w) => Ok(w as usize),
        }
    }

    /// The prompt length generation will use after any
    /// [`GenerationOptions::truncate_prompt_tokens`], checked against the
    /// request's context window.
    fn checked_prompt_len(&self, n_whole: usize, options: &GenerationOptions) -> Result<usize> {
        let n_ctx = self.request_n_ctx(options)?;
        let n_prompt = match self.prompt_keep(options, n_ctx)? {
            Some(keep) => n_whole.min(keep),
            None => n_whole,
        };
        if n_prompt == 0 {
            return Err(JoshuaError::InvalidRequest(
                "The decoder prompt cannot be empty".to_string(),
            ));
        }
        if n_prompt >= n_ctx {
            return Err(JoshuaError::PromptTooLong(n_prompt, n_ctx));
        }
        Ok(n_prompt)
    }

    /// Tokenize `prompt` and check it as generation will, so an API layer
    /// can refuse it before a stream starts: token ids within the
    /// vocabulary, and, after any `truncate_prompt_tokens`, a prompt that is
    /// not empty and leaves room in the request's context window.  Returns
    /// whether `truncate_prompt_tokens` cuts the prompt (llama-server's
    /// `truncated`).
    pub fn check_prompt(&self, prompt: &RawPrompt, options: &GenerationOptions) -> Result<bool> {
        let n_whole = self.tokenize_prompt(prompt)?.len();
        let n_prompt = self.checked_prompt_len(n_whole, options)?;
        Ok(n_prompt < n_whole)
    }

    /// Render and tokenize a chat request's prompt and check it as generation
    /// will, so an API layer can refuse it before a stream starts.  Returns
    /// the prompt tokens the request will use, after any
    /// [`GenerationOptions::truncate_prompt_tokens`].  Media messages are
    /// counted best-effort from their text portion and left to the
    /// multimodal backend's post-prefill window check: the backend inserts
    /// media markers before rendering, so a template that expects them must
    /// not fail the preflight render.
    pub fn check_chat_prompt(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
    ) -> Result<u32> {
        if self.is_sllm() {
            return self.count_chat_tokens(messages, tools, options);
        }
        if has_media(messages) {
            let rendered = self.render_chat_marked(messages, tools, options)?;
            let tokens = self.tokenize(&rendered.text, rendered.add_special_tokens)?;
            return u32::try_from(tokens.len())
                .map_err(|_| JoshuaError::InvalidRequest("prompt is too large".into()));
        }
        let n_whole = self.tokenize_chat(messages, tools, options)?.len();
        let n_prompt = self.checked_prompt_len(n_whole, options)?;
        u32::try_from(n_prompt)
            .map_err(|_| JoshuaError::InvalidRequest("prompt is too large".into()))
    }

    /// Check a request's options against this model before any work, as
    /// generation does: a per-request chat template needs the server's
    /// trust, the context window and `truncate_prompt_tokens` must fit the
    /// loaded window, `allowed_token_ids` must name tokens of the
    /// vocabulary, and `bad_words` must stay within vLLM's limits.  An API
    /// layer calls it to answer a bad request with a client error before it
    /// starts a stream.
    pub fn validate_options(&self, options: &GenerationOptions) -> Result<()> {
        self.check_request_template(options)?;
        let n_ctx = self.request_n_ctx(options)?;
        self.prompt_keep(options, n_ctx)?;
        self.check_token_controls(options)?;
        // An unknown adapter id or a bad scale, before any stream starts.
        self.lora_set(options).map(drop)
    }

    /// Refuse a request's own chat template unless the server trusts them
    /// (vLLM's `--trust-request-chat-template` rule).
    fn check_request_template(&self, options: &GenerationOptions) -> Result<()> {
        if options.chat_template.is_some() && !self.trust_request_chat_template {
            return Err(JoshuaError::InvalidRequest(
                "Chat template is passed with request, but --trust-request-chat-template \
                 is not set. Refused request with untrusted chat template."
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// How many prompt tokens [`GenerationOptions::truncate_prompt_tokens`]
    /// keeps in a window of `n_ctx`: vLLM's rules, where
    /// [`crate::types::TRUNCATE_TO_CONTEXT`] (its `-1`) keeps all but one
    /// token of the window for output, and zero or more than the window is
    /// a client error.
    fn prompt_keep(&self, options: &GenerationOptions, n_ctx: usize) -> Result<Option<usize>> {
        match options.truncate_prompt_tokens {
            None => Ok(None),
            Some(crate::types::TRUNCATE_TO_CONTEXT) => Ok(Some(n_ctx.saturating_sub(1).max(1))),
            Some(0) => Err(JoshuaError::InvalidRequest(
                "truncate_prompt_tokens must be -1 or at least 1".to_string(),
            )),
            Some(keep) if keep as usize > n_ctx => Err(JoshuaError::InvalidRequest(format!(
                "truncate_prompt_tokens={keep} cannot be greater than the context window \
                 of {n_ctx} tokens"
            ))),
            Some(keep) => Ok(Some(keep as usize)),
        }
    }

    /// Reject the token controls vLLM rejects before any work: an
    /// `allowed_token_ids` list that is empty or names ids outside the
    /// vocabulary (either would leave nothing to sample), and `bad_words`
    /// past its limits (see [`Self::bad_word_sequences`]).
    fn check_token_controls(&self, options: &GenerationOptions) -> Result<()> {
        if let Some(allowed) = &options.allowed_token_ids {
            if allowed.is_empty() {
                return Err(JoshuaError::InvalidRequest(
                    "allowed_token_ids must not be empty".to_string(),
                ));
            }
            let vocab = self.vocab_size();
            let outside: Vec<u32> = allowed
                .iter()
                .copied()
                .filter(|&id| id as usize >= vocab)
                .collect();
            if !outside.is_empty() {
                return Err(JoshuaError::InvalidRequest(format!(
                    "allowed_token_ids contains out-of-vocab token ids {outside:?} \
                     (vocabulary size {vocab})"
                )));
            }
        }
        self.bad_word_sequences(&options.bad_words).map(|_| ())
    }

    /// [`Engine::request_n_ctx`] for an already-validated request: clamps
    /// instead of failing.
    fn effective_n_ctx(&self, options: &GenerationOptions) -> usize {
        options
            .context_window
            .map_or(self.n_ctx, |w| w.clamp(1, self.n_ctx)) as usize
    }

    /// Clamp a request's generation length to the server's `max_output_tokens`
    /// ceiling and, when the prompt length is known, the remaining context
    /// window — so a client-supplied `max_tokens` can't force unbounded work.
    /// Also resolves the request's LoRA selection into
    /// [`GenerationOptions::adapters`].
    fn clamp_options(
        &self,
        options: &GenerationOptions,
        prompt_len: Option<usize>,
    ) -> Result<GenerationOptions> {
        let mut clamped = options.clone();
        clamped.adapters = self.lora_set(options)?;
        let mut cap = clamped.max_tokens.min(self.max_output_tokens);
        if let Some(n_prompt) = prompt_len {
            let n_ctx = self.effective_n_ctx(options);
            let remaining = n_ctx.saturating_sub(n_prompt).max(1) as u32;
            cap = cap.min(remaining);
        }
        clamped.max_tokens = cap;
        Ok(clamped)
    }

    /// Shared completion path, from prompt text (tokenized here, with the
    /// tokenizer's special tokens when `add_special_tokens` — disabled for
    /// template-rendered prompts, which already include them) or from token
    /// ids.
    ///
    /// A text prompt's `root_chars` is where its shared head (system prompt
    /// and tools) ends, for the prefix cache's root entry; see
    /// [`Self::prompt_root_chars`].  `reasoning_open` is
    /// [`Self::prompt_opens_reasoning`] of the prompt.
    fn complete_with(
        &self,
        prompt: PromptSource<'_>,
        reasoning_open: bool,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        mut on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) -> Result<Completion> {
        // Bound concurrent heavyweight generations before doing any work.
        let _permit = InFlightGuard::acquire_with(
            &self.in_flight,
            self.max_concurrency,
            self.admission_queue_depth,
            self.queue_timeout,
            cancel,
        )?;
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(Completion::empty(StopType::Cancelled));
        }

        // ── Tokenise ─────────────────────────────────────────────────────────
        let (mut prompt_tokens, root) = match prompt {
            PromptSource::Text {
                text,
                add_special_tokens,
                root_chars,
            } => {
                let encoding = self
                    .tokenizer()?
                    .encode(text, add_special_tokens)
                    .map_err(|e| JoshuaError::Tokenization(e.to_string()))?;
                let tokens = encoding.get_ids().to_vec();
                let root =
                    root_chars.and_then(|c| self.root_tokens(text, c, add_special_tokens, &tokens));
                (tokens, root)
            }
            PromptSource::Tokens(tokens) => (tokens, None),
        };
        let n_ctx = self.request_n_ctx(options)?;
        // vLLM's `truncate_prompt_tokens`: keep the prompt's tail.  The
        // shared head is gone, so is its prefix-cache root.
        let root = match self.prompt_keep(options, n_ctx)? {
            Some(keep) if keep < prompt_tokens.len() => {
                prompt_tokens.drain(..prompt_tokens.len() - keep);
                None
            }
            _ => root,
        };
        let prompt_tokens = prompt_tokens.as_slice();
        let n_prompt = prompt_tokens.len();

        if n_prompt == 0 {
            // Nothing to predict from (vLLM's check; a model without BOS
            // tokenizes empty text to nothing).
            return Err(JoshuaError::InvalidRequest(
                "The decoder prompt cannot be empty".to_string(),
            ));
        }
        if n_prompt >= n_ctx {
            return Err(JoshuaError::PromptTooLong(n_prompt, n_ctx));
        }

        // Clamp the client-supplied generation length to the server ceiling
        // and the remaining context window.
        let options = &self.clamp_options(options, Some(n_prompt))?;

        // ── Validate the structured-output constraint before any backend work ─
        // A malformed `response_format` (or a tokenizer that cannot support
        // one) is the client's error, not the backend's.  Compiling the
        // grammar here keeps such a request away from the NPU health counter
        // altogether; the decode loop then hits the cached matcher.
        if options.constraint.is_some() {
            self.constraint_matcher(options)?;
        }
        // Likewise a token restriction that leaves nothing to sample, or
        // bad words past their limits.
        self.check_token_controls(options)?;

        // ── Score the prompt, when asked ───────────────────────────────────
        // On the candle path, which can score every position; generation
        // then stays there too, so both come from one backend.
        let prompt_logprobs = match options.prompt_logprobs {
            Some(top) => {
                let entries =
                    self.score_prompt(
                        prompt_tokens,
                        root,
                        top,
                        options.cache_namespace(),
                        options.adapters.as_ref(),
                    )?;
                if let Some(sink) = &options.logprob_sink {
                    sink.set_prompt(entries.clone());
                }
                entries
            }
            None => Vec::new(),
        };
        let allow_npu = options.prompt_logprobs.is_none();

        // ── Acquire a session, generate, retry on CPU if the NPU fails ──────
        // Prefer a pooled instance whose state already covers a prefix of
        // this prompt; fall back to a reset instance or a fresh load.
        let (session, n_reused) =
            self.acquire_session(
                prompt_tokens,
                allow_npu,
                options.cache_namespace(),
                options.adapters.as_ref(),
            )?;
        let was_npu = session.is_npu();

        let streaming = on_text.is_some();
        let (mut session, result) = self.run_generation(
            session,
            prompt_tokens,
            n_reused,
            options,
            cancel,
            root,
            reasoning_open,
            on_text.as_deref_mut(),
        );
        let result = result.map(|(completion, kv_tokens)| {
            let completion = Completion {
                prompt_logprobs,
                ..completion
            };
            (completion, kv_tokens)
        });
        match result {
            Ok((completion, kv_tokens)) => {
                // Park the instance for reuse by a follow-up request.
                self.release_model(session, kv_tokens, options.cache_namespace());
                Ok(completion)
            }
            // Client errors (`InvalidRequest`) are not backend failures: they
            // must not count against the NPU, and retrying them on the candle
            // path would only reproduce the same error.  They fall through to
            // the plain error arm below.  A streaming request keeps its SSE
            // channel open for the error rather than restarting on CPU.
            Err(e)
                if was_npu
                    && !self.remote_only()
                    && !streaming
                    && !matches!(e, JoshuaError::InvalidRequest(_)) =>
            {
                // Count the failure (possibly disabling the backend), drop
                // the session unless it can prove a clean reset, and retry
                // the whole request once on the candle path.
                if let Some(npu) = &self.npu {
                    npu.record_failure(&npu.backend.name(), &e.to_string());
                }
                if session.clear_state() {
                    self.release_model(session, Vec::new(), options.cache_namespace());
                }
                if self.arch_error.is_some() {
                    // No candle loader exists for this architecture, so the
                    // retry could only report "unsupported model" and hide
                    // the accelerator failure the caller needs to see.
                    return Err(e);
                }
                tracing::warn!("Retrying request on the candle path after NPU failure: {e}");
                let (session, n_reused) =
                    self.acquire_session(
                        prompt_tokens,
                        false,
                        options.cache_namespace(),
                        options.adapters.as_ref(),
                    )?;
                let (mut session, retry) = self.run_generation(
                    session,
                    prompt_tokens,
                    n_reused,
                    options,
                    cancel,
                    root,
                    reasoning_open,
                    None,
                );
                match retry {
                    Ok((completion, kv_tokens)) => {
                        self.release_model(session, kv_tokens, options.cache_namespace());
                        Ok(completion)
                    }
                    Err(e) => {
                        if session.clear_state() {
                            self.release_model(session, Vec::new(), options.cache_namespace());
                        }
                        Err(e)
                    }
                }
            }
            Err(e) => {
                // The KV cache may be partially updated at the failure point;
                // a cleared cache is fully consistent, so keep the (expensive
                // to reload) weights warm where the architecture allows it.
                if session.clear_state() {
                    self.release_model(session, Vec::new(), options.cache_namespace());
                }
                Err(e)
            }
        }
    }

    /// Feed `new_tokens` (the prompt from absolute position `base` on) and
    /// return the last position's logits.
    ///
    /// Process the not-yet-cached prompt tokens in bounded chunks, starting
    /// right after the reused KV prefix.  Feeding an arbitrarily long prompt
    /// in one pass materializes a `[1, n_prompt, hidden]` activation tensor;
    /// chunking caps that transient allocation (finding #4).  Positions
    /// advance so the KV cache accumulates across pieces, and only the final
    /// piece's last-token logits are kept (the prefill prediction).  Smaller
    /// chunks bound memory but can re-read expert weights more often.
    /// Number of prompt tokens to feed in the next prefill chunk.
    ///
    /// With no time budget this is the configured chunk; with one, the shared
    /// cost model picks a size from recently measured chunks.  Always at
    /// least one token and never more than what is left.
    fn next_prefill_chunk(&self, remaining: usize) -> usize {
        if self.prefill_budget.is_zero() {
            return self.prefill_chunk.min(remaining).max(1);
        }
        let cost = self
            .prefill_cost
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cost.next_chunk(remaining, self.prefill_budget, self.prefill_chunk)
            .min(remaining)
            .max(1)
    }

    fn prefill(
        &self,
        model: &mut GenSession,
        new_tokens: &[u32],
        base: usize,
    ) -> Result<Vec<f32>> {
        let _prompt = crate::moe::PromptScope::enter();
        let mut last: Vec<f32> = Vec::new();

        // Layer-streaming prefill: sweep each layer once over all chunks,
        // so every layer's weights are read once per prefill instead of
        // once per chunk.  Falls back to the standard chunked loop for
        // architectures without a native streaming path (or when a piece
        // would exceed the KV cap mid-chunk; see below).
        let chunk = self.prefill_chunk;
        let chunks: Vec<crate::stream_prefill::Chunk> = (0..new_tokens.len())
            .step_by(chunk)
            .map(|piece_start| {
                let end = (piece_start + chunk).min(new_tokens.len());
                let piece = &new_tokens[piece_start..end];
                crate::stream_prefill::Chunk {
                    tokens: piece,
                    pos: base + piece_start,
                }
            })
            .collect();

        // Streaming requires every layer's KV to hold the whole prompt;
        // enforce the engine's KV cap up front (per-layer KV is written
        // incrementally and would otherwise overrun mid-stream).  The
        // standard forward enforces the cap inside attention, so mirror
        // that guard here and only stream when the prompt fits.
        let streamable = model.prefill_streamed(&chunks, &self.dense_device);
        Ok(match streamable {
            Ok(Some(v)) => v,
            _ => {
                // Streamed prefill unsupported on this architecture, or a
                // KV-cap guard tripped — fall back to the per-chunk loop.
                // With a time budget, the next chunk comes from the online
                // cost model; otherwise it is the fixed configured size.
                let mut piece_start = 0;
                while piece_start < new_tokens.len() {
                    let remaining = new_tokens.len() - piece_start;
                    let rows = self.next_prefill_chunk(remaining);
                    let end = piece_start + rows;
                    let started = Instant::now();
                    last = model.forward_tokens(
                        &new_tokens[piece_start..end],
                        base + piece_start,
                        &self.dense_device,
                    )?;
                    if !self.prefill_budget.is_zero() {
                        let elapsed = started.elapsed().as_secs_f64();
                        let mut cost = self
                            .prefill_cost
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        cost.observe(end - piece_start, elapsed);
                    }
                    piece_start = end;
                }
                last
            }
        })
    }

    /// Prefill + decode on an acquired session.
    ///
    /// Returns the session alongside the generated text, usage, throughput
    /// figures, and the exact token sequence now held in the session's state.
    #[allow(clippy::too_many_arguments)]
    fn run_generation(
        &self,
        mut model: GenSession,
        prompt_tokens: &[u32],
        n_reused: usize,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        root: Option<usize>,
        reasoning_open: bool,
        on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) -> (GenSession, Result<(Completion, Vec<u32>)>) {
        let n_prompt = prompt_tokens.len();
        let new_tokens = &prompt_tokens[n_reused..];

        // Every token fed to the model so far — i.e. the exact contents of
        // its KV cache.  Returned to the pool with the model afterwards.
        let mut kv_tokens = prompt_tokens.to_vec();

        // ── Prefill ───────────────────────────────────────────────────────────
        // A follow-up turn starts where the last one left off: checkpoint that
        // boundary (a recurrent model's only way back to it), so an agent that
        // replaces the message it is about to read resumes from here.
        if n_reused > 0 {
            model.checkpoint_prefix(n_reused);
        }
        // The prompt's shared head becomes a prefix-cache root unless one is
        // already kept for it.  A model with recurrent layers has its state at
        // the head's end only if the prefill stops there, so it reads the
        // prompt in two parts; an attention-only model reads it in one and
        // the snapshot is cut back to the head.
        let root = root.filter(|&r| {
            r > n_reused
                && r < n_prompt
                && model.supports_snapshot()
                && self.root_wanted(&prompt_tokens[..r], options.cache_namespace())
        });
        let prefill_start = Instant::now();
        let prefill_res = match root {
            Some(r) if !model.supports_truncate() => {
                match self.prefill(&mut model, &prompt_tokens[n_reused..r], n_reused) {
                    Ok(_) => {
                        self.store_root(&model, &prompt_tokens[..r], r, options.cache_namespace());
                        self.prefill(&mut model, &prompt_tokens[r..], r)
                    }
                    Err(e) => Err(e),
                }
            }
            Some(r) => match self.prefill(&mut model, new_tokens, n_reused) {
                Ok(logits) => {
                    self.store_root(
                        &model,
                        &prompt_tokens[..r],
                        n_prompt,
                        options.cache_namespace(),
                    );
                    Ok(logits)
                }
                Err(e) => Err(e),
            },
            None => self.prefill(&mut model, new_tokens, n_reused),
        };
        let logits_vec = match prefill_res {
            Ok(v) => v,
            Err(e) => return (model, Err(e)),
        };
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        self.kv_tokens_reused
            .fetch_add(n_reused as u64, Ordering::Relaxed);

        // ── Repetition-penalty history ────────────────────────────────────────
        let (model, outcome_res) = self.decode_loop(
            model,
            logits_vec,
            n_prompt,
            prompt_tokens,
            reasoning_open,
            options,
            cancel,
            on_text,
        );
        let outcome = match outcome_res {
            Ok(o) => o,
            Err(e) => return (model, Err(e)),
        };
        kv_tokens.extend_from_slice(&outcome.fed_tokens);

        // Throughput reflects the tokens actually processed in the prefill
        // window: with a reused KV prefix that is only the new suffix.
        let n_prefilled = new_tokens.len();
        let prefill_tps = if prefill_ms > 0.0 {
            n_prefilled as f64 / (prefill_ms / 1000.0)
        } else {
            0.0
        };

        tracing::debug!(
            prompt_tokens = n_prompt,
            prefill_tokens = n_prefilled,
            reused_tokens = n_reused,
            prefill_tps,
            decode_tokens = outcome.n_decoded,
            decode_tps = outcome.decode_tps,
            "Completion finished"
        );

        (
            model,
            Ok((
                Self::finished(
                    outcome,
                    n_prompt,
                    n_reused,
                    prefill_ms,
                    prefill_tps,
                    reasoning_open,
                ),
                kv_tokens,
            )),
        )
    }

    /// Greedy/sampled token generation from an initial logit vector.
    ///
    /// `start_pos` is the absolute position of the next token to feed
    /// (`prompt length` for text prompts, `n_past` after a multimodal
    /// prefill).  `penalty_seed` primes the repetition-penalty window
    /// (empty when prompt tokens are unknown, e.g. multimodal prefill) and
    /// is the context the speculative drafter matches against.
    ///
    /// With speculative decoding enabled on a session that supports it, each
    /// step feeds the chosen token together with a prompt-lookup draft and
    /// verifies the draft against the per-position logits (see
    /// [`crate::speculative`]); otherwise — or whenever the drafter has
    /// nothing to propose — it is the plain one-token loop.
    /// Build (or fetch from the cache) the grammar matcher for this request.
    ///
    /// The tokenizer trie is compiled lazily, once per engine.  A schema that
    /// cannot compile is an invalid request: the client gets a 400 instead of
    /// a prefilled prompt and a garbage completion.
    fn constraint_matcher(&self, options: &GenerationOptions) -> Result<Option<Matcher>> {
        let Some(spec) = options.constraint.as_ref() else {
            return Ok(None);
        };
        let engine = match self.constraints.get_or_init(|| {
            ConstraintEngine::from_path(&self.tokenizer_path, &self.eos_token_ids)
        }) {
            Ok(engine) => engine,
            Err(e) => {
                return Err(JoshuaError::InvalidRequest(format!(
                    "response_format is not available for this tokenizer: {e}"
                )));
            }
        };
        engine
            .matcher(spec)
            .map(Some)
            .map_err(|e| JoshuaError::InvalidRequest(format!("response_format: {e}")))
    }

    /// Execute one single-token decode step for a batch-eligible Candle
    /// session through [`Engine::batch_decode`], returning the session and
    /// either a 4-byte GPU argmax token or host logits.
    fn step_batched_decode(
        &self,
        candle_model: Box<QuantizedModel>,
        key: crate::batch_decode::BatchKey,
        token: u32,
        pos: usize,
        output_req: crate::batch_decode::DecodeOutputRequest,
        argmax_scratch: &mut crate::gpu_argmax::GpuArgmaxScratch,
    ) -> (Box<QuantizedModel>, Result<DecodeStepOut>) {
        use crate::batch_decode::{BatchStepOut, DecodeExecutor, DecodeOutputRequest};

        struct EngineBatchExecutor<'a> {
            device: &'a Device,
            scratch: &'a mut crate::gpu_argmax::GpuArgmaxScratch,
        }

        impl DecodeExecutor<Box<QuantizedModel>> for EngineBatchExecutor<'_> {
            fn run_serial(
                &mut self,
                model: &mut Box<QuantizedModel>,
                token: u32,
                pos: usize,
                output_req: &DecodeOutputRequest,
            ) -> Result<BatchStepOut> {
                match output_req {
                    DecodeOutputRequest::Argmax => match forward_candle_tokens_greedy(
                        model,
                        &[token],
                        pos,
                        self.device,
                        self.scratch,
                    )? {
                        DecodeStepOut::Argmax(t) => Ok(BatchStepOut::Argmax(t)),
                        DecodeStepOut::TopK(pairs) => Ok(BatchStepOut::TopK(pairs)),
                        DecodeStepOut::Logits(v) => Ok(BatchStepOut::Logits(v)),
                    },
                    DecodeOutputRequest::TopK(spec) => match forward_candle_tokens_topk(
                        model,
                        &[token],
                        pos,
                        self.device,
                        spec,
                        self.scratch,
                    )? {
                        DecodeStepOut::TopK(pairs) => Ok(BatchStepOut::TopK(pairs)),
                        DecodeStepOut::Argmax(t) => Ok(BatchStepOut::Argmax(t)),
                        DecodeStepOut::Logits(v) => Ok(BatchStepOut::Logits(v)),
                    },
                    DecodeOutputRequest::Logits => {
                        forward_candle_tokens(model, &[token], pos, self.device)
                            .map(BatchStepOut::Logits)
                    }
                }
            }

            fn run_batch(
                &mut self,
                models: &mut [&mut Box<QuantizedModel>],
                tokens: &[u32],
                offsets: &[usize],
                output_reqs: &[DecodeOutputRequest],
            ) -> Result<Vec<BatchStepOut>> {
                let mut refs: Vec<&mut QuantizedModel> =
                    models.iter_mut().map(|m| m.as_mut()).collect();
                let logits = QuantizedModel::forward_batch_decode(&mut refs, tokens, offsets)
                    .map_err(|e| JoshuaError::Inference(e.to_string()))?;
                let b = tokens.len();
                let any_argmax = output_reqs
                    .iter()
                    .any(|r| matches!(r, DecodeOutputRequest::Argmax));
                let any_topk = output_reqs
                    .iter()
                    .any(|r| matches!(r, DecodeOutputRequest::TopK(_)));
                let is_cuda = logits.device().is_cuda();
                let is_other_gpu = logits.device().is_vulkan() || logits.device().is_metal();
                if !(any_argmax && (is_cuda || is_other_gpu)) && !(any_topk && is_cuda) {
                    let rows = logits
                        .to_vec2::<f32>()
                        .map_err(|e| JoshuaError::Inference(e.to_string()))?;
                    return Ok(rows.into_iter().map(BatchStepOut::Logits).collect());
                }

                let cuda_argmax_ids = if any_argmax && is_cuda {
                    crate::gpu_argmax::gpu_argmax_rows_with_scratch(&logits, self.scratch)
                        .map_err(|e| JoshuaError::Inference(e.to_string()))?
                } else {
                    None
                };
                let cuda_topk_rows = if any_topk && is_cuda {
                    let row_ms: Vec<usize> = output_reqs
                        .iter()
                        .map(|r| match r {
                            DecodeOutputRequest::TopK(spec) => spec.fetch_m,
                            _ => 0,
                        })
                        .collect();
                    crate::gpu_argmax::gpu_topk_rows_with_scratch(
                        &logits,
                        &row_ms,
                        self.scratch,
                    )
                    .map_err(|e| JoshuaError::Inference(e.to_string()))?
                } else {
                    None
                };

                let mut outs = Vec::with_capacity(b);
                let mut cuda_topk_rows = cuda_topk_rows;
                for (i, req) in output_reqs.iter().enumerate() {
                    match req {
                        DecodeOutputRequest::Argmax => {
                            if let Some(ids) = cuda_argmax_ids.as_ref() {
                                let tok = ids[i];
                                if tok != crate::gpu_argmax::GPU_ARGMAX_INVALID_IDX {
                                    outs.push(BatchStepOut::Argmax(tok));
                                    continue;
                                }
                            } else if is_other_gpu {
                                let row = logits
                                    .narrow(0, i, 1)
                                    .map_err(|e| JoshuaError::Inference(e.to_string()))?;
                                if let Some(tok) =
                                    crate::gpu_argmax::gpu_argmax_last_row_with_scratch(
                                        &row,
                                        self.scratch,
                                    )
                                    .map_err(|e| JoshuaError::Inference(e.to_string()))?
                                {
                                    outs.push(BatchStepOut::Argmax(tok));
                                    continue;
                                }
                                outs.push(BatchStepOut::Logits(squeeze_batch_logits(&row)?));
                                continue;
                            }
                        }
                        DecodeOutputRequest::TopK(spec) => {
                            if let Some(rows) = cuda_topk_rows.as_mut() {
                                if let Some(mut cands) = rows[i].take() {
                                    if let Some(pairs) =
                                        finalize_gpu_top_k_candidates(&mut cands, spec)
                                    {
                                        outs.push(BatchStepOut::TopK(pairs));
                                        continue;
                                    }
                                }
                            }
                        }
                        DecodeOutputRequest::Logits => {}
                    }
                    let row = logits
                        .narrow(0, i, 1)
                        .map_err(|e| JoshuaError::Inference(e.to_string()))?;
                    outs.push(BatchStepOut::Logits(squeeze_batch_logits(&row)?));
                }
                Ok(outs)
            }
        }

        let mut exec = EngineBatchExecutor {
            device: &self.dense_device,
            scratch: argmax_scratch,
        };
        let (model, res) =
            self.batch_decode
                .step(candle_model, key, token, pos, output_req, &mut exec);
        let mapped = res.map(|out| match out {
            BatchStepOut::Argmax(t) => DecodeStepOut::Argmax(t),
            BatchStepOut::TopK(pairs) => DecodeStepOut::TopK(pairs),
            BatchStepOut::Logits(v) => DecodeStepOut::Logits(v),
        });
        (model, mapped)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_loop(
        &self,
        model: GenSession,
        logits_vec: Vec<f32>,
        start_pos: usize,
        penalty_seed: &[u32],
        reasoning_open: bool,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) -> (GenSession, Result<DecodeOutcome>) {
        let mut slot = Some(model);
        let res = self.decode_loop_inner(
            &mut slot,
            logits_vec,
            start_pos,
            penalty_seed,
            reasoning_open,
            options,
            cancel,
            on_text,
        );
        (slot.expect("session always restored"), res)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_loop_inner(
        &self,
        model_slot: &mut Option<GenSession>,
        mut logits_vec: Vec<f32>,
        start_pos: usize,
        penalty_seed: &[u32],
        reasoning_open: bool,
        options: &GenerationOptions,
        cancel: Option<&AtomicBool>,
        mut on_text: Option<&mut (dyn FnMut(&str) + '_)>,
    ) -> Result<DecodeOutcome> {
        let n_ctx = self.effective_n_ctx(options);
        let window = penalty_window(options.repeat_last_n, n_ctx);
        let mut text = DecodeText::new(penalty_seed, self.tokenizer()?, window);
        let mut stream = StreamGate::new(&options.stop_sequences, options.logprob_sink.clone());
        // A fixed seed makes every draw a pure function of (seed, position,
        // stream); without one, pick a request seed once and keep the stream
        // reproducible for the rest of this generation.
        let seed = options.seed.unwrap_or_else(|| thread_rng().gen::<u64>());
        // Draft proposals may be sampled, but verification keeps only the ones
        // that match the target's own draw at that position, so this stream
        // affects how many drafts are accepted, never which tokens are emitted.
        let mut draft_rng = StdRng::seed_from_u64(seed);
        let mut sampler = SamplingWorkspace {
            controls: self.logit_controls(options, seed, penalty_seed, n_ctx),
            ..Default::default()
        };
        // Checked before the session was taken; at most `MAX_BAD_WORDS`
        // short sequences to tokenize again here.
        let bad_words = self.bad_word_sequences(&options.bad_words)?;
        let mut constraint = self.constraint_matcher(options)?;
        // A user stop string could truncate the document before the grammar
        // completes, producing invalid JSON.  The grammar's own EOS is the
        // only legal stop in constrained mode, so it is never masked either.
        let constrained_options = constraint.as_ref().map(|_| {
            let mut options = options.clone();
            options.stop_sequences.clear();
            options.ignore_eos = false;
            options.min_tokens = 0;
            options
        });
        let options = constrained_options.as_ref().unwrap_or(options);
        // Settings that depend on the tokens decoded so far keep decoding
        // one token at a time, like a grammar does.
        let plain = constraint.is_some() || self.needs_plain_decode(options);
        // Reasoning tokens are counted for tagged formats; a budget, which
        // forces tokens, would break a grammar and is left out with one.
        let mut reasoning = self.reasoning_tags.as_ref().map(|(start, end)| {
            let budget = options.reasoning_budget.filter(|_| constraint.is_none());
            let forced = budget.map(|_| {
                let mut forced = options
                    .reasoning_budget_message
                    .as_deref()
                    .and_then(|m| self.tokenize(m, false).ok())
                    .unwrap_or_default();
                forced.extend_from_slice(end);
                forced
            });
            ReasoningTracker::new(start, end, reasoning_open, budget, forced)
        });
        let mut forced: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        let mut fed_tokens: Vec<u32> = Vec::new();
        // Asked-for log-probabilities; their requests decode plainly, so
        // every token comes from `logits_vec` below.
        let mut logprobs = Vec::new();
        let mut placer = options
            .logprobs
            .map(|_| LogprobPlacer::new(self.reasoning_format.clone(), reasoning_open));
        let mut n_cur = start_pos;
        let decode_start = Instant::now();
        // Which configured stop sequence ended generation, if any.
        let mut stop_sequence: Option<String> = None;
        // Why generation ended; a cap unless something else is recorded.
        let mut stop_type = StopType::Limit;
        let mut stop_token: Option<u32> = None;

        // Speculative decoding needs a text context to draft from and a
        // session that can verify and roll back.
        // A separate draft model comes first; MTP drafting (the model's own
        // NextN block) takes the place of prompt lookup where the session
        // has it.
        let supports_speculative = model_slot
            .as_ref()
            .expect("session present")
            .supports_speculative();
        let mut draft_model = match &self.draft {
            Some(d) if !plain && !penalty_seed.is_empty() && supports_speculative => {
                match self.start_draft(d, penalty_seed) {
                    Ok(s) => Some(DraftModelState::new(s, penalty_seed, window)),
                    Err(e) => {
                        tracing::warn!(error = %e, "draft model failed; decoding plainly");
                        None
                    }
                }
            }
            _ => None,
        };
        let mtp = if !plain
            && draft_model.is_none()
            && self.mtp > 0
            && model_slot.as_ref().expect("session present").mtp_enabled()
            && supports_speculative
        {
            self.mtp
        } else {
            0
        };
        let cached_draft = if !plain
            && draft_model.is_none()
            && mtp == 0
            && self.cached_draft > 0
            && model_slot
                .as_ref()
                .expect("session present")
                .supports_cached_draft()
            && supports_speculative
        {
            self.cached_draft
        } else {
            0
        };
        let spec = self.speculative.filter(|_| {
            !plain
                && draft_model.is_none()
                && mtp == 0
                && cached_draft == 0
                && !penalty_seed.is_empty()
                && supports_speculative
        });
        // Register with the iteration-level continuous-batching coordinator
        // only for plain single-token decode on batch-compatible sessions when
        // concurrency > 1; speculative/hybrid/MTP/NPU requests stay serial.
        let batch_key = if self.max_concurrency > 1
            && draft_model.is_none()
            && mtp == 0
            && cached_draft == 0
            && spec.is_none()
        {
            model_slot
                .as_ref()
                .expect("session present")
                .batch_decode_key()
        } else {
            None
        };
        let _decoder_guard = batch_key.map(|k| self.batch_decode.enter_decoder(k));
        let mut drafter = spec.map(|c| NgramDrafter::new(c, penalty_seed));
        let max_draft = if draft_model.is_some() {
            self.draft_max
        } else if mtp > 0 {
            mtp
        } else if cached_draft > 0 {
            cached_draft
        } else {
            spec.map_or(1, |c| c.max_draft)
        };
        // A drafter that always has a draft (a draft model, MTP, the cached
        // experts) asks the cost gate before drafting.
        let always_drafts = draft_model.is_some() || mtp > 0 || cached_draft > 0;
        let mut draft_len = if always_drafts {
            max_draft
        } else {
            spec.map_or(0, |c| c.max_draft)
        };
        // Holds drafting off while it measures slower than plain decoding.
        let gated = if always_drafts {
            self.speculative.is_none_or(|c| c.cost_gate)
        } else {
            spec.is_some_and(|c| c.cost_gate)
        };
        // A drafter that always has a draft is gated by the planner, which
        // also picks how many tokens to draft from the measured cost of each
        // length; prompt lookup keeps the yes/no gate.
        let mut planner = (gated && always_drafts).then(|| DraftPlanner::new(max_draft));
        let mut gate = (gated && !always_drafts).then(SpeculationGate::default);
        let (mut n_drafted, mut n_accepted, mut n_verify) = (0u64, 0u64, 0u64);
        // A token already chosen by a rejected verification (the
        // correction), to emit before sampling anything new.
        let mut pending: Option<u32> = None;
        let gpu_argmax_eligible = draft_model.is_none()
            && can_gpu_argmax(
                options,
                &sampler.controls,
                constraint.is_some(),
                bad_words.is_empty(),
            );
        let gpu_topk_base_eligible = draft_model.is_none()
            && !gpu_argmax_eligible
            && can_gpu_topk_base(
                options,
                &sampler.controls,
                constraint.is_some(),
                bad_words.is_empty(),
            );
        let mut argmax_scratch = crate::gpu_argmax::GpuArgmaxScratch::default();
        let mut gpu_next: Option<GpuNext> = None;
        let mut drafts = Vec::new();
        let mut block = Vec::new();

        loop {
            if text.n_decoded >= options.max_tokens {
                break;
            }
            // The requester went away: stop as a `max_tokens` stop would, so
            // the session's state stays consistent and reusable.
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                stop_type = StopType::Cancelled;
                break;
            }
            // Never generate past the context window, regardless of
            // max_tokens — bounds KV-cache growth and matches the RoPE tables.
            if n_cur >= n_ctx {
                break;
            }
            // The reasoning budget is spent: write the end tag next.
            if let Some(tokens) = reasoning.as_mut().and_then(ReasoningTracker::take_forced) {
                forced.extend(tokens);
            }

            let mask = match constraint.as_mut() {
                Some(matcher) => {
                    let mask = matcher.compute_mask_or_eos().map_err(|e| {
                        JoshuaError::Inference(format!("constrained decoding: {e}"))
                    })?;
                    if mask.num_set() == 0 {
                        return Err(JoshuaError::Inference(
                            "constrained decoding reached a dead end".to_string(),
                        ));
                    }
                    Some(mask)
                }
                None => None,
            };
            let pending_or_forced = pending.take().or_else(|| forced.pop_front());
            let gpu_out = gpu_next.take();
            let next_token = match pending_or_forced {
                Some(t) => t,
                None => match gpu_out {
                    Some(GpuNext::Token(t)) => t,
                    Some(GpuNext::TopK(pairs)) => {
                        crate::speculative::sample_pairs_at(&pairs, seed, n_cur as u64)?
                    }
                    None => {
                        sampler.set_bans(options, &self.eos_token_ids, &text.decoded_ids, &bad_words);
                        let t = sampler.sample_at(
                            &logits_vec,
                            options,
                            &text.recent_tokens,
                            mask.as_ref(),
                            seed,
                            n_cur as u64,
                        )?;
                        if debug_tokens() {
                            let mut order: Vec<usize> = (0..logits_vec.len()).collect();
                            order.sort_by(|&a, &b| logits_vec[b].total_cmp(&logits_vec[a]));
                            let top5: Vec<(usize, f32)> = order[..5.min(order.len())]
                                .iter()
                                .map(|&i| (i, logits_vec[i]))
                                .collect();
                            eprintln!(
                                "[eng] n_cur={n_cur} tok={t} temp={} topk={} topp={} minp={} reppen={} top5={top5:?}",
                                options.temperature, options.top_k, options.top_p, options.min_p, options.repetition_penalty
                            );
                        }
                        t
                    }
                },
            };

            if !options.ignore_eos && self.eos_token_ids.contains(&next_token) {
                stop_type = StopType::Eos;
                break;
            }
            if options.stop_token_ids.contains(&next_token) {
                stop_type = StopType::Eos;
                stop_token = Some(next_token);
                break;
            }
            if let Some(matcher) = constraint.as_mut() {
                // The sampler chose a token the mask allowed; advance the
                // grammar before requesting the next mask.
                matcher.consume_token(next_token).map_err(|e| {
                    JoshuaError::Inference(format!("constrained decoding: {e}"))
                })?;
            }
            let stopped = self.emit_token(&mut text, next_token, options)?;
            // Recorded before the token's text is released, so a streaming
            // caller finds it with that text.
            if let (Some(top), Some(placer)) = (options.logprobs, placer.as_mut()) {
                let entry = token_logprob(&logits_vec, next_token, top);
                let from = logprobs.len();
                placer.place(&text.response, text.stable, entry, &mut logprobs);
                if let Some(sink) = &options.logprob_sink {
                    logprobs[from..].iter().for_each(|e| sink.push(e.clone()));
                }
            }
            sampler.accept(next_token);
            if let Some(r) = reasoning.as_mut() {
                r.observe(&text.decoded_ids);
            }
            stream.push(&text.response, stopped.is_some(), on_text.as_deref_mut());
            if let Some(stop) = stopped {
                stop_sequence = Some(stop);
                stop_type = StopType::Word;
                break;
            }
            if let Some(d) = drafter.as_mut() {
                d.push(next_token);
            }
            if let Some(d) = draft_model.as_mut() {
                d.context.push(next_token);
            }

            // Draft continuation tokens, bounded so that every accepted one
            // can still be emitted (max_tokens) and fed (context window).
            // The gate is asked only when there is a draft, so steps with no
            // match don't use up its probes.
            drafts.clear();
            // An MTP step's cost includes drafting, so its clock starts here.
            let step_start = Instant::now();
            let room = (options.max_tokens - text.n_decoded) as usize;
            let ctx_room = n_ctx.saturating_sub(n_cur + 1);
            if let Some(d) = draft_model.as_mut() {
                // Like MTP, a draft model always has a draft: the planner
                // picks its length first, so a plain step costs no draft pass.
                let n = match planner.as_mut() {
                    Some(p) => p.choose(room.min(ctx_room)),
                    None => draft_len.min(room).min(ctx_room),
                };
                if n > 0 {
                    if let Err(e) =
                        self.draft_with_model(
                            d,
                            n,
                            logits_vec.len(),
                            options,
                            &text.recent_tokens,
                            &mut draft_rng,
                            &mut drafts,
                        )
                    {
                        // A failing draft model must not fail the request:
                        // carry on plainly without it.
                        tracing::warn!(error = %e, "draft model failed; decoding plainly");
                        drafts.clear();
                        draft_model = None;
                    }
                }
            } else if mtp > 0 {
                // The block always has a draft, so the planner picks its
                // length first and a plain step costs no draft pass.
                let n = match planner.as_mut() {
                    Some(p) => p.choose(room.min(ctx_room)),
                    None => draft_len.min(room).min(ctx_room),
                };
                if n > 0 {
                    drafts = model_slot
                        .as_mut()
                        .expect("session present")
                        .mtp_draft(next_token, n_cur, n)?;
                }
            } else if cached_draft > 0 {
                // Like MTP: always a draft, so the planner picks its length.
                let n = match planner.as_mut() {
                    Some(p) => p.choose(room.min(ctx_room)),
                    None => draft_len.min(room).min(ctx_room),
                };
                if n > 0 {
                    drafts = model_slot
                        .as_mut()
                        .expect("session present")
                        .cached_draft(next_token, n_cur, n)?;
                }
            } else if let Some(d) = drafter.as_mut() {
                d.draft_into(draft_len.min(room).min(ctx_room), &mut drafts);
                if !drafts.is_empty() && !gate.as_mut().is_none_or(SpeculationGate::allow) {
                    drafts.clear();
                }
            }

            if drafts.is_empty() {
                // Single-token decode step (batched across concurrent peers
                // when `batch_key` is active, else serial b == 1).
                let output_req = if gpu_argmax_eligible {
                    crate::batch_decode::DecodeOutputRequest::Argmax
                } else if gpu_topk_base_eligible {
                    match build_gpu_topk_spec(options, &text.recent_tokens) {
                        Some(spec) => crate::batch_decode::DecodeOutputRequest::TopK(spec),
                        None => crate::batch_decode::DecodeOutputRequest::Logits,
                    }
                } else {
                    crate::batch_decode::DecodeOutputRequest::Logits
                };
                if let Some(key) = batch_key {
                    let GenSession::Candle(candle_model) =
                        model_slot.take().expect("session present")
                    else {
                        unreachable!("batch_key is only Some for Candle sessions");
                    };
                    let (candle_model, step_res) = self.step_batched_decode(
                        candle_model,
                        key,
                        next_token,
                        n_cur,
                        output_req,
                        &mut argmax_scratch,
                    );
                    *model_slot = Some(GenSession::Candle(candle_model));
                    match step_res? {
                        DecodeStepOut::Argmax(tok) => gpu_next = Some(GpuNext::Token(tok)),
                        DecodeStepOut::TopK(pairs) => gpu_next = Some(GpuNext::TopK(pairs)),
                        DecodeStepOut::Logits(v) => logits_vec = v,
                    }
                } else {
                    let model = model_slot.as_mut().expect("session present");
                    match output_req {
                        crate::batch_decode::DecodeOutputRequest::Argmax => {
                            match model.forward_tokens_greedy(
                                &[next_token],
                                n_cur,
                                &self.dense_device,
                                &mut argmax_scratch,
                            )? {
                                DecodeStepOut::Argmax(tok) => gpu_next = Some(GpuNext::Token(tok)),
                                DecodeStepOut::TopK(pairs) => gpu_next = Some(GpuNext::TopK(pairs)),
                                DecodeStepOut::Logits(v) => logits_vec = v,
                            }
                        }
                        crate::batch_decode::DecodeOutputRequest::TopK(ref spec) => {
                            match model.forward_tokens_topk(
                                &[next_token],
                                n_cur,
                                &self.dense_device,
                                spec,
                                &mut argmax_scratch,
                            )? {
                                DecodeStepOut::TopK(pairs) => gpu_next = Some(GpuNext::TopK(pairs)),
                                DecodeStepOut::Argmax(tok) => gpu_next = Some(GpuNext::Token(tok)),
                                DecodeStepOut::Logits(v) => logits_vec = v,
                            }
                        }
                        crate::batch_decode::DecodeOutputRequest::Logits => {
                            logits_vec =
                                model.forward_tokens(&[next_token], n_cur, &self.dense_device)?;
                        }
                    }
                }
                fed_tokens.push(next_token);
                n_cur += 1;
                if let Some(g) = gate.as_mut() {
                    g.record_plain(step_start.elapsed().as_secs_f64());
                }
                if let Some(p) = planner.as_mut() {
                    p.record(0, 0, step_start.elapsed().as_secs_f64());
                }
                continue;
            }

            // ── Verify the draft in one forward pass ─────────────────────────
            // Row i of `rows` predicts the token after block[i], so row 0
            // checks drafts[0], and the last row is the next step's logits if
            // the whole draft is accepted.
            block.clear();
            block.reserve(drafts.len() + 1);
            block.push(next_token);
            block.extend_from_slice(&drafts);
            let mut verify_out = model_slot
                .as_mut()
                .expect("session present")
                .forward_tokens_all_inner(
                    &block,
                    n_cur,
                    &self.dense_device,
                    true,
                    gpu_argmax_eligible.then_some(&mut argmax_scratch),
                )?;
            fed_tokens.push(next_token);
            n_cur += 1;
            // `drafts[i]` is decided by row i at this absolute position.  An
            // accepted draft advances `n_cur`, so derive every verification
            // position from here rather than from the moving `n_cur`.
            let draft_pos = n_cur;
            // Speculation runs only without history-dependent settings, so
            // the step's bans (EOS under `ignore_eos`) hold for every draft.
            sampler.set_bans(options, &self.eos_token_ids, &text.decoded_ids, &bad_words);

            let mut accepted = 0usize;
            let mut kept = 0usize;
            let mut stop = false;
            for (i, &draft) in drafts.iter().enumerate() {
                // Speculation is only enabled when no grammar mask is active
                // (`constraint.is_none()` gates the n-gram drafter, MTP and
                // the draft model), so verification never needs a mask.
                let verdict = match &verify_out {
                    VerifyOut::Argmax(ids) => {
                        if ids[i] == draft {
                            Verdict::Accept
                        } else {
                            Verdict::Reject(ids[i])
                        }
                    }
                    VerifyOut::Logits(rows) => {
                        let dist = sampler.distribution(
                            &rows[i],
                            options,
                            &text.recent_tokens,
                            None,
                            (draft_pos + i) as u64,
                        )?;
                        // `rows[i]` decides the draft at `draft_pos + i`; the draw
                        // depends only on that position, so the outcome does not
                        // depend on how many earlier drafts this pass accepted.
                        dist.verify_at(draft, seed, (draft_pos + i) as u64)?
                    }
                };
                match verdict {
                    Verdict::Accept => {
                        accepted += 1;
                        if !options.ignore_eos && self.eos_token_ids.contains(&draft) {
                            stop_type = StopType::Eos;
                            stop = true;
                            break;
                        }
                        if options.stop_token_ids.contains(&draft) {
                            stop_type = StopType::Eos;
                            stop_token = Some(draft);
                            stop = true;
                            break;
                        }
                        // The token is in the KV cache already; count it as
                        // fed before the stop check so the cache and
                        // `fed_tokens` agree however the loop exits.
                        kept += 1;
                        fed_tokens.push(draft);
                        n_cur += 1;
                        if let Some(d) = drafter.as_mut() {
                            d.push(draft);
                        }
                        if let Some(d) = draft_model.as_mut() {
                            d.context.push(draft);
                        }
                        let stopped = self.emit_token(&mut text, draft, options)?;
                        if let Some(r) = reasoning.as_mut() {
                            r.observe(&text.decoded_ids);
                        }
                        stream.push(&text.response, stopped.is_some(), on_text.as_deref_mut());
                        if let Some(matched) = stopped {
                            stop_sequence = Some(matched);
                            stop_type = StopType::Word;
                            stop = true;
                            break;
                        }
                    }
                    Verdict::Reject(correction) => {
                        pending = Some(correction);
                        break;
                    }
                }
            }

            n_drafted += drafts.len() as u64;
            n_accepted += accepted as u64;
            n_verify += 1;
            draft_len = next_draft_len(draft_len, drafts.len(), accepted, max_draft);

            // Roll the KV cache back past every draft token not kept.
            if kept < drafts.len()
                && !model_slot
                    .as_mut()
                    .expect("session present")
                    .truncate_to(n_cur)
            {
                return Err(JoshuaError::Inference(format!(
                    "speculative decoding could not roll the KV cache back to {n_cur} tokens"
                )));
            }
            // The pass's cost includes its rollback.
            if let Some(g) = gate.as_mut() {
                g.record_verify(accepted + 1, step_start.elapsed().as_secs_f64());
            }
            if let Some(p) = planner.as_mut() {
                p.record(drafts.len(), accepted, step_start.elapsed().as_secs_f64());
            }
            if stop {
                break;
            }
            if pending.is_none() {
                // Whole draft accepted: the last row predicts the next token.
                match &mut verify_out {
                    VerifyOut::Argmax(ids) => gpu_next = Some(GpuNext::Token(ids[drafts.len()])),
                    VerifyOut::Logits(rows) => logits_vec = rows.swap_remove(drafts.len()),
                }
            }
        }

        if n_drafted > 0 {
            self.spec_drafted.fetch_add(n_drafted, Ordering::Relaxed);
            self.spec_accepted.fetch_add(n_accepted, Ordering::Relaxed);
            self.spec_verify_steps.fetch_add(n_verify, Ordering::Relaxed);
            tracing::debug!(
                drafted = n_drafted,
                accepted = n_accepted,
                acceptance = n_accepted as f64 / n_drafted as f64,
                "Speculative decoding"
            );
            // The step is over: the last verification pass is either already
            // rolled back or needs no rollback, so its snapshots can go rather
            // than linger until the next forward pass replaced them.
            model_slot
                .as_mut()
                .expect("session present")
                .discard_verify();
        }
        if let (Some(pool), Some(d)) = (self.draft.as_ref(), draft_model) {
            pool.release(d.session);
        }

        if let Some(placer) = placer.as_mut() {
            let from = logprobs.len();
            placer.finish(&mut logprobs);
            if let Some(sink) = &options.logprob_sink {
                logprobs[from..].iter().for_each(|e| sink.push(e.clone()));
            }
        }
        if stop_type == StopType::Word {
            // The tokens of a stop sequence trimmed from the text go with it.
            logprobs.retain(|e: &crate::types::TokenLogprob| e.start < text.response.len());
        } else {
            stream.release_all();
        }
        stream.finish(&text.response, on_text.as_deref_mut());

        let decode_ms = decode_start.elapsed().as_secs_f64() * 1000.0;
        let n_decoded = text.n_decoded;
        let decode_tps = if decode_ms > 0.0 && n_decoded > 0 {
            n_decoded as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok(DecodeOutcome {
            response: text.response,
            n_decoded,
            fed_tokens,
            decode_tps,
            decode_ms,
            stop_sequence,
            stop_type,
            stop_token,
            token_ids: text.decoded_ids,
            logprobs,
            reasoning_tokens: reasoning.map(|r| r.count),
        })
    }

    /// Whether this request decodes one token at a time, with no drafting:
    /// [`GenerationOptions::needs_plain_decode`], or a reasoning budget on a
    /// model whose reasoning tags let the engine force the end tag (without
    /// tags the budget does nothing, so drafting stays on).
    fn needs_plain_decode(&self, options: &GenerationOptions) -> bool {
        options.needs_plain_decode()
            || (options.reasoning_budget.is_some() && self.reasoning_tags.is_some())
    }

    /// The request's static logit controls, resolved against this model's
    /// vocabulary: logit biases (text keys tokenized), the allowed-token
    /// list, and the stateful Mirostat and DRY samplers, seeded with the
    /// prompt's tail.
    fn logit_controls(
        &self,
        options: &GenerationOptions,
        seed: u64,
        prompt: &[u32],
        n_ctx: usize,
    ) -> LogitControls {
        let mut controls = LogitControls {
            seed,
            ..LogitControls::default()
        };
        // Only a request that names tokens pays for the vocabulary size (the
        // tokenizer builds its whole vocabulary map to count it).
        let vocab = if options.logit_bias.is_empty()
            && options.allowed_token_ids.is_none()
            && !options.dry.enabled()
        {
            0
        } else {
            self.vocab_size()
        };
        for bias in &options.logit_bias {
            match &bias.token {
                TokenRef::Id(id) => {
                    if (*id as usize) < vocab {
                        controls.bias.push((*id, bias.bias));
                    }
                }
                TokenRef::Text(text) => {
                    for id in self.tokenize(text, false).unwrap_or_default() {
                        controls.bias.push((id, bias.bias));
                    }
                }
            }
        }
        if let Some(allowed) = &options.allowed_token_ids {
            let mut allowed: Vec<u32> = allowed
                .iter()
                .copied()
                .filter(|&id| (id as usize) < vocab)
                .collect();
            allowed.sort_unstable();
            allowed.dedup();
            controls.allowed = Some(allowed);
        }
        if options.mirostat != 0 {
            controls.mirostat = Some(crate::sampling::Mirostat::new(
                options.mirostat,
                options.mirostat_tau,
                options.mirostat_eta,
            ));
        }
        if options.dry.enabled() {
            let pieces = self.vocab_pieces.get_or_init(|| {
                (0..vocab as u32)
                    .map(|id| {
                        self.tokenizer()
                            .ok()
                            .and_then(|tokenizer| tokenizer.decode(&[id], false).ok())
                            .unwrap_or_default()
                    })
                    .collect()
            });
            let tokenize = |s: &str| self.tokenize(s, false).unwrap_or_default();
            let mut dry = crate::sampling::Dry::new(&options.dry, n_ctx, pieces, &tokenize);
            for &token in prompt {
                dry.accept(token);
            }
            controls.dry = Some(dry);
        }
        controls
    }

    /// Token sequences for vLLM's `bad_words`, by its rules
    /// (`SamplingParams.update_from_tokenizer`): each distinct word without
    /// its leading whitespace, plus the space-prefixed form when that is
    /// as long and starts with a different token (a word token of its
    /// own).  An empty word, one that tokenizes to nothing, more than
    /// [`MAX_BAD_WORDS`] sequences or more than [`MAX_BAD_WORD_TOKENS`]
    /// tokens in all is a client error; tokenizing stops at the first
    /// sequence past the limit, so a long list costs no more than that.
    fn bad_word_sequences(&self, words: &[String]) -> Result<Vec<Vec<u32>>> {
        let invalid = |message: String| Err(JoshuaError::InvalidRequest(message));
        let mut seen = std::collections::HashSet::new();
        let mut out: Vec<Vec<u32>> = Vec::new();
        for word in words {
            if word.is_empty() {
                return invalid("bad_words cannot contain an empty string.".to_string());
            }
            // Leading spaces are dropped before tokenizing, so "word" and
            // " word" are the same entry.
            let word = word.trim_start();
            if !seen.insert(word) {
                continue;
            }
            let plain = self.tokenize(word, false)?;
            if plain.is_empty() {
                return invalid(
                    "bad_words entries must tokenize to at least one token.".to_string(),
                );
            }
            let spaced = self.tokenize(&format!(" {word}"), false)?;
            let own_word = spaced.len() == plain.len() && spaced.first() != plain.first();
            for sequence in std::iter::once(plain).chain(own_word.then_some(spaced)) {
                out.push(sequence);
                if out.len() > MAX_BAD_WORDS {
                    return invalid(format!(
                        "Too many bad words after tokenization: {}. The max number is \
                         {MAX_BAD_WORDS}.",
                        out.len()
                    ));
                }
            }
        }
        let total: usize = out.iter().map(Vec::len).sum();
        if total > MAX_BAD_WORD_TOKENS {
            return invalid(format!(
                "Too many total bad word tokens: {total}. The max is {MAX_BAD_WORD_TOKENS}."
            ));
        }
        Ok(out)
    }

    /// A draft-model session for a request whose context is `prompt`, its
    /// KV cache brought up to the whole prompt (outside the decode loop's
    /// cost gate, which measures the per-step cost only).
    fn start_draft(
        &self,
        draft: &crate::draft_model::DraftModel,
        prompt: &[u32],
    ) -> Result<crate::draft_model::DraftSession> {
        let mut session = draft.acquire(prompt)?;
        session.sync(prompt, draft.device())?;
        Ok(session)
    }

    /// Draft up to `n` tokens continuing `state.context` with the draft
    /// model, sampling each from the draft's own distribution under the
    /// request's sampling settings (its argmax at temperature 0).  The target
    /// later keeps a draft only when it matches its own draw at that position,
    /// so the draft distribution does not need to be recorded.  Drafting stops
    /// after an end-of-sequence token.
    fn draft_with_model(
        &self,
        state: &mut DraftModelState,
        n: usize,
        target_vocab: usize,
        options: &GenerationOptions,
        recent_tokens: &[u32],
        rng: &mut StdRng,
        drafts: &mut Vec<u32>,
    ) -> Result<()> {
        let Some(draft) = self.draft.as_ref() else {
            return Ok(());
        };
        let device = draft.device();
        let DraftModelState {
            session,
            context,
            sampler,
            window,
            window_len,
        } = state;
        drafts.clear();
        let mut logits = session.sync(context, device)?;
        window.clear();
        window.extend_from_slice(recent_tokens);
        for j in 0..n {
            let dist = sampler.distribution(
                &logits, options, window, None, (context.len() + j) as u64,
            )?;
            let token = dist.sample(rng)?;
            if token as usize >= target_vocab {
                // The draft vocabulary may be longer than the target's; such an
                // id has no target embedding, so end the draft here instead of
                // feeding a block the target cannot score.
                break;
            }
            drafts.push(token);
            if j + 1 == n || self.eos_token_ids.contains(&token) {
                break;
            }
            if *window_len > 0 {
                if window.len() >= *window_len {
                    window.remove(0);
                }
                window.push(token);
            }
            logits = session.push(token, device)?;
        }
        Ok(())
    }

    /// Append one generated token to the response text and the
    /// repetition-penalty window.  Returns the matched stop sequence, if any
    /// (the response is trimmed to before it unless the request keeps it).
    /// Stop sequences are not checked until `min_tokens` tokens exist.
    fn emit_token(
        &self,
        text: &mut DecodeText<'_>,
        token: u32,
        options: &GenerationOptions,
    ) -> Result<Option<String>> {
        text.decoded_ids.push(token);
        text.stable = text.response.len();
        if self.byte_level_decode {
            // Byte-level BPE splits multi-byte UTF-8 across token
            // boundaries — a single token can be a lone byte (e.g.
            // DeepSeek's raw-byte vocab entries `¡`..`ÿ`), which is
            // invalid UTF-8 on its own and would decode to U+FFFD.
            // [`ByteWindowDecoder`] keeps that byte state across tokens
            // without re-decoding the whole output every step (the old
            // whole-buffer decode made generation O(n²) in length).
            let response = std::mem::take(&mut text.response);
            (text.response, text.stable) =
                text.byte_window
                    .push(self.tokenizer()?, token, response, &text.decoded_ids)?;
        } else if self.tokenizer()?.get_decoder().is_some() {
            // Explicit decoders may need multiple tokens to complete a UTF-8
            // character or determine spacing. Only emitted (accepted) tokens
            // reach this state, including during speculative verification.
            if let Some(piece) = text
                .stream
                .step(token)
                .map_err(|e| JoshuaError::Inference(e.to_string()))?
            {
                text.response.push_str(&piece);
            }
        } else {
            // Decoder-less / word-level tokenizers: batch decoding would
            // join pieces with spaces, so decode each token and append.
            let piece = self
                .tokenizer()?
                .decode(&[token], false)
                .map_err(|e| JoshuaError::Inference(e.to_string()))?;
            text.response.push_str(&piece);
        }
        text.n_decoded += 1;

        // Maintain sliding-window token history for repetition penalty.
        if text.window > 0 {
            if text.recent_tokens.len() >= text.window {
                text.recent_tokens.remove(0);
            }
            text.recent_tokens.push(token);
        }

        if text.n_decoded <= options.min_tokens {
            return Ok(None);
        }
        Ok(Self::check_stop_sequences(
            &mut text.response,
            &options.stop_sequences,
            options.include_stop_str_in_output,
        ))
    }

    // ─── Embeddings ───────────────────────────────────────────────────────────

    /// Compute dense embeddings for one or more texts.
    ///
    /// Runs a single hidden-state forward pass per text and pools according
    /// to the model's GGUF `pooling_type` metadata (mean by default, or
    /// CLS / last-token for models converted with an explicit pooling head,
    /// e.g. Qwen3-Embedding).  Vectors are L2-normalised.
    ///
    /// Supported architectures: llama (e5-mistral, SFR-Embedding, …), qwen2
    /// (gte-Qwen2), and qwen3 (Qwen3-Embedding).
    pub fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(self.embed_with_usage(texts)?.0)
    }

    /// Like [`Engine::embed`], additionally returning the total number of
    /// input tokens processed.
    pub fn embed_with_usage(&self, texts: &[String]) -> Result<(Vec<Vec<f32>>, u32)> {
        self.embed_inner(&Self::text_prompts(texts), None)
    }

    /// [`Engine::embed_with_usage`] that gives up once `cancel` is set.
    ///
    /// The flag is checked before each input text, so a batch whose
    /// requester went away (an HTTP client, or a `joshua route` coordinator
    /// that closed its connection) releases the engine's concurrency permit
    /// after at most one more text instead of embedding the whole batch for
    /// nobody.  A cancelled call returns [`JoshuaError::Cancelled`].
    pub fn embed_with_usage_cancellable(
        &self,
        texts: &[String],
        cancel: &AtomicBool,
    ) -> Result<(Vec<Vec<f32>>, u32)> {
        self.embed_inner(&Self::text_prompts(texts), Some(cancel))
    }

    /// [`Engine::embed_with_usage_cancellable`] for inputs given as text,
    /// token ids or both (the OpenAI and vLLM `input` forms).  Token ids are
    /// this model's, used verbatim; text gets the tokenizer's special tokens
    /// when the prompt asks for them.
    pub fn embed_prompts_cancellable(
        &self,
        prompts: &[RawPrompt],
        cancel: &AtomicBool,
    ) -> Result<(Vec<Vec<f32>>, u32)> {
        self.embed_inner(prompts, Some(cancel))
    }

    fn text_prompts(texts: &[String]) -> Vec<RawPrompt> {
        texts.iter().map(|text| RawPrompt::text(text.as_str())).collect()
    }

    fn embed_inner(
        &self,
        prompts: &[RawPrompt],
        cancel: Option<&AtomicBool>,
    ) -> Result<(Vec<Vec<f32>>, u32)> {
        if self.is_sllm() {
            return Err(JoshuaError::InvalidRequest(
                "SLLM checkpoints do not expose text embeddings".into(),
            ));
        }
        if self.remote_only() {
            return Err(JoshuaError::InvalidRequest(
                "embeddings are not available for a model served by remote workers".into(),
            ));
        }
        // Embeddings also load/hold a model instance — bound concurrency.
        let _permit = InFlightGuard::acquire_with(
            &self.in_flight,
            self.max_concurrency,
            self.admission_queue_depth,
            self.queue_timeout,
            cancel,
        )?;
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(JoshuaError::Cancelled);
        }
        let model = self.embedding_model()?;
        let mut vectors = Vec::with_capacity(prompts.len());
        let mut total_tokens: u32 = 0;
        for prompt in prompts {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(JoshuaError::Cancelled);
            }
            let tokens = self.tokenize_prompt(prompt)?;
            if tokens.is_empty() {
                return Err(JoshuaError::InvalidRequest(
                    "an embedding input has no tokens".into(),
                ));
            }
            if tokens.len() >= self.n_ctx as usize {
                return Err(JoshuaError::PromptTooLong(
                    tokens.len(),
                    self.n_ctx as usize,
                ));
            }
            total_tokens += tokens.len() as u32;
            let vector = model
                .embed_tokens(&tokens)
                .map_err(|e| JoshuaError::Inference(e.to_string()))?;
            vectors.push(vector);
        }
        Ok((vectors, total_tokens))
    }

    /// Get (building on first use) the shared embedding model.
    fn embedding_model(&self) -> Result<Arc<EmbeddingModel>> {
        // Recover from poisoning: the slot holds an `Arc<EmbeddingModel>`
        // (immutable once built), so a prior panic can't have left it
        // inconsistent, and failing permanently would break all embeddings.
        let mut slot = self
            .embed_model
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(model) = slot.as_ref() {
            return Ok(Arc::clone(model));
        }
        let mut cursor = Cursor::new(&self.mmap()?[..]);
        let gguf = gguf_file::Content::read(&mut cursor)
            .map_err(|e| JoshuaError::ModelLoad(format!("GGUF read failed: {e}")))?;
        let model = EmbeddingModel::from_gguf(gguf, &mut cursor, &self.device)
            .map_err(|e| JoshuaError::InvalidRequest(e.to_string()))?;
        let model = Arc::new(model);
        *slot = Some(Arc::clone(&model));
        Ok(model)
    }

    // ─── Private helpers ─────────────────────────────────────────────────────

    /// Number of requests so far that continued from a cached KV prefix.
    pub fn kv_reuse_count(&self) -> u64 {
        self.kv_reuses.load(Ordering::Relaxed)
    }

    /// Prompt tokens skipped by successful cached-state prefills.
    pub fn kv_tokens_reused(&self) -> u64 {
        self.kv_tokens_reused.load(Ordering::Relaxed)
    }

    /// Warm-session count and reported state bytes, excluding shared weights.
    /// Remote backends do not expose their state allocation and report zero bytes.
    pub fn warm_cache_stats(&self) -> (usize, u64) {
        let pool = self.model_pool();
        (
            pool.len(),
            pool.iter().fold(0u64, |bytes, entry| {
                bytes
                    .saturating_add(entry.session.state_bytes())
                    .saturating_add((entry.tokens.capacity() as u64).saturating_mul(4))
            }),
        )
    }

    /// Number of requests so far that continued from a cached KV prefix
    /// recovered across an edit of the conversation (the prompt shares only
    /// a prefix with the cached history, so the session state was rewound
    /// to that common prefix).  Included in [`Engine::kv_reuse_count`].
    pub fn kv_edit_reuse_count(&self) -> u64 {
        self.kv_edit_reuses.load(Ordering::Relaxed)
    }

    /// Speculative decoding settings in effect, if enabled — `None` also
    /// when a configuration was requested but the model's architecture
    /// cannot run speculative decoding (see
    /// [`crate::model::Architecture::unsupported_speculative_reason`]),
    /// rather than a setting decode time would silently skip.
    pub fn speculative_config(&self) -> Option<SpeculativeConfig> {
        self.speculative
    }

    /// Enable (or disable) speculative token generation after construction.
    /// See [`EngineOptions::speculative`].
    ///
    /// Gated on the architecture like the constructor: on a model that
    /// cannot run speculative decoding this warns and stores `None` rather
    /// than a configuration decode time would silently skip.
    pub fn with_speculative(mut self, config: Option<SpeculativeConfig>) -> Self {
        self.speculative = config.and_then(|config| match self.arch {
            Some(arch) => match arch.unsupported_speculative_reason() {
                Some(reason) => {
                    tracing::warn!(
                        "speculative decoding is not available on {}: {reason}; \
                         the request is ignored for this model",
                        arch.display_name(),
                    );
                    None
                }
                None => Some(SpeculativeConfig::normalized(config)),
            },
            None => {
                tracing::warn!(
                    "speculative decoding requested, but no candle loader was detected for this \
                     model (unsupported architecture or NPU-only); the request is ignored"
                );
                None
            }
        });
        self
    }

    /// Speculative-decoding counters accumulated over every request so far.
    pub fn speculative_stats(&self) -> SpeculativeStats {
        SpeculativeStats {
            drafted: self.spec_drafted.load(Ordering::Relaxed),
            accepted: self.spec_accepted.load(Ordering::Relaxed),
            verify_steps: self.spec_verify_steps.load(Ordering::Relaxed),
        }
    }

    /// Route generation through an NPU backend (see [`crate::npu`]).
    ///
    /// Generation requests try the backend first and transparently fall back
    /// to the candle CPU/GPU path when session creation or a forward pass
    /// fails; after `NPU_MAX_FAILURES` failures the backend is disabled
    /// for the engine's lifetime.  Embeddings always run on candle.
    pub fn with_npu_backend(mut self, backend: Arc<dyn NpuBackend>) -> Self {
        tracing::info!("NPU backend configured: {}", backend.name());
        self.npu = Some(NpuState {
            backend,
            failures: AtomicU32::new(0),
            disabled: AtomicBool::new(false),
            exclusive: false,
        });
        self
    }

    /// Run every generation on `backend` — a model whose weights live on
    /// other machines — and never load them locally: backend failures are
    /// returned to the caller instead of retried on the candle path, and
    /// embeddings are refused. `capacity` is how many sessions the backend
    /// holds at once; in-flight requests plus warm pooled sessions stay
    /// within it.
    pub fn with_remote_backend(mut self, backend: Arc<dyn NpuBackend>, capacity: usize) -> Self {
        tracing::info!("remote backend configured: {}", backend.name());
        self.remote_capacity = Some(capacity.max(1));
        self.fit_remote_capacity();
        self.npu = Some(NpuState {
            backend,
            failures: AtomicU32::new(0),
            disabled: AtomicBool::new(false),
            exclusive: true,
        });
        self
    }

    /// Split a remote backend's sessions between in-flight requests and the
    /// warm pool, whichever builder ran last.
    fn fit_remote_capacity(&mut self) {
        if let Some(capacity) = self.remote_capacity {
            // Keep about half the sessions warm for multi-turn KV reuse.
            self.max_concurrency = self.max_concurrency.min(capacity.div_ceil(2));
            self.remote_pool_cap = Some(capacity - self.max_concurrency);
        }
    }

    /// Whether every forward pass runs on a remote pipeline (this host has
    /// no weights to compute with, so embeddings are unavailable).
    pub fn remote_only(&self) -> bool {
        self.npu.as_ref().is_some_and(|n| n.exclusive)
    }

    /// Whether an NPU backend is configured and not (yet) disabled by the
    /// circuit breaker.
    pub fn npu_active(&self) -> bool {
        self.npu.as_ref().is_some_and(|n| n.usable())
    }

    /// Get a generation session ready to prefill `prompt_tokens`.
    ///
    /// When an NPU backend is configured, usable, and `allow_npu` is set,
    /// the session runs there; otherwise on the candle CPU/GPU path.  A
    /// failed NPU session creation counts against the circuit breaker and
    /// falls back to candle.
    ///
    /// Returns the session and how many leading prompt tokens its state
    /// already covers.  Preference order within the chosen kind:
    ///
    /// 1. a pooled instance whose fed-token history is a strict prefix of
    ///    the prompt (longest match wins) — only the suffix needs prefill;
    /// 2. a pooled instance whose history shares only a *prefix* with the
    ///    prompt (an edited conversation — agent harnesses truncate or
    ///    replace middle blocks such as old tool outputs): where the
    ///    architecture supports it, its KV state is rewound to the longest
    ///    common prefix and only the diverging remainder is prefilled;
    /// 3. a pooled instance whose state can be cleared — skips re-creating
    ///    the session;
    /// 4. a fresh session (NPU) or a fresh instance from the mmap (candle).
    ///
    /// The session runs `adapters` (see [`GenSession::set_adapters`]); a
    /// request with adapters never runs on the NPU.  `scope` must be the
    /// request's [`GenerationOptions::cache_namespace`], which names the
    /// adapter set, so reused state was computed under the same one.
    fn acquire_session(
        &self,
        prompt_tokens: &[u32],
        allow_npu: bool,
        scope: Option<crate::affinity::Scope>,
        adapters: Option<&Arc<crate::lora::ActiveSet>>,
    ) -> Result<(GenSession, usize)> {
        let (mut session, reused) =
            self.acquire_session_inner(prompt_tokens, allow_npu, scope, adapters)?;
        // Pooled and cached state comes from this scope, so the set is
        // already the session's and nothing is cleared; a session cleared
        // here (state from elsewhere) is reused from its start.
        let cleared = session.set_adapters(adapters.cloned())?;
        Ok((session, if cleared { 0 } else { reused }))
    }

    fn acquire_session_inner(
        &self,
        prompt_tokens: &[u32],
        allow_npu: bool,
        scope: Option<crate::affinity::Scope>,
        adapters: Option<&Arc<crate::lora::ActiveSet>>,
    ) -> Result<(GenSession, usize)> {
        let want_npu = allow_npu
            && adapters.is_none()
            && self.npu.as_ref().is_some_and(|n| n.usable());

        // Edited-context candidate, if any: picked under the pool lock, but
        // rewound (a potentially large KV copy) outside the critical section
        // below so concurrent acquire/release is never stalled by it.
        let mut edit_pick: Option<(CachedModel, usize)> = None;
        // Whether the prefix cache holds a longer reusable state than any
        // pooled session can be rewound to (decided under the pool lock).
        let mut from_cache;
        // A pooled session to clear for this unrelated prompt.
        let mut clear_pick: Option<CachedModel> = None;

        {
            let mut pool = self.model_pool();
            pool.retain(|entry| {
                entry.scope.is_none() || entry.parked_at.elapsed() < crate::affinity::TTL
            });
            // Only reuse sessions of the kind this request will run on —
            // mixing kinds mid-conversation would splice numerically
            // different logits into one generation.
            let best = pool
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    // An empty history is a prefix of every prompt but
                    // carries no reusable KV — skip it so entries parked
                    // empty (or poisoned, below) reach the clearing path
                    // instead of being served as-is.
                    !c.tokens.is_empty()
                        && c.scope == scope
                        && c.session.is_npu() == want_npu
                        && c.tokens.len() < prompt_tokens.len()
                        && prompt_tokens.starts_with(&c.tokens)
                })
                .max_by_key(|(_, c)| c.tokens.len())
                .map(|(i, _)| i);
            // A longer prefix-cache entry (a parked conversation that went
            // further) beats continuing a shorter pooled one, which then
            // stays pooled.
            let cached = if want_npu {
                0
            } else {
                self.prefix_cache().best_len_scoped(prompt_tokens, scope)
            };
            from_cache = best.is_some_and(|i| cached > pool[i].tokens.len());
            if let Some(i) = best.filter(|_| !from_cache) {
                let cached = pool.swap_remove(i);
                self.kv_reuses.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(
                    reused_tokens = cached.tokens.len(),
                    prompt_tokens = prompt_tokens.len(),
                    npu = want_npu,
                    "Continuing from cached KV prefix"
                );
                return Ok((cached.session, cached.tokens.len()));
            }
            // Edited-context reuse: no pooled history extends this prompt,
            // but one may share a prefix with it.  Rewind that instance's
            // KV state to the common prefix instead of throwing the whole
            // prefill away.  Candle path only — NPU plugins own their token
            // history internally, so their sessions can never be rewound.
            //
            // Two shapes of edit reach this path:
            // * a *truncating* edit (harness dropped/replaced middle blocks)
            //   leaves `lcp < prompt.len()`: rewind to `lcp` and prefill the
            //   diverging remainder;
            // * a *rollback* (regenerate/retry: prompt is a strict prefix of
            //   the history) has `lcp == prompt.len()` — rewinding to `lcp`
            //   would leave nothing to prefill, and the logits for the token
            //   after the prompt are not recoverable from a cache alone, so
            //   rewind to `lcp - 1` and re-prefill just the final token.
            //   (`keep == 0` on single-token prompts degenerates to a clear.)
            //
            // A model with recurrent layers rewinds only to a prefix
            // checkpoint (a copy of its running state taken at the end of an
            // earlier prefill), so its candidate keeps the latest checkpoint
            // at or before that point rather than the whole common prefix.
            if !want_npu && !from_cache {
                let best_edit = pool
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.scope == scope && !c.session.is_npu())
                    .map(|(i, c)| {
                        let lcp = longest_common_prefix(&c.tokens, prompt_tokens);
                        // Rollback case: keep one token behind so the suffix
                        // prefill is never empty.
                        let keep = lcp.min(prompt_tokens.len().saturating_sub(1));
                        (i, c.session.rewind_target(keep))
                    })
                    .filter(|(_, keep)| *keep > 0)
                    // Longest reusable prefix first; pass 1's exact-prefix
                    // matches are intentionally preferred over longer edit
                    // candidates because they need no KV copy at all.
                    .max_by_key(|(_, keep)| *keep);
                // A prefix-cache entry at least as long as the best rewind
                // wins: starting from it leaves the pooled conversation whole
                // (a new chat sharing only the system prompt would otherwise
                // rewind, and so destroy, another chat's session).
                match best_edit {
                    Some((_, keep)) if cached >= keep => from_cache = true,
                    Some((i, keep)) => edit_pick = Some((pool.swap_remove(i), keep)),
                    None => from_cache = cached > 0,
                }
            }
            // The clear path runs only when no rewind was picked — rewinding
            // preserves strictly more work than clearing.
            if edit_pick.is_none() && !from_cache {
                let resettable = pool.iter().position(|c| c.session.is_npu() == want_npu);
                clear_pick = resettable.map(|i| pool.swap_remove(i));
            }
        }

        // Clearing a pooled session ends its conversation; park it first
        // (outside the pool lock) so it can resume when its client returns —
        // two alternating conversations would otherwise each re-read the
        // other's history away.
        if let Some(mut cached) = clear_pick {
            self.park_session(&cached.session, &cached.tokens, cached.scope);
            if cached.session.clear_state() {
                tracing::debug!(npu = want_npu, "Reusing pooled session with cleared state");
                return Ok((cached.session, 0));
            }
            // Reset failed (e.g. dead shim): drop it and fall through.
        }

        if from_cache {
            if let Some(resumed) = self.resume_from_prefix_cache(prompt_tokens, scope, adapters)? {
                return Ok(resumed);
            }
        }

        // Attempt the rewind outside the pool lock.
        if let Some((mut cached, lcp)) = edit_pick {
            if cached.session.truncate_to(lcp) {
                self.kv_reuses.fetch_add(1, Ordering::Relaxed);
                self.kv_edit_reuses.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(
                    reused_tokens = lcp,
                    dropped_tokens = cached.tokens.len().saturating_sub(lcp),
                    prompt_tokens = prompt_tokens.len(),
                    "Continuing from cached KV prefix after context edit"
                );
                return Ok((cached.session, lcp));
            }
            // Truncation failed unexpectedly.  The failure may have hit
            // part-way through the per-layer loop, leaving earlier layers
            // shortened and later ones not — a cache that no longer matches
            // any single prefix of anything.  Poison the entry twice over:
            // clear the state outright when possible, and park it with empty
            // tokens so every reuse pass skips it (an empty history is a
            // prefix of every prompt, so the strict-prefix pass alone would
            // still match it).  If the clear also fails, the entry is dropped
            // by falling out of the block with `clear_ok == false`.
            {
                let clear_ok = cached.session.clear_state();
                if clear_ok {
                    cached.tokens.clear();
                    let mut pool = self.model_pool();
                    pool.push(cached);
                    while pool.len() > MAX_CACHED_MODELS {
                        pool.remove(0);
                    }
                }
                // !clear_ok: drop the instance entirely — a session whose
                // state cannot even be reset is not worth parking.
            }
        }

        if want_npu {
            let npu = self.npu.as_ref().expect("checked above");
            match npu.backend.create_session(&self.model_path, self.n_ctx) {
                Ok(session) => return Ok((GenSession::Npu(session), 0)),
                Err(e) => {
                    npu.record_failure(&npu.backend.name(), &e);
                    if self.arch_error.is_some() || npu.exclusive {
                        // Without a candle loader for this architecture the
                        // fallback can only report "unsupported model", which
                        // would mask the real accelerator failure.
                        return Err(JoshuaError::ModelLoad(format!(
                            "{} session creation failed: {e}",
                            npu.backend.name()
                        )));
                    }
                    tracing::warn!("NPU session creation failed, using candle path: {e}");
                }
            }
        }

        Ok((GenSession::Candle(Box::new(self.load_model()?)), 0))
    }

    // ─── LoRA adapters ────────────────────────────────────────────────────────

    /// The projections adapters are validated against, read once from a
    /// model instance (which then joins the pool); `None` for a loader that
    /// applies no adapters.
    fn lora_table(&self) -> Result<Option<crate::lora::SlotTable>> {
        if let Some(table) = self.lora_slots.get() {
            return Ok(table.clone());
        }
        let model = self.load_model()?;
        let table = model.lora_slots();
        self.release_model(GenSession::Candle(Box::new(model)), Vec::new(), None);
        Ok(self.lora_slots.get_or_init(|| table).clone())
    }

    /// Load the LoRA adapter at `path` under `name` (its file stem by
    /// default) at server-wide scale `scale` (see [`crate::lora_registry`]).
    pub fn load_lora(
        &self,
        path: &Path,
        name: Option<&str>,
        scale: f32,
    ) -> Result<crate::lora_registry::LoraInfo> {
        let table = self.lora_table()?.ok_or_else(|| {
            JoshuaError::InvalidRequest(
                "LoRA adapters are not supported for this model's architecture".to_string(),
            )
        })?;
        let info = self.lora.load(path, name, scale, &table)?;
        tracing::info!(id = info.id, name = %info.name, path = %path.display(), scale, "loaded a LoRA adapter");
        Ok(info)
    }

    /// Replace the LoRA adapter named `name` with the file at `path`,
    /// keeping its id and server-wide scale; on any error the old one stays
    /// loaded.  Idle sessions running the old one go back to the base model.
    pub fn replace_lora(&self, name: &str, path: &Path) -> Result<crate::lora_registry::LoraInfo> {
        let table = self.lora_table()?.ok_or_else(|| {
            JoshuaError::InvalidRequest(
                "LoRA adapters are not supported for this model's architecture".to_string(),
            )
        })?;
        let (info, _) = self.lora.replace(name, path, &table)?;
        for cached in self.model_pool().iter_mut() {
            self.detach_unloaded_adapters(&mut cached.session, &mut cached.tokens);
        }
        tracing::info!(id = info.id, name = %info.name, path = %path.display(), "replaced a LoRA adapter");
        Ok(info)
    }

    /// Unload the LoRA adapter named `name`.  Idle pooled sessions running
    /// it go back to the base model (their state is cleared), so the
    /// adapter's weights are freed once the requests running it finish;
    /// those return their sessions through [`Self::release_model`], which
    /// detaches them the same way.
    pub fn unload_lora(&self, name: &str) -> Result<crate::lora_registry::LoraInfo> {
        let info = self.lora.unload(name)?;
        for cached in self.model_pool().iter_mut() {
            self.detach_unloaded_adapters(&mut cached.session, &mut cached.tokens);
        }
        Ok(info)
    }

    /// How many idle pooled sessions run a LoRA adapter set (for tests).
    #[doc(hidden)]
    pub fn pooled_adapter_sessions(&self) -> usize {
        self.model_pool()
            .iter()
            .filter(|c| c.session.adapters().is_some())
            .count()
    }

    /// Put `session` back on the base model, with its state and `tokens`
    /// cleared, when it runs an adapter that is no longer loaded.
    fn detach_unloaded_adapters(&self, session: &mut GenSession, tokens: &mut Vec<u32>) {
        let Some(set) = session.adapters() else {
            return;
        };
        if self.lora.holds(&set) {
            return;
        }
        drop(set);
        match session.set_adapters(None) {
            Ok(_) => tokens.clear(),
            Err(e) => tracing::warn!(error = %e, "could not detach an unloaded LoRA adapter"),
        }
    }

    /// The loaded LoRA adapters, by id.
    pub fn lora_adapters(&self) -> Vec<crate::lora_registry::LoraInfo> {
        self.lora.list()
    }

    /// The id of the LoRA adapter named `name`.
    pub fn lora_id(&self, name: &str) -> Option<usize> {
        self.lora.id_of(name)
    }

    /// Set the server-wide LoRA scales: the listed adapters' to theirs and
    /// every other one's to 0.
    pub fn set_lora_scales(&self, scales: &[crate::types::LoraScale]) -> Result<()> {
        self.lora.set_scales(scales)
    }

    /// The adapter set `options` runs (its own `lora` scales or the
    /// server-wide ones), or `None` for the base model.
    fn lora_set(&self, options: &GenerationOptions) -> Result<Option<Arc<crate::lora::ActiveSet>>> {
        self.lora.select(options.lora.as_deref())
    }

    // ─── Prefix cache ─────────────────────────────────────────────────────────

    /// Lock the prefix cache (poison is recovered for the same reason as the
    /// pool's: its entries are plain data).
    fn prefix_cache(
        &self,
    ) -> std::sync::MutexGuard<'_, crate::prefix_cache::PrefixCache<Arc<ModelSnapshot>>> {
        self.prefix_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The prefix cache's counters and occupancy.
    pub fn prefix_cache_stats(&self) -> crate::prefix_cache::PrefixCacheStats {
        self.prefix_cache().stats()
    }

    /// Whether free RAM leaves room to store another snapshot: the cache's
    /// budget is a ceiling, not a reservation, so a box that has since filled
    /// up keeps its roots but parks nothing more.
    fn ram_allows_parking() -> bool {
        Self::ram_allows_copy(0)
    }

    /// Whether host RAM can take a `bytes` snapshot and still keep
    /// [`Self::ram_allows_parking`]'s margin: the copy exists alongside the
    /// live session it is taken from.
    fn ram_allows_copy(bytes: u64) -> bool {
        crate::placement::available_ram_bytes()
            .is_none_or(|free| free >= LOW_MEM_FLOOR * 3 + bytes)
    }

    /// Whether a recurrent session's state after `keep` of the `len` tokens
    /// it holds could fit the prefix cache, judged before reading the prompt
    /// again to get it.  The state at `keep` is unknown until then: its
    /// attention part grows with the tokens, its recurrent part does not.
    /// The estimate scales the whole state by `keep / len`, a lower bound,
    /// so a root that fits is never passed over; [`Engine::store_root`]
    /// checks the real size.
    fn root_may_fit(&self, session: &GenSession, keep: usize, len: usize) -> bool {
        let bytes = (session.state_bytes() as u128 * keep as u128 / len.max(1) as u128) as u64;
        self.prefix_cache().fits(bytes) && Self::ram_allows_copy(bytes)
    }

    /// Whether a snapshot of `session` after `keep` of its `len` tokens fits
    /// the cache and host RAM, checked before copying anything.  The size is
    /// an upper bound: the whole state, scaled to `keep` for an attention-only
    /// model, whose state is all KV rows.
    fn snapshot_fits(&self, session: &GenSession, keep: usize, len: usize) -> bool {
        let mut bytes = session.state_bytes();
        if session.supports_truncate() && keep < len && len > 0 {
            bytes = (bytes as u128 * keep as u128 / len as u128) as u64;
        }
        self.prefix_cache().fits(bytes) && Self::ram_allows_copy(bytes)
    }

    /// Where the shared head of a chat prompt ends, as a byte offset into the
    /// rendered `prompt`: the start of the first non-system message, i.e. the
    /// system prompt and the tool list every new chat of a client repeats.
    ///
    /// Found template-agnostically: the conversation is rendered again with
    /// that message's text replaced, and the two renders agree exactly up to
    /// it.  `None` with the prefix cache off or no such message.
    fn prompt_root_chars(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        options: &GenerationOptions,
        prompt: &str,
    ) -> Option<usize> {
        if !self.prefix_cache().enabled() {
            return None;
        }
        let i = messages.iter().position(|m| m.role != "system")?;
        let mut variant = messages.to_vec();
        variant[i].content = if messages[i].content.starts_with('\u{1}') { "\u{2}" } else { "\u{1}" }.into();
        let other = self.render_chat(&variant, tools, options).ok()?.text;
        let n = crate::prefix_cache::common_text_prefix(prompt, &other);
        (n > 0).then_some(n)
    }

    /// The prompt's shared head in tokens: the longest run of `prompt_tokens`
    /// that the text before `root_chars` tokenizes to (cutting the text can
    /// change how its last token splits, so the common prefix is what both
    /// agree on).  `None` below the root minimum.
    fn root_tokens(
        &self,
        prompt: &str,
        root_chars: usize,
        add_special_tokens: bool,
        prompt_tokens: &[u32],
    ) -> Option<usize> {
        let head = self
            .tokenizer()
            .ok()?
            .encode(prompt.get(..root_chars)?, add_special_tokens)
            .ok()?;
        let n = crate::prefix_cache::common_token_prefix(head.get_ids(), prompt_tokens);
        (n >= self.prefix_cache_root_min).then_some(n)
    }

    /// Whether `head` should become a root entry: the cache is on, keeps none
    /// for it yet, and the box has room.
    fn root_wanted(&self, head: &[u32], scope: Option<crate::affinity::Scope>) -> bool {
        let cache = self.prefix_cache();
        cache.enabled() && !cache.has_root_scoped(head, scope) && Self::ram_allows_parking()
    }

    /// Keep the state after `head` (of the `len` tokens the session has been
    /// fed) as a root entry.  Best-effort: a model outside the shared session,
    /// or a snapshot over budget, stores nothing.
    fn store_root(
        &self,
        model: &GenSession,
        head: &[u32],
        len: usize,
        scope: Option<crate::affinity::Scope>,
    ) {
        if !self.snapshot_fits(model, head.len(), len) {
            return;
        }
        if let Some(snap) = model.snapshot(head.len(), len) {
            let stored = self
                .prefix_cache()
                .insert_scoped(head.to_vec(), Arc::new(snap), true, scope);
            tracing::debug!(
                tokens = head.len(),
                stored,
                "prefix cache: system-prompt root"
            );
        }
    }

    /// Park a session the warm pool is letting go of, so its conversation can
    /// resume later without re-reading its history.
    fn park_session(
        &self,
        session: &GenSession,
        tokens: &[u32],
        scope: Option<crate::affinity::Scope>,
    ) {
        let min = PREFIX_CACHE_PARK_MIN.min(self.prefix_cache_root_min);
        if tokens.len() < min || !self.prefix_cache().enabled() {
            return;
        }
        if !Self::ram_allows_parking() {
            self.prefix_cache().shed();
            return;
        }
        if !self.snapshot_fits(session, tokens.len(), tokens.len()) {
            return;
        }
        if let Some(snap) = session.snapshot(tokens.len(), tokens.len()) {
            let stored = self
                .prefix_cache()
                .insert_scoped(tokens.to_vec(), Arc::new(snap), false, scope);
            tracing::debug!(
                tokens = tokens.len(),
                stored,
                "prefix cache: parked a conversation"
            );
        }
    }

    /// Start a session from the longest prefix-cache entry `prompt_tokens`
    /// extends: a fresh session over the shared weights takes the entry's
    /// state, so no pooled conversation is disturbed.  `None` when nothing
    /// matches or the state cannot be restored.
    fn resume_from_prefix_cache(
        &self,
        prompt_tokens: &[u32],
        scope: Option<crate::affinity::Scope>,
        adapters: Option<&Arc<crate::lora::ActiveSet>>,
    ) -> Result<Option<(GenSession, usize)>> {
        // Clone only the `Arc` under the cache mutex so concurrent requests
        // never wait on a full KV-cache copy.
        let hit = self
            .prefix_cache()
            .take_scoped(prompt_tokens, scope, |s| Ok::<_, ()>(Arc::clone(s)))
            .ok()
            .flatten();
        let Some(hit) = hit else {
            return Ok(None);
        };
        let mut session = GenSession::Candle(Box::new(self.load_model()?));
        // A snapshot restores only into a session running the adapter set
        // it was computed under.
        session.set_adapters(adapters.cloned())?;
        let restored = match Arc::try_unwrap(hit.snap) {
            Ok(owned) => session.restore(owned),
            Err(shared) => session.restore_shared(&shared),
        };
        if !restored {
            return Ok(None);
        }
        self.kv_reuses.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(
            reused_tokens = hit.len,
            prompt_tokens = prompt_tokens.len(),
            root = hit.root,
            "Continuing from the prefix cache"
        );
        Ok(Some((session, hit.len)))
    }

    /// Lock the warm-model pool, recovering the guard if a previous holder
    /// panicked.  A poisoned lock must not permanently disable reuse: the
    /// cached instances are plain data, and silently treating poison as
    /// "no pool" would force a fresh full model load on every subsequent
    /// request (a memory-amplifying, silent degradation).
    fn model_pool(&self) -> std::sync::MutexGuard<'_, Vec<CachedModel>> {
        self.model_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Return a finished session (state = `tokens`) to the pool.
    fn release_model(
        &self,
        session: GenSession,
        tokens: Vec<u32>,
        scope: Option<crate::affinity::Scope>,
    ) {
        let mut session = session;
        let mut tokens = tokens;
        self.detach_unloaded_adapters(&mut session, &mut tokens);
        let mut pool = self.model_pool();
        pool.push(CachedModel {
            session,
            tokens,
            scope,
            parked_at: Instant::now(),
        });
        // Evict oldest beyond the cap.  Under memory pressure the pool also
        // holds fewer (or no) idle sessions, so a heavy model's working set
        // isn't kept resident twice/three times just to warm a next request
        // (finding #2).
        // RAM-adaptive pool cap (#2 + #5).  Under pressure keep few/no idle
        // sessions (#2).  With ample free RAM keep MORE than the baseline so
        // concurrent requests REUSE one loaded model (and one GPU upload) rather
        // than each load+upload its own working set — that is the "share
        // immutable weights across sessions" win (#5), bounded by memory.
        let mut pool_cap: usize = match crate::placement::available_ram_bytes() {
            Some(free) if free < LOW_MEM_FLOOR => 0,
            Some(free) if free < LOW_MEM_FLOOR * 2 => 1,
            Some(free) if free >= MAX_CACHED_MODELS_MEM_HEADROOM => MAX_CACHED_MODELS_MEM,
            _ => MAX_CACHED_MODELS,
        };
        // On an accelerator, a session of an architecture that cannot share
        // weights is a whole copy of the model in device memory; the device
        // budget, not free RAM, bounds how many can stay warm.  Sessions
        // derived from the shared template are only a KV cache and keep the
        // RAM rule.
        if let Some(cap) = self.device_session_cap {
            let owns_weights = pool.last().is_some_and(
                |c| matches!(&c.session, GenSession::Candle(m) if !m.supports_shared_weights()),
            );
            if owns_weights {
                pool_cap = pool_cap.min(cap);
            }
        }
        if let Some(cap) = self.remote_pool_cap {
            pool_cap = cap;
        }
        let excess = pool.len().saturating_sub(pool_cap);
        let evicted: Vec<CachedModel> = pool.drain(..excess).collect();
        drop(pool);
        // Copy each evicted conversation into the prefix cache outside the
        // pool lock (a large KV copy must not stall other requests).
        for c in evicted {
            self.park_session(&c.session, &c.tokens, c.scope);
        }
    }

    /// Load a [`QuantizedModel`] from the memory-mapped GGUF file —
    /// architecture is auto-detected from the GGUF metadata.
    ///
    /// The instance starts with an empty KV cache.  Weights are read straight
    /// out of the shared mmap, so reloads involve no disk I/O.
    fn load_model(&self) -> Result<QuantizedModel> {
        // Unknown-architecture models (e.g. `deepseek4`) can only be served
        // by an NPU backend; surface the stored detection error when the
        // candle path is needed instead of half-loading.
        if let Some(err) = &self.arch_error {
            let msg = match &self.npu {
                Some(npu) if !npu.usable() => format!(
                    "{err}; the {} backend serving this model was disabled after \
                     {NPU_MAX_FAILURES} failures",
                    npu.backend.name()
                ),
                _ => err.clone(),
            };
            return Err(JoshuaError::ModelLoad(msg));
        }
        // Weight-sharing architectures load once: the first load becomes the
        // template and every session — this one included — is derived from
        // it, sharing the weights and adding only a KV cache.  The template
        // lock is held across the load so two first requests cannot race
        // into two uploads; later callers find the template and derive a
        // session in microseconds.
        let mut template = self
            .weights_template
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(session) = template.as_ref().and_then(|t| t.new_session()) {
            return Ok(session);
        }
        let mmap = self.mmap()?;
        let mut cursor = Cursor::new(&mmap[..]);
        let gguf = read_gguf_header(mmap)
            .map_err(|e| JoshuaError::ModelLoad(format!("GGUF read failed: {e}")))?;
        let extra_shards: Vec<crate::tensor_source::ExtraShard> = self
            .extra_mmaps
            .iter()
            .map(|(m, f, ov)| {
                crate::tensor_source::ExtraShard::from_mmap(Arc::clone(m), *ov)
                    .map(|s| s.with_file(f.clone()))
            })
            .collect::<candle_core::Result<_>>()
            .map_err(|e| JoshuaError::ModelLoad(format!("extra shard header read failed: {e}")))?;
        // Hand the loader the mapping so architectures Joshua implements
        // itself can borrow weights in place rather than copying them.
        let load = || {
            QuantizedModel::from_gguf_mmap_placed_with_overflow_spec(
                gguf,
                &mut cursor,
                &self.dense_device,
                &self.expert_device,
                Some(Arc::clone(mmap)),
                self.model_file.clone(),
                self.n_ctx as usize,
                self.device_expert_cache,
                self.cache_device.as_ref(),
                self.overflow_cache.as_ref(),
                self.engram_tier,
                self.ssd_expert_cache,
                extra_shards,
            )
        };
        // Read the NextN block only when it will draft.
        let kv_cache_type = self.kv_cache_type;
        let load = || crate::kv_compress::with_kv_cache_type(kv_cache_type, load);
        let mut model = if self.mtp > 0 {
            crate::quantized_qwen::with_mtp_block(load)
        } else {
            load()
        }
        .map_err(|e| JoshuaError::ModelLoad(format!("model init failed: {e}")))?;
        model.set_cache_aware_routing(self.cache_aware_routing);
        let mut budget = if self.expert_cache_auto {
            self.auto_expert_budget(&model)
        } else {
            self.pin_hot_experts
        };
        if let Some(cache) = model.device_expert_cache() {
            let overflow_hot = model
                .overflow_expert_cache()
                .map(|ov| {
                    ov.slots * crate::residency::HOT_SET_SHARE.0 / crate::residency::HOT_SET_SHARE.1
                })
                .unwrap_or(0);
            tracing::info!(
                "vram expert cache: {} slots ({:.2} GiB); {}",
                cache.slots,
                cache.budget_bytes as f64 / 2f64.powi(30),
                if budget == 0 {
                    "protecting the routing-frequency hot set (up to 3/4 of the slots) from eviction"
                } else {
                    "the --pin-hot-experts / --expert-cache hot set is protected from eviction"
                }
            );
            if budget == 0 {
                // With a device pool the hot set is what stays resident
                // under churn; size it to the pool's protected share (plus
                // overflow Tier-2's share when attached) so the frequency
                // policy runs without an explicit host budget.
                budget = if overflow_hot > 0 {
                    cache.slots + overflow_hot
                } else {
                    cache.slots * crate::residency::HOT_SET_SHARE.0
                        / crate::residency::HOT_SET_SHARE.1
                };
            } else if overflow_hot > 0 && !self.expert_cache_auto && self.pin_hot_experts == 0 {
                budget = budget.max(cache.slots + overflow_hot);
            }
        }
        // Tier 3: the SSD staging slab's engaged budget, alongside the VRAM
        // cache line above.  Only a deepseek4 load can have one.
        if let Some(cache) = model.ssd_expert_cache() {
            tracing::info!(
                "ssd expert cache (Tier 3): {} experts ({:.2} GiB staged-RAM budget); \
                 hot/staged experts are pread(2)-streamed from the model file",
                cache.slots,
                cache.budget_bytes as f64 / 2f64.powi(30),
            );
        }
        model.set_pin_hot_experts(budget);
        model.set_prefix_checkpoints(self.prefix_checkpoints);
        model.set_speculative_expert_prefetch(self.predict_experts);

        // Engram residency is reported separately from the routed-expert cache:
        // the engram tables are an independent placement policy, always
        // resolved straight from the mapping, never a Tier-1/2 slot.
        if let Some(eg) = model.engram_residency() {
            use crate::placement::EngramResidency;
            let tier = match eg.tier {
                EngramResidency::PromoteToRam => "ram",
                EngramResidency::ResolveFromMmap => "disk",
            };
            match eg.resident_bytes {
                Some(resident) => tracing::info!(
                    "engram residency [separate from expert cache]: tier={tier} layers={} mapped={:.2} GiB resident={:.2} GiB",
                    eg.layers,
                    eg.bytes_total as f64 / 2f64.powi(30),
                    resident as f64 / 2f64.powi(30),
                ),
                None => tracing::info!(
                    "engram residency [separate from expert cache]: tier={tier} layers={} mapped={:.2} GiB (resident unmeasurable)",
                    eg.layers,
                    eg.bytes_total as f64 / 2f64.powi(30),
                ),
            }
        }

        if self.mtp > 0 && !model.set_mtp(true) {
            tracing::warn!(
                "--mtp requested, but this model has no NextN / MTP block the loader reads; \
                 the flag is ignored"
            );
        }
        if self.cached_draft > 0 && !model.supports_cached_draft() {
            tracing::warn!(
                "--draft-cached requested, but this model's loader cannot draft with its \
                 cached experts (a MoE model on the qwen, deepseek2 or deepseek4 loader); \
                 the flag is ignored"
            );
        }
        match model.new_session() {
            Some(session) => {
                tracing::info!(
                    "weights loaded once and shared: every session adds only its KV cache"
                );
                *template = Some(model);
                Ok(session)
            }
            None => Ok(model),
        }
    }

    /// Phase-5 automatic sizing: pick the hot-expert budget from available
    /// memory, the per-expert byte size (model file / residency capacity) and
    /// a fixed headroom for the KV cache and the OS.
    fn auto_expert_budget(&self, model: &QuantizedModel) -> usize {
        let Some(free) = crate::placement::available_ram_bytes() else {
            tracing::info!("expert cache auto: no memory probe — leaving the budget 0");
            return 0;
        };
        let capacity = model.expert_residency_capacity();
        if capacity == 0 {
            tracing::info!("expert cache auto: no mmap-backed experts — leaving the budget 0");
            return 0;
        }
        let expert_bytes = (self.mmap().map_or(0, |mmap| mmap.len()) / capacity) as u64;
        let budget = crate::placement::expert_budget_for_memory(
            free,
            expert_bytes,
            capacity,
            AUTO_EXPERT_HEADROOM,
        );
        tracing::info!(
            "expert cache auto: {budget} experts from {:.1} GiB free (expert ~{:.1} MiB, capacity {capacity})",
            free as f64 / 2f64.powi(30),
            expert_bytes as f64 / 2f64.powi(20),
        );
        budget
    }

    /// Scan `response` for any configured stop sequence and truncate it
    /// (unless `keep`, vLLM's `include_stop_str_in_output`).  Returns the
    /// matched sequence so the caller can report why decoding stopped.
    fn check_stop_sequences(response: &mut String, stops: &[String], keep: bool) -> Option<String> {
        for stop in stops {
            if stop.is_empty() {
                continue;
            }
            if response.ends_with(stop.as_str()) {
                if !keep {
                    response.truncate(response.len() - stop.len());
                }
                return Some(stop.clone());
            }
        }
        None
    }
}


/// Length of the longest common token prefix of two sequences.
///
/// The reuse predicate for *edited* conversations: an agent harness that
/// truncates or replaces middle blocks (old tool outputs, thinking segments)
/// leaves a follow-up prompt that shares a prefix with the cached history
/// without extending it.  O(min(len)) with no allocation.
fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}


/// The bytes a vocabulary entry stands for: SentencePiece's `<0xNN>` byte
/// tokens and `▁` spaces, GPT-2 byte-level characters, or the entry's own
/// text.
/// `token`'s log-probability under `logits` (a log-softmax of the raw
/// logits), with the `top` likeliest tokens, most likely first.
fn token_logprob(logits: &[f32], token: u32, top: u32) -> crate::types::TokenLogprob {
    let max = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| ((v - max) as f64).exp())
        .sum();
    let lse = max + sum.ln() as f32;
    let logprob = |id: usize| match logits.get(id) {
        Some(v) if v.is_finite() => v - lse,
        _ => f32::NEG_INFINITY,
    };
    let k = top.min(crate::types::MAX_TOP_LOGPROBS) as usize;
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    if k > 0 {
        for (id, &v) in logits.iter().enumerate() {
            if !v.is_finite() || (best.len() == k && v <= best[k - 1].1) {
                continue;
            }
            let at = best.partition_point(|&(_, b)| b >= v);
            best.insert(at, (id as u32, v));
            best.truncate(k);
        }
    }
    let chosen = logits.get(token as usize).copied().unwrap_or(f32::NEG_INFINITY);
    let rank = 1 + logits.iter().filter(|v| v.is_finite() && **v > chosen).count() as u32;
    crate::types::TokenLogprob {
        token,
        logprob: logprob(token as usize),
        top: best.into_iter().map(|(id, v)| (id, v - lse)).collect(),
        rank,
        ..Default::default()
    }
}

/// Feed one scoring window to `session` from position 0 in bounded slices
/// ([`crate::ppl::slices`]), handing `on_rows` each slice's rows: the index
/// in `window` of the slice's first token, the tokens from there that the
/// rows predict (row `i` predicts `targets[i + 1]`), and the rows.  Without
/// all-position logits the slice is fed one token at a time, and the
/// window's last token, which nothing in it follows, is not fed.  Returns
/// how many of the window's tokens were fed.
fn score_window(
    session: &mut GenSession,
    window: &[u32],
    all_positions: bool,
    device: &Device,
    on_rows: &mut dyn FnMut(usize, &[u32], &[Vec<f32>]),
) -> Result<usize> {
    let _prompt = crate::moe::PromptScope::enter();
    let mut fed_to = 0;
    for slice in crate::ppl::slices(0, window.len(), crate::ppl::SCORE_ROWS_PER_PASS) {
        let fed = &window[slice.from..slice.to];
        let targets = &window[slice.from..slice.target_end];
        let rows = if all_positions {
            session.forward_tokens_all(fed, slice.pos, device, false)?
        } else {
            let mut rows = Vec::with_capacity(fed.len());
            for (i, tok) in fed.iter().enumerate() {
                if slice.from + i + 1 >= slice.target_end {
                    break;
                }
                rows.push(session.forward_tokens(std::slice::from_ref(tok), slice.pos + i, device)?);
            }
            rows
        };
        fed_to = slice.from + if all_positions { fed.len() } else { rows.len() };
        on_rows(slice.from, targets, &rows);
    }
    Ok(fed_to)
}

/// Places each generated token's [`crate::types::TokenLogprob`] in the
/// text: where its text starts, in bytes and characters, and whether it
/// reaches the answer, by following the text through a reasoning splitter
/// of its own: a token is answer when its text makes the splitter put out
/// answer text, so a token that closes the block and begins the answer
/// counts, while tags (whole or in pieces), reasoning, harmony headers and
/// dropped whitespace do not.  A token that adds no text yet (part of a
/// character) goes by whether the block is open.
///
/// While the splitter cannot tell yet what the output is (it may still
/// open a block, or a harmony header is being read), the tokens it holds
/// wait: they are answer if their text comes out as answer once it
/// decides, which shows as more answer text than the deciding token wrote.
struct LogprobPlacer {
    /// `chars` characters make up the text's first `bytes` bytes.
    bytes: usize,
    chars: usize,
    splitter: crate::reasoning::ReasoningSplitter,
    /// How much of the text the splitter has been given.
    fed: usize,
    /// Tokens whose text the splitter holds undecided.
    pending: Vec<crate::types::TokenLogprob>,
}

impl LogprobPlacer {
    fn new(format: crate::reasoning::ReasoningFormat, reasoning_open: bool) -> Self {
        Self {
            bytes: 0,
            chars: 0,
            splitter: crate::reasoning::ReasoningSplitter::new(format, reasoning_open),
            fed: 0,
            pending: Vec::new(),
        }
    }

    /// Place the token just appended to `response`, which left its first
    /// `stable` bytes as they were.  Appends the entries now placed to
    /// `placed`, in order: none while the splitter holds the token
    /// undecided, or those it held along with this one.
    fn place(
        &mut self,
        response: &str,
        stable: usize,
        mut entry: crate::types::TokenLogprob,
        placed: &mut Vec<crate::types::TokenLogprob>,
    ) {
        let start = floor_char_boundary(response, stable.min(response.len()));
        if start < self.bytes {
            // The token rewrote text an earlier token began.
            self.bytes = 0;
            self.chars = 0;
        }
        self.chars += response[self.bytes..start].chars().count();
        self.bytes = start;
        entry.start = start;
        entry.offset = self.chars;
        // After a rewrite the splitter is fed the new text again; the stale
        // text it saw (a replacement character) cannot be part of a tag.
        self.fed = self.fed.min(start);
        let undecided = self.splitter.undecided();
        let Some(new) = response.get(self.fed..).filter(|new| !new.is_empty()) else {
            entry.answer = !self.splitter.in_reasoning();
            return self.settle(entry, undecided, false, placed);
        };
        self.fed = response.len();
        let out = self.splitter.push(new);
        entry.answer = !out.content.is_empty();
        // Answer text beyond what this token wrote is held text let out.
        let released = out.content.len() > new.len();
        self.settle(entry, undecided && out.is_empty(), released, placed)
    }

    /// Queue `entry` while it is `undecided`; otherwise place it after the
    /// held ones, which are answer when the splitter `released` their text.
    fn settle(
        &mut self,
        entry: crate::types::TokenLogprob,
        undecided: bool,
        released: bool,
        placed: &mut Vec<crate::types::TokenLogprob>,
    ) {
        if undecided {
            self.pending.push(entry);
            return;
        }
        placed.extend(self.pending.drain(..).map(|mut held| {
            held.answer = released;
            held
        }));
        placed.push(entry);
    }

    /// Decoding has ended: the held tokens are answer if the splitter's
    /// remaining text comes out as answer.
    fn finish(&mut self, placed: &mut Vec<crate::types::TokenLogprob>) {
        let answer = !self.splitter.finish().content.is_empty();
        placed.extend(self.pending.drain(..).map(|mut held| {
            held.answer = answer;
            held
        }));
    }
}

fn token_bytes(token: &str) -> Vec<u8> {
    if let Some(byte) = token
        .strip_prefix("<0x")
        .and_then(|t| t.strip_suffix('>'))
        .filter(|hex| hex.len() == 2)
        .and_then(|hex| u8::from_str_radix(hex, 16).ok())
    {
        return vec![byte];
    }
    if token.contains('\u{2581}') {
        return token.replace('\u{2581}', " ").into_bytes();
    }
    // GPT-2's byte-level alphabet: printable Latin-1 bytes stand for
    // themselves, and the rest are numbered from U+0100 in byte order.
    let printable = |b: u32| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    let byte_of = |c: char| -> Option<u8> {
        let c = c as u32;
        if printable(c) {
            return u8::try_from(c).ok();
        }
        let n = c.checked_sub(0x100)?;
        (0u32..=0xFF).filter(|&b| !printable(b)).nth(n as usize).map(|b| b as u8)
    };
    token
        .chars()
        .map(byte_of)
        .collect::<Option<Vec<u8>>>()
        .unwrap_or_else(|| token.as_bytes().to_vec())
}


// ─── Tensor helpers ───────────────────────────────────────────────────────────

/// Convert a `[1, vocab_size]` logits tensor to a flat `Vec<f32>`.
///
/// `ModelWeights::forward()` always returns shape `[batch, vocab_size]`
/// because it selects the last sequence position internally.
fn squeeze_batch_logits(logits: &Tensor) -> Result<Vec<f32>> {
    // Remove the batch dimension (index 0) to get [vocab_size].
    logits
        .squeeze(0)
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|e| JoshuaError::Inference(e.to_string()))
}

// ─── Sampling ────────────────────────────────────────────────────────────────

    /// Sampling buffers retained across decode steps to avoid allocating vocabulary-sized
    /// vectors and sort workspaces for every generated token.
    #[derive(Default)]
    struct SamplingWorkspace {
        adjusted: Vec<f32>,
        probs: Vec<f32>,
        indexed: Vec<(usize, f32)>,
        sorted_idx: Vec<usize>,
        /// Sorted copy of the penalty window, for occurrence counts.
        window: Vec<u32>,
        /// Min-heap of the `top_k + 1` largest (probability, id) pairs.
        heap: Vec<(f32, u32)>,
        /// Ids of the top-k survivors after a sparse fill, ascending.
        support: Vec<u32>,
        /// True when every entry in `probs` outside `support` is guaranteed `0.0`,
        /// so the next sparse fill clears only `support` instead of memsetting
        /// the entire vocabulary vector.
        probs_sparse_clean: bool,
        /// Scratch order for typical-p, XTC and Mirostat.
        order: Vec<usize>,
        /// The request's logit controls and stateful samplers (empty — and
        /// skipped — unless the request sets them).
        controls: LogitControls,
        /// Always take the dense path: the reference the sparse one must match.
        #[cfg(test)]
        force_dense_sampling: bool,
    }

    /// Logit adjustments and sampler state beyond the per-call options:
    /// biases and token restrictions resolved against the vocabulary, the
    /// step's banned tokens, and Mirostat's and DRY's running state.
    #[derive(Default)]
    struct LogitControls {
        /// `(token, bias)` added to the logits.
        bias: Vec<(u32, f32)>,
        /// Sorted ids that alone may be sampled.
        allowed: Option<Vec<u32>>,
        /// Ids masked for this step (EOS before `min_tokens`, bad words).
        ban: Vec<u32>,
        /// The request seed and the step's position, for XTC's draw.
        seed: u64,
        pos: u64,
        mirostat: Option<crate::sampling::Mirostat>,
        dry: Option<crate::sampling::Dry>,
    }

    impl LogitControls {
        /// Whether the logits are changed before the penalties.
        fn adjusts_logits(&self) -> bool {
            !self.bias.is_empty()
                || self.allowed.is_some()
                || !self.ban.is_empty()
                || self.dry.is_some()
        }

        /// Apply the allowed list, biases and bans (before any penalty, as
        /// llama.cpp's logit-bias sampler comes first).
        fn apply(&self, logits: &mut [f32]) {
            if let Some(allowed) = &self.allowed {
                for (id, l) in logits.iter_mut().enumerate() {
                    if allowed.binary_search(&(id as u32)).is_err() {
                        *l = f32::NEG_INFINITY;
                    }
                }
            }
            for &(id, bias) in &self.bias {
                if let Some(l) = logits.get_mut(id as usize) {
                    *l += bias;
                }
            }
            for &id in &self.ban {
                if let Some(l) = logits.get_mut(id as usize) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
    }

    /// The XTC draw's random stream (distinct from the sample's, stream 0).
    const XTC_STREAM: u64 = 0x58_54_43;

    enum SamplingKind {
        Greedy(u32),
        /// `probs` holds the normalized distribution.
        Probs,
        /// As `Probs`, and every non-zero entry's id is in `support`.
        Sparse,
        /// The request's own token controls masked every token.
        Exhausted,
    }

    /// The client error for [`SamplingKind::Exhausted`]: a request whose
    /// restrictions contradict each other (`allowed_token_ids` only naming
    /// an end-of-sequence token under `min_tokens`, say), not a backend
    /// failure.
    fn exhausted() -> JoshuaError {
        JoshuaError::InvalidRequest(
            "the request's token controls (allowed_token_ids, logit_bias, bad_words, \
             min_tokens, ignore_eos, response_format) leave no token to sample"
                .to_string(),
        )
    }

    impl SamplingWorkspace {
        /// Set the tokens banned for the next step: end-of-sequence tokens
        /// under `ignore_eos` or before `min_tokens`, stop tokens before
        /// `min_tokens`, and the last token of every bad word whose other
        /// tokens were just generated.
        fn set_bans(
            &mut self,
            opts: &GenerationOptions,
            eos: &[u32],
            generated: &[u32],
            bad_words: &[Vec<u32>],
        ) {
            let ban = &mut self.controls.ban;
            ban.clear();
            let short = (generated.len() as u32) < opts.min_tokens;
            if opts.ignore_eos || short {
                ban.extend_from_slice(eos);
            }
            if short {
                ban.extend_from_slice(&opts.stop_token_ids);
            }
            for word in bad_words {
                let (last, head) = word.split_last().expect("bad words are non-empty");
                if generated.ends_with(head) {
                    ban.push(*last);
                }
            }
        }

        /// Record an emitted token in the stateful samplers' history.
        fn accept(&mut self, token: u32) {
            if let Some(dry) = &mut self.controls.dry {
                dry.accept(token);
            }
        }

        /// Draw the token at absolute position `pos` from `seed`.
        fn sample_at(
            &mut self,
            logits: &[f32],
            opts: &GenerationOptions,
            recent_tokens: &[u32],
            mask: Option<&SimpleVob>,
            seed: u64,
            pos: u64,
        ) -> Result<u32> {
            check_finite_logits(logits, pos)?;
            self.controls.seed = seed;
            self.controls.pos = pos;
            match self.fill(logits, opts, recent_tokens, mask) {
                SamplingKind::Greedy(token) => Ok(token),
                SamplingKind::Probs => {
                    let token = TokenDistRef::Probs(&self.probs).sample_at(seed, pos)?;
                    if let Some(m) = &mut self.controls.mirostat {
                        m.update(self.probs[token as usize]);
                    }
                    Ok(token)
                }
                SamplingKind::Sparse => {
                    crate::speculative::sample_support_at(&self.probs, &self.support, seed, pos)
                }
                SamplingKind::Exhausted => Err(exhausted()),
            }
        }

        fn distribution(
            &mut self,
            logits: &[f32],
            opts: &GenerationOptions,
            recent_tokens: &[u32],
            mask: Option<&SimpleVob>,
            pos: u64,
        ) -> Result<TokenDistRef<'_>> {
            check_finite_logits(logits, pos)?;
            self.controls.pos = pos;
            Ok(match self.fill(logits, opts, recent_tokens, mask) {
                SamplingKind::Greedy(token) => TokenDistRef::Greedy(token),
                SamplingKind::Probs | SamplingKind::Sparse => TokenDistRef::Probs(&self.probs),
                SamplingKind::Exhausted => return Err(exhausted()),
            })
        }

        fn fill(
            &mut self,
            logits: &[f32],
            opts: &GenerationOptions,
            recent_tokens: &[u32],
            mask: Option<&SimpleVob>,
        ) -> SamplingKind {
            if logits.is_empty() {
                return SamplingKind::Greedy(0);
            }
            // ── Repetition penalty ────────────────────────────────────────────────────
            // For tokens present in the recent window, divide positive logits and
            // multiply negative logits by `repetition_penalty` (> 1.0 discourages
            // repetition; 1.0 is a no-op).  Applied before temperature so the penalty
            // is independent of the temperature scale.
            // NOTE: at temperature 0 the penalty is skipped entirely (pure greedy),
            // unless JOSHUA_LEGACY_REPPEN is set — matching the semantics of every
            // other sampler where a "temperature" of 0 means "take the argmax of the
            // raw logits".
            let reppen =
                if opts.temperature <= 0.0 && !legacy_reppen() {
                    1.0
                } else {
                    opts.repetition_penalty
                };
            // OpenAI presence/frequency penalties over the same window,
            // applied after the multiplicative penalty (llama.cpp's order).
            // They default to 0 and are honoured at every temperature.
            let (presence, frequency) = (opts.presence_penalty, opts.frequency_penalty);
            let additive = presence != 0.0 || frequency != 0.0;
            // Logit biases, token restrictions, bans and DRY (all off by
            // default) adjust the logits too.
            let controls = self.controls.adjusts_logits();
            let logits = if controls || ((reppen != 1.0 || additive) && !recent_tokens.is_empty()) {
                self.adjusted.clear();
                self.adjusted.extend_from_slice(logits);
                let v = &mut self.adjusted;
                self.controls.apply(v);
                // Only the controls can mask every token (the model's logits
                // are finite); sampling nothing is the request's error.
                if controls
                    && !v.iter().enumerate().any(|(i, &l)| {
                        l > f32::NEG_INFINITY && mask.is_none_or(|m| m.is_allowed(i as u32))
                    })
                {
                    return SamplingKind::Exhausted;
                }
                if reppen != 1.0 {
                    for &token in recent_tokens {
                        if let Some(l) = v.get_mut(token as usize) {
                            if *l > 0.0 {
                                *l /= reppen;
                            } else {
                                *l *= reppen;
                            }
                        }
                    }
                }
                if additive {
                    // Count occurrences: sort a copy of the (≤ 64-token)
                    // window and penalise each distinct token once.
                    let window = &mut self.window;
                    window.clear();
                    window.extend_from_slice(recent_tokens);
                    window.sort_unstable();
                    for run in window.chunk_by(|a, b| a == b) {
                        if let Some(l) = v.get_mut(run[0] as usize) {
                            *l -= presence + frequency * run.len() as f32;
                        }
                    }
                }
                if let Some(dry) = &mut self.controls.dry {
                    dry.apply(v);
                }
                v.as_slice()
            } else {
                logits
            };

            // ── Greedy ────────────────────────────────────────────────────────────────
            if opts.temperature <= 0.0 {
                return SamplingKind::Greedy(argmax_allowed(logits, mask));
            }

            // ── Temperature scaling ───────────────────────────────────────────────────
            let inv_temp = 1.0_f32 / opts.temperature;
            // Subtract the largest legal logit for numerical stability before
            // exp.  The vocabulary-wide maximum is wrong under a grammar mask:
            // one dominant forbidden token would push every permitted logit
            // far below zero, their exponentials would underflow to zero, and
            // a sampled request would silently fall back to greedy decoding.
            let max_logit = match mask {
                Some(mask) => logits
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask.is_allowed(*i as u32))
                    .map(|(_, &l)| l)
                    .fold(f32::NEG_INFINITY, f32::max),
                None => logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            };

            // The llama.cpp samplers beyond top-k/min-p/top-p work on the
            // dense vector.
            let xtc = opts.xtc_probability > 0.0 && opts.xtc_threshold <= 0.5;
            let extra = opts.typical_p < 1.0 || opts.top_n_sigma > 0.0 || xtc || opts.mirostat != 0;

            // Unmasked top-k leaves at most k non-zero entries.  Find them in
            // the exponential pass and filter only them; anything the sparse
            // path cannot reproduce exactly falls through to the dense one.
            let k = opts.top_k as usize;
            let sparse = mask.is_none() && !extra && k > 0 && k < logits.len() && k <= SPARSE_TOP_K_MAX;
            #[cfg(test)]
            let sparse = sparse && !self.force_dense_sampling;
            if sparse
                && fill_top_k(
                    TopKBuffers {
                        heap: &mut self.heap,
                        support: &mut self.support,
                        probs: &mut self.probs,
                        probs_sparse_clean: &mut self.probs_sparse_clean,
                        sorted_idx: &mut self.sorted_idx,
                    },
                    logits,
                    max_logit,
                    inv_temp,
                    k,
                    opts,
                )
            {
                return SamplingKind::Sparse;
            }

            self.probs_sparse_clean = false;
            let probs = &mut self.probs;
            probs.clear();
            probs.extend(logits.iter().map(|&l| ((l - max_logit) * inv_temp).exp()));

            // ── Grammar mask ──────────────────────────────────────────────────────────
            // Applied before top-k/min-p/top-p so those filters only ever
            // consider legal tokens (and never re-normalize an illegal one
            // back into the distribution).
            if let Some(mask) = mask {
                for (i, p) in probs.iter_mut().enumerate() {
                    if !mask.is_allowed(i as u32) {
                        *p = 0.0;
                    }
                }
            }

            if let Some(mirostat) = self.controls.mirostat.as_ref().filter(|_| opts.mirostat != 0) {
                // ── Mirostat ──────────────────────────────────────────────────────────
                // Replaces the truncation samplers (llama.cpp's chain is just
                // temperature then Mirostat).
                mirostat.truncate(probs, &mut self.order);
            } else {
                // ── Top-n-sigma ───────────────────────────────────────────────────────
                if opts.top_n_sigma > 0.0 {
                    crate::sampling::top_n_sigma(
                        logits,
                        |i| mask.is_none_or(|m| m.is_allowed(i as u32)),
                        probs,
                        opts.top_n_sigma,
                    );
                }

                // ── Top-k ─────────────────────────────────────────────────────────────
                retain_top_k(probs, opts.top_k as usize, &mut self.indexed);

                // ── Typical-p ─────────────────────────────────────────────────────────
                if opts.typical_p < 1.0 {
                    crate::sampling::typical(probs, opts.typical_p, &mut self.order);
                }

                // ── Min-p ─────────────────────────────────────────────────────────────
                if opts.min_p > 0.0 {
                    let max_p = probs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let threshold = max_p * opts.min_p;
                    for p in probs.iter_mut() {
                        if *p < threshold {
                            *p = 0.0;
                        }
                    }
                }

                // ── Top-p (nucleus) ───────────────────────────────────────────────────
                if opts.top_p < 1.0 && opts.top_p > 0.0 {
                    let sum: f32 = probs.iter().sum();
                    if sum > 0.0 {
                        // Top-k/min-p already zeroed the tail.  Sort only the
                        // survivors: with the default top-k this is a few dozen
                        // entries instead of the whole vocabulary.
                        let sorted_idx = &mut self.sorted_idx;
                        sorted_idx.clear();
                        sorted_idx.extend((0..probs.len()).filter(|&i| probs[i] > 0.0));
                        cut_nucleus(probs, sorted_idx, sum, opts.top_p);
                    }
                }

                // ── XTC ───────────────────────────────────────────────────────────────
                if xtc {
                    let u = crate::speculative::splitmix_uniform(
                        self.controls.seed,
                        self.controls.pos,
                        XTC_STREAM,
                    );
                    crate::sampling::xtc(
                        probs,
                        opts.xtc_probability,
                        opts.xtc_threshold,
                        u,
                        &mut self.order,
                    );
                }
            }

            // ── Normalise & sample ────────────────────────────────────────────────────
            let total: f32 = probs.iter().sum();
            if total <= 0.0 {
                // Fallback: greedy from original (penalty-adjusted) logits.
                return SamplingKind::Greedy(argmax_allowed(logits, mask));
            }

            for p in probs.iter_mut() {
                *p /= total;
            }
            SamplingKind::Probs
        }
    }

/// The largest top-k [`fill_top_k`] handles.  Its heap and sorts grow with k
/// while the dense selection does not; at a 152k vocabulary the sparse path
/// is about 3x faster at k = 40, 2x at 1000 and slower past about 3000.
const SPARSE_TOP_K_MAX: usize = 1024;

/// The [`SamplingWorkspace`] buffers [`fill_top_k`] writes.  They travel
/// apart from the workspace because the logits may borrow its penalty buffer.
struct TopKBuffers<'a> {
    heap: &'a mut Vec<(f32, u32)>,
    support: &'a mut Vec<u32>,
    probs: &'a mut Vec<f32>,
    probs_sparse_clean: &'a mut bool,
    sorted_idx: &'a mut Vec<usize>,
}

/// Shared min-p, top-p (nucleus), and normalization pass for ascending-ID
/// top-k survivor entries. Using accessors keeps both the zero-alloc host
/// `probs`/`support` path and the compact GPU `(u32, f32)` pair path on the
/// exact same IEEE-754 operation order.
#[allow(clippy::too_many_arguments)]
fn filter_top_k_entries<T: ?Sized>(
    data: &mut T,
    len: usize,
    get: impl Fn(&T, usize) -> f32,
    set: impl Fn(&mut T, usize, f32),
    max_p: f32,
    min_p: f32,
    top_p: f32,
    sorted_idx: &mut Vec<usize>,
) -> bool {
    if min_p > 0.0 {
        let threshold = max_p * min_p;
        for pos in 0..len {
            let p = get(data, pos);
            if p < threshold {
                set(data, pos, 0.0);
            }
        }
    }

    if top_p < 1.0 && top_p > 0.0 {
        let mut sum = 0.0_f32;
        for pos in 0..len {
            sum += get(data, pos);
        }
        if sum > 0.0 {
            sorted_idx.clear();
            for pos in 0..len {
                if get(data, pos) > 0.0 {
                    sorted_idx.push(pos);
                }
            }
            sorted_idx.sort_unstable_by(|&a, &b| {
                get(data, b)
                    .partial_cmp(&get(data, a))
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            let mut cumsum = 0.0_f32;
            let mut cut_from = sorted_idx.len();
            for (rank, &pos) in sorted_idx.iter().enumerate() {
                cumsum += get(data, pos) / sum;
                if cumsum > top_p {
                    cut_from = rank + 1;
                    break;
                }
            }
            for &pos in sorted_idx.iter().skip(cut_from) {
                set(data, pos, 0.0);
            }
        }
    }

    let mut total = 0.0_f32;
    for pos in 0..len {
        total += get(data, pos);
    }
    if total <= 0.0 {
        return false;
    }
    for pos in 0..len {
        let p = get(data, pos);
        set(data, pos, p / total);
    }
    true
}

/// Apply the exact `SamplingWorkspace::fill` penalties, temperature softmax,
/// tie check, min-p, top-p, and normalization to the `spec.fetch_m` largest raw
/// logits returned by the GPU radix top-k kernel.
///
/// Returns `None` when the CPU dense path must decide (non-finite max/exp,
/// tie at the `k`/`k+1` cut, or empty surviving distribution).
fn finalize_gpu_top_k_candidates(
    candidates: &mut [(f32, u32)],
    spec: &crate::batch_decode::GpuTopKSpec,
) -> Option<Vec<(u32, f32)>> {
    let k = spec.k;
    if k == 0 || candidates.len() <= k {
        return None;
    }
    let inv_temp = 1.0_f32 / spec.temperature;
    if !inv_temp.is_finite() || inv_temp <= 0.0 {
        return None;
    }

    let reppen = spec.repetition_penalty;
    let presence = spec.presence_penalty;
    let frequency = spec.frequency_penalty;
    let additive = presence != 0.0 || frequency != 0.0;
    if (reppen != 1.0 || additive) && !spec.recent_tokens.is_empty() {
        if reppen != 1.0 {
            for &tok in &spec.recent_tokens {
                for entry in candidates.iter_mut() {
                    if entry.1 == tok {
                        if entry.0 > 0.0 {
                            entry.0 /= reppen;
                        } else {
                            entry.0 *= reppen;
                        }
                        break;
                    }
                }
            }
        }
        if additive {
            let mut window = spec.recent_tokens.clone();
            window.sort_unstable();
            for run in window.chunk_by(|a, b| a == b) {
                let tok = run[0];
                let penalty = presence + frequency * run.len() as f32;
                for entry in candidates.iter_mut() {
                    if entry.1 == tok {
                        entry.0 -= penalty;
                        break;
                    }
                }
            }
        }
    }

    let max_logit = candidates
        .iter()
        .map(|&(l, _)| l)
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() {
        return None;
    }
    for entry in candidates.iter_mut() {
        let p = ((entry.0 - max_logit) * inv_temp).exp();
        if !p.is_finite() {
            return None;
        }
        entry.0 = p;
    }
    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    if candidates[k - 1].0 == candidates[k].0 {
        return None;
    }
    let max_p = candidates[0].0;
    let mut pairs: Vec<(u32, f32)> = candidates[..k]
        .iter()
        .map(|&(p, id)| (id, p))
        .collect();
    pairs.sort_unstable_by_key(|&(id, _)| id);
    let mut sorted_idx = Vec::with_capacity(k);
    if !filter_top_k_entries(
        pairs.as_mut_slice(),
        k,
        |ps, i| ps[i].1,
        |ps, i, v| ps[i].1 = v,
        max_p,
        spec.min_p,
        spec.top_p,
        &mut sorted_idx,
    ) {
        return None;
    }
    Some(pairs)
}

/// The unmasked top-k path of [`SamplingWorkspace::fill`] without a
/// vocabulary-wide `exp()` pass or per-token full-vocab zero-fill.
///
/// For `inv_temp > 0`, `exp((l - max_logit) * inv_temp)` is monotonically
/// non-decreasing in raw logit `l`, so the top `k + 1` raw logits contain the
/// top `k + 1` probabilities. Only those `k + 1` winners are exponentiated.
/// When `probs_sparse_clean` is set and `probs.len() == logits.len()`, only the
/// previous `support` indices are cleared before writing the new `k` entries.
///
/// Returns `false`, leaving `probs` consistent with `probs_sparse_clean`,
/// when the dense path must decide instead: non-finite logits/scales, a tie at
/// the cut, or nothing left after the filters.
fn fill_top_k(
    bufs: TopKBuffers<'_>,
    logits: &[f32],
    max_logit: f32,
    inv_temp: f32,
    k: usize,
    opts: &GenerationOptions,
) -> bool {
    let TopKBuffers {
        heap,
        support,
        probs,
        probs_sparse_clean,
        sorted_idx,
    } = bufs;
    if !max_logit.is_finite() || !inv_temp.is_finite() || inv_temp <= 0.0 {
        return false;
    }
    let mut entries = logits.iter().enumerate().map(|(i, &l)| (l, i as u32));
    // `k < logits.len()`, so the heap fills to `k + 1` entries.
    heap.clear();
    heap.extend(entries.by_ref().take(k + 1));
    if heap.iter().any(|&(l, _)| l.is_nan() || l == f32::INFINITY) {
        return false;
    }
    for root in (0..heap.len() / 2).rev() {
        sift_down(heap, root);
    }
    for (l, i) in entries {
        if l.is_nan() || l == f32::INFINITY {
            return false;
        }
        if l > heap[0].0 {
            heap[0] = (l, i);
            sift_down(heap, 0);
        }
    }
    // Exponentiate only the k + 1 winning logits.
    for entry in heap.iter_mut() {
        let p = ((entry.0 - max_logit) * inv_temp).exp();
        if !p.is_finite() {
            return false;
        }
        entry.0 = p;
    }
    // Largest first; heap[k] is the largest probability the dense path drops.
    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    if heap[k - 1].0 == heap[k].0 {
        return false;
    }
    if *probs_sparse_clean && probs.len() == logits.len() {
        for &i in support.iter() {
            probs[i as usize] = 0.0;
        }
    } else {
        probs.clear();
        probs.resize(logits.len(), 0.0);
        *probs_sparse_clean = true;
    }
    support.clear();
    for &(p, i) in &heap[..k] {
        probs[i as usize] = p;
        support.push(i);
    }
    support.sort_unstable();

    let max_p = heap[0].0;
    filter_top_k_entries(
        probs.as_mut_slice(),
        support.len(),
        |ps, pos| ps[support[pos] as usize],
        |ps, pos, v| ps[support[pos] as usize] = v,
        max_p,
        opts.min_p,
        opts.top_p,
        sorted_idx,
    )
}

/// Restore the min-heap order (by probability) below `root`.
fn sift_down(heap: &mut [(f32, u32)], mut root: usize) {
    loop {
        let left = 2 * root + 1;
        if left >= heap.len() {
            return;
        }
        let right = left + 1;
        let child = if right < heap.len() && heap[right].0 < heap[left].0 {
            right
        } else {
            left
        };
        if heap[child].0 >= heap[root].0 {
            return;
        }
        heap.swap(child, root);
        root = child;
    }
}

/// Top-p: order the positive entries listed in `sorted_idx` by descending
/// probability and zero all of them after the shortest prefix whose share
/// of `sum` exceeds `top_p`.  Token id breaks equal-probability ties so the
/// cut is stable.
fn cut_nucleus(probs: &mut [f32], sorted_idx: &mut [usize], sum: f32, top_p: f32) {
    sorted_idx.sort_unstable_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let mut cumsum = 0.0_f32;
    let mut cut_from = sorted_idx.len();
    for (rank, &idx) in sorted_idx.iter().enumerate() {
        cumsum += probs[idx] / sum;
        if cumsum > top_p {
            cut_from = rank + 1;
            break;
        }
    }
    for &idx in sorted_idx.iter().skip(cut_from) {
        probs[idx] = 0.0;
    }
}

/// Reject non-finite logits before sampling at position `pos`.
fn check_finite_logits(logits: &[f32], pos: u64) -> Result<()> {
    match logits.iter().position(|logit| !logit.is_finite()) {
        Some(id) => Err(JoshuaError::Inference(format!(
            "non-finite logits at position {pos}, first at id {id}"
        ))),
        None => Ok(()),
    }
}

/// Keep the top-k probabilities without fully ordering the vocabulary.
/// A tied cutoff uses the original sort and input order to preserve its
/// exact choice of token IDs. Non-finite inputs also keep the old behavior.
fn retain_top_k(probs: &mut [f32], k: usize, indexed: &mut Vec<(usize, f32)>) {
    if k == 0 || k >= probs.len() {
        return;
    }
    indexed.clear();
    indexed.extend(probs.iter().copied().enumerate());
    let compare = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
    };
    let needs_sort = if probs.iter().all(|p| p.is_finite()) {
        let (kept, boundary, _) = indexed.select_nth_unstable_by(k, compare);
        let tied = kept.iter().any(|(_, p)| *p == boundary.1);
        if tied {
            // Selection permutes the entries. Restore the original order
            // before the fallback: unstable sorting uses it to break ties.
            indexed.clear();
            indexed.extend(probs.iter().copied().enumerate());
        }
        tied
    } else {
        true
    };
    if needs_sort {
        indexed.sort_unstable_by(compare);
    }
    for &(idx, _) in indexed.iter().skip(k) {
        probs[idx] = 0.0;
    }
}

/// Index of the largest logit (0 for an empty vector).
/// `argmax`, restricted to the grammar-legal tokens when a mask is active.
fn argmax_allowed(logits: &[f32], mask: Option<&SimpleVob>) -> u32 {
    let Some(mask) = mask else {
        return argmax(logits);
    };
    let mut best: Option<(usize, f32)> = None;
    for (i, &logit) in logits.iter().enumerate() {
        if !mask.is_allowed(i as u32) {
            continue;
        }
        if best.is_none_or(|(_, b)| logit > b) {
            best = Some((i, logit));
        }
    }
    best.map(|(i, _)| i as u32).unwrap_or_else(|| argmax(logits))
}

fn can_gpu_argmax(
    options: &GenerationOptions,
    controls: &LogitControls,
    constraint_active: bool,
    bad_words_empty: bool,
) -> bool {
    options.temperature <= 0.0
        && !legacy_reppen()
        && options.presence_penalty == 0.0
        && options.frequency_penalty == 0.0
        && !options.ignore_eos
        && options.min_tokens == 0
        && options.logprobs.is_none()
        && !constraint_active
        && bad_words_empty
        && !controls.adjusts_logits()
        && !debug_tokens()
}

/// Largest `top_k` handled by the on-device GPU radix top-k fast path.
const GPU_TOP_K_MAX: usize = 128;

fn can_gpu_topk_base(
    options: &GenerationOptions,
    controls: &LogitControls,
    constraint_active: bool,
    bad_words_empty: bool,
) -> bool {
    let temp = options.temperature;
    let inv_temp = 1.0_f32 / temp;
    let k = options.top_k;
    let xtc = options.xtc_probability > 0.0 && options.xtc_threshold <= 0.5;
    let extra = options.typical_p < 1.0 || options.top_n_sigma > 0.0 || xtc || options.mirostat != 0;
    temp > 0.0
        && inv_temp.is_finite()
        && inv_temp > 0.0
        && k > 0
        && (k as usize) <= GPU_TOP_K_MAX
        && !extra
        && options.repetition_penalty.is_finite()
        && options.repetition_penalty >= 1.0
        && options.presence_penalty.is_finite()
        && options.presence_penalty >= 0.0
        && options.frequency_penalty.is_finite()
        && options.frequency_penalty >= 0.0
        && !options.ignore_eos
        && options.min_tokens == 0
        && options.logprobs.is_none()
        && !constraint_active
        && bad_words_empty
        && !controls.adjusts_logits()
        && !debug_tokens()
}

fn build_gpu_topk_spec(
    options: &GenerationOptions,
    recent_tokens: &[u32],
) -> Option<crate::batch_decode::GpuTopKSpec> {
    let k = options.top_k as usize;
    let penalties_active = (options.repetition_penalty != 1.0
        || options.presence_penalty != 0.0
        || options.frequency_penalty != 0.0)
        && !recent_tokens.is_empty();
    let (fetch_m, recent_copy) = if penalties_active {
        let mut distinct = recent_tokens.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        let m = k.checked_add(1)?.checked_add(distinct.len())?;
        if m > crate::gpu_argmax::GPU_TOPK_MAX_M {
            return None;
        }
        (m, recent_tokens.to_vec())
    } else {
        let m = k.checked_add(1)?;
        if m > crate::gpu_argmax::GPU_TOPK_MAX_M {
            return None;
        }
        (m, Vec::new())
    };
    Some(crate::batch_decode::GpuTopKSpec {
        k,
        temperature: options.temperature,
        min_p: options.min_p,
        top_p: options.top_p,
        repetition_penalty: options.repetition_penalty,
        presence_penalty: options.presence_penalty,
        frequency_penalty: options.frequency_penalty,
        recent_tokens: recent_copy,
        fetch_m,
    })
}

pub(crate) fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perplexity_window_transition_uses_fresh_first_window_and_reload_when_needed() {
        assert_eq!(ppl_window_action(true, false), PplWindowAction::UseFresh);
        assert_eq!(ppl_window_action(true, true), PplWindowAction::UseFresh);
        assert_eq!(ppl_window_action(false, true), PplWindowAction::Reset);
        assert_eq!(ppl_window_action(false, false), PplWindowAction::Reload);
    }

    #[test]
    fn prompt_scope_wraps_only_prefill_not_decode() {
        // Verification probes and mode checks wrap their prefill loops with
        // `with_prompt_scope`; decode steps run after it returns and must stay
        // cache-aware/device-dispatched like any other decode.
        let prefill_is_prompt =
            with_prompt_scope(|| Ok(crate::moe::prompt_pass(1, false))).unwrap();
        assert!(prefill_is_prompt, "prefill must be inside the prompt scope");
        assert!(
            !crate::moe::prompt_pass(1, false),
            "single-token decode must run outside the prompt scope"
        );
        assert!(
            !crate::moe::prompt_pass(4, true),
            "verification decode must run outside the prompt scope"
        );
    }

    #[test]
    fn non_finite_logits_are_an_error_not_last_token() {
        let mask = SimpleVob::from_slice(&[false, true, true]);
        let mut workspace = SamplingWorkspace::default();
        for temperature in [0.0, 0.8] {
            let options = GenerationOptions { temperature, ..Default::default() };
            for logits in [
                [f32::NAN; 3],
                [0.0, f32::NAN, 1.0],
                [0.0, 1.0, f32::NAN],
                [f32::INFINITY, 0.0, 1.0],
                [0.0, f32::NEG_INFINITY, 1.0],
            ] {
                let id = logits.iter().position(|value| !value.is_finite()).unwrap();
                for mask in [None, Some(&mask)] {
                    let error = workspace.sample_at(&logits, &options, &[], mask, 7, 42).unwrap_err();
                    assert!(matches!(error, JoshuaError::Inference(_)));
                    assert_eq!(error.to_string(), format!("Inference failed: non-finite logits at position 42, first at id {id}"));
                    assert!(workspace.distribution(&logits, &options, &[], mask, 42).is_err());
                }
            }
            assert!(workspace.sample_at(&[0.0, 3.0, 1.0], &options, &[], None, 7, 43).is_ok());
        }
        assert_eq!(argmax(&[1.0, 3.0, 3.0]), 2);
    }

    #[test]
    fn can_gpu_argmax_checks_every_guard() {
        let base_opts = GenerationOptions {
            temperature: 0.0,
            ..Default::default()
        };
        let base_ctrl = LogitControls::default();
        assert!(can_gpu_argmax(&base_opts, &base_ctrl, false, true));

        // Non-greedy temperature (including NaN).
        assert!(!can_gpu_argmax(
            &GenerationOptions { temperature: 0.7, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_argmax(
            &GenerationOptions { temperature: f32::NAN, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));

        // Additive penalties (including NaN).
        assert!(!can_gpu_argmax(
            &GenerationOptions { presence_penalty: 0.1, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_argmax(
            &GenerationOptions { frequency_penalty: 0.1, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_argmax(
            &GenerationOptions { presence_penalty: f32::NAN, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));

        // Dynamic bans, min_tokens, ignore_eos, bad_words, logprobs, grammar mask.
        assert!(!can_gpu_argmax(
            &GenerationOptions { ignore_eos: true, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_argmax(
            &GenerationOptions { min_tokens: 1, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_argmax(
            &GenerationOptions { logprobs: Some(5), ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_argmax(&base_opts, &base_ctrl, true, true));
        assert!(!can_gpu_argmax(&base_opts, &base_ctrl, false, false));

        // LogitControls fields.
        let mut with_bias = LogitControls::default();
        with_bias.bias.push((1, 0.5));
        assert!(!can_gpu_argmax(&base_opts, &with_bias, false, true));

        let mut with_allowed = LogitControls::default();
        with_allowed.allowed = Some(vec![1, 2]);
        assert!(!can_gpu_argmax(&base_opts, &with_allowed, false, true));

        let mut with_ban = LogitControls::default();
        with_ban.ban.push(3);
        assert!(!can_gpu_argmax(&base_opts, &with_ban, false, true));

        let dry_opts = crate::sampling::DryOptions {
            multiplier: 0.8,
            ..Default::default()
        };
        let mut with_dry = LogitControls::default();
        with_dry.dry = Some(crate::sampling::Dry::new(&dry_opts, 64, &[], &|_| Vec::new()));
        assert!(!can_gpu_argmax(&base_opts, &with_dry, false, true));
    }

    #[test]
    fn can_gpu_topk_base_and_sampling_parity() {
        let base_opts = GenerationOptions {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.1,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ..Default::default()
        };
        let base_ctrl = LogitControls::default();
        assert!(can_gpu_topk_base(&base_opts, &base_ctrl, false, true));
        assert!(!can_gpu_topk_base(
            &GenerationOptions { temperature: 0.0, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_topk_base(
            &GenerationOptions { temperature: f32::INFINITY, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_topk_base(
            &GenerationOptions { top_k: 0, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_topk_base(
            &GenerationOptions { top_k: 129, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_topk_base(
            &GenerationOptions { repetition_penalty: 0.9, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_topk_base(
            &GenerationOptions { presence_penalty: -0.1, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_topk_base(
            &GenerationOptions { typical_p: 0.95, ..base_opts.clone() },
            &base_ctrl,
            false,
            true,
        ));
        assert!(!can_gpu_topk_base(&base_opts, &base_ctrl, true, true));
        assert!(!can_gpu_topk_base(&base_opts, &base_ctrl, false, false));

        // Exceeding GPU_TOPK_MAX_M with penalties returns None cleanly.
        let wide_opts = GenerationOptions {
            top_k: 128,
            repetition_penalty: 1.1,
            ..base_opts.clone()
        };
        let distinct_65: Vec<u32> = (0..65).collect();
        assert!(build_gpu_topk_spec(&wide_opts, &distinct_65).is_none());

        // End-to-end bit-identical sampling parity vs CPU SamplingWorkspace.
        let configs = [
            (
                GenerationOptions {
                    temperature: 1.0,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                    repetition_penalty: 1.0,
                    presence_penalty: 0.0,
                    frequency_penalty: 0.0,
                    ..Default::default()
                },
                vec![],
            ),
            (
                base_opts.clone(),
                (0u32..64).map(|i| (i * 7) % 45).collect::<Vec<_>>(),
            ),
            (
                GenerationOptions {
                    temperature: 0.85,
                    top_k: 32,
                    top_p: 0.92,
                    min_p: 0.02,
                    repetition_penalty: 1.15,
                    presence_penalty: 0.3,
                    frequency_penalty: 0.2,
                    ..Default::default()
                },
                (0u32..40).map(|i| (i * 3) % 25).collect::<Vec<_>>(),
            ),
        ];

        let vocab = 1024usize;
        let mut ws = SamplingWorkspace::default();
        for (cfg_idx, (opts, recent)) in configs.iter().enumerate() {
            let spec = build_gpu_topk_spec(opts, recent).expect("eligible spec");
            let mut rng: u64 = 0xD1B5_4A32_D192_ED03 ^ (cfg_idx as u64);
            let mut logits = Vec::with_capacity(vocab);
            for _ in 0..vocab {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
                logits.push((u - 0.5) * 20.0);
            }
            let mut cands: Vec<(f32, u32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &l)| (l, i as u32))
                .collect();
            cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            cands.truncate(spec.fetch_m);
            let pairs = finalize_gpu_top_k_candidates(&mut cands, &spec)
                .expect("non-tied finite test logits should succeed");
            for step in 0..500u64 {
                let seed = 42u64.wrapping_add(step * 13);
                let cpu_tok = ws.sample_at(&logits, opts, recent, None, seed, step).unwrap();
                let gpu_tok = crate::speculative::sample_pairs_at(&pairs, seed, step).unwrap();
                assert_eq!(
                    gpu_tok, cpu_tok,
                    "cfg={cfg_idx} step={step}: GPU top-k sample diverged from CPU"
                );
            }
        }

        // Boundary tie must return None so caller falls back to CPU verbatim.
        let mut tied_logits = vec![-1.0f32; 64];
        tied_logits[..25].fill(5.0);
        let tie_opts = GenerationOptions {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        let tie_spec = build_gpu_topk_spec(&tie_opts, &[]).unwrap();
        let mut tie_cands: Vec<(f32, u32)> = tied_logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (l, i as u32))
            .collect();
        tie_cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        tie_cands.truncate(tie_spec.fetch_m);
        assert!(finalize_gpu_top_k_candidates(&mut tie_cands, &tie_spec).is_none());
    }

    fn sorted_top_k(probs: &mut [f32], k: usize, indexed: &mut Vec<(usize, f32)>) {
        if k == 0 || k >= probs.len() {
            return;
        }
        indexed.clear();
        indexed.extend(probs.iter().copied().enumerate());
        indexed.sort_unstable_by(|(_, a), (_, b)| {
            b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
        });
        for &(i, _) in indexed.iter().skip(k) {
            probs[i] = 0.0;
        }
    }

    #[test]
    fn partial_top_k_matches_full_sort_including_tied_cutoffs() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(93);
        let mut fixtures = vec![
            vec![],
            vec![1.0],
            vec![0.0, -0.0, 0.0],
            vec![1.0, 0.5, 0.5, 0.5, 0.1],
            vec![f32::NAN, 1.0, 0.0],
            vec![f32::INFINITY, 1.0, f32::NEG_INFINITY],
        ];
        for len in [2, 7, 17, 64, 257] {
            fixtures.push((0..len).map(|_| rng.gen_range(0.0..1.0)).collect());
            fixtures.push((0..len).map(|_| rng.gen_range(0..4) as f32).collect());
            fixtures.push(vec![0.25; len]);
        }
        let mut selected = Vec::new();
        let mut sorted = Vec::new();
        for input in fixtures {
            for k in 0..=input.len() + 1 {
                let mut want = input.clone();
                let mut got = input.clone();
                sorted_top_k(&mut want, k, &mut sorted);
                retain_top_k(&mut got, k, &mut selected);
                assert_eq!(
                    got.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
                    "k={k} input={input:?}"
                );
            }
        }
    }

    #[test]
    #[ignore = "manual top-k benchmark; run release mode with --nocapture"]
    fn bench_top_k_selection() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        use std::{hint::black_box, time::Instant};
        let mut rng = StdRng::seed_from_u64(31);
        let input: Vec<f32> = (0..131_072).map(|_| rng.gen_range(0.0..1.0)).collect();
        let mut probs = input.clone();
        let mut indexed = Vec::new();
        let mut timings = [0.0; 2];
        for selection in [false, true] {
            for warmup in [true, false] {
                let repeats = if warmup { 2 } else { 100 };
                let start = Instant::now();
                for _ in 0..repeats {
                    probs.copy_from_slice(&input);
                    if selection {
                        retain_top_k(black_box(&mut probs), 40, &mut indexed);
                    } else {
                        sorted_top_k(black_box(&mut probs), 40, &mut indexed);
                    }
                    black_box(&probs);
                }
                if !warmup {
                    timings[selection as usize] = start.elapsed().as_secs_f64();
                }
            }
        }
        eprintln!(
            "top-k=40 vocab=131072: full sort {:.3}ms, selection {:.3}ms ({:.2}x)",
            timings[0] * 10.0,
            timings[1] * 10.0,
            timings[0] / timings[1]
        );
    }

    /// Former speculative path: one fresh workspace and an owned distribution
    /// per verified token. Kept here as a reference and benchmark baseline.
    fn fresh_distribution(
        logits: &[f32],
        opts: &GenerationOptions,
        recent: &[u32],
    ) -> crate::speculative::TokenDist {
        use crate::speculative::TokenDist;
        let mut workspace = SamplingWorkspace::default();
        match workspace.fill(logits, opts, recent, None) {
            SamplingKind::Greedy(t) => TokenDist::Greedy(t),
            SamplingKind::Probs | SamplingKind::Sparse => TokenDist::Probs(workspace.probs),
            SamplingKind::Exhausted => unreachable!("no token controls"),
        }
    }

    /// A token's draw depends only on `(seed, position)`, so verifying drafts
    /// at earlier positions cannot shift the token emitted later.  That is
    /// what makes `--speculative` output-preserving for a fixed seed.
    #[test]
    fn position_keyed_sampling_ignores_verification_history() {
        let logits: Vec<f32> = (0..128)
            .map(|i| ((i * 37) % 101) as f32 / 20.0)
            .collect();
        let opts = GenerationOptions {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.9,
            ..Default::default()
        };
        let recent = [3u32, 7];

        let mut ws = SamplingWorkspace::default();
        let plain: Vec<u32> = (0..8)
            .map(|pos| {
                ws.sample_at(&logits, &opts, &recent, None, 1234, pos)
                    .unwrap()
            })
            .collect();

        let mut ws = SamplingWorkspace::default();
        let mut with_verification = Vec::new();
        for pos in 0..8 {
            {
                let dist = ws.distribution(&logits, &opts, &recent, None, pos).unwrap();
                for draft in 0..3 {
                    let _ = dist.verify_at(draft, 1234, pos).unwrap();
                }
            }
            with_verification.push(
                ws.sample_at(&logits, &opts, &recent, None, 1234, pos)
                    .unwrap(),
            );
        }
        assert_eq!(plain, with_verification);
    }

    #[test]
    fn reused_distributions_match_fresh_after_size_and_option_changes() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut workspace = SamplingWorkspace::default();
        let mut rng = StdRng::seed_from_u64(42);
        for len in [257, 7, 1, 0, 19, 513, 7] {
            let logits: Vec<f32> = (0..len).map(|_| rng.gen_range(-4.0..4.0)).collect();
            for (temperature, top_k, top_p, min_p) in [
                (0.0, 0, 1.0, 0.0),
                (0.7, 5, 0.8, 0.05),
                (1.0, 0, 1.0, 0.0),
                (0.5, 0, 0.9, 0.2),
            ] {
                let opts = GenerationOptions {
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    repetition_penalty: 1.2,
                    ..Default::default()
                };
                let recent = [0, 3, 3, 999];
                let expected = fresh_distribution(&logits, &opts, &recent);
                let actual = workspace.distribution(&logits, &opts, &recent, None, 0).unwrap();
                match (actual, expected.as_ref()) {
                    (TokenDistRef::Greedy(a), TokenDistRef::Greedy(b)) => assert_eq!(a, b),
                    (TokenDistRef::Probs(a), TokenDistRef::Probs(b)) => assert_eq!(a, b),
                    _ => panic!("distribution kind changed"),
                }
                let mut a = StdRng::seed_from_u64(7);
                let mut b = a.clone();
                for draft in [0, 3, 999] {
                    assert_eq!(
                        actual.verify(draft, &mut a).unwrap(),
                        crate::speculative::verify_token(&expected, draft, &mut b).unwrap()
                    );
                }
                assert_eq!(
                    actual.sample(&mut a).unwrap(),
                    expected.sample(&mut b).unwrap()
                );
            }
        }
    }

    #[test]
    fn grammar_mask_filters_before_selection() {
        use crate::constraints::SimpleVob;

        let logits = [1.0_f32, 5.0, 3.0, 4.0];
        let opts = GenerationOptions {
            temperature: 0.0,
            ..Default::default()
        };
        // The raw argmax is token 1; the grammar allows 1 and 3, so greedy
        // must still agree with the raw argmax here.
        let mask = SimpleVob::from_slice(&[false, true, false, true]);
        let got = SamplingWorkspace::default()
            .sample_at(&logits, &opts, &[], Some(&mask), 0, 0)
            .unwrap();
        assert_eq!(got, 1);

        // Excluding token 1 leaves token 3, even though it is not the raw
        // argmax.
        let mask = SimpleVob::from_slice(&[false, false, false, true, false]);
        let got = SamplingWorkspace::default()
            .sample_at(&logits, &opts, &[], Some(&mask), 0, 0)
            .unwrap();
        assert_eq!(got, 3);

        // With probabilities, illegal tokens are zeroed before top-k/top-p.
        let opts = GenerationOptions {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..Default::default()
        };
        let mask = SimpleVob::from_slice(&[false, false, true, false]);
        let mut workspace = SamplingWorkspace::default();
        match workspace.distribution(&logits, &opts, &[], Some(&mask), 0).unwrap() {
            TokenDistRef::Probs(probs) => {
                assert_eq!(probs[2], 1.0);
                assert_eq!(probs[0], 0.0);
                assert_eq!(probs[1], 0.0);
                assert_eq!(probs[3], 0.0);
            }
            TokenDistRef::Greedy(_) => panic!("temperature 1 is not greedy"),
        }
    }

    #[test]
    fn a_dominant_forbidden_logit_does_not_starve_permitted_tokens() {
        use crate::constraints::SimpleVob;

        // Token 0 is a forbidden argmax far above the legal ones.  Scaling by
        // the vocabulary maximum would underflow 0.0 and 1.0 to zero, leaving
        // an empty distribution and a silent greedy fallback.
        let logits = [1000.0_f32, 0.0, 1.0];
        let mask = SimpleVob::from_slice(&[false, true, true]);
        let opts = GenerationOptions {
            temperature: 0.01,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..Default::default()
        };
        let mut workspace = SamplingWorkspace::default();
        match workspace.distribution(&logits, &opts, &[], Some(&mask), 0).unwrap() {
            TokenDistRef::Probs(probs) => {
                assert_eq!(probs[0], 0.0, "the forbidden token stays masked");
                assert!(probs[1] > 0.0, "a permitted token must survive: {probs:?}");
                assert_eq!(probs[2], 1.0, "the legal argmax is the mode");
            }
            TokenDistRef::Greedy(_) => panic!("a sampled request must not become greedy"),
        }
    }

    #[test]
    fn presence_and_frequency_penalties_shift_logits_per_occurrence() {
        let logits = [2.0_f32, 1.9, 1.0, -1.0];
        // Token 0 seen twice, token 3 once; token 1 never.
        let recent = [0, 3, 0];
        let greedy = |presence, frequency| {
            let opts = GenerationOptions {
                temperature: 0.0,
                presence_penalty: presence,
                frequency_penalty: frequency,
                ..Default::default()
            };
            match SamplingWorkspace::default().fill(&logits, &opts, &recent, None) {
                SamplingKind::Greedy(t) => t,
                SamplingKind::Probs | SamplingKind::Sparse | SamplingKind::Exhausted => {
                    panic!("temperature 0 is greedy")
                }
            }
        };
        assert_eq!(greedy(0.0, 0.0), 0, "no penalty: raw argmax");
        // Presence: 2.0 - 0.2 = 1.8 < 1.9.
        assert_eq!(greedy(0.2, 0.0), 1);
        // Frequency counts occurrences: 2.0 - 2 * 0.06 = 1.88 < 1.9, while
        // a single occurrence (2.0 - 0.06) would not flip it.
        assert_eq!(greedy(0.0, 0.06), 1);
        assert_eq!(greedy(0.0, 0.04), 0);
        // Negative penalties encourage repetition.
        assert_eq!(greedy(-1.0, 0.0), 0);

        // Exact adjusted values under sampling (reppen off).
        let opts = GenerationOptions {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            ..Default::default()
        };
        let mut ws = SamplingWorkspace::default();
        ws.fill(&logits, &opts, &recent, None);
        assert_eq!(
            ws.adjusted,
            vec![2.0 - 0.5 - 0.5, 1.9, 1.0, -1.0 - 0.5 - 0.25]
        );
    }

    #[test]
    fn zero_additive_penalties_leave_sampling_unchanged() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(5);
        let logits: Vec<f32> = (0..300).map(|_| rng.gen_range(-4.0..4.0)).collect();
        let recent = [1, 2, 2, 250];
        let base = GenerationOptions::default();
        let explicit = GenerationOptions {
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ..GenerationOptions::default()
        };
        let a = fresh_distribution(&logits, &base, &recent);
        let b = fresh_distribution(&logits, &explicit, &recent);
        match (a.as_ref(), b.as_ref()) {
            (TokenDistRef::Probs(a), TokenDistRef::Probs(b)) => assert_eq!(a, b),
            _ => panic!("expected sampled distributions"),
        }
    }

    /// A distribution's exact bit patterns.
    fn dist_bits(dist: TokenDistRef<'_>) -> (Option<u32>, Vec<u32>) {
        match dist {
            TokenDistRef::Greedy(t) => (Some(t), Vec::new()),
            TokenDistRef::Probs(p) => (None, p.iter().map(|x| x.to_bits()).collect()),
        }
    }

    /// The sparse top-k path must reproduce the dense filters bit for bit:
    /// the sampled token and every probability a verifier reads.
    #[test]
    fn sparse_top_k_matches_dense_sampling_bit_for_bit() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(0x5eed);
        // Both reused across sizes and options, as in a session.
        let mut sparse = SamplingWorkspace::default();
        let mut dense = SamplingWorkspace {
            force_dense_sampling: true,
            ..Default::default()
        };
        let (mut draws, mut sparse_draws) = (0, 0);
        for round in 0..600 {
            let vocab: i32 = [151_936, 1_000, 64, 50][round % 4];
            // Smooth, coarsely quantized (exact ties at the cut), one
            // dominant token, flat, and nearly flat logits.
            let shape = round % 5;
            let logits: Vec<f32> = (0..vocab)
                .map(|_| match shape {
                    0 => rng.gen_range(-12.0f32..18.0),
                    1 => (rng.gen_range(-8.0f32..8.0) * 2.0).round() / 2.0,
                    2 if rng.gen_bool(0.001) => 30.0,
                    2 => rng.gen_range(-40.0..0.0),
                    3 => 1.0,
                    _ => rng.gen_range(-1e-3f32..1e-3),
                })
                .collect();
            let top_k = [0, 1, 2, 5, 40, 41, 100, 1024, vocab - 1, vocab, -1][rng.gen_range(0..11)];
            let opts = GenerationOptions {
                // 1e-40 makes `1 / temperature` infinite: non-finite
                // probabilities.
                temperature: [0.05f32, 0.3, 0.7, 1.0, 1.7, 1e-30, 1e-40][rng.gen_range(0..7)],
                top_k,
                top_p: [1.0f32, 0.9, 0.5, 0.0, 0.999][rng.gen_range(0..5)],
                min_p: [0.0f32, 0.05, 0.5, 1.0, 2.0][rng.gen_range(0..5)],
                repetition_penalty: [1.0f32, 1.1, 1.3][rng.gen_range(0..3)],
                presence_penalty: [0.0f32, 0.5][rng.gen_range(0..2)],
                frequency_penalty: [0.0f32, 0.25][rng.gen_range(0..2)],
                ..Default::default()
            };
            let recent: Vec<u32> = (0..rng.gen_range(0..64))
                .map(|_| rng.gen_range(0..vocab as u32))
                .collect();
            for pos in 0..3 {
                let seed = rng.gen();
                let what = format!("round {round}, pos {pos}, {opts:?}");
                draws += 1;
                if let SamplingKind::Sparse = sparse.fill(&logits, &opts, &recent, None) {
                    sparse_draws += 1;
                }
                let token = |ws: &mut SamplingWorkspace| {
                    ws.sample_at(&logits, &opts, &recent, None, seed, pos)
                        .map_err(|e| e.to_string())
                };
                assert_eq!(token(&mut sparse), token(&mut dense), "{what}");
                let bits = |ws: &mut SamplingWorkspace| {
                    ws.distribution(&logits, &opts, &recent, None, pos)
                        .map(dist_bits)
                        .map_err(|e| e.to_string())
                };
                assert!(bits(&mut sparse) == bits(&mut dense), "{what}");
            }
        }
        assert!(
            sparse_draws > draws / 10,
            "only {sparse_draws} of {draws} draws took the sparse path"
        );
    }

    /// The sparse path leaves ties at the cut, non-finite probabilities and a
    /// distribution its filters empty to the dense one.
    #[test]
    fn sparse_top_k_defers_ties_non_finite_and_empty_results() {
        let opts = GenerationOptions {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        let mut ws = SamplingWorkspace::default();
        assert!(matches!(
            ws.fill(&[3.0, 1.0, 2.0, 1.5], &opts, &[], None),
            SamplingKind::Sparse
        ));
        assert_eq!(ws.support, [0, 2]);
        // The second and third largest are equal.
        assert!(matches!(
            ws.fill(&[3.0, 1.0, 2.0, 2.0], &opts, &[], None),
            SamplingKind::Probs
        ));
        // A NaN penalty makes one probability NaN after the heap is full.
        let nan = GenerationOptions {
            presence_penalty: f32::NAN,
            ..opts.clone()
        };
        let logits = [3.0, 1.0, 2.0, 1.5, 0.5, 0.25];
        assert!(!matches!(
            ws.fill(&logits, &nan, &[5], None),
            SamplingKind::Sparse
        ));
        // Min-p above 1 removes every survivor: greedy fallback.
        let opts = GenerationOptions { min_p: 2.0, ..opts };
        assert!(matches!(
            ws.fill(&[3.0, 1.0, 2.0, 1.5], &opts, &[], None),
            SamplingKind::Greedy(0)
        ));
    }

    #[test]
    fn sparse_top_k_raw_logit_reuse_transitions_and_special_floats() {
        let mut ws = SamplingWorkspace::default();
        let mut dense = SamplingWorkspace {
            force_dense_sampling: true,
            ..Default::default()
        };
        let opts = GenerationOptions {
            temperature: 0.7,
            top_k: 2,
            top_p: 0.95,
            min_p: 0.05,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        // Repeated Sparse -> Sparse calls must zero old support entries only
        // and leave all non-support entries strictly 0.0.
        let a = [10.0f32, 1.0, 9.0, 2.0, 3.0, 4.0];
        assert!(matches!(ws.fill(&a, &opts, &[], None), SamplingKind::Sparse));
        assert!(matches!(dense.fill(&a, &opts, &[], None), SamplingKind::Probs));
        assert_eq!(ws.probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   dense.probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        let b = [0.0f32, 1.0, 0.5, 11.0, 10.5, 2.0];
        assert!(matches!(ws.fill(&b, &opts, &[], None), SamplingKind::Sparse));
        assert!(matches!(dense.fill(&b, &opts, &[], None), SamplingKind::Probs));
        assert_eq!(ws.probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   dense.probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        assert_eq!(ws.probs[0], 0.0);
        assert_eq!(ws.probs[2], 0.0);

        // Dense -> Sparse transition must re-zero the whole vector cleanly.
        let dense_opts = GenerationOptions {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..opts.clone()
        };
        assert!(matches!(ws.fill(&a, &dense_opts, &[], None), SamplingKind::Probs));
        assert!(ws.probs[1] > 0.0);
        assert!(matches!(ws.fill(&b, &opts, &[], None), SamplingKind::Sparse));
        assert_eq!(ws.probs[1], 0.0);
        assert_eq!(ws.probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   dense.probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        // -inf masked logits stay valid on sparse path, while +inf/NaN defer.
        let neg_inf = [f32::NEG_INFINITY, 5.0, f32::NEG_INFINITY, 4.0, 1.0, f32::NEG_INFINITY];
        assert!(matches!(ws.fill(&neg_inf, &opts, &[], None), SamplingKind::Sparse));
        assert!(matches!(dense.fill(&neg_inf, &opts, &[], None), SamplingKind::Probs));
        assert_eq!(ws.probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   dense.probs.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        let pos_inf = [1.0f32, f32::INFINITY, 2.0, 3.0, 4.0, 5.0];
        assert!(!matches!(ws.fill(&pos_inf, &opts, &[], None), SamplingKind::Sparse));
        let nan = [1.0f32, 2.0, 3.0, 4.0, 5.0, f32::NAN];
        assert!(!matches!(ws.fill(&nan, &opts, &[], None), SamplingKind::Sparse));
    }

    /// Sampled tokens and survivor counts recorded from the sampler before
    /// the sparse path (f5309e4), when the top-p cut and the draw were still
    /// inline.  The parity test above checks the sparse path against the
    /// dense one, but both now share `cut_nucleus` and `sample_entries`, so a
    /// change to either would move both sides together; this pins them to
    /// the old results.  It records tokens and counts rather than
    /// probability bits, whose last place can differ between platforms'
    /// `exp`.
    #[test]
    fn sampling_matches_tokens_recorded_before_the_sparse_path() {
        // SplitMix64 rather than `rand`, so the logits cannot change with a
        // dependency update.  Each value is a 24-bit fraction, exact in f32.
        let mut state = 0x5eed_u64;
        let mut unit = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
        };
        // About 60 head tokens in [5, 20) above a [-10, 5) tail, so each
        // filter cuts at a different place.
        let logits: Vec<f32> = (0..151_936)
            .map(|_| {
                let head = unit() < 0.0004;
                let u = unit();
                if head {
                    5.0 + 15.0 * u
                } else {
                    -10.0 + 15.0 * u
                }
            })
            .collect();
        // Every fourth and every sixth head token, so every twelfth twice.
        let head: Vec<u32> = (0..logits.len() as u32)
            .filter(|&i| logits[i as usize] >= 5.0)
            .collect();
        let recent: Vec<u32> = head
            .iter()
            .step_by(4)
            .chain(head.iter().step_by(6))
            .copied()
            .collect();
        // (temperature, top_k, top_p, min_p, repetition, presence, frequency)
        let cases = [
            // Sparse: the defaults, top-k alone, k = 1, k up to the cap, and
            // the penalties.
            (0.7, 40, 0.9, 0.05, 1.1, 0.0, 0.0),
            (1.0, 40, 1.0, 0.0, 1.0, 0.0, 0.0),
            (1.0, 1, 1.0, 0.0, 1.0, 0.0, 0.0),
            (1.3, 1000, 0.95, 0.0, 1.0, 0.0, 0.0),
            (1.3, 1024, 0.999, 0.0, 1.0, 0.0, 0.0),
            (0.8, 40, 0.9, 0.05, 1.3, 0.5, 0.25),
            // Dense: no top-k, k past the cap, and k = -1.
            (1.5, 0, 0.9, 0.0, 1.0, 0.0, 0.0),
            (1.0, 1025, 0.8, 0.02, 1.1, 0.0, 0.0),
            (2.0, 4000, 0.5, 0.0, 1.0, 0.0, 0.0),
            (1.0, -1, 1.0, 0.1, 1.0, 0.0, 0.0),
        ];
        // What base f5309e4 produced for each case: the number of non-zero
        // probabilities, and the tokens at positions 0..8 with the case
        // index as the seed.
        let survivors = [6, 40, 1, 19, 389, 7, 33, 6, 8, 9];
        let tokens: [[u32; 8]; 10] = [
            [65012, 14945, 151683, 22170, 14945, 14945, 22170, 151683],
            [22170, 44319, 85442, 138988, 17495, 9865, 151683, 22170],
            [22170; 8],
            [132651, 44319, 22170, 17495, 132651, 151683, 124598, 22170],
            [68374, 22170, 17495, 9865, 44319, 138988, 14945, 65012],
            [151683, 14945, 22170, 22170, 151683, 22170, 22170, 132651],
            [124598, 44319, 48606, 22170, 65012, 22170, 22170, 133248],
            [132651, 65012, 22170, 151683, 14945, 14945, 65012, 151683],
            [22170, 22170, 65012, 132651, 65012, 22170, 133248, 9865],
            [151683, 44319, 14945, 132651, 151683, 151683, 14945, 132651],
        ];
        // One workspace throughout, as in a session.
        let mut ws = SamplingWorkspace::default();
        for (case, &options) in cases.iter().enumerate() {
            let (temperature, top_k, top_p, min_p, rep, presence, frequency) = options;
            let opts = GenerationOptions {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty: rep,
                presence_penalty: presence,
                frequency_penalty: frequency,
                ..Default::default()
            };
            let kept = match ws.distribution(&logits, &opts, &recent, None, 0).unwrap() {
                TokenDistRef::Greedy(_) => 0,
                TokenDistRef::Probs(p) => p.iter().filter(|&&x| x > 0.0).count(),
            };
            assert_eq!(kept, survivors[case], "survivors, {options:?}");
            let drawn: [u32; 8] = std::array::from_fn(|pos| {
                ws.sample_at(&logits, &opts, &recent, None, case as u64, pos as u64)
                    .unwrap()
            });
            assert_eq!(drawn, tokens[case], "tokens, {options:?}");
        }
    }

    #[test]
    #[ignore = "manual sampler benchmark; run release mode with --nocapture"]
    fn bench_sparse_top_k_sampling() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        use std::{hint::black_box, time::Instant};
        let mut rng = StdRng::seed_from_u64(9);
        let logits: Vec<f32> = (0..151_936)
            .map(|_| rng.gen_range(-12.0f32..18.0))
            .collect();
        let recent: Vec<u32> = (0..64).map(|_| rng.gen_range(0..151_936)).collect();
        for top_k in [40, 1_000, 4_000] {
            let opts = GenerationOptions {
                top_k,
                ..Default::default()
            };
            for force_dense_sampling in [true, false] {
                let mut ws = SamplingWorkspace {
                    force_dense_sampling,
                    ..Default::default()
                };
                let mut sample = |pos| {
                    ws.sample_at(black_box(&logits), &opts, &recent, None, 1, pos)
                        .unwrap()
                };
                for pos in 0..5 {
                    black_box(sample(pos));
                }
                let n = 200;
                let start = Instant::now();
                for pos in 0..n {
                    black_box(sample(pos));
                }
                eprintln!(
                    "top_k={top_k} dense={force_dense_sampling}: {:.1} us/token",
                    start.elapsed().as_secs_f64() * 1e6 / n as f64
                );
            }
        }
    }

    #[test]
    #[ignore = "manual workspace benchmark; run release mode with --nocapture"]
    fn bench_speculative_workspace_reuse() {
        use rand::{rngs::StdRng, SeedableRng};
        use std::{hint::black_box, time::Instant};
        let logits: Vec<f32> = (0..131_072)
            .map(|i| ((i * 7919) % 1000) as f32 / 100.0)
            .collect();
        for filtered in [false, true] {
            let opts = if filtered {
                GenerationOptions::default()
            } else {
                GenerationOptions {
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    ..Default::default()
                }
            };
            let mut workspace = SamplingWorkspace::default();
            let recent = [1, 17, 59];
            let mut timings = [0.0; 2];
            for reuse in [false, true] {
                let mut rng = StdRng::seed_from_u64(7);
                for warmup in [true, false] {
                    let repeats = if warmup { 2 } else { 100 };
                    let start = Instant::now();
                    for _ in 0..repeats {
                        let verdict = if reuse {
                            workspace
                                .distribution(black_box(&logits), &opts, &recent, None, 0)
                                .unwrap()
                                .verify(17, &mut rng)
                                .unwrap()
                        } else {
                            crate::speculative::verify_token(
                                &fresh_distribution(black_box(&logits), &opts, &recent),
                                17,
                                &mut rng,
                            )
                            .unwrap()
                        };
                        black_box(verdict);
                    }
                    if !warmup {
                        timings[reuse as usize] = start.elapsed().as_secs_f64();
                    }
                }
            }
            eprintln!(
                "filtered={filtered}: fresh {:.3}ms, reused {:.3}ms per token ({:.2}x)",
                timings[0] * 10.0,
                timings[1] * 10.0,
                timings[0] / timings[1]
            );
        }
    }



    #[test]
    fn engine_options_builder() {
        let o = EngineOptions::with_n_ctx(2048).huge_pages(HugePages::Transparent);
        assert_eq!(o.n_ctx, 2048);
        assert_eq!(o.huge_pages, HugePages::Transparent);
        assert_eq!(EngineOptions::default().huge_pages, HugePages::Off);
        // Mapping is implicit unless the caller asks for it by name.
        assert_eq!(EngineOptions::default().mmap, MmapMode::Auto);
        assert_eq!(
            EngineOptions::default().mmap(MmapMode::Required).mmap,
            MmapMode::Required
        );
        // Pinning is off by default and settable through the builders.
        assert!(!EngineOptions::default().pin_hot_weights);
        assert_eq!(EngineOptions::default().mlock_hot_weights, MlockMode::Off);
        // Whole-model prefetch is off by default and settable through the
        // builder.
        assert!(!EngineOptions::default().prefetch_whole_model);
        assert!(
            EngineOptions::default()
                .prefetch_whole_model(true)
                .prefetch_whole_model
        );
        let o = EngineOptions::default()
            .pin_hot_weights(true)
            .mlock_hot_weights(MlockMode::On);
        assert!(o.pin_hot_weights);
        assert_eq!(o.mlock_hot_weights, MlockMode::On);
        assert_eq!(
            EngineOptions::default()
                .mlock_hot_weights(MlockMode::Required)
                .mlock_hot_weights,
            MlockMode::Required
        );
    }


    /// A minimal GPT-2-style byte-level tokenizer: the ByteLevel decoder
    /// maps each token's byte-unicode characters back to raw bytes, so a
    /// token can carry a single UTF-8 byte — including lone *continuation*
    /// bytes that are invalid UTF-8 on their own.  `\u{c3}` is byte 0xC3,
    /// `\u{a9}` is 0xA9 (together they form `é`), `\u{bc}` is 0xBC
    /// (with 0xC3: `ü`); ASCII letters map to themselves.  Every vocabulary
    /// character must be a genuine GPT-2 byte-unicode table entry — a
    /// character outside the table passes through decoding untouched and
    /// would make the fixture lie about what decoders produce.
    #[test]
    fn token_logprob_is_a_log_softmax_with_the_likeliest_alternatives() {
        let logits = [1.0f32, 3.0, f32::NEG_INFINITY, 2.0, f32::NAN];
        let entry = token_logprob(&logits, 0, 2);
        let lse = (1f32.exp() + 3f32.exp() + 2f32.exp()).ln();
        assert!((entry.logprob - (1.0 - lse)).abs() < 1e-5);
        assert_eq!(entry.top.iter().map(|t| t.0).collect::<Vec<_>>(), [1, 3]);
        assert!((entry.top[0].1 - (3.0 - lse)).abs() < 1e-5);
        assert!(token_logprob(&logits, 2, 0).logprob.is_infinite());
        assert!(token_logprob(&logits, 0, 0).top.is_empty());
        // More alternatives than finite logits: just the finite ones.
        assert_eq!(token_logprob(&logits, 0, 20).top.len(), 3);
    }

    #[test]
    fn token_bytes_read_every_vocabulary_spelling() {
        assert_eq!(token_bytes("<0xE2>"), [0xE2]);
        assert_eq!(token_bytes("\u{2581}Hello"), b" Hello");
        assert_eq!(token_bytes("\u{120}Hello"), b" Hello");
        assert_eq!(token_bytes("\u{E2}\u{122}"), [0xE2, 0x80]);
        assert_eq!(token_bytes("\u{10A}"), b"\n");
        assert_eq!(token_bytes("<s>"), b"<s>");
    }

    fn byte_level_tokenizer() -> Tokenizer {
        use std::str::FromStr;
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": false},
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "h": 1, "i": 2, "Ã": 3, "©": 4,
                          "¼": 5, "x": 6},
                "unk_token": "<unk>"
            }
        }"#;
        Tokenizer::from_str(json).expect("byte-level fixture tokenizer must parse")
    }

    #[test]
    fn byte_window_decoder_completes_split_codepoints() {
        let tk = byte_level_tokenizer();
        let mut w = ByteWindowDecoder::default();
        let mut response = String::new();
        let mut all = Vec::new();

        // é arrives as two lone bytes (0xC3, 0xA9).
        for t in [3u32, 4] {
            all.push(t);
            response = w.push(&tk, t, response, &all).unwrap().0;
        }
        assert_eq!(response, "é", "split codepoint must complete: {response:?}");

        // ü arrives right behind it, again as two lone bytes.
        for t in [3u32, 5] {
            all.push(t);
            response = w.push(&tk, t, response, &all).unwrap().0;
        }
        assert_eq!(response, "éü");
    }

    /// Run `placer` over each step's text (the response after a token, and
    /// how much of it the token left as it was), then finish; the entries
    /// come back numbered by step, as placed.
    fn run_placer(
        mut placer: LogprobPlacer,
        steps: &[(String, usize)],
    ) -> Vec<crate::types::TokenLogprob> {
        let mut placed = Vec::new();
        for (i, (response, stable)) in steps.iter().enumerate() {
            let entry = crate::types::TokenLogprob {
                token: i as u32,
                ..Default::default()
            };
            placer.place(response, *stable, entry, &mut placed);
        }
        placer.finish(&mut placed);
        placed
    }

    /// Steps that append each piece in turn.
    fn appended(pieces: &[&str]) -> Vec<(String, usize)> {
        let mut response = String::new();
        pieces
            .iter()
            .map(|piece| {
                let stable = response.len();
                response.push_str(piece);
                (response.clone(), stable)
            })
            .collect()
    }

    #[test]
    fn logprob_entries_start_where_their_text_does() {
        // "h", then é as two lone bytes: both bytes start at the é, one
        // character in, however the first byte decoded on its own.
        let tk = byte_level_tokenizer();
        let mut w = ByteWindowDecoder::default();
        let mut response = String::new();
        let mut all = Vec::new();
        let mut steps = Vec::new();
        for t in [1u32, 3, 4, 1] {
            all.push(t);
            let stable;
            (response, stable) = w.push(&tk, t, response, &all).unwrap();
            steps.push((response.clone(), stable));
        }
        assert_eq!(response, "héh");
        let placer = LogprobPlacer::new(crate::reasoning::ReasoningFormat::None, false);
        let places: Vec<_> = run_placer(placer, &steps)
            .iter()
            .map(|e| (e.token, e.start, e.offset))
            .collect();
        assert_eq!(places, [(0, 0, 0), (1, 1, 1), (2, 1, 1), (3, 3, 2)]);
    }

    #[test]
    fn logprob_entries_mark_the_tokens_that_reach_the_answer() {
        let think = || crate::reasoning::ReasoningFormat::Tags {
            start: "<think>".into(),
            end: "</think>".into(),
        };
        let answers = |placer: LogprobPlacer, steps: &[(String, usize)]| -> Vec<bool> {
            let placed = run_placer(placer, steps);
            let order: Vec<u32> = placed.iter().map(|e| e.token).collect();
            assert_eq!(order, (0..steps.len() as u32).collect::<Vec<_>>());
            placed.iter().map(|e| e.answer).collect()
        };
        let tagged = |pieces: &[&str]| answers(LogprobPlacer::new(think(), false), &appended(pieces));
        // Tags in pieces, the dropped whitespace: none of it is answer.
        assert_eq!(
            tagged(&["<thi", "nk>", "secret", "</think>", "\n\n", "Hi"]),
            [false, false, false, false, false, true]
        );
        // A token that closes the block and begins the answer is answer.
        assert_eq!(tagged(&["<think>", "secret", "</think>Hello", "!"]), [false, false, true, true]);
        // With no reasoning at all, everything is, including text the
        // splitter held while a block might still have opened.
        assert_eq!(tagged(&["Hel", "lo"]), [true, true]);
        assert_eq!(tagged(&[" ", "Hello"]), [true, true]);
        assert_eq!(tagged(&["<", "3 you"]), [true, true]);
        assert_eq!(tagged(&[" "]), [true]);

        // A character repaired across tokens (a byte-level decode first
        // shows a lone byte as U+FFFD) right before the end tag: the text
        // after the repair still reaches the splitter.
        let steps: Vec<(String, usize)> =
            [("\u{FFFD}", 0), ("é", 0), ("é<", 2), ("é</think>Hi", 3)]
                .iter()
                .map(|(r, s)| (r.to_string(), *s))
                .collect();
        assert_eq!(
            answers(LogprobPlacer::new(think(), true), &steps),
            [false, false, false, true]
        );

        // Harmony: the headers and the analysis channel are not.
        let harmony = answers(
            LogprobPlacer::new(crate::reasoning::ReasoningFormat::Harmony, false),
            &appended(&[
                "<|channel|>", "analysis", "<|message|>", "secret", "<|end|>", "<|start|>",
                "assistant", "<|channel|>", "final", "<|message|>", "Hi",
            ]),
        );
        assert_eq!(
            harmony,
            [false, false, false, false, false, false, false, false, false, false, true]
        );
    }

    #[test]
    fn byte_window_decoder_handles_long_identical_token_runs() {
        let tk = byte_level_tokenizer();
        let mut w = ByteWindowDecoder::default();
        let mut response = String::new();
        let mut all = Vec::new();

        // Twelve identical ASCII tokens: slides start at step 9 while every
        // window boundary stays clean, so any double-commit on slide shows
        // up immediately as duplicated characters.
        for _ in 0..12 {
            all.push(1u32); // "h"
            response = w.push(&tk, 1, response, &all).unwrap().0;
        }
        assert_eq!(response, "hhhhhhhhhhhh");

        // And a completing multi-byte pair right behind the run.
        for t in [3u32, 4] {
            all.push(t);
            response = w.push(&tk, t, response, &all).unwrap().0;
        }
        assert_eq!(response, "hhhhhhhhhhhhé");
    }

    #[test]
    fn byte_window_decoder_matches_whole_buffer_oracle() {
        let tk = byte_level_tokenizer();
        let mut w = ByteWindowDecoder::default();
        let mut response = String::new();
        let mut all = Vec::new();

        // Deterministic pseudo-random stream over the whole vocabulary:
        // heavy on lone continuation bytes so codepoints repeatedly complete
        // across boundaries, and long enough to slide the 8-token window
        // many times.  The incremental result must equal the old
        // whole-buffer decode after every single step.
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for step in 0..400 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Every third step repeats the previous token so the stream
            // contains long identical runs — the shape that exercises
            // clean-boundary window slides.
            let t = if step % 3 == 2 && !all.is_empty() {
                *all.last().unwrap()
            } else {
                (state >> 33) as u32 % 7
            };
            let _ = step;
            all.push(t);
            response = w.push(&tk, t, response, &all).unwrap().0;
            let oracle = tk.decode(all.as_slice(), false).unwrap();
            assert_eq!(
                response,
                oracle,
                "incremental text diverged from whole-buffer decode at step {}",
                all.len()
            );
        }
    }

    #[test]
    fn longest_common_prefix_basics() {
        assert_eq!(longest_common_prefix(&[], &[]), 0);
        assert_eq!(longest_common_prefix(&[1], &[]), 0);
        assert_eq!(longest_common_prefix(&[], &[1]), 0);
        // Identical sequences share their full length.
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
        // Proper common prefix.
        assert_eq!(longest_common_prefix(&[1, 2, 9], &[1, 2, 3, 4]), 2);
        assert_eq!(longest_common_prefix(&[7], &[1, 2, 3]), 0);
    }






    #[test]
    fn stream_gate_withholds_a_stop_sequence_until_it_is_resolved() {
        let seen = std::cell::RefCell::new(String::new());
        let mut sink = |text: &str| seen.borrow_mut().push_str(text);
        let stops = vec!["END".to_string()];
        let mut gate = StreamGate::new(&stops, None);

        // "EN" is a prefix of the stop sequence, so it stays withheld.
        gate.push("hello EN", false, Some(&mut sink));
        assert_eq!(&*seen.borrow(), "hello");
        // The complete sequence trims the response to "hello "; nothing
        // already sent is retracted and no stop text leaks.
        gate.push("hello ", true, Some(&mut sink));
        gate.finish("hello ", Some(&mut sink));
        assert_eq!(&*seen.borrow(), "hello ");
    }

    #[test]
    fn stream_gate_flushes_without_stop_sequences() {
        let seen = std::cell::RefCell::new(String::new());
        let mut sink = |text: &str| seen.borrow_mut().push_str(text);
        let mut gate = StreamGate::new(&[], None);
        gate.push("hel", false, Some(&mut sink));
        gate.push("lo", false, Some(&mut sink));
        gate.finish("hello", Some(&mut sink));
        assert_eq!(&*seen.borrow(), "hello");
    }

    #[test]
    fn logit_controls_steer_greedy_choice_and_are_off_by_default() {
        let logits = [0.5, 2.0, 1.0, -1.0];
        let opts = GenerationOptions {
            temperature: 0.0,
            ..Default::default()
        };
        let mut ws = SamplingWorkspace::default();
        assert!(!ws.controls.adjusts_logits());
        let greedy = |ws: &mut SamplingWorkspace| match ws.fill(&logits, &opts, &[], None) {
            SamplingKind::Greedy(t) => t,
            _ => panic!("temperature 0 is greedy"),
        };
        assert_eq!(greedy(&mut ws), 1);
        ws.controls.ban = vec![1];
        assert_eq!(greedy(&mut ws), 2);
        ws.controls.ban.clear();
        ws.controls.bias = vec![(3, 10.0)];
        assert_eq!(greedy(&mut ws), 3);
        ws.controls.bias.clear();
        ws.controls.allowed = Some(vec![0]);
        assert_eq!(greedy(&mut ws), 0);
    }

    #[test]
    fn controls_that_mask_every_token_are_a_client_error() {
        let logits = [0.5, 2.0, 1.0, -1.0];
        for temperature in [0.0, 0.8] {
            let opts = GenerationOptions {
                temperature,
                ..Default::default()
            };
            let mut ws = SamplingWorkspace::default();
            // The one allowed token is banned (an EOS under `min_tokens`).
            ws.controls.allowed = Some(vec![1]);
            ws.controls.ban = vec![1];
            assert!(matches!(
                ws.sample_at(&logits, &opts, &[], None, 7, 0),
                Err(JoshuaError::InvalidRequest(_))
            ));
            assert!(matches!(
                ws.distribution(&logits, &opts, &[], None, 0),
                Err(JoshuaError::InvalidRequest(_))
            ));
            // Allowed ids past the logits mask everything too.
            ws.controls.ban.clear();
            ws.controls.allowed = Some(vec![9]);
            assert!(matches!(
                ws.sample_at(&logits, &opts, &[], None, 7, 0),
                Err(JoshuaError::InvalidRequest(_))
            ));
            // One token left is enough.
            ws.controls.allowed = Some(vec![2, 9]);
            assert_eq!(ws.sample_at(&logits, &opts, &[], None, 7, 0).unwrap(), 2);
        }
    }

    #[test]
    fn bans_follow_min_tokens_ignore_eos_and_bad_words() {
        let mut ws = SamplingWorkspace::default();
        let opts = GenerationOptions {
            min_tokens: 2,
            stop_token_ids: vec![9],
            ..Default::default()
        };
        let bad = [vec![5, 6], vec![7]];
        ws.set_bans(&opts, &[3], &[1], &bad);
        assert_eq!(
            ws.controls.ban,
            vec![3, 9, 7],
            "short: EOS and stop tokens; single-token bad word"
        );
        ws.set_bans(&opts, &[3], &[1, 5], &bad);
        assert_eq!(
            ws.controls.ban,
            vec![6, 7],
            "long enough; `5` then `6` would spell a bad word"
        );
        let ignore = GenerationOptions {
            ignore_eos: true,
            ..Default::default()
        };
        ws.set_bans(&ignore, &[3], &[1, 2, 4], &[]);
        assert_eq!(ws.controls.ban, vec![3]);
        ws.set_bans(&GenerationOptions::default(), &[3], &[], &[]);
        assert!(ws.controls.ban.is_empty());
    }

    #[test]
    fn xtc_is_position_keyed_so_verification_reproduces_the_sample() {
        let logits: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        let opts = GenerationOptions {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            xtc_probability: 0.5,
            xtc_threshold: 0.03,
            ..Default::default()
        };
        let mut excluded_any = false;
        for pos in 0..32 {
            let mut sampler = SamplingWorkspace::default();
            let token = sampler
                .sample_at(&logits, &opts, &[], None, 11, pos)
                .unwrap();
            let mut verifier = SamplingWorkspace::default();
            verifier.controls.seed = 11;
            let dist = verifier
                .distribution(&logits, &opts, &[], None, pos)
                .unwrap();
            if let TokenDistRef::Probs(p) = dist {
                excluded_any |= p.iter().filter(|&&q| q == 0.0).count() > 0;
            }
            assert!(matches!(
                dist.verify_at(token, 11, pos).unwrap(),
                Verdict::Accept
            ));
        }
        assert!(excluded_any, "XTC fired at some position");
    }

    #[test]
    fn mirostat_moves_its_budget_after_each_draw() {
        let logits: Vec<f32> = (0..16).map(|i| -(i as f32) * 0.3).collect();
        let opts = GenerationOptions {
            temperature: 1.0,
            mirostat: 2,
            ..Default::default()
        };
        let mut ws = SamplingWorkspace::default();
        ws.controls.mirostat = Some(crate::sampling::Mirostat::new(2, 3.0, 0.1));
        let before = ws.controls.mirostat.unwrap().mu;
        ws.sample_at(&logits, &opts, &[], None, 1, 0).unwrap();
        assert_ne!(ws.controls.mirostat.unwrap().mu, before);
    }

    #[test]
    fn reasoning_tracker_counts_and_forces_the_end_tag_once() {
        let (start, end) = ([14u32], [15u32]);
        let mut t = ReasoningTracker::new(&start, &end, false, Some(2), Some(vec![9, 15]));
        t.observe(&[4]);
        assert_eq!(t.count, 0, "not inside yet");
        t.observe(&[4, 14]);
        t.observe(&[4, 14, 5]);
        assert!(t.take_forced().is_none());
        t.observe(&[4, 14, 5, 6]);
        assert_eq!(t.take_forced(), Some(vec![9, 15]));
        assert_eq!(t.take_forced(), None, "forced once");
        t.observe(&[4, 14, 5, 6, 9]);
        t.observe(&[4, 14, 5, 6, 9, 15]);
        assert!(!t.inside && t.closed);
        assert_eq!(t.count, 3, "the forced message counts as reasoning");
        // Without a budget it only counts.
        let mut open = ReasoningTracker::new(&start, &end, true, None, None);
        open.observe(&[7]);
        assert_eq!((open.count, open.take_forced()), (1, None));
    }

    #[test]
    fn penalty_windows() {
        assert_eq!(penalty_window(64, 4096), 64);
        assert_eq!(penalty_window(0, 4096), 0);
        assert_eq!(penalty_window(-1, 4096), 4096);
    }

    #[test]
    fn stop_types_map_to_finish_reasons() {
        assert_eq!(StopType::Eos.finish_reason(), "stop");
        assert_eq!(StopType::Word.finish_reason(), "stop");
        assert_eq!(StopType::Limit.finish_reason(), "length");
        assert_eq!(StopType::Cancelled.finish_reason(), "length");
        assert_eq!(
            [
                StopType::Eos,
                StopType::Word,
                StopType::Limit,
                StopType::Cancelled
            ]
            .map(StopType::as_str),
            ["eos", "word", "limit", "none"]
        );
        // Tool calls end a turn as `tool_calls` only when nothing cut them.
        let all = [
            StopType::Eos,
            StopType::Word,
            StopType::Limit,
            StopType::Cancelled,
        ];
        assert_eq!(
            all.map(|s| s.chat_finish_reason(true)),
            ["tool_calls", "tool_calls", "length", "length"]
        );
        assert_eq!(
            all.map(|s| s.chat_finish_reason(false)),
            all.map(StopType::finish_reason)
        );
    }

    #[test]
    fn check_stop_sequences_reports_the_matched_sequence() {
        let mut response = "hello END".to_string();
        let stops = vec!["STOP".to_string(), "END".to_string()];
        assert_eq!(
            Engine::check_stop_sequences(&mut response, &stops, false).as_deref(),
            Some("END")
        );
        assert_eq!(response, "hello ");

        let mut response = "nothing here".to_string();
        assert!(Engine::check_stop_sequences(&mut response, &stops, false).is_none());
        assert_eq!(response, "nothing here");

        // vLLM's include_stop_str_in_output keeps the matched string.
        let mut response = "hello END".to_string();
        assert_eq!(
            Engine::check_stop_sequences(&mut response, &stops, true).as_deref(),
            Some("END")
        );
        assert_eq!(response, "hello END");
    }

    #[test]
    fn moe_expert_device_follows_cpu_dense_unless_cache_capable() {
        // Non-cache-capable MoE (e.g. qwen4exp, qwen3moe, deepseek2) with dense on CPU
        // and routed experts on an accelerator (e.g. Vulkan) must align experts to CPU.
        assert!(expert_device_follows_cpu_dense(true, false, 1024, false));
        // Cache-capable MoE (DeepSeek4 VRAM expert cache) keeps experts on the accelerator.
        assert!(!expert_device_follows_cpu_dense(true, false, 1024, true));
        // Dense on accelerator, or experts already on CPU, needs no realignment.
        assert!(!expert_device_follows_cpu_dense(false, false, 1024, false));
        assert!(!expert_device_follows_cpu_dense(true, true, 1024, false));
        // Dense-only models always align to CPU when dense is on CPU.
        assert!(expert_device_follows_cpu_dense(true, false, 0, true));
    }
}

/// Whether routed experts must follow `dense_device` to CPU when the dense set
/// runs on CPU. Only cache-capable architectures (`DeepSeek4` / `DeepSeek41`
/// with a GPU expert cache) support running dense weights on CPU while keeping
/// routed experts on an accelerator; every other MoE loader (`qwen4exp`,
/// `qwen*moe`, `deepseek2`, etc.) requires routed experts on the model device
/// or CPU.
fn expert_device_follows_cpu_dense(
    dense_on_cpu: bool,
    expert_on_cpu: bool,
    expert_bytes: u64,
    cache_capable: bool,
) -> bool {
    dense_on_cpu && !expert_on_cpu && (expert_bytes == 0 || !cache_capable)
}

