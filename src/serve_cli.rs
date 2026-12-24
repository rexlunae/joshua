//! `joshua serve`'s settings, in the library: one definition shared by the
//! command line, by programs that embed the engine and by programs that
//! launch `joshua serve` for their user.
//!
//! [`ServeArgs`] is the `serve` subcommand's flags as a `clap::Args`; the
//! binary flattens it, and an embedder parses the same flags with
//! [`parse_flags`] and starts the same server state with
//! [`ServeArgs::prepare`].  [`catalog`] describes every flag (name, help,
//! heading, value kind, choices, defaults, the cargo feature it needs) from
//! that one definition, and [`build_features`] names the cargo features this
//! build has, so a settings UI can show every option without a copy of it.
//! `joshua options --json` prints both for a built binary.

use std::str::FromStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{CommandFactory, FromArgMatches, Parser, ValueEnum};

use crate::{
    engine::Engine, server, ComputeBackend, DensePlacement, EngineOptions, EngramTier,
    ExpertPlacement, HugePages, MlockMode, MmapMode, PageSize, SpeculativeConfig, SsdExpertCache,
    VramExpertCache,
};

/// Values for `--device` (CLI form of [`ComputeBackend`]).
#[derive(Debug, Clone, Copy, ValueEnum, Default)]
pub enum DeviceArg {
    /// Best backend this build supports, tried in order: CUDA, Metal,
    /// OpenCL, Vulkan, SYCL, then CPU.
    #[default]
    Auto,
    /// CPU inference.
    Cpu,
    /// Apple Metal (build with `--features metal`).
    Metal,
    /// NVIDIA CUDA (build with `--features cuda`).
    Cuda,
    /// OpenCL (Intel iGPU/Arc or any OpenCL ICD; build with `--features
    /// opencl`; use `--device opencl`).
    #[value(name = "opencl")]
    OpenCl,
    /// Vulkan (AMD RADV / Intel ANV / any Vulkan ICD; build with `--features
    /// vulkan`; use `--device vulkan`). Bring-up target is the AMD Renoir iGPU.
    #[value(name = "vulkan")]
    Vulkan,
    /// SYCL 2020 (Intel oneAPI/LLVM `--features sycl` bridge via a dynamically
    /// loaded libjoshua_sycl; build with `--features sycl`; use `--device sycl`).
    #[value(name = "sycl")]
    Sycl,
}

impl From<DeviceArg> for ComputeBackend {
    fn from(arg: DeviceArg) -> Self {
        match arg {
            DeviceArg::Auto => ComputeBackend::Auto,
            DeviceArg::Cpu => ComputeBackend::Cpu,
            DeviceArg::Metal => ComputeBackend::Metal,
            DeviceArg::Cuda => ComputeBackend::Cuda,
            DeviceArg::OpenCl => ComputeBackend::OpenCl,
            DeviceArg::Vulkan => ComputeBackend::Vulkan,
            DeviceArg::Sycl => ComputeBackend::Sycl,
        }
    }
}

/// CLI parser for `--overflow-expert-cache-device`: `<backend>` or
/// `<backend>:<ordinal>` (e.g. `sycl`, `cuda`, `cuda:1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverflowDeviceArg(pub crate::engine::DeviceSelector);

impl std::str::FromStr for OverflowDeviceArg {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let (backend_str, ordinal) = match s.split_once(':') {
            Some((b, ord_str)) => {
                if ord_str.is_empty() {
                    return Err(format!("missing device ordinal after ':' in `{s}`"));
                }
                let ord = ord_str
                    .parse::<usize>()
                    .map_err(|_| format!("invalid device ordinal `{ord_str}` in `{s}`"))?;
                (b, Some(ord))
            }
            None => (s, None),
        };
        let backend = match backend_str.to_ascii_lowercase().as_str() {
            "auto" => ComputeBackend::Auto,
            "cpu" => ComputeBackend::Cpu,
            "metal" => ComputeBackend::Metal,
            "cuda" => ComputeBackend::Cuda,
            "opencl" => ComputeBackend::OpenCl,
            "vulkan" => ComputeBackend::Vulkan,
            "sycl" => ComputeBackend::Sycl,
            other => {
                return Err(format!(
                    "unknown device backend `{other}` (expected auto, cpu, metal, cuda, opencl, vulkan, or sycl)"
                ));
            }
        };
        Ok(Self(crate::engine::DeviceSelector { backend, ordinal }))
    }
}

/// Physical-memory backing for the model mapping (CLI form of [`HugePages`]).
#[derive(Debug, Clone, Copy, ValueEnum, Default, PartialEq, Eq)]
pub enum HugePagesArg {
    /// Normal pages; file-backed mmap shared via the page cache (the default
    /// off Linux — `transparent` is the Linux default).
    #[default]
    Off,
    /// Transparent huge pages (MADV_HUGEPAGE) on the file-backed mmap; the
    /// default on Linux, where it is best-effort and silently keeps normal
    /// pages when the kernel cannot honour them.
    Transparent,
    /// Explicit huge pages at the system default size (anonymous copy).
    Huge,
    /// Explicit 2 MiB "large" pages (anonymous copy).
    #[value(name = "2mb")]
    TwoMb,
    /// Explicit 32 MiB "large" pages (anonymous copy; 16 KiB Apple Silicon Linux).
    #[value(name = "32mb", aliases = ["32m", "32mib"])]
    ThirtyTwoMb,
    /// Explicit 1 GiB "huge" pages (anonymous copy).
    #[value(name = "1gb")]
    OneGb,
}

/// The CLI default huge-page strategy: `transparent` on Linux (best-effort
/// huge pages for the model mapping at no cost when unsupported), `off`
/// elsewhere — macOS has no file-backed huge-page API to ask for.
pub fn default_huge_pages() -> HugePagesArg {
    if cfg!(target_os = "linux") {
        HugePagesArg::Transparent
    } else {
        HugePagesArg::Off
    }
}

impl From<HugePagesArg> for HugePages {
    fn from(arg: HugePagesArg) -> Self {
        match arg {
            HugePagesArg::Off => HugePages::Off,
            HugePagesArg::Transparent => HugePages::Transparent,
            HugePagesArg::Huge => HugePages::Explicit(PageSize::Default),
            HugePagesArg::TwoMb => HugePages::Explicit(PageSize::TwoMiB),
            HugePagesArg::ThirtyTwoMb => HugePages::Explicit(PageSize::ThirtyTwoMiB),
            HugePagesArg::OneGb => HugePages::Explicit(PageSize::OneGiB),
        }
    }
}

/// CLI values for `--overflow-tier-order` (CLI form of
/// [`crate::placement::OverflowTierOrder`]).
#[derive(Debug, Clone, Copy, ValueEnum, Default, PartialEq, Eq)]
pub enum OverflowTierOrderArg {
    /// Probe one expert on host RAM vs the overflow GPU at load time and put
    /// the faster tier first.
    #[default]
    Auto,
    /// Always consult the overflow GPU before falling back to host RAM.
    #[value(name = "before-ram")]
    BeforeRam,
    /// Check host RAM (`mincore`) first; consult the overflow GPU only when an
    /// expert is not fully resident in host RAM.
    #[value(name = "after-ram")]
    AfterRam,
}

impl From<OverflowTierOrderArg> for crate::placement::OverflowTierOrder {
    fn from(arg: OverflowTierOrderArg) -> Self {
        match arg {
            OverflowTierOrderArg::Auto => Self::Auto,
            OverflowTierOrderArg::BeforeRam => Self::BeforeRam,
            OverflowTierOrderArg::AfterRam => Self::AfterRam,
        }
    }
}

/// Values for `--mlock-hot-weights` (CLI form of [`MlockMode`]).
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum MlockArg {
    /// Lock the hot set; degrade to advisory pinning (with a warning) when
    /// the memlock limit is too low.
    #[value(alias = "true")]
    On,
    /// Lock the hot set; fail the load when the memlock limit is too low.
    #[value(alias = "strict")]
    Required,
    /// Do not lock (explicitly disable, overriding an env var).
    #[value(alias = "false")]
    Off,
}

impl From<MlockArg> for MlockMode {
    fn from(arg: MlockArg) -> Self {
        match arg {
            MlockArg::On => MlockMode::On,
            MlockArg::Required => MlockMode::Required,
            MlockArg::Off => MlockMode::Off,
        }
    }
}

/// `--expert-cache` value: `auto` (size the budget from memory at load) or a
/// fixed expert count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertCacheArg {
    Auto,
    Count(usize),
}

impl std::str::FromStr for ExpertCacheArg {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else {
            s.parse::<usize>()
                .map(Self::Count)
                .map_err(|_| "expected `auto` or a number of experts".to_string())
        }
    }
}

/// VRAM and SSD expert caches both accept `auto` or a MiB budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertCacheSizeArg {
    Auto,
    MiB(usize),
}

impl std::str::FromStr for ExpertCacheSizeArg {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("auto") {
            Ok(Self::Auto)
        } else {
            s.parse::<usize>()
                .map(Self::MiB)
                .map_err(|_| "expected `auto` or a MiB byte budget".to_string())
        }
    }
}

/// Server-wide sampling defaults, with llama-server's flag names.  Each one
/// replaces the model's `general.sampling.*` recommendation and every API's
/// own default; a request's explicit value still wins.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct SamplingArgs {
    /// Default temperature for requests that set none.
    #[arg(help_heading = "Sampling defaults", long = "temp", env = "JOSHUA_TEMP")]
    pub temp: Option<f32>,
    /// Default top-k (0 = off).
    #[arg(help_heading = "Sampling defaults", long, env = "JOSHUA_TOP_K")]
    pub top_k: Option<i32>,
    /// Default top-p (1.0 = off).
    #[arg(help_heading = "Sampling defaults", long, env = "JOSHUA_TOP_P")]
    pub top_p: Option<f32>,
    /// Default min-p (0 = off).
    #[arg(help_heading = "Sampling defaults", long, env = "JOSHUA_MIN_P")]
    pub min_p: Option<f32>,
    /// Default locally typical sampling p (1.0 = off).
    #[arg(
        help_heading = "Sampling defaults",
        long = "typical",
        env = "JOSHUA_TYPICAL_P"
    )]
    pub typical: Option<f32>,
    /// Default repetition penalty (1.0 = off).
    #[arg(
        help_heading = "Sampling defaults",
        long,
        env = "JOSHUA_REPEAT_PENALTY"
    )]
    pub repeat_penalty: Option<f32>,
    /// Default penalty window in tokens (0 = off, -1 = the context).
    #[arg(
        help_heading = "Sampling defaults",
        long,
        env = "JOSHUA_REPEAT_LAST_N",
        allow_negative_numbers = true
    )]
    pub repeat_last_n: Option<i32>,
    /// Default presence penalty.
    #[arg(
        help_heading = "Sampling defaults",
        long,
        env = "JOSHUA_PRESENCE_PENALTY",
        allow_negative_numbers = true
    )]
    pub presence_penalty: Option<f32>,
    /// Default frequency penalty.
    #[arg(
        help_heading = "Sampling defaults",
        long,
        env = "JOSHUA_FREQUENCY_PENALTY",
        allow_negative_numbers = true
    )]
    pub frequency_penalty: Option<f32>,
    /// Default XTC probability (0 = off).
    #[arg(
        help_heading = "Sampling defaults",
        long,
        env = "JOSHUA_XTC_PROBABILITY"
    )]
    pub xtc_probability: Option<f32>,
    /// Default XTC threshold.
    #[arg(help_heading = "Sampling defaults", long, env = "JOSHUA_XTC_THRESHOLD")]
    pub xtc_threshold: Option<f32>,
    /// Default Mirostat version (0 = off, 1, 2).
    #[arg(help_heading = "Sampling defaults", long, env = "JOSHUA_MIROSTAT", value_parser = clap::value_parser!(u8).range(0..=2))]
    pub mirostat: Option<u8>,
    /// Default Mirostat learning rate (eta).
    #[arg(
        help_heading = "Sampling defaults",
        long = "mirostat-lr",
        env = "JOSHUA_MIROSTAT_LR"
    )]
    pub mirostat_lr: Option<f32>,
    /// Default Mirostat target entropy (tau).
    #[arg(
        help_heading = "Sampling defaults",
        long = "mirostat-ent",
        env = "JOSHUA_MIROSTAT_ENT"
    )]
    pub mirostat_ent: Option<f32>,
}

impl SamplingArgs {
    pub fn overrides(&self) -> crate::SamplingOverrides {
        crate::SamplingOverrides {
            temperature: self.temp,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            typical_p: self.typical,
            repetition_penalty: self.repeat_penalty,
            repeat_last_n: self.repeat_last_n,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            xtc_probability: self.xtc_probability,
            xtc_threshold: self.xtc_threshold,
            mirostat: self.mirostat,
            mirostat_tau: self.mirostat_ent,
            mirostat_eta: self.mirostat_lr,
        }
    }
}

/// Model-load flags shared by every subcommand that loads a model
/// (`serve`, `run`, `bench`, `ppl`): one definition, so a flag and its
/// help text cannot drift between commands, and one translation into
/// [`EngineOptions`].
#[derive(clap::Args, Debug, Clone)]
pub struct ModelLoadArgs {
    /// Context window size in tokens (prompt + generated) for a model loaded
    /// without its own, fixed at load: it sizes the KV cache and RoPE tables.
    /// With `serve --model-dir`, `POST /v1/models/load` may set each model's
    /// `n_ctx` instead, overriding this default; a request may ask for a
    /// smaller window with `context_window` (or `num_ctx`), never a larger one
    /// than the model was loaded with.
    #[arg(
        help_heading = "Model",
        long,
        env = "JOSHUA_N_CTX",
        default_value_t = 4096
    )]
    pub n_ctx: u32,
    /// Compute backend: auto, cpu, metal, cuda, opencl, vulkan, or sycl.
    /// An explicit GPU request fails the load when the backend is not built
    /// in or is unavailable at runtime.
    #[arg(help_heading = "Model", long, env = "JOSHUA_DEVICE", value_enum, default_value_t = DeviceArg::Auto)]
    pub device: DeviceArg,
    /// Physical-memory backing for the model: off, transparent, huge,
    /// 2mb, 32mb, or 1gb (Linux only for the huge-page modes).  Defaults to
    /// transparent on Linux (best-effort huge pages), off elsewhere.
    #[arg(help_heading = "Memory", long, value_enum, default_value_t = default_huge_pages())]
    pub huge_pages: HugePagesArg,
    /// Require the model to be memory-mappable: a compressed model file
    /// (a gzip/zstd/... stream, or one the filesystem stores compressed)
    /// becomes a load error instead of a warning.
    #[arg(help_heading = "Memory", long, default_value_t = false)]
    pub mmap: bool,
    /// Optimise the mapping for a model far larger than RAM: no readahead,
    /// so pages fault in only as weights are genuinely touched.
    #[arg(
        help_heading = "Memory",
        long,
        env = "JOSHUA_LAZY_WEIGHTS",
        default_value_t = false
    )]
    pub lazy_weights: bool,
    /// Request whole-file prefetch at load (MADV_WILLNEED). The OS may
    /// read only part of the file; this does not guarantee residency.
    /// Defaults to on when the model file fits in RAM; pass
    /// `--prefetch-model=false` to force it off.
    #[arg(help_heading = "Memory", long, env = "JOSHUA_PREFETCH_MODEL", num_args = 0..=1, default_missing_value = "true")]
    pub prefetch_model: Option<bool>,
    /// Prefetch the always-touched weights (embeddings, norms, attention,
    /// routers, shared experts, output) at load and advise random access
    /// on routed experts, so the per-token working set stays resident.
    /// Defaults to on when the model file is larger than RAM; pass
    /// `--pin-hot-weights=false` to force it off.
    #[arg(help_heading = "Memory", long, env = "JOSHUA_PIN_HOT_WEIGHTS", num_args = 0..=1, default_missing_value = "true")]
    pub pin_hot_weights: Option<bool>,
    /// Keep the N most frequently routed experts resident (routing-
    /// frequency LRU; recency as the tie-break).  0 disables.  Wired for
    /// the joshua-native MoE loaders (deepseek2, deepseek4, qwen3moe).
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_PIN_HOT_EXPERTS",
        default_value_t = 0
    )]
    pub pin_hot_experts: usize,
    /// Size the hot-expert cache automatically at load (`auto`), or set a
    /// fixed expert count.  Overrides --pin-hot-experts when given a count.
    #[arg(help_heading = "Placement and caches", long, env = "JOSHUA_EXPERT_CACHE", value_parser = clap::value_parser!(ExpertCacheArg))]
    pub expert_cache: Option<ExpertCacheArg>,
    /// Size the VRAM expert cache. `auto` uses the memory left after dense
    /// weights, headroom, scratch and KV reserves on supported accelerators.
    /// A number sets a fixed MiB budget and, when known, is rejected if it
    /// exceeds the available cache allowance; `0` disables the cache.
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_VRAM_EXPERT_CACHE",
        default_value = "auto"
    )]
    pub vram_expert_cache: ExpertCacheSizeArg,
    /// Place the VRAM expert cache on a separate accelerator from `--device`
    /// (e.g., `--device cuda --expert-cache-device sycl` or `--device sycl --expert-cache-device cuda`).
    /// Defaults to `--device` when omitted.
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_EXPERT_CACHE_DEVICE",
        value_enum
    )]
    pub expert_cache_device: Option<DeviceArg>,
    /// Optional secondary GPU hosting a Tier-2 overflow VRAM expert cache
    /// alongside Tier-1 on `--device` (or `--expert-cache-device`).
    /// Accepts `<backend>` or `<backend>:<ordinal>` (e.g. `sycl`, `cuda:1`);
    /// must be a distinct physical GPU from both `--device` and Tier-1.
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_OVERFLOW_EXPERT_CACHE_DEVICE"
    )]
    pub overflow_expert_cache_device: Option<OverflowDeviceArg>,
    /// Size the Tier-2 overflow VRAM expert cache (`--overflow-expert-cache-device`):
    /// `auto` uses live free VRAM minus reserves on backends that report free
    /// memory (CUDA); a number fixes the MiB budget; `0` disables.
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_OVERFLOW_VRAM_EXPERT_CACHE",
        default_value = "auto"
    )]
    pub overflow_vram_expert_cache: ExpertCacheSizeArg,
    /// Ordering between host RAM and `--overflow-expert-cache-device`:
    /// `auto` probes one expert at load time and puts the faster tier first;
    /// `before-ram` always uses GPU-2 as Tier-2; `after-ram` checks host RAM
    /// first and uses GPU-2 as Tier-3 ahead of disk.
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_OVERFLOW_TIER_ORDER",
        value_enum,
        default_value = "auto"
    )]
    pub overflow_tier_order: OverflowTierOrderArg,
    /// Size the Tier-3 NVMe/SSD expert staging slab (`--ssd-expert-cache`):
    /// a bounded host-RAM slab that `pread(2)`-streams a hot subset of the
    /// routed experts off the SSD (see `NvmeResidency`).  `auto` derives the
    /// host-RAM byte budget from the machine's available RAM at load; a
    /// number is a fixed MiB budget; `0` disables (experts keep their
    /// ordinary host page-cache residency).
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_SSD_EXPERT_CACHE"
    )]
    pub ssd_expert_cache: Option<ExpertCacheSizeArg>,
    /// Cache-aware expert routing (opt-in; changes outputs slightly): on a
    /// near tie, route a decode token to an expert already in the VRAM
    /// expert cache instead of one that would run on the host.  The top-1
    /// pick is never swapped.  No effect without a VRAM expert cache.
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_CACHE_AWARE_ROUTING",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        default_value = "false",
        action = clap::ArgAction::Set,
        value_parser = clap::builder::BoolishValueParser::new()
    )]
    pub cache_aware_routing: bool,
    /// With --cache-aware-routing: how many ranks below the top-k a
    /// resident substitute may come from.
    #[arg(help_heading = "Placement and caches", long, env = "JOSHUA_CACHE_AWARE_WINDOW", default_value_t = 2)]
    pub cache_aware_window: usize,
    /// With --cache-aware-routing: a substitute's router score must be at
    /// least this fraction (0 to 1) of the score of the expert it replaces.
    #[arg(help_heading = "Placement and caches", long, env = "JOSHUA_CACHE_AWARE_MIN_RATIO", default_value_t = 0.75, value_parser = parse_unit_ratio)]
    pub cache_aware_min_ratio: f32,
    /// Storage format of the attention KV cache: f32 (default, exact), f16
    /// (half the memory) or q8 (int8 with per-32-value scales, ~3.6x
    /// smaller).  f16 and q8 change outputs slightly.  Applies to CPU caches
    /// of the qwen, deepseek2 and nemotron loaders; accelerator caches and
    /// DeepSeek V4's own compressed cache stay f32.
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_KV_CACHE_TYPE",
        default_value = "f32",
        value_parser = Named::new(["f32", "f16", "q8"], crate::kv_compress::KvCacheType::from_str)
    )]
    pub kv_cache_type: crate::kv_compress::KvCacheType,
    /// Tokens per prefill chunk (default 1024).  Bounds the per-layer
    /// prefill workspace and sets how many prompt rows each routed expert
    /// sees per matmul; the joshua-native MoE loaders read each layer's
    /// weights once per prefill whatever the chunk.
    #[arg(
        help_heading = "Prefill",
        long,
        env = "JOSHUA_PREFILL_CHUNK",
        default_value_t = 0,
        hide_default_value = true
    )]
    pub prefill_chunk: usize,
    /// Target wall time for one prefill chunk, in milliseconds.  When
    /// non-zero, architectures that prefill chunk by chunk choose each
    /// chunk from an online cost model; `--prefill-chunk` is the ceiling.
    /// 0 (the default) keeps the fixed chunk size.
    #[arg(
        help_heading = "Prefill",
        long,
        env = "JOSHUA_PREFILL_BUDGET_MS",
        default_value_t = 0,
        hide_default_value = true
    )]
    pub prefill_budget_ms: u64,
    /// Speculative token generation: draft up to N tokens per step by
    /// prompt lookup (the continuation of the latest earlier occurrence
    /// of the output's trailing n-gram) and verify them in one forward
    /// pass.  Output is unchanged; repetitive output (code edits, quoted
    /// context, tool-call arguments) decodes in fewer weight sweeps.
    /// `0` (the default) disables it.  Applies to the loaders that can
    /// score every position and roll their KV cache back: the plain-
    /// attention qwen family (qwen, qwen2moe, qwen2vl, qwen3, qwen3moe,
    /// qwen3vl, qwen3vlmoe, chatglm, glm4, glm4moe), the deepseek2 family
    /// (deepseek, deepseek2, glm-dsa — incl. V3 / Kimi-K2 / GLM-5), and
    /// deepseek4 / deepseek41.  Models with recurrent DeltaNet or KDA
    /// layers (qwen3next, qwen3.5, qwen4exp, glm5next, kimi-linear,
    /// kimi-k3) and candle's stock loaders cannot roll their KV cache
    /// back; there the flag is ignored with a warning.
    #[arg(
        help_heading = "Speculative decoding",
        long,
        env = "JOSHUA_SPECULATIVE",
        default_value_t = 0,
        hide_default_value = true
    )]
    pub speculative: usize,
    /// MTP drafting: draft up to N tokens per step (at most 7) with the
    /// model's own NextN / MTP block, which GLM-4.5+ and Qwen3.5/3.6
    /// GGUFs carry, and verify them in one forward pass.  Output is
    /// unchanged.  Replaces --speculative's prompt lookup on a model with
    /// the block and is ignored with a warning on one without.  Every
    /// forward pass also runs through the block (one more layer).  `0`
    /// (the default) disables it and skips loading the block.
    #[arg(
        help_heading = "Speculative decoding",
        long,
        env = "JOSHUA_MTP",
        default_value_t = 0,
        hide_default_value = true
    )]
    pub mtp: usize,
    /// Cached-experts drafting: draft up to N tokens per step (at most 8)
    /// by running this model with only the routed experts it already holds
    /// in fast memory (the VRAM expert cache, or on a host-only model the
    /// experts whose pages are in RAM), and verify them with the full model
    /// in one forward pass.  Output is unchanged.  For MoE models larger than
    /// VRAM or RAM, where a full step waits on expert reads a draft step
    /// skips.  Applies to MoE models on the qwen, deepseek2 and deepseek4
    /// loaders; --draft-model and --mtp take its place.  `0` (the default)
    /// disables it.
    #[arg(
        help_heading = "Speculative decoding",
        long,
        env = "JOSHUA_DRAFT_CACHED",
        default_value_t = 0,
        hide_default_value = true
    )]
    pub draft_cached: usize,
    /// Draft-model speculative decoding: a small GGUF that shares this
    /// model's tokenizer (e.g. Qwen3-0.6B for a Qwen3 MoE) drafts up to
    /// --draft-max tokens per step, verified in one forward pass of this
    /// model.  Greedy output is unchanged; sampled output is verified
    /// against the draft's own distribution, so it is distributed as
    /// plain sampling.  The draft must be an attention-only model of a
    /// joshua-native loader (qwen3, qwen3moe, glm4, deepseek2, …) and
    /// runs on the dense device.  Takes the place of --speculative's
    /// prompt lookup and of --mtp.
    #[arg(
        help_heading = "Speculative decoding",
        long,
        env = "JOSHUA_DRAFT_MODEL"
    )]
    pub draft_model: Option<PathBuf>,
    /// Most draft-model tokens per step (default 4).
    #[arg(
        help_heading = "Speculative decoding",
        long,
        env = "JOSHUA_DRAFT_MAX",
        default_value_t = 0,
        hide_default_value = true
    )]
    pub draft_max: usize,
    /// Lock the always-touched weights into RAM (mlock).  Needs the
    /// process memlock limit to cover the hot set: `LimitMEMLOCK=infinity`
    /// (systemd), `ulimit -l unlimited`, or /etc/security/limits.conf.
    /// On a systemd *user* session the hard limit is inherited from the
    /// login session, so a unit's LimitMEMLOCK alone is silently capped —
    /// apply `sudo prlimit --pid <user manager pid> --memlock=-1:-1` for a
    /// live fix, or re-login.  `=required` fails the load instead of
    /// degrading when the limit is too low; the limit is checked before
    /// any mlock attempt, with one warning naming limit vs required size.
    #[arg(help_heading = "Memory", long, env = "JOSHUA_MLOCK_HOT_WEIGHTS", num_args = 0..=1, default_missing_value = "on", value_enum)]
    pub mlock_hot_weights: Option<MlockArg>,
    /// Cap locked weight pages in MiB when the full dense set exceeds
    /// RAM. Requires --mlock-hot-weights; skips untied input embeddings
    /// and routed experts. Leave RAM for KV state and disk staging.
    #[arg(help_heading = "Memory", long, value_name = "MiB", requires = "mlock_hot_weights",
        value_parser = clap::value_parser!(u64).range(1..=u64::MAX / (1024 * 1024)))]
    pub mlock_weight_budget: Option<u64>,
    /// Where a MoE model's routed experts live on a GPU: `device` uploads
    /// them, `host` keeps them in RAM borrowed from the mapping, `auto`
    /// picks `device` only when the model fits with headroom. Host experts
    /// can still use the VRAM cache; `--vram-expert-cache 0` opts out.
    /// Ignored on the CPU.
    #[arg(help_heading = "Placement and caches", long, env = "JOSHUA_EXPERT_PLACEMENT", default_value = "auto", value_parser = Named::new(["auto", "device", "host"], ExpertPlacement::from_str))]
    pub expert_placement: ExpertPlacement,
    /// GPU memory the model may use, in MiB.  Overrides the probe for the
    /// `--expert-placement auto` decision and the per-GPU session cap;
    /// the way to state the budget on backends without a probe (Metal,
    /// OpenCL) or when sharing the card.
    #[arg(
        help_heading = "Placement and caches",
        long,
        env = "JOSHUA_VRAM_BUDGET"
    )]
    pub vram_budget: Option<u64>,
    /// NPU vendor plugin (a cdylib exporting the joshua_npu_* ABI).
    #[arg(help_heading = "NPU", long, env = "JOSHUA_NPU_PLUGIN")]
    pub npu_plugin: Option<PathBuf>,
    /// Load the NPU plugin in-process instead of the isolated shim
    /// (lower overhead; a plugin crash takes the server down).
    #[arg(help_heading = "NPU", long, default_value_t = false)]
    pub npu_in_process: bool,
    /// Where a DeepSeek-V4.1 model's Engram n-gram tables are resident
    /// (a separate policy from the routed experts): `auto` resolves them
    /// straight from the mmap mapping (disk-pinned) and promotes a working
    /// subset into RAM only when free RAM is ample (>~192 GiB), `ram`
    /// always promotes the working subset into RAM, `disk` always pins
    /// them to storage.  The tables never consume a Tier-1 VRAM or Tier-2
    /// host-slot budget under any tier.
    #[arg(help_heading = "Placement and caches", long, env = "JOSHUA_ENGRAM_TIER", default_value = "auto", value_parser = Named::new(["auto", "ram", "disk"], EngramTier::from_str))]
    pub engram_tier: EngramTier,
    /// Optional standalone PLE / engram GGUF sidecar (e.g.
    /// `Qwen4-35B-A3B-engram-Q8_0.gguf_file`), overriding any
    /// `per_layer_token_embd` table from the primary or split GGUF files.
    #[arg(help_heading = "Placement and caches", long, env = "JOSHUA_PLE_PATH")]
    pub ple: Option<PathBuf>,
    /// Where the dense set (embeddings, norms, attention, routers, shared
    /// experts, output) runs on a GPU: `device` offloads it (right for a
    /// real GPU whose GEMM beats CPU-BLAS), `cpu` keeps it on CPU-BLAS
    /// (right when the accelerator is a weak iGPU / software OpenCL-Vulkan
    /// path that is slower than the CPU), `auto` runs a quick startup probe
    /// and picks by measured throughput.  Ignored on the CPU.
    #[arg(help_heading = "Placement and caches", long, env = "JOSHUA_DENSE_PLACEMENT", default_value = "auto", value_parser = Named::new(["auto", "device", "cpu"], DensePlacement::from_str))]
    pub dense_placement: DensePlacement,
    /// Skip the `--dense auto` startup probe (fast launch).  `auto` then keeps
    /// its historical on-device default, still gated on the dense set fitting
    /// the device memory budget (#176).
    /// Also takes `1`/`0`, `yes`/`no` and `on`/`off`, as the environment
    /// variable always has.
    #[arg(help_heading = "Placement and caches", long, env = "JOSHUA_SKIP_PLACEMENT_BENCH", num_args = 0..=1, default_missing_value = "true", default_value = "false", action = clap::ArgAction::Set, value_parser = clap::builder::BoolishValueParser::new())]
    pub skip_placement_bench: bool,
}

fn parse_unit_ratio(s: &str) -> Result<f32, String> {
    let v: f32 = s.parse().map_err(|e| format!("{e}"))?;
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(format!("{v} is not between 0 and 1"))
    }
}

impl ModelLoadArgs {
    /// The [`EngineOptions`] these flags describe for `model`.  The page-cache
    /// defaults (`--pin-hot-weights`, `--prefetch-model`) depend on the model
    /// file's size, so a server that loads several models calls
    /// [`Self::with_cache_plan`] again per model.
    pub fn engine_options(&self, model: Option<&Path>) -> EngineOptions {
        let (pin_hot_experts, expert_cache_auto) = match self.expert_cache {
            Some(ExpertCacheArg::Auto) => (self.pin_hot_experts, true),
            Some(ExpertCacheArg::Count(n)) => (n, false),
            None => (self.pin_hot_experts, false),
        };
        let vram_cache = match self.vram_expert_cache {
            ExpertCacheSizeArg::Auto => VramExpertCache::Auto,
            ExpertCacheSizeArg::MiB(0) => VramExpertCache::Disabled,
            ExpertCacheSizeArg::MiB(n) => VramExpertCache::Bytes(mib_to_bytes(n as u64)),
        };
        let overflow_vram_cache = match self.overflow_vram_expert_cache {
            ExpertCacheSizeArg::Auto => VramExpertCache::Auto,
            ExpertCacheSizeArg::MiB(0) => VramExpertCache::Disabled,
            ExpertCacheSizeArg::MiB(n) => VramExpertCache::Bytes(mib_to_bytes(n as u64)),
        };
        let ssd_cache = match self.ssd_expert_cache {
            Some(ExpertCacheSizeArg::Auto) => SsdExpertCache::Auto, // engine sizes at load
            Some(ExpertCacheSizeArg::MiB(n)) => SsdExpertCache::Bytes(mib_to_bytes(n as u64)),
            None => SsdExpertCache::Unset, // the engine decides
        };
        let opts = EngineOptions::with_n_ctx(self.n_ctx)
            .backend(self.device.into())
            .huge_pages(self.huge_pages.into())
            .mmap(mmap_mode(self.mmap))
            .lazy_weights(self.lazy_weights)
            .pin_hot_experts(pin_hot_experts)
            .expert_cache_auto(expert_cache_auto)
            .vram_expert_cache(vram_cache)
            .vram_expert_cache_backend(self.expert_cache_device.map(Into::into))
            .overflow_expert_cache_backend(self.overflow_expert_cache_device.map(|a| a.0))
            .overflow_expert_cache(overflow_vram_cache)
            .overflow_tier_order(self.overflow_tier_order.into())
            .ssd_expert_cache(ssd_cache)
            .cache_aware_routing(self.cache_aware_routing.then(|| {
                crate::moe::cache_aware::CacheAwareRouting {
                    window: self.cache_aware_window,
                    min_ratio: self.cache_aware_min_ratio,
                    ..Default::default()
                }
            }))
            .kv_cache_type(self.kv_cache_type)
            .prefill_chunk(self.prefill_chunk)
            .prefill_budget_ms(self.prefill_budget_ms)
            .speculative(speculative_config(self.speculative))
            .mtp(self.mtp)
            .cached_draft(self.draft_cached)
            .draft_model(self.draft_model.clone())
            .draft_max(self.draft_max)
            .mlock_hot_weights(
                self.mlock_hot_weights
                    .map_or(MlockMode::Off, MlockMode::from),
            )
            .mlock_weight_budget(self.mlock_weight_budget.map(mib_to_bytes))
            .expert_placement(self.expert_placement)
            .dense_placement(self.dense_placement)
            .engram_tier(self.engram_tier)
            .ple_path(self.ple.clone())
            .device_memory_budget(self.vram_budget.map(mib_to_bytes))
            .skip_placement_bench(self.skip_placement_bench);
        self.with_cache_plan(opts, model)
    }

    /// Apply the page-cache options for `model`: an explicit
    /// `--pin-hot-weights` / `--prefetch-model` wins, otherwise the choice
    /// follows the model's size against RAM ([`cache_plan`]).  Without a
    /// model both stay off.
    pub fn with_cache_plan(&self, opts: EngineOptions, model: Option<&Path>) -> EngineOptions {
        let (auto_pin, auto_prefetch) =
            model.map_or((false, false), |m| cache_plan(m, self.ple.as_deref()));
        opts.pin_hot_weights(self.pin_hot_weights.unwrap_or(auto_pin))
            .prefetch_whole_model(self.prefetch_model.unwrap_or(auto_prefetch))
    }

    /// The NPU backend `--npu-plugin` names, if any.
    pub fn npu_backend(&self) -> Result<Option<Arc<dyn crate::npu::NpuBackend>>, ServeError> {
        self.npu_plugin
            .as_deref()
            .map(|plugin| npu_backend(plugin, self.npu_in_process))
            .transpose()
    }
}

/// A MiB count from the command line in bytes, saturating rather than
/// wrapping on an absurd value.
pub fn mib_to_bytes(mib: u64) -> u64 {
    mib.saturating_mul(1024 * 1024)
}

/// Why a server could not be set up from its flags.
#[derive(Debug, thiserror::Error)]
pub enum ServeError {
    #[error("this build has no TLS support — rebuild with `cargo build --features tls`")]
    TlsNotBuilt,
    #[error("NPU plugin {path}: {message}")]
    Npu { path: PathBuf, message: String },
    #[error(
        "--model {model} is a directory of models, which is what --model-dir {dir} names; give it once"
    )]
    TwoModelDirectories { model: PathBuf, dir: PathBuf },
    #[error("--model {0} is a directory with no loadable GGUF or SLLM model in it")]
    NoModelInDirectory(PathBuf),
    #[error("--chat-template-file {path}")]
    ChatTemplateFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("--chat-template {value}")]
    ChatTemplateUnreadable {
        value: String,
        #[source]
        source: std::io::Error,
    },
    #[error(
        "--chat-template {value}: not a Jinja template, and not a readable file; built-in template names are not supported"
    )]
    ChatTemplateNotJinja {
        value: String,
        #[source]
        source: std::io::Error,
    },
    #[error("--lora and --lora-scaled apply to the startup model: give --model")]
    LoraNeedsModel,
    #[error("--lora-scaled {path} {scale}: the scale is not a number")]
    LoraScale {
        path: String,
        scale: String,
        #[source]
        source: std::num::ParseFloatError,
    },
    #[error("LoRA adapter {path}")]
    Lora {
        path: PathBuf,
        #[source]
        source: crate::JoshuaError,
    },
    #[error("could not resolve the model path")]
    ModelPath(#[source] std::io::Error),
    #[error("--worker needs JOSHUA_CLUSTER_KEY (64 hex characters)")]
    ClusterKeyMissing,
    #[error(transparent)]
    ClusterKey(#[from] ClusterKeyError),
    #[error("could not load the model")]
    Engine(#[from] crate::JoshuaError),
    #[error("could not serve")]
    Serve(#[source] std::io::Error),
}

/// A `JOSHUA_CLUSTER_KEY` that is not 64 hexadecimal characters.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("JOSHUA_CLUSTER_KEY must contain exactly 64 hexadecimal characters")]
pub struct ClusterKeyError;

/// `joshua serve`'s flags: the OpenAI-compatible HTTP API server.
#[derive(clap::Args, Debug, Clone)]
pub struct ServeArgs {
    /// Path to a GGUF file or SLLM descriptor, or to a directory of models. A
    /// directory is served as --model-dir serves it — every model in it is
    /// listed and selectable by name — and the server starts on the model
    /// it finds there.  Optional with --model-dir, where every model is
    /// loaded by the first request that names it.
    #[arg(
        help_heading = "Server",
        short,
        long,
        env = "JOSHUA_MODEL_PATH",
        required_unless_present = "model_dir"
    )]
    pub model: Option<PathBuf>,
    /// Enable POST /v1/models/load and /v1/models/unload for models in
    /// this directory, which GET /v1/models also lists.  A request selects
    /// one by its listed id, and the first request that names it loads it.
    /// Protect the API with --api-key when it is not bound to localhost.
    #[arg(help_heading = "Server", long, env = "JOSHUA_MODEL_DIR")]
    pub model_dir: Option<PathBuf>,
    /// Model-less workers (`joshua worker`) this controller may place
    /// models on; loads go to all of them unless a request names some
    /// or asks for a local load.  Needs JOSHUA_CLUSTER_KEY.
    #[cfg(feature = "distributed")]
    #[arg(
        help_heading = "Server",
        long = "worker",
        value_delimiter = ',',
        requires = "model_dir"
    )]
    pub workers: Vec<std::net::SocketAddr>,
    /// Address to listen on.  Defaults to localhost; bind `0.0.0.0` only
    /// after enabling `--api-key` and/or TLS, since the API is otherwise
    /// unauthenticated.
    #[arg(help_heading = "Server", short, long, default_value = "127.0.0.1:8080")]
    pub addr: String,
    #[command(flatten)]
    pub load: ModelLoadArgs,
    /// Prefix checkpoints kept per session of a model with recurrent
    /// layers (Qwen3-Next, Qwen3.5, Qwen3.8-Flash-Next, Kimi-Linear):
    /// copies of the running state at each prompt boundary, so an edited
    /// conversation resumes from the latest one instead of re-reading the
    /// whole prompt.  Each costs one copy of that state per pooled
    /// session; 0 turns them off (default 4).
    #[arg(help_heading = "Prompt cache", long, env = "JOSHUA_PREFIX_CHECKPOINTS")]
    pub prefix_checkpoints: Option<usize>,
    /// Host RAM (MiB) for the prefix cache: the state at the end of each
    /// client's system prompt, so a new chat skips re-reading it, and the
    /// state of conversations the warm session pool lets go of, so they
    /// resume without re-reading their history.  Qwen-family and
    /// deepseek2 models.  Default: an eighth of the free RAM at start, at
    /// most 4096; 0 turns it off.
    #[arg(help_heading = "Prompt cache", long, env = "JOSHUA_PREFIX_CACHE_MIB")]
    pub prefix_cache_mib: Option<u64>,
    /// Shortest system prompt (tokens) kept in the prefix cache; a shorter
    /// one is cheaper to read again (default 1024).
    #[arg(
        help_heading = "Prompt cache",
        long,
        env = "JOSHUA_PREFIX_CACHE_ROOT_MIN"
    )]
    pub prefix_cache_root_min: Option<usize>,
    /// Move an `<env>` block (working directory, today's date, as opencode
    /// writes it) out of the system prompt into the first user message, so
    /// a new folder or a new day does not change the system prompt and
    /// the prefix cache still covers it.  The model sees the same lines,
    /// one message later.
    #[arg(help_heading = "Prompt cache", long, env = "JOSHUA_ENV_TO_USER")]
    pub env_to_user: bool,
    /// Whisper model directory to mount at /v1/audio/transcriptions.
    #[arg(help_heading = "Model", long, env = "JOSHUA_WHISPER_MODEL")]
    pub whisper_model: Option<PathBuf>,
    /// Maximum concurrent generations/embeddings; excess requests get a
    /// 503.  Bounds peak memory from concurrent model instances.
    /// Defaults to the machine's parallelism.
    #[arg(help_heading = "Limits", long, env = "JOSHUA_MAX_CONCURRENCY")]
    pub max_concurrency: Option<usize>,
    /// How long a request may wait for a free concurrency slot before a
    /// 503, in milliseconds.  0 (the default) rejects immediately.
    #[arg(
        help_heading = "Limits",
        long,
        env = "JOSHUA_QUEUE_TIMEOUT_MS",
        default_value_t = 0,
        hide_default_value = true
    )]
    pub queue_timeout_ms: u64,
    /// How many requests may wait for a concurrency slot when
    /// --queue-timeout-ms is non-zero (0 selects the built-in default).
    #[arg(
        help_heading = "Limits",
        long,
        env = "JOSHUA_ADMISSION_QUEUE_DEPTH",
        default_value_t = 0,
        hide_default_value = true
    )]
    pub admission_queue_depth: usize,
    /// Hard ceiling on tokens generated per request, capping the
    /// client-supplied max_tokens.  A request without max_tokens (or
    /// with -1) generates until end of sequence or of the context, up to
    /// this ceiling (default 4096).
    #[arg(help_heading = "Limits", long, env = "JOSHUA_MAX_OUTPUT_TOKENS")]
    pub max_output_tokens: Option<u32>,
    /// Let Ollama's `/api/pull` fetch from this host, private networks
    /// and link-local addresses (a registry of your own on the LAN).
    /// Without it a pull reaches public addresses only.
    #[arg(help_heading = "Security", long, env = "JOSHUA_ALLOW_PRIVATE_PULL")]
    pub allow_private_pull: bool,
    /// LoRA adapter (a GGUF from llama.cpp's convert_lora_to_gguf.py) to
    /// load for the startup model at scale 1, as llama-server's
    /// `--lora`.  Repeatable; ids follow the order given, `--lora` first.
    #[arg(help_heading = "LoRA", long, value_name = "FNAME")]
    pub lora: Vec<PathBuf>,
    /// LoRA adapter at a scale of its own (`--lora-scaled FNAME SCALE`).
    #[arg(help_heading = "LoRA", long, num_args = 2, value_names = ["FNAME", "SCALE"])]
    pub lora_scaled: Vec<String>,
    /// Load the adapters at scale 0, to be turned on per request or with
    /// `POST /lora-adapters`.
    #[arg(help_heading = "LoRA", long)]
    pub lora_init_without_apply: bool,
    /// Serve vLLM's `/v1/load_lora_adapter` and `/v1/unload_lora_adapter`,
    /// which load adapters from paths a request names (vLLM's
    /// `VLLM_ALLOW_RUNTIME_LORA_UPDATING`).  Off by default: a request
    /// could make the server read any file it can.
    #[arg(help_heading = "LoRA", long, env = "JOSHUA_ALLOW_RUNTIME_LORA")]
    pub allow_runtime_lora: bool,
    #[command(flatten)]
    pub sampling: SamplingArgs,
    /// Jinja chat template, or a file holding one, to render chats with
    /// instead of the GGUF's own (vLLM's `--chat-template`; llama-server's
    /// built-in template names are not supported).
    #[arg(
        help_heading = "Chat format",
        long,
        env = "JOSHUA_CHAT_TEMPLATE",
        conflicts_with = "chat_template_file"
    )]
    pub chat_template: Option<String>,
    /// Read the --chat-template from this file.
    #[arg(help_heading = "Chat format", long, env = "JOSHUA_CHAT_TEMPLATE_FILE")]
    pub chat_template_file: Option<PathBuf>,
    /// Let requests render with their own `chat_template` (vLLM's
    /// `--trust-request-chat-template`).  A template is code the server
    /// runs, so they are refused with a 400 unless this is set.
    #[arg(
        help_heading = "Chat format",
        long,
        env = "JOSHUA_TRUST_REQUEST_CHAT_TEMPLATE",
        default_value_t = false
    )]
    pub trust_request_chat_template: bool,
    /// Tool-call format to parse model output with, by vLLM's parser
    /// name (hermes, qwen3_coder, llama3_json, pythonic, deepseek_v4,
    /// kimi_k2, glm45, openai, …; an unknown name lists them all).
    /// `auto` detects it from the chat template and the architecture.
    #[arg(help_heading = "Chat format", 
        long,
        env = "JOSHUA_TOOL_CALL_PARSER",
        default_value = "auto",
        value_parser = Named::new(tool_call_parser_names(), crate::tools::ToolCallFormat::parse_override)
    )]
    pub tool_call_parser: ::std::option::Option<crate::tools::ToolCallFormat>,
    /// How chat answers report the model's reasoning when a request does
    /// not say (llama-server's flag): `auto` / `deepseek` in a separate
    /// `reasoning_content` field, `none` inline in `content`, or
    /// `deepseek-legacy` (separate unless streaming).
    #[arg(help_heading = "Chat format", 
        long,
        env = "JOSHUA_REASONING_FORMAT",
        default_value = "auto",
        value_parser = Named::new(["auto", "deepseek", "none", "deepseek-legacy"], crate::reasoning::ReasoningOutput::parse)
    )]
    pub reasoning_format: crate::reasoning::ReasoningOutput,
    /// Require this API key on /v1 routes (Authorization: Bearer <key>
    /// or x-api-key: <key>).  A comma-separated list accepts any key.
    #[arg(help_heading = "Security", long, env = "JOSHUA_API_KEY")]
    pub api_key: Option<String>,
    /// Exact CORS origin(s) allowed to call the API, for example
    /// `https://app.example.com`.  Repeat the flag or comma-separate
    /// values.  Unset keeps the permissive localhost-development policy.
    #[arg(
        help_heading = "Security",
        long,
        env = "JOSHUA_CORS_ORIGINS",
        value_delimiter = ','
    )]
    pub cors_origin: Vec<String>,
    /// Serve HTTPS with this PEM certificate chain (needs --tls-key and
    /// a build with the `tls` cargo feature).
    #[arg(
        help_heading = "Security",
        long,
        env = "JOSHUA_TLS_CERT",
        requires = "tls_key"
    )]
    pub tls_cert: Option<PathBuf>,
    /// PEM private key for --tls-cert.
    #[arg(
        help_heading = "Security",
        long,
        env = "JOSHUA_TLS_KEY",
        requires = "tls_cert"
    )]
    pub tls_key: Option<PathBuf>,
}

/// A server ready to listen: its state and where `--addr` / `--tls-*` ask it
/// to serve.  An embedder may serve `state` on a listener of its own instead.
pub struct PreparedServer {
    pub state: server::AppState,
    pub addr: String,
    pub tls: Option<(PathBuf, PathBuf)>,
}

impl ServeArgs {
    /// Load the startup model (if any) and build the server state these
    /// flags describe.  Blocking: a startup model is loaded here.
    pub fn prepare(self) -> Result<PreparedServer, ServeError> {
        let ServeArgs {
            model,
            model_dir,
            #[cfg(feature = "distributed")]
            workers,
            addr,
            load,
            prefix_checkpoints,
            prefix_cache_mib,
            prefix_cache_root_min,
            env_to_user,
            whisper_model,
            max_concurrency,
            queue_timeout_ms,
            admission_queue_depth,
            max_output_tokens,
            allow_private_pull,
            lora,
            lora_scaled,
            lora_init_without_apply,
            allow_runtime_lora,
            sampling,
            chat_template,
            chat_template_file,
            trust_request_chat_template,
            tool_call_parser,
            reasoning_format,
            api_key,
            cors_origin,
            tls_cert,
            tls_key,
        } = self;
        // Fail fast, before the (potentially slow) model load, when TLS
        // flags are passed to a build compiled without TLS support.
        #[cfg(not(feature = "tls"))]
        if tls_cert.is_some() || tls_key.is_some() {
            return Err(ServeError::TlsNotBuilt);
        }

        // One backend serves the startup model and any loaded later.
        let npu = load.npu_backend()?;
        let (model, model_dir) = serve_targets(model, model_dir)?;
        // Sized from the startup *file*, which `serve_targets` resolves
        // from a directory `--model`; later loads re-plan per model.
        let opts = load
            .engine_options(model.as_deref())
            .queue_timeout_ms(queue_timeout_ms)
            .admission_queue_depth(admission_queue_depth)
            .prefix_checkpoints_opt(prefix_checkpoints)
            .prefix_cache_mib_opt(prefix_cache_mib)
            .prefix_cache_root_min_opt(prefix_cache_root_min)
            .env_to_user(env_to_user)
            .sampling(sampling.overrides())
            .chat_template(chat_template_source(chat_template, chat_template_file)?)
            .trust_request_chat_template(trust_request_chat_template)
            .tool_call_parser(tool_call_parser);
        if let Some(dir) = &model_dir {
            tracing::info!(
                dir = %dir.display(),
                "model directory: every model in it is listed by GET /v1/models and loaded \
                 by the first request that names it"
            );
        }
        // Startup model first, so `opts`/`npu` are still available to it;
        // the registry then names it by the id the inventory lists its file
        // by, which needs the manager.
        if model.is_none() && !(lora.is_empty() && lora_scaled.is_empty()) {
            return Err(ServeError::LoraNeedsModel);
        }
        let engine = match &model {
            Some(model) => {
                let mut engine = Engine::with_options(model, opts.clone())?;
                if let Some(root) = &model_dir {
                    if startup_model_is_managed(engine.is_sllm(), model, root)? {
                        engine = engine.with_model_directory(root)?;
                    }
                }
                if !engine.is_sllm() {
                    if let Some(backend) = &npu {
                        engine = engine.with_npu_backend(Arc::clone(backend));
                    }
                }
                if let Some(max) = max_concurrency {
                    engine = engine.with_max_concurrency(max);
                }
                if let Some(max) = max_output_tokens {
                    engine = engine.with_max_output_tokens(max);
                }
                let scaled = lora_scaled
                    .chunks(2)
                    .map(|pair| {
                        let scale =
                            pair[1]
                                .parse::<f32>()
                                .map_err(|source| ServeError::LoraScale {
                                    path: pair[0].clone(),
                                    scale: pair[1].clone(),
                                    source,
                                })?;
                        Ok((PathBuf::from(&pair[0]), scale))
                    })
                    .collect::<Result<Vec<_>, ServeError>>()?;
                for (path, scale) in lora.iter().map(|p| (p.clone(), 1.0)).chain(scaled) {
                    let scale = if lora_init_without_apply { 0.0 } else { scale };
                    if let Err(source) = engine.load_lora(&path, None, scale) {
                        return Err(ServeError::Lora { path, source });
                    }
                }
                Some(Arc::new(engine))
            }
            None => None,
        };
        let manager = model_dir.map(|model_dir| -> Result<_, ServeError> {
            Ok(server::ModelManager {
                model_dir,
                // Size-based cache defaults are per model; explicit
                // flags still win.
                engine_options: Arc::new(move |path: &Path| {
                    load.with_cache_plan(opts.clone(), Some(path))
                }),
                npu_backend: npu,
                max_concurrency,
                max_output_tokens,
                allow_private_pull,
                #[cfg(feature = "distributed")]
                cluster_key: if workers.is_empty() {
                    None
                } else {
                    Some(cluster_key()?.ok_or(ServeError::ClusterKeyMissing)?)
                },
                #[cfg(feature = "distributed")]
                workers,
            })
        });
        let models = match engine {
            Some(engine) => {
                // The id `/v1/models` lists the startup model's file by, so
                // the list and the served id agree (`a/model.gguf` for a
                // nested file whose stem is shared).
                let id = match (model.as_deref(), manager.as_ref()) {
                    (Some(model), Some(manager)) => {
                        manager.as_ref().ok().and_then(|m| m.inventory_id(model))
                    }
                    _ => None,
                };
                match id {
                    Some(id) => server::ModelRegistry::with_model_named(engine, id),
                    None => server::ModelRegistry::with_model(engine),
                }
            }
            None => server::ModelRegistry::default(),
        };
        let whisper = whisper_model
            .map(crate::whisper::WhisperEngine::new)
            .transpose()?
            .map(Arc::new);
        let state = Arc::new(server::ServerState {
            models,
            manager: manager.transpose()?,
            whisper,
            api_key,
            cors_origins: cors_origin,
            reasoning_format,
            metrics: Arc::new(server::ServerMetrics::default()),
            responses: Default::default(),
            allow_runtime_lora,
        });
        // clap's `requires` rejects one TLS flag without the other.
        let tls = tls_cert.zip(tls_key);
        Ok(PreparedServer { state, addr, tls })
    }

    /// Serve until the listener stops, as `joshua serve` does.
    pub async fn run(self) -> Result<(), ServeError> {
        let PreparedServer { state, addr, tls } = self.prepare()?;
        match tls {
            Some((cert, key)) => {
                #[cfg(feature = "tls")]
                server::serve_with_state_tls(state, &addr, &cert, &key)
                    .await
                    .map_err(ServeError::Serve)?;
                #[cfg(not(feature = "tls"))]
                {
                    let _ = (cert, key, state);
                    unreachable!("rejected in prepare before the model load");
                }
            }
            None => server::serve_with_state(state, &addr)
                .await
                .map_err(ServeError::Serve)?,
        }
        Ok(())
    }
}

/// Load `model` with the shared model-load flags, attaching NPU only to GGUFs.
pub fn load_engine(model: &Path, load: &ModelLoadArgs) -> Result<Engine, ServeError> {
    let mut engine = Engine::with_options(model, load.engine_options(Some(model)))?;
    if !engine.is_sllm() {
        if let Some(backend) = load.npu_backend()? {
            engine = engine.with_npu_backend(backend);
        }
    }
    Ok(engine)
}

/// Translate the `--mmap` flag: passing it makes memory mapping an explicit
/// request, so a model file that cannot be mapped usefully fails the load
/// instead of merely warning.
pub fn mmap_mode(explicit: bool) -> MmapMode {
    if explicit {
        MmapMode::Required
    } else {
        MmapMode::Auto
    }
}

/// The Jinja source `--chat-template` or `--chat-template-file` names.  As
/// in vLLM, a `--chat-template` value is read as a file when one exists;
/// otherwise it is the template itself, and a value without Jinja syntax
/// (`{`, `}` or a newline) is refused rather than rendered as the literal
/// prompt for every chat.
pub fn chat_template_source(
    template: Option<String>,
    file: Option<PathBuf>,
) -> Result<Option<String>, ServeError> {
    if let Some(path) = file {
        return std::fs::read_to_string(&path)
            .map(Some)
            .map_err(|source| ServeError::ChatTemplateFile { path, source });
    }
    let Some(value) = template else {
        return Ok(None);
    };
    match std::fs::read_to_string(&value) {
        Ok(source) => Ok(Some(source)),
        // Something is at the path but cannot be read (a directory, no
        // permission): report it rather than render the path as a template.
        Err(source) if Path::new(&value).exists() => {
            Err(ServeError::ChatTemplateUnreadable { value, source })
        }
        Err(_) if value.contains(['{', '}', '\n']) => Ok(Some(value)),
        Err(source) => Err(ServeError::ChatTemplateNotJinja { value, source }),
    }
}

/// Total physical RAM in bytes; `None` when unreadable.
///
/// Linux reads `/proc/meminfo`; macOS asks `sysctl(3)` for `hw.memsize`
/// (`sysctlbyname` would need a NUL-terminated string, so the MIB route is
/// used).  Other platforms have no detection and return `None`, which simply
/// leaves the page-cache options at their manual defaults.
#[cfg(target_os = "linux")]
pub fn total_ram_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = meminfo.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    let host = kb.checked_mul(1024)?;
    Some(crate::placement::process_memory_limit_bytes().map_or(host, |limit| host.min(limit)))
}

/// macOS: `hw.memsize` via `sysctl(3)` — physical RAM, unlike `hw.physmem`'s
/// legacy 32-bit truncation.
#[cfg(target_os = "macos")]
pub fn total_ram_bytes() -> Option<u64> {
    let mut mib: [libc::c_int; 2] = [libc::CTL_HW, libc::HW_MEMSIZE];
    let mut size: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `mib` names the request, `size`/`len` are a valid out-buffer,
    // and no new-value pointer is passed.
    let rc = unsafe {
        libc::sysctl(
            mib.as_mut_ptr(),
            2,
            (&mut size as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && size > 0).then_some(size)
}

/// Neither Linux nor macOS: no RAM detection.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn total_ram_bytes() -> Option<u64> {
    None
}

/// Size in bytes of the model file (a directory argument is resolved to the
/// `.gguf` inside it, excluding any configured `--ple` sidecar).
pub fn model_file_size(model: &Path, exclude: Option<&Path>) -> Option<u64> {
    if crate::engine::is_sllm_path(model) {
        return None;
    }
    if model.is_file() {
        return model.metadata().ok().map(|m| m.len());
    }
    crate::engine::find_gguf_in_dir_excluding(model, exclude)
        .ok()
        .and_then(|p| p.metadata().ok())
        .map(|m| m.len())
}

/// `--speculative N`: `0` disables, anything else is the draft bound.
pub fn speculative_config(max_draft: usize) -> Option<SpeculativeConfig> {
    (max_draft > 0).then(|| SpeculativeConfig::with_max_draft(max_draft))
}

/// Pure decision behind [`cache_plan`]: given model file size and total RAM,
/// return `(pin_hot_weights, prefetch_whole_model)`.
///
/// A model that fits in RAM is prefetched whole into the page cache at load
/// (the entire file is resident before the first request); a model larger
/// than RAM instead gets the dense/expert split, where only the
/// always-touched ranges are prefetched and the routed experts page in on
/// demand.  When either size is unknown both stay off (manual control).
pub fn cache_plan_for(file: Option<u64>, ram: Option<u64>) -> (bool, bool) {
    match (file, ram) {
        (Some(file), Some(ram)) if file > ram => (true, false),
        (Some(_), Some(_)) => (false, true),
        _ => (false, false),
    }
}

/// What a server starts on and serves, from `--model` and `--model-dir`.
///
/// A `--model` that is a directory names a directory *of* models: the server
/// serves the whole directory, so every model in it is listed and can be
/// selected by name, and starts on the first model the inventory would list.
/// `crate::model_info::first_model` discovers it the way the inventory does
/// (two levels deep, model-on-its-own only), so a directory whose models sit in
/// subdirectories — or beside an adapter — starts too.  Naming it twice
/// (`--model DIR --model-dir DIR`) is the same request; two different
/// directories are ambiguous, so that is an error rather than a silent choice.
pub fn serve_targets(
    model: Option<PathBuf>,
    model_dir: Option<PathBuf>,
) -> Result<(Option<PathBuf>, Option<PathBuf>), ServeError> {
    match (model, model_dir) {
        (Some(path), given) if path.is_dir() => {
            if let Some(dir) = given {
                if dir.canonicalize().ok() != path.canonicalize().ok() {
                    return Err(ServeError::TwoModelDirectories { model: path, dir });
                }
            }
            let startup = crate::model_info::first_model(&path)
                .ok_or_else(|| ServeError::NoModelInDirectory(path.clone()))?;
            Ok((Some(startup), Some(path)))
        }
        (model, dir) => Ok((model, dir)),
    }
}

pub fn startup_model_is_managed(sllm: bool, model: &Path, root: &Path) -> Result<bool, ServeError> {
    if !sllm {
        return Ok(false);
    }
    let root = root.canonicalize().map_err(ServeError::ModelPath)?;
    let model = model.canonicalize().map_err(ServeError::ModelPath)?;
    Ok(model.starts_with(root))
}

/// Auto decisions for the page-cache options, from the model size vs RAM:
/// `(pin_hot_weights, prefetch_whole_model)`.  Logged so operators see which
/// way the auto-resolution went and why.
pub fn cache_plan(model: &Path, exclude: Option<&Path>) -> (bool, bool) {
    let file = model_file_size(model, exclude);
    let ram = total_ram_bytes();
    match cache_plan_for(file, ram) {
        plan @ (true, false) => {
            tracing::info!(
                "page-cache auto: model {:.1} GiB vs RAM {:.1} GiB — model exceeds RAM, \
                 pinning hot weights only",
                file.unwrap_or(0) as f64 / 2f64.powi(30),
                ram.unwrap_or(0) as f64 / 2f64.powi(30),
            );
            plan
        }
        plan @ (false, true) => {
            tracing::info!(
                "page-cache auto: model {:.1} GiB vs RAM {:.1} GiB — prefetching the whole \
                 model into the page cache",
                file.unwrap_or(0) as f64 / 2f64.powi(30),
                ram.unwrap_or(0) as f64 / 2f64.powi(30),
            );
            plan
        }
        _ => {
            tracing::info!(
                "page-cache auto: cannot size model/RAM, leaving prefetch and pinning off"
            );
            (false, false)
        }
    }
}

/// Build the NPU backend for a vendor plugin: process-isolated shim by
/// default, in-process when explicitly requested.
pub fn npu_backend(
    plugin: &std::path::Path,
    in_process: bool,
) -> Result<Arc<dyn crate::npu::NpuBackend>, ServeError> {
    let failed = |message: String| ServeError::Npu {
        path: plugin.to_path_buf(),
        message,
    };
    Ok(if in_process {
        Arc::new(crate::npu::InProcessBackend::load(plugin).map_err(failed)?)
    } else {
        Arc::new(crate::npu::ShimBackend::locate(plugin).map_err(failed)?)
    })
}

/// A `JOSHUA_CLUSTER_KEY` value decoded: exactly 64 hexadecimal characters.
pub fn decode_cluster_key(key: &str) -> Result<Vec<u8>, ClusterKeyError> {
    if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ClusterKeyError);
    }
    (0..64)
        .step_by(2)
        .map(|i| u8::from_str_radix(&key[i..i + 2], 16).map_err(|_| ClusterKeyError))
        .collect()
}

/// `JOSHUA_CLUSTER_KEY`, decoded, when set.
pub fn cluster_key() -> Result<Option<Vec<u8>>, ClusterKeyError> {
    match std::env::var("JOSHUA_CLUSTER_KEY") {
        Ok(key) => decode_cluster_key(&key).map(Some),
        Err(_) => Ok(None),
    }
}

/// `joshua serve`'s flags as a parser of their own (no binary or subcommand
/// name), for [`parse_flags`] and [`catalog`].
#[derive(Parser, Debug)]
#[command(
    name = "joshua serve",
    no_binary_name = true,
    disable_version_flag = true
)]
struct ServeCommand {
    #[command(flatten)]
    args: ServeArgs,
}

/// Parse `joshua serve` flags (without `joshua serve` itself), as the
/// command line would.  With `use_env` false the `JOSHUA_*` environment
/// variables the flags otherwise fall back to are ignored, so a program that
/// embeds the server gets exactly the flags it passes, whatever its own
/// environment holds.
pub fn parse_flags<I, T>(flags: I, use_env: bool) -> Result<ServeArgs, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let mut command = ServeCommand::command();
    if !use_env {
        command = command.mut_args(|arg| arg.env(None::<&'static str>));
    }
    let matches = command.try_get_matches_from(flags)?;
    Ok(ServeCommand::from_arg_matches(&matches)?.args)
}

/// What one `joshua serve` flag takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueKind {
    /// A switch: present or absent (`--mmap`).
    Switch,
    /// One value (`--n-ctx 8192`).
    Value,
    /// A value that may be left out (`--prefetch-model` means
    /// `--prefetch-model=true`); a value is always given as `--flag=value`.
    OptionalValue,
    /// Several values at once (`--lora-scaled FNAME SCALE`).
    Values,
}

/// One allowed value of a flag that takes a fixed set.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ChoiceSpec {
    pub name: String,
    #[serde(default)]
    pub help: Option<String>,
    /// The cargo feature a build needs for this value to work
    /// (`--device cuda` needs `cuda`).
    #[serde(default)]
    pub feature: Option<String>,
}

/// One `joshua serve` flag, described from its definition.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OptionSpec {
    /// The long flag without its dashes (`n-ctx`).
    pub name: String,
    /// The `--help` section it is listed under.
    #[serde(default)]
    pub heading: Option<String>,
    /// One-paragraph help.
    pub help: String,
    /// The whole help text, when it is longer than `help`.
    #[serde(default)]
    pub long_help: Option<String>,
    pub kind: ValueKind,
    /// How many values one use takes (2 for `--lora-scaled`).
    pub values_per_use: usize,
    /// The flag may be given more than once (or comma-separated where
    /// [`OptionSpec::delimiter`] is set).
    pub repeatable: bool,
    #[serde(default)]
    pub delimiter: Option<char>,
    #[serde(default)]
    pub value_names: Vec<String>,
    /// Allowed values, when the flag takes a fixed set.
    #[serde(default)]
    pub choices: Vec<ChoiceSpec>,
    /// The value used when the flag is absent.
    #[serde(default)]
    pub defaults: Vec<String>,
    /// The environment variable `joshua serve` reads it from.
    #[serde(default)]
    pub env: Option<String>,
    /// The cargo feature a build needs for this flag to work.
    #[serde(default)]
    pub feature: Option<String>,
}

/// A cargo feature of the `joshua` crate.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FeatureSpec {
    pub name: String,
    /// What it adds.
    pub summary: String,
    /// What a build with it needs beyond a Rust toolchain, if anything.
    #[serde(default)]
    pub needs: Option<String>,
    /// Whether this build has it.
    pub enabled: bool,
}

/// Every `joshua serve` flag and every cargo feature, for a settings UI:
/// what `joshua options --json` prints.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Catalog {
    /// This build's crate version.
    pub version: String,
    pub features: Vec<FeatureSpec>,
    pub options: Vec<OptionSpec>,
}

/// The cargo features of the `joshua` crate, in `Cargo.toml` order, and
/// whether this build has each.
pub fn features() -> Vec<FeatureSpec> {
    let feature = |name: &str, enabled: bool, summary: &str, needs: Option<&str>| FeatureSpec {
        name: name.to_owned(),
        summary: summary.to_owned(),
        needs: needs.map(str::to_owned),
        enabled,
    };
    vec![
        feature(
            "pull",
            cfg!(feature = "pull"),
            "Ollama `/api/pull` from registries and https:// URLs",
            None,
        ),
        feature(
            "cuda",
            cfg!(feature = "cuda"),
            "NVIDIA CUDA accelerator (--device cuda)",
            Some("the NVIDIA CUDA toolkit at build time"),
        ),
        feature(
            "metal",
            cfg!(feature = "metal"),
            "Apple Metal accelerator (--device metal)",
            Some("macOS"),
        ),
        feature(
            "opencl",
            cfg!(feature = "opencl"),
            "OpenCL accelerator (--device opencl)",
            Some("a system libOpenCL at link time"),
        ),
        feature(
            "vulkan",
            cfg!(feature = "vulkan"),
            "Vulkan accelerator (--device vulkan)",
            Some("a Vulkan loader and driver at run time only"),
        ),
        feature(
            "sycl",
            cfg!(feature = "sycl"),
            "SYCL accelerator (--device sycl)",
            Some("an Intel oneAPI / SYCL toolchain"),
        ),
        feature(
            "tls",
            cfg!(feature = "tls"),
            "HTTPS serving (--tls-cert / --tls-key)",
            Some("a C compiler (the ring crypto provider)"),
        ),
        feature(
            "distributed",
            cfg!(feature = "distributed"),
            "Experimental multi-machine placement (--worker, joshua worker)",
            None,
        ),
    ]
}

/// The names of the cargo features this build has.
pub fn build_features() -> Vec<String> {
    features()
        .into_iter()
        .filter(|f| f.enabled)
        .map(|f| f.name)
        .collect()
}

/// A value parser that keeps a type's own parsing (aliases, error text)
/// and tells clap the canonical names, so help and [`catalog`] list them.
#[derive(Clone)]
struct Named<F> {
    names: Vec<&'static str>,
    parse: F,
}

impl<F> Named<F> {
    fn new(names: impl IntoIterator<Item = &'static str>, parse: F) -> Self {
        Self { names: names.into_iter().collect(), parse }
    }
}

impl<T, E, F> clap::builder::TypedValueParser for Named<F>
where
    T: Clone + Send + Sync + 'static,
    E: std::fmt::Display,
    F: Fn(&str) -> Result<T, E> + Clone + Send + Sync + 'static,
{
    type Value = T;

    fn parse_ref(
        &self,
        cmd: &clap::Command,
        arg: Option<&clap::Arg>,
        value: &std::ffi::OsStr,
    ) -> Result<T, clap::Error> {
        let text = clap::builder::StringValueParser::new().parse_ref(cmd, arg, value)?;
        (self.parse)(&text).map_err(|reason| {
            let flag = arg.map_or_else(|| "value".to_owned(), |a| a.to_string());
            clap::Error::raw(
                clap::error::ErrorKind::InvalidValue,
                format!("invalid value '{text}' for '{flag}': {reason}\n"),
            )
            .with_cmd(cmd)
        })
    }

    fn possible_values(
        &self,
    ) -> Option<Box<dyn Iterator<Item = clap::builder::PossibleValue> + '_>> {
        Some(Box::new(self.names.iter().map(|&name| clap::builder::PossibleValue::new(name))))
    }
}

/// `--tool-call-parser` names: `auto` and every format's canonical name.
fn tool_call_parser_names() -> Vec<&'static str> {
    std::iter::once("auto").chain(crate::tools::ToolCallFormat::names()).collect()
}

/// The cargo feature a flag needs, beyond those every build has.
fn option_feature(name: &str) -> Option<&'static str> {
    match name {
        "tls-cert" | "tls-key" => Some("tls"),
        "worker" => Some("distributed"),
        "allow-private-pull" => Some("pull"),
        _ => None,
    }
}

/// The cargo feature a `--device` value needs.
fn device_feature(value: &str) -> Option<&'static str> {
    match value {
        "cuda" | "metal" | "opencl" | "vulkan" | "sycl" => Some(match value {
            "cuda" => "cuda",
            "metal" => "metal",
            "opencl" => "opencl",
            "vulkan" => "vulkan",
            _ => "sycl",
        }),
        _ => None,
    }
}

/// Describe every `joshua serve` flag of this build, from the same
/// definition the command line parses.
pub fn catalog() -> Catalog {
    let mut command = ServeCommand::command();
    command.build();
    let text = |s: &std::ffi::OsStr| s.to_string_lossy().into_owned();
    let options = command
        .get_arguments()
        .filter(|arg| !arg.is_hide_set())
        .filter_map(|arg| {
            let name = arg.get_long()?.to_owned();
            if name == "help" {
                return None;
            }
            // A `bool` flag with an optional value (`--x` or `--x=false`)
            // counts as taking one: only a pure switch cannot say `false`.
            let range = arg.get_num_args().unwrap_or_default();
            let takes_values = arg.get_action().takes_values() && range.max_values() > 0;
            let kind = if !takes_values {
                ValueKind::Switch
            } else if range.min_values() == 0 {
                ValueKind::OptionalValue
            } else if range.max_values() > 1 && range.max_values() == range.min_values() {
                ValueKind::Values
            } else {
                ValueKind::Value
            };
            let values_per_use = if kind == ValueKind::Values {
                range.min_values()
            } else {
                usize::from(takes_values)
            };
            let help = arg.get_help().map(|h| h.to_string()).unwrap_or_default();
            let long_help = arg
                .get_long_help()
                .map(|h| h.to_string())
                .filter(|long| *long != help);
            let choices = if takes_values {
                arg.get_possible_values()
                    .into_iter()
                    .filter(|v| !v.is_hide_set())
                    .map(|v| ChoiceSpec {
                        name: v.get_name().to_owned(),
                        help: v.get_help().map(|h| h.to_string()),
                        feature: (name == "device")
                            .then(|| device_feature(v.get_name()))
                            .flatten()
                            .map(str::to_owned),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Some(OptionSpec {
                heading: arg.get_help_heading().map(str::to_owned),
                help,
                long_help,
                kind,
                values_per_use,
                repeatable: matches!(arg.get_action(), clap::ArgAction::Append),
                delimiter: arg.get_value_delimiter(),
                value_names: arg
                    .get_value_names()
                    .map(|names| names.iter().map(|n| n.to_string()).collect())
                    .unwrap_or_default(),
                choices,
                defaults: arg.get_default_values().iter().map(|v| text(v)).collect(),
                env: arg.get_env().map(text),
                feature: option_feature(&name).map(str::to_owned),
                name,
            })
        })
        .collect();
    Catalog {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        features: features(),
        options,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_parse_as_the_command_line_does_and_can_ignore_the_environment() {
        let args = parse_flags(
            [
                "--model-dir",
                "/models",
                "--n-ctx",
                "8192",
                "--temp",
                "0.5",
                "--mmap",
            ],
            false,
        )
        .unwrap();
        assert_eq!(args.model_dir.as_deref(), Some(Path::new("/models")));
        assert_eq!(args.load.n_ctx, 8192);
        assert!(args.load.mmap);
        assert_eq!(args.sampling.temp, Some(0.5));
        assert!(parse_flags(["--n-ctx", "many", "--model-dir", "/m"], false).is_err());

        // Only this test reads this variable.
        std::env::set_var("JOSHUA_ADMISSION_QUEUE_DEPTH", "7");
        let without = parse_flags(["--model-dir", "/m"], false).unwrap();
        let with = parse_flags(["--model-dir", "/m"], true).unwrap();
        std::env::remove_var("JOSHUA_ADMISSION_QUEUE_DEPTH");
        assert_eq!(without.admission_queue_depth, 0);
        assert_eq!(with.admission_queue_depth, 7);
    }

    #[test]
    fn the_catalog_describes_every_serve_flag() {
        let catalog = catalog();
        let flags: Vec<String> = ServeCommand::command()
            .get_arguments()
            .filter(|a| !a.is_hide_set())
            .filter_map(|a| a.get_long().map(str::to_owned))
            .filter(|n| n != "help")
            .collect();
        let named: Vec<&str> = catalog.options.iter().map(|o| o.name.as_str()).collect();
        assert_eq!(named, flags);
        for option in &catalog.options {
            assert!(option.heading.is_some(), "--{} has no heading", option.name);
            assert!(!option.help.is_empty(), "--{} has no help", option.name);
        }
        let find = |name: &str| catalog.options.iter().find(|o| o.name == name).unwrap();
        assert_eq!(find("mmap").kind, ValueKind::Switch);
        assert_eq!(find("n-ctx").kind, ValueKind::Value);
        assert_eq!(find("n-ctx").defaults, ["4096"]);
        assert_eq!(find("n-ctx").env.as_deref(), Some("JOSHUA_N_CTX"));
        let prefetch = find("prefetch-model");
        assert_eq!(prefetch.kind, ValueKind::OptionalValue);
        assert!(prefetch.choices.iter().any(|c| c.name == "false"));
        // A `bool` flag that can say `false` is not a bare switch.
        let skip = find("skip-placement-bench");
        assert_eq!(skip.kind, ValueKind::OptionalValue);
        assert!(skip.choices.iter().any(|c| c.name == "false"));
        // Flags whose own parsers take a fixed set list it.
        let names = |name: &str| -> Vec<String> {
            find(name).choices.iter().map(|c| c.name.clone()).collect()
        };
        assert_eq!(names("expert-placement"), ["auto", "device", "host"]);
        assert_eq!(names("dense-placement"), ["auto", "device", "cpu"]);
        assert_eq!(names("engram-tier"), ["auto", "ram", "disk"]);
        assert!(names("reasoning-format").contains(&"none".to_owned()));
        let parsers = names("tool-call-parser");
        assert_eq!(parsers[0], "auto");
        assert!(parsers.contains(&"hermes".to_owned()));
        let scaled = find("lora-scaled");
        assert_eq!((scaled.kind, scaled.values_per_use), (ValueKind::Values, 2));
        assert!(scaled.repeatable);
        assert_eq!(find("cors-origin").delimiter, Some(','));
        let device = find("device");
        let cuda = device.choices.iter().find(|c| c.name == "cuda").unwrap();
        assert_eq!(cuda.feature.as_deref(), Some("cuda"));
        assert_eq!(
            device
                .choices
                .iter()
                .find(|c| c.name == "cpu")
                .unwrap()
                .feature,
            None
        );
        assert_eq!(find("tls-cert").feature.as_deref(), Some("tls"));
        assert_eq!(
            catalog.options.iter().any(|o| o.name == "worker"),
            cfg!(feature = "distributed")
        );
        // Every feature a flag or value names is one the catalog lists.
        let features: Vec<&str> = catalog.features.iter().map(|f| f.name.as_str()).collect();
        for option in &catalog.options {
            let named = option
                .feature
                .iter()
                .chain(option.choices.iter().flat_map(|c| &c.feature));
            for feature in named {
                assert!(features.contains(&feature.as_str()), "{feature}");
            }
        }
        assert_eq!(
            build_features(),
            catalog
                .features
                .iter()
                .filter(|f| f.enabled)
                .map(|f| f.name.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_placement_bench_switch_takes_the_values_its_variable_always_did() {
        let parse = |flag: &str| {
            parse_flags(["--model-dir", "/m", flag], false)
                .unwrap_or_else(|e| panic!("{flag}: {e}"))
                .load
                .skip_placement_bench
        };
        assert!(parse("--skip-placement-bench"));
        assert!(parse("--skip-placement-bench=1"));
        assert!(parse("--skip-placement-bench=true"));
        assert!(!parse("--skip-placement-bench=0"));
        assert!(!parse("--skip-placement-bench=false"));
        // Aliases the types' own parsers accept still parse.
        let args = parse_flags(["--model-dir", "/m", "--expert-placement=gpu"], false).unwrap();
        assert_eq!(args.load.expert_placement, ExpertPlacement::Device);
        assert!(parse_flags(["--model-dir", "/m", "--engram-tier=nope"], false).is_err());
    }

    #[test]
    fn cache_aware_routing_is_off_by_default_and_opts_in() {
        let load = |extra: &[&str]| {
            let mut argv = vec!["--model-dir", "/m"];
            argv.extend_from_slice(extra);
            parse_flags(argv, false).unwrap().load.engine_options(None).cache_aware_routing
        };
        assert_eq!(load(&[]), None);
        let on = load(&["--cache-aware-routing", "--cache-aware-window", "4", "--cache-aware-min-ratio", "0.5"])
            .expect("--cache-aware-routing turns it on");
        assert_eq!((on.window, on.min_ratio, on.keep), (4, 0.5, 1));
        assert_eq!(load(&["--cache-aware-routing=0"]), None);
        assert!(parse_flags(["--model-dir", "/m", "--cache-aware-min-ratio", "1.5"], false).is_err());
        // The bare switch never swallows a positional that follows it (the
        // prompt of `joshua run`).
        #[derive(Parser)]
        struct RunLike {
            #[command(flatten)]
            load: ModelLoadArgs,
            prompt: String,
        }
        let run = RunLike::try_parse_from(["run", "--cache-aware-routing", "Tell me a joke"]).unwrap();
        assert!(run.load.cache_aware_routing);
        assert_eq!(run.prompt, "Tell me a joke");
    }

    #[test]
    fn kv_cache_type_defaults_to_f32_and_parses() {
        use crate::kv_compress::KvCacheType;
        let load = |extra: &[&str]| {
            let mut argv = vec!["--model-dir", "/m"];
            argv.extend_from_slice(extra);
            parse_flags(argv, false).map(|a| a.load.engine_options(None).kv_cache_type)
        };
        assert_eq!(load(&[]).unwrap(), KvCacheType::F32);
        assert_eq!(load(&["--kv-cache-type", "q8"]).unwrap(), KvCacheType::Q8);
        assert_eq!(load(&["--kv-cache-type=f16"]).unwrap(), KvCacheType::F16);
        assert!(load(&["--kv-cache-type", "q4"]).is_err());
        use clap::Args;
        let cmd = ModelLoadArgs::augment_args(clap::Command::new("t"));
        let arg = cmd.get_arguments().find(|a| a.get_long() == Some("kv-cache-type")).unwrap();
        let names: Vec<String> = arg.get_possible_values().iter().map(|v| v.get_name().to_owned()).collect();
        assert_eq!(names, ["f32", "f16", "q8"]);
    }

    #[test]
    fn overflow_expert_cache_flags_parse() {
        use crate::engine::DeviceSelector;
        let args = parse_flags(
            [
                "--model-dir",
                "/m",
                "--overflow-expert-cache-device",
                "sycl",
                "--overflow-vram-expert-cache",
                "12288",
            ],
            false,
        )
        .unwrap();
        let opts = args.load.engine_options(None);
        assert_eq!(
            opts.overflow_expert_cache_backend,
            Some(DeviceSelector {
                backend: ComputeBackend::Sycl,
                ordinal: None,
            })
        );
        assert_eq!(
            opts.overflow_expert_cache,
            VramExpertCache::Bytes(12288 * 1024 * 1024)
        );
        let ord = parse_flags(
            ["--model-dir", "/m", "--overflow-expert-cache-device", "cuda:1"],
            false,
        )
        .unwrap()
        .load
        .engine_options(None);
        assert_eq!(
            ord.overflow_expert_cache_backend,
            Some(DeviceSelector {
                backend: ComputeBackend::Cuda,
                ordinal: Some(1),
            })
        );
        let bare = parse_flags(
            ["--model-dir", "/m", "--overflow-expert-cache-device", "cuda"],
            false,
        )
        .unwrap()
        .load
        .engine_options(None);
        assert_eq!(
            bare.overflow_expert_cache_backend,
            Some(DeviceSelector {
                backend: ComputeBackend::Cuda,
                ordinal: None,
            })
        );
        let metal_bare = parse_flags(
            ["--model-dir", "/m", "--overflow-expert-cache-device", "metal"],
            false,
        )
        .unwrap()
        .load
        .engine_options(None);
        assert_eq!(
            metal_bare.overflow_expert_cache_backend,
            Some(DeviceSelector {
                backend: ComputeBackend::Metal,
                ordinal: None,
            })
        );
        let metal_ord = parse_flags(
            [
                "--model-dir",
                "/m",
                "--overflow-expert-cache-device",
                "metal:1",
            ],
            false,
        )
        .unwrap()
        .load
        .engine_options(None);
        assert_eq!(
            metal_ord.overflow_expert_cache_backend,
            Some(DeviceSelector {
                backend: ComputeBackend::Metal,
                ordinal: Some(1),
            })
        );
        assert!(parse_flags(
            ["--model-dir", "/m", "--overflow-expert-cache-device", "cuda:abc"],
            false,
        )
        .is_err());
        assert!(parse_flags(
            ["--model-dir", "/m", "--overflow-expert-cache-device", "cuda:"],
            false,
        )
        .is_err());
        let disabled = parse_flags(
            ["--model-dir", "/m", "--overflow-vram-expert-cache", "0"],
            false,
        )
        .unwrap()
        .load
        .engine_options(None);
        assert_eq!(disabled.overflow_expert_cache, VramExpertCache::Disabled);
        assert_eq!(
            disabled.overflow_tier_order,
            crate::placement::OverflowTierOrder::Auto
        );
        for (flag, want) in [
            ("auto", crate::placement::OverflowTierOrder::Auto),
            ("before-ram", crate::placement::OverflowTierOrder::BeforeRam),
            ("after-ram", crate::placement::OverflowTierOrder::AfterRam),
        ] {
            let parsed = parse_flags(
                ["--model-dir", "/m", "--overflow-tier-order", flag],
                false,
            )
            .unwrap()
            .load
            .engine_options(None);
            assert_eq!(parsed.overflow_tier_order, want, "--overflow-tier-order {flag}");
        }
    }

    #[test]
    fn huge_pages_32mb_parses_all_aliases() {
        for flag in ["32mb", "32m", "32mib"] {
            let args = parse_flags(["--model-dir", "/m", "--huge-pages", flag], false)
                .unwrap_or_else(|e| panic!("--huge-pages {flag}: {e}"));
            assert_eq!(args.load.huge_pages, HugePagesArg::ThirtyTwoMb);
            let mapped: HugePages = args.load.huge_pages.into();
            assert_eq!(mapped, HugePages::Explicit(PageSize::ThirtyTwoMiB));
        }
    }

    #[test]
    fn every_listed_default_and_choice_parses() {
        let catalog = catalog();
        for option in &catalog.options {
            if option.kind == ValueKind::Switch || option.feature.is_some() {
                continue;
            }
            // Flags that only make sense beside another one.
            let companion: &[&str] = match option.name.as_str() {
                "mlock-weight-budget" => &["--mlock-hot-weights"],
                _ => &[],
            };
            let values = option
                .defaults
                .iter()
                .chain(option.choices.iter().map(|c| &c.name));
            for value in values {
                let flag = format!("--{}={value}", option.name);
                let mut flags = vec!["--model-dir".to_owned(), "/m".to_owned(), flag.clone()];
                flags.extend(companion.iter().map(|s| s.to_string()));
                parse_flags(&flags, false).unwrap_or_else(|e| panic!("{flag}: {e}"));
            }
        }
    }
}
