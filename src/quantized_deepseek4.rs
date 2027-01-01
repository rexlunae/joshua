//! Pure-Rust quantized loader for the `deepseek4` GGUF architecture.
//!
//! DeepSeek-V4 ("DSV4") is the successor to DeepSeek-V2/V3.  It keeps MLA and
//! fine-grained MoE, and adds three features on top:
//!
//! * **Hyper-Connections (HC).**  The residual stream is expanded to
//!   `hc_mult` parallel copies.  Every block first mixes the copies down to a
//!   single stream (`hc_pre`), runs the attention / MoE body on that single
//!   stream, then re-expands to `hc_mult` copies (`hc_post`).  The mixing
//!   weights come from a learned per-token `hc_*_fn` linear map, and the
//!   combination matrix is made doubly-stochastic by a Sinkhorn iteration.
//! * **KV compression.**  Layers alternate between a pure sliding-window
//!   attention (ratio 0), a learned *compressor* with ratio 4 (the
//!   "CSA" layers), and a learned compressor with ratio 128 (the "HCA"
//!   layers).  The compressor is a gated pooling over `ratio` consecutive
//!   tokens: `softmax(wgate·x + ape) · (wkv·x)`.
//! * **Sparse attention via an indexer.**  The ratio-4 layers select the
//!   `index_topk` best compressed KV positions for each query using a learned
//!   *Lightning Indexer*: a low-rank Q, a Hadamard-rotated compressed KV, a
//!   ReLU bilinear score with a causal mask, and a top-k pick.  Only those
//!   rows plus the sliding window participate in attention.
//!
//! The model also has a "parallel head": the final hidden state is first
//! collapsed from `hc_mult` copies into one via `output_hc_*` weights (a
//! sigmoid gate over a RMS-normalized `hc_mult·d` vector), then the output
//! matrix produces logits.
//!
//! Like [`crate::quantized_deepseek2`], experts are sliced from the 3-D
//! quantized expert tensors (no dequantization) so a 162 B MoE keeps its
//! on-disk footprint, and activations run in f32 on the CPU.
//!
//! Reference: DeepSeek-V4 official modeling code (`.py`) and llama.cpp's
//! `llama_model_deepseek4` (`/tmp/deepseek4.cpp`, `/tmp/kv-dsv4.cpp`).

use std::borrow::Cow;
use std::io::{Read, Seek};
use std::sync::Arc;

use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Result, Tensor, D};
use crate::precise::{sigmoid, silu, softmax};
use candle_transformers::quantized_nn::RmsNorm;

use crate::gguf_ext::GgufHeader;
use crate::mhc::{collapse as hc_collapse, post as hc_post, rms_rows, HcMix, HyperConnection};
use crate::gguf_meta::Meta;
use crate::ngram::grouped_rms;
use crate::yarn::YarnConfig;
use crate::raw_block::RawBlock;

const CSA_RATIO: usize = 4;
/// Hard cap on the KV context (and rope tables) per model instance.
const KV_CAP: usize = 262_144;
/// Minimum prompt length for the layer-ahead expert prefetch to engage
/// (shorter prompts don't justify streaming whole layers).
const PREFETCH_AHEAD_MIN: usize = 8;

/// Parsed `deepseek4` / `deepseek41` hyper-parameters.
struct Config {
    /// DeepSeek-V4.1 (`deepseek41`): lagged hyper-connection pre-mix with no
    /// learned head, shared compressed streams, no per-head q norm, engram.
    v41: bool,
    engram: Option<EngramConfig>,
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    rms_eps: f64,
    // MLA dims.
    head_dim: usize,
    rope_head_dim: usize,
    nope_head_dim: usize,
    // Compression / indexer.
    compress_ratios: Vec<usize>,
    compress_rope_base: f32,
    window_size: usize,
    index_n_head: usize,
    index_head_dim: usize,
    index_topk: usize,
    // Output grouping.
    o_groups: usize,
    o_lora_rank: usize,
    // Hyper-Connections.
    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f64,
    // MoE.
    n_expert: usize,
    n_expert_used: usize,
    n_expert_shared: usize,
    n_hash_layer: usize,
    expert_weights_scale: f64,
    swiglu_clamp: Vec<f64>, // per-layer clamp for gate/up
    swiglu_clamp_shexp: Vec<f64>,
    // RoPE (YaRN).
    rope_theta: f32,
    context_length: usize,
    yarn: Option<YarnConfig>,
}

/// Only the real-model signature qualified on B50 enters the automatic
/// precision contract. Explicit diagnostic flags keep their existing meaning.
fn validated_vulkan_device(
    ct: &gguf_file::Content,
    cfg: &Config,
    device: &Device,
    n_ctx: usize,
    mapped: bool,
    cache_bytes: u64,
) -> Result<Device> {
    #[cfg(all(feature = "vulkan", target_arch = "x86_64"))]
    if candle_core::vulkan_backend::VALIDATED_B50_PRECISE_MATH
        && qualified_precision_workload(n_ctx, mapped, cache_bytes)
        && crate::simd::simd_level().is_avx512()
        && candle_core::vulkan_backend::kernels::native_enabled()
        && ![
            "JOSHUA_CPU_DOT_F64",
            "JOSHUA_VULKAN_DOT_F64",
            "JOSHUA_VULKAN_RMS_F64",
            "JOSHUA_VULKAN_COMPENSATED_DOT",
            "JOSHUA_VULKAN_FUSED_MHC",
        ]
        .iter()
        .any(|k| std::env::var_os(k).is_some())
    {
        if let Device::Vulkan(d) = device {
            if d.adapter_id() == (0x8086, 0xE212)
                && d.supports_precise_math()
                && matches!(
                    d.limits().qgemv,
                    candle_core::vulkan_backend::kernels::Qgemv::CubeClProduction
                        | candle_core::vulkan_backend::kernels::Qgemv::SubgroupInt8
                )
                && qualified_precision_signature(ct, cfg)
            {
                tracing::info!("deepseek41: validated B50 precision kernels (context {n_ctx})");
                return Ok(Device::Vulkan(d.with_precise_math()?));
            }
        }
    }
    let _ = (ct, cfg, n_ctx, mapped, cache_bytes);
    Ok(device.clone())
}

#[cfg(any(all(feature = "vulkan", target_arch = "x86_64"), test))]
fn qualified_precision_workload(n_ctx: usize, mapped: bool, cache_bytes: u64) -> bool {
    mapped && cache_bytes == 0 && n_ctx > 0 && n_ctx <= 249
}

#[cfg(any(all(feature = "vulkan", target_arch = "x86_64"), test))]
fn qualified_precision_signature(ct: &gguf_file::Content, cfg: &Config) -> bool {
    if !(cfg.v41
        && cfg.engram.is_some()
        && cfg.n_layer == 40
        && cfg.n_head == 64
        && cfg.head_dim == 512
        && cfg.rope_head_dim == 64
        && cfg.hc_mult == 4
        && cfg.hc_sinkhorn_iters == 20
        && cfg.n_expert == 272
        && cfg.n_expert_used == 6
        && cfg.o_groups == 8)
    {
        return false;
    }
    let tensor = |name: &str, dtype: GgmlDType, dims: &[usize]| {
        ct.tensor_infos
            .get(name)
            .is_some_and(|v| v.ggml_dtype == dtype && v.shape.dims() == dims)
    };
    if !tensor("token_embd.weight", GgmlDType::F16, &[129280, 5120])
        || !tensor("output_norm.weight", GgmlDType::F32, &[5120])
        || !tensor("output.weight", GgmlDType::Q8_0, &[129280, 5120])
    {
        return false;
    }
    (0..40).all(|i| {
        let p = format!("blk.{i}");
        [
            ("attn_q_a.weight", GgmlDType::Q8_0, vec![1280, 5120]),
            ("attn_q_b.weight", GgmlDType::Q8_0, vec![32768, 1280]),
            ("attn_kv.weight", GgmlDType::Q8_0, vec![512, 5120]),
            ("attn_output_a.weight", GgmlDType::Q8_0, vec![8192, 4096]),
            ("attn_output_b.weight", GgmlDType::Q8_0, vec![5120, 8192]),
            ("hc_attn_fn.weight", GgmlDType::Q2K, vec![24, 20480]),
            ("hc_ffn_fn.weight", GgmlDType::Q2K, vec![24, 20480]),
            ("ffn_gate_shexp.weight", GgmlDType::Q4K, vec![2304, 5120]),
            ("ffn_up_shexp.weight", GgmlDType::Q4K, vec![2304, 5120]),
            ("ffn_down_shexp.weight", GgmlDType::Q8_0, vec![5120, 2304]),
            ("ffn_gate_inp.weight", GgmlDType::F16, vec![272, 5120]),
            (
                "ffn_gate_exps.weight",
                GgmlDType::Q4K,
                vec![272, 2304, 5120],
            ),
            ("ffn_up_exps.weight", GgmlDType::Q4K, vec![272, 2304, 5120]),
            (
                "ffn_down_exps.weight",
                GgmlDType::Q4K,
                vec![272, 5120, 2304],
            ),
        ]
        .iter()
        .all(|(n, d, s)| tensor(&format!("{p}.{n}"), *d, s))
    })
}

/// DeepSeek-V4.1 engram n-gram tables (`{arch}.engram.*`): each engram
/// layer hashes every token's preceding n-grams into rows of its table.
struct EngramConfig {
    layer_ids: Vec<usize>,
    n_head: usize,
    key_len: usize,
    max_ngram: usize,
    /// `[n_engram_layer, max_ngram]`.
    multipliers: Vec<u64>,
    /// `[n_engram_layer, (max_ngram - 1) * n_head]` bucket sizes and starts.
    primes: Vec<u64>,
    offsets: Vec<u64>,
    /// Token id → compressed id (case / accent folding).
    token_map: Vec<u64>,
    /// The (already mapped) id standing in for positions before the start.
    pad_id: u64,
}

impl EngramConfig {
    fn from_meta(m: &Meta, n_layer: usize) -> Result<Option<Self>> {
        if std::env::var_os("JOSHUA_NO_ENGRAM").is_some() {
            return Ok(None);
        }
        let Some(layer_ids) = m.array_u64("engram.layer_ids") else {
            return Ok(None);
        };
        let a = m.arch();
        let layer_ids: Vec<usize> = layer_ids.into_iter().map(|v| v as usize).collect();
        let n_head = m.u32("engram.head_count")? as usize;
        let max_ngram = m.u32("engram.max_ngram_size")? as usize;
        let n_cols = max_ngram.saturating_sub(1) * n_head;
        let arr = |k: &str| {
            m.array_u64(k)
                .ok_or_else(|| candle_core::Error::Msg(format!("{a}: missing `{a}.{k}`")))
        };
        let cfg = Self {
            n_head,
            key_len: m.u32("engram.key_length")? as usize,
            max_ngram,
            multipliers: arr("engram.multipliers")?,
            primes: arr("engram.primes")?,
            offsets: arr("engram.offsets")?,
            token_map: arr("engram.token_map")?,
            pad_id: m.u32("engram.pad_id")? as u64,
            layer_ids,
        };
        let n_eg = cfg.layer_ids.len();
        if n_head == 0 || max_ngram < 2 || cfg.layer_ids.iter().any(|&l| l >= n_layer) {
            candle_core::bail!("{a}: engram layers/heads/n-gram size out of range");
        }
        if cfg.multipliers.len() != n_eg * max_ngram
            || cfg.primes.len() != n_eg * n_cols
            || cfg.offsets.len() != cfg.primes.len()
            || cfg.primes.contains(&0)
        {
            candle_core::bail!("{a}: engram hash constants do not match layers x buckets");
        }
        Ok(Some(cfg))
    }

    /// Row indices (`[seq * n_cols]`, token-major) of the engram table for
    /// engram layer `eg` at positions `[offset, offset + seq)` of `history`
    /// (every token of the sequence so far).  Mirrors llama.cpp's
    /// `llm_graph_input_engram::set_input`: look-back stops at the start of
    /// the sequence, where every older slot reads as the pad id.
    fn rows(&self, eg: usize, history: &[u32], offset: usize, seq: usize) -> Vec<u32> {
        let n = self.max_ngram;
        let n_cols = (n - 1) * self.n_head;
        let mult = &self.multipliers[eg * n..(eg + 1) * n];
        let prime = &self.primes[eg * n_cols..(eg + 1) * n_cols];
        let off = &self.offsets[eg * n_cols..(eg + 1) * n_cols];
        let map = |t: u32| self.token_map.get(t as usize).copied().unwrap_or(self.pad_id);
        let mut out = Vec::with_capacity(seq * n_cols);
        for p in offset..offset + seq {
            let mut rolling = map(history[p]).wrapping_mul(mult[0]);
            for s in 1..n {
                let ctx = if p >= s { map(history[p - s]) } else { self.pad_id };
                rolling ^= ctx.wrapping_mul(mult[s]);
                for h in 0..self.n_head {
                    let b = (s - 1) * self.n_head + h;
                    out.push((rolling % prime[b] + off[b]) as u32);
                }
            }
        }
        out
    }
}

impl Config {
    fn from_metadata(md: &std::collections::HashMap<String, gguf_file::Value>) -> Result<Self> {
        let arch = match crate::model::Architecture::arch_name(md).as_deref() {
            Some("deepseek41") => "deepseek41",
            _ => "deepseek4",
        };
        let m = Meta::new(md, arch);
        let a = m.arch();
        let n_layer = m.u32("block_count")? as usize;
        let n_head = m.u32("attention.head_count")? as usize;
        let n_embd = m.u32("embedding_length")? as usize;
        let rms_eps = m.f32("attention.layer_norm_rms_epsilon")? as f64;

        // Implied by the weight shapes; required so a malformed file fails early.
        m.u32("attention.q_lora_rank")?;
        let head_dim = m.u32_or("attention.key_length", 0).max(1) as usize;
        // llama.cpp stores this at `{a}.rope.dimension_count`; older files used
        // `{a}.attention.rope.dimension_count`.  Prefer the current key and
        // fall back to the legacy one.  A file with neither is malformed for
        // this architecture (every real model ships it), so refuse to load —
        // a silent 1-wide rotary would only fail on the first generated token.
        let rope_head_dim = m
            .u32("rope.dimension_count")
            .or_else(|_| m.u32("attention.rope.dimension_count"))
            .map(|v| v as usize)
            .map_err(|_| {
                candle_core::Error::Msg(format!(
                    "deepseek4: missing rotary-dimension metadata (`{a}.rope.dimension_count` \
                     or legacy `{a}.attention.rope.dimension_count`)"
                ))
            })?;
        let nope_head_dim = head_dim.saturating_sub(rope_head_dim);

        let compress_ratios = m.array_u32("attention.compress_ratios", n_layer);
        let compress_rope_base =
            m.f32_or("attention.compress_rope_freq_base", 160000.0);
        let window_size = m
            .u32_or("attention.sliding_window", 128)
            .max(1) as usize;

        let index_n_head = m.u32_or("attention.indexer.head_count", 64) as usize;
        let index_head_dim = m.u32_or("attention.indexer.key_length", 128) as usize;
        let index_topk = m.u32_or("attention.indexer.top_k", 512) as usize;

        let o_groups = m.u32_or("attention.output_group_count", 8) as usize;
        let o_lora_rank = m.u32_or("attention.output_lora_rank", 1024) as usize;

        let hc_mult = m.u32_or("hyper_connection.count", 4) as usize;
        let hc_sinkhorn_iters = m
            .u32_or("hyper_connection.sinkhorn_iterations", 20)
            .max(1) as usize;
        let hc_eps = m.f32_or("hyper_connection.epsilon", 1e-6) as f64;

        let n_expert = m.u32("expert_count")? as usize;
        let n_expert_used = m.u32("expert_used_count")? as usize;
        let n_expert_shared = m.u32_or("expert_shared_count", 1).max(1) as usize;
        let n_hash_layer = m.u32_or("hash_layer_count", 0) as usize;
        let expert_weights_scale = m.f32_or("expert_weights_scale", 0.0) as f64;
        let swiglu_clamp = m.array_f64("swiglu_clamp_exp", n_layer);
        // llama.cpp: clamp_shexp defaults to clamp_exp when absent.
        let swiglu_clamp_shexp = if m.contains("swiglu_clamp_shexp") {
            m.array_f64("swiglu_clamp_shexp", n_layer)
        } else {
            swiglu_clamp.clone()
        };

        let rope_theta = m.f32_or("rope.freq_base", 10000.0);
        let context_length = m.u32_or("context_length", 0).max(1) as usize;
        let yarn = YarnConfig::from_meta(&m, 16.0, 65536);

        Ok(Self {
            v41: arch == "deepseek41",
            engram: EngramConfig::from_meta(&m, n_layer)?,
            n_layer,
            n_embd,
            n_head,
            rms_eps,
            head_dim,
            rope_head_dim,
            nope_head_dim,
            compress_ratios,
            compress_rope_base,
            window_size,
            index_n_head,
            index_head_dim,
            index_topk,
            o_groups,
            o_lora_rank,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            n_expert,
            n_expert_used,
            n_expert_shared,
            n_hash_layer,
            expert_weights_scale,
            swiglu_clamp,
            swiglu_clamp_shexp,
            rope_theta,
            context_length,
            yarn,
        })
    }
}

// ─── RoPE (YaRN-aware, applied to the rope slice only) ─────────────────────
//
// The rope is *per-layer*: pure sliding-window layers (ratio 0) use the plain
// `rope_theta` base with no YaRN (they never look beyond the window), while
// compressed layers use `compress_rope_freq_base` with the model's YaRN
// scaling (matches llama.cpp `build_csa_attention` and the official python,
// which passes `original_seq_len = 0` for raw layers).

type RotaryEmbedding = crate::attention::Rope;

/// The interleaved RoPE table for `base`, YaRN-interpolated when `yarn`
/// (with the model's yarn config).  Table covers token positions
/// `[0, max_seq)`.
///
/// The table carries no YaRN magnitude factor, and neither does the attention
/// scale: llama.cpp's `dsv4_rope_attn_factor` passes exactly the reciprocal
/// of ggml's built-in YaRN mscale so the rotation stays unit-norm, and its
/// DeepSeek-V4 graph scales scores by a plain 1/sqrt(head_dim).  (DeepSeek-V2
/// and V3 differ: they fold mscale² into the softmax scale.)  llama.cpp's
/// converter never writes `rope.scaling.yarn_log_multiplier` for V4, so this
/// only matters for GGUFs from other converters.
fn rope_table(cfg: &Config, dev: &Device, base: f32, yarn: bool, max_seq: usize) -> Result<RotaryEmbedding> {
    let dim = cfg.rope_head_dim;
    let inv_freq = match cfg.yarn.as_ref().filter(|_| yarn) {
        Some(y) => crate::yarn::inv_freq(dim, base, y),
        None => {
            assert!(!yarn, "yarn rope requested without yarn config");
            crate::attention::inv_freq(dim, base)
        }
    };
    RotaryEmbedding::from_inv_freq(inv_freq, max_seq, 1.0, crate::attention::RopeStyle::Interleaved, dev)
}

// ─── Linear helpers ─────────────────────────────────────────────────────────

struct Mlp {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
    clamp: f64,
    precise_cpu_silu: bool,
    /// When the weights are borrowed from the model mapping, handles that
    /// can `MADV_WILLNEED` the gate/up/down byte ranges ahead of a matmul.
    /// `None` for streamed/fallback loads (weights are plain memory then).
    prefetch: Option<crate::residency::ExpertHandles>,
    /// The model file and this expert's byte ranges, for the parallel
    /// reader ([`crate::expert_read`]).  `None` without a mapping or file.
    source: Option<crate::expert_read::ExpertSource>,
}

/// One expert's weight tensor: the [`QMatMul`] plus an optional handle for
/// prefetching its byte range from the mapping.
struct ExpertTensor {
    qmatmul: QMatMul,
    prefetch: Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>>,
}

/// The swiglu gate clamp, `(-inf, clamp]` when `clamp > 0`.  Shared by the
/// host [`Mlp`] and the device-resident [`Ds4DeviceExpert`] so the two
/// forms cannot drift.
fn clamp_gate(gate: Tensor, clamp: f64) -> Result<Tensor> {
    if clamp > 0.0 {
        gate.clamp(f64::NEG_INFINITY, clamp)
    } else {
        Ok(gate)
    }
}

/// The swiglu up clamp, `[-clamp, clamp]` when `clamp > 0`.
fn clamp_up(up: Tensor, clamp: f64) -> Result<Tensor> {
    if clamp > 0.0 {
        up.clamp(-clamp, clamp)
    } else {
        Ok(up)
    }
}

impl Mlp {
    /// Gate projection + optional clamp.  Split out of [`Mlp::forward`] so
    /// the MoE dispatch can run all experts' gates (then all ups, then all
    /// downs) — reading each weight tensor as one sequential stream instead
    /// of jumping between gate/up/down on every expert.
    fn gate_forward(&self, xs: &Tensor) -> Result<Tensor> {
        clamp_gate(self.gate.forward(xs)?, self.clamp)
    }

    /// Up projection + optional clamp (see [`Mlp::gate_forward`]).
    fn up_forward(&self, xs: &Tensor) -> Result<Tensor> {
        clamp_up(self.up.forward(xs)?, self.clamp)
    }

    /// Combine `silu(gate) * up` and run the down projection.
    fn combine_and_down(&self, gate: Tensor, up: Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if !self.precise_cpu_silu {
            if let Some(h) = crate::cuda_fusions::swiglu(&gate, &up)? {
                return self.down.forward(&h);
            }
        }
        let h = (crate::precise::silu_with_policy(&gate, self.precise_cpu_silu)? * up)?;
        self.down.forward(&h)
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        let (gate, up) =
            match crate::cuda_fusions::shared_mmvq_qmatmuls(xs, [&self.gate, &self.up])? {
                Some([g, u]) => (clamp_gate(g, self.clamp)?, clamp_up(u, self.clamp)?),
                None => (self.gate_forward(xs)?, self.up_forward(xs)?),
            };
        #[cfg(not(feature = "cuda"))]
        let (gate, up) = (self.gate_forward(xs)?, self.up_forward(xs)?);
        self.combine_and_down(gate, up)
    }

    /// Start bringing this expert's weight pages into RAM (best effort;
    /// no-op when the weights are not mmap-backed).  With the parallel
    /// reader on, its non-resident pages are queued as speculative `pread`s
    /// (never ahead of a step's demand reads); otherwise `MADV_WILLNEED`.
    /// Never blocks.
    fn prefetch(&self) {
        if let (Some(reader), Some(src)) = (crate::expert_read::global(), &self.source) {
            reader.prefetch(&src.file, &src.ranges);
            return;
        }
        if let Some(p) = &self.prefetch {
            p.prefetch();
        }
    }
}

/// One routed expert resident in the device expert pool: the same three
/// block-quantized projections as its host [`Mlp`], uploaded as-is
/// (IQ2_XXS gate/up, Q2_K down on the real model) and run through the
/// device's quantized kernels.  An opaque, byte-sized payload for
/// [`crate::residency::DeviceResidency`].
pub(crate) struct Ds4DeviceExpert {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
    clamp: f64,
    bytes: u64,
}

impl crate::residency::DeviceExpertSlot for Ds4DeviceExpert {
    fn device_bytes(&self) -> u64 {
        self.bytes
    }
}

impl Ds4DeviceExpert {
    /// `down(silu(clamp(gate·x)) ⊙ clamp(up·x))`, exactly [`Mlp::forward`].
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        let (gate, up) =
            match crate::cuda_fusions::shared_mmvq_qmatmuls(xs, [&self.gate, &self.up])? {
                Some([g, u]) => (clamp_gate(g, self.clamp)?, clamp_up(u, self.clamp)?),
                None => (
                    clamp_gate(self.gate.forward(xs)?, self.clamp)?,
                    clamp_up(self.up.forward(xs)?, self.clamp)?,
                ),
            };
        #[cfg(not(feature = "cuda"))]
        let (gate, up) = (
            clamp_gate(self.gate.forward(xs)?, self.clamp)?,
            clamp_up(self.up.forward(xs)?, self.clamp)?,
        );
        #[cfg(feature = "cuda")]
        if let Some(h) = crate::cuda_fusions::swiglu(&gate, &up)? {
            return self.down.forward(&h);
        }
        self.down.forward(&(silu(&gate)? * up)?)
    }
}

/// The host-side view of one routed expert the device pool uploads from:
/// the borrowed (mmap) block tensors, their prefetch handles and the exact
/// byte size a slot will occupy.
struct HostExpert {
    gate: Arc<QTensor>,
    up: Arc<QTensor>,
    down: Arc<QTensor>,
    clamp: f64,
    prefetch: Option<crate::residency::ExpertHandles>,
    bytes: u64,
    /// All three tensors are in a format a device backend decodes (see
    /// [`crate::moe::device_decodable`]).  The released V4 GGUFs keep some
    /// layers' experts in MXFP4, which only the host kernels decode.
    device_ok: bool,
}

/// One routed expert staged in the Tier-3 NVMe slab: the expert's block bytes
/// copied out of the model file by `pread(2)` into heap buffers the process
/// owns, rebuilt as the same three borrowed-format tensors as its host
/// [`Mlp`].
///
/// This is the host form, not a device form: the payload is a from-storage
/// *copy* handed to candle's CPU quantized kernels, so a dispatch that prefers
/// it computes exactly what the demand-faulted host path computes — byte
/// identical weights, same accumulation order — and only the transport (a
/// pread into a bounded slab, instead of a fault into the page cache) differs.
pub(crate) struct Ds4StagedExpert {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
    clamp: f64,
    /// Bytes of the three staged weight buffers (what the slab charges).
    bytes: u64,
}

impl crate::residency::NvmeStaged for Ds4StagedExpert {
    fn staged_bytes(&self) -> u64 {
        self.bytes
    }
}

/// How a routed expert that is *not* resident in the device pool runs
/// during decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MissPolicy {
    /// Run the host kernels now (overlapping the device's work on the
    /// resident experts) and queue a background upload, so the next step
    /// that routes here finds the expert resident.  The default.
    Host,
    /// Upload synchronously (a blocking write on the device's transfer
    /// queue) and run on the device.  A measurement mode
    /// (`JOSHUA_EXPERT_MISS=upload`): it stalls the decode thread for the
    /// transfer but warms the pool fastest.
    Upload,
}

impl MissPolicy {
    fn from_env() -> Self {
        match std::env::var("JOSHUA_EXPERT_MISS").as_deref() {
            Ok("upload") | Ok("sync") => Self::Upload,
            _ => Self::Host,
        }
    }
}

/// What happens to a routed expert's *host* pages once it is resident in
/// the device pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostPagePolicy {
    /// Drop them from the mapping and the page cache
    /// ([`crate::residency::ExpertHandles::release_host_pages`]) a moment
    /// after the upload, so RAM holds experts the card does not: the two
    /// tiers are exclusive and a host smaller than the pool covers more of
    /// it.  The default.
    Drop,
    /// Leave them to the kernel (`JOSHUA_EXPERT_HOST_PAGES=keep`): the page
    /// cache may carry a copy of the card's experts.  For hosts whose RAM
    /// holds the whole pool anyway, or to bisect a regression.
    Keep,
}

impl HostPagePolicy {
    fn from_env() -> Self {
        match std::env::var("JOSHUA_EXPERT_HOST_PAGES").as_deref() {
            Ok("keep") | Ok("0") => Self::Keep,
            _ => Self::Drop,
        }
    }
}

/// Where the time of a forward pass with a device expert pool goes, and
/// how much of what the host had to run was in RAM when it ran.  One
/// accumulator each for decode steps and prefill; snapshot with
/// [`ModelWeights::expert_phase_timing`] and printed in the periodic
/// `debug` line.
#[derive(Default)]
struct PhaseTiming {
    /// Forward passes accumulated (decode steps, or prefill layer-chunks).
    passes: std::sync::atomic::AtomicU64,
    /// Wall time of those passes.
    pass_ns: std::sync::atomic::AtomicU64,
    /// Enqueuing the resident experts' launches.
    device_launch_ns: std::sync::atomic::AtomicU64,
    /// Running the misses on the host expert kernels.
    host_ns: std::sync::atomic::AtomicU64,
    /// Waiting for the device's partial sum after the host part (the
    /// read-back when the block's output lives on the CPU; with the dense
    /// set on the device the wait lands in the next layer's work instead).
    device_wait_ns: std::sync::atomic::AtomicU64,
    /// Host misses (expert visits run on the host).
    miss_experts: std::sync::atomic::AtomicU64,
    /// Host misses whose pages were all resident before the run (RAM, not
    /// disk).  Counted only while page probing is on.
    miss_experts_resident: std::sync::atomic::AtomicU64,
    /// Pages of the probed host misses, and how many were resident.
    miss_pages: std::sync::atomic::AtomicU64,
    miss_pages_resident: std::sync::atomic::AtomicU64,
}

/// A snapshot of one [`PhaseTiming`] accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertPhaseTiming {
    /// Forward passes accumulated (decode steps, or prefill layer-chunks).
    pub passes: u64,
    /// Wall time of those passes, nanoseconds.
    pub pass_ns: u64,
    /// Time enqueuing the resident experts' launches, nanoseconds.
    pub device_launch_ns: u64,
    /// Time running the misses on the host, nanoseconds.
    pub host_ns: u64,
    /// Time waiting for the device's partial sum, nanoseconds.
    pub device_wait_ns: u64,
    /// Host misses.
    pub miss_experts: u64,
    /// Host misses whose pages were all resident before the run.
    pub miss_experts_resident: u64,
    /// Pages of the probed host misses.
    pub miss_pages: u64,
    /// …of which resident before the run.
    pub miss_pages_resident: u64,
}

impl PhaseTiming {
    fn add(counter: &std::sync::atomic::AtomicU64, v: u64) {
        counter.fetch_add(v, std::sync::atomic::Ordering::Relaxed);
    }

    fn snapshot(&self) -> ExpertPhaseTiming {
        use std::sync::atomic::Ordering::Relaxed;
        ExpertPhaseTiming {
            passes: self.passes.load(Relaxed),
            pass_ns: self.pass_ns.load(Relaxed),
            device_launch_ns: self.device_launch_ns.load(Relaxed),
            host_ns: self.host_ns.load(Relaxed),
            device_wait_ns: self.device_wait_ns.load(Relaxed),
            miss_experts: self.miss_experts.load(Relaxed),
            miss_experts_resident: self.miss_experts_resident.load(Relaxed),
            miss_pages: self.miss_pages.load(Relaxed),
            miss_pages_resident: self.miss_pages_resident.load(Relaxed),
        }
    }

    /// Snapshot and zero (the prefill accumulator is reported per prefill).
    fn take(&self) -> ExpertPhaseTiming {
        use std::sync::atomic::Ordering::Relaxed;
        ExpertPhaseTiming {
            passes: self.passes.swap(0, Relaxed),
            pass_ns: self.pass_ns.swap(0, Relaxed),
            device_launch_ns: self.device_launch_ns.swap(0, Relaxed),
            host_ns: self.host_ns.swap(0, Relaxed),
            device_wait_ns: self.device_wait_ns.swap(0, Relaxed),
            miss_experts: self.miss_experts.swap(0, Relaxed),
            miss_experts_resident: self.miss_experts_resident.swap(0, Relaxed),
            miss_pages: self.miss_pages.swap(0, Relaxed),
            miss_pages_resident: self.miss_pages_resident.swap(0, Relaxed),
        }
    }
}

impl ExpertPhaseTiming {
    /// The time split as one log-friendly line: per-pass averages in
    /// milliseconds and the host-miss page residency.
    pub fn describe(&self, per: &str) -> String {
        let n = self.passes.max(1) as f64;
        let ms = |ns: u64| ns as f64 / 1e6 / n;
        let rest = self
            .pass_ns
            .saturating_sub(self.device_launch_ns + self.host_ns + self.device_wait_ns);
        let pages = if self.miss_pages > 0 {
            format!(
                ", {:.1}% of their pages resident before the run ({} of {} experts fully resident)",
                100.0 * self.miss_pages_resident as f64 / self.miss_pages as f64,
                self.miss_experts_resident,
                self.miss_experts,
            )
        } else {
            String::new()
        };
        format!(
            "per {per} (avg over {}): total {:.1} ms = device launch {:.1} + host experts {:.1} + \
             device wait {:.1} + rest {:.1}; host misses {:.1} experts{pages}",
            self.passes,
            ms(self.pass_ns),
            ms(self.device_launch_ns),
            ms(self.host_ns),
            ms(self.device_wait_ns),
            ms(rest),
            self.miss_experts as f64 / n,
        )
    }
}

/// The model-wide device expert pool: a byte-budgeted LRU of
/// [`Ds4DeviceExpert`] slots keyed by `(layer, expert)`, the background
/// uploader that fills it, and the device the slots live on.  Shared by
/// every MoE layer (for lookups and warming requests) and by the model's
/// residency handle (hot-set protection).
struct Ds4DevicePool {
    device: Device,
    pool: Arc<crate::residency::DeviceResidency<Ds4DeviceExpert>>,
    /// Decode-step time split and host-miss residency (model-wide,
    /// cumulative).  Prefill timing is per session (`ModelWeights`).
    decode: PhaseTiming,
    /// Probe each host miss's page residency (`mincore`) before it runs.
    /// On with `JOSHUA_EXPERT_STATS=1` or a `debug`-level `joshua` log
    /// filter at load; a few hundred syscalls per decode step otherwise
    /// nobody reads.
    probe_pages: bool,
    uploader: Arc<crate::residency::ExpertUploader<Ds4DeviceExpert>>,
    miss: MissPolicy,
    /// What happens to an uploaded expert's host pages.
    host_pages: HostPagePolicy,
    /// Experts the host kernels are running right now, with how many runs
    /// (sessions) are on each; the release hook declines them and retries
    /// later.  A count, not a set: two sessions missing the same expert
    /// must both finish before its pages may go.
    busy: Arc<BusyExperts>,
}

/// A step's demand reads of its host experts ([`Moe::demand_read`]): the
/// batch holds tensor-major ranges, `t * used.len() + i` for tensor `t`
/// (0 gate, 1 up, 2 down) of expert `used[i]`.
struct DemandRead {
    batch: crate::expert_read::ReadBatch,
    used: Vec<usize>,
}

impl DemandRead {
    /// Block until expert `e`'s tensor `t` is read (a no-op for an expert
    /// the batch does not hold).  `used` holds a step's few routed experts,
    /// so a scan beats a lookup table.
    fn wait(&self, e: usize, t: usize) {
        if let Some(i) = self.used.iter().position(|&u| u == e) {
            self.batch.wait(t * self.used.len() + i);
        }
    }
}

impl Drop for DemandRead {
    /// Settle every read before the step lets go of its experts (an early
    /// error return included): the caller's busy guard is what keeps the
    /// device pool's release hook off these pages while workers map them.
    fn drop(&mut self) {
        self.batch.wait_all();
    }
}

/// Reference counts of the experts under host kernels (see
/// `Ds4DevicePool::busy`).
type BusyExperts = std::sync::Mutex<std::collections::HashMap<(u32, u32), u32>>;

/// Holds one host run's count on each of `keys` in a [`BusyExperts`] map,
/// released on drop — on every exit path, an error or a panic included, so
/// a failed transfer can never pin an expert's host pages for good.
struct BusyGuard<'a> {
    busy: &'a BusyExperts,
    keys: Vec<(u32, u32)>,
}

impl<'a> BusyGuard<'a> {
    fn new(busy: &'a BusyExperts, keys: Vec<(u32, u32)>) -> Self {
        {
            let mut map = busy.lock().unwrap_or_else(|p| p.into_inner());
            for k in &keys {
                *map.entry(*k).or_insert(0) += 1;
            }
        }
        Self { busy, keys }
    }
}

impl Drop for BusyGuard<'_> {
    fn drop(&mut self) {
        // Only this run's count: another session may still be on it.
        let mut map = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        for k in &self.keys {
            if let Some(n) = map.get_mut(k) {
                *n -= 1;
                if *n == 0 {
                    map.remove(k);
                }
            }
        }
    }
}

/// Per-call dispatch settings a session passes down to its MoE blocks
/// (never stored in the shared pool: concurrent sessions would race).
#[derive(Clone)]
struct DispatchCtx {
    /// A decode step (one token per sequence, batched or not): the pool
    /// warms from its routing.  A prefill only reads the pool.  Explicit,
    /// never derived from the tensor's sequence length: a batched decode
    /// concatenates one token per sequence into a longer one.
    decode: bool,
    /// Whether a prefill's last row seeds the device pool: true for a
    /// whole-prompt forward and for the final chunk of a streamed prefill
    /// only, so a small prefill chunk does not queue an upload per chunk.
    seed_prefill: bool,
    /// Row offset of this call's tokens inside the prompt, for the routing
    /// trace (a streamed prefill is one trace call across its chunks).
    trace_row_base: usize,
    /// The streamed prefill chunk this call runs (0 otherwise), for the
    /// routing trace.
    trace_chunk: usize,
    /// This session's prefill time split (see `ModelWeights::prefill_timing`).
    prefill_timing: Arc<PhaseTiming>,
}

/// Whether an environment flag is set to something other than off
/// (`1`, `true`, `on`, … — not `0`, `false`, `off`, `no` or empty).
fn env_flag(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "off" | "no"
        ),
        Err(_) => false,
    }
}

/// The block-quantized tensor behind a `QMatMul`, when it kept one.
fn qtensor_of(m: &QMatMul) -> Option<Arc<QTensor>> {
    match m {
        QMatMul::QTensor(qt) => Some(Arc::clone(qt)),
        QMatMul::Tensor(_) | QMatMul::TensorF16(_) => None,
    }
}

/// Every layer's routed experts as the pool builders see them: the borrowed
/// block tensors, their prefetch handles, the clamp and the byte size.
///
/// One walk serves both the VRAM pool ([`build_device_pool`]) and the Tier-3
/// NVMe slab ([`build_nvme_pool`]) — they key experts the same way
/// (`(layer, expert)`) and must agree on which experts exist and how big they
/// are.
fn collect_host_experts(layers: &[Layer]) -> Option<Vec<Vec<HostExpert>>> {
    let mut host: Vec<Vec<HostExpert>> = Vec::with_capacity(layers.len());
    for layer in layers {
        // Every layer of this architecture carries an MoE block.
        let FeedForward::Moe(moe) = &layer.ffn;
        let mut row = Vec::with_capacity(moe.experts.len());
        for m in &moe.experts {
            let (Some(gate), Some(up), Some(down)) =
                (qtensor_of(&m.gate), qtensor_of(&m.up), qtensor_of(&m.down))
            else {
                return None;
            };
            let bytes = (gate.storage_size_in_bytes()
                + up.storage_size_in_bytes()
                + down.storage_size_in_bytes()) as u64;
            let device_ok = [&gate, &up, &down]
                .iter()
                .all(|qt| crate::moe::device_decodable(qt));
            row.push(HostExpert {
                gate,
                up,
                down,
                clamp: m.clamp,
                prefetch: m.prefetch.clone(),
                bytes,
                device_ok,
            });
        }
        host.push(row);
    }
    Some(host)
}

/// Build the device expert pool over every layer's routed experts.
///
/// `None` (with a log line) when the experts are not block-quantized
/// tensors (a streamed load decoded them to f32) or the budget holds no
/// expert.  On a CPU "device" (tests, `--device cpu` with a budget) a slot
/// shares the host tensors — a hit is numerically the host path — so the
/// partition can be exercised without an accelerator.
fn build_device_pool(
    layers: &[Layer],
    dev: &Device,
    budget: u64,
    file: Option<Arc<std::fs::File>>,
) -> Option<Arc<Ds4DevicePool>> {
    let host = match collect_host_experts(layers) {
        Some(host) => host,
        None => {
            tracing::warn!(
                "deepseek4: the routed experts are not block-quantized tensors (streamed load); \
                 VRAM expert cache disabled"
            );
            return None;
        }
    };
    let share_host = dev.is_cpu();
    // A CPU "device" shares the host tensors, so every format is cacheable
    // there; a real device only takes experts it can decode, and a slot is
    // sized for the largest of those (layers may differ in format and size).
    let cacheable: Vec<Vec<bool>> = host
        .iter()
        .map(|row| row.iter().map(|h| share_host || h.device_ok).collect())
        .collect();
    let n_experts: usize = host.iter().map(Vec::len).sum();
    let n_cacheable = cacheable.iter().flatten().filter(|&&ok| ok).count();
    let per_slot = host
        .iter()
        .flatten()
        .zip(cacheable.iter().flatten())
        .filter(|(_, &ok)| ok)
        .map(|(h, _)| h.bytes)
        .max()
        .unwrap_or(0);
    if n_experts == 0 {
        return None;
    }
    if n_cacheable == 0 || per_slot == 0 {
        tracing::warn!(
            "deepseek4: no routed expert is in a format {dev:?} decodes; VRAM expert cache disabled"
        );
        return None;
    }
    if n_cacheable < n_experts {
        let layers: Vec<usize> = cacheable
            .iter()
            .enumerate()
            .filter(|(_, row)| row.iter().any(|ok| !ok))
            .map(|(l, _)| l)
            .collect();
        tracing::info!(
            "deepseek4: {} of {n_experts} routed experts (layers {layers:?}) are in a format only the \
             host decodes; they always run on the host and never take a VRAM slot",
            n_experts - n_cacheable,
        );
    }
    let slots = (budget / per_slot) as usize;
    if slots == 0 {
        tracing::warn!(
            "deepseek4: VRAM expert cache budget of {:.1} MiB holds no expert ({:.2} MiB each); cache disabled",
            budget as f64 / 2f64.powi(20),
            per_slot as f64 / 2f64.powi(20),
        );
        return None;
    }
    // Per-expert prefetch handles, for the host-page release hook below.
    let host_handles: Arc<Vec<Vec<Option<crate::residency::ExpertHandles>>>> = Arc::new(
        host.iter()
            .map(|row| row.iter().map(|h| h.prefetch.clone()).collect())
            .collect(),
    );
    let host = Arc::new(host);
    let dev2 = dev.clone();
    let upload_one = move |l: u32, e: u32| -> Result<Option<Ds4DeviceExpert>> {
        let Some(ex) = host.get(l as usize).and_then(|row| row.get(e as usize)) else {
            return Ok(None);
        };
        if share_host {
            return Ok(Some(Ds4DeviceExpert {
                gate: QMatMul::from_arc(Arc::clone(&ex.gate))?,
                up: QMatMul::from_arc(Arc::clone(&ex.up))?,
                down: QMatMul::from_arc(Arc::clone(&ex.down))?,
                clamp: ex.clamp,
                bytes: ex.bytes,
            }));
        }
        // Advise the three ranges in before the blocking write so it does
        // not page-fault its way through the mapping mid-transfer.
        if let Some(p) = &ex.prefetch {
            p.prefetch();
        }
        let upload = |qt: &Arc<QTensor>| -> Result<QMatMul> {
            // `data()` borrows the mapped bytes for a CPU storage: no host copy.
            let bytes = qt.data()?;
            let storage = QStorage::from_data_transfer(bytes, &dev2, qt.dtype())?;
            QMatMul::from_qtensor(QTensor::new(storage, qt.shape().clone())?)
        };
        Ok(Some(Ds4DeviceExpert {
            gate: upload(&ex.gate)?,
            up: upload(&ex.up)?,
            down: upload(&ex.down)?,
            clamp: ex.clamp,
            bytes: ex.bytes,
        }))
    };
    let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<Ds4DeviceExpert>> + Send + Sync> =
        Arc::new(move |l, e| match upload_one(l, e) {
            Ok(slot) => slot.map(Arc::new),
            Err(err) => {
                tracing::warn!(
                    "deepseek4: expert ({l}, {e}) upload to the VRAM cache failed: {err}"
                );
                None
            }
        });
    let admit = move |l: u32, e: u32| {
        cacheable
            .get(l as usize)
            .and_then(|row| row.get(e as usize))
            .copied()
            .unwrap_or(false)
    };
    let pool = Arc::new(
        crate::residency::DeviceResidency::new(budget, per_slot, upload)
            .with_admission(Arc::new(admit)),
    );
    // On a real device the host pages of an uploaded expert are released
    // (exclusive tiers).  With the CPU as the "device" the slot *is* the
    // host tensor, so there is nothing to release.
    let host_pages = if share_host {
        HostPagePolicy::Keep
    } else {
        HostPagePolicy::from_env()
    };
    let busy: Arc<BusyExperts> = Default::default();
    let release: Option<crate::residency::ReleaseHook> = match host_pages {
        HostPagePolicy::Drop => {
            let host = Arc::clone(&host_handles);
            let busy = Arc::clone(&busy);
            let hot = Arc::clone(&pool);
            Some(Arc::new(move |l: u32, e: u32| {
                // Not while the host kernels are reading it: the uploader
                // retries after another delay.
                if busy
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .contains_key(&(l, e))
                {
                    return false;
                }
                // Only a *hot* expert's host pages may go (#114): hot
                // members are protected from eviction and hit on the
                // device from then on, so the host never needs them
                // again.  A churn expert will be evicted and re-run on
                // the host — releasing its pages there would turn the
                // next host miss into a page fault on the model file,
                // which is what stalled decode on a small-residency
                // cache.  Returning false parks the release; the retry
                // budget exhausts and the pages stay, as intended.
                if !hot.is_hot(l, e) {
                    return false;
                }
                if let Some(Some(h)) = host.get(l as usize).and_then(|row| row.get(e as usize)) {
                    h.release_host_pages(file.as_deref());
                }
                true
            }))
        }
        HostPagePolicy::Keep => None,
    };
    let uploader = Arc::new(crate::residency::ExpertUploader::spawn_with_release(
        Arc::clone(&pool),
        release,
        crate::residency::HOST_RELEASE_DELAY,
    ));
    let miss = MissPolicy::from_env();
    tracing::info!(
        "deepseek4: VRAM expert cache on {dev:?}: {:.2} GiB budget = {slots} slots of {:.2} MiB \
         ({n_experts} routed experts in the model, {:.1}% resident at most); decode misses run on the {}; \
         host pages of uploaded experts are {}",
        budget as f64 / 2f64.powi(30),
        per_slot as f64 / 2f64.powi(20),
        100.0 * slots.min(n_cacheable) as f64 / n_experts as f64,
        match miss {
            MissPolicy::Host => "host and are uploaded in the background",
            MissPolicy::Upload => "device after a synchronous upload (JOSHUA_EXPERT_MISS=upload)",
        },
        match host_pages {
            HostPagePolicy::Drop => "released (RAM and VRAM hold different experts)",
            HostPagePolicy::Keep => "kept (JOSHUA_EXPERT_HOST_PAGES=keep)",
        },
    );
    let probe_pages = env_flag("JOSHUA_EXPERT_STATS")
        || tracing::enabled!(target: "joshua", tracing::Level::DEBUG);
    Some(Arc::new(Ds4DevicePool {
        device: dev.clone(),
        pool,
        decode: PhaseTiming::default(),
        probe_pages,
        uploader,
        miss,
        host_pages,
        busy,
    }))
}

// ─── Tier-3 NVMe staging slab ───────────────────────────────────────────────

/// Resolve the `--ssd-expert-cache` / [`crate::placement::SsdExpertCache`]
/// setting to a Tier-3 slab budget in bytes (`None` = off).
///
/// Mirrors how `--vram-expert-cache` resolves ([`VramExpertCache`] →
/// bytes in the engine): `Bytes(0)` and `Disabled` are off, `Bytes(n)` is
/// `n`, and `Auto` is [`AUTO_SSD_CACHE_RAM_SHARE`] of the host RAM available
/// at load — never more than the routed expert pool itself, since a slab
/// larger than the pool can only hold experts it already has.
///
/// `Unset` is off here: unlike the VRAM cache there is no `--expert-placement
/// auto` style decision that engages a Tier-3 slab by itself, so no flag
/// keeps the historical all-host path (and costs no RAM).
///
/// [`VramExpertCache`]: crate::placement::VramExpertCache
pub(crate) fn resolve_ssd_expert_cache_bytes(
    _setting: crate::placement::SsdExpertCache,
    _available_ram: Option<u64>,
    _pool_bytes: u64,
) -> Option<u64> {
    // Tier-3 engagement is DISABLED pending a correctness fix.
    //
    // The staging executor (`residency::NvmeResidency`) and its unit tests are
    // sound, but wiring it into the decode path changed model outputs: a
    // staged expert computes slightly different values from the same expert on
    // the host path, so `ssd_cache_stages_experts_and_preserves_outputs` saw
    // logits drift ~1e-3 and the two feature jobs even disagreed with each
    // other run to run (different experts staged).
    //
    // Inspection has ruled out accumulation order, the mixed staged+host sum,
    // clamping, requantisation (`QStorage::from_data` preserves block bytes on
    // CPU) and the SiLU precision policy (fixed separately).  The divergence
    // reproduces on the x86_64 CI runners and not on arm64, where the
    // precise-SIMD branch it implicates cannot execute, so it has not been
    // localised yet.
    //
    // Until it is, no setting builds a slab: the loader keeps the exact
    // pre-Tier-3 behaviour, and `--ssd-expert-cache` is inert rather than
    // silently corrupting outputs.  Re-enable by restoring the match below.
    //
    // Previously:
    //   Disabled | Bytes(0) | Unset => None
    //   Bytes(n)                   => Some(n.min(pool_bytes))
    //   Auto                       => Some(available_ram / AUTO_SSD_CACHE_RAM_SHARE)
    //                                 capped at the pool size
    None
}

/// The share of the host's available RAM `--ssd-expert-cache auto` may claim
/// for the staged-expert slab.
///
/// The slab is an *extra* host-RAM copy of experts that the page cache could
/// otherwise hold, so it must not crowd out the demand-faulted host path: half
/// of what is free at load leaves the rest for the page cache, the KV cache
/// and scratch buffers, and keeps a decode step's working set in the slab when
/// the model's routed pool is far larger than RAM (the V4-Flash case this tier
/// exists for).
pub const AUTO_SSD_CACHE_RAM_SHARE: u64 = 2;

/// The Tier-3 slab, as the loader keeps it.
///
/// The slab a loader names is its payload type (`NvmeResidency<Ds4StagedExpert>`);
/// the model's residency handle and every dispatch lookup go through the
/// [erased](crate::residency::NvmeExpertSlot) view, because the same composite
/// may also carry a device pool of another payload type.  Both are the *same*
/// slab (one pool, one stager), so a stage requested by the composite is what
/// dispatch reads back.
#[cfg(unix)]
struct Ds4NvmePool {
    /// The object-safe slab view every lookup and stage request goes through.
    slab: Arc<crate::residency::NvmeResidency<crate::residency::ErasedNvmeSlot>>,
}

#[cfg(unix)]
impl Ds4NvmePool {
    /// The staged expert of `(layer, expert)`, or `None` (run the host path).
    /// A hit refreshes the slot's recency.  Only this loader's `stage` closure
    /// produces payloads for this slab, so the downcast always succeeds.
    fn lookup(&self, layer: u32, expert: u32) -> Option<Arc<Ds4StagedExpert>> {
        let slot = self.slab.lookup(layer, expert)?;
        let any: std::sync::Arc<dyn std::any::Any + Send + Sync> = slot.payload();
        any.downcast::<Ds4StagedExpert>().ok()
    }

    /// Ask the background stager for `(layer, expert)` (non-blocking).
    fn acquire(&self, layer: u32, expert: u32) {
        self.slab.acquire(layer, expert);
    }

    /// Whether the slab holds `(layer, expert)`.
    fn contains(&self, layer: u32, expert: u32) -> bool {
        self.slab.contains(layer, expert)
    }

    /// The slab's byte budget, occupancy and counters (diagnostics).
    fn report(&self) -> SsdCacheReport {
        SsdCacheReport {
            budget_bytes: self.slab.capacity_bytes(),
            slots: crate::residency::ExpertResidency::capacity(self.slab.as_ref()),
            resident: self.slab.resident(),
            resident_bytes: self.slab.resident_bytes(),
            stats: self.slab.stats(),
            stage_requests: self.slab.requested(),
            stage_drops: self.slab.dropped(),
            host_releases: self.slab.released(),
        }
    }

    /// Block until every queued stage settles (tests, shutdown).
    fn wait_idle(&self) {
        self.slab.wait_idle();
    }
}

/// A snapshot of the Tier-3 SSD staging slab, mirroring
/// [`crate::residency::DeviceCacheReport`] for the NVMe tier.
#[derive(Debug, Clone)]
pub struct SsdCacheReport {
    /// The byte budget the slab was built with.
    pub budget_bytes: u64,
    /// Experts the budget holds (`capacity()`).
    pub slots: usize,
    /// Experts staged now.
    pub resident: usize,
    /// Bytes staged now (stages in flight included).
    pub resident_bytes: u64,
    /// Hit/miss/stage/eviction counters.
    pub stats: crate::residency::DeviceResidencyStats,
    /// Background stage requests accepted.
    pub stage_requests: u64,
    /// Stage requests dropped on a full queue.
    pub stage_drops: u64,
    /// Experts whose page-cache pages were released after their stage.
    pub host_releases: u64,
}

/// Stage one expert: copy its three weight tensors' bytes out of the model
/// file with `pread(2)` (mirroring [`crate::mmap_tensor::LayerPrefetcher`]'s
/// readahead, but *keeping* the bytes) and rebuild them as the same
/// borrowed-format block tensors the host [`Mlp`] runs.
///
/// `Ok(None)` when the format cannot be staged from storage (a dtype candle
/// knows but that the routing experts are not stored as here): the caller
/// falls back to the host path, exactly as if the slab had missed.
#[cfg(unix)]
fn stage_expert(
    file: &std::fs::File,
    source: &HostExpert,
    ranges: [crate::mmap_tensor::MappedRange; 3],
) -> Result<Option<Ds4StagedExpert>> {
    use std::os::unix::fs::FileExt;
    let mut staged: Vec<Vec<u8>> = Vec::with_capacity(3);
    for range in ranges {
        // From-storage staging: for every format the routed experts use
        // (IQ2_XXS, Q2_K, Q8_0, …) the file bytes *are* the block layout, so a
        // straight `pread(2)` of the mapped range is the staged payload.  A
        // short read is an error, not a partial payload.
        let mut buf = vec![0u8; range.len];
        match file.read_exact_at(&mut buf, range.offset as u64) {
            Ok(()) => staged.push(buf),
            Err(err) => {
                tracing::warn!(
                    "deepseek4: staging expert bytes at file offset {} ({} bytes) failed: {err}",
                    range.offset,
                    range.len,
                );
                return Ok(None);
            }
        }
    }
    // Rebuild each tensor from its staged bytes.  The dtype comes from the
    // *borrowed* tensor the host path already holds, so a gate/up/down triple
    // with mixed formats (IQ2_XXS gate/up, Q2_K down on the real model; Q8_0 on
    // the test fixture) is rebuilt exactly.
    let build = |bytes: Vec<u8>, qt: &Arc<QTensor>| -> Option<QMatMul> {
        let shape = qt.shape().clone();
        let dtype = qt.dtype();
        // Formats Joshua decodes itself: reinterpret the bytes as their GGUF
        // blocks, exactly as the mapping-backed borrow does.
        let raw = crate::with_raw_block!(qt.ggml_type(), B => {
            crate::mmap_tensor::owned_qtensor_raw::<B>(&bytes, shape.clone())
        });
        if let Some(Ok(qt)) = raw {
            return QMatMul::from_qtensor(qt).ok();
        }
        // A candle-known block format: candle owns its byte layout, so hand it
        // the same bytes its own `from_data` would have sliced.
        let storage = QStorage::from_data(Cow::Owned(bytes), &Device::Cpu, dtype).ok()?;
        QMatMul::from_qtensor(QTensor::new(storage, shape).ok()?).ok()
    };
    let [gate_bytes, up_bytes, down_bytes]: [Vec<u8>; 3] =
        staged.try_into().map_err(|_| {
            candle_core::Error::Msg("deepseek4: staged expert did not yield three tensors".into())
        })?;
    let (Some(gate), Some(up), Some(down)) = (
        build(gate_bytes, &source.gate),
        build(up_bytes, &source.up),
        build(down_bytes, &source.down),
    ) else {
        return Ok(None);
    };
    Ok(Some(Ds4StagedExpert {
        gate,
        up,
        down,
        clamp: source.clamp,
        bytes: source.bytes,
    }))
}

/// Build the Tier-3 NVMe staging slab over every layer's routed experts.
///
/// `None` (with a log line) when the model has no file descriptor to
/// `pread(2)` through — a streamed load, or one of the public loaders that
/// pass a mapping without the file — the experts are not staged from storage
/// (they were decoded to f32), or the budget holds no expert.
///
/// The slab is a byte-budgeted LRU of [`Ds4StagedExpert`] payloads keyed by
/// `(layer, expert)`, filled by a background stager thread (`acquire` never
/// blocks the decode path) and protected the same way the VRAM pool is: the
/// routing-frequency hot set is staged ahead of the miss churn and cannot be
/// evicted.  A staged expert's page-cache pages are dropped once its stage
/// settles (its own copy is now the one dispatch runs), mirroring
/// `build_device_pool`'s host-page release.
fn build_nvme_pool(
    layers: &[Layer],
    file: Option<Arc<std::fs::File>>,
    budget: u64,
) -> Option<Arc<Ds4NvmePool>> {
    let file = file?;
    let host = collect_host_experts(layers)?;
    let per_expert = host.first().and_then(|r| r.first()).map_or(0, |h| h.bytes);
    let n_experts: usize = host.iter().map(Vec::len).sum();
    if per_expert == 0 || n_experts == 0 {
        return None;
    }
    let slots = (budget / per_expert) as usize;
    if slots == 0 {
        tracing::warn!(
            "deepseek4: SSD expert cache budget of {:.1} MiB holds no expert ({:.2} MiB each); cache disabled",
            budget as f64 / 2f64.powi(20),
            per_expert as f64 / 2f64.powi(20),
        );
        return None;
    }
    // Per-expert byte ranges and the block dtype, resolved once at load: the
    // stage closure only runs `pread(2)` over them.
    let mut ranges: Vec<Vec<[crate::mmap_tensor::MappedRange; 3]>> =
        Vec::with_capacity(host.len());
    for row in &host {
        let mut layer_ranges = Vec::with_capacity(row.len());
        for ex in row {
            let Some(handles) = ex.prefetch.as_ref() else {
                tracing::warn!(
                    "deepseek4: the routed experts carry no mapping ranges (streamed load); \
                     SSD expert cache disabled"
                );
                return None;
            };
            let (Some(gate), Some(up), Some(down)) = (
                handles.gate.mapped_range(),
                handles.up.mapped_range(),
                handles.down.mapped_range(),
            ) else {
                tracing::warn!(
                    "deepseek4: a routed-expert weight tensor is not mmap-backed; \
                     SSD expert cache disabled"
                );
                return None;
            };
            layer_ranges.push([gate, up, down]);
        }
        ranges.push(layer_ranges);
    }
    let ranges = Arc::new(ranges);
    let host: Arc<Vec<Vec<HostExpert>>> = Arc::new(host);
    let source_table = Arc::clone(&host);
    let file2 = Arc::clone(&file);
    let stage: Arc<dyn Fn(u32, u32) -> Option<Arc<Ds4StagedExpert>> + Send + Sync> =
        Arc::new(move |l: u32, e: u32| {
            let Some(source) = source_table.get(l as usize).and_then(|row| row.get(e as usize))
            else {
                return None;
            };
            // `ranges` is built from the same table, so the lookup cannot
            // miss; `clone` copies three small (offset, len) descriptors.
            let Some(three) = ranges
                .get(l as usize)
                .and_then(|row| row.get(e as usize))
                .cloned()
            else {
                return None;
            };
            match stage_expert(&file2, source, three) {
                Ok(staged) => staged.map(Arc::new),
                Err(err) => {
                    tracing::warn!(
                        "deepseek4: expert ({l}, {e}) stage into the SSD cache failed: {err}"
                    );
                    None
                }
            }
        });
    // Drop a staged expert's now-redundant page-cache pages once its stage
    // settles: the slab owns those bytes now, and the host path would only
    // refault them out of the file (see `release_host_pages`).  Always on —
    // unlike the VRAM pool there is no `share_host` case, since a staged copy
    // is never the host tensor itself.
    let host_handles = Arc::new(
        host.iter()
            .map(|row| row.iter().map(|h| h.prefetch.clone()).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
    );
    let file3 = Arc::clone(&file);
    // Do NOT gate the release on the hot set: unlike a device slot, a staged
    // expert's host pages are exactly what the slab duplicates, so they go as
    // soon as the staged copy exists.  A release declines only while a host
    // run is reading them — there is no such guard on this path (the staged
    // copy, not the pages, is what dispatch reads), so `true` unconditionally.
    let release: Option<crate::residency::ReleaseHook> = Some(Arc::new(move |l: u32, e: u32| {
        if let Some(Some(h)) = host_handles
            .get(l as usize)
            .and_then(|row| row.get(e as usize))
        {
            h.release_host_pages(Some(file3.as_ref()));
        }
        true
    }));
    // One slab, two handles: the typed one owns the stager thread (which runs
    // the `pread(2)` stages) and the object-safe view is what the composite
    // and dispatch hold.  See `DeviceResidency::erased_view`.
    let slab = crate::residency::NvmeResidency::<Ds4StagedExpert>::new_erased(
        budget,
        per_expert,
        stage,
        release,
        crate::residency::HOST_RELEASE_DELAY,
    );
    tracing::info!(
        "deepseek4: SSD expert cache (Tier 3): {:.2} GiB staged-RAM budget = {slots} experts of \
         {:.2} MiB ({n_experts} routed experts in the model, {:.1}% resident at most); hot/staged \
         experts are pread(2)-streamed from the model file and staged experts' page-cache pages are released",
        budget as f64 / 2f64.powi(30),
        per_expert as f64 / 2f64.powi(20),
        100.0 * slots.min(n_experts) as f64 / n_experts as f64,
    );
    Some(Arc::new(Ds4NvmePool { slab }))
}


// ─── HC (hyper-computation) stream mixing ───────────────────────────────────

/// The hyper-connection stream between sublayers: the `hc` copies, plus —
/// for DeepSeek-V4.1, whose sublayers collapse with the mix the *previous*
/// sublayer computed — that carried pre-mix.
#[derive(Clone)]
struct Stream {
    xs: Tensor,          // [1, s, hc, d]
    pre: Option<Tensor>, // [1, s, hc]
}

impl Stream {
    /// The embedded tokens `[1, s, d]` expanded to `hc` copies.  V4.1's first
    /// layer has no previous sublayer, so it collapses with a one-hot mix
    /// selecting the first copy.
    fn from_embeddings(tok: &Tensor, hc: usize, v41: bool) -> Result<Self> {
        let (b, s, d) = tok.dims3()?;
        let xs = tok.unsqueeze(2)?.broadcast_as((b, s, hc, d))?;
        let pre = v41
            .then(|| {
                let mut one_hot = vec![0f32; hc];
                one_hot[0] = 1.0;
                Tensor::from_vec(one_hot, hc, tok.device())?.broadcast_as((b, s, hc))
            })
            .transpose()?;
        Ok(Self { xs, pre })
    }

    /// Enter a sublayer: its mixes, and the stream collapsed with the carried
    /// pre-mix (V4.1) or its own (V4).  Returns `(x, mix)`; `mix.pre` is what
    /// the next sublayer carries.
    fn enter(&self, hc: &HyperConnection, cfg: &Config) -> Result<(Tensor, HcMix)> {
        let mix = hc.mixes(&self.xs, cfg.rms_eps, cfg.hc_sinkhorn_iters, cfg.hc_eps)?;
        let x = hc_collapse(&self.xs, self.pre.as_ref().unwrap_or(&mix.pre))?;
        Ok((x, mix))
    }

    /// Leave a sublayer: expand its output `h` back onto the copies with the
    /// sublayer's post/comb, carrying `mix.pre` forward for V4.1.
    fn leave(&self, h: &Tensor, mix: HcMix, v41: bool) -> Result<Self> {
        Ok(Self {
            xs: hc_post(h, &self.xs, &mix.post, &mix.comb)?,
            pre: v41.then_some(mix.pre),
        })
    }

    /// The stream as one tensor for [`crate::stream_prefill::StreamPrefill`],
    /// which carries a single tensor between layers: the carried pre-mix
    /// rides along as one extra trailing column.
    fn pack(&self) -> Result<Tensor> {
        match &self.pre {
            Some(pre) => Tensor::cat(&[self.xs.contiguous()?, pre.unsqueeze(D::Minus1)?], D::Minus1),
            None => Ok(self.xs.clone()),
        }
    }

    fn unpack(t: &Tensor, v41: bool) -> Result<Self> {
        if !v41 {
            return Ok(Self { xs: t.clone(), pre: None });
        }
        let d = t.dim(D::Minus1)? - 1;
        Ok(Self {
            xs: t.narrow(D::Minus1, 0, d)?,
            pre: Some(t.narrow(D::Minus1, d, 1)?.squeeze(D::Minus1)?),
        })
    }
}

// ─── Engram (DeepSeek-V4.1) ──────────────────────────────────────────────────

/// An engram layer: n-gram keyed rows of a (huge, lazily paged) table,
/// projected to a key per copy plus a shared value, and gated into every
/// copy of the stream before the layer runs (llama.cpp `build_engram`).
struct Engram {
    /// Which engram layer this is (indexes the hash constants).
    index: usize,
    /// `[n_rows, key_len]`, kept on the CPU (hundreds of millions of rows),
    /// gathered per token.
    table: crate::token_embedding::TokenEmbedding,
    wkv: QMatMul,  // [n_cols * key_len] -> [(hc + 1) * d]
    q: Tensor,     // [hc, d] query norm weight
    k: Tensor,     // [hc, d] key norm weight
    eps: f64,
    /// The byte range of this layer's table inside the model mapping, when
    /// the table is mmap-borrowed.  Promoting the Engram working subset into
    /// RAM (`PromoteToRam`) issues a prefetch over it at load; `Disk` leaves
    /// it to demand-fault lazily.  Always `None` on the slot-free resolve
    /// path of a streamed (non-mmap) load.
    prefetch: Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>>,
}

impl Engram {
    fn forward(&self, xs: &Tensor, rows: Vec<u32>) -> Result<Tensor> {
        let (b, s, hc, d) = xs.dims4()?;
        let dev = xs.device();
        let n = rows.len();
        let emb = self
            .table
            .forward(&Tensor::from_vec(rows, n, &Device::Cpu)?)?
            .to_device(dev)?
            .reshape((b * s, ()))?; // buckets laid out slowest, per token
        let kv = self.wkv.forward(&emb)?; // [s, (hc + 1) * d]
        let key = kv.narrow(1, 0, hc * d)?.reshape((b, s, hc, d))?;
        let value = kv.narrow(1, hc * d, d)?.reshape((b, s, 1, d))?;
        let gate = crate::ngram::keyed_gate(
            &grouped_rms(&key, &self.k, self.eps)?,
            &grouped_rms(xs, &self.q, self.eps)?,
        )?; // [b, s, hc]
        xs + value.broadcast_mul(&gate.unsqueeze(D::Minus1)?)?
    }

    /// Promote this engram layer's mapped table bytes into RAM (best-effort
    /// `MADV_WILLNEED`).  A no-op for a streamed (non-mmap) load or a
    /// `Disk`-resolved layer that carries no prefetch handle.
    fn promote_to_ram(&self) {
        if let Some(p) = &self.prefetch {
            p.prefetch();
        }
    }

    /// Bytes of this layer's mapped table, from its prefetch handle's mapped
    /// range (0 for a non-mmap / unborrowable load).  Used by the separate
    /// engram residency report.
    fn mapped_bytes(&self) -> u64 {
        self.prefetch
            .as_ref()
            .and_then(|p| p.mapped_range())
            .map_or(0, |r| r.len as u64)
    }
}

pub use crate::placement::EngramResidencyReport;

// ─── Quantized-rotation helpers ─────────────────────────────────────────────

/// In-place fast Walsh–Hadamard transform (unnormalized).
fn fast_hadamard(data: &mut [f32]) {
    let mut h = 1usize;
    let n = data.len();
    while h < n {
        for i in (0..n).step_by(h * 2) {
            for j in i..i + h {
                let (a, b) = (data[j], data[j + h]);
                data[j] = a + b;
                data[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

/// Hadamard rotation applied to the trailing dim of a tensor of any rank; the
/// input shape is preserved.  The trailing dim must be a power of two, which is
/// what the fast Walsh–Hadamard transform requires.
fn hadamard_rows(x: &Tensor) -> Result<Tensor> {
    let shape = x.shape().dims().to_vec();
    let d = *shape
        .last()
        .ok_or_else(|| candle_core::Error::Msg("deepseek4: hadamard on a rank-0 tensor".into()))?;
    if !d.is_power_of_two() {
        candle_core::bail!("deepseek4: Hadamard rotation needs a power-of-two head dim, got {d}");
    }
    let n = shape[..shape.len() - 1].iter().product::<usize>();
    if n == 0 {
        return Ok(x.clone());
    }
    #[cfg(feature = "cuda")]
    if x.device().is_cuda() && x.dtype() == DType::F32 && d <= 4096 {
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::{kernels, WrapErr};
        use candle_core::{CudaStorage, Storage};
        let xc = x.contiguous()?;
        let dev = xc.device().as_cuda_device()?;
        let func = dev.get_or_load_func("hadamard_rows_f32", &kernels::MLP_OPS)?;
        let (xs, xl) = xc.storage_and_layout();
        let Storage::Cuda(xs) = &*xs else {
            unreachable!("checked is_cuda()");
        };
        let xv = xs.as_cuda_slice::<f32>()?.slice(xl.start_offset()..);
        // SAFETY: kernel writes every element of out[0..n * d].
        let mut out = unsafe { dev.alloc::<f32>(n * d)? };
        let cfg = LaunchConfig {
            grid_dim: (u32::try_from(n).map_err(candle_core::Error::wrap)?, 1, 1),
            block_dim: ((d / 2).clamp(1, 1024) as u32, 1, 1),
            shared_mem_bytes: (d * std::mem::size_of::<f32>()) as u32,
        };
        let mut args = func.builder();
        args.arg(&xv).arg(&mut out).arg(&n).arg(&d);
        // SAFETY: n * d elements valid, d is a power of two <= 4096 (<= 16 KiB smem).
        unsafe { args.launch(cfg) }.w()?;
        return Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(out, dev.clone())),
            candle_core::Shape::from((n, d)),
            candle_core::op::BackpropOp::none(),
            false,
        )
        .reshape(shape);
    }
    let mut data: Vec<f32> = x.flatten_all()?.to_vec1()?;
    let scale = 1.0 / (d as f32).sqrt();
    for row in data.chunks_exact_mut(d) {
        fast_hadamard(row);
        for value in row {
            *value *= scale;
        }
    }
    Tensor::from_vec(data, (n, d), x.device())?.reshape(shape)
}

struct Compressor {
    wkv: QMatMul,
    /// Pooling-score projection.  V4.1's ratio-1 compressors have none: the
    /// softmax then runs over one row and passes the values through.
    wgate: Option<QMatMul>,
    ape: Option<Tensor>, // [ratio, coff*head_dim] (GGUF stores it as [coff*head_dim, ratio])
    norm: RmsNorm,
    ratio: usize,
    coff: usize, // 2 for CSA (overlap), 1 for HCA and every V4.1 compressor
    head_dim: usize,
    rope_head_dim: usize,
    rotate: bool, // indexer compressor applies the Hadamard rotation
}

/// Streaming state of a compressor: rows of the current (partial) block plus,
/// for CSA, the previous block kept for the overlap window.
#[derive(Clone)]
struct CompressorState {
    kv: Tensor,    // [coff*ratio, coff*head_dim]
    score: Tensor, // same, -inf initialized
}

impl CompressorState {
    fn new(ratio: usize, coff: usize, head_dim: usize, dev: &Device) -> Result<Self> {
        Ok(Self {
            kv: Tensor::zeros((coff * ratio, coff * head_dim), DType::F32, dev)?,
            score: Tensor::full(f32::NEG_INFINITY, (coff * ratio, coff * head_dim), dev)?,
        })
    }
}

/// A compressor's output for one chunk: the newly completed rows
/// (normalized, roped at their block's first token), their block indices,
/// and the same rows before the rope (V4.1 derives its index keys there).
struct Compressed {
    rows: Tensor,     // [n, head_dim]
    blocks: Tensor,   // [n] u32
    starts: Tensor,   // [n] u32, each block's first token
    pre_rope: Tensor, // [n, head_dim]
}

impl Compressor {
    #[allow(clippy::too_many_arguments)]
    fn load<R: Read + Seek>(
        rd: &mut Reader<R>,
        prefix: &str, // e.g. "blk.0.attn_compressor" or "blk.0.indexer_compressor"
        ratio: usize,
        overlap: bool,
        head_dim: usize,
        rope_head_dim: usize,
        eps: f64,
        rotate: bool,
    ) -> Result<Self> {
        let gate = format!("{prefix}_gate.weight");
        let ape = format!("{prefix}_ape.weight");
        Ok(Self {
            wkv: rd.qmatmul(&format!("{prefix}_kv.weight"))?,
            wgate: rd.qmatmul_opt(&gate)?,
            // [ratio, coff*head_dim] (gguf reader reverses dims)
            ape: rd.has(&ape).then(|| rd.f32_tensor(&ape)).transpose()?,
            norm: rd.rms_norm(&format!("{prefix}_norm.weight"), eps)?,
            ratio,
            coff: if overlap { 2 } else { 1 },
            head_dim,
            rope_head_dim,
            rotate,
        })
    }

    /// The `(kv, score)` rows `[seq, coff*head_dim]` of `x` (`[1, seq, n]`).
    fn project(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        if let Some(g) = &self.wgate {
            #[cfg(feature = "cuda")]
            if let Some([kv, score]) = crate::cuda_fusions::shared_mmvq_qmatmuls(x, [&self.wkv, g])?
            {
                return Ok((kv.squeeze(0)?, score.squeeze(0)?));
            }
            let kv = self.wkv.forward(x)?.squeeze(0)?;
            let score = g.forward(x)?.squeeze(0)?;
            return Ok((kv, score));
        }
        let kv = self.wkv.forward(x)?.squeeze(0)?;
        let score = kv.clone();
        Ok((kv, score))
    }

    /// `score` plus the absolute-position embedding rows `[start, start+len)`.
    fn add_ape(&self, score: &Tensor, start: usize, len: usize) -> Result<Tensor> {
        match &self.ape {
            Some(ape) => score.broadcast_add(&ape.narrow(0, start, len)?),
            None => Ok(score.clone()),
        }
    }

    /// Compress `kv`/`score` rows for tokens `[offset, offset+seq)` and update
    /// the streaming state.  Returns the newly produced compressed rows
    /// `[n, head_dim]` and their block positions `[n]` (u32), or `None` when no
    /// block boundary was crossed.  Follows the official modeling code: prefill
    /// compresses whole blocks at once, decode accumulates per token; both
    /// branches push `[n, head_dim]` chunks so the tail can concatenate them.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        kv: &Tensor,    // [seq, coff*head_dim]
        score: &Tensor, // [seq, coff*head_dim]
        state: &mut CompressorState,
        offset: usize,
        seq: usize,
        rotary: &RotaryEmbedding,
        dev: &Device,
    ) -> Result<Option<Compressed>> {
        let ratio = self.ratio;
        let coff = self.coff;
        let hd = self.head_dim;
        let mut rows: Vec<Tensor> = Vec::new();
        let mut poss: Vec<u32> = Vec::new();

        if offset == 0 {
            let cutoff = seq - seq % ratio;
            let rem = seq % ratio;
            let nb = cutoff / ratio;
            if coff == 2 && cutoff >= ratio {
                // Previous window = the last full block of this prompt.
                let prev = kv.narrow(0, cutoff - ratio, ratio)?;
                let prev_s = self.add_ape(&score.narrow(0, cutoff - ratio, ratio)?, 0, ratio)?;
                state.kv = state.kv.slice_scatter(&prev, 0, 0)?;
                state.score = state.score.slice_scatter(&prev_s, 0, 0)?;
            }
            if rem > 0 {
                let kv_rest = kv.narrow(0, cutoff, rem)?;
                let sc_rest = self.add_ape(&score.narrow(0, cutoff, rem)?, 0, rem)?;
                let at = if coff == 2 { ratio } else { 0 };
                state.kv = state.kv.slice_scatter(&kv_rest, 0, at)?;
                state.score = state.score.slice_scatter(&sc_rest, 0, at)?;
            }
            if nb > 0 {
                let bkv = kv.narrow(0, 0, cutoff)?.reshape((nb, ratio, coff * hd))?;
                let bsc = self.add_ape(
                    &score.narrow(0, 0, cutoff)?.reshape((nb, ratio, coff * hd))?,
                    0,
                    ratio,
                )?;
                let (bkv, bsc) = if coff == 2 {
                    // Overlap transform: the pooled window of block b spans
                    // `2*ratio` tokens — block b-1 seen through its
                    // previous-window half, then block b through its own half.
                    // Block 0 has no previous window (zero kv / -inf scores, so
                    // those rows contribute nothing).
                    let own = bkv.narrow(2, hd, hd)?;
                    let own_s = bsc.narrow(2, hd, hd)?;
                    let prev = bkv.narrow(2, 0, hd)?;
                    let prev_s = bsc.narrow(2, 0, hd)?;
                    let zero = Tensor::zeros((1, ratio, hd), DType::F32, dev)?;
                    let zero_s = Tensor::full(f32::NEG_INFINITY, (1, ratio, hd), dev)?;
                    let prev = Tensor::cat(&[zero, prev.narrow(0, 0, nb - 1)?], 0)?;
                    let prev_s = Tensor::cat(&[zero_s, prev_s.narrow(0, 0, nb - 1)?], 0)?;
                    (
                        Tensor::cat(&[prev, own], 1)?, // [nb, 2*ratio, hd]
                        Tensor::cat(&[prev_s, own_s], 1)?,
                    )
                } else {
                    (bkv, bsc)
                };
                let w = softmax(&bsc, 1)?;
                rows.push(crate::precise::sum(&(bkv*w)?,1)?); // [nb, hd]
                poss.extend(0..nb as u32);
            }
        } else {
            for i in 0..seq {
                let pos = offset + i;
                let k = kv.narrow(0, i, 1)?.reshape((coff * hd,))?;
                let s = self
                    .add_ape(&score.narrow(0, i, 1)?, pos % ratio, 1)?
                    .reshape((coff * hd,))?;
                if coff == 2 {
                    state.kv = state
                        .kv
                        .slice_scatter(&k.unsqueeze(0)?, 0, ratio + pos % ratio)?;
                    state.score =
                        state
                            .score
                            .slice_scatter(&s.unsqueeze(0)?, 0, ratio + pos % ratio)?;
                    if (pos + 1).is_multiple_of(ratio) {
                        // [2*ratio, hd]: the previous block through its
                        // previous-window half, then this block through its own.
                        let kv_state = Tensor::cat(
                            &[
                                state.kv.narrow(0, 0, ratio)?.narrow(1, 0, hd)?,
                                state.kv.narrow(0, ratio, ratio)?.narrow(1, hd, hd)?,
                            ],
                            0,
                        )?;
                        let sc_state = Tensor::cat(
                            &[
                                state.score.narrow(0, 0, ratio)?.narrow(1, 0, hd)?,
                                state.score.narrow(0, ratio, ratio)?.narrow(1, hd, hd)?,
                            ],
                            0,
                        )?;
                        let w = softmax(&sc_state, 0)?;
                        rows.push(crate::precise::sum_keepdim(&(kv_state*w)?,0)?); // [1, hd]
                        poss.push((pos / ratio) as u32);
                        // slide the window: current block becomes the previous one
                        state.kv = state.kv.slice_scatter(
                            &state.kv.narrow(0, ratio, ratio)?.contiguous()?,
                            0,
                            0,
                        )?;
                        state.score = state.score.slice_scatter(
                            &state.score.narrow(0, ratio, ratio)?.contiguous()?,
                            0,
                            0,
                        )?;
                    }
                } else {
                    state.kv = state.kv.slice_scatter(&k.unsqueeze(0)?, 0, pos % ratio)?;
                    state.score = state
                        .score
                        .slice_scatter(&s.unsqueeze(0)?, 0, pos % ratio)?;
                    if (pos + 1).is_multiple_of(ratio) {
                        let w = softmax(&state.score, 0)?;
                        rows.push(crate::precise::sum_keepdim(&state.kv.mul(&w)?,0)?); // [1, hd]
                        poss.push((pos / ratio) as u32);
                    }
                }
            }
        }

        if rows.is_empty() {
            return Ok(None);
        }
        let pre_rope = self.norm.forward(&Tensor::cat(&rows, 0)?)?; // [n, hd]
        // RoPE on the trailing rope dims, at the TOKEN position where each
        // block starts (b*ratio), which is what llama passes as `comp_pos`
        // and the python uses via `freqs_cis[:cutoff:ratio]`.
        let n = pre_rope.dim(0)?;
        let starts: Vec<u32> = poss.iter().map(|b| b * ratio as u32).collect();
        let starts = Tensor::from_vec(starts, n, dev)?;
        let comp = rope_tail(rotary, &pre_rope, self.rope_head_dim, &starts)?;
        // The indexer stores its compressed KV Hadamard-rotated, matching the
        // official `rotate_activation`; the indexer query is rotated the same
        // way, so the relative scores are unchanged but QAT-aligned.
        let comp = if self.rotate {
            hadamard_rows(&comp)?
        } else {
            comp
        };
        Ok(Some(Compressed {
            rows: comp,
            blocks: Tensor::from_vec(poss, n, dev)?,
            starts,
            pre_rope,
        }))
    }
}

/// Write `rows` (`[n, dim]`) into `cache` (`[max_rows, dim]`) at the row
/// indices `at` (`[n]` u32).  Scatter needs a dense index tensor — a
/// broadcast view of the positions is not one.
fn scatter_rows(cache: &Tensor, at: &Tensor, rows: &Tensor) -> Result<Tensor> {
    let idx = at.unsqueeze(1)?.broadcast_as(rows.shape())?.contiguous()?;
    cache.scatter(&idx, rows, 0)
}

/// RoPE the trailing `rope_dim` columns of the rows `x` (`[n, dim]`) at the
/// per-row token positions `pos` (`[n]` u32).
fn rope_tail(rotary: &RotaryEmbedding, x: &Tensor, rope_dim: usize, pos: &Tensor) -> Result<Tensor> {
    let dim = x.dim(D::Minus1)?;
    let nope = x.narrow(D::Minus1, 0, dim - rope_dim)?;
    let pe = rotary.apply_at(&x.narrow(D::Minus1, dim - rope_dim, rope_dim)?, pos)?;
    Tensor::cat(&[nope, pe], D::Minus1)
}

/// Apply (or invert) RoPE on the trailing `rope_dim` slice of a
/// `[1, heads, seq, dim]` tensor, leaving the leading `nope_dim` slice alone.
fn rope_apply(
    rotary: &RotaryEmbedding,
    x4: &Tensor,
    nope_dim: usize,
    rope_dim: usize,
    offset: usize,
    back: bool,
) -> Result<Tensor> {
    let nope = x4.narrow(3, 0, nope_dim)?;
    let pe = x4.narrow(3, nope_dim, rope_dim)?;
    let pe = if back {
        rotary.apply_inverse(&pe, offset)?
    } else {
        rotary.apply(&pe, offset)?
    };
    Tensor::cat(&[nope, pe], 3)
}

struct Indexer {
    proj: QMatMul,     // [n_embd, index_n_head]
    attn_q_b: QMatMul, // [q_lora_rank, index_n_head * index_head_dim]
    /// V4's own lid compressor (ratio 4, head_dim = index_head_dim, rotate).
    /// V4.1 scores against the index keys a key-owner layer derived from the
    /// shared latent instead (see [`IndexKey`]).
    compressor: Option<Compressor>,
    /// Tokens per compressed row of the keys this indexer scores.
    ratio: usize,
    n_head: usize,
    head_dim: usize,
    rope_head_dim: usize,
    nope_head_dim: usize,
    softmax_scale: f64,
    topk: usize,
}

impl Indexer {
    /// Score all compressed KV rows with the lightning indexer and return the
    /// top-`index_topk` block indices per query: `[seq, k]` u32.
    fn score(
        &self,
        x: &Tensor,  // [1, seq, n_embd]
        qr: &Tensor, // [1, seq, q_lora_rank]
        offset: usize,
        seq: usize,
        lid: &Tensor, // [max_blocks, index_head_dim]
        rotary: &RotaryEmbedding,
    ) -> Result<Tensor> {
        let dev = x.device();
        let n_lid = (offset + seq) / self.ratio;
        if n_lid == 0 {
            // No compressed KV rows yet at this position.  An empty `[seq, 0]`
            // tensor is only ever read back on the host in `build_kv` (dims +
            // flatten), so allocate on CPU: on CUDA, `cuMemAlloc(0)` inside
            // `Tensor::zeros` fails with CUDA_ERROR_INVALID_VALUE.
            return Tensor::zeros((seq, 0), DType::U32, &Device::Cpu);
        }
        let q = self
            .attn_q_b
            .forward(qr)?
            .reshape((seq, self.n_head, self.head_dim))?;
        let q4 = q.unsqueeze(0)?.transpose(1, 2)?; // [1, ih, seq, ihd]
        let q4 = rope_apply(
            rotary,
            &q4,
            self.nope_head_dim,
            self.rope_head_dim,
            offset,
            false,
        )?;
        let q = q4.transpose(1, 2)?.squeeze(0)?.contiguous()?; // [seq, ih, ihd]
        // The official model rotates the indexer query with the Hadamard matrix
        // (same one the compressor applied to the lid rows); llama.cpp does the
        // same with `k_rot`.  Applied to both sides it is an exact orthogonal
        // change of basis, so this only matters for QAT/quantization alignment
        // (V4.1's keys are stored unrotated, so its query stays unrotated too).
        let q = if self.compressor.is_some() {
            hadamard_rows(&q)?
        } else {
            q
        };

        let k = lid.narrow(0, 0, n_lid)?; // [n_lid, ihd]
        let kt = k
            .t()?
            .unsqueeze(0)?
            .broadcast_as((seq, self.head_dim, n_lid))?;
        let sc = crate::precise::matmul(&q,&kt)?; // [seq, ih, n_lid]
        let sc = sc.relu()?;
        let w = self.proj.forward(x)?.squeeze(0)?; // [seq, ih]
        let w = ((w * self.softmax_scale)? * (self.n_head as f64).powf(-0.5))?;
        let sc = crate::precise::sum(&sc.broadcast_mul(&w.unsqueeze(D::Minus1)?)?,1)?; // [seq, n_lid]

        // Causal mask: block b is visible to the query at absolute pos p iff
        // b < (p+1)/ratio.
        let mut vals = vec![f32::NEG_INFINITY; seq * n_lid];
        for r in 0..seq {
            let nv = (offset + r + 1) / self.ratio;
            for b in 0..nv.min(n_lid) {
                vals[r * n_lid + b] = 0.0;
            }
        }
        let mask = Tensor::from_vec(vals, (seq, n_lid), dev)?;
        let sc = (sc + mask)?;
        crate::moe::topk_indices(&sc, self.topk.min(n_lid))
    }
}

/// DeepSeek-V4.1 index keys: a key-owner layer projects the pooled latent
/// its compressor produced (before the rope) to the indexer's key space.
struct IndexKey {
    attn_k: QMatMul, // [head_dim] -> [index_head_dim]
    k_norm: RmsNorm,
    attn_k_out: usize,
}

struct Attention {
    q_a: QMatMul,
    q_norm: RmsNorm,
    /// V4 re-normalizes every query head after `q_b`; V4.1 does not.
    q_head_norm: bool,
    index_key: Option<IndexKey>,
    /// The layer whose compressed rows / index keys this layer reads (itself
    /// on V4; V4.1 shares the streams a few source layers publish).
    kv_source: usize,
    key_source: usize,
    q_b: QMatMul,
    wkv: QMatMul,
    kv_norm: RmsNorm,
    wo_a: QMatMul,
    wo_b: QMatMul,
    attn_sinks: Tensor, // [n_head]
    compressor: Option<Compressor>,
    indexer: Option<Indexer>,
    ratio: usize,
    n_head: usize,
    head_dim: usize,
    rope_head_dim: usize,
    nope_head_dim: usize,
    o_groups: usize,
    o_lora_rank: usize,
    window_size: usize,
    softmax_scale: f64,
    eps: f64,
    rotary: Arc<RotaryEmbedding>,
    compress_rotary: Option<Arc<RotaryEmbedding>>,
}

impl Attention {
    /// RoPE the trailing slice of a `[seq, n_head, head_dim]` tensor.
    fn rope_qkv(&self, q: &Tensor, offset: usize) -> Result<Tensor> {
        let q4 = q.unsqueeze(0)?.transpose(1, 2)?; // [1, h, seq, d]
        let q4 = rope_apply(
            &self.rotary,
            &q4,
            self.nope_head_dim,
            self.rope_head_dim,
            offset,
            false,
        )?;
        q4.transpose(1, 2)?.squeeze(0)
    }

    /// Gather the visible key/value rows (sliding window + compressed blocks)
    /// for every query and return `(k_all, mask)` with shapes
    /// `[seq, n_kv, head_dim]` and `[seq, n_kv]` (0 for valid rows, -inf for
    /// masked-out padding).
    ///
    /// `swa_prev` is the ring cache *before* this chunk was written and
    /// `kv_raw` the keys of the chunk itself: the two are concatenated into a
    /// dense, position-ordered buffer covering tokens
    /// `[offset - window_size, offset + seq)` so that a prompt longer than the
    /// window cannot alias its own history through the ring.
    fn build_kv(
        &self,
        comp: Option<&Tensor>,
        swa_prev: &Tensor,
        kv_raw: &Tensor,
        offset: usize,
        seq: usize,
        lid_idx: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let win = self.window_size;
        let ratio = self.ratio;
        let d = self.head_dim;
        let dev = kv_raw.device();

        // Keep the ring in storage order. Gather each historical key from its
        // physical slot and each key in this chunk from its appended row.
        // This avoids materializing an ordered copy of the entire window on
        // every attention pass, especially costly for single-token decode.
        let k_src = Tensor::cat(&[swa_prev, kv_raw], 0)?; // [win + seq, d]

        // Window rows: token t of query p is valid iff
        // max(0, p+1-win) <= t <= p.
        let mut w_rows = vec![0u32; seq * win];
        let mut w_mask = vec![f32::NEG_INFINITY; seq * win];
        for r in 0..seq {
            let p = offset + r;
            let lo = (p + 1).saturating_sub(win);
            let cnt = p + 1 - lo;
            for j in 0..cnt {
                let t = lo + j;
                w_rows[r * win + j] = if t < offset {
                    (t % win) as u32
                } else {
                    (win + t - offset) as u32
                };
                w_mask[r * win + j] = 0.0;
            }
        }

        // Compressed rows: either the indexer's top-k blocks (CSA) or every
        // visible block (HCA).
        let n_comp = match lid_idx {
            Some(idx) => idx.dim(1)?,
            None => {
                if ratio > 0 {
                    (offset + seq).div_ceil(ratio)
                } else {
                    0
                }
            }
        };
        let mut c_rows = vec![0u32; seq * n_comp];
        let mut c_mask = vec![f32::NEG_INFINITY; seq * n_comp];
        #[allow(clippy::manual_checked_ops)] // ratio==0 is guarded; the div is intentional
        if ratio > 0 {
            let lid_vals: Option<Vec<u32>> = match lid_idx {
                Some(idx) => Some(idx.flatten_all()?.to_vec1()?),
                None => None,
            };
            for r in 0..seq {
                let nv = (offset + r + 1) / ratio;
                match &lid_vals {
                    Some(vals) => {
                        for j in 0..n_comp {
                            let b = vals[r * n_comp + j] as usize;
                            if b < nv {
                                c_rows[r * n_comp + j] = b as u32;
                                c_mask[r * n_comp + j] = 0.0;
                            }
                        }
                    }
                    None => {
                        for b in 0..nv.min(n_comp) {
                            c_rows[r * n_comp + b] = b as u32;
                            c_mask[r * n_comp + b] = 0.0;
                        }
                    }
                }
            }
        }

        let k_win = k_src
            .index_select(&Tensor::from_vec(w_rows, (seq * win,), dev)?, 0)?
            .reshape((seq, win, d))?;
        // A ratio-0 (sliding-window-only) layer has no compressed keys, so
        // `n_comp` is 0.  Allocating `(seq, 0, d)` as a separate empty tensor
        // is fine on the CPU backend but on CUDA it asks `cuMemAlloc(0)`,
        // which fails with CUDA_ERROR_INVALID_VALUE.  Build the key/mask pair
        // directly from the window rows in that case instead.
        let k_all;
        let mask;
        if n_comp > 0 {
            let c = comp.ok_or_else(|| {
                candle_core::Error::Msg("deepseek4: compressed layer without a compressed stream".into())
            })?;
            let k_comp = c
                .index_select(&Tensor::from_vec(c_rows, (seq * n_comp,), dev)?, 0)?
                .reshape((seq, n_comp, d))?;
            k_all = Tensor::cat(&[k_win, k_comp], 1)?;
            mask = Tensor::cat(
                &[
                    Tensor::from_vec(w_mask, (seq, win), dev)?,
                    Tensor::from_vec(c_mask, (seq, n_comp), dev)?,
                ],
                1,
            )?;
        } else {
            k_all = k_win;
            mask = Tensor::from_vec(w_mask, (seq, win), dev)?;
        }
        Ok((k_all, mask))
    }

    /// `kvs` is every layer's cache (this session's): the layer writes its
    /// own at `layer` and reads the compressed streams of its sources.
    fn forward(
        &self,
        kvs: &mut [KvState],
        layer: usize,
        x: &Tensor,
        offset: usize,
        max_seq: usize,
    ) -> Result<Tensor> {
        let dev = x.device();
        let seq = x.dim(1)?;
        if offset + seq > max_seq {
            candle_core::bail!(
                "deepseek4: positions {}..{} exceed the KV capacity ({max_seq}); rebuild with a larger context",
                offset,
                offset + seq
            );
        }

        // Share Q8_1 input quantization across q_a and wkv on CUDA decode.
        #[cfg(feature = "cuda")]
        let (qa_pre, kv_pre) =
            match crate::cuda_fusions::shared_mmvq_qmatmuls(x, [&self.q_a, &self.wkv])? {
                Some([qa, kv]) => (Some(qa), Some(kv)),
                None => (None, None),
            };
        #[cfg(not(feature = "cuda"))]
        let (qa_pre, kv_pre): (Option<Tensor>, Option<Tensor>) = (None, None);

        // Q: [seq, n_head, head_dim], RMS per head, then RoPE.
        let qr = {
            let qa = match qa_pre {
                Some(qa) => qa,
                None => self.q_a.forward(x)?,
            };
            crate::activation_trace::record("ds-q-a", &qa)?;
            self.q_norm.forward(&qa)?
        };
        crate::activation_trace::record("ds-q-a-norm", &qr)?;
        let q = self
            .q_b
            .forward(&qr)?
            .reshape((seq, self.n_head, self.head_dim))?;
        crate::activation_trace::record("ds-q-b", &q)?;
        let q = if self.q_head_norm {
            let m = q.sqr()?.mean_keepdim(D::Minus1)?.affine(1.0, self.eps)?;
            q.broadcast_div(&m.sqrt()?)?
        } else {
            q
        };
        crate::activation_trace::record("ds-q-head-norm", &q)?;
        let q = self.rope_qkv(&q.contiguous()?, offset)?.contiguous()?;
        crate::activation_trace::record("ds-q-rope", &q)?;

        // Raw KV row (MLA has a single KV head), RoPE on the trailing slice.
        let kv_raw = {
            let kv_proj = match kv_pre {
                Some(kv) => kv,
                None => self.wkv.forward(x)?,
            };
            crate::activation_trace::record("ds-kv-proj", &kv_proj)?;
            self.kv_norm.forward(&kv_proj)?.squeeze(0)?
        };
        crate::activation_trace::record("ds-kv-norm", &kv_raw)?;
        let kv4 = kv_raw.unsqueeze(0)?.unsqueeze(0)?; // [1, 1, seq, d]
        let kv4 = rope_apply(
            &self.rotary,
            &kv4,
            self.nope_head_dim,
            self.rope_head_dim,
            offset,
            false,
        )?;
        let kv_raw = kv4.squeeze(0)?.squeeze(0)?.contiguous()?; // [seq, d]

        // Write into the sliding-window ring, keeping the pre-chunk contents so
        // the window rows of this chunk can be read from dense positions.  A
        // chunk at least as long as the window overwrites the ring completely,
        // in which case it is rebuilt from the last `window_size` keys (a
        // scatter with repeated ring slots would leave an arbitrary winner).
        let win = self.window_size;
        let kv = &mut kvs[layer];
        let swa_prev = kv.swa.as_ref().unwrap().clone();
        if let Some(cap) = kv.capture.as_mut() {
            cap.swa = Some(swa_prev.clone());
            cap.kv_raw = Some(kv_raw.clone());
        }
        kv.swa = Some(if seq >= win {
            let start = offset + seq - win;
            let rows: Vec<u32> = (0..win)
                .map(|slot| {
                    let t = start + (slot + win - start % win) % win;
                    (t - offset) as u32
                })
                .collect();
            kv_raw.index_select(&Tensor::from_vec(rows, (win,), dev)?, 0)?
        } else {
            let ring: Vec<u32> = (offset..offset + seq).map(|p| (p % win) as u32).collect();
            // Broadcast index views are not contiguous; scatter requires a
            // dense index tensor (short prompts land here).
            let ridx = Tensor::from_vec(ring, (seq, 1), dev)?
                .broadcast_as((seq, self.head_dim))?
                .contiguous()?;
            swa_prev.scatter(&ridx, &kv_raw, 0)?
        });

        // Main compressor (CSA / HCA; V4.1 source layers only).
        if let Some(c) = &self.compressor {
            let (ckv, csc) = c.project(x)?;
            if let Some(cap) = kv.capture.as_mut() {
                cap.comp_state = kv.comp_state.clone();
                cap.main = Some((ckv.clone(), csc.clone()));
            }
            let out = c.forward(
                &ckv,
                &csc,
                kv.comp_state.as_mut().unwrap(),
                offset,
                seq,
                self.compress_rotary.as_ref().unwrap(),
                dev,
            )?;
            if let Some(out) = out {
                self.publish_main(kv, &out)?;
            }
        }

        // Indexer: V4 compresses into its own lid cache first; then pick the
        // top-k block indices per query.
        let lid_idx: Option<Tensor> = if let Some(ix) = &self.indexer {
            if let Some(ic) = &ix.compressor {
                let (lkv, lsc) = ic.project(x)?;
                if let Some(cap) = kv.capture.as_mut() {
                    cap.lid_state = kv.lid_state.clone();
                    cap.index = Some((lkv.clone(), lsc.clone()));
                }
                let lout = ic.forward(
                    &lkv,
                    &lsc,
                    kv.lid_state.as_mut().unwrap(),
                    offset,
                    seq,
                    self.compress_rotary.as_ref().unwrap(),
                    dev,
                )?;
                if let Some(out) = lout {
                    kv.lid = Some(scatter_rows(kv.lid.as_ref().unwrap(), &out.blocks, &out.rows)?);
                }
            }
            let lid = kvs[self.key_source].lid.as_ref().ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "deepseek4: layer {layer} scores index keys layer {} does not publish",
                    self.key_source
                ))
            })?;
            Some(ix.score(x, &qr, offset, seq, lid, &self.rotary)?)
        } else {
            None
        };

        // Sparse attention with per-head sink.
        let comp = kvs[self.kv_source].comp.clone();
        let (k_all, mask) = self.build_kv(comp.as_ref(), &swa_prev, &kv_raw, offset, seq, lid_idx.as_ref())?;
        crate::activation_trace::record("ds-k-all", &k_all)?;
        let scores = crate::precise::matmul(&q, &k_all.transpose(1,2)?)?; // [seq, h, n_kv]
        crate::activation_trace::record("ds-dot-scores", &scores)?;
        let scores = (scores * self.softmax_scale)?.broadcast_add(&mask.unsqueeze(1)?)?;
        let max = scores.max_keepdim(D::Minus1)?;
        let e = crate::precise::exp(&scores.broadcast_sub(&max)?)?;
        crate::activation_trace::record("ds-exponential", &e)?;
        let sink = self.attn_sinks.unsqueeze(0)?.unsqueeze(2)?; // [1, h, 1]
        let den = crate::precise::sum_keepdim(&e,D::Minus1)?
            .add(&crate::precise::exp(&sink.broadcast_sub(&max)?)?)?; // [seq, h, 1]
        crate::activation_trace::record("ds-denominator", &den)?;

        // Batched over `seq`; a broadcast_matmul here would materialize the
        // whole key block once per head.
        let num = crate::precise::matmul(&e.contiguous()?, &k_all)?; // [seq, h, n_kv] @ [seq, n_kv, d] → [seq, h, d]
        crate::activation_trace::record("ds-numerator", &num)?;
        let o = num.broadcast_div(&den)?; // [seq, h, d]
        crate::activation_trace::record("ds-context", &o)?;

        // Derope the output's trailing slice.
        let o4 = o.unsqueeze(0)?.transpose(1, 2)?; // [1, h, seq, d]
        let o4 = rope_apply(
            &self.rotary,
            &o4,
            self.nope_head_dim,
            self.rope_head_dim,
            offset,
            true,
        )?;
        let o = o4.transpose(1, 2)?.squeeze(0)?; // [seq, h, d]
        crate::activation_trace::record("ds-derope", &o)?;

        // Each group uses only its diagonal block of wo_a. Native Q8 decode
        // computes those outputs directly; precise prefill can do the same while
        // retaining its compensated accumulation order.
        let o_group_dim = (self.n_head / self.o_groups) * self.head_dim;
        let og = o.reshape((seq, self.o_groups, o_group_dim))?;
        let y = crate::attention::grouped_output_projection(
            &self.wo_a, &og, self.o_groups, self.o_lora_rank,
        )?;
        crate::activation_trace::record("ds-grouped-out", &y)?;
        self.wo_b.forward(&y)?.reshape((1, seq, ()))
    }

    /// Publish a main compressor's freshly completed rows into the caches:
    /// the compressed stream, plus the V4.1 key owner's index keys derived
    /// from the rows before their rope.  Shared by the forward pass and the
    /// verification rollback so the two cannot drift apart.
    fn publish_main(&self, kv: &mut KvState, out: &Compressed) -> Result<()> {
        kv.comp = Some(scatter_rows(
            kv.comp.as_ref().unwrap(),
            &out.blocks,
            &out.rows,
        )?);
        // V4.1 key owner: index keys from the latent before its rope.
        if let Some(ik) = &self.index_key {
            let k = ik.k_norm.forward(&ik.attn_k.forward(&out.pre_rope)?)?;
            let k = rope_tail(
                self.compress_rotary.as_ref().unwrap(),
                &k,
                self.rope_head_dim,
                &out.starts,
            )?;
            kv.lid = Some(scatter_rows(kv.lid.as_ref().unwrap(), &out.blocks, &k)?);
        }
        Ok(())
    }

    /// Roll a layer's caches back to `keep` after a verification pass that
    /// ran at `[offset, offset + seq)` with `offset < keep <= offset + seq`.
    ///
    /// Restores the pre-pass ring and compressor states, then re-feeds the
    /// accepted prefix `[offset, keep)` — the pass's roped keys into the ring
    /// and its raw projections through the compressors — so the state is
    /// exactly the one plain decoding would hold at `keep`.  Rows the pass
    /// completed for blocks at or after `keep` are left stale in place: a
    /// query only ever sees block `b` once `p+1 >= (b+1)*ratio` (its last
    /// token has been fed again), which rewrites the row before it is read.
    fn rollback(
        &self,
        kv: &mut KvState,
        cap: &LayerCapture,
        offset: usize,
        keep: usize,
        dev: &Device,
    ) -> Result<()> {
        let a = keep - offset;
        kv.swa = cap.swa.clone();
        if a > 0 {
            let raw = cap
                .kv_raw
                .as_ref()
                .expect("a verification capture holds the pass keys");
            let win = self.window_size;
            let ring: Vec<u32> = (offset..keep).map(|p| (p % win) as u32).collect();
            let ridx = Tensor::from_vec(ring, (a, 1), dev)?
                .broadcast_as((a, self.head_dim))?
                .contiguous()?;
            let swa = kv.swa.as_ref().expect("a restored window cache");
            kv.swa = Some(swa.scatter(&ridx, &raw.narrow(0, 0, a)?, 0)?);
        }
        kv.comp_state = cap.comp_state.clone();
        kv.lid_state = cap.lid_state.clone();
        if a > 0 {
            if let (Some(c), Some((ckv, csc))) = (&self.compressor, &cap.main) {
                let out = c.forward(
                    &ckv.narrow(0, 0, a)?,
                    &csc.narrow(0, 0, a)?,
                    kv.comp_state.as_mut().expect("a restored compressor state"),
                    offset,
                    a,
                    self.compress_rotary
                        .as_ref()
                        .expect("a compressor implies a compress rotary"),
                    dev,
                )?;
                if let Some(out) = out {
                    self.publish_main(kv, &out)?;
                }
            }
            if let (Some(ic), Some((lkv, lsc))) = (
                self.indexer.as_ref().and_then(|ix| ix.compressor.as_ref()),
                &cap.index,
            ) {
                let out = ic.forward(
                    &lkv.narrow(0, 0, a)?,
                    &lsc.narrow(0, 0, a)?,
                    kv.lid_state
                        .as_mut()
                        .expect("an indexer compressor implies a state"),
                    offset,
                    a,
                    self.compress_rotary
                        .as_ref()
                        .expect("a compressor implies a compress rotary"),
                    dev,
                )?;
                if let Some(out) = out {
                    kv.lid = Some(scatter_rows(
                        kv.lid
                            .as_ref()
                            .expect("an indexer compressor implies index keys"),
                        &out.blocks,
                        &out.rows,
                    )?);
                }
            }
        }
        Ok(())
    }
}

/// What one layer must remember so a multi-position (verification) pass can
/// be rolled back to any position inside it.  A pass destroys two kinds of
/// state: the sliding-window ring and the streaming compressor states are
/// *overwritten* (their pre-pass contents are snapshotted here), and the
/// pass's own raw projections are needed to replay its accepted prefix into
/// the restored state (see [`Attention::rollback`]).
#[derive(Default)]
struct LayerCapture {
    /// The ring cache as it was before the pass wrote its keys.
    swa: Option<Tensor>,
    /// The main compressor's streaming state before the pass.
    comp_state: Option<CompressorState>,
    /// The indexer compressor's streaming state before the pass.
    lid_state: Option<CompressorState>,
    /// The pass's roped keys `[seq, head_dim]` (the ring's write rows).
    kv_raw: Option<Tensor>,
    /// The main compressor's `(kv, score)` projections of the pass
    /// `[seq, coff*head_dim]`.
    main: Option<(Tensor, Tensor)>,
    /// The indexer compressor's `(kv, score)` projections of the pass.
    index: Option<(Tensor, Tensor)>,
}

/// A verification pass pending rollback: the pass's position span and every
/// layer's capture.  Stored by [`ModelWeights::forward_all_logits`] and
/// consumed by [`ModelWeights::truncate_kv_cache`].
struct VerifyCheckpoint {
    /// Absolute position of the pass's first token.
    offset: usize,
    /// Number of tokens the pass fed.
    seq: usize,
    layers: Vec<LayerCapture>,
}

/// One layer's recurrent state at a prefill boundary.
///
/// The compressed rows (`comp`/`lid`) are not copied: rows written before the
/// checkpoint are never overwritten, and a re-prefill from the checkpoint
/// rewrites a block's row before any query can read it — the same argument
/// the verification rollback relies on.  Only the sliding-window ring and the
/// two streaming compressors need a copy.
struct PrefixLayerState {
    swa: Tensor,
    comp_state: Option<CompressorState>,
    lid_state: Option<CompressorState>,
}

/// A copy of every layer's recurrent state after `pos` tokens: a position an
/// edited conversation can resume from without re-reading the prompt.
struct PrefixCheckpoint {
    pos: usize,
    layers: Vec<PrefixLayerState>,
}

/// A bounded set of prefix checkpoints, ordered by position.
struct PrefixCheckpoints {
    /// Most checkpoints kept; `0` disables them.
    budget: usize,
    points: Vec<PrefixCheckpoint>,
}

impl PrefixCheckpoints {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            points: Vec::new(),
        }
    }

    fn invalidate_after(&mut self, pos: usize) {
        self.points.retain(|p| p.pos <= pos);
    }

    fn best(&self, keep: usize) -> Option<&PrefixCheckpoint> {
        self.points.iter().rev().find(|p| p.pos <= keep)
    }

    fn insert(&mut self, cp: PrefixCheckpoint) {
        if self.budget == 0 {
            return;
        }
        self.points.retain(|p| p.pos != cp.pos);
        let at = self.points.partition_point(|p| p.pos < cp.pos);
        self.points.insert(at, cp);
        while self.points.len() > self.budget {
            self.thin();
        }
    }

    fn thin(&mut self) {
        let n = self.points.len();
        if n <= 1 {
            self.points.clear();
            return;
        }
        let victim = (0..n - 1)
            .min_by_key(|&i| {
                let prev = if i == 0 { 0 } else { self.points[i - 1].pos };
                self.points[i + 1].pos - prev
            })
            .expect("n > 1");
        self.points.remove(victim);
    }
}

// KV caches (owned by the model, reset via clear_kv_cache).
struct KvState {
    /// Sliding-window cache: [window_size, head_dim].
    swa: Option<Tensor>,
    /// Compressed KV for CSA/HCA attention: [max_blocks, head_dim].
    comp: Option<Tensor>,
    /// Indexer compressed KV: [max_blocks, index_head_dim].
    lid: Option<Tensor>,
    /// Main compressor streaming state.
    comp_state: Option<CompressorState>,
    /// Indexer compressor streaming state.
    lid_state: Option<CompressorState>,
    /// Capture slot of a verification pass in progress (`None` for plain
    /// passes): set by [`ModelWeights::forward_all_logits`], filled by
    /// [`Attention::forward`], collected back into a
    /// [`VerifyCheckpoint`] after the pass.
    capture: Option<LayerCapture>,
}

impl KvState {
    /// The caches `attn` writes: its sliding window, plus the compressed
    /// stream and index keys when it publishes them (every compressed V4
    /// layer; V4.1's source layers).
    fn new(attn: &Attention, dev: &Device, max_seq: usize) -> Result<Self> {
        let hd = attn.head_dim;
        let swa = Tensor::zeros((attn.window_size, hd), DType::F32, dev)?;
        let rows = |ratio: usize, dim: usize| Tensor::zeros((max_seq / ratio + 1, dim), DType::F32, dev);
        let (comp, comp_state) = match &attn.compressor {
            Some(c) => (
                Some(rows(c.ratio, hd)?),
                Some(CompressorState::new(c.ratio, c.coff, hd, dev)?),
            ),
            None => (None, None),
        };
        // Index keys: V4's indexer compresses its own; a V4.1 key owner
        // derives them from its compressor's rows.
        let own_lid = attn.indexer.as_ref().and_then(|ix| ix.compressor.as_ref());
        let (lid, lid_state) = match (own_lid, &attn.index_key, &attn.compressor) {
            (Some(ic), _, _) => (
                Some(rows(ic.ratio, ic.head_dim)?),
                Some(CompressorState::new(ic.ratio, ic.coff, ic.head_dim, dev)?),
            ),
            (None, Some(ik), Some(c)) => (Some(rows(c.ratio, ik.attn_k_out)?), None),
            _ => (None, None),
        };
        Ok(Self {
            swa: Some(swa),
            comp,
            lid,
            comp_state,
            lid_state,
            capture: None,
        })
    }
}

// ─── MoE ────────────────────────────────────────────────────────────────────

#[cfg(feature = "distributed")]
struct DistributedExpert {
    gate: crate::distributed::shard::ShardedTensor,
    up: crate::distributed::shard::ShardedTensor,
    down: crate::distributed::shard::ShardedTensor,
}

#[cfg(feature = "distributed")]
struct DistributedMoe {
    experts: Vec<DistributedExpert>,
    cluster: Arc<crate::distributed::session::ClusterSession>,
    clamp: f64,
    local_bytes: usize,
    full_bytes: usize,
}

#[cfg(feature = "distributed")]
impl DistributedMoe {
    fn synchronize_routing(&self, ids: &mut [u32], weights: &mut [f32]) -> Result<()> {
        if ids.len() != weights.len() {
            candle_core::bail!("deepseek4: invalid distributed routing dimensions");
        }
        let count = ids.len().checked_mul(2).ok_or_else(|| {
            candle_core::Error::Msg("deepseek4: routing broadcast size overflow".into())
        })?;
        let mut routing = Vec::new();
        routing
            .try_reserve_exact(count)
            .map_err(candle_core::Error::wrap)?;
        for (&id, &weight) in ids.iter().zip(weights.iter()) {
            routing.extend_from_slice(&[id as f32, weight]);
        }
        // Routing must be rank-0 authoritative even when replicated CPU kernels
        // differ in their floating-point rounding near a top-k boundary.
        self.cluster
            .broadcast(&mut routing)
            .map_err(candle_core::Error::wrap)?;
        for ((id, weight), pair) in ids.iter_mut().zip(weights).zip(routing.chunks_exact(2)) {
            let chosen = pair[0];
            if chosen < 0.0 || chosen.fract() != 0.0 || chosen as usize >= self.experts.len() {
                candle_core::bail!("deepseek4: invalid broadcast expert id");
            }
            *id = chosen as u32;
            *weight = pair[1];
        }
        Ok(())
    }

    fn dispatch(
        &self,
        xs: &Tensor,
        ids: &[u32],
        weights: &[f32],
        k: usize,
    ) -> Result<(Tensor, Vec<u32>)> {
        let (n, h) = xs.dims2()?;
        if k == 0 || n.checked_mul(k) != Some(ids.len()) || weights.len() != ids.len() {
            candle_core::bail!("deepseek4: invalid distributed routing dimensions");
        }
        let input = xs.flatten_all()?.to_vec1::<f32>()?;
        let mut output = vec![0f32; input.len()];
        let mut buckets = vec![Vec::new(); self.experts.len()];
        for (i, (&id, &weight)) in ids.iter().zip(weights).enumerate() {
            let bucket = buckets.get_mut(id as usize).ok_or_else(|| {
                candle_core::Error::Msg("deepseek4: routed expert id out of range".into())
            })?;
            bucket.push((i / k, weight));
        }
        for (expert, bucket) in self.experts.iter().zip(&buckets) {
            if bucket.is_empty() {
                continue;
            }
            // These handles contain only local rows/columns, not full experts.
            for tensor in [&expert.gate, &expert.up, &expert.down] {
                let _ = tensor.prefetch();
            }
            for &(token, weight) in bucket {
                let x = &input[token * h..(token + 1) * h];
                let gate = expert.gate.forward(x).map_err(candle_core::Error::wrap)?;
                let up = expert.up.forward(x).map_err(candle_core::Error::wrap)?;
                let width = gate.len();
                let gate = clamp_gate(Tensor::from_vec(gate, width, &Device::Cpu)?, self.clamp)?;
                let up = clamp_up(Tensor::from_vec(up, width, &Device::Cpu)?, self.clamp)?;
                let hidden = (silu(&gate)? * up)?.to_vec1::<f32>()?;
                let local = expert
                    .down
                    .forward_local(&hidden)
                    .map_err(candle_core::Error::wrap)?;
                for (out, value) in output[token * h..(token + 1) * h].iter_mut().zip(local) {
                    *out += weight * value;
                }
            }
        }
        // Exactly one logical reduction per MoE, before the replicated shared MLP.
        self.cluster
            .all_reduce_sum(&mut output)
            .map_err(candle_core::Error::wrap)?;
        let mut last = ids[n.saturating_sub(1) * k..].to_vec();
        last.sort_unstable();
        last.dedup();
        Ok((Tensor::from_vec(output, (n, h), &Device::Cpu)?, last))
    }
}

/// Bucket one MoE layer's routing into per-expert (token, weight) lists.
/// A router id naming no expert fails loudly with context (the shared
/// moe::check_expert_id rule) instead of silently dropping the row -- a
/// corrupt router or an inconsistent tid2eid table then reports itself
/// rather than degrading the output.
fn bucket_by_expert(
    ids: &[u32],
    wts: &[f32],
    k: usize,
    n_tokens: usize,
    n_experts: usize,
) -> Result<Vec<Vec<(u32, f32)>>> {
    if k == 0 || n_tokens.checked_mul(k) != Some(ids.len()) || wts.len() != ids.len() {
        candle_core::bail!("deepseek4: invalid routing dimensions");
    }
    let mut per_expert: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_experts];
    for t in 0..n_tokens {
        for s in 0..k {
            let e = ids[t * k + s] as usize;
            crate::moe::check_expert_id("deepseek4", e, n_experts, t, s)?;
            per_expert[e].push((t as u32, wts[t * k + s]));
        }
    }
    Ok(per_expert)
}
struct Moe {
    /// Router weight, transposed to `[n_embd, n_expert]` and made contiguous
    /// once at load (it was a transpose + copy per forward call).
    gate_t: Tensor,
    gate_bias: Option<Tensor>, // [n_expert]
    tid2eid: Option<Tensor>,   // [n_vocab, n_expert_used] (candle shape after gguf dim reversal)
    experts: Vec<Mlp>,
    #[cfg(feature = "distributed")]
    distributed: Option<DistributedMoe>,
    shared: Option<Mlp>,
    n_expert_used: usize,
    weights_scale: f64,
    hash: bool,
    /// Device the routed-expert weights live on.  This is the model device
    /// for a CPU load, but on an accelerator it is the CPU: the gate/up
    /// experts are IQ2_XXS (no CUDA/Metal kernel) and the expert pool is far
    /// larger than the VRAM of the cards that can run the dense set.
    /// [`Moe::dispatch`] runs the whole block there and moves the result back.
    expert_device: Device,
    /// This block's layer index: the `(layer, expert)` key into the pool.
    layer: u32,
    /// The device expert pool, when a VRAM cache budget was given: routed
    /// experts resident there run on the device, the rest on the host.
    device_pool: Option<Arc<Ds4DevicePool>>,
    /// The Tier-3 SSD staging slab, when an `--ssd-expert-cache` budget was
    /// given: routed experts staged there run from the staged host copy, the
    /// rest on the demand-faulted host path.
    #[cfg(unix)]
    nvme_pool: Option<Arc<Ds4NvmePool>>,
    /// The model's cache-aware routing setting (shared by its blocks).
    cache_aware: Arc<crate::moe::cache_aware::Policy>,
}

impl Moe {
    /// The selection values (`[1, n_expert]`) this block's router would
    /// take its top-k of for the normalized FFN input `h` (`[1, 1, d]`): the
    /// same rule as [`Moe::forward`], bias included, cache-aware rerouting
    /// left out.  The cross-layer predictor calls it with an *earlier*
    /// layer's input (see [`crate::moe::predict`]).  Not for hash layers.
    fn guess_selection(&self, h: &Tensor) -> Result<Tensor> {
        let d = h.dim(D::Minus1)?;
        let x = h.reshape((1, d))?;
        let logits = crate::precise::matmul(&x, &self.gate_t)?;
        let probs = crate::precise::sqrt_softplus(&logits)?;
        match &self.gate_bias {
            Some(b) => probs.broadcast_add(&b.reshape((1, ()))?),
            None => Ok(probs),
        }
    }

    /// A hash layer's experts for one token (`token`: a 1-element id
    /// tensor): its `tid2eid` row, sorted.  Exact, since routing reads the
    /// same row.  `None` for a learned-gate layer.
    fn hash_ids(&self, token: &Tensor) -> Result<Option<Vec<u32>>> {
        let (true, Some(table)) = (self.hash, &self.tid2eid) else {
            return Ok(None);
        };
        let tid = crate::moe::on_device(token, table.device())?;
        let mut ids: Vec<u32> = table
            .index_select(tid.as_ref(), 0)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1()?;
        ids.sort_unstable();
        ids.dedup();
        Ok(Some(ids))
    }

    fn forward(
        &self,
        xs: &Tensor,
        input_ids: &Tensor,
        ctx: DispatchCtx,
    ) -> Result<(Tensor, Vec<u32>)> {
        let (b, seq_len, h) = xs.dims3()?;
        let n_tokens = b * seq_len;
        let x2 = xs.reshape((n_tokens, h))?;

        crate::activation_trace::record("ds-moe-input", &x2)?;
        let logits = crate::precise::matmul(&x2, &self.gate_t)?; // [n_tokens, n_expert]
        crate::activation_trace::record("ds-moe-logits", &logits)?;
        // sqrt(softplus(x)) scoring; bias shifts selection only.
        let probs = crate::precise::sqrt_softplus(&logits)?;
        let (weights, indices) = if self.hash {
            // Hash layers: expert *selection* comes from tid2eid[token_id], but the
            // routing *weights* still come from the gate network's softplus scores
            // (official `Gate.forward` gathers `original_scores` at the hash ids).
            // Keep token IDs on their device. If the caller supplied them
            // elsewhere, move them directly to the router's device instead
            // of synchronizing through a host Vec on every hash layer.
            let flat_ids = input_ids.flatten_all()?;
            let tid = crate::moe::on_device(&flat_ids, xs.device())?;
            // tid2eid is [n_vocab, n_expert_used]: select the token-id rows.
            let idx = self
                .tid2eid
                .as_ref()
                .unwrap()
                .index_select(tid.as_ref(), 0)?
                .to_dtype(DType::U32)?; // [n_tokens, k]
            (crate::moe::routing_weights(&probs, &idx, true, self.weights_scale)?, idx)
        } else {
            // Decode steps only: a prefill (and a verification block, which
            // runs as one) keeps exact routing.
            let cache_aware = self.cache_aware.get();
            let resident = self.device_pool.as_ref().filter(|_| ctx.decode && cache_aware.is_some()).map(|p| {
                let layer = self.layer;
                move |e: u32| p.pool.contains(layer, e)
            });
            let (idx, weights) = crate::moe::route_cached(
                &probs,
                self.gate_bias.as_ref(),
                self.n_expert_used,
                true,
                self.weights_scale,
                Ok,
                cache_aware.as_ref().zip(resident.as_ref().map(|f| f as &dyn Fn(u32) -> bool)),
            )?;
            (weights, idx)
        };

        crate::activation_trace::record("ds-moe-weights", &weights)?;
        crate::activation_trace::record("ds-moe-indices", &indices)?;

        // A decode step (one token per sequence, batched or not) warms the
        // pool from its routing; a prefill only reads the pool.
        let decode = ctx.decode;
        let (routed, routed_ids) = self.dispatch(&x2, &indices, &weights, n_tokens, decode, ctx)?;
        crate::activation_trace::record("ds-moe-routed", &routed)?;
        let mut out = routed;
        if let Some(shared) = &self.shared {
            let shared = shared.forward(&x2)?;
            crate::activation_trace::record("ds-moe-shared", &shared)?;
            out = (out + shared)?;
        }
        crate::activation_trace::record("ds-ffn-out", &out)?;
        Ok((out.reshape((b, seq_len, h))?, routed_ids))
    }

    fn dispatch(
        &self,
        x2: &Tensor,
        indices: &Tensor,
        weights: &Tensor,
        n_tokens: usize,
        decode: bool,
        ctx: DispatchCtx,
    ) -> Result<(Tensor, Vec<u32>)> {
        let k = self.n_expert_used;
        let h = x2.dim(1)?;
        let ids: Vec<u32> = indices.flatten_all()?.to_vec1()?;
        let wts: Vec<f32> = weights.flatten_all()?.to_vec1()?;
        #[cfg(feature = "distributed")]
        let (ids, wts) = {
            let (mut ids, mut wts) = (ids, wts);
            if let Some(distributed) = &self.distributed {
                distributed.synchronize_routing(&mut ids, &mut wts)?;
            }
            (ids, wts)
        };
        if let Some(slot) = wts.iter().position(|weight| !weight.is_finite()) {
            candle_core::bail!(
                "deepseek4: non-finite routing weight at layer {}, token {}, slot {}",
                self.layer, slot / k, slot % k
            );
        }
        crate::route_trace::record(self.layer, &ids, k, ctx.trace_row_base, ctx.trace_chunk);
        #[cfg(feature = "distributed")]
        if let Some(distributed) = &self.distributed {
            return distributed.dispatch(x2, &ids, &wts, k);
        }
        let out_device = x2.device().clone();
        if let Some(pool) = &self.device_pool {
            // Every launch of the previous MoE layer has completed: with the
            // dense set on the device the routing read-back above waited for
            // the in-order queue, and with it on the CPU that layer's pooled
            // dispatch ended with a blocking read of its device sum (or
            // launched nothing).  Buffers evicted since can go.
            pool.pool.reclaim();
        }

        let per_expert = bucket_by_expert(&ids, &wts, k, n_tokens, self.experts.len())?;

        // Routing record for the speculative next-step prefetch: during
        // decode, every id this step routed to (routing consistency makes
        // the next step likely to repeat them); during prefill only the
        // final row's ids — the routing the immediately following decode
        // step is most likely to continue from.
        let mut routed_ids: Vec<u32> = ids[n_tokens.saturating_sub(1) * k..].to_vec();
        routed_ids.sort_unstable();
        routed_ids.dedup();

        // A cached-experts draft pass (see `crate::moe::CachedDraftScope`):
        // keep only the routes whose expert is already in fast memory,
        // rescaled to the row's total weight, and run them as a read-only
        // pass that uploads, stages and seeds nothing.
        let draft = n_tokens == 1 && crate::moe::cached_draft();
        let (per_expert, decode, ctx) = if draft {
            let kept = crate::moe::cached_routes(&ids[..k], &wts[..k], |e| self.draft_cached(e));
            let mut buckets = vec![Vec::new(); self.experts.len()];
            for (e, w) in kept {
                buckets[e as usize].push((0u32, w));
            }
            (buckets, false, DispatchCtx { seed_prefill: false, ..ctx })
        } else {
            (per_expert, decode, ctx)
        };

        let y = match &self.device_pool {
            Some(pool) => self.dispatch_pooled(
                pool,
                x2,
                &per_expert,
                &routed_ids,
                n_tokens,
                decode,
                &ctx,
                h,
            )?,
            None => {
                // The routed experts may live on a different device from the
                // activations: on an accelerator the dense set is on the
                // device while the expert pool stays in host memory (see
                // `Moe::expert_device`).  Move the whole MoE block's input
                // across once and its result back once, so the device
                // boundary costs two transfers per layer instead of one per
                // expert matmul.
                let x2 = crate::moe::on_device(x2, &self.expert_device)?;
                let active: Vec<usize> = (0..self.experts.len())
                    .filter(|e| !per_expert[*e].is_empty())
                    .collect();
                let seed: &[u32] = if draft { &[] } else { &routed_ids };
                self.host_or_staged(&x2, &per_expert, &active, n_tokens, h, decode, seed)?
            }
        };
        // …and hand the block's output back to the model's device.
        let y = crate::moe::on_device(&y, &out_device)?.into_owned();
        Ok((y, routed_ids))
    }

    /// Whether routed expert `e` is cached for a cached-experts draft pass:
    /// resident in the device pool when there is one; otherwise every expert
    /// on an accelerator, and on the host those whose pages are all in RAM.
    fn draft_cached(&self, e: usize) -> bool {
        match &self.device_pool {
            Some(pool) => {
                pool.pool.admits(self.layer, e as u32) && pool.pool.contains(self.layer, e as u32)
            }
            None if !self.expert_device.is_cpu() => true,
            None => crate::moe::host_expert_cached(
                self.experts.get(e).and_then(|m| m.prefetch.as_ref()),
            ),
        }
    }

    /// Run the routed experts `active` over their token buckets on the host
    /// form (`x2` on [`Moe::expert_device`]) and return the weighted sum
    /// `[n_tokens, h]` on that device.
    fn host_experts(
        &self,
        x2: &Tensor,
        per_expert: &[Vec<(u32, f32)>],
        active: &[usize],
        n_tokens: usize,
        h: usize,
        decode: bool,
    ) -> Result<Tensor> {
        // The gate has just told us which experts this token needs.  Each
        // expert's weights are a contiguous run inside the model mapping, so
        // `MADV_WILLNEED` turns the scattered page faults that would otherwise
        // stall the expert matmuls into sequential background reads — the
        // kernel streams the selected experts while the first matmul runs.
        // Idempotent and best-effort (a no-op for non-mmap loads).
        //
        // In decode, with the parallel reader on, the non-resident pages are
        // instead read by large concurrent `pread`s (see
        // `crate::expert_read`), and each matmul below waits only for its own
        // tensor's reads, so the first gate runs while the later tensors are
        // still arriving.  Same mapping, same kernels: the output does not
        // change.  Prefill keeps the hints: it routes through nearly every
        // expert, the layer-ahead pread thread already streams whole layers,
        // and a prompt's thousand-odd chunks would queue ahead of other
        // sessions' decode reads.
        let reads = if decode {
            self.demand_read(per_expert, active)
        } else {
            None
        };
        if reads.is_none() {
            // The hints themselves, not `Mlp::prefetch`: that would queue
            // speculative preads alongside the layer-ahead thread in prefill.
            for &e in active {
                if let Some(p) = &self.experts[e].prefetch {
                    p.prefetch();
                }
            }
        }
        // Wait for expert `e`'s tensor `t` (0 gate, 1 up, 2 down).
        let wait = |e: usize, t: usize| {
            if let Some(r) = &reads {
                r.wait(e, t);
            }
        };

        let dev = x2.device();
        // Select each expert's input rows once; all three phases reuse them.
        // A single-token route to one expert already has exactly the input
        // row it needs, so skip the index tensor and gather. Duplicate routes
        // still use the batched path to preserve their scatter ordering.
        let mut sel: Vec<(usize, Option<Tensor>, Tensor)> = Vec::with_capacity(active.len());
        for &e in active {
            if n_tokens == 1 && per_expert[e].len() == 1 {
                sel.push((e, None, x2.clone()));
                continue;
            }
            let token_idx: Vec<u32> = per_expert[e].iter().map(|(t, _)| *t).collect();
            let count = token_idx.len();
            if count == 0 {
                continue;
            }
            let idx = Tensor::from_vec(token_idx, count, dev)?;
            let x_sel = x2.index_select(&idx, 0)?;
            sel.push((e, Some(idx), x_sel));
        }

        // Tensor-major MoE: run every expert's gate, then every expert's up,
        // then every expert's down.  Reads of a weight tensor are one
        // sequential pass over the selected experts instead of jumping
        // between gate/up/down regions on each expert — the kernel's
        // readahead streams each tensor at full device bandwidth, which is
        // what the disk-bound prefill path needs.  Gate/up outputs for the
        // whole batch are a few hundred KiB.
        let mut gates: Vec<Tensor> = Vec::with_capacity(sel.len());
        for (e, _, x_sel) in &sel {
            wait(*e, 0);
            gates.push(self.experts[*e].gate_forward(x_sel)?);
        }
        let mut ups: Vec<Tensor> = Vec::with_capacity(sel.len());
        for (e, _, x_sel) in &sel {
            wait(*e, 1);
            ups.push(self.experts[*e].up_forward(x_sel)?);
        }
        if dev.is_cpu() && n_tokens > 1 {
            let mut y = vec![0f32; n_tokens * h];
            for (((e, _, _), gate), up) in sel.iter().zip(gates).zip(ups) {
                wait(*e, 2);
                let out = self.experts[*e].combine_and_down(gate, up)?;
                crate::moe::accumulate_cpu_expert(
                    &out, h, per_expert[*e].iter().copied(), &mut y
                )?;
            }
            return Tensor::from_vec(y, (n_tokens, h), dev);
        }
        let mut y = Tensor::zeros((n_tokens, h), DType::F32, dev)?;
        for (((e, idx, _), gate), up) in sel.iter().zip(gates).zip(ups) {
            wait(*e, 2);
            let out = self.experts[*e].combine_and_down(gate, up)?;
            if let Some(idx) = idx {
                let w: Vec<f32> = per_expert[*e].iter().map(|(_, w)| *w).collect();
                let w = Tensor::from_vec(w, (idx.elem_count(), 1), dev)?;
                y = y.index_add(idx, &out.broadcast_mul(&w)?, 0)?;
            } else {
                y = (y + out.affine(per_expert[*e][0].1 as f64, 0.0)?)?;
            }
        }
        Ok(y)
    }

    /// Queue demand reads of the non-resident pages of the experts in
    /// `active` that have tokens, in the order [`Moe::host_experts`] uses
    /// them: every gate, then every up, then every down.  `None` when the
    /// reader is off or an expert has no file source; the caller then falls
    /// back to `MADV_WILLNEED`.
    fn demand_read(
        &self,
        per_expert: &[Vec<(u32, f32)>],
        active: &[usize],
    ) -> Option<DemandRead> {
        let reader = crate::expert_read::global()?;
        let used: Vec<usize> = active
            .iter()
            .copied()
            .filter(|&e| !per_expert[e].is_empty())
            .collect();
        let file = &self.experts.get(*used.first()?)?.source.as_ref()?.file;
        let mut ranges = Vec::with_capacity(used.len() * 3);
        for t in 0..3 {
            for &e in &used {
                let src = self.experts[e].source.as_ref()?;
                if !Arc::ptr_eq(&src.file, file) {
                    return None;
                }
                ranges.push(src.ranges[t].clone());
            }
        }
        Some(DemandRead {
            batch: reader.read(file, &ranges),
            used,
        })
    }

    /// The routed experts of a layer with no device pool, preferring the
    /// Tier-3 SSD staging slab: an expert staged there runs from its staged
    /// host copy (the `pread(2)`-streamed blocks), every other expert runs the
    /// demand-faulted host path.
    ///
    /// Output-preserving by construction: a staged expert is the *same* block
    /// bytes rebuilt as the same block format, run through the same CPU
    /// quantized kernels in the same tensor-major order — only the transport
    /// differs (a copy the slab owns instead of a page fault).  A slab miss or
    /// a staging refusal is simply "not staged", so the host path runs.
    #[allow(clippy::too_many_arguments)]
    fn host_or_staged(
        &self,
        x2: &Tensor,
        per_expert: &[Vec<(u32, f32)>],
        active: &[usize],
        n_tokens: usize,
        h: usize,
        decode: bool,
        last_row_ids: &[u32],
    ) -> Result<Tensor> {
        #[cfg(unix)]
        if let Some(slab) = &self.nvme_pool {
            // Stage requests for what this step routes to (decode), or for the
            // routing a following decode step is likely to repeat (the last
            // prefill row).  Non-blocking: the stager thread does the reads.
            if decode {
                for &e in active {
                    slab.acquire(self.layer, e as u32);
                }
            } else {
                for &e in last_row_ids {
                    slab.acquire(self.layer, e);
                }
            }
            let mut staged: Vec<(usize, Arc<Ds4StagedExpert>)> = Vec::new();
            let mut host: Vec<usize> = Vec::new();
            for &e in active {
                // `contains` first: a miss is the common case on a cold slab
                // and this keeps it to a hash probe (no recency bump, no
                // payload handle) before the lookup that dispatches.
                if !slab.contains(self.layer, e as u32) {
                    host.push(e);
                    continue;
                }
                match slab.lookup(self.layer, e as u32) {
                    Some(expert) => staged.push((e, expert)),
                    // Evicted between the two calls: the host path runs.
                    None => host.push(e),
                }
            }
            if !staged.is_empty() && host.is_empty() {
                // Run the whole step from the slab only when *every* routed
                // expert of this step is staged.  A partly-staged step runs
                // entirely on the host instead: splitting the routed sum
                // between two buffers and adding them would reorder the
                // per-expert accumulation, and because the staged-vs-host
                // split depends on background stager timing the output would
                // then vary step-to-step within float-associativity noise.
                // Whole-step gating keeps the logits bit-identical to the
                // all-host path (the historical behaviour) while still taking
                // the SSD path whenever the slab holds the working set — the
                // steady-state case the tier exists for.
                return self.run_staged(x2, per_expert, &staged, n_tokens, h);
            }
        }
        let _ = (decode, last_row_ids);
        self.host_experts(x2, per_expert, active, n_tokens, h, decode)
    }

    /// Run `staged` experts over their token buckets and return the weighted
    /// sum `[n_tokens, h]` — the same arithmetic as [`Moe::host_experts`], so
    /// the two can be added for the experts each tier covers.
    fn run_staged(
        &self,
        x2: &Tensor,
        per_expert: &[Vec<(u32, f32)>],
        staged: &[(usize, Arc<Ds4StagedExpert>)],
        n_tokens: usize,
        h: usize,
    ) -> Result<Tensor> {
        let dev = x2.device();
        let mut gates: Vec<Tensor> = Vec::with_capacity(staged.len());
        let mut ups: Vec<Tensor> = Vec::with_capacity(staged.len());
        let mut sel: Vec<(usize, Option<Tensor>, Tensor)> = Vec::with_capacity(staged.len());
        for (e, _) in staged {
            if n_tokens == 1 && per_expert[*e].len() == 1 {
                sel.push((*e, None, x2.clone()));
                continue;
            }
            let token_idx: Vec<u32> = per_expert[*e].iter().map(|(t, _)| *t).collect();
            let count = token_idx.len();
            if count == 0 {
                continue;
            }
            let idx = Tensor::from_vec(token_idx, count, dev)?;
            let x_sel = x2.index_select(&idx, 0)?;
            sel.push((*e, Some(idx), x_sel));
        }
        // The staged expert for each surviving selection, in `sel` order.
        let by_expert: std::collections::HashMap<usize, &Arc<Ds4StagedExpert>> =
            staged.iter().map(|(e, x)| (*e, x)).collect();
        for (e, _, x_sel) in &sel {
            let expert = by_expert[e];
            gates.push(clamp_gate(expert.gate.forward(x_sel)?, expert.clamp)?);
        }
        for (e, _, x_sel) in &sel {
            let expert = by_expert[e];
            ups.push(clamp_up(expert.up.forward(x_sel)?, expert.clamp)?);
        }
        if dev.is_cpu() && n_tokens > 1 {
            let mut y = vec![0f32; n_tokens * h];
            for (((e, _, _), gate), up) in sel.iter().zip(gates).zip(ups) {
                let expert = by_expert[e];
                let gg = (crate::precise::silu_with_policy(&gate, false)? * up)?;
                let out = expert.down.forward(&gg)?;
                crate::moe::accumulate_cpu_expert(
                    &out, h, per_expert[*e].iter().copied(), &mut y
                )?;
            }
            return Tensor::from_vec(y, (n_tokens, h), dev);
        }
        let mut y = Tensor::zeros((n_tokens, h), DType::F32, dev)?;
        for (((e, idx, _), gate), up) in sel.iter().zip(gates).zip(ups) {
            let expert = by_expert[e];
            let gg = (crate::precise::silu_with_policy(&gate, false)? * up)?;
            let out = expert.down.forward(&gg)?;
            if let Some(idx) = idx {
                let w: Vec<f32> = per_expert[*e].iter().map(|(_, w)| *w).collect();
                let w = Tensor::from_vec(w, (idx.elem_count(), 1), dev)?;
                y = y.index_add(idx, &out.broadcast_mul(&w)?, 0)?;
            } else {
                y = (y + out.affine(per_expert[*e][0].1 as f64, 0.0)?)?;
            }
        }
        Ok(y)
    }

    /// The MoE block with a device expert pool: routed experts resident in
    /// the pool run on the device, the rest on the host, and the two partial
    /// sums are added on the block's output device.
    ///
    /// * Decode (one token per sequence): the resident experts are enqueued
    ///   first (asynchronous launches), then the misses run on the host while
    ///   the device works; every miss is queued for a background upload so
    ///   the next step that routes here finds it resident
    ///   (`JOSHUA_EXPERT_MISS=upload` uploads synchronously instead).
    /// * Prefill: resident experts only — a prompt routes through nearly
    ///   every expert of every layer, and uploading them all would stream the
    ///   whole pool over the bus and evict the decode working set.  The last
    ///   prompt row's routing is queued, so the decode that follows starts
    ///   with its likely experts resident.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_pooled(
        &self,
        pool: &Ds4DevicePool,
        x2: &Tensor,
        per_expert: &[Vec<(u32, f32)>],
        last_row_ids: &[u32],
        n_tokens: usize,
        decode: bool,
        ctx: &DispatchCtx,
        h: usize,
    ) -> Result<Tensor> {
        let dev = &pool.device;
        let mut hits: Vec<(usize, Arc<Ds4DeviceExpert>)> = Vec::new();
        let mut misses: Vec<usize> = Vec::new();
        for (e, bucket) in per_expert.iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            if !pool.pool.admits(self.layer, e as u32) {
                // Host-only format: not a cache miss, never uploaded.
                misses.push(e);
                continue;
            }
            if decode && pool.miss == MissPolicy::Upload {
                let before = pool.pool.generation(self.layer, e as u32);
                pool.pool.acquire(self.layer, e as u32);
                // Uploaded here, not by the uploader: still release the host
                // pages in due course — for a new upload only, not a hit.
                if pool.pool.generation(self.layer, e as u32) != before {
                    pool.uploader.note_resident(self.layer, e as u32);
                }
            }
            // A cached-experts draft reads the pool without refreshing
            // recency, so drafts never decide what gets evicted.
            let slot = if crate::moe::cached_draft() {
                pool.pool.peek(self.layer, e as u32)
            } else {
                pool.pool.lookup(self.layer, e as u32)
            };
            match slot {
                Some(slot) => hits.push((e, slot)),
                None => {
                    misses.push(e);
                    if decode {
                        pool.uploader.request(self.layer, e as u32);
                    }
                }
            }
        }
        if !decode && ctx.seed_prefill {
            for &e in last_row_ids {
                pool.uploader.request(self.layer, e);
            }
        }

        let timing: &PhaseTiming = if decode {
            &pool.decode
        } else {
            &ctx.prefill_timing
        };
        PhaseTiming::add(&timing.miss_experts, misses.len() as u64);
        if pool.probe_pages {
            // Was what the host is about to run in RAM, or is it about to
            // come from disk?  Probed before the prefetch below so the
            // answer is the state the step found, not the one it made.
            for &e in &misses {
                let handle = self.experts[e].prefetch.as_ref();
                if std::env::var("JOSHUA_DS4_PROBE_DEBUG").as_deref() == Ok("1") {
                    let rp = handle.and_then(|h| h.resident_pages());
                    eprintln!(
                        "DBG probe layer={} e={e} handle={} resident_pages={:?}",
                        self.layer,
                        handle.is_some(),
                        rp
                    );
                }
                if let Some((res, total)) = handle.and_then(|h| h.resident_pages()) {
                    PhaseTiming::add(&timing.miss_pages, total as u64);
                    PhaseTiming::add(&timing.miss_pages_resident, res as u64);
                    if res == total {
                        PhaseTiming::add(&timing.miss_experts_resident, 1);
                    }
                }
            }
        }

        // Device part first: the launches are asynchronous, so the host
        // misses below overlap with them.
        let t0 = std::time::Instant::now();
        let y_dev = if hits.is_empty() {
            None
        } else {
            let x_dev = crate::moe::on_device(x2, dev)?;
            Some(if n_tokens == 1 {
                Self::pooled_decode(&hits, per_expert, &x_dev)?
            } else {
                Self::pooled_prefill(&hits, per_expert, &x_dev, n_tokens, h)?
            })
        };
        let t1 = std::time::Instant::now();
        let y_host = if misses.is_empty() {
            None
        } else {
            // The release hook must not drop these experts' pages while the
            // host kernels read them.
            let keys: Vec<(u32, u32)> = misses.iter().map(|&e| (self.layer, e as u32)).collect();
            let _busy = BusyGuard::new(&pool.busy, keys);
            let x_host = crate::moe::on_device(x2, &self.expert_device)?;
            Some(self.host_experts(&x_host, per_expert, &misses, n_tokens, h, decode)?)
        };
        let t2 = std::time::Instant::now();
        // The handles this layer launched on go back to the pool's retire
        // list: freed at the next `reclaim`, after a read-back proved the
        // launches complete, even if the uploader evicts them meanwhile.
        for (_, slot) in hits {
            pool.pool.retire(slot);
        }
        let out_device = x2.device();
        let y = match (y_dev, y_host) {
            (Some(d), Some(hst)) => {
                let d = crate::moe::on_device(&d, out_device)?;
                let hst = crate::moe::on_device(&hst, out_device)?;
                (d.as_ref() + hst.as_ref())?
            }
            (Some(y), None) | (None, Some(y)) => {
                crate::moe::on_device(&y, out_device)?.into_owned()
            }
            (None, None) => Tensor::zeros((n_tokens, h), DType::F32, out_device)?,
        };
        let t3 = std::time::Instant::now();
        PhaseTiming::add(&timing.device_launch_ns, (t1 - t0).as_nanos() as u64);
        PhaseTiming::add(&timing.host_ns, (t2 - t1).as_nanos() as u64);
        PhaseTiming::add(&timing.device_wait_ns, (t3 - t2).as_nanos() as u64);
        Ok(y)
    }

    /// Decode over the resident experts: `x_dev` is the one row `[1, h]`;
    /// each expert's output is scaled by its routing weight (a host scalar,
    /// no upload) and the outputs are summed.
    fn pooled_decode(
        hits: &[(usize, Arc<Ds4DeviceExpert>)],
        per_expert: &[Vec<(u32, f32)>],
        x_dev: &Tensor,
    ) -> Result<Tensor> {
        let mut acc: Option<Tensor> = None;
        for (e, slot) in hits {
            let w = per_expert[*e].first().map_or(0.0, |(_, w)| *w) as f64;
            let out = slot.forward(x_dev)?.affine(w, 0.0)?;
            acc = Some(match acc {
                None => out,
                Some(a) => (a + out)?,
            });
        }
        acc.ok_or_else(|| candle_core::Error::Msg("deepseek4: no resident expert to run".into()))
    }

    /// Prefill over the resident experts: one packed token-index buffer and
    /// one packed routing-weight buffer per layer (a single upload each);
    /// each expert gathers its rows through a narrowed view, and the
    /// weighted outputs are scattered back with one `index_add`.
    fn pooled_prefill(
        hits: &[(usize, Arc<Ds4DeviceExpert>)],
        per_expert: &[Vec<(u32, f32)>],
        x_dev: &Tensor,
        n_tokens: usize,
        h: usize,
    ) -> Result<Tensor> {
        let dev = x_dev.device();
        // One packed index/weight buffer per layer: their size is the sum of
        // the hits' per-expert rows, so reserve it up front.
        let total: usize = hits.iter().map(|(e, _)| per_expert[*e].len()).sum();
        let mut idx_all: Vec<u32> = Vec::with_capacity(total);
        let mut w_all: Vec<f32> = Vec::with_capacity(total);
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(hits.len());
        for (e, _) in hits {
            let off = idx_all.len();
            for (t, w) in &per_expert[*e] {
                idx_all.push(*t);
                w_all.push(*w);
            }
            spans.push((off, idx_all.len() - off));
        }
        let total = idx_all.len();
        let idx_t = Tensor::from_vec(idx_all, total, dev)?;
        let w_t = Tensor::from_vec(w_all, (total, 1), dev)?;
        let mut outs: Vec<Tensor> = Vec::with_capacity(hits.len());
        for ((_, slot), (off, count)) in hits.iter().zip(spans) {
            let idx = idx_t.narrow(0, off, count)?;
            let x_sel = x_dev.index_select(&idx, 0)?;
            outs.push(
                slot.forward(&x_sel)?
                    .broadcast_mul(&w_t.narrow(0, off, count)?)?,
            );
        }
        let all = Tensor::cat(&outs, 0)?;
        Tensor::zeros((n_tokens, h), DType::F32, dev)?.index_add(&idx_t, &all, 0)
    }
}


// ─── Layer + model ───────────────────────────────────────────────────────────

/// The layers whose caches one layer reads (`None` for a window-only layer)
/// and whether it picks its own top-k compressed rows.
struct LayerRole {
    kv_source: Option<usize>,
    key_source: Option<usize>,
    index_source: bool,
}

/// Every layer's [`LayerRole`].  V4: a compressed layer is its own source
/// and a CSA (ratio 4) layer also its own indexer.  V4.1: a layer carrying a
/// compressor publishes the compressed stream, one carrying
/// `indexer.attn_k` the index keys, and one carrying `indexer.attn_q_b`
/// scores top-k; each compressed layer reads the latest publisher of each
/// (llama.cpp `llama_model_deepseek41::load_arch_tensors`).
fn layer_roles(cfg: &Config, has: &dyn Fn(&str) -> bool) -> Result<Vec<LayerRole>> {
    let mut roles = Vec::with_capacity(cfg.n_layer);
    let (mut kv_src, mut key_src) = (None, None);
    for i in 0..cfg.n_layer {
        let ratio = cfg.compress_ratios[i];
        let p = format!("blk.{i}");
        if !cfg.v41 {
            let own = (ratio != 0).then_some(i);
            roles.push(LayerRole {
                kv_source: own,
                key_source: own,
                index_source: ratio == CSA_RATIO,
            });
            continue;
        }
        if has(&format!("{p}.attn_compressor_kv.weight")) {
            kv_src = Some(i);
        }
        if has(&format!("{p}.indexer.attn_k.weight")) {
            key_src = Some(i);
        }
        let index_source = has(&format!("{p}.indexer.attn_q_b.weight"));
        if ratio == 0 {
            roles.push(LayerRole {
                kv_source: None,
                key_source: None,
                index_source: false,
            });
            continue;
        }
        let Some(src) = kv_src else {
            candle_core::bail!("deepseek41: layer {i} reads a compressed stream before any layer publishes one");
        };
        if cfg.compress_ratios[src] != ratio {
            candle_core::bail!(
                "deepseek41: layer {i} compresses at ratio {ratio} but reads layer {src}, compressed at {}",
                cfg.compress_ratios[src]
            );
        }
        if index_source && key_src.is_none() {
            candle_core::bail!("deepseek41: layer {i} scores index keys before any layer publishes them");
        }
        if src == i && ratio != 1 && !has(&format!("{p}.attn_compressor_gate.weight")) {
            candle_core::bail!("deepseek41: layer {i} compresses {ratio} tokens per row but has no pooling gate");
        }
        roles.push(LayerRole {
            kv_source: Some(src),
            key_source: key_src,
            index_source,
        });
    }
    Ok(roles)
}

struct Layer {
    /// V4.1 engram, added into the stream before the layer.
    engram: Option<Engram>,
    attn_norm: RmsNorm,
    attn: Attention,
    ffn_norm: RmsNorm,
    ffn: FeedForward,
    hc_attn: HyperConnection,
    hc_ffn: HyperConnection,
}

enum FeedForward {
    Moe(Moe),
}

impl FeedForward {
    fn forward(
        &self,
        xs: &Tensor,
        input_ids: &Tensor,
        ctx: DispatchCtx,
    ) -> Result<(Tensor, Vec<u32>)> {
        match self {
            Self::Moe(m) => m.forward(xs, input_ids, ctx),
        }
    }
}

/// A layer's state between its attention and FFN halves: the normalized
/// FFN input, and the stream + mix the FFN output is expanded back with.
/// (The batched decode runs the FFN once over every sequence's input.)
struct FfnInput {
    h: Tensor, // [1, s, d]
    /// The FFN input before `ffn_norm`: what the cross-layer expert
    /// predictor feeds to later layers' norms and gates.
    x: Tensor, // [1, s, d]
    stream: Stream,
    mix: HcMix,
}

impl FfnInput {
    fn finish(self, out: &Tensor, v41: bool) -> Result<Stream> {
        self.stream.leave(out, self.mix, v41)
    }
}

impl Layer {
    /// The engram (V4.1), the attention sublayer, and entry into the FFN
    /// sublayer for `stream` at positions `[offset, offset + s)`.
    /// `history` holds the sequence's tokens up to `offset + s` (the engram
    /// hashes preceding n-grams); `kvs` is every layer's cache.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        cfg: &Config,
        kvs: &mut [KvState],
        l: usize,
        mut stream: Stream,
        offset: usize,
        history: &[u32],
        max_seq: usize,
    ) -> Result<FfnInput> {
        crate::activation_trace::position(offset);
        crate::activation_trace::record("ds-input", &stream.xs)?;
        let seq = stream.xs.dim(1)?;
        if let (Some(eg), Some(ecfg)) = (&self.engram, &cfg.engram) {
            if history.len() < offset + seq {
                candle_core::bail!("deepseek41: the engram needs the token history of every input position");
            }
            stream.xs = eg.forward(&stream.xs, ecfg.rows(eg.index, history, offset, seq))?;
        }
        crate::activation_trace::record("ds-engram", &stream.xs)?;
        let (x, mix) = stream.enter(&self.hc_attn, cfg)?;
        crate::activation_trace::record("ds-attn-enter", &x)?;
        let h = self.attn_norm.forward(&x)?;
        crate::activation_trace::record("ds-attn-norm", &h)?;
        let h = self.attn.forward(kvs, l, &h, offset, max_seq)?;
        crate::activation_trace::record("ds-attn-out", &h)?;
        let stream = stream.leave(&h, mix, cfg.v41)?;
        crate::activation_trace::record("ds-attn-leave", &stream.xs)?;
        let (x, mix) = stream.enter(&self.hc_ffn, cfg)?;
        crate::activation_trace::record("ds-ffn-enter", &x)?;
        Ok(FfnInput {
            h: self.ffn_norm.forward(&x)?,
            x,
            stream,
            mix,
        })
    }
}

/// A quantized DeepSeek-V4 model loaded from GGUF.
/// The immutable, weight-bearing half of a DeepSeek-V4 model.
///
/// Holds every weight tensor, the rotary/compressor/reference tables, the
/// mmap backing, and the residency backend — nothing here is mutated after
/// load (the qwen3moe/deepseek2 pattern from #60).  Wrapped in an `Arc` and
/// shared by every [`ModelWeights`] session derived via
/// [`ModelWeights::new_session`]: a second concurrent request on an
/// accelerator reuses the already-uploaded dense set instead of reloading it.
struct Shared {
    tok_embeddings: crate::token_embedding::TokenEmbedding,
    layers: Vec<Layer>,

    cfg: Config,
    norm: RmsNorm,
    output: QMatMul,
    /// V4's learned hyper-connection head `(fn, base, scale)`; V4.1 has none
    /// and collapses with the last sublayer's carried pre-mix.
    hc_head: Option<(QMatMul, Tensor, Tensor)>,
    hc_mult: usize,
    hc_eps: f64,
    max_seq: usize,
    device: Device,
    /// The model mapping, retained so prefill can prefetch whole layers.
    mmap: Option<std::sync::Arc<memmap2::Mmap>>,
    /// The model file, retained so prefill can run a layer-ahead pread
    /// prefetch thread (see [`crate::mmap_tensor::LayerPrefetcher`]).
    file: Option<std::sync::Arc<std::fs::File>>,
    /// Per-layer expert byte ranges in the mapping (see
    /// [`crate::gguf_ext::GgufHeader::layer_expert_ranges`]).
    layer_expert_ranges: Vec<Option<(usize, usize)>>,
    /// Executes residency for the hot set: CPU madvise, plus the device
    /// pool's uploader when one exists.  Built once at load from the
    /// per-expert handles.
    residency: std::sync::Arc<dyn crate::residency::ExpertResidency>,
    /// The resolved Engram residency (a separate policy from the routed
    /// experts), for the separate engram residency metric/event.
    engram_residency: crate::placement::EngramResidency,
    /// The device expert pool (see [`ModelWeights::from_gguf_mmap_placed`]),
    /// kept for diagnostics; the MoE blocks hold their own handles.
    device_pool: Option<Arc<Ds4DevicePool>>,
    /// The Tier-3 SSD staging slab (see
    /// [`ModelWeights::from_gguf_mmap_placed`]), kept for diagnostics; the MoE
    /// blocks hold their own handles.
    #[cfg(unix)]
    nvme_pool: Option<Arc<Ds4NvmePool>>,
}

/// Fresh per-layer caches for `layers`.
fn new_kv(layers: &[Layer], dev: &Device, max_seq: usize) -> Result<Vec<KvState>> {
    layers.iter().map(|l| KvState::new(&l.attn, dev, max_seq)).collect()
}

impl Shared {
    fn new_kv(&self) -> Result<Vec<KvState>> {
        new_kv(&self.layers, &self.device, self.max_seq)
    }

    /// Collapse the final stream and project to f32 logits — for the last
    /// position only (`last_only`), or for every row.
    fn logits(&self, stream: &Stream, last_only: bool) -> Result<Tensor> {
        // Normal prefill needs only the final row. Select it before the
        // learned head and collapse; verification still processes every row.
        let stream = if last_only {
            let last = stream.xs.dim(1)?.saturating_sub(1);
            Stream {
                xs: stream.xs.narrow(1, last, 1)?,
                pre: stream
                    .pre
                    .as_ref()
                    .map(|pre| pre.narrow(1, last, 1))
                    .transpose()?,
            }
        } else {
            stream.clone()
        };
        let (_, seq, hc, d) = stream.xs.dims4()?;
        let pre = match (&self.hc_head, &stream.pre) {
            // pre = sigmoid(mixes * scale + base) + eps
            (Some((hc_fn, base, scale)), _) => {
                let flat = stream.xs.reshape((seq, hc * d))?;
                let mixes = hc_fn.forward(&rms_rows(&flat, self.cfg.rms_eps)?)?; // [s, hc]
                sigmoid(&mixes.broadcast_mul(scale)?.broadcast_add(base)?)?
                    .affine(1.0, self.hc_eps)?
                    .unsqueeze(0)?
            }
            (None, Some(pre)) => pre.clone(),
            (None, None) => candle_core::bail!("deepseek4: no hyper-connection head"),
        };
        let y = hc_collapse(&stream.xs, &pre)?.squeeze(0)?; // [s, d]
        let y = self.norm.forward(&y)?;
        self.output.forward(&y)?.to_dtype(DType::F32)
    }
}

/// A quantized DeepSeek-V4 model: one shared set of weights plus per-session
/// mutable state (KV caches, batched-KV, the speculative-routing predictor and
/// the hot-expert cache).  Sessions are derived from one template via
/// [`ModelWeights::new_session`] (one `Arc` clone of the weights, no re-read,
/// no re-upload).
pub struct ModelWeights {
    shared: std::sync::Arc<Shared>,
    /// Per-layer KV cache — the primary per-session tensor state.
    kv: Vec<KvState>,
    /// Per-sequence KV state for batched `forward_sequences` decode:
    /// `[seq][layer]`.  Persistent across steps (unlike a fresh-per-call
    /// cache) so multi-token batched generation keeps each sequence's
    /// attention history.  Reset via [`ModelWeights::reset_batch_kv`].
    kv_seq: Vec<Vec<KvState>>,
    /// The tokens this session has seen, by position (the V4.1 engram
    /// hashes each position's preceding n-grams), and the batched path's
    /// per-sequence equivalent.
    history: Vec<u32>,
    history_seq: Vec<Vec<u32>>,
    /// Routed-expert ids of the most recent forward pass, per layer index
    /// (see [`ModelWeights::last_routed_experts`]).  The prediction source
    /// for the speculative decode prefetch.
    last_routed: Vec<Vec<u32>>,
    /// Which experts a decode step fetches ahead of its expert matmuls
    /// (see [`crate::moe::predict`]) and the cross-layer lookahead.
    predict_mode: crate::moe::predict::PredictMode,
    predict_depth: usize,
    /// This step's cross-layer guess per layer (the nearest one made), kept
    /// to score it against the routing; empty where none was made.
    cross_guess: Vec<Vec<u32>>,
    /// Routing-frequency LRU hot-expert cache (per-session bookkeeping; budget
    /// set after load via [`ModelWeights::set_pin_hot_experts`], CLI flag
    /// `--pin-hot-experts`).  Records routing, re-selects the hot set every
    /// [`crate::hot_experts::REFRESH_STEPS`] decode steps, and reports newly
    /// hot experts for the residency backend.
    hot_experts: crate::hot_experts::HotExpertCache,
    /// Dispatch settings for the streamed prefill in progress (set per
    /// chunk by the streaming runner; per session, never shared).
    stream_ctx: DispatchCtx,
    /// The last multi-position pass pending rollback
    /// ([`Self::forward_all_logits`] / [`Self::truncate_kv_cache`]).
    verify: Option<VerifyCheckpoint>,
    /// Recurrent-state copies at prefill/turn boundaries.  DeepSeek-V4's
    /// ring and streaming compressors keep no history, so an edited
    /// conversation can only resume from a boundary where a copy was taken.
    prefix: PrefixCheckpoints,
    /// This session's prefill time split (taken and logged at the end of
    /// each prefill).  Per session: concurrent prefills must not take each
    /// other's counters.
    prefill_timing: Arc<PhaseTiming>,
}

// Routed experts (see `crate::moe::is_routed_expert`) are the only weights
// that stay CPU-resident on an accelerator; everything else is dense and can
// be dequantized onto the device (M4).
use crate::moe::is_routed_expert;

/// Small GGUF reader over the memory-mapped file.
struct Reader<R: Read + Seek> {
    ct: gguf_file::Content,
    /// Raw header with every tensor's dtype as its GGUF id, including types
    /// candle cannot represent (IQ2_XXS experts, I32 id tables).
    raw: Option<GgufHeader>,
    reader: R,
    device: Device,
    /// Device the routed-expert tensors are built on: the CPU for every
    /// mapped model (a mapped expert is borrowed as CPU storage; a device
    /// expert cache uploads from it), `device` for a streamed load.  See
    /// [`Moe::expert_device`].
    expert_device: Device,
    mmap: Option<std::sync::Arc<memmap2::Mmap>>,
    /// The model file, for the layer-ahead pread prefetch thread.
    file: Option<std::sync::Arc<std::fs::File>>,
    #[cfg(feature = "distributed")]
    cluster: Option<Arc<crate::distributed::session::ClusterSession>>,
}

impl<R: Read + Seek> Reader<R> {
    /// [`Reader::qtensor`] built on `device` rather than the model's.
    fn qtensor_on(&mut self, name: &str, device: &Device) -> Result<QTensor> {
        let model_device = std::mem::replace(&mut self.device, device.clone());
        let qt = self.qtensor(name);
        self.device = model_device;
        qt
    }

    /// A byte-range prefetch (`MADV_WILLNEED`) handle over `name`'s mapped
    /// data, used to promote the Engram n-gram table into RAM at load when
    /// the placement policy asks for it.  `None` when the weights are not
    /// mmap-backed (a streamed CPU load has no mapping to prefetch) or the
    /// range cannot be borrowed.
    fn engram_prefetch_handle(
        &self,
        name: &str,
        dtype: candle_core::quantized::GgmlDType,
    ) -> Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>> {
        let mmap = self.mmap.as_ref()?;
        let raw = self.raw.as_ref()?;
        let info = raw.tensors.get(name)?;
        let byte_offset = raw.tensor_data_offset.saturating_add(info.offset) as usize;
        let (block_size, type_size) = (dtype.block_size(), dtype.type_size());
        let n_blocks = if block_size > 0 {
            info.elem_count() / block_size
        } else {
            0
        };
        if n_blocks == 0 || type_size == 0 {
            return None;
        }
        crate::mmap_tensor::prefetch_handle(mmap, dtype, byte_offset, n_blocks)
    }

    fn qtensor(&mut self, name: &str) -> Result<QTensor> {
        // Tensors candle cannot represent never make it into `ct`; borrow them
        // from the mapping (or read + decode) using the raw header instead.
        if let Some(raw) = &self.raw {
            // Accelerator devices cannot borrow (the blocks are CPU storage),
            // and decoding a routed-expert IQ2_XXS tensor to f32 is an
            // order-of-magnitude memory blow-up (the experts alone are ~40 GB
            // of 2-bit data, ~640 GB as f32), so routed experts stay on the
            // CPU (the design always keeps the expert pool in host RAM on an
            // accelerator via `expert_device`).  Dense raw-dtype tensors are
            // small enough (~GiB) to dequantize onto the accelerator (M4:
            // dense set on OpenCl).  A streamed CPU load decodes to f32 too —
            // only practical for small models; the mmap path is the
            // production one.
            let raw_only = raw
                .tensors
                .get(name)
                .filter(|i| !crate::gguf_ext::is_candle_supported(i.dtype));
            if let Some(info) = raw_only {
                if !self.device.is_cpu() && is_routed_expert(name) {
                    candle_core::bail!(
                        "deepseek4: tensor `{name}` has GGUF dtype {} which is only supported on the CPU device (routed expert)",
                        info.dtype
                    );
                }
            }
            if let Some(qt) =
                raw.load_raw_only(name, self.mmap.as_ref(), &mut self.reader, &self.device)?
            {
                return Ok(qt);
            }
        }
        if let Some(mmap) = &self.mmap {
            return crate::mmap_tensor::qtensor_from_mmap_with_backing(
                &self.ct,
                mmap,
                &mut self.reader,
                name,
                &self.device,
                self.file.is_some(),
            );
        }
        // No mapping (CPU): quantized/f16 tensors are decoded to f32 so the
        // streamed path shares the mmap path's f32-activation matmul
        // semantics (same rationale as above).  F32 tensors keep candle's
        // reader, which is exact for them.  This requires the raw header to
        // locate + size the tensor's bytes (candle's `TensorInfo` has no
        // on-disk offset); `ModelWeights::from_gguf` (raw = None) falls
        // through to candle's own reader instead.
        if self.raw.is_some() {
            let decode = self.ct.tensor_infos.get(name).map(|info| {
                (
                    crate::gguf_ext::ggml_id_from_dtype(info.ggml_dtype),
                    info.shape.clone(),
                )
            });
            if let Some((dtype, shape)) = decode {
                if let Some(f32s) = crate::quant_matmul::decode_raw_to_f32(
                    dtype,
                    &self.raw_bytes_from(name)?,
                    shape.elem_count(),
                )? {
                    let t = Tensor::from_vec(f32s, shape, &self.device)?;
                    return QTensor::quantize(&t, GgmlDType::F32);
                }
            }
        }
        self.ct.tensor(&mut self.reader, name, &self.device)
    }

    /// Read a tensor's raw bytes from the underlying reader using the raw
    /// header (works for dtypes candle cannot describe).
    fn raw_bytes_from(&mut self, name: &str) -> Result<Vec<u8>> {
        match &self.raw {
            Some(raw) => raw.read_tensor_bytes(&mut self.reader, name),
            None => candle_core::bail!("deepseek4: no raw header for `{name}`"),
        }
    }

    /// Load an I32 tensor (GGUF dtype 26) as f32.  Used for the routed-expert
    /// id tables in hash layers, which candle's dtype table cannot name.
    fn i32_to_f32_tensor(&mut self, name: &str) -> Result<Tensor> {
        let is_i32 = self
            .raw
            .as_ref()
            .and_then(|r| r.tensors.get(name))
            .map(|info| info.dtype == 26)
            .unwrap_or(false);
        if !is_i32 {
            return self.f32_tensor(name);
        }
        let dims = self
            .raw
            .as_ref()
            .and_then(|r| r.tensors.get(name))
            .map(|info| info.dims.clone())
            .unwrap_or_default();
        let bytes = self.raw_bytes_from(name)?;
        let mut vals = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            vals.push(i32::from_le_bytes(chunk.try_into().unwrap()) as f32);
        }
        Tensor::from_vec(vals, dims, &self.device)
    }
    fn qmatmul(&mut self, name: &str) -> Result<QMatMul> {
        crate::precise::qmatmul(self.qtensor(name)?)
    }
    fn qmatmul_opt(&mut self, name: &str) -> Result<Option<QMatMul>> {
        // Distinguish "absent" from "present but failed to load": a tensor
        // that exists but cannot be decoded must error, not silently fall
        // back to a different weight (e.g. tied embeddings for the head).
        if self.has(name) {
            Ok(Some(self.qmatmul(name)?))
        } else {
            Ok(None)
        }
    }
    fn rms_norm(&mut self, name: &str, eps: f64) -> Result<RmsNorm> {
        RmsNorm::from_qtensor(self.qtensor(name)?, eps)
    }
    fn f32_tensor(&mut self, name: &str) -> Result<Tensor> {
        self.qtensor(name)?
            .dequantize(&self.device)?
            .to_dtype(DType::F32)
    }
    fn hyper_connection(&mut self, p: &str) -> Result<HyperConnection> {
        HyperConnection::new(
            self.qmatmul(&format!("{p}_fn.weight"))?,
            self.f32_tensor(&format!("{p}_base.weight"))?,
            &self.f32_tensor(&format!("{p}_scale.weight"))?,
        )
    }
    fn has(&self, name: &str) -> bool {
        // `ct` only carries tensors whose dtype candle can name; the raw
        // header is the source of truth for the rest (IQ2_XXS, I32, ...),
        // which `to_candle_content` drops.  Without this a real tensor in
        // such a format would be reported absent and silently swapped for
        // a different weight.
        self.ct.tensor_infos.contains_key(name)
            || self
                .raw
                .as_ref()
                .is_some_and(|r| r.tensors.contains_key(name))
    }
}

impl ModelWeights {
    /// Load a `deepseek4` GGUF.
    pub fn from_gguf<R: Read + Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        Self::from_gguf_mmap(ct, None, reader, device, None, None, 0)
    }

    /// Load with weights borrowed in place from `mmap` where possible.
    ///
    /// `raw` is the GGUF header with raw dtype ids (see [`crate::gguf_ext`]);
    /// it carries the IQ2_XXS and I32 tensors that candle's [`GgmlDType`]
    /// cannot represent and that are therefore absent from `ct`.
    pub fn from_gguf_mmap<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<&GgufHeader>,
        reader: &mut R,
        device: &Device,
        mmap: Option<std::sync::Arc<memmap2::Mmap>>,
        file: Option<std::sync::Arc<std::fs::File>>,
        n_ctx: usize,
    ) -> Result<Self> {
        Self::from_gguf_mmap_placed(
            ct,
            raw,
            reader,
            device,
            device,
            mmap,
            file,
            n_ctx,
            None,
            crate::placement::EngramTier::Auto,
            crate::placement::SsdExpertCache::Unset,
        )
    }

    /// [`ModelWeights::from_gguf_mmap`] with an explicit expert placement and
    /// a VRAM expert-cache budget.
    ///
    /// A mapped model's routed experts are *always* borrowed from the mapping
    /// on the host (IQ2_XXS gate/up + Q2_K down; the ~72 GiB pool of
    /// V4-Flash never fits a card).  `device_expert_cache_bytes` (> 0) adds a
    /// bounded device pool over them: a byte-budgeted LRU of experts
    /// uploaded to `device`, filled by a background uploader from the
    /// routing (decode misses, the routing-frequency hot set, the last
    /// prompt row), consulted by every MoE layer — resident experts run on
    /// the device, the rest on the host, in the same forward pass.  The
    /// pool needs an IQ2_XXS kernel, which only the OpenCL and SYCL backends (and, for
    /// tests, the CPU, where a slot shares the host tensors) has; on other
    /// accelerators the budget is ignored with a log line.
    ///
    /// `expert_device` is the engine's resolved expert placement: an OpenCL or
    /// SYCL
    /// device there means "run the routed experts on the device", which
    /// this loader can only honour through the pool — without a budget it
    /// logs and keeps them on the host.
    ///
    /// `n_ctx` is the engine's configured context length.  The KV caches are
    /// sized to `min(context_length, KV_CAP, n_ctx)`; 0 means "no engine
    /// limit".  This matters on an accelerator: the dense weights already
    /// occupy most of VRAM, so an engine serving 4K tokens must not reserve
    /// the 256K cap (several GiB) and fail the first attention call.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_mmap_placed<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<&GgufHeader>,
        reader: &mut R,
        device: &Device,
        expert_device: &Device,
        mmap: Option<std::sync::Arc<memmap2::Mmap>>,
        file: Option<std::sync::Arc<std::fs::File>>,
        n_ctx: usize,
        device_expert_cache_bytes: Option<u64>,
        // Where the Engram n-gram tables are resident (a separate policy from
        // the routed experts).  See [`crate::placement::EngramTier`].
        engram_tier: crate::placement::EngramTier,
        // The Tier-3 SSD staging slab's budget policy (see
        // [`resolve_ssd_expert_cache_bytes`]).
        ssd_expert_cache: crate::placement::SsdExpertCache,
    ) -> Result<Self> {
        Self::load_gguf(
            ct,
            raw,
            reader,
            device,
            expert_device,
            mmap,
            file,
            n_ctx,
            device_expert_cache_bytes,
            engram_tier,
            #[cfg(feature = "distributed")]
            None,
            ssd_expert_cache,
        )
    }

    #[cfg(feature = "distributed")]
    pub(crate) fn from_gguf_distributed<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: &GgufHeader,
        reader: &mut R,
        mmap: Arc<memmap2::Mmap>,
        n_ctx: usize,
        cluster: Arc<crate::distributed::session::ClusterSession>,
    ) -> Result<Self> {
        Self::load_gguf(
            ct,
            Some(raw),
            reader,
            &Device::Cpu,
            &Device::Cpu,
            Some(mmap),
            None,
            n_ctx,
            None,
            crate::placement::EngramTier::Auto,
            Some(cluster),
            // The distributed path keeps the routed experts on the CPU host
            // pool, so the Tier-3 SSD slab is not engaged there.
            crate::placement::SsdExpertCache::Unset,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_gguf<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<&GgufHeader>,
        reader: &mut R,
        device: &Device,
        expert_device: &Device,
        mmap: Option<Arc<memmap2::Mmap>>,
        file: Option<Arc<std::fs::File>>,
        n_ctx: usize,
        device_expert_cache_bytes: Option<u64>,
        engram_tier: crate::placement::EngramTier,
        #[cfg(feature = "distributed")] cluster: Option<
            Arc<crate::distributed::session::ClusterSession>,
        >,
        ssd_expert_cache: crate::placement::SsdExpertCache,
    ) -> Result<Self> {
        let cfg = Config::from_metadata(&ct.metadata)?;
        #[cfg(feature = "distributed")]
        let local_model = cluster.is_none();
        #[cfg(not(feature = "distributed"))]
        let local_model = true;
        let selected_device = if local_model {
            validated_vulkan_device(
                &ct,
                &cfg,
                device,
                n_ctx,
                mmap.is_some(),
                device_expert_cache_bytes.unwrap_or(0),
            )?
        } else {
            device.clone()
        };
        let device = &selected_device;
        if !(expert_device.is_cpu()
            || expert_device.is_opencl()
            || expert_device.is_sycl()
            || expert_device.is_vulkan()
            || expert_device.is_cuda()
            || expert_device.same_device(device))
        {
            candle_core::bail!(
                "deepseek4: routed experts must live on the model device, an OpenCL, SYCL, Vulkan, CUDA or CPU device, \
                 not {expert_device:?}"
            );
        }
        // Where the device expert pool lives, if one is built at all (see
        // the doc comment above).  Decided up front so the log lines land
        // before the (long) load, and so the streamed path — which decodes
        // the experts to f32 on the model device — never pretends to cache.
        let cache_bytes = device_expert_cache_bytes.unwrap_or(0);
        let is_accel = |d: &Device| {
            d.is_opencl() || (d.is_sycl() && !d.is_sycl_cpu()) || d.is_vulkan() || d.is_cuda()
        };
        let pool_device: Option<Device> = if mmap.is_none() {
            None
        } else if cache_bytes == 0 {
            if is_accel(expert_device) {
                tracing::warn!(
                    "deepseek4: expert placement `device` requested without a VRAM expert-cache budget \
                     (--vram-expert-cache); the routed experts stay on the host"
                );
            }
            None
        } else if is_accel(expert_device) {
            // The B50 configuration: dense set on the CPU (or the device),
            // routed experts cached on the card.
            Some(expert_device.clone())
        } else if is_accel(device) {
            Some(device.clone())
        } else if (device.is_cpu() || device.is_sycl_cpu())
            && (expert_device.is_cpu() || expert_device.is_sycl_cpu())
        {
            Some(Device::Cpu)
        } else {
            tracing::info!(
                "deepseek4: {device:?} has no IQ2_XXS kernel; VRAM expert cache disabled, routed \
                 experts stay on the host"
            );
            None
        };
        // The host form of every routed expert: borrowed from the mapping on
        // the CPU whenever there is one (the source of truth, the CPU path
        // and what the device pool uploads from); a streamed load decodes
        // them to f32 on the model device instead.
        let expert_device = if mmap.is_some() {
            Device::Cpu
        } else {
            device.clone()
        };
        let mut rd = Reader {
            ct,
            raw: raw.cloned(),
            reader,
            device: device.clone(),
            expert_device,
            mmap,
            file,
            #[cfg(feature = "distributed")]
            cluster,
        };

        let tok_embeddings =
            crate::token_embedding::TokenEmbedding::load(rd.qtensor("token_embd.weight")?, device)?;
        let norm = rd.rms_norm("output_norm.weight", cfg.rms_eps)?;
        let output = match rd.qmatmul_opt("output.weight")? {
            Some(o) => o,
            None => rd.qmatmul("token_embd.weight")?,
        };

        let hc_head = if cfg.v41 {
            None
        } else {
            Some((
                rd.qmatmul("output_hc_fn.weight")?,
                rd.f32_tensor("output_hc_base.weight")?,
                rd.f32_tensor("output_hc_scale.weight")?,
            ))
        };

        // Rope tables are capped at the same length as the KV caches: a 1M
        // context config would otherwise allocate ~256 MB of sin/cos tables.
        let max_seq = cfg.context_length.min(KV_CAP);
        // Raw (window-only) layers: plain rope_theta, no YaRN.
        let rotary_raw = Arc::new(rope_table(
            &cfg,
            device,
            cfg.rope_theta,
            false,
            max_seq,
        )?);
        // Compressed layers (CSA/HCA): compress_rope_freq_base + YaRN, used for
        // both the main q/kv and the compressed-KV rows.
        let rotary_compress = Arc::new(rope_table(
            &cfg,
            device,
            cfg.compress_rope_base,
            cfg.yarn.is_some(),
            max_seq,
        )?);

        // Which layer publishes the compressed stream / index keys / top-k
        // each layer reads.  V4 compresses on every compressed layer at a
        // fixed ratio (4 = CSA with overlap and an indexer, 128 = HCA); V4.1
        // compresses only on the few layers that carry a compressor, and the
        // file itself says which layer plays which role (llama.cpp
        // `llama_model_deepseek41::load_arch_tensors`).
        let roles = layer_roles(&cfg, &|n: &str| rd.has(n))?;

        // Engram placement: a separate policy from the routed experts.  The
        // engram tables are always resolved straight from the mapping (never a
        // Tier-1 VRAM or Tier-2 host-slot budget); a resolved `PromoteToRam`
        // additionally prefetches the mapped table range into RAM at load, and
        // `ResolveFromMmap` pins the tables to disk (pages fault lazily).
        let engram_residency = crate::placement::resolve_engram_residency(
            engram_tier,
            crate::placement::available_ram_bytes(),
        );
        let promote_engram = engram_residency == crate::placement::EngramResidency::PromoteToRam;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (i, role) in roles.iter().enumerate() {
            let p = format!("blk.{i}");
            let attn_norm = rd.rms_norm(&format!("{p}.attn_norm.weight"), cfg.rms_eps)?;
            let ffn_norm = rd.rms_norm(&format!("{p}.ffn_norm.weight"), cfg.rms_eps)?;

            let ratio = cfg.compress_ratios[i];
            let compressor = if role.kv_source == Some(i) {
                Some(Compressor::load(
                    &mut rd,
                    &format!("{p}.attn_compressor"),
                    ratio,
                    !cfg.v41 && ratio == CSA_RATIO,
                    cfg.head_dim,
                    cfg.rope_head_dim,
                    cfg.rms_eps,
                    false,
                )?)
            } else {
                None
            };
            let indexer = if role.index_source {
                Some(Indexer {
                    proj: rd.qmatmul(&format!("{p}.indexer.proj.weight"))?,
                    attn_q_b: rd.qmatmul(&format!("{p}.indexer.attn_q_b.weight"))?,
                    compressor: if cfg.v41 {
                        None
                    } else {
                        Some(Compressor::load(
                            &mut rd,
                            &format!("{p}.indexer_compressor"),
                            ratio,
                            true,
                            cfg.index_head_dim,
                            cfg.rope_head_dim,
                            cfg.rms_eps,
                            true,
                        )?)
                    },
                    ratio,
                    n_head: cfg.index_n_head,
                    head_dim: cfg.index_head_dim,
                    rope_head_dim: cfg.rope_head_dim,
                    nope_head_dim: cfg.index_head_dim - cfg.rope_head_dim,
                    softmax_scale: (cfg.index_head_dim as f64).powf(-0.5),
                    topk: cfg.index_topk,
                })
            } else {
                None
            };
            let index_key = if cfg.v41 && role.key_source == Some(i) {
                Some(IndexKey {
                    attn_k: rd.qmatmul(&format!("{p}.indexer.attn_k.weight"))?,
                    k_norm: rd.rms_norm(&format!("{p}.indexer.k_norm.weight"), cfg.rms_eps)?,
                    attn_k_out: cfg.index_head_dim,
                })
            } else {
                None
            };

            let attn = Attention {
                q_a: rd.qmatmul(&format!("{p}.attn_q_a.weight"))?,
                q_norm: rd.rms_norm(&format!("{p}.attn_q_a_norm.weight"), cfg.rms_eps)?,
                q_head_norm: !cfg.v41,
                index_key,
                kv_source: role.kv_source.unwrap_or(i),
                key_source: role.key_source.unwrap_or(i),
                q_b: rd.qmatmul(&format!("{p}.attn_q_b.weight"))?,
                wkv: rd.qmatmul(&format!("{p}.attn_kv.weight"))?,
                kv_norm: rd.rms_norm(&format!("{p}.attn_kv_a_norm.weight"), cfg.rms_eps)?,
                wo_a: rd.qmatmul(&format!("{p}.attn_output_a.weight"))?,
                wo_b: rd.qmatmul(&format!("{p}.attn_output_b.weight"))?,
                attn_sinks: rd.f32_tensor(&format!("{p}.attn_sinks.weight"))?,
                compressor,
                indexer,
                ratio,
                n_head: cfg.n_head,
                head_dim: cfg.head_dim,
                rope_head_dim: cfg.rope_head_dim,
                nope_head_dim: cfg.nope_head_dim,
                o_groups: cfg.o_groups,
                o_lora_rank: cfg.o_lora_rank,
                window_size: cfg.window_size,
                softmax_scale: (cfg.head_dim as f64).powf(-0.5),
                eps: cfg.rms_eps,
                rotary: if ratio != 0 { rotary_compress.clone() } else { rotary_raw.clone() },
                compress_rotary: Some(rotary_compress.clone()),
            };

            let engram = match cfg.engram.as_ref().and_then(|e| e.layer_ids.iter().position(|&l| l == i)) {
                Some(index) => {
                    let hc = cfg.hc_mult;
                    let name = format!("{p}.engram_embd.weight");
                    let table_qt = rd.qtensor_on(&name, &Device::Cpu)?;
                    let engram_dtype = table_qt.dtype();
                    // The mmap byte-range of this layer's table, for optional
                    // RAM promotion at load and reported disk residency.  `None`
                    // on a streamed (non-mmap) load.
                    let prefetch = rd.engram_prefetch_handle(&name, engram_dtype);
                    let table =
                        crate::token_embedding::TokenEmbedding::from_arc(Arc::new(table_qt), &Device::Cpu)?;
                    let key_len = cfg.engram.as_ref().map_or(0, |e| e.key_len);
                    if table.hidden()? != key_len {
                        candle_core::bail!("deepseek41: {p}.engram_embd rows are not {key_len} wide");
                    }
                    let engram = Engram {
                        index,
                        table,
                        wkv: rd.qmatmul(&format!("{p}.engram_wkv.weight"))?,
                        q: rd.f32_tensor(&format!("{p}.engram_q.weight"))?.reshape((hc, ()))?,
                        k: rd.f32_tensor(&format!("{p}.engram_k.weight"))?.reshape((hc, ()))?,
                        eps: cfg.rms_eps,
                        prefetch,
                    };
                    // `ram` tier / ample-RAM `auto`: promote this layer's
                    // working subset into RAM.  `disk`/default leaves the
                    // table pinned to storage (lazy demand faults).
                    if promote_engram {
                        engram.promote_to_ram();
                    }
                    Some(engram)
                }
                None => None,
            };

            let ffn = FeedForward::Moe(load_moe(&mut rd, &p, &cfg, i, i < cfg.n_hash_layer)?);

            layers.push(Layer {
                attn_norm,
                attn,
                ffn_norm,
                ffn,
                engram,
                hc_attn: rd.hyper_connection(&format!("{p}.hc_attn"))?,
                hc_ffn: rd.hyper_connection(&format!("{p}.hc_ffn"))?,
            });
        }

        // KV caches are sized to the configured context, capped so a 1M-token
        // config does not silently reserve ~20 GB of CPU RAM per instance, and
        // further capped by the engine's own `n_ctx`.  The cap is a hard limit
        // enforced in `forward` (clear error if hit).
        let mut kv_cap = cfg.context_length.min(KV_CAP);
        if n_ctx != 0 {
            kv_cap = kv_cap.min(n_ctx);
        }
        let kv_states = new_kv(&layers, device, kv_cap)?;
        let hc_mult = cfg.hc_mult;
        let hc_eps = cfg.hc_eps;

        let layer_expert_ranges = rd
            .raw
            .as_ref()
            .map(|r| r.layer_expert_ranges(cfg.n_layer))
            .unwrap_or_default();
        let mmap = rd.mmap.clone();
        let file = rd.file.clone();
        // Shards retain their own mappings. Do not expose whole expert ranges
        // to the layer-ahead or residency prefetch paths.
        #[cfg(feature = "distributed")]
        let (mmap, file, layer_expert_ranges) = if rd.cluster.is_some() {
            (None, None, Vec::new())
        } else {
            (mmap, file, layer_expert_ranges)
        };

        let n_expert = cfg.n_expert;
        // The device expert pool spans every layer (one LRU keyed by
        // (layer, expert), so a layer with skewed routing can hold more
        // experts than an even split would give it); every MoE block gets a
        // handle for lookups and warming requests.
        let device_pool =
            pool_device.and_then(|dev| build_device_pool(&layers, &dev, cache_bytes, file.clone()));
        if let Some(pool) = &device_pool {
            for layer in layers.iter_mut() {
                let FeedForward::Moe(moe) = &mut layer.ffn;
                moe.device_pool = Some(Arc::clone(pool));
            }
        }
        let cpu_residency = crate::residency::CpuResidency::new(
            layers
                .iter()
                .map(|layer| {
                    // Every layer of this architecture carries an MoE block.
                    let FeedForward::Moe(moe) = &layer.ffn;
                    moe.experts.iter().map(|m| m.prefetch.clone()).collect()
                })
                .collect(),
        );
        // Tier 3: the SSD staging slab, engaged only by an explicit
        // `--ssd-expert-cache` budget (`Auto` sized from available RAM; see
        // `resolve_ssd_expert_cache_bytes`).  Built before the residency handle
        // so one composite can carry host + NVMe + device.
        #[cfg(unix)]
        let nvme_pool: Option<Arc<Ds4NvmePool>> = {
            let available = crate::placement::available_ram_bytes();
            let pool_bytes: u64 = layers
                .iter()
                .map(|layer| {
                    let FeedForward::Moe(moe) = &layer.ffn;
                    moe.experts
                        .iter()
                        .map(|m| {
                            [&m.gate, &m.up, &m.down]
                                .into_iter()
                                .filter_map(qtensor_of)
                                .map(|q| q.storage_size_in_bytes() as u64)
                                .sum::<u64>()
                        })
                        .sum::<u64>()
                })
                .sum();
            match resolve_ssd_expert_cache_bytes(ssd_expert_cache, available, pool_bytes) {
                Some(budget) => build_nvme_pool(&layers, file.clone(), budget),
                None => {
                    if matches!(ssd_expert_cache, crate::placement::SsdExpertCache::Disabled)
                        || matches!(ssd_expert_cache, crate::placement::SsdExpertCache::Bytes(0))
                    {
                        tracing::info!("ssd expert cache: disabled (--ssd-expert-cache 0)");
                    }
                    None
                }
            }
        };
        #[cfg(unix)]
        if let Some(pool) = &nvme_pool {
            for layer in layers.iter_mut() {
                let FeedForward::Moe(moe) = &mut layer.ffn;
                moe.nvme_pool = Some(Arc::clone(pool));
            }
        }
        // One residency handle covers every tier that engaged: host advice,
        // the Tier-3 slab's background stages and the device pool's uploads are
        // all driven off `acquire`/`replace_hot_set`, so dispatch and the
        // hot-expert policy keep a single handle.
        let make_composite = || crate::residency::CompositeResidency::<Ds4DeviceExpert>::host(
            crate::residency::CpuResidency::new(Vec::new()),
        );
        let residency: std::sync::Arc<dyn crate::residency::ExpertResidency> = {
            let mut composite = match &device_pool {
                Some(pool) => make_composite()
                    .device_pool(Arc::clone(&pool.pool), Arc::clone(&pool.uploader))
                    // Keeping host pages means the inclusive layout: advise
                    // device-resident experts too.
                    .advise_device_resident(pool.host_pages == HostPagePolicy::Keep),
                None => make_composite(),
            };
            #[cfg(unix)]
            if let Some(slab) = &nvme_pool {
                composite = composite.with_nvme(Arc::clone(&slab.slab));
            }
            // Host residency always applies (it is what a staged or device
            // miss falls back to): the composite is built with an empty CPU
            // backend above only so `with_device_pool`/`with_nvme` can be
            // chained, and the real per-expert handles are attached here.
            match composite.with_cpu(cpu_residency) {
                Some(composite) => std::sync::Arc::new(composite)
                    as std::sync::Arc<dyn crate::residency::ExpertResidency>,
                None => std::sync::Arc::new(crate::residency::CpuResidency::new(Vec::new()))
                    as std::sync::Arc<dyn crate::residency::ExpertResidency>,
            }
        };
        let n_layers = layers.len();
        let shared = std::sync::Arc::new(Shared {
            tok_embeddings,
            layers,
            cfg,
            norm,
            output,
            hc_head,
            hc_mult,
            hc_eps,
            max_seq: kv_cap,
            device: device.clone(),
            mmap,
            file,
            layer_expert_ranges,
            residency,
            engram_residency,
            device_pool,
            #[cfg(unix)]
            nvme_pool,
        });
        let prefill_timing = Arc::new(PhaseTiming::default());
        let model = Self {
            shared,
            kv: kv_states,
            kv_seq: Vec::new(),
            history: Vec::new(),
            history_seq: Vec::new(),
            verify: None,
            prefix: PrefixCheckpoints::new(crate::native_session::DEFAULT_PREFIX_CHECKPOINTS),
            last_routed: vec![Vec::new(); n_layers],
            predict_mode: crate::moe::predict::PredictMode::from_env(),
            predict_depth: crate::moe::predict::depth_from_env(),
            cross_guess: vec![Vec::new(); n_layers],
            hot_experts: crate::hot_experts::HotExpertCache::new(n_layers, n_expert, 0),
            stream_ctx: DispatchCtx {
                decode: false,
                seed_prefill: true,
                trace_row_base: 0,
                trace_chunk: 0,
                prefill_timing: Arc::clone(&prefill_timing),
            },
            prefill_timing,
        };
        #[cfg(feature = "distributed")]
        if rd.cluster.is_some() {
            debug_assert!(model.distributed_prefetch_is_shard_only());
        }
        Ok(model)
    }

    /// Fetch layer `layer`'s experts `ids` ahead of its dispatch: ask for
    /// each one's pages, skipping those resident on the device whose host
    /// pages the pool drops (they run there).  Returns how many were asked
    /// for.  Best-effort and idempotent; a no-op for experts that are not
    /// mmap-backed (streamed loads keep no prefetch handles).
    fn fetch_ahead(&self, layer: usize, ids: &[u32]) -> usize {
        let Some(l) = self.shared.layers.get(layer) else {
            return 0;
        };
        // Every layer of this architecture carries an MoE block.
        let FeedForward::Moe(moe) = &l.ffn;
        let pool = self.shared.device_pool.as_ref();
        let mut n = 0;
        for &e in ids {
            // An expert resident on the device runs there; with
            // exclusive tiers its host pages are not wanted.
            if pool.is_some_and(|p| {
                p.host_pages == HostPagePolicy::Drop && p.pool.contains(layer as u32, e)
            }) {
                continue;
            }
            if let Some(expert) = moe.experts.get(e as usize).filter(|m| m.prefetch.is_some()) {
                expert.prefetch();
                n += 1;
            }
        }
        n
    }

    /// Start-of-step expert fetches for a decode step of token `token`
    /// (see [`crate::moe::predict`]): every hash layer's exact experts, and
    /// the previous step's routing (see
    /// [`ModelWeights::last_routed_experts`]) for the layers the mode takes
    /// it for.  Under the cross-layer mode that is only layer 0, which no
    /// earlier layer can guess.
    fn prefetch_step_start(&self, token: &Tensor) -> Result<()> {
        let mode = self.predict_mode;
        for (i, layer) in self.shared.layers.iter().enumerate() {
            let FeedForward::Moe(moe) = &layer.ffn;
            if mode.exact() {
                if let Some(ids) = moe.hash_ids(token)? {
                    crate::moe::predict::record_exact(self.fetch_ahead(i, &ids));
                    continue;
                }
            }
            if mode.previous_for(mode.cross() && i > 0) {
                self.fetch_ahead(i, &self.last_routed[i]);
            }
        }
        Ok(())
    }

    /// Cross-layer guesses made while layer `i` runs on FFN input `x`
    /// (before its norm): apply layers `i + 1 ..= i + depth`'s FFN norms and
    /// gates to it and fetch their top-k.  The guess for layer `i + 1` is
    /// kept in `cross_guess` for scoring.
    ///
    /// All targets' selections are read back together, in one transfer: on
    /// an accelerator that is one wait per layer, not one per target.
    fn prefetch_cross(&mut self, i: usize, x: &Tensor) -> Result<()> {
        let last = (i + self.predict_depth).min(self.shared.layers.len().saturating_sub(1));
        let mut targets = Vec::with_capacity(self.predict_depth);
        let mut rows = Vec::with_capacity(self.predict_depth);
        let mut k = 0;
        for j in (i + 1)..=last {
            let layer = &self.shared.layers[j];
            let FeedForward::Moe(moe) = &layer.ffn;
            if moe.hash {
                continue; // fetched exactly at step start
            }
            rows.push(moe.guess_selection(&layer.ffn_norm.forward(x)?)?);
            targets.push(j);
            k = moe.n_expert_used;
        }
        if targets.is_empty() || k == 0 {
            return Ok(());
        }
        let selection = if rows.len() == 1 { rows.pop().expect("one row") } else { Tensor::cat(&rows, 0)? };
        let ids: Vec<u32> = crate::moe::topk_indices(&selection, k)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1()?;
        // Nearest first: its experts are needed soonest.  Only the nearest
        // guess (layer `i + 1`) is kept and counted; every learned-gate
        // layer past 0 gets one, from the layer before it.
        for (&j, row) in targets.iter().zip(ids.chunks(k)) {
            let mut row = row.to_vec();
            row.sort_unstable();
            self.fetch_ahead(j, &row);
            if j == i + 1 {
                crate::moe::predict::record_fired(row.len());
                self.cross_guess[j] = row;
            }
        }
        Ok(())
    }

    /// Score this decode step's guesses for learned-gate layer `i` against
    /// its routing `routed` (see [`crate::moe::predict::stats`]).
    fn score_guesses(&self, i: usize, routed: &[u32]) {
        let mode = self.predict_mode;
        let FeedForward::Moe(moe) = &self.shared.layers[i].ffn;
        if moe.hash || mode == crate::moe::predict::PredictMode::Off {
            return;
        }
        let covered = mode.cross() && i > 0;
        crate::moe::predict::record(
            routed,
            covered.then_some(self.cross_guess[i].as_slice()),
            mode.previous_for(covered).then_some(self.last_routed[i].as_slice()),
        );
    }

    /// This model's expert-prefetch predictor and cross-layer lookahead
    /// (overrides `JOSHUA_EXPERT_PREDICT` / `JOSHUA_EXPERT_PREDICT_DEPTH`;
    /// sessions created from it afterwards inherit it).  Advice only:
    /// outputs do not change.
    pub fn set_expert_predictor(&mut self, mode: crate::moe::predict::PredictMode, depth: usize) {
        self.predict_mode = mode;
        self.predict_depth = crate::moe::predict::clamp_depth(depth);
    }

    /// The last decode step's cross-layer guesses per layer (empty where
    /// none ran).  Diagnostics and tests.
    pub fn cross_layer_guesses(&self) -> &[Vec<u32>] {
        &self.cross_guess
    }

    /// Routed-expert ids of the most recent forward pass, per layer index
    /// (dense layers and not-yet-run layers report empty vectors).
    ///
    /// Seeded during prefill from the final prompt token's routing and
    /// refreshed by every decode step; the speculative decode prefetch
    /// fires these ids' pages before each step so they stream in behind
    /// compute instead of faulting on demand.  Diagnostics hook — also lets
    /// tests observe that routing is being tracked.
    pub fn last_routed_experts(&self) -> &[Vec<u32>] {
        &self.last_routed
    }

    /// Set the routing-frequency hot-expert cache budget (experts kept
    /// resident).  Call once after load, before serving; routing is recorded
    /// from the first forward pass and the pinned set is re-selected every
    /// [`crate::hot_experts::REFRESH_STEPS`] decode steps.
    pub fn set_pin_hot_experts(&mut self, n: usize) {
        self.hot_experts.set_budget(n);
    }

    /// Number of mmap-backed experts the host residency backend knows
    /// (informational; the host hot-expert auto-sizing input).  The device
    /// pool is reported separately by [`ModelWeights::device_expert_cache`].
    pub fn expert_residency_capacity(&self) -> usize {
        self.shared.residency.capacity()
    }

    /// Set this model's cache-aware routing (every routed block).  Sessions
    /// derived from it share the setting.
    pub(crate) fn set_cache_aware_routing(&self, setting: Option<crate::moe::cache_aware::CacheAwareRouting>) {
        for layer in &self.shared.layers {
            let FeedForward::Moe(moe) = &layer.ffn;
            moe.cache_aware.set(setting);
        }
    }

    /// Whether this model reroutes near-tied cache misses.
    fn cache_aware_routing(&self) -> bool {
        self.shared.layers.first().is_some_and(|l| {
            let FeedForward::Moe(moe) = &l.ffn;
            moe.cache_aware.get().is_some()
        })
    }

    /// The device expert pool's budget, occupancy and hit/miss counters,
    /// when a VRAM cache was built at load.
    pub fn device_expert_cache(&self) -> Option<crate::residency::DeviceCacheReport> {
        self.shared
            .device_pool
            .as_ref()
            .map(|p| crate::residency::DeviceCacheReport::of(&p.pool, Some(&p.uploader)))
    }

    /// The Tier-3 SSD staging slab's budget, occupancy and counters, when an
    /// `--ssd-expert-cache` budget engaged one.
    #[cfg(unix)]
    pub fn ssd_expert_cache(&self) -> Option<SsdCacheReport> {
        self.shared.nvme_pool.as_ref().map(|p| p.report())
    }

    /// Engram table residency, reported as a metric line **separate from** the
    /// routed-expert cache.  `None` for a model with no engram layers.
    pub fn engram_residency(&self) -> Option<EngramResidencyReport> {
        let layers = self
            .shared
            .layers
            .iter()
            .filter(|l| l.engram.is_some())
            .count();
        if layers == 0 {
            return None;
        }
        let mut bytes_total = 0u64;
        for layer in &self.shared.layers {
            if let Some(eg) = &layer.engram {
                bytes_total = bytes_total.saturating_add(eg.mapped_bytes());
            }
        }
        // Resident bytes of the (representative) first engram table's mapped
        // range, estimated from the kernel's `mincore` page counts when it
        // reports them (propagating the measured resident fraction across the
        // mapped bytes).  All layers share one placement decision, so a single
        // range stands in for the model's engram residency.
        let resident_bytes = self
            .shared
            .layers
            .iter()
            .find_map(|l| l.engram.as_ref())
            .and_then(|eg| eg.prefetch.as_ref())
            .and_then(|p| p.mapped_range())
            .and_then(|r| r.resident_pages())
            .and_then(|(resident, total)| (total > 0).then(|| {
                // bytes_total * resident / total, without overflow on the
                // in-between multiply.
                ((bytes_total as u128) * (resident as u128) / (total as u128)) as u64
            }));
        Some(EngramResidencyReport {
            tier: self.shared.engram_residency,
            layers,
            bytes_total,
            resident_bytes,
        })
    }

    /// The decode-step time split of the device expert pool (launch / host
    /// misses / device wait / rest) and the host misses' page residency,
    /// accumulated since load.  `None` without a pool.
    pub fn expert_phase_timing(&self) -> Option<ExpertPhaseTiming> {
        self.shared
            .device_pool
            .as_ref()
            .map(|p| p.decode.snapshot())
    }

    /// The context of a whole forward pass (one prompt, or one decode step
    /// for one or several sequences).
    fn ctx_whole(&self, decode: bool) -> DispatchCtx {
        DispatchCtx {
            decode,
            seed_prefill: true,
            trace_row_base: 0,
            trace_chunk: 0,
            prefill_timing: Arc::clone(&self.prefill_timing),
        }
    }

    /// Account one forward pass's wall time to the pool's decode
    /// accumulator or this session's prefill accumulator; a no-op without
    /// a pool.
    fn note_pass(&self, decode: bool, elapsed: std::time::Duration) {
        if let Some(p) = &self.shared.device_pool {
            let t: &PhaseTiming = if decode {
                &p.decode
            } else {
                &self.prefill_timing
            };
            PhaseTiming::add(&t.passes, 1);
            PhaseTiming::add(&t.pass_ns, elapsed.as_nanos() as u64);
        }
    }

    /// Log and reset this session's prefill accumulator (at the end of a
    /// prefill; `n_tokens` is unknown on the layer-streaming path).
    fn log_prefill_timing(&self, n_tokens: Option<usize>) {
        Self::log_reader("after prefill");
        if self.shared.device_pool.is_some() {
            let t = self.prefill_timing.take();
            if t.passes > 0 && tracing::enabled!(target: "joshua", tracing::Level::DEBUG) {
                let what = match n_tokens {
                    Some(n) => format!("prefill of {n} tokens"),
                    None => "streamed prefill".to_string(),
                };
                tracing::debug!(
                    "deepseek4 {what} with the vram expert cache: {}",
                    t.describe("layer pass")
                );
            }
        }
    }

    /// A `debug` line with the parallel expert reader's cumulative counters
    /// (process-wide; nothing when the reader is off or never ran).
    fn log_reader(when: &str) {
        if !tracing::enabled!(target: "joshua", tracing::Level::DEBUG) {
            return;
        }
        if let Some(r) = crate::expert_read::global() {
            let st = r.stats();
            if st != Default::default() {
                tracing::debug!("expert reader {when}: {}", st.describe());
            }
        }
    }

    /// Block until the background uploader has drained its queue (tests and
    /// diagnostics: makes "the misses of the last step are resident now"
    /// observable).  A no-op without a device pool.
    pub fn wait_for_expert_uploads(&self) {
        if let Some(p) = &self.shared.device_pool {
            p.uploader.wait_idle();
        }
        #[cfg(unix)]
        if let Some(p) = &self.shared.nvme_pool {
            p.wait_idle();
        }
    }

    /// A periodic `debug` line with the device pool's state (every
    /// [`crate::hot_experts::REFRESH_STEPS`] decode steps).
    fn log_device_cache(&self, step: u64) {
        Self::log_reader(&format!("@step {step}"));
        if let Some(r) = self.device_expert_cache() {
            tracing::debug!(
                "deepseek4 vram expert cache @step {step}: {}/{} slots ({:.2}/{:.2} GiB), hits {} misses {} \
                 uploads {} evictions {} refused {} failed {}; upload requests {} (dropped {}), host pages released {}",
                r.resident,
                r.slots,
                r.resident_bytes as f64 / 2f64.powi(30),
                r.budget_bytes as f64 / 2f64.powi(30),
                r.stats.hits,
                r.stats.misses,
                r.stats.uploads,
                r.stats.evictions,
                r.stats.refused,
                r.stats.upload_failures,
                r.upload_requests,
                r.upload_drops,
                r.host_releases,
            );
            if self.cache_aware_routing() {
                let c = crate::moe::cache_aware::stats();
                tracing::debug!(
                    "deepseek4 cache-aware routing @step {step}: {} rows, {} misses, {} swapped",
                    c.rows, c.misses, c.swaps
                );
            }
            if let Some(t) = self.expert_phase_timing() {
                tracing::debug!(
                    "deepseek4 decode time split @step {step}: {}",
                    t.describe("decode step")
                );
            }
        }
        #[cfg(unix)]
        if let Some(r) = self.ssd_expert_cache() {
            tracing::debug!(
                "deepseek4 ssd expert cache @step {step}: {}/{} experts ({:.2}/{:.2} GiB), hits {} \
                 misses {} stages {} evictions {} refused {} failed {}; stage requests {} (dropped {}), \
                 page-cache releases {}",
                r.resident,
                r.slots,
                r.resident_bytes as f64 / 2f64.powi(30),
                r.budget_bytes as f64 / 2f64.powi(30),
                r.stats.hits,
                r.stats.misses,
                r.stats.uploads,
                r.stats.evictions,
                r.stats.refused,
                r.stats.upload_failures,
                r.stage_requests,
                r.stage_drops,
                r.host_releases,
            );
        }
    }

    /// Whether the token-embedding table is held quantized (diagnostics).
    pub fn embeddings_quantized(&self) -> bool {
        self.shared.tok_embeddings.is_quantized()
    }

    /// A fresh session over the same weights: shares every weight tensor
    /// (one `Arc` clone — no re-read, no re-upload) and starts with empty KV
    /// caches (per-layer + per-sequence) and a fresh routing record under the
    /// same hot-expert budget.  Two concurrent sessions on an accelerator
    /// therefore reuse the dense set that was uploaded once for the template.
    pub fn new_session(&self) -> Self {
        // A fresh session rebuilds its KV caches from scratch (the documented
        // per-session cost).  Allocation failure is unrecoverable device/CPU
        // OOM — the same condition the loader's own eager KV build fails on —
        // so panic loudly rather than hand forward a half-built cache.  Unlike
        // qwen3moe/deepseek2 (whose KV is a lazy `Option`), deepseek4 allocates
        // its KV eagerly, so `new_session` cannot be infallible by construction.
        let kv = self
            .shared
            .new_kv()
            .unwrap_or_else(|e| panic!("deepseek4: new-session KV cache allocation failed: {e}"));
        let prefill_timing = Arc::new(PhaseTiming::default());
        Self {
            shared: std::sync::Arc::clone(&self.shared),
            kv,
            kv_seq: Vec::new(),
            history: Vec::new(),
            history_seq: Vec::new(),
            verify: None,
            prefix: PrefixCheckpoints::new(self.prefix.budget),
            last_routed: vec![Vec::new(); self.shared.layers.len()],
            predict_mode: self.predict_mode,
            predict_depth: self.predict_depth,
            cross_guess: vec![Vec::new(); self.shared.layers.len()],
            hot_experts: crate::hot_experts::HotExpertCache::new(
                self.shared.layers.len(),
                self.shared.cfg.n_expert,
                self.hot_experts.budget(),
            ),
            stream_ctx: DispatchCtx {
                decode: false,
                seed_prefill: true,
                trace_row_base: 0,
                trace_chunk: 0,
                prefill_timing: Arc::clone(&prefill_timing),
            },
            prefill_timing,
        }
    }

    /// Number of sessions (including this one) sharing these weights.
    pub fn shared_session_count(&self) -> usize {
        std::sync::Arc::strong_count(&self.shared)
    }

    /// Forward pass. `input` is `[1, seq_len]`; `offset` is the KV-cache
    /// position of the first input token.
    pub fn forward(&mut self, input: &Tensor, offset: usize) -> Result<Tensor> {
        let t_pass = std::time::Instant::now();
        let (_b, seq_len) = input.dims2()?;
        // A plain pass after a verification pass means the pending rollback
        // no longer describes this state; drop it rather than let a later
        // truncate restore into the middle of a different history.
        self.verify = None;
        let logits = self.forward_inner(input, offset, seq_len, true, true)?;
        self.note_pass(seq_len == 1, t_pass.elapsed());
        if seq_len > 1 {
            self.log_prefill_timing(Some(seq_len));
            // A multi-token pass ends on a chunk boundary (the engine's
            // prefill loop calls this once per chunk), so the state is a
            // coherent place for an edited conversation to resume.
            self.take_prefix_checkpoint(offset + seq_len);
        }
        Ok(logits)
    }

    /// Forward pass returning the logits of every input position,
    /// `[1, seq_len, vocab]` — the speculative-decoding verification pass.
    ///
    /// Every position of a multi-token input is scored in one sweep (the same
    /// multi-position path a prefill chunk takes).  The pass hands every
    /// layer a capture slot and stores what it needs to roll the KV state
    /// back to any position inside the pass — see [`Self::truncate_kv_cache`]
    /// and [`Attention::rollback`] — so a rejected draft leaves a cache
    /// exactly matching plain decoding.
    pub fn forward_all_logits(&mut self, input: &Tensor, index_pos: usize) -> Result<Tensor> {
        self.all_logits(input, index_pos, true)
    }

    /// [`Self::forward_all_logits`] for a speculative verification pass: a
    /// handful of draft rows whose routed experts are read through the
    /// dispatch like a decode step's, so it never starts the prefill's
    /// whole-layer expert read-ahead, whatever its row count.  Bulk scoring
    /// (perplexity, prompt logprobs) keeps the read-ahead.
    pub fn forward_verify(&mut self, input: &Tensor, index_pos: usize) -> Result<Tensor> {
        self.all_logits(input, index_pos, false)
    }

    fn all_logits(&mut self, input: &Tensor, index_pos: usize, layer_prefetch: bool) -> Result<Tensor> {
        let (_b, seq_len) = input.dims2()?;
        for state in &mut self.kv {
            state.capture = Some(LayerCapture::default());
        }
        let logits = self.forward_inner(input, index_pos, seq_len, false, layer_prefetch)?;
        let layers = self
            .kv
            .iter_mut()
            .map(|state| state.capture.take().expect("capture was set above"))
            .collect();
        self.verify = Some(VerifyCheckpoint {
            offset: index_pos,
            seq: seq_len,
            layers,
        });
        Ok(logits)
    }

    /// Keep only the first `keep_len` fed tokens of this instance's KV state.
    ///
    /// Exact for two request shapes.  A `keep_len` inside a just-run
    /// verification pass (`forward_all_logits` fed `[offset, offset + seq)`)
    /// rolls the caches back past the pass's rejected tail: every layer's
    /// pre-pass ring and compressor states are restored and the accepted
    /// prefix `[offset, keep_len)` is replayed into them, so the state
    /// matches plain decoding that never saw the dropped tokens.
    ///
    /// Without a pending pass, an *arbitrary* backward truncate cannot be
    /// served — the sliding-window ring and the streaming compressors only
    /// remember the most recent window — so this refuses (`Err`) and callers
    /// fall back to a fresh prefill.  `keep_len` at or beyond the fed length
    /// is a no-op.
    pub fn truncate_kv_cache(&mut self, keep_len: usize) -> Result<()> {
        if keep_len >= self.history.len() {
            self.verify = None;
            return Ok(());
        }
        if keep_len == 0 {
            // Nothing is left to resume from; a reset is both cheaper and
            // exact (the ring and compressors have no state at position 0).
            self.clear_kv_cache();
            return Ok(());
        }
        // A pending verification pass is the cheapest path: its captures
        // cover every position inside the pass exactly.
        if let Some(checkpoint) = self.verify.take() {
            let end = checkpoint.offset + checkpoint.seq;
            if keep_len >= checkpoint.offset && keep_len <= end {
                let dev = self.shared.device.clone();
                for (i, layer) in self.shared.layers.iter().enumerate() {
                    layer.attn.rollback(
                        &mut self.kv[i],
                        &checkpoint.layers[i],
                        checkpoint.offset,
                        keep_len,
                        &dev,
                    )?;
                }
                self.history.truncate(keep_len);
                self.prefix.invalidate_after(keep_len);
                self.forget_last_routed();
                return Ok(());
            }
            // The pass does not cover `keep_len`; fall through to a prefix
            // checkpoint (its state is at or before the pass, so restoring it
            // is still exact).
        }
        // A prefix checkpoint is a copy of the state at exactly this
        // position; the caller prefills the divergence from here.  Restore
        // from a borrowed checkpoint rather than removing it: an agent can
        // edit the same boundary repeatedly, and the copy is still valid.
        let Some(checkpoint) = self.prefix.points.iter().find(|p| p.pos == keep_len) else {
            return Err(candle_core::Error::Msg(format!(
                "deepseek4: cannot truncate the KV cache to {keep_len} tokens: no prefix \
                 checkpoint at that position and no pending verification pass covers it; \
                 clear the cache and prefill again instead"
            )));
        };
        for (state, memory) in self.kv.iter_mut().zip(checkpoint.layers.iter()) {
            state.swa = Some(memory.swa.clone());
            state.comp_state = memory.comp_state.clone();
            state.lid_state = memory.lid_state.clone();
            state.capture = None;
        }
        self.history.truncate(keep_len);
        self.prefix.invalidate_after(keep_len);
        self.forget_last_routed();
        Ok(())
    }

    /// Draft up to `n` tokens after `next`, the token about to be fed at
    /// `pos`, by running this model with only its cached routed experts (see
    /// [`crate::moe::CachedDraftScope`]); the full model verifies them, so
    /// output is unchanged.  Greedy picks.
    ///
    /// Leaves the session as it was: every layer's sliding window and
    /// compressor states are copied before the first draft pass and put back
    /// after the last (what a prefix checkpoint holds), and the history is cut
    /// back to `pos`.  Empty when `pos` is not the fed length or nothing has
    /// been fed yet.
    pub fn cached_draft(&mut self, next: u32, pos: usize, n: usize) -> Result<Vec<u32>> {
        if n == 0 || pos == 0 || pos != self.history.len() {
            return Ok(Vec::new());
        }
        let mut saved = Vec::with_capacity(self.kv.len());
        for state in &self.kv {
            let Some(swa) = state.swa.as_ref() else {
                return Ok(Vec::new());
            };
            saved.push(PrefixLayerState {
                swa: swa.clone(),
                comp_state: state.comp_state.clone(),
                lid_state: state.lid_state.clone(),
            });
        }
        // A pending verification pass describes the state about to change.
        self.verify = None;
        let device = self.shared.tok_embeddings.lookup_device();
        let mut picks = Vec::with_capacity(n);
        let drafted = {
            let _scope = crate::moe::CachedDraftScope::enter();
            let mut tok = next;
            (|| -> Result<()> {
                for d in 0..n {
                    let input = Tensor::new(&[tok], &device)?.unsqueeze(0)?;
                    let logits = self.forward_inner(&input, pos + d, 1, true, true)?;
                    tok = logits.flatten_all()?.argmax(0)?.to_scalar::<u32>()?;
                    picks.push(tok);
                }
                Ok(())
            })()
        };
        for (state, memory) in self.kv.iter_mut().zip(saved) {
            state.swa = Some(memory.swa);
            state.comp_state = memory.comp_state;
            state.lid_state = memory.lid_state;
            state.capture = None;
        }
        self.history.truncate(pos);
        drafted?;
        Ok(picks)
    }

    /// The longest prefix of at most `keep` tokens this session can resume
    /// from: `keep` itself inside a pending verification pass or when that
    /// many tokens are already cached, else the latest prefix checkpoint at
    /// or before it (`0` when there is none).
    pub fn rewind_target(&self, keep: usize) -> usize {
        if keep >= self.history.len() {
            return keep;
        }
        if let Some(v) = &self.verify {
            if keep >= v.offset && keep <= v.offset + v.seq {
                return keep;
            }
        }
        self.prefix.best(keep).map_or(0, |p| p.pos)
    }

    /// Whether a verification pass is still pending rollback.
    pub fn has_pending_verify(&self) -> bool {
        self.verify.is_some()
    }

    /// Set how many prefix checkpoints this session (and every session
    /// derived from it) keeps; `0` turns them off.  Each holds one copy of
    /// every layer's sliding-window ring and compressor states.
    pub fn set_prefix_checkpoints(&mut self, n: usize) {
        self.prefix.budget = n;
        while self.prefix.points.len() > n {
            self.prefix.thin();
        }
    }

    /// Positions of the prefix checkpoints this session holds (diagnostics).
    pub fn prefix_checkpoint_positions(&self) -> Vec<usize> {
        self.prefix.points.iter().map(|p| p.pos).collect()
    }

    /// Copy every layer's recurrent state as it stands after `pos` tokens.
    fn take_prefix_checkpoint(&mut self, pos: usize) {
        if self.prefix.budget == 0 || self.verify.is_some() {
            return;
        }
        let mut layers = Vec::with_capacity(self.kv.len());
        for state in &self.kv {
            let Some(swa) = state.swa.as_ref() else {
                return;
            };
            layers.push(PrefixLayerState {
                swa: swa.clone(),
                comp_state: state.comp_state.clone(),
                lid_state: state.lid_state.clone(),
            });
        }
        self.prefix.insert(PrefixCheckpoint { pos, layers });
    }

    /// Take a prefix checkpoint at `pos`, the number of tokens this session
    /// has been fed.  The engine calls it before prefilling a follow-up turn,
    /// so the boundary an agent's edit diverges from can be resumed.
    pub fn checkpoint_prefix(&mut self, pos: usize) {
        if pos == 0 || pos != self.history.len() {
            return;
        }
        if self.prefix.points.iter().any(|p| p.pos == pos) {
            return;
        }
        self.take_prefix_checkpoint(pos);
    }

    fn forget_last_routed(&mut self) {
        for ids in &mut self.last_routed {
            ids.clear();
        }
    }

    fn forward_inner(
        &mut self,
        input: &Tensor,
        offset: usize,
        seq_len: usize,
        last_only: bool,
        layer_prefetch: bool,
    ) -> Result<Tensor> {
        crate::route_trace::begin_call(if seq_len == 1 {
            crate::route_trace::Phase::Decode
        } else {
            crate::route_trace::Phase::Prefill
        });
        let hc = self.shared.hc_mult;
        let d = self.shared.tok_embeddings.hidden()?;

        let ids = input.flatten_all()?;
        self.note_tokens(offset, &ids.to_vec1::<u32>()?)?;
        let tok = self
            .shared
            .tok_embeddings
            .forward(&ids)?
            .reshape((1, seq_len, d))?;
        let mut stream = Stream::from_embeddings(&tok, hc, self.shared.cfg.v41)?;

        let profile = std::env::var_os("JOSHUA_PROFILE_LAYERS").is_some();
        let mut prof = if profile {
            Some((
                Vec::with_capacity(self.shared.layers.len()),
                Vec::with_capacity(self.shared.layers.len()),
                Vec::with_capacity(self.shared.layers.len()),
            ))
        } else {
            None
        };

        // Prefill reads ~1.35 GB of routed-expert weights per layer.  The
        // dispatch-level prefetch covers the current layer's *selected*
        // experts but fires right before the expert loop — no head start, so
        // the matmuls still stall on page faults.  For real prefill
        // (seq_len ≥ PREFETCH_AHEAD_MIN), a background thread preads this and
        // the next few layers' expert spans into the page cache while the
        // layer loop computes (see [`LayerPrefetcher`]); the kernel streams at
        // full device bandwidth and the layer's mmap faults become cache hits.
        // The madvise hints below only need the mapping; the pread thread
        // additionally needs the model file handle, so loads that supply a
        // mapping but no file (public `from_gguf_mmap(..., Some(mmap), None)`)
        // keep the hints and just skip the thread.
        // A verification pass (`!layer_prefetch`, see `forward_verify`) reads
        // its routed experts through the dispatch, never whole layers.
        let prefetch_layers = layer_prefetch
            && seq_len >= PREFETCH_AHEAD_MIN
            && !self.shared.layer_expert_ranges.is_empty()
            && self.shared.mmap.is_some();
        let prefetch_thread = prefetch_layers && self.shared.file.is_some();

        let prefetcher = if prefetch_thread {
            Some(crate::mmap_tensor::LayerPrefetcher::spawn_pooled(
                self.shared.file.as_ref().expect("checked above").clone(),
                self.shared.mmap.as_ref().expect("checked above").clone(),
                std::sync::Arc::new(self.shared.layer_expert_ranges.clone()),
                crate::mmap_tensor::prefetch_ahead_depth(),
            ))
        } else {
            None
        };

        // Routing-frequency hot-expert cache: every HOT_EXPERTS_REFRESH_STEPS
        // decode steps, re-select the most-used experts (recency as the
        // tie-break) and WILLNEED their pages, so the common routing path
        // stays resident instead of faulting from disk each step.  Runs
        // before the layer loop so the prefetch has a full step of compute
        // to stream in behind.  The per-token routing recorded below feeds
        // the counters.
        // A cached-experts draft pass (see `ModelWeights::cached_draft`) is not
        // a decode step: it steers neither the hot set, the prefetch nor the
        // device pool, and its routing is not recorded.
        let draft = crate::moe::cached_draft();
        let decode_step = seq_len == 1 && !draft;
        // Each decode step's predictions (below) supersede the last step's:
        // drop its fetches still queued in the expert reader so the disk
        // serves this step's guesses first (demand reads are kept).
        if decode_step && self.predict_mode != crate::moe::predict::PredictMode::Off {
            if let Some(reader) = crate::expert_read::global() {
                reader.clear_speculative();
            }
        }
        let step = self.hot_experts.begin_step(decode_step);
        if self.hot_experts.refresh_due(decode_step) {
            let hot = self.hot_experts.refresh();
            self.shared.residency.replace_hot_set(&hot);
            for (l, e) in hot {
                self.shared.residency.acquire(l, e);
            }
        }
        if decode_step && step.is_multiple_of(crate::hot_experts::REFRESH_STEPS) {
            self.log_device_cache(step);
            if step > 0 && self.predict_mode != crate::moe::predict::PredictMode::Off {
                tracing::debug!(
                    "deepseek4 expert prediction ({:?}, depth {}) @step {step}: {}",
                    self.predict_mode,
                    self.predict_depth,
                    crate::moe::predict::stats().describe()
                );
            }
        }

        // Speculative next-step expert prefetch (decode only): routing is
        // temporally local — the step now being generated routes to a large
        // extent to the experts the previous step chose (measured across
        // model families).  Firing WILLNEED for each MoE layer's *predicted*
        // experts before any layer runs gives those pages a full step of
        // compute to stream in the background, instead of the dispatch-level
        // prefetch below, which fires right before the expert matmuls with
        // no head start.  Mispredictions are cheap: the advice call is
        // idempotent and best-effort, and the dispatch-level prefetch still
        // covers whatever was missed.
        // `JOSHUA_EXPERT_PREDICT` (see `crate::moe::predict`) picks what is
        // fetched here and what the cross-layer guesses below add.
        // Only an mmap-backed load has expert pages to fetch: a streamed or
        // cluster (shard-local) load keeps no prefetch handles, so the
        // predictors' router passes would buy nothing.
        let fetchable = self.shared.mmap.is_some();
        let cross = decode_step && fetchable && self.predict_mode.cross();
        if decode_step && fetchable {
            if let Err(e) = self.prefetch_step_start(&ids) {
                tracing::debug!("deepseek4: step-start expert prefetch skipped: {e}");
            }
            for g in &mut self.cross_guess {
                g.clear();
            }
        }

        let ctx = self.ctx_whole(seq_len == 1);
        // Field-split borrows so the loop can record each layer's routing.
        // `shared.layers` is immutable (Arc) and only ever read here; the mutable
        // per-session state (`last_routed`, `hot_experts`) is captured separately.
        let shared = Arc::clone(&self.shared);
        let layers = &shared.layers;
        for (i, layer) in layers.iter().enumerate() {
            let t_layer = std::time::Instant::now();
            if let Some(pf) = &prefetcher {
                pf.set_current(i);
            }
            if i == 0 && prefetch_layers {
                if let Some(mmap) = &self.shared.mmap {
                    // The lazy-weights path advises MADV_RANDOM over the
                    // whole mapping, which disables kernel readahead: every
                    // demand fault is a single 4 KiB page read (~175 MB/s
                    // effective).  Prefill walks the expert ranges in file
                    // order, so switch the whole expert span to SEQUENTIAL —
                    // one call — and the kernel's sequential detector streams
                    // it at full device bandwidth (1.9 GB/s here) while the
                    // layer loop computes.  The tensor-major MoE dispatch
                    // below then reads each expert tensor as one clean pass.
                    if let (Some(Some((b0, _))), Some(Some((_, e_n)))) = (
                        self.shared.layer_expert_ranges.first(),
                        self.shared.layer_expert_ranges.last(),
                    ) {
                        let span = e_n.saturating_sub(*b0);
                        if span > 0 && *e_n <= mmap.len() {
                            let _ = mmap.advise_range(memmap2::Advice::Sequential, *b0, span);
                        }
                    }
                }
            }
            let ffn_in = layer.attend(
                &self.shared.cfg,
                &mut self.kv,
                i,
                stream,
                offset,
                &self.history,
                self.shared.max_seq,
            )?;
            if let Some((a, _, _)) = prof.as_mut() {
                a.push(t_layer.elapsed().as_secs_f64());
            }
            let t_moe = std::time::Instant::now();
            if cross {
                if let Err(e) = self.prefetch_cross(i, &ffn_in.x) {
                    tracing::debug!("deepseek4: cross-layer expert prefetch at layer {i} skipped: {e}");
                }
            }
            let (h, routed_ids) = layer.ffn.forward(&ffn_in.h, input, ctx.clone())?;
            if decode_step && fetchable {
                self.score_guesses(i, &routed_ids);
            }
            if !draft {
                self.last_routed[i] = routed_ids;
                self.hot_experts.record(i, &self.last_routed[i], step);
            }
            stream = ffn_in.finish(&h, self.shared.cfg.v41)?;
            if let Some((_, m, _)) = prof.as_mut() {
                m.push(t_moe.elapsed().as_secs_f64());
            }
            if let Some((_, _, t)) = prof.as_mut() {
                t.push(t_layer.elapsed().as_secs_f64());
            }
        }

        if let Some((a, m, t)) = prof {
            let (sa, sm, st): (f64, f64, f64) = (a.iter().sum(), m.iter().sum(), t.iter().sum());
            let (ma, mm) = (
                a.iter().copied().fold(0.0, f64::max),
                m.iter().copied().fold(0.0, f64::max),
            );
            eprintln!(
                "[prof] attn: total {sa:.1}s avg {:.3}s max {ma:.3}s | moe: total {sm:.1}s avg {:.3}s max {mm:.3}s | layer: total {st:.1}s",
                sa / a.len() as f64,
                sm / m.len() as f64
            );
            // print the 6 slowest layers' breakdown
            let mut idx: Vec<usize> = (0..t.len()).collect();
            idx.sort_by(|x, y| t[*y].total_cmp(&t[*x]));
            eprintln!("[prof] slowest layers (layer: attn/moe/total):");
            for i in idx.iter().take(6) {
                eprintln!("  blk.{i}: {:.3}s / {:.3}s / {:.3}s", a[*i], m[*i], t[*i]);
            }
        }

        // Stop the prefetch thread: prefill is over, and decode reads a handful
        // of experts per layer — the thread's sequential stream would fight the
        // random-access hint below.
        if let Some(mut pf) = prefetcher {
            pf.stop();
        }

        // Restore the sparse-access hint after a prefill pass: decode reads a
        // handful of experts per layer, so SEQUENTIAL's aggressive readahead
        // would waste bandwidth pulling the wrong pages.
        if prefetch_layers {
            if let Some(mmap) = &self.shared.mmap {
                if let (Some(Some((b0, _))), Some(Some((_, e_n)))) = (
                    self.shared.layer_expert_ranges.first(),
                    self.shared.layer_expert_ranges.last(),
                ) {
                    let span = e_n.saturating_sub(*b0);
                    if span > 0 && *e_n <= mmap.len() {
                        let _ = mmap.advise_range(memmap2::Advice::Random, *b0, span);
                    }
                }
            }
        }

        // A plain pass needs only the last position's logits (and the engine's
        // `squeeze_batch_logits` requires a single row); the verification
        // pass takes every row, shaped `[1, seq, vocab]` for the engine.
        let logits = self.shared.logits(&stream, last_only)?;
        Ok(if last_only { logits } else { logits.unsqueeze(0)? })
    }

    /// Forward one decode step for `n_seq` **independent** sequences at their
    /// own `(1 token, position)` pairs, amortizing the routed-expert fetch and
    /// the MoE dispatch across the batch (each routed expert is fetched once
    /// and applied to every token that routes to it).
    ///
    /// The **attention** branch stays per-sequence — each sequence reads and
    /// writes its own [`KvState`] at its own position, so sequences never see
    /// one another's keys.  The **MoE/FFN** branch runs once on the
    /// concatenation of the per-sequence layer outputs, which is exact because
    /// `dispatch` is sequence-agnostic (each token's routing only depends on
    /// its own hidden state).  This is the engine-facing entry for
    /// `JOSHUA_BATCH`.
    ///
    /// Returns the per-sequence logits (one `n_vocab` vector each), split back
    /// from the shared output head.
    pub fn forward_sequences(&mut self, seqs: &[(&Tensor, usize)]) -> Result<Vec<Vec<f32>>> {
        let t_pass = std::time::Instant::now();
        let out = self.forward_sequences_inner(seqs)?;
        if !seqs.is_empty() {
            self.note_pass(true, t_pass.elapsed());
        }
        Ok(out)
    }

    fn forward_sequences_inner(&mut self, seqs: &[(&Tensor, usize)]) -> Result<Vec<Vec<f32>>> {
        let n_seq = seqs.len();
        if n_seq == 0 {
            return Ok(Vec::new());
        }
        crate::route_trace::begin_call(crate::route_trace::Phase::Decode);
        let hc = self.shared.hc_mult;
        let d = self.shared.tok_embeddings.hidden()?;

        // Persistent per-sequence KV: reset when the batch size changes (a new
        // batch of sequences starts), otherwise reuse the cache across steps so
        // multi-token generation keeps each sequence's attention history.
        if self.kv_seq.len() != n_seq {
            self.kv_seq = (0..n_seq)
                .map(|_| self.shared.new_kv())
                .collect::<Result<_>>()?;
            self.history_seq = vec![Vec::new(); n_seq];
        }

        // Per-sequence embeddings -> streams of one token each.
        let mut streams: Vec<Stream> = Vec::with_capacity(n_seq);
        let mut ids_cat: Vec<u32> = Vec::with_capacity(n_seq);
        for (s, (input, off)) in seqs.iter().enumerate() {
            let ids = input.flatten_all()?;
            let tok = self.shared.tok_embeddings.forward(&ids)?.reshape((1, 1, d))?;
            streams.push(Stream::from_embeddings(&tok, hc, self.shared.cfg.v41)?);
            let ids = ids.to_vec1::<u32>()?;
            note_tokens(&mut self.history_seq[s], *off, &ids)?;
            ids_cat.push(ids.first().copied().unwrap_or(0));
        }

        let step = self.hot_experts.begin_step(true);
        if self.hot_experts.refresh_due(true) {
            let hot = self.hot_experts.refresh();
            self.shared.residency.replace_hot_set(&hot);
            for (l, e) in hot {
                self.shared.residency.acquire(l, e);
            }
        }
        if step.is_multiple_of(crate::hot_experts::REFRESH_STEPS) {
            self.log_device_cache(step);
        }

        let ctx = self.ctx_whole(true);
        let v41 = self.shared.cfg.v41;
        let input_cat =
            Tensor::new(ids_cat.as_slice(), &self.shared.device).and_then(|t| t.unsqueeze(0))?;
        for (i, layer) in self.shared.layers.iter().enumerate() {
            // Per-sequence attention branch; the MoE then runs once on the
            // concatenation of every sequence's FFN input.
            let mut ffn_in: Vec<FfnInput> = Vec::with_capacity(n_seq);
            for (s, stream) in streams.drain(..).enumerate() {
                ffn_in.push(layer.attend(
                    &self.shared.cfg,
                    &mut self.kv_seq[s],
                    i,
                    stream,
                    seqs[s].1,
                    &self.history_seq[s],
                    self.shared.max_seq,
                )?);
            }
            let h_cat = Tensor::cat(&ffn_in.iter().map(|f| f.h.clone()).collect::<Vec<_>>(), 1)?;
            let (h_out, _routed) = layer.ffn.forward(&h_cat, &input_cat, ctx.clone())?;
            // Split the MoE output back per sequence (one token each).
            for (s, f) in ffn_in.into_iter().enumerate() {
                streams.push(f.finish(&h_out.narrow(1, s, 1)?, v41)?);
            }
        }

        // Logits head over every sequence's last-layer stream.
        let stream = Stream {
            xs: Tensor::cat(&streams.iter().map(|s| s.xs.clone()).collect::<Vec<_>>(), 1)?,
            pre: v41
                .then(|| Tensor::cat(&streams.iter().map(|s| s.pre.clone().unwrap()).collect::<Vec<_>>(), 1))
                .transpose()?,
        };
        let logits_all = self.shared.logits(&stream, false)?; // [n_seq, n_vocab]
        (0..n_seq)
            .map(|s| logits_all.narrow(0, s, 1)?.squeeze(0)?.to_vec1())
            .collect()
    }

    /// Routed expert bytes addressable by this rank versus the unsharded total.
    #[cfg(feature = "distributed")]
    pub(crate) fn distributed_expert_bytes(&self) -> (usize, usize) {
        self.shared
            .layers
            .iter()
            .fold((0, 0), |(local, full), layer| {
                let FeedForward::Moe(moe) = &layer.ffn;
                match &moe.distributed {
                    Some(shards) => (local + shards.local_bytes, full + shards.full_bytes),
                    None => (local, full),
                }
            })
    }

    #[cfg(feature = "distributed")]
    fn distributed_prefetch_is_shard_only(&self) -> bool {
        self.shared.mmap.is_none()
            && self.shared.file.is_none()
            && self.shared.layer_expert_ranges.is_empty()
            && self.shared.device_pool.is_none()
            && self.shared.layers.iter().all(|layer| {
                let FeedForward::Moe(moe) = &layer.ffn;
                moe.experts.is_empty() && moe.distributed.is_some() && moe.device_pool.is_none()
            })
    }

    /// Number of routed experts whose weights are mmap-backed (and therefore
    /// prefetchable) vs the total, for diagnostics.
    pub fn mmap_backed_experts(&self) -> (usize, usize) {
        let (mut backed, mut total) = (0, 0);
        for layer in &self.shared.layers {
            let FeedForward::Moe(moe) = &layer.ffn;
            for e in &moe.experts {
                total += 1;
                if e.prefetch.is_some() {
                    backed += 1;
                }
            }
        }
        (backed, total)
    }

    /// Drop the pending verification checkpoint.  A pass whose drafts were all
    /// accepted needs no rollback, so its per-layer captures can be released
    /// rather than held while the session sits in a pool.
    pub fn discard_verify(&mut self) {
        self.verify = None;
    }

    /// Reset the KV caches so this instance can serve an unrelated prompt.
    pub fn clear_kv_cache(&mut self) {
        match self.shared.new_kv() {
            Ok(kv) => self.kv = kv,
            Err(e) => eprintln!("deepseek4: failed to reset the KV state: {e}"),
        }
        self.history.clear();
        // A pending verification checkpoint refers into the caches just
        // replaced; drop it.  Prefix checkpoints hold copies of the same
        // layers, so they are stale too.
        self.verify = None;
        self.prefix.points.clear();
        // The batched path keeps its own per-sequence history and only
        // rebuilds it when the batch size changes, so a same-sized batch
        // after a reset would otherwise continue the previous batch's
        // attention.  Drop it; `forward_sequences` re-creates it empty.
        self.kv_seq.clear();
        // The speculative prefetch predicts from the *previous step's*
        // routing; after a reset that routing belongs to whatever ran on
        // this instance before, so drop it.  (Advice-only either way — a
        // stale prediction can waste readahead, never change logits.)
        for ids in &mut self.last_routed {
            ids.clear();
        }
    }
}

// ─── Layer-streaming prefill (shared framework) ──────────────────────────────
impl crate::stream_prefill::StreamPrefill for ModelWeights {
    fn n_layers(&self) -> usize {
        self.shared.layers.len()
    }

    fn begin_stream(&mut self) {
        crate::route_trace::begin_call(crate::route_trace::Phase::Prefill);
    }

    fn end_stream(&mut self, end: usize) {
        // Every layer has seen every chunk: the state now stands at the
        // prompt's end, the boundary an edit of the next turn resumes from.
        // (The layer-outer sweep cannot expose intermediate chunk boundaries:
        // at any point inside it, some layers have not reached that chunk.)
        self.take_prefix_checkpoint(end);
    }

    fn set_stream_progress(&mut self, chunk: usize, n_chunks: usize, row_base: usize) {
        // Only the final chunk's last row is the routing the decode that
        // follows continues from; the trace numbers rows across the prompt.
        self.stream_ctx = DispatchCtx {
            decode: false,
            seed_prefill: chunk + 1 == n_chunks,
            trace_row_base: row_base,
            trace_chunk: chunk,
            prefill_timing: Arc::clone(&self.prefill_timing),
        };
    }

    fn embed_chunk(&self, tokens: &[u32], device: &candle_core::Device) -> Result<Tensor> {
        let hc = self.shared.hc_mult;
        let d = self.shared.tok_embeddings.hidden()?;
        let tok = self
            .shared
            .tok_embeddings
            .forward(&Tensor::new(tokens, device)?.unsqueeze(0)?)?
            .reshape((1, tokens.len(), d))?;
        Stream::from_embeddings(&tok, hc, self.shared.cfg.v41)?.pack()
    }

    fn apply_layer_chunk(
        &mut self,
        l: usize,
        xs: &Tensor,
        pos: usize,
        tokens: &[u32],
    ) -> Result<Tensor> {
        let t_pass = std::time::Instant::now();
        let out = self.apply_layer_chunk_inner(l, xs, pos, tokens)?;
        self.note_pass(false, t_pass.elapsed());
        Ok(out)
    }

    fn final_logits(&self, last: &Tensor) -> Result<Tensor> {
        let logits = self.final_logits_inner(last);
        self.log_prefill_timing(None);
        logits
    }
}

impl ModelWeights {
    fn apply_layer_chunk_inner(
        &mut self,
        l: usize,
        xs: &Tensor,
        pos: usize,
        tokens: &[u32],
    ) -> Result<Tensor> {
        let layer = &self.shared.layers[l];
        let v41 = self.shared.cfg.v41;
        // Chunks arrive in order within each layer, so every earlier
        // position is known by the time a chunk's engram looks back.
        note_tokens(&mut self.history, pos, tokens)?;
        let ffn_in = layer.attend(
            &self.shared.cfg,
            &mut self.kv,
            l,
            Stream::unpack(xs, v41)?,
            pos,
            &self.history,
            self.shared.max_seq,
        )?;
        let input = Tensor::new(tokens, &self.shared.device)?.unsqueeze(0)?;
        let (h, routed_ids) = layer.ffn.forward(&ffn_in.h, &input, self.stream_ctx.clone())?;
        self.last_routed[l] = routed_ids;
        // Advisory: routing recording feeds the (hot-expert) prefetch policy,
        // never the logits.  Record against a fixed step; prefilter streaming
        // does not advance the decode clock.
        let step = self.hot_experts.begin_step(false);
        self.hot_experts.record(l, &self.last_routed[l], step);
        ffn_in.finish(&h, v41)?.pack()
    }

    fn final_logits_inner(&self, last: &Tensor) -> Result<Tensor> {
        self.shared.logits(&Stream::unpack(last, self.shared.cfg.v41)?, true)
    }

    /// Record `tokens` at positions `[pos, pos + len)` of this session's
    /// token history (the engram hashes preceding n-grams).
    fn note_tokens(&mut self, pos: usize, tokens: &[u32]) -> Result<()> {
        note_tokens(&mut self.history, pos, tokens)
    }
}

/// Write `tokens` into `history` at `[pos, pos + len)`.  Later entries are
/// kept (a layer-streamed prefill revisits earlier chunks per layer).  Only
/// the engram reads the history, so positions never fed through this
/// session (a caller starting mid-sequence) are left as token 0 rather than
/// refused.
fn note_tokens(history: &mut Vec<u32>, pos: usize, tokens: &[u32]) -> Result<()> {
    let end = pos + tokens.len();
    if history.len() < end {
        history.resize(end, 0);
    }
    history[pos..end].copy_from_slice(tokens);
    Ok(())
}

/// Slice a [`RawBlock`] expert tensor (IQ2_XXS or MXFP4 in the released
/// GGUFs) into per-expert [`QMatMul`]s whose blocks stay in the mapping (see
/// [`crate::moe::split_raw_experts`]).
fn split_raw_experts<B: RawBlock, R: Read + Seek>(
    rd: &mut Reader<R>,
    name: &str,
    info: &crate::gguf_ext::RawTensorInfo,
    n_expert: usize,
) -> Result<Vec<ExpertTensor>> {
    let Some(raw) = rd.raw.as_ref() else {
        candle_core::bail!("deepseek4: no raw header for `{name}`");
    };
    crate::moe::split_raw_experts::<B, R>(
        "deepseek4",
        raw,
        &mut rd.reader,
        rd.mmap.as_ref(),
        &rd.expert_device,
        name,
        info,
        n_expert,
    )?
    .into_iter()
    .map(|b| Ok(ExpertTensor { qmatmul: QMatMul::from_qtensor(b.tensor)?, prefetch: b.prefetch }))
    .collect()
}

fn load_moe<R: Read + Seek>(
    rd: &mut Reader<R>,
    p: &str,
    cfg: &Config,
    layer: usize,
    hash: bool,
) -> Result<Moe> {
    // Router weight `[n_expert, n_embd]`, kept transposed + contiguous for
    // the per-call `x @ Wᵀ` (numerically identical to transposing per call).
    let gate_name = format!("{p}.ffn_gate_inp.weight");
    let gate = rd.f32_tensor(&gate_name)?;
    if gate.dims() != [cfg.n_expert, cfg.n_embd] {
        candle_core::bail!(
            "deepseek4: `{gate_name}` should be [n_expert={}, n_embd={}], got {:?}",
            cfg.n_expert, cfg.n_embd, gate.dims()
        );
    }
    let gate_t = gate.t()?.contiguous()?;
    let gate_bias = if hash {
        None
    } else {
        rd.has(&format!("{p}.exp_probs_b.bias"))
            .then(|| {
                let name = format!("{p}.exp_probs_b.bias");
                let bias = rd.f32_tensor(&name)?;
                if bias.dims() != [cfg.n_expert] {
                    candle_core::bail!(
                        "deepseek4: `{name}` should be [n_expert={}], got {:?}",
                        cfg.n_expert, bias.dims()
                    );
                }
                crate::moe::center_selection_bias(&bias)
            })
            .transpose()?
    };
    // A hash layer routes through the table on every token, so a missing one is
    // a load error rather than something to discover on the first forward pass.
    let tid2eid = if hash {
        // The id table ships as I32 in every DeepSeek-V4-Flash GGUF; candle
        // cannot name that dtype, so the raw header is used.
        Some(rd.i32_to_f32_tensor(&format!("{p}.ffn_gate_tid2eid.weight"))?)
    } else {
        None
    };
    if let Some(t) = &tid2eid {
        // `dispatch` unflattens the routed ids assuming `n_expert_used` per token.
        let dims = t.shape().dims().to_vec();
        if dims.len() != 2 || dims[1] != cfg.n_expert_used {
            candle_core::bail!(
                "deepseek4: `{p}.ffn_gate_tid2eid.weight` should be [n_vocab, {}], got {dims:?}",
                cfg.n_expert_used
            );
        }
    }

    let clamp = cfg.swiglu_clamp.get(layer).copied().unwrap_or(0.0);
    #[cfg(feature = "distributed")]
    let distributed = if rd.cluster.is_some() {
        if gate_t.dim(1)? != cfg.n_expert {
            candle_core::bail!("deepseek4: invalid distributed router dimensions");
        }
        Some(
            load_distributed_experts(rd, p, cfg, gate_t.dim(0)?, clamp)
                .map_err(candle_core::Error::wrap)?,
        )
    } else {
        None
    };
    #[cfg(feature = "distributed")]
    let sharded = distributed.is_some();
    #[cfg(not(feature = "distributed"))]
    let sharded = false;
    let experts = if sharded {
        Vec::new()
    } else {
        let gate_exps = split_experts(rd, &format!("{p}.ffn_gate_exps.weight"), cfg.n_expert)?;
        let up_exps = split_experts(rd, &format!("{p}.ffn_up_exps.weight"), cfg.n_expert)?;
        let down_exps = split_experts(rd, &format!("{p}.ffn_down_exps.weight"), cfg.n_expert)?;
        gate_exps
            .into_iter()
            .zip(up_exps)
            .zip(down_exps)
            .map(|((gate, up), down)| {
                let prefetch = match (&gate.prefetch, &up.prefetch, &down.prefetch) {
                    (Some(g), Some(u), Some(d)) => Some(crate::residency::ExpertHandles {
                        gate: g.clone(),
                        up: u.clone(),
                        down: d.clone(),
                    }),
                    _ => None,
                };
                let source = match (&rd.file, &prefetch) {
                    (Some(file), Some(h)) => match (
                        h.gate.mapped_range(),
                        h.up.mapped_range(),
                        h.down.mapped_range(),
                    ) {
                        (Some(g), Some(u), Some(d)) => {
                            crate::expert_read::ExpertSource::new(file, [g, u, d])
                        }
                        _ => None,
                    },
                    _ => None,
                };
                Mlp {
                    gate: gate.qmatmul,
                    up: up.qmatmul,
                    down: down.qmatmul,
                    clamp,
                    precise_cpu_silu: crate::precise::precise_vulkan_device(&rd.device),
                    prefetch,
                    source,
                }
            })
            .collect()
    };

    let shared = if cfg.n_expert_shared > 0 {
        Some(Mlp {
            gate: rd.qmatmul(&format!("{p}.ffn_gate_shexp.weight"))?,
            up: rd.qmatmul(&format!("{p}.ffn_up_shexp.weight"))?,
            down: rd.qmatmul(&format!("{p}.ffn_down_shexp.weight"))?,
            clamp: cfg.swiglu_clamp_shexp.get(layer).copied().unwrap_or(0.0),
            prefetch: None,
            source: None,
            precise_cpu_silu: crate::precise::precise_vulkan_device(&rd.device),
        })
    } else {
        None
    };

    Ok(Moe {
        gate_t,
        gate_bias,
        tid2eid,
        experts,
        #[cfg(feature = "distributed")]
        distributed,
        shared,
        n_expert_used: cfg.n_expert_used,
        weights_scale: cfg.expert_weights_scale,
        hash,
        expert_device: rd.expert_device.clone(),
        layer: layer as u32,
        device_pool: None,
        #[cfg(unix)]
        nvme_pool: None,
        cache_aware: Default::default(),
    })
}

#[cfg(feature = "distributed")]
fn load_distributed_experts<R: Read + Seek>(
    rd: &Reader<R>,
    p: &str,
    cfg: &Config,
    hidden: usize,
    clamp: f64,
) -> anyhow::Result<DistributedMoe> {
    use crate::distributed::shard::{dtype_layout, ShardSpec, ShardedTensor};
    use crate::gguf_ext::RawTensorInfo;
    use anyhow::{ensure, Context};
    ensure!(
        rd.device.is_cpu() && rd.expert_device.is_cpu(),
        "cluster experts require CPU"
    );
    let raw = rd
        .raw
        .as_ref()
        .context("cluster requires raw GGUF header")?;
    let mmap = rd
        .mmap
        .as_ref()
        .context("cluster requires mapped weights")?;
    let cluster = rd.cluster.as_ref().context("missing cluster session")?;
    ensure!(
        cfg.n_expert > 0 && cfg.n_expert_used > 0 && cfg.n_expert_used <= cfg.n_expert,
        "invalid routed expert counts"
    );
    ensure!(
        cfg.n_expert <= 1 << 24,
        "expert count exceeds exact f32 routing broadcast range"
    );
    let get = |suffix: &str| {
        raw.tensors
            .get(&format!("{p}.{suffix}.weight"))
            .with_context(|| format!("missing {p}.{suffix}.weight"))
    };
    let gate = get("ffn_gate_exps")?;
    let up = get("ffn_up_exps")?;
    let down = get("ffn_down_exps")?;
    ensure!(
        gate.dims.len() == 3 && gate.dims[0] == cfg.n_expert && gate.dims[2] == hidden,
        "invalid gate expert dimensions"
    );
    let intermediate = gate.dims[1];
    ensure!(up.dims == gate.dims, "gate/up expert dimensions differ");
    ensure!(
        down.dims == [cfg.n_expert, hidden, intermediate],
        "invalid down expert dimensions"
    );
    let range = ShardSpec::new(cluster.rank(), cluster.world_size())?
        .input_range(intermediate, dtype_layout(down.dtype)?.block_elements)?;
    let mut full_bytes = 0usize;
    let mut strides = Vec::new();
    for info in [gate, up, down] {
        let layout = dtype_layout(info.dtype)?;
        info.dims
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .context("expert tensor element count overflow")?;
        ensure!(
            info.dims[2] > 0 && info.dims[2].is_multiple_of(layout.block_elements),
            "expert input dimension is not block-aligned"
        );
        let row = (info.dims[2] / layout.block_elements)
            .checked_mul(layout.block_bytes)
            .context("expert row bytes overflow")?;
        let stride = row
            .checked_mul(info.dims[1])
            .context("expert stride overflow")?;
        let total = stride
            .checked_mul(cfg.n_expert)
            .context("expert tensor bytes overflow")?;
        let start = usize::try_from(
            raw.tensor_data_offset
                .checked_add(info.offset)
                .context("expert file offset overflow")?,
        )?;
        ensure!(
            start
                .checked_add(total)
                .context("expert file end overflow")?
                <= mmap.len(),
            "expert tensor exceeds mapping"
        );
        full_bytes = full_bytes
            .checked_add(total)
            .context("expert byte accounting overflow")?;
        strides.push((row, stride));
    }
    let matrix = |info: &RawTensorInfo,
                  expert: usize,
                  rows: std::ops::Range<usize>,
                  stride: (usize, usize)|
     -> anyhow::Result<RawTensorInfo> {
        let relative = expert
            .checked_mul(stride.1)
            .and_then(|v| {
                rows.start
                    .checked_mul(stride.0)
                    .and_then(|r| v.checked_add(r))
            })
            .context("expert slice offset overflow")?;
        Ok(RawTensorInfo {
            dtype: info.dtype,
            dims: vec![rows.len(), info.dims[2]],
            offset: info
                .offset
                .checked_add(u64::try_from(relative)?)
                .context("expert slice file offset overflow")?,
        })
    };
    let mut experts = Vec::with_capacity(cfg.n_expert);
    let mut local_bytes = 0usize;
    for e in 0..cfg.n_expert {
        let g = matrix(gate, e, range.clone(), strides[0])?;
        let u = matrix(up, e, range.clone(), strides[1])?;
        let d = matrix(down, e, 0..hidden, strides[2])?;
        let expert = DistributedExpert {
            gate: ShardedTensor::with_input_range(
                mmap.clone(),
                &g,
                raw.tensor_data_offset,
                0..hidden,
            )?,
            up: ShardedTensor::with_input_range(
                mmap.clone(),
                &u,
                raw.tensor_data_offset,
                0..hidden,
            )?,
            down: ShardedTensor::with_input_range(
                mmap.clone(),
                &d,
                raw.tensor_data_offset,
                range.clone(),
            )?,
        };
        for t in [&expert.gate, &expert.up, &expert.down] {
            for row in t.row_ranges() {
                local_bytes = local_bytes
                    .checked_add(row.len())
                    .context("shard byte accounting overflow")?;
            }
        }
        experts.push(expert);
    }
    Ok(DistributedMoe {
        experts,
        cluster: cluster.clone(),
        clamp,
        local_bytes,
        full_bytes,
    })
}

/// Split a 3-D expert weight `[n_expert, out, in]` into `n_expert` quantized
/// 2-D `QMatMul`s by carving its raw quantized byte-buffer.
fn split_experts<R: Read + Seek>(
    rd: &mut Reader<R>,
    name: &str,
    n_expert: usize,
) -> Result<Vec<ExpertTensor>> {
    // Raw block expert tensors (IQ2_XXS is how DeepSeek-V4-Flash GGUFs store
    // gate/up): candle cannot represent the dtype, so slice per-expert block
    // ranges straight out of the mapping and decode at matmul time.  Only
    // falls back to a full f32 decode when there is no mapping (tests).
    let raw_info = rd.raw.as_ref().and_then(|r| r.tensors.get(name)).cloned();
    if let Some(info) = raw_info {
        if let Some(experts) = crate::with_raw_block!(info.dtype, B => {
            split_raw_experts::<B, R>(rd, name, &info, n_expert)
        }) {
            return experts;
        }
    }
    // Read the shape and dtype straight from the header instead of
    // materialising the tensor first: on an accelerator `Reader::qtensor`
    // would upload the whole `[n_expert, out, in]` stack to VRAM (28 GiB for
    // V4-Flash's Q2_K `ffn_down_exps`) only to slice it back into per-expert
    // pieces.
    let (out, inn, dtype) = match rd.ct.tensor_infos.get(name) {
        Some(info) => {
            let dims = info.shape.dims().to_vec();
            if dims.len() != 3 || dims[0] != n_expert {
                candle_core::bail!(
                    "deepseek4: expected expert tensor `{name}` shaped [n_expert, out, in], got {dims:?}"
                );
            }
            (dims[1], dims[2], info.ggml_dtype)
        }
        None => candle_core::bail!("deepseek4: tensor `{name}` is missing from the GGUF header"),
    };

    // The routed experts are built on `rd.expert_device` — the CPU for every
    // mapped model, including a GPU build (see `Reader::expert_device`), so
    // this borrow path is the production one on an accelerator too: the dense
    // set is what gets uploaded, not the 72 GiB expert pool (the VRAM expert
    // cache uploads individual experts from these borrowed tensors).
    if let Some(mmap) = rd.mmap.clone().filter(|_| rd.expert_device.is_cpu()) {
        if let Some(info) = rd.ct.tensor_infos.get(name) {
            let block_size = dtype.block_size();
            let per_elems = out * inn;
            if block_size > 0 && per_elems.is_multiple_of(block_size) {
                let per_bytes = per_elems / block_size * dtype.type_size();
                let base = rd.ct.tensor_data_offset.saturating_add(info.offset) as usize;
                let mut borrowed = Vec::with_capacity(n_expert);
                for e in 0..n_expert {
                    match crate::mmap_tensor::borrowed_range(
                        &mmap,
                        dtype,
                        base + e * per_bytes,
                        (out, inn).into(),
                    )? {
                        Some(t) => borrowed.push(ExpertTensor {
                            qmatmul: QMatMul::from_qtensor(t)?,
                            prefetch: crate::mmap_tensor::prefetch_handle(
                                &mmap,
                                dtype,
                                base + e * per_bytes,
                                per_elems / block_size,
                            ),
                        }),
                        None => {
                            borrowed.clear();
                            break;
                        }
                    }
                }
                if borrowed.len() == n_expert {
                    return Ok(borrowed);
                }
            }
        }
    }

    let qt = rd.qtensor(name)?;
    // Split the whole stacked tensor into per-expert slices for the storage of
    // whatever `qt` actually holds.  The streamed (no-mmap) path decodes the
    // weight to f32, so the storage dtype here is the *decoded* one, not the
    // GGUF header dtype — slicing by the decoded dtype's block size is the only
    // way the per-expert `QStorage::from_data` is block-aligned.  (The
    // production mmap path takes the `borrowed_range` branch above and never
    // reaches this fallback for a well-formed file.)
    let storage_dtype = qt.dtype();
    let bytes = qt.data()?;
    let block = storage_dtype.block_size();
    let per_elems = out * inn;
    let per_bytes = if block > 0 && per_elems.is_multiple_of(block) {
        per_elems / block * storage_dtype.type_size()
    } else {
        // Unquantized (f32/f16/bf16) storage, or a block that doesn't divide the
        // per-expert element count: each expert is `per_elems` contiguous
        // `type_size`-byte elements.
        per_elems
            .checked_mul(storage_dtype.type_size())
            .ok_or_else(|| {
                candle_core::Error::Msg(format!("deepseek4: expert tensor `{name}` size overflow"))
            })?
    };
    let total_needed = per_bytes.checked_mul(n_expert).ok_or_else(|| {
        candle_core::Error::Msg(format!("deepseek4: expert tensor `{name}` size overflow"))
    })?;
    if bytes.len() < total_needed {
        candle_core::bail!(
            "deepseek4: expert tensor `{name}` byte length {} is smaller than the {} experts × {per_bytes} bytes needed",
            bytes.len(),
            n_expert
        );
    }
    let mut experts = Vec::with_capacity(n_expert);
    for e in 0..n_expert {
        let slice = &bytes[e * per_bytes..(e + 1) * per_bytes];
        // Rebuild with the *storage* dtype, not the header dtype, so a decoded
        // (f32) fallback storage is sliced consistently.
        let storage = QStorage::from_data(Cow::Borrowed(slice), &rd.expert_device, storage_dtype)?;
        let qt = QTensor::new(storage, (out, inn))?;
        experts.push(ExpertTensor {
            qmatmul: QMatMul::from_qtensor(qt)?,
            prefetch: None,
        });
    }
    Ok(experts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Tier-3 engagement is **gated off**: no `--ssd-expert-cache` setting
    /// resolves to a budget, so no loader builds a slab and the historical
    /// all-host path is what runs.
    ///
    /// Engagement was disabled because a *staged* expert computed slightly
    /// different values from the same expert on the host path, drifting decode
    /// logits ~1e-3 (and differently per run).  The executor and its unit tests
    /// remain; this test pins the gate so re-enabling Tier-3 cannot happen
    /// without deliberately rewriting it to assert the resolver's real budget
    /// (and the parity test in `tests/ssd_expert_cache_tests.rs` to assert
    /// identical outputs through the staged path).
    #[test]
    fn ssd_expert_cache_is_gated_off() {
        use crate::placement::SsdExpertCache as S;
        const GIB: u64 = 1 << 30;
        const POOL: u64 = 200 * GIB;

        for setting in [
            S::Unset,
            S::Disabled,
            S::Bytes(0),
            S::Bytes(1),
            S::Bytes(3 * GIB),
            S::Auto,
        ] {
            assert_eq!(
                resolve_ssd_expert_cache_bytes(setting, Some(64 * GIB), POOL),
                None,
                "{setting:?} must not resolve a Tier-3 budget while engagement is gated"
            );
            assert_eq!(
                resolve_ssd_expert_cache_bytes(setting, None, POOL),
                None,
                "{setting:?} must stay off without a RAM probe too"
            );
        }
    }

    #[test]
    fn b50_precision_workload_stays_within_qualification() {
        assert!(qualified_precision_workload(249, true, 0));
        assert!(!qualified_precision_workload(250, true, 0));
        assert!(!qualified_precision_workload(0, true, 0));
        assert!(!qualified_precision_workload(249, false, 0));
        assert!(!qualified_precision_workload(249, true, 1));
    }

    #[test]
    #[ignore = "manual B50 model header check; requires JOSHUA_B50_MODEL"]
    fn b50_precision_real_model_signature() -> Result<()> {
        let path = std::env::var("JOSHUA_B50_MODEL").expect("JOSHUA_B50_MODEL");
        let mut f = std::fs::File::open(path)?;
        let mut ct = gguf_file::Content::read(&mut f)?;
        let mut cfg = Config::from_metadata(&ct.metadata)?;
        assert!(qualified_precision_signature(&ct, &cfg));
        #[cfg(all(feature = "vulkan", target_arch = "x86_64"))]
        if let Ok(expected) = std::env::var("JOSHUA_EXPECT_B50_PRECISION") {
            let device = Device::new_vulkan(0)?;
            let selected = validated_vulkan_device(&ct, &cfg, &device, 249, true, 0)?;
            assert_eq!(crate::precise::precise_vulkan_device(&selected), expected == "1");
            assert!(device.same_device(&selected));
            assert!(!crate::precise::precise_vulkan_device(&device));
            let outside = validated_vulkan_device(&ct, &cfg, &device, 250, true, 0)?;
            assert!(!crate::precise::precise_vulkan_device(&outside));
        }
        cfg.n_expert_used += 1;
        assert!(!qualified_precision_signature(&ct, &cfg));
        cfg.n_expert_used -= 1;
        // A later layer with a different quantization must not inherit
        // another model's validated CPU expert arithmetic contract.
        ct.tensor_infos
            .get_mut("blk.39.ffn_down_exps.weight")
            .unwrap()
            .ggml_dtype = GgmlDType::Q6K;
        assert!(!qualified_precision_signature(&ct, &cfg));
        Ok(())
    }

    /// Routing buckets by (token, slot) into per-expert lists, and a router
    /// id naming no expert is a loud error (it used to be silently dropped,
    /// quietly degrading the output on corrupt routing).
    #[test]
    fn bucket_by_expert_buckets_and_rejects_out_of_range_ids() {
        // 2 tokens, k = 2: ids [0, 1 | 1, 0], weights 1..4.
        let ids = [0u32, 1, 1, 0];
        let wts = [1.0f32, 2.0, 3.0, 4.0];
        let buckets = bucket_by_expert(&ids, &wts, 2, 2, 2).unwrap();
        assert_eq!(buckets[0], vec![(0, 1.0), (1, 4.0)]);
        assert_eq!(buckets[1], vec![(0, 2.0), (1, 3.0)]);

        let err = bucket_by_expert(&[0, 1, 2, 0], &wts, 2, 2, 2).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("out of 2") && msg.contains("expert 2"),
            "error should name the expert and the expert count: {msg}"
        );

        // Dimension mismatches stay loud too.
        assert!(bucket_by_expert(&[0, 1], &wts, 2, 2, 2).is_err());
        assert!(bucket_by_expert(&[0, 1, 0, 0], &[1.0, 2.0, 3.0], 2, 2, 2).is_err());
    }

    fn md() -> HashMap<String, gguf_file::Value> {
        let mut m = HashMap::new();
        let u32v = |v: u32| gguf_file::Value::U32(v);
        let f32v = |v: f32| gguf_file::Value::F32(v);
        m.insert("deepseek4.block_count".into(), u32v(43));
        m.insert("deepseek4.attention.head_count".into(), u32v(64));
        m.insert("deepseek4.embedding_length".into(), u32v(4096));
        m.insert(
            "deepseek4.attention.layer_norm_rms_epsilon".into(),
            f32v(1e-6),
        );
        m.insert("deepseek4.attention.q_lora_rank".into(), u32v(1024));
        m.insert("deepseek4.attention.key_length".into(), u32v(512));
        m.insert("deepseek4.expert_count".into(), u32v(256));
        m.insert("deepseek4.expert_used_count".into(), u32v(6));
        m
    }

    /// The real DeepSeek-V4-Flash GGUFs store the rope dim at
    /// `deepseek4.rope.dimension_count`; older files used the
    /// `attention.`-prefixed key.  Both must parse to the same config.
    #[test]
    fn rope_dim_reads_both_metadata_keys() {
        let mut m = md();
        m.insert(
            "deepseek4.rope.dimension_count".into(),
            gguf_file::Value::U32(64),
        );
        let cfg = Config::from_metadata(&m).unwrap();
        assert_eq!(cfg.rope_head_dim, 64);
        assert_eq!(cfg.nope_head_dim, 512 - 64);

        let mut m = md();
        m.insert(
            "deepseek4.attention.rope.dimension_count".into(),
            gguf_file::Value::U32(64),
        );
        let cfg = Config::from_metadata(&m).unwrap();
        assert_eq!(cfg.rope_head_dim, 64);
        assert_eq!(cfg.nope_head_dim, 512 - 64);
    }

    /// Missing rope metadata must be a load-time error, not a silent collapse
    /// to a degenerate 1-wide rotary (which would produce an unreadable
    /// `[b, h, t, 1]` rope slice mid-generation).
    #[test]
    fn missing_rope_dim_is_a_load_error() {
        let err = match Config::from_metadata(&md()) {
            Err(e) => e,
            Ok(_) => panic!("from_metadata must reject a file with no rotary-dimension metadata"),
        };
        let msg = err.to_string();
        assert!(
            msg.contains("rope"),
            "error should name the rotary-dimension metadata, got: {msg}"
        );
    }

    /// The compressed layers' rope is YaRN-interpolated but carries no
    /// magnitude factor, even when the GGUF sets a YaRN log multiplier:
    /// llama.cpp cancels ggml's YaRN mscale for DeepSeek-V4 and keeps the
    /// attention scale at 1/sqrt(head_dim).
    #[test]
    fn yarn_rope_is_interpolated_but_unit_norm() {
        let mut m = md();
        let f32v = gguf_file::Value::F32;
        m.insert(
            "deepseek4.rope.dimension_count".into(),
            gguf_file::Value::U32(64),
        );
        m.insert(
            "deepseek4.rope.scaling.type".into(),
            gguf_file::Value::String("yarn".into()),
        );
        m.insert("deepseek4.rope.scaling.factor".into(), f32v(16.0));
        m.insert(
            "deepseek4.rope.scaling.original_context_length".into(),
            gguf_file::Value::U32(65536),
        );
        m.insert(
            "deepseek4.rope.scaling.yarn_log_multiplier".into(),
            f32v(0.1),
        );
        let cfg = Config::from_metadata(&m).unwrap();
        assert!(cfg.yarn.is_some());
        let base = 160_000f32;
        let r = rope_table(&cfg, &Device::Cpu, base, true, 4096).unwrap();

        // Rotate the unit vector (1, 0) of every pair at every position: the
        // result is (cos, sin) of the pair's angle, times any magnitude.
        let seq = 4096;
        let ones: Vec<f32> = (0..seq * 32).flat_map(|_| [1f32, 0.0]).collect();
        let x = Tensor::from_vec(ones, (1, 1, seq, 64), &Device::Cpu).unwrap();
        let y = r.apply(&x, 0).unwrap().reshape((seq, 32, 2)).unwrap();
        let norm = y.sqr().unwrap().sum(2).unwrap();
        let worst = (norm - 1.0)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(worst < 1e-5, "rope table is not unit-norm: {worst}");

        // Interpolation still applies: at position 1 the angle of the lowest
        // frequency pair is its inverse frequency divided by the factor.
        let want = base.powf(-62.0 / 64.0) / 16.0;
        let got = y
            .get(1)
            .unwrap()
            .get(31)
            .unwrap()
            .get(1)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            (got - want).abs() <= 1e-3 * want,
            "lowest-frequency angle {got}, want {want}"
        );
    }
    #[test]
    fn hadamard_rows_matches_dense_transform_without_mutating_input() -> Result<()> {
        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 31.0) / 7.0).collect();
        // Exercise multiple leading dimensions and a non-contiguous input.
        let input = Tensor::from_vec(values, (2, 4, 8), &Device::Cpu)?.transpose(0, 1)?;
        let original = input.flatten_all()?.to_vec1::<f32>()?;
        let output = hadamard_rows(&input)?;
        assert_eq!(output.dims(), input.dims());
        let actual = output.flatten_all()?.to_vec1::<f32>()?;
        for (row, expected_input) in actual.chunks_exact(8).zip(original.chunks_exact(8)) {
            for (i, &value) in row.iter().enumerate() {
                let expected: f32 = expected_input
                    .iter()
                    .enumerate()
                    .map(|(j, x)| {
                        if (i & j).count_ones() % 2 == 0 {
                            *x
                        } else {
                            -*x
                        }
                    })
                    .sum::<f32>()
                    / 8f32.sqrt();
                assert!((value - expected).abs() < 1e-5);
            }
        }
        assert_eq!(input.flatten_all()?.to_vec1::<f32>()?, original);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn hadamard_rows_cuda_matches_cpu_across_dims() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        for d in [1usize, 2, 8, 16, 64, 128, 256] {
            let values: Vec<f32> = (0..(2 * 3 * d))
                .map(|i| ((i as f32) * 0.137 - 1.5).sin() * 1.7)
                .collect();
            let cpu_in = Tensor::from_vec(values, (2, 3, d), &Device::Cpu)?.transpose(0, 1)?;
            let gpu_in = cpu_in.to_device(&dev)?;
            let orig_gpu = gpu_in.flatten_all()?.to_vec1::<f32>()?;
            let want = hadamard_rows(&cpu_in)?.flatten_all()?.to_vec1::<f32>()?;
            let got_t = hadamard_rows(&gpu_in)?;
            assert!(got_t.device().is_cuda());
            assert_eq!(got_t.dims(), gpu_in.dims());
            let got = got_t.flatten_all()?.to_vec1::<f32>()?;
            for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "d={d} idx={i}: cuda={a} cpu={b}"
                );
            }
            assert_eq!(gpu_in.flatten_all()?.to_vec1::<f32>()?, orig_gpu);
        }
        Ok(())
    }
}
