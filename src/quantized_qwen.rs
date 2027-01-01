//! Pure-Rust quantized loader for the Qwen family of GGUF architectures.
//!
//! One loader covers every Qwen decoder llama.cpp can convert:
//!
//! | `general.architecture` | Models | Attention | FFN |
//! |---|---|---|---|
//! | `llama`      | Llama 1/2/3, Mistral, Mixtral, TinyLlama, SmolLM, Yi | interleaved RoPE | dense or MoE |
//! | `phi3`       | Phi-3, Phi-3.5, Phi-4             | fused QKV                 | fused SwiGLU |
//! | `qwen`       | Qwen (1)                          | fused QKV + bias          | dense |
//! | `qwen2`      | Qwen1.5, Qwen2, Qwen2.5           | QKV bias                  | dense |
//! | `qwen2moe`   | Qwen1.5-MoE, Qwen2-57B-A14B       | QKV bias                  | MoE + gated shared expert |
//! | `qwen2vl`    | Qwen2-VL, Qwen2.5-VL (text)       | QKV bias, M-RoPE          | dense |
//! | `qwen3`      | Qwen3 dense, Bonsai (Q1_0 / Q2_0) | Q/K norm                  | dense |
//! | `qwen3moe`   | Qwen3-30B-A3B, Qwen3-Coder        | Q/K norm                  | MoE |
//! | `qwen3vl`    | Qwen3-VL (text)                   | Q/K norm, IM-RoPE         | dense |
//! | `qwen3vlmoe` | Qwen3-VL-MoE (text)               | Q/K norm, IM-RoPE         | MoE |
//! | `qwen3next`  | Qwen3-Next-80B-A3B                | gated / Gated DeltaNet    | MoE + gated shared expert |
//! | `qwen35`     | Qwen3.5 dense                     | gated / Gated DeltaNet, IM-RoPE | dense |
//! | `qwen35moe`  | Qwen3.5-MoE                       | gated / Gated DeltaNet, IM-RoPE | MoE + gated shared expert |
//! | `qwen4exp`   | Qwen3.8-Flash-Next                | as `qwen35moe` + QSA block-sparse attention | MoE + gated shared expert |
//!
//! Tensors in formats candle cannot name — the 1-bit Q1_0 and 2-bit Q2_0 that
//! Bonsai models ship in — load through the raw GGUF header (see [`TensorSource`]).  The
//! pieces that vary are all optional parts of one decoder layer:
//!
//! * **Attention.**  GQA over a fused (`attn_qkv`) or split Q/K/V projection
//!   with optional biases, optional per-head Q/K RMSNorm, and — for the
//!   Qwen3-Next generation — a sigmoid output gate carried in a doubled Q
//!   projection.  RoPE is NEOX-paired over the leading `rope.dimension_count`
//!   dims; the VL models' multi-section RoPE reduces, for text positions
//!   `[p, p, p, 0]`, to that same rotation with the "extra"-section
//!   frequencies frozen (see [`crate::attention::mrope_text_mask`]).
//!
//! * **Gated DeltaNet** (Qwen3-Next / Qwen3.5 linear-attention layers).  A
//!   causal depthwise conv over the fused Q/K/V stream, L2-normalised Q/K,
//!   and a per-head `d_k × d_v` state updated by the gated delta rule; the
//!   output is RMS-normalised, gated by `silu(z)` and projected back.  The
//!   state is recurrent: rewinding requires a checkpoint or replaying the
//!   accepted prefix of a verification pass. CUDA keeps the matrices and
//!   verification inputs on the device.
//!
//! * **FFN.**  Dense SwiGLU, or a fine-grained softmax-routed MoE with
//!   optional top-k normalisation / scaling and an optional shared expert
//!   whose output is scaled by `sigmoid(x · ffn_gate_inp_shexp)`.  Experts
//!   stay **quantized**: the 3-D expert tensor is sliced into per-expert
//!   [`QMatMul`]s straight from its quantized bytes (borrowed in place from
//!   the mmap when possible), so the model keeps its on-disk footprint
//!   instead of exploding to f32 in RAM.
//!
//! `qwen4exp` further replaces every layer norm with hyper-connections over
//! parallel residual streams and adds n-gram hash embeddings (PLE) on one
//! layer; those pieces live in [`qwen4exp`].
//!
//! The math follows llama.cpp's `src/models/qwen*.cpp` graphs on the same
//! GGUF tensors.  Activations run in f32 for CPU accuracy, mirroring the
//! other Joshua quantized loaders (`glm4`, `deepseek2`).
//!
//! LoRA adapters ([`crate::lora`]) add their deltas to the attention
//! projections and the dense or shared-expert FFN, after the quantized
//! matmul and before the bias; without an adapter every op is the base
//! model's.

use std::io::{Read, Seek};
use std::sync::Arc;

use candle_core::quantized::{gguf_file, QMatMul, QTensor};
use crate::paged_weights::{PagedWeight, WeightCache};
use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::ops::{sigmoid, silu};
use candle_transformers::quantized_nn::RmsNorm;

use crate::attention::{KvCache, Rope, RopeStyle};
use crate::lora::{LayerLora, Proj, SlotDelta};
use crate::moe::Gating;

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
mod cuda_graph;

thread_local! {
    static CUDA_GRAPH_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether CUDA graph capture/replay is requested on the current thread: a
/// scoped override via [`with_cuda_graph`] takes precedence over
/// `JOSHUA_CUDA_GRAPH` (which defaults to enabled unless `"0"`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn cuda_graph_requested() -> bool {
    CUDA_GRAPH_OVERRIDE.with(|c| c.get()).unwrap_or_else(|| {
        !matches!(std::env::var("JOSHUA_CUDA_GRAPH").as_deref(), Ok("0"))
    })
}

/// Run `f` with CUDA graph capture/replay forced to `enabled` on the current
/// thread, restoring the previous override on return or unwind.
pub fn with_cuda_graph<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CUDA_GRAPH_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CUDA_GRAPH_OVERRIDE.with(|c| c.replace(Some(enabled))));
    f()
}
#[cfg(feature = "vulkan")]
mod vulkan;
#[cfg(feature = "cuda")]
mod delta_cuda;
#[cfg(feature = "cuda")]
mod hc_cuda;
mod metal;
/// Whether the fused CUDA hyper-connection kernels can take this tensor.
#[cfg(feature = "cuda")]
fn hc_cuda_ready(t: &Tensor) -> bool {
    t.device().is_cuda() && t.dtype() == DType::F32 && t.is_contiguous()
}
#[cfg(feature = "cuda")]
fn weight_is_cuda(w: &Weight) -> bool {
    match w {
        Weight::Candle(QMatMul::QTensor(q)) => q.device().is_cuda(),
        Weight::Candle(QMatMul::Tensor(t) | QMatMul::TensorF16(t)) => t.device().is_cuda(),
        _ => false,
    }
}
mod qwen4exp;
use qwen4exp::{HyperMix, Ple, PleConfig, Qsa, QsaCache, QsaConfig};
use crate::gguf_meta::Meta;
use crate::gguf_ext::GgufHeader;
use crate::tensor_source::TensorSource;
use crate::token_embedding::TokenEmbedding;
use crate::zero_copy_metal::{ZcContext, ZcWeight};

// ─── Opt-in phase profiler (JOSHUA_PROFILE=1) ────────────────────────────────
//
// Diagnostic for the CPU decode path: accumulates nanoseconds per phase
// across forward passes and prints per-step averages every 16 steps on the
// calling thread.  Off by default; zero cost when disabled.
mod prof {
    use std::cell::Cell;
    use std::sync::OnceLock;
    use std::time::Instant;

    pub fn enabled() -> bool {
        static E: OnceLock<bool> = OnceLock::new();
        *E.get_or_init(|| {
            std::env::var("JOSHUA_PROFILE").map(|v| !v.is_empty()).unwrap_or(false)
        })
    }

    /// Steps averaged per report line.
    const EVERY: u64 = 16;

    /// What a timer covers. The first group splits a step; the rest lie
    /// inside one of them and are printed in parentheses after it.
    #[derive(Clone, Copy)]
    #[repr(usize)]
    pub enum Slot {
        Att,
        Moe,
        Head,
        /// Hyper-connection mixers around both sub-blocks.
        Mix,
        Ple,
        // Inside `Att`.
        Project,
        Conv,
        Rule,
        Gate,
        Qsa,
        // Inside `Moe`.
        Route,
        /// The routed experts, plus the shared expert when it runs with them.
        Experts,
        /// The shared expert when it runs on its own.
        Shared,
    }
    const SLOTS: usize = Slot::Shared as usize + 1;

    thread_local! {
        static NANOS: [Cell<u128>; SLOTS] = const { [const { Cell::new(0) }; SLOTS] };
        static STEPS: Cell<u64> = const { Cell::new(0) };
    }

    pub struct Phase(Option<(Instant, Slot)>);

    impl Phase {
        pub fn start(slot: Slot) -> Self {
            Self(if enabled() { Some((Instant::now(), slot)) } else { None })
        }
    }

    impl Drop for Phase {
        fn drop(&mut self) {
            if let Some((t0, slot)) = self.0.take() {
                let ns = t0.elapsed().as_nanos();
                NANOS.with(|n| n[slot as usize].set(n[slot as usize].get() + ns));
            }
        }
    }

    /// Report averages over the steps accumulated so far and reset.
    pub fn report() {
        if !enabled() {
            return;
        }
        let n = STEPS.with(|s| {
            s.set(s.get() + 1);
            s.get()
        });
        if n % EVERY != 0 {
            return;
        }
        let ms = |slot: Slot| {
            NANOS.with(|n| n[slot as usize].replace(0)) as f64 / (EVERY as f64 * 1e6)
        };
        eprintln!(
            "[profile] avg ms/step over last {EVERY}: attention {:.2} (delta project {:.2}, \
             conv {:.2}, rule {:.2}, gate+out {:.2}, qsa {:.2}), moe {:.2} (route {:.2}, \
             experts {:.2}, shared {:.2}), mixers {:.2}, ple {:.2}, lm_head {:.2}",
            ms(Slot::Att),
            ms(Slot::Project),
            ms(Slot::Conv),
            ms(Slot::Rule),
            ms(Slot::Gate),
            ms(Slot::Qsa),
            ms(Slot::Moe),
            ms(Slot::Route),
            ms(Slot::Experts),
            ms(Slot::Shared),
            ms(Slot::Mix),
            ms(Slot::Ple),
            ms(Slot::Head),
        );
    }
}

// ─── Configuration ───────────────────────────────────────────────────────────

/// Every `general.architecture` this loader serves.
pub const ARCHES: &[&str] = &[
    "llama",
    "phi3",
    "qwen",
    "qwen2",
    "qwen2moe",
    "qwen2vl",
    "qwen3",
    "qwen3moe",
    "qwen3vl",
    "qwen3vlmoe",
    "qwen3next",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "chatglm",
    "glm4",
    "glm4moe",
];

/// How a Gated DeltaNet layer's value heads share the (fewer) key heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyHeadShare {
    /// Value head `h` reads key head `h / (n_v / n_k)` — Qwen3-Next, whose
    /// GGUF keeps HF's grouped head order (llama.cpp repeat-interleaves).
    Grouped,
    /// Value head `h` reads key head `h % n_k` — Qwen3.5, whose converter
    /// reorders V heads into ggml's tiled broadcast order.
    Tiled,
}

/// Gated DeltaNet (`ssm.*`) dimensions.
#[derive(Debug, Clone)]
struct SsmConfig {
    d_conv: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    share: KeyHeadShare,
}

impl SsmConfig {
    fn key_dim(&self) -> usize {
        self.n_k_heads * self.head_k_dim
    }
    fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_v_dim
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// The key head value head `h` reads.
    fn key_head(&self, h: usize) -> usize {
        match self.share {
            KeyHeadShare::Grouped => h / (self.n_v_heads / self.n_k_heads),
            KeyHeadShare::Tiled => h % self.n_k_heads,
        }
    }
}

struct Config {
    arch: &'static str,
    n_layer: usize,
    /// NextN / MTP blocks appended after the trunk.
    n_nextn: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rms_eps: f64,
    // RoPE.
    n_rot: usize,
    /// Pairing of the rotated dims: NEOX for the Qwens and GLM-4-MoE,
    /// adjacent pairs (llama.cpp `NORM`) for ChatGLM and GLM-4.
    rope_style: RopeStyle,
    rope_theta: f32,
    /// Linear RoPE scaling (`1 / rope.scaling.factor` for `"linear"`), else 1.
    rope_freq_scale: f32,
    /// Multi-section RoPE `(sections, interleaved)` for the VL / Qwen3.5
    /// models (see [`crate::attention::mrope_text_mask`]).
    mrope: Option<([usize; 4], bool)>,
    context_length: usize,
    attn_scale: f64,
    /// Doubled Q projection carrying a sigmoid output gate (Qwen3-Next+).
    gated_attn: bool,
    /// Per layer: Gated DeltaNet (true) or attention (false).
    recurrent: Vec<bool>,
    ssm: Option<SsmConfig>,
    /// DeltaNet output gate `sigmoid(z)` (qwen4exp) instead of `silu(z)`.
    delta_sigmoid_gate: bool,
    /// Hyper-connection stream count (qwen4exp); `None` = pre-norm layers.
    hyper: Option<usize>,
    qsa: Option<QsaConfig>,
    ple: Option<PleConfig>,
    // MoE (`n_expert == 0` → dense FFN).
    n_expert: usize,
    n_expert_used: usize,
    /// Leading layers with a dense FFN before the MoE ones (GLM-4-MoE).
    leading_dense: usize,
    gating: Gating,
    expert_weights_norm: bool,
    expert_weights_scale: f64,
}

impl Config {
    fn from_metadata(md: &std::collections::HashMap<String, gguf_file::Value>, arch: &str) -> Result<Self> {
        let Some(&arch) = ARCHES.iter().find(|&&a| a == arch) else {
            candle_core::bail!("qwen loader: unsupported architecture `{arch}`");
        };
        let m = Meta::new(md, arch);
        let n_head = m.u32("attention.head_count")? as usize;
        let n_kv_head = m.u32_or("attention.head_count_kv", n_head as u32) as usize;
        // `block_count` includes any appended NextN / MTP blocks (GLM-4.5+,
        // GLM-OCR); those are draft heads, not part of the trunk.
        let block_count = m.u32("block_count")?;
        let Some(n_layer) = block_count.checked_sub(m.u32_or("nextn_predict_layers", 0)) else {
            candle_core::bail!("{arch}: nextn_predict_layers exceeds block_count {block_count}");
        };
        let n_layer = n_layer as usize;
        let n_nextn = (block_count as usize) - n_layer;
        let n_embd = m.u32("embedding_length")? as usize;
        let context_length = m.u32_or("context_length", 4096) as usize;
        let rms_eps = m.f32("attention.layer_norm_rms_epsilon")? as f64;
        if n_head == 0 {
            candle_core::bail!("{arch}: attention.head_count must be positive");
        }

        // Qwen3-Coder decouples head_dim from the embedding width (2048/32 = 64
        // would be wrong; the real value is 128), so `attention.key_length`
        // must win when present.  For `llama` without `key_length`, match
        // stock `quantized_llama`'s precedence (`rope.dimension_count`, then
        // `n_embd/n_head`).
        let head_dim = match m.u32("attention.key_length").ok() {
            Some(d) => d as usize,
            None if arch == "llama" => {
                m.u32_or("rope.dimension_count", (n_embd / n_head) as u32) as usize
            }
            None => n_embd / n_head,
        };
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            candle_core::bail!("{arch}: invalid head_dim {head_dim} (must be a positive even number)");
        }
        if n_kv_head == 0 || !n_head.is_multiple_of(n_kv_head) {
            candle_core::bail!(
                "{arch}: head_count {n_head} must be a multiple of head_count_kv {n_kv_head}"
            );
        }
        // Partial rotary (Qwen3-Next / Qwen3.5 rotate a quarter of each head).
        let n_rot = m.u32_or("rope.dimension_count", head_dim as u32) as usize;
        if n_rot == 0 || !n_rot.is_multiple_of(2) || n_rot > head_dim {
            candle_core::bail!("{arch}: invalid rope.dimension_count {n_rot} for head_dim {head_dim}");
        }

        let rope_theta = m.f32_or("rope.freq_base", 10_000.0);
        let rope_freq_scale = match m.string("rope.scaling.type").as_deref() {
            Some("linear") => {
                let factor = m.f32_or("rope.scaling.factor", 1.0);
                if factor > 0.0 { 1.0 / factor } else { 1.0 }
            }
            _ => 1.0,
        };
        let sections = {
            let s = m.array_u32("rope.dimension_sections", 4);
            [s[0], s[1], s[2], s[3]]
        };
        let glm = matches!(arch, "chatglm" | "glm4" | "glm4moe");
        let interleaved_mrope = match arch {
            "qwen2vl" => Some(false),
            "qwen3vl" | "qwen3vlmoe" | "qwen35" | "qwen35moe" | "qwen4exp" => Some(true),
            // The GLM-4.xV conversions (llama.cpp `use_mrope`).
            "glm4" | "glm4moe" if sections[0] > 0 && sections[1] > 0 => Some(false),
            _ => None,
        };
        let mrope = interleaved_mrope.map(|interleaved| {
            // Qwen3.5's converter default when a checkpoint omits the field.
            let s = if sections == [0; 4] && matches!(arch, "qwen35" | "qwen35moe" | "qwen4exp") {
                [11, 11, 10, 0]
            } else {
                sections
            };
            (s, interleaved)
        });
        let rope_style = match arch {
            "llama" => RopeStyle::Interleaved,
            "chatglm" | "glm4" if mrope.is_none() => RopeStyle::Interleaved,
            _ => RopeStyle::Neox,
        };
        let attn_scale = match m.f32_or("attention.scale", 0.0) {
            s if s != 0.0 => s as f64,
            _ => 1.0 / (head_dim as f64).sqrt(),
        };

        let hybrid = matches!(arch, "qwen3next" | "qwen35" | "qwen35moe" | "qwen4exp");
        let (recurrent, ssm) = if hybrid {
            let recurrent = match m.array_bool("attention.recurrent_layers", n_layer) {
                Some(r) => r,
                None => {
                    let interval = m.u32_or("full_attention_interval", 4).max(1) as usize;
                    (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
                }
            };
            let n_v_heads = m.u32("ssm.time_step_rank")? as usize;
            let n_k_heads = m.u32("ssm.group_count")? as usize;
            let d_inner = m.u32("ssm.inner_size")? as usize;
            if n_k_heads == 0 || n_v_heads == 0 || !n_v_heads.is_multiple_of(n_k_heads) {
                candle_core::bail!(
                    "{arch}: ssm.time_step_rank {n_v_heads} must be a positive multiple of ssm.group_count {n_k_heads}"
                );
            }
            let ssm = SsmConfig {
                d_conv: m.u32("ssm.conv_kernel")? as usize,
                n_k_heads,
                n_v_heads,
                head_k_dim: m.u32("ssm.state_size")? as usize,
                head_v_dim: d_inner / n_v_heads,
                share: if arch == "qwen3next" { KeyHeadShare::Grouped } else { KeyHeadShare::Tiled },
            };
            if ssm.d_conv == 0 || ssm.head_k_dim != ssm.head_v_dim {
                candle_core::bail!(
                    "{arch}: Gated DeltaNet needs a positive conv kernel and equal key/value head dims \
                     (got {} / {})",
                    ssm.head_k_dim,
                    ssm.head_v_dim
                );
            }
            (recurrent, Some(ssm))
        } else {
            (vec![false; n_layer], None)
        };

        let raw_expert = m.u32_or("expert_count", 0) as usize;
        // Match stock `quantized_llama`: `llama` treats `expert_count == 1` as
        // a dense MLP; native Qwen MoE checkpoints can still have 1 expert.
        let n_expert = if arch == "llama" && raw_expert == 1 { 0 } else { raw_expert };
        let n_expert_used = m.u32_or("expert_used_count", 0) as usize;
        if n_expert > 0 && (n_expert_used == 0 || n_expert_used > n_expert) {
            candle_core::bail!(
                "{arch}: expert_used_count {n_expert_used} must be in 1..=expert_count {n_expert}"
            );
        }
        // llama.cpp normalises the top-k routing weights for every Qwen MoE
        // except Qwen1.5/Qwen2-MoE (`norm_topk_prob = false`); GLM-4-MoE
        // says so explicitly.
        let expert_weights_norm = if glm {
            m.bool_or("expert_weights_norm", false)
        } else {
            m.bool_or("attention.norm_topk_prob", arch != "qwen2moe")
        };
        let expert_weights_scale = m.f32_or("expert_weights_scale", 0.0) as f64;
        let gating = Gating::from_meta(&m, if glm { Gating::Sigmoid } else { Gating::Softmax });

        let qwen4 = arch == "qwen4exp";
        let hyper = if qwen4 {
            let hc = m.u32("hyper_connection.count")? as usize;
            if hc <= 1 {
                candle_core::bail!("{arch}: hyper_connection.count must be greater than one, got {hc}");
            }
            Some(hc)
        } else {
            None
        };
        let qsa = if qwen4 { QsaConfig::from_meta(&m, block_count as usize)? } else { None };
        let ple = if qwen4 { PleConfig::from_meta(&m, n_layer)? } else { None };
        if let Some(p) = &ple {
            if !recurrent[p.layer] {
                candle_core::bail!("{arch}: PLE layer {} is not a linear-attention layer", p.layer);
            }
        }

        Ok(Self {
            arch,
            n_layer,
            n_nextn,
            n_head,
            n_kv_head,
            head_dim,
            rms_eps,
            n_rot,
            rope_style,
            rope_theta,
            rope_freq_scale,
            mrope,
            context_length,
            attn_scale,
            gated_attn: hybrid,
            recurrent,
            ssm,
            delta_sigmoid_gate: qwen4,
            hyper,
            qsa,
            ple,
            n_expert,
            n_expert_used,
            leading_dense: m.u32_or("leading_dense_block_count", 0) as usize,
            gating,
            expert_weights_norm,
            expert_weights_scale,
        })
    }

    /// RoPE over the leading `n_rot` dims, with the M-RoPE text mask applied
    /// for the multi-section models.
    fn rope(&self, dev: &Device) -> Result<Rope> {
        let mut inv_freq: Vec<f32> = crate::attention::inv_freq(self.n_rot, self.rope_theta)
            .into_iter()
            .map(|f| f * self.rope_freq_scale)
            .collect();
        if let Some((sections, interleaved)) = self.mrope {
            crate::attention::mrope_text_mask(&mut inv_freq, sections, interleaved);
        }
        Rope::from_inv_freq(inv_freq, self.context_length, 1.0, self.rope_style, dev)
    }
}

// ─── Quantized GGUF reader (with optional mmap borrowing) ───────────────────

/// Small GGUF reader over the (possibly memory-mapped) file.
struct Reader<R: Read + Seek> {
    /// The tensors themselves (raw-header formats, mmap borrow, or copy),
    /// with the dense `device` and the architecture name.
    src: TensorSource<R>,
    /// Device the routed-expert tensors are built on.  Same as `device` for
    /// a CPU model or when the experts are uploaded; the CPU when the model
    /// runs on an accelerator that cannot hold the expert pool (see
    /// [`crate::placement::ExpertPlacement`]) — each expert is then borrowed
    /// from the mapping and [`Moe::dispatch`] hops the activations across.
    expert_device: Device,
    /// When present, quantized weights are bound straight into the mapping
    /// via a no-copy Metal buffer (see [`crate::zero_copy_metal`]) instead of
    /// being uploaded.  `None` on CPU, without a mapping, or when the
    /// no-copy buffer could not be created (the loader then copies).
    zc: Option<Arc<ZcContext>>,
    /// Per-extra-shard zero-copy Metal contexts (aligned with `src.extra`;
    /// `None` for override/PLE shards, which stay CPU-mmap'd).
    zc_extra: Vec<Option<Arc<ZcContext>>>,
    /// Opt-in bounded GPU weight cache (see `JOSHUA_GPU_WEIGHT_CACHE`).  When
    /// present, quantized experts are kept compressed in the mmap and uploaded
    /// to the device on demand instead of being copied up front.
    gpu_cache: Option<Arc<WeightCache>>,
}

impl<R: Read + Seek> std::ops::Deref for Reader<R> {
    type Target = TensorSource<R>;
    fn deref(&self) -> &TensorSource<R> {
        &self.src
    }
}

impl<R: Read + Seek> std::ops::DerefMut for Reader<R> {
    fn deref_mut(&mut self) -> &mut TensorSource<R> {
        &mut self.src
    }
}

impl<R: Read + Seek> Reader<R> {
    fn zc_for(&self, name: &str) -> (Option<&Arc<ZcContext>>, &gguf_file::Content) {
        if let Some(idx) = self.src.extra_shard_index(name) {
            (
                self.zc_extra.get(idx).and_then(|z| z.as_ref()),
                &self.src.extra[idx].ct,
            )
        } else {
            (self.zc.as_ref(), &self.src.ct)
        }
    }

    fn qmatmul(&mut self, name: &str) -> Result<Weight> {
        let (zc, ct) = self.zc_for(name);
        if let Some(zc) = zc {
            if let Some(w) = zc.weight(ct, name)? {
                return Ok(Weight::Zc(Arc::new(w)));
            }
        }
        Ok(Weight::Candle(self.src.qmatmul(name)?))
    }
    fn qmatmul_opt(&mut self, name: &str) -> Option<Weight> {
        if self.has(name) {
            self.qmatmul(name).ok()
        } else {
            None
        }
    }
}

// ─── Weight carrier (candle upload vs zero-copy mmap binding) ───────────────

/// A quantized linear weight in one of two homes:
///
/// * [`Weight::Candle`] — candle's own `QMatMul` (copied onto the device).
///   Used on CPU, without a mapping, and for the tensors the zero-copy path
///   does not serve.
/// * [`Weight::Zc`] — a [`ZcWeight`] bound at its file offset inside a
///   no-copy Metal buffer.  The GPU reads the mapped pages directly; nothing
///   is copied or uploaded.
#[derive(Clone)]
enum Weight {
    Candle(QMatMul),
    Zc(Arc<ZcWeight>),
    /// Quantized weights kept compressed in mmap and uploaded to the device on
    /// demand through a bounded [`WeightCache`] (opt-in; see
    /// `JOSHUA_GPU_WEIGHT_CACHE`).  Each expert owns one [`PagedWeight`].
    Paged(Arc<PagedWeight>),
}

impl Weight {
    /// Re-upload this weight's quantized blocks onto `device`.
    ///
    /// Only `Weight::Candle` over a `QMatMul::QTensor` is re-uploadable
    /// (copies its raw blocks via `QStorage::from_data`, which is
    /// backend-generic — CPU, Vulkan, Metal, OpenCL, CUDA).  Other variants
    /// (plain `Tensor`, zero-copy Metal, paged) return `None`: they have no
    /// standalone quantized form to re-upload here.  This is what lets the
    /// #62 device-expert cache hold hot experts on a *non-CPU* backend.
    fn to_uploadable(&self, device: &Device) -> Option<Weight> {
        match self {
            Weight::Candle(q) => crate::moe::upload_qmatmul(q, device).map(Weight::Candle),
            _ => None,
        }
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Weight::Candle(q) => {
                // Joshua's SIMD path first: fused dequant+dot kernels (the
                // dtypes listed at `quant_matmul::try_simd_kquant`) or
                // dequant-row + SIMD dot (other k-quants), parallelised
                // across rows — instead of candle's scalar single-threaded
                // kernel.  Anything without a fast path here falls through
                // to candle unchanged.
                if let QMatMul::QTensor(qt) = q {
                    if let Some(res) = crate::quant_matmul::try_fast_cpu_qmatmul(qt, xs) {
                        return res;
                    }
                }
                q.forward(xs)
            }
            Weight::Zc(z) => z.forward(xs),
            Weight::Paged(p) => p.forward(xs),
        }
    }

    /// [`Self::forward`] plus a LoRA delta, added after the quantized matmul
    /// (llama.cpp's `build_lora_mm`).  Without one, exactly the base ops.
    fn forward_lora(&self, xs: &Tensor, lora: Option<&SlotDelta>) -> Result<Tensor> {
        let y = self.forward(xs)?;
        match lora {
            Some(d) => d.apply(xs, y),
            None => Ok(y),
        }
    }

    /// `[out, in]` of a dense 2-D weight (a LoRA slot's dims); `None` for a
    /// paged expert.
    fn dims(&self) -> Option<(usize, usize)> {
        match self {
            Weight::Candle(QMatMul::QTensor(q)) => q.shape().dims2().ok(),
            Weight::Candle(QMatMul::Tensor(t) | QMatMul::TensorF16(t)) => t.dims2().ok(),
            Weight::Zc(z) => {
                let [o, i] = z.dims();
                Some((o, i))
            }
            Weight::Paged(_) => None,
        }
    }
}

// ─── Linear helpers ─────────────────────────────────────────────────────────

/// A quantized projection plus an optional f32 bias.
struct Linear {
    w: Weight,
    b: Option<Tensor>,
}

impl Linear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_lora(xs, None)
    }

    /// `W·x`, then the LoRA delta when there is one, then the bias —
    /// llama.cpp's order.
    fn forward_lora(&self, xs: &Tensor, lora: Option<&SlotDelta>) -> Result<Tensor> {
        let y = self.w.forward_lora(xs, lora)?;
        match &self.b {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

/// The Q/K/V input projection: one fused `attn_qkv` matmul (Qwen1, the
/// Qwen3-Next generation) or three separate ones.  Outputs are
/// `[b, seq, dim]` each.
enum Qkv {
    Fused { qkv: Linear, q_dim: usize, k_dim: usize, v_dim: usize },
    Split { q: Linear, k: Linear, v: Linear },
}

/// Run `N` sibling quantized projections (`Q/K/V` or `gate/up`) on a shared
/// normed activation while quantizing `xs` once on CUDA:
/// - Batch 1..=8 (`fast_mmvq`): quantizes to `Q8_1` once and dispatches fused
///   2-/3-output sibling kernels when dtypes match (with clean per-weight
///   fallback when dtypes differ).
/// - Batch > 8 (`fast_mmq`): quantizes to `Q8_1_mmq` once per distinct
///   `DsLayout` (casting non-F32 input to F32 once when layouts are mixed).
///
/// Returns `Ok(None)` when ineligible so callers fall back to per-weight `forward`.
#[cfg(feature = "cuda")]
fn try_shared_mmvq<const N: usize>(
    xs: &Tensor,
    weights: [&Weight; N],
) -> Result<Option<[Tensor; N]>> {
    let mut qms = [None::<&QMatMul>; N];
    for (i, w) in weights.iter().enumerate() {
        let Weight::Candle(qm) = w else {
            return Ok(None);
        };
        qms[i] = Some(qm);
    }
    let qms = qms.map(|w| w.expect("populated above"));
    crate::cuda_fusions::shared_mmvq_qmatmuls(xs, qms)
}

/// Dispatch fused SwiGLU across enabled GPU backends, honoring
/// `activation_trace::enabled()` so layer tracing sees the intermediate `silu`.
fn fused_swiglu(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    if crate::activation_trace::enabled() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    if gate.device().is_cuda() {
        return crate::cuda_fusions::swiglu(gate, up);
    }
    #[cfg(feature = "metal")]
    if gate.device().is_metal() {
        return metal::swiglu(gate, up);
    }
    #[cfg(feature = "vulkan")]
    if gate.device().is_vulkan() {
        return vulkan::swiglu(gate, up);
    }
    let _ = (gate, up);
    Ok(None)
}

/// Dispatch fused `residual_add + rms_norm` across CPU and enabled GPU
/// backends, honoring `activation_trace::enabled()`.
fn fused_residual_add_rms_norm(
    xs: &Tensor,
    h: &Tensor,
    norm: &RmsNorm,
) -> Result<Option<(Tensor, Tensor)>> {
    if crate::activation_trace::enabled() {
        return Ok(None);
    }
    if xs.device().is_cpu()
        && h.device().is_cpu()
        && xs.dtype() == DType::F32
        && h.dtype() == DType::F32
        && norm.weight().dtype() == DType::F32
        && xs.is_contiguous()
        && h.is_contiguous()
        && norm.weight().is_contiguous()
        && xs.dims() == h.dims()
    {
        let rank = xs.rank();
        if rank >= 2 {
            let d = xs.dim(rank - 1)?;
            let total = xs.elem_count();
            if d > 0 && total == (total / d) * d && norm.weight().dims1().ok() == Some(d) {
                let rows = total / d;
                let (sum, nm) = {
                    let (xs_s, xs_l) = xs.storage_and_layout();
                    let (h_s, h_l) = h.storage_and_layout();
                    let (w_s, w_l) = norm.weight().storage_and_layout();
                    match (&*xs_s, &*h_s, &*w_s) {
                        (
                            candle_core::Storage::Cpu(candle_core::CpuStorage::F32(x)),
                            candle_core::Storage::Cpu(candle_core::CpuStorage::F32(hv)),
                            candle_core::Storage::Cpu(candle_core::CpuStorage::F32(w)),
                        ) => {
                            let xo = xs_l.start_offset();
                            let ho = h_l.start_offset();
                            let wo = w_l.start_offset();
                            Some(crate::simd::residual_add_rms_norm_rows_f32(
                                &x[xo..xo + total],
                                &hv[ho..ho + total],
                                &w[wo..wo + d],
                                norm.eps() as f32,
                                rows,
                                d,
                            ))
                        }
                        _ => None,
                    }
                }
                .unzip();
                if let (Some(sum), Some(nm)) = (sum, nm) {
                    return Ok(Some((
                        Tensor::from_vec(sum, xs.shape(), xs.device())?,
                        Tensor::from_vec(nm, xs.shape(), xs.device())?,
                    )));
                }
            }
        }
    }
    #[cfg(feature = "cuda")]
    if xs.device().is_cuda() {
        return crate::cuda_fusions::residual_add_rms_norm(xs, h, norm);
    }
    #[cfg(feature = "metal")]
    if xs.device().is_metal() {
        return metal::residual_add_rms_norm(xs, h, norm);
    }
    #[cfg(feature = "vulkan")]
    if xs.device().is_vulkan() {
        return vulkan::residual_add_rms_norm(xs, h, norm);
    }
    let _ = (xs, h, norm);
    Ok(None)
}

/// Apply `norm` using Joshua's SIMD CPU kernel (inline for decode, barrier pool
/// for large prefill) when inputs are contiguous CPU F32, falling back to
/// `norm.forward(xs)` otherwise.
fn cpu_rms_norm(norm: &RmsNorm, xs: &Tensor) -> Result<Tensor> {
    if !crate::activation_trace::enabled()
        && xs.device().is_cpu()
        && xs.dtype() == DType::F32
        && norm.weight().dtype() == DType::F32
        && xs.is_contiguous()
        && norm.weight().is_contiguous()
        && xs.rank() >= 1
    {
        let d = xs.dim(xs.rank() - 1)?;
        let total = xs.elem_count();
        if d > 0 && norm.weight().dims1().ok() == Some(d) {
            let rows = total / d;
            let out = {
                let (xs_s, xs_l) = xs.storage_and_layout();
                let (w_s, w_l) = norm.weight().storage_and_layout();
                match (&*xs_s, &*w_s) {
                    (
                        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(x)),
                        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(w)),
                    ) => {
                        let xo = xs_l.start_offset();
                        let wo = w_l.start_offset();
                        Some(crate::simd::rms_norm_rows_f32(
                            &x[xo..xo + total],
                            &w[wo..wo + d],
                            norm.eps() as f32,
                            rows,
                            d,
                        ))
                    }
                    _ => None,
                }
            };
            if let Some(out) = out {
                return Tensor::from_vec(out, xs.shape(), xs.device());
            }
        }
    }
    norm.forward(xs)
}

impl Qkv {
    fn load<R: Read + Seek>(
        rd: &mut Reader<R>,
        p: &str,
        q_dim: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Result<Self> {
        if rd.has(&format!("{p}.attn_qkv.weight")) {
            let w = rd.qmatmul(&format!("{p}.attn_qkv.weight"))?;
            // A fused weight may still ship separate Q/K/V biases (llama.cpp
            // `create_tensor_qkv`); concatenate them into one.
            let b = match rd.f32_opt(&format!("{p}.attn_qkv.bias"))? {
                Some(b) => Some(b),
                None => {
                    let parts = [
                        rd.f32_opt(&format!("{p}.attn_q.bias"))?,
                        rd.f32_opt(&format!("{p}.attn_k.bias"))?,
                        rd.f32_opt(&format!("{p}.attn_v.bias"))?,
                    ];
                    match parts {
                        [Some(q), Some(k), Some(v)] => Some(Tensor::cat(&[q, k, v], 0)?),
                        _ => None,
                    }
                }
            };
            return Ok(Self::Fused { qkv: Linear { w, b }, q_dim, k_dim, v_dim });
        }
        let mut lin = |name: &str| -> Result<Linear> {
            Ok(Linear {
                w: rd.qmatmul(&format!("{p}.{name}.weight"))?,
                b: rd.f32_opt(&format!("{p}.{name}.bias"))?,
            })
        };
        Ok(Self::Split { q: lin("attn_q")?, k: lin("attn_k")?, v: lin("attn_v")? })
    }

    fn forward(&self, xs: &Tensor, lora: Option<&LayerLora>) -> Result<(Tensor, Tensor, Tensor)> {
        let d = |p| crate::lora::slot(lora, p);
        match self {
            Self::Fused { qkv, q_dim, k_dim, v_dim } => {
                // A fused adapter's B rows are `[q ‖ k ‖ v]` like the weight's.
                let y = qkv.forward_lora(xs, d(Proj::AttnQkv))?;
                Ok((
                    y.narrow(D::Minus1, 0, *q_dim)?,
                    y.narrow(D::Minus1, *q_dim, *k_dim)?,
                    y.narrow(D::Minus1, q_dim + k_dim, *v_dim)?,
                ))
            }
            Self::Split { q, k, v } => {
                #[cfg(feature = "cuda")]
                if let Some([qy, ky, vy]) = try_shared_mmvq(xs, [&q.w, &k.w, &v.w])? {
                    let finish = |lin: &Linear, y: Tensor, p: Proj| -> Result<Tensor> {
                        let y = match d(p) {
                            Some(delta) => delta.apply(xs, y)?,
                            None => y,
                        };
                        match &lin.b {
                            Some(b) => y.broadcast_add(b),
                            None => Ok(y),
                        }
                    };
                    return Ok((
                        finish(q, qy, Proj::AttnQ)?,
                        finish(k, ky, Proj::AttnK)?,
                        finish(v, vy, Proj::AttnV)?,
                    ));
                }
                Ok((
                    q.forward_lora(xs, d(Proj::AttnQ))?,
                    k.forward_lora(xs, d(Proj::AttnK))?,
                    v.forward_lora(xs, d(Proj::AttnV))?,
                ))
            }
        }
    }
}

/// Apply a `[head_dim]` RMSNorm to every head of a `[b, heads, seq, d]`
/// tensor independently.
fn per_head_norm(norm: &RmsNorm, x: &Tensor) -> Result<Tensor> {
    let (b, h, s, d) = x.dims4()?;
    cpu_rms_norm(norm, &x.flatten(0, 2)?)?.reshape((b, h, s, d))
}

// ─── Attention (GQA; optional biases, Q/K norm, output gate) ────────────────

struct Attention {
    qkv: Qkv,
    o: Linear,
    q_norm: Option<RmsNorm>, // [head_dim] per-head query norm
    k_norm: Option<RmsNorm>, // [head_dim] per-head key norm
    /// Q projection carries `[q ‖ gate]` per head; the attention output is
    /// scaled by `sigmoid(gate)` before `o` (Qwen3-Next / Qwen3.5).
    gated: bool,
    rope: Arc<Rope>,
    /// Block-sparse selection (qwen4exp QSA layers).
    qsa: Option<Qsa>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    scale: f64,
    /// Storage format of this layer's KV cache (`--kv-cache-type`).
    kv_type: crate::kv_compress::KvCacheType,
}

impl Attention {
    fn load<R: Read + Seek>(
        rd: &mut Reader<R>,
        layer: usize,
        p: &str,
        cfg: &Config,
        rope: Arc<Rope>,
    ) -> Result<Self> {
        let hd = cfg.head_dim;
        let qsa = match &cfg.qsa {
            Some(q) => Qsa::load(rd, q, layer, p, rope.clone(), cfg.rms_eps)?,
            None => None,
        };
        let q_dim = cfg.n_head * hd * if cfg.gated_attn { 2 } else { 1 };
        let kv_dim = cfg.n_kv_head * hd;
        Ok(Self {
            qkv: Qkv::load(rd, p, q_dim, kv_dim, kv_dim)?,
            o: Linear {
                w: rd.qmatmul(&format!("{p}.attn_output.weight"))?,
                b: rd.f32_opt(&format!("{p}.attn_output.bias"))?,
            },
            q_norm: rd.rms_norm_opt(&format!("{p}.attn_q_norm.weight"), cfg.rms_eps)?,
            k_norm: rd.rms_norm_opt(&format!("{p}.attn_k_norm.weight"), cfg.rms_eps)?,
            gated: cfg.gated_attn,
            rope,
            qsa,
            n_head: cfg.n_head,
            n_kv_head: cfg.n_kv_head,
            head_dim: hd,
            scale: cfg.attn_scale,
            kv_type: crate::kv_compress::kv_cache_type_for_load(),
        })
    }

    /// Non-`None` `mask` only selects causal masking (unless overridden by QSA).
    fn forward(
        &self,
        state: &mut LayerState,
        xs: &Tensor,
        mask: Option<&Tensor>,
        offset: usize,
        lora: Option<&LayerLora>,
    ) -> Result<Tensor> {
        let _p = prof::Phase::start(prof::Slot::Att);
        let (b, seq_len, _) = xs.dims3()?;
        let cached = state.kv.as_ref().map_or(0, |cache| cache.len());
        if cached < offset {
            candle_core::bail!(
                "Qwen attention cache has {cached} positions, before input offset {offset}"
            );
        }
        if cached > offset {
            tracing::warn!(
                cached_positions = cached,
                input_offset = offset,
                "truncating stale Qwen attention cache before prefill"
            );
            crate::attention::truncate_kv(&mut state.kv, offset);
        }
        let hd = self.head_dim;
        // QSA narrows each query to its selected cells (None: dense).
        let sparse = match &self.qsa {
            Some(q) => {
                let _p = prof::Phase::start(prof::Slot::Qsa);
                q.mask(&mut state.index, xs, offset)?
            }
            None => None,
        };
        let attn_mask = match (&sparse, mask) {
            (Some(s), _) => crate::attention::AttentionMask::Explicit(s),
            (None, Some(_)) => crate::attention::AttentionMask::Causal,
            (None, None) => crate::attention::AttentionMask::None,
        };
        let kv_cache = &mut state.kv;
        let (q, k, v) = self.qkv.forward(xs, lora)?;
        crate::activation_trace::record("qwen-q-proj", &q)?;
        crate::activation_trace::record("qwen-k-proj", &k)?;
        crate::activation_trace::record("qwen-v-proj", &v)?;

        if b == 1
            && seq_len == 1
            && matches!(
                attn_mask,
                crate::attention::AttentionMask::None | crate::attention::AttentionMask::Causal
            )
            && !crate::activation_trace::enabled()
        {
            let (gate, q_head_stride) = if self.gated {
                let g = q
                    .reshape((b, seq_len, self.n_head, 2 * hd))?
                    .narrow(3, hd, hd)?
                    .reshape((b, seq_len, self.n_head * hd))?;
                (Some(g), 2 * hd)
            } else {
                (None, hd)
            };
            let q_norm = self.q_norm.as_ref().map(|n| (n.weight(), n.eps() as f32));
            let k_norm = self.k_norm.as_ref().map(|n| (n.weight(), n.eps() as f32));
            if let Some(mut ctx) = crate::attention::cached_attention_decode_qk_fused(
                kv_cache,
                self.kv_type,
                &q,
                &k,
                &v,
                q_norm,
                k_norm,
                &self.rope,
                offset,
                self.n_head,
                self.n_kv_head,
                hd,
                q_head_stride,
                self.scale,
            )? {
                if let Some(gate) = gate {
                    ctx = (ctx * sigmoid(&gate)?)?;
                }
                let d = crate::lora::slot(lora, Proj::AttnOutput);
                return self.o.forward_lora(&ctx, d);
            }
        }

        let (q, gate) = if self.gated {
            let q = q.reshape((b, seq_len, self.n_head, 2 * hd))?;
            let gate = q.narrow(3, hd, hd)?.reshape((b, seq_len, self.n_head * hd))?;
            (q.narrow(3, 0, hd)?, Some(gate))
        } else {
            (q.reshape((b, seq_len, self.n_head, hd))?, None)
        };
        let heads = |x: Tensor| -> Result<Tensor> { x.transpose(1, 2)?.contiguous() };
        let mut q = heads(q)?;
        let mut k = heads(k.reshape((b, seq_len, self.n_kv_head, hd))?)?;
        let v = heads(v.reshape((b, seq_len, self.n_kv_head, hd))?)?;
        if let Some(n) = &self.q_norm {
            q = per_head_norm(n, &q)?;
        }
        if let Some(n) = &self.k_norm {
            k = per_head_norm(n, &k)?;
        }
        crate::activation_trace::record("qwen-q-norm", &q)?;
        crate::activation_trace::record("qwen-k-norm", &k)?;
        let q = self.rope.apply_leading(&q, offset)?;
        let k = self.rope.apply_leading(&k, offset)?;

        crate::activation_trace::record("qwen-q-rope", &q)?;
        crate::activation_trace::record("qwen-k-rope", &k)?;
        let mut ctx = crate::attention::cached_attention_with_mask(kv_cache, self.kv_type, &q, k, v, attn_mask, self.scale)?;
        crate::activation_trace::record("qwen-attn-ctx", &ctx)?;
        if let Some(gate) = gate {
            ctx = (ctx * sigmoid(&gate)?)?;
        }
        let d = crate::lora::slot(lora, Proj::AttnOutput);
        self.o.forward_lora(&ctx, d)
    }

    /// Batched single-token decode over `b` independent sessions (`xs`: `[b, 1, hidden]`)
    /// at ragged per-sequence positions `offsets`, updating each slot's KV cache
    /// in place. Runs `qkv` and `o` as batched `fast_mmvq` (`b <= 8`) so weights
    /// are read once across all `b` sequences.
    fn forward_batch(
        &self,
        states: &mut [&mut LayerState],
        xs: &Tensor,
        offsets: &[usize],
        lora: Option<&LayerLora>,
    ) -> Result<Tensor> {
        let _p = prof::Phase::start(prof::Slot::Att);
        let (b, seq_len, _) = xs.dims3()?;
        if seq_len != 1 || b != states.len() || b != offsets.len() {
            candle_core::bail!(
                "Qwen batched attention expects [b, 1, d] matching states/offsets (b={b}, seq_len={seq_len}, states={}, offsets={})",
                states.len(),
                offsets.len()
            );
        }
        if self.qsa.is_some() {
            candle_core::bail!("Qwen QSA sparse attention does not support batched decode");
        }
        // Validate every slot before mutating any slot's KV cache.
        for (state, &offset) in states.iter().zip(offsets) {
            let cached = state.kv.as_ref().map_or(0, |cache| cache.len());
            if cached < offset {
                candle_core::bail!(
                    "Qwen attention cache has {cached} positions, before input offset {offset}"
                );
            }
        }
        for (state, &offset) in states.iter_mut().zip(offsets) {
            let cached = state.kv.as_ref().map_or(0, |cache| cache.len());
            if cached > offset {
                tracing::warn!(
                    cached_positions = cached,
                    input_offset = offset,
                    "truncating stale Qwen attention cache before batched decode"
                );
                crate::attention::truncate_kv(&mut state.kv, offset);
            }
        }

        let hd = self.head_dim;
        let (q, k, v) = self.qkv.forward(xs, lora)?;

        let mut ctxs: Vec<Tensor> = Vec::with_capacity(b);
        #[cfg(feature = "cuda")]
        let fused_gate: Option<Tensor> = if xs.device().is_cuda()
            && self.kv_type != crate::kv_compress::KvCacheType::Q8
            && !crate::activation_trace::enabled()
        {
            let (gate, q_head_stride) = if self.gated {
                let g = q
                    .contiguous()?
                    .reshape((b, 1, self.n_head, 2 * hd))?
                    .narrow(3, hd, hd)?
                    .reshape((b, 1, self.n_head * hd))?;
                (Some(g), 2 * hd)
            } else {
                (None, hd)
            };
            let q_norm = self.q_norm.as_ref().map(|n| (n.weight(), n.eps() as f32));
            let k_norm = self.k_norm.as_ref().map(|n| (n.weight(), n.eps() as f32));
            for i in 0..b {
                let q_i = q.narrow(0, i, 1)?;
                let k_i = k.narrow(0, i, 1)?;
                let v_i = v.narrow(0, i, 1)?;
                match crate::attention::cached_attention_cuda_decode_qk_fused(
                    &mut states[i].kv,
                    self.kv_type,
                    &q_i,
                    &k_i,
                    &v_i,
                    q_norm,
                    k_norm,
                    &self.rope,
                    offsets[i],
                    self.n_head,
                    self.n_kv_head,
                    hd,
                    q_head_stride,
                    self.scale,
                )? {
                    Some(ctx_i) => ctxs.push(ctx_i),
                    None => break,
                }
            }
            if ctxs.len() == b {
                let mut ctx = Tensor::cat(&ctxs, 0)?;
                if let Some(gate) = gate {
                    ctx = (ctx * sigmoid(&gate)?)?;
                }
                let d = crate::lora::slot(lora, Proj::AttnOutput);
                return self.o.forward_lora(&ctx, d);
            }
            gate
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let fused_gate: Option<Tensor> = None;

        // Generic batched norm + ragged RoPE + per-slot cached attention for
        // non-CUDA backends, Q8 KV, or any slots not served by the fused path.
        let start = ctxs.len();
        let rem = b - start;
        let q_rem = if start == 0 { q.clone() } else { q.narrow(0, start, rem)? };
        let k_rem = if start == 0 { k.clone() } else { k.narrow(0, start, rem)? };
        let v_rem = if start == 0 { v.clone() } else { v.narrow(0, start, rem)? };

        let (q_h, gate) = if self.gated {
            let q_full = q_rem.contiguous()?.reshape((rem, 1, self.n_head, 2 * hd))?;
            let g = match fused_gate {
                Some(g) => Some(g),
                None => Some(
                    q.contiguous()?
                        .reshape((b, 1, self.n_head, 2 * hd))?
                        .narrow(3, hd, hd)?
                        .reshape((b, 1, self.n_head * hd))?,
                ),
            };
            (q_full.narrow(3, 0, hd)?.transpose(1, 2)?.contiguous()?, g)
        } else {
            // For seq_len == 1, [rem, 1, n_head, hd] and [rem, n_head, 1, hd]
            // share the exact same contiguous memory layout.
            (q_rem.contiguous()?.reshape((rem, self.n_head, 1, hd))?, None)
        };
        let mut q_h = q_h;
        let mut k_h = k_rem.contiguous()?.reshape((rem, self.n_kv_head, 1, hd))?;
        let v_h = v_rem.contiguous()?.reshape((rem, self.n_kv_head, 1, hd))?;
        if let Some(n) = &self.q_norm {
            q_h = per_head_norm(n, &q_h)?;
        }
        if let Some(n) = &self.k_norm {
            k_h = per_head_norm(n, &k_h)?;
        }
        let (q_h, k_h) = self
            .rope
            .apply_leading_pair_ragged(&q_h, &k_h, &offsets[start..])?;
        for j in 0..rem {
            let i = start + j;
            let q_i = q_h.narrow(0, j, 1)?;
            let k_i = k_h.narrow(0, j, 1)?;
            let v_i = v_h.narrow(0, j, 1)?;
            let ctx_i = crate::attention::cached_attention_with_mask(
                &mut states[i].kv,
                self.kv_type,
                &q_i,
                k_i,
                v_i,
                crate::attention::AttentionMask::None,
                self.scale,
            )?;
            ctxs.push(ctx_i);
        }
        let mut ctx = Tensor::cat(&ctxs, 0)?;
        if let Some(gate) = gate {
            ctx = (ctx * sigmoid(&gate)?)?;
        }
        let d = crate::lora::slot(lora, Proj::AttnOutput);
        self.o.forward_lora(&ctx, d)
    }
}

// ─── Gated DeltaNet (Qwen3-Next / Qwen3.5 linear attention) ─────────────────

/// The Q/K/V + `z` input projection of a DeltaNet layer.
enum DeltaInput {
    /// Merged `attn_qkv_gate` (`[q ‖ k ‖ v ‖ z]`, llama.cpp #31028).
    Fused(Weight),
    /// `attn_qkv` (`[q ‖ k ‖ v]`) plus `attn_gate` (`z`).
    Split { qkv: Weight, z: Weight },
    /// Legacy `ssm_in`: per key head `[q, k, v, z]`, regrouped at run time.
    Legacy(Weight),
}

/// The per-token β (write strength) and α (decay) projections.
enum BetaAlpha {
    /// Qwen3-Next `ssm_ba`: per key head `[β × r, α × r]`, `r = n_v / n_k`.
    Fused(Weight),
    /// Qwen3.5 / Qwen4 `ssm_beta_alpha`: concatenated `[β | α]` (llama.cpp
    /// #31028).
    Cat(Weight),
    /// Qwen3.5 `ssm_beta` / `ssm_alpha`.
    Split { beta: Weight, alpha: Weight },
}

/// One layer's recurrent state: the causal-conv tail and the delta-rule
/// matrices.
#[derive(Clone)]
struct DeltaState {
    /// The last `d_conv - 1` conv inputs, `[conv_dim, d_conv - 1]`.
    conv: Tensor,
    /// Per value head `h`, the `head_k_dim × head_v_dim` state `S[h][i][j]`
    /// (row-major f32).
    ssm: DeltaMatrix,
    /// Copy-on-write ownership token: `Arc::strong_count(&owner) == 1` guarantees
    /// no checkpoint, snapshot, or forked session shares `conv` or `ssm`, making
    /// in-place CUDA Graph updates safe.
    #[cfg(feature = "cuda")]
    owner: Arc<()>,
}

impl DeltaState {
    /// Detach `conv` and `ssm` into fresh CUDA buffers if any checkpoint,
    /// snapshot, or forked session still shares them.
    #[cfg(feature = "cuda")]
    fn ensure_unique_cuda(&mut self) -> Result<()> {
        if Arc::strong_count(&self.owner) > 1 {
            self.conv = self.conv.copy()?;
            if let DeltaMatrix::Cuda(s) = &mut self.ssm {
                *s = s.copy()?;
            }
            self.owner = Arc::new(());
        }
        Ok(())
    }
}

#[derive(Clone)]
enum DeltaMatrix {
    Host(Vec<f32>),
    #[cfg(feature = "cuda")]
    Cuda(Tensor),
}

impl DeltaMatrix {
    fn zeros(len: usize, _device: &Device) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if _device.is_cuda() {
            return Ok(Self::Cuda(Tensor::zeros(len, DType::F32, _device)?));
        }
        Ok(Self::Host(vec![0.0; len]))
    }

    fn fork(&self, _device: &Device) -> Result<Self> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(s) if _device.is_cuda() => {
                Ok(Self::Cuda(crate::native_session::tensor_on(s, _device)?))
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(s) => Ok(Self::Host(s.to_vec1()?)),
            #[cfg(feature = "cuda")]
            Self::Host(s) if _device.is_cuda() => {
                Ok(Self::Cuda(Tensor::from_slice(s, s.len(), _device)?))
            }
            Self::Host(s) => Ok(Self::Host(s.clone())),
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            Self::Host(s) => std::mem::size_of_val(s.as_slice()) as u64,
            #[cfg(feature = "cuda")]
            Self::Cuda(s) => crate::attention::tensor_bytes(s),
        }
    }
}

/// A per-layer snapshot of the recurrent state taken before a
/// multi-token verification pass, so a rejected draft can be rolled back.
///
/// The recurrence is *running* state — there is no prefix to rewind to the
/// way an append-only KV cache has one — so a speculative pass that feeds
/// `k + 1` tokens would otherwise leave the delta-rule matrices advanced past
/// the tokens the target model rejected.
///
/// Restoring the pre-pass matrices alone is only right when the rollback
/// rejects *every* draft.  A partial accept has to keep the tokens that
/// survived, so the snapshot also carries the pass's own recurrence inputs and
/// [`Self::replay`] re-runs the accepted prefix into the restored state — the
/// same reason `deepseek4`'s capture keeps its projections instead of
/// recomputing them.  Those inputs are ~41 KB per token per layer against the
/// ~3.2 MB of pre-pass matrices, so the capture costs one extra copy of the
/// state plus a sliver per draft token.
#[derive(Clone, Default)]
pub struct RecurrentSnapshot {
    /// The recurrent state as it was *before* the pass.  `None` for an
    /// attention layer (nothing recurrent to rewind).
    pre: Option<DeltaState>,
    /// The pass's recurrence inputs, row-major over its tokens.
    inputs: Option<DeltaInputs>,
    /// The layer's SSM geometry.  Carried so [`LayerStack::restore_state`] —
    /// a static method with no handle on the weights — can replay without one.
    cfg: Option<SsmConfig>,
    /// The PLE block's conv window as it was *before* the pass (`[hist, wide]`).
    ple_pre: Option<Tensor>,
    /// The pass's per-token conv inputs, `[t, wide]` — the rows `ple_pre` is
    /// continued by, so a rollback can rebuild the window for the retained
    /// prefix exactly as the forward built it.
    ple_normalized: Option<Tensor>,
}

/// One verification pass's worth of Gated DeltaNet recurrence inputs: the
/// per-token `q`, `k`, `v`, decay `g` and write gate `beta` the rule consumed,
/// exactly as [`gated_delta_rule`] read them, plus the conv's own inputs so the
/// conv tail can be rewound too.
#[derive(Clone)]
struct DeltaInputs {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    /// Pre-conv inputs `[t, conv_dim]`, for rebuilding the causal tail.
    qkv: Tensor,
}

impl DeltaInputs {
    fn run(&self, c: &SsmConfig, state: &mut DeltaMatrix, t: usize) -> Result<Tensor> {
        match state {
            #[cfg(feature = "cuda")]
            DeltaMatrix::Cuda(s) => cuda::delta_rule(c, self, s, t),
            DeltaMatrix::Host(s) => {
                let host = |x: &Tensor| x.narrow(0, 0, t)?.flatten_all()?.to_vec1::<f32>();
                let o = gated_delta_rule(
                    c, &host(&self.q)?, &host(&self.k)?, &host(&self.v)?,
                    &host(&self.g)?, &host(&self.beta)?, s, t,
                );
                Tensor::from_vec(o, (t, c.n_v_heads, c.head_v_dim), self.q.device())
            }
        }
    }
}

impl RecurrentSnapshot {
    /// Roll a layer's recurrent state back to `retained` tokens into the pass
    /// that produced this snapshot.
    fn replay(&self, state: &mut Option<DeltaState>, retained: usize) -> Result<()> {
        // An attention layer has nothing to rewind.
        let (Some(pre), Some(inputs), Some(cfg)) = (&self.pre, &self.inputs, &self.cfg) else {
            return Ok(());
        };
        let Some(slot) = state.as_mut() else {
            return Ok(());
        };
        *slot = pre.clone();
        if retained == 0 {
            return Ok(());
        }
        let kept = retained.min(inputs.qkv.dim(0)?);
        // The conv tail is the last `d_conv - 1` time steps of the pass's qkv
        // window, so it is the pre-pass tail continued by the kept rows.
        let k1 = cfg.d_conv.saturating_sub(1);
        if k1 > 0 {
            let qkv = inputs.qkv.narrow(0, 0, kept)?.t()?;
            let window = Tensor::cat(&[&pre.conv, &qkv], 1)?; // [conv_dim, k1 + kept]
            slot.conv = window.narrow(1, kept, k1)?.contiguous()?;
        }
        // Replay the accepted prefix through the same rule, in the same order,
        // so the restored state is bit-identical to plain decoding.
        inputs.run(cfg, &mut slot.ssm, kept)?;
        Ok(())
    }

    /// Roll the PLE block's conv window back to `retained` tokens into the pass.
    ///
    /// The forward keeps the last `hist` rows of `cat(prev, normalized)`, so
    /// rebuilding for a retained prefix is the same slice over a shorter
    /// `normalized`.  Without this the window would still hold the rejected
    /// tail and the next token would read it as history.
    fn replay_ple(&self, state: &mut Option<Tensor>, retained: usize) -> Result<()> {
        let (Some(pre), Some(normalized)) = (&self.ple_pre, &self.ple_normalized) else {
            return Ok(());
        };
        let Some(slot) = state.as_mut() else {
            return Ok(());
        };
        let kept = retained.min(normalized.dim(0)?);
        let hist = pre.dim(0)?;
        let padded = Tensor::cat(&[pre, &normalized.narrow(0, 0, kept)?], 0)?; // [hist + kept, wide]
        // Same slice the forward takes: the last `hist` rows.
        *slot = padded.narrow(0, kept, hist)?.contiguous()?;
        Ok(())
    }
}

struct GatedDeltaNet {
    input: DeltaInput,
    ba: BetaAlpha,
    /// Depthwise conv kernel, `[conv_dim, d_conv]`.
    conv_w: Tensor,
    dt_bias: Tensor, // [n_v]
    /// `-exp(A_log)` per value head (the converter pre-applies it).
    a: Tensor, // [n_v]
    norm: RmsNorm, // [head_v_dim]
    out: Weight,
    ssm: SsmConfig,
    /// `sigmoid(z)` output gate (qwen4exp) instead of `silu(z)`.
    sigmoid_gate: bool,
    eps: f64,
}

impl GatedDeltaNet {
    fn load<R: Read + Seek>(rd: &mut Reader<R>, p: &str, cfg: &Config) -> Result<Self> {
        let ssm = cfg.ssm.clone().expect("recurrent layer without ssm config");
        let input = if rd.has(&format!("{p}.attn_qkv_gate.weight")) {
            DeltaInput::Fused(rd.qmatmul(&format!("{p}.attn_qkv_gate.weight"))?)
        } else if rd.has(&format!("{p}.attn_qkv.weight")) {
            DeltaInput::Split {
                qkv: rd.qmatmul(&format!("{p}.attn_qkv.weight"))?,
                z: rd.qmatmul(&format!("{p}.attn_gate.weight"))?,
            }
        } else {
            DeltaInput::Legacy(rd.qmatmul(&format!("{p}.ssm_in.weight"))?)
        };
        let ba = if rd.has(&format!("{p}.ssm_beta_alpha.weight")) {
            BetaAlpha::Cat(rd.qmatmul(&format!("{p}.ssm_beta_alpha.weight"))?)
        } else if rd.has(&format!("{p}.ssm_ba.weight")) {
            BetaAlpha::Fused(rd.qmatmul(&format!("{p}.ssm_ba.weight"))?)
        } else {
            BetaAlpha::Split {
                beta: rd.qmatmul(&format!("{p}.ssm_beta.weight"))?,
                alpha: rd.qmatmul(&format!("{p}.ssm_alpha.weight"))?,
            }
        };
        let conv_w = rd
            .f32_tensor(&format!("{p}.ssm_conv1d.weight"))?
            .reshape((ssm.conv_dim(), ssm.d_conv))?;
        Ok(Self {
            input,
            ba,
            conv_w,
            dt_bias: rd.f32_tensor(&format!("{p}.ssm_dt.bias"))?,
            a: rd.f32_tensor(&format!("{p}.ssm_a"))?,
            norm: rd.rms_norm(&format!("{p}.ssm_norm.weight"), cfg.rms_eps)?,
            out: rd.qmatmul(&format!("{p}.ssm_out.weight"))?,
            ssm,
            sigmoid_gate: cfg.delta_sigmoid_gate,
            eps: cfg.rms_eps,
        })
    }

    /// `(qkv [t, conv_dim], z [t, value_dim])` for `xs` `[t, hidden]`.
    fn project(&self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
        let c = &self.ssm;
        match &self.input {
            DeltaInput::Fused(w) => {
                let y = w.forward(xs)?;
                let conv_dim = c.conv_dim();
                let value_dim = c.value_dim();
                Ok((
                    y.narrow(D::Minus1, 0, conv_dim)?.contiguous()?,
                    y.narrow(D::Minus1, conv_dim, value_dim)?.contiguous()?,
                ))
            }
            DeltaInput::Split { qkv, z } => Ok((qkv.forward(xs)?, z.forward(xs)?)),
            DeltaInput::Legacy(w) => {
                let t = xs.dim(0)?;
                let r = c.n_v_heads / c.n_k_heads;
                let (hk, vr) = (c.head_k_dim, r * c.head_v_dim);
                let y = w.forward(xs)?.reshape((t, c.n_k_heads, 2 * hk + 2 * vr))?;
                let flat = |off: usize, n: usize| -> Result<Tensor> {
                    y.narrow(2, off, n)?.contiguous()?.reshape((t, c.n_k_heads * n))
                };
                let qkv = Tensor::cat(&[flat(0, hk)?, flat(hk, hk)?, flat(2 * hk, vr)?], 1)?;
                Ok((qkv, flat(2 * hk + vr, vr)?))
            }
        }
    }

    /// `(β, g)` per token and value head, `[t, n_v]` each: `β = sigmoid(b)`,
    /// `g = softplus(α + dt_bias) · a` (the log-decay).
    fn gates(&self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
        let c = &self.ssm;
        let t = xs.dim(0)?;
        #[cfg(feature = "cuda")]
        if let BetaAlpha::Cat(w) = &self.ba {
            if hc_cuda_ready(xs)
                && hc_cuda_ready(&self.dt_bias)
                && hc_cuda_ready(&self.a)
                && self.dt_bias.dims() == [c.n_v_heads]
                && self.a.dims() == [c.n_v_heads]
            {
                let y = w.forward(xs)?.reshape((t, 2 * c.n_v_heads))?;
                if hc_cuda_ready(&y) {
                    return delta_cuda::gates(&y, &self.dt_bias, &self.a, t, c.n_v_heads);
                }
            }
        }
        let (b, alpha) = match &self.ba {
            BetaAlpha::Fused(w) => {
                let r = c.n_v_heads / c.n_k_heads;
                let y = w.forward(xs)?.reshape((t, c.n_k_heads, 2 * r))?;
                (
                    y.narrow(2, 0, r)?.contiguous()?.reshape((t, c.n_v_heads))?,
                    y.narrow(2, r, r)?.contiguous()?.reshape((t, c.n_v_heads))?,
                )
            }
            BetaAlpha::Cat(w) => {
                let y = w.forward(xs)?;
                (
                    y.narrow(D::Minus1, 0, c.n_v_heads)?,
                    y.narrow(D::Minus1, c.n_v_heads, c.n_v_heads)?,
                )
            }
            BetaAlpha::Split { beta, alpha } => (beta.forward(xs)?, alpha.forward(xs)?),
        };
        let g = crate::moe::softplus(&alpha.broadcast_add(&self.dt_bias)?)?.broadcast_mul(&self.a)?;
        Ok((sigmoid(&b)?, g))
    }

    /// Causal depthwise conv over `qkv` (`[t, conv_dim]`) continuing from the
    /// state's tail, followed by SiLU.  Updates the tail.
    fn conv(&self, state: &mut DeltaState, qkv: &Tensor) -> Result<Tensor> {
        let t = qkv.dim(0)?;
        let k = self.ssm.d_conv;
        #[cfg(feature = "cuda")]
        if hc_cuda_ready(qkv) && hc_cuda_ready(&self.conv_w) && hc_cuda_ready(&state.conv) {
            let dim = self.ssm.conv_dim();
            if qkv.dims() == [t, dim] && self.conv_w.dims() == [dim, k] && state.conv.dims() == [dim, k - 1] {
                return delta_cuda::conv(qkv, &self.conv_w, &mut state.conv, t, dim, k);
            }
        }
        if t == 1 {
            if let Some((acc, tail)) = conv_row(&state.conv, qkv, &self.conv_w, k) {
                let dim = acc.len();
                state.conv = Tensor::from_vec(tail, (dim, k - 1), qkv.device())?;
                return silu(&Tensor::from_vec(acc, (1, dim), qkv.device())?);
            }
        }
        let inp = Tensor::cat(&[&state.conv, &qkv.t()?], 1)?; // [conv_dim, k - 1 + t]
        let mut acc = inp.narrow(1, 0, t)?.broadcast_mul(&self.conv_w.narrow(1, 0, 1)?)?;
        for j in 1..k {
            acc = (acc + inp.narrow(1, j, t)?.broadcast_mul(&self.conv_w.narrow(1, j, 1)?)?)?;
        }
        state.conv = inp.narrow(1, t, k - 1)?.contiguous()?;
        silu(&acc.t()?.contiguous()?)
    }

    fn fresh_state(&self, dev: &Device) -> Result<DeltaState> {
        let c = &self.ssm;
        Ok(DeltaState {
            conv: Tensor::zeros((c.conv_dim(), c.d_conv - 1), DType::F32, dev)?,
            ssm: DeltaMatrix::zeros(c.n_v_heads * c.head_k_dim * c.head_v_dim, dev)?,
            #[cfg(feature = "cuda")]
            owner: Arc::new(()),
        })
    }

    fn forward(
        &self,
        state: &mut Option<DeltaState>,
        cap: &mut Option<RecurrentSnapshot>,
        xs: &Tensor,
    ) -> Result<Tensor> {
        let _p = prof::Phase::start(prof::Slot::Att);
        let c = &self.ssm;
        let (b, t, h) = xs.dims3()?;
        if b != 1 {
            candle_core::bail!("Gated DeltaNet supports batch size 1, got {b}");
        }
        let x2 = xs.reshape((t, h))?;
        let state = match state {
            Some(s) => s,
            None => state.insert(self.fresh_state(xs.device())?),
        };
        // An armed verification pass records what it is about to overwrite, so
        // a rejected draft can be rolled back.  Clone the state *before*
        // `conv` advances the causal tail and `gated_delta_rule` advances the
        // matrices below: a snapshot taken afterwards would carry the rejected
        // tokens' convolution history and re-seed it on rollback.
        let pre = if cap.is_some() { Some(state.clone()) } else { None };

        let (qkv, z, beta, g) = {
            let _p = prof::Phase::start(prof::Slot::Project);
            let (qkv, z) = self.project(&x2)?;
            let (beta, g) = self.gates(&x2)?;
            (qkv, z, beta, g)
        };
        let _p_conv = prof::Phase::start(prof::Slot::Conv);
        let mixed = self.conv(state, &qkv)?; // [t, conv_dim]
        let (kd, vd) = (c.key_dim(), c.value_dim());
        #[cfg(feature = "cuda")]
        let (q, k) = if hc_cuda_ready(&mixed) && mixed.dims() == [t, c.conv_dim()] {
            let l2 = |offset: usize| -> Result<Tensor> {
                delta_cuda::l2(&mixed, t, c.n_k_heads, c.head_k_dim, c.conv_dim(), offset, self.eps as f32)?
                    .reshape((t, c.n_k_heads, c.head_k_dim))
            };
            (l2(0)?, l2(kd)?)
        } else {
            (
                l2_norm(&mixed.narrow(1, 0, kd)?.reshape((t, c.n_k_heads, c.head_k_dim))?, self.eps)?,
                l2_norm(&mixed.narrow(1, kd, kd)?.reshape((t, c.n_k_heads, c.head_k_dim))?, self.eps)?,
            )
        };
        #[cfg(not(feature = "cuda"))]
        let (q, k) = (
            l2_norm(&mixed.narrow(1, 0, kd)?.reshape((t, c.n_k_heads, c.head_k_dim))?, self.eps)?,
            l2_norm(&mixed.narrow(1, kd, kd)?.reshape((t, c.n_k_heads, c.head_k_dim))?, self.eps)?,
        );
        let v = mixed.narrow(1, 2 * kd, vd)?;

        drop(_p_conv);

        let inputs = DeltaInputs { q, k, v, g, beta, qkv };
        let o = {
            let _p = prof::Phase::start(prof::Slot::Rule);
            inputs.run(c, &mut state.ssm, t)?
        };
        // Both `conv` and `ssm` were replaced with fresh allocations above, so
        // this session now uniquely owns them again.
        #[cfg(feature = "cuda")]
        {
            state.owner = Arc::new(());
        }
        if let (Some(pre), Some(cap)) = (pre, cap.as_mut()) {
            // Leave the preceding PLE block's capture intact.
            cap.pre = Some(pre);
            cap.inputs = Some(inputs);
            cap.cfg = Some(c.clone());
        }

        // Gated RMSNorm over each head: norm(o) · silu(z).
        let _p_gate = prof::Phase::start(prof::Slot::Gate);
        #[cfg(feature = "cuda")]
        {
            let zo = z.reshape((t, c.n_v_heads, c.head_v_dim))?;
            if let Some(y) = delta_cuda::norm_gate(
                &o.reshape((t * c.n_v_heads, c.head_v_dim))?,
                self.norm.weight(),
                &zo.reshape((t * c.n_v_heads, c.head_v_dim))?,
                t * c.n_v_heads,
                c.head_v_dim,
                self.eps as f32,
                !self.sigmoid_gate,
            )? {
                return self.out.forward(&y.reshape((1, t, vd))?);
            }
        }
        let z = z.reshape((t, c.n_v_heads, c.head_v_dim))?;
        let z = if self.sigmoid_gate { sigmoid(&z)? } else { silu(&z)? };
        let o = (self.norm.forward(&o)? * z)?.reshape((1, t, vd))?;
        self.out.forward(&o)
    }
}

/// [`GatedDeltaNet::conv`] for one host row, before its SiLU: the convolved
/// row and the next `[conv_dim, k - 1]` tail. Same products and additions in
/// the same order as the tensor path, so the same bits, in one pass instead
/// of a tensor per tap. `None` for tensors that are not contiguous host f32.
fn conv_row(tail: &Tensor, qkv: &Tensor, weight: &Tensor, k: usize) -> Option<(Vec<f32>, Vec<f32>)> {
    use crate::moe::with_cpu_f32;
    let hist = k.checked_sub(1).filter(|&h| h > 0)?;
    with_cpu_f32(tail, |tail| {
        with_cpu_f32(qkv, |new| {
            with_cpu_f32(weight, |w| {
                let dim = new.len();
                if tail.len() != dim * hist || w.len() != dim * k {
                    return None;
                }
                let mut out = Vec::with_capacity(dim);
                let mut next = Vec::with_capacity(dim * hist);
                for ((old, &x), w) in tail.chunks_exact(hist).zip(new).zip(w.chunks_exact(k)) {
                    let mut acc = old[0] * w[0];
                    for (&v, &w) in old[1..].iter().zip(&w[1..]) {
                        acc += v * w;
                    }
                    out.push(acc + x * w[hist]);
                    next.extend_from_slice(&old[1..]);
                    next.push(x);
                }
                Some((out, next))
            })
        })
    })
    .flatten()
    .flatten()
    .flatten()
}

/// `x / sqrt(sum(x²) + eps)` over the last dim (llama.cpp
/// `build_gdn_l2_norm`).
fn l2_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    x.broadcast_div(&(x.sqr()?.sum_keepdim(D::Minus1)? + eps)?.sqrt()?)
}

/// The gated delta rule over `t` tokens, updating `state` in place and
/// returning the outputs `[t, n_v, d_v]` (row-major).
///
/// Per value head `h` (reading key head `c.key_head(h)`), with `S` the
/// `d_k × d_v` state and `q` pre-scaled by `1/sqrt(d_k)`:
///
/// ```text
/// S  ← exp(g) · S
/// u  ← β · (v − Sᵀk)
/// S  ← S + k uᵀ
/// o  ← Sᵀq
/// ```
///
/// — llama.cpp `build_delta_net_autoregressive`, applied token by token (its
/// chunked prefill form computes the same recurrence).  Runs on the host,
/// one head per task: each head's state stays cache-resident across the
/// whole sequence.
#[allow(clippy::too_many_arguments)]
fn gated_delta_rule(
    c: &SsmConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    state: &mut [f32],
    t: usize,
) -> Vec<f32> {
    use rayon::prelude::*;

    let (dk, dv, nk, nv) = (c.head_k_dim, c.head_v_dim, c.n_k_heads, c.n_v_heads);
    let scale = 1.0 / (dk as f32).sqrt();
    if t == 1 {
        let mut o = vec![0f32; nv * dv];
        state
            .par_chunks_mut(dk * dv)
            .zip(o.par_chunks_mut(dv))
            .enumerate()
            .for_each(|(h, (s, out))| {
                let kh = c.key_head(h);
                let qv = &q[kh * dk..][..dk];
                let kv = &k[kh * dk..][..dk];
                let vv = &v[h * dv..][..dv];
                let decay = g[h].exp();
                let b = beta[h];
                let mut u_stack = [0f32; 256];
                let mut u_heap;
                let u: &mut [f32] = if dv <= u_stack.len() {
                    &mut u_stack[..dv]
                } else {
                    u_heap = vec![0f32; dv];
                    &mut u_heap[..dv]
                };
                // Decay, then Sᵀk.
                for (i, &ki) in kv.iter().enumerate() {
                    let row = &mut s[i * dv..(i + 1) * dv];
                    crate::simd::delta_decay_dot(row, decay, ki, u);
                }
                for (j, uj) in u.iter_mut().enumerate() {
                    *uj = b * (vv[j] - *uj);
                }
                // Rank-1 update, then Sᵀq.
                for i in 0..dk {
                    let (ki, qi) = (kv[i], qv[i] * scale);
                    let row = &mut s[i * dv..(i + 1) * dv];
                    crate::simd::delta_rank1_dot(row, ki, qi, u, out);
                }
            });
        return o;
    }
    let per_head: Vec<Vec<f32>> = state
        .par_chunks_mut(dk * dv)
        .enumerate()
        .map(|(h, s)| {
            let kh = c.key_head(h);
            let mut out = vec![0f32; t * dv];
            let mut u = vec![0f32; dv];
            for tok in 0..t {
                let qv = &q[(tok * nk + kh) * dk..][..dk];
                let kv = &k[(tok * nk + kh) * dk..][..dk];
                let vv = &v[(tok * nv + h) * dv..][..dv];
                let decay = g[tok * nv + h].exp();
                let b = beta[tok * nv + h];
                // Decay, then Sᵀk.
                u.fill(0.0);
                for (i, &ki) in kv.iter().enumerate() {
                    let row = &mut s[i * dv..(i + 1) * dv];
                    crate::simd::delta_decay_dot(row, decay, ki, &mut u);
                }
                for (j, uj) in u.iter_mut().enumerate() {
                    *uj = b * (vv[j] - *uj);
                }
                // Rank-1 update, then Sᵀq.
                let o = &mut out[tok * dv..(tok + 1) * dv];
                for i in 0..dk {
                    let (ki, qi) = (kv[i], qv[i] * scale);
                    let row = &mut s[i * dv..(i + 1) * dv];
                    crate::simd::delta_rank1_dot(row, ki, qi, &u, o);
                }
            }
            out
        })
        .collect();
    // [n_v][t][d_v] → [t][n_v][d_v]
    let mut o = vec![0f32; t * nv * dv];
    for (h, head) in per_head.iter().enumerate() {
        for tok in 0..t {
            o[(tok * nv + h) * dv..][..dv].copy_from_slice(&head[tok * dv..(tok + 1) * dv]);
        }
    }
    o
}

/// A layer's token mixer.
// Built once per layer at load; the size difference is irrelevant.
#[allow(clippy::large_enum_variant)]
enum Mixer {
    Attention(Attention),
    DeltaNet(GatedDeltaNet),
}

// ─── Feed-forward (dense SwiGLU or softmax-routed MoE) ──────────────────────

#[derive(Clone)]
struct Mlp {
    /// `None`: `up` is the fused `[gate ‖ up]` projection (ChatGLM, GLM-4).
    gate: Option<Weight>,
    up: Weight,
    down: Weight,
    /// Per-tensor byte-range handles for best-effort page prefetch, present
    /// only when the weights are borrowed from the model mapping (absent for
    /// zero-copy Metal buffers and streamed loads).
    prefetch: Option<crate::residency::ExpertHandles>,
}

impl Mlp {
    /// Whether any projection is paged onto the device on demand
    /// ([`Weight::Paged`]).
    fn is_paged(&self) -> bool {
        [self.gate.as_ref(), Some(&self.up), Some(&self.down)]
            .into_iter()
            .flatten()
            .any(|w| matches!(w, Weight::Paged(_)))
    }

    fn load<R: Read + Seek>(rd: &mut Reader<R>, p: &str, suffix: &str) -> Result<Self> {
        Ok(Self {
            gate: rd.qmatmul_opt(&format!("{p}.ffn_gate{suffix}.weight")),
            up: rd.qmatmul(&format!("{p}.ffn_up{suffix}.weight"))?,
            down: rd.qmatmul(&format!("{p}.ffn_down{suffix}.weight"))?,
            prefetch: None,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.forward_lora(xs, [None; 3])
    }

    /// [`Self::forward`] with LoRA deltas on the gate, up and down
    /// projections.  With the fused `[gate ‖ up]` weight, the `up` delta's B
    /// rows cover both halves.
    fn forward_lora(&self, xs: &Tensor, lora: [Option<&SlotDelta>; 3]) -> Result<Tensor> {
        let [d_gate, d_up, d_down] = lora;
        let (w1, w3) = match &self.gate {
            Some(gate) => {
                #[cfg(feature = "cuda")]
                if let Some([g, u]) = try_shared_mmvq(xs, [gate, &self.up])? {
                    let g = match d_gate {
                        Some(d) => d.apply(xs, g)?,
                        None => g,
                    };
                    let u = match d_up {
                        Some(d) => d.apply(xs, u)?,
                        None => u,
                    };
                    (g, u)
                } else {
                    (
                        gate.forward_lora(xs, d_gate)?,
                        self.up.forward_lora(xs, d_up)?,
                    )
                }
                #[cfg(not(feature = "cuda"))]
                {
                    (
                        gate.forward_lora(xs, d_gate)?,
                        self.up.forward_lora(xs, d_up)?,
                    )
                }
            }
            // llama.cpp `LLM_FFN_SWIGLU`: silu of the first half times the
            // second.
            None => {
                let y = self.up.forward_lora(xs, d_up)?;
                let half = y.dim(D::Minus1)? / 2;
                (y.narrow(D::Minus1, 0, half)?, y.narrow(D::Minus1, half, half)?)
            }
        };
        crate::activation_trace::record("qwen-ffn-gate", &w1)?;
        crate::activation_trace::record("qwen-ffn-up", &w3)?;
        let act = if !crate::activation_trace::enabled()
            && w1.device().is_cpu()
            && w1.dtype() == DType::F32
            && w3.dtype() == DType::F32
            && w1.is_contiguous()
            && w3.is_contiguous()
            && w1.dims() == w3.dims()
        {
            let fused = {
                let (s1, l1) = w1.storage_and_layout();
                let (s3, l3) = w3.storage_and_layout();
                match (&*s1, &*s3) {
                    (
                        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(g)),
                        candle_core::Storage::Cpu(candle_core::CpuStorage::F32(u)),
                    ) => {
                        let o1 = l1.start_offset();
                        let o3 = l3.start_offset();
                        let len = l1.shape().elem_count();
                        Some(crate::simd::fused_swiglu_f32(&g[o1..o1 + len], &u[o3..o3 + len]))
                    }
                    _ => None,
                }
            };
            match fused {
                Some(v) => Tensor::from_vec(v, w1.shape(), w1.device())?,
                None => (silu(&w1)? * w3)?,
            }
        } else {
            match fused_swiglu(&w1, &w3)? {
                Some(act) => act,
                None => {
                    let act = silu(&w1)?;
                    crate::activation_trace::record("qwen-ffn-silu", &act)?;
                    (act * w3)?
                }
            }
        };
        crate::activation_trace::record("qwen-ffn-product", &act)?;
        self.down.forward_lora(&act, d_down)
    }

    /// `layer`'s deltas for the three projections named `names`.
    fn lora_deltas(layer: Option<&LayerLora>, names: [Proj; 3]) -> [Option<&SlotDelta>; 3] {
        names.map(|p| crate::lora::slot(layer, p))
    }

    /// Bytes of this expert's quantized blocks when every weight can be
    /// uploaded to `device` as is (see [`Weight::to_uploadable`]); `None`
    /// for a host-only or backend-unsupported format.
    fn uploadable_bytes(&self, device: &Device) -> Option<u64> {
        let bytes = |w: &Weight| match w {
            Weight::Candle(QMatMul::QTensor(q)) if crate::moe::device_decodable_on(q, device) => {
                Some(q.storage_size_in_bytes() as u64)
            }
            _ => None,
        };
        let gate = match &self.gate {
            Some(g) => bytes(g)?,
            None => 0,
        };
        Some(gate + bytes(&self.up)? + bytes(&self.down)?)
    }

    /// This expert with every weight re-uploaded onto `device` (see
    /// [`Weight::to_uploadable`]); `None` when a weight has no standalone
    /// quantized form.
    fn to_device(&self, device: &Device) -> Option<Self> {
        Some(Self {
            gate: match &self.gate {
                Some(g) => Some(g.to_uploadable(device)?),
                None => None,
            },
            up: self.up.to_uploadable(device)?,
            down: self.down.to_uploadable(device)?,
            prefetch: None,
        })
    }
}

impl crate::moe::Expert for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        Mlp::forward(self, xs)
    }
}

/// The device-resident form of one routed expert: the same gate/up/down
/// projections, uploaded to the expert device, wrapped in an opaque
/// [`crate::residency::DeviceExpertSlot`] payload so the
/// [`crate::residency::DeviceResidency`] pool can hold it and dispatch can run
/// it on the GPU.
struct DeviceExpert {
    mlp: Mlp,
    bytes: u64,
}

impl crate::residency::DeviceExpertSlot for DeviceExpert {
    fn device_bytes(&self) -> u64 {
        self.bytes
    }

    // The split dispatch holds each hit's handle until its output is read
    // back, so an evicted slot can be freed as soon as that handle drops.
    fn held_through_readback() -> bool {
        true
    }
}

impl crate::moe::Expert for DeviceExpert {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.mlp.forward(xs)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

impl DeviceExpert {
    /// A decode row through several cached experts in a few launches: the
    /// gate and up projections of every expert as one grouped matvec each,
    /// one SwiGLU over all of them, and one grouped down projection, instead
    /// of five or so launches per expert. Row `g` of the `[G, hidden]` result
    /// is bitwise what `experts[g].forward(x)` returns. `Ok(None)` when the
    /// backend has no grouped matvec or the experts do not share one layout
    /// (fused gate/up, another weight kind, mixed dtypes), or while
    /// activations are being traced per expert.
    fn forward_group(x: &Tensor, experts: &[&(dyn crate::moe::Expert + Send + Sync)]) -> Result<Option<Tensor>> {
        if crate::activation_trace::enabled() || x.dim(0)? != 1 {
            return Ok(None);
        }
        let (mut gates, mut ups, mut downs) = (Vec::new(), Vec::new(), Vec::new());
        for e in experts {
            let Some(d) = e.as_any().and_then(|a| a.downcast_ref::<DeviceExpert>()) else {
                return Ok(None);
            };
            match (&d.mlp.gate, &d.mlp.up, &d.mlp.down) {
                (Some(Weight::Candle(g)), Weight::Candle(u), Weight::Candle(dn)) => {
                    gates.push(g);
                    ups.push(u);
                    downs.push(dn);
                }
                _ => return Ok(None),
            }
        }
        let Some(gate) = QMatMul::grouped_matvec(&gates, x, true)? else { return Ok(None) };
        let Some(up) = QMatMul::grouped_matvec(&ups, x, true)? else { return Ok(None) };
        // The per-expert path's activation on a device row: `silu(gate) * up`.
        let act = (silu(&gate)? * up)?;
        QMatMul::grouped_matvec(&downs, &act, false)
    }
}

/// Reference counts of experts currently running on host kernels when
/// Tier-2 overflow host-page release is enabled.
type BusyExperts = std::sync::Mutex<std::collections::HashMap<(u32, u32), u32>>;

/// RAII guard releasing one host run's reference count on drop (including on
/// error or panic).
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

fn median_us(samples: &mut [f64]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    Some(if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    })
}

/// Single-expert median latency micro-probe (2 warmups + 5 timed runs each)
/// comparing CPU RAM execution against an overflow-GPU round-trip (HtoD input,
/// expert forward, DtoH output).
fn probe_overflow_latency(layers: &[Layer], ov_dev: &Device) -> (Option<f64>, Option<f64>) {
    const WARMUPS: usize = 2;
    const RUNS: usize = 5;

    let sample = layers.iter().find_map(|l| match &l.ffn {
        FeedForward::Moe(m) => {
            let [hidden, _] = m.gate_t.dims() else {
                return None;
            };
            let expert = m.experts.iter().find(|x| x.uploadable_bytes(ov_dev).is_some())?;
            Some((*hidden, expert))
        }
        FeedForward::Dense(_) => None,
    });
    let Some((hidden, expert)) = sample else {
        return (None, None);
    };
    let Ok(x_cpu) = Tensor::zeros((1, hidden), candle_core::DType::F32, &Device::Cpu) else {
        return (None, None);
    };

    let cpu_ram_us = crate::simd::in_matmul_pool(|| -> Result<Option<f64>> {
        for _ in 0..WARMUPS {
            let _ = expert.forward(&x_cpu)?;
        }
        let mut times = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let t0 = std::time::Instant::now();
            let _ = expert.forward(&x_cpu)?;
            times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        Ok(median_us(&mut times))
    })
    .ok()
    .flatten();

    let overflow_gpu_us = (|| -> Result<Option<f64>> {
        let Some(dev_expert) = expert.to_device(ov_dev) else {
            return Ok(None);
        };
        for _ in 0..WARMUPS {
            let x_dev = crate::moe::on_device(&x_cpu, ov_dev)?;
            let y_dev = dev_expert.forward(&x_dev)?;
            let _ = crate::moe::on_device(&y_dev, &Device::Cpu)?;
        }
        let mut times = Vec::with_capacity(RUNS);
        for _ in 0..RUNS {
            let t0 = std::time::Instant::now();
            let x_dev = crate::moe::on_device(&x_cpu, ov_dev)?;
            let y_dev = dev_expert.forward(&x_dev)?;
            let _ = crate::moe::on_device(&y_dev, &Device::Cpu)?;
            times.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        Ok(median_us(&mut times))
    })()
    .ok()
    .flatten();

    (cpu_ram_us, overflow_gpu_us)
}

/// Optional configuration for attaching a Tier-2 overflow cache.
struct OverflowAttachOpts {
    t1_contains: Arc<dyn Fn(u32, u32) -> bool + Send + Sync>,
    tier_order: crate::placement::ResolvedOverflowTierOrder,
    cpu_ram_us: Option<f64>,
    overflow_gpu_us: Option<f64>,
    drop_host_pages: bool,
    shard_files: Vec<(Arc<memmap2::Mmap>, Arc<std::fs::File>)>,
}

/// The bounded VRAM expert cache shared by every MoE block of a model whose
/// routed experts stay in host RAM (#62). Hits run on `device` while the
/// misses run on the host (see [`crate::moe::SplitExperts`]); a miss asks the
/// uploader for a slot in the background.
#[derive(Clone)]
struct DeviceCache {
    // Declared before `pool` and `device` so dropping the cache joins the
    // worker (releasing backend thread-local kernel pools) before context teardown.
    device_worker: Option<Arc<crate::moe::SplitDeviceWorker>>,
    pool: Arc<crate::residency::DeviceResidency<DeviceExpert>>,
    /// `None` in tests that fill the pool by hand.
    uploader: Option<Arc<crate::residency::ExpertUploader<DeviceExpert>>>,
    device: Device,
    /// Phase timing of the split dispatches, shared by every block.
    timing: Arc<crate::moe::SplitTiming>,
    /// Resolved tier ordering for Tier-2 overflow caches (`BeforeRam` on Tier-1).
    tier_order: crate::placement::ResolvedOverflowTierOrder,
    /// Startup single-expert median latencies (microseconds) for overflow caches.
    cpu_ram_us: Option<f64>,
    overflow_gpu_us: Option<f64>,
    /// Count of Tier-2 lookups served from host RAM under `AfterRam`.
    ram_hits: Arc<std::sync::atomic::AtomicU64>,
    /// Whether host-page release is enabled for uploaded overflow experts.
    drop_host_pages: bool,
    /// Active host-kernel refcounts (allocated only when `drop_host_pages == true`).
    busy: Option<Arc<BusyExperts>>,
}

impl DeviceCache {
    #[cfg(test)]
    fn simple(
        pool: Arc<crate::residency::DeviceResidency<DeviceExpert>>,
        device: Device,
    ) -> Self {
        Self {
            device_worker: None,
            pool,
            uploader: None,
            device,
            timing: Default::default(),
            tier_order: crate::placement::ResolvedOverflowTierOrder::BeforeRam,
            cpu_ram_us: None,
            overflow_gpu_us: None,
            ram_hits: Default::default(),
            drop_host_pages: false,
            busy: None,
        }
    }

    fn busy_guard(&self, layer: u32, ids: &[u32]) -> Option<BusyGuard<'_>> {
        let busy = self.busy.as_deref()?;
        if ids.is_empty() {
            return None;
        }
        Some(BusyGuard::new(busy, ids.iter().map(|&e| (layer, e)).collect()))
    }

    #[cfg(feature = "cuda")]
    fn busy_guard_indexed(&self, layer: u32, ids: &[u32], slots: &[usize]) -> Option<BusyGuard<'_>> {
        let busy = self.busy.as_deref()?;
        if slots.is_empty() {
            return None;
        }
        Some(BusyGuard::new(
            busy,
            slots.iter().map(|&s| (layer, ids[s])).collect(),
        ))
    }

    /// The resident form of `(layer, e)`. On a miss, fill free space from
    /// actual routes and otherwise admit only hot experts, rather than
    /// streaming every miss over the bus.
    fn lookup(&self, layer: u32, e: u32) -> Option<Arc<dyn crate::moe::Expert + Send + Sync>> {
        if let Some(hit) = self.pool.lookup(layer, e) {
            return Some(hit);
        }
        if let Some(uploader) = &self.uploader {
            use crate::residency::ExpertResidency as _;
            let pool = &self.pool;
            if pool.admits(layer, e) && (pool.resident() < pool.capacity() || pool.is_hot(layer, e)) {
                uploader.request(layer, e);
            }
        }
        None
    }

    /// Overflow (Tier-2) lookup: under `AfterRam`, skip GPU-2 and increment
    /// `ram_hits` when the expert is already fully resident in host RAM;
    /// otherwise serve already-resident hits and request background uploads
    /// once Tier-1 has filled its capacity.
    fn lookup_overflow(
        &self,
        layer: u32,
        e: u32,
        tier1_full: bool,
        host_handles: Option<&crate::residency::ExpertHandles>,
    ) -> Option<Arc<dyn crate::moe::Expert + Send + Sync>> {
        if self.tier_order == crate::placement::ResolvedOverflowTierOrder::AfterRam
            && crate::moe::host_expert_confirmed_resident(host_handles)
        {
            self.ram_hits
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
        if let Some(hit) = self.pool.lookup(layer, e) {
            return Some(hit);
        }
        if tier1_full {
            if let Some(uploader) = &self.uploader {
                use crate::residency::ExpertResidency as _;
                let pool = &self.pool;
                if pool.admits(layer, e)
                    && (pool.resident() < pool.capacity() || pool.is_hot(layer, e))
                {
                    uploader.request(layer, e);
                }
            }
        }
        None
    }
}

/// Build a whole-expert VRAM cache over `layers`' host experts on `device`.
/// When `overflow` is `Some`, the pool acts as an exclusive Tier-2 overflow
/// cache and refuses to admit experts already resident in Tier-1.
fn attach_device_cache(
    layers: &mut [Layer],
    device: &Device,
    budget: u64,
    overflow: Option<OverflowAttachOpts>,
) -> Option<(
    Arc<crate::residency::DeviceResidency<DeviceExpert>>,
    Arc<crate::residency::ExpertUploader<DeviceExpert>>,
)> {
    use crate::residency::ExpertResidency as _;
    let is_overflow = overflow.is_some();
    let shard_files = overflow
        .as_ref()
        .map(|o| o.shard_files.clone())
        .unwrap_or_default();
    let drop_host_pages =
        overflow.as_ref().is_some_and(|o| o.drop_host_pages) && !shard_files.is_empty();
    let mut host: Vec<Vec<Mlp>> = Vec::with_capacity(layers.len());
    let mut host_handles: Vec<Vec<Option<crate::residency::ExpertHandles>>> =
        if drop_host_pages {
            Vec::with_capacity(layers.len())
        } else {
            Vec::new()
        };
    let mut uploadable: Vec<Vec<bool>> = Vec::with_capacity(layers.len());
    let mut slot_bytes = 0u64;
    for (i, layer) in layers.iter().enumerate() {
        match &layer.ffn {
            FeedForward::Moe(m) if m.layer as usize == i => {
                let ok: Vec<bool> = m.experts.iter().map(|x| x.uploadable_bytes(device).is_some()).collect();
                for x in &m.experts {
                    slot_bytes = slot_bytes.max(x.uploadable_bytes(device).unwrap_or(0));
                }
                if drop_host_pages {
                    host_handles.push(m.experts.iter().map(|x| x.prefetch.clone()).collect());
                }
                host.push(m.experts.clone());
                uploadable.push(ok);
            }
            FeedForward::Moe(_) => return None,
            FeedForward::Dense(_) => {
                host.push(Vec::new());
                if drop_host_pages {
                    host_handles.push(Vec::new());
                }
                uploadable.push(Vec::new());
            }
        }
    }
    if slot_bytes == 0 || slot_bytes > budget {
        tracing::warn!(
            "vram expert cache: no routed expert can be uploaded to {device:?} within {:.2} GiB; running every expert on the host",
            budget as f64 / 2f64.powi(30)
        );
        return None;
    }
    let target = device.clone();
    let upload = Arc::new(move |l: u32, e: u32| {
        let m = host.get(l as usize)?.get(e as usize)?;
        let bytes = m.uploadable_bytes(&target)?;
        let mlp = m.to_device(&target)?;
        Some(Arc::new(DeviceExpert { mlp, bytes }))
    });
    let (tier_order, cpu_ram_us, overflow_gpu_us, overflow_of) = match overflow {
        Some(o) => (
            o.tier_order,
            o.cpu_ram_us,
            o.overflow_gpu_us,
            Some(o.t1_contains),
        ),
        None => (
            crate::placement::ResolvedOverflowTierOrder::BeforeRam,
            None,
            None,
            None,
        ),
    };
    let admit = Arc::new(move |l: u32, e: u32| {
        let ok = uploadable
            .get(l as usize)
            .and_then(|v| v.get(e as usize))
            .copied()
            .unwrap_or(false);
        ok && !overflow_of.as_ref().is_some_and(|t1| t1(l, e))
    });
    let pool = Arc::new(
        crate::residency::DeviceResidency::new(budget, slot_bytes, upload).with_admission(admit),
    );
    let busy = drop_host_pages.then(|| Arc::new(BusyExperts::default()));
    let release: Option<crate::residency::ReleaseHook> = busy.as_ref().map(|busy| {
        let busy = Arc::clone(busy);
        let pool_weak = Arc::downgrade(&pool);
        Arc::new(move |l: u32, e: u32| {
            if busy
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .contains_key(&(l, e))
            {
                return false;
            }
            let Some(pool) = pool_weak.upgrade() else {
                return false;
            };
            if !pool.is_hot(l, e) {
                return false;
            }
            if let Some(Some(h)) = host_handles
                .get(l as usize)
                .and_then(|row| row.get(e as usize))
            {
                h.release_host_pages_with(|range| {
                    shard_files
                        .iter()
                        .find(|(m, _)| range.same_mapping(m))
                        .map(|(_, f)| f.as_ref())
                });
            }
            true
        }) as crate::residency::ReleaseHook
    });
    let uploader = Arc::new(if release.is_some() {
        crate::residency::ExpertUploader::spawn_with_release(
            pool.clone(),
            release,
            crate::residency::HOST_RELEASE_DELAY,
        )
    } else {
        crate::residency::ExpertUploader::spawn(pool.clone())
    });
    tracing::info!(
        "vram expert cache{}: {} slots of {:.1} MiB on {device:?}; cached experts run there alongside the host misses",
        if is_overflow { " (tier-2 overflow)" } else { "" },
        pool.capacity(),
        slot_bytes as f64 / 2f64.powi(20),
    );
    let cache = DeviceCache {
        device_worker: crate::moe::split_device_thread()
            .then(|| crate::moe::SplitDeviceWorker::spawn().ok())
            .flatten()
            .map(Arc::new),
        pool: pool.clone(),
        uploader: Some(uploader.clone()),
        device: device.clone(),
        timing: Default::default(),
        tier_order,
        cpu_ram_us,
        overflow_gpu_us,
        ram_hits: Default::default(),
        drop_host_pages,
        busy,
    };
    for layer in layers {
        if let FeedForward::Moe(m) = &mut layer.ffn {
            if is_overflow {
                m.overflow_cache = Some(cache.clone());
            } else {
                m.device_cache = Some(cache.clone());
            }
        }
    }
    Some((pool, uploader))
}

/// An always-on shared expert, optionally scaled per token by
/// `sigmoid(x · ffn_gate_inp_shexp)` (Qwen2-MoE, Qwen3-Next, Qwen3.5-MoE).
struct SharedExpert {
    mlp: Mlp,
    /// The gate vector as a `[n_embd, 1]` column.
    gate: Option<Tensor>,
}

impl SharedExpert {
    fn forward(&self, x2: &Tensor, lora: Option<&LayerLora>) -> Result<Tensor> {
        let names = [Proj::FfnGateShexp, Proj::FfnUpShexp, Proj::FfnDownShexp];
        let out = self.mlp.forward_lora(x2, Mlp::lora_deltas(lora, names))?;
        match &self.gate {
            Some(g) => {
                let logit = x2.matmul(g)?;
                #[cfg(feature = "cuda")]
                if let Some(y) = crate::cuda_fusions::mul_sigmoid(&out, &logit)? {
                    return Ok(y);
                }
                out.broadcast_mul(&sigmoid(&logit)?)
            }
            None => Ok(out),
        }
    }
}

struct Moe {
    gate_t: Tensor, // router weight transposed to [n_embd, n_expert], contiguous (cached)
    /// Selection-only expert bias (`exp_probs_b`, GLM-4-MoE).
    gate_bias: Option<Tensor>,
    gating: Gating,
    experts: Vec<Mlp>,
    parallel_decode: bool,
    #[cfg(feature = "cuda")]
    gate_up_cache: Option<Arc<cuda::GateUpCache>>,
    #[cfg(feature = "metal")]
    metal_stacked: Option<metal::MetalStackedExperts>,
    shared: Option<SharedExpert>,
    n_expert_used: usize,
    weights_norm: bool,
    /// Scale applied to the routing weights (`0` / `1`: none).
    weights_scale: f64,
    /// This MoE block's layer index (for the residency key).
    layer: u32,
    /// `general.architecture`, for error context.
    arch: &'static str,
    /// Device the routed-expert weights live on.  The model device when the
    /// experts were uploaded; the CPU when the pool stays in host RAM on an
    /// accelerator (see [`crate::placement::ExpertPlacement`]).  `dispatch`
    /// moves the block's input across once and its result back once.
    expert_device: Device,
    /// Bounded VRAM expert cache (#62) over a host expert pool, shared by
    /// every block: `dispatch` runs the resident experts on the cache's
    /// device while the host runs the rest. `None` (the default) keeps the
    /// all-host or all-device path byte-for-byte.
    device_cache: Option<DeviceCache>,
    /// Optional exclusive Tier-2 overflow VRAM expert cache on a second GPU
    /// (`--overflow-expert-cache-device`).
    overflow_cache: Option<DeviceCache>,
    /// The model's cache-aware routing setting (shared by its blocks).
    cache_aware: Arc<crate::moe::cache_aware::Policy>,
}

impl Moe {
    /// Routed experts plus the shared expert; LoRA deltas reach only the
    /// shared expert (an adapter on the experts or router fails its load).
    fn forward(&self, xs: &Tensor, lora: Option<&LayerLora>, verify: bool) -> Result<(Tensor, Vec<u32>)> {
        let _p = prof::Phase::start(prof::Slot::Moe);
        let (b, seq_len, h) = xs.dims3()?;
        let n_tokens = b * seq_len;
        let x2 = xs.reshape((n_tokens, h))?;
        let (topk_idx, weights) = self.route(&x2, verify)?;
        // dispatch already drains the routed ids to the host for its own
        // bucketing; reuse them for the hot-expert cache instead of a second
        // device-to-host sync (which would cost a synchronization per layer
        // even when the cache is disabled).
        if let Some(shared) = self.shared.as_ref().filter(|_| lora.is_none()) {
            if self.shared_joins_experts(&x2, verify) {
                let _p = prof::Phase::start(prof::Slot::Experts);
                let (out, ids, shared) = self.host_decode_row(&x2, &topk_idx, &weights, Some(shared))?;
                let out = match shared {
                    Some(shared) => (out + shared)?,
                    None => out,
                };
                return Ok((out.reshape((b, seq_len, h))?, ids));
            }
        }
        let (mut out, ids) = self.dispatch(&x2, &topk_idx, &weights, n_tokens, verify)?;
        if let Some(shared) = &self.shared {
            let _p = prof::Phase::start(prof::Slot::Shared);
            out = (out + shared.forward(&x2, lora)?)?;
        }
        Ok((out.reshape((b, seq_len, h))?, ids))
    }

    /// Router logits → scores → top-k ids and their weights (see
    /// [`crate::moe::route`]).
    fn route(&self, x2: &Tensor, verify: bool) -> Result<(Tensor, Tensor)> {
        let _p = prof::Phase::start(prof::Slot::Route);
        let scores = self.gating.scores(&crate::moe::router_logits(x2, &self.gate_t)?)?; // [n_tokens, n_expert]
        let cache_aware = self.cache_aware.get();
        let n_tokens = x2.dim(0)?;
        let resident = cache_aware
            .as_ref()
            .and_then(|cfg| Some((cfg, self.resident_predicate(n_tokens, verify)?)));
        crate::moe::route_cached(
            &scores,
            self.gate_bias.as_ref(),
            self.n_expert_used,
            self.weights_norm,
            self.weights_scale,
            Ok,
            resident.as_ref().map(|(cfg, r)| (*cfg, r.as_ref())),
        )
    }

    /// "Is expert `e` resident on the device" for cache-aware routing: the
    /// cache that [`Self::dispatch`] will run hits from for this batch.
    /// With the shared Qwen4 CUDA gate/up cache attached that is the cache
    /// when dispatch consults it ([`Self::gate_up_dispatch`]) and nothing
    /// otherwise (those rows run on the host whatever is routed); else the
    /// generic pool.
    fn resident_predicate(&self, _n_tokens: usize, _verify: bool) -> Option<Box<dyn Fn(u32) -> bool + '_>> {
        let layer = self.layer;
        #[cfg(feature = "cuda")]
        if self.gate_up_cache.is_some() {
            let cache = self.gate_up_dispatch(_n_tokens, _verify)?;
            let overflow = self.overflow_cache.as_ref();
            return Some(Box::new(move |e: u32| {
                cache.contains(layer, e) || overflow.is_some_and(|t2| t2.pool.contains(layer, e))
            }));
        }
        // Single-token decode and verification only: a prompt keeps exact
        // routing.
        if crate::moe::prompt_pass(_n_tokens, _verify) {
            return None;
        }
        let overflow = self.overflow_cache.as_ref();
        self.device_cache.as_ref().map(|cache| {
            Box::new(move |e: u32| {
                cache.pool.contains(layer, e)
                    || overflow.is_some_and(|t2| t2.pool.contains(layer, e))
            }) as Box<dyn Fn(u32) -> bool + '_>
        })
    }

    /// The shared CUDA gate/up cache when [`Self::dispatch`] runs this batch
    /// through it: any single decode row while `gate_up_cache` is attached, or
    /// a speculative verification block with full slots.
    #[cfg(feature = "cuda")]
    fn gate_up_dispatch(&self, n_tokens: usize, verify: bool) -> Option<&Arc<cuda::GateUpCache>> {
        if crate::activation_trace::enabled() {
            return None;
        }
        let cache = self.gate_up_cache.as_ref()?;
        let decode = n_tokens == 1;
        let verify = verify
            && (2..=crate::speculative::MAX_VERIFY_TOKENS).contains(&n_tokens)
            && cache.full;
        (decode || verify).then_some(cache)
    }

    /// Run each selected expert over its routed tokens and accumulate the
    /// weighted outputs. Experts stay quantized.
    ///
    /// Prefill (`n_tokens > 1`) buckets tokens per expert and runs one batched
    /// matmul per expert; decode (`n_tokens == 1`) runs the `k` experts over
    /// the one row with no per-expert host round-trip.  Both live in
    /// [`crate::moe`], shared with the other MoE loaders.
    fn dispatch(
        &self,
        x2: &Tensor,
        topk_idx: &Tensor,
        weights: &Tensor,
        n_tokens: usize,
        _verify: bool,
    ) -> Result<(Tensor, Vec<u32>)> {
        let _p = prof::Phase::start(prof::Slot::Experts);
        #[cfg(feature = "cuda")]
        if n_tokens > 1 {
            if let Some(cache) = self.gate_up_dispatch(n_tokens, _verify) {
                return cache.verify(self, x2, topk_idx, weights);
            }
        }
        // A cached-experts draft row runs only what is already resident and
        // never queues uploads, so it goes before the split dispatch.
        if n_tokens == 1 && crate::moe::cached_draft() {
            return self.dispatch_cached(x2, topk_idx, weights);
        }
        if let Some(cache) = &self.device_cache {
            // A prompt stays on the host. A verification block is a decode
            // step, so it keeps the cache.
            if !crate::moe::prompt_pass(n_tokens, _verify) || crate::moe::split_prefill_on_device() {
                return self.dispatch_split(cache, x2, topk_idx, weights, n_tokens);
            }
        }
        if n_tokens == 1 {
            #[cfg(feature = "cuda")]
            if !crate::activation_trace::enabled() {
                if let Some(cache) = &self.gate_up_cache {
                    return cache.decode_row(self, x2, topk_idx, weights);
                }
            }
            #[cfg(feature = "metal")]
            if !crate::activation_trace::enabled() {
                if let Some(stacked) = &self.metal_stacked {
                    if let Some(res) = stacked.decode_row(x2, topk_idx, weights)? {
                        return Ok(res);
                    }
                }
            }
            if self.parallel_decode && !crate::activation_trace::enabled() {
                let (out, ids, _) = self.host_decode_row(x2, topk_idx, weights, None)?;
                return Ok((out, ids));
            }
            crate::moe::dispatch_decode(
                self.arch,
                &self.experts,
                &self.expert_device,
                x2,
                topk_idx,
                weights,
                self.n_expert_used,
            )
        } else {
            crate::moe::dispatch_prefill(
                self.arch,
                &self.experts,
                &self.expert_device,
                x2,
                topk_idx,
                weights,
                n_tokens,
                self.n_expert_used,
            )
        }
    }

    /// Whether [`Self::forward`] can run the shared expert inside the routed
    /// experts' own parallel section: one decode row whose routed experts all
    /// run on the CPU, as does the row itself.
    fn shared_joins_experts(&self, x2: &Tensor, verify: bool) -> bool {
        #[cfg(feature = "cuda")]
        if self.gate_up_cache.is_some() {
            return false;
        }
        let on_host = self.device_cache.is_none()
            || (crate::moe::prompt_pass(1, verify) && !crate::moe::split_prefill_on_device());
        x2.dim(0).is_ok_and(|rows| rows == 1)
            && self.parallel_decode
            && on_host
            && x2.device().is_cpu()
            && self.expert_device.is_cpu()
            && !crate::moe::cached_draft()
            && !crate::activation_trace::enabled()
    }

    /// One decode row through its routed experts on the matmul pool, and
    /// through `shared` at the same time when given (returned last).
    ///
    /// One handoff per layer instead of three per expert, the shared expert
    /// included: its three small matmuls cost more in handoffs than in work
    /// when they run on their own.  Indexed collection keeps route order.
    fn host_decode_row(
        &self,
        x2: &Tensor,
        topk_idx: &Tensor,
        weights: &Tensor,
        shared: Option<&SharedExpert>,
    ) -> Result<(Tensor, Vec<u32>, Option<Tensor>)> {
        use rayon::prelude::*;
        #[cfg(feature = "cuda")]
        if shared.is_none() {
            if let Some(cache) = &self.gate_up_cache {
                let (out, ids) = cache.decode_row(self, x2, topk_idx, weights)?;
                return Ok((out, ids, None));
            }
        }
        let mut shared_out = None;
        let (out, ids) = crate::moe::dispatch_decode_rows(
            self.arch,
            self.experts.len(),
            x2,
            topk_idx,
            weights,
            self.n_expert_used,
            |ids| {
                #[cfg(feature = "cuda")]
                if let Some(cache) = &self.gate_up_cache {
                    return cache.decode(self, ids, x2);
                }
                let x = crate::moe::on_device(x2, &self.expert_device)?;
                let run_routed = || {
                    ids.par_iter()
                        .map(|&e| self.experts[e as usize].forward(&x))
                        .collect::<Result<Vec<_>>>()
                };
                let Some(shared) = shared else {
                    return crate::simd::in_matmul_pool(run_routed);
                };
                let (routed, extra) = crate::simd::in_matmul_pool(|| {
                    rayon::join(run_routed, || shared.forward(x2, None))
                });
                shared_out = Some(extra?);
                routed
            },
        )?;
        Ok((out, ids, shared_out))
    }

    /// [`Self::dispatch`] with a VRAM expert cache: the cached experts run on
    /// the cache's device at the same time as the host runs the misses.
    fn dispatch_split(
        &self,
        cache: &DeviceCache,
        x2: &Tensor,
        topk_idx: &Tensor,
        weights: &Tensor,
        n_tokens: usize,
    ) -> Result<(Tensor, Vec<u32>)> {
        let lookup = |e: usize| cache.lookup(self.layer, e as u32);
        let split = crate::moe::SplitExperts {
            device: &cache.device,
            lookup: &lookup,
            timing: Some(&cache.timing),
            device_worker: cache.device_worker.as_deref(),
            group: Some(std::sync::Arc::new(DeviceExpert::forward_group)),
        };
        if n_tokens > 1 {
            return crate::moe::dispatch_prefill_split(
                self.arch,
                &self.experts,
                &self.expert_device,
                x2,
                topk_idx,
                weights,
                n_tokens,
                self.n_expert_used,
                &split,
            );
        }
        let parallel = self.parallel_decode && !crate::activation_trace::enabled();
        let host_fn = |x: &Tensor, ids: &[u32]| {
            let _busy = self
                .overflow_cache
                .as_ref()
                .and_then(|t2| t2.busy_guard(self.layer, ids));
            if parallel {
                use rayon::prelude::*;
                crate::simd::in_matmul_pool(|| {
                    ids.par_iter().map(|&e| self.experts[e as usize].forward(x)).collect()
                })
            } else {
                ids.iter().map(|&e| self.experts[e as usize].forward(x)).collect()
            }
        };
        if let Some(t2) = &self.overflow_cache {
            let t1_full = {
                use crate::residency::ExpertResidency as _;
                cache.pool.resident() >= cache.pool.capacity()
            };
            let t2_lookup = |e: usize| {
                let handles = self.experts.get(e).and_then(|m| m.prefetch.as_ref());
                t2.lookup_overflow(self.layer, e as u32, t1_full, handles)
            };
            let t2_split = crate::moe::SplitExperts {
                device: &t2.device,
                lookup: &t2_lookup,
                timing: Some(&t2.timing),
                device_worker: t2.device_worker.as_deref(),
                group: split.group.clone(),
            };
            return crate::moe::dispatch_decode_two_tier(
                self.arch,
                self.experts.len(),
                &self.expert_device,
                x2,
                topk_idx,
                weights,
                self.n_expert_used,
                &split,
                &t2_split,
                host_fn,
            );
        }
        crate::moe::dispatch_decode_split(
            self.arch,
            self.experts.len(),
            &self.expert_device,
            x2,
            topk_idx,
            weights,
            self.n_expert_used,
            &split,
            host_fn,
        )
    }
}

impl Moe {
    /// Whether routed expert `e` is cached for a cached-experts draft pass
    /// (see [`crate::moe::CachedDraftScope`]): resident in the VRAM expert
    /// cache when there is one; otherwise every expert on an accelerator
    /// pool, and on a host pool those whose pages are all in RAM.
    fn draft_cached(&self, e: usize) -> bool {
        #[cfg(feature = "cuda")]
        if let Some(cache) = &self.gate_up_cache {
            return cache.draft_cached(self, e);
        }
        if let Some(cache) = &self.device_cache {
            return cache.pool.contains(self.layer, e as u32)
                || self
                    .overflow_cache
                    .as_ref()
                    .is_some_and(|t2| t2.pool.contains(self.layer, e as u32));
        }
        if !self.expert_device.is_cpu() {
            // Paged expert weights are uploaded tile by tile on use, which
            // would let a draft fill and evict the weight cache.
            self.experts.get(e).is_some_and(|m| !m.is_paged())
        } else {
            crate::moe::host_expert_cached(
                self.experts.get(e).and_then(|m| m.prefetch.as_ref()),
            )
        }
    }

    /// The decode row of a cached-experts draft pass: only the cached
    /// experts run, on their fast form, and nothing is uploaded or counted
    /// as a cache hit or miss.
    fn dispatch_cached(&self, x2: &Tensor, topk_idx: &Tensor, weights: &Tensor) -> Result<(Tensor, Vec<u32>)> {
        #[cfg(feature = "cuda")]
        if let Some(cache) = &self.gate_up_cache {
            return cache.decode_cached_row(self, x2, topk_idx, weights);
        }
        if let Some(cache) = &self.device_cache {
            // Take each handle when the route is kept, so a background upload
            // that evicts the slot afterwards cannot fail the draft.
            let picked: std::cell::RefCell<Vec<(usize, Device, Arc<DeviceExpert>)>> =
                Default::default();
            let held: std::cell::RefCell<Vec<(Device, Arc<DeviceExpert>)>> = Default::default();
            let result = crate::moe::dispatch_cached_decode(
                self.arch,
                self.experts.len(),
                x2,
                topk_idx,
                weights,
                |e| {
                    if let Some(dev) = cache.pool.peek(self.layer, e as u32) {
                        picked.borrow_mut().push((e, cache.device.clone(), dev));
                        true
                    } else if let Some((dev_device, dev)) = self.overflow_cache.as_ref().and_then(|t2| {
                        t2.pool
                            .peek(self.layer, e as u32)
                            .map(|dev| (t2.device.clone(), dev))
                    }) {
                        picked.borrow_mut().push((e, dev_device, dev));
                        true
                    } else {
                        false
                    }
                },
                |e, x| {
                    let (dev_device, dev) = picked
                        .borrow()
                        .iter()
                        .find(|(p, _, _)| *p == e)
                        .map(|(_, d_dev, d)| (d_dev.clone(), d.clone()))
                        .ok_or_else(|| {
                            candle_core::Error::Msg(format!(
                                "{}: cached draft expert {e} was not selected",
                                self.arch
                            ))
                        })?;
                    let xd = crate::moe::on_device(x, &dev_device)?;
                    let out = dev.mlp.forward(&xd)?;
                    held.borrow_mut().push((dev_device, dev));
                    Ok(out)
                },
            );
            // `DeviceExpert::held_through_readback` frees evicted slots as soon
            // as our handle drops; wait for in-flight device kernels when the
            // caller kept outputs on `x2.device()` without a blocking readback.
            if !x2.device().is_cpu()
                && held.borrow().iter().any(|(d, _)| d.same_device(x2.device()))
            {
                let _ = x2.device().synchronize();
            }
            return result;
        }
        crate::moe::dispatch_cached_decode(
            self.arch,
            self.experts.len(),
            x2,
            topk_idx,
            weights,
            |e| self.draft_cached(e),
            |e, x| {
                let xe = crate::moe::on_device(x, &self.expert_device)?;
                self.experts[e].forward(&xe)
            },
        )
    }
}

// ─── Layer + model ───────────────────────────────────────────────────────────

enum FeedForward {
    Dense(Mlp),
    Moe(Moe),
}

impl FeedForward {
    /// The block's output plus the routed-expert ids this input used (empty
    /// for dense blocks) — the routing-frequency cache's input.
    fn forward(&self, xs: &Tensor, lora: Option<&LayerLora>, verify: bool) -> Result<(Tensor, Vec<u32>)> {
        match self {
            Self::Dense(m) => {
                let names = [Proj::FfnGate, Proj::FfnUp, Proj::FfnDown];
                Ok((
                    m.forward_lora(xs, Mlp::lora_deltas(lora, names))?,
                    Vec::new(),
                ))
            }
            Self::Moe(m) => m.forward(xs, lora, verify),
        }
    }
}

/// How a layer reads and updates the residual stream.
// Built once per layer at load; the size difference is irrelevant.
#[allow(clippy::large_enum_variant)]
enum Residual {
    /// `x + mixer(norm(x))`, then `x + ffn(norm(x))`.
    PreNorm {
        attn_norm: RmsNorm,
        /// `ffn_norm`, or `post_attention_norm` in the Qwen3-Next generation.
        ffn_norm: RmsNorm,
    },
    /// GLM-4's sandwich norms: each sub-block's output is normalised again
    /// before it joins the residual.
    Sandwich {
        attn_norm: RmsNorm,
        attn_post_norm: RmsNorm,
        ffn_norm: RmsNorm,
        ffn_post_norm: RmsNorm,
    },
    /// Hyper-connections over parallel streams (qwen4exp), with the
    /// optional PLE block applied to the streams first.
    Hyper {
        attn: HyperMix,
        ffn: HyperMix,
        ple: Option<Ple>,
    },
}

struct Layer {
    residual: Residual,
    mixer: Mixer,
    ffn: FeedForward,
}

impl Layer {
    fn mixer_forward(
        &self,
        state: &mut LayerState,
        h: &Tensor,
        mask: Option<&Tensor>,
        offset: usize,
        lora: Option<&LayerLora>,
    ) -> Result<Tensor> {
        match &self.mixer {
            Mixer::Attention(a) => a.forward(state, h, mask, offset, lora),
            // A DeltaNet-targeting adapter fails its load (see `lora_slots`).
            Mixer::DeltaNet(d) => d.forward(&mut state.delta, &mut state.capture, h),
        }
    }

    /// `lora`: this layer's LoRA deltas (`None` for the base model and for
    /// the MTP block).
    fn forward(
        &self,
        state: &mut LayerState,
        xs: &Tensor,
        input: &crate::native_session::LayerInput<'_>,
        lora: Option<&LayerLora>,
    ) -> Result<(Tensor, Vec<u32>)> {
        let (mask, offset) = (input.mask, input.offset);
        crate::activation_trace::position(offset);
        match &self.residual {
            Residual::PreNorm { attn_norm, ffn_norm } => {
                crate::activation_trace::record("qwen-input", xs)?;
                let h = {
                    let norm = cpu_rms_norm(attn_norm, xs)?;
                    crate::activation_trace::record("qwen-attn-norm", &norm)?;
                    self.mixer_forward(state, &norm, mask, offset, lora)?
                };
                crate::activation_trace::record("qwen-attn-out", &h)?;
                let (xs, norm) = match fused_residual_add_rms_norm(xs, &h, ffn_norm)? {
                    Some(pair) => pair,
                    None => {
                        let xs = (xs + h)?;
                        let norm = cpu_rms_norm(ffn_norm, &xs)?;
                        (xs, norm)
                    }
                };
                crate::activation_trace::record("qwen-attn-residual", &xs)?;
                let (h, routed) = {
                    crate::activation_trace::record("qwen-ffn-norm", &norm)?;
                    self.ffn.forward(&norm, lora, input.verify)?
                };
                crate::activation_trace::record("qwen-ffn-out", &h)?;
                let out = (xs + h)?;
                crate::activation_trace::record("qwen-output", &out)?;
                Ok((out, routed))
            }
            Residual::Sandwich { attn_norm, attn_post_norm, ffn_norm, ffn_post_norm } => {
                let h = self.mixer_forward(state, &cpu_rms_norm(attn_norm, xs)?, mask, offset, lora)?;
                let xs = (xs + cpu_rms_norm(attn_post_norm, &h)?)?;
                let (h, routed) = self.ffn.forward(&cpu_rms_norm(ffn_norm, &xs)?, lora, input.verify)?;
                Ok(((xs + cpu_rms_norm(ffn_post_norm, &h)?)?, routed))
            }
            Residual::Hyper { attn, ffn, ple } => {
                let res = match ple {
                    Some(p) => {
                        let _p = prof::Phase::start(prof::Slot::Ple);
                        p.forward(xs, input.tokens, &mut state.ple_conv, &mut state.capture)?
                    }
                    None => xs.clone(),
                };
                let (h, inject) = attn.mix(&res)?;
                let h = self.mixer_forward(state, &h, mask, offset, lora)?;
                let res = attn.combine(&res, &h, &inject.expect("layer mixers inject"))?;
                let (h, inject) = ffn.mix(&res)?;
                let (h, routed) = self.ffn.forward(&h, lora, input.verify)?;
                Ok((ffn.combine(&res, &h, &inject.expect("layer mixers inject"))?, routed))
            }
        }
    }

    fn forward_batch(
        &self,
        states: &mut [&mut LayerState],
        xs: &Tensor,
        offsets: &[usize],
        lora: Option<&LayerLora>,
    ) -> Result<(Tensor, Vec<u32>)> {
        let Mixer::Attention(a) = &self.mixer else {
            candle_core::bail!("batched decode is not supported for recurrent DeltaNet layers");
        };
        match &self.residual {
            Residual::PreNorm { attn_norm, ffn_norm } => {
                let norm = cpu_rms_norm(attn_norm, xs)?;
                let h = a.forward_batch(states, &norm, offsets, lora)?;
                let (xs, norm) = match fused_residual_add_rms_norm(xs, &h, ffn_norm)? {
                    Some(pair) => pair,
                    None => {
                        let xs = (xs + h)?;
                        let norm = cpu_rms_norm(ffn_norm, &xs)?;
                        (xs, norm)
                    }
                };
                // Pass `verify = true` so MoE dispatch treats this multi-row
                // batch as a decode step rather than a prompt prefill pass.
                let (h, routed) = self.ffn.forward(&norm, lora, true)?;
                Ok(((xs + h)?, routed))
            }
            Residual::Sandwich { attn_norm, attn_post_norm, ffn_norm, ffn_post_norm } => {
                let h = a.forward_batch(states, &cpu_rms_norm(attn_norm, xs)?, offsets, lora)?;
                let xs = (xs + cpu_rms_norm(attn_post_norm, &h)?)?;
                let (h, routed) = self.ffn.forward(&cpu_rms_norm(ffn_norm, &xs)?, lora, true)?;
                Ok(((xs + cpu_rms_norm(ffn_post_norm, &h)?)?, routed))
            }
            Residual::Hyper { .. } => {
                candle_core::bail!("batched decode is not supported for hyper-connection layers")
            }
        }
    }

}

/// One layer's per-session state: the KV cache (and QSA indexer state) of an
/// attention layer, or the recurrent state (and PLE conv history) of a Gated
/// DeltaNet layer.
#[derive(Clone, Default)]
pub struct LayerState {
    kv: KvCache,
    delta: Option<DeltaState>,
    /// QSA indexer raw keys and pooled block keys.
    index: QsaCache,
    /// The PLE conv's input history.
    ple_conv: Option<Tensor>,
    /// Set by [`crate::native_session::LayerStack::begin_verify`] before a
    /// speculative verification pass; filled in by the recurrent layer and read
    /// back to roll the pass back.  `None` outside such a pass (and on an
    /// attention layer, which rewinds its KV cache directly).
    capture: Option<RecurrentSnapshot>,
}

/// The final norm before the output projection.
enum HeadNorm {
    Rms(RmsNorm),
    /// The last hyper-connection mixer doubles as the output norm.
    Hyper(HyperMix),
}

/// The immutable half of a loaded model: every weight, the expert residency
/// backend and the device.  Sessions ([`ModelWeights`]) share one `Arc` of
/// it and own only their per-layer state, so a second concurrent
/// conversation costs its cache rather than a second copy of the weights —
/// on an accelerator, a second upload of the whole model.
pub struct Weights {
    /// `general.architecture`.
    arch: &'static str,
    tok_embeddings: TokenEmbedding,
    layers: Vec<Layer>,
    norm: HeadNorm,
    output: Linear,
    /// Hyper-connection streams the residual carries (1 = plain residual).
    streams: usize,
    device: Device,
    /// Executes residency for the hot set (CPU madvise today; a device slot
    /// cache later).  Built once at load from the per-expert handles.
    residency: Arc<dyn crate::residency::ExpertResidency>,
    n_expert: usize,
    /// The NextN / MTP draft block, when the file has one.
    mtp: Option<Mtp>,
    /// Resolved PLE / engram residency tier (`qwen4exp`).
    engram_residency: crate::placement::EngramResidency,
    /// The decode megakernel, when requested and the model fits it (see
    /// [`crate::megakernel`]).
    mega: Option<crate::megakernel::Plan>,
    /// CUDA Graph capture/replay for dense single-token decode.
    #[cfg(feature = "cuda")]
    cuda_graph: Option<cuda_graph::CudaDecodeGraph>,
    /// Segment-level CUDA Graph capture/replay for hybrid/MoE/HC single-token decode.
    #[cfg(feature = "cuda")]
    hybrid_cuda_graph: Option<cuda_graph::HybridCudaGraph>,
}

/// Final norm of the MTP block before the shared `output` head.
enum MtpHeadNorm {
    /// Standard models: `nextn.shared_head_norm`, or the trunk's `output_norm` when absent.
    Rms(Option<RmsNorm>),
    /// Hyper-connection models (`qwen4exp`): `nextn.hc_head_{norm,down,up}`, or the
    /// trunk's `output_hc_*` when absent.
    Hyper(Option<HyperMix>),
}

/// The NextN / MTP block a GGUF appends after the trunk (`blk.{n_layer}`;
/// GLM-4.5+, Qwen3.5/3.6, Qwen4): one more attention + FFN layer that reads a
/// token's embedding together with the trunk's final hidden state of the
/// position before it, and predicts the token after it.  Joshua uses it as a
/// speculative drafter (see [`crate::native_session::Session::mtp_draft`]).
///
/// * Standard models (`streams == 1`): row `q` is
///   `eh_proj([enorm(emb(t_q)) ‖ hnorm(h_{q-1})])` through the layer at
///   position `q`, then `shared_head_norm` and the trunk's output head.
/// * Hyper-connection models (`qwen4exp`, `streams == hc`, llama.cpp
///   `qwen4exp.cpp::graph_mtp`): `h_{q-1}` is the un-normed `hc`-stream
///   residual `[1, t, hc·n_embd]`; `hnorm` runs one RMSNorm over the full
///   `hc·n_embd` width before reshaping to `[1, t, hc, n_embd]`, `enorm(emb)`
///   broadcasts across streams, `eh_proj` projects every stream (`2·n_embd →
///   n_embd`), and the layer output (`[1, t, hc·n_embd]`) chains un-normed
///   into the next draft step while `nextn.hc_head_*` collapses it for logits.
struct Mtp {
    enorm: RmsNorm,
    /// `candle_nn::RmsNorm` so `nextn.hnorm.weight` works whether the GGUF
    /// stores it as 1D `[hc * n_embd]` or 2D `[n_embd, hc]`.
    hnorm: candle_nn::RmsNorm,
    eh_proj: Linear,
    layer: Layer,
    head_norm: MtpHeadNorm,
    streams: usize,
    /// The output projection cut down to its first [`mtp_draft_vocab`] rows,
    /// built on the first draft (see [`Weights::mtp_logits`]).
    draft_head: std::sync::OnceLock<Option<Weight>>,
}

/// Default number of vocabulary rows an MTP draft is scored over.
pub const DEFAULT_MTP_DRAFT_VOCAB: usize = 32_768;

/// How many of the vocabulary's first ids an MTP draft picks from
/// (`JOSHUA_MTP_DRAFT_VOCAB`, default [`DEFAULT_MTP_DRAFT_VOCAB`]; `0` scores
/// the whole vocabulary).
///
/// Every chained draft otherwise pays for a full-vocabulary output
/// projection — on Qwen4 (248k ids, Q6_K) that is ~18 ms of a ~125 ms CPU
/// step, so a three-token draft cost almost half a step before it was even
/// verified.  BPE vocabularies number their ids in merge order, so the first
/// ids are the common ones and a draft rarely needs the rest.  Output is
/// unchanged: the verification pass still scores the full vocabulary, so a
/// draft that missed a rare token is only rejected.
pub fn mtp_draft_vocab() -> usize {
    std::env::var("JOSHUA_MTP_DRAFT_VOCAB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_MTP_DRAFT_VOCAB)
}

/// The first `rows` rows of a CPU quantized `[vocab, hidden]` projection, or
/// `None` when the weight is not one (another device, a dequantized or
/// mapped weight) or already has no more rows than that.
fn head_prefix(w: &Weight, rows: usize) -> Result<Option<Weight>> {
    let Weight::Candle(QMatMul::QTensor(qt)) = w else {
        return Ok(None);
    };
    let (vocab, hidden) = qt.shape().dims2()?;
    // A format Joshua decodes itself (MXFP4, the i-quants) reports a
    // placeholder dtype: rebuilt from that dtype, its bytes would be read
    // as another format.
    if rows == 0 || rows >= vocab || !qt.device().is_cpu() || !crate::moe::device_decodable(qt) {
        return Ok(None);
    }
    let data = qt.data()?;
    if data.len() % vocab != 0 {
        return Ok(None);
    }
    let row_bytes = data.len() / vocab;
    let storage = candle_core::quantized::QStorage::from_data(
        std::borrow::Cow::Owned(data[..rows * row_bytes].to_vec()),
        &qt.device(),
        qt.dtype(),
    )?;
    let prefix = QTensor::new(storage, (rows, hidden))?;
    Ok(Some(Weight::Candle(QMatMul::from_qtensor(prefix)?)))
}

thread_local! {
    static LOAD_MTP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with this thread's Qwen loads reading a GGUF's NextN (MTP) block.
/// Off by default: the block is a whole extra layer (with a MoE model, its
/// own routed-expert pool), so only a caller that will draft with it pays
/// for loading it.
/// Whether the current thread's load should read a NextN (MTP) block.
///
/// Shared with the other loaders that serve architectures with one, so a
/// single [`with_mtp_block`] scope covers whichever loader runs inside it.
pub fn mtp_wanted() -> bool {
    LOAD_MTP.get()
}

pub fn with_mtp_block<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            LOAD_MTP.set(self.0);
        }
    }
    let _restore = Restore(LOAD_MTP.replace(true));
    f()
}

impl Mtp {
    /// The first NextN block, or `None` when the file has none or the load
    /// is not inside [`with_mtp_block`].
    fn load<R: Read + Seek>(
        rd: &mut Reader<R>,
        cfg: &Config,
        n_embd: usize,
        rope: &Arc<Rope>,
    ) -> Result<Option<Self>> {
        let p = format!("blk.{}", cfg.n_layer);
        if cfg.n_nextn == 0
            || !rd.has(&format!("{p}.nextn.eh_proj.weight"))
            || !LOAD_MTP.get()
        {
            return Ok(None);
        }
        let streams = cfg.hyper.unwrap_or(1);
        let hnorm_w = rd.f32_tensor(&format!("{p}.nextn.hnorm.weight"))?.flatten_all()?;
        let head_norm = match cfg.hyper {
            Some(hc) => {
                let hc_head = if rd.has(&format!("{p}.nextn.hc_head_norm.weight")) {
                    Some(HyperMix::load(rd, &format!("{p}.nextn.hc_head"), hc, n_embd, cfg.rms_eps, false)?)
                } else {
                    None
                };
                MtpHeadNorm::Hyper(hc_head)
            }
            None => MtpHeadNorm::Rms(
                rd.rms_norm_opt(&format!("{p}.nextn.shared_head_norm.weight"), cfg.rms_eps)?,
            ),
        };
        Ok(Some(Self {
            enorm: rd.rms_norm(&format!("{p}.nextn.enorm.weight"), cfg.rms_eps)?,
            hnorm: candle_nn::RmsNorm::new(hnorm_w, cfg.rms_eps),
            eh_proj: Linear {
                w: rd.qmatmul(&format!("{p}.nextn.eh_proj.weight"))?,
                b: None,
            },
            head_norm,
            layer: load_layer(rd, cfg, cfg.n_layer, n_embd, rope, false)?,
            streams,
            draft_head: std::sync::OnceLock::new(),
        }))
    }
}

/// A layer's running state at a prompt boundary (see
/// [`crate::native_session::LayerStack::checkpoint_state`]): the DeltaNet conv
/// tail and matrices and the PLE conv window.  The QSA indexer keys need no
/// copy — a forward at an earlier offset cuts them back itself (see
/// [`qwen4exp`]'s `QsaCache`).
#[derive(Clone)]
pub struct RunningState {
    delta: Option<DeltaState>,
    ple_conv: Option<Tensor>,
}

fn fork_qwen_state(
    state: &LayerState,
    keep: usize,
    device: &Device,
    headroom: usize,
) -> Result<LayerState> {
    use crate::native_session::tensor_on;
    if keep == 0 {
        return Ok(LayerState::default());
    }
    // The forward replaces the recurrent tensors and the indexer keys
    // rather than writing into them, so only the KV rows need a copy.
    let delta = match &state.delta {
        Some(d) => Some(DeltaState {
            conv: tensor_on(&d.conv, device)?,
            ssm: d.ssm.fork(device)?,
            #[cfg(feature = "cuda")]
            owner: if d.conv.device().same_device(device) {
                Arc::clone(&d.owner)
            } else {
                Arc::new(())
            },
        }),
        None => None,
    };
    Ok(LayerState {
        kv: crate::attention::fork_kv_with_headroom(&state.kv, keep, device, headroom)?,
        delta,
        index: state.index.fork(keep, device)?,
        ple_conv: state
            .ple_conv
            .as_ref()
            .map(|t| tensor_on(t, device))
            .transpose()?,
        capture: None,
    })
}

impl crate::native_session::LayerStack for Weights {
    type State = LayerState;
    type Snapshot = RecurrentSnapshot;
    type Checkpoint = RunningState;

    fn n_layers(&self) -> usize {
        self.layers.len()
    }
    fn n_expert(&self) -> usize {
        self.n_expert
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn tok_embeddings(&self) -> &TokenEmbedding {
        &self.tok_embeddings
    }
    fn residency(&self) -> &Arc<dyn crate::residency::ExpertResidency> {
        &self.residency
    }

    fn wants_tokens(&self) -> bool {
        // The PLE hash reads each token's predecessors.
        self.layers
            .iter()
            .any(|l| matches!(&l.residual, Residual::Hyper { ple: Some(_), .. }))
    }

    fn lift(&self, emb: Tensor) -> Result<Tensor> {
        if self.streams == 1 {
            return Ok(emb);
        }
        // The wide residual starts as identical copies of the embedding.
        let (b, t, n) = emb.dims3()?;
        emb.unsqueeze(2)?
            .broadcast_as((b, t, self.streams, n))?
            .reshape((b, t, self.streams * n))
    }

    fn layer(
        &self,
        l: usize,
        states: &mut [LayerState],
        xs: &Tensor,
        input: &crate::native_session::LayerInput<'_>,
    ) -> Result<(Tensor, Vec<u32>)> {
        #[cfg(feature = "cuda")]
        if let Some(hg) = &self.hybrid_cuda_graph {
            if let Some(res) = hg.decode_layer(self, l, &mut states[l], xs, input)? {
                return Ok(res);
            }
        }
        let lora = input.lora.and_then(|set| set.layer(l));
        self.layers[l].forward(&mut states[l], xs, input, lora)
    }

    fn lora_slots(&self) -> Option<crate::lora::SlotTable> {
        use crate::lora::SlotKey;
        let mut t = crate::lora::SlotTable::new(self.arch, self.layers.len(), self.device.clone());
        let add = |t: &mut crate::lora::SlotTable, l: usize, p: Proj, w: &Weight| {
            if let Some((o, i)) = w.dims() {
                t.insert(SlotKey::new(l, p), o, i);
            }
        };
        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                Mixer::Attention(a) => {
                    if self.arch == "llama" {
                        t.set_rope_permute(a.n_head, a.n_kv_head);
                    }
                    match &a.qkv {
                        Qkv::Fused { qkv, .. } => add(&mut t, l, Proj::AttnQkv, &qkv.w),
                        Qkv::Split { q, k, v } => {
                            add(&mut t, l, Proj::AttnQ, &q.w);
                            add(&mut t, l, Proj::AttnK, &k.w);
                            add(&mut t, l, Proj::AttnV, &v.w);
                        }
                    }
                    add(&mut t, l, Proj::AttnOutput, &a.o.w);
                }
                Mixer::DeltaNet(_) => t.mark_recurrent(l),
            }
            // Routed experts and routers take no delta; the shared expert
            // does.
            let mlp = match &layer.ffn {
                FeedForward::Dense(m) => Some((m, [Proj::FfnGate, Proj::FfnUp, Proj::FfnDown])),
                FeedForward::Moe(m) => m.shared.as_ref().map(|s| {
                    (
                        &s.mlp,
                        [Proj::FfnGateShexp, Proj::FfnUpShexp, Proj::FfnDownShexp],
                    )
                }),
            };
            if let Some((m, [gate, up, down])) = mlp {
                if let Some(g) = &m.gate {
                    add(&mut t, l, gate, g);
                }
                add(&mut t, l, up, &m.up);
                add(&mut t, l, down, &m.down);
            }
        }
        Some(t)
    }

    fn head(&self, xs: &Tensor) -> Result<Tensor> {
        let _p = prof::Phase::start(prof::Slot::Head);
        let normed = match &self.norm {
            HeadNorm::Rms(n) => cpu_rms_norm(n, xs)?,
            HeadNorm::Hyper(h) => h.mix(xs)?.0,
        };
        let out = self.output.forward(&normed)?.to_dtype(DType::F32);
        drop(_p);
        prof::report();
        out
    }

    fn head_greedy(&self, xs: &Tensor) -> Result<Option<crate::native_session::FusedDecodeOut>> {
        #[cfg(feature = "cuda")]
        if let Some(hg) = &self.hybrid_cuda_graph {
            return hg.head_greedy(self, xs);
        }
        let _ = xs;
        Ok(None)
    }

    fn fused_decode_greedy(
        &self,
        states: &mut [LayerState],
        xs: &Tensor,
        offset: usize,
    ) -> Result<Option<crate::native_session::FusedDecodeOut>> {
        #[cfg(feature = "cuda")]
        if let Some(cg) = &self.cuda_graph {
            return cg.decode_greedy(self, states, xs, offset);
        }
        #[cfg(feature = "cuda")]
        if let Some(hg) = &self.hybrid_cuda_graph {
            return hg.decode_greedy(self, states, xs, offset);
        }
        let _ = (states, xs, offset);
        Ok(None)
    }

    fn fused_decode(&self, states: &mut [LayerState], xs: &Tensor, offset: usize) -> Result<Option<Tensor>> {
        if let Some(mega) = &self.mega {
            let mut caches: Vec<&mut crate::attention::KvCache> =
                states.iter_mut().map(|s| &mut s.kv).collect();
            return mega.decode(&mut caches, xs, offset);
        }
        #[cfg(feature = "cuda")]
        if let Some(cg) = &self.cuda_graph {
            return cg.decode(self, states, xs, offset);
        }
        Ok(None)
    }

    fn supports_batch_decode(&self) -> bool {
        self.streams == 1
            && !self.wants_tokens()
            && self.layers.iter().all(|l| {
                matches!(
                    l.residual,
                    Residual::PreNorm { .. } | Residual::Sandwich { .. }
                ) && matches!(&l.mixer, Mixer::Attention(a) if a.qsa.is_none())
                    && !matches!(&l.ffn, FeedForward::Moe(m) if m.overflow_cache.is_some())
            })
    }

    fn layer_batch(
        &self,
        l: usize,
        states: &mut [&mut LayerState],
        xs: &Tensor,
        offsets: &[usize],
        lora: Option<&crate::lora::ActiveSet>,
    ) -> Result<(Tensor, Vec<u32>)> {
        let lora = lora.and_then(|set| set.layer(l));
        self.layers[l].forward_batch(states, xs, offsets, lora)
    }

    fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn head_norm(&self, xs: &Tensor) -> Result<Tensor> {
        match &self.norm {
            HeadNorm::Rms(n) => cpu_rms_norm(n, xs),
            HeadNorm::Hyper(h) => Ok(h.mix(xs)?.0),
        }
    }

    fn head_logits(&self, normed: &Tensor) -> Result<Tensor> {
        self.output.forward(normed)?.to_dtype(DType::F32)
    }

    fn mtp_uses_raw_seed(&self) -> bool {
        self.streams > 1
    }

    fn mtp_seed_dim(&self) -> Result<usize> {
        Ok(self.streams * self.tok_embeddings.hidden()?)
    }

    fn mtp_logits(&self, mtp_out: &Tensor) -> Result<Tensor> {
        let Some(m) = &self.mtp else {
            candle_core::bail!("qwen loader: no MTP block loaded");
        };
        let normed = match &m.head_norm {
            MtpHeadNorm::Rms(_) => mtp_out.clone(),
            MtpHeadNorm::Hyper(Some(hc_head)) => hc_head.mix(mtp_out)?.0,
            MtpHeadNorm::Hyper(None) => self.head_norm(mtp_out)?,
        };
        // A draft only needs its argmax: score it over the common ids.  A
        // biased head keeps the full projection.
        let head = match &self.output.b {
            Some(_) => None,
            None => {
                if m.draft_head.get().is_none() {
                    let built = head_prefix(&self.output.w, mtp_draft_vocab())?;
                    let _ = m.draft_head.set(built);
                }
                m.draft_head.get().and_then(Option::as_ref)
            }
        };
        match head {
            Some(w) => w.forward(&normed)?.to_dtype(DType::F32),
            None => self.head_logits(&normed),
        }
    }

    fn mtp_forward(
        &self,
        state: &mut LayerState,
        emb: &Tensor,
        seeds: &Tensor,
        input: &crate::native_session::LayerInput<'_>,
    ) -> Result<Tensor> {
        let Some(m) = &self.mtp else {
            candle_core::bail!("qwen loader: no MTP block loaded");
        };
        if m.streams > 1 {
            // llama.cpp qwen4exp.cpp::graph_mtp (#29761, #33702, #33778):
            // one RMSNorm over the full `hc * n_embd` seed vector, broadcast
            // `enorm(emb)` across streams, project every stream with `eh_proj`,
            // run the MTP layer (HyperMix + QSA full attention + FFN), and
            // return the un-normed `[b, t, hc * n_embd]` residual as the next
            // chained seed (`mtp_logits` collapses it via `nextn.hc_head_*`).
            let (b, t, n) = emb.dims3()?;
            let hc = m.streams;
            let h_norm = m.hnorm.forward(seeds)?.reshape((b, t, hc, n))?;
            let e_norm = m
                .enorm
                .forward(emb)?
                .unsqueeze(2)?
                .broadcast_as((b, t, hc, n))?;
            let eh_in = Tensor::cat(&[&e_norm, &h_norm], 3)?.reshape((b, t * hc, 2 * n))?;
            let x = m.eh_proj.forward(&eh_in)?.reshape((b, t, hc * n))?;
            let (x, _routed) = m.layer.forward(state, &x, input, None)?;
            return Ok(x);
        }
        let x = Tensor::cat(&[m.enorm.forward(emb)?, m.hnorm.forward(seeds)?], 2)?;
        let x = m.eh_proj.forward(&x)?;
        let (x, _routed) = m.layer.forward(state, &x, input, None)?;
        match &m.head_norm {
            MtpHeadNorm::Rms(Some(n)) => cpu_rms_norm(n, &x),
            MtpHeadNorm::Rms(None) => self.head_norm(&x),
            MtpHeadNorm::Hyper(_) => unreachable!("streams == 1"),
        }
    }

    fn can_truncate(&self) -> bool {
        // Only pure attention rewinds on its own.  Every other piece of running
        // state — the DeltaNet matrices, the PLE conv window, and the QSA
        // indexer keys — reaches back over nothing, so an *arbitrary* backward
        // truncate cannot serve them and must be refused rather than leave them
        // silently out of step with the KV cache.
        !self.layers.iter().any(|l| {
            matches!(l.mixer, Mixer::DeltaNet(_))
                || matches!(&l.residual, Residual::Hyper { ple: Some(_), .. })
                || matches!(&l.mixer, Mixer::Attention(a) if a.qsa.is_some())
        })
    }

    fn truncate_state(state: &mut LayerState, keep: usize) -> Result<()> {
        if keep == 0 {
            *state = LayerState::default();
            return Ok(());
        }
        crate::attention::truncate_kv(&mut state.kv, keep);
        state.index.truncate(keep)?;
        Ok(())
    }

    fn begin_verify(state: &mut LayerState) {
        // Arm unconditionally: before the very first forward `state.delta` is
        // still `None`, and keying the arm off it would leave that first
        // verification pass with nothing to roll back to.  An attention layer
        // never fills the capture, so `snapshot_state` still reports nothing
        // for it and the checkpoint stays layer-aligned.
        state.capture = Some(RecurrentSnapshot::default());
    }

    fn clear_verify(state: &mut LayerState) {
        state.capture = None;
    }

    fn snapshot_state(state: &LayerState) -> Option<RecurrentSnapshot> {
        // An unarmed (or attention) layer reports nothing, so the session's
        // checkpoint stays layer-aligned with `None` there.
        state.capture.clone()
    }

    fn restore_state(
        state: &mut LayerState,
        snap: RecurrentSnapshot,
        retained: usize,
    ) -> Result<()> {
        // A recurrent layer rewinds its delta-rule matrices; a PLE layer rewinds
        // its conv window.  A layer with neither (pure attention) has nothing
        // here and its KV cache was already truncated.
        snap.replay(&mut state.delta, retained)?;
        snap.replay_ple(&mut state.ple_conv, retained)
    }

    fn can_rewind(&self) -> bool {
        // Every layer either rewinds its append-only state on its own or
        // snapshots its running state before a verification pass and replays
        // the retained prefix out of it (`restore_state`): the DeltaNet
        // matrices, the PLE conv window and the QSA indexer keys all qualify.
        true
    }

    fn checkpoint_state(state: &LayerState) -> Option<RunningState> {
        (state.delta.is_some() || state.ple_conv.is_some()).then(|| RunningState {
            delta: state.delta.clone(),
            ple_conv: state.ple_conv.clone(),
        })
    }

    fn restore_checkpoint(state: &mut LayerState, checkpoint: &RunningState) -> Result<()> {
        state.delta = checkpoint.delta.clone();
        state.ple_conv = checkpoint.ple_conv.clone();
        Ok(())
    }

    fn fork_state(state: &LayerState, keep: usize, device: &Device) -> Result<LayerState> {
        fork_qwen_state(state, keep, device, 0)
    }

    fn fork_state_for_restore(
        state: &LayerState,
        keep: usize,
        device: &Device,
    ) -> Result<LayerState> {
        fork_qwen_state(
            state,
            keep,
            device,
            crate::attention::restore_headroom(keep),
        )
    }

    fn state_bytes(state: &LayerState) -> u64 {
        use crate::attention::tensor_bytes;
        crate::attention::kv_bytes(&state.kv)
            + state.delta.as_ref().map_or(0, |d| {
                tensor_bytes(&d.conv) + d.ssm.bytes()
            })
            + state.index.bytes()
            + state.ple_conv.as_ref().map_or(0, tensor_bytes)
    }

    fn kv_cache_type(state: &LayerState) -> Option<crate::kv_compress::KvCacheType> {
        state.kv.as_ref().map(|c| c.cache_type())
    }
}

/// A quantized Qwen-family model loaded from GGUF: one session over shared
/// [`Weights`].
pub type ModelWeights = crate::native_session::Session<Weights>;

/// Slice a 3-D expert tensor `[n_expert, out, in]` into per-expert [`Weight`]s
/// plus an optional prefetch handle for the expert's bytes in the mapping.
///
/// Preferred paths point each expert at its own bytes **without reading or
/// copying anything**: on Metal via a no-copy buffer at the expert's file
/// offset, on CPU via a borrowed slice of the mapping.  Either way an expert
/// costs a pointer and a length until tokens actually route to it.  The
/// fallback (no mapping, or a tensor that cannot be borrowed) reads the whole
/// tensor and copies per-expert slices onto the device.
/// One routed expert's weight plus, when it is borrowed from the mapping,
/// the handle that can prefetch its byte range.
type ExpertPart = (Weight, Option<Arc<dyn crate::mmap_tensor::MmapPrefetch>>);

fn split_experts<R: Read + Seek>(
    rd: &mut Reader<R>,
    name: &str,
    n_expert: usize,
) -> Result<Vec<ExpertPart>> {
    // Raw-format routed experts (IQ4_XS, IQ3_S, MXFP4, … in Unsloth dynamic
    // quants): borrow each expert slice directly from the mapping on CPU and
    // decode inside the matmul, matching `quantized_deepseek2` / `nemotron`.
    if let Some(dtype) = rd.raw_dtype(name) {
        let expert_device = rd.expert_device.clone();
        let split = crate::with_raw_block!(dtype, B => {
            rd.src.split_raw_experts::<B>(name, &expert_device, n_expert)
        })
        .flatten();
        if let Some(experts) = split {
            return experts?
                .into_iter()
                .map(|b| Ok((Weight::Candle(QMatMul::from_qtensor(b.tensor)?), b.prefetch)))
                .collect();
        }
    }
    let et = rd.expert_tensor(name, n_expert)?;
    let host_experts = rd.expert_device.is_cpu();
    let candle = |qt: QTensor| -> Result<Weight> { Ok(Weight::Candle(QMatMul::from_qtensor(qt)?)) };
    let shard_mmap = rd.src.shard_content_and_mmap(name).1.cloned();

    // Host-resident experts with a mapping: borrow each expert's slice of the
    // mapping (see `ExpertTensor::borrow_host`).  On an accelerator this is
    // the `ExpertPlacement::Host` layout: dense set on the device, experts in
    // host RAM, activations hopping across in `Moe::dispatch`.
    if host_experts {
        if let Some(mmap) = shard_mmap.as_ref() {
            if let Some(borrowed) = et.borrow_host(mmap)? {
                return borrowed
                    .into_iter()
                    .map(|b| Ok((candle(b.tensor)?, b.prefetch)))
                    .collect();
            }
        }
    }

    // Zero-copy Metal path: each expert is a byte range inside the shared
    // no-copy buffer.  No reads, no uploads.
    if !host_experts {
        let (zc, ct) = rd.zc_for(name);
        if let (Some(per_bytes), Some(zc), Some(info)) =
            (et.bytes_per_expert(), zc, ct.tensor_infos.get(name))
        {
            let [out, inn] = [et.expert_shape().0, et.expert_shape().1];
            let mut experts = Vec::with_capacity(n_expert);
            for e in 0..n_expert {
                experts.push((
                    Weight::Zc(Arc::new(ZcWeight::expert(
                        zc,
                        info,
                        ct.tensor_data_offset,
                        [out, inn],
                        e * per_bytes,
                    )?)),
                    None, // Metal no-copy buffers have no pages to advise.
                ));
            }
            return Ok(experts);
        }
    }

    // GPU paging path: keep each expert's quantized block compressed in the
    // mmap and upload it to the device on demand through the bounded cache,
    // instead of copying every expert up front.  Only applies to shard 0
    // (`WeightCache` binds the primary mmap).
    if !host_experts && rd.src.extra_shard_index(name).is_none() {
        if let (Some(per_bytes), Some(cache)) = (et.bytes_per_expert(), rd.gpu_cache.clone()) {
            let (out, inn) = et.expert_shape();
            let mut paged = Vec::with_capacity(n_expert);
            for e in 0..n_expert {
                match cache.weight(et.base() + e * per_bytes, out, inn, et.dtype()) {
                    Ok(p) => paged.push((Weight::Paged(Arc::new(p)), None)),
                    Err(_) => {
                        paged.clear();
                        break;
                    }
                }
            }
            if paged.len() == n_expert {
                return Ok(paged);
            }
        }
    }

    // Device-resident experts with a mapping: upload each expert straight
    // from its bytes in the mapping (see `ExpertTensor::upload_from_mmap`).
    if !host_experts {
        if let Some(mmap) = shard_mmap.as_ref() {
            if let Some(uploaded) = et.upload_from_mmap(mmap, &rd.expert_device)? {
                return uploaded.into_iter().map(|qt| Ok((candle(qt)?, None))).collect();
            }
        }
    }

    // No mapping (streamed load) or a tensor that cannot be sliced.
    let expert_device = rd.expert_device.clone();
    rd.src
        .read_expert_slices(name, &et, &expert_device)?
        .into_iter()
        .map(|qt| Ok((candle(qt)?, None)))
        .collect()
}

const MAX_CACHED_ROUTES: usize = 8;

/// Check the merged header before assigning an automatic budget. The loader
/// still validates the actual tensor shapes and slot size before uploading.
/// Whether a GGUF header has at least one MoE layer whose routed projections
/// can all be uploaded as a whole-expert VRAM cache slot on `device`.
pub(crate) fn supports_whole_expert_cache(
    header: &crate::gguf_ext::GgufHeader,
    device: &Device,
) -> bool {
    supports_whole_expert_cache_on(header, device.is_metal())
}

fn supports_whole_expert_cache_on(header: &crate::gguf_ext::GgufHeader, is_metal: bool) -> bool {
    use candle_core::quantized::GgmlDType;
    let uploadable = |name: &str| {
        header
            .tensors
            .get(name)
            .and_then(|t| match t.dtype {
                // Kept off candle's CPU loader, but a mapped IQ2_XXS expert is
                // held as `GgmlDType::Iq2Xxs` storage and is admitted to the
                // cache on backends whose `QStorage::from_data` supports it.
                crate::iq2xxs::GGML_TYPE_IQ2_XXS => Some(GgmlDType::Iq2Xxs),
                id => crate::gguf_ext::ggml_dtype_from_id(id),
            })
            .is_some_and(|d| {
                !matches!(d, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
                    && crate::moe::device_supports_quantized_dtype(d, is_metal)
            })
    };
    header.tensors.keys().any(|name| {
        if let Some(prefix) = name.strip_suffix(".ffn_up_exps.weight") {
            let gate_name = format!("{prefix}.ffn_gate_exps.weight");
            let down_name = format!("{prefix}.ffn_down_exps.weight");
            let gate_ok = !header.tensors.contains_key(&gate_name) || uploadable(&gate_name);
            return gate_ok && uploadable(name) && uploadable(&down_name);
        }
        if let Some(prefix) = name.strip_suffix(".ffn_up.0.weight") {
            let gate_name = format!("{prefix}.ffn_gate.0.weight");
            let down_name = format!("{prefix}.ffn_down.0.weight");
            let gate_ok = !header.tensors.contains_key(&gate_name) || uploadable(&gate_name);
            return gate_ok && uploadable(name) && uploadable(&down_name);
        }
        false
    })
}

/// Quantized formats supported by the CUDA routed MoE `Q8_1` `dp4a` kernels
/// (`vendor/candle-kernels/src/quantized.cu`). Shared between header-level
/// auto-placement planning and runtime `GateUpCache::new`.
pub(super) fn is_routed_cuda_dtype(dt: candle_core::quantized::GgmlDType) -> bool {
    use candle_core::quantized::GgmlDType;
    matches!(
        dt,
        GgmlDType::Q4K
            | GgmlDType::Q5K
            | GgmlDType::Q6K
            | GgmlDType::Q2K
            | GgmlDType::Q3K
            | GgmlDType::Q8_0
    )
}

pub(crate) fn supports_gate_up_cache(header: &crate::gguf_ext::GgufHeader) -> bool {
    let arch = header.architecture();
    let meta = Meta::new(&header.metadata, arch.as_deref().unwrap_or("qwen4exp"));
    let routes = meta.u32_or("expert_used_count", 0) as usize;
    (2..=MAX_CACHED_ROUTES).contains(&routes)
        && header.tensors.iter().all(|(name, tensor)| {
            if !crate::moe::is_routed_expert(name) {
                return true;
            }
            crate::gguf_ext::ggml_dtype_from_id(tensor.dtype).is_some_and(is_routed_cuda_dtype)
        })
}

/// Attach either the fused CUDA [`cuda::GateUpCache`] (when eligible and
/// mmap-backed) or the generic whole-expert cache on `target_cache_device`.
/// Keeping the whole-expert fallback independent of `try_fused_cuda` ensures
/// non-fused uploadable formats (e.g. `Q4_0`) and streamed loads still honour
/// a positive VRAM cache budget instead of dropping every expert to CPU.
#[allow(clippy::too_many_arguments)]
fn attach_host_expert_cache(
    layers: &mut [Layer],
    device: &Device,
    target_cache_device: &Device,
    budget: u64,
    try_fused_cuda: bool,
    can_whole_expert_cache: bool,
    cpu: crate::residency::CpuResidency,
) -> Arc<dyn crate::residency::ExpertResidency> {
    #[cfg(feature = "cuda")]
    let cpu = if try_fused_cuda {
        match cuda::try_attach(layers, device, budget, cpu) {
            Ok(res) => return res,
            Err(cpu) => cpu,
        }
    } else {
        cpu
    };
    #[cfg(not(feature = "cuda"))]
    let _ = (device, try_fused_cuda);
    if can_whole_expert_cache {
        if let Some((pool, uploader)) =
            attach_device_cache(layers, target_cache_device, budget, None)
        {
            return Arc::new(crate::residency::CompositeResidency::with_device_pool(
                cpu, pool, uploader,
            ));
        }
    }
    Arc::new(cpu)
}

fn load_per_expert<R: Read + Seek>(
    rd: &mut Reader<R>,
    p: &str,
    stem: &str,
    n_expert: usize,
) -> Result<Vec<ExpertPart>> {
    let host_experts = rd.expert_device.is_cpu();
    let mut out = Vec::with_capacity(n_expert);
    for e in 0..n_expert {
        let name = format!("{p}.{stem}.{e}.weight");
        if host_experts {
            let (qt, prefetch) = rd.src.qtensor_on_cpu_with_prefetch(&name)?;
            out.push((Weight::Candle(QMatMul::from_qtensor(qt)?), prefetch));
        } else {
            out.push((rd.qmatmul(&name)?, None));
        }
    }
    Ok(out)
}

fn load_moe<R: Read + Seek>(rd: &mut Reader<R>, p: &str, cfg: &Config) -> Result<Moe> {
    let gate_t = rd
        .f32_tensor(&format!("{p}.ffn_gate_inp.weight"))? // [n_expert, n_embd]
        .t()?
        .contiguous()?; // [n_embd, n_expert]

    if rd.has(&format!("{p}.ffn_gate_up_exps.weight")) {
        candle_core::bail!(
            "{}: fused `ffn_gate_up_exps` expert tensors are not supported; \
             convert without --fuse-gate-up-exps",
            rd.arch
        );
    }
    let (gate_exps, up_exps, down_exps) = if rd.has(&format!("{p}.ffn_gate_exps.weight")) {
        (
            split_experts(rd, &format!("{p}.ffn_gate_exps.weight"), cfg.n_expert)?,
            split_experts(rd, &format!("{p}.ffn_up_exps.weight"), cfg.n_expert)?,
            split_experts(rd, &format!("{p}.ffn_down_exps.weight"), cfg.n_expert)?,
        )
    } else if rd.has(&format!("{p}.ffn_gate.0.weight")) {
        (
            load_per_expert(rd, p, "ffn_gate", cfg.n_expert)?,
            load_per_expert(rd, p, "ffn_up", cfg.n_expert)?,
            load_per_expert(rd, p, "ffn_down", cfg.n_expert)?,
        )
    } else {
        candle_core::bail!(
            "{}: MoE layer `{p}` has neither stacked `ffn_gate_exps.weight` nor per-expert `ffn_gate.0.weight`",
            rd.arch
        );
    };
    let experts: Vec<Mlp> = gate_exps
        .into_iter()
        .zip(up_exps)
        .zip(down_exps)
        .map(|((gate, up), down)| Mlp {
            gate: Some(gate.0),
            up: up.0,
            down: down.0,
            prefetch: crate::residency::ExpertHandles::from_parts(gate.1, up.1, down.1),
        })
        .collect();

    let layer = p
        .rsplit('.')
        .next()
        .and_then(|id| id.parse::<u32>().ok())
        .unwrap_or(0);

    let shared = if rd.has(&format!("{p}.ffn_up_shexp.weight")) {
        let gate = rd
            .f32_opt(&format!("{p}.ffn_gate_inp_shexp.weight"))?
            .map(|g| g.flatten_all()?.unsqueeze(1))
            .transpose()?;
        Some(SharedExpert { mlp: Mlp::load(rd, p, "_shexp")?, gate })
    } else {
        None
    };

    // Q4_K_M's three stacked projections use Joshua's row pool on x86.
    // Keep Candle fallbacks and device work serial; with a VRAM expert cache
    // the pool runs only the host misses.
    let pooled = |w: &Weight| {
        use candle_core::quantized::GgmlDType;
        matches!(w, Weight::Candle(QMatMul::QTensor(q))
            if matches!(q.dtype(), GgmlDType::Q4K | GgmlDType::Q6K))
    };
    let parallel_decode = cfg!(target_arch = "x86_64")
        && rd.expert_device.is_cpu()
        && cfg.n_expert_used > 1
        && experts.first().is_some_and(|m| {
            m.gate.as_ref().is_some_and(pooled) && pooled(&m.up) && pooled(&m.down)
        })
        && crate::simd::pool_threads() > 1;

    #[cfg(feature = "metal")]
    let metal_stacked = if rd.expert_device.is_metal() {
        metal::MetalStackedExperts::from_experts(&experts)
    } else {
        None
    };

    Ok(Moe {
        gate_t,
        gate_bias: rd.f32_opt(&format!("{p}.exp_probs_b.bias"))?,
        gating: cfg.gating,
        experts,
        parallel_decode,
        #[cfg(feature = "cuda")]
        gate_up_cache: None,
        #[cfg(feature = "metal")]
        metal_stacked,
        shared,
        n_expert_used: cfg.n_expert_used,
        weights_norm: cfg.expert_weights_norm,
        weights_scale: cfg.expert_weights_scale,
        layer,
        arch: rd.arch,
        expert_device: rd.expert_device.clone(),
        device_cache: None,
        overflow_cache: None,
        cache_aware: Default::default(),
    })
}

impl Weights {
    /// CUDA graph attachment, replay, and capture-launch counts for this weight set.
    ///
    /// `(attached, replays, captures)`: `attached` is true when either the dense
    /// or the hybrid CUDA graph captured its state; `replays` counts launches of
    /// an already-captured graph; `captures` counts successful graph launches
    /// that happen directly after capture (for example when the key changes at
    /// an attention split boundary).
    pub(crate) fn cuda_graph_status(&self) -> (bool, usize, usize) {
        #[cfg(feature = "cuda")]
        {
            let dense = self.cuda_graph.as_ref();
            let hybrid = self.hybrid_cuda_graph.as_ref();
            let replays = dense.map_or(0, |g| g.replays()) + hybrid.map_or(0, |g| g.replays());
            let captures = dense.map_or(0, |g| g.captures()) + hybrid.map_or(0, |g| g.captures());
            (dense.is_some() || hybrid.is_some(), replays, captures)
        }
        #[cfg(not(feature = "cuda"))]
        {
            (false, 0, 0)
        }
    }

    /// Attach the decode megakernel when `JOSHUA_MEGAKERNEL` asks for it and
    /// the model fits it; otherwise say why and keep the layer-by-layer path.
    #[cfg_attr(not(feature = "sycl"), allow(unused_mut))]
    fn with_megakernel(mut self) -> Self {
        #[cfg(feature = "cuda")]
        {
            self.cuda_graph = cuda_graph::CudaDecodeGraph::try_new(&self);
            if self.cuda_graph.is_none() {
                self.hybrid_cuda_graph = cuda_graph::HybridCudaGraph::try_new(&self);
            }
        }
        if !crate::megakernel::requested() {
            return self;
        }
        #[cfg(feature = "sycl")]
        match mega_spec::build(&self) {
            Ok(plan) => {
                eprintln!(
                    "megakernel: fused decode on (SYCL, {} layers, {} work-groups)",
                    self.layers.len(),
                    plan.groups()
                );
                self.mega = Some(plan);
            }
            Err(e) => eprintln!("megakernel: not used: {e}"),
        }
        #[cfg(not(feature = "sycl"))]
        eprintln!("megakernel: not used: this build has no SYCL backend");
        self
    }
}

/// The megakernel's description of a Qwen-family model: dense pre-norm
/// attention layers (optional Q/K/V biases and per-head Q/K norms) with a
/// SwiGLU MLP, every weight a device-resident candle tensor.
#[cfg(feature = "sycl")]
mod mega_spec {
    use super::*;
    use candle_core::bail;
    use candle_core::sycl_backend::mega::{weight_supported, DecodePlan, LayerSpec, ModelSpec, RowRange};

    fn qm<'a>(w: &'a Weight, what: &str) -> Result<&'a QMatMul> {
        match w {
            Weight::Candle(q) if weight_supported(q) => Ok(q),
            Weight::Candle(_) => bail!("{what}: weight format or placement not supported"),
            _ => bail!("{what}: not a device-resident candle weight"),
        }
    }

    fn all(w: &Weight, what: &str) -> Result<RowRange> {
        RowRange::all(qm(w, what)?)
    }

    fn check_eps(norm: &RmsNorm, eps: f64, what: &str) -> Result<()> {
        if norm.eps() != eps {
            bail!("{what}: RMSNorm eps {} differs from the model's {eps}", norm.eps());
        }
        Ok(())
    }

    pub(super) fn build(w: &Weights) -> Result<crate::megakernel::Plan> {
        if !w.device.is_sycl() {
            bail!("the model device is not SYCL");
        }
        if !candle_core::sycl_backend::kernels::native_enabled() {
            bail!("native SYCL kernels are off (JOSHUA_SYCL_NATIVE=0)");
        }
        if !DecodePlan::available() {
            bail!("the SYCL bridge has no megakernel; rebuild it from this tree");
        }
        if w.streams != 1 {
            bail!("hyper-connection residual streams");
        }
        let HeadNorm::Rms(out_norm) = &w.norm else {
            bail!("hyper-connection output norm");
        };
        let eps = out_norm.eps();
        let hidden = out_norm.weight().dim(0)?;
        let mut rope: Option<Arc<Rope>> = None;
        let mut heads: Option<(usize, usize, usize, f64)> = None;
        let mut ffn = None;
        let mut layers = Vec::with_capacity(w.layers.len());
        for (l, layer) in w.layers.iter().enumerate() {
            let Residual::PreNorm { attn_norm, ffn_norm } = &layer.residual else {
                bail!("layer {l}: not a plain pre-norm residual");
            };
            let Mixer::Attention(a) = &layer.mixer else {
                bail!("layer {l}: Gated DeltaNet layer");
            };
            if a.qsa.is_some() || a.gated {
                bail!("layer {l}: block-sparse or gated attention");
            }
            let FeedForward::Dense(mlp) = &layer.ffn else {
                bail!("layer {l}: MoE feed-forward");
            };
            match &rope {
                None => rope = Some(a.rope.clone()),
                Some(r) if Arc::ptr_eq(r, &a.rope) => {}
                Some(_) => bail!("layer {l}: per-layer RoPE tables"),
            }
            let shape = (a.n_head, a.n_kv_head, a.head_dim, a.scale);
            match heads {
                None => heads = Some(shape),
                Some(h) if h == shape => {}
                Some(_) => bail!("layer {l}: per-layer attention shapes"),
            }
            check_eps(attn_norm, eps, "attention norm")?;
            check_eps(ffn_norm, eps, "ffn norm")?;
            for n in [&a.q_norm, &a.k_norm].into_iter().flatten() {
                check_eps(n, eps, "q/k norm")?;
            }
            let (q, k, v, q_bias, k_bias, v_bias) = match &a.qkv {
                Qkv::Fused { qkv, q_dim, k_dim, v_dim } => {
                    let m = qm(&qkv.w, "attn_qkv")?;
                    let part = |t: &Option<Tensor>, at: usize, n: usize| -> Result<Option<Tensor>> {
                        t.as_ref().map(|b| b.narrow(0, at, n)).transpose()
                    };
                    (
                        RowRange::slice(m, 0, *q_dim),
                        RowRange::slice(m, *q_dim, *k_dim),
                        RowRange::slice(m, q_dim + k_dim, *v_dim),
                        part(&qkv.b, 0, *q_dim)?,
                        part(&qkv.b, *q_dim, *k_dim)?,
                        part(&qkv.b, q_dim + k_dim, *v_dim)?,
                    )
                }
                Qkv::Split { q, k, v } => (
                    all(&q.w, "attn_q")?,
                    all(&k.w, "attn_k")?,
                    all(&v.w, "attn_v")?,
                    q.b.clone(),
                    k.b.clone(),
                    v.b.clone(),
                ),
            };
            let (gate, up) = match &mlp.gate {
                Some(g) => (all(g, "ffn_gate")?, all(&mlp.up, "ffn_up")?),
                None => {
                    let m = qm(&mlp.up, "ffn_up")?;
                    let half = RowRange::all(m)?.rows / 2;
                    (RowRange::slice(m, 0, half), RowRange::slice(m, half, half))
                }
            };
            match ffn {
                None => ffn = Some(gate.rows),
                Some(f) if f == gate.rows => {}
                Some(_) => bail!("layer {l}: per-layer FFN widths"),
            }
            layers.push(LayerSpec {
                attn_norm: attn_norm.weight().clone(),
                ffn_norm: ffn_norm.weight().clone(),
                q,
                k,
                v,
                q_bias,
                k_bias,
                v_bias,
                q_norm: a.q_norm.as_ref().map(|n| n.weight().clone()),
                k_norm: a.k_norm.as_ref().map(|n| n.weight().clone()),
                o: all(&a.o.w, "attn_output")?,
                o_bias: a.o.b.clone(),
                gate,
                up,
                down: all(&mlp.down, "ffn_down")?,
            });
        }
        let (Some(rope), Some((n_head, n_kv_head, head_dim, scale)), Some(ffn)) = (rope, heads, ffn) else {
            bail!("no layers");
        };
        let (cos, sin) = rope.tables();
        let out = all(&w.output.w, "output")?;
        let spec = ModelSpec {
            hidden,
            n_head,
            n_kv_head,
            head_dim,
            n_rot: rope.n_rot()?,
            neox: rope.style() == RopeStyle::Neox,
            ffn,
            vocab: out.rows,
            rms_eps: eps as f32,
            attn_scale: scale as f32,
            cos: cos.clone(),
            sin: sin.clone(),
            out_norm: out_norm.weight().clone(),
            out,
            out_bias: w.output.b.clone(),
        };
        let plan = DecodePlan::new(&w.device, spec, layers, crate::megakernel::groups())?;
        Ok(crate::megakernel::Plan::sycl(plan))
    }
}

impl ModelWeights {
    /// Load a Qwen-family GGUF (see [`ARCHES`]).
    pub fn from_gguf<R: Read + Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
    ) -> Result<Self> {
        Self::from_gguf_mmap(ct, reader, device, None)
    }

    /// Load with weights borrowed in place from `mmap` where possible.
    ///
    /// Without a mapping every tensor is copied onto the heap and the whole
    /// model must fit in RAM.  With one, weights are referenced directly in
    /// the page cache and fault in on demand.  The routed experts go to
    /// `device` too; see [`ModelWeights::from_gguf_mmap_placed`] to keep them
    /// in host RAM on an accelerator.
    pub fn from_gguf_mmap<R: Read + Seek>(
        ct: gguf_file::Content,
        reader: &mut R,
        device: &Device,
        mmap: Option<Arc<memmap2::Mmap>>,
    ) -> Result<Self> {
        Self::from_gguf_mmap_placed(ct, None, reader, device, device, mmap, None)
    }

    /// [`ModelWeights::from_gguf_mmap`] with an explicit device for the routed
    /// experts.
    ///
    /// The dense set always goes to `device`.  With `expert_device` the CPU
    /// on an accelerator model, the routed-expert pool stays in host RAM —
    /// borrowed in place from `mmap` (or read onto the heap without one) and
    /// run through the CPU expert kernels, with the MoE block's activations
    /// hopping across the bus once per layer.  That is the layout for a
    /// model larger than the device's memory (see
    /// [`crate::placement::ExpertPlacement`]).  Any other `expert_device`
    /// must equal `device`.
    ///
    /// `raw` is the header with raw dtype ids (see [`crate::gguf_ext`]); it
    /// carries the tensors in formats candle cannot name (Q1_0, Q2_0, …),
    /// which are absent from `ct`.
    pub fn from_gguf_mmap_placed<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<GgufHeader>,
        reader: &mut R,
        device: &Device,
        expert_device: &Device,
        mmap: Option<Arc<memmap2::Mmap>>,
        device_expert_cache_bytes: Option<u64>,
    ) -> Result<Self> {
        Self::from_gguf_mmap_placed_with_engram(
            ct,
            raw,
            reader,
            device,
            expert_device,
            mmap,
            device_expert_cache_bytes,
            crate::placement::EngramTier::Auto,
        )
    }

    /// [`ModelWeights::from_gguf_mmap_placed`] plus the `--engram-tier` policy
    /// controlling whether `qwen4exp`'s CPU-mmap PLE table is prefetched into
    /// RAM at load or demand-paged from storage.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_mmap_placed_with_engram<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<GgufHeader>,
        reader: &mut R,
        device: &Device,
        expert_device: &Device,
        mmap: Option<Arc<memmap2::Mmap>>,
        device_expert_cache_bytes: Option<u64>,
        engram_tier: crate::placement::EngramTier,
    ) -> Result<Self> {
        Self::from_gguf_mmap_placed_with_shards(
            ct,
            raw,
            reader,
            device,
            expert_device,
            mmap,
            device_expert_cache_bytes,
            engram_tier,
            Vec::new(),
        )
    }

    /// [`ModelWeights::from_gguf_mmap_placed_with_engram`] plus additional
    /// split GGUF shards and/or an explicit `--ple` engram sidecar.
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_mmap_placed_with_shards<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<GgufHeader>,
        reader: &mut R,
        device: &Device,
        expert_device: &Device,
        mmap: Option<Arc<memmap2::Mmap>>,
        device_expert_cache_bytes: Option<u64>,
        engram_tier: crate::placement::EngramTier,
        extra_shards: Vec<crate::tensor_source::ExtraShard>,
    ) -> Result<Self> {
        Self::from_gguf_mmap_placed_with_cache_device(
            ct,
            raw,
            reader,
            device,
            expert_device,
            mmap,
            device_expert_cache_bytes,
            None,
            engram_tier,
            extra_shards,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_mmap_placed_with_cache_device<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<GgufHeader>,
        reader: &mut R,
        device: &Device,
        expert_device: &Device,
        mmap: Option<Arc<memmap2::Mmap>>,
        device_expert_cache_bytes: Option<u64>,
        cache_device: Option<&Device>,
        engram_tier: crate::placement::EngramTier,
        extra_shards: Vec<crate::tensor_source::ExtraShard>,
    ) -> Result<Self> {
        Self::from_gguf_mmap_placed_with_cache_devices(
            ct,
            raw,
            reader,
            device,
            expert_device,
            mmap,
            device_expert_cache_bytes,
            cache_device,
            None,
            engram_tier,
            extra_shards,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_mmap_placed_with_cache_devices<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<GgufHeader>,
        reader: &mut R,
        device: &Device,
        expert_device: &Device,
        mmap: Option<Arc<memmap2::Mmap>>,
        device_expert_cache_bytes: Option<u64>,
        cache_device: Option<&Device>,
        overflow_cache: Option<(&Device, u64)>,
        engram_tier: crate::placement::EngramTier,
        extra_shards: Vec<crate::tensor_source::ExtraShard>,
    ) -> Result<Self> {
        let spec = overflow_cache.map(|(d, budget_bytes)| crate::model::OverflowCacheSpec {
            device: d.clone(),
            budget_bytes,
            tier_order: crate::placement::OverflowTierOrder::Auto,
            drop_host_pages: false,
            skip_probe: false,
        });
        Self::from_gguf_mmap_placed_with_overflow_spec(
            ct,
            raw,
            reader,
            device,
            expert_device,
            mmap,
            None,
            device_expert_cache_bytes,
            cache_device,
            spec.as_ref(),
            engram_tier,
            extra_shards,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_mmap_placed_with_overflow_spec<R: Read + Seek>(
        ct: gguf_file::Content,
        raw: Option<GgufHeader>,
        reader: &mut R,
        device: &Device,
        expert_device: &Device,
        mmap: Option<Arc<memmap2::Mmap>>,
        file: Option<Arc<std::fs::File>>,
        device_expert_cache_bytes: Option<u64>,
        cache_device: Option<&Device>,
        overflow_cache: Option<&crate::model::OverflowCacheSpec>,
        engram_tier: crate::placement::EngramTier,
        extra_shards: Vec<crate::tensor_source::ExtraShard>,
    ) -> Result<Self> {
        let parts = load_parts(
            ct,
            raw,
            reader,
            device,
            expert_device,
            mmap,
            file,
            device_expert_cache_bytes,
            cache_device,
            overflow_cache,
            engram_tier,
            extra_shards,
            None,
        )?;
        Ok(Self::from_weights(
            Weights {
                arch: parts.arch,
                tok_embeddings: parts.tok_embeddings.expect("full-model embedding"),
                layers: parts.layers,
                norm: parts.norm.expect("full-model norm"),
                output: parts.output.expect("full-model head"),
                streams: parts.streams,
                device: device.clone(),
                residency: parts.residency,
                n_expert: parts.n_expert,
                mtp: parts.mtp,
                engram_residency: parts.engram_residency,
                mega: None,
                #[cfg(feature = "cuda")]
                cuda_graph: None,
                #[cfg(feature = "cuda")]
                hybrid_cuda_graph: None,
            }
            .with_megakernel(),
        ))
    }

    /// Phase timing of the whole-expert cache's split dispatches, when the
    /// model has that cache.
    pub(crate) fn split_timing(&self) -> Option<crate::moe::SplitTimingReport> {
        self.weights().layers.iter().find_map(|l| match &l.ffn {
            FeedForward::Moe(moe) => moe.device_cache.as_ref().map(|c| c.timing.report()),
            FeedForward::Dense(_) => None,
        })
    }

    /// Set this model's cache-aware routing (every routed block, the MTP
    /// block's included).  Sessions derived from it share the setting.
    pub(crate) fn set_cache_aware_routing(&self, setting: Option<crate::moe::cache_aware::CacheAwareRouting>) {
        let w = self.weights();
        for layer in w.layers.iter().chain(w.mtp.as_ref().map(|m| &m.layer)) {
            if let FeedForward::Moe(moe) = &layer.ffn {
                moe.cache_aware.set(setting);
            }
        }
    }

    pub(crate) fn device_expert_cache(&self) -> Option<crate::residency::DeviceCacheReport> {
        self.weights().layers.iter().find_map(|l| match &l.ffn {
            FeedForward::Moe(moe) => {
                #[cfg(feature = "cuda")]
                if let Some(cache) = &moe.gate_up_cache {
                    return Some(cache.report());
                }
                moe.device_cache.as_ref().map(|c| {
                    crate::residency::DeviceCacheReport::of(&c.pool, c.uploader.as_deref())
                })
            }
            FeedForward::Dense(_) => None,
        })
    }

    pub(crate) fn overflow_expert_cache(&self) -> Option<crate::residency::DeviceCacheReport> {
        self.weights().layers.iter().find_map(|l| match &l.ffn {
            FeedForward::Moe(moe) => moe
                .overflow_cache
                .as_ref()
                .map(|c| crate::residency::DeviceCacheReport::of(&c.pool, c.uploader.as_deref())),
            FeedForward::Dense(_) => None,
        })
    }

    pub(crate) fn overflow_split_timing(&self) -> Option<crate::moe::SplitTimingReport> {
        self.weights().layers.iter().find_map(|l| match &l.ffn {
            FeedForward::Moe(moe) => moe.overflow_cache.as_ref().map(|c| c.timing.report()),
            FeedForward::Dense(_) => None,
        })
    }

    pub(crate) fn overflow_cache_info(&self) -> Option<crate::model::OverflowCacheInfo> {
        self.weights().layers.iter().find_map(|l| match &l.ffn {
            FeedForward::Moe(moe) => moe.overflow_cache.as_ref().map(|c| {
                crate::model::OverflowCacheInfo {
                    tier_order: c.tier_order,
                    cpu_ram_us: c.cpu_ram_us,
                    overflow_gpu_us: c.overflow_gpu_us,
                    ram_hits: c.ram_hits.load(std::sync::atomic::Ordering::Relaxed),
                    drop_host_pages: c.drop_host_pages,
                }
            }),
            FeedForward::Dense(_) => None,
        })
    }

    /// PLE n-gram table residency for `qwen4exp` models (`None` when the model
    /// has no PLE layer).
    pub fn engram_residency(&self) -> Option<crate::placement::EngramResidencyReport> {
        let w = self.weights();
        let mut layers = 0usize;
        let mut bytes_total = 0u64;
        let mut resident: Option<u64> = Some(0);
        for layer in &w.layers {
            if let Residual::Hyper { ple: Some(ple), .. } = &layer.residual {
                layers += 1;
                bytes_total = bytes_total.saturating_add(ple.mapped_bytes());
                resident = match (resident, ple.resident_bytes()) {
                    (Some(a), Some(b)) => Some(a.saturating_add(b)),
                    _ => None,
                };
            }
        }
        if layers == 0 {
            return None;
        }
        Some(crate::placement::EngramResidencyReport {
            tier: w.engram_residency,
            layers,
            bytes_total,
            resident_bytes: resident,
        })
    }
}

// A stage loads only its layer range and owns endpoints only at the edges.
struct LoadedParts {
    arch: &'static str,
    tok_embeddings: Option<TokenEmbedding>,
    layers: Vec<Layer>,
    norm: Option<HeadNorm>,
    output: Option<Linear>,
    streams: usize,
    residency: Arc<dyn crate::residency::ExpertResidency>,
    n_expert: usize,
    mtp: Option<Mtp>,
    engram_residency: crate::placement::EngramResidency,
}

#[allow(clippy::too_many_arguments)]
fn load_parts<R: Read + Seek>(
    ct: gguf_file::Content,
    raw: Option<GgufHeader>,
    reader: &mut R,
    device: &Device,
    expert_device: &Device,
    mmap: Option<Arc<memmap2::Mmap>>,
    file: Option<Arc<std::fs::File>>,
    device_expert_cache_bytes: Option<u64>,
    cache_device: Option<&Device>,
    overflow_cache: Option<&crate::model::OverflowCacheSpec>,
    engram_tier: crate::placement::EngramTier,
    extra_shards: Vec<crate::tensor_source::ExtraShard>,
    range: Option<std::ops::Range<usize>>,
) -> Result<LoadedParts> {
        let arch = crate::model::Architecture::arch_name(&ct.metadata).unwrap_or_default();
        let cfg = Config::from_metadata(&ct.metadata, &arch)?;
        if !expert_device.is_cpu() && !expert_device.same_device(device) {
            candle_core::bail!(
                "{}: routed experts must live on the model device or the CPU, not {expert_device:?}",
                cfg.arch
            );
        }
        if let Some(r) = &range {
            if cfg.arch != "qwen3" || !device.is_cpu() || !expert_device.is_cpu()
                || r.start >= r.end || r.end > cfg.n_layer {
                candle_core::bail!("pipeline: requires CPU Qwen3 dense and a nonempty valid layer range");
            }
        }
        let owned = range.clone().unwrap_or(0..cfg.n_layer);
        // Zero-copy Metal: bind the mapped dense (and, when on device, expert)
        // weights into no-copy GPU buffers so quantized weights are never
        // uploaded. Decoupled from `expert_device` so unified-memory Macs keep
        // zero-copy Metal for dense weights even when raw-dtype routed experts
        // stay on the CPU (`split_experts` gates its ZcWeight branch on
        // `!host_experts`). Filter out `per_layer_token_embd*` so even a
        // single-file or mixed shard never wraps the CPU-only PLE table into
        // Metal GPU buffers.
        let non_ple_infos = |infos: &std::collections::HashMap<String, gguf_file::TensorInfo>| {
            infos
                .iter()
                .filter(|(k, _)| !crate::gguf_ext::is_ple_tensor(k))
                .map(|(k, v)| {
                    (
                        k.clone(),
                        gguf_file::TensorInfo {
                            ggml_dtype: v.ggml_dtype,
                            shape: v.shape.clone(),
                            offset: v.offset,
                        },
                    )
                })
                .collect::<std::collections::HashMap<_, _>>()
        };
        let zc = match (&device, &mmap) {
            (Device::Metal(md), Some(mmap)) => {
                let infos = non_ple_infos(&ct.tensor_infos);
                if infos.is_empty() {
                    None
                } else {
                    match ZcContext::new_for_tensors(md, mmap.clone(), &infos, ct.tensor_data_offset) {
                        Ok(zc) => {
                            tracing::info!(
                                "zero-copy Metal: binding {} bytes of weights into {} no-copy GPU buffers",
                                zc.len(),
                                zc.num_chunks()
                            );
                            Some(Arc::new(zc))
                        }
                        Err(e) => {
                            tracing::warn!(
                                "zero-copy Metal unavailable ({}); copying weights onto the GPU",
                                e
                            );
                            None
                        }
                    }
                }
            }
            _ => None,
        };
        let zc_extra: Vec<Option<Arc<ZcContext>>> = extra_shards
            .iter()
            .map(|shard| {
                // Skip override shards and filter out PLE tensors from mixed
                // shards so `per_layer_token_embd` stays CPU-mmap'd.
                if shard.overrides {
                    return None;
                }
                let infos = non_ple_infos(&shard.ct.tensor_infos);
                if infos.is_empty() {
                    return None;
                }
                match device {
                    Device::Metal(md) => ZcContext::new_for_tensors(
                        md,
                        shard.mmap.clone(),
                        &infos,
                        shard.ct.tensor_data_offset,
                    )
                    .ok()
                    .map(Arc::new),
                    _ => None,
                }
            })
            .collect();
        // Opt-in bounded GPU weight cache.  Heed the env budget (MiB); 0/unset
        // disables.  Only meaningful with an mmap-backed model on a device that
        // can hold quantized blocks; building it is best-effort.
        let gpu_cache = match std::env::var("JOSHUA_GPU_WEIGHT_CACHE") {
            Ok(v) if !v.is_empty() && v != "0" => {
                let mib = v.parse::<usize>().unwrap_or(0);
                if mib == 0 {
                    None
                } else if let Some(m) = mmap.clone() {
                    crate::paged_weights::WeightCache::new(
                        m.clone(),
                        device.clone(),
                        mib * 1024 * 1024,
                    ).ok()
                } else {
                    tracing::warn!("JOSHUA_GPU_WEIGHT_CACHE set but no mmap-backed model; disabled");
                    None
                }
            }
            _ => None,
        };
        let target_cache_device = cache_device.unwrap_or(device);
        let want_cache = device_expert_cache_bytes.filter(|&bytes| bytes > 0);
        let try_fused_cuda = cfg.n_expert > 0
            && device.is_cuda()
            && target_cache_device.same_device(device)
            && expert_device.is_cpu();
        let can_whole_expert_cache = !target_cache_device.is_cpu()
            && !target_cache_device.is_sycl_cpu()
            && expert_device.is_cpu();
        // The Content owns metadata; move it into our reader together with the
        // underlying file handle (borrowed for the lifetime of the load).
        let mut rd = Reader {
            src: TensorSource {
                ct,
                raw,
                reader,
                device: device.clone(),
                mmap,
                file_backed: file.is_some(),
                arch: cfg.arch,
                extra: extra_shards,
            },
            expert_device: expert_device.clone(),
            zc,
            zc_extra,
            gpu_cache,
        };

        // Kept quantized: dequantizing the table to f32 costs vocab × hidden
        // × 4 bytes of anonymous memory per instance (1.2–2.0 GiB).  When
        // `token_embd.weight` uses a non-candle raw dtype (e.g., `IQ4_NL` in
        // Unsloth Qwen4-35B-A3B UD-Q4_K_XL) on an accelerator, borrow it on
        // CPU mmap and transfer only the gathered rows to `device`.
        let tok_embeddings = if owned.start == 0 {
            if !device.is_cpu() && rd.raw_dtype("token_embd.weight").is_some() {
                Some(TokenEmbedding::load_host(
                    rd.qtensor_on_cpu("token_embd.weight")?,
                    device,
                )?)
            } else {
                Some(TokenEmbedding::load(rd.qtensor("token_embd.weight")?, device)?)
            }
        } else {
            None
        };
        let n_embd = match &tok_embeddings {
            Some(t) => t.hidden()?,
            None => crate::gguf_meta::Meta::new(&rd.src.ct.metadata, cfg.arch)
                .u32("embedding_length")? as usize,
        };
        let norm = if owned.end == cfg.n_layer {
            Some(match cfg.hyper {
                Some(hc) => HeadNorm::Hyper(HyperMix::load(&mut rd, "output_hc", hc, n_embd, cfg.rms_eps, false)?),
                None => HeadNorm::Rms(rd.rms_norm("output_norm.weight", cfg.rms_eps)?),
            })
        } else { None };
        let output = if owned.end == cfg.n_layer {
            Some(Linear {
                w: match rd.qmatmul_opt("output.weight") {
                    Some(q) => q,
                    None => rd.qmatmul("token_embd.weight")?,
                },
                b: rd.f32_opt("output.bias")?,
            })
        } else { None };

        let rope = Arc::new(cfg.rope(device)?);

        let engram_residency = crate::placement::resolve_engram_residency(
            engram_tier,
            crate::placement::available_ram_bytes(),
        );
        let promote_engram = engram_residency == crate::placement::EngramResidency::PromoteToRam;

        let mut layers = Vec::with_capacity(owned.len());
        for layer_idx in owned {
            layers.push(load_layer(
                &mut rd,
                &cfg,
                layer_idx,
                n_embd,
                &rope,
                promote_engram,
            )?);
        }
        let mtp = if range.is_none() { Mtp::load(&mut rd, &cfg, n_embd, &rope)? } else { None };

        let cpu = crate::residency::CpuResidency::new(
            layers
                .iter()
                .map(|layer| match &layer.ffn {
                    FeedForward::Moe(moe) => moe.experts.iter().map(|m| m.prefetch.clone()).collect(),
                    FeedForward::Dense(_) => Vec::new(),
                })
                .collect(),
        );
        let mut residency: Arc<dyn crate::residency::ExpertResidency> = match want_cache {
            Some(budget) => attach_host_expert_cache(
                &mut layers,
                device,
                target_cache_device,
                budget,
                try_fused_cuda && rd.src.mmap.is_some(),
                can_whole_expert_cache,
                cpu,
            ),
            None => Arc::new(cpu),
        };
        #[cfg(feature = "cuda")]
        if cfg.n_expert > 0 && device.is_cuda() && expert_device.same_device(device) {
            cuda::attach_resident(&mut layers, device);
        }
        if let Some(ov_spec) = overflow_cache.filter(|s| s.budget_bytes > 0) {
            let ov_dev = &ov_spec.device;
            let ov_budget = ov_spec.budget_bytes;
            let tier1_contains: Option<Arc<dyn Fn(u32, u32) -> bool + Send + Sync>> =
                layers.iter().find_map(|l| match &l.ffn {
                    FeedForward::Moe(m) => {
                        #[cfg(feature = "cuda")]
                        if let Some(c) = &m.gate_up_cache {
                            // The pool only: the cache also owns Tier-1's
                            // uploader, and Tier-2 must not keep that alive
                            // (its last reference could then drop on the
                            // uploader's own thread, which joins itself).
                            return Some(c.pool_contains());
                        }
                        m.device_cache.as_ref().map(|c| {
                            let pool = c.pool.clone();
                            Arc::new(move |layer, e| pool.contains(layer, e))
                                as Arc<dyn Fn(u32, u32) -> bool + Send + Sync>
                        })
                    }
                    FeedForward::Dense(_) => None,
                });
            let tier1_full: Option<Arc<dyn Fn() -> bool + Send + Sync>> =
                layers.iter().find_map(|l| match &l.ffn {
                    FeedForward::Moe(m) => {
                        #[cfg(feature = "cuda")]
                        if let Some(c) = &m.gate_up_cache {
                            return Some(c.pool_full());
                        }
                        m.device_cache.as_ref().map(|c| {
                            let pool = c.pool.clone();
                            Arc::new(move || {
                                use crate::residency::ExpertResidency as _;
                                pool.resident() >= pool.capacity()
                            }) as Arc<dyn Fn() -> bool + Send + Sync>
                        })
                    }
                    FeedForward::Dense(_) => None,
                });
            if let (Some(t1_contains), Some(t1_full)) = (tier1_contains, tier1_full) {
                let (cpu_ram_us, overflow_gpu_us) = if !ov_spec.skip_probe
                    && ov_spec.tier_order == crate::placement::OverflowTierOrder::Auto
                {
                    probe_overflow_latency(&layers, ov_dev)
                } else {
                    (None, None)
                };
                let tier_order = crate::placement::resolve_overflow_tier_order(
                    ov_spec.tier_order,
                    cpu_ram_us,
                    overflow_gpu_us,
                );
                let mut shard_files = Vec::with_capacity(1 + rd.src.extra.len());
                if let (Some(m), Some(f)) = (&rd.src.mmap, &file) {
                    shard_files.push((Arc::clone(m), Arc::clone(f)));
                }
                for shard in &rd.src.extra {
                    if let Some(f) = &shard.file {
                        shard_files.push((Arc::clone(&shard.mmap), Arc::clone(f)));
                    }
                }
                let drop_host_pages = ov_spec.drop_host_pages && !shard_files.is_empty();
                let opts = OverflowAttachOpts {
                    t1_contains,
                    tier_order,
                    cpu_ram_us,
                    overflow_gpu_us,
                    drop_host_pages,
                    shard_files,
                };
                if let Some((ov_pool, ov_uploader)) =
                    attach_device_cache(&mut layers, ov_dev, ov_budget, Some(opts))
                {
                    tracing::info!(
                        "vram expert cache (tier-2 overflow): tier order {} (requested {:?}, cpu_ram={cpu_ram_us:?} us, overflow_gpu={overflow_gpu_us:?} us, drop_host_pages={})",
                        tier_order.as_str(),
                        ov_spec.tier_order,
                        ov_spec.drop_host_pages,
                    );
                    // Weak: Tier-2's admission check holds Tier-1, so a
                    // strong reference back would leak both pools on unload.
                    let on_t1_publish = ov_pool.release_on_publish();
                    for layer in &layers {
                        if let FeedForward::Moe(m) = &layer.ffn {
                            #[cfg(feature = "cuda")]
                            if let Some(c) = &m.gate_up_cache {
                                c.set_on_publish(on_t1_publish);
                                break;
                            }
                            if let Some(c) = &m.device_cache {
                                c.pool.set_on_publish(on_t1_publish);
                                break;
                            }
                        }
                    }
                    residency = Arc::new(crate::residency::TwoTierResidency::new(
                        residency,
                        ov_pool,
                        ov_uploader,
                        t1_full,
                    ));
                }
            } else {
                tracing::warn!(
                    "--overflow-expert-cache-device {ov_dev:?} ignored because no Tier-1 VRAM expert cache attached"
                );
            }
        }
        Ok(LoadedParts {
            arch: cfg.arch,
            tok_embeddings,
            layers,
            norm,
            output,
            streams: cfg.hyper.unwrap_or(1),
            residency,
            n_expert: cfg.n_expert,
            mtp,
            engram_residency,
        })
}

/// Decoder layer `layer_idx` (`blk.{layer_idx}`): a DeltaNet layer where the
/// config marks one recurrent, otherwise attention — the NextN block past the
/// trunk is always attention.
fn load_layer<R: Read + Seek>(
    rd: &mut Reader<R>,
    cfg: &Config,
    layer_idx: usize,
    n_embd: usize,
    rope: &Arc<Rope>,
    promote_engram: bool,
) -> Result<Layer> {
    let p = format!("blk.{layer_idx}");
    let residual = match cfg.hyper {
        Some(hc) => Residual::Hyper {
            attn: HyperMix::load(rd, &format!("{p}.hc_attn"), hc, n_embd, cfg.rms_eps, true)?,
            ffn: HyperMix::load(rd, &format!("{p}.hc_ffn"), hc, n_embd, cfg.rms_eps, true)?,
            ple: match &cfg.ple {
                Some(pc) if pc.layer == layer_idx => Some(Ple::load(
                    rd,
                    pc,
                    &p,
                    hc,
                    n_embd,
                    cfg.rms_eps,
                    promote_engram,
                )?),
                _ => None,
            },
        },
        None if rd.has(&format!("{p}.post_ffw_norm.weight")) => Residual::Sandwich {
            attn_norm: rd.rms_norm(&format!("{p}.attn_norm.weight"), cfg.rms_eps)?,
            attn_post_norm: rd.rms_norm(&format!("{p}.post_attention_norm.weight"), cfg.rms_eps)?,
            ffn_norm: rd.rms_norm(&format!("{p}.ffn_norm.weight"), cfg.rms_eps)?,
            ffn_post_norm: rd.rms_norm(&format!("{p}.post_ffw_norm.weight"), cfg.rms_eps)?,
        },
        None => Residual::PreNorm {
            attn_norm: rd.rms_norm(&format!("{p}.attn_norm.weight"), cfg.rms_eps)?,
            ffn_norm: match rd.rms_norm_opt(&format!("{p}.post_attention_norm.weight"), cfg.rms_eps)? {
                Some(n) => n,
                None => rd.rms_norm(&format!("{p}.ffn_norm.weight"), cfg.rms_eps)?,
            },
        },
    };
    let mixer = if cfg.recurrent.get(layer_idx).copied().unwrap_or(false) {
        Mixer::DeltaNet(GatedDeltaNet::load(rd, &p, cfg)?)
    } else {
        Mixer::Attention(Attention::load(rd, layer_idx, &p, cfg, rope.clone())?)
    };
    let ffn = if cfg.n_expert > 0 && layer_idx >= cfg.leading_dense {
        FeedForward::Moe(load_moe(rd, &p, cfg)?)
    } else {
        FeedForward::Dense(Mlp::load(rd, &p, "")?)
    };
    Ok(Layer { residual, mixer, ffn })
}

/// CPU stage adapter. Only the pipeline module can construct it, and it never
/// exposes a full-model Session with missing endpoints.
#[cfg(feature = "distributed")]
pub(crate) struct CpuPipelineWeights {
    parts: LoadedParts,
}

#[cfg(feature = "distributed")]
impl CpuPipelineWeights {
    pub(crate) fn load<R: Read + Seek>(
        header: GgufHeader,
        reader: &mut R,
        mmap: Option<Arc<memmap2::Mmap>>,
        range: std::ops::Range<usize>,
    ) -> Result<Self> {
        let parts = load_parts(
            header.to_candle_content().map_err(candle_core::Error::wrap)?,
            Some(header),
            reader,
            &Device::Cpu,
            &Device::Cpu,
            mmap,
            None,
            None,
            None,
            None,
            crate::placement::EngramTier::Auto,
            Vec::new(),
            Some(range),
        )?;
        Ok(Self { parts })
    }

    pub(crate) fn new_state(&self) -> Vec<LayerState> {
        vec![LayerState::default(); self.parts.layers.len()]
    }

    pub(crate) fn forward(
        &self,
        state: &mut [LayerState],
        tokens: &[u32],
        values: Vec<f32>,
        offset: usize,
        hidden: usize,
    ) -> Result<Vec<f32>> {
        let n = tokens.len();
        let mut xs = match &self.parts.tok_embeddings {
            Some(embedding) => embedding.forward(&Tensor::new(tokens, &Device::Cpu)?.unsqueeze(0)?)?,
            None => Tensor::from_vec(values, (1, n, hidden), &Device::Cpu)?,
        };
        let mask = if n == 1 { None } else {
            Some(crate::moe::causal_mask(n, offset, &Device::Cpu)?)
        };
        let input = crate::native_session::LayerInput {
            mask: mask.as_ref(), offset, tokens: &[], verify: false, lora: None,
        };
        for (layer, state) in self.parts.layers.iter().zip(state.iter_mut()) {
            xs = layer.forward(state, &xs, &input, None)?.0;
        }
        if let (Some(norm), Some(output)) = (&self.parts.norm, &self.parts.output) {
            xs = xs.narrow(1, n - 1, 1)?;
            let HeadNorm::Rms(norm) = norm else {
                candle_core::bail!("pipeline: unsupported residual norm");
            };
            xs = output.forward(&cpu_rms_norm(norm, &xs)?)?.to_dtype(DType::F32)?;
        }
        xs.flatten_all()?.to_vec1::<f32>()
    }
}

// ─── Unit tests ──────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QStorage};
    use std::borrow::Cow;

    fn lin(_rows: usize, _cols: usize, t: &Tensor) -> Weight {
        Weight::Candle(QMatMul::Tensor(t.clone()))
    }

    #[test]
    fn with_cuda_graph_restores_on_panic() {
        let orig = cuda_graph_requested();
        with_cuda_graph(false, || {
            assert!(!cuda_graph_requested());
            let res = std::panic::catch_unwind(|| {
                with_cuda_graph(true, || {
                    assert!(cuda_graph_requested());
                    panic!("boom");
                });
            });
            assert!(res.is_err());
            assert!(!cuda_graph_requested());
        });
        assert_eq!(cuda_graph_requested(), orig);
    }

    /// The MTP draft head is the full head's first rows, so its logits are
    /// the full head's first logits and its argmax names the same token
    /// whenever that token is among them.
    #[test]
    fn mtp_draft_head_is_the_heads_first_rows() {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1f32, (64, 256), &dev).unwrap();
        let q = QTensor::quantize(&w, GgmlDType::Q6K).unwrap();
        let full = Weight::Candle(QMatMul::from_qtensor(q).unwrap());
        let xs = Tensor::randn(0f32, 1f32, (1, 1, 256), &dev).unwrap();
        let head = head_prefix(&full, 16).unwrap().expect("a CPU k-quant head");
        let all: Vec<f32> = full.forward(&xs).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let some: Vec<f32> = head.forward(&xs).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(some.len(), 16);
        for (a, b) in some.iter().zip(&all[..16]) {
            assert!((a - b).abs() <= 1e-3 * a.abs().max(1.0), "{a} vs {b}");
        }
        assert!(head_prefix(&full, 0).unwrap().is_none(), "0 keeps the full head");
        assert!(head_prefix(&full, 64).unwrap().is_none(), "no smaller than the head");
        let dense = Weight::Candle(QMatMul::Tensor(w));
        assert!(head_prefix(&dense, 16).unwrap().is_none(), "dequantized heads stay whole");
        // A raw-block head (placeholder Candle dtype) keeps the full head.
        use crate::iquants::BlockIq4Nl;
        let raw_bytes = vec![0u8; 64 * (256 / 32) * std::mem::size_of::<BlockIq4Nl>()];
        let raw = crate::mmap_tensor::owned_qtensor_raw::<BlockIq4Nl>(&raw_bytes, (64, 256).into()).unwrap();
        let raw = Weight::Candle(QMatMul::from_qtensor(raw).unwrap());
        assert!(head_prefix(&raw, 16).unwrap().is_none(), "raw-block heads stay whole");
    }

    fn rms_from_f32(weights: &[f32], dim: usize, dev: &Device) -> Result<RmsNorm> {
        let bytes: Vec<u8> = weights.iter().flat_map(|x| x.to_le_bytes()).collect();
        let storage = QStorage::from_data(Cow::Owned(bytes), dev, GgmlDType::F32)?;
        RmsNorm::from_qtensor(QTensor::new(storage, dim)?, 1e-5)
    }

    fn tiny_moe(dev: &Device, weights_norm: bool) -> Result<Moe> {
        let (h, ne, nfe) = (8usize, 4usize, 16usize);
        let gate_t = Tensor::randn(0f32, 1f32, (h, ne), dev)?.contiguous()?; // [n_embd, n_expert]
        let mut experts = Vec::with_capacity(ne);
        for _ in 0..ne {
            experts.push(Mlp {
                gate: Some(lin(nfe, h, &Tensor::randn(0f32, 1f32, (nfe, h), dev)?)),
                up: lin(nfe, h, &Tensor::randn(0f32, 1f32, (nfe, h), dev)?),
                down: lin(h, nfe, &Tensor::randn(0f32, 1f32, (h, nfe), dev)?),
                prefetch: None,
            });
        }
        Ok(Moe {
            gate_t,
            gate_bias: None,
            gating: Gating::Softmax,
            experts,
            parallel_decode: false,
            #[cfg(feature = "cuda")]
            gate_up_cache: None,
            shared: None,
            n_expert_used: 2,
            weights_norm,
            weights_scale: 0.0,
            layer: 0,
            arch: "qwen3moe",
            expert_device: dev.clone(),
            device_cache: None,
            overflow_cache: None,
            cache_aware: Default::default(),
        })
    }

    /// A mixed-residency `Moe` (some experts resident in a `DeviceResidency`,
    /// the rest host) must produce **same logits** as the all-host `Moe` from
    /// the same weights.  The fake "device" form wraps the same host weights,
    /// so the assertion exercises the dispatch *partition* (per-expert lookup /
    /// hit-vs-miss routing), not real device math — the actual VRAM copy and
    /// GPU matmul still need a real accelerator to validate (issue #62).
    /// A cached-experts draft row on a model with a VRAM expert cache runs
    /// only the resident experts: it never goes through the split dispatch,
    /// whose lookups count hits and misses and queue uploads.
    #[test]
    fn cached_draft_bypasses_the_split_dispatch() -> Result<()> {
        let dev = Device::Cpu;
        let mut moe = tiny_moe(&dev, false)?;
        let experts: Vec<Mlp> = moe.experts.clone();
        let upload: std::sync::Arc<
            dyn Fn(u32, u32) -> Option<std::sync::Arc<DeviceExpert>> + Send + Sync,
        > = std::sync::Arc::new(move |_, e| {
            experts
                .get(e as usize)
                .map(|m| std::sync::Arc::new(DeviceExpert { mlp: m.clone(), bytes: 1024 }))
        });
        let res = std::sync::Arc::new(crate::residency::DeviceResidency::<DeviceExpert>::new(
            2048, 1024, upload,
        ));
        res.acquire(0, 1);
        moe.device_cache = Some(DeviceCache::simple(res.clone(), dev.clone()));
        let xs = Tensor::randn(0f32, 1f32, (1, 1, 8), &dev)?;
        {
            let _draft = crate::moe::CachedDraftScope::enter();
            moe.forward(&xs, None, false)?;
        }
        let stats = res.stats();
        assert_eq!((stats.hits, stats.misses), (0, 0), "draft went through lookups: {stats:?}");
        // An ordinary decode row does use the split dispatch.
        moe.forward(&xs, None, false)?;
        let stats = res.stats();
        assert_eq!(stats.hits + stats.misses, moe.n_expert_used as u64);
        Ok(())
    }

    #[test]
    fn mixed_residency_dispatch_matches_all_host() -> Result<()> {
        let dev = Device::Cpu;
        let moe = tiny_moe(&dev, false)?; // all-host reference

        // A cache whose slots wrap the **same** expert weights (as "device
        // form"), so a hit runs numerically-identical math on the CPU.
        let experts: Vec<Mlp> = moe.experts.clone();
        let upload: std::sync::Arc<
            dyn Fn(u32, u32) -> Option<std::sync::Arc<DeviceExpert>> + Send + Sync,
        > = std::sync::Arc::new(move |l, e| {
            experts
                .get(e as usize)
                .map(|m| std::sync::Arc::new(DeviceExpert { mlp: m.clone(), bytes: 1024 }))
                .filter(|_| l == 0)
        });
        let res = std::sync::Arc::new(crate::residency::DeviceResidency::<DeviceExpert>::new(
            2048, 1024, upload,
        ));
        // Experts 1,2 resident; 0,3 are host misses -> a genuine mixed layout.
        res.mark_hot(0, 1);
        res.mark_hot(0, 2);
        res.acquire(0, 1);
        res.acquire(0, 2);

        // mixed shares moe's exact weights (same clones), differing only in the
        // residency: hits run the (numerically identical) device form, misses run
        // the host form.
        let mixed = Moe {
            gate_t: moe.gate_t.clone(),
            gate_bias: None,
            gating: moe.gating,
            experts: moe.experts.clone(),
            parallel_decode: false,
            #[cfg(feature = "cuda")]
            gate_up_cache: None,
            shared: None,
            n_expert_used: moe.n_expert_used,
            weights_norm: moe.weights_norm,
            weights_scale: moe.weights_scale,
            layer: moe.layer,
            arch: moe.arch,
            expert_device: moe.expert_device.clone(),
            device_cache: Some(DeviceCache::simple(
                std::sync::Arc::clone(&res),
                dev.clone(),
            )),
            overflow_cache: None,
            cache_aware: Default::default(),
        };
        let _ = &res;

        let xs = Tensor::randn(0f32, 1f32, (1, 4, 8), &dev)?; // [b, seq, h]
        let (a, _) = moe.forward(&xs, None, false)?;
        // A prompt chunk stays on the host and leaves the cache alone.
        let (p, _) = mixed.forward(&xs, None, false)?;
        let stats = res.stats();
        assert_eq!((stats.hits, stats.misses), (0, 0), "prefill used the cache: {stats:?}");
        assert_eq!(a.flatten_all()?.to_vec1::<f32>()?, p.flatten_all()?.to_vec1::<f32>()?);
        // So do a one-token prompt tail and an all-position scoring pass.
        {
            let _prompt = crate::moe::PromptScope::enter();
            mixed.forward(&xs.narrow(1, 0, 1)?, None, false)?;
            mixed.forward(&xs, None, true)?;
            let stats = res.stats();
            assert_eq!((stats.hits, stats.misses), (0, 0), "prompt used the cache: {stats:?}");
        }
        // A verification block runs the cached experts from it.
        let (b, _) = mixed.forward(&xs, None, true)?;
        assert!(res.stats().hits > 0, "verification skipped the cache: {:?}", res.stats());
        let av = a.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len());
        for (i, (x, y)) in av.iter().zip(bv.iter()).enumerate() {
            assert!(
                (x - y).abs() < 1e-5,
                "mixed/host logit {i} diverges: {x} vs {y}"
            );
        }
        Ok(())
    }

    /// Cache-aware routing belongs to the model it was set on: two models
    /// in one process with opposite settings route independently, and
    /// turning it off on a model (a restart with the option cleared) brings
    /// back exact routing there.
    #[test]
    fn cache_aware_routing_is_per_model() -> Result<()> {
        use crate::moe::cache_aware::CacheAwareRouting;
        let dev = Device::Cpu;
        let base = tiny_moe(&dev, false)?;
        let experts: Vec<Mlp> = base.experts.clone();
        let upload: Arc<dyn Fn(u32, u32) -> Option<Arc<DeviceExpert>> + Send + Sync> =
            Arc::new(move |_, e| {
                experts.get(e as usize).map(|m| Arc::new(DeviceExpert { mlp: m.clone(), bytes: 1024 }))
            });
        let res = Arc::new(crate::residency::DeviceResidency::<DeviceExpert>::new(2048, 1024, upload));
        res.acquire(0, 1);
        res.acquire(0, 2);
        let cached = || -> Result<Moe> {
            let mut m = tiny_moe(&dev, false)?;
            m.gate_t = base.gate_t.clone();
            m.device_cache = Some(DeviceCache::simple(Arc::clone(&res), dev.clone()));
            Ok(m)
        };
        let (on, off) = (cached()?, cached()?);
        let swap_any = CacheAwareRouting { window: 4, min_ratio: 0.0, keep: 1, max_tokens: 64 };
        on.cache_aware.set(Some(swap_any));
        off.cache_aware.set(None);

        // A decode row whose exact second pick misses the cache.
        let resident = |e: u32| e == 1 || e == 2;
        let ids = |(idx, _): (Tensor, Tensor)| -> Result<Vec<u32>> { idx.flatten_all()?.to_vec1() };
        let mut row = None;
        for _ in 0..500 {
            let x = Tensor::randn(0f32, 1f32, (1, 8), &dev)?;
            let exact = ids(base.route(&x, false)?)?;
            // At most one resident expert is picked, so another is free to stand in.
            if !resident(exact[1]) {
                row = Some((x, exact));
                break;
            }
        }
        let (x, exact) = row.expect("no decode row missed the cache");

        let rerouted = ids(on.route(&x, false)?)?;
        assert_eq!(rerouted[0], exact[0], "the top pick is never swapped");
        assert!(resident(rerouted[1]), "enabled model kept a miss: {rerouted:?}");
        assert_eq!(ids(off.route(&x, false)?)?, exact, "disabled model followed the other's setting");

        on.cache_aware.set(None);
        assert_eq!(ids(on.route(&x, false)?)?, exact, "disabling did not restore exact routing");
        Ok(())
    }

    #[test]
    fn conv_row_matches_the_tensor_path_bitwise() -> Result<()> {
        let dev = Device::Cpu;
        let (dim, k) = (37usize, 4usize);
        let tail = Tensor::randn(0f32, 1f32, (dim, k - 1), &dev)?;
        let qkv = Tensor::randn(0f32, 1f32, (1, dim), &dev)?;
        let w = Tensor::randn(0f32, 1f32, (dim, k), &dev)?;
        let inp = Tensor::cat(&[&tail, &qkv.t()?], 1)?;
        let mut want = inp.narrow(1, 0, 1)?.broadcast_mul(&w.narrow(1, 0, 1)?)?;
        for j in 1..k {
            want = (want + inp.narrow(1, j, 1)?.broadcast_mul(&w.narrow(1, j, 1)?)?)?;
        }
        let (got, next) = conv_row(&tail, &qkv, &w, k).expect("host f32");
        assert_eq!(got, want.flatten_all()?.to_vec1::<f32>()?);
        assert_eq!(next, inp.narrow(1, 1, k - 1)?.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }

    /// Half-split RoPE must pair `(i, i + d/2)` with the `(d/2)`-long
    /// frequency table — the exact convention llama.cpp uses for qwen3moe.
    #[test]
    fn rope_half_split_matches_manual() -> Result<()> {
        let dev = Device::Cpu;
        let dim = 8usize;
        let theta = 10_000f32;
        let rope = Rope::new(dim, theta, 64, RopeStyle::Neox, &dev)?;
        let x = Tensor::randn(0f32, 1f32, (1, 1, 1, dim), &dev)?; // [b, h, seq, d]
        let rotated = rope.apply(&x, 5)?;

        let xv: Vec<f32> = x.flatten_all()?.to_vec1()?;
        let rv: Vec<f32> = rotated.flatten_all()?.to_vec1()?;
        let half = dim / 2;
        let mut expected = vec![0f32; dim];
        for i_d in 0..half {
            let freq = 1f32 / theta.powf((2 * i_d) as f32 / dim as f32);
            let c = (5f32 * freq).cos();
            let s = (5f32 * freq).sin();
            expected[i_d] = xv[i_d] * c - xv[i_d + half] * s;
            expected[i_d + half] = xv[i_d] * s + xv[i_d + half] * c;
        }
        for i in 0..dim {
            assert!(
                (rv[i] - expected[i]).abs() < 1e-5,
                "rope element {i}: got {}, expected {}",
                rv[i],
                expected[i]
            );
        }
        Ok(())
    }

    /// With `norm_topk_prob`, the gathered routing weights must sum to 1 for
    /// every token (llama.cpp `build_moe_ffn` normalisation).
    #[test]
    fn moe_routing_normalizes_weights() -> Result<()> {
        let dev = Device::Cpu;
        let moe = tiny_moe(&dev, true)?;
        let xs = Tensor::randn(0f32, 1f32, (1, 3, 8), &dev)?;
        let (_, weights) = moe.route(&xs.reshape((3, 8))?, false)?;
        let sums: Vec<f32> = weights.sum_keepdim(D::Minus1)?.flatten_all()?.to_vec1()?;
        for s in sums {
            assert!((s - 1.0).abs() < 1e-4, "routing weights must sum to 1, got {s}");
        }
        Ok(())
    }

    /// The shared expert run inside the routed experts' parallel section
    /// gives the bits it gives when it runs after them.
    #[test]
    fn shared_expert_joins_the_routed_experts_bitwise() -> Result<()> {
        let dev = Device::Cpu;
        let mut moe = tiny_moe(&dev, true)?;
        moe.shared = Some(SharedExpert {
            mlp: tiny_moe(&dev, true)?.experts.remove(0),
            gate: Some(Tensor::randn(0f32, 1f32, (8, 1), &dev)?),
        });
        for _ in 0..8 {
            let xs = Tensor::randn(0f32, 1f32, (1, 1, 8), &dev)?;
            let x2 = xs.reshape((1, 8))?;
            moe.parallel_decode = false;
            assert!(!moe.shared_joins_experts(&x2, false));
            let (serial, want) = moe.forward(&xs, None, false)?;
            moe.parallel_decode = true;
            assert!(moe.shared_joins_experts(&x2, false));
            let (joined, got) = moe.forward(&xs, None, false)?;
            assert_eq!(got, want);
            let bits = |t: &Tensor| -> Result<Vec<u32>> {
                Ok(t.flatten_all()?.to_vec1::<f32>()?.into_iter().map(f32::to_bits).collect())
            };
            assert_eq!(bits(&joined)?, bits(&serial)?);
        }
        // A cached-experts draft and a longer batch keep their own dispatch.
        let batch = Tensor::randn(0f32, 1f32, (2, 8), &dev)?;
        assert!(!moe.shared_joins_experts(&batch, false));
        let _draft = crate::moe::CachedDraftScope::enter();
        assert!(!moe.shared_joins_experts(&batch.narrow(0, 0, 1)?, false));
        Ok(())
    }

    #[test]
    fn parallel_decode_keeps_duplicate_routes_in_slot_order() -> Result<()> {
        let dev = Device::Cpu;
        let mut moe = tiny_moe(&dev, true)?;
        moe.n_expert_used = 4;
        let x = Tensor::randn(0f32, 1f32, (1, 8), &dev)?;
        let ids = Tensor::new(&[[3u32, 1, 3, 0]], &dev)?;
        let weights = Tensor::new(&[[0.5f32, 0.3, 0.15, 0.05]], &dev)?;
        let (serial, expected) = moe.dispatch(&x, &ids, &weights, 1, false)?;
        moe.parallel_decode = true;
        let (parallel, routed) = moe.dispatch(&x, &ids, &weights, 1, false)?;
        assert_eq!(routed, expected);
        assert_eq!(parallel.to_vec2::<f32>()?, serial.to_vec2::<f32>()?);
        let bad = Tensor::new(&[[3u32, 1, 4, 0]], &dev)?;
        let err = moe.dispatch(&x, &bad, &weights, 1, false).unwrap_err();
        assert!(err.to_string().contains("expert 4 out of 4 (token 0, slot 2)"));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_q4k_cache_mixes_hits_and_misses_in_route_order() -> Result<()> {
        check_cuda_cache(GgmlDType::Q6K, false, 256, 256)?;
        check_cuda_cache(GgmlDType::Q4K, true, 512, 256)?;
        check_cuda_cache(GgmlDType::Q6K, true, 512, 256)?;
        check_cuda_cache(GgmlDType::Q5K, true, 512, 256)?;
        check_cuda_cache(GgmlDType::Q8_0, true, 512, 256)?;
        check_cuda_cache(GgmlDType::Q2K, true, 512, 256)?;
        check_cuda_cache(GgmlDType::Q3K, true, 512, 256)
    }

    #[test]
    fn supports_gate_up_cache_accepts_q8_0_routed_header() {
        use std::collections::HashMap;
        use candle_core::quantized::gguf_file::Value;
        use crate::gguf_ext::{GgufHeader, RawTensorInfo};
        assert!(is_routed_cuda_dtype(GgmlDType::Q8_0));
        assert!(is_routed_cuda_dtype(GgmlDType::Q5K));
        assert!(is_routed_cuda_dtype(GgmlDType::Q2K));
        assert!(is_routed_cuda_dtype(GgmlDType::Q3K));
        assert!(!is_routed_cuda_dtype(GgmlDType::Q4_0));

        let make_header = |dtype_id: u32| {
            let mut metadata = HashMap::new();
            metadata.insert("qwen4exp.expert_used_count".to_string(), Value::U32(8));
            let mut tensors = HashMap::new();
            for suffix in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                tensors.insert(
                    format!("blk.0.{suffix}"),
                    RawTensorInfo {
                        dims: vec![4, 512, 256],
                        dtype: dtype_id,
                        offset: 0,
                    },
                );
            }
            GgufHeader {
                version: 3,
                metadata,
                tensors,
                tensor_data_offset: 0,
            }
        };
        // GGML type id 8 = Q8_0 (supported), 2 = Q4_0 (unsupported).
        assert!(supports_gate_up_cache(&make_header(8)));
        assert!(!supports_gate_up_cache(&make_header(2)));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_resident_gate_up_cache_matches_unattached_decode_and_verify() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (rows, hidden) = (256usize, 256usize);
        let weight = |dtype, shape: (usize, usize)| -> Result<Weight> {
            let t = Tensor::randn(0f32, 0.05, shape, &Device::Cpu)?;
            let qt_cpu = QTensor::quantize(&t, dtype)?;
            let data = qt_cpu.data()?;
            let st = candle_core::quantized::QStorage::from_data(data, &dev, dtype)?;
            let qt_gpu = QTensor::new(st, shape)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(qt_gpu)?))
        };
        let mut moe = tiny_moe(&dev, true)?;
        moe.n_expert_used = 2;
        moe.expert_device = dev.clone();
        for expert in &mut moe.experts {
            expert.gate = Some(weight(GgmlDType::Q4K, (rows, hidden))?);
            expert.up = weight(GgmlDType::Q4K, (rows, hidden))?;
            expert.down = weight(GgmlDType::Q6K, (hidden, rows))?;
        }
        let x1 = Tensor::randn(0f32, 0.5, (1, hidden), &Device::Cpu)?.to_device(&dev)?;
        let topk1 = Tensor::new(&[[0u32, 2]], &dev)?;
        let w1 = Tensor::new(&[[0.6f32, 0.4]], &dev)?;
        let (want1, want_ids1) = moe.dispatch(&x1, &topk1, &w1, 1, false)?;

        let xv = Tensor::randn(0f32, 0.5, (4, hidden), &Device::Cpu)?.to_device(&dev)?;
        let topkv = Tensor::new(&[[0u32, 1], [1, 1], [2, 3], [3, 0]], &dev)?;
        let wv = Tensor::new(&[[0.6f32, 0.4], [0.7, 0.3], [0.5, 0.5], [0.2, 0.8]], &dev)?;
        let (wantv, want_idsv) = moe.dispatch(&xv, &topkv, &wv, 4, false)?;

        let norm = || rms_from_f32(&[1.0; 8], 8, &dev);
        let mut layers = [Layer {
            mixer: Mixer::Attention(tiny_attention(&dev, false, false)?),
            residual: Residual::PreNorm {
                attn_norm: norm()?,
                ffn_norm: norm()?,
            },
            ffn: FeedForward::Moe(moe),
        }];
        assert!(cuda::attach_resident(&mut layers, &dev));
        let FeedForward::Moe(ref m) = layers[0].ffn else {
            unreachable!()
        };
        let cache = m.gate_up_cache.as_ref().expect("resident GateUpCache attached");
        assert!(cache.all_experts_permanently_resident());

        let (got1, got_ids1) = m.dispatch(&x1, &topk1, &w1, 1, false)?;
        assert_eq!(got_ids1, want_ids1);
        assert!(got1.device().is_cuda());
        let (gotv, got_idsv) = m.dispatch(&xv, &topkv, &wv, 4, true)?;
        assert_eq!(got_idsv, want_idsv);
        assert!(gotv.device().is_cuda());

        for (label, got, want) in [("decode", &got1, &want1), ("verify", &gotv, &wantv)] {
            let g = got.to_vec2::<f32>()?;
            let e = want.to_vec2::<f32>()?;
            for (r, (gr, er)) in g.iter().zip(&e).enumerate() {
                let ref_norm = er.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let err_norm = gr
                    .iter()
                    .zip(er)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt();
                assert!(
                    err_norm / ref_norm < 3e-2,
                    "{label} row {r}: rel_err={}",
                    err_norm / ref_norm
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_gate_up_cache_rejects_raw_down_for_full_but_keeps_gu_only() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (rows, hidden) = (256usize, 256usize);
        let q4k = |shape: (usize, usize)| -> Result<Weight> {
            let t = Tensor::zeros(shape, DType::F32, &Device::Cpu)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&t, GgmlDType::Q4K)?)?))
        };
        let raw_down = || -> Result<Weight> {
            let q = crate::mmap_tensor::owned_qtensor_raw::<crate::mxfp4::BlockMxfp4>(
                &vec![0u8; hidden * 8 * 17],
                (hidden, rows).into(),
            )?;
            assert_eq!(q.dtype(), GgmlDType::Q2K, "MXFP4 reports placeholder Q2_K dtype");
            assert!(!crate::moe::device_decodable(&q));
            Ok(Weight::Candle(QMatMul::from_qtensor(q)?))
        };
        let mut moe = tiny_moe(&Device::Cpu, true)?;
        moe.parallel_decode = true;
        moe.n_expert_used = 2;
        for expert in &mut moe.experts {
            expert.gate = Some(q4k((rows, hidden))?);
            expert.up = q4k((rows, hidden))?;
            expert.down = raw_down()?;
            expert.prefetch = None;
        }
        let norm = || rms_from_f32(&[1.0; 8], 8, &Device::Cpu);
        let layers = [Layer {
            mixer: Mixer::Attention(tiny_attention(&Device::Cpu, false, false)?),
            residual: Residual::PreNorm { attn_norm: norm()?, ffn_norm: norm()? },
            ffn: FeedForward::Moe(moe),
        }];
        let budget = 64u64 << 20;
        assert!(
            cuda::GateUpCache::new(&layers, &dev, budget, true).is_none(),
            "raw MXFP4 down tensor (placeholder Q2_K dtype) must reject full slots"
        );
        assert!(
            cuda::GateUpCache::new(&layers, &dev, budget, false).is_some(),
            "eligible Q4_K gate/up slots must remain usable when only down is raw"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_q8_0_attaches_and_dispatches_without_parallel_decode() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (rows, hidden) = (256usize, 256usize);
        let q8 = |shape: (usize, usize)| -> Result<Weight> {
            let t = Tensor::randn(0f32, 0.05, shape, &Device::Cpu)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&t, GgmlDType::Q8_0)?)?))
        };
        let mut moe = tiny_moe(&Device::Cpu, true)?;
        moe.parallel_decode = false;
        moe.n_expert_used = 2;
        for expert in &mut moe.experts {
            expert.gate = Some(q8((rows, hidden))?);
            expert.up = q8((rows, hidden))?;
            expert.down = q8((hidden, rows))?;
            expert.prefetch = None;
        }
        let x_cpu = Tensor::randn(0f32, 0.5, (1, hidden), &Device::Cpu)?;
        let x_gpu = x_cpu.to_device(&dev)?;
        let topk_cpu = Tensor::from_vec(vec![0u32, 1], (1, 2), &Device::Cpu)?;
        let topk_gpu = topk_cpu.to_device(&dev)?;
        let w_cpu = Tensor::from_vec(vec![0.6f32, 0.4], (1, 2), &Device::Cpu)?;
        let w_gpu = w_cpu.to_device(&dev)?;

        let (want, want_ids) = moe.dispatch(&x_cpu, &topk_cpu, &w_cpu, 1, false)?;
        let norm = || rms_from_f32(&[1.0; 8], 8, &Device::Cpu);
        let mut layers = [Layer {
            mixer: Mixer::Attention(tiny_attention(&Device::Cpu, false, false)?),
            residual: Residual::PreNorm { attn_norm: norm()?, ffn_norm: norm()? },
            ffn: FeedForward::Moe(moe),
        }];
        let _res = cuda::try_attach(
            &mut layers,
            &dev,
            64u64 << 20,
            crate::residency::CpuResidency::new(Vec::new()),
        )
        .ok()
        .expect("Q8_0 MoE should attach fused GateUpCache");
        let FeedForward::Moe(ref attached) = layers[0].ffn else {
            unreachable!();
        };
        let cache = attached
            .gate_up_cache
            .as_ref()
            .expect("Q8_0 MoE with parallel_decode=false must attach GateUpCache");
        assert!(cache.full, "Q8_0 experts should attach full CUDA slots");
        cache.acquire(attached.layer, 0);
        cache.acquire(attached.layer, 1);

        let (got, got_ids) = attached.dispatch(&x_gpu, &topk_gpu, &w_gpu, 1, false)?;
        assert_eq!(got_ids, want_ids);
        let diff = (got.to_device(&Device::Cpu)? - want)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff < 1e-2, "Q8_0 CUDA GateUpCache dispatch vs CPU diff={diff}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_non_fused_q4_0_and_streamed_moe_fall_back_to_whole_expert_cache() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (rows, hidden) = (256usize, 256usize);
        let mk_moe = |dtype: GgmlDType| -> Result<Vec<Layer>> {
            let mk_w = |shape: (usize, usize)| -> Result<Weight> {
                let t = Tensor::randn(0f32, 0.05, shape, &Device::Cpu)?;
                Ok(Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&t, dtype)?)?))
            };
            let mut moe = tiny_moe(&Device::Cpu, true)?;
            moe.n_expert_used = 2;
            for expert in &mut moe.experts {
                expert.gate = Some(mk_w((rows, hidden))?);
                expert.up = mk_w((rows, hidden))?;
                expert.down = mk_w((hidden, rows))?;
                expert.prefetch = None;
            }
            let norm = || rms_from_f32(&[1.0; 8], 8, &Device::Cpu);
            Ok(vec![Layer {
                mixer: Mixer::Attention(tiny_attention(&Device::Cpu, false, false)?),
                residual: Residual::PreNorm {
                    attn_norm: norm()?,
                    ffn_norm: norm()?,
                },
                ffn: FeedForward::Moe(moe),
            }])
        };

        // 1. Q4_0 host experts on CUDA: GateUpCache rejects, must fall back to whole-expert cache.
        let mut q4_0_layers = mk_moe(GgmlDType::Q4_0)?;
        let _res = attach_host_expert_cache(
            &mut q4_0_layers,
            &dev,
            &dev,
            64u64 << 20,
            true,
            true,
            crate::residency::CpuResidency::new(Vec::new()),
        );
        let FeedForward::Moe(ref m) = q4_0_layers[0].ffn else {
            unreachable!()
        };
        assert!(m.gate_up_cache.is_none(), "Q4_0 must not attach fused GateUpCache");
        assert!(
            m.device_cache.is_some(),
            "Q4_0 with positive CUDA cache budget must fall back to whole-expert device cache"
        );

        // 2. Streamed load (try_fused_cuda = false) with Q4_K host experts: must attach whole-expert cache.
        let mut streamed_layers = mk_moe(GgmlDType::Q4K)?;
        let _res2 = attach_host_expert_cache(
            &mut streamed_layers,
            &dev,
            &dev,
            64u64 << 20,
            false,
            true,
            crate::residency::CpuResidency::new(Vec::new()),
        );
        let FeedForward::Moe(ref m2) = streamed_layers[0].ffn else {
            unreachable!()
        };
        assert!(m2.gate_up_cache.is_none());
        assert!(
            m2.device_cache.is_some(),
            "streamed Q4_K MoE with positive CUDA cache budget must fall back to whole-expert device cache"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_q4k_cache_overlap_matches_host_with_duplicates() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (rows, hidden) = (512usize, 256usize);
        let weight = |dtype, shape: (usize, usize)| -> Result<Weight> {
            let t = Tensor::randn(0f32, 0.05, shape, &Device::Cpu)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&t, dtype)?)?))
        };
        for full in [true, false] {
            let mut moe = tiny_moe(&Device::Cpu, true)?;
            moe.parallel_decode = true;
            moe.n_expert_used = 6;
            for expert in &mut moe.experts {
                expert.gate = Some(weight(GgmlDType::Q4K, (rows, hidden))?);
                expert.up = weight(GgmlDType::Q4K, (rows, hidden))?;
                expert.down = weight(GgmlDType::Q4K, (hidden, rows))?;
            }
            let x = Tensor::randn(0f32, 1f32, (1, hidden), &Device::Cpu)?.to_device(&dev)?;
            // Mixed hits {3, 1} and misses {0, 2}, with duplicates on both sides.
            let ids = Tensor::new(&[[3u32, 0, 1, 3, 0, 2]], &dev)?;
            let w = Tensor::new(&[[0.30f32, 0.15, 0.20, 0.12, 0.13, 0.10]], &dev)?;
            let (expected, exp_routes) = moe.dispatch(&x, &ids, &w, 1, false)?;
            let norm = || rms_from_f32(&[1.0; 8], 8, &Device::Cpu);
            let mut layers = [Layer {
                mixer: Mixer::Attention(tiny_attention(&Device::Cpu, false, false)?),
                residual: Residual::PreNorm { attn_norm: norm()?, ffn_norm: norm()? },
                ffn: FeedForward::Moe(moe),
            }];
            let slot_bytes = ((rows * hidden + 512) / 256
                * (2 * GgmlDType::Q4K.type_size() + if full { GgmlDType::Q4K.type_size() } else { 0 }))
                as u64;
            let cache = Arc::new(cuda::GateUpCache::new(&layers, &dev, slot_bytes * 2, full).unwrap());
            let FeedForward::Moe(m) = &mut layers[0].ffn else { unreachable!() };
            m.gate_up_cache = Some(cache.clone());
            cache.acquire(0, 3);
            cache.acquire(0, 1);

            let (actual, got_routes) = cache.decode_row(m, &x, &ids, &w)?;
            assert_eq!(got_routes, exp_routes);
            let report = cache.report();
            assert_eq!(report.stats.hits, 3, "full={full}: routes [3,1,3] should hit");
            assert_eq!(report.stats.misses, 3, "full={full}: routes [0,0,2] should miss");
            let g = actual.flatten_all()?.to_vec1::<f32>()?;
            let e = expected.flatten_all()?.to_vec1::<f32>()?;
            let ref_norm = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            let err_norm = g.iter().zip(&e).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
            let rel_err = err_norm / ref_norm;
            assert!(
                rel_err < 2e-2,
                "full={full}: overlapped mixed MoE Q8_1 rel_err={rel_err} >= 2e-2"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_decode_cached_row_batches_full_hits_and_skips_misses() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (rows, hidden) = (512usize, 256usize);
        let weight = |dtype, shape: (usize, usize)| -> Result<Weight> {
            let t = Tensor::randn(0f32, 0.05, shape, &Device::Cpu)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&t, dtype)?)?))
        };
        let mut moe = tiny_moe(&Device::Cpu, true)?;
        moe.parallel_decode = true;
        moe.n_expert_used = 4;
        for expert in &mut moe.experts {
            expert.gate = Some(weight(GgmlDType::Q4K, (rows, hidden))?);
            expert.up = weight(GgmlDType::Q4K, (rows, hidden))?;
            expert.down = weight(GgmlDType::Q6K, (hidden, rows))?;
        }
        let x = Tensor::randn(0f32, 1f32, (1, hidden), &Device::Cpu)?.to_device(&dev)?;
        let norm = || rms_from_f32(&[1.0; 8], 8, &Device::Cpu);
        let mut layers = [Layer {
            mixer: Mixer::Attention(tiny_attention(&Device::Cpu, false, false)?),
            residual: Residual::PreNorm { attn_norm: norm()?, ffn_norm: norm()? },
            ffn: FeedForward::Moe(moe),
        }];
        let slot_bytes = ((rows * hidden + 512) / 256
            * (2 * GgmlDType::Q4K.type_size() + GgmlDType::Q6K.type_size())) as u64;
        let cache = Arc::new(cuda::GateUpCache::new(&layers, &dev, slot_bytes * 2, true).unwrap());
        let FeedForward::Moe(m) = &mut layers[0].ffn else { unreachable!() };
        m.gate_up_cache = Some(cache.clone());
        cache.acquire(0, 3);
        cache.acquire(0, 1);

        // Cached {3, 1}, uncached {0, 2}: draft runs only [3, 1, 3] with rescaled weights.
        let ids = Tensor::new(&[[3u32, 0, 1, 3]], &dev)?;
        let w = Tensor::new(&[[0.4f32, 0.25, 0.2, 0.15]], &dev)?;
        let (got, kept) = {
            let _draft = crate::moe::CachedDraftScope::enter();
            m.dispatch(&x, &ids, &w, 1, false)?
        };
        assert_eq!(kept, vec![3, 1, 3]);
        assert!(got.device().is_cuda(), "full Tier-1 cached draft should stay on CUDA");
        // Verify stats untouched by draft.
        assert_eq!((cache.report().stats.hits, cache.report().stats.misses), (0, 0));

        // Compare against running the rescaled routes directly through decode_row.
        let scale = 1.0f32 / (0.4 + 0.2 + 0.15);
        let ids_kept = Tensor::new(&[[3u32, 1, 3]], &dev)?;
        let w_kept = Tensor::new(&[[0.4 * scale, 0.2 * scale, 0.15 * scale]], &dev)?;
        let (want, _) = cache.decode_row(m, &x, &ids_kept, &w_kept)?;
        let g = got.flatten_all()?.to_vec1::<f32>()?;
        let e = want.flatten_all()?.to_vec1::<f32>()?;
        for (i, (&a, &b)) in g.iter().zip(&e).enumerate() {
            assert!((a - b).abs() <= 1e-6, "idx {i}: draft={a} ref={b}");
        }

        // All uncached -> zero tensor, empty routes.
        let miss_ids = Tensor::new(&[[0u32, 2, 0, 2]], &dev)?;
        let (zero, empty) = {
            let _draft = crate::moe::CachedDraftScope::enter();
            m.dispatch(&x, &miss_ids, &w, 1, false)?
        };
        assert!(empty.is_empty());
        assert!(zero.flatten_all()?.to_vec1::<f32>()?.iter().all(|&v| v == 0.0));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn check_cuda_cache(dtype: GgmlDType, full: bool, rows: usize, hidden: usize) -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let weight = |dtype, shape: (usize, usize)| -> Result<Weight> {
            let t = Tensor::randn(0f32, 0.05, shape, &Device::Cpu)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&t, dtype)?)?))
        };
        let mut moe = tiny_moe(&Device::Cpu, true)?;
        moe.parallel_decode = true;
        moe.n_expert_used = 4;
        for expert in &mut moe.experts {
            expert.gate = Some(weight(GgmlDType::Q4K, (rows, hidden))?);
            expert.up = weight(GgmlDType::Q4K, (rows, hidden))?;
            expert.down = weight(dtype, (hidden, rows))?;
        }
        let x = Tensor::randn(0f32, 1f32, (2, hidden), &Device::Cpu)?
            .to_device(&dev)?.narrow(0, 1, 1)?;
        let ids = Tensor::new(&[[3u32, 1, 3, 0]], &dev)?;
        let w = Tensor::new(&[[0.5f32, 0.3, 0.15, 0.05]], &dev)?;
        let (expected, routes) = moe.dispatch(&x, &ids, &w, 1, false)?;
        let same = Tensor::new(&[[1u32; 4]], &dev)?;
        let (all_hits, _) = moe.dispatch(&x, &same, &w, 1, false)?;
        let norm = || rms_from_f32(&[1.0; 8], 8, &Device::Cpu);
        let mut layers = [Layer {
            mixer: Mixer::Attention(tiny_attention(&Device::Cpu, false, false)?),
            residual: Residual::PreNorm { attn_norm: norm()?, ffn_norm: norm()? },
            ffn: FeedForward::Moe(moe),
        }];
        let slot = (2 * (rows * hidden + 512) / GgmlDType::Q4K.block_size()
            * GgmlDType::Q4K.type_size()
            + if full {
                (rows * hidden + 512) / dtype.block_size() * dtype.type_size()
            } else {
                0
            }) as u64;
        assert!(cuda::GateUpCache::new(&layers, &dev, slot - 1, full).is_none());
        let cache = Arc::new(cuda::GateUpCache::new(&layers, &dev, slot, full).unwrap());
        let FeedForward::Moe(m) = &mut layers[0].ffn else { unreachable!() };
        m.gate_up_cache = Some(cache.clone());
        let assert_close = |got: &Tensor, want: &Tensor, rel_tol: f32| -> Result<()> {
            let g = got.to_vec2::<f32>()?;
            let w = want.to_vec2::<f32>()?;
            assert_eq!(g.len(), w.len(), "row count mismatch");
            for (r, (gr, wr)) in g.iter().zip(&w).enumerate() {
                assert_eq!(gr.len(), wr.len(), "col count mismatch at row {r}");
                let ref_norm = wr.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let err_norm = gr
                    .iter()
                    .zip(wr)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt();
                let rel_err = err_norm / ref_norm;
                assert!(
                    rel_err <= rel_tol,
                    "row {r} mismatch: rel_err {rel_err} > tol {rel_tol}"
                );
            }
            Ok(())
        };
        // Q8_1 + __dp4a quantizes activations to int8 per 32-element block.
        let tol = 3e-2;
        assert_eq!(cache.report().slots, 1);
        for id in [3, 1] {
            cache.acquire(0, id);
            let (actual, got) = m.dispatch(&x, &ids, &w, 1, false)?;
            assert_eq!(got, routes);
            assert_close(&actual, &expected, tol)?;
        }
        let report = cache.report();
        assert!(report.resident_bytes <= report.budget_bytes);
        assert_eq!(report.stats.hits, 3);
        assert_eq!(report.stats.misses, 5);
        assert_eq!(report.stats.evictions, 1);

        // Every route can now use the same resident pair without a host input.
        let (actual, _) = m.dispatch(&x, &same, &w, 1, false)?;
        assert_close(&actual, &all_hits, tol)?;
        assert_eq!(cache.report().stats.hits, 7);
        let batch = Tensor::cat(&[&x, &x.neg()?], 0)?;
        let ids = Tensor::cat(&[&ids, &same], 0)?;
        let weights = Tensor::cat(&[&w, &w], 0)?;
        let (plain, expected) = m.dispatch(&batch, &ids, &weights, 2, false)?;
        let (verified, got) = m.dispatch(&batch, &ids, &weights, 2, true)?;
        assert_eq!(got, expected);
        assert_close(&plain, &verified, tol)?;
        assert_eq!(cache.report().stats.hits, if full { 12 } else { 7 });
        Ok(())
    }

    /// The decode dispatch path must agree with the prefill bucketing path for
    /// the same token (they compute the same weighted expert sum).
    #[test]
    fn moe_prefill_matches_decode_path() -> Result<()> {
        let dev = Device::Cpu;
        let moe = tiny_moe(&dev, true)?;
        let row = Tensor::randn(0f32, 1f32, (1, 1, 8), &dev)?;
        let two = Tensor::cat(&[&row, &row], 1)?; // [1, 2, 8], identical rows
        let (out2, _) = moe.forward(&two, None, false)?; // prefill path (n_tokens = 2)
        let (out1, _) = moe.forward(&row, None, false)?; // decode path (n_tokens = 1)
        let a: Vec<f32> = out2.narrow(1, 1, 1)?.flatten_all()?.to_vec1()?;
        let b: Vec<f32> = out1.flatten_all()?.to_vec1()?;
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-4, "prefill vs decode diverge: {x} vs {y}");
        }
        Ok(())
    }

    fn tiny_attention(dev: &Device, fused: bool, gated: bool) -> Result<Attention> {
        tiny_attention_with_qsa(dev, fused, gated, None)
    }

    fn tiny_attention_with_qsa(
        dev: &Device,
        fused: bool,
        gated: bool,
        qsa: Option<qwen4exp::Qsa>,
    ) -> Result<Attention> {
        let (h, nh, nkv, hd) = (8usize, 2usize, 1usize, 4usize);
        let qd = nh * hd * if gated { 2 } else { 1 };
        let mk = |r: usize, c: usize| Tensor::randn(0f32, 1f32, (r, c), dev).unwrap();
        let bias = |n: usize| Some(Tensor::randn(0f32, 1f32, n, dev).unwrap());
        let (wq, wk, wv) = (mk(qd, h), mk(nkv * hd, h), mk(nkv * hd, h));
        let (bq, bk, bv) = (bias(qd), bias(nkv * hd), bias(nkv * hd));
        let qkv = if fused {
            Qkv::Fused {
                qkv: Linear {
                    w: lin(0, 0, &Tensor::cat(&[&wq, &wk, &wv], 0)?),
                    b: Some(Tensor::cat(&[bq.unwrap(), bk.unwrap(), bv.unwrap()], 0)?),
                },
                q_dim: qd,
                k_dim: nkv * hd,
                v_dim: nkv * hd,
            }
        } else {
            Qkv::Split {
                q: Linear { w: lin(0, 0, &wq), b: bq },
                k: Linear { w: lin(0, 0, &wk), b: bk },
                v: Linear { w: lin(0, 0, &wv), b: bv },
            }
        };
        Ok(Attention {
            qkv,
            o: Linear { w: lin(h, nh * hd, &mk(h, nh * hd)), b: None },
            q_norm: Some(rms_from_f32(&vec![1.0; hd], hd, dev)?),
            k_norm: Some(rms_from_f32(&vec![1.0; hd], hd, dev)?),
            gated,
            rope: Arc::new(Rope::new(hd, 10_000.0, 64, RopeStyle::Neox, dev)?),
            qsa,
            n_head: nh,
            n_kv_head: nkv,
            head_dim: hd,
            scale: 1.0 / (hd as f64).sqrt(),
            kv_type: crate::kv_compress::kv_cache_type_for_load(),
        })
    }

    /// Per-head Q/K norms reshape correctly and the KV cache appends along the
    /// sequence dim with the transposed per-head layout, with and without the
    /// output gate.
    #[test]
    fn attention_qk_norm_and_kv_cache_shapes() -> Result<()> {
        let dev = Device::Cpu;
        let (h, nkv, hd) = (8usize, 1usize, 4usize);
        for gated in [false, true] {
            let attn = tiny_attention(&dev, false, gated)?;
            let mut state = LayerState::default();

            let xs = Tensor::randn(0f32, 1f32, (1, 3, h), &dev)?;
            let out = attn.forward(&mut state, &xs, None, 0, None)?;
            assert_eq!(out.dims(), &[1, 3, h]);
            let cache = state.kv.as_ref().expect("cache after prefill");
            assert_eq!(cache.len(), 3);
            // Buffers are [b, n_kv_head, cap, d] with cap = the initial capacity.
            assert_eq!(
                (cache.k().dim(1)?, cache.k().dim(3)?),
                (nkv, hd),
                "k cache must be [b, n_kv_head, cap, head_dim]"
            );
            assert_eq!((cache.v().dim(1)?, cache.v().dim(3)?), (nkv, hd));

            // Decode appends one more position.
            let _ = attn.forward(
                &mut state,
                &Tensor::randn(0f32, 1f32, (1, 1, h), &dev)?,
                None,
                3,
                None,
            )?;
            let cache = state.kv.as_ref().expect("cache after decode");
            assert_eq!(cache.len(), 4);
            assert_eq!((cache.k().dim(1)?, cache.k().dim(3)?), (nkv, hd));
            assert_eq!((cache.v().dim(1)?, cache.v().dim(3)?), (nkv, hd));
        }
        Ok(())
    }

    #[test]
    fn attention_rewind_truncates_stale_cache_before_prefill() -> Result<()> {
        let dev = Device::Cpu;
        let h = 8usize;
        let attn = tiny_attention(&dev, false, false)?;
        let xs = Tensor::randn(0f32, 1f32, (1, 5, h), &dev)?;

        let mut stale = LayerState::default();
        let _ = attn.forward(&mut stale, &xs, None, 0, None)?;
        let mask = crate::moe::causal_mask(2, 3, &dev)?;
        let got = attn.forward(&mut stale, &xs.narrow(1, 3, 2)?, Some(&mask), 3, None)?;

        let mut rewound = LayerState::default();
        let _ = attn.forward(&mut rewound, &xs.narrow(1, 0, 3)?, None, 0, None)?;
        let want = attn.forward(&mut rewound, &xs.narrow(1, 3, 2)?, Some(&mask), 3, None)?;

        assert_eq!(got.dims(), want.dims());
        let max_delta = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_delta < 1e-6, "max delta {max_delta}");
        assert_eq!(stale.kv.as_ref().unwrap().len(), 5);
        Ok(())
    }

    #[test]
    fn qsa_attention_rewind_matches_clean_prefix() -> Result<()> {
        let dev = Device::Cpu;
        let qsa = qwen4exp::tiny_qsa_for_test(&dev)?;
        let attn = tiny_attention_with_qsa(&dev, false, false, Some(qsa))?;
        let xs = Tensor::randn(0f32, 1f32, (1, 9, 8), &dev)?;
        let replacement = Tensor::randn(0f32, 1f32, (1, 3, 8), &dev)?;

        let mut stale = LayerState::default();
        let _ = attn.forward(&mut stale, &xs, None, 0, None)?;
        let got = attn.forward(&mut stale, &replacement, None, 5, None)?;

        let mut clean = LayerState::default();
        let _ = attn.forward(&mut clean, &xs.narrow(1, 0, 5)?, None, 0, None)?;
        let want = attn.forward(&mut clean, &replacement, None, 5, None)?;

        let max_delta = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_delta < 1e-6, "max delta {max_delta}");
        assert_eq!(stale.kv.as_ref().unwrap().len(), 8);
        Ok(())
    }

    /// A fused `attn_qkv` (+ bias) is the same projection as split Q/K/V
    /// (+ biases) with the weights stacked.
    #[test]
    fn fused_qkv_matches_split_qkv() -> Result<()> {
        let dev = Device::Cpu;
        let split = tiny_attention(&dev, false, false)?;
        let Qkv::Split { q, k, v } = &split.qkv else { unreachable!() };
        let (Weight::Candle(QMatMul::Tensor(wq)), Weight::Candle(QMatMul::Tensor(wk)), Weight::Candle(QMatMul::Tensor(wv))) =
            (&q.w, &k.w, &v.w)
        else {
            unreachable!()
        };
        let fused = Qkv::Fused {
            qkv: Linear {
                w: lin(0, 0, &Tensor::cat(&[wq, wk, wv], 0)?),
                b: Some(Tensor::cat(&[q.b.clone().unwrap(), k.b.clone().unwrap(), v.b.clone().unwrap()], 0)?),
            },
            q_dim: wq.dim(0)?,
            k_dim: wk.dim(0)?,
            v_dim: wv.dim(0)?,
        };
        let xs = Tensor::randn(0f32, 1f32, (1, 3, 8), &dev)?;
        let (a, b) = (split.qkv.forward(&xs, None)?, fused.forward(&xs, None)?);
        for (x, y) in [(a.0, b.0), (a.1, b.1), (a.2, b.2)] {
            let d = (x - y)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(d < 1e-5, "fused vs split projection diverge: {d}");
        }
        Ok(())
    }

    /// The legacy `ssm_in` projection (per key head `[q, k, v, z]`) must
    /// regroup into exactly the `attn_qkv` + `attn_gate` split the current
    /// converter writes.
    #[test]
    fn legacy_ssm_in_regroups_into_split_projection() -> Result<()> {
        let dev = Device::Cpu;
        let c = SsmConfig { d_conv: 4, n_k_heads: 2, n_v_heads: 4, head_k_dim: 3, head_v_dim: 3, share: KeyHeadShare::Grouped };
        let (h, r) = (5usize, 2usize);
        let (hk, vr) = (c.head_k_dim, r * c.head_v_dim);
        let qkv = Tensor::randn(0f32, 1f32, (c.conv_dim(), h), &dev)?;
        let z = Tensor::randn(0f32, 1f32, (c.value_dim(), h), &dev)?;
        // Build the legacy per-key-head row layout from the split weights.
        let kd = c.key_dim();
        let mut rows = Vec::new();
        for g in 0..c.n_k_heads {
            rows.push(qkv.narrow(0, g * hk, hk)?);
            rows.push(qkv.narrow(0, kd + g * hk, hk)?);
            rows.push(qkv.narrow(0, 2 * kd + g * vr, vr)?);
            rows.push(z.narrow(0, g * vr, vr)?);
        }
        let legacy_w = Tensor::cat(&rows, 0)?;

        let net = |input: DeltaInput| GatedDeltaNet {
            input,
            ba: BetaAlpha::Fused(lin(0, 0, &Tensor::zeros((2 * c.n_v_heads, h), DType::F32, &dev).unwrap())),
            conv_w: Tensor::zeros((c.conv_dim(), c.d_conv), DType::F32, &dev).unwrap(),
            dt_bias: Tensor::zeros(c.n_v_heads, DType::F32, &dev).unwrap(),
            a: Tensor::zeros(c.n_v_heads, DType::F32, &dev).unwrap(),
            norm: rms_from_f32(&vec![1.0; c.head_v_dim], c.head_v_dim, &dev).unwrap(),
            out: lin(0, 0, &Tensor::zeros((h, c.value_dim()), DType::F32, &dev).unwrap()),
            ssm: c.clone(),
            sigmoid_gate: false,
            eps: 1e-6,
        };
        let split = net(DeltaInput::Split { qkv: lin(0, 0, &qkv), z: lin(0, 0, &z) });
        let legacy = net(DeltaInput::Legacy(lin(0, 0, &legacy_w)));
        let xs = Tensor::randn(0f32, 1f32, (3, h), &dev)?;
        let (a, b) = (split.project(&xs)?, legacy.project(&xs)?);
        for (x, y) in [(a.0, b.0), (a.1, b.1)] {
            let d = (x - y)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(d < 1e-6, "legacy regrouping diverges: {d}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_delta_matches_host_state_and_output_with_strided_v_and_scalar_tail() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (t, nk, nv, dk, dv) = (5, 2, 4, 3, 19);
        let data = |shape| Tensor::randn(0f32, 0.3, shape, &Device::Cpu)?.to_device(&dev);
        let qkv = data((t, 2 * nk * dk + nv * dv))?;
        let inputs = DeltaInputs {
            q: data((t, nk * dk))?.reshape((t, nk, dk))?,
            k: data((t, nk * dk))?.reshape((t, nk, dk))?,
            v: qkv.narrow(1, 2 * nk * dk, nv * dv)?,
            g: data((t, nv))?,
            beta: data((t, nv))?,
            qkv,
        };
        for share in [KeyHeadShare::Grouped, KeyHeadShare::Tiled] {
            let c = SsmConfig {
                d_conv: 4,
                n_k_heads: nk,
                n_v_heads: nv,
                head_k_dim: dk,
                head_v_dim: dv,
                share,
            };
            let mut host = DeltaMatrix::zeros(nv * dk * dv, &Device::Cpu)?;
            let mut gpu = DeltaMatrix::zeros(nv * dk * dv, &dev)?;
            for tokens in [t, 2] {
                let expected = inputs.run(&c, &mut host, tokens)?;
                let actual = inputs.run(&c, &mut gpu, tokens)?;
                assert_eq!(actual.to_vec3::<f32>()?, expected.to_vec3::<f32>()?);
                let (DeltaMatrix::Cuda(s), DeltaMatrix::Host(h)) = (&gpu, &host) else {
                    unreachable!()
                };
                assert_eq!(&s.to_vec1::<f32>()?, h);
            }
        }
        Ok(())
    }

    /// The host delta rule must match a direct transcription of llama.cpp's
    /// autoregressive recurrence (`S ← e^g S; u = β(v − Sᵀk); S += k uᵀ;
    /// o = Sᵀq/√d_k`) for both key-head sharing layouts, and continue
    /// identically when a sequence is split across calls.
    #[test]
    fn gated_delta_rule_matches_reference_recurrence() {
        for share in [KeyHeadShare::Grouped, KeyHeadShare::Tiled] {
            let c = SsmConfig {
                d_conv: 4,
                n_k_heads: 2,
                n_v_heads: 4,
                head_k_dim: 3,
                head_v_dim: 3,
                share,
            };
            let (t, nk, nv, dk, dv) = (5usize, 2usize, 4usize, 3usize, 3usize);
            let mut seed = 7u32;
            let mut rnd = |n: usize| -> Vec<f32> {
                (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
                    })
                    .collect()
            };
            let (q, k, v) = (rnd(t * nk * dk), rnd(t * nk * dk), rnd(t * nv * dv));
            let g: Vec<f32> = rnd(t * nv).iter().map(|x| -x.abs()).collect();
            let beta: Vec<f32> = rnd(t * nv).iter().map(|x| x + 0.5).collect();

            // Reference.
            let mut s_ref = vec![0f32; nv * dk * dv];
            let mut o_ref = vec![0f32; t * nv * dv];
            for tok in 0..t {
                for h in 0..nv {
                    let kh = match share {
                        KeyHeadShare::Grouped => h / (nv / nk),
                        KeyHeadShare::Tiled => h % nk,
                    };
                    let s = &mut s_ref[h * dk * dv..(h + 1) * dk * dv];
                    let kk = &k[(tok * nk + kh) * dk..][..dk];
                    let qq = &q[(tok * nk + kh) * dk..][..dk];
                    let vv = &v[(tok * nv + h) * dv..][..dv];
                    let e = g[tok * nv + h].exp();
                    s.iter_mut().for_each(|x| *x *= e);
                    let mut u = vec![0f32; dv];
                    for j in 0..dv {
                        let sk: f32 = (0..dk).map(|i| s[i * dv + j] * kk[i]).sum();
                        u[j] = beta[tok * nv + h] * (vv[j] - sk);
                    }
                    for i in 0..dk {
                        for j in 0..dv {
                            s[i * dv + j] += kk[i] * u[j];
                        }
                    }
                    for j in 0..dv {
                        o_ref[(tok * nv + h) * dv + j] =
                            (0..dk).map(|i| s[i * dv + j] * qq[i]).sum::<f32>() / (dk as f32).sqrt();
                    }
                }
            }

            // One call over the whole sequence…
            let mut s1 = vec![0f32; nv * dk * dv];
            let o1 = gated_delta_rule(&c, &q, &k, &v, &g, &beta, &mut s1, t);
            // …and two calls continuing the state.
            let mut s2 = vec![0f32; nv * dk * dv];
            let split = 2usize;
            let mut o2 = gated_delta_rule(
                &c,
                &q[..split * nk * dk],
                &k[..split * nk * dk],
                &v[..split * nv * dv],
                &g[..split * nv],
                &beta[..split * nv],
                &mut s2,
                split,
            );
            o2.extend(gated_delta_rule(
                &c,
                &q[split * nk * dk..],
                &k[split * nk * dk..],
                &v[split * nv * dv..],
                &g[split * nv..],
                &beta[split * nv..],
                &mut s2,
                t - split,
            ));
            for (name, got) in [("single", &o1), ("split", &o2)] {
                for (i, (a, b)) in got.iter().zip(&o_ref).enumerate() {
                    assert!((a - b).abs() < 1e-5, "{share:?} {name} output {i}: {a} vs {b}");
                }
            }
            for (a, b) in s1.iter().zip(&s_ref) {
                assert!((a - b).abs() < 1e-5, "{share:?} state diverges: {a} vs {b}");
            }
        }
    }

    /// `attention.key_length` must win over `embedding_length / head_count`
    /// (Qwen3-Coder: 128 vs 2048/32 = 64), and `norm_topk_prob` defaults to
    /// true when a conversion omits it.
    #[test]
    fn config_prefers_key_length_and_defaults_topk_norm() -> Result<()> {
        use std::collections::HashMap;
        let mut md = HashMap::new();
        let u = |v: u32| gguf_file::Value::U32(v);
        md.insert("qwen3moe.attention.head_count".into(), u(32));
        md.insert("qwen3moe.attention.head_count_kv".into(), u(4));
        md.insert("qwen3moe.block_count".into(), u(48));
        md.insert("qwen3moe.embedding_length".into(), u(2048));
        md.insert("qwen3moe.context_length".into(), u(262_144));
        md.insert(
            "qwen3moe.attention.layer_norm_rms_epsilon".into(),
            gguf_file::Value::F32(1e-6),
        );
        md.insert("qwen3moe.expert_count".into(), u(128));
        md.insert("qwen3moe.expert_used_count".into(), u(8));
        md.insert("qwen3moe.expert_feed_forward_length".into(), u(768));

        // No key_length, no norm_topk_prob: fallbacks apply.
        let cfg = Config::from_metadata(&md, "qwen3moe")?;
        assert_eq!(cfg.head_dim, 2048 / 32);
        assert!(cfg.expert_weights_norm, "norm_topk_prob must default to true");
        assert_eq!(cfg.n_expert, 128);
        assert_eq!(cfg.n_expert_used, 8);

        // Qwen3-Coder advertises key_length 128 explicitly.
        md.insert("qwen3moe.attention.key_length".into(), u(128));
        let cfg = Config::from_metadata(&md, "qwen3moe")?;
        assert_eq!(cfg.head_dim, 128);
        Ok(())
    }

    /// A LoRA delta on one biased projection, for F32, Q8_0 and Q4_K weights.
    /// `forward_lora − forward` is `s·B(A·x)` checked in f64 (the weight's
    /// quantization cancels); the delta lands before the bias, bit for bit
    /// `(W·x + Δ) + b`; without a delta `forward_lora` is `forward`; and on
    /// the fused quantized kernels one row alone gives the bits it gets in a
    /// batch.
    #[test]
    fn linear_lora_delta_matches_reference() -> Result<()> {
        use crate::lora::testing::{reference, values};
        use crate::lora::{LoraPair, SlotDelta};
        let dev = Device::Cpu;
        let (n_in, n_out, m, r, s) = (256usize, 12usize, 3usize, 4usize, 1.75f32);
        let vals = |n: usize, seed: u32| values(n, seed, 0.25);
        let xv = vals(m * n_in, 1);
        let x = Tensor::from_vec(xv.clone(), (1, m, n_in), &dev)?;
        let pair = LoraPair::new(vals(r * n_in, 2), vals(n_out * r, 3), r, n_in, n_out, &dev)?;
        let terms = vec![(Arc::new(pair), s)];
        let delta = SlotDelta::from_terms(terms.clone());
        let bias = Tensor::from_vec(vals(n_out, 5), n_out, &dev)?;
        let flat = |t: Tensor| t.flatten_all()?.to_vec1::<f32>();
        for dtype in [GgmlDType::F32, GgmlDType::Q8_0, GgmlDType::Q4K] {
            let w = Tensor::from_vec(vals(n_out * n_in, 4), (n_out, n_in), &dev)?;
            let lin = Linear {
                w: Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&w, dtype)?)?),
                b: Some(bias.clone()),
            };
            assert_eq!(lin.w.dims(), Some((n_out, n_in)));
            let base = flat(lin.forward(&x)?)?;
            let with = flat(lin.forward_lora(&x, Some(&delta))?)?;
            assert_eq!(
                flat(lin.forward_lora(&x, None)?)?,
                base,
                "{dtype:?}: no delta"
            );
            let manual = delta.apply(&x, lin.w.forward(&x)?)?.broadcast_add(&bias)?;
            assert_eq!(flat(manual)?, with, "{dtype:?}: delta before bias");
            // `base + s·B(A·x)` in f64.
            let want = reference(&terms, &xv, &base, n_in, n_out);
            for (i, ((&y0, &y1), &w)) in base.iter().zip(&with).zip(&want).enumerate() {
                let tol = 1e-6 * (1.0 + y0.abs() as f64 + y1.abs() as f64);
                let (got, want) = (y1 as f64 - y0 as f64, w - y0 as f64);
                let (row, o) = (i / n_out, i % n_out);
                assert!(
                    (got - want).abs() < tol,
                    "{dtype:?} [{row}, {o}]: {got} vs {want}"
                );
            }
            #[cfg(target_arch = "x86_64")]
            if dtype != GgmlDType::F32 {
                for row in 0..m {
                    let one = Tensor::from_vec(
                        xv[row * n_in..(row + 1) * n_in].to_vec(),
                        (1, 1, n_in),
                        &dev,
                    )?;
                    let got = flat(lin.forward_lora(&one, Some(&delta))?)?;
                    assert_eq!(
                        got,
                        with[row * n_out..(row + 1) * n_out],
                        "{dtype:?} row {row}"
                    );
                }
            }
        }
        Ok(())
    }

    /// The fused DeltaNet CUDA kernels (gates, conv, l2) are bit-identical to
    /// the candle op sequences they replace.
    #[cfg(feature = "cuda")]
    #[test]
    fn fused_cuda_delta_kernels_match_unfused_bitwise() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for (t, nv) in [(1usize, 16usize), (5, 16), (3, 4)] {
            // gates: BetaAlpha::Cat layout [t, 2 * nv].
            let y = Tensor::randn(0f32, 1f32, (t, 2 * nv), &dev)?;
            let dt_bias = Tensor::randn(0f32, 1f32, nv, &dev)?;
            let a = Tensor::randn(0f32, 1f32, nv, &dev)?;
            let (b, alpha) = (y.narrow(1, 0, nv)?, y.narrow(1, nv, nv)?.contiguous()?);
            let want_g =
                crate::moe::softplus(&alpha.broadcast_add(&dt_bias)?)?.broadcast_mul(&a)?;
            let want_b = candle_nn::ops::sigmoid(&b)?;
            let (got_b, got_g) = super::delta_cuda::gates(&y, &dt_bias, &a, t, nv)?;
            assert_eq!(
                got_b.flatten_all()?.to_vec1::<f32>()?,
                want_b.flatten_all()?.to_vec1::<f32>()?,
                "delta gates beta t={t} nv={nv}"
            );
            assert_eq!(
                got_g.flatten_all()?.to_vec1::<f32>()?,
                want_g.flatten_all()?.to_vec1::<f32>()?,
                "delta gates g t={t} nv={nv}"
            );
        }
        // conv with several lengths, kernels and channels.
        for (t, dim, k) in [(1usize, 64usize, 4usize), (3, 32, 4), (1, 16, 2)] {
            let qkv = Tensor::randn(0f32, 1f32, (t, dim), &dev)?;
            let w = Tensor::randn(0f32, 1f32, (dim, k), &dev)?;
            let state0 = Tensor::randn(0f32, 1f32, (dim, k - 1), &dev)?;
            // unfused reference
            let inp = Tensor::cat(&[&state0, &qkv.t()?], 1)?;
            let mut acc = inp.narrow(1, 0, t)?.broadcast_mul(&w.narrow(1, 0, 1)?)?;
            for j in 1..k {
                acc = (acc + inp.narrow(1, j, t)?.broadcast_mul(&w.narrow(1, j, 1)?)?)?;
            }
            let want_out = candle_nn::ops::silu(&acc.t()?.contiguous()?)?;
            let want_state = inp.narrow(1, t, k - 1)?.contiguous()?;
            let mut state = state0.clone();
            let got = super::delta_cuda::conv(&qkv, &w, &mut state, t, dim, k)?;
            assert_eq!(
                got.flatten_all()?.to_vec1::<f32>()?,
                want_out.flatten_all()?.to_vec1::<f32>()?,
                "delta conv out t={t} dim={dim} k={k}"
            );
            assert_eq!(
                state.flatten_all()?.to_vec1::<f32>()?,
                want_state.flatten_all()?.to_vec1::<f32>()?,
                "delta conv state t={t} dim={dim} k={k}"
            );
        }
        // l2 norm over the head dims of a wider row.
        for (t, nk, dk) in [(1usize, 4usize, 128usize), (3, 4, 128), (2, 2, 32)] {
            let dim = 2 * nk * dk + 4;
            let mixed = Tensor::randn(0f32, 1f32, (t, dim), &dev)?;
            let eps = 1e-6f64;
            for (offset, name) in [(0usize, "q"), (nk * dk, "k")] {
                let want = l2_norm(
                    &mixed.narrow(1, offset, dk * nk)?.reshape((t, nk, dk))?,
                    eps,
                )?;
                let got = super::delta_cuda::l2(&mixed, t, nk, dk, dim, offset, eps as f32)?
                    .reshape((t, nk, dk))?;
                assert_eq!(
                    got.flatten_all()?.to_vec1::<f32>()?,
                    want.flatten_all()?.to_vec1::<f32>()?,
                    "delta l2 {name} t={t} nk={nk} dk={dk}"
                );
            }
        }
        Ok(())
    }

    /// The fused DeltaNet gated-RMSNorm kernel matches candle's rms_norm
    /// kernel followed by the sigmoid/silu and multiply kernels bit-for-bit.
    #[cfg(feature = "cuda")]
    #[test]
    fn fused_cuda_delta_norm_gate_matches_unfused_bitwise() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for (rows, ncols) in [(1usize, 128usize), (5, 128), (3, 512), (1, 1024)] {
            let o = Tensor::randn(0f32, 1f32, (rows, ncols), &dev)?;
            let alpha = Tensor::randn(0f32, 1f32, ncols, &dev)?;
            let z = Tensor::randn(0f32, 1f32, (rows, ncols), &dev)?;
            let eps = 1e-6f32;
            for silu_gate in [false, true] {
                let g = if silu_gate {
                    candle_nn::ops::silu(&z)?
                } else {
                    candle_nn::ops::sigmoid(&z)?
                };
                let want = (candle_nn::ops::rms_norm(&o, &alpha, eps)? * g)?;
                let got = super::delta_cuda::norm_gate(&o, &alpha, &z, rows, ncols, eps, silu_gate)?
                    .expect("fused norm_gate");
                assert_eq!(
                    got.flatten_all()?.to_vec1::<f32>()?,
                    want.flatten_all()?.to_vec1::<f32>()?,
                    "delta norm_gate rows={rows} ncols={ncols} silu={silu_gate}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn supports_whole_expert_cache_checks_uploadable_routed_layers() {
        use crate::gguf_ext::{GgufHeader, RawTensorInfo};
        let header = |tensors: &[(&str, u32)]| GgufHeader {
            version: 3,
            metadata: Default::default(),
            tensors: tensors
                .iter()
                .map(|&(name, dtype)| {
                    (
                        name.to_string(),
                        RawTensorInfo { dtype, dims: vec![4, 256, 256], offset: 0 },
                    )
                })
                .collect(),
            tensor_data_offset: 0,
        };
        // Q4_K (12) gate/up/down -> eligible.
        assert!(super::supports_whole_expert_cache(
            &header(&[
                ("blk.0.ffn_gate_exps.weight", 12),
                ("blk.0.ffn_up_exps.weight", 12),
                ("blk.0.ffn_down_exps.weight", 12),
            ]),
            &Device::Cpu,
        ));
        // All layers have a host-only (MXFP4 = 39) or unquantized (F32 = 0) projection -> false.
        assert!(!super::supports_whole_expert_cache(
            &header(&[
                ("blk.0.ffn_gate_exps.weight", 39),
                ("blk.0.ffn_up_exps.weight", 12),
                ("blk.0.ffn_down_exps.weight", 12),
            ]),
            &Device::Cpu,
        ));
        assert!(!super::supports_whole_expert_cache(
            &header(&[
                ("blk.0.ffn_gate_exps.weight", 0),
                ("blk.0.ffn_up_exps.weight", 12),
                ("blk.0.ffn_down_exps.weight", 12),
            ]),
            &Device::Cpu,
        ));
        // IQ2_XXS (16) gate/up with a Q4_K down -> eligible off Metal, rejected on Metal.
        let iq2_only = header(&[
            ("blk.0.ffn_gate_exps.weight", 16),
            ("blk.0.ffn_up_exps.weight", 16),
            ("blk.0.ffn_down_exps.weight", 12),
        ]);
        assert!(super::supports_whole_expert_cache(&iq2_only, &Device::Cpu));
        assert!(super::supports_whole_expert_cache_on(&iq2_only, false));
        assert!(!super::supports_whole_expert_cache_on(&iq2_only, true));
        // Mixed IQ2_XXS + Q4_K layers -> eligible on Metal via the Q4_K layer.
        let iq2_mixed = header(&[
            ("blk.0.ffn_gate_exps.weight", 16),
            ("blk.0.ffn_up_exps.weight", 16),
            ("blk.0.ffn_down_exps.weight", 12),
            ("blk.1.ffn_gate_exps.weight", 12),
            ("blk.1.ffn_up_exps.weight", 12),
            ("blk.1.ffn_down_exps.weight", 12),
        ]);
        assert!(super::supports_whole_expert_cache_on(&iq2_mixed, true));
        #[cfg(not(feature = "metal"))]
        {
            let metal = Device::Metal(candle_core::MetalDevice);
            assert!(!super::supports_whole_expert_cache(&iq2_only, &metal));
            assert!(super::supports_whole_expert_cache(&iq2_mixed, &metal));
        }
        // Mixed-format model with at least one fully uploadable layer -> true.
        assert!(super::supports_whole_expert_cache(
            &header(&[
                ("blk.0.ffn_gate_exps.weight", 39),
                ("blk.0.ffn_up_exps.weight", 12),
                ("blk.0.ffn_down_exps.weight", 12),
                ("blk.1.ffn_gate_exps.weight", 12),
                ("blk.1.ffn_up_exps.weight", 12),
                ("blk.1.ffn_down_exps.weight", 12),
            ]),
            &Device::Cpu,
        ));
        // Dense-only header -> false.
        assert!(!super::supports_whole_expert_cache(
            &header(&[
                ("blk.0.ffn_up.weight", 12),
                ("blk.0.ffn_down.weight", 12),
            ]),
            &Device::Cpu,
        ));
    }

    #[test]
    fn two_tier_on_publish_weak_ref_breaks_cycle() -> Result<()> {
        use crate::residency::DeviceResidency;
        let moe = tiny_moe(&Device::Cpu, false)?;
        let experts = moe.experts.clone();
        let make_upload = |list: Vec<Mlp>| {
            Arc::new(move |l: u32, e: u32| {
                (l == 0)
                    .then(|| list.get(e as usize))
                    .flatten()
                    .map(|m| Arc::new(DeviceExpert { mlp: m.clone(), bytes: 1024 }))
            })
        };
        let t1_pool = Arc::new(DeviceResidency::<DeviceExpert>::new(
            2048,
            1024,
            make_upload(experts.clone()),
        ));
        let t1_contains = {
            let pool = Arc::clone(&t1_pool);
            Arc::new(move |l: u32, e: u32| pool.contains(l, e))
        };
        let ov_pool = Arc::new(
            DeviceResidency::<DeviceExpert>::new(2048, 1024, make_upload(experts))
                .with_admission(Arc::new(move |l, e| !t1_contains(l, e))),
        );
        t1_pool.set_on_publish(ov_pool.release_on_publish());

        ov_pool.mark_hot(0, 1);
        ov_pool.acquire(0, 1);
        assert!(ov_pool.contains(0, 1));
        assert!(ov_pool.is_hot(0, 1));

        // Promoting (0, 1) into Tier-1 evicts and unmarks it in Tier-2.
        t1_pool.acquire(0, 1);
        assert!(!ov_pool.contains(0, 1));
        assert!(!ov_pool.is_hot(0, 1));

        let t1_weak = Arc::downgrade(&t1_pool);
        let ov_weak = Arc::downgrade(&ov_pool);
        drop(ov_pool);
        drop(t1_pool);

        assert!(t1_weak.upgrade().is_none(), "Tier-1 pool leaked via Arc cycle");
        assert!(ov_weak.upgrade().is_none(), "Tier-2 pool leaked via Arc cycle");
        Ok(())
    }

    #[test]
    fn overflow_after_ram_skips_gpu_for_ram_resident_experts() -> Result<()> {
        use crate::placement::ResolvedOverflowTierOrder;
        use crate::residency::DeviceResidency;
        use std::sync::atomic::Ordering;

        let moe = tiny_moe(&Device::Cpu, false)?;
        let experts = moe.experts.clone();
        let upload = Arc::new(move |l: u32, e: u32| {
            (l == 0)
                .then(|| experts.get(e as usize))
                .flatten()
                .map(|m| Arc::new(DeviceExpert { mlp: m.clone(), bytes: 1024 }))
        });
        let ov_pool = Arc::new(DeviceResidency::<DeviceExpert>::new(2048, 1024, upload));
        ov_pool.acquire(0, 0);

        let mut cache = DeviceCache::simple(Arc::clone(&ov_pool), Device::Cpu);
        cache.tier_order = ResolvedOverflowTierOrder::BeforeRam;
        assert!(
            cache.lookup_overflow(0, 0, true, None).is_some(),
            "BeforeRam should hit the overflow GPU cache"
        );
        assert_eq!(cache.ram_hits.load(Ordering::Relaxed), 0);

        cache.tier_order = ResolvedOverflowTierOrder::AfterRam;
        assert!(
            cache.lookup_overflow(0, 0, true, None).is_none(),
            "AfterRam should skip GPU-2 for a RAM-resident expert"
        );
        assert_eq!(cache.ram_hits.load(Ordering::Relaxed), 1);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_decode_matches_eager_across_kv_growth() -> Result<()> {
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let (h, inter, vocab) = (8usize, 16usize, 12usize);
        let mk_lin = |rows: usize, cols: usize, seed: f32| -> Result<Linear> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173 + seed).sin() * 0.15)
                .collect();
            let t = Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(&dev)?;
            Ok(Linear {
                w: Weight::Candle(QMatMul::Tensor(t)),
                b: None,
            })
        };
        let mk_layer = |idx: usize| -> Result<Layer> {
            let s = idx as f32 * 1.7;
            let attn = tiny_attention(&dev, idx == 0, idx == 1)?;
            let norm = || rms_from_f32(&[1.0; 8], h, &dev);
            let mlp = Mlp {
                gate: Some(mk_lin(inter, h, 1.0 + s)?.w),
                up: mk_lin(inter, h, 2.0 + s)?.w,
                down: mk_lin(h, inter, 3.0 + s)?.w,
                prefetch: None,
            };
            Ok(Layer {
                mixer: Mixer::Attention(attn),
                residual: Residual::PreNorm {
                    attn_norm: norm()?,
                    ffn_norm: norm()?,
                },
                ffn: FeedForward::Dense(mlp),
            })
        };
        let tok_w = Tensor::randn(0f32, 0.2f32, (vocab, h), &Device::Cpu)?.to_device(&dev)?;
        let out_lin = mk_lin(vocab, h, 5.0)?;
        let layers = vec![mk_layer(0)?, mk_layer(1)?];
        let mut weights = Weights {
            arch: "qwen3",
            tok_embeddings: TokenEmbedding::Dense(tok_w),
            layers,
            norm: HeadNorm::Rms(rms_from_f32(&[1.0; 8], h, &dev)?),
            output: out_lin,
            streams: 1,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert: 0,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            cuda_graph: None,
            hybrid_cuda_graph: None,
        };
        weights.cuda_graph = cuda_graph::CudaDecodeGraph::try_new(&weights);
        assert!(weights.cuda_graph.is_some(), "expected CUDA graph to attach");

        use crate::native_session::{LayerInput, LayerStack};
        let prefill_x: Vec<f32> = (0..4 * h).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();
        let xs_pre = Tensor::from_vec(prefill_x, (1, 4, h), &Device::Cpu)?.to_device(&dev)?;
        let mask = crate::moe::causal_mask(4, 0, &dev)?;
        let mut st_graph: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_eager: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let input_pre = LayerInput {
            mask: Some(&mask),
            offset: 0,
            tokens: &[],
            verify: false,
            lora: None,
        };
        for l in 0..2 {
            let _ = weights.layer(l, &mut st_graph, &xs_pre, &input_pre)?;
            let _ = weights.layer(l, &mut st_eager, &xs_pre, &input_pre)?;
        }

        // Run 20 single-token decode steps (positions 4..24), crossing `SeqKvCache::grow()`.
        for step in 0..20usize {
            let offset = 4 + step;
            let row: Vec<f32> = (0..h)
                .map(|i| ((step * h + i) as f32 * 0.31).sin() * 0.4)
                .collect();
            let xs = Tensor::from_vec(row, (1, 1, h), &Device::Cpu)?.to_device(&dev)?;

            let got = weights
                .fused_decode(&mut st_graph, &xs, offset)?
                .expect("CUDA graph decode returned None");

            let mut xe = xs.clone();
            let li = LayerInput {
                mask: None,
                offset,
                tokens: &[],
                verify: false,
                lora: None,
            };
            for l in 0..2 {
                xe = weights.layer(l, &mut st_eager, &xe, &li)?.0;
            }
            let want = weights.head(&xe.squeeze(1)?)?;
            let diff: f32 = (got - want)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            assert!(diff < 1e-4, "step {step} (offset={offset}): max_abs_diff={diff}");
        }
        let replays = weights.cuda_graph.as_ref().unwrap().replays();
        assert!(replays > 10, "expected >10 graph replays, got {replays}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_decode_f16_kv_matches_f32_across_kv_growth() -> Result<()> {
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let (h, inter, vocab) = (8usize, 16usize, 12usize);
        let mk_lin = |rows: usize, cols: usize, seed: f32| -> Result<Linear> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173 + seed).sin() * 0.15)
                .collect();
            let t = Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(&dev)?;
            Ok(Linear {
                w: Weight::Candle(QMatMul::Tensor(t)),
                b: None,
            })
        };
        let mk_layer = |idx: usize| -> Result<Layer> {
            let s = idx as f32 * 1.7;
            let attn = tiny_attention(&dev, idx == 0, idx == 1)?;
            let norm = || rms_from_f32(&[1.0; 8], h, &dev);
            let mlp = Mlp {
                gate: Some(mk_lin(inter, h, 1.0 + s)?.w),
                up: mk_lin(inter, h, 2.0 + s)?.w,
                down: mk_lin(h, inter, 3.0 + s)?.w,
                prefetch: None,
            };
            Ok(Layer {
                mixer: Mixer::Attention(attn),
                residual: Residual::PreNorm {
                    attn_norm: norm()?,
                    ffn_norm: norm()?,
                },
                ffn: FeedForward::Dense(mlp),
            })
        };
        let tok_w = Tensor::randn(0f32, 0.2f32, (vocab, h), &Device::Cpu)?.to_device(&dev)?;
        let out_lin = mk_lin(vocab, h, 5.0)?;
        let layers = vec![mk_layer(0)?, mk_layer(1)?];
        let mut weights = Weights {
            arch: "qwen3",
            tok_embeddings: TokenEmbedding::Dense(tok_w),
            layers,
            norm: HeadNorm::Rms(rms_from_f32(&[1.0; 8], h, &dev)?),
            output: out_lin,
            streams: 1,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert: 0,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            cuda_graph: None,
            hybrid_cuda_graph: None,
        };
        for l in &mut weights.layers {
            if let Mixer::Attention(a) = &mut l.mixer {
                a.kv_type = crate::kv_compress::KvCacheType::F16;
            }
        }
        weights.cuda_graph = cuda_graph::CudaDecodeGraph::try_new(&weights);
        assert!(weights.cuda_graph.is_some(), "expected CUDA graph to attach");

        use crate::attention::{kv_bytes, SeqKvCache};
        use crate::kv_compress::KvCacheType;
        use crate::native_session::{LayerInput, LayerStack};
        let prefill_x: Vec<f32> = (0..4 * h).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();
        let xs_pre = Tensor::from_vec(prefill_x, (1, 4, h), &Device::Cpu)?.to_device(&dev)?;
        let mask = crate::moe::causal_mask(4, 0, &dev)?;
        let mut st_graph: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_eager_f16: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_eager_f32: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let input_pre = LayerInput {
            mask: Some(&mask),
            offset: 0,
            tokens: &[],
            verify: false,
            lora: None,
        };
        // Pre-seed `st_eager_f32` with F32 caches so `cached_attention_typed`
        // keeps them F32 while `st_graph` and `st_eager_f16` allocate F16.
        for l in 0..2 {
            let dummy = Tensor::zeros((1, 1, 4, 4), DType::F32, &dev)?;
            st_eager_f32[l].kv = Some(SeqKvCache::new_typed(&dummy, &dummy, KvCacheType::F32)?);
            let _ = weights.layer(l, &mut st_graph, &xs_pre, &input_pre)?;
            let _ = weights.layer(l, &mut st_eager_f16, &xs_pre, &input_pre)?;
            let _ = weights.layer(l, &mut st_eager_f32, &xs_pre, &input_pre)?;
        }
        assert_eq!(st_graph[0].kv.as_ref().unwrap().cache_type(), KvCacheType::F16);
        assert_eq!(st_eager_f32[0].kv.as_ref().unwrap().cache_type(), KvCacheType::F32);
        assert_eq!(kv_bytes(&st_graph[0].kv) * 2, kv_bytes(&st_eager_f32[0].kv));

        // Run 20 single-token decode steps (positions 4..24), crossing `SeqKvCache::grow()`.
        for step in 0..20usize {
            let offset = 4 + step;
            let row: Vec<f32> = (0..h)
                .map(|i| ((step * h + i) as f32 * 0.31).sin() * 0.4)
                .collect();
            let xs = Tensor::from_vec(row, (1, 1, h), &Device::Cpu)?.to_device(&dev)?;

            let got = weights
                .fused_decode(&mut st_graph, &xs, offset)?
                .expect("CUDA graph F16 KV decode returned None");

            let mut xe16 = xs.clone();
            let mut xe32 = xs.clone();
            let li = LayerInput {
                mask: None,
                offset,
                tokens: &[],
                verify: false,
                lora: None,
            };
            for l in 0..2 {
                xe16 = weights.layer(l, &mut st_eager_f16, &xe16, &li)?.0;
                xe32 = weights.layer(l, &mut st_eager_f32, &xe32, &li)?.0;
            }
            let want_f16 = weights.head(&xe16.squeeze(1)?)?;
            let want_f32 = weights.head(&xe32.squeeze(1)?)?;
            let diff_f16: f32 = (&got - &want_f16)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            let diff_f32: f32 = (&got - &want_f32)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            assert!(
                diff_f16 < 1e-4,
                "step {step} (offset={offset}): graph vs eager F16 max_abs_diff={diff_f16}"
            );
            assert!(
                diff_f32 < 5e-3,
                "step {step} (offset={offset}): graph F16 vs eager F32 max_abs_diff={diff_f32}"
            );
        }
        assert_eq!(st_graph[0].kv.as_ref().unwrap().cache_type(), KvCacheType::F16);
        assert_eq!(kv_bytes(&st_graph[0].kv) * 2, kv_bytes(&st_eager_f32[0].kv));
        let replays = weights.cuda_graph.as_ref().unwrap().replays();
        assert!(replays > 10, "expected >10 graph replays, got {replays}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_decode_q8_kv_matches_eager_across_kv_growth() -> Result<()> {
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let (h, inter, vocab) = (8usize, 16usize, 12usize);
        let mk_lin = |rows: usize, cols: usize, seed: f32| -> Result<Linear> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173 + seed).sin() * 0.15)
                .collect();
            let t = Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(&dev)?;
            Ok(Linear {
                w: Weight::Candle(QMatMul::Tensor(t)),
                b: None,
            })
        };
        let mk_layer = |idx: usize| -> Result<Layer> {
            let s = idx as f32 * 1.7;
            let attn = tiny_attention(&dev, idx == 0, idx == 1)?;
            let norm = || rms_from_f32(&[1.0; 8], h, &dev);
            let mlp = Mlp {
                gate: Some(mk_lin(inter, h, 1.0 + s)?.w),
                up: mk_lin(inter, h, 2.0 + s)?.w,
                down: mk_lin(h, inter, 3.0 + s)?.w,
                prefetch: None,
            };
            Ok(Layer {
                mixer: Mixer::Attention(attn),
                residual: Residual::PreNorm {
                    attn_norm: norm()?,
                    ffn_norm: norm()?,
                },
                ffn: FeedForward::Dense(mlp),
            })
        };
        let tok_w = Tensor::randn(0f32, 0.2f32, (vocab, h), &Device::Cpu)?.to_device(&dev)?;
        let out_lin = mk_lin(vocab, h, 5.0)?;
        let layers = vec![mk_layer(0)?, mk_layer(1)?];
        let mut weights = Weights {
            arch: "qwen3",
            tok_embeddings: TokenEmbedding::Dense(tok_w),
            layers,
            norm: HeadNorm::Rms(rms_from_f32(&[1.0; 8], h, &dev)?),
            output: out_lin,
            streams: 1,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert: 0,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            cuda_graph: None,
            hybrid_cuda_graph: None,
        };
        for l in &mut weights.layers {
            if let Mixer::Attention(a) = &mut l.mixer {
                a.kv_type = crate::kv_compress::KvCacheType::Q8;
            }
        }
        weights.cuda_graph = cuda_graph::CudaDecodeGraph::try_new(&weights);
        assert!(weights.cuda_graph.is_some(), "expected CUDA graph to attach");

        use crate::attention::SeqKvCache;
        use crate::kv_compress::KvCacheType;
        use crate::native_session::{LayerInput, LayerStack};
        let prefill_x: Vec<f32> = (0..4 * h).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();
        let xs_pre = Tensor::from_vec(prefill_x, (1, 4, h), &Device::Cpu)?.to_device(&dev)?;
        let mask = crate::moe::causal_mask(4, 0, &dev)?;
        let mut st_graph: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_eager_q8: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_eager_f32: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let input_pre = LayerInput {
            mask: Some(&mask),
            offset: 0,
            tokens: &[],
            verify: false,
            lora: None,
        };
        for l in 0..2 {
            let dummy = Tensor::zeros((1, 1, 4, 4), DType::F32, &dev)?;
            st_eager_f32[l].kv = Some(SeqKvCache::new_typed(&dummy, &dummy, KvCacheType::F32)?);
            let _ = weights.layer(l, &mut st_graph, &xs_pre, &input_pre)?;
            let _ = weights.layer(l, &mut st_eager_q8, &xs_pre, &input_pre)?;
            let _ = weights.layer(l, &mut st_eager_f32, &xs_pre, &input_pre)?;
        }
        assert_eq!(st_graph[0].kv.as_ref().unwrap().cache_type(), KvCacheType::Q8);
        assert_eq!(st_graph[0].kv.as_ref().unwrap().k().dtype(), DType::U8);
        assert_eq!(st_eager_f32[0].kv.as_ref().unwrap().cache_type(), KvCacheType::F32);

        // Run 20 single-token decode steps (positions 4..24), crossing `SeqKvCache::grow()`
        // so both code and scale buffer pointers reallocate and trigger graph recapture.
        for step in 0..20usize {
            let offset = 4 + step;
            let row: Vec<f32> = (0..h)
                .map(|i| ((step * h + i) as f32 * 0.31).sin() * 0.4)
                .collect();
            let xs = Tensor::from_vec(row, (1, 1, h), &Device::Cpu)?.to_device(&dev)?;

            let got = weights
                .fused_decode(&mut st_graph, &xs, offset)?
                .expect("CUDA graph Q8 KV decode returned None");

            let mut xeq = xs.clone();
            let mut xe32 = xs.clone();
            let li = LayerInput {
                mask: None,
                offset,
                tokens: &[],
                verify: false,
                lora: None,
            };
            for l in 0..2 {
                xeq = weights.layer(l, &mut st_eager_q8, &xeq, &li)?.0;
                xe32 = weights.layer(l, &mut st_eager_f32, &xe32, &li)?.0;
            }
            let want_q8 = weights.head(&xeq.squeeze(1)?)?;
            let want_f32 = weights.head(&xe32.squeeze(1)?)?;
            let diff_q8: f32 = (&got - &want_q8)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            let diff_f32: f32 = (&got - &want_f32)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            assert!(
                diff_q8 < 1e-4,
                "step {step} (offset={offset}): graph vs eager Q8 max_abs_diff={diff_q8}"
            );
            assert!(
                diff_f32 < 2e-2,
                "step {step} (offset={offset}): graph Q8 vs eager F32 max_abs_diff={diff_f32}"
            );
        }
        assert_eq!(st_graph[0].kv.as_ref().unwrap().cache_type(), KvCacheType::Q8);
        let replays = weights.cuda_graph.as_ref().unwrap().replays();
        assert!(replays > 10, "expected >10 graph replays, got {replays}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_capture_does_not_interrupt_concurrent_prefill_and_readback() -> Result<()> {
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let (h, inter, vocab) = (8usize, 16usize, 12usize);
        let mk_lin = |rows: usize, cols: usize, seed: f32| -> Result<Linear> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173 + seed).sin() * 0.15)
                .collect();
            let t = Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(&dev)?;
            Ok(Linear {
                w: Weight::Candle(QMatMul::Tensor(t)),
                b: None,
            })
        };
        let mk_layer = |idx: usize| -> Result<Layer> {
            let s = idx as f32 * 1.7;
            let attn = tiny_attention(&dev, idx == 0, idx == 1)?;
            let norm = || rms_from_f32(&[1.0; 8], h, &dev);
            let mlp = Mlp {
                gate: Some(mk_lin(inter, h, 1.0 + s)?.w),
                up: mk_lin(inter, h, 2.0 + s)?.w,
                down: mk_lin(h, inter, 3.0 + s)?.w,
                prefetch: None,
            };
            Ok(Layer {
                mixer: Mixer::Attention(attn),
                residual: Residual::PreNorm {
                    attn_norm: norm()?,
                    ffn_norm: norm()?,
                },
                ffn: FeedForward::Dense(mlp),
            })
        };
        let tok_w = Tensor::randn(0f32, 0.2f32, (vocab, h), &Device::Cpu)?.to_device(&dev)?;
        let out_lin = mk_lin(vocab, h, 5.0)?;
        let layers = vec![mk_layer(0)?, mk_layer(1)?];
        let mut weights = Weights {
            arch: "qwen3",
            tok_embeddings: TokenEmbedding::Dense(tok_w),
            layers,
            norm: HeadNorm::Rms(rms_from_f32(&[1.0; 8], h, &dev)?),
            output: out_lin,
            streams: 1,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert: 0,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            cuda_graph: None,
            hybrid_cuda_graph: None,
        };
        weights.cuda_graph = cuda_graph::CudaDecodeGraph::try_new(&weights);
        assert!(weights.cuda_graph.is_some(), "expected CUDA graph to attach");
        let weights = Arc::new(weights);

        use crate::native_session::{LayerInput, LayerStack};
        let prefill_x: Vec<f32> = (0..4 * h).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();
        let xs_pre = Tensor::from_vec(prefill_x, (1, 4, h), &Device::Cpu)?.to_device(&dev)?;
        let mask = crate::moe::causal_mask(4, 0, &dev)?;
        let input_pre = LayerInput {
            mask: Some(&mask),
            offset: 0,
            tokens: &[],
            verify: false,
            lora: None,
        };

        // Compute isolated eager prefill + readback reference.
        let mut st_ref: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut xr = xs_pre.clone();
        for l in 0..2 {
            xr = weights.layer(l, &mut st_ref, &xr, &input_pre)?.0;
        }
        let ref_logits = weights.head(&xr.narrow(1, 3, 1)?.squeeze(1)?)?.squeeze(0)?.to_vec1::<f32>()?;

        // Seed Thread 1's decode cache before starting the concurrent race.
        let mut st_graph: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        for l in 0..2 {
            let _ = weights.layer(l, &mut st_graph, &xs_pre, &input_pre)?;
        }

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let w1 = Arc::clone(&weights);
        let b1 = Arc::clone(&barrier);
        let dev1 = dev.clone();
        let t_graph = std::thread::spawn(move || -> Result<()> {
            b1.wait();
            for step in 0..32usize {
                let offset = 4 + step;
                let row: Vec<f32> = (0..h)
                    .map(|i| ((step * h + i) as f32 * 0.31).sin() * 0.4)
                    .collect();
                let xs = Tensor::from_vec(row, (1, 1, h), &Device::Cpu)?.to_device(&dev1)?;
                let got = w1
                    .fused_decode(&mut st_graph, &xs, offset)?
                    .expect("CUDA graph decode returned None");
                let _ = got.squeeze(0)?.to_vec1::<f32>()?;
            }
            Ok(())
        });

        let w2 = Arc::clone(&weights);
        let b2 = Arc::clone(&barrier);
        let t_prefill = std::thread::spawn(move || -> Result<()> {
            b2.wait();
            for iter in 0..64usize {
                let mut st_b: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
                let mut xe = xs_pre.clone();
                let li = LayerInput {
                    mask: Some(&mask),
                    offset: 0,
                    tokens: &[],
                    verify: false,
                    lora: None,
                };
                for l in 0..2 {
                    xe = w2.layer(l, &mut st_b, &xe, &li)?.0;
                }
                let got = w2.head(&xe.narrow(1, 3, 1)?.squeeze(1)?)?.squeeze(0)?.to_vec1::<f32>()?;
                let diff = got
                    .iter()
                    .zip(&ref_logits)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff < 1e-4, "prefill iter {iter}: max_abs_diff={diff}");
            }
            Ok(())
        });

        t_graph.join().expect("graph thread panicked")?;
        t_prefill.join().expect("prefill thread panicked")?;
        let replays = weights.cuda_graph.as_ref().unwrap().replays();
        assert!(replays > 10, "expected >10 graph replays, got {replays}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_residual_add_rms_norm_matches_separate() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        for (rows, cols) in [(1usize, 8usize), (1, 128), (1, 1024), (3, 10), (4, 256)] {
            let x_v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.193).sin() * 0.7)
                .collect();
            let h_v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.271 + 0.5).cos() * 0.5)
                .collect();
            let w_v: Vec<f32> = (0..cols)
                .map(|i| 0.5 + ((i as f32) * 0.11).sin() * 0.3)
                .collect();
            let x = Tensor::from_vec(x_v, (1, rows, cols), &Device::Cpu)?.to_device(&dev)?;
            let h = Tensor::from_vec(h_v, (1, rows, cols), &Device::Cpu)?.to_device(&dev)?;
            let norm = rms_from_f32(&w_v, cols, &dev)?;

            let ref_sum = (&x + &h)?;
            let ref_norm = norm.forward(&ref_sum)?;
            let (got_sum, got_norm) = crate::cuda_fusions::residual_add_rms_norm(&x, &h, &norm)?
                .expect("expected fused kernel");
            let d_sum: f32 = (got_sum - ref_sum)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            let d_norm: f32 = (got_norm - ref_norm)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            assert!(
                d_sum < 1e-6 && d_norm < 1e-5,
                "rows={rows} cols={cols}: d_sum={d_sum}, d_norm={d_norm}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_qk_norm_rope_kv_append_matches_separate() -> Result<()> {
        use crate::attention::{cached_attention_cuda_decode_qk_fused, qk_norm_rope_kv_append_cuda_pos, KvCache, KvCacheType};
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let cuda_dev = dev.as_cuda_device()?;
        let (n_q, n_kv, hd, max_seq) = (8usize, 2usize, 64usize, 16usize);
        for (style, n_rot, use_norms, gated, ty) in [
            (RopeStyle::Neox, 64, true, false, KvCacheType::F32),
            (RopeStyle::Neox, 64, true, true, KvCacheType::F16),
            (RopeStyle::Neox, 32, true, false, KvCacheType::F32),
            (RopeStyle::Interleaved, 64, false, false, KvCacheType::F16),
        ] {
            let inv: Vec<f32> = (0..n_rot / 2)
                .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / n_rot as f32))
                .collect();
            let rope = Rope::from_inv_freq(inv, max_seq, 1.0, style, &dev)?;
            let q_norm_w: Vec<f32> = (0..hd).map(|i| 0.8 + (i as f32) * 0.005).collect();
            let k_norm_w: Vec<f32> = (0..hd).map(|i| 1.1 - (i as f32) * 0.003).collect();
            let q_norm = use_norms.then(|| rms_from_f32(&q_norm_w, hd, &dev)).transpose()?;
            let k_norm = use_norms.then(|| rms_from_f32(&k_norm_w, hd, &dev)).transpose()?;
            let q_head_stride = if gated { 2 * hd } else { hd };
            let q_cols = n_q * q_head_stride;

            let q_v: Vec<f32> = (0..q_cols).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
            let k_v: Vec<f32> = (0..n_kv * hd).map(|i| ((i as f32) * 0.17).cos() * 0.5).collect();
            let v_v: Vec<f32> = (0..n_kv * hd).map(|i| ((i as f32) * 0.23).sin() * 0.4).collect();
            let q_in = Tensor::from_vec(q_v, (1, 1, q_cols), &Device::Cpu)?.to_device(&dev)?;
            let k_in = Tensor::from_vec(k_v, (1, 1, n_kv * hd), &Device::Cpu)?.to_device(&dev)?;
            let v_in = Tensor::from_vec(v_v, (1, 1, n_kv * hd), &Device::Cpu)?.to_device(&dev)?;
            let pos = 5usize;
            let pos_dev = cuda_dev.clone_htod(&[pos as u32])?;

            // Reference path.
            let q_slice = if gated {
                q_in.reshape((1, 1, n_q, 2 * hd))?.narrow(3, 0, hd)?
            } else {
                q_in.reshape((1, 1, n_q, hd))?
            };
            let mut q_ref = q_slice.transpose(1, 2)?.contiguous()?;
            let mut k_ref = k_in.reshape((1, 1, n_kv, hd))?.transpose(1, 2)?.contiguous()?;
            let v_ref = v_in.reshape((1, 1, n_kv, hd))?.transpose(1, 2)?.contiguous()?;
            if let Some(n) = &q_norm {
                q_ref = per_head_norm(n, &q_ref)?;
            }
            if let Some(n) = &k_norm {
                k_ref = per_head_norm(n, &k_ref)?;
            }
            let q_ref = rope.apply_leading(&q_ref, pos)?;
            let k_ref = rope.apply_leading(&k_ref, pos)?;

            // Device-pos fused path.
            let mut kv_dev = crate::attention::SeqKvCache::new_typed(&k_ref, &v_ref, ty)?;
            kv_dev.reserve(pos + 1)?;
            let qn_arg = q_norm.as_ref().map(|n| (n.weight(), n.eps() as f32));
            let kn_arg = k_norm.as_ref().map(|n| (n.weight(), n.eps() as f32));
            let q_got = qk_norm_rope_kv_append_cuda_pos(
                &mut kv_dev,
                &q_in,
                &k_in,
                &v_in,
                qn_arg,
                kn_arg,
                &rope,
                &pos_dev,
                n_q,
                n_kv,
                hd,
                q_head_stride,
            )?
            .expect("expected fused device-pos kernel");
            let q_diff: f32 = (q_got - &q_ref)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            let k_stored = kv_dev.k().narrow(2, pos, 1)?.to_dtype(DType::F32)?;
            let v_stored = kv_dev.v().narrow(2, pos, 1)?.to_dtype(DType::F32)?;
            let k_diff: f32 = (k_stored - &k_ref)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            let v_diff: f32 = (v_stored - &v_ref)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            let tol = if ty == KvCacheType::F16 { 1e-3 } else { 1e-5 };
            assert!(
                q_diff < 1e-5 && k_diff < tol && v_diff < tol,
                "style={style:?} n_rot={n_rot} norms={use_norms} gated={gated} ty={ty:?}: q={q_diff} k={k_diff} v={v_diff}"
            );

            // Eager host-pos fused path (`offset = 0`, fresh cache).
            let mut kv_host: KvCache = None;
            let ctx_got = cached_attention_cuda_decode_qk_fused(
                &mut kv_host,
                ty,
                &q_in,
                &k_in,
                &v_in,
                qn_arg,
                kn_arg,
                &rope,
                0,
                n_q,
                n_kv,
                hd,
                q_head_stride,
                1.0 / (hd as f64).sqrt(),
            )?
            .expect("expected eager fused attention");
            assert_eq!(kv_host.as_ref().unwrap().len(), 1);
            assert_eq!(ctx_got.dims(), [1, 1, n_q * hd]);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_graph_decode_greedy_matches_eager_and_falls_back_on_nan() -> Result<()> {
        use crate::native_session::{FusedDecodeOut, LayerInput, LayerStack};
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let (h, inter, vocab) = (8usize, 16usize, 12usize);
        let mk_lin = |rows: usize, cols: usize, seed: f32| -> Result<Linear> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173 + seed).sin() * 0.15)
                .collect();
            let t = Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(&dev)?;
            Ok(Linear {
                w: Weight::Candle(QMatMul::Tensor(t)),
                b: None,
            })
        };
        let mk_layer = |idx: usize| -> Result<Layer> {
            let s = idx as f32 * 1.7;
            let attn = tiny_attention(&dev, idx == 0, idx == 1)?;
            let norm = || rms_from_f32(&[1.0; 8], h, &dev);
            let mlp = Mlp {
                gate: Some(mk_lin(inter, h, 1.0 + s)?.w),
                up: mk_lin(inter, h, 2.0 + s)?.w,
                down: mk_lin(h, inter, 3.0 + s)?.w,
                prefetch: None,
            };
            Ok(Layer {
                mixer: Mixer::Attention(attn),
                residual: Residual::PreNorm {
                    attn_norm: norm()?,
                    ffn_norm: norm()?,
                },
                ffn: FeedForward::Dense(mlp),
            })
        };
        let tok_w = Tensor::randn(0f32, 0.2f32, (vocab, h), &Device::Cpu)?.to_device(&dev)?;
        let out_lin = mk_lin(vocab, h, 5.0)?;
        let mut weights = Weights {
            arch: "qwen3",
            tok_embeddings: TokenEmbedding::Dense(tok_w),
            layers: vec![mk_layer(0)?, mk_layer(1)?],
            norm: HeadNorm::Rms(rms_from_f32(&[1.0; 8], h, &dev)?),
            output: out_lin,
            streams: 1,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert: 0,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            cuda_graph: None,
            hybrid_cuda_graph: None,
        };
        weights.cuda_graph = cuda_graph::CudaDecodeGraph::try_new(&weights);
        assert!(weights.cuda_graph.is_some());

        let prefill_x: Vec<f32> = (0..4 * h).map(|i| ((i as f32) * 0.23).cos() * 0.3).collect();
        let xs_pre = Tensor::from_vec(prefill_x, (1, 4, h), &Device::Cpu)?.to_device(&dev)?;
        let mask = crate::moe::causal_mask(4, 0, &dev)?;
        let mut st_graph: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_eager: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let input_pre = LayerInput {
            mask: Some(&mask),
            offset: 0,
            tokens: &[],
            verify: false,
            lora: None,
        };
        for l in 0..2 {
            let _ = weights.layer(l, &mut st_graph, &xs_pre, &input_pre)?;
            let _ = weights.layer(l, &mut st_eager, &xs_pre, &input_pre)?;
        }

        for step in 0..16usize {
            let offset = 4 + step;
            let row: Vec<f32> = (0..h)
                .map(|i| ((step * h + i) as f32 * 0.31).sin() * 0.4)
                .collect();
            let xs = Tensor::from_vec(row, (1, 1, h), &Device::Cpu)?.to_device(&dev)?;
            let got = match weights
                .fused_decode_greedy(&mut st_graph, &xs, offset)?
                .expect("expected greedy graph result")
            {
                FusedDecodeOut::Token(tok) => tok,
                FusedDecodeOut::Logits(_) => panic!("unexpected Logits fallback on finite step {step}"),
            };
            let mut xe = xs.clone();
            let li = LayerInput {
                mask: None,
                offset,
                tokens: &[],
                verify: false,
                lora: None,
            };
            for l in 0..2 {
                xe = weights.layer(l, &mut st_eager, &xe, &li)?.0;
            }
            let want_vec = weights.head(&xe.squeeze(1)?)?.squeeze(0)?.to_vec1::<f32>()?;
            let want = crate::engine::argmax(&want_vec);
            assert_eq!(got, want, "greedy mismatch at step {step}");
        }
        assert!(weights.cuda_graph.as_ref().unwrap().replays() > 10);

        // Non-finite sentinel fallback: NaN input must return Logits (never Token(u32::MAX)).
        let nan_xs = Tensor::full(f32::NAN, (1, 1, h), &Device::Cpu)?.to_device(&dev)?;
        match weights
            .fused_decode_greedy(&mut st_graph, &nan_xs, 20)?
            .expect("expected greedy graph result")
        {
            FusedDecodeOut::Token(tok) => panic!("expected Logits fallback on NaN, got Token({tok})"),
            FusedDecodeOut::Logits(logits) => {
                let v = logits.squeeze(0)?.to_vec1::<f32>()?;
                assert!(v.iter().any(|x| !x.is_finite()), "expected non-finite logits");
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn hybrid_cuda_graph_qwen4_deltanet_qsa_hc_moe_matches_eager() -> Result<()> {
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let (h, inter, vocab, hc, n_expert, top_k) = (8usize, 16usize, 12usize, 4usize, 4usize, 2usize);
        let mk_t = |rows: usize, cols: usize, seed: f32| -> Result<Tensor> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173 + seed).sin() * 0.15)
                .collect();
            Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(&dev)
        };
        let mk_w = |rows: usize, cols: usize, seed: f32| -> Result<Weight> {
            Ok(Weight::Candle(QMatMul::Tensor(mk_t(rows, cols, seed)?)))
        };
        let mk_mlp = |seed: f32| -> Result<Mlp> {
            Ok(Mlp {
                gate: Some(mk_w(inter, h, 1.0 + seed)?),
                up: mk_w(inter, h, 2.0 + seed)?,
                down: mk_w(h, inter, 3.0 + seed)?,
                prefetch: None,
            })
        };
        let mk_moe = |layer_idx: u32, seed: f32| -> Result<Moe> {
            let experts: Vec<Mlp> = (0..n_expert)
                .map(|e| mk_mlp(seed + e as f32 * 0.7))
                .collect::<Result<_>>()?;
            let shared = Some(SharedExpert {
                mlp: mk_mlp(seed + 10.0)?,
                gate: Some(mk_t(h, 1, seed + 11.0)?),
            });
            Ok(Moe {
                gate_t: mk_t(h, n_expert, seed + 12.0)?,
                gate_bias: None,
                gating: Gating::Softmax,
                experts,
                parallel_decode: false,
                gate_up_cache: None,
                shared,
                n_expert_used: top_k,
                weights_norm: true,
                weights_scale: 1.0,
                layer: layer_idx,
                arch: "qwen4exp",
                expert_device: dev.clone(),
                device_cache: None,
                overflow_cache: None,
                cache_aware: Default::default(),
            })
        };

        // Layer 0: Gated DeltaNet + Hyper-Connections (hc=4) + MoE with gated shared expert.
        let ssm = SsmConfig {
            d_conv: 4,
            head_k_dim: 4,
            head_v_dim: 4,
            n_k_heads: 2,
            n_v_heads: 4,
            share: KeyHeadShare::Grouped,
        };
        let conv_dim = ssm.conv_dim();
        let val_dim = ssm.value_dim();
        let delta = GatedDeltaNet {
            input: DeltaInput::Fused(mk_w(conv_dim + val_dim, h, 20.0)?),
            ba: BetaAlpha::Cat(mk_w(2 * ssm.n_v_heads, h, 21.0)?),
            conv_w: mk_t(conv_dim, ssm.d_conv, 22.0)?,
            dt_bias: Tensor::from_vec(vec![0.1f32, -0.2, 0.05, 0.3], ssm.n_v_heads, &Device::Cpu)?
                .to_device(&dev)?,
            a: Tensor::from_vec(vec![-0.5f32, -0.8, -0.3, -0.6], ssm.n_v_heads, &Device::Cpu)?
                .to_device(&dev)?,
            norm: rms_from_f32(&[1.0; 4], ssm.head_v_dim, &dev)?,
            out: mk_w(h, val_dim, 23.0)?,
            ssm,
            sigmoid_gate: true,
            eps: 1e-5,
        };
        let layer0 = Layer {
            residual: Residual::Hyper {
                attn: qwen4exp::tiny_hyper_mix_for_test(&dev, hc, h, 6, 101, true)?,
                ffn: qwen4exp::tiny_hyper_mix_for_test(&dev, hc, h, 6, 102, true)?,
                ple: None,
            },
            mixer: Mixer::DeltaNet(delta),
            ffn: FeedForward::Moe(mk_moe(0, 30.0)?),
        };

        // Layer 1: QSA Attention (ratio=4, top_k=2 => width=5; transitions dense->sparse at offset>=5)
        // + Hyper-Connections (hc=4) + MoE with gated shared expert.
        let mut attn = tiny_attention(&dev, true, true)?;
        attn.qsa = Some(qwen4exp::tiny_qsa_for_test(&dev)?);
        let layer1 = Layer {
            residual: Residual::Hyper {
                attn: qwen4exp::tiny_hyper_mix_for_test(&dev, hc, h, 6, 201, true)?,
                ffn: qwen4exp::tiny_hyper_mix_for_test(&dev, hc, h, 6, 202, true)?,
                ple: None,
            },
            mixer: Mixer::Attention(attn),
            ffn: FeedForward::Moe(mk_moe(1, 50.0)?),
        };

        let tok_w = mk_t(vocab, h, 60.0)?;
        let out_lin = Linear {
            w: mk_w(vocab, h, 61.0)?,
            b: None,
        };
        let mut weights_graph = Weights {
            arch: "qwen4exp",
            tok_embeddings: TokenEmbedding::Dense(tok_w.clone()),
            layers: vec![layer0, layer1],
            norm: HeadNorm::Hyper(qwen4exp::tiny_hyper_mix_for_test(&dev, hc, h, 6, 301, false)?),
            output: out_lin,
            streams: hc,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            cuda_graph: None,
            hybrid_cuda_graph: None,
        };
        assert!(
            cuda_graph::CudaDecodeGraph::try_new(&weights_graph).is_none(),
            "dense graph must not attach to hybrid MoE model"
        );
        weights_graph.hybrid_cuda_graph = cuda_graph::HybridCudaGraph::try_new(&weights_graph);
        assert!(
            weights_graph.hybrid_cuda_graph.is_some(),
            "expected hybrid CUDA graph to attach"
        );

        use crate::native_session::{LayerInput, LayerStack};
        let wide = hc * h;
        let prefill_x: Vec<f32> = (0..2 * wide)
            .map(|i| ((i as f32) * 0.23).cos() * 0.3)
            .collect();
        let xs_pre = Tensor::from_vec(prefill_x, (1, 2, wide), &Device::Cpu)?.to_device(&dev)?;
        let mask = crate::moe::causal_mask(2, 0, &dev)?;
        let mut st_graph: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_eager: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let input_pre = LayerInput {
            mask: Some(&mask),
            offset: 0,
            tokens: &[],
            verify: false,
            lora: None,
        };
        let mut xg_pre = xs_pre.clone();
        let mut xe_pre = xs_pre.clone();
        for l in 0..2 {
            xg_pre = weights_graph.layer(l, &mut st_graph, &xg_pre, &input_pre)?.0;
            xe_pre = weights_graph.layers[l].forward(&mut st_eager[l], &xe_pre, &input_pre, None)?.0;
        }

        // Run 24 single-token decode steps (offsets 2..26), exercising:
        // - QsaDenseAttn (offsets 2..4, len <= 5) -> PostMixer (offsets 5..25, len > 5)
        // - DeltaNet in-place conv + delta_rule recurrence across 24 steps
        // - SeqKvCache::grow() reallocation on the QSA attention layer
        // - Prefix checkpoint CoW safety at step 8
        let mut saved_cp: Option<RunningState> = None;
        let mut saved_conv_vals: Option<Vec<f32>> = None;
        let mut saved_ssm_vals: Option<Vec<f32>> = None;
        for step in 0..24usize {
            let offset = 2 + step;
            let row: Vec<f32> = (0..wide)
                .map(|i| ((step * wide + i) as f32 * 0.31).sin() * 0.4)
                .collect();
            let xs = Tensor::from_vec(row, (1, 1, wide), &Device::Cpu)?.to_device(&dev)?;
            let li = LayerInput {
                mask: None,
                offset,
                tokens: &[],
                verify: false,
                lora: None,
            };

            if step == 8 {
                let cp = Weights::checkpoint_state(&st_graph[0]).expect("delta checkpoint");
                saved_conv_vals = Some(cp.delta.as_ref().unwrap().conv.flatten_all()?.to_vec1()?);
                let DeltaMatrix::Cuda(ref s) = cp.delta.as_ref().unwrap().ssm else {
                    panic!("expected CUDA delta state");
                };
                saved_ssm_vals = Some(s.flatten_all()?.to_vec1()?);
                saved_cp = Some(cp);
            }

            let mut xg = xs.clone();
            let mut xe = xs.clone();
            for l in 0..2 {
                let (og, rg) = weights_graph.layer(l, &mut st_graph, &xg, &li)?;
                let (oe, re) = weights_graph.layers[l].forward(&mut st_eager[l], &xe, &li, None)?;
                assert_eq!(rg, re, "step {step} layer {l}: routed expert IDs diverged");
                xg = og;
                xe = oe;
            }
            let got = weights_graph.head(&xg)?.squeeze(1)?;
            let want = weights_graph.head(&xe)?.squeeze(1)?;
            let diff: f32 = (got - want)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
            assert!(diff < 1e-4, "step {step} (offset={offset}): logits max_abs_diff={diff}");
        }

        // Verify DeltaNet and KV states match tightly after 24 tokens.
        let dg = st_graph[0].delta.as_ref().unwrap();
        let de = st_eager[0].delta.as_ref().unwrap();
        let conv_diff: f32 = (&dg.conv - &de.conv)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
        assert!(conv_diff < 1e-4, "DeltaNet conv state diff={conv_diff}");
        let (DeltaMatrix::Cuda(sg), DeltaMatrix::Cuda(se)) = (&dg.ssm, &de.ssm) else {
            panic!("expected CUDA delta ssm");
        };
        let ssm_diff: f32 = (sg - se)?.abs()?.flatten_all()?.max(0)?.to_scalar()?;
        assert!(ssm_diff < 1e-4, "DeltaNet ssm state diff={ssm_diff}");
        assert_eq!(
            st_graph[1].kv.as_ref().unwrap().len(),
            st_eager[1].kv.as_ref().unwrap().len()
        );

        // Verify the mid-decode prefix checkpoint was NOT mutated by subsequent
        // in-place CUDA Graph replays (CoW guard detached before replay).
        let cp = saved_cp.unwrap();
        let cp_conv: Vec<f32> = cp.delta.as_ref().unwrap().conv.flatten_all()?.to_vec1()?;
        assert_eq!(cp_conv, saved_conv_vals.unwrap(), "checkpoint conv state was mutated!");
        let DeltaMatrix::Cuda(ref cp_s) = cp.delta.as_ref().unwrap().ssm else {
            panic!("expected CUDA checkpoint ssm");
        };
        let cp_ssm: Vec<f32> = cp_s.flatten_all()?.to_vec1()?;
        assert_eq!(cp_ssm, saved_ssm_vals.unwrap(), "checkpoint ssm state was mutated!");

        let replays = weights_graph.hybrid_cuda_graph.as_ref().unwrap().replays();
        assert!(replays > 30, "expected >30 hybrid graph replays, got {replays}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn hybrid_cuda_graph_prenorm_f16_kv_and_deltanet_matches_eager() -> Result<()> {
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let (h, inter, vocab, n_expert, top_k) = (8usize, 16usize, 12usize, 4usize, 2usize);
        let mk_t = |rows: usize, cols: usize, seed: f32| -> Result<Tensor> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.137 + seed).sin() * 0.15)
                .collect();
            Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(&dev)
        };
        let mk_w = |rows: usize, cols: usize, seed: f32| -> Result<Weight> {
            Ok(Weight::Candle(QMatMul::Tensor(mk_t(rows, cols, seed)?)))
        };
        let mk_mlp = |seed: f32| -> Result<Mlp> {
            Ok(Mlp {
                gate: Some(mk_w(inter, h, 1.0 + seed)?),
                up: mk_w(inter, h, 2.0 + seed)?,
                down: mk_w(h, inter, 3.0 + seed)?,
                prefetch: None,
            })
        };
        let ssm = SsmConfig {
            d_conv: 4,
            head_k_dim: 4,
            head_v_dim: 4,
            n_k_heads: 2,
            n_v_heads: 4,
            share: KeyHeadShare::Grouped,
        };
        let delta = GatedDeltaNet {
            input: DeltaInput::Split {
                qkv: mk_w(ssm.conv_dim(), h, 10.0)?,
                z: mk_w(ssm.value_dim(), h, 11.0)?,
            },
            ba: BetaAlpha::Split {
                beta: mk_w(ssm.n_v_heads, h, 12.0)?,
                alpha: mk_w(ssm.n_v_heads, h, 13.0)?,
            },
            conv_w: mk_t(ssm.conv_dim(), ssm.d_conv, 14.0)?,
            dt_bias: Tensor::from_vec(vec![0.1f32, -0.2, 0.05, 0.3], ssm.n_v_heads, &Device::Cpu)?
                .to_device(&dev)?,
            a: Tensor::from_vec(vec![-0.4f32, -0.7, -0.2, -0.5], ssm.n_v_heads, &Device::Cpu)?
                .to_device(&dev)?,
            norm: rms_from_f32(&[1.0; 4], ssm.head_v_dim, &dev)?,
            out: mk_w(h, ssm.value_dim(), 15.0)?,
            ssm,
            sigmoid_gate: false,
            eps: 1e-5,
        };
        let layer0 = Layer {
            residual: Residual::PreNorm {
                attn_norm: rms_from_f32(&[1.0; 8], h, &dev)?,
                ffn_norm: rms_from_f32(&[1.0; 8], h, &dev)?,
            },
            mixer: Mixer::DeltaNet(delta),
            ffn: FeedForward::Dense(mk_mlp(20.0)?),
        };
        let mut attn = tiny_attention(&dev, true, true)?;
        attn.kv_type = crate::kv_compress::KvCacheType::F16;
        let layer1 = Layer {
            residual: Residual::PreNorm {
                attn_norm: rms_from_f32(&[1.0; 8], h, &dev)?,
                ffn_norm: rms_from_f32(&[1.0; 8], h, &dev)?,
            },
            mixer: Mixer::Attention(attn),
            ffn: FeedForward::Moe(Moe {
                gate_t: mk_t(h, n_expert, 30.0)?,
                gate_bias: Some(mk_t(1, n_expert, 31.0)?.squeeze(0)?),
                gating: Gating::Sigmoid,
                experts: (0..n_expert).map(|e| mk_mlp(32.0 + e as f32)).collect::<Result<_>>()?,
                parallel_decode: false,
                gate_up_cache: None,
                shared: None,
                n_expert_used: top_k,
                weights_norm: true,
                weights_scale: 1.5,
                layer: 1,
                arch: "qwen35moe",
                expert_device: dev.clone(),
                device_cache: None,
                overflow_cache: None,
                cache_aware: Default::default(),
            }),
        };
        let mut weights = Weights {
            arch: "qwen35moe",
            tok_embeddings: TokenEmbedding::Dense(mk_t(vocab, h, 40.0)?),
            layers: vec![layer0, layer1],
            norm: HeadNorm::Rms(rms_from_f32(&[1.0; 8], h, &dev)?),
            output: Linear { w: mk_w(vocab, h, 41.0)?, b: None },
            streams: 1,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            cuda_graph: None,
            hybrid_cuda_graph: None,
        };
        weights.hybrid_cuda_graph = cuda_graph::HybridCudaGraph::try_new(&weights);
        assert!(weights.hybrid_cuda_graph.is_some());

        use crate::native_session::{LayerInput, LayerStack};
        let prefill_x: Vec<f32> = (0..4 * h).map(|i| ((i as f32) * 0.19).cos() * 0.3).collect();
        let xs_pre = Tensor::from_vec(prefill_x, (1, 4, h), &Device::Cpu)?.to_device(&dev)?;
        let mask = crate::moe::causal_mask(4, 0, &dev)?;
        let mut st_g: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_e: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let li_pre = LayerInput { mask: Some(&mask), offset: 0, tokens: &[], verify: false, lora: None };
        let (mut xg_p, mut xe_p) = (xs_pre.clone(), xs_pre.clone());
        for l in 0..2 {
            xg_p = weights.layer(l, &mut st_g, &xg_p, &li_pre)?.0;
            xe_p = weights.layers[l].forward(&mut st_e[l], &xe_p, &li_pre, None)?.0;
        }
        assert_eq!(st_g[1].kv.as_ref().unwrap().cache_type(), crate::kv_compress::KvCacheType::F16);

        for step in 0..20usize {
            let offset = 4 + step;
            let row: Vec<f32> = (0..h).map(|i| ((step * h + i) as f32 * 0.27).sin() * 0.4).collect();
            let xs = Tensor::from_vec(row, (1, 1, h), &Device::Cpu)?.to_device(&dev)?;
            let li = LayerInput { mask: None, offset, tokens: &[], verify: false, lora: None };
            let (mut xg, mut xe) = (xs.clone(), xs.clone());
            for l in 0..2 {
                let (og, rg) = weights.layer(l, &mut st_g, &xg, &li)?;
                let (oe, re) = weights.layers[l].forward(&mut st_e[l], &xe, &li, None)?;
                assert_eq!(rg, re, "step {step} layer {l} routes");
                xg = og;
                xe = oe;
            }
            let diff: f32 = (weights.head(&xg.squeeze(1)?)? - weights.head(&xe.squeeze(1)?)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar()?;
            assert!(diff < 1e-4, "step {step}: max_abs_diff={diff}");
        }
        assert!(weights.hybrid_cuda_graph.as_ref().unwrap().replays() > 25);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn try_shared_mmvq_matches_separate_mmvq_and_mmq_mixed_layouts() -> Result<()> {
        use candle_core::quantized::{GgmlDType, QTensor};

        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let k = 256usize;
        let mk_w = |nrows: usize, dt: GgmlDType, seed: f32| -> Result<Weight> {
            let wf: Vec<f32> = (0..nrows * k)
                .map(|i| ((i as f32) * 0.059 + seed).sin() * 0.4)
                .collect();
            let t = Tensor::from_vec(wf, (nrows, k), &Device::Cpu)?.to_device(&dev)?;
            let qt = QTensor::quantize(&t, dt)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(qt)?))
        };

        let wq = mk_w(64, GgmlDType::Q4K, 0.1)?;
        let wk = mk_w(32, GgmlDType::Q4K, 0.7)?;
        let wv_same = mk_w(32, GgmlDType::Q4K, 1.3)?;
        let wv_q6 = mk_w(32, GgmlDType::Q6K, 1.9)?;

        for dtype in [DType::F32, DType::BF16] {
            for batch in [1usize, 3, 16] {
                let x_host: Vec<f32> = (0..batch * k)
                    .map(|i| ((i as f32) * 0.127).cos() * 0.7)
                    .collect();
                let xs = Tensor::from_vec(x_host, (1, batch, k), &Device::Cpu)?
                    .to_dtype(dtype)?
                    .to_device(&dev)?;

                // Homogeneous triple (Q4K/Q4K/Q4K): fused3 MMVQ (b<=8) or shared DS4 MMQ (b>8).
                let got_same = try_shared_mmvq(&xs, [&wq, &wk, &wv_same])?
                    .expect("homogeneous shared path");
                for (g, w) in got_same.iter().zip([&wq, &wk, &wv_same]) {
                    let r = w.forward(&xs)?;
                    assert_eq!(g.dtype(), dtype);
                    assert_eq!(g.dims(), r.dims());
                    let gv = g.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    let rv = r.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    assert_eq!(gv, rv, "homogeneous mismatch dtype={dtype:?} b={batch}");
                }

                // Mixed triple (Q4K/Q4K/Q6K): fused2+plain MMVQ (b<=8) or 1 cast + 2 DS4/D4 MMQ groups (b>8).
                let got_mix = try_shared_mmvq(&xs, [&wq, &wk, &wv_q6])?
                    .expect("mixed shared path");
                for (g, w) in got_mix.iter().zip([&wq, &wk, &wv_q6]) {
                    let r = w.forward(&xs)?;
                    assert_eq!(g.dtype(), dtype);
                    assert_eq!(g.dims(), r.dims());
                    let gv = g.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    let rv = r.to_dtype(DType::F32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                    assert_eq!(gv, rv, "mixed mismatch dtype={dtype:?} b={batch}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn supports_batch_decode_rejects_moe_overflow_cache() -> Result<()> {
        use crate::native_session::LayerStack;
        use crate::residency::DeviceResidency;

        let dev = Device::Cpu;
        let h = 8usize;
        let vocab = 16usize;
        let moe = tiny_moe(&dev, false)?;
        let experts = moe.experts.clone();
        let n_expert = moe.experts.len();
        let upload = Arc::new(move |l: u32, e: u32| {
            (l == 0)
                .then(|| experts.get(e as usize))
                .flatten()
                .map(|m| Arc::new(DeviceExpert { mlp: m.clone(), bytes: 1024 }))
        });
        let ov_pool = Arc::new(DeviceResidency::<DeviceExpert>::new(2048, 1024, upload));
        let layer = Layer {
            residual: Residual::PreNorm {
                attn_norm: rms_from_f32(&[1.0; 8], h, &dev)?,
                ffn_norm: rms_from_f32(&[1.0; 8], h, &dev)?,
            },
            mixer: Mixer::Attention(tiny_attention(&dev, false, false)?),
            ffn: FeedForward::Moe(moe),
        };
        let mut weights = Weights {
            arch: "qwen3moe",
            tok_embeddings: TokenEmbedding::Dense(Tensor::zeros((vocab, h), DType::F32, &dev)?),
            layers: vec![layer],
            norm: HeadNorm::Rms(rms_from_f32(&[1.0; 8], h, &dev)?),
            output: Linear {
                w: Weight::Candle(QMatMul::Tensor(Tensor::zeros((vocab, h), DType::F32, &dev)?)),
                b: None,
            },
            streams: 1,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            #[cfg(feature = "cuda")]
            cuda_graph: None,
            #[cfg(feature = "cuda")]
            hybrid_cuda_graph: None,
        };
        assert!(weights.supports_batch_decode());

        if let FeedForward::Moe(m) = &mut weights.layers[0].ffn {
            m.overflow_cache = Some(DeviceCache::simple(ov_pool, dev));
        }
        assert!(
            !weights.supports_batch_decode(),
            "MoE layers with overflow_cache must stay on serial decode"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_batched_verify_matches_cpu_all_hit_mixed_duplicates_and_prompt_lookup_window()
    -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (rows, hidden) = (256usize, 256usize);
        let weight = |dtype, shape: (usize, usize)| -> Result<Weight> {
            let t = Tensor::randn(0f32, 0.05, shape, &Device::Cpu)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&t, dtype)?)?))
        };
        let mut moe = tiny_moe(&Device::Cpu, true)?;
        moe.parallel_decode = true;
        moe.n_expert_used = 4;
        for expert in &mut moe.experts {
            expert.gate = Some(weight(GgmlDType::Q4K, (rows, hidden))?);
            expert.up = weight(GgmlDType::Q4K, (rows, hidden))?;
            expert.down = weight(GgmlDType::Q6K, (hidden, rows))?;
        }
        let norm = || rms_from_f32(&[1.0; 8], 8, &Device::Cpu);
        let mut layers = [Layer {
            mixer: Mixer::Attention(tiny_attention(&Device::Cpu, false, false)?),
            residual: Residual::PreNorm {
                attn_norm: norm()?,
                ffn_norm: norm()?,
            },
            ffn: FeedForward::Moe(moe),
        }];
        let slot_bytes = ((rows * hidden + 512) / 256
            * (2 * GgmlDType::Q4K.type_size() + GgmlDType::Q6K.type_size())) as u64;
        // Budget for all 4 experts.
        let cache = Arc::new(cuda::GateUpCache::new(&layers, &dev, slot_bytes * 4, true).unwrap());
        let FeedForward::Moe(m) = &mut layers[0].ffn else {
            unreachable!()
        };
        m.gate_up_cache = Some(cache.clone());

        // Prompt-lookup default window: DEFAULT_MAX_DRAFT + 1 = 9 tokens (must hit GateUpCache::verify!).
        let n_tokens = crate::speculative::DEFAULT_MAX_DRAFT + 1;
        assert!(m.gate_up_dispatch(n_tokens, true).is_some());
        assert!(m.gate_up_dispatch(crate::speculative::MAX_MTP_DRAFT + 1, true).is_some());

        let x = Tensor::randn(0f32, 1f32, (n_tokens, hidden), &Device::Cpu)?.to_device(&dev)?;
        // Shared experts across tokens + duplicate routes within rows + unordered ids.
        let mut id_data = Vec::with_capacity(n_tokens * 4);
        let mut w_data = Vec::with_capacity(n_tokens * 4);
        for t in 0..n_tokens {
            let a = (t % 4) as u32;
            let b = ((t + 1) % 4) as u32;
            id_data.extend_from_slice(&[b, a, b, (t % 2) as u32]);
            w_data.extend_from_slice(&[0.4f32, 0.25, 0.2, 0.15]);
        }
        let ids = Tensor::from_vec(id_data, (n_tokens, 4), &dev)?;
        let w = Tensor::from_vec(w_data, (n_tokens, 4), &dev)?;

        // Ground truth: CPU prefill (verify=false bypasses GateUpCache).
        let (expected, exp_routes) = m.dispatch(&x, &ids, &w, n_tokens, false)?;

        let check_close = |got: &Tensor, want: &Tensor, label: &str| -> Result<()> {
            let g = got.to_vec2::<f32>()?;
            let e = want.to_vec2::<f32>()?;
            assert_eq!(g.len(), e.len());
            for (r, (gr, er)) in g.iter().zip(&e).enumerate() {
                let ref_norm = er.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let err_norm = gr
                    .iter()
                    .zip(er)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f32>()
                    .sqrt();
                let rel_err = err_norm / ref_norm;
                assert!(rel_err < 3e-2, "{label} row {r}: rel_err={rel_err} >= 3e-2");
            }
            Ok(())
        };

        // 1. Mixed hits {0, 2} + CPU misses {1, 3} across 9 tokens.
        cache.acquire(0, 0);
        cache.acquire(0, 2);
        let (mixed_out, mixed_routes) = m.dispatch(&x, &ids, &w, n_tokens, true)?;
        assert_eq!(mixed_routes, exp_routes);
        check_close(&mixed_out, &expected, "mixed-9tok")?;
        let st_mixed = cache.report().stats;
        assert!(st_mixed.hits > 0 && st_mixed.misses > 0, "{st_mixed:?}");
        assert_eq!(st_mixed.hits + st_mixed.misses, (n_tokens * 4) as u64);

        // 2. All hits {0, 1, 2, 3} across 9 tokens (stays 100% on GPU, coalesced chunks up to 4).
        cache.acquire(0, 1);
        cache.acquire(0, 3);
        let hits_before = cache.report().stats.hits;
        let misses_before = cache.report().stats.misses;
        let (all_hit_out, all_hit_routes) = m.dispatch(&x, &ids, &w, n_tokens, true)?;
        assert_eq!(all_hit_routes, exp_routes);
        assert!(all_hit_out.device().is_cuda());
        check_close(&all_hit_out, &expected, "all-hit-9tok")?;
        let st_after = cache.report().stats;
        assert_eq!(st_after.hits - hits_before, (n_tokens * 4) as u64);
        assert_eq!(st_after.misses, misses_before);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn hybrid_cuda_graph_gpu_slot_table_and_greedy_head_matches_eager() -> Result<()> {
        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        unsafe { dev.as_cuda_device()?.disable_event_tracking() };
        let (h, inter, vocab, n_expert, top_k) = (256usize, 256usize, 64usize, 4usize, 2usize);
        let mk_t = |rows: usize, cols: usize, seed: f32| -> Result<Tensor> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.137 + seed).sin() * 0.08)
                .collect();
            Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(&dev)
        };
        let mk_w = |rows: usize, cols: usize, seed: f32| -> Result<Weight> {
            Ok(Weight::Candle(QMatMul::Tensor(mk_t(rows, cols, seed)?)))
        };
        let mk_q_cpu = |rows: usize, cols: usize, dt: GgmlDType, seed: f32| -> Result<Weight> {
            let v: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.173 + seed).sin() * 0.05)
                .collect();
            let t = Tensor::from_vec(v, (rows, cols), &Device::Cpu)?;
            Ok(Weight::Candle(QMatMul::from_qtensor(QTensor::quantize(&t, dt)?)?))
        };
        let mk_expert_cpu = |seed: f32| -> Result<Mlp> {
            Ok(Mlp {
                gate: Some(mk_q_cpu(inter, h, GgmlDType::Q4K, 1.0 + seed)?),
                up: mk_q_cpu(inter, h, GgmlDType::Q4K, 2.0 + seed)?,
                down: mk_q_cpu(h, inter, GgmlDType::Q6K, 3.0 + seed)?,
                prefetch: None,
            })
        };

        // Layer 0: DeltaNet + Dense MLP (PreNorm -> exercises fused residual_add_rms_norm).
        let ssm = SsmConfig {
            d_conv: 4,
            head_k_dim: 16,
            head_v_dim: 16,
            n_k_heads: 2,
            n_v_heads: 4,
            share: KeyHeadShare::Grouped,
        };
        let delta = GatedDeltaNet {
            input: DeltaInput::Split {
                qkv: mk_w(ssm.conv_dim(), h, 10.0)?,
                z: mk_w(ssm.value_dim(), h, 11.0)?,
            },
            ba: BetaAlpha::Split {
                beta: mk_w(ssm.n_v_heads, h, 12.0)?,
                alpha: mk_w(ssm.n_v_heads, h, 13.0)?,
            },
            conv_w: mk_t(ssm.conv_dim(), ssm.d_conv, 14.0)?,
            dt_bias: Tensor::from_vec(vec![0.1f32, -0.2, 0.05, 0.3], ssm.n_v_heads, &Device::Cpu)?
                .to_device(&dev)?,
            a: Tensor::from_vec(vec![-0.4f32, -0.7, -0.2, -0.5], ssm.n_v_heads, &Device::Cpu)?
                .to_device(&dev)?,
            norm: rms_from_f32(&[1.0; 16], ssm.head_v_dim, &dev)?,
            out: mk_w(h, ssm.value_dim(), 15.0)?,
            ssm,
            sigmoid_gate: false,
            eps: 1e-5,
        };
        let layer0 = Layer {
            residual: Residual::PreNorm {
                attn_norm: rms_from_f32(&vec![1.0; h], h, &dev)?,
                ffn_norm: rms_from_f32(&vec![1.0; h], h, &dev)?,
            },
            mixer: Mixer::DeltaNet(delta),
            ffn: FeedForward::Dense(Mlp {
                gate: Some(mk_w(inter, h, 20.0)?),
                up: mk_w(inter, h, 21.0)?,
                down: mk_w(h, inter, 22.0)?,
                prefetch: None,
            }),
        };

        // Layer 1: Attention with QK-norm + RoPE (exercises fused qk_norm_rope_kv_append_cuda_pos)
        // + MoE backed by GateUpCache (exercises GPU-side slot lookup + miss fallback + eviction).
        let (nh, nkv, hd) = (4usize, 2usize, 64usize);
        let q_w = mk_w(nh * hd, h, 30.0)?;
        let k_w = mk_w(nkv * hd, h, 31.0)?;
        let v_w = mk_w(nkv * hd, h, 32.0)?;
        let o_w = mk_w(h, nh * hd, 33.0)?;
        let attn = Attention {
            qkv: Qkv::Split {
                q: Linear { w: q_w, b: None },
                k: Linear { w: k_w, b: None },
                v: Linear { w: v_w, b: None },
            },
            o: Linear { w: o_w, b: None },
            q_norm: Some(rms_from_f32(&vec![1.0; hd], hd, &dev)?),
            k_norm: Some(rms_from_f32(&vec![1.0; hd], hd, &dev)?),
            qsa: None,
            rope: Arc::new(crate::attention::Rope::new(
                hd,
                10_000.0,
                128,
                crate::attention::RopeStyle::Neox,
                &dev,
            )?),
            n_head: nh,
            n_kv_head: nkv,
            head_dim: hd,
            gated: false,
            scale: (hd as f64).powf(-0.5),
            kv_type: crate::kv_compress::KvCacheType::F16,
        };
        let layer1 = Layer {
            residual: Residual::PreNorm {
                attn_norm: rms_from_f32(&vec![1.0; h], h, &dev)?,
                ffn_norm: rms_from_f32(&vec![1.0; h], h, &dev)?,
            },
            mixer: Mixer::Attention(attn),
            ffn: FeedForward::Moe(Moe {
                gate_t: mk_t(h, n_expert, 40.0)?,
                gate_bias: None,
                gating: Gating::Softmax,
                experts: (0..n_expert)
                    .map(|e| mk_expert_cpu(50.0 + e as f32 * 5.0))
                    .collect::<Result<_>>()?,
                parallel_decode: true,
                gate_up_cache: None,
                shared: None,
                n_expert_used: top_k,
                weights_norm: true,
                weights_scale: 1.0,
                layer: 1,
                arch: "qwen35moe",
                expert_device: Device::Cpu,
                device_cache: None,
                overflow_cache: None,
                cache_aware: Default::default(),
            }),
        };

        let mut layers = vec![layer0, layer1];
        let slot_bytes = ((inter * h + 512) / 256
            * (2 * GgmlDType::Q4K.type_size() + GgmlDType::Q6K.type_size())) as u64;
        // Budget for 2 slots initially -> forces both miss fallback AND eviction!
        let partial_cache =
            Arc::new(cuda::GateUpCache::new(&layers, &dev, slot_bytes * 2, true).unwrap());
        if let FeedForward::Moe(m) = &mut layers[1].ffn {
            m.gate_up_cache = Some(partial_cache.clone());
        }

        let mut weights = Weights {
            arch: "qwen35moe",
            tok_embeddings: TokenEmbedding::Dense(mk_t(vocab, h, 70.0)?),
            layers,
            norm: HeadNorm::Rms(rms_from_f32(&vec![1.0; h], h, &dev)?),
            output: Linear {
                w: mk_w(vocab, h, 71.0)?,
                b: None,
            },
            streams: 1,
            device: dev.clone(),
            residency: Arc::new(crate::residency::CpuResidency::new(Vec::new())),
            n_expert,
            mtp: None,
            engram_residency: crate::placement::EngramResidency::ResolveFromMmap,
            mega: None,
            cuda_graph: None,
            hybrid_cuda_graph: None,
        };
        weights.hybrid_cuda_graph = cuda_graph::HybridCudaGraph::try_new(&weights);
        assert!(weights.hybrid_cuda_graph.is_some());

        use crate::native_session::{FusedDecodeOut, LayerInput, LayerStack};
        let prefill_x: Vec<f32> = (0..4 * h)
            .map(|i| ((i as f32) * 0.19).cos() * 0.25)
            .collect();
        let xs_pre = Tensor::from_vec(prefill_x, (1, 4, h), &Device::Cpu)?.to_device(&dev)?;
        let mask = crate::moe::causal_mask(4, 0, &dev)?;
        let mut st_g: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let mut st_e: Vec<LayerState> = (0..2).map(|_| LayerState::default()).collect();
        let li_pre = LayerInput {
            mask: Some(&mask),
            offset: 0,
            tokens: &[],
            verify: false,
            lora: None,
        };
        let (mut xg_p, mut xe_p) = (xs_pre.clone(), xs_pre.clone());
        for l in 0..2 {
            xg_p = weights.layer(l, &mut st_g, &xg_p, &li_pre)?.0;
            xe_p = weights.layers[l].forward(&mut st_e[l], &xe_p, &li_pre, None)?.0;
        }

        // Phase 1: Partial cache (2/4 resident) + mid-decode eviction -> tests
        // GPU slot-table all-hit path, miss fallback, eviction safety, and `head_greedy`.
        partial_cache.acquire(1, 0);
        partial_cache.acquire(1, 1);
        for step in 0..10usize {
            if step == 5 {
                // Force eviction of an earlier slot while graph is already captured.
                partial_cache.acquire(1, 2);
                partial_cache.acquire(1, 3);
            }
            let offset = 4 + step;
            let row: Vec<f32> = (0..h)
                .map(|i| ((step * h + i) as f32 * 0.23).sin() * 0.35)
                .collect();
            let xs = Tensor::from_vec(row, (1, 1, h), &Device::Cpu)?.to_device(&dev)?;
            let li = LayerInput {
                mask: None,
                offset,
                tokens: &[],
                verify: false,
                lora: None,
            };
            let (mut xg, mut xe) = (xs.clone(), xs.clone());
            for l in 0..2 {
                let (og, rg) = weights.layer(l, &mut st_g, &xg, &li)?;
                let (oe, re) = weights.layers[l].forward(&mut st_e[l], &xe, &li, None)?;
                assert_eq!(rg, re, "partial step {step} layer {l}: routes diverged");
                xg = og;
                xe = oe;
            }
            let want_logits = weights.head(&xe)?.squeeze(1)?;
            let got_logits = weights.head(&xg)?.squeeze(1)?;
            let diff: f32 = (&got_logits - &want_logits)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar()?;
            assert!(diff < 2e-2, "partial step {step}: logits diff={diff}");

            // Verify captured `head_greedy` matches eager `argmax` token-for-token.
            let got_tok = match weights.head_greedy(&xg)? {
                Some(FusedDecodeOut::Token(t)) => t,
                other => panic!("step {step}: expected Token from head_greedy, got {:?}", other.is_some()),
            };
            let want_vec = got_logits.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(got_tok, crate::engine::argmax(&want_vec), "step {step} head_greedy");
        }
        // NaN input to `head_greedy` must return Ok(None) (clean CPU check_finite_logits fallback).
        let nan_xs = Tensor::from_vec(vec![f32::NAN; h], (1, 1, h), &Device::Cpu)?.to_device(&dev)?;
        assert!(weights.head_greedy(&nan_xs)?.is_none(), "NaN must trigger head_greedy fallback");

        // Phase 2: Full cache (4/4 permanently resident) -> tests zero-per-layer-sync
        // `fused_decode_greedy` (all layers + in-graph head argmax) and NaN fallback.
        let full_cache =
            Arc::new(cuda::GateUpCache::new(&weights.layers, &dev, slot_bytes * 4, true).unwrap());
        for e in 0..n_expert as u32 {
            full_cache.acquire(1, e);
        }
        assert!(full_cache.all_experts_permanently_resident());
        if let FeedForward::Moe(m) = &mut weights.layers[1].ffn {
            m.gate_up_cache = Some(full_cache);
        }
        weights.hybrid_cuda_graph = cuda_graph::HybridCudaGraph::try_new(&weights);
        assert!(weights.hybrid_cuda_graph.is_some());

        let mut st_fg = st_e.clone();
        let mut st_fe = st_e;
        let cp_before_nan = Weights::checkpoint_state(&st_fg[0]).expect("delta checkpoint");
        let saved_conv = cp_before_nan
            .delta
            .as_ref()
            .unwrap()
            .conv
            .flatten_all()?
            .to_vec1::<f32>()?;
        for step in 0..8usize {
            let offset = 14 + step;
            let row: Vec<f32> = (0..h)
                .map(|i| ((step * h + i) as f32 * 0.41).cos() * 0.35)
                .collect();
            let xs = Tensor::from_vec(row, (1, 1, h), &Device::Cpu)?.to_device(&dev)?;
            let got_tok = match weights.fused_decode_greedy(&mut st_fg, &xs, offset)? {
                Some(FusedDecodeOut::Token(t)) => t,
                _ => panic!("full step {step}: expected Token from hybrid fused_decode_greedy"),
            };
            let li = LayerInput {
                mask: None,
                offset,
                tokens: &[],
                verify: false,
                lora: None,
            };
            let mut xe = xs;
            for l in 0..2 {
                xe = weights.layers[l].forward(&mut st_fe[l], &xe, &li, None)?.0;
            }
            let want_logits = weights.head(&xe)?.squeeze(1)?.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(
                got_tok,
                crate::engine::argmax(&want_logits),
                "full step {step}: hybrid fused_decode_greedy argmax mismatch"
            );
        }
        // CoW checkpoint taken before `fused_decode_greedy` must remain untouched.
        let after_conv = cp_before_nan
            .delta
            .as_ref()
            .unwrap()
            .conv
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(after_conv, saved_conv, "DeltaNet checkpoint mutated by fused_decode_greedy!");

        // NaN input to `fused_decode_greedy` returns Logits directly (no panic / no rewind needed).
        match weights.fused_decode_greedy(&mut st_fg, &nan_xs, 22)? {
            Some(FusedDecodeOut::Logits(l)) => {
                let v = l.flatten_all()?.to_vec1::<f32>()?;
                assert!(v.iter().any(|x| !x.is_finite()));
            }
            _ => panic!("expected Logits fallback on NaN in hybrid fused_decode_greedy"),
        }
        assert!(weights.hybrid_cuda_graph.as_ref().unwrap().replays() > 15);
        Ok(())
    }

    #[test]
    fn cpu_rms_norm_rejects_multidimensional_weight_matching_hidden_width() -> Result<()> {
        let dev = Device::Cpu;
        let xs = Tensor::from_vec((0..16).map(|i| i as f32 * 0.1).collect(), (1, 2, 8), &dev)?;
        let h = Tensor::zeros((1, 2, 8), DType::F32, &dev)?;
        let bad_w = Tensor::ones((2, 4), DType::F32, &dev)?;
        let bad_norm = RmsNorm::from_qtensor(
            candle_core::quantized::QTensor::quantize(&bad_w, GgmlDType::F32)?,
            1e-5,
        )?;
        assert!(
            cpu_rms_norm(&bad_norm, &xs).is_err(),
            "cpu_rms_norm must reject a 2D [2, 4] scale for hidden width 8"
        );
        assert!(
            fused_residual_add_rms_norm(&xs, &h, &bad_norm)?.is_none(),
            "fused_residual_add_rms_norm must fall back on a 2D [2, 4] scale for hidden width 8"
        );
        Ok(())
    }
}
