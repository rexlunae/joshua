//! The three pieces `qwen4exp` (Qwen3.8-Flash-Next) adds on top of the
//! Qwen3.5-MoE decoder, following llama.cpp's `src/models/qwen4exp.cpp`:
//!
//! * [`HyperMix`] — **Hyper-Connections** replace every layer norm: the
//!   residual is `hc` parallel streams; before each block a mixer
//!   RMS-normalises each stream, gates it through a low-rank sigmoid and
//!   averages the streams into the block input, and after the block every
//!   stream adds the block output scaled by its own `2·sigmoid(inject)`.
//!   The final mixer doubles as the output norm.
//! * [`Qsa`] — **QSA block-sparse attention** on the full-attention layers:
//!   an indexer scores mean-pooled blocks of `compress_ratio` cached keys
//!   and each query attends only to its best `indexer.top_k` cells plus the
//!   incomplete tail block.
//! * [`Ple`] — **PLE n-gram hash embeddings** on one linear-attention layer:
//!   each token hashes its preceding n-grams into rows of a shared table,
//!   which are gated into every stream and fed through a dilated causal conv.

use std::io::{Read, Seek};
use std::sync::Arc;

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::ops::{sigmoid, silu};
use candle_transformers::quantized_nn::RmsNorm;

use super::{Reader, Weight};
use crate::attention::Rope;
use crate::gguf_meta::Meta;
use crate::mmap_tensor::MmapPrefetch;
use crate::ngram::grouped_rms;
use crate::token_embedding::TokenEmbedding;

/// An `[n_embd, hc]`-shaped GGUF gamma as a `[hc, n_embd]` f32 tensor.
fn stream_gamma<R: Read + Seek>(
    rd: &mut Reader<R>,
    name: &str,
    hc: usize,
    n: usize,
) -> Result<Tensor> {
    rd.f32_tensor(name)?.reshape((hc, n))
}

// ─── Hyper-Connections ───────────────────────────────────────────────────────

/// How a hyper-connection mixer's down-projection and scatter weights are
/// stored in the GGUF.
enum HyperDown {
    /// Merged `[down | inject]` weight (`hc_*_down_inject.weight`, llama.cpp
    /// #31028): one matmul over `hc·n_embd` producing `low_rank + hc` outputs.
    Merged { w: Weight, low_rank: usize },
    /// Separate `hc_*_down.weight` and optional `hc_*_inject.weight` (older
    /// conversions and the output / MTP head mixers, which have no inject).
    Split { down: Weight, inject: Option<Weight> },
}

/// One hyper-connection mixer (`hc_attn_*`, `hc_ffn_*`, `output_hc_*`, or
/// `nextn.hc_head_*`).
pub(super) struct HyperMix {
    norm: Tensor, // [hc, n_embd]
    down: HyperDown,
    up: Weight, // low_rank → hc·n_embd
    hc: usize,
    eps: f64,
}

impl HyperMix {
    pub(super) fn load<R: Read + Seek>(
        rd: &mut Reader<R>,
        prefix: &str,
        hc: usize,
        n_embd: usize,
        eps: f64,
        require_inject: bool,
    ) -> Result<Self> {
        let merged = format!("{prefix}_down_inject.weight");
        let down = if rd.has(&merged) {
            let w = rd.qmatmul(&merged)?;
            let out_dim = w.dims().map(|(o, _)| o).ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "qwen4exp: `{merged}` has unknown dimensions"
                ))
            })?;
            if out_dim <= hc {
                candle_core::bail!(
                    "qwen4exp: `{merged}` output dim {out_dim} must exceed hc {hc}"
                );
            }
            HyperDown::Merged {
                w,
                low_rank: out_dim - hc,
            }
        } else {
            let inject_name = format!("{prefix}_inject.weight");
            let inject = if rd.has(&inject_name) {
                Some(rd.qmatmul(&inject_name)?)
            } else if require_inject {
                candle_core::bail!(
                    "qwen4exp: missing `{inject_name}` (and merged `{merged}`)"
                );
            } else {
                None
            };
            let down_name = format!("{prefix}_down.weight");
            if !rd.has(&down_name) {
                let mut related: Vec<String> = rd
                    .src
                    .ct
                    .tensor_infos
                    .keys()
                    .chain(rd.src.raw.iter().flat_map(|r| r.tensors.keys()))
                    .chain(rd.src.extra.iter().flat_map(|s| {
                        s.ct.tensor_infos
                            .keys()
                            .chain(s.raw.iter().flat_map(|r| r.tensors.keys()))
                    }))
                    .filter(|name| name.starts_with(prefix) || name.starts_with("output"))
                    .cloned()
                    .collect();
                related.sort();
                related.dedup();
                related.truncate(12);
                let found = if related.is_empty() {
                    "none".to_string()
                } else {
                    related.join(", ")
                };
                candle_core::bail!(
                    "qwen4exp: missing `{down_name}` (and merged `{merged}`); \
                     ensure this GGUF is a complete qwen4exp model and not a partial, \
                     sidecar, or draft file (related tensors present: {found})"
                );
            }
            HyperDown::Split {
                down: rd.qmatmul(&down_name)?,
                inject,
            }
        };
        Ok(Self {
            norm: stream_gamma(rd, &format!("{prefix}_norm.weight"), hc, n_embd)?.contiguous()?,
            down,
            up: rd.qmatmul(&format!("{prefix}_up.weight"))?,
            hc,
            eps,
        })
    }

    /// Mix the streams `res` (`[1, t, hc·n]`) into one block input
    /// `[1, t, n]`, plus the pre-scaled scatter logits `[1, t, hc]` (already
    /// divided by `hc`, matching llama.cpp `build_hc_mix`) for [`Self::combine`].
    #[cfg(feature = "cuda")]
    pub(super) fn is_cuda_resident(&self) -> bool {
        let down_ok = match &self.down {
            HyperDown::Merged { w, .. } => super::weight_is_cuda(w),
            HyperDown::Split { down, inject } => {
                super::weight_is_cuda(down) && inject.as_ref().is_none_or(super::weight_is_cuda)
            }
        };
        self.norm.device().is_cuda() && down_ok && super::weight_is_cuda(&self.up)
    }

    pub(super) fn mix(&self, res: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let _p = super::prof::Phase::start(super::prof::Slot::Mix);
        let (b, t, wide) = res.dims3()?;
        let n = wide / self.hc;
        #[cfg(feature = "cuda")]
        if super::hc_cuda_ready(res)
            && super::hc_cuda_ready(&self.norm)
            && self.norm.dims() == [self.hc, n]
        {
            if let Some(paired) = self.mix_cuda(res)? {
                return Ok(paired);
            }
        }
        let xn = grouped_rms(&res.reshape((b, t, self.hc, n))?, &self.norm, self.eps)?
            .reshape((b, t, wide))?;
        let hc_f = self.hc as f64;
        let (lo, inject) = match &self.down {
            HyperDown::Merged { w, low_rank } => {
                let both = (w.forward(&xn)? / hc_f)?;
                let lo = silu(&both.narrow(D::Minus1, 0, *low_rank)?)?;
                let inject = both.narrow(D::Minus1, *low_rank, self.hc)?;
                (lo, Some(inject))
            }
            HyperDown::Split { down, inject } => {
                let lo = silu(&(down.forward(&xn)? / hc_f)?)?;
                let inject = inject
                    .as_ref()
                    .map(|w| w.forward(&xn)? / hc_f)
                    .transpose()?;
                (lo, inject)
            }
        };
        let gate = self.up.forward(&lo)?;
        let open = sigmoid(&gate)?;
        let mixed = match gated_mean_row(&xn, &open, self.hc, n) {
            Some(row) => Tensor::from_vec(row, (b, t, n), res.device())?,
            None => (xn * open)?.reshape((b, t, self.hc, n))?.mean(2)?,
        };
        Ok((mixed, inject))
    }

    /// Add the block output `out` (`[1, t, n]`) to every stream of `res`,
    /// scaled per stream by `2·sigmoid(inject)` (`inject` is already scaled by
    /// `1/hc` in [`Self::mix`]) — a zero injection is a plain residual add.
    pub(super) fn combine(&self, res: &Tensor, out: &Tensor, inject: &Tensor) -> Result<Tensor> {
        let _p = super::prof::Phase::start(super::prof::Slot::Mix);
        let (b, t, wide) = res.dims3()?;
        #[cfg(feature = "cuda")]
        if super::hc_cuda_ready(res)
            && super::hc_cuda_ready(out)
            && super::hc_cuda_ready(inject)
            && inject.dims() == [b, t, self.hc]
        {
            let n = wide / self.hc;
            let res2 = res.reshape((b * t, self.hc, n))?;
            let out2 = out.reshape((b * t, n))?;
            let inj2 = inject.reshape((b * t, self.hc))?;
            return super::hc_cuda::combine(&res2, &out2, &inj2, b * t, self.hc, n)
                .and_then(|y| y.reshape((b, t, wide)));
        }
        let w = (sigmoid(inject)? * 2.0)?; // [b, t, hc]
        let add = out.unsqueeze(2)?.broadcast_mul(&w.unsqueeze(3)?)?; // [b, t, hc, n]
        res + add.reshape((b, t, wide))?
    }

    /// The fused CUDA `mix` (see `hc_cuda`): returns `None` when the split
    /// `down`/`inject` variant needs the generic path (the merged projection is
    /// the one shipped tensors use).
    #[cfg(feature = "cuda")]
    fn mix_cuda(&self, res: &Tensor) -> Result<Option<(Tensor, Option<Tensor>)>> {
        let (b, t, wide) = res.dims3()?;
        let (hc, n) = (self.hc, wide / self.hc);
        let rows = b * t * hc;
        let inv_hc = (1.0f64 / hc as f64) as f32;
        let xn = super::hc_cuda::rms_w(&res.reshape((rows, n))?, &self.norm, hc, self.eps as f32)?;
        let (lo, inject) = match &self.down {
            HyperDown::Merged { w, low_rank } => {
                let both = w.forward(&xn.reshape((b, t, wide))?)?; // [b, t, low_rank + hc]
                let (_, _, cols) = both.dims3()?;
                let both2 = both.reshape((b * t, cols))?;
                let lo = super::hc_cuda::silu_scale(&both2, *low_rank, inv_hc)?; // [b*t, low_rank]
                let inject = super::hc_cuda::inject(&both2, *low_rank, hc, inv_hc)?; // [b*t, hc]
                (
                    lo.reshape((b, t, *low_rank))?,
                    Some(inject.reshape((b, t, hc))?),
                )
            }
            HyperDown::Split { .. } => return Ok(None),
        };
        let gate = self.up.forward(&lo)?; // [b, t, wide]
        let mixed = super::hc_cuda::gate_mean(
            &xn.reshape((b * t, hc, n))?,
            &gate.reshape((b * t, hc, n))?,
            hc,
            n,
        )?; // [b*t, n]
        Ok(Some((mixed.reshape((b, t, n))?, inject)))
    }
}

/// The mean over `hc` streams of `x · gate` for one host row (`[1, 1, hc·n]`
/// each). Same operations in the same order as `(x * gate).mean(streams)`,
/// so the same bits, walking each stream once. `None` for more than one row
/// or tensors that are not contiguous host f32.
fn gated_mean_row(x: &Tensor, gate: &Tensor, hc: usize, n: usize) -> Option<Vec<f32>> {
    use crate::moe::with_cpu_f32;
    if n == 0 || x.elem_count() != hc * n || gate.elem_count() != hc * n {
        return None;
    }
    with_cpu_f32(x, |x| {
        with_cpu_f32(gate, |gate| {
            let mut sum = vec![0f32; n];
            for (x, gate) in x.chunks_exact(n).zip(gate.chunks_exact(n)) {
                for ((s, &x), &g) in sum.iter_mut().zip(x).zip(gate) {
                    *s += x * g;
                }
            }
            // `mean` scales through an affine op, `v * scale + 0`.
            let scale = (1f64 / hc as f64) as f32;
            for s in &mut sum {
                *s = *s * scale + 0.0;
            }
            sum
        })
    })
    .flatten()
}

// ─── PLE n-gram hash embeddings ──────────────────────────────────────────────

/// The n-gram hash that picks each token's PLE table rows.
#[derive(Debug, Clone)]
struct PleHash {
    ngram: usize,
    heads_per_ngram: usize,
    eos: u32,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab: Vec<u64>,
}

impl PleHash {
    fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Table rows `[t × n_heads]` for the last `t` tokens of `history`.
    ///
    /// Token `i`'s context is itself plus its `ngram - 1` predecessors, read
    /// as EOS before the sequence start and at or before an EOS (a token's
    /// own EOS does not cut it).  For each n-gram size `n` the hash is
    /// `ctx[0]·m[0] ^ … ^ ctx[n-1]·m[n-1]` (wrapping u64), reduced modulo
    /// each head's vocabulary and offset into the shared table.
    fn rows(&self, history: &[u32], t: usize) -> Vec<u32> {
        let start = history.len() - t;
        let mut out = Vec::with_capacity(t * self.n_heads());
        let mut ctx = vec![0u64; self.ngram];
        for i in start..history.len() {
            ctx[0] = history[i] as u64;
            let mut cut = false;
            for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
                let prev = i.checked_sub(s).map(|p| history[p]);
                cut = cut || prev.is_none_or(|tok| tok == self.eos);
                *slot = if cut {
                    self.eos as u64
                } else {
                    prev.unwrap() as u64
                };
            }
            for n in 2..=self.ngram {
                let mixed = (0..n).fold(0u64, |acc, j| {
                    acc ^ ctx[j].wrapping_mul(self.multipliers[j])
                });
                for g in 0..self.heads_per_ngram {
                    let h = (n - 2) * self.heads_per_ngram + g;
                    out.push((mixed % self.head_vocab[h] + self.head_offsets[h]) as u32);
                }
            }
        }
        out
    }
}

/// `ple.*` settings: which layer carries the PLE block and its hash.
#[derive(Debug, Clone)]
pub(super) struct PleConfig {
    pub(super) layer: usize,
    hash: PleHash,
    kernel: usize,
}

impl PleConfig {
    /// `None` when the file configures no PLE layer.
    pub(super) fn from_meta(m: &Meta<'_>, n_layer: usize) -> Result<Option<Self>> {
        let layers = m.array_u64("ple.layers").unwrap_or_default();
        let layer = match layers.as_slice() {
            [] => return Ok(None),
            &[l] if (l as usize) < n_layer => l as usize,
            other => candle_core::bail!(
                "{}: expected one PLE layer below {n_layer}, got {other:?}",
                m.arch()
            ),
        };
        let ngram = m.u32("ple.ngram_size")? as usize;
        let heads_per_ngram = m.u32("ple.heads_per_ngram")? as usize;
        let n_heads = ngram.saturating_sub(1) * heads_per_ngram;
        let need = |key: &str, n: usize| -> Result<Vec<u64>> {
            match m.array_u64(key) {
                Some(v) if v.len() >= n => Ok(v),
                v => candle_core::bail!(
                    "{}: `{}` needs {n} entries, got {:?}",
                    m.arch(),
                    m.key(key),
                    v.map(|v| v.len())
                ),
            }
        };
        let hash = PleHash {
            ngram,
            heads_per_ngram,
            eos: m.u32("ple.eos_token_id")?,
            multipliers: need("ple.layer_multipliers", ngram)?,
            head_offsets: need("ple.head_offsets", n_heads)?,
            head_vocab: need("ple.head_vocab_sizes", n_heads)?,
        };
        let kernel = m.u32("ple.conv_kernel")? as usize;
        if ngram < 2 || n_heads == 0 || kernel == 0 || hash.head_vocab[..n_heads].contains(&0) {
            candle_core::bail!("{}: invalid PLE n-gram configuration", m.arch());
        }
        Ok(Some(Self {
            layer,
            hash,
            kernel,
        }))
    }
}

/// The PLE block of one layer.
///
/// The n-gram lookup table (`per_layer_token_embd.weight`, ~20.5B parameters on
/// Qwen4-35B-A3B) always stays on `Device::Cpu` (mmap-borrowed when mapped):
/// only the tiny `[t · n_heads, ple_dim]` rows gathered for the current step
/// cross to the model's compute device, mirroring DeepSeek-V4.1's engram.
pub(super) struct Ple {
    hash: PleHash,
    table: TokenEmbedding,
    /// Optional scalar scale (`per_layer_token_embd.scale`, FP8 checkpoints).
    scale: Option<f32>,
    /// Byte-range prefetch handle for the mapped table (`--engram-tier ram`
    /// and the separate `engram_residency` report).
    prefetch: Option<Arc<dyn MmapPrefetch>>,
    key: Weight,   // n_embd → hc·n_embd
    value: Weight, // n_embd → n_embd
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    conv: Tensor, // [hc·n_embd, kernel]
    kernel: usize,
    hc: usize,
    eps: f64,
}

impl Ple {
    pub(super) fn load<R: Read + Seek>(
        rd: &mut Reader<R>,
        cfg: &PleConfig,
        p: &str,
        hc: usize,
        n_embd: usize,
        eps: f64,
        promote_to_ram: bool,
    ) -> Result<Self> {
        let wide = hc * n_embd;
        let (table_qt, prefetch) = rd.qtensor_on_cpu_with_prefetch("per_layer_token_embd.weight")?;
        if promote_to_ram {
            if let Some(p) = &prefetch {
                p.prefetch();
            }
        }
        let scale = if rd.has("per_layer_token_embd.scale") {
            let vals = rd
                .qtensor_on_cpu("per_layer_token_embd.scale")?
                .dequantize(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            if vals.len() != 1 {
                candle_core::bail!(
                    "qwen4exp: per_layer_token_embd.scale must be a scalar, got {} elements",
                    vals.len()
                );
            }
            Some(vals[0])
        } else {
            None
        };
        Ok(Self {
            hash: cfg.hash.clone(),
            table: TokenEmbedding::load(table_qt, &Device::Cpu)?,
            scale,
            prefetch,
            key: rd.qmatmul(&format!("{p}.ple_key.weight"))?,
            value: rd.qmatmul(&format!("{p}.ple_value.weight"))?,
            norm_key: stream_gamma(rd, &format!("{p}.ple_norm_key.weight"), hc, n_embd)?,
            norm_query: stream_gamma(rd, &format!("{p}.ple_norm_query.weight"), hc, n_embd)?,
            norm_conv: stream_gamma(rd, &format!("{p}.ple_norm_conv.weight"), hc, n_embd)?,
            conv: rd
                .f32_tensor(&format!("{p}.ple_conv1d.weight"))?
                .reshape((wide, cfg.kernel))?,
            kernel: cfg.kernel,
            hc,
            eps,
        })
    }

    /// Mapped byte size of the PLE table (0 when not mmap-backed).
    pub(super) fn mapped_bytes(&self) -> u64 {
        self.prefetch
            .as_ref()
            .and_then(|p| p.mapped_range())
            .map_or(0, |r| r.len as u64)
    }

    /// Currently resident bytes of the mapped PLE table (`None` off Linux or
    /// when not mmap-backed).
    pub(super) fn resident_bytes(&self) -> Option<u64> {
        let range = self.prefetch.as_ref()?.mapped_range()?;
        let (resident, total) = range.resident_pages()?;
        if total == 0 {
            return Some(0);
        }
        let page = range.len.div_ceil(total) as u64;
        Some((resident as u64).saturating_mul(page).min(range.len as u64))
    }

    /// History the dilated conv needs: `(kernel - 1) · ngram` positions.
    fn history_len(&self) -> usize {
        (self.kernel - 1) * self.hash.ngram
    }

    /// Add the PLE contribution to the streams `res` (`[1, t, hc·n]`) for the
    /// last `t` tokens of `history`, continuing the conv from `conv_state`.
    pub(super) fn forward(
        &self,
        res: &Tensor,
        history: &[u32],
        conv_state: &mut Option<Tensor>,
        capture: &mut Option<super::RecurrentSnapshot>,
    ) -> Result<Tensor> {
        let (b, t, wide) = res.dims3()?;
        let n = wide / self.hc;
        let dev = res.device();
        if history.len() < t {
            candle_core::bail!("PLE needs the token history of every input position");
        }
        // Gather the hashed rows on the host (the 20.5B table stays CPU-mmap'd)
        // and transfer only the gathered `[b, t, n_heads * ple_dim]` rows.
        let rows = Tensor::new(self.hash.rows(history, t), &Device::Cpu)?;
        let mut emb = self.table.forward(&rows)?;
        if let Some(scale) = self.scale {
            emb = (emb * scale as f64)?;
        }
        let emb = if dev.is_cpu() { emb } else { emb.to_device(dev)? }.reshape((b, t, ()))?;

        // Per-stream gate from a key/query dot product with a signed sqrt.
        let key = grouped_rms(
            &self.key.forward(&emb)?.reshape((b, t, self.hc, n))?,
            &self.norm_key,
            self.eps,
        )?;
        let query = grouped_rms(
            &res.reshape((b, t, self.hc, n))?,
            &self.norm_query,
            self.eps,
        )?;
        let gate = crate::ngram::keyed_gate(&key, &query)?; // [b, t, hc]
        let gated = self
            .value
            .forward(&emb)?
            .unsqueeze(2)?
            .broadcast_mul(&gate.unsqueeze(3)?)?; // [b, t, hc, n]

        // Depthwise causal conv over time, dilated by the n-gram size.
        let normalized = grouped_rms(&gated, &self.norm_conv, self.eps)?.reshape((t, wide))?;
        let hist = self.history_len();
        // A verification pass may be rolled back, so record the window it is
        // about to overwrite together with the rows that overwrite it: the
        // rollback re-slices this same window over the retained prefix.
        let ple_pre = if capture.is_some() {
            Some(conv_state.clone().unwrap_or(Tensor::zeros(
                (hist, wide),
                DType::F32,
                dev,
            )?))
        } else {
            None
        };
        let prev = match conv_state.take() {
            Some(p) => p,
            None => Tensor::zeros((hist, wide), DType::F32, dev)?,
        };
        let padded = Tensor::cat(&[&prev, &normalized], 0)?; // [hist + t, wide]
        let mut conv: Option<Tensor> = None;
        for k in 0..self.kernel {
            // Tap k reads (kernel - 1 - k) · ngram positions back.
            let start = hist - (self.kernel - 1 - k) * self.hash.ngram;
            let term = padded
                .narrow(0, start, t)?
                .broadcast_mul(&self.conv.narrow(1, k, 1)?.t()?)?;
            conv = Some(match conv {
                Some(c) => (c + term)?,
                None => term,
            });
        }
        *conv_state = Some(padded.narrow(0, t, hist)?.contiguous()?);
        if let (Some(pre), Some(cap)) = (ple_pre, capture.as_mut()) {
            cap.ple_pre = Some(pre);
            cap.ple_normalized = Some(normalized.clone());
        }
        let conv = silu(&conv.expect("kernel >= 1"))?.reshape((b, t, wide))?;
        res + (gated.reshape((b, t, wide))? + conv)?
    }
}

// ─── QSA block-sparse attention ──────────────────────────────────────────────

/// `attention.indexer.*` / `attention.compress_ratios` settings.
#[derive(Debug, Clone)]
pub(super) struct QsaConfig {
    n_heads: usize,
    dim: usize,
    top_k: usize,
    /// Per layer; 0 = dense attention.
    ratios: Vec<usize>,
}

impl QsaConfig {
    /// `None` when no layer has a compress ratio.
    pub(super) fn from_meta(m: &Meta<'_>, n_layer: usize) -> Result<Option<Self>> {
        let ratios = m.array_u32("attention.compress_ratios", n_layer);
        if ratios.iter().all(|&r| r == 0) {
            return Ok(None);
        }
        Ok(Some(Self {
            n_heads: m.u32("attention.indexer.head_count")? as usize,
            dim: m.u32("attention.indexer.key_length")? as usize,
            top_k: m.u32("attention.indexer.top_k")? as usize,
            ratios,
        }))
    }
}

/// The indexer of one full-attention layer.
pub(super) struct Qsa {
    q_proj: Weight, // n_embd → heads·dim
    k_proj: Weight, // n_embd → dim
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    rope: Arc<Rope>,
    n_heads: usize,
    dim: usize,
    /// Positions per pooled block (`attention.compress_ratios[layer]`).
    ratio: usize,
    /// Cells of whole blocks each query may select (`indexer.top_k`).
    top_k: usize,
}

/// Rows the raw indexer keys are appended in, so appending a token copies at
/// most one slab instead of the whole key history (which grew quadratically
/// over a generation).  Rewinds, forks and row ranges work across slabs.
const KEY_SLAB_ROWS: usize = 256;

/// The raw indexer keys appended so far, in slabs of up to `KEY_SLAB_ROWS`
/// rows `[rows, d]`.  `len` is the total number of rows (positions).
#[derive(Default, Clone)]
struct KeySlabs {
    slabs: Vec<Tensor>,
    len: usize,
}

impl KeySlabs {
    fn rows(&self) -> usize {
        self.len
    }

    /// Append `new` (`[t, d]`), merging into the last slab when it has room.
    fn append(&mut self, new: Tensor) -> Result<()> {
        let t = new.dim(0)?;
        self.len += t;
        match self.slabs.last_mut() {
            Some(last)
                if t > 0
                    && last.dim(0)? + t <= KEY_SLAB_ROWS
                    && last.device().same_device(new.device()) =>
            {
                *last = Tensor::cat(&[&*last, &new], 0)?;
            }
            _ if t > 0 => self.slabs.push(new),
            _ => {}
        }
        Ok(())
    }

    /// Rows `[start, start + n)` as one tensor; spans at most two slabs when
    /// `n <= KEY_SLAB_ROWS`.
    fn range(&self, start: usize, n: usize) -> Result<Tensor> {
        if n == 0 || start + n > self.len {
            candle_core::bail!("key range {start}..{} past the cache ({})", start + n, self.len);
        }
        let mut parts = Vec::new();
        let mut left = n;
        let mut from = start;
        for slab in &self.slabs {
            let rows = slab.dim(0)?;
            if from >= rows {
                from -= rows;
                continue;
            }
            let take = left.min(rows - from);
            parts.push(slab.narrow(0, from, take)?);
            left -= take;
            if left == 0 {
                break;
            }
            from = 0;
        }
        match parts.len() {
            0 => candle_core::bail!("empty key range"),
            1 => Ok(parts.pop().unwrap()),
            _ => Ok(Tensor::cat(&parts, 0)?),
        }
    }

    /// Keep the first `keep` rows in place, compacting a cut boundary slab.
    fn truncate(&mut self, keep: usize) -> Result<()> {
        if keep >= self.len {
            return Ok(());
        }
        self.len = keep;
        let mut at = 0;
        let mut n_keep = 0;
        for slab in &self.slabs {
            let rows = slab.dim(0)?;
            if at + rows <= keep {
                n_keep += 1;
                at += rows;
            } else {
                break;
            }
        }
        let rest = keep - at;
        if rest == 0 {
            self.slabs.truncate(n_keep);
        } else {
            let cut = crate::attention::compact_copy(&self.slabs[n_keep].narrow(0, 0, rest)?)?;
            self.slabs.truncate(n_keep);
            self.slabs.push(cut);
        }
        Ok(())
    }

    /// Rows `[0, min(keep, len))` on `device` as a fresh cache (cut rows get
    /// buffers of their own, see [`crate::attention::rows_on`]).
    fn fork(&self, keep: usize, device: &Device) -> Result<Self> {
        use crate::attention::{compact_copy, rows_on};
        let mut slabs = Vec::new();
        let mut len = 0;
        for slab in &self.slabs {
            if len >= keep {
                break;
            }
            let rows = slab.dim(0)?;
            let take = rows.min(keep - len);
            if take == rows {
                slabs.push(rows_on(slab, rows, device)?);
            } else {
                let cut = compact_copy(&slab.narrow(0, 0, take)?)?;
                slabs.push(if cut.device().same_device(device) {
                    cut
                } else {
                    cut.to_device(device)?
                });
            }
            len += take;
        }
        Ok(Self { slabs, len })
    }

    fn bytes(&self) -> u64 {
        self.slabs.iter().map(crate::attention::tensor_bytes).sum()
    }
}

/// Per-session indexer state of one QSA layer: the raw indexer keys
/// appended so far, and the pooled block keys of every complete block.
///
/// Pooling a block (mean over its `ratio` raw keys, RMS norm, RoPE) only
/// depends on that block's raw keys and its start position, so it is done
/// once, when the block completes; forwards over later positions reuse the
/// pooled rows. (Before the per-session caching the mask call re-derived
/// every block from the whole raw key cache on each forward.)
#[derive(Default, Clone)]
pub(super) struct QsaCache {
    /// Raw indexer keys `[0, len)`, `len` = positions appended so far.
    /// Rewinds keep the rows beyond the new end, as before.
    keys: KeySlabs,
    /// Pooled keys of complete blocks `[len / r, d]` (post-norm, post-RoPE).
    pooled: Option<Tensor>,
    /// `pooled` transposed `[d, blocks]`, built on first use after `pooled`
    /// changes so a token does not copy the whole pooled table.
    pooled_t: Option<Tensor>,
    /// Raw-key position the pooled blocks were built from: exactly
    /// `pooled / r` complete blocks, covering positions `[0, pooled_to)`.
    ///
    /// A rollback rewinds the position but overwrites the raw keys from there
    /// on, so every block reaching into the rewound range is stale even when
    /// the block *count* happens to land on the same number.  Recording the
    /// position rather than the count lets a rewind cut at
    /// `min(pooled_to, offset) / r` — the last block that still lies entirely
    /// inside the untouched prefix.
    pooled_to: usize,
}

impl QsaCache {
    /// The cache as of position `keep`, on `device`: raw keys cut to `keep`
    /// rows and only the blocks pooled entirely before it.  [`Qsa::mask`]
    /// replaces these tensors rather than writing into them, so the rows are
    /// shared, not copied, on the same device.
    pub(super) fn fork(&self, keep: usize, device: &Device) -> Result<Self> {
        use crate::attention::rows_on;
        // Cut rows get buffers of their own (a view keeps the whole tensor).
        let keys = self.keys.fork(keep, device)?;
        // `pooled_to` is exactly `blocks * ratio` (see `mask`), so the ratio
        // is recovered from the two.
        let (pooled, pooled_to) = match &self.pooled {
            Some(p) if p.dim(0)? > 0 => {
                let blocks = p.dim(0)?;
                let r = self.pooled_to / blocks;
                let n = (self.pooled_to.min(keep) / r.max(1)).min(blocks);
                if n == 0 {
                    (None, 0)
                } else {
                    (Some(rows_on(p, n, device)?), n * r)
                }
            }
            _ => (None, 0),
        };
        Ok(Self {
            keys,
            pooled,
            pooled_t: None,
            pooled_to,
        })
    }

    /// Cut the cache back to its first `keep` positions in place, dropping any
    /// pooled blocks that reach past `keep`.
    pub(super) fn truncate(&mut self, keep: usize) -> Result<()> {
        if keep == 0 {
            *self = Self::default();
            return Ok(());
        }
        self.keys.truncate(keep)?;
        if let Some(p) = self.pooled.as_mut() {
            let blocks = p.dim(0)?;
            if blocks > 0 {
                let r = self.pooled_to / blocks;
                let n = (self.pooled_to.min(keep) / r.max(1)).min(blocks);
                if n == 0 {
                    self.pooled = None;
                    self.pooled_t = None;
                    self.pooled_to = 0;
                } else if n < blocks {
                    *p = p.narrow(0, 0, n)?;
                    self.pooled_t = None;
                    self.pooled_to = n * r;
                }
            }
        }
        Ok(())
    }

    /// Bytes the cached keys hold.
    pub(super) fn bytes(&self) -> u64 {
        use crate::attention::tensor_bytes;
        self.keys.bytes()
            + self.pooled.as_ref().map_or(0, tensor_bytes)
            + self.pooled_t.as_ref().map_or(0, tensor_bytes)
    }
}

impl Qsa {
    /// Load layer `layer`'s indexer when it has a compress ratio (and the
    /// file ships indexer tensors; without them llama.cpp runs dense).
    pub(super) fn load<R: Read + Seek>(
        rd: &mut Reader<R>,
        cfg: &QsaConfig,
        layer: usize,
        p: &str,
        rope: Arc<Rope>,
        eps: f64,
    ) -> Result<Option<Self>> {
        let ratio = cfg.ratios.get(layer).copied().unwrap_or(0);
        if ratio == 0 || !rd.has(&format!("{p}.indexer.k_proj.weight")) {
            return Ok(None);
        }
        Ok(Some(Self {
            q_proj: rd.qmatmul(&format!("{p}.indexer.q_proj.weight"))?,
            k_proj: rd.qmatmul(&format!("{p}.indexer.k_proj.weight"))?,
            q_norm: rd.rms_norm(&format!("{p}.indexer.q_norm.weight"), eps)?,
            k_norm: rd.rms_norm(&format!("{p}.indexer.k_norm.weight"), eps)?,
            rope,
            n_heads: cfg.n_heads,
            dim: cfg.dim,
            ratio,
            top_k: cfg.top_k,
        }))
    }

    /// Append this input's raw indexer keys to the cache and return the
    /// attention mask `[1, 1, t, offset + t]` restricting each query to its
    /// selected cells — or `None` while the context is short enough that
    /// every query sees all of it (the selection is then dense).
    ///
    /// Selection for a query at position `q` (llama.cpp
    /// `build_qsa_top_k`): the incomplete tail block `[(q+1)/r·r, q]` is
    /// always visible; every earlier (complete) block is scored by
    /// `Σ_heads relu(q_h · k_b)`, where `k_b` is the RMS-normed, RoPE'd mean
    /// of the block's raw keys; the best blocks fill the budget of
    /// `top_k + r − 1` cells.  llama.cpp resolves a partial block at the
    /// budget edge with an unspecified tie order; here its earliest
    /// positions are taken.
    pub(super) fn mask(
        &self,
        cache: &mut QsaCache,
        xs: &Tensor,
        offset: usize,
    ) -> Result<Option<Tensor>> {
        let (_, t, _) = xs.dims3()?;
        let (r, d, dev) = (self.ratio, self.dim, xs.device());
        let new = self.k_proj.forward(xs)?.reshape((t, d))?;
        // A rollback (speculative rejection) rewinds the position but the raw
        // keys are append-only, so rows for the rejected tail are still there.
        // Keep only the `offset` rows the current position implies; without
        // this the block pooling below would mix rejected positions back in.
        if cache.keys.rows() > offset {
            cache.keys.truncate(offset)?;
        }
        cache.keys.append(new)?;
        let len = offset + t;
        // A rewind (positions moving backward) leaves the pooled blocks that
        // reach into the rewound range stale — their raw keys have just been
        // dropped above and are about to be replaced.  Cutting by *count*
        // (`len / r`) misses a block that stays at the same count but was
        // pooled from rejected tokens, so cut by the position the surviving
        // blocks were actually built from: everything from `offset` on is
        // rewritten, so only `min(pooled_to, offset) / r` blocks stand.
        let pooled_to = cache.pooled_to.min(offset);
        let n_prev = pooled_to / r;
        if cache
            .pooled
            .as_ref()
            .is_some_and(|p| p.dim(0).is_ok_and(|n| n > n_prev))
        {
            if let Some(p) = cache.pooled.take() {
                cache.pooled = Some(p.narrow(0, 0, n_prev)?);
            }
            cache.pooled_t = None;
        }
        // Pool, RMS-norm and RoPE only the blocks this chunk completed; the
        // earlier blocks were finished by earlier forwards (see QsaCache).
        let n_blocks = len / r;
        let have = match cache.pooled.as_ref() {
            Some(p) => p.dim(0)?,
            None => 0,
        };
        if n_blocks > have {
            let n = n_blocks - have;
            let fresh = cache.keys.range(have * r, n * r)?;
            let pooled_new = fresh.reshape((n, r, d))?.mean(1)?;
            let pooled_new = self.k_norm.forward(&pooled_new)?;
            let starts: Vec<u32> = (have..n_blocks).map(|b| (b * r) as u32).collect();
            let pooled_new = self
                .rope
                .apply_at(&pooled_new, &Tensor::new(starts, dev)?)?; // [n, d]
            cache.pooled = Some(match cache.pooled.take() {
                Some(p) => Tensor::cat(&[&p, &pooled_new], 0)?,
                None => pooled_new,
            });
            cache.pooled_t = None;
        }
        cache.pooled_to = n_blocks * r;

        let width = self.top_k + r - 1;
        if len <= width {
            return Ok(None);
        }
        if cache.pooled_t.is_none() {
            let pooled = cache.pooled.as_ref().expect("pooled block keys"); // [blocks, d]
            cache.pooled_t = Some(pooled.t()?.contiguous()?); // [d, blocks]
        }
        let pooled_t = cache.pooled_t.as_ref().expect("pooled transpose"); // [d, blocks]

        // Indexer queries at their own positions.
        let q = self.q_proj.forward(xs)?.reshape((1, t, self.n_heads, d))?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?; // [1, heads, t, d]
        let q = self.rope.apply_leading(&q, offset)?.squeeze(0)?; // [heads, t, d]
        let scores_tensor = q
            .broadcast_matmul(pooled_t)? // [heads, t, blocks]
            .relu()?
            .sum(0)?;
        let mut mask = vec![f32::NEG_INFINITY; t * len];
        let mut order: Vec<usize> = Vec::with_capacity(n_blocks);
        let fill_row = |i: usize, score: &[f32], mask: &mut [f32], order: &mut Vec<usize>| {
            let q_pos = offset + i;
            let row = &mut mask[i * len..(i + 1) * len];
            if q_pos < width {
                row[..=q_pos].fill(0.0);
                return;
            }
            let tail = (q_pos + 1) / r * r;
            row[tail..=q_pos].fill(0.0);
            let budget = width - (q_pos + 1 - tail);
            order.clear();
            order.extend(0..tail / r);
            // Only the best `ceil(budget / r)` blocks can matter: select
            // them (the comparator is total, so the select keeps the same
            // prefix a full sort would) and fill the selected blocks in that
            // order — the first `need - 1` whole, the last with the rest.
            let cmp = |a: &usize, b: &usize| score[*b].total_cmp(&score[*a]).then(a.cmp(b));
            let need = budget.div_ceil(r).min(order.len());
            if need > 0 && need < order.len() {
                order.select_nth_unstable_by(need - 1, cmp);
                order.truncate(need);
                // The element at `need - 1` is the last (lowest-scoring) of
                // the selected blocks; fill the others whole, it with the rest.
                let last = order[need - 1];
                let rest = budget - (need - 1) * r;
                for &b in &order[..need - 1] {
                    row[b * r..b * r + r].fill(0.0);
                }
                row[last * r..last * r + rest.min(r)].fill(0.0);
            } else {
                // Either nothing to select or every block is a candidate:
                // keep the sorted fill order so a partial last block matches
                // the full sort.
                order.sort_by(cmp);
                let mut left = budget;
                for &b in order.iter() {
                    if left == 0 {
                        break;
                    }
                    let take = left.min(r);
                    row[b * r..b * r + take].fill(0.0);
                    left -= take;
                }
            }
        };
        if t == 1 {
            let score = scores_tensor.squeeze(0)?.to_vec1::<f32>()?;
            fill_row(0, &score, &mut mask, &mut order);
        } else {
            let scores = scores_tensor.to_vec2::<f32>()?;
            for (i, score) in scores.iter().enumerate() {
                fill_row(i, score, &mut mask, &mut order);
            }
        }
        Ok(Some(Tensor::from_vec(mask, (1, 1, t, len), dev)?))
    }
}

#[cfg(test)]
pub(super) fn tiny_qsa_for_test(dev: &Device) -> Result<Qsa> {
    tiny_qsa_with_rope(dev, 64)
}

#[cfg(all(test, feature = "cuda"))]
pub(super) fn tiny_hyper_mix_for_test(
    dev: &Device,
    hc: usize,
    n: usize,
    low_rank: usize,
    mut seed: u64,
    with_inject: bool,
) -> Result<HyperMix> {
    use candle_core::quantized::QMatMul;
    let lcg = |seed: &mut u64| {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 - 8_388_608.0) / 8_388_608.0 * 0.15
    };
    let wide = hc * n;
    let mat = |rows: usize, cols: usize, seed: &mut u64| -> Result<Tensor> {
        let v: Vec<f32> = (0..rows * cols).map(|_| lcg(seed)).collect();
        Tensor::from_vec(v, (rows, cols), &Device::Cpu)?.to_device(dev)
    };
    let norm_v: Vec<f32> = (0..wide).map(|_| 1.0 + lcg(&mut seed) * 0.2).collect();
    let norm = Tensor::from_vec(norm_v, (hc, n), &Device::Cpu)?.to_device(dev)?;
    let down = if with_inject {
        HyperDown::Merged {
            w: Weight::Candle(QMatMul::Tensor(mat(low_rank + hc, wide, &mut seed)?)),
            low_rank,
        }
    } else {
        HyperDown::Split {
            down: Weight::Candle(QMatMul::Tensor(mat(low_rank, wide, &mut seed)?)),
            inject: None,
        }
    };
    Ok(HyperMix {
        norm,
        down,
        up: Weight::Candle(QMatMul::Tensor(mat(wide, low_rank, &mut seed)?)),
        hc,
        eps: 1e-5,
    })
}

#[cfg(test)]
pub(super) fn tiny_qsa_with_rope(dev: &Device, max_seq: usize) -> Result<Qsa> {
    use candle_core::quantized::QMatMul;
    let lcg = |seed: &mut u64| {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 - 8_388_608.0) / 8_388_608.0
    };
    let mut seed = 0xdead_beef;
    let mat = |rows: usize, seed: &mut u64| -> Result<Tensor> {
        let v: Vec<f32> = (0..rows * 8).map(|_| lcg(seed)).collect();
        Tensor::from_vec(v, (rows, 8), dev)
    };
    let norm = || -> Result<RmsNorm> {
        let w = Tensor::ones(8, DType::F32, dev)?;
        RmsNorm::from_qtensor(
            candle_core::quantized::QTensor::quantize(
                &w,
                candle_core::quantized::GgmlDType::F32,
            )?,
            1e-5,
        )
    };
    Ok(Qsa {
        q_proj: Weight::Candle(QMatMul::Tensor(mat(16, &mut seed)?)),
        k_proj: Weight::Candle(QMatMul::Tensor(mat(8, &mut seed)?)),
        q_norm: norm()?,
        k_norm: norm()?,
        rope: Arc::new(Rope::new(
            4,
            10000.0,
            max_seq,
            crate::attention::RopeStyle::Neox,
            dev,
        )?),
        n_heads: 2,
        dim: 8,
        ratio: 4,
        top_k: 2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    /// The hash reads EOS before the sequence start and at/before an EOS in
    /// the window, never at the token itself, and wraps in u64.
    #[test]
    fn ple_hash_resets_on_eos_and_wraps() {
        let h = PleHash {
            ngram: 3,
            heads_per_ngram: 1,
            eos: 9,
            multipliers: vec![3, u64::MAX, 5],
            head_offsets: vec![0, 100],
            head_vocab: vec![7, 11],
        };
        let hash = |ctx: [u64; 3]| {
            let bi = (ctx[0] * 3) ^ ctx[1].wrapping_mul(u64::MAX);
            let tri = bi ^ (ctx[2] * 5);
            vec![(bi % 7) as u32, (tri % 11 + 100) as u32]
        };
        // [4, 9, 6]: 4 has no predecessors; 9 (EOS) keeps its own id; 6 sees
        // EOS right before it, so everything earlier reads as EOS too.
        let rows = h.rows(&[4, 9, 6], 3);
        let mut want = hash([4, 9, 9]);
        want.extend(hash([9, 4, 9]));
        want.extend(hash([6, 9, 9]));
        assert_eq!(rows, want);
        // Only the last `t` tokens get rows, still hashed against history.
        assert_eq!(h.rows(&[4, 9, 6], 1), hash([6, 9, 9]));
    }

    /// A tiny QSA: 8-dim keys, 2 heads, ratio 4, top_k 2 (width 5). f32
    /// weights, unit RMS norms, plain RoPE over half the key width.
    fn tiny_qsa(dev: &Device) -> Result<Qsa> {
        super::tiny_qsa_for_test(dev)
    }

    /// One-shot (a single forward over 9 positions) and token-by-token
    /// forwards must produce the same pooled keys and the same mask rows:
    /// pooling runs only on newly completed blocks, so a block's pooled keys
    /// must not depend on how the cache was assembled. Also checks that a
    /// rewind drops the pooled blocks past the new end, matching a fresh run.
    #[test]
    fn qsa_mask_incremental_matches_one_shot() -> Result<()> {
        let dev = Device::Cpu;
        let qsa = tiny_qsa(&dev)?;
        let lcg = |seed: &mut u64| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 33) as f32 - 8_388_608.0) / 8_388_608.0
        };
        let mut seed = 42;
        let xs: Vec<f32> = (0..9 * 8).map(|_| lcg(&mut seed)).collect();
        let xs = Tensor::from_vec(xs, (1, 9, 8), &dev)?;
        let approx_eq = |a: &[f32], b: &[f32]| -> bool {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| (x - y).abs() < 1e-5)
        };

        // One shot over all 9 positions.
        let mut one = QsaCache::default();
        let full = qsa.mask(&mut one, &xs, 0)?.expect("mask at len 9");
        let pooled_one = one.pooled.as_ref().expect("pooled").to_vec2::<f32>()?;
        assert_eq!(pooled_one.len(), 9 / 4);
        assert_eq!(pooled_one[0].len(), 8);

        // Token by token: None while len <= width, else the mask row.
        let mut inc = QsaCache::default();
        let mut rows: Vec<Option<Vec<f32>>> = Vec::new();
        for i in 0..9 {
            let m = qsa.mask(&mut inc, &xs.narrow(1, i, 1)?, i)?;
            assert_eq!(m.is_some(), i + 1 > 5, "None while len <= width");
            let row = match m {
                Some(m) => Some(m.flatten_all()?.to_vec1::<f32>()?),
                None => None,
            };
            rows.push(row);
        }
        // Raw keys keep growing; pooled holds complete blocks only.
        assert_eq!(inc.keys.rows(), 9);
        let pooled_inc = inc.pooled.as_ref().unwrap().to_vec2::<f32>()?;
        for (a, b) in pooled_one.iter().zip(&pooled_inc) {
            assert!(approx_eq(a, b), "pooled parity {a:?} vs {b:?}");
        }

        // The incremental rows equal the one-shot rows (0.0 / -inf cells, so
        // this is exact as long as the block selection agrees).
        let full_flat = full.flatten_all()?.to_vec1::<f32>()?;
        for (i, row) in rows.iter().enumerate() {
            match row {
                None => assert!(i < 5),
                Some(r) => {
                    assert_eq!(r.len(), i + 1);
                    let want = &full_flat[i * 9..(i + 1) * 9];
                    assert_eq!(r, &want[..i + 1], "mask row {i}");
                }
            }
        }

        // A rewind (offset moving backward) drops pooled blocks past len/r;
        // appending at offset 5 over the 9-position cache must give the same
        // row and pooled keys as a fresh 6-position run.
        let mut rewound = inc.clone();
        let m = qsa
            .mask(&mut rewound, &xs.narrow(1, 0, 1)?, 5)?
            .expect("mask at len 6");
        assert_eq!(rewound.pooled.as_ref().unwrap().dim(0)?, 1);
        let mut fresh = QsaCache::default();
        let mf = qsa
            .mask(&mut fresh, &xs.narrow(1, 0, 6)?, 0)?
            .expect("fresh mask at len 6");
        let m = m.flatten_all()?.to_vec1::<f32>()?;
        let mf = mf.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(m, mf[5 * 6..6 * 6], "rewound mask row");
        let pf = fresh.pooled.as_ref().unwrap().to_vec2::<f32>()?;
        let pr = rewound.pooled.as_ref().unwrap().to_vec2::<f32>()?;
        for (a, b) in pf.iter().zip(&pr) {
            assert!(approx_eq(a, b), "rewound pooled parity");
        }

        // Explicit `truncate` drops both raw keys and pooled blocks past `keep`,
        // matching `fork` and keeping subsequent forwards identical to fresh.
        let mut trunc = inc.clone();
        trunc.truncate(5)?;
        assert_eq!(trunc.keys.rows(), 5);
        assert_eq!(trunc.pooled.as_ref().unwrap().dim(0)?, 1);
        assert_eq!(trunc.pooled_to, 4);
        let mt = qsa
            .mask(&mut trunc, &xs.narrow(1, 0, 1)?, 5)?
            .expect("truncated mask at len 6")
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(mt, mf[5 * 6..6 * 6], "truncated mask row");
        trunc.truncate(0)?;
        assert!(trunc.keys.rows() == 0 && trunc.pooled.is_none() && trunc.pooled_to == 0);
        Ok(())
    }

    /// The raw-key slabs split across `KEY_SLAB_ROWS`, and a rewind into an
    /// earlier slab still pools and masks exactly like a fresh run: token by
    /// token through more than one slab, then rewind across a slab boundary.
    #[test]
    fn qsa_key_slabs_match_one_shot_across_boundaries_and_rewinds() -> Result<()> {
        let dev = Device::Cpu;
        let qsa = tiny_qsa_with_rope(&dev, 512)?;
        let lcg = |seed: &mut u64| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 33) as f32 - 8_388_608.0) / 8_388_608.0
        };
        let mut seed = 7;
        let n = KEY_SLAB_ROWS + 37;
        let xs: Vec<f32> = (0..n * 8).map(|_| lcg(&mut seed)).collect();
        let xs = Tensor::from_vec(xs, (1, n, 8), &dev)?;

        // Incremental token by token across the slab boundary; every row
        // must equal the one-shot mask over the same prefix.
        let mut inc = QsaCache::default();
        for i in 0..n {
            let m = qsa.mask(&mut inc, &xs.narrow(1, i, 1)?, i)?;
            if i + 1 <= 5 {
                assert!(m.is_none(), "dense while len <= width");
                continue;
            }
            let m = m.unwrap().flatten_all()?.to_vec1::<f32>()?;
            let mut one = QsaCache::default();
            let want = qsa
                .mask(&mut one, &xs.narrow(1, 0, i + 1)?, 0)?
                .expect("one-shot mask")
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(m, &want[i * (i + 1)..(i + 1) * (i + 1)], "row {i}");
        }
        assert_eq!(inc.keys.rows(), n);
        assert!(inc.keys.slabs.len() > 1, "keys should span slabs");

        // Rewind to a position before the last slab and continue with new
        // rows: the pooled blocks and mask rows must match a fresh run.
        let cut = KEY_SLAB_ROWS - 9;
        let replacement = Tensor::randn(0f32, 1f32, (1, 6, 8), &dev)?;
        inc.truncate(cut)?;
        assert_eq!(inc.keys.rows(), cut);
        let m = qsa
            .mask(&mut inc, &replacement, cut)?
            .expect("rewound mask")
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut fresh = QsaCache::default();
        let prefix = Tensor::cat(&[&xs.narrow(1, 0, cut)?, &replacement], 1)?;
        let want = qsa
            .mask(&mut fresh, &prefix, 0)?
            .expect("fresh mask")
            .flatten_all()?
            .to_vec1::<f32>()?;
        let len = cut + 6;
        assert_eq!(m, &want[cut * len..(cut + 6) * len], "rewound mask rows");
        let pr = inc.pooled.as_ref().unwrap().to_vec2::<f32>()?;
        let pf = fresh.pooled.as_ref().unwrap().to_vec2::<f32>()?;
        for (a, b) in pf.iter().zip(&pr) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-5, "pooled parity {x} vs {y}");
            }
        }
        Ok(())
    }

    /// The fused CUDA hyper-connection kernels (rms_w, silu_scale, inject,
    /// gate_mean, combine) are bit-identical to the candle op sequences they
    /// replace, over shapes that exercise the block-reduction sizes (n below,
    /// at and above the 1024-thread block, and hc = 4 streams).
    #[cfg(feature = "cuda")]
    #[test]
    fn fused_cuda_hyper_mixers_match_unfused_bitwise() -> Result<()> {
        use super::super::hc_cuda;
        let dev = Device::new_cuda(0)?;
        let hc = 4usize;
        for n in [8usize, 256, 2048, 3000] {
            let t = 3usize;
            let x = Tensor::randn(0f32, 1f32, (t, hc, n), &dev)?;
            let w = Tensor::randn(0f32, 1f32, (hc, n), &dev)?;
            let eps = 1e-5f64;
            // rms_w vs grouped_rms (rows = t * hc).
            let want = grouped_rms(&x, &w, eps)?;
            let got = hc_cuda::rms_w(&x.reshape((t * hc, n))?, &w, hc, eps as f32)?
                .reshape((t, hc, n))?;
            let (gv, wv) = (
                got.flatten_all()?.to_vec1::<f32>()?,
                want.flatten_all()?.to_vec1::<f32>()?,
            );
            let bad: Vec<(usize, f32, f32)> = gv
                .iter()
                .zip(&wv)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .map(|(i, (a, b))| (i, *a, *b))
                .collect();
            assert!(
                bad.is_empty(),
                "rms_w n={n}: {} of {} differ, first {:?}",
                bad.len(),
                gv.len(),
                &bad[..bad.len().min(4)]
            );
            // silu_scale + inject vs both / hc, silu, narrow.
            let low_rank = 6usize;
            let cols = low_rank + hc;
            let both = Tensor::randn(0f32, 1f32, (t, cols), &dev)?;
            let inv = (1.0f64 / hc as f64) as f32;
            let scaled = (&both / hc as f64)?;
            let want_lo = silu(&scaled.narrow(1, 0, low_rank)?.contiguous()?)?;
            let want_inj = scaled.narrow(1, low_rank, hc)?.contiguous()?;
            let got_lo = hc_cuda::silu_scale(&both, low_rank, inv)?;
            let got_inj = hc_cuda::inject(&both, low_rank, hc, inv)?;
            assert_eq!(
                got_lo.flatten_all()?.to_vec1::<f32>()?,
                want_lo.flatten_all()?.to_vec1::<f32>()?,
                "silu_scale n={n}"
            );
            assert_eq!(
                got_inj.flatten_all()?.to_vec1::<f32>()?,
                want_inj.flatten_all()?.to_vec1::<f32>()?,
                "inject n={n}"
            );
            // gate_mean vs (xn * sigmoid(gate)).reshape(b,t,hc,n).mean(2).
            let xn = Tensor::randn(0f32, 1f32, (t, hc, n), &dev)?;
            let gate = Tensor::randn(0f32, 1f32, (t, hc, n), &dev)?;
            let want_m = (&xn * sigmoid(&gate)?)?.mean(1)?;
            let got_m = hc_cuda::gate_mean(&xn, &gate, hc, n)?;
            assert_eq!(
                got_m.flatten_all()?.to_vec1::<f32>()?,
                want_m.flatten_all()?.to_vec1::<f32>()?,
                "gate_mean n={n}"
            );
            // combine vs res + out * (2 * sigmoid(inject)).
            let res = Tensor::randn(0f32, 1f32, (t, hc, n), &dev)?;
            let out = Tensor::randn(0f32, 1f32, (t, n), &dev)?;
            let inject = Tensor::randn(0f32, 1f32, (t, hc), &dev)?;
            let w2 = (sigmoid(&inject)? * 2.0)?;
            let add = out.unsqueeze(1)?.broadcast_mul(&w2.unsqueeze(2)?)?;
            let want_c = (&res + add)?;
            let got_c = hc_cuda::combine(&res, &out, &inject, t, hc, n)?;
            assert_eq!(
                got_c.flatten_all()?.to_vec1::<f32>()?,
                want_c.flatten_all()?.to_vec1::<f32>()?,
                "combine n={n}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod host_row_tests {
    use super::*;

    #[test]
    fn gated_mean_row_matches_the_tensor_path_bitwise() -> Result<()> {
        let dev = Device::Cpu;
        for (hc, n) in [(4usize, 33usize), (3, 64), (1, 8)] {
            let x = Tensor::randn(0f32, 1f32, (1, 1, hc * n), &dev)?;
            let gate = sigmoid(&Tensor::randn(0f32, 1f32, (1, 1, hc * n), &dev)?)?;
            let want = (&x * &gate)?.reshape((1, 1, hc, n))?.mean(2)?;
            let got = gated_mean_row(&x, &gate, hc, n).expect("host f32");
            assert_eq!(got, want.flatten_all()?.to_vec1::<f32>()?, "hc={hc} n={n}");
        }
        Ok(())
    }
}
