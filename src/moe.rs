//! Building blocks shared by the mixture-of-experts loaders.
//!
//! `quantized_qwen` and `quantized_deepseek2` (and, for the parts that
//! apply, `quantized_deepseek4`) grew the same code side by side: the
//! per-layer KV cache and its truncation, the causal mask, the routed
//! expert dispatch with its host/device hop, and the slicing of a stacked
//! `[n_expert, out, in]` expert tensor into per-expert weights.  This module
//! holds the one copy.  What stays in each loader is what genuinely differs:
//! the router (softmax vs sigmoid, group limits, shared experts), the
//! attention (GQA vs MLA), and the weight representation (`qwen3moe` also
//! has zero-copy Metal and paged variants).

use std::borrow::Cow;
use std::io::{Read, Seek};
use std::sync::Arc;

use candle_core::quantized::{gguf_file, GgmlDType, QStorage, QTensor};
use candle_core::{DType, Device, Result, Tensor, D};
use memmap2::Mmap;

use crate::mmap_tensor::MmapPrefetch;
pub mod cache_aware;
pub mod predict;
#[cfg(feature = "cuda")]
mod mlp_cuda;
#[cfg(feature = "cuda")]
mod route_cuda;

/// Fused CUDA `silu(gate) * up` (see [`mlp_cuda::silu_mul`]).
#[cfg(feature = "cuda")]
pub(crate) fn mlp_cuda_silu_mul(gate: &Tensor, up: &Tensor) -> Result<Option<Tensor>> {
    mlp_cuda::silu_mul(gate, up)
}

/// Fused CUDA `out * sigmoid(gate)` (see [`mlp_cuda::mul_sigmoid`]).
#[cfg(feature = "cuda")]
pub(crate) fn mlp_cuda_mul_sigmoid(out: &Tensor, gate: &Tensor) -> Result<Option<Tensor>> {
    mlp_cuda::mul_sigmoid(out, gate)
}

// ─── Tensor naming ───────────────────────────────────────────────────────────

/// Whether a GGUF tensor name belongs to the routed-expert set
/// (`.ffn_gate_exps` / `.ffn_up_exps` / `.ffn_down_exps`).
///
/// These are the only weights touched sparsely: a token routes through a
/// handful of the model's experts per layer, so readahead/prefetch drags in
/// far more than a token will use, and they are the only weights an
/// accelerator may leave in host RAM.  Everything else — embeddings, norms,
/// attention, routers, shared experts, indexer/compressor, output — is dense
/// and touched on every token.
pub fn is_routed_expert(name: &str) -> bool {
    name.contains(".ffn_gate_exps")
        || name.contains(".ffn_down_exps")
        || name.contains(".ffn_up_exps")
}

// ─── Per-session state ───────────────────────────────────────────────────────

#[cfg(any(feature = "cuda", feature = "metal"))]
const CAUSAL_MASK_RING: usize = 64;

#[cfg(any(feature = "cuda", feature = "metal"))]
#[derive(Clone, Copy)]
struct CausalMaskEntry {
    id: candle_core::TensorId,
    seq_len: usize,
    offset: usize,
}

#[cfg(any(feature = "cuda", feature = "metal"))]
static CAUSAL_MASKS: std::sync::Mutex<[Option<CausalMaskEntry>; CAUSAL_MASK_RING]> =
    std::sync::Mutex::new([const { None }; CAUSAL_MASK_RING]);
#[cfg(any(feature = "cuda", feature = "metal"))]
static CAUSAL_MASK_NEXT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[cfg(any(feature = "cuda", feature = "metal"))]
fn register_causal_mask(mask: &Tensor, seq_len: usize, offset: usize) {
    let idx = CAUSAL_MASK_NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        % CAUSAL_MASK_RING;
    if let Ok(mut ring) = CAUSAL_MASKS.lock() {
        ring[idx] = Some(CausalMaskEntry {
            id: mask.id(),
            seq_len,
            offset,
        });
    }
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
#[inline]
fn register_causal_mask(_mask: &Tensor, _seq_len: usize, _offset: usize) {}

/// Returns `true` iff `mask` was constructed by [`causal_mask`] or
/// [`CausalMask::mask`] with the exact `(seq_len, offset)`.
///
/// Never synchronizes the device; custom, sparse, sliding-window, or
/// reshaped masks return `false`.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) fn is_causal_mask(mask: &Tensor, seq_len: usize, offset: usize) -> bool {
    let id = mask.id();
    let Ok(ring) = CAUSAL_MASKS.lock() else {
        return false;
    };
    ring.iter().any(|slot| {
        matches!(
            slot,
            Some(e) if e.id == id && e.seq_len == seq_len && e.offset == offset
        )
    })
}

/// Additive causal mask `[1, 1, seq_len, seq_len + offset]` for `seq_len`
/// new positions appended after `offset` cached ones: `0` where a query may
/// attend, `-inf` where it may not.
pub fn causal_mask(seq_len: usize, offset: usize, device: &Device) -> Result<Tensor> {
    let mask: Vec<f32> = (0..seq_len)
        .flat_map(|i| {
            (0..seq_len + offset).map(move |j| {
                if j > i + offset {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
        })
        .collect();
    let m = Tensor::from_vec(mask, (1, 1, seq_len, seq_len + offset), device)?;
    register_causal_mask(&m, seq_len, offset);
    Ok(m)
}

/// Incremental causal-mask builder for one session's device.
///
/// [`causal_mask`] fills the `[seq, seq + offset]` pattern in a host `Vec`
/// and copies it to the device on every call.  The streamed prefill needs
/// the *same* `(seq, offset)` mask once per layer per chunk, so the host
/// fill loop and the device upload run `n_layers` times per chunk.  This
/// builder keeps the position range as one device `arange` tensor (regrown
/// by doubling as the context grows) and derives each mask with a broadcast
/// compare — the same `0` / `-inf` values, with no per-call host pass and
/// no host→device copy of the matrix.
///
/// Masks are still built per call and dropped after use: caching the
/// materialized `[seq, seq + offset]` tensors would hold Σ chunks
/// O(position) bytes across the whole sweep — quadratic in the prompt
/// length, against the streamed prefill's chunk-bounded memory contract.
///
/// The paths are dispatched by device, per `examples/bench_causal_mask.rs`
/// (40 layers × 8 × 512 chunks, medians with `synchronize` in every timed
/// region): on the CPU the device-op path measured 1100 ms per sweep
/// against the host pattern's 252 ms — ~4.4× slower, since there is no
/// upload to save — so the CPU keeps the host pattern; on Metal the device
/// path measured 244 ms per sweep against the host pattern's 358 ms — the
/// win comes from dropping the per-call host pass and the ~9 MB matrix
/// upload.
pub struct CausalMask {
    device: Device,
    /// `arange(0..n)` as f32, `n` a power of two ≥ every width so far.
    /// Built on first use: the session constructors are infallible.
    positions: Option<Tensor>,
    zero: Option<Tensor>,
    neg_inf: Option<Tensor>,
}

impl CausalMask {
    /// A builder on `device`, grown to fit the masks it is asked for.
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            positions: None,
            zero: None,
            neg_inf: None,
        }
    }

    /// `[1, 1, seq, seq + offset]`, bit-identical to [`causal_mask`].
    pub fn mask(&mut self, seq: usize, offset: usize) -> Result<Tensor> {
        let width = seq.saturating_add(offset);
        // f32 holds integers exactly up to 2^24; beyond that (impossible
        // under the loaders' KV caps) the compare could round — fall back
        // to the host pattern instead of emitting a wrong mask.
        if seq == 0 || width >= (1 << 24) {
            return causal_mask(seq, offset, &self.device);
        }
        // Measured (see the type docs): on the CPU the host pattern beats
        // the device ops ~4.4× — there is no upload to save — so it stays;
        // on accelerators the device path drops the per-call host pass and
        // the matrix upload.
        if self.device.is_cpu() {
            return causal_mask(seq, offset, &self.device);
        }
        self.mask_device_ops(seq, offset, width)
    }

    /// The device-op path behind [`mask`]: the mask derived from the cached
    /// position range by a broadcast compare.  Private to the accelerator
    /// dispatch (and the tests, which check it bit-identical on CPU tensors).
    fn mask_device_ops(&mut self, seq: usize, offset: usize, width: usize) -> Result<Tensor> {
        if self
            .positions
            .as_ref()
            .map(|p| p.dim(0))
            .transpose()? < Some(width)
        {
            let n = width.checked_next_power_of_two().unwrap_or(width);
            self.positions = Some(Tensor::arange(0f32, n as f32, &self.device)?);
        }
        // Blocked ⇔ column − (row + offset) > 0.  Every value here is an
        // integer below 2^24, so each f32 step is exact and the mask is
        // bit-identical to the host pattern.
        let positions = self.positions.as_ref().expect("just grown");
        let zero = match &self.zero {
            Some(z) => z.clone(),
            None => {
                let z = Tensor::new(0f32, &self.device)?;
                self.zero = Some(z.clone());
                z
            }
        };
        let neg_inf = match &self.neg_inf {
            Some(v) => v.clone(),
            None => {
                let v = Tensor::new(f32::NEG_INFINITY, &self.device)?;
                self.neg_inf = Some(v.clone());
                v
            }
        };
        let cols = positions.narrow(0, 0, width)?.unsqueeze(0)?; // [1, width]
        let rows = positions
            .narrow(0, 0, seq)?
            .affine(1.0, offset as f64)?
            .unsqueeze(1)?; // [seq, 1]
        let blocked = cols
            .broadcast_sub(&rows)? // [seq, width]
            .gt(0f32)?;
        let shape = (seq, width);
        let m = blocked
            .where_cond(&neg_inf.broadcast_as(shape)?, &zero.broadcast_as(shape)?)?
            .reshape((1, 1, seq, width))?;
        register_causal_mask(&m, seq, offset);
        Ok(m)
    }
}

// ─── Routing helpers ─────────────────────────────────────────────────────────

/// Indices of the top-`k` values along the last dim (descending), as u32.
pub fn topk_indices(t: &Tensor, k: usize) -> Result<Tensor> {
    t.arg_sort_last_dim(false)?
        .narrow(D::Minus1, 0, k)?
        .contiguous()
}

/// The f32 values of a contiguous CPU tensor, borrowed for `f`; `None` for
/// any other tensor.
pub(crate) fn with_cpu_f32<T>(t: &Tensor, f: impl FnOnce(&[f32]) -> T) -> Option<T> {
    if t.dtype() != DType::F32 || !t.device().is_cpu() || !t.is_contiguous() {
        return None;
    }
    let (storage, layout) = t.storage_and_layout();
    let candle_core::Storage::Cpu(candle_core::CpuStorage::F32(v)) = &*storage else {
        return None;
    };
    let start = layout.start_offset();
    Some(f(&v[start..start + layout.shape().elem_count()]))
}

/// Router logits `x2[n_tokens, h] · gate_t[h, n_expert]`. A decode row on the
/// CPU takes [`crate::simd::vecmat_f32`], which returns the same bits as the
/// plain matmul.
pub fn router_logits(x2: &Tensor, gate_t: &Tensor) -> Result<Tensor> {
    let (rows, h) = x2.dims2()?;
    let (k, n) = gate_t.dims2()?;
    if rows == 1 && h == k {
        let y = with_cpu_f32(x2, |x| with_cpu_f32(gate_t, |g| crate::simd::vecmat_f32(x, g, n)));
        if let Some(Some(Some(y))) = y {
            return Tensor::from_vec(y, (1, n), x2.device());
        }
    }
    x2.matmul(gate_t)
}

/// Numerically stable `log(1 + exp(x))`.
pub fn softplus(x: &Tensor) -> Result<Tensor> {
    let e = x.abs()?.neg()?.exp()?;
    x.maximum(0.0)?.add(&(e + 1.0)?.log()?)
}

/// Top-`k` values along the last dim (descending).
pub fn topk_values(t: &Tensor, k: usize) -> Result<Tensor> {
    let idx = topk_indices(t, k)?;
    t.gather(&idx, D::Minus1)
}

/// How router logits become per-expert scores (llama.cpp
/// `expert_gating_func`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gating {
    /// Softmax over the experts (DeepSeek-V2, the Qwen MoEs).
    Softmax,
    /// Independent sigmoid per expert (DeepSeek-V3, Kimi-K2, the GLM MoEs).
    Sigmoid,
    /// `sqrt(softplus(x))` (DeepSeek-V4).
    SqrtSoftplus,
}

impl Gating {
    /// Parse `expert_gating_func` (1 softmax, 2 sigmoid); `default` when the
    /// key is absent or 0 ("none").
    pub fn from_meta(m: &crate::gguf_meta::Meta<'_>, default: Self) -> Self {
        match m.u32_or("expert_gating_func", 0) {
            1 => Self::Softmax,
            2 => Self::Sigmoid,
            _ => default,
        }
    }

    pub fn scores(self, logits: &Tensor) -> Result<Tensor> {
        match self {
            Self::Softmax => candle_nn::ops::softmax_last_dim(logits),
            Self::Sigmoid => candle_nn::ops::sigmoid(logits),
            Self::SqrtSoftplus => softplus(logits)?.sqrt(),
        }
    }
}

/// Remove the irrelevant common offset before adding a router's selection bias.
/// Call once at load time: a large common offset otherwise rounds distinct
/// scores into ties. Routing weights still use the original unbiased scores.
pub(crate) fn center_selection_bias(bias: &Tensor) -> Result<Tensor> {
    let values = bias.flatten_all()?.to_vec1::<f32>()?;
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        candle_core::bail!("router selection bias must be nonempty and finite");
    }
    let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let center = ((lo as f64 + hi as f64) * 0.5) as f32;
    let centered: Vec<f32> = values.into_iter()
        .map(|v| (v as f64 - center as f64) as f32).collect();
    Tensor::from_vec(centered, bias.shape(), bias.device())
}

/// The routing weights of the experts `idx` picked (`[n_tokens, k]`): their
/// scores, optionally renormalised to sum to one (min-clamped to the f16
/// epsilon, as llama.cpp does, so a degenerate routing never divides by
/// zero) and scaled (`0` / `1`: no scaling).
pub fn routing_weights(scores: &Tensor, idx: &Tensor, norm: bool, scale: f64) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(w) = route_cuda::routing_weights(scores, idx, norm, scale)? {
        return Ok(w);
    }
    let mut weights = scores.gather(idx, D::Minus1)?;
    if norm {
        let denom = crate::precise::sum_keepdim(&weights,D::Minus1)?.clamp(6.103_515_6e-5, f32::INFINITY)?;
        weights = weights.broadcast_div(&denom)?;
    }
    if scale != 0.0 && scale != 1.0 {
        weights = (weights * scale)?;
    }
    Ok(weights)
}

/// Top-`k` routing over per-expert `scores` (`[n_tokens, n_expert]`):
/// experts are *selected* on `select(scores + bias)` — the aux-loss-free
/// balancing bias plus any group limit — and *weighted* by their unbiased
/// scores ([`routing_weights`]).  Returns `(ids, weights)`, both
/// `[n_tokens, k]`.
pub fn route(
    scores: &Tensor,
    bias: Option<&Tensor>,
    k: usize,
    norm: bool,
    scale: f64,
    select: impl FnOnce(Tensor) -> Result<Tensor>,
) -> Result<(Tensor, Tensor)> {
    route_cached(scores, bias, k, norm, scale, select, None)
}

/// [`route`] with opt-in cache-aware rerouting ([`cache_aware`]): when
/// `cache_aware` gives the model's setting and this layer's "is expert `e`
/// in the device expert cache", a near-tied pick that misses the cache may
/// be swapped for a resident expert just below the top-k.  The weights then
/// come from the final picks.  With `None`, identical to [`route`].
pub fn route_cached(
    scores: &Tensor,
    bias: Option<&Tensor>,
    k: usize,
    norm: bool,
    scale: f64,
    select: impl FnOnce(Tensor) -> Result<Tensor>,
    cache_aware: Option<(&cache_aware::CacheAwareRouting, &dyn Fn(u32) -> bool)>,
) -> Result<(Tensor, Tensor)> {
    let selection = match bias {
        Some(b) => scores.broadcast_add(&b.reshape((1, ()))?)?,
        None => scores.clone(),
    };
    let selection = select(selection)?;
    let mut idx = topk_indices(&selection, k)?;
    if let Some((cfg, resident)) = cache_aware {
        if let Some(rerouted) = cache_aware::reroute(cfg, &selection, scores, &idx, resident)? {
            idx = rerouted;
        }
    }
    let weights = routing_weights(scores, &idx, norm, scale)?;
    Ok((idx, weights))
}

// ─── Device expert cache helpers ─────────────────────────────────────────────

/// Per-slot byte estimate for a routed expert in a
/// [`crate::residency::DeviceResidency`] pool (the f32-dense form of a
/// ~400k-element expert).  `QMatMul` hides the raw sizes, so this is a round
/// heuristic; an overestimate only shrinks the reported capacity, never the
/// correctness.
pub const EXPERT_SLOT_BYTES_ESTIMATE: u64 = 400_000 * 4;

/// Whether `qt`'s block bytes can be handed to a device backend as
/// `qt.dtype()`.  False for a format Joshua decodes itself on the CPU
/// (MXFP4, NVFP4, the low-bit and most IQ formats): their borrowed tensors
/// report a placeholder dtype, and a device decoder trusting it reads the
/// bytes as a different format (garbage or NaN).  Such experts stay on the
/// host path.
pub fn device_decodable(qt: &QTensor) -> bool {
    qt.ggml_type() == crate::gguf_ext::ggml_id_from_dtype(qt.dtype())
}

/// Whether `QStorage::from_data` admits `dtype` on the target backend.
/// Metal currently rejects `IQ2_XXS` weights (`vendor/candle-core/src/quantized/mod.rs`).
pub fn device_supports_quantized_dtype(dtype: GgmlDType, is_metal: bool) -> bool {
    !(is_metal && dtype == GgmlDType::Iq2Xxs)
}

/// Whether `qt` can be decoded and uploaded as-is on `device`.
pub fn device_decodable_on(qt: &QTensor, device: &Device) -> bool {
    device_decodable(qt) && device_supports_quantized_dtype(qt.dtype(), device.is_metal())
}

/// Upload a quantized `QMatMul`'s blocks onto `device` (backend-generic via
/// `QStorage::from_data` — CPU, Vulkan, Metal, OpenCL, CUDA).  `None` when
/// the matmul is not a raw `QMatMul::QTensor` or the upload fails; the
/// caller then keeps the host form for that expert (#62).
pub fn upload_qmatmul(q: &candle_core::quantized::QMatMul, device: &Device) -> Option<candle_core::quantized::QMatMul> {
    use candle_core::quantized::QMatMul;
    let QMatMul::QTensor(qt) = q else {
        return None;
    };
    if device.same_device(&qt.device()) {
        return Some(q.clone());
    }
    if !device_decodable_on(qt, device) {
        return None;
    }
    let bytes = qt.data().ok()?;
    let storage = QStorage::from_data(Cow::Borrowed(&bytes), device, qt.dtype()).ok()?;
    let qt = QTensor::new(storage, qt.shape().clone()).ok()?;
    Some(QMatMul::QTensor(Arc::new(qt)))
}

// ─── Routed-expert dispatch ──────────────────────────────────────────────────

/// `x` on `device`: borrowed when it already lives there, a copy otherwise.
///
/// The routed experts may live on a different device from the activations
/// (a host-resident expert pool on an accelerator, see
/// [`crate::placement::ExpertPlacement`]).  The MoE dispatch moves the
/// whole block's input across once and its result back once, so the
/// boundary costs two transfers per layer instead of one per expert matmul.
pub fn on_device<'a>(x: &'a Tensor, device: &Device) -> Result<Cow<'a, Tensor>> {
    if x.device().same_device(device) {
        Ok(Cow::Borrowed(x))
    } else {
        Ok(Cow::Owned(x.to_device(device)?))
    }
}

/// One routed expert: a gate/up/down MLP over `[n, hidden]` rows.
pub trait Expert {
    /// Run the expert over `xs` (`[n, hidden]` → `[n, hidden]`).
    fn forward(&self, xs: &Tensor) -> Result<Tensor>;

    /// The concrete expert, for a [`GroupForward`] that runs several of one
    /// loader's experts together. `None` (the default) keeps the expert out
    /// of any group.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }
}

/// Runs several device experts over one row in a few launches instead of a
/// few per expert: `[1, hidden]` in, `[G, hidden]` out, row `g` bitwise what
/// `experts[g].forward` returns. `Ok(None)` when it cannot (the experts are
/// not all of its kind, the backend has no grouped kernels), and the split
/// dispatch then runs the experts one by one.
pub type GroupForward =
    Arc<dyn Fn(&Tensor, &[&(dyn Expert + Send + Sync)]) -> Result<Option<Tensor>> + Send + Sync>;

/// The device experts of one decode row, grouped when `group` can, otherwise
/// one by one; one output row per expert.
fn forward_device_row(
    x: &Tensor,
    experts: &[Arc<dyn Expert + Send + Sync>],
    group: Option<&GroupForward>,
) -> Result<Vec<Tensor>> {
    if let (Some(group), true) = (group, experts.len() > 1) {
        let refs: Vec<&(dyn Expert + Send + Sync)> = experts.iter().map(|e| e.as_ref()).collect();
        if let Some(rows) = group(x, &refs)? {
            return Ok(vec![rows]);
        }
    }
    experts.iter().map(|e| e.forward(x)).collect()
}

/// Per-expert forward used by the MoE dispatch, with optional residency
/// (device-resident hot experts, #62).
///
/// The resolver receives the expert index and the block activation and runs
/// that expert's *correct form*: the device-resident weights on the expert
/// device when a hit, the host weights otherwise.  `None` (the default) makes
/// the dispatch call `experts[e].forward` exactly as before, so an
/// unprefixed model is byte-for-byte unchanged.
pub type ResidencyForward<'a> = Option<&'a dyn Fn(usize, &Tensor) -> Result<Tensor>>;

/// Router output for one MoE block, drained to the host once.
pub(crate) struct Routing {
    /// Selected expert ids, `[n_tokens * k]`, token-major.
    pub(crate) ids: Vec<u32>,
    /// Matching routing weights.
    pub(crate) weights: Vec<f32>,
}

impl Routing {
    pub(crate) fn read(topk_idx: &Tensor, weights: &Tensor) -> Result<Self> {
        Ok(Self {
            ids: topk_idx.flatten_all()?.to_vec1()?,
            weights: weights.flatten_all()?.to_vec1()?,
        })
    }
}

/// A router id that names no expert must fail loudly with context rather
/// than panic on the slice index below.
pub(crate) fn check_expert_id(
    arch: &str,
    e: usize,
    n_experts: usize,
    token: usize,
    slot: usize,
) -> Result<()> {
    if e >= n_experts {
        candle_core::bail!(
            "{arch}: router selected expert {e} out of {n_experts} (token {token}, slot {slot})"
        );
    }
    Ok(())
}

/// Each expert's routed tokens and their weights, in token order (duplicate
/// routes kept), after validating every id. Indices and weights stay separate
/// so tensors can take ownership directly.
#[allow(clippy::type_complexity)]
fn bucket_routes(
    arch: &str,
    n_experts: usize,
    routing: &Routing,
    n_tokens: usize,
    k: usize,
) -> Result<Vec<(Vec<u32>, Vec<f32>)>> {
    let mut counts = vec![0usize; n_experts];
    for t in 0..n_tokens {
        for slot in 0..k {
            let e = routing.ids[t * k + slot] as usize;
            check_expert_id(arch, e, n_experts, t, slot)?;
            counts[e] += 1;
        }
    }
    let mut per_expert: Vec<(Vec<u32>, Vec<f32>)> = counts
        .into_iter()
        .map(|count| (Vec::with_capacity(count), Vec::with_capacity(count)))
        .collect();
    for t in 0..n_tokens {
        for slot in 0..k {
            let (tokens, weights) = &mut per_expert[routing.ids[t * k + slot] as usize];
            tokens.push(t as u32);
            weights.push(routing.weights[t * k + slot]);
        }
    }
    Ok(per_expert)
}

/// Run a routed MoE block over `n_tokens` rows (prefill).
///
/// `x2` is `[n_tokens, hidden]`, `topk_idx` / `weights` are `[n_tokens, k]`;
/// returns the weighted expert sum `[n_tokens, hidden]` on `x2`'s device
/// plus the routed ids (token-major, `n_tokens * k`) for the caller's
/// hot-expert bookkeeping.  Tokens are bucketed by expert so each expert
/// runs once over its token block.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_prefill<E: Expert>(
    arch: &str,
    experts: &[E],
    expert_device: &Device,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    n_tokens: usize,
    k: usize,
) -> Result<(Tensor, Vec<u32>)> {
    dispatch_prefill_with(arch, experts, expert_device, x2, topk_idx, weights, n_tokens, k, None)
}

/// [`dispatch_prefill`] with an optional residency-aware per-expert forward.
/// When `forward_expert` is `None` this is byte-for-byte [`dispatch_prefill`].
#[allow(clippy::too_many_arguments)]
pub fn dispatch_prefill_with<E: Expert>(
    arch: &str,
    experts: &[E],
    expert_device: &Device,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    n_tokens: usize,
    k: usize,
    forward_expert: ResidencyForward<'_>,
) -> Result<(Tensor, Vec<u32>)> {
    let h = x2.dim(1)?;
    let routing = Routing::read(topk_idx, weights)?;
    let out_device = x2.device().clone();
    let x2 = on_device(x2, expert_device)?;

    let per_expert = bucket_routes(arch, experts.len(), &routing, n_tokens, k)?;

    let default_fwd = |e: usize, x: &Tensor| experts[e].forward(x);
    let fwd = forward_expert.unwrap_or(&default_fwd);
    if expert_device.is_cpu() {
        // index_add copies the entire destination for every active expert.
        // Accumulate only the selected rows into one owned CPU buffer, in
        // the same expert and route order as the tensor path (including
        // duplicate routes). Keep multiplication separate from addition.
        let mut y = vec![0f32; n_tokens * h];
        for (e, (token_idx, w)) in per_expert.into_iter().enumerate() {
            let count = token_idx.len();
            if count == 0 {
                continue;
            }
            let idx = Tensor::new(token_idx.as_slice(), expert_device)?;
            let x_sel = x2.index_select(&idx, 0)?;
            let out = fwd(e, &x_sel)?;
            accumulate_cpu_expert(
                &out, h, token_idx.iter().copied().zip(w.iter().copied()), &mut y
            )?;
        }
        let y = Tensor::from_vec(y, (n_tokens, h), expert_device)?;
        return Ok((on_device(&y, &out_device)?.into_owned(), routing.ids));
    }
    let mut y = Tensor::zeros((n_tokens, h), DType::F32, expert_device)?;
    for (e, (token_idx, w)) in per_expert.into_iter().enumerate() {
        let count = token_idx.len();
        if count == 0 {
            continue;
        }
        let idx = Tensor::from_vec(token_idx, count, expert_device)?;
        let x_sel = x2.index_select(&idx, 0)?; // [count, h]
        let out = fwd(e, &x_sel)?; // [count, h]
        let w = Tensor::from_vec(w, (count, 1), expert_device)?;
        y = y.index_add(&idx, &out.broadcast_mul(&w)?, 0)?;
    }
    let y = on_device(&y, &out_device)?.into_owned();
    Ok((y, routing.ids))
}

/// CPU equivalent of weighted output rows followed by `index_add(0)`.
/// The destination stays owned by the dispatch for the entire expert loop.
/// Keep each multiplication and addition separate, in route order, so
/// duplicate destinations accumulate exactly like candle's tensor path.
pub(crate) fn accumulate_cpu_expert(
    out: &Tensor,
    h: usize,
    routes: impl ExactSizeIterator<Item = (u32, f32)>,
    y: &mut [f32],
) -> Result<()> {
    let count = routes.len();
    if out.dims() != [count, h] {
        candle_core::bail!("CPU expert output {:?}, expected [{count}, {h}]", out.dims());
    }
    let out = out.contiguous()?;
    let (storage, layout) = out.storage_and_layout();
    let cpu = match &*storage {
        candle_core::Storage::Cpu(cpu) => cpu,
        _ => candle_core::bail!("CPU expert returned non-CPU output"),
    };
    let values = cpu.as_slice::<f32>()?;
    let start = layout.start_offset();
    let values = &values[start..start + count * h];
    for ((token, weight), row) in routes.zip(values.chunks_exact(h.max(1))) {
        let start = token as usize * h;
        let dst = y.get_mut(start..start + h)
            .ok_or_else(|| candle_core::Error::Msg(format!("CPU expert token {token} outside output")))?;
        for (dst, &value) in dst.iter_mut().zip(row) {
            let weighted = value * weight;
            *dst += weighted;
        }
    }
    Ok(())
}

/// Run a routed MoE block over one row (decode).
///
/// `x2` is `[1, hidden]`, `topk_idx` / `weights` are `[1, k]`; returns the
/// weighted expert sum `[1, hidden]` on `x2`'s device plus the `k` routed
/// ids.  Deliberately serial: candle's own CPU kernels already fan out
/// through its global rayon pool per op, and an outer parallel loop over
/// experts measurably *regresses* decode (~20 %) through nested-pool
/// contention; the memory streams of `k` experts overlap fine within that
/// pool.
pub fn dispatch_decode<E: Expert>(
    arch: &str,
    experts: &[E],
    expert_device: &Device,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    k: usize,
) -> Result<(Tensor, Vec<u32>)> {
    dispatch_decode_with(arch, experts, expert_device, x2, topk_idx, weights, k, None)
}

/// [`dispatch_decode`] with an optional residency-aware per-expert forward.
///
/// When `forward_expert` is `None`, this is byte-for-byte [`dispatch_decode`].
/// When present, each routed expert runs through it: on a device-resident
/// hit it runs the uploaded weights (moving `xs` to the expert device); on a
/// miss it runs the host form. This is what lets the #62 device-expert cache
/// serve hot experts from a non-CUDA device while the rest stay host.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_decode_with<E: Expert>(
    arch: &str,
    experts: &[E],
    expert_device: &Device,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    k: usize,
    forward_expert: ResidencyForward<'_>,
) -> Result<(Tensor, Vec<u32>)> {
    let default_fwd = |e: usize, x: &Tensor| experts[e].forward(x);
    let fwd = forward_expert.unwrap_or(&default_fwd);
    dispatch_decode_rows(
        arch, experts.len(), x2, topk_idx, weights, k,
        |ids| {
            let x = on_device(x2, expert_device)?;
            let mut outs = Vec::with_capacity(k);
            for &e in ids {
                outs.push(fwd(e as usize, &x)?);
            }
            Ok(outs)
        },
    )
}

/// The row executor receives validated ids and must return one output per
/// slot, in route order (including duplicates). Reduce on the original device.
pub(crate) fn dispatch_decode_rows(
    arch: &str,
    n_experts: usize,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    k: usize,
    rows: impl FnOnce(&[u32]) -> Result<Vec<Tensor>>,
) -> Result<(Tensor, Vec<u32>)> {
    let ids: Vec<u32> = topk_idx.flatten_all()?.to_vec1()?;
    for (s, &e) in ids.iter().enumerate() {
        check_expert_id(arch, e as usize, n_experts, 0, s)?;
    }
    let outs = rows(&ids)?;
    if x2.device().is_cpu()
        && weights.device().is_cpu()
        && weights.dtype() == candle_core::DType::F32
        && weights.is_contiguous()
        && outs.len() == k
        && k > 0
        && outs.iter().all(|t| {
            t.device().is_cpu()
                && t.dtype() == candle_core::DType::F32
                && t.is_contiguous()
        })
    {
        if let Ok((1, h)) = outs[0].dims2() {
            if outs.iter().all(|t| t.dims() == [1, h]) && weights.elem_count() == k {
                let (w_storage, w_layout) = weights.storage_and_layout();
                let candle_core::Storage::Cpu(w_cs) = &*w_storage else {
                    unreachable!("checked weights.device().is_cpu()");
                };
                let ws = &w_cs.as_slice::<f32>()?[w_layout.start_offset()..][..k];
                let mut acc = vec![0f32; h];
                for (slot, t) in outs.iter().enumerate() {
                    let w = ws[slot];
                    let (storage, layout) = t.storage_and_layout();
                    let candle_core::Storage::Cpu(cs) = &*storage else {
                        unreachable!("checked is_cpu");
                    };
                    let src = &cs.as_slice::<f32>()?[layout.start_offset()..][..h];
                    for (dst, &val) in acc.iter_mut().zip(src) {
                        *dst += val * w;
                    }
                }
                let y = Tensor::from_vec(acc, (1, h), x2.device())?;
                return Ok((y, ids));
            }
        }
    }
    let out = Tensor::stack(&outs, 0)?; // [k, 1, h]
    let out = on_device(&out, x2.device())?;
    let w = weights.reshape((k, 1, 1))?; // [k, 1, 1]
    let y = out.broadcast_mul(&w)?.sum(0)?; // [1, h]
    Ok((y, ids))
}

// ─── Split dispatch: a device cache over a host expert pool ─────────────────

/// A bounded device cache in front of a host-resident expert pool.
///
/// `lookup(e)` returns expert `e`'s resident form on `device`, or `None` to
/// run the host expert. The split dispatches below enqueue every resident
/// expert on the device first, run the host experts while the device works,
/// and only then read the device outputs back. Each route's output is the
/// tensor a one-expert-at-a-time loop computes and the reduction order is
/// unchanged, so the overlap does not change the result.
pub struct SplitExperts<'a> {
    /// Device holding the resident experts.
    pub device: &'a Device,
    /// The resident form of an expert, if any. The dispatch holds the handle
    /// until the expert's output has been read back.
    pub lookup: &'a dyn Fn(usize) -> Option<Arc<dyn Expert + Send + Sync>>,
    /// Where the split dispatch's wall time goes, when the caller keeps it.
    pub timing: Option<&'a SplitTiming>,
    /// Run a decode row's device experts, launch and read-back, on this worker
    /// thread so neither holds up the host experts (see [`split_device_thread`]).
    /// Tied to the model's cache lifetime so backend thread-local pools drop on unload.
    pub device_worker: Option<&'a SplitDeviceWorker>,
    /// Runs a decode row's device experts together (see [`GroupForward`]).
    pub group: Option<GroupForward>,
}

/// Cumulative wall time of the split dispatches' phases (diagnostics): how
/// long staging the host rows, enqueueing the device experts, running the
/// host experts and waiting for the device outputs took, and how many routes
/// ran on each side.
#[derive(Default, Debug)]
pub struct SplitTiming {
    decode_steps: std::sync::atomic::AtomicU64,
    prefill_steps: std::sync::atomic::AtomicU64,
    stage_ns: std::sync::atomic::AtomicU64,
    device_launch_ns: std::sync::atomic::AtomicU64,
    host_ns: std::sync::atomic::AtomicU64,
    readback_ns: std::sync::atomic::AtomicU64,
    device_routes: std::sync::atomic::AtomicU64,
    host_routes: std::sync::atomic::AtomicU64,
}

/// A [`SplitTiming`] snapshot, in milliseconds.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct SplitTimingReport {
    pub decode_steps: u64,
    pub prefill_steps: u64,
    pub stage_ms: f64,
    pub device_launch_ms: f64,
    pub host_ms: f64,
    pub readback_ms: f64,
    pub device_routes: u64,
    pub host_routes: u64,
}

impl SplitTiming {
    fn add(counter: &std::sync::atomic::AtomicU64, value: u64) {
        counter.fetch_add(value, std::sync::atomic::Ordering::Relaxed);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &self,
        decode: bool,
        t: [std::time::Instant; 5],
        device_routes: usize,
        host_routes: usize,
    ) {
        let ns = |a: std::time::Instant, b: std::time::Instant| (b - a).as_nanos() as u64;
        Self::add(if decode { &self.decode_steps } else { &self.prefill_steps }, 1);
        Self::add(&self.stage_ns, ns(t[0], t[1]));
        Self::add(&self.device_launch_ns, ns(t[1], t[2]));
        Self::add(&self.host_ns, ns(t[2], t[3]));
        Self::add(&self.readback_ns, ns(t[3], t[4]));
        Self::add(&self.device_routes, device_routes as u64);
        Self::add(&self.host_routes, host_routes as u64);
    }

    pub fn report(&self) -> SplitTimingReport {
        let get = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
        let ms = |c: &std::sync::atomic::AtomicU64| get(c) as f64 / 1e6;
        SplitTimingReport {
            decode_steps: get(&self.decode_steps),
            prefill_steps: get(&self.prefill_steps),
            stage_ms: ms(&self.stage_ns),
            device_launch_ms: ms(&self.device_launch_ns),
            host_ms: ms(&self.host_ns),
            readback_ms: ms(&self.readback_ns),
            device_routes: get(&self.device_routes),
            host_routes: get(&self.host_routes),
        }
    }
}

/// [`dispatch_decode`] over a [`SplitExperts`] cache.
///
/// `host` runs the host experts named by the ids it receives over the row on
/// `expert_device` and returns one output per id, in order (a loader may run
/// them in parallel). Outputs go back into route order before the usual
/// reduction.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_decode_split(
    arch: &str,
    n_experts: usize,
    expert_device: &Device,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    k: usize,
    split: &SplitExperts<'_>,
    host: impl FnOnce(&Tensor, &[u32]) -> Result<Vec<Tensor>>,
) -> Result<(Tensor, Vec<u32>)> {
    dispatch_decode_rows(arch, n_experts, x2, topk_idx, weights, k, |ids| {
        let t0 = std::time::Instant::now();
        let resident: Vec<_> = ids.iter().map(|&e| (split.lookup)(e as usize)).collect();
        let misses: Vec<u32> = ids
            .iter()
            .zip(&resident)
            .filter_map(|(&e, r)| r.is_none().then_some(e))
            .collect();
        // Stage the host row before enqueueing any expert: a device-to-host
        // copy is a blocking read on the queue (OpenCL, SYCL), and after the
        // launches it would wait for the device experts too.
        let x_host = if misses.is_empty() { None } else { Some(on_device(x2, expert_device)?) };
        let t1 = std::time::Instant::now();
        let launch = || -> Result<Vec<Tensor>> {
            if resident.iter().any(Option::is_some) {
                let x = on_device(x2, split.device)?;
                let experts: Vec<_> = resident.iter().flatten().cloned().collect();
                forward_device_row(&x, &experts, split.group.as_ref())
            } else {
                Ok(Vec::new())
            }
        };
        let run_host = |host: Box<dyn FnOnce(&Tensor, &[u32]) -> Result<Vec<Tensor>> + '_>| {
            match &x_host {
                Some(x) => host(x.as_ref(), &misses),
                None => Ok(Vec::new()),
            }
        };
        let (device_outs, host_outs, t2, t3) = if let (Some(worker), true, true) = (
            split.device_worker,
            !misses.is_empty(),
            resident.iter().any(Option::is_some),
        ) {
            // Enqueue and read back the device experts on the model's worker
            // thread, so neither a blocking launch nor read-back holds up the
            // host experts, and dropping the cache joins the thread to release
            // backend thread-local kernel pools on unload.
            let device_experts: Vec<Arc<dyn Expert + Send + Sync>> =
                resident.iter().flatten().cloned().collect();
            let x_in = x2.clone();
            let dev = split.device.clone();
            let host_dev = expert_device.clone();
            let group = split.group.clone();
            let rx = worker.submit(move || -> Result<Vec<Tensor>> {
                let x = on_device(&x_in, &dev)?;
                let outs = forward_device_row(&x, &device_experts, group.as_ref())?;
                read_back(&outs, &host_dev)
            });
            let host_res = run_host(Box::new(host));
            let device_res = match rx.and_then(|r| r.recv().ok()) {
                Some(res) => res,
                None => Err(candle_core::Error::Msg(format!(
                    "{arch}: device expert worker did not run"
                ))),
            };
            let t = std::time::Instant::now();
            (device_res?, host_res?, t1, t)
        } else {
            // Device part first: its launches are asynchronous, so the host
            // experts below run while the device works.
            let device_outs = launch()?;
            let t2 = std::time::Instant::now();
            let host_outs = run_host(Box::new(host))?;
            let t3 = std::time::Instant::now();
            (read_back(&device_outs, expert_device)?, host_outs, t2, t3)
        };
        if host_outs.len() != misses.len() {
            candle_core::bail!(
                "{arch}: {} host expert outputs for {} routes",
                host_outs.len(),
                misses.len()
            );
        }
        if let Some(timing) = split.timing {
            let t4 = std::time::Instant::now();
            timing.record(true, [t0, t1, t2, t3, t4], device_outs.len(), misses.len());
        }
        let (mut device_outs, mut host_outs) = (device_outs.into_iter(), host_outs.into_iter());
        resident
            .into_iter()
            .map(|r| {
                if r.is_some() { device_outs.next() } else { host_outs.next() }
                    .ok_or_else(|| candle_core::Error::Msg(format!("{arch}: missing expert output")))
            })
            .collect()
    })
}

/// Single dedicated worker thread that runs a model's split-decode device
/// experts when [`SplitExperts::device_worker`] is set.
///
/// Scoped to the model cache rather than process-wide so dropping the cache
/// synchronously joins the thread and releases backend thread-local caches
/// (such as OpenCL's `KERNEL_POOL`) on model unload, while avoiding a thread
/// spawn/exit per MoE layer.
pub struct SplitDeviceWorker {
    tx: std::sync::Mutex<Option<std::sync::mpsc::Sender<Box<dyn FnOnce() + Send>>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl SplitDeviceWorker {
    pub fn spawn() -> std::io::Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let handle = std::thread::Builder::new()
            .name("joshua-split-device".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                }
            })?;
        Ok(Self {
            tx: std::sync::Mutex::new(Some(tx)),
            handle: Some(handle),
        })
    }

    fn submit<T: Send + 'static>(
        &self,
        job: impl FnOnce() -> T + Send + 'static,
    ) -> Option<std::sync::mpsc::Receiver<T>> {
        let (res_tx, res_rx) = std::sync::mpsc::channel();
        let tx = self.tx.lock().unwrap_or_else(|p| p.into_inner()).clone()?;
        tx.send(Box::new(move || {
            let _ = res_tx.send(job());
        }))
        .ok()?;
        Some(res_rx)
    }
}

impl Drop for SplitDeviceWorker {
    fn drop(&mut self) {
        self.tx.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// `JOSHUA_SPLIT_DEVICE_THREAD=1`: run a split decode's device experts on a
/// worker thread owned by the model cache (see [`SplitExperts::device_worker`]).
pub fn split_device_thread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("JOSHUA_SPLIT_DEVICE_THREAD").is_ok_and(|v| v == "1"))
}

/// Whether a prompt pass also runs its cached experts on the device.
/// Off by default: a prompt routes through nearly every expert, which churns
/// the cache with experts the decode that follows does not want, and on a B50
/// next to a 9950X the round trips cost more than the device saves (Qwen4-35B
/// Q4_K_M, 4 GiB cache: prefill 28 -> 45 tok/s and decode hit rate 75% -> 82%
/// with the prompt kept on the host). `JOSHUA_SPLIT_PREFILL=device` restores
/// it, for a fast device beside a slow CPU.
pub fn split_prefill_on_device() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("JOSHUA_SPLIT_PREFILL").is_ok_and(|v| v == "device"))
}

/// Whether a batch of `n_tokens` rows is prompt work rather than a decode
/// step: any pass inside a [`PromptScope`] (whatever its size), and any
/// multi-row pass that is not a speculative verification block.
pub fn prompt_pass(n_tokens: usize, verify: bool) -> bool {
    PROMPT.with(|c| c.get()) || (n_tokens > 1 && !verify)
}

/// [`dispatch_decode_split`] across two exclusive VRAM expert caches (Tier-1
/// and Tier-2 overflow) plus host CPU misses. Both GPUs run asynchronously
/// while the CPU runs any remaining misses; outputs are read back once per GPU
/// and reassembled in exact route order.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_decode_two_tier(
    arch: &str,
    n_experts: usize,
    expert_device: &Device,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    k: usize,
    tier1: &SplitExperts<'_>,
    tier2: &SplitExperts<'_>,
    host: impl FnOnce(&Tensor, &[u32]) -> Result<Vec<Tensor>>,
) -> Result<(Tensor, Vec<u32>)> {
    dispatch_decode_rows(arch, n_experts, x2, topk_idx, weights, k, |ids| {
        let t0 = std::time::Instant::now();
        let mut choice: Vec<Option<(bool, Arc<dyn Expert + Send + Sync>)>> =
            Vec::with_capacity(ids.len());
        let mut misses = Vec::with_capacity(ids.len());
        for &e in ids {
            if let Some(hit) = (tier1.lookup)(e as usize) {
                choice.push(Some((true, hit)));
            } else if let Some(hit) = (tier2.lookup)(e as usize) {
                choice.push(Some((false, hit)));
            } else {
                choice.push(None);
                misses.push(e);
            }
        }
        let x_host = if misses.is_empty() {
            None
        } else {
            Some(on_device(x2, expert_device)?)
        };
        let t1 = std::time::Instant::now();

        let mut t1_outs = Vec::new();
        let t1_has = choice.iter().any(|c| matches!(c, Some((true, _))));
        if t1_has {
            let x = on_device(x2, tier1.device)?;
            let experts: Vec<_> = choice
                .iter()
                .filter_map(|c| match c {
                    Some((true, r)) => Some(r.clone()),
                    _ => None,
                })
                .collect();
            t1_outs = forward_device_row(&x, &experts, tier1.group.as_ref())?;
        }
        let mut t2_outs = Vec::new();
        let t2_has = choice.iter().any(|c| matches!(c, Some((false, _))));
        let t2_launch_start = std::time::Instant::now();
        if t2_has {
            let x = on_device(x2, tier2.device)?;
            let experts: Vec<_> = choice
                .iter()
                .filter_map(|c| match c {
                    Some((false, r)) => Some(r.clone()),
                    _ => None,
                })
                .collect();
            t2_outs = forward_device_row(&x, &experts, tier2.group.as_ref())?;
        }
        let t2 = std::time::Instant::now();

        let host_outs = match &x_host {
            Some(x) => host(x.as_ref(), &misses)?,
            None => Vec::new(),
        };
        let t3 = std::time::Instant::now();
        if host_outs.len() != misses.len() {
            candle_core::bail!(
                "{arch}: {} host expert outputs for {} routes",
                host_outs.len(),
                misses.len()
            );
        }
        let t1_host = read_back(&t1_outs, expert_device)?;
        let t1_readback_end = std::time::Instant::now();
        let t2_host = read_back(&t2_outs, expert_device)?;
        let t4 = std::time::Instant::now();

        if let Some(timing) = tier1.timing {
            timing.record(true, [t0, t1, t2_launch_start, t3, t1_readback_end], t1_host.len(), misses.len());
        }
        if let Some(timing) = tier2.timing {
            timing.record(
                true,
                [t0, t2_launch_start, t2, t1_readback_end, t4],
                t2_host.len(),
                misses.len(),
            );
        }
        let (mut t1_it, mut t2_it, mut h_it) = (
            t1_host.into_iter(),
            t2_host.into_iter(),
            host_outs.into_iter(),
        );
        choice
            .into_iter()
            .map(|c| match c {
                Some((true, _)) => t1_it.next(),
                Some((false, _)) => t2_it.next(),
                None => h_it.next(),
            }
            .ok_or_else(|| candle_core::Error::Msg(format!("{arch}: missing expert output"))))
            .collect()
    })
}

/// Bring a decode row's device outputs to `device` with one transfer (it
/// waits for the launches that produce them) and split them into one row per
/// expert (a grouped output holds several).
fn read_back(outs: &[Tensor], device: &Device) -> Result<Vec<Tensor>> {
    match outs {
        [] => Ok(Vec::new()),
        [one] => {
            let rows = on_device(one, device)?;
            let n = rows.dim(0)?;
            if n == 1 {
                return Ok(vec![rows.into_owned()]);
            }
            (0..n).map(|i| rows.narrow(0, i, 1)).collect()
        }
        many => {
            let rows = Tensor::cat(many, 0)?;
            let rows = on_device(&rows, device)?;
            (0..rows.dim(0)?).map(|i| rows.narrow(0, i, 1)).collect()
        }
    }
}

/// [`dispatch_prefill`] over a [`SplitExperts`] cache, for a host expert pool
/// (`expert_device` is the CPU).
///
/// The host rows are staged first (a device-to-host copy blocks on the
/// queue), then every resident expert's token block is launched on the
/// device and the host experts run while it works. Only then are the device
/// outputs read back, and every output is accumulated in expert order, so
/// the sum is the same as the sequential dispatch's. The host outputs are
/// held until then: at most one prefill chunk's routed rows.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_prefill_split<E: Expert>(
    arch: &str,
    experts: &[E],
    expert_device: &Device,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    n_tokens: usize,
    k: usize,
    split: &SplitExperts<'_>,
) -> Result<(Tensor, Vec<u32>)> {
    if !expert_device.is_cpu() {
        candle_core::bail!("{arch}: split prefill needs a host expert pool");
    }
    let h = x2.dim(1)?;
    let routing = Routing::read(topk_idx, weights)?;
    let out_device = x2.device().clone();
    let per_expert = bucket_routes(arch, experts.len(), &routing, n_tokens, k)?;
    let t0 = std::time::Instant::now();
    let x_host = on_device(x2, expert_device)?;
    let t1 = std::time::Instant::now();

    // Device part next, so the host experts below overlap it.
    let mut pending: Vec<Option<(Arc<dyn Expert + Send + Sync>, Tensor)>> = Vec::with_capacity(experts.len());
    let mut x_dev: Option<Cow<'_, Tensor>> = None;
    for (e, (tokens, _)) in per_expert.iter().enumerate() {
        let resident = if tokens.is_empty() { None } else { (split.lookup)(e) };
        pending.push(match resident {
            Some(r) => {
                let x = match &x_dev {
                    Some(x) => x,
                    None => x_dev.insert(on_device(x2, split.device)?),
                };
                let idx = Tensor::new(tokens.as_slice(), split.device)?;
                let out = r.forward(&x.index_select(&idx, 0)?)?;
                Some((r, out))
            }
            None => None,
        });
    }

    let t2 = std::time::Instant::now();
    let mut host_outs: Vec<Option<Tensor>> = Vec::with_capacity(experts.len());
    for (e, ((tokens, _), pending)) in per_expert.iter().zip(&pending).enumerate() {
        host_outs.push(if tokens.is_empty() || pending.is_some() {
            None
        } else {
            let idx = Tensor::new(tokens.as_slice(), expert_device)?;
            Some(experts[e].forward(&x_host.index_select(&idx, 0)?)?)
        });
    }
    let t3 = std::time::Instant::now();
    let device_experts = pending.iter().filter(|p| p.is_some()).count();
    let host_experts = host_outs.iter().filter(|o| o.is_some()).count();
    let mut y = vec![0f32; n_tokens * h];
    for (((tokens, w), pending), host_out) in per_expert.into_iter().zip(pending).zip(host_outs) {
        if tokens.is_empty() {
            continue;
        }
        let out = match (pending, host_out) {
            (Some((_resident, out)), _) => out.to_device(expert_device)?,
            (None, Some(out)) => out,
            (None, None) => candle_core::bail!("{arch}: missing expert output"),
        };
        accumulate_cpu_expert(&out, h, tokens.iter().copied().zip(w.iter().copied()), &mut y)?;
    }
    if let Some(timing) = split.timing {
        // The read-back phase here includes the expert-order accumulation.
        let t4 = std::time::Instant::now();
        timing.record(false, [t0, t1, t2, t3, t4], device_experts, host_experts);
    }
    let y = Tensor::from_vec(y, (n_tokens, h), expert_device)?;
    Ok((on_device(&y, &out_device)?.into_owned(), routing.ids))
}

thread_local! {
    /// Whether this thread is ingesting or scoring a prompt (see
    /// [`PromptScope`]).
    static PROMPT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the forward passes run while it lives as **prompt passes** (prefill
/// or prompt scoring).  The batch shape alone cannot tell: a prompt's last
/// chunk may hold one token, like a decode step, and scoring asks for every
/// position's logits, like a verification block.
///
/// A thread-local for the same reason as [`CachedDraftScope`]; scopes nest.
#[must_use = "the scope ends when the guard drops"]
pub struct PromptScope {
    prev: bool,
}

impl PromptScope {
    /// Start a prompt scope on this thread.
    pub fn enter() -> Self {
        Self {
            prev: PROMPT.with(|c| c.replace(true)),
        }
    }
}

impl Drop for PromptScope {
    fn drop(&mut self) {
        PROMPT.with(|c| c.set(self.prev));
    }
}

// ─── Cached-experts drafting ─────────────────────────────────────────────────

thread_local! {
    /// Whether this thread is running a cached-experts draft pass (see
    /// [`CachedDraftScope`]).
    static CACHED_DRAFT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the forward passes run while it lives as **cached-experts draft
/// passes**: every routed MoE block that honours it runs only the experts it
/// already holds in fast memory and drops the rest (see
/// [`dispatch_cached_decode`]).  The draft tokens such a pass proposes are
/// verified by the full model, so this changes speed, never output.
///
/// A thread-local rather than a parameter so the flag reaches the MoE blocks
/// without threading a new argument through every loader's layer stack; a
/// session's forward pass runs its MoE dispatch on the calling thread.
/// Scopes nest: dropping one restores the previous value.
#[must_use = "the scope ends when the guard drops"]
pub struct CachedDraftScope {
    prev: bool,
}

impl CachedDraftScope {
    /// Start a cached-experts draft scope on this thread.
    pub fn enter() -> Self {
        Self {
            prev: CACHED_DRAFT.with(|c| c.replace(true)),
        }
    }
}

impl Drop for CachedDraftScope {
    fn drop(&mut self) {
        CACHED_DRAFT.with(|c| c.set(self.prev));
    }
}

/// Whether the current forward pass is a cached-experts draft pass.
pub fn cached_draft() -> bool {
    CACHED_DRAFT.with(|c| c.get())
}

/// Whether an expert whose host weights are `handles` counts as cached for a
/// draft pass on a model with no device expert cache: every page of it is in
/// RAM now, so running it costs compute but no disk read.  An expert with no
/// probe-able mapping (read into owned memory, or a platform without
/// `mincore`) is in RAM by construction.
pub fn host_expert_cached(handles: Option<&crate::residency::ExpertHandles>) -> bool {
    match handles.and_then(|h| h.resident_pages()) {
        Some((resident, total)) => resident == total,
        None => true,
    }
}

/// Whether an expert is *confirmed* to be in host RAM without a disk fault:
/// `true` when `handles` is `None` (owned RAM weights, not mmap-backed) or
/// when `mincore` reports every mapped page resident; `false` when the expert
/// is mmap-backed and residency cannot be probed (e.g. non-Linux) or any page
/// is non-resident. Used by `after-ram` overflow routing so unknown residency
/// never bypasses a warm secondary GPU copy.
pub fn host_expert_confirmed_resident(
    handles: Option<&crate::residency::ExpertHandles>,
) -> bool {
    match handles {
        None => true,
        Some(h) => matches!(h.resident_pages(), Some((resident, total)) if resident == total),
    }
}

/// Test hook: while set, a cached-experts draft pass treats **no** expert as
/// cached, so its drafts come from the shared experts and residual alone and
/// the verification pass rejects most of them — the rollback path a real
/// partial cache exercises.  Never set outside tests.
#[doc(hidden)]
pub static CACHED_DRAFT_DROP_ALL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Keep the routes of one decode row whose expert is `cached`, rescaled so
/// their weights still sum to what the whole row's did.  Returns the kept
/// `(expert, weight)` pairs in route order; empty when none is cached.
pub fn cached_routes(ids: &[u32], weights: &[f32], cached: impl Fn(usize) -> bool) -> Vec<(u32, f32)> {
    let total: f32 = weights.iter().sum();
    let drop_all = CACHED_DRAFT_DROP_ALL.load(std::sync::atomic::Ordering::Relaxed);
    let cached = |e: usize| !drop_all && cached(e);
    let kept: Vec<(u32, f32)> = ids
        .iter()
        .zip(weights)
        .filter(|(&e, _)| cached(e as usize))
        .map(|(&e, &w)| (e, w))
        .collect();
    let kept_sum: f32 = kept.iter().map(|(_, w)| w).sum();
    if kept.is_empty() || !(kept_sum.is_finite() && kept_sum > 0.0) || !total.is_finite() {
        return kept;
    }
    let scale = total / kept_sum;
    kept.into_iter().map(|(e, w)| (e, w * scale)).collect()
}

/// The routed MoE block of one decode row in a cached-experts draft pass:
/// only the routes [`cached_routes`] keeps run (through `fwd`, which runs the
/// expert's fast form), and the block's output is their rescaled weighted sum
/// — zeros when none of the row's experts is cached, leaving the shared
/// expert (if any) and the residual to carry the step.  Returns the output on
/// `x2`'s device plus the ids that ran.
pub fn dispatch_cached_decode(
    arch: &str,
    n_experts: usize,
    x2: &Tensor,
    topk_idx: &Tensor,
    weights: &Tensor,
    cached: impl Fn(usize) -> bool,
    fwd: impl Fn(usize, &Tensor) -> Result<Tensor>,
) -> Result<(Tensor, Vec<u32>)> {
    let ids: Vec<u32> = topk_idx.flatten_all()?.to_vec1()?;
    let w: Vec<f32> = weights.flatten_all()?.to_dtype(DType::F32)?.to_vec1()?;
    for (s, &e) in ids.iter().enumerate() {
        check_expert_id(arch, e as usize, n_experts, 0, s)?;
    }
    let kept = cached_routes(&ids, &w, cached);
    let h = x2.dim(1)?;
    let mut y: Option<Tensor> = None;
    for &(e, wt) in &kept {
        let out = fwd(e as usize, x2)?;
        let out = on_device(&out, x2.device())?.affine(wt as f64, 0.0)?;
        y = Some(match y {
            Some(acc) => (acc + out)?,
            None => out,
        });
    }
    let y = match y {
        Some(y) => y,
        None => Tensor::zeros((1, h), x2.dtype(), x2.device())?,
    };
    Ok((y, kept.into_iter().map(|(e, _)| e).collect()))
}

// ─── Stacked expert tensors ──────────────────────────────────────────────────

/// One expert borrowed in place from the model mapping: the quantized
/// tensor and, when the dtype has a prefetch implementation, a handle that
/// can `MADV_WILLNEED` its byte range ahead of a matmul.
pub struct BorrowedExpert {
    pub tensor: QTensor,
    pub prefetch: Option<Arc<dyn MmapPrefetch>>,
}

/// Slice a stacked routed-expert tensor in a format candle cannot name
/// ([`crate::raw_block::RawBlock`]: IQ2_XXS, MXFP4, …; `[n_expert, out,
/// in]`) into per-expert weights whose blocks stay in the mapping and are
/// decoded at matmul time.  Without a mapping (tests) the tensor is decoded
/// to f32 once; on an accelerator expert device that would materialise the
/// whole pool, so it is refused.
#[allow(clippy::too_many_arguments)]
pub fn split_raw_experts<B: crate::raw_block::RawBlock, R: Read + Seek>(
    arch: &str,
    raw: &crate::gguf_ext::GgufHeader,
    reader: &mut R,
    mmap: Option<&Arc<Mmap>>,
    expert_device: &Device,
    name: &str,
    info: &crate::gguf_ext::RawTensorInfo,
    n_expert: usize,
) -> Result<Vec<BorrowedExpert>> {
    let dims = info.dims.clone();
    if dims.len() != 3 || dims[0] != n_expert {
        candle_core::bail!("{arch}: expected expert tensor `{name}` shaped [n_expert, out, in], got {dims:?}");
    }
    let (out, inn) = (dims[1], dims[2]);
    let per_elems = out * inn;
    let Some(per_bytes) = crate::raw_block::size_bytes::<B>(per_elems) else {
        candle_core::bail!(
            "{arch}: {} expert `{name}` rows {out}x{inn} are not a multiple of {}",
            B::NAME,
            B::QK
        );
    };

    // Zero-copy: one borrowed QTensor per expert, pointing into the mapping.
    // A borrow is `QStorage::Cpu` by construction, so it is only taken when
    // the experts' home device is the CPU — which it is for every mapped
    // model, including one whose dense set runs on an accelerator; it is
    // also the source a device expert cache uploads an active expert from.
    if let Some(mmap) = mmap.filter(|_| expert_device.is_cpu()) {
        let base = raw.tensor_data_offset.saturating_add(info.offset) as usize;
        let mut experts = Vec::with_capacity(n_expert);
        for e in 0..n_expert {
            let at = base + e * per_bytes;
            match crate::mmap_tensor::borrowed_range_raw::<B>(mmap, at, (out, inn).into())? {
                Some(tensor) => experts.push(BorrowedExpert {
                    tensor,
                    prefetch: crate::mmap_tensor::prefetch_handle_raw::<B>(mmap, at, per_elems / B::QK),
                }),
                None => {
                    experts.clear();
                    break;
                }
            }
        }
        if experts.len() == n_expert {
            return Ok(experts);
        }
        tracing::warn!("{arch}: could not borrow `{name}` from the mapping, decoding to f32");
    }

    // The fallback below materializes the whole stacked tensor as f32 — an
    // order-of-magnitude blow-up for real model footprints — and accelerator
    // devices cannot borrow the blocks (they are CPU storage).  Refuse
    // loudly rather than OOM.
    if !expert_device.is_cpu() {
        candle_core::bail!("{arch}: {} expert tensor `{name}` is only supported on the CPU device", B::NAME);
    }
    let all = crate::raw_block::decode_bytes::<B>(&raw.read_tensor_bytes(reader, name)?, info.elem_count())?;
    (0..n_expert)
        .map(|e| {
            let t = Tensor::from_vec(all[e * per_elems..(e + 1) * per_elems].to_vec(), (out, inn), expert_device)?;
            Ok(BorrowedExpert { tensor: QTensor::quantize(&t, GgmlDType::F32)?, prefetch: None })
        })
        .collect()
}

/// A stacked routed-expert tensor `[n_expert, out, in]` as the GGUF header
/// describes it, with the three ways of turning it into per-expert weights:
/// borrow each expert from the mapping ([`ExpertTensor::borrow_host`]),
/// upload each expert straight from the mapping
/// ([`ExpertTensor::upload_from_mmap`]), or read the whole tensor once and
/// split it on the host ([`ExpertTensor::read_and_split`]).
pub struct ExpertTensor {
    name: String,
    dtype: GgmlDType,
    n_expert: usize,
    out: usize,
    inn: usize,
    /// Absolute byte offset of the tensor's data in the file / mapping.
    base: usize,
}

impl ExpertTensor {
    /// Load only one complete projection, retaining packed blocks. A supplied
    /// mapping is borrowed when supported; otherwise read just this expert.
    pub fn read_expert<R: Read + Seek>(
        &self,
        reader: &mut R,
        expert: usize,
        mmap: Option<&Arc<Mmap>>,
    ) -> Result<QTensor> {
        if expert >= self.n_expert {
            candle_core::bail!("expert {expert} outside {}", self.n_expert);
        }
        let offset = self.expert_offset(expert)
            .ok_or_else(|| candle_core::Error::Msg("unsliceable expert projection".into()))?;
        let bytes = self.bytes_per_expert()
            .ok_or_else(|| candle_core::Error::Msg("expert size overflow".into()))?;
        if let Some(mmap) = mmap {
            if let Some(tensor) = crate::mmap_tensor::borrowed_range(
                mmap, self.dtype, offset, self.expert_shape().into(),
            )? {
                return Ok(tensor);
            }
        }
        reader.seek(std::io::SeekFrom::Start(offset as u64))?;
        let mut data = vec![0; bytes];
        reader.read_exact(&mut data)?;
        self.expert_from_bytes(&data, &Device::Cpu)
    }

    /// Describe tensor `name`, which must be `[n_expert, out, in]`.
    pub fn lookup(
        ct: &gguf_file::Content,
        arch: &str,
        name: &str,
        n_expert: usize,
    ) -> Result<Self> {
        let Some(info) = ct.tensor_infos.get(name) else {
            candle_core::bail!("{arch}: missing tensor `{name}`");
        };
        let dims = info.shape.dims();
        if dims.len() != 3 || dims[0] != n_expert {
            candle_core::bail!(
                "{arch}: expected expert tensor `{name}` shaped [n_expert, out, in], got {dims:?}"
            );
        }
        Ok(Self {
            name: name.to_string(),
            dtype: info.ggml_dtype,
            n_expert,
            out: dims[1],
            inn: dims[2],
            base: ct.tensor_data_offset.saturating_add(info.offset) as usize,
        })
    }

    /// The tensor's name in the header.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Quantized dtype of the blocks.
    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    /// Number of experts stacked in the tensor.
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// One expert's `[out, in]` shape.
    pub fn expert_shape(&self) -> (usize, usize) {
        (self.out, self.inn)
    }

    /// Elements per expert.
    pub fn per_elems(&self) -> usize {
        self.out * self.inn
    }

    /// Absolute byte offset of the tensor's data.
    pub fn base(&self) -> usize {
        self.base
    }

    /// Blocks per expert, when an expert is a whole number of blocks
    /// (a `None` means the tensor cannot be sliced per expert at all).
    pub fn blocks_per_expert(&self) -> Option<usize> {
        let block_size = self.dtype.block_size();
        (block_size > 0 && self.per_elems().is_multiple_of(block_size))
            .then(|| self.per_elems() / block_size)
    }

    /// Bytes per expert, when an expert is a whole number of blocks.
    pub fn bytes_per_expert(&self) -> Option<usize> {
        self.blocks_per_expert()
            .and_then(|blocks| blocks.checked_mul(self.dtype.type_size()))
    }

    /// Absolute byte offset of expert `e`, when the tensor slices per expert.
    pub fn expert_offset(&self, e: usize) -> Option<usize> {
        self.bytes_per_expert()
            .and_then(|per| per.checked_mul(e))
            .and_then(|off| self.base.checked_add(off))
    }

    /// Point each expert straight at its own slice of `mmap`.
    ///
    /// Building all of them reads nothing — an expert is a pointer and a
    /// length — so a layer with hundreds of experts costs almost no memory
    /// until tokens actually route to them, at which point the kernel faults
    /// in just those pages and can evict them again later.  Borrowed storage
    /// is always CPU-resident; on an accelerator this is the
    /// `ExpertPlacement::Host` layout.  Returns `None` when any expert
    /// cannot be borrowed (misalignment, truncated file, a dtype without a
    /// borrow implementation): the whole layer then takes a copying path
    /// rather than mixing the two.
    pub fn borrow_host(&self, mmap: &Arc<Mmap>) -> Result<Option<Vec<BorrowedExpert>>> {
        let Some(blocks) = self.blocks_per_expert() else {
            return Ok(None);
        };
        let mut borrowed = Vec::with_capacity(self.n_expert);
        for e in 0..self.n_expert {
            let Some(offset) = self.expert_offset(e) else {
                return Ok(None);
            };
            match crate::mmap_tensor::borrowed_range(
                mmap,
                self.dtype,
                offset,
                self.expert_shape().into(),
            )? {
                Some(tensor) => borrowed.push(BorrowedExpert {
                    tensor,
                    prefetch: crate::mmap_tensor::prefetch_handle(mmap, self.dtype, offset, blocks),
                }),
                None => return Ok(None),
            }
        }
        Ok(Some(borrowed))
    }

    /// Upload each expert to `device` straight from its bytes in `mmap`.
    ///
    /// Each expert is one copy from the page cache: no host `Vec` of the
    /// whole tensor, no transient whole-tensor device buffer, no download
    /// and re-upload per expert.  Returns `None` when the tensor cannot be
    /// sliced per expert (see [`crate::mmap_tensor::expert_slices`]).
    pub fn upload_from_mmap(&self, mmap: &Mmap, device: &Device) -> Result<Option<Vec<QTensor>>> {
        let Some(slices) = crate::mmap_tensor::expert_slices(
            mmap,
            self.dtype,
            self.base,
            self.n_expert,
            self.per_elems(),
        ) else {
            return Ok(None);
        };
        slices
            .into_iter()
            .map(|slice| self.expert_from_bytes(slice, device))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    /// Read the stacked tensor once onto the host (streamed load, or a
    /// tensor that cannot be sliced from the mapping) and copy per-expert
    /// slices to `device`.  The host copy is the only staging buffer.
    pub fn read_and_split<R: Read + Seek>(
        &self,
        ct: &gguf_file::Content,
        reader: &mut R,
        arch: &str,
        device: &Device,
    ) -> Result<Vec<QTensor>> {
        let qt = ct.tensor(reader, &self.name, &Device::Cpu)?;
        let bytes = qt.data()?;
        if bytes.len() % self.n_expert != 0 {
            candle_core::bail!(
                "{arch}: expert tensor `{}` byte length {} not divisible by n_expert {}",
                self.name,
                bytes.len(),
                self.n_expert
            );
        }
        let per = bytes.len() / self.n_expert;
        bytes
            .chunks_exact(per)
            .map(|slice| self.expert_from_bytes(slice, device))
            .collect()
    }

    fn expert_from_bytes(&self, bytes: &[u8], device: &Device) -> Result<QTensor> {
        let storage = QStorage::from_data(Cow::Borrowed(bytes), device, self.dtype)?;
        QTensor::new(storage, self.expert_shape())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::QMatMul;
    use candle_core::Module;

    /// A format candle cannot name reports a placeholder dtype; the device
    /// expert caches must see through it (a MXFP4 expert uploaded as its
    /// placeholder Q2_K decoded to garbage on the GPU) while still taking
    /// candle formats and IQ2_XXS, whose reported dtype is real.
    #[test]
    fn device_decodable_rejects_placeholder_dtypes() -> Result<()> {
        use crate::mmap_tensor::owned_qtensor_raw;
        let shape = (2, 256);
        let mxfp4 = owned_qtensor_raw::<crate::mxfp4::BlockMxfp4>(&vec![0u8; 2 * 8 * 17], shape.into())?;
        assert_eq!(mxfp4.dtype(), GgmlDType::Q2K, "MXFP4 reports a placeholder dtype");
        assert_eq!(mxfp4.ggml_type(), crate::mxfp4::GGML_TYPE_MXFP4);
        assert!(!device_decodable(&mxfp4));
        assert!(upload_qmatmul(&QMatMul::from_qtensor(mxfp4)?, &Device::Cpu).is_some(),
            "the CPU shares the host tensor, whatever its format");

        let iq2 = owned_qtensor_raw::<crate::iq2xxs::BlockIq2Xxs>(&vec![0u8; 2 * 66], shape.into())?;
        assert_eq!(iq2.dtype(), GgmlDType::Iq2Xxs);
        assert!(device_decodable(&iq2));
        assert!(device_supports_quantized_dtype(GgmlDType::Iq2Xxs, false));
        assert!(!device_supports_quantized_dtype(GgmlDType::Iq2Xxs, true));
        assert!(device_supports_quantized_dtype(GgmlDType::Q4K, true));

        let q8 = QTensor::quantize(&Tensor::zeros(shape, DType::F32, &Device::Cpu)?, GgmlDType::Q8_0)?;
        assert!(device_decodable(&q8));
        #[cfg(not(feature = "metal"))]
        {
            let metal = Device::Metal(candle_core::MetalDevice);
            assert!(!device_decodable_on(&iq2, &metal));
            assert!(device_decodable_on(&q8, &metal));
        }
        Ok(())
    }

    #[test]
    fn split_device_worker_drops_thread_locals_on_drop() {
        use std::cell::RefCell;
        thread_local! {
            static HELD: RefCell<Option<Arc<()>>> = const { RefCell::new(None) };
        }
        let token = Arc::new(());
        let weak = Arc::downgrade(&token);
        let worker = SplitDeviceWorker::spawn().expect("spawn worker");
        let rx = worker
            .submit(move || {
                HELD.with(|cell| {
                    *cell.borrow_mut() = Some(token);
                });
            })
            .expect("submit");
        rx.recv().expect("job ran");
        assert_eq!(weak.strong_count(), 1, "worker thread should hold the Arc");
        drop(worker);
        assert_eq!(
            weak.strong_count(),
            0,
            "dropping SplitDeviceWorker must join the thread and release thread-locals"
        );
    }

    #[test]
    fn topk_never_selects_nan_when_finite_available() -> Result<()> {
        let scores = Tensor::new(&[
            [f32::NAN, 2.0f32, 1.0, f32::NAN],
            [3.0, f32::NAN, f32::NAN, 4.0],
        ], &Device::Cpu)?;
        let ids = topk_indices(&scores, 2)?;
        assert_eq!(ids.to_vec2::<u32>()?, vec![vec![1, 2], vec![3, 0]]);
        assert_eq!(ids.dims(), [2, 2]);
        assert_eq!(ids.dtype(), candle_core::DType::U32);
        let (routed, weights) = route(&scores, None, 2, true, 1.0, Ok)?;
        assert_eq!(routed.to_vec2::<u32>()?, ids.to_vec2::<u32>()?);
        assert!(weights.flatten_all()?.to_vec1::<f32>()?.iter().all(|value| value.is_finite()));
        Ok(())
    }

    #[test]
    fn centered_router_bias_preserves_independent_f64_selection() -> Result<()> {
        // Real layer-3 boundary: adding the common offset in f32 collapses
        // distinct scores into a tie, incorrectly preferring expert 88.
        let logits = [-2.7240965366363525f32, -2.550832509994507];
        let biases = [f32::from_bits(0x412d_cddd), f32::from_bits(0x412d_73b7)];
        let scores: Vec<f32> = logits.iter().map(|&v| {
            let x = v as f64;
            (x.max(0.) + (-x.abs()).exp().ln_1p()).sqrt() as f32
        }).collect();
        let exact: Vec<f64> = logits.iter().zip(biases).map(|(&v, b)| {
            let x = v as f64;
            (x.max(0.) + (-x.abs()).exp().ln_1p()).sqrt() + b as f64
        }).collect();
        assert!(exact[0] > exact[1]);
        #[allow(unused_mut)] // accelerator builds push their devices
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "vulkan")]
        if let Ok(d) = Device::new_vulkan(0) { devices.push(d); }
        #[cfg(feature = "sycl")]
        if let Ok(d) = Device::new_sycl(0) { devices.push(d); }
        for dev in devices {
            let bias = Tensor::new(&biases, &dev)?;
            let centered = center_selection_bias(&bias)?;
            let x = Tensor::from_vec(scores.repeat(3), (3, 2), &dev)?;
            let (ids, weights) = route(&x, Some(&centered), 1, false, 1., Ok)?;
            assert_eq!(ids.to_vec2::<u32>()?, vec![vec![0]; 3]);
            assert_eq!(weights.to_vec2::<f32>()?, vec![vec![scores[0]]; 3]);
            assert_eq!(centered.dtype(), bias.dtype());
            assert!(centered.device().same_device(bias.device()));
        }
        Ok(())
    }

    /// The incremental builder must be bit-identical to the host pattern:
    /// every mask feeds `broadcast_add` against attention scores, so even a
    /// one-ULP difference would shift logits.  Covers the regrowth path
    /// (small mask first, then wider) and offsets past the first growth.
    ///
    /// Both paths are checked against the host pattern: [`CausalMask::mask`]
    /// (the dispatch — on the CPU this *is* the host pattern) and
    /// [`CausalMask::mask_device_ops`] (the accelerator path, exercised here
    /// on CPU tensors so the math is verified without Metal hardware).
    #[test]
    fn causal_mask_builder_matches_host_pattern() -> Result<()> {
        let dev = Device::Cpu;
        let mut builder = CausalMask::new(&dev);
        for (seq, offset) in [(1, 0), (1, 5), (3, 0), (2, 1023), (7, 4097), (64, 63), (512, 0)] {
            let width = seq + offset;
            let want = causal_mask(seq, offset, &dev)?;
            for (what, got) in [
                ("mask", builder.mask(seq, offset)?),
                (
                    "mask_device_ops",
                    builder.mask_device_ops(seq, offset, width)?,
                ),
            ] {
                assert_eq!(got.dims(), want.dims(), "dims at seq={seq} offset={offset}");
                let got: Vec<f32> = got.flatten_all()?.to_vec1()?;
                let want: Vec<f32> = want.flatten_all()?.to_vec1()?;
                assert_eq!(got, want, "values ({what}) at seq={seq} offset={offset}");
            }
        }
        Ok(())
    }

    /// A plain quantized MLP-free expert: one matmul, enough to exercise the
    /// dispatch bookkeeping.
    struct Linear(QMatMul);

    impl Expert for Linear {
        fn forward(&self, xs: &Tensor) -> Result<Tensor> {
            self.0.forward(xs)
        }
    }

    fn experts(n: usize, h: usize) -> Result<Vec<Linear>> {
        (0..n)
            .map(|e| {
                let w = Tensor::arange(0f32, (h * h) as f32, &Device::Cpu)?
                    .reshape((h, h))?
                    .affine(1.0 / (h * h) as f64, e as f64 / 10.0)?;
                Ok(Linear(QMatMul::from_qtensor(QTensor::quantize(
                    &w,
                    GgmlDType::F32,
                )?)?))
            })
            .collect()
    }

    /// Prefill over identical rows equals the decode path over one row, and
    /// the routed ids come back token-major.
    #[test]
    fn prefill_matches_decode() -> Result<()> {
        let (n, h, k) = (4usize, 32usize, 2usize);
        let ex = experts(n, h)?;
        let row = Tensor::randn(0f32, 1f32, (1, h), &Device::Cpu)?;
        let two = Tensor::cat(&[&row, &row], 0)?;
        let idx1 = Tensor::new(&[[3u32, 1]], &Device::Cpu)?;
        let idx2 = Tensor::new(&[[3u32, 1], [3, 1]], &Device::Cpu)?;
        let w1 = Tensor::new(&[[0.75f32, 0.25]], &Device::Cpu)?;
        let w2 = Tensor::new(&[[0.75f32, 0.25], [0.75, 0.25]], &Device::Cpu)?;
        let (y2, ids2) = dispatch_prefill("t", &ex, &Device::Cpu, &two, &idx2, &w2, 2, k)?;
        let (y1, ids1) = dispatch_decode("t", &ex, &Device::Cpu, &row, &idx1, &w1, k)?;
        assert_eq!(ids2, vec![3, 1, 3, 1]);
        assert_eq!(ids1, vec![3, 1]);
        let a: Vec<f32> = y2.narrow(0, 1, 1)?.flatten_all()?.to_vec1()?;
        let b: Vec<f32> = y1.flatten_all()?.to_vec1()?;
        for (x, y) in a.iter().zip(&b) {
            assert!(
                (x - y).abs() < 1e-5,
                "prefill vs decode diverge: {x} vs {y}"
            );
        }
        Ok(())
    }

    /// A "device" form that differs from the host expert, so a route that
    /// runs the wrong form, or lands in the wrong slot, changes the output.
    struct Doubled(Arc<Linear>);

    impl Expert for Doubled {
        fn forward(&self, xs: &Tensor) -> Result<Tensor> {
            self.0.forward(xs)?.affine(2.0, 0.5)
        }

        fn as_any(&self) -> Option<&dyn std::any::Any> {
            Some(self)
        }
    }

    /// The split dispatches give bitwise the result of running each route's
    /// form one after another, for decode and prefill, with hits and misses
    /// interleaved and duplicate routes.
    #[test]
    fn split_dispatch_matches_sequential_mixed_dispatch_exactly() -> Result<()> {
        let (n, h, k, tokens) = (6usize, 32usize, 3usize, 5usize);
        let dev = Device::Cpu;
        let ex: Vec<Arc<Linear>> = experts(n, h)?.into_iter().map(Arc::new).collect();
        let host: Vec<Linear> = experts(n, h)?;
        let resident = |e: usize| -> Option<Arc<dyn Expert + Send + Sync>> {
            [1usize, 4].contains(&e).then(|| Arc::new(Doubled(ex[e].clone())) as Arc<dyn Expert + Send + Sync>)
        };
        let seq = |e: usize, x: &Tensor| match resident(e) {
            Some(r) => r.forward(x),
            None => host[e].forward(x),
        };
        let worker = SplitDeviceWorker::spawn().expect("spawn split device worker");
        let split = SplitExperts { device: &dev, lookup: &resident, timing: None, device_worker: None, group: None };
        let threaded = SplitExperts { device_worker: Some(&worker), ..SplitExperts { device: &dev, lookup: &resident, timing: None, device_worker: None, group: None } };
        let host_rows = |x: &Tensor, ids: &[u32]| -> Result<Vec<Tensor>> {
            ids.iter().map(|&e| host[e as usize].forward(x)).collect()
        };

        let row = Tensor::randn(0f32, 1f32, (1, h), &dev)?;
        let idx = Tensor::new(&[[4u32, 0, 4]], &dev)?;
        let w = Tensor::new(&[[0.5f32, 0.3, 0.2]], &dev)?;
        let (a, ia) = dispatch_decode_with("t", &host, &dev, &row, &idx, &w, k, Some(&seq))?;
        let (b, ib) = dispatch_decode_split("t", n, &dev, &row, &idx, &w, k, &split, host_rows)?;
        assert_eq!(ia, ib);
        assert_eq!(a.flatten_all()?.to_vec1::<f32>()?, b.flatten_all()?.to_vec1::<f32>()?);
        let (c, ic) = dispatch_decode_split("t", n, &dev, &row, &idx, &w, k, &threaded, host_rows)?;
        assert_eq!(ia, ic);
        assert_eq!(a.flatten_all()?.to_vec1::<f32>()?, c.flatten_all()?.to_vec1::<f32>()?);
        // A group forward stands in for the device experts of a row with
        // several hits, on the calling thread and on the worker.
        let grouped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let group: GroupForward = {
            let grouped = grouped.clone();
            Arc::new(move |x: &Tensor, es: &[&(dyn Expert + Send + Sync)]| {
                let mut rows = Vec::new();
                for e in es {
                    let Some(d) = e.as_any().and_then(|a| a.downcast_ref::<Doubled>()) else {
                        return Ok(None);
                    };
                    rows.push(d.forward(x)?);
                }
                grouped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Tensor::cat(&rows, 0).map(Some)
            })
        };
        let idx2 = Tensor::new(&[[4u32, 1, 0]], &dev)?;
        let (a2, _) = dispatch_decode_with("t", &host, &dev, &row, &idx2, &w, k, Some(&seq))?;
        for worker in [None, Some(&worker)] {
            let split = SplitExperts { device: &dev, lookup: &resident, timing: None, device_worker: worker, group: Some(group.clone()) };
            let (g, _) = dispatch_decode_split("t", n, &dev, &row, &idx2, &w, k, &split, host_rows)?;
            assert_eq!(a2.flatten_all()?.to_vec1::<f32>()?, g.flatten_all()?.to_vec1::<f32>()?);
        }
        assert_eq!(grouped.load(std::sync::atomic::Ordering::Relaxed), 2);
        drop(threaded);
        drop(worker);

        let xs = Tensor::randn(0f32, 1f32, (tokens, h), &dev)?;
        let idx = Tensor::new(
            &[[1u32, 0, 4], [2, 1, 1], [5, 4, 3], [0, 2, 1], [3, 3, 4]],
            &dev,
        )?;
        let w = Tensor::randn(0f32, 1f32, (tokens, k), &dev)?;
        let (a, ia) = dispatch_prefill_with("t", &host, &dev, &xs, &idx, &w, tokens, k, Some(&seq))?;
        let (b, ib) = dispatch_prefill_split("t", &host, &dev, &xs, &idx, &w, tokens, k, &split)?;
        assert_eq!(ia, ib);
        assert_eq!(a.flatten_all()?.to_vec1::<f32>()?, b.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }

    #[test]
    fn two_tier_split_dispatch_matches_sequential_exactly() -> Result<()> {
        struct Scaled(Arc<Linear>, f64);
        impl Expert for Scaled {
            fn forward(&self, xs: &Tensor) -> Result<Tensor> {
                self.0.forward(xs)?.affine(self.1, 0.0)
            }
        }
        let dev = Device::Cpu;
        let (n, h, k) = (6usize, 32usize, 4usize);
        let ex: Vec<Arc<Linear>> = experts(n, h)?.into_iter().map(Arc::new).collect();
        let host: Vec<Linear> = experts(n, h)?;
        let t1_lookup = |e: usize| -> Option<Arc<dyn Expert + Send + Sync>> {
            (e == 1).then(|| Arc::new(Scaled(ex[e].clone(), 2.0)) as Arc<dyn Expert + Send + Sync>)
        };
        let t2_lookup = |e: usize| -> Option<Arc<dyn Expert + Send + Sync>> {
            [3usize, 4].contains(&e)
                .then(|| Arc::new(Scaled(ex[e].clone(), 3.0)) as Arc<dyn Expert + Send + Sync>)
        };
        let seq = |e: usize, x: &Tensor| match t1_lookup(e).or_else(|| t2_lookup(e)) {
            Some(r) => r.forward(x),
            None => host[e].forward(x),
        };
        let t1 = SplitExperts { device: &dev, lookup: &t1_lookup, timing: None, device_worker: None, group: None };
        let t2 = SplitExperts { device: &dev, lookup: &t2_lookup, timing: None, device_worker: None, group: None };
        let host_rows = |x: &Tensor, ids: &[u32]| -> Result<Vec<Tensor>> {
            ids.iter().map(|&e| host[e as usize].forward(x)).collect()
        };
        let row = Tensor::randn(0f32, 1f32, (1, h), &dev)?;
        let idx = Tensor::new(&[[4u32, 0, 1, 3]], &dev)?;
        let w = Tensor::new(&[[0.4f32, 0.2, 0.25, 0.15]], &dev)?;
        let (a, ia) = dispatch_decode_with("t", &host, &dev, &row, &idx, &w, k, Some(&seq))?;
        let (b, ib) = dispatch_decode_two_tier("t", n, &dev, &row, &idx, &w, k, &t1, &t2, host_rows)?;
        assert_eq!(ia, ib);
        assert_eq!(a.flatten_all()?.to_vec1::<f32>()?, b.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }

    #[test]
    fn cpu_prefill_matches_tensor_accumulation_exactly() -> Result<()> {
        let dev = Device::Cpu;
        let (n, h, k) = (7, 32, 3);
        let ex = experts(5, h)?;
        // A contiguous view with a nonzero offset, and duplicate routes
        // with different weights, including negative and zero weights.
        let x = Tensor::arange(0f32, ((n + 1) * h) as f32, &dev)?
            .affine(0.03, -2.0)?.reshape((n + 1, h))?.narrow(0, 1, n)?;
        let ids = vec![4u32, 1, 4, 0, 0, 2, 3, 1, 2, 2, 4, 2, 1, 3, 0, 4, 4, 4, 2, 0, 3];
        let weights: Vec<f32> = (0..n * k)
            .map(|i| (i as f32 % 5.0 - 2.0) * 0.17).collect();
        let idx = Tensor::new(ids.as_slice(), &dev)?.reshape((n, k))?;
        let w = Tensor::new(weights.as_slice(), &dev)?.reshape((n, k))?;
        // Exercise the resolver, offset output views and strided outputs.
        let resolver = |e: usize, xs: &Tensor| -> Result<Tensor> {
            let out = ex[e].forward(xs)?;
            let out = Tensor::cat(&[&Tensor::zeros((1, h), DType::F32, &dev)?, &out], 0)?
                .narrow(0, 1, xs.dim(0)?)?;
            if e % 2 == 0 { Ok(out) } else { out.t()?.contiguous()?.t() }
        };
        let (got, routed) = dispatch_prefill_with(
            "test", &ex, &dev, &x, &idx, &w, n, k, Some(&resolver)
        )?;
        let mut want = Tensor::zeros((n, h), DType::F32, &dev)?;
        for e in 0..ex.len() {
            let slots: Vec<usize> = ids.iter().enumerate()
                .filter_map(|(s, &id)| (id as usize == e).then_some(s)).collect();
            if slots.is_empty() { continue; }
            let indices: Vec<u32> = slots.iter().map(|s| (s / k) as u32).collect();
            let values: Vec<f32> = slots.iter().map(|&s| weights[s]).collect();
            let idx = Tensor::new(indices.as_slice(), &dev)?;
            let out = resolver(e, &x.index_select(&idx, 0)?)?;
            let w = Tensor::new(values.as_slice(), &dev)?.reshape((slots.len(), 1))?;
            want = want.index_add(&idx, &out.broadcast_mul(&w)?, 0)?;
        }
        assert_eq!(routed, ids);
        assert_eq!(got.flatten_all()?.to_vec1::<f32>()?, want.flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }

    /// A router id past the expert count is an error naming the token and
    /// slot, on both paths.
    #[test]
    fn cached_routes_rescale_to_the_row_total() {
        let kept = cached_routes(&[3, 5, 7], &[0.5, 0.3, 0.2], |e| e != 5);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].0, 3);
        assert_eq!(kept[1].0, 7);
        assert!((kept[0].1 - 0.5 / 0.7).abs() < 1e-6);
        assert!((kept[1].1 - 0.2 / 0.7).abs() < 1e-6);
        // Unnormalized rows keep their own total.
        let kept = cached_routes(&[1, 2], &[2.0, 1.0], |e| e == 1);
        assert_eq!(kept, vec![(1, 3.0)]);
        assert!(cached_routes(&[1, 2], &[0.6, 0.4], |_| false).is_empty());
    }

    #[test]
    fn router_logits_match_matmul_bitwise() -> Result<()> {
        let dev = Device::Cpu;
        // A sum that cancels to 0 when each step rounds and to -2^-46 when
        // the last one is fused: whatever `matmul` does here, so must we.
        let (mut x, mut gate) = (vec![0f32; 32], vec![0f32; 32 * 5]);
        (x[0], x[1]) = (1.0, 1.0 + f32::EPSILON);
        (gate[0], gate[5]) = (-1.0, 1.0 - f32::EPSILON);
        let x = Tensor::from_vec(x, (1, 32), &dev)?;
        let gate = Tensor::from_vec(gate, (32, 5), &dev)?;
        assert_eq!(router_logits(&x, &gate)?.to_vec2::<f32>()?, x.matmul(&gate)?.to_vec2::<f32>()?);
        // Whole column blocks, a partial last block, and both sides of the
        // serial / threaded cut.
        for (h, n) in [(32, 5), (96, 64), (128, 100), (2048, 256), (1536, 160)] {
            let gate = Tensor::randn(0f32, 1f32, (h, n), &dev)?;
            for rows in [1usize, 3] {
                let x = Tensor::randn(0f32, 1f32, (rows, h), &dev)?;
                let bits = |t: Tensor| -> Result<Vec<u32>> {
                    Ok(t.flatten_all()?.to_vec1::<f32>()?.into_iter().map(f32::to_bits).collect())
                };
                let got = router_logits(&x, &gate)?;
                assert_eq!(got.dims(), [rows, n]);
                assert_eq!(bits(got)?, bits(x.matmul(&gate)?)?, "h={h} n={n} rows={rows}");
            }
        }
        Ok(())
    }

    #[test]
    fn prompt_scope_marks_every_batch_shape() {
        assert!(!prompt_pass(1, false));
        assert!(!prompt_pass(4, true));
        assert!(prompt_pass(4, false));
        {
            let _outer = PromptScope::enter();
            {
                let _inner = PromptScope::enter();
                assert!(prompt_pass(1, false));
            }
            assert!(prompt_pass(1, false) && prompt_pass(4, true));
        }
        assert!(!prompt_pass(1, false));
    }

    #[test]
    fn host_expert_confirmed_resident_rejects_unprobeable_mmap_handles() {
        struct Unprobeable;
        impl crate::mmap_tensor::MmapPrefetch for Unprobeable {
            fn prefetch(&self) {}
        }
        assert!(host_expert_confirmed_resident(None));
        let h = crate::residency::ExpertHandles {
            gate: Arc::new(Unprobeable),
            up: Arc::new(Unprobeable),
            down: Arc::new(Unprobeable),
        };
        // `host_expert_cached` keeps draft behavior (`true`); confirmed check
        // refuses to claim residency when `resident_pages()` is `None`.
        assert!(host_expert_cached(Some(&h)));
        assert!(!host_expert_confirmed_resident(Some(&h)));
    }

    #[test]
    fn cached_draft_scope_nests_and_restores() {
        assert!(!cached_draft());
        {
            let _outer = CachedDraftScope::enter();
            assert!(cached_draft());
            {
                let _inner = CachedDraftScope::enter();
                assert!(cached_draft());
            }
            assert!(cached_draft());
        }
        assert!(!cached_draft());
    }

    #[test]
    fn cached_decode_runs_only_cached_experts() -> Result<()> {
        let dev = Device::Cpu;
        let ex = experts(4, 3)?;
        let x = Tensor::new(&[[0.5f32, -1.0, 2.0]], &dev)?;
        let idx = Tensor::new(&[[2u32, 0]], &dev)?;
        let w = Tensor::new(&[[0.25f32, 0.75]], &dev)?;
        // Only expert 2 cached: its output carries the whole row weight.
        let (y, ran) = dispatch_cached_decode("test", 4, &x, &idx, &w, |e| e == 2, |e, x| ex[e].forward(x))?;
        assert_eq!(ran, vec![2]);
        let want = ex[2].forward(&x)?;
        let (a, b): (Vec<f32>, Vec<f32>) = (y.flatten_all()?.to_vec1()?, want.flatten_all()?.to_vec1()?);
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        // All cached: the plain decode dispatch.
        let (y, _) = dispatch_cached_decode("test", 4, &x, &idx, &w, |_| true, |e, x| ex[e].forward(x))?;
        let (want, _) = dispatch_decode("test", &ex, &dev, &x, &idx, &w, 2)?;
        let (a, b): (Vec<f32>, Vec<f32>) = (y.flatten_all()?.to_vec1()?, want.flatten_all()?.to_vec1()?);
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        // None cached: zeros.
        let (y, ran) = dispatch_cached_decode("test", 4, &x, &idx, &w, |_| false, |e, x| ex[e].forward(x))?;
        assert!(ran.is_empty());
        assert_eq!(y.dims(), &[1, 3]);
        assert!(y.flatten_all()?.to_vec1::<f32>()?.iter().all(|v| *v == 0.0));
        Ok(())
    }

    #[test]
    fn out_of_range_expert_is_an_error() -> Result<()> {
        let ex = experts(2, 8)?;
        let x = Tensor::zeros((1, 8), DType::F32, &Device::Cpu)?;
        let idx = Tensor::new(&[[0u32, 7]], &Device::Cpu)?;
        let w = Tensor::new(&[[0.5f32, 0.5]], &Device::Cpu)?;
        let err = dispatch_decode("t", &ex, &Device::Cpu, &x, &idx, &w, 2).unwrap_err();
        assert!(err.to_string().contains("expert 7 out of 2"), "{err}");
        let err = dispatch_prefill("t", &ex, &Device::Cpu, &x, &idx, &w, 1, 2).unwrap_err();
        assert!(err.to_string().contains("(token 0, slot 1)"), "{err}");
        Ok(())
    }

    #[test]
    fn causal_mask_offsets_the_cached_prefix() -> Result<()> {
        let m: Vec<f32> = causal_mask(2, 1, &Device::Cpu)?.flatten_all()?.to_vec1()?;
        // Row 0 (position 1) sees positions 0..=1; row 1 sees all three.
        assert_eq!(m, vec![0.0, 0.0, f32::NEG_INFINITY, 0.0, 0.0, 0.0]);
        Ok(())
    }

    #[test]
    fn is_routed_expert_matches_moe_names() {
        for dense in [
            "token_embd.weight",
            "output.weight",
            "blk.0.attn_q.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_shexp.weight",
            "blk.0.indexer_compressor_gate.weight",
        ] {
            assert!(!is_routed_expert(dense), "{dense} should be dense");
        }
        for expert in [
            "blk.0.ffn_gate_exps.weight",
            "blk.12.ffn_up_exps.weight",
            "blk.60.ffn_down_exps.weight",
        ] {
            assert!(is_routed_expert(expert), "{expert} should be an expert");
        }
    }

    /// The three slicing paths agree with each other and with candle's own
    /// reading of the stacked tensor.
    #[test]
    fn expert_tensor_paths_agree() -> Result<()> {
        use candle_core::quantized::gguf_file::{Content, TensorInfo};
        use std::collections::HashMap;
        use std::io::{Cursor, Write};

        let (n_expert, out, inn) = (3usize, 4usize, 64usize);
        let t = Tensor::arange(0f32, (n_expert * out * inn) as f32, &Device::Cpu)?
            .reshape((n_expert, out, inn))?
            .affine(0.01, -3.0)?;
        let q = QTensor::quantize(&t, GgmlDType::Q8_0)?;
        let data = q.data()?.into_owned();
        // A minimal "file": a 64-byte header pad then the tensor bytes.
        let mut file = vec![0u8; 64];
        file.write_all(&data).unwrap();
        let mmap = {
            let path = std::env::temp_dir().join(format!("joshua-moe-{}", std::process::id()));
            std::fs::write(&path, &file).unwrap();
            let f = std::fs::File::open(&path).unwrap();
            let m = unsafe { Mmap::map(&f) }.unwrap();
            std::fs::remove_file(&path).ok();
            Arc::new(m)
        };
        let mut tensor_infos = HashMap::new();
        tensor_infos.insert(
            "blk.0.ffn_up_exps.weight".to_string(),
            TensorInfo {
                ggml_dtype: GgmlDType::Q8_0,
                shape: (n_expert, out, inn).into(),
                offset: 0,
            },
        );
        let ct = Content {
            magic: gguf_file::VersionedMagic::GgufV3,
            metadata: HashMap::new(),
            tensor_infos,
            tensor_data_offset: 64,
            external: None,
        };
        let et = ExpertTensor::lookup(&ct, "t", "blk.0.ffn_up_exps.weight", n_expert)?;
        assert_eq!(et.expert_shape(), (out, inn));
        assert_eq!(et.bytes_per_expert(), Some(data.len() / n_expert));
        assert!(ExpertTensor::lookup(&ct, "t", "blk.0.ffn_up_exps.weight", 2).is_err());
        assert!(ExpertTensor::lookup(&ct, "t", "missing", n_expert).is_err());

        let expected: Vec<Vec<f32>> = (0..n_expert)
            .map(|e| t.get(e)?.flatten_all()?.to_vec1())
            .collect::<Result<_>>()?;
        let check = |tensors: Vec<QTensor>, what: &str| -> Result<()> {
            assert_eq!(tensors.len(), n_expert, "{what}");
            for (e, qt) in tensors.iter().enumerate() {
                let got: Vec<f32> = qt.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1()?;
                let want: Vec<f32> = q
                    .dequantize(&Device::Cpu)?
                    .get(e)?
                    .flatten_all()?
                    .to_vec1()?;
                assert_eq!(got, want, "{what}: expert {e}");
                assert_eq!(got.len(), expected[e].len());
            }
            Ok(())
        };
        let borrowed = et.borrow_host(&mmap)?.expect("Q8_0 borrows");
        assert!(borrowed.iter().all(|b| b.prefetch.is_some()));
        check(
            borrowed.into_iter().map(|b| b.tensor).collect(),
            "borrow_host",
        )?;
        check(
            et.upload_from_mmap(&mmap, &Device::Cpu)?.expect("slices"),
            "upload_from_mmap",
        )?;
        let mut cursor = Cursor::new(&file[..]);
        check(
            et.read_and_split(&ct, &mut cursor, "t", &Device::Cpu)?,
            "read_and_split",
        )?;
        Ok(())
    }

    /// The fused CUDA routing weights match the gather + clamp + divide +
    /// scale op sequence bit-for-bit (norm on/off, scaled and unscaled, k
    /// values on both sides of a power of two).
    #[cfg(feature = "cuda")]
    #[test]
    fn fused_cuda_routing_weights_match_unfused_bitwise() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for (n_tokens, n_expert) in [(1usize, 256usize), (3, 64)] {
            let scores = Tensor::randn(0f32, 1f32, (n_tokens, n_expert), &dev)?;
            for k in [1usize, 2, 4, 6, 8] {
                let idx = crate::moe::topk_indices(&scores, k)?;
                for norm in [true, false] {
                    for scale in [0.0f64, 1.0, 0.7] {
                        let mut want = scores.gather(&idx, D::Minus1)?;
                        if norm {
                            let denom = crate::precise::sum_keepdim(&want, D::Minus1)?
                                .clamp(6.103_515_6e-5, f32::INFINITY)?;
                            want = want.broadcast_div(&denom)?;
                        }
                        if scale != 0.0 && scale != 1.0 {
                            want = (want * scale)?;
                        }
                        let got = super::routing_weights(&scores, &idx, norm, scale)?;
                        assert_eq!(
                            got.flatten_all()?.to_vec1::<f32>()?,
                            want.flatten_all()?.to_vec1::<f32>()?,
                            "routing_weights t={n_tokens} e={n_expert} k={k} norm={norm} scale={scale}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// The fused CUDA MLP elementwise kernels (silu*up, out*sigmoid(gate)) are
    /// bit-identical to the candle ops they replace.
    #[cfg(feature = "cuda")]
    #[test]
    fn fused_cuda_mlp_ops_match_unfused_bitwise() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for (t, n) in [(1usize, 512usize), (3, 512), (2, 37)] {
            let w1 = Tensor::randn(0f32, 1f32, (t, n), &dev)?;
            let w3 = Tensor::randn(0f32, 1f32, (t, n), &dev)?;
            let want = (candle_nn::ops::silu(&w1)? * &w3)?;
            let got = super::mlp_cuda_silu_mul(&w1, &w3)?.expect("fused silu_mul");
            assert_eq!(
                got.flatten_all()?.to_vec1::<f32>()?,
                want.flatten_all()?.to_vec1::<f32>()?,
                "silu_mul t={t} n={n}"
            );
            let out = Tensor::randn(0f32, 1f32, (t, n), &dev)?;
            let logit = Tensor::randn(0f32, 1f32, (t, 1), &dev)?;
            let want = out.broadcast_mul(&candle_nn::ops::sigmoid(&logit)?)?;
            let got = super::mlp_cuda_mul_sigmoid(&out, &logit)?.expect("fused mul_sigmoid");
            assert_eq!(
                got.flatten_all()?.to_vec1::<f32>()?,
                want.flatten_all()?.to_vec1::<f32>()?,
                "mul_sigmoid t={t} n={n}"
            );
        }
        Ok(())
    }

    #[test]
    fn dispatch_decode_rows_cpu_fast_path_matches_stack_reduce_bitwise() -> Result<()> {
        let dev = Device::Cpu;
        let x2 = Tensor::zeros((1, 8), candle_core::DType::F32, &dev)?;
        let topk = Tensor::new(&[[2u32, 0, 2, 1]], &dev)?;
        let weights = Tensor::new(&[[0.4f32, 0.3, 0.2, 0.1]], &dev)?;
        let rows: Vec<Tensor> = (0..4)
            .map(|s| {
                let data: Vec<f32> = (0..8).map(|i| ((s * 13 + i * 7) as f32 * 0.19).sin()).collect();
                Tensor::from_vec(data, (1, 8), &dev)
            })
            .collect::<Result<_>>()?;
        let (got, ids) = super::dispatch_decode_rows("test", 4, &x2, &topk, &weights, 4, |_| {
            Ok(rows.clone())
        })?;
        assert_eq!(ids, vec![2, 0, 2, 1]);
        let want = Tensor::stack(&rows, 0)?
            .broadcast_mul(&weights.reshape((4, 1, 1))?)?
            .sum(0)?;
        let got_v = got.flatten_all()?.to_vec1::<f32>()?;
        let want_v = want.flatten_all()?.to_vec1::<f32>()?;
        for (i, (&g, &w)) in got_v.iter().zip(&want_v).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "bit mismatch at {i}: {g} vs {w}");
        }
        // Single-row read_back fast path preserves shape and bits.
        let one = super::read_back(&rows[..1], &dev)?;
        assert_eq!(one.len(), 1);
        assert_eq!(
            one[0].flatten_all()?.to_vec1::<f32>()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rows[0].flatten_all()?.to_vec1::<f32>()?.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        // Multi-row read_back path matches concatenation order.
        let many = super::read_back(&rows[..2], &dev)?;
        assert_eq!(many.len(), 2);
        assert_eq!(many[1].flatten_all()?.to_vec1::<f32>()?, rows[1].flatten_all()?.to_vec1::<f32>()?);
        Ok(())
    }
}
