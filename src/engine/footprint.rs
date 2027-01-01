//! GGUF tensor residency classification, device weight footprint estimation,
//! and dense-vs-expert byte-range partitioning for [`super::Engine`].

use crate::model::Architecture;

/// A byte range in the model mapping: `(offset, len)`.
pub(super) type ByteRange = (usize, usize);

use crate::moe::is_routed_expert;

/// Names a loader may read as the token-embedding table, in precedence:
/// `token_embd.weight` everywhere, plus two aliases candle's `lfm2` loader
/// probes.
const EMBEDDING_NAMES: [&str; 3] = [
    "token_embd.weight",
    "tok_embeddings.weight",
    "model.embed_tokens.weight",
];

/// The names `arch`'s loader probes for a tensor, in its precedence order:
/// candle's `lfm2` loader tries every alias in `all`; every other loader
/// reads only the canonical first name.
fn probed_names(
    arch: Option<Architecture>,
    all: &'static [&'static str],
) -> &'static [&'static str] {
    if arch == Some(Architecture::Lfm2) {
        all
    } else {
        &all[..1]
    }
}

/// The embedding-table names `arch`'s loader probes, in its precedence order.
fn probed_embedding_names(arch: Option<Architecture>) -> &'static [&'static str] {
    probed_names(arch, &EMBEDDING_NAMES)
}

/// Tensor-name stems (see [`tensor_stem`]) that a loader keeps as quantized
/// `QMatMul` weights on an accelerator: the attention and feed-forward
/// projections of the joshua-native loaders (`quantized_qwen` incl. its
/// Gated DeltaNet projections, `deepseek2`, `deepseek4`) and the stock
/// candle loaders (`llama` incl. Mixtral's
/// per-expert `ffn_gate.<i>` matrices, `gemma*`, `lfm2` with its
/// `feed_forward.*` / `mlp.*_proj` / `shortconv.*_proj` aliases, `phi*`,
/// `qwen2`, `qwen3`), deepseek4's hyper-connection, indexer and compressor
/// projections, GLM-5.x's indexer key and KDA low-rank gate projections,
/// and Kimi K3's full-rank KDA gate and latent-MoE projections.
const QUANTIZED_MATRIX_STEMS: &[&str] = &[
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "attn_qkv",
    "attn_q_a",
    "attn_q_b",
    "attn_kv_a_mqa",
    "attn_kv_b",
    "attn_kv",
    "attn_output_a",
    "attn_output_b",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "hc_attn_fn",
    "hc_ffn_fn",
    "output_hc_fn",
    "indexer.proj",
    "indexer.attn_q_b",
    "indexer.attn_k",
    "ssm_f_a",
    "ssm_f_b",
    "ssm_g_a",
    "ssm_g_b",
    "ssm_g",
    "ffn_routed_down",
    "ffn_routed_up",
    "attn_compressor_kv",
    "attn_compressor_gate",
    "indexer_compressor_kv",
    "indexer_compressor_gate",
    "shortconv.in_proj",
    "shortconv.out_proj",
    "conv.in_proj",
    "conv.out_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.out_proj",
    "attn_gate",
    "attn_qkv_gate",
    "ssm_in",
    "ssm_ba",
    "ssm_beta_alpha",
    "ssm_beta",
    "ssm_alpha",
    "ssm_out",
    "hc_attn_down",
    "hc_attn_up",
    "hc_attn_inject",
    "hc_attn_down_inject",
    "hc_ffn_down",
    "hc_ffn_up",
    "hc_ffn_inject",
    "hc_ffn_down_inject",
    "output_hc_down",
    "output_hc_up",
    "ple_key",
    "ple_value",
    "indexer.q_proj",
    "indexer.k_proj",
    "nextn.eh_proj",
    "nextn.hc_head_down",
    "nextn.hc_head_up",
];

/// Whether any routed-expert tensor in `header` uses a non-candle raw GGUF
/// dtype (e.g. `IQ4_XS`, `IQ3_S`, `MXFP4`), which `moe::split_raw_experts`
/// borrows on CPU.
pub(super) fn has_raw_routed_experts(header: &crate::gguf_ext::GgufHeader) -> bool {
    header
        .tensors
        .iter()
        .any(|(name, info)| is_routed_expert(name) && !crate::gguf_ext::is_candle_supported(info.dtype))
}

/// Tensor-name stems a loader is known to hold as dequantized f32 on an
/// accelerator (besides norms and biases, matched by name): deepseek2's
/// split-KV halves (folded into a dense up-projection), deepseek4's
/// hyper-connection and compressor position vectors, lfm2's conv kernels,
/// the Qwen loader's DeltaNet conv kernels / decay rates and shared-expert
/// gate vectors, the per-projection KDA conv kernels (GLM-5.3-Flash, Kimi)
/// and Kimi K3's attention-residual scores.
/// The MoE router (`ffn_gate_inp`) is handled per architecture in
/// [`residency`]: Joshua's native loaders (including Mixtral through `llama`)
/// read it with `f32_tensor`.
const F32_STEMS: [&str; 21] = [
    "attn_k_b",
    "attn_v_b",
    "hc_attn_base",
    "hc_attn_scale",
    "hc_ffn_base",
    "hc_ffn_scale",
    "output_hc_base",
    "output_hc_scale",
    "attn_compressor_ape",
    "indexer_compressor_ape",
    "shortconv.conv",
    "ssm_conv1d",
    "ssm_conv1d_q",
    "ssm_conv1d_k",
    "ssm_conv1d_v",
    "ssm_a",
    "ffn_gate_inp_shexp",
    "ple_conv1d",
    "attn_res_score",
    "ffn_res_score",
    "output_res_score",
];

/// `name` without its `blk.<n>.` prefix, `.weight` suffix and any trailing
/// `.<index>` (Mixtral's per-expert `ffn_gate.3.weight`) — the part the
/// residency rules key on.  `blk.3.attn_q.weight` → `attn_q`,
/// `output.weight` → `output`, `blk.0.attn_q.bias` → `attn_q.bias`,
/// `blk.0.ffn_up.7.weight` → `ffn_up`.
fn tensor_stem(name: &str) -> &str {
    let rest = match name.strip_prefix("blk.") {
        Some(r) => r.split_once('.').map(|(_, tail)| tail).unwrap_or(r),
        None => name,
    };
    let rest = rest.strip_suffix(".weight").unwrap_or(rest);
    match rest.rsplit_once('.') {
        Some((head, idx)) if !idx.is_empty() && idx.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => rest,
    }
}

/// How a loader keeps a tensor resident on an accelerator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Residency {
    /// Borrowed or loaded on CPU even when dense projections use a GPU.
    Host,
    /// In its quantized blocks (a `QMatMul` weight, a routed expert).
    Quantized,
    /// Dequantized to f32 (norms, biases, dequantized tables, …).
    F32,
    /// No rule names the tensor: somewhere between the two.
    Unknown,
}

/// The residency of tensor `name` under `arch`'s loader.
///
/// * DeepSeek-V4.1 Engram tables stay on CPU; only gathered rows transfer.
/// * Routed experts are never dequantized.
/// * Every loader decodes each dense tensor in a dtype candle cannot
///   represent (the i-quants, MXFP4, Q1_0, I32, …) to f32 on the device.
/// * The embedding table is f32 for the stock candle loaders, and for float
///   dtypes on an accelerator with the joshua-native loaders
///   ([`crate::token_embedding::TokenEmbedding`]); quantized otherwise.
/// * Output heads and the [`QUANTIZED_MATRIX_STEMS`] are `QMatMul`s.
/// * Norms (`RmsNorm::from_qtensor` dequantizes), biases and the
///   [`F32_STEMS`] are f32.
/// * Anything else — or anything at all for a model candle cannot load —
///   is [`Residency::Unknown`].
fn residency(
    arch: Option<Architecture>,
    name: &str,
    info: &crate::gguf_ext::RawTensorInfo,
) -> Residency {
    if is_routed_expert(name) {
        return Residency::Quantized;
    }
    let Some(arch) = arch else {
        return Residency::Unknown;
    };
    let stem = tensor_stem(name);
    if arch == Architecture::DeepSeek41 {
        match stem {
            // The DeepSeek loader keeps this table on CPU; only selected
            // rows cross to the accelerator before the wkv projection.
            "engram_embd" => return Residency::Host,
            "engram_q" | "engram_k" => return Residency::F32,
            _ => {}
        }
    }
    if stem == "per_layer_token_embd" {
        return Residency::Host;
    }
    if stem == "per_layer_token_embd.scale" {
        return Residency::F32;
    }
    if probed_embedding_names(Some(arch)).contains(&name) {
        // Non-candle raw dtypes (e.g. Unsloth IQ4_NL `token_embd.weight`) stay
        // CPU-mmap'd via `TokenEmbedding::load_host` in `quantized_qwen`,
        // costing 0 GPU VRAM for the input embedding table.  Other loaders
        // decode raw embeddings to device F32.
        if !crate::gguf_ext::is_candle_supported(info.dtype) {
            return if arch.is_qwen_loader() {
                Residency::Host
            } else {
                Residency::F32
            };
        }
        // GGUF dtype ids: 0 = F32, 1 = F16, 30 = BF16.
        let float_dtype = matches!(info.dtype, 0 | 1 | 30);
        return if arch.is_native() && !float_dtype {
            Residency::Quantized
        } else {
            Residency::F32
        };
    }
    if !crate::gguf_ext::is_candle_supported(info.dtype) {
        return Residency::F32;
    }
    if OUTPUT_HEAD_NAMES.contains(&name) {
        return Residency::Quantized;
    }
    if name.ends_with(".bias") || name.contains("norm") {
        return Residency::F32;
    }
    if stem == "ffn_gate_inp" {
        return match arch {
            a if a.is_native() => Residency::F32,
            _ => Residency::Unknown,
        };
    }
    if QUANTIZED_MATRIX_STEMS.contains(&stem)
        || (arch == Architecture::DeepSeek41 && stem == "engram_wkv")
    {
        Residency::Quantized
    } else if F32_STEMS.contains(&stem) {
        Residency::F32
    } else {
        Residency::Unknown
    }
}

/// Lower and upper bounds on the bytes tensor `info` occupies resident on
/// the device: its quantized size (f32 for a dtype of unknown size, which
/// no quantized kernel could hold anyway) and its f32 size.  A tensor of
/// known residency has equal bounds; an [`Residency::Unknown`] one spans
/// both.
fn resident_tensor_bounds(
    arch: Option<Architecture>,
    name: &str,
    info: &crate::gguf_ext::RawTensorInfo,
) -> (u64, u64) {
    let f32_bytes = (info.elem_count() as u64).saturating_mul(4);
    let quantized = crate::gguf_ext::type_size_bytes(info.dtype, info.elem_count())
        .map(|b| b as u64)
        .unwrap_or(f32_bytes);
    match residency(arch, name, info) {
        Residency::Host => (0, 0),
        Residency::Quantized => (quantized, quantized),
        Residency::F32 => (f32_bytes, f32_bytes),
        Residency::Unknown => (quantized, f32_bytes),
    }
}

/// Device footprint of a model's weights as the loader leaves them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeviceFootprint {
    /// Dense set, assuming every tensor of unknown residency stays
    /// quantized — the least the loader can allocate.  A load is refused
    /// only when this does not fit.
    pub(crate) dense_lower: u64,
    /// Dense set, assuming every tensor of unknown residency is f32 — the
    /// most the loader can allocate.  Drives the placement decision and the
    /// per-session caps.
    pub(crate) dense_upper: u64,
    /// Routed experts (always quantized).
    pub(crate) experts: u64,
}

/// Bytes the dense and routed-expert weights occupy on the device once the
/// loader has placed them, split like [`weight_ranges`].
///
/// Each tensor counts as [`resident_tensor_bounds`]; then every output-head
/// tensor the scan counted is replaced by the one head the loader ends up
/// resident with, which for a tied head is a second, quantized copy of the
/// embedding table (see [`resident_head_bytes`]).
pub(crate) fn device_weight_bytes(
    header: &crate::gguf_ext::GgufHeader,
    arch: Option<Architecture>,
) -> DeviceFootprint {
    let mut lower = 0u64;
    let mut upper = 0u64;
    let mut experts = 0u64;
    for (name, info) in &header.tensors {
        let (lo, hi) = resident_tensor_bounds(arch, name, info);
        if is_routed_expert(name) {
            experts = experts.saturating_add(lo);
        } else {
            lower = lower.saturating_add(lo);
            upper = upper.saturating_add(hi);
        }
    }
    let scanned = scanned_head_bytes(header);
    let resident = resident_head_bytes(header, arch);
    // Likewise the embedding table: a loader that probes several names
    // keeps the first it can read, so the tables the scan counted are
    // replaced by one — the smallest candidate in the lower bound, the
    // largest in the upper.
    let (emb_scanned_lo, emb_scanned_hi) = scanned_embedding_bounds(header, arch);
    let (emb_lo, emb_hi) = resident_embedding_bounds(header, arch);
    DeviceFootprint {
        dense_lower: lower
            .saturating_sub(scanned)
            .saturating_add(resident)
            .saturating_sub(emb_scanned_lo)
            .saturating_add(emb_lo),
        dense_upper: upper
            .saturating_sub(scanned)
            .saturating_add(resident)
            .saturating_sub(emb_scanned_hi)
            .saturating_add(emb_hi),
        experts,
    }
}

/// Summed [`resident_tensor_bounds`] of every embedding-table name `arch`'s
/// loader probes that is present — what the whole-header scan counted for
/// the table.
fn scanned_embedding_bounds(
    header: &crate::gguf_ext::GgufHeader,
    arch: Option<Architecture>,
) -> (u64, u64) {
    probed_embedding_names(arch)
        .iter()
        .filter_map(|n| header.tensors.get(*n).map(|info| (*n, info)))
        .fold((0u64, 0u64), |(lo, hi), (n, info)| {
            let (l, h) = resident_tensor_bounds(arch, n, info);
            (lo.saturating_add(l), hi.saturating_add(h))
        })
}

/// Bounds on the one embedding table the loader keeps resident: it takes
/// the first name it can read, which sizing cannot know, so the lower bound
/// is the smallest candidate present and the upper the largest.  Zero when
/// none is present.
fn resident_embedding_bounds(
    header: &crate::gguf_ext::GgufHeader,
    arch: Option<Architecture>,
) -> (u64, u64) {
    let mut lo: Option<u64> = None;
    let mut hi = 0u64;
    for n in probed_embedding_names(arch) {
        if let Some(info) = header.tensors.get(*n) {
            let (l, h) = resident_tensor_bounds(arch, n, info);
            lo = Some(lo.map_or(l, |x| x.min(l)));
            hi = hi.max(h);
        }
    }
    (lo.unwrap_or(0), hi)
}

/// Every tensor name any loader may read as the output head.  `output.weight`
/// is universal; candle's `lfm2` loader additionally probes the three
/// aliases, in this order, and stops at the first one it can read.
const OUTPUT_HEAD_NAMES: [&str; 4] = [
    "output.weight",
    "lm_head.weight",
    "model.output.weight",
    "model.lm_head.weight",
];

/// The head names `arch`'s loader probes, in its precedence order.
fn probed_head_names(arch: Option<Architecture>) -> &'static [&'static str] {
    probed_names(arch, &OUTPUT_HEAD_NAMES)
}

/// Bytes of the tensor `name` in the header as the output head holds it:
/// dequantized f32 when `f32` (OpenCL), otherwise its on-disk quantized
/// size (every loader keeps the head a quantized `QMatMul`).  Zero when
/// absent or of a dtype with no known size.
fn tensor_bytes(header: &crate::gguf_ext::GgufHeader, name: &str) -> u64 {
    let Some(info) = header.tensors.get(name) else {
        return 0;
    };
    crate::gguf_ext::type_size_bytes(info.dtype, info.elem_count())
        .map(|b| b as u64)
        .unwrap_or(0)
}

/// Bytes of every output-head-named tensor present in the file — what the
/// whole-file scans counted for the head, whether or not a loader reads it.
fn scanned_head_bytes(header: &crate::gguf_ext::GgufHeader) -> u64 {
    OUTPUT_HEAD_NAMES
        .iter()
        .fold(0u64, |acc, n| acc.saturating_add(head_tensor_bytes(header, n)))
}

/// Bytes of the output head the loader ends up with on the device, sized
/// conservatively.  A loader probes its head names in order and takes the
/// first it can *read* — a present-but-unreadable tensor (bad block count,
/// truncated data) is skipped, not fatal — and falls back to reloading the
/// embedding table (whichever of its embedding names it found) as a second,
/// quantized copy when none reads.  Sizing cannot know which read succeeds
/// without loading, so it takes the largest of the candidates the loader
/// could end up with: every probed head present, and every probed
/// embedding table present.  That never undercounts; at worst it overcounts
/// by the size difference between a head and the embedding (same shape,
/// possibly a different dtype).  Head tensors the loader never probes are
/// not candidates.
/// Bytes of a head tensor on device: raw non-candle dtypes decode to F32 when
/// loaded onto an accelerator via `qmatmul`, while candle-supported dtypes stay
/// quantized.
fn head_tensor_bytes(header: &crate::gguf_ext::GgufHeader, name: &str) -> u64 {
    let Some(info) = header.tensors.get(name) else {
        return 0;
    };
    if !crate::gguf_ext::is_candle_supported(info.dtype) {
        return (info.elem_count() as u64).saturating_mul(4);
    }
    tensor_bytes(header, name)
}

fn resident_head_bytes(header: &crate::gguf_ext::GgufHeader, arch: Option<Architecture>) -> u64 {
    let has_explicit_head = probed_head_names(arch)
        .iter()
        .any(|n| header.tensors.contains_key(*n));
    let head_max = probed_head_names(arch)
        .iter()
        .map(|n| head_tensor_bytes(header, n))
        .max()
        .unwrap_or(0);
    let emb_max = probed_embedding_names(arch)
        .iter()
        .map(|n| {
            if has_explicit_head {
                tensor_bytes(header, n)
            } else {
                head_tensor_bytes(header, n)
            }
        })
        .max()
        .unwrap_or(0);
    head_max.max(emb_max)
}

/// Byte ranges of the model file holding dense vs routed-expert weights.
///
/// Tensor data is laid out back-to-back (aligned to `general.alignment`,
/// normally 32 bytes), so each tensor's size is the gap to the next tensor's
/// offset and the last tensor ends at the file size.  Offsets are absolute
/// (the header's `tensor_data_offset` is added).  Ranges separated by at most
/// one *system base page* are merged — `madvise`/`mlock` round in base pages,
/// so a sub-page gap costs nothing and merging cuts the syscall count.  (The
/// merge gap stays at base-page granularity on purpose: a huge-page-sized gap
/// would merge dense ranges across the expert tensors between them, turning
/// the dense/expert split into "prefetch everything".)
///
/// Returns `(dense, routed_experts)`, each a sorted list of [`ByteRange`]s.
pub(super) fn weight_ranges(
    header: &crate::gguf_ext::GgufHeader,
    file_size: u64,
) -> (Vec<ByteRange>, Vec<ByteRange>) {
    weight_ranges_with_page(header, file_size, base_page_size())
}

/// [`weight_ranges`] with an explicit page size, so tests can pin the merge
/// granularity without touching the real system.
fn weight_ranges_with_page(
    header: &crate::gguf_ext::GgufHeader,
    file_size: u64,
    page: usize,
) -> (Vec<ByteRange>, Vec<ByteRange>) {
    let mut all: Vec<(u64, &str)> = header
        .tensors
        .iter()
        .map(|(n, t)| (header.tensor_data_offset + t.offset, n.as_str()))
        .collect();
    all.sort_by_key(|(o, _)| *o);

    let mut dense: Vec<ByteRange> = Vec::new();
    let mut experts: Vec<ByteRange> = Vec::new();
    for i in 0..all.len() {
        let (off, name) = all[i];
        let end = if i + 1 < all.len() {
            all[i + 1].0
        } else {
            file_size
        };
        if end <= off {
            continue; // zero-size tensor (or a malformed trailing one)
        }
        let range = (off as usize, (end - off) as usize);
        if is_routed_expert(name) {
            experts.push(range);
        } else {
            dense.push(range);
        }
    }

    fn merge(mut ranges: Vec<ByteRange>, page: usize) -> Vec<ByteRange> {
        ranges.sort_by_key(|(o, _)| *o);
        let mut out: Vec<ByteRange> = Vec::new();
        for (off, len) in ranges {
            if let Some(last) = out.last_mut() {
                if off <= last.0 + last.1 + page {
                    let end = (off + len).max(last.0 + last.1);
                    last.1 = end - last.0;
                    continue;
                }
            }
            out.push((off, len));
        }
        out
    }

    (merge(dense, page), merge(experts, page))
}

/// Base memory page size in bytes — the granularity `madvise`/`mlock` round
/// to.  4 KiB on most Linux, 16 KiB on Apple Silicon Linux / macOS; falls back
/// to 4 KiB when the system value is unavailable or implausible.
pub(crate) fn base_page_size() -> usize {
    #[cfg(unix)]
    {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        if page >= 4096 && page.is_power_of_two() {
            return page;
        }
    }
    4096
}

#[cfg(test)]
pub(super) fn header_with_tensors(
    tensor_data_offset: u64,
    tensors: &[(&str, u64)],
) -> crate::gguf_ext::GgufHeader {
    use std::collections::HashMap;
    crate::gguf_ext::GgufHeader {
        version: 3,
        metadata: HashMap::new(),
        tensors: tensors
            .iter()
            .map(|(n, off)| {
                (
                    (*n).to_string(),
                    crate::gguf_ext::RawTensorInfo {
                        dtype: 0,
                        dims: vec![1],
                        offset: *off,
                    },
                )
            })
            .collect(),
        tensor_data_offset,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepseek41_engram_table_stays_out_of_device_weight_budget() {
        use crate::gguf_ext::{GgufHeader, RawTensorInfo};
        use std::collections::HashMap;
        let table = RawTensorInfo {
            dtype: 10,
            dims: vec![256, 1_000_000],
            offset: 0,
        };
        let projection = RawTensorInfo {
            dtype: 12,
            dims: vec![256, 1],
            offset: 0,
        };
        let arch = Some(Architecture::DeepSeek41);
        let host_name = "blk.7.engram_embd.weight";
        let header = GgufHeader {
            version: 3,
            metadata: HashMap::new(),
            tensors: HashMap::from([
                (host_name.into(), table.clone()),
                ("blk.7.engram_wkv.weight".into(), projection.clone()),
                ("blk.7.engram_q.weight".into(), projection.clone()),
                ("blk.7.engram_k.weight".into(), projection.clone()),
            ]),
            tensor_data_offset: 0,
        };
        let footprint = device_weight_bytes(&header, arch);
        // Packed wkv plus the two f32 norm vectors; no device table copy.
        assert_eq!(footprint.dense_lower, 144 + 2 * 256 * 4);
        assert_eq!(footprint.dense_upper, footprint.dense_lower);
        assert_eq!(footprint.experts, 0);
        assert_eq!(resident_tensor_bounds(arch, host_name, &table), (0, 0));
        // Restrict the exception to the architecture whose loader guarantees it.
        assert!(resident_tensor_bounds(Some(Architecture::DeepSeek4), host_name, &table).0 > 0);
        assert!(resident_tensor_bounds(None, host_name, &table).0 > 0);
        assert_eq!(
            resident_tensor_bounds(arch, "blk.7.engram_future.weight", &projection),
            (144, 1024)
        );
    }

    // ─── Hot-weight pinning ────────────────────────────────────────────────

    /// Device sizing follows what each loader leaves resident — quantized
    /// `QMatMul` matrices and routed experts, f32 for norms, biases, routers,
    /// dequantized tables and deepseek4's raw-dtype tensors, both bounds for
    /// a tensor no rule names — with the output head counted once as the
    /// loader keeps it.
    #[test]
    fn device_weight_bytes_follows_loader_residency() {
        use std::collections::HashMap;
        // Q4_K: 256 elements per 144-byte block.
        let q4k = |dims: Vec<usize>| crate::gguf_ext::RawTensorInfo {
            dtype: 12,
            dims,
            offset: 0,
        };
        let base = crate::gguf_ext::GgufHeader {
            version: 3,
            metadata: HashMap::new(),
            tensors: HashMap::from([
                ("token_embd.weight".to_string(), q4k(vec![256, 4])), // 1024 elems = 576 B
                ("output.weight".to_string(), q4k(vec![256, 4])),     // 576 B
                ("blk.0.attn_q.weight".to_string(), q4k(vec![256, 1])), // 256 elems = 144 B
                (
                    "blk.0.ffn_gate_exps.weight".to_string(),
                    q4k(vec![4, 64, 1]),
                ), // 144 B
                ("blk.0.ffn_up_exps.weight".to_string(), q4k(vec![4, 64, 1])),
            ]),
            tensor_data_offset: 0,
        };
        let q = Some(Architecture::Qwen3Moe);
        let llama = Some(Architecture::Llama);
        let lfm2 = Some(Architecture::Lfm2);
        let ds4 = Some(Architecture::DeepSeek4);
        const EMBD_F32: u64 = 1024 * 4;
        let fp = |h: &crate::gguf_ext::GgufHeader, a| device_weight_bytes(h, a);
        let known = |lower: u64, experts: u64| DeviceFootprint {
            dense_lower: lower,
            dense_upper: lower,
            experts,
        };

        // joshua-native loaders, CUDA/Metal: everything known and quantized.
        assert_eq!(fp(&base, q), known(576 + 576 + 144, 2 * 144));
        assert_eq!(fp(&base, llama), known(576 + 576 + 144, 2 * 144));
        // Stock loader: the embedding table is f32, the head a quantized QMatMul.
        assert_eq!(fp(&base, lfm2), known(EMBD_F32 + 576 + 144, 2 * 144));
        assert_eq!(scanned_head_bytes(&base), 576);
        assert_eq!(resident_head_bytes(&base, q), 576);

        // Tied head (no head tensor): the embedding is resident twice — as
        // the table (quantized for joshua-native, f32 for stock) and as a
        // quantized head copy.
        let mut tied = base.clone();
        tied.tensors.remove("output.weight");
        assert_eq!(scanned_head_bytes(&tied), 0);
        assert_eq!(
            resident_head_bytes(&tied, q),
            576,
            "tied head is the quantized table"
        );
        assert_eq!(fp(&tied, q).dense_lower, 576 + 144 + 576);
        assert_eq!(fp(&tied, llama), known(576 + 144 + 576, 2 * 144));
        assert_eq!(fp(&tied, lfm2), known(EMBD_F32 + 144 + 576, 2 * 144));
        // A model candle cannot load: nothing is known, the bounds span
        // quantized..f32 for every tensor (and the check never runs).
        let unknown = fp(&tied, None);
        assert_eq!(unknown.dense_lower, 576 + 144 + 576);
        assert_eq!(unknown.dense_upper, EMBD_F32 + 1024 + 576);

        // A float-dtype embedding is f32 on an accelerator for every loader.
        let mut f16_embd = tied.clone();
        f16_embd.tensors.insert(
            "token_embd.weight".to_string(),
            crate::gguf_ext::RawTensorInfo {
                dtype: 1,
                dims: vec![256, 4],
                offset: 0,
            },
        );
        // Table f32 + head copy at its on-disk f16 size (2 B/elem).
        assert_eq!(fp(&f16_embd, q), known(EMBD_F32 + 144 + 1024 * 2, 2 * 144));

        // deepseek4 decodes a raw-dtype (IQ2_XXS = 16) dense tensor to f32 on
        // the device; its compressor projections stay quantized, the
        // position vector is f32.
        let mut ds4h = base.clone();
        ds4h.tensors.insert(
            "blk.0.attn_output.weight".to_string(),
            crate::gguf_ext::RawTensorInfo {
                dtype: 16,
                dims: vec![256, 1],
                offset: 0,
            },
        );
        ds4h.tensors.insert(
            "blk.0.attn_compressor_kv.weight".to_string(),
            q4k(vec![256, 1]),
        );
        ds4h.tensors.insert(
            "blk.0.attn_compressor_ape.weight".to_string(),
            q4k(vec![256, 1]),
        );
        ds4h.tensors
            .insert("output_hc_fn.weight".to_string(), q4k(vec![256, 1]));
        assert_eq!(
            fp(&ds4h, ds4),
            known(576 + 576 + 144 + 1024 + 144 + 1024 + 144, 2 * 144),
            "IQ2_XXS dense tensor and ape vector as f32, projections quantized"
        );

        // Everything known to be dequantized is f32 in both bounds: norms,
        // biases, routers, deepseek2's split-KV halves, deepseek4's
        // hyper-connection vectors.  A tensor no rule names spans
        // quantized..f32.  Projections stay quantized.
        let mut misc = base.clone();
        for n in [
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.bias",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.attn_k_b.weight",
            "blk.0.hc_attn_base.weight",
        ] {
            misc.tensors.insert(n.to_string(), q4k(vec![256, 1])); // 144 B quantized, 1024 B f32
        }
        misc.tensors.insert(
            "blk.0.some_future_tensor.weight".to_string(),
            q4k(vec![256, 1]),
        );
        misc.tensors
            .insert("blk.0.attn_kv_b.weight".to_string(), q4k(vec![256, 1]));
        misc.tensors
            .insert("blk.0.ffn_gate_shexp.weight".to_string(), q4k(vec![256, 1]));
        let m = fp(&misc, Some(Architecture::DeepSeek2));
        assert_eq!(
            m.dense_lower,
            576 + 576 + 144 + 5 * 1024 + 144 + 2 * 144,
            "unknown tensor quantized in the lower bound"
        );
        assert_eq!(
            m.dense_upper,
            576 + 576 + 144 + 5 * 1024 + 1024 + 2 * 144,
            "unknown tensor f32 in the upper bound"
        );
        assert_eq!(tensor_stem("blk.12.attn_q.weight"), "attn_q");
        assert_eq!(tensor_stem("output.weight"), "output");
        assert_eq!(tensor_stem("blk.0.attn_q.bias"), "attn_q.bias");
        assert_eq!(tensor_stem("blk.0.ffn_up.7.weight"), "ffn_up");
        assert_eq!(
            tensor_stem("blk.0.feed_forward.w1.weight"),
            "feed_forward.w1"
        );

        // Mixtral's per-expert matrices (`ffn_gate.<i>`) are routed experts
        // and lfm2's aliases are dense QMatMuls: quantized in both bounds, so
        // a fitting model is never refused for them.
        let mut mixtral = base.clone();
        for n in [
            "blk.0.ffn_gate.3.weight",
            "blk.0.ffn_up.3.weight",
            "blk.0.ffn_down.3.weight",
        ] {
            mixtral.tensors.insert(n.to_string(), q4k(vec![256, 1]));
        }
        assert_eq!(fp(&mixtral, llama), known(576 + 576 + 144, 5 * 144));
        let mut lfm = base.clone();
        for n in [
            "blk.0.feed_forward.w1.weight",
            "blk.0.mlp.gate_proj.weight",
            "blk.0.shortconv.in_proj.weight",
            "blk.0.self_attn.out_proj.weight",
        ] {
            lfm.tensors.insert(n.to_string(), q4k(vec![256, 1]));
        }
        lfm.tensors
            .insert("blk.0.shortconv.conv.weight".to_string(), q4k(vec![256, 1])); // dequantized kernel
        assert_eq!(
            fp(&lfm, lfm2),
            known(EMBD_F32 + 576 + 144 + 4 * 144 + 1024, 2 * 144)
        );

        // LFM2: an alias head is a head (counted once, no tied copy); for
        // any other loader it is dead weight and the embedding is tied.
        for alias in [
            "lm_head.weight",
            "model.output.weight",
            "model.lm_head.weight",
        ] {
            let mut aliased = tied.clone();
            aliased.tensors.insert(alias.to_string(), q4k(vec![256, 4]));
            assert_eq!(scanned_head_bytes(&aliased), 576, "{alias}: scanned");
            assert_eq!(
                fp(&aliased, lfm2).dense_lower,
                EMBD_F32 + 144 + 576,
                "{alias}: LFM2 head"
            );
            assert_eq!(
                fp(&aliased, q).dense_lower,
                576 + 144 + 576,
                "{alias}: alias dropped, tied"
            );
        }

        // LFM2 embedding aliases: the table under `model.embed_tokens.weight`
        // is dequantized like any stock embedding and, with no head, also
        // the tied head's fallback.
        let mut lfm2_embd = tied.clone();
        lfm2_embd.tensors.remove("token_embd.weight");
        lfm2_embd
            .tensors
            .insert("model.embed_tokens.weight".to_string(), q4k(vec![256, 4]));
        assert_eq!(
            resident_head_bytes(&lfm2_embd, lfm2),
            576,
            "alias table is the tied head"
        );
        assert_eq!(fp(&lfm2_embd, lfm2).dense_lower, EMBD_F32 + 144 + 576);
        // Another loader never probes that name: a tensor no rule names
        // (quantized..f32), and no head.
        assert_eq!(resident_head_bytes(&lfm2_embd, q), 0);
        assert_eq!(fp(&lfm2_embd, q).dense_lower, 576 + 144);
        assert_eq!(fp(&lfm2_embd, q).dense_upper, EMBD_F32 + 144);

        // Two embedding names present: the lfm2 loader keeps the first it
        // can read, so exactly one table is resident — the smaller in the
        // lower bound, the larger in the upper — plus the tied head copy.
        let mut two_tables = tied.clone();
        two_tables
            .tensors
            .insert("model.embed_tokens.weight".to_string(), q4k(vec![64, 4])); // 256 elems
        let t = fp(&two_tables, lfm2);
        assert_eq!(
            t.dense_lower,
            256 * 4 + 144 + 576,
            "smaller table, f32, plus the head copy"
        );
        assert_eq!(
            t.dense_upper,
            EMBD_F32 + 144 + 576,
            "larger table, f32, plus the head copy"
        );
        // Another loader probes only token_embd.weight: the alias is an
        // unknown tensor, the table is counted once as before.
        let t = fp(&two_tables, q);
        assert_eq!(t.dense_lower, 576 + 144 + 576 + 144);
        assert_eq!(t.dense_upper, 576 + 144 + 576 + 256 * 4);

        // The MoE router is read as f32 by Joshua's native loaders (including
        // Mixtral through `llama`).
        let mut router = base.clone();
        router
            .tensors
            .insert("blk.0.ffn_gate_inp.weight".to_string(), q4k(vec![256, 1]));
        assert_eq!(fp(&router, llama), known(576 + 576 + 144 + 1024, 2 * 144));
        assert_eq!(fp(&router, q), known(576 + 576 + 144 + 1024, 2 * 144));

        // Several head names present: only one ends up resident.  Sizing
        // cannot know which read succeeds, so it keeps the largest candidate
        // — the big alias over a small (possibly unreadable) output.weight.
        let mut two = tied.clone();
        two.tensors
            .insert("output.weight".to_string(), q4k(vec![64, 4])); // 256 elems = 144 B
        two.tensors
            .insert("lm_head.weight".to_string(), q4k(vec![256, 4]));
        assert_eq!(scanned_head_bytes(&two), 144 + 576);
        assert_eq!(
            resident_head_bytes(&two, lfm2),
            576,
            "largest LFM2 candidate"
        );
        assert_eq!(fp(&two, lfm2).dense_lower, EMBD_F32 + 144 + 576);
        // Another loader: candidates are output.weight and the table fallback.
        assert_eq!(resident_head_bytes(&two, q), 576);
        assert_eq!(fp(&two, q).dense_lower, 576 + 144 + 576);
    }

    #[test]
    fn is_routed_expert_matches_moe_names() {
        for dense in [
            "token_embd.weight",
            "output.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_gate.foo.weight",
            "blk.0.ffn_gate.0.bias",
            "blk.0.ffn_gate_shexp.weight",
            "blk.0.ffn_up_shexp.weight",
            "blk.0.indexer.proj.weight",
            "blk.0.indexer_compressor_gate.weight",
            "blk.0.hc_attn_fn.weight",
        ] {
            assert!(!is_routed_expert(dense), "{dense} should be dense");
        }
        for expert in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_down_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.42.ffn_gate_exps.weight",
            "blk.0.ffn_gate.0.weight",
            "blk.0.ffn_up.0.weight",
            "blk.0.ffn_down.0.weight",
            "blk.12.ffn_down.7.weight",
        ] {
            assert!(is_routed_expert(expert), "{expert} should be an expert");
        }
    }

    #[test]
    fn mixtral_indexed_experts_counted_separately_for_host_placement() {
        use crate::placement::{
            resolve_expert_placement, DeviceProfile, ExpertPlacement, ResolvedPlacement,
        };
        use std::collections::HashMap;

        let q4k = |dims: Vec<usize>| crate::gguf_ext::RawTensorInfo {
            dtype: 12,
            dims,
            offset: 0,
        };
        let header = crate::gguf_ext::GgufHeader {
            version: 3,
            metadata: HashMap::new(),
            tensors: HashMap::from([
                ("token_embd.weight".to_string(), q4k(vec![256, 4])), // 576 B dense
                ("output.weight".to_string(), q4k(vec![256, 4])),     // 576 B dense
                ("blk.0.attn_q.weight".to_string(), q4k(vec![256, 1])), // 144 B dense
                ("blk.0.ffn_gate.0.weight".to_string(), q4k(vec![256, 10])), // 1440 B expert
                ("blk.0.ffn_up.0.weight".to_string(), q4k(vec![256, 10])), // 1440 B expert
                ("blk.0.ffn_down.0.weight".to_string(), q4k(vec![256, 10])), // 1440 B expert
            ]),
            tensor_data_offset: 0,
        };
        let fp = device_weight_bytes(&header, Some(Architecture::Llama));
        assert_eq!(fp.dense_lower, 576 + 576 + 144);
        assert_eq!(fp.dense_upper, fp.dense_lower);
        assert_eq!(fp.experts, 3 * 1440);

        let profile = DeviceProfile {
            is_cpu: false,
            dense_only: false,
            free_bytes: Some(2048), // dense fits (1296 B), dense + experts does not (5616 B)
        };
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Host, profile, fp.dense_upper, fp.experts, 0),
            ResolvedPlacement::Host
        );
        assert_eq!(
            resolve_expert_placement(ExpertPlacement::Auto, profile, fp.dense_upper, fp.experts, 0),
            ResolvedPlacement::Host
        );
    }

    #[test]
    fn weight_ranges_classifies_and_sizes_interleaved_tensors() {
        // Tensor data offset 4096; the file interleaves dense and expert
        // tensors per layer, so sizes come from offsets of the *next* tensor.
        // The expert is realistically large (5 MiB) so the dense ranges on
        // either side stay separate.
        let header = header_with_tensors(
            4096,
            &[
                ("blk.0.attn_q.weight", 0),
                ("blk.0.ffn_gate_exps.weight", 100),
                ("blk.0.ffn_norm.weight", 5 * 1024 * 1024 + 100),
                ("blk.0.ffn_up_exps.weight", 5 * 1024 * 1024 + 200),
            ],
        );
        let (dense, experts) = weight_ranges(&header, 4096 + 5 * 1024 * 1024 + 300);
        // attn_q 0..100; ffn_norm (5MiB+100)..(5MiB+200)
        assert_eq!(
            dense,
            vec![(4096, 100), (4096 + 5 * 1024 * 1024 + 100, 100)]
        );
        // gate_exps 100..(5MiB+100) and up_exps (5MiB+200)..(5MiB+300) are
        // separated by only the 100-byte norm tensor — a sub-page gap, so the
        // two expert ranges merge into one.
        assert_eq!(experts, vec![(4196, 5243080)]);
    }

    #[test]
    fn weight_ranges_merges_dense_ranges_across_small_expert_gaps() {
        // A tiny expert between two dense tensors leaves a sub-page gap, which
        // madvise/mlock would round over anyway — merge into one range.
        let header = header_with_tensors(
            0,
            &[
                ("blk.0.attn_q.weight", 0),
                ("blk.0.ffn_gate_exps.weight", 100), // 1000-byte expert
                ("blk.0.ffn_norm.weight", 1100),
            ],
        );
        let (dense, experts) = weight_ranges(&header, 1200);
        assert_eq!(dense, vec![(0, 1200)]);
        assert_eq!(experts, vec![(100, 1000)]);

        // A big expert (5 MiB) keeps the dense ranges apart.
        let header = header_with_tensors(
            0,
            &[
                ("blk.0.attn_q.weight", 0),
                ("blk.0.ffn_gate_exps.weight", 100),
                ("blk.0.ffn_norm.weight", 5 * 1024 * 1024 + 100),
            ],
        );
        let (dense, _) = weight_ranges(&header, 5 * 1024 * 1024 + 200);
        assert_eq!(dense, vec![(0, 100), (5 * 1024 * 1024 + 100, 100)]);
    }

    #[test]
    fn weight_ranges_adds_tensor_data_offset() {
        let header = header_with_tensors(
            0x1_0000,
            &[("token_embd.weight", 0), ("blk.0.ffn_down_exps.weight", 64)],
        );
        let (dense, experts) = weight_ranges(&header, 0x1_0000 + 128);
        assert_eq!(dense, vec![(0x1_0000, 64)]);
        assert_eq!(experts, vec![(0x1_0000 + 64, 64)]);
    }

    #[test]
    fn weight_ranges_merge_gap_follows_the_base_page_size() {
        // An 8 KiB expert between two dense tensors is sub-page on a 16 KiB
        // system (Apple Silicon macOS) but spans two 4 KiB pages — so the
        // same file merges into one dense range there and stays split on
        // classic 4 KiB Linux.  Either way the expert range itself is
        // classified exactly once.
        let header = header_with_tensors(
            0,
            &[
                ("blk.0.attn_q.weight", 0),
                ("blk.0.ffn_gate_exps.weight", 100), // 8 KiB expert
                ("blk.0.ffn_norm.weight", 100 + 8192),
            ],
        );
        let size = 100usize + 8192 + 100;
        let (dense_16k, experts) = weight_ranges_with_page(&header, size as u64, 16 * 1024);
        assert_eq!(
            dense_16k,
            vec![(0, size)],
            "8 KiB gap is sub-page at 16 KiB"
        );
        assert_eq!(experts, vec![(100, 8192)]);
        let (dense_4k, _) = weight_ranges_with_page(&header, size as u64, 4096);
        assert_eq!(
            dense_4k,
            vec![(0, 100), (100 + 8192, 100)],
            "an 8 KiB gap spans pages at 4 KiB"
        );
    }

    #[test]
    fn weight_ranges_merges_cleanly_at_16kib_boundaries() {
        let page = 16 * 1024;
        // Gap == 16 KiB merges into a single dense range.
        let exact_header = header_with_tensors(
            0,
            &[
                ("blk.0.attn_q.weight", 0),
                ("blk.0.ffn_gate_exps.weight", 16 * 1024),
                ("blk.0.ffn_norm.weight", 32 * 1024),
            ],
        );
        let (dense_exact, experts_exact) =
            weight_ranges_with_page(&exact_header, 48 * 1024, page);
        assert_eq!(dense_exact, vec![(0, 48 * 1024)]);
        assert_eq!(experts_exact, vec![(16 * 1024, 16 * 1024)]);

        // Gap == 16 KiB + 1 byte exceeds one 16 KiB page and stays split.
        let split_header = header_with_tensors(
            0,
            &[
                ("blk.0.attn_q.weight", 0),
                ("blk.0.ffn_gate_exps.weight", 16 * 1024),
                ("blk.0.ffn_norm.weight", 32 * 1024 + 1),
            ],
        );
        let (dense_split, experts_split) =
            weight_ranges_with_page(&split_header, 48 * 1024 + 1, page);
        assert_eq!(
            dense_split,
            vec![(0, 16 * 1024), (32 * 1024 + 1, 16 * 1024)]
        );
        assert_eq!(experts_split, vec![(16 * 1024, 16 * 1024 + 1)]);
    }

    /// The production split must merge at *base*-page granularity: that is
    /// what `madvise`/`mlock` round to, and it keeps the dense/expert
    /// classification intact even when transparent huge pages are in play.
    #[test]
    fn base_page_size_matches_the_system() {
        let page = base_page_size();
        assert!(page >= 4096 && page.is_power_of_two(), "got {page}");
        #[cfg(unix)]
        {
            let sys = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let expected = if sys >= 4096 && sys.is_power_of_two() {
                sys
            } else {
                4096
            };
            assert_eq!(page, expected);
        }
    }

    #[test]
    fn qwen4exp_residency_keeps_ple_and_raw_tok_embd_on_host() {
        use crate::gguf_ext::{GgufHeader, RawTensorInfo};
        use crate::raw_block::RawBlock;
        let arch = Some(Architecture::Qwen4Exp);
        let iq4_nl = crate::iquants::BlockIq4Nl::GGML_TYPE;
        let iq4_xs = crate::iquants::BlockIq4Xs::GGML_TYPE;
        let q8 = 8u32;
        let header = GgufHeader {
            version: 3,
            metadata: Default::default(),
            tensors: [
                (
                    "per_layer_token_embd.weight".into(),
                    RawTensorInfo {
                        dtype: iq4_nl,
                        dims: vec![160_003_584, 128],
                        offset: 0,
                    },
                ),
                (
                    "per_layer_token_embd.scale".into(),
                    RawTensorInfo {
                        dtype: 0,
                        dims: vec![1],
                        offset: 0,
                    },
                ),
                (
                    "token_embd.weight".into(),
                    RawTensorInfo {
                        dtype: iq4_nl,
                        dims: vec![248_320, 2048],
                        offset: 0,
                    },
                ),
                (
                    "blk.0.hc_attn_down_inject.weight".into(),
                    RawTensorInfo {
                        dtype: q8,
                        dims: vec![260, 8192],
                        offset: 0,
                    },
                ),
                (
                    "blk.0.attn_qkv_gate.weight".into(),
                    RawTensorInfo {
                        dtype: q8,
                        dims: vec![12288, 2048],
                        offset: 0,
                    },
                ),
                (
                    "blk.0.ssm_beta_alpha.weight".into(),
                    RawTensorInfo {
                        dtype: q8,
                        dims: vec![64, 2048],
                        offset: 0,
                    },
                ),
                (
                    "blk.0.ffn_gate_exps.weight".into(),
                    RawTensorInfo {
                        dtype: iq4_xs,
                        dims: vec![256, 512, 2048],
                        offset: 0,
                    },
                ),
            ]
            .into_iter()
            .collect(),
            tensor_data_offset: 0,
        };
        assert_eq!(
            resident_tensor_bounds(
                arch,
                "per_layer_token_embd.weight",
                &header.tensors["per_layer_token_embd.weight"]
            ),
            (0, 0),
            "PLE table must stay on host (0 VRAM bytes)"
        );
        assert_eq!(
            resident_tensor_bounds(
                arch,
                "token_embd.weight",
                &header.tensors["token_embd.weight"]
            ),
            (0, 0),
            "raw-dtype token_embd stays on host (0 VRAM bytes)"
        );
        for stem in [
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.attn_qkv_gate.weight",
            "blk.0.ssm_beta_alpha.weight",
        ] {
            let (lo, hi) = resident_tensor_bounds(arch, stem, &header.tensors[stem]);
            assert_eq!(lo, hi, "{stem} must have known quantized residency");
            assert!(lo > 0);
        }
        assert!(
            has_raw_routed_experts(&header),
            "IQ4_XS routed experts must force host expert placement on accelerators"
        );
    }
}
