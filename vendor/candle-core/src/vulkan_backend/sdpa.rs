//! Fused Vulkan FlashAttention / SDPA compute kernels (WGSL → SPIR-V via `naga`).
//!
//! - `k_sdpa_decode_{f32,f16,q8}`: single-pass decode (`seq_total <= 512`, 1 workgroup
//!   per query head) with subgroup-reduced `Q·K^T` and online softmax.
//! - `k_sdpa_decode_split_{f32,f16,q8}` + `k_sdpa_decode_combine_f32`: split-K
//!   FlashDecoding (`seq_total > 512`), reusing [`VulkanSplitScratch`] stored
//!   per layer on `SeqKvCache`.
//! - `k_sdpa_prefill_{f32,f16,q8}`: FlashAttention-2 (`Br = 32, Bc = 32, Bd = 32`)
//!   tiled online softmax with optional causal masking (`k_pos <= past + q_row`).
//!   Uses 2-row × 4-col register blocking (`WG = 128`) for `dv <= 128` to double
//!   `K`/`V` shared-memory reuse, portable workgroup `row_red` row reductions
//!   (no subgroup shuffle dependency), and a branchless fast path for fully
//!   unmasked interior `k0` tiles.
//! - `k_kv_append_f16` / `k_cast_f32_to_f16_clamped`: NaN-preserving clamp to
//!   `±65504` and packed F16 conversion via `pack2x16float`.
//! - `k_kv_append_q8` / `k_kv_dequant_q8_f32`: portable per-block int8 KV cache
//!   quantization (with `f32` scales, matching `kv_compress::Q8_BLOCK = 32`).
//!   Aligned rows (`dim % 4 == 0 && dst_off % 4 == 0`) write packed `u32` words
//!   without atomics; unaligned rows use portable CAS byte updates so odd head
//!   dimensions (e.g. `d = 65`) are completely race-free.
//!
//! F16 and Q8 KV variants read packed `u32` words via `unpack2x16float` or
//! signed-byte extraction with F32 accumulation so they work on every Vulkan
//! 1.1+ GPU without requiring `shader_float16` or `storageBuffer16BitAccess`.
//!
//! Shared memory stays at `<= 13 KiB` across all kernels so every Vulkan 1.1+
//! device fits within the guaranteed `16 KiB` minimum.  Decode subgroup kernels
//! use `subgroupAdd` / `subgroupMax` and `@builtin(subgroup_*)` natively without
//! `enable subgroups;` (matching `k_qgemv_agx` for `naga 27`).

use super::fusions::WGSL_CLAMP_F16_FN;
use super::kernels::{wgsl_to_spirv, Buf, Push};
use super::{DeviceId, VulkanDevice, VulkanStorage};
use crate::{DType, Error, Result};

/// Maximum head dimension (`dk` or `dv`) supported by the fused SDPA kernels.
pub const SDPA_MAX_HEAD_DIM: usize = 256;

/// Sequence-length threshold above which decode switches to split-K FlashDecoding.
pub const SDPA_SPLIT_THRESHOLD: usize = 512;

/// Workgroup size of the decode and combine kernels.
const DECODE_WG: usize = 64;

/// Maximum split count produced by [`sdpa_decode_splits`].
const MAX_SPLITS: usize = 32;

/// Storage format specialization for SDPA WGSL emitters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvFmt {
    F32,
    F16,
    Q8,
}

impl KvFmt {
    fn tag(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8 => "q8",
        }
    }
}

/// Reusable device scratch buffers for split-K FlashDecoding (`seq_total > 512`).
pub struct VulkanSplitScratch {
    device_id: DeviceId,
    /// `[n_head * n_splits * 2]` f32 storing `(max, sum_exp)` per `(head, split)`.
    ml: VulkanStorage,
    /// `[n_head * n_splits * dv]` f32 storing unnormalized weighted `V` sums.
    v: VulkanStorage,
    ml_cap: usize,
    v_cap: usize,
}

impl VulkanSplitScratch {
    /// Current element capacities `(ml_cap, v_cap)` of the cached scratch buffers.
    pub fn caps(&self) -> (usize, usize) {
        (self.ml_cap, self.v_cap)
    }
}

/// Whether fused Vulkan SDPA is enabled (default `true`; `JOSHUA_VULKAN_SDPA=0` disables it).
pub fn sdpa_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("JOSHUA_VULKAN_SDPA") {
        Ok(s) => !(s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("off")),
        Err(_) => true,
    })
}

/// Split count for decode: `1` for `seq_total <= 512`, otherwise `2..=32`
/// scaled to occupy the GPU without producing empty splits.
pub fn sdpa_decode_splits(n_head: usize, seq_total: usize) -> usize {
    if seq_total <= SDPA_SPLIT_THRESHOLD {
        1
    } else {
        256usize
            .div_ceil(n_head.max(1))
            .clamp(2, MAX_SPLITS)
            .min(seq_total.div_ceil(64))
            .max(2)
    }
}

fn split_scratch_lens(n_head: usize, n_splits: usize, dv: usize) -> Result<(usize, usize)> {
    let ml = n_head
        .checked_mul(n_splits)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| Error::Msg("vulkan sdpa: split scratch ml size overflow".into()))?;
    let v = n_head
        .checked_mul(n_splits)
        .and_then(|v| v.checked_mul(dv))
        .ok_or_else(|| Error::Msg("vulkan sdpa: split scratch v size overflow".into()))?;
    Ok((ml.max(2), v.max(1)))
}

fn ensure_split_scratch<'a>(
    dev: &VulkanDevice,
    scratch: &'a mut Option<VulkanSplitScratch>,
    n_head: usize,
    n_splits: usize,
    dv: usize,
) -> Result<&'a mut VulkanSplitScratch> {
    let (need_ml, need_v) = split_scratch_lens(n_head, n_splits, dv)?;
    let device_id = dev.id();
    let reuse = scratch.as_ref().is_some_and(|s| {
        s.device_id == device_id && s.ml_cap >= need_ml && s.v_cap >= need_v
    });
    if !reuse {
        let (old_ml, old_v) = scratch
            .as_ref()
            .filter(|s| s.device_id == device_id)
            .map_or((0, 0), |s| (s.ml_cap, s.v_cap));
        let ml_cap = need_ml.max(old_ml);
        let v_cap = need_v.max(old_v);
        // Allocate both buffers before replacing `*scratch` so an error keeps
        // any previously cached scratch intact.
        let ml = dev.alloc(DType::F32, ml_cap)?;
        let v = dev.alloc(DType::F32, v_cap)?;
        *scratch = Some(VulkanSplitScratch {
            device_id,
            ml,
            v,
            ml_cap,
            v_cap,
        });
    }
    Ok(scratch.as_mut().expect("scratch initialized"))
}

fn check_buf(
    label: &str,
    name: &str,
    s: &VulkanStorage,
    expected_dtype: DType,
    off: usize,
    need: usize,
) -> Result<Buf> {
    if s.dtype != expected_dtype {
        return Err(Error::Msg(format!(
            "vulkan {label}: {name} must be {expected_dtype:?}, got {:?}",
            s.dtype
        )));
    }
    let buf = s.buf();
    if buf.byte_off != 0 {
        return Err(Error::Msg(format!(
            "vulkan {label}: {name} has non-zero sub-alignment byte_off {}",
            buf.byte_off
        )));
    }
    let end = off
        .checked_add(need)
        .ok_or_else(|| Error::Msg(format!("vulkan {label}: {name} element offset overflow")))?;
    let elem_bytes = expected_dtype.size_in_bytes() as u64;
    let raw_bytes = (end as u64).checked_mul(elem_bytes).ok_or_else(|| {
        Error::Msg(format!("vulkan {label}: {name} byte size overflow"))
    })?;
    // Packed F16 and U8 shaders read `array<u32>` words, so ensure the backing
    // buffer covers the rounded-up u32 word count (guaranteed by `VulkanDevice::alloc`).
    let req_bytes = if matches!(expected_dtype, DType::F16 | DType::U8) {
        raw_bytes.div_ceil(4) * 4
    } else {
        raw_bytes
    };
    if end > s.numel || req_bytes > buf.bytes {
        return Err(Error::Msg(format!(
            "vulkan {label}: {name} range [{off}..{end}) out of bounds (numel={}, bytes={})",
            s.numel, buf.bytes
        )));
    }
    Ok(buf)
}

fn check_f32_buf(
    label: &str,
    name: &str,
    s: &VulkanStorage,
    off: usize,
    need: usize,
) -> Result<Buf> {
    check_buf(label, name, s, DType::F32, off, need)
}

fn check_kv_dtype(label: &str, k_buf: &VulkanStorage, v_buf: &VulkanStorage) -> Result<DType> {
    if k_buf.dtype != v_buf.dtype || !matches!(k_buf.dtype, DType::F32 | DType::F16) {
        return Err(Error::Msg(format!(
            "vulkan {label}: k and v must have matching F32 or F16 dtype, got k={:?}, v={:?}",
            k_buf.dtype, v_buf.dtype
        )));
    }
    Ok(k_buf.dtype)
}

fn validate_q8_params(label: &str, dk: usize, dv: usize, k_nb: usize, v_nb: usize) -> Result<()> {
    if k_nb == 0 || v_nb == 0 || dk % k_nb != 0 || dv % v_nb != 0 {
        return Err(Error::Msg(format!(
            "vulkan {label}: invalid Q8 block counts (dk={dk}, k_nb={k_nb}, dv={dv}, v_nb={v_nb})"
        )));
    }
    Ok(())
}

/// Shared WGSL helpers for signed-int8 extraction from packed `array<u32>`.
const WGSL_I8_HELPERS: &str = r#"
fn unpack_i8x4(w: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(bitcast<i32>(w << 24u) >> 24u),
        f32(bitcast<i32>(w << 16u) >> 24u),
        f32(bitcast<i32>(w << 8u) >> 24u),
        f32(bitcast<i32>(w) >> 24u),
    );
}

fn load_i8_word(word: u32, byte_idx: u32) -> f32 {
    let shift = (byte_idx & 3u) * 8u;
    let b = (word >> shift) & 0xFFu;
    return f32(bitcast<i32>(b << 24u) >> 24u);
}
"#;

fn wgsl_decode_reduce_helpers() -> &'static str {
    r#"
fn wg_reduce_max(val: f32, sg_size: u32, sg_lane: u32, sg_id: u32) -> f32 {
    let sg_max = subgroupMax(val);
    if (sg_size >= WG) {
        return sg_max;
    }
    if (sg_lane == 0u) {
        red[sg_id] = sg_max;
    }
    workgroupBarrier();
    let n_sg = (WG + sg_size - 1u) / sg_size;
    var acc = red[0];
    for (var i = 1u; i < n_sg; i++) {
        acc = max(acc, red[i]);
    }
    workgroupBarrier();
    return acc;
}

fn wg_reduce_sum(val: f32, sg_size: u32, sg_lane: u32, sg_id: u32) -> f32 {
    let sg_sum = subgroupAdd(val);
    if (sg_size >= WG) {
        return sg_sum;
    }
    if (sg_lane == 0u) {
        red[sg_id] = sg_sum;
    }
    workgroupBarrier();
    let n_sg = (WG + sg_size - 1u) / sg_size;
    var acc = 0.0;
    for (var i = 0u; i < n_sg; i++) {
        acc += red[i];
    }
    workgroupBarrier();
    return acc;
}
"#
}

/// WGSL source for `k_sdpa_decode_{f32,f16}` (`split = false`) or
/// `k_sdpa_decode_split_{f32,f16}` (`split = true`).
pub fn k_sdpa_decode_wgsl(split: bool, kv_f16: bool) -> String {
    k_sdpa_decode_wgsl_fmt(split, if kv_f16 { KvFmt::F16 } else { KvFmt::F32 })
}

/// WGSL source for `k_sdpa_decode_q8` (`split = false`) or
/// `k_sdpa_decode_split_q8` (`split = true`).
pub fn k_sdpa_decode_q8_wgsl(split: bool) -> String {
    k_sdpa_decode_wgsl_fmt(split, KvFmt::Q8)
}

fn k_sdpa_decode_wgsl_fmt(split: bool, fmt: KvFmt) -> String {
    let (pc_fields, kv_bindings, out_bindings) = match fmt {
        KvFmt::F32 | KvFmt::F16 => {
            let kv_ty = if fmt == KvFmt::F16 { "u32" } else { "f32" };
            let out_b = if split {
                "@group(0) @binding(3) var<storage, read_write> ML: array<f32>;\n@group(0) @binding(4) var<storage, read_write> PV: array<f32>;"
            } else {
                "@group(0) @binding(3) var<storage, read_write> O: array<f32>;"
            };
            (
                r#"    n_head: u32,
    n_kv: u32,
    seq_total: u32,
    cap: u32,
    dk: u32,
    dv: u32,
    n_splits: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    scale: f32,"#,
                format!(
                    "@group(0) @binding(1) var<storage, read> K: array<{kv_ty}>;\n@group(0) @binding(2) var<storage, read> V: array<{kv_ty}>;"
                ),
                out_b,
            )
        }
        KvFmt::Q8 => {
            let out_b = if split {
                "@group(0) @binding(5) var<storage, read_write> ML: array<f32>;\n@group(0) @binding(6) var<storage, read_write> PV: array<f32>;"
            } else {
                "@group(0) @binding(5) var<storage, read_write> O: array<f32>;"
            };
            (
                r#"    n_head: u32,
    n_kv: u32,
    seq_total: u32,
    cap: u32,
    dk: u32,
    dv: u32,
    n_splits: u32,
    k_nb: u32,
    v_nb: u32,
    q_off: u32,
    k_off: u32,
    ks_off: u32,
    v_off: u32,
    vs_off: u32,
    scale: f32,"#,
                "@group(0) @binding(1) var<storage, read> K: array<u32>;\n@group(0) @binding(2) var<storage, read> KS: array<f32>;\n@group(0) @binding(3) var<storage, read> V: array<u32>;\n@group(0) @binding(4) var<storage, read> VS: array<f32>;".to_string(),
                out_b,
            )
        }
    };
    let kv_helpers = match fmt {
        KvFmt::F32 => "".to_string(),
        KvFmt::F16 => r#"
fn load_k(idx: u32) -> f32 {
    let p = unpack2x16float(K[idx >> 1u]);
    return select(p.x, p.y, (idx & 1u) != 0u);
}

fn load_v(idx: u32) -> f32 {
    let p = unpack2x16float(V[idx >> 1u]);
    return select(p.x, p.y, (idx & 1u) != 0u);
}
"#
        .to_string(),
        KvFmt::Q8 => format!(
            "{WGSL_I8_HELPERS}\nfn load_k_q8(byte_idx: u32, ks_base: u32, d: u32, k_blk: u32) -> f32 {{\n    return load_i8_word(K[byte_idx >> 2u], byte_idx) * KS[ks_base + d / k_blk];\n}}\n\nfn load_v_q8(byte_idx: u32, vs_base: u32, d: u32, v_blk: u32) -> f32 {{\n    return load_i8_word(V[byte_idx >> 2u], byte_idx) * VS[vs_base + d / v_blk];\n}}\n"
        ),
    };
    let extra_setup = match fmt {
        KvFmt::F32 => "".to_string(),
        KvFmt::F16 => "    let even_k = ((pc.dk | pc.k_off) & 1u) == 0u;\n    let even_v = ((pc.dv | pc.v_off) & 1u) == 0u;\n".to_string(),
        KvFmt::Q8 => r#"    let k_blk = pc.dk / pc.k_nb;
    let v_blk = pc.dv / pc.v_nb;
    let ks_head = pc.ks_off + kv_h * pc.cap * pc.k_nb;
    let vs_head = pc.vs_off + kv_h * pc.cap * pc.v_nb;
    let fast_k4 = (((pc.dk | pc.k_off | k_blk) & 3u) == 0u);
    let fast_v4 = (((pc.dv | pc.v_off | v_blk) & 3u) == 0u);
"#
        .to_string(),
    };
    let d_lanes = match fmt {
        KvFmt::F32 | KvFmt::Q8 => r#"let d0 = tid;
    let d1 = tid + WG;
    let d2 = tid + 2u * WG;
    let d3 = tid + 3u * WG;"#,
        KvFmt::F16 => r#"let d0 = tid << 1u;
    let d1 = d0 + 1u;
    let d2 = d0 + 2u * WG;
    let d3 = d2 + 1u;"#,
    };
    let qk_dot_loop = match fmt {
        KvFmt::F32 => r#"for (var d = sg_lane; d < pc.dk; d += sg_size) {
                partial = fma(q_sh[d], K[kb + d], partial);
            }"#,
        KvFmt::F16 => r#"if (even_k) {
                let kb2 = kb >> 1u;
                let dk2 = pc.dk >> 1u;
                for (var d2 = sg_lane; d2 < dk2; d2 += sg_size) {
                    let kv2 = unpack2x16float(K[kb2 + d2]);
                    let d = d2 << 1u;
                    partial = fma(q_sh[d], kv2.x, partial);
                    partial = fma(q_sh[d + 1u], kv2.y, partial);
                }
            } else {
                for (var d = sg_lane; d < pc.dk; d += sg_size) {
                    partial = fma(q_sh[d], load_k(kb + d), partial);
                }
            }"#,
        KvFmt::Q8 => r#"let ksb = ks_head + (t0 + ti) * pc.k_nb;
            if (fast_k4) {
                let kb4 = kb >> 2u;
                let dk4 = pc.dk >> 2u;
                let kblk4 = k_blk >> 2u;
                for (var d4 = sg_lane; d4 < dk4; d4 += sg_size) {
                    let kv4 = unpack_i8x4(K[kb4 + d4]) * KS[ksb + d4 / kblk4];
                    let d = d4 << 2u;
                    partial = fma(q_sh[d], kv4.x, partial);
                    partial = fma(q_sh[d + 1u], kv4.y, partial);
                    partial = fma(q_sh[d + 2u], kv4.z, partial);
                    partial = fma(q_sh[d + 3u], kv4.w, partial);
                }
            } else {
                for (var d = sg_lane; d < pc.dk; d += sg_size) {
                    partial = fma(q_sh[d], load_k_q8(kb + d, ksb, d, k_blk), partial);
                }
            }"#,
    };
    let v_acc_body = match fmt {
        KvFmt::F32 => r#"if (d0 < pc.dv) { acc0 = fma(p, V[vb + d0], acc0); }
                if (d1 < pc.dv) { acc1 = fma(p, V[vb + d1], acc1); }
                if (d2 < pc.dv) { acc2 = fma(p, V[vb + d2], acc2); }
                if (d3 < pc.dv) { acc3 = fma(p, V[vb + d3], acc3); }"#,
        KvFmt::F16 => r#"if (even_v) {
                    let vb2 = vb >> 1u;
                    if (d0 < pc.dv) {
                        let vv01 = unpack2x16float(V[vb2 + tid]);
                        acc0 = fma(p, vv01.x, acc0);
                        acc1 = fma(p, vv01.y, acc1);
                    }
                    if (d2 < pc.dv) {
                        let vv23 = unpack2x16float(V[vb2 + tid + WG]);
                        acc2 = fma(p, vv23.x, acc2);
                        acc3 = fma(p, vv23.y, acc3);
                    }
                } else {
                    if (d0 < pc.dv) { acc0 = fma(p, load_v(vb + d0), acc0); }
                    if (d1 < pc.dv) { acc1 = fma(p, load_v(vb + d1), acc1); }
                    if (d2 < pc.dv) { acc2 = fma(p, load_v(vb + d2), acc2); }
                    if (d3 < pc.dv) { acc3 = fma(p, load_v(vb + d3), acc3); }
                }"#,
        KvFmt::Q8 => r#"let vsb = vs_head + (t0 + ti) * pc.v_nb;
                if (fast_v4) {
                    let vb4 = vb >> 2u;
                    let widx = tid >> 2u;
                    let lane4 = tid & 3u;
                    let vblk4 = v_blk >> 2u;
                    if (d0 < pc.dv) {
                        let b0 = ((V[vb4 + widx] >> (lane4 * 8u)) & 0xFFu);
                        acc0 = fma(p, f32(bitcast<i32>(b0 << 24u) >> 24u) * VS[vsb + widx / vblk4], acc0);
                    }
                    if (d1 < pc.dv) {
                        let w1 = widx + (WG >> 2u);
                        let b1 = ((V[vb4 + w1] >> (lane4 * 8u)) & 0xFFu);
                        acc1 = fma(p, f32(bitcast<i32>(b1 << 24u) >> 24u) * VS[vsb + w1 / vblk4], acc1);
                    }
                    if (d2 < pc.dv) {
                        let w2 = widx + (WG >> 1u);
                        let b2 = ((V[vb4 + w2] >> (lane4 * 8u)) & 0xFFu);
                        acc2 = fma(p, f32(bitcast<i32>(b2 << 24u) >> 24u) * VS[vsb + w2 / vblk4], acc2);
                    }
                    if (d3 < pc.dv) {
                        let w3 = widx + 3u * (WG >> 2u);
                        let b3 = ((V[vb4 + w3] >> (lane4 * 8u)) & 0xFFu);
                        acc3 = fma(p, f32(bitcast<i32>(b3 << 24u) >> 24u) * VS[vsb + w3 / vblk4], acc3);
                    }
                } else {
                    if (d0 < pc.dv) { acc0 = fma(p, load_v_q8(vb + d0, vsb, d0, v_blk), acc0); }
                    if (d1 < pc.dv) { acc1 = fma(p, load_v_q8(vb + d1, vsb, d1, v_blk), acc1); }
                    if (d2 < pc.dv) { acc2 = fma(p, load_v_q8(vb + d2, vsb, d2, v_blk), acc2); }
                    if (d3 < pc.dv) { acc3 = fma(p, load_v_q8(vb + d3, vsb, d3, v_blk), acc3); }
                }"#,
    };
    let range_init = if split {
        r#"let chunk = (pc.seq_total + pc.n_splits - 1u) / pc.n_splits;
    let t_start = s * chunk;
    let t_end = min(t_start + chunk, pc.seq_total);"#
    } else {
        r#"let t_start = 0u;
    let t_end = pc.seq_total;"#
    };
    let epilogue = if split {
        r#"let ml_base = (h * pc.n_splits + s) * 2u;
    if (tid == 0u) {
        ML[ml_base] = m_cur;
        ML[ml_base + 1u] = l_cur;
    }
    let pv_base = (h * pc.n_splits + s) * pc.dv;
    if (d0 < pc.dv) { PV[pv_base + d0] = acc0; }
    if (d1 < pc.dv) { PV[pv_base + d1] = acc1; }
    if (d2 < pc.dv) { PV[pv_base + d2] = acc2; }
    if (d3 < pc.dv) { PV[pv_base + d3] = acc3; }"#
    } else {
        r#"var inv_l = 0.0;
    if (l_cur > 0.0) {
        inv_l = 1.0 / l_cur;
    }
    let o_base = h * pc.dv;
    if (d0 < pc.dv) { O[o_base + d0] = acc0 * inv_l; }
    if (d1 < pc.dv) { O[o_base + d1] = acc1 * inv_l; }
    if (d2 < pc.dv) { O[o_base + d2] = acc2 * inv_l; }
    if (d3 < pc.dv) { O[o_base + d3] = acc3 * inv_l; }"#
    };
    let helpers = wgsl_decode_reduce_helpers();
    format!(
        r#"
struct PC {{
{pc_fields}
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> Q: array<f32>;
{kv_bindings}
{out_bindings}
const WG: u32 = {DECODE_WG}u;
const TILE: u32 = {DECODE_WG}u;
const NEG_INF: f32 = -3.4028234663852886e38;
var<workgroup> q_sh: array<f32, {SDPA_MAX_HEAD_DIM}>;
var<workgroup> scores: array<f32, {DECODE_WG}>;
var<workgroup> red: array<f32, {DECODE_WG}>;
{kv_helpers}{helpers}
@compute @workgroup_size({DECODE_WG}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
) {{
    let tid = lid.x;
    let h = wid.x;
    let s = wid.y;
    let rep = pc.n_head / pc.n_kv;
    let kv_h = h / rep;
    let q_base = pc.q_off + h * pc.dk;
    let k_base = pc.k_off + kv_h * pc.cap * pc.dk;
    let v_base = pc.v_off + kv_h * pc.cap * pc.dv;
    for (var d = tid; d < pc.dk; d += WG) {{
        q_sh[d] = Q[q_base + d];
    }}
    workgroupBarrier();

    {range_init}
    let n_sg = (WG + sg_size - 1u) / sg_size;
{extra_setup}    {d_lanes}
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    var m_cur = NEG_INF;
    var l_cur = 0.0;

    for (var t0 = t_start; t0 < t_end; t0 += TILE) {{
        let tile_len = min(TILE, t_end - t0);
        // Subgroup-uniform loop: every lane in a subgroup shares `sg_id`, `tile_len`, and `n_sg`.
        for (var ti = sg_id; ti < tile_len; ti += n_sg) {{
            let kb = k_base + (t0 + ti) * pc.dk;
            var partial = 0.0;
            {qk_dot_loop}
            let dot = subgroupAdd(partial) * pc.scale;
            if (sg_lane == 0u) {{
                scores[ti] = dot;
            }}
        }}
        workgroupBarrier();

        var local_s = NEG_INF;
        if (tid < tile_len) {{
            local_s = scores[tid];
        }}
        let tile_max = wg_reduce_max(local_s, sg_size, sg_lane, sg_id);
        let new_m = max(m_cur, tile_max);
        let has_prev = m_cur > NEG_INF;
        let has_new = new_m > NEG_INF;
        var alpha = 0.0;
        if (has_prev && has_new) {{
            alpha = exp(m_cur - new_m);
        }}
        var p_local = 0.0;
        if (tid < tile_len) {{
            if (has_new) {{
                p_local = exp(local_s - new_m);
            }}
            scores[tid] = p_local;
        }}
        let tile_l = wg_reduce_sum(p_local, sg_size, sg_lane, sg_id);
        // Ensure `scores` writes are visible across all lanes even when `sg_size >= WG`.
        workgroupBarrier();

        l_cur = fma(l_cur, alpha, tile_l);
        m_cur = new_m;
        acc0 *= alpha;
        acc1 *= alpha;
        acc2 *= alpha;
        acc3 *= alpha;
        if (has_new) {{
            for (var ti = 0u; ti < tile_len; ti++) {{
                let p = scores[ti];
                let vb = v_base + (t0 + ti) * pc.dv;
                {v_acc_body}
            }}
        }}
        workgroupBarrier();
    }}

    {epilogue}
}}
"#
    )
}

/// WGSL source for `k_sdpa_decode_combine_f32`: reduces split-K partial `(m, l, pv)`
/// rows into the final normalized output `O[h, d]`.
pub fn k_sdpa_decode_combine_wgsl() -> String {
    format!(
        r#"
struct PC {{
    n_head: u32,
    n_splits: u32,
    dv: u32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> ML: array<f32>;
@group(0) @binding(1) var<storage, read> PV: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
const WG: u32 = {DECODE_WG}u;
const NEG_INF: f32 = -3.4028234663852886e38;
var<workgroup> w_sh: array<f32, {DECODE_WG}>;
@compute @workgroup_size({DECODE_WG}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let h = wid.x;
    let ml_head = h * pc.n_splits * 2u;
    var m_global = NEG_INF;
    for (var s = 0u; s < pc.n_splits; s++) {{
        let m_s = ML[ml_head + s * 2u];
        let l_s = ML[ml_head + s * 2u + 1u];
        if (l_s > 0.0) {{
            m_global = max(m_global, m_s);
        }}
    }}
    if (tid < pc.n_splits) {{
        let m_s = ML[ml_head + tid * 2u];
        let l_s = ML[ml_head + tid * 2u + 1u];
        var w = 0.0;
        if (l_s > 0.0 && m_global > NEG_INF) {{
            w = exp(m_s - m_global);
        }}
        w_sh[tid] = w;
    }}
    workgroupBarrier();
    var l_global = 0.0;
    for (var s = 0u; s < pc.n_splits; s++) {{
        let l_s = ML[ml_head + s * 2u + 1u];
        l_global = fma(l_s, w_sh[s], l_global);
    }}
    var inv_l = 0.0;
    if (l_global > 0.0) {{
        inv_l = 1.0 / l_global;
    }}
    let pv_head = h * pc.n_splits * pc.dv;
    let o_base = h * pc.dv;
    for (var d = tid; d < pc.dv; d += WG) {{
        var acc = 0.0;
        for (var s = 0u; s < pc.n_splits; s++) {{
            acc = fma(PV[pv_head + s * pc.dv + d], w_sh[s], acc);
        }}
        O[o_base + d] = acc * inv_l;
    }}
}}
"#
    )
}

/// WGSL source for `k_sdpa_prefill_{f32,f16}` (portable workgroup reduction).
pub fn k_sdpa_prefill_wgsl(n_chunks: usize, kv_f16: bool) -> String {
    k_sdpa_prefill_wgsl_fmt(n_chunks, if kv_f16 { KvFmt::F16 } else { KvFmt::F32 })
}

/// WGSL source for `k_sdpa_prefill_q8` (portable workgroup reduction).
pub fn k_sdpa_prefill_q8_wgsl(n_chunks: usize) -> String {
    k_sdpa_prefill_wgsl_fmt(n_chunks, KvFmt::Q8)
}

fn prefill_wg_size(n_chunks: usize) -> usize {
    if n_chunks <= 4 {
        128
    } else {
        256
    }
}

/// Shared FlashAttention-2 prefill emitter (`Br = 32, Bc = 32, Bd = 32`) across
/// `F32`, `F16`, and `Q8` KV storage formats.
///
/// - For `n_chunks <= 4` (`dv <= 128`): 2-row × 4-col register blocking (`WG = 128`)
///   so every `K`/`V` shared-memory load serves 2 query rows (`r0` and `r0 + 16`).
/// - For `n_chunks > 4` (`dv = 192, 256`): 1-row × 4-col (`WG = 256`) to keep
///   register pressure low.
/// - Uses portable workgroup `row_red` reductions with `lid.x` indexing so row
///   reductions never depend on driver-specific subgroup lane ordering.
fn k_sdpa_prefill_wgsl_fmt(n_chunks: usize, fmt: KvFmt) -> String {
    assert!((1..=8).contains(&n_chunks), "n_chunks must be in 1..=8, got {n_chunks}");
    let two_row = n_chunks <= 4;
    let wg = prefill_wg_size(n_chunks);
    let wg_u = wg as u32;

    let (pc_fields, kv_bindings, out_binding) = match fmt {
        KvFmt::F32 | KvFmt::F16 => {
            let kv_ty = if fmt == KvFmt::F16 { "u32" } else { "f32" };
            (
                r#"    batch: u32,
    n_head: u32,
    n_kv: u32,
    seq_len: u32,
    past: u32,
    cap: u32,
    dk: u32,
    dv: u32,
    causal: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    scale: f32,"#,
                format!(
                    "@group(0) @binding(1) var<storage, read> K: array<{kv_ty}>;\n@group(0) @binding(2) var<storage, read> V: array<{kv_ty}>;"
                ),
                "@group(0) @binding(3) var<storage, read_write> O: array<f32>;",
            )
        }
        KvFmt::Q8 => (
            r#"    batch: u32,
    n_head: u32,
    n_kv: u32,
    seq_len: u32,
    past: u32,
    cap: u32,
    dk: u32,
    dv: u32,
    k_nb: u32,
    v_nb: u32,
    causal: u32,
    q_off: u32,
    k_off: u32,
    ks_off: u32,
    v_off: u32,
    vs_off: u32,
    scale: f32,"#,
            "@group(0) @binding(1) var<storage, read> K: array<u32>;\n@group(0) @binding(2) var<storage, read> KS: array<f32>;\n@group(0) @binding(3) var<storage, read> V: array<u32>;\n@group(0) @binding(4) var<storage, read> VS: array<f32>;".to_string(),
            "@group(0) @binding(5) var<storage, read_write> O: array<f32>;",
        ),
    };

    let kv_helpers = match fmt {
        KvFmt::F32 => "".to_string(),
        KvFmt::F16 => r#"
fn load_k(idx: u32) -> f32 {
    let p = unpack2x16float(K[idx >> 1u]);
    return select(p.x, p.y, (idx & 1u) != 0u);
}

fn load_v(idx: u32) -> f32 {
    let p = unpack2x16float(V[idx >> 1u]);
    return select(p.x, p.y, (idx & 1u) != 0u);
}
"#
        .to_string(),
        KvFmt::Q8 => format!(
            "{WGSL_I8_HELPERS}\nfn load_k_q8(byte_idx: u32, ks_row: u32, d: u32, k_blk: u32) -> f32 {{\n    return load_i8_word(K[byte_idx >> 2u], byte_idx) * KS[ks_row + d / k_blk];\n}}\n\nfn load_v_q8(byte_idx: u32, vs_row: u32, d: u32, v_blk: u32) -> f32 {{\n    return load_i8_word(V[byte_idx >> 2u], byte_idx) * VS[vs_row + d / v_blk];\n}}\n"
        ),
    };

    let row_red_decl = "var<workgroup> row_red: array<f32, 256>;\n";

    let extra_flags = match fmt {
        KvFmt::F32 => "".to_string(),
        KvFmt::F16 => "    let even_k = ((pc.dk | pc.k_off) & 1u) == 0u;\n    let even_v = ((pc.dv | pc.v_off) & 1u) == 0u;\n".to_string(),
        KvFmt::Q8 => r#"    let k_blk = pc.dk / pc.k_nb;
    let v_blk = pc.dv / pc.v_nb;
    let ks_base = pc.ks_off + ((b * pc.n_kv + kv_h) * pc.cap) * pc.k_nb;
    let vs_base = pc.vs_off + ((b * pc.n_kv + kv_h) * pc.cap) * pc.v_nb;
    let fast_k4 = (((pc.dk | pc.k_off | k_blk) & 3u) == 0u);
    let fast_v4 = (((pc.dv | pc.v_off | v_blk) & 3u) == 0u);
"#
        .to_string(),
    };

    let qk_load_tile = match fmt {
        KvFmt::F32 => format!(
            r#"            for (var i = tid; i < 1024u; i += {wg_u}u) {{
                let qr = i >> 5u;
                let qd = i & 31u;
                let gq = q0 + qr;
                let gd = d0 + qd;
                var qv = 0.0;
                if (gq < pc.seq_len && gd < pc.dk) {{
                    qv = Q[q_base + gq * pc.dk + gd];
                }}
                A_sh[i] = qv;

                let gk = k0 + qr;
                var kv = 0.0;
                if (gk < k_total && gd < pc.dk) {{
                    kv = K[k_base + gk * pc.dk + gd];
                }}
                B_sh[i] = kv;
            }}"#
        ),
        KvFmt::F16 => format!(
            r#"            for (var i = tid; i < 1024u; i += {wg_u}u) {{
                let qr = i >> 5u;
                let qd = i & 31u;
                let gq = q0 + qr;
                let gd = d0 + qd;
                var qv = 0.0;
                if (gq < pc.seq_len && gd < pc.dk) {{
                    qv = Q[q_base + gq * pc.dk + gd];
                }}
                A_sh[i] = qv;
            }}
            if (even_k) {{
                for (var p = tid; p < 512u; p += {wg_u}u) {{
                    let kr = p >> 4u;
                    let kd = (p & 15u) << 1u;
                    let gk = k0 + kr;
                    let gd = d0 + kd;
                    var kv2 = vec2<f32>(0.0, 0.0);
                    if (gk < k_total && gd < pc.dk) {{
                        kv2 = unpack2x16float(K[(k_base + gk * pc.dk + gd) >> 1u]);
                    }}
                    let si = p << 1u;
                    B_sh[si] = kv2.x;
                    B_sh[si + 1u] = kv2.y;
                }}
            }} else {{
                for (var i = tid; i < 1024u; i += {wg_u}u) {{
                    let kr = i >> 5u;
                    let kd = i & 31u;
                    let gk = k0 + kr;
                    let gd = d0 + kd;
                    var kv = 0.0;
                    if (gk < k_total && gd < pc.dk) {{
                        kv = load_k(k_base + gk * pc.dk + gd);
                    }}
                    B_sh[i] = kv;
                }}
            }}"#
        ),
        KvFmt::Q8 => format!(
            r#"            for (var i = tid; i < 1024u; i += {wg_u}u) {{
                let qr = i >> 5u;
                let qd = i & 31u;
                let gq = q0 + qr;
                let gd = d0 + qd;
                var qv = 0.0;
                if (gq < pc.seq_len && gd < pc.dk) {{
                    qv = Q[q_base + gq * pc.dk + gd];
                }}
                A_sh[i] = qv;
            }}
            if (fast_k4) {{
                for (var p = tid; p < 256u; p += {wg_u}u) {{
                    let kr = p >> 3u;
                    let kd = (p & 7u) << 2u;
                    let gk = k0 + kr;
                    let gd = d0 + kd;
                    var kv4 = vec4<f32>(0.0);
                    if (gk < k_total && gd < pc.dk) {{
                        let sc = KS[ks_base + gk * pc.k_nb + gd / k_blk];
                        kv4 = unpack_i8x4(K[(k_base + gk * pc.dk + gd) >> 2u]) * sc;
                    }}
                    let si = p << 2u;
                    B_sh[si] = kv4.x;
                    B_sh[si + 1u] = kv4.y;
                    B_sh[si + 2u] = kv4.z;
                    B_sh[si + 3u] = kv4.w;
                }}
            }} else {{
                for (var i = tid; i < 1024u; i += {wg_u}u) {{
                    let kr = i >> 5u;
                    let kd = i & 31u;
                    let gk = k0 + kr;
                    let gd = d0 + kd;
                    var kv = 0.0;
                    if (gk < k_total && gd < pc.dk) {{
                        kv = load_k_q8(k_base + gk * pc.dk + gd, ks_base + gk * pc.k_nb, gd, k_blk);
                    }}
                    B_sh[i] = kv;
                }}
            }}"#
        ),
    };

    let v_load_fn = |d0: usize| match fmt {
        KvFmt::F32 => format!(
            r#"            for (var i = tid; i < 1024u; i += {wg_u}u) {{
                let vr = i >> 5u;
                let vd = i & 31u;
                let gk = k0 + vr;
                let gd = {d0}u + vd;
                var vv = 0.0;
                if (gk < k_total && gd < pc.dv) {{
                    vv = V[v_base + gk * pc.dv + gd];
                }}
                A_sh[i] = vv;
            }}"#
        ),
        KvFmt::F16 => format!(
            r#"            if (even_v) {{
                for (var p = tid; p < 512u; p += {wg_u}u) {{
                    let vr = p >> 4u;
                    let vd = (p & 15u) << 1u;
                    let gk = k0 + vr;
                    let gd = {d0}u + vd;
                    var vv2 = vec2<f32>(0.0, 0.0);
                    if (gk < k_total && gd < pc.dv) {{
                        vv2 = unpack2x16float(V[(v_base + gk * pc.dv + gd) >> 1u]);
                    }}
                    let si = p << 1u;
                    A_sh[si] = vv2.x;
                    A_sh[si + 1u] = vv2.y;
                }}
            }} else {{
                for (var i = tid; i < 1024u; i += {wg_u}u) {{
                    let vr = i >> 5u;
                    let vd = i & 31u;
                    let gk = k0 + vr;
                    let gd = {d0}u + vd;
                    var vv = 0.0;
                    if (gk < k_total && gd < pc.dv) {{
                        vv = load_v(v_base + gk * pc.dv + gd);
                    }}
                    A_sh[i] = vv;
                }}
            }}"#
        ),
        KvFmt::Q8 => format!(
            r#"            if (fast_v4) {{
                for (var p = tid; p < 256u; p += {wg_u}u) {{
                    let vr = p >> 3u;
                    let vd = (p & 7u) << 2u;
                    let gk = k0 + vr;
                    let gd = {d0}u + vd;
                    var vv4 = vec4<f32>(0.0);
                    if (gk < k_total && gd < pc.dv) {{
                        let sc = VS[vs_base + gk * pc.v_nb + gd / v_blk];
                        vv4 = unpack_i8x4(V[(v_base + gk * pc.dv + gd) >> 2u]) * sc;
                    }}
                    let si = p << 2u;
                    A_sh[si] = vv4.x;
                    A_sh[si + 1u] = vv4.y;
                    A_sh[si + 2u] = vv4.z;
                    A_sh[si + 3u] = vv4.w;
                }}
            }} else {{
                for (var i = tid; i < 1024u; i += {wg_u}u) {{
                    let vr = i >> 5u;
                    let vd = i & 31u;
                    let gk = k0 + vr;
                    let gd = {d0}u + vd;
                    var vv = 0.0;
                    if (gk < k_total && gd < pc.dv) {{
                        vv = load_v_q8(v_base + gk * pc.dv + gd, vs_base + gk * pc.v_nb, gd, v_blk);
                    }}
                    A_sh[i] = vv;
                }}
            }}"#
        ),
    };

    if two_row {
        let mut acc_decls = String::new();
        let mut acc_rescale = String::new();
        let mut pv_chunks = String::new();
        let mut acc_store0 = String::new();
        let mut acc_store1 = String::new();
        for c in 0..n_chunks {
            let d0 = c * 32;
            acc_decls.push_str(&format!(
                "    var a0_{c}_0 = 0.0; var a0_{c}_1 = 0.0; var a0_{c}_2 = 0.0; var a0_{c}_3 = 0.0;\n    var a1_{c}_0 = 0.0; var a1_{c}_1 = 0.0; var a1_{c}_2 = 0.0; var a1_{c}_3 = 0.0;\n"
            ));
            acc_rescale.push_str(&format!(
                "        a0_{c}_0 *= alpha0; a0_{c}_1 *= alpha0; a0_{c}_2 *= alpha0; a0_{c}_3 *= alpha0;\n        a1_{c}_0 *= alpha1; a1_{c}_1 *= alpha1; a1_{c}_2 *= alpha1; a1_{c}_3 *= alpha1;\n"
            ));
            let v_load = v_load_fn(d0);
            // `A_sh` is free after the `d0` loop's trailing barrier, and `S_sh` was
            // just written without a barrier on the subgroup path, so chunk 0's
            // load + barrier publishes both `S_sh` and `V` chunk 0 in one sync.
            let body = format!(
                r#"        if ({d0}u < pc.dv) {{
{v_load}
            workgroupBarrier();
            var t0_0 = 0.0; var t0_1 = 0.0; var t0_2 = 0.0; var t0_3 = 0.0;
            var t1_0 = 0.0; var t1_1 = 0.0; var t1_2 = 0.0; var t1_3 = 0.0;
            let s_row0 = r0 * 32u;
            let s_row1 = r1 * 32u;
            let col_base = cg * 4u;
            for (var kk = 0u; kk < 32u; kk++) {{
                let vb = kk * 32u + col_base;
                let vv0 = A_sh[vb + 0u];
                let vv1 = A_sh[vb + 1u];
                let vv2 = A_sh[vb + 2u];
                let vv3 = A_sh[vb + 3u];
                let p0 = S_sh[s_row0 + kk];
                let p1 = S_sh[s_row1 + kk];
                t0_0 = fma(p0, vv0, t0_0); t0_1 = fma(p0, vv1, t0_1);
                t0_2 = fma(p0, vv2, t0_2); t0_3 = fma(p0, vv3, t0_3);
                t1_0 = fma(p1, vv0, t1_0); t1_1 = fma(p1, vv1, t1_1);
                t1_2 = fma(p1, vv2, t1_2); t1_3 = fma(p1, vv3, t1_3);
            }}
            a0_{c}_0 += t0_0; a0_{c}_1 += t0_1; a0_{c}_2 += t0_2; a0_{c}_3 += t0_3;
            a1_{c}_0 += t1_0; a1_{c}_1 += t1_1; a1_{c}_2 += t1_2; a1_{c}_3 += t1_3;
            workgroupBarrier();
        }}
"#
            );
            pv_chunks.push_str(&body);
            acc_store0.push_str(&format!(
                r#"        let od{c}_0 = {d0}u + cg * 4u + 0u;
        let od{c}_1 = {d0}u + cg * 4u + 1u;
        let od{c}_2 = {d0}u + cg * 4u + 2u;
        let od{c}_3 = {d0}u + cg * 4u + 3u;
        if (od{c}_0 < pc.dv) {{ O[out_base0 + od{c}_0] = a0_{c}_0 * inv_l0; }}
        if (od{c}_1 < pc.dv) {{ O[out_base0 + od{c}_1] = a0_{c}_1 * inv_l0; }}
        if (od{c}_2 < pc.dv) {{ O[out_base0 + od{c}_2] = a0_{c}_2 * inv_l0; }}
        if (od{c}_3 < pc.dv) {{ O[out_base0 + od{c}_3] = a0_{c}_3 * inv_l0; }}
"#
            ));
            acc_store1.push_str(&format!(
                r#"        let od{c}_0 = {d0}u + cg * 4u + 0u;
        let od{c}_1 = {d0}u + cg * 4u + 1u;
        let od{c}_2 = {d0}u + cg * 4u + 2u;
        let od{c}_3 = {d0}u + cg * 4u + 3u;
        if (od{c}_0 < pc.dv) {{ O[out_base1 + od{c}_0] = a1_{c}_0 * inv_l1; }}
        if (od{c}_1 < pc.dv) {{ O[out_base1 + od{c}_1] = a1_{c}_1 * inv_l1; }}
        if (od{c}_2 < pc.dv) {{ O[out_base1 + od{c}_2] = a1_{c}_2 * inv_l1; }}
        if (od{c}_3 < pc.dv) {{ O[out_base1 + od{c}_3] = a1_{c}_3 * inv_l1; }}
"#
            ));
        }

        let softmax_block = r#"        row_red[tid] = max(max(s0_0, s0_1), max(s0_2, s0_3));
        row_red[tid + 128u] = max(max(s1_0, s1_1), max(s1_2, s1_3));
        workgroupBarrier();
        let rb = r0 * 8u;
        var tile_max0 = row_red[rb];
        var tile_max1 = row_red[rb + 128u];
        for (var i = 1u; i < 8u; i++) {
            tile_max0 = max(tile_max0, row_red[rb + i]);
            tile_max1 = max(tile_max1, row_red[rb + 128u + i]);
        }
        let new_m0 = max(m_cur0, tile_max0);
        let new_m1 = max(m_cur1, tile_max1);
        let has_prev0 = m_cur0 > NEG_INF;
        let has_new0 = new_m0 > NEG_INF;
        let has_prev1 = m_cur1 > NEG_INF;
        let has_new1 = new_m1 > NEG_INF;
        let alpha0 = select(0.0, exp(m_cur0 - new_m0), has_prev0 && has_new0);
        let alpha1 = select(0.0, exp(m_cur1 - new_m1), has_prev1 && has_new1);
        let p0_0 = select(0.0, exp(s0_0 - new_m0), has_new0 && v0_0);
        let p0_1 = select(0.0, exp(s0_1 - new_m0), has_new0 && v0_1);
        let p0_2 = select(0.0, exp(s0_2 - new_m0), has_new0 && v0_2);
        let p0_3 = select(0.0, exp(s0_3 - new_m0), has_new0 && v0_3);
        let p1_0 = select(0.0, exp(s1_0 - new_m1), has_new1 && v1_0);
        let p1_1 = select(0.0, exp(s1_1 - new_m1), has_new1 && v1_1);
        let p1_2 = select(0.0, exp(s1_2 - new_m1), has_new1 && v1_2);
        let p1_3 = select(0.0, exp(s1_3 - new_m1), has_new1 && v1_3);
        let s_off0 = r0 * 32u + cg * 4u;
        let s_off1 = r1 * 32u + cg * 4u;
        S_sh[s_off0] = p0_0; S_sh[s_off0 + 1u] = p0_1; S_sh[s_off0 + 2u] = p0_2; S_sh[s_off0 + 3u] = p0_3;
        S_sh[s_off1] = p1_0; S_sh[s_off1 + 1u] = p1_1; S_sh[s_off1 + 2u] = p1_2; S_sh[s_off1 + 3u] = p1_3;
        workgroupBarrier();
        row_red[tid] = p0_0 + p0_1 + p0_2 + p0_3;
        row_red[tid + 128u] = p1_0 + p1_1 + p1_2 + p1_3;
        workgroupBarrier();
        var tile_l0 = 0.0;
        var tile_l1 = 0.0;
        for (var i = 0u; i < 8u; i++) {
            tile_l0 += row_red[rb + i];
            tile_l1 += row_red[rb + 128u + i];
        }"#;

        return format!(
            r#"
struct PC {{
{pc_fields}
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> Q: array<f32>;
{kv_bindings}
{out_binding}
const NEG_INF: f32 = -3.4028234663852886e38;
var<workgroup> A_sh: array<f32, 1024>;
var<workgroup> B_sh: array<f32, 1024>;
var<workgroup> S_sh: array<f32, 1024>;
{row_red_decl}{kv_helpers}@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let r0 = tid >> 3u;
    let r1 = r0 + 16u;
    let cg = tid & 7u;
    let q0 = wid.x * 32u;
    let h = wid.y;
    let b = wid.z;
    let rep = pc.n_head / pc.n_kv;
    let kv_h = h / rep;
    let q_base = pc.q_off + ((b * pc.n_head + h) * pc.seq_len) * pc.dk;
    let k_base = pc.k_off + ((b * pc.n_kv + kv_h) * pc.cap) * pc.dk;
    let v_base = pc.v_off + ((b * pc.n_kv + kv_h) * pc.cap) * pc.dv;
{extra_flags}    let k_total = min(pc.past + pc.seq_len, pc.cap);
    let q_max = min(q0 + 31u, pc.seq_len - 1u);
    var k_limit = k_total;
    if (pc.causal != 0u) {{
        k_limit = min(pc.past + q_max + 1u, k_total);
    }}
    let g_qr0 = q0 + r0;
    let g_qr1 = q0 + r1;
    let row_ok0 = g_qr0 < pc.seq_len;
    let row_ok1 = g_qr1 < pc.seq_len;

    var m_cur0 = NEG_INF; var l_cur0 = 0.0;
    var m_cur1 = NEG_INF; var l_cur1 = 0.0;
{acc_decls}
    for (var k0 = 0u; k0 < k_limit; k0 += 32u) {{
        var s0_0 = 0.0; var s0_1 = 0.0; var s0_2 = 0.0; var s0_3 = 0.0;
        var s1_0 = 0.0; var s1_1 = 0.0; var s1_2 = 0.0; var s1_3 = 0.0;
        for (var d0 = 0u; d0 < pc.dk; d0 += 32u) {{
{qk_load_tile}
            workgroupBarrier();
            let q_row0 = r0 * 32u;
            let q_row1 = r1 * 32u;
            let k_col_off = (cg * 4u) * 32u;
            for (var kk = 0u; kk < 32u; kk++) {{
                let qv0 = A_sh[q_row0 + kk];
                let qv1 = A_sh[q_row1 + kk];
                let k0v = B_sh[k_col_off + kk];
                let k1v = B_sh[k_col_off + 32u + kk];
                let k2v = B_sh[k_col_off + 64u + kk];
                let k3v = B_sh[k_col_off + 96u + kk];
                s0_0 = fma(qv0, k0v, s0_0); s0_1 = fma(qv0, k1v, s0_1);
                s0_2 = fma(qv0, k2v, s0_2); s0_3 = fma(qv0, k3v, s0_3);
                s1_0 = fma(qv1, k0v, s1_0); s1_1 = fma(qv1, k1v, s1_1);
                s1_2 = fma(qv1, k2v, s1_2); s1_3 = fma(qv1, k3v, s1_3);
            }}
            workgroupBarrier();
        }}

        let c0 = k0 + cg * 4u;
        let c1 = c0 + 1u;
        let c2 = c0 + 2u;
        let c3 = c0 + 3u;
        let full_tile = (k0 + 32u <= k_total) && (pc.causal == 0u || (k0 + 31u <= pc.past + q0));
        var v0_0: bool; var v0_1: bool; var v0_2: bool; var v0_3: bool;
        var v1_0: bool; var v1_1: bool; var v1_2: bool; var v1_3: bool;
        if (full_tile) {{
            v0_0 = row_ok0; v0_1 = row_ok0; v0_2 = row_ok0; v0_3 = row_ok0;
            v1_0 = row_ok1; v1_1 = row_ok1; v1_2 = row_ok1; v1_3 = row_ok1;
        }} else {{
            v0_0 = row_ok0 && c0 < k_total && (pc.causal == 0u || c0 <= pc.past + g_qr0);
            v0_1 = row_ok0 && c1 < k_total && (pc.causal == 0u || c1 <= pc.past + g_qr0);
            v0_2 = row_ok0 && c2 < k_total && (pc.causal == 0u || c2 <= pc.past + g_qr0);
            v0_3 = row_ok0 && c3 < k_total && (pc.causal == 0u || c3 <= pc.past + g_qr0);
            v1_0 = row_ok1 && c0 < k_total && (pc.causal == 0u || c0 <= pc.past + g_qr1);
            v1_1 = row_ok1 && c1 < k_total && (pc.causal == 0u || c1 <= pc.past + g_qr1);
            v1_2 = row_ok1 && c2 < k_total && (pc.causal == 0u || c2 <= pc.past + g_qr1);
            v1_3 = row_ok1 && c3 < k_total && (pc.causal == 0u || c3 <= pc.past + g_qr1);
        }}
        s0_0 = select(NEG_INF, s0_0 * pc.scale, v0_0);
        s0_1 = select(NEG_INF, s0_1 * pc.scale, v0_1);
        s0_2 = select(NEG_INF, s0_2 * pc.scale, v0_2);
        s0_3 = select(NEG_INF, s0_3 * pc.scale, v0_3);
        s1_0 = select(NEG_INF, s1_0 * pc.scale, v1_0);
        s1_1 = select(NEG_INF, s1_1 * pc.scale, v1_1);
        s1_2 = select(NEG_INF, s1_2 * pc.scale, v1_2);
        s1_3 = select(NEG_INF, s1_3 * pc.scale, v1_3);

{softmax_block}
        l_cur0 = fma(l_cur0, alpha0, tile_l0);
        l_cur1 = fma(l_cur1, alpha1, tile_l1);
        m_cur0 = new_m0;
        m_cur1 = new_m1;
{acc_rescale}
{pv_chunks}    }}

    if (row_ok0) {{
        let inv_l0 = select(0.0, 1.0 / l_cur0, l_cur0 > 0.0);
        let out_base0 = (b * pc.seq_len + g_qr0) * (pc.n_head * pc.dv) + h * pc.dv;
{acc_store0}    }}
    if (row_ok1) {{
        let inv_l1 = select(0.0, 1.0 / l_cur1, l_cur1 > 0.0);
        let out_base1 = (b * pc.seq_len + g_qr1) * (pc.n_head * pc.dv) + h * pc.dv;
{acc_store1}    }}
}}
"#
        );
    }

    // 1-row × 4-col (`WG = 256`) path for `n_chunks > 4` (`dv = 192, 256`).
    let mut acc_decls = String::new();
    let mut acc_rescale = String::new();
    let mut pv_chunks = String::new();
    let mut acc_store = String::new();
    for c in 0..n_chunks {
        let d0 = c * 32;
        acc_decls.push_str(&format!(
            "    var acc{c}_0 = 0.0; var acc{c}_1 = 0.0; var acc{c}_2 = 0.0; var acc{c}_3 = 0.0;\n"
        ));
        acc_rescale.push_str(&format!(
            "        acc{c}_0 *= alpha; acc{c}_1 *= alpha; acc{c}_2 *= alpha; acc{c}_3 *= alpha;\n"
        ));
        let v_load = v_load_fn(d0);
        pv_chunks.push_str(&format!(
            r#"        if ({d0}u < pc.dv) {{
{v_load}
            workgroupBarrier();
            var t0 = 0.0;
            var t1 = 0.0;
            var t2 = 0.0;
            var t3 = 0.0;
            let s_row = r * 32u;
            let col_base = cg * 4u;
            for (var kk = 0u; kk < 32u; kk++) {{
                let p = S_sh[s_row + kk];
                let vb = kk * 32u + col_base;
                t0 = fma(p, A_sh[vb + 0u], t0);
                t1 = fma(p, A_sh[vb + 1u], t1);
                t2 = fma(p, A_sh[vb + 2u], t2);
                t3 = fma(p, A_sh[vb + 3u], t3);
            }}
            acc{c}_0 += t0;
            acc{c}_1 += t1;
            acc{c}_2 += t2;
            acc{c}_3 += t3;
            workgroupBarrier();
        }}
"#
        ));
        acc_store.push_str(&format!(
            r#"        let od{c}_0 = {d0}u + cg * 4u + 0u;
        let od{c}_1 = {d0}u + cg * 4u + 1u;
        let od{c}_2 = {d0}u + cg * 4u + 2u;
        let od{c}_3 = {d0}u + cg * 4u + 3u;
        if (od{c}_0 < pc.dv) {{ O[out_base + od{c}_0] = acc{c}_0 * inv_l; }}
        if (od{c}_1 < pc.dv) {{ O[out_base + od{c}_1] = acc{c}_1 * inv_l; }}
        if (od{c}_2 < pc.dv) {{ O[out_base + od{c}_2] = acc{c}_2 * inv_l; }}
        if (od{c}_3 < pc.dv) {{ O[out_base + od{c}_3] = acc{c}_3 * inv_l; }}
"#
        ));
    }

    let softmax_block = r#"        row_red[tid] = max(max(s0, s1), max(s2, s3));
        workgroupBarrier();
        let rb = r * 8u;
        var tile_max = row_red[rb];
        for (var i = 1u; i < 8u; i++) {
            tile_max = max(tile_max, row_red[rb + i]);
        }
        let new_m = max(m_cur, tile_max);
        let has_prev = m_cur > NEG_INF;
        let has_new = new_m > NEG_INF;
        let alpha = select(0.0, exp(m_cur - new_m), has_prev && has_new);
        let p0 = select(0.0, exp(s0 - new_m), has_new && v0);
        let p1 = select(0.0, exp(s1 - new_m), has_new && v1);
        let p2 = select(0.0, exp(s2 - new_m), has_new && v2);
        let p3 = select(0.0, exp(s3 - new_m), has_new && v3);
        let s_off = r * 32u + cg * 4u;
        S_sh[s_off] = p0;
        S_sh[s_off + 1u] = p1;
        S_sh[s_off + 2u] = p2;
        S_sh[s_off + 3u] = p3;
        workgroupBarrier();
        row_red[tid] = p0 + p1 + p2 + p3;
        workgroupBarrier();
        var tile_l = 0.0;
        for (var i = 0u; i < 8u; i++) {
            tile_l += row_red[rb + i];
        }"#;

    format!(
        r#"
struct PC {{
{pc_fields}
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> Q: array<f32>;
{kv_bindings}
{out_binding}
const NEG_INF: f32 = -3.4028234663852886e38;
var<workgroup> A_sh: array<f32, 1024>;
var<workgroup> B_sh: array<f32, 1024>;
var<workgroup> S_sh: array<f32, 1024>;
{row_red_decl}{kv_helpers}@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let r = tid >> 3u;
    let cg = tid & 7u;
    let q0 = wid.x * 32u;
    let h = wid.y;
    let b = wid.z;
    let rep = pc.n_head / pc.n_kv;
    let kv_h = h / rep;
    let q_base = pc.q_off + ((b * pc.n_head + h) * pc.seq_len) * pc.dk;
    let k_base = pc.k_off + ((b * pc.n_kv + kv_h) * pc.cap) * pc.dk;
    let v_base = pc.v_off + ((b * pc.n_kv + kv_h) * pc.cap) * pc.dv;
{extra_flags}    let k_total = min(pc.past + pc.seq_len, pc.cap);
    let q_max = min(q0 + 31u, pc.seq_len - 1u);
    var k_limit = k_total;
    if (pc.causal != 0u) {{
        k_limit = min(pc.past + q_max + 1u, k_total);
    }}
    let g_qr = q0 + r;
    let row_ok = g_qr < pc.seq_len;

    var m_cur = NEG_INF;
    var l_cur = 0.0;
{acc_decls}
    for (var k0 = 0u; k0 < k_limit; k0 += 32u) {{
        var s0 = 0.0;
        var s1 = 0.0;
        var s2 = 0.0;
        var s3 = 0.0;
        for (var d0 = 0u; d0 < pc.dk; d0 += 32u) {{
{qk_load_tile}
            workgroupBarrier();
            let q_row_off = r * 32u;
            let k_col_off = (cg * 4u) * 32u;
            for (var kk = 0u; kk < 32u; kk++) {{
                let qv = A_sh[q_row_off + kk];
                s0 = fma(qv, B_sh[k_col_off + kk], s0);
                s1 = fma(qv, B_sh[k_col_off + 32u + kk], s1);
                s2 = fma(qv, B_sh[k_col_off + 64u + kk], s2);
                s3 = fma(qv, B_sh[k_col_off + 96u + kk], s3);
            }}
            workgroupBarrier();
        }}

        let c0 = k0 + cg * 4u;
        let c1 = c0 + 1u;
        let c2 = c0 + 2u;
        let c3 = c0 + 3u;
        let full_tile = (k0 + 32u <= k_total) && (pc.causal == 0u || (k0 + 31u <= pc.past + q0));
        var v0: bool; var v1: bool; var v2: bool; var v3: bool;
        if (full_tile) {{
            v0 = row_ok; v1 = row_ok; v2 = row_ok; v3 = row_ok;
        }} else {{
            v0 = row_ok && c0 < k_total && (pc.causal == 0u || c0 <= pc.past + g_qr);
            v1 = row_ok && c1 < k_total && (pc.causal == 0u || c1 <= pc.past + g_qr);
            v2 = row_ok && c2 < k_total && (pc.causal == 0u || c2 <= pc.past + g_qr);
            v3 = row_ok && c3 < k_total && (pc.causal == 0u || c3 <= pc.past + g_qr);
        }}
        s0 = select(NEG_INF, s0 * pc.scale, v0);
        s1 = select(NEG_INF, s1 * pc.scale, v1);
        s2 = select(NEG_INF, s2 * pc.scale, v2);
        s3 = select(NEG_INF, s3 * pc.scale, v3);

{softmax_block}
        l_cur = fma(l_cur, alpha, tile_l);
        m_cur = new_m;
{acc_rescale}
{pv_chunks}    }}

    if (row_ok) {{
        let inv_l = select(0.0, 1.0 / l_cur, l_cur > 0.0);
        let out_base = (b * pc.seq_len + g_qr) * (pc.n_head * pc.dv) + h * pc.dv;
{acc_store}    }}
}}
"#
    )
}

/// WGSL source for fused F32 -> F16 KV cache append (`d` even, `dst_off` even).
/// Clamps to `[-65504.0, 65504.0]` while preserving NaN.
pub fn k_kv_append_f16_wgsl() -> String {
    format!(
        r#"
struct PC {{
    heads: u32,
    src_seq: u32,
    dst_cap: u32,
    dst_row: u32,
    d: u32,
    src_off: u32,
    dst_off: u32,
    total_pairs: u32,
    stride: u32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> SRC: array<f32>;
@group(0) @binding(1) var<storage, read_write> DST: array<u32>;
{WGSL_CLAMP_F16_FN}
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let gid = wid.x * 64u + lid.x;
    let d2 = pc.d >> 1u;
    for (var idx = gid; idx < pc.total_pairs; idx += pc.stride) {{
        let j2 = idx % d2;
        let row_flat = idx / d2;
        let t = row_flat % pc.src_seq;
        let h = row_flat / pc.src_seq;
        let s_idx = pc.src_off + (h * pc.src_seq + t) * pc.d + (j2 << 1u);
        let d_word = ((pc.dst_off + (h * pc.dst_cap + pc.dst_row + t) * pc.d) >> 1u) + j2;
        let v0 = clamp_f16(SRC[s_idx]);
        let v1 = clamp_f16(SRC[s_idx + 1u]);
        DST[d_word] = pack2x16float(vec2<f32>(v0, v1));
    }}
}}
"#
    )
}

/// WGSL source for contiguous F32 -> F16 cast with NaN-preserving clamp to `±65504`.
pub fn k_cast_f32_to_f16_clamped_wgsl() -> String {
    format!(
        r#"
struct PC {{
    n: u32,
    nw: u32,
    src_off: u32,
    stride: u32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> SRC: array<f32>;
@group(0) @binding(1) var<storage, read_write> DST: array<u32>;
{WGSL_CLAMP_F16_FN}
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let gid = wid.x * 64u + lid.x;
    for (var w = gid; w < pc.nw; w += pc.stride) {{
        let i0 = w << 1u;
        let i1 = i0 + 1u;
        let v0 = clamp_f16(SRC[pc.src_off + i0]);
        var v1 = 0.0;
        if (i1 < pc.n) {{
            v1 = clamp_f16(SRC[pc.src_off + i1]);
        }}
        DST[w] = pack2x16float(vec2<f32>(v0, v1));
    }}
}}
"#
    )
}

/// WGSL source for portable Q8 KV cache append (F32 -> U8 signed int8 codes + F32 scales).
///
/// One workgroup of 64 threads per `(head, t)` row. Supports arbitrary `d` and
/// `nb` (matching `kv_compress::encode_q8` with round-half-away-from-zero).
/// - `aligned = true`: requires `d % 4 == 0 && dst_off % 4 == 0 && (d / nb) % 4 == 0`;
///   writes packed `u32` words directly with zero atomics.
/// - `aligned = false`: uses portable `atomicCompareExchangeWeak` byte updates so
///   odd head dims (e.g. `d = 65`) sharing `u32` word boundaries are race-free.
pub fn k_kv_append_q8_wgsl(aligned: bool) -> String {
    let dst_decl = if aligned {
        "@group(0) @binding(1) var<storage, read_write> DST_CODES: array<u32>;"
    } else {
        "@group(0) @binding(1) var<storage, read_write> DST_CODES: array<atomic<u32>>;"
    };
    let helper = if aligned {
        ""
    } else {
        r#"
fn write_byte_atomic(byte_idx: u32, val: u32) {
    let word_idx = byte_idx >> 2u;
    let shift = (byte_idx & 3u) * 8u;
    let mask = 0xFFu << shift;
    let new_bits = (val & 0xFFu) << shift;
    var cur = atomicLoad(&DST_CODES[word_idx]);
    loop {
        let next = (cur & ~mask) | new_bits;
        let res = atomicCompareExchangeWeak(&DST_CODES[word_idx], cur, next);
        if (res.exchanged) {
            break;
        }
        cur = res.old_value;
    }
}
"#
    };
    let quant_write = if aligned {
        r#"        let block4 = block >> 2u;
        let d_word_base = (d_row_off + b_start) >> 2u;
        for (var j4 = tid; j4 < block4; j4 += 64u) {
            let j = j4 << 2u;
            let q0 = quant_byte(SRC[s_row_off + b_start + j], inv);
            let q1 = quant_byte(SRC[s_row_off + b_start + j + 1u], inv);
            let q2 = quant_byte(SRC[s_row_off + b_start + j + 2u], inv);
            let q3 = quant_byte(SRC[s_row_off + b_start + j + 3u], inv);
            DST_CODES[d_word_base + j4] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        }"#
    } else {
        r#"        for (var j = tid; j < block; j += 64u) {
            let q = quant_byte(SRC[s_row_off + b_start + j], inv);
            write_byte_atomic(d_row_off + b_start + j, q);
        }"#
    };
    format!(
        r#"
struct PC {{
    heads: u32,
    src_seq: u32,
    dst_cap: u32,
    dst_row: u32,
    d: u32,
    nb: u32,
    src_off: u32,
    dst_off: u32,
    sc_off: u32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> SRC: array<f32>;
{dst_decl}
@group(0) @binding(2) var<storage, read_write> DST_SCALES: array<f32>;
var<workgroup> red: array<f32, 64>;

fn quant_byte(x: f32, inv: f32) -> u32 {{
    let v = x * inv;
    var r = floor(abs(v) + 0.5);
    if (v < 0.0) {{
        r = -r;
    }}
    let q = i32(clamp(r, -127.0, 127.0));
    return bitcast<u32>(q) & 0xFFu;
}}
{helper}
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
) {{
    let tid = lid.x;
    let total_rows = pc.heads * pc.src_seq;
    let block = pc.d / pc.nb;
    for (var row_flat = wid.x; row_flat < total_rows; row_flat += num_wg.x) {{
        let t = row_flat % pc.src_seq;
        let h = row_flat / pc.src_seq;
        let s_row_off = pc.src_off + (h * pc.src_seq + t) * pc.d;
        let d_row_off = pc.dst_off + (h * pc.dst_cap + pc.dst_row + t) * pc.d;
        let sc_row_off = pc.sc_off + (h * pc.dst_cap + pc.dst_row + t) * pc.nb;

        for (var b = 0u; b < pc.nb; b++) {{
            let b_start = b * block;
            var amax = 0.0;
            for (var j = tid; j < block; j += 64u) {{
                let ax = abs(SRC[s_row_off + b_start + j]);
                if (ax > amax) {{
                    amax = ax;
                }}
            }}
            red[tid] = amax;
            workgroupBarrier();
            var step = 32u;
            loop {{
                if (step == 0u) {{
                    break;
                }}
                if (tid < step) {{
                    let o = red[tid + step];
                    if (o > red[tid]) {{
                        red[tid] = o;
                    }}
                }}
                workgroupBarrier();
                step >>= 1u;
            }}
            let scale = red[0] / 127.0;
            var inv = 0.0;
            if (scale > 0.0) {{
                inv = 1.0 / scale;
            }}
            if (tid == 0u) {{
                DST_SCALES[sc_row_off + b] = scale;
            }}
{quant_write}
            workgroupBarrier();
        }}
    }}
}}
"#
    )
}

/// WGSL source for `kv_dequant_q8_f32`: expands Q8 `(codes, scales)` `[heads, cap, d]`
/// into contiguous F32 `[heads, seq_total, d]`.
pub fn k_kv_dequant_q8_f32_wgsl() -> String {
    format!(
        r#"
struct PC {{
    heads: u32,
    cap: u32,
    seq_total: u32,
    d: u32,
    nb: u32,
    c_off: u32,
    s_off: u32,
    total: u32,
    stride: u32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> CODES: array<u32>;
@group(0) @binding(1) var<storage, read> SCALES: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
{WGSL_I8_HELPERS}
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let gid = wid.x * 64u + lid.x;
    let blk = pc.d / pc.nb;
    for (var idx = gid; idx < pc.total; idx += pc.stride) {{
        let j = idx % pc.d;
        let row_flat = idx / pc.d;
        let t = row_flat % pc.seq_total;
        let h = row_flat / pc.seq_total;
        let byte_idx = pc.c_off + (h * pc.cap + t) * pc.d + j;
        let sc = SCALES[pc.s_off + (h * pc.cap + t) * pc.nb + j / blk];
        OUT[idx] = load_i8_word(CODES[byte_idx >> 2u], byte_idx) * sc;
    }}
}}
"#
    )
}

/// Append contiguous F32 `[heads, src_seq, d]` rows into an F16 KV buffer
/// `[heads, dst_cap, d]` at `dst_row..dst_row + src_seq`, clamping to `±65504`
/// while preserving NaN. Requires even `d` and even `dst_off`.
#[allow(clippy::too_many_arguments)]
pub fn run_kv_append_f16(
    d: &VulkanDevice,
    src: &VulkanStorage,
    src_off: usize,
    dst: &VulkanStorage,
    dst_off: usize,
    heads: usize,
    src_seq: usize,
    dst_cap: usize,
    dst_row: usize,
    dim: usize,
) -> Result<()> {
    let total = heads
        .checked_mul(src_seq)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::Msg("vulkan kv_append_f16: size overflow".into()))?;
    if total == 0 {
        return Ok(());
    }
    if dim % 2 != 0 || dst_off % 2 != 0 {
        return Err(Error::Msg(format!(
            "vulkan kv_append_f16 requires even dim and dst_off, got dim={dim}, dst_off={dst_off}"
        )));
    }
    let dst_need = heads
        .checked_mul(dst_cap)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::Msg("vulkan kv_append_f16: dst size overflow".into()))?;
    if dst_row.checked_add(src_seq).is_none_or(|end| end > dst_cap) {
        return Err(Error::Msg(format!(
            "vulkan kv_append_f16: dst_row({dst_row}) + src_seq({src_seq}) > dst_cap({dst_cap})"
        )));
    }
    let sb = check_f32_buf("kv_append_f16", "src", src, src_off, total)?;
    let db = check_buf("kv_append_f16", "dst", dst, DType::F16, dst_off, dst_need)?;
    let total_pairs = total / 2;
    let groups = total_pairs
        .div_ceil(64)
        .min(d.limits().max_groups_x as usize)
        .max(1);
    let stride = groups * 64;
    let push = Push::default()
        .us(heads)?
        .us(src_seq)?
        .us(dst_cap)?
        .us(dst_row)?
        .us(dim)?
        .us(src_off)?
        .us(dst_off)?
        .us(total_pairs)?
        .us(stride)?;
    d.launch_spirv(
        "kv_append_f16",
        |_| wgsl_to_spirv(&k_kv_append_f16_wgsl()),
        &[sb, db],
        push,
        &[],
        [groups as u32, 1, 1],
    )
}

/// Convert contiguous F32 elements `src[src_off..src_off + n]` to packed F16
/// with NaN-preserving clamp to `±65504`.
pub fn run_cast_f32_to_f16_clamped(
    d: &VulkanDevice,
    src: &VulkanStorage,
    src_off: usize,
    n: usize,
) -> Result<VulkanStorage> {
    let out = d.alloc(DType::F16, n)?;
    if n == 0 {
        return Ok(out);
    }
    let sb = check_f32_buf("cast_f32_to_f16_clamped", "src", src, src_off, n)?;
    let nw = n.div_ceil(2);
    let groups = nw
        .div_ceil(64)
        .min(d.limits().max_groups_x as usize)
        .max(1);
    let stride = groups * 64;
    let push = Push::default()
        .us(n)?
        .us(nw)?
        .us(src_off)?
        .us(stride)?;
    d.launch_spirv(
        "cast_f32_to_f16_clamped",
        |_| wgsl_to_spirv(&k_cast_f32_to_f16_clamped_wgsl()),
        &[sb, out.buf()],
        push,
        &[],
        [groups as u32, 1, 1],
    )?;
    Ok(out)
}

/// Append contiguous F32 `[heads, src_seq, dim]` rows into a Q8 KV buffer
/// (`dst_codes: U8 [heads, dst_cap, dim]`, `dst_scales: F32 [heads, dst_cap, nb]`)
/// at rows `dst_row..dst_row + src_seq`.
#[allow(clippy::too_many_arguments)]
pub fn run_kv_append_q8(
    d: &VulkanDevice,
    src: &VulkanStorage,
    src_off: usize,
    dst_codes: &VulkanStorage,
    dst_off: usize,
    dst_scales: &VulkanStorage,
    sc_off: usize,
    heads: usize,
    src_seq: usize,
    dst_cap: usize,
    dst_row: usize,
    dim: usize,
    nb: usize,
) -> Result<()> {
    let total = heads
        .checked_mul(src_seq)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::Msg("vulkan kv_append_q8: size overflow".into()))?;
    if total == 0 {
        return Ok(());
    }
    if nb == 0 || dim % nb != 0 {
        return Err(Error::Msg(format!(
            "vulkan kv_append_q8: invalid dim={dim}, nb={nb}"
        )));
    }
    if dst_row.checked_add(src_seq).is_none_or(|end| end > dst_cap) {
        return Err(Error::Msg(format!(
            "vulkan kv_append_q8: dst_row({dst_row}) + src_seq({src_seq}) > dst_cap({dst_cap})"
        )));
    }
    let rows = heads
        .checked_mul(src_seq)
        .ok_or_else(|| Error::Msg("vulkan kv_append_q8: row overflow".into()))?;
    let gx = rows.min(d.limits().max_groups_x as usize);
    let dst_need = heads
        .checked_mul(dst_cap)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::Msg("vulkan kv_append_q8: dst codes overflow".into()))?;
    let sc_need = heads
        .checked_mul(dst_cap)
        .and_then(|v| v.checked_mul(nb))
        .ok_or_else(|| Error::Msg("vulkan kv_append_q8: dst scales overflow".into()))?;
    let sb = check_f32_buf("kv_append_q8", "src", src, src_off, total)?;
    let cb = check_buf("kv_append_q8", "dst_codes", dst_codes, DType::U8, dst_off, dst_need)?;
    let scb = check_f32_buf("kv_append_q8", "dst_scales", dst_scales, sc_off, sc_need)?;
    let block = dim / nb;
    let aligned = (dim % 4 == 0) && (dst_off % 4 == 0) && (block % 4 == 0);
    let push = Push::default()
        .us(heads)?
        .us(src_seq)?
        .us(dst_cap)?
        .us(dst_row)?
        .us(dim)?
        .us(nb)?
        .us(src_off)?
        .us(dst_off)?
        .us(sc_off)?;
    let key = if aligned {
        "kv_append_q8_aligned"
    } else {
        "kv_append_q8_atomic"
    };
    // Writes dst_codes (1) and dst_scales (2).
    d.launch_spirv_writes(
        key,
        |_| wgsl_to_spirv(&k_kv_append_q8_wgsl(aligned)),
        &[sb, cb, scb],
        (1 << 1) | (1 << 2),
        push,
        &[],
        [gx as u32, 1, 1],
    )
}

/// Dequantize Q8 KV storage (`codes: [heads, cap, dim]` U8, `scales: [heads, cap, nb]` F32)
/// into contiguous F32 `[heads, seq_total, dim]`.
#[allow(clippy::too_many_arguments)]
pub fn run_kv_dequant_q8_f32(
    d: &VulkanDevice,
    codes: &VulkanStorage,
    c_off: usize,
    scales: &VulkanStorage,
    s_off: usize,
    heads: usize,
    cap: usize,
    seq_total: usize,
    dim: usize,
    nb: usize,
) -> Result<VulkanStorage> {
    let total = heads
        .checked_mul(seq_total)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::Msg("vulkan kv_dequant_q8_f32: size overflow".into()))?;
    let out = d.alloc(DType::F32, total)?;
    if total == 0 {
        return Ok(out);
    }
    if nb == 0 || dim % nb != 0 || seq_total > cap {
        return Err(Error::Msg(format!(
            "vulkan kv_dequant_q8_f32: invalid dims (cap={cap}, seq_total={seq_total}, dim={dim}, nb={nb})"
        )));
    }
    let c_need = heads
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(dim))
        .ok_or_else(|| Error::Msg("vulkan kv_dequant_q8_f32: codes size overflow".into()))?;
    let s_need = heads
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(nb))
        .ok_or_else(|| Error::Msg("vulkan kv_dequant_q8_f32: scales size overflow".into()))?;
    let cb = check_buf("kv_dequant_q8_f32", "codes", codes, DType::U8, c_off, c_need)?;
    let sb = check_f32_buf("kv_dequant_q8_f32", "scales", scales, s_off, s_need)?;
    let groups = total
        .div_ceil(64)
        .min(d.limits().max_groups_x as usize)
        .max(1);
    let stride = groups * 64;
    let push = Push::default()
        .us(heads)?
        .us(cap)?
        .us(seq_total)?
        .us(dim)?
        .us(nb)?
        .us(c_off)?
        .us(s_off)?
        .us(total)?
        .us(stride)?;
    d.launch_spirv(
        "kv_dequant_q8_f32",
        |_| wgsl_to_spirv(&k_kv_dequant_q8_f32_wgsl()),
        &[cb, sb, out.buf()],
        push,
        &[],
        [groups as u32, 1, 1],
    )?;
    Ok(out)
}

/// Launch fused single-token GQA decode attention (`b = 1, seq_len = 1`) for F32/F16 KV.
#[allow(clippy::too_many_arguments)]
pub fn run_sdpa_decode(
    d: &VulkanDevice,
    q: &VulkanStorage,
    q_off: usize,
    k_buf: &VulkanStorage,
    k_off: usize,
    v_buf: &VulkanStorage,
    v_off: usize,
    scratch: &mut Option<VulkanSplitScratch>,
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    cap: usize,
    dk: usize,
    dv: usize,
    scale: f32,
) -> Result<VulkanStorage> {
    let lim = d.limits();
    if !lim.subgroup_arithmetic {
        return Err(Error::Msg(
            "vulkan sdpa_decode requires compute subgroup arithmetic".into(),
        ));
    }
    if n_head == 0
        || n_kv == 0
        || n_head % n_kv != 0
        || dk == 0
        || dk > SDPA_MAX_HEAD_DIM
        || dv == 0
        || dv > SDPA_MAX_HEAD_DIM
        || seq_total > cap
    {
        return Err(Error::Msg(format!(
            "vulkan sdpa_decode: invalid dims (n_head={n_head}, n_kv={n_kv}, seq_total={seq_total}, cap={cap}, dk={dk}, dv={dv})"
        )));
    }
    let out_elems = n_head
        .checked_mul(dv)
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode: output size overflow".into()))?;
    let q_need = n_head
        .checked_mul(dk)
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode: q size overflow".into()))?;
    let k_need = n_kv
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(dk))
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode: k size overflow".into()))?;
    let v_need = n_kv
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(dv))
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode: v size overflow".into()))?;

    let kv_dt = check_kv_dtype("sdpa_decode", k_buf, v_buf)?;
    let kv_f16 = kv_dt == DType::F16;
    let qb = check_f32_buf("sdpa_decode", "q", q, q_off, q_need)?;
    let kb = check_buf("sdpa_decode", "k", k_buf, kv_dt, k_off, k_need)?;
    let vb = check_buf("sdpa_decode", "v", v_buf, kv_dt, v_off, v_need)?;

    let out = d.alloc(DType::F32, out_elems)?;
    if seq_total == 0 {
        super::kernels::run_fill(d, 4, out.buf(), out_elems, &crate::Layout::contiguous(out_elems), 0)?;
        return Ok(out);
    }

    let n_splits = sdpa_decode_splits(n_head, seq_total);
    // Shader storage buffers + 1 parameter storage buffer in `create_layouts`.
    let need_bufs = if n_splits > 1 { 6 } else { 5 };
    if lim.max_storage_buffers < need_bufs {
        return Err(Error::Msg(format!(
            "vulkan sdpa_decode: requires >= {need_bufs} storage buffers, device supports {}",
            lim.max_storage_buffers
        )));
    }
    if n_head > lim.max_groups_x as usize || n_splits > lim.max_groups_x as usize {
        return Err(Error::Msg(format!(
            "vulkan sdpa_decode: grid ({n_head}, {n_splits}) exceeds max_groups_x {}",
            lim.max_groups_x
        )));
    }

    let push = Push::default()
        .us(n_head)?
        .us(n_kv)?
        .us(seq_total)?
        .us(cap)?
        .us(dk)?
        .us(dv)?
        .us(n_splits)?
        .us(q_off)?
        .us(k_off)?
        .us(v_off)?
        .f(scale);

    if n_splits == 1 {
        let key = if kv_f16 { "sdpa_decode_f16" } else { "sdpa_decode_f32" };
        d.launch_spirv(
            key,
            |_| wgsl_to_spirv(&k_sdpa_decode_wgsl(false, kv_f16)),
            &[qb, kb, vb, out.buf()],
            push,
            &[],
            [n_head as u32, 1, 1],
        )?;
    } else {
        let sc = ensure_split_scratch(d, scratch, n_head, n_splits, dv)?;
        let key = if kv_f16 {
            "sdpa_decode_split_f16"
        } else {
            "sdpa_decode_split_f32"
        };
        d.launch_spirv_writes(
            key,
            |_| wgsl_to_spirv(&k_sdpa_decode_wgsl(true, kv_f16)),
            &[qb, kb, vb, sc.ml.buf(), sc.v.buf()],
            (1 << 3) | (1 << 4),
            push,
            &[],
            [n_head as u32, n_splits as u32, 1],
        )?;
        let combine_push = Push::default().us(n_head)?.us(n_splits)?.us(dv)?;
        d.launch_spirv(
            "sdpa_decode_combine_f32",
            |_| wgsl_to_spirv(&k_sdpa_decode_combine_wgsl()),
            &[sc.ml.buf(), sc.v.buf(), out.buf()],
            combine_push,
            &[],
            [n_head as u32, 1, 1],
        )?;
    }
    Ok(out)
}

/// Launch fused single-token GQA decode attention (`b = 1, seq_len = 1`) for Q8 KV.
#[allow(clippy::too_many_arguments)]
pub fn run_sdpa_decode_q8(
    d: &VulkanDevice,
    q: &VulkanStorage,
    q_off: usize,
    k_codes: &VulkanStorage,
    k_off: usize,
    k_scales: &VulkanStorage,
    ks_off: usize,
    v_codes: &VulkanStorage,
    v_off: usize,
    v_scales: &VulkanStorage,
    vs_off: usize,
    scratch: &mut Option<VulkanSplitScratch>,
    n_head: usize,
    n_kv: usize,
    seq_total: usize,
    cap: usize,
    dk: usize,
    dv: usize,
    k_nb: usize,
    v_nb: usize,
    scale: f32,
) -> Result<VulkanStorage> {
    let lim = d.limits();
    if !lim.subgroup_arithmetic {
        return Err(Error::Msg(
            "vulkan sdpa_decode_q8 requires compute subgroup arithmetic".into(),
        ));
    }
    if n_head == 0
        || n_kv == 0
        || n_head % n_kv != 0
        || dk == 0
        || dk > SDPA_MAX_HEAD_DIM
        || dv == 0
        || dv > SDPA_MAX_HEAD_DIM
        || seq_total > cap
    {
        return Err(Error::Msg(format!(
            "vulkan sdpa_decode_q8: invalid dims (n_head={n_head}, n_kv={n_kv}, seq_total={seq_total}, cap={cap}, dk={dk}, dv={dv})"
        )));
    }
    validate_q8_params("sdpa_decode_q8", dk, dv, k_nb, v_nb)?;
    let out_elems = n_head
        .checked_mul(dv)
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode_q8: output size overflow".into()))?;
    let q_need = n_head
        .checked_mul(dk)
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode_q8: q size overflow".into()))?;
    let k_need = n_kv
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(dk))
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode_q8: k size overflow".into()))?;
    let ks_need = n_kv
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(k_nb))
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode_q8: ks size overflow".into()))?;
    let v_need = n_kv
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(dv))
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode_q8: v size overflow".into()))?;
    let vs_need = n_kv
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(v_nb))
        .ok_or_else(|| Error::Msg("vulkan sdpa_decode_q8: vs size overflow".into()))?;

    let qb = check_f32_buf("sdpa_decode_q8", "q", q, q_off, q_need)?;
    let kb = check_buf("sdpa_decode_q8", "k_codes", k_codes, DType::U8, k_off, k_need)?;
    let ksb = check_f32_buf("sdpa_decode_q8", "k_scales", k_scales, ks_off, ks_need)?;
    let vb = check_buf("sdpa_decode_q8", "v_codes", v_codes, DType::U8, v_off, v_need)?;
    let vsb = check_f32_buf("sdpa_decode_q8", "v_scales", v_scales, vs_off, vs_need)?;

    let out = d.alloc(DType::F32, out_elems)?;
    if seq_total == 0 {
        super::kernels::run_fill(d, 4, out.buf(), out_elems, &crate::Layout::contiguous(out_elems), 0)?;
        return Ok(out);
    }

    let n_splits = sdpa_decode_splits(n_head, seq_total);
    // Shader storage buffers + 1 parameter storage buffer in `create_layouts`.
    let need_bufs = if n_splits > 1 { 8 } else { 7 };
    if lim.max_storage_buffers < need_bufs {
        return Err(Error::Msg(format!(
            "vulkan sdpa_decode_q8: requires >= {need_bufs} storage buffers, device supports {}",
            lim.max_storage_buffers
        )));
    }
    if n_head > lim.max_groups_x as usize || n_splits > lim.max_groups_x as usize {
        return Err(Error::Msg(format!(
            "vulkan sdpa_decode_q8: grid ({n_head}, {n_splits}) exceeds max_groups_x {}",
            lim.max_groups_x
        )));
    }

    let push = Push::default()
        .us(n_head)?
        .us(n_kv)?
        .us(seq_total)?
        .us(cap)?
        .us(dk)?
        .us(dv)?
        .us(n_splits)?
        .us(k_nb)?
        .us(v_nb)?
        .us(q_off)?
        .us(k_off)?
        .us(ks_off)?
        .us(v_off)?
        .us(vs_off)?
        .f(scale);

    if n_splits == 1 {
        d.launch_spirv(
            "sdpa_decode_q8",
            |_| wgsl_to_spirv(&k_sdpa_decode_q8_wgsl(false)),
            &[qb, kb, ksb, vb, vsb, out.buf()],
            push,
            &[],
            [n_head as u32, 1, 1],
        )?;
    } else {
        let sc = ensure_split_scratch(d, scratch, n_head, n_splits, dv)?;
        d.launch_spirv_writes(
            "sdpa_decode_split_q8",
            |_| wgsl_to_spirv(&k_sdpa_decode_q8_wgsl(true)),
            &[qb, kb, ksb, vb, vsb, sc.ml.buf(), sc.v.buf()],
            (1 << 5) | (1 << 6),
            push,
            &[],
            [n_head as u32, n_splits as u32, 1],
        )?;
        let combine_push = Push::default().us(n_head)?.us(n_splits)?.us(dv)?;
        d.launch_spirv(
            "sdpa_decode_combine_f32",
            |_| wgsl_to_spirv(&k_sdpa_decode_combine_wgsl()),
            &[sc.ml.buf(), sc.v.buf(), out.buf()],
            combine_push,
            &[],
            [n_head as u32, 1, 1],
        )?;
    }
    Ok(out)
}

/// Launch fused FlashAttention-2 prefill (`Br = 32, Bc = 32`) for F32/F16 KV.
///
/// Returns `[batch, seq_len, n_head * dv]` f32 directly in Joshua's output layout.
#[allow(clippy::too_many_arguments)]
pub fn run_sdpa_prefill(
    d: &VulkanDevice,
    q: &VulkanStorage,
    q_off: usize,
    k_buf: &VulkanStorage,
    k_off: usize,
    v_buf: &VulkanStorage,
    v_off: usize,
    batch: usize,
    n_head: usize,
    n_kv: usize,
    seq_len: usize,
    past: usize,
    cap: usize,
    dk: usize,
    dv: usize,
    scale: f32,
    causal: bool,
) -> Result<VulkanStorage> {
    if batch == 0 || seq_len == 0 {
        return d.alloc(DType::F32, 0);
    }
    let seq_total = past
        .checked_add(seq_len)
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill: seq_total overflow".into()))?;
    if n_head == 0
        || n_kv == 0
        || n_head % n_kv != 0
        || dk == 0
        || dk > SDPA_MAX_HEAD_DIM
        || dv == 0
        || dv > SDPA_MAX_HEAD_DIM
        || seq_total > cap
    {
        return Err(Error::Msg(format!(
            "vulkan sdpa_prefill: invalid dims (batch={batch}, n_head={n_head}, n_kv={n_kv}, seq_len={seq_len}, past={past}, cap={cap}, dk={dk}, dv={dv})"
        )));
    }
    let out_elems = batch
        .checked_mul(seq_len)
        .and_then(|v| v.checked_mul(n_head))
        .and_then(|v| v.checked_mul(dv))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill: output size overflow".into()))?;
    let q_need = batch
        .checked_mul(n_head)
        .and_then(|v| v.checked_mul(seq_len))
        .and_then(|v| v.checked_mul(dk))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill: q size overflow".into()))?;
    let k_need = batch
        .checked_mul(n_kv)
        .and_then(|v| v.checked_mul(cap))
        .and_then(|v| v.checked_mul(dk))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill: k size overflow".into()))?;
    let v_need = batch
        .checked_mul(n_kv)
        .and_then(|v| v.checked_mul(cap))
        .and_then(|v| v.checked_mul(dv))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill: v size overflow".into()))?;

    let kv_dt = check_kv_dtype("sdpa_prefill", k_buf, v_buf)?;
    let fmt = if kv_dt == DType::F16 { KvFmt::F16 } else { KvFmt::F32 };
    let qb = check_f32_buf("sdpa_prefill", "q", q, q_off, q_need)?;
    let kb = check_buf("sdpa_prefill", "k", k_buf, kv_dt, k_off, k_need)?;
    let vb = check_buf("sdpa_prefill", "v", v_buf, kv_dt, v_off, v_need)?;

    let out = d.alloc(DType::F32, out_elems)?;
    let lim = d.limits();
    let n_chunks = dv.div_ceil(32).clamp(1, 8);
    let wg = prefill_wg_size(n_chunks) as u32;
    if !lim.supports_workgroup([wg, 1, 1]) {
        return Err(Error::Msg(format!(
            "vulkan sdpa_prefill: workgroup ({wg}, 1, 1) exceeds device limits (max_invocations={}, max_size={:?})",
            lim.max_workgroup_invocations, lim.max_workgroup_size
        )));
    }
    let gx = seq_len.div_ceil(32);
    if gx > lim.max_groups_x as usize
        || n_head > lim.max_groups_x as usize
        || batch > lim.max_groups_x as usize
    {
        return Err(Error::Msg(format!(
            "vulkan sdpa_prefill: grid ({gx}, {n_head}, {batch}) exceeds max_groups_x {}",
            lim.max_groups_x
        )));
    }
    let key = format!("sdpa_prefill_{}_c{n_chunks}", fmt.tag());
    let push = Push::default()
        .us(batch)?
        .us(n_head)?
        .us(n_kv)?
        .us(seq_len)?
        .us(past)?
        .us(cap)?
        .us(dk)?
        .us(dv)?
        .u(u32::from(causal))
        .us(q_off)?
        .us(k_off)?
        .us(v_off)?
        .f(scale);
    d.launch_spirv(
        &key,
        |_| wgsl_to_spirv(&k_sdpa_prefill_wgsl_fmt(n_chunks, fmt)),
        &[qb, kb, vb, out.buf()],
        push,
        &[],
        [gx as u32, n_head as u32, batch as u32],
    )?;
    Ok(out)
}

/// Launch fused FlashAttention-2 prefill (`Br = 32, Bc = 32`) for Q8 KV.
#[allow(clippy::too_many_arguments)]
pub fn run_sdpa_prefill_q8(
    d: &VulkanDevice,
    q: &VulkanStorage,
    q_off: usize,
    k_codes: &VulkanStorage,
    k_off: usize,
    k_scales: &VulkanStorage,
    ks_off: usize,
    v_codes: &VulkanStorage,
    v_off: usize,
    v_scales: &VulkanStorage,
    vs_off: usize,
    batch: usize,
    n_head: usize,
    n_kv: usize,
    seq_len: usize,
    past: usize,
    cap: usize,
    dk: usize,
    dv: usize,
    k_nb: usize,
    v_nb: usize,
    scale: f32,
    causal: bool,
) -> Result<VulkanStorage> {
    if batch == 0 || seq_len == 0 {
        return d.alloc(DType::F32, 0);
    }
    let seq_total = past
        .checked_add(seq_len)
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill_q8: seq_total overflow".into()))?;
    if n_head == 0
        || n_kv == 0
        || n_head % n_kv != 0
        || dk == 0
        || dk > SDPA_MAX_HEAD_DIM
        || dv == 0
        || dv > SDPA_MAX_HEAD_DIM
        || seq_total > cap
    {
        return Err(Error::Msg(format!(
            "vulkan sdpa_prefill_q8: invalid dims (batch={batch}, n_head={n_head}, n_kv={n_kv}, seq_len={seq_len}, past={past}, cap={cap}, dk={dk}, dv={dv})"
        )));
    }
    validate_q8_params("sdpa_prefill_q8", dk, dv, k_nb, v_nb)?;
    let out_elems = batch
        .checked_mul(seq_len)
        .and_then(|v| v.checked_mul(n_head))
        .and_then(|v| v.checked_mul(dv))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill_q8: output size overflow".into()))?;
    let q_need = batch
        .checked_mul(n_head)
        .and_then(|v| v.checked_mul(seq_len))
        .and_then(|v| v.checked_mul(dk))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill_q8: q size overflow".into()))?;
    let k_need = batch
        .checked_mul(n_kv)
        .and_then(|v| v.checked_mul(cap))
        .and_then(|v| v.checked_mul(dk))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill_q8: k size overflow".into()))?;
    let ks_need = batch
        .checked_mul(n_kv)
        .and_then(|v| v.checked_mul(cap))
        .and_then(|v| v.checked_mul(k_nb))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill_q8: ks size overflow".into()))?;
    let v_need = batch
        .checked_mul(n_kv)
        .and_then(|v| v.checked_mul(cap))
        .and_then(|v| v.checked_mul(dv))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill_q8: v size overflow".into()))?;
    let vs_need = batch
        .checked_mul(n_kv)
        .and_then(|v| v.checked_mul(cap))
        .and_then(|v| v.checked_mul(v_nb))
        .ok_or_else(|| Error::Msg("vulkan sdpa_prefill_q8: vs size overflow".into()))?;

    let qb = check_f32_buf("sdpa_prefill_q8", "q", q, q_off, q_need)?;
    let kb = check_buf("sdpa_prefill_q8", "k_codes", k_codes, DType::U8, k_off, k_need)?;
    let ksb = check_f32_buf("sdpa_prefill_q8", "k_scales", k_scales, ks_off, ks_need)?;
    let vb = check_buf("sdpa_prefill_q8", "v_codes", v_codes, DType::U8, v_off, v_need)?;
    let vsb = check_f32_buf("sdpa_prefill_q8", "v_scales", v_scales, vs_off, vs_need)?;

    let out = d.alloc(DType::F32, out_elems)?;
    let lim = d.limits();
    // 6 shader storage buffers + 1 parameter storage buffer in `create_layouts`.
    if lim.max_storage_buffers < 7 {
        return Err(Error::Msg(format!(
            "vulkan sdpa_prefill_q8: requires >= 7 storage buffers, device supports {}",
            lim.max_storage_buffers
        )));
    }
    let n_chunks = dv.div_ceil(32).clamp(1, 8);
    let wg = prefill_wg_size(n_chunks) as u32;
    if !lim.supports_workgroup([wg, 1, 1]) {
        return Err(Error::Msg(format!(
            "vulkan sdpa_prefill_q8: workgroup ({wg}, 1, 1) exceeds device limits (max_invocations={}, max_size={:?})",
            lim.max_workgroup_invocations, lim.max_workgroup_size
        )));
    }
    let gx = seq_len.div_ceil(32);
    if gx > lim.max_groups_x as usize
        || n_head > lim.max_groups_x as usize
        || batch > lim.max_groups_x as usize
    {
        return Err(Error::Msg(format!(
            "vulkan sdpa_prefill_q8: grid ({gx}, {n_head}, {batch}) exceeds max_groups_x {}",
            lim.max_groups_x
        )));
    }
    let key = format!("sdpa_prefill_q8_c{n_chunks}");
    let push = Push::default()
        .us(batch)?
        .us(n_head)?
        .us(n_kv)?
        .us(seq_len)?
        .us(past)?
        .us(cap)?
        .us(dk)?
        .us(dv)?
        .us(k_nb)?
        .us(v_nb)?
        .u(u32::from(causal))
        .us(q_off)?
        .us(k_off)?
        .us(ks_off)?
        .us(v_off)?
        .us(vs_off)?
        .f(scale);
    d.launch_spirv(
        &key,
        |_| wgsl_to_spirv(&k_sdpa_prefill_q8_wgsl(n_chunks)),
        &[qb, kb, ksb, vb, vsb, out.buf()],
        push,
        &[],
        [gx as u32, n_head as u32, batch as u32],
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdpa_wgsl_compiles_to_spirv() -> Result<()> {
        for fmt in [KvFmt::F32, KvFmt::F16, KvFmt::Q8] {
            let _ = wgsl_to_spirv(&k_sdpa_decode_wgsl_fmt(false, fmt))?;
            let _ = wgsl_to_spirv(&k_sdpa_decode_wgsl_fmt(true, fmt))?;
            for c in 1..=8 {
                let _ = wgsl_to_spirv(&k_sdpa_prefill_wgsl_fmt(c, fmt))?;
            }
        }
        let _ = wgsl_to_spirv(&k_sdpa_decode_combine_wgsl())?;
        let _ = wgsl_to_spirv(&k_kv_append_f16_wgsl())?;
        let _ = wgsl_to_spirv(&k_cast_f32_to_f16_clamped_wgsl())?;
        let _ = wgsl_to_spirv(&k_kv_append_q8_wgsl(true))?;
        let _ = wgsl_to_spirv(&k_kv_append_q8_wgsl(false))?;
        let _ = wgsl_to_spirv(&k_kv_dequant_q8_f32_wgsl())?;
        Ok(())
    }

    #[test]
    fn sdpa_decode_splits_policy() {
        assert_eq!(sdpa_decode_splits(8, 1), 1);
        assert_eq!(sdpa_decode_splits(8, 512), 1);
        assert!(sdpa_decode_splits(8, 513) >= 2);
        assert!(sdpa_decode_splits(1, 4096) <= MAX_SPLITS);
        assert!(sdpa_decode_splits(1024, 513) >= 2);
        // No split should ever be empty for seq_total > 512.
        for n_head in [1usize, 4, 8, 32, 128] {
            for seq_total in [513usize, 514, 1024, 2048] {
                let s = sdpa_decode_splits(n_head, seq_total);
                let chunk = seq_total.div_ceil(s);
                assert!((s - 1) * chunk < seq_total, "empty split: n_head={n_head} seq={seq_total} s={s}");
            }
        }
    }

    #[test]
    fn sdpa_decode_scratch_reuses_and_grows() -> Result<()> {
        let Some(dev) = super::super::find_vulkan_device(None, |d| d.limits().subgroup_arithmetic)
        else {
            eprintln!("skipping sdpa_decode_scratch_reuses_and_grows: no Vulkan device with subgroup arithmetic");
            return Ok(());
        };
        let (n_head, n_kv, dk, dv, cap) = (8usize, 2usize, 64usize, 64usize, 2048usize);
        let q = VulkanStorage::from_vec(vec![0.1f32; n_head * dk], &dev)?;
        let k = VulkanStorage::from_vec(vec![0.05f32; n_kv * cap * dk], &dev)?;
        let v = VulkanStorage::from_vec(vec![0.02f32; n_kv * cap * dv], &dev)?;
        let scale = 1.0f32 / (dk as f32).sqrt();
        let mut scratch: Option<VulkanSplitScratch> = None;

        let _ = run_sdpa_decode(&dev, &q, 0, &k, 0, &v, 0, &mut scratch, n_head, n_kv, 512, cap, dk, dv, scale)?;
        assert!(scratch.is_none(), "seq_total <= 512 must not allocate split scratch");

        let _ = run_sdpa_decode(&dev, &q, 0, &k, 0, &v, 0, &mut scratch, n_head, n_kv, 513, cap, dk, dv, scale)?;
        let first_caps = scratch.as_ref().expect("split scratch allocated").caps();
        let first_ptr = scratch.as_ref().unwrap().ml.buffer;

        // Same n_splits bucket (513 -> 514) must reuse the exact scratch buffer.
        let _ = run_sdpa_decode(&dev, &q, 0, &k, 0, &v, 0, &mut scratch, n_head, n_kv, 514, cap, dk, dv, scale)?;
        let reuse_caps = scratch.as_ref().unwrap().caps();
        let reuse_ptr = scratch.as_ref().unwrap().ml.buffer;
        assert_eq!(reuse_caps, first_caps, "513 -> 514 should keep the same split capacity");
        assert_eq!(reuse_ptr, first_ptr, "scratch buffer should be reused");

        let _ = run_sdpa_decode(&dev, &q, 0, &k, 0, &v, 0, &mut scratch, n_head, n_kv, 1024, cap, dk, dv, scale)?;
        let grown_caps = scratch.as_ref().unwrap().caps();
        assert!(grown_caps.0 >= first_caps.0 && grown_caps.1 >= first_caps.1);
        Ok(())
    }

    #[test]
    fn sdpa_decode_neg_inf_scores_stay_finite() -> Result<()> {
        let Some(dev) = super::super::find_vulkan_device(None, |d| d.limits().subgroup_arithmetic)
        else {
            eprintln!("skipping sdpa_decode_neg_inf_scores_stay_finite: no Vulkan device with subgroup arithmetic");
            return Ok(());
        };
        let (n_head, n_kv, dk, dv) = (4usize, 2usize, 64usize, 64usize);
        let scale = 1.0f32 / (dk as f32).sqrt();
        let read_f32 = |s: &VulkanStorage| -> Result<Vec<f32>> {
            let bytes = s.get_bytes(n_head * dv * 4)?;
            Ok(bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        };
        let q = VulkanStorage::from_vec(vec![1.0f32; n_head * dk], &dev)?;
        let mut scratch: Option<VulkanSplitScratch> = None;

        for seq_total in [4usize, 513usize] {
            // Case 1: all keys produce -inf scores (64 * -1e38 * 0.125 overflows f32 to -inf).
            let k_all_neg = VulkanStorage::from_vec(vec![-1.0e38f32; n_kv * seq_total * dk], &dev)?;
            let v_ones = VulkanStorage::from_vec(vec![1.0f32; n_kv * seq_total * dv], &dev)?;
            let out = run_sdpa_decode(
                &dev, &q, 0, &k_all_neg, 0, &v_ones, 0, &mut scratch,
                n_head, n_kv, seq_total, seq_total, dk, dv, scale,
            )?;
            let vals = read_f32(&out)?;
            assert!(
                vals.iter().all(|&x| x.is_finite() && x == 0.0),
                "seq_total={seq_total}: expected all 0.0 for all -inf scores, got {:?}",
                &vals[..8.min(vals.len())]
            );

            // Case 2: earlier tiles/splits are all -inf, final key is finite (0.0 score, V=7.0).
            let mut k_mix = vec![-1.0e38f32; n_kv * seq_total * dk];
            let mut v_mix = vec![1.0f32; n_kv * seq_total * dv];
            for kv in 0..n_kv {
                let last_k = (kv * seq_total + seq_total - 1) * dk;
                k_mix[last_k..last_k + dk].fill(0.0);
                let last_v = (kv * seq_total + seq_total - 1) * dv;
                v_mix[last_v..last_v + dv].fill(7.0);
            }
            let k_mix = VulkanStorage::from_vec(k_mix, &dev)?;
            let v_mix = VulkanStorage::from_vec(v_mix, &dev)?;
            let out = run_sdpa_decode(
                &dev, &q, 0, &k_mix, 0, &v_mix, 0, &mut scratch,
                n_head, n_kv, seq_total, seq_total, dk, dv, scale,
            )?;
            let vals = read_f32(&out)?;
            assert!(
                vals.iter().all(|&x| x.is_finite() && (x - 7.0).abs() <= 1e-4),
                "seq_total={seq_total}: expected all 7.0 for mixed -inf/finite scores, got {:?}",
                &vals[..8.min(vals.len())]
            );
        }
        Ok(())
    }
}
