//! Portable WGSL compute kernels fusing hot Vulkan decode operations:
//!
//! - `k_swiglu_f32`: `out[i] = silu(gate[i]) * up[i]` in a single dispatch.
//! - `k_residual_add_rms_norm_f32`: `out_sum = x + h; out_norm = rms_norm(out_sum, w, eps)`
//!   in a single dispatch reading `x` and `h` once.
//! - `k_qk_norm_rope_kv_append_{f32,f16}`: single-token decode fusion of per-head
//!   Q/K RMSNorm, NEOX/interleaved RoPE (including partial `n_rot <= hd` and
//!   strided gated Q), and F32 or packed clamped F16 KV cache append.
//!
//! None of these kernels require `shader_f16` or subgroup extensions; packed F16
//! writes use `pack2x16float` with NaN-preserving `±65504.0` clamping so they run
//! cleanly on Intel ANV, NVIDIA, AMD RADV, and llvmpipe.

use super::kernels::{wgsl_to_spirv, Buf, Push};
use super::{VulkanDevice, VulkanStorage};
use crate::{DType, Error, Result};

/// Maximum head dimension supported by `k_qk_norm_rope_kv_append`.
pub const QK_FUSE_MAX_HEAD_DIM: usize = 256;

/// Shared WGSL helper: NaN-preserving clamp to IEEE-754 binary16 finite range `±65504.0`.
pub(super) const WGSL_CLAMP_F16_FN: &str = r#"
fn clamp_f16(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits <= 0x7F800000u && abs_bits > 0x477FE000u) {
        return select(65504.0, -65504.0, (bits & 0x80000000u) != 0u);
    }
    return x;
}
"#;

fn check_f32_range(
    label: &str,
    name: &str,
    s: &VulkanStorage,
    off: usize,
    need: usize,
) -> Result<Buf> {
    if s.dtype != DType::F32 {
        return Err(Error::Msg(format!(
            "vulkan {label}: {name} must be F32, got {:?}",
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
        .ok_or_else(|| Error::Msg(format!("vulkan {label}: {name} offset overflow")))?;
    let req_bytes = (end as u64)
        .checked_mul(4)
        .ok_or_else(|| Error::Msg(format!("vulkan {label}: {name} byte size overflow")))?;
    if end > s.numel || req_bytes > buf.bytes {
        return Err(Error::Msg(format!(
            "vulkan {label}: {name} range [{off}..{end}) out of bounds (numel={}, bytes={})",
            s.numel, buf.bytes
        )));
    }
    Ok(buf)
}

fn check_kv_dst_range(
    label: &str,
    name: &str,
    s: &VulkanStorage,
    dtype: DType,
    off: usize,
    need: usize,
) -> Result<Buf> {
    if s.dtype != dtype {
        return Err(Error::Msg(format!(
            "vulkan {label}: {name} must be {dtype:?}, got {:?}",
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
        .ok_or_else(|| Error::Msg(format!("vulkan {label}: {name} offset overflow")))?;
    let raw_bytes = (end as u64)
        .checked_mul(dtype.size_in_bytes() as u64)
        .ok_or_else(|| Error::Msg(format!("vulkan {label}: {name} byte size overflow")))?;
    let req_bytes = if dtype == DType::F16 {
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

/// WGSL source for fused `out[i] = silu(gate[i]) * up[i]`.
///
/// Push constants: `n, gate_off, up_off, stride`.
/// Bindings: `GATE (r), UP (r), OUT (rw)`.
pub fn k_swiglu_f32_wgsl(wg: usize) -> String {
    assert!(wg.is_power_of_two() && (64..=256).contains(&wg));
    format!(
        r#"
struct PC {{
    n: u32,
    gate_off: u32,
    up_off: u32,
    stride: u32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> GATE: array<f32>;
@group(0) @binding(1) var<storage, read> UP: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;

fn silu_f32(x: f32) -> f32 {{
    if (x >= 0.0) {{
        return x / (1.0 + exp(-x));
    }}
    let e = exp(x);
    return (x * e) / (1.0 + e);
}}

@compute @workgroup_size({wg}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let gid = wid.x * {wg}u + lid.x;
    for (var i = gid; i < pc.n; i += pc.stride) {{
        OUT[i] = silu_f32(GATE[pc.gate_off + i]) * UP[pc.up_off + i];
    }}
}}
"#
    )
}

/// WGSL source for fused `out_sum = x + h; out_norm = rms_norm(out_sum, w, eps)`.
///
/// One workgroup per row. Push constants: `rows, ncols, x_off, h_off, w_off, eps`.
/// Bindings: `X (r), H (r), W (r), OUT_SUM (rw), OUT_NORM (rw)`.
pub fn k_residual_add_rms_norm_f32_wgsl(wg: usize) -> String {
    assert!(wg.is_power_of_two() && (64..=256).contains(&wg));
    format!(
        r#"
struct PC {{
    rows: u32,
    ncols: u32,
    x_off: u32,
    h_off: u32,
    w_off: u32,
    eps: f32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> H: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> OUT_SUM: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT_NORM: array<f32>;
var<workgroup> red: array<f32, {wg}>;

@compute @workgroup_size({wg}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let row = wid.x;
    if (row >= pc.rows) {{
        return;
    }}
    let base = row * pc.ncols;
    let xb = pc.x_off + base;
    let hb = pc.h_off + base;
    var sum_sq = 0.0;
    for (var c = tid; c < pc.ncols; c += {wg}u) {{
        let s = X[xb + c] + H[hb + c];
        OUT_SUM[base + c] = s;
        sum_sq = fma(s, s, sum_sq);
    }}
    red[tid] = sum_sq;
    workgroupBarrier();
    var step = {wg}u >> 1u;
    loop {{
        if (step == 0u) {{
            break;
        }}
        if (tid < step) {{
            red[tid] += red[tid + step];
        }}
        workgroupBarrier();
        step >>= 1u;
    }}
    let inv_rms = inverseSqrt(red[0] / f32(pc.ncols) + pc.eps);
    for (var c = tid; c < pc.ncols; c += {wg}u) {{
        OUT_NORM[base + c] = (OUT_SUM[base + c] * inv_rms) * W[pc.w_off + c];
    }}
}}
"#
    )
}

/// WGSL source for fused single-token decode `qk_norm + rope + kv_append`.
///
/// Grid: `[n_head + n_kv, 1, 1]`, workgroup size `64`.
/// - `wid.x < n_head`: normalize (optional) + rotate `Q[h]` → `Q_OUT[h]`.
/// - `wid.x >= n_head`: copy `V[kv_h]` → `V_DST[kv_h, pos]`, normalize (optional)
///   + rotate `K[kv_h]` → `K_DST[kv_h, pos]`.
///
/// For `kv_f16 = true`, `K_DST` and `V_DST` are packed `array<u32>` written via
/// `pack2x16float` with NaN-preserving clamp to `±65504.0` (caller guarantees
/// even `hd`, `kd_off`, and `vd_off`).
///
/// Bindings: `Q_IN(0), K_IN(1), V_IN(2), Q_NORM(3), K_NORM(4), COS(5), SIN(6),
///            Q_OUT(7 rw), K_DST(8 rw), V_DST(9 rw)`.
pub fn k_qk_norm_rope_kv_append_wgsl(kv_f16: bool) -> String {
    let kv_ty = if kv_f16 { "u32" } else { "f32" };
    let clamp_fn = if kv_f16 { WGSL_CLAMP_F16_FN } else { "" };
    let store_v = if kv_f16 {
        r#"        let hd2 = pc.hd >> 1u;
        let vd_word = (pc.vd_off + (kv_h * pc.cap + pc.pos) * pc.hd) >> 1u;
        for (var d2 = tid; d2 < hd2; d2 += 64u) {
            let d = d2 << 1u;
            let v0 = clamp_f16(V_IN[v_base + d]);
            let v1 = clamp_f16(V_IN[v_base + d + 1u]);
            V_DST[vd_word + d2] = pack2x16float(vec2<f32>(v0, v1));
        }"#
    } else {
        r#"        let vd_base = pc.vd_off + (kv_h * pc.cap + pc.pos) * pc.hd;
        for (var d = tid; d < pc.hd; d += 64u) {
            V_DST[vd_base + d] = V_IN[v_base + d];
        }"#
    };
    let store_k = if kv_f16 {
        r#"        let kd_word = (pc.kd_off + (kv_h * pc.cap + pc.pos) * pc.hd) >> 1u;
        for (var d2 = tid; d2 < hd2; d2 += 64u) {
            let d = d2 << 1u;
            let k0 = clamp_f16(out_sh[d]);
            let k1 = clamp_f16(out_sh[d + 1u]);
            K_DST[kd_word + d2] = pack2x16float(vec2<f32>(k0, k1));
        }"#
    } else {
        r#"        let kd_base = pc.kd_off + (kv_h * pc.cap + pc.pos) * pc.hd;
        for (var d = tid; d < pc.hd; d += 64u) {
            K_DST[kd_base + d] = out_sh[d];
        }"#
    };
    format!(
        r#"
struct PC {{
    n_head: u32,
    n_kv: u32,
    cap: u32,
    pos: u32,
    hd: u32,
    q_head_stride: u32,
    n_rot: u32,
    interleaved: u32,
    has_q_norm: u32,
    has_k_norm: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    qn_off: u32,
    kn_off: u32,
    c_off: u32,
    s_off: u32,
    kd_off: u32,
    vd_off: u32,
    q_eps: f32,
    k_eps: f32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> Q_IN: array<f32>;
@group(0) @binding(1) var<storage, read> K_IN: array<f32>;
@group(0) @binding(2) var<storage, read> V_IN: array<f32>;
@group(0) @binding(3) var<storage, read> Q_NORM: array<f32>;
@group(0) @binding(4) var<storage, read> K_NORM: array<f32>;
@group(0) @binding(5) var<storage, read> COS: array<f32>;
@group(0) @binding(6) var<storage, read> SIN: array<f32>;
@group(0) @binding(7) var<storage, read_write> Q_OUT: array<f32>;
@group(0) @binding(8) var<storage, read_write> K_DST: array<{kv_ty}>;
@group(0) @binding(9) var<storage, read_write> V_DST: array<{kv_ty}>;

var<workgroup> x_sh: array<f32, {QK_FUSE_MAX_HEAD_DIM}>;
var<workgroup> out_sh: array<f32, {QK_FUSE_MAX_HEAD_DIM}>;
var<workgroup> red: array<f32, 64>;
{clamp_fn}
fn wg_inv_rms(tid: u32, hd: u32, eps: f32) -> f32 {{
    var sum_sq = 0.0;
    for (var d = tid; d < hd; d += 64u) {{
        let v = x_sh[d];
        sum_sq = fma(v, v, sum_sq);
    }}
    red[tid] = sum_sq;
    workgroupBarrier();
    var step = 32u;
    loop {{
        if (step == 0u) {{
            break;
        }}
        if (tid < step) {{
            red[tid] += red[tid + step];
        }}
        workgroupBarrier();
        step >>= 1u;
    }}
    return inverseSqrt(red[0] / f32(hd) + eps);
}}

fn apply_rope_to_out(tid: u32, half_rot: u32, cs_base: u32) {{
    if (pc.interleaved != 0u) {{
        for (var i = tid; i < half_rot; i += 64u) {{
            let c = COS[pc.c_off + cs_base + i];
            let s = SIN[pc.s_off + cs_base + i];
            let d0 = i << 1u;
            let d1 = d0 + 1u;
            let x0 = x_sh[d0];
            let x1 = x_sh[d1];
            out_sh[d0] = x0 * c - x1 * s;
            out_sh[d1] = x0 * s + x1 * c;
        }}
    }} else {{
        for (var i = tid; i < half_rot; i += 64u) {{
            let c = COS[pc.c_off + cs_base + i];
            let s = SIN[pc.s_off + cs_base + i];
            let d0 = i;
            let d1 = i + half_rot;
            let x0 = x_sh[d0];
            let x1 = x_sh[d1];
            out_sh[d0] = x0 * c - x1 * s;
            out_sh[d1] = x0 * s + x1 * c;
        }}
    }}
    for (var d = pc.n_rot + tid; d < pc.hd; d += 64u) {{
        out_sh[d] = x_sh[d];
    }}
}}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let w = wid.x;
    let half_rot = pc.n_rot >> 1u;
    let cs_base = pc.pos * half_rot;

    if (w < pc.n_head) {{
        let h = w;
        let q_base = pc.q_off + h * pc.q_head_stride;
        for (var d = tid; d < pc.hd; d += 64u) {{
            x_sh[d] = Q_IN[q_base + d];
        }}
        workgroupBarrier();
        if (pc.has_q_norm != 0u) {{
            let inv_rms = wg_inv_rms(tid, pc.hd, pc.q_eps);
            for (var d = tid; d < pc.hd; d += 64u) {{
                x_sh[d] = (x_sh[d] * inv_rms) * Q_NORM[pc.qn_off + d];
            }}
            workgroupBarrier();
        }}
        apply_rope_to_out(tid, half_rot, cs_base);
        workgroupBarrier();
        let qo_base = h * pc.hd;
        for (var d = tid; d < pc.hd; d += 64u) {{
            Q_OUT[qo_base + d] = out_sh[d];
        }}
    }} else {{
        let kv_h = w - pc.n_head;
        let v_base = pc.v_off + kv_h * pc.hd;
{store_v}
        let k_base = pc.k_off + kv_h * pc.hd;
        for (var d = tid; d < pc.hd; d += 64u) {{
            x_sh[d] = K_IN[k_base + d];
        }}
        workgroupBarrier();
        if (pc.has_k_norm != 0u) {{
            let inv_rms = wg_inv_rms(tid, pc.hd, pc.k_eps);
            for (var d = tid; d < pc.hd; d += 64u) {{
                x_sh[d] = (x_sh[d] * inv_rms) * K_NORM[pc.kn_off + d];
            }}
            workgroupBarrier();
        }}
        apply_rope_to_out(tid, half_rot, cs_base);
        workgroupBarrier();
{store_k}
    }}
}}
"#
    )
}

/// Launch fused F32 SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
pub fn run_swiglu_f32(
    d: &VulkanDevice,
    gate: &VulkanStorage,
    gate_off: usize,
    up: &VulkanStorage,
    up_off: usize,
    n: usize,
) -> Result<VulkanStorage> {
    let out = d.alloc(DType::F32, n)?;
    if n == 0 {
        return Ok(out);
    }
    let gb = check_f32_range("swiglu_f32", "gate", gate, gate_off, n)?;
    let ub = check_f32_range("swiglu_f32", "up", up, up_off, n)?;
    let lim = d.limits();
    let wg = if lim.supports_workgroup([256, 1, 1]) { 256 } else { 64 };
    let groups = n
        .div_ceil(wg)
        .min(lim.max_groups_x as usize)
        .max(1);
    let stride = groups * wg;
    let push = Push::default()
        .us(n)?
        .us(gate_off)?
        .us(up_off)?
        .us(stride)?;
    let key = format!("swiglu_f32_wg{wg}");
    d.launch_spirv(
        &key,
        |_| wgsl_to_spirv(&k_swiglu_f32_wgsl(wg)),
        &[gb, ub, out.buf()],
        push,
        &[],
        [groups as u32, 1, 1],
    )?;
    Ok(out)
}

/// Launch fused F32 `out_sum = x + h; out_norm = rms_norm(out_sum, w, eps)`.
#[allow(clippy::too_many_arguments)]
pub fn run_residual_add_rms_norm_f32(
    d: &VulkanDevice,
    x: &VulkanStorage,
    x_off: usize,
    h: &VulkanStorage,
    h_off: usize,
    w: &VulkanStorage,
    w_off: usize,
    rows: usize,
    ncols: usize,
    eps: f32,
) -> Result<(VulkanStorage, VulkanStorage)> {
    let total = rows
        .checked_mul(ncols)
        .ok_or_else(|| Error::Msg("vulkan residual_add_rms_norm_f32: size overflow".into()))?;
    if total == 0 || ncols == 0 {
        return Err(Error::Msg(
            "vulkan residual_add_rms_norm_f32: rows and ncols must be non-zero".into(),
        ));
    }
    let lim = d.limits();
    if rows > lim.max_groups_x as usize {
        return Err(Error::Msg(format!(
            "vulkan residual_add_rms_norm_f32: rows={rows} exceeds max_groups_x {}",
            lim.max_groups_x
        )));
    }
    let xb = check_f32_range("residual_add_rms_norm_f32", "x", x, x_off, total)?;
    let hb = check_f32_range("residual_add_rms_norm_f32", "h", h, h_off, total)?;
    let wb = check_f32_range("residual_add_rms_norm_f32", "w", w, w_off, ncols)?;
    let out_sum = d.alloc(DType::F32, total)?;
    let out_norm = d.alloc(DType::F32, total)?;
    let wg = if ncols >= 256 && lim.supports_workgroup([256, 1, 1]) {
        256
    } else if ncols >= 128 && lim.supports_workgroup([128, 1, 1]) {
        128
    } else {
        64
    };
    let push = Push::default()
        .us(rows)?
        .us(ncols)?
        .us(x_off)?
        .us(h_off)?
        .us(w_off)?
        .f(eps);
    let key = format!("residual_add_rms_norm_f32_wg{wg}");
    // Writes out_sum (3) and out_norm (4).
    d.launch_spirv_writes(
        &key,
        |_| wgsl_to_spirv(&k_residual_add_rms_norm_f32_wgsl(wg)),
        &[xb, hb, wb, out_sum.buf(), out_norm.buf()],
        (1 << 3) | (1 << 4),
        push,
        &[],
        [rows as u32, 1, 1],
    )?;
    Ok((out_sum, out_norm))
}

/// Launch fused single-token decode `qk_norm + rope + kv_append` (F32 or F16 KV).
///
/// Returns `q_out` (`[n_head * hd]` F32) after writing normalized/rotated `K` and
/// raw `V` into `k_dst`/`v_dst` at position `pos`.
#[allow(clippy::too_many_arguments)]
pub fn run_qk_norm_rope_kv_append(
    d: &VulkanDevice,
    q_in: &VulkanStorage,
    q_off: usize,
    k_in: &VulkanStorage,
    k_off: usize,
    v_in: &VulkanStorage,
    v_off: usize,
    q_norm: Option<(&VulkanStorage, usize, f32)>,
    k_norm: Option<(&VulkanStorage, usize, f32)>,
    cos: &VulkanStorage,
    cos_off: usize,
    sin: &VulkanStorage,
    sin_off: usize,
    k_dst: &VulkanStorage,
    kd_off: usize,
    v_dst: &VulkanStorage,
    vd_off: usize,
    n_head: usize,
    n_kv: usize,
    cap: usize,
    pos: usize,
    hd: usize,
    q_head_stride: usize,
    n_rot: usize,
    interleaved: bool,
) -> Result<VulkanStorage> {
    if n_head == 0
        || n_kv == 0
        || hd == 0
        || hd > QK_FUSE_MAX_HEAD_DIM
        || hd % 2 != 0
        || n_rot > hd
        || n_rot % 2 != 0
        || q_head_stride < hd
        || pos >= cap
    {
        return Err(Error::Msg(format!(
            "vulkan qk_norm_rope_kv_append: invalid params (n_head={n_head}, n_kv={n_kv}, cap={cap}, pos={pos}, hd={hd}, q_head_stride={q_head_stride}, n_rot={n_rot})"
        )));
    }
    let kv_dt = k_dst.dtype;
    if v_dst.dtype != kv_dt || !matches!(kv_dt, DType::F32 | DType::F16) {
        return Err(Error::Msg(format!(
            "vulkan qk_norm_rope_kv_append: k_dst/v_dst must match F32 or F16, got k={kv_dt:?}, v={:?}",
            v_dst.dtype
        )));
    }
    let kv_f16 = kv_dt == DType::F16;
    if kv_f16 && (kd_off % 2 != 0 || vd_off % 2 != 0) {
        return Err(Error::Msg(format!(
            "vulkan qk_norm_rope_kv_append: F16 dst offsets must be even (kd_off={kd_off}, vd_off={vd_off})"
        )));
    }
    // 10 shader storage buffers + 1 parameter storage buffer in `create_layouts`.
    if d.limits().max_storage_buffers < 11 {
        return Err(Error::Msg(format!(
            "vulkan qk_norm_rope_kv_append: requires >= 11 storage buffers, device supports {}",
            d.limits().max_storage_buffers
        )));
    }
    let groups = n_head
        .checked_add(n_kv)
        .ok_or_else(|| Error::Msg("vulkan qk_norm_rope_kv_append: group overflow".into()))?;
    if groups > d.limits().max_groups_x as usize {
        return Err(Error::Msg(format!(
            "vulkan qk_norm_rope_kv_append: groups={groups} exceeds max_groups_x {}",
            d.limits().max_groups_x
        )));
    }
    let q_need = n_head
        .checked_sub(1)
        .and_then(|v| v.checked_mul(q_head_stride))
        .and_then(|v| v.checked_add(hd))
        .ok_or_else(|| Error::Msg("vulkan qk_norm_rope_kv_append: q size overflow".into()))?;
    let kv_in_need = n_kv
        .checked_mul(hd)
        .ok_or_else(|| Error::Msg("vulkan qk_norm_rope_kv_append: kv size overflow".into()))?;
    let kv_dst_need = n_kv
        .checked_mul(cap)
        .and_then(|v| v.checked_mul(hd))
        .ok_or_else(|| Error::Msg("vulkan qk_norm_rope_kv_append: kv dst overflow".into()))?;
    let half_rot = n_rot / 2;
    let cs_need = pos
        .checked_add(1)
        .and_then(|v| v.checked_mul(half_rot))
        .ok_or_else(|| Error::Msg("vulkan qk_norm_rope_kv_append: cos/sin overflow".into()))?;

    let qb = check_f32_range("qk_norm_rope_kv_append", "q_in", q_in, q_off, q_need)?;
    let kb = check_f32_range("qk_norm_rope_kv_append", "k_in", k_in, k_off, kv_in_need)?;
    let vb = check_f32_range("qk_norm_rope_kv_append", "v_in", v_in, v_off, kv_in_need)?;
    let (qnb, qn_off, q_eps, has_qn) = match q_norm {
        Some((w, off, eps)) => (
            check_f32_range("qk_norm_rope_kv_append", "q_norm", w, off, hd)?,
            off,
            eps,
            1u32,
        ),
        None => (qb, 0usize, 0.0f32, 0u32),
    };
    let (knb, kn_off, k_eps, has_kn) = match k_norm {
        Some((w, off, eps)) => (
            check_f32_range("qk_norm_rope_kv_append", "k_norm", w, off, hd)?,
            off,
            eps,
            1u32,
        ),
        None => (kb, 0usize, 0.0f32, 0u32),
    };
    let cb = check_f32_range("qk_norm_rope_kv_append", "cos", cos, cos_off, cs_need)?;
    let sb = check_f32_range("qk_norm_rope_kv_append", "sin", sin, sin_off, cs_need)?;
    let kdb = check_kv_dst_range("qk_norm_rope_kv_append", "k_dst", k_dst, kv_dt, kd_off, kv_dst_need)?;
    let vdb = check_kv_dst_range("qk_norm_rope_kv_append", "v_dst", v_dst, kv_dt, vd_off, kv_dst_need)?;
    let q_out = d.alloc(DType::F32, n_head * hd)?;

    let push = Push::default()
        .us(n_head)?
        .us(n_kv)?
        .us(cap)?
        .us(pos)?
        .us(hd)?
        .us(q_head_stride)?
        .us(n_rot)?
        .u(u32::from(interleaved))
        .u(has_qn)
        .u(has_kn)
        .us(q_off)?
        .us(k_off)?
        .us(v_off)?
        .us(qn_off)?
        .us(kn_off)?
        .us(cos_off)?
        .us(sin_off)?
        .us(kd_off)?
        .us(vd_off)?
        .f(q_eps)
        .f(k_eps);
    let key = if kv_f16 {
        "qk_norm_rope_kv_append_f16"
    } else {
        "qk_norm_rope_kv_append_f32"
    };
    // Writes q_out (7), k_dst (8), and v_dst (9).
    d.launch_spirv_writes(
        key,
        |_| wgsl_to_spirv(&k_qk_norm_rope_kv_append_wgsl(kv_f16)),
        &[qb, kb, vb, qnb, knb, cb, sb, q_out.buf(), kdb, vdb],
        (1 << 7) | (1 << 8) | (1 << 9),
        push,
        &[],
        [groups as u32, 1, 1],
    )?;
    Ok(q_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fusion_wgsl_compiles_to_spirv() -> Result<()> {
        for wg in [64usize, 128, 256] {
            let _ = wgsl_to_spirv(&k_swiglu_f32_wgsl(wg))?;
            let _ = wgsl_to_spirv(&k_residual_add_rms_norm_f32_wgsl(wg))?;
        }
        let _ = wgsl_to_spirv(&k_qk_norm_rope_kv_append_wgsl(false))?;
        let _ = wgsl_to_spirv(&k_qk_norm_rope_kv_append_wgsl(true))?;
        Ok(())
    }
}
