//! On-device Vulkan `argmax_f32` fast path (WGSL → SPIR-V via `naga`).
//!
//! Two-stage workgroup reduction over contiguous F32 logits `[n]`, copying only
//! a single 4-byte `u32` token index back to host.
//!
//! Semantics match CUDA `argmax.cu` and Rust `Iterator::max_by` with
//! `partial_cmp().unwrap_or(Ordering::Equal)`:
//! - Highest index wins on equal maximum (including `-0.0 == +0.0`).
//! - Uses IEEE-754 bit-level order mapping (`f32_to_ordered_u32`) and bit-level
//!   NaN/Inf detection so behavior is 100% immune to driver fast-math quirks.
//! - When `reject_non_finite` is true, any NaN or ±inf writes `u32::MAX`,
//!   signalling the caller to fall back to CPU error reporting.
//! - When `reject_non_finite` is false and a NaN is present, thread 0 runs an
//!   exact left-to-right scan matching CPU `argmax` bit-for-bit.
//!
//! Uses only 3 KiB of workgroup shared memory and requires no subgroup
//! extensions, so it runs on every Vulkan 1.1+ device supporting
//! `@workgroup_size(256, 1, 1)`.

use super::kernels::{wgsl_to_spirv, Buf, Push};
use super::{DeviceId, VulkanDevice, VulkanStorage};
use crate::{DType, Error, Result};

const ARGMAX_WG: usize = 256;
const ARGMAX_ITEMS_PER_THREAD: usize = 4;
const ARGMAX_MAX_BLOCKS: usize = 256;
const ARGMAX_INVALID_IDX: u32 = u32::MAX;

/// Reusable per-session Vulkan scratch buffers (~3 KiB total) for the two-stage
/// `argmax_f32` reduction.
pub struct VulkanArgmaxScratch {
    device_id: DeviceId,
    partial_vals: VulkanStorage,
    partial_idxs: VulkanStorage,
    partial_flags: VulkanStorage,
    out_idx: VulkanStorage,
}

impl VulkanArgmaxScratch {
    fn new(dev: &VulkanDevice) -> Result<Self> {
        let partial_vals = dev.alloc(DType::U32, ARGMAX_MAX_BLOCKS)?;
        let partial_idxs = dev.alloc(DType::U32, ARGMAX_MAX_BLOCKS)?;
        let partial_flags = dev.alloc(DType::U32, ARGMAX_MAX_BLOCKS)?;
        let out_idx = dev.alloc(DType::U32, 1)?;
        Ok(Self {
            device_id: dev.id(),
            partial_vals,
            partial_idxs,
            partial_flags,
            out_idx,
        })
    }
}

const ARGMAX_WGSL_HELPERS: &str = r#"
const WG: u32 = 256u;
const INVALID_IDX: u32 = 0xFFFFFFFFu;

fn f32_is_non_finite(bits: u32) -> bool {
    return (bits & 0x7F800000u) == 0x7F800000u;
}

fn f32_is_nan(bits: u32) -> bool {
    return (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

fn f32_is_bad(bits: u32, reject_non_finite: u32) -> u32 {
    if (reject_non_finite != 0u) {
        return select(0u, 1u, f32_is_non_finite(bits));
    }
    return select(0u, 1u, f32_is_nan(bits));
}

// Monotonic u32 ordering for all non-NaN IEEE-754 floats, normalizing -0.0 to +0.0.
// Strictly greater than 0u for every non-NaN float (including -inf = 0x007FFFFFu).
fn f32_to_ordered_u32(bits_in: u32) -> u32 {
    var b = bits_in;
    if (b == 0x80000000u) {
        b = 0u;
    }
    if ((b & 0x80000000u) != 0u) {
        return ~b;
    }
    return b ^ 0x80000000u;
}

fn is_better(cand_ord: u32, cand_idx: u32, best_ord: u32, best_idx: u32) -> bool {
    if (cand_idx == INVALID_IDX) {
        return false;
    }
    if (best_idx == INVALID_IDX) {
        return true;
    }
    return (cand_ord > best_ord) || ((cand_ord == best_ord) && (cand_idx > best_idx));
}

// Exact left-to-right scan matching Rust's Iterator::max_by with
// partial_cmp().unwrap_or(Ordering::Equal), even when NaNs are present:
// keep current best iff `!best_nan && !v_nan && best_ord > v_ord`.
fn argmax_exact_scan(src_off: u32, n: u32) -> u32 {
    if (n == 0u) {
        return 0u;
    }
    var best_i = 0u;
    let b0 = bitcast<u32>(SRC[src_off]);
    var best_nan = f32_is_nan(b0);
    var best_ord = f32_to_ordered_u32(b0);
    for (var i = 1u; i < n; i++) {
        let bi = bitcast<u32>(SRC[src_off + i]);
        let v_nan = f32_is_nan(bi);
        let v_ord = f32_to_ordered_u32(bi);
        let gt = (!best_nan) && (!v_nan) && (best_ord > v_ord);
        if (!gt) {
            best_ord = v_ord;
            best_nan = v_nan;
            best_i = i;
        }
    }
    return best_i;
}
"#;

/// WGSL source for stage 1 of Vulkan `argmax_f32`.
///
/// Push constants: `src_off, n, num_blocks, reject_non_finite`.
/// Bindings: `SRC (read), PARTIAL_VALS (rw), PARTIAL_IDXS (rw), PARTIAL_FLAGS (rw)`.
pub fn k_argmax_f32_stage1_wgsl() -> String {
    format!(
        r#"
struct PC {{
    src_off: u32,
    n: u32,
    num_blocks: u32,
    reject_non_finite: u32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> SRC: array<f32>;
@group(0) @binding(1) var<storage, read_write> PARTIAL_VALS: array<u32>;
@group(0) @binding(2) var<storage, read_write> PARTIAL_IDXS: array<u32>;
@group(0) @binding(3) var<storage, read_write> PARTIAL_FLAGS: array<u32>;
var<workgroup> sh_vals: array<u32, 256>;
var<workgroup> sh_idxs: array<u32, 256>;
var<workgroup> sh_bad: array<u32, 256>;
{ARGMAX_WGSL_HELPERS}
@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let gid = wid.x * WG + tid;
    let stride = pc.num_blocks * WG;

    var best_ord = 0u;
    var best_idx = INVALID_IDX;
    var bad_flag = 0u;

    for (var i = gid; i < pc.n; i += stride) {{
        let bits = bitcast<u32>(SRC[pc.src_off + i]);
        bad_flag |= f32_is_bad(bits, pc.reject_non_finite);
        let ord = f32_to_ordered_u32(bits);
        if (is_better(ord, i, best_ord, best_idx)) {{
            best_ord = ord;
            best_idx = i;
        }}
    }}

    sh_vals[tid] = best_ord;
    sh_idxs[tid] = best_idx;
    sh_bad[tid] = bad_flag;
    workgroupBarrier();

    for (var s = WG >> 1u; s > 0u; s >>= 1u) {{
        if (tid < s) {{
            let o_ord = sh_vals[tid + s];
            let o_idx = sh_idxs[tid + s];
            sh_bad[tid] |= sh_bad[tid + s];
            if (is_better(o_ord, o_idx, sh_vals[tid], sh_idxs[tid])) {{
                sh_vals[tid] = o_ord;
                sh_idxs[tid] = o_idx;
            }}
        }}
        workgroupBarrier();
    }}

    if (tid == 0u) {{
        let final_ord = sh_vals[0];
        let final_idx = sh_idxs[0];
        let final_bad = sh_bad[0];
        if (pc.num_blocks == 1u) {{
            if (final_bad != 0u) {{
                if (pc.reject_non_finite != 0u) {{
                    PARTIAL_IDXS[0] = INVALID_IDX;
                }} else {{
                    PARTIAL_IDXS[0] = argmax_exact_scan(pc.src_off, pc.n);
                }}
            }} else {{
                PARTIAL_IDXS[0] = select(final_idx, 0u, final_idx == INVALID_IDX);
            }}
        }} else {{
            PARTIAL_VALS[wid.x] = final_ord;
            PARTIAL_IDXS[wid.x] = final_idx;
            PARTIAL_FLAGS[wid.x] = final_bad;
        }}
    }}
}}
"#
    )
}

/// WGSL source for stage 2 of Vulkan `argmax_f32`.
///
/// Push constants: `src_off, n, num_blocks, reject_non_finite`.
/// Bindings: `SRC (read), PARTIAL_VALS (read), PARTIAL_IDXS (read), PARTIAL_FLAGS (read), OUT_IDX (rw)`.
pub fn k_argmax_f32_stage2_wgsl() -> String {
    format!(
        r#"
struct PC {{
    src_off: u32,
    n: u32,
    num_blocks: u32,
    reject_non_finite: u32,
}}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> SRC: array<f32>;
@group(0) @binding(1) var<storage, read> PARTIAL_VALS: array<u32>;
@group(0) @binding(2) var<storage, read> PARTIAL_IDXS: array<u32>;
@group(0) @binding(3) var<storage, read> PARTIAL_FLAGS: array<u32>;
@group(0) @binding(4) var<storage, read_write> OUT_IDX: array<u32>;
var<workgroup> sh_vals: array<u32, 256>;
var<workgroup> sh_idxs: array<u32, 256>;
var<workgroup> sh_bad: array<u32, 256>;
{ARGMAX_WGSL_HELPERS}
@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
) {{
    let tid = lid.x;
    var best_ord = 0u;
    var best_idx = INVALID_IDX;
    var bad_flag = 0u;

    for (var i = tid; i < pc.num_blocks; i += WG) {{
        bad_flag |= PARTIAL_FLAGS[i];
        let ord = PARTIAL_VALS[i];
        let idx = PARTIAL_IDXS[i];
        if (is_better(ord, idx, best_ord, best_idx)) {{
            best_ord = ord;
            best_idx = idx;
        }}
    }}

    sh_vals[tid] = best_ord;
    sh_idxs[tid] = best_idx;
    sh_bad[tid] = bad_flag;
    workgroupBarrier();

    for (var s = WG >> 1u; s > 0u; s >>= 1u) {{
        if (tid < s) {{
            let o_ord = sh_vals[tid + s];
            let o_idx = sh_idxs[tid + s];
            sh_bad[tid] |= sh_bad[tid + s];
            if (is_better(o_ord, o_idx, sh_vals[tid], sh_idxs[tid])) {{
                sh_vals[tid] = o_ord;
                sh_idxs[tid] = o_idx;
            }}
        }}
        workgroupBarrier();
    }}

    if (tid == 0u) {{
        let final_idx = sh_idxs[0];
        let final_bad = sh_bad[0];
        if (final_bad != 0u) {{
            if (pc.reject_non_finite != 0u) {{
                OUT_IDX[0] = INVALID_IDX;
            }} else {{
                OUT_IDX[0] = argmax_exact_scan(pc.src_off, pc.n);
            }}
        }} else {{
            OUT_IDX[0] = select(final_idx, 0u, final_idx == INVALID_IDX);
        }}
    }}
}}
"#
    )
}

/// Run on-device two-stage F32 argmax on `src[src_off..src_off + n]`.
///
/// Returns:
/// - `Ok(None)` when the device lacks 256-thread workgroups, `src` is not F32 /
///   out-of-range / `n >= u32::MAX`, or `reject_non_finite` is true and any
///   input element is NaN or ±inf.
/// - `Ok(Some(idx))` otherwise (reading only 4 bytes from device to host).
pub fn run_argmax_f32(
    d: &VulkanDevice,
    src: &VulkanStorage,
    src_off: usize,
    n: usize,
    reject_non_finite: bool,
    scratch: &mut Option<VulkanArgmaxScratch>,
) -> Result<Option<u32>> {
    if src.dtype != DType::F32 || !d.limits().supports_workgroup([ARGMAX_WG as u32, 1, 1]) {
        return Ok(None);
    }
    if n == 0 {
        return Ok(Some(0));
    }
    if n >= ARGMAX_INVALID_IDX as usize || src_off >= u32::MAX as usize {
        return Ok(None);
    }
    let src_buf: Buf = src.buf();
    if src_buf.byte_off != 0 {
        return Ok(None);
    }
    let end = src_off
        .checked_add(n)
        .ok_or_else(|| Error::Msg("vulkan argmax_f32: offset overflow".into()))?;
    if end > src.numel || (end as u64) * 4 > src_buf.bytes {
        return Err(Error::Msg(format!(
            "vulkan argmax_f32: range [{src_off}..{end}) out of bounds (numel={}, bytes={})",
            src.numel, src_buf.bytes
        )));
    }

    let needs_alloc = match scratch.as_ref() {
        Some(s) => s.device_id != d.id(),
        None => true,
    };
    if needs_alloc {
        *scratch = Some(VulkanArgmaxScratch::new(d)?);
    }
    let sc = scratch.as_mut().expect("scratch initialized");

    let max_blocks = ARGMAX_MAX_BLOCKS.min(d.limits().max_groups_x as usize).max(1);
    let elems_per_block = ARGMAX_WG * ARGMAX_ITEMS_PER_THREAD;
    let num_blocks = n.div_ceil(elems_per_block).clamp(1, max_blocks);
    let reject_u = u32::from(reject_non_finite);

    let push = Push::default()
        .us(src_off)?
        .us(n)?
        .us(num_blocks)?
        .u(reject_u);

    // Stage 1 writes partial_vals (1), partial_idxs (2), partial_flags (3).
    d.launch_spirv_writes(
        "argmax_f32_stage1",
        |_| wgsl_to_spirv(&k_argmax_f32_stage1_wgsl()),
        &[
            src_buf,
            sc.partial_vals.buf(),
            sc.partial_idxs.buf(),
            sc.partial_flags.buf(),
        ],
        (1 << 1) | (1 << 2) | (1 << 3),
        push,
        &[],
        [num_blocks as u32, 1, 1],
    )?;

    let raw = if num_blocks == 1 {
        sc.partial_idxs.get_bytes(4)?
    } else {
        let push2 = Push::default()
            .us(src_off)?
            .us(n)?
            .us(num_blocks)?
            .u(reject_u);
        d.launch_spirv(
            "argmax_f32_stage2",
            |_| wgsl_to_spirv(&k_argmax_f32_stage2_wgsl()),
            &[
                src_buf,
                sc.partial_vals.buf(),
                sc.partial_idxs.buf(),
                sc.partial_flags.buf(),
                sc.out_idx.buf(),
            ],
            push2,
            &[],
            [1, 1, 1],
        )?;
        sc.out_idx.get_bytes(4)?
    };

    if raw.len() < 4 {
        return Err(Error::Msg("vulkan argmax_f32: short 4-byte readback".into()));
    }
    let idx = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    if reject_non_finite && idx == ARGMAX_INVALID_IDX {
        return Ok(None);
    }
    Ok(Some(idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_wgsl_compiles_to_spirv() -> Result<()> {
        let _ = wgsl_to_spirv(&k_argmax_f32_stage1_wgsl())?;
        let _ = wgsl_to_spirv(&k_argmax_f32_stage2_wgsl())?;
        Ok(())
    }
}
