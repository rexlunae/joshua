//! WGSL compute kernels for the Vulkan backend: the few that need what
//! naga's GLSL front end cannot express — the packed int8 dot product
//! (`dot4I8Packed`, emitted as SPIR-V `OpSDot`).  Compiled with
//! [`super::kernels::wgsl_to_spirv`]; binding and push-constant conventions
//! follow [`super::glsl`] (tensor buffers from binding 0, the parameter
//! buffer after them, which these kernels do not read).

use super::glsl::{QGEMV_MALI_COLS, QGEMV_MALI_ROWS, QGEMV_MALI_WG};

/// Byte-level access to the weight blocks (`W`, packed `u32` words) and the
/// per-format unpacking of one 32-weight sub-block into eight words of
/// packed signed bytes plus, for each 16-weight half `h`, the affine terms
/// `A[h]`, `B[h]` with `w = A[h]·q + B[h]` — the same fields and layouts as
/// `dequant_sub` in [`super::glsl`], in integers.
const UNPACK_FN: &str = r#"
fn byte_at(b: u32) -> u32 { return (W[b >> 2u] >> ((b & 3u) * 8u)) & 0xFFu; }
// Four bytes from any byte offset (blocks are not word-aligned).
fn word_at(b: u32) -> u32 {
    let s = (b & 3u) * 8u;
    let i = b >> 2u;
    if (s == 0u) { return W[i]; }
    return (W[i] >> s) | (W[i + 1u] << (32u - s));
}
fn f16_at(b: u32) -> f32 { return unpack2x16float(byte_at(b) | (byte_at(b + 1u) << 8u)).x; }
fn i8_at(b: u32) -> i32 { return (i32(byte_at(b)) << 24u) >> 24u; }
// Bits 0..3 of `h` to bit 4 of each byte (the fifth bit of Q5_0 / Q5_1).
fn spread4(h: u32) -> u32 { return ((h & 1u) << 4u) | ((h & 2u) << 11u) | ((h & 4u) << 18u) | ((h & 8u) << 25u); }
fn k4_scale(sc: u32, is: u32) -> vec2<u32> {
    if (is < 4u) { return vec2<u32>(byte_at(sc + is) & 63u, byte_at(sc + is + 4u) & 63u); }
    return vec2<u32>((byte_at(sc + is + 4u) & 0xFu) | ((byte_at(sc + is - 4u) >> 6u) << 4u),
                     (byte_at(sc + is + 4u) >> 4u) | ((byte_at(sc + is) >> 6u) << 4u));
}
struct Sub { q: array<u32, 8>, a: vec2<f32>, b: vec2<f32> }
fn unpack_sub(qt: i32, p: u32, j: u32) -> Sub {
    var s: Sub;
    if (qt == 8 || qt == 9 || qt == 15) { // Q8_0, Q8_1, Q8_K: the bytes are the values
        var d: f32; var q0: u32;
        if (qt == 15) { d = bitcast<f32>(word_at(p)); q0 = p + 4u + 32u * j; }
        else { d = f16_at(p); q0 = p + select(2u, 4u, qt == 9); }
        for (var i = 0u; i < 8u; i++) { s.q[i] = word_at(q0 + 4u * i); }
        s.a = vec2<f32>(d); s.b = vec2<f32>(0.0);
    } else if (qt == 2 || qt == 3) { // Q4_0 / Q4_1: low nibbles are 0..15, high 16..31
        let d = f16_at(p);
        let q0 = p + select(2u, 4u, qt == 3);
        for (var i = 0u; i < 4u; i++) {
            let w = word_at(q0 + 4u * i);
            s.q[i] = w & 0x0F0F0F0Fu;
            s.q[i + 4u] = (w >> 4u) & 0x0F0F0F0Fu;
        }
        s.a = vec2<f32>(d);
        s.b = vec2<f32>(select(-8.0 * d, f16_at(p + 2u), qt == 3));
    } else if (qt == 6 || qt == 7) { // Q5_0 / Q5_1: fifth bit of value e is bit e of qh
        let d = f16_at(p);
        let qh = word_at(p + select(2u, 4u, qt == 7));
        let q0 = p + select(6u, 8u, qt == 7);
        for (var i = 0u; i < 4u; i++) {
            let w = word_at(q0 + 4u * i);
            s.q[i] = (w & 0x0F0F0F0Fu) | spread4(qh >> (4u * i));
            s.q[i + 4u] = ((w >> 4u) & 0x0F0F0F0Fu) | spread4(qh >> (16u + 4u * i));
        }
        s.a = vec2<f32>(d);
        s.b = vec2<f32>(select(-16.0 * d, f16_at(p + 2u), qt == 7));
    } else if (qt == 12 || qt == 13) { // Q4_K / Q5_K: 6-bit scale and min per 32
        let g = j >> 1u;
        let hf = j & 1u;
        let sm = k4_scale(p + 4u, 2u * g + hf);
        let d1 = f16_at(p) * f32(sm.x);
        let m1 = f16_at(p + 2u) * f32(sm.y);
        let ql = p + select(16u, 48u, qt == 13) + 32u * g;
        for (var i = 0u; i < 8u; i++) {
            var q = (word_at(ql + 4u * i) >> (4u * hf)) & 0x0F0F0F0Fu;
            if (qt == 13) { q |= ((word_at(p + 16u + 4u * i) >> (2u * g + hf)) & 0x01010101u) << 4u; }
            s.q[i] = q;
        }
        s.a = vec2<f32>(d1); s.b = vec2<f32>(-m1);
    } else if (qt == 14) { // Q6_K: int8 scale per 16, values 0..63 offset by 32
        let hh = j >> 2u;
        let qq = j & 3u;
        let ql = p + 64u * hh + 32u * (qq & 1u);
        let qh = p + 128u + 32u * hh;
        let sc = p + 192u + 8u * hh + 2u * qq;
        let d = f16_at(p + 208u);
        for (var i = 0u; i < 8u; i++) {
            let nib = (word_at(ql + 4u * i) >> (4u * (qq >> 1u))) & 0x0F0F0F0Fu;
            s.q[i] = nib | (((word_at(qh + 4u * i) >> (2u * qq)) & 0x03030303u) << 4u);
        }
        let dl = vec2<f32>(d * f32(i8_at(sc)), d * f32(i8_at(sc + 1u)));
        s.a = dl; s.b = -32.0 * dl;
    } else if (qt == 10) { // Q2_K: 4-bit scale and min per 16
        let hh = j >> 2u;
        let m = j & 3u;
        let sc = p + 8u * hh + 2u * m;
        let qs = p + 16u + 32u * hh;
        let d = f16_at(p + 80u);
        let dmin = f16_at(p + 82u);
        for (var i = 0u; i < 8u; i++) { s.q[i] = (word_at(qs + 4u * i) >> (2u * m)) & 0x03030303u; }
        let s0 = byte_at(sc);
        let s1 = byte_at(sc + 1u);
        s.a = vec2<f32>(d * f32(s0 & 0xFu), d * f32(s1 & 0xFu));
        s.b = vec2<f32>(-dmin * f32(s0 >> 4u), -dmin * f32(s1 >> 4u));
    } else { // Q3_K (11): 6-bit signed scale per 16, values 0..7 offset by 4
        let aux0 = word_at(p + 96u); let aux1 = word_at(p + 100u); let aux2 = word_at(p + 104u);
        let a0 = (aux0 & 0x0f0f0f0fu) | (((aux2 >> 0u) & 0x03030303u) << 4u);
        let a1 = (aux1 & 0x0f0f0f0fu) | (((aux2 >> 2u) & 0x03030303u) << 4u);
        let a2 = ((aux0 >> 4u) & 0x0f0f0f0fu) | (((aux2 >> 4u) & 0x03030303u) << 4u);
        let a3 = ((aux1 >> 4u) & 0x0f0f0f0fu) | (((aux2 >> 6u) & 0x03030303u) << 4u);
        let hh = j >> 2u;
        let m = j & 3u;
        let is = 8u * hh + 2u * m;
        var aw = array<u32, 4>(a0, a1, a2, a3);
        let v0 = (aw[is / 4u] >> ((is % 4u) * 8u)) & 0xFFu;
        let v1 = (aw[(is + 1u) / 4u] >> (((is + 1u) % 4u) * 8u)) & 0xFFu;
        let d = f16_at(p + 108u);
        let dl = vec2<f32>(d * f32(((i32(v0) << 24u) >> 24u) - 32), d * f32(((i32(v1) << 24u) >> 24u) - 32));
        let qs = p + 32u + 32u * hh;
        for (var i = 0u; i < 8u; i++) {
            let lo = (word_at(qs + 4u * i) >> (2u * m)) & 0x03030303u;
            let hi = (word_at(p + 4u * i) >> (4u * hh + m)) & 0x01010101u;
            s.q[i] = lo | (hi << 2u);
        }
        s.a = dl; s.b = -4.0 * dl;
    }
    return s;
}
"#;

/// [`super::glsl::k_qgemv_mali`] on int8 dot products: `C[m, n] = sum_k
/// X[m, k] · W[n, k]` with the activations already quantized per 32 values
/// ([`super::glsl::k_quant_x8`]: packed int8 `XQ`, scales `XS`, per-16 sums
/// `XSUM`).  Each weight sub-block unpacks to packed signed bytes `q` with
/// `w = A·q + B` per 16, so a sub-block's contribution for one row is
/// `XS · Σₕ (Aₕ·Σ q·xq + Bₕ·Σ xq)` — four `dot4I8Packed` per 16 values.
///
/// `hw_dot` selects the hardware instruction (`OpSDot`, needing the
/// `shaderIntegerDotProduct` feature); without it the same kernel uses a
/// shift-and-multiply polyfill, bit-identical.
///
/// Push: `N, K, qt, qk, bsz, coff, M`.  Grid as for `k_qgemv_mali`.
/// Bindings: `XQ, XS, XSUM, W, C`.
pub fn k_qgemv_mali_i8(hw_dot: bool) -> String {
    let dot = if hw_dot {
        "fn dot4(a: u32, b: u32) -> i32 { return dot4I8Packed(a, b); }"
    } else {
        "fn dot4(a: u32, b: u32) -> i32 {
    var s = 0;
    for (var i = 0u; i < 32u; i += 8u) { s += ((bitcast<i32>(a << (24u - i)) >> 24u) * (bitcast<i32>(b << (24u - i)) >> 24u)); }
    return s;
}"
    };
    format!(
        r#"
struct PC {{ N: i32, K: i32, qt: i32, qk: i32, bsz: i32, coff: i32, M: i32 }}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> XQ: array<u32>;
@group(0) @binding(1) var<storage, read> XS: array<f32>;
@group(0) @binding(2) var<storage, read> XSUM: array<i32>;
@group(0) @binding(3) var<storage, read> W: array<u32>;
@group(0) @binding(4) var<storage, read_write> C: array<f32>;
const WG: u32 = {wg}u;
const TEAM: u32 = {team}u;
const COLS: u32 = {cols}u;
const RB: u32 = {rows}u;
var<workgroup> sh: array<f32, {sh}>;
{dot}
{unpack}
@compute @workgroup_size({wg})
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
    let t = lid.x;
    let lane = t % TEAM;
    let n = i32((wid.x + wid.y * nwg.x) * COLS + t / TEAM);
    let m0 = i32(wid.z * RB);
    var acc = vec4<f32>(0.0);
    if (n < pc.N) {{
        let spb = pc.qk / 32;
        let nsub = pc.K / 32;
        let row = u32(n) * u32(pc.K / pc.qk) * u32(pc.bsz);
        // Rows past M re-read the last row; their results are dropped.
        let last = pc.M - 1 - m0;
        let rows = vec4<i32>(m0, m0 + min(1, last), m0 + min(2, last), m0 + min(3, last));
        for (var s = i32(lane); s < nsub; s += i32(TEAM)) {{
            let b = s / spb;
            let sub = unpack_sub(pc.qt, row + u32(b) * u32(pc.bsz), u32(s - b * spb));
            for (var k = 0; k < 4; k++) {{
                let r = rows[k];
                let xw = u32(r * (pc.K / 4) + s * 8);
                var d0 = 0;
                var d1 = 0;
                for (var i = 0u; i < 4u; i++) {{
                    d0 += dot4(sub.q[i], XQ[xw + i]);
                    d1 += dot4(sub.q[i + 4u], XQ[xw + 4u + i]);
                }}
                let hs = r * (pc.K / 16) + 2 * s;
                let dx = XS[r * nsub + s];
                acc[k] += dx * ((sub.a.x * f32(d0) + sub.b.x * f32(XSUM[hs])) + (sub.a.y * f32(d1) + sub.b.y * f32(XSUM[hs + 1])));
            }}
        }}
    }}
    sh[t] = acc.x;
    sh[WG + t] = acc.y;
    sh[2u * WG + t] = acc.z;
    sh[3u * WG + t] = acc.w;
    workgroupBarrier();
    if (lane == 0u && n < pc.N) {{
        for (var k = 0; k < i32(RB); k++) {{
            if (m0 + k < pc.M) {{
                let h = u32(k) * WG + t;
                C[pc.coff + (m0 + k) * pc.N + n] = (sh[h] + sh[h + 1u]) + (sh[h + 2u] + sh[h + 3u]);
            }}
        }}
    }}
}}
"#,
        wg = QGEMV_MALI_WG,
        team = QGEMV_MALI_WG / QGEMV_MALI_COLS,
        cols = QGEMV_MALI_COLS,
        rows = QGEMV_MALI_ROWS,
        sh = QGEMV_MALI_ROWS * QGEMV_MALI_WG,
        unpack = UNPACK_FN,
    )
}

/// Work-group size of [`k_qgemv_agx`]: four 32-wide Apple AGX simdgroups
/// (or two 64-wide RADV wavefronts).
pub const QGEMV_AGX_WG: usize = 128;
/// Activation rows each [`k_qgemv_agx`] invocation carries per decoded weight block.
pub const QGEMV_AGX_ROWS: usize = 4;

/// Output columns computed per work-group by [`k_qgemv_agx`] for a device
/// reporting `subgroup_size` (0 if unreported).
///
/// Targets one subgroup per column when `subgroup_size >= 32` (4 columns at
/// sg=32, 2 at sg=64, 1 at sg=128).  When `subgroup_size < 32`, subgroups
/// combine per column through shared memory (e.g. 2 subgroups per column at
/// sg=16, still 4 columns per work-group).  An unreported size (0) uses 1
/// column per work-group so any runtime subgroup size up to 128 stays safe.
pub fn qgemv_agx_cols(subgroup_size: u32) -> usize {
    let team = match subgroup_size {
        0 => QGEMV_AGX_WG,
        s => (s as usize).clamp(32, QGEMV_AGX_WG).next_power_of_two().min(QGEMV_AGX_WG),
    };
    QGEMV_AGX_WG / team
}

/// Generate the `IQ2_XXS` WGSL lookup tables directly from the canonical
/// definitions in `candle_core::quantized::iq2xxs`.
fn iq2xxs_tables_wgsl() -> String {
    use crate::quantized::iq2xxs::{IQ2XXS_GRID, KSIGNS_IQ2XS};
    use std::fmt::Write;
    let mut s = String::with_capacity(6 * 1024);
    let _ = writeln!(s, "const IQ2XXS_GRID_LO = array<u32, 256>(");
    for (i, &v) in IQ2XXS_GRID.iter().enumerate() {
        let _ = write!(s, "0x{:08x}u,", v as u32);
        if i % 8 == 7 {
            s.push('\n');
        } else {
            s.push(' ');
        }
    }
    let _ = writeln!(s, ");");
    let _ = writeln!(s, "const IQ2XXS_GRID_HI = array<u32, 256>(");
    for (i, &v) in IQ2XXS_GRID.iter().enumerate() {
        let _ = write!(s, "0x{:08x}u,", (v >> 32) as u32);
        if i % 8 == 7 {
            s.push('\n');
        } else {
            s.push(' ');
        }
    }
    let _ = writeln!(s, ");");
    let _ = writeln!(s, "const KSIGNS_IQ2XS = array<u32, 128>(");
    for (i, &v) in KSIGNS_IQ2XS.iter().enumerate() {
        let _ = write!(s, "0x{:02x}u,", v);
        if i % 8 == 7 {
            s.push('\n');
        } else {
            s.push(' ');
        }
    }
    let _ = writeln!(s, ");");
    s
}

/// Apple AGX (`0x106B`) subgroup-reduction quantized GEMV for all 13
/// block-quantized GGUF formats (including `IQ2_XXS`), honoring `w_byte_off`:
/// `C[m, n] = sum_k X[m, k] * W[n, k]`.
///
/// Uses `@builtin(local_invocation_id)` for column/lane mapping plus dynamic
/// `@builtin(subgroup_size)`, `@builtin(subgroup_invocation_id)`, and
/// `@builtin(subgroup_id)` with `subgroupAdd` (naga 27 implements these
/// natively and rejects the `enable subgroups;` directive, wgpu#5555):
/// - `sg_size == team` (e.g. 32-wide AGX/NVIDIA/ANV or 64-wide RADV): zero
///   shared-memory traffic and zero barriers.
/// - `sg_size < team && team % sg_size == 0`: combines per-subgroup sums
///   through shared memory with one barrier (e.g. Intel SIMD16, RADV Wave32,
///   or llvmpipe `sg=8`).
/// - Otherwise (`sg_size > team` or non-divisor): safe per-lane workgroup
///   shared-memory reduction with one barrier so columns are never dropped or
///   double-counted if a driver picks a runtime subgroup larger than `team`.
///
/// Each weight sub-block is decoded once and dotted against up to 4 activation
/// rows in `f32`, then reduced with `subgroupAdd`.
///
/// Push: `N, K, qt, qk, bsz, xoff, coff, M, w_byte_off, cols`.
/// Bindings: `X, W, C`.
pub fn k_qgemv_agx() -> String {
    format!(
        r#"
struct PC {{ N: i32, K: i32, qt: i32, qk: i32, bsz: i32, xoff: i32, coff: i32, M: i32, w_byte_off: u32, cols: u32 }}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
const WG: u32 = {wg}u;
const RB: u32 = {rows}u;
// Sized to WG so the safe sg_size > team fallback can store one vec4 per lane;
// untouched when runtime subgroup_size == team (e.g. Apple AGX sg=32).
var<workgroup> sh: array<vec4<f32>, {wg}>;
{unpack}
{iq2xxs_tables}
@compute @workgroup_size({wg}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
) {{
    let t = lid.x;
    let cols = pc.cols;
    let team = WG / cols;
    let col = t / team;
    let lane = t % team;
    let n = i32((wid.x + wid.y * nwg.x) * cols + col);
    let m0 = i32(wid.z * RB);
    var acc = vec4<f32>(0.0);
    if (n < pc.N && m0 < pc.M) {{
        let spb = pc.qk / 32;
        let nsub = pc.K / 32;
        let row = pc.w_byte_off + u32(n) * u32(pc.K / pc.qk) * u32(pc.bsz);
        // Clamp trailing rows past M to the last valid row; stores are masked.
        let last = pc.M - 1 - m0;
        let x0 = pc.xoff + m0 * pc.K;
        let x1 = pc.xoff + (m0 + min(1, last)) * pc.K;
        let x2 = pc.xoff + (m0 + min(2, last)) * pc.K;
        let x3 = pc.xoff + (m0 + min(3, last)) * pc.K;
        for (var s = i32(lane); s < nsub; s += i32(team)) {{
            let b = s / spb;
            let jj = u32(s - b * spb);
            let p = row + u32(b) * u32(pc.bsz);
            let o = s * 32;
            if (pc.qt == 16) {{ // IQ2_XXS
                let d = f16_at(p);
                let base = p + 2u + 8u * jj;
                let lo = word_at(base);
                let hi = word_at(base + 4u);
                let db = d * (0.5 + f32(hi >> 28u)) * 0.25;
                for (var l = 0u; l < 4u; l++) {{
                    let code = (lo >> (8u * l)) & 0xFFu;
                    let signs = KSIGNS_IQ2XS[(hi >> (7u * l)) & 127u];
                    let glo = IQ2XXS_GRID_LO[code];
                    let ghi = IQ2XXS_GRID_HI[code];
                    let k0 = o + i32(l * 8u);
                    for (var v = 0u; v < 4u; v++) {{
                        let gb = (glo >> (8u * v)) & 0xFFu;
                        let gv = (i32(gb) << 24u) >> 24u;
                        let sg = select(1.0, -1.0, ((signs >> v) & 1u) != 0u);
                        let w = db * f32(gv) * sg;
                        let ki = k0 + i32(v);
                        acc.x = fma(X[x0 + ki], w, acc.x);
                        acc.y = fma(X[x1 + ki], w, acc.y);
                        acc.z = fma(X[x2 + ki], w, acc.z);
                        acc.w = fma(X[x3 + ki], w, acc.w);
                    }}
                    for (var v = 0u; v < 4u; v++) {{
                        let gb = (ghi >> (8u * v)) & 0xFFu;
                        let gv = (i32(gb) << 24u) >> 24u;
                        let sg = select(1.0, -1.0, ((signs >> (v + 4u)) & 1u) != 0u);
                        let w = db * f32(gv) * sg;
                        let ki = k0 + 4 + i32(v);
                        acc.x = fma(X[x0 + ki], w, acc.x);
                        acc.y = fma(X[x1 + ki], w, acc.y);
                        acc.z = fma(X[x2 + ki], w, acc.z);
                        acc.w = fma(X[x3 + ki], w, acc.w);
                    }}
                }}
            }} else {{
                let sub = unpack_sub(pc.qt, p, jj);
                for (var i = 0u; i < 8u; i++) {{
                    let a = select(sub.a.x, sub.a.y, i >= 4u);
                    let bb = select(sub.b.x, sub.b.y, i >= 4u);
                    let packed = sub.q[i];
                    let k0 = o + i32(i * 4u);
                    for (var bi = 0u; bi < 4u; bi++) {{
                        let q = (bitcast<i32>(packed << (24u - 8u * bi)) >> 24u);
                        let w = fma(a, f32(q), bb);
                        let ki = k0 + i32(bi);
                        acc.x = fma(X[x0 + ki], w, acc.x);
                        acc.y = fma(X[x1 + ki], w, acc.y);
                        acc.z = fma(X[x2 + ki], w, acc.z);
                        acc.w = fma(X[x3 + ki], w, acc.w);
                    }}
                }}
            }}
        }}
    }}
    // Call subgroupAdd outside all branches so every subgroup executes uniformly.
    let sum = vec4<f32>(
        subgroupAdd(acc.x),
        subgroupAdd(acc.y),
        subgroupAdd(acc.z),
        subgroupAdd(acc.w),
    );
    if (sg_size == team) {{
        if (lane == 0u && n < pc.N) {{
            for (var r = 0; r < i32(RB); r++) {{
                if (m0 + r < pc.M) {{
                    C[pc.coff + (m0 + r) * pc.N + n] = sum[u32(r)];
                }}
            }}
        }}
    }} else if (sg_size < team && (team % sg_size == 0u)) {{
        let sg_per_col = team / sg_size;
        let sg_in_col = sg_id % sg_per_col;
        if (sg_lane == 0u) {{
            sh[col * sg_per_col + sg_in_col] = sum;
        }}
        workgroupBarrier();
        if (lane == 0u && n < pc.N) {{
            var total = vec4<f32>(0.0);
            let base = col * sg_per_col;
            for (var i = 0u; i < sg_per_col; i++) {{
                total += sh[base + i];
            }}
            for (var r = 0; r < i32(RB); r++) {{
                if (m0 + r < pc.M) {{
                    C[pc.coff + (m0 + r) * pc.N + n] = total[u32(r)];
                }}
            }}
        }}
    }} else {{
        // Safe fallback when runtime sg_size > team (or does not divide team):
        // reduce per-lane accumulators strictly within each column's team.
        sh[t] = acc;
        workgroupBarrier();
        if (lane == 0u && n < pc.N) {{
            var total = vec4<f32>(0.0);
            let base = col * team;
            for (var i = 0u; i < team; i++) {{
                total += sh[base + i];
            }}
            for (var r = 0; r < i32(RB); r++) {{
                if (m0 + r < pc.M) {{
                    C[pc.coff + (m0 + r) * pc.N + n] = total[u32(r)];
                }}
            }}
        }}
    }}
}}
"#,
        wg = QGEMV_AGX_WG,
        rows = QGEMV_AGX_ROWS,
        unpack = UNPACK_FN,
        iq2xxs_tables = iq2xxs_tables_wgsl(),
    )
}

/// Output tile rows computed per [`k_qmm_fused_f32`] / [`k_qmm_fused_f16`] work-group.
pub const QMM_FUSED_BM: usize = 64;
/// Output tile columns computed per [`k_qmm_fused_f32`] / [`k_qmm_fused_f16`] work-group.
pub const QMM_FUSED_BN: usize = 64;
/// Contraction tile width per [`k_qmm_fused_f32`] / [`k_qmm_fused_f16`] iteration.
/// Matches the 32-element sub-block size of all GGUF block-quantized formats.
pub const QMM_FUSED_BK: usize = 32;

/// Reusable bit-exact IEEE-754 check for values outside finite FP16 range
/// (`|v| > 65504.0`, `±Inf`, or `NaN`).  `65504.0f32` encodes as `0x477FE000`.
const F32_OVERFLOWS_F16_FN: &str = r#"
fn f32_overflows_f16(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7FFFFFFFu) > 0x477FE000u;
}
"#;

/// Check whether `X[xoff .. xoff + elem_count]` fits in finite FP16
/// (`|x| <= 65504.0` and finite).  Sets `flag[0] = 1u` via `atomicStore` if
/// any element overflows or is non-finite.
///
/// Push: `elem_count, xoff`.
/// Bindings: `X, flag`.
pub fn k_fp16_range_check(wg: usize) -> String {
    format!(
        r#"
struct PC {{ elem_count: u32, xoff: u32 }}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> flag: array<atomic<u32>>;
{ov}
@compute @workgroup_size({wg}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let idx = (wid.x + wid.y * nwg.x) * {wg}u + lid.x;
    if (idx < pc.elem_count && f32_overflows_f16(X[pc.xoff + idx])) {{
        atomicStore(&flag[0], 1u);
    }}
}}
"#,
        ov = F32_OVERFLOWS_F16_FN,
    )
}

/// Helper that decodes one 32-weight GGUF sub-block into `dq_out` (`f32`) for
/// all 13 block-quantized formats (including `IQ2_XXS`), honoring `w_byte_off`
/// via the caller-computed block byte offset `p`.
const DEQUANT_SUB_F32_FN: &str = r#"
var<private> dq_sub: array<f32, 32>;
fn dequant_sub_f32(qt: i32, p: u32, jj: u32) {
    if (qt == 16) { // IQ2_XXS
        let d = f16_at(p);
        let base = p + 2u + 8u * jj;
        let lo = word_at(base);
        let hi = word_at(base + 4u);
        let db = d * (0.5 + f32(hi >> 28u)) * 0.25;
        for (var l = 0u; l < 4u; l++) {
            let code = (lo >> (8u * l)) & 0xFFu;
            let signs = KSIGNS_IQ2XS[(hi >> (7u * l)) & 127u];
            let glo = IQ2XXS_GRID_LO[code];
            let ghi = IQ2XXS_GRID_HI[code];
            let o = l * 8u;
            for (var v = 0u; v < 4u; v++) {
                let gb = (glo >> (8u * v)) & 0xFFu;
                let gv = (i32(gb) << 24u) >> 24u;
                let sg = select(1.0, -1.0, ((signs >> v) & 1u) != 0u);
                dq_sub[o + v] = db * f32(gv) * sg;
            }
            for (var v = 0u; v < 4u; v++) {
                let gb = (ghi >> (8u * v)) & 0xFFu;
                let gv = (i32(gb) << 24u) >> 24u;
                let sg = select(1.0, -1.0, ((signs >> (v + 4u)) & 1u) != 0u);
                dq_sub[o + 4u + v] = db * f32(gv) * sg;
            }
        }
    } else {
        let sub = unpack_sub(qt, p, jj);
        for (var i = 0u; i < 8u; i++) {
            let a = select(sub.a.x, sub.a.y, i >= 4u);
            let bb = select(sub.b.x, sub.b.y, i >= 4u);
            let packed = sub.q[i];
            let o = i * 4u;
            for (var bi = 0u; bi < 4u; bi++) {
                let q = bitcast<i32>(packed << (24u - 8u * bi)) >> 24u;
                dq_sub[o + bi] = a * f32(q) + bb;
            }
        }
    }
}
"#;

/// Fused tile-dequantizing quantized prefill GEMM:
/// `C[m, n] = sum_k X[m, k] * dequant(W[n, k])`.
///
/// Tile shape: `BM = 64, BN = 64, BK = 32` with 16×16 = 256 invocations per
/// work-group, each computing a 4×4 output sub-tile in `f32`.  Shared-memory
/// tiles use exact `2048` elements each (16,384 bytes total in `f32`, matching
/// Vulkan's guaranteed minimum `maxComputeSharedMemorySize`) with XOR swizzling
/// on `As` (`kk * 64 + (mm ^ kk)`) to avoid bank conflicts on writes and reads.
///
/// When `conditional` is `true`, binds a read-only `flag` buffer at binding 3
/// and returns immediately when `flag[0] == 0u` (used as the zero-sync GPU
/// fallback after [`k_qmm_fused_f16`]).
///
/// Push: `M, N, K, qt, qk, bsz, xoff, coff, w_byte_off`.
/// Bindings: `X, W, C` (plus `flag` when `conditional`).
pub fn k_qmm_fused_f32(conditional: bool) -> String {
    let flag_binding = if conditional {
        "@group(0) @binding(3) var<storage, read> flag: array<u32>;"
    } else {
        ""
    };
    let flag_guard = if conditional {
        "    if (flag[0] == 0u) { return; }"
    } else {
        ""
    };
    format!(
        r#"
struct PC {{ M: u32, N: u32, K: u32, qt: i32, qk: u32, bsz: u32, xoff: u32, coff: u32, w_byte_off: u32 }}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
{flag_binding}
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
var<workgroup> As: array<f32, {tile}>;
var<workgroup> Bs: array<f32, {tile}>;
{unpack}
{iq2xxs_tables}
{dequant_sub}
@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
{flag_guard}
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    let spb = pc.qk / BK;
    let bpr = pc.K / pc.qk;
    var acc = array<f32, 16>(
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    );
    for (var k0 = 0u; k0 < pc.K; k0 += BK) {{
        for (var i = tid; i < BM * BK; i += 256u) {{
            let mm = i / BK;
            let kk = i % BK;
            let gm = m0 + mm;
            let gk = k0 + kk;
            var xv = 0.0;
            if (gm < pc.M && gk < pc.K) {{
                xv = X[pc.xoff + gm * pc.K + gk];
            }}
            As[kk * BM + (mm ^ kk)] = xv;
        }}
        if (tid < BN) {{
            let nn = tid;
            let gn = n0 + nn;
            if (gn < pc.N) {{
                let s = k0 / BK;
                let b = s / spb;
                let jj = s - b * spb;
                let p = pc.w_byte_off + (gn * bpr + b) * pc.bsz;
                dequant_sub_f32(pc.qt, p, jj);
                for (var kk = 0u; kk < BK; kk++) {{
                    Bs[kk * BN + nn] = dq_sub[kk];
                }}
            }} else {{
                for (var kk = 0u; kk < BK; kk++) {{
                    Bs[kk * BN + nn] = 0.0;
                }}
            }}
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk++) {{
            let ab = kk * BM;
            let bb = kk * BN + tx * 4u;
            let a0 = As[ab + ((ty * 4u + 0u) ^ kk)];
            let a1 = As[ab + ((ty * 4u + 1u) ^ kk)];
            let a2 = As[ab + ((ty * 4u + 2u) ^ kk)];
            let a3 = As[ab + ((ty * 4u + 3u) ^ kk)];
            let b0 = Bs[bb + 0u];
            let b1 = Bs[bb + 1u];
            let b2 = Bs[bb + 2u];
            let b3 = Bs[bb + 3u];
            acc[0] += a0 * b0; acc[1] += a0 * b1; acc[2] += a0 * b2; acc[3] += a0 * b3;
            acc[4] += a1 * b0; acc[5] += a1 * b1; acc[6] += a1 * b2; acc[7] += a1 * b3;
            acc[8] += a2 * b0; acc[9] += a2 * b1; acc[10] += a2 * b2; acc[11] += a2 * b3;
            acc[12] += a3 * b0; acc[13] += a3 * b1; acc[14] += a3 * b2; acc[15] += a3 * b3;
        }}
        workgroupBarrier();
    }}
    for (var r = 0u; r < 4u; r++) {{
        let gm = m0 + ty * 4u + r;
        if (gm >= pc.M) {{ continue; }}
        for (var c = 0u; c < 4u; c++) {{
            let gn = n0 + tx * 4u + c;
            if (gn < pc.N) {{
                C[pc.coff + gm * pc.N + gn] = acc[r * 4u + c];
            }}
        }}
    }}
}}
"#,
        bm = QMM_FUSED_BM,
        bn = QMM_FUSED_BN,
        bk = QMM_FUSED_BK,
        tile = QMM_FUSED_BK * QMM_FUSED_BM,
        unpack = UNPACK_FN,
        iq2xxs_tables = iq2xxs_tables_wgsl(),
        dequant_sub = DEQUANT_SUB_F32_FN,
    )
}

/// FP16-staged variant of [`k_qmm_fused_f32`] using WGSL `enable f16;`.
///
/// Stages activations and dequantized weights as `f16` in shared memory
/// (8,192 bytes total, half the footprint of the `f32` tiles) while keeping
/// accumulation in `f32`.  Any input activation or dequantized weight outside
/// finite FP16 range (`|v| > 65504.0`, `±Inf`, or `NaN`) sets `flag[0] = 1u`
/// via `atomicStore`, signaling the paired conditional [`k_qmm_fused_f32`]
/// dispatch to overwrite `C` in full `f32` without a host round-trip.
///
/// Push: `M, N, K, qt, qk, bsz, xoff, coff, w_byte_off`.
/// Bindings: `X, W, C, flag`.
pub fn k_qmm_fused_f16() -> String {
    format!(
        r#"
enable f16;
struct PC {{ M: u32, N: u32, K: u32, qt: i32, qk: u32, bsz: u32, xoff: u32, coff: u32, w_byte_off: u32 }}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<storage, read_write> flag: array<atomic<u32>>;
const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
var<workgroup> As: array<f16, {tile}>;
var<workgroup> Bs: array<f16, {tile}>;
{ov}
{unpack}
{iq2xxs_tables}
{dequant_sub}
@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tx = lid.x;
    let ty = lid.y;
    let tid = ty * 16u + tx;
    let m0 = wid.y * BM;
    let n0 = wid.x * BN;
    let spb = pc.qk / BK;
    let bpr = pc.K / pc.qk;
    var acc = array<f32, 16>(
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    );
    for (var k0 = 0u; k0 < pc.K; k0 += BK) {{
        for (var i = tid; i < BM * BK; i += 256u) {{
            let mm = i / BK;
            let kk = i % BK;
            let gm = m0 + mm;
            let gk = k0 + kk;
            var xv = 0.0;
            if (gm < pc.M && gk < pc.K) {{
                xv = X[pc.xoff + gm * pc.K + gk];
                if (f32_overflows_f16(xv)) {{
                    atomicStore(&flag[0], 1u);
                    xv = 0.0;
                }}
            }}
            As[kk * BM + (mm ^ kk)] = f16(xv);
        }}
        if (tid < BN) {{
            let nn = tid;
            let gn = n0 + nn;
            if (gn < pc.N) {{
                let s = k0 / BK;
                let b = s / spb;
                let jj = s - b * spb;
                let p = pc.w_byte_off + (gn * bpr + b) * pc.bsz;
                dequant_sub_f32(pc.qt, p, jj);
                for (var kk = 0u; kk < BK; kk++) {{
                    var wv = dq_sub[kk];
                    if (f32_overflows_f16(wv)) {{
                        atomicStore(&flag[0], 1u);
                        wv = 0.0;
                    }}
                    Bs[kk * BN + nn] = f16(wv);
                }}
            }} else {{
                for (var kk = 0u; kk < BK; kk++) {{
                    Bs[kk * BN + nn] = f16(0.0);
                }}
            }}
        }}
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk++) {{
            let ab = kk * BM;
            let bb = kk * BN + tx * 4u;
            let a0 = f32(As[ab + ((ty * 4u + 0u) ^ kk)]);
            let a1 = f32(As[ab + ((ty * 4u + 1u) ^ kk)]);
            let a2 = f32(As[ab + ((ty * 4u + 2u) ^ kk)]);
            let a3 = f32(As[ab + ((ty * 4u + 3u) ^ kk)]);
            let b0 = f32(Bs[bb + 0u]);
            let b1 = f32(Bs[bb + 1u]);
            let b2 = f32(Bs[bb + 2u]);
            let b3 = f32(Bs[bb + 3u]);
            acc[0] += a0 * b0; acc[1] += a0 * b1; acc[2] += a0 * b2; acc[3] += a0 * b3;
            acc[4] += a1 * b0; acc[5] += a1 * b1; acc[6] += a1 * b2; acc[7] += a1 * b3;
            acc[8] += a2 * b0; acc[9] += a2 * b1; acc[10] += a2 * b2; acc[11] += a2 * b3;
            acc[12] += a3 * b0; acc[13] += a3 * b1; acc[14] += a3 * b2; acc[15] += a3 * b3;
        }}
        workgroupBarrier();
    }}
    for (var r = 0u; r < 4u; r++) {{
        let gm = m0 + ty * 4u + r;
        if (gm >= pc.M) {{ continue; }}
        for (var c = 0u; c < 4u; c++) {{
            let gn = n0 + tx * 4u + c;
            if (gn < pc.N) {{
                C[pc.coff + gm * pc.N + gn] = acc[r * 4u + c];
            }}
        }}
    }}
}}
"#,
        bm = QMM_FUSED_BM,
        bn = QMM_FUSED_BN,
        bk = QMM_FUSED_BK,
        tile = QMM_FUSED_BK * QMM_FUSED_BM,
        ov = F32_OVERFLOWS_F16_FN,
        unpack = UNPACK_FN,
        iq2xxs_tables = iq2xxs_tables_wgsl(),
        dequant_sub = DEQUANT_SUB_F32_FN,
    )
}

// ─── High-bandwidth SubgroupInt8 (OpSDot, 32-lane warp per row) ──────────────

/// Work-group size of the `SubgroupInt8` kernels (four 32-lane teams).
pub const QGEMV_SDOT_WG: usize = 128;
/// Lanes cooperating on one output row (`QGEMV_SDOT_WG / QGEMV_SDOT_COLS`).
pub const QGEMV_SDOT_TEAM: usize = 32;
/// Output rows computed per work-group.
pub const QGEMV_SDOT_COLS: usize = QGEMV_SDOT_WG / QGEMV_SDOT_TEAM;

fn sdot_epilogue(rows: usize) -> String {
    if rows == 1 {
        r#"
    // Only use subgroupAdd when subgroups densely partition the workgroup and
    // each subgroup sits wholly inside a single TEAM (column). Otherwise fall
    // back to a pure shared-memory reduction keyed by local_invocation_id.
    if (sg_packed) {
        let sum = subgroupAdd(acc);
        if (sg_size == TEAM) {
            if (sg_lane == 0u && n < pc.N) {
                C[pc.coff + m0 * pc.N + n] = sum;
            }
        } else {
            let sg_per_col = TEAM / sg_size;
            let sg_in_col = sg_id % sg_per_col;
            if (sg_lane == 0u) {
                sh1[col * sg_per_col + sg_in_col] = sum;
            }
            workgroupBarrier();
            if (lane == 0u && n < pc.N) {
                var total = 0.0;
                let base = col * sg_per_col;
                for (var i = 0u; i < sg_per_col; i++) {
                    total += sh1[base + i];
                }
                C[pc.coff + m0 * pc.N + n] = total;
            }
        }
    } else {
        sh1[t] = acc;
        workgroupBarrier();
        if (lane == 0u && n < pc.N) {
            var total = 0.0;
            let base = col * TEAM;
            for (var i = 0u; i < TEAM; i++) {
                total += sh1[base + i];
            }
            C[pc.coff + m0 * pc.N + n] = total;
        }
    }
"#
        .to_string()
    } else {
        r#"
    // Only use subgroupAdd when subgroups densely partition the workgroup and
    // each subgroup sits wholly inside a single TEAM (column). Otherwise fall
    // back to a pure shared-memory reduction keyed by local_invocation_id.
    if (sg_packed) {
        let sum = vec4<f32>(
            subgroupAdd(acc.x),
            subgroupAdd(acc.y),
            subgroupAdd(acc.z),
            subgroupAdd(acc.w),
        );
        if (sg_size == TEAM) {
            if (sg_lane == 0u && n < pc.N) {
                for (var r = 0; r < 4; r++) {
                    if (m0 + r < pc.M) {
                        C[pc.coff + (m0 + r) * pc.N + n] = sum[u32(r)];
                    }
                }
            }
        } else {
            let sg_per_col = TEAM / sg_size;
            let sg_in_col = sg_id % sg_per_col;
            if (sg_lane == 0u) {
                sh4[col * sg_per_col + sg_in_col] = sum;
            }
            workgroupBarrier();
            if (lane == 0u && n < pc.N) {
                var total = vec4<f32>(0.0);
                let base = col * sg_per_col;
                for (var i = 0u; i < sg_per_col; i++) {
                    total += sh4[base + i];
                }
                for (var r = 0; r < 4; r++) {
                    if (m0 + r < pc.M) {
                        C[pc.coff + (m0 + r) * pc.N + n] = total[u32(r)];
                    }
                }
            }
        }
    } else {
        sh4[t] = acc;
        workgroupBarrier();
        if (lane == 0u && n < pc.N) {
            var total = vec4<f32>(0.0);
            let base = col * TEAM;
            for (var i = 0u; i < TEAM; i++) {
                total += sh4[base + i];
            }
            for (var r = 0; r < 4; r++) {
                if (m0 + r < pc.M) {
                    C[pc.coff + (m0 + r) * pc.N + n] = total[u32(r)];
                }
            }
        }
    }
"#
        .to_string()
    }
}

fn sdot_header(rows: usize) -> String {
    let sh_decl = if rows == 1 {
        format!("var<workgroup> sh1: array<f32, {QGEMV_SDOT_WG}>;")
    } else {
        format!("var<workgroup> sh4: array<vec4<f32>, {QGEMV_SDOT_WG}>;")
    };
    format!(
        r#"
struct PC {{ N: i32, K: i32, qt: i32, qk: i32, bsz: i32, coff: i32, M: i32, w_byte_off: u32 }}
var<push_constant> pc: PC;
@group(0) @binding(0) var<storage, read> XQ: array<u32>;
@group(0) @binding(1) var<storage, read> XS: array<f32>;
@group(0) @binding(2) var<storage, read> XSUM: array<i32>;
@group(0) @binding(3) var<storage, read> W: array<u32>;
@group(0) @binding(4) var<storage, read_write> C: array<f32>;
const WG: u32 = {QGEMV_SDOT_WG}u;
const TEAM: u32 = {QGEMV_SDOT_TEAM}u;
const COLS: u32 = {QGEMV_SDOT_COLS}u;
{sh_decl}
{UNPACK_FN}
"#
    )
}

/// Coalesced 32-lane-per-row `Q4_K` `OpSDot` GEMV.
/// Each 256-weight `Q4_K` block holds 32 `u32` words of `qs` — one word per
/// lane for a fully coalesced 128-byte warp load.
pub fn k_q4k_sdot(rows: usize) -> String {
    assert!(rows == 1 || rows == 4);
    let hdr = sdot_header(rows);
    let epi = sdot_epilogue(rows);
    let body = if rows == 1 {
        r#"
    var acc: f32 = 0.0;
    if (n < pc.N && m0 < pc.M) {
        let nb = u32(pc.K / 256);
        let row = pc.w_byte_off + u32(n) * nb * 144u;
        let g = lane >> 3u;
        let i = lane & 7u;
        let is_lo = 2u * g;
        let is_hi = is_lo + 1u;
        let xq_base = u32(m0) * u32(pc.K / 4);
        let xs_base = u32(m0) * u32(pc.K / 32);
        let hs_base = u32(m0) * u32(pc.K / 16);
        for (var b = 0u; b < nb; b++) {
            let p = row + b * 144u;
            let dm_w = word_at(p);
            let d = unpack2x16float(dm_w & 0xFFFFu).x;
            let dmin = unpack2x16float(dm_w >> 16u).x;
            let sm_lo = k4_scale(p + 4u, is_lo);
            let sm_hi = k4_scale(p + 4u, is_hi);
            let d1_lo = d * f32(sm_lo.x);
            let m1_lo = dmin * f32(sm_lo.y);
            let d1_hi = d * f32(sm_hi.x);
            let m1_hi = dmin * f32(sm_hi.y);
            let qs = word_at(p + 16u + lane * 4u);
            let q_lo = qs & 0x0F0F0F0Fu;
            let q_hi = (qs >> 4u) & 0x0F0F0F0Fu;
            let xq_g = xq_base + b * 64u + g * 16u + i;
            let xs_g = xs_base + b * 8u + g * 2u;
            let dx_lo = XS[xs_g];
            let dx_hi = XS[xs_g + 1u];
            let dot_lo = dot4I8Packed(q_lo, XQ[xq_g]);
            let dot_hi = dot4I8Packed(q_hi, XQ[xq_g + 8u]);
            acc += dx_lo * d1_lo * f32(dot_lo) + dx_hi * d1_hi * f32(dot_hi);
            if (i == 0u) {
                let hs_g = hs_base + b * 16u + g * 4u;
                acc -= dx_lo * m1_lo * f32(XSUM[hs_g] + XSUM[hs_g + 1u])
                     + dx_hi * m1_hi * f32(XSUM[hs_g + 2u] + XSUM[hs_g + 3u]);
            }
        }
    }
"#
    } else {
        r#"
    var acc = vec4<f32>(0.0);
    if (n < pc.N && m0 < pc.M) {
        let nb = u32(pc.K / 256);
        let row = pc.w_byte_off + u32(n) * nb * 144u;
        let g = lane >> 3u;
        let i = lane & 7u;
        let is_lo = 2u * g;
        let is_hi = is_lo + 1u;
        let last = pc.M - 1 - m0;
        let rm = vec4<u32>(u32(m0), u32(m0 + min(1, last)), u32(m0 + min(2, last)), u32(m0 + min(3, last)));
        let xq_stride = u32(pc.K / 4);
        let xs_stride = u32(pc.K / 32);
        let hs_stride = u32(pc.K / 16);
        for (var b = 0u; b < nb; b++) {
            let p = row + b * 144u;
            let dm_w = word_at(p);
            let d = unpack2x16float(dm_w & 0xFFFFu).x;
            let dmin = unpack2x16float(dm_w >> 16u).x;
            let sm_lo = k4_scale(p + 4u, is_lo);
            let sm_hi = k4_scale(p + 4u, is_hi);
            let d1_lo = d * f32(sm_lo.x);
            let m1_lo = dmin * f32(sm_lo.y);
            let d1_hi = d * f32(sm_hi.x);
            let m1_hi = dmin * f32(sm_hi.y);
            let qs = word_at(p + 16u + lane * 4u);
            let q_lo = qs & 0x0F0F0F0Fu;
            let q_hi = (qs >> 4u) & 0x0F0F0F0Fu;
            let b_xq = b * 64u + g * 16u + i;
            let b_xs = b * 8u + g * 2u;
            let b_hs = b * 16u + g * 4u;
            for (var r = 0u; r < 4u; r++) {
                let rr = rm[r];
                let xq_g = rr * xq_stride + b_xq;
                let xs_g = rr * xs_stride + b_xs;
                let dx_lo = XS[xs_g];
                let dx_hi = XS[xs_g + 1u];
                let dot_lo = dot4I8Packed(q_lo, XQ[xq_g]);
                let dot_hi = dot4I8Packed(q_hi, XQ[xq_g + 8u]);
                var v = dx_lo * d1_lo * f32(dot_lo) + dx_hi * d1_hi * f32(dot_hi);
                if (i == 0u) {
                    let hs_g = rr * hs_stride + b_hs;
                    v -= dx_lo * m1_lo * f32(XSUM[hs_g] + XSUM[hs_g + 1u])
                       + dx_hi * m1_hi * f32(XSUM[hs_g + 2u] + XSUM[hs_g + 3u]);
                }
                acc[r] += v;
            }
        }
    }
"#
    };
    format!(
        r#"
{hdr}
@compute @workgroup_size({QGEMV_SDOT_WG}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) num_sg: u32,
) {{
    let sg_packed = (num_sg * sg_size == WG) && (sg_size <= TEAM) && ((TEAM % sg_size) == 0u);
    let t = select(lid.x, sg_id * sg_size + sg_lane, sg_packed);
    let col = t / TEAM;
    let lane = t % TEAM;
    let n = i32((wid.x + wid.y * nwg.x) * COLS + col);
    let m0 = i32(wid.z * {rows}u);
{body}
{epi}
}}
"#
    )
}

/// Coalesced 32-lane-per-row `Q6_K` `OpSDot` GEMV.
pub fn k_q6k_sdot(rows: usize) -> String {
    assert!(rows == 1 || rows == 4);
    let hdr = sdot_header(rows);
    let epi = sdot_epilogue(rows);
    let body = if rows == 1 {
        r#"
    var acc: f32 = 0.0;
    if (n < pc.N && m0 < pc.M) {
        let nb = u32(pc.K / 256);
        let row = pc.w_byte_off + u32(n) * nb * 210u;
        let hh = lane >> 4u;
        let pair = (lane >> 3u) & 1u;
        let i = lane & 7u;
        let hi = i >> 2u;
        let s_a = hh * 4u + pair;
        let s_b = s_a + 2u;
        let qh_sh_a = 2u * pair;
        let qh_sh_b = 2u * (pair + 2u);
        let xq_base = u32(m0) * u32(pc.K / 4);
        let xs_base = u32(m0) * u32(pc.K / 32);
        let hs_base = u32(m0) * u32(pc.K / 16);
        for (var b = 0u; b < nb; b++) {
            let p = row + b * 210u;
            let d = f16_at(p + 208u);
            let ql_w = word_at(p + 64u * hh + 32u * pair + 4u * i);
            let qh_w = word_at(p + 128u + 32u * hh + 4u * i);
            let qa = (ql_w & 0x0F0F0F0Fu) | (((qh_w >> qh_sh_a) & 0x03030303u) << 4u);
            let qb = ((ql_w >> 4u) & 0x0F0F0F0Fu) | (((qh_w >> qh_sh_b) & 0x03030303u) << 4u);
            let dl_a = d * f32(i8_at(p + 192u + 8u * hh + 2u * pair + hi));
            let dl_b = d * f32(i8_at(p + 192u + 8u * hh + 2u * (pair + 2u) + hi));
            let dx_a = XS[xs_base + b * 8u + s_a];
            let dx_b = XS[xs_base + b * 8u + s_b];
            let da = dot4I8Packed(qa, XQ[xq_base + b * 64u + s_a * 8u + i]);
            let db = dot4I8Packed(qb, XQ[xq_base + b * 64u + s_b * 8u + i]);
            acc += dx_a * dl_a * f32(da) + dx_b * dl_b * f32(db);
            if ((i & 3u) == 0u) {
                let hs_a = hs_base + b * 16u + s_a * 2u + hi;
                let hs_b = hs_base + b * 16u + s_b * 2u + hi;
                acc -= 32.0 * (dx_a * dl_a * f32(XSUM[hs_a]) + dx_b * dl_b * f32(XSUM[hs_b]));
            }
        }
    }
"#
    } else {
        r#"
    var acc = vec4<f32>(0.0);
    if (n < pc.N && m0 < pc.M) {
        let nb = u32(pc.K / 256);
        let row = pc.w_byte_off + u32(n) * nb * 210u;
        let hh = lane >> 4u;
        let pair = (lane >> 3u) & 1u;
        let i = lane & 7u;
        let hi = i >> 2u;
        let s_a = hh * 4u + pair;
        let s_b = s_a + 2u;
        let qh_sh_a = 2u * pair;
        let qh_sh_b = 2u * (pair + 2u);
        let last = pc.M - 1 - m0;
        let rm = vec4<u32>(u32(m0), u32(m0 + min(1, last)), u32(m0 + min(2, last)), u32(m0 + min(3, last)));
        let xq_stride = u32(pc.K / 4);
        let xs_stride = u32(pc.K / 32);
        let hs_stride = u32(pc.K / 16);
        for (var b = 0u; b < nb; b++) {
            let p = row + b * 210u;
            let d = f16_at(p + 208u);
            let ql_w = word_at(p + 64u * hh + 32u * pair + 4u * i);
            let qh_w = word_at(p + 128u + 32u * hh + 4u * i);
            let qa = (ql_w & 0x0F0F0F0Fu) | (((qh_w >> qh_sh_a) & 0x03030303u) << 4u);
            let qb = ((ql_w >> 4u) & 0x0F0F0F0Fu) | (((qh_w >> qh_sh_b) & 0x03030303u) << 4u);
            let dl_a = d * f32(i8_at(p + 192u + 8u * hh + 2u * pair + hi));
            let dl_b = d * f32(i8_at(p + 192u + 8u * hh + 2u * (pair + 2u) + hi));
            let b_xq_a = b * 64u + s_a * 8u + i;
            let b_xq_b = b * 64u + s_b * 8u + i;
            let b_xs_a = b * 8u + s_a;
            let b_xs_b = b * 8u + s_b;
            let b_hs_a = b * 16u + s_a * 2u + hi;
            let b_hs_b = b * 16u + s_b * 2u + hi;
            for (var r = 0u; r < 4u; r++) {
                let rr = rm[r];
                let dx_a = XS[rr * xs_stride + b_xs_a];
                let dx_b = XS[rr * xs_stride + b_xs_b];
                let da = dot4I8Packed(qa, XQ[rr * xq_stride + b_xq_a]);
                let db = dot4I8Packed(qb, XQ[rr * xq_stride + b_xq_b]);
                var v = dx_a * dl_a * f32(da) + dx_b * dl_b * f32(db);
                if ((i & 3u) == 0u) {
                    v -= 32.0 * (dx_a * dl_a * f32(XSUM[rr * hs_stride + b_hs_a])
                               + dx_b * dl_b * f32(XSUM[rr * hs_stride + b_hs_b]));
                }
                acc[r] += v;
            }
        }
    }
"#
    };
    format!(
        r#"
{hdr}
@compute @workgroup_size({QGEMV_SDOT_WG}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) num_sg: u32,
) {{
    let sg_packed = (num_sg * sg_size == WG) && (sg_size <= TEAM) && ((TEAM % sg_size) == 0u);
    let t = select(lid.x, sg_id * sg_size + sg_lane, sg_packed);
    let col = t / TEAM;
    let lane = t % TEAM;
    let n = i32((wid.x + wid.y * nwg.x) * COLS + col);
    let m0 = i32(wid.z * {rows}u);
{body}
{epi}
}}
"#
    )
}

/// Coalesced 32-lane-per-row `Q8_0` `OpSDot` GEMV (4 blocks = 128 weights per warp step).
pub fn k_q8_0_sdot(rows: usize) -> String {
    assert!(rows == 1 || rows == 4);
    let hdr = sdot_header(rows);
    let epi = sdot_epilogue(rows);
    let body = if rows == 1 {
        r#"
    var acc: f32 = 0.0;
    if (n < pc.N && m0 < pc.M) {
        let nb = u32(pc.K / 32);
        let row = pc.w_byte_off + u32(n) * nb * 34u;
        let blk_step = lane >> 3u;
        let i = lane & 7u;
        let xq_base = u32(m0) * u32(pc.K / 4);
        let xs_base = u32(m0) * nb;
        for (var b0 = 0u; b0 < nb; b0 += 4u) {
            let b = b0 + blk_step;
            if (b < nb) {
                let p = row + b * 34u;
                let d = f16_at(p);
                let qw = word_at(p + 2u + 4u * i);
                let dp = dot4I8Packed(qw, XQ[xq_base + b * 8u + i]);
                acc += d * XS[xs_base + b] * f32(dp);
            }
        }
    }
"#
    } else {
        r#"
    var acc = vec4<f32>(0.0);
    if (n < pc.N && m0 < pc.M) {
        let nb = u32(pc.K / 32);
        let row = pc.w_byte_off + u32(n) * nb * 34u;
        let blk_step = lane >> 3u;
        let i = lane & 7u;
        let last = pc.M - 1 - m0;
        let rm = vec4<u32>(u32(m0), u32(m0 + min(1, last)), u32(m0 + min(2, last)), u32(m0 + min(3, last)));
        let xq_stride = u32(pc.K / 4);
        for (var b0 = 0u; b0 < nb; b0 += 4u) {
            let b = b0 + blk_step;
            if (b < nb) {
                let p = row + b * 34u;
                let d = f16_at(p);
                let qw = word_at(p + 2u + 4u * i);
                for (var r = 0u; r < 4u; r++) {
                    let rr = rm[r];
                    let dp = dot4I8Packed(qw, XQ[rr * xq_stride + b * 8u + i]);
                    acc[r] += d * XS[rr * nb + b] * f32(dp);
                }
            }
        }
    }
"#
    };
    format!(
        r#"
{hdr}
@compute @workgroup_size({QGEMV_SDOT_WG}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) num_sg: u32,
) {{
    let sg_packed = (num_sg * sg_size == WG) && (sg_size <= TEAM) && ((TEAM % sg_size) == 0u);
    let t = select(lid.x, sg_id * sg_size + sg_lane, sg_packed);
    let col = t / TEAM;
    let lane = t % TEAM;
    let n = i32((wid.x + wid.y * nwg.x) * COLS + col);
    let m0 = i32(wid.z * {rows}u);
{body}
{epi}
}}
"#
    )
}

/// Generic 32-lane-per-row `OpSDot` GEMV for all remaining affine block-quantized
/// formats (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q5_K`, `Q2_K`, `Q3_K`, `Q8_1`, `Q8_K`),
/// honoring `w_byte_off` with dedicated `M == 1` scalar and 4-row prefill paths.
pub fn k_qgemv_sdot_gen(rows: usize) -> String {
    assert!(rows == 1 || rows == 4);
    let hdr = sdot_header(rows);
    let epi = sdot_epilogue(rows);
    let body = if rows == 1 {
        r#"
    var acc: f32 = 0.0;
    if (n < pc.N && m0 < pc.M) {
        let spb = pc.qk / 32;
        let nsub = pc.K / 32;
        let row = pc.w_byte_off + u32(n) * u32(pc.K / pc.qk) * u32(pc.bsz);
        let xq_base = u32(m0) * u32(pc.K / 4);
        let xs_base = u32(m0) * u32(nsub);
        let hs_base = u32(m0) * u32(pc.K / 16);
        for (var s = i32(lane); s < nsub; s += i32(TEAM)) {
            let b = s / spb;
            let sub = unpack_sub(pc.qt, row + u32(b) * u32(pc.bsz), u32(s - b * spb));
            let xw = xq_base + u32(s) * 8u;
            var d0 = 0;
            var d1 = 0;
            for (var i = 0u; i < 4u; i++) {
                d0 += dot4I8Packed(sub.q[i], XQ[xw + i]);
                d1 += dot4I8Packed(sub.q[i + 4u], XQ[xw + 4u + i]);
            }
            let hs = hs_base + u32(s) * 2u;
            let dx = XS[xs_base + u32(s)];
            acc += dx * ((sub.a.x * f32(d0) + sub.b.x * f32(XSUM[hs]))
                       + (sub.a.y * f32(d1) + sub.b.y * f32(XSUM[hs + 1u])));
        }
    }
"#
    } else {
        r#"
    var acc = vec4<f32>(0.0);
    if (n < pc.N && m0 < pc.M) {
        let spb = pc.qk / 32;
        let nsub = pc.K / 32;
        let row = pc.w_byte_off + u32(n) * u32(pc.K / pc.qk) * u32(pc.bsz);
        let last = pc.M - 1 - m0;
        let rm = vec4<u32>(u32(m0), u32(m0 + min(1, last)), u32(m0 + min(2, last)), u32(m0 + min(3, last)));
        let xq_stride = u32(pc.K / 4);
        let xs_stride = u32(nsub);
        let hs_stride = u32(pc.K / 16);
        for (var s = i32(lane); s < nsub; s += i32(TEAM)) {
            let b = s / spb;
            let sub = unpack_sub(pc.qt, row + u32(b) * u32(pc.bsz), u32(s - b * spb));
            for (var r = 0u; r < 4u; r++) {
                let rr = rm[r];
                let xw = rr * xq_stride + u32(s) * 8u;
                var d0 = 0;
                var d1 = 0;
                for (var i = 0u; i < 4u; i++) {
                    d0 += dot4I8Packed(sub.q[i], XQ[xw + i]);
                    d1 += dot4I8Packed(sub.q[i + 4u], XQ[xw + 4u + i]);
                }
                let hs = rr * hs_stride + u32(s) * 2u;
                let dx = XS[rr * xs_stride + u32(s)];
                acc[r] += dx * ((sub.a.x * f32(d0) + sub.b.x * f32(XSUM[hs]))
                              + (sub.a.y * f32(d1) + sub.b.y * f32(XSUM[hs + 1u])));
            }
        }
    }
"#
    };
    format!(
        r#"
{hdr}
@compute @workgroup_size({QGEMV_SDOT_WG}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) num_sg: u32,
) {{
    let sg_packed = (num_sg * sg_size == WG) && (sg_size <= TEAM) && ((TEAM % sg_size) == 0u);
    let t = select(lid.x, sg_id * sg_size + sg_lane, sg_packed);
    let col = t / TEAM;
    let lane = t % TEAM;
    let n = i32((wid.x + wid.y * nwg.x) * COLS + col);
    let m0 = i32(wid.z * {rows}u);
{body}
{epi}
}}
"#
    )
}
