//! Pure-assembly ARMv9 SME (`FEAT_SME`) `fmopa` outer-product microkernel.
//!
//! All Rust code, allocation, and block dequantization stay strictly outside
//! streaming mode (`PSTATE.SM == 0`). Only the `#[inline(never)]` leaf
//! [`fmopa_tile_f32`] enters streaming mode via `smstart`, accumulates a
//! single `svl × svl` tile using `fmopa za0.s`, stores active rows with
//! `st1w`, and exits cleanly with `smstop`.
//!
//! Runtime safety guards:
//! - Before touching `smstart` or `rdsvl`, both entry points read
//!   `tpidr2_el0` and return immediately (`None` / `false`) if non-zero,
//!   ensuring callers fall back cleanly to `try_tiled_neon` whenever an
//!   enclosing runtime owns lazy-saved ZA state.
//! - Callee-saved SIMD registers `v8..v15` (full 128-bit `q8..q15`) are
//!   saved to the stack before `smstart` and restored after `smstop`
//!   because both instructions architecturally zero `z0..z31`.
//! - The vector length is always queried dynamically with `rdsvl` / `cntw`;
//!   no 512-bit (or any other fixed) SVL is assumed.

/// Query the streaming vector length in `f32` lanes (`SVL_B / 4`).
///
/// Returns `None` if SME is unavailable, if `TPIDR2_EL0 != 0`, or if the
/// reported lane count is outside the supported power-of-two range `4..=64`.
#[inline(never)]
pub(crate) fn svl_f32() -> Option<usize> {
    if !crate::simd::sme_available() {
        return None;
    }
    let lanes: usize;
    // SAFETY: `sme_available()` guarantees `FEAT_SME` is supported, so
    // `tpidr2_el0` and `rdsvl` are valid instructions outside streaming mode.
    unsafe {
        core::arch::asm!(
            ".arch_extension sme",
            "mrs {tmp}, tpidr2_el0",
            "cbnz {tmp}, 2f",
            "rdsvl {out}, #1",
            "lsr {out}, {out}, #2",
            "b 3f",
            "2:",
            "mov {out}, xzr",
            "3:",
            tmp = out(reg) _,
            out = lateout(reg) lanes,
            options(nomem, nostack, preserves_flags),
        );
    }
    if (4..=64).contains(&lanes) && lanes.is_power_of_two() {
        Some(lanes)
    } else {
        None
    }
}

/// Compute `tile_out[mr, nr] = a_panel[k_len, svl]^T * b_panel[k_len, svl]`
/// (stored with row stride `svl`) using a single ARMv9 SME `fmopa za0.s` loop.
///
/// Returns `false` immediately without entering streaming mode if
/// `TPIDR2_EL0 != 0` (or if `cntw` disagrees with `svl`), so the caller can
/// fall back to exact F32 `try_tiled_neon`.
///
/// # Safety
/// - `crate::simd::sme_available()` must be `true`.
/// - `PSTATE.SM` must be `0` on entry.
/// - `a_panel` and `b_panel` must each be valid for reading `k_len * svl` `f32`s.
/// - `tile_out` must be valid for writing `mr * svl` `f32`s (row stride `svl`).
#[inline(never)]
pub(crate) unsafe fn fmopa_tile_f32(
    a_panel: *const f32,
    b_panel: *const f32,
    tile_out: *mut f32,
    mr: usize,
    nr: usize,
    k_len: usize,
    svl: usize,
) -> bool {
    if mr == 0 || nr == 0 || k_len == 0 || svl == 0 || mr > svl || nr > svl {
        return false;
    }
    let ok: usize;
    core::arch::asm!(
        ".arch_extension sme",
        "mrs {tmp}, tpidr2_el0",
        "cbnz {tmp}, 2f",
        // Save full 128-bit q8..q15 before smstart zeroes z0..z31.
        // Predicate registers p0..p15 and ffr are caller-saved under standard AAPCS64
        // and architecturally zeroed by smstart/smstop, so they need no save/restore.
        "sub sp, sp, #128",
        "stp q8, q9, [sp, #0]",
        "stp q10, q11, [sp, #32]",
        "stp q12, q13, [sp, #64]",
        "stp q14, q15, [sp, #96]",
        "smstart",
        "cntw {actual_svl}",
        "cmp {actual_svl}, {expected_svl}",
        "b.ne 3f",
        "lsl {row_bytes}, {actual_svl}, #2",
        "zero {{za}}",
        "whilelt p0.s, xzr, {mr}",
        "whilelt p1.s, xzr, {nr}",
        "4:",
        "cbz {k_rem}, 5f",
        "ld1w {{z0.s}}, p0/z, [{a_ptr}]",
        "ld1w {{z1.s}}, p1/z, [{b_ptr}]",
        "fmopa za0.s, p0/m, p1/m, z0.s, z1.s",
        "add {a_ptr}, {a_ptr}, {row_bytes}",
        "add {b_ptr}, {b_ptr}, {row_bytes}",
        "sub {k_rem}, {k_rem}, #1",
        "b 4b",
        "5:",
        "mov x12, xzr",
        "6:",
        "cmp x12, {mr}",
        "b.hs 7f",
        "st1w {{za0h.s[w12, 0]}}, p1, [{out_ptr}]",
        "add {out_ptr}, {out_ptr}, {row_bytes}",
        "add x12, x12, #1",
        "b 6b",
        "7:",
        "smstop",
        "ldp q8, q9, [sp, #0]",
        "ldp q10, q11, [sp, #32]",
        "ldp q12, q13, [sp, #64]",
        "ldp q14, q15, [sp, #96]",
        "add sp, sp, #128",
        "mov {ok}, #1",
        "b 9f",
        "3:",
        "smstop",
        "ldp q8, q9, [sp, #0]",
        "ldp q10, q11, [sp, #32]",
        "ldp q12, q13, [sp, #64]",
        "ldp q14, q15, [sp, #96]",
        "add sp, sp, #128",
        "2:",
        "mov {ok}, xzr",
        "9:",
        a_ptr = inout(reg) a_panel => _,
        b_ptr = inout(reg) b_panel => _,
        out_ptr = inout(reg) tile_out => _,
        mr = in(reg) mr,
        nr = in(reg) nr,
        k_rem = inout(reg) k_len => _,
        expected_svl = in(reg) svl,
        actual_svl = out(reg) _,
        row_bytes = out(reg) _,
        tmp = out(reg) _,
        ok = lateout(reg) ok,
        out("x12") _,
        out("v0") _,
        out("v1") _,
        out("v2") _,
        out("v3") _,
        out("v4") _,
        out("v5") _,
        out("v6") _,
        out("v7") _,
        out("v16") _,
        out("v17") _,
        out("v18") _,
        out("v19") _,
        out("v20") _,
        out("v21") _,
        out("v22") _,
        out("v23") _,
        out("v24") _,
        out("v25") _,
        out("v26") _,
        out("v27") _,
        out("v28") _,
        out("v29") _,
        out("v30") _,
        out("v31") _,
    );
    ok != 0
}
