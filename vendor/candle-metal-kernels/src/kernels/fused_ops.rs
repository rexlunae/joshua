use crate::linear_split;
use crate::utils::{BufferOffset, EncoderProvider};
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, Device, Kernels, MetalKernelError,
    Output, Source,
};
use objc2_metal::MTLSize;

/// Fused SwiGLU: `out[i] = silu(gate[i]) * up[i]` for contiguous `f32` buffers.
#[allow(clippy::too_many_arguments)]
pub fn call_swiglu_f32(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    n: usize,
    gate: BufferOffset,
    up: BufferOffset,
    out: &Buffer,
) -> Result<(), MetalKernelError> {
    if n == 0 {
        return Ok(());
    }
    if n > u32::MAX as usize {
        return Err(MetalKernelError::InvalidInput(format!(
            "swiglu_f32 n={n} exceeds u32 grid limit"
        )));
    }
    let pipeline = kernels.load_pipeline(device, Source::FusedOps, "swiglu_f32")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "swiglu_f32 n={n}");
    set_params!(encoder, (n, &gate, &up, Output::new(out)));
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, n);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

/// Weighted MoE expert reduction:
/// `out[b, c] = sum_{s=0..topk-1} x[b, s, c] * weights[b, s]`.
#[allow(clippy::too_many_arguments)]
pub fn call_moe_weighted_sum_f32(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    batch: usize,
    topk: usize,
    hidden: usize,
    x: BufferOffset,
    weights: BufferOffset,
    out: &Buffer,
) -> Result<(), MetalKernelError> {
    let total = batch * hidden;
    if total == 0 || topk == 0 {
        return Ok(());
    }
    if total > u32::MAX as usize {
        return Err(MetalKernelError::InvalidInput(format!(
            "moe_weighted_sum_f32 total={total} exceeds u32 grid limit"
        )));
    }
    let pipeline = kernels.load_pipeline(device, Source::FusedOps, "moe_weighted_sum_f32")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "moe_weighted_sum_f32 batch={batch} topk={topk} hidden={hidden}"
    );
    set_params!(
        encoder,
        (batch, topk, hidden, &x, &weights, Output::new(out))
    );
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, total);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

/// Fused residual add + RMSNorm:
/// `out_sum = x + h`, `out_norm = rsqrt(mean(out_sum^2) + eps) * out_sum * alpha`.
#[allow(clippy::too_many_arguments)]
pub fn call_residual_add_rms_norm_f32(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    rows: usize,
    ncols: usize,
    eps: f32,
    x: BufferOffset,
    h: BufferOffset,
    alpha: BufferOffset,
    out_sum: &Buffer,
    out_norm: &Buffer,
) -> Result<(), MetalKernelError> {
    if rows == 0 || ncols == 0 {
        return Ok(());
    }
    let pipeline = kernels.load_pipeline(device, Source::FusedOps, "residual_add_rms_norm_f32")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "residual_add_rms_norm_f32 rows={rows} ncols={ncols}"
    );
    set_params!(
        encoder,
        (
            &x,
            &h,
            &alpha,
            Output::new(out_sum),
            Output::new(out_norm),
            rows,
            ncols,
            eps
        )
    );
    encoder.dispatch_thread_groups(
        MTLSize {
            width: rows,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// Single-row (`b == 1, seq == 1`) fused Q8 KV cache append for both K and V.
#[allow(clippy::too_many_arguments)]
pub fn call_kv_append_q8(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    n_kv: usize,
    cap: usize,
    dst_row: usize,
    dk: usize,
    dv: usize,
    k_nb: usize,
    v_nb: usize,
    k_src: BufferOffset,
    v_src: BufferOffset,
    k_codes: BufferOffset,
    k_scales: BufferOffset,
    v_codes: BufferOffset,
    v_scales: BufferOffset,
) -> Result<(), MetalKernelError> {
    let total_blocks = n_kv * (k_nb + v_nb);
    if total_blocks == 0 {
        return Ok(());
    }
    let pipeline = kernels.load_pipeline(device, Source::FusedOps, "kv_append_q8")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "kv_append_q8 n_kv={n_kv} cap={cap} dst_row={dst_row} dk={dk} dv={dv}"
    );
    set_params!(
        encoder,
        (
            &k_src,
            &v_src,
            Output::with_offset(k_codes.buffer, k_codes.offset_in_bytes),
            Output::with_offset(k_scales.buffer, k_scales.offset_in_bytes),
            Output::with_offset(v_codes.buffer, v_codes.offset_in_bytes),
            Output::with_offset(v_scales.buffer, v_scales.offset_in_bytes),
            n_kv,
            cap,
            dst_row,
            dk,
            dv,
            k_nb,
            v_nb
        )
    );
    encoder.dispatch_thread_groups(
        MTLSize {
            width: total_blocks.div_ceil(4),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// Bulk Q8 KV cache append for `[heads, src_seq, d]` `f32` rows into
/// `[heads, dst_cap, d]` `u8` codes + `[heads, dst_cap, nb]` `f32` scales.
#[allow(clippy::too_many_arguments)]
pub fn call_kv_append_bulk_q8(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    heads: usize,
    src_seq: usize,
    dst_cap: usize,
    dst_row: usize,
    d: usize,
    nb: usize,
    src: BufferOffset,
    dst_codes: BufferOffset,
    dst_scales: BufferOffset,
) -> Result<(), MetalKernelError> {
    let total_blocks = heads * src_seq * nb;
    if total_blocks == 0 || d == 0 {
        return Ok(());
    }
    let pipeline = kernels.load_pipeline(device, Source::FusedOps, "kv_append_bulk_q8")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "kv_append_bulk_q8 heads={heads} src_seq={src_seq} dst_cap={dst_cap} dst_row={dst_row} d={d} nb={nb}"
    );
    set_params!(
        encoder,
        (
            &src,
            Output::with_offset(dst_codes.buffer, dst_codes.offset_in_bytes),
            Output::with_offset(dst_scales.buffer, dst_scales.offset_in_bytes),
            heads,
            src_seq,
            dst_cap,
            dst_row,
            d,
            nb
        )
    );
    encoder.dispatch_thread_groups(
        MTLSize {
            width: total_blocks.div_ceil(4),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// Dequantize `[heads, cap, d]` `u8` Q8 codes + `[heads, cap, nb]` `f32` scales
/// into contiguous `[heads, seq_total, d]` `f32`.
#[allow(clippy::too_many_arguments)]
pub fn call_kv_dequant_q8_f32(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    heads: usize,
    cap: usize,
    seq_total: usize,
    d: usize,
    nb: usize,
    codes: BufferOffset,
    scales: BufferOffset,
    out: &Buffer,
) -> Result<(), MetalKernelError> {
    let total = heads * seq_total * d;
    if total == 0 {
        return Ok(());
    }
    if total > u32::MAX as usize {
        return Err(MetalKernelError::InvalidInput(format!(
            "kv_dequant_q8_f32 total={total} exceeds u32 grid limit"
        )));
    }
    let pipeline = kernels.load_pipeline(device, Source::FusedOps, "kv_dequant_q8_f32")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "kv_dequant_q8_f32 heads={heads} cap={cap} seq_total={seq_total} d={d} nb={nb}"
    );
    set_params!(
        encoder,
        (
            &codes,
            &scales,
            Output::new(out),
            heads,
            cap,
            seq_total,
            d,
            nb
        )
    );
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, total);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

/// Fused single-token per-head QK RMSNorm + RoPE + F32/F16 KV cache append.
/// `is_f16` selects `qk_norm_rope_kv_append_f16` vs `qk_norm_rope_kv_append_f32`.
#[allow(clippy::too_many_arguments)]
pub fn call_qk_norm_rope_kv_append_dense(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    is_f16: bool,
    q_in: BufferOffset,
    k_in: BufferOffset,
    v_in: BufferOffset,
    q_norm_w: BufferOffset,
    k_norm_w: BufferOffset,
    cos_table: BufferOffset,
    sin_table: BufferOffset,
    q_out: &Buffer,
    k_dst: BufferOffset,
    v_dst: BufferOffset,
    pos: usize,
    n_q: usize,
    n_kv: usize,
    cap: usize,
    hd: usize,
    q_head_stride: usize,
    n_rot: usize,
    interleaved: bool,
    has_q_norm: bool,
    has_k_norm: bool,
    q_eps: f32,
    k_eps: f32,
) -> Result<(), MetalKernelError> {
    if hd == 0 || hd > 256 || n_q + n_kv == 0 {
        return Err(MetalKernelError::InvalidInput(format!(
            "qk_norm_rope_kv_append invalid dims: n_q={n_q} n_kv={n_kv} hd={hd}"
        )));
    }
    let name = if is_f16 {
        "qk_norm_rope_kv_append_f16"
    } else {
        "qk_norm_rope_kv_append_f32"
    };
    let pipeline = kernels.load_pipeline(device, Source::FusedOps, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "{name} n_q={n_q} n_kv={n_kv} hd={hd} pos={pos}"
    );
    set_params!(
        encoder,
        (
            &q_in,
            &k_in,
            &v_in,
            &q_norm_w,
            &k_norm_w,
            &cos_table,
            &sin_table,
            Output::new(q_out),
            Output::with_offset(k_dst.buffer, k_dst.offset_in_bytes),
            Output::with_offset(v_dst.buffer, v_dst.offset_in_bytes),
            pos,
            n_q,
            n_kv,
            cap,
            hd,
            q_head_stride,
            n_rot,
            u32::from(interleaved),
            u32::from(has_q_norm),
            u32::from(has_k_norm),
            q_eps,
            k_eps
        )
    );
    encoder.dispatch_thread_groups(
        MTLSize {
            width: n_q + n_kv,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// Fused single-token per-head QK RMSNorm + RoPE + Q8 KV cache append.
#[allow(clippy::too_many_arguments)]
pub fn call_qk_norm_rope_kv_append_q8(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    q_in: BufferOffset,
    k_in: BufferOffset,
    v_in: BufferOffset,
    q_norm_w: BufferOffset,
    k_norm_w: BufferOffset,
    cos_table: BufferOffset,
    sin_table: BufferOffset,
    q_out: &Buffer,
    k_codes: BufferOffset,
    k_scales: BufferOffset,
    v_codes: BufferOffset,
    v_scales: BufferOffset,
    pos: usize,
    n_q: usize,
    n_kv: usize,
    cap: usize,
    hd: usize,
    nb: usize,
    q_head_stride: usize,
    n_rot: usize,
    interleaved: bool,
    has_q_norm: bool,
    has_k_norm: bool,
    q_eps: f32,
    k_eps: f32,
) -> Result<(), MetalKernelError> {
    if hd == 0 || hd > 256 || nb == 0 || !hd.is_multiple_of(nb) || n_q + n_kv == 0 {
        return Err(MetalKernelError::InvalidInput(format!(
            "qk_norm_rope_kv_append_q8 invalid dims: n_q={n_q} n_kv={n_kv} hd={hd} nb={nb}"
        )));
    }
    let pipeline =
        kernels.load_pipeline(device, Source::FusedOps, "qk_norm_rope_kv_append_q8")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "qk_norm_rope_kv_append_q8 n_q={n_q} n_kv={n_kv} hd={hd} nb={nb} pos={pos}"
    );
    set_params!(
        encoder,
        (
            &q_in,
            &k_in,
            &v_in,
            &q_norm_w,
            &k_norm_w,
            &cos_table,
            &sin_table,
            Output::new(q_out),
            Output::with_offset(k_codes.buffer, k_codes.offset_in_bytes),
            Output::with_offset(k_scales.buffer, k_scales.offset_in_bytes),
            Output::with_offset(v_codes.buffer, v_codes.offset_in_bytes),
            Output::with_offset(v_scales.buffer, v_scales.offset_in_bytes),
            pos,
            n_q,
            n_kv,
            cap,
            hd,
            nb,
            q_head_stride,
            n_rot,
            u32::from(interleaved),
            u32::from(has_q_norm),
            u32::from(has_k_norm),
            q_eps,
            k_eps
        )
    );
    encoder.dispatch_thread_groups(
        MTLSize {
            width: n_q + n_kv,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}
