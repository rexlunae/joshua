use crate::utils::EncoderProvider;
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, Device, Kernels, MetalKernelError,
    Output, Source,
};
use objc2_metal::MTLSize;

#[derive(Debug, Clone, Copy)]
pub enum GgmlDType {
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    F16,
    F32,
    BF16,
}

#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_mv_t(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    (b, m, n, k): (usize, usize, usize, usize),
    lhs: &Buffer,
    lhs_offset: usize,
    rhs: &Buffer,
    dst_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    call_quantized_matmul_mv_t_impl(
        device, ep, kernels, dtype, (b, m, n, k), lhs, lhs_offset, rhs, 0, dst_offset, dst,
    )
}

/// `call_quantized_matmul_mv_t` with a byte offset for the weight (`rhs`)
/// buffer.  Joshua's vendored addition: lets one no-copy Metal buffer back a
/// whole memory-mapped GGUF file, with each quantized tensor bound at its own
/// file offset.
pub fn call_quantized_matmul_mv_t_zc(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    (b, m, n, k): (usize, usize, usize, usize),
    lhs: &Buffer,
    lhs_offset: usize,
    rhs: &Buffer,
    rhs_offset: usize,
    dst_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    call_quantized_matmul_mv_t_impl(
        device, ep, kernels, dtype, (b, m, n, k), lhs, lhs_offset, rhs, rhs_offset, dst_offset, dst,
    )
}

#[allow(clippy::too_many_arguments)]
fn call_quantized_matmul_mv_t_impl(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    (b, m, n, k): (usize, usize, usize, usize),
    lhs: &Buffer,
    lhs_offset: usize,
    rhs: &Buffer,
    rhs_offset: usize,
    dst_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    // Everything is in reverse
    let ne00 = k as i64;
    let ne01 = n as i64;
    let ne02 = b as i64;
    let ne03 = 1i64;

    let nb00 = 0i64;
    let nb01 = 0i64;
    let nb02 = 0i64;

    let ne10 = k as i64;
    let ne11 = m as i64;
    let ne12 = b as i64;
    let ne13 = 1i64;

    let nb10 = 0i64;
    let nb11 = 0i64;
    let nb12 = 0i64;

    let ne0 = n as i64;
    let ne1 = m as i64;
    let r2: u32 = (ne12 / ne02) as u32;
    let r3: u32 = (ne13 / ne03) as u32;

    let (nth0, nth1, align) = match dtype {
        GgmlDType::Q4_0
        | GgmlDType::Q4_1
        | GgmlDType::Q5_0
        | GgmlDType::Q5_1
        | GgmlDType::Q8_0
        | GgmlDType::Q8_1 => {
            let nth0 = 8;
            let nth1 = 8;
            let align = 8;
            (nth0, nth1, align)
        }
        GgmlDType::Q2K => {
            // Fixing a bug in Metal for GGML
            // https://github.com/ggerganov/llama.cpp/blob/b8109bc0139f15a5b321909f47510b89dca47ffc/ggml-metal.m#L1576
            let nth0 = 2;
            let nth1 = 32;
            let align = 4;
            (nth0, nth1, align)
        }
        GgmlDType::Q4K => {
            let nth0 = 4;
            let nth1 = 8;
            let align = 4;
            (nth0, nth1, align)
        }
        GgmlDType::Q3K | GgmlDType::Q5K => {
            let nth0 = 2;
            let nth1 = 32;
            let align = 4;
            (nth0, nth1, align)
        }
        GgmlDType::Q6K => {
            let nth0 = 2;
            let nth1 = 32;
            let align = 2;
            (nth0, nth1, align)
        }
        GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::Q8K => {
            // Original implem uses rows
            let nth0 = 32;
            let nth1 = 1;
            let align = 8;
            (nth0, nth1, align)
        }
        GgmlDType::F32 => {
            let nth0 = 32;
            let nth1 = 1;
            let align = 8;
            (nth0, nth1, align)
        }
    };
    let thread_groups_count = MTLSize {
        width: divide(ne01 as usize, align),
        height: ne11 as usize,
        depth: (ne12 * ne13) as usize,
    };
    let threads_per_threadgroup = MTLSize {
        width: nth0,
        height: nth1,
        depth: 1,
    };
    let name = match dtype {
        GgmlDType::Q4_0 => "kernel_mul_mv_q4_0_f32",
        GgmlDType::Q4_1 => "kernel_mul_mv_q4_1_f32",
        GgmlDType::Q5_0 => "kernel_mul_mv_q5_0_f32",
        GgmlDType::Q5_1 => "kernel_mul_mv_q5_1_f32",
        GgmlDType::Q8_0 => "kernel_mul_mv_q8_0_f32",
        GgmlDType::Q8_1 => "kernel_mul_mv_q8_1_f32",
        GgmlDType::Q2K => "kernel_mul_mv_q2_K_f32",
        GgmlDType::Q3K => "kernel_mul_mv_q3_K_f32",
        GgmlDType::Q4K => "kernel_mul_mv_q4_K_f32",
        GgmlDType::Q5K => "kernel_mul_mv_q5_K_f32",
        GgmlDType::Q6K => "kernel_mul_mv_q6_K_f32",
        GgmlDType::Q8K => "kernel_mul_mv_q8_K_f32",
        GgmlDType::F16 => "kernel_mul_mv_f16_f32",
        GgmlDType::BF16 => "kernel_mul_mv_bf16_f32",
        GgmlDType::F32 => "kernel_mul_mv_f32_f32",
    };

    let pipeline = kernels.load_pipeline(device, Source::Quantized, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "qmm_mv {name} B={b} M={m} K={k} N={n}");

    set_params!(
        encoder,
        (
            (rhs, rhs_offset),
            (lhs, lhs_offset),
            Output::with_offset(dst, dst_offset),
            ne00,
            ne01,
            ne02,
            nb00,
            nb01,
            nb02,
            ne10,
            ne11,
            ne12,
            nb10,
            nb11,
            nb12,
            ne0,
            ne1,
            r2,
            r3
        )
    );

    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

/// - src0 is usually weight
/// - src1 is usually xs
#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_mm_t(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    src0_shape: &[usize],
    src0_stride: &[usize],
    src0: &Buffer,
    src1_shape: &[usize],
    src1_stride: &[usize],
    src1: &Buffer,
    src1_offset: usize,
    dst_shape: &[usize],
    dst_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    call_quantized_matmul_mm_t_impl(
        device, ep, kernels, dtype, src0_shape, src0_stride, src0, 0, src1_shape, src1_stride,
        src1, src1_offset, dst_shape, dst_offset, dst,
    )
}

/// `call_quantized_matmul_mm_t` with a byte offset for the weight (`src0`)
/// buffer.  See `call_quantized_matmul_mv_t_zc`.
pub fn call_quantized_matmul_mm_t_zc(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    src0_shape: &[usize],
    src0_stride: &[usize],
    src0: &Buffer,
    src0_offset: usize,
    src1_shape: &[usize],
    src1_stride: &[usize],
    src1: &Buffer,
    src1_offset: usize,
    dst_shape: &[usize],
    dst_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    call_quantized_matmul_mm_t_impl(
        device, ep, kernels, dtype, src0_shape, src0_stride, src0, src0_offset, src1_shape,
        src1_stride, src1, src1_offset, dst_shape, dst_offset, dst,
    )
}

#[allow(clippy::too_many_arguments)]
fn call_quantized_matmul_mm_t_impl(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    src0_shape: &[usize],
    src0_stride: &[usize],
    src0: &Buffer,
    src0_offset: usize,
    src1_shape: &[usize],
    src1_stride: &[usize],
    src1: &Buffer,
    src1_offset: usize,
    dst_shape: &[usize],
    dst_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    // Everything is in reverse
    let ne00 = src0_shape[src0_shape.len() - 1] as i64;
    let ne01 = src0_shape[src0_shape.len() - 2] as i64;
    let ne02 = src0_shape[src0_shape.len() - 3] as i64;
    let ne03 = src0_shape[src0_shape.len() - 4] as i64;

    let nb01 = src0_stride[src0_stride.len() - 2] as i64;
    let nb02 = src0_stride[src0_stride.len() - 3] as i64;
    let nb03 = src0_stride[src0_stride.len() - 4] as i64;

    let ne11 = src1_shape[src1_shape.len() - 2] as i64;
    let ne12 = src1_shape[src1_shape.len() - 3] as i64;
    let ne13 = src1_shape[src1_shape.len() - 4] as i64;

    let nb10 = src1_stride[src1_stride.len() - 1] as i64;
    let nb11 = src1_stride[src1_stride.len() - 2] as i64;
    let nb12 = src1_stride[src1_stride.len() - 3] as i64;
    let nb13 = src1_stride[src1_stride.len() - 4] as i64;

    let ne0 = dst_shape[dst_shape.len() - 1] as i64;
    let ne1 = dst_shape[dst_shape.len() - 2] as i64;
    let r2 = (ne12 / ne02) as u32;
    let r3 = (ne13 / ne03) as u32;

    let thread_groups_count = MTLSize {
        width: divide(ne11 as usize, 32),
        height: divide(ne01 as usize, 64),
        depth: (ne12 * ne13) as usize,
    };
    let threads_per_threadgroup = MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };
    let name = match dtype {
        GgmlDType::Q4_0 => "kernel_mul_mm_q4_0_f32",
        GgmlDType::Q4_1 => "kernel_mul_mm_q4_1_f32",
        GgmlDType::Q5_0 => "kernel_mul_mm_q5_0_f32",
        GgmlDType::Q5_1 => "kernel_mul_mm_q5_1_f32",
        GgmlDType::Q8_0 => "kernel_mul_mm_q8_0_f32",
        GgmlDType::Q2K => "kernel_mul_mm_q2_K_f32",
        GgmlDType::Q3K => "kernel_mul_mm_q3_K_f32",
        GgmlDType::Q4K => "kernel_mul_mm_q4_K_f32",
        GgmlDType::Q5K => "kernel_mul_mm_q5_K_f32",
        GgmlDType::Q6K => "kernel_mul_mm_q6_K_f32",
        GgmlDType::F16 => "kernel_mul_mm_f16_f32",
        GgmlDType::BF16 => "kernel_mul_mm_bf16_f32",
        GgmlDType::F32 => "kernel_mul_mm_f32_f32",
        GgmlDType::Q8_1 => Err(MetalKernelError::UnsupportedDTypeForOp("Q8_1", "qmatmul"))?,
        GgmlDType::Q8K => Err(MetalKernelError::UnsupportedDTypeForOp("Q8K", "qmatmul"))?,
    };

    let pipeline = kernels.load_pipeline(device, Source::Quantized, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "qmm_mm {name} M={ne11} K={ne00} N={ne01}");

    set_params!(
        encoder,
        (
            (src0, src0_offset),
            (src1, src1_offset),
            Output::with_offset(dst, dst_offset),
            ne00,
            ne02,
            nb01,
            nb02,
            nb03,
            ne12,
            nb10,
            nb11,
            nb12,
            nb13,
            ne0,
            ne1,
            r2,
            r3
        )
    );

    encoder.set_threadgroup_memory_length(0, 8192);

    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_quantized_get_rows(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    hidden_size: usize,
    row_stride: usize,
    ids_len: usize,
    src: &Buffer,
    ids: &Buffer,
    ids_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    call_quantized_get_rows_impl(
        device, ep, kernels, dtype, hidden_size, row_stride, ids_len, src, 0, ids, ids_offset, dst,
    )
}

/// `call_quantized_get_rows` with a byte offset for the weight (`src`)
/// buffer.  See `call_quantized_matmul_mv_t_zc`.
pub fn call_quantized_get_rows_zc(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    hidden_size: usize,
    row_stride: usize,
    ids_len: usize,
    src: &Buffer,
    src_offset: usize,
    ids: &Buffer,
    ids_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    call_quantized_get_rows_impl(
        device, ep, kernels, dtype, hidden_size, row_stride, ids_len, src, src_offset, ids,
        ids_offset, dst,
    )
}

#[allow(clippy::too_many_arguments)]
fn call_quantized_get_rows_impl(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    hidden_size: usize,
    row_stride: usize,
    ids_len: usize,
    src: &Buffer,
    src_offset: usize,
    ids: &Buffer,
    ids_offset: usize,
    dst: &Buffer,
) -> Result<(), MetalKernelError> {
    let dst_row_stride = hidden_size * core::mem::size_of::<f32>();
    let name = match dtype {
        GgmlDType::F32 => "kernel_get_rows_f32",
        GgmlDType::F16 => "kernel_get_rows_f16",
        GgmlDType::BF16 => "kernel_get_rows_bf16",
        GgmlDType::Q4_0 => "kernel_get_rows_q4_0",
        GgmlDType::Q4_1 => "kernel_get_rows_q4_1",
        GgmlDType::Q5_0 => "kernel_get_rows_q5_0",
        GgmlDType::Q5_1 => "kernel_get_rows_q5_1",
        GgmlDType::Q8_0 => "kernel_get_rows_q8_0",
        GgmlDType::Q2K => "kernel_get_rows_q2_K",
        GgmlDType::Q3K => "kernel_get_rows_q3_K",
        GgmlDType::Q4K => "kernel_get_rows_q4_K",
        GgmlDType::Q5K => "kernel_get_rows_q5_K",
        GgmlDType::Q6K => "kernel_get_rows_q6_K",
        GgmlDType::Q8_1 => Err(MetalKernelError::UnsupportedDTypeForOp("Q8_1", "get_rows"))?,
        GgmlDType::Q8K => Err(MetalKernelError::UnsupportedDTypeForOp("Q8K", "get_rows"))?,
    };

    let pipeline = kernels.load_pipeline(device, Source::Quantized, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "qget_rows {name} ids={ids_len} hidden={hidden_size}"
    );

    let thread_groups_count = MTLSize {
        width: ids_len,
        height: 1,
        depth: 1,
    };
    let threads_per_threadgroup = MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };

    set_params!(
        encoder,
        (
            (src, src_offset),
            (ids, ids_offset),
            Output::new(dst),
            hidden_size as i64,
            row_stride as u64,
            0u64,
            ids_len as i64,
            core::mem::size_of::<u32>() as u64,
            0u64,
            dst_row_stride as u64,
            0u64
        )
    );

    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

/// Output-row alignment (rows per threadgroup) required by `kernel_mul_mv_id_*`
/// for `dtype`, or `None` when `dtype` has no `kernel_mul_mv_id` instantiation.
pub fn mul_mv_id_align(dtype: GgmlDType) -> Option<usize> {
    match dtype {
        GgmlDType::Q4_0
        | GgmlDType::Q4_1
        | GgmlDType::Q5_0
        | GgmlDType::Q5_1
        | GgmlDType::Q8_0
        | GgmlDType::Q2K => Some(8),
        GgmlDType::Q3K | GgmlDType::Q4K | GgmlDType::Q5K => Some(4),
        GgmlDType::Q6K => Some(2),
        GgmlDType::F16 | GgmlDType::F32 => Some(1),
        GgmlDType::Q8_1 | GgmlDType::Q8K | GgmlDType::BF16 => None,
    }
}

/// Block size and byte size per block for `GgmlDType`.
fn ggml_block_info(dtype: GgmlDType) -> (usize, usize) {
    match dtype {
        GgmlDType::F32 => (1, 4),
        GgmlDType::F16 => (1, 2),
        GgmlDType::BF16 => (1, 2),
        GgmlDType::Q4_0 => (32, 18),
        GgmlDType::Q4_1 => (32, 20),
        GgmlDType::Q5_0 => (32, 22),
        GgmlDType::Q5_1 => (32, 24),
        GgmlDType::Q8_0 => (32, 34),
        GgmlDType::Q8_1 => (32, 36),
        GgmlDType::Q2K => (256, 84),
        GgmlDType::Q3K => (256, 110),
        GgmlDType::Q4K => (256, 144),
        GgmlDType::Q5K => (256, 176),
        GgmlDType::Q6K => (256, 210),
        GgmlDType::Q8K => (256, 292),
    }
}

/// Indexed multi-expert quantized GEMV (`kernel_mul_mv_id_*`):
/// executes all `batch * topk` routed experts in one Metal dispatch over a
/// contiguous 3D expert weight buffer `[n_experts, n, k]` with per-expert
/// stride `expert_stride_bytes`.
///
/// `src1` has shape `[batch, x_dim1, k]` (`f32`) where `x_dim1 == 1` shares
/// one input vector across all `topk` routed experts (reading `x` once per
/// token into L2/SLC) and `x_dim1 == topk` supplies a per-route input row.
/// `ids` has shape `[batch, topk]` (`u32`, contiguous or row-strided by
/// `ids_stride_bytes`).  Writes `[batch, topk, n]` (`f32`) into `dst`.
#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_mv_id(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    (n_experts, n, k): (usize, usize, usize),
    (batch, x_dim1, topk): (usize, usize, usize),
    src0: &Buffer,
    src1: &Buffer,
    src1_offset: usize,
    ids: &Buffer,
    ids_offset: usize,
    ids_stride_bytes: usize,
    dst: &Buffer,
    dst_offset: usize,
) -> Result<(), MetalKernelError> {
    let (block_size, type_size) = ggml_block_info(dtype);
    let row_stride_bytes = (k / block_size) * type_size;
    let expert_stride_bytes = n * row_stride_bytes;
    call_quantized_matmul_mv_id_zc(
        device,
        ep,
        kernels,
        dtype,
        (n_experts, n, k),
        (batch, x_dim1, topk),
        src0,
        0,
        expert_stride_bytes,
        src1,
        src1_offset,
        ids,
        ids_offset,
        ids_stride_bytes,
        dst,
        dst_offset,
    )
}

/// Offset- and stride-aware variant of [`call_quantized_matmul_mv_id`] for
/// zero-copy mmap-backed Metal expert stacks.
#[allow(clippy::too_many_arguments)]
pub fn call_quantized_matmul_mv_id_zc(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    dtype: GgmlDType,
    (n_experts, n, k): (usize, usize, usize),
    (batch, x_dim1, topk): (usize, usize, usize),
    src0: &Buffer,
    src0_offset: usize,
    expert_stride_bytes: usize,
    src1: &Buffer,
    src1_offset: usize,
    ids: &Buffer,
    ids_offset: usize,
    ids_stride_bytes: usize,
    dst: &Buffer,
    dst_offset: usize,
) -> Result<(), MetalKernelError> {
    if n_experts == 0 || n == 0 || k == 0 || batch == 0 || topk == 0 {
        return Err(MetalKernelError::InvalidInput(format!(
            "mul_mv_id requires non-empty dims: experts={n_experts} n={n} k={k} batch={batch} topk={topk}"
        )));
    }
    if x_dim1 != 1 && x_dim1 != topk {
        return Err(MetalKernelError::InvalidInput(format!(
            "mul_mv_id requires x_dim1 == 1 or topk ({topk}), got {x_dim1}"
        )));
    }
    let (block_size, type_size) = ggml_block_info(dtype);
    if !k.is_multiple_of(block_size) {
        return Err(MetalKernelError::InvalidInput(format!(
            "mul_mv_id k={k} is not a multiple of block_size={block_size} for {dtype:?}"
        )));
    }
    let (nth0, nth1, align, name) = match dtype {
        GgmlDType::Q4_0 => (8usize, 8usize, 8usize, "kernel_mul_mv_id_q4_0_f32"),
        GgmlDType::Q4_1 => (8, 8, 8, "kernel_mul_mv_id_q4_1_f32"),
        GgmlDType::Q5_0 => (8, 8, 8, "kernel_mul_mv_id_q5_0_f32"),
        GgmlDType::Q5_1 => (8, 8, 8, "kernel_mul_mv_id_q5_1_f32"),
        GgmlDType::Q8_0 => (8, 8, 8, "kernel_mul_mv_id_q8_0_f32"),
        // `kernel_mul_mv_q2_K_f32_impl` computes `(r0 * N_SIMDGROUP + sgitg) * N_DST`
        // with N_SIMDGROUP=2, N_DST=4 -> 8 rows per threadgroup.
        GgmlDType::Q2K => (2, 32, 8, "kernel_mul_mv_id_q2_K_f32"),
        GgmlDType::Q3K => (2, 32, 4, "kernel_mul_mv_id_q3_K_f32"),
        GgmlDType::Q4K => (4, 8, 4, "kernel_mul_mv_id_q4_K_f32"),
        GgmlDType::Q5K => (2, 32, 4, "kernel_mul_mv_id_q5_K_f32"),
        GgmlDType::Q6K => (2, 32, 2, "kernel_mul_mv_id_q6_K_f32"),
        GgmlDType::F16 => (32, 1, 1, "kernel_mul_mv_id_f16_f32"),
        GgmlDType::F32 => (32, 1, 1, "kernel_mul_mv_id_f32_f32"),
        GgmlDType::Q8_1 => return Err(MetalKernelError::UnsupportedDTypeForOp("Q8_1", "mul_mv_id")),
        GgmlDType::Q8K => return Err(MetalKernelError::UnsupportedDTypeForOp("Q8K", "mul_mv_id")),
        GgmlDType::BF16 => return Err(MetalKernelError::UnsupportedDTypeForOp("BF16", "mul_mv_id")),
    };
    if !n.is_multiple_of(align) {
        return Err(MetalKernelError::InvalidInput(format!(
            "mul_mv_id n={n} is not a multiple of rows_per_tg={align} for {dtype:?}"
        )));
    }
    if matches!(dtype, GgmlDType::F16 | GgmlDType::F32) && k >= 128 && !k.is_multiple_of(4) {
        return Err(MetalKernelError::InvalidInput(format!(
            "mul_mv_id {dtype:?} with k={k} >= 128 requires k divisible by 4 for vec4 loads"
        )));
    }

    let row_stride_bytes = (k / block_size) * type_size;
    let min_expert_bytes = n * row_stride_bytes;
    if expert_stride_bytes < min_expert_bytes {
        return Err(MetalKernelError::InvalidInput(format!(
            "mul_mv_id expert_stride_bytes={expert_stride_bytes} < n * row_stride_bytes ({min_expert_bytes})"
        )));
    }

    let nei0 = topk as i64;
    let nei1 = batch as i64;
    let nbi1 = ids_stride_bytes as u64;
    let ne00 = k as i64;
    let ne01 = n as i64;
    let ne02 = n_experts as i64;
    let nb00 = type_size as u64;
    let nb01 = row_stride_bytes as u64;
    let nb02 = expert_stride_bytes as u64;
    let ne10 = k as i64;
    let ne11 = x_dim1 as i64;
    let ne12 = batch as i64;
    let ne13 = 1i64;
    let nb10 = core::mem::size_of::<f32>() as u64;
    let nb11 = (k * core::mem::size_of::<f32>()) as u64;
    let nb12 = (x_dim1 * k * core::mem::size_of::<f32>()) as u64;
    let ne0 = n as i64;
    let ne1 = topk as i64;
    let nb1 = (n * core::mem::size_of::<f32>()) as u64;

    let thread_groups_count = MTLSize {
        width: divide(n, align),
        height: 1,
        depth: batch * topk,
    };
    let threads_per_threadgroup = MTLSize {
        width: nth0,
        height: nth1,
        depth: 1,
    };

    let pipeline = kernels.load_pipeline(device, Source::Quantized, name)?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "qmm_mv_id {name} E={n_experts} B={batch} K_top={topk} X1={x_dim1} N={n} K={k}"
    );

    set_params!(
        encoder,
        (
            (src0, src0_offset),
            (src1, src1_offset),
            Output::with_offset(dst, dst_offset),
            (ids, ids_offset),
            nei0,
            nei1,
            nbi1,
            ne00,
            ne01,
            ne02,
            nb00,
            nb01,
            nb02,
            ne10,
            ne11,
            ne12,
            ne13,
            nb10,
            nb11,
            nb12,
            ne0,
            ne1,
            nb1
        )
    );
    // `kernel_mul_mv_id` declares `threadgroup int8_t * shared_values [[threadgroup(0)]]`.
    // Bind a minimal 16-byte aligned allocation to satisfy Metal API validation.
    encoder.set_threadgroup_memory_length(0, 16);
    encoder.dispatch_thread_groups(thread_groups_count, threads_per_threadgroup);
    Ok(())
}

fn divide(m: usize, b: usize) -> usize {
    m.div_ceil(b)
}
