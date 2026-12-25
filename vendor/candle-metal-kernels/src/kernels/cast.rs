use crate::utils::{BufferOffset, EncoderProvider};
use crate::{
    debug_group, set_params, Buffer, ComputeCommandEncoder, Device, Kernels, MetalKernelError,
    Output, Source,
};
use crate::{get_tile_size, linear_split};

#[allow(clippy::too_many_arguments)]
pub fn call_cast_contiguous(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    dtype_size: usize,
    length: usize,
    input: BufferOffset,
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Cast, kernel_name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(encoder, "cast {kernel_name} elems={length}");

    set_params!(encoder, (length, &input, Output::new(output)));

    let tile_size = get_tile_size(dtype_size);
    let tiles = length.div_ceil(tile_size);
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, tiles);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn call_cast_strided(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    kernel_name: &'static str,
    shape: &[usize],
    input: BufferOffset,
    input_strides: &[usize],
    output: &Buffer,
) -> Result<(), MetalKernelError> {
    let pipeline = kernels.load_pipeline(device, Source::Cast, kernel_name)?;

    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);

    let length: usize = shape.iter().product();
    debug_group!(encoder, "cast_strided {kernel_name} elems={length}");

    set_params!(
        encoder,
        (
            length,
            shape.len(),
            shape,
            input_strides,
            &input,
            Output::new(output)
        )
    );

    let (thread_group_count, thread_group_size) = linear_split(&pipeline, length);

    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}

/// Fused F32 -> F16 KV cache append into `[heads, dst_cap, d]` at
/// `dst_row..dst_row + src_seq`, clamping finite/infinite overflows to `±65504`
/// while preserving NaN.
#[allow(clippy::too_many_arguments)]
pub fn call_kv_append_f16(
    device: &Device,
    ep: impl EncoderProvider,
    kernels: &Kernels,
    heads: usize,
    src_seq: usize,
    dst_cap: usize,
    dst_row: usize,
    d: usize,
    src: BufferOffset,
    dst: BufferOffset,
) -> Result<(), MetalKernelError> {
    let total = heads * src_seq * d;
    if total == 0 {
        return Ok(());
    }
    let pipeline = kernels.load_pipeline(device, Source::Cast, "kv_append_f16")?;
    let encoder = ep.encoder();
    let encoder: &ComputeCommandEncoder = encoder.as_ref();
    encoder.set_compute_pipeline_state(&pipeline);
    debug_group!(
        encoder,
        "kv_append_f16 heads={heads} src_seq={src_seq} dst_cap={dst_cap} dst_row={dst_row} d={d}"
    );
    set_params!(
        encoder,
        (
            heads,
            src_seq,
            dst_cap,
            dst_row,
            d,
            &src,
            Output::with_offset(dst.buffer, dst.offset_in_bytes)
        )
    );
    let (thread_group_count, thread_group_size) = linear_split(&pipeline, total);
    encoder.dispatch_thread_groups(thread_group_count, thread_group_size);
    Ok(())
}
