#pragma once

#include "cuda_fp16.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Shared float/__half/Q8 KV-cache element conversion, encoding, and vectorized
// load helpers used by both decode (mlp_ops.cu) and prefill (flash_attn.cu)
// CUDA kernels.

template <typename T>
__device__ __forceinline__ float kv_to_f32(T x);

template <>
__device__ __forceinline__ float kv_to_f32<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ float kv_to_f32<__half>(__half x) {
    return __half2float(x);
}

template <typename T>
__device__ __forceinline__ T f32_to_kv(float x);

template <>
__device__ __forceinline__ float f32_to_kv<float>(float x) {
    return x;
}

template <>
__device__ __forceinline__ __half f32_to_kv<__half>(float x) {
    // Clamp to the finite F16 range while preserving NaN, matching CPU `encode_f16`.
    if (x > 65504.0f) {
        x = 65504.0f;
    } else if (x < -65504.0f) {
        x = -65504.0f;
    }
    return __float2half_rn(x);
}

template <typename T>
__device__ __forceinline__ size_t kv_vec4_align_mask();

template <>
__device__ __forceinline__ size_t kv_vec4_align_mask<float>() {
    return 15u;
}

template <>
__device__ __forceinline__ size_t kv_vec4_align_mask<__half>() {
    return 7u;
}

template <typename T>
__device__ __forceinline__ float4 kv_load4(const T *row, size_t d4);

template <>
__device__ __forceinline__ float4 kv_load4<float>(const float *row, size_t d4) {
    return ((const float4 *)row)[d4];
}

template <>
__device__ __forceinline__ float4 kv_load4<__half>(const __half *row, size_t d4) {
    const uint2 raw = ((const uint2 *)row)[d4];
    __half2 h0, h1;
    memcpy(&h0, &raw.x, sizeof(h0));
    memcpy(&h1, &raw.y, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// Q8 KV cache helpers (signed int8 bit patterns stored in U8 bytes, plus one
// F32 scale per block of 32 values, or 1 scale per row when d % 32 != 0).

__device__ __forceinline__ uint8_t f32_to_q8_code(float x, float inv) {
    float q = roundf(x * inv);
    if (q > 127.0f) {
        return (uint8_t)(int8_t)127;
    } else if (q < -127.0f) {
        return (uint8_t)(int8_t)-127;
    } else if (!(q == q)) {
        // Match Rust saturating `NaN as i8 == 0` (covers NaN inputs and Inf * 0.0).
        return 0u;
    }
    return (uint8_t)(int8_t)(int)q;
}

__device__ __forceinline__ void kv_encode_q8_block(
    const float * __restrict__ src_blk,
    uint8_t * __restrict__ dst_codes,
    float * __restrict__ dst_scale,
    size_t block_len,
    int lane) {
    if (block_len == 32u) {
        const float x = src_blk[lane];
        float amax = fmaxf(0.0f, fabsf(x));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        if (lane == 0) {
            *dst_scale = d;
        }
        dst_codes[lane] = f32_to_q8_code(x, inv);
        return;
    }
    float amax = 0.0f;
    for (size_t j = (size_t)lane; j < block_len; j += 32u) {
        amax = fmaxf(amax, fabsf(src_blk[j]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    if (lane == 0) {
        *dst_scale = d;
    }
    for (size_t j = (size_t)lane; j < block_len; j += 32u) {
        dst_codes[j] = f32_to_q8_code(src_blk[j], inv);
    }
}

// Requires `d % 32 == 0` and 4-byte aligned `row_codes`.
__device__ __forceinline__ float4 kv_load4_q8(
    const uint8_t * __restrict__ row_codes,
    const float * __restrict__ row_scales,
    size_t d4) {
    const uint32_t packed = reinterpret_cast<const uint32_t *>(row_codes)[d4];
    const float s = row_scales[d4 >> 3];
    const int8_t c0 = (int8_t)(packed & 0xffu);
    const int8_t c1 = (int8_t)((packed >> 8) & 0xffu);
    const int8_t c2 = (int8_t)((packed >> 16) & 0xffu);
    const int8_t c3 = (int8_t)((packed >> 24) & 0xffu);
    return make_float4((float)c0 * s, (float)c1 * s, (float)c2 * s, (float)c3 * s);
}

__device__ __forceinline__ float kv_load1_q8(
    const uint8_t * __restrict__ row_codes,
    const float * __restrict__ row_scales,
    size_t d,
    size_t nb) {
    const size_t bi = (nb == 1u) ? 0u : (d >> 5);
    return (float)((int8_t)row_codes[d]) * row_scales[bi];
}
