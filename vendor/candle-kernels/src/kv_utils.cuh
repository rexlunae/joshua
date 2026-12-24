#pragma once

#include "cuda_fp16.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Shared float/__half KV-cache element conversion and vectorized load helpers
// used by both decode (mlp_ops.cu) and prefill (flash_attn.cu) CUDA kernels.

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
