#include "cuda_utils.cuh"
#include <math.h>
#include <stdint.h>

// Vectorized 1D dense SwiGLU: out[i] = silu(gate[i]) * up[i].
//
// Precision matches Candle's CUDA `silu_fwd` (`unary.cu: x / (1 + expf(-x))`)
// and `mlp_ops.cu:silu_mul_f32` bitwise, using fast FP32 `expf` with explicit
// IEEE-rounded ops (`__fadd_rn`, `__fdiv_rn`, `__fmul_rn`). Note that
// `routed_silu_mul_f32` in `quantized.cu` uses `(float)exp((double)(-g))`
// instead because cached MoE experts on GPU mix with host CPU misses running
// glibc `f32::exp`; the dense MLP stays entirely on CUDA so FP32 `expf` gives
// both exact Candle parity and full consumer-GPU throughput.
static __device__ __forceinline__ float swiglu_val(float g, float u) {
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
}

extern "C" __global__ void swiglu_f32(
    const float * __restrict__ gate,
    const float * __restrict__ up,
    float * __restrict__ out,
    size_t n) {
    const bool aligned =
        (((uintptr_t)gate | (uintptr_t)up | (uintptr_t)out) & 15u) == 0u;
    if (aligned) {
        const size_t n4 = n >> 2;
        const float4 * __restrict__ g4 = reinterpret_cast<const float4 *>(gate);
        const float4 * __restrict__ u4 = reinterpret_cast<const float4 *>(up);
        float4 * __restrict__ o4 = reinterpret_cast<float4 *>(out);
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4;
             i += (size_t)blockDim.x * gridDim.x) {
            const float4 g = g4[i];
            const float4 u = u4[i];
            float4 r;
            r.x = swiglu_val(g.x, u.x);
            r.y = swiglu_val(g.y, u.y);
            r.z = swiglu_val(g.z, u.z);
            r.w = swiglu_val(g.w, u.w);
            o4[i] = r;
        }
        const size_t tail = n4 << 2;
        for (size_t i = tail + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
             i += (size_t)blockDim.x * gridDim.x) {
            out[i] = swiglu_val(gate[i], up[i]);
        }
        return;
    }
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)blockDim.x * gridDim.x) {
        out[i] = swiglu_val(gate[i], up[i]);
    }
}
