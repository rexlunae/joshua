#include "cuda_utils.cuh"
#include <math.h>

// Fused MoE routing weights for CUDA (see src/moe/route_cuda.rs and
// `crate::moe::routing_weights`): gathers `scores[t, idx[t, s]]` for the k
// selected experts, optionally renormalises each token's row to sum to one
// (min-clamped at F16 epsilon) and applies the routing scale.  Replaces a
// gather (whose device-pointer acquisition syncs the stream), a reduction, a
// clamp and a divide/multiply with one launch, reproducing their arithmetic:
// the sum follows fast_sum's block-strided order with blockDim.x =
// next_power_of_two(min(1024, k)); the clamp is fmaxf then fminf and the row
// is divided and scaled with separate rounded operations.
// The score for expert id `e` of `tok`; an id at or past `n_expert` reads as
// 0 (candle's gather writes 0 for an out-of-range id rather than reading past
// the scores).
static __device__ __forceinline__ float routed_score(
    const float *scores, size_t tok, unsigned int e, size_t n_expert) {
    return e < n_expert ? scores[tok * n_expert + e] : 0.f;
}

extern "C" __global__ void routing_weights_f32(
    const float *scores, const unsigned int *idx, float *out,
    size_t n_expert, size_t k, unsigned norm, float scale) {
    __shared__ float shr[1024];
    const size_t tok = blockIdx.x;
    const size_t tid = threadIdx.x;
    const size_t base = tok * k;
    if (!norm) {
        for (size_t s = tid; s < k; s += blockDim.x) {
            const float v = routed_score(scores, tok, idx[base + s], n_expert);
            out[base + s] = __fmul_rn(v, scale);
        }
        return;
    }
    float w = 0.f;
    for (size_t s = tid; s < k; s += blockDim.x)
        w += routed_score(scores, tok, idx[base + s], n_expert);
    shr[tid] = w;
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s)
            shr[tid] += shr[tid + s];
    }
    __syncthreads();
    const float denom = fminf(fmaxf(shr[0], 6.103515625e-05f), INFINITY);
    for (size_t s = tid; s < k; s += blockDim.x) {
        const float v = routed_score(scores, tok, idx[base + s], n_expert);
        out[base + s] = __fmul_rn(v / denom, scale);
    }
}
