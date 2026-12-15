#include "cuda_utils.cuh"

// Fused elementwise/reduction kernels for the qwen4exp hyper-connection
// mixers (see src/quantized_qwen/qwen4exp.rs).  Each one reproduces the
// arithmetic, in the same order and precision, of the candle op sequence it
// replaces on CUDA (the unary/binary kernels use the same expf/sqrtf and the
// reductions follow fast_sum's block-strided sum and binary tree), so the
// results are bit-identical to the unfused path.

// Grouped RMS norm with a per-group weight:
//   y[r, j] = (x[r, j] / sqrt(mean_j(x[r, :]^2) + eps)) * w[(r % hc) * n + j]
// `x`, `y`: [rows, n] contiguous; `w`: [hc, n].  One block per row,
// blockDim.x = next_power_of_two(min(1024, n)) as candle's fast_sum uses.
extern "C" __global__ void qwen4hc_rms_w(
    const float *x, const float *w, float *y, size_t n, size_t hc, float eps) {
    __shared__ float shr[1024];
    const size_t row = blockIdx.x;
    const size_t tid = threadIdx.x;
    const float *xr = x + row * n;
    const float *wr = w + (row % hc) * n;
    float *yr = y + row * n;
    float acc = 0.f;
    for (size_t j = tid; j < n; j += blockDim.x)
        acc = __fadd_rn(acc, __fmul_rn(xr[j], xr[j]));
    shr[tid] = acc;
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s)
            shr[tid] += shr[tid + s];
    }
    // Every thread reads the total: wait for the last level's write.
    __syncthreads();
    // mean_keepdim: sum * (1 / n) as a single f32 affine multiply, then + eps.
    // __fmul_rn/__fadd_rn keep the compiler from contracting the pair into one fma.
    const float mean = __fmul_rn(shr[0], (float)(1.0 / (double)n));
    const float rms = sqrtf(__fadd_rn(mean, eps));
    for (size_t j = tid; j < n; j += blockDim.x)
        yr[j] = (xr[j] / rms) * wr[j];
}

// Mean over the `hc` streams of `xn * sigmoid(gate)`:
//   out[t, j] = (sum_h xn[t, h, j] * sigmoid(gate[t, h, j])) * (1 / hc)
// `x`, `gate`: [t, hc, n]; `out`: [t, n].  The sum order follows fast_sum on
// [b, t, hc, n] over dim 2: the `hc` terms in a binary tree padded to
// next_power_of_two(min(1024, hc)) slots.  One block per output (t, j),
// blockDim.x = next_power_of_two(min(1024, hc)).
extern "C" __global__ void qwen4hc_gate_mean(
    const float *x, const float *gate, float *out, size_t hc, size_t n) {
    __shared__ float shr[1024];
    const size_t tid = threadIdx.x;
    const size_t dst = blockIdx.x; // t * n + j ordering: flat over [t, n]
    const size_t ti = dst / n;
    const size_t j = dst % n;
    float acc = 0.f;
    for (size_t h = tid; h < hc; h += blockDim.x) {
        const size_t at = (ti * hc + h) * n + j;
        // candle's sigmoid_fwd: recipg(1 + expg(-x)) = 1.0 / (1 + expf(-x)) in double.
        const float sig = (float)(1.0 / (double)(1.0f + expf(-gate[at])));
        acc = __fadd_rn(acc, __fmul_rn(x[at], sig));
    }
    shr[tid] = acc;
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s)
            shr[tid] += shr[tid + s];
    }
    if (tid == 0)
        out[dst] = shr[0] * (float)(1.0 / (double)hc);
}

// Hyper-connection scatter:
//   y[t, h, j] = res[t, h, j] + out[t, j] * (2 * sigmoid(inject[t, h]))
// `res`, `y`: [t, hc, n]; `out`: [t, n]; `inject`: [t, hc] (already scaled by
// 1/hc by the caller when it comes from the merged down|inject projection).
extern "C" __global__ void qwen4hc_combine(
    const float *res, const float *out, const float *inject, float *y,
    size_t t, size_t hc, size_t n) {
    const size_t total = t * hc * n;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        const size_t j = i % n;
        const size_t h = (i / n) % hc;
        const size_t ti = i / (hc * n);
        const float sig = (float)(1.0 / (double)(1.0f + expf(-inject[ti * hc + h])));
        const float w = sig * 2.0f;
        y[i] = __fadd_rn(res[i], __fmul_rn(out[ti * n + j], w));
    }
}

// `y[t, j] = silu(both[t, j] * (1 / hc))` for `j < low_rank`, where `both` is
// `[t, cols]` (low_rank + hc columns).  The high columns (the raw inject
// logits) are scaled by the caller, in `qwen4hc_combine_split`.
extern "C" __global__ void qwen4hc_silu_scale(
    const float *both, float *lo, size_t t, size_t cols, size_t low_rank, float inv_hc) {
    const size_t total = t * low_rank;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        const size_t j = i % low_rank;
        const size_t ti = i / low_rank;
        const float g = both[ti * cols + j] * inv_hc;
        lo[i] = g / (1.0f + expf(-g));
    }
}

// The inject logits from the merged `down|inject` projection:
// `out[ti, h] = both[ti, low_rank + h] * inv_hc` for `both: [t, cols]`.
extern "C" __global__ void qwen4hc_inject(
    const float *both, float *out, size_t t, size_t cols, size_t low_rank, size_t hc, float inv_hc) {
    const size_t total = t * hc;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        const size_t ti = i / hc;
        const size_t h = i % hc;
        out[i] = both[ti * cols + low_rank + h] * inv_hc;
    }
}
