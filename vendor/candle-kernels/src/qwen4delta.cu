#include "cuda_utils.cuh"

// Fused kernels for the qwen4exp Gated DeltaNet layer's small-op chains
// (see src/quantized_qwen/delta_cuda.rs).  Each reproduces the arithmetic of
// the candle op sequence it replaces, in the same precision and order, so the
// results are bit-identical to the unfused path.

// Gates: y is the `ssm_beta_alpha` projection `[rows, 2 * nv]` (beta columns
// then alpha columns).
//   beta[r, h] = sigmoid(y[r, h])                      (candle's sigmoid_fwd)
//   g[r, h]    = softplus(y[r, nv + h] + dt_bias[h]) * a[h]
// with softplus(x) = max(x, 0) + log(exp(-|x|) + 1) as in `moe::softplus`.
extern "C" __global__ void qwen4delta_gates(
    const float *y, const float *dt_bias, const float *a, float *beta, float *g,
    size_t rows, size_t nv) {
    const size_t total = rows * nv;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        const size_t r = i / nv;
        const size_t h = i % nv;
        const float b = y[r * 2 * nv + h];
        const float al = y[r * 2 * nv + nv + h];
        beta[i] = (float)(1.0 / (double)(1.0f + expf(-b)));
        const float x = __fadd_rn(al, dt_bias[h]);
        const float e = expf(__fmul_rn(-1.0f, fabsf(x)));
        const float sp = __fadd_rn(fmaxf(x, 0.0f), logf(__fadd_rn(e, 1.0f)));
        g[i] = __fmul_rn(sp, a[h]);
    }
}

// Causal depthwise conv over qkv `[t, dim]` continuing from `state`
// `[dim, k - 1]`, followed by SiLU: out[i, c] = silu(sum_j inp[c, i + j] * w[c, j])
// where inp[c, x] = state[c, x] for x < k - 1 and qkv[x - (k - 1), c] after.
// Each tap is a separate rounded multiply and add (as the candle ops are).
extern "C" __global__ void qwen4delta_conv(
    const float *qkv, const float *w, const float *state, float *out,
    size_t t, size_t dim, size_t k) {
    const size_t total = t * dim;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        const size_t ti = i / dim;
        const size_t c = i % dim;
        float acc = 0.f;
        for (size_t j = 0; j < k; ++j) {
            const size_t x = ti + j;
            const float v = x < k - 1 ? state[c * (k - 1) + x] : qkv[(x - (k - 1)) * dim + c];
            const float m = __fmul_rn(v, w[c * k + j]);
            acc = j == 0 ? m : __fadd_rn(acc, m);
        }
        out[i] = acc / (1.0f + expf(-acc));
    }
}

// The next conv state (a new buffer, so snapshots of the old one stay intact):
// next_state[c, j] = inp[c, t + j] for j < k - 1.
extern "C" __global__ void qwen4delta_conv_state(
    const float *qkv, const float *state, float *next_state, size_t t, size_t dim, size_t k) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    for (size_t j = 0; j < k - 1; ++j) {
        const size_t x = t + j;
        const float v = x < k - 1 ? state[c * (k - 1) + x] : qkv[(x - (k - 1)) * dim + c];
        next_state[c * (k - 1) + j] = v;
    }
}

// Single-token (t == 1) depthwise causal conv + SiLU with in-place state shift,
// for CUDA Graph capture/replay when the session uniquely owns `state`.
extern "C" __global__ void qwen4delta_conv_inplace_t1(
    const float * __restrict__ qkv,
    const float * __restrict__ w,
    float * __restrict__ state,
    float * __restrict__ out,
    size_t dim,
    size_t k) {
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const size_t k1 = k - 1;
    float *st = state + c * k1;
    const float *wc = w + c * k;
    float acc = 0.f;
    for (size_t j = 0; j < k1; ++j) {
        const float m = __fmul_rn(st[j], wc[j]);
        acc = j == 0 ? m : __fadd_rn(acc, m);
    }
    const float qv = qkv[c];
    const float m = __fmul_rn(qv, wc[k1]);
    acc = k1 == 0 ? m : __fadd_rn(acc, m);
    out[c] = acc / (1.0f + expf(-acc));
    for (size_t j = 0; j + 1 < k1; ++j) {
        st[j] = st[j + 1];
    }
    if (k1 > 0) {
        st[k1 - 1] = qv;
    }
}

// L2 norm over the last dim of `nk` heads `dk` wide, read from a slice of a
// wider row (`x` is `[t, row_stride]`, the heads start at `offset`):
//   out[row, j] = x[row, j] / sqrt(sum_j x[row, j]^2 + eps)
// The sum follows fast_sum's block-strided order with blockDim.x =
// next_power_of_two(min(1024, dk)); the division is the candle broadcast_div.
extern "C" __global__ void qwen4delta_l2(
    const float *x, float *out, size_t nk, size_t dk, size_t row_stride, size_t offset, float eps) {
    __shared__ float shr[1024];
    const size_t row = blockIdx.x;
    const size_t tid = threadIdx.x;
    const size_t ti = row / nk;
    const float *xr = x + ti * row_stride + offset + (row % nk) * dk;
    float acc = 0.f;
    for (size_t j = tid; j < dk; j += blockDim.x) {
        const float v = xr[j];
        acc = __fadd_rn(acc, __fmul_rn(v, v));
    }
    shr[tid] = acc;
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s)
            shr[tid] += shr[tid + s];
    }
    __syncthreads();
    const float rms = sqrtf(__fadd_rn(shr[0], eps));
    float *yr = out + row * dk;
    for (size_t j = tid; j < dk; j += blockDim.x)
        yr[j] = xr[j] / rms;
}

// Gated RMS norm over each head of `o` (`[rows, ncols]`):
//   r = rsqrtf(mean_j(o[row, j]^2) + eps)
//   y[row, j] = ((r * o[row, j]) * alpha[j]) * gate(z[row, j])
// with gate = sigmoid (candle sigmoid_fwd) or silu (candle silu_fwd), fused
// with the multiply so the delta layer's norm, gate and product are one
// launch.  The sum order, the warp shuffle reduction, the division, `rsqrtf`
// and the rounded multiplies reproduce candle's REDUCE `rmsnorm` kernel and
// the sigmoid/silu/mul kernels it is followed by.  One block per row,
// blockDim.x = 32 when ncols < 1024 else 1024 (candle's block_size).
extern "C" __global__ void qwen4delta_norm_gate(
    const float *o, const float *alpha, const float *z, float *y,
    int ncols, float eps, unsigned silu_gate) {
    __shared__ float s_sum[32];
    const size_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int block_size = blockDim.x;
    const float *x = o + row * (size_t)ncols;
    float *dst = y + row * (size_t)ncols;
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        tmp += __shfl_xor_sync(0xffffffffu, tmp, mask, 32);
    if (block_size > 32) {
        const int warp_id = tid / 32;
        const int lane_id = tid % 32;
        if (lane_id == 0)
            s_sum[warp_id] = tmp;
        __syncthreads();
        tmp = s_sum[lane_id];
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            tmp += __shfl_xor_sync(0xffffffffu, tmp, mask, 32);
    }
    const float mean = tmp / (float)ncols;
    const float scale = rsqrtf(mean + eps);
    const float *zg = z + row * (size_t)ncols;
    for (int col = tid; col < ncols; col += block_size) {
        const float a = alpha[col];
        const float v = (scale * x[col]) * a;
        const float zv = zg[col];
        const float g = silu_gate ? (zv / (1.0f + expf(-zv)))
                                  : (float)(1.0 / (double)(1.0f + expf(-zv)));
        dst[col] = __fmul_rn(v, g);
    }
}
