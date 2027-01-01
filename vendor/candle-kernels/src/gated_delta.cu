#include <cuda_runtime.h>

static __device__ float delta_madd(float x, float y, float z, bool fused) {
    return fused ? fmaf(x, y, z) : __fadd_rn(__fmul_rn(x, y), z);
}

// Each thread owns one column of S. Adjacent threads access adjacent
// elements; the two dot products follow the host kernels' key-row order.
extern "C" __global__ void gated_delta_f32(
    const float *q, const float *k, const float *v, const float *decays,
    const float *beta, const float *prev, float *next, float *out,
    size_t tokens, size_t nk, size_t nv, size_t dk, size_t dv,
    size_t v_stride, size_t fused_cols, unsigned tiled, float scale) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= nv * dv) return;
    const size_t h = col / dv;
    const size_t kh = tiled ? h % nk : h / (nv / nk);
    const size_t base = h * dk * dv + col % dv;
    const bool fused = col % dv < fused_cols;
    for (size_t t = 0; t < tokens; ++t) {
        const size_t key = (t * nk + kh) * dk;
        const size_t gate = t * nv + h;
        const float decay = decays[gate];
        float dot = 0.f;
        for (size_t i = 0; i < dk; ++i) {
            const float s = __fmul_rn(prev[base + i * dv], decay);
            dot = delta_madd(s, k[key + i], dot, fused);
        }
        const float u = beta[gate] * (v[t * v_stride + col] - dot);
        float y = 0.f;
        for (size_t i = 0; i < dk; ++i) {
            const size_t idx = base + i * dv;
            const float s = delta_madd(k[key + i], u, __fmul_rn(prev[idx], decay), fused);
            next[idx] = s;
            y = delta_madd(s, __fmul_rn(q[key + i], scale), y, fused);
        }
        out[t * nv * dv + col] = y;
        prev = next;
    }
}

// Out-of-place variant computing `exp(g)` on-device in FP64 rounded to FP32
// (matching `gated_delta_inplace_f32` and host `f32::exp`) so callers avoid
// a blocking DtoH + HtoD sync per layer.
extern "C" __global__ void gated_delta_raw_g_f32(
    const float *q, const float *k, const float *v, const float *g,
    const float *beta, const float *prev, float *next, float *out,
    size_t tokens, size_t nk, size_t nv, size_t dk, size_t dv,
    size_t v_stride, size_t fused_cols, unsigned tiled, float scale) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= nv * dv) return;
    const size_t h = col / dv;
    const size_t kh = tiled ? h % nk : h / (nv / nk);
    const size_t base = h * dk * dv + col % dv;
    const bool fused = col % dv < fused_cols;
    for (size_t t = 0; t < tokens; ++t) {
        const size_t key = (t * nk + kh) * dk;
        const size_t gate = t * nv + h;
        const float decay = (float)exp((double)g[gate]);
        float dot = 0.f;
        for (size_t i = 0; i < dk; ++i) {
            const float s = __fmul_rn(prev[base + i * dv], decay);
            dot = delta_madd(s, k[key + i], dot, fused);
        }
        const float u = beta[gate] * (v[t * v_stride + col] - dot);
        float y = 0.f;
        for (size_t i = 0; i < dk; ++i) {
            const size_t idx = base + i * dv;
            const float s = delta_madd(k[key + i], u, __fmul_rn(prev[idx], decay), fused);
            next[idx] = s;
            y = delta_madd(s, __fmul_rn(q[key + i], scale), y, fused);
        }
        out[t * nv * dv + col] = y;
        prev = next;
    }
}

// In-place variant with on-device decay `exp(g)` (evaluated in FP64 then
// rounded to FP32 to match host `f32::exp` without a DtoH/HtoD sync) for
// CUDA Graph capture/replay when the session uniquely owns `state`.
extern "C" __global__ void gated_delta_inplace_f32(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    const float * __restrict__ g,
    const float * __restrict__ beta,
    float * __restrict__ state,
    float * __restrict__ out,
    size_t tokens, size_t nk, size_t nv, size_t dk, size_t dv,
    size_t v_stride, size_t fused_cols, unsigned tiled, float scale) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= nv * dv) return;
    const size_t h = col / dv;
    const size_t kh = tiled ? h % nk : h / (nv / nk);
    const size_t base = h * dk * dv + col % dv;
    const bool fused = col % dv < fused_cols;
    for (size_t t = 0; t < tokens; ++t) {
        const size_t key = (t * nk + kh) * dk;
        const size_t gate = t * nv + h;
        // On-device FP64-rounded exp keeps graph capture free of host syncs (<=0.5 ULP of exact exp; verified exact greedy SHA256 on Qwen4-35B-A3B).
        const float decay = (float)exp((double)g[gate]);
        float dot = 0.f;
        for (size_t i = 0; i < dk; ++i) {
            const float s = __fmul_rn(state[base + i * dv], decay);
            dot = delta_madd(s, k[key + i], dot, fused);
        }
        const float u = beta[gate] * (v[t * v_stride + col] - dot);
        float y = 0.f;
        for (size_t i = 0; i < dk; ++i) {
            const size_t idx = base + i * dv;
            const float s = delta_madd(k[key + i], u, __fmul_rn(state[idx], decay), fused);
            state[idx] = s;
            y = delta_madd(s, __fmul_rn(q[key + i], scale), y, fused);
        }
        out[t * nv * dv + col] = y;
    }
}

// Kimi Delta Attention (KDA) recurrence with per-channel decay `g` `[tokens, h, d]`
// and per-head write gate `beta` `[tokens, h]`. Reads `prev` `[h, d, d]` and writes
// `next` `[h, d, d]` (out-of-place so cloned snapshots/forks never alias mutable state).
// One block handles one head: `q`, `k`, and FP32 `expf(g)` are loaded once per
// token into shared memory (`3 * d * sizeof(float)` bytes), eliminating redundant
// transcendentals across the `d` state columns.
extern "C" __global__ void kda_recurrent_f32(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    const float * __restrict__ g,
    const float * __restrict__ beta,
    const float * __restrict__ prev,
    float * __restrict__ next,
    float * __restrict__ out,
    size_t tokens,
    size_t h,
    size_t d) {
    const size_t hh = size_t(blockIdx.x);
    if (hh >= h) return;
    extern __shared__ float smem[];
    float *s_q = smem;
    float *s_k = smem + d;
    float *s_decay = smem + 2 * d;
    const size_t head_base = hh * d * d;
    const float *state_in = prev;
    for (size_t t = 0; t < tokens; ++t) {
        const size_t hd_off = (t * h + hh) * d;
        for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
            s_q[i] = q[hd_off + i];
            s_k[i] = k[hd_off + i];
            s_decay[i] = expf(g[hd_off + i]);
        }
        __syncthreads();
        const float b = beta[t * h + hh];
        for (size_t c = threadIdx.x; c < d; c += blockDim.x) {
            const size_t base = head_base + c;
            float dot = 0.0f;
            for (size_t i = 0; i < d; ++i) {
                const float s = __fmul_rn(state_in[base + i * d], s_decay[i]);
                next[base + i * d] = s;
                dot = __fadd_rn(dot, __fmul_rn(s_k[i], s));
            }
            const float err = __fsub_rn(v[hd_off + c], dot);
            float y = 0.0f;
            for (size_t i = 0; i < d; ++i) {
                const float bk = __fmul_rn(b, s_k[i]);
                float s = next[base + i * d];
                if (bk != 0.0f) {
                    s = __fadd_rn(s, __fmul_rn(bk, err));
                    next[base + i * d] = s;
                }
                y = __fadd_rn(y, __fmul_rn(s_q[i], s));
            }
            out[hd_off + c] = y;
        }
        state_in = next;
        __syncthreads();
    }
}
