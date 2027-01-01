#include "cuda_utils.cuh"
#include "kv_utils.cuh"
#include <math.h>

// Elementwise fusions for the dense SwiGLU MLP / shared expert on CUDA (see
// src/moe/mlp_cuda.rs).  Each reproduces the candle unary/binary kernels it
// replaces: silu_fwd(x) = x / (1 + expf(-x)), sigmoid_fwd(x) = 1 / (1 + expf(-x))
// and a separately rounded multiply.

// out[i] = silu(gate[i]) * up[i]
extern "C" __global__ void silu_mul_f32(
    const float *gate, const float *up, float *out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)blockDim.x * gridDim.x) {
        const float g = gate[i];
        out[i] = __fmul_rn(g / (1.0f + expf(-g)), up[i]);
    }
}

// y[i] = x[i] * sigmoid(logit[i / n])   (one logit per row of n)
extern "C" __global__ void mul_sigmoid_f32(
    const float *x, const float *logit, float *y, size_t n, size_t rows) {
    const size_t total = rows * n;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t)blockDim.x * gridDim.x) {
        const float s = (float)(1.0 / (double)(1.0f + expf(-logit[i / n])));
        y[i] = __fmul_rn(x[i], s);
    }
}

template <typename T>
static __device__ __forceinline__ void kv_append_impl(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    T * __restrict__ k_dst,
    T * __restrict__ v_dst,
    size_t n_kv,
    size_t cap,
    size_t dst_row,
    size_t dk,
    size_t dv) {
    const size_t dmax = dk > dv ? dk : dv;
    const size_t total = n_kv * dmax;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        const size_t h = idx / dmax;
        const size_t d = idx % dmax;
        if (d < dk) {
            k_dst[(h * cap + dst_row) * dk + d] = f32_to_kv<T>(k_src[h * dk + d]);
        }
        if (d < dv) {
            v_dst[(h * cap + dst_row) * dv + d] = f32_to_kv<T>(v_src[h * dv + d]);
        }
    }
}

// Append one single-token KV row (`b == 1, seq == 1`) across all `n_kv` heads
// in a single launch, replacing `2 * n_kv` separate memcpy_dtod calls.
extern "C" __global__ void kv_append_f32(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    float * __restrict__ k_dst,
    float * __restrict__ v_dst,
    size_t n_kv,
    size_t cap,
    size_t dst_row,
    size_t dk,
    size_t dv) {
    kv_append_impl<float>(k_src, v_src, k_dst, v_dst, n_kv, cap, dst_row, dk, dv);
}

// Device-position-indirect variant for CUDA Graph capture/replay.
extern "C" __global__ void kv_append_pos_f32(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    float * __restrict__ k_dst,
    float * __restrict__ v_dst,
    size_t n_kv,
    size_t cap,
    const unsigned int * __restrict__ pos_ptr,
    size_t dk,
    size_t dv) {
    kv_append_impl<float>(k_src, v_src, k_dst, v_dst, n_kv, cap, (size_t)(*pos_ptr), dk, dv);
}

// FP16 variants (convert F32 -> F16 in registers with ±65504 clamping).
extern "C" __global__ void kv_append_f16(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    __half * __restrict__ k_dst,
    __half * __restrict__ v_dst,
    size_t n_kv,
    size_t cap,
    size_t dst_row,
    size_t dk,
    size_t dv) {
    kv_append_impl<__half>(k_src, v_src, k_dst, v_dst, n_kv, cap, dst_row, dk, dv);
}

extern "C" __global__ void kv_append_pos_f16(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    __half * __restrict__ k_dst,
    __half * __restrict__ v_dst,
    size_t n_kv,
    size_t cap,
    const unsigned int * __restrict__ pos_ptr,
    size_t dk,
    size_t dv) {
    kv_append_impl<__half>(k_src, v_src, k_dst, v_dst, n_kv, cap, (size_t)(*pos_ptr), dk, dv);
}

// Bulk prefill append for FP16 KV caches: converts `[heads, src_seq, d]` F32
// rows directly into `[heads, dst_cap, d]` F16 at `dst_row` with ±65504 clamping.
extern "C" __global__ void kv_append_bulk_f16(
    const float * __restrict__ src,
    __half * __restrict__ dst,
    size_t heads,
    size_t src_seq,
    size_t dst_cap,
    size_t dst_row,
    size_t d) {
    const size_t total = heads * src_seq * d;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        const size_t j = idx % d;
        const size_t row = idx / d;
        const size_t t = row % src_seq;
        const size_t h = row / src_seq;
        dst[(h * dst_cap + dst_row + t) * d + j] = f32_to_kv<__half>(src[idx]);
    }
}

static __device__ __forceinline__ void kv_append_q8_impl(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    uint8_t * __restrict__ k_codes,
    float * __restrict__ k_scales,
    uint8_t * __restrict__ v_codes,
    float * __restrict__ v_scales,
    size_t n_kv,
    size_t cap,
    size_t dst_row,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb) {
    const int tid = (int)threadIdx.x;
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const int warps_per_blk = (int)blockDim.x >> 5;
    const size_t nb_sum = k_nb + v_nb;
    const size_t total_blocks = n_kv * nb_sum;
    const size_t stride = (size_t)gridDim.x * (size_t)warps_per_blk;
    const size_t k_blk_len = dk / k_nb;
    const size_t v_blk_len = dv / v_nb;

    for (size_t w = (size_t)blockIdx.x * (size_t)warps_per_blk + (size_t)warp_in_blk;
         w < total_blocks;
         w += stride) {
        const size_t h = w / nb_sum;
        const size_t bi = w % nb_sum;
        if (bi < k_nb) {
            const size_t src_off = h * dk + bi * k_blk_len;
            const size_t dst_row_idx = h * cap + dst_row;
            kv_encode_q8_block(
                k_src + src_off,
                k_codes + dst_row_idx * dk + bi * k_blk_len,
                k_scales + dst_row_idx * k_nb + bi,
                k_blk_len,
                lane);
        } else {
            const size_t vb = bi - k_nb;
            const size_t src_off = h * dv + vb * v_blk_len;
            const size_t dst_row_idx = h * cap + dst_row;
            kv_encode_q8_block(
                v_src + src_off,
                v_codes + dst_row_idx * dv + vb * v_blk_len,
                v_scales + dst_row_idx * v_nb + vb,
                v_blk_len,
                lane);
        }
    }
}

// Single-row Q8 KV append (one warp per scale block across K and V).
extern "C" __global__ void kv_append_q8(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    uint8_t * __restrict__ k_codes,
    float * __restrict__ k_scales,
    uint8_t * __restrict__ v_codes,
    float * __restrict__ v_scales,
    size_t n_kv,
    size_t cap,
    size_t dst_row,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb) {
    kv_append_q8_impl(
        k_src, v_src, k_codes, k_scales, v_codes, v_scales,
        n_kv, cap, dst_row, dk, dv, k_nb, v_nb);
}

// Device-position-indirect variant for CUDA Graph capture/replay.
extern "C" __global__ void kv_append_pos_q8(
    const float * __restrict__ k_src,
    const float * __restrict__ v_src,
    uint8_t * __restrict__ k_codes,
    float * __restrict__ k_scales,
    uint8_t * __restrict__ v_codes,
    float * __restrict__ v_scales,
    size_t n_kv,
    size_t cap,
    const unsigned int * __restrict__ pos_ptr,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb) {
    kv_append_q8_impl(
        k_src, v_src, k_codes, k_scales, v_codes, v_scales,
        n_kv, cap, (size_t)(*pos_ptr), dk, dv, k_nb, v_nb);
}

// Bulk prefill append for Q8 KV caches: encodes `[heads, src_seq, d]` F32 rows
// directly into `[heads, dst_cap, d]` U8 codes + `[heads, dst_cap, nb]` F32 scales.
extern "C" __global__ void kv_append_bulk_q8(
    const float * __restrict__ src,
    uint8_t * __restrict__ dst_codes,
    float * __restrict__ dst_scales,
    size_t heads,
    size_t src_seq,
    size_t dst_cap,
    size_t dst_row,
    size_t d,
    size_t nb) {
    const int tid = (int)threadIdx.x;
    const int warp_in_blk = tid >> 5;
    const int lane = tid & 31;
    const int warps_per_blk = (int)blockDim.x >> 5;
    const size_t blk_len = d / nb;
    const size_t total_blocks = heads * src_seq * nb;
    const size_t stride = (size_t)gridDim.x * (size_t)warps_per_blk;

    for (size_t w = (size_t)blockIdx.x * (size_t)warps_per_blk + (size_t)warp_in_blk;
         w < total_blocks;
         w += stride) {
        const size_t bi = w % nb;
        const size_t row = w / nb;
        const size_t t = row % src_seq;
        const size_t h = row / src_seq;
        const size_t dst_row_idx = h * dst_cap + dst_row + t;
        kv_encode_q8_block(
            src + row * d + bi * blk_len,
            dst_codes + dst_row_idx * d + bi * blk_len,
            dst_scales + dst_row_idx * nb + bi,
            blk_len,
            lane);
    }
}

// Dequantize `[heads, cap, seq_total, d]` Q8 KV cache rows to contiguous
// `[heads, seq_total, d]` F32 on device for `cached_attention_gemm` fallback.
extern "C" __global__ void kv_dequant_q8_f32(
    const uint8_t * __restrict__ codes,
    const float * __restrict__ scales,
    float * __restrict__ out,
    size_t heads,
    size_t cap,
    size_t seq_total,
    size_t d,
    size_t nb) {
    const size_t total = heads * seq_total * d;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        const size_t j = idx % d;
        const size_t row = idx / d;
        const size_t t = row % seq_total;
        const size_t h = row / seq_total;
        const size_t src_row = h * cap + t;
        const size_t bi = (nb == 1u) ? 0u : (j >> 5);
        out[idx] = (float)((int8_t)codes[src_row * d + j]) * scales[src_row * nb + bi];
    }
}

// Device-position-indirect single-token RoPE (`[1, n_head, 1, hd]`) rotating
// the leading `n_rot` dims and passing `n_rot..hd` through untouched.
extern "C" __global__ void rope_single_pos_f32(
    const float * __restrict__ x,
    const float * __restrict__ cos_table,
    const float * __restrict__ sin_table,
    const unsigned int * __restrict__ pos_ptr,
    float * __restrict__ out,
    size_t n_head,
    size_t hd,
    size_t n_rot,
    int interleaved) {
    const size_t pos = (size_t)(*pos_ptr);
    const size_t half = n_rot >> 1;
    const float *c = cos_table + pos * half;
    const float *s = sin_table + pos * half;
    const size_t total = n_head * hd;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        const size_t h = idx / hd;
        const size_t d = idx % hd;
        const float *xr = x + h * hd;
        if (d >= n_rot) {
            out[idx] = xr[d];
        } else if (interleaved) {
            const size_t j = d >> 1;
            const float cv = c[j];
            const float sv = s[j];
            const float x0 = xr[j * 2];
            const float x1 = xr[j * 2 + 1];
            out[idx] = ((d & 1) == 0) ? (x0 * cv - x1 * sv) : (x0 * sv + x1 * cv);
        } else if (d < half) {
            out[idx] = xr[d] * c[d] - xr[d + half] * s[d];
        } else {
            const size_t j = d - half;
            out[idx] = xr[j] * s[j] + xr[d] * c[j];
        }
    }
}

static __device__ __forceinline__ void gqa_decode_reduce_head_epilogue(
    const float *smem_m_head,
    const float *smem_l_head,
    const float *smem_v,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t bh,
    size_t split,
    size_t n_splits,
    size_t dv,
    int tid) {
    float m_all = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (smem_l_head[w] > 0.0f) {
            m_all = fmaxf(m_all, smem_m_head[w]);
        }
    }
    float l_all = 0.0f;
    float scale_w[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (smem_l_head[w] > 0.0f) {
            scale_w[w] = __expf(smem_m_head[w] - m_all);
            l_all += smem_l_head[w] * scale_w[w];
        } else {
            scale_w[w] = 0.0f;
        }
    }

    if (n_splits == 1) {
        float *out_row = out + bh * dv;
        for (size_t d = (size_t)tid; d < dv; d += 128) {
            float val = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (scale_w[w] > 0.0f) {
                    val = fmaf(smem_v[(size_t)w * dv + d], scale_w[w], val);
                }
            }
            out_row[d] = (l_all > 0.0f) ? (val / l_all) : 0.0f;
        }
    } else {
        const size_t slot = bh * n_splits + split;
        if (tid == 0) {
            partial_ml[slot * 2 + 0] = m_all;
            partial_ml[slot * 2 + 1] = l_all;
        }
        float *pv_row = partial_v + slot * dv;
        for (size_t d = (size_t)tid; d < dv; d += 128) {
            float val = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (scale_w[w] > 0.0f) {
                    val = fmaf(smem_v[(size_t)w * dv + d], scale_w[w], val);
                }
            }
            pv_row[d] = val;
        }
    }
}

template <typename T, int G_TILE = 1, int MAX_D = 256>
static __device__ __forceinline__ void gqa_decode_split_impl(
    const float * __restrict__ q,
    const T * __restrict__ k_cache,
    const T * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    static_assert(G_TILE >= 1 && G_TILE <= 8, "G_TILE must be in 1..=8");
    static_assert(MAX_D == 128 || MAX_D == 256, "MAX_D must be 128 or 256");

    constexpr int DV_CHUNKS = MAX_D / 128;    // 1 (MAX_D=128) or 2 (MAX_D=256)
    constexpr int SCALAR_CHUNKS = MAX_D / 32; // 4 (MAX_D=128) or 8 (MAX_D=256)

    const size_t split = blockIdx.y;
    const size_t bi = blockIdx.z;
    if (split >= n_splits) return;

    const size_t rep = n_head / n_kv;
    size_t kv_h;
    size_t h_base;
    int g_count;
    if constexpr (G_TILE == 1) {
        const size_t h = blockIdx.x;
        if (h >= n_head) return;
        kv_h = h / rep;
        h_base = h;
        g_count = 1;
    } else {
        const size_t g_tiles = (rep + (size_t)G_TILE - 1u) / (size_t)G_TILE;
        kv_h = (size_t)blockIdx.x / g_tiles;
        if (kv_h >= n_kv) return;
        const size_t g_tile = (size_t)blockIdx.x % g_tiles;
        const size_t g_start = g_tile * (size_t)G_TILE;
        h_base = kv_h * rep + g_start;
        const size_t rem = rep - g_start;
        g_count = (rem < (size_t)G_TILE) ? (int)rem : G_TILE;
    }

    const size_t bh_base = bi * n_head + h_base;
    const size_t b_kv_h = bi * n_kv + kv_h;
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    const size_t chunk = (seq_total + n_splits - 1) / n_splits;
    const size_t t_start = split * chunk;
    const size_t t_end = (t_start + chunk < seq_total) ? (t_start + chunk) : seq_total;

    __shared__ __align__(16) float q_sh[G_TILE * MAX_D];
    __shared__ float smem_m[G_TILE][4];
    __shared__ float smem_l[G_TILE][4];
    __shared__ __align__(16) float smem_v[4 * MAX_D];

    const size_t q_stride = (G_TILE == 1) ? 0u : ((dk + 3u) & ~3u);
    if constexpr (G_TILE == 1) {
        const float *q_row = q + bh_base * dk;
        for (size_t d = (size_t)tid; d < dk; d += 128) {
            q_sh[d] = q_row[d];
        }
    } else {
        for (int g = 0; g < g_count; ++g) {
            const float *q_row = q + (bh_base + (size_t)g) * dk;
            float *q_dst = q_sh + (size_t)g * q_stride;
            for (size_t d = (size_t)tid; d < dk; d += 128) {
                q_dst[d] = q_row[d];
            }
        }
    }
    __syncthreads();

    float m[G_TILE];
    float l[G_TILE];
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
    }

    const T *k_base = k_cache + (b_kv_h * cap) * dk;
    const T *v_base = v_cache + (b_kv_h * cap) * dv;
    const bool vec4 = ((dk & 3) == 0)
        && ((dv & 3) == 0)
        && ((((uintptr_t)k_base | (uintptr_t)v_base) & kv_vec4_align_mask<T>()) == 0u);

    if (vec4) {
        const size_t dk4 = dk >> 2;
        const size_t dv4 = dv >> 2;
        float4 acc4[G_TILE][DV_CHUNKS];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            #pragma unroll
            for (int j = 0; j < DV_CHUNKS; ++j) {
                acc4[g][j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        for (size_t t = t_start + (size_t)warp; t < t_end; t += 4) {
            const T *k_row = k_base + t * dk;
            float dot[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                dot[g] = 0.0f;
            }
            if constexpr (MAX_D == 128) {
                if ((size_t)lane < dk4) {
                    const float4 kv = kv_load4<T>(k_row, (size_t)lane);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (G_TILE == 1 || g < g_count) {
                            const float4 qv = ((const float4 *)(q_sh + (size_t)g * q_stride))[lane];
                            dot[g] = fmaf(qv.x, kv.x, dot[g]);
                            dot[g] = fmaf(qv.y, kv.y, dot[g]);
                            dot[g] = fmaf(qv.z, kv.z, dot[g]);
                            dot[g] = fmaf(qv.w, kv.w, dot[g]);
                        }
                    }
                }
            } else {
                for (size_t d4 = (size_t)lane; d4 < dk4; d4 += 32) {
                    const float4 kv = kv_load4<T>(k_row, d4);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (G_TILE == 1 || g < g_count) {
                            const float4 qv = (G_TILE == 1)
                                ? ((const float4 *)q_sh)[d4]
                                : ((const float4 *)(q_sh + (size_t)g * q_stride))[d4];
                            dot[g] = fmaf(qv.x, kv.x, dot[g]);
                            dot[g] = fmaf(qv.y, kv.y, dot[g]);
                            dot[g] = fmaf(qv.z, kv.z, dot[g]);
                            dot[g] = fmaf(qv.w, kv.w, dot[g]);
                        }
                    }
                }
            }

            float alpha[G_TILE];
            float p[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (G_TILE == 1 || g < g_count) {
                    float dg = dot[g];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dg += __shfl_down_sync(0xffffffffu, dg, off);
                    }
                    const float s = __shfl_sync(0xffffffffu, dg, 0) * scale;
                    const float m_new = fmaxf(m[g], s);
                    const float ag = (m[g] == -INFINITY) ? 0.0f : __expf(m[g] - m_new);
                    const float pg = __expf(s - m_new);
                    l[g] = l[g] * ag + pg;
                    m[g] = m_new;
                    alpha[g] = ag;
                    p[g] = pg;
                }
            }

            const T *v_row = v_base + t * dv;
            #pragma unroll
            for (int j = 0; j < DV_CHUNKS; ++j) {
                const size_t d4 = (size_t)lane + (size_t)j * 32;
                if (d4 < dv4) {
                    const float4 vv = kv_load4<T>(v_row, d4);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (G_TILE == 1 || g < g_count) {
                            const float ag = alpha[g];
                            const float pg = p[g];
                            acc4[g][j].x = fmaf(pg, vv.x, acc4[g][j].x * ag);
                            acc4[g][j].y = fmaf(pg, vv.y, acc4[g][j].y * ag);
                            acc4[g][j].z = fmaf(pg, vv.z, acc4[g][j].z * ag);
                            acc4[g][j].w = fmaf(pg, vv.w, acc4[g][j].w * ag);
                        }
                    }
                }
            }
        }

        if constexpr (G_TILE == 1) {
            float4 *smem_v4 = (float4 *)(smem_v + (size_t)warp * dv);
            #pragma unroll
            for (int j = 0; j < DV_CHUNKS; ++j) {
                const size_t d4 = (size_t)lane + (size_t)j * 32;
                if (d4 < dv4) {
                    smem_v4[d4] = acc4[0][j];
                }
            }
        } else {
            if (lane == 0) {
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    smem_m[g][warp] = m[g];
                    smem_l[g][warp] = l[g];
                }
            }
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g < g_count) {
                    float4 *smem_v4 = (float4 *)(smem_v + (size_t)warp * dv);
                    #pragma unroll
                    for (int j = 0; j < DV_CHUNKS; ++j) {
                        const size_t d4 = (size_t)lane + (size_t)j * 32;
                        if (d4 < dv4) {
                            smem_v4[d4] = acc4[g][j];
                        }
                    }
                    __syncthreads();
                    gqa_decode_reduce_head_epilogue(
                        smem_m[g], smem_l[g], smem_v, out, partial_ml, partial_v,
                        bh_base + (size_t)g, split, n_splits, dv, tid);
                    if (g + 1 < g_count) {
                        __syncthreads();
                    }
                }
            }
        }
    } else {
        float acc[G_TILE][SCALAR_CHUNKS];
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            #pragma unroll
            for (int j = 0; j < SCALAR_CHUNKS; ++j) {
                acc[g][j] = 0.0f;
            }
        }

        for (size_t t = t_start + (size_t)warp; t < t_end; t += 4) {
            const T *k_row = k_base + t * dk;
            float dot[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                dot[g] = 0.0f;
            }
            for (size_t d = (size_t)lane; d < dk; d += 32) {
                const float kv = kv_to_f32<T>(k_row[d]);
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    if (G_TILE == 1 || g < g_count) {
                        const float qv = (G_TILE == 1)
                            ? q_sh[d]
                            : q_sh[(size_t)g * q_stride + d];
                        dot[g] = fmaf(qv, kv, dot[g]);
                    }
                }
            }

            float alpha[G_TILE];
            float p[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (G_TILE == 1 || g < g_count) {
                    float dg = dot[g];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dg += __shfl_down_sync(0xffffffffu, dg, off);
                    }
                    const float s = __shfl_sync(0xffffffffu, dg, 0) * scale;
                    const float m_new = fmaxf(m[g], s);
                    const float ag = (m[g] == -INFINITY) ? 0.0f : __expf(m[g] - m_new);
                    const float pg = __expf(s - m_new);
                    l[g] = l[g] * ag + pg;
                    m[g] = m_new;
                    alpha[g] = ag;
                    p[g] = pg;
                }
            }

            const T *v_row = v_base + t * dv;
            #pragma unroll
            for (int j = 0; j < SCALAR_CHUNKS; ++j) {
                const size_t d = (size_t)lane + (size_t)j * 32;
                if (d < dv) {
                    const float vv = kv_to_f32<T>(v_row[d]);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        if (G_TILE == 1 || g < g_count) {
                            acc[g][j] = fmaf(p[g], vv, acc[g][j] * alpha[g]);
                        }
                    }
                }
            }
        }

        if constexpr (G_TILE == 1) {
            #pragma unroll
            for (int j = 0; j < SCALAR_CHUNKS; ++j) {
                const size_t d = (size_t)lane + (size_t)j * 32;
                if (d < dv) {
                    smem_v[(size_t)warp * dv + d] = acc[0][j];
                }
            }
        } else {
            if (lane == 0) {
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    smem_m[g][warp] = m[g];
                    smem_l[g][warp] = l[g];
                }
            }
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                if (g < g_count) {
                    #pragma unroll
                    for (int j = 0; j < SCALAR_CHUNKS; ++j) {
                        const size_t d = (size_t)lane + (size_t)j * 32;
                        if (d < dv) {
                            smem_v[(size_t)warp * dv + d] = acc[g][j];
                        }
                    }
                    __syncthreads();
                    gqa_decode_reduce_head_epilogue(
                        smem_m[g], smem_l[g], smem_v, out, partial_ml, partial_v,
                        bh_base + (size_t)g, split, n_splits, dv, tid);
                    if (g + 1 < g_count) {
                        __syncthreads();
                    }
                }
            }
        }
    }

    if constexpr (G_TILE == 1) {
        if (lane == 0) {
            smem_m[0][warp] = m[0];
            smem_l[0][warp] = l[0];
        }
        __syncthreads();
        gqa_decode_reduce_head_epilogue(
            smem_m[0], smem_l[0], smem_v, out, partial_ml, partial_v,
            bh_base, split, n_splits, dv, tid);
    }
}

// Single-token (`seq_len == 1, mask == None`, batch `b = gridDim.z`)
// FlashDecoding split-K GQA decode attention over `[b, n_kv, cap, dk/dv]` KV caches.
extern "C" __global__ void gqa_decode_split_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 1, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

// Device-position-indirect variant for CUDA Graph capture/replay.
extern "C" __global__ void gqa_decode_split_pos_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 1, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

// Grouped-GQA CTA-tiled variants: each CTA processes up to G_TILE query heads
// sharing one KV head so each K/V row is loaded once per tile instead of `rep` times.
extern "C" __global__ void gqa_decode_split_g4_d128_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 4, 128>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_g4_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 4, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_g8_d128_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 8, 128>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_g8_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 8, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

// Device-position-indirect grouped-GQA CTA-tiled F32 variants for CUDA Graph capture/replay.
extern "C" __global__ void gqa_decode_split_pos_g4_d128_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 4, 128>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_pos_g4_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 4, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_pos_g8_d128_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 8, 128>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_pos_g8_f32(
    const float * __restrict__ q,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<float, 8, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

// FP16 KV cache variants (outputs and split partials remain F32).
extern "C" __global__ void gqa_decode_split_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 1, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_pos_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 1, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_g4_d128_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 4, 128>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_g4_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 4, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_g8_d128_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 8, 128>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_g8_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 8, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, n_splits, scale);
}

// Device-position-indirect grouped-GQA CTA-tiled F16 variants for CUDA Graph capture/replay.
extern "C" __global__ void gqa_decode_split_pos_g4_d128_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 4, 128>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_pos_g4_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 4, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_pos_g8_d128_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 8, 128>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_pos_g8_f16(
    const float * __restrict__ q,
    const __half * __restrict__ k_cache,
    const __half * __restrict__ v_cache,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t n_splits,
    float scale) {
    gqa_decode_split_impl<__half, 8, 256>(
        q, k_cache, v_cache, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, n_splits, scale);
}

static __device__ __forceinline__ void gqa_decode_split_q8_impl(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_codes,
    const float * __restrict__ k_scales,
    const uint8_t * __restrict__ v_codes,
    const float * __restrict__ v_scales,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb,
    size_t n_splits,
    float scale) {
    const size_t h = blockIdx.x;
    const size_t split = blockIdx.y;
    if (h >= n_head || split >= n_splits) return;
    const size_t kv_h = h / (n_head / n_kv);
    const int tid = threadIdx.x;
    const int warp = tid / 32;
    const int lane = tid % 32;

    const size_t chunk = (seq_total + n_splits - 1) / n_splits;
    const size_t t_start = split * chunk;
    const size_t t_end = (t_start + chunk < seq_total) ? (t_start + chunk) : seq_total;

    __shared__ __align__(16) float q_sh[256];
    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ __align__(16) float smem_v[4 * 256];

    const float *q_row = q + h * dk;
    for (size_t d = (size_t)tid; d < dk; d += 128) {
        q_sh[d] = q_row[d];
    }
    __syncthreads();

    float m = -INFINITY;
    float l = 0.0f;
    const uint8_t *k_base = k_codes + (kv_h * cap) * dk;
    const float *ks_base = k_scales + (kv_h * cap) * k_nb;
    const uint8_t *v_base = v_codes + (kv_h * cap) * dv;
    const float *vs_base = v_scales + (kv_h * cap) * v_nb;
    const bool vec4 = ((dk & 31u) == 0u)
        && ((dv & 31u) == 0u)
        && (k_nb == (dk >> 5))
        && (v_nb == (dv >> 5))
        && ((((uintptr_t)k_base | (uintptr_t)v_base) & 3u) == 0u);

    if (vec4) {
        const size_t dk4 = dk >> 2;
        const size_t dv4 = dv >> 2;
        const float4 *q4 = (const float4 *)q_sh;
        float4 acc4[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc4[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        for (size_t t = t_start + (size_t)warp; t < t_end; t += 4) {
            const uint8_t *k_row = k_base + t * dk;
            const float *ks_row = ks_base + t * k_nb;
            float dot = 0.0f;
            for (size_t d4 = (size_t)lane; d4 < dk4; d4 += 32) {
                const float4 qv = q4[d4];
                const float4 kv = kv_load4_q8(k_row, ks_row, d4);
                dot = fmaf(qv.x, kv.x, dot);
                dot = fmaf(qv.y, kv.y, dot);
                dot = fmaf(qv.z, kv.z, dot);
                dot = fmaf(qv.w, kv.w, dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            const float s = __shfl_sync(0xffffffffu, dot, 0) * scale;
            const float m_new = fmaxf(m, s);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            const float p = __expf(s - m_new);
            l = l * alpha + p;
            m = m_new;

            const uint8_t *v_row = v_base + t * dv;
            const float *vs_row = vs_base + t * v_nb;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const size_t d4 = (size_t)lane + (size_t)j * 32;
                if (d4 < dv4) {
                    const float4 vv = kv_load4_q8(v_row, vs_row, d4);
                    acc4[j].x = fmaf(p, vv.x, acc4[j].x * alpha);
                    acc4[j].y = fmaf(p, vv.y, acc4[j].y * alpha);
                    acc4[j].z = fmaf(p, vv.z, acc4[j].z * alpha);
                    acc4[j].w = fmaf(p, vv.w, acc4[j].w * alpha);
                }
            }
        }

        float4 *smem_v4 = (float4 *)(smem_v + (size_t)warp * dv);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const size_t d4 = (size_t)lane + (size_t)j * 32;
            if (d4 < dv4) {
                smem_v4[d4] = acc4[j];
            }
        }
    } else {
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = 0.0f;
        }

        for (size_t t = t_start + (size_t)warp; t < t_end; t += 4) {
            const uint8_t *k_row = k_base + t * dk;
            const float *ks_row = ks_base + t * k_nb;
            float dot = 0.0f;
            for (size_t d = (size_t)lane; d < dk; d += 32) {
                dot = fmaf(q_sh[d], kv_load1_q8(k_row, ks_row, d, k_nb), dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_down_sync(0xffffffffu, dot, off);
            }
            const float s = __shfl_sync(0xffffffffu, dot, 0) * scale;
            const float m_new = fmaxf(m, s);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            const float p = __expf(s - m_new);
            l = l * alpha + p;
            m = m_new;

            const uint8_t *v_row = v_base + t * dv;
            const float *vs_row = vs_base + t * v_nb;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const size_t d = (size_t)lane + (size_t)j * 32;
                if (d < dv) {
                    acc[j] = fmaf(p, kv_load1_q8(v_row, vs_row, d, v_nb), acc[j] * alpha);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const size_t d = (size_t)lane + (size_t)j * 32;
            if (d < dv) {
                smem_v[(size_t)warp * dv + d] = acc[j];
            }
        }
    }

    if (lane == 0) {
        smem_m[warp] = m;
        smem_l[warp] = l;
    }
    __syncthreads();

    float m_all = -INFINITY;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (smem_l[w] > 0.0f) {
            m_all = fmaxf(m_all, smem_m[w]);
        }
    }
    float l_all = 0.0f;
    float scale_w[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (smem_l[w] > 0.0f) {
            scale_w[w] = __expf(smem_m[w] - m_all);
            l_all += smem_l[w] * scale_w[w];
        } else {
            scale_w[w] = 0.0f;
        }
    }

    if (n_splits == 1) {
        float *out_row = out + h * dv;
        for (size_t d = (size_t)tid; d < dv; d += 128) {
            float val = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (scale_w[w] > 0.0f) {
                    val = fmaf(smem_v[(size_t)w * dv + d], scale_w[w], val);
                }
            }
            out_row[d] = (l_all > 0.0f) ? (val / l_all) : 0.0f;
        }
    } else {
        const size_t slot = h * n_splits + split;
        if (tid == 0) {
            partial_ml[slot * 2 + 0] = m_all;
            partial_ml[slot * 2 + 1] = l_all;
        }
        float *pv_row = partial_v + slot * dv;
        for (size_t d = (size_t)tid; d < dv; d += 128) {
            float val = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (scale_w[w] > 0.0f) {
                    val = fmaf(smem_v[(size_t)w * dv + d], scale_w[w], val);
                }
            }
            pv_row[d] = val;
        }
    }
}

// Q8 KV cache variants (outputs and split partials remain F32).
extern "C" __global__ void gqa_decode_split_q8(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_codes,
    const float * __restrict__ k_scales,
    const uint8_t * __restrict__ v_codes,
    const float * __restrict__ v_scales,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    size_t seq_total,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb,
    size_t n_splits,
    float scale) {
    gqa_decode_split_q8_impl(
        q, k_codes, k_scales, v_codes, v_scales, out, partial_ml, partial_v,
        n_head, n_kv, seq_total, cap, dk, dv, k_nb, v_nb, n_splits, scale);
}

extern "C" __global__ void gqa_decode_split_pos_q8(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_codes,
    const float * __restrict__ k_scales,
    const uint8_t * __restrict__ v_codes,
    const float * __restrict__ v_scales,
    float * __restrict__ out,
    float * __restrict__ partial_ml,
    float * __restrict__ partial_v,
    size_t n_head,
    size_t n_kv,
    const unsigned int * __restrict__ pos_ptr,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb,
    size_t n_splits,
    float scale) {
    gqa_decode_split_q8_impl(
        q, k_codes, k_scales, v_codes, v_scales, out, partial_ml, partial_v,
        n_head, n_kv, (size_t)(*pos_ptr) + 1, cap, dk, dv, k_nb, v_nb, n_splits, scale);
}

extern "C" __global__ void gqa_decode_reduce_f32(
    const float * __restrict__ partial_ml,
    const float * __restrict__ partial_v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_splits,
    size_t dv) {
    const size_t h = blockIdx.x;
    if (h >= n_head) return;
    const size_t bh = (size_t)blockIdx.z * n_head + h;
    const float *ml_base = partial_ml + bh * n_splits * 2;
    const float *pv_base = partial_v + bh * n_splits * dv;
    float *out_row = out + bh * dv;

    float m_all = -INFINITY;
    for (size_t s = 0; s < n_splits; ++s) {
        if (ml_base[s * 2 + 1] > 0.0f) {
            m_all = fmaxf(m_all, ml_base[s * 2 + 0]);
        }
    }
    for (size_t d = (size_t)threadIdx.x; d < dv; d += blockDim.x) {
        float l_all = 0.0f;
        float val = 0.0f;
        for (size_t s = 0; s < n_splits; ++s) {
            const float ls = ml_base[s * 2 + 1];
            if (ls > 0.0f) {
                const float sw = __expf(ml_base[s * 2 + 0] - m_all);
                l_all += ls * sw;
                val = fmaf(pv_base[s * dv + d], sw, val);
            }
        }
        out_row[d] = (l_all > 0.0f) ? (val / l_all) : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Fused residual add + RMSNorm (dense pre-norm decode and prefill)
// ---------------------------------------------------------------------------
//
// Computes, for each row in `0..rows`:
//   out_sum[col]  = x[col] + h[col]
//   out_norm[col] = rsqrtf(mean(out_sum^2) + eps) * out_sum[col] * alpha[col]
//
// Replaces two separate launches (`add` + `rmsnorm`) and one DRAM round-trip
// of the residual tensor.  One block (256 threads, 8 warps) processes one row.
extern "C" __global__ void residual_add_rms_norm_f32(
    const float * __restrict__ x,
    const float * __restrict__ h,
    const float * __restrict__ alpha,
    float * __restrict__ out_sum,
    float * __restrict__ out_norm,
    size_t rows,
    size_t ncols,
    float eps) {
    const size_t row = blockIdx.x;
    if (row >= rows) return;

    constexpr int BLOCK = 256;
    constexpr int NUM_WARPS = BLOCK / 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float *xr = x + row * ncols;
    const float *hr = h + row * ncols;
    float *sr = out_sum + row * ncols;
    float *nr = out_norm + row * ncols;

    const bool vec4 = ((ncols & 3u) == 0u)
        && ((((uintptr_t)xr | (uintptr_t)hr | (uintptr_t)alpha
              | (uintptr_t)sr | (uintptr_t)nr) & 15u) == 0u);

    float tmp = 0.0f;
    if (vec4) {
        const size_t ncols4 = ncols >> 2;
        const float4 *x4 = (const float4 *)xr;
        const float4 *h4 = (const float4 *)hr;
        float4 *s4 = (float4 *)sr;
        for (size_t c4 = (size_t)tid; c4 < ncols4; c4 += BLOCK) {
            const float4 xv = x4[c4];
            const float4 hv = h4[c4];
            const float4 sv = make_float4(xv.x + hv.x, xv.y + hv.y, xv.z + hv.z, xv.w + hv.w);
            s4[c4] = sv;
            tmp = fmaf(sv.x, sv.x, tmp);
            tmp = fmaf(sv.y, sv.y, tmp);
            tmp = fmaf(sv.z, sv.z, tmp);
            tmp = fmaf(sv.w, sv.w, tmp);
        }
    } else {
        for (size_t col = (size_t)tid; col < ncols; col += BLOCK) {
            const float s = xr[col] + hr[col];
            sr[col] = s;
            tmp = fmaf(s, s, tmp);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        tmp += __shfl_xor_sync(0xffffffffu, tmp, off);
    }
    __shared__ float s_sum[NUM_WARPS];
    if (lane == 0) {
        s_sum[warp] = tmp;
    }
    __syncthreads();
    if (warp == 0) {
        float wsum = (lane < NUM_WARPS) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = NUM_WARPS / 2; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
        }
        if (lane == 0) {
            s_sum[0] = rsqrtf(wsum / (float)ncols + eps);
        }
    }
    __syncthreads();
    const float scale = s_sum[0];

    if (vec4) {
        const size_t ncols4 = ncols >> 2;
        const float4 *s4 = (const float4 *)sr;
        const float4 *a4 = (const float4 *)alpha;
        float4 *n4 = (float4 *)nr;
        for (size_t c4 = (size_t)tid; c4 < ncols4; c4 += BLOCK) {
            const float4 sv = s4[c4];
            const float4 av = a4[c4];
            n4[c4] = make_float4(
                scale * sv.x * av.x,
                scale * sv.y * av.y,
                scale * sv.z * av.z,
                scale * sv.w * av.w);
        }
    } else {
        for (size_t col = (size_t)tid; col < ncols; col += BLOCK) {
            nr[col] = scale * sr[col] * alpha[col];
        }
    }
}

// ---------------------------------------------------------------------------
// Fused per-head QK RMSNorm + single-token RoPE + KV cache append
// ---------------------------------------------------------------------------
//
// Processes all `n_q` query heads and `n_kv` key/value heads in one launch
// (`grid = n_q + n_kv`, `block = 128`), collapsing up to 5 kernel launches
// per attention layer (`q_norm`, `k_norm`, `rope_q`, `rope_k`, `kv_append`)
// into 1.  Requires `hd <= 256` and even `hd` / `n_rot <= hd`.
template <typename T, bool POS_DEV>
static __device__ __forceinline__ void qk_norm_rope_kv_append_impl(
    const float * __restrict__ q_in,
    const float * __restrict__ k_in,
    const float * __restrict__ v_in,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ cos_table,
    const float * __restrict__ sin_table,
    size_t pos_host,
    const unsigned int * __restrict__ pos_ptr,
    float * __restrict__ q_out,
    T * __restrict__ k_dst,
    T * __restrict__ v_dst,
    size_t n_q,
    size_t n_kv,
    size_t cap,
    size_t hd,
    size_t q_head_stride,
    size_t n_rot,
    int interleaved,
    float q_eps,
    float k_eps) {
    const size_t bid = blockIdx.x;
    if (bid >= n_q + n_kv) return;

    constexpr int BLOCK = 128;
    constexpr int NUM_WARPS = BLOCK / 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sh_x[256];
    __shared__ float sh_sum[NUM_WARPS];

    const bool is_q = bid < n_q;
    const size_t h = is_q ? bid : (bid - n_q);
    const float *src = is_q ? (q_in + h * q_head_stride) : (k_in + h * hd);
    const float *nw = is_q ? q_norm_w : k_norm_w;
    const float eps = is_q ? q_eps : k_eps;

    if (nw != nullptr) {
        float tmp = 0.0f;
        for (size_t d = (size_t)tid; d < hd; d += BLOCK) {
            const float v = src[d];
            sh_x[d] = v;
            tmp = fmaf(v, v, tmp);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tmp += __shfl_xor_sync(0xffffffffu, tmp, off);
        }
        if (lane == 0) {
            sh_sum[warp] = tmp;
        }
        __syncthreads();
        if (warp == 0) {
            float wsum = (lane < NUM_WARPS) ? sh_sum[lane] : 0.0f;
            #pragma unroll
            for (int off = NUM_WARPS / 2; off > 0; off >>= 1) {
                wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
            }
            if (lane == 0) {
                sh_sum[0] = rsqrtf(wsum / (float)hd + eps);
            }
        }
        __syncthreads();
        const float scale = sh_sum[0];
        for (size_t d = (size_t)tid; d < hd; d += BLOCK) {
            sh_x[d] = scale * sh_x[d] * nw[d];
        }
    } else {
        for (size_t d = (size_t)tid; d < hd; d += BLOCK) {
            sh_x[d] = src[d];
        }
    }
    __syncthreads();

    const size_t pos = POS_DEV ? (size_t)(*pos_ptr) : pos_host;
    const size_t half = n_rot >> 1;
    const float *c = cos_table + pos * half;
    const float *s = sin_table + pos * half;

    if (is_q) {
        float *dst = q_out + h * hd;
        for (size_t d = (size_t)tid; d < hd; d += BLOCK) {
            float out;
            if (d >= n_rot) {
                out = sh_x[d];
            } else if (interleaved) {
                const size_t j = d >> 1;
                const float cv = c[j];
                const float sv = s[j];
                const float x0 = sh_x[j * 2];
                const float x1 = sh_x[j * 2 + 1];
                out = ((d & 1u) == 0u) ? (x0 * cv - x1 * sv) : (x0 * sv + x1 * cv);
            } else if (d < half) {
                out = sh_x[d] * c[d] - sh_x[d + half] * s[d];
            } else {
                const size_t j = d - half;
                out = sh_x[j] * s[j] + sh_x[d] * c[j];
            }
            dst[d] = out;
        }
    } else {
        const size_t kv_off = (h * cap + pos) * hd;
        const float *v_src = v_in + h * hd;
        T *kd = k_dst + kv_off;
        T *vd = v_dst + kv_off;
        for (size_t d = (size_t)tid; d < hd; d += BLOCK) {
            float out;
            if (d >= n_rot) {
                out = sh_x[d];
            } else if (interleaved) {
                const size_t j = d >> 1;
                const float cv = c[j];
                const float sv = s[j];
                const float x0 = sh_x[j * 2];
                const float x1 = sh_x[j * 2 + 1];
                out = ((d & 1u) == 0u) ? (x0 * cv - x1 * sv) : (x0 * sv + x1 * cv);
            } else if (d < half) {
                out = sh_x[d] * c[d] - sh_x[d + half] * s[d];
            } else {
                const size_t j = d - half;
                out = sh_x[j] * s[j] + sh_x[d] * c[j];
            }
            kd[d] = f32_to_kv<T>(out);
            vd[d] = f32_to_kv<T>(v_src[d]);
        }
    }
}

extern "C" __global__ void qk_norm_rope_kv_append_f32(
    const float * __restrict__ q_in,
    const float * __restrict__ k_in,
    const float * __restrict__ v_in,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ cos_table,
    const float * __restrict__ sin_table,
    size_t pos,
    float * __restrict__ q_out,
    float * __restrict__ k_dst,
    float * __restrict__ v_dst,
    size_t n_q,
    size_t n_kv,
    size_t cap,
    size_t hd,
    size_t q_head_stride,
    size_t n_rot,
    int interleaved,
    float q_eps,
    float k_eps) {
    qk_norm_rope_kv_append_impl<float, false>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_table, sin_table,
        pos, nullptr, q_out, k_dst, v_dst,
        n_q, n_kv, cap, hd, q_head_stride, n_rot, interleaved, q_eps, k_eps);
}

extern "C" __global__ void qk_norm_rope_kv_append_pos_f32(
    const float * __restrict__ q_in,
    const float * __restrict__ k_in,
    const float * __restrict__ v_in,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ cos_table,
    const float * __restrict__ sin_table,
    const unsigned int * __restrict__ pos_ptr,
    float * __restrict__ q_out,
    float * __restrict__ k_dst,
    float * __restrict__ v_dst,
    size_t n_q,
    size_t n_kv,
    size_t cap,
    size_t hd,
    size_t q_head_stride,
    size_t n_rot,
    int interleaved,
    float q_eps,
    float k_eps) {
    qk_norm_rope_kv_append_impl<float, true>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_table, sin_table,
        0, pos_ptr, q_out, k_dst, v_dst,
        n_q, n_kv, cap, hd, q_head_stride, n_rot, interleaved, q_eps, k_eps);
}

extern "C" __global__ void qk_norm_rope_kv_append_f16(
    const float * __restrict__ q_in,
    const float * __restrict__ k_in,
    const float * __restrict__ v_in,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ cos_table,
    const float * __restrict__ sin_table,
    size_t pos,
    float * __restrict__ q_out,
    __half * __restrict__ k_dst,
    __half * __restrict__ v_dst,
    size_t n_q,
    size_t n_kv,
    size_t cap,
    size_t hd,
    size_t q_head_stride,
    size_t n_rot,
    int interleaved,
    float q_eps,
    float k_eps) {
    qk_norm_rope_kv_append_impl<__half, false>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_table, sin_table,
        pos, nullptr, q_out, k_dst, v_dst,
        n_q, n_kv, cap, hd, q_head_stride, n_rot, interleaved, q_eps, k_eps);
}

extern "C" __global__ void qk_norm_rope_kv_append_pos_f16(
    const float * __restrict__ q_in,
    const float * __restrict__ k_in,
    const float * __restrict__ v_in,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    const float * __restrict__ cos_table,
    const float * __restrict__ sin_table,
    const unsigned int * __restrict__ pos_ptr,
    float * __restrict__ q_out,
    __half * __restrict__ k_dst,
    __half * __restrict__ v_dst,
    size_t n_q,
    size_t n_kv,
    size_t cap,
    size_t hd,
    size_t q_head_stride,
    size_t n_rot,
    int interleaved,
    float q_eps,
    float k_eps) {
    qk_norm_rope_kv_append_impl<__half, true>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_table, sin_table,
        0, pos_ptr, q_out, k_dst, v_dst,
        n_q, n_kv, cap, hd, q_head_stride, n_rot, interleaved, q_eps, k_eps);
}

// Fast Walsh-Hadamard transform over the trailing dimension `d` (power of 2)
// for `n` rows, normalized by `1 / sqrt(d)`. One block handles one row in
// shared memory (matches `deepseek4::hadamard_rows`).
extern "C" __global__ void hadamard_rows_f32(
    const float * __restrict__ x,
    float * __restrict__ out,
    size_t n,
    size_t d) {
    const size_t row = size_t(blockIdx.x);
    if (row >= n) return;
    extern __shared__ float smem[];
    const size_t base = row * d;
    for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
        smem[i] = x[base + i];
    }
    __syncthreads();
    const size_t half = d >> 1;
    for (size_t h = 1; h < d; h <<= 1) {
        for (size_t tid = threadIdx.x; tid < half; tid += blockDim.x) {
            const size_t blk = tid / h;
            const size_t off = tid - blk * h;
            const size_t i0 = (blk << 1) * h + off;
            const size_t i1 = i0 + h;
            const float a = smem[i0];
            const float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }
    const float scale = 1.0f / sqrtf(float(d));
    for (size_t i = threadIdx.x; i < d; i += blockDim.x) {
        out[base + i] = smem[i] * scale;
    }
}

static __device__ __forceinline__ unsigned int f32_total_key(float v) {
    unsigned int bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Bit-exact top-k sparse attention indices for DeepSeek Sparse Attention (`dsa.rs`).
// One block of 256 threads handles one query row `i in 0..t`. Uses a 4-pass
// 8-bit radix select over total-order float keys (matching `f32::total_cmp`)
// and warp-ballot prefix sums for deterministic earliest-index tie-breaking
// (matching `a.cmp(b)`). Writes compact `[t, keep]` `u32` candidate indices so
// streamed IndexShare layers do not retain quadratic dense masks in VRAM.
// When `n <= keep` or `keep == 0`, selection is skipped and
// `dsa_indices_to_mask_f32` fills `0..=pos` directly.
extern "C" __global__ void dsa_topk_indices_u32(
    const float * __restrict__ scores,
    unsigned int * __restrict__ indices,
    size_t t,
    size_t n_cols,
    size_t offset,
    size_t keep,
    size_t kpool) {
    const size_t row = size_t(blockIdx.x);
    if (row >= t) return;
    const unsigned int tid = threadIdx.x;
    const size_t pos = offset + row;
    const size_t n = (kpool == 0) ? (pos + 1) : ((pos + 1) / kpool);
    if (n <= keep || keep == 0) return;

    __shared__ unsigned int hist[256];
    __shared__ unsigned int prefix_key;
    __shared__ unsigned int rem_k;
    __shared__ unsigned int eq_base;
    __shared__ unsigned int sel_base;

    if (tid == 0) {
        prefix_key = 0u;
        rem_k = static_cast<unsigned int>(keep);
        eq_base = 0u;
        sel_base = 0u;
    }
    __syncthreads();

    const float * __restrict__ srow = scores + row * n_cols;
    unsigned int prefix_mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        const unsigned int pkey = prefix_key;
        for (size_t j = tid; j < n; j += blockDim.x) {
            const unsigned int key = f32_total_key(srow[j]);
            if ((key & prefix_mask) == pkey) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int acc = 0u;
            const unsigned int rk = rem_k;
            unsigned int chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const unsigned int c = hist[b];
                if (acc + c >= rk) {
                    chosen = static_cast<unsigned int>(b);
                    rem_k = rk - acc;
                    break;
                }
                acc += c;
            }
            prefix_key = pkey | (chosen << shift);
        }
        __syncthreads();
        prefix_mask |= (0xFFu << shift);
    }

    const unsigned int threshold_key = prefix_key;
    const unsigned int ties_needed = rem_k;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int lane_mask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    __shared__ unsigned int eq_warp_sums[8];
    __shared__ unsigned int eq_warp_offsets[8];
    __shared__ unsigned int sel_warp_sums[8];
    __shared__ unsigned int sel_warp_offsets[8];

    unsigned int * __restrict__ out = indices + row * keep;
    for (size_t chunk = 0; chunk < n; chunk += blockDim.x) {
        const size_t j = chunk + tid;
        const bool valid = (j < n);
        unsigned int my_key = 0u;
        if (valid) {
            my_key = f32_total_key(srow[j]);
        }
        const bool is_eq = valid && (my_key == threshold_key);
        const unsigned int eq_ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const unsigned int eq_lane_inc = __popc(eq_ballot & lane_mask);
        if (lane == 31u) {
            eq_warp_sums[warp] = __popc(eq_ballot);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int acc = eq_base;
            for (int w = 0; w < 8; ++w) {
                eq_warp_offsets[w] = acc;
                acc += eq_warp_sums[w];
            }
            eq_base = acc;
        }
        __syncthreads();
        const unsigned int eq_rank = eq_warp_offsets[warp] + eq_lane_inc;
        const bool is_sel = valid && (my_key > threshold_key || (is_eq && eq_rank <= ties_needed));

        const unsigned int sel_ballot = __ballot_sync(0xFFFFFFFFu, is_sel);
        const unsigned int sel_lane_inc = __popc(sel_ballot & lane_mask);
        if (lane == 31u) {
            sel_warp_sums[warp] = __popc(sel_ballot);
        }
        __syncthreads();
        if (tid == 0) {
            unsigned int acc = sel_base;
            for (int w = 0; w < 8; ++w) {
                sel_warp_offsets[w] = acc;
                acc += sel_warp_sums[w];
            }
            sel_base = acc;
        }
        __syncthreads();
        if (is_sel) {
            const unsigned int out_pos = sel_warp_offsets[warp] + sel_lane_inc - 1u;
            if (out_pos < keep) {
                out[out_pos] = static_cast<unsigned int>(j);
            }
        }
        __syncthreads();
    }
}

// Materialize `[t, mask_len]` additive attention mask on demand from compact
// `[t, keep]` indices produced by `dsa_topk_indices_u32`.
extern "C" __global__ void dsa_indices_to_mask_f32(
    const unsigned int * __restrict__ indices,
    float * __restrict__ mask,
    size_t t,
    size_t mask_len,
    size_t offset,
    size_t keep,
    size_t kpool) {
    const size_t row = size_t(blockIdx.x);
    if (row >= t) return;
    const unsigned int tid = threadIdx.x;
    const size_t pos = offset + row;
    const size_t n = (kpool == 0) ? (pos + 1) : ((pos + 1) / kpool);
    float * __restrict__ out = mask + row * mask_len;

    if (n <= keep) {
        for (size_t j = tid; j < mask_len; j += blockDim.x) {
            out[j] = (j <= pos) ? 0.0f : -INFINITY;
        }
        return;
    }

    for (size_t j = tid; j < mask_len; j += blockDim.x) {
        out[j] = -INFINITY;
    }
    __syncthreads();

    const unsigned int * __restrict__ idx_row = indices + row * keep;
    for (size_t i = tid; i < keep; i += blockDim.x) {
        const size_t p = static_cast<size_t>(idx_row[i]);
        if (kpool == 0) {
            if (p < mask_len) out[p] = 0.0f;
        } else {
            const size_t base = p * kpool;
            for (size_t u = 0; u < kpool; ++u) {
                if (base + u < mask_len) out[base + u] = 0.0f;
            }
        }
    }
    if (kpool > 0) {
        for (size_t j = n * kpool + tid; j <= pos && j < mask_len; j += blockDim.x) {
            out[j] = 0.0f;
        }
    }
}
