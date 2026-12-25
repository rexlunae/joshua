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

template <typename T>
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
    const T *k_base = k_cache + (kv_h * cap) * dk;
    const T *v_base = v_cache + (kv_h * cap) * dv;
    const bool vec4 = ((dk & 3) == 0)
        && ((dv & 3) == 0)
        && ((((uintptr_t)k_base | (uintptr_t)v_base) & kv_vec4_align_mask<T>()) == 0u);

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
            const T *k_row = k_base + t * dk;
            float dot = 0.0f;
            for (size_t d4 = (size_t)lane; d4 < dk4; d4 += 32) {
                const float4 qv = q4[d4];
                const float4 kv = kv_load4<T>(k_row, d4);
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

            const T *v_row = v_base + t * dv;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const size_t d4 = (size_t)lane + (size_t)j * 32;
                if (d4 < dv4) {
                    const float4 vv = kv_load4<T>(v_row, d4);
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
            const T *k_row = k_base + t * dk;
            float dot = 0.0f;
            for (size_t d = (size_t)lane; d < dk; d += 32) {
                dot = fmaf(q_sh[d], kv_to_f32<T>(k_row[d]), dot);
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

            const T *v_row = v_base + t * dv;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const size_t d = (size_t)lane + (size_t)j * 32;
                if (d < dv) {
                    acc[j] = fmaf(p, kv_to_f32<T>(v_row[d]), acc[j] * alpha);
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

// Single-token (`b == 1, seq_len == 1, mask == None`) FlashDecoding split-K
// GQA decode attention over `[1, n_kv, cap, dk/dv]` KV caches.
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
    gqa_decode_split_impl<float>(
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
    gqa_decode_split_impl<float>(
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
    gqa_decode_split_impl<__half>(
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
    gqa_decode_split_impl<__half>(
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
    const float *ml_base = partial_ml + h * n_splits * 2;
    const float *pv_base = partial_v + h * n_splits * dv;
    float *out_row = out + h * dv;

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
