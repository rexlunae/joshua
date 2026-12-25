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
    const size_t bi = blockIdx.z;
    if (h >= n_head || split >= n_splits) return;
    const size_t bh = bi * n_head + h;
    const size_t kv_h = h / (n_head / n_kv);
    const size_t b_kv_h = bi * n_kv + kv_h;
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

    const float *q_row = q + bh * dk;
    for (size_t d = (size_t)tid; d < dk; d += 128) {
        q_sh[d] = q_row[d];
    }
    __syncthreads();

    float m = -INFINITY;
    float l = 0.0f;
    const T *k_base = k_cache + (b_kv_h * cap) * dk;
    const T *v_base = v_cache + (b_kv_h * cap) * dv;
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
