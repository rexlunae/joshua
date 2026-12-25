#include "kv_utils.cuh"
#include <math.h>
#include <stdint.h>

// Tiled online-softmax FlashAttention-2 causal GQA prefill kernel (f32 Q/out,
// f32, f16, or Q8 K/V cache).
//
// Shapes (b == 1, contiguous; Q and out are f32, K and V are both f32, f16, or Q8):
//   q:   [1, n_head, seq_len, dk]
//   k:   [1, n_kv,   cap,     dk]   (reads rows 0..offset + seq_len; U8 codes + F32 scales for Q8)
//   v:   [1, n_kv,   cap,     dv]   (reads rows 0..offset + seq_len; U8 codes + F32 scales for Q8)
//   out: [1, seq_len, n_head * dv]
//
// Causal mask: query row `q_pos` attends to keys `0..=offset + q_pos`.
//
// Design:
//   - grid  = (ceil(seq_len * rep / (WARPS * R_ROWS)), n_kv, 1), rep = n_head / n_kv
//   - block = (WARPS * 32, 1, 1)
//   - Each warp owns R_ROWS consecutive (q_pos, r) pairs packed with `r` varying
//     fastest, sharing the block's KV head and nearly identical causal limits.
//   - Keys are loaded coalesced from global memory (warp-per-row, zero integer
//     division) and transposed into `s_k[d * (BC + 1) + t]` for bank-conflict-free
//     writes and reads. During Q·K^T, lane `t` owns key column `t` and accumulates
//     all R_ROWS dot products in registers with ZERO warp shuffles.
//   - Q vectors are pre-scaled by `scale * log2(e)` and staged in `s_q`; when
//     `dk % 4 == 0`, Q broadcasts use `float4` (LDS.128) for 4x fewer MIO ops.
//   - Softmax runs in base-2 (`exp2f`) at tile granularity (true online softmax).
//   - Values are loaded row-major into `s_v[t * dv + d]` (vectorized `float4` when
//     16-byte aligned) and reused across all R_ROWS output accumulators per warp.
//
// Dynamic shared memory layout (<= 41 KiB across all instantiations):
//   float s_k[dk * (BC + 1)]
//   float s_v[BC * dv]                 at sv_off = (dk * (BC + 1) + 3) & ~3
//   float s_q[WARPS * R_ROWS * dk]     at sq_off = sv_off + BC * dv

static constexpr float FA_LOG2E = 1.44269504088896340736f;

template <typename KV>
struct KvDenseLoader {
    const KV *k_base;
    const KV *v_base;
    bool k_vec4;
    bool v_vec4;

    __device__ __forceinline__ KvDenseLoader(
        const KV *k,
        const KV *v,
        uint32_t kv,
        size_t cap_sz,
        size_t dk_sz,
        size_t dv_sz,
        uint32_t dk,
        uint32_t dv) {
        k_base = k + (size_t)kv * cap_sz * dk_sz;
        v_base = v + (size_t)kv * cap_sz * dv_sz;
        k_vec4 = ((dk & 3u) == 0u) && ((((uintptr_t)k_base) & kv_vec4_align_mask<KV>()) == 0u);
        v_vec4 = ((dv & 3u) == 0u) && ((((uintptr_t)v_base) & kv_vec4_align_mask<KV>()) == 0u);
    }

    template <int WARPS, int SK_STRIDE>
    __device__ __forceinline__ void load_k(
        float *s_k, uint32_t kv_start, int tile_len, uint32_t dk, size_t dk_sz, int warp_id, int lane) const {
        if (k_vec4) {
            const uint32_t dk4 = dk >> 2;
            for (int row = warp_id; row < tile_len; row += WARPS) {
                const KV *kr = k_base + (size_t)(kv_start + (uint32_t)row) * dk_sz;
                for (uint32_t d4 = (uint32_t)lane; d4 < dk4; d4 += 32u) {
                    const float4 val = kv_load4<KV>(kr, d4);
                    const uint32_t d = d4 << 2;
                    s_k[(d + 0u) * (uint32_t)SK_STRIDE + (uint32_t)row] = val.x;
                    s_k[(d + 1u) * (uint32_t)SK_STRIDE + (uint32_t)row] = val.y;
                    s_k[(d + 2u) * (uint32_t)SK_STRIDE + (uint32_t)row] = val.z;
                    s_k[(d + 3u) * (uint32_t)SK_STRIDE + (uint32_t)row] = val.w;
                }
            }
        } else {
            for (int row = warp_id; row < tile_len; row += WARPS) {
                const KV *kr = k_base + (size_t)(kv_start + (uint32_t)row) * dk_sz;
                for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                    s_k[d * (uint32_t)SK_STRIDE + (uint32_t)row] = kv_to_f32<KV>(kr[d]);
                }
            }
        }
    }

    template <int BLOCK_THREADS>
    __device__ __forceinline__ void load_v(
        float *s_v, uint32_t kv_start, int tile_len, uint32_t dv, size_t dv_sz, int tid, int /*warp_id*/, int /*lane*/) const {
        if (v_vec4) {
            const uint32_t dv4 = dv >> 2;
            const uint32_t total4 = (uint32_t)tile_len * dv4;
            const KV *v_src = v_base + (size_t)kv_start * dv_sz;
            float4 *dst4 = reinterpret_cast<float4 *>(s_v);
            for (uint32_t i = (uint32_t)tid; i < total4; i += (uint32_t)BLOCK_THREADS) {
                dst4[i] = kv_load4<KV>(v_src, i);
            }
        } else {
            const uint32_t total = (uint32_t)tile_len * dv;
            const KV *v_src = v_base + (size_t)kv_start * dv_sz;
            for (uint32_t i = (uint32_t)tid; i < total; i += (uint32_t)BLOCK_THREADS) {
                s_v[i] = kv_to_f32<KV>(v_src[i]);
            }
        }
    }
};

struct KvQ8Loader {
    const uint8_t *k_base;
    const float *ks_base;
    const uint8_t *v_base;
    const float *vs_base;
    size_t k_nb;
    size_t v_nb;
    bool k_vec4;
    bool v_vec4;

    __device__ __forceinline__ KvQ8Loader(
        const uint8_t *k_codes,
        const float *k_scales,
        const uint8_t *v_codes,
        const float *v_scales,
        size_t k_nb_in,
        size_t v_nb_in,
        uint32_t kv,
        size_t cap_sz,
        size_t dk_sz,
        size_t dv_sz,
        uint32_t dk,
        uint32_t dv) {
        k_nb = k_nb_in;
        v_nb = v_nb_in;
        k_base = k_codes + (size_t)kv * cap_sz * dk_sz;
        ks_base = k_scales + (size_t)kv * cap_sz * k_nb;
        v_base = v_codes + (size_t)kv * cap_sz * dv_sz;
        vs_base = v_scales + (size_t)kv * cap_sz * v_nb;
        k_vec4 = ((dk & 31u) == 0u) && (k_nb == (size_t)(dk >> 5)) && ((((uintptr_t)k_base) & 3u) == 0u);
        v_vec4 = ((dv & 31u) == 0u) && (v_nb == (size_t)(dv >> 5)) && ((((uintptr_t)v_base) & 3u) == 0u);
    }

    template <int WARPS, int SK_STRIDE>
    __device__ __forceinline__ void load_k(
        float *s_k, uint32_t kv_start, int tile_len, uint32_t dk, size_t dk_sz, int warp_id, int lane) const {
        if (k_vec4) {
            const uint32_t dk4 = dk >> 2;
            for (int row = warp_id; row < tile_len; row += WARPS) {
                const size_t t = (size_t)(kv_start + (uint32_t)row);
                const uint8_t *kr = k_base + t * dk_sz;
                const float *ksr = ks_base + t * k_nb;
                for (uint32_t d4 = (uint32_t)lane; d4 < dk4; d4 += 32u) {
                    const float4 val = kv_load4_q8(kr, ksr, d4);
                    const uint32_t d = d4 << 2;
                    s_k[(d + 0u) * (uint32_t)SK_STRIDE + (uint32_t)row] = val.x;
                    s_k[(d + 1u) * (uint32_t)SK_STRIDE + (uint32_t)row] = val.y;
                    s_k[(d + 2u) * (uint32_t)SK_STRIDE + (uint32_t)row] = val.z;
                    s_k[(d + 3u) * (uint32_t)SK_STRIDE + (uint32_t)row] = val.w;
                }
            }
        } else {
            for (int row = warp_id; row < tile_len; row += WARPS) {
                const size_t t = (size_t)(kv_start + (uint32_t)row);
                const uint8_t *kr = k_base + t * dk_sz;
                const float *ksr = ks_base + t * k_nb;
                for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                    s_k[d * (uint32_t)SK_STRIDE + (uint32_t)row] = kv_load1_q8(kr, ksr, d, k_nb);
                }
            }
        }
    }

    template <int BLOCK_THREADS>
    __device__ __forceinline__ void load_v(
        float *s_v, uint32_t kv_start, int tile_len, uint32_t dv, size_t dv_sz, int /*tid*/, int warp_id, int lane) const {
        constexpr int WARPS = BLOCK_THREADS / 32;
        if (v_vec4) {
            const uint32_t dv4 = dv >> 2;
            float4 *s_v4 = reinterpret_cast<float4 *>(s_v);
            for (int row = warp_id; row < tile_len; row += WARPS) {
                const size_t t = (size_t)(kv_start + (uint32_t)row);
                const uint8_t *vr = v_base + t * dv_sz;
                const float *vsr = vs_base + t * v_nb;
                float4 *dst4 = s_v4 + (size_t)row * dv4;
                for (uint32_t d4 = (uint32_t)lane; d4 < dv4; d4 += 32u) {
                    dst4[d4] = kv_load4_q8(vr, vsr, d4);
                }
            }
        } else {
            for (int row = warp_id; row < tile_len; row += WARPS) {
                const size_t t = (size_t)(kv_start + (uint32_t)row);
                const uint8_t *vr = v_base + t * dv_sz;
                const float *vsr = vs_base + t * v_nb;
                float *dst = s_v + (size_t)row * dv;
                for (uint32_t d = (uint32_t)lane; d < dv; d += 32u) {
                    dst[d] = kv_load1_q8(vr, vsr, d, v_nb);
                }
            }
        }
    }
};

template <typename Loader, int WARPS, int R_ROWS, int O_ELEMS, int BC>
static __device__ __forceinline__ void flash_attn_prefill_core(
    const float * __restrict__ q,
    const Loader &loader,
    float * __restrict__ out,
    size_t n_head_sz,
    size_t n_kv_sz,
    size_t seq_len_sz,
    size_t offset_sz,
    size_t dk_sz,
    size_t dv_sz,
    float scale) {
    extern __shared__ float smem[];

    constexpr int BLOCK_THREADS = WARPS * 32;
    constexpr int BLOCK_Q = WARPS * R_ROWS;
    constexpr int SK_STRIDE = BC + 1;

    const uint32_t n_head = (uint32_t)n_head_sz;
    const uint32_t n_kv = (uint32_t)n_kv_sz;
    const uint32_t seq_len = (uint32_t)seq_len_sz;
    const uint32_t offset = (uint32_t)offset_sz;
    const uint32_t dk = (uint32_t)dk_sz;
    const uint32_t dv = (uint32_t)dv_sz;

    const uint32_t rep = n_head / n_kv;
    const uint32_t kv = (uint32_t)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint32_t total_qr = seq_len * rep;
    const uint32_t block_idx_0 = (uint32_t)blockIdx.x * BLOCK_Q;
    if (block_idx_0 >= total_qr) {
        return;
    }
    const uint32_t block_idx_last_raw = block_idx_0 + BLOCK_Q - 1;
    const uint32_t block_idx_last = block_idx_last_raw < total_qr ? block_idx_last_raw : (total_qr - 1);
    const uint32_t block_max_k = offset + (block_idx_last / rep);

    const uint32_t sv_off = (dk * (uint32_t)SK_STRIDE + 3u) & ~3u;
    const uint32_t sq_off = sv_off + (uint32_t)BC * dv;
    float *s_k = smem;
    float *s_v = smem + sv_off;
    float *s_q = smem + sq_off;

    const bool dk_vec4 = (dk & 3u) == 0u;
    const float scale_log2 = scale * FA_LOG2E;

    // Warp-local query slot metadata (32-bit indices keep register pressure low).
    uint32_t max_k[R_ROWS];
    float m[R_ROWS];
    float l[R_ROWS];
    float acc[R_ROWS][O_ELEMS];

    uint32_t warp_max_k = 0;
    uint32_t active_mask = 0;

    #pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        const uint32_t idx = block_idx_0 + (uint32_t)(warp_id * R_ROWS + r);
        if (idx < total_qr) {
            const uint32_t qp = idx / rep;
            const uint32_t rr = idx % rep;
            const uint32_t h = kv * rep + rr;
            max_k[r] = offset + qp;
            active_mask |= (1u << r);
            if (max_k[r] > warp_max_k) {
                warp_max_k = max_k[r];
            }
            const float *q_src = q + ((size_t)h * seq_len_sz + qp) * dk_sz;
            float *q_dst = s_q + (size_t)(warp_id * R_ROWS + r) * dk;
            for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                q_dst[d] = q_src[d] * scale_log2;
            }
        } else {
            max_k[r] = 0;
            float *q_dst = s_q + (size_t)(warp_id * R_ROWS + r) * dk;
            for (uint32_t d = (uint32_t)lane; d < dk; d += 32u) {
                q_dst[d] = 0.f;
            }
        }
        m[r] = -INFINITY;
        l[r] = 0.f;
        #pragma unroll
        for (int i = 0; i < O_ELEMS; ++i) {
            acc[r][i] = 0.f;
        }
    }

    const float *warp_sq = s_q + (size_t)(warp_id * R_ROWS) * dk;

    for (uint32_t kv_start = 0; kv_start <= block_max_k; kv_start += (uint32_t)BC) {
        const uint32_t rem = block_max_k + 1u - kv_start;
        const int tile_len = rem < (uint32_t)BC ? (int)rem : BC;

        loader.template load_k<WARPS, SK_STRIDE>(s_k, kv_start, tile_len, dk, dk_sz, warp_id, lane);
        loader.template load_v<BLOCK_THREADS>(s_v, kv_start, tile_len, dv, dv_sz, tid, warp_id, lane);

        __syncthreads();

        if (active_mask != 0u && kv_start <= warp_max_k) {
            const uint32_t w_rem = warp_max_k + 1u - kv_start;
            const int warp_max_valid = w_rem < (uint32_t)tile_len ? (int)w_rem : tile_len;

            // 1) Q · K^T: lane `lane` owns key column `t = lane` and accumulates
            //    all R_ROWS dot products across `d = 0..dk-1` with ZERO shuffles.
            float score[R_ROWS];
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                score[r] = 0.f;
            }
            if (lane < warp_max_valid) {
                if (dk_vec4) {
                    const uint32_t dk4 = dk >> 2;
                    for (uint32_t d4 = 0; d4 < dk4; ++d4) {
                        const uint32_t d = d4 << 2;
                        const float kv0 = s_k[(d + 0u) * (uint32_t)SK_STRIDE + (uint32_t)lane];
                        const float kv1 = s_k[(d + 1u) * (uint32_t)SK_STRIDE + (uint32_t)lane];
                        const float kv2 = s_k[(d + 2u) * (uint32_t)SK_STRIDE + (uint32_t)lane];
                        const float kv3 = s_k[(d + 3u) * (uint32_t)SK_STRIDE + (uint32_t)lane];
                        #pragma unroll
                        for (int r = 0; r < R_ROWS; ++r) {
                            const float4 qv = reinterpret_cast<const float4 *>(warp_sq + (size_t)r * dk)[d4];
                            float s = score[r];
                            s = fmaf(qv.x, kv0, s);
                            s = fmaf(qv.y, kv1, s);
                            s = fmaf(qv.z, kv2, s);
                            s = fmaf(qv.w, kv3, s);
                            score[r] = s;
                        }
                    }
                } else {
                    for (uint32_t d = 0; d < dk; ++d) {
                        const float kv0 = s_k[d * (uint32_t)SK_STRIDE + (uint32_t)lane];
                        #pragma unroll
                        for (int r = 0; r < R_ROWS; ++r) {
                            score[r] = fmaf(warp_sq[(size_t)r * dk + d], kv0, score[r]);
                        }
                    }
                }
            }

            // 2) Tile-level online softmax per query slot in base-2.
            float my_p[R_ROWS];
            #pragma unroll
            for (int r = 0; r < R_ROWS; ++r) {
                my_p[r] = 0.f;
                if ((active_mask & (1u << r)) && kv_start <= max_k[r]) {
                    const uint32_t r_rem = max_k[r] + 1u - kv_start;
                    const int r_valid = r_rem < (uint32_t)tile_len ? (int)r_rem : tile_len;
                    const float s = (lane < r_valid) ? score[r] : -INFINITY;

                    float tile_m = s;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffff, tile_m, off));
                    }
                    const float new_m = fmaxf(m[r], tile_m);
                    const float alpha = (m[r] == -INFINITY) ? 0.f : exp2f(m[r] - new_m);
                    #pragma unroll
                    for (int i = 0; i < O_ELEMS; ++i) {
                        acc[r][i] *= alpha;
                    }
                    const float p = (lane < r_valid && new_m > -INFINITY) ? exp2f(s - new_m) : 0.f;
                    my_p[r] = p;
                    float tile_l = p;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        tile_l += __shfl_xor_sync(0xffffffff, tile_l, off);
                    }
                    l[r] = fmaf(l[r], alpha, tile_l);
                    m[r] = new_m;
                }
            }

            // 3) Accumulate P_tile · V_tile: each `s_v` load is reused R_ROWS times.
            for (int j = 0; j < warp_max_valid; ++j) {
                float p_j[R_ROWS];
                #pragma unroll
                for (int r = 0; r < R_ROWS; ++r) {
                    p_j[r] = __shfl_sync(0xffffffff, my_p[r], j);
                }
                const float *vj = s_v + (size_t)j * dv;
                #pragma unroll
                for (int i = 0; i < O_ELEMS; ++i) {
                    const uint32_t d = (uint32_t)(lane + i * 32);
                    if (d < dv) {
                        const float vv = vj[d];
                        #pragma unroll
                        for (int r = 0; r < R_ROWS; ++r) {
                            acc[r][i] = fmaf(p_j[r], vv, acc[r][i]);
                        }
                    }
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < R_ROWS; ++r) {
        if (active_mask & (1u << r)) {
            const uint32_t idx = block_idx_0 + (uint32_t)(warp_id * R_ROWS + r);
            const uint32_t qp = idx / rep;
            const uint32_t rr = idx % rep;
            const uint32_t h = kv * rep + rr;
            const float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
            float *out_row = out + ((size_t)qp * n_head_sz + h) * dv_sz;
            #pragma unroll
            for (int i = 0; i < O_ELEMS; ++i) {
                const uint32_t d = (uint32_t)(lane + i * 32);
                if (d < dv) {
                    out_row[d] = acc[r][i] * inv_l;
                }
            }
        }
    }
}

template <typename KV, int WARPS, int R_ROWS, int O_ELEMS, int BC>
static __device__ __forceinline__ void flash_attn_prefill_impl(
    const float * __restrict__ q,
    const KV * __restrict__ k,
    const KV * __restrict__ v,
    float * __restrict__ out,
    size_t n_head_sz,
    size_t n_kv_sz,
    size_t seq_len_sz,
    size_t offset_sz,
    size_t cap_sz,
    size_t dk_sz,
    size_t dv_sz,
    float scale) {
    KvDenseLoader<KV> loader(
        k, v, (uint32_t)blockIdx.y, cap_sz, dk_sz, dv_sz, (uint32_t)dk_sz, (uint32_t)dv_sz);
    flash_attn_prefill_core<KvDenseLoader<KV>, WARPS, R_ROWS, O_ELEMS, BC>(
        q, loader, out, n_head_sz, n_kv_sz, seq_len_sz, offset_sz, dk_sz, dv_sz, scale);
}

template <int WARPS, int R_ROWS, int O_ELEMS, int BC>
static __device__ __forceinline__ void flash_attn_prefill_q8_impl(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_codes,
    const float * __restrict__ k_scales,
    const uint8_t * __restrict__ v_codes,
    const float * __restrict__ v_scales,
    float * __restrict__ out,
    size_t n_head_sz,
    size_t n_kv_sz,
    size_t seq_len_sz,
    size_t offset_sz,
    size_t cap_sz,
    size_t dk_sz,
    size_t dv_sz,
    size_t k_nb,
    size_t v_nb,
    float scale) {
    KvQ8Loader loader(
        k_codes, k_scales, v_codes, v_scales, k_nb, v_nb,
        (uint32_t)blockIdx.y, cap_sz, dk_sz, dv_sz, (uint32_t)dk_sz, (uint32_t)dv_sz);
    flash_attn_prefill_core<KvQ8Loader, WARPS, R_ROWS, O_ELEMS, BC>(
        q, loader, out, n_head_sz, n_kv_sz, seq_len_sz, offset_sz, dk_sz, dv_sz, scale);
}

extern "C" __global__ void flash_attn_prefill_f32_d64(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    float scale) {
    flash_attn_prefill_impl<float, 4, 4, 2, 32>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, dk, dv, scale);
}

extern "C" __global__ void flash_attn_prefill_f32_d128(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    float scale) {
    flash_attn_prefill_impl<float, 4, 4, 4, 32>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, dk, dv, scale);
}

extern "C" __global__ void flash_attn_prefill_f32_d256(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    float scale) {
    flash_attn_prefill_impl<float, 4, 2, 8, 16>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, dk, dv, scale);
}

extern "C" __global__ void flash_attn_prefill_f16_d64(
    const float * __restrict__ q,
    const __half * __restrict__ k,
    const __half * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    float scale) {
    flash_attn_prefill_impl<__half, 4, 4, 2, 32>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, dk, dv, scale);
}

extern "C" __global__ void flash_attn_prefill_f16_d128(
    const float * __restrict__ q,
    const __half * __restrict__ k,
    const __half * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    float scale) {
    flash_attn_prefill_impl<__half, 4, 4, 4, 32>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, dk, dv, scale);
}

extern "C" __global__ void flash_attn_prefill_f16_d256(
    const float * __restrict__ q,
    const __half * __restrict__ k,
    const __half * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    float scale) {
    flash_attn_prefill_impl<__half, 4, 2, 8, 16>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, dk, dv, scale);
}

extern "C" __global__ void flash_attn_prefill_q8_d64(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_codes,
    const float * __restrict__ k_scales,
    const uint8_t * __restrict__ v_codes,
    const float * __restrict__ v_scales,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb,
    float scale) {
    flash_attn_prefill_q8_impl<4, 4, 2, 32>(
        q, k_codes, k_scales, v_codes, v_scales, out,
        n_head, n_kv, seq_len, offset, cap, dk, dv, k_nb, v_nb, scale);
}

extern "C" __global__ void flash_attn_prefill_q8_d128(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_codes,
    const float * __restrict__ k_scales,
    const uint8_t * __restrict__ v_codes,
    const float * __restrict__ v_scales,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb,
    float scale) {
    flash_attn_prefill_q8_impl<4, 4, 4, 32>(
        q, k_codes, k_scales, v_codes, v_scales, out,
        n_head, n_kv, seq_len, offset, cap, dk, dv, k_nb, v_nb, scale);
}

extern "C" __global__ void flash_attn_prefill_q8_d256(
    const float * __restrict__ q,
    const uint8_t * __restrict__ k_codes,
    const float * __restrict__ k_scales,
    const uint8_t * __restrict__ v_codes,
    const float * __restrict__ v_scales,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    size_t dk,
    size_t dv,
    size_t k_nb,
    size_t v_nb,
    float scale) {
    flash_attn_prefill_q8_impl<4, 2, 8, 16>(
        q, k_codes, k_scales, v_codes, v_scales, out,
        n_head, n_kv, seq_len, offset, cap, dk, dv, k_nb, v_nb, scale);
}
