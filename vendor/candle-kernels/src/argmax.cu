#include <math.h>
#include <stdint.h>

#define ARGMAX_BLOCK_SIZE 256u
#define ARGMAX_NUM_WARPS (ARGMAX_BLOCK_SIZE / 32u)
#define ARGMAX_INVALID_IDX 0xFFFFFFFFu

static __device__ __forceinline__ uint32_t argmax_is_bad(
    float v,
    uint32_t reject_non_finite
) {
    return (reject_non_finite ? !isfinite(v) : isnan(v)) ? 1u : 0u;
}

// Lexicographic maximum on (value, index): highest index wins on equal max.
// Matches Rust's `Iterator::max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(Equal))`
// on all non-NaN IEEE-754 floats (including -0.0/+0.0, -inf, +inf).
// ARGMAX_INVALID_IDX marks an empty lane.
static __device__ __forceinline__ void argmax_update(
    float &best_val,
    uint32_t &best_idx,
    float v,
    uint32_t idx
) {
    if (idx != ARGMAX_INVALID_IDX
        && (best_idx == ARGMAX_INVALID_IDX
            || v > best_val
            || (v == best_val && idx > best_idx))) {
        best_val = v;
        best_idx = idx;
    }
}

// Exact left-to-right scan matching Rust's `Iterator::max_by` with
// `partial_cmp().unwrap_or(Ordering::Equal)` even when NaNs are present:
// current best is kept iff `best_v > v`; Less, Equal, or NaN replaces it.
static __device__ __forceinline__ void argmax_exact_scan(
    const float *src,
    uint32_t n,
    uint32_t *out_idx
) {
    if (n == 0u) {
        *out_idx = 0u;
        return;
    }
    uint32_t best_i = 0u;
    float best_v = src[0];
    for (uint32_t i = 1u; i < n; ++i) {
        const float v = src[i];
        if (!(best_v > v)) {
            best_v = v;
            best_i = i;
        }
    }
    *out_idx = best_i;
}

static __device__ __forceinline__ void argmax_block_reduce(
    float &best_val,
    uint32_t &best_idx,
    uint32_t &bad_flag,
    float *sh_vals,
    uint32_t *sh_idxs,
    uint32_t *sh_bad
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
        const uint32_t other_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
        argmax_update(best_val, best_idx, other_val, other_idx);
    }
    const uint32_t warp_bad = __any_sync(0xFFFFFFFFu, bad_flag != 0u) ? 1u : 0u;

    if (lane == 0u) {
        sh_vals[warp] = best_val;
        sh_idxs[warp] = best_idx;
        sh_bad[warp] = warp_bad;
    }
    __syncthreads();

    if (warp == 0u) {
        best_val = (lane < ARGMAX_NUM_WARPS) ? sh_vals[lane] : -INFINITY;
        best_idx = (lane < ARGMAX_NUM_WARPS) ? sh_idxs[lane] : ARGMAX_INVALID_IDX;
        bad_flag = (lane < ARGMAX_NUM_WARPS) ? sh_bad[lane] : 0u;

        #pragma unroll
        for (int offset = ARGMAX_NUM_WARPS / 2; offset > 0; offset >>= 1) {
            const float other_val = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
            const uint32_t other_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
            argmax_update(best_val, best_idx, other_val, other_idx);
        }
        bad_flag = __any_sync(0xFFFFFFFFu, bad_flag != 0u) ? 1u : 0u;
    }
}

// Stage 1: reduce `src[0..n]` into per-block `(partial_vals, partial_idxs,
// partial_flags)`. When `gridDim.x == 1`, thread 0 finalizes directly into
// `partial_idxs[0]` so small inputs avoid a second kernel launch.
extern "C" __global__ void argmax_f32_stage1(
    const float *src,
    float *partial_vals,
    uint32_t *partial_idxs,
    uint32_t *partial_flags,
    const uint32_t n,
    const uint32_t reject_non_finite
) {
    __shared__ float sh_vals[ARGMAX_NUM_WARPS];
    __shared__ uint32_t sh_idxs[ARGMAX_NUM_WARPS];
    __shared__ uint32_t sh_bad[ARGMAX_NUM_WARPS];

    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    float best_val = -INFINITY;
    uint32_t best_idx = ARGMAX_INVALID_IDX;
    uint32_t bad_flag = 0u;

    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    if ((addr & 15u) == 0u && n >= 4u) {
        const uint32_t n4 = n >> 2;
        const float4 *src4 = reinterpret_cast<const float4 *>(src);
        for (uint32_t i4 = gid; i4 < n4; i4 += stride) {
            const float4 v4 = src4[i4];
            const uint32_t base = i4 << 2;
            bad_flag |= argmax_is_bad(v4.x, reject_non_finite)
                      | argmax_is_bad(v4.y, reject_non_finite)
                      | argmax_is_bad(v4.z, reject_non_finite)
                      | argmax_is_bad(v4.w, reject_non_finite);
            argmax_update(best_val, best_idx, v4.x, base + 0u);
            argmax_update(best_val, best_idx, v4.y, base + 1u);
            argmax_update(best_val, best_idx, v4.z, base + 2u);
            argmax_update(best_val, best_idx, v4.w, base + 3u);
        }
        const uint32_t tail_start = n4 << 2;
        for (uint32_t i = tail_start + gid; i < n; i += stride) {
            const float v = src[i];
            bad_flag |= argmax_is_bad(v, reject_non_finite);
            argmax_update(best_val, best_idx, v, i);
        }
    } else {
        for (uint32_t i = gid; i < n; i += stride) {
            const float v = src[i];
            bad_flag |= argmax_is_bad(v, reject_non_finite);
            argmax_update(best_val, best_idx, v, i);
        }
    }

    argmax_block_reduce(best_val, best_idx, bad_flag, sh_vals, sh_idxs, sh_bad);

    if (threadIdx.x == 0u) {
        if (gridDim.x == 1u) {
            if (bad_flag != 0u) {
                if (reject_non_finite) {
                    partial_idxs[0] = ARGMAX_INVALID_IDX;
                } else {
                    argmax_exact_scan(src, n, &partial_idxs[0]);
                }
            } else {
                partial_idxs[0] = (best_idx == ARGMAX_INVALID_IDX) ? 0u : best_idx;
            }
        } else {
            partial_vals[blockIdx.x] = best_val;
            partial_idxs[blockIdx.x] = best_idx;
            partial_flags[blockIdx.x] = bad_flag;
        }
    }
}

// Stage 2: reduce `num_blocks` partial results in a single block and write one
// `uint32_t` token index to `out_idx`.
// - If `reject_non_finite != 0` and any element was non-finite (NaN / ±inf),
//   writes `ARGMAX_INVALID_IDX` (`u32::MAX`) so the caller falls back to CPU
//   error reporting.
// - If `reject_non_finite == 0` and any element was NaN, runs the exact
//   left-to-right scan matching CPU `argmax`.
extern "C" __global__ void argmax_f32_stage2(
    const float *src,
    const float *partial_vals,
    const uint32_t *partial_idxs,
    const uint32_t *partial_flags,
    const uint32_t n,
    const uint32_t num_blocks,
    const uint32_t reject_non_finite,
    uint32_t *out_idx
) {
    __shared__ float sh_vals[ARGMAX_NUM_WARPS];
    __shared__ uint32_t sh_idxs[ARGMAX_NUM_WARPS];
    __shared__ uint32_t sh_bad[ARGMAX_NUM_WARPS];

    float best_val = -INFINITY;
    uint32_t best_idx = ARGMAX_INVALID_IDX;
    uint32_t bad_flag = 0u;

    for (uint32_t i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        bad_flag |= partial_flags[i];
        argmax_update(best_val, best_idx, partial_vals[i], partial_idxs[i]);
    }

    argmax_block_reduce(best_val, best_idx, bad_flag, sh_vals, sh_idxs, sh_bad);

    if (threadIdx.x == 0u) {
        if (bad_flag != 0u) {
            if (reject_non_finite) {
                *out_idx = ARGMAX_INVALID_IDX;
            } else {
                argmax_exact_scan(src, n, out_idx);
            }
        } else {
            *out_idx = (best_idx == ARGMAX_INVALID_IDX) ? 0u : best_idx;
        }
    }
}

// ── Two-stage 8-bit ordered-float radix Top-K (m in 1..=193) ────────────────
//
// Output packing (`out_packed`):
//   out_packed[0]             = bad_flag (1 if any element in [0, n) is non-finite)
//   out_packed[1 + 2 * j]     = __float_as_uint(val_j)
//   out_packed[2 + 2 * j]     = idx_j
// Exact IEEE-754 order on finite floats with -0.0f canonicalized to +0.0f.

#define TOPK_BLOCK_SIZE 256u
#define TOPK_NUM_WARPS (TOPK_BLOCK_SIZE / 32u)

static __device__ __forceinline__ uint32_t topk_float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __device__ __forceinline__ void topk_select_bucket(
    const uint32_t *sh_hist,
    uint32_t rem,
    uint32_t *sh_warp_totals,
    uint32_t &sh_chosen_bucket,
    uint32_t &sh_strictly_above
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    const uint32_t c = sh_hist[255u - tid];
    uint32_t wsum = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wsum, off);
        if (lane >= (uint32_t)off) {
            wsum += v;
        }
    }
    if (lane == 31u) {
        sh_warp_totals[warp] = wsum;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wt = (lane < TOPK_NUM_WARPS) ? sh_warp_totals[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < TOPK_NUM_WARPS; off <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= (uint32_t)off) {
                wt += v;
            }
        }
        if (lane < TOPK_NUM_WARPS) {
            sh_warp_totals[lane] = wt;
        }
    }
    __syncthreads();

    const uint32_t warp_prefix = (warp == 0u) ? 0u : sh_warp_totals[warp - 1u];
    const uint32_t incl = warp_prefix + wsum;
    const uint32_t excl = incl - c;
    if (excl < rem && incl >= rem) {
        sh_chosen_bucket = 255u - tid;
        sh_strictly_above = excl;
    }
    __syncthreads();
}

static __device__ __forceinline__ void topk_hist_pass(
    const float *src,
    uint32_t start,
    uint32_t end,
    bool vec4,
    uint32_t prefix,
    uint32_t mask,
    uint32_t shift,
    uint32_t *sh_hist
) {
    const uint32_t tid = threadIdx.x;
    sh_hist[tid] = 0u;
    __syncthreads();

    if (vec4) {
        const uint32_t len = end - start;
        const uint32_t n4 = len >> 2;
        const float4 *src4 = reinterpret_cast<const float4 *>(src + start);
        for (uint32_t i4 = tid; i4 < n4; i4 += TOPK_BLOCK_SIZE) {
            const float4 v4 = src4[i4];
            const uint32_t k0 = topk_float_to_ordered_u32(v4.x);
            const uint32_t k1 = topk_float_to_ordered_u32(v4.y);
            const uint32_t k2 = topk_float_to_ordered_u32(v4.z);
            const uint32_t k3 = topk_float_to_ordered_u32(v4.w);
            if ((k0 & mask) == prefix) atomicAdd(&sh_hist[(k0 >> shift) & 0xFFu], 1u);
            if ((k1 & mask) == prefix) atomicAdd(&sh_hist[(k1 >> shift) & 0xFFu], 1u);
            if ((k2 & mask) == prefix) atomicAdd(&sh_hist[(k2 >> shift) & 0xFFu], 1u);
            if ((k3 & mask) == prefix) atomicAdd(&sh_hist[(k3 >> shift) & 0xFFu], 1u);
        }
        for (uint32_t i = start + (n4 << 2) + tid; i < end; i += TOPK_BLOCK_SIZE) {
            const uint32_t k = topk_float_to_ordered_u32(src[i]);
            if ((k & mask) == prefix) atomicAdd(&sh_hist[(k >> shift) & 0xFFu], 1u);
        }
    } else {
        for (uint32_t i = start + tid; i < end; i += TOPK_BLOCK_SIZE) {
            const uint32_t k = topk_float_to_ordered_u32(src[i]);
            if ((k & mask) == prefix) atomicAdd(&sh_hist[(k >> shift) & 0xFFu], 1u);
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ void topk_store_pair(
    float val,
    uint32_t idx,
    uint32_t pos,
    bool single_block,
    float *partial_vals,
    uint32_t *partial_idxs,
    uint32_t *out_packed,
    uint32_t base
) {
    if (single_block) {
        out_packed[1u + 2u * pos] = __float_as_uint(val);
        out_packed[2u + 2u * pos] = idx;
    } else {
        partial_vals[base + pos] = val;
        partial_idxs[base + pos] = idx;
    }
}

extern "C" __global__ void topk_f32_stage1(
    const float *src,
    float *partial_vals,
    uint32_t *partial_idxs,
    uint32_t *partial_flags,
    uint32_t *out_packed,
    const uint32_t n,
    const uint32_t m
) {
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_warp_totals[TOPK_NUM_WARPS];
    __shared__ uint32_t sh_chosen_bucket;
    __shared__ uint32_t sh_strictly_above;
    __shared__ uint32_t sh_bad;
    __shared__ uint32_t sh_gt_pos;
    __shared__ uint32_t sh_eq_pos;

    const uint32_t tid = threadIdx.x;
    const bool single_block = (gridDim.x == 1u);
    const uint32_t chunk = (((n + gridDim.x - 1u) / gridDim.x) + 3u) & ~3u;
    const uint32_t raw_start = blockIdx.x * chunk;
    const uint32_t start = (raw_start < n) ? raw_start : n;
    const uint32_t end = (start + chunk < n) ? (start + chunk) : n;
    const uint32_t block_count = end - start;
    const uint32_t base = blockIdx.x * m;

    if (tid == 0u) {
        sh_bad = 0u;
    }
    __syncthreads();

    // Small or empty block: bypass radix select and emit directly (padded when multi-block).
    if (block_count <= m) {
        uint32_t local_bad = 0u;
        for (uint32_t i = tid; i < block_count; i += TOPK_BLOCK_SIZE) {
            if (!isfinite(src[start + i])) {
                local_bad = 1u;
            }
        }
        if (local_bad != 0u) {
            atomicOr(&sh_bad, 1u);
        }
        __syncthreads();

        if (single_block) {
            if (tid == 0u) {
                out_packed[0] = sh_bad;
            }
            if (sh_bad == 0u) {
                for (uint32_t i = tid; i < block_count; i += TOPK_BLOCK_SIZE) {
                    out_packed[1u + 2u * i] = __float_as_uint(src[start + i]);
                    out_packed[2u + 2u * i] = start + i;
                }
            }
        } else {
            if (tid == 0u) {
                partial_flags[blockIdx.x] = sh_bad;
            }
            if (sh_bad == 0u) {
                for (uint32_t i = tid; i < m; i += TOPK_BLOCK_SIZE) {
                    if (i < block_count) {
                        partial_vals[base + i] = src[start + i];
                        partial_idxs[base + i] = start + i;
                    } else {
                        partial_vals[base + i] = -INFINITY;
                        partial_idxs[base + i] = ARGMAX_INVALID_IDX;
                    }
                }
            }
        }
        return;
    }

    const bool vec4 = (((reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) && (block_count >= 4u);

    // Pass 0 (bits 24..31) fused with full finite check.
    sh_hist[tid] = 0u;
    __syncthreads();

    uint32_t local_bad = 0u;
    if (vec4) {
        const uint32_t n4 = block_count >> 2;
        const float4 *src4 = reinterpret_cast<const float4 *>(src + start);
        for (uint32_t i4 = tid; i4 < n4; i4 += TOPK_BLOCK_SIZE) {
            const float4 v4 = src4[i4];
            if (isfinite(v4.x)) atomicAdd(&sh_hist[topk_float_to_ordered_u32(v4.x) >> 24], 1u); else local_bad = 1u;
            if (isfinite(v4.y)) atomicAdd(&sh_hist[topk_float_to_ordered_u32(v4.y) >> 24], 1u); else local_bad = 1u;
            if (isfinite(v4.z)) atomicAdd(&sh_hist[topk_float_to_ordered_u32(v4.z) >> 24], 1u); else local_bad = 1u;
            if (isfinite(v4.w)) atomicAdd(&sh_hist[topk_float_to_ordered_u32(v4.w) >> 24], 1u); else local_bad = 1u;
        }
        for (uint32_t i = start + (n4 << 2) + tid; i < end; i += TOPK_BLOCK_SIZE) {
            const float v = src[i];
            if (isfinite(v)) atomicAdd(&sh_hist[topk_float_to_ordered_u32(v) >> 24], 1u); else local_bad = 1u;
        }
    } else {
        for (uint32_t i = start + tid; i < end; i += TOPK_BLOCK_SIZE) {
            const float v = src[i];
            if (isfinite(v)) atomicAdd(&sh_hist[topk_float_to_ordered_u32(v) >> 24], 1u); else local_bad = 1u;
        }
    }
    if (local_bad != 0u) {
        atomicOr(&sh_bad, 1u);
    }
    __syncthreads();

    if (sh_bad != 0u) {
        if (tid == 0u) {
            if (single_block) {
                out_packed[0] = 1u;
            } else {
                partial_flags[blockIdx.x] = 1u;
            }
        }
        return;
    }

    uint32_t rem = m;
    topk_select_bucket(sh_hist, rem, sh_warp_totals, sh_chosen_bucket, sh_strictly_above);
    uint32_t prefix = sh_chosen_bucket << 24;
    uint32_t total_gt = sh_strictly_above;
    rem -= sh_strictly_above;

    // Passes 1, 2, 3 (bits 16..23, 8..15, 0..7).
    topk_hist_pass(src, start, end, vec4, prefix, 0xFF000000u, 16u, sh_hist);
    topk_select_bucket(sh_hist, rem, sh_warp_totals, sh_chosen_bucket, sh_strictly_above);
    prefix |= sh_chosen_bucket << 16;
    total_gt += sh_strictly_above;
    rem -= sh_strictly_above;

    topk_hist_pass(src, start, end, vec4, prefix, 0xFFFF0000u, 8u, sh_hist);
    topk_select_bucket(sh_hist, rem, sh_warp_totals, sh_chosen_bucket, sh_strictly_above);
    prefix |= sh_chosen_bucket << 8;
    total_gt += sh_strictly_above;
    rem -= sh_strictly_above;

    topk_hist_pass(src, start, end, vec4, prefix, 0xFFFFFF00u, 0u, sh_hist);
    topk_select_bucket(sh_hist, rem, sh_warp_totals, sh_chosen_bucket, sh_strictly_above);
    const uint32_t thresh = prefix | sh_chosen_bucket;
    total_gt += sh_strictly_above;
    const uint32_t eq_limit = m - total_gt;

    // Pass 4: gather all > thresh and the first eq_limit == thresh elements.
    if (tid == 0u) {
        sh_gt_pos = 0u;
        sh_eq_pos = 0u;
        if (single_block) {
            out_packed[0] = 0u;
        } else {
            partial_flags[blockIdx.x] = 0u;
        }
    }
    __syncthreads();

    if (vec4) {
        const uint32_t n4 = block_count >> 2;
        const float4 *src4 = reinterpret_cast<const float4 *>(src + start);
        for (uint32_t i4 = tid; i4 < n4; i4 += TOPK_BLOCK_SIZE) {
            const float4 v4 = src4[i4];
            const uint32_t b = start + (i4 << 2);
            const float vals[4] = { v4.x, v4.y, v4.z, v4.w };
            #pragma unroll
            for (int lane_i = 0; lane_i < 4; ++lane_i) {
                const float v = vals[lane_i];
                const uint32_t k = topk_float_to_ordered_u32(v);
                if (k > thresh) {
                    const uint32_t pos = atomicAdd(&sh_gt_pos, 1u);
                    topk_store_pair(v, b + (uint32_t)lane_i, pos, single_block, partial_vals, partial_idxs, out_packed, base);
                } else if (k == thresh) {
                    const uint32_t eq_pos = atomicAdd(&sh_eq_pos, 1u);
                    if (eq_pos < eq_limit) {
                        topk_store_pair(v, b + (uint32_t)lane_i, total_gt + eq_pos, single_block, partial_vals, partial_idxs, out_packed, base);
                    }
                }
            }
        }
        for (uint32_t i = start + (n4 << 2) + tid; i < end; i += TOPK_BLOCK_SIZE) {
            const float v = src[i];
            const uint32_t k = topk_float_to_ordered_u32(v);
            if (k > thresh) {
                const uint32_t pos = atomicAdd(&sh_gt_pos, 1u);
                topk_store_pair(v, i, pos, single_block, partial_vals, partial_idxs, out_packed, base);
            } else if (k == thresh) {
                const uint32_t eq_pos = atomicAdd(&sh_eq_pos, 1u);
                if (eq_pos < eq_limit) {
                    topk_store_pair(v, i, total_gt + eq_pos, single_block, partial_vals, partial_idxs, out_packed, base);
                }
            }
        }
    } else {
        for (uint32_t i = start + tid; i < end; i += TOPK_BLOCK_SIZE) {
            const float v = src[i];
            const uint32_t k = topk_float_to_ordered_u32(v);
            if (k > thresh) {
                const uint32_t pos = atomicAdd(&sh_gt_pos, 1u);
                topk_store_pair(v, i, pos, single_block, partial_vals, partial_idxs, out_packed, base);
            } else if (k == thresh) {
                const uint32_t eq_pos = atomicAdd(&sh_eq_pos, 1u);
                if (eq_pos < eq_limit) {
                    topk_store_pair(v, i, total_gt + eq_pos, single_block, partial_vals, partial_idxs, out_packed, base);
                }
            }
        }
    }
}

static __device__ __forceinline__ void topk_stage2_hist_pass(
    const float *partial_vals,
    const uint32_t *partial_idxs,
    uint32_t total_items,
    uint32_t prefix,
    uint32_t mask,
    uint32_t shift,
    uint32_t *sh_hist
) {
    const uint32_t tid = threadIdx.x;
    sh_hist[tid] = 0u;
    __syncthreads();

    for (uint32_t i = tid; i < total_items; i += TOPK_BLOCK_SIZE) {
        if (partial_idxs[i] != ARGMAX_INVALID_IDX) {
            const uint32_t k = topk_float_to_ordered_u32(partial_vals[i]);
            if ((k & mask) == prefix) {
                atomicAdd(&sh_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
    }
    __syncthreads();
}

extern "C" __global__ void topk_f32_stage2(
    const float *partial_vals,
    const uint32_t *partial_idxs,
    const uint32_t *partial_flags,
    uint32_t *out_packed,
    const uint32_t num_blocks,
    const uint32_t m
) {
    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_warp_totals[TOPK_NUM_WARPS];
    __shared__ uint32_t sh_chosen_bucket;
    __shared__ uint32_t sh_strictly_above;
    __shared__ uint32_t sh_bad;
    __shared__ uint32_t sh_gt_pos;
    __shared__ uint32_t sh_eq_pos;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        sh_bad = 0u;
    }
    __syncthreads();

    uint32_t local_bad = 0u;
    for (uint32_t b = tid; b < num_blocks; b += TOPK_BLOCK_SIZE) {
        if (partial_flags[b] != 0u) {
            local_bad = 1u;
        }
    }
    if (local_bad != 0u) {
        atomicOr(&sh_bad, 1u);
    }
    __syncthreads();

    if (sh_bad != 0u) {
        if (tid == 0u) {
            out_packed[0] = 1u;
        }
        return;
    }

    const uint32_t total_items = num_blocks * m;

    // Pass 0 (bits 24..31).
    topk_stage2_hist_pass(partial_vals, partial_idxs, total_items, 0u, 0u, 24u, sh_hist);
    uint32_t rem = m;
    topk_select_bucket(sh_hist, rem, sh_warp_totals, sh_chosen_bucket, sh_strictly_above);
    uint32_t prefix = sh_chosen_bucket << 24;
    uint32_t total_gt = sh_strictly_above;
    rem -= sh_strictly_above;

    // Passes 1, 2, 3.
    topk_stage2_hist_pass(partial_vals, partial_idxs, total_items, prefix, 0xFF000000u, 16u, sh_hist);
    topk_select_bucket(sh_hist, rem, sh_warp_totals, sh_chosen_bucket, sh_strictly_above);
    prefix |= sh_chosen_bucket << 16;
    total_gt += sh_strictly_above;
    rem -= sh_strictly_above;

    topk_stage2_hist_pass(partial_vals, partial_idxs, total_items, prefix, 0xFFFF0000u, 8u, sh_hist);
    topk_select_bucket(sh_hist, rem, sh_warp_totals, sh_chosen_bucket, sh_strictly_above);
    prefix |= sh_chosen_bucket << 8;
    total_gt += sh_strictly_above;
    rem -= sh_strictly_above;

    topk_stage2_hist_pass(partial_vals, partial_idxs, total_items, prefix, 0xFFFFFF00u, 0u, sh_hist);
    topk_select_bucket(sh_hist, rem, sh_warp_totals, sh_chosen_bucket, sh_strictly_above);
    const uint32_t thresh = prefix | sh_chosen_bucket;
    total_gt += sh_strictly_above;
    const uint32_t eq_limit = m - total_gt;

    // Pass 4: gather final m pairs.
    if (tid == 0u) {
        sh_gt_pos = 0u;
        sh_eq_pos = 0u;
        out_packed[0] = 0u;
    }
    __syncthreads();

    for (uint32_t i = tid; i < total_items; i += TOPK_BLOCK_SIZE) {
        const uint32_t idx = partial_idxs[i];
        if (idx == ARGMAX_INVALID_IDX) {
            continue;
        }
        const float v = partial_vals[i];
        const uint32_t k = topk_float_to_ordered_u32(v);
        if (k > thresh) {
            const uint32_t pos = atomicAdd(&sh_gt_pos, 1u);
            out_packed[1u + 2u * pos] = __float_as_uint(v);
            out_packed[2u + 2u * pos] = idx;
        } else if (k == thresh) {
            const uint32_t eq_pos = atomicAdd(&sh_eq_pos, 1u);
            if (eq_pos < eq_limit) {
                const uint32_t pos = total_gt + eq_pos;
                out_packed[1u + 2u * pos] = __float_as_uint(v);
                out_packed[2u + 2u * pos] = idx;
            }
        }
    }
}
