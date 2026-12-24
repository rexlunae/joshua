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
