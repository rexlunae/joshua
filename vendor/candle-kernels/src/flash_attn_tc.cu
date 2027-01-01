#include "kv_utils.cuh"
#include <math.h>
#include <stdint.h>
#include <string.h>

// Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) online-softmax
// FlashAttention-2 causal GQA prefill kernel for SM >= 8.0 (Ampere, Ada, Hopper,
// Blackwell).
//
// Shapes (b == 1, contiguous; Q and out are f32, K and V are both f32, f16, or Q8):
//   q:   [1, n_head, seq_len, D]
//   k:   [1, n_kv,   cap,     D]   (reads rows 0..offset + seq_len; U8 codes + F32 scales for Q8)
//   v:   [1, n_kv,   cap,     D]   (reads rows 0..offset + seq_len; U8 codes + F32 scales for Q8)
//   out: [1, seq_len, n_head * D]
//
// Supported head dimensions: D in {64, 128, 256} (dk == dv == D).
// Causal mask: query row `q_pos` attends to keys `0..=offset + q_pos`.
//
// Design:
//   - grid  = (ceil(seq_len * rep / (WARPS * 16)), n_kv, 1), rep = n_head / n_kv
//   - block = (WARPS * 32, 1, 1)  (WARPS = 4 => 128 threads, BLOCK_M = 64 rows)
//   - Each warp owns 16 consecutive (q_pos, r) pairs packed with `r` varying
//     fastest, sharing the block's KV head and tight causal bounds.
//   - For D in {64, 128} (`KEEP_Q_IN_REGS = true`, BC = 64):
//       Q is staged once into XOR-swizzled shared memory as FP16, loaded into
//       warp-private MMA A-fragments via `ldmatrix.x4`, and kept in registers
//       across the entire KV loop (zero Q smem traffic per KV tile).
//       K and V tiles `[BC, D]` reuse the same smem region concurrently.
//       Dynamic smem: `max(BLOCK_M, 2 * BC) * D * sizeof(__half)`
//       (16 KiB for D=64, 32 KiB for D=128).
//   - For D == 256 (`KEEP_Q_IN_REGS = false`, BC = 32):
//       Keeping both `o[32][4]` (128 regs) and `q_frag[16][4]` (64 regs) plus
//       tiles/indices in registers risks spilling past the 255-reg ceiling, so Q
//       remains in XOR-swizzled FP16 smem (`64 * 256 * 2B = 32 KiB`) and is
//       loaded 16 columns at a time (`ldmatrix.x4`, 4 regs), while K and V
//       sequentially share one `[32, 256]` FP16 smem buffer (`16 KiB`), fitting
//       in the default 48 KiB dynamic smem budget with 0 register spills.
//   - K and V tiles `[BC, D]` are staged into XOR-swizzled FP16 shared memory
//     (`chunk ^ (row & 7)` on 16-byte chunks) for bank-conflict-free `ldmatrix`
//     (normal for K^T, `.trans` for V) and coalesced global loads (including
//     on-the-fly Q8 int8*scale dequantization into FP16 smem).
//   - Q·K^T scores, base-2 online softmax, and P fragment packing all stay in
//     registers: `mma.m16n8k16` accumulator layout matches two `m16n8k16` A
//     halves directly, needing only 2 intra-row warp shuffles (XOR 1, 2) and
//     zero shared memory roundtrips for S/P.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static constexpr float FATC_LOG2E = 1.44269504088896340736f;

static __device__ __forceinline__ uint32_t pack_h2_rn(float a, float b) {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    uint32_t bits;
    memcpy(&bits, &h2, sizeof(bits));
    return bits;
}

static __device__ __forceinline__ uint32_t pack_h2_clamped(float a, float b) {
    const __half2 h2 = __halves2half2(f32_to_kv<__half>(a), f32_to_kv<__half>(b));
    uint32_t bits;
    memcpy(&bits, &h2, sizeof(bits));
    return bits;
}

template <typename KV>
static __device__ __forceinline__ uint4 load_kv_chunk8(
    const KV *row_ptr,
    uint32_t chunk,
    bool aligned16);

template <>
__device__ __forceinline__ uint4 load_kv_chunk8<float>(
    const float *row_ptr,
    uint32_t chunk,
    bool aligned16) {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if (aligned16) {
        const float4 *p4 = reinterpret_cast<const float4 *>(row_ptr);
        const float4 a = p4[chunk * 2u];
        const float4 b = p4[chunk * 2u + 1u];
        v0 = a.x; v1 = a.y; v2 = a.z; v3 = a.w;
        v4 = b.x; v5 = b.y; v6 = b.z; v7 = b.w;
    } else {
        const float *p = row_ptr + chunk * 8u;
        v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
        v4 = p[4]; v5 = p[5]; v6 = p[6]; v7 = p[7];
    }
    return make_uint4(
        pack_h2_clamped(v0, v1),
        pack_h2_clamped(v2, v3),
        pack_h2_clamped(v4, v5),
        pack_h2_clamped(v6, v7));
}

template <>
__device__ __forceinline__ uint4 load_kv_chunk8<__half>(
    const __half *row_ptr,
    uint32_t chunk,
    bool aligned16) {
    if (aligned16) {
        return reinterpret_cast<const uint4 *>(row_ptr)[chunk];
    }
    const __half *p = row_ptr + chunk * 8u;
    __half tmp[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        tmp[i] = p[i];
    }
    uint4 out;
    memcpy(&out, tmp, sizeof(out));
    return out;
}

static __device__ __forceinline__ uint4 load_q8_chunk8(
    const uint8_t *row_codes,
    const float *row_scales,
    uint32_t chunk,
    bool aligned8) {
    uint32_t w0, w1;
    if (aligned8) {
        const uint2 raw = reinterpret_cast<const uint2 *>(row_codes)[chunk];
        w0 = raw.x;
        w1 = raw.y;
    } else {
        const uint8_t *p = row_codes + chunk * 8u;
        w0 = (uint32_t)p[0]
            | ((uint32_t)p[1] << 8)
            | ((uint32_t)p[2] << 16)
            | ((uint32_t)p[3] << 24);
        w1 = (uint32_t)p[4]
            | ((uint32_t)p[5] << 8)
            | ((uint32_t)p[6] << 16)
            | ((uint32_t)p[7] << 24);
    }
    // D is a multiple of 32 (64, 128, 192, or 256), so each 8-element chunk lies
    // completely inside a single 32-element Q8 block (`chunk >> 2`).
    const float s = row_scales[chunk >> 2];
    const float v0 = (float)(int8_t)(w0 & 0xffu) * s;
    const float v1 = (float)(int8_t)((w0 >> 8) & 0xffu) * s;
    const float v2 = (float)(int8_t)((w0 >> 16) & 0xffu) * s;
    const float v3 = (float)(int8_t)((w0 >> 24) & 0xffu) * s;
    const float v4 = (float)(int8_t)(w1 & 0xffu) * s;
    const float v5 = (float)(int8_t)((w1 >> 8) & 0xffu) * s;
    const float v6 = (float)(int8_t)((w1 >> 16) & 0xffu) * s;
    const float v7 = (float)(int8_t)((w1 >> 24) & 0xffu) * s;
    return make_uint4(
        pack_h2_clamped(v0, v1),
        pack_h2_clamped(v2, v3),
        pack_h2_clamped(v4, v5),
        pack_h2_clamped(v6, v7));
}

template <typename KV, int DK, int DV>
struct KvTcDenseLoader {
    static constexpr bool UNROLL_FULL = (sizeof(KV) == 2);

    const KV *k_base;
    const KV *v_base;
    bool k_aligned16;
    bool v_aligned16;

    __device__ __forceinline__ KvTcDenseLoader(
        const KV *k,
        const KV *v,
        uint32_t kv,
        size_t cap_sz) {
        k_base = k + (size_t)kv * cap_sz * (size_t)DK;
        v_base = v + (size_t)kv * cap_sz * (size_t)DV;
        k_aligned16 = ((((uintptr_t)k_base) & 15u) == 0u);
        v_aligned16 = ((((uintptr_t)v_base) & 15u) == 0u);
    }

    __device__ __forceinline__ uint4 load_k(uint32_t kv_pos, uint32_t chunk) const {
        return load_kv_chunk8<KV>(k_base + (size_t)kv_pos * (size_t)DK, chunk, k_aligned16);
    }

    __device__ __forceinline__ uint4 load_v(uint32_t kv_pos, uint32_t chunk) const {
        return load_kv_chunk8<KV>(v_base + (size_t)kv_pos * (size_t)DV, chunk, v_aligned16);
    }
};

template <int DK, int DV>
struct KvTcQ8Loader {
    static constexpr bool UNROLL_FULL = false;
    static constexpr size_t NB_K = (size_t)(DK / 32);
    static constexpr size_t NB_V = (size_t)(DV / 32);

    const uint8_t *k_base;
    const float *ks_base;
    const uint8_t *v_base;
    const float *vs_base;
    bool k_aligned8;
    bool v_aligned8;

    __device__ __forceinline__ KvTcQ8Loader(
        const uint8_t *k_codes,
        const float *k_scales,
        const uint8_t *v_codes,
        const float *v_scales,
        uint32_t kv,
        size_t cap_sz) {
        k_base = k_codes + (size_t)kv * cap_sz * (size_t)DK;
        ks_base = k_scales + (size_t)kv * cap_sz * NB_K;
        v_base = v_codes + (size_t)kv * cap_sz * (size_t)DV;
        vs_base = v_scales + (size_t)kv * cap_sz * NB_V;
        k_aligned8 = ((((uintptr_t)k_base) & 7u) == 0u);
        v_aligned8 = ((((uintptr_t)v_base) & 7u) == 0u);
    }

    __device__ __forceinline__ uint4 load_k(uint32_t kv_pos, uint32_t chunk) const {
        return load_q8_chunk8(
            k_base + (size_t)kv_pos * (size_t)DK,
            ks_base + (size_t)kv_pos * NB_K,
            chunk,
            k_aligned8);
    }

    __device__ __forceinline__ uint4 load_v(uint32_t kv_pos, uint32_t chunk) const {
        return load_q8_chunk8(
            v_base + (size_t)kv_pos * (size_t)DV,
            vs_base + (size_t)kv_pos * NB_V,
            chunk,
            v_aligned8);
    }
};

static __device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0,
    uint32_t &r1,
    uint32_t &r2,
    uint32_t &r3,
    const void *smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

static __device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t &r0,
    uint32_t &r1,
    uint32_t &r2,
    uint32_t &r3,
    const void *smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

static __device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float d[4],
    const uint32_t a[4],
    uint32_t b0,
    uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1));
}

template <typename Loader, int DK, int DV, int WARPS, int BC, bool KEEP_Q_IN_REGS>
static __device__ __forceinline__ void flash_attn_tc_prefill_core(
    const float * __restrict__ q,
    const Loader &loader,
    float * __restrict__ out,
    size_t n_head_sz,
    size_t n_kv_sz,
    size_t seq_len_sz,
    size_t offset_sz,
    float scale) {
    static_assert((DK == 64 && DV == 64) || (DK == 128 && DV == 128)
        || (DK == 256 && DV == 256) || (DK == 192 && DV == 128),
        "(DK, DV) must be (64,64), (128,128), (256,256), or (192,128)");
    static_assert(BC % 16 == 0, "BC must be a multiple of 16");

    extern __shared__ uint4 smem_u4[];

    constexpr int BLOCK_THREADS = WARPS * 32;
    constexpr int BLOCK_M = WARPS * 16;
    constexpr int K_CHUNKS_PER_ROW = DK / 8;      // 8, 16, 24, or 32 (multiple of 8)
    constexpr int V_CHUNKS_PER_ROW = DV / 8;      // 8, 16, or 32 (multiple of 8)
    constexpr bool K_ROW_DIVIDES = (BLOCK_THREADS % K_CHUNKS_PER_ROW) == 0;
    constexpr bool V_ROW_DIVIDES = (BLOCK_THREADS % V_CHUNKS_PER_ROW) == 0;
    constexpr int K_ROWS_PER_ITER = K_ROW_DIVIDES ? (BLOCK_THREADS / K_CHUNKS_PER_ROW) : 1;
    constexpr int V_ROWS_PER_ITER = V_ROW_DIVIDES ? (BLOCK_THREADS / V_CHUNKS_PER_ROW) : 1;
    constexpr int K_TILES = DK / 16;              // 4, 8, 12, or 16
    constexpr int V_TILES = DV / 16;              // 4, 8, or 16
    constexpr int N_TILES = BC / 8;               // number of 16x8 S tiles
    constexpr int P_TILES = BC / 16;              // number of 16x16 P tiles
    constexpr int D_TILES = DV / 8;               // number of 16x8 O tiles

    const uint32_t n_head = (uint32_t)n_head_sz;
    const uint32_t n_kv = (uint32_t)n_kv_sz;
    const uint32_t seq_len = (uint32_t)seq_len_sz;
    const uint32_t offset = (uint32_t)offset_sz;

    const uint32_t rep = n_head / n_kv;
    const uint32_t kv = (uint32_t)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;               // 0..7
    const int tid_in_group = lane & 3;            // 0..3

    const uint32_t total_qr = seq_len * rep;
    const uint32_t block_idx_0 = (uint32_t)blockIdx.x * (uint32_t)BLOCK_M;
    if (block_idx_0 >= total_qr) {
        return;
    }
    const uint32_t block_idx_last_raw = block_idx_0 + (uint32_t)BLOCK_M - 1u;
    const uint32_t block_idx_last =
        block_idx_last_raw < total_qr ? block_idx_last_raw : (total_qr - 1u);
    const uint32_t block_max_k = offset + (block_idx_last / rep);

    const uint32_t warp_idx_0 = block_idx_0 + (uint32_t)(warp_id * 16);
    const bool warp_active = warp_idx_0 < total_qr;
    const uint32_t warp_idx_last_raw = warp_idx_0 + 15u;
    const uint32_t warp_idx_last =
        warp_idx_last_raw < total_qr ? warp_idx_last_raw : (total_qr - 1u);
    const uint32_t warp_min_k = warp_active ? (offset + (warp_idx_0 / rep)) : 0u;
    const uint32_t warp_max_k = warp_active ? (offset + (warp_idx_last / rep)) : 0u;

    const uint32_t idx0 = warp_idx_0 + (uint32_t)group_id;
    const uint32_t idx1 = warp_idx_0 + (uint32_t)(group_id + 8);
    const bool valid0 = idx0 < total_qr;
    const bool valid1 = idx1 < total_qr;
    const int32_t max_k0 = valid0 ? (int32_t)(offset + (idx0 / rep)) : -1;
    const int32_t max_k1 = valid1 ? (int32_t)(offset + (idx1 / rep)) : -1;

    const bool q_aligned16 = ((((uintptr_t)q) & 15u) == 0u);

    const int k_tid_row = K_ROW_DIVIDES ? (tid / K_CHUNKS_PER_ROW) : 0;
    const int k_tid_chunk = K_ROW_DIVIDES ? (tid & (K_CHUNKS_PER_ROW - 1)) : 0;
    const int v_tid_row = V_ROW_DIVIDES ? (tid / V_CHUNKS_PER_ROW) : 0;
    const int v_tid_chunk = V_ROW_DIVIDES ? (tid & (V_CHUNKS_PER_ROW - 1)) : 0;

    // Stage Q[block_idx_0..block_idx_0+BLOCK_M, 0..DK] into XOR-swizzled FP16 smem.
    uint4 *s_q = smem_u4;
    if constexpr (K_ROW_DIVIDES) {
        if constexpr (KEEP_Q_IN_REGS) {
            #pragma unroll
            for (int r = k_tid_row; r < BLOCK_M; r += K_ROWS_PER_ITER) {
                const uint32_t idx = block_idx_0 + (uint32_t)r;
                const int swiz_chunk = k_tid_chunk ^ (r & 7);
                uint4 *dst = s_q + r * K_CHUNKS_PER_ROW + swiz_chunk;
                if (idx < total_qr) {
                    const uint32_t qp = idx / rep;
                    const uint32_t rr = idx % rep;
                    const uint32_t h = kv * rep + rr;
                    const float *q_row = q + ((size_t)h * seq_len_sz + (size_t)qp) * (size_t)DK;
                    *dst = load_kv_chunk8<float>(q_row, (uint32_t)k_tid_chunk, q_aligned16);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            #pragma unroll 1
            for (int r = k_tid_row; r < BLOCK_M; r += K_ROWS_PER_ITER) {
                const uint32_t idx = block_idx_0 + (uint32_t)r;
                const int swiz_chunk = k_tid_chunk ^ (r & 7);
                uint4 *dst = s_q + r * K_CHUNKS_PER_ROW + swiz_chunk;
                if (idx < total_qr) {
                    const uint32_t qp = idx / rep;
                    const uint32_t rr = idx % rep;
                    const uint32_t h = kv * rep + rr;
                    const float *q_row = q + ((size_t)h * seq_len_sz + (size_t)qp) * (size_t)DK;
                    *dst = load_kv_chunk8<float>(q_row, (uint32_t)k_tid_chunk, q_aligned16);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    } else {
        constexpr int TOTAL_Q_CHUNKS = BLOCK_M * K_CHUNKS_PER_ROW;
        #pragma unroll 1
        for (int c = tid; c < TOTAL_Q_CHUNKS; c += BLOCK_THREADS) {
            const int r = c / K_CHUNKS_PER_ROW;
            const int chunk = c - r * K_CHUNKS_PER_ROW;
            const uint32_t idx = block_idx_0 + (uint32_t)r;
            const int swiz_chunk = chunk ^ (r & 7);
            uint4 *dst = s_q + r * K_CHUNKS_PER_ROW + swiz_chunk;
            if (idx < total_qr) {
                const uint32_t qp = idx / rep;
                const uint32_t rr = idx % rep;
                const uint32_t h = kv * rep + rr;
                const float *q_row = q + ((size_t)h * seq_len_sz + (size_t)qp) * (size_t)DK;
                *dst = load_kv_chunk8<float>(q_row, (uint32_t)chunk, q_aligned16);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    const int q_ld_row = warp_id * 16 + (lane & 15);
    const int q_ld_half = lane >> 4;

    // When KEEP_Q_IN_REGS is true (D=64, D=128, MLA 192/128), load warp's [16, DK] Q slice
    // into registers once and reuse s_q's smem for K and V tiles. When false (D=256),
    // keep s_q in smem and stream K then V through a shared [BC, DK] smem tile.
    uint32_t q_frag[KEEP_Q_IN_REGS ? K_TILES : 1][4];
    if constexpr (KEEP_Q_IN_REGS) {
        #pragma unroll
        for (int kt = 0; kt < K_TILES; ++kt) {
            const int chunk = kt * 2 + q_ld_half;
            const int swiz_chunk = chunk ^ (q_ld_row & 7);
            ldmatrix_x4(
                q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                s_q + q_ld_row * K_CHUNKS_PER_ROW + swiz_chunk);
        }
        __syncthreads();
    }

    uint4 *s_k = KEEP_Q_IN_REGS ? smem_u4 : (smem_u4 + BLOCK_M * K_CHUNKS_PER_ROW);
    uint4 *s_v = KEEP_Q_IN_REGS ? (smem_u4 + BC * K_CHUNKS_PER_ROW) : s_k;

    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.f;
    float l1 = 0.f;
    float o[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o[dt][0] = 0.f;
        o[dt][1] = 0.f;
        o[dt][2] = 0.f;
        o[dt][3] = 0.f;
    }

    const float scale_log2 = scale * FATC_LOG2E;
    const int k_ld_m = lane >> 3;                 // 0..3
    const int k_ld_row_off = (k_ld_m >> 1) * 8 + (lane & 7);
    const int k_ld_chunk_off = k_ld_m & 1;
    const int v_ld_row_off = lane & 15;
    const int v_ld_chunk_off = lane >> 4;

    for (uint32_t kv_start = 0u; kv_start <= block_max_k; kv_start += (uint32_t)BC) {
        const uint32_t rem = block_max_k + 1u - kv_start;
        const int tile_len = rem < (uint32_t)BC ? (int)rem : BC;

        if constexpr (KEEP_Q_IN_REGS) {
            // Cooperatively load K [kv_start..kv_start+tile_len, 0..DK] and
            // V [kv_start..kv_start+tile_len, 0..DV] as FP16.
            // Preserve the exact fused row loop when DK == DV and K_ROW_DIVIDES
            // so existing d64/d128 codegen and register counts stay unchanged.
            if constexpr (DK == DV && K_ROW_DIVIDES) {
                if (tile_len == BC) {
                    if constexpr (Loader::UNROLL_FULL) {
                        #pragma unroll
                        for (int row = k_tid_row; row < BC; row += K_ROWS_PER_ITER) {
                            const uint32_t kv_pos = kv_start + (uint32_t)row;
                            const int swiz_chunk = k_tid_chunk ^ (row & 7);
                            s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)k_tid_chunk);
                            s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)k_tid_chunk);
                        }
                    } else {
                        #pragma unroll 1
                        for (int row = k_tid_row; row < BC; row += K_ROWS_PER_ITER) {
                            const uint32_t kv_pos = kv_start + (uint32_t)row;
                            const int swiz_chunk = k_tid_chunk ^ (row & 7);
                            s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)k_tid_chunk);
                            s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)k_tid_chunk);
                        }
                    }
                } else {
                    #pragma unroll 1
                    for (int row = k_tid_row; row < BC; row += K_ROWS_PER_ITER) {
                        const int swiz_chunk = k_tid_chunk ^ (row & 7);
                        if (row < tile_len) {
                            const uint32_t kv_pos = kv_start + (uint32_t)row;
                            s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)k_tid_chunk);
                            s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)k_tid_chunk);
                        } else {
                            s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                            s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            } else {
                // Separate K and V staging for asymmetric shapes (e.g. MLA DK=192, DV=128).
                if constexpr (K_ROW_DIVIDES) {
                    if (tile_len == BC) {
                        if constexpr (Loader::UNROLL_FULL) {
                            #pragma unroll
                            for (int row = k_tid_row; row < BC; row += K_ROWS_PER_ITER) {
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                const int swiz_chunk = k_tid_chunk ^ (row & 7);
                                s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)k_tid_chunk);
                            }
                        } else {
                            #pragma unroll 1
                            for (int row = k_tid_row; row < BC; row += K_ROWS_PER_ITER) {
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                const int swiz_chunk = k_tid_chunk ^ (row & 7);
                                s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)k_tid_chunk);
                            }
                        }
                    } else {
                        #pragma unroll 1
                        for (int row = k_tid_row; row < BC; row += K_ROWS_PER_ITER) {
                            const int swiz_chunk = k_tid_chunk ^ (row & 7);
                            if (row < tile_len) {
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)k_tid_chunk);
                            } else {
                                s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                } else {
                    constexpr int TOTAL_K_CHUNKS = BC * K_CHUNKS_PER_ROW;
                    if (tile_len == BC) {
                        if constexpr (Loader::UNROLL_FULL) {
                            #pragma unroll
                            for (int c = tid; c < TOTAL_K_CHUNKS; c += BLOCK_THREADS) {
                                const int row = c / K_CHUNKS_PER_ROW;
                                const int chunk = c - row * K_CHUNKS_PER_ROW;
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                const int swiz_chunk = chunk ^ (row & 7);
                                s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)chunk);
                            }
                        } else {
                            #pragma unroll 1
                            for (int c = tid; c < TOTAL_K_CHUNKS; c += BLOCK_THREADS) {
                                const int row = c / K_CHUNKS_PER_ROW;
                                const int chunk = c - row * K_CHUNKS_PER_ROW;
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                const int swiz_chunk = chunk ^ (row & 7);
                                s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)chunk);
                            }
                        }
                    } else {
                        #pragma unroll 1
                        for (int c = tid; c < TOTAL_K_CHUNKS; c += BLOCK_THREADS) {
                            const int row = c / K_CHUNKS_PER_ROW;
                            const int chunk = c - row * K_CHUNKS_PER_ROW;
                            const int swiz_chunk = chunk ^ (row & 7);
                            if (row < tile_len) {
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)chunk);
                            } else {
                                s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                }
                if constexpr (V_ROW_DIVIDES) {
                    if (tile_len == BC) {
                        if constexpr (Loader::UNROLL_FULL) {
                            #pragma unroll
                            for (int row = v_tid_row; row < BC; row += V_ROWS_PER_ITER) {
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                const int swiz_chunk = v_tid_chunk ^ (row & 7);
                                s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)v_tid_chunk);
                            }
                        } else {
                            #pragma unroll 1
                            for (int row = v_tid_row; row < BC; row += V_ROWS_PER_ITER) {
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                const int swiz_chunk = v_tid_chunk ^ (row & 7);
                                s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)v_tid_chunk);
                            }
                        }
                    } else {
                        #pragma unroll 1
                        for (int row = v_tid_row; row < BC; row += V_ROWS_PER_ITER) {
                            const int swiz_chunk = v_tid_chunk ^ (row & 7);
                            if (row < tile_len) {
                                const uint32_t kv_pos = kv_start + (uint32_t)row;
                                s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)v_tid_chunk);
                            } else {
                                s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                } else {
                    constexpr int TOTAL_V_CHUNKS = BC * V_CHUNKS_PER_ROW;
                    #pragma unroll 1
                    for (int c = tid; c < TOTAL_V_CHUNKS; c += BLOCK_THREADS) {
                        const int row = c / V_CHUNKS_PER_ROW;
                        const int chunk = c - row * V_CHUNKS_PER_ROW;
                        const int swiz_chunk = chunk ^ (row & 7);
                        if (row < tile_len) {
                            const uint32_t kv_pos = kv_start + (uint32_t)row;
                            s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)chunk);
                        } else {
                            s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            }
        } else {
            // Stage K tile only into shared s_k/s_v buffer.
            if constexpr (K_ROW_DIVIDES) {
                if (tile_len == BC) {
                    #pragma unroll 1
                    for (int row = k_tid_row; row < BC; row += K_ROWS_PER_ITER) {
                        const uint32_t kv_pos = kv_start + (uint32_t)row;
                        const int swiz_chunk = k_tid_chunk ^ (row & 7);
                        s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)k_tid_chunk);
                    }
                } else {
                    #pragma unroll 1
                    for (int row = k_tid_row; row < BC; row += K_ROWS_PER_ITER) {
                        const int swiz_chunk = k_tid_chunk ^ (row & 7);
                        if (row < tile_len) {
                            const uint32_t kv_pos = kv_start + (uint32_t)row;
                            s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)k_tid_chunk);
                        } else {
                            s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            } else {
                constexpr int TOTAL_K_CHUNKS = BC * K_CHUNKS_PER_ROW;
                #pragma unroll 1
                for (int c = tid; c < TOTAL_K_CHUNKS; c += BLOCK_THREADS) {
                    const int row = c / K_CHUNKS_PER_ROW;
                    const int chunk = c - row * K_CHUNKS_PER_ROW;
                    const int swiz_chunk = chunk ^ (row & 7);
                    if (row < tile_len) {
                        const uint32_t kv_pos = kv_start + (uint32_t)row;
                        s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = loader.load_k(kv_pos, (uint32_t)chunk);
                    } else {
                        s_k[row * K_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }

        __syncthreads();

        uint32_t p_frag[P_TILES][4];

        if (warp_active && kv_start <= warp_max_k) {
            // 1) S = Q · K^T  ([16, D] x [BC, D]^T -> [16, BC] in F32 registers)
            float s[N_TILES][4];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                s[nt][0] = 0.f;
                s[nt][1] = 0.f;
                s[nt][2] = 0.f;
                s[nt][3] = 0.f;
            }

            if constexpr (KEEP_Q_IN_REGS) {
                #pragma unroll
                for (int kt = 0; kt < K_TILES; ++kt) {
                    #pragma unroll
                    for (int np = 0; np < P_TILES; ++np) {
                        const int k_row = np * 16 + k_ld_row_off;
                        const int k_chunk = kt * 2 + k_ld_chunk_off;
                        const int swiz_chunk = k_chunk ^ (k_row & 7);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(
                            b0, b1, b2, b3,
                            s_k + k_row * K_CHUNKS_PER_ROW + swiz_chunk);
                        mma_m16n8k16_f32_f16(s[np * 2 + 0], q_frag[kt], b0, b1);
                        mma_m16n8k16_f32_f16(s[np * 2 + 1], q_frag[kt], b2, b3);
                    }
                }
            } else {
                #pragma unroll 1
                for (int kt = 0; kt < K_TILES; ++kt) {
                    const int q_chunk = kt * 2 + q_ld_half;
                    const int q_swiz = q_chunk ^ (q_ld_row & 7);
                    uint32_t qf[4];
                    ldmatrix_x4(
                        qf[0], qf[1], qf[2], qf[3],
                        s_q + q_ld_row * K_CHUNKS_PER_ROW + q_swiz);
                    #pragma unroll
                    for (int np = 0; np < P_TILES; ++np) {
                        const int k_row = np * 16 + k_ld_row_off;
                        const int k_chunk = kt * 2 + k_ld_chunk_off;
                        const int swiz_chunk = k_chunk ^ (k_row & 7);
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(
                            b0, b1, b2, b3,
                            s_k + k_row * K_CHUNKS_PER_ROW + swiz_chunk);
                        mma_m16n8k16_f32_f16(s[np * 2 + 0], qf, b0, b1);
                        mma_m16n8k16_f32_f16(s[np * 2 + 1], qf, b2, b3);
                    }
                }
            }

            // 2) Scale to log2 space + causal mask + online softmax in registers.
            const bool need_mask =
                (kv_start + (uint32_t)(BC - 1) > warp_min_k) || (tile_len < BC);

            float tile_m0 = -INFINITY;
            float tile_m1 = -INFINITY;

            if (need_mask) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int32_t col0 = (int32_t)(kv_start + (uint32_t)(nt * 8 + tid_in_group * 2));
                    const int32_t col1 = col0 + 1;
                    float s0 = s[nt][0] * scale_log2;
                    float s1 = s[nt][1] * scale_log2;
                    float s2 = s[nt][2] * scale_log2;
                    float s3 = s[nt][3] * scale_log2;
                    if (col0 > max_k0) s0 = -INFINITY;
                    if (col1 > max_k0) s1 = -INFINITY;
                    if (col0 > max_k1) s2 = -INFINITY;
                    if (col1 > max_k1) s3 = -INFINITY;
                    s[nt][0] = s0;
                    s[nt][1] = s1;
                    s[nt][2] = s2;
                    s[nt][3] = s3;
                    tile_m0 = fmaxf(tile_m0, fmaxf(s0, s1));
                    tile_m1 = fmaxf(tile_m1, fmaxf(s2, s3));
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const float s0 = s[nt][0] * scale_log2;
                    const float s1 = s[nt][1] * scale_log2;
                    const float s2 = s[nt][2] * scale_log2;
                    const float s3 = s[nt][3] * scale_log2;
                    s[nt][0] = s0;
                    s[nt][1] = s1;
                    s[nt][2] = s2;
                    s[nt][3] = s3;
                    tile_m0 = fmaxf(tile_m0, fmaxf(s0, s1));
                    tile_m1 = fmaxf(tile_m1, fmaxf(s2, s3));
                }
            }

            // Intra-row reduction across the 4 lanes sharing a row (XOR 1, 2).
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffff, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffff, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffff, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffff, tile_m1, 2));

            const float new_m0 = fmaxf(m0, tile_m0);
            const float new_m1 = fmaxf(m1, tile_m1);
            const float alpha0 = (m0 == -INFINITY) ? 0.f : exp2f(m0 - new_m0);
            const float alpha1 = (m1 == -INFINITY) ? 0.f : exp2f(m1 - new_m1);

            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                o[dt][0] *= alpha0;
                o[dt][1] *= alpha0;
                o[dt][2] *= alpha1;
                o[dt][3] *= alpha1;
            }

            float tile_l0 = 0.f;
            float tile_l1 = 0.f;

            if (need_mask) {
                #pragma unroll
                for (int pt = 0; pt < P_TILES; ++pt) {
                    const int n0 = pt * 2;
                    const int n1 = pt * 2 + 1;
                    const float p00 = (s[n0][0] == -INFINITY) ? 0.f : exp2f(s[n0][0] - new_m0);
                    const float p01 = (s[n0][1] == -INFINITY) ? 0.f : exp2f(s[n0][1] - new_m0);
                    const float p02 = (s[n0][2] == -INFINITY) ? 0.f : exp2f(s[n0][2] - new_m1);
                    const float p03 = (s[n0][3] == -INFINITY) ? 0.f : exp2f(s[n0][3] - new_m1);
                    const float p10 = (s[n1][0] == -INFINITY) ? 0.f : exp2f(s[n1][0] - new_m0);
                    const float p11 = (s[n1][1] == -INFINITY) ? 0.f : exp2f(s[n1][1] - new_m0);
                    const float p12 = (s[n1][2] == -INFINITY) ? 0.f : exp2f(s[n1][2] - new_m1);
                    const float p13 = (s[n1][3] == -INFINITY) ? 0.f : exp2f(s[n1][3] - new_m1);
                    tile_l0 += (p00 + p01) + (p10 + p11);
                    tile_l1 += (p02 + p03) + (p12 + p13);
                    p_frag[pt][0] = pack_h2_rn(p00, p01);
                    p_frag[pt][1] = pack_h2_rn(p02, p03);
                    p_frag[pt][2] = pack_h2_rn(p10, p11);
                    p_frag[pt][3] = pack_h2_rn(p12, p13);
                }
            } else {
                #pragma unroll
                for (int pt = 0; pt < P_TILES; ++pt) {
                    const int n0 = pt * 2;
                    const int n1 = pt * 2 + 1;
                    const float p00 = exp2f(s[n0][0] - new_m0);
                    const float p01 = exp2f(s[n0][1] - new_m0);
                    const float p02 = exp2f(s[n0][2] - new_m1);
                    const float p03 = exp2f(s[n0][3] - new_m1);
                    const float p10 = exp2f(s[n1][0] - new_m0);
                    const float p11 = exp2f(s[n1][1] - new_m0);
                    const float p12 = exp2f(s[n1][2] - new_m1);
                    const float p13 = exp2f(s[n1][3] - new_m1);
                    tile_l0 += (p00 + p01) + (p10 + p11);
                    tile_l1 += (p02 + p03) + (p12 + p13);
                    p_frag[pt][0] = pack_h2_rn(p00, p01);
                    p_frag[pt][1] = pack_h2_rn(p02, p03);
                    p_frag[pt][2] = pack_h2_rn(p10, p11);
                    p_frag[pt][3] = pack_h2_rn(p12, p13);
                }
            }

            tile_l0 += __shfl_xor_sync(0xffffffff, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffff, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffff, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffff, tile_l1, 2);
            l0 = fmaf(l0, alpha0, tile_l0);
            l1 = fmaf(l1, alpha1, tile_l1);
            m0 = new_m0;
            m1 = new_m1;
        }

        if constexpr (!KEEP_Q_IN_REGS) {
            // Wait for all warps to finish reading s_k before staging s_v in place.
            __syncthreads();
            if constexpr (V_ROW_DIVIDES) {
                if (tile_len == BC) {
                    #pragma unroll 1
                    for (int row = v_tid_row; row < BC; row += V_ROWS_PER_ITER) {
                        const uint32_t kv_pos = kv_start + (uint32_t)row;
                        const int swiz_chunk = v_tid_chunk ^ (row & 7);
                        s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)v_tid_chunk);
                    }
                } else {
                    #pragma unroll 1
                    for (int row = v_tid_row; row < BC; row += V_ROWS_PER_ITER) {
                        const int swiz_chunk = v_tid_chunk ^ (row & 7);
                        if (row < tile_len) {
                            const uint32_t kv_pos = kv_start + (uint32_t)row;
                            s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)v_tid_chunk);
                        } else {
                            s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            } else {
                constexpr int TOTAL_V_CHUNKS = BC * V_CHUNKS_PER_ROW;
                #pragma unroll 1
                for (int c = tid; c < TOTAL_V_CHUNKS; c += BLOCK_THREADS) {
                    const int row = c / V_CHUNKS_PER_ROW;
                    const int chunk = c - row * V_CHUNKS_PER_ROW;
                    const int swiz_chunk = chunk ^ (row & 7);
                    if (row < tile_len) {
                        const uint32_t kv_pos = kv_start + (uint32_t)row;
                        s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = loader.load_v(kv_pos, (uint32_t)chunk);
                    } else {
                        s_v[row * V_CHUNKS_PER_ROW + swiz_chunk] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();
        }

        if (warp_active && kv_start <= warp_max_k) {
            // 3) O += P · V  ([16, BC] x [BC, DV] -> [16, DV] in F32 registers)
            #pragma unroll
            for (int pt = 0; pt < P_TILES; ++pt) {
                #pragma unroll
                for (int dp = 0; dp < V_TILES; ++dp) {
                    const int v_row = pt * 16 + v_ld_row_off;
                    const int v_chunk = dp * 2 + v_ld_chunk_off;
                    const int swiz_chunk = v_chunk ^ (v_row & 7);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(
                        b0, b1, b2, b3,
                        s_v + v_row * V_CHUNKS_PER_ROW + swiz_chunk);
                    mma_m16n8k16_f32_f16(o[dp * 2 + 0], p_frag[pt], b0, b1);
                    mma_m16n8k16_f32_f16(o[dp * 2 + 1], p_frag[pt], b2, b3);
                }
            }
        }

        __syncthreads();
    }

    // Epilogue: normalize and write [1, seq_len, n_head * DV] as coalesced float2.
    if (valid0) {
        const uint32_t qp0 = idx0 / rep;
        const uint32_t h0 = kv * rep + (idx0 % rep);
        const float inv_l0 = (l0 > 0.f) ? (1.f / l0) : 0.f;
        float2 *out_row0 = reinterpret_cast<float2 *>(
            out + ((size_t)qp0 * n_head_sz + (size_t)h0) * (size_t)DV);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            out_row0[dt * 4 + tid_in_group] =
                make_float2(o[dt][0] * inv_l0, o[dt][1] * inv_l0);
        }
    }
    if (valid1) {
        const uint32_t qp1 = idx1 / rep;
        const uint32_t h1 = kv * rep + (idx1 % rep);
        const float inv_l1 = (l1 > 0.f) ? (1.f / l1) : 0.f;
        float2 *out_row1 = reinterpret_cast<float2 *>(
            out + ((size_t)qp1 * n_head_sz + (size_t)h1) * (size_t)DV);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {
            out_row1[dt * 4 + tid_in_group] =
                make_float2(o[dt][2] * inv_l1, o[dt][3] * inv_l1);
        }
    }
}

template <typename KV, int DK, int DV, int WARPS, int BC, bool KEEP_Q_IN_REGS>
static __device__ __forceinline__ void flash_attn_tc_prefill_dense(
    const float * __restrict__ q,
    const KV * __restrict__ k,
    const KV * __restrict__ v,
    float * __restrict__ out,
    size_t n_head_sz,
    size_t n_kv_sz,
    size_t seq_len_sz,
    size_t offset_sz,
    size_t cap_sz,
    float scale) {
    KvTcDenseLoader<KV, DK, DV> loader(k, v, (uint32_t)blockIdx.y, cap_sz);
    flash_attn_tc_prefill_core<KvTcDenseLoader<KV, DK, DV>, DK, DV, WARPS, BC, KEEP_Q_IN_REGS>(
        q, loader, out, n_head_sz, n_kv_sz, seq_len_sz, offset_sz, scale);
}

template <int DK, int DV, int WARPS, int BC, bool KEEP_Q_IN_REGS>
static __device__ __forceinline__ void flash_attn_tc_prefill_q8(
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
    float scale) {
    KvTcQ8Loader<DK, DV> loader(
        k_codes, k_scales, v_codes, v_scales, (uint32_t)blockIdx.y, cap_sz);
    flash_attn_tc_prefill_core<KvTcQ8Loader<DK, DV>, DK, DV, WARPS, BC, KEEP_Q_IN_REGS>(
        q, loader, out, n_head_sz, n_kv_sz, seq_len_sz, offset_sz, scale);
}

extern "C" __global__ __launch_bounds__(128, 4) void flash_attn_tc_prefill_f32_d64(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    float scale) {
    flash_attn_tc_prefill_dense<float, 64, 64, 4, 64, true>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 3) void flash_attn_tc_prefill_f32_d128(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    float scale) {
    flash_attn_tc_prefill_dense<float, 128, 128, 4, 64, true>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 2) void flash_attn_tc_prefill_f32_d256(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    float scale) {
    flash_attn_tc_prefill_dense<float, 256, 256, 4, 32, false>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 2) void flash_attn_tc_prefill_f32_dk192_dv128(
    const float * __restrict__ q,
    const float * __restrict__ k,
    const float * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    float scale) {
    flash_attn_tc_prefill_dense<float, 192, 128, 4, 64, true>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 4) void flash_attn_tc_prefill_f16_d64(
    const float * __restrict__ q,
    const __half * __restrict__ k,
    const __half * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    float scale) {
    flash_attn_tc_prefill_dense<__half, 64, 64, 4, 64, true>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 3) void flash_attn_tc_prefill_f16_d128(
    const float * __restrict__ q,
    const __half * __restrict__ k,
    const __half * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    float scale) {
    flash_attn_tc_prefill_dense<__half, 128, 128, 4, 64, true>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 2) void flash_attn_tc_prefill_f16_d256(
    const float * __restrict__ q,
    const __half * __restrict__ k,
    const __half * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    float scale) {
    flash_attn_tc_prefill_dense<__half, 256, 256, 4, 32, false>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 2) void flash_attn_tc_prefill_f16_dk192_dv128(
    const float * __restrict__ q,
    const __half * __restrict__ k,
    const __half * __restrict__ v,
    float * __restrict__ out,
    size_t n_head,
    size_t n_kv,
    size_t seq_len,
    size_t offset,
    size_t cap,
    float scale) {
    flash_attn_tc_prefill_dense<__half, 192, 128, 4, 64, true>(
        q, k, v, out, n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 4) void flash_attn_tc_prefill_q8_d64(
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
    float scale) {
    flash_attn_tc_prefill_q8<64, 64, 4, 64, true>(
        q, k_codes, k_scales, v_codes, v_scales, out,
        n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 3) void flash_attn_tc_prefill_q8_d128(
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
    float scale) {
    flash_attn_tc_prefill_q8<128, 128, 4, 64, true>(
        q, k_codes, k_scales, v_codes, v_scales, out,
        n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 2) void flash_attn_tc_prefill_q8_d256(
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
    float scale) {
    flash_attn_tc_prefill_q8<256, 256, 4, 32, false>(
        q, k_codes, k_scales, v_codes, v_scales, out,
        n_head, n_kv, seq_len, offset, cap, scale);
}

extern "C" __global__ __launch_bounds__(128, 2) void flash_attn_tc_prefill_q8_dk192_dv128(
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
    float scale) {
    flash_attn_tc_prefill_q8<192, 128, 4, 64, true>(
        q, k_codes, k_scales, v_codes, v_scales, out,
        n_head, n_kv, seq_len, offset, cap, scale);
}

#endif // __CUDA_ARCH__ >= 800
