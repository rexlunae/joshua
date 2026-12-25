#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Fast-math-immune element conversion helpers (matches CPU & CUDA semantics)
// ---------------------------------------------------------------------------

METAL_FUNC half f32_to_f16_clamped(float v) {
    const uint bits = as_type<uint>(v);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    // Clamp non-NaN values (including +-inf) exceeding 65504.0f (0x477FE000u).
    if (abs_bits <= 0x7F800000u && abs_bits > 0x477FE000u) {
        v = (bits & 0x80000000u) != 0u ? -65504.0f : 65504.0f;
    }
    return half(v);
}

METAL_FUNC uint8_t f32_to_q8_code(float x, float inv) {
    const float scaled = x * inv;
    const uint bits = as_type<uint>(scaled);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    // NaN (abs_bits > 0x7F800000u): match Rust saturating `NaN as i8 == 0`.
    if (abs_bits > 0x7F800000u) {
        return 0u;
    }
    const float q = round(scaled);
    if (q >= 127.0f) {
        return static_cast<uint8_t>(static_cast<int8_t>(127));
    }
    if (q <= -127.0f) {
        return static_cast<uint8_t>(static_cast<int8_t>(-127));
    }
    return static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(q)));
}

METAL_FUNC float finite_abs_or_zero(float x) {
    const uint bits = as_type<uint>(x);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    // Ignore NaN when computing block max (matches Rust `0.0f32.max(NaN) == 0.0f32`).
    return (abs_bits > 0x7F800000u) ? 0.0f : as_type<float>(abs_bits);
}

METAL_FUNC void kv_encode_q8_block_dev(
    device const float *src_blk,
    device uint8_t *dst_codes,
    device float *dst_scale,
    size_t block_len,
    uint lane
) {
    if (block_len == 32u) {
        const float x = src_blk[lane];
        const float amax = simd_max(finite_abs_or_zero(x));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        if (lane == 0u) {
            *dst_scale = d;
        }
        dst_codes[lane] = f32_to_q8_code(x, inv);
        return;
    }
    float local_max = 0.0f;
    for (size_t j = size_t(lane); j < block_len; j += 32u) {
        local_max = max(local_max, finite_abs_or_zero(src_blk[j]));
    }
    const float amax = simd_max(local_max);
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    if (lane == 0u) {
        *dst_scale = d;
    }
    for (size_t j = size_t(lane); j < block_len; j += 32u) {
        dst_codes[j] = f32_to_q8_code(src_blk[j], inv);
    }
}

METAL_FUNC void kv_encode_q8_block_tg(
    threadgroup const float *src_blk,
    device uint8_t *dst_codes,
    device float *dst_scale,
    size_t block_len,
    uint lane
) {
    if (block_len == 32u) {
        const float x = src_blk[lane];
        const float amax = simd_max(finite_abs_or_zero(x));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        if (lane == 0u) {
            *dst_scale = d;
        }
        dst_codes[lane] = f32_to_q8_code(x, inv);
        return;
    }
    float local_max = 0.0f;
    for (size_t j = size_t(lane); j < block_len; j += 32u) {
        local_max = max(local_max, finite_abs_or_zero(src_blk[j]));
    }
    const float amax = simd_max(local_max);
    const float d = amax / 127.0f;
    const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    if (lane == 0u) {
        *dst_scale = d;
    }
    for (size_t j = size_t(lane); j < block_len; j += 32u) {
        dst_codes[j] = f32_to_q8_code(src_blk[j], inv);
    }
}

// ---------------------------------------------------------------------------
// Fused SwiGLU: out[i] = silu(gate[i]) * up[i]
// ---------------------------------------------------------------------------

[[kernel]] void swiglu_f32(
    constant size_t &n [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const float *up [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (size_t(tid) >= n) {
        return;
    }
    const float g = gate[tid];
    float s;
    if (g >= 0.0f) {
        s = g / (1.0f + precise::exp(-g));
    } else {
        // Overflow-safe negative branch: exp(g) in [0, 1]; guard eg == 0 for -inf.
        const float eg = precise::exp(g);
        s = (eg == 0.0f) ? 0.0f : ((g * eg) / (1.0f + eg));
    }
    out[tid] = s * up[tid];
}

// ---------------------------------------------------------------------------
// MoE weighted reduction: out[b, c] = sum_{s=0..topk-1} x[b, s, c] * w[b, s]
// ---------------------------------------------------------------------------

[[kernel]] void moe_weighted_sum_f32(
    constant size_t &batch [[buffer(0)]],
    constant size_t &topk [[buffer(1)]],
    constant size_t &hidden [[buffer(2)]],
    device const float *x [[buffer(3)]],
    device const float *weights [[buffer(4)]],
    device float *out [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    const size_t total = batch * hidden;
    if (size_t(tid) >= total) {
        return;
    }
    const size_t b = size_t(tid) / hidden;
    const size_t c = size_t(tid) % hidden;
    device const float *xb = x + b * topk * hidden + c;
    device const float *wb = weights + b * topk;
    float acc = 0.0f;
    for (size_t s = 0; s < topk; ++s) {
        const float prod = xb[s * hidden] * wb[s];
        acc += prod;
    }
    out[tid] = acc;
}

// ---------------------------------------------------------------------------
// Fused residual add + RMSNorm
//   out_sum[r, c]  = x[r, c] + h[r, c]
//   out_norm[r, c] = rsqrt(mean(out_sum[r]^2) + eps) * out_sum[r, c] * alpha[c]
// One threadgroup (256 threads = 8 simdgroups) per row. Threadgroup mem: 32 B.
// ---------------------------------------------------------------------------

[[kernel]] void residual_add_rms_norm_f32(
    device const float *x [[buffer(0)]],
    device const float *h [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device float *out_sum [[buffer(3)]],
    device float *out_norm [[buffer(4)]],
    constant size_t &rows [[buffer(5)]],
    constant size_t &ncols [[buffer(6)]],
    constant float &eps [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    if (size_t(row) >= rows) {
        return;
    }
    constexpr uint BLOCK = 256u;
    constexpr uint NUM_SG = BLOCK / 32u;

    device const float *xr = x + size_t(row) * ncols;
    device const float *hr = h + size_t(row) * ncols;
    device float *sr = out_sum + size_t(row) * ncols;
    device float *nr = out_norm + size_t(row) * ncols;

    float tmp = 0.0f;
    for (size_t c = size_t(tiitg); c < ncols; c += BLOCK) {
        const float s = xr[c] + hr[c];
        sr[c] = s;
        tmp = fma(s, s, tmp);
    }

    tmp = simd_sum(tmp);
    threadgroup float s_sum[NUM_SG];
    if (tiisg == 0u) {
        s_sum[sgitg] = tmp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0u) {
        float wsum = (tiisg < NUM_SG) ? s_sum[tiisg] : 0.0f;
        wsum = simd_sum(wsum);
        if (tiisg == 0u) {
            s_sum[0] = rsqrt(wsum / float(ncols) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = s_sum[0];
    for (size_t c = size_t(tiitg); c < ncols; c += BLOCK) {
        nr[c] = sr[c] * scale * alpha[c];
    }
}

// ---------------------------------------------------------------------------
// Q8 KV cache append (single-row fused K+V, and bulk prefill) + dequant
// ---------------------------------------------------------------------------

[[kernel]] void kv_append_q8(
    device const float *k_src [[buffer(0)]],
    device const float *v_src [[buffer(1)]],
    device uint8_t *k_codes [[buffer(2)]],
    device float *k_scales [[buffer(3)]],
    device uint8_t *v_codes [[buffer(4)]],
    device float *v_scales [[buffer(5)]],
    constant size_t &n_kv [[buffer(6)]],
    constant size_t &cap [[buffer(7)]],
    constant size_t &dst_row [[buffer(8)]],
    constant size_t &dk [[buffer(9)]],
    constant size_t &dv [[buffer(10)]],
    constant size_t &k_nb [[buffer(11)]],
    constant size_t &v_nb [[buffer(12)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    constexpr size_t SG_PER_TG = 4u;
    const size_t nb_sum = k_nb + v_nb;
    const size_t total_blocks = n_kv * nb_sum;
    const size_t w = size_t(tgpig) * SG_PER_TG + size_t(sgitg);
    if (w >= total_blocks) {
        return;
    }
    const size_t h = w / nb_sum;
    const size_t bi = w % nb_sum;
    const size_t dst_row_idx = h * cap + dst_row;
    if (bi < k_nb) {
        const size_t k_blk_len = dk / k_nb;
        kv_encode_q8_block_dev(
            k_src + h * dk + bi * k_blk_len,
            k_codes + dst_row_idx * dk + bi * k_blk_len,
            k_scales + dst_row_idx * k_nb + bi,
            k_blk_len,
            tiisg
        );
    } else {
        const size_t vb = bi - k_nb;
        const size_t v_blk_len = dv / v_nb;
        kv_encode_q8_block_dev(
            v_src + h * dv + vb * v_blk_len,
            v_codes + dst_row_idx * dv + vb * v_blk_len,
            v_scales + dst_row_idx * v_nb + vb,
            v_blk_len,
            tiisg
        );
    }
}

[[kernel]] void kv_append_bulk_q8(
    device const float *src [[buffer(0)]],
    device uint8_t *dst_codes [[buffer(1)]],
    device float *dst_scales [[buffer(2)]],
    constant size_t &heads [[buffer(3)]],
    constant size_t &src_seq [[buffer(4)]],
    constant size_t &dst_cap [[buffer(5)]],
    constant size_t &dst_row [[buffer(6)]],
    constant size_t &d [[buffer(7)]],
    constant size_t &nb [[buffer(8)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    constexpr size_t SG_PER_TG = 4u;
    const size_t total_blocks = heads * src_seq * nb;
    const size_t w = size_t(tgpig) * SG_PER_TG + size_t(sgitg);
    if (w >= total_blocks) {
        return;
    }
    const size_t blk_len = d / nb;
    const size_t bi = w % nb;
    const size_t row = w / nb;
    const size_t t = row % src_seq;
    const size_t h = row / src_seq;
    const size_t dst_row_idx = h * dst_cap + dst_row + t;
    kv_encode_q8_block_dev(
        src + row * d + bi * blk_len,
        dst_codes + dst_row_idx * d + bi * blk_len,
        dst_scales + dst_row_idx * nb + bi,
        blk_len,
        tiisg
    );
}

[[kernel]] void kv_dequant_q8_f32(
    device const uint8_t *codes [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant size_t &heads [[buffer(3)]],
    constant size_t &cap [[buffer(4)]],
    constant size_t &seq_total [[buffer(5)]],
    constant size_t &d [[buffer(6)]],
    constant size_t &nb [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    const size_t total = heads * seq_total * d;
    if (size_t(tid) >= total) {
        return;
    }
    const size_t j = size_t(tid) % d;
    const size_t row = size_t(tid) / d;
    const size_t t = row % seq_total;
    const size_t h = row / seq_total;
    const size_t src_row = h * cap + t;
    const size_t bi = (nb == 1u) ? 0u : (j >> 5);
    out[tid] = float(static_cast<int8_t>(codes[src_row * d + j])) * scales[src_row * nb + bi];
}

// ---------------------------------------------------------------------------
// Fused per-head QK RMSNorm + single-token RoPE + KV cache append
//   Grid: (n_q + n_kv, 1, 1), TG: (128, 1, 1) = 4 simdgroups.
//   Supports hd <= 256 (even), n_rot <= hd (even), NEOX or Interleaved RoPE,
//   optional Q/K RMSNorm (via explicit has_q_norm / has_k_norm flags so no
//   nil buffer bindings are needed), and F32 / F16 / Q8 KV cache targets.
//   Threadgroup memory: 1,040 B (F32/F16), 2,064 B (Q8) << 32 KiB.
// ---------------------------------------------------------------------------

METAL_FUNC float apply_rope_elem(
    threadgroup const float *sh_x,
    device const float *c,
    device const float *s,
    size_t d,
    size_t n_rot,
    size_t half_rot,
    uint32_t interleaved
) {
    if (d >= n_rot) {
        return sh_x[d];
    }
    if (interleaved != 0u) {
        const size_t j = d >> 1;
        const float cv = c[j];
        const float sv = s[j];
        const float x0 = sh_x[j * 2];
        const float x1 = sh_x[j * 2 + 1];
        return ((d & 1u) == 0u) ? (x0 * cv - x1 * sv) : (x0 * sv + x1 * cv);
    }
    if (d < half_rot) {
        return sh_x[d] * c[d] - sh_x[d + half_rot] * s[d];
    }
    const size_t j = d - half_rot;
    return sh_x[j] * s[j] + sh_x[d] * c[j];
}

template <typename T>
METAL_FUNC T f32_to_kv_elem(float x);

template <>
METAL_FUNC float f32_to_kv_elem<float>(float x) {
    return x;
}

template <>
METAL_FUNC half f32_to_kv_elem<half>(float x) {
    return f32_to_f16_clamped(x);
}

template <typename T>
METAL_FUNC void qk_norm_rope_kv_append_dense_impl(
    device const float *q_in,
    device const float *k_in,
    device const float *v_in,
    device const float *q_norm_w,
    device const float *k_norm_w,
    device const float *cos_table,
    device const float *sin_table,
    device float *q_out,
    device T *k_dst,
    device T *v_dst,
    size_t pos,
    size_t n_q,
    size_t n_kv,
    size_t cap,
    size_t hd,
    size_t q_head_stride,
    size_t n_rot,
    uint32_t interleaved,
    uint32_t has_q_norm,
    uint32_t has_k_norm,
    float q_eps,
    float k_eps,
    uint bid,
    uint tiitg,
    uint tiisg,
    uint sgitg
) {
    if (size_t(bid) >= n_q + n_kv) {
        return;
    }
    constexpr uint BLOCK = 128u;
    constexpr uint NUM_SG = BLOCK / 32u;

    threadgroup float sh_x[256];
    threadgroup float sh_sum[NUM_SG];

    const bool is_q = size_t(bid) < n_q;
    const size_t h = is_q ? size_t(bid) : (size_t(bid) - n_q);
    device const float *src = is_q ? (q_in + h * q_head_stride) : (k_in + h * hd);
    device const float *nw = is_q ? q_norm_w : k_norm_w;
    const uint32_t has_norm = is_q ? has_q_norm : has_k_norm;
    const float eps = is_q ? q_eps : k_eps;

    if (has_norm != 0u) {
        float tmp = 0.0f;
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            const float v = src[d];
            sh_x[d] = v;
            tmp = fma(v, v, tmp);
        }
        tmp = simd_sum(tmp);
        if (tiisg == 0u) {
            sh_sum[sgitg] = tmp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            float wsum = (tiisg < NUM_SG) ? sh_sum[tiisg] : 0.0f;
            wsum = simd_sum(wsum);
            if (tiisg == 0u) {
                sh_sum[0] = rsqrt(wsum / float(hd) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float scale = sh_sum[0];
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            sh_x[d] = scale * sh_x[d] * nw[d];
        }
    } else {
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            sh_x[d] = src[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t half_rot = n_rot >> 1;
    device const float *c = cos_table + pos * half_rot;
    device const float *s = sin_table + pos * half_rot;

    if (is_q) {
        device float *dst = q_out + h * hd;
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            dst[d] = apply_rope_elem(sh_x, c, s, d, n_rot, half_rot, interleaved);
        }
    } else {
        const size_t kv_off = (h * cap + pos) * hd;
        device const float *v_src = v_in + h * hd;
        device T *kd = k_dst + kv_off;
        device T *vd = v_dst + kv_off;
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            const float k_rot = apply_rope_elem(sh_x, c, s, d, n_rot, half_rot, interleaved);
            kd[d] = f32_to_kv_elem<T>(k_rot);
            vd[d] = f32_to_kv_elem<T>(v_src[d]);
        }
    }
}

[[kernel]] void qk_norm_rope_kv_append_f32(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *q_norm_w [[buffer(3)]],
    device const float *k_norm_w [[buffer(4)]],
    device const float *cos_table [[buffer(5)]],
    device const float *sin_table [[buffer(6)]],
    device float *q_out [[buffer(7)]],
    device float *k_dst [[buffer(8)]],
    device float *v_dst [[buffer(9)]],
    constant size_t &pos [[buffer(10)]],
    constant size_t &n_q [[buffer(11)]],
    constant size_t &n_kv [[buffer(12)]],
    constant size_t &cap [[buffer(13)]],
    constant size_t &hd [[buffer(14)]],
    constant size_t &q_head_stride [[buffer(15)]],
    constant size_t &n_rot [[buffer(16)]],
    constant uint32_t &interleaved [[buffer(17)]],
    constant uint32_t &has_q_norm [[buffer(18)]],
    constant uint32_t &has_k_norm [[buffer(19)]],
    constant float &q_eps [[buffer(20)]],
    constant float &k_eps [[buffer(21)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    qk_norm_rope_kv_append_dense_impl<float>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_table, sin_table,
        q_out, k_dst, v_dst, pos, n_q, n_kv, cap, hd, q_head_stride,
        n_rot, interleaved, has_q_norm, has_k_norm, q_eps, k_eps,
        bid, tiitg, tiisg, sgitg
    );
}

[[kernel]] void qk_norm_rope_kv_append_f16(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *q_norm_w [[buffer(3)]],
    device const float *k_norm_w [[buffer(4)]],
    device const float *cos_table [[buffer(5)]],
    device const float *sin_table [[buffer(6)]],
    device float *q_out [[buffer(7)]],
    device half *k_dst [[buffer(8)]],
    device half *v_dst [[buffer(9)]],
    constant size_t &pos [[buffer(10)]],
    constant size_t &n_q [[buffer(11)]],
    constant size_t &n_kv [[buffer(12)]],
    constant size_t &cap [[buffer(13)]],
    constant size_t &hd [[buffer(14)]],
    constant size_t &q_head_stride [[buffer(15)]],
    constant size_t &n_rot [[buffer(16)]],
    constant uint32_t &interleaved [[buffer(17)]],
    constant uint32_t &has_q_norm [[buffer(18)]],
    constant uint32_t &has_k_norm [[buffer(19)]],
    constant float &q_eps [[buffer(20)]],
    constant float &k_eps [[buffer(21)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    qk_norm_rope_kv_append_dense_impl<half>(
        q_in, k_in, v_in, q_norm_w, k_norm_w, cos_table, sin_table,
        q_out, k_dst, v_dst, pos, n_q, n_kv, cap, hd, q_head_stride,
        n_rot, interleaved, has_q_norm, has_k_norm, q_eps, k_eps,
        bid, tiitg, tiisg, sgitg
    );
}

[[kernel]] void qk_norm_rope_kv_append_q8(
    device const float *q_in [[buffer(0)]],
    device const float *k_in [[buffer(1)]],
    device const float *v_in [[buffer(2)]],
    device const float *q_norm_w [[buffer(3)]],
    device const float *k_norm_w [[buffer(4)]],
    device const float *cos_table [[buffer(5)]],
    device const float *sin_table [[buffer(6)]],
    device float *q_out [[buffer(7)]],
    device uint8_t *k_codes [[buffer(8)]],
    device float *k_scales [[buffer(9)]],
    device uint8_t *v_codes [[buffer(10)]],
    device float *v_scales [[buffer(11)]],
    constant size_t &pos [[buffer(12)]],
    constant size_t &n_q [[buffer(13)]],
    constant size_t &n_kv [[buffer(14)]],
    constant size_t &cap [[buffer(15)]],
    constant size_t &hd [[buffer(16)]],
    constant size_t &nb [[buffer(17)]],
    constant size_t &q_head_stride [[buffer(18)]],
    constant size_t &n_rot [[buffer(19)]],
    constant uint32_t &interleaved [[buffer(20)]],
    constant uint32_t &has_q_norm [[buffer(21)]],
    constant uint32_t &has_k_norm [[buffer(22)]],
    constant float &q_eps [[buffer(23)]],
    constant float &k_eps [[buffer(24)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    if (size_t(bid) >= n_q + n_kv) {
        return;
    }
    constexpr uint BLOCK = 128u;
    constexpr uint NUM_SG = BLOCK / 32u;

    threadgroup float sh_x[256];
    threadgroup float sh_rot[256];
    threadgroup float sh_sum[NUM_SG];

    const bool is_q = size_t(bid) < n_q;
    const size_t h = is_q ? size_t(bid) : (size_t(bid) - n_q);
    device const float *src = is_q ? (q_in + h * q_head_stride) : (k_in + h * hd);
    device const float *nw = is_q ? q_norm_w : k_norm_w;
    const uint32_t has_norm = is_q ? has_q_norm : has_k_norm;
    const float eps = is_q ? q_eps : k_eps;

    if (has_norm != 0u) {
        float tmp = 0.0f;
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            const float v = src[d];
            sh_x[d] = v;
            tmp = fma(v, v, tmp);
        }
        tmp = simd_sum(tmp);
        if (tiisg == 0u) {
            sh_sum[sgitg] = tmp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0u) {
            float wsum = (tiisg < NUM_SG) ? sh_sum[tiisg] : 0.0f;
            wsum = simd_sum(wsum);
            if (tiisg == 0u) {
                sh_sum[0] = rsqrt(wsum / float(hd) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float scale = sh_sum[0];
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            sh_x[d] = scale * sh_x[d] * nw[d];
        }
    } else {
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            sh_x[d] = src[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t half_rot = n_rot >> 1;
    device const float *c = cos_table + pos * half_rot;
    device const float *s = sin_table + pos * half_rot;

    if (is_q) {
        device float *dst = q_out + h * hd;
        for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
            dst[d] = apply_rope_elem(sh_x, c, s, d, n_rot, half_rot, interleaved);
        }
        return;
    }

    for (size_t d = size_t(tiitg); d < hd; d += BLOCK) {
        sh_rot[d] = apply_rope_elem(sh_x, c, s, d, n_rot, half_rot, interleaved);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t blk_len = hd / nb;
    const size_t dst_row_idx = h * cap + pos;
    device uint8_t *kc = k_codes + dst_row_idx * hd;
    device float *ks = k_scales + dst_row_idx * nb;
    device uint8_t *vc = v_codes + dst_row_idx * hd;
    device float *vs = v_scales + dst_row_idx * nb;
    device const float *v_src = v_in + h * hd;

    for (size_t bi = size_t(sgitg); bi < nb; bi += NUM_SG) {
        kv_encode_q8_block_tg(
            sh_rot + bi * blk_len,
            kc + bi * blk_len,
            ks + bi,
            blk_len,
            tiisg
        );
        kv_encode_q8_block_dev(
            v_src + bi * blk_len,
            vc + bi * blk_len,
            vs + bi,
            blk_len,
            tiisg
        );
    }
}
