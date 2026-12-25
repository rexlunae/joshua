#include <metal_stdlib>
using namespace metal;

// Utils
METAL_FUNC uint get_strided_index(
    uint idx,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides
) {
    uint strided_i = 0;
    for (uint d = 0; d < num_dims; d++) {
        uint dim_idx = num_dims - 1 - d;
        strided_i += (idx % dims[dim_idx]) * strides[dim_idx];
        idx /= dims[dim_idx];
    }
    return strided_i;
}

template<uint Y>
constexpr uint div_ceil(uint x) {
    return x / Y + (x % Y > 0);
}

template<uint X, uint Y>
constexpr uint div_ceil() {
    return X / Y + (X % Y > 0);
}

template<typename T>
constexpr uint work_per_thread() {
    return div_ceil<8, sizeof(T)>();
}

// Kernels
template <
    typename T,
    typename U,
    typename IR = T,
    int W = work_per_thread<T>()
>
[[kernel]] void cast_kernel(
    constant size_t &dim,
    device const T* input,
    device U* output,
    uint tid [[thread_position_in_grid]]
) {
    const uint step = div_ceil<W>(dim);
    #pragma clang loop unroll(full)
    for (uint i = tid; i < dim; i += step) {
        output[i] = static_cast<U>(static_cast<IR>(input[i]));
    }
}

template <typename T, typename U, typename IR = T>
[[kernel]] void cast_kernel_strided(
    constant size_t &dim,
    constant size_t &num_dims,
    constant size_t *dims,
    constant size_t *strides,
    constant const T *input,
    device U *output,
    uint tid [[ thread_position_in_grid ]]
) {
    if (tid >= dim) return;
    output[tid] = static_cast<U>(
        static_cast<IR>(input[get_strided_index(tid, num_dims, dims, strides)])
    );
}

// Macros to help initialize kernels
#define init_kernel(name, func, ...) \
  template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define init_cast(tname, t, uname, u)                                           \
    init_kernel("cast_" #tname "_" #uname, cast_kernel, t, u)                   \
    init_kernel("cast_" #tname "_" #uname "_strided", cast_kernel_strided, t, u)

#if defined(__HAVE_BFLOAT__)
#define init_cast_all(tname, t)         \
    init_cast(tname, t, f32, float)     \
    init_cast(tname, t, f16, half)      \
    init_cast(tname, t, bf16, bfloat)   \
    init_cast(tname, t, i64, int64_t)   \
    init_cast(tname, t, u32, uint32_t)  \
    init_cast(tname, t, u8, uint8_t)
#else
#define init_cast_all(tname, t)         \
    init_cast(tname, t, f32, float)     \
    init_cast(tname, t, f16, half)      \
    init_cast(tname, t, i64, int64_t)   \
    init_cast(tname, t, u32, uint32_t)  \
    init_cast(tname, t, u8, uint8_t)
#endif


init_cast_all(f32, float);
init_cast_all(f16, half);
#if defined(__HAVE_BFLOAT__)
init_cast_all(bf16, bfloat);
#endif
init_cast_all(i64, int64_t);
init_cast_all(u32, uint32_t);
init_cast_all(u8, uint8_t);

// Fused F32 -> F16 KV cache append: copies contiguous [heads, src_seq, d] f32
// rows into [heads, dst_cap, d] half at rows [dst_row .. dst_row + src_seq),
// clamping magnitudes above 65504.0f while preserving NaN (fast-math immune).
[[kernel]] void kv_append_f16(
    constant size_t &heads [[buffer(0)]],
    constant size_t &src_seq [[buffer(1)]],
    constant size_t &dst_cap [[buffer(2)]],
    constant size_t &dst_row [[buffer(3)]],
    constant size_t &d [[buffer(4)]],
    device const float *src [[buffer(5)]],
    device half *dst [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    const size_t total = heads * src_seq * d;
    if (size_t(tid) >= total) {
        return;
    }
    const size_t j = size_t(tid) % d;
    const size_t row_flat = size_t(tid) / d;
    const size_t t = row_flat % src_seq;
    const size_t h = row_flat / src_seq;
    float v = src[tid];
    const uint bits = as_type<uint>(v);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    // Clamp non-NaN values (including +-inf) exceeding 65504.0f (0x477FE000u).
    if (abs_bits <= 0x7F800000u && abs_bits > 0x477FE000u) {
        v = (bits & 0x80000000u) != 0u ? -65504.0f : 65504.0f;
    }
    dst[(h * dst_cap + dst_row + t) * d + j] = half(v);
}
