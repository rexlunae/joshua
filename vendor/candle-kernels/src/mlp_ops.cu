#include "cuda_utils.cuh"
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
