// bitloop_train_cuda.cu — Pure C++17 + CUDA + cuBLAS Trainer for BitLoop-Chess Gen-5 (BL18 / BLT5 / BLD4)
// Target: NVIDIA Tesla T4 (sm_75). Zero Python / PyTorch / external ML libs.
// Pure 1-bit XNOR-Net per-row absmean STE + 2D Rel-Pos Bias (15x15) + Prefix-LM + 2D rank/file emb
// + Two-Phase Depth + 3 MTP heads + Legal-Move Masked CE + Per-Square Safety Head (training-only)
// + Pairwise Keep-vs-Blunder Loss + Symmetry Augmentation (Color Swap / H-Flip) + AdamW + EMA.
//
// Build:
//   nvcc -O3 -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra bitloop_train_cuda.cu -lcublas -o bitloop_train_cuda

#include "bl_lang.hpp"
#include "rl_engine.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

using namespace bitloop;

#define CUDA_CHECK(call) do {                                                        \
    cudaError_t _e = (call);                                                         \
    if (_e != cudaSuccess) {                                                         \
        std::cerr << "CUDA error " << __FILE__ << ":" << __LINE__ << " -> "          \
                  << cudaGetErrorString(_e) << "\n";                                 \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

#define CUBLAS_CHECK(call) do {                                                      \
    cublasStatus_t _s = (call);                                                      \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                               \
        std::cerr << "cuBLAS error " << __FILE__ << ":" << __LINE__ << " status="    \
                  << static_cast<int>(_s) << "\n";                                   \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

// ============================================================================
// 1. CUDA Kernels
// ============================================================================
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void k_embed_fwd(const uint16_t* in_toks, const float* embed,
                            const float* rank_emb, const float* file_emb,
                            const uint8_t* sq_feat, const uint8_t* feat_drop,
                            const float* atk_emb, const float* def_emb,
                            const float* pin_emb, const float* undef_emb,
                            float* x, int32_t B, int32_t T, int32_t D, int32_t V,
                            int32_t is_gen2, int32_t sq_off) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * T * D;
    if (idx >= total) return;
    int32_t d = static_cast<int32_t>(idx % D);
    int64_t bt = idx / D;
    int32_t t = static_cast<int32_t>(bt % T);
    int32_t b = static_cast<int32_t>(bt / T);
    uint16_t id = in_toks[bt];
    if (id >= V) id = static_cast<uint16_t>(V - 1);
    float val = embed[static_cast<size_t>(id) * D + d];
    if (is_gen2 && t >= sq_off && t < sq_off + 64) {
        int32_t sq = t - sq_off;
        val += rank_emb[static_cast<size_t>(sq >> 3) * D + d];
        val += file_emb[static_cast<size_t>(sq & 7) * D + d];
        if (sq_feat && (!feat_drop || !feat_drop[b])) {
            uint8_t f = sq_feat[static_cast<size_t>(b) * 64 + sq];
            int32_t ac = min(4, int32_t(f & 7));
            int32_t dc = min(4, int32_t((f >> 3) & 7));
            int32_t pn = int32_t((f >> 6) & 1);
            int32_t un = int32_t((f >> 7) & 1);
            val += atk_emb[static_cast<size_t>(ac) * D + d] + def_emb[static_cast<size_t>(dc) * D + d]
                 + pin_emb[static_cast<size_t>(pn) * D + d] + undef_emb[static_cast<size_t>(un) * D + d];
        }
    }
    x[idx] = val;
}

__global__ void k_embed_bwd(const uint16_t* in_toks, const float* dx,
                            float* embed_g, float* rank_g, float* file_g,
                            const uint8_t* sq_feat, const uint8_t* feat_drop,
                            float* atk_g, float* def_g, float* pin_g, float* undef_g,
                            int32_t B, int32_t T, int32_t D, int32_t V,
                            int32_t is_gen2, int32_t sq_off) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * T * D;
    if (idx >= total) return;
    int32_t d = static_cast<int32_t>(idx % D);
    int64_t bt = idx / D;
    int32_t t = static_cast<int32_t>(bt % T);
    int32_t b = static_cast<int32_t>(bt / T);
    uint16_t id = in_toks[bt];
    if (id >= V) id = static_cast<uint16_t>(V - 1);
    float g = dx[idx];
    atomicAdd(&embed_g[static_cast<size_t>(id) * D + d], g);
    if (is_gen2 && t >= sq_off && t < sq_off + 64) {
        int32_t sq = t - sq_off;
        atomicAdd(&rank_g[static_cast<size_t>(sq >> 3) * D + d], g);
        atomicAdd(&file_g[static_cast<size_t>(sq & 7) * D + d], g);
        if (sq_feat && (!feat_drop || !feat_drop[b])) {
            uint8_t f = sq_feat[static_cast<size_t>(b) * 64 + sq];
            int32_t ac = min(4, int32_t(f & 7));
            int32_t dc = min(4, int32_t((f >> 3) & 7));
            int32_t pn = int32_t((f >> 6) & 1);
            int32_t un = int32_t((f >> 7) & 1);
            atomicAdd(&atk_g[static_cast<size_t>(ac) * D + d], g);
            atomicAdd(&def_g[static_cast<size_t>(dc) * D + d], g);
            atomicAdd(&pin_g[static_cast<size_t>(pn) * D + d], g);
            atomicAdd(&undef_g[static_cast<size_t>(un) * D + d], g);
        }
    }
}

__global__ void k_f32_to_f16(const float* src, __half* dst, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fminf(65504.0f, fmaxf(-65504.0f, src[i]));
    dst[i] = __float2half_rn(v);
}

// Pure 1-bit XNOR-Net STE: per-row absmean scale (L2-optimal for binary), bit = (w >= 0 ? 1 : 0).
// Fused optional FP16 mirror write avoids a separate k_f32_to_f16 launch per weight matrix.
__global__ void k_quant_1bit_row_ste(const float* w, float* w_eff, __half* w_eff_f16,
                                     int32_t out_dim, int32_t in_dim, int32_t write_f16) {
    int32_t m = blockIdx.x;
    if (m >= out_dim) return;
    __shared__ double s_sum[256];
    const float* wr = w + static_cast<size_t>(m) * in_dim;
    float* er = w_eff + static_cast<size_t>(m) * in_dim;
    __half* eh = w_eff_f16 ? (w_eff_f16 + static_cast<size_t>(m) * in_dim) : nullptr;
    double acc = 0.0;
    for (int32_t k = threadIdx.x; k < in_dim; k += 256) {
        acc += fabs(static_cast<double>(wr[k]));
    }
    s_sum[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    float scale = fmaxf(1e-6f, static_cast<float>(s_sum[0] / static_cast<double>(in_dim)));
    __half hp = __float2half_rn(fminf(65504.0f, scale));
    __half hn = __float2half_rn(fmaxf(-65504.0f, -scale));
    for (int32_t k = threadIdx.x; k < in_dim; k += 256) {
        bool pos = (wr[k] >= 0.0f);
        er[k] = pos ? scale : -scale;
        if (write_f16) eh[k] = pos ? hp : hn;
    }
}

__global__ void k_quantize_x_ste_f16(const float* x, float* x_eff, __half* x_f16,
                                     int32_t M, int32_t D, int32_t write_f16) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_max[256];
    const float* xr = x + static_cast<size_t>(m) * D;
    float* yr = x_eff + static_cast<size_t>(m) * D;
    __half* yh = x_f16 ? (x_f16 + static_cast<size_t>(m) * D) : nullptr;
    float amax = 0.0f;
    for (int32_t d = threadIdx.x; d < D; d += 256) amax = fmaxf(amax, fabsf(xr[d]));
    s_max[threadIdx.x] = amax;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + s]);
        __syncthreads();
    }
    amax = s_max[0];
    if (amax == 0.0f) {
        for (int32_t d = threadIdx.x; d < D; d += 256) {
            yr[d] = 0.0f;
            if (write_f16) yh[d] = __float2half_rn(0.0f);
        }
        return;
    }
    float inv = 127.0f / amax, sc = amax / 127.0f;
    for (int32_t d = threadIdx.x; d < D; d += 256) {
        float qv = fminf(127.0f, fmaxf(-127.0f, rintf(xr[d] * inv))) * sc;
        yr[d] = qv;
        if (write_f16) yh[d] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, qv)));
    }
}

// Fused SwiGLU + absmax I8 STE quant + optional FP16 write for w_ff_down input.
__global__ void k_swiglu_xste_f16_fwd(const float* g, const float* u, float* act, float* xe, __half* xe_f16,
                                      int32_t M, int32_t F, int32_t use_ste, int32_t write_f16) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_max[256];
    const float* gr = g + static_cast<size_t>(m) * F;
    const float* ur = u + static_cast<size_t>(m) * F;
    float* ar = act + static_cast<size_t>(m) * F;
    float* er = xe + static_cast<size_t>(m) * F;
    __half* eh = xe_f16 ? (xe_f16 + static_cast<size_t>(m) * F) : nullptr;
    float amax = 0.0f;
    for (int32_t d = threadIdx.x; d < F; d += 256) {
        float gv = gr[d];
        float av = (gv * d_sigmoid(gv)) * ur[d];
        ar[d] = av;
        if (use_ste) amax = fmaxf(amax, fabsf(av));
    }
    if (use_ste) {
        s_max[threadIdx.x] = amax;
        __syncthreads();
        for (uint32_t s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + s]);
            __syncthreads();
        }
        amax = s_max[0];
    }
    float inv = (use_ste && amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float sc = (use_ste && amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    for (int32_t d = threadIdx.x; d < F; d += 256) {
        float av = ar[d];
        float qv = use_ste ? ((amax > 0.0f) ? fminf(127.0f, fmaxf(-127.0f, rintf(av * inv))) * sc : 0.0f) : av;
        er[d] = qv;
        if (write_f16) eh[d] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, qv)));
    }
}

__global__ void k_rmsnorm_fwd(const float* x, const float* w, float* y, float* inv_rms,
                              int32_t M, int32_t D, float eps) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_ss[256];
    const float* xr = x + static_cast<size_t>(m) * D;
    float* yr = y + static_cast<size_t>(m) * D;
    float ss = 0.0f;
    for (int32_t d = threadIdx.x; d < D; d += 256) ss += xr[d] * xr[d];
    s_ss[threadIdx.x] = ss;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_ss[threadIdx.x] += s_ss[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(s_ss[0] / static_cast<float>(D) + eps);
    if (threadIdx.x == 0) inv_rms[m] = inv;
    for (int32_t d = threadIdx.x; d < D; d += 256) yr[d] = xr[d] * inv * w[d];
}

// Fused RMSNorm + absmax I8 STE activation quant + optional FP16 write in 1 kernel (0 intermediate traffic for D<=512).
__global__ void k_rmsnorm_xste_f16_fwd(const float* x, const float* w, float* inv_rms,
                                       float* xe, __half* xe_f16,
                                       int32_t M, int32_t D, float eps, int32_t use_ste, int32_t write_f16) {
    int32_t m = blockIdx.x;
    if (m >= M) return;
    __shared__ float s_red[256];
    const int32_t tid = threadIdx.x;
    const float* xr = x + static_cast<size_t>(m) * D;
    float* er = xe + static_cast<size_t>(m) * D;
    __half* eh = xe_f16 ? (xe_f16 + static_cast<size_t>(m) * D) : nullptr;
    const bool reg_d = (D <= 512);
    float x0 = 0.0f, x1 = 0.0f, ss = 0.0f;
    if (reg_d) {
        if (tid < D) { x0 = xr[tid]; ss += x0 * x0; }
        if (tid + 256 < D) { x1 = xr[tid + 256]; ss += x1 * x1; }
    } else {
        for (int32_t d = tid; d < D; d += 256) { float v = xr[d]; ss += v * v; }
    }
    s_red[tid] = ss;
    __syncthreads();
    for (int32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) s_red[tid] += s_red[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(s_red[0] / static_cast<float>(D) + eps);
    if (tid == 0) inv_rms[m] = inv;
    __syncthreads();

    float y0 = 0.0f, y1 = 0.0f, amax = 0.0f;
    if (reg_d) {
        if (tid < D) { y0 = x0 * inv * w[tid]; amax = fmaxf(amax, fabsf(y0)); }
        if (tid + 256 < D) { y1 = x1 * inv * w[tid + 256]; amax = fmaxf(amax, fabsf(y1)); }
    } else {
        for (int32_t d = tid; d < D; d += 256) {
            float yv = xr[d] * inv * w[d];
            er[d] = yv;
            amax = fmaxf(amax, fabsf(yv));
        }
    }
    if (use_ste) {
        s_red[tid] = amax;
        __syncthreads();
        for (int32_t s = 128; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
            __syncthreads();
        }
        amax = s_red[0];
    }
    float qinv = (use_ste && amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float qsc = (use_ste && amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    if (reg_d) {
        if (tid < D) {
            float qv = use_ste ? ((amax > 0.0f) ? fminf(127.0f, fmaxf(-127.0f, rintf(y0 * qinv))) * qsc : 0.0f) : y0;
            er[tid] = qv;
            if (write_f16) eh[tid] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, qv)));
        }
        if (tid + 256 < D) {
            float qv = use_ste ? ((amax > 0.0f) ? fminf(127.0f, fmaxf(-127.0f, rintf(y1 * qinv))) * qsc : 0.0f) : y1;
            er[tid + 256] = qv;
            if (write_f16) eh[tid + 256] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, qv)));
        }
    } else {
        for (int32_t d = tid; d < D; d += 256) {
            float yv = er[d];
            float qv = use_ste ? ((amax > 0.0f) ? fminf(127.0f, fmaxf(-127.0f, rintf(yv * qinv))) * qsc : 0.0f) : yv;
            er[d] = qv;
            if (write_f16) eh[d] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, qv)));
        }
    }
}

__global__ void k_rmsnorm_bwd(const float* x, const float* w, const float* inv_rms,
                              const float* dy, float* dw, float* dx, int32_t M, int32_t D) {
    __shared__ float s_dot[256];
    const int32_t tid = threadIdx.x;
    const bool reg_d = (D <= 512);
    float dw_acc0 = 0.0f, dw_acc1 = 0.0f;

    // Grid-stride loop keeps dw in registers for D<=512 (avoids per-row L2 atomics).
    for (int32_t m = blockIdx.x; m < M; m += gridDim.x) {
        const float* xr = x + static_cast<size_t>(m) * D;
        const float* dyr = dy + static_cast<size_t>(m) * D;
        float* dxr = dx + static_cast<size_t>(m) * D;
        float inv = inv_rms[m];
        float dot = 0.0f;
        if (reg_d) {
            if (tid < D) {
                float xhat = xr[tid] * inv;
                dw_acc0 += dyr[tid] * xhat;
                dot += (dyr[tid] * w[tid]) * xhat;
            }
            if (tid + 256 < D) {
                int32_t d1 = tid + 256;
                float xhat = xr[d1] * inv;
                dw_acc1 += dyr[d1] * xhat;
                dot += (dyr[d1] * w[d1]) * xhat;
            }
        } else {
            for (int32_t d = tid; d < D; d += 256) {
                float xhat = xr[d] * inv;
                atomicAdd(&dw[d], dyr[d] * xhat);
                dot += (dyr[d] * w[d]) * xhat;
            }
        }
        s_dot[tid] = dot;
        __syncthreads();
        for (int32_t s = 128; s > 0; s >>= 1) {
            if (tid < s) s_dot[tid] += s_dot[tid + s];
            __syncthreads();
        }
        float c = s_dot[0] / static_cast<float>(D);
        for (int32_t d = tid; d < D; d += 256) {
            dxr[d] += inv * (dyr[d] * w[d] - (xr[d] * inv) * c);
        }
        __syncthreads();
    }
    if (reg_d) {
        if (tid < D) atomicAdd(&dw[tid], dw_acc0);
        if (tid + 256 < D) atomicAdd(&dw[tid + 256], dw_acc1);
    }
}

__global__ void k_swiglu_fwd(const float* g, const float* u, float* act, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i];
    act[i] = (gv * d_sigmoid(gv)) * u[i];
}

__global__ void k_swiglu_bwd(const float* g, const float* u, const float* d_act,
                             float* d_g, float* d_u, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i], s = d_sigmoid(gv), da = d_act[i];
    d_u[i] = da * (gv * s);
    d_g[i] = da * uv * s * (1.0f + gv * (1.0f - s));
}

__global__ void k_add(float* dst, const float* a, const float* b, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

__global__ void k_add_inplace(float* dst, const float* src, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_add_scaled_inplace(float* dst, const float* src, float alpha, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += alpha * src[i];
}

__global__ void k_copy_slice_2d(float* dst, int32_t dst_stride, int32_t dst_off,
                                const float* src, int32_t src_stride, int32_t src_off,
                                int32_t B, int32_t width) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * width;
    if (idx >= total) return;
    int32_t b = static_cast<int32_t>(idx / width);
    int32_t w = static_cast<int32_t>(idx % width);
    dst[static_cast<size_t>(b) * dst_stride + dst_off + w] =
        src[static_cast<size_t>(b) * src_stride + src_off + w];
}

__global__ void k_add_slice_2d_scaled(float* dst, int32_t dst_stride, int32_t dst_off,
                                      const float* src, int32_t src_stride, int32_t src_off,
                                      int32_t B, int32_t width, float alpha) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * width;
    if (idx >= total) return;
    int32_t b = static_cast<int32_t>(idx / width);
    int32_t w = static_cast<int32_t>(idx % width);
    dst[static_cast<size_t>(b) * dst_stride + dst_off + w] +=
        alpha * src[static_cast<size_t>(b) * src_stride + src_off + w];
}

__global__ void k_phaseb_prep_fwd(float* xb_in, const float* xb_state, const float* inj,
                                  const int32_t* r_thinks, int32_t r, int32_t B, int32_t T, int32_t Tb, int32_t Ta, int32_t D) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int32_t TbD = Tb * D;
    if (idx >= static_cast<int64_t>(B) * TbD) return;
    int32_t b = static_cast<int32_t>(idx / TbD);
    int32_t k = static_cast<int32_t>(idx % TbD);
    float val = xb_state[idx];
    if (r < r_thinks[b]) {
        float sb = rsqrtf(static_cast<float>(r_thinks[b]));
        val += sb * inj[static_cast<size_t>(b) * T * D + static_cast<size_t>(Ta) * D + k];
    }
    xb_in[idx] = val;
}

__global__ void k_phaseb_commit_fwd(float* xb_state, const float* xb_out,
                                    const int32_t* r_thinks, int32_t r, int32_t B, int32_t TbD) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(B) * TbD) return;
    int32_t b = static_cast<int32_t>(idx / TbD);
    if (r < r_thinks[b]) xb_state[idx] = xb_out[idx];
}

__global__ void k_phaseb_mask_bwd(float* dxb_blk, const float* dxb_state,
                                  const int32_t* r_thinks, int32_t r, int32_t B, int32_t TbD) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(B) * TbD) return;
    int32_t b = static_cast<int32_t>(idx / TbD);
    dxb_blk[idx] = (r < r_thinks[b]) ? dxb_state[idx] : 0.0f;
}

__global__ void k_phaseb_commit_bwd(float* dxb_state, float* dinj, const float* dxb_in,
                                    const int32_t* r_thinks, int32_t r, int32_t B, int32_t T, int32_t Tb, int32_t Ta, int32_t D) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int32_t TbD = Tb * D;
    if (idx >= static_cast<int64_t>(B) * TbD) return;
    int32_t b = static_cast<int32_t>(idx / TbD);
    int32_t k = static_cast<int32_t>(idx % TbD);
    if (r < r_thinks[b]) {
        float g = dxb_in[idx];
        float sb = rsqrtf(static_cast<float>(r_thinks[b]));
        dxb_state[idx] = g;
        dinj[static_cast<size_t>(b) * T * D + static_cast<size_t>(Ta) * D + k] += sb * g;
    }
}

__global__ void k_rope(float* vec, int32_t B, int32_t T, int32_t n_heads, int32_t Hd,
                       int32_t pos_offset, float theta, float sign) {
    int32_t pairs = Hd / 2;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * T * n_heads * pairs;
    if (idx >= total) return;
    int32_t p = static_cast<int32_t>(idx % pairs);
    int64_t rem = idx / pairs;
    int32_t h = static_cast<int32_t>(rem % n_heads);
    rem /= n_heads;
    int32_t t = static_cast<int32_t>(rem % T);
    int32_t b = static_cast<int32_t>(rem / T);
    int32_t i = p * 2;
    float freq = 1.0f / powf(theta, static_cast<float>(i) / static_cast<float>(Hd));
    float ang = static_cast<float>(pos_offset + t) * freq;
    float c = cosf(ang), s = sign * sinf(ang);
    float* ptr = vec + (static_cast<size_t>(b * T + t) * n_heads + h) * Hd + i;
    float v0 = ptr[0], v1 = ptr[1];
    ptr[0] = v0 * c - v1 * s;
    ptr[1] = v0 * s + v1 * c;
}

static constexpr int32_t kGlaChunk = 2;
static inline int32_t gla_n_ckpts(int32_t T) { return (T + kGlaChunk - 1) / kGlaChunk + 1; }

// GLA forward with CHUNK=2 checkpoints (FP16 when --fp16 for 4x less VRAM/traffic, FP32 when !fp16 for exact grad-check).
template <int32_t HD, typename TS>
__global__ void k_gla_fwd_col(const float* q, const float* k, const float* v, const float* alpha,
                              const TS* S_init, int32_t S_init_stride_b, int32_t S_init_off,
                              TS* S_ckpt, float* attn_out,
                              const int32_t* r_thinks, int32_t r_idx,
                              int32_t B, int32_t T, int32_t H, float inv_sqrt_hd) {
    int32_t bh = blockIdx.x;
    if (bh >= B * H) return;
    int32_t b = bh / H, h = bh % H;
    int32_t j = threadIdx.x;
    if (j >= HD) return;
    const int32_t D = H * HD;
    if (r_thinks && r_idx >= r_thinks[b]) {
        for (int32_t t = 0; t < T; ++t) attn_out[static_cast<size_t>(b * T + t) * D + h * HD + j] = 0.0f;
        return;
    }

    float r_S[HD];
    const size_t hd2 = static_cast<size_t>(HD) * HD;
    const int32_t n_ck = (T + 1) / 2 + 1;
    TS* s_b = S_ckpt + static_cast<size_t>(b) * n_ck * H * hd2;

    if (S_init) {
        const TS* si = S_init + static_cast<size_t>(b) * S_init_stride_b + S_init_off + static_cast<size_t>(h) * hd2;
        #pragma unroll
        for (int32_t i = 0; i < HD; ++i) {
            TS sv = si[i * HD + j];
            if constexpr (std::is_same_v<TS, __half>) r_S[i] = __half2float(sv);
            else r_S[i] = sv;
            s_b[static_cast<size_t>(h) * hd2 + i * HD + j] = sv;
        }
    } else {
        TS z;
        if constexpr (std::is_same_v<TS, __half>) z = __float2half_rn(0.0f);
        else z = 0.0f;
        #pragma unroll
        for (int32_t i = 0; i < HD; ++i) {
            r_S[i] = 0.0f;
            s_b[static_cast<size_t>(h) * hd2 + i * HD + j] = z;
        }
    }

    for (int32_t t = 0; t < T; ++t) {
        size_t off = static_cast<size_t>(b * T + t) * D + h * HD;
        const float* qh = q + off;
        const float* kh = k + off;
        const float* ah = alpha + off;
        float vj = v[off + j];
        float oj = 0.0f;
        bool save_ck = ((t & 1) == 1) || (t == T - 1);
        int32_t ck_slot = (t + 2) >> 1;
        TS* s_dst = save_ck ? (s_b + (static_cast<size_t>(ck_slot) * H + h) * hd2) : nullptr;
        #pragma unroll
        for (int32_t i = 0; i < HD; ++i) {
            float val = d_sigmoid(ah[i]) * r_S[i] + kh[i] * vj;
            r_S[i] = val;
            if (save_ck) {
                if constexpr (std::is_same_v<TS, __half>) s_dst[i * HD + j] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, val)));
                else s_dst[i * HD + j] = val;
            }
            oj += qh[i] * val;
        }
        attn_out[off + j] = oj * inv_sqrt_hd;
    }
}

// GLA backward with CHUNK=2 checkpoints: zero O(C^2) loop, 1 warp/head, 0 smem bloat -> max occupancy.
template <int32_t HD, typename TS>
__global__ void k_gla_bwd_col(const float* q, const float* k, const float* v, const float* alpha,
                              const TS* S_ckpt, const float* d_attn,
                              const float* dS_final, float* dS_init_out,
                              float* dq, float* dk, float* dv, float* dalpha,
                              const int32_t* r_thinks, int32_t r_idx,
                              int32_t B, int32_t T, int32_t H, float inv_sqrt_hd) {
    constexpr int32_t NWARPS = (HD + 31) / 32;
    int32_t bh = blockIdx.x;
    if (bh >= B * H) return;
    int32_t b = bh / H, h = bh % H;
    int32_t j = threadIdx.x;
    bool active = (j < HD);
    const int32_t D = H * HD;
    if (r_thinks && r_idx >= r_thinks[b]) {
        if (active) {
            for (int32_t t = 0; t < T; ++t) {
                size_t off = static_cast<size_t>(b * T + t) * D + h * HD;
                dq[off + j] = 0.0f; dk[off + j] = 0.0f; dv[off + j] = 0.0f; dalpha[off + j] = 0.0f;
            }
        }
        return;
    }
    int32_t wid = j >> 5;
    int32_t lane = j & 31;

    __shared__ float s_q[HD], s_k[HD], s_dec[HD];
    __shared__ float s_k0[HD], s_dec0[HD];
    __shared__ float s_wq[NWARPS * HD], s_wk[NWARPS * HD], s_wa[NWARPS * HD];

    float r_dS[HD];
    const size_t hd2 = static_cast<size_t>(HD) * HD;
    const int32_t n_ck = (T + 1) / 2 + 1;
    const TS* s_b = S_ckpt + static_cast<size_t>(b) * n_ck * H * hd2;

    if (dS_final && active) {
        const float* df = dS_final + (static_cast<size_t>(b) * H + h) * hd2;
        #pragma unroll
        for (int32_t i = 0; i < HD; ++i) r_dS[i] = df[i * HD + j];
    } else {
        #pragma unroll
        for (int32_t i = 0; i < HD; ++i) r_dS[i] = 0.0f;
    }

    for (int32_t t = T - 1; t >= 0; --t) {
        size_t off = static_cast<size_t>(b * T + t) * D + h * HD;
        bool is_odd = ((t & 1) == 1);
        size_t off0 = static_cast<size_t>(b * T + (t - 1)) * D + h * HD;
        if (active) {
            s_q[j] = q[off + j];
            s_k[j] = k[off + j];
            s_dec[j] = d_sigmoid(alpha[off + j]);
            if (is_odd) {
                s_k0[j] = k[off0 + j];
                s_dec0[j] = d_sigmoid(alpha[off0 + j]);
            }
        }
        float vj = active ? v[off + j] : 0.0f;
        float v0j = (active && is_odd) ? v[off0 + j] : 0.0f;
        float goj = active ? (d_attn[off + j] * inv_sqrt_hd) : 0.0f;
        float r_dv = 0.0f;
        const TS* S_ck = s_b + (static_cast<size_t>(t >> 1) * H + h) * hd2;
        __syncthreads();

        #pragma unroll
        for (int32_t i = 0; i < HD; ++i) {
            float dec = s_dec[i], ki = s_k[i], qi = s_q[i];
            float sp = 0.0f;
            if (active) {
                if constexpr (std::is_same_v<TS, __half>) sp = __half2float(S_ck[i * HD + j]);
                else sp = S_ck[i * HD + j];
            }
            if (is_odd && active) sp = s_dec0[i] * sp + s_k0[i] * v0j;
            float sc = dec * sp + ki * vj;
            float dsv = r_dS[i] + qi * goj;
            r_dv += dsv * ki;
            r_dS[i] = dsv * dec;
            float pq = sc * goj;
            float pk = dsv * vj;
            float pa = dsv * sp;
            #pragma unroll
            for (int32_t off_s = 16; off_s > 0; off_s >>= 1) {
                pq += __shfl_down_sync(0xffffffff, pq, off_s);
                pk += __shfl_down_sync(0xffffffff, pk, off_s);
                pa += __shfl_down_sync(0xffffffff, pa, off_s);
            }
            if (lane == 0) {
                s_wq[wid * HD + i] = pq;
                s_wk[wid * HD + i] = pk;
                s_wa[wid * HD + i] = pa;
            }
        }
        __syncthreads();
        if (active) {
            float sq = s_wq[j], sk = s_wk[j], sa = s_wa[j];
            if constexpr (NWARPS > 1) {
                sq += s_wq[HD + j];
                sk += s_wk[HD + j];
                sa += s_wa[HD + j];
            }
            float dj = s_dec[j];
            dq[off + j] = sq;
            dk[off + j] = sk;
            dalpha[off + j] = sa * dj * (1.0f - dj);
            dv[off + j] = r_dv;
        }
        __syncthreads();
    }
    if (dS_init_out && active) {
        float* di = dS_init_out + (static_cast<size_t>(b) * H + h) * hd2;
        #pragma unroll
        for (int32_t i = 0; i < HD; ++i) atomicAdd(&di[i * HD + j], r_dS[i]);
    }
}

template <typename TS>
static void launch_gla_fwd(const float* q, const float* k, const float* v, const float* alpha,
                           const TS* S_init, int32_t s_stride, int32_t s_off,
                           TS* S_hist, float* attn_out,
                           const int32_t* r_thinks, int32_t r_idx,
                           int32_t B, int32_t T, int32_t H, int32_t Hd, float inv_sqrt_hd) {
    if (Hd == 64) k_gla_fwd_col<64, TS><<<B * H, 64>>>(q, k, v, alpha, S_init, s_stride, s_off, S_hist, attn_out, r_thinks, r_idx, B, T, H, inv_sqrt_hd);
    else if (Hd == 32) k_gla_fwd_col<32, TS><<<B * H, 32>>>(q, k, v, alpha, S_init, s_stride, s_off, S_hist, attn_out, r_thinks, r_idx, B, T, H, inv_sqrt_hd);
    else if (Hd == 16) k_gla_fwd_col<16, TS><<<B * H, 16>>>(q, k, v, alpha, S_init, s_stride, s_off, S_hist, attn_out, r_thinks, r_idx, B, T, H, inv_sqrt_hd);
    else if (Hd == 8) k_gla_fwd_col<8, TS><<<B * H, 8>>>(q, k, v, alpha, S_init, s_stride, s_off, S_hist, attn_out, r_thinks, r_idx, B, T, H, inv_sqrt_hd);
    else { std::cerr << "Unsupported GLA head_dim=" << Hd << "\n"; std::exit(1); }
}

template <typename TS>
static void launch_gla_bwd(const float* q, const float* k, const float* v, const float* alpha,
                           const TS* S_hist, const float* d_attn,
                           const float* dS_final, float* dS_init_out,
                           float* dq, float* dk, float* dv, float* dalpha,
                           const int32_t* r_thinks, int32_t r_idx,
                           int32_t B, int32_t T, int32_t H, int32_t Hd, float inv_sqrt_hd) {
    if (Hd == 64) k_gla_bwd_col<64, TS><<<B * H, 64>>>(q, k, v, alpha, S_hist, d_attn, dS_final, dS_init_out, dq, dk, dv, dalpha, r_thinks, r_idx, B, T, H, inv_sqrt_hd);
    else if (Hd == 32) k_gla_bwd_col<32, TS><<<B * H, 32>>>(q, k, v, alpha, S_hist, d_attn, dS_final, dS_init_out, dq, dk, dv, dalpha, r_thinks, r_idx, B, T, H, inv_sqrt_hd);
    else if (Hd == 16) k_gla_bwd_col<16, TS><<<B * H, 32>>>(q, k, v, alpha, S_hist, d_attn, dS_final, dS_init_out, dq, dk, dv, dalpha, r_thinks, r_idx, B, T, H, inv_sqrt_hd);
    else if (Hd == 8) k_gla_bwd_col<8, TS><<<B * H, 32>>>(q, k, v, alpha, S_hist, d_attn, dS_final, dS_init_out, dq, dk, dv, dalpha, r_thinks, r_idx, B, T, H, inv_sqrt_hd);
    else { std::cerr << "Unsupported GLA head_dim=" << Hd << "\n"; std::exit(1); }
}

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}
__device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

// ============================================================================
// Tensor-Core Batched GQA (zero KV duplication via QT = kv_mul * T per (b, kvh))
// ============================================================================
__global__ void k_pack_q_bh(const float* src, float* dst_f32, __half* dst_f16,
                            int32_t B, int32_t T, int32_t H, int32_t Hd, int32_t write_f16) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * T * H * Hd;
    if (idx >= total) return;
    int32_t d = static_cast<int32_t>(idx % Hd);
    int64_t rem = idx / Hd;
    int32_t h = static_cast<int32_t>(rem % H);
    rem /= H;
    int32_t t = static_cast<int32_t>(rem % T);
    int32_t b = static_cast<int32_t>(rem / T);
    size_t dst_idx = (static_cast<size_t>(b * H + h) * T + t) * Hd + d;
    float v = src[idx];
    if (write_f16) dst_f16[dst_idx] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, v)));
    else dst_f32[dst_idx] = v;
}

__global__ void k_unpack_q_bh(const float* src_bh, float* dst,
                              int32_t B, int32_t T, int32_t H, int32_t Hd) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * T * H * Hd;
    if (idx >= total) return;
    int32_t d = static_cast<int32_t>(idx % Hd);
    int64_t rem = idx / Hd;
    int32_t h = static_cast<int32_t>(rem % H);
    rem /= H;
    int32_t t = static_cast<int32_t>(rem % T);
    int32_t b = static_cast<int32_t>(rem / T);
    size_t src_idx = (static_cast<size_t>(b * H + h) * T + t) * Hd + d;
    dst[idx] = src_bh[src_idx];
}

__global__ void k_pack_kv_bh(const float* kv, const float* kv_prefix, float* dst_f32, __half* dst_f16,
                             int32_t B, int32_t T, int32_t Hkv, int32_t Hd,
                             int32_t prefix_len, int32_t W_pad, int32_t write_f16) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * Hkv * W_pad * Hd;
    if (idx >= total) return;
    int32_t d = static_cast<int32_t>(idx % Hd);
    int64_t rem = idx / Hd;
    int32_t j = static_cast<int32_t>(rem % W_pad);
    rem /= W_pad;
    int32_t kvh = static_cast<int32_t>(rem % Hkv);
    int32_t b = static_cast<int32_t>(rem / Hkv);
    int32_t W = prefix_len + T;
    int32_t kv_dim = Hkv * Hd;
    float v = 0.0f;
    if (j < prefix_len) v = kv_prefix[(static_cast<size_t>(b) * prefix_len + j) * kv_dim + kvh * Hd + d];
    else if (j < W) v = kv[static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd + d];
    if (write_f16) dst_f16[idx] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, v)));
    else dst_f32[idx] = v;
}

__global__ void k_unpack_kv_bh(const float* src_bh, float* dst_kv, float* dst_prefix_add,
                               const int32_t* r_thinks, int32_t r_idx,
                               int32_t B, int32_t T, int32_t Hkv, int32_t Hd,
                               int32_t prefix_len, int32_t W_pad) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int32_t W = prefix_len + T;
    int64_t total = static_cast<int64_t>(B) * Hkv * W * Hd;
    if (idx >= total) return;
    int32_t d = static_cast<int32_t>(idx % Hd);
    int64_t rem = idx / Hd;
    int32_t j = static_cast<int32_t>(rem % W);
    rem /= W;
    int32_t kvh = static_cast<int32_t>(rem % Hkv);
    int32_t b = static_cast<int32_t>(rem / Hkv);
    int32_t kv_dim = Hkv * Hd;
    if (r_thinks && r_idx >= r_thinks[b]) {
        if (j >= prefix_len) dst_kv[static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd + d] = 0.0f;
        return;
    }
    float v = src_bh[(static_cast<size_t>(b * Hkv + kvh) * W_pad + j) * Hd + d];
    if (j < prefix_len) dst_prefix_add[(static_cast<size_t>(b) * prefix_len + j) * kv_dim + kvh * Hd + d] += v;
    else dst_kv[static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd + d] = v;
}

// Register softmax over W_pad <= 128 (4 regs/lane, 0 smem scores, 1 warp per query row).
__global__ void k_gqa_softmax_bias(const float* scores, const float* rel_bias,
                                   float* p_f32, __half* p_f16,
                                   const int32_t* r_thinks, int32_t r_idx,
                                   int32_t B, int32_t T, int32_t H,
                                   int32_t prefix_len, int32_t W_pad,
                                   int32_t window_size, int32_t bidir_prefix, int32_t sq_off,
                                   float inv_sqrt_hd, int32_t write_f16) {
    int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int32_t lane = threadIdx.x & 31;
    if (row >= B * H * T) return;
    int32_t t = row % T;
    int32_t bh = row / T;
    int32_t h = bh % H;
    int32_t b = bh / H;
    size_t base = static_cast<size_t>(row) * W_pad;

    if (r_thinks && r_idx >= r_thinks[b]) {
        __half hz = __float2half_rn(0.0f);
        for (int32_t j = lane; j < W_pad; j += 32) {
            if (write_f16) p_f16[base + j] = hz;
            else p_f32[base + j] = 0.0f;
        }
        return;
    }

    int32_t W = prefix_len + T;
    int32_t abs_t = prefix_len + t;
    int32_t j_end = (bidir_prefix > 0 && abs_t < bidir_prefix) ? min(W - 1, bidir_prefix - 1) : abs_t;
    int32_t j0 = max(0, j_end - window_size + 1);
    const float* rb_h = rel_bias ? (rel_bias + h * 225) : nullptr;
    int32_t sq_t = abs_t - sq_off;
    int32_t tr = sq_t >> 3, tc = sq_t & 7;

    float reg[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float lm = -1e30f;
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        int32_t j = lane + k * 32;
        if (j >= j0 && j <= j_end && j < W_pad) {
            float s = scores[base + j] * inv_sqrt_hd;
            int32_t sq_j = j - sq_off;
            if (rb_h && sq_t >= 0 && sq_t < 64 && sq_j >= 0 && sq_j < 64) {
                s += rb_h[(tr - (sq_j >> 3) + 7) * 15 + (tc - (sq_j & 7) + 7)];
            }
            reg[k] = s;
            lm = fmaxf(lm, s);
        }
    }
    float max_s = warp_max_all(lm);
    float ls = 0.0f;
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        int32_t j = lane + k * 32;
        if (j >= j0 && j <= j_end && j < W_pad) {
            float e = expf(reg[k] - max_s);
            reg[k] = e;
            ls += e;
        } else {
            reg[k] = 0.0f;
        }
    }
    float inv_e = 1.0f / (warp_sum_all(ls) + 1e-9f);
    #pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
        int32_t j = lane + k * 32;
        if (j < W_pad) {
            float p = reg[k] * inv_e;
            if (write_f16) p_f16[base + j] = __float2half_rn(p);
            else p_f32[base + j] = p;
        }
    }
}

// Register softmax backward + smem-buffered rel_bias_g (1 block per (b, h), 4 warps = 128 threads, 1 flush per head).
__global__ void k_gqa_softmax_bwd_bias(const float* p_f32, const __half* p_f16, const float* dp_buf,
                                       float* ds_f32, __half* ds_f16, float* rel_bias_g,
                                       const int32_t* r_thinks, int32_t r_idx,
                                       int32_t B, int32_t T, int32_t H,
                                       int32_t prefix_len, int32_t W_pad,
                                       int32_t window_size, int32_t bidir_prefix, int32_t sq_off,
                                       float inv_sqrt_hd, int32_t use_f16) {
    int32_t bh = blockIdx.x;
    if (bh >= B * H) return;
    int32_t b = bh / H, h = bh % H;
    int32_t wid = threadIdx.x >> 5;
    int32_t lane = threadIdx.x & 31;
    int32_t nwarps = blockDim.x >> 5;

    if (r_thinks && r_idx >= r_thinks[b]) {
        __half hz = __float2half_rn(0.0f);
        for (int32_t t = wid; t < T; t += nwarps) {
            size_t base = static_cast<size_t>(bh * T + t) * W_pad;
            for (int32_t j = lane; j < W_pad; j += 32) {
                if (use_f16) ds_f16[base + j] = hz;
                else ds_f32[base + j] = 0.0f;
            }
        }
        return;
    }

    __shared__ float s_rel_g[225];
    if (rel_bias_g) {
        for (int32_t i = threadIdx.x; i < 225; i += blockDim.x) s_rel_g[i] = 0.0f;
        __syncthreads();
    }

    int32_t W = prefix_len + T;
    for (int32_t t = wid; t < T; t += nwarps) {
        int32_t abs_t = prefix_len + t;
        int32_t j_end = (bidir_prefix > 0 && abs_t < bidir_prefix) ? min(W - 1, bidir_prefix - 1) : abs_t;
        int32_t j0 = max(0, j_end - window_size + 1);
        int32_t sq_t = abs_t - sq_off;
        int32_t tr = sq_t >> 3, tc = sq_t & 7;
        size_t base = static_cast<size_t>(bh * T + t) * W_pad;
        float rp[4] = {}, rdp[4] = {};
        float ldot = 0.0f;
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            int32_t j = lane + k * 32;
            if (j >= j0 && j <= j_end && j < W_pad) {
                float p = use_f16 ? __half2float(p_f16[base + j]) : p_f32[base + j];
                float dp = dp_buf[base + j];
                rp[k] = p;
                rdp[k] = dp;
                ldot += p * dp;
            }
        }
        float dot_p_dp = warp_sum_all(ldot);
        #pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
            int32_t j = lane + k * 32;
            if (j < W_pad) {
                float raw_ds = 0.0f;
                if (j >= j0 && j <= j_end) {
                    raw_ds = rp[k] * (rdp[k] - dot_p_dp);
                    int32_t sq_j = j - sq_off;
                    if (rel_bias_g && sq_t >= 0 && sq_t < 64 && sq_j >= 0 && sq_j < 64) {
                        int32_t rbi = (tr - (sq_j >> 3) + 7) * 15 + (tc - (sq_j & 7) + 7);
                        atomicAdd(&s_rel_g[rbi], raw_ds);
                    }
                }
                float ds = raw_ds * inv_sqrt_hd;
                if (use_f16) ds_f16[base + j] = __float2half_rn(fminf(65504.0f, fmaxf(-65504.0f, ds)));
                else ds_f32[base + j] = ds;
            }
        }
    }
    if (rel_bias_g) {
        __syncthreads();
        for (int32_t i = threadIdx.x; i < 225; i += blockDim.x) {
            float v = s_rel_g[i];
            if (v != 0.0f) atomicAdd(&rel_bias_g[h * 225 + i], v);
        }
    }
}

static inline void gemm_rm_batched_f16(cublasHandle_t cublas,
                                       int32_t M, int32_t N, int32_t K,
                                       const __half* A, bool transA, int64_t strideA,
                                       const __half* B, bool transB, int64_t strideB,
                                       float* C, int64_t strideC, float beta, int32_t batchCount) {
    const float alpha = 1.0f;
    cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t ldb = transB ? K : N;
    int32_t lda = transA ? M : K;
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        cublas, op_b, op_a, N, M, K, &alpha,
        B, CUDA_R_16F, ldb, strideB,
        A, CUDA_R_16F, lda, strideA,
        &beta, C, CUDA_R_32F, N, strideC,
        batchCount, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static inline void gemm_rm_batched_f32(cublasHandle_t cublas,
                                       int32_t M, int32_t N, int32_t K,
                                       const float* A, bool transA, int64_t strideA,
                                       const float* B, bool transB, int64_t strideB,
                                       float* C, int64_t strideC, float beta, int32_t batchCount) {
    const float alpha = 1.0f;
    cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t ldb = transB ? K : N;
    int32_t lda = transA ? M : K;
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        cublas, op_b, op_a, N, M, K, &alpha,
        B, ldb, strideB,
        A, lda, strideA,
        &beta, C, N, strideC, batchCount));
}

// Gather rows from [B*T, D] into [R, D] for batched unmasked lm_head
__global__ void k_gather_rows(const float* src, const int32_t* row_idxs, float* dst, int32_t R, int32_t D) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(R) * D) return;
    int32_t r = static_cast<int32_t>(idx / D);
    int32_t d = static_cast<int32_t>(idx % D);
    dst[idx] = src[static_cast<size_t>(row_idxs[r]) * D + d];
}

__global__ void k_scatter_add_rows(float* dst, const int32_t* row_idxs, const float* src, int32_t R, int32_t D) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(R) * D) return;
    int32_t r = static_cast<int32_t>(idx / D);
    int32_t d = static_cast<int32_t>(idx % D);
    atomicAdd(&dst[static_cast<size_t>(row_idxs[r]) * D + d], src[idx]);
}

// Softmax + CE loss + dlogits on full vocab [R, V] (1 block per row).
__global__ void k_ce_full_bwd(const float* logits, const uint16_t* tgts,
                              const float* wts, const float* lss,
                              float* dlogits, float* d_loss, int32_t R, int32_t V) {
    int32_t r = blockIdx.x;
    if (r >= R) return;
    __shared__ double s_d[256];
    __shared__ float s_f[256];
    const float* lr = logits + static_cast<size_t>(r) * V;
    float* dlr = dlogits + static_cast<size_t>(r) * V;

    float lm = -1e30f;
    for (int32_t v = threadIdx.x; v < V; v += 256) lm = fmaxf(lm, lr[v]);
    s_f[threadIdx.x] = lm;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_f[threadIdx.x] = fmaxf(s_f[threadIdx.x], s_f[threadIdx.x + s]);
        __syncthreads();
    }
    float max_l = s_f[0];
    __syncthreads();

    double le = 0.0;
    for (int32_t v = threadIdx.x; v < V; v += 256) le += static_cast<double>(expf(lr[v] - max_l));
    s_d[threadIdx.x] = le;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_d[threadIdx.x] += s_d[threadIdx.x + s];
        __syncthreads();
    }
    double inv_e = 1.0 / (s_d[0] + 1e-12);
    __syncthreads();

    uint16_t tgt = tgts[r];
    float wt = wts[r], ls = lss[r];
    double logp_sum = 0.0;
    if (ls > 0.0f) {
        float uni = ls / static_cast<float>(V);
        for (int32_t v = threadIdx.x; v < V; v += 256) {
            float p = static_cast<float>(static_cast<double>(expf(lr[v] - max_l)) * inv_e);
            logp_sum += static_cast<double>(logf(fmaxf(1e-12f, p)));
            float q = uni + ((v == tgt) ? (1.0f - ls) : 0.0f);
            dlr[v] = (p - q) * wt;
        }
        s_d[threadIdx.x] = logp_sum;
        __syncthreads();
        for (uint32_t s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_d[threadIdx.x] += s_d[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float pt = static_cast<float>(static_cast<double>(expf(lr[tgt] - max_l)) * inv_e);
            float loss = -wt * ((1.0f - ls) * logf(fmaxf(1e-12f, pt)) + uni * static_cast<float>(s_d[0]));
            atomicAdd(d_loss, loss);
        }
    } else {
        for (int32_t v = threadIdx.x; v < V; v += 256) {
            float p = static_cast<float>(static_cast<double>(expf(lr[v] - max_l)) * inv_e);
            dlr[v] = (p - ((v == tgt) ? 1.0f : 0.0f)) * wt;
        }
        if (threadIdx.x == 0) {
            float pt = static_cast<float>(static_cast<double>(expf(lr[tgt] - max_l)) * inv_e);
            atomicAdd(d_loss, -wt * logf(fmaxf(1e-12f, pt)));
        }
    }
}

// Legal-move masked CE on root move targets (1 block per masked target item, blockDim=64).
// Writes gradients directly into dh_final & embed_g via atomicAdd.
static constexpr int32_t kMaxLegalPerSample = 256;

__global__ void k_masked_ce_fwd_bwd(const float* h_final, const float* embed,
                                    const int32_t* h_rows, const int32_t* sample_idxs,
                                    const uint16_t* tgts, const float* wts, const float* lss,
                                    const int32_t* legal_counts, const uint16_t* legal_ids,
                                    float* dh_final, float* embed_g, float* d_loss,
                                    int32_t R, int32_t D) {
    int32_t r = blockIdx.x;
    if (r >= R) return;
    __shared__ float s_logits[kMaxLegalPerSample];
    __shared__ float s_probs[kMaxLegalPerSample];
    __shared__ int32_t s_tgt_pos;
    int32_t b = sample_idxs[r];
    int32_t K = legal_counts[b];
    if (K <= 0 || K > kMaxLegalPerSample) return;
    const float* h = h_final + static_cast<size_t>(h_rows[r]) * D;
    const uint16_t* lids = legal_ids + static_cast<size_t>(b) * kMaxLegalPerSample;
    uint16_t tgt = tgts[r];

    if (threadIdx.x == 0) s_tgt_pos = -1;
    __syncthreads();
    for (int32_t i = threadIdx.x; i < K; i += blockDim.x) {
        uint16_t v = lids[i];
        if (v == tgt) s_tgt_pos = i;
        const float* er = embed + static_cast<size_t>(v) * D;
        float dot = 0.0f;
        for (int32_t d = 0; d < D; ++d) dot += er[d] * h[d];
        s_logits[i] = dot;
    }
    __syncthreads();
    if (s_tgt_pos < 0) return; // Target fallback handled on host if ever illegal

    if (threadIdx.x == 0) {
        float max_l = -1e30f;
        for (int32_t i = 0; i < K; ++i) max_l = fmaxf(max_l, s_logits[i]);
        double sum_e = 0.0;
        for (int32_t i = 0; i < K; ++i) {
            float e = expf(s_logits[i] - max_l);
            s_probs[i] = e;
            sum_e += e;
        }
        float inv_e = static_cast<float>(1.0 / (sum_e + 1e-12));
        for (int32_t i = 0; i < K; ++i) s_probs[i] *= inv_e;
        float wt = wts[r], ls = lss[r];
        if (ls > 0.0f) {
            float uni = ls / static_cast<float>(K);
            double slp = 0.0;
            for (int32_t i = 0; i < K; ++i) slp += static_cast<double>(logf(fmaxf(1e-12f, s_probs[i])));
            float loss = -wt * ((1.0f - ls) * logf(fmaxf(1e-12f, s_probs[s_tgt_pos])) + uni * static_cast<float>(slp));
            atomicAdd(d_loss, loss);
        } else {
            atomicAdd(d_loss, -wt * logf(fmaxf(1e-12f, s_probs[s_tgt_pos])));
        }
    }
    __syncthreads();

    float wt = wts[r], ls = lss[r];
    float uni = (ls > 0.0f) ? (ls / static_cast<float>(K)) : 0.0f;
    float* dh = dh_final + static_cast<size_t>(h_rows[r]) * D;
    for (int32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float hd = h[d];
        float dh_acc = 0.0f;
        for (int32_t i = 0; i < K; ++i) {
            float q = (ls > 0.0f) ? (uni + (i == s_tgt_pos ? (1.0f - ls) : 0.0f)) : (i == s_tgt_pos ? 1.0f : 0.0f);
            float g = (s_probs[i] - q) * wt;
            uint16_t v = lids[i];
            dh_acc += embed[static_cast<size_t>(v) * D + d] * g;
            atomicAdd(&embed_g[static_cast<size_t>(v) * D + d], hd * g);
        }
        atomicAdd(&dh[d], dh_acc);
    }
}

__global__ void k_grad_sq_sum(const float* g, int64_t n, double* out) {
    __shared__ double s[256];
    double acc = 0.0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        double v = static_cast<double>(g[i]);
        acc += v * v;
    }
    s[threadIdx.x] = acc;
    __syncthreads();
    for (uint32_t k = 128; k > 0; k >>= 1) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, s[0]);
}

__global__ void k_adamw_ema(float* w, const float* g, float* m, float* v, float* ema_w,
                            int64_t n, float lr, float b1, float b2, float eps, float wd,
                            float bc1, float bc2, float gscale, float ema_decay, int32_t use_ema) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float mh = mi / bc1;
    float vh = vi / bc2;
    float wi = w[i] * (1.0f - lr * wd) - lr * (mh / (sqrtf(vh) + eps));
    w[i] = wi;
    if (use_ema) ema_w[i] = ema_decay * ema_w[i] + (1.0f - ema_decay) * wi;
}

// Per-Square Safety Head (occupied-masked + capped class weights):
// atk_opp & def_me on all 64 squares; undef_atk, pin, see_bucket ONLY on occupied squares.
__global__ void k_sq_safety_fwd_bwd(const float* h_final, const float* sq_w, const float* sq_b,
                                    const uint8_t* sq_tgts, const float* sample_wts,
                                    float* dh_final, float* sq_w_g, float* sq_b_g, float* d_loss, float* d_sq_loss,
                                    int32_t B, int32_t T, int32_t D, int32_t sq_off,
                                    float pos_w_undef, float pos_w_pin, float see_w_lose, float see_w_win) {
    int32_t row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int32_t lane = threadIdx.x & 31;
    if (row >= B * 64) return;
    int32_t b = row >> 6;
    int32_t sq = row & 63;
    float wt = sample_wts[b];
    if (wt <= 0.0f) return;

    const float* h = h_final + (static_cast<size_t>(b) * T + sq_off + sq) * D;
    float z[7];
    for (int32_t c = 0; c < 7; ++c) {
        const float* wc = sq_w + static_cast<size_t>(c) * D;
        float acc = 0.0f;
        for (int32_t d = lane; d < D; d += 32) acc += wc[d] * h[d];
        z[c] = warp_sum_all(acc) + sq_b[c];
    }

    uint8_t flag = sq_tgts[row];
    bool occ = (flag & SQF_OCCUPIED) != 0;
    float dz[7] = {};
    float loss_sq = 0.0f;
    for (int32_t c = 0; c < 2; ++c) {
        float y = ((flag >> c) & 1u) ? 1.0f : 0.0f;
        float zv = z[c];
        loss_sq += fmaxf(zv, 0.0f) - zv * y + logf(1.0f + expf(-fabsf(zv)));
        dz[c] = (d_sigmoid(zv) - y) * wt;
    }
    if (occ) {
        for (int32_t c = 2; c < 4; ++c) {
            float y = ((flag >> c) & 1u) ? 1.0f : 0.0f;
            float pw = (c == 2) ? pos_w_undef : pos_w_pin;
            float a = pw * y + (1.0f - y);
            float zv = z[c];
            loss_sq += pw * y * fmaxf(-zv, 0.0f) + (1.0f - y) * fmaxf(zv, 0.0f) + a * logf(1.0f + expf(-fabsf(zv)));
            dz[c] = (a * d_sigmoid(zv) - pw * y) * wt;
        }
        int32_t sb = (flag >> SQF_SEE_SHIFT) & SQF_SEE_MASK;
        if (sb > 2) sb = 1;
        float sw_c = (sb == 0) ? see_w_lose : ((sb == 2) ? see_w_win : 1.0f);
        float mz = fmaxf(z[4], fmaxf(z[5], z[6]));
        float e0 = expf(z[4] - mz), e1 = expf(z[5] - mz), e2 = expf(z[6] - mz);
        float inv_e = 1.0f / (e0 + e1 + e2 + 1e-12f);
        float p[3] = {e0 * inv_e, e1 * inv_e, e2 * inv_e};
        loss_sq += -sw_c * logf(fmaxf(1e-12f, p[sb]));
        for (int32_t k = 0; k < 3; ++k) dz[4 + k] = sw_c * (p[k] - (k == sb ? 1.0f : 0.0f)) * wt;
    }

    if (lane == 0) {
        for (int32_t c = 0; c < 7; ++c) if (dz[c] != 0.0f) atomicAdd(&sq_b_g[c], dz[c]);
        float lw = loss_sq * wt;
        atomicAdd(d_loss, lw);
        if (d_sq_loss) atomicAdd(d_sq_loss, lw);
    }
    float* dh = dh_final + (static_cast<size_t>(b) * T + sq_off + sq) * D;
    for (int32_t d = lane; d < D; d += 32) {
        float hd = h[d];
        float dh_acc = 0.0f;
        for (int32_t c = 0; c < 7; ++c) {
            if (dz[c] == 0.0f) continue;
            dh_acc += sq_w[static_cast<size_t>(c) * D + d] * dz[c];
            atomicAdd(&sq_w_g[static_cast<size_t>(c) * D + d], dz[c] * hd);
        }
        dh[d] += dh_acc;
    }
}

// Pairwise Keep-vs-Blunder Loss: -log(sigmoid(logit(good) - logit(bad))).
__global__ void k_pairwise_rank_fwd_bwd(const float* h_final, const float* embed,
                                        const int32_t* h_rows, const uint16_t* good_ids,
                                        const uint16_t* bad_ids, const float* wts,
                                        float* dh_final, float* embed_g, float* d_loss, float* d_pair_loss,
                                        int32_t R, int32_t D) {
    int32_t r = blockIdx.x;
    if (r >= R) return;
    __shared__ float s_red[64];
    const float* h = h_final + static_cast<size_t>(h_rows[r]) * D;
    uint16_t gid = good_ids[r];
    uint16_t bid = bad_ids[r];
    const float* eg = embed + static_cast<size_t>(gid) * D;
    const float* eb = embed + static_cast<size_t>(bid) * D;

    float part = 0.0f;
    for (int32_t d = threadIdx.x; d < D; d += 64) part += (eg[d] - eb[d]) * h[d];
    s_red[threadIdx.x] = part;
    __syncthreads();
    for (uint32_t s = 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    float diff = s_red[0];
    float wt = wts[r];
    float sig_neg = (diff >= 0.0f) ? (expf(-diff) / (1.0f + expf(-diff))) : (1.0f / (1.0f + expf(diff)));
    float coeff = -wt * sig_neg;
    if (threadIdx.x == 0) {
        float loss = wt * (fmaxf(-diff, 0.0f) + logf(1.0f + expf(-fabsf(diff))));
        atomicAdd(d_loss, loss);
        if (d_pair_loss) atomicAdd(d_pair_loss, loss);
    }
    float* dh = dh_final + static_cast<size_t>(h_rows[r]) * D;
    float* egg = embed_g + static_cast<size_t>(gid) * D;
    float* ebg = embed_g + static_cast<size_t>(bid) * D;
    for (int32_t d = threadIdx.x; d < D; d += 64) {
        float hd = h[d];
        atomicAdd(&dh[d], coeff * (eg[d] - eb[d]));
        atomicAdd(&egg[d], coeff * hd);
        atomicAdd(&ebg[d], -coeff * hd);
    }
}

// Auxiliary p_halt head (D -> 1): BCE predicting <L> (y=0) vs <H> (y=1).
__global__ void k_halt_bce_fwd_bwd(const float* h_final, const float* halt_w, const float* halt_b,
                                   const int32_t* h_rows, const float* tgts, const float* wts,
                                   float* dh_final, float* halt_w_g, float* halt_b_g, float* d_loss, float* d_halt_loss,
                                   int32_t R, int32_t D) {
    int32_t r = blockIdx.x;
    if (r >= R) return;
    __shared__ float s_red[64];
    const float* h = h_final + static_cast<size_t>(h_rows[r]) * D;
    float part = 0.0f;
    for (int32_t d = threadIdx.x; d < D; d += 64) part += halt_w[d] * h[d];
    s_red[threadIdx.x] = part;
    __syncthreads();
    for (uint32_t s = 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    float z = s_red[0] + halt_b[0];
    float y = tgts[r];
    float wt = wts[r];
    float dz = (d_sigmoid(z) - y) * wt;
    if (threadIdx.x == 0) {
        float loss = wt * (fmaxf(z, 0.0f) - z * y + logf(1.0f + expf(-fabsf(z))));
        atomicAdd(halt_b_g, dz);
        atomicAdd(d_loss, loss);
        if (d_halt_loss) atomicAdd(d_halt_loss, loss);
    }
    float* dh = dh_final + static_cast<size_t>(h_rows[r]) * D;
    for (int32_t d = threadIdx.x; d < D; d += 64) {
        atomicAdd(&dh[d], dz * halt_w[d]);
        atomicAdd(&halt_w_g[d], dz * h[d]);
    }
}

struct HaltItem {
    int32_t h_row = 0;
    float tgt = 1.0f;
    float wt = 0.0f;
};

struct PairItem {
    int32_t h_row = 0;
    uint16_t good = 0;
    uint16_t bad = 0;
    float wt = 0.0f;
};

// Training-only Value Head (D -> 1 tanh) for self-play RL outcome z in [-1, 1] (excluded from BL19).
__global__ void k_value_mse_fwd_bwd(const float* h_final, const float* val_w, const float* val_b,
                                    const int32_t* h_rows, const float* tgts, const float* wts,
                                    float* dh_final, float* val_w_g, float* val_b_g,
                                    float* d_loss, float* d_val_loss,
                                    int32_t R, int32_t D) {
    int32_t r = blockIdx.x;
    if (r >= R) return;
    __shared__ float s_red[64];
    const float* h = h_final + static_cast<size_t>(h_rows[r]) * D;
    float part = 0.0f;
    for (int32_t d = threadIdx.x; d < D; d += 64) part += val_w[d] * h[d];
    s_red[threadIdx.x] = part;
    __syncthreads();
    for (uint32_t s = 32; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
        __syncthreads();
    }
    float v = tanhf(s_red[0] + val_b[0]);
    float err = v - tgts[r];
    float wt = wts[r];
    float dz = wt * 2.0f * err * (1.0f - v * v);
    if (threadIdx.x == 0) {
        float loss = wt * err * err;
        atomicAdd(val_b_g, dz);
        atomicAdd(d_loss, loss);
        if (d_val_loss) atomicAdd(d_val_loss, err * err);
    }
    float* dh = dh_final + static_cast<size_t>(h_rows[r]) * D;
    for (int32_t d = threadIdx.x; d < D; d += 64) {
        atomicAdd(&dh[d], dz * val_w[d]);
        atomicAdd(&val_w_g[d], dz * h[d]);
    }
}

// Fused legal-move Soft-CE(pi_PUCT) + Anchor KL(kl_beta * KL(p_ref || p)).
__global__ void k_soft_policy_kl_fwd_bwd(const float* h_final, const float* embed,
                                         const int32_t* h_rows, const int32_t* sidxs,
                                         const float* wts, float kl_beta,
                                         const int32_t* legal_cnts, const uint16_t* legal_ids,
                                         const float* legal_pi, const float* legal_ref,
                                         float* dh_final, float* embed_g,
                                         float* d_loss, float* d_kl_sum,
                                         int32_t R, int32_t D) {
    int32_t r = blockIdx.x;
    if (r >= R) return;
    int32_t si = sidxs[r];
    int32_t K = legal_cnts[si];
    if (K <= 0) return;
    __shared__ float s_logits[kMaxLegalPerSample];
    __shared__ float s_probs[kMaxLegalPerSample];
    __shared__ float s_dz[kMaxLegalPerSample];
    __shared__ float s_red[64];
    const uint16_t* lids = legal_ids + static_cast<size_t>(si) * kMaxLegalPerSample;
    const float* pis = legal_pi + static_cast<size_t>(si) * kMaxLegalPerSample;
    const float* refs = legal_ref ? (legal_ref + static_cast<size_t>(si) * kMaxLegalPerSample) : nullptr;
    const float* h = h_final + static_cast<size_t>(h_rows[r]) * D;
    float wt = wts[r];
    float kb = refs ? kl_beta : 0.0f;

    float lmax = -1e30f;
    for (int32_t k = 0; k < K; ++k) {
        const float* e = embed + static_cast<size_t>(lids[k]) * D;
        float part = 0.0f;
        for (int32_t d = threadIdx.x; d < D; d += 64) part += e[d] * h[d];
        s_red[threadIdx.x] = part;
        __syncthreads();
        for (uint32_t s = 32; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_red[threadIdx.x] += s_red[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float lg = s_red[0];
            s_logits[k] = lg;
            lmax = fmaxf(lmax, lg);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float esum = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            float ex = expf(fmaxf(-60.0f, s_logits[k] - lmax));
            s_probs[k] = ex;
            esum += ex;
        }
        float inv_e = 1.0f / (esum + 1e-12f);
        float ce = 0.0f, kl = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            float p = s_probs[k] * inv_e;
            float pi = pis[k];
            float rf = refs ? refs[k] : 0.0f;
            float lp = logf(fmaxf(1e-12f, p));
            s_probs[k] = p;
            if (pi > 0.0f) ce += -pi * lp;
            if (rf > 0.0f) kl += rf * (logf(fmaxf(1e-12f, rf)) - lp);
            s_dz[k] = wt * ((1.0f + kb) * p - (pi + kb * rf));
        }
        atomicAdd(d_loss, wt * (ce + kb * kl));
        if (d_kl_sum && refs) atomicAdd(d_kl_sum, kl);
    }
    __syncthreads();

    float* dh = dh_final + static_cast<size_t>(h_rows[r]) * D;
    for (int32_t d = threadIdx.x; d < D; d += 64) {
        float hd = h[d], dh_acc = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            float dzk = s_dz[k];
            if (dzk == 0.0f) continue;
            uint16_t id = lids[k];
            dh_acc += dzk * embed[static_cast<size_t>(id) * D + d];
            atomicAdd(&embed_g[static_cast<size_t>(id) * D + d], dzk * hd);
        }
        atomicAdd(&dh[d], dh_acc);
    }
}

struct RlBatchExtra {
    std::vector<const float*> pi_legal_ptrs;  // [B] dense over legal_lists[b] (len == legal_lists[b].size())
    std::vector<const float*> ref_legal_ptrs; // [B] optional EMA anchor probs over legal_lists[b]
    std::vector<float> z_targets;             // [B] game outcome [-1, 1]
    float policy_wt = 1.0f;
    float kl_beta = 0.0f;
    float val_wt = 0.5f;
};
static inline int32_t grid_for(int64_t n, int32_t blk = 256) {
    return static_cast<int32_t>((n + blk - 1) / blk);
}

struct StepProf {
    bool active = false;
    float ste = 0, gla_f = 0, gla_b = 0, gqa_f = 0, gqa_b = 0, gemm = 0, norm = 0, ce = 0, adam = 0;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    void init() { CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1)); }
    void destroy() { if (e0) cudaEventDestroy(e0); if (e1) cudaEventDestroy(e1); e0 = e1 = nullptr; }
    void start() { if (active) CUDA_CHECK(cudaEventRecord(e0, 0)); }
    void stop(float& acc) {
        if (!active) return;
        CUDA_CHECK(cudaEventRecord(e1, 0));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        acc += ms;
    }
};

static inline void gemm_row_major(cublasHandle_t cublas,
                                  int32_t M, int32_t N, int32_t K,
                                  const float* A, bool transA,
                                  const float* B, bool transB,
                                  float* C, float beta) {
    const float alpha = 1.0f;
    // Row-major C[M,N] = op(A)[M,K] @ op(B)[K,N]  <=>  Col-major C^T[N,M] = op(B)^T[N,K] @ op(A)^T[K,M]
    cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t ldb = transB ? K : N;
    int32_t lda = transA ? M : K;
    CUBLAS_CHECK(cublasSgemm(cublas, op_b, op_a, N, M, K, &alpha, B, ldb, A, lda, &beta, C, N));
}

static inline void gemm_rm_f16(cublasHandle_t cublas,
                               int32_t M, int32_t N, int32_t K,
                               const __half* A, bool transA,
                               const __half* B, bool transB,
                               float* C, float beta) {
    const float alpha = 1.0f;
    cublasOperation_t op_b = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t ldb = transB ? K : N;
    int32_t lda = transA ? M : K;
    CUBLAS_CHECK(cublasGemmEx(cublas, op_b, op_a, N, M, K, &alpha,
                              B, CUDA_R_16F, ldb,
                              A, CUDA_R_16F, lda,
                              &beta, C, CUDA_R_32F, N,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

struct DevParam {
    std::vector<float> h_w, h_m, h_v, h_ema;
    float *w = nullptr, *g = nullptr, *m = nullptr, *v = nullptr, *ema_w = nullptr;
    size_t n = 0;
    bool decay = true;

    void init(size_t count, float init_std, std::mt19937& rng, bool weight_decay = true, float const_val = 0.0f) {
        n = count;
        decay = weight_decay;
        h_w.assign(n, const_val);
        h_m.assign(n, 0.0f);
        h_v.assign(n, 0.0f);
        h_ema.clear();
        if (init_std > 0.0f) {
            std::normal_distribution<float> nd(0.0f, init_std);
            for (auto& x : h_w) x = nd(rng);
        }
        alloc_dev();
        push_to_dev(false);
    }

    void alloc_dev() {
        free_dev();
        CUDA_CHECK(cudaMalloc(&w, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&g, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&m, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&v, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ema_w, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(g, 0, n * sizeof(float)));
    }

    void free_dev() {
        if (w) { cudaFree(w); w = nullptr; }
        if (g) { cudaFree(g); g = nullptr; }
        if (m) { cudaFree(m); m = nullptr; }
        if (v) { cudaFree(v); v = nullptr; }
        if (ema_w) { cudaFree(ema_w); ema_w = nullptr; }
    }

    void push_to_dev(bool has_ema) {
        CUDA_CHECK(cudaMemcpy(w, h_w.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(m, h_m.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(v, h_v.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        if (has_ema && h_ema.size() == n) {
            CUDA_CHECK(cudaMemcpy(ema_w, h_ema.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(ema_w, h_w.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        }
    }

    void pull_from_dev(bool pull_opt, bool pull_ema) {
        CUDA_CHECK(cudaMemcpy(h_w.data(), w, n * sizeof(float), cudaMemcpyDeviceToHost));
        if (pull_opt) {
            CUDA_CHECK(cudaMemcpy(h_m.data(), m, n * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_v.data(), v, n * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (pull_ema) {
            h_ema.resize(n);
            CUDA_CHECK(cudaMemcpy(h_ema.data(), ema_w, n * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }

    void zero_grad() { CUDA_CHECK(cudaMemsetAsync(g, 0, n * sizeof(float), 0)); }
};

struct DevLinear {
    int32_t in_dim = 0, out_dim = 0;
    DevParam weight;
    float* w_eff = nullptr;
    __half* w_eff_f16 = nullptr;

    void init(int32_t in_d, int32_t out_d, std::mt19937& rng) {
        in_dim = in_d;
        out_dim = out_d;
        weight.init(static_cast<size_t>(out_d) * in_d, 1.0f / std::sqrt(static_cast<float>(in_d)), rng, true);
        if (w_eff) cudaFree(w_eff);
        if (w_eff_f16) cudaFree(w_eff_f16);
        CUDA_CHECK(cudaMalloc(&w_eff, weight.n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&w_eff_f16, weight.n * sizeof(__half)));
    }

    void free_dev() {
        weight.free_dev();
        if (w_eff) { cudaFree(w_eff); w_eff = nullptr; }
        if (w_eff_f16) { cudaFree(w_eff_f16); w_eff_f16 = nullptr; }
    }

    void refresh_ste(bool use_ste, bool use_fp16) {
        int64_t n = static_cast<int64_t>(weight.n);
        if (use_ste) {
            k_quant_1bit_row_ste<<<out_dim, 256>>>(weight.w, w_eff, w_eff_f16, out_dim, in_dim, use_fp16 ? 1 : 0);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(w_eff, weight.w, weight.n * sizeof(float), cudaMemcpyDeviceToDevice, 0));
            if (use_fp16) k_f32_to_f16<<<grid_for(n), 256>>>(w_eff, w_eff_f16, n);
        }
    }

    void write_packed_1b(std::ostream& os, const std::vector<float>& src_w) const {
        BitLinear bl;
        bl.pack_from_fp32_1bit(src_w.data(), in_dim, out_dim);
        bl.write_bin_1b(os);
    }
};

struct DevBlock {
    bool is_gqa = false;
    int32_t d_model = 0, d_ff = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, kv_dim = 0;
    DevParam norm_attn, norm_ffn, rel_bias;
    DevLinear w_q, w_k, w_v, w_o, w_gate_alpha;
    DevLinear w_ff_gate, w_ff_up, w_ff_down;

    void init(bool gqa, const ModelConfig& cfg, std::mt19937& rng) {
        is_gqa = gqa;
        d_model = cfg.d_model; d_ff = cfg.d_ff;
        n_heads = cfg.n_heads; n_kv_heads = cfg.n_kv_heads;
        head_dim = cfg.head_dim();
        kv_dim = is_gqa ? (n_kv_heads * head_dim) : d_model;
        norm_attn.init(d_model, 0.0f, rng, false, 1.0f);
        norm_ffn.init(d_model, 0.0f, rng, false, 1.0f);
        if (is_gqa) rel_bias.init(static_cast<size_t>(n_heads) * 15 * 15, 0.0f, rng, false, 0.0f);
        w_q.init(d_model, d_model, rng);
        w_k.init(d_model, kv_dim, rng);
        w_v.init(d_model, kv_dim, rng);
        w_o.init(d_model, d_model, rng);
        if (!is_gqa) w_gate_alpha.init(d_model, d_model, rng);
        w_ff_gate.init(d_model, d_ff, rng);
        w_ff_up.init(d_model, d_ff, rng);
        w_ff_down.init(d_ff, d_model, rng);
    }

    void free_dev() {
        norm_attn.free_dev(); norm_ffn.free_dev();
        if (is_gqa) rel_bias.free_dev();
        w_q.free_dev(); w_k.free_dev(); w_v.free_dev(); w_o.free_dev();
        if (!is_gqa) w_gate_alpha.free_dev();
        w_ff_gate.free_dev(); w_ff_up.free_dev(); w_ff_down.free_dev();
    }

    void collect_params(std::vector<DevParam*>& out) {
        out.push_back(&norm_attn); out.push_back(&norm_ffn);
        if (is_gqa) out.push_back(&rel_bias);
        out.push_back(&w_q.weight); out.push_back(&w_k.weight);
        out.push_back(&w_v.weight); out.push_back(&w_o.weight);
        if (!is_gqa) out.push_back(&w_gate_alpha.weight);
        out.push_back(&w_ff_gate.weight); out.push_back(&w_ff_up.weight); out.push_back(&w_ff_down.weight);
    }

    void collect_linears(std::vector<DevLinear*>& out) {
        out.push_back(&w_q); out.push_back(&w_k); out.push_back(&w_v); out.push_back(&w_o);
        if (!is_gqa) out.push_back(&w_gate_alpha);
        out.push_back(&w_ff_gate); out.push_back(&w_ff_up); out.push_back(&w_ff_down);
    }

    void write_bl18(std::ostream& os, bool use_ema) const {
        write_f32_vec(os, use_ema ? norm_attn.h_ema : norm_attn.h_w);
        write_f32_vec(os, use_ema ? norm_ffn.h_ema : norm_ffn.h_w);
        if (is_gqa) write_f32_vec(os, use_ema ? rel_bias.h_ema : rel_bias.h_w);
        w_q.write_packed_1b(os, use_ema ? w_q.weight.h_ema : w_q.weight.h_w);
        w_k.write_packed_1b(os, use_ema ? w_k.weight.h_ema : w_k.weight.h_w);
        w_v.write_packed_1b(os, use_ema ? w_v.weight.h_ema : w_v.weight.h_w);
        w_o.write_packed_1b(os, use_ema ? w_o.weight.h_ema : w_o.weight.h_w);
        if (!is_gqa) w_gate_alpha.write_packed_1b(os, use_ema ? w_gate_alpha.weight.h_ema : w_gate_alpha.weight.h_w);
        w_ff_gate.write_packed_1b(os, use_ema ? w_ff_gate.weight.h_ema : w_ff_gate.weight.h_w);
        w_ff_up.write_packed_1b(os, use_ema ? w_ff_up.weight.h_ema : w_ff_up.weight.h_w);
        w_ff_down.write_packed_1b(os, use_ema ? w_ff_down.weight.h_ema : w_ff_down.weight.h_w);
    }
};

struct DevBlockCache {
    bool is_gqa = false;
    int32_t B = 0, T = 0, pos_offset = 0, prefix_len = 0;
    float *x_in = nullptr, *inv_rms1 = nullptr;
    float *xe_qkv = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *alpha = nullptr;
    float *q_rope = nullptr, *k_rope = nullptr, *gqa_p_f32 = nullptr, *S_hist_f32 = nullptr;
    __half *gqa_p_f16 = nullptr, *S_hist = nullptr;
    float *attn_out = nullptr, *xe_o = nullptr, *o_proj = nullptr, *x_mid = nullptr;
    float *inv_rms2 = nullptr, *xe_ff = nullptr;
    float *f_gate = nullptr, *f_up = nullptr, *f_act = nullptr, *xe_down = nullptr, *down = nullptr;

    void alloc(bool gqa, const ModelConfig& cfg, int32_t batch, int32_t seq_t, int32_t pfx_len, bool gla_f16) {
        free_all();
        is_gqa = gqa; B = batch; T = seq_t; prefix_len = pfx_len;
        const size_t BT = static_cast<size_t>(B) * T;
        const int32_t D = cfg.d_model, F = cfg.d_ff, H = cfg.n_heads, Hd = cfg.head_dim();
        const int32_t kv_dim = is_gqa ? (cfg.n_kv_heads * Hd) : D;
        const int32_t W_pad = ((prefix_len + T) + 7) & ~7;
        const size_t BTD = BT * D, BTF = BT * F;
        auto mal = [](float** p, size_t n) { CUDA_CHECK(cudaMalloc(p, n * sizeof(float))); };
        mal(&x_in, BTD); mal(&inv_rms1, BT); mal(&xe_qkv, BTD);
        mal(&q, BTD); mal(&k, BT * kv_dim); mal(&v, BT * kv_dim);
        if (!is_gqa) {
            mal(&alpha, BTD);
            size_t ssz = static_cast<size_t>(B) * gla_n_ckpts(T) * H * Hd * Hd;
            if (gla_f16) CUDA_CHECK(cudaMalloc(&S_hist, ssz * sizeof(__half)));
            else mal(&S_hist_f32, ssz);
        } else {
            mal(&q_rope, BTD); mal(&k_rope, BT * kv_dim);
            size_t psz = BT * H * W_pad;
            CUDA_CHECK(cudaMalloc(&gqa_p_f16, psz * sizeof(__half)));
            mal(&gqa_p_f32, psz);
        }
        mal(&attn_out, BTD); mal(&xe_o, BTD); mal(&o_proj, BTD); mal(&x_mid, BTD);
        mal(&inv_rms2, BT); mal(&xe_ff, BTD);
        mal(&f_gate, BTF); mal(&f_up, BTF); mal(&f_act, BTF); mal(&xe_down, BTF); mal(&down, BTD);
    }

    void free_all() {
        auto fr = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(x_in); fr(inv_rms1); fr(xe_qkv); fr(q); fr(k); fr(v); fr(alpha);
        fr(q_rope); fr(k_rope); fr(gqa_p_f32); fr(S_hist_f32);
        if (gqa_p_f16) { cudaFree(gqa_p_f16); gqa_p_f16 = nullptr; }
        if (S_hist) { cudaFree(S_hist); S_hist = nullptr; }
        fr(attn_out); fr(xe_o); fr(o_proj);
        fr(x_mid); fr(inv_rms2); fr(xe_ff); fr(f_gate); fr(f_up); fr(f_act); fr(xe_down); fr(down);
    }
};

struct DevScratch {
    int32_t B = 0, T = 0, Ta = 0, Tb = 0, Ra = 0, max_Rb = 0;
    float *x = nullptr, *e_anchor = nullptr, *xe_inj = nullptr, *inj = nullptr;
    float *xa_buf = nullptr, *xa_tmp = nullptr, *xb_state = nullptr, *xb_in = nullptr, *xb_tmp = nullptr;
    float *h_final = nullptr, *inv_rms_f = nullptr, *dh_final = nullptr, *dx = nullptr, *dx_tmp = nullptr;
    float *dxa = nullptr, *dxa_tmp = nullptr, *dxb_state = nullptr, *dxb_blk = nullptr, *dxb_tmp = nullptr, *dinj = nullptr;
    float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dalpha = nullptr, *dq_rope = nullptr, *d_attn = nullptr;
    float *d_xn1 = nullptr, *d_xn2 = nullptr, *d_fact = nullptr, *d_fgate = nullptr, *d_fup = nullptr, *dx_mid = nullptr;
    float *gqa_scores = nullptr, *gqa_ds_f32 = nullptr;
    float *gqa_q_f32 = nullptr, *gqa_k_f32 = nullptr, *gqa_v_f32 = nullptr, *gqa_o_f32 = nullptr, *gqa_kv_tmp = nullptr;
    __half *gqa_q_f16 = nullptr, *gqa_k_f16 = nullptr, *gqa_v_f16 = nullptr, *gqa_ds_f16 = nullptr;
    __half *fp16_a = nullptr, *fp16_b = nullptr;
    float *h_rows_buf = nullptr, *logits = nullptr, *dlogits = nullptr, *dh_rows_buf = nullptr;
    float *mtp_in = nullptr, *mtp_xe = nullptr, *mtp_out = nullptr, *mtp_d_out = nullptr, *mtp_d_in = nullptr, *d_last_h = nullptr;
    float *d_loss = nullptr, *d_loss_parts = nullptr; // [0]=ce, [1]=sq, [2]=pair, [3]=halt, [4]=kl_sum, [5]=val_mse_sum
    double *d_gnorm_sq = nullptr;
    uint16_t *d_in_toks = nullptr, *d_legal_ids = nullptr, *d_um_tgts = nullptr, *d_mk_tgts = nullptr, *d_mtp_tgts = nullptr;
    uint8_t *d_sq_tgts = nullptr, *d_sq_feat = nullptr, *d_feat_drop = nullptr;
    uint16_t *d_pr_good = nullptr, *d_pr_bad = nullptr;
    int32_t *d_r_thinks = nullptr, *d_legal_cnts = nullptr, *d_um_rows = nullptr, *d_mk_rows = nullptr, *d_mk_sidx = nullptr, *d_mtp_rows = nullptr, *d_pr_rows = nullptr, *d_hl_rows = nullptr, *d_vl_rows = nullptr;
    float *d_um_wts = nullptr, *d_um_lss = nullptr, *d_mk_wts = nullptr, *d_mk_lss = nullptr, *d_mtp_wts = nullptr, *d_mtp_lss = nullptr, *d_sq_wts = nullptr, *d_pr_wts = nullptr, *d_hl_tgts = nullptr, *d_hl_wts = nullptr, *d_vl_tgts = nullptr, *d_vl_wts = nullptr, *d_legal_pi = nullptr, *d_legal_ref = nullptr;
    // Pinned host staging buffers eliminate pageable cudaMemcpy stalls each step.
    uint16_t *h_in_toks = nullptr, *h_legal_ids = nullptr, *h_um_tgts = nullptr, *h_mk_tgts = nullptr, *h_mtp_tgts = nullptr;
    uint8_t *h_sq_tgts = nullptr, *h_sq_feat = nullptr, *h_feat_drop = nullptr;
    uint16_t *h_pr_good = nullptr, *h_pr_bad = nullptr;
    int32_t *h_r_thinks = nullptr, *h_legal_cnts = nullptr, *h_um_rows = nullptr, *h_mk_rows = nullptr, *h_mk_sidx = nullptr, *h_mtp_rows = nullptr, *h_pr_rows = nullptr, *h_hl_rows = nullptr, *h_vl_rows = nullptr;
    float *h_um_wts = nullptr, *h_um_lss = nullptr, *h_mk_wts = nullptr, *h_mk_lss = nullptr, *h_mtp_wts = nullptr, *h_mtp_lss = nullptr, *h_sq_wts = nullptr, *h_pr_wts = nullptr, *h_hl_tgts = nullptr, *h_hl_wts = nullptr, *h_vl_tgts = nullptr, *h_vl_wts = nullptr, *h_legal_pi = nullptr, *h_legal_ref = nullptr, *h_loss = nullptr, *h_loss_parts = nullptr;
    double *h_gnorm_sq = nullptr;

    std::vector<DevBlockCache> pre_c, coda_c;
    std::vector<std::vector<DevBlockCache>> core_a_c, core_b_c;
    std::vector<float*> dS_a, dK_a, dV_a; // [Ra * core_layers]

    void alloc(const ModelConfig& cfg, int32_t batch, int32_t seq_len, int32_t phase_split, int32_t r_pre, int32_t m_loops, bool gla_f16 = true) {
        free_all();
        B = batch; T = seq_len - 1; Ta = std::min(T, phase_split); Tb = T - Ta;
        Ra = std::max(1, std::min(cfg.max_loops, r_pre));
        max_Rb = std::max(1, std::min(cfg.max_loops, m_loops));
        const int32_t D = cfg.d_model, F = cfg.d_ff, V = cfg.vocab_size, H = cfg.n_heads, Hd = cfg.head_dim();
        const size_t BT = static_cast<size_t>(B) * T, BTD = BT * D, BTF = BT * F;
        const size_t BTaD = static_cast<size_t>(B) * Ta * D, BTbD = static_cast<size_t>(B) * Tb * D;
        const size_t Rmax = static_cast<size_t>(B) * tok::OUT_LEN_V3;
        auto mal = [](float** p, size_t n) { CUDA_CHECK(cudaMalloc(p, std::max<size_t>(n, 1) * sizeof(float))); };

        mal(&x, BTD); mal(&e_anchor, BTD); mal(&xe_inj, BTD); mal(&inj, BTD);
        mal(&xa_buf, BTaD); mal(&xa_tmp, BTaD);
        mal(&xb_state, BTbD); mal(&xb_in, BTbD); mal(&xb_tmp, BTbD);
        mal(&h_final, BTD); mal(&inv_rms_f, BT); mal(&dh_final, BTD); mal(&dx, BTD); mal(&dx_tmp, BTD);
        mal(&dxa, BTaD); mal(&dxa_tmp, BTaD); mal(&dxb_state, BTbD); mal(&dxb_blk, BTbD); mal(&dxb_tmp, BTbD); mal(&dinj, BTD);
        mal(&dq, BTD); mal(&dk, BTD); mal(&dv, BTD); mal(&dalpha, BTD); mal(&dq_rope, BTD); mal(&d_attn, BTD);
        mal(&d_xn1, BTD); mal(&d_xn2, BTD); mal(&d_fact, BTF); mal(&d_fgate, BTF); mal(&d_fup, BTF); mal(&dx_mid, BTD);
        int32_t Wp_a = (Ta + 7) & ~7, Wp_b = ((Ta + Tb) + 7) & ~7, Wp_t = (T + 7) & ~7;
        size_t gqa_sc_sz = static_cast<size_t>(B) * H * std::max<size_t>(std::max<size_t>(size_t(Ta) * Wp_a, size_t(Tb) * Wp_b), size_t(T) * Wp_t);
        size_t gqa_kv_sz = static_cast<size_t>(B) * cfg.n_kv_heads * std::max(Wp_b, Wp_t) * Hd;
        mal(&gqa_scores, gqa_sc_sz);
        mal(&gqa_ds_f32, gqa_sc_sz);
        mal(&gqa_q_f32, BTD); mal(&gqa_o_f32, BTD);
        mal(&gqa_k_f32, gqa_kv_sz); mal(&gqa_v_f32, gqa_kv_sz); mal(&gqa_kv_tmp, gqa_kv_sz);
        CUDA_CHECK(cudaMalloc(&gqa_ds_f16, gqa_sc_sz * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&gqa_q_f16, BTD * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&gqa_k_f16, gqa_kv_sz * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&gqa_v_f16, gqa_kv_sz * sizeof(__half)));
        size_t fp16_cap = std::max<size_t>(std::max(BTF, BTD), std::max(Rmax * V, static_cast<size_t>(V) * D));
        CUDA_CHECK(cudaMalloc(&fp16_a, fp16_cap * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&fp16_b, fp16_cap * sizeof(__half)));
        mal(&h_rows_buf, Rmax * D); mal(&logits, Rmax * V); mal(&dlogits, Rmax * V); mal(&dh_rows_buf, Rmax * D);
        mal(&mtp_in, static_cast<size_t>(B) * D); mal(&mtp_xe, static_cast<size_t>(B) * D);
        mal(&mtp_out, static_cast<size_t>(B) * D); mal(&mtp_d_out, static_cast<size_t>(B) * D);
        mal(&mtp_d_in, static_cast<size_t>(B) * D); mal(&d_last_h, static_cast<size_t>(B) * D);
        mal(&d_loss, 1);
        mal(&d_loss_parts, 6);
        CUDA_CHECK(cudaMalloc(&d_gnorm_sq, sizeof(double)));

        CUDA_CHECK(cudaMalloc(&d_in_toks, BT * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_legal_ids, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_r_thinks, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_legal_cnts, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_um_rows, Rmax * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_um_tgts, Rmax * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_um_wts, Rmax * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_um_lss, Rmax * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mk_rows, Rmax * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_mk_sidx, Rmax * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_mk_tgts, Rmax * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_mk_wts, Rmax * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mk_lss, Rmax * sizeof(float)));
        const size_t mtp_cap = static_cast<size_t>(std::max(1, cfg.mtp_heads)) * B;
        const size_t pr_cap = static_cast<size_t>(B) * MAX_PAIRS_V4 * 2;
        const size_t hl_cap = static_cast<size_t>(B) * 2;
        CUDA_CHECK(cudaMalloc(&d_mtp_rows, mtp_cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_mtp_tgts, mtp_cap * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_mtp_wts, mtp_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mtp_lss, mtp_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sq_tgts, static_cast<size_t>(B) * 64 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_sq_feat, static_cast<size_t>(B) * 64 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_feat_drop, B * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_sq_wts, B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_pr_rows, pr_cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pr_good, pr_cap * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_pr_bad, pr_cap * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_pr_wts, pr_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hl_rows, hl_cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hl_tgts, hl_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_hl_wts, hl_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vl_rows, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_vl_tgts, B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vl_wts, B * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_legal_pi, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_legal_ref, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(float)));

        CUDA_CHECK(cudaMallocHost(&h_in_toks, BT * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_legal_ids, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_r_thinks, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_legal_cnts, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_um_rows, Rmax * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_um_tgts, Rmax * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_um_wts, Rmax * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_um_lss, Rmax * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_mk_rows, Rmax * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_mk_sidx, Rmax * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_mk_tgts, Rmax * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_mk_wts, Rmax * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_mk_lss, Rmax * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_mtp_rows, mtp_cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_mtp_tgts, mtp_cap * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_mtp_wts, mtp_cap * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_mtp_lss, mtp_cap * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_sq_tgts, static_cast<size_t>(B) * 64 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMallocHost(&h_sq_feat, static_cast<size_t>(B) * 64 * sizeof(uint8_t)));
        CUDA_CHECK(cudaMallocHost(&h_feat_drop, B * sizeof(uint8_t)));
        CUDA_CHECK(cudaMallocHost(&h_sq_wts, B * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_pr_rows, pr_cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_pr_good, pr_cap * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_pr_bad, pr_cap * sizeof(uint16_t)));
        CUDA_CHECK(cudaMallocHost(&h_pr_wts, pr_cap * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_hl_rows, hl_cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_hl_tgts, hl_cap * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_hl_wts, hl_cap * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_vl_rows, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_vl_tgts, B * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_vl_wts, B * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_legal_pi, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_legal_ref, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_loss, sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_loss_parts, 6 * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_gnorm_sq, sizeof(double)));

        pre_c.resize(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) pre_c[i].alloc(false, cfg, B, T, 0, gla_f16);
        coda_c.resize(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) coda_c[i].alloc(false, cfg, B, T, 0, gla_f16);

        core_a_c.resize(Ra);
        for (int32_t r = 0; r < Ra; ++r) {
            core_a_c[r].resize(cfg.core_layers);
            for (int32_t i = 0; i < cfg.core_layers; ++i) core_a_c[r][i].alloc(cfg.is_gqa_layer(i), cfg, B, Ta, 0, gla_f16);
        }
        core_b_c.resize(max_Rb);
        for (int32_t r = 0; r < max_Rb; ++r) {
            core_b_c[r].resize(cfg.core_layers);
            if (Tb > 0) {
                for (int32_t i = 0; i < cfg.core_layers; ++i) core_b_c[r][i].alloc(cfg.is_gqa_layer(i), cfg, B, Tb, Ta, gla_f16);
            }
        }
        dS_a.assign(static_cast<size_t>(Ra) * cfg.core_layers, nullptr);
        dK_a.assign(static_cast<size_t>(Ra) * cfg.core_layers, nullptr);
        dV_a.assign(static_cast<size_t>(Ra) * cfg.core_layers, nullptr);
        size_t s_elems = static_cast<size_t>(B) * H * Hd * Hd;
        for (int32_t r = 0; r < Ra; ++r) {
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                size_t idx = static_cast<size_t>(r) * cfg.core_layers + i;
                if (cfg.is_gqa_layer(i)) {
                    size_t kv_sz = static_cast<size_t>(B) * Ta * cfg.n_kv_heads * Hd;
                    mal(&dK_a[idx], kv_sz); mal(&dV_a[idx], kv_sz);
                } else {
                    mal(&dS_a[idx], s_elems);
                }
            }
        }
    }

    void free_all() {
        auto fr = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fr(x); fr(e_anchor); fr(xe_inj); fr(inj); fr(xa_buf); fr(xa_tmp); fr(xb_state); fr(xb_in); fr(xb_tmp);
        fr(h_final); fr(inv_rms_f); fr(dh_final); fr(dx); fr(dx_tmp); fr(dxa); fr(dxa_tmp);
        fr(dxb_state); fr(dxb_blk); fr(dxb_tmp); fr(dinj); fr(dq); fr(dk); fr(dv); fr(dalpha); fr(dq_rope);
        fr(d_attn); fr(d_xn1); fr(d_xn2); fr(d_fact); fr(d_fgate); fr(d_fup); fr(dx_mid);
        fr(gqa_scores); fr(gqa_ds_f32); fr(gqa_q_f32); fr(gqa_o_f32); fr(gqa_k_f32); fr(gqa_v_f32); fr(gqa_kv_tmp);
        if (gqa_ds_f16) { cudaFree(gqa_ds_f16); gqa_ds_f16 = nullptr; }
        if (gqa_q_f16) { cudaFree(gqa_q_f16); gqa_q_f16 = nullptr; }
        if (gqa_k_f16) { cudaFree(gqa_k_f16); gqa_k_f16 = nullptr; }
        if (gqa_v_f16) { cudaFree(gqa_v_f16); gqa_v_f16 = nullptr; }
        if (fp16_a) { cudaFree(fp16_a); fp16_a = nullptr; }
        if (fp16_b) { cudaFree(fp16_b); fp16_b = nullptr; }
        fr(h_rows_buf); fr(logits); fr(dlogits); fr(dh_rows_buf);
        fr(mtp_in); fr(mtp_xe); fr(mtp_out); fr(mtp_d_out); fr(mtp_d_in); fr(d_last_h); fr(d_loss); fr(d_loss_parts);
        if (d_gnorm_sq) { cudaFree(d_gnorm_sq); d_gnorm_sq = nullptr; }
        auto fru = [](uint16_t*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto fri = [](int32_t*& p) { if (p) { cudaFree(p); p = nullptr; } };
        auto frb = [](uint8_t*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fru(d_in_toks); fru(d_legal_ids); fru(d_um_tgts); fru(d_mk_tgts); fru(d_mtp_tgts); fru(d_pr_good); fru(d_pr_bad);
        frb(d_sq_tgts); frb(d_sq_feat); frb(d_feat_drop);
        fri(d_r_thinks); fri(d_legal_cnts); fri(d_um_rows); fri(d_mk_rows); fri(d_mk_sidx); fri(d_mtp_rows); fri(d_pr_rows); fri(d_hl_rows); fri(d_vl_rows);
        fr(d_um_wts); fr(d_um_lss); fr(d_mk_wts); fr(d_mk_lss); fr(d_mtp_wts); fr(d_mtp_lss); fr(d_sq_wts); fr(d_pr_wts); fr(d_hl_tgts); fr(d_hl_wts); fr(d_vl_tgts); fr(d_vl_wts); fr(d_legal_pi); fr(d_legal_ref);
        auto frh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        frh(h_in_toks); frh(h_legal_ids); frh(h_um_tgts); frh(h_mk_tgts); frh(h_mtp_tgts); frh(h_sq_tgts); frh(h_sq_feat); frh(h_feat_drop); frh(h_pr_good); frh(h_pr_bad);
        frh(h_r_thinks); frh(h_legal_cnts); frh(h_um_rows); frh(h_mk_rows); frh(h_mk_sidx); frh(h_mtp_rows); frh(h_pr_rows); frh(h_hl_rows); frh(h_vl_rows);
        frh(h_um_wts); frh(h_um_lss); frh(h_mk_wts); frh(h_mk_lss); frh(h_mtp_wts); frh(h_mtp_lss); frh(h_sq_wts); frh(h_pr_wts); frh(h_hl_tgts); frh(h_hl_wts); frh(h_vl_tgts); frh(h_vl_wts); frh(h_legal_pi); frh(h_legal_ref);
        frh(h_loss); frh(h_loss_parts); frh(h_gnorm_sq);
        for (auto& c : pre_c) c.free_all();
        pre_c.clear();
        for (auto& c : coda_c) c.free_all();
        coda_c.clear();
        for (auto& v : core_a_c) for (auto& c : v) c.free_all();
        core_a_c.clear();
        for (auto& v : core_b_c) for (auto& c : v) c.free_all();
        core_b_c.clear();
        for (auto& p : dS_a) fr(p);
        dS_a.clear();
        for (auto& p : dK_a) fr(p);
        dK_a.clear();
        for (auto& p : dV_a) fr(p);
        dV_a.clear();
    }
};

// ============================================================================
// 3. Block Forward / Backward on GPU
// ============================================================================
static inline bool tc_ok(bool use_fp16, int32_t M, int32_t N, int32_t K) {
    return use_fp16 && (((M | N | K) & 7) == 0);
}

static void dev_linear_fwd(cublasHandle_t cublas, const DevLinear& lp, const float* x, float* xe,
                           int32_t M, float* y, bool use_ste, DevScratch& ws, bool use_fp16, StepProf* prof) {
    bool do_tc = tc_ok(use_fp16, M, lp.out_dim, lp.in_dim);
    if (prof) prof->start();
    if (use_ste) k_quantize_x_ste_f16<<<M, 256>>>(x, xe, ws.fp16_a, M, lp.in_dim, do_tc ? 1 : 0);
    else {
        CUDA_CHECK(cudaMemcpyAsync(xe, x, static_cast<size_t>(M) * lp.in_dim * sizeof(float), cudaMemcpyDeviceToDevice, 0));
        if (do_tc) {
            int64_t ne = static_cast<int64_t>(M) * lp.in_dim;
            k_f32_to_f16<<<grid_for(ne), 256>>>(xe, ws.fp16_a, ne);
        }
    }
    if (prof) prof->stop(prof->norm);
    if (prof) prof->start();
    if (do_tc) gemm_rm_f16(cublas, M, lp.out_dim, lp.in_dim, ws.fp16_a, false, lp.w_eff_f16, true, y, 0.0f);
    else gemm_row_major(cublas, M, lp.out_dim, lp.in_dim, xe, false, lp.w_eff, true, y, 0.0f);
    if (prof) prof->stop(prof->gemm);
}

static void dev_linear_bwd(cublasHandle_t cublas, DevLinear& lp, const float* xe, const float* dy,
                           int32_t M, float* dx, float dx_beta, DevScratch& ws, bool use_fp16, StepProf* prof,
                           bool reuse_fp16_b = false) {
    if (prof) prof->start();
    if (tc_ok(use_fp16, lp.out_dim, lp.in_dim, M)) {
        int64_t ndy = static_cast<int64_t>(M) * lp.out_dim;
        k_f32_to_f16<<<grid_for(ndy), 256>>>(dy, ws.fp16_a, ndy);
        if (!reuse_fp16_b) {
            int64_t nxe = static_cast<int64_t>(M) * lp.in_dim;
            k_f32_to_f16<<<grid_for(nxe), 256>>>(xe, ws.fp16_b, nxe);
        }
        gemm_rm_f16(cublas, lp.out_dim, lp.in_dim, M, ws.fp16_a, true, ws.fp16_b, false, lp.weight.g, 1.0f);
        if (dx) gemm_rm_f16(cublas, M, lp.in_dim, lp.out_dim, ws.fp16_a, false, lp.w_eff_f16, false, dx, dx_beta);
    } else {
        gemm_row_major(cublas, lp.out_dim, lp.in_dim, M, dy, true, xe, false, lp.weight.g, 1.0f);
        if (dx) gemm_row_major(cublas, M, lp.in_dim, lp.out_dim, dy, false, lp.w_eff, false, dx, dx_beta);
    }
    if (prof) prof->stop(prof->gemm);
}

static void dev_block_fwd(cublasHandle_t cublas, const DevBlock& blk, const ModelConfig& cfg,
                          const float* x_in, int32_t B, int32_t T, int32_t pos_offset,
                          const __half* S_init, const float* S_init_f32, const float* k_prefix, const float* v_prefix, int32_t prefix_len,
                          float* x_out, DevBlockCache& c, DevScratch& ws, bool use_ste, int32_t bidir_prefix, int32_t sq_off,
                          const int32_t* r_thinks, int32_t r_idx, bool use_fp16, StepProf* prof) {
    const int32_t BT = B * T, D = blk.d_model, H = blk.n_heads, Hd = blk.head_dim, kv_dim = blk.kv_dim, F = blk.d_ff;
    c.B = B;
    c.pos_offset = pos_offset;
    CUDA_CHECK(cudaMemcpyAsync(c.x_in, x_in, static_cast<size_t>(BT) * D * sizeof(float), cudaMemcpyDeviceToDevice, 0));
    bool qkv_tc = tc_ok(use_fp16, BT, kv_dim, D) && tc_ok(use_fp16, BT, D, D);
    if (prof) prof->start();
    k_rmsnorm_xste_f16_fwd<<<BT, 256>>>(c.x_in, blk.norm_attn.w, c.inv_rms1, c.xe_qkv, ws.fp16_a,
                                        BT, D, cfg.rms_eps, use_ste ? 1 : 0, qkv_tc ? 1 : 0);
    if (prof) prof->stop(prof->norm);

    if (prof) prof->start();
    if (qkv_tc) {
        gemm_rm_f16(cublas, BT, D, D, ws.fp16_a, false, blk.w_q.w_eff_f16, true, c.q, 0.0f);
        gemm_rm_f16(cublas, BT, kv_dim, D, ws.fp16_a, false, blk.w_k.w_eff_f16, true, c.k, 0.0f);
        gemm_rm_f16(cublas, BT, kv_dim, D, ws.fp16_a, false, blk.w_v.w_eff_f16, true, c.v, 0.0f);
        if (!blk.is_gqa) gemm_rm_f16(cublas, BT, D, D, ws.fp16_a, false, blk.w_gate_alpha.w_eff_f16, true, c.alpha, 0.0f);
    } else {
        gemm_row_major(cublas, BT, D, D, c.xe_qkv, false, blk.w_q.w_eff, true, c.q, 0.0f);
        gemm_row_major(cublas, BT, kv_dim, D, c.xe_qkv, false, blk.w_k.w_eff, true, c.k, 0.0f);
        gemm_row_major(cublas, BT, kv_dim, D, c.xe_qkv, false, blk.w_v.w_eff, true, c.v, 0.0f);
        if (!blk.is_gqa) gemm_row_major(cublas, BT, D, D, c.xe_qkv, false, blk.w_gate_alpha.w_eff, true, c.alpha, 0.0f);
    }
    if (prof) prof->stop(prof->gemm);

    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));
    if (!blk.is_gqa) {
        if (prof) prof->start();
        int32_t pc_nck = (prefix_len > 0) ? gla_n_ckpts(prefix_len) : 0;
        size_t s_stride = (prefix_len > 0) ? (static_cast<size_t>(pc_nck) * H * Hd * Hd) : 0;
        size_t s_off = (prefix_len > 0) ? (static_cast<size_t>(pc_nck - 1) * H * Hd * Hd) : 0;
        if (c.S_hist_f32) {
            launch_gla_fwd<float>(c.q, c.k, c.v, c.alpha, S_init_f32, static_cast<int32_t>(s_stride), static_cast<int32_t>(s_off),
                                  c.S_hist_f32, c.attn_out, r_thinks, r_idx, B, T, H, Hd, inv_sqrt_hd);
        } else {
            launch_gla_fwd<__half>(c.q, c.k, c.v, c.alpha, S_init, static_cast<int32_t>(s_stride), static_cast<int32_t>(s_off),
                                   c.S_hist, c.attn_out, r_thinks, r_idx, B, T, H, Hd, inv_sqrt_hd);
        }
        if (prof) prof->stop(prof->gla_f);
    } else {
        if (prof) prof->start();
        int32_t W = prefix_len + T;
        int32_t W_pad = (W + 7) & ~7;
        if (W_pad > 128) { std::cerr << "Batched GQA register softmax requires W_pad <= 128 (got " << W_pad << ")\n"; std::exit(1); }
        CUDA_CHECK(cudaMemcpyAsync(c.q_rope, c.q, static_cast<size_t>(BT) * D * sizeof(float), cudaMemcpyDeviceToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(c.k_rope, c.k, static_cast<size_t>(BT) * kv_dim * sizeof(float), cudaMemcpyDeviceToDevice, 0));
        int64_t np_q = static_cast<int64_t>(BT) * H * (Hd / 2);
        int64_t np_k = static_cast<int64_t>(BT) * blk.n_kv_heads * (Hd / 2);
        k_rope<<<grid_for(np_q), 256>>>(c.q_rope, B, T, H, Hd, pos_offset, cfg.rope_theta, 1.0f);
        k_rope<<<grid_for(np_k), 256>>>(c.k_rope, B, T, blk.n_kv_heads, Hd, pos_offset, cfg.rope_theta, 1.0f);

        int32_t kv_mul = H / blk.n_kv_heads;
        int32_t QT = kv_mul * T;
        int32_t batch_kv = B * blk.n_kv_heads;
        bool gqa_tc = use_fp16 && (((QT | W_pad | Hd) & 7) == 0);
        int64_t nq = static_cast<int64_t>(BT) * D;
        int64_t nkv = static_cast<int64_t>(batch_kv) * W_pad * Hd;
        k_pack_q_bh<<<grid_for(nq), 256>>>(c.q_rope, ws.gqa_q_f32, ws.gqa_q_f16, B, T, H, Hd, gqa_tc ? 1 : 0);
        k_pack_kv_bh<<<grid_for(nkv), 256>>>(c.k_rope, k_prefix, ws.gqa_k_f32, ws.gqa_k_f16, B, T, blk.n_kv_heads, Hd, prefix_len, W_pad, gqa_tc ? 1 : 0);
        k_pack_kv_bh<<<grid_for(nkv), 256>>>(c.v, v_prefix, ws.gqa_v_f32, ws.gqa_v_f16, B, T, blk.n_kv_heads, Hd, prefix_len, W_pad, gqa_tc ? 1 : 0);
        if (gqa_tc) {
            gemm_rm_batched_f16(cublas, QT, W_pad, Hd, ws.gqa_q_f16, false, QT * Hd, ws.gqa_k_f16, true, W_pad * Hd,
                                ws.gqa_scores, QT * W_pad, 0.0f, batch_kv);
        } else {
            gemm_rm_batched_f32(cublas, QT, W_pad, Hd, ws.gqa_q_f32, false, QT * Hd, ws.gqa_k_f32, true, W_pad * Hd,
                                ws.gqa_scores, QT * W_pad, 0.0f, batch_kv);
        }
        k_gqa_softmax_bias<<<grid_for(static_cast<int64_t>(B * H * T) * 32, 128), 128>>>(
            ws.gqa_scores, blk.rel_bias.w, c.gqa_p_f32, c.gqa_p_f16, r_thinks, r_idx,
            B, T, H, prefix_len, W_pad, cfg.window_size, bidir_prefix, sq_off, inv_sqrt_hd, gqa_tc ? 1 : 0);
        if (gqa_tc) {
            gemm_rm_batched_f16(cublas, QT, Hd, W_pad, c.gqa_p_f16, false, QT * W_pad, ws.gqa_v_f16, false, W_pad * Hd,
                                ws.gqa_o_f32, QT * Hd, 0.0f, batch_kv);
        } else {
            gemm_rm_batched_f32(cublas, QT, Hd, W_pad, c.gqa_p_f32, false, QT * W_pad, ws.gqa_v_f32, false, W_pad * Hd,
                                ws.gqa_o_f32, QT * Hd, 0.0f, batch_kv);
        }
        k_unpack_q_bh<<<grid_for(nq), 256>>>(ws.gqa_o_f32, c.attn_out, B, T, H, Hd);
        if (prof) prof->stop(prof->gqa_f);
    }
    dev_linear_fwd(cublas, blk.w_o, c.attn_out, c.xe_o, BT, c.o_proj, use_ste, ws, use_fp16, prof);
    k_add<<<grid_for(static_cast<int64_t>(BT) * D), 256>>>(c.x_mid, c.x_in, c.o_proj, static_cast<int64_t>(BT) * D);

    bool ff_tc = tc_ok(use_fp16, BT, F, D);
    if (prof) prof->start();
    k_rmsnorm_xste_f16_fwd<<<BT, 256>>>(c.x_mid, blk.norm_ffn.w, c.inv_rms2, c.xe_ff, ws.fp16_a,
                                        BT, D, cfg.rms_eps, use_ste ? 1 : 0, ff_tc ? 1 : 0);
    if (prof) prof->stop(prof->norm);

    if (prof) prof->start();
    if (ff_tc) {
        gemm_rm_f16(cublas, BT, F, D, ws.fp16_a, false, blk.w_ff_gate.w_eff_f16, true, c.f_gate, 0.0f);
        gemm_rm_f16(cublas, BT, F, D, ws.fp16_a, false, blk.w_ff_up.w_eff_f16, true, c.f_up, 0.0f);
    } else {
        gemm_row_major(cublas, BT, F, D, c.xe_ff, false, blk.w_ff_gate.w_eff, true, c.f_gate, 0.0f);
        gemm_row_major(cublas, BT, F, D, c.xe_ff, false, blk.w_ff_up.w_eff, true, c.f_up, 0.0f);
    }
    if (prof) prof->stop(prof->gemm);
    bool down_tc = tc_ok(use_fp16, BT, D, F);
    if (prof) prof->start();
    k_swiglu_xste_f16_fwd<<<BT, 256>>>(c.f_gate, c.f_up, c.f_act, c.xe_down, ws.fp16_a, BT, F, use_ste ? 1 : 0, down_tc ? 1 : 0);
    if (prof) prof->stop(prof->norm);
    if (prof) prof->start();
    if (down_tc) gemm_rm_f16(cublas, BT, D, F, ws.fp16_a, false, blk.w_ff_down.w_eff_f16, true, c.down, 0.0f);
    else gemm_row_major(cublas, BT, D, F, c.xe_down, false, blk.w_ff_down.w_eff, true, c.down, 0.0f);
    if (prof) prof->stop(prof->gemm);
    k_add<<<grid_for(static_cast<int64_t>(BT) * D), 256>>>(x_out, c.x_mid, c.down, static_cast<int64_t>(BT) * D);
}

static void dev_block_bwd(cublasHandle_t cublas, DevBlock& blk, const ModelConfig& cfg,
                          const DevBlockCache& c, DevScratch& ws, const float* dy_out,
                          const float* dS_final, float* dS_init_out,
                          const float* k_prefix, const float* v_prefix,
                          float* dk_prefix_out, float* dv_prefix_out,
                          const float* dk_extra, const float* dv_extra,
                          float* dx_in, int32_t bidir_prefix, int32_t sq_off,
                          const int32_t* r_thinks, int32_t r_idx, bool use_fp16, StepProf* prof) {
    const int32_t B = c.B, T = c.T, BT = B * T;
    const int32_t D = blk.d_model, H = blk.n_heads, Hd = blk.head_dim, kv_dim = blk.kv_dim, F = blk.d_ff;
    const size_t BTD = static_cast<size_t>(BT) * D, BTF = static_cast<size_t>(BT) * F;

    CUDA_CHECK(cudaMemcpyAsync(ws.dx_mid, dy_out, BTD * sizeof(float), cudaMemcpyDeviceToDevice, 0));
    dev_linear_bwd(cublas, blk.w_ff_down, c.xe_down, dy_out, BT, ws.d_fact, 0.0f, ws, use_fp16, prof);
    k_swiglu_bwd<<<grid_for(BTF), 256>>>(c.f_gate, c.f_up, ws.d_fact, ws.d_fgate, ws.d_fup, BTF);
    dev_linear_bwd(cublas, blk.w_ff_gate, c.xe_ff, ws.d_fgate, BT, ws.d_xn2, 0.0f, ws, use_fp16, prof, false);
    dev_linear_bwd(cublas, blk.w_ff_up, c.xe_ff, ws.d_fup, BT, ws.d_xn2, 1.0f, ws, use_fp16, prof, true);
    if (prof) prof->start();
    k_rmsnorm_bwd<<<std::min(BT, 160), 256>>>(c.x_mid, blk.norm_ffn.w, c.inv_rms2, ws.d_xn2, blk.norm_ffn.g, ws.dx_mid, BT, D);
    if (prof) prof->stop(prof->norm);

    dev_linear_bwd(cublas, blk.w_o, c.xe_o, ws.dx_mid, BT, ws.d_attn, 0.0f, ws, use_fp16, prof);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));

    if (!blk.is_gqa) {
        if (prof) prof->start();
        if (c.S_hist_f32) {
            launch_gla_bwd<float>(c.q, c.k, c.v, c.alpha, c.S_hist_f32, ws.d_attn, dS_final, dS_init_out,
                                  ws.dq, ws.dk, ws.dv, ws.dalpha, r_thinks, r_idx, B, T, H, Hd, inv_sqrt_hd);
        } else {
            launch_gla_bwd<__half>(c.q, c.k, c.v, c.alpha, c.S_hist, ws.d_attn, dS_final, dS_init_out,
                                   ws.dq, ws.dk, ws.dv, ws.dalpha, r_thinks, r_idx, B, T, H, Hd, inv_sqrt_hd);
        }
        if (prof) prof->stop(prof->gla_b);
        dev_linear_bwd(cublas, blk.w_q, c.xe_qkv, ws.dq, BT, ws.d_xn1, 0.0f, ws, use_fp16, prof, false);
        dev_linear_bwd(cublas, blk.w_k, c.xe_qkv, ws.dk, BT, ws.d_xn1, 1.0f, ws, use_fp16, prof, true);
        dev_linear_bwd(cublas, blk.w_v, c.xe_qkv, ws.dv, BT, ws.d_xn1, 1.0f, ws, use_fp16, prof, true);
        dev_linear_bwd(cublas, blk.w_gate_alpha, c.xe_qkv, ws.dalpha, BT, ws.d_xn1, 1.0f, ws, use_fp16, prof, true);
    } else {
        if (prof) prof->start();
        int32_t W = c.prefix_len + T;
        int32_t W_pad = (W + 7) & ~7;
        int32_t kv_mul = H / blk.n_kv_heads;
        int32_t QT = kv_mul * T;
        int32_t batch_kv = B * blk.n_kv_heads;
        bool gqa_tc = use_fp16 && (((QT | W_pad | Hd) & 7) == 0);
        int64_t nq = static_cast<int64_t>(BT) * D;
        int64_t nkv = static_cast<int64_t>(batch_kv) * W_pad * Hd;
        int64_t nkv_u = static_cast<int64_t>(batch_kv) * W * Hd;

        k_pack_q_bh<<<grid_for(nq), 256>>>(ws.d_attn, ws.gqa_o_f32, ws.gqa_q_f16, B, T, H, Hd, gqa_tc ? 1 : 0);
        k_pack_kv_bh<<<grid_for(nkv), 256>>>(c.v, v_prefix, ws.gqa_v_f32, ws.gqa_v_f16, B, T, blk.n_kv_heads, Hd, c.prefix_len, W_pad, gqa_tc ? 1 : 0);
        if (gqa_tc) {
            gemm_rm_batched_f16(cublas, QT, W_pad, Hd, ws.gqa_q_f16, false, QT * Hd, ws.gqa_v_f16, true, W_pad * Hd,
                                ws.gqa_scores, QT * W_pad, 0.0f, batch_kv);
        } else {
            gemm_rm_batched_f32(cublas, QT, W_pad, Hd, ws.gqa_o_f32, false, QT * Hd, ws.gqa_v_f32, true, W_pad * Hd,
                                ws.gqa_scores, QT * W_pad, 0.0f, batch_kv);
        }
        k_gqa_softmax_bwd_bias<<<B * H, 128>>>(c.gqa_p_f32, c.gqa_p_f16, ws.gqa_scores, ws.gqa_ds_f32, ws.gqa_ds_f16, blk.rel_bias.g,
                                               r_thinks, r_idx, B, T, H, c.prefix_len, W_pad, cfg.window_size, bidir_prefix, sq_off, inv_sqrt_hd, gqa_tc ? 1 : 0);
        k_pack_kv_bh<<<grid_for(nkv), 256>>>(c.k_rope, k_prefix, ws.gqa_k_f32, ws.gqa_k_f16, B, T, blk.n_kv_heads, Hd, c.prefix_len, W_pad, gqa_tc ? 1 : 0);
        if (gqa_tc) {
            gemm_rm_batched_f16(cublas, QT, Hd, W_pad, ws.gqa_ds_f16, false, QT * W_pad, ws.gqa_k_f16, false, W_pad * Hd,
                                ws.gqa_scores, QT * Hd, 0.0f, batch_kv);
        } else {
            gemm_rm_batched_f32(cublas, QT, Hd, W_pad, ws.gqa_ds_f32, false, QT * W_pad, ws.gqa_k_f32, false, W_pad * Hd,
                                ws.gqa_scores, QT * Hd, 0.0f, batch_kv);
        }
        k_unpack_q_bh<<<grid_for(nq), 256>>>(ws.gqa_scores, ws.dq_rope, B, T, H, Hd);

        if (gqa_tc) {
            gemm_rm_batched_f16(cublas, W_pad, Hd, QT, c.gqa_p_f16, true, QT * W_pad, ws.gqa_q_f16, false, QT * Hd,
                                ws.gqa_kv_tmp, W_pad * Hd, 0.0f, batch_kv);
        } else {
            gemm_rm_batched_f32(cublas, W_pad, Hd, QT, c.gqa_p_f32, true, QT * W_pad, ws.gqa_o_f32, false, QT * Hd,
                                ws.gqa_kv_tmp, W_pad * Hd, 0.0f, batch_kv);
        }
        k_unpack_kv_bh<<<grid_for(nkv_u), 256>>>(ws.gqa_kv_tmp, ws.dv, dv_prefix_out, r_thinks, r_idx, B, T, blk.n_kv_heads, Hd, c.prefix_len, W_pad);

        k_pack_q_bh<<<grid_for(nq), 256>>>(c.q_rope, ws.gqa_q_f32, ws.gqa_q_f16, B, T, H, Hd, gqa_tc ? 1 : 0);
        if (gqa_tc) {
            gemm_rm_batched_f16(cublas, W_pad, Hd, QT, ws.gqa_ds_f16, true, QT * W_pad, ws.gqa_q_f16, false, QT * Hd,
                                ws.gqa_kv_tmp, W_pad * Hd, 0.0f, batch_kv);
        } else {
            gemm_rm_batched_f32(cublas, W_pad, Hd, QT, ws.gqa_ds_f32, true, QT * W_pad, ws.gqa_q_f32, false, QT * Hd,
                                ws.gqa_kv_tmp, W_pad * Hd, 0.0f, batch_kv);
        }
        k_unpack_kv_bh<<<grid_for(nkv_u), 256>>>(ws.gqa_kv_tmp, ws.dk, dk_prefix_out, r_thinks, r_idx, B, T, blk.n_kv_heads, Hd, c.prefix_len, W_pad);

        if (dk_extra) k_add_inplace<<<grid_for(static_cast<int64_t>(BT) * kv_dim), 256>>>(ws.dk, dk_extra, static_cast<int64_t>(BT) * kv_dim);
        if (dv_extra) k_add_inplace<<<grid_for(static_cast<int64_t>(BT) * kv_dim), 256>>>(ws.dv, dv_extra, static_cast<int64_t>(BT) * kv_dim);
        int64_t np_q = static_cast<int64_t>(BT) * H * (Hd / 2);
        int64_t np_k = static_cast<int64_t>(BT) * blk.n_kv_heads * (Hd / 2);
        k_rope<<<grid_for(np_q), 256>>>(ws.dq_rope, B, T, H, Hd, c.pos_offset, cfg.rope_theta, -1.0f);
        k_rope<<<grid_for(np_k), 256>>>(ws.dk, B, T, blk.n_kv_heads, Hd, c.pos_offset, cfg.rope_theta, -1.0f);
        if (prof) prof->stop(prof->gqa_b);
        dev_linear_bwd(cublas, blk.w_q, c.xe_qkv, ws.dq_rope, BT, ws.d_xn1, 0.0f, ws, use_fp16, prof, false);
        dev_linear_bwd(cublas, blk.w_k, c.xe_qkv, ws.dk, BT, ws.d_xn1, 1.0f, ws, use_fp16, prof, true);
        dev_linear_bwd(cublas, blk.w_v, c.xe_qkv, ws.dv, BT, ws.d_xn1, 1.0f, ws, use_fp16, prof, true);
    }
    CUDA_CHECK(cudaMemcpyAsync(dx_in, ws.dx_mid, BTD * sizeof(float), cudaMemcpyDeviceToDevice, 0));
    if (prof) prof->start();
    k_rmsnorm_bwd<<<std::min(BT, 160), 256>>>(c.x_in, blk.norm_attn.w, c.inv_rms1, ws.d_xn1, blk.norm_attn.g, dx_in, BT, D);
    if (prof) prof->stop(prof->norm);
}

// ============================================================================
// 4. Full GPU Model + GPU Eval Helper (Gen-3 BL18 / BLT4 / BLD3)
// ============================================================================
static inline float token_loss_weight(int32_t tgt, int32_t move_tgt_idx, int32_t seq_len) {
    if (seq_len == tok::SEQ_LEN_V3) {
        if (tgt == tok::M1_PV_V3) return 2.5f;
        if (tgt == tok::CAND1_V3 || tgt == move_tgt_idx) return 0.5f;
        return 1.0f;
    }
    if (tgt == tok::M1_PV_TGT) return 2.5f;
    if (tgt == tok::CAND1_TGT_IDX || tgt == move_tgt_idx) return 0.5f;
    return 1.0f;
}
static inline float tac_cls_weight_mult(int32_t tgt, uint16_t tok_id, int32_t seq_len, bool enabled) {
    if (!enabled || seq_len != tok::SEQ_LEN_V3) return 1.0f;
    if (tgt == tok::TAC_TYPE_IDX_V3 && tok_id >= tok::TAC_BASE && tok_id <= tok::TAC_CHECK) {
        // Order matches bl_lang.hpp: NONE, HANG, PIN, SKEWER, FORK, CHECK
        static constexpr float kTacW[6] = {0.4f, 1.2f, 2.5f, 8.0f, 6.0f, 1.8f};
        return kTacW[tok_id - tok::TAC_BASE];
    }
    if (tgt == tok::TRADE_IDX_V3 && tok_id >= tok::TRD_BASE && tok_id <= tok::TRD_DEFEND) {
        // Order matches bl_lang.hpp: QUIET, TAKE_FREE, GOOD, EQ, BAD, EVADE, DEFEND
        static constexpr float kTrdW[7] = {0.4f, 2.0f, 2.5f, 2.0f, 5.0f, 1.2f, 2.5f};
        return kTrdW[tok_id - tok::TRD_BASE];
    }
    return 1.0f;
}
static inline bool is_move_target_idx(int32_t tgt, int32_t move_tgt_idx, int32_t seq_len) {
    if (seq_len == tok::SEQ_LEN_V3) {
        return tgt == tok::CAND1_V3 || tgt == tok::CAND2_V3 ||
               (tgt >= tok::M1_PV_V3 && tgt <= tok::M1_PV_V3 + 3) || tgt == move_tgt_idx;
    }
    return tgt == tok::CAND1_TGT_IDX || tgt == tok::CAND2_TGT_IDX ||
           (tgt >= tok::M1_PV_TGT && tgt <= tok::M1_PV_TGT + 3) || tgt == move_tgt_idx;
}
static inline bool is_root_move_target_idx(int32_t tgt, int32_t move_tgt_idx, int32_t seq_len) {
    if (seq_len == tok::SEQ_LEN_V3) {
        return tgt == tok::CAND1_V3 || tgt == tok::CAND2_V3 ||
               tgt == tok::M1_PV_V3 || tgt == move_tgt_idx;
    }
    return tgt == tok::CAND1_TGT_IDX || tgt == tok::CAND2_TGT_IDX ||
           tgt == tok::M1_PV_TGT || tgt == move_tgt_idx;
}
static const uint16_t* move_id_lut() {
    static uint16_t lut[64 * 64 * 6];
    static bool init_done = false;
    if (!init_done) {
        std::fill(lut, lut + 64 * 64 * 6, tok::UNK);
        const auto& mv = tok::move_vocab();
        for (int f = 0; f < 64; ++f) {
            for (int t = 0; t < 64; ++t) {
                for (int p : {0, 2, 3, 4, 5}) {
                    Move m{uint8_t(f), uint8_t(t), uint8_t(p), 0};
                    lut[(f * 64 + t) * 6 + p] = mv.encode(m.to_uci());
                }
            }
        }
        init_done = true;
    }
    return lut;
}

static inline float token_loss_weight_v5(int32_t tgt, bool is_refute) {
    if (is_refute) {
        static constexpr float kRef[15] = {
            0.3f, 0.4f, 0.4f, 0.8f, 1.2f, 1.0f, // <D> bad <R> r_w <C1..3> <L>
            0.3f, 2.5f, 0.3f, 0.5f, 0.8f, 1.0f, // <D> m*  <R> r_b <C0>    <H>
            0.3f, 1.0f, 0.5f                    // <M> m*  <EOS>
        };
        int32_t k = tgt - tok::OUT_START_V5;
        return (k >= 0 && k < 15) ? kRef[k] : 1.0f;
    }
    static constexpr float kDir[9] = {
        0.4f, 2.0f, 0.4f, 0.5f, 0.8f, 1.0f, // <D> m* <R> r_b <C0> <H>
        0.4f, 1.0f, 0.5f                    // <M> m* <EOS>
    };
    int32_t k = tgt - tok::OUT_START_V5;
    return (k >= 0 && k < 9) ? kDir[k] : 1.0f;
}
static inline bool is_root_move_v5(int32_t tgt, bool is_refute) {
    if (is_refute) return tgt == tok::D1_TGT_V5 || tgt == tok::D2_TGT_V5 || tgt == tok::MOVE_REFUTE_V5;
    return tgt == tok::D1_TGT_V5 || tgt == tok::MOVE_DIRECT_V5;
}
static inline bool is_move_target_v5(int32_t tgt, bool is_refute) {
    if (is_refute) return tgt == tok::D1_TGT_V5 || tgt == tok::R1_TGT_V5 || tgt == tok::D2_TGT_V5 ||
                          tgt == tok::R2_TGT_V5 || tgt == tok::MOVE_REFUTE_V5;
    return tgt == tok::D1_TGT_V5 || tgt == tok::R1_TGT_V5 || tgt == tok::MOVE_DIRECT_V5;
}

static std::vector<uint16_t> extract_legal_ids(const uint16_t* tokens, int32_t sq_off = 0) {
    static const uint16_t* kLut = move_id_lut();
    ChessBoard board;
    if (sq_off == tok::BOARD_OFF_V5) board.from_input_tokens_v5(tokens);
    else board.from_input_tokens(tokens);
    auto legal = board.generate_legal();
    std::vector<uint16_t> ids;
    ids.reserve(legal.size());
    for (const auto& m : legal) {
        uint16_t id = kLut[(int(m.from) * 64 + int(m.to)) * 6 + int(m.promo)];
        if (id != tok::UNK) ids.push_back(id);
    }
    return ids;
}

struct DevModel {
    ModelConfig cfg;
    bool is_gen2 = true;
    DevParam embed, rank_emb, file_emb;
    DevParam atk_emb, def_emb, pin_emb, undef_emb; // Gen-5 per-square input feature embeddings (saved in BL19)
    std::vector<DevBlock> prelude, core, coda;
    DevLinear w_inject;
    DevParam final_norm;
    DevParam halt_w, halt_b;                       // Gen-5 p_halt head (D -> 1, saved in BL19)
    DevParam sq_head_w, sq_head_b;                 // Training-only Per-Square Safety Head (excluded from BL19)
    DevParam val_w, val_b;                         // Training-only RL Value Head (D -> 1 tanh, excluded from BL19)
    std::vector<DevLinear> mtp_adapters;
    double* d_ste_sums = nullptr;
    __half* embed_f16 = nullptr;

    void init(const ModelConfig& c, uint32_t seed = 42, bool gen2 = true) {
        free_all();
        cfg = c;
        is_gen2 = gen2;
        std::mt19937 rng(seed);
        embed.init(static_cast<size_t>(cfg.vocab_size) * cfg.d_model, 1.0f / std::sqrt(static_cast<float>(cfg.d_model)), rng, true);
        rank_emb.init(static_cast<size_t>(8) * cfg.d_model, is_gen2 ? 0.02f : 0.0f, rng, false);
        file_emb.init(static_cast<size_t>(8) * cfg.d_model, is_gen2 ? 0.02f : 0.0f, rng, false);
        atk_emb.init(static_cast<size_t>(5) * cfg.d_model, 0.02f, rng, false);
        def_emb.init(static_cast<size_t>(5) * cfg.d_model, 0.02f, rng, false);
        pin_emb.init(static_cast<size_t>(2) * cfg.d_model, 0.02f, rng, false);
        undef_emb.init(static_cast<size_t>(2) * cfg.d_model, 0.02f, rng, false);
        prelude.resize(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) prelude[i].init(false, cfg, rng);
        core.resize(cfg.core_layers);
        for (int32_t i = 0; i < cfg.core_layers; ++i) core[i].init(cfg.is_gqa_layer(i), cfg, rng);
        coda.resize(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) coda[i].init(false, cfg, rng);
        w_inject.init(cfg.d_model, cfg.d_model, rng);
        final_norm.init(cfg.d_model, 0.0f, rng, false, 1.0f);
        halt_w.init(cfg.d_model, 1.0f / std::sqrt(static_cast<float>(cfg.d_model)), rng, true);
        halt_b.init(1, 0.0f, rng, false, 0.0f);
        sq_head_w.init(static_cast<size_t>(7) * cfg.d_model, 1.0f / std::sqrt(static_cast<float>(cfg.d_model)), rng, true);
        sq_head_b.init(7, 0.0f, rng, false, 0.0f);
        val_w.init(cfg.d_model, 0.02f, rng, true);
        val_b.init(1, 0.0f, rng, false, 0.0f);
        mtp_adapters.resize(cfg.mtp_heads);
        for (int32_t m = 0; m < cfg.mtp_heads; ++m) mtp_adapters[m].init(cfg.d_model, cfg.d_model, rng);
        CUDA_CHECK(cudaMalloc(&d_ste_sums, std::max<size_t>(1, all_linears().size()) * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&embed_f16, embed.n * sizeof(__half)));
    }

    void free_all() {
        if (d_ste_sums) { cudaFree(d_ste_sums); d_ste_sums = nullptr; }
        if (embed_f16) { cudaFree(embed_f16); embed_f16 = nullptr; }
        embed.free_dev(); rank_emb.free_dev(); file_emb.free_dev();
        atk_emb.free_dev(); def_emb.free_dev(); pin_emb.free_dev(); undef_emb.free_dev();
        for (auto& b : prelude) b.free_dev();
        prelude.clear();
        for (auto& b : core) b.free_dev();
        core.clear();
        for (auto& b : coda) b.free_dev();
        coda.clear();
        w_inject.free_dev();
        final_norm.free_dev();
        halt_w.free_dev();
        halt_b.free_dev();
        sq_head_w.free_dev();
        sq_head_b.free_dev();
        val_w.free_dev();
        val_b.free_dev();
        for (auto& m : mtp_adapters) m.free_dev();
        mtp_adapters.clear();
    }

    std::vector<DevParam*> core_blt4_params() {
        std::vector<DevParam*> ps;
        ps.push_back(&embed);
        if (is_gen2) { ps.push_back(&rank_emb); ps.push_back(&file_emb); }
        for (auto& b : prelude) b.collect_params(ps);
        for (auto& b : core) b.collect_params(ps);
        for (auto& b : coda) b.collect_params(ps);
        ps.push_back(&w_inject.weight);
        ps.push_back(&final_norm);
        for (auto& m : mtp_adapters) ps.push_back(&m.weight);
        return ps;
    }

    std::vector<DevParam*> blt5_params() {
        auto ps = core_blt4_params();
        ps.push_back(&atk_emb); ps.push_back(&def_emb);
        ps.push_back(&pin_emb); ps.push_back(&undef_emb);
        ps.push_back(&halt_w); ps.push_back(&halt_b);
        ps.push_back(&sq_head_w); ps.push_back(&sq_head_b);
        return ps;
    }

    std::vector<DevParam*> all_params() {
        auto ps = blt5_params();
        ps.push_back(&val_w); ps.push_back(&val_b);
        return ps;
    }

    std::vector<DevLinear*> all_linears() {
        std::vector<DevLinear*> ls;
        for (auto& b : prelude) b.collect_linears(ls);
        for (auto& b : core) b.collect_linears(ls);
        for (auto& b : coda) b.collect_linears(ls);
        ls.push_back(&w_inject);
        for (auto& m : mtp_adapters) ls.push_back(&m);
        return ls;
    }

    void zero_grads() { for (auto* p : all_params()) p->zero_grad(); }
    void refresh_ste(bool use_ste, bool use_fp16 = false) {
        for (auto* l : all_linears()) l->refresh_ste(use_ste, use_fp16);
        if (use_fp16) k_f32_to_f16<<<grid_for(static_cast<int64_t>(embed.n)), 256>>>(embed.w, embed_f16, static_cast<int64_t>(embed.n));
    }
    void pull_all(bool pull_opt, bool pull_ema) { for (auto* p : all_params()) p->pull_from_dev(pull_opt, pull_ema); }

    // Weight surgery: transplant Gen-4 BLT4 backbone into Gen-5 BL19/BLT5 with zero-perturbation new inputs.
    bool init_from_gen4_blt4(const std::string& path, uint32_t seed = 42) {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        char magic[4] = {};
        if (!is.read(magic, 4) || std::memcmp(magic, "BLT4", 4) != 0) return false;
        ModelConfig fc;
        int32_t old_step = 0;
        uint64_t old_cursor = 0;
        float old_best = 0.0f;
        uint8_t ef = 0;
        if (!is.read(reinterpret_cast<char*>(&fc), sizeof(ModelConfig))) return false;
        if (!is.read(reinterpret_cast<char*>(&old_step), sizeof(int32_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&old_cursor), sizeof(uint64_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&old_best), sizeof(float))) return false;
        if (!is.read(reinterpret_cast<char*>(&ef), 1)) return false;
        bool has_ema = (ef != 0);
        init(fc, seed, true);
        size_t copied_elems = 0;
        std::vector<float> tmp_w, tmp_skip;
        for (auto* p : core_blt4_params()) {
            if (!read_f32_vec(is, tmp_w) || !read_f32_vec(is, tmp_skip) || !read_f32_vec(is, tmp_skip)) return false;
            if (has_ema) {
                if (!read_f32_vec(is, tmp_skip)) return false;
                if (tmp_skip.size() != p->n) return false;
                p->h_w = tmp_skip; // Prefer smoothed EMA weights from Gen-4
            } else {
                if (tmp_w.size() != p->n) return false;
                p->h_w = tmp_w;
            }
            p->h_m.assign(p->n, 0.0f);
            p->h_v.assign(p->n, 0.0f);
            p->h_ema = p->h_w;
            copied_elems += p->n;
        }
        // Warm-copy Gen-5 symbolic tags from closest trained Gen-4 tokens.
        const int32_t D = fc.d_model;
        auto copy_tok = [&](uint16_t dst_t, uint16_t src_t) {
            std::memcpy(embed.h_w.data() + size_t(dst_t) * D, embed.h_w.data() + size_t(src_t) * D, size_t(D) * sizeof(float));
        };
        std::mt19937 rng(seed + 999);
        std::normal_distribution<float> nd_sm(0.0f, 0.02f);
        auto rand_tok = [&](uint16_t dst_t) {
            for (int32_t d = 0; d < D; ++d) embed.h_w[size_t(dst_t) * D + d] = nd_sm(rng);
        };
        for (uint16_t t = tok::MEM_BASE; t < tok::MEM_BASE + tok::MEM_COUNT; ++t) rand_tok(t);
        for (uint16_t t = tok::REP_BASE; t < tok::REP_BASE + 3; ++t) rand_tok(t);
        copy_tok(tok::SYM_D, tok::CAND);
        copy_tok(tok::SYM_R, tok::PV);
        copy_tok(tok::SYM_C0, tok::TAC_NONE);
        copy_tok(tok::SYM_C1, tok::TRD_BAD);
        copy_tok(tok::SYM_C2, tok::TAC_HANG);
        copy_tok(tok::SYM_C3, tok::EV_BASE + 5);
        for (int32_t d = 0; d < D; ++d) embed.h_w[size_t(tok::SYM_C3) * D + d] += nd_sm(rng);
        copy_tok(tok::SYM_L, tok::T_MED);
        copy_tok(tok::SYM_H, tok::THINK_CLOSE);
        copy_tok(tok::SYM_M, tok::MOVE_TOK);
        embed.h_ema = embed.h_w;

        // Zero-init new per-square feature embeddings so step 0 reproduces Gen-4 board geometry identically.
        for (auto* fp : {&atk_emb, &def_emb, &pin_emb, &undef_emb}) {
            fp->h_w.assign(fp->n, 0.0f);
            fp->h_ema = fp->h_w;
            fp->h_m.assign(fp->n, 0.0f);
            fp->h_v.assign(fp->n, 0.0f);
        }
        for (auto* p : all_params()) p->push_to_dev(true);
        double emb_norm = 0.0;
        for (int32_t d = 0; d < D; ++d) {
            float v = embed.h_w[size_t(tok::SYM_M) * D + d];
            emb_norm += double(v) * double(v);
        }
        std::cout << "Surgery BLT4 -> Gen-5 BLT5 OK: source=" << path << " (old_step=" << old_step
                  << ", ema=" << (has_ema ? "yes" : "no") << "), transplanted=" << copied_elems
                  << " params, zero-init sq_feat_emb=14*D, warm-init <D..M> (L2(<M>)="
                  << std::fixed << std::setprecision(4) << std::sqrt(emb_norm) << "), AdamW (m,v)=0\n";
        return true;
    }

    bool save_bl19_or_20(const std::string& path, bool use_ema, bool include_val) const {
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        const char magic[4] = {'B', 'L', include_val ? '2' : '1', include_val ? '0' : '9'};
        os.write(magic, 4);
        os.write(reinterpret_cast<const char*>(&cfg), sizeof(ModelConfig));
        const int32_t V = cfg.vocab_size, D = cfg.d_model;
        const auto& ew = use_ema ? embed.h_ema : embed.h_w;
        std::vector<int8_t> eq8(static_cast<size_t>(V) * D);
        std::vector<float> esc(V);
        for (int32_t v = 0; v < V; ++v) {
            int32_t dummy = 0;
            esc[v] = quantize_absmax_i8(ew.data() + static_cast<size_t>(v) * D, D, D, eq8.data() + static_cast<size_t>(v) * D, dummy);
        }
        os.write(reinterpret_cast<const char*>(eq8.data()), static_cast<std::streamsize>(eq8.size()));
        os.write(reinterpret_cast<const char*>(esc.data()), static_cast<std::streamsize>(esc.size() * sizeof(float)));
        write_f32_vec(os, use_ema ? rank_emb.h_ema : rank_emb.h_w);
        write_f32_vec(os, use_ema ? file_emb.h_ema : file_emb.h_w);
        write_f32_vec(os, use_ema ? atk_emb.h_ema : atk_emb.h_w);
        write_f32_vec(os, use_ema ? def_emb.h_ema : def_emb.h_w);
        write_f32_vec(os, use_ema ? pin_emb.h_ema : pin_emb.h_w);
        write_f32_vec(os, use_ema ? undef_emb.h_ema : undef_emb.h_w);
        for (const auto& b : prelude) b.write_bl18(os, use_ema);
        for (const auto& b : core) b.write_bl18(os, use_ema);
        for (const auto& b : coda) b.write_bl18(os, use_ema);
        w_inject.write_packed_1b(os, use_ema ? w_inject.weight.h_ema : w_inject.weight.h_w);
        write_f32_vec(os, use_ema ? final_norm.h_ema : final_norm.h_w);
        for (const auto& m : mtp_adapters) m.write_packed_1b(os, use_ema ? m.weight.h_ema : m.weight.h_w);
        write_f32_vec(os, use_ema ? halt_w.h_ema : halt_w.h_w);
        write_f32_vec(os, use_ema ? halt_b.h_ema : halt_b.h_w);
        if (include_val) {
            write_f32_vec(os, use_ema ? val_w.h_ema : val_w.h_w);
            write_f32_vec(os, use_ema ? val_b.h_ema : val_b.h_w);
        }
        return static_cast<bool>(os);
    }
    bool save_bl19(const std::string& path, bool use_ema) const { return save_bl19_or_20(path, use_ema, false); }
    bool save_bl20(const std::string& path, bool use_ema) const { return save_bl19_or_20(path, use_ema, true); }

    bool save_ckpt(const std::string& path, int32_t step, uint64_t cursor, float best_val, bool has_ema) {
        pull_all(true, has_ema);
        std::string tmp_path = path + ".tmp";
        {
            std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
            if (!os) return false;
            auto ps = blt5_params();
            const char magic[4] = {'B', 'L', 'T', '5'};
            os.write(magic, 4);
            os.write(reinterpret_cast<const char*>(&cfg), sizeof(ModelConfig));
            os.write(reinterpret_cast<const char*>(&step), sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(&cursor), sizeof(uint64_t));
            os.write(reinterpret_cast<const char*>(&best_val), sizeof(float));
            uint8_t ef = has_ema ? 1 : 0;
            os.write(reinterpret_cast<const char*>(&ef), 1);
            for (auto* p : ps) {
                write_f32_vec(os, p->h_w);
                write_f32_vec(os, p->h_m);
                write_f32_vec(os, p->h_v);
                if (has_ema) write_f32_vec(os, p->h_ema);
            }
            os.flush();
            if (!os) return false;
        }
        return std::rename(tmp_path.c_str(), path.c_str()) == 0;
    }

    bool load_ckpt(const std::string& path, int32_t& step, uint64_t& cursor, float& best_val, bool& loaded_ema) {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        char magic[4] = {};
        if (!is.read(magic, 4)) return false;
        if (std::memcmp(magic, "BLT5", 4) != 0) return false;
        ModelConfig fc;
        if (!is.read(reinterpret_cast<char*>(&fc), sizeof(ModelConfig))) return false;
        if (!is.read(reinterpret_cast<char*>(&step), sizeof(int32_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&cursor), sizeof(uint64_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&best_val), sizeof(float))) return false;
        uint8_t ef = 0;
        if (!is.read(reinterpret_cast<char*>(&ef), 1)) return false;
        loaded_ema = (ef != 0);
        init(fc, 42, true);
        for (auto* p : blt5_params()) {
            if (!read_f32_vec(is, p->h_w) || !read_f32_vec(is, p->h_m) || !read_f32_vec(is, p->h_v)) return false;
            if (loaded_ema && !read_f32_vec(is, p->h_ema)) return false;
            p->push_to_dev(loaded_ema);
        }
        return true;
    }

    bool save_ckpt_rl(const std::string& path, int32_t iter, int32_t step, float best_score, bool has_ema) {
        pull_all(true, has_ema);
        std::string tmp_path = path + ".tmp";
        {
            std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
            if (!os) return false;
            const char magic[4] = {'B', 'L', 'T', '6'};
            uint64_t iter64 = static_cast<uint64_t>(iter);
            os.write(magic, 4);
            os.write(reinterpret_cast<const char*>(&cfg), sizeof(ModelConfig));
            os.write(reinterpret_cast<const char*>(&step), sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(&iter64), sizeof(uint64_t));
            os.write(reinterpret_cast<const char*>(&best_score), sizeof(float));
            uint8_t ef = has_ema ? 1 : 0;
            os.write(reinterpret_cast<const char*>(&ef), 1);
            for (auto* p : all_params()) {
                write_f32_vec(os, p->h_w);
                write_f32_vec(os, p->h_m);
                write_f32_vec(os, p->h_v);
                if (has_ema) write_f32_vec(os, p->h_ema);
            }
            os.flush();
            if (!os) return false;
        }
        return std::rename(tmp_path.c_str(), path.c_str()) == 0;
    }

    bool load_ckpt_rl(const std::string& path, int32_t& iter, int32_t& step, float& best_score, bool& loaded_ema) {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        char magic[4] = {};
        if (!is.read(magic, 4)) return false;
        bool is_v6 = (std::memcmp(magic, "BLT6", 4) == 0);
        bool is_v5 = (std::memcmp(magic, "BLT5", 4) == 0);
        if (!is_v6 && !is_v5) return false;
        ModelConfig fc;
        uint64_t cur64 = 0;
        if (!is.read(reinterpret_cast<char*>(&fc), sizeof(ModelConfig))) return false;
        if (!is.read(reinterpret_cast<char*>(&step), sizeof(int32_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&cur64), sizeof(uint64_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&best_score), sizeof(float))) return false;
        uint8_t ef = 0;
        if (!is.read(reinterpret_cast<char*>(&ef), 1)) return false;
        loaded_ema = (ef != 0);
        iter = is_v6 ? static_cast<int32_t>(cur64) : 0;
        init(fc, 42, true);
        auto ps = is_v6 ? all_params() : blt5_params();
        for (auto* p : ps) {
            if (!read_f32_vec(is, p->h_w) || !read_f32_vec(is, p->h_m) || !read_f32_vec(is, p->h_v)) return false;
            if (loaded_ema && !read_f32_vec(is, p->h_ema)) return false;
            if (!loaded_ema) p->h_ema = p->h_w;
            p->push_to_dev(true);
        }
        if (!is_v6) {
            val_w.push_to_dev(true);
            val_b.push_to_dev(true);
        }
        return true;
    }

    std::vector<std::vector<float>> snapshot_weights_host(bool use_ema) {
        pull_all(false, use_ema);
        auto ps = all_params();
        std::vector<std::vector<float>> snap(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) snap[i] = use_ema ? ps[i]->h_ema : ps[i]->h_w;
        return snap;
    }

    void load_snapshot_to_dev_w(const std::vector<std::vector<float>>& snap) {
        auto ps = all_params();
        for (size_t i = 0; i < ps.size(); ++i) {
            CUDA_CHECK(cudaMemcpy(ps[i]->w, snap[i].data(), ps[i]->n * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
};

static float forward_backward_batch_gpu(cublasHandle_t cublas, DevModel& model, DevScratch& ws,
                                        const std::vector<const uint16_t*>& tok_ptrs,
                                        const std::vector<uint8_t>& drop_cand,
                                        const std::vector<float>& sample_weights,
                                        const std::vector<std::vector<uint16_t>>& legal_lists,
                                        const std::vector<int32_t>& r_thinks,
                                        int32_t seq_len, int32_t out_start, int32_t out_end,
                                        int32_t pv_pos, int32_t move_tgt_idx,
                                        bool use_ste, float label_smooth, int32_t bidir_prefix,
                                        bool use_fp16 = false, StepProf* prof = nullptr,
                                        bool use_tac_cls_weight = false,
                                        const std::vector<const uint8_t*>* sq_safety_ptrs = nullptr,
                                        float sq_safety_weight = 0.0f,
                                        const std::vector<PairItem>* pair_items = nullptr,
                                        const std::vector<const uint8_t*>* sq_feat_ptrs = nullptr,
                                        const std::vector<uint8_t>* feat_drop = nullptr,
                                        const std::vector<uint8_t>* is_refute_flags = nullptr,
                                        const std::vector<HaltItem>* halt_items = nullptr,
                                        int32_t sq_off = 0,
                                        float sq_posw_undef = 6.0f, float sq_posw_pin = 15.0f,
                                        float sq_see_w_lose = 6.0f, float sq_see_w_win = 6.0f,
                                        float* out_loss_parts = nullptr,
                                        const RlBatchExtra* rl_extra = nullptr) {
    const int32_t B = static_cast<int32_t>(tok_ptrs.size());
    const auto& cfg = model.cfg;
    const int32_t T = ws.T, Ta = ws.Ta, Tb = ws.Tb, Ra = ws.Ra, max_Rb = ws.max_Rb;
    const int32_t D = cfg.d_model, V = cfg.vocab_size, H = cfg.n_heads, Hd = cfg.head_dim();
    const int32_t BT = B * T, BTD = BT * D;
    const float scale_a = 1.0f / std::sqrt(static_cast<float>(Ra));
    const int32_t bp = model.is_gen2 ? bidir_prefix : 0;

    // 1. Pack inputs + targets + legal-move lists directly into pinned host staging buffers
    const bool is_v5_seq = (seq_len == tok::SEQ_LEN_V5);
    const bool is_v3_seq = (seq_len == tok::SEQ_LEN_V3);
    const int32_t c1_idx = is_v3_seq ? tok::CAND1_V3 : tok::CAND1_TGT_IDX;
    const int32_t c2_idx = is_v3_seq ? tok::CAND2_V3 : tok::CAND2_TGT_IDX;
    int32_t um_n = 0, mk_n = 0;
    for (int32_t b = 0; b < B; ++b) {
        const uint16_t* toks = tok_ptrs[b];
        for (int32_t t = 0; t < T; ++t) {
            uint16_t id = toks[t];
            if (!is_v5_seq && drop_cand[b] && seq_len > c2_idx && (t == c1_idx || t == c2_idx)) id = tok::PAD;
            ws.h_in_toks[static_cast<size_t>(b) * T + t] = std::min<uint16_t>(id, uint16_t(V - 1));
        }
        ws.h_r_thinks[b] = r_thinks[b];
        if (sq_feat_ptrs && (*sq_feat_ptrs)[b]) {
            std::memcpy(ws.h_sq_feat + static_cast<size_t>(b) * 64, (*sq_feat_ptrs)[b], 64);
            ws.h_feat_drop[b] = (feat_drop && (*feat_drop)[b]) ? 1 : 0;
        }
        const auto& ll = legal_lists[b];
        int32_t kc = std::min<int32_t>(kMaxLegalPerSample, static_cast<int32_t>(ll.size()));
        ws.h_legal_cnts[b] = kc;
        if (kc > 0) std::memcpy(ws.h_legal_ids + static_cast<size_t>(b) * kMaxLegalPerSample, ll.data(), kc * sizeof(uint16_t));

        const bool known_chess_seq = (seq_len == tok::SEQ_LEN || seq_len == tok::SEQ_LEN_V3 || is_v5_seq);
        const bool is_ref = (is_v5_seq && is_refute_flags && (*is_refute_flags)[b] != 0);
        float w_sum = 0.0f;
        for (int32_t tgt = out_start; tgt < out_end && tgt < seq_len; ++tgt) {
            if (toks[tgt] == tok::PAD) continue;
            if (is_v5_seq) w_sum += token_loss_weight_v5(tgt, is_ref);
            else w_sum += known_chess_seq ? token_loss_weight(tgt, move_tgt_idx, seq_len) : ((tgt == move_tgt_idx) ? 2.0f : 1.0f);
        }
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (int32_t tgt = out_start; tgt < out_end && tgt < seq_len; ++tgt) {
            int32_t t = tgt - 1;
            if (t < 0 || t >= T || toks[tgt] == tok::PAD) continue;
            float base_w = is_v5_seq ? token_loss_weight_v5(tgt, is_ref)
                                     : (known_chess_seq ? token_loss_weight(tgt, move_tgt_idx, seq_len) : ((tgt == move_tgt_idx) ? 2.0f : 1.0f));
            if (!is_v5_seq) base_w *= tac_cls_weight_mult(tgt, toks[tgt], seq_len, use_tac_cls_weight);
            float wt = base_w * inv_w * sample_weights[b];
            float ls = is_v5_seq ? (is_move_target_v5(tgt, is_ref) ? label_smooth : 0.0f)
                                 : ((known_chess_seq && is_move_target_idx(tgt, move_tgt_idx, seq_len)) ? label_smooth : (!known_chess_seq ? label_smooth : 0.0f));
            bool in_legal = false;
            bool want_mask = is_v5_seq ? is_root_move_v5(tgt, is_ref)
                                       : ((known_chess_seq && is_root_move_target_idx(tgt, move_tgt_idx, seq_len)) || (!known_chess_seq && tgt == move_tgt_idx));
            if (rl_extra && tgt == tok::D1_TGT_V5) continue; // Handled by k_soft_policy_kl_fwd_bwd
            if (kc > 0 && want_mask) {
                for (int32_t i = 0; i < kc; ++i) if (ll[i] == toks[tgt]) { in_legal = true; break; }
            }
            if (in_legal) {
                ws.h_mk_rows[mk_n] = b * T + t;
                ws.h_mk_sidx[mk_n] = b;
                ws.h_mk_tgts[mk_n] = toks[tgt];
                ws.h_mk_wts[mk_n] = wt;
                ws.h_mk_lss[mk_n] = ls;
                ++mk_n;
            } else {
                ws.h_um_rows[um_n] = b * T + t;
                ws.h_um_tgts[um_n] = toks[tgt];
                ws.h_um_wts[um_n] = wt;
                ws.h_um_lss[um_n] = ls;
                ++um_n;
            }
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(ws.d_in_toks, ws.h_in_toks, static_cast<size_t>(BT) * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_r_thinks, ws.h_r_thinks, B * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_legal_cnts, ws.h_legal_cnts, B * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_legal_ids, ws.h_legal_ids, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
    if (sq_feat_ptrs) {
        CUDA_CHECK(cudaMemcpyAsync(ws.d_sq_feat, ws.h_sq_feat, static_cast<size_t>(B) * 64, cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_feat_drop, ws.h_feat_drop, B, cudaMemcpyHostToDevice, 0));
    }
    CUDA_CHECK(cudaMemsetAsync(ws.d_loss, 0, sizeof(float), 0));
    CUDA_CHECK(cudaMemsetAsync(ws.d_loss_parts, 0, 6 * sizeof(float), 0));

    // 2. Embed + Prelude + Inject
    k_embed_fwd<<<grid_for(BTD), 256>>>(ws.d_in_toks, model.embed.w, model.rank_emb.w, model.file_emb.w,
                                        sq_feat_ptrs ? ws.d_sq_feat : nullptr, sq_feat_ptrs ? ws.d_feat_drop : nullptr,
                                        model.atk_emb.w, model.def_emb.w, model.pin_emb.w, model.undef_emb.w,
                                        ws.x, B, T, D, V, model.is_gen2 ? 1 : 0, sq_off);
    for (int32_t i = 0; i < cfg.prelude_layers; ++i) {
        dev_block_fwd(cublas, model.prelude[i], cfg, ws.x, B, T, 0, nullptr, nullptr, nullptr, nullptr, 0, ws.dx_tmp, ws.pre_c[i], ws, use_ste, bp, sq_off, nullptr, 0, use_fp16, prof);
        std::swap(ws.x, ws.dx_tmp);
    }
    CUDA_CHECK(cudaMemcpyAsync(ws.e_anchor, ws.x, static_cast<size_t>(BTD) * sizeof(float), cudaMemcpyDeviceToDevice, 0));
    dev_linear_fwd(cublas, model.w_inject, ws.e_anchor, ws.xe_inj, BT, ws.inj, use_ste, ws, use_fp16, prof);

    // 3. Phase A [B, Ta, D] at fixed Ra
    const int32_t TaD = Ta * D, TbD = Tb * D;
    k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.xa_buf, TaD, 0, ws.x, T * D, 0, B, TaD);
    for (int32_t r = 0; r < Ra; ++r) {
        k_add_slice_2d_scaled<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.xa_buf, TaD, 0, ws.inj, T * D, 0, B, TaD, scale_a);
        for (int32_t i = 0; i < cfg.core_layers; ++i) {
            dev_block_fwd(cublas, model.core[i], cfg, ws.xa_buf, B, Ta, 0, nullptr, nullptr, nullptr, nullptr, 0, ws.xa_tmp, ws.core_a_c[r][i], ws, use_ste, bp, sq_off, nullptr, 0, use_fp16, prof);
            std::swap(ws.xa_buf, ws.xa_tmp);
        }
    }
    k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.x, T * D, 0, ws.xa_buf, TaD, 0, B, TaD);

    // 4. Phase B [0..B_run-1, Tb, D]: assumes caller sorted batch descending by r_thinks (skips dead loops!)
    int32_t pb_run[16] = {};
    int32_t active_rb = 0;
    if (Tb > 0) {
        // Clamp pb_run indexing defensively if max_Rb > 16 ever configured.
        int32_t max_rb_lim = std::min<int32_t>(max_Rb, 16);
        for (int32_t r = 0; r < max_rb_lim; ++r) {
            int32_t cnt = 0;
            for (int32_t b = 0; b < B; ++b) if (r_thinks[b] > r) ++cnt;
            if (cnt == 0) break;
            pb_run[r] = std::min(B, (cnt + 1) & ~1); // Even B_run keeps B_run*Tb divisible by 8 (Tensor Core aligned)
            if (pb_run[r] <= 0) pb_run[r] = cnt;
            active_rb = r + 1;
        }
        k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TbD), 256>>>(ws.xb_state, TbD, 0, ws.x, T * D, TaD, B, TbD);
        for (int32_t r = 0; r < active_rb; ++r) {
            int32_t br = pb_run[r];
            int32_t src_r = std::min(r, Ra - 1);
            k_phaseb_prep_fwd<<<grid_for(static_cast<int64_t>(br) * TbD), 256>>>(ws.xb_in, ws.xb_state, ws.inj, ws.d_r_thinks, r, br, T, Tb, Ta, D);
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                const DevBlockCache& pc = ws.core_a_c[src_r][i];
                const __half* si = model.core[i].is_gqa ? nullptr : pc.S_hist;
                const float* si32 = model.core[i].is_gqa ? nullptr : pc.S_hist_f32;
                const float* kp = model.core[i].is_gqa ? pc.k_rope : nullptr;
                const float* vp = model.core[i].is_gqa ? pc.v : nullptr;
                dev_block_fwd(cublas, model.core[i], cfg, ws.xb_in, br, Tb, Ta, si, si32, kp, vp, Ta, ws.xb_tmp, ws.core_b_c[r][i], ws, use_ste, bp, sq_off, ws.d_r_thinks, r, use_fp16, prof);
                std::swap(ws.xb_in, ws.xb_tmp);
            }
            k_phaseb_commit_fwd<<<grid_for(static_cast<int64_t>(br) * TbD), 256>>>(ws.xb_state, ws.xb_in, ws.d_r_thinks, r, br, TbD);
        }
        k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TbD), 256>>>(ws.x, T * D, TaD, ws.xb_state, TbD, 0, B, TbD);
    }

    // 5. Coda + Final Norm
    for (int32_t i = 0; i < cfg.coda_layers; ++i) {
        dev_block_fwd(cublas, model.coda[i], cfg, ws.x, B, T, 0, nullptr, nullptr, nullptr, nullptr, 0, ws.dx_tmp, ws.coda_c[i], ws, use_ste, bp, sq_off, nullptr, 0, use_fp16, prof);
        std::swap(ws.x, ws.dx_tmp);
    }
    if (prof) prof->start();
    k_rmsnorm_fwd<<<BT, 256>>>(ws.x, model.final_norm.w, ws.h_final, ws.inv_rms_f, BT, D, cfg.rms_eps);
    if (prof) prof->stop(prof->norm);
    CUDA_CHECK(cudaMemsetAsync(ws.dh_final, 0, static_cast<size_t>(BTD) * sizeof(float), 0));

    // 6. Masked CE (root moves) + Unmasked batched lm_head CE
    if (prof) prof->start();
    if (mk_n > 0) {
        int32_t R = mk_n;
        CUDA_CHECK(cudaMemcpyAsync(ws.d_mk_rows, ws.h_mk_rows, R * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_mk_sidx, ws.h_mk_sidx, R * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_mk_tgts, ws.h_mk_tgts, R * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_mk_wts, ws.h_mk_wts, R * sizeof(float), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_mk_lss, ws.h_mk_lss, R * sizeof(float), cudaMemcpyHostToDevice, 0));
        k_masked_ce_fwd_bwd<<<R, 64>>>(ws.h_final, model.embed.w, ws.d_mk_rows, ws.d_mk_sidx,
                                       ws.d_mk_tgts, ws.d_mk_wts, ws.d_mk_lss,
                                       ws.d_legal_cnts, ws.d_legal_ids, ws.dh_final, model.embed.g, ws.d_loss, R, D);
    }
    if (um_n > 0) {
        int32_t R = um_n;
        CUDA_CHECK(cudaMemcpyAsync(ws.d_um_rows, ws.h_um_rows, R * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_um_tgts, ws.h_um_tgts, R * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_um_wts, ws.h_um_wts, R * sizeof(float), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_um_lss, ws.h_um_lss, R * sizeof(float), cudaMemcpyHostToDevice, 0));
        k_gather_rows<<<grid_for(static_cast<int64_t>(R) * D), 256>>>(ws.h_final, ws.d_um_rows, ws.h_rows_buf, R, D);
        if (tc_ok(use_fp16, R, V, D)) {
            int64_t nh = static_cast<int64_t>(R) * D;
            k_f32_to_f16<<<grid_for(nh), 256>>>(ws.h_rows_buf, ws.fp16_b, nh);
            gemm_rm_f16(cublas, R, V, D, ws.fp16_b, false, model.embed_f16, true, ws.logits, 0.0f);
            k_ce_full_bwd<<<R, 256>>>(ws.logits, ws.d_um_tgts, ws.d_um_wts, ws.d_um_lss, ws.dlogits, ws.d_loss, R, V);
            int64_t ndl = static_cast<int64_t>(R) * V;
            k_f32_to_f16<<<grid_for(ndl), 256>>>(ws.dlogits, ws.fp16_a, ndl);
            gemm_rm_f16(cublas, R, D, V, ws.fp16_a, false, model.embed_f16, false, ws.dh_rows_buf, 0.0f);
            gemm_rm_f16(cublas, V, D, R, ws.fp16_a, true, ws.fp16_b, false, model.embed.g, 1.0f);
        } else {
            gemm_row_major(cublas, R, V, D, ws.h_rows_buf, false, model.embed.w, true, ws.logits, 0.0f);
            k_ce_full_bwd<<<R, 256>>>(ws.logits, ws.d_um_tgts, ws.d_um_wts, ws.d_um_lss, ws.dlogits, ws.d_loss, R, V);
            gemm_row_major(cublas, R, D, V, ws.dlogits, false, model.embed.w, false, ws.dh_rows_buf, 0.0f);
            gemm_row_major(cublas, V, D, R, ws.dlogits, true, ws.h_rows_buf, false, model.embed.g, 1.0f);
        }
        k_scatter_add_rows<<<grid_for(static_cast<int64_t>(R) * D), 256>>>(ws.dh_final, ws.d_um_rows, ws.dh_rows_buf, R, D);
    }

    // 7. MTP heads (each head owns its own slot [m * B] for async H2D)
    if (pv_pos >= 0 && pv_pos < T && cfg.mtp_heads > 0) {
        std::vector<float> mtp_w(B, 0.0f);
        for (int32_t b = 0; b < B; ++b) {
            int32_t mv = 0;
            for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
                int32_t tgt = pv_pos + 2 + m;
                if (tgt < seq_len && tok_ptrs[b][tgt] != tok::PAD) ++mv;
            }
            if (mv > 0) mtp_w[b] = 0.3f * sample_weights[b] / static_cast<float>(mv);
        }
        for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
            int32_t tgt_pos = pv_pos + 2 + m;
            size_t slot = static_cast<size_t>(m) * B;
            int32_t Rm = 0;
            for (int32_t b = 0; b < B; ++b) {
                if (tgt_pos < seq_len && tok_ptrs[b][tgt_pos] != tok::PAD && mtp_w[b] > 0.0f) {
                    ws.h_mtp_rows[slot + Rm] = b * T + pv_pos;
                    ws.h_mtp_tgts[slot + Rm] = tok_ptrs[b][tgt_pos];
                    ws.h_mtp_wts[slot + Rm] = mtp_w[b];
                    ws.h_mtp_lss[slot + Rm] = label_smooth;
                    ++Rm;
                }
            }
            if (Rm == 0) continue;
            CUDA_CHECK(cudaMemcpyAsync(ws.d_mtp_rows + slot, ws.h_mtp_rows + slot, Rm * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_mtp_tgts + slot, ws.h_mtp_tgts + slot, Rm * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_mtp_wts + slot, ws.h_mtp_wts + slot, Rm * sizeof(float), cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_mtp_lss + slot, ws.h_mtp_lss + slot, Rm * sizeof(float), cudaMemcpyHostToDevice, 0));
            k_gather_rows<<<grid_for(static_cast<int64_t>(Rm) * D), 256>>>(ws.h_final, ws.d_mtp_rows + slot, ws.mtp_in, Rm, D);
            dev_linear_fwd(cublas, model.mtp_adapters[m], ws.mtp_in, ws.mtp_xe, Rm, ws.mtp_out, use_ste, ws, use_fp16, nullptr);
            if (tc_ok(use_fp16, Rm, V, D)) {
                int64_t nh = static_cast<int64_t>(Rm) * D;
                k_f32_to_f16<<<grid_for(nh), 256>>>(ws.mtp_out, ws.fp16_b, nh);
                gemm_rm_f16(cublas, Rm, V, D, ws.fp16_b, false, model.embed_f16, true, ws.logits, 0.0f);
                k_ce_full_bwd<<<Rm, 256>>>(ws.logits, ws.d_mtp_tgts + slot, ws.d_mtp_wts + slot, ws.d_mtp_lss + slot, ws.dlogits, ws.d_loss, Rm, V);
                int64_t ndl = static_cast<int64_t>(Rm) * V;
                k_f32_to_f16<<<grid_for(ndl), 256>>>(ws.dlogits, ws.fp16_a, ndl);
                gemm_rm_f16(cublas, Rm, D, V, ws.fp16_a, false, model.embed_f16, false, ws.mtp_d_out, 0.0f);
                gemm_rm_f16(cublas, V, D, Rm, ws.fp16_a, true, ws.fp16_b, false, model.embed.g, 1.0f);
            } else {
                gemm_row_major(cublas, Rm, V, D, ws.mtp_out, false, model.embed.w, true, ws.logits, 0.0f);
                k_ce_full_bwd<<<Rm, 256>>>(ws.logits, ws.d_mtp_tgts + slot, ws.d_mtp_wts + slot, ws.d_mtp_lss + slot, ws.dlogits, ws.d_loss, Rm, V);
                gemm_row_major(cublas, Rm, D, V, ws.dlogits, false, model.embed.w, false, ws.mtp_d_out, 0.0f);
                gemm_row_major(cublas, V, D, Rm, ws.dlogits, true, ws.mtp_out, false, model.embed.g, 1.0f);
            }
            dev_linear_bwd(cublas, model.mtp_adapters[m], ws.mtp_xe, ws.mtp_d_out, Rm, ws.mtp_d_in, 0.0f, ws, use_fp16, nullptr);
            k_scatter_add_rows<<<grid_for(static_cast<int64_t>(Rm) * D), 256>>>(ws.dh_final, ws.d_mtp_rows + slot, ws.mtp_d_in, Rm, D);
        }
    }
    // 7b. Training-only Per-Square Safety Head [B, 64] (occupied-masked + class weights), Pairwise & Halt
    if (sq_safety_ptrs && sq_safety_weight > 0.0f && T >= sq_off + 64) {
        for (int32_t b = 0; b < B; ++b) {
            if ((*sq_safety_ptrs)[b]) {
                std::memcpy(ws.h_sq_tgts + static_cast<size_t>(b) * 64, (*sq_safety_ptrs)[b], 64);
                int32_t occ = 0;
                for (int32_t q = 0; q < 64; ++q) if ((*sq_safety_ptrs)[b][q] & SQF_OCCUPIED) ++occ;
                ws.h_sq_wts[b] = (sq_safety_weight * sample_weights[b]) / static_cast<float>(64 * 2 + 3 * std::max(1, occ));
            } else {
                std::memset(ws.h_sq_tgts + static_cast<size_t>(b) * 64, 0, 64);
                ws.h_sq_wts[b] = 0.0f;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_sq_tgts, ws.h_sq_tgts, static_cast<size_t>(B) * 64, cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_sq_wts, ws.h_sq_wts, B * sizeof(float), cudaMemcpyHostToDevice, 0));
        k_sq_safety_fwd_bwd<<<grid_for(static_cast<int64_t>(B) * 64 * 32, 128), 128>>>(
            ws.h_final, model.sq_head_w.w, model.sq_head_b.w, ws.d_sq_tgts, ws.d_sq_wts,
            ws.dh_final, model.sq_head_w.g, model.sq_head_b.g, ws.d_loss, ws.d_loss_parts + 1,
            B, T, D, sq_off, sq_posw_undef, sq_posw_pin, sq_see_w_lose, sq_see_w_win);
    }
    if (pair_items && !pair_items->empty()) {
        int32_t Rp = std::min<int32_t>(static_cast<int32_t>(pair_items->size()), B * MAX_PAIRS_V4 * 2);
        for (int32_t i = 0; i < Rp; ++i) {
            ws.h_pr_rows[i] = (*pair_items)[i].h_row;
            ws.h_pr_good[i] = (*pair_items)[i].good;
            ws.h_pr_bad[i] = (*pair_items)[i].bad;
            ws.h_pr_wts[i] = (*pair_items)[i].wt;
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_pr_rows, ws.h_pr_rows, Rp * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_pr_good, ws.h_pr_good, Rp * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_pr_bad, ws.h_pr_bad, Rp * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_pr_wts, ws.h_pr_wts, Rp * sizeof(float), cudaMemcpyHostToDevice, 0));
        k_pairwise_rank_fwd_bwd<<<Rp, 64>>>(
            ws.h_final, model.embed.w, ws.d_pr_rows, ws.d_pr_good, ws.d_pr_bad, ws.d_pr_wts,
            ws.dh_final, model.embed.g, ws.d_loss, ws.d_loss_parts + 2, Rp, D);
    }
    if (halt_items && !halt_items->empty()) {
        int32_t Rh = std::min<int32_t>(static_cast<int32_t>(halt_items->size()), B * 2);
        for (int32_t i = 0; i < Rh; ++i) {
            ws.h_hl_rows[i] = (*halt_items)[i].h_row;
            ws.h_hl_tgts[i] = (*halt_items)[i].tgt;
            ws.h_hl_wts[i] = (*halt_items)[i].wt;
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_hl_rows, ws.h_hl_rows, Rh * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_hl_tgts, ws.h_hl_tgts, Rh * sizeof(float), cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_hl_wts, ws.h_hl_wts, Rh * sizeof(float), cudaMemcpyHostToDevice, 0));
        k_halt_bce_fwd_bwd<<<Rh, 64>>>(
            ws.h_final, model.halt_w.w, model.halt_b.w, ws.d_hl_rows, ws.d_hl_tgts, ws.d_hl_wts,
            ws.dh_final, model.halt_w.g, model.halt_b.g, ws.d_loss, ws.d_loss_parts + 3, Rh, D);
    }
    if (rl_extra && is_v5_seq) {
        int32_t Rr = 0;
        for (int32_t b = 0; b < B; ++b) {
            int32_t kc = ws.h_legal_cnts[b];
            if (kc > 0 && rl_extra->pi_legal_ptrs[b]) {
                ws.h_mk_rows[Rr] = b * T + (tok::D1_TGT_V5 - 1);
                ws.h_mk_sidx[Rr] = b;
                ws.h_mk_wts[Rr] = rl_extra->policy_wt * sample_weights[b];
                std::memcpy(ws.h_legal_pi + static_cast<size_t>(b) * kMaxLegalPerSample, rl_extra->pi_legal_ptrs[b], kc * sizeof(float));
                if (!rl_extra->ref_legal_ptrs.empty() && rl_extra->ref_legal_ptrs[b]) {
                    std::memcpy(ws.h_legal_ref + static_cast<size_t>(b) * kMaxLegalPerSample, rl_extra->ref_legal_ptrs[b], kc * sizeof(float));
                } else {
                    std::memset(ws.h_legal_ref + static_cast<size_t>(b) * kMaxLegalPerSample, 0, kc * sizeof(float));
                }
                ++Rr;
            }
            ws.h_vl_rows[b] = b * T + (tok::D1_TGT_V5 - 1);
            ws.h_vl_tgts[b] = rl_extra->z_targets[b];
            ws.h_vl_wts[b] = rl_extra->val_wt * sample_weights[b];
        }
        bool has_ref = (rl_extra->kl_beta > 0.0f && !rl_extra->ref_legal_ptrs.empty());
        if (Rr > 0) {
            CUDA_CHECK(cudaMemcpyAsync(ws.d_mk_rows, ws.h_mk_rows, Rr * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_mk_sidx, ws.h_mk_sidx, Rr * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_mk_wts, ws.h_mk_wts, Rr * sizeof(float), cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_legal_pi, ws.h_legal_pi, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(float), cudaMemcpyHostToDevice, 0));
            if (has_ref) CUDA_CHECK(cudaMemcpyAsync(ws.d_legal_ref, ws.h_legal_ref, static_cast<size_t>(B) * kMaxLegalPerSample * sizeof(float), cudaMemcpyHostToDevice, 0));
            k_soft_policy_kl_fwd_bwd<<<Rr, 64>>>(
                ws.h_final, model.embed.w, ws.d_mk_rows, ws.d_mk_sidx, ws.d_mk_wts, rl_extra->kl_beta,
                ws.d_legal_cnts, ws.d_legal_ids, ws.d_legal_pi, has_ref ? ws.d_legal_ref : nullptr,
                ws.dh_final, model.embed.g, ws.d_loss, ws.d_loss_parts + 4, Rr, D);
        }
        if (rl_extra->val_wt > 0.0f) {
            CUDA_CHECK(cudaMemcpyAsync(ws.d_vl_rows, ws.h_vl_rows, B * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_vl_tgts, ws.h_vl_tgts, B * sizeof(float), cudaMemcpyHostToDevice, 0));
            CUDA_CHECK(cudaMemcpyAsync(ws.d_vl_wts, ws.h_vl_wts, B * sizeof(float), cudaMemcpyHostToDevice, 0));
            k_value_mse_fwd_bwd<<<B, 64>>>(
                ws.h_final, model.val_w.w, model.val_b.w, ws.d_vl_rows, ws.d_vl_tgts, ws.d_vl_wts,
                ws.dh_final, model.val_w.g, model.val_b.g, ws.d_loss, ws.d_loss_parts + 5, B, D);
        }
    }
    if (prof) prof->stop(prof->ce);

    // 8. Backward: Final Norm -> Coda -> Phase B -> Phase A -> Inject -> Prelude -> Embed
    CUDA_CHECK(cudaMemsetAsync(ws.dx, 0, static_cast<size_t>(BTD) * sizeof(float), 0));
    if (prof) prof->start();
    k_rmsnorm_bwd<<<std::min(BT, 160), 256>>>(ws.x, model.final_norm.w, ws.inv_rms_f, ws.dh_final, model.final_norm.g, ws.dx, BT, D);
    if (prof) prof->stop(prof->norm);
    for (int32_t i = cfg.coda_layers - 1; i >= 0; --i) {
        dev_block_bwd(cublas, model.coda[i], cfg, ws.coda_c[i], ws, ws.dx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ws.dx_tmp, bp, sq_off, nullptr, 0, use_fp16, prof);
        std::swap(ws.dx, ws.dx_tmp);
    }

    size_t s_elems = static_cast<size_t>(B) * H * Hd * Hd;
    for (int32_t r = 0; r < Ra; ++r) {
        for (int32_t i = 0; i < cfg.core_layers; ++i) {
            size_t idx = static_cast<size_t>(r) * cfg.core_layers + i;
            if (model.core[i].is_gqa) {
                size_t kv_sz = static_cast<size_t>(B) * Ta * model.core[i].kv_dim;
                CUDA_CHECK(cudaMemsetAsync(ws.dK_a[idx], 0, kv_sz * sizeof(float), 0));
                CUDA_CHECK(cudaMemsetAsync(ws.dV_a[idx], 0, kv_sz * sizeof(float), 0));
            } else {
                CUDA_CHECK(cudaMemsetAsync(ws.dS_a[idx], 0, s_elems * sizeof(float), 0));
            }
        }
    }
    CUDA_CHECK(cudaMemsetAsync(ws.dinj, 0, static_cast<size_t>(BTD) * sizeof(float), 0));

    if (Tb > 0) {
        k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TbD), 256>>>(ws.dxb_state, TbD, 0, ws.dx, T * D, TaD, B, TbD);
        for (int32_t r = active_rb - 1; r >= 0; --r) {
            int32_t br = pb_run[r];
            int32_t src_r = std::min(r, Ra - 1);
            k_phaseb_mask_bwd<<<grid_for(static_cast<int64_t>(br) * TbD), 256>>>(ws.dxb_blk, ws.dxb_state, ws.d_r_thinks, r, br, TbD);
            for (int32_t i = cfg.core_layers - 1; i >= 0; --i) {
                const DevBlockCache& pc = ws.core_a_c[src_r][i];
                size_t idx = static_cast<size_t>(src_r) * cfg.core_layers + i;
                if (model.core[i].is_gqa) {
                    dev_block_bwd(cublas, model.core[i], cfg, ws.core_b_c[r][i], ws, ws.dxb_blk,
                                  nullptr, nullptr, pc.k_rope, pc.v, ws.dK_a[idx], ws.dV_a[idx],
                                  nullptr, nullptr, ws.dxb_tmp, bp, sq_off, ws.d_r_thinks, r, use_fp16, prof);
                } else {
                    dev_block_bwd(cublas, model.core[i], cfg, ws.core_b_c[r][i], ws, ws.dxb_blk,
                                  nullptr, ws.dS_a[idx], nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, ws.dxb_tmp, bp, sq_off, ws.d_r_thinks, r, use_fp16, prof);
                }
                std::swap(ws.dxb_blk, ws.dxb_tmp);
            }
            k_phaseb_commit_bwd<<<grid_for(static_cast<int64_t>(br) * TbD), 256>>>(ws.dxb_state, ws.dinj, ws.dxb_blk, ws.d_r_thinks, r, br, T, Tb, Ta, D);
        }
        k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TbD), 256>>>(ws.dx, T * D, TaD, ws.dxb_state, TbD, 0, B, TbD);
    }

    k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.dxa, TaD, 0, ws.dx, T * D, 0, B, TaD);
    for (int32_t r = Ra - 1; r >= 0; --r) {
        for (int32_t i = cfg.core_layers - 1; i >= 0; --i) {
            size_t idx = static_cast<size_t>(r) * cfg.core_layers + i;
            if (model.core[i].is_gqa) {
                dev_block_bwd(cublas, model.core[i], cfg, ws.core_a_c[r][i], ws, ws.dxa,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                              ws.dK_a[idx], ws.dV_a[idx], ws.dxa_tmp, bp, sq_off, nullptr, 0, use_fp16, prof);
            } else {
                dev_block_bwd(cublas, model.core[i], cfg, ws.core_a_c[r][i], ws, ws.dxa,
                              ws.dS_a[idx], nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, ws.dxa_tmp, bp, sq_off, nullptr, 0, use_fp16, prof);
            }
            std::swap(ws.dxa, ws.dxa_tmp);
        }
        k_add_slice_2d_scaled<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.dinj, T * D, 0, ws.dxa, TaD, 0, B, TaD, scale_a);
    }
    k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.dx, T * D, 0, ws.dxa, TaD, 0, B, TaD);

    dev_linear_bwd(cublas, model.w_inject, ws.xe_inj, ws.dinj, BT, ws.dx, 1.0f, ws, use_fp16, prof);
    for (int32_t i = cfg.prelude_layers - 1; i >= 0; --i) {
        dev_block_bwd(cublas, model.prelude[i], cfg, ws.pre_c[i], ws, ws.dx, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ws.dx_tmp, bp, sq_off, nullptr, 0, use_fp16, prof);
        std::swap(ws.dx, ws.dx_tmp);
    }
    k_embed_bwd<<<grid_for(BTD), 256>>>(ws.d_in_toks, ws.dx, model.embed.g, model.rank_emb.g, model.file_emb.g,
                                        sq_feat_ptrs ? ws.d_sq_feat : nullptr, sq_feat_ptrs ? ws.d_feat_drop : nullptr,
                                        model.atk_emb.g, model.def_emb.g, model.pin_emb.g, model.undef_emb.g,
                                        B, T, D, V, model.is_gen2 ? 1 : 0, sq_off);

    CUDA_CHECK(cudaMemcpyAsync(ws.h_loss, ws.d_loss, sizeof(float), cudaMemcpyDeviceToHost, 0));
    if (out_loss_parts) CUDA_CHECK(cudaMemcpyAsync(ws.h_loss_parts, ws.d_loss_parts, 6 * sizeof(float), cudaMemcpyDeviceToHost, 0));
    CUDA_CHECK(cudaStreamSynchronize(0));
    if (out_loss_parts) {
        float tot = *ws.h_loss;
        out_loss_parts[1] = ws.h_loss_parts[1]; // sq
        out_loss_parts[2] = ws.h_loss_parts[2]; // pair
        out_loss_parts[3] = ws.h_loss_parts[3]; // halt
        out_loss_parts[4] = ws.h_loss_parts[4]; // kl_sum
        out_loss_parts[5] = ws.h_loss_parts[5]; // val_mse_sum
        out_loss_parts[0] = tot - (out_loss_parts[1] + out_loss_parts[2] + out_loss_parts[3]);
    }
    return *ws.h_loss;
}

// ============================================================================
// 5. CPU Reference Eval (100% Parity with bitloop_train.cpp evaluate_dp)
// ============================================================================
namespace cpu_eval {
struct EvalMetrics {
    double val_loss = 0.0, ar_m1_top1 = 0.0, ar_m1_top3 = 0.0;
    double ar_c_acc = 0.0, ar_halt_acc = 0.0, ar_e600_m1 = 0.0, ar_e2500_m1 = 0.0;
    double sq_atk_acc = 0.0, sq_def_acc = 0.0, sq_see_acc = 0.0;
    double sq_undef_rec = 0.0, sq_undef_prec = 0.0, sq_pin_rec = 0.0, sq_pin_prec = 0.0;
    double sq_see0_rec = 0.0, sq_see2_rec = 0.0;
    double pair_acc = 0.0, draft_pair_acc = 0.0;
    size_t n_e600 = 0, n_e2500 = 0;
};

static inline float dot_f32(const float* a, const float* b, int32_t n) {
    float s = 0.0f; for (int32_t i = 0; i < n; ++i) s += a[i] * b[i]; return s;
}
static uint16_t pick_c(const std::vector<float>& ew, int32_t D, const float* h, const std::vector<uint16_t>& cs) {
    uint16_t bi = cs[0]; float bs = -1e30f;
    for (uint16_t id : cs) { float s = dot_f32(ew.data() + static_cast<size_t>(id) * D, h, D); if (s > bs) { bs = s; bi = id; } }
    return bi;
}
static float ce_loss_only(const std::vector<float>& ew, int32_t D, int32_t V, const float* h, uint16_t tgt, float wt, const std::vector<uint16_t>* lids = nullptr) {
    int32_t tp = -1;
    std::vector<float> lg;
    if (lids && !lids->empty()) {
        for (size_t i = 0; i < lids->size(); ++i) if ((*lids)[i] == tgt) { tp = static_cast<int32_t>(i); break; }
        if (tp >= 0) {
            lg.resize(lids->size());
            for (size_t i = 0; i < lids->size(); ++i) lg[i] = dot_f32(ew.data() + static_cast<size_t>((*lids)[i]) * D, h, D);
        }
    }
    if (tp < 0) {
        tp = tgt; lg.resize(V);
        for (int32_t v = 0; v < V; ++v) lg[v] = dot_f32(ew.data() + static_cast<size_t>(v) * D, h, D);
    }
    float ml = -1e30f; for (float x : lg) ml = std::max(ml, x);
    double se = 0.0; for (float& x : lg) { x = fast_exp_scalar(x - ml); se += x; }
    return -wt * std::log(std::max(1e-12f, lg[tp] / static_cast<float>(se + 1e-12)));
}
// Batched forward-only GPU pass reusing DevScratch (B <= ws.B, T <= ws.T).
static void forward_hidden_batch_gpu(cublasHandle_t cublas, DevModel& model, DevScratch& ws,
                                     const uint16_t* const* tok_ptrs, const uint8_t* const* sq_feat_ptrs,
                                     const int32_t* r_thinks, int32_t B, int32_t T, std::vector<float>& h_out,
                                     bool use_fp16 = false, bool last_row_only = false) {
    const auto& cfg = model.cfg;
    const int32_t D = cfg.d_model, V = cfg.vocab_size;
    const int32_t Ta = std::min(T, tok::PHASE_SPLIT_V5), Tb = T - Ta;
    const int32_t Ra = std::min(tok::R_PREFILL_V5, cfg.max_loops);
    const int32_t BT = B * T, BTD = BT * D;
    const float scale_a = 1.0f / std::sqrt(static_cast<float>(Ra));
    const int32_t bp = model.is_gen2 ? tok::BIDIR_PREFIX_V5 : 0;
    const int32_t sq_off = tok::BOARD_OFF_V5;

    for (int32_t b = 0; b < B; ++b) {
        for (int32_t t = 0; t < T; ++t) ws.h_in_toks[static_cast<size_t>(b) * T + t] = std::min<uint16_t>(tok_ptrs[b][t], uint16_t(V - 1));
        ws.h_r_thinks[b] = std::max(1, std::min(ws.max_Rb, r_thinks[b]));
        if (sq_feat_ptrs && sq_feat_ptrs[b]) {
            std::memcpy(ws.h_sq_feat + static_cast<size_t>(b) * 64, sq_feat_ptrs[b], 64);
            ws.h_feat_drop[b] = 0;
        }
    }
    int32_t max_r_b = 1;
    for (int32_t b = 0; b < B; ++b) max_r_b = std::max(max_r_b, ws.h_r_thinks[b]);

    CUDA_CHECK(cudaMemcpyAsync(ws.d_in_toks, ws.h_in_toks, static_cast<size_t>(BT) * sizeof(uint16_t), cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_r_thinks, ws.h_r_thinks, B * sizeof(int32_t), cudaMemcpyHostToDevice, 0));
    if (sq_feat_ptrs) {
        CUDA_CHECK(cudaMemcpyAsync(ws.d_sq_feat, ws.h_sq_feat, static_cast<size_t>(B) * 64, cudaMemcpyHostToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_feat_drop, ws.h_feat_drop, B, cudaMemcpyHostToDevice, 0));
    }

    k_embed_fwd<<<grid_for(BTD), 256>>>(ws.d_in_toks, model.embed.w, model.rank_emb.w, model.file_emb.w,
                                        sq_feat_ptrs ? ws.d_sq_feat : nullptr, sq_feat_ptrs ? ws.d_feat_drop : nullptr,
                                        model.atk_emb.w, model.def_emb.w, model.pin_emb.w, model.undef_emb.w,
                                        ws.x, B, T, D, V, model.is_gen2 ? 1 : 0, sq_off);
    for (int32_t i = 0; i < cfg.prelude_layers; ++i) {
        dev_block_fwd(cublas, model.prelude[i], cfg, ws.x, B, T, 0, nullptr, nullptr, nullptr, nullptr, 0, ws.dx_tmp, ws.pre_c[i], ws, true, bp, sq_off, nullptr, 0, use_fp16, nullptr);
        std::swap(ws.x, ws.dx_tmp);
    }
    CUDA_CHECK(cudaMemcpyAsync(ws.e_anchor, ws.x, static_cast<size_t>(BTD) * sizeof(float), cudaMemcpyDeviceToDevice, 0));
    dev_linear_fwd(cublas, model.w_inject, ws.e_anchor, ws.xe_inj, BT, ws.inj, true, ws, use_fp16, nullptr);

    const int32_t TaD = Ta * D, TbD = Tb * D;
    k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.xa_buf, TaD, 0, ws.x, T * D, 0, B, TaD);
    for (int32_t r = 0; r < Ra; ++r) {
        k_add_slice_2d_scaled<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.xa_buf, TaD, 0, ws.inj, T * D, 0, B, TaD, scale_a);
        for (int32_t i = 0; i < cfg.core_layers; ++i) {
            dev_block_fwd(cublas, model.core[i], cfg, ws.xa_buf, B, Ta, 0, nullptr, nullptr, nullptr, nullptr, 0, ws.xa_tmp, ws.core_a_c[r][i], ws, true, bp, sq_off, nullptr, 0, use_fp16, nullptr);
            std::swap(ws.xa_buf, ws.xa_tmp);
        }
    }
    k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TaD), 256>>>(ws.x, T * D, 0, ws.xa_buf, TaD, 0, B, TaD);

    if (Tb > 0) {
        k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TbD), 256>>>(ws.xb_state, TbD, 0, ws.x, T * D, TaD, B, TbD);
        for (int32_t r = 0; r < max_r_b; ++r) {
            int32_t src_r = std::min(r, Ra - 1);
            k_phaseb_prep_fwd<<<grid_for(static_cast<int64_t>(B) * TbD), 256>>>(ws.xb_in, ws.xb_state, ws.inj, ws.d_r_thinks, r, B, T, Tb, Ta, D);
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                const DevBlockCache& pc = ws.core_a_c[src_r][i];
                const __half* si = model.core[i].is_gqa ? nullptr : pc.S_hist;
                const float* si32 = model.core[i].is_gqa ? nullptr : pc.S_hist_f32;
                const float* kp = model.core[i].is_gqa ? pc.k_rope : nullptr;
                const float* vp = model.core[i].is_gqa ? pc.v : nullptr;
                dev_block_fwd(cublas, model.core[i], cfg, ws.xb_in, B, Tb, Ta, si, si32, kp, vp, Ta, ws.xb_tmp, ws.core_b_c[r][i], ws, true, bp, sq_off, ws.d_r_thinks, r, use_fp16, nullptr);
                std::swap(ws.xb_in, ws.xb_tmp);
            }
            k_phaseb_commit_fwd<<<grid_for(static_cast<int64_t>(B) * TbD), 256>>>(ws.xb_state, ws.xb_in, ws.d_r_thinks, r, B, TbD);
        }
        k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * TbD), 256>>>(ws.x, T * D, TaD, ws.xb_state, TbD, 0, B, TbD);
    }

    for (int32_t i = 0; i < cfg.coda_layers; ++i) {
        dev_block_fwd(cublas, model.coda[i], cfg, ws.x, B, T, 0, nullptr, nullptr, nullptr, nullptr, 0, ws.dx_tmp, ws.coda_c[i], ws, true, bp, sq_off, nullptr, 0, use_fp16, nullptr);
        std::swap(ws.x, ws.dx_tmp);
    }
    k_rmsnorm_fwd<<<BT, 256>>>(ws.x, model.final_norm.w, ws.h_final, ws.inv_rms_f, BT, D, cfg.rms_eps);
    if (last_row_only) {
        k_copy_slice_2d<<<grid_for(static_cast<int64_t>(B) * D), 256>>>(ws.d_last_h, D, 0, ws.h_final, T * D, (T - 1) * D, B, D);
        h_out.resize(static_cast<size_t>(B) * D);
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), ws.d_last_h, static_cast<size_t>(B) * D * sizeof(float), cudaMemcpyDeviceToHost, 0));
    } else {
        h_out.resize(static_cast<size_t>(BTD));
        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), ws.h_final, static_cast<size_t>(BTD) * sizeof(float), cudaMemcpyDeviceToHost, 0));
    }
    CUDA_CHECK(cudaStreamSynchronize(0));
}

// Validation ALWAYS runs on raw un-augmented val samples.
static EvalMetrics run_eval_gpu(cublasHandle_t cublas, DevModel& m, DevScratch& ws, bool ema,
                                const std::vector<BldSampleV4>& val, size_t max_loss, size_t ar_samples) {
    EvalMetrics em;
    const auto& cfg = m.cfg;
    const int32_t T = tok::SEQ_LEN_V5 - 1, D = cfg.d_model, V = cfg.vocab_size;
    const auto& ew = ema ? m.embed.h_ema : m.embed.h_w;
    const auto& sqw = ema ? m.sq_head_w.h_ema : m.sq_head_w.h_w;
    const auto& sqb = ema ? m.sq_head_b.h_ema : m.sq_head_b.h_w;
    const auto& hlw = ema ? m.halt_w.h_ema : m.halt_w.h_w;
    const auto& hlb = ema ? m.halt_b.h_ema : m.halt_b.h_w;

    auto params = m.all_params();
    if (ema) for (auto* p : params) std::swap(p->w, p->ema_w);
    m.refresh_ste(true, false);

    int32_t nt = std::max(1, std::min(4, static_cast<int32_t>(std::thread::hardware_concurrency())));
    ThreadPool pool(nt);
    size_t nl = std::min(val.size(), max_loss), na = std::min(val.size(), ar_samples);
    size_t n_loss = 0, sq_tot = 0, sq_occ = 0, sq_atk_ok = 0, sq_def_ok = 0, sq_see_ok = 0;
    size_t u_tp = 0, u_pos = 0, u_pred = 0, p_tp = 0, p_pos = 0, p_pred = 0;
    size_t s0_tp = 0, s0_pos = 0, s2_tp = 0, s2_pos = 0;
    size_t pr_tot = 0, pr_ok = 0, pr_dr_ok = 0, hl_tot = 0, hl_ok = 0, c_tot = 0, c_ok = 0;
    std::vector<float> h_out;

    for (size_t base = 0; base < nl; base += static_cast<size_t>(ws.B)) {
        int32_t bs = static_cast<int32_t>(std::min<size_t>(ws.B, nl - base));
        std::vector<const uint16_t*> ptrs(bs);
        std::vector<const uint8_t*> fptrs(bs);
        std::vector<int32_t> rths(bs, 2);
        for (int32_t b = 0; b < bs; ++b) {
            const auto& s = val[((base + b) * val.size()) / nl];
            ptrs[b] = s.tokens;
            fptrs[b] = s.sq_feat;
        }
        cpu_eval::forward_hidden_batch_gpu(cublas, m, ws, ptrs.data(), fptrs.data(), rths.data(), bs, T, h_out);
        std::vector<double> ll(nt, 0.0);
        std::vector<size_t> locc(nt, 0), latk(nt, 0), ldef(nt, 0), lsee(nt, 0);
        std::vector<size_t> lutp(nt, 0), lupos(nt, 0), lupr(nt, 0), lptp(nt, 0), lppos(nt, 0), lppr(nt, 0);
        std::vector<size_t> ls0tp(nt, 0), ls0p(nt, 0), ls2tp(nt, 0), ls2p(nt, 0);
        std::vector<size_t> lprt(nt, 0), lpro(nt, 0), lprd(nt, 0), lhlt(nt, 0), lhlo(nt, 0), lct(nt, 0), lco(nt, 0);
        pool.run([&](int tid, int nthr) {
            for (int32_t b = tid; b < bs; b += nthr) {
                const auto& s = val[((base + b) * val.size()) / nl];
                const float* hb = h_out.data() + static_cast<size_t>(b) * T * D;
                bool is_ref = (s.is_refute != 0);
                float wsum = 0.0f;
                for (int32_t t = tok::OUT_START_V5; t < tok::OUT_END_V5; ++t) if (s.tokens[t] != tok::PAD) wsum += token_loss_weight_v5(t, is_ref);
                float iw = wsum > 0 ? 1.0f / wsum : 0.0f, sl = 0.0f;
                auto lids = extract_legal_ids(s.tokens, tok::BOARD_OFF_V5);
                for (int32_t t = tok::OUT_START_V5; t < tok::OUT_END_V5; ++t) {
                    if (s.tokens[t] == tok::PAD) continue;
                    float wt = token_loss_weight_v5(t, is_ref) * iw;
                    sl += ce_loss_only(ew, D, V, hb + (t - 1) * D, s.tokens[t], wt, is_root_move_v5(t, is_ref) ? &lids : nullptr);
                }
                ll[tid] += sl;
                // C1..C3/C0 accuracy & p_halt accuracy
                ++lct[tid];
                std::vector<uint16_t> ccs = {tok::SYM_C0, tok::SYM_C1, tok::SYM_C2, tok::SYM_C3};
                if (pick_c(ew, D, hb + (tok::C1_TGT_V5 - 1) * D, ccs) == s.tokens[tok::C1_TGT_V5]) ++lco[tid];
                float hz1 = dot_f32(hlw.data(), hb + (tok::H1_TGT_V5 - 1) * D, D) + hlb[0];
                ++lhlt[tid];
                if ((hz1 >= 0.0f) == (!is_ref)) ++lhlo[tid];
                if (is_ref) {
                    float hz2 = dot_f32(hlw.data(), hb + (tok::H2_TGT_V5 - 1) * D, D) + hlb[0];
                    ++lhlt[tid];
                    if (hz2 >= 0.0f) ++lhlo[tid];
                }
                for (int32_t sq = 0; sq < 64; ++sq) {
                    const float* hs = hb + static_cast<size_t>(tok::BOARD_OFF_V5 + sq) * D;
                    float z[7];
                    for (int32_t c = 0; c < 7; ++c) z[c] = dot_f32(sqw.data() + static_cast<size_t>(c) * D, hs, D) + sqb[c];
                    uint8_t fl = s.sq_safety[sq];
                    if ((z[0] >= 0.0f) == ((fl & SQF_ATK_OPP) != 0)) ++latk[tid];
                    if ((z[1] >= 0.0f) == ((fl & SQF_DEF_ME) != 0)) ++ldef[tid];
                    if (fl & SQF_OCCUPIED) {
                        ++locc[tid];
                        bool up = (z[2] >= 0.0f), uy = (fl & SQF_UNDEF_ATK) != 0;
                        if (up) ++lupr[tid];
                        if (uy) ++lupos[tid];
                        if (up && uy) ++lutp[tid];
                        bool pp = (z[3] >= 0.0f), py = (fl & SQF_PIN) != 0;
                        if (pp) ++lppr[tid];
                        if (py) ++lppos[tid];
                        if (pp && py) ++lptp[tid];
                        int32_t ps = (z[5] >= z[4] && z[5] >= z[6]) ? 1 : ((z[6] >= z[4]) ? 2 : 0);
                        int32_t ys = (fl >> SQF_SEE_SHIFT) & SQF_SEE_MASK;
                        if (ps == ys) ++lsee[tid];
                        if (ys == 0) { ++ls0p[tid]; if (ps == 0) ++ls0tp[tid]; }
                        if (ys == 2) { ++ls2p[tid]; if (ps == 2) ++ls2tp[tid]; }
                    }
                }
                int32_t mv_row = (is_ref ? tok::MOVE_REFUTE_V5 : tok::MOVE_DIRECT_V5) - 1;
                int32_t dr_row = (is_ref ? tok::D2_TGT_V5 : tok::D1_TGT_V5) - 1;
                for (int32_t k = 0; k < s.n_pairs && k < MAX_PAIRS_V4; ++k) {
                    const float* eg = ew.data() + static_cast<size_t>(s.pair_good[k]) * D;
                    const float* eb = ew.data() + static_cast<size_t>(s.pair_bad[k]) * D;
                    ++lprt[tid];
                    if (dot_f32(eg, hb + size_t(mv_row) * D, D) > dot_f32(eb, hb + size_t(mv_row) * D, D)) ++lpro[tid];
                    if (dot_f32(eg, hb + size_t(dr_row) * D, D) > dot_f32(eb, hb + size_t(dr_row) * D, D)) ++lprd[tid];
                }
            }
        });
        for (int t = 0; t < nt; ++t) {
            em.val_loss += ll[t]; sq_occ += locc[t];
            sq_atk_ok += latk[t]; sq_def_ok += ldef[t]; sq_see_ok += lsee[t];
            u_tp += lutp[t]; u_pos += lupos[t]; u_pred += lupr[t];
            p_tp += lptp[t]; p_pos += lppos[t]; p_pred += lppr[t];
            s0_tp += ls0tp[t]; s0_pos += ls0p[t]; s2_tp += ls2tp[t]; s2_pos += ls2p[t];
            pr_tot += lprt[t]; pr_ok += lpro[t]; pr_dr_ok += lprd[t];
            hl_tot += lhlt[t]; hl_ok += lhlo[t]; c_tot += lct[t]; c_ok += lco[t];
        }
        sq_tot += static_cast<size_t>(bs) * 64;
        n_loss += static_cast<size_t>(bs);
    }
    if (n_loss) em.val_loss /= double(n_loss);
    if (sq_tot) { em.sq_atk_acc = 100.0 * sq_atk_ok / sq_tot; em.sq_def_acc = 100.0 * sq_def_ok / sq_tot; }
    if (sq_occ) em.sq_see_acc = 100.0 * sq_see_ok / sq_occ;
    em.sq_undef_rec = u_pos ? 100.0 * u_tp / u_pos : 0.0;
    em.sq_undef_prec = u_pred ? 100.0 * u_tp / u_pred : 0.0;
    em.sq_pin_rec = p_pos ? 100.0 * p_tp / p_pos : 0.0;
    em.sq_pin_prec = p_pred ? 100.0 * p_tp / p_pred : 0.0;
    em.sq_see0_rec = s0_pos ? 100.0 * s0_tp / s0_pos : 0.0;
    em.sq_see2_rec = s2_pos ? 100.0 * s2_tp / s2_pos : 0.0;
    em.pair_acc = pr_tot ? 100.0 * pr_ok / pr_tot : 0.0;
    em.draft_pair_acc = pr_tot ? 100.0 * pr_dr_ok / pr_tot : 0.0;
    em.ar_halt_acc = hl_tot ? 100.0 * hl_ok / hl_tot : 0.0;
    em.ar_c_acc = c_tot ? 100.0 * c_ok / c_tot : 0.0;

    // Free-run 1-step draft eval on un-augmented val (reads <D> m1 from prefix [0..94] + <D>)
    size_t n_ar = 0, s1 = 0, s3 = 0, s6 = 0, s25 = 0;
    for (size_t base = 0; base < na; base += static_cast<size_t>(ws.B)) {
        int32_t bs = static_cast<int32_t>(std::min<size_t>(ws.B, na - base));
        std::vector<uint16_t> seqs(static_cast<size_t>(bs) * tok::SEQ_LEN_V5, tok::PAD);
        std::vector<const uint16_t*> ptrs(bs);
        std::vector<const uint8_t*> fptrs(bs);
        std::vector<int32_t> rths(bs, 2);
        std::vector<std::vector<uint16_t>> mvcs(bs);
        std::vector<uint8_t> valid(bs, 0);
        for (int32_t b = 0; b < bs; ++b) {
            const auto& s = val[((base + b) * val.size()) / na];
            uint16_t* dst = seqs.data() + static_cast<size_t>(b) * tok::SEQ_LEN_V5;
            std::memcpy(dst, s.tokens, tok::IN_LEN_V5 * sizeof(uint16_t));
            dst[tok::D1_POS_V5] = tok::SYM_D;
            ptrs[b] = dst;
            fptrs[b] = s.sq_feat;
            auto lids = extract_legal_ids(s.tokens, tok::BOARD_OFF_V5);
            if (!lids.empty()) { valid[b] = 1; mvcs[b] = std::move(lids); }
        }
        cpu_eval::forward_hidden_batch_gpu(cublas, m, ws, ptrs.data(), fptrs.data(), rths.data(), bs, tok::D1_TGT_V5, h_out);
        for (int32_t b = 0; b < bs; ++b) if (valid[b]) {
            const auto& s = val[((base + b) * val.size()) / na];
            const float* hr = h_out.data() + (static_cast<size_t>(b) * tok::D1_TGT_V5 + (tok::D1_TGT_V5 - 1)) * D;
            std::vector<std::pair<float, uint16_t>> sc;
            for (uint16_t id : mvcs[b]) sc.push_back({dot_f32(ew.data() + static_cast<size_t>(id) * D, hr, D), id});
            std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& c) { return a.first > c.first; });
            uint16_t tm1 = s.is_refute ? s.tokens[tok::MOVE_REFUTE_V5] : s.tokens[tok::MOVE_DIRECT_V5];
            bool ok1 = (sc[0].second == tm1);
            if (ok1) ++s1;
            if (s.tokens[tok::ELO_IDX_V5] == tok::ELO_BASE + 0) { ++em.n_e600; if (ok1) ++s6; }
            else if (s.tokens[tok::ELO_IDX_V5] == tok::ELO_BASE + 6) { ++em.n_e2500; if (ok1) ++s25; }
            for (size_t k = 0; k < std::min<size_t>(3, sc.size()); ++k) if (sc[k].second == tm1) { ++s3; break; }
            ++n_ar;
        }
    }
    if (ema) for (auto* p : params) std::swap(p->w, p->ema_w);
    if (n_ar) { em.ar_m1_top1 = 100.0 * s1 / n_ar; em.ar_m1_top3 = 100.0 * s3 / n_ar; }
    em.ar_e600_m1 = em.n_e600 ? 100.0 * s6 / em.n_e600 : 0.0;
    em.ar_e2500_m1 = em.n_e2500 ? 100.0 * s25 / em.n_e2500 : 0.0;
    return em;
}
} // namespace cpu_eval

// ============================================================================
// 6. GPU Finite-Difference Gradient Check (18/18 Parity with bitloop_train.cpp)
// ============================================================================
static int run_grad_check_cuda(cublasHandle_t cublas, float label_smooth, float tactical_boost, bool use_tac_cls_weight) {
    ModelConfig cfg;
    cfg.vocab_size = 32; cfg.d_model = 16; cfg.d_ff = 32; cfg.n_heads = 2; cfg.n_kv_heads = 1;
    cfg.window_size = 8; cfg.prelude_layers = 1; cfg.core_layers = 2; cfg.coda_layers = 1;
    cfg.gqa_every = 2; cfg.mtp_heads = 3; cfg.max_loops = 4;

    DevModel model; model.init(cfg, 7, true);
    DevScratch ws; ws.alloc(cfg, 1, 14, 7, 2, 4, false);
    const uint16_t seq[14] = {1, 5, 8, 12, 3, 7, 10, 14, 19, 22, 25, 21, 2, 0};
    const std::vector<uint16_t> test_legal = {15, 19, 20, 21, 22, 25};

    auto eval_loss = [&]() -> float {
        model.zero_grads();
        model.refresh_ste(false);
        return forward_backward_batch_gpu(cublas, model, ws, {seq}, {0}, {tactical_boost}, {test_legal}, {4},
                                          14, 7, 13, 6, 11, false, label_smooth, 6);
    };

    std::vector<std::pair<std::string, DevParam*>> checks = {
        {"embed", &model.embed}, {"rank_emb", &model.rank_emb}, {"file_emb", &model.file_emb},
        {"pre.w_q", &model.prelude[0].w_q.weight}, {"pre.w_alpha", &model.prelude[0].w_gate_alpha.weight},
        {"pre.w_ff_gate", &model.prelude[0].w_ff_gate.weight}, {"pre.norm_attn", &model.prelude[0].norm_attn},
        {"core0.gla.w_k", &model.core[0].w_k.weight}, {"core1.gqa.w_q", &model.core[1].w_q.weight},
        {"core1.gqa.w_k", &model.core[1].w_k.weight}, {"core1.gqa.w_v", &model.core[1].w_v.weight},
        {"core1.gqa.w_o", &model.core[1].w_o.weight}, {"core1.gqa.rel_bias", &model.core[1].rel_bias},
        {"core1.norm_ffn", &model.core[1].norm_ffn},
        {"w_inject", &model.w_inject.weight}, {"coda.w_ff_down", &model.coda[0].w_ff_down.weight},
        {"final_norm", &model.final_norm}, {"mtp0", &model.mtp_adapters[0].weight}, {"mtp2", &model.mtp_adapters[2].weight},
    };
    float worst_rel = 0.0f;
    bool all_ok = true;
    for (auto& [name, p] : checks) {
        const float eps = (name == "embed" || name == "rank_emb" || name == "file_emb") ? 2e-3f : 1e-2f;
        eval_loss();
        std::vector<float> saved_g(p->n);
        CUDA_CHECK(cudaMemcpy(saved_g.data(), p->g, p->n * sizeof(float), cudaMemcpyDeviceToHost));
        size_t idxs[3] = {0, p->n / 2, p->n - 1};
        if (name == "embed") { idxs[0] = seq[1] * 16 + 3; idxs[1] = seq[8] * 16 + 5; idxs[2] = seq[11] * 16 + 7; }
        else if (name == "rank_emb") { idxs[0] = 0; idxs[1] = 16 + 5; idxs[2] = 15; }
        else if (name == "file_emb") { idxs[0] = 0; idxs[1] = 3 * 16 + 7; idxs[2] = 6 * 16 + 15; }
        else if (name == "core1.gqa.rel_bias") { idxs[0] = 7 * 15 + 6; idxs[1] = 7 * 15 + 11; idxs[2] = (15 + 8) * 15 + 5; }
        float max_rel = 0.0f; bool ok = true;
        DevParam* pp = p;
        for (size_t idx : idxs) {
            float orig = 0.0f;
            CUDA_CHECK(cudaMemcpy(&orig, pp->w + idx, sizeof(float), cudaMemcpyDeviceToHost));
            auto fd_at = [&](float e, float& lp_o, float& lm_o) {
                float vp = orig + e, vm = orig - e;
                CUDA_CHECK(cudaMemcpy(pp->w + idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
                lp_o = eval_loss();
                CUDA_CHECK(cudaMemcpy(pp->w + idx, &vm, sizeof(float), cudaMemcpyHostToDevice));
                lm_o = eval_loss();
                CUDA_CHECK(cudaMemcpy(pp->w + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
                return (lp_o - lm_o) / (2.0f * e);
            };
            float lp = 0.0f, lm = 0.0f;
            float ana = saved_g[idx], num = fd_at(eps, lp, lm);
            float abs_err = std::fabs(ana - num), scale = std::max(std::fabs(ana), std::fabs(num));
            float rel = abs_err / std::max(1e-3f, scale);
            if (abs_err > 1e-4f + 5e-3f * scale) {
                // 4th-order Richardson cancels O(eps^2) curvature while keeping strict tolerance.
                float lp2 = 0.0f, lm2 = 0.0f, num2 = fd_at(eps * 2.0f, lp2, lm2);
                float num_r = (4.0f * num - num2) / 3.0f;
                float aer = std::fabs(ana - num_r), scr = std::max(std::fabs(ana), std::fabs(num_r));
                float rel_r = aer / std::max(1e-3f, scr);
                std::cout << "    [richardson " << name << "[" << idx << "] eps=" << eps << "] ana=" << ana
                          << " num=" << num << " num2=" << num2 << " rich=" << num_r << "\n";
                rel = rel_r;
                if (aer > 1e-4f + 5e-3f * scr) ok = false;
            }
            max_rel = std::max(max_rel, rel);
        }
        if (!ok) all_ok = false;
        worst_rel = std::max(worst_rel, max_rel);
        std::cout << "  cuda grad-check " << std::left << std::setw(18) << name
                  << " max_rel_err=" << std::scientific << max_rel << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    }
    // Verify class-weighted loss multiplier table & GPU gradient scaling on exact SEQ_LEN_V3 TAC/TRD positions.
    {
        bool cw_ok =
            std::fabs(tac_cls_weight_mult(tok::TAC_TYPE_IDX_V3, tok::TAC_NONE, tok::SEQ_LEN_V3, true) - 0.4f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TAC_TYPE_IDX_V3, tok::TAC_HANG, tok::SEQ_LEN_V3, true) - 1.2f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TAC_TYPE_IDX_V3, tok::TAC_CHECK, tok::SEQ_LEN_V3, true) - 1.8f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TAC_TYPE_IDX_V3, tok::TAC_PIN, tok::SEQ_LEN_V3, true) - 2.5f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TAC_TYPE_IDX_V3, tok::TAC_FORK, tok::SEQ_LEN_V3, true) - 6.0f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TAC_TYPE_IDX_V3, tok::TAC_SKEWER, tok::SEQ_LEN_V3, true) - 8.0f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TRADE_IDX_V3, tok::TRD_QUIET, tok::SEQ_LEN_V3, true) - 0.4f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TRADE_IDX_V3, tok::TRD_EVADE, tok::SEQ_LEN_V3, true) - 1.2f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TRADE_IDX_V3, tok::TRD_TAKE_FREE, tok::SEQ_LEN_V3, true) - 2.0f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TRADE_IDX_V3, tok::TRD_GOOD, tok::SEQ_LEN_V3, true) - 2.5f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TRADE_IDX_V3, tok::TRD_EQ, tok::SEQ_LEN_V3, true) - 2.0f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TRADE_IDX_V3, tok::TRD_DEFEND, tok::SEQ_LEN_V3, true) - 2.5f) < 1e-6f &&
            std::fabs(tac_cls_weight_mult(tok::TRADE_IDX_V3, tok::TRD_BAD, tok::SEQ_LEN_V3, true) - 5.0f) < 1e-6f;
        ModelConfig v3c;
        v3c.vocab_size = 224; v3c.d_model = 16; v3c.d_ff = 32; v3c.n_heads = 2; v3c.n_kv_heads = 1;
        v3c.window_size = 128; v3c.prelude_layers = 1; v3c.core_layers = 2; v3c.coda_layers = 1;
        v3c.gqa_every = 2; v3c.mtp_heads = 3; v3c.max_loops = 2;
        DevModel vm; vm.init(v3c, 19, true);
        DevScratch vws; vws.alloc(v3c, 1, tok::SEQ_LEN_V3, tok::PHASE_SPLIT, tok::R_PREFILL, v3c.max_loops, false);
        uint16_t vseq[tok::SEQ_LEN_V3];
        for (int i = 0; i < tok::SEQ_LEN_V3; ++i) vseq[i] = static_cast<uint16_t>((i < 64) ? 16 : (i == 64 ? 29 : 140));
        vseq[tok::R_TGT_IDX_V3] = tok::R2;
        vseq[tok::TAC_TYPE_IDX_V3] = tok::TAC_SKEWER; // 8.0x
        vseq[tok::TRADE_IDX_V3] = tok::TRD_BAD;       // 5.0x
        vseq[tok::EOS_V3] = tok::EOS;
        vseq[98] = tok::PAD; vseq[99] = tok::PAD;
        const std::vector<uint16_t> empty_l;
        auto v_eval = [&]() -> float {
            vm.zero_grads();
            vm.refresh_ste(false);
            return forward_backward_batch_gpu(cublas, vm, vws, {vseq}, {0}, {tactical_boost}, {empty_l}, {2},
                                              tok::SEQ_LEN_V3, tok::IN_LEN, tok::OUT_END_V3, tok::PV_POS_V3,
                                              tok::MOVE_TGT_V3, false, label_smooth, tok::BIDIR_PREFIX,
                                              false, nullptr, use_tac_cls_weight);
        };
        v_eval();
        std::vector<float> vg(vm.embed.n);
        CUDA_CHECK(cudaMemcpy(vg.data(), vm.embed.g, vm.embed.n * sizeof(float), cudaMemcpyDeviceToHost));
        size_t idxs[2] = {size_t(tok::TAC_SKEWER) * 16 + 3, size_t(tok::TRD_BAD) * 16 + 7};
        float max_cw_rel = 0.0f;
        for (size_t idx : idxs) {
            float orig = 0.0f, vp = 0.0f, vmw = 0.0f;
            const float eps = 2e-3f;
            CUDA_CHECK(cudaMemcpy(&orig, vm.embed.w + idx, sizeof(float), cudaMemcpyDeviceToHost));
            vp = orig + eps; CUDA_CHECK(cudaMemcpy(vm.embed.w + idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
            float lp = v_eval();
            vmw = orig - eps; CUDA_CHECK(cudaMemcpy(vm.embed.w + idx, &vmw, sizeof(float), cudaMemcpyHostToDevice));
            float lm = v_eval();
            CUDA_CHECK(cudaMemcpy(vm.embed.w + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
            float ana = vg[idx], num = (lp - lm) / (2.0f * eps);
            float abs_err = std::fabs(ana - num), scale = std::max(std::fabs(ana), std::fabs(num));
            max_cw_rel = std::max(max_cw_rel, abs_err / std::max(1e-3f, scale));
            if (abs_err > 1e-4f + 5e-3f * scale) cw_ok = false;
        }
        float l_on = forward_backward_batch_gpu(cublas, vm, vws, {vseq}, {0}, {1.0f}, {empty_l}, {2},
                                                tok::SEQ_LEN_V3, tok::IN_LEN, tok::OUT_END_V3, tok::PV_POS_V3,
                                                tok::MOVE_TGT_V3, false, 0.0f, tok::BIDIR_PREFIX, false, nullptr, true);
        float l_off = forward_backward_batch_gpu(cublas, vm, vws, {vseq}, {0}, {1.0f}, {empty_l}, {2},
                                                 tok::SEQ_LEN_V3, tok::IN_LEN, tok::OUT_END_V3, tok::PV_POS_V3,
                                                 tok::MOVE_TGT_V3, false, 0.0f, tok::BIDIR_PREFIX, false, nullptr, false);
        if (!(l_on > l_off * 1.15f)) cw_ok = false;
        if (!cw_ok) all_ok = false;
        worst_rel = std::max(worst_rel, max_cw_rel);
        std::cout << "  cuda tac_cls_weight(" << (use_tac_cls_weight ? "on" : "off")
                  << ") max_rel_err=" << std::scientific << max_cw_rel
                  << " l_on=" << std::fixed << l_on << " l_off=" << l_off
                  << " -> " << (cw_ok ? "PASS" : "FAIL") << "\n";
        vws.free_all(); vm.free_all();
    }
    // Verify Gen-5 Per-Square Safety Head (occupied mask + class weights), p_halt, sq_feat_emb & Pairwise Loss.
    {
        ModelConfig g5c;
        g5c.vocab_size = 224; g5c.d_model = 16; g5c.d_ff = 32; g5c.n_heads = 2; g5c.n_kv_heads = 1;
        g5c.window_size = 128; g5c.prelude_layers = 1; g5c.core_layers = 2; g5c.coda_layers = 1;
        g5c.gqa_every = 2; g5c.mtp_heads = 3; g5c.max_loops = 2;
        DevModel gm; gm.init(g5c, 29, true);
        DevScratch gws; gws.alloc(g5c, 1, tok::SEQ_LEN_V5, tok::PHASE_SPLIT_V5, tok::R_PREFILL_V5, 2, false);
        uint16_t gseq[tok::SEQ_LEN_V5];
        for (int i = 0; i < tok::SEQ_LEN_V5; ++i) gseq[i] = static_cast<uint16_t>(i < 8 ? tok::MEM_BASE + i : (i < 72 ? 16 : (i == 72 ? 29 : 140)));
        gseq[tok::BOARD_OFF_V5 + 0] = tok::PIECE_BASE + P_WR;
        gseq[tok::BOARD_OFF_V5 + 10] = tok::PIECE_BASE + P_BQ;
        gseq[95] = tok::SYM_D; gseq[96] = 210; gseq[97] = tok::SYM_R; gseq[98] = 211;
        gseq[99] = tok::SYM_C1; gseq[100] = tok::SYM_L; gseq[101] = tok::SYM_D; gseq[102] = 212;
        gseq[103] = tok::SYM_R; gseq[104] = 211; gseq[105] = tok::SYM_C0; gseq[106] = tok::SYM_H;
        gseq[107] = tok::SYM_M; gseq[108] = 212; gseq[109] = tok::EOS; gseq[110] = tok::PAD; gseq[111] = tok::PAD;
        uint8_t sq_tgts[64], sq_feat[64];
        for (int s = 0; s < 64; ++s) {
            bool occ = (s == 0 || s == 10 || s == 15 || s == 20);
            uint8_t fl = uint8_t(((s % 3) == 0 ? SQF_ATK_OPP : 0) | ((s % 4) == 0 ? SQF_DEF_ME : 0) |
                                 (s == 10 ? SQF_UNDEF_ATK : 0) | (s == 15 ? SQF_PIN : 0) | (occ ? SQF_OCCUPIED : 0));
            uint8_t sb = (s == 10) ? 0u : ((s == 20) ? 2u : 1u);
            sq_tgts[s] = static_cast<uint8_t>(fl | (sb << SQF_SEE_SHIFT));
            sq_feat[s] = static_cast<uint8_t>((s % 5) | (((s + 1) % 5) << 3) | ((s == 15) ? 64 : 0) | ((s == 10) ? 128 : 0));
        }
        std::vector<const uint8_t*> sq_ptrs = {sq_tgts};
        std::vector<const uint8_t*> ft_ptrs = {sq_feat};
        std::vector<uint8_t> fdrop = {0};
        std::vector<uint8_t> is_ref = {1};
        std::vector<PairItem> g_pairs = {
            {tok::MOVE_REFUTE_V5 - 1, 212, 210, 0.125f},
            {tok::D2_TGT_V5 - 1, 212, 210, 0.125f},
        };
        std::vector<HaltItem> g_halts = {
            {tok::H1_TGT_V5 - 1, 0.0f, 0.1f},
            {tok::H2_TGT_V5 - 1, 1.0f, 0.1f},
        };
        const std::vector<uint16_t> empty_l;
        auto g_eval = [&](float sq_w, bool with_aux) -> float {
            gm.zero_grads();
            gm.refresh_ste(false);
            return forward_backward_batch_gpu(cublas, gm, gws, {gseq}, {0}, {tactical_boost}, {empty_l}, {2},
                                              tok::SEQ_LEN_V5, tok::OUT_START_V5, tok::OUT_END_V5, -1,
                                              tok::MOVE_REFUTE_V5, false, label_smooth, tok::BIDIR_PREFIX_V5,
                                              false, nullptr, false, &sq_ptrs, sq_w,
                                              with_aux ? &g_pairs : nullptr, &ft_ptrs, &fdrop, &is_ref,
                                              with_aux ? &g_halts : nullptr, tok::BOARD_OFF_V5,
                                              6.0f, 15.0f, 6.0f, 6.0f, nullptr);
        };
        float l_both = g_eval(0.5f, true);
        float l_base = g_eval(0.0f, false);
        bool g5_ok = (l_both > l_base);
        std::vector<std::tuple<std::string, DevParam*, std::array<size_t, 3>>> g5_checks = {
            {"sq_head_w", &gm.sq_head_w, {0 * 16 + 3, 2 * 16 + 7, 6 * 16 + 15}},
            {"sq_head_b", &gm.sq_head_b, {0, 2, 4}},
            {"halt_w", &gm.halt_w, {0, 7, 15}},
            {"halt_b", &gm.halt_b, {0, 0, 0}},
            {"atk_emb", &gm.atk_emb, {0, 2 * 16 + 5, 4 * 16 + 15}},
            {"undef_emb", &gm.undef_emb, {0, 16 + 3, 16 + 15}},
            {"pair_embed", &gm.embed, {size_t(212) * 16 + 3, size_t(210) * 16 + 5, size_t(211) * 16 + 7}},
            {"g5_pre.w_q", &gm.prelude[0].w_q.weight, {0, gm.prelude[0].w_q.weight.n / 2, gm.prelude[0].w_q.weight.n - 1}},
        };
        for (auto& [nm, p, idxs] : g5_checks) {
            g_eval(0.5f, true);
            std::vector<float> sg(p->n);
            CUDA_CHECK(cudaMemcpy(sg.data(), p->g, p->n * sizeof(float), cudaMemcpyDeviceToHost));
            DevParam* pp = p;
            float eps = (nm == "pair_embed") ? 2e-3f : ((nm == "atk_emb" || nm == "undef_emb") ? 5e-3f : 1e-2f);
            float max_rel = 0.0f; bool ok = true;
            for (size_t idx : idxs) {
                float orig = 0.0f;
                CUDA_CHECK(cudaMemcpy(&orig, pp->w + idx, sizeof(float), cudaMemcpyDeviceToHost));
                auto fd_at = [&](float e, float& lp_o, float& lm_o) {
                    float vp = orig + e, vm = orig - e;
                    CUDA_CHECK(cudaMemcpy(pp->w + idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
                    lp_o = g_eval(0.5f, true);
                    CUDA_CHECK(cudaMemcpy(pp->w + idx, &vm, sizeof(float), cudaMemcpyHostToDevice));
                    lm_o = g_eval(0.5f, true);
                    CUDA_CHECK(cudaMemcpy(pp->w + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
                    return (lp_o - lm_o) / (2.0f * e);
                };
                float lp = 0.0f, lm = 0.0f;
                float ana = sg[idx], num = fd_at(eps, lp, lm);
                float abs_err = std::fabs(ana - num), sc = std::max(std::fabs(ana), std::fabs(num));
                float rel = abs_err / std::max(1e-3f, sc);
                if (abs_err > 1e-4f + 5e-3f * sc) {
                    float lp2 = 0.0f, lm2 = 0.0f, num2 = fd_at(eps * 2.0f, lp2, lm2);
                    float num_r = (4.0f * num - num2) / 3.0f;
                    float aer = std::fabs(ana - num_r), scr = std::max(std::fabs(ana), std::fabs(num_r));
                    float rel_r = aer / std::max(1e-3f, scr);
                    std::cout << "    [richardson " << nm << "[" << idx << "] eps=" << eps << "] ana=" << ana
                              << " num=" << num << " num2=" << num2 << " rich=" << num_r << "\n";
                    rel = rel_r;
                    if (aer > 1e-4f + 5e-3f * scr) ok = false;
                }
                max_rel = std::max(max_rel, rel);
            }
            if (!ok) { g5_ok = false; all_ok = false; }
            worst_rel = std::max(worst_rel, max_rel);
            std::cout << "  cuda grad-check " << std::left << std::setw(18) << nm
                      << " max_rel_err=" << std::scientific << max_rel << " -> " << (ok ? "PASS" : "FAIL") << "\n";
        }
        if (!g5_ok) all_ok = false;
        gws.free_all(); gm.free_all();
    }
    // Verify 1-bit XNOR-Net per-row absmean STE kernel matches BitLinear::pack_from_fp32_1bit bit-for-bit.
    {
        auto& lp = model.core[1].w_q;
        std::vector<float> hw(lp.weight.n), he(lp.weight.n);
        CUDA_CHECK(cudaMemcpy(hw.data(), lp.weight.w, hw.size() * sizeof(float), cudaMemcpyDeviceToHost));
        lp.refresh_ste(true, false);
        CUDA_CHECK(cudaMemcpy(he.data(), lp.w_eff, he.size() * sizeof(float), cudaMemcpyDeviceToHost));
        BitLinear bl;
        bl.pack_from_fp32_1bit(hw.data(), lp.in_dim, lp.out_dim);
        size_t rb = static_cast<size_t>(bl.in_pad / 8);
        float max_1b_err = 0.0f;
        for (int32_t r = 0; r < lp.out_dim; ++r) {
            float rs = bl.row_scales[r];
            for (int32_t k = 0; k < lp.in_dim; ++k) {
                uint8_t bit = (bl.packed_1b[static_cast<size_t>(r) * rb + (k >> 3)] >> (k & 7)) & 1;
                float want = bit ? rs : -rs;
                max_1b_err = std::max(max_1b_err, std::fabs(want - he[static_cast<size_t>(r) * lp.in_dim + k]));
            }
        }
        bool ok1b = (max_1b_err < 1e-6f);
        if (!ok1b) all_ok = false;
        std::cout << "  cuda 1-bit STE vs pack max_err=" << std::scientific << max_1b_err
                  << " -> " << (ok1b ? "PASS" : "FAIL") << "\n";
    }
    // Verify RL Value Head (tanh MSE) & Soft Policy + Anchor KL kernel gradients on T4.
    {
        ModelConfig rc;
        rc.vocab_size = 224; rc.d_model = 16; rc.d_ff = 32; rc.n_heads = 2; rc.n_kv_heads = 1;
        rc.window_size = 128; rc.prelude_layers = 1; rc.core_layers = 2; rc.coda_layers = 1;
        rc.gqa_every = 2; rc.mtp_heads = 3; rc.max_loops = 2;
        DevModel rm; rm.init(rc, 37, true);
        DevScratch rws; rws.alloc(rc, 1, tok::SEQ_LEN_V5, tok::PHASE_SPLIT_V5, tok::R_PREFILL_V5, 2, false);
        uint16_t rseq[tok::SEQ_LEN_V5];
        for (int i = 0; i < tok::SEQ_LEN_V5; ++i) rseq[i] = static_cast<uint16_t>(i < 8 ? tok::MEM_BASE + i : (i < 72 ? 16 : (i == 72 ? 29 : 140)));
        rseq[95] = tok::SYM_D; rseq[96] = 210; rseq[97] = tok::SYM_R; rseq[98] = 211;
        rseq[99] = tok::SYM_C0; rseq[100] = tok::SYM_H; rseq[101] = tok::SYM_M; rseq[102] = 210; rseq[103] = tok::EOS;
        for (int i = 104; i < tok::SEQ_LEN_V5; ++i) rseq[i] = tok::PAD;
        const std::vector<uint16_t> r_legal = {210, 211, 212, 213};
        const std::vector<float> r_pi = {0.60f, 0.25f, 0.10f, 0.05f};
        const std::vector<float> r_ref = {0.40f, 0.30f, 0.20f, 0.10f};
        RlBatchExtra rex;
        rex.pi_legal_ptrs = {r_pi.data()};
        rex.ref_legal_ptrs = {r_ref.data()};
        rex.z_targets = {0.75f};
        rex.policy_wt = 1.0f;
        rex.kl_beta = 0.05f;
        rex.val_wt = 0.50f;
        std::vector<uint8_t> is_ref = {0};
        auto r_eval = [&]() -> float {
            rm.zero_grads();
            rm.refresh_ste(false);
            return forward_backward_batch_gpu(cublas, rm, rws, {rseq}, {0}, {1.0f}, {r_legal}, {2},
                                              tok::SEQ_LEN_V5, tok::OUT_START_V5, tok::OUT_END_V5, -1,
                                              tok::MOVE_DIRECT_V5, false, 0.0f, tok::BIDIR_PREFIX_V5,
                                              false, nullptr, false, nullptr, 0.0f, nullptr, nullptr, nullptr,
                                              &is_ref, nullptr, tok::BOARD_OFF_V5, 6.0f, 15.0f, 6.0f, 6.0f,
                                              nullptr, &rex);
        };
        std::vector<std::tuple<std::string, DevParam*, std::array<size_t, 3>>> rl_checks = {
            {"rl_val_w", &rm.val_w, {0, 7, 15}},
            {"rl_val_b", &rm.val_b, {0, 0, 0}},
            {"rl_pi_kl_emb", &rm.embed, {size_t(210) * 16 + 2, size_t(211) * 16 + 5, size_t(213) * 16 + 9}},
        };
        for (auto& [nm, p, idxs] : rl_checks) {
            r_eval();
            std::vector<float> sg(p->n);
            CUDA_CHECK(cudaMemcpy(sg.data(), p->g, p->n * sizeof(float), cudaMemcpyDeviceToHost));
            DevParam* pp = p;
            float eps = (nm == "rl_pi_kl_emb") ? 2e-3f : 1e-2f;
            float max_rel = 0.0f; bool ok = true;
            for (size_t idx : idxs) {
                float orig = 0.0f;
                CUDA_CHECK(cudaMemcpy(&orig, pp->w + idx, sizeof(float), cudaMemcpyDeviceToHost));
                auto fd_at = [&](float e) {
                    float vp = orig + e, vm = orig - e;
                    CUDA_CHECK(cudaMemcpy(pp->w + idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
                    float lp = r_eval();
                    CUDA_CHECK(cudaMemcpy(pp->w + idx, &vm, sizeof(float), cudaMemcpyHostToDevice));
                    float lm = r_eval();
                    CUDA_CHECK(cudaMemcpy(pp->w + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
                    return (lp - lm) / (2.0f * e);
                };
                float ana = sg[idx], num = fd_at(eps);
                float aer = std::fabs(ana - num), sc = std::max(std::fabs(ana), std::fabs(num));
                float rel = aer / std::max(1e-3f, sc);
                if (aer > 1e-4f + 5e-3f * sc) {
                    float num2 = fd_at(eps * 2.0f);
                    float nr = (4.0f * num - num2) / 3.0f;
                    aer = std::fabs(ana - nr); sc = std::max(std::fabs(ana), std::fabs(nr));
                    rel = aer / std::max(1e-3f, sc);
                    if (aer > 1e-4f + 5e-3f * sc) ok = false;
                }
                max_rel = std::max(max_rel, rel);
            }
            if (!ok) all_ok = false;
            worst_rel = std::max(worst_rel, max_rel);
            std::cout << "  cuda grad-check " << std::left << std::setw(18) << nm
                      << " max_rel_err=" << std::scientific << max_rel << " -> " << (ok ? "PASS" : "FAIL") << "\n";
        }
        rws.free_all(); rm.free_all();
    }
    ws.free_all(); model.free_all();
    std::cout << "Overall CUDA grad-check: " << (all_ok ? "PASS" : "FAIL") << " (worst_rel=" << worst_rel << std::fixed << ")\n";
    return all_ok ? 0 : 1;
}

// ============================================================================
// 6b. Batched GPU Self-Play RL Loop (0 PGN / 0 .bld, pure 1-bit BL19 + BLT6)
// ============================================================================
struct RlConfig {
    int32_t iters = 10;
    int32_t envs = 64;
    int32_t games_per_iter = 128;
    int32_t sims = 24;
    int32_t max_plies = 140;
    int32_t adjudicate_mat = 8;
    int32_t tau_plies = 10;
    int32_t updates_per_iter = 150;
    int32_t batch = 64;
    int32_t replay_cap = 100000;
    int32_t window_iters = 4;
    int32_t val_warmup_iters = 2;
    int32_t arena_games = 40;
    float promote_pct = -1.0f; // <0 => auto: 57.5% (<=40g), 56.7% (>=60g)
    float lr = 1e-4f, min_lr = 2e-5f, ema_decay = 0.995f;
    float kl_beta = 0.05f, val_wt = 0.50f, feat_drop_p = 0.40f;
    float sq_safety_weight = 0.20f, pair_rank_weight = 0.25f, halt_weight = 0.20f;
    float sq_posw_undef = 6.0f, sq_posw_pin = 15.0f, sq_see_w_lose = 6.0f, sq_see_w_win = 6.0f;
    bool use_fp16 = false;
    bool from_scratch = false;
    uint32_t seed = 42;
    std::string init_gen4_path, init_gen5_path, resume_path;
    std::string best_out = "best_chess_gen5_rl_v4.bl20";
    std::string best_ckpt_path = "best_master_gen5_rl_v4.bl15t";
    std::string ckpt_path = "chess_master_gen5_rl_v4.bl15t";
};

static int run_rl_loop(cublasHandle_t cublas, const RlConfig& rc) {
    DevModel model;
    int32_t start_iter = 0, total_steps = 0;
    float best_arena = 0.0f;
    bool loaded_ema = false;
    bool had_prior_best = false;
    if (!rc.resume_path.empty()) {
        if (!model.load_ckpt_rl(rc.resume_path, start_iter, total_steps, best_arena, loaded_ema)) {
            std::cerr << "Failed to resume RL ckpt: " << rc.resume_path << "\n"; return 1;
        }
        had_prior_best = true;
        std::cout << "RL resumed from " << rc.resume_path << " iter=" << start_iter << " step=" << total_steps << "\n";
    } else if (!rc.init_gen5_path.empty()) {
        if (!model.load_ckpt_rl(rc.init_gen5_path, start_iter, total_steps, best_arena, loaded_ema)) {
            std::cerr << "Failed to init RL from BLT5/BLT6: " << rc.init_gen5_path << "\n"; return 1;
        }
        start_iter = 0; total_steps = 0; had_prior_best = true;
        std::cout << "RL initialized from Gen-5 checkpoint: " << rc.init_gen5_path << "\n";
    } else if (!rc.from_scratch && !rc.init_gen4_path.empty()) {
        if (!model.init_from_gen4_blt4(rc.init_gen4_path, rc.seed)) {
            std::cerr << "Failed to run Gen-4 surgery for RL: " << rc.init_gen4_path << "\n"; return 1;
        }
        had_prior_best = true;
    } else {
        ModelConfig cfg;
        cfg.vocab_size = tok::VOCAB_SIZE; cfg.d_model = 512; cfg.d_ff = 1408;
        cfg.n_heads = 16; cfg.n_kv_heads = 2; cfg.window_size = 128;
        cfg.prelude_layers = 1; cfg.core_layers = 4; cfg.coda_layers = 1;
        cfg.gqa_every = 2; cfg.mtp_heads = 3; cfg.max_loops = 6;
        model.init(cfg, rc.seed, true);
        std::cout << "RL initialized from scratch (1-bit Zero, d=" << cfg.d_model << ", ff=" << cfg.d_ff << ")\n";
    }

    const int32_t D = model.cfg.d_model;
    const bool use_ema = (rc.ema_decay > 0.0f);
    const int32_t gpu_batch = std::max<int32_t>(1, rc.batch);
    DevScratch ws;
    ws.alloc(model.cfg, gpu_batch, tok::SEQ_LEN_V5, tok::PHASE_SPLIT_V5, tok::R_PREFILL_V5, 2, true);
    auto params = model.all_params();
    RingReplayBuffer replay(static_cast<size_t>(rc.replay_cap), static_cast<size_t>(rc.window_iters));
    std::mt19937 rng(rc.seed);
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);

    const float promote_thresh = (rc.promote_pct > 0.0f) ? rc.promote_pct : (rc.arena_games >= 60 ? 56.66f : 57.5f); // 56.66% => 34.0/60 (56.7%) promotes
    auto save_best_model = [&](const std::string& path) {
        const bool is_bl20 = (path.size() >= 5 && path.compare(path.size() - 5, 5, ".bl20") == 0);
        return is_bl20 ? model.save_bl20(path, use_ema) : model.save_bl19(path, use_ema);
    };

    // Keep champion resident on VRAM as a second DevModel to eliminate Arena weight swaps (~86 MB/call).
    DevModel best_model;
    best_model.init(model.cfg, rc.seed + 1, true);
    std::vector<std::vector<float>> best_snap = model.snapshot_weights_host(use_ema);
    std::vector<std::vector<float>> cand_snap;
    std::vector<float> h_buf, h_emb;
    std::vector<float> h_best_vw, h_best_vb, h_best_emb;
    std::vector<float> h_cand_vw, h_cand_vb, h_cand_emb;
    h_emb.resize(model.embed.n);
    auto sync_host_heads = [&](const DevModel& dm, std::vector<float>& vw, std::vector<float>& vb, std::vector<float>& em) {
        vw.resize(dm.val_w.n);
        vb.resize(dm.val_b.n);
        em.resize(dm.embed.n);
        CUDA_CHECK(cudaMemcpy(vw.data(), dm.val_w.w, vw.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(vb.data(), dm.val_b.w, vb.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(em.data(), dm.embed.w, em.size() * sizeof(float), cudaMemcpyDeviceToHost));
    };
    best_model.load_snapshot_to_dev_w(best_snap);
    best_model.refresh_ste(true, rc.use_fp16);
    sync_host_heads(best_model, h_best_vw, h_best_vb, h_best_emb);

    auto gpu_eval_active = [&](DevModel& dm,
                               const std::vector<float>& vw,
                               const std::vector<float>& vb,
                               const std::vector<float>& em,
                               const std::vector<const uint16_t*>& in95_ptrs,
                               const std::vector<const uint8_t*>& feat_ptrs,
                               const std::vector<std::vector<uint16_t>>& legal_lists,
                               std::vector<std::vector<float>>& out_logits,
                               std::vector<float>& out_vals) {
        size_t N = in95_ptrs.size();
        out_logits.resize(N);
        out_vals.assign(N, 0.0f);
        for (size_t base = 0; base < N; base += static_cast<size_t>(ws.B)) {
            int32_t bs = static_cast<int32_t>(std::min<size_t>(ws.B, N - base));
            // Pad tail batch to multiple of 8 so Phase A/B GEMMs stay Tensor Core aligned.
            int32_t bs_pad = (rc.use_fp16 && ws.B >= 8) ? std::min<int32_t>(ws.B, (bs + 7) & ~7) : bs;
            if (bs_pad < bs) bs_pad = bs;
            std::vector<uint16_t> seqs(static_cast<size_t>(bs) * tok::D1_TGT_V5);
            std::vector<const uint16_t*> ptrs(bs_pad);
            std::vector<const uint8_t*> fptrs(bs_pad);
            std::vector<int32_t> rths(bs_pad, 2);
            for (int32_t b = 0; b < bs; ++b) {
                uint16_t* dst = seqs.data() + static_cast<size_t>(b) * tok::D1_TGT_V5;
                std::memcpy(dst, in95_ptrs[base + b], tok::IN_LEN_V5 * sizeof(uint16_t));
                dst[tok::D1_POS_V5] = tok::SYM_D;
                ptrs[b] = dst;
                fptrs[b] = feat_ptrs[base + b];
            }
            for (int32_t b = bs; b < bs_pad; ++b) { ptrs[b] = ptrs[0]; fptrs[b] = fptrs[0]; }
            cpu_eval::forward_hidden_batch_gpu(cublas, dm, ws, ptrs.data(), fptrs.data(), rths.data(), bs_pad, tok::D1_TGT_V5, h_buf, rc.use_fp16, true);
            for (int32_t b = 0; b < bs; ++b) {
                const float* hr = h_buf.data() + static_cast<size_t>(b) * D;
                const auto& ll = legal_lists[base + b];
                auto& lg = out_logits[base + b];
                lg.resize(ll.size());
                for (size_t i = 0; i < ll.size(); ++i) {
                    lg[i] = cpu_eval::dot_f32(em.data() + static_cast<size_t>(ll[i]) * D, hr, D);
                }
                out_vals[base + b] = std::tanh(cpu_eval::dot_f32(vw.data(), hr, D) + vb[0]);
            }
        }
    };

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 0.01f, max_norm = 1.0f;

    // Warmup ONLY val_w/val_b (backbone + policy frozen) using qpos self-play before Arena i1.
    if (rc.val_warmup_iters > 0 && start_iter == 0) {
        std::vector<float> w_feats;
        std::vector<float> w_zs;
        for (int32_t wi = 1; wi <= rc.val_warmup_iters; ++wi) {
            auto t_w0 = std::chrono::steady_clock::now();
            replay.begin_iter(wi - rc.val_warmup_iters - 1);
            RlEvalBatchFn wu_eval = [&](const std::vector<const uint16_t*>& ip, const std::vector<const uint8_t*>& fp,
                                        const std::vector<std::vector<uint16_t>>& ll, std::vector<std::vector<float>>& ol,
                                        std::vector<float>& ov) { gpu_eval_active(best_model, h_best_vw, h_best_vb, h_best_emb, ip, fp, ll, ol, ov); };
            RlGameStats wgs;
            rl_run_batched_games(rc.games_per_iter, rc.envs, rc.sims, rc.max_plies, rc.adjudicate_mat,
                                 true, 0.1f, wu_eval, wu_eval, false, rng, &replay, &wgs, nullptr, rc.tau_plies,
                                 false, wi - rc.val_warmup_iters - 1);
            const auto& bk = replay.buckets.back();
            size_t n_old = w_zs.size();
            size_t n_add = bk.size();
            w_feats.resize((n_old + n_add) * D);
            w_zs.resize(n_old + n_add);
            for (size_t base = 0; base < n_add; base += static_cast<size_t>(ws.B)) {
                int32_t bs = static_cast<int32_t>(std::min<size_t>(ws.B, n_add - base));
                int32_t bs_pad = (rc.use_fp16 && ws.B >= 8) ? std::min<int32_t>(ws.B, (bs + 7) & ~7) : bs;
                if (bs_pad < bs) bs_pad = bs;
                std::vector<const uint16_t*> ptrs(bs_pad);
                std::vector<const uint8_t*> fptrs(bs_pad);
                std::vector<int32_t> rths(bs_pad, 2);
                for (int32_t b = 0; b < bs; ++b) { ptrs[b] = bk[base + b].tokens; fptrs[b] = bk[base + b].sq_feat; }
                for (int32_t b = bs; b < bs_pad; ++b) { ptrs[b] = ptrs[0]; fptrs[b] = fptrs[0]; }
                cpu_eval::forward_hidden_batch_gpu(cublas, best_model, ws, ptrs.data(), fptrs.data(), rths.data(), bs_pad, tok::D1_TGT_V5, h_buf, rc.use_fp16, true);
                for (int32_t b = 0; b < bs; ++b) {
                    std::memcpy(w_feats.data() + (n_old + base + b) * D, h_buf.data() + static_cast<size_t>(b) * D, D * sizeof(float));
                    w_zs[n_old + base + b] = bk[base + b].z_outcome;
                }
            }
            double w_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_w0).count();
            std::cout << "[VAL-WARMUP collect " << wi << "/" << rc.val_warmup_iters << "] games=" << wgs.games
                      << " | W/D/L=" << wgs.wins_w << "/" << wgs.draws << "/" << wgs.wins_b
                      << " | added=" << n_add << " total=" << w_zs.size() << " | t=" << std::fixed << std::setprecision(1) << w_sec << "s\n" << std::flush;
        }
        if (!w_zs.empty()) {
            auto eval_val_mse = [&](const std::vector<float>& vw, float vb) {
                double acc = 0.0;
                for (size_t i = 0; i < w_zs.size(); ++i) {
                    float v = std::tanh(cpu_eval::dot_f32(vw.data(), w_feats.data() + i * D, D) + vb);
                    double e = double(v) - double(w_zs[i]);
                    acc += e * e;
                }
                return acc / static_cast<double>(w_zs.size());
            };
            std::vector<float> vw = h_best_vw, mw(D, 0.0f), vow(D, 0.0f), gw(D, 0.0f);
            float vb = h_best_vb[0], mb = 0.0f, vob = 0.0f;
            double mse_before = eval_val_mse(vw, vb);
            const int32_t n_wsteps = 200, wb = std::min<int32_t>(128, static_cast<int32_t>(w_zs.size()));
            std::uniform_int_distribution<size_t> ud(0, w_zs.size() - 1);
            for (int32_t st = 1; st <= n_wsteps; ++st) {
                std::fill(gw.begin(), gw.end(), 0.0f);
                float gb = 0.0f;
                for (int32_t i = 0; i < wb; ++i) {
                    size_t idx = ud(rng);
                    const float* hr = w_feats.data() + idx * D;
                    float v = std::tanh(cpu_eval::dot_f32(vw.data(), hr, D) + vb);
                    float dz = (2.0f / static_cast<float>(wb)) * (v - w_zs[idx]) * (1.0f - v * v);
                    gb += dz;
                    for (int32_t d = 0; d < D; ++d) gw[d] += dz * hr[d];
                }
                float prog_w = float(st - 1) / float(std::max(1, n_wsteps - 1));
                float wlr = 3e-4f + 0.5f * (3e-3f - 3e-4f) * (1.0f + std::cos(3.14159265f * prog_w));
                float bc1 = 1.0f - std::pow(beta1, static_cast<float>(st));
                float bc2 = 1.0f - std::pow(beta2, static_cast<float>(st));
                for (int32_t d = 0; d < D; ++d) {
                    mw[d] = beta1 * mw[d] + (1.0f - beta1) * gw[d];
                    vow[d] = beta2 * vow[d] + (1.0f - beta2) * gw[d] * gw[d];
                    vw[d] = vw[d] * (1.0f - wlr * wd) - wlr * (mw[d] / bc1) / (std::sqrt(vow[d] / bc2) + eps);
                }
                mb = beta1 * mb + (1.0f - beta1) * gb;
                vob = beta2 * vob + (1.0f - beta2) * gb * gb;
                vb -= wlr * (mb / bc1) / (std::sqrt(vob / bc2) + eps);
            }
            double mse_after = eval_val_mse(vw, vb), vn = 0.0;
            for (float x : vw) vn += double(x) * double(x);
            // Sync warmed val_head identically into BOTH candidate model and champion best_model (i0).
            h_best_vw = vw; h_best_vb[0] = vb;
            model.val_w.h_w = vw; model.val_w.h_ema = vw;
            model.val_b.h_w[0] = vb; model.val_b.h_ema[0] = vb;
            model.val_w.h_m.assign(D, 0.0f); model.val_w.h_v.assign(D, 0.0f);
            model.val_b.h_m.assign(1, 0.0f); model.val_b.h_v.assign(1, 0.0f);
            model.val_w.push_to_dev(true); model.val_b.push_to_dev(true);
            CUDA_CHECK(cudaMemcpy(best_model.val_w.w, vw.data(), D * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(best_model.val_w.ema_w, vw.data(), D * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(best_model.val_b.w, &vb, sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(best_model.val_b.ema_w, &vb, sizeof(float), cudaMemcpyHostToDevice));
            best_snap = model.snapshot_weights_host(use_ema);
            model.save_bl20("chess_gen5_rl_v4_i0_warmup.bl20", use_ema);
            std::cout << "[VAL-WARMUP fit] val_loss step0=" << std::fixed << std::setprecision(4) << mse_before
                      << " -> step" << n_wsteps << "=" << mse_after << " | L2(val_w)=" << std::sqrt(vn)
                      << " val_b=" << vb << " | saved chess_gen5_rl_v4_i0_warmup.bl20 (EMA synced to Champion i0)\n" << std::flush;
        }
    }
    if (had_prior_best) save_best_model(rc.best_out);

    for (int32_t it = start_iter + 1; it <= start_iter + rc.iters; ++it) {
        auto t_it0 = std::chrono::steady_clock::now();
        replay.begin_iter(it);

        // 1. Self-play directly on resident best_model (zero host swap)
        RlEvalBatchFn sp_eval = [&](const std::vector<const uint16_t*>& ip, const std::vector<const uint8_t*>& fp,
                                    const std::vector<std::vector<uint16_t>>& ll, std::vector<std::vector<float>>& ol,
                                    std::vector<float>& ov) { gpu_eval_active(best_model, h_best_vw, h_best_vb, h_best_emb, ip, fp, ll, ol, ov); };
        RlGameStats gs;
        rl_run_batched_games(rc.games_per_iter, rc.envs, rc.sims, rc.max_plies, rc.adjudicate_mat,
                             true, 0.1f, sp_eval, sp_eval, false, rng, &replay, &gs, nullptr, rc.tau_plies, true, it);
        double sp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it0).count();

        // 2. K gradient updates from RingReplayBuffer
        auto t_tr0 = std::chrono::steady_clock::now();
        double kl_acc = 0.0, vloss_acc = 0.0;
        int32_t kl_cnt = 0;
        float prog = (rc.iters > 1) ? float(it - start_iter - 1) / float(rc.iters - 1) : 1.0f;
        float cur_lr = rc.min_lr + 0.5f * (rc.lr - rc.min_lr) * (1.0f + std::cos(3.14159265f * prog));

        if (replay.size() >= static_cast<size_t>(gpu_batch)) {
            for (int32_t u = 0; u < rc.updates_per_iter; ++u) {
                std::vector<RlSample> aug_s(gpu_batch);
                std::vector<const uint16_t*> tok_ptrs(gpu_batch);
                std::vector<const uint8_t*> sq_ptrs(gpu_batch), ft_ptrs(gpu_batch);
                std::vector<uint8_t> drops(gpu_batch, 0), fdrops(gpu_batch, 0), is_refs(gpu_batch, 0);
                std::vector<float> sws(gpu_batch, 1.0f);
                std::vector<int32_t> rths(gpu_batch, 2);
                std::vector<std::vector<uint16_t>> llegals(gpu_batch);
                std::vector<std::vector<float>> pi_dense(gpu_batch), ref_dense(gpu_batch);
                std::vector<PairItem> pairs;
                std::vector<HaltItem> halts;
                RlBatchExtra rex;
                rex.pi_legal_ptrs.resize(gpu_batch, nullptr);
                rex.z_targets.resize(gpu_batch, 0.0f);
                rex.policy_wt = 1.0f; rex.kl_beta = rc.kl_beta; rex.val_wt = rc.val_wt;

                for (int32_t b = 0; b < gpu_batch; ++b) {
                    const RlSample& raw = replay.sample(rng);
                    bool cs = (uf(rng) < 0.5f);
                    bool hf = (uf(rng) < 0.5f);
                    rl_augment_sample(raw, cs, hf, aug_s[b]);
                    tok_ptrs[b] = aug_s[b].tokens;
                    sq_ptrs[b] = aug_s[b].sq_safety;
                    ft_ptrs[b] = aug_s[b].sq_feat;
                    fdrops[b] = (uf(rng) < rc.feat_drop_p) ? 1 : 0;
                    is_refs[b] = aug_s[b].is_refute;
                    rex.z_targets[b] = aug_s[b].z_outcome;
                    llegals[b] = extract_legal_ids(aug_s[b].tokens, tok::BOARD_OFF_V5);
                    if (!llegals[b].empty()) {
                        pi_dense[b].assign(llegals[b].size(), 0.0f);
                        float ps = 0.0f;
                        for (int k = 0; k < aug_s[b].n_pi && k < MAX_RL_PI; ++k) {
                            for (size_t j = 0; j < llegals[b].size(); ++j) {
                                if (llegals[b][j] == aug_s[b].pi_ids[k]) {
                                    pi_dense[b][j] += aug_s[b].pi_probs[k];
                                    ps += aug_s[b].pi_probs[k];
                                    break;
                                }
                            }
                        }
                        if (ps > 0.0f) for (float& v : pi_dense[b]) v /= ps;
                        else for (float& v : pi_dense[b]) v = 1.0f / static_cast<float>(llegals[b].size());
                        rex.pi_legal_ptrs[b] = pi_dense[b].data();
                    }
                    if (rc.pair_rank_weight > 0.0f && aug_s[b].n_pairs > 0) {
                        int32_t np = std::min<int32_t>(aug_s[b].n_pairs, MAX_PAIRS_V4);
                        float pw = rc.pair_rank_weight / static_cast<float>(np);
                        int32_t mv_row = b * (tok::SEQ_LEN_V5 - 1) + (aug_s[b].is_refute ? tok::MOVE_REFUTE_V5 : tok::MOVE_DIRECT_V5) - 1;
                        for (int32_t k = 0; k < np; ++k) pairs.push_back({mv_row, aug_s[b].pair_good[k], aug_s[b].pair_bad[k], pw});
                    }
                    if (rc.halt_weight > 0.0f) {
                        int32_t base_row = b * (tok::SEQ_LEN_V5 - 1);
                        if (aug_s[b].is_refute) {
                            halts.push_back({base_row + tok::H1_TGT_V5 - 1, 0.0f, 0.5f * rc.halt_weight});
                            halts.push_back({base_row + tok::H2_TGT_V5 - 1, 1.0f, 0.5f * rc.halt_weight});
                        } else {
                            halts.push_back({base_row + tok::H1_TGT_V5 - 1, 1.0f, rc.halt_weight});
                        }
                    }
                }

                // Compute EMA anchor probs for KL regularization
                if (rc.kl_beta > 0.0f && use_ema) {
                    for (auto* p : params) std::swap(p->w, p->ema_w);
                    model.refresh_ste(true, rc.use_fp16);
                    CUDA_CHECK(cudaMemcpy(h_emb.data(), model.embed.w, h_emb.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    cpu_eval::forward_hidden_batch_gpu(cublas, model, ws, tok_ptrs.data(), ft_ptrs.data(), rths.data(), gpu_batch, tok::D1_TGT_V5, h_buf, rc.use_fp16, true);
                    rex.ref_legal_ptrs.resize(gpu_batch, nullptr);
                    for (int32_t b = 0; b < gpu_batch; ++b) if (!llegals[b].empty()) {
                        const float* hr = h_buf.data() + static_cast<size_t>(b) * D;
                        ref_dense[b].resize(llegals[b].size());
                        for (size_t j = 0; j < llegals[b].size(); ++j)
                            ref_dense[b][j] = cpu_eval::dot_f32(h_emb.data() + static_cast<size_t>(llegals[b][j]) * D, hr, D);
                        rl_softmax_inplace(ref_dense[b], 1.0f);
                        rex.ref_legal_ptrs[b] = ref_dense[b].data();
                    }
                    for (auto* p : params) std::swap(p->w, p->ema_w);
                }

                model.zero_grads();
                model.refresh_ste(true, rc.use_fp16);
                float lparts[6] = {};
                forward_backward_batch_gpu(cublas, model, ws, tok_ptrs, drops, sws, llegals, rths,
                                           tok::SEQ_LEN_V5, tok::OUT_START_V5, tok::OUT_END_V5, -1,
                                           tok::MOVE_REFUTE_V5, true, 0.0f, tok::BIDIR_PREFIX_V5,
                                           rc.use_fp16, nullptr, false, &sq_ptrs, rc.sq_safety_weight,
                                           &pairs, &ft_ptrs, &fdrops, &is_refs, &halts,
                                           tok::BOARD_OFF_V5, rc.sq_posw_undef, rc.sq_posw_pin,
                                           rc.sq_see_w_lose, rc.sq_see_w_win, lparts, &rex);
                kl_acc += lparts[4] / static_cast<double>(gpu_batch);
                vloss_acc += lparts[5] / static_cast<double>(gpu_batch);
                ++kl_cnt;

                ++total_steps;
                CUDA_CHECK(cudaMemsetAsync(ws.d_gnorm_sq, 0, sizeof(double), 0));
                for (auto* p : params) k_grad_sq_sum<<<std::min(128, grid_for(static_cast<int64_t>(p->n))), 256>>>(p->g, static_cast<int64_t>(p->n), ws.d_gnorm_sq);
                CUDA_CHECK(cudaMemcpyAsync(ws.h_gnorm_sq, ws.d_gnorm_sq, sizeof(double), cudaMemcpyDeviceToHost, 0));
                CUDA_CHECK(cudaStreamSynchronize(0));
                double inv_b = 1.0 / static_cast<double>(gpu_batch);
                double gnorm = std::sqrt(*ws.h_gnorm_sq * inv_b * inv_b);
                float gscale = static_cast<float>(inv_b);
                if (gnorm > max_norm) gscale *= static_cast<float>(max_norm / (gnorm + 1e-12));
                float bc1 = 1.0f - std::pow(beta1, static_cast<float>(total_steps));
                float bc2 = 1.0f - std::pow(beta2, static_cast<float>(total_steps));
                for (auto* p : params) {
                    k_adamw_ema<<<grid_for(static_cast<int64_t>(p->n)), 256>>>(
                        p->w, p->g, p->m, p->v, p->ema_w, static_cast<int64_t>(p->n),
                        cur_lr, beta1, beta2, eps, p->decay ? wd : 0.0f, bc1, bc2, gscale, rc.ema_decay, use_ema ? 1 : 0);
                }
            }
            model.pull_all(true, use_ema); // Sync both live h_w and h_ema back for next iter & BLT6 ckpt
        }
        double tr_sec = std::max(1e-3, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tr0).count());
        double steps_per_sec = static_cast<double>(kl_cnt) / tr_sec;

        // 3. Measure sq_see accuracy on recent replay positions
        cand_snap = model.snapshot_weights_host(use_ema);
        double sq_see_pct = 0.0;
        if (replay.size() > 0) {
            size_t n_ev = std::min<size_t>(256, replay.size());
            size_t see_ok = 0, see_occ = 0;
            model.load_snapshot_to_dev_w(cand_snap);
            model.refresh_ste(true, false);
            std::vector<float> sqw(model.sq_head_w.n), sqb(model.sq_head_b.n);
            CUDA_CHECK(cudaMemcpy(sqw.data(), model.sq_head_w.w, sqw.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sqb.data(), model.sq_head_b.w, sqb.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t base = 0; base < n_ev; base += static_cast<size_t>(ws.B)) {
                int32_t bs = static_cast<int32_t>(std::min<size_t>(ws.B, n_ev - base));
                std::vector<const uint16_t*> ptrs(bs);
                std::vector<const uint8_t*> fptrs(bs);
                std::vector<int32_t> rths(bs, 2);
                for (int32_t b = 0; b < bs; ++b) {
                    const RlSample& sp = replay.recent(base + b);
                    ptrs[b] = sp.tokens; fptrs[b] = sp.sq_feat;
                }
                cpu_eval::forward_hidden_batch_gpu(cublas, model, ws, ptrs.data(), fptrs.data(), rths.data(), bs, tok::IN_LEN_V5, h_buf);
                for (int32_t b = 0; b < bs; ++b) {
                    const RlSample& sp = replay.recent(base + b);
                    const float* hb = h_buf.data() + static_cast<size_t>(b) * tok::IN_LEN_V5 * D;
                    for (int32_t sq = 0; sq < 64; ++sq) if (sp.sq_safety[sq] & SQF_OCCUPIED) {
                        const float* hs = hb + static_cast<size_t>(tok::BOARD_OFF_V5 + sq) * D;
                        float z4 = cpu_eval::dot_f32(sqw.data() + 4 * D, hs, D) + sqb[4];
                        float z5 = cpu_eval::dot_f32(sqw.data() + 5 * D, hs, D) + sqb[5];
                        float z6 = cpu_eval::dot_f32(sqw.data() + 6 * D, hs, D) + sqb[6];
                        int32_t ps = (z5 >= z4 && z5 >= z6) ? 1 : ((z6 >= z4) ? 2 : 0);
                        int32_t ys = (sp.sq_safety[sq] >> SQF_SEE_SHIFT) & SQF_SEE_MASK;
                        ++see_occ; if (ps == ys) ++see_ok;
                    }
                }
            }
            sq_see_pct = see_occ ? (100.0 * see_ok / see_occ) : 0.0;
        }

        // 4. Symmetric ECO-30 Arena: dual resident VRAM models (model=cand vs best_model=champ, zero swaps!)
        auto t_ar0 = std::chrono::steady_clock::now();
        if (replay.size() == 0) model.load_snapshot_to_dev_w(cand_snap);
        model.refresh_ste(true, rc.use_fp16);
        sync_host_heads(model, h_cand_vw, h_cand_vb, h_cand_emb);
        auto arena_cand = [&](const std::vector<const uint16_t*>& ip, const std::vector<const uint8_t*>& fp,
                              const std::vector<std::vector<uint16_t>>& ll, std::vector<std::vector<float>>& ol, std::vector<float>& ov) {
            gpu_eval_active(model, h_cand_vw, h_cand_vb, h_cand_emb, ip, fp, ll, ol, ov);
        };
        auto arena_best = [&](const std::vector<const uint16_t*>& ip, const std::vector<const uint8_t*>& fp,
                              const std::vector<std::vector<uint16_t>>& ll, std::vector<std::vector<float>>& ol, std::vector<float>& ov) {
            gpu_eval_active(best_model, h_best_vw, h_best_vb, h_best_emb, ip, fp, ll, ol, ov);
        };
        RlArenaStats as;
        rl_run_batched_games(rc.arena_games, std::min(rc.envs, rc.arena_games), rc.sims, rc.max_plies, rc.adjudicate_mat,
                             false, 0.05f, arena_cand, arena_best, true, rng, nullptr, nullptr, &as, rc.tau_plies, true, it);
        double ar_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ar0).count();
        double ar_pct = as.score_pct();
        bool promoted = (ar_pct >= promote_thresh) || (!had_prior_best && it == 1);
        if (promoted) {
            best_snap = cand_snap;
            best_model.load_snapshot_to_dev_w(best_snap);
            best_model.refresh_ste(true, rc.use_fp16);
            sync_host_heads(best_model, h_best_vw, h_best_vb, h_best_emb);
            best_arena = static_cast<float>(ar_pct);
            had_prior_best = true;
            save_best_model(rc.best_out);
        }
        // Restore training weights before saving latest (and promoted champion) BLT6 master checkpoints.
        for (auto* p : params) CUDA_CHECK(cudaMemcpy(p->w, p->h_w.data(), p->n * sizeof(float), cudaMemcpyHostToDevice));
        if (promoted && !rc.best_ckpt_path.empty()) model.save_ckpt_rl(rc.best_ckpt_path, it, total_steps, best_arena, use_ema);
        if (!rc.ckpt_path.empty()) model.save_ckpt_rl(rc.ckpt_path, it, total_steps, best_arena, use_ema);

        double avg_plies = gs.games > 0 ? double(gs.total_plies) / gs.games : 0.0;
        double ref_rate = gs.total_samples > 0 ? 100.0 * gs.refute_samples / gs.total_samples : 0.0;
        double kl_avg = kl_cnt > 0 ? kl_acc / kl_cnt : 0.0;
        double vl_avg = kl_cnt > 0 ? vloss_acc / kl_cnt : 0.0;
        double it_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_it0).count();
        std::cout << "[RL iter " << it << "/" << (start_iter + rc.iters) << "]"
                  << " games=" << gs.games
                  << " | W/D/L=" << gs.wins_w << "/" << gs.draws << "/" << gs.wins_b
                  << " (M/A/R=" << gs.mates << "/" << gs.adj << "/" << gs.reps << ")"
                  << " | avg_plies=" << std::fixed << std::setprecision(1) << avg_plies
                  << " | self_refute_rate=" << ref_rate << "%"
                  << " | policy_kl=" << std::setprecision(4) << kl_avg
                  << " | val_loss=" << vl_avg
                  << " | sq_see=" << std::setprecision(2) << sq_see_pct << "%"
                  << " | arena_score=" << ar_pct << "%/" << std::setprecision(1) << promote_thresh << "% (" << as.cand_w << "/" << as.draws << "/" << as.cand_l << ")"
                  << " | steps/sec=" << std::setprecision(2) << steps_per_sec
                  << " | replay=" << replay.size() << "(" << replay.num_buckets() << "it)"
                  << " | t=" << std::setprecision(1) << it_sec << "s (sp=" << sp_sec << " tr=" << tr_sec << " ar=" << ar_sec << ")"
                  << " | promoted=" << (promoted ? "YES" : "NO") << "\n" << std::flush;
    }
    ws.free_all();
    best_model.free_all();
    model.free_all();
    return 0;
}

// ============================================================================
// 7. Main
// ============================================================================
int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "CUDA device: " << prop.name << " (sm_" << prop.major << prop.minor
              << ", VRAM=" << (prop.totalGlobalMem / (1024 * 1024)) << " MB)\n";

    cublasHandle_t cublas{};
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH));

    bool do_grad_check = false;
    bool do_rl = false;
    bool use_tac_cls_weight = false;
    float label_smooth = 0.0f, tactical_boost = 1.0f;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") do_grad_check = true;
        else if (a == "--rl") do_rl = true;
        else if (a == "--tac-cls-weight") use_tac_cls_weight = true;
        else if (a == "--no-tac-cls-weight") use_tac_cls_weight = false;
        else if (a == "--label-smooth" && i + 1 < argc) label_smooth = std::max(0.0f, std::min(0.5f, std::strtof(argv[++i], nullptr)));
        else if (a == "--tactical-boost" && i + 1 < argc) tactical_boost = std::max(0.1f, std::strtof(argv[++i], nullptr));
    }
    if (do_grad_check) {
        int rc = run_grad_check_cuda(cublas, label_smooth, tactical_boost, use_tac_cls_weight);
        cublasDestroy(cublas);
        return rc;
    }
    if (do_rl) {
        RlConfig rcfg;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--rl-iters" && i + 1 < argc) rcfg.iters = std::max(1, std::atoi(argv[++i]));
            else if (a == "--rl-envs" && i + 1 < argc) rcfg.envs = std::max(1, std::min(128, std::atoi(argv[++i])));
            else if (a == "--rl-games" && i + 1 < argc) rcfg.games_per_iter = std::max(2, std::atoi(argv[++i]));
            else if (a == "--rl-sims" && i + 1 < argc) rcfg.sims = std::max(1, std::atoi(argv[++i]));
            else if (a == "--rl-max-plies" && i + 1 < argc) rcfg.max_plies = std::max(16, std::atoi(argv[++i]));
            else if (a == "--rl-tau-plies" && i + 1 < argc) rcfg.tau_plies = std::max(0, std::atoi(argv[++i]));
            else if (a == "--rl-adjudicate" && i + 1 < argc) rcfg.adjudicate_mat = std::max(2, std::atoi(argv[++i]));
            else if (a == "--rl-updates" && i + 1 < argc) rcfg.updates_per_iter = std::max(1, std::atoi(argv[++i]));
            else if (a == "--rl-replay" && i + 1 < argc) rcfg.replay_cap = std::max(1000, std::atoi(argv[++i]));
            else if (a == "--rl-window-iters" && i + 1 < argc) rcfg.window_iters = std::max(1, std::atoi(argv[++i]));
            else if (a == "--val-warmup-iters" && i + 1 < argc) rcfg.val_warmup_iters = std::max(0, std::atoi(argv[++i]));
            else if (a == "--rl-arena" && i + 1 < argc) rcfg.arena_games = std::max(2, std::atoi(argv[++i]));
            else if (a == "--rl-promote-pct" && i + 1 < argc) rcfg.promote_pct = std::strtof(argv[++i], nullptr);
            else if (a == "--batch" && i + 1 < argc) rcfg.batch = std::max(1, std::atoi(argv[++i]));
            else if (a == "--lr" && i + 1 < argc) rcfg.lr = std::strtof(argv[++i], nullptr);
            else if (a == "--min-lr" && i + 1 < argc) rcfg.min_lr = std::strtof(argv[++i], nullptr);
            else if (a == "--ema" && i + 1 < argc) rcfg.ema_decay = std::max(0.0f, std::min(0.99999f, std::strtof(argv[++i], nullptr)));
            else if (a == "--kl-beta" && i + 1 < argc) rcfg.kl_beta = std::max(0.0f, std::strtof(argv[++i], nullptr));
            else if (a == "--val-weight" && i + 1 < argc) rcfg.val_wt = std::max(0.0f, std::strtof(argv[++i], nullptr));
            else if (a == "--feat-drop" && i + 1 < argc) rcfg.feat_drop_p = std::max(0.0f, std::min(1.0f, std::strtof(argv[++i], nullptr)));
            else if (a == "--sq-safety-weight" && i + 1 < argc) rcfg.sq_safety_weight = std::max(0.0f, std::strtof(argv[++i], nullptr));
            else if (a == "--pair-rank-weight" && i + 1 < argc) rcfg.pair_rank_weight = std::max(0.0f, std::strtof(argv[++i], nullptr));
            else if (a == "--halt-weight" && i + 1 < argc) rcfg.halt_weight = std::max(0.0f, std::strtof(argv[++i], nullptr));
            else if (a == "--init-gen4" && i + 1 < argc) rcfg.init_gen4_path = argv[++i];
            else if (a == "--init-gen5" && i + 1 < argc) rcfg.init_gen5_path = argv[++i];
            else if (a == "--resume" && i + 1 < argc) rcfg.resume_path = argv[++i];
            else if (a == "--from-scratch") rcfg.from_scratch = true;
            else if (a == "--best-out" && i + 1 < argc) rcfg.best_out = argv[++i];
            else if (a == "--best-ckpt" && i + 1 < argc) rcfg.best_ckpt_path = argv[++i];
            else if (a == "--ckpt" && i + 1 < argc) rcfg.ckpt_path = argv[++i];
            else if (a == "--fp16") rcfg.use_fp16 = true;
            else if (a == "--seed" && i + 1 < argc) rcfg.seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        }
        int rc = run_rl_loop(cublas, rcfg);
        cublasDestroy(cublas);
        return rc;
    }

    if (argc < 3) {
        std::cerr << "Usage: ./bitloop_train_cuda <train_v4.bld> <out.bl19> [--val val_v4.bld] [--init-gen4 blt4] [--resume ckpt.bl15t]\n"
                  << "                            [--best-out best.bl19] [--ckpt ckpt.bl15t] [--epochs E | --steps N]\n"
                  << "                            [--batch B] [--lr F] [--min-lr F] [--warmup W] [--ema D]\n"
                  << "                            [--feat-drop P] [--label-smooth S] [--tactical-boost T]\n"
                  << "                            [--sq-safety-weight W] [--pair-rank-weight W] [--halt-weight W]\n"
                  << "                            [--sq-posw-undef F] [--sq-posw-pin F] [--sq-see-w-lose F] [--sq-see-w-win F]\n"
                  << "                            [--aug-color-prob P] [--aug-hflip-prob P] [--no-aug]\n"
                  << "                            [--eval-every N] [--eval-samples M] [--ar-samples A] [--fp16] [--seed S]\n"
                  << "       ./bitloop_train_cuda --grad-check [--label-smooth S] [--tactical-boost T]\n";
        cublasDestroy(cublas);
        return 1;
    }

    std::string data_path = argv[1], out_path = argv[2], val_path, best_out, ckpt_path, resume_path, init_gen4_path;
    int32_t steps = 10000, epochs = -1, batch = 64, warmup = 300, eval_every = 1000, eval_samples = 400, ar_samples = 300;
    float lr = 3e-4f, min_lr_arg = 2e-5f, feat_drop_p = 0.40f, ema_decay = 0.997f;
    float sq_safety_weight = 0.20f, pair_rank_weight = 0.25f, halt_weight = 0.20f;
    float sq_posw_undef = 6.0f, sq_posw_pin = 15.0f, sq_see_w_lose = 6.0f, sq_see_w_win = 6.0f;
    float aug_color_prob = 0.50f, aug_hflip_prob = 0.50f;
    uint32_t seed = 123;
    bool use_fp16 = false;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--val" && i + 1 < argc) val_path = argv[++i];
        else if (a == "--best-out" && i + 1 < argc) best_out = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--resume" && i + 1 < argc) resume_path = argv[++i];
        else if (a == "--init-gen4" && i + 1 < argc) init_gen4_path = argv[++i];
        else if (a == "--steps" && i + 1 < argc) steps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--epochs" && i + 1 < argc) epochs = std::max(1, std::atoi(argv[++i]));
        else if (a == "--batch" && i + 1 < argc) batch = std::max(1, std::atoi(argv[++i]));
        else if (a == "--warmup" && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
        else if (a == "--eval-every" && i + 1 < argc) eval_every = std::max(1, std::atoi(argv[++i]));
        else if (a == "--eval-samples" && i + 1 < argc) eval_samples = std::max(1, std::atoi(argv[++i]));
        else if (a == "--ar-samples" && i + 1 < argc) ar_samples = std::max(0, std::atoi(argv[++i]));
        else if (a == "--lr" && i + 1 < argc) lr = std::strtof(argv[++i], nullptr);
        else if (a == "--min-lr" && i + 1 < argc) min_lr_arg = std::strtof(argv[++i], nullptr);
        else if (a == "--feat-drop" && i + 1 < argc) feat_drop_p = std::max(0.0f, std::min(1.0f, std::strtof(argv[++i], nullptr)));
        else if (a == "--ema" && i + 1 < argc) ema_decay = std::max(0.0f, std::min(0.99999f, std::strtof(argv[++i], nullptr)));
        else if (a == "--sq-safety-weight" && i + 1 < argc) sq_safety_weight = std::max(0.0f, std::strtof(argv[++i], nullptr));
        else if (a == "--pair-rank-weight" && i + 1 < argc) pair_rank_weight = std::max(0.0f, std::strtof(argv[++i], nullptr));
        else if (a == "--halt-weight" && i + 1 < argc) halt_weight = std::max(0.0f, std::strtof(argv[++i], nullptr));
        else if (a == "--sq-posw-undef" && i + 1 < argc) sq_posw_undef = std::max(0.1f, std::strtof(argv[++i], nullptr));
        else if (a == "--sq-posw-pin" && i + 1 < argc) sq_posw_pin = std::max(0.1f, std::strtof(argv[++i], nullptr));
        else if (a == "--sq-see-w-lose" && i + 1 < argc) sq_see_w_lose = std::max(0.1f, std::strtof(argv[++i], nullptr));
        else if (a == "--sq-see-w-win" && i + 1 < argc) sq_see_w_win = std::max(0.1f, std::strtof(argv[++i], nullptr));
        else if (a == "--aug-color-prob" && i + 1 < argc) aug_color_prob = std::max(0.0f, std::min(1.0f, std::strtof(argv[++i], nullptr)));
        else if (a == "--aug-hflip-prob" && i + 1 < argc) aug_hflip_prob = std::max(0.0f, std::min(1.0f, std::strtof(argv[++i], nullptr)));
        else if (a == "--no-aug") { aug_color_prob = 0.0f; aug_hflip_prob = 0.0f; }
        else if (a == "--fp16") use_fp16 = true;
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    }
    if (best_out.empty()) best_out = out_path;
    const bool use_ema = (ema_decay > 0.0f);

    std::vector<BldSampleV4> train_samples, val_samples;
    if (!load_bld_v4(data_path, train_samples) || train_samples.empty()) { std::cerr << "Failed to load BLD4: " << data_path << "\n"; return 1; }
    if (!val_path.empty() && !load_bld_v4(val_path, val_samples)) { std::cerr << "Failed to load BLD4 val: " << val_path << "\n"; return 1; }
    if (epochs > 0) steps = std::max<int32_t>(1, static_cast<int32_t>((train_samples.size() * epochs + batch - 1) / batch));

    DevModel model;
    int32_t start_step = 0;
    uint64_t cursor = 0;
    float best_val_loss = 1e30f;
    bool loaded_ema = false;
    if (!resume_path.empty()) {
        if (!model.load_ckpt(resume_path, start_step, cursor, best_val_loss, loaded_ema)) {
            std::cerr << "Failed to resume BLT5: " << resume_path << "\n"; return 1;
        }
        std::cout << "Resumed from " << resume_path << " at step=" << start_step << " cursor=" << cursor
                  << " best_val=" << best_val_loss << " ema=" << (use_ema ? (loaded_ema ? "restored" : "init_from_w") : "off") << "\n";
    } else if (!init_gen4_path.empty()) {
        if (!model.init_from_gen4_blt4(init_gen4_path, 42)) {
            std::cerr << "Failed to run Gen-4 BLT4 surgery: " << init_gen4_path << "\n"; return 1;
        }
    } else {
        ModelConfig cfg;
        cfg.vocab_size = tok::VOCAB_SIZE; cfg.d_model = 512; cfg.d_ff = 1408;
        cfg.n_heads = 16; cfg.n_kv_heads = 2; cfg.window_size = 128;
        cfg.prelude_layers = 1; cfg.core_layers = 4; cfg.coda_layers = 1;
        cfg.gqa_every = 2; cfg.mtp_heads = 3; cfg.min_loops = 1; cfg.max_loops = 6;
        model.init(cfg, 42, true);
    }

    auto params = model.all_params();
    size_t total_params = 0; for (auto* p : params) total_params += p->n;
    std::cout << "BitLoop-Chess Gen-5 (1-bit BL19 / BLD4 / Continuous Symbolic) CUDA Trainer (d=" << model.cfg.d_model
              << ", ff=" << model.cfg.d_ff << ", H=" << model.cfg.n_heads << "/" << model.cfg.n_kv_heads
              << ", hd=" << model.cfg.head_dim() << ", batch=" << batch << ", steps=" << steps
              << ", fp16=" << (use_fp16 ? "on" : "off")
              << ", warmup=" << warmup << ", ema=" << ema_decay << ", lr=" << lr << "->" << min_lr_arg
              << ", feat_drop=" << feat_drop_p << ", ls=" << label_smooth
              << ", sq_w=" << sq_safety_weight << ", pair_w=" << pair_rank_weight << ", halt_w=" << halt_weight
              << ", pw(u=" << sq_posw_undef << ",p=" << sq_posw_pin << ",see=[" << sq_see_w_lose << ",1," << sq_see_w_win << "])"
              << ", aug=" << aug_color_prob << "/" << aug_hflip_prob
              << ") | train=" << train_samples.size() << " val=" << val_samples.size()
              << " | params=" << total_params << " (train-only sq_head=" << (model.sq_head_w.n + model.sq_head_b.n) << ")\n" << std::flush;

    DevScratch ws;
    ws.alloc(model.cfg, batch, tok::SEQ_LEN_V5, tok::PHASE_SPLIT_V5, tok::R_PREFILL_V5, 2, use_fp16);

    std::vector<size_t> order(train_samples.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    if (cursor >= order.size()) cursor %= order.size();
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    double best_ar_m1 = -1.0;
    if (!resume_path.empty()) best_val_loss = 1e30f;

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 0.01f, max_norm = 1.0f;
    const int32_t end_step = start_step + steps;
    ThreadPool cpu_pool(std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency()))));
    (void)move_id_lut();

    struct BatchHost {
        std::vector<BldSampleV4> aug_samples;
        std::vector<const uint16_t*> tok_ptrs;
        std::vector<const uint8_t*> sq_ptrs, ft_ptrs;
        std::vector<uint8_t> fdrops, is_refs, drops;
        std::vector<PairItem> pairs;
        std::vector<HaltItem> halts;
        std::vector<float> sws;
        std::vector<int32_t> rths;
        std::vector<std::vector<uint16_t>> llegals;
        uint64_t cursor_after = 0;
    };
    const int32_t T_seq = tok::SEQ_LEN_V5 - 1;
    // Augmentation runs ONLY here on train_samples; val_samples are never augmented.
    auto prepare_batch = [&](BatchHost& bh) {
        bh.aug_samples.resize(batch);
        bh.tok_ptrs.resize(batch);
        bh.sq_ptrs.resize(batch);
        bh.ft_ptrs.resize(batch);
        bh.fdrops.resize(batch);
        bh.is_refs.resize(batch);
        bh.drops.assign(batch, 0);
        bh.pairs.clear();
        bh.halts.clear();
        bh.sws.assign(batch, 1.0f);
        bh.rths.assign(batch, 2);
        bh.llegals.resize(batch);
        for (int32_t b = 0; b < batch; ++b) {
            if (cursor >= order.size()) { std::shuffle(order.begin(), order.end(), rng); cursor = 0; }
            const auto& raw = train_samples[order[cursor++]];
            bool do_cs = (u01(rng) < aug_color_prob);
            bool do_hf = (u01(rng) < aug_hflip_prob);
            augment_bld_v4(raw, do_cs, do_hf, bh.aug_samples[b]);
            bh.tok_ptrs[b] = bh.aug_samples[b].tokens;
            bh.sq_ptrs[b] = bh.aug_samples[b].sq_safety;
            bh.ft_ptrs[b] = bh.aug_samples[b].sq_feat;
            bh.fdrops[b] = (u01(rng) < feat_drop_p) ? 1 : 0;
            bool is_ref = (bh.aug_samples[b].is_refute != 0);
            bh.is_refs[b] = is_ref ? 1 : 0;
            int32_t mv_row = (is_ref ? tok::MOVE_REFUTE_V5 : tok::MOVE_DIRECT_V5) - 1;
            int32_t dr_row = (is_ref ? tok::D2_TGT_V5 : tok::D1_TGT_V5) - 1;
            int32_t np = std::min<int32_t>(bh.aug_samples[b].n_pairs, MAX_PAIRS_V4);
            if (pair_rank_weight > 0.0f && np > 0) {
                float pw = 0.5f * pair_rank_weight / static_cast<float>(np);
                for (int32_t k = 0; k < np; ++k) {
                    uint16_t g_id = bh.aug_samples[b].pair_good[k];
                    uint16_t b_id = bh.aug_samples[b].pair_bad[k];
                    bh.pairs.push_back({b * T_seq + dr_row, g_id, b_id, pw});
                    bh.pairs.push_back({b * T_seq + mv_row, g_id, b_id, pw});
                }
            }
            if (halt_weight > 0.0f) {
                if (is_ref) {
                    bh.halts.push_back({b * T_seq + (tok::H1_TGT_V5 - 1), 0.0f, 0.5f * halt_weight});
                    bh.halts.push_back({b * T_seq + (tok::H2_TGT_V5 - 1), 1.0f, 0.5f * halt_weight});
                } else {
                    bh.halts.push_back({b * T_seq + (tok::H1_TGT_V5 - 1), 1.0f, halt_weight});
                }
            }
        }
        cpu_pool.run([&](int tid, int nt) {
            for (int32_t b = tid; b < batch; b += nt) bh.llegals[b] = extract_legal_ids(bh.tok_ptrs[b], tok::BOARD_OFF_V5);
        });
        bh.cursor_after = cursor;
    };

    BatchHost cur_b, next_b;
    prepare_batch(cur_b);
    std::thread prep_thr;
    auto wait_prep = [&]() { if (prep_thr.joinable()) prep_thr.join(); };

    StepProf prof;
    prof.init();
    auto t_start = std::chrono::steady_clock::now();
    for (int32_t s = start_step + 1; s <= end_step; ++s) {
        if (s < end_step) prep_thr = std::thread([&]() { prepare_batch(next_b); });
        prof.active = (s == start_step + 2);
        model.zero_grads();
        prof.start();
        model.refresh_ste(true, use_fp16);
        prof.stop(prof.ste);
        float lparts[6] = {};
        bool want_log = (s == start_step + 1 || s % 50 == 0 || s == end_step);
        float loss_sum = forward_backward_batch_gpu(cublas, model, ws, cur_b.tok_ptrs, cur_b.drops, cur_b.sws, cur_b.llegals, cur_b.rths,
                                                    tok::SEQ_LEN_V5, tok::OUT_START_V5, tok::OUT_END_V5, -1,
                                                    tok::MOVE_REFUTE_V5, true, label_smooth, tok::BIDIR_PREFIX_V5,
                                                    use_fp16, prof.active ? &prof : nullptr, false,
                                                    &cur_b.sq_ptrs, sq_safety_weight, &cur_b.pairs,
                                                    &cur_b.ft_ptrs, &cur_b.fdrops, &cur_b.is_refs, &cur_b.halts,
                                                    tok::BOARD_OFF_V5, sq_posw_undef, sq_posw_pin, sq_see_w_lose, sq_see_w_win,
                                                    want_log ? lparts : nullptr);
        float batch_loss = loss_sum / static_cast<float>(batch);
        uint64_t step_cursor = cur_b.cursor_after;

        prof.start();
        CUDA_CHECK(cudaMemsetAsync(ws.d_gnorm_sq, 0, sizeof(double), 0));
        for (auto* p : params) {
            int32_t gsz = std::min(128, grid_for(static_cast<int64_t>(p->n)));
            k_grad_sq_sum<<<gsz, 256>>>(p->g, static_cast<int64_t>(p->n), ws.d_gnorm_sq);
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.h_gnorm_sq, ws.d_gnorm_sq, sizeof(double), cudaMemcpyDeviceToHost, 0));
        CUDA_CHECK(cudaStreamSynchronize(0));
        double h_gsq = *ws.h_gnorm_sq;
        double inv_b = 1.0 / static_cast<double>(batch);
        double gnorm = std::sqrt(h_gsq * inv_b * inv_b);
        float gscale = static_cast<float>(inv_b);
        if (gnorm > max_norm) gscale *= static_cast<float>(max_norm / (gnorm + 1e-12));

        int32_t local_s = s - start_step;
        float cur_lr = lr;
        if (warmup > 0 && local_s <= warmup) {
            cur_lr = lr * (static_cast<float>(local_s) / static_cast<float>(warmup));
        } else {
            int32_t ds = std::max(1, steps - warmup);
            float prog = (ds > 1) ? float(local_s - warmup - 1) / float(ds - 1) : 1.0f;
            cur_lr = min_lr_arg + 0.5f * (lr - min_lr_arg) * (1.0f + std::cos(3.14159265f * prog));
        }
        float bc1 = 1.0f - std::pow(beta1, static_cast<float>(s));
        float bc2 = 1.0f - std::pow(beta2, static_cast<float>(s));
        for (auto* p : params) {
            k_adamw_ema<<<grid_for(static_cast<int64_t>(p->n)), 256>>>(
                p->w, p->g, p->m, p->v, p->ema_w, static_cast<int64_t>(p->n),
                cur_lr, beta1, beta2, eps, p->decay ? wd : 0.0f, bc1, bc2, gscale, ema_decay, use_ema ? 1 : 0);
        }
        prof.stop(prof.adam);
        if (prof.active) {
            std::cout << "  PROF(ms) step " << s << ": ste=" << std::fixed << std::setprecision(1) << prof.ste
                      << " gemm=" << prof.gemm << " gla_f=" << prof.gla_f << " gla_b=" << prof.gla_b
                      << " gqa_f=" << prof.gqa_f << " gqa_b=" << prof.gqa_b << " norm=" << prof.norm
                      << " ce=" << prof.ce << " adam=" << prof.adam << "\n" << std::flush;
        }

        if (s == start_step + 1 || s % 50 == 0 || s == end_step) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::cout << "  step " << std::setw(5) << s << "/" << end_step
                      << " | loss=" << std::fixed << std::setprecision(4) << batch_loss
                      << " (ce=" << (lparts[0] / batch) << " sq=" << (lparts[1] / batch)
                      << " pair=" << (lparts[2] / batch) << " halt=" << (lparts[3] / batch) << ")"
                      << " | gnorm=" << std::setprecision(3) << gnorm
                      << " | lr=" << std::scientific << std::setprecision(2) << cur_lr
                      << " | t=" << std::fixed << std::setprecision(1) << sec << "s\n" << std::flush;
        }

        if (!val_samples.empty() && (s % eval_every == 0 || s == end_step)) {
            auto t_ev0 = std::chrono::steady_clock::now();
            model.pull_all(false, use_ema);
            auto em = cpu_eval::run_eval_gpu(cublas, model, ws, use_ema, val_samples, static_cast<size_t>(eval_samples), static_cast<size_t>(ar_samples));
            double ev_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ev0).count();
            std::cout << "  [VAL step " << s << (use_ema ? " EMA" : "") << "] val_loss=" << std::fixed << std::setprecision(4) << em.val_loss
                      << " | d1_top1=" << std::setprecision(2) << em.ar_m1_top1 << "%"
                      << " | d1_top3=" << em.ar_m1_top3 << "%"
                      << " | C=" << em.ar_c_acc << "% halt=" << em.ar_halt_acc << "%"
                      << " | E600=" << em.ar_e600_m1 << "%(" << em.n_e600 << ")"
                      << " | E2500=" << em.ar_e2500_m1 << "%(" << em.n_e2500 << ")"
                      << " | sq(a=" << em.sq_atk_acc << "% d=" << em.sq_def_acc << "% seeO=" << em.sq_see_acc
                      << " s0R=" << em.sq_see0_rec << "% s2R=" << em.sq_see2_rec
                      << " uR/P=" << em.sq_undef_rec << "/" << em.sq_undef_prec
                      << " pR/P=" << em.sq_pin_rec << "/" << em.sq_pin_prec << ")"
                      << " | pair=" << em.pair_acc << "%/d=" << em.draft_pair_acc << "%"
                      << " | ev=" << std::setprecision(1) << ev_sec << "s";
            if (em.ar_m1_top1 > best_ar_m1 || (em.ar_m1_top1 == best_ar_m1 && em.val_loss < best_val_loss)) {
                best_ar_m1 = em.ar_m1_top1;
                best_val_loss = static_cast<float>(em.val_loss);
                model.save_bl19(best_out, use_ema);
                std::cout << "  *NEW BEST -> " << best_out << "*";
            }
            if (!ckpt_path.empty() && !model.save_ckpt(ckpt_path, s, step_cursor, best_val_loss, use_ema)) {
                std::cerr << "  [WARN] failed to save ckpt -> " << ckpt_path;
            }
            std::cout << "\n" << std::flush;
        }
        wait_prep();
        if (s < end_step) std::swap(cur_b, next_b);
    }

    model.pull_all(false, use_ema);
    if (!model.save_bl19(out_path, use_ema)) { std::cerr << "Failed to export: " << out_path << "\n"; return 1; }
    if (!ckpt_path.empty() && !model.save_ckpt(ckpt_path, end_step, cursor, best_val_loss, use_ema)) {
        std::cerr << "Failed to save ckpt: " << ckpt_path << "\n"; return 1;
    }
    prof.destroy();
    ws.free_all(); model.free_all();
    cublasDestroy(cublas);
    std::cout << "Saved final 1-bit BL19 checkpoint -> " << out_path;
    if (!ckpt_path.empty()) std::cout << " (master -> " << ckpt_path << ")";
    std::cout << "\n";
    return 0;
}
