#include "kernels_fitq.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ink {
namespace rocm_fitq {

namespace {

__device__ __forceinline__ uint32_t fitq_word_syav_u32(uint32_t x, uint32_t phase) {
    constexpr uint32_t K0 = 0x229C08B7u;
    constexpr uint32_t K1 = 0x1721C301u;
    constexpr uint32_t K2 = 0x1CBE79B1u;
    constexpr uint32_t K3 = 0xEF93FDEDu;
    uint32_t p = phase & 3u;
    uint32_t k = (p == 0u) ? K0 : ((p == 1u) ? K1 : ((p == 2u) ? K2 : K3));
    uint32_t r1 = x * k;
    return (r1 & 0x87878787u) * 0x11u + r1;
}

__device__ __forceinline__ uint32_t fitq_coarse_q2_u32(uint32_t x, uint32_t phase) {
    constexpr uint32_t K0_0 = 0xA4B0A0D3u;
    constexpr uint32_t K0_1 = 0x56A38BFBu;
    constexpr uint32_t K0_2 = 0x67BC822Du;
    constexpr uint32_t K0_3 = 0xED744423u;
    uint32_t p = phase & 3u;
    uint32_t k0 = (p == 0u) ? K0_0 : ((p == 1u) ? K0_1 : ((p == 2u) ? K0_2 : K0_3));
    uint32_t A = x * k0;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fitq_coarse_q3_u32(uint32_t x, uint32_t phase) {
    constexpr uint32_t K0_0 = 0xA4B0A0D3u;
    constexpr uint32_t K0_1 = 0x56A38BFBu;
    constexpr uint32_t K0_2 = 0x67BC822Du;
    constexpr uint32_t K0_3 = 0xED744423u;
    constexpr uint32_t K1_0 = 0xCA260199u;
    constexpr uint32_t K1_1 = 0xE0A3BAE7u;
    constexpr uint32_t K1_2 = 0x30541CA5u;
    constexpr uint32_t K1_3 = 0x6764AA37u;
    uint32_t p = phase & 3u;
    uint32_t k0 = (p == 0u) ? K0_0 : ((p == 1u) ? K0_1 : ((p == 2u) ? K0_2 : K0_3));
    uint32_t k1 = (p == 0u) ? K1_0 : ((p == 1u) ? K1_1 : ((p == 2u) ? K1_2 : K1_3));
    uint32_t A = x * k0;
    uint32_t B = x * k1;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t fitq_fine_word_u32(const uint32_t* wf, uint32_t t, uint32_t f_bits) {
    if (f_bits == 2u) {
        return (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
    }
    if (f_bits == 3u) {
        uint32_t g = t >> 3u;
        uint32_t s = t & 7u;
        uint32_t u0 = wf[3u * g + 0u];
        uint32_t u1 = wf[3u * g + 1u];
        uint32_t u2 = wf[3u * g + 2u];
        uint32_t r0 = u0 & 0x07070707u;
        uint32_t r1 = (u0 >> 3u) & 0x07070707u;
        uint32_t r2 = u1 & 0x07070707u;
        uint32_t r3 = (u1 >> 3u) & 0x07070707u;
        uint32_t r4 = u2 & 0x07070707u;
        uint32_t r5 = (u2 >> 3u) & 0x07070707u;
        uint32_t r6 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        uint32_t r7 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
        uint32_t lo = (s < 2u) ? ((s == 0u) ? r0 : r1) : ((s == 2u) ? r2 : r3);
        uint32_t hi = (s < 6u) ? ((s == 4u) ? r4 : r5) : ((s == 6u) ? r6 : r7);
        return (s < 4u) ? lo : hi;
    }
    uint32_t u = wf[t >> 1u];
    return (u >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
}

__device__ __forceinline__ uint32_t fitq_window_tile_u32(const uint32_t* w, uint32_t W_c, uint32_t ks, uint32_t L, uint32_t t) {
    uint32_t B = W_c << 5u;
    uint32_t e = (t + 1u) * ks;
    uint32_t start = (e >= L) ? (e - L) : (B + e - L);
    uint32_t wi0 = start >> 5u;
    uint32_t off = start & 31u;
    uint32_t wi1 = (wi0 + 1u < W_c) ? (wi0 + 1u) : 0u;
    uint32_t w0 = w[wi0];
    uint32_t w1 = w[wi1];
    uint32_t val = (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
    return (L == 32u) ? val : (val >> (32u - L));
}

__device__ __forceinline__ uint32_t fitq_decode_tile_step_u32(const uint32_t* tw, uint32_t code_id, uint32_t t) {
    if (code_id == 0u) {
        return fitq_word_syav_u32(fitq_window_tile_u32(tw, 16u, 8u, 32u, t), t);
    }
    if (code_id == 1u) {
        return fitq_word_syav_u32(fitq_window_tile_u32(tw, 20u, 10u, 32u, t), t);
    }
    if (code_id == 2u) {
        return fitq_word_syav_u32(fitq_window_tile_u32(tw, 24u, 12u, 32u, t), t);
    }
    if (code_id == 3u) {
        uint32_t cv = fitq_coarse_q2_u32(fitq_window_tile_u32(tw, 12u, 6u, 24u, t), t);
        uint32_t fv = fitq_fine_word_u32(tw + 12u, t, 2u);
        return cv + 4u * fv;
    }
    uint32_t cv = fitq_coarse_q3_u32(fitq_window_tile_u32(tw, 16u, 8u, 32u, t), t);
    if (code_id == 4u) {
        return cv + 4u * fitq_fine_word_u32(tw + 16u, t, 2u);
    }
    if (code_id == 5u) {
        return 4u * cv + 7u * fitq_fine_word_u32(tw + 16u, t, 3u);
    }
    return 4u * cv + 3u * fitq_fine_word_u32(tw + 16u, t, 4u);
}

__global__ void fitq_fwht_rot_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ sign_bits,
    float* __restrict__ y,
    uint32_t M,
    uint32_t D,
    uint32_t B,
    uint32_t is_inv) {
    __shared__ float sbuf[4096];
    uint32_t blk_idx = blockIdx.x;
    uint32_t m = blockIdx.y;
    uint32_t base = blk_idx * B;
    if (m >= M || base >= D) return;
    const float* xrow = x + static_cast<size_t>(m) * D + base;
    float* yrow = y + static_cast<size_t>(m) * D + base;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        float v = xrow[i];
        if (is_inv == 0u && sign_bits != nullptr) {
            uint32_t idx = base + i;
            if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
        }
        sbuf[i] = v;
    }
    __syncthreads();
    uint32_t half_b = B >> 1u;
    for (uint32_t h = 1u; h < B; h <<= 1u) {
        for (uint32_t pair = threadIdx.x; pair < half_b; pair += blockDim.x) {
            uint32_t grp = pair / h;
            uint32_t j = grp * (h << 1u) + (pair - grp * h);
            float a = sbuf[j];
            float b = sbuf[j + h];
            sbuf[j] = a + b;
            sbuf[j + h] = a - b;
        }
        __syncthreads();
    }
    float inv_sqrt = rsqrtf(static_cast<float>(B));
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        float v = sbuf[i] * inv_sqrt;
        if (is_inv != 0u && sign_bits != nullptr) {
            uint32_t idx = base + i;
            if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
        }
        yrow[i] = v;
    }
}

__global__ void fitq_packed_gemm_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    float* __restrict__ y_tilde,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t code_id,
    uint32_t W,
    float unit,
    float centre) {
    uint32_t ti = blockIdx.x;
    uint32_t m = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t nt_n = N >> 4u;
    uint32_t nt_k = K >> 4u;
    if (ti >= nt_n || m >= M || tid >= 64u) return;
    uint32_t lr = tid >> 2u;
    uint32_t lc = (tid & 3u) << 2u;
    const float* xm = x_rot + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    size_t tile_base = static_cast<size_t>(ti) * nt_k;
    for (uint32_t tj = 0u; tj < nt_k; ++tj) {
        const uint32_t* tw = streams + (tile_base + tj) * W;
        uint32_t r = fitq_decode_tile_step_u32(tw, code_id, tid);
        uint32_t xoff = (tj << 4u) + lc;
        acc = fmaf(static_cast<float>(r & 0xFFu) - centre, xm[xoff + 0u], acc);
        acc = fmaf(static_cast<float>((r >> 8u) & 0xFFu) - centre, xm[xoff + 1u], acc);
        acc = fmaf(static_cast<float>((r >> 16u) & 0xFFu) - centre, xm[xoff + 2u], acc);
        acc = fmaf(static_cast<float>((r >> 24u) & 0xFFu) - centre, xm[xoff + 3u], acc);
    }
    acc += __shfl_xor(acc, 1, 4);
    acc += __shfl_xor(acc, 2, 4);
    if ((tid & 3u) == 0u) {
        uint32_t row = (ti << 4u) + lr;
        __half hs = *reinterpret_cast<const __half*>(&s_row_f16[row]);
        y_tilde[static_cast<size_t>(m) * N + row] = acc * unit * __half2float(hs);
    }
}

__global__ void fitq_plain8_gemm_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row_f16,
    float* __restrict__ y_tilde,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    __shared__ float ssum[64];
    uint32_t row = blockIdx.x;
    uint32_t m = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (row >= N || m >= M) return;
    const float* xm = x_rot + static_cast<size_t>(m) * K;
    const uint8_t* wrow = u8 + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (uint32_t c = tid; c < K; c += blockDim.x) {
        acc = fmaf(static_cast<float>(static_cast<int>(wrow[c]) - 128), xm[c], acc);
    }
    ssum[tid] = acc;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        __syncthreads();
    }
    if (tid == 0u) {
        __half hs = *reinterpret_cast<const __half*>(&s_row_f16[row]);
        y_tilde[static_cast<size_t>(m) * N + row] = ssum[0] * __half2float(hs);
    }
}

}

void launch_fitq_fwht_rot_f32(
    const float* x,
    const uint32_t* sign_bits,
    float* y,
    uint32_t M,
    uint32_t D,
    uint32_t block,
    bool is_inv,
    hipStream_t stream) {
    if (M == 0u || D == 0u || block <= 1u) return;
    if (block > 4096u || (block & (block - 1u)) != 0u || (D % block) != 0u) {
        throw std::invalid_argument("FITQ GPU FWHT block must be a power of two <= 4096 dividing D");
    }
    dim3 grid(D / block, M, 1u);
    uint32_t threads = std::min<uint32_t>(block >> 1u, 256u);
    hipLaunchKernelGGL(
        fitq_fwht_rot_kernel, grid, dim3(threads), 0, stream,
        x, sign_bits, y, M, D, block, is_inv ? 1u : 0u);
}

void launch_fitq_packed_linear_f32(
    const float* x,
    const uint32_t* streams,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    float* y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t code_id,
    uint32_t W,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    hipStream_t stream) {
    if (M == 0u || N == 0u || K == 0u) return;
    const float* x_eff = x;
    if (rot_in > 1u) {
        launch_fitq_fwht_rot_f32(x, sign_in_bits, x_rot_scratch, M, K, rot_in, false, stream);
        x_eff = x_rot_scratch;
    }
    float* y_eff = (rot_out > 1u) ? y_tilde_scratch : y;
    dim3 grid(N >> 4u, M, 1u);
    hipLaunchKernelGGL(
        fitq_packed_gemm_kernel, grid, dim3(64u), 0, stream,
        x_eff, streams, s_row_f16, y_eff, M, N, K, code_id, W, unit, centre);
    if (rot_out > 1u) {
        launch_fitq_fwht_rot_f32(y_eff, sign_out_bits, y, M, N, rot_out, true, stream);
    }
}

void launch_fitq_plain8_linear_f32(
    const float* x,
    const uint8_t* u8,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    float* y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t rot_in,
    uint32_t rot_out,
    hipStream_t stream) {
    if (M == 0u || N == 0u || K == 0u) return;
    const float* x_eff = x;
    if (rot_in > 1u) {
        launch_fitq_fwht_rot_f32(x, sign_in_bits, x_rot_scratch, M, K, rot_in, false, stream);
        x_eff = x_rot_scratch;
    }
    float* y_eff = (rot_out > 1u) ? y_tilde_scratch : y;
    dim3 grid(N, M, 1u);
    hipLaunchKernelGGL(
        fitq_plain8_gemm_kernel, grid, dim3(64u), 0, stream,
        x_eff, u8, s_row_f16, y_eff, M, N, K);
    if (rot_out > 1u) {
        launch_fitq_fwht_rot_f32(y_eff, sign_out_bits, y, M, N, rot_out, true, stream);
    }
}

}
}
