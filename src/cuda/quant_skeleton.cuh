#pragma once
#include <cstdint>

#if defined(__CUDACC__) && !defined(WARPGRID_NO_CUDA)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

namespace ink {
namespace cuda_quant {

/** 32-lane warp-level Fast Walsh-Hadamard Transform using butterfly shuffles. */
__device__ __forceinline__ float fwht_warp_32(float v, uint32_t lane) {
    #pragma unroll
    for (uint32_t s = 1u; s < 32u; s <<= 1u) {
        float p = __shfl_xor_sync(0xFFFFFFFFu, v, s);
        v = ((lane & s) != 0u) ? (p - v) : (v + p);
    }
    return v;
}

/** Register-resident FWHT of size 32*R (R in {1,2,4,8}) across one 32-thread warp. */
template <uint32_t R>
__device__ __forceinline__ void fwht_reg_block(float (&v)[R], uint32_t lane) {
    #pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        v[r] = fwht_warp_32(v[r], lane);
    }
    #pragma unroll
    for (uint32_t h = 1u; h < R; h <<= 1u) {
        #pragma unroll
        for (uint32_t base = 0u; base < R; base += (h << 1u)) {
            #pragma unroll
            for (uint32_t k = 0u; k < h; ++k) {
                float a = v[base + k];
                float b = v[base + k + h];
                v[base + k] = a + b;
                v[base + k + h] = a - b;
            }
        }
    }
}

/** Shared-memory FWHT for arbitrary power-of-two block size B using warp shuffles for stages 1..16. */
__device__ __forceinline__ void fwht_block_smem(float* sbuf, uint32_t B) {
    uint32_t tid = threadIdx.x;
    uint32_t nthr = blockDim.x;
    uint32_t start_h = 1u;
    if (B >= 32u && (nthr & 31u) == 0u) {
        uint32_t lane = tid & 31u;
        for (uint32_t i = tid; i < B; i += nthr) {
            sbuf[i] = fwht_warp_32(sbuf[i], lane);
        }
        __syncthreads();
        start_h = 32u;
    }
    uint32_t half_b = B >> 1u;
    for (uint32_t h = start_h; h < B; h <<= 1u) {
        uint32_t mask = h - 1u;
        for (uint32_t pair = tid; pair < half_b; pair += nthr) {
            uint32_t lo = pair & mask;
            uint32_t j = ((pair - lo) << 1u) | lo;
            float a = sbuf[j];
            float b = sbuf[j + h];
            sbuf[j] = a + b;
            sbuf[j + h] = a - b;
        }
        __syncthreads();
    }
}

template <uint32_t R, bool InBf16, bool OutBf16, bool IsInv>
__global__ void fwht_rot_reg_kernel(
    const void* __restrict__ x_ptr,
    const uint32_t* __restrict__ sign_bits,
    void* __restrict__ y_ptr,
    uint32_t M,
    uint32_t D) {
    constexpr uint32_t B = R * 32u;
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t blk_idx = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    uint32_t m = blockIdx.y;
    uint32_t base = blk_idx * B;
    if (m >= M || base >= D) return;
    size_t row_off = static_cast<size_t>(m) * D + base;
    float v[R];
    #pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        uint32_t off = r * 32u + lane;
        float val = 0.0f;
        if constexpr (InBf16) {
            val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_ptr)[row_off + off]);
        } else {
            val = reinterpret_cast<const float*>(x_ptr)[row_off + off];
        }
        if constexpr (!IsInv) {
            if (sign_bits != nullptr) {
                uint32_t sw = __ldg(sign_bits + ((base >> 5u) + r));
                if (((sw >> lane) & 1u) != 0u) val = -val;
            }
        }
        v[r] = val;
    }
    fwht_reg_block<R>(v, lane);
    float inv_sqrt = rsqrtf(static_cast<float>(B));
    #pragma unroll
    for (uint32_t r = 0u; r < R; ++r) {
        uint32_t off = r * 32u + lane;
        float val = v[r] * inv_sqrt;
        if constexpr (IsInv) {
            if (sign_bits != nullptr) {
                uint32_t sw = __ldg(sign_bits + ((base >> 5u) + r));
                if (((sw >> lane) & 1u) != 0u) val = -val;
            }
        }
        if constexpr (OutBf16) {
            reinterpret_cast<__nv_bfloat16*>(y_ptr)[row_off + off] = __float2bfloat16(val);
        } else {
            reinterpret_cast<float*>(y_ptr)[row_off + off] = val;
        }
    }
}

template <bool InBf16, bool OutBf16, bool IsInv>
__global__ void fwht_rot_2048_kernel(
    const void* __restrict__ x_ptr,
    const uint32_t* __restrict__ sign_bits,
    void* __restrict__ y_ptr,
    uint32_t M,
    uint32_t D) {
    __shared__ float sbuf[16 * 132];
    uint32_t blk_idx = blockIdx.x;
    uint32_t m = blockIdx.y;
    uint32_t base = blk_idx * 2048u;
    if (m >= M || base >= D) return;
    size_t row_off = static_cast<size_t>(m) * D + base;
    uint32_t w = threadIdx.x >> 5u;
    uint32_t l = threadIdx.x & 31u;
    float v[4];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint32_t idx = w * 128u + r * 32u + l;
        float val = 0.0f;
        if constexpr (InBf16) {
            val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_ptr)[row_off + idx]);
        } else {
            val = reinterpret_cast<const float*>(x_ptr)[row_off + idx];
        }
        if constexpr (!IsInv) {
            if (sign_bits != nullptr) {
                uint32_t sw = __ldg(sign_bits + ((base >> 5u) + w * 4u + r));
                if (((sw >> l) & 1u) != 0u) val = -val;
            }
        }
        v[r] = val;
    }
    fwht_reg_block<4u>(v, l);
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        sbuf[w * 132u + r * 32u + l] = v[r];
    }
    __syncthreads();
    uint32_t half = l >> 4u;
    uint32_t sub = l & 15u;
    uint32_t col0 = w * 2u + half;
    constexpr float kInvSqrt2048 = 0.02209708691207961f;
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        uint32_t col = col0 + c * 32u;
        float val = sbuf[sub * 132u + col];
        #pragma unroll
        for (uint32_t s = 1u; s < 16u; s <<= 1u) {
            float p = __shfl_xor_sync(0xFFFFFFFFu, val, s);
            val = ((sub & s) != 0u) ? (p - val) : (val + p);
        }
        val *= kInvSqrt2048;
        uint32_t out_idx = sub * 128u + col;
        if constexpr (IsInv) {
            if (sign_bits != nullptr) {
                uint32_t gidx = base + out_idx;
                if (((__ldg(sign_bits + (gidx >> 5u)) >> (gidx & 31u)) & 1u) != 0u) val = -val;
            }
        }
        if constexpr (OutBf16) {
            reinterpret_cast<__nv_bfloat16*>(y_ptr)[row_off + out_idx] = __float2bfloat16(val);
        } else {
            reinterpret_cast<float*>(y_ptr)[row_off + out_idx] = val;
        }
    }
}

template <bool InBf16, bool OutBf16, bool IsInv>
__global__ void fwht_rot_8192_kernel(
    const void* __restrict__ x_ptr,
    const uint32_t* __restrict__ sign_bits,
    void* __restrict__ y_ptr,
    uint32_t M,
    uint32_t D) {
    __shared__ float sbuf[32 * 260];
    uint32_t blk_idx = blockIdx.x;
    uint32_t m = blockIdx.y;
    uint32_t base = blk_idx * 8192u;
    if (m >= M || base >= D) return;
    size_t row_off = static_cast<size_t>(m) * D + base;
    uint32_t w = threadIdx.x >> 5u;
    uint32_t l = threadIdx.x & 31u;
    float v[8];
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        uint32_t idx = w * 256u + r * 32u + l;
        float val = 0.0f;
        if constexpr (InBf16) {
            val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_ptr)[row_off + idx]);
        } else {
            val = reinterpret_cast<const float*>(x_ptr)[row_off + idx];
        }
        if constexpr (!IsInv) {
            if (sign_bits != nullptr) {
                uint32_t sw = __ldg(sign_bits + ((base >> 5u) + w * 8u + r));
                if (((sw >> l) & 1u) != 0u) val = -val;
            }
        }
        v[r] = val;
    }
    fwht_reg_block<8u>(v, l);
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
        sbuf[w * 260u + r * 32u + l] = v[r];
    }
    __syncthreads();
    constexpr float kInvSqrt8192 = 0.011048543456039805f;
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        uint32_t col = w + c * 32u;
        float val = fwht_warp_32(sbuf[l * 260u + col], l) * kInvSqrt8192;
        uint32_t out_idx = l * 256u + col;
        if constexpr (IsInv) {
            if (sign_bits != nullptr) {
                uint32_t gidx = base + out_idx;
                if (((__ldg(sign_bits + (gidx >> 5u)) >> (gidx & 31u)) & 1u) != 0u) val = -val;
            }
        }
        if constexpr (OutBf16) {
            reinterpret_cast<__nv_bfloat16*>(y_ptr)[row_off + out_idx] = __float2bfloat16(val);
        } else {
            reinterpret_cast<float*>(y_ptr)[row_off + out_idx] = val;
        }
    }
}

template <bool InBf16, bool OutBf16, bool IsInv>
__global__ void fwht_rot_smem_kernel(
    const void* __restrict__ x_ptr,
    const uint32_t* __restrict__ sign_bits,
    void* __restrict__ y_ptr,
    uint32_t M,
    uint32_t D,
    uint32_t B) {
    extern __shared__ float sbuf[];
    uint32_t blk_idx = blockIdx.x;
    uint32_t m = blockIdx.y;
    uint32_t base = blk_idx * B;
    if (m >= M || base >= D) return;
    size_t row_off = static_cast<size_t>(m) * D + base;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        float v = 0.0f;
        if constexpr (InBf16) {
            v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_ptr)[row_off + i]);
        } else {
            v = reinterpret_cast<const float*>(x_ptr)[row_off + i];
        }
        if constexpr (!IsInv) {
            if (sign_bits != nullptr) {
                uint32_t idx = base + i;
                if (((__ldg(sign_bits + (idx >> 5u)) >> (idx & 31u)) & 1u) != 0u) v = -v;
            }
        }
        sbuf[i] = v;
    }
    __syncthreads();
    fwht_block_smem(sbuf, B);
    float inv_sqrt = rsqrtf(static_cast<float>(B));
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        float v = sbuf[i] * inv_sqrt;
        if constexpr (IsInv) {
            if (sign_bits != nullptr) {
                uint32_t idx = base + i;
                if (((__ldg(sign_bits + (idx >> 5u)) >> (idx & 31u)) & 1u) != 0u) v = -v;
            }
        }
        if constexpr (OutBf16) {
            reinterpret_cast<__nv_bfloat16*>(y_ptr)[row_off + i] = __float2bfloat16(v);
        } else {
            reinterpret_cast<float*>(y_ptr)[row_off + i] = v;
        }
    }
}

template <bool InBf16, bool OutBf16>
__global__ void identity_sign_convert_kernel(
    const void* __restrict__ x_ptr,
    const uint32_t* __restrict__ sign_bits,
    void* __restrict__ y_ptr,
    uint32_t M,
    uint32_t D) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (m >= M || i >= D) return;
    size_t off = static_cast<size_t>(m) * D + i;
    float v = 0.0f;
    if constexpr (InBf16) {
        v = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x_ptr)[off]);
    } else {
        v = reinterpret_cast<const float*>(x_ptr)[off];
    }
    if (sign_bits != nullptr) {
        if (((__ldg(sign_bits + (i >> 5u)) >> (i & 31u)) & 1u) != 0u) v = -v;
    }
    if constexpr (OutBf16) {
        reinterpret_cast<__nv_bfloat16*>(y_ptr)[off] = __float2bfloat16(v);
    } else {
        reinterpret_cast<float*>(y_ptr)[off] = v;
    }
}

/** Dispatches register-only FWHT for B in {32,64,128,256}, coalesced identity for B==1, or smem FWHT. */
template <bool InBf16, bool OutBf16, bool IsInv>
inline void launch_fwht_rot(
    const void* x,
    const uint32_t* sign_bits,
    void* y,
    uint32_t M,
    uint32_t D,
    uint32_t B,
    cudaStream_t stream) {
    if (M == 0u || D == 0u) return;
    if (B <= 1u) {
        dim3 grid((D + 255u) / 256u, M, 1u);
        identity_sign_convert_kernel<InBf16, OutBf16><<<grid, 256u, 0, stream>>>(x, sign_bits, y, M, D);
        return;
    }
    if (B > 8192u || (B & (B - 1u)) != 0u || (D % B) != 0u) {
        throw std::invalid_argument("CUDA quant FWHT block must be a power of two <= 8192 dividing D");
    }
    const uint32_t n_blk = D / B;
    if (B == 32u) {
        uint32_t warps = std::min<uint32_t>(n_blk, 4u);
        dim3 grid((n_blk + warps - 1u) / warps, M, 1u);
        fwht_rot_reg_kernel<1u, InBf16, OutBf16, IsInv><<<grid, warps * 32u, 0, stream>>>(x, sign_bits, y, M, D);
        return;
    }
    if (B == 64u) {
        uint32_t warps = std::min<uint32_t>(n_blk, 4u);
        dim3 grid((n_blk + warps - 1u) / warps, M, 1u);
        fwht_rot_reg_kernel<2u, InBf16, OutBf16, IsInv><<<grid, warps * 32u, 0, stream>>>(x, sign_bits, y, M, D);
        return;
    }
    if (B == 128u) {
        uint32_t warps = std::min<uint32_t>(n_blk, 4u);
        dim3 grid((n_blk + warps - 1u) / warps, M, 1u);
        fwht_rot_reg_kernel<4u, InBf16, OutBf16, IsInv><<<grid, warps * 32u, 0, stream>>>(x, sign_bits, y, M, D);
        return;
    }
    if (B == 256u) {
        uint32_t warps = std::min<uint32_t>(n_blk, 4u);
        dim3 grid((n_blk + warps - 1u) / warps, M, 1u);
        fwht_rot_reg_kernel<8u, InBf16, OutBf16, IsInv><<<grid, warps * 32u, 0, stream>>>(x, sign_bits, y, M, D);
        return;
    }
    if (B == 2048u) {
        dim3 grid(n_blk, M, 1u);
        fwht_rot_2048_kernel<InBf16, OutBf16, IsInv><<<grid, 512u, 0, stream>>>(x, sign_bits, y, M, D);
        return;
    }
    if (B == 8192u) {
        dim3 grid(n_blk, M, 1u);
        fwht_rot_8192_kernel<InBf16, OutBf16, IsInv><<<grid, 1024u, 0, stream>>>(x, sign_bits, y, M, D);
        return;
    }
    dim3 grid(n_blk, M, 1u);
    uint32_t threads = (B >= 32u) ? std::min<uint32_t>(std::max<uint32_t>(B >> 1u, 32u), 256u)
                                  : std::max<uint32_t>(B >> 1u, 1u);
    fwht_rot_smem_kernel<InBf16, OutBf16, IsInv><<<grid, threads, static_cast<size_t>(B) * sizeof(float), stream>>>(
        x, sign_bits, y, M, D, B);
}

/** Accumulates one 16-row tile strip across K for M==1 using a Decoder policy. */
template <typename Decoder, uint32_t WARPS_K, bool DirectOut, bool OutBf16>
__global__ void quant_linear_tiled_gemv_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    void* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    float unit,
    float centre) {
    __shared__ float smem[WARPS_K][16];
    uint32_t ti = blockIdx.x;
    uint32_t nt_n = N >> 4u;
    uint32_t nt_k = K >> 4u;
    if (ti >= nt_n) return;
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t lr = lane >> 2u;
    uint32_t lc = (lane & 3u) << 2u;
    size_t tile_base = static_cast<size_t>(ti) * nt_k;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float x_sum = 0.0f;

    for (uint32_t tj = warp_id; tj < nt_k; tj += WARPS_K) {
        const uint32_t* tw = streams + (tile_base + tj) * Decoder::kWordsPerTile;
        typename Decoder::TileRegs tr;
        Decoder::load_tile(tr, tw, lane);
        float4 xv = *reinterpret_cast<const float4*>(x_rot + (tj << 4u) + lc);
        x_sum += (xv.x + xv.y + xv.z + xv.w);
        uint32_t r0 = Decoder::decode_step(tr, lane);
        uint32_t r1 = Decoder::decode_step(tr, lane + 32u);
        acc0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, acc0);
        acc0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, acc0);
        acc0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, acc0);
        acc0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, acc0);
        acc1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, acc1);
        acc1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, acc1);
        acc1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, acc1);
        acc1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, acc1);
    }

    acc0 = fmaf(-centre, x_sum, acc0);
    acc1 = fmaf(-centre, x_sum, acc1);

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1u);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2u);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1u);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2u);

    if ((lane & 3u) == 0u) {
        smem[warp_id][lr] = acc0;
        smem[warp_id][lr + 8u] = acc1;
    }
    __syncthreads();

    if (threadIdx.x < 16u) {
        uint32_t r = threadIdx.x;
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < WARPS_K; ++w) sum += smem[w][r];
        uint32_t row = (ti << 4u) + r;
        float val = sum * unit * __half2float(__ushort_as_half(__ldg(s_row_f16 + row)));
        if constexpr (DirectOut) {
            if (sign_out_bits != nullptr) {
                if (((__ldg(sign_out_bits + (row >> 5u)) >> (row & 31u)) & 1u) != 0u) val = -val;
            }
            if constexpr (OutBf16) {
                reinterpret_cast<__nv_bfloat16*>(y_out)[row] = __float2bfloat16(val);
            } else {
                reinterpret_cast<float*>(y_out)[row] = val;
            }
        } else {
            reinterpret_cast<float*>(y_out)[row] = val;
        }
    }
}

/** Multi-token tiled GEMM kernel reusing decoded weights across up to TM tokens. */
template <typename Decoder, uint32_t WARPS_K, uint32_t TM, bool DirectOut, bool OutBf16>
__global__ void quant_linear_tiled_gemm_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    void* __restrict__ y_out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float unit,
    float centre) {
    __shared__ float smem[WARPS_K][TM][16];
    uint32_t ti = blockIdx.x;
    uint32_t m0 = blockIdx.y * TM;
    uint32_t nt_n = N >> 4u;
    uint32_t nt_k = K >> 4u;
    if (ti >= nt_n || m0 >= M) return;
    uint32_t m_cnt = (m0 + TM <= M) ? TM : (M - m0);
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t lr = lane >> 2u;
    uint32_t lc = (lane & 3u) << 2u;
    size_t tile_base = static_cast<size_t>(ti) * nt_k;

    float acc0[TM];
    float acc1[TM];
    float x_sum[TM];
    #pragma unroll
    for (uint32_t tm = 0u; tm < TM; ++tm) {
        acc0[tm] = 0.0f;
        acc1[tm] = 0.0f;
        x_sum[tm] = 0.0f;
    }

    for (uint32_t tj = warp_id; tj < nt_k; tj += WARPS_K) {
        const uint32_t* tw = streams + (tile_base + tj) * Decoder::kWordsPerTile;
        typename Decoder::TileRegs tr;
        Decoder::load_tile(tr, tw, lane);
        uint32_t r0 = Decoder::decode_step(tr, lane);
        uint32_t r1 = Decoder::decode_step(tr, lane + 32u);
        float w00 = static_cast<float>(r0 & 0xFFu);
        float w01 = static_cast<float>((r0 >> 8u) & 0xFFu);
        float w02 = static_cast<float>((r0 >> 16u) & 0xFFu);
        float w03 = static_cast<float>((r0 >> 24u) & 0xFFu);
        float w10 = static_cast<float>(r1 & 0xFFu);
        float w11 = static_cast<float>((r1 >> 8u) & 0xFFu);
        float w12 = static_cast<float>((r1 >> 16u) & 0xFFu);
        float w13 = static_cast<float>((r1 >> 24u) & 0xFFu);
        uint32_t xoff = (tj << 4u) + lc;
        #pragma unroll
        for (uint32_t tm = 0u; tm < TM; ++tm) {
            if (tm < m_cnt) {
                float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(m0 + tm) * K + xoff);
                x_sum[tm] += (xv.x + xv.y + xv.z + xv.w);
                acc0[tm] = fmaf(w00, xv.x, acc0[tm]);
                acc0[tm] = fmaf(w01, xv.y, acc0[tm]);
                acc0[tm] = fmaf(w02, xv.z, acc0[tm]);
                acc0[tm] = fmaf(w03, xv.w, acc0[tm]);
                acc1[tm] = fmaf(w10, xv.x, acc1[tm]);
                acc1[tm] = fmaf(w11, xv.y, acc1[tm]);
                acc1[tm] = fmaf(w12, xv.z, acc1[tm]);
                acc1[tm] = fmaf(w13, xv.w, acc1[tm]);
            }
        }
    }

    #pragma unroll
    for (uint32_t tm = 0u; tm < TM; ++tm) {
        if (tm < m_cnt) {
            acc0[tm] = fmaf(-centre, x_sum[tm], acc0[tm]);
            acc1[tm] = fmaf(-centre, x_sum[tm], acc1[tm]);
            acc0[tm] += __shfl_xor_sync(0xFFFFFFFFu, acc0[tm], 1u);
            acc0[tm] += __shfl_xor_sync(0xFFFFFFFFu, acc0[tm], 2u);
            acc1[tm] += __shfl_xor_sync(0xFFFFFFFFu, acc1[tm], 1u);
            acc1[tm] += __shfl_xor_sync(0xFFFFFFFFu, acc1[tm], 2u);
            if ((lane & 3u) == 0u) {
                smem[warp_id][tm][lr] = acc0[tm];
                smem[warp_id][tm][lr + 8u] = acc1[tm];
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 16u * m_cnt) {
        uint32_t tm = threadIdx.x >> 4u;
        uint32_t r = threadIdx.x & 15u;
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < WARPS_K; ++w) sum += smem[w][tm][r];
        uint32_t row = (ti << 4u) + r;
        float val = sum * unit * __half2float(__ushort_as_half(__ldg(s_row_f16 + row)));
        size_t out_off = static_cast<size_t>(m0 + tm) * N + row;
        if constexpr (DirectOut) {
            if (sign_out_bits != nullptr) {
                if (((__ldg(sign_out_bits + (row >> 5u)) >> (row & 31u)) & 1u) != 0u) val = -val;
            }
            if constexpr (OutBf16) {
                reinterpret_cast<__nv_bfloat16*>(y_out)[out_off] = __float2bfloat16(val);
            } else {
                reinterpret_cast<float*>(y_out)[out_off] = val;
            }
        } else {
            reinterpret_cast<float*>(y_out)[out_off] = val;
        }
    }
}

/** Policy-based quantized linear projection for 16x16 tiled decoders. */
template <typename Decoder>
struct QuantLinear {
    static void launch_f32(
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
        float unit,
        float centre,
        uint32_t rot_in,
        uint32_t rot_out,
        cudaStream_t stream) {
        if (M == 0u || N == 0u || K == 0u) return;
        const float* x_eff = x;
        if (rot_in > 1u || sign_in_bits != nullptr) {
            launch_fwht_rot<false, false, false>(x, sign_in_bits, x_rot_scratch, M, K, std::max(1u, rot_in), stream);
            x_eff = x_rot_scratch;
        }
        const bool direct_out = (rot_out <= 1u);
        float* y_eff = direct_out ? y : y_tilde_scratch;
        const uint32_t nt_n = N >> 4u;
        const uint32_t nt_k = K >> 4u;
        if (M == 1u) {
            if (direct_out) {
                if (nt_n <= 48u && nt_k >= 64u) {
                    quant_linear_tiled_gemv_kernel<Decoder, 8u, true, false><<<nt_n, 256u, 0, stream>>>(
                        x_eff, streams, s_row_f16, sign_out_bits, y_eff, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemv_kernel<Decoder, 4u, true, false><<<nt_n, 128u, 0, stream>>>(
                        x_eff, streams, s_row_f16, sign_out_bits, y_eff, N, K, unit, centre);
                }
            } else {
                if (nt_n <= 48u && nt_k >= 64u) {
                    quant_linear_tiled_gemv_kernel<Decoder, 8u, false, false><<<nt_n, 256u, 0, stream>>>(
                        x_eff, streams, s_row_f16, nullptr, y_eff, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemv_kernel<Decoder, 4u, false, false><<<nt_n, 128u, 0, stream>>>(
                        x_eff, streams, s_row_f16, nullptr, y_eff, N, K, unit, centre);
                }
            }
        } else {
            dim3 grid(nt_n, (M + 3u) >> 2u, 1u);
            if (direct_out) {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, true, false><<<grid, 128u, 0, stream>>>(
                    x_eff, streams, s_row_f16, sign_out_bits, y_eff, M, N, K, unit, centre);
            } else {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, false, false><<<grid, 128u, 0, stream>>>(
                    x_eff, streams, s_row_f16, nullptr, y_eff, M, N, K, unit, centre);
            }
        }
        if (!direct_out) {
            launch_fwht_rot<false, false, true>(y_eff, sign_out_bits, y, M, N, rot_out, stream);
        }
    }

    static void launch_bf16(
        const __nv_bfloat16* x,
        const uint32_t* streams,
        const uint16_t* s_row_f16,
        const uint32_t* sign_in_bits,
        const uint32_t* sign_out_bits,
        float* x_rot_scratch,
        float* y_tilde_scratch,
        __nv_bfloat16* y_bf16,
        float* y_f32,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        float unit,
        float centre,
        uint32_t rot_in,
        uint32_t rot_out,
        cudaStream_t stream) {
        if (M == 0u || N == 0u || K == 0u) return;
        launch_fwht_rot<true, false, false>(x, sign_in_bits, x_rot_scratch, M, K, std::max(1u, rot_in), stream);
        const bool direct_out = (rot_out <= 1u);
        const bool out_bf16 = (y_f32 == nullptr);
        void* y_direct = out_bf16 ? static_cast<void*>(y_bf16) : static_cast<void*>(y_f32);
        const uint32_t nt_n = N >> 4u;
        const uint32_t nt_k = K >> 4u;
        if (M == 1u) {
            if (direct_out) {
                if (out_bf16) {
                    if (nt_n <= 48u && nt_k >= 64u) {
                        quant_linear_tiled_gemv_kernel<Decoder, 8u, true, true><<<nt_n, 256u, 0, stream>>>(
                            x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, N, K, unit, centre);
                    } else {
                        quant_linear_tiled_gemv_kernel<Decoder, 4u, true, true><<<nt_n, 128u, 0, stream>>>(
                            x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, N, K, unit, centre);
                    }
                } else {
                    quant_linear_tiled_gemv_kernel<Decoder, 4u, true, false><<<nt_n, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, N, K, unit, centre);
                }
            } else {
                if (nt_n <= 48u && nt_k >= 64u) {
                    quant_linear_tiled_gemv_kernel<Decoder, 8u, false, false><<<nt_n, 256u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, nullptr, y_tilde_scratch, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemv_kernel<Decoder, 4u, false, false><<<nt_n, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, nullptr, y_tilde_scratch, N, K, unit, centre);
                }
            }
        } else {
            dim3 grid(nt_n, (M + 3u) >> 2u, 1u);
            if (direct_out) {
                if (out_bf16) {
                    quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, true, true><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, M, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, true, false><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, M, N, K, unit, centre);
                }
            } else {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, false, false><<<grid, 128u, 0, stream>>>(
                    x_rot_scratch, streams, s_row_f16, nullptr, y_tilde_scratch, M, N, K, unit, centre);
            }
        }
        if (!direct_out) {
            if (out_bf16) {
                launch_fwht_rot<false, true, true>(y_tilde_scratch, sign_out_bits, y_bf16, M, N, rot_out, stream);
            } else {
                launch_fwht_rot<false, false, true>(y_tilde_scratch, sign_out_bits, y_f32, M, N, rot_out, stream);
            }
        }
    }
};

/** Warp-per-row vectorized uint2 GEMV kernel for K == 256 byte-quantized weights (100% warp util). */
template <typename RowDecoder, bool DirectOut, bool OutBf16>
__global__ void quant_linear_rowwise_k256_gemv_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    void* __restrict__ y_out,
    uint32_t N) {
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    if (row >= N) return;
    const uint8_t* wrow = u8 + static_cast<size_t>(row) * 256u;
    uint32_t c = lane * 8u;
    uint2 wv = __ldg(reinterpret_cast<const uint2*>(wrow + c));
    float4 x0 = *reinterpret_cast<const float4*>(x_rot + c);
    float4 x1 = *reinterpret_cast<const float4*>(x_rot + c + 4u);
    float acc = 0.0f;
    float x_sum = 0.0f;
    RowDecoder::accumulate_u8(wv, x0, x1, acc, x_sum);
    float v = RowDecoder::finalize_lane(acc, x_sum);
    #pragma unroll
    for (uint32_t s = 16u; s > 0u; s >>= 1u) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    }
    if (lane == 0u) {
        float out_v = v * __half2float(__ushort_as_half(__ldg(s_row_f16 + row)));
        if constexpr (DirectOut) {
            if (sign_out_bits != nullptr) {
                if (((__ldg(sign_out_bits + (row >> 5u)) >> (row & 31u)) & 1u) != 0u) out_v = -out_v;
            }
            if constexpr (OutBf16) {
                reinterpret_cast<__nv_bfloat16*>(y_out)[row] = __float2bfloat16(out_v);
            } else {
                reinterpret_cast<float*>(y_out)[row] = out_v;
            }
        } else {
            reinterpret_cast<float*>(y_out)[row] = out_v;
        }
    }
}

/** Multi-warp-per-row Split-K GEMV kernel for small-N, large-K byte-quantized weights (e.g. 256x8192). */
template <typename RowDecoder, uint32_t WARPS, bool DirectOut, bool OutBf16>
__global__ void quant_linear_rowwise_splitk_gemv_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    void* __restrict__ y_out,
    uint32_t N,
    uint32_t K) {
    __shared__ float smem[WARPS];
    uint32_t row = blockIdx.x;
    if (row >= N) return;
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    const uint8_t* wrow = u8 + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    float x_sum = 0.0f;
    uint32_t k_vec = K & ~15u;
    uint32_t stride = WARPS * 512u;
    for (uint32_t c = (warp_id * 32u + lane) * 16u; c < k_vec; c += stride) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + c));
        const float* xm = x_rot + c;
        float4 x0 = *reinterpret_cast<const float4*>(xm + 0u);
        float4 x1 = *reinterpret_cast<const float4*>(xm + 4u);
        float4 x2 = *reinterpret_cast<const float4*>(xm + 8u);
        float4 x3 = *reinterpret_cast<const float4*>(xm + 12u);
        RowDecoder::accumulate_u16(wv, x0, x1, x2, x3, acc, x_sum);
    }
    float v = RowDecoder::finalize_lane(acc, x_sum);
    #pragma unroll
    for (uint32_t s = 16u; s > 0u; s >>= 1u) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
    }
    if (lane == 0u) smem[warp_id] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < WARPS; ++w) sum += smem[w];
        float out_v = sum * __half2float(__ushort_as_half(__ldg(s_row_f16 + row)));
        if constexpr (DirectOut) {
            if (sign_out_bits != nullptr) {
                if (((__ldg(sign_out_bits + (row >> 5u)) >> (row & 31u)) & 1u) != 0u) out_v = -out_v;
            }
            if constexpr (OutBf16) {
                reinterpret_cast<__nv_bfloat16*>(y_out)[row] = __float2bfloat16(out_v);
            } else {
                reinterpret_cast<float*>(y_out)[row] = out_v;
            }
        } else {
            reinterpret_cast<float*>(y_out)[row] = out_v;
        }
    }
}

/** Warp-per-row vectorized uint4 GEMV kernel for row-wise byte-quantized weights (e.g. plain8). */
template <typename RowDecoder, uint32_t TM, bool DirectOut, bool OutBf16>
__global__ void quant_linear_rowwise_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    void* __restrict__ y_out,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    uint32_t m0 = blockIdx.y * TM;
    if (row >= N || m0 >= M) return;
    uint32_t m_cnt = (m0 + TM <= M) ? TM : (M - m0);
    const uint8_t* wrow = u8 + static_cast<size_t>(row) * K;

    float acc[TM];
    float x_sum[TM];
    #pragma unroll
    for (uint32_t tm = 0u; tm < TM; ++tm) {
        acc[tm] = 0.0f;
        x_sum[tm] = 0.0f;
    }

    uint32_t k_vec = K & ~15u;
    for (uint32_t c = lane * 16u; c < k_vec; c += 512u) {
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(wrow + c));
        #pragma unroll
        for (uint32_t tm = 0u; tm < TM; ++tm) {
            if (tm < m_cnt) {
                const float* xm = x_rot + static_cast<size_t>(m0 + tm) * K + c;
                float4 x0 = *reinterpret_cast<const float4*>(xm + 0u);
                float4 x1 = *reinterpret_cast<const float4*>(xm + 4u);
                float4 x2 = *reinterpret_cast<const float4*>(xm + 8u);
                float4 x3 = *reinterpret_cast<const float4*>(xm + 12u);
                RowDecoder::accumulate_u16(wv, x0, x1, x2, x3, acc[tm], x_sum[tm]);
            }
        }
    }
    for (uint32_t c = k_vec + lane; c < K; c += 32u) {
        float w = RowDecoder::decode_u8(__ldg(wrow + c));
        #pragma unroll
        for (uint32_t tm = 0u; tm < TM; ++tm) {
            if (tm < m_cnt) {
                float xv = x_rot[static_cast<size_t>(m0 + tm) * K + c];
                acc[tm] = fmaf(w, xv, acc[tm]);
            }
        }
    }

    float sr = __half2float(__ushort_as_half(__ldg(s_row_f16 + row)));
    bool flip = false;
    if constexpr (DirectOut) {
        if (sign_out_bits != nullptr) {
            flip = (((__ldg(sign_out_bits + (row >> 5u)) >> (row & 31u)) & 1u) != 0u);
        }
    }

    #pragma unroll
    for (uint32_t tm = 0u; tm < TM; ++tm) {
        if (tm < m_cnt) {
            float v = RowDecoder::finalize_lane(acc[tm], x_sum[tm]);
            #pragma unroll
            for (uint32_t s = 16u; s > 0u; s >>= 1u) {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, s);
            }
            if (lane == 0u) {
                float out_v = v * sr;
                size_t out_off = static_cast<size_t>(m0 + tm) * N + row;
                if constexpr (DirectOut) {
                    if (flip) out_v = -out_v;
                    if constexpr (OutBf16) {
                        reinterpret_cast<__nv_bfloat16*>(y_out)[out_off] = __float2bfloat16(out_v);
                    } else {
                        reinterpret_cast<float*>(y_out)[out_off] = out_v;
                    }
                } else {
                    reinterpret_cast<float*>(y_out)[out_off] = out_v;
                }
            }
        }
    }
}

/** Policy-based quantized linear projection for row-wise byte-quantized decoders. */
template <typename RowDecoder>
struct QuantLinearRowwise {
    static void launch_f32(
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
        cudaStream_t stream) {
        if (M == 0u || N == 0u || K == 0u) return;
        const float* x_eff = x;
        if (rot_in > 1u || sign_in_bits != nullptr) {
            launch_fwht_rot<false, false, false>(x, sign_in_bits, x_rot_scratch, M, K, std::max(1u, rot_in), stream);
            x_eff = x_rot_scratch;
        }
        const bool direct_out = (rot_out <= 1u);
        float* y_eff = direct_out ? y : y_tilde_scratch;
        if (M == 1u) {
            dim3 grid((N + 3u) >> 2u, 1u, 1u);
            if (direct_out) {
                quant_linear_rowwise_kernel<RowDecoder, 1u, true, false><<<grid, 128u, 0, stream>>>(
                    x_eff, u8, s_row_f16, sign_out_bits, y_eff, 1u, N, K);
            } else {
                quant_linear_rowwise_kernel<RowDecoder, 1u, false, false><<<grid, 128u, 0, stream>>>(
                    x_eff, u8, s_row_f16, nullptr, y_eff, 1u, N, K);
            }
        } else {
            dim3 grid((N + 3u) >> 2u, (M + 3u) >> 2u, 1u);
            if (direct_out) {
                quant_linear_rowwise_kernel<RowDecoder, 4u, true, false><<<grid, 128u, 0, stream>>>(
                    x_eff, u8, s_row_f16, sign_out_bits, y_eff, M, N, K);
            } else {
                quant_linear_rowwise_kernel<RowDecoder, 4u, false, false><<<grid, 128u, 0, stream>>>(
                    x_eff, u8, s_row_f16, nullptr, y_eff, M, N, K);
            }
        }
        if (!direct_out) {
            launch_fwht_rot<false, false, true>(y_eff, sign_out_bits, y, M, N, rot_out, stream);
        }
    }

    static void launch_bf16(
        const __nv_bfloat16* x,
        const uint8_t* u8,
        const uint16_t* s_row_f16,
        const uint32_t* sign_in_bits,
        const uint32_t* sign_out_bits,
        float* x_rot_scratch,
        float* y_tilde_scratch,
        __nv_bfloat16* y_bf16,
        float* y_f32,
        uint32_t M,
        uint32_t N,
        uint32_t K,
        uint32_t rot_in,
        uint32_t rot_out,
        cudaStream_t stream) {
        if (M == 0u || N == 0u || K == 0u) return;
        launch_fwht_rot<true, false, false>(x, sign_in_bits, x_rot_scratch, M, K, std::max(1u, rot_in), stream);
        const bool direct_out = (rot_out <= 1u);
        const bool out_bf16 = (y_f32 == nullptr);
        void* y_direct = out_bf16 ? static_cast<void*>(y_bf16) : static_cast<void*>(y_f32);
        if (M == 1u) {
            if (K == 256u) {
                dim3 grid((N + 3u) >> 2u, 1u, 1u);
                if (direct_out) {
                    if (out_bf16) {
                        quant_linear_rowwise_k256_gemv_kernel<RowDecoder, true, true><<<grid, 128u, 0, stream>>>(
                            x_rot_scratch, u8, s_row_f16, sign_out_bits, y_direct, N);
                    } else {
                        quant_linear_rowwise_k256_gemv_kernel<RowDecoder, true, false><<<grid, 128u, 0, stream>>>(
                            x_rot_scratch, u8, s_row_f16, sign_out_bits, y_direct, N);
                    }
                } else {
                    quant_linear_rowwise_k256_gemv_kernel<RowDecoder, false, false><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, u8, s_row_f16, nullptr, y_tilde_scratch, N);
                }
            } else if (N <= 512u && K >= 4096u && (K & 15u) == 0u) {
                if (direct_out) {
                    if (out_bf16) {
                        quant_linear_rowwise_splitk_gemv_kernel<RowDecoder, 4u, true, true><<<N, 128u, 0, stream>>>(
                            x_rot_scratch, u8, s_row_f16, sign_out_bits, y_direct, N, K);
                    } else {
                        quant_linear_rowwise_splitk_gemv_kernel<RowDecoder, 4u, true, false><<<N, 128u, 0, stream>>>(
                            x_rot_scratch, u8, s_row_f16, sign_out_bits, y_direct, N, K);
                    }
                } else {
                    quant_linear_rowwise_splitk_gemv_kernel<RowDecoder, 4u, false, false><<<N, 128u, 0, stream>>>(
                        x_rot_scratch, u8, s_row_f16, nullptr, y_tilde_scratch, N, K);
                }
            } else {
                dim3 grid((N + 3u) >> 2u, 1u, 1u);
                if (direct_out) {
                    if (out_bf16) {
                        quant_linear_rowwise_kernel<RowDecoder, 1u, true, true><<<grid, 128u, 0, stream>>>(
                            x_rot_scratch, u8, s_row_f16, sign_out_bits, y_direct, 1u, N, K);
                    } else {
                        quant_linear_rowwise_kernel<RowDecoder, 1u, true, false><<<grid, 128u, 0, stream>>>(
                            x_rot_scratch, u8, s_row_f16, sign_out_bits, y_direct, 1u, N, K);
                    }
                } else {
                    quant_linear_rowwise_kernel<RowDecoder, 1u, false, false><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, u8, s_row_f16, nullptr, y_tilde_scratch, 1u, N, K);
                }
            }
        } else {
            dim3 grid((N + 3u) >> 2u, (M + 3u) >> 2u, 1u);
            if (direct_out) {
                if (out_bf16) {
                    quant_linear_rowwise_kernel<RowDecoder, 4u, true, true><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, u8, s_row_f16, sign_out_bits, y_direct, M, N, K);
                } else {
                    quant_linear_rowwise_kernel<RowDecoder, 4u, true, false><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, u8, s_row_f16, sign_out_bits, y_direct, M, N, K);
                }
            } else {
                quant_linear_rowwise_kernel<RowDecoder, 4u, false, false><<<grid, 128u, 0, stream>>>(
                    x_rot_scratch, u8, s_row_f16, nullptr, y_tilde_scratch, M, N, K);
            }
        }
        if (!direct_out) {
            if (out_bf16) {
                launch_fwht_rot<false, true, true>(y_tilde_scratch, sign_out_bits, y_bf16, M, N, rot_out, stream);
            } else {
                launch_fwht_rot<false, false, true>(y_tilde_scratch, sign_out_bits, y_f32, M, N, rot_out, stream);
            }
        }
    }
};

/** Warp-tiled MoE projection kernel parameterized on a DecoderDispatcher policy. */
template <typename DecoderDispatcher, typename ExpertDesc, uint32_t WARPS_K, bool IsGateUp>
__global__ void quant_moe_proj_tiled_kernel(
    const float* __restrict__ x_rot,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ srow_f16,
    float* __restrict__ y_tilde,
    uint32_t slots,
    uint32_t K_top,
    uint32_t N,
    uint32_t K) {
    __shared__ float smem[WARPS_K][16];
    uint32_t ti = blockIdx.x;
    uint32_t slot = blockIdx.y;
    uint32_t nt_n = N >> 4u;
    uint32_t nt_k = K >> 4u;
    if (ti >= nt_n || slot >= slots) return;
    int32_t eid = topk_ids[slot];
    if (eid < 0) {
        if (threadIdx.x < 16u) {
            y_tilde[static_cast<size_t>(slot) * N + (ti << 4u) + threadIdx.x] = 0.0f;
        }
        return;
    }
    ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    uint32_t x_row = IsGateUp ? (slot / K_top) : slot;
    const float* xm = x_rot + static_cast<size_t>(x_row) * K;
    const uint32_t* base_st = streams + (IsGateUp ? d.gu_streams_off : d.dn_streams_off);
    const uint64_t srow_off = IsGateUp ? d.gu_srow_off : d.dn_srow_off;
    const uint32_t code_id = IsGateUp ? d.gu_code_id : d.dn_code_id;
    const float unit = IsGateUp ? d.gu_unit : d.dn_unit;
    const float centre = IsGateUp ? d.gu_centre : d.dn_centre;

    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t lr = lane >> 2u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    DecoderDispatcher::template dot_tile_strip<WARPS_K>(
        code_id, base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1);

    if ((lane & 3u) == 0u) {
        smem[warp_id][lr] = acc0;
        smem[warp_id][lr + 8u] = acc1;
    }
    __syncthreads();

    if (threadIdx.x < 16u) {
        uint32_t r = threadIdx.x;
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < WARPS_K; ++w) sum += smem[w][r];
        uint32_t row = (ti << 4u) + r;
        float sr = __half2float(__ushort_as_half(__ldg(srow_f16 + srow_off + row)));
        y_tilde[static_cast<size_t>(slot) * N + row] = sum * unit * sr;
    }
}

/** Fused MoE gate_up -> post-rot -> SwiGLU -> pre-rot kernel operating on chunk-aligned slices. */
template <typename DecoderDispatcher, typename ExpertDesc, uint32_t WARPS>
__global__ void quant_moe_fused_gu_swiglu_prerot_kernel(
    const float* __restrict__ x_rot,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ gu_streams,
    const uint16_t* __restrict__ gu_srow,
    const uint32_t* __restrict__ gu_osigns,
    const uint32_t* __restrict__ dn_isigns,
    float* __restrict__ act_rot,
    uint32_t slots,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t chunk,
    uint32_t gu_rot_out,
    uint32_t dn_rot_in) {
    extern __shared__ float smem[];
    float* s_gate = smem;
    float* s_up = smem + chunk;
    uint32_t chunk_idx = blockIdx.x;
    uint32_t slot = blockIdx.y;
    if (slot >= slots) return;
    uint32_t base = chunk_idx * chunk;
    if (base >= inter) return;
    int32_t eid = topk_ids[slot];
    float* dst = act_rot + static_cast<size_t>(slot) * inter + base;
    if (eid < 0) {
        for (uint32_t i = threadIdx.x; i < chunk; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    uint32_t tok = slot / K_top;
    const float* xm = x_rot + static_cast<size_t>(tok) * D;
    const uint32_t* base_st = gu_streams + d.gu_streams_off;
    uint32_t nt_k = D >> 4u;
    uint32_t n_tiles = chunk >> 4u;
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t lr = lane >> 2u;
    uint32_t ti_gate0 = base >> 4u;
    uint32_t ti_up0 = (inter + base) >> 4u;

    for (uint32_t t = warp_id; t < n_tiles * 2u; t += WARPS) {
        bool is_up = (t >= n_tiles);
        uint32_t local_t = is_up ? (t - n_tiles) : t;
        uint32_t ti = (is_up ? ti_up0 : ti_gate0) + local_t;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        DecoderDispatcher::template dot_tile_strip<1u>(
            d.gu_code_id, base_st, xm, ti, nt_k, 0u, lane, d.gu_centre, acc0, acc1);
        if ((lane & 3u) == 0u) {
            uint32_t r0 = (local_t << 4u) + lr;
            uint32_t r1 = r0 + 8u;
            uint32_t gr0 = (ti << 4u) + lr;
            uint32_t gr1 = gr0 + 8u;
            float s0 = __half2float(__ushort_as_half(__ldg(gu_srow + d.gu_srow_off + gr0)));
            float s1 = __half2float(__ushort_as_half(__ldg(gu_srow + d.gu_srow_off + gr1)));
            float* out_s = is_up ? s_up : s_gate;
            out_s[r0] = acc0 * d.gu_unit * s0;
            out_s[r1] = acc1 * d.gu_unit * s1;
        }
    }
    __syncthreads();

    if (gu_rot_out > 1u) {
        uint32_t sub_blks = chunk / gu_rot_out;
        float inv_sqrt = rsqrtf(static_cast<float>(gu_rot_out));
        for (uint32_t sb = 0u; sb < sub_blks; ++sb) {
            fwht_block_smem(s_gate + sb * gu_rot_out, gu_rot_out);
            fwht_block_smem(s_up + sb * gu_rot_out, gu_rot_out);
        }
        const uint32_t* os = (gu_osigns != nullptr) ? (gu_osigns + d.gu_osigns_off) : nullptr;
        for (uint32_t i = threadIdx.x; i < chunk; i += blockDim.x) {
            float gv = s_gate[i] * inv_sqrt;
            float uv = s_up[i] * inv_sqrt;
            if (os != nullptr) {
                uint32_t gi = base + i;
                uint32_t ui = inter + base + i;
                if (((__ldg(os + (gi >> 5u)) >> (gi & 31u)) & 1u) != 0u) gv = -gv;
                if (((__ldg(os + (ui >> 5u)) >> (ui & 31u)) & 1u) != 0u) uv = -uv;
            }
            s_gate[i] = gv;
            s_up[i] = uv;
        }
        __syncthreads();
    }

    const uint32_t* is = (dn_isigns != nullptr) ? (dn_isigns + d.dn_isigns_off) : nullptr;
    for (uint32_t i = threadIdx.x; i < chunk; i += blockDim.x) {
        float g = s_gate[i];
        float u = s_up[i];
        float a = (g / (1.0f + expf(-g))) * u;
        if (dn_rot_in > 1u && is != nullptr) {
            uint32_t idx = base + i;
            if (((__ldg(is + (idx >> 5u)) >> (idx & 31u)) & 1u) != 0u) a = -a;
        }
        s_gate[i] = a;
    }
    __syncthreads();

    if (dn_rot_in > 1u) {
        uint32_t sub_blks = chunk / dn_rot_in;
        float inv_sqrt = rsqrtf(static_cast<float>(dn_rot_in));
        for (uint32_t sb = 0u; sb < sub_blks; ++sb) {
            fwht_block_smem(s_gate + sb * dn_rot_in, dn_rot_in);
        }
        for (uint32_t i = threadIdx.x; i < chunk; i += blockDim.x) dst[i] = s_gate[i] * inv_sqrt;
    } else {
        for (uint32_t i = threadIdx.x; i < chunk; i += blockDim.x) dst[i] = s_gate[i];
    }
}

/** Fused MoE mid kernel: inv-FWHT(gu_rot_out) -> SwiGLU -> pre-FWHT(dn_rot_in) using warp-shuffle FWHT. */
template <typename ExpertDesc>
__global__ void quant_moe_mid_kernel(
    const float* __restrict__ gu_tilde,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ gu_osigns,
    const uint32_t* __restrict__ dn_isigns,
    float* __restrict__ act_rot,
    uint32_t slots,
    uint32_t inter,
    uint32_t gu_rot_out,
    uint32_t dn_rot_in) {
    extern __shared__ float sbuf[];
    uint32_t slot = blockIdx.x;
    if (slot >= slots) return;
    uint32_t inter2 = inter * 2u;
    int32_t eid = topk_ids[slot];
    float* dst = act_rot + static_cast<size_t>(slot) * inter;
    if (eid < 0) {
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    const float* src = gu_tilde + static_cast<size_t>(slot) * inter2;
    for (uint32_t i = threadIdx.x; i < inter2; i += blockDim.x) sbuf[i] = src[i];
    __syncthreads();

    if (gu_rot_out > 1u) {
        uint32_t n_blk = inter2 / gu_rot_out;
        float inv_sqrt = rsqrtf(static_cast<float>(gu_rot_out));
        for (uint32_t b = 0u; b < n_blk; ++b) {
            fwht_block_smem(sbuf + b * gu_rot_out, gu_rot_out);
        }
        const uint32_t* os = (gu_osigns != nullptr) ? (gu_osigns + d.gu_osigns_off) : nullptr;
        for (uint32_t i = threadIdx.x; i < inter2; i += blockDim.x) {
            float v = sbuf[i] * inv_sqrt;
            if (os != nullptr && (((__ldg(os + (i >> 5u)) >> (i & 31u)) & 1u) != 0u)) v = -v;
            sbuf[i] = v;
        }
        __syncthreads();
    }

    const uint32_t* is = (dn_isigns != nullptr) ? (dn_isigns + d.dn_isigns_off) : nullptr;
    for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) {
        float g = sbuf[i];
        float u = sbuf[inter + i];
        float a = (g / (1.0f + expf(-g))) * u;
        if (dn_rot_in > 1u && is != nullptr && (((__ldg(is + (i >> 5u)) >> (i & 31u)) & 1u) != 0u)) a = -a;
        sbuf[i] = a;
    }
    __syncthreads();

    if (dn_rot_in > 1u) {
        uint32_t n_blk = inter / dn_rot_in;
        float inv_sqrt = rsqrtf(static_cast<float>(dn_rot_in));
        for (uint32_t b = 0u; b < n_blk; ++b) {
            fwht_block_smem(sbuf + b * dn_rot_in, dn_rot_in);
        }
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i] * inv_sqrt;
    } else {
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i];
    }
}

/** Register-only post-rot + weighted top-K reduction for dn_rot_out in {32,64,128,256}. */
template <typename ExpertDesc, uint32_t R>
__global__ void quant_moe_reduce_reg_bf16_kernel(
    const float* __restrict__ dn_tilde,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ dn_osigns,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D) {
    constexpr uint32_t B = R * 32u;
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t blk_idx = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    uint32_t tok = blockIdx.y;
    uint32_t base = blk_idx * B;
    if (tok >= T || base >= D) return;

    float acc[R];
    #pragma unroll
    for (uint32_t r = 0u; r < R; ++r) acc[r] = 0.0f;
    float inv_sqrt = rsqrtf(static_cast<float>(B));

    for (uint32_t k = 0u; k < K_top; ++k) {
        uint32_t slot = tok * K_top + k;
        int32_t eid = topk_ids[slot];
        if (eid < 0) continue;
        float wt = topk_w[slot] * inv_sqrt;
        ExpertDesc d = descs[static_cast<uint32_t>(eid)];
        const float* src = dn_tilde + static_cast<size_t>(slot) * D + base;
        float v[R];
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) v[r] = src[r * 32u + lane];
        fwht_reg_block<R>(v, lane);
        const uint32_t* os = (dn_osigns != nullptr) ? (dn_osigns + d.dn_osigns_off) : nullptr;
        #pragma unroll
        for (uint32_t r = 0u; r < R; ++r) {
            float val = v[r];
            if (os != nullptr) {
                uint32_t sw = __ldg(os + ((base >> 5u) + r));
                if (((sw >> lane) & 1u) != 0u) val = -val;
            }
            acc[r] = fmaf(wt, val, acc[r]);
        }
    }

    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(tok) * D + base;
    #pragma unroll
    for (uint32_t r = 0u; r < R; ++r) dst[r * 32u + lane] = __float2bfloat16(acc[r]);
}

/** Shared-memory post-rot + weighted top-K reduction for B == 1 or B >= 512. */
template <typename ExpertDesc>
__global__ void quant_moe_reduce_smem_bf16_kernel(
    const float* __restrict__ dn_tilde,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ dn_osigns,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t B) {
    extern __shared__ float smem[];
    uint32_t blk_idx = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t base = blk_idx * B;
    if (tok >= T || base >= D) return;
    if (B <= 1u) {
        uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= D) return;
        float sum = 0.0f;
        for (uint32_t k = 0u; k < K_top; ++k) {
            uint32_t slot = tok * K_top + k;
            int32_t eid = topk_ids[slot];
            if (eid < 0) continue;
            sum = fmaf(topk_w[slot], dn_tilde[static_cast<size_t>(slot) * D + i], sum);
        }
        out_bf16[static_cast<size_t>(tok) * D + i] = __float2bfloat16(sum);
        return;
    }
    float* sbuf = smem;
    float* acc = smem + B;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) acc[i] = 0.0f;
    __syncthreads();
    float inv_sqrt = rsqrtf(static_cast<float>(B));
    for (uint32_t k = 0u; k < K_top; ++k) {
        uint32_t slot = tok * K_top + k;
        int32_t eid = topk_ids[slot];
        if (eid < 0) continue;
        float wt = topk_w[slot] * inv_sqrt;
        ExpertDesc d = descs[static_cast<uint32_t>(eid)];
        const float* src = dn_tilde + static_cast<size_t>(slot) * D + base;
        for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) sbuf[i] = src[i];
        __syncthreads();
        fwht_block_smem(sbuf, B);
        const uint32_t* os = (dn_osigns != nullptr) ? (dn_osigns + d.dn_osigns_off) : nullptr;
        for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
            float v = sbuf[i];
            if (os != nullptr) {
                uint32_t gidx = base + i;
                if (((__ldg(os + (gidx >> 5u)) >> (gidx & 31u)) & 1u) != 0u) v = -v;
            }
            acc[i] = fmaf(wt, v, acc[i]);
        }
        __syncthreads();
    }
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(tok) * D + base;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) dst[i] = __float2bfloat16(acc[i]);
}

/** Fused MoE down -> post-rot -> weighted top-K reduce kernel with zero dn_tilde global traffic. */
template <typename DecoderDispatcher, typename ExpertDesc, uint32_t WARPS>
__global__ void quant_moe_fused_down_reduce_bf16_kernel(
    const float* __restrict__ act_rot,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ dn_streams,
    const uint16_t* __restrict__ dn_srow,
    const uint32_t* __restrict__ dn_osigns,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t B) {
    extern __shared__ float smem[];
    float* s_tile = smem;
    float* s_acc = smem + B;
    uint32_t blk_idx = blockIdx.x;
    uint32_t tok = blockIdx.y;
    uint32_t base = blk_idx * B;
    if (tok >= T || base >= D) return;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) s_acc[i] = 0.0f;
    __syncthreads();

    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t lr = lane >> 2u;
    uint32_t nt_k = inter >> 4u;
    uint32_t n_tiles = B >> 4u;
    uint32_t ti0 = base >> 4u;
    float inv_sqrt = (B > 1u) ? rsqrtf(static_cast<float>(B)) : 1.0f;

    for (uint32_t k = 0u; k < K_top; ++k) {
        uint32_t slot = tok * K_top + k;
        int32_t eid = topk_ids[slot];
        if (eid < 0) continue;
        float wt = topk_w[slot] * inv_sqrt;
        ExpertDesc d = descs[static_cast<uint32_t>(eid)];
        const float* xm = act_rot + static_cast<size_t>(slot) * inter;
        const uint32_t* base_st = dn_streams + d.dn_streams_off;
        for (uint32_t t = warp_id; t < n_tiles; t += WARPS) {
            uint32_t ti = ti0 + t;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            DecoderDispatcher::template dot_tile_strip<1u>(
                d.dn_code_id, base_st, xm, ti, nt_k, 0u, lane, d.dn_centre, acc0, acc1);
            if ((lane & 3u) == 0u) {
                uint32_t r0 = (t << 4u) + lr;
                uint32_t r1 = r0 + 8u;
                uint32_t gr0 = (ti << 4u) + lr;
                uint32_t gr1 = gr0 + 8u;
                float s0 = __half2float(__ushort_as_half(__ldg(dn_srow + d.dn_srow_off + gr0)));
                float s1 = __half2float(__ushort_as_half(__ldg(dn_srow + d.dn_srow_off + gr1)));
                s_tile[r0] = acc0 * d.dn_unit * s0;
                s_tile[r1] = acc1 * d.dn_unit * s1;
            }
        }
        __syncthreads();
        if (B > 1u) {
            fwht_block_smem(s_tile, B);
        }
        const uint32_t* os = (dn_osigns != nullptr) ? (dn_osigns + d.dn_osigns_off) : nullptr;
        for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
            float v = s_tile[i];
            if (B > 1u && os != nullptr) {
                uint32_t gidx = base + i;
                if (((__ldg(os + (gidx >> 5u)) >> (gidx & 31u)) & 1u) != 0u) v = -v;
            }
            s_acc[i] = fmaf(wt, v, s_acc[i]);
        }
        __syncthreads();
    }

    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(tok) * D + base;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) dst[i] = __float2bfloat16(s_acc[i]);
}

/** Policy-based fused quantized MoE layer launcher. */
template <typename DecoderDispatcher, typename ExpertDesc>
struct QuantMoE {
    static void launch_bf16(
        const __nv_bfloat16* x_bf16,
        const int32_t* topk_ids,
        const float* topk_w,
        const ExpertDesc* descs,
        const uint32_t* gu_streams,
        const uint16_t* gu_srow_f16,
        const uint32_t* gu_osigns,
        const uint32_t* gu_isigns,
        const uint32_t* dn_streams,
        const uint16_t* dn_srow_f16,
        const uint32_t* dn_osigns,
        const uint32_t* dn_isigns,
        float* x_rot_scratch,
        float* gu_tilde_scratch,
        float* act_rot_scratch,
        float* dn_tilde_scratch,
        __nv_bfloat16* out_bf16,
        uint32_t T,
        uint32_t K_top,
        uint32_t D,
        uint32_t inter,
        uint32_t gu_rot_in,
        uint32_t gu_rot_out,
        uint32_t dn_rot_in,
        uint32_t dn_rot_out,
        cudaStream_t stream) {
        if (T == 0u || K_top == 0u) return;
        const uint32_t slots = T * K_top;
        const uint32_t inter2 = inter * 2u;

        launch_fwht_rot<true, false, false>(
            x_bf16, gu_isigns, x_rot_scratch, T, D, std::max(1u, gu_rot_in), stream);

        const uint32_t chunk = std::max<uint32_t>(16u, std::max(gu_rot_out, dn_rot_in));
        const bool can_fuse_gu = (chunk <= 256u) && ((inter % chunk) == 0u) &&
                                 ((chunk & 15u) == 0u) &&
                                 (slots * (inter / chunk) >= 32u);
        if (can_fuse_gu) {
            dim3 grid(inter / chunk, slots, 1u);
            quant_moe_fused_gu_swiglu_prerot_kernel<DecoderDispatcher, ExpertDesc, 8u>
                <<<grid, 256u, static_cast<size_t>(chunk * 2u) * sizeof(float), stream>>>(
                    x_rot_scratch, topk_ids, descs, gu_streams, gu_srow_f16,
                    gu_osigns, dn_isigns, act_rot_scratch,
                    slots, K_top, D, inter, chunk, gu_rot_out, dn_rot_in);
        } else {
            dim3 gu_grid(inter2 >> 4u, slots, 1u);
            quant_moe_proj_tiled_kernel<DecoderDispatcher, ExpertDesc, 4u, true><<<gu_grid, 128u, 0, stream>>>(
                x_rot_scratch, topk_ids, descs, gu_streams, gu_srow_f16,
                gu_tilde_scratch, slots, K_top, inter2, D);
            quant_moe_mid_kernel<ExpertDesc><<<slots, 256u, static_cast<size_t>(inter2) * sizeof(float), stream>>>(
                gu_tilde_scratch, topk_ids, descs, gu_osigns, dn_isigns,
                act_rot_scratch, slots, inter, gu_rot_out, dn_rot_in);
        }

        const uint32_t drout = std::max(1u, dn_rot_out);
        const bool can_fuse_dn = (drout >= 16u && drout <= 256u) && ((D % drout) == 0u) &&
                                 ((drout & 15u) == 0u) &&
                                 (T * (D / drout) >= 32u);
        if (can_fuse_dn) {
            dim3 grid(D / drout, T, 1u);
            quant_moe_fused_down_reduce_bf16_kernel<DecoderDispatcher, ExpertDesc, 8u>
                <<<grid, 256u, static_cast<size_t>(drout * 2u) * sizeof(float), stream>>>(
                    act_rot_scratch, topk_ids, topk_w, descs, dn_streams, dn_srow_f16,
                    dn_osigns, out_bf16, T, K_top, D, inter, drout);
            return;
        }

        {
            dim3 dn_grid(D >> 4u, slots, 1u);
            quant_moe_proj_tiled_kernel<DecoderDispatcher, ExpertDesc, 4u, false><<<dn_grid, 128u, 0, stream>>>(
                act_rot_scratch, topk_ids, descs, dn_streams, dn_srow_f16,
                dn_tilde_scratch, slots, K_top, D, inter);
        }
        if (drout == 32u) {
            uint32_t n_blk = D / 32u;
            uint32_t warps = std::min<uint32_t>(n_blk, 4u);
            dim3 grid((n_blk + warps - 1u) / warps, T, 1u);
            quant_moe_reduce_reg_bf16_kernel<ExpertDesc, 1u><<<grid, warps * 32u, 0, stream>>>(
                dn_tilde_scratch, topk_ids, topk_w, descs, dn_osigns, out_bf16, T, K_top, D);
        } else if (drout == 64u) {
            uint32_t n_blk = D / 64u;
            uint32_t warps = std::min<uint32_t>(n_blk, 4u);
            dim3 grid((n_blk + warps - 1u) / warps, T, 1u);
            quant_moe_reduce_reg_bf16_kernel<ExpertDesc, 2u><<<grid, warps * 32u, 0, stream>>>(
                dn_tilde_scratch, topk_ids, topk_w, descs, dn_osigns, out_bf16, T, K_top, D);
        } else if (drout == 128u) {
            uint32_t n_blk = D / 128u;
            uint32_t warps = std::min<uint32_t>(n_blk, 4u);
            dim3 grid((n_blk + warps - 1u) / warps, T, 1u);
            quant_moe_reduce_reg_bf16_kernel<ExpertDesc, 4u><<<grid, warps * 32u, 0, stream>>>(
                dn_tilde_scratch, topk_ids, topk_w, descs, dn_osigns, out_bf16, T, K_top, D);
        } else if (drout == 256u) {
            uint32_t n_blk = D / 256u;
            uint32_t warps = std::min<uint32_t>(n_blk, 4u);
            dim3 grid((n_blk + warps - 1u) / warps, T, 1u);
            quant_moe_reduce_reg_bf16_kernel<ExpertDesc, 8u><<<grid, warps * 32u, 0, stream>>>(
                dn_tilde_scratch, topk_ids, topk_w, descs, dn_osigns, out_bf16, T, K_top, D);
        } else if (drout <= 1u) {
            dim3 grid((D + 255u) / 256u, T, 1u);
            quant_moe_reduce_smem_bf16_kernel<ExpertDesc><<<grid, 256u, 0, stream>>>(
                dn_tilde_scratch, topk_ids, topk_w, descs, dn_osigns, out_bf16, T, K_top, D, 1u);
        } else {
            dim3 grid(D / drout, T, 1u);
            uint32_t threads = std::min<uint32_t>(std::max<uint32_t>(drout >> 1u, 32u), 256u);
            quant_moe_reduce_smem_bf16_kernel<ExpertDesc>
                <<<grid, threads, static_cast<size_t>(drout * 2u) * sizeof(float), stream>>>(
                    dn_tilde_scratch, topk_ids, topk_w, descs, dn_osigns, out_bf16, T, K_top, D, drout);
        }
    }
};

}
}
#endif
