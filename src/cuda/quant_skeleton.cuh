#pragma once
#include <cstdint>

#if defined(__CUDACC__) && !defined(WARPGRID_NO_CUDA)
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <vector>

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
template <typename Decoder, uint32_t WARPS_K, bool DirectOut, bool OutBf16, bool InputMajor = false>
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

    if (warp_id < nt_k) {
        typename Decoder::TileRegs tr_cur;
        size_t tile_idx0 = InputMajor ? (static_cast<size_t>(warp_id) * nt_n + ti) : (tile_base + warp_id);
        Decoder::load_tile(tr_cur, streams + tile_idx0 * Decoder::kWordsPerTile, lane);
        for (uint32_t tj = warp_id; tj < nt_k; tj += WARPS_K) {
            typename Decoder::TileRegs tr_next;
            uint32_t tj_next = tj + WARPS_K;
            if (tj_next < nt_k) {
                size_t tile_idx_n = InputMajor ? (static_cast<size_t>(tj_next) * nt_n + ti) : (tile_base + tj_next);
                Decoder::load_tile(tr_next, streams + tile_idx_n * Decoder::kWordsPerTile, lane);
            }
            float4 xv = *reinterpret_cast<const float4*>(x_rot + (tj << 4u) + lc);
            x_sum += (xv.x + xv.y + xv.z + xv.w);
            uint32_t r0 = Decoder::decode_step(tr_cur, lane);
            uint32_t r1 = Decoder::decode_step(tr_cur, lane + 32u);
            acc0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, acc0);
            acc1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, acc1);
            tr_cur = tr_next;
        }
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

template <typename Decoder, uint32_t WARPS_K, bool InputMajor = false>
__global__ void quant_linear_tiled_gemv_sk_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    float* __restrict__ y_out,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    float unit,
    float centre) {
    __shared__ float smem[WARPS_K][16];
    uint32_t ti = blockIdx.x;
    uint32_t sk_id = blockIdx.y;
    uint32_t nt_n = N >> 4u;
    uint32_t nt_k = K >> 4u;
    if (ti >= nt_n) return;
    uint32_t tk_per = (nt_k + split_k - 1u) / split_k;
    uint32_t tj0 = sk_id * tk_per;
    uint32_t tj1 = min(nt_k, tj0 + tk_per);
    if (tj0 >= tj1) return;
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t lr = lane >> 2u;
    uint32_t lc = (lane & 3u) << 2u;
    size_t tile_base = static_cast<size_t>(ti) * nt_k;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float x_sum = 0.0f;

    uint32_t tj_init = tj0 + warp_id;
    if (tj_init < tj1) {
        typename Decoder::TileRegs tr_cur;
        size_t tile_idx0 = InputMajor ? (static_cast<size_t>(tj_init) * nt_n + ti) : (tile_base + tj_init);
        Decoder::load_tile(tr_cur, streams + tile_idx0 * Decoder::kWordsPerTile, lane);
        for (uint32_t tj = tj_init; tj < tj1; tj += WARPS_K) {
            typename Decoder::TileRegs tr_next;
            uint32_t tj_next = tj + WARPS_K;
            if (tj_next < tj1) {
                size_t tile_idx_n = InputMajor ? (static_cast<size_t>(tj_next) * nt_n + ti) : (tile_base + tj_next);
                Decoder::load_tile(tr_next, streams + tile_idx_n * Decoder::kWordsPerTile, lane);
            }
            float4 xv = *reinterpret_cast<const float4*>(x_rot + (tj << 4u) + lc);
            x_sum += (xv.x + xv.y + xv.z + xv.w);
            uint32_t r0 = Decoder::decode_step(tr_cur, lane);
            uint32_t r1 = Decoder::decode_step(tr_cur, lane + 32u);
            acc0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, acc0);
            acc1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, acc1);
            tr_cur = tr_next;
        }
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
        atomicAdd(y_out + row, val);
    }
}

/** Multi-token tiled GEMM kernel reusing decoded weights across up to TM tokens. */
template <typename Decoder, uint32_t WARPS_K, uint32_t TM, bool DirectOut, bool OutBf16, bool InputMajor = false>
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
        size_t tile_idx = InputMajor ? (static_cast<size_t>(tj) * nt_n + ti) : (tile_base + tj);
        const uint32_t* tw = streams + tile_idx * Decoder::kWordsPerTile;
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

__device__ __forceinline__ void quant_fwht_warp_128_f4(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    uint32_t lane) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    #pragma unroll
    for (uint32_t s = 1u; s < 32u; s <<= 1u) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, s);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, s);
        bool neg = (lane & s) != 0u;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

template <typename Decoder>
__global__ void quant_linear_im_dequant_bf16_kernel(
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    __nv_bfloat16* __restrict__ w_out,
    uint32_t ti0,
    uint32_t chunk_nt_n,
    uint32_t nt_n,
    uint32_t nt_k,
    uint32_t K,
    float unit,
    float centre) {
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t local_ti = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    uint32_t tj = blockIdx.y;
    if (local_ti >= chunk_nt_n || tj >= nt_k) return;
    uint32_t ti = ti0 + local_ti;
    size_t tile_idx = static_cast<size_t>(tj) * nt_n + ti;
    const uint32_t* tw = streams + tile_idx * Decoder::kWordsPerTile;
    typename Decoder::TileRegs tr;
    Decoder::load_tile(tr, tw, lane);
    uint32_t r0 = Decoder::decode_step(tr, lane);
    uint32_t r1 = Decoder::decode_step(tr, lane + 32u);
    uint32_t lr = lane >> 2u;
    uint32_t lc = (lane & 3u) << 2u;
    uint32_t g_row0 = (ti << 4u) + lr;
    uint32_t g_row1 = g_row0 + 8u;
    float sc0 = unit * __half2float(__ushort_as_half(__ldg(s_row_f16 + g_row0)));
    float sc1 = unit * __half2float(__ushort_as_half(__ldg(s_row_f16 + g_row1)));
    size_t off0 = static_cast<size_t>((local_ti << 4u) + lr) * K + (tj << 4u) + lc;
    size_t off1 = static_cast<size_t>((local_ti << 4u) + lr + 8u) * K + (tj << 4u) + lc;
    __nv_bfloat162 b0a = __floats2bfloat162_rn((static_cast<float>(r0 & 0xFFu) - centre) * sc0,
                                               (static_cast<float>((r0 >> 8u) & 0xFFu) - centre) * sc0);
    __nv_bfloat162 b0b = __floats2bfloat162_rn((static_cast<float>((r0 >> 16u) & 0xFFu) - centre) * sc0,
                                               (static_cast<float>((r0 >> 24u) & 0xFFu) - centre) * sc0);
    __nv_bfloat162 b1a = __floats2bfloat162_rn((static_cast<float>(r1 & 0xFFu) - centre) * sc1,
                                               (static_cast<float>((r1 >> 8u) & 0xFFu) - centre) * sc1);
    __nv_bfloat162 b1b = __floats2bfloat162_rn((static_cast<float>((r1 >> 16u) & 0xFFu) - centre) * sc1,
                                               (static_cast<float>((r1 >> 24u) & 0xFFu) - centre) * sc1);
    *reinterpret_cast<uint2*>(w_out + off0) = make_uint2(*reinterpret_cast<uint32_t*>(&b0a), *reinterpret_cast<uint32_t*>(&b0b));
    *reinterpret_cast<uint2*>(w_out + off1) = make_uint2(*reinterpret_cast<uint32_t*>(&b1a), *reinterpret_cast<uint32_t*>(&b1b));
}

struct Fitq2PrefillCublasCache {
    std::mutex mu;
    cublasHandle_t handle = nullptr;
    __nv_bfloat16* w_buf = nullptr;
    size_t w_cap = 0u;
    cudaEvent_t done_event = nullptr;
    cudaStream_t last_stream = nullptr;
    bool has_recorded = false;

    bool acquire(size_t need_elems, cudaStream_t stream, cublasHandle_t& out_h, __nv_bfloat16*& out_w) {
        if (handle == nullptr) {
            if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
                handle = nullptr;
                return false;
            }
        }
        if (done_event == nullptr) {
            if (cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
                done_event = nullptr;
                return false;
            }
        }
        if (need_elems > w_cap) {
            if (has_recorded) {
                cudaEventSynchronize(done_event);
                has_recorded = false;
            }
            if (w_buf != nullptr) cudaFree(w_buf);
            w_buf = nullptr;
            w_cap = 0u;
            if (cudaMalloc(&w_buf, need_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
                w_buf = nullptr;
                return false;
            }
            w_cap = need_elems;
        } else if (has_recorded && last_stream != stream) {
            if (cudaStreamWaitEvent(stream, done_event, 0) != cudaSuccess) return false;
        }
        out_h = handle;
        out_w = w_buf;
        return true;
    }

    void mark_done(cudaStream_t stream) {
        if (done_event != nullptr && cudaEventRecord(done_event, stream) == cudaSuccess) {
            last_stream = stream;
            has_recorded = true;
        }
    }
};

inline Fitq2PrefillCublasCache& fitq2_prefill_cublas_cache() {
    static Fitq2PrefillCublasCache cache;
    return cache;
}

template <typename Decoder, bool InBf16>
inline bool try_quant_linear_im_cublas_prefill(
    const void* x,
    const uint32_t* streams,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    float* x_rot_scratch,
    float* y_tilde_out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float unit,
    float centre,
    uint32_t rot_in,
    cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    const uint32_t chunk_n = std::min<uint32_t>(N, 2048u);
    auto& cache = fitq2_prefill_cublas_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    cublasHandle_t handle = nullptr;
    __nv_bfloat16* w_buf = nullptr;
    if (!cache.acquire(static_cast<size_t>(chunk_n) * static_cast<size_t>(K), stream, handle, w_buf)) {
        return false;
    }
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return false;
    __nv_bfloat16* x_rot_bf16 = reinterpret_cast<__nv_bfloat16*>(x_rot_scratch);
    launch_fwht_rot<InBf16, true, false>(x, sign_in_bits, x_rot_bf16, M, K, std::max(1u, rot_in), stream);
    const uint32_t nt_n = N >> 4u;
    const uint32_t nt_k = K >> 4u;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    for (uint32_t n0 = 0u; n0 < N; n0 += chunk_n) {
        const uint32_t cur_n = std::min<uint32_t>(chunk_n, N - n0);
        const uint32_t cur_nt_n = cur_n >> 4u;
        dim3 grid((cur_nt_n + 3u) >> 2u, nt_k, 1u);
        quant_linear_im_dequant_bf16_kernel<Decoder><<<grid, 128u, 0, stream>>>(
            streams, s_row_f16, w_buf, n0 >> 4u, cur_nt_n, nt_n, nt_k, K, unit, centre);
        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(cur_n), static_cast<int>(M), static_cast<int>(K),
            &alpha,
            w_buf, CUDA_R_16BF, static_cast<int>(K),
            x_rot_bf16, CUDA_R_16BF, static_cast<int>(K),
            &beta,
            y_tilde_out + n0, CUDA_R_32F, static_cast<int>(N),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            cache.mark_done(stream);
            return false;
        }
    }
    cache.mark_done(stream);
    return true;
}

/** Policy-based quantized linear projection for 16x16 tiled decoders. */
template <typename Decoder, bool InputMajor = false>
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
        const bool direct_out = (rot_out <= 1u);
        const float* x_eff = x;
        if (rot_in > 1u || sign_in_bits != nullptr) {
            launch_fwht_rot<false, false, false>(x, sign_in_bits, x_rot_scratch, M, K, std::max(1u, rot_in), stream);
            x_eff = x_rot_scratch;
        }
        float* y_eff = direct_out ? y : y_tilde_scratch;
        const uint32_t nt_n = N >> 4u;
        const uint32_t nt_k = K >> 4u;
        if (M == 1u) {
            if (direct_out) {
                if (nt_n <= 48u && nt_k >= 64u) {
                    quant_linear_tiled_gemv_kernel<Decoder, 8u, true, false, InputMajor><<<nt_n, 256u, 0, stream>>>(
                        x_eff, streams, s_row_f16, sign_out_bits, y_eff, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemv_kernel<Decoder, 4u, true, false, InputMajor><<<nt_n, 128u, 0, stream>>>(
                        x_eff, streams, s_row_f16, sign_out_bits, y_eff, N, K, unit, centre);
                }
            } else {
                if (nt_n <= 48u && nt_k >= 64u) {
                    quant_linear_tiled_gemv_kernel<Decoder, 8u, false, false, InputMajor><<<nt_n, 256u, 0, stream>>>(
                        x_eff, streams, s_row_f16, nullptr, y_eff, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemv_kernel<Decoder, 4u, false, false, InputMajor><<<nt_n, 128u, 0, stream>>>(
                        x_eff, streams, s_row_f16, nullptr, y_eff, N, K, unit, centre);
                }
            }
        } else if (M > 16u) {
            dim3 grid(nt_n, (M + 7u) >> 3u, 1u);
            if (direct_out) {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 8u, true, false, InputMajor><<<grid, 128u, 0, stream>>>(
                    x_eff, streams, s_row_f16, sign_out_bits, y_eff, M, N, K, unit, centre);
            } else {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 8u, false, false, InputMajor><<<grid, 128u, 0, stream>>>(
                    x_eff, streams, s_row_f16, nullptr, y_eff, M, N, K, unit, centre);
            }
        } else {
            dim3 grid(nt_n, (M + 3u) >> 2u, 1u);
            if (direct_out) {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, true, false, InputMajor><<<grid, 128u, 0, stream>>>(
                    x_eff, streams, s_row_f16, sign_out_bits, y_eff, M, N, K, unit, centre);
            } else {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, false, false, InputMajor><<<grid, 128u, 0, stream>>>(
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
        const bool direct_out = (rot_out <= 1u);
        const bool out_bf16 = (y_f32 == nullptr);
        if constexpr (InputMajor) {
            if (M >= 16u) {
                float* y_buf = (!out_bf16 && direct_out && sign_out_bits == nullptr) ? y_f32 : y_tilde_scratch;
                if (try_quant_linear_im_cublas_prefill<Decoder, true>(
                        x, streams, s_row_f16, sign_in_bits, x_rot_scratch, y_buf,
                        M, N, K, unit, centre, rot_in, stream)) {
                    if (!direct_out) {
                        if (out_bf16) launch_fwht_rot<false, true, true>(y_buf, sign_out_bits, y_bf16, M, N, rot_out, stream);
                        else launch_fwht_rot<false, false, true>(y_buf, sign_out_bits, y_f32, M, N, rot_out, stream);
                    } else if (out_bf16) {
                        launch_fwht_rot<false, true, true>(y_buf, sign_out_bits, y_bf16, M, N, 1u, stream);
                    } else if (sign_out_bits != nullptr) {
                        launch_fwht_rot<false, false, true>(y_buf, sign_out_bits, y_f32, M, N, 1u, stream);
                    }
                    return;
                }
            }
        }
        launch_fwht_rot<true, false, false>(x, sign_in_bits, x_rot_scratch, M, K, std::max(1u, rot_in), stream);
        void* y_direct = out_bf16 ? static_cast<void*>(y_bf16) : static_cast<void*>(y_f32);
        const uint32_t nt_n = N >> 4u;
        const uint32_t nt_k = K >> 4u;
        if (M == 1u) {
            if (direct_out) {
                if (out_bf16) {
                    if (nt_n <= 48u && nt_k >= 64u) {
                        quant_linear_tiled_gemv_kernel<Decoder, 8u, true, true, InputMajor><<<nt_n, 256u, 0, stream>>>(
                            x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, N, K, unit, centre);
                    } else {
                        quant_linear_tiled_gemv_kernel<Decoder, 4u, true, true, InputMajor><<<nt_n, 128u, 0, stream>>>(
                            x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, N, K, unit, centre);
                    }
                } else {
                    quant_linear_tiled_gemv_kernel<Decoder, 4u, true, false, InputMajor><<<nt_n, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, N, K, unit, centre);
                }
            } else {
                if (InputMajor && nt_n <= 160u && nt_k >= 128u) {
                    const uint32_t sk = (nt_n <= 32u) ? 8u : ((nt_n <= 96u) ? 4u : 2u);
                    cudaMemsetAsync(y_tilde_scratch, 0, static_cast<size_t>(N) * sizeof(float), stream);
                    dim3 grid(nt_n, sk, 1u);
                    quant_linear_tiled_gemv_sk_kernel<Decoder, 4u, InputMajor><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, y_tilde_scratch, N, K, sk, unit, centre);
                } else if (nt_n <= 48u && nt_k >= 64u) {
                    quant_linear_tiled_gemv_kernel<Decoder, 8u, false, false, InputMajor><<<nt_n, 256u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, nullptr, y_tilde_scratch, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemv_kernel<Decoder, 4u, false, false, InputMajor><<<nt_n, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, nullptr, y_tilde_scratch, N, K, unit, centre);
                }
            }
        } else if (M > 16u) {
            dim3 grid(nt_n, (M + 7u) >> 3u, 1u);
            if (direct_out) {
                if (out_bf16) {
                    quant_linear_tiled_gemm_kernel<Decoder, 4u, 8u, true, true, InputMajor><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, M, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemm_kernel<Decoder, 4u, 8u, true, false, InputMajor><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, M, N, K, unit, centre);
                }
            } else {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 8u, false, false, InputMajor><<<grid, 128u, 0, stream>>>(
                    x_rot_scratch, streams, s_row_f16, nullptr, y_tilde_scratch, M, N, K, unit, centre);
            }
        } else {
            dim3 grid(nt_n, (M + 3u) >> 2u, 1u);
            if (direct_out) {
                if (out_bf16) {
                    quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, true, true, InputMajor><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, M, N, K, unit, centre);
                } else {
                    quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, true, false, InputMajor><<<grid, 128u, 0, stream>>>(
                        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_direct, M, N, K, unit, centre);
                }
            } else {
                quant_linear_tiled_gemm_kernel<Decoder, 4u, 4u, false, false, InputMajor><<<grid, 128u, 0, stream>>>(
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
template <typename DecoderDispatcher, typename ExpertDesc, uint32_t WARPS_K, bool IsGateUp, bool InputMajor = false>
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
    if constexpr (InputMajor) {
        DecoderDispatcher::template dot_tile_strip_im<WARPS_K>(
            code_id, base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1);
    } else {
        DecoderDispatcher::template dot_tile_strip<WARPS_K>(
            code_id, base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1);
    }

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
template <typename DecoderDispatcher, typename ExpertDesc, uint32_t WARPS, bool InputMajor = false>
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
    uint32_t nt_n = (inter * 2u) >> 4u;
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
        if constexpr (InputMajor) {
            DecoderDispatcher::template dot_tile_strip_im<1u>(
                d.gu_code_id, base_st, xm, ti, nt_n, nt_k, 0u, lane, d.gu_centre, acc0, acc1);
        } else {
            DecoderDispatcher::template dot_tile_strip<1u>(
                d.gu_code_id, base_st, xm, ti, nt_k, 0u, lane, d.gu_centre, acc0, acc1);
        }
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
template <typename DecoderDispatcher, typename ExpertDesc, uint32_t WARPS, bool InputMajor = false>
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
    uint32_t nt_n = D >> 4u;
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
            if constexpr (InputMajor) {
                DecoderDispatcher::template dot_tile_strip_im<1u>(
                    d.dn_code_id, base_st, xm, ti, nt_n, nt_k, 0u, lane, d.dn_centre, acc0, acc1);
            } else {
                DecoderDispatcher::template dot_tile_strip<1u>(
                    d.dn_code_id, base_st, xm, ti, nt_k, 0u, lane, d.dn_centre, acc0, acc1);
            }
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
template <typename DecoderDispatcher, typename ExpertDesc, bool InputMajor = false>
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
            quant_moe_fused_gu_swiglu_prerot_kernel<DecoderDispatcher, ExpertDesc, 8u, InputMajor>
                <<<grid, 256u, static_cast<size_t>(chunk * 2u) * sizeof(float), stream>>>(
                    x_rot_scratch, topk_ids, descs, gu_streams, gu_srow_f16,
                    gu_osigns, dn_isigns, act_rot_scratch,
                    slots, K_top, D, inter, chunk, gu_rot_out, dn_rot_in);
        } else {
            dim3 gu_grid(inter2 >> 4u, slots, 1u);
            quant_moe_proj_tiled_kernel<DecoderDispatcher, ExpertDesc, 4u, true, InputMajor><<<gu_grid, 128u, 0, stream>>>(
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
            quant_moe_fused_down_reduce_bf16_kernel<DecoderDispatcher, ExpertDesc, 8u, InputMajor>
                <<<grid, 256u, static_cast<size_t>(drout * 2u) * sizeof(float), stream>>>(
                    act_rot_scratch, topk_ids, topk_w, descs, dn_streams, dn_srow_f16,
                    dn_osigns, out_bf16, T, K_top, D, inter, drout);
            return;
        }

        {
            dim3 dn_grid(D >> 4u, slots, 1u);
            quant_moe_proj_tiled_kernel<DecoderDispatcher, ExpertDesc, 4u, false, InputMajor><<<dn_grid, 128u, 0, stream>>>(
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

/** Coalesced 4-per-lane warp-register FWHT-128 with 1/sqrt(128) normalization. */
__device__ __forceinline__ void fwht_warp_128_f4(
    float& v0,
    float& v1,
    float& v2,
    float& v3,
    uint32_t lane) {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    #pragma unroll
    for (uint32_t s = 1u; s < 32u; s <<= 1u) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, s);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, s);
        bool neg = (lane & s) != 0u;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float4 load_h4_as_f4(const uint16_t* __restrict__ p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    float2 lo = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 hi = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_f4_as_h4(__half* __restrict__ p, float v0, float v1, float v2, float v3) {
    half2 h01 = __floats2half2_rn(v0, v1);
    half2 h23 = __floats2half2_rn(v2, v3);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16_2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    return static_cast<uint32_t>(f32_to_bf16_rn_bits(a)) | (static_cast<uint32_t>(f32_to_bf16_rn_bits(b)) << 16);
#endif
}

__device__ __forceinline__ void store_f4_as_bf16_4(uint16_t* __restrict__ p, float v0, float v1, float v2, float v3) {
    uint2 packed;
    packed.x = pack_bf16_2(v0, v1);
    packed.y = pack_bf16_2(v2, v3);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ float4 load_bf16_4_as_f4(const uint16_t* __restrict__ p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        __uint_as_float((raw.x & 0xFFFFu) << 16),
        __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float((raw.y & 0xFFFFu) << 16),
        __uint_as_float(raw.y & 0xFFFF0000u));
}

__device__ __forceinline__ int4 ld_stream_int4(const int4* p) {
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool InBf16, bool OutF16>
__global__ void hadamard128_scale_pre_kernel(
    const void* __restrict__ x_ptr,
    const uint16_t* __restrict__ suh,
    void* __restrict__ xh_ptr,
    uint32_t M,
    uint32_t K) {
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5u) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    size_t off = static_cast<size_t>(m) * K + k0;
    float4 xv;
    if constexpr (InBf16) {
        xv = load_bf16_4_as_f4(reinterpret_cast<const uint16_t*>(x_ptr) + off);
    } else {
        xv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_ptr) + off);
    }
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    fwht_warp_128_f4(v0, v1, v2, v3, lane);
    if constexpr (OutF16) {
        store_f4_as_h4(reinterpret_cast<__half*>(xh_ptr) + off, v0, v1, v2, v3);
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(xh_ptr) + off) = make_float4(v0, v1, v2, v3);
    }
}

/** Dispatches coalesced warp-register Hadamard-128 pre-rotation with per-channel FP16 scale. */
template <bool InBf16, bool OutF16>
inline void launch_hadamard128_scale_pre(
    const void* x,
    const uint16_t* suh_f16,
    void* xh,
    uint32_t M,
    uint32_t K,
    cudaStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t wpb = (M >= 8u) ? 8u : M;
    dim3 grid((M + wpb - 1u) / wpb, K >> 7u, 1u);
    hadamard128_scale_pre_kernel<InBf16, OutF16><<<grid, wpb * 32u, 0, stream>>>(x, suh_f16, xh, M, K);
}

template <bool OutF16>
__global__ void hadamard128_scale_pre_grouped_kernel(
    const float* __restrict__ x,
    const uint16_t* __restrict__ suh,
    void* __restrict__ xh_ptr,
    uint32_t M,
    uint32_t groups,
    uint32_t K) {
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5u) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t g = blockIdx.z;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || g >= groups || k0 >= K) return;
    size_t row_off = (static_cast<size_t>(m) * groups + g) * K + k0;
    float4 xv = *reinterpret_cast<const float4*>(x + row_off);
    float4 sv = load_h4_as_f4(suh + static_cast<size_t>(g) * K + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    fwht_warp_128_f4(v0, v1, v2, v3, lane);
    if constexpr (OutF16) {
        store_f4_as_h4(reinterpret_cast<__half*>(xh_ptr) + row_off, v0, v1, v2, v3);
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(xh_ptr) + row_off) = make_float4(v0, v1, v2, v3);
    }
}

/** Dispatches grouped warp-register Hadamard-128 pre-rotation with per-group FP16 scales. */
template <bool OutF16>
inline void launch_hadamard128_scale_pre_grouped(
    const float* x,
    const uint16_t* suh_f16,
    void* xh,
    uint32_t M,
    uint32_t groups,
    uint32_t K,
    cudaStream_t stream) {
    if (M == 0u || groups == 0u || K == 0u) return;
    uint32_t wpb = (M >= 8u) ? 8u : M;
    dim3 grid((M + wpb - 1u) / wpb, K >> 7u, groups);
    hadamard128_scale_pre_grouped_kernel<OutF16><<<grid, wpb * 32u, 0, stream>>>(x, suh_f16, xh, M, groups, K);
}

/** Policy-based 8-warp 16x16 tiled Hadamard-128 GEMV with Split-K and fused post-FWHT-128. */
template <typename Decoder, int TM, bool ATOMIC_OUT>
__global__ void quant_h128_gemv_sk_kernel(
    const float* __restrict__ xh,
    const uint32_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    bool n_major = false) {
    uint32_t n_blk = blockIdx.x;
    uint32_t m_base = blockIdx.y * static_cast<uint32_t>(TM);
    uint32_t sk_id = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4u;
    uint32_t tiles_k = K >> 4u;
    if (tn >= tiles_n || m_base >= M) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    uint32_t r0 = (lane & 3u) << 1u;
    uint32_t c0 = lane >> 2u;
    constexpr size_t tile_words = static_cast<size_t>(Decoder::kWordsPerTile);

    float acc0[TM];
    float acc1[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    size_t k_stride = n_major ? (8u * tile_words) : (static_cast<size_t>(tiles_n) * tile_words);
    const uint32_t* tptr = tiles + (n_major ? (((static_cast<size_t>(n_blk) * tiles_k + tk_start) * 8u + warp) * tile_words)
                                            : ((static_cast<size_t>(tk_start) * tiles_n + tn) * tile_words));
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, tptr += k_stride) {
        typename Decoder::TileRegs tr;
        Decoder::load_tile(tr, tptr, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        Decoder::decode_lane8(tr, lane, w0, w1, w2, w3, w4, w5, w6, w7);

        uint32_t kbase = tk << 4u;
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m_base + static_cast<uint32_t>(m) < M) {
                const float* xm = xh + static_cast<size_t>(m_base + static_cast<uint32_t>(m)) * K + kbase;
                float x0 = xm[r0];
                float x1 = xm[r0 + 1u];
                float x2 = xm[r0 + 8u];
                float x3 = xm[r0 + 9u];
                acc0[m] = fmaf(x0, w0, acc0[m]);
                acc0[m] = fmaf(x1, w1, acc0[m]);
                acc0[m] = fmaf(x2, w2, acc0[m]);
                acc0[m] = fmaf(x3, w3, acc0[m]);
                acc1[m] = fmaf(x0, w4, acc1[m]);
                acc1[m] = fmaf(x1, w5, acc1[m]);
                acc1[m] = fmaf(x2, w6, acc1[m]);
                acc1[m] = fmaf(x3, w7, acc1[m]);
            }
        }
    }

    __shared__ float smem[TM][128];

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 1u);
        acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 2u);
        acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 1u);
        acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 2u);
        if ((lane & 3u) == 0u) {
            smem[m][warp * 16u + c0] = acc0[m];
            smem[m][warp * 16u + c0 + 8u] = acc1[m];
        }
    }
    __syncthreads();

    if (warp < static_cast<uint32_t>(TM)) {
        uint32_t m = warp;
        if (m_base + m < M) {
            uint32_t idx = lane * 4u;
            float v0 = smem[m][idx + 0u];
            float v1 = smem[m][idx + 1u];
            float v2 = smem[m][idx + 2u];
            float v3 = smem[m][idx + 3u];
            fwht_warp_128_f4(v0, v1, v2, v3, lane);
            uint32_t n0 = n_blk * 128u + idx;
            float* ym = y + static_cast<size_t>(m_base + m) * N + n0;
            float o0 = v0 * f16_bits_to_f32(svh[n0 + 0u]);
            float o1 = v1 * f16_bits_to_f32(svh[n0 + 1u]);
            float o2 = v2 * f16_bits_to_f32(svh[n0 + 2u]);
            float o3 = v3 * f16_bits_to_f32(svh[n0 + 3u]);
            if constexpr (ATOMIC_OUT) {
                atomicAdd(&ym[0], o0);
                atomicAdd(&ym[1], o1);
                atomicAdd(&ym[2], o2);
                atomicAdd(&ym[3], o3);
            } else {
                ym[0] = o0;
                ym[1] = o1;
                ym[2] = o2;
                ym[3] = o3;
            }
        }
    }
}

/** Policy-based grouped 16x16 tiled Hadamard-128 GEMV with Split-K. */
template <typename Decoder>
__global__ void quant_h128_grouped_gemv_kernel(
    const float* __restrict__ xh,
    const uint8_t* __restrict__ tiles_bytes,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y,
    uint32_t M,
    uint32_t groups,
    uint32_t N,
    uint32_t K,
    uint32_t group_stride_bytes,
    uint32_t split_k,
    bool n_major = false) {
    uint32_t n_blk = blockIdx.x;
    uint32_t gm = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    uint32_t g = gm % groups;
    uint32_t m = gm / groups;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4u;
    uint32_t tiles_k = K >> 4u;
    if (tn >= tiles_n || m >= M) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(tiles_bytes + static_cast<size_t>(g) * group_stride_bytes);
    const float* xm = xh + (static_cast<size_t>(m) * groups + g) * K;
    const uint16_t* sg = svh + static_cast<size_t>(g) * N;

    uint32_t r0 = (lane & 3u) << 1u;
    uint32_t c0 = lane >> 2u;
    constexpr size_t tile_words = static_cast<size_t>(Decoder::kWordsPerTile);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    size_t k_stride = n_major ? (8u * tile_words) : (static_cast<size_t>(tiles_n) * tile_words);
    const uint32_t* tptr = tiles + (n_major ? (((static_cast<size_t>(n_blk) * tiles_k + tk_start) * 8u + warp) * tile_words)
                                            : ((static_cast<size_t>(tk_start) * tiles_n + tn) * tile_words));
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, tptr += k_stride) {
        typename Decoder::TileRegs tr;
        Decoder::load_tile(tr, tptr, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        Decoder::decode_lane8(tr, lane, w0, w1, w2, w3, w4, w5, w6, w7);
        const float* xk = xm + (tk << 4u);
        float x0 = xk[r0], x1 = xk[r0 + 1u], x2 = xk[r0 + 8u], x3 = xk[r0 + 9u];
        acc0 = fmaf(x0, w0, acc0);
        acc0 = fmaf(x1, w1, acc0);
        acc0 = fmaf(x2, w2, acc0);
        acc0 = fmaf(x3, w3, acc0);
        acc1 = fmaf(x0, w4, acc1);
        acc1 = fmaf(x1, w5, acc1);
        acc1 = fmaf(x2, w6, acc1);
        acc1 = fmaf(x3, w7, acc1);
    }

    __shared__ float smem[128];
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1u);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2u);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1u);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2u);
    if ((lane & 3u) == 0u) {
        smem[warp * 16u + c0] = acc0;
        smem[warp * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t idx = lane * 4u;
        float v0 = smem[idx + 0u], v1 = smem[idx + 1u], v2 = smem[idx + 2u], v3 = smem[idx + 3u];
        fwht_warp_128_f4(v0, v1, v2, v3, lane);
        uint32_t n0 = n_blk * 128u + idx;
        float* ym = y + (static_cast<size_t>(m) * groups + g) * N + n0;
        float o0 = v0 * f16_bits_to_f32(sg[n0 + 0u]);
        float o1 = v1 * f16_bits_to_f32(sg[n0 + 1u]);
        float o2 = v2 * f16_bits_to_f32(sg[n0 + 2u]);
        float o3 = v3 * f16_bits_to_f32(sg[n0 + 3u]);
        if (split_k > 1u) {
            atomicAdd(&ym[0], o0);
            atomicAdd(&ym[1], o1);
            atomicAdd(&ym[2], o2);
            atomicAdd(&ym[3], o3);
        } else {
            ym[0] = o0;
            ym[1] = o1;
            ym[2] = o2;
            ym[3] = o3;
        }
    }
}

/** Policy-based 4-warp K-split Tensor Core m16n8k16 GEMV/GEMM core for Hadamard-128 tiles. */
template <typename Decoder, bool SPLIT_K>
__device__ __forceinline__ void quant_h128_dense_4w_ksplit_core(
    const __half* __restrict__ xh_base,
    uint32_t x_row_stride,
    const uint32_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh,
    float* __restrict__ out_base,
    uint32_t y_row_stride,
    size_t sk_stride_elems,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t n_blk,
    uint32_t sk_id,
    uint32_t split_k,
    bool n_major = false) {
    uint32_t tiles_n = N >> 4u;
    uint32_t tiles_k = K >> 4u;
    uint32_t tk_per = SPLIT_K ? ((tiles_k + split_k - 1u) / split_k) : tiles_k;
    uint32_t cta_tk0 = sk_id * tk_per;
    uint32_t cta_tk1 = min(tiles_k, cta_tk0 + tk_per);
    if (cta_tk0 >= cta_tk1) return;

    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2u;
    uint32_t tid = lane & 3u;

    uint32_t cta_ntk = cta_tk1 - cta_tk0;
    uint32_t w_per = (cta_ntk + 3u) >> 2u;
    uint32_t w_tk0 = cta_tk0 + warp * w_per;
    uint32_t w_tk1 = min(cta_tk1, w_tk0 + w_per);

    constexpr uint32_t tile_words = Decoder::kWordsPerTile;
    constexpr uint32_t blk_int4 = (8u * tile_words) >> 2u;
    constexpr uint32_t N_PASS = (blk_int4 + 31u) >> 5u;
    size_t k_stride_int4 = n_major ? static_cast<size_t>(blk_int4) : ((static_cast<size_t>(tiles_n) * tile_words) >> 2u);

    __shared__ union {
        alignas(16) uint32_t w_smem[4][8u * tile_words];
        float red_smem[4][8][128];
    } sm;
    uint32_t* my_w = sm.w_smem[warp];
    int4* my_w4 = reinterpret_cast<int4*>(my_w);

    float c0[8][2];
    float c1[8][2];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        c0[nt][0] = 0.0f;
        c0[nt][1] = 0.0f;
        c1[nt][0] = 0.0f;
        c1[nt][1] = 0.0f;
    }

    if (w_tk0 < w_tk1) {
        const int4* g_ptr = reinterpret_cast<const int4*>(
            tiles + (n_major ? ((static_cast<size_t>(n_blk) * tiles_k + w_tk0) * 8u * tile_words)
                             : ((static_cast<size_t>(w_tk0) * tiles_n + n_blk * 8u) * tile_words)));
        int4 cur[N_PASS];
        #pragma unroll
        for (uint32_t p = 0u; p < N_PASS; ++p) {
            uint32_t idx4 = p * 32u + lane;
            if (idx4 < blk_int4) cur[p] = ld_stream_int4(g_ptr + idx4);
        }
        for (uint32_t tk = w_tk0; tk < w_tk1; ++tk) {
            #pragma unroll
            for (uint32_t p = 0u; p < N_PASS; ++p) {
                uint32_t idx4 = p * 32u + lane;
                if (idx4 < blk_int4) my_w4[idx4] = cur[p];
            }
            __syncwarp();
            g_ptr += k_stride_int4;
            if (tk + 1u < w_tk1) {
                #pragma unroll
                for (uint32_t p = 0u; p < N_PASS; ++p) {
                    uint32_t idx4 = p * 32u + lane;
                    if (idx4 < blk_int4) cur[p] = ld_stream_int4(g_ptr + idx4);
                }
            }
            uint32_t kbase = tk << 4u;
            uint32_t a0 = 0u, a2 = 0u;
            if (gid < M) {
                const __half* xp0 = xh_base + static_cast<size_t>(gid) * x_row_stride + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t* tp = my_w + static_cast<uint32_t>(nt) * tile_words;
                uint32_t b00, b01, b10, b11;
                Decoder::decode_lane8_h2_smem(tp, lane, b00, b01, b10, b11);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k16_f32_f16(c0[nt][0], c0[nt][1], d0, d1, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(c1[nt][0], c1[nt][1], d2, d3, a0, 0u, a2, 0u, b10, b11);
            }
            __syncwarp();
        }
    }

    __syncthreads();
    if (gid < M) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t n_off = static_cast<uint32_t>(nt) * 16u;
            sm.red_smem[warp][gid][n_off + tid * 2u + 0u] = c0[nt][0];
            sm.red_smem[warp][gid][n_off + tid * 2u + 1u] = c0[nt][1];
            sm.red_smem[warp][gid][n_off + 8u + tid * 2u + 0u] = c1[nt][0];
            sm.red_smem[warp][gid][n_off + 8u + tid * 2u + 1u] = c1[nt][1];
        }
    }
    __syncthreads();

    uint32_t idx = lane * 4u;
    float4 sv = load_h4_as_f4(svh + n_blk * 128u + idx);
    size_t sk_off = SPLIT_K ? (static_cast<size_t>(sk_id) * sk_stride_elems) : 0u;
    for (uint32_t r = warp; r < M; r += 4u) {
        float v0 = (sm.red_smem[0][r][idx + 0u] + sm.red_smem[1][r][idx + 0u]) + (sm.red_smem[2][r][idx + 0u] + sm.red_smem[3][r][idx + 0u]);
        float v1 = (sm.red_smem[0][r][idx + 1u] + sm.red_smem[1][r][idx + 1u]) + (sm.red_smem[2][r][idx + 1u] + sm.red_smem[3][r][idx + 1u]);
        float v2 = (sm.red_smem[0][r][idx + 2u] + sm.red_smem[1][r][idx + 2u]) + (sm.red_smem[2][r][idx + 2u] + sm.red_smem[3][r][idx + 2u]);
        float v3 = (sm.red_smem[0][r][idx + 3u] + sm.red_smem[1][r][idx + 3u]) + (sm.red_smem[2][r][idx + 3u] + sm.red_smem[3][r][idx + 3u]);
        fwht_warp_128_f4(v0, v1, v2, v3, lane);
        v0 *= sv.x;
        v1 *= sv.y;
        v2 *= sv.z;
        v3 *= sv.w;
        float* dst = out_base + sk_off + static_cast<size_t>(r) * y_row_stride + n_blk * 128u + idx;
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
    }
}

template <typename Decoder, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void quant_h128_dense_4w_ksplit_kernel(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh,
    float* __restrict__ out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    bool n_major = false) {
    quant_h128_dense_4w_ksplit_core<Decoder, SPLIT_K>(
        xh, K, tiles, svh, out, N, static_cast<size_t>(M) * static_cast<size_t>(N),
        M, N, K, blockIdx.x, SPLIT_K ? blockIdx.z : 0u, split_k, n_major);
}

template <typename Decoder, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void quant_h128_dual_gemm_4w_ksplit_kernel(
    const __half* __restrict__ xh_g,
    const __half* __restrict__ xh_u,
    const uint32_t* __restrict__ tg,
    const uint32_t* __restrict__ tu,
    const uint16_t* __restrict__ svg,
    const uint16_t* __restrict__ svu,
    float* __restrict__ yg,
    float* __restrict__ yu,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    bool n_major = false) {
    bool is_u = (blockIdx.y & 1u) != 0u;
    quant_h128_dense_4w_ksplit_core<Decoder, SPLIT_K>(
        is_u ? xh_u : xh_g, K, is_u ? tu : tg, is_u ? svu : svg,
        is_u ? yu : yg, N, static_cast<size_t>(M) * static_cast<size_t>(N),
        M, N, K, blockIdx.x, SPLIT_K ? blockIdx.z : 0u, split_k, n_major);
}

template <typename Decoder, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void quant_h128_dual_dense_4w_ksplit_kernel(
    const __half* __restrict__ xh_a,
    const __half* __restrict__ xh_b,
    const uint32_t* __restrict__ ta,
    const uint32_t* __restrict__ tb,
    const uint16_t* __restrict__ sva,
    const uint16_t* __restrict__ svb,
    float* __restrict__ ya,
    float* __restrict__ yb,
    uint32_t M,
    uint32_t N_a,
    uint32_t N_b,
    uint32_t K,
    uint32_t split_k,
    bool n_major = false) {
    uint32_t n_blk_a = N_a >> 7u;
    bool is_b = (blockIdx.x >= n_blk_a);
    uint32_t n_blk = is_b ? (blockIdx.x - n_blk_a) : blockIdx.x;
    uint32_t N_use = is_b ? N_b : N_a;
    quant_h128_dense_4w_ksplit_core<Decoder, SPLIT_K>(
        is_b ? xh_b : xh_a, K, is_b ? tb : ta, is_b ? svb : sva,
        is_b ? yb : ya, N_use, static_cast<size_t>(M) * static_cast<size_t>(N_use),
        M, N_use, K, n_blk, SPLIT_K ? blockIdx.z : 0u, split_k, n_major);
}

template <typename Decoder, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void quant_h128_grouped_4w_ksplit_kernel(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ tiles_bytes,
    const uint16_t* __restrict__ svh,
    float* __restrict__ out,
    uint32_t M,
    uint32_t groups,
    uint32_t N,
    uint32_t K,
    uint32_t group_stride_bytes,
    uint32_t split_k,
    bool n_major = false) {
    uint32_t g = blockIdx.y;
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(tiles_bytes + static_cast<size_t>(g) * group_stride_bytes);
    quant_h128_dense_4w_ksplit_core<Decoder, SPLIT_K>(
        xh + static_cast<size_t>(g) * K, groups * K, tiles, svh + static_cast<size_t>(g) * N,
        out + static_cast<size_t>(g) * N, groups * N, static_cast<size_t>(M) * static_cast<size_t>(groups) * static_cast<size_t>(N),
        M, N, K, blockIdx.x, SPLIT_K ? blockIdx.z : 0u, split_k, n_major);
}

__device__ __forceinline__ float quant_h128_swiglu_elem(float g, float u, float clamp) {
    if (clamp > 0.0f) {
        g = fminf(g, clamp);
        u = fmaxf(fminf(u, clamp), -clamp);
    }
    return (g / (1.0f + expf(-g))) * u;
}

/** Policy-based fused MoE gate+up+SwiGLU kernel for Hadamard-128 tiled decoders. */
template <typename DecoderG, typename DecoderU>
__global__ void quant_h128_moe_gate_up_swiglu_kernel(
    const float* __restrict__ xh_g,
    const float* __restrict__ xh_u,
    const uint8_t* __restrict__ g_bytes,
    const uint16_t* __restrict__ g_svh,
    uint32_t g_stride,
    const uint8_t* __restrict__ u_bytes,
    const uint16_t* __restrict__ u_svh,
    uint32_t u_stride,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ out_act,
    uint32_t T,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t e_start,
    uint32_t e_count,
    float clamp) {
    uint32_t n_blk = blockIdx.x;
    uint32_t slot = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4u;
    uint32_t tiles_k = K >> 4u;
    if (tn >= tiles_n || slot >= T * top_k) return;

    int32_t e = topk_ids[slot];
    if (e < static_cast<int32_t>(e_start) || e >= static_cast<int32_t>(e_start + e_count)) return;
    uint32_t le = static_cast<uint32_t>(e) - e_start;

    const uint32_t* g_ptr = reinterpret_cast<const uint32_t*>(g_bytes + static_cast<size_t>(le) * g_stride);
    const uint32_t* u_ptr = reinterpret_cast<const uint32_t*>(u_bytes + static_cast<size_t>(le) * u_stride);
    const float* xg = xh_g + static_cast<size_t>(slot) * K;
    const float* xu = xh_u + static_cast<size_t>(slot) * K;

    uint32_t r0 = (lane & 3u) << 1u;
    uint32_t c0 = lane >> 2u;
    constexpr size_t g_words = static_cast<size_t>(DecoderG::kWordsPerTile);
    constexpr size_t u_words = static_cast<size_t>(DecoderU::kWordsPerTile);

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
        size_t tile_idx = static_cast<size_t>(tk) * tiles_n + tn;
        typename DecoderG::TileRegs trg;
        DecoderG::load_tile(trg, g_ptr + tile_idx * g_words, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        DecoderG::decode_lane8(trg, lane, w0, w1, w2, w3, w4, w5, w6, w7);
        const float* xgk = xg + (tk << 4u);
        float gx0 = xgk[r0], gx1 = xgk[r0 + 1u], gx2 = xgk[r0 + 8u], gx3 = xgk[r0 + 9u];
        ga0 = fmaf(gx0, w0, ga0);
        ga0 = fmaf(gx1, w1, ga0);
        ga0 = fmaf(gx2, w2, ga0);
        ga0 = fmaf(gx3, w3, ga0);
        ga1 = fmaf(gx0, w4, ga1);
        ga1 = fmaf(gx1, w5, ga1);
        ga1 = fmaf(gx2, w6, ga1);
        ga1 = fmaf(gx3, w7, ga1);

        typename DecoderU::TileRegs tru;
        DecoderU::load_tile(tru, u_ptr + tile_idx * u_words, lane);
        DecoderU::decode_lane8(tru, lane, w0, w1, w2, w3, w4, w5, w6, w7);
        const float* xuk = xu + (tk << 4u);
        float ux0 = xuk[r0], ux1 = xuk[r0 + 1u], ux2 = xuk[r0 + 8u], ux3 = xuk[r0 + 9u];
        ua0 = fmaf(ux0, w0, ua0);
        ua0 = fmaf(ux1, w1, ua0);
        ua0 = fmaf(ux2, w2, ua0);
        ua0 = fmaf(ux3, w3, ua0);
        ua1 = fmaf(ux0, w4, ua1);
        ua1 = fmaf(ux1, w5, ua1);
        ua1 = fmaf(ux2, w6, ua1);
        ua1 = fmaf(ux3, w7, ua1);
    }

    __shared__ float smem_g[128];
    __shared__ float smem_u[128];
    ga0 += __shfl_xor_sync(0xFFFFFFFFu, ga0, 1u);
    ga0 += __shfl_xor_sync(0xFFFFFFFFu, ga0, 2u);
    ga1 += __shfl_xor_sync(0xFFFFFFFFu, ga1, 1u);
    ga1 += __shfl_xor_sync(0xFFFFFFFFu, ga1, 2u);
    ua0 += __shfl_xor_sync(0xFFFFFFFFu, ua0, 1u);
    ua0 += __shfl_xor_sync(0xFFFFFFFFu, ua0, 2u);
    ua1 += __shfl_xor_sync(0xFFFFFFFFu, ua1, 1u);
    ua1 += __shfl_xor_sync(0xFFFFFFFFu, ua1, 2u);
    if ((lane & 3u) == 0u) {
        smem_g[warp * 16u + c0] = ga0;
        smem_g[warp * 16u + c0 + 8u] = ga1;
        smem_u[warp * 16u + c0] = ua0;
        smem_u[warp * 16u + c0 + 8u] = ua1;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t idx = lane * 4u;
        float g0 = smem_g[idx + 0u], g1 = smem_g[idx + 1u], g2 = smem_g[idx + 2u], g3 = smem_g[idx + 3u];
        float u0 = smem_u[idx + 0u], u1 = smem_u[idx + 1u], u2 = smem_u[idx + 2u], u3 = smem_u[idx + 3u];
        fwht_warp_128_f4(g0, g1, g2, g3, lane);
        fwht_warp_128_f4(u0, u1, u2, u3, lane);
        uint32_t n0 = n_blk * 128u + idx;
        const uint16_t* gs = g_svh + static_cast<size_t>(le) * N + n0;
        const uint16_t* us = u_svh + static_cast<size_t>(le) * N + n0;
        float* oa = out_act + static_cast<size_t>(slot) * N + n0;
        oa[0] = quant_h128_swiglu_elem(g0 * f16_bits_to_f32(gs[0]), u0 * f16_bits_to_f32(us[0]), clamp);
        oa[1] = quant_h128_swiglu_elem(g1 * f16_bits_to_f32(gs[1]), u1 * f16_bits_to_f32(us[1]), clamp);
        oa[2] = quant_h128_swiglu_elem(g2 * f16_bits_to_f32(gs[2]), u2 * f16_bits_to_f32(us[2]), clamp);
        oa[3] = quant_h128_swiglu_elem(g3 * f16_bits_to_f32(gs[3]), u3 * f16_bits_to_f32(us[3]), clamp);
    }
}

/** Policy-based MoE down projection + weighted accumulation for Hadamard-128 tiled decoders. */
template <typename Decoder>
__global__ void quant_h128_moe_down_accum_kernel(
    const float* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes,
    const uint16_t* __restrict__ d_svh,
    uint32_t d_stride,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    float* __restrict__ out_hidden,
    uint32_t T,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t e_start,
    uint32_t e_count,
    uint32_t split_k) {
    uint32_t n_blk = blockIdx.x;
    uint32_t slot = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4u;
    uint32_t tiles_k = K >> 4u;
    if (tn >= tiles_n || slot >= T * top_k) return;

    int32_t e = topk_ids[slot];
    if (e < static_cast<int32_t>(e_start) || e >= static_cast<int32_t>(e_start + e_count)) return;
    uint32_t le = static_cast<uint32_t>(e) - e_start;
    uint32_t t = slot / top_k;
    float rw = topk_w[slot];

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(d_bytes + static_cast<size_t>(le) * d_stride);
    const float* xm = xh + static_cast<size_t>(slot) * K;

    uint32_t r0 = (lane & 3u) << 1u;
    uint32_t c0 = lane >> 2u;
    constexpr size_t tile_words = static_cast<size_t>(Decoder::kWordsPerTile);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t tk = tk_start; tk < tk_end; ++tk) {
        const uint32_t* tptr = d_ptr + (static_cast<size_t>(tk) * tiles_n + tn) * tile_words;
        typename Decoder::TileRegs tr;
        Decoder::load_tile(tr, tptr, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        Decoder::decode_lane8(tr, lane, w0, w1, w2, w3, w4, w5, w6, w7);
        const float* xk = xm + (tk << 4u);
        float x0 = xk[r0], x1 = xk[r0 + 1u], x2 = xk[r0 + 8u], x3 = xk[r0 + 9u];
        acc0 = fmaf(x0, w0, acc0);
        acc0 = fmaf(x1, w1, acc0);
        acc0 = fmaf(x2, w2, acc0);
        acc0 = fmaf(x3, w3, acc0);
        acc1 = fmaf(x0, w4, acc1);
        acc1 = fmaf(x1, w5, acc1);
        acc1 = fmaf(x2, w6, acc1);
        acc1 = fmaf(x3, w7, acc1);
    }

    __shared__ float smem[128];
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1u);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2u);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1u);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2u);
    if ((lane & 3u) == 0u) {
        smem[warp * 16u + c0] = acc0;
        smem[warp * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t idx = lane * 4u;
        float v0 = smem[idx + 0u], v1 = smem[idx + 1u], v2 = smem[idx + 2u], v3 = smem[idx + 3u];
        fwht_warp_128_f4(v0, v1, v2, v3, lane);
        uint32_t n0 = n_blk * 128u + idx;
        const uint16_t* ds = d_svh + static_cast<size_t>(le) * N + n0;
        float* oh = out_hidden + static_cast<size_t>(t) * N + n0;
        atomicAdd(&oh[0], rw * v0 * f16_bits_to_f32(ds[0]));
        atomicAdd(&oh[1], rw * v1 * f16_bits_to_f32(ds[1]));
        atomicAdd(&oh[2], rw * v2 * f16_bits_to_f32(ds[2]));
        atomicAdd(&oh[3], rw * v3 * f16_bits_to_f32(ds[3]));
    }
}

enum class Fitq2Family : uint8_t {
    V16Lin = 0,
    V16Tern = 1,
    U4V8 = 2,
    Q2 = 3,
    Q3 = 4,
    Q4 = 5
};

/** Device-side FITQ 2.0 trellis decoder covering all 15 trellis codes (fq0p5..fq6) and 6 trellis families. */
template <uint32_t CodeIdx>
struct Fitq2TrellisDecoder {
    static constexpr Fitq2Family kFamily =
        (CodeIdx == 0u) ? Fitq2Family::V16Lin :
        (CodeIdx == 1u) ? Fitq2Family::V16Tern :
        (CodeIdx == 2u) ? Fitq2Family::U4V8 :
        (CodeIdx == 3u || CodeIdx == 4u || CodeIdx == 5u || CodeIdx == 8u || CodeIdx == 9u) ? Fitq2Family::Q2 :
        (CodeIdx == 14u) ? Fitq2Family::Q4 : Fitq2Family::Q3;

    static constexpr uint32_t kV =
        (CodeIdx <= 1u) ? 16u :
        (CodeIdx <= 4u) ? 8u : 4u;

    static constexpr uint32_t kL =
        (CodeIdx == 9u || CodeIdx == 13u) ? 24u : 32u;

    static constexpr uint32_t kKs =
        (CodeIdx == 0u || CodeIdx == 2u || CodeIdx == 6u || CodeIdx == 8u || CodeIdx == 10u || CodeIdx == 12u || CodeIdx == 14u) ? 8u :
        (CodeIdx == 1u || CodeIdx == 4u) ? 12u :
        (CodeIdx == 3u || CodeIdx == 7u || CodeIdx == 11u) ? 10u :
        (CodeIdx == 5u) ? 7u : 6u;

    static constexpr uint32_t kFineBits =
        (CodeIdx <= 7u) ? 0u :
        (CodeIdx == 8u) ? 1u :
        (CodeIdx <= 11u) ? 2u :
        (CodeIdx == 12u) ? 3u : 4u;

    static constexpr uint32_t kSc =
        (CodeIdx == 12u) ? 4u :
        (CodeIdx >= 13u) ? 3u : 1u;

    static constexpr uint32_t kDelta =
        (CodeIdx <= 7u) ? 0u :
        (CodeIdx == 8u) ? 8u :
        (CodeIdx == 12u) ? 7u : 4u;

    static constexpr uint32_t kWc = (8u * kKs) / kV;
    static constexpr uint32_t kWordsPerTile = kWc + 8u * kFineBits;

    struct TileRegs {
        uint32_t w0;
        uint32_t w1;

        __device__ __forceinline__ uint32_t get_lo(uint32_t idx) const {
            return __shfl_sync(0xFFFFFFFFu, w0, idx);
        }

        __device__ __forceinline__ uint32_t get(uint32_t idx) const {
            if constexpr (kWordsPerTile <= 32u) {
                return __shfl_sync(0xFFFFFFFFu, w0, idx);
            } else {
                uint32_t lo = __shfl_sync(0xFFFFFFFFu, w0, idx & 31u);
                uint32_t hi = __shfl_sync(0xFFFFFFFFu, w1, idx & 31u);
                return (idx < 32u) ? lo : hi;
            }
        }
    };

    __device__ __forceinline__ static void load_tile(TileRegs& tr, const uint32_t* __restrict__ tw, uint32_t lane) {
        if constexpr (kWordsPerTile <= 32u) {
            tr.w0 = (lane < kWordsPerTile) ? __ldg(tw + lane) : 0u;
            tr.w1 = 0u;
        } else {
            tr.w0 = __ldg(tw + lane);
            tr.w1 = (lane + 32u < kWordsPerTile) ? __ldg(tw + lane + 32u) : 0u;
        }
    }

    __device__ __forceinline__ static uint32_t window(const TileRegs& tr, uint32_t t) {
        uint32_t end = kKs * (t + 1u);
        uint32_t w = (end - 1u) >> 5u;
        uint32_t prev_idx = (w != 0u) ? (w - 1u) : (kWc - 1u);
        uint32_t prev = tr.get_lo(prev_idx);
        uint32_t cur = tr.get_lo(w);
        uint32_t shift = ((w + 1u) << 5u) - end;
        uint32_t val = __funnelshift_r(cur, prev, shift);
        if constexpr (kL == 32u) return val;
        else return val & ((1u << kL) - 1u);
    }

    __device__ __forceinline__ static uint32_t decode_fine_u32(const TileRegs& tr, uint32_t t) {
        if constexpr (kFineBits == 0u) {
            return 0u;
        } else if constexpr (kFineBits == 1u) {
            uint32_t u = tr.get_lo(kWc + (t >> 3u));
            return (u >> (t & 7u)) & 0x01010101u;
        } else if constexpr (kFineBits == 2u) {
            uint32_t u = tr.get(kWc + (t >> 2u));
            return (u >> (2u * (t & 3u))) & 0x03030303u;
        } else if constexpr (kFineBits == 3u) {
            uint32_t base_w = kWc + 3u * (t >> 3u);
            uint32_t s = t & 7u;
            uint32_t u0 = tr.get(base_w + 0u);
            uint32_t u1 = tr.get(base_w + 1u);
            uint32_t u2 = tr.get(base_w + 2u);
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
        } else {
            uint32_t u = tr.get(kWc + (t >> 1u));
            return (u >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
        }
    }

    __device__ __forceinline__ static uint32_t decode_step(const TileRegs& tr, uint32_t step4) {
        constexpr uint32_t k0_0 = 0xA4B0A0D3u;
        constexpr uint32_t k0_1 = 0x56A38BFBu;
        constexpr uint32_t k0_2 = 0x67BC822Du;
        constexpr uint32_t k0_3 = 0xED744423u;
        constexpr uint32_t k1_0 = 0xCA260199u;
        constexpr uint32_t k1_1 = 0xE0A3BAE7u;
        constexpr uint32_t k1_2 = 0x30541CA5u;
        constexpr uint32_t k1_3 = 0x6764AA37u;

        uint32_t t = (kV == 16u) ? (step4 >> 2u) : ((kV == 8u) ? (step4 >> 1u) : step4);
        uint32_t group = (kV == 16u) ? (step4 & 3u) : ((kV == 8u) ? (step4 & 1u) : 0u);
        uint32_t x = window(tr, t);
        uint32_t ph = t & 3u;
        uint32_t m0 = (ph == 0u) ? k0_0 : ((ph == 1u) ? k0_1 : ((ph == 2u) ? k0_2 : k0_3));
        uint32_t a = x * m0;

        if constexpr (kFamily == Fitq2Family::V16Lin) {
            return (a >> (2u * group)) & 0x03030303u;
        } else if constexpr (kFamily == Fitq2Family::V16Tern) {
            uint32_t v = (a >> (2u * group)) & 0x03030303u;
            return (v & 0x01010101u) + ((v >> 1u) & 0x01010101u);
        } else if constexpr (kFamily == Fitq2Family::U4V8) {
            return (a >> (4u * group)) & 0x0F0F0F0Fu;
        } else {
            uint32_t m1 = (ph == 0u) ? k1_0 : ((ph == 1u) ? k1_1 : ((ph == 2u) ? k1_2 : k1_3));
            uint32_t b = x * m1;
            uint32_t u = (kV == 8u && group != 0u) ? b : a;
            uint32_t coarse = (u & 0x0F0F0F0Fu) + ((u >> 4u) & 0x0F0F0F0Fu);
            if constexpr (kFamily == Fitq2Family::Q3 || kFamily == Fitq2Family::Q4) {
                coarse += (b & 0x0F0F0F0Fu);
            }
            if constexpr (kFamily == Fitq2Family::Q4) {
                coarse += ((b >> 4u) & 0x0F0F0F0Fu);
            }
            if constexpr (kFineBits == 0u) {
                return coarse;
            } else {
                uint32_t fv = decode_fine_u32(tr, t);
                return kSc * coarse + kDelta * fv;
            }
        }
    }
};

/** Device-side FITQ 2.0 plain8 row-wise decoder (7th family). */
struct Fitq2Plain8Decoder {
    __device__ __forceinline__ static void accumulate_u16(
        uint4 wv, float4 x0, float4 x1, float4 x2, float4 x3, float& acc, float& x_sum) {
        x_sum += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +
                 (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
        acc = fmaf(static_cast<float>(wv.x & 0xFFu), x0.x, acc);
        acc = fmaf(static_cast<float>((wv.x >> 8u) & 0xFFu), x0.y, acc);
        acc = fmaf(static_cast<float>((wv.x >> 16u) & 0xFFu), x0.z, acc);
        acc = fmaf(static_cast<float>((wv.x >> 24u) & 0xFFu), x0.w, acc);
        acc = fmaf(static_cast<float>(wv.y & 0xFFu), x1.x, acc);
        acc = fmaf(static_cast<float>((wv.y >> 8u) & 0xFFu), x1.y, acc);
        acc = fmaf(static_cast<float>((wv.y >> 16u) & 0xFFu), x1.z, acc);
        acc = fmaf(static_cast<float>((wv.y >> 24u) & 0xFFu), x1.w, acc);
        acc = fmaf(static_cast<float>(wv.z & 0xFFu), x2.x, acc);
        acc = fmaf(static_cast<float>((wv.z >> 8u) & 0xFFu), x2.y, acc);
        acc = fmaf(static_cast<float>((wv.z >> 16u) & 0xFFu), x2.z, acc);
        acc = fmaf(static_cast<float>((wv.z >> 24u) & 0xFFu), x2.w, acc);
        acc = fmaf(static_cast<float>(wv.w & 0xFFu), x3.x, acc);
        acc = fmaf(static_cast<float>((wv.w >> 8u) & 0xFFu), x3.y, acc);
        acc = fmaf(static_cast<float>((wv.w >> 16u) & 0xFFu), x3.z, acc);
        acc = fmaf(static_cast<float>((wv.w >> 24u) & 0xFFu), x3.w, acc);
    }

    __device__ __forceinline__ static void accumulate_u8(
        uint2 wv, float4 x0, float4 x1, float& acc, float& x_sum) {
        x_sum += (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        acc = fmaf(static_cast<float>(wv.x & 0xFFu), x0.x, acc);
        acc = fmaf(static_cast<float>((wv.x >> 8u) & 0xFFu), x0.y, acc);
        acc = fmaf(static_cast<float>((wv.x >> 16u) & 0xFFu), x0.z, acc);
        acc = fmaf(static_cast<float>((wv.x >> 24u) & 0xFFu), x0.w, acc);
        acc = fmaf(static_cast<float>(wv.y & 0xFFu), x1.x, acc);
        acc = fmaf(static_cast<float>((wv.y >> 8u) & 0xFFu), x1.y, acc);
        acc = fmaf(static_cast<float>((wv.y >> 16u) & 0xFFu), x1.z, acc);
        acc = fmaf(static_cast<float>((wv.y >> 24u) & 0xFFu), x1.w, acc);
    }

    __device__ __forceinline__ static float decode_u8(uint8_t b) {
        return static_cast<float>(static_cast<int>(b) - 128);
    }

    __device__ __forceinline__ static float finalize_lane(float acc, float x_sum) {
        return fmaf(-128.0f, x_sum, acc);
    }
};

/** Device descriptor for a FITQ 2.0 matrix (trellis packed or plain8). */
struct Fitq2Matrix {
    const uint32_t* streams = nullptr;
    const uint8_t* u8 = nullptr;
    const uint16_t* s_row = nullptr;
    const uint32_t* sign_in = nullptr;
    const uint32_t* sign_out = nullptr;
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t code_idx = 0u;
    uint32_t rot_in = 1u;
    uint32_t rot_out = 1u;
    float unit = 0.0f;
    float centre = 0.0f;
    bool is_plain8 = false;
};

/** Input-major FITQ 2.0 tile strip dispatcher for MoE layers with mixed codes per expert. */
struct Fitq2MoeDecoderDispatcher {
    template <typename Decoder, uint32_t WARPS_K>
    __device__ __forceinline__ static void dot_strip_im_impl(
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        uint32_t lc = (lane & 3u) << 2u;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float x_sum = 0.0f;
        if (warp_id < nt_k) {
            typename Decoder::TileRegs tr_cur;
            Decoder::load_tile(tr_cur, base_st + (static_cast<size_t>(warp_id) * nt_n + ti) * Decoder::kWordsPerTile, lane);
            for (uint32_t tj = warp_id; tj < nt_k; tj += WARPS_K) {
                typename Decoder::TileRegs tr_next;
                uint32_t tj_next = tj + WARPS_K;
                if (tj_next < nt_k) {
                    Decoder::load_tile(tr_next, base_st + (static_cast<size_t>(tj_next) * nt_n + ti) * Decoder::kWordsPerTile, lane);
                }
                float4 xv = *reinterpret_cast<const float4*>(xm + (tj << 4u) + lc);
                x_sum += (xv.x + xv.y + xv.z + xv.w);
                uint32_t r0 = Decoder::decode_step(tr_cur, lane);
                uint32_t r1 = Decoder::decode_step(tr_cur, lane + 32u);
                a0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, a0);
                a0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, a0);
                a0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, a0);
                a0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, a0);
                a1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, a1);
                a1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, a1);
                a1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, a1);
                a1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, a1);
                tr_cur = tr_next;
            }
        }
        a0 = fmaf(-centre, x_sum, a0);
        a1 = fmaf(-centre, x_sum, a1);
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1u);
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 2u);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1u);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 2u);
        acc0 = a0;
        acc1 = a1;
    }

    template <uint32_t WARPS_K>
    __device__ __noinline__ static void dot_strip_im_cold(
        uint32_t code_idx,
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        switch (code_idx) {
            case 0u: dot_strip_im_impl<Fitq2TrellisDecoder<0u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 1u: dot_strip_im_impl<Fitq2TrellisDecoder<1u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 2u: dot_strip_im_impl<Fitq2TrellisDecoder<2u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 3u: dot_strip_im_impl<Fitq2TrellisDecoder<3u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 11u: dot_strip_im_impl<Fitq2TrellisDecoder<11u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 12u: dot_strip_im_impl<Fitq2TrellisDecoder<12u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 13u: dot_strip_im_impl<Fitq2TrellisDecoder<13u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            default: dot_strip_im_impl<Fitq2TrellisDecoder<14u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
        }
    }

    template <uint32_t WARPS_K>
    __device__ __forceinline__ static void dot_tile_strip_im(
        uint32_t code_idx,
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        switch (code_idx) {
            case 4u: dot_strip_im_impl<Fitq2TrellisDecoder<4u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 5u: dot_strip_im_impl<Fitq2TrellisDecoder<5u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 6u: dot_strip_im_impl<Fitq2TrellisDecoder<6u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 7u: dot_strip_im_impl<Fitq2TrellisDecoder<7u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 8u: dot_strip_im_impl<Fitq2TrellisDecoder<8u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 9u: dot_strip_im_impl<Fitq2TrellisDecoder<9u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 10u: dot_strip_im_impl<Fitq2TrellisDecoder<10u>, WARPS_K>(base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            default: dot_strip_im_cold<WARPS_K>(code_idx, base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
        }
    }
    template <typename Decoder>
    __device__ __forceinline__ static void dot_strip_im_range_impl(
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t tj_start,
        uint32_t tj_end,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        uint32_t lc = (lane & 3u) << 2u;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float x_sum = 0.0f;
        if (tj_start < tj_end) {
            typename Decoder::TileRegs tr_cur;
            Decoder::load_tile(tr_cur, base_st + (static_cast<size_t>(tj_start) * nt_n + ti) * Decoder::kWordsPerTile, lane);
            for (uint32_t tj = tj_start; tj < tj_end; ++tj) {
                typename Decoder::TileRegs tr_next;
                if (tj + 1u < tj_end) {
                    Decoder::load_tile(tr_next, base_st + (static_cast<size_t>(tj + 1u) * nt_n + ti) * Decoder::kWordsPerTile, lane);
                }
                float4 xv = *reinterpret_cast<const float4*>(xm + (tj << 4u) + lc);
                x_sum += (xv.x + xv.y + xv.z + xv.w);
                uint32_t r0 = Decoder::decode_step(tr_cur, lane);
                uint32_t r1 = Decoder::decode_step(tr_cur, lane + 32u);
                a0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, a0);
                a0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, a0);
                a0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, a0);
                a0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, a0);
                a1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, a1);
                a1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, a1);
                a1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, a1);
                a1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, a1);
                tr_cur = tr_next;
            }
        }
        a0 = fmaf(-centre, x_sum, a0);
        a1 = fmaf(-centre, x_sum, a1);
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 1u);
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, 2u);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 1u);
        a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, 2u);
        acc0 = a0;
        acc1 = a1;
    }

    __device__ __noinline__ static void dot_strip_im_range_cold(
        uint32_t code_idx,
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t tj_start,
        uint32_t tj_end,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        switch (code_idx) {
            case 0u: dot_strip_im_range_impl<Fitq2TrellisDecoder<0u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 1u: dot_strip_im_range_impl<Fitq2TrellisDecoder<1u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 2u: dot_strip_im_range_impl<Fitq2TrellisDecoder<2u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 3u: dot_strip_im_range_impl<Fitq2TrellisDecoder<3u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 11u: dot_strip_im_range_impl<Fitq2TrellisDecoder<11u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 12u: dot_strip_im_range_impl<Fitq2TrellisDecoder<12u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 13u: dot_strip_im_range_impl<Fitq2TrellisDecoder<13u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            default: dot_strip_im_range_impl<Fitq2TrellisDecoder<14u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
        }
    }

    __device__ __forceinline__ static void dot_tile_strip_im_range(
        uint32_t code_idx,
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t tj_start,
        uint32_t tj_end,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        switch (code_idx) {
            case 4u: dot_strip_im_range_impl<Fitq2TrellisDecoder<4u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 5u: dot_strip_im_range_impl<Fitq2TrellisDecoder<5u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 6u: dot_strip_im_range_impl<Fitq2TrellisDecoder<6u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 7u: dot_strip_im_range_impl<Fitq2TrellisDecoder<7u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 8u: dot_strip_im_range_impl<Fitq2TrellisDecoder<8u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 9u: dot_strip_im_range_impl<Fitq2TrellisDecoder<9u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            case 10u: dot_strip_im_range_impl<Fitq2TrellisDecoder<10u>>(base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
            default: dot_strip_im_range_cold(code_idx, base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1); break;
        }
    }

    template <typename Decoder, uint32_t TM>
    __device__ __forceinline__ static void dot_strip_im_multi_impl(
        const uint32_t* __restrict__ base_st,
        const float* const* __restrict__ xm_ptrs,
        uint32_t m_cnt,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t lane,
        float centre,
        float (&acc0)[TM],
        float (&acc1)[TM]) {
        uint32_t lc = (lane & 3u) << 2u;
        float x_sum[TM];
        #pragma unroll
        for (uint32_t m = 0u; m < TM; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
            x_sum[m] = 0.0f;
        }
        if (nt_k > 0u) {
            typename Decoder::TileRegs tr_cur;
            Decoder::load_tile(tr_cur, base_st + static_cast<size_t>(ti) * Decoder::kWordsPerTile, lane);
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                typename Decoder::TileRegs tr_next;
                if (tj + 1u < nt_k) {
                    Decoder::load_tile(tr_next, base_st + (static_cast<size_t>(tj + 1u) * nt_n + ti) * Decoder::kWordsPerTile, lane);
                }
                uint32_t r0 = Decoder::decode_step(tr_cur, lane);
                uint32_t r1 = Decoder::decode_step(tr_cur, lane + 32u);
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
                for (uint32_t m = 0u; m < TM; ++m) {
                    if (m < m_cnt) {
                        float4 xv = *reinterpret_cast<const float4*>(xm_ptrs[m] + xoff);
                        x_sum[m] += (xv.x + xv.y + xv.z + xv.w);
                        acc0[m] = fmaf(w00, xv.x, acc0[m]);
                        acc0[m] = fmaf(w01, xv.y, acc0[m]);
                        acc0[m] = fmaf(w02, xv.z, acc0[m]);
                        acc0[m] = fmaf(w03, xv.w, acc0[m]);
                        acc1[m] = fmaf(w10, xv.x, acc1[m]);
                        acc1[m] = fmaf(w11, xv.y, acc1[m]);
                        acc1[m] = fmaf(w12, xv.z, acc1[m]);
                        acc1[m] = fmaf(w13, xv.w, acc1[m]);
                    }
                }
                tr_cur = tr_next;
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < TM; ++m) {
            if (m < m_cnt) {
                acc0[m] = fmaf(-centre, x_sum[m], acc0[m]);
                acc1[m] = fmaf(-centre, x_sum[m], acc1[m]);
                acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 1u);
                acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 2u);
                acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 1u);
                acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 2u);
            }
        }
    }

    template <uint32_t TM>
    __device__ __noinline__ static void dot_strip_im_multi_cold(
        uint32_t code_idx,
        const uint32_t* __restrict__ base_st,
        const float* const* __restrict__ xm_ptrs,
        uint32_t m_cnt,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t lane,
        float centre,
        float (&acc0)[TM],
        float (&acc1)[TM]) {
        switch (code_idx) {
            case 0u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<0u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 1u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<1u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 2u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<2u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 3u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<3u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 11u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<11u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 12u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<12u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 13u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<13u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            default: dot_strip_im_multi_impl<Fitq2TrellisDecoder<14u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
        }
    }

    template <uint32_t TM>
    __device__ __forceinline__ static void dot_tile_strip_im_multi(
        uint32_t code_idx,
        const uint32_t* __restrict__ base_st,
        const float* const* __restrict__ xm_ptrs,
        uint32_t m_cnt,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t lane,
        float centre,
        float (&acc0)[TM],
        float (&acc1)[TM]) {
        switch (code_idx) {
            case 4u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<4u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 5u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<5u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 6u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<6u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 7u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<7u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 8u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<8u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 9u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<9u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            case 10u: dot_strip_im_multi_impl<Fitq2TrellisDecoder<10u>, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
            default: dot_strip_im_multi_cold<TM>(code_idx, base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1); break;
        }
    }
    template <typename Decoder, uint32_t WARPS_K, uint32_t TM>
    __device__ __forceinline__ static void dot_strip_im_multi_wk_impl(
        const uint32_t* __restrict__ base_st,
        const float* const* __restrict__ xm_ptrs,
        uint32_t m_cnt,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float (&acc0)[TM],
        float (&acc1)[TM]) {
        uint32_t lc = (lane & 3u) << 2u;
        float x_sum[TM];
        #pragma unroll
        for (uint32_t m = 0u; m < TM; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
            x_sum[m] = 0.0f;
        }
        if (warp_id < nt_k) {
            typename Decoder::TileRegs tr_cur;
            Decoder::load_tile(tr_cur, base_st + (static_cast<size_t>(warp_id) * nt_n + ti) * Decoder::kWordsPerTile, lane);
            for (uint32_t tj = warp_id; tj < nt_k; tj += WARPS_K) {
                typename Decoder::TileRegs tr_next;
                uint32_t tj_next = tj + WARPS_K;
                if (tj_next < nt_k) {
                    Decoder::load_tile(tr_next, base_st + (static_cast<size_t>(tj_next) * nt_n + ti) * Decoder::kWordsPerTile, lane);
                }
                uint32_t r0 = Decoder::decode_step(tr_cur, lane);
                uint32_t r1 = Decoder::decode_step(tr_cur, lane + 32u);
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
                for (uint32_t m = 0u; m < TM; ++m) {
                    if (m < m_cnt) {
                        float4 xv = *reinterpret_cast<const float4*>(xm_ptrs[m] + xoff);
                        x_sum[m] += (xv.x + xv.y + xv.z + xv.w);
                        acc0[m] = fmaf(w00, xv.x, acc0[m]);
                        acc0[m] = fmaf(w01, xv.y, acc0[m]);
                        acc0[m] = fmaf(w02, xv.z, acc0[m]);
                        acc0[m] = fmaf(w03, xv.w, acc0[m]);
                        acc1[m] = fmaf(w10, xv.x, acc1[m]);
                        acc1[m] = fmaf(w11, xv.y, acc1[m]);
                        acc1[m] = fmaf(w12, xv.z, acc1[m]);
                        acc1[m] = fmaf(w13, xv.w, acc1[m]);
                    }
                }
                tr_cur = tr_next;
            }
        }
        #pragma unroll
        for (uint32_t m = 0u; m < TM; ++m) {
            if (m < m_cnt) {
                acc0[m] = fmaf(-centre, x_sum[m], acc0[m]);
                acc1[m] = fmaf(-centre, x_sum[m], acc1[m]);
                acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 1u);
                acc0[m] += __shfl_xor_sync(0xFFFFFFFFu, acc0[m], 2u);
                acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 1u);
                acc1[m] += __shfl_xor_sync(0xFFFFFFFFu, acc1[m], 2u);
            }
        }
    }

    template <uint32_t WARPS_K, uint32_t TM>
    __device__ __noinline__ static void dot_strip_im_multi_wk_cold(
        uint32_t code_idx,
        const uint32_t* __restrict__ base_st,
        const float* const* __restrict__ xm_ptrs,
        uint32_t m_cnt,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float (&acc0)[TM],
        float (&acc1)[TM]) {
        switch (code_idx) {
            case 0u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<0u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 1u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<1u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 2u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<2u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 3u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<3u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 11u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<11u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 12u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<12u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 13u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<13u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            default: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<14u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
        }
    }

    template <uint32_t WARPS_K, uint32_t TM>
    __device__ __forceinline__ static void dot_tile_strip_im_multi_wk(
        uint32_t code_idx,
        const uint32_t* __restrict__ base_st,
        const float* const* __restrict__ xm_ptrs,
        uint32_t m_cnt,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float (&acc0)[TM],
        float (&acc1)[TM]) {
        switch (code_idx) {
            case 4u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<4u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 5u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<5u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 6u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<6u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 7u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<7u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 8u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<8u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 9u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<9u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 10u: dot_strip_im_multi_wk_impl<Fitq2TrellisDecoder<10u>, WARPS_K, TM>(base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
            default: dot_strip_im_multi_wk_cold<WARPS_K, TM>(code_idx, base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1); break;
        }
    }
};
template <typename Decoder>
struct Fitq2SingleCodeDispatcher {
    template <uint32_t WARPS_K>
    __device__ __forceinline__ static void dot_tile_strip_im(
        uint32_t,
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        Fitq2MoeDecoderDispatcher::dot_strip_im_impl<Decoder, WARPS_K>(
            base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1);
    }

    __device__ __forceinline__ static void dot_tile_strip_im_range(
        uint32_t,
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t tj_start,
        uint32_t tj_end,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        Fitq2MoeDecoderDispatcher::dot_strip_im_range_impl<Decoder>(
            base_st, xm, ti, nt_n, tj_start, tj_end, lane, centre, acc0, acc1);
    }

    template <uint32_t TM>
    __device__ __forceinline__ static void dot_tile_strip_im_multi(
        uint32_t,
        const uint32_t* __restrict__ base_st,
        const float* const* __restrict__ xm_ptrs,
        uint32_t m_cnt,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t lane,
        float centre,
        float (&acc0)[TM],
        float (&acc1)[TM]) {
        Fitq2MoeDecoderDispatcher::dot_strip_im_multi_impl<Decoder, TM>(
            base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, lane, centre, acc0, acc1);
    }
    template <uint32_t WARPS_K, uint32_t TM>
    __device__ __forceinline__ static void dot_tile_strip_im_multi_wk(
        uint32_t,
        const uint32_t* __restrict__ base_st,
        const float* const* __restrict__ xm_ptrs,
        uint32_t m_cnt,
        uint32_t ti,
        uint32_t nt_n,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float (&acc0)[TM],
        float (&acc1)[TM]) {
        Fitq2MoeDecoderDispatcher::dot_strip_im_multi_wk_impl<Decoder, WARPS_K, TM>(
            base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1);
    }
};

template <typename DecoderDispatcher, typename ExpertDesc, uint32_t WARPS_K, bool IsW1>
__global__ void quant_nemochonk_moe_proj_tiled_kernel(
    const float* __restrict__ x_rot,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ srow_f16,
    float* __restrict__ y_tilde,
    uint32_t slots,
    uint32_t K_top,
    uint32_t N,
    uint32_t K,
    uint32_t e_start,
    uint32_t e_count) {
    __shared__ float smem[WARPS_K][16];
    uint32_t ti = blockIdx.x;
    uint32_t slot = blockIdx.y;
    uint32_t nt_n = N >> 4u;
    uint32_t nt_k = K >> 4u;
    if (ti >= nt_n || slot >= slots) return;
    int32_t eid = topk_ids[slot];
    if (eid < static_cast<int32_t>(e_start) || eid >= static_cast<int32_t>(e_start + e_count)) {
        if (threadIdx.x < 16u) {
            y_tilde[static_cast<size_t>(slot) * N + (ti << 4u) + threadIdx.x] = 0.0f;
        }
        return;
    }
    uint32_t le = static_cast<uint32_t>(eid) - e_start;
    ExpertDesc d = descs[le];
    uint32_t x_row = IsW1 ? (slot / K_top) : slot;
    const float* xm = x_rot + static_cast<size_t>(x_row) * K;
    const uint32_t* base_st = streams + (IsW1 ? d.w1_streams_off : d.w2_streams_off);
    const uint64_t srow_off = IsW1 ? d.w1_srow_off : d.w2_srow_off;
    const uint32_t code_idx = IsW1 ? d.w1_code_idx : d.w2_code_idx;
    const float unit = IsW1 ? d.w1_unit : d.w2_unit;
    const float centre = IsW1 ? d.w1_centre : d.w2_centre;

    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t lr = lane >> 2u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    DecoderDispatcher::template dot_tile_strip_im<WARPS_K>(
        code_idx, base_st, xm, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1);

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

/** NemoChonk MoE mid kernel: inv-FWHT(w1_rot_out) -> clamped ReLU^2 -> pre-FWHT(w2_rot_in). */
template <typename ExpertDesc>
__global__ void quant_nemochonk_moe_mid_kernel(
    const float* __restrict__ w1_tilde,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ w1_osigns,
    const uint32_t* __restrict__ w2_isigns,
    float* __restrict__ act_rot,
    uint32_t slots,
    uint32_t inter,
    uint32_t e_start,
    uint32_t e_count,
    uint32_t w1_rot_out,
    uint32_t w2_rot_in,
    float clamp_scale) {
    extern __shared__ float sbuf[];
    uint32_t slot = blockIdx.x;
    if (slot >= slots) return;
    int32_t eid = topk_ids[slot];
    float* dst = act_rot + static_cast<size_t>(slot) * inter;
    if (eid < static_cast<int32_t>(e_start) || eid >= static_cast<int32_t>(e_start + e_count)) {
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    uint32_t le = static_cast<uint32_t>(eid) - e_start;
    ExpertDesc d = descs[le];
    const float* src = w1_tilde + static_cast<size_t>(slot) * inter;
    for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) sbuf[i] = src[i];
    __syncthreads();

    if (w1_rot_out > 1u) {
        uint32_t n_blk = inter / w1_rot_out;
        float inv_sqrt = rsqrtf(static_cast<float>(w1_rot_out));
        for (uint32_t b = 0u; b < n_blk; ++b) {
            fwht_block_smem(sbuf + b * w1_rot_out, w1_rot_out);
        }
        const uint32_t* os = (w1_osigns != nullptr) ? (w1_osigns + d.w1_osigns_off) : nullptr;
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) {
            float v = sbuf[i] * inv_sqrt;
            if (os != nullptr && (((__ldg(os + (i >> 5u)) >> (i & 31u)) & 1u) != 0u)) v = -v;
            sbuf[i] = v;
        }
        __syncthreads();
    }

    const uint32_t* is = (w2_isigns != nullptr) ? (w2_isigns + d.w2_isigns_off) : nullptr;
    for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) {
        float x = sbuf[i];
        float c = clamp_scale * tanhf(x / clamp_scale);
        float cb = __bfloat162float(__float2bfloat16(c));
        float r = (cb > 0.0f) ? cb : 0.0f;
        float a = r * r;
        if (w2_rot_in > 1u && is != nullptr && (((__ldg(is + (i >> 5u)) >> (i & 31u)) & 1u) != 0u)) a = -a;
        sbuf[i] = a;
    }
    __syncthreads();

    if (w2_rot_in > 1u) {
        uint32_t n_blk = inter / w2_rot_in;
        float inv_sqrt = rsqrtf(static_cast<float>(w2_rot_in));
        for (uint32_t b = 0u; b < n_blk; ++b) {
            fwht_block_smem(sbuf + b * w2_rot_in, w2_rot_in);
        }
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i] * inv_sqrt;
    } else {
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i];
    }
}

/** NemoChonk MoE post-rot + weighted top-K reduction kernel (optional per-slot REAP F32 output). */
template <typename ExpertDesc>
__global__ void quant_nemochonk_moe_reduce_kernel(
    const float* __restrict__ w2_tilde,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ w2_osigns,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ per_slot_out_f32,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t e_start,
    uint32_t e_count,
    uint32_t B) {
    extern __shared__ float smem[];
    uint32_t blk_idx = blockIdx.x;
    uint32_t tok = blockIdx.y;
    if (tok >= T) return;
    if (B <= 1u) {
        uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= D) return;
        float sum = 0.0f;
        for (uint32_t k = 0u; k < K_top; ++k) {
            uint32_t slot = tok * K_top + k;
            int32_t eid = topk_ids[slot];
            if (eid < static_cast<int32_t>(e_start) || eid >= static_cast<int32_t>(e_start + e_count)) {
                if (per_slot_out_f32 != nullptr) per_slot_out_f32[static_cast<size_t>(slot) * D + i] = 0.0f;
                continue;
            }
            float v = w2_tilde[static_cast<size_t>(slot) * D + i];
            if (per_slot_out_f32 != nullptr) per_slot_out_f32[static_cast<size_t>(slot) * D + i] = v;
            sum = fmaf(topk_w[slot], v, sum);
        }
        if (out_bf16 != nullptr) out_bf16[static_cast<size_t>(tok) * D + i] = __float2bfloat16(sum);
        return;
    }
    uint32_t base = blk_idx * B;
    if (base >= D) return;
    float* sbuf = smem;
    float* acc = smem + B;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) acc[i] = 0.0f;
    __syncthreads();
    float inv_sqrt = rsqrtf(static_cast<float>(B));
    for (uint32_t k = 0u; k < K_top; ++k) {
        uint32_t slot = tok * K_top + k;
        int32_t eid = topk_ids[slot];
        if (eid < static_cast<int32_t>(e_start) || eid >= static_cast<int32_t>(e_start + e_count)) {
            if (per_slot_out_f32 != nullptr) {
                float* ps = per_slot_out_f32 + static_cast<size_t>(slot) * D + base;
                for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) ps[i] = 0.0f;
            }
            continue;
        }
        uint32_t le = static_cast<uint32_t>(eid) - e_start;
        ExpertDesc d = descs[le];
        float wt = topk_w[slot];
        const float* src = w2_tilde + static_cast<size_t>(slot) * D + base;
        for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) sbuf[i] = src[i];
        __syncthreads();
        fwht_block_smem(sbuf, B);
        const uint32_t* os = (w2_osigns != nullptr) ? (w2_osigns + d.w2_osigns_off) : nullptr;
        float* ps = (per_slot_out_f32 != nullptr) ? (per_slot_out_f32 + static_cast<size_t>(slot) * D + base) : nullptr;
        for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
            float v = sbuf[i] * inv_sqrt;
            if (os != nullptr) {
                uint32_t gidx = base + i;
                if (((__ldg(os + (gidx >> 5u)) >> (gidx & 31u)) & 1u) != 0u) v = -v;
            }
            if (ps != nullptr) ps[i] = v;
            acc[i] = fmaf(wt, v, acc[i]);
        }
        __syncthreads();
    }
    if (out_bf16 != nullptr) {
        __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(tok) * D + base;
        for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) dst[i] = __float2bfloat16(acc[i]);
    }
}

static __global__ void quant_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

static __global__ void quant_moe_group_slots_kernel(
    const int32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ counts,
    uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ cursor,
    uint32_t* __restrict__ sorted_slots,
    uint32_t slots,
    uint32_t e_start,
    uint32_t e_count) {
    for (uint32_t e = threadIdx.x; e < e_count; e += blockDim.x) counts[e] = 0u;
    __syncthreads();
    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        int32_t eid = topk_ids[s];
        if (eid >= static_cast<int32_t>(e_start) && eid < static_cast<int32_t>(e_start + e_count)) {
            atomicAdd(&counts[static_cast<uint32_t>(eid) - e_start], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t sum = 0u;
        for (uint32_t e = 0u; e < e_count; ++e) {
            offsets[e] = sum;
            cursor[e] = sum;
            sum += counts[e];
        }
        offsets[e_count] = sum;
    }
    __syncthreads();
    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        int32_t eid = topk_ids[s];
        if (eid >= static_cast<int32_t>(e_start) && eid < static_cast<int32_t>(e_start + e_count)) {
            uint32_t pos = atomicAdd(&cursor[static_cast<uint32_t>(eid) - e_start], 1u);
            sorted_slots[pos] = s;
        }
    }
}

template <typename ExpertDesc>
__global__ void quant_nemochonk_moe_mid_h128_parallel_kernel(
    const float* __restrict__ w1_tilde,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ w1_osigns,
    const uint32_t* __restrict__ w2_isigns,
    float* __restrict__ act_rot,
    uint32_t slots,
    uint32_t inter,
    uint32_t e_start,
    uint32_t e_count,
    float clamp_scale) {
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    uint32_t slot = blockIdx.y;
    uint32_t n_blks = inter >> 7u;
    if (n_blk >= n_blks || slot >= slots) return;
    int32_t eid = topk_ids[slot];
    if (eid < static_cast<int32_t>(e_start) || eid >= static_cast<int32_t>(e_start + e_count)) return;
    uint32_t le = static_cast<uint32_t>(eid) - e_start;
    ExpertDesc d = descs[le];
    uint32_t n0 = (n_blk << 7u) + (lane << 2u);
    float4 vv = *reinterpret_cast<const float4*>(w1_tilde + static_cast<size_t>(slot) * inter + n0);
    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
    quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
    if (w1_osigns != nullptr) {
        uint32_t sw = __ldg(w1_osigns + d.w1_osigns_off + (n0 >> 5u));
        uint32_t sh = n0 & 31u;
        if (((sw >> sh) & 1u) != 0u) v0 = -v0;
        if (((sw >> (sh + 1u)) & 1u) != 0u) v1 = -v1;
        if (((sw >> (sh + 2u)) & 1u) != 0u) v2 = -v2;
        if (((sw >> (sh + 3u)) & 1u) != 0u) v3 = -v3;
    }
    auto act_fn = [&](float x) -> float {
        float c = clamp_scale * tanhf(x / clamp_scale);
        float cb = __bfloat162float(__float2bfloat16(c));
        float r = (cb > 0.0f) ? cb : 0.0f;
        return r * r;
    };
    v0 = act_fn(v0);
    v1 = act_fn(v1);
    v2 = act_fn(v2);
    v3 = act_fn(v3);
    if (w2_isigns != nullptr) {
        uint32_t sw = __ldg(w2_isigns + d.w2_isigns_off + (n0 >> 5u));
        uint32_t sh = n0 & 31u;
        if (((sw >> sh) & 1u) != 0u) v0 = -v0;
        if (((sw >> (sh + 1u)) & 1u) != 0u) v1 = -v1;
        if (((sw >> (sh + 2u)) & 1u) != 0u) v2 = -v2;
        if (((sw >> (sh + 3u)) & 1u) != 0u) v3 = -v3;
    }
    quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<float4*>(act_rot + static_cast<size_t>(slot) * inter + n0) = make_float4(v0, v1, v2, v3);
}

template <typename ExpertDesc, bool HasPerSlot>
__global__ void quant_nemochonk_moe_reduce_h128_parallel_kernel(
    const float* __restrict__ w2_tilde,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ w2_osigns,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ per_slot_out_f32,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t e_start,
    uint32_t e_count) {
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    uint32_t tok = blockIdx.y;
    uint32_t n_blks = D >> 7u;
    if (n_blk >= n_blks || tok >= T) return;
    uint32_t n0 = (n_blk << 7u) + (lane << 2u);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t k = 0u; k < K_top; ++k) {
        uint32_t slot = tok * K_top + k;
        int32_t eid = topk_ids[slot];
        if (eid < static_cast<int32_t>(e_start) || eid >= static_cast<int32_t>(e_start + e_count)) {
            if constexpr (HasPerSlot) {
                *reinterpret_cast<float4*>(per_slot_out_f32 + static_cast<size_t>(slot) * D + n0) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            continue;
        }
        uint32_t le = static_cast<uint32_t>(eid) - e_start;
        ExpertDesc d = descs[le];
        float4 vv = *reinterpret_cast<const float4*>(w2_tilde + static_cast<size_t>(slot) * D + n0);
        float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
        quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
        if (w2_osigns != nullptr) {
            uint32_t sw = __ldg(w2_osigns + d.w2_osigns_off + (n0 >> 5u));
            uint32_t sh = n0 & 31u;
            if (((sw >> sh) & 1u) != 0u) v0 = -v0;
            if (((sw >> (sh + 1u)) & 1u) != 0u) v1 = -v1;
            if (((sw >> (sh + 2u)) & 1u) != 0u) v2 = -v2;
            if (((sw >> (sh + 3u)) & 1u) != 0u) v3 = -v3;
        }
        if constexpr (HasPerSlot) {
            *reinterpret_cast<float4*>(per_slot_out_f32 + static_cast<size_t>(slot) * D + n0) = make_float4(v0, v1, v2, v3);
        }
        float wt = topk_w[slot];
        a0 = fmaf(wt, v0, a0);
        a1 = fmaf(wt, v1, a1);
        a2 = fmaf(wt, v2, a2);
        a3 = fmaf(wt, v3, a3);
    }
    if (out_bf16 != nullptr) {
        __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(tok) * D + n0;
        dst[0] = __float2bfloat16(a0);
        dst[1] = __float2bfloat16(a1);
        dst[2] = __float2bfloat16(a2);
        dst[3] = __float2bfloat16(a3);
    }
}

template <typename DecoderDispatcher, typename ExpertDesc, uint32_t WARPS_K, uint32_t TM, bool IsW1>
__global__ void quant_nemochonk_moe_proj_grouped_wk_kernel(
    const float* __restrict__ x_in,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted_slots,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ srow_f16,
    float* __restrict__ y_tilde,
    uint32_t K_top,
    uint32_t N,
    uint32_t K,
    uint32_t e_count) {
    __shared__ float smem[WARPS_K][TM][16];
    uint32_t ti = blockIdx.x;
    uint32_t le = blockIdx.y;
    uint32_t nt_n = N >> 4u;
    uint32_t nt_k = K >> 4u;
    if (ti >= nt_n || le >= e_count) return;
    uint32_t s0 = offsets[le];
    uint32_t s1 = offsets[le + 1u];
    if (s0 >= s1) return;
    ExpertDesc d = descs[le];
    const uint32_t* base_st = streams + (IsW1 ? d.w1_streams_off : d.w2_streams_off);
    const uint64_t srow_off = IsW1 ? d.w1_srow_off : d.w2_srow_off;
    const uint32_t code_idx = IsW1 ? d.w1_code_idx : d.w2_code_idx;
    const float unit = IsW1 ? d.w1_unit : d.w2_unit;
    const float centre = IsW1 ? d.w1_centre : d.w2_centre;
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t lr = lane >> 2u;

    for (uint32_t base = s0; base < s1; base += TM) {
        uint32_t m_cnt = min(TM, s1 - base);
        uint32_t slot_arr[TM];
        const float* xm_ptrs[TM];
        #pragma unroll
        for (uint32_t m = 0u; m < TM; ++m) {
            if (m < m_cnt) {
                uint32_t s = sorted_slots[base + m];
                slot_arr[m] = s;
                uint32_t x_row = IsW1 ? (s / K_top) : s;
                xm_ptrs[m] = x_in + static_cast<size_t>(x_row) * K;
            } else {
                slot_arr[m] = 0u;
                xm_ptrs[m] = x_in;
            }
        }
        float acc0[TM];
        float acc1[TM];
        DecoderDispatcher::template dot_tile_strip_im_multi_wk<WARPS_K, TM>(
            code_idx, base_st, xm_ptrs, m_cnt, ti, nt_n, nt_k, warp_id, lane, centre, acc0, acc1);
        if ((lane & 3u) == 0u) {
            #pragma unroll
            for (uint32_t m = 0u; m < TM; ++m) {
                if (m < m_cnt) {
                    smem[warp_id][m][lr] = acc0[m];
                    smem[warp_id][m][lr + 8u] = acc1[m];
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 16u * m_cnt) {
            uint32_t m = threadIdx.x >> 4u;
            uint32_t r = threadIdx.x & 15u;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < WARPS_K; ++w) sum += smem[w][m][r];
            uint32_t row = (ti << 4u) + r;
            float sr = __half2float(__ushort_as_half(__ldg(srow_f16 + srow_off + row)));
            y_tilde[static_cast<size_t>(slot_arr[m]) * N + row] = sum * unit * sr;
        }
        __syncthreads();
    }
}

static __global__ void quant_moe_gather_x_bf16_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ sorted_slots,
    __nv_bfloat16* __restrict__ x_exp_bf16,
    uint32_t total_local,
    uint32_t K_top,
    uint32_t D) {
    uint32_t idx = blockIdx.y;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_local || c >= D) return;
    uint32_t tok = sorted_slots[idx] / K_top;
    x_exp_bf16[static_cast<size_t>(idx) * D + c] = __float2bfloat16(x_rot[static_cast<size_t>(tok) * D + c]);
}

template <typename ExpertDesc>
__global__ void quant_nemochonk_moe_mid_h128_sorted_bf16_kernel(
    const float* __restrict__ w1_tilde_sorted,
    const uint32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ w1_osigns,
    const uint32_t* __restrict__ w2_isigns,
    __nv_bfloat16* __restrict__ act_rot_sorted_bf16,
    uint32_t total_local,
    uint32_t inter,
    uint32_t e_start,
    float clamp_scale) {
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    uint32_t idx = blockIdx.y;
    uint32_t n_blks = inter >> 7u;
    if (n_blk >= n_blks || idx >= total_local) return;
    uint32_t slot = sorted_slots[idx];
    uint32_t le = static_cast<uint32_t>(topk_ids[slot]) - e_start;
    ExpertDesc d = descs[le];
    uint32_t n0 = (n_blk << 7u) + (lane << 2u);
    float4 vv = *reinterpret_cast<const float4*>(w1_tilde_sorted + static_cast<size_t>(idx) * inter + n0);
    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
    quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
    if (w1_osigns != nullptr) {
        uint32_t sw = __ldg(w1_osigns + d.w1_osigns_off + (n0 >> 5u));
        uint32_t sh = n0 & 31u;
        if (((sw >> sh) & 1u) != 0u) v0 = -v0;
        if (((sw >> (sh + 1u)) & 1u) != 0u) v1 = -v1;
        if (((sw >> (sh + 2u)) & 1u) != 0u) v2 = -v2;
        if (((sw >> (sh + 3u)) & 1u) != 0u) v3 = -v3;
    }
    auto act_fn = [&](float x) -> float {
        float c = clamp_scale * tanhf(x / clamp_scale);
        float cb = __bfloat162float(__float2bfloat16(c));
        float r = (cb > 0.0f) ? cb : 0.0f;
        return r * r;
    };
    v0 = act_fn(v0);
    v1 = act_fn(v1);
    v2 = act_fn(v2);
    v3 = act_fn(v3);
    if (w2_isigns != nullptr) {
        uint32_t sw = __ldg(w2_isigns + d.w2_isigns_off + (n0 >> 5u));
        uint32_t sh = n0 & 31u;
        if (((sw >> sh) & 1u) != 0u) v0 = -v0;
        if (((sw >> (sh + 1u)) & 1u) != 0u) v1 = -v1;
        if (((sw >> (sh + 2u)) & 1u) != 0u) v2 = -v2;
        if (((sw >> (sh + 3u)) & 1u) != 0u) v3 = -v3;
    }
    quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
    __nv_bfloat16* dst = act_rot_sorted_bf16 + static_cast<size_t>(idx) * inter + n0;
    dst[0] = __float2bfloat16(v0);
    dst[1] = __float2bfloat16(v1);
    dst[2] = __float2bfloat16(v2);
    dst[3] = __float2bfloat16(v3);
}

template <typename ExpertDesc>
__global__ void quant_nemochonk_moe_scatter_h128_kernel(
    const float* __restrict__ w2_tilde_sorted,
    const uint32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ w2_osigns,
    float* __restrict__ out_accum_f32,
    uint32_t total_local,
    uint32_t K_top,
    uint32_t D,
    uint32_t e_start) {
    uint32_t warp_id = threadIdx.x >> 5u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_blk = blockIdx.x * (blockDim.x >> 5u) + warp_id;
    uint32_t idx = blockIdx.y;
    uint32_t n_blks = D >> 7u;
    if (n_blk >= n_blks || idx >= total_local) return;
    uint32_t slot = sorted_slots[idx];
    uint32_t le = static_cast<uint32_t>(topk_ids[slot]) - e_start;
    ExpertDesc d = descs[le];
    uint32_t n0 = (n_blk << 7u) + (lane << 2u);
    float4 vv = *reinterpret_cast<const float4*>(w2_tilde_sorted + static_cast<size_t>(idx) * D + n0);
    float v0 = vv.x, v1 = vv.y, v2 = vv.z, v3 = vv.w;
    quant_fwht_warp_128_f4(v0, v1, v2, v3, lane);
    if (w2_osigns != nullptr) {
        uint32_t sw = __ldg(w2_osigns + d.w2_osigns_off + (n0 >> 5u));
        uint32_t sh = n0 & 31u;
        if (((sw >> sh) & 1u) != 0u) v0 = -v0;
        if (((sw >> (sh + 1u)) & 1u) != 0u) v1 = -v1;
        if (((sw >> (sh + 2u)) & 1u) != 0u) v2 = -v2;
        if (((sw >> (sh + 3u)) & 1u) != 0u) v3 = -v3;
    }
    float wt = topk_w[slot];
    float* dst = out_accum_f32 + static_cast<size_t>(slot / K_top) * D + n0;
    atomicAdd(dst + 0u, wt * v0);
    atomicAdd(dst + 1u, wt * v1);
    atomicAdd(dst + 2u, wt * v2);
    atomicAdd(dst + 3u, wt * v3);
}

template <typename DecoderW1, typename DecoderW2, typename ExpertDesc>
inline bool try_nemochonk_moe_cublas_prefill(
    const float* x_rot_scratch,
    const int32_t* topk_ids,
    const float* topk_w,
    const ExpertDesc* descs,
    const uint32_t* w1_streams,
    const uint16_t* w1_srow_f16,
    const uint32_t* w1_osigns,
    const uint32_t* w2_streams,
    const uint16_t* w2_srow_f16,
    const uint32_t* w2_osigns,
    const uint32_t* w2_isigns,
    float* w1_tilde_scratch,
    float* act_rot_scratch,
    float* w2_tilde_scratch,
    __nv_bfloat16* out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t e_start,
    uint32_t e_count,
    float clamp_scale,
    cudaStream_t stream) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return false;
    }
    const uint32_t slots = T * K_top;
    const size_t meta_u32s = static_cast<size_t>(3u * e_count + 1u + slots);
    if (meta_u32s > static_cast<size_t>(slots) * static_cast<size_t>(std::min(D, inter))) return false;
    if (static_cast<size_t>(T) * static_cast<size_t>(D) > static_cast<size_t>(slots) * static_cast<size_t>(inter)) return false;

    auto& cache = fitq2_prefill_cublas_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    cublasHandle_t handle = nullptr;
    __nv_bfloat16* w_buf = nullptr;
    if (!cache.acquire(static_cast<size_t>(inter) * static_cast<size_t>(D), stream, handle, w_buf)) {
        return false;
    }
    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) return false;

    uint32_t* d_counts = reinterpret_cast<uint32_t*>(act_rot_scratch);
    uint32_t* d_offsets = d_counts + e_count;
    uint32_t* d_cursor = d_offsets + (e_count + 1u);
    uint32_t* d_sorted = d_cursor + e_count;
    quant_moe_group_slots_kernel<<<1u, 256u, 0, stream>>>(
        topk_ids, d_counts, d_offsets, d_cursor, d_sorted, slots, e_start, e_count);

    std::vector<uint32_t> h_offsets(e_count + 1u);
    std::vector<ExpertDesc> h_descs(e_count);
    if (cudaMemcpyAsync(h_offsets.data(), d_offsets, (e_count + 1u) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(h_descs.data(), descs, e_count * sizeof(ExpertDesc), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

    const uint32_t total_local = h_offsets[e_count];
    if (total_local == 0u) {
        cudaMemsetAsync(out_bf16, 0, static_cast<size_t>(T) * D * sizeof(__nv_bfloat16), stream);
        return true;
    }

    __nv_bfloat16* x_exp_bf16 = reinterpret_cast<__nv_bfloat16*>(w2_tilde_scratch);
    {
        dim3 g((D + 255u) >> 8u, total_local, 1u);
        quant_moe_gather_x_bf16_kernel<<<g, 256u, 0, stream>>>(
            x_rot_scratch, d_sorted, x_exp_bf16, total_local, K_top, D);
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const uint32_t nt_inter = inter >> 4u;
    const uint32_t nt_d = D >> 4u;
    for (uint32_t le = 0u; le < e_count; ++le) {
        const uint32_t off = h_offsets[le];
        const uint32_t cnt = h_offsets[le + 1u] - off;
        if (cnt == 0u) continue;
        const ExpertDesc& d = h_descs[le];
        dim3 dg((nt_inter + 3u) >> 2u, nt_d, 1u);
        quant_linear_im_dequant_bf16_kernel<DecoderW1><<<dg, 128u, 0, stream>>>(
            w1_streams + d.w1_streams_off, w1_srow_f16 + d.w1_srow_off, w_buf,
            0u, nt_inter, nt_inter, nt_d, D, d.w1_unit, d.w1_centre);
        if (cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(inter), static_cast<int>(cnt), static_cast<int>(D),
                &alpha,
                w_buf, CUDA_R_16BF, static_cast<int>(D),
                x_exp_bf16 + static_cast<size_t>(off) * D, CUDA_R_16BF, static_cast<int>(D),
                &beta,
                w1_tilde_scratch + static_cast<size_t>(off) * inter, CUDA_R_32F, static_cast<int>(inter),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            cache.mark_done(stream);
            return false;
        }
    }

    const size_t sorted_bytes = ((meta_u32s * sizeof(uint32_t)) + 255u) & ~static_cast<size_t>(255u);
    const size_t act_bf16_bytes = static_cast<size_t>(total_local) * inter * sizeof(__nv_bfloat16);
    if (sorted_bytes + act_bf16_bytes > static_cast<size_t>(slots) * inter * sizeof(float)) {
        cache.mark_done(stream);
        return false;
    }
    __nv_bfloat16* act_rot_sorted_bf16 = reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<uint8_t*>(act_rot_scratch) + sorted_bytes);
    {
        dim3 mg(((inter >> 7u) + 3u) >> 2u, total_local, 1u);
        quant_nemochonk_moe_mid_h128_sorted_bf16_kernel<ExpertDesc><<<mg, 128u, 0, stream>>>(
            w1_tilde_scratch, d_sorted, topk_ids, descs, w1_osigns, w2_isigns,
            act_rot_sorted_bf16, total_local, inter, e_start, clamp_scale);
    }

    for (uint32_t le = 0u; le < e_count; ++le) {
        const uint32_t off = h_offsets[le];
        const uint32_t cnt = h_offsets[le + 1u] - off;
        if (cnt == 0u) continue;
        const ExpertDesc& d = h_descs[le];
        dim3 dg((nt_d + 3u) >> 2u, nt_inter, 1u);
        quant_linear_im_dequant_bf16_kernel<DecoderW2><<<dg, 128u, 0, stream>>>(
            w2_streams + d.w2_streams_off, w2_srow_f16 + d.w2_srow_off, w_buf,
            0u, nt_d, nt_d, nt_inter, inter, d.w2_unit, d.w2_centre);
        if (cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                static_cast<int>(D), static_cast<int>(cnt), static_cast<int>(inter),
                &alpha,
                w_buf, CUDA_R_16BF, static_cast<int>(inter),
                act_rot_sorted_bf16 + static_cast<size_t>(off) * inter, CUDA_R_16BF, static_cast<int>(inter),
                &beta,
                w2_tilde_scratch + static_cast<size_t>(off) * D, CUDA_R_32F, static_cast<int>(D),
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            cache.mark_done(stream);
            return false;
        }
    }

    cache.mark_done(stream);
    float* out_acc = w1_tilde_scratch;
    cudaMemsetAsync(out_acc, 0, static_cast<size_t>(T) * D * sizeof(float), stream);
    {
        dim3 sg(((D >> 7u) + 3u) >> 2u, total_local, 1u);
        quant_nemochonk_moe_scatter_h128_kernel<ExpertDesc><<<sg, 128u, 0, stream>>>(
            w2_tilde_scratch, d_sorted, topk_ids, topk_w, descs, w2_osigns,
            out_acc, total_local, K_top, D, e_start);
    }
    const size_t total = static_cast<size_t>(T) * D;
    quant_f32_to_bf16_kernel<<<static_cast<uint32_t>((total + 255u) >> 8u), 256u, 0, stream>>>(
        out_acc, out_bf16, total);
    return true;
}

/** Policy-based NemoChonk FITQ 2.0 MoE launcher with clamped ReLU^2 and TP expert filtering. */
template <typename DecoderDispatcher, typename ExpertDesc>
struct QuantNemoChonkMoE {
    static void launch_bf16(
        const __nv_bfloat16* x_bf16,
        const int32_t* topk_ids,
        const float* topk_w,
        const ExpertDesc* descs,
        const uint32_t* w1_streams,
        const uint16_t* w1_srow_f16,
        const uint32_t* w1_osigns,
        const uint32_t* w1_isigns,
        const uint32_t* w2_streams,
        const uint16_t* w2_srow_f16,
        const uint32_t* w2_osigns,
        const uint32_t* w2_isigns,
        float* x_rot_scratch,
        float* w1_tilde_scratch,
        float* act_rot_scratch,
        float* w2_tilde_scratch,
        __nv_bfloat16* out_bf16,
        float* per_slot_out_f32,
        uint32_t T,
        uint32_t K_top,
        uint32_t D,
        uint32_t inter,
        uint32_t e_start,
        uint32_t e_count,
        uint32_t w1_rot_in,
        uint32_t w1_rot_out,
        uint32_t w2_rot_in,
        uint32_t w2_rot_out,
        float clamp_scale,
        cudaStream_t stream,
        int uniform_w1_code = -1,
        int uniform_w2_code = -1) {
        if (T == 0u || K_top == 0u) return;
        const uint32_t slots = T * K_top;

        launch_fwht_rot<true, false, false>(
            x_bf16, w1_isigns, x_rot_scratch, T, D, std::max(1u, w1_rot_in), stream);

        if (w1_rot_out == 128u && w2_rot_in == 128u && w2_rot_out == 128u &&
            (inter & 127u) == 0u && (D & 127u) == 0u) {
            if (T >= 32u && per_slot_out_f32 == nullptr && out_bf16 != nullptr && e_count > 0u &&
                uniform_w1_code == 9 && uniform_w2_code == 9) {
                if (try_nemochonk_moe_cublas_prefill<Fitq2TrellisDecoder<9u>, Fitq2TrellisDecoder<9u>, ExpertDesc>(
                        x_rot_scratch, topk_ids, topk_w, descs,
                        w1_streams, w1_srow_f16, w1_osigns,
                        w2_streams, w2_srow_f16, w2_osigns, w2_isigns,
                        w1_tilde_scratch, act_rot_scratch, w2_tilde_scratch, out_bf16,
                        T, K_top, D, inter, e_start, e_count, clamp_scale, stream)) {
                    return;
                }
            }
            if (T >= 8u && per_slot_out_f32 == nullptr && out_bf16 != nullptr && e_count > 0u &&
                static_cast<size_t>(3u * e_count + 1u + slots) <= static_cast<size_t>(slots) * static_cast<size_t>(std::min(D, inter))) {
                uint32_t* d_counts = reinterpret_cast<uint32_t*>(w2_tilde_scratch);
                uint32_t* d_offsets = d_counts + e_count;
                uint32_t* d_cursor = d_offsets + (e_count + 1u);
                uint32_t* d_sorted = d_cursor + e_count;
                quant_moe_group_slots_kernel<<<1u, 256u, 0, stream>>>(
                    topk_ids, d_counts, d_offsets, d_cursor, d_sorted, slots, e_start, e_count);
                dim3 w1_grid(inter >> 4u, e_count, 1u);
                if (uniform_w1_code == 9) {
                    quant_nemochonk_moe_proj_grouped_wk_kernel<Fitq2SingleCodeDispatcher<Fitq2TrellisDecoder<9u>>, ExpertDesc, 4u, 8u, true><<<w1_grid, 128u, 0, stream>>>(
                        x_rot_scratch, d_offsets, d_sorted, descs, w1_streams, w1_srow_f16,
                        w1_tilde_scratch, K_top, inter, D, e_count);
                } else {
                    quant_nemochonk_moe_proj_grouped_wk_kernel<DecoderDispatcher, ExpertDesc, 4u, 8u, true><<<w1_grid, 128u, 0, stream>>>(
                        x_rot_scratch, d_offsets, d_sorted, descs, w1_streams, w1_srow_f16,
                        w1_tilde_scratch, K_top, inter, D, e_count);
                }
                dim3 mid_grid(((inter >> 7u) + 3u) >> 2u, slots, 1u);
                quant_nemochonk_moe_mid_h128_parallel_kernel<ExpertDesc><<<mid_grid, 128u, 0, stream>>>(
                    w1_tilde_scratch, topk_ids, descs, w1_osigns, w2_isigns,
                    act_rot_scratch, slots, inter, e_start, e_count, clamp_scale);
                uint32_t* d_counts2 = reinterpret_cast<uint32_t*>(w1_tilde_scratch);
                uint32_t* d_offsets2 = d_counts2 + e_count;
                uint32_t* d_cursor2 = d_offsets2 + (e_count + 1u);
                uint32_t* d_sorted2 = d_cursor2 + e_count;
                quant_moe_group_slots_kernel<<<1u, 256u, 0, stream>>>(
                    topk_ids, d_counts2, d_offsets2, d_cursor2, d_sorted2, slots, e_start, e_count);
                dim3 w2_grid(D >> 4u, e_count, 1u);
                if (uniform_w2_code == 9) {
                    quant_nemochonk_moe_proj_grouped_wk_kernel<Fitq2SingleCodeDispatcher<Fitq2TrellisDecoder<9u>>, ExpertDesc, 4u, 8u, false><<<w2_grid, 128u, 0, stream>>>(
                        act_rot_scratch, d_offsets2, d_sorted2, descs, w2_streams, w2_srow_f16,
                        w2_tilde_scratch, K_top, D, inter, e_count);
                } else {
                    quant_nemochonk_moe_proj_grouped_wk_kernel<DecoderDispatcher, ExpertDesc, 4u, 8u, false><<<w2_grid, 128u, 0, stream>>>(
                        act_rot_scratch, d_offsets2, d_sorted2, descs, w2_streams, w2_srow_f16,
                        w2_tilde_scratch, K_top, D, inter, e_count);
                }
                dim3 red_grid(((D >> 7u) + 3u) >> 2u, T, 1u);
                quant_nemochonk_moe_reduce_h128_parallel_kernel<ExpertDesc, false><<<red_grid, 128u, 0, stream>>>(
                    w2_tilde_scratch, topk_ids, topk_w, descs, w2_osigns, out_bf16, nullptr,
                    T, K_top, D, e_start, e_count);
                return;
            }
            dim3 w1_grid(inter >> 4u, slots, 1u);
            if (uniform_w1_code == 9) {
                quant_nemochonk_moe_proj_tiled_kernel<Fitq2SingleCodeDispatcher<Fitq2TrellisDecoder<9u>>, ExpertDesc, 4u, true><<<w1_grid, 128u, 0, stream>>>(
                    x_rot_scratch, topk_ids, descs, w1_streams, w1_srow_f16,
                    w1_tilde_scratch, slots, K_top, inter, D, e_start, e_count);
            } else {
                quant_nemochonk_moe_proj_tiled_kernel<DecoderDispatcher, ExpertDesc, 4u, true><<<w1_grid, 128u, 0, stream>>>(
                    x_rot_scratch, topk_ids, descs, w1_streams, w1_srow_f16,
                    w1_tilde_scratch, slots, K_top, inter, D, e_start, e_count);
            }
            dim3 mid_grid(((inter >> 7u) + 3u) >> 2u, slots, 1u);
            quant_nemochonk_moe_mid_h128_parallel_kernel<ExpertDesc><<<mid_grid, 128u, 0, stream>>>(
                w1_tilde_scratch, topk_ids, descs, w1_osigns, w2_isigns,
                act_rot_scratch, slots, inter, e_start, e_count, clamp_scale);
            dim3 w2_grid(D >> 4u, slots, 1u);
            if (uniform_w2_code == 9) {
                quant_nemochonk_moe_proj_tiled_kernel<Fitq2SingleCodeDispatcher<Fitq2TrellisDecoder<9u>>, ExpertDesc, 8u, false><<<w2_grid, 256u, 0, stream>>>(
                    act_rot_scratch, topk_ids, descs, w2_streams, w2_srow_f16,
                    w2_tilde_scratch, slots, K_top, D, inter, e_start, e_count);
            } else {
                quant_nemochonk_moe_proj_tiled_kernel<DecoderDispatcher, ExpertDesc, 8u, false><<<w2_grid, 256u, 0, stream>>>(
                    act_rot_scratch, topk_ids, descs, w2_streams, w2_srow_f16,
                    w2_tilde_scratch, slots, K_top, D, inter, e_start, e_count);
            }
            dim3 red_grid(((D >> 7u) + 3u) >> 2u, T, 1u);
            if (per_slot_out_f32 != nullptr) {
                quant_nemochonk_moe_reduce_h128_parallel_kernel<ExpertDesc, true><<<red_grid, 128u, 0, stream>>>(
                    w2_tilde_scratch, topk_ids, topk_w, descs, w2_osigns, out_bf16, per_slot_out_f32,
                    T, K_top, D, e_start, e_count);
            } else {
                quant_nemochonk_moe_reduce_h128_parallel_kernel<ExpertDesc, false><<<red_grid, 128u, 0, stream>>>(
                    w2_tilde_scratch, topk_ids, topk_w, descs, w2_osigns, out_bf16, nullptr,
                    T, K_top, D, e_start, e_count);
            }
            return;
        }

        {
            dim3 w1_grid(inter >> 4u, slots, 1u);
            quant_nemochonk_moe_proj_tiled_kernel<DecoderDispatcher, ExpertDesc, 4u, true><<<w1_grid, 128u, 0, stream>>>(
                x_rot_scratch, topk_ids, descs, w1_streams, w1_srow_f16,
                w1_tilde_scratch, slots, K_top, inter, D, e_start, e_count);
            quant_nemochonk_moe_mid_kernel<ExpertDesc><<<slots, 256u, static_cast<size_t>(inter) * sizeof(float), stream>>>(
                w1_tilde_scratch, topk_ids, descs, w1_osigns, w2_isigns,
                act_rot_scratch, slots, inter, e_start, e_count, w1_rot_out, w2_rot_in, clamp_scale);
        }

        {
            dim3 w2_grid(D >> 4u, slots, 1u);
            quant_nemochonk_moe_proj_tiled_kernel<DecoderDispatcher, ExpertDesc, 4u, false><<<w2_grid, 128u, 0, stream>>>(
                act_rot_scratch, topk_ids, descs, w2_streams, w2_srow_f16,
                w2_tilde_scratch, slots, K_top, D, inter, e_start, e_count);
        }

        const uint32_t brout = std::max(1u, w2_rot_out);
        if (brout <= 1u) {
            dim3 grid((D + 255u) / 256u, T, 1u);
            quant_nemochonk_moe_reduce_kernel<ExpertDesc><<<grid, 256u, 0, stream>>>(
                w2_tilde_scratch, topk_ids, topk_w, descs, w2_osigns, out_bf16, per_slot_out_f32,
                T, K_top, D, e_start, e_count, 1u);
        } else {
            dim3 grid(D / brout, T, 1u);
            uint32_t threads = std::min<uint32_t>(std::max<uint32_t>(brout >> 1u, 32u), 256u);
            quant_nemochonk_moe_reduce_kernel<ExpertDesc>
                <<<grid, threads, static_cast<size_t>(brout * 2u) * sizeof(float), stream>>>(
                    w2_tilde_scratch, topk_ids, topk_w, descs, w2_osigns, out_bf16, per_slot_out_f32,
                    T, K_top, D, e_start, e_count, brout);
        }
    }
};

/** View over a `compressed-tensors` `pack-quantized` symmetric INT4 weight matrix `[rows, cols]`. */
struct CtInt4PackedWeightView {
    const uint32_t* packed = nullptr;
    const __nv_bfloat16* scale = nullptr;
    int rows = 0;
    int cols = 0;
    int group_size = 128;
};

/** Reusable warp-cooperative `compressed-tensors` symmetric INT4 group-128 decoder for `quant_skeleton`. */
struct CtInt4Group128Decoder {
    /** Computes the unscaled dot product of 16 packed symmetric INT4 weights (`uint2`) against 16 BF16 activations. */
    __device__ __forceinline__ static float dot16_pair_bf16(uint2 p2, const __nv_bfloat16* x16) {
        const float4 xa = *reinterpret_cast<const float4*>(x16);
        const float4 xb = *reinterpret_cast<const float4*>(x16 + 8);
        const __nv_bfloat162* xpa = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xb);
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xpa[i]);
            const float q0 = static_cast<float>(static_cast<int>((p2.x >> (8 * i)) & 0xFu) - 8);
            const float q1 = static_cast<float>(static_cast<int>((p2.x >> (8 * i + 4)) & 0xFu) - 8);
            acc = fmaf(q0, xf.x, fmaf(q1, xf.y, acc));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xpb[i]);
            const float q0 = static_cast<float>(static_cast<int>((p2.y >> (8 * i)) & 0xFu) - 8);
            const float q1 = static_cast<float>(static_cast<int>((p2.y >> (8 * i + 4)) & 0xFu) - 8);
            acc = fmaf(q0, xf.x, fmaf(q1, xf.y, acc));
        }
        return acc;
    }

    /** Computes one warp-reduced INT4 group-scaled row dot product against SMEM-resident BF16 activations. */
    __device__ __forceinline__ static float dot_row_warp_bf16(
        const uint32_t* __restrict__ w_row,
        const __nv_bfloat16* __restrict__ s_row,
        const __nv_bfloat16* __restrict__ s_x,
        int k_words,
        int group_size,
        int lane) {
        float acc = 0.0f;
        const bool g128 = (group_size == 128);
        for (int w = lane * 2; w < k_words; w += 64) {
            const int col = w << 3;
            const int grp = g128 ? (col >> 7) : (col / group_size);
            const float sc = __bfloat162float(s_row[grp]);
            const uint2 p2 = *reinterpret_cast<const uint2*>(w_row + w);
            acc = fmaf(dot16_pair_bf16(p2, s_x + col), sc, acc);
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
        return acc;
    }

    /** Computes warp-reduced paired gate and up INT4 group-scaled row dot products sharing one activation vector in registers. */
    __device__ __forceinline__ static void dot_gate_up_row_warp_bf16(
        const uint32_t* __restrict__ wg_row,
        const uint32_t* __restrict__ wu_row,
        const __nv_bfloat16* __restrict__ sg_row,
        const __nv_bfloat16* __restrict__ su_row,
        const __nv_bfloat16* __restrict__ s_x,
        int k_words,
        int group_size,
        int lane,
        float& g_out,
        float& u_out) {
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        const bool g128 = (group_size == 128);
        for (int w = lane * 2; w < k_words; w += 64) {
            const int col = w << 3;
            const int grp = g128 ? (col >> 7) : (col / group_size);
            const float sc_g = __bfloat162float(sg_row[grp]);
            const float sc_u = __bfloat162float(su_row[grp]);
            const uint2 pg2 = *reinterpret_cast<const uint2*>(wg_row + w);
            const uint2 pu2 = *reinterpret_cast<const uint2*>(wu_row + w);
            const float4 xa = *reinterpret_cast<const float4*>(s_x + col);
            const float4 xb = *reinterpret_cast<const float4*>(s_x + col + 8);
            const __nv_bfloat162* xpa = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float gs = 0.0f;
            float us = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __bfloat1622float2(xpa[i]);
                gs = fmaf(static_cast<float>(static_cast<int>((pg2.x >> (8 * i)) & 0xFu) - 8), xf.x,
                     fmaf(static_cast<float>(static_cast<int>((pg2.x >> (8 * i + 4)) & 0xFu) - 8), xf.y, gs));
                us = fmaf(static_cast<float>(static_cast<int>((pu2.x >> (8 * i)) & 0xFu) - 8), xf.x,
                     fmaf(static_cast<float>(static_cast<int>((pu2.x >> (8 * i + 4)) & 0xFu) - 8), xf.y, us));
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xf = __bfloat1622float2(xpb[i]);
                gs = fmaf(static_cast<float>(static_cast<int>((pg2.y >> (8 * i)) & 0xFu) - 8), xf.x,
                     fmaf(static_cast<float>(static_cast<int>((pg2.y >> (8 * i + 4)) & 0xFu) - 8), xf.y, gs));
                us = fmaf(static_cast<float>(static_cast<int>((pu2.y >> (8 * i)) & 0xFu) - 8), xf.x,
                     fmaf(static_cast<float>(static_cast<int>((pu2.y >> (8 * i + 4)) & 0xFu) - 8), xf.y, us));
            }
            g_acc = fmaf(gs, sc_g, g_acc);
            u_acc = fmaf(us, sc_u, u_acc);
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            g_acc += __shfl_xor_sync(0xFFFFFFFFu, g_acc, mask);
            u_acc += __shfl_xor_sync(0xFFFFFFFFu, u_acc, mask);
        }
        g_out = g_acc;
        u_out = u_acc;
    }
};

}
}
#endif
