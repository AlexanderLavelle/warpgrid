#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>

namespace ink {
namespace rocm_quant {

static constexpr float kInvSqrt128 = 0.08838834764831845f;
static constexpr float kInvSqrt256 = 0.0625f;

__device__ __forceinline__ bool read_sign_bit(const uint32_t* sign_bits, uint32_t idx) {
    return sign_bits != nullptr && (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u);
}

__device__ __forceinline__ void wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_wave_barrier();
#endif
}

__device__ __forceinline__ void fwht_wave32_4x(float& v0, float& v1, float& v2, float& v3) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v2 = a0 - a2;
    v1 = a1 + a3;
    v3 = a1 - a3;
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1u) {
        float o0 = __shfl_xor(v0, static_cast<int>(d), 32);
        float o1 = __shfl_xor(v1, static_cast<int>(d), 32);
        float o2 = __shfl_xor(v2, static_cast<int>(d), 32);
        float o3 = __shfl_xor(v3, static_cast<int>(d), 32);
        bool hi = ((lane & d) != 0u);
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
}

__device__ __forceinline__ void fwht_sbuf_inplace(float* sbuf, uint32_t B) {
    const uint32_t tid = threadIdx.x;
    const uint32_t nthreads = blockDim.x;
    if (B >= 128u && (nthreads & 31u) == 0u) {
        const uint32_t n_subwaves = nthreads >> 5u;
        const uint32_t sw = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t n_chunks = B >> 7u;
        for (uint32_t c = sw; c < n_chunks; c += n_subwaves) {
            uint32_t off = (c << 7u) + (lane << 2u);
            float v0 = sbuf[off + 0u];
            float v1 = sbuf[off + 1u];
            float v2 = sbuf[off + 2u];
            float v3 = sbuf[off + 3u];
            fwht_wave32_4x(v0, v1, v2, v3);
            sbuf[off + 0u] = v0;
            sbuf[off + 1u] = v1;
            sbuf[off + 2u] = v2;
            sbuf[off + 3u] = v3;
        }
        __syncthreads();
        const uint32_t half_b = B >> 1u;
        for (uint32_t stage = 7u; (1u << stage) < B; ++stage) {
            const uint32_t h = 1u << stage;
            const uint32_t mask = h - 1u;
            for (uint32_t pair = tid; pair < half_b; pair += nthreads) {
                uint32_t j = ((pair & ~mask) << 1u) | (pair & mask);
                float a = sbuf[j];
                float b = sbuf[j + h];
                sbuf[j] = a + b;
                sbuf[j + h] = a - b;
            }
            __syncthreads();
        }
        return;
    }
    const uint32_t half_b = B >> 1u;
    for (uint32_t stage = 0u; (1u << stage) < B; ++stage) {
        const uint32_t h = 1u << stage;
        const uint32_t mask = h - 1u;
        for (uint32_t pair = tid; pair < half_b; pair += nthreads) {
            uint32_t j = ((pair & ~mask) << 1u) | (pair & mask);
            float a = sbuf[j];
            float b = sbuf[j + h];
            sbuf[j] = a + b;
            sbuf[j + h] = a - b;
        }
        __syncthreads();
    }
}

static __global__ void fwht_rot_f32_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ sign_bits,
    float* __restrict__ y,
    uint32_t M,
    uint32_t D,
    uint32_t B,
    uint32_t is_inv) {
    extern __shared__ float sbuf[];
    const uint32_t blk_idx = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t base = blk_idx * B;
    if (m >= M || base >= D) return;
    const float* xrow = x + static_cast<size_t>(m) * D + base;
    float* yrow = y + static_cast<size_t>(m) * D + base;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        float v = xrow[i];
        if (is_inv == 0u && read_sign_bit(sign_bits, base + i)) v = -v;
        sbuf[i] = v;
    }
    __syncthreads();
    fwht_sbuf_inplace(sbuf, B);
    const float inv_sqrt = rsqrtf(static_cast<float>(B));
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        float v = sbuf[i] * inv_sqrt;
        if (is_inv != 0u && read_sign_bit(sign_bits, base + i)) v = -v;
        yrow[i] = v;
    }
}

static __global__ void fwht_rot_bf16_to_f32_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ sign_bits,
    float* __restrict__ y,
    uint32_t M,
    uint32_t D,
    uint32_t B) {
    extern __shared__ float sbuf[];
    const uint32_t blk_idx = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t base = blk_idx * B;
    if (m >= M || base >= D) return;
    const __hip_bfloat16* xrow = x + static_cast<size_t>(m) * D + base;
    float* yrow = y + static_cast<size_t>(m) * D + base;
    if (B <= 1u) {
        const uint32_t count = D - base;
        for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
            float v = __bfloat162float(xrow[i]);
            if (read_sign_bit(sign_bits, base + i)) v = -v;
            yrow[i] = v;
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        float v = __bfloat162float(xrow[i]);
        if (read_sign_bit(sign_bits, base + i)) v = -v;
        sbuf[i] = v;
    }
    __syncthreads();
    fwht_sbuf_inplace(sbuf, B);
    const float inv_sqrt = rsqrtf(static_cast<float>(B));
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        yrow[i] = sbuf[i] * inv_sqrt;
    }
}

static __global__ void fwht_rot_f32_to_out_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ sign_bits,
    __hip_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t M,
    uint32_t D,
    uint32_t B) {
    extern __shared__ float sbuf[];
    const uint32_t blk_idx = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t base = blk_idx * B;
    if (m >= M || base >= D) return;
    const size_t off = static_cast<size_t>(m) * D + base;
    if (B <= 1u) {
        const uint32_t count = D - base;
        for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
            float v = x[off + i];
            if (read_sign_bit(sign_bits, base + i)) v = -v;
            if (y_f32 != nullptr) y_f32[off + i] = v;
            else y_bf16[off + i] = __float2bfloat16(v);
        }
        return;
    }
    if (B == 128u && blockDim.x == 32u) {
        const uint32_t lane = threadIdx.x;
        const uint32_t i0 = lane << 2u;
        float4 xv = *reinterpret_cast<const float4*>(x + off + i0);
        float v0 = xv.x;
        float v1 = xv.y;
        float v2 = xv.z;
        float v3 = xv.w;
        fwht_wave32_4x(v0, v1, v2, v3);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        if (sign_bits != nullptr) {
            if (read_sign_bit(sign_bits, base + i0 + 0u)) v0 = -v0;
            if (read_sign_bit(sign_bits, base + i0 + 1u)) v1 = -v1;
            if (read_sign_bit(sign_bits, base + i0 + 2u)) v2 = -v2;
            if (read_sign_bit(sign_bits, base + i0 + 3u)) v3 = -v3;
        }
        if (y_f32 != nullptr) {
            *reinterpret_cast<float4*>(y_f32 + off + i0) = make_float4(v0, v1, v2, v3);
        } else {
            y_bf16[off + i0 + 0u] = __float2bfloat16(v0);
            y_bf16[off + i0 + 1u] = __float2bfloat16(v1);
            y_bf16[off + i0 + 2u] = __float2bfloat16(v2);
            y_bf16[off + i0 + 3u] = __float2bfloat16(v3);
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) sbuf[i] = x[off + i];
    __syncthreads();
    fwht_sbuf_inplace(sbuf, B);
    const float inv_sqrt = rsqrtf(static_cast<float>(B));
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
        float v = sbuf[i] * inv_sqrt;
        if (read_sign_bit(sign_bits, base + i)) v = -v;
        if (y_f32 != nullptr) y_f32[off + i] = v;
        else y_bf16[off + i] = __float2bfloat16(v);
    }
}

static __global__ void quant_moe_weighted_sum_bf16_kernel(
    const float* __restrict__ dn_rot,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    __hip_bfloat16* __restrict__ out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D) {
    const uint32_t idx = (blockIdx.x * blockDim.x + threadIdx.x) << 2u;
    const uint32_t tok = blockIdx.y;
    if (tok >= T || idx >= D) return;
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    const uint32_t slot_base = tok * K_top;
    for (uint32_t k = 0u; k < K_top; ++k) {
        const uint32_t slot = slot_base + k;
        if (topk_ids[slot] < 0) continue;
        const float wt = topk_w[slot];
        const float4 v = *reinterpret_cast<const float4*>(dn_rot + static_cast<size_t>(slot) * D + idx);
        s0 = fmaf(wt, v.x, s0);
        s1 = fmaf(wt, v.y, s1);
        s2 = fmaf(wt, v.z, s2);
        s3 = fmaf(wt, v.w, s3);
    }
    __hip_bfloat16* dst = out_bf16 + static_cast<size_t>(tok) * D + idx;
    dst[0] = __float2bfloat16(s0);
    dst[1] = __float2bfloat16(s1);
    dst[2] = __float2bfloat16(s2);
    dst[3] = __float2bfloat16(s3);
}

template <uint32_t kWords>
__device__ __forceinline__ void load_tile_words_wave32(
    uint32_t* __restrict__ s_dst,
    const uint32_t* __restrict__ g_src,
    uint32_t lane) {
    constexpr uint32_t kVec4 = kWords >> 2u;
    if (lane < kVec4) {
        reinterpret_cast<uint4*>(s_dst)[lane] = reinterpret_cast<const uint4*>(g_src)[lane];
    }
    constexpr uint32_t kTailStart = kVec4 << 2u;
    if constexpr (kTailStart < kWords) {
        if (lane < (kWords - kTailStart)) {
            s_dst[kTailStart + lane] = g_src[kTailStart + lane];
        }
    }
}

template <typename Decoder>
struct Tile16BatchConfig {
    static constexpr uint32_t kW = Decoder::kTileWords;
    static constexpr uint32_t kVec4 = kW >> 2u;
    static constexpr bool kAligned4 = ((kVec4 << 2u) == kW);
    static constexpr uint32_t kBatch =
        (kAligned4 && kVec4 > 0u && kVec4 <= 8u) ? 4u :
        ((kAligned4 && kVec4 > 8u && kVec4 <= 16u) ? 2u : 1u);
    static constexpr uint32_t kLdsWords = kW * kBatch;
};

template <typename Decoder>
__device__ __forceinline__ void tile16_dot_range_wave32(
    const float* __restrict__ xm,
    const uint32_t* __restrict__ base_st,
    uint32_t* __restrict__ s_tw,
    uint32_t ti,
    uint32_t nt_k,
    uint32_t tj_start,
    uint32_t tj_end,
    uint32_t lane,
    float centre,
    float& acc0,
    float& acc1) {
    constexpr uint32_t kW = Decoder::kTileWords;
    constexpr uint32_t kVec4 = kW >> 2u;
    constexpr uint32_t kBatch = Tile16BatchConfig<Decoder>::kBatch;
    constexpr uint32_t kBatchVec4 = kBatch * kVec4;
    const uint32_t lc = (lane & 3u) << 2u;
    const typename Decoder::StepState st0 = Decoder::prepare(lane);
    const typename Decoder::StepState st1 = Decoder::prepare(lane + 32u);
    const size_t tile_base = static_cast<size_t>(ti) * nt_k;
    acc0 = 0.0f;
    acc1 = 0.0f;
    float sum_x = 0.0f;
    if (tj_start >= tj_end) return;

    if constexpr (kBatch > 1u) {
        uint32_t tj = tj_start;
        const uint32_t tj_vec_end = tj_start + ((tj_end - tj_start) & ~(kBatch - 1u));
        if (tj < tj_vec_end) {
            uint4 pref = (lane < kBatchVec4)
                ? reinterpret_cast<const uint4*>(base_st + (tile_base + tj) * kW)[lane]
                : make_uint4(0u, 0u, 0u, 0u);
            for (; tj < tj_vec_end; tj += kBatch) {
                if (lane < kBatchVec4) reinterpret_cast<uint4*>(s_tw)[lane] = pref;
                if (lane < kBatchVec4 && (tj + kBatch) < tj_vec_end) {
                    pref = reinterpret_cast<const uint4*>(base_st + (tile_base + tj + kBatch) * kW)[lane];
                }
                wave_lds_fence();
#pragma unroll
                for (uint32_t b = 0u; b < kBatch; ++b) {
                    const uint32_t* tw_b = s_tw + b * kW;
                    const float4 xv = *reinterpret_cast<const float4*>(xm + ((tj + b) << 4u) + lc);
                    const uint32_t r0 = Decoder::decode4_u8(tw_b, st0);
                    const uint32_t r1 = Decoder::decode4_u8(tw_b, st1);
                    sum_x += (xv.x + xv.y) + (xv.z + xv.w);
                    acc0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, acc0);
                    acc0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, acc0);
                    acc0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, acc0);
                    acc0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, acc0);
                    acc1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, acc1);
                    acc1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, acc1);
                    acc1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, acc1);
                    acc1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, acc1);
                }
                wave_lds_fence();
            }
        }
        for (; tj < tj_end; ++tj) {
            load_tile_words_wave32<kW>(s_tw, base_st + (tile_base + tj) * kW, lane);
            wave_lds_fence();
            const float4 xv = *reinterpret_cast<const float4*>(xm + (tj << 4u) + lc);
            const uint32_t r0 = Decoder::decode4_u8(s_tw, st0);
            const uint32_t r1 = Decoder::decode4_u8(s_tw, st1);
            sum_x += (xv.x + xv.y) + (xv.z + xv.w);
            acc0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, acc0);
            acc1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, acc1);
            wave_lds_fence();
        }
    } else {
        for (uint32_t tj = tj_start; tj < tj_end; ++tj) {
            load_tile_words_wave32<kW>(s_tw, base_st + (tile_base + tj) * kW, lane);
            wave_lds_fence();
            const float4 xv = *reinterpret_cast<const float4*>(xm + (tj << 4u) + lc);
            const uint32_t r0 = Decoder::decode4_u8(s_tw, st0);
            const uint32_t r1 = Decoder::decode4_u8(s_tw, st1);
            sum_x += (xv.x + xv.y) + (xv.z + xv.w);
            acc0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, acc0);
            acc0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, acc0);
            acc1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, acc1);
            acc1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, acc1);
            wave_lds_fence();
        }
    }
    acc0 = fmaf(-centre, sum_x, acc0);
    acc1 = fmaf(-centre, sum_x, acc1);
    acc0 += __shfl_xor(acc0, 1, 4);
    acc0 += __shfl_xor(acc0, 2, 4);
    acc1 += __shfl_xor(acc1, 1, 4);
    acc1 += __shfl_xor(acc1, 2, 4);
}

template <typename Decoder>
__global__ void quant_linear_tile16_rot128_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    __hip_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float unit,
    float centre) {
    constexpr uint32_t kLdsW = Tile16BatchConfig<Decoder>::kLdsWords;
    __shared__ uint32_t s_tw[8][kLdsW];
    __shared__ float s_y[128];

    const uint32_t blk = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = (blk << 3u) + sw;
    const uint32_t nt_n = N >> 4u;
    const uint32_t nt_k = K >> 4u;
    if (m >= M || (blk << 7u) >= N) return;

    if (ti < nt_n) {
        const float* xm = x_rot + static_cast<size_t>(m) * K;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        tile16_dot_range_wave32<Decoder>(xm, streams, s_tw[sw], ti, nt_k, 0u, nt_k, lane, centre, acc0, acc1);
        if ((lane & 3u) == 0u) {
            const uint32_t lr0 = lane >> 2u;
            const uint32_t lr1 = lr0 + 8u;
            const uint32_t row0 = (ti << 4u) + lr0;
            const uint32_t row1 = (ti << 4u) + lr1;
            __half hs0 = *reinterpret_cast<const __half*>(&s_row_f16[row0]);
            __half hs1 = *reinterpret_cast<const __half*>(&s_row_f16[row1]);
            s_y[(sw << 4u) + lr0] = acc0 * unit * __half2float(hs0);
            s_y[(sw << 4u) + lr1] = acc1 * unit * __half2float(hs1);
        }
    }
    __syncthreads();

    if (sw == 0u) {
        const uint32_t i0 = lane << 2u;
        float v0 = s_y[i0 + 0u];
        float v1 = s_y[i0 + 1u];
        float v2 = s_y[i0 + 2u];
        float v3 = s_y[i0 + 3u];
        fwht_wave32_4x(v0, v1, v2, v3);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        const uint32_t base = blk << 7u;
        if (sign_out_bits != nullptr) {
            if (read_sign_bit(sign_out_bits, base + i0 + 0u)) v0 = -v0;
            if (read_sign_bit(sign_out_bits, base + i0 + 1u)) v1 = -v1;
            if (read_sign_bit(sign_out_bits, base + i0 + 2u)) v2 = -v2;
            if (read_sign_bit(sign_out_bits, base + i0 + 3u)) v3 = -v3;
        }
        const size_t out_off = static_cast<size_t>(m) * N + base + i0;
        if (y_f32 != nullptr) {
            *reinterpret_cast<float4*>(y_f32 + out_off) = make_float4(v0, v1, v2, v3);
        } else {
            y_bf16[out_off + 0u] = __float2bfloat16(v0);
            y_bf16[out_off + 1u] = __float2bfloat16(v1);
            y_bf16[out_off + 2u] = __float2bfloat16(v2);
            y_bf16[out_off + 3u] = __float2bfloat16(v3);
        }
    }
}

template <typename Decoder, uint32_t kSplitK>
__global__ void quant_linear_tile16_splitk_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    __hip_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float unit,
    float centre,
    uint32_t direct_out) {
    constexpr uint32_t kLdsW = Tile16BatchConfig<Decoder>::kLdsWords;
    __shared__ uint32_t s_tw[kSplitK][kLdsW];
    __shared__ float s_part[kSplitK][16];

    const uint32_t ti = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nt_n = N >> 4u;
    const uint32_t nt_k = K >> 4u;
    if (ti >= nt_n || m >= M) return;

    const uint32_t chunk = (nt_k + kSplitK - 1u) / kSplitK;
    const uint32_t tj_start = sw * chunk;
    const uint32_t tj_end = (tj_start + chunk < nt_k) ? (tj_start + chunk) : nt_k;
    const float* xm = x_rot + static_cast<size_t>(m) * K;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (tj_start < tj_end) {
        tile16_dot_range_wave32<Decoder>(xm, streams, s_tw[sw], ti, nt_k, tj_start, tj_end, lane, centre, acc0, acc1);
    }
    if ((lane & 3u) == 0u) {
        const uint32_t lr0 = lane >> 2u;
        s_part[sw][lr0] = acc0;
        s_part[sw][lr0 + 8u] = acc1;
    }
    __syncthreads();

    if (tid < 16u) {
        float sum = 0.0f;
#pragma unroll
        for (uint32_t s = 0u; s < kSplitK; ++s) sum += s_part[s][tid];
        const uint32_t row = (ti << 4u) + tid;
        __half hs = *reinterpret_cast<const __half*>(&s_row_f16[row]);
        float v = sum * unit * __half2float(hs);
        if (direct_out != 0u && read_sign_bit(sign_out_bits, row)) v = -v;
        const size_t off = static_cast<size_t>(m) * N + row;
        if (y_f32 != nullptr) y_f32[off] = v;
        else y_bf16[off] = __float2bfloat16(v);
    }
}

template <typename Decoder, uint32_t kTilesPerBlock>
__global__ void quant_linear_tile16_gemv_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    __hip_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float unit,
    float centre,
    uint32_t direct_out) {
    constexpr uint32_t kLdsW = Tile16BatchConfig<Decoder>::kLdsWords;
    __shared__ uint32_t s_tw[kTilesPerBlock][kLdsW];

    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = blockIdx.x * kTilesPerBlock + sw;
    const uint32_t m = blockIdx.y;
    const uint32_t nt_n = N >> 4u;
    const uint32_t nt_k = K >> 4u;
    if (m >= M || ti >= nt_n) return;

    const float* xm = x_rot + static_cast<size_t>(m) * K;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    tile16_dot_range_wave32<Decoder>(xm, streams, s_tw[sw], ti, nt_k, 0u, nt_k, lane, centre, acc0, acc1);
    if ((lane & 3u) == 0u) {
        const uint32_t lr0 = lane >> 2u;
        const uint32_t lr1 = lr0 + 8u;
        const uint32_t row0 = (ti << 4u) + lr0;
        const uint32_t row1 = (ti << 4u) + lr1;
        __half hs0 = *reinterpret_cast<const __half*>(&s_row_f16[row0]);
        __half hs1 = *reinterpret_cast<const __half*>(&s_row_f16[row1]);
        float v0 = acc0 * unit * __half2float(hs0);
        float v1 = acc1 * unit * __half2float(hs1);
        if (direct_out != 0u && sign_out_bits != nullptr) {
            if (read_sign_bit(sign_out_bits, row0)) v0 = -v0;
            if (read_sign_bit(sign_out_bits, row1)) v1 = -v1;
        }
        const size_t base = static_cast<size_t>(m) * N;
        if (y_f32 != nullptr) {
            y_f32[base + row0] = v0;
            y_f32[base + row1] = v1;
        } else {
            y_bf16[base + row0] = __float2bfloat16(v0);
            y_bf16[base + row1] = __float2bfloat16(v1);
        }
    }
}

static __global__ void quant_linear_plain8_vec_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    __hip_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t direct_out) {
    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row = (blockIdx.x << 2u) + sw;
    const uint32_t m = blockIdx.y;
    if (row >= N || m >= M) return;

    const float* xm = x_rot + static_cast<size_t>(m) * K;
    const uint8_t* wrow = u8 + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    float sum_x = 0.0f;

    const uint32_t k_vec = K & ~15u;
    for (uint32_t c = lane << 4u; c < k_vec; c += 512u) {
        const uint4 w4 = *reinterpret_cast<const uint4*>(wrow + c);
        const float4 x0 = *reinterpret_cast<const float4*>(xm + c + 0u);
        const float4 x1 = *reinterpret_cast<const float4*>(xm + c + 4u);
        const float4 x2 = *reinterpret_cast<const float4*>(xm + c + 8u);
        const float4 x3 = *reinterpret_cast<const float4*>(xm + c + 12u);
        sum_x += (x0.x + x0.y) + (x0.z + x0.w);
        sum_x += (x1.x + x1.y) + (x1.z + x1.w);
        sum_x += (x2.x + x2.y) + (x2.z + x2.w);
        sum_x += (x3.x + x3.y) + (x3.z + x3.w);
        acc = fmaf(static_cast<float>(w4.x & 0xFFu), x0.x, acc);
        acc = fmaf(static_cast<float>((w4.x >> 8u) & 0xFFu), x0.y, acc);
        acc = fmaf(static_cast<float>((w4.x >> 16u) & 0xFFu), x0.z, acc);
        acc = fmaf(static_cast<float>((w4.x >> 24u) & 0xFFu), x0.w, acc);
        acc = fmaf(static_cast<float>(w4.y & 0xFFu), x1.x, acc);
        acc = fmaf(static_cast<float>((w4.y >> 8u) & 0xFFu), x1.y, acc);
        acc = fmaf(static_cast<float>((w4.y >> 16u) & 0xFFu), x1.z, acc);
        acc = fmaf(static_cast<float>((w4.y >> 24u) & 0xFFu), x1.w, acc);
        acc = fmaf(static_cast<float>(w4.z & 0xFFu), x2.x, acc);
        acc = fmaf(static_cast<float>((w4.z >> 8u) & 0xFFu), x2.y, acc);
        acc = fmaf(static_cast<float>((w4.z >> 16u) & 0xFFu), x2.z, acc);
        acc = fmaf(static_cast<float>((w4.z >> 24u) & 0xFFu), x2.w, acc);
        acc = fmaf(static_cast<float>(w4.w & 0xFFu), x3.x, acc);
        acc = fmaf(static_cast<float>((w4.w >> 8u) & 0xFFu), x3.y, acc);
        acc = fmaf(static_cast<float>((w4.w >> 16u) & 0xFFu), x3.z, acc);
        acc = fmaf(static_cast<float>((w4.w >> 24u) & 0xFFu), x3.w, acc);
    }
    for (uint32_t c = k_vec + lane; c < K; c += 32u) {
        float xv = xm[c];
        sum_x += xv;
        acc = fmaf(static_cast<float>(wrow[c]), xv, acc);
    }
    acc = fmaf(-128.0f, sum_x, acc);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        acc += __shfl_xor(acc, d, 32);
    }
    if (lane == 0u) {
        __half hs = *reinterpret_cast<const __half*>(&s_row_f16[row]);
        float v = acc * __half2float(hs);
        if (direct_out != 0u && read_sign_bit(sign_out_bits, row)) v = -v;
        const size_t off = static_cast<size_t>(m) * N + row;
        if (y_f32 != nullptr) y_f32[off] = v;
        else y_bf16[off] = __float2bfloat16(v);
    }
}

static __global__ void quant_linear_plain8_rot128_smallk_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    __hip_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
    __shared__ float s_x[512];
    __shared__ float s_y[128];
    const uint32_t blk = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (m >= M || (blk << 7u) >= N) return;

    const float* xm = x_rot + static_cast<size_t>(m) * K;
    for (uint32_t c = tid; c < K; c += blockDim.x) s_x[c] = xm[c];
    __syncthreads();

    const uint32_t row = (blk << 7u) + tid;
    if (row < N) {
        const uint8_t* wrow = u8 + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        float sum_x = 0.0f;
        const uint32_t k_vec = K & ~15u;
        for (uint32_t c = 0u; c < k_vec; c += 16u) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(wrow + c);
            const float4 x0 = *reinterpret_cast<const float4*>(s_x + c + 0u);
            const float4 x1 = *reinterpret_cast<const float4*>(s_x + c + 4u);
            const float4 x2 = *reinterpret_cast<const float4*>(s_x + c + 8u);
            const float4 x3 = *reinterpret_cast<const float4*>(s_x + c + 12u);
            sum_x += (x0.x + x0.y) + (x0.z + x0.w);
            sum_x += (x1.x + x1.y) + (x1.z + x1.w);
            sum_x += (x2.x + x2.y) + (x2.z + x2.w);
            sum_x += (x3.x + x3.y) + (x3.z + x3.w);
            acc = fmaf(static_cast<float>(w4.x & 0xFFu), x0.x, acc);
            acc = fmaf(static_cast<float>((w4.x >> 8u) & 0xFFu), x0.y, acc);
            acc = fmaf(static_cast<float>((w4.x >> 16u) & 0xFFu), x0.z, acc);
            acc = fmaf(static_cast<float>((w4.x >> 24u) & 0xFFu), x0.w, acc);
            acc = fmaf(static_cast<float>(w4.y & 0xFFu), x1.x, acc);
            acc = fmaf(static_cast<float>((w4.y >> 8u) & 0xFFu), x1.y, acc);
            acc = fmaf(static_cast<float>((w4.y >> 16u) & 0xFFu), x1.z, acc);
            acc = fmaf(static_cast<float>((w4.y >> 24u) & 0xFFu), x1.w, acc);
            acc = fmaf(static_cast<float>(w4.z & 0xFFu), x2.x, acc);
            acc = fmaf(static_cast<float>((w4.z >> 8u) & 0xFFu), x2.y, acc);
            acc = fmaf(static_cast<float>((w4.z >> 16u) & 0xFFu), x2.z, acc);
            acc = fmaf(static_cast<float>((w4.z >> 24u) & 0xFFu), x2.w, acc);
            acc = fmaf(static_cast<float>(w4.w & 0xFFu), x3.x, acc);
            acc = fmaf(static_cast<float>((w4.w >> 8u) & 0xFFu), x3.y, acc);
            acc = fmaf(static_cast<float>((w4.w >> 16u) & 0xFFu), x3.z, acc);
            acc = fmaf(static_cast<float>((w4.w >> 24u) & 0xFFu), x3.w, acc);
        }
        acc = fmaf(-128.0f, sum_x, acc);
        __half hs = *reinterpret_cast<const __half*>(&s_row_f16[row]);
        s_y[tid] = acc * __half2float(hs);
    }
    __syncthreads();

    if (tid < 32u) {
        const uint32_t i0 = tid << 2u;
        float v0 = s_y[i0 + 0u];
        float v1 = s_y[i0 + 1u];
        float v2 = s_y[i0 + 2u];
        float v3 = s_y[i0 + 3u];
        fwht_wave32_4x(v0, v1, v2, v3);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        const uint32_t base = blk << 7u;
        if (sign_out_bits != nullptr) {
            if (read_sign_bit(sign_out_bits, base + i0 + 0u)) v0 = -v0;
            if (read_sign_bit(sign_out_bits, base + i0 + 1u)) v1 = -v1;
            if (read_sign_bit(sign_out_bits, base + i0 + 2u)) v2 = -v2;
            if (read_sign_bit(sign_out_bits, base + i0 + 3u)) v3 = -v3;
        }
        const size_t out_off = static_cast<size_t>(m) * N + base + i0;
        if (y_f32 != nullptr) {
            *reinterpret_cast<float4*>(y_f32 + out_off) = make_float4(v0, v1, v2, v3);
        } else {
            y_bf16[out_off + 0u] = __float2bfloat16(v0);
            y_bf16[out_off + 1u] = __float2bfloat16(v1);
            y_bf16[out_off + 2u] = __float2bfloat16(v2);
            y_bf16[out_off + 3u] = __float2bfloat16(v3);
        }
    }
}

static __global__ void quant_linear_plain8_highk_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ s_row_f16,
    const uint32_t* __restrict__ sign_out_bits,
    __hip_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t direct_out) {
    __shared__ float s_sw[8];
    const uint32_t row = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (row >= N || m >= M) return;

    const float* xm = x_rot + static_cast<size_t>(m) * K;
    const uint8_t* wrow = u8 + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    float sum_x = 0.0f;

    const uint32_t k_vec = K & ~15u;
    for (uint32_t c = tid << 4u; c < k_vec; c += 4096u) {
        const uint4 w4 = *reinterpret_cast<const uint4*>(wrow + c);
        const float4 x0 = *reinterpret_cast<const float4*>(xm + c + 0u);
        const float4 x1 = *reinterpret_cast<const float4*>(xm + c + 4u);
        const float4 x2 = *reinterpret_cast<const float4*>(xm + c + 8u);
        const float4 x3 = *reinterpret_cast<const float4*>(xm + c + 12u);
        sum_x += (x0.x + x0.y) + (x0.z + x0.w);
        sum_x += (x1.x + x1.y) + (x1.z + x1.w);
        sum_x += (x2.x + x2.y) + (x2.z + x2.w);
        sum_x += (x3.x + x3.y) + (x3.z + x3.w);
        acc = fmaf(static_cast<float>(w4.x & 0xFFu), x0.x, acc);
        acc = fmaf(static_cast<float>((w4.x >> 8u) & 0xFFu), x0.y, acc);
        acc = fmaf(static_cast<float>((w4.x >> 16u) & 0xFFu), x0.z, acc);
        acc = fmaf(static_cast<float>((w4.x >> 24u) & 0xFFu), x0.w, acc);
        acc = fmaf(static_cast<float>(w4.y & 0xFFu), x1.x, acc);
        acc = fmaf(static_cast<float>((w4.y >> 8u) & 0xFFu), x1.y, acc);
        acc = fmaf(static_cast<float>((w4.y >> 16u) & 0xFFu), x1.z, acc);
        acc = fmaf(static_cast<float>((w4.y >> 24u) & 0xFFu), x1.w, acc);
        acc = fmaf(static_cast<float>(w4.z & 0xFFu), x2.x, acc);
        acc = fmaf(static_cast<float>((w4.z >> 8u) & 0xFFu), x2.y, acc);
        acc = fmaf(static_cast<float>((w4.z >> 16u) & 0xFFu), x2.z, acc);
        acc = fmaf(static_cast<float>((w4.z >> 24u) & 0xFFu), x2.w, acc);
        acc = fmaf(static_cast<float>(w4.w & 0xFFu), x3.x, acc);
        acc = fmaf(static_cast<float>((w4.w >> 8u) & 0xFFu), x3.y, acc);
        acc = fmaf(static_cast<float>((w4.w >> 16u) & 0xFFu), x3.z, acc);
        acc = fmaf(static_cast<float>((w4.w >> 24u) & 0xFFu), x3.w, acc);
    }
    for (uint32_t c = k_vec + tid; c < K; c += 256u) {
        float xv = xm[c];
        sum_x += xv;
        acc = fmaf(static_cast<float>(wrow[c]), xv, acc);
    }
    acc = fmaf(-128.0f, sum_x, acc);
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        acc += __shfl_xor(acc, d, 32);
    }
    if (lane == 0u) s_sw[sw] = acc;
    __syncthreads();
    if (tid == 0u) {
        float total = ((s_sw[0] + s_sw[1]) + (s_sw[2] + s_sw[3])) +
                      ((s_sw[4] + s_sw[5]) + (s_sw[6] + s_sw[7]));
        __half hs = *reinterpret_cast<const __half*>(&s_row_f16[row]);
        float v = total * __half2float(hs);
        if (direct_out != 0u && read_sign_bit(sign_out_bits, row)) v = -v;
        const size_t off = static_cast<size_t>(m) * N + row;
        if (y_f32 != nullptr) y_f32[off] = v;
        else y_bf16[off] = __float2bfloat16(v);
    }
}

inline void launch_fwht_rot_f32(
    const float* x,
    const uint32_t* sign_bits,
    float* y,
    uint32_t M,
    uint32_t D,
    uint32_t B,
    bool is_inv,
    hipStream_t stream) {
    if (M == 0u || D == 0u || B <= 1u) return;
    dim3 grid(D / B, M, 1u);
    uint32_t threads = (B >= 128u) ? std::min<uint32_t>(B >> 2u, 256u) : std::max<uint32_t>(B >> 1u, 1u);
    if (B >= 128u) threads = (threads < 32u) ? 32u : (threads & ~31u);
    hipLaunchKernelGGL(
        fwht_rot_f32_kernel, grid, dim3(threads), static_cast<size_t>(B) * sizeof(float), stream,
        x, sign_bits, y, M, D, B, is_inv ? 1u : 0u);
}

inline void launch_fwht_rot_bf16_to_f32(
    const __hip_bfloat16* x,
    const uint32_t* sign_bits,
    float* y,
    uint32_t M,
    uint32_t D,
    uint32_t B,
    hipStream_t stream) {
    if (M == 0u || D == 0u) return;
    const uint32_t blk = std::max(1u, B);
    if (blk <= 1u) {
        hipLaunchKernelGGL(
            fwht_rot_bf16_to_f32_kernel, dim3(1u, M, 1u), dim3(256u), 0, stream,
            x, sign_bits, y, M, D, 1u);
        return;
    }
    dim3 grid(D / blk, M, 1u);
    uint32_t threads = (blk >= 128u) ? std::min<uint32_t>(blk >> 2u, 256u) : std::max<uint32_t>(blk >> 1u, 1u);
    if (blk >= 128u) threads = (threads < 32u) ? 32u : (threads & ~31u);
    hipLaunchKernelGGL(
        fwht_rot_bf16_to_f32_kernel, grid, dim3(threads), static_cast<size_t>(blk) * sizeof(float), stream,
        x, sign_bits, y, M, D, blk);
}

inline void launch_fwht_rot_f32_to_out(
    const float* x,
    const uint32_t* sign_bits,
    __hip_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t D,
    uint32_t B,
    hipStream_t stream) {
    if (M == 0u || D == 0u) return;
    const uint32_t blk = std::max(1u, B);
    if (blk <= 1u) {
        hipLaunchKernelGGL(
            fwht_rot_f32_to_out_kernel, dim3(1u, M, 1u), dim3(256u), 0, stream,
            x, sign_bits, y_bf16, y_f32, M, D, 1u);
        return;
    }
    if (blk == 128u) {
        hipLaunchKernelGGL(
            fwht_rot_f32_to_out_kernel, dim3(D >> 7u, M, 1u), dim3(32u), 0, stream,
            x, sign_bits, y_bf16, y_f32, M, D, 128u);
        return;
    }
    dim3 grid(D / blk, M, 1u);
    uint32_t threads = (blk >= 128u) ? std::min<uint32_t>(blk >> 2u, 256u) : std::max<uint32_t>(blk >> 1u, 1u);
    if (blk >= 128u) threads = (threads < 32u) ? 32u : (threads & ~31u);
    hipLaunchKernelGGL(
        fwht_rot_f32_to_out_kernel, grid, dim3(threads), static_cast<size_t>(blk) * sizeof(float), stream,
        x, sign_bits, y_bf16, y_f32, M, D, blk);
}

/**
 * Policy-based ROCm QuantLinear launcher for 16x16 tiled weight formats.
 */
template <typename Decoder>
inline void launch_quant_linear_tile16(
    const float* x_rot,
    const uint32_t* streams,
    const uint16_t* s_row_f16,
    const uint32_t* sign_out_bits,
    float* y_tilde_scratch,
    __hip_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float unit,
    float centre,
    uint32_t rot_out,
    hipStream_t stream) {
    if (M == 0u || N == 0u || K == 0u) return;
    const uint32_t rout = std::max(1u, rot_out);
    const uint32_t nt_n = N >> 4u;
    const uint32_t nt_k = K >> 4u;

    if (rout == 1u) {
        if (M <= 2u && nt_n <= 256u && nt_k >= 128u) {
            constexpr uint32_t kSplit = 4u;
            hipLaunchKernelGGL(
                (quant_linear_tile16_splitk_kernel<Decoder, kSplit>), dim3(nt_n, M, 1u), dim3(kSplit * 32u), 0, stream,
                x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre, 1u);
        } else {
            constexpr uint32_t kTiles = 2u;
            dim3 grid((nt_n + kTiles - 1u) / kTiles, M, 1u);
            hipLaunchKernelGGL(
                (quant_linear_tile16_gemv_kernel<Decoder, kTiles>), grid, dim3(kTiles * 32u), 0, stream,
                x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre, 1u);
        }
        return;
    }

    const uint32_t rot128_blocks = (N >> 7u) * M;
    if (rout == 128u && (N & 127u) == 0u && rot128_blocks >= 40u) {
        dim3 grid(N >> 7u, M, 1u);
        hipLaunchKernelGGL(
            (quant_linear_tile16_rot128_kernel<Decoder>), grid, dim3(256u), 0, stream,
            x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre);
        return;
    }

    if (M <= 2u && nt_n <= 256u && nt_k >= 128u) {
        constexpr uint32_t kSplit = 4u;
        hipLaunchKernelGGL(
            (quant_linear_tile16_splitk_kernel<Decoder, kSplit>), dim3(nt_n, M, 1u), dim3(kSplit * 32u), 0, stream,
            x_rot, streams, s_row_f16, nullptr, nullptr, y_tilde_scratch, M, N, K, unit, centre, 0u);
    } else {
        constexpr uint32_t kTiles = 2u;
        dim3 grid((nt_n + kTiles - 1u) / kTiles, M, 1u);
        hipLaunchKernelGGL(
            (quant_linear_tile16_gemv_kernel<Decoder, kTiles>), grid, dim3(kTiles * 32u), 0, stream,
            x_rot, streams, s_row_f16, nullptr, nullptr, y_tilde_scratch, M, N, K, unit, centre, 0u);
    }
    launch_fwht_rot_f32_to_out(y_tilde_scratch, sign_out_bits, y_bf16, y_f32, M, N, rout, stream);
}

/**
 * Policy-based ROCm QuantLinear launcher for row-wise 8-bit plain8 weights.
 */
inline void launch_quant_linear_plain8(
    const float* x_rot,
    const uint8_t* u8,
    const uint16_t* s_row_f16,
    const uint32_t* sign_out_bits,
    float* y_tilde_scratch,
    __hip_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t rot_out,
    hipStream_t stream) {
    if (M == 0u || N == 0u || K == 0u) return;
    const uint32_t rout = std::max(1u, rot_out);
    const bool use_highk = (N <= 512u && K >= 2048u);
    if (rout == 1u) {
        if (use_highk) {
            hipLaunchKernelGGL(
                quant_linear_plain8_highk_kernel, dim3(N, M, 1u), dim3(256u), 0, stream,
                x_rot, u8, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, 1u);
        } else {
            hipLaunchKernelGGL(
                quant_linear_plain8_vec_kernel, dim3((N + 3u) >> 2u, M, 1u), dim3(128u), 0, stream,
                x_rot, u8, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, 1u);
        }
        return;
    }
    if (rout == 128u && (N & 127u) == 0u && K <= 512u && (K & 15u) == 0u && ((N >> 7u) * M) >= 32u) {
        hipLaunchKernelGGL(
            quant_linear_plain8_rot128_smallk_kernel, dim3(N >> 7u, M, 1u), dim3(128u), 0, stream,
            x_rot, u8, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K);
        return;
    }
    if (use_highk) {
        hipLaunchKernelGGL(
            quant_linear_plain8_highk_kernel, dim3(N, M, 1u), dim3(256u), 0, stream,
            x_rot, u8, s_row_f16, nullptr, nullptr, y_tilde_scratch, M, N, K, 0u);
    } else {
        hipLaunchKernelGGL(
            quant_linear_plain8_vec_kernel, dim3((N + 3u) >> 2u, M, 1u), dim3(128u), 0, stream,
            x_rot, u8, s_row_f16, nullptr, nullptr, y_tilde_scratch, M, N, K, 0u);
    }
    launch_fwht_rot_f32_to_out(y_tilde_scratch, sign_out_bits, y_bf16, y_f32, M, N, rout, stream);
}

template <typename Decoder>
__device__ __forceinline__ void moe_tile16_dot_wave32(
    const float* __restrict__ xm,
    const uint32_t* __restrict__ base_st,
    uint32_t* __restrict__ s_tw0,
    uint32_t* __restrict__ s_tw1,
    uint32_t ti,
    uint32_t nt_k,
    uint32_t lane,
    float centre,
    bool valid_tile,
    float& acc0,
    float& acc1) {
    (void)s_tw1;
    if (!valid_tile) {
        acc0 = 0.0f;
        acc1 = 0.0f;
        return;
    }
    tile16_dot_range_wave32<Decoder>(xm, base_st, s_tw0, ti, nt_k, 0u, nt_k, lane, centre, acc0, acc1);
}

template <typename DecoderDispatcher, typename ExpertDesc>
__global__ void quant_moe_gate_up_tile16_kernel(
    const float* __restrict__ x_rot,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ gu_streams,
    const uint16_t* __restrict__ gu_srow,
    float* __restrict__ y_tilde,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter2) {
    constexpr uint32_t kMaxLdsW = DecoderDispatcher::kMaxLdsWords;
    __shared__ uint32_t s_tw[2][kMaxLdsW];

    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = (blockIdx.x << 1u) + sw;
    const uint32_t slot = blockIdx.y;
    const uint32_t nt_n = inter2 >> 4u;
    const uint32_t nt_k = D >> 4u;
    if (ti >= nt_n || slot >= T * K_top) return;

    const int32_t eid = topk_ids[slot];
    const uint32_t lr0 = lane >> 2u;
    const uint32_t lr1 = lr0 + 8u;
    if (eid < 0) {
        if ((lane & 3u) == 0u) {
            const size_t base = static_cast<size_t>(slot) * inter2;
            y_tilde[base + (ti << 4u) + lr0] = 0.0f;
            y_tilde[base + (ti << 4u) + lr1] = 0.0f;
        }
        return;
    }

    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    const uint32_t tok = slot / K_top;
    const float* xm = x_rot + static_cast<size_t>(tok) * D;
    const uint32_t* base_st = gu_streams + d.gu_streams_off;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    DecoderDispatcher::dispatch_dot(
        d.gu_code_id, xm, base_st, s_tw[sw], nullptr, ti, nt_k, lane, d.gu_centre, true, acc0, acc1);

    if ((lane & 3u) == 0u) {
        const uint32_t row0 = (ti << 4u) + lr0;
        const uint32_t row1 = (ti << 4u) + lr1;
        __half hs0 = *reinterpret_cast<const __half*>(&gu_srow[d.gu_srow_off + row0]);
        __half hs1 = *reinterpret_cast<const __half*>(&gu_srow[d.gu_srow_off + row1]);
        const size_t base = static_cast<size_t>(slot) * inter2;
        y_tilde[base + row0] = acc0 * d.gu_unit * __half2float(hs0);
        y_tilde[base + row1] = acc1 * d.gu_unit * __half2float(hs1);
    }
}

template <typename ExpertDesc>
__global__ void quant_moe_mid_fast_kernel(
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
    const uint32_t slot = blockIdx.x;
    if (slot >= slots) return;
    const uint32_t inter2 = inter * 2u;
    const int32_t eid = topk_ids[slot];
    float* dst = act_rot + static_cast<size_t>(slot) * inter;
    if (eid < 0) {
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    const float* src = gu_tilde + static_cast<size_t>(slot) * inter2;
    for (uint32_t i = threadIdx.x; i < inter2; i += blockDim.x) sbuf[i] = src[i];
    __syncthreads();

    if (gu_rot_out > 1u) {
        const uint32_t n_blk = inter2 / gu_rot_out;
        const float inv_sqrt = rsqrtf(static_cast<float>(gu_rot_out));
        if (gu_rot_out == 128u && (blockDim.x & 31u) == 0u) {
            const uint32_t n_sw = blockDim.x >> 5u;
            const uint32_t sw = threadIdx.x >> 5u;
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t* os = (gu_osigns != nullptr) ? (gu_osigns + d.gu_osigns_off) : nullptr;
            for (uint32_t b = sw; b < n_blk; b += n_sw) {
                uint32_t off = (b << 7u) + (lane << 2u);
                float v0 = sbuf[off + 0u];
                float v1 = sbuf[off + 1u];
                float v2 = sbuf[off + 2u];
                float v3 = sbuf[off + 3u];
                fwht_wave32_4x(v0, v1, v2, v3);
                v0 *= kInvSqrt128;
                v1 *= kInvSqrt128;
                v2 *= kInvSqrt128;
                v3 *= kInvSqrt128;
                if (os != nullptr) {
                    if (read_sign_bit(os, off + 0u)) v0 = -v0;
                    if (read_sign_bit(os, off + 1u)) v1 = -v1;
                    if (read_sign_bit(os, off + 2u)) v2 = -v2;
                    if (read_sign_bit(os, off + 3u)) v3 = -v3;
                }
                sbuf[off + 0u] = v0;
                sbuf[off + 1u] = v1;
                sbuf[off + 2u] = v2;
                sbuf[off + 3u] = v3;
            }
            __syncthreads();
        } else {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                fwht_sbuf_inplace(sbuf + b * gu_rot_out, gu_rot_out);
            }
            const uint32_t* os = (gu_osigns != nullptr) ? (gu_osigns + d.gu_osigns_off) : nullptr;
            for (uint32_t i = threadIdx.x; i < inter2; i += blockDim.x) {
                float v = sbuf[i] * inv_sqrt;
                if (read_sign_bit(os, i)) v = -v;
                sbuf[i] = v;
            }
            __syncthreads();
        }
    }

    const uint32_t* is = (dn_isigns != nullptr) ? (dn_isigns + d.dn_isigns_off) : nullptr;
    for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) {
        float g = sbuf[i];
        float u = sbuf[inter + i];
        float a = (g / (1.0f + expf(-g))) * u;
        if (dn_rot_in > 1u && read_sign_bit(is, i)) a = -a;
        sbuf[i] = a;
    }
    __syncthreads();

    if (dn_rot_in > 1u) {
        const uint32_t n_blk = inter / dn_rot_in;
        const float inv_sqrt = rsqrtf(static_cast<float>(dn_rot_in));
        for (uint32_t b = 0u; b < n_blk; ++b) {
            fwht_sbuf_inplace(sbuf + b * dn_rot_in, dn_rot_in);
        }
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i] * inv_sqrt;
    } else {
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i];
    }
}

template <typename DecoderDispatcher, typename ExpertDesc>
__global__ void quant_moe_down_rot128_store_kernel(
    const float* __restrict__ act_rot,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ dn_streams,
    const uint16_t* __restrict__ dn_srow,
    const uint32_t* __restrict__ dn_osigns,
    float* __restrict__ dn_rot_out,
    uint32_t slots,
    uint32_t D,
    uint32_t inter) {
    constexpr uint32_t kMaxLdsW = DecoderDispatcher::kMaxLdsWords;
    __shared__ uint32_t s_tw[8][kMaxLdsW];
    __shared__ float s_y[128];

    const uint32_t blk = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = (blk << 3u) + sw;
    const uint32_t nt_k = inter >> 4u;
    if ((blk << 7u) >= D || slot >= slots) return;

    const int32_t eid = topk_ids[slot];
    if (eid < 0) return;

    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    const float* xm = act_rot + static_cast<size_t>(slot) * inter;
    const uint32_t* base_st = dn_streams + d.dn_streams_off;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    DecoderDispatcher::dispatch_dot(
        d.dn_code_id, xm, base_st, s_tw[sw], nullptr, ti, nt_k, lane, d.dn_centre, (ti << 4u) < D, acc0, acc1);

    const uint32_t lr0 = lane >> 2u;
    const uint32_t lr1 = lr0 + 8u;
    if ((lane & 3u) == 0u) {
        const uint32_t row0 = (ti << 4u) + lr0;
        const uint32_t row1 = (ti << 4u) + lr1;
        __half hs0 = *reinterpret_cast<const __half*>(&dn_srow[d.dn_srow_off + row0]);
        __half hs1 = *reinterpret_cast<const __half*>(&dn_srow[d.dn_srow_off + row1]);
        s_y[(sw << 4u) + lr0] = acc0 * d.dn_unit * __half2float(hs0);
        s_y[(sw << 4u) + lr1] = acc1 * d.dn_unit * __half2float(hs1);
    }
    __syncthreads();

    if (sw == 0u) {
        const uint32_t i0 = lane << 2u;
        float v0 = s_y[i0 + 0u];
        float v1 = s_y[i0 + 1u];
        float v2 = s_y[i0 + 2u];
        float v3 = s_y[i0 + 3u];
        fwht_wave32_4x(v0, v1, v2, v3);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        const uint32_t base = blk << 7u;
        const uint32_t* os = (dn_osigns != nullptr) ? (dn_osigns + d.dn_osigns_off) : nullptr;
        if (os != nullptr) {
            if (read_sign_bit(os, base + i0 + 0u)) v0 = -v0;
            if (read_sign_bit(os, base + i0 + 1u)) v1 = -v1;
            if (read_sign_bit(os, base + i0 + 2u)) v2 = -v2;
            if (read_sign_bit(os, base + i0 + 3u)) v3 = -v3;
        }
        *reinterpret_cast<float4*>(dn_rot_out + static_cast<size_t>(slot) * D + base + i0) =
            make_float4(v0, v1, v2, v3);
    }
}

template <typename DecoderDispatcher, typename ExpertDesc>
__global__ void quant_moe_down_tile16_kernel(
    const float* __restrict__ act_rot,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ dn_streams,
    const uint16_t* __restrict__ dn_srow,
    float* __restrict__ dn_tilde,
    uint32_t slots,
    uint32_t D,
    uint32_t inter) {
    constexpr uint32_t kMaxLdsW = DecoderDispatcher::kMaxLdsWords;
    __shared__ uint32_t s_tw[2][kMaxLdsW];

    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = (blockIdx.x << 1u) + sw;
    const uint32_t slot = blockIdx.y;
    const uint32_t nt_n = D >> 4u;
    const uint32_t nt_k = inter >> 4u;
    if (ti >= nt_n || slot >= slots) return;

    const int32_t eid = topk_ids[slot];
    const uint32_t lr0 = lane >> 2u;
    const uint32_t lr1 = lr0 + 8u;
    if (eid < 0) {
        if ((lane & 3u) == 0u) {
            const size_t base = static_cast<size_t>(slot) * D;
            dn_tilde[base + (ti << 4u) + lr0] = 0.0f;
            dn_tilde[base + (ti << 4u) + lr1] = 0.0f;
        }
        return;
    }

    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    const float* xm = act_rot + static_cast<size_t>(slot) * inter;
    const uint32_t* base_st = dn_streams + d.dn_streams_off;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    DecoderDispatcher::dispatch_dot(
        d.dn_code_id, xm, base_st, s_tw[sw], nullptr, ti, nt_k, lane, d.dn_centre, true, acc0, acc1);

    if ((lane & 3u) == 0u) {
        const uint32_t row0 = (ti << 4u) + lr0;
        const uint32_t row1 = (ti << 4u) + lr1;
        __half hs0 = *reinterpret_cast<const __half*>(&dn_srow[d.dn_srow_off + row0]);
        __half hs1 = *reinterpret_cast<const __half*>(&dn_srow[d.dn_srow_off + row1]);
        const size_t base = static_cast<size_t>(slot) * D;
        dn_tilde[base + row0] = acc0 * d.dn_unit * __half2float(hs0);
        dn_tilde[base + row1] = acc1 * d.dn_unit * __half2float(hs1);
    }
}

template <typename ExpertDesc>
__global__ void quant_moe_reduce_bf16_kernel(
    const float* __restrict__ dn_tilde,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ dn_osigns,
    __hip_bfloat16* __restrict__ out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t B) {
    extern __shared__ float smem[];
    const uint32_t blk_idx = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t base = blk_idx * B;
    if (tok >= T || base >= D) return;
    float* sbuf = smem;
    float* acc = smem + B;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) acc[i] = 0.0f;
    __syncthreads();
    const float inv_sqrt = (B > 1u) ? rsqrtf(static_cast<float>(B)) : 1.0f;
    for (uint32_t k = 0u; k < K_top; ++k) {
        const uint32_t slot = tok * K_top + k;
        const int32_t eid = topk_ids[slot];
        if (eid < 0) continue;
        const float wt = topk_w[slot];
        const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
        const float* src = dn_tilde + static_cast<size_t>(slot) * D + base;
        for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) sbuf[i] = src[i];
        __syncthreads();
        if (B > 1u) fwht_sbuf_inplace(sbuf, B);
        const uint32_t* os = (dn_osigns != nullptr) ? (dn_osigns + d.dn_osigns_off) : nullptr;
        for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) {
            float v = sbuf[i] * inv_sqrt;
            if (B > 1u && read_sign_bit(os, base + i)) v = -v;
            acc[i] += wt * v;
        }
        __syncthreads();
    }
    __hip_bfloat16* dst = out_bf16 + static_cast<size_t>(tok) * D + base;
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) dst[i] = __float2bfloat16(acc[i]);
}

/**
 * Policy-based ROCm QuantMoE launcher for tiled quantized MoE experts.
 */
template <typename DecoderDispatcher, typename ExpertDesc>
inline void launch_quant_moe_bf16(
    const __hip_bfloat16* x_bf16,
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
    __hip_bfloat16* out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t gu_rot_in,
    uint32_t gu_rot_out,
    uint32_t dn_rot_in,
    uint32_t dn_rot_out,
    hipStream_t stream) {
    if (T == 0u || K_top == 0u) return;
    const uint32_t slots = T * K_top;
    launch_fwht_rot_bf16_to_f32(x_bf16, gu_isigns, x_rot_scratch, T, D, gu_rot_in, stream);

    {
        const uint32_t nt_n = (inter * 2u) >> 4u;
        dim3 grid((nt_n + 1u) >> 1u, slots, 1u);
        hipLaunchKernelGGL(
            (quant_moe_gate_up_tile16_kernel<DecoderDispatcher, ExpertDesc>), grid, dim3(64u), 0, stream,
            x_rot_scratch, topk_ids, descs, gu_streams, gu_srow_f16, gu_tilde_scratch, T, K_top, D, inter * 2u);
    }
    {
        hipLaunchKernelGGL(
            (quant_moe_mid_fast_kernel<ExpertDesc>), dim3(slots), dim3(256u),
            static_cast<size_t>(inter * 2u) * sizeof(float), stream,
            gu_tilde_scratch, topk_ids, descs, gu_osigns, dn_isigns, act_rot_scratch,
            slots, inter, gu_rot_out, dn_rot_in);
    }
    if (dn_rot_out == 128u && (D & 127u) == 0u) {
        dim3 grid(D >> 7u, slots, 1u);
        hipLaunchKernelGGL(
            (quant_moe_down_rot128_store_kernel<DecoderDispatcher, ExpertDesc>), grid, dim3(256u), 0, stream,
            act_rot_scratch, topk_ids, descs, dn_streams, dn_srow_f16, dn_osigns,
            dn_tilde_scratch, slots, D, inter);
        const uint32_t vecs = D >> 2u;
        hipLaunchKernelGGL(
            quant_moe_weighted_sum_bf16_kernel, dim3((vecs + 63u) >> 6u, T, 1u), dim3(64u), 0, stream,
            dn_tilde_scratch, topk_ids, topk_w, out_bf16, T, K_top, D);
    } else {
        const uint32_t nt_n = D >> 4u;
        dim3 grid((nt_n + 1u) >> 1u, slots, 1u);
        hipLaunchKernelGGL(
            (quant_moe_down_tile16_kernel<DecoderDispatcher, ExpertDesc>), grid, dim3(64u), 0, stream,
            act_rot_scratch, topk_ids, descs, dn_streams, dn_srow_f16, dn_tilde_scratch, slots, D, inter);
        const uint32_t drout = std::max(1u, dn_rot_out);
        dim3 rgrid(D / drout, T, 1u);
        uint32_t threads = (drout >= 128u) ? std::min<uint32_t>(drout >> 2u, 256u) : std::min<uint32_t>(drout, 256u);
        if (drout >= 128u) threads = (threads < 32u) ? 32u : (threads & ~31u);
        hipLaunchKernelGGL(
            (quant_moe_reduce_bf16_kernel<ExpertDesc>), rgrid, dim3(threads),
            static_cast<size_t>(drout * 2u) * sizeof(float), stream,
            dn_tilde_scratch, topk_ids, topk_w, descs, dn_osigns, out_bf16, T, K_top, D, drout);
    }
}

}
}
