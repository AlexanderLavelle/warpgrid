#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>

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
    if (B == 128u && blockDim.x == 32u) {
        const uint32_t lane = threadIdx.x;
        const uint32_t i0 = lane << 2u;
        const uint2 raw = *reinterpret_cast<const uint2*>(xrow + i0);
        float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
        float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u);
        if (sign_bits != nullptr) {
            if (read_sign_bit(sign_bits, base + i0 + 0u)) v0 = -v0;
            if (read_sign_bit(sign_bits, base + i0 + 1u)) v1 = -v1;
            if (read_sign_bit(sign_bits, base + i0 + 2u)) v2 = -v2;
            if (read_sign_bit(sign_bits, base + i0 + 3u)) v3 = -v3;
        }
        fwht_wave32_4x(v0, v1, v2, v3);
        *reinterpret_cast<float4*>(yrow + i0) = make_float4(
            v0 * kInvSqrt128, v1 * kInvSqrt128, v2 * kInvSqrt128, v3 * kInvSqrt128);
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
    if constexpr ((kWords & 3u) == 0u) {
        constexpr uint32_t kVec4 = kWords >> 2u;
        if (lane < kVec4) {
            reinterpret_cast<uint4*>(s_dst)[lane] = reinterpret_cast<const uint4*>(g_src)[lane];
        }
    } else if constexpr ((kWords & 1u) == 0u) {
        constexpr uint32_t kVec2 = kWords >> 1u;
        if (lane < kVec2) {
            reinterpret_cast<uint2*>(s_dst)[lane] = reinterpret_cast<const uint2*>(g_src)[lane];
        }
    } else {
        for (uint32_t i = lane; i < kWords; i += 32u) {
            s_dst[i] = g_src[i];
        }
    }
}

template <typename T, typename = void>
struct HasRegDecode : std::false_type {};

template <typename T>
struct HasRegDecode<T, std::void_t<decltype(T::kHasRegDecode)>>
    : std::bool_constant<T::kHasRegDecode> {};

template <typename Decoder>
struct Tile16BatchConfig {
    static constexpr uint32_t kW = Decoder::kTileWords;
    static constexpr uint32_t kVec4 = kW >> 2u;
    static constexpr bool kAligned4 = ((kVec4 << 2u) == kW);
    static constexpr uint32_t kBatch =
        (kAligned4 && kVec4 > 0u && kVec4 <= 8u) ? 4u :
        ((kAligned4 && kVec4 > 8u && kVec4 <= 16u) ? 2u : 1u);
    static constexpr uint32_t kLdsWords = HasRegDecode<Decoder>::value ? 1u : (kW * kBatch);
};

template <typename Decoder, bool kInputMajor = false>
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
    float& acc1,
    uint32_t nt_n = 0u) {
    constexpr uint32_t kW = Decoder::kTileWords;
    constexpr uint32_t kVec4 = kW >> 2u;
    constexpr uint32_t kBatch = kInputMajor ? 1u : Tile16BatchConfig<Decoder>::kBatch;
    constexpr uint32_t kBatchVec4 = kBatch * kVec4;
    const uint32_t lc = (lane & 3u) << 2u;
    const typename Decoder::StepState st0 = Decoder::prepare(lane);
    const typename Decoder::StepState st1 = Decoder::prepare(lane + 32u);
    const size_t tile_base = static_cast<size_t>(ti) * nt_k;
    acc0 = 0.0f;
    acc1 = 0.0f;
    float sum_x = 0.0f;
    if (tj_start >= tj_end) return;

    if constexpr (HasRegDecode<Decoder>::value) {
        (void)s_tw;
        const size_t stride_words = (kInputMajor ? static_cast<size_t>(nt_n) : static_cast<size_t>(1u)) * kW;
        const size_t tidx0 = kInputMajor
            ? (static_cast<size_t>(tj_start) * nt_n + ti)
            : (tile_base + tj_start);
        const uint32_t* tile_ptr = base_st + tidx0 * kW;
        typename Decoder::TileRegs tr_cur;
        Decoder::load_tile_regs(tr_cur, tile_ptr, lane);
        for (uint32_t tj = tj_start; tj < tj_end; ++tj) {
            typename Decoder::TileRegs tr_next{};
            if (tj + 1u < tj_end) {
                tile_ptr += stride_words;
                Decoder::load_tile_regs(tr_next, tile_ptr, lane);
            }
            const float4 xv = *reinterpret_cast<const float4*>(xm + (tj << 4u) + lc);
            const uint32_t r0 = Decoder::decode4_u8_regs(tr_cur, st0);
            const uint32_t r1 = Decoder::decode4_u8_regs(tr_cur, st1);
            sum_x += (xv.x + xv.y) + (xv.z + xv.w);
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
    } else if constexpr (!kInputMajor && kBatch > 1u) {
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
            const size_t tidx = kInputMajor
                ? (static_cast<size_t>(tj) * nt_n + ti)
                : (tile_base + tj);
            load_tile_words_wave32<kW>(s_tw, base_st + tidx * kW, lane);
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

template <typename Decoder, bool kInputMajor = false>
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
    constexpr uint32_t kLdsW = HasRegDecode<Decoder>::value ? 1u : (kInputMajor ? Decoder::kTileWords : Tile16BatchConfig<Decoder>::kLdsWords);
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
        tile16_dot_range_wave32<Decoder, kInputMajor>(xm, streams, s_tw[sw], ti, nt_k, 0u, nt_k, lane, centre, acc0, acc1, nt_n);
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

template <typename Decoder, uint32_t kSplitK, bool kInputMajor = false>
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
    constexpr uint32_t kLdsW = HasRegDecode<Decoder>::value ? 1u : (kInputMajor ? Decoder::kTileWords : Tile16BatchConfig<Decoder>::kLdsWords);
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
        tile16_dot_range_wave32<Decoder, kInputMajor>(xm, streams, s_tw[sw], ti, nt_k, tj_start, tj_end, lane, centre, acc0, acc1, nt_n);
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

template <typename Decoder, uint32_t kTilesPerBlock, bool kInputMajor = false>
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
    constexpr uint32_t kLdsW = HasRegDecode<Decoder>::value ? 1u : (kInputMajor ? Decoder::kTileWords : Tile16BatchConfig<Decoder>::kLdsWords);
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
    tile16_dot_range_wave32<Decoder, kInputMajor>(xm, streams, s_tw[sw], ti, nt_k, 0u, nt_k, lane, centre, acc0, acc1, nt_n);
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

template <typename Decoder, uint32_t kTilesPerBlock, bool kInputMajor = false>
__global__ void quant_linear_tile16_gemm_m4_kernel(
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
    constexpr uint32_t kW = Decoder::kTileWords;
    __shared__ uint32_t s_tw[kTilesPerBlock][kW];

    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = blockIdx.x * kTilesPerBlock + sw;
    const uint32_t m_base = blockIdx.y << 2u;
    const uint32_t nt_n = N >> 4u;
    const uint32_t nt_k = K >> 4u;
    if (m_base >= M || ti >= nt_n) return;

    const uint32_t m_cnt = (m_base + 4u <= M) ? 4u : (M - m_base);
    const uint32_t lc = (lane & 3u) << 2u;
    const typename Decoder::StepState st0 = Decoder::prepare(lane);
    const typename Decoder::StepState st1 = Decoder::prepare(lane + 32u);
    const size_t tile_base = static_cast<size_t>(ti) * nt_k;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sum_x[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t tj = 0u; tj < nt_k; ++tj) {
        const size_t tidx = kInputMajor
            ? (static_cast<size_t>(tj) * nt_n + ti)
            : (tile_base + tj);
        load_tile_words_wave32<kW>(s_tw[sw], streams + tidx * kW, lane);
        wave_lds_fence();
        const uint32_t r0 = Decoder::decode4_u8(s_tw[sw], st0);
        const uint32_t r1 = Decoder::decode4_u8(s_tw[sw], st1);
        const float w00 = static_cast<float>(r0 & 0xFFu);
        const float w01 = static_cast<float>((r0 >> 8u) & 0xFFu);
        const float w02 = static_cast<float>((r0 >> 16u) & 0xFFu);
        const float w03 = static_cast<float>((r0 >> 24u) & 0xFFu);
        const float w10 = static_cast<float>(r1 & 0xFFu);
        const float w11 = static_cast<float>((r1 >> 8u) & 0xFFu);
        const float w12 = static_cast<float>((r1 >> 16u) & 0xFFu);
        const float w13 = static_cast<float>((r1 >> 24u) & 0xFFu);
        const uint32_t k_off = (tj << 4u) + lc;
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < m_cnt) {
                const float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(m_base + i) * K + k_off);
                sum_x[i] += (xv.x + xv.y) + (xv.z + xv.w);
                acc0[i] = fmaf(w00, xv.x, acc0[i]);
                acc0[i] = fmaf(w01, xv.y, acc0[i]);
                acc0[i] = fmaf(w02, xv.z, acc0[i]);
                acc0[i] = fmaf(w03, xv.w, acc0[i]);
                acc1[i] = fmaf(w10, xv.x, acc1[i]);
                acc1[i] = fmaf(w11, xv.y, acc1[i]);
                acc1[i] = fmaf(w12, xv.z, acc1[i]);
                acc1[i] = fmaf(w13, xv.w, acc1[i]);
            }
        }
        wave_lds_fence();
    }

#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (i < m_cnt) {
            acc0[i] = fmaf(-centre, sum_x[i], acc0[i]);
            acc1[i] = fmaf(-centre, sum_x[i], acc1[i]);
            acc0[i] += __shfl_xor(acc0[i], 1, 4);
            acc0[i] += __shfl_xor(acc0[i], 2, 4);
            acc1[i] += __shfl_xor(acc1[i], 1, 4);
            acc1[i] += __shfl_xor(acc1[i], 2, 4);
        }
    }

    if ((lane & 3u) == 0u) {
        const uint32_t lr0 = lane >> 2u;
        const uint32_t lr1 = lr0 + 8u;
        const uint32_t row0 = (ti << 4u) + lr0;
        const uint32_t row1 = (ti << 4u) + lr1;
        __half hs0 = *reinterpret_cast<const __half*>(&s_row_f16[row0]);
        __half hs1 = *reinterpret_cast<const __half*>(&s_row_f16[row1]);
        const float sc0 = unit * __half2float(hs0);
        const float sc1 = unit * __half2float(hs1);
        const bool neg0 = (direct_out != 0u && sign_out_bits != nullptr && read_sign_bit(sign_out_bits, row0));
        const bool neg1 = (direct_out != 0u && sign_out_bits != nullptr && read_sign_bit(sign_out_bits, row1));
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < m_cnt) {
                float v0 = acc0[i] * sc0;
                float v1 = acc1[i] * sc1;
                if (neg0) v0 = -v0;
                if (neg1) v1 = -v1;
                const size_t base = static_cast<size_t>(m_base + i) * N;
                if (y_f32 != nullptr) {
                    y_f32[base + row0] = v0;
                    y_f32[base + row1] = v1;
                } else {
                    y_bf16[base + row0] = __float2bfloat16(v0);
                    y_bf16[base + row1] = __float2bfloat16(v1);
                }
            }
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
    if (blk == 128u) {
        hipLaunchKernelGGL(
            fwht_rot_bf16_to_f32_kernel, dim3(D >> 7u, M, 1u), dim3(32u), 0, stream,
            x, sign_bits, y, M, D, 128u);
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

static __global__ void quant_f32_to_bf16_vec_kernel(
    const float* __restrict__ src,
    __hip_bfloat16* __restrict__ dst,
    size_t n_elems) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) << 2u;
    if (idx + 3u < n_elems) {
        const float4 v = *reinterpret_cast<const float4*>(src + idx);
        uint2 packed;
        uint32_t u0 = __float_as_uint(v.x);
        u0 += 0x7FFFu + ((u0 >> 16) & 1u);
        uint32_t u1 = __float_as_uint(v.y);
        u1 += 0x7FFFu + ((u1 >> 16) & 1u);
        uint32_t u2 = __float_as_uint(v.z);
        u2 += 0x7FFFu + ((u2 >> 16) & 1u);
        uint32_t u3 = __float_as_uint(v.w);
        u3 += 0x7FFFu + ((u3 >> 16) & 1u);
        packed.x = (u0 >> 16) | (u1 & 0xFFFF0000u);
        packed.y = (u2 >> 16) | (u3 & 0xFFFF0000u);
        *reinterpret_cast<uint2*>(dst + idx) = packed;
    } else {
        for (size_t i = idx; i < n_elems; ++i) {
            dst[i] = __float2bfloat16(src[i]);
        }
    }
}

template <typename Decoder>
__global__ void quant_linear_im_dequant_bf16_kernel(
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ s_row_f16,
    __hip_bfloat16* __restrict__ w_out,
    uint32_t ti0,
    uint32_t chunk_nt_n,
    uint32_t nt_n,
    uint32_t nt_k,
    uint32_t K,
    float unit,
    float centre) {
    const uint32_t sw = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t local_ti = blockIdx.x * (blockDim.x >> 5u) + sw;
    const uint32_t tj = blockIdx.y;
    if (local_ti >= chunk_nt_n || tj >= nt_k) return;
    const uint32_t ti = ti0 + local_ti;
    const size_t tile_idx = static_cast<size_t>(tj) * nt_n + ti;
    const uint32_t* tw = streams + tile_idx * Decoder::kTileWords;
    typename Decoder::TileRegs tr;
    Decoder::load_tile_regs(tr, tw, lane);
    const typename Decoder::StepState st0 = Decoder::prepare(lane);
    const typename Decoder::StepState st1 = Decoder::prepare(lane + 32u);
    const uint32_t r0 = Decoder::decode4_u8_regs(tr, st0);
    const uint32_t r1 = Decoder::decode4_u8_regs(tr, st1);
    const uint32_t lr = lane >> 2u;
    const uint32_t lc = (lane & 3u) << 2u;
    const uint32_t g_row0 = (ti << 4u) + lr;
    const uint32_t g_row1 = g_row0 + 8u;
    __half hs0 = *reinterpret_cast<const __half*>(&s_row_f16[g_row0]);
    __half hs1 = *reinterpret_cast<const __half*>(&s_row_f16[g_row1]);
    const float sc0 = unit * __half2float(hs0);
    const float sc1 = unit * __half2float(hs1);
    const size_t off0 = static_cast<size_t>((local_ti << 4u) + lr) * K + (tj << 4u) + lc;
    const size_t off1 = static_cast<size_t>((local_ti << 4u) + lr + 8u) * K + (tj << 4u) + lc;
    auto pack4_bf16 = [](float a, float b, float c, float d) -> uint2 {
        uint32_t u0 = __float_as_uint(a); u0 += 0x7FFFu + ((u0 >> 16) & 1u);
        uint32_t u1 = __float_as_uint(b); u1 += 0x7FFFu + ((u1 >> 16) & 1u);
        uint32_t u2 = __float_as_uint(c); u2 += 0x7FFFu + ((u2 >> 16) & 1u);
        uint32_t u3 = __float_as_uint(d); u3 += 0x7FFFu + ((u3 >> 16) & 1u);
        return make_uint2((u0 >> 16) | (u1 & 0xFFFF0000u), (u2 >> 16) | (u3 & 0xFFFF0000u));
    };
    *reinterpret_cast<uint2*>(w_out + off0) = pack4_bf16(
        (static_cast<float>(r0 & 0xFFu) - centre) * sc0,
        (static_cast<float>((r0 >> 8u) & 0xFFu) - centre) * sc0,
        (static_cast<float>((r0 >> 16u) & 0xFFu) - centre) * sc0,
        (static_cast<float>((r0 >> 24u) & 0xFFu) - centre) * sc0);
    *reinterpret_cast<uint2*>(w_out + off1) = pack4_bf16(
        (static_cast<float>(r1 & 0xFFu) - centre) * sc1,
        (static_cast<float>((r1 >> 8u) & 0xFFu) - centre) * sc1,
        (static_cast<float>((r1 >> 16u) & 0xFFu) - centre) * sc1,
        (static_cast<float>((r1 >> 24u) & 0xFFu) - centre) * sc1);
}

static __global__ void fwht_rot_bf16_to_out_kernel(
    const __hip_bfloat16* __restrict__ x,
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
            float v = __bfloat162float(x[off + i]);
            if (read_sign_bit(sign_bits, base + i)) v = -v;
            if (y_f32 != nullptr) y_f32[off + i] = v;
            else y_bf16[off + i] = __float2bfloat16(v);
        }
        return;
    }
    if (B == 128u && blockDim.x == 32u) {
        const uint32_t lane = threadIdx.x;
        const uint32_t i0 = lane << 2u;
        const uint2 raw = *reinterpret_cast<const uint2*>(x + off + i0);
        float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
        float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u);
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
            uint32_t u0 = __float_as_uint(v0); u0 += 0x7FFFu + ((u0 >> 16) & 1u);
            uint32_t u1 = __float_as_uint(v1); u1 += 0x7FFFu + ((u1 >> 16) & 1u);
            uint32_t u2 = __float_as_uint(v2); u2 += 0x7FFFu + ((u2 >> 16) & 1u);
            uint32_t u3 = __float_as_uint(v3); u3 += 0x7FFFu + ((u3 >> 16) & 1u);
            *reinterpret_cast<uint2*>(y_bf16 + off + i0) =
                make_uint2((u0 >> 16) | (u1 & 0xFFFF0000u), (u2 >> 16) | (u3 & 0xFFFF0000u));
        }
        return;
    }
    for (uint32_t i = threadIdx.x; i < B; i += blockDim.x) sbuf[i] = __bfloat162float(x[off + i]);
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

inline void launch_fwht_rot_bf16_to_out(
    const __hip_bfloat16* x,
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
            fwht_rot_bf16_to_out_kernel, dim3(1u, M, 1u), dim3(256u), 0, stream,
            x, sign_bits, y_bf16, y_f32, M, D, 1u);
        return;
    }
    if (blk == 128u) {
        hipLaunchKernelGGL(
            fwht_rot_bf16_to_out_kernel, dim3(D >> 7u, M, 1u), dim3(32u), 0, stream,
            x, sign_bits, y_bf16, y_f32, M, D, 128u);
        return;
    }
    dim3 grid(D / blk, M, 1u);
    uint32_t threads = (blk >= 128u) ? std::min<uint32_t>(blk >> 2u, 256u) : std::max<uint32_t>(blk >> 1u, 1u);
    if (blk >= 128u) threads = (threads < 32u) ? 32u : (threads & ~31u);
    hipLaunchKernelGGL(
        fwht_rot_bf16_to_out_kernel, grid, dim3(threads), static_cast<size_t>(blk) * sizeof(float), stream,
        x, sign_bits, y_bf16, y_f32, M, D, blk);
}

struct Fitq2PrefillHipblasCache {
    struct StreamEntry {
        hipblasHandle_t handle = nullptr;
        __hip_bfloat16* w_buf = nullptr;
        size_t w_cap = 0u;
        __hip_bfloat16* x_buf = nullptr;
        size_t x_cap = 0u;
    };

    std::mutex mu;
    std::unordered_map<hipStream_t, StreamEntry> streams;

    static Fitq2PrefillHipblasCache& instance() {
        static Fitq2PrefillHipblasCache cache;
        return cache;
    }

    StreamEntry* ensure(hipStream_t stream, size_t w_elems, size_t x_elems) {
        StreamEntry& e = streams[stream];
        if (!e.handle) {
            if (hipblasCreate(&e.handle) != HIPBLAS_STATUS_SUCCESS) {
                e.handle = nullptr;
                return nullptr;
            }
        }
        if (w_elems > e.w_cap) {
            if (e.w_buf) {
                (void)hipFree(e.w_buf);
                e.w_buf = nullptr;
                e.w_cap = 0u;
            }
            if (hipMalloc(&e.w_buf, w_elems * sizeof(__hip_bfloat16)) != hipSuccess) {
                e.w_buf = nullptr;
                return nullptr;
            }
            e.w_cap = w_elems;
        }
        if (x_elems > e.x_cap) {
            if (e.x_buf) {
                (void)hipFree(e.x_buf);
                e.x_buf = nullptr;
                e.x_cap = 0u;
            }
            if (hipMalloc(&e.x_buf, x_elems * sizeof(__hip_bfloat16)) != hipSuccess) {
                e.x_buf = nullptr;
                return nullptr;
            }
            e.x_cap = x_elems;
        }
        return &e;
    }
};

/**
 * Policy-based ROCm QuantLinear launcher for 16x16 tiled weight formats.
 */
template <typename Decoder, bool kInputMajor = false>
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

    if constexpr (kInputMajor && HasRegDecode<Decoder>::value) {
        hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
        const bool is_capturing =
            (hipStreamIsCapturing(stream, &cap_status) == hipSuccess && cap_status != hipStreamCaptureStatusNone);
        if (!is_capturing && M >= 16u && (N & 15u) == 0u && (K & 15u) == 0u) {
            constexpr size_t kMaxChunkElems = 32u * 1024u * 1024u;
            const uint32_t max_chunk_nt_n = std::max<uint32_t>(
                1u, static_cast<uint32_t>(kMaxChunkElems / (static_cast<size_t>(K) * 16u)));
            const uint32_t chunk_nt_n_cap = std::min<uint32_t>(nt_n, max_chunk_nt_n);
            const size_t w_elems = static_cast<size_t>(chunk_nt_n_cap) * 16u * K;
            const size_t x_elems = static_cast<size_t>(M) * K;
            auto& cache = Fitq2PrefillHipblasCache::instance();
            std::lock_guard<std::mutex> lock(cache.mu);
            if (auto* entry = cache.ensure(stream, w_elems, x_elems)) {
                const uint32_t x_vecs = static_cast<uint32_t>((x_elems + 3u) >> 2u);
                hipLaunchKernelGGL(
                    quant_f32_to_bf16_vec_kernel,
                    dim3((x_vecs + 255u) >> 8u, 1u, 1u), dim3(256u), 0, stream,
                    x_rot, entry->x_buf, x_elems);
                (void)hipblasSetStream(entry->handle, stream);
                const bool direct_bf16 = (rout == 1u && y_bf16 != nullptr && y_f32 == nullptr && sign_out_bits == nullptr);
                __hip_bfloat16* y_gemm_bf16 = direct_bf16
                    ? y_bf16
                    : reinterpret_cast<__hip_bfloat16*>(y_tilde_scratch);
                const float alpha = 1.0f;
                const float beta = 0.0f;
                for (uint32_t ti0 = 0u; ti0 < nt_n; ti0 += chunk_nt_n_cap) {
                    const uint32_t cur_nt_n = std::min<uint32_t>(chunk_nt_n_cap, nt_n - ti0);
                    const uint32_t cur_N = cur_nt_n << 4u;
                    hipLaunchKernelGGL(
                        (quant_linear_im_dequant_bf16_kernel<Decoder>),
                        dim3((cur_nt_n + 3u) >> 2u, nt_k, 1u), dim3(128u), 0, stream,
                        streams, s_row_f16, entry->w_buf, ti0, cur_nt_n, nt_n, nt_k, K, unit, centre);
                    (void)hipblasGemmEx(
                        entry->handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                        static_cast<int>(cur_N), static_cast<int>(M), static_cast<int>(K),
                        &alpha,
                        entry->w_buf, HIP_R_16BF, static_cast<int>(K),
                        entry->x_buf, HIP_R_16BF, static_cast<int>(K),
                        &beta,
                        y_gemm_bf16 + (ti0 << 4u), HIP_R_16BF, static_cast<int>(N),
                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
                }
                if (!direct_bf16) {
                    launch_fwht_rot_bf16_to_out(y_gemm_bf16, sign_out_bits, y_bf16, y_f32, M, N, rout, stream);
                }
                return;
            }
        }
    }

    if (rout == 1u) {
        if (M >= 4u) {
            constexpr uint32_t kTiles = 2u;
            dim3 grid((nt_n + kTiles - 1u) / kTiles, (M + 3u) >> 2u, 1u);
            hipLaunchKernelGGL(
                (quant_linear_tile16_gemm_m4_kernel<Decoder, kTiles, kInputMajor>), grid, dim3(kTiles * 32u), 0, stream,
                x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre, 1u);
        } else if (M <= 2u && nt_n <= 128u && nt_k >= 32u) {
            constexpr uint32_t kSplit = 8u;
            hipLaunchKernelGGL(
                (quant_linear_tile16_splitk_kernel<Decoder, kSplit, kInputMajor>), dim3(nt_n, M, 1u), dim3(kSplit * 32u), 0, stream,
                x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre, 1u);
        } else if (M <= 2u && nt_n <= 256u && nt_k >= 128u) {
            constexpr uint32_t kSplit = 4u;
            hipLaunchKernelGGL(
                (quant_linear_tile16_splitk_kernel<Decoder, kSplit, kInputMajor>), dim3(nt_n, M, 1u), dim3(kSplit * 32u), 0, stream,
                x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre, 1u);
        } else if (M <= 2u && nt_n <= 512u && nt_k >= 128u) {
            constexpr uint32_t kSplit = 2u;
            hipLaunchKernelGGL(
                (quant_linear_tile16_splitk_kernel<Decoder, kSplit, kInputMajor>), dim3(nt_n, M, 1u), dim3(kSplit * 32u), 0, stream,
                x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre, 1u);
        } else {
            constexpr uint32_t kTiles = 2u;
            dim3 grid((nt_n + kTiles - 1u) / kTiles, M, 1u);
            hipLaunchKernelGGL(
                (quant_linear_tile16_gemv_kernel<Decoder, kTiles, kInputMajor>), grid, dim3(kTiles * 32u), 0, stream,
                x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre, 1u);
        }
        return;
    }

    const uint32_t rot128_blocks = (N >> 7u) * M;
    const uint32_t rot128_min_blocks = (kInputMajor && HasRegDecode<Decoder>::value) ? 128u : 40u;
    if (rout == 128u && (N & 127u) == 0u && M < 4u && rot128_blocks >= rot128_min_blocks) {
        dim3 grid(N >> 7u, M, 1u);
        hipLaunchKernelGGL(
            (quant_linear_tile16_rot128_kernel<Decoder, kInputMajor>), grid, dim3(256u), 0, stream,
            x_rot, streams, s_row_f16, sign_out_bits, y_bf16, y_f32, M, N, K, unit, centre);
        return;
    }

    if (M >= 4u) {
        constexpr uint32_t kTiles = 2u;
        dim3 grid((nt_n + kTiles - 1u) / kTiles, (M + 3u) >> 2u, 1u);
        hipLaunchKernelGGL(
            (quant_linear_tile16_gemm_m4_kernel<Decoder, kTiles, kInputMajor>), grid, dim3(kTiles * 32u), 0, stream,
            x_rot, streams, s_row_f16, nullptr, nullptr, y_tilde_scratch, M, N, K, unit, centre, 0u);
    } else if (M <= 2u && nt_n <= 128u && nt_k >= 32u) {
        constexpr uint32_t kSplit = 8u;
        hipLaunchKernelGGL(
            (quant_linear_tile16_splitk_kernel<Decoder, kSplit, kInputMajor>), dim3(nt_n, M, 1u), dim3(kSplit * 32u), 0, stream,
            x_rot, streams, s_row_f16, nullptr, nullptr, y_tilde_scratch, M, N, K, unit, centre, 0u);
    } else if (M <= 2u && nt_n <= 256u && nt_k >= 128u) {
        constexpr uint32_t kSplit = 4u;
        hipLaunchKernelGGL(
            (quant_linear_tile16_splitk_kernel<Decoder, kSplit, kInputMajor>), dim3(nt_n, M, 1u), dim3(kSplit * 32u), 0, stream,
            x_rot, streams, s_row_f16, nullptr, nullptr, y_tilde_scratch, M, N, K, unit, centre, 0u);
    } else if (M <= 2u && nt_n <= 512u && nt_k >= 128u) {
        constexpr uint32_t kSplit = 2u;
        hipLaunchKernelGGL(
            (quant_linear_tile16_splitk_kernel<Decoder, kSplit, kInputMajor>), dim3(nt_n, M, 1u), dim3(kSplit * 32u), 0, stream,
            x_rot, streams, s_row_f16, nullptr, nullptr, y_tilde_scratch, M, N, K, unit, centre, 0u);
    } else {
        constexpr uint32_t kTiles = 2u;
        dim3 grid((nt_n + kTiles - 1u) / kTiles, M, 1u);
        hipLaunchKernelGGL(
            (quant_linear_tile16_gemv_kernel<Decoder, kTiles, kInputMajor>), grid, dim3(kTiles * 32u), 0, stream,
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

template <typename T, typename = void>
struct HasGroupedM8 : std::false_type {};

template <typename T>
struct HasGroupedM8<T, std::void_t<decltype(T::kHasGroupedM8)>>
    : std::bool_constant<T::kHasGroupedM8> {};

template <typename Decoder, bool kInputMajor = false>
__device__ __forceinline__ void moe_tile16_dot_range_wave32(
    const float* __restrict__ xm,
    const uint32_t* __restrict__ base_st,
    uint32_t* __restrict__ s_tw0,
    uint32_t ti,
    uint32_t nt_k,
    uint32_t tj_start,
    uint32_t tj_end,
    uint32_t lane,
    float centre,
    bool valid_tile,
    float& acc0,
    float& acc1,
    uint32_t nt_n = 0u) {
    if (!valid_tile || tj_start >= tj_end) {
        acc0 = 0.0f;
        acc1 = 0.0f;
        return;
    }
    tile16_dot_range_wave32<Decoder, kInputMajor>(
        xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, acc0, acc1, nt_n);
}

template <typename Decoder, bool kInputMajor = true>
__device__ __forceinline__ void moe_tile16_dot_m8_wave32(
    const float* const __restrict__ x_ptrs[8],
    uint32_t cnt,
    const uint32_t* __restrict__ base_st,
    uint32_t ti,
    uint32_t nt_k,
    uint32_t lane,
    float centre,
    bool valid_tile,
    float acc0[8],
    float acc1[8],
    uint32_t nt_n) {
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }
    if (!valid_tile || nt_k == 0u || cnt == 0u) return;
    constexpr uint32_t kW = Decoder::kTileWords;
    const uint32_t lc = (lane & 3u) << 2u;
    const typename Decoder::StepState st0 = Decoder::prepare(lane);
    const typename Decoder::StepState st1 = Decoder::prepare(lane + 32u);
    const size_t stride_words = (kInputMajor ? static_cast<size_t>(nt_n) : static_cast<size_t>(1u)) * kW;
    const size_t tidx0 = kInputMajor ? static_cast<size_t>(ti) : (static_cast<size_t>(ti) * nt_k);
    const uint32_t* tile_ptr = base_st + tidx0 * kW;
    float sum_x[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    typename Decoder::TileRegs tr_cur;
    Decoder::load_tile_regs(tr_cur, tile_ptr, lane);
    for (uint32_t tj = 0u; tj < nt_k; ++tj) {
        typename Decoder::TileRegs tr_next{};
        if (tj + 1u < nt_k) {
            tile_ptr += stride_words;
            Decoder::load_tile_regs(tr_next, tile_ptr, lane);
        }
        const uint32_t r0 = Decoder::decode4_u8_regs(tr_cur, st0);
        const uint32_t r1 = Decoder::decode4_u8_regs(tr_cur, st1);
        const float w00 = static_cast<float>(r0 & 0xFFu);
        const float w01 = static_cast<float>((r0 >> 8u) & 0xFFu);
        const float w02 = static_cast<float>((r0 >> 16u) & 0xFFu);
        const float w03 = static_cast<float>((r0 >> 24u) & 0xFFu);
        const float w10 = static_cast<float>(r1 & 0xFFu);
        const float w11 = static_cast<float>((r1 >> 8u) & 0xFFu);
        const float w12 = static_cast<float>((r1 >> 16u) & 0xFFu);
        const float w13 = static_cast<float>((r1 >> 24u) & 0xFFu);
        const uint32_t k_off = (tj << 4u) + lc;
        if (cnt == 8u) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const float4 xv = *reinterpret_cast<const float4*>(x_ptrs[i] + k_off);
                sum_x[i] += (xv.x + xv.y) + (xv.z + xv.w);
                acc0[i] = fmaf(w00, xv.x, acc0[i]);
                acc0[i] = fmaf(w01, xv.y, acc0[i]);
                acc0[i] = fmaf(w02, xv.z, acc0[i]);
                acc0[i] = fmaf(w03, xv.w, acc0[i]);
                acc1[i] = fmaf(w10, xv.x, acc1[i]);
                acc1[i] = fmaf(w11, xv.y, acc1[i]);
                acc1[i] = fmaf(w12, xv.z, acc1[i]);
                acc1[i] = fmaf(w13, xv.w, acc1[i]);
            }
        } else {
            for (uint32_t i = 0u; i < cnt; ++i) {
                const float4 xv = *reinterpret_cast<const float4*>(x_ptrs[i] + k_off);
                sum_x[i] += (xv.x + xv.y) + (xv.z + xv.w);
                acc0[i] = fmaf(w00, xv.x, acc0[i]);
                acc0[i] = fmaf(w01, xv.y, acc0[i]);
                acc0[i] = fmaf(w02, xv.z, acc0[i]);
                acc0[i] = fmaf(w03, xv.w, acc0[i]);
                acc1[i] = fmaf(w10, xv.x, acc1[i]);
                acc1[i] = fmaf(w11, xv.y, acc1[i]);
                acc1[i] = fmaf(w12, xv.z, acc1[i]);
                acc1[i] = fmaf(w13, xv.w, acc1[i]);
            }
        }
        tr_cur = tr_next;
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (i < cnt) {
            acc0[i] = fmaf(-centre, sum_x[i], acc0[i]);
            acc1[i] = fmaf(-centre, sum_x[i], acc1[i]);
            acc0[i] += __shfl_xor(acc0[i], 1, 4);
            acc0[i] += __shfl_xor(acc0[i], 2, 4);
            acc1[i] += __shfl_xor(acc1[i], 1, 4);
            acc1[i] += __shfl_xor(acc1[i], 2, 4);
        }
    }
}

struct Fitq2MoeGroupScratch {
    struct StreamEntry {
        int32_t* sorted_slots = nullptr;
        int32_t* tile_e = nullptr;
        uint32_t* tile_off = nullptr;
        uint32_t* tile_cnt = nullptr;
        uint32_t* n_work_tiles = nullptr;
        uint32_t cap = 0u;
    };

    std::mutex mu;
    std::unordered_map<hipStream_t, StreamEntry> streams;

    static Fitq2MoeGroupScratch& instance() {
        static Fitq2MoeGroupScratch s;
        return s;
    }

    StreamEntry* ensure(hipStream_t stream, uint32_t slots) {
        StreamEntry& e = streams[stream];
        if (!e.n_work_tiles) {
            if (hipMalloc(&e.n_work_tiles, sizeof(uint32_t)) != hipSuccess) {
                e.n_work_tiles = nullptr;
                return nullptr;
            }
        }
        if (slots > e.cap) {
            if (e.sorted_slots) (void)hipFree(e.sorted_slots);
            if (e.tile_e) (void)hipFree(e.tile_e);
            if (e.tile_off) (void)hipFree(e.tile_off);
            if (e.tile_cnt) (void)hipFree(e.tile_cnt);
            e.sorted_slots = nullptr;
            e.tile_e = nullptr;
            e.tile_off = nullptr;
            e.tile_cnt = nullptr;
            e.cap = 0u;
            const uint32_t new_cap = std::max<uint32_t>(slots, 4096u);
            if (hipMalloc(&e.sorted_slots, static_cast<size_t>(new_cap) * sizeof(int32_t)) != hipSuccess ||
                hipMalloc(&e.tile_e, static_cast<size_t>(new_cap) * sizeof(int32_t)) != hipSuccess ||
                hipMalloc(&e.tile_off, static_cast<size_t>(new_cap) * sizeof(uint32_t)) != hipSuccess ||
                hipMalloc(&e.tile_cnt, static_cast<size_t>(new_cap) * sizeof(uint32_t)) != hipSuccess) {
                if (e.sorted_slots) (void)hipFree(e.sorted_slots);
                if (e.tile_e) (void)hipFree(e.tile_e);
                if (e.tile_off) (void)hipFree(e.tile_off);
                if (e.tile_cnt) (void)hipFree(e.tile_cnt);
                e.sorted_slots = nullptr;
                e.tile_e = nullptr;
                e.tile_off = nullptr;
                e.tile_cnt = nullptr;
                return nullptr;
            }
            e.cap = new_cap;
        }
        return &e;
    }
};

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
#define WARPGRID_ROCM_QUANT_GFX11_WMMA 1
#else
#define WARPGRID_ROCM_QUANT_GFX11_WMMA 0
#endif

inline bool rocm_quant_is_gfx11_wmma() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            cached = (prop.warpSize == 32 &&
                      prop.gcnArchName[0] == 'g' && prop.gcnArchName[1] == 'f' &&
                      prop.gcnArchName[2] == 'x' && prop.gcnArchName[3] == '1' &&
                      prop.gcnArchName[4] == '1') ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}

template <typename Decoder, bool kInputMajor = true>
__device__ __forceinline__ void moe_tile16_decode_bf16_lds_wave32(
    const uint32_t* __restrict__ base_st,
    uint32_t ti,
    uint32_t tj,
    uint32_t nt_k,
    uint32_t nt_n,
    uint32_t lane,
    float centre,
    uint16_t* __restrict__ s_w_tile) {
    constexpr uint32_t kW = Decoder::kTileWords;
    const size_t tidx = kInputMajor
        ? (static_cast<size_t>(tj) * nt_n + ti)
        : (static_cast<size_t>(ti) * nt_k + tj);
    typename Decoder::TileRegs tr;
    Decoder::load_tile_regs(tr, base_st + tidx * kW, lane);
    const typename Decoder::StepState st0 = Decoder::prepare(lane);
    const typename Decoder::StepState st1 = Decoder::prepare(lane + 32u);
    const uint32_t r0 = Decoder::decode4_u8_regs(tr, st0);
    const uint32_t r1 = Decoder::decode4_u8_regs(tr, st1);
    const uint32_t lr = lane >> 2u;
    const uint32_t lc = (lane & 3u) << 2u;
    auto pack4_bf16 = [](float a, float b, float c, float d) -> uint2 {
        uint32_t u0 = __float_as_uint(a); u0 += 0x7FFFu + ((u0 >> 16) & 1u);
        uint32_t u1 = __float_as_uint(b); u1 += 0x7FFFu + ((u1 >> 16) & 1u);
        uint32_t u2 = __float_as_uint(c); u2 += 0x7FFFu + ((u2 >> 16) & 1u);
        uint32_t u3 = __float_as_uint(d); u3 += 0x7FFFu + ((u3 >> 16) & 1u);
        return make_uint2((u0 >> 16) | (u1 & 0xFFFF0000u), (u2 >> 16) | (u3 & 0xFFFF0000u));
    };
    *reinterpret_cast<uint2*>(s_w_tile + (lr << 4u) + lc) = pack4_bf16(
        static_cast<float>(r0 & 0xFFu) - centre,
        static_cast<float>((r0 >> 8u) & 0xFFu) - centre,
        static_cast<float>((r0 >> 16u) & 0xFFu) - centre,
        static_cast<float>((r0 >> 24u) & 0xFFu) - centre);
    *reinterpret_cast<uint2*>(s_w_tile + ((lr + 8u) << 4u) + lc) = pack4_bf16(
        static_cast<float>(r1 & 0xFFu) - centre,
        static_cast<float>((r1 >> 8u) & 0xFFu) - centre,
        static_cast<float>((r1 >> 16u) & 0xFFu) - centre,
        static_cast<float>((r1 >> 24u) & 0xFFu) - centre);
}

union Fitq2MoeWmmaSmem {
    struct {
        uint16_t s_x[2][32][16];
        uint16_t s_w[2][8][16][16];
    } k;
    float s_y[32][128];
};

template <typename DecoderDispatcher, typename ExpertDesc, bool kDownRot128>
__global__ __launch_bounds__(256) void quant_moe_grouped_wmma_gfx11_kernel(
    const float* __restrict__ x_rot,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_off,
    const uint32_t* __restrict__ tile_cnt,
    const uint32_t* __restrict__ d_n_work_tiles,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ srow,
    const uint32_t* __restrict__ dn_osigns,
    float* __restrict__ y_out,
    uint32_t K_top,
    uint32_t N,
    uint32_t K) {
#if WARPGRID_ROCM_QUANT_GFX11_WMMA
    using Bf16x16 = short __attribute__((ext_vector_type(16)));
    using F32x8 = float __attribute__((ext_vector_type(8)));
    struct Row16 { uint4 lo; uint4 hi; };

    __shared__ Fitq2MoeWmmaSmem smem;
    __shared__ uint32_t s_sl[32];
    __shared__ uint32_t s_xrow[32];

    const uint32_t blk = blockIdx.x;
    const uint32_t wt = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = (blk << 3u) + sw;
    const uint32_t nt_n = N >> 4u;
    const uint32_t nt_k = K >> 4u;
    if ((blk << 7u) >= N || wt >= *d_n_work_tiles) return;

    const int32_t eid = tile_e[wt];
    const uint32_t off = tile_off[wt];
    const uint32_t cnt = tile_cnt[wt];
    if (eid < 0 || cnt == 0u) return;

    if (tid < 32u) {
        const uint32_t s = (tid < cnt) ? static_cast<uint32_t>(sorted_slots[off + tid]) : 0u;
        s_sl[tid] = s;
        s_xrow[tid] = kDownRot128 ? s : (s / K_top);
    }
    __syncthreads();

    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    const uint32_t code_id = kDownRot128 ? d.dn_code_id : d.gu_code_id;
    const float centre = kDownRot128 ? d.dn_centre : d.gu_centre;
    const float unit = kDownRot128 ? d.dn_unit : d.gu_unit;
    const uint32_t* base_st = streams + (kDownRot128 ? d.dn_streams_off : d.gu_streams_off);
    const uint16_t* base_sr = srow + (kDownRot128 ? d.dn_srow_off : d.gu_srow_off);

    F32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    F32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint32_t xm_idx = tid >> 2u;
    const uint32_t xk_off = (tid & 3u) << 2u;
    const float* x_row_ptr = (tid < 128u && xm_idx < cnt)
        ? (x_rot + static_cast<size_t>(s_xrow[xm_idx]) * K + xk_off)
        : nullptr;
    const uint32_t ml = lane & 15u;
    const uint32_t half = lane >> 4u;
    const bool valid_ti = (ti < nt_n);

    for (uint32_t tj = 0u; tj < nt_k; ++tj) {
        const uint32_t buf = tj & 1u;
        if (tid < 128u) {
            uint2 packed = make_uint2(0u, 0u);
            if (x_row_ptr != nullptr) {
                const float4 xv = *reinterpret_cast<const float4*>(x_row_ptr + (tj << 4u));
                uint32_t u0 = __float_as_uint(xv.x); u0 += 0x7FFFu + ((u0 >> 16) & 1u);
                uint32_t u1 = __float_as_uint(xv.y); u1 += 0x7FFFu + ((u1 >> 16) & 1u);
                uint32_t u2 = __float_as_uint(xv.z); u2 += 0x7FFFu + ((u2 >> 16) & 1u);
                uint32_t u3 = __float_as_uint(xv.w); u3 += 0x7FFFu + ((u3 >> 16) & 1u);
                packed.x = (u0 >> 16) | (u1 & 0xFFFF0000u);
                packed.y = (u2 >> 16) | (u3 & 0xFFFF0000u);
            }
            *reinterpret_cast<uint2*>(&smem.k.s_x[buf][xm_idx][xk_off]) = packed;
        }
        if (valid_ti) {
            DecoderDispatcher::dispatch_decode_bf16_lds(
                code_id, base_st, ti, tj, nt_k, nt_n, lane, centre, &smem.k.s_w[buf][sw][0][0]);
        }
        __syncthreads();

        if (valid_ti) {
            const uint4* w_ptr = reinterpret_cast<const uint4*>(&smem.k.s_w[buf][sw][ml][0]);
            const uint4* x0_ptr = reinterpret_cast<const uint4*>(&smem.k.s_x[buf][ml][0]);
            const Bf16x16 b_frag = __builtin_bit_cast(Bf16x16, Row16{w_ptr[0], w_ptr[1]});
            const Bf16x16 a0 = __builtin_bit_cast(Bf16x16, Row16{x0_ptr[0], x0_ptr[1]});
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b_frag, acc0);
            if (cnt > 16u) {
                const uint4* x1_ptr = reinterpret_cast<const uint4*>(&smem.k.s_x[buf][16u + ml][0]);
                const Bf16x16 a1 = __builtin_bit_cast(Bf16x16, Row16{x1_ptr[0], x1_ptr[1]});
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b_frag, acc1);
            }
        }
    }

    if constexpr (!kDownRot128) {
        if (valid_ti) {
            const uint32_t row = (ti << 4u) + ml;
            __half hs = *reinterpret_cast<const __half*>(&base_sr[row]);
            const float sc = unit * __half2float(hs);
            const float* p0 = reinterpret_cast<const float*>(&acc0);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = (j << 1u) + half;
                if (m < cnt) {
                    y_out[static_cast<size_t>(s_sl[m]) * N + row] = p0[j] * sc;
                }
            }
            if (cnt > 16u) {
                const float* p1 = reinterpret_cast<const float*>(&acc1);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t m = 16u + (j << 1u) + half;
                    if (m < cnt) {
                        y_out[static_cast<size_t>(s_sl[m]) * N + row] = p1[j] * sc;
                    }
                }
            }
        }
    } else {
        __syncthreads();
        if (valid_ti) {
            const uint32_t row = (ti << 4u) + ml;
            __half hs = *reinterpret_cast<const __half*>(&base_sr[row]);
            const float sc = unit * __half2float(hs);
            const float* p0 = reinterpret_cast<const float*>(&acc0);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t m = (j << 1u) + half;
                if (m < cnt) {
                    smem.s_y[m][(sw << 4u) + ml] = p0[j] * sc;
                }
            }
            if (cnt > 16u) {
                const float* p1 = reinterpret_cast<const float*>(&acc1);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t m = 16u + (j << 1u) + half;
                    if (m < cnt) {
                        smem.s_y[m][(sw << 4u) + ml] = p1[j] * sc;
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t base = blk << 7u;
        const uint32_t i0 = lane << 2u;
        const uint32_t* os = (dn_osigns != nullptr) ? (dn_osigns + d.dn_osigns_off) : nullptr;
        const bool neg0 = (os != nullptr) && read_sign_bit(os, base + i0 + 0u);
        const bool neg1 = (os != nullptr) && read_sign_bit(os, base + i0 + 1u);
        const bool neg2 = (os != nullptr) && read_sign_bit(os, base + i0 + 2u);
        const bool neg3 = (os != nullptr) && read_sign_bit(os, base + i0 + 3u);
        for (uint32_t m = sw; m < cnt; m += 8u) {
            float v0 = smem.s_y[m][i0 + 0u];
            float v1 = smem.s_y[m][i0 + 1u];
            float v2 = smem.s_y[m][i0 + 2u];
            float v3 = smem.s_y[m][i0 + 3u];
            fwht_wave32_4x(v0, v1, v2, v3);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            if (neg0) v0 = -v0;
            if (neg1) v1 = -v1;
            if (neg2) v2 = -v2;
            if (neg3) v3 = -v3;
            *reinterpret_cast<float4*>(y_out + static_cast<size_t>(s_sl[m]) * N + base + i0) =
                make_float4(v0, v1, v2, v3);
        }
    }
#else
    (void)x_rot; (void)sorted_slots; (void)tile_e; (void)tile_off; (void)tile_cnt;
    (void)d_n_work_tiles; (void)descs; (void)streams; (void)srow; (void)dn_osigns;
    (void)y_out; (void)K_top; (void)N; (void)K;
#endif
}

static __global__ void quant_moe_group_slots_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ tile_e,
    uint32_t* __restrict__ tile_off,
    uint32_t* __restrict__ tile_cnt,
    uint32_t* __restrict__ d_n_work_tiles,
    uint32_t slots,
    uint32_t tile_m) {
    constexpr uint32_t kMaxE = 512u;
    __shared__ uint32_t s_cnt[kMaxE];
    __shared__ uint32_t s_off[kMaxE];
    __shared__ uint32_t s_cur[kMaxE];

    for (uint32_t e = threadIdx.x; e < kMaxE; e += blockDim.x) {
        s_cnt[e] = 0u;
    }
    __syncthreads();

    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        const int32_t eid = topk_ids[s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < kMaxE) {
            atomicAdd(&s_cnt[static_cast<uint32_t>(eid)], 1u);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        uint32_t acc = 0u;
        uint32_t wt = 0u;
        for (uint32_t e = 0u; e < kMaxE; ++e) {
            const uint32_t c = s_cnt[e];
            s_off[e] = acc;
            s_cur[e] = acc;
            for (uint32_t k = 0u; k < c; k += tile_m) {
                tile_e[wt] = static_cast<int32_t>(e);
                tile_off[wt] = acc + k;
                tile_cnt[wt] = (k + tile_m <= c) ? tile_m : (c - k);
                ++wt;
            }
            acc += c;
        }
        *d_n_work_tiles = wt;
    }
    __syncthreads();

    for (uint32_t s = threadIdx.x; s < slots; s += blockDim.x) {
        const int32_t eid = topk_ids[s];
        if (eid >= 0 && static_cast<uint32_t>(eid) < kMaxE) {
            const uint32_t pos = atomicAdd(&s_cur[static_cast<uint32_t>(eid)], 1u);
            sorted_slots[pos] = static_cast<int32_t>(s);
        }
    }
}

template <typename DecoderDispatcher, typename ExpertDesc, uint32_t kSplitK>
__global__ void quant_moe_gate_up_splitk_kernel(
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
    __shared__ uint32_t s_tw[kSplitK][kMaxLdsW];
    __shared__ float s_part[kSplitK][16];

    const uint32_t ti = blockIdx.x;
    const uint32_t slot = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t nt_n = inter2 >> 4u;
    const uint32_t nt_k = D >> 4u;
    if (ti >= nt_n || slot >= T * K_top) return;

    const int32_t eid = topk_ids[slot];
    if (eid < 0) {
        if (tid < 16u) {
            y_tilde[static_cast<size_t>(slot) * inter2 + (ti << 4u) + tid] = 0.0f;
        }
        return;
    }

    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    const uint32_t tok = slot / K_top;
    const float* xm = x_rot + static_cast<size_t>(tok) * D;
    const uint32_t* base_st = gu_streams + d.gu_streams_off;
    const uint32_t chunk = (nt_k + kSplitK - 1u) / kSplitK;
    const uint32_t tj_start = sw * chunk;
    const uint32_t tj_end = (tj_start + chunk < nt_k) ? (tj_start + chunk) : nt_k;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    DecoderDispatcher::dispatch_dot_range(
        d.gu_code_id, xm, base_st, s_tw[sw], ti, nt_k, tj_start, tj_end, lane, d.gu_centre, true, acc0, acc1, nt_n);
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
        __half hs = *reinterpret_cast<const __half*>(&gu_srow[d.gu_srow_off + row]);
        y_tilde[static_cast<size_t>(slot) * inter2 + row] = sum * d.gu_unit * __half2float(hs);
    }
}

template <typename DecoderDispatcher, typename ExpertDesc>
__global__ void quant_moe_gate_up_grouped_m8_kernel(
    const float* __restrict__ x_rot,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_off,
    const uint32_t* __restrict__ tile_cnt,
    const uint32_t* __restrict__ d_n_work_tiles,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ gu_streams,
    const uint16_t* __restrict__ gu_srow,
    float* __restrict__ y_tilde,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter2) {
    const uint32_t ti = blockIdx.x;
    const uint32_t wt = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t nt_n = inter2 >> 4u;
    const uint32_t nt_k = D >> 4u;
    if (ti >= nt_n || wt >= *d_n_work_tiles) return;

    const int32_t eid = tile_e[wt];
    const uint32_t off = tile_off[wt];
    const uint32_t cnt = tile_cnt[wt];
    if (eid < 0 || cnt == 0u) return;

    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    uint32_t sl[8];
    const float* x_ptrs[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t s = (i < cnt) ? static_cast<uint32_t>(sorted_slots[off + i]) : 0u;
        sl[i] = s;
        x_ptrs[i] = x_rot + static_cast<size_t>(s / K_top) * D;
    }

    float acc0[8];
    float acc1[8];
    DecoderDispatcher::dispatch_dot_m8(
        d.gu_code_id, x_ptrs, cnt, gu_streams + d.gu_streams_off, ti, nt_k, lane, d.gu_centre, true, acc0, acc1, nt_n);

    if ((lane & 3u) == 0u) {
        const uint32_t lr0 = lane >> 2u;
        const uint32_t lr1 = lr0 + 8u;
        const uint32_t row0 = (ti << 4u) + lr0;
        const uint32_t row1 = (ti << 4u) + lr1;
        __half hs0 = *reinterpret_cast<const __half*>(&gu_srow[d.gu_srow_off + row0]);
        __half hs1 = *reinterpret_cast<const __half*>(&gu_srow[d.gu_srow_off + row1]);
        const float sc0 = d.gu_unit * __half2float(hs0);
        const float sc1 = d.gu_unit * __half2float(hs1);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const size_t base = static_cast<size_t>(sl[i]) * inter2;
            y_tilde[base + row0] = acc0[i] * sc0;
            y_tilde[base + row1] = acc1[i] * sc1;
        }
    }
}

template <typename DecoderDispatcher, typename ExpertDesc>
__global__ void quant_moe_down_grouped_m8_rot128_kernel(
    const float* __restrict__ act_rot,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_e,
    const uint32_t* __restrict__ tile_off,
    const uint32_t* __restrict__ tile_cnt,
    const uint32_t* __restrict__ d_n_work_tiles,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ dn_streams,
    const uint16_t* __restrict__ dn_srow,
    const uint32_t* __restrict__ dn_osigns,
    float* __restrict__ dn_rot_out,
    uint32_t D,
    uint32_t inter) {
    __shared__ float s_y[8][128];

    const uint32_t blk = blockIdx.x;
    const uint32_t wt = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t sw = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t ti = (blk << 3u) + sw;
    const uint32_t nt_n = D >> 4u;
    const uint32_t nt_k = inter >> 4u;
    if ((blk << 7u) >= D || wt >= *d_n_work_tiles) return;

    const int32_t eid = tile_e[wt];
    const uint32_t off = tile_off[wt];
    const uint32_t cnt = tile_cnt[wt];
    if (eid < 0 || cnt == 0u) return;

    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    uint32_t sl[8];
    const float* x_ptrs[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t s = (i < cnt) ? static_cast<uint32_t>(sorted_slots[off + i]) : 0u;
        sl[i] = s;
        x_ptrs[i] = act_rot + static_cast<size_t>(s) * inter;
    }

    float acc0[8];
    float acc1[8];
    DecoderDispatcher::dispatch_dot_m8(
        d.dn_code_id, x_ptrs, cnt, dn_streams + d.dn_streams_off, ti, nt_k, lane, d.dn_centre, (ti << 4u) < D, acc0, acc1, nt_n);

    if ((lane & 3u) == 0u && (ti << 4u) < D) {
        const uint32_t lr0 = lane >> 2u;
        const uint32_t lr1 = lr0 + 8u;
        const uint32_t row0 = (ti << 4u) + lr0;
        const uint32_t row1 = (ti << 4u) + lr1;
        __half hs0 = *reinterpret_cast<const __half*>(&dn_srow[d.dn_srow_off + row0]);
        __half hs1 = *reinterpret_cast<const __half*>(&dn_srow[d.dn_srow_off + row1]);
        const float sc0 = d.dn_unit * __half2float(hs0);
        const float sc1 = d.dn_unit * __half2float(hs1);
        for (uint32_t i = 0u; i < cnt; ++i) {
            s_y[i][(sw << 4u) + lr0] = acc0[i] * sc0;
            s_y[i][(sw << 4u) + lr1] = acc1[i] * sc1;
        }
    }
    __syncthreads();

    if (sw < cnt) {
        const uint32_t i0 = lane << 2u;
        float v0 = s_y[sw][i0 + 0u];
        float v1 = s_y[sw][i0 + 1u];
        float v2 = s_y[sw][i0 + 2u];
        float v3 = s_y[sw][i0 + 3u];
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
        *reinterpret_cast<float4*>(dn_rot_out + static_cast<size_t>(sl[sw]) * D + base + i0) =
            make_float4(v0, v1, v2, v3);
    }
}

template <typename Decoder, bool kInputMajor = false>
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
    float& acc1,
    uint32_t nt_n = 0u) {
    (void)s_tw1;
    if (!valid_tile) {
        acc0 = 0.0f;
        acc1 = 0.0f;
        return;
    }
    tile16_dot_range_wave32<Decoder, kInputMajor>(xm, base_st, s_tw0, ti, nt_k, 0u, nt_k, lane, centre, acc0, acc1, nt_n);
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
        d.gu_code_id, xm, base_st, s_tw[sw], nullptr, ti, nt_k, lane, d.gu_centre, true, acc0, acc1, nt_n);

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
        if (dn_rot_in == 128u && (blockDim.x & 31u) == 0u) {
            const uint32_t n_sw = blockDim.x >> 5u;
            const uint32_t sw = threadIdx.x >> 5u;
            const uint32_t lane = threadIdx.x & 31u;
            for (uint32_t b = sw; b < n_blk; b += n_sw) {
                const uint32_t off = (b << 7u) + (lane << 2u);
                float v0 = sbuf[off + 0u];
                float v1 = sbuf[off + 1u];
                float v2 = sbuf[off + 2u];
                float v3 = sbuf[off + 3u];
                fwht_wave32_4x(v0, v1, v2, v3);
                *reinterpret_cast<float4*>(dst + off) = make_float4(
                    v0 * kInvSqrt128, v1 * kInvSqrt128, v2 * kInvSqrt128, v3 * kInvSqrt128);
            }
        } else {
            const float inv_sqrt = rsqrtf(static_cast<float>(dn_rot_in));
            for (uint32_t b = 0u; b < n_blk; ++b) {
                fwht_sbuf_inplace(sbuf + b * dn_rot_in, dn_rot_in);
            }
            for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i] * inv_sqrt;
        }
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
    const uint32_t nt_n = D >> 4u;
    DecoderDispatcher::dispatch_dot(
        d.dn_code_id, xm, base_st, s_tw[sw], nullptr, ti, nt_k, lane, d.dn_centre, (ti << 4u) < D, acc0, acc1, nt_n);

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
        d.dn_code_id, xm, base_st, s_tw[sw], nullptr, ti, nt_k, lane, d.dn_centre, true, acc0, acc1, nt_n);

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

    if constexpr (HasGroupedM8<DecoderDispatcher>::value) {
        hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
        const bool is_capturing =
            (hipStreamIsCapturing(stream, &cap_status) == hipSuccess && cap_status != hipStreamCaptureStatusNone);
        if (!is_capturing && T >= 8u && slots >= 32u && dn_rot_out == 128u && (D & 127u) == 0u) {
            auto& gs = Fitq2MoeGroupScratch::instance();
            std::lock_guard<std::mutex> lock(gs.mu);
            if (auto* entry = gs.ensure(stream, slots)) {
                const bool use_wmma = rocm_quant_is_gfx11_wmma() && ((inter * 2u) & 127u) == 0u;
                const uint32_t tile_m = use_wmma ? 32u : 8u;
                hipLaunchKernelGGL(
                    quant_moe_group_slots_kernel, dim3(1u), dim3(256u), 0, stream,
                    topk_ids, entry->sorted_slots, entry->tile_e, entry->tile_off, entry->tile_cnt, entry->n_work_tiles, slots, tile_m);
                const uint32_t max_wt = std::min<uint32_t>(slots, ((slots + tile_m - 1u) / tile_m) + 512u);
                if (use_wmma) {
                    hipLaunchKernelGGL(
                        (quant_moe_grouped_wmma_gfx11_kernel<DecoderDispatcher, ExpertDesc, false>),
                        dim3((inter * 2u) >> 7u, max_wt, 1u), dim3(256u), 0, stream,
                        x_rot_scratch, entry->sorted_slots, entry->tile_e, entry->tile_off, entry->tile_cnt, entry->n_work_tiles,
                        descs, gu_streams, gu_srow_f16, nullptr, gu_tilde_scratch, K_top, inter * 2u, D);
                    hipLaunchKernelGGL(
                        (quant_moe_mid_fast_kernel<ExpertDesc>), dim3(slots), dim3(256u),
                        static_cast<size_t>(inter * 2u) * sizeof(float), stream,
                        gu_tilde_scratch, topk_ids, descs, gu_osigns, dn_isigns, act_rot_scratch,
                        slots, inter, gu_rot_out, dn_rot_in);
                    hipLaunchKernelGGL(
                        (quant_moe_grouped_wmma_gfx11_kernel<DecoderDispatcher, ExpertDesc, true>),
                        dim3(D >> 7u, max_wt, 1u), dim3(256u), 0, stream,
                        act_rot_scratch, entry->sorted_slots, entry->tile_e, entry->tile_off, entry->tile_cnt, entry->n_work_tiles,
                        descs, dn_streams, dn_srow_f16, dn_osigns, dn_tilde_scratch, K_top, D, inter);
                } else {
                    const uint32_t nt_n = (inter * 2u) >> 4u;
                    hipLaunchKernelGGL(
                        (quant_moe_gate_up_grouped_m8_kernel<DecoderDispatcher, ExpertDesc>),
                        dim3(nt_n, max_wt, 1u), dim3(32u), 0, stream,
                        x_rot_scratch, entry->sorted_slots, entry->tile_e, entry->tile_off, entry->tile_cnt, entry->n_work_tiles,
                        descs, gu_streams, gu_srow_f16, gu_tilde_scratch, K_top, D, inter * 2u);
                    hipLaunchKernelGGL(
                        (quant_moe_mid_fast_kernel<ExpertDesc>), dim3(slots), dim3(256u),
                        static_cast<size_t>(inter * 2u) * sizeof(float), stream,
                        gu_tilde_scratch, topk_ids, descs, gu_osigns, dn_isigns, act_rot_scratch,
                        slots, inter, gu_rot_out, dn_rot_in);
                    hipLaunchKernelGGL(
                        (quant_moe_down_grouped_m8_rot128_kernel<DecoderDispatcher, ExpertDesc>),
                        dim3(D >> 7u, max_wt, 1u), dim3(256u), 0, stream,
                        act_rot_scratch, entry->sorted_slots, entry->tile_e, entry->tile_off, entry->tile_cnt, entry->n_work_tiles,
                        descs, dn_streams, dn_srow_f16, dn_osigns, dn_tilde_scratch, D, inter);
                }
                const uint32_t vecs = D >> 2u;
                hipLaunchKernelGGL(
                    quant_moe_weighted_sum_bf16_kernel, dim3((vecs + 63u) >> 6u, T, 1u), dim3(64u), 0, stream,
                    dn_tilde_scratch, topk_ids, topk_w, out_bf16, T, K_top, D);
                return;
            }
        }
    }

    {
        const uint32_t nt_n = (inter * 2u) >> 4u;
        const uint32_t nt_k = D >> 4u;
        if constexpr (HasGroupedM8<DecoderDispatcher>::value) {
            if (T <= 2u && nt_k >= 64u) {
                constexpr uint32_t kSplit = 4u;
                hipLaunchKernelGGL(
                    (quant_moe_gate_up_splitk_kernel<DecoderDispatcher, ExpertDesc, kSplit>),
                    dim3(nt_n, slots, 1u), dim3(kSplit * 32u), 0, stream,
                    x_rot_scratch, topk_ids, descs, gu_streams, gu_srow_f16, gu_tilde_scratch, T, K_top, D, inter * 2u);
            } else {
                dim3 grid((nt_n + 1u) >> 1u, slots, 1u);
                hipLaunchKernelGGL(
                    (quant_moe_gate_up_tile16_kernel<DecoderDispatcher, ExpertDesc>), grid, dim3(64u), 0, stream,
                    x_rot_scratch, topk_ids, descs, gu_streams, gu_srow_f16, gu_tilde_scratch, T, K_top, D, inter * 2u);
            }
        } else {
            dim3 grid((nt_n + 1u) >> 1u, slots, 1u);
            hipLaunchKernelGGL(
                (quant_moe_gate_up_tile16_kernel<DecoderDispatcher, ExpertDesc>), grid, dim3(64u), 0, stream,
                x_rot_scratch, topk_ids, descs, gu_streams, gu_srow_f16, gu_tilde_scratch, T, K_top, D, inter * 2u);
        }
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

__device__ __forceinline__ void fwht128_wave32_norm_4x(float& v0, float& v1, float& v2, float& v3) {
    fwht_wave32_4x(v0, v1, v2, v3);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

__device__ __forceinline__ float4 load_f16x4_as_f32x4(const uint16_t* __restrict__ p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_f32x4_as_f16x4(uint16_t* __restrict__ p, float v0, float v1, float v2, float v3) {
    const __half2 h01 = __floats2half2_rn(v0, v1);
    const __half2 h23 = __floats2half2_rn(v2, v3);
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

__device__ __forceinline__ void store_f32x4_as_bf16x4(uint16_t* __restrict__ p, float v0, float v1, float v2, float v3) {
    uint2 packed;
    packed.x = static_cast<uint32_t>(f32_to_bf16_rn_bits(v0)) | (static_cast<uint32_t>(f32_to_bf16_rn_bits(v1)) << 16);
    packed.y = static_cast<uint32_t>(f32_to_bf16_rn_bits(v2)) | (static_cast<uint32_t>(f32_to_bf16_rn_bits(v3)) << 16);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ float4 load_bf16x4_as_f32x4(const uint16_t* __restrict__ p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        __uint_as_float((raw.x & 0xFFFFu) << 16),
        __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float((raw.y & 0xFFFFu) << 16),
        __uint_as_float(raw.y & 0xFFFF0000u));
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    if (scale <= 0.0f) return x * x;
    const float c = scale * tanhf(fminf(x / scale, 20.0f));
    const uint16_t cb_bits = f32_to_bf16_rn_bits(c);
    const float cb = __uint_as_float(static_cast<uint32_t>(cb_bits) << 16);
    return cb * cb;
}

__device__ __forceinline__ size_t tile16_f16_tile_index(
    uint32_t n_blk,
    uint32_t sw,
    uint32_t tn,
    uint32_t tk,
    uint32_t tiles_k,
    uint32_t tiles_n,
    bool n_major) {
    return n_major
        ? ((static_cast<size_t>(n_blk) * tiles_k + tk) * 8u + sw)
        : (static_cast<size_t>(tk) * tiles_n + tn);
}

template <typename Decoder>
__device__ __forceinline__ void tile16_f16_dot_range_wave32(
    const uint16_t* __restrict__ xm_f16,
    const uint32_t* __restrict__ tiles,
    uint32_t n_blk,
    uint32_t sw,
    uint32_t tn,
    uint32_t tiles_n,
    uint32_t tiles_k,
    uint32_t tk_beg,
    uint32_t tk_end,
    uint32_t lane,
    bool n_major,
    float& acc0,
    float& acc1) {
    constexpr size_t kTileWords = Decoder::kTileWords;
    acc0 = 0.0f;
    acc1 = 0.0f;
    if (tn < tiles_n && tk_beg < tk_end) {
        const uint32_t r0 = (lane & 3u) * 2u;
        typename Decoder::Plan plan(lane);
        const size_t stride_words = (n_major ? static_cast<size_t>(8u) : static_cast<size_t>(tiles_n)) * kTileWords;
        const uint32_t* tile_ptr = tiles + tile16_f16_tile_index(n_blk, sw, tn, tk_beg, tiles_k, tiles_n, n_major) * kTileWords;
        typename Decoder::RawTile cur = plan.load_raw(tile_ptr, lane);
        for (uint32_t tk = tk_beg; tk < tk_end; ++tk) {
            const uint32_t k0 = tk * 16u + r0;
            const uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm_f16 + k0);
            const uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm_f16 + k0 + 8u);
            typename Decoder::RawTile next{};
            if (tk + 1u < tk_end) {
                tile_ptr += stride_words;
                next = plan.load_raw(tile_ptr, lane);
            }
            const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
            const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
            plan.decode_dot_f4(cur, lane, x01, x23, acc0, acc1);
            cur = next;
        }
    }
    acc0 += __shfl_xor(acc0, 1, 4);
    acc0 += __shfl_xor(acc0, 2, 4);
    acc1 += __shfl_xor(acc1, 1, 4);
    acc1 += __shfl_xor(acc1, 2, 4);
}

template <typename Decoder, int MAX_M>
__device__ __forceinline__ void tile16_f16_dot_range_m_wave32(
    const uint16_t* __restrict__ xm_f16,
    const uint32_t* __restrict__ tiles,
    uint32_t M,
    uint32_t K,
    uint32_t n_blk,
    uint32_t sw,
    uint32_t tn,
    uint32_t tiles_n,
    uint32_t tiles_k,
    uint32_t tk_beg,
    uint32_t tk_end,
    uint32_t lane,
    bool n_major,
    float a0[MAX_M],
    float a1[MAX_M]) {
    constexpr size_t kTileWords = Decoder::kTileWords;
#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        a0[i] = 0.0f;
        a1[i] = 0.0f;
    }
    if (tn < tiles_n && tk_beg < tk_end) {
        const uint32_t r0 = (lane & 3u) * 2u;
        typename Decoder::Plan plan(lane);
        const size_t stride_words = (n_major ? static_cast<size_t>(8u) : static_cast<size_t>(tiles_n)) * kTileWords;
        const uint32_t* tile_ptr = tiles + tile16_f16_tile_index(n_blk, sw, tn, tk_beg, tiles_k, tiles_n, n_major) * kTileWords;
        typename Decoder::RawTile cur = plan.load_raw(tile_ptr, lane);
        for (uint32_t tk = tk_beg; tk < tk_end; ++tk) {
            typename Decoder::RawTile next{};
            if (tk + 1u < tk_end) {
                tile_ptr += stride_words;
                next = plan.load_raw(tile_ptr, lane);
            }
            float d0, d1, d2, d3, e0, e1, e2, e3;
            plan.decode_f4(cur, lane, d0, d1, d2, d3, e0, e1, e2, e3);
            const uint32_t k0 = tk * 16u + r0;
#pragma unroll
            for (int i = 0; i < MAX_M; ++i) {
                if (static_cast<uint32_t>(i) < M) {
                    const uint16_t* xm = xm_f16 + static_cast<size_t>(i) * K + k0;
                    const uint32_t raw_lo = *reinterpret_cast<const uint32_t*>(xm);
                    const uint32_t raw_hi = *reinterpret_cast<const uint32_t*>(xm + 8u);
                    const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&raw_lo));
                    const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&raw_hi));
                    a0[i] = fmaf(x01.x, d0, a0[i]);
                    a0[i] = fmaf(x01.y, d1, a0[i]);
                    a0[i] = fmaf(x23.x, d2, a0[i]);
                    a0[i] = fmaf(x23.y, d3, a0[i]);
                    a1[i] = fmaf(x01.x, e0, a1[i]);
                    a1[i] = fmaf(x01.y, e1, a1[i]);
                    a1[i] = fmaf(x23.x, e2, a1[i]);
                    a1[i] = fmaf(x23.y, e3, a1[i]);
                }
            }
            cur = next;
        }
    }
#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        if (static_cast<uint32_t>(i) < M) {
            a0[i] += __shfl_xor(a0[i], 1, 4);
            a0[i] += __shfl_xor(a0[i], 2, 4);
            a1[i] += __shfl_xor(a1[i], 1, 4);
            a1[i] += __shfl_xor(a1[i], 2, 4);
        }
    }
}

template <typename Decoder>
__global__ void quant_dequant_tile16_f16_nk_kernel(
    const uint32_t* __restrict__ tiles,
    uint16_t* __restrict__ out_w,
    uint32_t N,
    uint32_t K,
    bool n_major) {
    const uint32_t sw = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tiles_n = N >> 4u;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tile_id = blockIdx.x * (blockDim.x >> 5u) + sw;
    if (tile_id >= tiles_k * tiles_n) return;

    const uint32_t tk = tile_id / tiles_n;
    const uint32_t tn = tile_id - tk * tiles_n;
    constexpr size_t kTileWords = Decoder::kTileWords;
    const size_t tidx = n_major
        ? ((static_cast<size_t>(tn >> 3u) * tiles_k + tk) * 8u + (tn & 7u))
        : (static_cast<size_t>(tk) * tiles_n + tn);

    typename Decoder::Plan plan(lane);
    typename Decoder::RawTile raw = plan.load_raw(tiles + tidx * kTileWords, lane);
    __half2 h01, h23, h45, h67;
    plan.decode_h2(raw, lane, h01, h23, h45, h67);

    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t c0 = lane >> 2u;
    const uint32_t k_base = tk * 16u + r0;
    const uint32_t n_base = tn * 16u + c0;

    *reinterpret_cast<uint32_t*>(out_w + static_cast<size_t>(n_base) * K + k_base) = *reinterpret_cast<const uint32_t*>(&h01);
    *reinterpret_cast<uint32_t*>(out_w + static_cast<size_t>(n_base) * K + k_base + 8u) = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint32_t*>(out_w + static_cast<size_t>(n_base + 8u) * K + k_base) = *reinterpret_cast<const uint32_t*>(&h45);
    *reinterpret_cast<uint32_t*>(out_w + static_cast<size_t>(n_base + 8u) * K + k_base + 8u) = *reinterpret_cast<const uint32_t*>(&h67);
}

template <typename Decoder, bool BETA_ADD = false, bool TO_BF16 = false>
__global__ void quant_linear_tile16_f16_rot128_kernel(
    const uint16_t* __restrict__ xh_f16,
    const uint32_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_raw,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool n_major,
    float clamp_scale) {
    const uint32_t sw = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blk = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M) return;

    const uint32_t tn = n_blk * 8u + sw;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tiles_n = N >> 4u;
    const uint32_t c0 = lane >> 2u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    tile16_f16_dot_range_wave32<Decoder>(
        xh_f16 + static_cast<size_t>(m) * K, tiles, n_blk, sw, tn, tiles_n, tiles_k, 0u, tiles_k, lane, n_major, acc0, acc1);

    __shared__ float smem_y[128];
    if ((lane & 3u) == 0u) {
        smem_y[sw * 16u + c0] = acc0;
        smem_y[sw * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (sw == 0u) {
        const uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[lane * 4u + 0u];
            float v1 = smem_y[lane * 4u + 1u];
            float v2 = smem_y[lane * 4u + 2u];
            float v3 = smem_y[lane * 4u + 3u];
            fwht128_wave32_norm_4x(v0, v1, v2, v3);
            const float4 sv = load_f16x4_as_f32x4(svh + n0);
            float o0 = v0 * sv.x;
            float o1 = v1 * sv.y;
            float o2 = v2 * sv.z;
            float o3 = v3 * sv.w;
            if constexpr (TO_BF16) {
                if (clamp_scale > 0.0f) {
                    o0 = clamped_relu2_f32(o0, clamp_scale);
                    o1 = clamped_relu2_f32(o1, clamp_scale);
                    o2 = clamped_relu2_f32(o2, clamp_scale);
                    o3 = clamped_relu2_f32(o3, clamp_scale);
                }
                store_f32x4_as_bf16x4(reinterpret_cast<uint16_t*>(y_raw) + static_cast<size_t>(m) * N + n0, o0, o1, o2, o3);
            } else {
                float* dst = reinterpret_cast<float*>(y_raw) + static_cast<size_t>(m) * N + n0;
                if constexpr (BETA_ADD) {
                    const float4 prev = *reinterpret_cast<const float4*>(dst);
                    o0 += prev.x;
                    o1 += prev.y;
                    o2 += prev.z;
                    o3 += prev.w;
                }
                *reinterpret_cast<float4*>(dst) = make_float4(o0, o1, o2, o3);
            }
        }
    }
}

template <typename Decoder, int MAX_M, bool TO_BF16>
__global__ void quant_linear_tile16_f16_m_rot128_kernel(
    const uint16_t* __restrict__ xh_f16,
    const uint32_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_raw,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool n_major,
    float clamp_scale) {
    const uint32_t sw = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blk = blockIdx.x;
    const uint32_t tn = n_blk * 8u + sw;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tiles_n = N >> 4u;
    const uint32_t c0 = lane >> 2u;

    float a0[MAX_M];
    float a1[MAX_M];
    tile16_f16_dot_range_m_wave32<Decoder, MAX_M>(
        xh_f16, tiles, M, K, n_blk, sw, tn, tiles_n, tiles_k, 0u, tiles_k, lane, n_major, a0, a1);

    __shared__ float smem_y[MAX_M][128];
#pragma unroll
    for (int i = 0; i < MAX_M; ++i) {
        if (static_cast<uint32_t>(i) < M && (lane & 3u) == 0u) {
            smem_y[i][sw * 16u + c0] = a0[i];
            smem_y[i][sw * 16u + c0 + 8u] = a1[i];
        }
    }
    __syncthreads();

    if (sw < M) {
        const uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[sw][lane * 4u + 0u];
            float v1 = smem_y[sw][lane * 4u + 1u];
            float v2 = smem_y[sw][lane * 4u + 2u];
            float v3 = smem_y[sw][lane * 4u + 3u];
            fwht128_wave32_norm_4x(v0, v1, v2, v3);
            const float4 sv = load_f16x4_as_f32x4(svh + n0);
            float o0 = v0 * sv.x;
            float o1 = v1 * sv.y;
            float o2 = v2 * sv.z;
            float o3 = v3 * sv.w;
            if constexpr (TO_BF16) {
                if (clamp_scale > 0.0f) {
                    o0 = clamped_relu2_f32(o0, clamp_scale);
                    o1 = clamped_relu2_f32(o1, clamp_scale);
                    o2 = clamped_relu2_f32(o2, clamp_scale);
                    o3 = clamped_relu2_f32(o3, clamp_scale);
                }
                store_f32x4_as_bf16x4(reinterpret_cast<uint16_t*>(y_raw) + static_cast<size_t>(sw) * N + n0, o0, o1, o2, o3);
            } else {
                *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_raw) + static_cast<size_t>(sw) * N + n0) =
                    make_float4(o0, o1, o2, o3);
            }
        }
    }
}

template <typename Decoder>
__global__ void quant_linear_tile16_f16_splitk_part_kernel(
    const uint16_t* __restrict__ xh_f16,
    const uint32_t* __restrict__ tiles,
    float* __restrict__ partial_yh,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    bool n_major) {
    const uint32_t sw = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blk = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    const uint32_t m = blockIdx.z;
    if (m >= M || sk >= split_k) return;

    const uint32_t tn = n_blk * 8u + sw;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tiles_n = N >> 4u;
    const uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    const uint32_t tk_beg = sk * tk_per;
    const uint32_t tk_end = min(tiles_k, tk_beg + tk_per);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    tile16_f16_dot_range_wave32<Decoder>(
        xh_f16 + static_cast<size_t>(m) * K, tiles, n_blk, sw, tn, tiles_n, tiles_k, tk_beg, tk_end, lane, n_major, acc0, acc1);

    if ((lane & 3u) == 0u && tn < tiles_n) {
        const uint32_t c0 = lane >> 2u;
        const size_t base = (static_cast<size_t>(m) * split_k + sk) * N + tn * 16u;
        partial_yh[base + c0] = acc0;
        partial_yh[base + c0 + 8u] = acc1;
    }
}

template <typename Decoder, int MAX_M>
__global__ void quant_linear_tile16_f16_splitk_part_m_kernel(
    const uint16_t* __restrict__ xh_f16,
    const uint32_t* __restrict__ tiles,
    float* __restrict__ partial_yh,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    bool n_major) {
    const uint32_t sw = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blk = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    if (sk >= split_k) return;

    const uint32_t tn = n_blk * 8u + sw;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tiles_n = N >> 4u;
    const uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    const uint32_t tk_beg = sk * tk_per;
    const uint32_t tk_end = min(tiles_k, tk_beg + tk_per);

    float a0[MAX_M];
    float a1[MAX_M];
    tile16_f16_dot_range_m_wave32<Decoder, MAX_M>(
        xh_f16, tiles, M, K, n_blk, sw, tn, tiles_n, tiles_k, tk_beg, tk_end, lane, n_major, a0, a1);

    if ((lane & 3u) == 0u && tn < tiles_n) {
        const uint32_t c0 = lane >> 2u;
#pragma unroll
        for (int i = 0; i < MAX_M; ++i) {
            if (static_cast<uint32_t>(i) < M) {
                const size_t base = (static_cast<size_t>(i) * split_k + sk) * N + tn * 16u;
                partial_yh[base + c0] = a0[i];
                partial_yh[base + c0 + 8u] = a1[i];
            }
        }
    }
}

template <typename Decoder>
__device__ __forceinline__ void quant_moe_tile16_f16_splitk_body(
    const uint16_t* __restrict__ xm,
    const uint32_t* __restrict__ tiles,
    float* __restrict__ partial_yh,
    uint32_t slot,
    uint32_t n_blk,
    uint32_t sk,
    uint32_t sw,
    uint32_t lane,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    bool n_major,
    uint32_t partial_N_stride = 0u) {
    const uint32_t out_N = (partial_N_stride > 0u) ? partial_N_stride : N;
    const uint32_t tn = n_blk * 8u + sw;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tiles_n = N >> 4u;
    const uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    const uint32_t tk_beg = sk * tk_per;
    const uint32_t tk_end = min(tiles_k, tk_beg + tk_per);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    tile16_f16_dot_range_wave32<Decoder>(
        xm, tiles, n_blk, sw, tn, tiles_n, tiles_k, tk_beg, tk_end, lane, n_major, acc0, acc1);

    if ((lane & 3u) == 0u && tn < tiles_n) {
        const uint32_t c0 = lane >> 2u;
        const size_t base = (static_cast<size_t>(slot) * split_k + sk) * out_N + tn * 16u;
        partial_yh[base + c0] = acc0;
        partial_yh[base + c0 + 8u] = acc1;
    }
}

template <typename Decoder, bool APPLY_RELU2>
__device__ __forceinline__ void quant_moe_tile16_f16_fused_body(
    const uint16_t* __restrict__ xm,
    const uint32_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_out,
    float* smem_y,
    uint32_t slot,
    uint32_t n_blk,
    uint32_t sw,
    uint32_t lane,
    uint32_t N,
    uint32_t K,
    bool n_major,
    float clamp_scale,
    uint32_t out_N_stride = 0u) {
    const uint32_t out_N = (out_N_stride > 0u) ? out_N_stride : N;
    const uint32_t tn = n_blk * 8u + sw;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tiles_n = N >> 4u;
    const uint32_t c0 = lane >> 2u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    tile16_f16_dot_range_wave32<Decoder>(
        xm, tiles, n_blk, sw, tn, tiles_n, tiles_k, 0u, tiles_k, lane, n_major, acc0, acc1);

    if ((lane & 3u) == 0u) {
        smem_y[sw * 16u + c0] = acc0;
        smem_y[sw * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (sw == 0u) {
        const uint32_t n0 = n_blk * 128u + lane * 4u;
        if (n0 < N) {
            float v0 = smem_y[lane * 4u + 0u];
            float v1 = smem_y[lane * 4u + 1u];
            float v2 = smem_y[lane * 4u + 2u];
            float v3 = smem_y[lane * 4u + 3u];
            fwht128_wave32_norm_4x(v0, v1, v2, v3);
            const float4 sv = load_f16x4_as_f32x4(svh + n0);
            float o0 = v0 * sv.x;
            float o1 = v1 * sv.y;
            float o2 = v2 * sv.z;
            float o3 = v3 * sv.w;
            if constexpr (APPLY_RELU2) {
                o0 = clamped_relu2_f32(o0, clamp_scale);
                o1 = clamped_relu2_f32(o1, clamp_scale);
                o2 = clamped_relu2_f32(o2, clamp_scale);
                o3 = clamped_relu2_f32(o3, clamp_scale);
            }
            *reinterpret_cast<float4*>(y_out + static_cast<size_t>(slot) * out_N + n0) = make_float4(o0, o1, o2, o3);
        }
    }
}

template <typename Decoder, bool APPLY_RELU2>
__device__ __forceinline__ void quant_moe_tile16_f16_grouped_active_body(
    const uint16_t* __restrict__ xh_f16,
    const int32_t* __restrict__ sorted_slots,
    const uint32_t* __restrict__ tiles,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_out,
    float* smem_y,
    uint32_t start,
    uint32_t count,
    uint32_t n_blk,
    uint32_t sw,
    uint32_t lane,
    uint32_t N,
    uint32_t K,
    bool n_major,
    float clamp_scale,
    uint32_t out_N_stride = 0u,
    uint32_t xh_K_stride = 0u) {
    const uint32_t out_N = (out_N_stride > 0u) ? out_N_stride : N;
    const uint32_t xh_K = (xh_K_stride > 0u) ? xh_K_stride : K;
    const uint32_t tn = n_blk * 8u + sw;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tiles_n = N >> 4u;
    constexpr size_t kTileWords = Decoder::kTileWords;
    const uint32_t r0 = (lane & 3u) * 2u;
    const uint32_t c0 = lane >> 2u;
    typename Decoder::Plan plan(lane);
    const size_t stride_words = (n_major ? static_cast<size_t>(8u) : static_cast<size_t>(tiles_n)) * kTileWords;

    for (uint32_t m_off = 0u; m_off < count; m_off += 4u) {
        const uint32_t tile_m = min(4u, count - m_off);
        const uint32_t s0 = static_cast<uint32_t>(sorted_slots[start + m_off + 0u]);
        const uint32_t s1 = (tile_m > 1u) ? static_cast<uint32_t>(sorted_slots[start + m_off + 1u]) : s0;
        const uint32_t s2 = (tile_m > 2u) ? static_cast<uint32_t>(sorted_slots[start + m_off + 2u]) : s0;
        const uint32_t s3 = (tile_m > 3u) ? static_cast<uint32_t>(sorted_slots[start + m_off + 3u]) : s0;

        float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
        float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;

        if (tn < tiles_n && tiles_k > 0u) {
            const uint16_t* xm0 = xh_f16 + static_cast<size_t>(s0) * xh_K + r0;
            const uint32_t* tile_ptr = tiles + tile16_f16_tile_index(n_blk, sw, tn, 0u, tiles_k, tiles_n, n_major) * kTileWords;
            typename Decoder::RawTile cur = plan.load_raw(tile_ptr, lane);
            if (tile_m == 1u) {
                for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
                    const uint32_t kb = tk * 16u;
                    const uint32_t rl = *reinterpret_cast<const uint32_t*>(xm0 + kb);
                    const uint32_t rh = *reinterpret_cast<const uint32_t*>(xm0 + kb + 8u);
                    typename Decoder::RawTile next{};
                    if (tk + 1u < tiles_k) {
                        tile_ptr += stride_words;
                        next = plan.load_raw(tile_ptr, lane);
                    }
                    const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&rl));
                    const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&rh));
                    plan.decode_dot_f4(cur, lane, x01, x23, lo0, hi0);
                    cur = next;
                }
            } else {
                const uint16_t* xm1 = xh_f16 + static_cast<size_t>(s1) * xh_K + r0;
                const uint16_t* xm2 = xh_f16 + static_cast<size_t>(s2) * xh_K + r0;
                const uint16_t* xm3 = xh_f16 + static_cast<size_t>(s3) * xh_K + r0;
                for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
                    typename Decoder::RawTile next{};
                    if (tk + 1u < tiles_k) {
                        tile_ptr += stride_words;
                        next = plan.load_raw(tile_ptr, lane);
                    }
                    float d0, d1, d2, d3, e0, e1, e2, e3;
                    plan.decode_f4(cur, lane, d0, d1, d2, d3, e0, e1, e2, e3);
                    const uint32_t kb = tk * 16u;
                    auto acc_slot = [&](const uint16_t* xm, float& rlo, float& rhi) {
                        const uint32_t rl = *reinterpret_cast<const uint32_t*>(xm + kb);
                        const uint32_t rh = *reinterpret_cast<const uint32_t*>(xm + kb + 8u);
                        const float2 x01 = __half22float2(*reinterpret_cast<const __half2*>(&rl));
                        const float2 x23 = __half22float2(*reinterpret_cast<const __half2*>(&rh));
                        rlo = fmaf(x01.x, d0, rlo);
                        rlo = fmaf(x01.y, d1, rlo);
                        rlo = fmaf(x23.x, d2, rlo);
                        rlo = fmaf(x23.y, d3, rlo);
                        rhi = fmaf(x01.x, e0, rhi);
                        rhi = fmaf(x01.y, e1, rhi);
                        rhi = fmaf(x23.x, e2, rhi);
                        rhi = fmaf(x23.y, e3, rhi);
                    };
                    acc_slot(xm0, lo0, hi0);
                    acc_slot(xm1, lo1, hi1);
                    if (tile_m > 2u) acc_slot(xm2, lo2, hi2);
                    if (tile_m > 3u) acc_slot(xm3, lo3, hi3);
                    cur = next;
                }
            }
        }

        lo0 += __shfl_xor(lo0, 1, 4);
        lo0 += __shfl_xor(lo0, 2, 4);
        hi0 += __shfl_xor(hi0, 1, 4);
        hi0 += __shfl_xor(hi0, 2, 4);
        if ((lane & 3u) == 0u) {
            smem_y[0u * 128u + sw * 16u + c0] = lo0;
            smem_y[0u * 128u + sw * 16u + c0 + 8u] = hi0;
        }
        if (tile_m > 1u) {
            lo1 += __shfl_xor(lo1, 1, 4);
            lo1 += __shfl_xor(lo1, 2, 4);
            hi1 += __shfl_xor(hi1, 1, 4);
            hi1 += __shfl_xor(hi1, 2, 4);
            if ((lane & 3u) == 0u) {
                smem_y[1u * 128u + sw * 16u + c0] = lo1;
                smem_y[1u * 128u + sw * 16u + c0 + 8u] = hi1;
            }
        }
        if (tile_m > 2u) {
            lo2 += __shfl_xor(lo2, 1, 4);
            lo2 += __shfl_xor(lo2, 2, 4);
            hi2 += __shfl_xor(hi2, 1, 4);
            hi2 += __shfl_xor(hi2, 2, 4);
            if ((lane & 3u) == 0u) {
                smem_y[2u * 128u + sw * 16u + c0] = lo2;
                smem_y[2u * 128u + sw * 16u + c0 + 8u] = hi2;
            }
        }
        if (tile_m > 3u) {
            lo3 += __shfl_xor(lo3, 1, 4);
            lo3 += __shfl_xor(lo3, 2, 4);
            hi3 += __shfl_xor(hi3, 1, 4);
            hi3 += __shfl_xor(hi3, 2, 4);
            if ((lane & 3u) == 0u) {
                smem_y[3u * 128u + sw * 16u + c0] = lo3;
                smem_y[3u * 128u + sw * 16u + c0 + 8u] = hi3;
            }
        }
        __syncthreads();

        if (sw < tile_m) {
            const uint32_t slot_out = (sw == 0u) ? s0 : ((sw == 1u) ? s1 : ((sw == 2u) ? s2 : s3));
            const uint32_t n0 = n_blk * 128u + lane * 4u;
            if (n0 < N) {
                float v0 = smem_y[sw * 128u + lane * 4u + 0u];
                float v1 = smem_y[sw * 128u + lane * 4u + 1u];
                float v2 = smem_y[sw * 128u + lane * 4u + 2u];
                float v3 = smem_y[sw * 128u + lane * 4u + 3u];
                fwht128_wave32_norm_4x(v0, v1, v2, v3);
                const float4 sv = load_f16x4_as_f32x4(svh + n0);
                float o0 = v0 * sv.x;
                float o1 = v1 * sv.y;
                float o2 = v2 * sv.z;
                float o3 = v3 * sv.w;
                if constexpr (APPLY_RELU2) {
                    o0 = clamped_relu2_f32(o0, clamp_scale);
                    o1 = clamped_relu2_f32(o1, clamp_scale);
                    o2 = clamped_relu2_f32(o2, clamp_scale);
                    o3 = clamped_relu2_f32(o3, clamp_scale);
                }
                *reinterpret_cast<float4*>(y_out + static_cast<size_t>(slot_out) * out_N + n0) = make_float4(o0, o1, o2, o3);
            }
        }
        if (m_off + 4u < count) {
            __syncthreads();
        }
    }
}

enum Fitq2FamilyTag : uint32_t {
    kFitq2V16Lin = 0u,
    kFitq2V16Tern = 1u,
    kFitq2U4V8 = 2u,
    kFitq2Q2 = 3u,
    kFitq2Q3 = 4u,
    kFitq2Q4 = 5u,
};

__device__ __forceinline__ uint32_t fitq2_k0_for_phase(uint32_t p) {
    constexpr uint32_t kC[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    return kC[p & 3u];
}

__device__ __forceinline__ uint32_t fitq2_k1_for_phase(uint32_t p) {
    constexpr uint32_t kC[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    return kC[p & 3u];
}

template <
    uint32_t kFamily,
    uint32_t kV,
    uint32_t kL,
    uint32_t kKs,
    uint32_t kFineBits,
    uint32_t kSc,
    uint32_t kDelta>
struct Fitq2TrellisDecoder {
    static constexpr bool kHasRegDecode = true;
    static constexpr uint32_t kCoarseWords = (8u * kKs) / kV;
    static constexpr uint32_t kTileWords = kCoarseWords + 8u * kFineBits;

    struct TileRegs {
        uint32_t w0;
        uint32_t w1;
    };

    __device__ __forceinline__ static void load_tile_regs(
        TileRegs& tr,
        const uint32_t* __restrict__ tw,
        uint32_t lane) {
        if constexpr (kTileWords <= 32u) {
            tr.w0 = (lane < kTileWords) ? tw[lane] : 0u;
            tr.w1 = 0u;
        } else {
            tr.w0 = tw[lane];
            tr.w1 = ((lane + 32u) < kTileWords) ? tw[lane + 32u] : 0u;
        }
    }

    __device__ __forceinline__ static uint32_t shfl_word(const TileRegs& tr, uint32_t idx) {
        if constexpr (kTileWords <= 32u) {
            return __shfl(tr.w0, static_cast<int>(idx), 32);
        } else {
            const uint32_t lo = __shfl(tr.w0, static_cast<int>(idx & 31u), 32);
            const uint32_t hi = __shfl(tr.w1, static_cast<int>(idx & 31u), 32);
            return (idx < 32u) ? lo : hi;
        }
    }

    struct StepState {
        uint32_t w_prev;
        uint32_t w_cur;
        uint32_t sh;
        uint32_t k0;
        uint32_t k1;
        uint32_t group;
        uint32_t f_idx0;
        uint32_t f_sh0;
        uint32_t f_m0;
        uint32_t f_idx1;
        uint32_t f_sh1;
        uint32_t f_m1;
    };

    __device__ __forceinline__ static StepState prepare(uint32_t step) {
        const uint32_t t = (step << 2u) / kV;
        const uint32_t group = ((step << 2u) % kV) >> 2u;
        const uint32_t end = kKs * (t + 1u);
        const uint32_t w = (end - 1u) >> 5u;
        const uint32_t w_prev = (w > 0u) ? (w - 1u) : (kCoarseWords - 1u);
        const uint32_t sh = ((w + 1u) << 5u) - end;
        const uint32_t k0 = (kFamily == kFitq2Q2 && group != 0u)
            ? fitq2_k1_for_phase(t)
            : fitq2_k0_for_phase(t);
        const uint32_t k1 = fitq2_k1_for_phase(t);
        uint32_t idx0 = kCoarseWords;
        uint32_t sh0 = 0u;
        uint32_t m0 = 0u;
        uint32_t idx1 = kCoarseWords;
        uint32_t sh1 = 0u;
        uint32_t m1 = 0u;
        if constexpr (kFineBits == 1u) {
            idx0 = kCoarseWords + (t >> 3u);
            sh0 = t & 7u;
            m0 = 0x01010101u;
        } else if constexpr (kFineBits == 2u) {
            idx0 = kCoarseWords + (t >> 2u);
            sh0 = (t & 3u) << 1u;
            m0 = 0x03030303u;
        } else if constexpr (kFineBits == 3u) {
            const uint32_t base = kCoarseWords + 3u * (t >> 3u);
            const uint32_t s = t & 7u;
            if (s < 6u) {
                idx0 = base + (s >> 1u);
                sh0 = (s & 1u) ? 3u : 0u;
                m0 = 0x07070707u;
            } else if (s == 6u) {
                idx0 = base;
                sh0 = 6u;
                m0 = 0x03030303u;
                idx1 = base + 1u;
                sh1 = 4u;
                m1 = 0x04040404u;
            } else {
                idx0 = base + 1u;
                sh0 = 7u;
                m0 = 0x01010101u;
                idx1 = base + 2u;
                sh1 = 5u;
                m1 = 0x06060606u;
            }
        } else if constexpr (kFineBits == 4u) {
            idx0 = kCoarseWords + (t >> 1u);
            sh0 = (t & 1u) << 2u;
            m0 = 0x0F0F0F0Fu;
        }
        return {w_prev, w, sh, k0, k1, group, idx0, sh0, m0, idx1, sh1, m1};
    }

    __device__ __forceinline__ static uint32_t decode4_u8(
        const uint32_t* __restrict__ s_tw,
        const StepState& st) {
        const uint32_t prev = s_tw[st.w_prev];
        const uint32_t cur = s_tw[st.w_cur];
        uint32_t x = (st.sh == 0u) ? cur : ((prev << (32u - st.sh)) | (cur >> st.sh));
        if constexpr (kL < 32u) {
            x &= (0xFFFFFFFFu >> (32u - kL));
        }
        if constexpr (kFamily == kFitq2V16Lin) {
            return ((x * st.k0) >> (st.group << 1u)) & 0x03030303u;
        } else if constexpr (kFamily == kFitq2V16Tern) {
            const uint32_t q = ((x * st.k0) >> (st.group << 1u)) & 0x03030303u;
            return (q & 0x01010101u) + ((q >> 1u) & 0x01010101u);
        } else if constexpr (kFamily == kFitq2U4V8) {
            return ((x * st.k0) >> (st.group << 2u)) & 0x0F0F0F0Fu;
        } else {
            const uint32_t A = x * st.k0;
            uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
            if constexpr (kFamily == kFitq2Q3 || kFamily == kFitq2Q4) {
                const uint32_t B = x * st.k1;
                cv += (B & 0x0F0F0F0Fu);
                if constexpr (kFamily == kFitq2Q4) {
                    cv += ((B >> 4u) & 0x0F0F0F0Fu);
                }
            }
            if constexpr (kFineBits == 0u) {
                return cv;
            } else if constexpr (kFineBits == 3u) {
                uint32_t fv = (s_tw[st.f_idx0] >> st.f_sh0) & st.f_m0;
                if (st.f_m1 != 0u) {
                    fv |= (s_tw[st.f_idx1] >> st.f_sh1) & st.f_m1;
                }
                return kSc * cv + kDelta * fv;
            } else {
                const uint32_t fv = (s_tw[st.f_idx0] >> st.f_sh0) & st.f_m0;
                return kSc * cv + kDelta * fv;
            }
        }
    }

    __device__ __forceinline__ static uint32_t decode4_u8_regs(
        const TileRegs& tr,
        const StepState& st) {
        const uint32_t prev = __shfl(tr.w0, static_cast<int>(st.w_prev), 32);
        const uint32_t cur = __shfl(tr.w0, static_cast<int>(st.w_cur), 32);
        uint32_t x = (st.sh == 0u) ? cur : ((prev << (32u - st.sh)) | (cur >> st.sh));
        if constexpr (kL < 32u) {
            x &= (0xFFFFFFFFu >> (32u - kL));
        }
        if constexpr (kFamily == kFitq2V16Lin) {
            return ((x * st.k0) >> (st.group << 1u)) & 0x03030303u;
        } else if constexpr (kFamily == kFitq2V16Tern) {
            const uint32_t q = ((x * st.k0) >> (st.group << 1u)) & 0x03030303u;
            return (q & 0x01010101u) + ((q >> 1u) & 0x01010101u);
        } else if constexpr (kFamily == kFitq2U4V8) {
            return ((x * st.k0) >> (st.group << 2u)) & 0x0F0F0F0Fu;
        } else {
            const uint32_t A = x * st.k0;
            uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
            if constexpr (kFamily == kFitq2Q3 || kFamily == kFitq2Q4) {
                const uint32_t B = x * st.k1;
                cv += (B & 0x0F0F0F0Fu);
                if constexpr (kFamily == kFitq2Q4) {
                    cv += ((B >> 4u) & 0x0F0F0F0Fu);
                }
            }
            if constexpr (kFineBits == 0u) {
                return cv;
            } else if constexpr (kFineBits == 3u) {
                const uint32_t w_f0 = shfl_word(tr, st.f_idx0);
                const uint32_t w_f1 = shfl_word(tr, st.f_idx1);
                uint32_t fv = (w_f0 >> st.f_sh0) & st.f_m0;
                if (st.f_m1 != 0u) {
                    fv |= (w_f1 >> st.f_sh1) & st.f_m1;
                }
                return kSc * cv + kDelta * fv;
            } else {
                const uint32_t fv = (shfl_word(tr, st.f_idx0) >> st.f_sh0) & st.f_m0;
                return kSc * cv + kDelta * fv;
            }
        }
    }
};

using Fitq2Fq0p5Decoder = Fitq2TrellisDecoder<kFitq2V16Lin, 16u, 32u, 8u, 0u, 1u, 0u>;
using Fitq2Fq0p75Decoder = Fitq2TrellisDecoder<kFitq2V16Tern, 16u, 32u, 12u, 0u, 1u, 0u>;
using Fitq2Fq1Decoder = Fitq2TrellisDecoder<kFitq2U4V8, 8u, 32u, 8u, 0u, 1u, 0u>;
using Fitq2Fq1p25Decoder = Fitq2TrellisDecoder<kFitq2Q2, 8u, 32u, 10u, 0u, 1u, 0u>;
using Fitq2Fq1p5Decoder = Fitq2TrellisDecoder<kFitq2Q2, 8u, 32u, 12u, 0u, 1u, 0u>;
using Fitq2Fq1p75Decoder = Fitq2TrellisDecoder<kFitq2Q2, 4u, 32u, 7u, 0u, 1u, 0u>;
using Fitq2Fq2Decoder = Fitq2TrellisDecoder<kFitq2Q3, 4u, 32u, 8u, 0u, 1u, 0u>;
using Fitq2Fq2p5Decoder = Fitq2TrellisDecoder<kFitq2Q3, 4u, 32u, 10u, 0u, 1u, 0u>;
using Fitq2Fq3Decoder = Fitq2TrellisDecoder<kFitq2Q2, 4u, 32u, 8u, 1u, 1u, 8u>;
using Fitq2Fq3p5Decoder = Fitq2TrellisDecoder<kFitq2Q2, 4u, 24u, 6u, 2u, 1u, 4u>;
using Fitq2Fq4Decoder = Fitq2TrellisDecoder<kFitq2Q3, 4u, 32u, 8u, 2u, 1u, 4u>;
using Fitq2Fq4p5Decoder = Fitq2TrellisDecoder<kFitq2Q3, 4u, 32u, 10u, 2u, 1u, 4u>;
using Fitq2Fq5Decoder = Fitq2TrellisDecoder<kFitq2Q3, 4u, 32u, 8u, 3u, 4u, 7u>;
using Fitq2Fq5p5Decoder = Fitq2TrellisDecoder<kFitq2Q3, 4u, 24u, 6u, 4u, 3u, 4u>;
using Fitq2Fq6Decoder = Fitq2TrellisDecoder<kFitq2Q4, 4u, 32u, 8u, 4u, 3u, 4u>;

template <typename ExpertDesc>
__global__ void quant_moe_mid_relu2_kernel(
    const float* __restrict__ w1_tilde,
    const int32_t* __restrict__ topk_ids,
    const ExpertDesc* __restrict__ descs,
    const uint32_t* __restrict__ w1_osigns,
    const uint32_t* __restrict__ w2_isigns,
    float* __restrict__ act_rot,
    uint32_t slots,
    uint32_t inter,
    uint32_t w1_rot_out,
    uint32_t w2_rot_in,
    float clamp_scale) {
    extern __shared__ float sbuf[];
    const uint32_t slot = blockIdx.x;
    if (slot >= slots) return;
    const int32_t eid = topk_ids[slot];
    float* dst = act_rot + static_cast<size_t>(slot) * inter;
    if (eid < 0) {
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = 0.0f;
        return;
    }
    const ExpertDesc d = descs[static_cast<uint32_t>(eid)];
    const float* src = w1_tilde + static_cast<size_t>(slot) * inter;
    for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) sbuf[i] = src[i];
    __syncthreads();

    if (w1_rot_out > 1u) {
        const uint32_t n_blk = inter / w1_rot_out;
        const float inv_sqrt = rsqrtf(static_cast<float>(w1_rot_out));
        const uint32_t* os = (w1_osigns != nullptr) ? (w1_osigns + d.gu_osigns_off) : nullptr;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            fwht_sbuf_inplace(sbuf + b * w1_rot_out, w1_rot_out);
        }
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) {
            float v = sbuf[i] * inv_sqrt;
            if (read_sign_bit(os, i)) v = -v;
            sbuf[i] = v;
        }
        __syncthreads();
    }

    const uint32_t* is = (w2_isigns != nullptr) ? (w2_isigns + d.dn_isigns_off) : nullptr;
    for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) {
        float a = clamped_relu2_f32(sbuf[i], clamp_scale);
        if (w2_rot_in > 1u && read_sign_bit(is, i)) a = -a;
        sbuf[i] = a;
    }
    __syncthreads();

    if (w2_rot_in > 1u) {
        const uint32_t n_blk = inter / w2_rot_in;
        const float inv_sqrt = rsqrtf(static_cast<float>(w2_rot_in));
        for (uint32_t b = 0u; b < n_blk; ++b) {
            fwht_sbuf_inplace(sbuf + b * w2_rot_in, w2_rot_in);
        }
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i] * inv_sqrt;
    } else {
        for (uint32_t i = threadIdx.x; i < inter; i += blockDim.x) dst[i] = sbuf[i];
    }
}

template <typename DecoderDispatcher, typename ExpertDesc>
inline void launch_quant_moe_relu2_bf16(
    const __hip_bfloat16* x_bf16,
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
    __hip_bfloat16* out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t w1_rot_in,
    uint32_t w1_rot_out,
    uint32_t w2_rot_in,
    uint32_t w2_rot_out,
    float clamp_scale,
    hipStream_t stream) {
    if (T == 0u || K_top == 0u) return;
    const uint32_t slots = T * K_top;
    launch_fwht_rot_bf16_to_f32(x_bf16, w1_isigns, x_rot_scratch, T, D, w1_rot_in, stream);

    {
        const uint32_t nt_n = inter >> 4u;
        dim3 grid((nt_n + 1u) >> 1u, slots, 1u);
        hipLaunchKernelGGL(
            (quant_moe_gate_up_tile16_kernel<DecoderDispatcher, ExpertDesc>), grid, dim3(64u), 0, stream,
            x_rot_scratch, topk_ids, descs, w1_streams, w1_srow_f16, w1_tilde_scratch, T, K_top, D, inter);
    }
    {
        hipLaunchKernelGGL(
            (quant_moe_mid_relu2_kernel<ExpertDesc>), dim3(slots), dim3(256u),
            static_cast<size_t>(inter) * sizeof(float), stream,
            w1_tilde_scratch, topk_ids, descs, w1_osigns, w2_isigns, act_rot_scratch,
            slots, inter, w1_rot_out, w2_rot_in, clamp_scale);
    }
    if (w2_rot_out == 128u && (D & 127u) == 0u) {
        dim3 grid(D >> 7u, slots, 1u);
        hipLaunchKernelGGL(
            (quant_moe_down_rot128_store_kernel<DecoderDispatcher, ExpertDesc>), grid, dim3(256u), 0, stream,
            act_rot_scratch, topk_ids, descs, w2_streams, w2_srow_f16, w2_osigns,
            w2_tilde_scratch, slots, D, inter);
        const uint32_t vecs = D >> 2u;
        hipLaunchKernelGGL(
            quant_moe_weighted_sum_bf16_kernel, dim3((vecs + 63u) >> 6u, T, 1u), dim3(64u), 0, stream,
            w2_tilde_scratch, topk_ids, topk_w, out_bf16, T, K_top, D);
    } else {
        const uint32_t nt_n = D >> 4u;
        dim3 grid((nt_n + 1u) >> 1u, slots, 1u);
        hipLaunchKernelGGL(
            (quant_moe_down_tile16_kernel<DecoderDispatcher, ExpertDesc>), grid, dim3(64u), 0, stream,
            act_rot_scratch, topk_ids, descs, w2_streams, w2_srow_f16, w2_tilde_scratch, slots, D, inter);
        const uint32_t drout = std::max(1u, w2_rot_out);
        dim3 rgrid(D / drout, T, 1u);
        uint32_t threads = (drout >= 128u) ? std::min<uint32_t>(drout >> 2u, 256u) : std::min<uint32_t>(drout, 256u);
        if (drout >= 128u) threads = (threads < 32u) ? 32u : (threads & ~31u);
        hipLaunchKernelGGL(
            (quant_moe_reduce_bf16_kernel<ExpertDesc>), rgrid, dim3(threads),
            static_cast<size_t>(drout * 2u) * sizeof(float), stream,
            w2_tilde_scratch, topk_ids, topk_w, descs, w2_osigns, out_bf16, T, K_top, D, drout);
    }
}

}
}
