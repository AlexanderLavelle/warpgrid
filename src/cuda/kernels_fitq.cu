#include "kernels_fitq.cuh"
#include "quant_skeleton.cuh"
#include "models/qwen4/fitq_weights.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <stdexcept>

namespace ink {
namespace cuda_fitq {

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

template <uint32_t CodeId>
struct FitqTrellisDecoder {
    static constexpr uint32_t kWordsPerTile =
        (CodeId == 0u) ? 16u :
        (CodeId == 1u) ? 20u :
        (CodeId == 2u) ? 24u :
        (CodeId == 3u) ? 28u :
        (CodeId == 4u) ? 32u :
        (CodeId == 5u) ? 40u : 48u;

    static constexpr uint32_t kWc =
        (CodeId == 0u) ? 16u :
        (CodeId == 1u) ? 20u :
        (CodeId == 2u) ? 24u :
        (CodeId == 3u) ? 12u : 16u;

    static constexpr uint32_t kKs =
        (CodeId == 0u) ? 8u :
        (CodeId == 1u) ? 10u :
        (CodeId == 2u) ? 12u :
        (CodeId == 3u) ? 6u : 8u;

    static constexpr uint32_t kL = (CodeId == 3u) ? 24u : 32u;

    struct TileRegs {
        uint32_t w0;
        uint32_t w1;

        __device__ __forceinline__ uint32_t get_lo(uint32_t idx) const {
            return __shfl_sync(0xFFFFFFFFu, w0, idx);
        }

        __device__ __forceinline__ uint32_t get_hi(uint32_t idx) const {
            return __shfl_sync(0xFFFFFFFFu, w1, idx & 31u);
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
        constexpr uint32_t B = kWc << 5u;
        uint32_t e = (t + 1u) * kKs;
        uint32_t start = (e >= kL) ? (e - kL) : (B + e - kL);
        uint32_t wi0 = start >> 5u;
        uint32_t off = start & 31u;
        uint32_t wi1 = (wi0 + 1u < kWc) ? (wi0 + 1u) : 0u;
        uint32_t a = tr.get_lo(wi0);
        uint32_t b = tr.get_lo(wi1);
        uint32_t val = (off == 0u) ? a : __funnelshift_l(b, a, off);
        if constexpr (kL == 32u) return val;
        else return val >> (32u - kL);
    }

    __device__ __forceinline__ static uint32_t decode_step(const TileRegs& tr, uint32_t t) {
        if constexpr (CodeId <= 2u) {
            return fitq_word_syav_u32(window(tr, t), t);
        } else if constexpr (CodeId == 3u) {
            uint32_t cv = fitq_coarse_q2_u32(window(tr, t), t);
            uint32_t fv = (tr.get_lo(12u + (t >> 2u)) >> (2u * (t & 3u))) & 0x03030303u;
            return cv + 4u * fv;
        } else if constexpr (CodeId == 4u) {
            uint32_t cv = fitq_coarse_q3_u32(window(tr, t), t);
            uint32_t fv = (tr.get_lo(16u + (t >> 2u)) >> (2u * (t & 3u))) & 0x03030303u;
            return cv + 4u * fv;
        } else if constexpr (CodeId == 5u) {
            uint32_t cv = fitq_coarse_q3_u32(window(tr, t), t);
            uint32_t g = t >> 3u;
            uint32_t s = t & 7u;
            uint32_t base_w = 16u + 3u * g;
            uint32_t u0 = (t < 32u) ? tr.get_lo(base_w + 0u) : tr.get(base_w + 0u);
            uint32_t u1 = (t < 32u) ? tr.get_lo(base_w + 1u) : tr.get(base_w + 1u);
            uint32_t u2 = (t < 32u) ? tr.get_lo(base_w + 2u) : tr.get(base_w + 2u);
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
            uint32_t fv = (s < 4u) ? lo : hi;
            return 4u * cv + 7u * fv;
        } else {
            uint32_t cv = fitq_coarse_q3_u32(window(tr, t), t);
            uint32_t idx = 16u + (t >> 1u);
            uint32_t u = (t < 32u) ? tr.get_lo(idx) : tr.get_hi(idx);
            uint32_t fv = (u >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
            return 4u * cv + 3u * fv;
        }
    }
};

struct FitqPlain8Decoder {
    __device__ __forceinline__ static void accumulate_u16(
        uint4 wv,
        float4 x0,
        float4 x1,
        float4 x2,
        float4 x3,
        float& acc,
        float& x_sum) {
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
        uint2 wv,
        float4 x0,
        float4 x1,
        float& acc,
        float& x_sum) {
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

struct FitqMoeDecoderDispatcher {
    template <typename Decoder, uint32_t WARPS_K>
    __device__ __forceinline__ static void dot_strip_impl(
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        uint32_t lc = (lane & 3u) << 2u;
        size_t tile_base = static_cast<size_t>(ti) * nt_k;
        float a0 = 0.0f;
        float a1 = 0.0f;
        float x_sum = 0.0f;
        for (uint32_t tj = warp_id; tj < nt_k; tj += WARPS_K) {
            const uint32_t* tw = base_st + (tile_base + tj) * Decoder::kWordsPerTile;
            typename Decoder::TileRegs tr;
            Decoder::load_tile(tr, tw, lane);
            float4 xv = *reinterpret_cast<const float4*>(xm + (tj << 4u) + lc);
            x_sum += (xv.x + xv.y + xv.z + xv.w);
            uint32_t r0 = Decoder::decode_step(tr, lane);
            uint32_t r1 = Decoder::decode_step(tr, lane + 32u);
            a0 = fmaf(static_cast<float>(r0 & 0xFFu), xv.x, a0);
            a0 = fmaf(static_cast<float>((r0 >> 8u) & 0xFFu), xv.y, a0);
            a0 = fmaf(static_cast<float>((r0 >> 16u) & 0xFFu), xv.z, a0);
            a0 = fmaf(static_cast<float>((r0 >> 24u) & 0xFFu), xv.w, a0);
            a1 = fmaf(static_cast<float>(r1 & 0xFFu), xv.x, a1);
            a1 = fmaf(static_cast<float>((r1 >> 8u) & 0xFFu), xv.y, a1);
            a1 = fmaf(static_cast<float>((r1 >> 16u) & 0xFFu), xv.z, a1);
            a1 = fmaf(static_cast<float>((r1 >> 24u) & 0xFFu), xv.w, a1);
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
    __device__ __noinline__ static void dot_strip_cold(
        uint32_t code_id,
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        if (code_id == 5u) {
            dot_strip_impl<FitqTrellisDecoder<5u>, WARPS_K>(base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1);
        } else {
            dot_strip_impl<FitqTrellisDecoder<6u>, WARPS_K>(base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1);
        }
    }

    template <uint32_t WARPS_K>
    __device__ __forceinline__ static void dot_tile_strip(
        uint32_t code_id,
        const uint32_t* __restrict__ base_st,
        const float* __restrict__ xm,
        uint32_t ti,
        uint32_t nt_k,
        uint32_t warp_id,
        uint32_t lane,
        float centre,
        float& acc0,
        float& acc1) {
        switch (code_id) {
            case 0u: dot_strip_impl<FitqTrellisDecoder<0u>, WARPS_K>(base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 1u: dot_strip_impl<FitqTrellisDecoder<1u>, WARPS_K>(base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 2u: dot_strip_impl<FitqTrellisDecoder<2u>, WARPS_K>(base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 3u: dot_strip_impl<FitqTrellisDecoder<3u>, WARPS_K>(base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1); break;
            case 4u: dot_strip_impl<FitqTrellisDecoder<4u>, WARPS_K>(base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1); break;
            default: dot_strip_cold<WARPS_K>(code_id, base_st, xm, ti, nt_k, warp_id, lane, centre, acc0, acc1); break;
        }
    }
};

__global__ void fitq_embed_int8row_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ scale_f16,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t T,
    uint32_t D) {
    uint32_t t = blockIdx.x;
    if (t >= T) return;
    int32_t row = token_ids[t];
    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(t) * D;
    if (row < 0) {
        for (uint32_t c = threadIdx.x; c < D; c += blockDim.x) dst[c] = __float2bfloat16(0.0f);
        return;
    }
    float sr = __half2float(__ushort_as_half(__ldg(scale_f16 + static_cast<uint32_t>(row))));
    const uint8_t* src = u8 + static_cast<size_t>(static_cast<uint32_t>(row)) * D;
    for (uint32_t c = threadIdx.x; c < D; c += blockDim.x) {
        dst[c] = __float2bfloat16(sr * static_cast<float>(static_cast<int>(__ldg(src + c)) - 128));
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
    cudaStream_t stream) {
    if (M == 0u || D == 0u || block <= 1u) return;
    if (is_inv) {
        cuda_quant::launch_fwht_rot<false, false, true>(x, sign_bits, y, M, D, block, stream);
    } else {
        cuda_quant::launch_fwht_rot<false, false, false>(x, sign_bits, y, M, D, block, stream);
    }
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
    cudaStream_t stream) {
    (void)W;
    switch (code_id) {
        case 0u: cuda_quant::QuantLinear<FitqTrellisDecoder<0u>>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 1u: cuda_quant::QuantLinear<FitqTrellisDecoder<1u>>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 2u: cuda_quant::QuantLinear<FitqTrellisDecoder<2u>>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 3u: cuda_quant::QuantLinear<FitqTrellisDecoder<3u>>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 4u: cuda_quant::QuantLinear<FitqTrellisDecoder<4u>>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 5u: cuda_quant::QuantLinear<FitqTrellisDecoder<5u>>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        default: cuda_quant::QuantLinear<FitqTrellisDecoder<6u>>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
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
    cudaStream_t stream) {
    cuda_quant::QuantLinearRowwise<FitqPlain8Decoder>::launch_f32(
        x, u8, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y,
        M, N, K, rot_in, rot_out, stream);
}

void launch_fitq_packed_linear_bf16(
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
    uint32_t code_id,
    uint32_t W,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    cudaStream_t stream) {
    (void)W;
    switch (code_id) {
        case 0u: cuda_quant::QuantLinear<FitqTrellisDecoder<0u>>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 1u: cuda_quant::QuantLinear<FitqTrellisDecoder<1u>>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 2u: cuda_quant::QuantLinear<FitqTrellisDecoder<2u>>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 3u: cuda_quant::QuantLinear<FitqTrellisDecoder<3u>>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 4u: cuda_quant::QuantLinear<FitqTrellisDecoder<4u>>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 5u: cuda_quant::QuantLinear<FitqTrellisDecoder<5u>>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        default: cuda_quant::QuantLinear<FitqTrellisDecoder<6u>>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
    }
}

void launch_fitq_plain8_linear_bf16(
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
    cuda_quant::QuantLinearRowwise<FitqPlain8Decoder>::launch_bf16(
        x, u8, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32,
        M, N, K, rot_in, rot_out, stream);
}

void launch_fitq_embed_int8row_bf16(
    const int32_t* token_ids,
    const uint8_t* u8,
    const uint16_t* scale_f16,
    __nv_bfloat16* out_bf16,
    uint32_t T,
    uint32_t D,
    cudaStream_t stream) {
    if (T == 0u || D == 0u) return;
    fitq_embed_int8row_bf16_kernel<<<T, 256u, 0, stream>>>(token_ids, u8, scale_f16, out_bf16, T, D);
}

void launch_fitq_qwen4_moe_bf16(
    const __nv_bfloat16* x_bf16,
    const int32_t* topk_ids,
    const float* topk_w,
    const ink::Qwen4FitqExpertDesc* descs,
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
    cuda_quant::QuantMoE<FitqMoeDecoderDispatcher, ink::Qwen4FitqExpertDesc>::launch_bf16(
        x_bf16, topk_ids, topk_w, descs,
        gu_streams, gu_srow_f16, gu_osigns, gu_isigns,
        dn_streams, dn_srow_f16, dn_osigns, dn_isigns,
        x_rot_scratch, gu_tilde_scratch, act_rot_scratch, dn_tilde_scratch, out_bf16,
        T, K_top, D, inter, gu_rot_in, gu_rot_out, dn_rot_in, dn_rot_out, stream);
}

void launch_fitq2_packed_linear_f32(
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
    uint32_t code_idx,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    cudaStream_t stream) {
    switch (code_idx) {
        case 0u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<0u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 1u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<1u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 2u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<2u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 3u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<3u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 4u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<4u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 5u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<5u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 6u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<6u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 7u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<7u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 8u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<8u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 9u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<9u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 10u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<10u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 11u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<11u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 12u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<12u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 13u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<13u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 14u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<14u>, true>::launch_f32(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        default: throw std::invalid_argument("Unsupported FITQ 2.0 trellis code_idx: " + std::to_string(code_idx));
    }
}

void launch_fitq2_packed_linear_bf16(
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
    uint32_t code_idx,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    cudaStream_t stream) {
    switch (code_idx) {
        case 0u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<0u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 1u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<1u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 2u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<2u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 3u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<3u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 4u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<4u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 5u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<5u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 6u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<6u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 7u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<7u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 8u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<8u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 9u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<9u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 10u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<10u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 11u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<11u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 12u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<12u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 13u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<13u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        case 14u: cuda_quant::QuantLinear<cuda_quant::Fitq2TrellisDecoder<14u>, true>::launch_bf16(x, streams, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32, M, N, K, unit, centre, rot_in, rot_out, stream); break;
        default: throw std::invalid_argument("Unsupported FITQ 2.0 trellis code_idx: " + std::to_string(code_idx));
    }
}

void launch_fitq2_plain8_linear_f32(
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
    cuda_quant::QuantLinearRowwise<cuda_quant::Fitq2Plain8Decoder>::launch_f32(
        x, u8, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y,
        M, N, K, rot_in, rot_out, stream);
}

void launch_fitq2_plain8_linear_bf16(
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
    cuda_quant::QuantLinearRowwise<cuda_quant::Fitq2Plain8Decoder>::launch_bf16(
        x, u8, s_row_f16, sign_in_bits, sign_out_bits, x_rot_scratch, y_tilde_scratch, y_bf16, y_f32,
        M, N, K, rot_in, rot_out, stream);
}

void launch_fitq2_qwen4_moe_bf16(
    const __nv_bfloat16* x_bf16,
    const int32_t* topk_ids,
    const float* topk_w,
    const ink::Qwen4FitqExpertDesc* descs,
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
    cuda_quant::QuantMoE<cuda_quant::Fitq2MoeDecoderDispatcher, ink::Qwen4FitqExpertDesc, true>::launch_bf16(
        x_bf16, topk_ids, topk_w, descs,
        gu_streams, gu_srow_f16, gu_osigns, gu_isigns,
        dn_streams, dn_srow_f16, dn_osigns, dn_isigns,
        x_rot_scratch, gu_tilde_scratch, act_rot_scratch, dn_tilde_scratch, out_bf16,
        T, K_top, D, inter, gu_rot_in, gu_rot_out, dn_rot_in, dn_rot_out, stream);
}

void launch_fitq2_nemochonk_moe_bf16(
    const __nv_bfloat16* x_bf16,
    const int32_t* topk_ids,
    const float* topk_w,
    const Fitq2NemoChonkExpertDesc* descs,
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
    int uniform_w1_code,
    int uniform_w2_code) {
    cuda_quant::QuantNemoChonkMoE<cuda_quant::Fitq2MoeDecoderDispatcher, Fitq2NemoChonkExpertDesc>::launch_bf16(
        x_bf16, topk_ids, topk_w, descs,
        w1_streams, w1_srow_f16, w1_osigns, w1_isigns,
        w2_streams, w2_srow_f16, w2_osigns, w2_isigns,
        x_rot_scratch, w1_tilde_scratch, act_rot_scratch, w2_tilde_scratch, out_bf16, per_slot_out_f32,
        T, K_top, D, inter, e_start, e_count,
        w1_rot_in, w1_rot_out, w2_rot_in, w2_rot_out, clamp_scale, stream,
        uniform_w1_code, uniform_w2_code);
}

}
}
