#include "kernels_fitq.hpp"
#include "quant_skeleton.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <stdexcept>

namespace ink {
namespace rocm_fitq {

namespace {

template <uint32_t kWc, uint32_t kKs, uint32_t kL>
struct FitqWindowPrep {
    uint32_t wi0;
    uint32_t wi1;
    uint32_t off;
};

template <uint32_t kWc, uint32_t kKs, uint32_t kL>
__device__ __forceinline__ FitqWindowPrep<kWc, kKs, kL> prep_window(uint32_t t) {
    constexpr uint32_t kB = kWc << 5u;
    const uint32_t e = (t + 1u) * kKs;
    const uint32_t start = (e >= kL) ? (e - kL) : (kB + e - kL);
    const uint32_t wi0 = start >> 5u;
    const uint32_t off = start & 31u;
    const uint32_t wi1 = (wi0 + 1u < kWc) ? (wi0 + 1u) : 0u;
    return {wi0, wi1, off};
}

template <uint32_t kWc, uint32_t kKs, uint32_t kL>
__device__ __forceinline__ uint32_t eval_window(
    const uint32_t* __restrict__ w,
    const FitqWindowPrep<kWc, kKs, kL>& wp) {
    const uint32_t w0 = w[wp.wi0];
    const uint32_t w1 = w[wp.wi1];
    const uint32_t val = (wp.off == 0u) ? w0 : ((w0 << wp.off) | (w1 >> (32u - wp.off)));
    if constexpr (kL == 32u) return val;
    return val >> (32u - kL);
}

__device__ __forceinline__ uint32_t syav_const_for_phase(uint32_t p) {
    constexpr uint32_t kC[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    return kC[p & 3u];
}

__device__ __forceinline__ uint32_t q_const0_for_phase(uint32_t p) {
    constexpr uint32_t kC[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    return kC[p & 3u];
}

__device__ __forceinline__ uint32_t q_const1_for_phase(uint32_t p) {
    constexpr uint32_t kC[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    return kC[p & 3u];
}

template <uint32_t kWc, uint32_t kKs>
struct FitqSyavDecoder {
    static constexpr uint32_t kTileWords = kWc;
    struct StepState {
        FitqWindowPrep<kWc, kKs, 32u> wp;
        uint32_t k;
    };
    __device__ __forceinline__ static StepState prepare(uint32_t t) {
        return {prep_window<kWc, kKs, 32u>(t), syav_const_for_phase(t)};
    }
    __device__ __forceinline__ static uint32_t decode4_u8(
        const uint32_t* __restrict__ s_tw,
        const StepState& st) {
        const uint32_t x = eval_window(s_tw, st.wp);
        const uint32_t r1 = x * st.k;
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
};

struct FitqT3p5Decoder {
    static constexpr uint32_t kTileWords = 28u;
    struct StepState {
        FitqWindowPrep<12u, 6u, 24u> wp;
        uint32_t k0;
        uint32_t fine_idx;
        uint32_t fine_shift;
    };
    __device__ __forceinline__ static StepState prepare(uint32_t t) {
        return {prep_window<12u, 6u, 24u>(t), q_const0_for_phase(t), 12u + (t >> 2u), 2u * (t & 3u)};
    }
    __device__ __forceinline__ static uint32_t decode4_u8(
        const uint32_t* __restrict__ s_tw,
        const StepState& st) {
        const uint32_t A = eval_window(s_tw, st.wp) * st.k0;
        const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
        const uint32_t fv = (s_tw[st.fine_idx] >> st.fine_shift) & 0x03030303u;
        return cv + (fv << 2u);
    }
};

struct FitqT4Decoder {
    static constexpr uint32_t kTileWords = 32u;
    struct StepState {
        FitqWindowPrep<16u, 8u, 32u> wp;
        uint32_t k0;
        uint32_t k1;
        uint32_t fine_idx;
        uint32_t fine_shift;
    };
    __device__ __forceinline__ static StepState prepare(uint32_t t) {
        return {
            prep_window<16u, 8u, 32u>(t),
            q_const0_for_phase(t),
            q_const1_for_phase(t),
            16u + (t >> 2u),
            2u * (t & 3u)};
    }
    __device__ __forceinline__ static uint32_t decode4_u8(
        const uint32_t* __restrict__ s_tw,
        const StepState& st) {
        const uint32_t x = eval_window(s_tw, st.wp);
        const uint32_t A = x * st.k0;
        const uint32_t B = x * st.k1;
        const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
        const uint32_t fv = (s_tw[st.fine_idx] >> st.fine_shift) & 0x03030303u;
        return cv + (fv << 2u);
    }
};

struct FitqT5Decoder {
    static constexpr uint32_t kTileWords = 40u;
    struct StepState {
        FitqWindowPrep<16u, 8u, 32u> wp;
        uint32_t k0;
        uint32_t k1;
        uint32_t f_idx0;
        uint32_t f_sh0;
        uint32_t f_m0;
        uint32_t f_idx1;
        uint32_t f_sh1;
        uint32_t f_m1;
    };
    __device__ __forceinline__ static StepState prepare(uint32_t t) {
        const uint32_t base = 16u + 3u * (t >> 3u);
        const uint32_t s = t & 7u;
        uint32_t idx0 = base;
        uint32_t sh0 = 0u;
        uint32_t m0 = 0x07070707u;
        uint32_t idx1 = base;
        uint32_t sh1 = 0u;
        uint32_t m1 = 0u;
        if (s < 6u) {
            idx0 = base + (s >> 1u);
            sh0 = (s & 1u) ? 3u : 0u;
        } else if (s == 6u) {
            idx0 = base + 0u;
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
        return {
            prep_window<16u, 8u, 32u>(t),
            q_const0_for_phase(t),
            q_const1_for_phase(t),
            idx0, sh0, m0, idx1, sh1, m1};
    }
    __device__ __forceinline__ static uint32_t decode4_u8(
        const uint32_t* __restrict__ s_tw,
        const StepState& st) {
        const uint32_t x = eval_window(s_tw, st.wp);
        const uint32_t A = x * st.k0;
        const uint32_t B = x * st.k1;
        const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
        uint32_t fv = (s_tw[st.f_idx0] >> st.f_sh0) & st.f_m0;
        if (st.f_m1 != 0u) {
            fv |= (s_tw[st.f_idx1] >> st.f_sh1) & st.f_m1;
        }
        return 4u * cv + 7u * fv;
    }
};

struct FitqT6Decoder {
    static constexpr uint32_t kTileWords = 48u;
    struct StepState {
        FitqWindowPrep<16u, 8u, 32u> wp;
        uint32_t k0;
        uint32_t k1;
        uint32_t fine_idx;
        uint32_t fine_shift;
    };
    __device__ __forceinline__ static StepState prepare(uint32_t t) {
        return {
            prep_window<16u, 8u, 32u>(t),
            q_const0_for_phase(t),
            q_const1_for_phase(t),
            16u + (t >> 1u),
            4u * (t & 1u)};
    }
    __device__ __forceinline__ static uint32_t decode4_u8(
        const uint32_t* __restrict__ s_tw,
        const StepState& st) {
        const uint32_t x = eval_window(s_tw, st.wp);
        const uint32_t A = x * st.k0;
        const uint32_t B = x * st.k1;
        const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
        const uint32_t fv = (s_tw[st.fine_idx] >> st.fine_shift) & 0x0F0F0F0Fu;
        return 4u * cv + 3u * fv;
    }
};

using FitqT2Decoder = FitqSyavDecoder<16u, 8u>;
using FitqT2p5Decoder = FitqSyavDecoder<20u, 10u>;
using FitqT3Decoder = FitqSyavDecoder<24u, 12u>;

struct FitqMoeDispatcher {
    static constexpr uint32_t kMaxLdsWords = 128u;

    __device__ __forceinline__ static void dispatch_dot(
        uint32_t code_id,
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
        uint32_t nt_n) {
        (void)nt_n;
        switch (code_id) {
            case 0u:
                rocm_quant::moe_tile16_dot_wave32<FitqT2Decoder>(
                    xm, base_st, s_tw0, s_tw1, ti, nt_k, lane, centre, valid_tile, acc0, acc1);
                break;
            case 1u:
                rocm_quant::moe_tile16_dot_wave32<FitqT2p5Decoder>(
                    xm, base_st, s_tw0, s_tw1, ti, nt_k, lane, centre, valid_tile, acc0, acc1);
                break;
            case 2u:
                rocm_quant::moe_tile16_dot_wave32<FitqT3Decoder>(
                    xm, base_st, s_tw0, s_tw1, ti, nt_k, lane, centre, valid_tile, acc0, acc1);
                break;
            case 3u:
                rocm_quant::moe_tile16_dot_wave32<FitqT3p5Decoder>(
                    xm, base_st, s_tw0, s_tw1, ti, nt_k, lane, centre, valid_tile, acc0, acc1);
                break;
            case 4u:
                rocm_quant::moe_tile16_dot_wave32<FitqT4Decoder>(
                    xm, base_st, s_tw0, s_tw1, ti, nt_k, lane, centre, valid_tile, acc0, acc1);
                break;
            case 5u:
                rocm_quant::moe_tile16_dot_wave32<FitqT5Decoder>(
                    xm, base_st, s_tw0, s_tw1, ti, nt_k, lane, centre, valid_tile, acc0, acc1);
                break;
            default:
                rocm_quant::moe_tile16_dot_wave32<FitqT6Decoder>(
                    xm, base_st, s_tw0, s_tw1, ti, nt_k, lane, centre, valid_tile, acc0, acc1);
                break;
        }
    }
};

struct Fitq2MoeDispatcher {
    static constexpr uint32_t kMaxLdsWords = 1u;
    static constexpr bool kHasGroupedM8 = true;

    __device__ __noinline__ static void dispatch_dot_range_rare(
        uint32_t code_id,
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
        uint32_t nt_n) {
        switch (code_id) {
            case 20050u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq0p5Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20075u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq0p75Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20100u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq1Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20125u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq1p25Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20150u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq1p5Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20175u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq1p75Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 10345u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq4p5Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 1035u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq5Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 10355u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq5p5Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            default:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq6Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
        }
    }

    __device__ __forceinline__ static void dispatch_dot_range(
        uint32_t code_id,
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
        uint32_t nt_n) {
        switch (code_id) {
            case 2030u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq3Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 10235u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq3p5Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 10325u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq2p5Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 4u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq4Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 2020u:
                rocm_quant::moe_tile16_dot_range_wave32<rocm_quant::Fitq2Fq2Decoder, true>(
                    xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            default:
                dispatch_dot_range_rare(
                    code_id, xm, base_st, s_tw0, ti, nt_k, tj_start, tj_end, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
        }
    }

    __device__ __forceinline__ static void dispatch_dot(
        uint32_t code_id,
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
        uint32_t nt_n) {
        (void)s_tw1;
        dispatch_dot_range(
            code_id, xm, base_st, s_tw0, ti, nt_k, 0u, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
    }

    __device__ __noinline__ static void dispatch_dot_m8_rare(
        uint32_t code_id,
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
        switch (code_id) {
            case 20050u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq0p5Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20075u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq0p75Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20100u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq1Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20125u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq1p25Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20150u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq1p5Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 20175u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq1p75Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 10345u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq4p5Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 1035u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq5Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 10355u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq5p5Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            default:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq6Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
        }
    }

    __device__ __forceinline__ static void dispatch_dot_m8(
        uint32_t code_id,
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
        switch (code_id) {
            case 2030u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq3Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 10235u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq3p5Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 10325u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq2p5Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 4u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq4Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            case 2020u:
                rocm_quant::moe_tile16_dot_m8_wave32<rocm_quant::Fitq2Fq2Decoder, true>(
                    x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
            default:
                dispatch_dot_m8_rare(
                    code_id, x_ptrs, cnt, base_st, ti, nt_k, lane, centre, valid_tile, acc0, acc1, nt_n);
                break;
        }
    }

    __device__ __noinline__ static void dispatch_decode_bf16_lds_rare(
        uint32_t code_id,
        const uint32_t* __restrict__ base_st,
        uint32_t ti,
        uint32_t tj,
        uint32_t nt_k,
        uint32_t nt_n,
        uint32_t lane,
        float centre,
        uint16_t* __restrict__ s_w_tile) {
        switch (code_id) {
            case 20050u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq0p5Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 20075u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq0p75Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 20100u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq1Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 20125u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq1p25Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 20150u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq1p5Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 20175u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq1p75Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 10345u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq4p5Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 1035u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq5Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 10355u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq5p5Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            default:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq6Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
        }
    }

    __device__ __forceinline__ static void dispatch_decode_bf16_lds(
        uint32_t code_id,
        const uint32_t* __restrict__ base_st,
        uint32_t ti,
        uint32_t tj,
        uint32_t nt_k,
        uint32_t nt_n,
        uint32_t lane,
        float centre,
        uint16_t* __restrict__ s_w_tile) {
        switch (code_id) {
            case 2030u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq3Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 10235u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq3p5Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 10325u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq2p5Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 4u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq4Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            case 2020u:
                rocm_quant::moe_tile16_decode_bf16_lds_wave32<rocm_quant::Fitq2Fq2Decoder, true>(
                    base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
            default:
                dispatch_decode_bf16_lds_rare(
                    code_id, base_st, ti, tj, nt_k, nt_n, lane, centre, s_w_tile);
                break;
        }
    }
};

void dispatch_fitq2_packed_linear(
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
    uint32_t code_id,
    float unit,
    float centre,
    uint32_t rot_out,
    hipStream_t stream) {
    switch (code_id) {
        case 20050u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq0p5Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 20075u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq0p75Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 20100u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq1Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 20125u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq1p25Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 20150u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq1p5Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 20175u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq1p75Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 2020u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq2Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 10325u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq2p5Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 2030u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq3Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 10235u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq3p5Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 4u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq4Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 10345u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq4p5Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 1035u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq5Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 10355u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq5p5Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 1046u:
            rocm_quant::launch_quant_linear_tile16<rocm_quant::Fitq2Fq6Decoder, true>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        default:
            throw std::invalid_argument("Unsupported FITQ 2.0 code_id");
    }
}

void dispatch_fitq_packed_linear(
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
    uint32_t code_id,
    float unit,
    float centre,
    uint32_t rot_out,
    hipStream_t stream) {
    switch (code_id) {
        case 0u:
            rocm_quant::launch_quant_linear_tile16<FitqT2Decoder>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 1u:
            rocm_quant::launch_quant_linear_tile16<FitqT2p5Decoder>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 2u:
            rocm_quant::launch_quant_linear_tile16<FitqT3Decoder>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 3u:
            rocm_quant::launch_quant_linear_tile16<FitqT3p5Decoder>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 4u:
            rocm_quant::launch_quant_linear_tile16<FitqT4Decoder>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 5u:
            rocm_quant::launch_quant_linear_tile16<FitqT5Decoder>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        case 6u:
            rocm_quant::launch_quant_linear_tile16<FitqT6Decoder>(
                x_rot, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
                M, N, K, unit, centre, rot_out, stream);
            break;
        default:
            throw std::invalid_argument("Unsupported FITQ code_id");
    }
}

__global__ void fitq_embed_int8row_bf16_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ u8,
    const uint16_t* __restrict__ scale_f16,
    __hip_bfloat16* __restrict__ out_bf16,
    uint32_t T,
    uint32_t D) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const int32_t row = token_ids[t];
    __hip_bfloat16* dst = out_bf16 + static_cast<size_t>(t) * D;
    if (row < 0) {
        for (uint32_t c = threadIdx.x; c < D; c += blockDim.x) dst[c] = __float2bfloat16(0.0f);
        return;
    }
    __half hs = *reinterpret_cast<const __half*>(&scale_f16[static_cast<uint32_t>(row)]);
    const float sr = __half2float(hs);
    const uint8_t* src = u8 + static_cast<size_t>(static_cast<uint32_t>(row)) * D;
    for (uint32_t c = threadIdx.x; c < D; c += blockDim.x) {
        dst[c] = __float2bfloat16(sr * static_cast<float>(static_cast<int>(src[c]) - 128));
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
    if (block > 8192u || (block & (block - 1u)) != 0u || (D % block) != 0u) {
        throw std::invalid_argument("FITQ GPU FWHT block must be a power of two <= 8192 dividing D");
    }
    rocm_quant::launch_fwht_rot_f32(x, sign_bits, y, M, D, block, is_inv, stream);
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
    (void)W;
    if (M == 0u || N == 0u || K == 0u) return;
    const float* x_eff = x;
    if (rot_in > 1u) {
        launch_fitq_fwht_rot_f32(x, sign_in_bits, x_rot_scratch, M, K, rot_in, false, stream);
        x_eff = x_rot_scratch;
    }
    dispatch_fitq_packed_linear(
        x_eff, streams, s_row_f16, sign_out_bits, y_tilde_scratch, nullptr, y,
        M, N, K, code_id, unit, centre, rot_out, stream);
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
    rocm_quant::launch_quant_linear_plain8(
        x_eff, u8, s_row_f16, sign_out_bits, y_tilde_scratch, nullptr, y,
        M, N, K, rot_out, stream);
}

void launch_fitq_packed_linear_bf16(
    const __hip_bfloat16* x,
    const uint32_t* streams,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    __hip_bfloat16* y_bf16,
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
    hipStream_t stream,
    bool skip_rot_in) {
    (void)W;
    if (M == 0u || N == 0u || K == 0u) return;
    if (!skip_rot_in) {
        rocm_quant::launch_fwht_rot_bf16_to_f32(x, sign_in_bits, x_rot_scratch, M, K, rot_in, stream);
    }
    dispatch_fitq_packed_linear(
        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
        M, N, K, code_id, unit, centre, rot_out, stream);
}

void launch_fitq_plain8_linear_bf16(
    const __hip_bfloat16* x,
    const uint8_t* u8,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    __hip_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t rot_in,
    uint32_t rot_out,
    hipStream_t stream) {
    if (M == 0u || N == 0u || K == 0u) return;
    rocm_quant::launch_fwht_rot_bf16_to_f32(x, sign_in_bits, x_rot_scratch, M, K, rot_in, stream);
    rocm_quant::launch_quant_linear_plain8(
        x_rot_scratch, u8, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
        M, N, K, rot_out, stream);
}

void launch_fitq_embed_int8row_bf16(
    const int32_t* token_ids,
    const uint8_t* u8,
    const uint16_t* scale_f16,
    __hip_bfloat16* out_bf16,
    uint32_t T,
    uint32_t D,
    hipStream_t stream) {
    if (T == 0u || D == 0u) return;
    hipLaunchKernelGGL(
        fitq_embed_int8row_bf16_kernel, dim3(T), dim3(256u), 0, stream,
        token_ids, u8, scale_f16, out_bf16, T, D);
}

void launch_fitq_qwen4_moe_bf16(
    const __hip_bfloat16* x_bf16,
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
    rocm_quant::launch_quant_moe_bf16<FitqMoeDispatcher, ink::Qwen4FitqExpertDesc>(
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
    uint32_t code_id,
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
    dispatch_fitq2_packed_linear(
        x_eff, streams, s_row_f16, sign_out_bits, y_tilde_scratch, nullptr, y,
        M, N, K, code_id, unit, centre, rot_out, stream);
}

void launch_fitq2_packed_linear_bf16(
    const __hip_bfloat16* x,
    const uint32_t* streams,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    __hip_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t code_id,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    hipStream_t stream,
    bool skip_rot_in) {
    if (M == 0u || N == 0u || K == 0u) return;
    if (!skip_rot_in) {
        rocm_quant::launch_fwht_rot_bf16_to_f32(x, sign_in_bits, x_rot_scratch, M, K, rot_in, stream);
    }
    dispatch_fitq2_packed_linear(
        x_rot_scratch, streams, s_row_f16, sign_out_bits, y_tilde_scratch, y_bf16, y_f32,
        M, N, K, code_id, unit, centre, rot_out, stream);
}

void launch_fitq2_qwen4_moe_bf16(
    const __hip_bfloat16* x_bf16,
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
    rocm_quant::launch_quant_moe_bf16<Fitq2MoeDispatcher, ink::Qwen4FitqExpertDesc>(
        x_bf16, topk_ids, topk_w, descs,
        gu_streams, gu_srow_f16, gu_osigns, gu_isigns,
        dn_streams, dn_srow_f16, dn_osigns, dn_isigns,
        x_rot_scratch, gu_tilde_scratch, act_rot_scratch, dn_tilde_scratch, out_bf16,
        T, K_top, D, inter, gu_rot_in, gu_rot_out, dn_rot_in, dn_rot_out, stream);
}

void launch_fitq2_nemochonk_moe_bf16(
    const __hip_bfloat16* x_bf16,
    const int32_t* topk_ids,
    const float* topk_w,
    const ink::Qwen4FitqExpertDesc* descs,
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
    rocm_quant::launch_quant_moe_relu2_bf16<Fitq2MoeDispatcher, ink::Qwen4FitqExpertDesc>(
        x_bf16, topk_ids, topk_w, descs,
        w1_streams, w1_srow_f16, w1_osigns, w1_isigns,
        w2_streams, w2_srow_f16, w2_osigns, w2_isigns,
        x_rot_scratch, w1_tilde_scratch, act_rot_scratch, w2_tilde_scratch, out_bf16,
        T, K_top, D, inter, w1_rot_in, w1_rot_out, w2_rot_in, w2_rot_out, clamp_scale, stream);
}

}
}
