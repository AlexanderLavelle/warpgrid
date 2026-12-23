#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {
namespace rocm_exl3 {

#if defined(__HIPCC__)

__device__ __forceinline__ __half2 exl3_decode_mul1_pair(uint32_t w0, uint32_t w1) {
    const uint32_t x0 = w0 * 0x83DCD12Du;
    const uint32_t x1 = w1 * 0x83DCD12Du;
#if defined(__gfx950__) || defined(__gfx942__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    uint32_t sum0, sum1;
    asm("v_sad_u8 %0, %1, 0, %2" : "=v"(sum0) : "v"(x0), "s"(0x6400u));
    asm("v_sad_u8 %0, %1, 0, %2" : "=v"(sum1) : "v"(x1), "s"(0x6400u));
#else
    const uint32_t sum0 = (x0 & 0xffu) + ((x0 >> 8) & 0xffu) + ((x0 >> 16) & 0xffu) + (x0 >> 24) + 0x6400u;
    const uint32_t sum1 = (x1 & 0xffu) + ((x1 >> 8) & 0xffu) + ((x1 >> 16) & 0xffu) + (x1 >> 24) + 0x6400u;
#endif
    const __half2 k_inv = __half2half2(__ushort_as_half(0x1eee));
    const __half2 k_bias = __half2half2(__ushort_as_half(0xc931));
    return __hfma2(__halves2half2(__ushort_as_half(static_cast<uint16_t>(sum0)),
                                  __ushort_as_half(static_cast<uint16_t>(sum1))),
                   k_inv, k_bias);
}

template <int OFF>
__device__ __forceinline__ uint32_t exl3_ext_const_bit(uint32_t u0, uint32_t u1, uint32_t u2) {
    if constexpr (OFF == 0) {
        return u0 >> 16;
    } else if constexpr (OFF <= 16) {
        return (u0 >> (16 - OFF)) & 0xffffu;
    } else if constexpr (OFF < 32) {
        return ((u0 << (OFF - 16)) | (u1 >> (48 - OFF))) & 0xffffu;
    } else if constexpr (OFF == 32) {
        return u1 >> 16;
    } else if constexpr (OFF <= 48) {
        return (u1 >> (48 - OFF)) & 0xffffu;
    } else if constexpr (OFF < 64) {
        return ((u1 << (OFF - 48)) | (u2 >> (80 - OFF))) & 0xffffu;
    } else {
        return (u2 >> (80 - OFF)) & 0xffffu;
    }
}

/**
 * Policy-compatible EXL3 16x16 QTIP/MCG trellis decoder for rocm_quant Tile16-F16 skeletons.
 */
template <int BITS_X2>
struct Exl3TrellisDecoder {
    static constexpr uint32_t kTileWords = static_cast<uint32_t>(BITS_X2 * 4);

    struct RawTile {
        uint32_t rw0;
        uint32_t rw1;
    };

    struct Plan {
        static constexpr int kBaseOff = (257 * BITS_X2) >> 1;
        static constexpr int kO1 = ((258 * BITS_X2) >> 1) - kBaseOff;
        static constexpr int kO2 = ((259 * BITS_X2) >> 1) - kBaseOff;
        static constexpr int kO3 = ((260 * BITS_X2) >> 1) - kBaseOff;
        static constexpr int kO4 = ((261 * BITS_X2) >> 1) - kBaseOff;
        static constexpr int kO5 = ((262 * BITS_X2) >> 1) - kBaseOff;
        static constexpr int kO6 = ((263 * BITS_X2) >> 1) - kBaseOff;
        static constexpr int kO7 = ((264 * BITS_X2) >> 1) - kBaseOff;

        uint32_t align;
        uint32_t inv;
        uint32_t w0i;
        uint32_t w1i;
        uint32_t w2i;
        uint32_t w3i;

        __device__ __forceinline__ explicit Plan(uint32_t lane) {
            const uint32_t b0 = (((lane * 8u + 257u) * static_cast<uint32_t>(BITS_X2)) >> 1) - 16u;
            const uint32_t i0 = b0 >> 5;
            align = b0 & 31u;
            inv = (32u - align) & 31u;
            w0i = i0 % kTileWords;
            w1i = (i0 + 1u) % kTileWords;
            w2i = (i0 + 2u) % kTileWords;
            w3i = (i0 + 3u) % kTileWords;
        }

        __device__ __forceinline__ RawTile load_raw(const uint32_t* __restrict__ ptr, uint32_t lane) const {
            RawTile raw{};
            if constexpr (BITS_X2 <= 8) {
                raw.rw0 = (lane < kTileWords) ? ptr[lane] : 0u;
                raw.rw1 = 0u;
            } else {
                raw.rw0 = ptr[lane];
                raw.rw1 = (lane + 32u < kTileWords) ? ptr[lane + 32u] : 0u;
            }
            return raw;
        }

        __device__ __forceinline__ void unpack_aligned_u96(const RawTile& raw,
                                                           uint32_t& u0, uint32_t& u1, uint32_t& u2) const {
            uint32_t a0, a1, a2, a3;
            if constexpr (BITS_X2 <= 8) {
                a0 = __shfl(raw.rw0, static_cast<int>(w0i), 32);
                a1 = __shfl(raw.rw0, static_cast<int>(w1i), 32);
                a2 = __shfl(raw.rw0, static_cast<int>(w2i), 32);
                a3 = 0u;
            } else if constexpr (BITS_X2 <= 13) {
                const uint32_t lo0 = __shfl(raw.rw0, static_cast<int>(w0i & 31u), 32);
                const uint32_t hi0 = __shfl(raw.rw1, static_cast<int>(w0i & 31u), 32);
                const uint32_t lo1 = __shfl(raw.rw0, static_cast<int>(w1i & 31u), 32);
                const uint32_t hi1 = __shfl(raw.rw1, static_cast<int>(w1i & 31u), 32);
                const uint32_t lo2 = __shfl(raw.rw0, static_cast<int>(w2i & 31u), 32);
                const uint32_t hi2 = __shfl(raw.rw1, static_cast<int>(w2i & 31u), 32);
                a0 = (w0i < 32u) ? lo0 : hi0;
                a1 = (w1i < 32u) ? lo1 : hi1;
                a2 = (w2i < 32u) ? lo2 : hi2;
                a3 = 0u;
            } else {
                const uint32_t lo0 = __shfl(raw.rw0, static_cast<int>(w0i & 31u), 32);
                const uint32_t hi0 = __shfl(raw.rw1, static_cast<int>(w0i & 31u), 32);
                const uint32_t lo1 = __shfl(raw.rw0, static_cast<int>(w1i & 31u), 32);
                const uint32_t hi1 = __shfl(raw.rw1, static_cast<int>(w1i & 31u), 32);
                const uint32_t lo2 = __shfl(raw.rw0, static_cast<int>(w2i & 31u), 32);
                const uint32_t hi2 = __shfl(raw.rw1, static_cast<int>(w2i & 31u), 32);
                const uint32_t lo3 = __shfl(raw.rw0, static_cast<int>(w3i & 31u), 32);
                const uint32_t hi3 = __shfl(raw.rw1, static_cast<int>(w3i & 31u), 32);
                a0 = (w0i < 32u) ? lo0 : hi0;
                a1 = (w1i < 32u) ? lo1 : hi1;
                a2 = (w2i < 32u) ? lo2 : hi2;
                a3 = (w3i < 32u) ? lo3 : hi3;
            }
            u0 = (align == 0u) ? a0 : ((a0 << align) | (a1 >> inv));
            u1 = (align == 0u) ? a1 : ((a1 << align) | (a2 >> inv));
            u2 = 0u;
            if constexpr (BITS_X2 >= 14) {
                u2 = (align == 0u) ? a2 : ((a2 << align) | (a3 >> inv));
            }
        }

        __device__ __forceinline__ void decode_h2(const RawTile& raw, uint32_t lane,
                                                  __half2& h01, __half2& h23,
                                                  __half2& h45, __half2& h67) const {
            (void)lane;
            uint32_t u0, u1, u2;
            unpack_aligned_u96(raw, u0, u1, u2);
            h01 = exl3_decode_mul1_pair(u0 >> 16, exl3_ext_const_bit<kO1>(u0, u1, u2));
            h23 = exl3_decode_mul1_pair(exl3_ext_const_bit<kO2>(u0, u1, u2), exl3_ext_const_bit<kO3>(u0, u1, u2));
            h45 = exl3_decode_mul1_pair(exl3_ext_const_bit<kO4>(u0, u1, u2), exl3_ext_const_bit<kO5>(u0, u1, u2));
            h67 = exl3_decode_mul1_pair(exl3_ext_const_bit<kO6>(u0, u1, u2), exl3_ext_const_bit<kO7>(u0, u1, u2));
        }

        __device__ __forceinline__ void decode_dot_f4(const RawTile& raw, uint32_t lane,
                                                      float2 x01, float2 x23,
                                                      float& acc0, float& acc1) const {
            (void)lane;
            uint32_t u0, u1, u2;
            unpack_aligned_u96(raw, u0, u1, u2);
            float2 f01 = __half22float2(exl3_decode_mul1_pair(u0 >> 16, exl3_ext_const_bit<kO1>(u0, u1, u2)));
            float2 f23 = __half22float2(exl3_decode_mul1_pair(exl3_ext_const_bit<kO2>(u0, u1, u2), exl3_ext_const_bit<kO3>(u0, u1, u2)));
            acc0 = fmaf(x01.x, f01.x, acc0);
            acc0 = fmaf(x01.y, f01.y, acc0);
            acc0 = fmaf(x23.x, f23.x, acc0);
            acc0 = fmaf(x23.y, f23.y, acc0);

            f01 = __half22float2(exl3_decode_mul1_pair(exl3_ext_const_bit<kO4>(u0, u1, u2), exl3_ext_const_bit<kO5>(u0, u1, u2)));
            f23 = __half22float2(exl3_decode_mul1_pair(exl3_ext_const_bit<kO6>(u0, u1, u2), exl3_ext_const_bit<kO7>(u0, u1, u2)));
            acc1 = fmaf(x01.x, f01.x, acc1);
            acc1 = fmaf(x01.y, f01.y, acc1);
            acc1 = fmaf(x23.x, f23.x, acc1);
            acc1 = fmaf(x23.y, f23.y, acc1);
        }

        __device__ __forceinline__ void decode_f4(const RawTile& raw, uint32_t lane,
                                                  float& d0, float& d1, float& d2, float& d3,
                                                  float& e0, float& e1, float& e2, float& e3) const {
            __half2 h01, h23, h45, h67;
            decode_h2(raw, lane, h01, h23, h45, h67);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            const float2 f45 = __half22float2(h45);
            const float2 f67 = __half22float2(h67);
            d0 = f01.x;
            d1 = f01.y;
            d2 = f23.x;
            d3 = f23.y;
            e0 = f45.x;
            e1 = f45.y;
            e2 = f67.x;
            e3 = f67.y;
        }
    };
};

#endif

struct Exl3FoldedShexp {
    const uint8_t* gate_trellis = nullptr;
    const uint16_t* gate_suh = nullptr;
    const uint16_t* gate_svh = nullptr;
    const uint8_t* up_trellis = nullptr;
    const uint16_t* up_suh = nullptr;
    const uint16_t* up_svh = nullptr;
    const uint8_t* down_trellis = nullptr;
    const uint16_t* down_suh = nullptr;
    const uint16_t* down_svh = nullptr;
    uint32_t gate_bits_x2 = 0u;
    uint32_t up_bits_x2 = 0u;
    uint32_t down_bits_x2 = 0u;
    float swiglu_clamp = 0.0f;
};

void launch_hadamard128_pre(const float* x, const uint16_t* suh_f16, float* xh,
                            uint32_t M, uint32_t K, hipStream_t stream);

void launch_hadamard128_pre_f16(const float* x, const uint16_t* suh_f16, uint16_t* xh_f16,
                                uint32_t M, uint32_t K, hipStream_t stream);

void launch_hadamard128_pre_dual_f16(const float* x, const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                     uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                     uint32_t M, uint32_t K, hipStream_t stream);

void launch_hadamard128_pre_bf16_to_f16(const uint16_t* x_bf16, const uint16_t* suh_f16, uint16_t* xh_f16,
                                        uint32_t M, uint32_t K, hipStream_t stream);

void launch_rmsnorm_hadamard128_pre_f16(const float* x, const float* norm_w,
                                        const uint16_t* suh_f16, uint16_t* xh_f16,
                                        float* out_norm,
                                        uint32_t M, uint32_t K, float eps,
                                        hipStream_t stream);

void launch_rmsnorm_hadamard128_pre_dual_f16(const float* x, const float* norm_w,
                                             const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                             uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                             float* out_norm,
                                             uint32_t M, uint32_t K, float eps,
                                             hipStream_t stream);

void launch_exl3_repack_n_major(const uint8_t* src_k_major, uint8_t* dst_n_major,
                                uint32_t K, uint32_t N, uint32_t bits_x2,
                                hipStream_t stream);

void launch_exl3_dequant_f16(const uint8_t* trellis, uint16_t* out_w_nk_f16,
                             uint32_t N, uint32_t K, uint32_t bits_x2,
                             hipStream_t stream, bool n_major = false);

void launch_exl3_gemv(const float* x, const uint8_t* trellis,
                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                      float* xh_scratch, float* y,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                      hipStream_t stream, bool n_major = false);

void launch_exl3_gemv_from_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                  const uint16_t* svh_f16, float* y,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                  hipStream_t stream, bool n_major = false, bool beta_add = false);

void launch_exl3_gemv_from_xh_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, uint16_t* y_bf16,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                          float clamp_scale, hipStream_t stream, bool n_major = false);

void launch_exl3_gemv_to_bf16(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y_f32_scratch, uint16_t* y_bf16,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                              hipStream_t stream, bool n_major = false);

void launch_exl3_prefill_dense_f16_to_f32(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, float* y,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                          hipStream_t stream, bool beta_add = false, bool n_major = false);

void launch_exl3_prefill_dense_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                           const uint16_t* svh_f16, uint16_t* y_bf16,
                                           uint32_t M, uint32_t N, uint32_t K, uint32_t bits_x2,
                                           hipStream_t stream, bool beta_add = false, bool n_major = false);

void launch_exl3_swiglu(const float* gate, const float* up, float* out,
                        uint32_t n, float clamp, hipStream_t stream);

void launch_exl3_dense_gate_up_swiglu(const float* x,
                                      const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh, uint32_t gate_bits_x2,
                                      const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint32_t up_bits_x2,
                                      float* xh_scratch, float* gate_tmp, float* up_tmp, float* out_act,
                                      uint32_t M, uint32_t N, uint32_t K, float clamp, hipStream_t stream,
                                      bool n_major = false);

void launch_exl3_grouped_gemv(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y,
                              uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                              uint32_t bits_x2, uint32_t group_stride_bytes,
                              hipStream_t stream, bool n_major = false);

void launch_exl3_moe_gate_up_swiglu(const float* x,
                                    const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh,
                                    uint32_t gate_bits_x2, uint32_t gate_stride_bytes,
                                    const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh,
                                    uint32_t up_bits_x2, uint32_t up_stride_bytes,
                                    const int32_t* topk_ids,
                                    float* xh_scratch, float* out_act,
                                    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                    uint32_t e_start, uint32_t e_count, float clamp,
                                    hipStream_t stream,
                                    float* gate_tmp = nullptr, float* up_tmp = nullptr,
                                    bool n_major = false);

void launch_exl3_moe_down_accum(const float* act,
                                const uint8_t* down_trellis, const uint16_t* down_suh, const uint16_t* down_svh,
                                uint32_t down_bits_x2, uint32_t down_stride_bytes,
                                const int32_t* topk_ids, const float* topk_w,
                                float* xh_scratch, float* out_hidden,
                                uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                uint32_t e_start, uint32_t e_count,
                                hipStream_t stream, bool n_major = false, bool overwrite = false,
                                const uint8_t* d_exp_bits_x2 = nullptr, const uint64_t* d_exp_offsets = nullptr,
                                const uint8_t* h_exp_bits_x2 = nullptr, const uint64_t* h_exp_offsets = nullptr,
                                const uint32_t* d_exp_inter = nullptr, const uint64_t* d_exp_inter_offsets = nullptr,
                                const uint32_t* h_exp_inter = nullptr, const uint64_t* h_exp_inter_offsets = nullptr,
                                bool reuse_compact = false);

void launch_exl3_moe_w1_clamped_relu2(const uint16_t* x_bf16,
                                      const uint8_t* w1_trellis, const uint16_t* w1_suh, const uint16_t* w1_svh,
                                      uint32_t w1_bits_x2, uint32_t w1_stride_bytes,
                                      const int32_t* topk_ids,
                                      float* xh_scratch, float* out_act,
                                      uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                      uint32_t e_start, uint32_t e_count, float clamp_scale,
                                      hipStream_t stream, bool n_major = false,
                                      const uint8_t* d_exp_bits_x2 = nullptr, const uint64_t* d_exp_offsets = nullptr,
                                      const uint8_t* h_exp_bits_x2 = nullptr, const uint64_t* h_exp_offsets = nullptr,
                                      const uint32_t* d_exp_inter = nullptr, const uint64_t* d_exp_inter_offsets = nullptr,
                                      const uint32_t* h_exp_inter = nullptr, const uint64_t* h_exp_inter_offsets = nullptr);

void launch_exl3_f32_to_bf16_clamped_relu2(const float* src, uint16_t* dst_bf16,
                                           uint32_t n, float clamp_scale, hipStream_t stream);

void preallocate_exl3_gemv_scratch(uint32_t max_M, uint32_t max_N, uint32_t max_K);

uint64_t get_exl3_rocm_scratch_generation();

void release_exl3_rocm_scratch();

}
}
