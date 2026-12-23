#include <metal_stdlib>
#include "quant_skeleton.metal"
using namespace metal;

struct GgufQuantParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
};

inline float gguf_rd_f16(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(bits));
}

inline void gguf_get_scale_min_k4(uint j, device const uchar* q, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = uint(q[j] & 63u);
        mn = uint(q[j + 4u] & 63u);
    } else {
        sc = uint((q[j + 4u] & 0xFu) | ((q[j - 4u] >> 6u) << 4u));
        mn = uint((q[j + 4u] >> 4u) | ((q[j] >> 6u) << 4u));
    }
}

struct GgufQ4KDecoder {
    static constant constexpr uint kBlockElems = 256u;
    static constant constexpr uint kBlockBytes = 144u;

    static inline float dot_block_simd(
        device const uchar* blk_ptr,
        device const float* x_blk,
        uint lane)
    {
        float d = gguf_rd_f16(blk_ptr);
        float dmin = gguf_rd_f16(blk_ptr + 2u);
        device const uchar* scales = blk_ptr + 4u;
        uint c = lane >> 3u;
        uint g = (lane & 7u) << 2u;
        uint sc0, m0, sc1, m1;
        gguf_get_scale_min_k4(c * 2u + 0u, scales, sc0, m0);
        gguf_get_scale_min_k4(c * 2u + 1u, scales, sc1, m1);
        float d1 = d * float(sc0);
        float mn1 = dmin * float(m0);
        float d2 = d * float(sc1);
        float mn2 = dmin * float(m1);
        device const uchar* qp = blk_ptr + 16u + c * 32u + g;
        uint q4 = uint(qp[0]) | (uint(qp[1]) << 8u) | (uint(qp[2]) << 16u) | (uint(qp[3]) << 24u);
        float4 x_lo = *reinterpret_cast<device const float4*>(x_blk + c * 64u + g);
        float4 x_hi = *reinterpret_cast<device const float4*>(x_blk + c * 64u + 32u + g);
        float4 q_lo = float4(float(q4 & 0xFu), float((q4 >> 8u) & 0xFu), float((q4 >> 16u) & 0xFu), float((q4 >> 24u) & 0xFu));
        float4 q_hi = float4(float((q4 >> 4u) & 0xFu), float((q4 >> 12u) & 0xFu), float((q4 >> 20u) & 0xFu), float((q4 >> 28u) & 0xFu));
        float s_lo = x_lo.x + x_lo.y + x_lo.z + x_lo.w;
        float s_hi = x_hi.x + x_hi.y + x_hi.z + x_hi.w;
        return fma(d1, dot(q_lo, x_lo), -mn1 * s_lo) + fma(d2, dot(q_hi, x_hi), -mn2 * s_hi);
    }

    static inline void unpack16_to_sB(
        device const uchar* wrow,
        uint k_off,
        threadgroup half* sB,
        uint kc,
        uint nr)
    {
        uint sb = k_off >> 8u;
        uint rem = k_off & 255u;
        uint sub = rem >> 5u;
        uint chunk = sub >> 1u;
        uint is_hi = sub & 1u;
        uint inner = rem & 31u;
        device const uchar* blk = wrow + ulong(sb) * ulong(kBlockBytes);
        float d = gguf_rd_f16(blk);
        float dmin = gguf_rd_f16(blk + 2u);
        uint sc, mn;
        gguf_get_scale_min_k4(sub, blk + 4u, sc, mn);
        float dl = d * float(sc);
        float ml = dmin * float(mn);
        device const uchar* qp = blk + 16u + chunk * 32u + inner;
        for (uint j = 0u; j < 16u; ++j) {
            uchar qb = qp[j];
            uint q = is_hi != 0u ? uint(qb >> 4u) : uint(qb & 0xFu);
            sB[(kc + j) * 64u + nr] = half(fma(dl, float(q), -ml));
        }
    }
};

struct GgufQ6KDecoder {
    static constant constexpr uint kBlockElems = 256u;
    static constant constexpr uint kBlockBytes = 210u;

    static inline float dot_block_simd(
        device const uchar* blk_ptr,
        device const float* x_blk,
        uint lane)
    {
        uint h = lane >> 4u;
        uint g = (lane & 15u) << 1u;
        uint is = (lane & 15u) >> 3u;
        device const uchar* qlh = blk_ptr + h * 64u + g;
        device const uchar* qhh = blk_ptr + 128u + h * 32u + g;
        device const char* sch = reinterpret_cast<device const char*>(blk_ptr + 192u) + h * 8u + is;
        device const float* xh = x_blk + h * 128u + g;
        float d = gguf_rd_f16(blk_ptr + 208u);
        float s0 = float(sch[0]);
        float s2 = float(sch[2]);
        float s4 = float(sch[4]);
        float s6 = float(sch[6]);
        uchar l00 = qlh[0], l01 = qlh[1];
        uchar l10 = qlh[32], l11 = qlh[33];
        uchar h0 = qhh[0], h1 = qhh[1];
        float2 x0 = *reinterpret_cast<device const float2*>(xh);
        float2 x1 = *reinterpret_cast<device const float2*>(xh + 32u);
        float2 x2 = *reinterpret_cast<device const float2*>(xh + 64u);
        float2 x3 = *reinterpret_cast<device const float2*>(xh + 96u);
        float2 q0 = float2(
            float(int((l00 & 0xFu) | (((h0 >> 0u) & 3u) << 4u)) - 32),
            float(int((l01 & 0xFu) | (((h1 >> 0u) & 3u) << 4u)) - 32));
        float2 q1 = float2(
            float(int((l10 & 0xFu) | (((h0 >> 2u) & 3u) << 4u)) - 32),
            float(int((l11 & 0xFu) | (((h1 >> 2u) & 3u) << 4u)) - 32));
        float2 q2 = float2(
            float(int((l00 >> 4u) | (((h0 >> 4u) & 3u) << 4u)) - 32),
            float(int((l01 >> 4u) | (((h1 >> 4u) & 3u) << 4u)) - 32));
        float2 q3 = float2(
            float(int((l10 >> 4u) | (((h0 >> 6u) & 3u) << 4u)) - 32),
            float(int((l11 >> 4u) | (((h1 >> 6u) & 3u) << 4u)) - 32));
        float sum = s0 * dot(q0, x0) + s2 * dot(q1, x1) + s4 * dot(q2, x2) + s6 * dot(q3, x3);
        return d * sum;
    }

    static inline void unpack16_to_sB(
        device const uchar* wrow,
        uint k_off,
        threadgroup half* sB,
        uint kc,
        uint nr)
    {
        uint sb = k_off >> 8u;
        uint rem = k_off & 255u;
        uint sub = rem >> 5u;
        uint half128 = sub >> 2u;
        uint q_part = sub & 3u;
        uint half_k = (rem >> 4u) & 1u;
        uint inner = rem & 31u;
        device const uchar* blk = wrow + ulong(sb) * ulong(kBlockBytes);
        float d = gguf_rd_f16(blk + 208u);
        char sc_val = reinterpret_cast<device const char*>(blk + 192u)[half128 * 8u + q_part * 2u + half_k];
        float dl = d * float(sc_val);
        device const uchar* qlp = blk + half128 * 64u + ((q_part & 1u) != 0u ? 32u : 0u) + inner;
        device const uchar* qhp = blk + 128u + half128 * 32u + inner;
        uint qh_shift = q_part * 2u;
        bool use_hi_nib = (q_part >= 2u);
        for (uint j = 0u; j < 16u; ++j) {
            uchar qlv = qlp[j];
            uchar qhv = qhp[j];
            uint lo4 = use_hi_nib ? uint(qlv >> 4u) : uint(qlv & 0xFu);
            uint hi2 = (uint(qhv) >> qh_shift) & 3u;
            int q = int(lo4 | (hi2 << 4u)) - 32;
            sB[(kc + j) * 64u + nr] = half(dl * float(q));
        }
    }
};

struct GgufQ8_0Decoder {
    static constant constexpr uint kBlockElems = 32u;
    static constant constexpr uint kBlockBytes = 34u;

    static inline float dot_block_simd(
        device const uchar* blk_ptr,
        device const float* x_blk,
        uint lane)
    {
        float d = gguf_rd_f16(blk_ptr);
        char q = reinterpret_cast<device const char*>(blk_ptr + 2u)[lane];
        return d * float(q) * x_blk[lane];
    }

    static inline void unpack16_to_sB(
        device const uchar* wrow,
        uint k_off,
        threadgroup half* sB,
        uint kc,
        uint nr)
    {
        uint b = k_off >> 5u;
        uint inner = k_off & 31u;
        device const uchar* blk = wrow + ulong(b) * ulong(kBlockBytes);
        float d = gguf_rd_f16(blk);
        device const char* qp = reinterpret_cast<device const char*>(blk + 2u) + inner;
        for (uint j = 0u; j < 16u; ++j) {
            sB[(kc + j) * 64u + nr] = half(d * float(qp[j]));
        }
    }
};

struct GgufQ4_0Decoder {
    static constant constexpr uint kBlockElems = 32u;
    static constant constexpr uint kBlockBytes = 18u;

    static inline float dot_block_simd(
        device const uchar* blk_ptr,
        device const float* x_blk,
        uint lane)
    {
        float d = gguf_rd_f16(blk_ptr);
        uchar qb = blk_ptr[2u + (lane & 15u)];
        int q = int((lane < 16u) ? (qb & 0xFu) : (qb >> 4u)) - 8;
        return d * float(q) * x_blk[lane];
    }

    static inline void unpack16_to_sB(
        device const uchar* wrow,
        uint k_off,
        threadgroup half* sB,
        uint kc,
        uint nr)
    {
        uint b = k_off >> 5u;
        uint is_hi = (k_off >> 4u) & 1u;
        device const uchar* blk = wrow + ulong(b) * ulong(kBlockBytes);
        float d = gguf_rd_f16(blk);
        device const uchar* qp = blk + 2u;
        for (uint j = 0u; j < 16u; ++j) {
            uchar qb = qp[j];
            int q = int(is_hi != 0u ? (qb >> 4u) : (qb & 0xFu)) - 8;
            sB[(kc + j) * 64u + nr] = half(d * float(q));
        }
    }
};

kernel void gguf_q4_k_gemv_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    QuantLinearBlockRow<GgufQ4KDecoder>::gemv_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, sg_id, lane);
}

kernel void gguf_q4_k_gemv_splitk4_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_part[4];
    QuantLinearBlockRow<GgufQ4KDecoder>::gemv_splitk4_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, sg_id, lane, s_part);
}

kernel void gguf_q4_k_gemm_mpp_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    QuantLinearBlockRow<GgufQ4KDecoder>::gemm_mpp_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, tid, sg_id, sA, sB, sC);
}

kernel void gguf_q6_k_gemv_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    QuantLinearBlockRow<GgufQ6KDecoder>::gemv_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, sg_id, lane);
}

kernel void gguf_q6_k_gemv_splitk4_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_part[4];
    QuantLinearBlockRow<GgufQ6KDecoder>::gemv_splitk4_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, sg_id, lane, s_part);
}

kernel void gguf_q6_k_gemm_mpp_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    QuantLinearBlockRow<GgufQ6KDecoder>::gemm_mpp_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, tid, sg_id, sA, sB, sC);
}

kernel void gguf_q8_0_gemv_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    QuantLinearBlockRow<GgufQ8_0Decoder>::gemv_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, sg_id, lane);
}

kernel void gguf_q8_0_gemv_splitk4_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_part[4];
    QuantLinearBlockRow<GgufQ8_0Decoder>::gemv_splitk4_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, sg_id, lane, s_part);
}

kernel void gguf_q8_0_gemm_mpp_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    QuantLinearBlockRow<GgufQ8_0Decoder>::gemm_mpp_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, tid, sg_id, sA, sB, sC);
}

kernel void gguf_q4_0_gemv_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    QuantLinearBlockRow<GgufQ4_0Decoder>::gemv_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, sg_id, lane);
}

kernel void gguf_q4_0_gemv_splitk4_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float s_part[4];
    QuantLinearBlockRow<GgufQ4_0Decoder>::gemv_splitk4_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, sg_id, lane, s_part);
}

kernel void gguf_q4_0_gemm_mpp_f32(
    device const float* x [[buffer(0)]],
    device const uchar* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant GgufQuantParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    QuantLinearBlockRow<GgufQ4_0Decoder>::gemm_mpp_f32(x, weights, bias, y, p.M, p.N, p.K, p.has_bias, tg_pos, tid, sg_id, sA, sB, sC);
}
