#include <metal_stdlib>
#include "quant_skeleton.metal"
using namespace metal;

constant uint kBitsX2 [[function_constant(0)]];

inline ushort exl3_mul1_sum_swar(uint state) {
    uint x = state * 0x83DCD12Du;
    uint s = (x & 0x00ff00ffu) + ((x >> 8u) & 0x00ff00ffu);
    return ushort(s + (s >> 16u)) + ushort(0x6400u);
}

inline half exl3_decode_mul1_half(uint state) {
    half h_sum = as_type<half>(exl3_mul1_sum_swar(state));
    half k_inv = as_type<half>(ushort(0x1eee));
    half k_bias = as_type<half>(ushort(0xc931));
    return fma(h_sum, k_inv, k_bias);
}

inline half4 exl3_decode_mul1_half4(uint s0, uint s1, uint s2, uint s3) {
    ushort4 sums = ushort4(
        exl3_mul1_sum_swar(s0),
        exl3_mul1_sum_swar(s1),
        exl3_mul1_sum_swar(s2),
        exl3_mul1_sum_swar(s3));
    return fma(
        as_type<half4>(sums),
        half4(as_type<half>(ushort(0x1eee))),
        half4(as_type<half>(ushort(0xc931))));
}

template <uint Off, uint Bucket = (Off == 0u ? 0u : (Off <= 16u ? 1u : (Off < 32u ? 2u : (Off == 32u ? 3u : (Off <= 48u ? 4u : (Off < 64u ? 5u : 6u))))))>
struct Exl3ExtBit;

template <uint Off> struct Exl3ExtBit<Off, 0u> { static inline uint run(uint u0, uint, uint) { return u0 >> 16u; } };
template <uint Off> struct Exl3ExtBit<Off, 1u> { static inline uint run(uint u0, uint, uint) { return (u0 >> (16u - Off)) & 0xffffu; } };
template <uint Off> struct Exl3ExtBit<Off, 2u> { static inline uint run(uint u0, uint u1, uint) { return ((u0 << (Off - 16u)) | (u1 >> (48u - Off))) & 0xffffu; } };
template <uint Off> struct Exl3ExtBit<Off, 3u> { static inline uint run(uint, uint u1, uint) { return u1 >> 16u; } };
template <uint Off> struct Exl3ExtBit<Off, 4u> { static inline uint run(uint, uint u1, uint) { return (u1 >> (48u - Off)) & 0xffffu; } };
template <uint Off> struct Exl3ExtBit<Off, 5u> { static inline uint run(uint, uint u1, uint u2) { return ((u1 << (Off - 48u)) | (u2 >> (80u - Off))) & 0xffffu; } };
template <uint Off> struct Exl3ExtBit<Off, 6u> { static inline uint run(uint, uint, uint u2) { return (u2 >> (80u - Off)) & 0xffffu; } };

template <uint Off>
inline uint exl3_ext_bit_ct(uint u0, uint u1, uint u2) {
    return Exl3ExtBit<Off>::run(u0, u1, u2);
}

template <uint BitsX2>
struct Exl3TileDecoder {
    static constant constexpr uint kBitsX2Val = BitsX2;
    static constant constexpr uint kTileWords = BitsX2 * 4u;
    static constant constexpr bool kPrefetch = (BitsX2 <= 8u);
    static constant constexpr bool kAlignNeverZero = (BitsX2 != 9u);
    static constant constexpr bool kAlignConstant = (BitsX2 == 8u || BitsX2 == 16u);
    static constant constexpr uint kConstAlign = (BitsX2 == 8u) ? 20u : 24u;
    static constant constexpr uint kConstInv = 32u - kConstAlign;
    static constant constexpr uint kBaseOff = (257u * BitsX2) >> 1u;
    static constant constexpr uint kO1 = ((258u * BitsX2) >> 1u) - kBaseOff;
    static constant constexpr uint kO2 = ((259u * BitsX2) >> 1u) - kBaseOff;
    static constant constexpr uint kO3 = ((260u * BitsX2) >> 1u) - kBaseOff;
    static constant constexpr uint kO4 = ((261u * BitsX2) >> 1u) - kBaseOff;
    static constant constexpr uint kO5 = ((262u * BitsX2) >> 1u) - kBaseOff;
    static constant constexpr uint kO6 = ((263u * BitsX2) >> 1u) - kBaseOff;
    static constant constexpr uint kO7 = ((264u * BitsX2) >> 1u) - kBaseOff;

    struct Regs {
        uint w0;
        uint w1;
    };

    struct LaneCtx {
        ushort align;
        ushort inv;
        ushort w0i;
        ushort w1i;
        ushort w2i;
        ushort w3i;
    };

    static inline LaneCtx make_ctx(uint lane) {
        LaneCtx c;
        uint b0 = (((lane * 8u + 257u) * BitsX2) >> 1u) - 16u;
        uint i0 = b0 >> 5u;
        uint al = b0 & 31u;
        c.align = ushort(al);
        c.inv = ushort((32u - al) & 31u);
        c.w0i = ushort(i0 % kTileWords);
        c.w1i = ushort((i0 + 1u) % kTileWords);
        c.w2i = ushort((i0 + 2u) % kTileWords);
        c.w3i = ushort((i0 + 3u) % kTileWords);
        return c;
    }

    static inline void load_regs(device const uint* tptr, uint lane, thread Regs& r) {
        if (BitsX2 < 8u) {
            r.w0 = (lane < kTileWords) ? tptr[lane] : 0u;
            r.w1 = 0u;
        } else if (BitsX2 == 8u) {
            r.w0 = tptr[lane];
            r.w1 = 0u;
        } else if (BitsX2 < 16u) {
            r.w0 = tptr[lane];
            r.w1 = (lane + 32u < kTileWords) ? tptr[lane + 32u] : 0u;
        } else {
            r.w0 = tptr[lane];
            r.w1 = tptr[lane + 32u];
        }
    }

    static inline void decode_pair_half4(
        thread const Regs& r,
        thread const LaneCtx& c,
        thread half4& w_lo,
        thread half4& w_hi)
    {
        uint a0, a1, a2, a3;
        if (BitsX2 <= 8u) {
            a0 = simd_shuffle(r.w0, c.w0i);
            a1 = simd_shuffle(r.w0, c.w1i);
            a2 = simd_shuffle(r.w0, c.w2i);
            a3 = 0u;
        } else {
            uint lo0 = simd_shuffle(r.w0, ushort(c.w0i & 31u));
            uint hi0 = simd_shuffle(r.w1, ushort(c.w0i & 31u));
            uint lo1 = simd_shuffle(r.w0, ushort(c.w1i & 31u));
            uint hi1 = simd_shuffle(r.w1, ushort(c.w1i & 31u));
            uint lo2 = simd_shuffle(r.w0, ushort(c.w2i & 31u));
            uint hi2 = simd_shuffle(r.w1, ushort(c.w2i & 31u));
            uint lo3 = simd_shuffle(r.w0, ushort(c.w3i & 31u));
            uint hi3 = simd_shuffle(r.w1, ushort(c.w3i & 31u));
            a0 = (c.w0i < 32u) ? lo0 : hi0;
            a1 = (c.w1i < 32u) ? lo1 : hi1;
            a2 = (c.w2i < 32u) ? lo2 : hi2;
            a3 = (c.w3i < 32u) ? lo3 : hi3;
        }

        uint u0, u1, u2;
        if (kAlignConstant) {
            u0 = (a0 << kConstAlign) | (a1 >> kConstInv);
            u1 = (a1 << kConstAlign) | (a2 >> kConstInv);
            u2 = (BitsX2 <= 8u) ? 0u : ((a2 << kConstAlign) | (a3 >> kConstInv));
        } else if (kAlignNeverZero) {
            u0 = (a0 << c.align) | (a1 >> c.inv);
            u1 = (a1 << c.align) | (a2 >> c.inv);
            u2 = (BitsX2 <= 8u) ? 0u : ((a2 << c.align) | (a3 >> c.inv));
        } else {
            u0 = (c.align == 0u) ? a0 : ((a0 << c.align) | (a1 >> c.inv));
            u1 = (c.align == 0u) ? a1 : ((a1 << c.align) | (a2 >> c.inv));
            u2 = (BitsX2 <= 8u) ? 0u : ((c.align == 0u) ? a2 : ((a2 << c.align) | (a3 >> c.inv)));
        }

        w_lo = exl3_decode_mul1_half4(
            u0 >> 16u,
            exl3_ext_bit_ct<kO1>(u0, u1, u2),
            exl3_ext_bit_ct<kO2>(u0, u1, u2),
            exl3_ext_bit_ct<kO3>(u0, u1, u2));
        w_hi = exl3_decode_mul1_half4(
            exl3_ext_bit_ct<kO4>(u0, u1, u2),
            exl3_ext_bit_ct<kO5>(u0, u1, u2),
            exl3_ext_bit_ct<kO6>(u0, u1, u2),
            exl3_ext_bit_ct<kO7>(u0, u1, u2));
    }
};

#define EXL3_DISPATCH_BX2(BX2, FN) \
    do { \
        if ((BX2) == 2u) { FN(2u); } \
        else if ((BX2) == 3u) { FN(3u); } \
        else if ((BX2) == 4u) { FN(4u); } \
        else if ((BX2) == 5u) { FN(5u); } \
        else if ((BX2) == 6u) { FN(6u); } \
        else if ((BX2) == 7u) { FN(7u); } \
        else if ((BX2) == 8u) { FN(8u); } \
        else if ((BX2) == 9u) { FN(9u); } \
        else if ((BX2) == 10u) { FN(10u); } \
        else if ((BX2) == 11u) { FN(11u); } \
        else if ((BX2) == 12u) { FN(12u); } \
        else if ((BX2) == 13u) { FN(13u); } \
        else if ((BX2) == 14u) { FN(14u); } \
        else if ((BX2) == 15u) { FN(15u); } \
        else { FN(16u); } \
    } while (false)

struct Exl3TileRegs {
    uint w0;
    uint w1;

    inline void load(device const uint* ptr, uint lane, uint nwords) {
        w0 = (lane < nwords) ? ptr[lane] : 0u;
        w1 = (lane + 32u < nwords) ? ptr[lane + 32u] : 0u;
    }

    inline uint get(uint idx, uint nwords) const {
        uint m = idx % nwords;
        uint lo = simd_shuffle(w0, ushort(m & 31u));
        uint hi = simd_shuffle(w1, ushort(m & 31u));
        return (m < 32u) ? lo : hi;
    }
};

inline uint exl3_extract_state(thread const Exl3TileRegs& tr, uint t_off, uint bits_x2, uint nwords) {
    uint b1 = ((t_off + 257u) * bits_x2) >> 1u;
    uint b0 = b1 - 16u;
    uint i0 = b0 >> 5u;
    uint i1 = (b1 - 1u) >> 5u;
    uint s0 = ((i1 + 1u) << 5u) - b1;
    uint a = tr.get(i0, nwords);
    uint b = tr.get(i1, nwords);
    ulong merged = (ulong(a) << 32ul) | ulong(b);
    return uint((merged >> ulong(s0)) & 0xfffful);
}

struct Exl3UnpackParams {
    uint n_tiles;
};

kernel void exl3_unpack_tile_kernel(
    device const uint* trellis [[buffer(0)]],
    device half* out           [[buffer(1)]],
    constant Exl3UnpackParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    if (tgid >= p.n_tiles) return;
    uint nwords = kBitsX2 * 4u;
    Exl3TileRegs tr;
    tr.load(trellis + ulong(tgid) * ulong(nwords), lane, nwords);

    uint r0 = (lane & 3u) * 2u;
    uint c0 = lane >> 2u;
    uint rows[8] = {r0, r0 + 1u, r0 + 8u, r0 + 9u, r0, r0 + 1u, r0 + 8u, r0 + 9u};
    uint cols[8] = {c0, c0, c0, c0, c0 + 8u, c0 + 8u, c0 + 8u, c0 + 8u};
    device half* dst = out + ulong(tgid) * 256ul;
    for (uint j = 0u; j < 8u; ++j) {
        uint state = exl3_extract_state(tr, lane * 8u + j, kBitsX2, nwords);
        dst[rows[j] * 16u + cols[j]] = exl3_decode_mul1_half(state);
    }
}

struct Exl3HadamardParams {
    uint M;
    uint K;
};

kernel void exl3_hadamard128_pre_f32_to_f16(
    device const float* x       [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device half* xh             [[buffer(2)]],
    constant Exl3HadamardParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint k0 = blk * 128u + lane * 4u;
    if (m >= p.M || k0 >= p.K) return;
    ulong off = ulong(m) * ulong(p.K) + ulong(k0);
    float4 xv = *reinterpret_cast<device const float4*>(x + off);
    half4 sv = *reinterpret_cast<device const half4*>(suh + k0);
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_hadamard128_post_f32(
    device const float* yh      [[buffer(0)]],
    device const half* svh      [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant Exl3HadamardParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (m >= p.M || n0 >= p.K) return;
    ulong off = ulong(m) * ulong(p.K) + ulong(n0);
    float4 yv = *reinterpret_cast<device const float4*>(yh + off);
    float v0 = yv.x;
    float v1 = yv.y;
    float v2 = yv.z;
    float v3 = yv.w;
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
    *reinterpret_cast<device float4*>(y + off) = float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
}

struct Exl3GemvParams {
    uint M;
    uint N;
    uint K;
};

kernel void exl3_gemv_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant Exl3GemvParams& p  [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint m = tgid.y;
    if (m >= p.M || n_blk * 128u >= p.N) return;
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(m) * ulong(p.K);
    device float* y_row = y + ulong(m) * ulong(p.N);
    #define CALL_GEMV_F32(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32(xm, trellis, svh, y_row, p.N, p.K, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_GEMV_F32);
    #undef CALL_GEMV_F32
}

kernel void exl3_qs_gemv_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant Exl3GemvParams& p  [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint m = tgid.y;
    if (m >= p.M || n_blk * 128u >= p.N) return;
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(m) * ulong(p.K);
    device float* y_row = y + ulong(m) * ulong(p.N);
    #define CALL_QS_GEMV_F32(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32(xm, trellis, svh, y_row, p.N, p.K, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_QS_GEMV_F32);
    #undef CALL_QS_GEMV_F32
}

kernel void exl3_gemm_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device float* yh            [[buffer(2)]],
    constant Exl3GemvParams& p  [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    #define CALL_GEMM(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemm_mpp_f16(xh, trellis, yh, p.M, p.N, p.K, tgid, tid, sg_id, lane, sA, sB, sC)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_GEMM);
    #undef CALL_GEMM
}

kernel void exl3_qs_gemm_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device float* yh            [[buffer(2)]],
    constant Exl3GemvParams& p  [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    #define CALL_QS_GEMM(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemm_mpp_f16(xh, trellis, yh, p.M, p.N, p.K, tgid, tid, sg_id, lane, sA, sB, sC)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_QS_GEMM);
    #undef CALL_QS_GEMM
}

struct Exl3GroupedParams {
    uint M;
    uint groups;
    uint N;
    uint K;
    uint group_stride_words;
};

kernel void exl3_grouped_hadamard128_pre_f32_to_f16(
    device const float* x       [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device half* xh             [[buffer(2)]],
    constant Exl3GroupedParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint mg = tgid.y;
    uint total_mg = p.M * p.groups;
    uint k0 = blk * 128u + lane * 4u;
    if (mg >= total_mg || k0 >= p.K) return;
    uint g = mg % p.groups;
    ulong off = ulong(mg) * ulong(p.K) + ulong(k0);
    float4 xv = *reinterpret_cast<device const float4*>(x + off);
    half4 sv = *reinterpret_cast<device const half4*>(suh + ulong(g) * ulong(p.K) + ulong(k0));
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_grouped_gemv_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant Exl3GroupedParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint mg = tgid.y;
    uint total_mg = p.M * p.groups;
    if (mg >= total_mg || n_blk * 128u >= p.N) return;
    uint g = mg % p.groups;
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(mg) * ulong(p.K);
    device const uint* tbase = trellis + ulong(g) * ulong(p.group_stride_words);
    device const half* svh_g = svh + ulong(g) * ulong(p.N);
    device float* y_row = y + ulong(mg) * ulong(p.N);
    #define CALL_GRP_GEMV(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32(xm, tbase, svh_g, y_row, p.N, p.K, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_GRP_GEMV);
    #undef CALL_GRP_GEMV
}

struct Exl3MoeParams {
    uint T;
    uint top_k;
    uint N;
    uint K;
    uint e_start;
    uint e_count;
    uint stride_words;
    float clamp_val;
};

kernel void exl3_moe_hadamard128_pre_f32_to_f16(
    device const float* x       [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device const int* topk_ids  [[buffer(2)]],
    device half* xh             [[buffer(3)]],
    constant Exl3MoeParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint total_slots = p.T * p.top_k;
    uint k0 = blk * 128u + lane * 4u;
    if (slot >= total_slots || k0 >= p.K) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint t = slot / p.top_k;
    float4 xv = *reinterpret_cast<device const float4*>(x + ulong(t) * ulong(p.K) + ulong(k0));
    half4 sv = *reinterpret_cast<device const half4*>(suh + ulong(le) * ulong(p.K) + ulong(k0));
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + ulong(slot) * ulong(p.K) + ulong(k0)) =
        half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_moe_slot_hadamard128_pre_f32_to_f16(
    device const float* act     [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device const int* topk_ids  [[buffer(2)]],
    device half* xh             [[buffer(3)]],
    constant Exl3MoeParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint total_slots = p.T * p.top_k;
    uint k0 = blk * 128u + lane * 4u;
    if (slot >= total_slots || k0 >= p.K) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    ulong off = ulong(slot) * ulong(p.K) + ulong(k0);
    float4 xv = *reinterpret_cast<device const float4*>(act + off);
    half4 sv = *reinterpret_cast<device const half4*>(suh + ulong(le) * ulong(p.K) + ulong(k0));
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_moe_slot_hadamard128_pre_f32_to_f16_var(
    device const float* act        [[buffer(0)]],
    device const half* suh         [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device half* xh                [[buffer(3)]],
    constant Exl3MoeParams& p      [[buffer(4)]],
    device const uint* exp_inter   [[buffer(5)]],
    device const ulong* exp_ioff   [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint total_slots = p.T * p.top_k;
    uint k0 = blk * 128u + lane * 4u;
    if (slot >= total_slots || k0 >= p.K) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint K_e = exp_inter[le];
    if (k0 >= K_e) return;
    ulong off = ulong(slot) * ulong(p.K) + ulong(k0);
    float4 xv = *reinterpret_cast<device const float4*>(act + off);
    half4 sv = *reinterpret_cast<device const half4*>(suh + exp_ioff[le] + ulong(k0));
    float v0 = xv.x * float(sv.x);
    float v1 = xv.y * float(sv.y);
    float v2 = xv.z * float(sv.z);
    float v3 = xv.w * float(sv.w);
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_moe_gemv_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device const int* topk_ids  [[buffer(3)]],
    device float* y             [[buffer(4)]],
    constant Exl3MoeParams& p   [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    device const half* svh_e = svh + ulong(le) * ulong(p.N);
    device float* y_row = y + ulong(slot) * ulong(p.N);
    #define CALL_MOE_GEMV(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32(xm, tbase, svh_e, y_row, p.N, p.K, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_MOE_GEMV);
    #undef CALL_MOE_GEMV
}

kernel void exl3_moe_down_reduce_accum(
    device const float* slot_out [[buffer(0)]],
    device const int* topk_ids   [[buffer(1)]],
    device const float* topk_w   [[buffer(2)]],
    device float* out_hidden     [[buffer(3)]],
    constant Exl3MoeParams& p    [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.N || t >= p.T) return;
    float acc = out_hidden[ulong(t) * ulong(p.N) + ulong(d)];
    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = t * p.top_k + k;
        int eid = topk_ids[slot];
        if (eid >= int(p.e_start) && eid < int(p.e_start + p.e_count)) {
            acc = fma(topk_w[slot], slot_out[ulong(slot) * ulong(p.N) + ulong(d)], acc);
        }
    }
    out_hidden[ulong(t) * ulong(p.N) + ulong(d)] = acc;
}

struct Exl3LinearBf16Params {
    uint M;
    uint N;
    uint K;
    float clamp_scale;
};

struct Exl3HadamardPostBf16Params {
    uint M;
    uint K;
    float clamp_scale;
};

kernel void exl3_hadamard128_pre_bf16_to_f16(
    device const bfloat* x      [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device half* xh             [[buffer(2)]],
    constant Exl3HadamardParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint k0 = blk * 128u + lane * 4u;
    if (m >= p.M || k0 >= p.K) return;
    ulong off = ulong(m) * ulong(p.K) + ulong(k0);
    half4 sv = *reinterpret_cast<device const half4*>(suh + k0);
    float v0 = float(x[off + 0ul]) * float(sv.x);
    float v1 = float(x[off + 1ul]) * float(sv.y);
    float v2 = float(x[off + 2ul]) * float(sv.z);
    float v3 = float(x[off + 3ul]) * float(sv.w);
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + off) = half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_hadamard128_post_f32_to_bf16(
    device const float* yh      [[buffer(0)]],
    device const half* svh      [[buffer(1)]],
    device bfloat* y            [[buffer(2)]],
    constant Exl3HadamardPostBf16Params& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (m >= p.M || n0 >= p.K) return;
    ulong off = ulong(m) * ulong(p.K) + ulong(n0);
    float4 yv = *reinterpret_cast<device const float4*>(yh + off);
    float v0 = yv.x;
    float v1 = yv.y;
    float v2 = yv.z;
    float v3 = yv.w;
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
    float o0 = v0 * float(sv.x);
    float o1 = v1 * float(sv.y);
    float o2 = v2 * float(sv.z);
    float o3 = v3 * float(sv.w);
    if (p.clamp_scale > 0.0f) {
        o0 = qs_clamped_relu2(o0, p.clamp_scale);
        o1 = qs_clamped_relu2(o1, p.clamp_scale);
        o2 = qs_clamped_relu2(o2, p.clamp_scale);
        o3 = qs_clamped_relu2(o3, p.clamp_scale);
    }
    y[off + 0ul] = bfloat(o0);
    y[off + 1ul] = bfloat(o1);
    y[off + 2ul] = bfloat(o2);
    y[off + 3ul] = bfloat(o3);
}

kernel void exl3_gemv_from_xh_f16_to_bf16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device bfloat* y            [[buffer(3)]],
    constant Exl3LinearBf16Params& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint m = tgid.y;
    if (m >= p.M || n_blk * 128u >= p.N) return;
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(m) * ulong(p.K);
    device bfloat* y_row = y + ulong(m) * ulong(p.N);
    #define CALL_GEMV_BF16(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_bf16(xm, trellis, svh, y_row, p.N, p.K, p.clamp_scale, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_GEMV_BF16);
    #undef CALL_GEMV_BF16
}

kernel void exl3_moe_hadamard128_pre_bf16_to_f16(
    device const bfloat* x      [[buffer(0)]],
    device const half* suh      [[buffer(1)]],
    device const int* topk_ids  [[buffer(2)]],
    device half* xh             [[buffer(3)]],
    constant Exl3MoeParams& p   [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint slot = tgid.y;
    uint total_slots = p.T * p.top_k;
    uint k0 = blk * 128u + lane * 4u;
    if (slot >= total_slots || k0 >= p.K) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint t = slot / p.top_k;
    ulong xoff = ulong(t) * ulong(p.K) + ulong(k0);
    half4 sv = *reinterpret_cast<device const half4*>(suh + ulong(le) * ulong(p.K) + ulong(k0));
    float v0 = float(x[xoff + 0ul]) * float(sv.x);
    float v1 = float(x[xoff + 1ul]) * float(sv.y);
    float v2 = float(x[xoff + 2ul]) * float(sv.z);
    float v3 = float(x[xoff + 3ul]) * float(sv.w);
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(xh + ulong(slot) * ulong(p.K) + ulong(k0)) =
        half4(half(v0), half(v1), half(v2), half(v3));
}

kernel void exl3_moe_gemv_from_xh_f16_clamped_relu2(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device const int* topk_ids  [[buffer(3)]],
    device float* y             [[buffer(4)]],
    constant Exl3MoeParams& p   [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    device const half* svh_e = svh + ulong(le) * ulong(p.N);
    device float* y_row = y + ulong(slot) * ulong(p.N);
    #define CALL_MOE_RELU2(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32_relu2(xm, tbase, svh_e, y_row, p.N, p.K, p.clamp_val, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_MOE_RELU2);
    #undef CALL_MOE_RELU2
}

kernel void exl3_moe_gemv_from_xh_f16_mixed(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const int* topk_ids     [[buffer(3)]],
    device float* y                [[buffer(4)]],
    constant Exl3MoeParams& p      [[buffer(5)]],
    device const uchar* exp_bx2    [[buffer(6)]],
    device const ulong* exp_off    [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint bx2 = uint(exp_bx2[le]);
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    device const half* svh_e = svh + ulong(le) * ulong(p.N);
    device float* y_row = y + ulong(slot) * ulong(p.N);
    #define CALL_MOE_MIX(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32(xm, tbase, svh_e, y_row, p.N, p.K, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(bx2, CALL_MOE_MIX);
    #undef CALL_MOE_MIX
}

kernel void exl3_moe_gemv_from_xh_f16_clamped_relu2_mixed(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const int* topk_ids     [[buffer(3)]],
    device float* y                [[buffer(4)]],
    constant Exl3MoeParams& p      [[buffer(5)]],
    device const uchar* exp_bx2    [[buffer(6)]],
    device const ulong* exp_off    [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint bx2 = uint(exp_bx2[le]);
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    device const half* svh_e = svh + ulong(le) * ulong(p.N);
    device float* y_row = y + ulong(slot) * ulong(p.N);
    #define CALL_MOE_RELU2_MIX(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32_relu2(xm, tbase, svh_e, y_row, p.N, p.K, p.clamp_val, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(bx2, CALL_MOE_RELU2_MIX);
    #undef CALL_MOE_RELU2_MIX
}

kernel void exl3_moe_gemv_from_xh_f16_var(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const int* topk_ids     [[buffer(3)]],
    device float* y                [[buffer(4)]],
    constant Exl3MoeParams& p      [[buffer(5)]],
    device const uchar* exp_bx2    [[buffer(6)]],
    device const ulong* exp_off    [[buffer(7)]],
    device const uint* exp_inter   [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint bx2 = uint(exp_bx2[le]);
    uint K_e = exp_inter[le];
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    device const half* svh_e = svh + ulong(le) * ulong(p.N);
    device float* y_row = y + ulong(slot) * ulong(p.N);
    #define CALL_MOE_VAR(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32(xm, tbase, svh_e, y_row, p.N, K_e, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(bx2, CALL_MOE_VAR);
    #undef CALL_MOE_VAR
}

kernel void exl3_moe_gemv_from_xh_f16_clamped_relu2_var(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const int* topk_ids     [[buffer(3)]],
    device float* y                [[buffer(4)]],
    constant Exl3MoeParams& p      [[buffer(5)]],
    device const uchar* exp_bx2    [[buffer(6)]],
    device const ulong* exp_off    [[buffer(7)]],
    device const uint* exp_inter   [[buffer(8)]],
    device const ulong* exp_ioff   [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint N_e = exp_inter[le];
    if (n_blk * 128u >= N_e) return;
    uint bx2 = uint(exp_bx2[le]);
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    device const half* svh_e = svh + exp_ioff[le];
    device float* y_row = y + ulong(slot) * ulong(p.N);
    #define CALL_MOE_RELU2_VAR(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_to_f32_relu2(xm, tbase, svh_e, y_row, N_e, p.K, p.clamp_val, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(bx2, CALL_MOE_RELU2_VAR);
    #undef CALL_MOE_RELU2_VAR
}

kernel void exl3_moe_down_reduce_to_bf16(
    device const float* slot_out [[buffer(0)]],
    device const int* topk_ids   [[buffer(1)]],
    device const float* topk_w   [[buffer(2)]],
    device bfloat* out_hidden    [[buffer(3)]],
    constant Exl3MoeParams& p    [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.N || t >= p.T) return;
    float acc = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = t * p.top_k + k;
        int eid = topk_ids[slot];
        if (eid >= int(p.e_start) && eid < int(p.e_start + p.e_count)) {
            acc = fma(topk_w[slot], slot_out[ulong(slot) * ulong(p.N) + ulong(d)], acc);
        }
    }
    out_hidden[ulong(t) * ulong(p.N) + ulong(d)] = bfloat(acc);
}

struct Exl3SplitKParams {
    uint M;
    uint N;
    uint K;
    uint split_k;
    float clamp_scale;
};

kernel void exl3_gemv_splitk_m1_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device float* yh_partial    [[buffer(2)]],
    constant Exl3SplitKParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    uint sk = tgid.z;
    if (tn >= tiles_n || sk >= p.split_k) return;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);
    device float* dst_row = yh_partial + ulong(sk) * ulong(p.N);
    #define CALL_SK_M1(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_splitk_m1_f16(xh, trellis, dst_row, tiles_n, tn, tk_start, tk_end, lane)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_SK_M1);
    #undef CALL_SK_M1
}

kernel void exl3_qs_gemv_splitk_m1_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device float* yh_partial    [[buffer(2)]],
    constant Exl3SplitKParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    uint sk = tgid.z;
    if (tn >= tiles_n || sk >= p.split_k) return;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);
    device float* dst_row = yh_partial + ulong(sk) * ulong(p.N);
    #define CALL_QS_SK_M1(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_splitk_m1_f16(xh, trellis, dst_row, tiles_n, tn, tk_start, tk_end, lane)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_QS_SK_M1);
    #undef CALL_QS_SK_M1
}

kernel void exl3_gemv_splitk_from_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device float* yh_partial    [[buffer(2)]],
    constant Exl3SplitKParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint tiles_k = p.K >> 4u;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    uint sk = tgid.z;
    if (tn >= tiles_n || sk >= p.split_k) return;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);
    #define CALL_SK_MULTI(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_splitk_multi_f16(xh, trellis, yh_partial, p.M, p.N, p.K, tn, sk, tk_start, tk_end, lane)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_SK_MULTI);
    #undef CALL_SK_MULTI
}

kernel void exl3_hadamard128_post_splitk_f32(
    device const float* yh_partial [[buffer(0)]],
    device const half* svh         [[buffer(1)]],
    device float* y                [[buffer(2)]],
    constant Exl3SplitKParams& p   [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (m >= p.M || blk * 128u >= p.N) return;
    float4 acc = float4(0.0f);
    ulong stride = ulong(p.M) * ulong(p.N);
    ulong base = ulong(m) * ulong(p.N) + ulong(n0);
    if (n0 < p.N) {
        for (uint sk = 0u; sk < p.split_k; ++sk) {
            acc += *reinterpret_cast<device const float4*>(yh_partial + ulong(sk) * stride + base);
        }
    }
    float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    if (n0 < p.N) {
        half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
        *reinterpret_cast<device float4*>(y + base) =
            float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
    }
}

kernel void exl3_hadamard128_post_splitk_f32_to_bf16(
    device const float* yh_partial [[buffer(0)]],
    device const half* svh         [[buffer(1)]],
    device bfloat* y               [[buffer(2)]],
    constant Exl3SplitKParams& p   [[buffer(3)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint m = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (m >= p.M || blk * 128u >= p.N) return;
    float4 acc = float4(0.0f);
    ulong stride = ulong(p.M) * ulong(p.N);
    ulong base = ulong(m) * ulong(p.N) + ulong(n0);
    if (n0 < p.N) {
        for (uint sk = 0u; sk < p.split_k; ++sk) {
            acc += *reinterpret_cast<device const float4*>(yh_partial + ulong(sk) * stride + base);
        }
    }
    float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    if (n0 < p.N) {
        half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
        float o0 = v0 * float(sv.x);
        float o1 = v1 * float(sv.y);
        float o2 = v2 * float(sv.z);
        float o3 = v3 * float(sv.w);
        if (p.clamp_scale > 0.0f) {
            o0 = qs_clamped_relu2(o0, p.clamp_scale);
            o1 = qs_clamped_relu2(o1, p.clamp_scale);
            o2 = qs_clamped_relu2(o2, p.clamp_scale);
            o3 = qs_clamped_relu2(o3, p.clamp_scale);
        }
        y[base + 0ul] = bfloat(o0);
        y[base + 1ul] = bfloat(o1);
        y[base + 2ul] = bfloat(o2);
        y[base + 3ul] = bfloat(o3);
    }
}

struct Exl3MoeSplitKParams {
    uint T;
    uint top_k;
    uint N;
    uint K;
    uint e_start;
    uint e_count;
    uint stride_words;
    uint split_k;
    float clamp_val;
};

kernel void exl3_moe_gemv_splitk_from_xh_f16(
    device const half* xh          [[buffer(0)]],
    device const uint* trellis     [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device float* yh_partial       [[buffer(3)]],
    constant Exl3MoeSplitKParams& p [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint total_slots = p.T * p.top_k;
    uint slot = tgid.y;
    uint sk = tgid.z;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    if (slot >= total_slots || sk >= p.split_k || tn >= tiles_n) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint tiles_k = p.K >> 4u;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    device float* dst_row = yh_partial + (ulong(sk) * ulong(total_slots) + ulong(slot)) * ulong(p.N);
    #define CALL_MOE_SK(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_splitk_m1_f16(xm, tbase, dst_row, tiles_n, tn, tk_start, tk_end, lane)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_MOE_SK);
    #undef CALL_MOE_SK
}

kernel void exl3_moe_gemv_splitk_from_xh_f16_mixed(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device float* yh_partial       [[buffer(3)]],
    constant Exl3MoeSplitKParams& p [[buffer(4)]],
    device const uchar* exp_bx2    [[buffer(5)]],
    device const ulong* exp_off    [[buffer(6)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint total_slots = p.T * p.top_k;
    uint slot = tgid.y;
    uint sk = tgid.z;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    if (slot >= total_slots || sk >= p.split_k || tn >= tiles_n) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint bx2 = uint(exp_bx2[le]);
    uint tiles_k = p.K >> 4u;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    device float* dst_row = yh_partial + (ulong(sk) * ulong(total_slots) + ulong(slot)) * ulong(p.N);
    #define CALL_MOE_SK_MIX(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_splitk_m1_f16(xm, tbase, dst_row, tiles_n, tn, tk_start, tk_end, lane)
    EXL3_DISPATCH_BX2(bx2, CALL_MOE_SK_MIX);
    #undef CALL_MOE_SK_MIX
}

kernel void exl3_moe_gemv_splitk_from_xh_f16_var(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device float* yh_partial       [[buffer(3)]],
    constant Exl3MoeSplitKParams& p [[buffer(4)]],
    device const uchar* exp_bx2    [[buffer(5)]],
    device const ulong* exp_off    [[buffer(6)]],
    device const uint* exp_inter   [[buffer(7)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint total_slots = p.T * p.top_k;
    uint slot = tgid.y;
    uint sk = tgid.z;
    uint tiles_n = p.N >> 4u;
    uint tn = tgid.x * 4u + sg_id;
    if (slot >= total_slots || sk >= p.split_k || tn >= tiles_n) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;

    uint bx2 = uint(exp_bx2[le]);
    uint K_e = exp_inter[le];
    uint tiles_k = K_e >> 4u;
    uint tk_per = (tiles_k + p.split_k - 1u) / p.split_k;
    uint tk_start = sk * tk_per;
    uint tk_end = min(tiles_k, tk_start + tk_per);

    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    device float* dst_row = yh_partial + (ulong(sk) * ulong(total_slots) + ulong(slot)) * ulong(p.N);
    #define CALL_MOE_SK_VAR(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_splitk_m1_f16(xm, tbase, dst_row, tiles_n, tn, tk_start, tk_end, lane)
    EXL3_DISPATCH_BX2(bx2, CALL_MOE_SK_VAR);
    #undef CALL_MOE_SK_VAR
}

kernel void exl3_moe_w2_post_splitk_reduce_bf16(
    device const float* yh_partial [[buffer(0)]],
    device const half* svh         [[buffer(1)]],
    device const int* topk_ids     [[buffer(2)]],
    device const float* topk_w     [[buffer(3)]],
    device bfloat* out_hidden      [[buffer(4)]],
    constant Exl3MoeSplitKParams& p [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint t = tgid.y;
    uint n0 = blk * 128u + lane * 4u;
    if (t >= p.T || n0 >= p.N) return;

    uint total_slots = p.T * p.top_k;
    ulong sk_stride = ulong(total_slots) * ulong(p.N);
    float4 out_acc = float4(0.0f);

    for (uint k = 0u; k < p.top_k; ++k) {
        uint slot = t * p.top_k + k;
        int eid = topk_ids[slot];
        if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) continue;
        uint le = uint(eid) - p.e_start;
        ulong base = ulong(slot) * ulong(p.N) + ulong(n0);
        float4 acc = float4(0.0f);
        for (uint sk = 0u; sk < p.split_k; ++sk) {
            acc += *reinterpret_cast<device const float4*>(yh_partial + ulong(sk) * sk_stride + base);
        }
        float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
        qs_fwht128_f4(v0, v1, v2, v3, lane);
        half4 sv = *reinterpret_cast<device const half4*>(svh + ulong(le) * ulong(p.N) + ulong(n0));
        float w = topk_w[slot];
        out_acc = fma(float4(w), float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w)), out_acc);
    }

    ulong out_off = ulong(t) * ulong(p.N) + ulong(n0);
    out_hidden[out_off + 0ul] = bfloat(out_acc.x);
    out_hidden[out_off + 1ul] = bfloat(out_acc.y);
    out_hidden[out_off + 2ul] = bfloat(out_acc.z);
    out_hidden[out_off + 3ul] = bfloat(out_acc.w);
}

struct Exl3MoeGroupedParams {
    uint T;
    uint top_k;
    uint E;
    uint N;
    uint K;
    uint stride_words;
    float clamp_val;
};

kernel void exl3_moe_w1_grouped_small(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    #define CALL_W1_GS(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, true, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(kBitsX2, CALL_W1_GS);
    #undef CALL_W1_GS
}

kernel void exl3_moe_w2_grouped_small(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    #define CALL_W2_GS(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, false, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(kBitsX2, CALL_W2_GS);
    #undef CALL_W2_GS
}

kernel void exl3_moe_w1_grouped_small_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W1_GS_MIX(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, true, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(bx2, CALL_W1_GS_MIX);
    #undef CALL_W1_GS_MIX
}

kernel void exl3_moe_w2_grouped_small_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W2_GS_MIX(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, false, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(bx2, CALL_W2_GS_MIX);
    #undef CALL_W2_GS_MIX
}

kernel void exl3_moe_w1_grouped(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    #define CALL_W1_G(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, true, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(kBitsX2, CALL_W1_G);
    #undef CALL_W1_G
}

kernel void exl3_moe_w2_grouped(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    #define CALL_W2_G(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, false, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(kBitsX2, CALL_W2_G);
    #undef CALL_W2_G
}

kernel void exl3_moe_w1_grouped_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W1_G_MIX(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, true, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(bx2, CALL_W1_G_MIX);
    #undef CALL_W1_G_MIX
}

kernel void exl3_moe_w2_grouped_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W2_G_MIX(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, false, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(bx2, CALL_W2_G_MIX);
    #undef CALL_W2_G_MIX
}

kernel void exl3_moe_w1_grouped_small_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    device const uint* exp_inter     [[buffer(11)]],
    device const ulong* exp_ioff     [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W1_GS_VAR(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, true, s_yh, tgid, sg_id, lane, exp_inter[eid], p.K, exp_ioff[eid])
    EXL3_DISPATCH_BX2(bx2, CALL_W1_GS_VAR);
    #undef CALL_W1_GS_VAR
}

kernel void exl3_moe_w2_grouped_small_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    device const uint* exp_inter     [[buffer(11)]],
    device const ulong* exp_ioff     [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W2_GS_VAR(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, false, s_yh, tgid, sg_id, lane, p.N, exp_inter[eid], ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(bx2, CALL_W2_GS_VAR);
    #undef CALL_W2_GS_VAR
}

kernel void exl3_moe_w1_grouped_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    device const uint* exp_inter     [[buffer(11)]],
    device const ulong* exp_ioff     [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W1_G_VAR(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, true, sA, sB, sC, tgid, tid, sg_id, lane, exp_inter[eid], p.K, exp_ioff[eid])
    EXL3_DISPATCH_BX2(bx2, CALL_W1_G_VAR);
    #undef CALL_W1_G_VAR
}

kernel void exl3_moe_w2_grouped_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device float* y                  [[buffer(7)]],
    constant Exl3MoeGroupedParams& p [[buffer(8)]],
    device const uchar* exp_bx2      [[buffer(9)]],
    device const ulong* exp_off      [[buffer(10)]],
    device const uint* exp_inter     [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W2_G_VAR(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y, p.N, p.K, p.clamp_val, eid, false, sA, sB, sC, tgid, tid, sg_id, lane, p.N, exp_inter[eid], ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(bx2, CALL_W2_G_VAR);
    #undef CALL_W2_G_VAR
}

kernel void exl3_moe_w1_fused_rot128_to_xh_f16(
    device const half* xh       [[buffer(0)]],
    device const uint* trellis  [[buffer(1)]],
    device const half* svh      [[buffer(2)]],
    device const half* w2_suh   [[buffer(3)]],
    device const int* topk_ids  [[buffer(4)]],
    device half* xh_out         [[buffer(5)]],
    constant Exl3MoeParams& p   [[buffer(6)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = trellis + ulong(le) * ulong(p.stride_words);
    device const half* svh_e = svh + ulong(le) * ulong(p.N);
    device const half* suh_e = w2_suh + ulong(le) * ulong(p.N);
    device half* xh_row = xh_out + ulong(slot) * ulong(p.N);
    #define CALL_MOE_W1_FUSED(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_relu2_to_xh_f16(xm, tbase, svh_e, suh_e, xh_row, p.N, p.K, p.clamp_val, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(kBitsX2, CALL_MOE_W1_FUSED);
    #undef CALL_MOE_W1_FUSED
}

kernel void exl3_moe_w1_fused_rot128_to_xh_f16_mixed(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const half* w2_suh      [[buffer(3)]],
    device const int* topk_ids     [[buffer(4)]],
    device half* xh_out            [[buffer(5)]],
    constant Exl3MoeParams& p      [[buffer(6)]],
    device const uchar* exp_bx2    [[buffer(7)]],
    device const ulong* exp_off    [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint bx2 = uint(exp_bx2[le]);
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    device const half* svh_e = svh + ulong(le) * ulong(p.N);
    device const half* suh_e = w2_suh + ulong(le) * ulong(p.N);
    device half* xh_row = xh_out + ulong(slot) * ulong(p.N);
    #define CALL_MOE_W1_FUSED_MIX(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_relu2_to_xh_f16(xm, tbase, svh_e, suh_e, xh_row, p.N, p.K, p.clamp_val, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(bx2, CALL_MOE_W1_FUSED_MIX);
    #undef CALL_MOE_W1_FUSED_MIX
}

kernel void exl3_moe_w1_fused_rot128_to_xh_f16_var(
    device const half* xh          [[buffer(0)]],
    device const uchar* trellis_b  [[buffer(1)]],
    device const half* svh         [[buffer(2)]],
    device const half* w2_suh      [[buffer(3)]],
    device const int* topk_ids     [[buffer(4)]],
    device half* xh_out            [[buffer(5)]],
    constant Exl3MoeParams& p      [[buffer(6)]],
    device const uchar* exp_bx2    [[buffer(7)]],
    device const ulong* exp_off    [[buffer(8)]],
    device const uint* exp_inter   [[buffer(9)]],
    device const ulong* exp_ioff   [[buffer(10)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint n_blk = tgid.x;
    uint slot = tgid.y;
    if (slot >= p.T * p.top_k || n_blk * 128u >= p.N) return;
    int eid = topk_ids[slot];
    if (eid < int(p.e_start) || eid >= int(p.e_start + p.e_count)) return;
    uint le = uint(eid) - p.e_start;
    uint N_e = exp_inter[le];
    if (n_blk * 128u >= N_e) return;
    uint bx2 = uint(exp_bx2[le]);
    threadgroup float s_yh[128];
    device const half* xm = xh + ulong(slot) * ulong(p.K);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[le]);
    device const half* svh_e = svh + exp_ioff[le];
    device const half* suh_e = w2_suh + exp_ioff[le];
    device half* xh_row = xh_out + ulong(slot) * ulong(p.N);
    #define CALL_MOE_W1_FUSED_VAR(B) QuantLinearTile16DualCol<Exl3TileDecoder<B>>::gemv_rot128_f16_relu2_to_xh_f16(xm, tbase, svh_e, suh_e, xh_row, N_e, p.K, p.clamp_val, n_blk, sg_id, lane, s_yh)
    EXL3_DISPATCH_BX2(bx2, CALL_MOE_W1_FUSED_VAR);
    #undef CALL_MOE_W1_FUSED_VAR
}

kernel void exl3_moe_w1_grouped_small_fused_xh(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device const half* w2_suh        [[buffer(7)]],
    device half* xh_out              [[buffer(8)]],
    constant Exl3MoeGroupedParams& p [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    #define CALL_W1_GS_FXH(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_w1_to_xh_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, w2_suh, xh_out, p.N, p.K, p.clamp_val, eid, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(kBitsX2, CALL_W1_GS_FXH);
    #undef CALL_W1_GS_FXH
}

kernel void exl3_moe_w1_grouped_small_fused_xh_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device const half* w2_suh        [[buffer(7)]],
    device half* xh_out              [[buffer(8)]],
    constant Exl3MoeGroupedParams& p [[buffer(9)]],
    device const uchar* exp_bx2      [[buffer(10)]],
    device const ulong* exp_off      [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W1_GS_FXH_MIX(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_w1_to_xh_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, w2_suh, xh_out, p.N, p.K, p.clamp_val, eid, s_yh, tgid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(bx2, CALL_W1_GS_FXH_MIX);
    #undef CALL_W1_GS_FXH_MIX
}

kernel void exl3_moe_w1_grouped_small_fused_xh_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device const half* w2_suh        [[buffer(7)]],
    device half* xh_out              [[buffer(8)]],
    constant Exl3MoeGroupedParams& p [[buffer(9)]],
    device const uchar* exp_bx2      [[buffer(10)]],
    device const ulong* exp_off      [[buffer(11)]],
    device const uint* exp_inter     [[buffer(12)]],
    device const ulong* exp_ioff     [[buffer(13)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_yh[4 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W1_GS_FXH_VAR(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_small_w1_to_xh_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, w2_suh, xh_out, p.N, p.K, p.clamp_val, eid, s_yh, tgid, sg_id, lane, exp_inter[eid], p.K, exp_ioff[eid])
    EXL3_DISPATCH_BX2(bx2, CALL_W1_GS_FXH_VAR);
    #undef CALL_W1_GS_FXH_VAR
}

kernel void exl3_moe_w1_grouped_fused_xh(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uint* trellis       [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device const half* w2_suh        [[buffer(7)]],
    device half* xh_out              [[buffer(8)]],
    constant Exl3MoeGroupedParams& p [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    device const uint* tbase = trellis + ulong(eid) * ulong(p.stride_words);
    #define CALL_W1_G_FXH(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_w1_to_xh_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, w2_suh, xh_out, p.N, p.K, p.clamp_val, eid, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(kBitsX2, CALL_W1_G_FXH);
    #undef CALL_W1_G_FXH
}

kernel void exl3_moe_w1_grouped_fused_xh_mixed(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device const half* w2_suh        [[buffer(7)]],
    device half* xh_out              [[buffer(8)]],
    constant Exl3MoeGroupedParams& p [[buffer(9)]],
    device const uchar* exp_bx2      [[buffer(10)]],
    device const ulong* exp_off      [[buffer(11)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W1_G_FXH_MIX(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_w1_to_xh_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, w2_suh, xh_out, p.N, p.K, p.clamp_val, eid, sA, sB, sC, tgid, tid, sg_id, lane, p.N, p.K, ulong(eid) * ulong(p.N))
    EXL3_DISPATCH_BX2(bx2, CALL_W1_G_FXH_MIX);
    #undef CALL_W1_G_FXH_MIX
}

kernel void exl3_moe_w1_grouped_fused_xh_var(
    device const half* xh            [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count  [[buffer(4)]],
    device const uchar* trellis_b    [[buffer(5)]],
    device const half* svh           [[buffer(6)]],
    device const half* w2_suh        [[buffer(7)]],
    device half* xh_out              [[buffer(8)]],
    constant Exl3MoeGroupedParams& p [[buffer(9)]],
    device const uchar* exp_bx2      [[buffer(10)]],
    device const ulong* exp_off      [[buffer(11)]],
    device const uint* exp_inter     [[buffer(12)]],
    device const ulong* exp_ioff     [[buffer(13)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 128];
    threadgroup float sC[32 * 128];
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    uint eid = uint(active_experts[act_idx]);
    uint bx2 = uint(exp_bx2[eid]);
    device const uint* tbase = reinterpret_cast<device const uint*>(trellis_b + exp_off[eid]);
    #define CALL_W1_G_FXH_VAR(B) QuantMoETile16DualCol<Exl3TileDecoder<B>>::moe_grouped_mpp_w1_to_xh_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, w2_suh, xh_out, p.N, p.K, p.clamp_val, eid, sA, sB, sC, tgid, tid, sg_id, lane, exp_inter[eid], p.K, exp_ioff[eid])
    EXL3_DISPATCH_BX2(bx2, CALL_W1_G_FXH_VAR);
    #undef CALL_W1_G_FXH_VAR
}
