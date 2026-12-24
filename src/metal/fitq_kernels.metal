#include <metal_stdlib>
#include "quant_skeleton.metal"
using namespace metal;

constant uint kFitqCodeId [[function_constant(10)]];
constant uint kFitq2CodeIdx [[function_constant(20)]];

struct FitqDecodeParams {
    uint code_id;
    uint n_tiles;
    uint W;
};

struct FitqRotParams {
    uint M;
    uint D;
    uint block;
    uint has_signs;
    uint is_inv;
};

struct FitqPackedParams {
    uint M;
    uint N;
    uint K;
    uint code_id;
    uint W;
    float unit;
    float centre;
};

struct FitqPackedRotParams {
    uint M;
    uint N;
    uint K;
    uint code_id;
    uint W;
    float unit;
    float centre;
    uint has_out_signs;
    uint out_fp32;
};

struct FitqPlain8Params {
    uint M;
    uint N;
    uint K;
};

struct FitqPlain8RotParams {
    uint M;
    uint N;
    uint K;
    uint has_out_signs;
    uint out_fp32;
};

struct FitqRotOutParams {
    uint M;
    uint D;
    uint block;
    uint has_signs;
    uint out_fp32;
};

struct FitqEmbedParams {
    uint T;
    uint D;
};

struct FitqExpertDesc {
    ulong gu_streams_off;
    ulong gu_srow_off;
    ulong gu_osigns_off;
    uint  gu_code_id;
    uint  gu_W;
    float gu_unit;
    float gu_centre;
    ulong dn_streams_off;
    ulong dn_srow_off;
    ulong dn_osigns_off;
    ulong dn_isigns_off;
    uint  dn_code_id;
    uint  dn_W;
    float dn_unit;
    float dn_centre;
};

struct FitqMoeGuParams {
    uint T;
    uint K_top;
    uint D;
    uint inter2;
};

struct FitqMoeMidParams {
    uint slots;
    uint inter;
    uint gu_rot_out;
    uint dn_rot_in;
};

struct FitqMoeDnParams {
    uint slots;
    uint D;
    uint inter;
};

struct FitqMoeRedParams {
    uint T;
    uint K_top;
    uint D;
    uint dn_rot_out;
};

struct FitqMoeFusedGuParams {
    uint T;
    uint K_top;
    uint D;
    uint inter;
    uint gu_rot_out;
    uint dn_rot_in;
};

struct FitqMoeFusedDnParams {
    uint T;
    uint K_top;
    uint D;
    uint inter;
    uint dn_rot_out;
};

inline uint fitq_word_syav_u32(uint x, uint phase) {
    constexpr uint K0 = 0x229C08B7u;
    constexpr uint K1 = 0x1721C301u;
    constexpr uint K2 = 0x1CBE79B1u;
    constexpr uint K3 = 0xEF93FDEDu;
    uint p = phase & 3u;
    uint k = (p == 0u) ? K0 : ((p == 1u) ? K1 : ((p == 2u) ? K2 : K3));
    uint r1 = x * k;
    return (r1 & 0x87878787u) * 0x11u + r1;
}

inline uint fitq_coarse_q2_u32(uint x, uint phase) {
    constexpr uint K0_0 = 0xA4B0A0D3u;
    constexpr uint K0_1 = 0x56A38BFBu;
    constexpr uint K0_2 = 0x67BC822Du;
    constexpr uint K0_3 = 0xED744423u;
    uint p = phase & 3u;
    uint k0 = (p == 0u) ? K0_0 : ((p == 1u) ? K0_1 : ((p == 2u) ? K0_2 : K0_3));
    uint A = x * k0;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
}

inline uint fitq_coarse_q3_u32(uint x, uint phase) {
    constexpr uint K0_0 = 0xA4B0A0D3u;
    constexpr uint K0_1 = 0x56A38BFBu;
    constexpr uint K0_2 = 0x67BC822Du;
    constexpr uint K0_3 = 0xED744423u;
    constexpr uint K1_0 = 0xCA260199u;
    constexpr uint K1_1 = 0xE0A3BAE7u;
    constexpr uint K1_2 = 0x30541CA5u;
    constexpr uint K1_3 = 0x6764AA37u;
    uint p = phase & 3u;
    uint k0 = (p == 0u) ? K0_0 : ((p == 1u) ? K0_1 : ((p == 2u) ? K0_2 : K0_3));
    uint k1 = (p == 0u) ? K1_0 : ((p == 1u) ? K1_1 : ((p == 2u) ? K1_2 : K1_3));
    uint A = x * k0;
    uint B = x * k1;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint fitq_fine_word_u32(device const uint* wf, uint t, uint f_bits) {
    if (f_bits == 2u) {
        return (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
    }
    if (f_bits == 3u) {
        uint g = t >> 3u;
        uint s = t & 7u;
        uint u0 = wf[3u * g + 0u];
        uint u1 = wf[3u * g + 1u];
        uint u2 = wf[3u * g + 2u];
        uint r0 = u0 & 0x07070707u;
        uint r1 = (u0 >> 3u) & 0x07070707u;
        uint r2 = u1 & 0x07070707u;
        uint r3 = (u1 >> 3u) & 0x07070707u;
        uint r4 = u2 & 0x07070707u;
        uint r5 = (u2 >> 3u) & 0x07070707u;
        uint r6 = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        uint r7 = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
        uint lo = (s < 2u) ? ((s == 0u) ? r0 : r1) : ((s == 2u) ? r2 : r3);
        uint hi = (s < 6u) ? ((s == 4u) ? r4 : r5) : ((s == 6u) ? r6 : r7);
        return (s < 4u) ? lo : hi;
    }
    uint u = wf[t >> 1u];
    return (u >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
}

inline uint fitq_window_tile_u32(device const uint* w, uint W_c, uint ks, uint L, uint t) {
    uint B = W_c << 5u;
    uint e = (t + 1u) * ks;
    uint start = (e >= L) ? (e - L) : (B + e - L);
    uint wi0 = start >> 5u;
    uint off = start & 31u;
    uint wi1 = (wi0 + 1u < W_c) ? (wi0 + 1u) : 0u;
    uint w0 = w[wi0];
    uint w1 = w[wi1];
    uint val = (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
    return (L == 32u) ? val : (val >> (32u - L));
}

inline uint fitq_decode_tile_step_u32(device const uint* tw, uint code_id, uint t) {
    if (code_id == 0u) {
        uint x = fitq_window_tile_u32(tw, 16u, 8u, 32u, t);
        return fitq_word_syav_u32(x, t);
    }
    if (code_id == 1u) {
        uint x = fitq_window_tile_u32(tw, 20u, 10u, 32u, t);
        return fitq_word_syav_u32(x, t);
    }
    if (code_id == 2u) {
        uint x = fitq_window_tile_u32(tw, 24u, 12u, 32u, t);
        return fitq_word_syav_u32(x, t);
    }
    if (code_id == 3u) {
        uint x = fitq_window_tile_u32(tw, 12u, 6u, 24u, t);
        uint cv = fitq_coarse_q2_u32(x, t);
        uint fv = fitq_fine_word_u32(tw + 12u, t, 2u);
        return cv + 4u * fv;
    }
    uint x = fitq_window_tile_u32(tw, 16u, 8u, 32u, t);
    uint cv = fitq_coarse_q3_u32(x, t);
    if (code_id == 4u) {
        uint fv = fitq_fine_word_u32(tw + 16u, t, 2u);
        return cv + 4u * fv;
    }
    if (code_id == 5u) {
        uint fv = fitq_fine_word_u32(tw + 16u, t, 3u);
        return 4u * cv + 7u * fv;
    }
    uint fv = fitq_fine_word_u32(tw + 16u, t, 4u);
    return 4u * cv + 3u * fv;
}

template <uint CodeId>
struct FitqTrellisDecoder {
    static constant constexpr uint kTileWords =
        (CodeId == 0u) ? 16u :
        (CodeId == 1u) ? 20u :
        (CodeId == 2u) ? 24u :
        (CodeId == 3u) ? 28u :
        (CodeId == 4u) ? 32u :
        (CodeId == 5u) ? 40u : 48u;

    static constant constexpr uint kCoarseWords =
        (CodeId == 0u) ? 16u :
        (CodeId == 1u) ? 20u :
        (CodeId == 2u) ? 24u :
        (CodeId == 3u) ? 12u : 16u;

    static constant constexpr uint kKs =
        (CodeId == 0u) ? 8u :
        (CodeId == 1u) ? 10u :
        (CodeId == 2u) ? 12u :
        (CodeId == 3u) ? 6u : 8u;

    static constant constexpr uint kL = (CodeId == 3u) ? 24u : 32u;

    struct Regs {
        uint w0;
        uint w1;
    };

    struct LaneCtx {
        ushort wi0_0;
        ushort wi1_0;
        ushort off_0;
        ushort inv_0;
        ushort wi0_1;
        ushort wi1_1;
        ushort off_1;
        ushort inv_1;
        uint k0_0;
        uint k1_0;
        uint k0_1;
        uint k1_1;
        ushort fw_idx;
        ushort fw_sh;
        ushort sub;
        ushort lane;
    };

    static inline LaneCtx make_ctx(uint lane) {
        LaneCtx c;
        uint t0 = lane << 1u;
        uint t1 = t0 + 1u;
        uint B = kCoarseWords << 5u;

        uint e0 = (t0 + 1u) * kKs;
        uint s0 = (e0 >= kL) ? (e0 - kL) : (B + e0 - kL);
        uint w0_0 = s0 >> 5u;
        c.wi0_0 = ushort(w0_0);
        c.wi1_0 = ushort((w0_0 + 1u < kCoarseWords) ? (w0_0 + 1u) : 0u);
        c.off_0 = ushort(s0 & 31u);
        c.inv_0 = ushort((32u - (s0 & 31u)) & 31u);

        uint e1 = (t1 + 1u) * kKs;
        uint s1 = (e1 >= kL) ? (e1 - kL) : (B + e1 - kL);
        uint w0_1 = s1 >> 5u;
        c.wi0_1 = ushort(w0_1);
        c.wi1_1 = ushort((w0_1 + 1u < kCoarseWords) ? (w0_1 + 1u) : 0u);
        c.off_1 = ushort(s1 & 31u);
        c.inv_1 = ushort((32u - (s1 & 31u)) & 31u);

        uint p0 = t0 & 3u;
        if (CodeId <= 2u) {
            c.k0_0 = (p0 == 0u) ? 0x229C08B7u : 0x1CBE79B1u;
            c.k0_1 = (p0 == 0u) ? 0x1721C301u : 0xEF93FDEDu;
            c.k1_0 = 0u;
            c.k1_1 = 0u;
        } else {
            c.k0_0 = (p0 == 0u) ? 0xA4B0A0D3u : 0x67BC822Du;
            c.k0_1 = (p0 == 0u) ? 0x56A38BFBu : 0xED744423u;
            c.k1_0 = (p0 == 0u) ? 0xCA260199u : 0x30541CA5u;
            c.k1_1 = (p0 == 0u) ? 0xE0A3BAE7u : 0x6764AA37u;
        }

        if (CodeId == 3u) {
            c.fw_idx = ushort(12u + (t0 >> 2u));
            c.fw_sh = ushort((t0 & 3u) << 1u);
        } else if (CodeId == 4u) {
            c.fw_idx = ushort(16u + (t0 >> 2u));
            c.fw_sh = ushort((t0 & 3u) << 1u);
        } else if (CodeId == 5u) {
            c.fw_idx = ushort(16u + 3u * (lane >> 2u));
            c.fw_sh = 0u;
        } else {
            c.fw_idx = ushort(16u + lane);
            c.fw_sh = 0u;
        }
        c.sub = ushort(lane & 3u);
        c.lane = ushort(lane);
        return c;
    }

    static inline void load_regs(device const uint* tw, uint lane, thread Regs& r) {
        r.w0 = (kTileWords >= 32u || lane < kTileWords) ? tw[lane] : 0u;
        r.w1 = (kTileWords > 32u && (lane + 32u) < kTileWords) ? tw[lane + 32u] : 0u;
    }

    static inline uint get_word(thread const Regs& r, uint idx) {
        if (kTileWords <= 32u) {
            return simd_shuffle(r.w0, ushort(idx));
        }
        uint lo = simd_shuffle(r.w0, ushort(idx & 31u));
        uint hi = simd_shuffle(r.w1, ushort(idx & 31u));
        return (idx < 32u) ? lo : hi;
    }

    static inline void decode_pair(thread const Regs& r, thread const LaneCtx& c, thread uint& out0, thread uint& out1) {
        uint x0, x1;
        if (CodeId == 0u || CodeId >= 4u) {
            uint a = simd_shuffle(r.w0, c.wi0_0);
            uint b = simd_shuffle(r.w0, c.wi1_0);
            x0 = (a << c.off_0) | (b >> c.inv_0);
            x1 = (c.off_1 == 0u) ? b : ((a << c.off_1) | (b >> c.inv_1));
        } else {
            uint a0 = simd_shuffle(r.w0, c.wi0_0);
            uint b0 = simd_shuffle(r.w0, c.wi1_0);
            uint v0 = (c.off_0 == 0u) ? a0 : ((a0 << c.off_0) | (b0 >> c.inv_0));
            x0 = (kL == 32u) ? v0 : (v0 >> (32u - kL));
            uint a1 = simd_shuffle(r.w0, c.wi0_1);
            uint b1 = simd_shuffle(r.w0, c.wi1_1);
            uint v1 = (c.off_1 == 0u) ? a1 : ((a1 << c.off_1) | (b1 >> c.inv_1));
            x1 = (kL == 32u) ? v1 : (v1 >> (32u - kL));
        }

        if (CodeId <= 2u) {
            uint r1_0 = x0 * c.k0_0;
            uint r1_1 = x1 * c.k0_1;
            out0 = (r1_0 & 0x87878787u) * 0x11u + r1_0;
            out1 = (r1_1 & 0x87878787u) * 0x11u + r1_1;
            return;
        }
        if (CodeId == 3u) {
            uint A0 = x0 * c.k0_0;
            uint A1 = x1 * c.k0_1;
            uint cv0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu);
            uint cv1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu);
            uint fw = simd_shuffle(r.w0, c.fw_idx);
            uint fv0 = (fw >> c.fw_sh) & 0x03030303u;
            uint fv1 = (fw >> (c.fw_sh + 2u)) & 0x03030303u;
            out0 = cv0 + 4u * fv0;
            out1 = cv1 + 4u * fv1;
            return;
        }
        uint A0 = x0 * c.k0_0;
        uint B0 = x0 * c.k1_0;
        uint cv0 = (A0 & 0x0F0F0F0Fu) + ((A0 >> 4u) & 0x0F0F0F0Fu) + (B0 & 0x0F0F0F0Fu);
        uint A1 = x1 * c.k0_1;
        uint B1 = x1 * c.k1_1;
        uint cv1 = (A1 & 0x0F0F0F0Fu) + ((A1 >> 4u) & 0x0F0F0F0Fu) + (B1 & 0x0F0F0F0Fu);
        if (CodeId == 4u) {
            uint fw = simd_shuffle(r.w0, c.fw_idx);
            uint fv0 = (fw >> c.fw_sh) & 0x03030303u;
            uint fv1 = (fw >> (c.fw_sh + 2u)) & 0x03030303u;
            out0 = cv0 + 4u * fv0;
            out1 = cv1 + 4u * fv1;
            return;
        }
        if (CodeId == 5u) {
            uint base = uint(c.fw_idx);
            uint sub = uint(c.sub);
            uint u0 = get_word(r, base + (sub < 3u ? sub : 0u));
            uint u1 = simd_shuffle(u0, ushort(uint(c.lane) - 2u));
            uint u2 = simd_shuffle(u0, ushort(uint(c.lane) - 1u));
            uint fv0 = (sub == 3u)
                ? (((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u))
                : (u0 & 0x07070707u);
            uint fv1 = (sub == 3u)
                ? (((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u))
                : ((u0 >> 3u) & 0x07070707u);
            out0 = 4u * cv0 + 7u * fv0;
            out1 = 4u * cv1 + 7u * fv1;
            return;
        }
        uint fw = get_word(r, uint(c.fw_idx));
        uint fv0 = fw & 0x0F0F0F0Fu;
        uint fv1 = (fw >> 4u) & 0x0F0F0F0Fu;
        out0 = 4u * cv0 + 3u * fv0;
        out1 = 4u * cv1 + 3u * fv1;
    }
};

struct FitqDynamicTrellisDecoder {
    static inline float gemv_tile16_acc_range_le4(
        device const float* xm,
        device const uint* base_streams,
        uint tile_base,
        uint t0,
        uint t1,
        uint code_id,
        float centre,
        uint lane)
    {
        switch (code_id) {
            case 0u: return QuantLinearTile16<FitqTrellisDecoder<0u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            case 1u: return QuantLinearTile16<FitqTrellisDecoder<1u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            case 2u: return QuantLinearTile16<FitqTrellisDecoder<2u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            case 3u: return QuantLinearTile16<FitqTrellisDecoder<3u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            default: return QuantLinearTile16<FitqTrellisDecoder<4u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
        }
    }

    static inline float gemv_tile16_acc_range_dyn(
        device const float* xm,
        device const uint* base_streams,
        uint tile_base,
        uint t0,
        uint t1,
        uint code_id,
        float centre,
        uint lane)
    {
        switch (code_id) {
            case 0u: return QuantLinearTile16<FitqTrellisDecoder<0u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            case 1u: return QuantLinearTile16<FitqTrellisDecoder<1u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            case 2u: return QuantLinearTile16<FitqTrellisDecoder<2u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            case 3u: return QuantLinearTile16<FitqTrellisDecoder<3u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            case 4u: return QuantLinearTile16<FitqTrellisDecoder<4u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            case 5u: return QuantLinearTile16<FitqTrellisDecoder<5u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
            default: return QuantLinearTile16<FitqTrellisDecoder<6u>>::gemv_tile16_acc_range(xm, base_streams, tile_base, t0, t1, centre, lane);
        }
    }

    static inline float gemv_tile16_acc_dyn(
        device const float* xm,
        device const uint* base_streams,
        uint tile_base,
        uint nt_k,
        uint code_id,
        float centre,
        uint lane)
    {
        return gemv_tile16_acc_range_dyn(xm, base_streams, tile_base, 0u, nt_k, code_id, centre, lane);
    }
};

struct FitqPlain8Decoder {
    static inline float decode_scalar(uchar b) {
        return float(int(b) - 128);
    }

    static inline float fma4(uint w, float4 x, float acc) {
        float4 wf = float4(as_type<uchar4>(w)) - float4(128.0f);
        return acc + dot(wf, x);
    }

    static inline float fma16_loaded(uint4 w4, float4 x0, float4 x1, float4 x2, float4 x3, float acc) {
        acc = fma4(w4.x, x0, acc);
        acc = fma4(w4.y, x1, acc);
        acc = fma4(w4.z, x2, acc);
        acc = fma4(w4.w, x3, acc);
        return acc;
    }

    static inline float fma16(uint4 w4, device const float* xp, float acc) {
        float4 x0 = *reinterpret_cast<device const float4*>(xp);
        float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
        float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
        float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);
        return fma16_loaded(w4, x0, x1, x2, x3, acc);
    }

    static inline void unpack16_to_sB(uint4 w4, threadgroup half* sB, uint kc, uint nr) {
        half4 h128 = half4(128.0h);
        uint ws[4] = {w4.x, w4.y, w4.z, w4.w};
        for (uint j = 0u; j < 4u; ++j) {
            half4 q = half4(as_type<uchar4>(ws[j])) - h128;
            uint kb = kc + (j << 2u);
            sB[(kb + 0u) * 64u + nr] = q.x;
            sB[(kb + 1u) * 64u + nr] = q.y;
            sB[(kb + 2u) * 64u + nr] = q.z;
            sB[(kb + 3u) * 64u + nr] = q.w;
        }
    }
};

kernel void fitq_decode_tile_u8(
    device const uint* streams [[buffer(0)]],
    device uchar* out_q [[buffer(1)]],
    constant FitqDecodeParams& p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tg_id >= p.n_tiles || tid >= 64u) return;
    device const uint* tw = streams + tg_id * p.W;
    uint r = fitq_decode_tile_step_u32(tw, p.code_id, tid);
    device uchar* dst = out_q + tg_id * 256u + tid * 4u;
    dst[0] = uchar(r & 0xFFu);
    dst[1] = uchar((r >> 8u) & 0xFFu);
    dst[2] = uchar((r >> 16u) & 0xFFu);
    dst[3] = uchar((r >> 24u) & 0xFFu);
}

kernel void fitq_fwht_rot_f32(
    device const float* x [[buffer(0)]],
    device const uint* sign_bits [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant FitqRotParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint blk_idx = tg_pos.x;
    uint m = tg_pos.y;
    uint B = p.block;
    uint base = blk_idx * B;
    if (m >= p.M || base >= p.D || B > 4096u) return;
    threadgroup float sbuf[4096];
    device const float* xrow = x + m * p.D + base;
    device float* yrow = y + m * p.D + base;
    for (uint i = tid; i < B; i += tpg) {
        float v = xrow[i];
        if (p.is_inv == 0u && p.has_signs != 0u) {
            uint idx = base + i;
            if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
        }
        sbuf[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qs_fwht_tg(sbuf, B, tid, tpg, lane);
    float inv_sqrt = rsqrt(float(B));
    for (uint i = tid; i < B; i += tpg) {
        float v = sbuf[i] * inv_sqrt;
        if (p.is_inv != 0u && p.has_signs != 0u) {
            uint idx = base + i;
            if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
        }
        yrow[i] = v;
    }
}

kernel void fitq_packed_gemv_splitk8_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n) return;
    threadgroup float s_part[128];
    if (kFitqCodeId == 0u) QuantLinearTile16<FitqTrellisDecoder<0u>>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 1u) QuantLinearTile16<FitqTrellisDecoder<1u>>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 2u) QuantLinearTile16<FitqTrellisDecoder<2u>>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 3u) QuantLinearTile16<FitqTrellisDecoder<3u>>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 4u) QuantLinearTile16<FitqTrellisDecoder<4u>>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 5u) QuantLinearTile16<FitqTrellisDecoder<5u>>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else QuantLinearTile16<FitqTrellisDecoder<6u>>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
}

kernel void fitq_packed_gemv_splitk4_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n) return;
    threadgroup float s_part[64];
    if (kFitqCodeId == 0u) QuantLinearTile16<FitqTrellisDecoder<0u>>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 1u) QuantLinearTile16<FitqTrellisDecoder<1u>>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 2u) QuantLinearTile16<FitqTrellisDecoder<2u>>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 3u) QuantLinearTile16<FitqTrellisDecoder<3u>>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 4u) QuantLinearTile16<FitqTrellisDecoder<4u>>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else if (kFitqCodeId == 5u) QuantLinearTile16<FitqTrellisDecoder<5u>>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
    else QuantLinearTile16<FitqTrellisDecoder<6u>>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part);
}

kernel void fitq_packed_gemv_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n || tid >= 32u) return;
    float acc = 0.0f;
    if (kFitqCodeId == 0u) acc = QuantLinearTile16<FitqTrellisDecoder<0u>>::gemv_tile16_acc(x_rot, streams, ti * nt_k, nt_k, p.centre, lane);
    else if (kFitqCodeId == 1u) acc = QuantLinearTile16<FitqTrellisDecoder<1u>>::gemv_tile16_acc(x_rot, streams, ti * nt_k, nt_k, p.centre, lane);
    else if (kFitqCodeId == 2u) acc = QuantLinearTile16<FitqTrellisDecoder<2u>>::gemv_tile16_acc(x_rot, streams, ti * nt_k, nt_k, p.centre, lane);
    else if (kFitqCodeId == 3u) acc = QuantLinearTile16<FitqTrellisDecoder<3u>>::gemv_tile16_acc(x_rot, streams, ti * nt_k, nt_k, p.centre, lane);
    else if (kFitqCodeId == 4u) acc = QuantLinearTile16<FitqTrellisDecoder<4u>>::gemv_tile16_acc(x_rot, streams, ti * nt_k, nt_k, p.centre, lane);
    else if (kFitqCodeId == 5u) acc = QuantLinearTile16<FitqTrellisDecoder<5u>>::gemv_tile16_acc(x_rot, streams, ti * nt_k, nt_k, p.centre, lane);
    else acc = QuantLinearTile16<FitqTrellisDecoder<6u>>::gemv_tile16_acc(x_rot, streams, ti * nt_k, nt_k, p.centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        y_tilde[row] = acc * p.unit * float(s_row[row]);
    }
}

kernel void fitq_packed_gemv_rot128_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device const uint* out_signs [[buffer(3)]],
    device bfloat* y_bf [[buffer(4)]],
    device float* y_f32 [[buffer(5)]],
    constant FitqPackedRotParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint m = tg_pos.y;
    if ((blk128 << 7u) >= p.N || m >= p.M) return;
    threadgroup float s_yh[128];
    device const float* xm = x_rot + ulong(m) * ulong(p.K);
    device bfloat* dst_bf = y_bf + ulong(m) * ulong(p.N);
    device float* dst_f32 = y_f32 + ulong(m) * ulong(p.N);
    if (kFitqCodeId == 0u) QuantLinearTile16<FitqTrellisDecoder<0u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitqCodeId == 1u) QuantLinearTile16<FitqTrellisDecoder<1u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitqCodeId == 2u) QuantLinearTile16<FitqTrellisDecoder<2u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitqCodeId == 3u) QuantLinearTile16<FitqTrellisDecoder<3u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitqCodeId == 4u) QuantLinearTile16<FitqTrellisDecoder<4u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitqCodeId == 5u) QuantLinearTile16<FitqTrellisDecoder<5u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else QuantLinearTile16<FitqTrellisDecoder<6u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
}

kernel void fitq_packed_gemm_mpp_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    if (kFitqCodeId == 0u) QuantLinearTile16<FitqTrellisDecoder<0u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitqCodeId == 1u) QuantLinearTile16<FitqTrellisDecoder<1u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitqCodeId == 2u) QuantLinearTile16<FitqTrellisDecoder<2u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitqCodeId == 3u) QuantLinearTile16<FitqTrellisDecoder<3u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitqCodeId == 4u) QuantLinearTile16<FitqTrellisDecoder<4u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitqCodeId == 5u) QuantLinearTile16<FitqTrellisDecoder<5u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else QuantLinearTile16<FitqTrellisDecoder<6u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
}

kernel void fitq_packed_gemv_f32(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n || tid >= 32u) return;
    float acc = FitqDynamicTrellisDecoder::gemv_tile16_acc_dyn(x_rot, streams, ti * nt_k, nt_k, p.code_id, p.centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        y_tilde[row] = acc * p.unit * float(s_row[row]);
    }
}

kernel void fitq_packed_gemv_rot128(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device const uint* out_signs [[buffer(3)]],
    device bfloat* y_bf [[buffer(4)]],
    device float* y_f32 [[buffer(5)]],
    constant FitqPackedRotParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint m = tg_pos.y;
    if ((blk128 << 7u) >= p.N || m >= p.M) return;
    threadgroup float s_yh[128];
    device const float* xm = x_rot + ulong(m) * ulong(p.K);
    device bfloat* dst_bf = y_bf + ulong(m) * ulong(p.N);
    device float* dst_f32 = y_f32 + ulong(m) * ulong(p.N);
    switch (p.code_id) {
        case 0u: QuantLinearTile16<FitqTrellisDecoder<0u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh); break;
        case 1u: QuantLinearTile16<FitqTrellisDecoder<1u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh); break;
        case 2u: QuantLinearTile16<FitqTrellisDecoder<2u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh); break;
        case 3u: QuantLinearTile16<FitqTrellisDecoder<3u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh); break;
        case 4u: QuantLinearTile16<FitqTrellisDecoder<4u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh); break;
        case 5u: QuantLinearTile16<FitqTrellisDecoder<5u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh); break;
        default: QuantLinearTile16<FitqTrellisDecoder<6u>>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh); break;
    }
}

kernel void fitq_packed_gemm_f32(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint m = tg_pos.y;
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n || m >= p.M || tid_v.x >= 32u) return;
    device const float* xm = x_rot + ulong(m) * ulong(p.K);
    float acc = FitqDynamicTrellisDecoder::gemv_tile16_acc_dyn(xm, streams, ti * nt_k, nt_k, p.code_id, p.centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        y_tilde[ulong(m) * ulong(p.N) + ulong(row)] = acc * p.unit * float(s_row[row]);
    }
}

kernel void fitq_packed_gemm_mpp_f32(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    switch (p.code_id) {
        case 0u: QuantLinearTile16<FitqTrellisDecoder<0u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC); break;
        case 1u: QuantLinearTile16<FitqTrellisDecoder<1u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC); break;
        case 2u: QuantLinearTile16<FitqTrellisDecoder<2u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC); break;
        case 3u: QuantLinearTile16<FitqTrellisDecoder<3u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC); break;
        case 4u: QuantLinearTile16<FitqTrellisDecoder<4u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC); break;
        case 5u: QuantLinearTile16<FitqTrellisDecoder<5u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC); break;
        default: QuantLinearTile16<FitqTrellisDecoder<6u>>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC); break;
    }
}

kernel void fitq_plain8_gemv_splitk4_f32(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPlain8Params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.N) return;
    device const uchar* wrow = u8 + ulong(row) * ulong(p.K);
    float acc = 0.0f;
    for (uint c = ((sg_id << 5u) + lane) << 4u; c < p.K; c += 2048u) {
        uint4 w4 = *reinterpret_cast<device const uint4*>(wrow + c);
        acc = FitqPlain8Decoder::fma16(w4, x_rot + c, acc);
    }
    acc = simd_sum(acc);
    threadgroup float s_part[4];
    if (lane == 0u) s_part[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane == 0u) {
        y_tilde[row] = (s_part[0] + s_part[1] + s_part[2] + s_part[3]) * float(s_row[row]);
    }
}

kernel void fitq_plain8_gemv_k256_8row_f32(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPlain8Params& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint sub = lane >> 4u;
    uint sub_lane = lane & 15u;
    uint row = (tg_id << 3u) + (sg_id << 1u) + sub;
    if (row >= p.N) return;
    uint c = sub_lane << 4u;
    uint4 w4 = *reinterpret_cast<device const uint4*>(u8 + ulong(row) * 256ul + ulong(c));
    float a = FitqPlain8Decoder::fma16(w4, x_rot + c, 0.0f);
    a += simd_shuffle_xor(a, ushort(1));
    a += simd_shuffle_xor(a, ushort(2));
    a += simd_shuffle_xor(a, ushort(4));
    a += simd_shuffle_xor(a, ushort(8));
    if (sub_lane == 0u) {
        y_tilde[row] = a * float(s_row[row]);
    }
}

struct FitqHcMidParams {
    uint M;
    float scale;
    uint has_down_osigns;
    uint has_up_isigns;
};

kernel void fitq_hc_mid_unrot128_silu_rot256_f32(
    device const float* y_tilde [[buffer(0)]],
    device const uint* down_osigns [[buffer(1)]],
    device const uint* up_isigns [[buffer(2)]],
    device float* x_rot_up [[buffer(3)]],
    constant FitqHcMidParams& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (m >= p.M) return;
    ulong m_off = ulong(m) * 256ul;
    uint local_off = (sg_id << 7u) + (lane << 2u);
    float4 v = *reinterpret_cast<device const float4*>(y_tilde + m_off + local_off);
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    float4 u = float4(v0, v1, v2, v3);
    if (p.has_down_osigns != 0u) {
        u = qs_apply_sign4(u, down_osigns, local_off);
    }
    float4 s = u * p.scale;
    float4 a = float4(
        s.x / (1.0f + exp(-s.x)),
        s.y / (1.0f + exp(-s.y)),
        s.z / (1.0f + exp(-s.z)),
        s.w / (1.0f + exp(-s.w)));
    if (p.has_up_isigns != 0u) {
        a = qs_apply_sign4(a, up_isigns, local_off);
    }
    float a0 = a.x, a1 = a.y, a2 = a.z, a3 = a.w;
    qs_fwht128_unscaled_f4(a0, a1, a2, a3, lane);
    threadgroup float sbuf[256];
    *reinterpret_cast<threadgroup float4*>(sbuf + local_off) = float4(a0, a1, a2, a3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint other_off = ((sg_id ^ 1u) << 7u) + (lane << 2u);
    float4 o = *reinterpret_cast<threadgroup float4*>(sbuf + other_off);
    float4 self = float4(a0, a1, a2, a3);
    constexpr float kInvSqrt256 = 0.0625f;
    float4 res = (sg_id == 0u) ? ((self + o) * kInvSqrt256) : ((o - self) * kInvSqrt256);
    *reinterpret_cast<device float4*>(x_rot_up + m_off + local_off) = res;
}

kernel void fitq_fwht8192_s1_bf16_to_f32(
    device const bfloat* x [[buffer(0)]],
    device const uint* sign_bits [[buffer(1)]],
    device float* tmp [[buffer(2)]],
    constant FitqRotParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint r = tg_pos.x;
    uint m = tg_pos.y;
    if (r >= 64u || m >= p.M) return;
    uint base = (r << 7u) + (lane << 2u);
    ulong off = ulong(m) * 8192ul + ulong(base);
    float4 v = float4(*reinterpret_cast<device const bfloat4*>(x + off));
    if (p.has_signs != 0u) {
        v = qs_apply_sign4(v, sign_bits, base);
    }
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    qs_fwht128_unscaled_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device float4*>(tmp + off) = float4(v0, v1, v2, v3);
}

kernel void fitq_fwht8192_s2_f32(
    device const float* tmp [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant FitqRotParams& p [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint c = tg_pos.x;
    uint m = tg_pos.y;
    if (c >= 128u || m >= p.M) return;
    ulong m_off = ulong(m) * 8192ul;
    uint r0 = lane << 1u;
    uint r1 = r0 + 1u;
    float v0 = tmp[m_off + ulong(r0 << 7u) + ulong(c)];
    float v1 = tmp[m_off + ulong(r1 << 7u) + ulong(c)];
    qs_fwht64_f2(v0, v1, lane);
    constexpr float kInvSqrt8192 = 0.011048543456039806f;
    y[m_off + ulong(r0 << 7u) + ulong(c)] = v0 * kInvSqrt8192;
    y[m_off + ulong(r1 << 7u) + ulong(c)] = v1 * kInvSqrt8192;
}

kernel void fitq_plain8_gemv_f32(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPlain8Params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.N || tid >= 32u) return;
    float a = QuantLinearRow<FitqPlain8Decoder>::dot_row_simd(x_rot, u8 + ulong(row) * ulong(p.K), p.K, lane);
    if (lane == 0u) {
        y_tilde[row] = a * float(s_row[row]);
    }
}

kernel void fitq_plain8_gemv_4row_f32(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPlain8Params& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = (tg_id << 2u) + sg_id;
    if (row >= p.N) return;
    float a = QuantLinearRow<FitqPlain8Decoder>::dot_row_simd(x_rot, u8 + ulong(row) * ulong(p.K), p.K, lane);
    if (lane == 0u) {
        y_tilde[row] = a * float(s_row[row]);
    }
}

kernel void fitq_plain8_gemv_rot128(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device const uint* out_signs [[buffer(3)]],
    device bfloat* y_bf [[buffer(4)]],
    device float* y_f32 [[buffer(5)]],
    constant FitqPlain8RotParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint m = tg_pos.y;
    if ((blk128 << 7u) >= p.N || m >= p.M) return;
    threadgroup float s_yh[128];
    device const float* xm = x_rot + ulong(m) * ulong(p.K);
    device bfloat* dst_bf = y_bf + ulong(m) * ulong(p.N);
    device float* dst_f32 = y_f32 + ulong(m) * ulong(p.N);
    QuantLinearRow<FitqPlain8Decoder>::gemv_rot128(
        xm, u8, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
}

kernel void fitq_plain8_gemm_f32(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPlain8Params& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tg_pos.x;
    uint m = tg_pos.y;
    if (row >= p.N || m >= p.M || tid_v.x >= 32u) return;
    device const float* xm = x_rot + ulong(m) * ulong(p.K);
    float a = QuantLinearRow<FitqPlain8Decoder>::dot_row_simd(xm, u8 + ulong(row) * ulong(p.K), p.K, lane);
    if (lane == 0u) {
        y_tilde[ulong(m) * ulong(p.N) + ulong(row)] = a * float(s_row[row]);
    }
}

kernel void fitq_plain8_gemm_mpp_f32(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPlain8Params& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    QuantLinearRow<FitqPlain8Decoder>::gemm_mpp_f32(x_rot, u8, s_row, y_tilde, p.M, p.N, p.K, tg_pos, tid, sg_id, sA, sB, sC);
}

kernel void fitq_fwht_rot_bf16_to_f32(
    device const bfloat* x [[buffer(0)]],
    device const uint* sign_bits [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant FitqRotParams& p [[buffer(3)]],
    threadgroup float* sbuf [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint blk_idx = tg_pos.x;
    uint m = tg_pos.y;
    uint B = p.block;
    uint base = blk_idx * B;
    if (m >= p.M || base >= p.D || B > 8192u) return;
    device const bfloat* xrow = x + ulong(m) * ulong(p.D) + base;
    device float* yrow = y + ulong(m) * ulong(p.D) + base;
    if (B <= 1u) {
        if (tid == 0u) {
            float v = float(xrow[0]);
            if (p.has_signs != 0u && (((sign_bits[base >> 5u] >> (base & 31u)) & 1u) != 0u)) v = -v;
            yrow[0] = v;
        }
        return;
    }
    if ((B & 3u) == 0u) {
        uint B4 = B >> 2u;
        for (uint i4 = tid; i4 < B4; i4 += tpg) {
            uint i = i4 << 2u;
            float4 v = float4(*reinterpret_cast<device const bfloat4*>(xrow + i));
            if (p.has_signs != 0u) {
                v = qs_apply_sign4(v, sign_bits, base + i);
            }
            *reinterpret_cast<threadgroup float4*>(sbuf + i) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qs_fwht_tg(sbuf, B, tid, tpg, lane);
        float4 inv4 = float4(rsqrt(float(B)));
        for (uint i4 = tid; i4 < B4; i4 += tpg) {
            uint i = i4 << 2u;
            *reinterpret_cast<device float4*>(yrow + i) = (*reinterpret_cast<threadgroup float4*>(sbuf + i)) * inv4;
        }
        return;
    }
    for (uint i = tid; i < B; i += tpg) {
        float v = float(xrow[i]);
        if (p.has_signs != 0u) {
            uint idx = base + i;
            if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
        }
        sbuf[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qs_fwht_tg(sbuf, B, tid, tpg, lane);
    float inv_sqrt = rsqrt(float(B));
    for (uint i = tid; i < B; i += tpg) {
        yrow[i] = sbuf[i] * inv_sqrt;
    }
}

kernel void fitq_fwht_rot_f32_to_bf16(
    device const float* x [[buffer(0)]],
    device const uint* sign_bits [[buffer(1)]],
    device bfloat* y_bf [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant FitqRotOutParams& p [[buffer(4)]],
    threadgroup float* sbuf [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint blk_idx = tg_pos.x;
    uint m = tg_pos.y;
    uint B = p.block;
    uint base = blk_idx * B;
    if (m >= p.M || base >= p.D || B > 8192u) return;
    ulong off = ulong(m) * ulong(p.D) + ulong(base);
    if (B <= 1u) {
        uint count = p.D - base;
        for (uint i = tid; i < count; i += tpg) {
            float v = x[off + i];
            if (p.has_signs != 0u) {
                uint idx = base + i;
                if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
            }
            if (p.out_fp32 != 0u) y_f32[off + i] = v;
            else y_bf[off + i] = bfloat(v);
        }
        return;
    }
    if (B == 128u && tpg == 32u) {
        uint local_off = lane << 2u;
        float4 xv = *reinterpret_cast<device const float4*>(x + off + local_off);
        float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
        qs_fwht128_f4(v0, v1, v2, v3, lane);
        float4 outv = float4(v0, v1, v2, v3);
        if (p.has_signs != 0u) {
            outv = qs_apply_sign4(outv, sign_bits, base + local_off);
        }
        if (p.out_fp32 != 0u) {
            *reinterpret_cast<device float4*>(y_f32 + off + local_off) = outv;
        } else {
            *reinterpret_cast<device bfloat4*>(y_bf + off + local_off) = bfloat4(outv);
        }
        return;
    }
    for (uint i = tid; i < B; i += tpg) {
        sbuf[i] = x[off + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qs_fwht_tg(sbuf, B, tid, tpg, lane);
    float inv_sqrt = rsqrt(float(B));
    for (uint i = tid; i < B; i += tpg) {
        float v = sbuf[i] * inv_sqrt;
        if (p.has_signs != 0u) {
            uint idx = base + i;
            if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
        }
        if (p.out_fp32 != 0u) y_f32[off + i] = v;
        else y_bf[off + i] = bfloat(v);
    }
}

kernel void fitq_embed_int8row_bf16(
    device const int* token_ids [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* scale [[buffer(2)]],
    device bfloat* out_bf [[buffer(3)]],
    constant FitqEmbedParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (tg_id >= p.T) return;
    int row = token_ids[tg_id];
    device bfloat* dst = out_bf + ulong(tg_id) * ulong(p.D);
    if (row < 0) {
        for (uint c = tid; c < p.D; c += tpg) dst[c] = bfloat(0.0f);
        return;
    }
    float sr = float(scale[uint(row)]);
    device const uchar* src = u8 + ulong(uint(row)) * ulong(p.D);
    for (uint c = tid; c < p.D; c += tpg) {
        dst[c] = bfloat(sr * float(int(src[c]) - 128));
    }
}

kernel void fitq_qwen4_moe_gu_splitk4_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device float* y_tilde [[buffer(5)]],
    constant FitqMoeGuParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.inter2 >> 4u;
    uint nt_k = p.D >> 4u;
    if (ti >= nt_n || slot >= p.T * p.K_top) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if (sg_id == 0u && lane < 16u) {
            y_tilde[ulong(slot) * ulong(p.inter2) + (ti << 4u) + lane] = 0.0f;
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    device const float* xm = x_rot + ulong(tok) * ulong(p.D);
    uint chunk = (nt_k + 3u) >> 2u;
    uint t0 = sg_id * chunk;
    uint t1 = min(t0 + chunk, nt_k);
    float acc = FitqDynamicTrellisDecoder::gemv_tile16_acc_range_le4(
        xm, gu_streams + d.gu_streams_off, ti * nt_k, t0, t1, d.gu_code_id, d.gu_centre, lane);
    threadgroup float s_part[64];
    if ((lane & 1u) == 0u) {
        s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < 16u) {
        float sum = s_part[lane] + s_part[16u + lane] + s_part[32u + lane] + s_part[48u + lane];
        uint row = (ti << 4u) + lane;
        y_tilde[ulong(slot) * ulong(p.inter2) + row] = sum * d.gu_unit * float(gu_srow[d.gu_srow_off + row]);
    }
}

kernel void fitq_qwen4_moe_dn_splitk2_f32(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* dn_streams [[buffer(3)]],
    device const half* dn_srow [[buffer(4)]],
    device float* dn_tilde [[buffer(5)]],
    constant FitqMoeDnParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.D >> 4u;
    uint nt_k = p.inter >> 4u;
    if (ti >= nt_n || slot >= p.slots) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if (sg_id == 0u && lane < 16u) {
            dn_tilde[ulong(slot) * ulong(p.D) + (ti << 4u) + lane] = 0.0f;
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* xm = act_rot + ulong(slot) * ulong(p.inter);
    uint chunk = (nt_k + 1u) >> 1u;
    uint t0 = sg_id * chunk;
    uint t1 = min(t0 + chunk, nt_k);
    float acc = FitqDynamicTrellisDecoder::gemv_tile16_acc_range_le4(
        xm, dn_streams + d.dn_streams_off, ti * nt_k, t0, t1, d.dn_code_id, d.dn_centre, lane);
    threadgroup float s_part[32];
    if ((lane & 1u) == 0u) {
        s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < 16u) {
        float sum = s_part[lane] + s_part[16u + lane];
        uint row = (ti << 4u) + lane;
        dn_tilde[ulong(slot) * ulong(p.D) + row] = sum * d.dn_unit * float(dn_srow[d.dn_srow_off + row]);
    }
}

kernel void fitq_qwen4_moe_mid_fast128_f32(
    device const float* gu_tilde [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_osigns [[buffer(3)]],
    device const uint* dn_isigns [[buffer(4)]],
    device float* act_rot [[buffer(5)]],
    constant FitqMoeMidParams& p [[buffer(6)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (slot >= p.slots) return;
    uint inter = p.inter;
    uint inter2 = inter << 1u;
    int eid = topk_ids[slot];
    device float* dst = act_rot + ulong(slot) * ulong(inter);
    if (eid < 0) {
        for (uint i = tid; i < inter; i += 256u) dst[i] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* src = gu_tilde + ulong(slot) * ulong(inter2);
    device const uint* os = gu_osigns + d.gu_osigns_off;
    threadgroup float sbuf[1024];

    uint n_blk = inter2 >> 7u;
    for (uint b = sg_id; b < n_blk; b += 8u) {
        uint off = (b << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<device const float4*>(src + off);
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        qs_fwht128_f4(v0, v1, v2, v3, lane);
        float4 outv = qs_apply_sign4(float4(v0, v1, v2, v3), os, off);
        *reinterpret_cast<threadgroup float4*>(sbuf + off) = outv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint* is = dn_isigns + d.dn_isigns_off;
    for (uint i = tid; i < inter; i += 256u) {
        float g = sbuf[i];
        float u = sbuf[inter + i];
        float a = (g / (1.0f + exp(-g))) * u;
        if (p.dn_rot_in > 1u && (((is[i >> 5u] >> (i & 31u)) & 1u) != 0u)) a = -a;
        sbuf[i] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint B_in = p.dn_rot_in;
    if (B_in == 128u) {
        uint n_in = inter >> 7u;
        for (uint b = sg_id; b < n_in; b += 8u) {
            uint off = (b << 7u) + (lane << 2u);
            float4 v = *reinterpret_cast<threadgroup float4*>(sbuf + off);
            float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            *reinterpret_cast<device float4*>(dst + off) = float4(v0, v1, v2, v3);
        }
    } else if (B_in == 256u && inter == 512u) {
        if (sg_id < 4u) {
            uint off = (sg_id << 7u) + (lane << 2u);
            float4 v = *reinterpret_cast<threadgroup float4*>(sbuf + off);
            float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
            qs_fwht128_unscaled_f4(v0, v1, v2, v3, lane);
            *reinterpret_cast<threadgroup float4*>(sbuf + off) = float4(v0, v1, v2, v3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id < 4u) {
            uint off = (sg_id << 7u) + (lane << 2u);
            uint peer_off = ((sg_id ^ 1u) << 7u) + (lane << 2u);
            float4 self = *reinterpret_cast<threadgroup float4*>(sbuf + off);
            float4 peer = *reinterpret_cast<threadgroup float4*>(sbuf + peer_off);
            constexpr float kInvSqrt256 = 0.0625f;
            float4 res = ((sg_id & 1u) == 0u) ? ((self + peer) * kInvSqrt256) : ((peer - self) * kInvSqrt256);
            *reinterpret_cast<device float4*>(dst + off) = res;
        }
    } else if (B_in > 1u) {
        uint n_in = inter / B_in;
        float inv_sqrt = rsqrt(float(B_in));
        for (uint b = 0u; b < n_in; ++b) {
            qs_fwht_tg(sbuf + b * B_in, B_in, tid, 256u, lane);
        }
        for (uint i = tid; i < inter; i += 256u) dst[i] = sbuf[i] * inv_sqrt;
    } else {
        for (uint i = tid; i < inter; i += 256u) dst[i] = sbuf[i];
    }
}

kernel void fitq_qwen4_moe_red_fast128_bf16(
    device const float* dn_tilde [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device const FitqExpertDesc* descs [[buffer(3)]],
    device const uint* dn_osigns [[buffer(4)]],
    device bfloat* out_bf [[buffer(5)]],
    constant FitqMoeRedParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint tok = tg_pos.y;
    uint base = blk128 << 7u;
    if (tok >= p.T || base >= p.D) return;
    uint local_off = lane << 2u;
    uint gidx = base + local_off;
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.K_top; ++k) {
        uint slot = tok * p.K_top + k;
        int eid = topk_ids[slot];
        if (eid < 0) continue;
        FitqExpertDesc d = descs[uint(eid)];
        float4 v = *reinterpret_cast<device const float4*>(dn_tilde + ulong(slot) * ulong(p.D) + gidx);
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        qs_fwht128_f4(v0, v1, v2, v3, lane);
        float4 outv = qs_apply_sign4(float4(v0, v1, v2, v3), dn_osigns + d.dn_osigns_off, gidx);
        acc += topk_w[slot] * outv;
    }
    *reinterpret_cast<device bfloat4*>(out_bf + ulong(tok) * ulong(p.D) + gidx) = bfloat4(acc);
}

kernel void fitq_qwen4_moe_gate_up_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device float* y_tilde [[buffer(5)]],
    constant FitqMoeGuParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.inter2 >> 4u;
    uint nt_k = p.D >> 4u;
    if (ti >= nt_n || slot >= p.T * p.K_top || tid_v.x >= 32u) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if ((lane & 1u) == 0u) y_tilde[ulong(slot) * ulong(p.inter2) + (ti << 4u) + (lane >> 1u)] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    device const float* xm = x_rot + ulong(tok) * ulong(p.D);
    float acc = FitqDynamicTrellisDecoder::gemv_tile16_acc_dyn(xm, gu_streams + d.gu_streams_off, ti * nt_k, nt_k, d.gu_code_id, d.gu_centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        y_tilde[ulong(slot) * ulong(p.inter2) + row] = acc * d.gu_unit * float(gu_srow[d.gu_srow_off + row]);
    }
}

kernel void fitq_qwen4_moe_gu_unrot_swiglu_rot_f32(
    device const float* gu_tilde [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_osigns [[buffer(3)]],
    device const uint* dn_isigns [[buffer(4)]],
    device float* act_rot [[buffer(5)]],
    constant FitqMoeMidParams& p [[buffer(6)]],
    threadgroup float* sbuf [[threadgroup(0)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (slot >= p.slots) return;
    uint inter = p.inter;
    uint inter2 = inter * 2u;
    int eid = topk_ids[slot];
    device float* dst = act_rot + ulong(slot) * ulong(inter);
    if (eid < 0) {
        for (uint i = tid; i < inter; i += tpg) dst[i] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* src = gu_tilde + ulong(slot) * ulong(inter2);
    for (uint i = tid; i < inter2; i += tpg) sbuf[i] = src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint B_out = p.gu_rot_out;
    if (B_out > 1u) {
        uint n_blk = inter2 / B_out;
        float inv_sqrt = rsqrt(float(B_out));
        for (uint b = 0u; b < n_blk; ++b) {
            qs_fwht_tg(sbuf + b * B_out, B_out, tid, tpg, lane);
        }
        device const uint* os = gu_osigns + d.gu_osigns_off;
        for (uint i = tid; i < inter2; i += tpg) {
            float v = sbuf[i] * inv_sqrt;
            if (((os[i >> 5u] >> (i & 31u)) & 1u) != 0u) v = -v;
            sbuf[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const uint* is = dn_isigns + d.dn_isigns_off;
    for (uint i = tid; i < inter; i += tpg) {
        float g = sbuf[i];
        float u = sbuf[inter + i];
        float a = (g / (1.0f + exp(-g))) * u;
        if (p.dn_rot_in > 1u && (((is[i >> 5u] >> (i & 31u)) & 1u) != 0u)) a = -a;
        sbuf[i] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint B_in = p.dn_rot_in;
    if (B_in > 1u) {
        uint n_blk = inter / B_in;
        float inv_sqrt = rsqrt(float(B_in));
        for (uint b = 0u; b < n_blk; ++b) {
            qs_fwht_tg(sbuf + b * B_in, B_in, tid, tpg, lane);
        }
        for (uint i = tid; i < inter; i += tpg) dst[i] = sbuf[i] * inv_sqrt;
    } else {
        for (uint i = tid; i < inter; i += tpg) dst[i] = sbuf[i];
    }
}

kernel void fitq_qwen4_moe_down_f32(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* dn_streams [[buffer(3)]],
    device const half* dn_srow [[buffer(4)]],
    device float* dn_tilde [[buffer(5)]],
    constant FitqMoeDnParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.D >> 4u;
    uint nt_k = p.inter >> 4u;
    if (ti >= nt_n || slot >= p.slots || tid_v.x >= 32u) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if ((lane & 1u) == 0u) dn_tilde[ulong(slot) * ulong(p.D) + (ti << 4u) + (lane >> 1u)] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* xm = act_rot + ulong(slot) * ulong(p.inter);
    float acc = FitqDynamicTrellisDecoder::gemv_tile16_acc_dyn(xm, dn_streams + d.dn_streams_off, ti * nt_k, nt_k, d.dn_code_id, d.dn_centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        dn_tilde[ulong(slot) * ulong(p.D) + row] = acc * d.dn_unit * float(dn_srow[d.dn_srow_off + row]);
    }
}

kernel void fitq_qwen4_moe_down_unrot_reduce_bf16(
    device const float* dn_tilde [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device const FitqExpertDesc* descs [[buffer(3)]],
    device const uint* dn_osigns [[buffer(4)]],
    device bfloat* out_bf [[buffer(5)]],
    constant FitqMoeRedParams& p [[buffer(6)]],
    threadgroup float* smem [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint blk_idx = tg_pos.x;
    uint tok = tg_pos.y;
    uint B = p.dn_rot_out;
    uint base = blk_idx * B;
    if (tok >= p.T || base >= p.D) return;
    threadgroup float* sbuf = smem;
    threadgroup float* acc = smem + B;
    for (uint i = tid; i < B; i += tpg) acc[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sqrt = (B > 1u) ? rsqrt(float(B)) : 1.0f;
    for (uint k = 0u; k < p.K_top; ++k) {
        uint slot = tok * p.K_top + k;
        int eid = topk_ids[slot];
        if (eid < 0) continue;
        float wt = topk_w[slot];
        FitqExpertDesc d = descs[uint(eid)];
        device const float* src = dn_tilde + ulong(slot) * ulong(p.D) + base;
        for (uint i = tid; i < B; i += tpg) sbuf[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qs_fwht_tg(sbuf, B, tid, tpg, lane);
        device const uint* os = dn_osigns + d.dn_osigns_off;
        for (uint i = tid; i < B; i += tpg) {
            float v = sbuf[i] * inv_sqrt;
            if (B > 1u) {
                uint gidx = base + i;
                if (((os[gidx >> 5u] >> (gidx & 31u)) & 1u) != 0u) v = -v;
            }
            acc[i] += wt * v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device bfloat* dst = out_bf + ulong(tok) * ulong(p.D) + base;
    for (uint i = tid; i < B; i += tpg) {
        dst[i] = bfloat(acc[i]);
    }
}

kernel void fitq_qwen4_moe_fused_gu_swiglu_rot_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device const uint* gu_osigns [[buffer(5)]],
    device const uint* dn_isigns [[buffer(6)]],
    device float* act_rot [[buffer(7)]],
    constant FitqMoeFusedGuParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk_in = tg_pos.x;
    uint slot = tg_pos.y;
    if (slot >= p.T * p.K_top || blk_in * p.dn_rot_in >= p.inter) return;
    int eid = topk_ids[slot];
    device float* dst = act_rot + ulong(slot) * ulong(p.inter);
    if (eid < 0) {
        uint base = blk_in * p.dn_rot_in;
        for (uint i = tid; i < p.dn_rot_in; i += 256u) dst[base + i] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    threadgroup float s_tmp[128];
    threadgroup float s_act[512];
    QuantMoE<FitqDynamicTrellisDecoder>::fused_gate_up_swiglu_rot_f32(
        x_rot + ulong(tok) * ulong(p.D),
        gu_streams + d.gu_streams_off,
        gu_srow + d.gu_srow_off,
        gu_osigns + d.gu_osigns_off,
        dn_isigns + d.dn_isigns_off,
        dst,
        d.gu_code_id,
        d.gu_unit,
        d.gu_centre,
        p.D,
        p.inter,
        p.gu_rot_out,
        p.dn_rot_in,
        blk_in,
        tid,
        sg_id,
        lane,
        s_tmp,
        s_act);
}

kernel void fitq_qwen4_moe_gu_unrot128_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device const uint* gu_osigns [[buffer(5)]],
    device float* gu_out [[buffer(6)]],
    constant FitqMoeFusedGuParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint slot = tg_pos.y;
    uint inter2 = p.inter * 2u;
    if (slot >= p.T * p.K_top || (blk128 << 7u) >= inter2) return;
    int eid = topk_ids[slot];
    device float* dst = gu_out + ulong(slot) * ulong(inter2);
    if (eid < 0) {
        if (sg_id == 0u) {
            *reinterpret_cast<device float4*>(dst + (blk128 << 7u) + (lane << 2u)) = float4(0.0f);
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    threadgroup float s_yh[128];
    QuantMoE<FitqDynamicTrellisDecoder>::gate_up_unrot128_f32(
        x_rot + ulong(tok) * ulong(p.D),
        gu_streams + d.gu_streams_off,
        gu_srow + d.gu_srow_off,
        gu_osigns + d.gu_osigns_off,
        dst,
        d.gu_code_id,
        d.gu_unit,
        d.gu_centre,
        p.D,
        p.gu_rot_out,
        blk128,
        sg_id,
        lane,
        s_yh);
}

kernel void fitq_qwen4_moe_swiglu_rot_only_f32(
    device const float* gu_unrot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* dn_isigns [[buffer(3)]],
    device float* act_rot [[buffer(4)]],
    constant FitqMoeMidParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk_in = tg_pos.x;
    uint slot = tg_pos.y;
    uint B_in = p.dn_rot_in;
    if (slot >= p.slots || blk_in * B_in >= p.inter) return;
    int eid = topk_ids[slot];
    uint base = blk_in * B_in;
    device float* dst = act_rot + ulong(slot) * ulong(p.inter) + base;
    if (eid < 0) {
        for (uint i = tid; i < B_in; i += 64u) dst[i] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* src = gu_unrot + ulong(slot) * ulong(p.inter * 2u);
    device const uint* is = dn_isigns + d.dn_isigns_off;
    threadgroup float sbuf[512];
    for (uint i = tid; i < B_in; i += 64u) {
        uint idx = base + i;
        float g = src[idx];
        float u = src[p.inter + idx];
        float a = (g / (1.0f + exp(-g))) * u;
        if (B_in > 1u && (((is[idx >> 5u] >> (idx & 31u)) & 1u) != 0u)) a = -a;
        sbuf[i] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (B_in > 1u) {
        qs_fwht_tg(sbuf, B_in, tid, 64u, lane);
        float inv_sqrt = rsqrt(float(B_in));
        for (uint i = tid; i < B_in; i += 64u) dst[i] = sbuf[i] * inv_sqrt;
    } else {
        for (uint i = tid; i < B_in; i += 64u) dst[i] = sbuf[i];
    }
}

kernel void fitq_qwen4_moe_fused_dn_unrot_reduce_bf16(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device const FitqExpertDesc* descs [[buffer(3)]],
    device const uint* dn_streams [[buffer(4)]],
    device const half* dn_srow [[buffer(5)]],
    device const uint* dn_osigns [[buffer(6)]],
    device bfloat* out_bf [[buffer(7)]],
    constant FitqMoeFusedDnParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint tok = tg_pos.y;
    if (tok >= p.T || (blk128 << 7u) >= p.D) return;
    uint nt_k = p.inter >> 4u;
    uint ti = (blk128 << 3u) + sg_id;
    threadgroup float s_yh[128];
    float4 acc_out = float4(0.0f);

    for (uint k = 0u; k < p.K_top; ++k) {
        uint slot = tok * p.K_top + k;
        int eid = topk_ids[slot];
        if (eid < 0) continue;
        FitqExpertDesc d = descs[uint(eid)];
        device const float* xm = act_rot + ulong(slot) * ulong(p.inter);
        float acc = FitqDynamicTrellisDecoder::gemv_tile16_acc_dyn(xm, dn_streams + d.dn_streams_off, ti * nt_k, nt_k, d.dn_code_id, d.dn_centre, lane);
        if ((lane & 1u) == 0u) {
            uint lr = lane >> 1u;
            uint row = (ti << 4u) + lr;
            s_yh[(sg_id << 4u) + lr] = acc * d.dn_unit * float(dn_srow[d.dn_srow_off + row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            float4 outv;
            uint n0 = (blk128 << 7u) + local_off;
            if (p.dn_rot_out == 128u) {
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                outv = qs_apply_sign4(float4(v0, v1, v2, v3), dn_osigns + d.dn_osigns_off, n0);
            } else {
                outv = float4(v0, v1, v2, v3);
            }
            acc_out += topk_w[slot] * outv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_id == 0u) {
        uint n0 = (blk128 << 7u) + (lane << 2u);
        *reinterpret_cast<device bfloat4*>(out_bf + ulong(tok) * ulong(p.D) + n0) = bfloat4(acc_out);
    }
}

kernel void fitq_qwen4_moe_dn_unrot128_weighted_f32(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device const FitqExpertDesc* descs [[buffer(3)]],
    device const uint* dn_streams [[buffer(4)]],
    device const half* dn_srow [[buffer(5)]],
    device const uint* dn_osigns [[buffer(6)]],
    device float* dn_out [[buffer(7)]],
    constant FitqMoeFusedDnParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint slot = tg_pos.y;
    if (slot >= p.T * p.K_top || (blk128 << 7u) >= p.D) return;
    int eid = topk_ids[slot];
    device float* dst = dn_out + ulong(slot) * ulong(p.D);
    if (eid < 0) {
        if (sg_id == 0u) {
            *reinterpret_cast<device float4*>(dst + (blk128 << 7u) + (lane << 2u)) = float4(0.0f);
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    threadgroup float s_yh[128];
    QuantMoE<FitqDynamicTrellisDecoder>::down_unrot128_weighted_f32(
        act_rot + ulong(slot) * ulong(p.inter),
        dn_streams + d.dn_streams_off,
        dn_srow + d.dn_srow_off,
        dn_osigns + d.dn_osigns_off,
        dst,
        d.dn_code_id,
        d.dn_unit,
        d.dn_centre,
        topk_w[slot],
        p.inter,
        p.dn_rot_out,
        blk128,
        sg_id,
        lane,
        s_yh);
}

kernel void fitq_qwen4_moe_reduce_only_bf16(
    device const float* dn_weighted [[buffer(0)]],
    device bfloat* out_bf [[buffer(1)]],
    constant FitqMoeRedParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c4 = gid.x << 2u;
    uint tok = gid.y;
    if (tok >= p.T || c4 >= p.D) return;
    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.K_top; ++k) {
        uint slot = tok * p.K_top + k;
        acc += *reinterpret_cast<device const float4*>(dn_weighted + ulong(slot) * ulong(p.D) + c4);
    }
    *reinterpret_cast<device bfloat4*>(out_bf + ulong(tok) * ulong(p.D) + c4) = bfloat4(acc);
}

struct Fitq2RotOutParams {
    uint M;
    uint D;
    uint block;
    uint has_signs;
    uint out_fp32;
    float clamp_relu2_scale;
};

struct Fitq2NcMoeParams {
    uint T;
    uint K_top;
    uint N;
    uint K;
    uint rot_out;
    uint has_out_signs;
    float clamp_relu2_scale;
};

template <uint CodeIdx>
inline void fitq2_decode_tile_lane_impl(device const uint* tw, device uchar* dst_tile, uint lane) {
    typename Fitq2TrellisDecoder<CodeIdx>::Regs regs;
    Fitq2TrellisDecoder<CodeIdx>::load_regs(tw, lane, regs);
    auto ctx = Fitq2TrellisDecoder<CodeIdx>::make_ctx(lane);
    uint r0 = 0u, r1 = 0u;
    Fitq2TrellisDecoder<CodeIdx>::decode_pair(regs, ctx, r0, r1);
    device uchar* dst = dst_tile + (lane << 3u);
    dst[0] = uchar(r0 & 0xFFu);
    dst[1] = uchar((r0 >> 8u) & 0xFFu);
    dst[2] = uchar((r0 >> 16u) & 0xFFu);
    dst[3] = uchar((r0 >> 24u) & 0xFFu);
    dst[4] = uchar(r1 & 0xFFu);
    dst[5] = uchar((r1 >> 8u) & 0xFFu);
    dst[6] = uchar((r1 >> 16u) & 0xFFu);
    dst[7] = uchar((r1 >> 24u) & 0xFFu);
}

kernel void fitq2_decode_tile_u8(
    device const uint* streams [[buffer(0)]],
    device uchar* out_q [[buffer(1)]],
    constant FitqDecodeParams& p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg_id >= p.n_tiles) return;
    device const uint* tw = streams + ulong(tg_id) * ulong(p.W);
    device uchar* dst = out_q + ulong(tg_id) * 256ul;
    switch (p.code_id) {
        case 0u:  fitq2_decode_tile_lane_impl<0u>(tw, dst, lane); break;
        case 1u:  fitq2_decode_tile_lane_impl<1u>(tw, dst, lane); break;
        case 2u:  fitq2_decode_tile_lane_impl<2u>(tw, dst, lane); break;
        case 3u:  fitq2_decode_tile_lane_impl<3u>(tw, dst, lane); break;
        case 4u:  fitq2_decode_tile_lane_impl<4u>(tw, dst, lane); break;
        case 5u:  fitq2_decode_tile_lane_impl<5u>(tw, dst, lane); break;
        case 6u:  fitq2_decode_tile_lane_impl<6u>(tw, dst, lane); break;
        case 7u:  fitq2_decode_tile_lane_impl<7u>(tw, dst, lane); break;
        case 8u:  fitq2_decode_tile_lane_impl<8u>(tw, dst, lane); break;
        case 9u:  fitq2_decode_tile_lane_impl<9u>(tw, dst, lane); break;
        case 10u: fitq2_decode_tile_lane_impl<10u>(tw, dst, lane); break;
        case 11u: fitq2_decode_tile_lane_impl<11u>(tw, dst, lane); break;
        case 12u: fitq2_decode_tile_lane_impl<12u>(tw, dst, lane); break;
        case 13u: fitq2_decode_tile_lane_impl<13u>(tw, dst, lane); break;
        default:  fitq2_decode_tile_lane_impl<14u>(tw, dst, lane); break;
    }
}

kernel void fitq2_packed_gemv_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n || tid >= 32u) return;
    float acc = 0.0f;
    if (kFitq2CodeIdx == 0u) acc = QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 1u) acc = QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 2u) acc = QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 3u) acc = QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 4u) acc = QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 5u) acc = QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 6u) acc = QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 7u) acc = QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 8u) acc = QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 9u) acc = QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 10u) acc = QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 11u) acc = QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 12u) acc = QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else if (kFitq2CodeIdx == 13u) acc = QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    else acc = QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::gemv_tile16_acc_ti(x_rot, streams, ti, nt_n, nt_k, p.centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        y_tilde[row] = acc * p.unit * float(s_row[row]);
    }
}

kernel void fitq2_packed_gemv_splitk4_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n) return;
    threadgroup float s_part[64];
    if (kFitq2CodeIdx == 0u) QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 1u) QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 2u) QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 3u) QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 4u) QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 5u) QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 6u) QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 7u) QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 8u) QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 9u) QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 10u) QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 11u) QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 12u) QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 13u) QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::gemv_tile16_splitk4(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
}

kernel void fitq2_packed_gemv_splitk8_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n) return;
    threadgroup float s_part[128];
    if (kFitq2CodeIdx == 0u) QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 1u) QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 2u) QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 3u) QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 4u) QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 5u) QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 6u) QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 7u) QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 8u) QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 9u) QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 10u) QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 11u) QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 12u) QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 13u) QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::gemv_tile16_splitk8(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
}

kernel void fitq2_packed_gemv_splitk16_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n) return;
    threadgroup float s_part[256];
    if (kFitq2CodeIdx == 0u) QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 1u) QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 2u) QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 3u) QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 4u) QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 5u) QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 6u) QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 7u) QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 8u) QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 9u) QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 10u) QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 11u) QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 12u) QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else if (kFitq2CodeIdx == 13u) QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
    else QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::gemv_tile16_splitk16(x_rot, streams, s_row, y_tilde, ti, nt_k, p.unit, p.centre, sg_id, lane, s_part, nt_n);
}

kernel void fitq2_packed_gemv_rot128_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device const uint* out_signs [[buffer(3)]],
    device bfloat* y_bf [[buffer(4)]],
    device float* y_f32 [[buffer(5)]],
    constant FitqPackedRotParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint m = tg_pos.y;
    if ((blk128 << 7u) >= p.N || m >= p.M) return;
    threadgroup float s_yh[128];
    device const float* xm = x_rot + ulong(m) * ulong(p.K);
    device bfloat* dst_bf = y_bf + ulong(m) * ulong(p.N);
    device float* dst_f32 = y_f32 + ulong(m) * ulong(p.N);
    if (kFitq2CodeIdx == 0u) QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 1u) QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 2u) QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 3u) QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 4u) QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 5u) QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 6u) QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 7u) QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 8u) QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 9u) QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 10u) QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 11u) QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 12u) QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else if (kFitq2CodeIdx == 13u) QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
    else QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::gemv_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_yh);
}

kernel void fitq2_packed_gemv_splitk2_rot128_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device const uint* out_signs [[buffer(3)]],
    device bfloat* y_bf [[buffer(4)]],
    device float* y_f32 [[buffer(5)]],
    constant FitqPackedRotParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint m = tg_pos.y;
    if ((blk128 << 7u) >= p.N || m >= p.M) return;
    threadgroup float s_part[256];
    device const float* xm = x_rot + ulong(m) * ulong(p.K);
    device bfloat* dst_bf = y_bf + ulong(m) * ulong(p.N);
    device float* dst_f32 = y_f32 + ulong(m) * ulong(p.N);
    if (kFitq2CodeIdx == 0u) QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 1u) QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 2u) QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 3u) QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 4u) QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 5u) QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 6u) QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 7u) QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 8u) QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 9u) QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 10u) QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 11u) QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 12u) QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else if (kFitq2CodeIdx == 13u) QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
    else QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::gemv_splitk2_rot128(xm, streams, s_row, out_signs, dst_bf, dst_f32, p.N, p.K, p.unit, p.centre, p.has_out_signs, p.out_fp32, blk128, sg_id, lane, s_part);
}

struct Fitq2DequantParams {
    uint n0;
    uint chunk_n;
    uint N;
    uint K;
    uint code_id;
    float unit;
    float centre;
};

struct Fitq2GemmHalfParams {
    uint M;
    uint N;
    uint K;
    uint n0;
    uint chunk_n;
    float unit;
};

kernel void fitq2_dequant_half_sc(
    device const uint* streams [[buffer(0)]],
    device const half* s_row [[buffer(1)]],
    device half* w_half [[buffer(2)]],
    constant Fitq2DequantParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)s_row;
    uint local_ti = tg_pos.x;
    uint tj = tg_pos.y;
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    uint ti = (p.n0 >> 4u) + local_ti;
    if ((local_ti << 4u) >= p.chunk_n || ti >= nt_n || tj >= nt_k) return;
    if (kFitq2CodeIdx == 0u) QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 1u) QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 2u) QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 3u) QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 4u) QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 5u) QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 6u) QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 7u) QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 8u) QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 9u) QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 10u) QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 11u) QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 12u) QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else if (kFitq2CodeIdx == 13u) QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
    else QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::dequant_tile16_half(streams, w_half, ti, local_ti, tj, nt_n, nt_k, p.K, p.centre, lane);
}

kernel void fitq2_gemm_f32_half_mpp(
    device const float* x_rot [[buffer(0)]],
    device const half* w_half [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant Fitq2GemmHalfParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]])
{
    uint local_n0 = tg_pos.x * 64u;
    uint m0 = tg_pos.y * 32u;
    if (local_n0 >= p.chunk_n || m0 >= p.M) return;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];

#if __METAL_VERSION__ >= 400
    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }
#else
    threadgroup float sC[32 * 64];
    simdgroup_float8x8 acc[2][4];
    for (uint ri = 0u; ri < 2u; ++ri) {
        for (uint ci = 0u; ci < 4u; ++ci) {
            acc[ri][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
#endif

    uint a_r = tid >> 2u;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gm = m0 + a_r;
        uint gk = k0 + a_c;
        threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
        if (gm < p.M && gk < p.K) {
            device const float4* xp = reinterpret_cast<device const float4*>(x_rot + ulong(gm) * ulong(p.K) + ulong(gk));
            da[0] = half4(xp[0]);
            da[1] = half4(xp[1]);
            da[2] = half4(xp[2]);
            da[3] = half4(xp[3]);
        } else {
            da[0] = half4(0.0h);
            da[1] = half4(0.0h);
            da[2] = half4(0.0h);
            da[3] = half4(0.0h);
        }

        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint ln = local_n0 + br;
            threadgroup half4* db = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
            if (ln < p.chunk_n && b_gk < p.K) {
                device const half4* wp = reinterpret_cast<device const half4*>(w_half + ulong(ln) * ulong(p.K) + ulong(b_gk));
                db[0] = wp[0];
                db[1] = wp[1];
                db[2] = wp[2];
                db[3] = wp[3];
            } else {
                db[0] = half4(0.0h);
                db[1] = half4(0.0h);
                db[2] = half4(0.0h);
                db[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
        op.run(tA, tB, cOut);
#else
        uint sg_r = (sg_id >> 1u) * 16u;
        uint sg_c = (sg_id & 1u) * 32u;
        for (uint ks = 0u; ks < 64u; ks += 8u) {
            simdgroup_half8x8 a0, a1;
            simdgroup_load(a0, sA + (sg_r + 0u) * 64u + ks, 64u);
            simdgroup_load(a1, sA + (sg_r + 8u) * 64u + ks, 64u);
            for (uint ci = 0u; ci < 4u; ++ci) {
                simdgroup_half8x8 b0;
                simdgroup_load(b0, sB + (sg_c + ci * 8u) * 64u + ks, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][ci], a0, b0, acc[0][ci]);
                simdgroup_multiply_accumulate(acc[1][ci], a1, b0, acc[1][ci]);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if __METAL_VERSION__ >= 400
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint ln = local_n0 + uint(idx[0]);
            uint gm = m0 + uint(idx[1]);
            if (gm < p.M && ln < p.chunk_n) {
                uint gn = p.n0 + ln;
                y_tilde[ulong(gm) * ulong(p.N) + ulong(gn)] = cOut[i] * p.unit * float(s_row[gn]);
            }
        }
    }
#else
    uint sg_r = (sg_id >> 1u) * 16u;
    uint sg_c = (sg_id & 1u) * 32u;
    for (uint ci = 0u; ci < 4u; ++ci) {
        simdgroup_store(acc[0][ci], sC + (sg_r + 0u) * 64u + sg_c + ci * 8u, 64u);
        simdgroup_store(acc[1][ci], sC + (sg_r + 8u) * 64u + sg_c + ci * 8u, 64u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        uint mr = idx >> 6u;
        uint nc = idx & 63u;
        uint gm = m0 + mr;
        uint ln = local_n0 + nc;
        if (gm < p.M && ln < p.chunk_n) {
            uint gn = p.n0 + ln;
            y_tilde[ulong(gm) * ulong(p.N) + ulong(gn)] = sC[idx] * p.unit * float(s_row[gn]);
        }
    }
#endif
}

kernel void fitq2_packed_gemm_mpp_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 64];
    threadgroup float sC[32 * 64];
    if (kFitq2CodeIdx == 0u) QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 1u) QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 2u) QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 3u) QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 4u) QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 5u) QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 6u) QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 7u) QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 8u) QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 9u) QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 10u) QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 11u) QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 12u) QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else if (kFitq2CodeIdx == 13u) QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
    else QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::gemm_mpp_f32(x_rot, streams, s_row, y_tilde, p.M, p.N, p.K, p.unit, p.centre, tg_pos, tid, sg_id, lane, sA, sB, sC);
}

kernel void fitq2_packed_gemm_f32(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint m = tg_pos.y;
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n || m >= p.M || tid_v.x >= 32u) return;
    device const float* xm = x_rot + ulong(m) * ulong(p.K);
    float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_ti_dyn(xm, streams, ti, nt_n, nt_k, p.code_id, p.centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        y_tilde[ulong(m) * ulong(p.N) + ulong(row)] = acc * p.unit * float(s_row[row]);
    }
}

kernel void fitq2_fwht_rot_f32_out(
    device const float* x [[buffer(0)]],
    device const uint* sign_bits [[buffer(1)]],
    device bfloat* y_bf [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant Fitq2RotOutParams& p [[buffer(4)]],
    threadgroup float* sbuf [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint blk_idx = tg_pos.x;
    uint m = tg_pos.y;
    uint B = p.block;
    uint base = blk_idx * B;
    if (m >= p.M || base >= p.D || B > 8192u) return;
    ulong off = ulong(m) * ulong(p.D) + ulong(base);
    if (B <= 1u) {
        uint count = p.D - base;
        for (uint i = tid; i < count; i += tpg) {
            float v = x[off + i];
            if (p.has_signs != 0u) {
                uint idx = base + i;
                if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
            }
            if (p.clamp_relu2_scale > 0.0f) v = qs_clamped_relu2(v, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) y_f32[off + i] = v;
            else y_bf[off + i] = bfloat(v);
        }
        return;
    }
    if (B == 128u && tpg == 32u) {
        uint local_off = lane << 2u;
        float4 xv = *reinterpret_cast<device const float4*>(x + off + local_off);
        float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
        qs_fwht128_f4(v0, v1, v2, v3, lane);
        float4 outv = float4(v0, v1, v2, v3);
        if (p.has_signs != 0u) {
            outv = qs_apply_sign4(outv, sign_bits, base + local_off);
        }
        if (p.clamp_relu2_scale > 0.0f) {
            outv.x = qs_clamped_relu2(outv.x, p.clamp_relu2_scale);
            outv.y = qs_clamped_relu2(outv.y, p.clamp_relu2_scale);
            outv.z = qs_clamped_relu2(outv.z, p.clamp_relu2_scale);
            outv.w = qs_clamped_relu2(outv.w, p.clamp_relu2_scale);
        }
        if (p.out_fp32 != 0u) {
            *reinterpret_cast<device float4*>(y_f32 + off + local_off) = outv;
        } else {
            *reinterpret_cast<device bfloat4*>(y_bf + off + local_off) = bfloat4(outv);
        }
        return;
    }
    for (uint i = tid; i < B; i += tpg) {
        sbuf[i] = x[off + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qs_fwht_tg(sbuf, B, tid, tpg, lane);
    float inv_sqrt = rsqrt(float(B));
    for (uint i = tid; i < B; i += tpg) {
        float v = sbuf[i] * inv_sqrt;
        if (p.has_signs != 0u) {
            uint idx = base + i;
            if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
        }
        if (p.clamp_relu2_scale > 0.0f) v = qs_clamped_relu2(v, p.clamp_relu2_scale);
        if (p.out_fp32 != 0u) y_f32[off + i] = v;
        else y_bf[off + i] = bfloat(v);
    }
}

kernel void fitq2_qwen4_moe_gate_up_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device float* y_tilde [[buffer(5)]],
    constant FitqMoeGuParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.inter2 >> 4u;
    uint nt_k = p.D >> 4u;
    if (ti >= nt_n || slot >= p.T * p.K_top || tid_v.x >= 32u) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if ((lane & 1u) == 0u) y_tilde[ulong(slot) * ulong(p.inter2) + (ti << 4u) + (lane >> 1u)] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    device const float* xm = x_rot + ulong(tok) * ulong(p.D);
    float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_ti_dyn(xm, gu_streams + d.gu_streams_off, ti, nt_n, nt_k, d.gu_code_id, d.gu_centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        y_tilde[ulong(slot) * ulong(p.inter2) + row] = acc * d.gu_unit * float(gu_srow[d.gu_srow_off + row]);
    }
}

kernel void fitq2_qwen4_moe_down_f32(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* dn_streams [[buffer(3)]],
    device const half* dn_srow [[buffer(4)]],
    device float* dn_tilde [[buffer(5)]],
    constant FitqMoeDnParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.D >> 4u;
    uint nt_k = p.inter >> 4u;
    if (ti >= nt_n || slot >= p.slots || tid_v.x >= 32u) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if ((lane & 1u) == 0u) dn_tilde[ulong(slot) * ulong(p.D) + (ti << 4u) + (lane >> 1u)] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* xm = act_rot + ulong(slot) * ulong(p.inter);
    float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_ti_dyn(xm, dn_streams + d.dn_streams_off, ti, nt_n, nt_k, d.dn_code_id, d.dn_centre, lane);
    if ((lane & 1u) == 0u) {
        uint row = (ti << 4u) + (lane >> 1u);
        dn_tilde[ulong(slot) * ulong(p.D) + row] = acc * d.dn_unit * float(dn_srow[d.dn_srow_off + row]);
    }
}

kernel void fitq2_qwen4_moe_fused_gu_swiglu_rot_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device const uint* gu_osigns [[buffer(5)]],
    device const uint* dn_isigns [[buffer(6)]],
    device float* act_rot [[buffer(7)]],
    constant FitqMoeFusedGuParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk_in = tg_pos.x;
    uint slot = tg_pos.y;
    if (slot >= p.T * p.K_top || blk_in * p.dn_rot_in >= p.inter) return;
    int eid = topk_ids[slot];
    device float* dst = act_rot + ulong(slot) * ulong(p.inter);
    if (eid < 0) {
        uint base = blk_in * p.dn_rot_in;
        for (uint i = tid; i < p.dn_rot_in; i += 256u) dst[base + i] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    threadgroup float s_tmp[128];
    threadgroup float s_act[512];
    QuantMoE<Fitq2DynamicTrellisDecoder, true>::fused_gate_up_swiglu_rot_f32(
        x_rot + ulong(tok) * ulong(p.D),
        gu_streams + d.gu_streams_off,
        gu_srow + d.gu_srow_off,
        gu_osigns + d.gu_osigns_off,
        dn_isigns + d.dn_isigns_off,
        dst,
        d.gu_code_id,
        d.gu_unit,
        d.gu_centre,
        p.D,
        p.inter,
        p.gu_rot_out,
        p.dn_rot_in,
        blk_in,
        tid,
        sg_id,
        lane,
        s_tmp,
        s_act);
}

kernel void fitq2_qwen4_moe_gu_unrot128_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device const uint* gu_osigns [[buffer(5)]],
    device float* gu_out [[buffer(6)]],
    constant FitqMoeFusedGuParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint slot = tg_pos.y;
    uint inter2 = p.inter * 2u;
    if (slot >= p.T * p.K_top || (blk128 << 7u) >= inter2) return;
    int eid = topk_ids[slot];
    device float* dst = gu_out + ulong(slot) * ulong(inter2);
    if (eid < 0) {
        if (sg_id == 0u) {
            *reinterpret_cast<device float4*>(dst + (blk128 << 7u) + (lane << 2u)) = float4(0.0f);
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    threadgroup float s_yh[128];
    QuantMoE<Fitq2DynamicTrellisDecoder, true>::gate_up_unrot128_f32(
        x_rot + ulong(tok) * ulong(p.D),
        gu_streams + d.gu_streams_off,
        gu_srow + d.gu_srow_off,
        gu_osigns + d.gu_osigns_off,
        dst,
        d.gu_code_id,
        d.gu_unit,
        d.gu_centre,
        p.D,
        p.gu_rot_out,
        blk128,
        sg_id,
        lane,
        s_yh,
        inter2 >> 4u);
}

kernel void fitq2_qwen4_moe_fused_dn_unrot_reduce_bf16(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device const FitqExpertDesc* descs [[buffer(3)]],
    device const uint* dn_streams [[buffer(4)]],
    device const half* dn_srow [[buffer(5)]],
    device const uint* dn_osigns [[buffer(6)]],
    device bfloat* out_bf [[buffer(7)]],
    constant FitqMoeFusedDnParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint tok = tg_pos.y;
    if (tok >= p.T || (blk128 << 7u) >= p.D) return;
    uint nt_n = p.D >> 4u;
    uint nt_k = p.inter >> 4u;
    uint ti = (blk128 << 3u) + sg_id;
    threadgroup float s_yh[128];
    float4 acc_out = float4(0.0f);

    for (uint k = 0u; k < p.K_top; ++k) {
        uint slot = tok * p.K_top + k;
        int eid = topk_ids[slot];
        if (eid < 0) continue;
        FitqExpertDesc d = descs[uint(eid)];
        device const float* xm = act_rot + ulong(slot) * ulong(p.inter);
        float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_ti_dyn(xm, dn_streams + d.dn_streams_off, ti, nt_n, nt_k, d.dn_code_id, d.dn_centre, lane);
        if ((lane & 1u) == 0u) {
            uint lr = lane >> 1u;
            uint row = (ti << 4u) + lr;
            s_yh[(sg_id << 4u) + lr] = acc * d.dn_unit * float(dn_srow[d.dn_srow_off + row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            float4 outv;
            uint n0 = (blk128 << 7u) + local_off;
            if (p.dn_rot_out == 128u) {
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                outv = qs_apply_sign4(float4(v0, v1, v2, v3), dn_osigns + d.dn_osigns_off, n0);
            } else {
                outv = float4(v0, v1, v2, v3);
            }
            acc_out += topk_w[slot] * outv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_id == 0u) {
        uint n0 = (blk128 << 7u) + (lane << 2u);
        *reinterpret_cast<device bfloat4*>(out_bf + ulong(tok) * ulong(p.D) + n0) = bfloat4(acc_out);
    }
}

kernel void fitq2_qwen4_moe_dn_unrot128_weighted_f32(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device const FitqExpertDesc* descs [[buffer(3)]],
    device const uint* dn_streams [[buffer(4)]],
    device const half* dn_srow [[buffer(5)]],
    device const uint* dn_osigns [[buffer(6)]],
    device float* dn_out [[buffer(7)]],
    constant FitqMoeFusedDnParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint slot = tg_pos.y;
    if (slot >= p.T * p.K_top || (blk128 << 7u) >= p.D) return;
    int eid = topk_ids[slot];
    device float* dst = dn_out + ulong(slot) * ulong(p.D);
    if (eid < 0) {
        if (sg_id == 0u) {
            *reinterpret_cast<device float4*>(dst + (blk128 << 7u) + (lane << 2u)) = float4(0.0f);
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    threadgroup float s_yh[128];
    QuantMoE<Fitq2DynamicTrellisDecoder, true>::down_unrot128_weighted_f32(
        act_rot + ulong(slot) * ulong(p.inter),
        dn_streams + d.dn_streams_off,
        dn_srow + d.dn_srow_off,
        dn_osigns + d.dn_osigns_off,
        dst,
        d.dn_code_id,
        d.dn_unit,
        d.dn_centre,
        topk_w[slot],
        p.inter,
        p.dn_rot_out,
        blk128,
        sg_id,
        lane,
        s_yh,
        p.D >> 4u);
}

kernel void fitq2_qwen4_moe_gu_splitk4_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device float* y_tilde [[buffer(5)]],
    constant FitqMoeGuParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.inter2 >> 4u;
    uint nt_k = p.D >> 4u;
    if (ti >= nt_n || slot >= p.T * p.K_top) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if (sg_id == 0u && lane < 16u) {
            y_tilde[ulong(slot) * ulong(p.inter2) + (ti << 4u) + lane] = 0.0f;
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    device const float* xm = x_rot + ulong(tok) * ulong(p.D);
    uint chunk = (nt_k + 3u) >> 2u;
    uint t0 = sg_id * chunk;
    uint t1 = min(t0 + chunk, nt_k);
    float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_range_ti_qwen4(
        xm, gu_streams + d.gu_streams_off, ti, nt_n, nt_k, t0, t1, d.gu_code_id, d.gu_centre, lane);
    threadgroup float s_part[64];
    if ((lane & 1u) == 0u) {
        s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < 16u) {
        float sum = s_part[lane] + s_part[16u + lane] + s_part[32u + lane] + s_part[48u + lane];
        uint row = (ti << 4u) + lane;
        y_tilde[ulong(slot) * ulong(p.inter2) + row] = sum * d.gu_unit * float(gu_srow[d.gu_srow_off + row]);
    }
}

kernel void fitq2_qwen4_moe_dn_splitk2_f32(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* dn_streams [[buffer(3)]],
    device const half* dn_srow [[buffer(4)]],
    device float* dn_tilde [[buffer(5)]],
    constant FitqMoeDnParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.D >> 4u;
    uint nt_k = p.inter >> 4u;
    if (ti >= nt_n || slot >= p.slots) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if (sg_id == 0u && lane < 16u) {
            dn_tilde[ulong(slot) * ulong(p.D) + (ti << 4u) + lane] = 0.0f;
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* xm = act_rot + ulong(slot) * ulong(p.inter);
    uint chunk = (nt_k + 1u) >> 1u;
    uint t0 = sg_id * chunk;
    uint t1 = min(t0 + chunk, nt_k);
    float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_range_ti_qwen4(
        xm, dn_streams + d.dn_streams_off, ti, nt_n, nt_k, t0, t1, d.dn_code_id, d.dn_centre, lane);
    threadgroup float s_part[32];
    if ((lane & 1u) == 0u) {
        s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < 16u) {
        float sum = s_part[lane] + s_part[16u + lane];
        uint row = (ti << 4u) + lane;
        dn_tilde[ulong(slot) * ulong(p.D) + row] = sum * d.dn_unit * float(dn_srow[d.dn_srow_off + row]);
    }
}

struct Fitq2MoeGroupedParams {
    uint T;
    uint K_top;
    uint E;
    uint K_in;
    uint N_out;
};

template <bool IsGateUp, bool Only5Code = false>
inline void fitq2_qwen4_moe_grouped_mpp64_impl(
    device const float* x_rot,
    device const uint* expert_off,
    device const uint* expert_cnt,
    device const int* sorted_tk,
    device const FitqExpertDesc* descs,
    device const uint* streams,
    device const half* s_row,
    device float* y_tilde,
    constant Fitq2MoeGroupedParams& p,
    uint2 tg_pos,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup half* sA,
    threadgroup half* sB,
    threadgroup uint* s_tk,
    threadgroup float* sC)
{
    (void)sC;
    uint e = tg_pos.x;
    if (e >= p.E) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tg_pos.y * 64u;
    if (n0 >= p.N_out) return;

    FitqExpertDesc d = descs[e];
    uint code_id = IsGateUp ? d.gu_code_id : d.dn_code_id;
    float unit = IsGateUp ? d.gu_unit : d.dn_unit;
    float centre = IsGateUp ? d.gu_centre : d.dn_centre;
    device const uint* e_streams = streams + (IsGateUp ? d.gu_streams_off : d.dn_streams_off);
    device const half* e_srow = s_row + (IsGateUp ? d.gu_srow_off : d.dn_srow_off);

    uint nt_n = p.N_out >> 4u;
    uint nt_k = p.K_in >> 4u;
    uint lr = lane >> 1u;
    uint kc_base = (lane & 1u) << 3u;
    uint ti = (n0 >> 4u) + sg_id;
    uint nb = sg_id << 4u;
    half4 c4h = half4(half(centre));

#if __METAL_VERSION__ >= 400
    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
#endif

    uint a_r = tid >> 2u;
    uint a_c = (tid & 3u) * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) {
            s_tk[tid] = uint(sorted_tk[off + m0 + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
        }
#else
        simdgroup_float8x8 acc[2][4];
        for (uint ri = 0u; ri < 2u; ++ri) {
            for (uint ci = 0u; ci < 4u; ++ci) {
                acc[ri][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
#endif

        for (uint k0 = 0u; k0 < p.K_in; k0 += 64u) {
            threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
            uint gk = k0 + a_c;
            if (a_r < m_cnt && gk < p.K_in) {
                uint row_idx = IsGateUp ? (s_tk[a_r] / p.K_top) : s_tk[a_r];
                device const float4* xp = reinterpret_cast<device const float4*>(x_rot + ulong(row_idx) * ulong(p.K_in) + ulong(gk));
                da[0] = half4(xp[0]);
                da[1] = half4(xp[1]);
                da[2] = half4(xp[2]);
                da[3] = half4(xp[3]);
            } else {
                da[0] = half4(0.0h);
                da[1] = half4(0.0h);
                da[2] = half4(0.0h);
                da[3] = half4(0.0h);
            }

            uint col = nb + lr;
            for (uint ksub = 0u; ksub < 4u; ++ksub) {
                uint tj = (k0 >> 4u) + ksub;
                uint kr = (ksub << 4u) + kc_base;
                threadgroup half4* db = reinterpret_cast<threadgroup half4*>(sB + col * 64u + kr);
                if (ti < nt_n && tj < nt_k) {
                    ulong tile_idx = ulong(tj) * ulong(nt_n) + ulong(ti);
                    uint r0, r1;
                    if (Only5Code) {
                        Fitq2DynamicTrellisDecoder::decode_pair_tile_5code(e_streams, tile_idx, code_id, lane, r0, r1);
                    } else {
                        Fitq2DynamicTrellisDecoder::decode_pair_tile_dyn(e_streams, tile_idx, code_id, lane, r0, r1);
                    }
                    db[0] = half4(as_type<uchar4>(r0)) - c4h;
                    db[1] = half4(as_type<uchar4>(r1)) - c4h;
                } else {
                    db[0] = half4(0.0h);
                    db[1] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
            op.run(tA, tB, cOut);
#else
            uint sg_r = (sg_id >> 1u) * 16u;
            uint sg_c = (sg_id & 1u) * 32u;
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, sA + (sg_r + 0u) * 64u + ks, 64u);
                simdgroup_load(a1, sA + (sg_r + 8u) * 64u + ks, 64u);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_half8x8 b0;
                    simdgroup_load(b0, sB + (sg_c + ci * 8u) * 64u + ks, 64u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][ci], a0, b0, acc[0][ci]);
                    simdgroup_multiply_accumulate(acc[1][ci], a1, b0, acc[1][ci]);
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#if __METAL_VERSION__ >= 400
        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto idx = cOut.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.N_out) {
                    y_tilde[ulong(s_tk[lm]) * ulong(p.N_out) + ulong(gn)] = cOut[i] * unit * float(e_srow[gn]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        uint sg_r = (sg_id >> 1u) * 16u;
        uint sg_c = (sg_id & 1u) * 32u;
        for (uint ci = 0u; ci < 4u; ++ci) {
            simdgroup_store(acc[0][ci], sC + (sg_r + 0u) * 64u + sg_c + ci * 8u, 64u);
            simdgroup_store(acc[1][ci], sC + (sg_r + 8u) * 64u + sg_c + ci * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint lm = idx >> 6u;
            uint nc = idx & 63u;
            uint gn = n0 + nc;
            if (lm < m_cnt && gn < p.N_out) {
                y_tilde[ulong(s_tk[lm]) * ulong(p.N_out) + ulong(gn)] = sC[idx] * unit * float(e_srow[gn]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }
}

kernel void fitq2_qwen4_moe_grouped_gu_mpp64_f32(
    device const float* x_rot [[buffer(0)]],
    device const uint* expert_off [[buffer(1)]],
    device const uint* expert_cnt [[buffer(2)]],
    device const int* sorted_tk [[buffer(3)]],
    device const FitqExpertDesc* descs [[buffer(4)]],
    device const uint* gu_streams [[buffer(5)]],
    device const half* gu_srow [[buffer(6)]],
    device float* gu_tilde [[buffer(7)]],
    constant Fitq2MoeGroupedParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];
#if __METAL_VERSION__ < 400
    threadgroup float sC[32 * 64];
#else
    threadgroup float sC[1];
#endif
    fitq2_qwen4_moe_grouped_mpp64_impl<true>(
        x_rot, expert_off, expert_cnt, sorted_tk, descs, gu_streams, gu_srow, gu_tilde, p, tg_pos, tid, sg_id, lane, sA, sB, s_tk, sC);
}

kernel void fitq2_qwen4_moe_grouped_dn_mpp64_f32(
    device const float* act_rot [[buffer(0)]],
    device const uint* expert_off [[buffer(1)]],
    device const uint* expert_cnt [[buffer(2)]],
    device const int* sorted_tk [[buffer(3)]],
    device const FitqExpertDesc* descs [[buffer(4)]],
    device const uint* dn_streams [[buffer(5)]],
    device const half* dn_srow [[buffer(6)]],
    device float* dn_tilde [[buffer(7)]],
    constant Fitq2MoeGroupedParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];
#if __METAL_VERSION__ < 400
    threadgroup float sC[32 * 64];
#else
    threadgroup float sC[1];
#endif
    fitq2_qwen4_moe_grouped_mpp64_impl<false, false>(
        act_rot, expert_off, expert_cnt, sorted_tk, descs, dn_streams, dn_srow, dn_tilde, p, tg_pos, tid, sg_id, lane, sA, sB, s_tk, sC);
}

kernel void fitq2_qwen4_moe_gu_splitk4_5code_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device float* y_tilde [[buffer(5)]],
    constant FitqMoeGuParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.inter2 >> 4u;
    uint nt_k = p.D >> 4u;
    if (ti >= nt_n || slot >= p.T * p.K_top) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if (sg_id == 0u && lane < 16u) {
            y_tilde[ulong(slot) * ulong(p.inter2) + (ti << 4u) + lane] = 0.0f;
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    device const float* xm = x_rot + ulong(tok) * ulong(p.D);
    uint chunk = (nt_k + 3u) >> 2u;
    uint t0 = sg_id * chunk;
    uint t1 = min(t0 + chunk, nt_k);
    float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_range_ti_5code(
        xm, gu_streams + d.gu_streams_off, ti, nt_n, nt_k, t0, t1, d.gu_code_id, d.gu_centre, lane);
    threadgroup float s_part[64];
    if ((lane & 1u) == 0u) {
        s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < 16u) {
        float sum = s_part[lane] + s_part[16u + lane] + s_part[32u + lane] + s_part[48u + lane];
        uint row = (ti << 4u) + lane;
        y_tilde[ulong(slot) * ulong(p.inter2) + row] = sum * d.gu_unit * float(gu_srow[d.gu_srow_off + row]);
    }
}

kernel void fitq2_qwen4_moe_dn_splitk2_5code_f32(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* dn_streams [[buffer(3)]],
    device const half* dn_srow [[buffer(4)]],
    device float* dn_tilde [[buffer(5)]],
    constant FitqMoeDnParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.D >> 4u;
    uint nt_k = p.inter >> 4u;
    if (ti >= nt_n || slot >= p.slots) return;
    int eid = topk_ids[slot];
    if (eid < 0) {
        if (sg_id == 0u && lane < 16u) {
            dn_tilde[ulong(slot) * ulong(p.D) + (ti << 4u) + lane] = 0.0f;
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* xm = act_rot + ulong(slot) * ulong(p.inter);
    uint chunk = (nt_k + 1u) >> 1u;
    uint t0 = sg_id * chunk;
    uint t1 = min(t0 + chunk, nt_k);
    float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_range_ti_5code(
        xm, dn_streams + d.dn_streams_off, ti, nt_n, nt_k, t0, t1, d.dn_code_id, d.dn_centre, lane);
    threadgroup float s_part[32];
    if ((lane & 1u) == 0u) {
        s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < 16u) {
        float sum = s_part[lane] + s_part[16u + lane];
        uint row = (ti << 4u) + lane;
        dn_tilde[ulong(slot) * ulong(p.D) + row] = sum * d.dn_unit * float(dn_srow[d.dn_srow_off + row]);
    }
}

kernel void fitq2_qwen4_moe_grouped_gu_mpp64_5code_f32(
    device const float* x_rot [[buffer(0)]],
    device const uint* expert_off [[buffer(1)]],
    device const uint* expert_cnt [[buffer(2)]],
    device const int* sorted_tk [[buffer(3)]],
    device const FitqExpertDesc* descs [[buffer(4)]],
    device const uint* gu_streams [[buffer(5)]],
    device const half* gu_srow [[buffer(6)]],
    device float* gu_tilde [[buffer(7)]],
    constant Fitq2MoeGroupedParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];
#if __METAL_VERSION__ < 400
    threadgroup float sC[32 * 64];
#else
    threadgroup float sC[1];
#endif
    fitq2_qwen4_moe_grouped_mpp64_impl<true, true>(
        x_rot, expert_off, expert_cnt, sorted_tk, descs, gu_streams, gu_srow, gu_tilde, p, tg_pos, tid, sg_id, lane, sA, sB, s_tk, sC);
}

kernel void fitq2_qwen4_moe_grouped_dn_mpp64_5code_f32(
    device const float* act_rot [[buffer(0)]],
    device const uint* expert_off [[buffer(1)]],
    device const uint* expert_cnt [[buffer(2)]],
    device const int* sorted_tk [[buffer(3)]],
    device const FitqExpertDesc* descs [[buffer(4)]],
    device const uint* dn_streams [[buffer(5)]],
    device const half* dn_srow [[buffer(6)]],
    device float* dn_tilde [[buffer(7)]],
    constant Fitq2MoeGroupedParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];
#if __METAL_VERSION__ < 400
    threadgroup float sC[32 * 64];
#else
    threadgroup float sC[1];
#endif
    fitq2_qwen4_moe_grouped_mpp64_impl<false, true>(
        act_rot, expert_off, expert_cnt, sorted_tk, descs, dn_streams, dn_srow, dn_tilde, p, tg_pos, tid, sg_id, lane, sA, sB, s_tk, sC);
}

struct Fitq2SharedMidParams {
    uint inter;
    uint has_g_osigns;
    uint has_u_osigns;
    uint has_dn_isigns;
};

kernel void fitq2_shared_mid_rot128_f32(
    device const float* gu_tilde [[buffer(0)]],
    device const uint* g_osigns [[buffer(1)]],
    device const uint* u_osigns [[buffer(2)]],
    device const uint* dn_isigns [[buffer(3)]],
    device float* act_rot [[buffer(4)]],
    constant Fitq2SharedMidParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint inter = p.inter;
    uint inter2 = inter << 1u;
    threadgroup float sbuf[1024];
    uint n_blk = inter2 >> 7u;
    for (uint b = sg_id; b < n_blk; b += 8u) {
        uint off = (b << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<device const float4*>(gu_tilde + off);
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        qs_fwht128_f4(v0, v1, v2, v3, lane);
        float4 outv = float4(v0, v1, v2, v3);
        if (off < inter) {
            if (p.has_g_osigns != 0u) outv = qs_apply_sign4(outv, g_osigns, off);
        } else {
            if (p.has_u_osigns != 0u) outv = qs_apply_sign4(outv, u_osigns, off - inter);
        }
        *reinterpret_cast<threadgroup float4*>(sbuf + off) = outv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < inter; i += 256u) {
        float g = sbuf[i];
        float u = sbuf[inter + i];
        float a = (g / (1.0f + exp(-g))) * u;
        if (p.has_dn_isigns != 0u && (((dn_isigns[i >> 5u] >> (i & 31u)) & 1u) != 0u)) a = -a;
        sbuf[i] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_in = inter >> 7u;
    for (uint b = sg_id; b < n_in; b += 8u) {
        uint off = (b << 7u) + (lane << 2u);
        float4 v = *reinterpret_cast<threadgroup float4*>(sbuf + off);
        float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
        qs_fwht128_f4(v0, v1, v2, v3, lane);
        *reinterpret_cast<device float4*>(act_rot + off) = float4(v0, v1, v2, v3);
    }
}

kernel void fitq2_nc_moe_w1_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* w1_streams [[buffer(3)]],
    device const half* w1_srow [[buffer(4)]],
    device const uint* w1_osigns [[buffer(5)]],
    device bfloat* out_bf [[buffer(6)]],
    constant Fitq2NcMoeParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint slot = tg_pos.y;
    if (slot >= p.T * p.K_top || (blk128 << 7u) >= p.N) return;
    int eid = topk_ids[slot];
    device bfloat* dst = out_bf + ulong(slot) * ulong(p.N);
    if (eid < 0) {
        if (sg_id == 0u) {
            uint n0 = (blk128 << 7u) + (lane << 2u);
            if (n0 < p.N) {
                *reinterpret_cast<device bfloat4*>(dst + n0) = bfloat4(float4(0.0f));
            }
        }
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    uint ti = (blk128 << 3u) + sg_id;
    threadgroup float s_yh[128];
    float acc = 0.0f;
    if (ti < nt_n) {
        acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_ti_dyn(
            x_rot + ulong(tok) * ulong(p.K), w1_streams + d.gu_streams_off, ti, nt_n, nt_k, d.gu_code_id, d.gu_centre, lane);
    }
    if ((lane & 1u) == 0u) {
        uint lr = lane >> 1u;
        uint row = (ti << 4u) + lr;
        s_yh[(sg_id << 4u) + lr] = (ti < nt_n) ? (acc * d.gu_unit * float(w1_srow[d.gu_srow_off + row])) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        uint local_off = lane << 2u;
        uint n0 = (blk128 << 7u) + local_off;
        float v0 = s_yh[local_off + 0u];
        float v1 = s_yh[local_off + 1u];
        float v2 = s_yh[local_off + 2u];
        float v3 = s_yh[local_off + 3u];
        float4 outv;
        if (p.rot_out == 128u) {
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            outv = float4(v0, v1, v2, v3);
            if (p.has_out_signs != 0u && n0 < p.N) {
                outv = qs_apply_sign4(outv, w1_osigns + d.gu_osigns_off, n0);
            }
        } else {
            outv = float4(v0, v1, v2, v3);
        }
        if (n0 < p.N) {
            outv.x = qs_clamped_relu2(outv.x, p.clamp_relu2_scale);
            outv.y = qs_clamped_relu2(outv.y, p.clamp_relu2_scale);
            outv.z = qs_clamped_relu2(outv.z, p.clamp_relu2_scale);
            outv.w = qs_clamped_relu2(outv.w, p.clamp_relu2_scale);
            *reinterpret_cast<device bfloat4*>(dst + n0) = bfloat4(outv);
        }
    }
}

kernel void fitq2_nc_moe_w2_f32(
    device const float* act_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device const FitqExpertDesc* descs [[buffer(3)]],
    device const uint* w2_streams [[buffer(4)]],
    device const half* w2_srow [[buffer(5)]],
    device const uint* w2_osigns [[buffer(6)]],
    device bfloat* out_bf [[buffer(7)]],
    constant Fitq2NcMoeParams& p [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk128 = tg_pos.x;
    uint tok = tg_pos.y;
    if (tok >= p.T || (blk128 << 7u) >= p.N) return;
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    uint ti = (blk128 << 3u) + sg_id;
    threadgroup float s_yh[128];
    float4 acc_out = float4(0.0f);

    for (uint k = 0u; k < p.K_top; ++k) {
        uint slot = tok * p.K_top + k;
        int eid = topk_ids[slot];
        if (eid < 0) continue;
        FitqExpertDesc d = descs[uint(eid)];
        float acc = 0.0f;
        if (ti < nt_n) {
            acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_ti_dyn(
                act_rot + ulong(slot) * ulong(p.K), w2_streams + d.dn_streams_off, ti, nt_n, nt_k, d.dn_code_id, d.dn_centre, lane);
        }
        if ((lane & 1u) == 0u) {
            uint lr = lane >> 1u;
            uint row = (ti << 4u) + lr;
            s_yh[(sg_id << 4u) + lr] = (ti < nt_n) ? (acc * d.dn_unit * float(w2_srow[d.dn_srow_off + row])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            uint n0 = (blk128 << 7u) + local_off;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            float4 outv;
            if (p.rot_out == 128u) {
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                outv = float4(v0, v1, v2, v3);
                if (p.has_out_signs != 0u && n0 < p.N) {
                    outv = qs_apply_sign4(outv, w2_osigns + d.dn_osigns_off, n0);
                }
            } else {
                outv = float4(v0, v1, v2, v3);
            }
            acc_out += topk_w[slot] * outv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_id == 0u) {
        uint n0 = (blk128 << 7u) + (lane << 2u);
        if (n0 < p.N) {
            *reinterpret_cast<device bfloat4*>(out_bf + ulong(tok) * ulong(p.N) + n0) = bfloat4(acc_out);
        }
    }
}

kernel void fitq2_nc_moe_slot_rot_in_bf16_to_f32(
    device const bfloat* x [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* sign_bits [[buffer(3)]],
    device float* y [[buffer(4)]],
    constant FitqRotParams& p [[buffer(5)]],
    threadgroup float* sbuf [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint blk_idx = tg_pos.x;
    uint slot = tg_pos.y;
    uint B = p.block;
    uint base = blk_idx * B;
    if (slot >= p.M || base >= p.D || B > 8192u) return;
    device const bfloat* xrow = x + ulong(slot) * ulong(p.D) + base;
    device float* yrow = y + ulong(slot) * ulong(p.D) + base;
    int eid = topk_ids[slot];
    if (eid < 0) {
        for (uint i = tid; i < B; i += tpg) yrow[i] = 0.0f;
        return;
    }
    device const uint* sb = sign_bits + descs[uint(eid)].dn_isigns_off;
    if (B <= 1u) {
        uint count = p.D - base;
        for (uint i = tid; i < count; i += tpg) {
            float v = float(xrow[i]);
            if (p.has_signs != 0u) {
                uint idx = base + i;
                if (((sb[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
            }
            yrow[i] = v;
        }
        return;
    }
    for (uint i = tid; i < B; i += tpg) {
        float v = float(xrow[i]);
        if (p.has_signs != 0u) {
            uint idx = base + i;
            if (((sb[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
        }
        sbuf[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qs_fwht_tg(sbuf, B, tid, tpg, lane);
    float inv_sqrt = rsqrt(float(B));
    for (uint i = tid; i < B; i += tpg) {
        yrow[i] = sbuf[i] * inv_sqrt;
    }
}
