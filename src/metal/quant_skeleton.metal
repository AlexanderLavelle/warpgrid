#ifndef WARPGRID_METAL_QUANT_SKELETON_METAL
#define WARPGRID_METAL_QUANT_SKELETON_METAL

#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

constant float kQsInvSqrt128 = 0.08838834764831845f;

inline void qs_fwht128_f4(thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float p0 = simd_shuffle_xor(v0, ushort(s));
        float p1 = simd_shuffle_xor(v1, ushort(s));
        float p2 = simd_shuffle_xor(v2, ushort(s));
        float p3 = simd_shuffle_xor(v3, ushort(s));
        bool neg = (lane & s) != 0u;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kQsInvSqrt128;
    v1 *= kQsInvSqrt128;
    v2 *= kQsInvSqrt128;
    v3 *= kQsInvSqrt128;
}

inline void qs_fwht128_unscaled_f4(thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float p0 = simd_shuffle_xor(v0, ushort(s));
        float p1 = simd_shuffle_xor(v1, ushort(s));
        float p2 = simd_shuffle_xor(v2, ushort(s));
        float p3 = simd_shuffle_xor(v3, ushort(s));
        bool neg = (lane & s) != 0u;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
}

inline void qs_fwht64_f2(thread float& v0, thread float& v1, uint lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    v0 = a0;
    v1 = a1;
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float p0 = simd_shuffle_xor(v0, ushort(s));
        float p1 = simd_shuffle_xor(v1, ushort(s));
        bool neg = (lane & s) != 0u;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
    }
}

inline void qs_fwht_tg(threadgroup float* sbuf, uint B, uint tid, uint tpg, uint lane) {
    if (B <= 1u) return;
    if (B >= 128u && (tpg & 31u) == 0u) {
        uint sg_id = tid >> 5u;
        uint n_sg = tpg >> 5u;
        uint n_blk128 = B >> 7u;
        for (uint b = sg_id; b < n_blk128; b += n_sg) {
            uint off = (b << 7u) + (lane << 2u);
            float v0 = sbuf[off + 0u];
            float v1 = sbuf[off + 1u];
            float v2 = sbuf[off + 2u];
            float v3 = sbuf[off + 3u];
            qs_fwht128_unscaled_f4(v0, v1, v2, v3, lane);
            sbuf[off + 0u] = v0;
            sbuf[off + 1u] = v1;
            sbuf[off + 2u] = v2;
            sbuf[off + 3u] = v3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_b = B >> 1u;
        for (uint h = 128u; h < B; h <<= 1u) {
            uint mask = h - 1u;
            for (uint pair = tid; pair < half_b; pair += tpg) {
                uint j = ((pair & ~mask) << 1u) | (pair & mask);
                float a = sbuf[j];
                float bval = sbuf[j + h];
                sbuf[j] = a + bval;
                sbuf[j + h] = a - bval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint half_b = B >> 1u;
        for (uint h = 1u; h < B; h <<= 1u) {
            uint mask = h - 1u;
            for (uint pair = tid; pair < half_b; pair += tpg) {
                uint j = ((pair & ~mask) << 1u) | (pair & mask);
                float a = sbuf[j];
                float bval = sbuf[j + h];
                sbuf[j] = a + bval;
                sbuf[j + h] = a - bval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

inline float4 qs_apply_sign4(float4 v, device const uint* signs, uint base_idx) {
    uint w = signs[base_idx >> 5u];
    uint sh = base_idx & 31u;
    uint bits = (w >> sh) & 0xFu;
    v.x = (bits & 1u) ? -v.x : v.x;
    v.y = (bits & 2u) ? -v.y : v.y;
    v.z = (bits & 4u) ? -v.z : v.z;
    v.w = (bits & 8u) ? -v.w : v.w;
    return v;
}

template <typename TileDecoder, bool InputMajor = false>
struct QuantLinearTile16 {
    static inline float gemv_tile16_acc_strided(
        device const float* xm,
        device const uint* base_streams,
        ulong start_tile,
        ulong tile_stride,
        uint tj_start,
        uint tj_end,
        float centre,
        uint lane)
    {
        if (tj_start >= tj_end) return 0.0f;
        uint half_k = lane & 1u;
        uint k_off = half_k << 3u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        float4 c4 = float4(centre);
        float acc = 0.0f;
        ulong word_stride = tile_stride * ulong(TileDecoder::kTileWords);
        device const uint* tw = base_streams + start_tile * ulong(TileDecoder::kTileWords);
        typename TileDecoder::Regs cur_regs;
        TileDecoder::load_regs(tw, lane, cur_regs);
        for (uint tj = tj_start; tj + 1u < tj_end; ++tj) {
            typename TileDecoder::Regs next_regs;
            TileDecoder::load_regs(tw + word_stride, lane, next_regs);
            uint r0, r1;
            TileDecoder::decode_pair(cur_regs, ctx, r0, r1);
            uint xoff = (tj << 4u) + k_off;
            float4 x0 = *reinterpret_cast<device const float4*>(xm + xoff);
            float4 x1 = *reinterpret_cast<device const float4*>(xm + xoff + 4u);
            float4 q0 = float4(as_type<uchar4>(r0)) - c4;
            float4 q1 = float4(as_type<uchar4>(r1)) - c4;
            acc += dot(q0, x0) + dot(q1, x1);
            cur_regs = next_regs;
            tw += word_stride;
        }
        {
            uint r0, r1;
            TileDecoder::decode_pair(cur_regs, ctx, r0, r1);
            uint xoff = ((tj_end - 1u) << 4u) + k_off;
            float4 x0 = *reinterpret_cast<device const float4*>(xm + xoff);
            float4 x1 = *reinterpret_cast<device const float4*>(xm + xoff + 4u);
            float4 q0 = float4(as_type<uchar4>(r0)) - c4;
            float4 q1 = float4(as_type<uchar4>(r1)) - c4;
            acc += dot(q0, x0) + dot(q1, x1);
        }
        acc += simd_shuffle_xor(acc, ushort(1));
        return acc;
    }

    static inline float gemv_tile16_acc_range(
        device const float* xm,
        device const uint* base_streams,
        uint tile_base,
        uint tj_start,
        uint tj_end,
        float centre,
        uint lane)
    {
        return gemv_tile16_acc_strided(xm, base_streams, ulong(tile_base + tj_start), 1ul, tj_start, tj_end, centre, lane);
    }

    static inline float gemv_tile16_acc_range_ti(
        device const float* xm,
        device const uint* base_streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        uint tj_start,
        uint tj_end,
        float centre,
        uint lane)
    {
        if (InputMajor) {
            return gemv_tile16_acc_strided(xm, base_streams, ulong(tj_start) * ulong(nt_n) + ulong(ti), ulong(nt_n), tj_start, tj_end, centre, lane);
        }
        return gemv_tile16_acc_strided(xm, base_streams, ulong(ti) * ulong(nt_k) + ulong(tj_start), 1ul, tj_start, tj_end, centre, lane);
    }

    static inline float gemv_tile16_acc(
        device const float* xm,
        device const uint* base_streams,
        uint tile_base,
        uint nt_k,
        float centre,
        uint lane)
    {
        return gemv_tile16_acc_range(xm, base_streams, tile_base, 0u, nt_k, centre, lane);
    }

    static inline float gemv_tile16_acc_ti(
        device const float* xm,
        device const uint* base_streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        float centre,
        uint lane)
    {
        return gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, 0u, nt_k, centre, lane);
    }

    static inline void gemv_tile16_splitk4(
        device const float* xm,
        device const uint* base_streams,
        device const half* s_row,
        device float* y_tilde,
        uint ti,
        uint nt_k,
        float unit,
        float centre,
        uint sg_id,
        uint lane,
        threadgroup float* s_part,
        uint nt_n = 0u)
    {
        uint chunk = (nt_k + 3u) >> 2u;
        uint t0 = sg_id * chunk;
        uint t1 = min(t0 + chunk, nt_k);
        float acc = gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
        if ((lane & 1u) == 0u) {
            s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u && lane < 16u) {
            float sum = s_part[lane] + s_part[16u + lane] + s_part[32u + lane] + s_part[48u + lane];
            uint row = (ti << 4u) + lane;
            y_tilde[row] = sum * unit * float(s_row[row]);
        }
    }

    static inline void gemv_tile16_splitk8(
        device const float* xm,
        device const uint* base_streams,
        device const half* s_row,
        device float* y_tilde,
        uint ti,
        uint nt_k,
        float unit,
        float centre,
        uint sg_id,
        uint lane,
        threadgroup float* s_part,
        uint nt_n = 0u)
    {
        uint chunk = (nt_k + 7u) >> 3u;
        uint t0 = sg_id * chunk;
        uint t1 = min(t0 + chunk, nt_k);
        float acc = gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
        if ((lane & 1u) == 0u) {
            s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u && lane < 16u) {
            float sum = s_part[lane] + s_part[16u + lane] + s_part[32u + lane] + s_part[48u + lane]
                      + s_part[64u + lane] + s_part[80u + lane] + s_part[96u + lane] + s_part[112u + lane];
            uint row = (ti << 4u) + lane;
            y_tilde[row] = sum * unit * float(s_row[row]);
        }
    }

    static inline void gemv_rot128(
        device const float* xm,
        device const uint* streams,
        device const half* s_row,
        device const uint* out_signs,
        device bfloat* y_bf,
        device float* y_f32,
        uint N,
        uint K,
        float unit,
        float centre,
        uint has_out_signs,
        uint out_fp32,
        uint blk128,
        uint sg_id,
        uint lane,
        threadgroup float* s_yh)
    {
        uint nt_n = N >> 4u;
        uint nt_k = K >> 4u;
        uint ti = (blk128 << 3u) + sg_id;
        float acc = gemv_tile16_acc_ti(xm, streams, ti, nt_n, nt_k, centre, lane);
        if ((lane & 1u) == 0u) {
            uint lr = lane >> 1u;
            uint row = (ti << 4u) + lr;
            s_yh[(sg_id << 4u) + lr] = acc * unit * float(s_row[row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            float4 outv = float4(v0, v1, v2, v3);
            uint n0 = (blk128 << 7u) + local_off;
            if (has_out_signs != 0u) {
                outv = qs_apply_sign4(outv, out_signs, n0);
            }
            if (out_fp32 != 0u) {
                *reinterpret_cast<device float4*>(y_f32 + n0) = outv;
            } else {
                *reinterpret_cast<device bfloat4*>(y_bf + n0) = bfloat4(outv);
            }
        }
    }

    static inline void gemv_splitk2_rot128(
        device const float* xm,
        device const uint* streams,
        device const half* s_row,
        device const uint* out_signs,
        device bfloat* y_bf,
        device float* y_f32,
        uint N,
        uint K,
        float unit,
        float centre,
        uint has_out_signs,
        uint out_fp32,
        uint blk128,
        uint sg_id,
        uint lane,
        threadgroup float* s_part)
    {
        uint nt_n = N >> 4u;
        uint nt_k = K >> 4u;
        uint tile_local = sg_id & 7u;
        uint k_split = sg_id >> 3u;
        uint ti = (blk128 << 3u) + tile_local;
        uint half_k = (nt_k + 1u) >> 1u;
        uint t0 = k_split * half_k;
        uint t1 = min(t0 + half_k, nt_k);
        float acc = gemv_tile16_acc_range_ti(xm, streams, ti, nt_n, nt_k, t0, t1, centre, lane);
        if ((lane & 1u) == 0u) {
            uint lr = lane >> 1u;
            s_part[(k_split << 7u) + (tile_local << 4u) + lr] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            uint n0 = (blk128 << 7u) + local_off;
            float v0 = (s_part[local_off + 0u] + s_part[128u + local_off + 0u]) * unit * float(s_row[n0 + 0u]);
            float v1 = (s_part[local_off + 1u] + s_part[128u + local_off + 1u]) * unit * float(s_row[n0 + 1u]);
            float v2 = (s_part[local_off + 2u] + s_part[128u + local_off + 2u]) * unit * float(s_row[n0 + 2u]);
            float v3 = (s_part[local_off + 3u] + s_part[128u + local_off + 3u]) * unit * float(s_row[n0 + 3u]);
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            float4 outv = float4(v0, v1, v2, v3);
            if (has_out_signs != 0u) {
                outv = qs_apply_sign4(outv, out_signs, n0);
            }
            if (out_fp32 != 0u) {
                *reinterpret_cast<device float4*>(y_f32 + n0) = outv;
            } else {
                *reinterpret_cast<device bfloat4*>(y_bf + n0) = bfloat4(outv);
            }
        }
    }

    static inline void gemv_tile16_splitk16(
        device const float* xm,
        device const uint* base_streams,
        device const half* s_row,
        device float* y_tilde,
        uint ti,
        uint nt_k,
        float unit,
        float centre,
        uint sg_id,
        uint lane,
        threadgroup float* s_part,
        uint nt_n = 0u)
    {
        uint chunk = (nt_k + 15u) >> 4u;
        uint t0 = sg_id * chunk;
        uint t1 = min(t0 + chunk, nt_k);
        float acc = gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
        if ((lane & 1u) == 0u) {
            s_part[(sg_id << 4u) + (lane >> 1u)] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u && lane < 16u) {
            float sum = 0.0f;
            for (uint s = 0u; s < 16u; ++s) sum += s_part[(s << 4u) + lane];
            uint row = (ti << 4u) + lane;
            y_tilde[row] = sum * unit * float(s_row[row]);
        }
    }

    static inline void dequant_tile16_half(
        device const uint* streams,
        device half* w_half,
        uint ti,
        uint local_ti,
        uint tj,
        uint nt_n,
        uint nt_k,
        uint K,
        float centre,
        uint lane)
    {
        ulong tile_idx = InputMajor ? (ulong(tj) * ulong(nt_n) + ulong(ti)) : (ulong(ti) * ulong(nt_k) + ulong(tj));
        device const uint* tw = streams + tile_idx * ulong(TileDecoder::kTileWords);
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        typename TileDecoder::Regs regs;
        TileDecoder::load_regs(tw, lane, regs);
        uint r0, r1;
        TileDecoder::decode_pair(regs, ctx, r0, r1);
        uint lr = lane >> 1u;
        uint kc = (lane & 1u) << 3u;
        half4 c4 = half4(half(centre));
        half4 h0 = half4(as_type<uchar4>(r0)) - c4;
        half4 h1 = half4(as_type<uchar4>(r1)) - c4;
        ulong dst_off = ulong((local_ti << 4u) + lr) * ulong(K) + ulong((tj << 4u) + kc);
        *reinterpret_cast<device half4*>(w_half + dst_off) = h0;
        *reinterpret_cast<device half4*>(w_half + dst_off + 4u) = h1;
    }

    static inline void gemm_mpp_f32(
        device const float* x_rot,
        device const uint* streams,
        device const half* s_row,
        device float* y_tilde,
        uint M,
        uint N,
        uint K,
        float unit,
        float centre,
        uint2 tg_pos,
        uint tid,
        uint sg_id,
        uint lane,
        threadgroup half* sA,
        threadgroup half* sB,
        threadgroup float* sC)
    {
        uint n0 = tg_pos.x * 64u;
        uint m0 = tg_pos.y * 32u;
        if (n0 >= N || m0 >= M) return;

        uint nt_n = N >> 4u;
        uint nt_k = K >> 4u;
        uint lr = lane >> 1u;
        uint kc_base = (lane & 1u) << 3u;

#if __METAL_VERSION__ >= 400
        auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
        auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sB, extents<int32_t, 64, 32>());
        constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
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

        uint tn_local = sg_id;
        uint ti = (n0 >> 4u) + tn_local;
        uint nb = tn_local << 4u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        half4 c4h = half4(half(centre));

        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            for (uint idx = tid; idx < 32u * 8u; idx += 128u) {
                uint mr = idx >> 3u;
                uint kc = (idx & 7u) << 2u;
                uint gm = m0 + mr;
                uint gk = k0 + kc;
                threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + mr * 32u + kc);
                if (gm < M && gk < K) {
                    float4 xv = *reinterpret_cast<device const float4*>(x_rot + ulong(gm) * ulong(K) + ulong(gk));
                    *da = half4(xv);
                } else {
                    *da = half4(0.0h);
                }
            }

            for (uint ksub = 0u; ksub < 2u; ++ksub) {
                uint tj = (k0 >> 4u) + ksub;
                uint kb = ksub << 4u;
                if (ti < nt_n && tj < nt_k) {
                    ulong tile_idx = InputMajor ? (ulong(tj) * ulong(nt_n) + ulong(ti)) : (ulong(ti) * ulong(nt_k) + ulong(tj));
                    device const uint* tw = streams + tile_idx * ulong(TileDecoder::kTileWords);
                    typename TileDecoder::Regs regs;
                    TileDecoder::load_regs(tw, lane, regs);
                    uint r0, r1;
                    TileDecoder::decode_pair(regs, ctx, r0, r1);
                    uint col = nb + lr;
                    uint kr = kb + kc_base;
                    half4 q0 = half4(as_type<uchar4>(r0)) - c4h;
                    half4 q1 = half4(as_type<uchar4>(r1)) - c4h;
                    sB[(kr + 0u) * 64u + col] = q0.x;
                    sB[(kr + 1u) * 64u + col] = q0.y;
                    sB[(kr + 2u) * 64u + col] = q0.z;
                    sB[(kr + 3u) * 64u + col] = q0.w;
                    sB[(kr + 4u) * 64u + col] = q1.x;
                    sB[(kr + 5u) * 64u + col] = q1.y;
                    sB[(kr + 6u) * 64u + col] = q1.z;
                    sB[(kr + 7u) * 64u + col] = q1.w;
                } else {
                    uint col = nb + lr;
                    uint kr = kb + kc_base;
                    for (uint j = 0u; j < 8u; ++j) sB[(kr + j) * 64u + col] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
            op.run(tA, tB, cOut);
#else
            uint sg_r = (sg_id >> 1u) * 16u;
            uint sg_c = (sg_id & 1u) * 32u;
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, sA + (sg_r + 0u) * 32u + ks, 32u);
                simdgroup_load(a1, sA + (sg_r + 8u) * 32u + ks, 32u);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_half8x8 b0;
                    simdgroup_load(b0, sB + ks * 64u + sg_c + ci * 8u, 64u);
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
                sC[uint(idx[1]) * 64u + uint(idx[0])] = cOut[i];
            }
        }
#else
        uint sg_r = (sg_id >> 1u) * 16u;
        uint sg_c = (sg_id & 1u) * 32u;
        for (uint ri = 0u; ri < 2u; ++ri) {
            for (uint ci = 0u; ci < 4u; ++ci) {
                simdgroup_store(acc[ri][ci], sC + (sg_r + ri * 8u) * 64u + sg_c + ci * 8u, 64u);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 32u * 64u; i += 128u) {
            uint mr = i >> 6u;
            uint nc = i & 63u;
            uint gm = m0 + mr;
            uint gn = n0 + nc;
            if (gm < M && gn < N) {
                y_tilde[ulong(gm) * ulong(N) + ulong(gn)] = sC[i] * unit * float(s_row[gn]);
            }
        }
    }
};

template <typename RowDecoder>
struct QuantLinearRow {
    static inline float dot_row_simd(
        device const float* xm,
        device const uchar* wrow,
        uint K,
        uint lane)
    {
        float acc = 0.0f;
        uint vec_end = K & ~511u;
        uint c = lane << 4u;
        for (; c < vec_end; c += 512u) {
            uint4 w4 = *reinterpret_cast<device const uint4*>(wrow + c);
            acc = RowDecoder::fma16(w4, xm + c, acc);
        }
        if (c < K) {
            if (c + 16u <= K) {
                uint4 w4 = *reinterpret_cast<device const uint4*>(wrow + c);
                acc = RowDecoder::fma16(w4, xm + c, acc);
            } else {
                for (uint j = c; j < K; ++j) {
                    acc = fma(RowDecoder::decode_scalar(wrow[j]), xm[j], acc);
                }
            }
        }
        return simd_sum(acc);
    }

    static inline void gemv_rot128(
        device const float* xm,
        device const uchar* weights,
        device const half* s_row,
        device const uint* out_signs,
        device bfloat* y_bf,
        device float* y_f32,
        uint N,
        uint K,
        uint has_out_signs,
        uint out_fp32,
        uint blk128,
        uint sg_id,
        uint lane,
        threadgroup float* s_yh)
    {
        uint row_base = (blk128 << 7u) + (sg_id << 4u);
        if (K == 256u) {
            uint sub = lane >> 4u;
            uint sub_lane = lane & 15u;
            uint c = sub_lane << 4u;
            device const float* xp = xm + c;
            float4 x0 = *reinterpret_cast<device const float4*>(xp);
            float4 x1 = *reinterpret_cast<device const float4*>(xp + 4u);
            float4 x2 = *reinterpret_cast<device const float4*>(xp + 8u);
            float4 x3 = *reinterpret_cast<device const float4*>(xp + 12u);
            for (uint r = 0u; r < 16u; r += 2u) {
                uint gr = row_base + r + sub;
                uint4 w4 = *reinterpret_cast<device const uint4*>(weights + ulong(gr) * 256ul + ulong(c));
                float a = RowDecoder::fma16_loaded(w4, x0, x1, x2, x3, 0.0f);
                a += simd_shuffle_xor(a, ushort(1));
                a += simd_shuffle_xor(a, ushort(2));
                a += simd_shuffle_xor(a, ushort(4));
                a += simd_shuffle_xor(a, ushort(8));
                if (sub_lane == 0u) {
                    s_yh[(sg_id << 4u) + r + sub] = a * float(s_row[gr]);
                }
            }
        } else {
            for (uint r = 0u; r < 16u; ++r) {
                uint gr = row_base + r;
                float a = dot_row_simd(xm, weights + ulong(gr) * ulong(K), K, lane);
                if (lane == 0u) {
                    s_yh[(sg_id << 4u) + r] = a * float(s_row[gr]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            float4 outv = float4(v0, v1, v2, v3);
            uint n0 = (blk128 << 7u) + local_off;
            if (has_out_signs != 0u) {
                outv = qs_apply_sign4(outv, out_signs, n0);
            }
            if (out_fp32 != 0u) {
                *reinterpret_cast<device float4*>(y_f32 + n0) = outv;
            } else {
                *reinterpret_cast<device bfloat4*>(y_bf + n0) = bfloat4(outv);
            }
        }
    }

    static inline void gemm_mpp_f32(
        device const float* x_rot,
        device const uchar* weights,
        device const half* s_row,
        device float* y_tilde,
        uint M,
        uint N,
        uint K,
        uint2 tg_pos,
        uint tid,
        uint sg_id,
        threadgroup half* sA,
        threadgroup half* sB,
        threadgroup float* sC)
    {
        uint n0 = tg_pos.x * 64u;
        uint m0 = tg_pos.y * 32u;
        if (n0 >= N || m0 >= M) return;

#if __METAL_VERSION__ >= 400
        auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
        auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sB, extents<int32_t, 64, 32>());
        constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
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

        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            for (uint idx = tid; idx < 32u * 8u; idx += 128u) {
                uint mr = idx >> 3u;
                uint kc = (idx & 7u) << 2u;
                uint gm = m0 + mr;
                uint gk = k0 + kc;
                threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + mr * 32u + kc);
                if (gm < M && gk < K) {
                    float4 xv = *reinterpret_cast<device const float4*>(x_rot + ulong(gm) * ulong(K) + ulong(gk));
                    *da = half4(xv);
                } else {
                    *da = half4(0.0h);
                }
            }

            for (uint idx = tid; idx < 64u * 2u; idx += 128u) {
                uint nr = idx >> 1u;
                uint kc = (idx & 1u) << 4u;
                uint gn = n0 + nr;
                uint gk = k0 + kc;
                if (gn < N && gk + 16u <= K) {
                    uint4 w4 = *reinterpret_cast<device const uint4*>(weights + ulong(gn) * ulong(K) + ulong(gk));
                    RowDecoder::unpack16_to_sB(w4, sB, kc, nr);
                } else {
                    for (uint j = 0u; j < 16u; ++j) {
                        sB[(kc + j) * 64u + nr] = (gn < N && gk + j < K) ? half(RowDecoder::decode_scalar(weights[ulong(gn) * ulong(K) + ulong(gk + j)])) : 0.0h;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
            op.run(tA, tB, cOut);
#else
            uint sg_r = (sg_id >> 1u) * 16u;
            uint sg_c = (sg_id & 1u) * 32u;
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, sA + (sg_r + 0u) * 32u + ks, 32u);
                simdgroup_load(a1, sA + (sg_r + 8u) * 32u + ks, 32u);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_half8x8 b0;
                    simdgroup_load(b0, sB + ks * 64u + sg_c + ci * 8u, 64u);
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
                sC[uint(idx[1]) * 64u + uint(idx[0])] = cOut[i];
            }
        }
#else
        uint sg_r = (sg_id >> 1u) * 16u;
        uint sg_c = (sg_id & 1u) * 32u;
        for (uint ri = 0u; ri < 2u; ++ri) {
            for (uint ci = 0u; ci < 4u; ++ci) {
                simdgroup_store(acc[ri][ci], sC + (sg_r + ri * 8u) * 64u + sg_c + ci * 8u, 64u);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 32u * 64u; i += 128u) {
            uint mr = i >> 6u;
            uint nc = i & 63u;
            uint gm = m0 + mr;
            uint gn = n0 + nc;
            if (gm < M && gn < N) {
                y_tilde[ulong(gm) * ulong(N) + ulong(gn)] = sC[i] * float(s_row[gn]);
            }
        }
    }
};

template <typename DynamicDecoder, bool InputMajor>
struct QuantMoEAccDispatch {
    static inline float call(
        device const float* xm,
        device const uint* streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        uint code_id,
        float centre,
        uint lane)
    {
        (void)nt_n;
        return DynamicDecoder::gemv_tile16_acc_dyn(xm, streams, ti * nt_k, nt_k, code_id, centre, lane);
    }
};

template <typename DynamicDecoder>
struct QuantMoEAccDispatch<DynamicDecoder, true> {
    static inline float call(
        device const float* xm,
        device const uint* streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        uint code_id,
        float centre,
        uint lane)
    {
        return DynamicDecoder::gemv_tile16_acc_ti_dyn(xm, streams, ti, nt_n, nt_k, code_id, centre, lane);
    }
};

template <typename DynamicDecoder, bool InputMajor = false>
struct QuantMoE {
    static inline float acc_tile(
        device const float* xm,
        device const uint* streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        uint code_id,
        float centre,
        uint lane)
    {
        return QuantMoEAccDispatch<DynamicDecoder, InputMajor>::call(xm, streams, ti, nt_n, nt_k, code_id, centre, lane);
    }

    static inline void fused_gate_up_swiglu_rot_f32(
        device const float* x_rot,
        device const uint* gu_streams,
        device const half* gu_srow,
        device const uint* gu_osigns,
        device const uint* dn_isigns,
        device float* act_rot,
        uint code_id,
        float unit,
        float centre,
        uint D,
        uint inter,
        uint gu_rot_out,
        uint dn_rot_in,
        uint blk_in,
        uint tid,
        uint sg_id,
        uint lane,
        threadgroup float* s_tmp,
        threadgroup float* s_act)
    {
        uint nt_n = (inter << 1u) >> 4u;
        uint nt_k = D >> 4u;
        uint base_out = blk_in * dn_rot_in;
        uint n_sub128 = dn_rot_in >> 7u;

        for (uint sb = 0u; sb < n_sub128; ++sb) {
            uint g_blk128 = (base_out >> 7u) + sb;
            uint g_ti = (g_blk128 << 3u) + sg_id;
            float acc_g = acc_tile(x_rot, gu_streams, g_ti, nt_n, nt_k, code_id, centre, lane);
            if ((lane & 1u) == 0u) {
                uint lr = lane >> 1u;
                uint row = (g_ti << 4u) + lr;
                s_tmp[(sg_id << 4u) + lr] = acc_g * unit * float(gu_srow[row]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float4 g4 = float4(0.0f);
            if (sg_id == 0u) {
                uint local_off = lane << 2u;
                float v0 = s_tmp[local_off + 0u];
                float v1 = s_tmp[local_off + 1u];
                float v2 = s_tmp[local_off + 2u];
                float v3 = s_tmp[local_off + 3u];
                if (gu_rot_out == 128u) {
                    qs_fwht128_f4(v0, v1, v2, v3, lane);
                    g4 = qs_apply_sign4(float4(v0, v1, v2, v3), gu_osigns, (g_blk128 << 7u) + local_off);
                } else {
                    g4 = float4(v0, v1, v2, v3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint u_blk128 = ((inter + base_out) >> 7u) + sb;
            uint u_ti = (u_blk128 << 3u) + sg_id;
            float acc_u = acc_tile(x_rot, gu_streams, u_ti, nt_n, nt_k, code_id, centre, lane);
            if ((lane & 1u) == 0u) {
                uint lr = lane >> 1u;
                uint row = (u_ti << 4u) + lr;
                s_tmp[(sg_id << 4u) + lr] = acc_u * unit * float(gu_srow[row]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0u) {
                uint local_off = lane << 2u;
                float v0 = s_tmp[local_off + 0u];
                float v1 = s_tmp[local_off + 1u];
                float v2 = s_tmp[local_off + 2u];
                float v3 = s_tmp[local_off + 3u];
                float4 u4;
                if (gu_rot_out == 128u) {
                    qs_fwht128_f4(v0, v1, v2, v3, lane);
                    u4 = qs_apply_sign4(float4(v0, v1, v2, v3), gu_osigns, (u_blk128 << 7u) + local_off);
                } else {
                    u4 = float4(v0, v1, v2, v3);
                }
                float4 act4 = float4(
                    (g4.x / (1.0f + exp(-g4.x))) * u4.x,
                    (g4.y / (1.0f + exp(-g4.y))) * u4.y,
                    (g4.z / (1.0f + exp(-g4.z))) * u4.z,
                    (g4.w / (1.0f + exp(-g4.w))) * u4.w);
                uint gidx = base_out + (sb << 7u) + local_off;
                if (dn_rot_in > 1u) {
                    act4 = qs_apply_sign4(act4, dn_isigns, gidx);
                }
                uint soff = (sb << 7u) + local_off;
                s_act[soff + 0u] = act4.x;
                s_act[soff + 1u] = act4.y;
                s_act[soff + 2u] = act4.z;
                s_act[soff + 3u] = act4.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (dn_rot_in > 1u) {
            qs_fwht_tg(s_act, dn_rot_in, tid, 256u, lane);
            float inv_sqrt = rsqrt(float(dn_rot_in));
            for (uint i = tid; i < dn_rot_in; i += 256u) {
                act_rot[base_out + i] = s_act[i] * inv_sqrt;
            }
        } else {
            for (uint i = tid; i < dn_rot_in; i += 256u) {
                act_rot[base_out + i] = s_act[i];
            }
        }
    }

    static inline void gate_up_unrot128_f32(
        device const float* x_rot,
        device const uint* gu_streams,
        device const half* gu_srow,
        device const uint* gu_osigns,
        device float* gu_out,
        uint code_id,
        float unit,
        float centre,
        uint D,
        uint gu_rot_out,
        uint blk128,
        uint sg_id,
        uint lane,
        threadgroup float* s_yh,
        uint nt_n = 0u)
    {
        uint nt_k = D >> 4u;
        uint ti = (blk128 << 3u) + sg_id;
        float acc = acc_tile(x_rot, gu_streams, ti, nt_n, nt_k, code_id, centre, lane);
        if ((lane & 1u) == 0u) {
            uint lr = lane >> 1u;
            uint row = (ti << 4u) + lr;
            s_yh[(sg_id << 4u) + lr] = acc * unit * float(gu_srow[row]);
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
            if (gu_rot_out == 128u) {
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                outv = qs_apply_sign4(float4(v0, v1, v2, v3), gu_osigns, n0);
            } else {
                outv = float4(v0, v1, v2, v3);
            }
            *reinterpret_cast<device float4*>(gu_out + n0) = outv;
        }
    }

    static inline void down_unrot128_weighted_f32(
        device const float* act_rot,
        device const uint* dn_streams,
        device const half* dn_srow,
        device const uint* dn_osigns,
        device float* dn_out,
        uint code_id,
        float unit,
        float centre,
        float weight,
        uint inter,
        uint dn_rot_out,
        uint blk128,
        uint sg_id,
        uint lane,
        threadgroup float* s_yh,
        uint nt_n = 0u)
    {
        uint nt_k = inter >> 4u;
        uint ti = (blk128 << 3u) + sg_id;
        float acc = acc_tile(act_rot, dn_streams, ti, nt_n, nt_k, code_id, centre, lane);
        if ((lane & 1u) == 0u) {
            uint lr = lane >> 1u;
            uint row = (ti << 4u) + lr;
            s_yh[(sg_id << 4u) + lr] = acc * unit * float(dn_srow[row]);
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
            if (dn_rot_out == 128u) {
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                outv = qs_apply_sign4(float4(v0, v1, v2, v3), dn_osigns, n0);
            } else {
                outv = float4(v0, v1, v2, v3);
            }
            *reinterpret_cast<device float4*>(dn_out + n0) = outv * weight;
        }
    }
};

inline float qs_clamped_relu2(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    if (scale <= 0.0f) return x * x;
    float c = scale * tanh(min(x / scale, 20.0f));
    float cb = float(bfloat(c));
    return cb * cb;
}

template <typename TileDecoder>
struct QuantLinearTile16DualCol {
    static inline void gemv_acc_range_f16(
        device const half* xm,
        device const uint* tbase,
        uint tiles_n,
        uint tn,
        uint tk_start,
        uint tk_end,
        uint lane,
        thread float& acc_lo,
        thread float& acc_hi)
    {
        if (tk_start >= tk_end) return;
        uint r0 = (lane & 3u) << 1u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        ulong row_stride = ulong(tiles_n) * ulong(TileDecoder::kTileWords);
        device const uint* tptr = tbase + (ulong(tk_start) * ulong(tiles_n) + ulong(tn)) * ulong(TileDecoder::kTileWords);
        if (TileDecoder::kPrefetch) {
            typename TileDecoder::Regs cur_regs;
            TileDecoder::load_regs(tptr, lane, cur_regs);

            for (uint tk = tk_start; tk + 1u < tk_end; ++tk) {
                typename TileDecoder::Regs next_regs;
                TileDecoder::load_regs(tptr + row_stride, lane, next_regs);
                uint kbase = tk << 4u;
                half2 x01 = *reinterpret_cast<device const half2*>(xm + kbase + r0);
                half2 x23 = *reinterpret_cast<device const half2*>(xm + kbase + r0 + 8u);
                float4 xv = float4(float(x01.x), float(x01.y), float(x23.x), float(x23.y));
                half4 w_lo, w_hi;
                TileDecoder::decode_pair_half4(cur_regs, ctx, w_lo, w_hi);
                acc_lo += dot(xv, float4(w_lo));
                acc_hi += dot(xv, float4(w_hi));
                cur_regs = next_regs;
                tptr += row_stride;
            }
            {
                uint kbase = (tk_end - 1u) << 4u;
                half2 x01 = *reinterpret_cast<device const half2*>(xm + kbase + r0);
                half2 x23 = *reinterpret_cast<device const half2*>(xm + kbase + r0 + 8u);
                float4 xv = float4(float(x01.x), float(x01.y), float(x23.x), float(x23.y));
                half4 w_lo, w_hi;
                TileDecoder::decode_pair_half4(cur_regs, ctx, w_lo, w_hi);
                acc_lo += dot(xv, float4(w_lo));
                acc_hi += dot(xv, float4(w_hi));
            }
        } else {
            for (uint tk = tk_start; tk < tk_end; ++tk, tptr += row_stride) {
                uint kbase = tk << 4u;
                half2 x01 = *reinterpret_cast<device const half2*>(xm + kbase + r0);
                half2 x23 = *reinterpret_cast<device const half2*>(xm + kbase + r0 + 8u);
                float4 xv = float4(float(x01.x), float(x01.y), float(x23.x), float(x23.y));
                typename TileDecoder::Regs regs;
                TileDecoder::load_regs(tptr, lane, regs);
                half4 w_lo, w_hi;
                TileDecoder::decode_pair_half4(regs, ctx, w_lo, w_hi);
                acc_lo += dot(xv, float4(w_lo));
                acc_hi += dot(xv, float4(w_hi));
            }
        }
    }

    static inline void gemv_rot128_f16_to_f32(
        device const half* xm,
        device const uint* tbase,
        device const half* svh,
        device float* y_row,
        uint N_e,
        uint K_e,
        uint n_blk,
        uint sg_id,
        uint lane,
        threadgroup float* s_yh)
    {
        uint tiles_k = K_e >> 4u;
        uint tiles_n = N_e >> 4u;
        uint tn = (n_blk << 3u) + sg_id;
        uint c0 = lane >> 2u;

        float acc_lo = 0.0f;
        float acc_hi = 0.0f;
        if (tn < tiles_n) {
            gemv_acc_range_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, lane, acc_lo, acc_hi);
        }
        acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
        acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(2));

        if ((lane & 3u) == 0u) {
            s_yh[(sg_id << 4u) + c0] = acc_lo;
            s_yh[(sg_id << 4u) + c0 + 8u] = acc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            uint n0 = (n_blk << 7u) + local_off;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            if (n0 < N_e) {
                half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
                *reinterpret_cast<device float4*>(y_row + n0) =
                    float4(v0 * float(sv.x), v1 * float(sv.y), v2 * float(sv.z), v3 * float(sv.w));
            }
        }
    }

    static inline void gemv_rot128_f16_to_f32_relu2(
        device const half* xm,
        device const uint* tbase,
        device const half* svh,
        device float* y_row,
        uint N_e,
        uint K_e,
        float clamp_val,
        uint n_blk,
        uint sg_id,
        uint lane,
        threadgroup float* s_yh)
    {
        uint tiles_k = K_e >> 4u;
        uint tiles_n = N_e >> 4u;
        uint tn = (n_blk << 3u) + sg_id;
        uint c0 = lane >> 2u;

        float acc_lo = 0.0f;
        float acc_hi = 0.0f;
        if (tn < tiles_n) {
            gemv_acc_range_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, lane, acc_lo, acc_hi);
        }
        acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
        acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(2));

        if ((lane & 3u) == 0u) {
            s_yh[(sg_id << 4u) + c0] = acc_lo;
            s_yh[(sg_id << 4u) + c0 + 8u] = acc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            uint n0 = (n_blk << 7u) + local_off;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            if (n0 < N_e) {
                half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
                *reinterpret_cast<device float4*>(y_row + n0) = float4(
                    qs_clamped_relu2(v0 * float(sv.x), clamp_val),
                    qs_clamped_relu2(v1 * float(sv.y), clamp_val),
                    qs_clamped_relu2(v2 * float(sv.z), clamp_val),
                    qs_clamped_relu2(v3 * float(sv.w), clamp_val));
            }
        }
    }

    static inline void gemv_rot128_f16_relu2_to_xh_f16(
        device const half* xm,
        device const uint* tbase,
        device const half* svh,
        device const half* next_suh,
        device half* xh_out_row,
        uint N_e,
        uint K_e,
        float clamp_val,
        uint n_blk,
        uint sg_id,
        uint lane,
        threadgroup float* s_yh)
    {
        uint tiles_k = K_e >> 4u;
        uint tiles_n = N_e >> 4u;
        uint tn = (n_blk << 3u) + sg_id;
        uint c0 = lane >> 2u;

        float acc_lo = 0.0f;
        float acc_hi = 0.0f;
        if (tn < tiles_n) {
            gemv_acc_range_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, lane, acc_lo, acc_hi);
        }
        acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
        acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(2));

        if ((lane & 3u) == 0u) {
            s_yh[(sg_id << 4u) + c0] = acc_lo;
            s_yh[(sg_id << 4u) + c0 + 8u] = acc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            uint n0 = (n_blk << 7u) + local_off;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            if (n0 < N_e) {
                half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
                half4 su = *reinterpret_cast<device const half4*>(next_suh + n0);
                v0 = qs_clamped_relu2(v0 * float(sv.x), clamp_val) * float(su.x);
                v1 = qs_clamped_relu2(v1 * float(sv.y), clamp_val) * float(su.y);
                v2 = qs_clamped_relu2(v2 * float(sv.z), clamp_val) * float(su.z);
                v3 = qs_clamped_relu2(v3 * float(sv.w), clamp_val) * float(su.w);
            } else {
                v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
            }
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            if (n0 < N_e) {
                *reinterpret_cast<device half4*>(xh_out_row + n0) =
                    half4(half(v0), half(v1), half(v2), half(v3));
            }
        }
    }

    static inline void gemv_rot128_f16_to_bf16(
        device const half* xm,
        device const uint* tbase,
        device const half* svh,
        device bfloat* y_row,
        uint N_e,
        uint K_e,
        float clamp_scale,
        uint n_blk,
        uint sg_id,
        uint lane,
        threadgroup float* s_yh)
    {
        uint tiles_k = K_e >> 4u;
        uint tiles_n = N_e >> 4u;
        uint tn = (n_blk << 3u) + sg_id;
        uint c0 = lane >> 2u;

        float acc_lo = 0.0f;
        float acc_hi = 0.0f;
        if (tn < tiles_n) {
            gemv_acc_range_f16(xm, tbase, tiles_n, tn, 0u, tiles_k, lane, acc_lo, acc_hi);
        }
        acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
        acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(2));

        if ((lane & 3u) == 0u) {
            s_yh[(sg_id << 4u) + c0] = acc_lo;
            s_yh[(sg_id << 4u) + c0 + 8u] = acc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            uint local_off = lane << 2u;
            uint n0 = (n_blk << 7u) + local_off;
            float v0 = s_yh[local_off + 0u];
            float v1 = s_yh[local_off + 1u];
            float v2 = s_yh[local_off + 2u];
            float v3 = s_yh[local_off + 3u];
            qs_fwht128_f4(v0, v1, v2, v3, lane);
            if (n0 < N_e) {
                half4 sv = *reinterpret_cast<device const half4*>(svh + n0);
                float o0 = v0 * float(sv.x);
                float o1 = v1 * float(sv.y);
                float o2 = v2 * float(sv.z);
                float o3 = v3 * float(sv.w);
                if (clamp_scale > 0.0f) {
                    o0 = qs_clamped_relu2(o0, clamp_scale);
                    o1 = qs_clamped_relu2(o1, clamp_scale);
                    o2 = qs_clamped_relu2(o2, clamp_scale);
                    o3 = qs_clamped_relu2(o3, clamp_scale);
                }
                y_row[n0 + 0u] = bfloat(o0);
                y_row[n0 + 1u] = bfloat(o1);
                y_row[n0 + 2u] = bfloat(o2);
                y_row[n0 + 3u] = bfloat(o3);
            }
        }
    }

    static inline void gemv_splitk_m1_f16(
        device const half* xm,
        device const uint* tbase,
        device float* yh_partial_row,
        uint tiles_n,
        uint tn,
        uint tk_start,
        uint tk_end,
        uint lane)
    {
        uint c0 = lane >> 2u;
        float acc_lo = 0.0f;
        float acc_hi = 0.0f;
        if (tk_start < tk_end) {
            gemv_acc_range_f16(xm, tbase, tiles_n, tn, tk_start, tk_end, lane, acc_lo, acc_hi);
        }
        acc_lo += simd_shuffle_xor(acc_lo, ushort(1));
        acc_lo += simd_shuffle_xor(acc_lo, ushort(2));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(1));
        acc_hi += simd_shuffle_xor(acc_hi, ushort(2));
        if ((lane & 3u) == 0u) {
            yh_partial_row[(tn << 4u) + c0] = acc_lo;
            yh_partial_row[(tn << 4u) + c0 + 8u] = acc_hi;
        }
    }

    static inline void gemv_splitk_multi_f16(
        device const half* xh,
        device const uint* tbase,
        device float* yh_partial,
        uint M,
        uint N,
        uint K,
        uint tn,
        uint sk,
        uint tk_start,
        uint tk_end,
        uint lane)
    {
        uint tiles_n = N >> 4u;
        uint r0 = (lane & 3u) << 1u;
        uint c0 = lane >> 2u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        ulong row_stride = ulong(tiles_n) * ulong(TileDecoder::kTileWords);

        for (uint m_off = 0u; m_off < M; m_off += 4u) {
            uint tile_m = min(4u, M - m_off);
            float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
            float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;

            if (tk_start < tk_end) {
                device const uint* tptr = tbase + (ulong(tk_start) * ulong(tiles_n) + ulong(tn)) * ulong(TileDecoder::kTileWords);
                device const half* xm0 = xh + ulong(m_off + 0u) * ulong(K) + ulong(r0);
                device const half* xm1 = (tile_m > 1u) ? (xh + ulong(m_off + 1u) * ulong(K) + ulong(r0)) : xm0;
                device const half* xm2 = (tile_m > 2u) ? (xh + ulong(m_off + 2u) * ulong(K) + ulong(r0)) : xm0;
                device const half* xm3 = (tile_m > 3u) ? (xh + ulong(m_off + 3u) * ulong(K) + ulong(r0)) : xm0;

                typename TileDecoder::Regs cur_regs;
                TileDecoder::load_regs(tptr, lane, cur_regs);

                for (uint tk = tk_start; tk < tk_end; ++tk) {
                    typename TileDecoder::Regs next_regs;
                    if (tk + 1u < tk_end) {
                        TileDecoder::load_regs(tptr + row_stride, lane, next_regs);
                    }
                    half4 w_lo, w_hi;
                    TileDecoder::decode_pair_half4(cur_regs, ctx, w_lo, w_hi);
                    float4 wlo = float4(w_lo);
                    float4 whi = float4(w_hi);
                    uint kbase = tk << 4u;
                    {
                        half2 a = *reinterpret_cast<device const half2*>(xm0 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm0 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo0 += dot(xv, wlo);
                        hi0 += dot(xv, whi);
                    }
                    if (tile_m > 1u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm1 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm1 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo1 += dot(xv, wlo);
                        hi1 += dot(xv, whi);
                    }
                    if (tile_m > 2u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm2 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm2 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo2 += dot(xv, wlo);
                        hi2 += dot(xv, whi);
                    }
                    if (tile_m > 3u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm3 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm3 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo3 += dot(xv, wlo);
                        hi3 += dot(xv, whi);
                    }
                    cur_regs = next_regs;
                    tptr += row_stride;
                }
            }

            lo0 += simd_shuffle_xor(lo0, ushort(1)); lo0 += simd_shuffle_xor(lo0, ushort(2));
            hi0 += simd_shuffle_xor(hi0, ushort(1)); hi0 += simd_shuffle_xor(hi0, ushort(2));
            if ((lane & 3u) == 0u) {
                ulong out_off = (ulong(sk) * ulong(M) + ulong(m_off + 0u)) * ulong(N) + ulong(tn << 4u);
                yh_partial[out_off + c0] = lo0;
                yh_partial[out_off + c0 + 8u] = hi0;
            }
            if (tile_m > 1u) {
                lo1 += simd_shuffle_xor(lo1, ushort(1)); lo1 += simd_shuffle_xor(lo1, ushort(2));
                hi1 += simd_shuffle_xor(hi1, ushort(1)); hi1 += simd_shuffle_xor(hi1, ushort(2));
                if ((lane & 3u) == 0u) {
                    ulong out_off = (ulong(sk) * ulong(M) + ulong(m_off + 1u)) * ulong(N) + ulong(tn << 4u);
                    yh_partial[out_off + c0] = lo1;
                    yh_partial[out_off + c0 + 8u] = hi1;
                }
            }
            if (tile_m > 2u) {
                lo2 += simd_shuffle_xor(lo2, ushort(1)); lo2 += simd_shuffle_xor(lo2, ushort(2));
                hi2 += simd_shuffle_xor(hi2, ushort(1)); hi2 += simd_shuffle_xor(hi2, ushort(2));
                if ((lane & 3u) == 0u) {
                    ulong out_off = (ulong(sk) * ulong(M) + ulong(m_off + 2u)) * ulong(N) + ulong(tn << 4u);
                    yh_partial[out_off + c0] = lo2;
                    yh_partial[out_off + c0 + 8u] = hi2;
                }
            }
            if (tile_m > 3u) {
                lo3 += simd_shuffle_xor(lo3, ushort(1)); lo3 += simd_shuffle_xor(lo3, ushort(2));
                hi3 += simd_shuffle_xor(hi3, ushort(1)); hi3 += simd_shuffle_xor(hi3, ushort(2));
                if ((lane & 3u) == 0u) {
                    ulong out_off = (ulong(sk) * ulong(M) + ulong(m_off + 3u)) * ulong(N) + ulong(tn << 4u);
                    yh_partial[out_off + c0] = lo3;
                    yh_partial[out_off + c0 + 8u] = hi3;
                }
            }
        }
    }

    static inline void gemm_mpp_f16(
        device const half* xh,
        device const uint* tbase,
        device float* yh,
        uint M,
        uint N,
        uint K,
        uint2 tgid,
        uint tid,
        uint sg_id,
        uint lane,
        threadgroup half* sA,
        threadgroup half* sB,
        threadgroup float* sC)
    {
        uint n0 = tgid.x * 64u;
        uint m0 = tgid.y * 32u;
        if (n0 >= N || m0 >= M) return;

        uint tiles_n = N >> 4u;
        uint r0 = (lane & 3u) << 1u;
        uint c0 = lane >> 2u;
        uint tn_local = sg_id;
        uint tn = (n0 >> 4u) + tn_local;
        uint nb = tn_local << 4u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);

#if __METAL_VERSION__ >= 400
        auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
        auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sB, extents<int32_t, 64, 32>());
        constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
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

        ulong row_stride = ulong(tiles_n) * ulong(TileDecoder::kTileWords);
        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            for (uint idx = tid; idx < 32u * 8u; idx += 128u) {
                uint mr = idx >> 3u;
                uint kc = (idx & 7u) << 2u;
                uint gm = m0 + mr;
                uint gk = k0 + kc;
                threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + mr * 32u + kc);
                if (gm < M && gk < K) {
                    *da = *reinterpret_cast<device const half4*>(xh + ulong(gm) * ulong(K) + ulong(gk));
                } else {
                    *da = half4(0.0h);
                }
            }

            uint tk0 = k0 >> 4u;
            bool valid0 = (tn < tiles_n) && ((tk0 << 4u) < K);
            bool valid1 = (tn < tiles_n) && (((tk0 + 1u) << 4u) < K);
            device const uint* tptr0 = tbase + (ulong(tk0) * ulong(tiles_n) + ulong(tn)) * ulong(TileDecoder::kTileWords);
            typename TileDecoder::Regs regs0, regs1;
            if (valid0) TileDecoder::load_regs(tptr0, lane, regs0);
            if (valid1) TileDecoder::load_regs(tptr0 + row_stride, lane, regs1);

            if (valid0) {
                half4 w_lo, w_hi;
                TileDecoder::decode_pair_half4(regs0, ctx, w_lo, w_hi);
                sB[(r0 + 0u) * 64u + nb + c0] = w_lo.x;
                sB[(r0 + 1u) * 64u + nb + c0] = w_lo.y;
                sB[(r0 + 8u) * 64u + nb + c0] = w_lo.z;
                sB[(r0 + 9u) * 64u + nb + c0] = w_lo.w;
                sB[(r0 + 0u) * 64u + nb + c0 + 8u] = w_hi.x;
                sB[(r0 + 1u) * 64u + nb + c0 + 8u] = w_hi.y;
                sB[(r0 + 8u) * 64u + nb + c0 + 8u] = w_hi.z;
                sB[(r0 + 9u) * 64u + nb + c0 + 8u] = w_hi.w;
            } else {
                sB[(r0 + 0u) * 64u + nb + c0] = 0.0h;
                sB[(r0 + 1u) * 64u + nb + c0] = 0.0h;
                sB[(r0 + 8u) * 64u + nb + c0] = 0.0h;
                sB[(r0 + 9u) * 64u + nb + c0] = 0.0h;
                sB[(r0 + 0u) * 64u + nb + c0 + 8u] = 0.0h;
                sB[(r0 + 1u) * 64u + nb + c0 + 8u] = 0.0h;
                sB[(r0 + 8u) * 64u + nb + c0 + 8u] = 0.0h;
                sB[(r0 + 9u) * 64u + nb + c0 + 8u] = 0.0h;
            }

            if (valid1) {
                half4 w_lo, w_hi;
                TileDecoder::decode_pair_half4(regs1, ctx, w_lo, w_hi);
                sB[(16u + r0 + 0u) * 64u + nb + c0] = w_lo.x;
                sB[(16u + r0 + 1u) * 64u + nb + c0] = w_lo.y;
                sB[(16u + r0 + 8u) * 64u + nb + c0] = w_lo.z;
                sB[(16u + r0 + 9u) * 64u + nb + c0] = w_lo.w;
                sB[(16u + r0 + 0u) * 64u + nb + c0 + 8u] = w_hi.x;
                sB[(16u + r0 + 1u) * 64u + nb + c0 + 8u] = w_hi.y;
                sB[(16u + r0 + 8u) * 64u + nb + c0 + 8u] = w_hi.z;
                sB[(16u + r0 + 9u) * 64u + nb + c0 + 8u] = w_hi.w;
            } else {
                sB[(16u + r0 + 0u) * 64u + nb + c0] = 0.0h;
                sB[(16u + r0 + 1u) * 64u + nb + c0] = 0.0h;
                sB[(16u + r0 + 8u) * 64u + nb + c0] = 0.0h;
                sB[(16u + r0 + 9u) * 64u + nb + c0] = 0.0h;
                sB[(16u + r0 + 0u) * 64u + nb + c0 + 8u] = 0.0h;
                sB[(16u + r0 + 1u) * 64u + nb + c0 + 8u] = 0.0h;
                sB[(16u + r0 + 8u) * 64u + nb + c0 + 8u] = 0.0h;
                sB[(16u + r0 + 9u) * 64u + nb + c0 + 8u] = 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
            op.run(tA, tB, cOut);
#else
            uint sg_r = (sg_id >> 1u) * 16u;
            uint sg_c = (sg_id & 1u) * 32u;
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, sA + (sg_r + 0u) * 32u + ks, 32u);
                simdgroup_load(a1, sA + (sg_r + 8u) * 32u + ks, 32u);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_half8x8 b0;
                    simdgroup_load(b0, sB + ks * 64u + sg_c + ci * 8u, 64u);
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
                sC[uint(idx[1]) * 64u + uint(idx[0])] = cOut[i];
            }
        }
#else
        uint sg_r = (sg_id >> 1u) * 16u;
        uint sg_c = (sg_id & 1u) * 32u;
        for (uint ri = 0u; ri < 2u; ++ri) {
            for (uint ci = 0u; ci < 4u; ++ci) {
                simdgroup_store(acc[ri][ci], sC + (sg_r + ri * 8u) * 64u + sg_c + ci * 8u, 64u);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 32u * 64u; i += 128u) {
            uint mr = i >> 6u;
            uint nc = i & 63u;
            uint gm = m0 + mr;
            uint gn = n0 + nc;
            if (gm < M && gn < N) {
                yh[ulong(gm) * ulong(N) + ulong(gn)] = sC[i];
            }
        }
    }
};

template <typename TileDecoder>
struct QuantMoETile16DualCol {
    static inline void moe_grouped_small_f16(
        device const half* xh,
        device const int* expert_offsets,
        device const int* sorted_pair_idx,
        device const uint* tbase,
        device const half* svh,
        device float* y,
        uint p_N,
        uint p_K,
        float clamp_val,
        uint eid,
        bool apply_relu2,
        threadgroup float* s_yh,
        uint2 tgid,
        uint sg_id,
        uint lane,
        uint N_e,
        uint K_e,
        ulong svh_base_off)
    {
        uint start = uint(expert_offsets[eid]);
        uint end = uint(expert_offsets[eid + 1u]);
        uint count = end - start;
        if (count == 0u) return;

        uint n_blk = tgid.x;
        if ((n_blk << 7u) >= N_e) return;

        uint tiles_k = K_e >> 4u;
        uint tiles_n = N_e >> 4u;
        uint tn = (n_blk << 3u) + sg_id;
        uint r0 = (lane & 3u) << 1u;
        uint c0 = lane >> 2u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        ulong row_stride = ulong(tiles_n) * ulong(TileDecoder::kTileWords);

        for (uint m_off = 0u; m_off < count; m_off += 4u) {
            uint tile_m = min(4u, count - m_off);
            uint s0 = uint(sorted_pair_idx[start + m_off + 0u]);
            uint s1 = (tile_m > 1u) ? uint(sorted_pair_idx[start + m_off + 1u]) : s0;
            uint s2 = (tile_m > 2u) ? uint(sorted_pair_idx[start + m_off + 2u]) : s0;
            uint s3 = (tile_m > 3u) ? uint(sorted_pair_idx[start + m_off + 3u]) : s0;
            float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
            float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;

            if (tn < tiles_n && tiles_k > 0u) {
                device const uint* tptr = tbase + ulong(tn) * ulong(TileDecoder::kTileWords);
                device const half* xm0 = xh + ulong(s0) * ulong(p_K) + ulong(r0);
                device const half* xm1 = xh + ulong(s1) * ulong(p_K) + ulong(r0);
                device const half* xm2 = xh + ulong(s2) * ulong(p_K) + ulong(r0);
                device const half* xm3 = xh + ulong(s3) * ulong(p_K) + ulong(r0);

                typename TileDecoder::Regs cur_regs;
                TileDecoder::load_regs(tptr, lane, cur_regs);

                for (uint tk = 0u; tk < tiles_k; ++tk) {
                    typename TileDecoder::Regs next_regs;
                    if (tk + 1u < tiles_k) {
                        TileDecoder::load_regs(tptr + row_stride, lane, next_regs);
                    }
                    half4 w_lo, w_hi;
                    TileDecoder::decode_pair_half4(cur_regs, ctx, w_lo, w_hi);
                    float4 wlo = float4(w_lo);
                    float4 whi = float4(w_hi);
                    uint kbase = tk << 4u;
                    {
                        half2 a = *reinterpret_cast<device const half2*>(xm0 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm0 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo0 += dot(xv, wlo);
                        hi0 += dot(xv, whi);
                    }
                    if (tile_m > 1u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm1 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm1 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo1 += dot(xv, wlo);
                        hi1 += dot(xv, whi);
                    }
                    if (tile_m > 2u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm2 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm2 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo2 += dot(xv, wlo);
                        hi2 += dot(xv, whi);
                    }
                    if (tile_m > 3u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm3 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm3 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo3 += dot(xv, wlo);
                        hi3 += dot(xv, whi);
                    }
                    cur_regs = next_regs;
                    tptr += row_stride;
                }
            }

            lo0 += simd_shuffle_xor(lo0, ushort(1)); lo0 += simd_shuffle_xor(lo0, ushort(2));
            hi0 += simd_shuffle_xor(hi0, ushort(1)); hi0 += simd_shuffle_xor(hi0, ushort(2));
            if ((lane & 3u) == 0u) {
                s_yh[0u * 128u + (sg_id << 4u) + c0] = lo0;
                s_yh[0u * 128u + (sg_id << 4u) + c0 + 8u] = hi0;
            }
            if (tile_m > 1u) {
                lo1 += simd_shuffle_xor(lo1, ushort(1)); lo1 += simd_shuffle_xor(lo1, ushort(2));
                hi1 += simd_shuffle_xor(hi1, ushort(1)); hi1 += simd_shuffle_xor(hi1, ushort(2));
                if ((lane & 3u) == 0u) {
                    s_yh[1u * 128u + (sg_id << 4u) + c0] = lo1;
                    s_yh[1u * 128u + (sg_id << 4u) + c0 + 8u] = hi1;
                }
            }
            if (tile_m > 2u) {
                lo2 += simd_shuffle_xor(lo2, ushort(1)); lo2 += simd_shuffle_xor(lo2, ushort(2));
                hi2 += simd_shuffle_xor(hi2, ushort(1)); hi2 += simd_shuffle_xor(hi2, ushort(2));
                if ((lane & 3u) == 0u) {
                    s_yh[2u * 128u + (sg_id << 4u) + c0] = lo2;
                    s_yh[2u * 128u + (sg_id << 4u) + c0 + 8u] = hi2;
                }
            }
            if (tile_m > 3u) {
                lo3 += simd_shuffle_xor(lo3, ushort(1)); lo3 += simd_shuffle_xor(lo3, ushort(2));
                hi3 += simd_shuffle_xor(hi3, ushort(1)); hi3 += simd_shuffle_xor(hi3, ushort(2));
                if ((lane & 3u) == 0u) {
                    s_yh[3u * 128u + (sg_id << 4u) + c0] = lo3;
                    s_yh[3u * 128u + (sg_id << 4u) + c0 + 8u] = hi3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id < tile_m) {
                uint slot_out = (sg_id == 0u) ? s0 : ((sg_id == 1u) ? s1 : ((sg_id == 2u) ? s2 : s3));
                uint local_off = lane << 2u;
                uint n0 = (n_blk << 7u) + local_off;
                float v0 = s_yh[sg_id * 128u + local_off + 0u];
                float v1 = s_yh[sg_id * 128u + local_off + 1u];
                float v2 = s_yh[sg_id * 128u + local_off + 2u];
                float v3 = s_yh[sg_id * 128u + local_off + 3u];
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                if (n0 < N_e) {
                    half4 sv = *reinterpret_cast<device const half4*>(svh + svh_base_off + ulong(n0));
                    float o0 = v0 * float(sv.x);
                    float o1 = v1 * float(sv.y);
                    float o2 = v2 * float(sv.z);
                    float o3 = v3 * float(sv.w);
                    if (apply_relu2) {
                        o0 = qs_clamped_relu2(o0, clamp_val);
                        o1 = qs_clamped_relu2(o1, clamp_val);
                        o2 = qs_clamped_relu2(o2, clamp_val);
                        o3 = qs_clamped_relu2(o3, clamp_val);
                    }
                    *reinterpret_cast<device float4*>(y + ulong(slot_out) * ulong(p_N) + ulong(n0)) =
                        float4(o0, o1, o2, o3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    static inline void moe_grouped_mpp_f16(
        device const half* xh,
        device const int* expert_offsets,
        device const int* sorted_pair_idx,
        device const uint* tbase,
        device const half* svh,
        device float* y,
        uint p_N,
        uint p_K,
        float clamp_val,
        uint eid,
        bool apply_relu2,
        threadgroup half* sA,
        threadgroup half* sB,
        threadgroup float* sC,
        uint2 tgid,
        uint tid,
        uint sg_id,
        uint lane,
        uint N_e,
        uint K_e,
        ulong svh_base_off)
    {
        uint start = uint(expert_offsets[eid]);
        uint end = uint(expert_offsets[eid + 1u]);
        uint count = end - start;
        if (count == 0u) return;

        if (count <= 4u) {
            moe_grouped_small_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, y,
                                  p_N, p_K, clamp_val, eid, apply_relu2, sC, tgid, sg_id, lane, N_e, K_e, svh_base_off);
            return;
        }

        uint n_blk = tgid.x;
        uint n0 = n_blk << 7u;
        if (n0 >= N_e) return;

        uint tiles_n = N_e >> 4u;
        uint r0 = (lane & 3u) << 1u;
        uint c0 = lane >> 2u;
        uint tn = (n0 >> 4u) + sg_id;
        uint nb = sg_id << 4u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        ulong row_stride = ulong(tiles_n) * ulong(TileDecoder::kTileWords);

#if __METAL_VERSION__ >= 400
        auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
        auto tB = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sB, extents<int32_t, 128, 32>());
        constexpr auto desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
#endif

        for (uint m_off = 0u; m_off < count; m_off += 32u) {
            uint tile_m = min(32u, count - m_off);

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

            for (uint k0 = 0u; k0 < K_e; k0 += 32u) {
                {
                    uint mr = tid >> 3u;
                    uint kc = (tid & 7u) << 2u;
                    threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + mr * 32u + kc);
                    if (mr < tile_m && k0 + kc < K_e) {
                        uint slot = uint(sorted_pair_idx[start + m_off + mr]);
                        *da = *reinterpret_cast<device const half4*>(xh + ulong(slot) * ulong(p_K) + ulong(k0 + kc));
                    } else {
                        *da = half4(0.0h);
                    }
                }

                uint tk0 = k0 >> 4u;
                bool valid0 = (tn < tiles_n) && ((tk0 << 4u) < K_e);
                bool valid1 = (tn < tiles_n) && (((tk0 + 1u) << 4u) < K_e);
                device const uint* tptr0 = tbase + (ulong(tk0) * ulong(tiles_n) + ulong(tn)) * ulong(TileDecoder::kTileWords);
                typename TileDecoder::Regs regs0, regs1;
                if (valid0) TileDecoder::load_regs(tptr0, lane, regs0);
                if (valid1) TileDecoder::load_regs(tptr0 + row_stride, lane, regs1);

                if (valid0) {
                    half4 w_lo, w_hi;
                    TileDecoder::decode_pair_half4(regs0, ctx, w_lo, w_hi);
                    sB[(r0 + 0u) * 128u + nb + c0] = w_lo.x;
                    sB[(r0 + 1u) * 128u + nb + c0] = w_lo.y;
                    sB[(r0 + 8u) * 128u + nb + c0] = w_lo.z;
                    sB[(r0 + 9u) * 128u + nb + c0] = w_lo.w;
                    sB[(r0 + 0u) * 128u + nb + c0 + 8u] = w_hi.x;
                    sB[(r0 + 1u) * 128u + nb + c0 + 8u] = w_hi.y;
                    sB[(r0 + 8u) * 128u + nb + c0 + 8u] = w_hi.z;
                    sB[(r0 + 9u) * 128u + nb + c0 + 8u] = w_hi.w;
                } else {
                    sB[(r0 + 0u) * 128u + nb + c0] = 0.0h;
                    sB[(r0 + 1u) * 128u + nb + c0] = 0.0h;
                    sB[(r0 + 8u) * 128u + nb + c0] = 0.0h;
                    sB[(r0 + 9u) * 128u + nb + c0] = 0.0h;
                    sB[(r0 + 0u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(r0 + 1u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(r0 + 8u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(r0 + 9u) * 128u + nb + c0 + 8u] = 0.0h;
                }

                if (valid1) {
                    half4 w_lo, w_hi;
                    TileDecoder::decode_pair_half4(regs1, ctx, w_lo, w_hi);
                    sB[(16u + r0 + 0u) * 128u + nb + c0] = w_lo.x;
                    sB[(16u + r0 + 1u) * 128u + nb + c0] = w_lo.y;
                    sB[(16u + r0 + 8u) * 128u + nb + c0] = w_lo.z;
                    sB[(16u + r0 + 9u) * 128u + nb + c0] = w_lo.w;
                    sB[(16u + r0 + 0u) * 128u + nb + c0 + 8u] = w_hi.x;
                    sB[(16u + r0 + 1u) * 128u + nb + c0 + 8u] = w_hi.y;
                    sB[(16u + r0 + 8u) * 128u + nb + c0 + 8u] = w_hi.z;
                    sB[(16u + r0 + 9u) * 128u + nb + c0 + 8u] = w_hi.w;
                } else {
                    sB[(16u + r0 + 0u) * 128u + nb + c0] = 0.0h;
                    sB[(16u + r0 + 1u) * 128u + nb + c0] = 0.0h;
                    sB[(16u + r0 + 8u) * 128u + nb + c0] = 0.0h;
                    sB[(16u + r0 + 9u) * 128u + nb + c0] = 0.0h;
                    sB[(16u + r0 + 0u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(16u + r0 + 1u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(16u + r0 + 8u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(16u + r0 + 9u) * 128u + nb + c0 + 8u] = 0.0h;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
                op.run(tA, tB, cOut);
#else
                uint sg_r = (sg_id >> 2u) * 16u;
                uint sg_c = (sg_id & 3u) * 32u;
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1;
                    simdgroup_load(a0, sA + (sg_r + 0u) * 32u + ks, 32u);
                    simdgroup_load(a1, sA + (sg_r + 8u) * 32u + ks, 32u);
                    for (uint ci = 0u; ci < 4u; ++ci) {
                        simdgroup_half8x8 b0;
                        simdgroup_load(b0, sB + ks * 128u + sg_c + ci * 8u, 128u);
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
                    sC[uint(idx[1]) * 128u + uint(idx[0])] = cOut[i];
                }
            }
#else
            uint sg_r = (sg_id >> 2u) * 16u;
            uint sg_c = (sg_id & 3u) * 32u;
            for (uint ri = 0u; ri < 2u; ++ri) {
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_store(acc[ri][ci], sC + (sg_r + ri * 8u) * 128u + sg_c + ci * 8u, 128u);
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint gn = n0 + (lane << 2u);
            half4 sv = (gn < N_e) ? *reinterpret_cast<device const half4*>(svh + svh_base_off + ulong(gn)) : half4(0.0h);
            for (uint mr = sg_id; mr < tile_m; mr += 8u) {
                uint local_off = lane << 2u;
                float v0 = sC[mr * 128u + local_off + 0u];
                float v1 = sC[mr * 128u + local_off + 1u];
                float v2 = sC[mr * 128u + local_off + 2u];
                float v3 = sC[mr * 128u + local_off + 3u];
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                if (gn < N_e) {
                    float o0 = v0 * float(sv.x);
                    float o1 = v1 * float(sv.y);
                    float o2 = v2 * float(sv.z);
                    float o3 = v3 * float(sv.w);
                    if (apply_relu2) {
                        o0 = qs_clamped_relu2(o0, clamp_val);
                        o1 = qs_clamped_relu2(o1, clamp_val);
                        o2 = qs_clamped_relu2(o2, clamp_val);
                        o3 = qs_clamped_relu2(o3, clamp_val);
                    }
                    uint slot = uint(sorted_pair_idx[start + m_off + mr]);
                    *reinterpret_cast<device float4*>(y + ulong(slot) * ulong(p_N) + ulong(gn)) =
                        float4(o0, o1, o2, o3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    static inline void moe_grouped_small_w1_to_xh_f16(
        device const half* xh,
        device const int* expert_offsets,
        device const int* sorted_pair_idx,
        device const uint* tbase,
        device const half* svh,
        device const half* next_suh,
        device half* xh_out,
        uint p_N,
        uint p_K,
        float clamp_val,
        uint eid,
        threadgroup float* s_yh,
        uint2 tgid,
        uint sg_id,
        uint lane,
        uint N_e,
        uint K_e,
        ulong svh_base_off)
    {
        uint start = uint(expert_offsets[eid]);
        uint end = uint(expert_offsets[eid + 1u]);
        uint count = end - start;
        if (count == 0u) return;

        uint n_blk = tgid.x;
        if ((n_blk << 7u) >= N_e) return;

        uint tiles_k = K_e >> 4u;
        uint tiles_n = N_e >> 4u;
        uint tn = (n_blk << 3u) + sg_id;
        uint r0 = (lane & 3u) << 1u;
        uint c0 = lane >> 2u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        ulong row_stride = ulong(tiles_n) * ulong(TileDecoder::kTileWords);

        for (uint m_off = 0u; m_off < count; m_off += 4u) {
            uint tile_m = min(4u, count - m_off);
            uint s0 = uint(sorted_pair_idx[start + m_off + 0u]);
            uint s1 = (tile_m > 1u) ? uint(sorted_pair_idx[start + m_off + 1u]) : s0;
            uint s2 = (tile_m > 2u) ? uint(sorted_pair_idx[start + m_off + 2u]) : s0;
            uint s3 = (tile_m > 3u) ? uint(sorted_pair_idx[start + m_off + 3u]) : s0;
            float lo0 = 0.0f, lo1 = 0.0f, lo2 = 0.0f, lo3 = 0.0f;
            float hi0 = 0.0f, hi1 = 0.0f, hi2 = 0.0f, hi3 = 0.0f;

            if (tn < tiles_n && tiles_k > 0u) {
                device const uint* tptr = tbase + ulong(tn) * ulong(TileDecoder::kTileWords);
                device const half* xm0 = xh + ulong(s0) * ulong(p_K) + ulong(r0);
                device const half* xm1 = xh + ulong(s1) * ulong(p_K) + ulong(r0);
                device const half* xm2 = xh + ulong(s2) * ulong(p_K) + ulong(r0);
                device const half* xm3 = xh + ulong(s3) * ulong(p_K) + ulong(r0);

                typename TileDecoder::Regs cur_regs;
                TileDecoder::load_regs(tptr, lane, cur_regs);

                for (uint tk = 0u; tk < tiles_k; ++tk) {
                    typename TileDecoder::Regs next_regs;
                    if (tk + 1u < tiles_k) {
                        TileDecoder::load_regs(tptr + row_stride, lane, next_regs);
                    }
                    half4 w_lo, w_hi;
                    TileDecoder::decode_pair_half4(cur_regs, ctx, w_lo, w_hi);
                    float4 wlo = float4(w_lo);
                    float4 whi = float4(w_hi);
                    uint kbase = tk << 4u;
                    {
                        half2 a = *reinterpret_cast<device const half2*>(xm0 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm0 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo0 += dot(xv, wlo);
                        hi0 += dot(xv, whi);
                    }
                    if (tile_m > 1u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm1 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm1 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo1 += dot(xv, wlo);
                        hi1 += dot(xv, whi);
                    }
                    if (tile_m > 2u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm2 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm2 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo2 += dot(xv, wlo);
                        hi2 += dot(xv, whi);
                    }
                    if (tile_m > 3u) {
                        half2 a = *reinterpret_cast<device const half2*>(xm3 + kbase);
                        half2 b = *reinterpret_cast<device const half2*>(xm3 + kbase + 8u);
                        float4 xv = float4(float(a.x), float(a.y), float(b.x), float(b.y));
                        lo3 += dot(xv, wlo);
                        hi3 += dot(xv, whi);
                    }
                    cur_regs = next_regs;
                    tptr += row_stride;
                }
            }

            lo0 += simd_shuffle_xor(lo0, ushort(1)); lo0 += simd_shuffle_xor(lo0, ushort(2));
            hi0 += simd_shuffle_xor(hi0, ushort(1)); hi0 += simd_shuffle_xor(hi0, ushort(2));
            if ((lane & 3u) == 0u) {
                s_yh[0u * 128u + (sg_id << 4u) + c0] = lo0;
                s_yh[0u * 128u + (sg_id << 4u) + c0 + 8u] = hi0;
            }
            if (tile_m > 1u) {
                lo1 += simd_shuffle_xor(lo1, ushort(1)); lo1 += simd_shuffle_xor(lo1, ushort(2));
                hi1 += simd_shuffle_xor(hi1, ushort(1)); hi1 += simd_shuffle_xor(hi1, ushort(2));
                if ((lane & 3u) == 0u) {
                    s_yh[1u * 128u + (sg_id << 4u) + c0] = lo1;
                    s_yh[1u * 128u + (sg_id << 4u) + c0 + 8u] = hi1;
                }
            }
            if (tile_m > 2u) {
                lo2 += simd_shuffle_xor(lo2, ushort(1)); lo2 += simd_shuffle_xor(lo2, ushort(2));
                hi2 += simd_shuffle_xor(hi2, ushort(1)); hi2 += simd_shuffle_xor(hi2, ushort(2));
                if ((lane & 3u) == 0u) {
                    s_yh[2u * 128u + (sg_id << 4u) + c0] = lo2;
                    s_yh[2u * 128u + (sg_id << 4u) + c0 + 8u] = hi2;
                }
            }
            if (tile_m > 3u) {
                lo3 += simd_shuffle_xor(lo3, ushort(1)); lo3 += simd_shuffle_xor(lo3, ushort(2));
                hi3 += simd_shuffle_xor(hi3, ushort(1)); hi3 += simd_shuffle_xor(hi3, ushort(2));
                if ((lane & 3u) == 0u) {
                    s_yh[3u * 128u + (sg_id << 4u) + c0] = lo3;
                    s_yh[3u * 128u + (sg_id << 4u) + c0 + 8u] = hi3;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id < tile_m) {
                uint slot_out = (sg_id == 0u) ? s0 : ((sg_id == 1u) ? s1 : ((sg_id == 2u) ? s2 : s3));
                uint local_off = lane << 2u;
                uint n0 = (n_blk << 7u) + local_off;
                float v0 = s_yh[sg_id * 128u + local_off + 0u];
                float v1 = s_yh[sg_id * 128u + local_off + 1u];
                float v2 = s_yh[sg_id * 128u + local_off + 2u];
                float v3 = s_yh[sg_id * 128u + local_off + 3u];
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                if (n0 < N_e) {
                    half4 sv = *reinterpret_cast<device const half4*>(svh + svh_base_off + ulong(n0));
                    half4 su = *reinterpret_cast<device const half4*>(next_suh + svh_base_off + ulong(n0));
                    v0 = qs_clamped_relu2(v0 * float(sv.x), clamp_val) * float(su.x);
                    v1 = qs_clamped_relu2(v1 * float(sv.y), clamp_val) * float(su.y);
                    v2 = qs_clamped_relu2(v2 * float(sv.z), clamp_val) * float(su.z);
                    v3 = qs_clamped_relu2(v3 * float(sv.w), clamp_val) * float(su.w);
                } else {
                    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
                }
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                if (n0 < N_e) {
                    *reinterpret_cast<device half4*>(xh_out + ulong(slot_out) * ulong(p_N) + ulong(n0)) =
                        half4(half(v0), half(v1), half(v2), half(v3));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    static inline void moe_grouped_mpp_w1_to_xh_f16(
        device const half* xh,
        device const int* expert_offsets,
        device const int* sorted_pair_idx,
        device const uint* tbase,
        device const half* svh,
        device const half* next_suh,
        device half* xh_out,
        uint p_N,
        uint p_K,
        float clamp_val,
        uint eid,
        threadgroup half* sA,
        threadgroup half* sB,
        threadgroup float* sC,
        uint2 tgid,
        uint tid,
        uint sg_id,
        uint lane,
        uint N_e,
        uint K_e,
        ulong svh_base_off)
    {
        uint start = uint(expert_offsets[eid]);
        uint end = uint(expert_offsets[eid + 1u]);
        uint count = end - start;
        if (count == 0u) return;

        if (count <= 4u) {
            moe_grouped_small_w1_to_xh_f16(xh, expert_offsets, sorted_pair_idx, tbase, svh, next_suh, xh_out,
                                           p_N, p_K, clamp_val, eid, sC, tgid, sg_id, lane, N_e, K_e, svh_base_off);
            return;
        }

        uint n_blk = tgid.x;
        uint n0 = n_blk << 7u;
        if (n0 >= N_e) return;

        uint tiles_n = N_e >> 4u;
        uint r0 = (lane & 3u) << 1u;
        uint c0 = lane >> 2u;
        uint tn = (n0 >> 4u) + sg_id;
        uint nb = sg_id << 4u;
        typename TileDecoder::LaneCtx ctx = TileDecoder::make_ctx(lane);
        ulong row_stride = ulong(tiles_n) * ulong(TileDecoder::kTileWords);

#if __METAL_VERSION__ >= 400
        auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
        auto tB = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(sB, extents<int32_t, 128, 32>());
        constexpr auto desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<8>> op;
#endif

        for (uint m_off = 0u; m_off < count; m_off += 32u) {
            uint tile_m = min(32u, count - m_off);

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

            for (uint k0 = 0u; k0 < K_e; k0 += 32u) {
                {
                    uint mr = tid >> 3u;
                    uint kc = (tid & 7u) << 2u;
                    threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + mr * 32u + kc);
                    if (mr < tile_m && k0 + kc < K_e) {
                        uint slot = uint(sorted_pair_idx[start + m_off + mr]);
                        *da = *reinterpret_cast<device const half4*>(xh + ulong(slot) * ulong(p_K) + ulong(k0 + kc));
                    } else {
                        *da = half4(0.0h);
                    }
                }

                uint tk0 = k0 >> 4u;
                bool valid0 = (tn < tiles_n) && ((tk0 << 4u) < K_e);
                bool valid1 = (tn < tiles_n) && (((tk0 + 1u) << 4u) < K_e);
                device const uint* tptr0 = tbase + (ulong(tk0) * ulong(tiles_n) + ulong(tn)) * ulong(TileDecoder::kTileWords);
                typename TileDecoder::Regs regs0, regs1;
                if (valid0) TileDecoder::load_regs(tptr0, lane, regs0);
                if (valid1) TileDecoder::load_regs(tptr0 + row_stride, lane, regs1);

                if (valid0) {
                    half4 w_lo, w_hi;
                    TileDecoder::decode_pair_half4(regs0, ctx, w_lo, w_hi);
                    sB[(r0 + 0u) * 128u + nb + c0] = w_lo.x;
                    sB[(r0 + 1u) * 128u + nb + c0] = w_lo.y;
                    sB[(r0 + 8u) * 128u + nb + c0] = w_lo.z;
                    sB[(r0 + 9u) * 128u + nb + c0] = w_lo.w;
                    sB[(r0 + 0u) * 128u + nb + c0 + 8u] = w_hi.x;
                    sB[(r0 + 1u) * 128u + nb + c0 + 8u] = w_hi.y;
                    sB[(r0 + 8u) * 128u + nb + c0 + 8u] = w_hi.z;
                    sB[(r0 + 9u) * 128u + nb + c0 + 8u] = w_hi.w;
                } else {
                    sB[(r0 + 0u) * 128u + nb + c0] = 0.0h;
                    sB[(r0 + 1u) * 128u + nb + c0] = 0.0h;
                    sB[(r0 + 8u) * 128u + nb + c0] = 0.0h;
                    sB[(r0 + 9u) * 128u + nb + c0] = 0.0h;
                    sB[(r0 + 0u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(r0 + 1u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(r0 + 8u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(r0 + 9u) * 128u + nb + c0 + 8u] = 0.0h;
                }

                if (valid1) {
                    half4 w_lo, w_hi;
                    TileDecoder::decode_pair_half4(regs1, ctx, w_lo, w_hi);
                    sB[(16u + r0 + 0u) * 128u + nb + c0] = w_lo.x;
                    sB[(16u + r0 + 1u) * 128u + nb + c0] = w_lo.y;
                    sB[(16u + r0 + 8u) * 128u + nb + c0] = w_lo.z;
                    sB[(16u + r0 + 9u) * 128u + nb + c0] = w_lo.w;
                    sB[(16u + r0 + 0u) * 128u + nb + c0 + 8u] = w_hi.x;
                    sB[(16u + r0 + 1u) * 128u + nb + c0 + 8u] = w_hi.y;
                    sB[(16u + r0 + 8u) * 128u + nb + c0 + 8u] = w_hi.z;
                    sB[(16u + r0 + 9u) * 128u + nb + c0 + 8u] = w_hi.w;
                } else {
                    sB[(16u + r0 + 0u) * 128u + nb + c0] = 0.0h;
                    sB[(16u + r0 + 1u) * 128u + nb + c0] = 0.0h;
                    sB[(16u + r0 + 8u) * 128u + nb + c0] = 0.0h;
                    sB[(16u + r0 + 9u) * 128u + nb + c0] = 0.0h;
                    sB[(16u + r0 + 0u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(16u + r0 + 1u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(16u + r0 + 8u) * 128u + nb + c0 + 8u] = 0.0h;
                    sB[(16u + r0 + 9u) * 128u + nb + c0 + 8u] = 0.0h;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
                op.run(tA, tB, cOut);
#else
                uint sg_r = (sg_id >> 2u) * 16u;
                uint sg_c = (sg_id & 3u) * 32u;
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 a0, a1;
                    simdgroup_load(a0, sA + (sg_r + 0u) * 32u + ks, 32u);
                    simdgroup_load(a1, sA + (sg_r + 8u) * 32u + ks, 32u);
                    for (uint ci = 0u; ci < 4u; ++ci) {
                        simdgroup_half8x8 b0;
                        simdgroup_load(b0, sB + ks * 128u + sg_c + ci * 8u, 128u);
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
                    sC[uint(idx[1]) * 128u + uint(idx[0])] = cOut[i];
                }
            }
#else
            uint sg_r = (sg_id >> 2u) * 16u;
            uint sg_c = (sg_id & 3u) * 32u;
            for (uint ri = 0u; ri < 2u; ++ri) {
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_store(acc[ri][ci], sC + (sg_r + ri * 8u) * 128u + sg_c + ci * 8u, 128u);
                }
            }
#endif
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint gn = n0 + (lane << 2u);
            half4 sv = (gn < N_e) ? *reinterpret_cast<device const half4*>(svh + svh_base_off + ulong(gn)) : half4(0.0h);
            half4 su = (gn < N_e) ? *reinterpret_cast<device const half4*>(next_suh + svh_base_off + ulong(gn)) : half4(0.0h);
            for (uint mr = sg_id; mr < tile_m; mr += 8u) {
                uint local_off = lane << 2u;
                float v0 = sC[mr * 128u + local_off + 0u];
                float v1 = sC[mr * 128u + local_off + 1u];
                float v2 = sC[mr * 128u + local_off + 2u];
                float v3 = sC[mr * 128u + local_off + 3u];
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                if (gn < N_e) {
                    v0 = qs_clamped_relu2(v0 * float(sv.x), clamp_val) * float(su.x);
                    v1 = qs_clamped_relu2(v1 * float(sv.y), clamp_val) * float(su.y);
                    v2 = qs_clamped_relu2(v2 * float(sv.z), clamp_val) * float(su.z);
                    v3 = qs_clamped_relu2(v3 * float(sv.w), clamp_val) * float(su.w);
                } else {
                    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
                }
                qs_fwht128_f4(v0, v1, v2, v3, lane);
                if (gn < N_e) {
                    uint slot = uint(sorted_pair_idx[start + m_off + mr]);
                    *reinterpret_cast<device half4*>(xh_out + ulong(slot) * ulong(p_N) + ulong(gn)) =
                        half4(half(v0), half(v1), half(v2), half(v3));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
};

template <typename BlockRowDecoder>
struct QuantLinearBlockRow {
    static inline float dot_row_range_simd(
        device const float* xm,
        device const uchar* wrow,
        uint b_start,
        uint b_end,
        uint lane)
    {
        float acc = 0.0f;
        device const uchar* bp = wrow + ulong(b_start) * ulong(BlockRowDecoder::kBlockBytes);
        device const float* xp = xm + ulong(b_start) * ulong(BlockRowDecoder::kBlockElems);
        for (uint b = b_start; b < b_end; ++b) {
            acc += BlockRowDecoder::dot_block_simd(bp, xp, lane);
            bp += BlockRowDecoder::kBlockBytes;
            xp += BlockRowDecoder::kBlockElems;
        }
        return simd_sum(acc);
    }

    static inline void gemv_f32(
        device const float* x,
        device const uchar* weights,
        device const float* bias,
        device float* y,
        uint M,
        uint N,
        uint K,
        uint has_bias,
        uint2 tg_pos,
        uint sg_id,
        uint lane)
    {
        uint row = tg_pos.x * 4u + sg_id;
        uint m = tg_pos.y;
        if (row >= N || m >= M) return;
        uint n_blocks = K / BlockRowDecoder::kBlockElems;
        ulong row_bytes = ulong(n_blocks) * ulong(BlockRowDecoder::kBlockBytes);
        float sum = dot_row_range_simd(
            x + ulong(m) * ulong(K),
            weights + ulong(row) * row_bytes,
            0u,
            n_blocks,
            lane);
        if (lane == 0u) {
            y[ulong(m) * ulong(N) + ulong(row)] = sum + (has_bias != 0u ? bias[row] : 0.0f);
        }
    }

    static inline void gemv_splitk4_f32(
        device const float* x,
        device const uchar* weights,
        device const float* bias,
        device float* y,
        uint M,
        uint N,
        uint K,
        uint has_bias,
        uint2 tg_pos,
        uint sg_id,
        uint lane,
        threadgroup float* s_part)
    {
        uint row = tg_pos.x;
        uint m = tg_pos.y;
        if (row >= N || m >= M) return;
        uint n_blocks = K / BlockRowDecoder::kBlockElems;
        ulong row_bytes = ulong(n_blocks) * ulong(BlockRowDecoder::kBlockBytes);
        uint chunk = (n_blocks + 3u) >> 2u;
        uint b0 = sg_id * chunk;
        uint b1 = min(b0 + chunk, n_blocks);
        float partial = (b0 < b1)
            ? dot_row_range_simd(x + ulong(m) * ulong(K), weights + ulong(row) * row_bytes, b0, b1, lane)
            : 0.0f;
        if (lane == 0u) {
            s_part[sg_id] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u && lane == 0u) {
            float sum = s_part[0] + s_part[1] + s_part[2] + s_part[3];
            y[ulong(m) * ulong(N) + ulong(row)] = sum + (has_bias != 0u ? bias[row] : 0.0f);
        }
    }

    static inline void gemm_mpp_f32(
        device const float* x,
        device const uchar* weights,
        device const float* bias,
        device float* y,
        uint M,
        uint N,
        uint K,
        uint has_bias,
        uint2 tg_pos,
        uint tid,
        uint sg_id,
        threadgroup half* sA,
        threadgroup half* sB,
        threadgroup float* sC)
    {
        uint n0 = tg_pos.x * 64u;
        uint m0 = tg_pos.y * 32u;
        if (n0 >= N || m0 >= M) return;

        ulong row_bytes = ulong(K / BlockRowDecoder::kBlockElems) * ulong(BlockRowDecoder::kBlockBytes);

#if __METAL_VERSION__ >= 400
        auto tA = tensor<threadgroup half, extents<int32_t, 32, 32>, tensor_inline>(sA, extents<int32_t, 32, 32>());
        auto tB = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sB, extents<int32_t, 64, 32>());
        constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<4>> op;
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

        uint nr = tid >> 1u;
        uint kc = (tid & 1u) << 4u;
        uint gn_b = n0 + nr;
        device const uchar* wrow_b = (gn_b < N) ? (weights + ulong(gn_b) * row_bytes) : weights;

        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            for (uint idx = tid; idx < 32u * 8u; idx += 128u) {
                uint mr = idx >> 3u;
                uint ka = (idx & 7u) << 2u;
                uint gm = m0 + mr;
                uint gk = k0 + ka;
                threadgroup half4* da = reinterpret_cast<threadgroup half4*>(sA + mr * 32u + ka);
                if (gm < M && gk < K) {
                    float4 xv = *reinterpret_cast<device const float4*>(x + ulong(gm) * ulong(K) + ulong(gk));
                    *da = half4(xv);
                } else {
                    *da = half4(0.0h);
                }
            }

            if (gn_b < N && k0 + kc + 16u <= K) {
                BlockRowDecoder::unpack16_to_sB(wrow_b, k0 + kc, sB, kc, nr);
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    sB[(kc + j) * 64u + nr] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#if __METAL_VERSION__ >= 400
            op.run(tA, tB, cOut);
#else
            uint sg_r = (sg_id >> 1u) * 16u;
            uint sg_c = (sg_id & 1u) * 32u;
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a0, a1;
                simdgroup_load(a0, sA + (sg_r + 0u) * 32u + ks, 32u);
                simdgroup_load(a1, sA + (sg_r + 8u) * 32u + ks, 32u);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_half8x8 b0;
                    simdgroup_load(b0, sB + ks * 64u + sg_c + ci * 8u, 64u);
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
                sC[uint(idx[1]) * 64u + uint(idx[0])] = cOut[i];
            }
        }
#else
        uint sg_r = (sg_id >> 1u) * 16u;
        uint sg_c = (sg_id & 1u) * 32u;
        for (uint ri = 0u; ri < 2u; ++ri) {
            for (uint ci = 0u; ci < 4u; ++ci) {
                simdgroup_store(acc[ri][ci], sC + (sg_r + ri * 8u) * 64u + sg_c + ci * 8u, 64u);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < 32u * 64u; i += 128u) {
            uint mr = i >> 6u;
            uint nc = i & 63u;
            uint gm = m0 + mr;
            uint gn = n0 + nc;
            if (gm < M && gn < N) {
                y[ulong(gm) * ulong(N) + ulong(gn)] = sC[i] + (has_bias != 0u ? bias[gn] : 0.0f);
            }
        }
    }
};

template <uint CodeIdx>
struct Fitq2TrellisDecoder {
    static constant constexpr uint kV =
        (CodeIdx <= 1u) ? 16u :
        (CodeIdx <= 4u) ? 8u : 4u;

    static constant constexpr uint kL =
        (CodeIdx == 9u || CodeIdx == 13u) ? 24u : 32u;

    static constant constexpr uint kKs =
        (CodeIdx == 0u) ? 8u :
        (CodeIdx == 1u) ? 12u :
        (CodeIdx == 2u) ? 8u :
        (CodeIdx == 3u) ? 10u :
        (CodeIdx == 4u) ? 12u :
        (CodeIdx == 5u) ? 7u :
        (CodeIdx == 6u) ? 8u :
        (CodeIdx == 7u) ? 10u :
        (CodeIdx == 8u) ? 8u :
        (CodeIdx == 9u) ? 6u :
        (CodeIdx == 10u) ? 8u :
        (CodeIdx == 11u) ? 10u :
        (CodeIdx == 12u) ? 8u :
        (CodeIdx == 13u) ? 6u : 8u;

    static constant constexpr uint kFineBits =
        (CodeIdx <= 7u) ? 0u :
        (CodeIdx == 8u) ? 1u :
        (CodeIdx <= 11u) ? 2u :
        (CodeIdx == 12u) ? 3u : 4u;

    static constant constexpr uint kSc =
        (CodeIdx == 12u) ? 4u :
        (CodeIdx >= 13u) ? 3u : 1u;

    static constant constexpr uint kDelta =
        (CodeIdx <= 7u) ? 0u :
        (CodeIdx == 8u) ? 8u :
        (CodeIdx <= 11u) ? 4u :
        (CodeIdx == 12u) ? 7u : 4u;

    static constant constexpr uint kFamily =
        (CodeIdx == 0u) ? 0u :
        (CodeIdx == 1u) ? 1u :
        (CodeIdx == 2u) ? 2u :
        (CodeIdx == 3u || CodeIdx == 4u || CodeIdx == 5u || CodeIdx == 8u || CodeIdx == 9u) ? 3u :
        (CodeIdx == 14u) ? 5u : 4u;

    static constant constexpr uint kCoarseWords = (8u * kKs) / kV;
    static constant constexpr uint kTileWords = kCoarseWords + 8u * kFineBits;

    struct Regs {
        uint w0;
        uint w1;
    };

    struct LaneCtx {
        ushort prev0;
        ushort cur0;
        ushort sh0;
        ushort inv0;
        ushort prev1;
        ushort cur1;
        ushort sh1;
        ushort inv1;
        uint k0_0;
        uint k1_0;
        uint k0_1;
        uint k1_1;
        ushort fw_idx;
        ushort fw_sh;
        ushort sub;
        ushort lane;
    };

    static inline uint phase_k0(uint p) {
        return (p == 0u) ? 0xA4B0A0D3u : ((p == 1u) ? 0x56A38BFBu : ((p == 2u) ? 0x67BC822Du : 0xED744423u));
    }

    static inline uint phase_k1(uint p) {
        return (p == 0u) ? 0xCA260199u : ((p == 1u) ? 0xE0A3BAE7u : ((p == 2u) ? 0x30541CA5u : 0x6764AA37u));
    }

    static inline LaneCtx make_ctx(uint lane) {
        LaneCtx c;
        uint t0 = (kV == 16u) ? (lane >> 1u) : ((kV == 8u) ? lane : (lane << 1u));
        uint t1 = (kV == 4u) ? (t0 + 1u) : t0;

        uint end0 = kKs * (t0 + 1u);
        uint w0_idx = (end0 - 1u) >> 5u;
        uint sh0 = ((w0_idx + 1u) << 5u) - end0;
        c.prev0 = ushort(w0_idx > 0u ? (w0_idx - 1u) : (kCoarseWords - 1u));
        c.cur0 = ushort(w0_idx);
        c.sh0 = ushort(sh0);
        c.inv0 = ushort((32u - sh0) & 31u);

        uint end1 = kKs * (t1 + 1u);
        uint w1_idx = (end1 - 1u) >> 5u;
        uint sh1 = ((w1_idx + 1u) << 5u) - end1;
        c.prev1 = ushort(w1_idx > 0u ? (w1_idx - 1u) : (kCoarseWords - 1u));
        c.cur1 = ushort(w1_idx);
        c.sh1 = ushort(sh1);
        c.inv1 = ushort((32u - sh1) & 31u);

        uint p0 = t0 & 3u;
        uint p1 = t1 & 3u;
        c.k0_0 = phase_k0(p0);
        c.k1_0 = phase_k1(p0);
        c.k0_1 = phase_k0(p1);
        c.k1_1 = phase_k1(p1);

        if (kFineBits == 1u) {
            c.fw_idx = ushort(kCoarseWords + (t0 >> 3u));
            c.fw_sh = ushort(t0 & 7u);
        } else if (kFineBits == 2u) {
            c.fw_idx = ushort(kCoarseWords + (t0 >> 2u));
            c.fw_sh = ushort((t0 & 3u) << 1u);
        } else if (kFineBits == 3u) {
            c.fw_idx = ushort(kCoarseWords + 3u * (lane >> 2u));
            c.fw_sh = 0u;
        } else if (kFineBits == 4u) {
            c.fw_idx = ushort(kCoarseWords + lane);
            c.fw_sh = 0u;
        } else {
            c.fw_idx = 0u;
            c.fw_sh = 0u;
        }
        c.sub = ushort(lane & 3u);
        c.lane = ushort(lane);
        return c;
    }

    static inline void load_regs(device const uint* tw, uint lane, thread Regs& r) {
        r.w0 = (kTileWords >= 32u || lane < kTileWords) ? tw[lane] : 0u;
        if (kTileWords == 48u && kCoarseWords == 16u && kFineBits == 4u) {
            r.w1 = (lane >= 16u) ? tw[16u + lane] : 0u;
        } else {
            r.w1 = (kTileWords > 32u && (lane + 32u) < kTileWords) ? tw[lane + 32u] : 0u;
        }
    }

    static inline uint get_word(thread const Regs& r, uint idx) {
        if (kTileWords <= 32u) {
            return simd_shuffle(r.w0, ushort(idx));
        }
        uint lo = simd_shuffle(r.w0, ushort(idx & 31u));
        uint hi = simd_shuffle(r.w1, ushort(idx & 31u));
        return (idx < 32u) ? lo : hi;
    }

    static inline uint extract_win(uint wp, uint wc, ushort sh, ushort inv) {
        uint v = (sh == 0u) ? wc : ((wp << inv) | (wc >> sh));
        return (kL == 32u) ? v : (v & 0x00FFFFFFu);
    }

    static inline void decode_pair(thread const Regs& r, thread const LaneCtx& c, thread uint& out0, thread uint& out1) {
        uint wp0 = simd_shuffle(r.w0, c.prev0);
        uint wc0 = simd_shuffle(r.w0, c.cur0);
        uint x0 = extract_win(wp0, wc0, c.sh0, c.inv0);

        if (kV == 16u) {
            uint a = x0 * c.k0_0;
            uint sh = ((uint(c.lane) & 1u) != 0u) ? 4u : 0u;
            uint v0 = (a >> sh) & 0x03030303u;
            uint v1 = (a >> (sh + 2u)) & 0x03030303u;
            if (kFamily == 0u) {
                out0 = v0;
                out1 = v1;
            } else {
                out0 = (v0 & 0x01010101u) + ((v0 >> 1u) & 0x01010101u);
                out1 = (v1 & 0x01010101u) + ((v1 >> 1u) & 0x01010101u);
            }
            return;
        }

        if (kV == 8u) {
            uint a = x0 * c.k0_0;
            if (kFamily == 2u) {
                out0 = a & 0x0F0F0F0Fu;
                out1 = (a >> 4u) & 0x0F0F0F0Fu;
                return;
            }
            uint b = x0 * c.k1_0;
            out0 = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
            out1 = (b & 0x0F0F0F0Fu) + ((b >> 4u) & 0x0F0F0F0Fu);
            return;
        }

        uint wp1 = simd_shuffle(r.w0, c.prev1);
        uint wc1 = simd_shuffle(r.w0, c.cur1);
        uint x1 = extract_win(wp1, wc1, c.sh1, c.inv1);

        uint a0 = x0 * c.k0_0;
        uint a1 = x1 * c.k0_1;
        uint cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4u) & 0x0F0F0F0Fu);
        uint cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4u) & 0x0F0F0F0Fu);
        if (kFamily >= 4u) {
            uint b0 = x0 * c.k1_0;
            uint b1 = x1 * c.k1_1;
            cv0 += (b0 & 0x0F0F0F0Fu);
            cv1 += (b1 & 0x0F0F0F0Fu);
            if (kFamily == 5u) {
                cv0 += ((b0 >> 4u) & 0x0F0F0F0Fu);
                cv1 += ((b1 >> 4u) & 0x0F0F0F0Fu);
            }
        }

        if (kFineBits == 0u) {
            out0 = cv0;
            out1 = cv1;
            return;
        }

        uint fv0 = 0u;
        uint fv1 = 0u;
        if (kFineBits == 1u) {
            uint fw = simd_shuffle(r.w0, c.fw_idx);
            fv0 = (fw >> c.fw_sh) & 0x01010101u;
            fv1 = (fw >> (c.fw_sh + 1u)) & 0x01010101u;
        } else if (kFineBits == 2u) {
            uint fw = get_word(r, uint(c.fw_idx));
            fv0 = (fw >> c.fw_sh) & 0x03030303u;
            fv1 = (fw >> (c.fw_sh + 2u)) & 0x03030303u;
        } else if (kFineBits == 3u) {
            uint base = uint(c.fw_idx);
            uint sub = uint(c.sub);
            uint u0 = get_word(r, base + (sub < 3u ? sub : 0u));
            uint u1 = simd_shuffle(u0, ushort((uint(c.lane) - 2u) & 31u));
            uint u2 = simd_shuffle(u0, ushort((uint(c.lane) - 1u) & 31u));
            fv0 = (sub == 3u)
                ? (((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u))
                : (u0 & 0x07070707u);
            fv1 = (sub == 3u)
                ? (((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u))
                : ((u0 >> 3u) & 0x07070707u);
        } else {
            uint fw = (kTileWords == 48u && kCoarseWords == 16u)
                ? ((uint(c.lane) < 16u) ? simd_shuffle_xor(r.w0, ushort(16u)) : r.w1)
                : get_word(r, uint(c.fw_idx));
            fv0 = fw & 0x0F0F0F0Fu;
            fv1 = (fw >> 4u) & 0x0F0F0F0Fu;
        }
        out0 = kSc * cv0 + kDelta * fv0;
        out1 = kSc * cv1 + kDelta * fv1;
    }
};

struct Fitq2DynamicTrellisDecoder {
    static inline float gemv_tile16_acc_range_ti_dyn(
        device const float* xm,
        device const uint* base_streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        uint t0,
        uint t1,
        uint code_idx,
        float centre,
        uint lane)
    {
        switch (code_idx) {
            case 0u:  return QuantLinearTile16<Fitq2TrellisDecoder<0u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 1u:  return QuantLinearTile16<Fitq2TrellisDecoder<1u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 2u:  return QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 3u:  return QuantLinearTile16<Fitq2TrellisDecoder<3u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 4u:  return QuantLinearTile16<Fitq2TrellisDecoder<4u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 5u:  return QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 6u:  return QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 7u:  return QuantLinearTile16<Fitq2TrellisDecoder<7u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 8u:  return QuantLinearTile16<Fitq2TrellisDecoder<8u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 9u:  return QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 10u: return QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 11u: return QuantLinearTile16<Fitq2TrellisDecoder<11u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 12u: return QuantLinearTile16<Fitq2TrellisDecoder<12u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 13u: return QuantLinearTile16<Fitq2TrellisDecoder<13u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            default:  return QuantLinearTile16<Fitq2TrellisDecoder<14u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
        }
    }

    static inline float gemv_tile16_acc_ti_dyn(
        device const float* xm,
        device const uint* base_streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        uint code_idx,
        float centre,
        uint lane)
    {
        return gemv_tile16_acc_range_ti_dyn(xm, base_streams, ti, nt_n, nt_k, 0u, nt_k, code_idx, centre, lane);
    }

    static inline float gemv_tile16_acc_dyn(
        device const float* xm,
        device const uint* base_streams,
        uint tile_base,
        uint nt_k,
        uint code_idx,
        float centre,
        uint lane)
    {
        (void)tile_base;
        return gemv_tile16_acc_ti_dyn(xm, base_streams, 0u, 1u, nt_k, code_idx, centre, lane);
    }

    static inline float gemv_tile16_acc_range_ti_5code(
        device const float* xm,
        device const uint* base_streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        uint t0,
        uint t1,
        uint code_idx,
        float centre,
        uint lane)
    {
        switch (code_idx) {
            case 6u:  return QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 9u:  return QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 5u:  return QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 10u: return QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            default:  return QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
        }
    }

    static inline void decode_pair_tile_5code(
        device const uint* streams,
        ulong tile_idx,
        uint code_idx,
        uint lane,
        thread uint& r0,
        thread uint& r1)
    {
        switch (code_idx) {
            case 6u:  decode_pair_tile_impl<6u>(streams, tile_idx, lane, r0, r1); break;
            case 9u:  decode_pair_tile_impl<9u>(streams, tile_idx, lane, r0, r1); break;
            case 5u:  decode_pair_tile_impl<5u>(streams, tile_idx, lane, r0, r1); break;
            case 10u: decode_pair_tile_impl<10u>(streams, tile_idx, lane, r0, r1); break;
            default:  decode_pair_tile_impl<2u>(streams, tile_idx, lane, r0, r1); break;
        }
    }

    static inline float gemv_tile16_acc_range_ti_qwen4(
        device const float* xm,
        device const uint* base_streams,
        uint ti,
        uint nt_n,
        uint nt_k,
        uint t0,
        uint t1,
        uint code_idx,
        float centre,
        uint lane)
    {
        switch (code_idx) {
            case 6u:  return QuantLinearTile16<Fitq2TrellisDecoder<6u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 9u:  return QuantLinearTile16<Fitq2TrellisDecoder<9u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 5u:  return QuantLinearTile16<Fitq2TrellisDecoder<5u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 10u: return QuantLinearTile16<Fitq2TrellisDecoder<10u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            case 2u:  return QuantLinearTile16<Fitq2TrellisDecoder<2u>, true>::gemv_tile16_acc_range_ti(xm, base_streams, ti, nt_n, nt_k, t0, t1, centre, lane);
            default:  return gemv_tile16_acc_range_ti_dyn(xm, base_streams, ti, nt_n, nt_k, t0, t1, code_idx, centre, lane);
        }
    }

    template <uint CodeIdx>
    static inline void decode_pair_tile_impl(
        device const uint* streams,
        ulong tile_idx,
        uint lane,
        thread uint& r0,
        thread uint& r1)
    {
        device const uint* tw = streams + tile_idx * ulong(Fitq2TrellisDecoder<CodeIdx>::kTileWords);
        typename Fitq2TrellisDecoder<CodeIdx>::LaneCtx ctx = Fitq2TrellisDecoder<CodeIdx>::make_ctx(lane);
        typename Fitq2TrellisDecoder<CodeIdx>::Regs regs;
        Fitq2TrellisDecoder<CodeIdx>::load_regs(tw, lane, regs);
        Fitq2TrellisDecoder<CodeIdx>::decode_pair(regs, ctx, r0, r1);
    }

    static inline void decode_pair_tile_dyn(
        device const uint* streams,
        ulong tile_idx,
        uint code_idx,
        uint lane,
        thread uint& r0,
        thread uint& r1)
    {
        switch (code_idx) {
            case 0u:  decode_pair_tile_impl<0u>(streams, tile_idx, lane, r0, r1); break;
            case 1u:  decode_pair_tile_impl<1u>(streams, tile_idx, lane, r0, r1); break;
            case 2u:  decode_pair_tile_impl<2u>(streams, tile_idx, lane, r0, r1); break;
            case 3u:  decode_pair_tile_impl<3u>(streams, tile_idx, lane, r0, r1); break;
            case 4u:  decode_pair_tile_impl<4u>(streams, tile_idx, lane, r0, r1); break;
            case 5u:  decode_pair_tile_impl<5u>(streams, tile_idx, lane, r0, r1); break;
            case 6u:  decode_pair_tile_impl<6u>(streams, tile_idx, lane, r0, r1); break;
            case 7u:  decode_pair_tile_impl<7u>(streams, tile_idx, lane, r0, r1); break;
            case 8u:  decode_pair_tile_impl<8u>(streams, tile_idx, lane, r0, r1); break;
            case 9u:  decode_pair_tile_impl<9u>(streams, tile_idx, lane, r0, r1); break;
            case 10u: decode_pair_tile_impl<10u>(streams, tile_idx, lane, r0, r1); break;
            case 11u: decode_pair_tile_impl<11u>(streams, tile_idx, lane, r0, r1); break;
            case 12u: decode_pair_tile_impl<12u>(streams, tile_idx, lane, r0, r1); break;
            case 13u: decode_pair_tile_impl<13u>(streams, tile_idx, lane, r0, r1); break;
            default:  decode_pair_tile_impl<14u>(streams, tile_idx, lane, r0, r1); break;
        }
    }
};

#endif
