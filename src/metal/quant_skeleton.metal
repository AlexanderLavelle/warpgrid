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

template <typename TileDecoder>
struct QuantLinearTile16 {
    static inline float gemv_tile16_acc_range(
        device const float* xm,
        device const uint* base_streams,
        uint tile_base,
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
        device const uint* tw = base_streams + ulong(tile_base + tj_start) * ulong(TileDecoder::kTileWords);
        typename TileDecoder::Regs cur_regs;
        TileDecoder::load_regs(tw, lane, cur_regs);
        for (uint tj = tj_start; tj + 1u < tj_end; ++tj) {
            typename TileDecoder::Regs next_regs;
            TileDecoder::load_regs(tw + TileDecoder::kTileWords, lane, next_regs);
            uint r0, r1;
            TileDecoder::decode_pair(cur_regs, ctx, r0, r1);
            uint xoff = (tj << 4u) + k_off;
            float4 x0 = *reinterpret_cast<device const float4*>(xm + xoff);
            float4 x1 = *reinterpret_cast<device const float4*>(xm + xoff + 4u);
            float4 q0 = float4(as_type<uchar4>(r0)) - c4;
            float4 q1 = float4(as_type<uchar4>(r1)) - c4;
            acc += dot(q0, x0) + dot(q1, x1);
            cur_regs = next_regs;
            tw += TileDecoder::kTileWords;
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
        threadgroup float* s_part)
    {
        uint chunk = (nt_k + 3u) >> 2u;
        uint t0 = sg_id * chunk;
        uint t1 = min(t0 + chunk, nt_k);
        float acc = gemv_tile16_acc_range(xm, base_streams, ti * nt_k, t0, t1, centre, lane);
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
        threadgroup float* s_part)
    {
        uint chunk = (nt_k + 7u) >> 3u;
        uint t0 = sg_id * chunk;
        uint t1 = min(t0 + chunk, nt_k);
        float acc = gemv_tile16_acc_range(xm, base_streams, ti * nt_k, t0, t1, centre, lane);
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
        uint nt_k = K >> 4u;
        uint ti = (blk128 << 3u) + sg_id;
        float acc = gemv_tile16_acc(xm, streams, ti * nt_k, nt_k, centre, lane);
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
                    device const uint* tw = streams + ulong(ti * nt_k + tj) * ulong(TileDecoder::kTileWords);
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

template <typename DynamicDecoder>
struct QuantMoE {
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
        uint nt_k = D >> 4u;
        uint base_out = blk_in * dn_rot_in;
        uint n_sub128 = dn_rot_in >> 7u;

        for (uint sb = 0u; sb < n_sub128; ++sb) {
            uint g_blk128 = (base_out >> 7u) + sb;
            uint g_ti = (g_blk128 << 3u) + sg_id;
            float acc_g = DynamicDecoder::gemv_tile16_acc_dyn(x_rot, gu_streams, g_ti * nt_k, nt_k, code_id, centre, lane);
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
            float acc_u = DynamicDecoder::gemv_tile16_acc_dyn(x_rot, gu_streams, u_ti * nt_k, nt_k, code_id, centre, lane);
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
        threadgroup float* s_yh)
    {
        uint nt_k = D >> 4u;
        uint ti = (blk128 << 3u) + sg_id;
        float acc = DynamicDecoder::gemv_tile16_acc_dyn(x_rot, gu_streams, ti * nt_k, nt_k, code_id, centre, lane);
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
        threadgroup float* s_yh)
    {
        uint nt_k = inter >> 4u;
        uint ti = (blk128 << 3u) + sg_id;
        float acc = DynamicDecoder::gemv_tile16_acc_dyn(act_rot, dn_streams, ti * nt_k, nt_k, code_id, centre, lane);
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

#endif
