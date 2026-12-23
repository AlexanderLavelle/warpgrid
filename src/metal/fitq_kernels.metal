#include <metal_stdlib>
using namespace metal;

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

struct FitqPlain8Params {
    uint M;
    uint N;
    uint K;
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
    uint2 tpg_v [[threads_per_threadgroup]])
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
    uint half_b = B >> 1u;
    for (uint h = 1u; h < B; h <<= 1u) {
        for (uint pair = tid; pair < half_b; pair += tpg) {
            uint grp = pair / h;
            uint j = grp * (h << 1u) + (pair - grp * h);
            float a = sbuf[j];
            float b = sbuf[j + h];
            sbuf[j] = a + b;
            sbuf[j + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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

kernel void fitq_packed_gemv_f32(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint ti [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n || tid >= 64u) return;
    uint lr = tid >> 2u;
    uint lc = (tid & 3u) << 2u;
    float acc = 0.0f;
    float c = p.centre;
    uint tile_base = ti * nt_k;
    for (uint tj = 0u; tj < nt_k; ++tj) {
        device const uint* tw = streams + (tile_base + tj) * p.W;
        uint r = fitq_decode_tile_step_u32(tw, p.code_id, tid);
        uint xoff = (tj << 4u) + lc;
        float q0 = float(r & 0xFFu) - c;
        float q1 = float((r >> 8u) & 0xFFu) - c;
        float q2 = float((r >> 16u) & 0xFFu) - c;
        float q3 = float((r >> 24u) & 0xFFu) - c;
        acc = fma(q0, x_rot[xoff + 0u], acc);
        acc = fma(q1, x_rot[xoff + 1u], acc);
        acc = fma(q2, x_rot[xoff + 2u], acc);
        acc = fma(q3, x_rot[xoff + 3u], acc);
    }
    acc += simd_shuffle_xor(acc, ushort(1));
    acc += simd_shuffle_xor(acc, ushort(2));
    if ((tid & 3u) == 0u) {
        uint row = (ti << 4u) + lr;
        y_tilde[row] = acc * p.unit * float(s_row[row]);
    }
}

kernel void fitq_packed_gemm_f32(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPackedParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]])
{
    uint tid = tid_v.x;
    uint ti = tg_pos.x;
    uint m = tg_pos.y;
    uint nt_n = p.N >> 4u;
    uint nt_k = p.K >> 4u;
    if (ti >= nt_n || m >= p.M || tid >= 64u) return;
    uint lr = tid >> 2u;
    uint lc = (tid & 3u) << 2u;
    device const float* xm = x_rot + m * p.K;
    float acc = 0.0f;
    float c = p.centre;
    uint tile_base = ti * nt_k;
    for (uint tj = 0u; tj < nt_k; ++tj) {
        device const uint* tw = streams + (tile_base + tj) * p.W;
        uint r = fitq_decode_tile_step_u32(tw, p.code_id, tid);
        uint xoff = (tj << 4u) + lc;
        float q0 = float(r & 0xFFu) - c;
        float q1 = float((r >> 8u) & 0xFFu) - c;
        float q2 = float((r >> 16u) & 0xFFu) - c;
        float q3 = float((r >> 24u) & 0xFFu) - c;
        acc = fma(q0, xm[xoff + 0u], acc);
        acc = fma(q1, xm[xoff + 1u], acc);
        acc = fma(q2, xm[xoff + 2u], acc);
        acc = fma(q3, xm[xoff + 3u], acc);
    }
    acc += simd_shuffle_xor(acc, ushort(1));
    acc += simd_shuffle_xor(acc, ushort(2));
    if ((tid & 3u) == 0u) {
        uint row = (ti << 4u) + lr;
        y_tilde[m * p.N + row] = acc * p.unit * float(s_row[row]);
    }
}

kernel void fitq_plain8_gemv_f32(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPlain8Params& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (row >= p.N) return;
    threadgroup float ssum[64];
    device const uchar* wrow = u8 + row * p.K;
    float acc = 0.0f;
    for (uint c = tid; c < p.K; c += tpg) {
        acc = fma(float(int(wrow[c]) - 128), x_rot[c], acc);
    }
    ssum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        y_tilde[row] = ssum[0] * float(s_row[row]);
    }
}

kernel void fitq_plain8_gemm_f32(
    device const float* x_rot [[buffer(0)]],
    device const uchar* u8 [[buffer(1)]],
    device const half* s_row [[buffer(2)]],
    device float* y_tilde [[buffer(3)]],
    constant FitqPlain8Params& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint row = tg_pos.x;
    uint m = tg_pos.y;
    if (row >= p.N || m >= p.M) return;
    threadgroup float ssum[64];
    device const float* xm = x_rot + m * p.K;
    device const uchar* wrow = u8 + row * p.K;
    float acc = 0.0f;
    for (uint c = tid; c < p.K; c += tpg) {
        acc = fma(float(int(wrow[c]) - 128), xm[c], acc);
    }
    ssum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) ssum[tid] += ssum[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        y_tilde[m * p.N + row] = ssum[0] * float(s_row[row]);
    }
}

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

kernel void fitq_fwht_rot_bf16_to_f32(
    device const bfloat* x [[buffer(0)]],
    device const uint* sign_bits [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant FitqRotParams& p [[buffer(3)]],
    threadgroup float* sbuf [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tpg_v [[threads_per_threadgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint blk_idx = tg_pos.x;
    uint m = tg_pos.y;
    uint B = p.block;
    uint base = blk_idx * B;
    if (m >= p.M || base >= p.D || B > 8192u) return;
    device const bfloat* xrow = x + m * p.D + base;
    device float* yrow = y + m * p.D + base;
    if (B <= 1u) {
        if (tid == 0u) {
            float v = float(xrow[0]);
            if (p.has_signs != 0u && (((sign_bits[base >> 5u] >> (base & 31u)) & 1u) != 0u)) v = -v;
            yrow[0] = v;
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
    uint half_b = B >> 1u;
    for (uint h = 1u; h < B; h <<= 1u) {
        for (uint pair = tid; pair < half_b; pair += tpg) {
            uint grp = pair / h;
            uint j = grp * (h << 1u) + (pair - grp * h);
            float a = sbuf[j];
            float b = sbuf[j + h];
            sbuf[j] = a + b;
            sbuf[j + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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
    uint2 tpg_v [[threads_per_threadgroup]])
{
    uint tid = tid_v.x;
    uint tpg = tpg_v.x;
    uint blk_idx = tg_pos.x;
    uint m = tg_pos.y;
    uint B = p.block;
    uint base = blk_idx * B;
    if (m >= p.M || base >= p.D || B > 8192u) return;
    uint off = m * p.D + base;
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
    for (uint i = tid; i < B; i += tpg) {
        sbuf[i] = x[off + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_b = B >> 1u;
    for (uint h = 1u; h < B; h <<= 1u) {
        for (uint pair = tid; pair < half_b; pair += tpg) {
            uint grp = pair / h;
            uint j = grp * (h << 1u) + (pair - grp * h);
            float a = sbuf[j];
            float b = sbuf[j + h];
            sbuf[j] = a + b;
            sbuf[j + h] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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

kernel void fitq_qwen4_moe_gate_up_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* topk_ids [[buffer(1)]],
    device const FitqExpertDesc* descs [[buffer(2)]],
    device const uint* gu_streams [[buffer(3)]],
    device const half* gu_srow [[buffer(4)]],
    device float* y_tilde [[buffer(5)]],
    constant FitqMoeGuParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tid_v [[thread_position_in_threadgroup]])
{
    uint tid = tid_v.x;
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.inter2 >> 4u;
    uint nt_k = p.D >> 4u;
    if (ti >= nt_n || slot >= p.T * p.K_top || tid >= 64u) return;
    int eid = topk_ids[slot];
    uint lr = tid >> 2u;
    uint lc = (tid & 3u) << 2u;
    if (eid < 0) {
        if ((tid & 3u) == 0u) y_tilde[ulong(slot) * ulong(p.inter2) + (ti << 4u) + lr] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    uint tok = slot / p.K_top;
    device const float* xm = x_rot + ulong(tok) * ulong(p.D);
    device const uint* base_st = gu_streams + d.gu_streams_off;
    float acc = 0.0f;
    float c = d.gu_centre;
    uint tile_base = ti * nt_k;
    for (uint tj = 0u; tj < nt_k; ++tj) {
        device const uint* tw = base_st + ulong(tile_base + tj) * ulong(d.gu_W);
        uint r = fitq_decode_tile_step_u32(tw, d.gu_code_id, tid);
        uint xoff = (tj << 4u) + lc;
        acc = fma(float(r & 0xFFu) - c, xm[xoff + 0u], acc);
        acc = fma(float((r >> 8u) & 0xFFu) - c, xm[xoff + 1u], acc);
        acc = fma(float((r >> 16u) & 0xFFu) - c, xm[xoff + 2u], acc);
        acc = fma(float((r >> 24u) & 0xFFu) - c, xm[xoff + 3u], acc);
    }
    acc += simd_shuffle_xor(acc, ushort(1));
    acc += simd_shuffle_xor(acc, ushort(2));
    if ((tid & 3u) == 0u) {
        uint row = (ti << 4u) + lr;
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
    uint tpg [[threads_per_threadgroup]])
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
        uint half_b = B_out >> 1u;
        float inv_sqrt = rsqrt(float(B_out));
        for (uint h = 1u; h < B_out; h <<= 1u) {
            for (uint idx = tid; idx < n_blk * half_b; idx += tpg) {
                uint b = idx / half_b;
                uint pair = idx - b * half_b;
                uint grp = pair / h;
                uint j = b * B_out + grp * (h << 1u) + (pair - grp * h);
                float a = sbuf[j];
                float bval = sbuf[j + h];
                sbuf[j] = a + bval;
                sbuf[j + h] = a - bval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
        uint half_b = B_in >> 1u;
        float inv_sqrt = rsqrt(float(B_in));
        for (uint h = 1u; h < B_in; h <<= 1u) {
            for (uint idx = tid; idx < n_blk * half_b; idx += tpg) {
                uint b = idx / half_b;
                uint pair = idx - b * half_b;
                uint grp = pair / h;
                uint j = b * B_in + grp * (h << 1u) + (pair - grp * h);
                float a = sbuf[j];
                float bval = sbuf[j + h];
                sbuf[j] = a + bval;
                sbuf[j + h] = a - bval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
    uint2 tid_v [[thread_position_in_threadgroup]])
{
    uint tid = tid_v.x;
    uint ti = tg_pos.x;
    uint slot = tg_pos.y;
    uint nt_n = p.D >> 4u;
    uint nt_k = p.inter >> 4u;
    if (ti >= nt_n || slot >= p.slots || tid >= 64u) return;
    int eid = topk_ids[slot];
    uint lr = tid >> 2u;
    uint lc = (tid & 3u) << 2u;
    if (eid < 0) {
        if ((tid & 3u) == 0u) dn_tilde[ulong(slot) * ulong(p.D) + (ti << 4u) + lr] = 0.0f;
        return;
    }
    FitqExpertDesc d = descs[uint(eid)];
    device const float* xm = act_rot + ulong(slot) * ulong(p.inter);
    device const uint* base_st = dn_streams + d.dn_streams_off;
    float acc = 0.0f;
    float c = d.dn_centre;
    uint tile_base = ti * nt_k;
    for (uint tj = 0u; tj < nt_k; ++tj) {
        device const uint* tw = base_st + ulong(tile_base + tj) * ulong(d.dn_W);
        uint r = fitq_decode_tile_step_u32(tw, d.dn_code_id, tid);
        uint xoff = (tj << 4u) + lc;
        acc = fma(float(r & 0xFFu) - c, xm[xoff + 0u], acc);
        acc = fma(float((r >> 8u) & 0xFFu) - c, xm[xoff + 1u], acc);
        acc = fma(float((r >> 16u) & 0xFFu) - c, xm[xoff + 2u], acc);
        acc = fma(float((r >> 24u) & 0xFFu) - c, xm[xoff + 3u], acc);
    }
    acc += simd_shuffle_xor(acc, ushort(1));
    acc += simd_shuffle_xor(acc, ushort(2));
    if ((tid & 3u) == 0u) {
        uint row = (ti << 4u) + lr;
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
    uint2 tpg_v [[threads_per_threadgroup]])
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
    uint half_b = B >> 1u;
    for (uint k = 0u; k < p.K_top; ++k) {
        uint slot = tok * p.K_top + k;
        int eid = topk_ids[slot];
        if (eid < 0) continue;
        float wt = topk_w[slot];
        FitqExpertDesc d = descs[uint(eid)];
        device const float* src = dn_tilde + ulong(slot) * ulong(p.D) + base;
        for (uint i = tid; i < B; i += tpg) sbuf[i] = src[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 1u; h < B; h <<= 1u) {
            for (uint pair = tid; pair < half_b; pair += tpg) {
                uint grp = pair / h;
                uint j = grp * (h << 1u) + (pair - grp * h);
                float a = sbuf[j];
                float bval = sbuf[j + h];
                sbuf[j] = a + bval;
                sbuf[j + h] = a - bval;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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
