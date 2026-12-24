#pragma once
#include "cuda/quant_skeleton.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

namespace ink {
namespace hy4_cuda {

/** Embeds token ids from BF16 table `[V, H]` and replicates across `hc` residual streams `[T, hc, H]`. */
__global__ void hy4_embed_ihc_kernel(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ embed_w,
    __nv_bfloat16* __restrict__ hc_res,
    int T,
    int hc,
    int H,
    int vocab_size) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    int tok = tokens[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const __nv_bfloat16 v = embed_w[static_cast<size_t>(tok) * H + d];
    for (int c = 0; c < hc; ++c) {
        hc_res[(static_cast<size_t>(t) * hc + c) * H + d] = v;
    }
}

/** RMSNorm over rows `[T, H]` with BF16 weight `w` and epsilon `eps`. */
__global__ void hy4_rmsnorm_bf16_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* y,
    int T,
    int H,
    float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* rx = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* ry = y + static_cast<size_t>(t) * H;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(rx[d]);
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float warp_sums[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) tot += warp_sums[i];
        warp_sums[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float inv = warp_sums[0];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        ry[d] = __float2bfloat16(__bfloat162float(rx[d]) * inv * __bfloat162float(w[d]));
    }
}

/** iHC pre-layer reducing `[T, hc, H]` into `[T, H]` and emitting `post[T, hc]`. */
__global__ void hy4_ihc_pre_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    __nv_bfloat16* __restrict__ out_y,
    float* __restrict__ out_post,
    int T,
    int hc,
    int H,
    float magnitude,
    float hc_eps,
    float norm_eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int flat = hc * H;
    const __nv_bfloat16* xt = x + static_cast<size_t>(t) * flat;

    float sq = 0.0f;
    float dots[16];
    const int mix_dim = 2 * hc;
    for (int m = 0; m < mix_dim; ++m) dots[m] = 0.0f;

    for (int i = threadIdx.x; i < flat; i += blockDim.x) {
        const float xv = __bfloat162float(xt[i]);
        sq += xv * xv;
        for (int m = 0; m < mix_dim; ++m) {
            dots[m] += xv * hc_fn[static_cast<size_t>(m) * flat + i];
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
        for (int m = 0; m < mix_dim; ++m) {
            dots[m] += __shfl_xor_sync(0xFFFFFFFFu, dots[m], mask);
        }
    }
    __shared__ float s_sq[32];
    __shared__ float s_dots[16][32];
    __shared__ float s_pre[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_sq[warp] = sq;
        for (int m = 0; m < mix_dim; ++m) s_dots[m][warp] = dots[m];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float tot_sq = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot_sq += s_sq[w];
        const float inv = rsqrtf(tot_sq / static_cast<float>(flat) + norm_eps);
        const float sc_pre = hc_scale[0];
        const float sc_post = hc_scale[1];
        for (int m = 0; m < mix_dim; ++m) {
            float tot_d = 0.0f;
            for (int w = 0; w < nwarps; ++w) tot_d += s_dots[m][w];
            const float mv = tot_d * inv;
            if (m < hc) {
                const float lg = mv * sc_pre + hc_base[m];
                s_pre[m] = 1.0f / (1.0f + expf(-lg)) + hc_eps;
            } else {
                const int c = m - hc;
                const float lg = mv * sc_post + hc_base[m];
                out_post[static_cast<size_t>(t) * hc + c] = magnitude / (1.0f + expf(-lg)) + hc_eps;
            }
        }
    }
    __syncthreads();
    __nv_bfloat16* yt = out_y + static_cast<size_t>(t) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            acc += s_pre[c] * __bfloat162float(xt[static_cast<size_t>(c) * H + d]);
        }
        yt[d] = __float2bfloat16(acc);
    }
}

/** iHC post-layer updating `residual[t, c, d] += post[t, c] * sub_out[t, d]`. */
__global__ void hy4_ihc_post_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ residual,
    int T,
    int hc,
    int H) {
    const int t = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    const float sv = __bfloat162float(sub_out[static_cast<size_t>(t) * H + d]);
    for (int c = 0; c < hc; ++c) {
        const float p = post[static_cast<size_t>(t) * hc + c];
        const size_t idx = (static_cast<size_t>(t) * hc + c) * H + d;
        residual[idx] = __float2bfloat16(__bfloat162float(residual[idx]) + p * sv);
    }
}

/** iHC head layer merging `[T, hc, H]` into `[T, H]`. */
__global__ void hy4_ihc_head_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_scale,
    const float* __restrict__ hc_head_base,
    __nv_bfloat16* __restrict__ out_y,
    int T,
    int hc,
    int H,
    float hc_eps,
    float norm_eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int flat = hc * H;
    const __nv_bfloat16* xt = x + static_cast<size_t>(t) * flat;
    float sq = 0.0f;
    float dots[8];
    for (int c = 0; c < hc; ++c) dots[c] = 0.0f;
    for (int i = threadIdx.x; i < flat; i += blockDim.x) {
        const float xv = __bfloat162float(xt[i]);
        sq += xv * xv;
        for (int c = 0; c < hc; ++c) {
            dots[c] += xv * hc_head_fn[static_cast<size_t>(c) * flat + i];
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
        for (int c = 0; c < hc; ++c) {
            dots[c] += __shfl_xor_sync(0xFFFFFFFFu, dots[c], mask);
        }
    }
    __shared__ float s_sq[32];
    __shared__ float s_dots[8][32];
    __shared__ float s_pre[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_sq[warp] = sq;
        for (int c = 0; c < hc; ++c) s_dots[c][warp] = dots[c];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        float tot_sq = 0.0f;
        for (int w = 0; w < nwarps; ++w) tot_sq += s_sq[w];
        const float inv = rsqrtf(tot_sq / static_cast<float>(flat) + norm_eps);
        const float sc = hc_head_scale[0];
        for (int c = 0; c < hc; ++c) {
            float tot_d = 0.0f;
            for (int w = 0; w < nwarps; ++w) tot_d += s_dots[c][w];
            const float lg = tot_d * inv * sc + hc_head_base[c];
            s_pre[c] = 1.0f / (1.0f + expf(-lg)) + hc_eps;
        }
    }
    __syncthreads();
    __nv_bfloat16* yt = out_y + static_cast<size_t>(t) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            acc += s_pre[c] * __bfloat162float(xt[static_cast<size_t>(c) * H + d]);
        }
        yt[d] = __float2bfloat16(acc);
    }
}

/** Looks up Engram embeddings for local heads and applies per-head RMSNorm `[T, local_heads * D]`. */
__global__ void hy4_engram_lookup_norm_kernel(
    const int32_t* __restrict__ hashes,
    const void* __restrict__ table,
    const __nv_bfloat16* __restrict__ table_scale,
    const __nv_bfloat16* __restrict__ head_norms,
    __nv_bfloat16* __restrict__ out_x,
    int T,
    int total_heads,
    int head_start,
    int local_heads,
    int64_t vocab_start,
    int64_t vocab_end,
    int D,
    bool fp8_table,
    float eps) {
    const int t = blockIdx.y;
    const int lh = blockIdx.x;
    if (t >= T || lh >= local_heads) return;
    const int gh = head_start + lh;
    const int32_t bucket = hashes[static_cast<size_t>(t) * total_heads + gh];
    __nv_bfloat16* dst = out_x + (static_cast<size_t>(t) * local_heads + lh) * D;
    if (bucket < 0 || static_cast<int64_t>(bucket) < vocab_start || static_cast<int64_t>(bucket) >= vocab_end) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = __float2bfloat16(0.0f);
        return;
    }
    const int64_t local_row = static_cast<int64_t>(bucket) - vocab_start;
    const __nv_bfloat16* nw = head_norms + static_cast<size_t>(lh) * D;
    float sum_sq = 0.0f;
    float vals[4];
    int n_own = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = 0.0f;
        if (fp8_table) {
            const uint8_t b = static_cast<const uint8_t*>(table)[local_row * D + d];
            const __nv_fp8_e4m3 f8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
            const float sc = table_scale ? __bfloat162float(table_scale[local_row]) : 1.0f;
            v = static_cast<float>(f8) * sc;
        } else {
            v = __bfloat162float(static_cast<const __nv_bfloat16*>(table)[local_row * D + d]);
        }
        if (n_own < 4) vals[n_own++] = v;
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float s_sq[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_sq[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_sq[0];
    int idx = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = (idx < n_own) ? vals[idx++] : 0.0f;
        dst[d] = __float2bfloat16(v * inv * __bfloat162float(nw[d]));
    }
}

/** Applies Engram bias, per-stream query/key RMSNorm gating, `unified_pre_gamma`, and adds into `hc_res`. */
__global__ void hy4_engram_gate_add_kernel(
    const __nv_bfloat16* __restrict__ proj,
    const __nv_bfloat16* __restrict__ proj_b,
    const __nv_bfloat16* __restrict__ key_norm_w,
    const __nv_bfloat16* __restrict__ query_norm_w,
    const __nv_bfloat16* __restrict__ pre_gamma,
    const __nv_bfloat16* __restrict__ hc_scales,
    __nv_bfloat16* __restrict__ hc_res,
    int T,
    int hc,
    int H,
    float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int n_proj = hc + 1;
    const __nv_bfloat16* pt = proj + static_cast<size_t>(t) * n_proj * H;
    const __nv_bfloat16* v_row = pt + static_cast<size_t>(hc) * H;
    const __nv_bfloat16* v_bias = proj_b + static_cast<size_t>(hc) * H;

    float v_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float vv = __bfloat162float(v_row[d]) + __bfloat162float(v_bias[d]);
        v_sq += vv * vv;
    }
    for (int mask = 16; mask > 0; mask >>= 1) v_sq += __shfl_xor_sync(0xFFFFFFFFu, v_sq, mask);
    __shared__ float s_buf[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_buf[warp] = v_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_buf[w];
        s_buf[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float v_inv = s_buf[0];

    const float inv_sqrt_h = rsqrtf(static_cast<float>(H));
    for (int c = 0; c < hc; ++c) {
        __nv_bfloat16* rc = hc_res + (static_cast<size_t>(t) * hc + c) * H;
        const __nv_bfloat16* kc = pt + static_cast<size_t>(c) * H;
        const __nv_bfloat16* kb = proj_b + static_cast<size_t>(c) * H;
        const __nv_bfloat16* qw = query_norm_w + static_cast<size_t>(c) * H;
        const __nv_bfloat16* kw = key_norm_w + static_cast<size_t>(c) * H;

        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float qv = __bfloat162float(rc[d]);
            const float kv = __bfloat162float(kc[d]) + __bfloat162float(kb[d]);
            q_sq += qv * qv;
            k_sq += kv * kv;
        }
        for (int mask = 16; mask > 0; mask >>= 1) {
            q_sq += __shfl_xor_sync(0xFFFFFFFFu, q_sq, mask);
            k_sq += __shfl_xor_sync(0xFFFFFFFFu, k_sq, mask);
        }
        __shared__ float s_q[32];
        __shared__ float s_k[32];
        if (lane == 0) {
            s_q[warp] = q_sq;
            s_k[warp] = k_sq;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float tq = 0.0f, tk = 0.0f;
            const int nwarps = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nwarps; ++w) {
                tq += s_q[w];
                tk += s_k[w];
            }
            s_q[0] = rsqrtf(tq / static_cast<float>(H) + eps);
            s_k[0] = rsqrtf(tk / static_cast<float>(H) + eps);
        }
        __syncthreads();
        const float q_inv = s_q[0];
        const float k_inv = s_k[0];

        float dot = 0.0f;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float qn = __bfloat162float(rc[d]) * q_inv * __bfloat162float(qw[d]);
            const float kn = (__bfloat162float(kc[d]) + __bfloat162float(kb[d])) * k_inv * __bfloat162float(kw[d]);
            dot += qn * kn;
        }
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
        if (lane == 0) s_buf[warp] = dot;
        __syncthreads();
        if (threadIdx.x == 0) {
            float td = 0.0f;
            const int nwarps = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nwarps; ++w) td += s_buf[w];
            s_buf[0] = 1.0f / (1.0f + expf(-td * inv_sqrt_h));
        }
        __syncthreads();
        const float alpha = s_buf[0];
        const __nv_bfloat16* sc_c = hc_scales + static_cast<size_t>(c) * H;
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            const float vn = (__bfloat162float(v_row[d]) + __bfloat162float(v_bias[d])) * v_inv * __bfloat162float(pre_gamma[d]);
            const float delta = alpha * __bfloat162float(sc_c[d]) * vn;
            rc[d] = __float2bfloat16(__bfloat162float(rc[d]) + delta);
        }
        __syncthreads();
    }
}

/** RMSNorms `c_kv[512]` and applies RoPE to `k_pe[64]`, writing `[576]` into `kv_cache[pos]`. */
__global__ void hy4_mla_prep_kv_rope_kernel(
    const __nv_bfloat16* __restrict__ kv_a,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    __nv_bfloat16* __restrict__ kv_cache,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int kv_rank,
    int rope_dim,
    float rope_theta,
    float eps,
    bool rope_interleaved) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos_i = (d_pos != nullptr ? d_pos[0] : start_pos) + t;
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* src = kv_a + static_cast<size_t>(t) * kv_stride;
    __nv_bfloat16* dst = kv_cache + static_cast<size_t>(pos_i) * kv_stride;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    __shared__ float s_sq[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(kv_rank) + eps);
    }
    __syncthreads();
    const float inv = s_sq[0];
    for (int d = threadIdx.x; d < kv_rank; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv * __bfloat162float(kv_norm_w[d]));
    }
    const int half_r = rope_dim / 2;
    const float pos = static_cast<float>(pos_i);
    for (int i = threadIdx.x; i < half_r; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = pos * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const int i0 = rope_interleaved ? (2 * i) : i;
        const int i1 = rope_interleaved ? (2 * i + 1) : (half_r + i);
        const float x0 = __bfloat162float(src[kv_rank + i0]);
        const float x1 = __bfloat162float(src[kv_rank + i1]);
        dst[kv_rank + i0] = __float2bfloat16(x0 * c - x1 * s);
        dst[kv_rank + i1] = __float2bfloat16(x1 * c + x0 * s);
    }
}

/** Applies RoPE to `q_pe[64]` from `q_b` and writes into `q_mla[t, h, kv_rank .. kv_rank+rope_dim)`. */
__global__ void hy4_mla_q_rope_write_kernel(
    const __nv_bfloat16* __restrict__ q_b,
    __nv_bfloat16* __restrict__ q_mla,
    int T,
    int local_heads,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int qk_nope,
    int rope_dim,
    int kv_rank,
    float rope_theta,
    bool rope_interleaved) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (t >= T || h >= local_heads) return;
    const int qk_dim = qk_nope + rope_dim;
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* src = q_b + (static_cast<size_t>(t) * local_heads + h) * qk_dim + qk_nope;
    __nv_bfloat16* dst = q_mla + (static_cast<size_t>(t) * local_heads + h) * kv_stride + kv_rank;
    const int half_r = rope_dim / 2;
    const float pos = static_cast<float>((d_pos != nullptr ? d_pos[0] : start_pos) + t);
    for (int i = threadIdx.x; i < half_r; i += blockDim.x) {
        const float freq = powf(rope_theta, -static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float ang = pos * freq;
        const float c = cosf(ang);
        const float s = sinf(ang);
        const int i0 = rope_interleaved ? (2 * i) : i;
        const int i1 = rope_interleaved ? (2 * i + 1) : (half_r + i);
        const float x0 = __bfloat162float(src[i0]);
        const float x1 = __bfloat162float(src[i1]);
        dst[i0] = __float2bfloat16(x0 * c - x1 * s);
        dst[i1] = __float2bfloat16(x1 * c + x0 * s);
    }
}

/** Absorbs `W_UK` into `q_nope` with SMEM-cached `q_nope[192]` and coalesced `kv_rank` loads. */
__global__ void hy4_mla_absorb_q_kernel(
    const __nv_bfloat16* __restrict__ q_b,
    const __nv_bfloat16* __restrict__ kv_b,
    __nv_bfloat16* __restrict__ q_mla,
    int T,
    int local_heads,
    int qk_nope,
    int rope_dim,
    int v_dim,
    int kv_rank) {
    const int t = blockIdx.z;
    const int h = blockIdx.y;
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || h >= local_heads) return;
    const int qk_dim = qk_nope + rope_dim;
    const int kv_stride = kv_rank + rope_dim;
    const __nv_bfloat16* qn = q_b + (static_cast<size_t>(t) * local_heads + h) * qk_dim;
    __shared__ float s_qn[256];
    for (int d = threadIdx.x; d < qk_nope; d += blockDim.x) {
        s_qn[d] = __bfloat162float(qn[d]);
    }
    __syncthreads();
    if (r >= kv_rank) return;
    const __nv_bfloat16* wuk = kv_b + static_cast<size_t>(h) * (qk_nope + v_dim) * kv_rank + r;
    float acc = 0.0f;
    #pragma unroll 4
    for (int d = 0; d < qk_nope; ++d) {
        acc += s_qn[d] * __bfloat162float(wuk[static_cast<size_t>(d) * kv_rank]);
    }
    q_mla[(static_cast<size_t>(t) * local_heads + h) * kv_stride + r] = __float2bfloat16(acc);
}

/** Online-softmax MLA attention supporting SWA window, sparse IndexPool top-k, and learnable sink. */
__global__ void hy4_mla_attn_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const __nv_bfloat16* __restrict__ kv_cache,
    const float* __restrict__ learnable_sink,
    const int32_t* __restrict__ sparse_topk,
    __nv_bfloat16* __restrict__ attn_lat,
    int T,
    int local_heads,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int kv_rank,
    int rope_dim,
    int sliding_window,
    int sparse_k,
    float softmax_scale) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (t >= T || h >= local_heads) return;
    const int kv_stride = kv_rank + rope_dim;
    const int cur_pos = (d_pos != nullptr ? d_pos[0] : start_pos) + t;
    const __nv_bfloat16* q = q_mla + (static_cast<size_t>(t) * local_heads + h) * kv_stride;
    __nv_bfloat16* out = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kv_rank;

    int j_start = 0;
    int j_count = cur_pos + 1;
    const bool use_sparse = (sparse_topk != nullptr && sparse_k > 0 && cur_pos + 1 > sparse_k);
    if (!use_sparse && sliding_window > 0 && cur_pos + 1 > sliding_window) {
        j_start = cur_pos + 1 - sliding_window;
        j_count = sliding_window;
    }
    const int n_iter = use_sparse ? sparse_k : j_count;

    float m = learnable_sink ? learnable_sink[h] : -CUDART_INF_F;
    float l = learnable_sink ? 1.0f : 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int d0 = threadIdx.x;
    const int d1 = threadIdx.x + 256;

    __shared__ float s_dot[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int idx = 0; idx < n_iter; ++idx) {
        const int j = use_sparse ? sparse_topk[static_cast<size_t>(t) * sparse_k + idx] : (j_start + idx);
        if (j < 0 || j > cur_pos) continue;
        const __nv_bfloat16* kv = kv_cache + static_cast<size_t>(j) * kv_stride;
        float partial = 0.0f;
        for (int d = threadIdx.x; d < kv_stride; d += blockDim.x) {
            partial += __bfloat162float(q[d]) * __bfloat162float(kv[d]);
        }
        for (int mask = 16; mask > 0; mask >>= 1) partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
        if (lane == 0) s_dot[warp] = partial;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_dot[w];
            s_dot[0] = tot * softmax_scale;
        }
        __syncthreads();
        const float score = s_dot[0];
        const float m_new = fmaxf(m, score);
        const float scale_old = expf(m - m_new);
        const float w_new = expf(score - m_new);
        l = l * scale_old + w_new;
        acc0 = acc0 * scale_old + w_new * __bfloat162float(kv[d0]);
        if (d1 < kv_rank) acc1 = acc1 * scale_old + w_new * __bfloat162float(kv[d1]);
        m = m_new;
        __syncthreads();
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[d0] = __float2bfloat16(acc0 * inv_l);
    if (d1 < kv_rank) out[d1] = __float2bfloat16(acc1 * inv_l);
}

/** Warp-cooperative fused un-absorb `W_UV` and elementwise Gated MLA sigmoid multiplication. */
__global__ void hy4_mla_unabsorb_v_gate_kernel(
    const __nv_bfloat16* __restrict__ attn_lat,
    const __nv_bfloat16* __restrict__ kv_b,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ attn_v,
    int T,
    int local_heads,
    int qk_nope,
    int v_dim,
    int kv_rank) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int vd = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= T || h >= local_heads) return;
    const __nv_bfloat16* lat = attn_lat + (static_cast<size_t>(t) * local_heads + h) * kv_rank;
    __shared__ __nv_bfloat16 s_lat[512];
    for (int i = threadIdx.x * 8; i < kv_rank; i += blockDim.x * 8) {
        *reinterpret_cast<float4*>(s_lat + i) = *reinterpret_cast<const float4*>(lat + i);
    }
    __syncthreads();
    if (vd >= v_dim) return;
    const __nv_bfloat16* wuv = kv_b + (static_cast<size_t>(h) * (qk_nope + v_dim) + qk_nope + vd) * kv_rank;
    float acc = 0.0f;
    for (int r = lane * 8; r < kv_rank; r += 256) {
        const float4 l4 = *reinterpret_cast<const float4*>(s_lat + r);
        const float4 w4 = *reinterpret_cast<const float4*>(wuv + r);
        const __nv_bfloat16* lp = reinterpret_cast<const __nv_bfloat16*>(&l4);
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&w4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += __bfloat162float(lp[i]) * __bfloat162float(wp[i]);
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) {
        const size_t out_idx = (static_cast<size_t>(t) * local_heads + h) * v_dim + vd;
        if (gate != nullptr) {
            const float g = __bfloat162float(gate[out_idx]);
            acc *= 1.0f / (1.0f + expf(-g));
        }
        attn_v[out_idx] = __float2bfloat16(acc);
    }
}

/** RMSNorms IndexPool token keys `[T, D]` and writes into `idx_token_k_cache[start_pos .. start_pos+T)`. */
__global__ void hy4_indexpool_token_k_kernel(
    const __nv_bfloat16* __restrict__ raw_k,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ k_cache,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int D,
    float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos_i = (d_pos != nullptr ? d_pos[0] : start_pos) + t;
    const __nv_bfloat16* src = raw_k + static_cast<size_t>(t) * D;
    __nv_bfloat16* dst = k_cache + static_cast<size_t>(pos_i) * D;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = __bfloat162float(src[d]);
        sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    __shared__ float s_sq[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_sq[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv * __bfloat162float(norm_w[d]));
    }
}

/** Gated key pooling for IndexPool groups `[g_start .. g_end)` of size `R` into `idx_pool_k_cache`. */
__global__ void hy4_indexpool_gated_pool_kernel(
    const __nv_bfloat16* __restrict__ token_k_cache,
    const float* __restrict__ kv_proj,
    const float* __restrict__ kg_proj,
    const float* __restrict__ ape,
    const float* __restrict__ key_norm,
    __nv_bfloat16* __restrict__ pool_k_cache,
    int g_start,
    int n_groups,
    int R,
    int D,
    float eps) {
    const int g = g_start + blockIdx.x;
    if (blockIdx.x >= n_groups) return;
    const int d = threadIdx.x;
    if (d >= D) return;

    float vals[16];
    float gates[16];
    float peak = -CUDART_INF_F;
    for (int r = 0; r < R; ++r) {
        const __nv_bfloat16* tk = token_k_cache + static_cast<size_t>(g * R + r) * D;
        float v_acc = 0.0f;
        float g_acc = 0.0f;
        const float* wv = kv_proj + static_cast<size_t>(d) * D;
        const float* wg = kg_proj + static_cast<size_t>(d) * D;
        for (int j = 0; j < D; ++j) {
            const float x = __bfloat162float(tk[j]);
            v_acc += x * wv[j];
            g_acc += x * wg[j];
        }
        g_acc += ape[static_cast<size_t>(r) * D + d];
        vals[r] = v_acc;
        gates[r] = g_acc;
        if (g_acc > peak) peak = g_acc;
    }
    float total = 0.0f;
    for (int r = 0; r < R; ++r) total += expf(gates[r] - peak);
    float pooled = 0.0f;
    for (int r = 0; r < R; ++r) pooled += (expf(gates[r] - peak) / total) * vals[r];

    float sq = pooled * pooled;
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, mask);
    __shared__ float s_sq[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_sq[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nwarps = (D + 31) >> 5;
        for (int w = 0; w < nwarps; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    pool_k_cache[static_cast<size_t>(g) * D + d] = __float2bfloat16(pooled * s_sq[0] * key_norm[d]);
}

/** Scores IndexPool groups for each token `t` and selects top-`group_topk` groups expanded to `candidate_topk` token indices. */
__global__ void hy4_indexpool_score_topk_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ idx_w,
    const __nv_bfloat16* __restrict__ pool_k_cache,
    float* __restrict__ scores_buf,
    int32_t* __restrict__ out_topk,
    int T,
    int start_pos,
    int n_idx_heads,
    int D,
    int R,
    int group_topk,
    int candidate_topk,
    int max_groups) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int cur_pos = start_pos + t;
    const int n_full_groups = (cur_pos + 1) / R;
    float* sc = scores_buf + static_cast<size_t>(t) * max_groups;
    const __nv_bfloat16* qt = idx_q + static_cast<size_t>(t) * n_idx_heads * D;
    const __nv_bfloat16* wt = idx_w + static_cast<size_t>(t) * n_idx_heads;

    for (int g = threadIdx.x; g < n_full_groups; g += blockDim.x) {
        const __nv_bfloat16* pk = pool_k_cache + static_cast<size_t>(g) * D;
        float tot = 0.0f;
        for (int h = 0; h < n_idx_heads; ++h) {
            float dot = 0.0f;
            const __nv_bfloat16* qh = qt + static_cast<size_t>(h) * D;
            for (int d = 0; d < D; ++d) dot += __bfloat162float(qh[d]) * __bfloat162float(pk[d]);
            tot += __bfloat162float(wt[h]) * fmaxf(dot, 0.0f);
        }
        sc[g] = tot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t* dst = out_topk + static_cast<size_t>(t) * candidate_topk;
        int written = 0;
        const int tail_start = n_full_groups * R;
        for (int p = tail_start; p <= cur_pos && written < candidate_topk; ++p) {
            dst[written++] = p;
        }
        const int want_groups = min(n_full_groups, (candidate_topk - written) / R);
        for (int k = 0; k < want_groups; ++k) {
            int best_g = -1;
            float best_s = -CUDART_INF_F;
            for (int g = 0; g < n_full_groups; ++g) {
                if (sc[g] > best_s) {
                    best_s = sc[g];
                    best_g = g;
                }
            }
            if (best_g < 0) break;
            sc[best_g] = -CUDART_INF_F;
            for (int r = 0; r < R && written < candidate_topk; ++r) {
                dst[written++] = best_g * R + r;
            }
        }
        while (written < candidate_topk) dst[written++] = -1;
    }
}

/** Vectorized 128-bit FP8 E4M3FN `128x128` block-scaled dequantization to BF16 for Tensor Core GEMM. */
__global__ void hy4_fp8_b128_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int K,
    int block_r,
    int block_c) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total4 = (static_cast<size_t>(N) * K) >> 2;
    if (idx4 >= total4) return;
    const size_t elem = idx4 << 2;
    const int r = static_cast<int>(elem / K);
    const int c = static_cast<int>(elem % K);
    const int scale_cols = (K + block_c - 1) / block_c;
    const float sc = __bfloat162float(w_scale[static_cast<size_t>(r / block_r) * scale_cols + (c / block_c)]);
    const uint32_t w4 = reinterpret_cast<const uint32_t*>(w_fp8)[idx4];
    __nv_bfloat16 out4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = static_cast<uint8_t>((w4 >> (8 * i)) & 0xFFu);
        const __nv_fp8_e4m3 f8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
        out4[i] = __float2bfloat16(static_cast<float>(f8) * sc);
    }
    *reinterpret_cast<uint2*>(out_bf16 + elem) = *reinterpret_cast<const uint2*>(out4);
}

/** Vectorized 128-bit warp-cooperative `compressed-tensors` FP8 E4M3FN `128x128` block-scaled GEMV. */
__global__ void hy4_fp8_b128_linear_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const __nv_bfloat16* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int T,
    int N,
    int K,
    int block_r,
    int block_c) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int t = blockIdx.y;
    if (t >= T || row >= N) return;

    const int scale_cols = (K + block_c - 1) / block_c;
    const int sr = row / block_r;
    const __nv_bfloat16* xt = x + static_cast<size_t>(t) * K;
    const uint8_t* wr = w_fp8 + static_cast<size_t>(row) * K;
    const __nv_bfloat16* srow = w_scale + static_cast<size_t>(sr) * scale_cols;

    float acc = 0.0f;
    for (int c = lane * 16; c < K; c += 512) {
        const float sc = __bfloat162float(srow[c / block_c]);
        const uint4 w16 = *reinterpret_cast<const uint4*>(wr + c);
        const float4 xa = *reinterpret_cast<const float4*>(xt + c);
        const float4 xb = *reinterpret_cast<const float4*>(xt + c + 8);
        const uint32_t words[4] = {w16.x, w16.y, w16.z, w16.w};
        const __nv_bfloat16* xpa = reinterpret_cast<const __nv_bfloat16*>(&xa);
        const __nv_bfloat16* xpb = reinterpret_cast<const __nv_bfloat16*>(&xb);
        float sub = 0.0f;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t w4 = words[g];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t b = static_cast<uint8_t>((w4 >> (8 * i)) & 0xFFu);
                const __nv_fp8_e4m3 f8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
                sub += static_cast<float>(f8) * __bfloat162float(xpa[g * 4 + i]);
            }
        }
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t w4 = words[2 + g];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t b = static_cast<uint8_t>((w4 >> (8 * i)) & 0xFFu);
                const __nv_fp8_e4m3 f8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
                sub += static_cast<float>(f8) * __bfloat162float(xpb[g * 4 + i]);
            }
        }
        acc += sub * sc;
    }
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) y[static_cast<size_t>(t) * N + row] = __float2bfloat16(acc);
}

/** Elementwise SwiGLU `out[i] = silu(gate[i]) * up[i]` with optional clamping. */
__global__ void hy4_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n,
    float limit) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

/** LatentMoE sigmoid + expert-bias top-K router writing `out_ids[T, K]` and `out_wts[T, K]`. */
__global__ void hy4_latent_moe_route_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_wts,
    int T,
    int E,
    int K,
    float routed_scaling_factor,
    bool norm_topk_prob) {
    const int t = blockIdx.x;
    if (t >= T) return;
    extern __shared__ float s_mem[];
    float* s_sig = s_mem;
    float* s_sel = s_mem + E;
    const float* lg = logits + static_cast<size_t>(t) * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float sig = 1.0f / (1.0f + expf(-lg[e]));
        s_sig[e] = sig;
        s_sel[e] = sig + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t* id_row = out_ids + static_cast<size_t>(t) * K;
        float* wt_row = out_wts + static_cast<size_t>(t) * K;
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            int best_e = 0;
            float best_v = -CUDART_INF_F;
            for (int e = 0; e < E; ++e) {
                if (s_sel[e] > best_v) {
                    best_v = s_sel[e];
                    best_e = e;
                }
            }
            s_sel[best_e] = -CUDART_INF_F;
            id_row[k] = best_e;
            const float w = s_sig[best_e];
            wt_row[k] = w;
            sum_w += w;
        }
        const float denom = (norm_topk_prob && sum_w > 1e-20f) ? sum_w : 1.0f;
        for (int k = 0; k < K; ++k) {
            wt_row[k] = (wt_row[k] / denom) * routed_scaling_factor;
        }
    }
}

/** Fused SMEM-cached `compressed-tensors` INT4 group-128 `gate_up_proj` + `clamped_swiglu` for selected local LatentMoE experts. */
__global__ void hy4_ct_int4_moe_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ lat_in,
    const int32_t* __restrict__ topk_ids,
    const uint32_t* __restrict__ gu_packed,
    const __nv_bfloat16* __restrict__ gu_scale,
    __nv_bfloat16* __restrict__ exp_act,
    int T,
    int K_top,
    int e_start,
    int e_count,
    int D_in,
    int D_inter,
    int group_size,
    float swiglu_limit) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int k = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= T || k >= K_top) return;

    const int e_global = topk_ids[static_cast<size_t>(t) * K_top + k];
    const int e_local = e_global - e_start;
    if (e_local < 0 || e_local >= e_count) return;

    const __nv_bfloat16* xt = lat_in + static_cast<size_t>(t) * D_in;
    extern __shared__ __nv_bfloat16 s_x[];
    for (int i = threadIdx.x * 8; i < D_in; i += blockDim.x * 8) {
        *reinterpret_cast<float4*>(s_x + i) = *reinterpret_cast<const float4*>(xt + i);
    }
    __syncthreads();
    if (r >= D_inter) return;

    const int k_words = D_in >> 3;
    const int n_groups = D_in / group_size;
    const size_t exp_w_stride = static_cast<size_t>(2 * D_inter) * k_words;
    const size_t exp_s_stride = static_cast<size_t>(2 * D_inter) * n_groups;

    const uint32_t* wg = gu_packed + static_cast<size_t>(e_local) * exp_w_stride + static_cast<size_t>(r) * k_words;
    const uint32_t* wu = wg + static_cast<size_t>(D_inter) * k_words;
    const __nv_bfloat16* sg = gu_scale + static_cast<size_t>(e_local) * exp_s_stride + static_cast<size_t>(r) * n_groups;
    const __nv_bfloat16* su = sg + static_cast<size_t>(D_inter) * n_groups;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    ink::cuda_quant::CtInt4Group128Decoder::dot_gate_up_row_warp_bf16(
        wg, wu, sg, su, s_x, k_words, group_size, lane, g_acc, u_acc);
    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            if (g_acc > swiglu_limit) g_acc = swiglu_limit;
            if (u_acc > swiglu_limit) u_acc = swiglu_limit;
            if (u_acc < -swiglu_limit) u_acc = -swiglu_limit;
        }
        const float act = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
        exp_act[(static_cast<size_t>(t) * K_top + k) * D_inter + r] = __float2bfloat16(act);
    }
}

/** Fused SMEM-cached `compressed-tensors` INT4 group-128 `down_proj` + weighted FP32 accumulate into `lat_accum[T, D_out]`. */
__global__ void hy4_ct_int4_moe_down_accum_kernel(
    const __nv_bfloat16* __restrict__ exp_act,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_wts,
    const uint32_t* __restrict__ down_packed,
    const __nv_bfloat16* __restrict__ down_scale,
    float* __restrict__ lat_accum,
    int T,
    int K_top,
    int e_start,
    int e_count,
    int D_inter,
    int D_out,
    int group_size) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    const int k = blockIdx.y;
    const int t = blockIdx.z;
    if (t >= T || k >= K_top) return;

    const int e_global = topk_ids[static_cast<size_t>(t) * K_top + k];
    const int e_local = e_global - e_start;
    if (e_local < 0 || e_local >= e_count) return;

    const __nv_bfloat16* at = exp_act + (static_cast<size_t>(t) * K_top + k) * D_inter;
    extern __shared__ __nv_bfloat16 s_a[];
    for (int i = threadIdx.x * 8; i < D_inter; i += blockDim.x * 8) {
        *reinterpret_cast<float4*>(s_a + i) = *reinterpret_cast<const float4*>(at + i);
    }
    __syncthreads();
    if (r >= D_out) return;

    const int k_words = D_inter >> 3;
    const int n_groups = D_inter / group_size;
    const size_t exp_w_stride = static_cast<size_t>(D_out) * k_words;
    const size_t exp_s_stride = static_cast<size_t>(D_out) * n_groups;

    const uint32_t* wd = down_packed + static_cast<size_t>(e_local) * exp_w_stride + static_cast<size_t>(r) * k_words;
    const __nv_bfloat16* sd = down_scale + static_cast<size_t>(e_local) * exp_s_stride + static_cast<size_t>(r) * n_groups;

    const float acc = ink::cuda_quant::CtInt4Group128Decoder::dot_row_warp_bf16(
        wd, sd, s_a, k_words, group_size, lane);
    if (lane == 0) {
        atomicAdd(lat_accum + static_cast<size_t>(t) * D_out + r, acc * topk_wts[static_cast<size_t>(t) * K_top + k]);
    }
}

/** Converts FP32 buffer to BF16. */
__global__ void hy4_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

/** Adds BF16 buffer `b` into `a` in-place. */
__global__ void hy4_add_bf16_kernel(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

/** Vectorized 128-bit warp-cooperative BF16 GEMV `[1, K] @ [N, K]^T -> [1, N]` (BF16 or FP32 out). */
template <bool OutF32>
__global__ void hy4_bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y,
    int N,
    int K) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (row >= N) return;
    const __nv_bfloat16* wr = w + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int c = lane * 8; c < K; c += 256) {
        const float4 w4 = *reinterpret_cast<const float4*>(wr + c);
        const float4 x4 = *reinterpret_cast<const float4*>(x + c);
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(&w4);
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(&x4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc += __bfloat162float(wp[i]) * __bfloat162float(xp[i]);
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    if (lane == 0) {
        if constexpr (OutF32) {
            static_cast<float*>(y)[row] = acc;
        } else {
            static_cast<__nv_bfloat16*>(y)[row] = __float2bfloat16(acc);
        }
    }
}

/** Single-block FP32 argmax kernel writing winning `(value, index)` pair to device memory. */
__global__ void hy4_argmax_val_idx_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    int n,
    int base_offset) {
    float best_v = -CUDART_INF_F;
    int best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[threadIdx.x] = best_v;
    s_i[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_v[threadIdx.x + stride] > s_v[threadIdx.x] ||
                (s_v[threadIdx.x + stride] == s_v[threadIdx.x] && s_i[threadIdx.x + stride] < s_i[threadIdx.x])) {
                s_v[threadIdx.x] = s_v[threadIdx.x + stride];
                s_i[threadIdx.x] = s_i[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_val[0] = s_v[0];
        out_idx[0] = s_i[0] + base_offset;
    }
}

/** Single-block FP32 argmax kernel writing winning index `+ base_offset` to `out_idx`. */
__global__ void hy4_argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_idx,
    int n,
    int base_offset) {
    float best_v = -CUDART_INF_F;
    int best_i = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[threadIdx.x] = best_v;
    s_i[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_v[threadIdx.x + stride] > s_v[threadIdx.x] ||
                (s_v[threadIdx.x + stride] == s_v[threadIdx.x] && s_i[threadIdx.x + stride] < s_i[threadIdx.x])) {
                s_v[threadIdx.x] = s_v[threadIdx.x + stride];
                s_i[threadIdx.x] = s_i[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_idx[0] = s_i[0] + base_offset;
}

}
}
