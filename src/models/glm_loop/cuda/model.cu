#include "models/glm_loop/cuda/model.hpp"
#include "models/nemochonk/cuda/kernels.cuh"
#include "exl3_format.hpp"
#include "exl3_math.hpp"
#include "fitq2_loader.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>

namespace ink {

namespace {

/** Throws a descriptive runtime error if a CUDA API call failed. */
inline void gl_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("GlmLoop CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

/** Throws a descriptive runtime error if a cuBLAS API call failed. */
inline void gl_cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("GlmLoop cuBLAS error (") + what + "): code " + std::to_string(static_cast<int>(st)));
    }
}

/** Returns true if `st` contains tensor `name`. */
inline bool st_has(const SafetensorsFile& st, const std::string& name) {
    return st.has(name);
}

/** Resolves a tensor name trying `model.language_model.*` and `model.*` prefixes. */
inline std::string resolve_st_name(const SafetensorsFile& st, const std::string& canonical) {
    if (st_has(st, canonical)) return canonical;
    const std::string p_short = "model.";
    const std::string p_long = "model.language_model.";
    if (canonical.rfind(p_short, 0u) == 0u && canonical.rfind(p_long, 0u) != 0u) {
        std::string alt = p_long + canonical.substr(p_short.size());
        if (st_has(st, alt)) return alt;
    }
    const std::string idx_new = ".self_attn.indexer.weights_proj.";
    const std::string idx_old = ".self_attn.indexers_proj.";
    size_t pos = canonical.find(idx_new);
    if (pos != std::string::npos) {
        std::string alt = canonical;
        alt.replace(pos, idx_new.size(), idx_old);
        if (st_has(st, alt)) return alt;
        if (alt.rfind(p_short, 0u) == 0u) {
            std::string alt2 = p_long + alt.substr(p_short.size());
            if (st_has(st, alt2)) return alt2;
        }
    }
    return std::string();
}

/** Resolves a FITQ 1.0 tensor name trying both `model.language_model.*` and `model.*` prefixes. */
inline std::string resolve_fitq1_name(const FitqFile& ff, const std::string& canonical) {
    if (ff.has(canonical)) return canonical;
    const std::string p_short = "model.";
    const std::string p_long = "model.language_model.";
    if (canonical.rfind(p_short, 0u) == 0u && canonical.rfind(p_long, 0u) != 0u) {
        std::string alt = p_long + canonical.substr(p_short.size());
        if (ff.has(alt)) return alt;
    }
    const std::string idx_new = ".self_attn.indexer.weights_proj.";
    const std::string idx_old = ".self_attn.indexers_proj.";
    size_t pos = canonical.find(idx_new);
    if (pos != std::string::npos) {
        std::string alt = canonical;
        alt.replace(pos, idx_new.size(), idx_old);
        if (ff.has(alt)) return alt;
        if (alt.rfind(p_short, 0u) == 0u) {
            std::string alt2 = p_long + alt.substr(p_short.size());
            if (ff.has(alt2)) return alt2;
        }
    }
    return std::string();
}

/** Resolves a FITQ 2.0 manifest entry trying both `model.language_model.*` and `model.*` prefixes. */
inline const fitq2::Fitq2TensorRecord* resolve_fitq2_rec(
    const fitq2::Fitq2Manifest& mf, const std::string& canonical) {
    auto it = mf.tensors.find(canonical);
    if (it != mf.tensors.end()) return &it->second;
    const std::string p_short = "model.";
    const std::string p_long = "model.language_model.";
    if (canonical.rfind(p_short, 0u) == 0u && canonical.rfind(p_long, 0u) != 0u) {
        it = mf.tensors.find(p_long + canonical.substr(p_short.size()));
        if (it != mf.tensors.end()) return &it->second;
    }
    return nullptr;
}

/** Embedding lookup from BF16 table `[V, H]` into `[T, H]`. */
__global__ void glm_loop_embed_bf16_kernel(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    int tok = tokens[t];
    out[static_cast<size_t>(t) * H + d] = table[static_cast<size_t>(tok) * H + d];
}

/** RMSNorm over rows `[T, H]` with BF16 weight `w` and variance epsilon `eps`. */
__global__ void glm_loop_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int T,
    int H,
    float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* row_x = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* row_y = y + static_cast<size_t>(t) * H;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = __bfloat162float(row_x[d]);
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) total += warp_sums[i];
        warp_sums[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = __bfloat162float(row_x[d]) * inv_rms * __bfloat162float(w[d]);
        row_y[d] = __float2bfloat16(v);
    }
}

/** Parameter-free RMSNorm -> linear gate + bias -> sigmoid `beta[t]` for loop cycles. */
__global__ void glm_loop_damp_beta_kernel(
    const __nv_bfloat16* __restrict__ cycle_input,
    const __nv_bfloat16* __restrict__ gate_w,
    float gate_b,
    float* __restrict__ out_beta,
    int T,
    int H) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* row_x = cycle_input + static_cast<size_t>(t) * H;
    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float xv = __bfloat162float(row_x[d]);
        sum_sq += xv * xv;
        dot += xv * __bfloat162float(gate_w[d]);
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, mask);
    }
    __shared__ float s_sq[32];
    __shared__ float s_dot[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_sq[warp] = sum_sq;
        s_dot[warp] = dot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot_sq = 0.0f;
        float tot_dot = 0.0f;
        int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) {
            tot_sq += s_sq[i];
            tot_dot += s_dot[i];
        }
        float inv_rms = rsqrtf(tot_sq / static_cast<float>(H) + 1.1920929e-7f);
        float logit = tot_dot * inv_rms + gate_b;
        out_beta[t] = 1.0f / (1.0f + expf(-logit));
    }
}

/** Loop cycle commit: `h[t, d] = cycle_input[t, d] + beta[t] * (h[t, d] - cycle_input[t, d])`. */
__global__ void glm_loop_commit_cycle_kernel(
    const __nv_bfloat16* __restrict__ cycle_input,
    __nv_bfloat16* __restrict__ h,
    const float* __restrict__ beta,
    int T,
    int H) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= H) return;
    size_t idx = static_cast<size_t>(t) * H + d;
    float x0 = __bfloat162float(cycle_input[idx]);
    float x1 = __bfloat162float(h[idx]);
    h[idx] = __float2bfloat16(x0 + beta[t] * (x1 - x0));
}

/** Fused residual add `h += delta` followed by RMSNorm `norm = rmsnorm(h, w, eps)`. */
__global__ void glm_loop_residual_add_rmsnorm_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out_norm,
    int T,
    int H,
    float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    __nv_bfloat16* row_h = h + static_cast<size_t>(t) * H;
    const __nv_bfloat16* row_d = delta + static_cast<size_t>(t) * H;
    __nv_bfloat16* row_y = out_norm + static_cast<size_t>(t) * H;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = __bfloat162float(row_h[d]) + __bfloat162float(row_d[d]);
        row_h[d] = __float2bfloat16(v);
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) total += warp_sums[i];
        warp_sums[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = __bfloat162float(row_h[d]) * inv_rms * __bfloat162float(w[d]);
        row_y[d] = __float2bfloat16(v);
    }
}

/** Elementwise BF16 residual add `dst[i] += src[i]`. */
__global__ void glm_loop_add_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

/** Converts FP32 buffer to BF16 buffer. */
__global__ void glm_loop_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16(src[i]);
}

/** Converts strided FP32 rows `[T, src_stride]` to compact BF16 `[T, dst_cols]`. */
__global__ void glm_loop_f32_to_bf16_strided_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int T,
    int src_stride,
    int dst_cols) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * dst_cols;
    if (i >= total) return;
    int t = static_cast<int>(i / static_cast<size_t>(dst_cols));
    int c = static_cast<int>(i % static_cast<size_t>(dst_cols));
    dst[i] = __float2bfloat16(src[static_cast<size_t>(t) * src_stride + c]);
}

/** Copies strided BF16 rows `[T, src_stride]` to compact BF16 `[T, dst_cols]`. */
__global__ void glm_loop_bf16_strided_copy_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int T,
    int src_stride,
    int dst_cols) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * dst_cols;
    if (i >= total) return;
    int t = static_cast<int>(i / static_cast<size_t>(dst_cols));
    int c = static_cast<int>(i % static_cast<size_t>(dst_cols));
    dst[i] = src[static_cast<size_t>(t) * src_stride + c];
}

/** Ordinary SwiGLU `out[i] = silu(gate[i]) * up[i]` with no clamping. */
__global__ void glm_loop_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float silu_g = g / (1.0f + expf(-g));
    out[i] = __float2bfloat16(silu_g * u);
}

/** Applies RMSNorm to `c_kv` and interleaved RoPE to `k_pe`, writing `[c_kv, k_pe]` into KV cache. */
__global__ void glm_loop_kv_norm_rope_cache_write_kernel(
    const __nv_bfloat16* __restrict__ kv_a,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    __nv_bfloat16* __restrict__ kv_cache,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int kv_lora_rank,
    int rope_dim,
    float eps,
    float rope_theta) {
    int t = blockIdx.x;
    if (t >= T) return;
    const int pos = (d_pos != nullptr ? d_pos[0] : start_pos) + t;
    const int row_stride = kv_lora_rank + rope_dim;
    const __nv_bfloat16* src = kv_a + static_cast<size_t>(t) * row_stride;
    __nv_bfloat16* dst = kv_cache + static_cast<size_t>(pos) * row_stride;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) total += warp_sums[i];
        warp_sums[0] = rsqrtf(total / static_cast<float>(kv_lora_rank) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    for (int d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv_rms * __bfloat162float(kv_norm_w[d]));
    }

    int half = rope_dim >> 1;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        float angle = static_cast<float>(pos) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = __bfloat162float(src[kv_lora_rank + 2 * i]);
        float x1 = __bfloat162float(src[kv_lora_rank + 2 * i + 1]);
        dst[kv_lora_rank + 2 * i] = __float2bfloat16(x0 * c - x1 * s);
        dst[kv_lora_rank + 2 * i + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

#ifdef WARPGRID_USE_IBVERBS
/** Release-semantic system-scope 32-bit store for RDMA doorbell signaling. */
__device__ __forceinline__ void glm_st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

/** Converts FP32 `src` (or `src + src2` when `src2 != nullptr`) to BF16 in RDMA `send_arena` and rings doorbell. */
__global__ void glm_loop_rdma_send_f32_as_bf16_signal_kernel(
    const float* __restrict__ src,
    const float* __restrict__ src2,
    uint16_t* __restrict__ send_arena,
    uint32_t elems,
    uint32_t slot_elems,
    uint32_t slot_mask,
    uint32_t* __restrict__ d_seq_counter,
    uint32_t* __restrict__ ctrl_elems,
    uint32_t* __restrict__ ctrl_doorbell) {
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    uint16_t* dst = send_arena + static_cast<size_t>(slot) * slot_elems;
    uint32_t tid = threadIdx.x;
    uint32_t n2 = elems >> 1;
    __nv_bfloat162* d2 = reinterpret_cast<__nv_bfloat162*>(dst);
    const float2* s1 = reinterpret_cast<const float2*>(src);
    if (src2 != nullptr) {
        const float2* s2 = reinterpret_cast<const float2*>(src2);
        for (uint32_t i = tid; i < n2; i += blockDim.x) {
            float2 a = s1[i];
            float2 b = s2[i];
            d2[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
        }
    } else {
        for (uint32_t i = tid; i < n2; i += blockDim.x) {
            float2 a = s1[i];
            d2[i] = __floats2bfloat162_rn(a.x, a.y);
        }
    }
    if (tid == 0u && (elems & 1u) != 0u) {
        float v = src[elems - 1u] + (src2 != nullptr ? src2[elems - 1u] : 0.0f);
        __nv_bfloat16 bf = __float2bfloat16(v);
        std::memcpy(&dst[elems - 1u], &bf, 2);
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        *d_seq_counter = next_seq;
        *ctrl_elems = elems;
        __threadfence_system();
        glm_st_release_sys_u32(ctrl_doorbell, next_seq);
    }
}
#endif

/** RMSNorm reading FP32 input `[T, H]` and writing BF16 output `[T, H]`. */
__global__ void glm_loop_rmsnorm_f32_to_bf16_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int T,
    int H,
    float eps) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float* row_x = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* row_y = y + static_cast<size_t>(t) * H;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = row_x[d];
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) total += warp_sums[i];
        warp_sums[0] = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        row_y[d] = __float2bfloat16(row_x[d] * inv_rms * __bfloat162float(w[d]));
    }
}

/** SwiGLU reading FP32 `gate` and `up` and writing BF16 `out`. */
__global__ void glm_loop_swiglu_f32_to_bf16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float u = up[i];
    out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
}

/** Applies RMSNorm to FP32 `c_kv` and interleaved RoPE to FP32 `k_pe`, writing BF16 into KV cache. */
__global__ void glm_loop_kv_norm_rope_cache_write_f32_kernel(
    const float* __restrict__ kv_a_f32,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    __nv_bfloat16* __restrict__ kv_cache,
    int T,
    int src_stride,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int kv_lora_rank,
    int rope_dim,
    float eps,
    float rope_theta) {
    int t = blockIdx.x;
    if (t >= T) return;
    const int pos = (d_pos != nullptr ? d_pos[0] : start_pos) + t;
    const int dst_stride = kv_lora_rank + rope_dim;
    const float* src = kv_a_f32 + static_cast<size_t>(t) * src_stride;
    __nv_bfloat16* dst = kv_cache + static_cast<size_t>(pos) * dst_stride;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
        float v = src[d];
        sum_sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, mask);
    }
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = sum_sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) total += warp_sums[i];
        warp_sums[0] = rsqrtf(total / static_cast<float>(kv_lora_rank) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    for (int d = threadIdx.x; d < kv_lora_rank; d += blockDim.x) {
        dst[d] = __float2bfloat16(src[d] * inv_rms * __bfloat162float(kv_norm_w[d]));
    }

    int half = rope_dim >> 1;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        float angle = static_cast<float>(pos) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = src[kv_lora_rank + 2 * i];
        float x1 = src[kv_lora_rank + 2 * i + 1];
        dst[kv_lora_rank + 2 * i] = __float2bfloat16(x0 * c - x1 * s);
        dst[kv_lora_rank + 2 * i + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

/** Coalesced T=1 fused q_absorb (`W_UK^T * q_nope`) and interleaved RoPE on `q_pe`. */
__global__ void glm_loop_q_absorb_rope_m1_kernel(
    const __nv_bfloat16* __restrict__ q_b,
    const __nv_bfloat16* __restrict__ kv_b_proj,
    __nv_bfloat16* __restrict__ q_mla,
    int local_heads,
    int qk_nope_dim,
    int rope_dim,
    int v_head_dim,
    int kv_lora_rank,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    float rope_theta) {
    const int h = blockIdx.y;
    if (h >= local_heads) return;
    const int pos = (d_pos != nullptr) ? d_pos[0] : start_pos;
    const int col_base = blockIdx.x * blockDim.x;
    const int r = col_base + threadIdx.x;
    const int qk_dim = qk_nope_dim + rope_dim;
    const int mla_dim = kv_lora_rank + rope_dim;
    const int kv_b_head_rows = qk_nope_dim + v_head_dim;

    const __nv_bfloat16* q_head = q_b + static_cast<size_t>(h) * qk_dim;
    const __nv_bfloat16* w_uk = kv_b_proj + static_cast<size_t>(h) * kv_b_head_rows * kv_lora_rank;
    __nv_bfloat16* dst = q_mla + static_cast<size_t>(h) * mla_dim;

    __shared__ float s_q[256];
    for (int d = threadIdx.x; d < qk_nope_dim; d += blockDim.x) {
        s_q[d] = __bfloat162float(q_head[d]);
    }
    __syncthreads();

    if (r < kv_lora_rank) {
        float acc = 0.0f;
        const __nv_bfloat16* w_col = w_uk + r;
        int d = 0;
        for (; d + 3 < qk_nope_dim; d += 4) {
            acc += s_q[d] * __bfloat162float(w_col[static_cast<size_t>(d) * kv_lora_rank]);
            acc += s_q[d + 1] * __bfloat162float(w_col[static_cast<size_t>(d + 1) * kv_lora_rank]);
            acc += s_q[d + 2] * __bfloat162float(w_col[static_cast<size_t>(d + 2) * kv_lora_rank]);
            acc += s_q[d + 3] * __bfloat162float(w_col[static_cast<size_t>(d + 3) * kv_lora_rank]);
        }
        for (; d < qk_nope_dim; ++d) {
            acc += s_q[d] * __bfloat162float(w_col[static_cast<size_t>(d) * kv_lora_rank]);
        }
        dst[r] = __float2bfloat16(acc);
    }

    if (blockIdx.x == 0) {
        int half = rope_dim >> 1;
        if (threadIdx.x < half) {
            int i = threadIdx.x;
            float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
            float angle = static_cast<float>(pos) * inv_freq;
            float c = cosf(angle);
            float s = sinf(angle);
            float x0 = __bfloat162float(q_head[qk_nope_dim + 2 * i]);
            float x1 = __bfloat162float(q_head[qk_nope_dim + 2 * i + 1]);
            dst[kv_lora_rank + 2 * i] = __float2bfloat16(x0 * c - x1 * s);
            dst[kv_lora_rank + 2 * i + 1] = __float2bfloat16(x0 * s + x1 * c);
        }
    }
}

/** Coalesced warp-per-row 128-bit vectorized T=1 `v_project` (`W_UV * attn_lat`). */
__global__ void glm_loop_v_project_m1_kernel(
    const __nv_bfloat16* __restrict__ attn_lat,
    const __nv_bfloat16* __restrict__ kv_b_proj,
    __nv_bfloat16* __restrict__ attn_v,
    int local_heads,
    int qk_nope_dim,
    int v_head_dim,
    int kv_lora_rank) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_row = blockIdx.x * 8 + warp;
    const int h = global_row / v_head_dim;
    const int v = global_row % v_head_dim;
    if (h >= local_heads) return;

    const int kv_b_head_rows = qk_nope_dim + v_head_dim;
    const uint4* lat4 = reinterpret_cast<const uint4*>(attn_lat + static_cast<size_t>(h) * kv_lora_rank);
    const uint4* w4 = reinterpret_cast<const uint4*>(
        kv_b_proj + (static_cast<size_t>(h) * kv_b_head_rows + qk_nope_dim + v) * kv_lora_rank);

    const int n8 = kv_lora_rank >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 lv = lat4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fl = __bfloat1622float2(l2[k]);
            float2 fw = __bfloat1622float2(w2[k]);
            acc += fl.x * fw.x + fl.y * fw.y;
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    }
    if (lane == 0) {
        attn_v[static_cast<size_t>(h) * v_head_dim + v] = __float2bfloat16(acc);
    }
}

/** Coalesced warp-per-row 128-bit vectorized T=1 BF16->FP32 GEMV (`y = W * x`). */
__global__ void glm_loop_gemv_bf16_to_f32_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ y,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fx = __bfloat1622float2(x2[k]);
            float2 fw = __bfloat1622float2(w2[k]);
            acc += fx.x * fw.x + fx.y * fw.y;
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}

/** Coalesced warp-per-row 128-bit vectorized T=1 BF16->BF16 GEMV (`y = W * x`). */
__global__ void glm_loop_gemv_bf16_to_bf16_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * K);
    const int n8 = K >> 3;
    float acc = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 fx = __bfloat1622float2(x2[k]);
            float2 fw = __bfloat1622float2(w2[k]);
            acc += fx.x * fw.x + fx.y * fw.y;
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, mask);
    }
    if (lane == 0) {
        y[row] = __float2bfloat16(acc);
    }
}

/** Applies interleaved RoPE to `q_b[..., qk_nope_dim..qk_dim-1]` and writes to `q_mla[..., kv_lora_rank..mla_dim-1]`. */
__global__ void glm_loop_q_rope_only_kernel(
    const __nv_bfloat16* __restrict__ q_b,
    __nv_bfloat16* __restrict__ q_mla,
    int T,
    int local_heads,
    int qk_nope_dim,
    int rope_dim,
    int kv_lora_rank,
    int start_pos,
    float rope_theta) {
    int th = blockIdx.x;
    int t = th / local_heads;
    if (t >= T) return;

    const int qk_dim = qk_nope_dim + rope_dim;
    const int mla_dim = kv_lora_rank + rope_dim;
    const __nv_bfloat16* q_head = q_b + static_cast<size_t>(th) * qk_dim;
    __nv_bfloat16* dst = q_mla + static_cast<size_t>(th) * mla_dim;

    int half = rope_dim >> 1;
    int pos = start_pos + t;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        float angle = static_cast<float>(pos) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = __bfloat162float(q_head[qk_nope_dim + 2 * i]);
        float x1 = __bfloat162float(q_head[qk_nope_dim + 2 * i + 1]);
        dst[kv_lora_rank + 2 * i] = __float2bfloat16(x0 * c - x1 * s);
        dst[kv_lora_rank + 2 * i + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

/** Applies LayerNorm + interleaved RoPE to indexer K `[T, head_dim]` and writes to `idx_k_cache`. */
__global__ void glm_loop_indexer_k_norm_rope_cache_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_b,
    __nv_bfloat16* __restrict__ k_cache,
    int T,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    int head_dim,
    int rope_dim,
    float eps,
    float rope_theta) {
    int t = blockIdx.x;
    if (t >= T) return;
    const int pos = (d_pos != nullptr ? d_pos[0] : start_pos) + t;
    const __nv_bfloat16* src = k_in + static_cast<size_t>(t) * head_dim;
    __nv_bfloat16* dst = k_cache + static_cast<size_t>(pos) * head_dim;

    __shared__ float s_row[256];
    float sum = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        s_row[d] = v;
        sum += v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
    __shared__ float warp_vals[32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_vals[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) tot += warp_vals[i];
        s_mean = tot / static_cast<float>(head_dim);
    }
    __syncthreads();
    float mean = s_mean;

    float var = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float diff = s_row[d] - mean;
        var += diff * diff;
    }
    for (int mask = 16; mask > 0; mask >>= 1) var += __shfl_xor_sync(0xFFFFFFFFu, var, mask);
    if (lane == 0) warp_vals[warp] = var;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        int nwarps = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nwarps; ++i) tot += warp_vals[i];
        s_inv_std = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    float inv_std = s_inv_std;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_row[d] = (s_row[d] - mean) * inv_std * __bfloat162float(k_norm_w[d]) + __bfloat162float(k_norm_b[d]);
    }
    __syncthreads();

    int half = rope_dim >> 1;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        float angle = static_cast<float>(pos) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = s_row[2 * i];
        float x1 = s_row[2 * i + 1];
        s_row[2 * i] = x0 * c - x1 * s;
        s_row[2 * i + 1] = x0 * s + x1 * c;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = __float2bfloat16(s_row[d]);
    }
}

/** Applies interleaved RoPE in place to the first `rope_dim` elements of indexer Q `[T, n_heads, head_dim]`. */
__global__ void glm_loop_indexer_q_rope_kernel(
    __nv_bfloat16* __restrict__ q,
    int T,
    int n_heads,
    int head_dim,
    int rope_dim,
    int start_pos,
    float rope_theta) {
    int th = blockIdx.x;
    int t = th / n_heads;
    if (t >= T) return;
    __nv_bfloat16* qh = q + static_cast<size_t>(th) * head_dim;
    int half = rope_dim >> 1;
    int pos = start_pos + t;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        float angle = static_cast<float>(pos) * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = __bfloat162float(qh[2 * i]);
        float x1 = __bfloat162float(qh[2 * i + 1]);
        qh[2 * i] = __float2bfloat16(x0 * c - x1 * s);
        qh[2 * i + 1] = __float2bfloat16(x0 * s + x1 * c);
    }
}

/** Computes causal DSA indexer scores `scores[t, s] = sum_h w[t, h] * ReLU(dot(q[t, h], k[s]))`. */
__global__ void glm_loop_indexer_scores_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ weights,
    float* __restrict__ scores,
    int T,
    int start_pos,
    int n_heads,
    int head_dim,
    int max_seq_len) {
    int t = blockIdx.y;
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int max_s = start_pos + t;
    if (s >= max_seq_len) return;
    if (s > max_s) {
        scores[static_cast<size_t>(t) * max_seq_len + s] = -INFINITY;
        return;
    }
    const __nv_bfloat16* ks = k_cache + static_cast<size_t>(s) * head_dim;
    const __nv_bfloat16* wt = weights + static_cast<size_t>(t) * n_heads;
    float total = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const __nv_bfloat16* qh = q + (static_cast<size_t>(t) * n_heads + h) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += __bfloat162float(qh[d]) * __bfloat162float(ks[d]);
        }
        if (dot > 0.0f) {
            total += __bfloat162float(wt[h]) * dot;
        }
    }
    scores[static_cast<size_t>(t) * max_seq_len + s] = total;
}

/** Selects causal Top-K key indices per token from indexer scores; pads unused slots with `-1`. */
__global__ void glm_loop_indexer_topk_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_topk,
    int T,
    int start_pos,
    int topk,
    int max_seq_len) {
    int t = blockIdx.x;
    if (t >= T) return;
    int valid_len = start_pos + t + 1;
    int32_t* dst = out_topk + static_cast<size_t>(t) * topk;
    if (valid_len <= topk) {
        for (int m = threadIdx.x; m < topk; m += blockDim.x) {
            dst[m] = (m < valid_len) ? m : -1;
        }
        return;
    }
    if (threadIdx.x != 0) return;
    const float* row = scores + static_cast<size_t>(t) * max_seq_len;
    float thresh_lo = -1e30f;
    float thresh_hi = 1e30f;
    float min_v = row[0];
    float max_v = row[0];
    for (int s = 1; s < valid_len; ++s) {
        float v = row[s];
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    thresh_lo = min_v;
    thresh_hi = max_v;
    for (int iter = 0; iter < 32; ++iter) {
        float mid = 0.5f * (thresh_lo + thresh_hi);
        int cnt = 0;
        for (int s = 0; s < valid_len; ++s) {
            if (row[s] > mid) ++cnt;
        }
        if (cnt >= topk) {
            thresh_lo = mid;
        } else {
            thresh_hi = mid;
        }
    }
    int written = 0;
    for (int s = 0; s < valid_len && written < topk; ++s) {
        if (row[s] > thresh_hi) {
            dst[written++] = s;
        }
    }
    for (int s = 0; s < valid_len && written < topk; ++s) {
        if (row[s] <= thresh_hi && row[s] >= thresh_lo) {
            dst[written++] = s;
        }
    }
    while (written < topk) {
        dst[written++] = -1;
    }
}

/**
 * Warp-parallel zero-barrier single-bank or dual-bank unified-softmax MLA attention kernel.
 * Eight warps attend disjoint keys in parallel in registers and merge once at the end.
 */
__global__ void glm_loop_mla_attn_kernel(
    const __nv_bfloat16* __restrict__ q_mla,
    const __nv_bfloat16* __restrict__ prefix_kv,
    const int32_t* __restrict__ prefix_topk,
    const __nv_bfloat16* __restrict__ window_kv,
    __nv_bfloat16* __restrict__ out_lat,
    int T,
    int local_heads,
    int kv_lora_rank,
    int rope_dim,
    int K_prefix,
    int swa_window,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    float softmax_scale) {
    int th = blockIdx.x;
    int t = th / local_heads;
    if (t >= T) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qk_dim = kv_lora_rank + rope_dim;
    const int pos = (d_pos != nullptr ? d_pos[0] : start_pos) + t;
    const __nv_bfloat162* qh2 = reinterpret_cast<const __nv_bfloat162*>(q_mla + static_cast<size_t>(th) * qk_dim);
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_lat + static_cast<size_t>(th) * kv_lora_rank);

    const int half_lat = kv_lora_rank >> 1;
    const int half_rope = rope_dim >> 1;

    float2 q_lat[8];
    float2 out_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx2 = lane + j * 32;
        q_lat[j] = (idx2 < half_lat) ? __bfloat1622float2(qh2[idx2]) : make_float2(0.0f, 0.0f);
        out_acc[j] = make_float2(0.0f, 0.0f);
    }
    float2 q_rope = (lane < half_rope) ? __bfloat1622float2(qh2[half_lat + lane]) : make_float2(0.0f, 0.0f);

    float m_val = -INFINITY;
    float l_val = 0.0f;

    auto attend_one = [&](const __nv_bfloat16* kv_row) {
        const __nv_bfloat162* kv2 = reinterpret_cast<const __nv_bfloat162*>(kv_row);
        float2 k_lat[8];
        float partial = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx2 = lane + j * 32;
            k_lat[j] = (idx2 < half_lat) ? __bfloat1622float2(kv2[idx2]) : make_float2(0.0f, 0.0f);
            partial += q_lat[j].x * k_lat[j].x + q_lat[j].y * k_lat[j].y;
        }
        if (lane < half_rope) {
            float2 k_rope = __bfloat1622float2(kv2[half_lat + lane]);
            partial += q_rope.x * k_rope.x + q_rope.y * k_rope.y;
        }
        for (int mask = 16; mask > 0; mask >>= 1) {
            partial += __shfl_xor_sync(0xFFFFFFFFu, partial, mask);
        }
        float score = partial * softmax_scale;
        if (score > m_val) {
            float rescale = isfinite(m_val) ? expf(m_val - score) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_acc[j].x = out_acc[j].x * rescale + k_lat[j].x;
                out_acc[j].y = out_acc[j].y * rescale + k_lat[j].y;
            }
            l_val = l_val * rescale + 1.0f;
            m_val = score;
        } else {
            float w = expf(score - m_val);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_acc[j].x += w * k_lat[j].x;
                out_acc[j].y += w * k_lat[j].y;
            }
            l_val += w;
        }
    };

    if (pos + 1 <= K_prefix) {
        for (int idx = warp; idx <= pos; idx += 8) {
            attend_one(prefix_kv + static_cast<size_t>(idx) * qk_dim);
        }
    } else {
        const int32_t* topk_row = prefix_topk + static_cast<size_t>(t) * K_prefix;
        for (int m = warp; m < K_prefix; m += 8) {
            int idx = topk_row[m];
            if (idx < 0 || idx > pos) continue;
            attend_one(prefix_kv + static_cast<size_t>(idx) * qk_dim);
        }
    }

    if (window_kv != nullptr && swa_window > 0) {
        int win_start = pos - swa_window + 1;
        if (win_start < 0) win_start = 0;
        for (int idx = win_start + warp; idx <= pos; idx += 8) {
            attend_one(window_kv + static_cast<size_t>(idx) * qk_dim);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_out[8][512];

    if (lane == 0) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx2 = lane + j * 32;
        if (idx2 < half_lat) {
            s_out[warp][idx2 * 2] = out_acc[j].x;
            s_out[warp][idx2 * 2 + 1] = out_acc[j].y;
        }
    }
    __syncthreads();

    if (tid < half_lat) {
        float global_m = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > global_m) global_m = s_m[w];
        }
        float global_l = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - global_m);
                global_l += s_l[w] * sc;
                acc0 += s_out[w][tid * 2] * sc;
                acc1 += s_out[w][tid * 2 + 1] * sc;
            }
        }
        float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
        dst2[tid] = __floats2bfloat162_rn(acc0 * inv_l, acc1 * inv_l);
    }
}

/** GLM-5.4 MoE router (`sigmoid` + `noaux_tc` correction bias, unbiased weight gather, norm + scale). */
__global__ void glm_loop_moe_router_noaux_tc_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_wts,
    int T,
    int num_experts,
    int top_k,
    int norm_topk_prob,
    float routed_scaling_factor) {
    int t = blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;

    const float* row = logits + static_cast<size_t>(t) * num_experts;
    int32_t* dst_ids = out_ids + static_cast<size_t>(t) * top_k;
    float* dst_wts = out_wts + static_cast<size_t>(t) * top_k;

    float best_choice[16];
    float best_score[16];
    int32_t best_id[16];
    for (int k = 0; k < top_k; ++k) {
        best_choice[k] = -INFINITY;
        best_score[k] = 0.0f;
        best_id[k] = 0;
    }

    for (int e = 0; e < num_experts; ++e) {
        float score = 1.0f / (1.0f + expf(-row[e]));
        float choice = score + (e_score_bias != nullptr ? e_score_bias[e] : 0.0f);
        if (choice > best_choice[top_k - 1]) {
            int pos = top_k - 1;
            while (pos > 0 && choice > best_choice[pos - 1]) {
                best_choice[pos] = best_choice[pos - 1];
                best_score[pos] = best_score[pos - 1];
                best_id[pos] = best_id[pos - 1];
                --pos;
            }
            best_choice[pos] = choice;
            best_score[pos] = score;
            best_id[pos] = e;
        }
    }

    float sum_w = 0.0f;
    for (int k = 0; k < top_k; ++k) sum_w += best_score[k];
    float inv = (norm_topk_prob != 0) ? (1.0f / (sum_w + 1e-20f)) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
        dst_ids[k] = best_id[k];
        dst_wts[k] = best_score[k] * inv * routed_scaling_factor;
    }
}

/** Accumulates one routed expert's BF16 output row scaled by `weight` into FP32 `accum[tok, :]`. */
__global__ void glm_loop_moe_accum_row_kernel(
    const __nv_bfloat16* __restrict__ exp_out,
    float* __restrict__ accum_row,
    float weight,
    int H) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= H) return;
    accum_row[d] += weight * __bfloat162float(exp_out[d]);
}

/** Adds two FP32 buffers `a` and `b` and writes BF16 result into `dst`. */
__global__ void glm_loop_add_two_f32_to_bf16_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ dst,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2bfloat16(a[i] + b[i]);
}

/** Adds FP32 routed-expert accumulator to BF16 shared-expert output in place. */
__global__ void glm_loop_add_f32_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const float* __restrict__ src_f32,
    size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst_bf16[i] = __float2bfloat16(__bfloat162float(dst_bf16[i]) + src_f32[i]);
}

/** Single-block argmax over FP32 logits `[V]`. */
__global__ void glm_loop_argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_id,
    int V,
    int vocab_offset) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, mask);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[32];
    __shared__ int32_t s_i[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float fv = s_v[0];
        int32_t fi = s_i[0];
        for (int w = 1; w < nwarps; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        *out_id = fi + vocab_offset;
    }
}

}

GlmLoopModel::~GlmLoopModel() {
    for (cudaGraphExec_t ge : decode_graphs) {
        if (ge != nullptr) cudaGraphExecDestroy(ge);
    }
    decode_graphs.clear();
    decode_graph_warmed.clear();
    if (cublas != nullptr) {
        cublasDestroy(cublas);
        cublas = nullptr;
    }
    if (stream != nullptr) {
        cudaStreamDestroy(stream);
        stream = nullptr;
    }
    for (void* p : gpu_allocs) {
        if (p != nullptr) cudaFree(p);
    }
    gpu_allocs.clear();
}

void* GlmLoopModel::gpu_alloc(size_t bytes) {
    void* ptr = nullptr;
    gl_cuda_check(cudaMalloc(&ptr, std::max<size_t>(bytes, 16u)), "cudaMalloc");
    gpu_allocs.push_back(ptr);
    return ptr;
}

void GlmLoopModel::allocate_runtime_buffers() {
    const int T = max_chunk;
    const int H = cfg.hidden_size;
    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int mla_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;

    d_tokens = reinterpret_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * sizeof(int32_t)));
    d_pos = reinterpret_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * sizeof(int32_t)));
    d_h = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_cycle_input = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_cycle_beta = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(T) * sizeof(float)));

    d_q_a = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.q_lora_rank * sizeof(__nv_bfloat16)));
    d_q_a_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.q_lora_rank * sizeof(__nv_bfloat16)));
    d_q_b = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * local_heads * qk_dim * sizeof(__nv_bfloat16)));
    d_kv_a = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * mla_dim * sizeof(__nv_bfloat16)));
    d_q_mla = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * local_heads * mla_dim * sizeof(__nv_bfloat16)));
    d_attn_lat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * local_heads * cfg.kv_lora_rank * sizeof(__nv_bfloat16)));
    d_attn_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * local_heads * cfg.v_head_dim * sizeof(__nv_bfloat16)));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));

    d_idx_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.index_n_heads * cfg.index_head_dim * sizeof(__nv_bfloat16)));
    d_idx_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.index_head_dim * sizeof(__nv_bfloat16)));
    d_idx_w = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.index_n_heads * sizeof(__nv_bfloat16)));
    d_idx_scores = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(T) * max_seq_len * sizeof(float)));

    d_slot_topk.assign(static_cast<size_t>(layout.effective_layers), nullptr);
    for (int slot = 0; slot < layout.effective_layers; ++slot) {
        if (layout.is_full_indexer_slot(slot)) {
            d_slot_topk[static_cast<size_t>(slot)] = reinterpret_cast<int32_t*>(
                gpu_alloc(static_cast<size_t>(T) * cfg.index_topk * sizeof(int32_t)));
        }
    }

    const int max_inter = std::max(cfg.intermediate_size / tp_size, cfg.moe_intermediate_size);
    d_mlp_gate = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter * sizeof(__nv_bfloat16)));
    d_mlp_up = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter * sizeof(__nv_bfloat16)));
    d_mlp_act = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter * sizeof(__nv_bfloat16)));
    d_mlp_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_moe_accum = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(float)));
    d_router_logits = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(T) * cfg.n_routed_experts * sizeof(float)));
    d_moe_ids = reinterpret_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(int32_t)));
    d_moe_wts = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(float)));
    d_exp_in = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
    d_exp_gate = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(cfg.moe_intermediate_size) * sizeof(__nv_bfloat16)));
    d_exp_up = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(cfg.moe_intermediate_size) * sizeof(__nv_bfloat16)));
    d_exp_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(H) * sizeof(__nv_bfloat16)));

    d_logits_local = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(vocab_count_loc) * sizeof(float)));
    d_logits = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(cfg.vocab_size) * sizeof(float)));
    d_argmax = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));

    const int max_k = std::max({H, cfg.intermediate_size, local_heads * cfg.v_head_dim, cfg.q_lora_rank});
    const int max_n = std::max({H, cfg.intermediate_size, local_heads * qk_dim, cfg.index_n_heads * cfg.index_head_dim, 640});
    const size_t y_scratch_elems = std::max<size_t>(static_cast<size_t>(T) * max_n, static_cast<size_t>(vocab_count_loc));
    d_exl3_xh = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(T) * max_k * sizeof(float)));
    d_exl3_y_f32 = reinterpret_cast<float*>(gpu_alloc(y_scratch_elems * sizeof(float)));
    const size_t moe_slots = static_cast<size_t>(T) * (cfg.num_experts_per_tok + 1);
    d_exl3_moe_xh = reinterpret_cast<float*>(gpu_alloc(moe_slots * H * sizeof(float)));
    d_exl3_moe_act = reinterpret_cast<float*>(gpu_alloc(moe_slots * cfg.moe_intermediate_size * sizeof(float)));
    d_fitq_x_rot = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(T) * max_k * sizeof(float)));
    d_fitq_y_tilde = reinterpret_cast<float*>(gpu_alloc(y_scratch_elems * sizeof(float)));

    if (tp_size > 1) {
        tp_buf_elems = static_cast<size_t>(T) * H;
        d_tp_buf = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(tp_buf_elems * sizeof(__nv_bfloat16)));
    }

    slots.resize(static_cast<size_t>(max_slots));
    decode_graphs.assign(static_cast<size_t>(max_slots), nullptr);
    decode_graph_warmed.assign(static_cast<size_t>(max_slots), false);
    const size_t kv_bytes = static_cast<size_t>(max_seq_len) * mla_dim * sizeof(__nv_bfloat16);
    const size_t idx_bytes = static_cast<size_t>(max_seq_len) * cfg.index_head_dim * sizeof(__nv_bfloat16);
    for (int s = 0; s < max_slots; ++s) {
        slots[static_cast<size_t>(s)].kv_cache.resize(static_cast<size_t>(layout.effective_layers), nullptr);
        slots[static_cast<size_t>(s)].idx_k_cache.resize(static_cast<size_t>(layout.effective_layers), nullptr);
        for (int slot = 0; slot < layout.effective_layers; ++slot) {
            slots[static_cast<size_t>(s)].kv_cache[static_cast<size_t>(slot)] =
                reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
            if (layout.is_full_indexer_slot(slot)) {
                slots[static_cast<size_t>(s)].idx_k_cache[static_cast<size_t>(slot)] =
                    reinterpret_cast<__nv_bfloat16*>(gpu_alloc(idx_bytes));
            }
        }
        slots[static_cast<size_t>(s)].seq_len = 0;
    }
}

__nv_bfloat16* GlmLoopModel::upload_st_bf16(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count,
    int row_cols) {
    const std::string resolved = resolve_st_name(st, name);
    if (resolved.empty()) {
        throw std::runtime_error("GlmLoop missing safetensors BF16 tensor: " + name);
    }
    const auto& meta = st.tensors().at(resolved);
    size_t total_elems = 1u;
    for (int64_t d : meta.shape) total_elems *= static_cast<size_t>(d);
    const size_t cols = (row_cols > 0) ? static_cast<size_t>(row_cols)
                                       : (meta.shape.size() >= 2u ? static_cast<size_t>(meta.shape.back()) : total_elems);
    const size_t total_rows = total_elems / std::max<size_t>(cols, 1u);
    const size_t r0 = static_cast<size_t>(std::max(0, row_start));
    const size_t rc = (row_count > 0) ? static_cast<size_t>(row_count) : (total_rows - r0);
    const size_t out_elems = rc * cols;

    std::vector<uint16_t> host_bf16(out_elems);
    if (meta.dtype == "BF16") {
        std::vector<uint16_t> full(total_elems);
        st.read_into(resolved, full.data(), full.size() * sizeof(uint16_t));
        std::memcpy(host_bf16.data(), full.data() + r0 * cols, out_elems * sizeof(uint16_t));
    } else if (meta.dtype == "F16") {
        std::vector<uint16_t> full(total_elems);
        st.read_into(resolved, full.data(), full.size() * sizeof(uint16_t));
        for (size_t i = 0; i < out_elems; ++i) {
            host_bf16[i] = fitq2::f32_to_bf16_rn(fitq2::f16_to_f32(full[r0 * cols + i]));
        }
    } else if (meta.dtype == "F32") {
        std::vector<float> full(total_elems);
        st.read_into(resolved, full.data(), full.size() * sizeof(float));
        for (size_t i = 0; i < out_elems; ++i) {
            host_bf16[i] = fitq2::f32_to_bf16_rn(full[r0 * cols + i]);
        }
    } else {
        throw std::runtime_error("GlmLoop unsupported dtype " + meta.dtype + " for " + resolved);
    }

    __nv_bfloat16* dev = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(out_elems * sizeof(__nv_bfloat16)));
    gl_cuda_check(cudaMemcpy(dev, host_bf16.data(), out_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_st_bf16");
    return dev;
}

float* GlmLoopModel::upload_st_f32(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count) {
    const std::string resolved = resolve_st_name(st, name);
    if (resolved.empty()) {
        throw std::runtime_error("GlmLoop missing safetensors F32 tensor: " + name);
    }
    const auto& meta = st.tensors().at(resolved);
    size_t total_elems = 1u;
    for (int64_t d : meta.shape) total_elems *= static_cast<size_t>(d);
    const size_t r0 = static_cast<size_t>(std::max(0, row_start));
    const size_t rc = (row_count > 0) ? static_cast<size_t>(row_count) : (total_elems - r0);

    std::vector<float> host_f32(rc);
    if (meta.dtype == "F32") {
        std::vector<float> full(total_elems);
        st.read_into(resolved, full.data(), full.size() * sizeof(float));
        std::memcpy(host_f32.data(), full.data() + r0, rc * sizeof(float));
    } else if (meta.dtype == "BF16") {
        std::vector<uint16_t> full(total_elems);
        st.read_into(resolved, full.data(), full.size() * sizeof(uint16_t));
        for (size_t i = 0; i < rc; ++i) {
            host_f32[i] = fitq2::bf16_to_f32(full[r0 + i]);
        }
    } else if (meta.dtype == "F16") {
        std::vector<uint16_t> full(total_elems);
        st.read_into(resolved, full.data(), full.size() * sizeof(uint16_t));
        for (size_t i = 0; i < rc; ++i) {
            host_f32[i] = fitq2::f16_to_f32(full[r0 + i]);
        }
    } else {
        throw std::runtime_error("GlmLoop unsupported F32 dtype " + meta.dtype + " for " + resolved);
    }

    float* dev = reinterpret_cast<float*>(gpu_alloc(rc * sizeof(float)));
    gl_cuda_check(cudaMemcpy(dev, host_f32.data(), rc * sizeof(float), cudaMemcpyHostToDevice), "upload_st_f32");
    return dev;
}

GlmLoopLinearWeight GlmLoopModel::upload_st_linear(
    const SafetensorsFile& st,
    const std::string& base_name,
    int total_rows,
    int total_cols,
    int row_start,
    int local_rows,
    int col_start,
    int local_cols) {
    GlmLoopLinearWeight w;
    w.rows = local_rows;
    w.cols = local_cols;

    const std::string trellis_name = resolve_st_name(st, base_name + ".trellis");
    if (!trellis_name.empty()) {
        const std::string suh_name = resolve_st_name(st, base_name + ".suh");
        const std::string svh_name = resolve_st_name(st, base_name + ".svh");
        const auto& tm = st.tensors().at(trellis_name);
        if (tm.shape.size() != 3u) {
            throw std::runtime_error("GlmLoop unexpected EXL3 trellis shape for " + trellis_name);
        }
        const int tiles_k = static_cast<int>(tm.shape[0]);
        const int tiles_n = static_cast<int>(tm.shape[1]);
        const int tile_u16 = static_cast<int>(tm.shape[2]);
        const uint32_t bits = exl3_bits_x2_from_trellis_dim2(tile_u16, trellis_name);
        const int actual_cols = tiles_k * 16;
        const int actual_rows = tiles_n * 16;
        const int padded_local_rows = glm_loop_resolve_exl3_padded_rows(total_rows, actual_rows, row_start, local_rows);
        w.exl3_bits = bits;
        w.exl3_padded_rows = padded_local_rows;

        const size_t full_trellis_bytes = static_cast<size_t>(tiles_k) * tiles_n * tile_u16 * sizeof(uint16_t);
        std::vector<uint8_t> full_trellis(full_trellis_bytes);
        st.read_into(trellis_name, full_trellis.data(), full_trellis_bytes);

        const int tk0 = col_start / 16;
        const int tk_cnt = local_cols / 16;
        const int tn0 = row_start / 16;
        const int tn_cnt = padded_local_rows / 16;
        const size_t tile_bytes = static_cast<size_t>(tile_u16) * sizeof(uint16_t);
        std::vector<uint8_t> sliced(static_cast<size_t>(tk_cnt) * tn_cnt * tile_bytes);
        for (int tk = 0; tk < tk_cnt; ++tk) {
            const size_t src_off = (static_cast<size_t>(tk0 + tk) * tiles_n + tn0) * tile_bytes;
            const size_t dst_off = static_cast<size_t>(tk) * tn_cnt * tile_bytes;
            std::memcpy(sliced.data() + dst_off, full_trellis.data() + src_off, static_cast<size_t>(tn_cnt) * tile_bytes);
        }
        if ((tn_cnt % 8) == 0) {
            exl3_repack_trellis_n_major(sliced, static_cast<uint32_t>(tk_cnt), static_cast<uint32_t>(tn_cnt), bits);
            w.exl3_n_major = true;
        }

        w.exl3_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(sliced.size()));
        gl_cuda_check(cudaMemcpy(w.exl3_trellis, sliced.data(), sliced.size(), cudaMemcpyHostToDevice), "exl3_trellis");

        std::vector<uint16_t> suh_full(static_cast<size_t>(actual_cols));
        st.read_into(suh_name, suh_full.data(), suh_full.size() * sizeof(uint16_t));
        w.exl3_suh = reinterpret_cast<uint16_t*>(gpu_alloc(static_cast<size_t>(local_cols) * sizeof(uint16_t)));
        gl_cuda_check(cudaMemcpy(w.exl3_suh, suh_full.data() + col_start, static_cast<size_t>(local_cols) * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_suh");

        std::vector<uint16_t> svh_full(static_cast<size_t>(actual_rows));
        st.read_into(svh_name, svh_full.data(), svh_full.size() * sizeof(uint16_t));
        w.exl3_svh = reinterpret_cast<uint16_t*>(gpu_alloc(static_cast<size_t>(padded_local_rows) * sizeof(uint16_t)));
        gl_cuda_check(cudaMemcpy(w.exl3_svh, svh_full.data() + row_start, static_cast<size_t>(padded_local_rows) * sizeof(uint16_t), cudaMemcpyHostToDevice), "exl3_svh");

        is_exl3_model = true;
        return w;
    }

    const std::string wname = resolve_st_name(st, base_name + ".weight");
    if (wname.empty()) {
        throw std::runtime_error("GlmLoop missing linear weight: " + base_name);
    }
    if (col_start == 0 && local_cols == total_cols) {
        w.bf16 = upload_st_bf16(st, wname, row_start, local_rows, total_cols);
        return w;
    }

    const auto& wm = st.tensors().at(wname);
    std::vector<uint16_t> full_bf16(static_cast<size_t>(total_rows) * total_cols);
    if (wm.dtype == "BF16") {
        st.read_into(wname, full_bf16.data(), full_bf16.size() * sizeof(uint16_t));
    } else if (wm.dtype == "F32") {
        std::vector<float> full_f32(static_cast<size_t>(total_rows) * total_cols);
        st.read_into(wname, full_f32.data(), full_f32.size() * sizeof(float));
        for (size_t i = 0; i < full_bf16.size(); ++i) {
            full_bf16[i] = fitq2::f32_to_bf16_rn(full_f32[i]);
        }
    } else if (wm.dtype == "F16") {
        std::vector<uint16_t> full_f16(static_cast<size_t>(total_rows) * total_cols);
        st.read_into(wname, full_f16.data(), full_f16.size() * sizeof(uint16_t));
        for (size_t i = 0; i < full_bf16.size(); ++i) {
            full_bf16[i] = fitq2::f32_to_bf16_rn(fitq2::f16_to_f32(full_f16[i]));
        }
    } else {
        throw std::runtime_error("GlmLoop unsupported column-sliced dtype " + wm.dtype + " for " + wname);
    }
    std::vector<uint16_t> sliced(static_cast<size_t>(local_rows) * local_cols);
    for (int r = 0; r < local_rows; ++r) {
        std::memcpy(
            sliced.data() + static_cast<size_t>(r) * local_cols,
            full_bf16.data() + static_cast<size_t>(row_start + r) * total_cols + col_start,
            static_cast<size_t>(local_cols) * sizeof(uint16_t));
    }
    w.bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sliced.size() * sizeof(uint16_t)));
    gl_cuda_check(cudaMemcpy(w.bf16, sliced.data(), sliced.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "st_bf16_col_slice");
    return w;
}

__nv_bfloat16* GlmLoopModel::upload_fitq1_bf16(FitqFile& ff, const std::string& name) {
    const std::string resolved = resolve_fitq1_name(ff, name);
    if (resolved.empty()) {
        throw std::runtime_error("GlmLoop missing FITQ 1.0 exact tensor: " + name);
    }
    std::vector<uint16_t> host_bf16;
    qwen4_fitq_read_exact_as_bf16(ff, resolved, host_bf16);
    const size_t nb = host_bf16.size() * sizeof(uint16_t);
    __nv_bfloat16* dev = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(nb));
    gl_cuda_check(cudaMemcpy(dev, host_bf16.data(), nb, cudaMemcpyHostToDevice), "upload_fitq1_bf16");
    return dev;
}

GlmLoopLinearWeight GlmLoopModel::upload_fitq1_linear(
    FitqFile& ff,
    const std::string& base_name,
    int row_start,
    int local_rows,
    int col_start,
    int local_cols) {
    GlmLoopLinearWeight w;
    w.rows = local_rows;
    w.cols = local_cols;
    const std::string resolved = resolve_fitq1_name(ff, base_name + ".weight");
    if (resolved.empty()) {
        throw std::runtime_error("GlmLoop missing FITQ 1.0 linear tensor: " + base_name);
    }
    const auto& m = ff.require_known(resolved);
    if (m.kind == FitqKind::Exact) {
        w.bf16 = upload_fitq1_bf16(ff, resolved);
        return w;
    }
    if (tp_size > 1 && (row_start != 0 || col_start != 0)) {
        throw std::runtime_error("GlmLoop FITQ 1.0 sharded projection requires tp_size == 1 for " + resolved);
    }
    auto upload_part = [&](const std::string& tname, const std::string& part) -> void* {
        const auto& tm = ff.require_known(tname);
        const size_t nb = static_cast<size_t>(tm.parts.at(part).nbytes);
        void* dptr = gpu_alloc(nb);
        if (nb > 0u) {
            std::vector<uint8_t> tmp(nb);
            ff.read_part(tname, part, tmp.data(), nb);
            gl_cuda_check(cudaMemcpy(dptr, tmp.data(), nb, cudaMemcpyHostToDevice), "fitq1_part");
        }
        return dptr;
    };

    w.rows = static_cast<int>(m.shape[0]);
    w.cols = static_cast<int>(m.shape[1]);
    w.fitq_rot_in = m.rot_in;
    w.fitq_rot_out = m.rot_out;
    if (m.has_sign_in) w.fitq_in_signs = reinterpret_cast<uint32_t*>(upload_part(m.sign_in, "bits"));
    if (m.parts.count("out_signs") > 0u) w.fitq_out_signs = reinterpret_cast<uint32_t*>(upload_part(resolved, "out_signs"));
    w.fitq_srow = reinterpret_cast<uint16_t*>(upload_part(resolved, "s_row"));

    if (m.kind == FitqKind::Plain8) {
        w.fitq_u8 = reinterpret_cast<uint8_t*>(upload_part(resolved, "u8"));
        return w;
    }
    if (m.kind == FitqKind::Packed) {
        const FitqCodeSpec* spec = fitq_code_spec(m.code);
        if (spec == nullptr) {
            throw std::runtime_error("GlmLoop unsupported FITQ 1.0 code for " + resolved);
        }
        w.fitq_streams = reinterpret_cast<uint32_t*>(upload_part(resolved, "streams"));
        w.fitq_code_id = fitq_code_to_id(m.code);
        w.fitq_W = spec->W;
        w.fitq_unit = m.unit_f32;
        w.fitq_centre = static_cast<float>(static_cast<double>(spec->centre256) / 256.0);
        return w;
    }
    throw std::runtime_error("GlmLoop unsupported FITQ 1.0 kind for " + resolved);
}

__nv_bfloat16* GlmLoopModel::upload_fitq2_bf16(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count,
    int row_cols) {
    const auto* rec = resolve_fitq2_rec(fitq2_manifest, name);
    if (rec != nullptr && rec->parts.count("data") > 0u) {
        const std::string& st_key = rec->parts.at("data");
        return upload_st_bf16(st, st_key, row_start, row_count, row_cols);
    }
    return upload_st_bf16(st, name, row_start, row_count, row_cols);
}

GlmLoopLinearWeight GlmLoopModel::upload_fitq2_linear(
    const SafetensorsFile& st,
    const std::string& base_name,
    int row_start,
    int local_rows,
    int col_start,
    int local_cols) {
    const auto* rec = resolve_fitq2_rec(fitq2_manifest, base_name + ".weight");
    if (rec == nullptr) rec = resolve_fitq2_rec(fitq2_manifest, base_name);
    if (rec != nullptr && rec->kind == fitq2::Fitq2Kind::Exact && rec->parts.count("data") > 0u) {
        const std::string& data_key = rec->parts.at("data");
        const int full_rows = static_cast<int>(rec->shape[0]);
        const int full_cols = static_cast<int>(rec->shape[1]);
        GlmLoopLinearWeight w;
        w.rows = local_rows;
        w.cols = local_cols;
        if (col_start == 0 && local_cols == full_cols) {
            w.bf16 = upload_st_bf16(st, data_key, row_start, local_rows, full_cols);
            return w;
        }
        const auto& wm = st.tensors().at(data_key);
        std::vector<uint16_t> full_bf16(static_cast<size_t>(full_rows) * full_cols);
        if (wm.dtype == "BF16") {
            st.read_into(data_key, full_bf16.data(), full_bf16.size() * sizeof(uint16_t));
        } else if (wm.dtype == "F32") {
            std::vector<float> full_f32(static_cast<size_t>(full_rows) * full_cols);
            st.read_into(data_key, full_f32.data(), full_f32.size() * sizeof(float));
            for (size_t i = 0; i < full_bf16.size(); ++i) {
                full_bf16[i] = fitq2::f32_to_bf16_rn(full_f32[i]);
            }
        } else if (wm.dtype == "F16") {
            std::vector<uint16_t> full_f16(static_cast<size_t>(full_rows) * full_cols);
            st.read_into(data_key, full_f16.data(), full_f16.size() * sizeof(uint16_t));
            for (size_t i = 0; i < full_bf16.size(); ++i) {
                full_bf16[i] = fitq2::f32_to_bf16_rn(fitq2::f16_to_f32(full_f16[i]));
            }
        } else {
            throw std::runtime_error("GlmLoop unsupported FITQ 2.0 exact dtype " + wm.dtype + " for " + data_key);
        }
        std::vector<uint16_t> sliced(static_cast<size_t>(local_rows) * local_cols);
        for (int r = 0; r < local_rows; ++r) {
            std::memcpy(
                sliced.data() + static_cast<size_t>(r) * local_cols,
                full_bf16.data() + static_cast<size_t>(row_start + r) * full_cols + col_start,
                static_cast<size_t>(local_cols) * sizeof(uint16_t));
        }
        w.bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sliced.size() * sizeof(uint16_t)));
        gl_cuda_check(cudaMemcpy(w.bf16, sliced.data(), sliced.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "fitq2_exact_slice");
        return w;
    }
    if (rec == nullptr || (rec->kind != fitq2::Fitq2Kind::Packed && rec->kind != fitq2::Fitq2Kind::Plain8)) {
        return upload_st_linear(st, base_name, local_rows, local_cols, row_start, local_rows, col_start, local_cols);
    }

    GlmLoopLinearWeight w;
    const bool is_packed = (rec->kind == fitq2::Fitq2Kind::Packed);
    const uint32_t cidx = is_packed ? fitq2::code_idx_from_id(rec->code_id) : 15u;
    const auto& desc = fitq2::FITQ2_CODE_TABLE[cidx];
    const size_t full_N = static_cast<size_t>(rec->shape[0]);
    const size_t full_K = static_cast<size_t>(rec->shape[1]);

    w.rows = local_rows;
    w.cols = local_cols;
    w.fitq2_code_idx = cidx;
    w.fitq2_rot_in = static_cast<uint32_t>(rec->rot_in);
    w.fitq2_rot_out = static_cast<uint32_t>(rec->rot_out);
    w.fitq2_unit = fitq2::effective_unit(*rec, desc);
    w.fitq2_centre = desc.centre;

    const std::string& data_key = is_packed ? rec->parts.at("streams") : rec->parts.at("u8");
    const auto& dm = st.tensors().at(data_key);
    std::vector<uint8_t> full_data(dm.nbytes);
    st.read_into(data_key, full_data.data(), dm.nbytes);

    if (is_packed) {
        std::vector<uint8_t> sliced;
        if (row_start == 0 && static_cast<size_t>(local_rows) == full_N &&
            col_start == 0 && static_cast<size_t>(local_cols) == full_K) {
            sliced = std::move(full_data);
        } else if (col_start == 0 && static_cast<size_t>(local_cols) == full_K) {
            fitq2::slice_packed_rows(desc, full_data.data(), full_N, full_K,
                                     static_cast<size_t>(row_start), static_cast<size_t>(local_rows), sliced);
        } else {
            fitq2::slice_packed_cols(desc, full_data.data(), full_N, full_K,
                                     static_cast<size_t>(col_start), static_cast<size_t>(local_cols), sliced);
        }
        w.fitq2_streams = reinterpret_cast<uint32_t*>(gpu_alloc(sliced.size()));
        gl_cuda_check(cudaMemcpy(w.fitq2_streams, sliced.data(), sliced.size(), cudaMemcpyHostToDevice), "fitq2_streams");
    } else {
        std::vector<uint8_t> sliced(static_cast<size_t>(local_rows) * local_cols);
        for (int r = 0; r < local_rows; ++r) {
            std::memcpy(
                sliced.data() + static_cast<size_t>(r) * local_cols,
                full_data.data() + static_cast<size_t>(row_start + r) * full_K + col_start,
                static_cast<size_t>(local_cols));
        }
        w.fitq2_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(sliced.size()));
        gl_cuda_check(cudaMemcpy(w.fitq2_u8, sliced.data(), sliced.size(), cudaMemcpyHostToDevice), "fitq2_u8");
    }

    const std::string& sr_key = rec->parts.at("s_row");
    std::vector<uint16_t> srow_full(full_N);
    st.read_into(sr_key, srow_full.data(), full_N * sizeof(uint16_t));
    w.fitq2_srow = reinterpret_cast<uint16_t*>(gpu_alloc(static_cast<size_t>(local_rows) * sizeof(uint16_t)));
    gl_cuda_check(cudaMemcpy(w.fitq2_srow, srow_full.data() + row_start, static_cast<size_t>(local_rows) * sizeof(uint16_t), cudaMemcpyHostToDevice), "fitq2_srow");

    if (!rec->sign_in.empty()) {
        const std::string& sin_key = fitq2_manifest.tensors.at(rec->sign_in).parts.at("bits");
        const auto& sm = st.tensors().at(sin_key);
        std::vector<uint32_t> sin_full(sm.nbytes / sizeof(uint32_t));
        st.read_into(sin_key, sin_full.data(), sm.nbytes);
        if ((col_start & 31) != 0 || (local_cols & 31) != 0 ||
            (w.fitq2_rot_in > 1u && (static_cast<uint32_t>(col_start) % w.fitq2_rot_in) != 0u)) {
            throw std::runtime_error("GlmLoop FITQ 2.0 col slice misaligned with input rotation/signs for " + base_name);
        }
        const size_t w0 = static_cast<size_t>(col_start) / 32u;
        const size_t wc = static_cast<size_t>(local_cols) / 32u;
        w.fitq2_in_signs = reinterpret_cast<uint32_t*>(gpu_alloc(wc * sizeof(uint32_t)));
        gl_cuda_check(cudaMemcpy(w.fitq2_in_signs, sin_full.data() + w0, wc * sizeof(uint32_t), cudaMemcpyHostToDevice), "fitq2_in_signs");
    }
    if (rec->parts.count("out_signs") > 0u) {
        const std::string& sout_key = rec->parts.at("out_signs");
        const auto& sm = st.tensors().at(sout_key);
        std::vector<uint32_t> sout_full(sm.nbytes / sizeof(uint32_t));
        st.read_into(sout_key, sout_full.data(), sm.nbytes);
        if ((row_start & 31) != 0 || (local_rows & 31) != 0 ||
            (w.fitq2_rot_out > 1u && (static_cast<uint32_t>(row_start) % w.fitq2_rot_out) != 0u)) {
            throw std::runtime_error("GlmLoop FITQ 2.0 row slice misaligned with output rotation/signs for " + base_name);
        }
        const size_t w0 = static_cast<size_t>(row_start) / 32u;
        const size_t wc = static_cast<size_t>(local_rows) / 32u;
        w.fitq2_out_signs = reinterpret_cast<uint32_t*>(gpu_alloc(wc * sizeof(uint32_t)));
        gl_cuda_check(cudaMemcpy(w.fitq2_out_signs, sout_full.data() + w0, wc * sizeof(uint32_t), cudaMemcpyHostToDevice), "fitq2_out_signs");
    }
    return w;
}

void GlmLoopModel::load_from_safetensors(const std::string& model_path) {
    SafetensorsFile st;
    st.open(model_path);

    embed_w = upload_st_bf16(st, "model.embed_tokens.weight");
    final_norm_w = upload_st_bf16(st, "model.norm.weight");
    lm_head_w = upload_st_linear(st, "lm_head", cfg.vocab_size, cfg.hidden_size, vocab_start_loc, vocab_count_loc, 0, cfg.hidden_size);

    loop_gate_w.resize(static_cast<size_t>(layout.cycles), nullptr);
    loop_gate_b.assign(static_cast<size_t>(layout.cycles), 0.0f);
    for (int c = 0; c < layout.cycles; ++c) {
        const std::string gw = "loop_region_gate_1_" + std::to_string(c) + ".weight";
        const std::string gb = "loop_region_gate_1_" + std::to_string(c) + ".bias";
        loop_gate_w[static_cast<size_t>(c)] = upload_st_bf16(st, gw);
        const std::string gb_res = resolve_st_name(st, gb);
        if (!gb_res.empty()) {
            const auto& bm = st.tensors().at(gb_res);
            if (bm.dtype == "F32") {
                st.read_into(gb_res, &loop_gate_b[static_cast<size_t>(c)], sizeof(float));
            } else {
                uint16_t bf = 0u;
                st.read_into(gb_res, &bf, sizeof(uint16_t));
                loop_gate_b[static_cast<size_t>(c)] = fitq2::bf16_to_f32(bf);
            }
        }
    }

    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int kv_b_head_rows = cfg.qk_nope_head_dim + cfg.v_head_dim;
    const int mla_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    layers.resize(static_cast<size_t>(layout.physical_layers));

    for (int p = 0; p < layout.physical_layers; ++p) {
        auto& lw = layers[static_cast<size_t>(p)];
        const std::string lp = "model.layers." + std::to_string(p);
        lw.is_dense = cfg.is_dense_layer(p);
        lw.has_indexer = (p < static_cast<int>(cfg.indexer_types.size()))
                             ? (cfg.indexer_types[static_cast<size_t>(p)] == "full")
                             : ((p <= 2) || ((p - 2) % 4 == 0));

        lw.input_layernorm = upload_st_bf16(st, lp + ".input_layernorm.weight");
        lw.post_attention_layernorm = upload_st_bf16(st, lp + ".post_attention_layernorm.weight");

        const std::string ap = lp + ".self_attn";
        lw.q_a_proj = upload_st_linear(st, ap + ".q_a_proj", cfg.q_lora_rank, cfg.hidden_size, 0, cfg.q_lora_rank, 0, cfg.hidden_size);
        lw.q_a_layernorm = upload_st_bf16(st, ap + ".q_a_layernorm.weight");
        lw.q_b_proj = upload_st_linear(st, ap + ".q_b_proj", cfg.num_attention_heads * qk_dim, cfg.q_lora_rank,
                                       head_start * qk_dim, local_heads * qk_dim, 0, cfg.q_lora_rank);
        lw.kv_a_proj_with_mqa = upload_st_linear(st, ap + ".kv_a_proj_with_mqa", mla_dim, cfg.hidden_size, 0, mla_dim, 0, cfg.hidden_size);
        lw.kv_a_layernorm = upload_st_bf16(st, ap + ".kv_a_layernorm.weight");
        lw.kv_b_proj = upload_st_bf16(st, ap + ".kv_b_proj.weight", head_start * kv_b_head_rows, local_heads * kv_b_head_rows, cfg.kv_lora_rank);
        lw.o_proj = upload_st_linear(st, ap + ".o_proj", cfg.hidden_size, cfg.num_attention_heads * cfg.v_head_dim,
                                     0, cfg.hidden_size, head_start * cfg.v_head_dim, local_heads * cfg.v_head_dim);

        if (lw.has_indexer) {
            const std::string ip = ap + ".indexer";
            lw.idx_wq_b = upload_st_linear(st, ip + ".wq_b", cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank,
                                           0, cfg.index_n_heads * cfg.index_head_dim, 0, cfg.q_lora_rank);
            lw.idx_wk = upload_st_linear(st, ip + ".wk", cfg.index_head_dim, cfg.hidden_size, 0, cfg.index_head_dim, 0, cfg.hidden_size);
            lw.idx_weights_proj = upload_st_linear(st, ip + ".weights_proj", cfg.index_n_heads, cfg.hidden_size, 0, cfg.index_n_heads, 0, cfg.hidden_size);
            lw.idx_k_norm_w = upload_st_bf16(st, ip + ".k_norm.weight");
            lw.idx_k_norm_b = upload_st_bf16(st, ip + ".k_norm.bias");
        }

        const std::string mp = lp + ".mlp";
        if (lw.is_dense) {
            const int inter_local = cfg.intermediate_size / tp_size;
            const int inter_start = tp_rank * inter_local;
            lw.dense_gate_proj = upload_st_linear(st, mp + ".gate_proj", cfg.intermediate_size, cfg.hidden_size, inter_start, inter_local, 0, cfg.hidden_size);
            lw.dense_up_proj = upload_st_linear(st, mp + ".up_proj", cfg.intermediate_size, cfg.hidden_size, inter_start, inter_local, 0, cfg.hidden_size);
            lw.dense_down_proj = upload_st_linear(st, mp + ".down_proj", cfg.hidden_size, cfg.intermediate_size, 0, cfg.hidden_size, inter_start, inter_local);
        } else {
            lw.moe_gate_w = upload_st_bf16(st, mp + ".gate.weight");
            lw.moe_e_score_bias = upload_st_f32(st, mp + ".gate.e_score_correction_bias");
            const std::string sp = mp + ".shared_experts";
            const int s_local = cfg.moe_intermediate_size / tp_size;
            const int s_start = tp_rank * s_local;
            lw.shared_gate_proj = upload_st_linear(st, sp + ".gate_proj", cfg.moe_intermediate_size, cfg.hidden_size, s_start, s_local, 0, cfg.hidden_size);
            lw.shared_up_proj = upload_st_linear(st, sp + ".up_proj", cfg.moe_intermediate_size, cfg.hidden_size, s_start, s_local, 0, cfg.hidden_size);
            lw.shared_down_proj = upload_st_linear(st, sp + ".down_proj", cfg.hidden_size, cfg.moe_intermediate_size, 0, cfg.hidden_size, s_start, s_local);

            const std::string e0_gate_t = resolve_st_name(st, mp + ".experts." + std::to_string(e_start) + ".gate_proj.trellis");
            const std::string e0_up_t = resolve_st_name(st, mp + ".experts." + std::to_string(e_start) + ".up_proj.trellis");
            const std::string e0_down_t = resolve_st_name(st, mp + ".experts." + std::to_string(e_start) + ".down_proj.trellis");
            bool can_pack_exl3 = (!e0_gate_t.empty() && !e0_up_t.empty() && !e0_down_t.empty());
            uint32_t g_bits = 0u;
            uint32_t u_bits = 0u;
            uint32_t d_bits = 0u;
            if (can_pack_exl3) {
                g_bits = exl3_bits_x2_from_trellis_dim2(st.tensors().at(e0_gate_t).shape[2], e0_gate_t);
                u_bits = exl3_bits_x2_from_trellis_dim2(st.tensors().at(e0_up_t).shape[2], e0_up_t);
                d_bits = exl3_bits_x2_from_trellis_dim2(st.tensors().at(e0_down_t).shape[2], e0_down_t);
                if (g_bits != u_bits) {
                    can_pack_exl3 = false;
                }
            }
            if (can_pack_exl3) {
                for (int le = 1; le < e_count; ++le) {
                    const int ge = e_start + le;
                    const std::string ep = mp + ".experts." + std::to_string(ge);
                    const std::string gt_k = resolve_st_name(st, ep + ".gate_proj.trellis");
                    const std::string ut_k = resolve_st_name(st, ep + ".up_proj.trellis");
                    const std::string dt_k = resolve_st_name(st, ep + ".down_proj.trellis");
                    if (gt_k.empty() || ut_k.empty() || dt_k.empty() ||
                        exl3_bits_x2_from_trellis_dim2(st.tensors().at(gt_k).shape[2], gt_k) != g_bits ||
                        exl3_bits_x2_from_trellis_dim2(st.tensors().at(ut_k).shape[2], ut_k) != u_bits ||
                        exl3_bits_x2_from_trellis_dim2(st.tensors().at(dt_k).shape[2], dt_k) != d_bits) {
                        can_pack_exl3 = false;
                        break;
                    }
                }
            }
            if (can_pack_exl3) {
                const size_t g_stride = exl3_matrix_trellis_bytes(
                    static_cast<uint32_t>(cfg.moe_intermediate_size), static_cast<uint32_t>(cfg.hidden_size), g_bits);
                const size_t u_stride = exl3_matrix_trellis_bytes(
                    static_cast<uint32_t>(cfg.moe_intermediate_size), static_cast<uint32_t>(cfg.hidden_size), u_bits);
                const size_t d_stride = exl3_matrix_trellis_bytes(
                    static_cast<uint32_t>(cfg.hidden_size), static_cast<uint32_t>(cfg.moe_intermediate_size), d_bits);

                std::vector<uint8_t> h_gt(static_cast<size_t>(e_count) * g_stride);
                std::vector<uint16_t> h_gsuh(static_cast<size_t>(e_count) * cfg.hidden_size);
                std::vector<uint16_t> h_gsvh(static_cast<size_t>(e_count) * cfg.moe_intermediate_size);
                std::vector<uint8_t> h_ut(static_cast<size_t>(e_count) * u_stride);
                std::vector<uint16_t> h_usuh(static_cast<size_t>(e_count) * cfg.hidden_size);
                std::vector<uint16_t> h_usvh(static_cast<size_t>(e_count) * cfg.moe_intermediate_size);
                std::vector<uint8_t> h_dt(static_cast<size_t>(e_count) * d_stride);
                std::vector<uint16_t> h_dsuh(static_cast<size_t>(e_count) * cfg.moe_intermediate_size);
                std::vector<uint16_t> h_dsvh(static_cast<size_t>(e_count) * cfg.hidden_size);

                for (int le = 0; le < e_count; ++le) {
                    const int ge = e_start + le;
                    const std::string ep = mp + ".experts." + std::to_string(ge);
                    const std::string gt_k = resolve_st_name(st, ep + ".gate_proj.trellis");
                    const std::string gsu_k = resolve_st_name(st, ep + ".gate_proj.suh");
                    const std::string gsv_k = resolve_st_name(st, ep + ".gate_proj.svh");
                    const std::string ut_k = resolve_st_name(st, ep + ".up_proj.trellis");
                    const std::string usu_k = resolve_st_name(st, ep + ".up_proj.suh");
                    const std::string usv_k = resolve_st_name(st, ep + ".up_proj.svh");
                    const std::string dt_k = resolve_st_name(st, ep + ".down_proj.trellis");
                    const std::string dsu_k = resolve_st_name(st, ep + ".down_proj.suh");
                    const std::string dsv_k = resolve_st_name(st, ep + ".down_proj.svh");
                    st.read_into(gt_k, h_gt.data() + static_cast<size_t>(le) * g_stride, g_stride);
                    st.read_into(gsu_k, h_gsuh.data() + static_cast<size_t>(le) * cfg.hidden_size, static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t));
                    st.read_into(gsv_k, h_gsvh.data() + static_cast<size_t>(le) * cfg.moe_intermediate_size, static_cast<size_t>(cfg.moe_intermediate_size) * sizeof(uint16_t));
                    st.read_into(ut_k, h_ut.data() + static_cast<size_t>(le) * u_stride, u_stride);
                    st.read_into(usu_k, h_usuh.data() + static_cast<size_t>(le) * cfg.hidden_size, static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t));
                    st.read_into(usv_k, h_usvh.data() + static_cast<size_t>(le) * cfg.moe_intermediate_size, static_cast<size_t>(cfg.moe_intermediate_size) * sizeof(uint16_t));
                    st.read_into(dt_k, h_dt.data() + static_cast<size_t>(le) * d_stride, d_stride);
                    st.read_into(dsu_k, h_dsuh.data() + static_cast<size_t>(le) * cfg.moe_intermediate_size, static_cast<size_t>(cfg.moe_intermediate_size) * sizeof(uint16_t));
                    st.read_into(dsv_k, h_dsvh.data() + static_cast<size_t>(le) * cfg.hidden_size, static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t));
                }

                lw.has_packed_exl3_experts = true;
                lw.exl3_exp_gate_bits = g_bits;
                lw.exl3_exp_gate_stride = static_cast<uint32_t>(g_stride);
                lw.exl3_exp_up_bits = u_bits;
                lw.exl3_exp_up_stride = static_cast<uint32_t>(u_stride);
                lw.exl3_exp_down_bits = d_bits;
                lw.exl3_exp_down_stride = static_cast<uint32_t>(d_stride);

                lw.exl3_exp_gate_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(h_gt.size()));
                lw.exl3_exp_gate_suh = reinterpret_cast<uint16_t*>(gpu_alloc(h_gsuh.size() * sizeof(uint16_t)));
                lw.exl3_exp_gate_svh = reinterpret_cast<uint16_t*>(gpu_alloc(h_gsvh.size() * sizeof(uint16_t)));
                lw.exl3_exp_up_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(h_ut.size()));
                lw.exl3_exp_up_suh = reinterpret_cast<uint16_t*>(gpu_alloc(h_usuh.size() * sizeof(uint16_t)));
                lw.exl3_exp_up_svh = reinterpret_cast<uint16_t*>(gpu_alloc(h_usvh.size() * sizeof(uint16_t)));
                lw.exl3_exp_down_trellis = reinterpret_cast<uint8_t*>(gpu_alloc(h_dt.size()));
                lw.exl3_exp_down_suh = reinterpret_cast<uint16_t*>(gpu_alloc(h_dsuh.size() * sizeof(uint16_t)));
                lw.exl3_exp_down_svh = reinterpret_cast<uint16_t*>(gpu_alloc(h_dsvh.size() * sizeof(uint16_t)));

                gl_cuda_check(cudaMemcpy(lw.exl3_exp_gate_trellis, h_gt.data(), h_gt.size(), cudaMemcpyHostToDevice), "exp_gt");
                gl_cuda_check(cudaMemcpy(lw.exl3_exp_gate_suh, h_gsuh.data(), h_gsuh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_gsuh");
                gl_cuda_check(cudaMemcpy(lw.exl3_exp_gate_svh, h_gsvh.data(), h_gsvh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_gsvh");
                gl_cuda_check(cudaMemcpy(lw.exl3_exp_up_trellis, h_ut.data(), h_ut.size(), cudaMemcpyHostToDevice), "exp_ut");
                gl_cuda_check(cudaMemcpy(lw.exl3_exp_up_suh, h_usuh.data(), h_usuh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_usuh");
                gl_cuda_check(cudaMemcpy(lw.exl3_exp_up_svh, h_usvh.data(), h_usvh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_usvh");
                gl_cuda_check(cudaMemcpy(lw.exl3_exp_down_trellis, h_dt.data(), h_dt.size(), cudaMemcpyHostToDevice), "exp_dt");
                gl_cuda_check(cudaMemcpy(lw.exl3_exp_down_suh, h_dsuh.data(), h_dsuh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_dsuh");
                gl_cuda_check(cudaMemcpy(lw.exl3_exp_down_svh, h_dsvh.data(), h_dsvh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "exp_dsvh");
                is_exl3_model = true;
            } else {
                lw.local_experts.resize(static_cast<size_t>(e_count));
                for (int le = 0; le < e_count; ++le) {
                    const int ge = e_start + le;
                    const std::string ep = mp + ".experts." + std::to_string(ge);
                    lw.local_experts[static_cast<size_t>(le)].gate_proj = upload_st_linear(
                        st, ep + ".gate_proj", cfg.moe_intermediate_size, cfg.hidden_size, 0, cfg.moe_intermediate_size, 0, cfg.hidden_size);
                    lw.local_experts[static_cast<size_t>(le)].up_proj = upload_st_linear(
                        st, ep + ".up_proj", cfg.moe_intermediate_size, cfg.hidden_size, 0, cfg.moe_intermediate_size, 0, cfg.hidden_size);
                    lw.local_experts[static_cast<size_t>(le)].down_proj = upload_st_linear(
                        st, ep + ".down_proj", cfg.hidden_size, cfg.moe_intermediate_size, 0, cfg.hidden_size, 0, cfg.moe_intermediate_size);
                }
            }
        }
    }
    quant_format = is_exl3_model ? "exl3" : "bf16";
}

void GlmLoopModel::load_from_fitq1(const std::string& model_path) {
    if (tp_size > 1) {
        throw std::runtime_error("GlmLoop FITQ 1.0 currently supports tp_size == 1");
    }
    is_fitq1_model = true;
    quant_format = "fitq1";

    const std::filesystem::path ends_path = std::filesystem::path(model_path) / "layers" / "ends.safetensors";
    SafetensorsFile ends_st;
    ends_st.open(ends_path.string());

    embed_w = upload_st_bf16(ends_st, "model.embed_tokens.weight");
    final_norm_w = upload_st_bf16(ends_st, "model.norm.weight");
    lm_head_w = upload_st_linear(ends_st, "lm_head", cfg.vocab_size, cfg.hidden_size, vocab_start_loc, vocab_count_loc, 0, cfg.hidden_size);

    loop_gate_w.resize(static_cast<size_t>(layout.cycles), nullptr);
    loop_gate_b.assign(static_cast<size_t>(layout.cycles), 0.0f);
    for (int c = 0; c < layout.cycles; ++c) {
        const std::string gw = "loop_region_gate_1_" + std::to_string(c) + ".weight";
        const std::string gb = "loop_region_gate_1_" + std::to_string(c) + ".bias";
        loop_gate_w[static_cast<size_t>(c)] = upload_st_bf16(ends_st, gw);
        const std::string gb_res = resolve_st_name(ends_st, gb);
        if (!gb_res.empty()) {
            const auto& bm = ends_st.tensors().at(gb_res);
            if (bm.dtype == "F32") {
                ends_st.read_into(gb_res, &loop_gate_b[static_cast<size_t>(c)], sizeof(float));
            } else {
                uint16_t bf = 0u;
                ends_st.read_into(gb_res, &bf, sizeof(uint16_t));
                loop_gate_b[static_cast<size_t>(c)] = fitq2::bf16_to_f32(bf);
            }
        }
    }

    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int mla_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    const char* env_sha = std::getenv("WARPGRID_FITQ_VERIFY_SHA");
    const bool verify_sha = (env_sha != nullptr && env_sha[0] == '1');

    layers.resize(static_cast<size_t>(layout.physical_layers));
    for (int p = 0; p < layout.physical_layers; ++p) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "layer_%03d.fitq", p);
        const std::filesystem::path lpath = std::filesystem::path(model_path) / "layers" / fname;
        FitqFile ff;
        ff.open(lpath.string(), verify_sha);

        auto& lw = layers[static_cast<size_t>(p)];
        const std::string lp = "model.layers." + std::to_string(p);
        lw.is_dense = cfg.is_dense_layer(p);
        lw.has_indexer = (p < static_cast<int>(cfg.indexer_types.size()))
                             ? (cfg.indexer_types[static_cast<size_t>(p)] == "full")
                             : ((p <= 2) || ((p - 2) % 4 == 0));

        lw.input_layernorm = upload_fitq1_bf16(ff, lp + ".input_layernorm.weight");
        lw.post_attention_layernorm = upload_fitq1_bf16(ff, lp + ".post_attention_layernorm.weight");

        const std::string ap = lp + ".self_attn";
        lw.q_a_proj = upload_fitq1_linear(ff, ap + ".q_a_proj", 0, cfg.q_lora_rank, 0, cfg.hidden_size);
        lw.q_a_layernorm = upload_fitq1_bf16(ff, ap + ".q_a_layernorm.weight");
        lw.q_b_proj = upload_fitq1_linear(ff, ap + ".q_b_proj", 0, local_heads * qk_dim, 0, cfg.q_lora_rank);
        lw.kv_a_proj_with_mqa = upload_fitq1_linear(ff, ap + ".kv_a_proj_with_mqa", 0, mla_dim, 0, cfg.hidden_size);
        lw.kv_a_layernorm = upload_fitq1_bf16(ff, ap + ".kv_a_layernorm.weight");
        lw.kv_b_proj = upload_fitq1_bf16(ff, ap + ".kv_b_proj.weight");
        lw.o_proj = upload_fitq1_linear(ff, ap + ".o_proj", 0, cfg.hidden_size, 0, local_heads * cfg.v_head_dim);

        if (lw.has_indexer) {
            const std::string ip = ap + ".indexer";
            lw.idx_wq_b = upload_fitq1_linear(ff, ip + ".wq_b", 0, cfg.index_n_heads * cfg.index_head_dim, 0, cfg.q_lora_rank);
            lw.idx_wk = upload_fitq1_linear(ff, ip + ".wk", 0, cfg.index_head_dim, 0, cfg.hidden_size);
            lw.idx_weights_proj = upload_fitq1_linear(ff, ip + ".weights_proj", 0, cfg.index_n_heads, 0, cfg.hidden_size);
            lw.idx_k_norm_w = upload_fitq1_bf16(ff, ip + ".k_norm.weight");
            lw.idx_k_norm_b = upload_fitq1_bf16(ff, ip + ".k_norm.bias");
        }

        const std::string mp = lp + ".mlp";
        if (lw.is_dense) {
            lw.dense_gate_proj = upload_fitq1_linear(ff, mp + ".gate_proj", 0, cfg.intermediate_size, 0, cfg.hidden_size);
            lw.dense_up_proj = upload_fitq1_linear(ff, mp + ".up_proj", 0, cfg.intermediate_size, 0, cfg.hidden_size);
            lw.dense_down_proj = upload_fitq1_linear(ff, mp + ".down_proj", 0, cfg.hidden_size, 0, cfg.intermediate_size);
        } else {
            lw.moe_gate_w = upload_fitq1_bf16(ff, mp + ".gate.weight");
            const std::string bias_key = resolve_fitq1_name(ff, mp + ".gate.e_score_correction_bias");
            const auto& bm = ff.require_known(bias_key);
            const size_t nb = static_cast<size_t>(bm.parts.at("data").nbytes);
            std::vector<uint8_t> raw(nb);
            ff.read_part(bias_key, "data", raw.data(), nb);
            lw.moe_e_score_bias = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(cfg.n_routed_experts) * sizeof(float)));
            if (nb == static_cast<size_t>(cfg.n_routed_experts) * sizeof(float)) {
                gl_cuda_check(cudaMemcpy(lw.moe_e_score_bias, raw.data(), nb, cudaMemcpyHostToDevice), "fitq1_bias_f32");
            } else {
                std::vector<float> fb(static_cast<size_t>(cfg.n_routed_experts));
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(raw.data());
                for (int e = 0; e < cfg.n_routed_experts; ++e) fb[static_cast<size_t>(e)] = fitq2::bf16_to_f32(bp[e]);
                gl_cuda_check(cudaMemcpy(lw.moe_e_score_bias, fb.data(), fb.size() * sizeof(float), cudaMemcpyHostToDevice), "fitq1_bias_bf16");
            }

            const std::string sp = mp + ".shared_experts";
            lw.shared_gate_proj = upload_fitq1_linear(ff, sp + ".gate_proj", 0, cfg.moe_intermediate_size, 0, cfg.hidden_size);
            lw.shared_up_proj = upload_fitq1_linear(ff, sp + ".up_proj", 0, cfg.moe_intermediate_size, 0, cfg.hidden_size);
            lw.shared_down_proj = upload_fitq1_linear(ff, sp + ".down_proj", 0, cfg.hidden_size, 0, cfg.moe_intermediate_size);

            lw.local_experts.resize(static_cast<size_t>(e_count));
            for (int le = 0; le < e_count; ++le) {
                const int ge = e_start + le;
                const std::string ep = mp + ".experts." + std::to_string(ge);
                lw.local_experts[static_cast<size_t>(le)].gate_proj = upload_fitq1_linear(ff, ep + ".gate_proj", 0, cfg.moe_intermediate_size, 0, cfg.hidden_size);
                lw.local_experts[static_cast<size_t>(le)].up_proj = upload_fitq1_linear(ff, ep + ".up_proj", 0, cfg.moe_intermediate_size, 0, cfg.hidden_size);
                lw.local_experts[static_cast<size_t>(le)].down_proj = upload_fitq1_linear(ff, ep + ".down_proj", 0, cfg.hidden_size, 0, cfg.moe_intermediate_size);
            }
        }
    }
}

void GlmLoopModel::load_from_fitq2(const std::string& model_path) {
    is_fitq2_model = true;
    quant_format = "fitq2";

    const char* env_nosig = std::getenv("WARPGRID_FITQ2_SKIP_SIG");
    fitq2_manifest = fitq2::Fitq2Manifest::load(model_path, !(env_nosig != nullptr && env_nosig[0] == '1'));
    SafetensorsFile st;
    st.open(model_path);

    const auto* emb_rec = resolve_fitq2_rec(fitq2_manifest, "model.embed_tokens.weight");
    if (emb_rec != nullptr && emb_rec->kind == fitq2::Fitq2Kind::Int8Row) {
        const std::string& u8_key = emb_rec->parts.at("u8");
        const std::string& sc_key = emb_rec->parts.at("scale");
        const auto& um = st.tensors().at(u8_key);
        const auto& sm = st.tensors().at(sc_key);
        std::vector<uint8_t> u8_buf(um.nbytes);
        std::vector<uint8_t> sc_buf(sm.nbytes);
        st.read_into(u8_key, u8_buf.data(), um.nbytes);
        st.read_into(sc_key, sc_buf.data(), sm.nbytes);
        fitq_embed_u8 = reinterpret_cast<uint8_t*>(gpu_alloc(um.nbytes));
        fitq_embed_scale = reinterpret_cast<uint16_t*>(gpu_alloc(sm.nbytes));
        gl_cuda_check(cudaMemcpy(fitq_embed_u8, u8_buf.data(), um.nbytes, cudaMemcpyHostToDevice), "fitq2_embed_u8");
        gl_cuda_check(cudaMemcpy(fitq_embed_scale, sc_buf.data(), sm.nbytes, cudaMemcpyHostToDevice), "fitq2_embed_scale");
    } else {
        embed_w = upload_fitq2_bf16(st, "model.embed_tokens.weight");
    }
    final_norm_w = upload_fitq2_bf16(st, "model.norm.weight");
    lm_head_w = upload_fitq2_linear(st, "lm_head", vocab_start_loc, vocab_count_loc, 0, cfg.hidden_size);

    loop_gate_w.resize(static_cast<size_t>(layout.cycles), nullptr);
    loop_gate_b.assign(static_cast<size_t>(layout.cycles), 0.0f);
    for (int c = 0; c < layout.cycles; ++c) {
        const std::string gw = "loop_region_gate_1_" + std::to_string(c) + ".weight";
        const std::string gb = "loop_region_gate_1_" + std::to_string(c) + ".bias";
        loop_gate_w[static_cast<size_t>(c)] = upload_fitq2_bf16(st, gw);
        const std::string gb_res = resolve_st_name(st, gb);
        if (!gb_res.empty()) {
            const auto& bm = st.tensors().at(gb_res);
            if (bm.dtype == "F32") {
                st.read_into(gb_res, &loop_gate_b[static_cast<size_t>(c)], sizeof(float));
            } else {
                uint16_t bf = 0u;
                st.read_into(gb_res, &bf, sizeof(uint16_t));
                loop_gate_b[static_cast<size_t>(c)] = fitq2::bf16_to_f32(bf);
            }
        }
    }

    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int kv_b_head_rows = cfg.qk_nope_head_dim + cfg.v_head_dim;
    const int mla_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    layers.resize(static_cast<size_t>(layout.physical_layers));

    for (int p = 0; p < layout.physical_layers; ++p) {
        auto& lw = layers[static_cast<size_t>(p)];
        const std::string lp = "model.layers." + std::to_string(p);
        lw.is_dense = cfg.is_dense_layer(p);
        lw.has_indexer = (p < static_cast<int>(cfg.indexer_types.size()))
                             ? (cfg.indexer_types[static_cast<size_t>(p)] == "full")
                             : ((p <= 2) || ((p - 2) % 4 == 0));

        lw.input_layernorm = upload_fitq2_bf16(st, lp + ".input_layernorm.weight");
        lw.post_attention_layernorm = upload_fitq2_bf16(st, lp + ".post_attention_layernorm.weight");

        const std::string ap = lp + ".self_attn";
        lw.q_a_proj = upload_fitq2_linear(st, ap + ".q_a_proj", 0, cfg.q_lora_rank, 0, cfg.hidden_size);
        lw.q_a_layernorm = upload_fitq2_bf16(st, ap + ".q_a_layernorm.weight");
        lw.q_b_proj = upload_fitq2_linear(st, ap + ".q_b_proj", head_start * qk_dim, local_heads * qk_dim, 0, cfg.q_lora_rank);
        lw.kv_a_proj_with_mqa = upload_fitq2_linear(st, ap + ".kv_a_proj_with_mqa", 0, mla_dim, 0, cfg.hidden_size);
        lw.kv_a_layernorm = upload_fitq2_bf16(st, ap + ".kv_a_layernorm.weight");
        lw.kv_b_proj = upload_fitq2_bf16(st, ap + ".kv_b_proj.weight", head_start * kv_b_head_rows, local_heads * kv_b_head_rows, cfg.kv_lora_rank);
        lw.o_proj = upload_fitq2_linear(st, ap + ".o_proj", 0, cfg.hidden_size, head_start * cfg.v_head_dim, local_heads * cfg.v_head_dim);

        if (lw.has_indexer) {
            const std::string ip = ap + ".indexer";
            lw.idx_wq_b = upload_fitq2_linear(st, ip + ".wq_b", 0, cfg.index_n_heads * cfg.index_head_dim, 0, cfg.q_lora_rank);
            lw.idx_wk = upload_fitq2_linear(st, ip + ".wk", 0, cfg.index_head_dim, 0, cfg.hidden_size);
            lw.idx_weights_proj = upload_fitq2_linear(st, ip + ".weights_proj", 0, cfg.index_n_heads, 0, cfg.hidden_size);
            lw.idx_k_norm_w = upload_fitq2_bf16(st, ip + ".k_norm.weight");
            lw.idx_k_norm_b = upload_fitq2_bf16(st, ip + ".k_norm.bias");
        }

        const std::string mp = lp + ".mlp";
        if (lw.is_dense) {
            const int inter_local = cfg.intermediate_size / tp_size;
            const int inter_start = tp_rank * inter_local;
            lw.dense_gate_proj = upload_fitq2_linear(st, mp + ".gate_proj", inter_start, inter_local, 0, cfg.hidden_size);
            lw.dense_up_proj = upload_fitq2_linear(st, mp + ".up_proj", inter_start, inter_local, 0, cfg.hidden_size);
            lw.dense_down_proj = upload_fitq2_linear(st, mp + ".down_proj", 0, cfg.hidden_size, inter_start, inter_local);
        } else {
            lw.moe_gate_w = upload_fitq2_bf16(st, mp + ".gate.weight");
            lw.moe_e_score_bias = upload_st_f32(st, mp + ".gate.e_score_correction_bias");
            const std::string sp = mp + ".shared_experts";
            const int s_local = cfg.moe_intermediate_size / tp_size;
            const int s_start = tp_rank * s_local;
            lw.shared_gate_proj = upload_fitq2_linear(st, sp + ".gate_proj", s_start, s_local, 0, cfg.hidden_size);
            lw.shared_up_proj = upload_fitq2_linear(st, sp + ".up_proj", s_start, s_local, 0, cfg.hidden_size);
            lw.shared_down_proj = upload_fitq2_linear(st, sp + ".down_proj", 0, cfg.hidden_size, s_start, s_local);

            lw.local_experts.resize(static_cast<size_t>(e_count));
            for (int le = 0; le < e_count; ++le) {
                const int ge = e_start + le;
                const std::string ep = mp + ".experts." + std::to_string(ge);
                lw.local_experts[static_cast<size_t>(le)].gate_proj = upload_fitq2_linear(st, ep + ".gate_proj", 0, cfg.moe_intermediate_size, 0, cfg.hidden_size);
                lw.local_experts[static_cast<size_t>(le)].up_proj = upload_fitq2_linear(st, ep + ".up_proj", 0, cfg.moe_intermediate_size, 0, cfg.hidden_size);
                lw.local_experts[static_cast<size_t>(le)].down_proj = upload_fitq2_linear(st, ep + ".down_proj", 0, cfg.hidden_size, 0, cfg.moe_intermediate_size);
            }
        }
    }
}

void GlmLoopModel::load(const std::string& model_path, int max_seq, int max_chunk_in, int n_slots) {
    model_dir = model_path;
    max_seq_len = max_seq;
    max_chunk = std::max(1, max_chunk_in);
    max_slots = std::max(1, n_slots);
    max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    num_kv_blocks = max_blocks_per_seq * max_slots;

    cfg = GlmLoopConfig::load_from_dir(model_path);
    layout = cfg.resolve_layout();

    if (cfg.num_attention_heads % tp_size != 0) {
        throw std::runtime_error("GlmLoop num_attention_heads must be divisible by tp_size");
    }
    if (cfg.n_routed_experts % tp_size != 0) {
        throw std::runtime_error("GlmLoop n_routed_experts must be divisible by tp_size");
    }

    local_heads = cfg.num_attention_heads / tp_size;
    head_start = tp_rank * local_heads;
    e_count = cfg.n_routed_experts / tp_size;
    e_start = tp_rank * e_count;

    const int base_v = cfg.vocab_size / tp_size;
    const int rem_v = cfg.vocab_size % tp_size;
    vocab_start_loc = tp_rank * base_v + std::min(tp_rank, rem_v);
    vocab_count_loc = base_v + (tp_rank < rem_v ? 1 : 0);

    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
    }

    gl_cuda_check(cudaStreamCreate(&stream), "cudaStreamCreate");
    gl_cublas_check(cublasCreate(&cublas), "cublasCreate");
    gl_cublas_check(cublasSetStream(cublas, stream), "cublasSetStream");

    allocate_runtime_buffers();

    const std::filesystem::path fitq1_layer0 = std::filesystem::path(model_path) / "layers" / "layer_000.fitq";
    if (is_fitq2_model_dir(model_path)) {
        load_from_fitq2(model_path);
    } else if (std::filesystem::exists(fitq1_layer0)) {
        load_from_fitq1(model_path);
    } else {
        load_from_safetensors(model_path);
    }

    all_moe_layers_graph_safe = true;
    for (const auto& lw : layers) {
        if (!lw.is_dense && !lw.has_packed_exl3_experts) {
            all_moe_layers_graph_safe = false;
            break;
        }
    }
    if (is_exl3_model) {
        const size_t max_slots_chunk = static_cast<size_t>(max_chunk) * cfg.num_experts_per_tok;
        const size_t max_act = std::min<size_t>(max_slots_chunk, static_cast<size_t>(e_count));
        const size_t max_tiles = (max_slots_chunk >> 6u) + max_act + 1u;
        const size_t moe_meta_need =
            1u + static_cast<size_t>(e_count) + (static_cast<size_t>(e_count) + 1u) +
            max_slots_chunk + 1u + 2u * max_tiles;
        cuda_exl3::preallocate_exl3_scratch(0u, moe_meta_need, stream);
    }

    if (tp_size > 1) {
        (void)tp_comm.ctrl.allreduce_and_u8(1u, tp_rank);
    }

    fprintf(stderr,
            "[glm_loop] Loaded GLM-5.4 (%s, TP=%d rank=%d, phys=%d eff=%d, heads=%d/%d, experts=%d/%d)\n",
            quant_format.c_str(), tp_size, tp_rank,
            layout.physical_layers, layout.effective_layers,
            local_heads, cfg.num_attention_heads, e_count, cfg.n_routed_experts);
}

void GlmLoopModel::linear_proj(int T, const __nv_bfloat16* x, const GlmLoopLinearWeight& W, __nv_bfloat16* y) {
    if (W.is_fitq2_packed()) {
        cuda_fitq::launch_fitq2_packed_linear_bf16(
            x, W.fitq2_streams, W.fitq2_srow, W.fitq2_in_signs, W.fitq2_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, y, nullptr,
            static_cast<uint32_t>(T), static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols),
            W.fitq2_code_idx, W.fitq2_unit, W.fitq2_centre,
            W.fitq2_rot_in, W.fitq2_rot_out, stream);
        return;
    }
    if (W.is_fitq2_plain8()) {
        cuda_fitq::launch_fitq2_plain8_linear_bf16(
            x, W.fitq2_u8, W.fitq2_srow, W.fitq2_in_signs, W.fitq2_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, y, nullptr,
            static_cast<uint32_t>(T), static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols),
            W.fitq2_rot_in, W.fitq2_rot_out, stream);
        return;
    }
    if (W.is_fitq_packed()) {
        cuda_fitq::launch_fitq_packed_linear_bf16(
            x, W.fitq_streams, W.fitq_srow, W.fitq_in_signs, W.fitq_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, y, nullptr,
            static_cast<uint32_t>(T), static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols),
            W.fitq_code_id, W.fitq_W, W.fitq_unit, W.fitq_centre,
            W.fitq_rot_in, W.fitq_rot_out, stream);
        return;
    }
    if (W.is_fitq_plain8()) {
        cuda_fitq::launch_fitq_plain8_linear_bf16(
            x, W.fitq_u8, W.fitq_srow, W.fitq_in_signs, W.fitq_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, y, nullptr,
            static_cast<uint32_t>(T), static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols),
            W.fitq_rot_in, W.fitq_rot_out, stream);
        return;
    }
    if (W.is_exl3()) {
        const int exl3_n = (W.exl3_padded_rows > 0) ? W.exl3_padded_rows : W.rows;
        if (T >= 32) {
            uint16_t* xh_f16 = reinterpret_cast<uint16_t*>(d_exl3_xh);
            cuda_exl3::launch_hadamard128_pre_bf16_to_f16(
                reinterpret_cast<const uint16_t*>(x), W.exl3_suh, xh_f16,
                static_cast<uint32_t>(T), static_cast<uint32_t>(W.cols), stream);
            __nv_bfloat16* out_buf = (exl3_n == W.rows) ? y : reinterpret_cast<__nv_bfloat16*>(d_exl3_y_f32);
            cuda_exl3::launch_exl3_prefill_dense_f16_to_bf16(
                xh_f16, W.exl3_trellis, W.exl3_svh, reinterpret_cast<uint16_t*>(out_buf),
                static_cast<uint32_t>(T), static_cast<uint32_t>(exl3_n), static_cast<uint32_t>(W.cols),
                W.exl3_bits, stream, false, W.exl3_n_major);
            if (exl3_n != W.rows) {
                const size_t n = static_cast<size_t>(T) * W.rows;
                glm_loop_bf16_strided_copy_kernel<<<(n + 255u) / 256u, 256u, 0, stream>>>(
                    out_buf, y, T, exl3_n, W.rows);
            }
            return;
        }
        cuda_exl3::launch_exl3_gemv_from_bf16(
            reinterpret_cast<const uint16_t*>(x), W.exl3_trellis, W.exl3_suh, W.exl3_svh,
            d_exl3_xh, d_exl3_y_f32,
            static_cast<uint32_t>(T), static_cast<uint32_t>(exl3_n), static_cast<uint32_t>(W.cols),
            W.exl3_bits, stream, W.exl3_n_major);
        const size_t n = static_cast<size_t>(T) * W.rows;
        if (exl3_n == W.rows) {
            glm_loop_f32_to_bf16_kernel<<<(n + 255u) / 256u, 256u, 0, stream>>>(d_exl3_y_f32, y, n);
        } else {
            glm_loop_f32_to_bf16_strided_kernel<<<(n + 255u) / 256u, 256u, 0, stream>>>(
                d_exl3_y_f32, y, T, exl3_n, W.rows);
        }
        return;
    }

    if (T == 1 && (W.cols & 7) == 0) {
        glm_loop_gemv_bf16_to_bf16_m1_kernel<<<(W.rows + 7) / 8, 256, 0, stream>>>(
            x, W.bf16, y, W.rows, W.cols);
        return;
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    gl_cublas_check(
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            W.rows, T, W.cols,
            &alpha,
            W.bf16, CUDA_R_16BF, W.cols,
            x, CUDA_R_16BF, W.cols,
            &beta,
            y, CUDA_R_16BF, W.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "linear_proj_bf16");
}

void GlmLoopModel::linear_bf16_to_f32(int T, const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int N, int K) {
    if (T == 1 && (K & 7) == 0) {
        glm_loop_gemv_bf16_to_f32_m1_kernel<<<(N + 7) / 8, 256, 0, stream>>>(x, W, y, N, K);
        return;
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    gl_cublas_check(
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, K,
            &alpha,
            W, CUDA_R_16BF, K,
            x, CUDA_R_16BF, K,
            &beta,
            y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "linear_bf16_to_f32");
}

void GlmLoopModel::check_rdma_ok() const {
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size > 1 && tp_comm.rdma.active()) {
        if (tp_comm.rdma.faulted()) {
            throw std::runtime_error("GlmLoop Direct ibverbs RDMA AllReduce transport fault");
        }
        uint32_t ab = 0u;
        gl_cuda_check(cudaMemcpy(&ab, tp_comm.rdma.ctrl_abort_dev(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "rdma_abort_chk");
        if (ab != 0u) {
            throw std::runtime_error("GlmLoop Direct ibverbs RDMA AllReduce aborted/timed out");
        }
    }
#endif
}

void GlmLoopModel::allreduce_bf16(__nv_bfloat16* dev_buf, size_t count) {
    if (tp_size <= 1 || count == 0u) return;
#ifdef WARPGRID_USE_IBVERBS
    if (tp_comm.rdma.active() && count <= static_cast<size_t>(tp_comm.rdma.max_elems())) {
        if (tp_comm.rdma.faulted()) {
            throw std::runtime_error("GlmLoop Direct ibverbs RDMA AllReduce transport fault");
        }
        uint16_t* p = reinterpret_cast<uint16_t*>(dev_buf);
        launch_nemochonk_rdma_send_bf16_signal(
            p, tp_comm.rdma.send_dev(), static_cast<uint32_t>(count),
            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
            tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_elems_dev(), tp_comm.rdma.ctrl_doorbell_dev(), stream);
        launch_nemochonk_rdma_wait_add_bf16(
            tp_comm.rdma.send_dev(), tp_comm.rdma.recv_dev(), p, static_cast<uint32_t>(count),
            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
            tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_done_dev(), tp_comm.rdma.ctrl_abort_dev(), stream);
        return;
    }
#endif
    tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(dev_buf), count, stream);
}

void GlmLoopModel::lm_head_proj(int T, const __nv_bfloat16* x, float* y_local) {
    const __nv_bfloat16* last_x = x + static_cast<size_t>(T - 1) * cfg.hidden_size;
    if (lm_head_w.is_fitq2_packed()) {
        cuda_fitq::launch_fitq2_packed_linear_bf16(
            last_x, lm_head_w.fitq2_streams, lm_head_w.fitq2_srow, lm_head_w.fitq2_in_signs, lm_head_w.fitq2_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, nullptr, y_local,
            1u, static_cast<uint32_t>(vocab_count_loc), static_cast<uint32_t>(cfg.hidden_size),
            lm_head_w.fitq2_code_idx, lm_head_w.fitq2_unit, lm_head_w.fitq2_centre,
            lm_head_w.fitq2_rot_in, lm_head_w.fitq2_rot_out, stream);
        return;
    }
    if (lm_head_w.is_fitq2_plain8()) {
        cuda_fitq::launch_fitq2_plain8_linear_bf16(
            last_x, lm_head_w.fitq2_u8, lm_head_w.fitq2_srow, lm_head_w.fitq2_in_signs, lm_head_w.fitq2_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, nullptr, y_local,
            1u, static_cast<uint32_t>(vocab_count_loc), static_cast<uint32_t>(cfg.hidden_size),
            lm_head_w.fitq2_rot_in, lm_head_w.fitq2_rot_out, stream);
        return;
    }
    if (lm_head_w.is_fitq_packed()) {
        cuda_fitq::launch_fitq_packed_linear_bf16(
            last_x, lm_head_w.fitq_streams, lm_head_w.fitq_srow, lm_head_w.fitq_in_signs, lm_head_w.fitq_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, nullptr, y_local,
            1u, static_cast<uint32_t>(vocab_count_loc), static_cast<uint32_t>(cfg.hidden_size),
            lm_head_w.fitq_code_id, lm_head_w.fitq_W, lm_head_w.fitq_unit, lm_head_w.fitq_centre,
            lm_head_w.fitq_rot_in, lm_head_w.fitq_rot_out, stream);
        return;
    }
    if (lm_head_w.is_fitq_plain8()) {
        cuda_fitq::launch_fitq_plain8_linear_bf16(
            last_x, lm_head_w.fitq_u8, lm_head_w.fitq_srow, lm_head_w.fitq_in_signs, lm_head_w.fitq_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, nullptr, y_local,
            1u, static_cast<uint32_t>(vocab_count_loc), static_cast<uint32_t>(cfg.hidden_size),
            lm_head_w.fitq_rot_in, lm_head_w.fitq_rot_out, stream);
        return;
    }
    if (lm_head_w.is_exl3()) {
        cuda_exl3::launch_exl3_gemv_from_bf16(
            reinterpret_cast<const uint16_t*>(last_x), lm_head_w.exl3_trellis, lm_head_w.exl3_suh, lm_head_w.exl3_svh,
            d_exl3_xh, y_local,
            1u, static_cast<uint32_t>(vocab_count_loc), static_cast<uint32_t>(cfg.hidden_size),
            lm_head_w.exl3_bits, stream, lm_head_w.exl3_n_major);
        return;
    }
    linear_bf16_to_f32(1, last_x, lm_head_w.bf16, y_local, vocab_count_loc, cfg.hidden_size);
}

void GlmLoopModel::run_forward_chunk(int T, int start_pos, int slot_id, bool need_full_logits, const int32_t* dev_pos) {
    auto& st = slots[static_cast<size_t>(slot_id)];
    const int H = cfg.hidden_size;
    const float attn_scale = cfg.attention_softmax_scale();

    if (fitq_embed_u8 != nullptr) {
        cuda_fitq::launch_fitq_embed_int8row_bf16(
            d_tokens, fitq_embed_u8, fitq_embed_scale, d_h,
            static_cast<uint32_t>(T), static_cast<uint32_t>(H), stream);
    } else {
        dim3 grid((H + 255) / 256, T);
        glm_loop_embed_bf16_kernel<<<grid, 256, 0, stream>>>(d_tokens, embed_w, d_h, T, H);
    }

    bool has_active_cycle = false;
    std::vector<int32_t> h_moe_ids(static_cast<size_t>(T) * cfg.num_experts_per_tok);
    std::vector<float> h_moe_wts(static_cast<size_t>(T) * cfg.num_experts_per_tok);

    for (int slot = 0; slot < layout.effective_layers; ++slot) {
        if (layout.is_region_boundary(slot)) {
            const bool ends_cycle = (slot >= layout.first_coda_slot) || (layout.cycle_index(slot) > 0);
            if (ends_cycle && has_active_cycle) {
                dim3 cgrid((H + 255) / 256, T);
                glm_loop_commit_cycle_kernel<<<cgrid, 256, 0, stream>>>(d_cycle_input, d_h, d_cycle_beta, T, H);
                has_active_cycle = false;
            }
            if (slot < layout.first_coda_slot) {
                const int cycle = layout.cycle_index(slot);
                gl_cuda_check(
                    cudaMemcpyAsync(d_cycle_input, d_h, static_cast<size_t>(T) * H * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream),
                    "save_cycle_input");
                glm_loop_damp_beta_kernel<<<T, 256, 0, stream>>>(
                    d_cycle_input, loop_gate_w[static_cast<size_t>(cycle)],
                    loop_gate_b[static_cast<size_t>(cycle)], d_cycle_beta, T, H);
                has_active_cycle = true;
            }
        }

        const int phys = layout.effective_to_physical[static_cast<size_t>(slot)];
        const auto& lw = layers[static_cast<size_t>(phys)];

        glm_loop_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(d_h, lw.input_layernorm, d_norm, T, H, cfg.rms_norm_eps);

        if (T == 1 && lw.q_a_proj.is_exl3()) {
            const int qa_n = (lw.q_a_proj.exl3_padded_rows > 0) ? lw.q_a_proj.exl3_padded_rows : lw.q_a_proj.rows;
            cuda_exl3::launch_exl3_gemv_from_bf16(
                reinterpret_cast<const uint16_t*>(d_norm), lw.q_a_proj.exl3_trellis,
                lw.q_a_proj.exl3_suh, lw.q_a_proj.exl3_svh, d_exl3_xh, d_exl3_y_f32,
                1u, static_cast<uint32_t>(qa_n), static_cast<uint32_t>(H),
                lw.q_a_proj.exl3_bits, stream, lw.q_a_proj.exl3_n_major);
            glm_loop_rmsnorm_f32_to_bf16_kernel<<<1, 256, 0, stream>>>(
                d_exl3_y_f32, lw.q_a_layernorm, d_q_a_norm, 1, cfg.q_lora_rank, cfg.rms_norm_eps);
        } else {
            linear_proj(T, d_norm, lw.q_a_proj, d_q_a);
            glm_loop_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(d_q_a, lw.q_a_layernorm, d_q_a_norm, T, cfg.q_lora_rank, cfg.rms_norm_eps);
        }
        linear_proj(T, d_q_a_norm, lw.q_b_proj, d_q_b);
        if (T == 1 && lw.kv_a_proj_with_mqa.is_exl3()) {
            const int kva_n = (lw.kv_a_proj_with_mqa.exl3_padded_rows > 0)
                                  ? lw.kv_a_proj_with_mqa.exl3_padded_rows
                                  : lw.kv_a_proj_with_mqa.rows;
            cuda_exl3::launch_exl3_gemv_from_bf16(
                reinterpret_cast<const uint16_t*>(d_norm), lw.kv_a_proj_with_mqa.exl3_trellis,
                lw.kv_a_proj_with_mqa.exl3_suh, lw.kv_a_proj_with_mqa.exl3_svh, d_exl3_xh, d_exl3_y_f32,
                1u, static_cast<uint32_t>(kva_n), static_cast<uint32_t>(H),
                lw.kv_a_proj_with_mqa.exl3_bits, stream, lw.kv_a_proj_with_mqa.exl3_n_major);
            glm_loop_kv_norm_rope_cache_write_f32_kernel<<<1, 256, 0, stream>>>(
                d_exl3_y_f32, lw.kv_a_layernorm, st.kv_cache[static_cast<size_t>(slot)],
                1, kva_n, start_pos, dev_pos, cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.rms_norm_eps, cfg.rope_theta);
        } else {
            linear_proj(T, d_norm, lw.kv_a_proj_with_mqa, d_kv_a);
            glm_loop_kv_norm_rope_cache_write_kernel<<<T, 256, 0, stream>>>(
                d_kv_a, lw.kv_a_layernorm, st.kv_cache[static_cast<size_t>(slot)],
                T, start_pos, dev_pos, cfg.kv_lora_rank, cfg.qk_rope_head_dim, cfg.rms_norm_eps, cfg.rope_theta);
        }

        const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        const int mla_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        const int kv_b_head_rows = cfg.qk_nope_head_dim + cfg.v_head_dim;
        const long long kv_b_stride = static_cast<long long>(kv_b_head_rows) * cfg.kv_lora_rank;
        const float gemm_alpha = 1.0f;
        const float gemm_beta = 0.0f;

        if (T == 1) {
            dim3 qgrid((cfg.kv_lora_rank + 127) / 128, local_heads);
            glm_loop_q_absorb_rope_m1_kernel<<<qgrid, 128, 0, stream>>>(
                d_q_b, lw.kv_b_proj, d_q_mla, local_heads,
                cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.v_head_dim,
                cfg.kv_lora_rank, start_pos, dev_pos, cfg.rope_theta);
        } else {
            gl_cublas_check(
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    cfg.kv_lora_rank, T, cfg.qk_nope_head_dim,
                    &gemm_alpha,
                    lw.kv_b_proj, CUDA_R_16BF, cfg.kv_lora_rank, kv_b_stride,
                    d_q_b, CUDA_R_16BF, local_heads * qk_dim, qk_dim,
                    &gemm_beta,
                    d_q_mla, CUDA_R_16BF, local_heads * mla_dim, mla_dim,
                    local_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "q_absorb_batched");
            glm_loop_q_rope_only_kernel<<<T * local_heads, 32, 0, stream>>>(
                d_q_b, d_q_mla, T, local_heads,
                cfg.qk_nope_head_dim, cfg.qk_rope_head_dim, cfg.kv_lora_rank,
                start_pos, cfg.rope_theta);
        }

        if (layout.is_full_indexer_slot(slot)) {
            linear_proj(T, d_norm, lw.idx_wk, d_idx_k);
            glm_loop_indexer_k_norm_rope_cache_kernel<<<T, 128, 0, stream>>>(
                d_idx_k, lw.idx_k_norm_w, lw.idx_k_norm_b, st.idx_k_cache[static_cast<size_t>(slot)],
                T, start_pos, dev_pos, cfg.index_head_dim, cfg.qk_rope_head_dim, cfg.rms_norm_eps, cfg.rope_theta);

            if (start_pos + T > cfg.index_topk) {
                linear_proj(T, d_q_a_norm, lw.idx_wq_b, d_idx_q);
                linear_proj(T, d_norm, lw.idx_weights_proj, d_idx_w);
                glm_loop_indexer_q_rope_kernel<<<T * cfg.index_n_heads, 64, 0, stream>>>(
                    d_idx_q, T, cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim, start_pos, cfg.rope_theta);

                const int valid_total = start_pos + T;
                dim3 sgrid((valid_total + 127) / 128, T);
                glm_loop_indexer_scores_kernel<<<sgrid, 128, 0, stream>>>(
                    d_idx_q, st.idx_k_cache[static_cast<size_t>(slot)], d_idx_w, d_idx_scores,
                    T, start_pos, cfg.index_n_heads, cfg.index_head_dim, max_seq_len);
                glm_loop_indexer_topk_kernel<<<T, 128, 0, stream>>>(
                    d_idx_scores, d_slot_topk[static_cast<size_t>(slot)], T, start_pos, cfg.index_topk, max_seq_len);
            }
        }

        const int topk_src = layout.topk_source_slot[static_cast<size_t>(slot)];
        const bool is_later = layout.is_later_cycle_slot(slot);
        const int prefix_slot = is_later ? layout.paired_cycle0_slot(slot) : slot;
        const __nv_bfloat16* prefix_kv = st.kv_cache[static_cast<size_t>(prefix_slot)];
        const __nv_bfloat16* window_kv = is_later ? st.kv_cache[static_cast<size_t>(slot)] : nullptr;

        glm_loop_mla_attn_kernel<<<T * local_heads, 256, 0, stream>>>(
            d_q_mla, prefix_kv, d_slot_topk[static_cast<size_t>(topk_src)], window_kv, d_attn_lat,
            T, local_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim,
            cfg.index_topk, is_later ? cfg.loop_swa_window : 0, start_pos, dev_pos, attn_scale);

        if (T == 1 && (cfg.kv_lora_rank & 7) == 0) {
            const int v_rows = local_heads * cfg.v_head_dim;
            glm_loop_v_project_m1_kernel<<<(v_rows + 7) / 8, 256, 0, stream>>>(
                d_attn_lat, lw.kv_b_proj, d_attn_v, local_heads,
                cfg.qk_nope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank);
        } else {
            gl_cublas_check(
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    cfg.v_head_dim, T, cfg.kv_lora_rank,
                    &gemm_alpha,
                    lw.kv_b_proj + static_cast<size_t>(cfg.qk_nope_head_dim) * cfg.kv_lora_rank,
                    CUDA_R_16BF, cfg.kv_lora_rank, kv_b_stride,
                    d_attn_lat, CUDA_R_16BF, local_heads * cfg.kv_lora_rank, cfg.kv_lora_rank,
                    &gemm_beta,
                    d_attn_v, CUDA_R_16BF, local_heads * cfg.v_head_dim, cfg.v_head_dim,
                    local_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "v_project_batched");
        }

        const size_t n_th = static_cast<size_t>(T) * H;
        bool o_proj_rdma_fused = false;
#ifdef WARPGRID_USE_IBVERBS
        if (T == 1 && tp_size > 1 && tp_comm.rdma.active() &&
            lw.o_proj.is_exl3() && n_th <= static_cast<size_t>(tp_comm.rdma.max_elems())) {
            if (tp_comm.rdma.faulted()) {
                throw std::runtime_error("GlmLoop Direct ibverbs RDMA AllReduce transport fault");
            }
            cuda_exl3::launch_exl3_gemv_from_bf16(
                reinterpret_cast<const uint16_t*>(d_attn_v), lw.o_proj.exl3_trellis,
                lw.o_proj.exl3_suh, lw.o_proj.exl3_svh, d_exl3_xh, d_exl3_y_f32,
                1u, static_cast<uint32_t>(H), static_cast<uint32_t>(lw.o_proj.cols),
                lw.o_proj.exl3_bits, stream, lw.o_proj.exl3_n_major);
            glm_loop_rdma_send_f32_as_bf16_signal_kernel<<<1, 256, 0, stream>>>(
                d_exl3_y_f32, nullptr, tp_comm.rdma.send_dev(), static_cast<uint32_t>(H),
                DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_elems_dev(), tp_comm.rdma.ctrl_doorbell_dev());
            launch_nemochonk_rdma_wait_add_bf16(
                tp_comm.rdma.send_dev(), tp_comm.rdma.recv_dev(), reinterpret_cast<uint16_t*>(d_attn_out),
                static_cast<uint32_t>(H), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_done_dev(), tp_comm.rdma.ctrl_abort_dev(), stream);
            o_proj_rdma_fused = true;
        }
#endif
        if (!o_proj_rdma_fused) {
            linear_proj(T, d_attn_v, lw.o_proj, d_attn_out);
            allreduce_bf16(d_attn_out, n_th);
        }

        glm_loop_residual_add_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
            d_h, d_attn_out, lw.post_attention_layernorm, d_norm, T, H, cfg.rms_norm_eps);

        if (lw.is_dense) {
            const int inter_local = cfg.intermediate_size / tp_size;
            linear_proj(T, d_norm, lw.dense_gate_proj, d_mlp_gate);
            linear_proj(T, d_norm, lw.dense_up_proj, d_mlp_up);
            const size_t n_ti = static_cast<size_t>(T) * inter_local;
            glm_loop_swiglu_bf16_kernel<<<(n_ti + 255u) / 256u, 256u, 0, stream>>>(d_mlp_gate, d_mlp_up, d_mlp_act, n_ti);
            linear_proj(T, d_mlp_act, lw.dense_down_proj, d_mlp_out);
            allreduce_bf16(d_mlp_out, n_th);
            glm_loop_add_inplace_bf16_kernel<<<(n_th + 255u) / 256u, 256u, 0, stream>>>(d_h, d_mlp_out, n_th);
        } else {
            const int s_local = cfg.moe_intermediate_size / tp_size;
            const bool fused_exl3_shexp =
                (T < 32) && lw.has_packed_exl3_experts &&
                lw.shared_gate_proj.is_exl3() && lw.shared_up_proj.is_exl3() && lw.shared_down_proj.is_exl3() &&
                (lw.shared_gate_proj.exl3_n_major == lw.shared_up_proj.exl3_n_major);
            if (fused_exl3_shexp && T >= 2) {
                uint16_t* xh_g = reinterpret_cast<uint16_t*>(d_exl3_xh);
                uint16_t* xh_u = xh_g + static_cast<size_t>(T) * H;
                cuda_exl3::launch_hadamard128_pre_bf16_to_f16(
                    reinterpret_cast<const uint16_t*>(d_norm), lw.shared_gate_proj.exl3_suh, xh_g,
                    static_cast<uint32_t>(T), static_cast<uint32_t>(H), stream);
                cuda_exl3::launch_hadamard128_pre_bf16_to_f16(
                    reinterpret_cast<const uint16_t*>(d_norm), lw.shared_up_proj.exl3_suh, xh_u,
                    static_cast<uint32_t>(T), static_cast<uint32_t>(H), stream);
                bool shexp_is_xh = false;
                float* shexp_gate_tmp = d_exl3_y_f32;
                float* shexp_up_tmp = d_exl3_y_f32 + static_cast<size_t>(T) * s_local;
                cuda_exl3::launch_exl3_dense_gate_up_swiglu_from_xh_f16(
                    xh_g, xh_u,
                    lw.shared_gate_proj.exl3_trellis, lw.shared_gate_proj.exl3_svh, lw.shared_gate_proj.exl3_bits,
                    lw.shared_up_proj.exl3_trellis, lw.shared_up_proj.exl3_svh, lw.shared_up_proj.exl3_bits,
                    shexp_gate_tmp, shexp_up_tmp, reinterpret_cast<float*>(d_mlp_act),
                    static_cast<uint32_t>(T), static_cast<uint32_t>(s_local), static_cast<uint32_t>(H),
                    0.0f, stream, lw.shared_gate_proj.exl3_n_major,
                    lw.shared_down_proj.exl3_suh, &shexp_is_xh);
                if (shexp_is_xh) {
                    cuda_exl3::launch_exl3_gemv_from_xh_f16(
                        reinterpret_cast<const uint16_t*>(d_mlp_act),
                        lw.shared_down_proj.exl3_trellis, lw.shared_down_proj.exl3_svh, d_exl3_y_f32,
                        static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(s_local),
                        lw.shared_down_proj.exl3_bits, stream, lw.shared_down_proj.exl3_n_major);
                } else {
                    cuda_exl3::launch_exl3_gemv(
                        reinterpret_cast<const float*>(d_mlp_act),
                        lw.shared_down_proj.exl3_trellis, lw.shared_down_proj.exl3_suh, lw.shared_down_proj.exl3_svh,
                        d_exl3_xh, d_exl3_y_f32,
                        static_cast<uint32_t>(T), static_cast<uint32_t>(H), static_cast<uint32_t>(s_local),
                        lw.shared_down_proj.exl3_bits, stream, lw.shared_down_proj.exl3_n_major);
                }
            } else if (fused_exl3_shexp && T == 1) {
                cuda_exl3::launch_exl3_gemv_from_bf16(
                    reinterpret_cast<const uint16_t*>(d_norm),
                    lw.shared_gate_proj.exl3_trellis, lw.shared_gate_proj.exl3_suh, lw.shared_gate_proj.exl3_svh,
                    d_exl3_xh, d_exl3_y_f32,
                    1u, static_cast<uint32_t>(s_local), static_cast<uint32_t>(H),
                    lw.shared_gate_proj.exl3_bits, stream, lw.shared_gate_proj.exl3_n_major);
                cuda_exl3::launch_exl3_gemv_from_bf16(
                    reinterpret_cast<const uint16_t*>(d_norm),
                    lw.shared_up_proj.exl3_trellis, lw.shared_up_proj.exl3_suh, lw.shared_up_proj.exl3_svh,
                    d_exl3_xh, d_exl3_y_f32 + s_local,
                    1u, static_cast<uint32_t>(s_local), static_cast<uint32_t>(H),
                    lw.shared_up_proj.exl3_bits, stream, lw.shared_up_proj.exl3_n_major);
                const size_t n_ts = static_cast<size_t>(s_local);
                glm_loop_swiglu_f32_to_bf16_kernel<<<(n_ts + 255u) / 256u, 256u, 0, stream>>>(
                    d_exl3_y_f32, d_exl3_y_f32 + s_local, d_mlp_act, n_ts);
                cuda_exl3::launch_exl3_gemv_from_bf16(
                    reinterpret_cast<const uint16_t*>(d_mlp_act),
                    lw.shared_down_proj.exl3_trellis, lw.shared_down_proj.exl3_suh, lw.shared_down_proj.exl3_svh,
                    d_exl3_xh, d_exl3_y_f32,
                    1u, static_cast<uint32_t>(H), static_cast<uint32_t>(s_local),
                    lw.shared_down_proj.exl3_bits, stream, lw.shared_down_proj.exl3_n_major);
            } else {
                linear_proj(T, d_norm, lw.shared_gate_proj, d_mlp_gate);
                linear_proj(T, d_norm, lw.shared_up_proj, d_mlp_up);
                const size_t n_ts = static_cast<size_t>(T) * s_local;
                glm_loop_swiglu_bf16_kernel<<<(n_ts + 255u) / 256u, 256u, 0, stream>>>(d_mlp_gate, d_mlp_up, d_mlp_act, n_ts);
                linear_proj(T, d_mlp_act, lw.shared_down_proj, d_mlp_out);
            }

            linear_bf16_to_f32(T, d_norm, lw.moe_gate_w, d_router_logits, cfg.n_routed_experts, H);
            glm_loop_moe_router_noaux_tc_kernel<<<T, 32, 0, stream>>>(
                d_router_logits, lw.moe_e_score_bias, d_moe_ids, d_moe_wts,
                T, cfg.n_routed_experts, cfg.num_experts_per_tok,
                cfg.norm_topk_prob ? 1 : 0, cfg.routed_scaling_factor);

            gl_cuda_check(cudaMemsetAsync(d_moe_accum, 0, n_th * sizeof(float), stream), "moe_accum_zero");
            if (lw.has_packed_exl3_experts) {
                bool act_is_f16_xh = false;
                cuda_exl3::launch_exl3_moe_gate_up_swiglu(
                    reinterpret_cast<const float*>(d_norm),
                    lw.exl3_exp_gate_trellis, lw.exl3_exp_gate_suh, lw.exl3_exp_gate_svh,
                    lw.exl3_exp_gate_bits, lw.exl3_exp_gate_stride,
                    lw.exl3_exp_up_trellis, lw.exl3_exp_up_suh, lw.exl3_exp_up_svh,
                    lw.exl3_exp_up_bits, lw.exl3_exp_up_stride,
                    d_moe_ids, d_exl3_moe_xh, d_exl3_moe_act,
                    static_cast<uint32_t>(T), static_cast<uint32_t>(cfg.num_experts_per_tok),
                    static_cast<uint32_t>(cfg.moe_intermediate_size), static_cast<uint32_t>(H),
                    static_cast<uint32_t>(e_start), static_cast<uint32_t>(e_count),
                    0.0f, stream, nullptr, nullptr, lw.exl3_exp_down_suh, &act_is_f16_xh,
                    false, true);
                cuda_exl3::launch_exl3_moe_down_accum(
                    d_exl3_moe_act,
                    lw.exl3_exp_down_trellis, lw.exl3_exp_down_suh, lw.exl3_exp_down_svh,
                    lw.exl3_exp_down_bits, lw.exl3_exp_down_stride,
                    d_moe_ids, d_moe_wts, d_exl3_moe_xh, d_moe_accum,
                    static_cast<uint32_t>(T), static_cast<uint32_t>(cfg.num_experts_per_tok),
                    static_cast<uint32_t>(H), static_cast<uint32_t>(cfg.moe_intermediate_size),
                    static_cast<uint32_t>(e_start), static_cast<uint32_t>(e_count),
                    stream, lw.exl3_exp_gate_bits == lw.exl3_exp_up_bits, act_is_f16_xh);
            } else {
                gl_cuda_check(cudaMemcpyAsync(h_moe_ids.data(), d_moe_ids, h_moe_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "moe_ids_d2h");
                gl_cuda_check(cudaMemcpyAsync(h_moe_wts.data(), d_moe_wts, h_moe_wts.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "moe_wts_d2h");
                gl_cuda_check(cudaStreamSynchronize(stream), "moe_route_sync");

                for (int t = 0; t < T; ++t) {
                    const __nv_bfloat16* x_tok = d_norm + static_cast<size_t>(t) * H;
                    float* acc_tok = d_moe_accum + static_cast<size_t>(t) * H;
                    for (int k = 0; k < cfg.num_experts_per_tok; ++k) {
                        const int ge = h_moe_ids[static_cast<size_t>(t) * cfg.num_experts_per_tok + k];
                        if (ge < e_start || ge >= e_start + e_count) continue;
                        const float wt = h_moe_wts[static_cast<size_t>(t) * cfg.num_experts_per_tok + k];
                        const auto& ex = lw.local_experts[static_cast<size_t>(ge - e_start)];
                        linear_proj(1, x_tok, ex.gate_proj, d_exp_gate);
                        linear_proj(1, x_tok, ex.up_proj, d_exp_up);
                        glm_loop_swiglu_bf16_kernel<<<(cfg.moe_intermediate_size + 255) / 256, 256, 0, stream>>>(
                            d_exp_gate, d_exp_up, d_mlp_act, static_cast<size_t>(cfg.moe_intermediate_size));
                        linear_proj(1, d_mlp_act, ex.down_proj, d_exp_out);
                        glm_loop_moe_accum_row_kernel<<<(H + 255) / 256, 256, 0, stream>>>(d_exp_out, acc_tok, wt, H);
                    }
                }
            }

            bool moe_rdma_fused = false;
#ifdef WARPGRID_USE_IBVERBS
            if (T == 1 && fused_exl3_shexp && tp_size > 1 && tp_comm.rdma.active() &&
                n_th <= static_cast<size_t>(tp_comm.rdma.max_elems())) {
                if (tp_comm.rdma.faulted()) {
                    throw std::runtime_error("GlmLoop Direct ibverbs RDMA AllReduce transport fault");
                }
                glm_loop_rdma_send_f32_as_bf16_signal_kernel<<<1, 256, 0, stream>>>(
                    d_exl3_y_f32, d_moe_accum, tp_comm.rdma.send_dev(), static_cast<uint32_t>(H),
                    DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_elems_dev(), tp_comm.rdma.ctrl_doorbell_dev());
                launch_nemochonk_rdma_wait_add_bf16(
                    tp_comm.rdma.send_dev(), tp_comm.rdma.recv_dev(), reinterpret_cast<uint16_t*>(d_mlp_out),
                    static_cast<uint32_t>(H), DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                    tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_done_dev(), tp_comm.rdma.ctrl_abort_dev(), stream);
                moe_rdma_fused = true;
            }
#endif
            if (!moe_rdma_fused) {
                if (fused_exl3_shexp) {
                    glm_loop_add_two_f32_to_bf16_kernel<<<(n_th + 255u) / 256u, 256u, 0, stream>>>(
                        d_exl3_y_f32, d_moe_accum, d_mlp_out, n_th);
                } else {
                    glm_loop_add_f32_to_bf16_kernel<<<(n_th + 255u) / 256u, 256u, 0, stream>>>(d_mlp_out, d_moe_accum, n_th);
                }
                allreduce_bf16(d_mlp_out, n_th);
            }
            glm_loop_add_inplace_bf16_kernel<<<(n_th + 255u) / 256u, 256u, 0, stream>>>(d_h, d_mlp_out, n_th);
        }
    }

    if (layout.coda_layers == 0 && has_active_cycle) {
        dim3 cgrid((H + 255) / 256, T);
        glm_loop_commit_cycle_kernel<<<cgrid, 256, 0, stream>>>(d_cycle_input, d_h, d_cycle_beta, T, H);
    }

    st.seq_len = std::max(st.seq_len, start_pos + T);
    glm_loop_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(d_h, final_norm_w, d_norm, T, H, cfg.rms_norm_eps);
    lm_head_proj(T, d_norm, d_logits_local);

    if (!need_full_logits && tp_size == 1) {
        glm_loop_argmax_f32_kernel<<<1, 256, 0, stream>>>(d_logits_local, d_argmax, vocab_count_loc, vocab_start_loc);
    }
}

void GlmLoopModel::execute_reset_cache_local(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    slots[static_cast<size_t>(slot_id)].seq_len = 0;
}

void GlmLoopModel::reset_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ResetCache;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd);
    }
    execute_reset_cache_local(slot_id);
}

void GlmLoopModel::run_forward_decode_m1(int start_pos, int slot_id, bool need_full_logits) {
    bool rdma_graph_ok = (tp_size == 1);
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size > 1 && tp_comm.rdma.active() &&
        static_cast<size_t>(cfg.hidden_size) <= static_cast<size_t>(tp_comm.rdma.max_elems())) {
        rdma_graph_ok = true;
    }
#endif
    const bool graph_eligible =
        is_exl3_model &&
        all_moe_layers_graph_safe &&
        (tp_size > 1 || !need_full_logits) &&
        (start_pos + 1 <= cfg.index_topk) &&
        rdma_graph_ok &&
        (slot_id >= 0 && slot_id < static_cast<int>(decode_graphs.size()));
    if (!graph_eligible) {
        run_forward_chunk(1, start_pos, slot_id, need_full_logits, nullptr);
        return;
    }

    const int32_t pos_val = start_pos;
    gl_cuda_check(cudaMemcpyAsync(d_pos, &pos_val, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pos_h2d");
    const size_t si = static_cast<size_t>(slot_id);
    if (!decode_graph_warmed[si]) {
        run_forward_chunk(1, start_pos, slot_id, need_full_logits, d_pos);
        decode_graph_warmed[si] = true;
        return;
    }
    if (decode_graphs[si] == nullptr) {
        gl_cuda_check(cudaStreamSynchronize(stream), "graph_pre_sync");
        cudaGraph_t graph = nullptr;
        gl_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "graph_begin");
        run_forward_chunk(1, start_pos, slot_id, need_full_logits, d_pos);
        gl_cuda_check(cudaStreamEndCapture(stream, &graph), "graph_end");
        gl_cuda_check(cudaGraphInstantiate(&decode_graphs[si], graph, nullptr, nullptr, 0), "graph_inst");
        cudaGraphDestroy(graph);
    }
    gl_cuda_check(cudaGraphLaunch(decode_graphs[si], stream), "graph_launch");
    slots[si].seq_len = std::max(slots[si].seq_len, start_pos + 1);
}

int32_t GlmLoopModel::execute_forward_greedy_local(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    int32_t result = 0;
    for (int off = 0; off < T; off += max_chunk) {
        const int cur = std::min(max_chunk, T - off);
        gl_cuda_check(cudaMemcpyAsync(d_tokens, h_tokens + off, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "toks_h2d");
        const bool is_last = (off + cur == T);
        if (cur == 1) {
            run_forward_decode_m1(start_pos + off, slot_id, tp_size > 1);
        } else {
            run_forward_chunk(cur, start_pos + off, slot_id, tp_size > 1);
        }
        if (is_last) {
            if (tp_size == 1) {
                gl_cuda_check(cudaMemcpyAsync(&result, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "argmax_d2h");
                gl_cuda_check(cudaStreamSynchronize(stream), "greedy_sync");
            } else {
                tp_comm.allgather_f32(d_logits_local, d_logits, static_cast<size_t>(vocab_count_loc), stream);
                glm_loop_argmax_f32_kernel<<<1, 256, 0, stream>>>(d_logits, d_argmax, cfg.vocab_size, 0);
                gl_cuda_check(cudaMemcpyAsync(&result, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "tp_argmax_d2h");
                gl_cuda_check(cudaStreamSynchronize(stream), "tp_greedy_sync");
                check_rdma_ok();
            }
        }
    }
    return result;
}

void GlmLoopModel::execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id) {
    for (int off = 0; off < T; off += max_chunk) {
        const int cur = std::min(max_chunk, T - off);
        gl_cuda_check(cudaMemcpyAsync(d_tokens, h_tokens + off, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "toks_h2d");
        const bool is_last = (off + cur == T);
        if (cur == 1) {
            run_forward_decode_m1(start_pos + off, slot_id, true);
        } else {
            run_forward_chunk(cur, start_pos + off, slot_id, true);
        }
        if (is_last) {
            if (tp_size == 1) {
                std::vector<float> local_logits(static_cast<size_t>(vocab_count_loc));
                gl_cuda_check(cudaMemcpyAsync(local_logits.data(), d_logits_local, local_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "logits_d2h");
                gl_cuda_check(cudaStreamSynchronize(stream), "logits_sync");
                if (h_logits != nullptr) *h_logits = std::move(local_logits);
            } else {
                tp_comm.allgather_f32(d_logits_local, d_logits, static_cast<size_t>(vocab_count_loc), stream);
                if (tp_rank == 0 && h_logits != nullptr) {
                    h_logits->resize(static_cast<size_t>(cfg.vocab_size));
                    gl_cuda_check(cudaMemcpyAsync(h_logits->data(), d_logits, h_logits->size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "tp_logits_d2h");
                }
                gl_cuda_check(cudaStreamSynchronize(stream), "tp_logits_sync");
                check_rdma_ok();
            }
        }
    }
}

void GlmLoopModel::bcast_tp_cmd(const DsTpStepCmd& cmd, const int32_t* tokens, int n_toks) {
    if (tp_size <= 1 || tp_rank != 0) return;
    DsTpStepCmd wire = cmd;
    wire.n_toks = n_toks;
    tp_comm.ctrl.broadcast_bytes(&wire, sizeof(wire));
    if (n_toks > 0 && tokens != nullptr) {
        tp_comm.ctrl.broadcast_bytes(tokens, static_cast<size_t>(n_toks) * sizeof(int32_t));
    }
}

int32_t GlmLoopModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardGreedy;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, h_tokens, T);
    }
    return execute_forward_greedy_local(h_tokens, T, start_pos, slot_id);
}

void GlmLoopModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardLogits;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, h_tokens, T);
    }
    execute_forward_logits_local(h_tokens, T, start_pos, &h_logits, slot_id);
}

void GlmLoopModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
    }
}

void GlmLoopModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    h_logits_flat.resize(static_cast<size_t>(B) * cfg.vocab_size);
    std::vector<float> row;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
        std::memcpy(
            h_logits_flat.data() + static_cast<size_t>(b) * cfg.vocab_size,
            row.data(),
            static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
}

void GlmLoopModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    bool all_greedy = true;
    for (int b = 0; b < B; ++b) {
        const float temp = (temps != nullptr) ? temps[b] : 0.0f;
        const bool has_budget = (think_trackers != nullptr && think_trackers[b] != nullptr && think_trackers[b]->budget > 0);
        const bool has_dry = (dry_trackers != nullptr && dry_trackers[b] != nullptr && dry_trackers[b]->enabled());
        if (temp > 0.0f || has_budget || has_dry) {
            all_greedy = false;
            break;
        }
    }
    if (all_greedy) {
        forward_batch_decode_greedy(h_tokens, h_slots, h_positions, B, h_out_tokens);
        return;
    }
    std::vector<float> logits;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], logits, h_slots[b]);
        const float temp = (temps != nullptr) ? temps[b] : 0.0f;
        const float top_p = (top_ps != nullptr) ? top_ps[b] : 1.0f;
        const int top_k = (top_ks != nullptr) ? top_ks[b] : 0;
        const float min_p = (min_ps != nullptr) ? min_ps[b] : 0.0f;
        int32_t bias_tok = -1;
        float bias_val = 0.0f;
        if (think_trackers != nullptr && think_trackers[b] != nullptr) {
            bias_tok = think_trackers[b]->end_message_id;
            bias_val = think_trackers[b]->end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> dry_pen;
        const std::vector<std::pair<int32_t, float>>* dry_ptr = nullptr;
        if (dry_trackers != nullptr && dry_trackers[b] != nullptr && dry_trackers[b]->enabled()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pen);
            if (!dry_pen.empty()) dry_ptr = &dry_pen;
        }
        h_out_tokens[b] = sample_token(logits, temp, top_p, *rngs[b], 0.0f, bias_tok, bias_val, top_k, min_p, dry_ptr);
    }
}

void GlmLoopModel::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    std::vector<int32_t> toks;
    while (true) {
        DsTpStepCmd cmd{};
        try {
            tp_comm.ctrl.recv_bytes(&cmd, sizeof(cmd));
            if (cmd.n_toks > 0) {
                toks.resize(static_cast<size_t>(cmd.n_toks));
                tp_comm.ctrl.recv_bytes(toks.data(), toks.size() * sizeof(int32_t));
            } else {
                toks.clear();
            }
        } catch (...) {
            break;
        }
        if (cmd.op == DsTpOp::Shutdown) break;
        if (cmd.op == DsTpOp::ResetCache) {
            execute_reset_cache_local(cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardGreedy) {
            (void)execute_forward_greedy_local(toks.data(), cmd.T, cmd.start_pos, cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardLogits) {
            execute_forward_logits_local(toks.data(), cmd.T, cmd.start_pos, nullptr, cmd.slot_id);
        }
    }
}

void GlmLoopModel::shutdown_tp_workers() {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::Shutdown;
        bcast_tp_cmd(cmd);
    }
}

}
