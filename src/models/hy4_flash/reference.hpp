#pragma once
#include "ct_int4_format.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace ink {
namespace hy4_flash_ref {

/**
 * Exact NumPy `SeedSequence` + `PCG64` implementation matching
 * `np.random.default_rng(seed).integers(0, bound, size=n, dtype=np.int64)`.
 */
class NumpyPcg64 {
public:
    /** Constructs a PCG64 generator seeded identically to `np.random.default_rng(seed)`. */
    explicit NumpyPcg64(uint64_t seed) {
        std::vector<uint32_t> entropy;
        if (seed == 0u) {
            entropy.push_back(0u);
        } else {
            uint64_t s = seed;
            while (s > 0u) {
                entropy.push_back(static_cast<uint32_t>(s & 0xFFFFFFFFu));
                s >>= 32u;
            }
        }
        uint32_t pool[4];
        seed_sequence_pool(entropy, pool);
        uint32_t words[8];
        generate_state(pool, words, 8);
        const __uint128_t u0 = (static_cast<__uint128_t>(words[1]) << 32u) | static_cast<__uint128_t>(words[0]);
        const __uint128_t u1 = (static_cast<__uint128_t>(words[3]) << 32u) | static_cast<__uint128_t>(words[2]);
        const __uint128_t u2 = (static_cast<__uint128_t>(words[5]) << 32u) | static_cast<__uint128_t>(words[4]);
        const __uint128_t u3 = (static_cast<__uint128_t>(words[7]) << 32u) | static_cast<__uint128_t>(words[6]);
        const __uint128_t init_state = (u0 << 64u) | u1;
        const __uint128_t init_inc = (u2 << 64u) | u3;
        state_ = 0u;
        inc_ = (init_inc << 1u) | static_cast<__uint128_t>(1u);
        step();
        state_ += init_state;
        step();
    }

    /** Generates the next 64-bit unsigned integer using PCG-XSL-RR-128/64. */
    uint64_t next_u64() {
        step();
        const uint64_t hi = static_cast<uint64_t>(state_ >> 64u);
        const uint64_t lo = static_cast<uint64_t>(state_);
        const uint64_t x = hi ^ lo;
        const unsigned rot = static_cast<unsigned>(state_ >> 122u);
        return rot == 0u ? x : ((x >> rot) | (x << (64u - rot)));
    }

    /** Draws a uniform integer in `[0, bound)` matching NumPy's Lemire `random_bounded_uint64`. */
    int64_t next_bounded_i64(int64_t bound) {
        if (bound <= 1) return 0;
        const uint64_t ub = static_cast<uint64_t>(bound);
        __uint128_t m = static_cast<__uint128_t>(next_u64()) * static_cast<__uint128_t>(ub);
        uint64_t lo = static_cast<uint64_t>(m);
        if (lo < ub) {
            const uint64_t thresh = (0ULL - ub) % ub;
            while (lo < thresh) {
                m = static_cast<__uint128_t>(next_u64()) * static_cast<__uint128_t>(ub);
                lo = static_cast<uint64_t>(m);
            }
        }
        return static_cast<int64_t>(m >> 64u);
    }

private:
    static constexpr __uint128_t kMul =
        (static_cast<__uint128_t>(2549297995355413924ULL) << 64u) |
        static_cast<__uint128_t>(4865540595714422341ULL);
    __uint128_t state_ = 0u;
    __uint128_t inc_ = 1u;

    void step() { state_ = state_ * kMul + inc_; }

    static uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
        value ^= hash_const;
        hash_const *= 0x931E8875u;
        value *= hash_const;
        value ^= value >> 16u;
        return value;
    }

    static uint32_t mix(uint32_t x, uint32_t y) {
        uint32_t r = 0xCA01F9DDu * x - 0x4973F715u * y;
        r ^= r >> 16u;
        return r;
    }

    static void seed_sequence_pool(const std::vector<uint32_t>& entropy, uint32_t pool[4]) {
        uint32_t hash_const = 0x43B0D7E5u;
        for (size_t i = 0; i < 4; ++i) {
            pool[i] = hashmix(i < entropy.size() ? entropy[i] : 0u, hash_const);
        }
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                if (i != j) pool[j] = mix(pool[j], hashmix(pool[i], hash_const));
            }
        }
        for (size_t i = 4; i < entropy.size(); ++i) {
            for (size_t j = 0; j < 4; ++j) {
                pool[j] = mix(pool[j], hashmix(entropy[i], hash_const));
            }
        }
    }

    static void generate_state(const uint32_t pool[4], uint32_t* out, size_t n) {
        uint32_t hash_const = 0x8B51F9DDu;
        for (size_t i = 0; i < n; ++i) {
            uint32_t val = pool[i % 4u];
            val ^= hash_const;
            hash_const *= 0x58F38DEDu;
            val *= hash_const;
            val ^= val >> 16u;
            out[i] = val;
        }
    }
};

/** Computes per-layer Engram hash multipliers matching `FlashEngramLayout::load_lookup`. */
inline std::vector<int64_t> compute_engram_multipliers(
    int seed,
    int layer_id_one_based,
    int max_ngram_size,
    int64_t compressed_vocab_size) {
    const int64_t max_i64 = std::numeric_limits<int64_t>::max();
    const int64_t bound = std::max<int64_t>(1, (max_i64 / compressed_vocab_size) / 2);
    const uint64_t rng_seed = static_cast<uint64_t>(static_cast<int64_t>(seed) + 10007LL * layer_id_one_based);
    NumpyPcg64 rng(rng_seed);
    std::vector<int64_t> out(static_cast<size_t>(max_ngram_size), 1);
    for (int i = 0; i < max_ngram_size; ++i) {
        out[static_cast<size_t>(i)] = rng.next_bounded_i64(bound) * 2 + 1;
    }
    return out;
}

/**
 * Computes Engram global hash buckets for a single sequence `input_ids[0..T-1]` on one Engram layer.
 * Output has shape `[T, (max_ngram_size - 1) * n_heads]` with `-1` for skipped tokens.
 */
inline void compute_engram_hashes_seq(
    const int32_t* input_ids,
    int T,
    const int32_t* token_map,
    int vocab_size,
    int32_t pad_mapped_id,
    int32_t pad_token_id,
    const int64_t* multipliers,
    const int64_t* primes,
    const int64_t* offsets,
    int max_ngram_size,
    int n_heads,
    int32_t* out_buckets) {
    const int cols = (max_ngram_size - 1) * n_heads;
    for (int t = 0; t < T; ++t) {
        const int32_t own = input_ids[t];
        const bool skip = (own < 0 || own >= vocab_size || own == pad_token_id);
        bool blocked = false;
        int64_t rolling = 0;
        for (int shift = 0; shift < max_ngram_size; ++shift) {
            const int hist = t - shift;
            int64_t source = pad_mapped_id;
            if (hist < 0) {
                blocked = true;
            } else {
                const int32_t src_id = input_ids[hist];
                if (src_id < 0 || src_id >= vocab_size) {
                    blocked = true;
                } else {
                    source = static_cast<int64_t>(token_map[src_id]);
                }
            }
            const int64_t term = (blocked ? static_cast<int64_t>(pad_mapped_id) : source) * multipliers[shift];
            rolling ^= term;
            if (shift > 0) {
                for (int h = 0; h < n_heads; ++h) {
                    const int col = (shift - 1) * n_heads + h;
                    if (skip) {
                        out_buckets[static_cast<size_t>(t) * cols + col] = -1;
                    } else {
                        const int64_t p = primes[col];
                        int64_t b = rolling % p;
                        if (b < 0) b += p;
                        b += offsets[col];
                        out_buckets[static_cast<size_t>(t) * cols + col] = static_cast<int32_t>(b);
                    }
                }
            }
        }
    }
}

/**
 * Computes balanced TP head partition `[head_start, head_end)` for Engram hash heads,
 * matching `vllm.models.hy_v4_flash.common.engram.head_range`.
 */
inline std::pair<int, int> engram_head_range(const std::vector<int64_t>& sizes, int tp, int rank) {
    const int n = static_cast<int>(sizes.size());
    std::vector<int64_t> prefix(static_cast<size_t>(n + 1), 0);
    for (int i = 0; i < n; ++i) prefix[static_cast<size_t>(i + 1)] = prefix[static_cast<size_t>(i)] + sizes[static_cast<size_t>(i)];
    std::vector<int> boundaries;
    boundaries.push_back(0);
    for (int r = 1; r < tp; ++r) {
        const double target = static_cast<double>(prefix[static_cast<size_t>(n)]) * static_cast<double>(r) / static_cast<double>(tp);
        int best = boundaries.back() + 1;
        double best_diff = std::abs(static_cast<double>(prefix[static_cast<size_t>(best)]) - target);
        for (int i = best + 1; i <= n - (tp - r); ++i) {
            const double diff = std::abs(static_cast<double>(prefix[static_cast<size_t>(i)]) - target);
            if (diff < best_diff) {
                best_diff = diff;
                best = i;
            }
        }
        boundaries.push_back(best);
    }
    boundaries.push_back(n);
    return {boundaries[static_cast<size_t>(rank)], boundaries[static_cast<size_t>(rank + 1)]};
}

/**
 * Reference FP32 iHC pre-layer (`HYV4HCPreLayer`):
 * reduces `x[T, hc, H]` into `y[T, H]` and emits `post_gates[T, hc]`.
 */
inline void ihc_pre(
    const float* x,
    const float* hc_fn,
    const float* hc_scale,
    const float* hc_base,
    float* out_y,
    float* out_post,
    int T,
    int hc,
    int H,
    float magnitude = 2.0f,
    float hc_eps = 1e-6f,
    float norm_eps = 1e-5f) {
    const int flat_dim = hc * H;
    const int mix_dim = 2 * hc;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * flat_dim;
        double sq = 0.0;
        for (int i = 0; i < flat_dim; ++i) sq += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(flat_dim) + static_cast<double>(norm_eps)));

        std::vector<float> pre(static_cast<size_t>(hc), 0.0f);
        for (int m = 0; m < mix_dim; ++m) {
            const float* w = hc_fn + static_cast<size_t>(m) * flat_dim;
            double dot = 0.0;
            for (int i = 0; i < flat_dim; ++i) dot += static_cast<double>(xt[i]) * static_cast<double>(w[i]);
            const float mix_val = static_cast<float>(dot) * inv_rms;
            if (m < hc) {
                const float logit = mix_val * hc_scale[0] + hc_base[m];
                pre[static_cast<size_t>(m)] = 1.0f / (1.0f + std::exp(-logit)) + hc_eps;
            } else {
                const int c = m - hc;
                const float logit = mix_val * hc_scale[1] + hc_base[m];
                out_post[static_cast<size_t>(t) * hc + c] = magnitude / (1.0f + std::exp(-logit)) + hc_eps;
            }
        }
        float* yt = out_y + static_cast<size_t>(t) * H;
        for (int d = 0; d < H; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                acc += static_cast<double>(pre[static_cast<size_t>(c)]) * static_cast<double>(xt[static_cast<size_t>(c) * H + d]);
            }
            yt[d] = static_cast<float>(acc);
        }
    }
}

/**
 * Reference FP32 iHC post-layer (`HYV4HCPostLayer`):
 * `residual[t, c, d] += post[t, c] * sub_out[t, d]`.
 */
inline void ihc_post(
    const float* sub_out,
    const float* post,
    float* residual,
    int T,
    int hc,
    int H) {
    for (int t = 0; t < T; ++t) {
        const float* st = sub_out + static_cast<size_t>(t) * H;
        for (int c = 0; c < hc; ++c) {
            const float p = post[static_cast<size_t>(t) * hc + c];
            float* rc = residual + (static_cast<size_t>(t) * hc + c) * H;
            for (int d = 0; d < H; ++d) {
                rc[d] += p * st[d];
            }
        }
    }
}

/**
 * Reference FP32 iHC head layer (`HYV4HCHeadLayer`):
 * merges `x[T, hc, H]` into `y[T, H]`.
 */
inline void ihc_head(
    const float* x,
    const float* hc_head_fn,
    float hc_head_scale,
    const float* hc_head_base,
    float* out_y,
    int T,
    int hc,
    int H,
    float hc_eps = 1e-6f,
    float norm_eps = 1e-5f) {
    const int flat_dim = hc * H;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * flat_dim;
        double sq = 0.0;
        for (int i = 0; i < flat_dim; ++i) sq += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(flat_dim) + static_cast<double>(norm_eps)));

        std::vector<float> pre(static_cast<size_t>(hc), 0.0f);
        for (int c = 0; c < hc; ++c) {
            const float* w = hc_head_fn + static_cast<size_t>(c) * flat_dim;
            double dot = 0.0;
            for (int i = 0; i < flat_dim; ++i) dot += static_cast<double>(xt[i]) * static_cast<double>(w[i]);
            const float logit = static_cast<float>(dot) * inv_rms * hc_head_scale + hc_head_base[c];
            pre[static_cast<size_t>(c)] = 1.0f / (1.0f + std::exp(-logit)) + hc_eps;
        }
        float* yt = out_y + static_cast<size_t>(t) * H;
        for (int d = 0; d < H; ++d) {
            double acc = 0.0;
            for (int c = 0; c < hc; ++c) {
                acc += static_cast<double>(pre[static_cast<size_t>(c)]) * static_cast<double>(xt[static_cast<size_t>(c) * H + d]);
            }
            yt[d] = static_cast<float>(acc);
        }
    }
}

/**
 * Reference FP32 gated key pooling for IndexPool (`_pool_lanes` + `key_norm`):
 * pools `R` members `[R, 2*D]` (`values` in `[0..D)`, `gates` in `[D..2*D)`)
 * using intra-group APE `[R, D]` and RMSNorm `norm_w[D]`.
 */
inline void indexpool_gated_pool(
    const float* val_gate,
    const float* ape,
    const float* norm_w,
    float* out_key,
    int R,
    int D,
    float eps = 1e-5f) {
    std::vector<float> pooled(static_cast<size_t>(D), 0.0f);
    for (int d = 0; d < D; ++d) {
        float peak = -std::numeric_limits<float>::infinity();
        for (int r = 0; r < R; ++r) {
            const float g = val_gate[static_cast<size_t>(r) * (2 * D) + D + d] + ape[static_cast<size_t>(r) * D + d];
            if (g > peak) peak = g;
        }
        double total = 0.0;
        for (int r = 0; r < R; ++r) {
            const float g = val_gate[static_cast<size_t>(r) * (2 * D) + D + d] + ape[static_cast<size_t>(r) * D + d];
            total += std::exp(static_cast<double>(g - peak));
        }
        double acc = 0.0;
        for (int r = 0; r < R; ++r) {
            const float g = val_gate[static_cast<size_t>(r) * (2 * D) + D + d] + ape[static_cast<size_t>(r) * D + d];
            const double w = std::exp(static_cast<double>(g - peak)) / total;
            acc += w * static_cast<double>(val_gate[static_cast<size_t>(r) * (2 * D) + d]);
        }
        pooled[static_cast<size_t>(d)] = static_cast<float>(acc);
    }
    double sq = 0.0;
    for (int d = 0; d < D; ++d) sq += static_cast<double>(pooled[static_cast<size_t>(d)]) * static_cast<double>(pooled[static_cast<size_t>(d)]);
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(eps)));
    for (int d = 0; d < D; ++d) {
        out_key[d] = pooled[static_cast<size_t>(d)] * inv_rms * norm_w[d];
    }
}

/**
 * Reference FP32 LatentMoE routing (sigmoid + bias selection + top-k normalization + scaling).
 */
inline void latent_moe_route(
    const float* router_logits,
    const float* e_score_bias,
    int32_t* out_ids,
    float* out_weights,
    int T,
    int E,
    int K,
    float routed_scaling_factor,
    bool norm_topk_prob = true) {
    for (int t = 0; t < T; ++t) {
        const float* lg = router_logits + static_cast<size_t>(t) * E;
        std::vector<float> scores(static_cast<size_t>(E));
        std::vector<int> idx(static_cast<size_t>(E));
        for (int e = 0; e < E; ++e) {
            scores[static_cast<size_t>(e)] = 1.0f / (1.0f + std::exp(-lg[e]));
            idx[static_cast<size_t>(e)] = e;
        }
        auto sel_score = [&](int e) -> float {
            return scores[static_cast<size_t>(e)] + (e_score_bias ? e_score_bias[e] : 0.0f);
        };
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            const float sa = sel_score(a);
            const float sb = sel_score(b);
            return sa != sb ? sa > sb : a < b;
        });
        double sum_w = 0.0;
        for (int k = 0; k < K; ++k) {
            const int e = idx[static_cast<size_t>(k)];
            out_ids[static_cast<size_t>(t) * K + k] = e;
            const float w = scores[static_cast<size_t>(e)];
            out_weights[static_cast<size_t>(t) * K + k] = w;
            sum_w += static_cast<double>(w);
        }
        const float denom = (norm_topk_prob && sum_w > 1e-20) ? static_cast<float>(sum_w) : 1.0f;
        for (int k = 0; k < K; ++k) {
            out_weights[static_cast<size_t>(t) * K + k] =
                (out_weights[static_cast<size_t>(t) * K + k] / denom) * routed_scaling_factor;
        }
    }
}

/** Reference clamped SwiGLU used by Hy4.1-flash routed experts (`swiglu_limit = 10.0`). */
inline float clamped_swiglu(float gate, float up, float limit) {
    if (limit > 0.0f) {
        if (gate > limit) gate = limit;
        if (up > limit) up = limit;
        if (up < -limit) up = -limit;
    }
    const float silu_g = gate / (1.0f + std::exp(-gate));
    return silu_g * up;
}

/** Decodes an IEEE-like FP8 E4M3FN byte to FP32 (matching CUDA `__nv_fp8_e4m3`). */
inline float fp8_e4m3fn_to_f32(uint8_t b) {
    const uint32_t sign = (b >> 7u) & 1u;
    const uint32_t exp = (b >> 3u) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return std::numeric_limits<float>::quiet_NaN();
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

/** Dequantizes a `compressed-tensors` `float-quantized` FP8 `128x128` block-scaled matrix `[N, K]`. */
inline void dequant_fp8_block128(
    const uint8_t* w_fp8,
    const float* scales,
    float* out_f32,
    int N,
    int K,
    int block_r = 128,
    int block_c = 128) {
    const int scale_cols = (K + block_c - 1) / block_c;
    for (int r = 0; r < N; ++r) {
        const int sr = r / block_r;
        for (int c = 0; c < K; ++c) {
            const int sc = c / block_c;
            const float s = scales[static_cast<size_t>(sr) * scale_cols + sc];
            out_f32[static_cast<size_t>(r) * K + c] = fp8_e4m3fn_to_f32(w_fp8[static_cast<size_t>(r) * K + c]) * s;
        }
    }
}

/**
 * Dequantizes a `compressed-tensors` `pack-quantized` symmetric INT4 group-128 matrix `[N, K]`
 * where `packed` has shape `[N, K / 8]` (`int32`, 8 unsigned nibbles with zero-point 8)
 * and `scales` has shape `[N, K / group_size]`.
 */
inline void dequant_ct_int4_group(
    const uint32_t* packed,
    const float* scales,
    float* out_f32,
    int N,
    int K,
    int group_size = 128) {
    ink::ct_int4::dequant_matrix_f32(packed, scales, out_f32, N, K, group_size);
}

}
}
