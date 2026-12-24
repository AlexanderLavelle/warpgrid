#pragma once
#include "models/hy4_flash/dfly_config.hpp"
#include "models/hy4_flash/reference.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace ink {
namespace hy4_flash_dfly_ref {

/** Exact FP32 RMSNorm helper for DFly2.1 reference operations. */
inline void rmsnorm_f32(const float* x, const float* w, float* y, int D, float eps) {
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
    for (int i = 0; i < D; ++i) {
        const double wi = (w != nullptr) ? static_cast<double>(w[i]) : 1.0;
        y[i] = static_cast<float>(static_cast<double>(x[i]) * inv * wi);
    }
}

/** Builds the DFly2.1 query token block `[bonus_token, mask, ...]` and positions `[anchor, ...]`. */
inline void build_query_block(
    int32_t bonus_token,
    int anchor_pos,
    int k,
    const Hy4FlashDFlyConfig& dcfg,
    std::vector<int32_t>& input_ids,
    std::vector<int>& positions) {
    const int q_width = dcfg.query_width(k);
    input_ids.assign(static_cast<size_t>(q_width), static_cast<int32_t>(dcfg.mask_token_id));
    positions.resize(static_cast<size_t>(q_width));
    if (q_width > 0) input_ids[0] = bonus_token;
    for (int i = 0; i < q_width; ++i) {
        positions[static_cast<size_t>(i)] = anchor_pos + i;
    }
}

/** Builds per-query-slot sparse attention indices: target top-k history, local window, and causal block. */
inline void build_reuse_sparse_indices(
    const int32_t* target_topk,
    int target_topk_len,
    int anchor_pos,
    int local_window,
    int query_width,
    int query_offset,
    std::vector<int32_t>& out_indices) {
    const int out_w = target_topk_len + local_window + query_width;
    out_indices.assign(static_cast<size_t>(out_w), -1);
    const int window_start = anchor_pos - local_window;
    for (int i = 0; i < target_topk_len; ++i) {
        const int32_t h = (target_topk != nullptr) ? target_topk[i] : -1;
        out_indices[static_cast<size_t>(i)] = (h >= 0 && h < window_start) ? h : -1;
    }
    for (int i = 0; i < local_window; ++i) {
        const int pos = window_start + i;
        out_indices[static_cast<size_t>(target_topk_len + i)] = (pos >= 0) ? pos : -1;
    }
    for (int i = 0; i < query_width; ++i) {
        out_indices[static_cast<size_t>(target_topk_len + local_window + i)] =
            (i <= query_offset) ? (anchor_pos + i) : -1;
    }
}

/** Exact FP32 reference for `HYV4DFlyFusion::forward` (`slot0` and `fuse012` modes). */
inline void mtp_fusion(
    float* blocks,
    const float* target_hidden,
    const float* enorm_w,
    const float* hnorm_w,
    const float* eh_proj_w,
    const float* gate,
    const float* gate1,
    const float* gate2,
    int Q,
    int D,
    float eps,
    bool fuse012) {
    if (Q <= 0 || D <= 0) return;
    std::vector<float> combined(static_cast<size_t>(2 * D), 0.0f);
    rmsnorm_f32(blocks, enorm_w, combined.data(), D, eps);
    rmsnorm_f32(target_hidden, hnorm_w, combined.data() + D, D, eps);

    std::vector<float> fused(static_cast<size_t>(D), 0.0f);
    for (int r = 0; r < D; ++r) {
        double acc = 0.0;
        const float* w_row = eh_proj_w + static_cast<size_t>(r) * (2 * D);
        for (int c = 0; c < 2 * D; ++c) {
            acc += static_cast<double>(w_row[c]) * static_cast<double>(combined[static_cast<size_t>(c)]);
        }
        fused[static_cast<size_t>(r)] = static_cast<float>(acc);
    }

    for (int d = 0; d < D; ++d) {
        blocks[d] += gate[d] * fused[static_cast<size_t>(d)];
    }
    if (fuse012 && gate1 != nullptr && Q > 1) {
        for (int d = 0; d < D; ++d) {
            blocks[D + d] += gate1[d] * fused[static_cast<size_t>(d)];
        }
    }
    if (fuse012 && gate2 != nullptr && Q > 2) {
        for (int d = 0; d < D; ++d) {
            blocks[2 * D + d] += gate2[d] * fused[static_cast<size_t>(d)];
        }
    }
}

/** Exact FP32 online-softmax MLA draft attention reusing target KV history without mutating it. */
inline void mla_draft_attention_reuse(
    const float* q_mla,
    const float* target_kv_cache,
    const float* draft_kv_block,
    const float* learnable_sink,
    const int32_t* reuse_indices,
    int reuse_k,
    float* attn_lat_out,
    int Q,
    int num_heads,
    int anchor_pos,
    int kv_rank,
    int rope_dim,
    float softmax_scale) {
    const int kv_stride = kv_rank + rope_dim;
    for (int q_idx = 0; q_idx < Q; ++q_idx) {
        const int cur_pos = anchor_pos + q_idx;
        const bool use_sparse = (reuse_indices != nullptr && reuse_k > 0);
        const int n_iter = use_sparse ? reuse_k : (cur_pos + 1);
        for (int h = 0; h < num_heads; ++h) {
            const float* q = q_mla + (static_cast<size_t>(q_idx) * num_heads + h) * kv_stride;
            float* out = attn_lat_out + (static_cast<size_t>(q_idx) * num_heads + h) * kv_rank;
            std::vector<double> acc(static_cast<size_t>(kv_rank), 0.0);
            double m = (learnable_sink != nullptr)
                           ? static_cast<double>(learnable_sink[h])
                           : -std::numeric_limits<double>::infinity();
            double l = (learnable_sink != nullptr) ? 1.0 : 0.0;

            for (int i = 0; i < n_iter; ++i) {
                const int j = use_sparse ? reuse_indices[static_cast<size_t>(q_idx) * reuse_k + i] : i;
                if (j < 0 || j > cur_pos) continue;
                const float* kv = (j < anchor_pos)
                                      ? (target_kv_cache + static_cast<size_t>(j) * kv_stride)
                                      : (draft_kv_block + static_cast<size_t>(j - anchor_pos) * kv_stride);
                double dot = 0.0;
                for (int d = 0; d < kv_stride; ++d) {
                    dot += static_cast<double>(q[d]) * static_cast<double>(kv[d]);
                }
                const double score = dot * static_cast<double>(softmax_scale);
                const double m_new = std::max(m, score);
                const double scale_old = std::isinf(m) ? 0.0 : std::exp(m - m_new);
                const double w_new = std::exp(score - m_new);
                l = l * scale_old + w_new;
                for (int d = 0; d < kv_rank; ++d) {
                    acc[static_cast<size_t>(d)] =
                        acc[static_cast<size_t>(d)] * scale_old + w_new * static_cast<double>(kv[d]);
                }
                m = m_new;
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            for (int d = 0; d < kv_rank; ++d) {
                out[d] = static_cast<float>(acc[static_cast<size_t>(d)] * inv_l);
            }
        }
    }
}

/** Exact FP32 reference for one step of `HYV4DFlyLogitCorrection::forward`. */
inline void logit_correction_step(
    float* logits,
    const float* slot_hidden,
    const float* prev_embed,
    const float* hidden_norm_w,
    const float* embed_norm_w,
    const float* gate_w,
    const float* up_w,
    const float* down_w,
    const float* out_w,
    float slot_scale,
    float* lc_low_out,
    int D,
    int inter,
    int rank,
    int V,
    float eps) {
    std::vector<float> combined(static_cast<size_t>(2 * D), 0.0f);
    rmsnorm_f32(slot_hidden, hidden_norm_w, combined.data(), D, eps);
    rmsnorm_f32(prev_embed, embed_norm_w, combined.data() + D, D, eps);

    std::vector<float> act(static_cast<size_t>(inter), 0.0f);
    for (int r = 0; r < inter; ++r) {
        double g = 0.0;
        double u = 0.0;
        const float* gw = gate_w + static_cast<size_t>(r) * (2 * D);
        const float* uw = up_w + static_cast<size_t>(r) * (2 * D);
        for (int c = 0; c < 2 * D; ++c) {
            const double x = static_cast<double>(combined[static_cast<size_t>(c)]);
            g += static_cast<double>(gw[c]) * x;
            u += static_cast<double>(uw[c]) * x;
        }
        const double silu_g = g / (1.0 + std::exp(-g));
        act[static_cast<size_t>(r)] = static_cast<float>(silu_g * u);
    }

    std::vector<float> low(static_cast<size_t>(rank), 0.0f);
    for (int r = 0; r < rank; ++r) {
        double acc = 0.0;
        const float* dw = down_w + static_cast<size_t>(r) * inter;
        for (int c = 0; c < inter; ++c) {
            acc += static_cast<double>(dw[c]) * static_cast<double>(act[static_cast<size_t>(c)]);
        }
        low[static_cast<size_t>(r)] = static_cast<float>(acc) * slot_scale;
        if (lc_low_out != nullptr) lc_low_out[r] = low[static_cast<size_t>(r)];
    }

    for (int v = 0; v < V; ++v) {
        double delta = 0.0;
        const float* ow = out_w + static_cast<size_t>(v) * rank;
        for (int r = 0; r < rank; ++r) {
            delta += static_cast<double>(ow[r]) * static_cast<double>(low[static_cast<size_t>(r)]);
        }
        logits[v] += static_cast<float>(delta);
    }
}

/** Exact FP32 reference for `HYV4DFlyConfidenceHead` returning `sigmoid(proj(x))`. */
inline float confidence_head_prob(
    const float* slot_hidden,
    const float* lc_low,
    const float* proj_w,
    float proj_bias,
    int D,
    int rank,
    bool with_lc) {
    double acc = static_cast<double>(proj_bias);
    for (int d = 0; d < D; ++d) {
        acc += static_cast<double>(proj_w[d]) * static_cast<double>(slot_hidden[d]);
    }
    if (with_lc && lc_low != nullptr) {
        for (int r = 0; r < rank; ++r) {
            acc += static_cast<double>(proj_w[D + r]) * static_cast<double>(lc_low[r]);
        }
    }
    return static_cast<float>(1.0 / (1.0 + std::exp(-acc)));
}

/** Greedy speculative verification with exact KV sequence-length and token-history rollback. */
inline int verify_greedy_and_rollback(
    const int32_t* draft_tokens,
    const int32_t* target_next_tokens,
    int K,
    int start_pos,
    int& seq_len,
    std::vector<int32_t>& token_history,
    int32_t& out_next_token) {
    int accepted = 0;
    for (int j = 0; j < K; ++j) {
        if (target_next_tokens[j] == draft_tokens[j]) {
            ++accepted;
        } else {
            break;
        }
    }
    out_next_token = target_next_tokens[accepted];
    const int committed_len = start_pos + accepted + 1;
    seq_len = committed_len;
    if (static_cast<int>(token_history.size()) > committed_len) {
        token_history.resize(static_cast<size_t>(committed_len));
    }
    return accepted;
}

/** Sampled speculative rejection verification with residual resampling and exact KV rollback. */
inline int verify_sampled_and_rollback(
    const int32_t* draft_tokens,
    const float* target_probs,
    const float* draft_probs,
    int K,
    int V,
    int start_pos,
    int& seq_len,
    std::vector<int32_t>& token_history,
    std::mt19937& rng,
    int32_t& out_next_token) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    int accepted = 0;
    for (int j = 0; j < K; ++j) {
        const int32_t tok = draft_tokens[j];
        const float* p_row = target_probs + static_cast<size_t>(j) * V;
        const float* q_row = draft_probs + static_cast<size_t>(j) * V;
        const double p = (tok >= 0 && tok < V) ? std::max(0.0, static_cast<double>(p_row[tok])) : 0.0;
        const double q = (tok >= 0 && tok < V) ? std::max(0.0, static_cast<double>(q_row[tok])) : 0.0;
        const double accept_prob = (q > 0.0) ? std::min(1.0, p / q) : (p > 0.0 ? 1.0 : 0.0);
        if (uni(rng) < accept_prob) {
            ++accepted;
        } else {
            std::vector<double> residual(static_cast<size_t>(V), 0.0);
            double sum = 0.0;
            for (int v = 0; v < V; ++v) {
                const double diff = std::max(0.0, static_cast<double>(p_row[v]) - static_cast<double>(q_row[v]));
                residual[static_cast<size_t>(v)] = diff;
                sum += diff;
            }
            if (sum > 0.0) {
                double r = uni(rng) * sum;
                int32_t chosen = V - 1;
                for (int v = 0; v < V; ++v) {
                    r -= residual[static_cast<size_t>(v)];
                    if (r <= 0.0) {
                        chosen = v;
                        break;
                    }
                }
                out_next_token = chosen;
            } else {
                double p_sum = 0.0;
                for (int v = 0; v < V; ++v) p_sum += std::max(0.0, static_cast<double>(p_row[v]));
                double r = uni(rng) * std::max(p_sum, 1e-12);
                int32_t chosen = V - 1;
                for (int v = 0; v < V; ++v) {
                    r -= std::max(0.0, static_cast<double>(p_row[v]));
                    if (r <= 0.0) {
                        chosen = v;
                        break;
                    }
                }
                out_next_token = chosen;
            }
            const int committed_len = start_pos + accepted + 1;
            seq_len = committed_len;
            if (static_cast<int>(token_history.size()) > committed_len) {
                token_history.resize(static_cast<size_t>(committed_len));
            }
            return accepted;
        }
    }
    const float* bonus_p = target_probs + static_cast<size_t>(K) * V;
    double p_sum = 0.0;
    for (int v = 0; v < V; ++v) p_sum += std::max(0.0, static_cast<double>(bonus_p[v]));
    double r = uni(rng) * std::max(p_sum, 1e-12);
    int32_t bonus = V - 1;
    for (int v = 0; v < V; ++v) {
        r -= std::max(0.0, static_cast<double>(bonus_p[v]));
        if (r <= 0.0) {
            bonus = v;
            break;
        }
    }
    out_next_token = bonus;
    const int committed_len = start_pos + accepted + 1;
    seq_len = committed_len;
    if (static_cast<int>(token_history.size()) > committed_len) {
        token_history.resize(static_cast<size_t>(committed_len));
    }
    return accepted;
}

}
}
