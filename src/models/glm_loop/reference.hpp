#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace ink {
namespace glm_loop_ref {

/**
 * Computes per-token damp gate `beta = sigmoid(gate(rms_norm(cycle_input)))`.
 * Matches `compute_glm_loop_damp_beta` using parameter-free RMSNorm.
 */
inline void compute_damp_beta(
    const float* cycle_input,
    const float* gate_weight,
    float gate_bias,
    float* out_beta,
    int T,
    int H,
    float eps = 1.1920929e-7f) {
    for (int t = 0; t < T; ++t) {
        const float* x = cycle_input + static_cast<size_t>(t) * H;
        double sum_sq = 0.0;
        for (int d = 0; d < H; ++d) {
            sum_sq += static_cast<double>(x[d]) * static_cast<double>(x[d]);
        }
        const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(H) + static_cast<double>(eps)));
        double dot = static_cast<double>(gate_bias);
        for (int d = 0; d < H; ++d) {
            dot += static_cast<double>(x[d] * inv_rms) * static_cast<double>(gate_weight[d]);
        }
        out_beta[t] = static_cast<float>(1.0 / (1.0 + std::exp(-dot)));
    }
}

/**
 * Blends loop cycle output back into the cycle input:
 * `out[t, d] = cycle_input[t, d] + beta[t] * (cycle_output[t, d] - cycle_input[t, d])`.
 */
inline void commit_cycle(
    const float* cycle_input,
    const float* cycle_output,
    const float* beta,
    float* out,
    int T,
    int H) {
    for (int t = 0; t < T; ++t) {
        const float b = beta[t];
        const size_t base = static_cast<size_t>(t) * H;
        for (int d = 0; d < H; ++d) {
            const float x0 = cycle_input[base + d];
            const float x1 = cycle_output[base + d];
            out[base + d] = x0 + b * (x1 - x0);
        }
    }
}

/** Applies interleaved RoPE in place to the first `rope_dim` elements of vector `x` at position `pos`. */
inline void apply_interleaved_rope_inplace(
    float* x,
    int rope_dim,
    int pos,
    float rope_theta) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double inv_freq = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(i) / static_cast<double>(rope_dim));
        const double angle = static_cast<double>(pos) * inv_freq;
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        const float x0 = x[2 * i];
        const float x1 = x[2 * i + 1];
        x[2 * i] = x0 * c - x1 * s;
        x[2 * i + 1] = x0 * s + x1 * c;
    }
}

/** Applies LayerNorm with affine weight and bias to a single row of length `dim`. */
inline void layernorm_row(
    const float* x,
    const float* w,
    const float* b,
    float* y,
    int dim,
    float eps) {
    double mean = 0.0;
    for (int d = 0; d < dim; ++d) mean += static_cast<double>(x[d]);
    mean /= static_cast<double>(dim);
    double var = 0.0;
    for (int d = 0; d < dim; ++d) {
        const double diff = static_cast<double>(x[d]) - mean;
        var += diff * diff;
    }
    var /= static_cast<double>(dim);
    const float inv_std = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
    for (int d = 0; d < dim; ++d) {
        y[d] = (x[d] - static_cast<float>(mean)) * inv_std * w[d] + b[d];
    }
}

/**
 * Reference GLM-5.4 DSA indexer scoring and causal Top-K selection.
 * Applies interleaved RoPE to Q and LayerNorm + interleaved RoPE to K, then computes
 * `score(t, s) = sum_h head_w[t, h] * ReLU(dot(q_rot[t, h], k_rot[s]))` for `s <= q_pos[t]`.
 */
inline void indexer_scores_and_topk(
    const float* q,
    const float* k,
    const float* head_w,
    const float* k_norm_w,
    const float* k_norm_b,
    const int32_t* q_pos,
    float* out_scores,
    int32_t* out_topk,
    int T,
    int seq_len,
    int n_heads,
    int head_dim,
    int rope_dim,
    int topk,
    float rope_theta,
    float norm_eps) {
    std::vector<float> k_rot(static_cast<size_t>(seq_len) * head_dim);
    for (int s = 0; s < seq_len; ++s) {
        float* dst = k_rot.data() + static_cast<size_t>(s) * head_dim;
        layernorm_row(
            k + static_cast<size_t>(s) * head_dim,
            k_norm_w,
            k_norm_b,
            dst,
            head_dim,
            norm_eps);
        apply_interleaved_rope_inplace(dst, rope_dim, s, rope_theta);
    }

    std::vector<float> q_rot(static_cast<size_t>(head_dim));
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(seq_len));

    for (int t = 0; t < T; ++t) {
        const int max_s = std::min(seq_len - 1, static_cast<int>(q_pos[t]));
        float* row_scores = out_scores + static_cast<size_t>(t) * seq_len;
        for (int s = 0; s < seq_len; ++s) {
            row_scores[s] = (s <= max_s) ? 0.0f : -std::numeric_limits<float>::infinity();
        }

        for (int h = 0; h < n_heads; ++h) {
            const float* q_src = q + (static_cast<size_t>(t) * n_heads + h) * head_dim;
            std::copy(q_src, q_src + head_dim, q_rot.begin());
            apply_interleaved_rope_inplace(q_rot.data(), rope_dim, q_pos[t], rope_theta);
            const float w = head_w[static_cast<size_t>(t) * n_heads + h];
            for (int s = 0; s <= max_s; ++s) {
                const float* kr = k_rot.data() + static_cast<size_t>(s) * head_dim;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q_rot[static_cast<size_t>(d)]) * static_cast<double>(kr[d]);
                }
                if (dot > 0.0) {
                    row_scores[s] += w * static_cast<float>(dot);
                }
            }
        }

        cand.clear();
        for (int s = 0; s <= max_s; ++s) {
            cand.emplace_back(row_scores[s], static_cast<int32_t>(s));
        }
        const int take = std::min(topk, static_cast<int>(cand.size()));
        std::partial_sort(
            cand.begin(),
            cand.begin() + take,
            cand.end(),
            [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

        int32_t* dst_idx = out_topk + static_cast<size_t>(t) * topk;
        for (int m = 0; m < take; ++m) {
            dst_idx[m] = cand[static_cast<size_t>(m)].second;
        }
        for (int m = take; m < topk; ++m) {
            dst_idx[m] = -1;
        }
    }
}

/**
 * Direct single-pass unified dual-bank MLA attention for later loop cycles.
 * Attends both the cycle-0 prefix Top-K bank and the current-cycle causal SWA bank
 * within a single softmax; tokens appearing in both banks are counted in both.
 */
inline void dual_bank_mla_attention_unified(
    const float* q,
    const float* prefix_kv,
    const int32_t* prefix_topk,
    const float* window_kv,
    const int32_t* query_pos,
    float* out,
    int T,
    int n_heads,
    int kv_lora_rank,
    int qk_rope_head_dim,
    int K_prefix,
    int swa_window,
    float softmax_scale) {
    const int qk_dim = kv_lora_rank + qk_rope_head_dim;
    std::vector<float> logits;
    std::vector<const float*> val_ptrs;
    logits.reserve(static_cast<size_t>(K_prefix + swa_window));
    val_ptrs.reserve(static_cast<size_t>(K_prefix + swa_window));

    for (int t = 0; t < T; ++t) {
        const int pos = query_pos[t];
        const int win_start = std::max(0, pos - swa_window + 1);
        const int32_t* topk_row = prefix_topk + static_cast<size_t>(t) * K_prefix;

        for (int h = 0; h < n_heads; ++h) {
            const float* qh = q + (static_cast<size_t>(t) * n_heads + h) * qk_dim;
            logits.clear();
            val_ptrs.clear();

            for (int m = 0; m < K_prefix; ++m) {
                const int idx = topk_row[m];
                if (idx < 0 || idx > pos) continue;
                const float* kv = prefix_kv + static_cast<size_t>(idx) * qk_dim;
                double dot = 0.0;
                for (int d = 0; d < qk_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kv[d]);
                }
                logits.push_back(static_cast<float>(dot * static_cast<double>(softmax_scale)));
                val_ptrs.push_back(kv);
            }

            for (int idx = win_start; idx <= pos; ++idx) {
                const float* kv = window_kv + static_cast<size_t>(idx) * qk_dim;
                double dot = 0.0;
                for (int d = 0; d < qk_dim; ++d) {
                    dot += static_cast<double>(qh[d]) * static_cast<double>(kv[d]);
                }
                logits.push_back(static_cast<float>(dot * static_cast<double>(softmax_scale)));
                val_ptrs.push_back(kv);
            }

            float* dst = out + (static_cast<size_t>(t) * n_heads + h) * kv_lora_rank;
            std::fill(dst, dst + kv_lora_rank, 0.0f);
            if (logits.empty()) continue;

            float max_l = logits[0];
            for (float v : logits) max_l = std::max(max_l, v);
            double denom = 0.0;
            for (size_t i = 0; i < logits.size(); ++i) {
                const double w = std::exp(static_cast<double>(logits[i] - max_l));
                denom += w;
                const float* vp = val_ptrs[i];
                for (int d = 0; d < kv_lora_rank; ++d) {
                    dst[d] += static_cast<float>(w) * vp[d];
                }
            }
            const float inv_denom = static_cast<float>(1.0 / denom);
            for (int d = 0; d < kv_lora_rank; ++d) {
                dst[d] *= inv_denom;
            }
        }
    }
}

/** Merges two attention bank outputs `(out_a, lse_a)` and `(out_b, lse_b)` into one unified softmax output. */
inline void lse_merge_banks(
    const float* out_a,
    float lse_a,
    const float* out_b,
    float lse_b,
    float* out_merged,
    float* out_lse,
    int dim) {
    const bool a_valid = std::isfinite(lse_a);
    const bool b_valid = std::isfinite(lse_b);
    if (!a_valid && !b_valid) {
        std::fill(out_merged, out_merged + dim, 0.0f);
        if (out_lse != nullptr) *out_lse = -std::numeric_limits<float>::infinity();
        return;
    }
    if (!a_valid) {
        std::copy(out_b, out_b + dim, out_merged);
        if (out_lse != nullptr) *out_lse = lse_b;
        return;
    }
    if (!b_valid) {
        std::copy(out_a, out_a + dim, out_merged);
        if (out_lse != nullptr) *out_lse = lse_a;
        return;
    }
    const float m = std::max(lse_a, lse_b);
    const double ea = std::exp(static_cast<double>(lse_a - m));
    const double eb = std::exp(static_cast<double>(lse_b - m));
    const double denom = ea + eb;
    const float wa = static_cast<float>(ea / denom);
    const float wb = static_cast<float>(eb / denom);
    for (int d = 0; d < dim; ++d) {
        out_merged[d] = wa * out_a[d] + wb * out_b[d];
    }
    if (out_lse != nullptr) {
        *out_lse = m + static_cast<float>(std::log(denom));
    }
}

/**
 * Two-bank LSE-merged dual-bank MLA attention matching the GPU bank execution path.
 * Computes prefix-bank `(out_p, lse_p)` and window-bank `(out_w, lse_w)` independently,
 * then merges them via `lse_merge_banks`.
 */
inline void dual_bank_mla_attention_lse_merged(
    const float* q,
    const float* prefix_kv,
    const int32_t* prefix_topk,
    const float* window_kv,
    const int32_t* query_pos,
    float* out,
    int T,
    int n_heads,
    int kv_lora_rank,
    int qk_rope_head_dim,
    int K_prefix,
    int swa_window,
    float softmax_scale) {
    const int qk_dim = kv_lora_rank + qk_rope_head_dim;
    std::vector<float> out_p(static_cast<size_t>(kv_lora_rank));
    std::vector<float> out_w(static_cast<size_t>(kv_lora_rank));

    auto run_bank = [&](const float* qh, const float* kv_base, const std::vector<int>& idxs,
                        float* bank_out, float& bank_lse) {
        std::fill(bank_out, bank_out + kv_lora_rank, 0.0f);
        if (idxs.empty()) {
            bank_lse = -std::numeric_limits<float>::infinity();
            return;
        }
        float m = -std::numeric_limits<float>::infinity();
        double l = 0.0;
        for (int idx : idxs) {
            const float* kv = kv_base + static_cast<size_t>(idx) * qk_dim;
            double dot = 0.0;
            for (int d = 0; d < qk_dim; ++d) {
                dot += static_cast<double>(qh[d]) * static_cast<double>(kv[d]);
            }
            const float s = static_cast<float>(dot * static_cast<double>(softmax_scale));
            if (s > m) {
                const float rescale = std::isfinite(m) ? std::exp(m - s) : 0.0f;
                for (int d = 0; d < kv_lora_rank; ++d) {
                    bank_out[d] = bank_out[d] * rescale + kv[d];
                }
                l = l * static_cast<double>(rescale) + 1.0;
                m = s;
            } else {
                const float w = std::exp(s - m);
                for (int d = 0; d < kv_lora_rank; ++d) {
                    bank_out[d] += w * kv[d];
                }
                l += static_cast<double>(w);
            }
        }
        const float inv_l = static_cast<float>(1.0 / l);
        for (int d = 0; d < kv_lora_rank; ++d) {
            bank_out[d] *= inv_l;
        }
        bank_lse = m + static_cast<float>(std::log(l));
    };

    std::vector<int> p_idxs;
    std::vector<int> w_idxs;
    p_idxs.reserve(static_cast<size_t>(K_prefix));
    w_idxs.reserve(static_cast<size_t>(swa_window));

    for (int t = 0; t < T; ++t) {
        const int pos = query_pos[t];
        const int win_start = std::max(0, pos - swa_window + 1);
        const int32_t* topk_row = prefix_topk + static_cast<size_t>(t) * K_prefix;

        p_idxs.clear();
        for (int m = 0; m < K_prefix; ++m) {
            const int idx = topk_row[m];
            if (idx >= 0 && idx <= pos) p_idxs.push_back(idx);
        }
        w_idxs.clear();
        for (int idx = win_start; idx <= pos; ++idx) {
            w_idxs.push_back(idx);
        }

        for (int h = 0; h < n_heads; ++h) {
            const float* qh = q + (static_cast<size_t>(t) * n_heads + h) * qk_dim;
            float lse_p = -std::numeric_limits<float>::infinity();
            float lse_w = -std::numeric_limits<float>::infinity();
            run_bank(qh, prefix_kv, p_idxs, out_p.data(), lse_p);
            run_bank(qh, window_kv, w_idxs, out_w.data(), lse_w);
            float* dst = out + (static_cast<size_t>(t) * n_heads + h) * kv_lora_rank;
            lse_merge_banks(out_p.data(), lse_p, out_w.data(), lse_w, dst, nullptr, kv_lora_rank);
        }
    }
}

/**
 * Reference GLM-5.4 MoE router (`sigmoid` + `noaux_tc` correction bias).
 * Selects top-k experts using `sigmoid(logits) + bias`, gathers unbiased `sigmoid(logits)`
 * weights, optionally normalizes them, and multiplies by `routed_scaling_factor`.
 */
inline void moe_route_noaux_tc(
    const float* logits,
    const float* e_score_correction_bias,
    int32_t* out_ids,
    float* out_weights,
    int T,
    int num_experts,
    int top_k,
    int n_group,
    int topk_group,
    bool norm_topk_prob,
    float routed_scaling_factor) {
    const int eff_groups = std::max(1, n_group);
    const int eff_topk_groups = std::min(eff_groups, std::max(1, topk_group));
    const int experts_per_group = num_experts / eff_groups;

    std::vector<float> scores(static_cast<size_t>(num_experts));
    std::vector<float> choice(static_cast<size_t>(num_experts));
    std::vector<uint8_t> group_mask(static_cast<size_t>(eff_groups));
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(num_experts));

    for (int t = 0; t < T; ++t) {
        const float* row = logits + static_cast<size_t>(t) * num_experts;
        for (int e = 0; e < num_experts; ++e) {
            const float s = 1.0f / (1.0f + std::exp(-row[e]));
            scores[static_cast<size_t>(e)] = s;
            const float b = (e_score_correction_bias != nullptr) ? e_score_correction_bias[e] : 0.0f;
            choice[static_cast<size_t>(e)] = s + b;
        }

        std::fill(group_mask.begin(), group_mask.end(), static_cast<uint8_t>(1u));
        if (eff_groups > 1 && eff_topk_groups < eff_groups) {
            std::vector<std::pair<float, int>> gscores;
            gscores.reserve(static_cast<size_t>(eff_groups));
            for (int g = 0; g < eff_groups; ++g) {
                float top1 = -std::numeric_limits<float>::infinity();
                float top2 = -std::numeric_limits<float>::infinity();
                const int base = g * experts_per_group;
                for (int i = 0; i < experts_per_group; ++i) {
                    const float v = choice[static_cast<size_t>(base + i)];
                    if (v > top1) {
                        top2 = top1;
                        top1 = v;
                    } else if (v > top2) {
                        top2 = v;
                    }
                }
                gscores.emplace_back(top1 + (experts_per_group > 1 ? top2 : 0.0f), g);
            }
            std::partial_sort(
                gscores.begin(),
                gscores.begin() + eff_topk_groups,
                gscores.end(),
                [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                });
            std::fill(group_mask.begin(), group_mask.end(), static_cast<uint8_t>(0u));
            for (int i = 0; i < eff_topk_groups; ++i) {
                group_mask[static_cast<size_t>(gscores[static_cast<size_t>(i)].second)] = 1u;
            }
        }

        cand.clear();
        for (int e = 0; e < num_experts; ++e) {
            const int g = e / experts_per_group;
            if (group_mask[static_cast<size_t>(g)] == 0u) continue;
            cand.emplace_back(choice[static_cast<size_t>(e)], static_cast<int32_t>(e));
        }
        const int take = std::min(top_k, static_cast<int>(cand.size()));
        std::partial_sort(
            cand.begin(),
            cand.begin() + take,
            cand.end(),
            [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

        int32_t* dst_ids = out_ids + static_cast<size_t>(t) * top_k;
        float* dst_w = out_weights + static_cast<size_t>(t) * top_k;
        double sum_w = 0.0;
        for (int k = 0; k < take; ++k) {
            dst_ids[k] = cand[static_cast<size_t>(k)].second;
            dst_w[k] = scores[static_cast<size_t>(dst_ids[k])];
            sum_w += static_cast<double>(dst_w[k]);
        }
        for (int k = take; k < top_k; ++k) {
            dst_ids[k] = 0;
            dst_w[k] = 0.0f;
        }
        if (norm_topk_prob) {
            const float inv = static_cast<float>(1.0 / (sum_w + 1e-20));
            for (int k = 0; k < take; ++k) {
                dst_w[k] *= inv;
            }
        }
        for (int k = 0; k < take; ++k) {
            dst_w[k] *= routed_scaling_factor;
        }
    }
}

}
}
