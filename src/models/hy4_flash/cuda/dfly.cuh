#pragma once
#include "models/hy4_flash/cuda/dfly_kernels.cuh"
#include "models/hy4_flash/cuda/dfly_loader.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ink {

void Hy4FlashModel::lm_head_proj_all(int T, const __nv_bfloat16* x, float* y_local) {
    if (T <= 0) return;
    if (lm_head_w.bf16 != nullptr) {
        linear_bf16_to_f32(T, x, lm_head_w.bf16, y_local, vocab_count_loc, cfg.hidden_size);
        return;
    }
    if (lm_head_w.is_fp8_b128()) {
        if (T >= 2 && T <= 8 && (cfg.hidden_size & 15) == 0) {
            constexpr int kWarpsPerBlock = 4;
            const int blocks = (vocab_count_loc + kWarpsPerBlock - 1) / kWarpsPerBlock;
            auto launch_f32 = [&](auto tag) {
                constexpr int kT = decltype(tag)::value;
                hy4_cuda::hy4_dfly_fp8_b128_linear_f32_batch_kernel<kT><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    x, lm_head_w.fp8_w, lm_head_w.fp8_scale, y_local, vocab_count_loc, cfg.hidden_size,
                    lm_head_w.fp8_block_r, lm_head_w.fp8_block_c);
            };
            switch (T) {
                case 2: launch_f32(std::integral_constant<int, 2>{}); return;
                case 3: launch_f32(std::integral_constant<int, 3>{}); return;
                case 4: launch_f32(std::integral_constant<int, 4>{}); return;
                case 5: launch_f32(std::integral_constant<int, 5>{}); return;
                case 6: launch_f32(std::integral_constant<int, 6>{}); return;
                case 7: launch_f32(std::integral_constant<int, 7>{}); return;
                case 8: launch_f32(std::integral_constant<int, 8>{}); return;
                default: break;
            }
        }
        constexpr int kWarpsPerBlock = 8;
        const dim3 grid((vocab_count_loc + kWarpsPerBlock - 1) / kWarpsPerBlock, T);
        hy4_cuda::hy4_dfly_fp8_b128_linear_f32_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            x, lm_head_w.fp8_w, lm_head_w.fp8_scale, y_local, T, vocab_count_loc, cfg.hidden_size,
            lm_head_w.fp8_block_r, lm_head_w.fp8_block_c);
        return;
    }
    throw std::runtime_error("Hy4Flash: unsupported lm_head weight format for batch verify");
}

void Hy4FlashModel::execute_rollback_local(int committed_seq_len, int accepted_idx, int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    auto& slot = slots[static_cast<size_t>(slot_id)];
    slot.seq_len = std::max(0, committed_seq_len);
    if (static_cast<int>(slot.token_history.size()) > slot.seq_len) {
        slot.token_history.resize(static_cast<size_t>(slot.seq_len));
    }
    if (dfly_active() && accepted_idx >= 0) {
        const int H = cfg.hidden_size;
        hy4_cuda_check(
            cudaMemcpyAsync(
                slot.last_target_hidden,
                d_norm + static_cast<size_t>(accepted_idx) * H,
                static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, stream),
            "dfly_rb_hidden");
        const int n_dfly = dfly.cfg.num_hidden_layers;
        for (int i = 0; i < n_dfly; ++i) {
            const int k_len = slot.dfly_target_topk_len[static_cast<size_t>(i)];
            if (k_len > 0 && accepted_idx < dfly.max_verify_l) {
                hy4_cuda_check(
                    cudaMemcpyAsync(
                        slot.dfly_target_topk[static_cast<size_t>(i)],
                        slot.dfly_verify_topk_scratch[static_cast<size_t>(i)] +
                            static_cast<size_t>(accepted_idx) * dfly.cfg.target_index_topk,
                        static_cast<size_t>(k_len) * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, stream),
                    "dfly_rb_topk");
            }
        }
    }
}

void Hy4FlashModel::rollback_kv_cache(int committed_seq_len, int accepted_idx, int slot_id) {
    execute_rollback_local(committed_seq_len, accepted_idx, slot_id);
}

void Hy4FlashModel::execute_draft_tokens_local(
    int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id, DraftTokenDist* h_out_q) {
    if (!dfly_active() || k <= 0) return;
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("Hy4FlashDFly invalid slot_id");
    const int k_eff = std::min(k, dfly.cfg.max_speculative_tokens());
    const int Q = dfly.cfg.query_width(k_eff);
    if (anchor_pos + Q > max_seq_len) return;

    auto& slot = slots[static_cast<size_t>(slot_id)];
    const int H = cfg.hidden_size;
    const int qk_nope = cfg.qk_nope_head_dim;
    const int rope_dim = cfg.qk_rope_head_dim;
    const int v_dim = cfg.v_head_dim;
    const int kv_rank = cfg.kv_lora_rank;
    const float eps = dfly.cfg.rms_norm_eps;
    const float rope_theta = cfg.rope_theta_sparse;
    const bool rope_interleaved = cfg.mrope_interleaved;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(qk_nope + rope_dim));
    const int inter_loc = dfly.cfg.intermediate_size / tp_size;

    std::vector<int32_t> q_ids;
    std::vector<int> q_pos;
    hy4_flash_dfly_ref::build_query_block(anchor_tok, anchor_pos, k_eff, dfly.cfg, q_ids, q_pos);
    hy4_cuda_check(
        cudaMemcpyAsync(dfly.d_query_tokens, q_ids.data(), static_cast<size_t>(Q) * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
        "dfly_qtok_h2d");

    auto run_dfly_backbone = [&](const int32_t* pos_dev) {
        {
            const dim3 egrid((H + 255) / 256, Q);
            hy4_cuda::hy4_dfly_embed_query_kernel<<<egrid, 256, 0, stream>>>(
                dfly.d_query_tokens, embed_w, dfly.d_h, Q, H, cfg.vocab_size);
        }

        hy4_cuda::hy4_dfly_mtp_fusion_prep_kernel<<<2, 256, 0, stream>>>(
            dfly.d_h, slot.last_target_hidden, dfly.mtp_enorm, dfly.mtp_hnorm, dfly.d_comb, H, eps);
        linear_proj(1, dfly.d_comb, dfly.mtp_eh_proj, dfly.d_fused);
        hy4_cuda::hy4_dfly_mtp_fusion_add_kernel<<<(H + 255) / 256, 256, 0, stream>>>(
            dfly.d_h, dfly.d_fused, dfly.mtp_gate, dfly.mtp_gate1, dfly.mtp_gate2, Q, H, dfly.cfg.is_fuse012());

        for (int i = 0; i < dfly.cfg.num_hidden_layers; ++i) {
            const auto& dl = dfly.layers[static_cast<size_t>(i)];
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<Q, 256, 0, stream>>>(
                dfly.d_h, dl.input_layernorm, dfly.d_norm, Q, H, eps);

            linear_proj(Q, dfly.d_norm, dl.q_a_proj, d_q_a);
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<Q, 256, 0, stream>>>(
                d_q_a, dl.q_a_layernorm, d_q_a_norm, Q, cfg.q_lora_rank, eps);
            linear_proj(Q, d_q_a_norm, dl.q_b_proj, d_q_b);
            linear_proj(Q, dfly.d_norm, dl.kv_a_proj_with_mqa, d_kv_a);

            hy4_cuda::hy4_dfly_prep_kv_rope_local_kernel<<<Q, 256, 0, stream>>>(
                d_kv_a, dl.kv_a_layernorm, dfly.d_kv_block, Q, anchor_pos, pos_dev, kv_rank, rope_dim, rope_theta, eps, rope_interleaved);

            {
                if (Q >= 2 && Q <= 8) {
                    const dim3 agrid((kv_rank + 127) / 128, dl.local_heads, 1);
                    const size_t smem_a = static_cast<size_t>(Q) * qk_nope * sizeof(float);
                    auto launch_abs = [&](auto tag) {
                        constexpr int kQ = decltype(tag)::value;
                        hy4_cuda::hy4_mla_absorb_q_batch_kernel<kQ><<<agrid, 128, smem_a, stream>>>(
                            d_q_b, dl.kv_b_proj, d_q_mla, dl.local_heads, qk_nope, rope_dim, v_dim, kv_rank);
                    };
                    switch (Q) {
                        case 2: launch_abs(std::integral_constant<int, 2>{}); break;
                        case 3: launch_abs(std::integral_constant<int, 3>{}); break;
                        case 4: launch_abs(std::integral_constant<int, 4>{}); break;
                        case 5: launch_abs(std::integral_constant<int, 5>{}); break;
                        case 6: launch_abs(std::integral_constant<int, 6>{}); break;
                        case 7: launch_abs(std::integral_constant<int, 7>{}); break;
                        case 8: launch_abs(std::integral_constant<int, 8>{}); break;
                        default: break;
                    }
                } else {
                    const dim3 agrid((kv_rank + 127) / 128, dl.local_heads, Q);
                    hy4_cuda::hy4_mla_absorb_q_kernel<<<agrid, 128, 0, stream>>>(
                        d_q_b, dl.kv_b_proj, d_q_mla, Q, dl.local_heads, qk_nope, rope_dim, v_dim, kv_rank);
                }
                const dim3 rgrid(dl.local_heads, Q);
                hy4_cuda::hy4_mla_q_rope_write_kernel<<<rgrid, 32, 0, stream>>>(
                    d_q_b, d_q_mla, Q, dl.local_heads, anchor_pos, pos_dev, qk_nope, rope_dim, kv_rank, rope_theta, rope_interleaved);
            }

            const int32_t* reuse_ptr = nullptr;
            int reuse_k = 0;
            if (pos_dev == nullptr) {
                const int hist_k = slot.dfly_target_topk_len[static_cast<size_t>(i)];
                if (hist_k > 0 && anchor_pos > dfly.cfg.target_index_topk + dfly.cfg.context_local_window) {
                    reuse_k = hist_k + dfly.cfg.context_local_window + Q;
                    const dim3 igrid((reuse_k + 255) / 256, Q);
                    hy4_cuda::hy4_dfly_build_reuse_indices_kernel<<<igrid, 256, 0, stream>>>(
                        slot.dfly_target_topk[static_cast<size_t>(i)], dfly.d_reuse_indices,
                        hist_k, dfly.cfg.context_local_window, Q, anchor_pos);
                    reuse_ptr = dfly.d_reuse_indices;
                }
            }

            {
                if (Q >= 2 && Q <= 8 && reuse_ptr == nullptr && kv_rank <= 512 && (kv_rank + rope_dim) <= 768) {
                    const size_t smem_q = static_cast<size_t>(Q) * (kv_rank + rope_dim) * sizeof(__nv_bfloat16);
                    auto launch_da = [&](auto tag) {
                        constexpr int kQ = decltype(tag)::value;
                        hy4_cuda::hy4_dfly_mla_attn_reuse_batch_kernel<kQ><<<dl.local_heads, 256, smem_q, stream>>>(
                            d_q_mla, slot.kv_cache[static_cast<size_t>(dl.target_kv_layer)], dfly.d_kv_block,
                            dl.learnable_sink, d_attn_lat, dl.local_heads, anchor_pos, pos_dev,
                            kv_rank, rope_dim, softmax_scale);
                    };
                    switch (Q) {
                        case 2: launch_da(std::integral_constant<int, 2>{}); break;
                        case 3: launch_da(std::integral_constant<int, 3>{}); break;
                        case 4: launch_da(std::integral_constant<int, 4>{}); break;
                        case 5: launch_da(std::integral_constant<int, 5>{}); break;
                        case 6: launch_da(std::integral_constant<int, 6>{}); break;
                        case 7: launch_da(std::integral_constant<int, 7>{}); break;
                        case 8: launch_da(std::integral_constant<int, 8>{}); break;
                        default: break;
                    }
                } else {
                    const dim3 atgrid(dl.local_heads, Q);
                    hy4_cuda::hy4_dfly_mla_attn_reuse_kernel<<<atgrid, 256, 0, stream>>>(
                        d_q_mla, slot.kv_cache[static_cast<size_t>(dl.target_kv_layer)], dfly.d_kv_block,
                        dl.learnable_sink, reuse_ptr, d_attn_lat, Q, dl.local_heads, anchor_pos, pos_dev,
                        kv_rank, rope_dim, reuse_k, softmax_scale);
                }
            }

            if (cfg.gated_mla && dl.linear_gate.is_valid()) {
                linear_proj(Q, dfly.d_norm, dl.linear_gate, d_attn_gate);
            }
            {
                constexpr int kWarpsPerBlock = 8;
                const __nv_bfloat16* gate_ptr = (cfg.gated_mla && dl.linear_gate.is_valid()) ? d_attn_gate : nullptr;
                if (Q >= 2 && Q <= 8 && (kv_rank & 7) == 0) {
                    const dim3 ugrid((v_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, dl.local_heads, 1);
                    const size_t smem = static_cast<size_t>(Q) * kv_rank * sizeof(__nv_bfloat16);
                    auto launch_unabs = [&](auto tag) {
                        constexpr int kQ = decltype(tag)::value;
                        hy4_cuda::hy4_mla_unabsorb_v_gate_batch_kernel<kQ><<<ugrid, kWarpsPerBlock * 32, smem, stream>>>(
                            d_attn_lat, dl.kv_b_proj, gate_ptr, d_attn_v, dl.local_heads, qk_nope, v_dim, kv_rank);
                    };
                    switch (Q) {
                        case 2: launch_unabs(std::integral_constant<int, 2>{}); break;
                        case 3: launch_unabs(std::integral_constant<int, 3>{}); break;
                        case 4: launch_unabs(std::integral_constant<int, 4>{}); break;
                        case 5: launch_unabs(std::integral_constant<int, 5>{}); break;
                        case 6: launch_unabs(std::integral_constant<int, 6>{}); break;
                        case 7: launch_unabs(std::integral_constant<int, 7>{}); break;
                        case 8: launch_unabs(std::integral_constant<int, 8>{}); break;
                        default: break;
                    }
                } else {
                    const dim3 ugrid((v_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, dl.local_heads, Q);
                    hy4_cuda::hy4_mla_unabsorb_v_gate_kernel<<<ugrid, kWarpsPerBlock * 32, 0, stream>>>(
                        d_attn_lat, dl.kv_b_proj, gate_ptr, d_attn_v, Q, dl.local_heads, qk_nope, v_dim, kv_rank);
                }
            }

            linear_proj(Q, d_attn_v, dl.o_proj, d_attn_out);
            allreduce_bf16(d_attn_out, static_cast<size_t>(Q) * H);
            if (dl.post_proj_norm != nullptr) {
                hy4_cuda::hy4_rmsnorm_bf16_kernel<<<Q, 256, 0, stream>>>(
                    d_attn_out, dl.post_proj_norm, d_attn_out, Q, H, eps);
            }
            const size_t n_qh = static_cast<size_t>(Q) * H;
            hy4_cuda::hy4_add_bf16_kernel<<<(n_qh + 255) / 256, 256, 0, stream>>>(dfly.d_h, d_attn_out, n_qh);

            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<Q, 256, 0, stream>>>(
                dfly.d_h, dl.post_attention_layernorm, dfly.d_norm, Q, H, eps);
            if (Q >= 2 && Q <= 8 && dl.mlp_gate_proj.is_fp8_b128() && dl.mlp_up_proj.is_fp8_b128() && (H & 15) == 0) {
                constexpr int kWarpsPerBlock = 4;
                const int blocks = (inter_loc + kWarpsPerBlock - 1) / kWarpsPerBlock;
                auto launch_gu = [&](auto tag) {
                    constexpr int kQ = decltype(tag)::value;
                    hy4_cuda::hy4_fp8_b128_gate_up_swiglu_batch_kernel<kQ><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                        dfly.d_norm, dl.mlp_gate_proj.fp8_w, dl.mlp_gate_proj.fp8_scale,
                        dl.mlp_up_proj.fp8_w, dl.mlp_up_proj.fp8_scale, d_mlp_act,
                        inter_loc, H, dl.mlp_gate_proj.fp8_block_r, dl.mlp_gate_proj.fp8_block_c);
                };
                switch (Q) {
                    case 2: launch_gu(std::integral_constant<int, 2>{}); break;
                    case 3: launch_gu(std::integral_constant<int, 3>{}); break;
                    case 4: launch_gu(std::integral_constant<int, 4>{}); break;
                    case 5: launch_gu(std::integral_constant<int, 5>{}); break;
                    case 6: launch_gu(std::integral_constant<int, 6>{}); break;
                    case 7: launch_gu(std::integral_constant<int, 7>{}); break;
                    case 8: launch_gu(std::integral_constant<int, 8>{}); break;
                    default: break;
                }
            } else {
                linear_proj(Q, dfly.d_norm, dl.mlp_gate_proj, d_mlp_gate);
                linear_proj(Q, dfly.d_norm, dl.mlp_up_proj, d_mlp_up);
                const size_t n_act = static_cast<size_t>(Q) * inter_loc;
                hy4_cuda::hy4_swiglu_bf16_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
                    d_mlp_gate, d_mlp_up, d_mlp_act, n_act, 0.0f);
            }
            linear_proj(Q, d_mlp_act, dl.mlp_down_proj, d_mlp_out);
            allreduce_bf16(d_mlp_out, n_qh);
            hy4_cuda::hy4_add_bf16_kernel<<<(n_qh + 255) / 256, 256, 0, stream>>>(dfly.d_h, d_mlp_out, n_qh);
        }

        hy4_cuda::hy4_rmsnorm_bf16_kernel<<<Q, 256, 0, stream>>>(
            dfly.d_h, dfly.final_norm, dfly.d_norm, Q, H, eps);

        const __nv_bfloat16* step_h_loc = dfly.d_norm + static_cast<size_t>(dfly.cfg.slot_offset()) * H;
        if (dfly.lm_head.is_fp8_b128()) {
            if (k_eff >= 2 && k_eff <= 8 && (H & 15) == 0) {
                constexpr int kWarpsPerBlock = 4;
                const int blocks = (vocab_count_loc + kWarpsPerBlock - 1) / kWarpsPerBlock;
                auto launch_f32 = [&](auto tag) {
                    constexpr int kT = decltype(tag)::value;
                    hy4_cuda::hy4_dfly_fp8_b128_linear_f32_batch_kernel<kT><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                        step_h_loc, dfly.lm_head.fp8_w, dfly.lm_head.fp8_scale, dfly.d_logits_local,
                        vocab_count_loc, H, dfly.lm_head.fp8_block_r, dfly.lm_head.fp8_block_c);
                };
                switch (k_eff) {
                    case 2: launch_f32(std::integral_constant<int, 2>{}); break;
                    case 3: launch_f32(std::integral_constant<int, 3>{}); break;
                    case 4: launch_f32(std::integral_constant<int, 4>{}); break;
                    case 5: launch_f32(std::integral_constant<int, 5>{}); break;
                    case 6: launch_f32(std::integral_constant<int, 6>{}); break;
                    case 7: launch_f32(std::integral_constant<int, 7>{}); break;
                    case 8: launch_f32(std::integral_constant<int, 8>{}); break;
                    default: break;
                }
            } else {
                constexpr int kWarpsPerBlock = 8;
                const dim3 grid((vocab_count_loc + kWarpsPerBlock - 1) / kWarpsPerBlock, k_eff);
                hy4_cuda::hy4_dfly_fp8_b128_linear_f32_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    step_h_loc, dfly.lm_head.fp8_w, dfly.lm_head.fp8_scale, dfly.d_logits_local,
                    k_eff, vocab_count_loc, H, dfly.lm_head.fp8_block_r, dfly.lm_head.fp8_block_c);
            }
        } else if (dfly.lm_head.bf16 != nullptr) {
            linear_bf16_to_f32(k_eff, step_h_loc, dfly.lm_head.bf16, dfly.d_logits_local, vocab_count_loc, H);
        }
    };

    run_dfly_backbone(nullptr);

    const __nv_bfloat16* step_h = dfly.d_norm + static_cast<size_t>(dfly.cfg.slot_offset()) * H;

    int32_t prev_tok = anchor_tok;
    for (int step = 0; step < k_eff; ++step) {
        const __nv_bfloat16* cur_h = step_h + static_cast<size_t>(step) * H;
        float* cur_logits = dfly.d_logits_local + static_cast<size_t>(step) * vocab_count_loc;
        const __nv_bfloat16* lc_low_ptr = nullptr;

        if (dfly.cfg.enable_logit_correction && dfly.lc_gate_proj.is_valid()) {
            const int lc_inter_loc = dfly.lc_gate_proj.rows;
            const int lc_rank = dfly.cfg.logit_correction_rank;
            const int gs = dfly.cfg.lc_int4_group_size;
            constexpr int kWarps = 8;

            hy4_cuda::hy4_dfly_lc_prep_kernel<<<2, 256, 0, stream>>>(
                cur_h, embed_w, prev_tok, cfg.vocab_size, dfly.lc_hidden_norm, dfly.lc_embed_norm, dfly.d_comb, H, eps);
            hy4_cuda::hy4_dfly_lc_gate_up_swiglu_int4_kernel<<<
                (lc_inter_loc + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(2 * H) * sizeof(__nv_bfloat16), stream>>>(
                dfly.d_comb, dfly.lc_gate_proj.packed, dfly.lc_gate_proj.scale,
                dfly.lc_up_proj.packed, dfly.lc_up_proj.scale, dfly.d_lc_act, lc_inter_loc, 2 * H, gs);
            hy4_cuda::hy4_dfly_lc_down_int4_kernel<<<
                (lc_rank + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(lc_inter_loc) * sizeof(__nv_bfloat16), stream>>>(
                dfly.d_lc_act, dfly.lc_down_proj.packed, dfly.lc_down_proj.scale, dfly.d_lc_low, lc_rank, lc_inter_loc, gs);
            allreduce_bf16(dfly.d_lc_low, static_cast<size_t>(lc_rank));
            if (dfly.lc_slot_scale != nullptr) {
                hy4_cuda::hy4_dfly_scale_bf16_kernel<<<(lc_rank + 127) / 128, 128, 0, stream>>>(
                    dfly.d_lc_low, dfly.lc_slot_scale, step, lc_rank);
            }
            hy4_cuda::hy4_dfly_lc_out_add_int4_kernel<<<
                (vocab_count_loc + kWarps - 1) / kWarps, kWarps * 32, static_cast<size_t>(lc_rank) * sizeof(__nv_bfloat16), stream>>>(
                dfly.d_lc_low, dfly.lc_out_proj.packed, dfly.lc_out_proj.scale, cur_logits, vocab_count_loc, lc_rank, gs);
            lc_low_ptr = dfly.d_lc_low;
        }

        float conf_val = 1.0f;
        if (h_out_q != nullptr && dfly.conf_proj_w != nullptr) {
            hy4_cuda::hy4_dfly_confidence_head_kernel<<<1, 256, 0, stream>>>(
                cur_h, lc_low_ptr, dfly.conf_proj_w, dfly.conf_proj_b, dfly.d_conf_prob,
                H, dfly.cfg.logit_correction_rank, dfly.cfg.confidence_head_with_lc);
        }

        hy4_cuda::hy4_argmax_val_idx_f32_kernel<<<1, 256, 0, stream>>>(
            cur_logits, d_logits, d_argmax, vocab_count_loc, vocab_start_loc);

        int32_t next_draft = 0;
        if (tp_size == 1) {
            hy4_cuda_check(cudaMemcpyAsync(&next_draft, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "dfly_am_d2h");
            if (h_out_q != nullptr && dfly.conf_proj_w != nullptr) {
                hy4_cuda_check(cudaMemcpyAsync(&conf_val, dfly.d_conf_prob, sizeof(float), cudaMemcpyDeviceToHost, stream), "dfly_cf_d2h");
            }
            hy4_cuda_check(cudaStreamSynchronize(stream), "dfly_step_sync");
        } else {
            struct Pair { float val; int32_t idx; };
            Pair local_p{};
            hy4_cuda_check(cudaMemcpyAsync(&local_p.val, d_logits, sizeof(float), cudaMemcpyDeviceToHost, stream), "dfly_tp_v");
            hy4_cuda_check(cudaMemcpyAsync(&local_p.idx, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "dfly_tp_i");
            if (h_out_q != nullptr && dfly.conf_proj_w != nullptr && tp_rank == 0) {
                hy4_cuda_check(cudaMemcpyAsync(&conf_val, dfly.d_conf_prob, sizeof(float), cudaMemcpyDeviceToHost, stream), "dfly_cf_d2h");
            }
            hy4_cuda_check(cudaStreamSynchronize(stream), "dfly_tp_sync");
            check_rdma_ok();
            if (tp_rank == 0) {
                Pair best = local_p;
                for (int r = 1; r < tp_size; ++r) {
                    Pair peer{};
                    tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), &peer, sizeof(peer));
                    if (peer.val > best.val || (peer.val == best.val && peer.idx < best.idx)) best = peer;
                }
                next_draft = best.idx;
                tp_comm.ctrl.broadcast_bytes(&next_draft, sizeof(next_draft));
            } else {
                tp_comm.ctrl.send_to_master(&local_p, sizeof(local_p));
                tp_comm.ctrl.recv_bytes(&next_draft, sizeof(next_draft));
            }
        }
        prev_tok = next_draft;
        if (h_out_drafts != nullptr) h_out_drafts[step] = next_draft;
        if (h_out_q != nullptr) {
            h_out_q[step] = DraftTokenDist{};
            h_out_q[step].ids[0] = next_draft;
            h_out_q[step].probs[0] = 1.0f;
            h_out_q[step].count = 1;
            h_out_q[step].pre_conf = conf_val;
        }
    }
    for (int step = k_eff; step < k; ++step) {
        if (h_out_drafts != nullptr) h_out_drafts[step] = prev_tok;
        if (h_out_q != nullptr) h_out_q[step] = DraftTokenDist{};
    }
}

void Hy4FlashModel::draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id) {
    draft_tokens(anchor_tok, anchor_pos, k, h_out_drafts, slot_id, nullptr, nullptr);
}

void Hy4FlashModel::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    (void)sel_params;
    if (!dfly_active() || k <= 0) {
        for (int i = 0; i < k; ++i) {
            if (h_out_drafts != nullptr) h_out_drafts[i] = anchor_tok;
            if (h_out_q != nullptr) h_out_q[i] = DraftTokenDist{};
        }
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::DsparkDraft;
        cmd.T = k;
        cmd.start_pos = anchor_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, &anchor_tok, 1);
    }
    execute_draft_tokens_local(anchor_tok, anchor_pos, k, h_out_drafts, slot_id, h_out_q);
}

void Hy4FlashModel::execute_verify_greedy_local(
    const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (T <= 0) return;
    if (!dfly_active() || T > dfly.max_verify_l) {
        for (int t = 0; t < T; ++t) {
            const int32_t tok = execute_forward_greedy_local(h_tokens + t, 1, start_pos + t, slot_id);
            if (h_out_tokens != nullptr) h_out_tokens[t] = tok;
        }
        return;
    }
    run_forward_chunk(h_tokens, T, start_pos, slot_id, false, nullptr, true);
    hy4_cuda::hy4_dfly_argmax_batch_f32_kernel<<<T, 256, 0, stream>>>(
        dfly.d_verify_logits_local, dfly.d_verify_max_vals, dfly.d_verify_argmax,
        T, vocab_count_loc, vocab_start_loc);

    std::vector<int32_t> local_idx(static_cast<size_t>(T), 0);
    std::vector<float> local_val(static_cast<size_t>(T), 0.0f);
    hy4_cuda_check(cudaMemcpyAsync(local_idx.data(), dfly.d_verify_argmax, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "vf_i_d2h");
    if (tp_size > 1) {
        hy4_cuda_check(cudaMemcpyAsync(local_val.data(), dfly.d_verify_max_vals, static_cast<size_t>(T) * sizeof(float), cudaMemcpyDeviceToHost, stream), "vf_v_d2h");
    }
    hy4_cuda_check(cudaStreamSynchronize(stream), "vf_sync");
    check_rdma_ok();

    std::vector<int32_t> global_idx = local_idx;
    if (tp_size > 1) {
        if (tp_rank == 0) {
            std::vector<float> best_val = local_val;
            std::vector<float> peer_val(static_cast<size_t>(T));
            std::vector<int32_t> peer_idx(static_cast<size_t>(T));
            for (int r = 1; r < tp_size; ++r) {
                tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), peer_val.data(), peer_val.size() * sizeof(float));
                tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), peer_idx.data(), peer_idx.size() * sizeof(int32_t));
                for (int t = 0; t < T; ++t) {
                    if (peer_val[static_cast<size_t>(t)] > best_val[static_cast<size_t>(t)] ||
                        (peer_val[static_cast<size_t>(t)] == best_val[static_cast<size_t>(t)] &&
                         peer_idx[static_cast<size_t>(t)] < global_idx[static_cast<size_t>(t)])) {
                        best_val[static_cast<size_t>(t)] = peer_val[static_cast<size_t>(t)];
                        global_idx[static_cast<size_t>(t)] = peer_idx[static_cast<size_t>(t)];
                    }
                }
            }
            tp_comm.ctrl.broadcast_bytes(global_idx.data(), global_idx.size() * sizeof(int32_t));
        } else {
            tp_comm.ctrl.send_to_master(local_val.data(), local_val.size() * sizeof(float));
            tp_comm.ctrl.send_to_master(local_idx.data(), local_idx.size() * sizeof(int32_t));
            tp_comm.ctrl.recv_bytes(global_idx.data(), global_idx.size() * sizeof(int32_t));
        }
    }

    int accepted = 0;
    for (int j = 0; j + 1 < T; ++j) {
        if (global_idx[static_cast<size_t>(j)] == h_tokens[j + 1]) ++accepted;
        else break;
    }
    execute_rollback_local(start_pos + accepted + 1, accepted, slot_id);
    if (h_out_tokens != nullptr) {
        std::memcpy(h_out_tokens, global_idx.data(), static_cast<size_t>(T) * sizeof(int32_t));
    }
}

void Hy4FlashModel::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    forward_verify_greedy(h_tokens, T, start_pos, h_out_tokens, 0);
}

void Hy4FlashModel::forward_verify_greedy(
    const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardVerify;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, h_tokens, T);
    }
    execute_verify_greedy_local(h_tokens, T, start_pos, h_out_tokens, slot_id);
}

SpecVerifyResult Hy4FlashModel::execute_verify_sampled_local(
    const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p,
    std::mt19937* rng, const ThinkingBudgetTracker* think_tracker,
    int top_k, const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists,
    float min_p, const DryRepetitionTracker* dry_tracker, int slot_id,
    bool force_sampled) {
    SpecVerifyResult res{};
    if (T <= 0) return res;
    if (!dfly_active() || T > dfly.max_verify_l) {
        int32_t next_tok = 0;
        if (!force_sampled && temperature <= 0.0f && think_tracker == nullptr && dry_tracker == nullptr) {
            next_tok = execute_forward_greedy_local(h_tokens, 1, start_pos, slot_id);
        } else {
            std::vector<float> logits;
            execute_forward_logits_local(h_tokens, 1, start_pos, &logits, slot_id);
            if (tp_rank == 0 && rng != nullptr) {
                next_tok = sample_token(logits, temperature, top_p, *rng, 0.0f, -1, 0.0f, top_k, min_p, nullptr);
            }
        }
        res.accepted = 0;
        res.next_token = next_tok;
        return res;
    }
    if (!force_sampled && temperature <= 0.0f && think_tracker == nullptr && dry_tracker == nullptr) {
        std::vector<int32_t> greedy_out(static_cast<size_t>(T), 0);
        execute_verify_greedy_local(h_tokens, T, start_pos, greedy_out.data(), slot_id);
        int acc = 0;
        for (int j = 0; j + 1 < T; ++j) {
            if (greedy_out[static_cast<size_t>(j)] == h_tokens[j + 1]) ++acc;
            else break;
        }
        res.accepted = acc;
        res.next_token = greedy_out[static_cast<size_t>(acc)];
        return res;
    }

    run_forward_chunk(h_tokens, T, start_pos, slot_id, true, nullptr, true);
    const int V = cfg.vocab_size;
    std::vector<float> all_logits;
    if (tp_rank == 0) all_logits.resize(static_cast<size_t>(T) * V);
    for (int t = 0; t < T; ++t) {
        float* row_loc = dfly.d_verify_logits_local + static_cast<size_t>(t) * vocab_count_loc;
        if (tp_size == 1) {
            hy4_cuda_check(
                cudaMemcpyAsync(all_logits.data() + static_cast<size_t>(t) * V, row_loc, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, stream),
                "vfs_d2h");
        } else {
            tp_comm.allgather_f32(row_loc, d_logits, static_cast<size_t>(vocab_count_loc), stream);
            if (tp_rank == 0) {
                hy4_cuda_check(
                    cudaMemcpyAsync(all_logits.data() + static_cast<size_t>(t) * V, d_logits, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, stream),
                    "vfs_tp_d2h");
            }
        }
    }
    hy4_cuda_check(cudaStreamSynchronize(stream), "vfs_sync");
    check_rdma_ok();

    int accepted = 0;
    int32_t next_tok = 0;
    if (tp_rank == 0 && rng != nullptr) {
        const SpecVerifyResult verified = speculative_verify_sequence(
            all_logits.data(), T - 1, V, h_tokens + 1,
            temperature, top_p, *rng, 0.0f, q_dists, think_tracker, top_k, min_p, dry_tracker);
        accepted = verified.accepted;
        next_tok = verified.next_token;
    }
    if (tp_size > 1) {
        int32_t sync_pair[2] = {accepted, next_tok};
        if (tp_rank == 0) {
            tp_comm.ctrl.broadcast_bytes(sync_pair, sizeof(sync_pair));
        } else {
            tp_comm.ctrl.recv_bytes(sync_pair, sizeof(sync_pair));
            accepted = sync_pair[0];
            next_tok = sync_pair[1];
        }
    }
    execute_rollback_local(start_pos + accepted + 1, accepted, slot_id);
    res.accepted = accepted;
    res.next_token = next_tok;
    return res;
}

SpecVerifyResult Hy4FlashModel::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p,
    std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
    int top_k, const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists,
    float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    const bool use_greedy = (temperature <= 0.0f && think_tracker == nullptr && dry_tracker == nullptr);
    if (use_greedy) {
        SpecVerifyResult res{};
        if (T <= 0) return res;
        std::vector<int32_t> greedy_out(static_cast<size_t>(T), 0);
        forward_verify_greedy(h_tokens, T, start_pos, greedy_out.data(), slot_id);
        int acc = 0;
        for (int j = 0; j + 1 < T; ++j) {
            if (greedy_out[static_cast<size_t>(j)] == h_tokens[j + 1]) ++acc;
            else break;
        }
        res.accepted = acc;
        res.next_token = greedy_out[static_cast<size_t>(acc)];
        return res;
    }
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardVerifyCommitDraftSampled;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.temp = temperature;
        cmd.top_p = top_p;
        cmd.top_k = top_k;
        bcast_tp_cmd(cmd, h_tokens, T);
    }
    return execute_verify_sampled_local(
        h_tokens, T, start_pos, temperature, top_p, &rng, think_tracker, top_k, q_dists, min_p, dry_tracker, slot_id, true);
}

}
