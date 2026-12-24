#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/cuda/loader.cuh"
#include "models/nemochonk/cuda/kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ink {

void Hy4FlashModel::linear_proj(int T, const __nv_bfloat16* x, const Hy4FlashLinearWeight& W, __nv_bfloat16* y) {
    if (W.is_fp8_b128()) {
        const size_t n_w = static_cast<size_t>(W.rows) * static_cast<size_t>(W.cols);
        if (T > 1 && d_fp8_deq != nullptr && n_w <= fp8_deq_elems && (n_w & 3u) == 0u) {
            const size_t total4 = n_w >> 2;
            hy4_cuda::hy4_fp8_b128_dequant_bf16_kernel<<<(total4 + 255u) / 256u, 256, 0, stream>>>(
                W.fp8_w, W.fp8_scale, d_fp8_deq, W.rows, W.cols, W.fp8_block_r, W.fp8_block_c);
            const float alpha = 1.0f;
            const float beta = 0.0f;
            hy4_cublas_check(
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    W.rows, T, W.cols,
                    &alpha,
                    d_fp8_deq, CUDA_R_16BF, W.cols,
                    x, CUDA_R_16BF, W.cols,
                    &beta,
                    y, CUDA_R_16BF, W.rows,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "linear_proj_fp8_tc_gemm");
            return;
        }
        constexpr int kWarpsPerBlock = 8;
        const dim3 grid((W.rows + kWarpsPerBlock - 1) / kWarpsPerBlock, T);
        hy4_cuda::hy4_fp8_b128_linear_bf16_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            x, W.fp8_w, W.fp8_scale, y, T, W.rows, W.cols, W.fp8_block_r, W.fp8_block_c);
        return;
    }
    if (W.is_fitq2_packed()) {
        cuda_fitq::launch_fitq2_packed_linear_bf16(
            x, W.fitq2_streams, W.fitq2_srow, W.fitq2_in_signs, W.fitq2_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, y, nullptr,
            static_cast<uint32_t>(T), static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols),
            W.fitq2_code_idx, W.fitq2_unit, W.fitq2_centre, W.fitq2_rot_in, W.fitq2_rot_out, stream);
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
    if (T == 1 && (W.cols & 7) == 0) {
        constexpr int kWarpsPerBlock = 8;
        hy4_cuda::hy4_bf16_gemv_kernel<false><<<(W.rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
            x, W.bf16, y, W.rows, W.cols);
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    hy4_cublas_check(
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

void Hy4FlashModel::linear_bf16_to_f32(int T, const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int N, int K) {
    if (T == 1 && (K & 7) == 0) {
        constexpr int kWarpsPerBlock = 8;
        hy4_cuda::hy4_bf16_gemv_kernel<true><<<(N + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
            x, W, y, N, K);
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    hy4_cublas_check(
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

void Hy4FlashModel::check_rdma_ok() const {
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size > 1 && tp_comm.rdma.active()) {
        if (tp_comm.rdma.faulted()) {
            throw std::runtime_error("Hy4Flash Direct ibverbs RDMA AllReduce transport fault");
        }
        uint32_t ab = 0u;
        hy4_cuda_check(cudaMemcpy(&ab, tp_comm.rdma.ctrl_abort_dev(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "rdma_abort_chk");
        if (ab != 0u) {
            throw std::runtime_error("Hy4Flash Direct ibverbs RDMA AllReduce aborted/timed out");
        }
    }
#endif
}

void Hy4FlashModel::allreduce_bf16(__nv_bfloat16* dev_buf, size_t count) {
    if (tp_size <= 1 || count == 0u) return;
#ifdef WARPGRID_USE_IBVERBS
    if (tp_comm.rdma.active() && count <= static_cast<size_t>(tp_comm.rdma.max_elems())) {
        if (tp_comm.rdma.faulted()) {
            throw std::runtime_error("Hy4Flash Direct ibverbs RDMA AllReduce transport fault");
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

void Hy4FlashModel::lm_head_proj(int T, const __nv_bfloat16* x, float* y_local) {
    const __nv_bfloat16* last_x = x + static_cast<size_t>(T - 1) * cfg.hidden_size;
    if (lm_head_w.bf16 != nullptr) {
        linear_bf16_to_f32(1, last_x, lm_head_w.bf16, y_local, vocab_count_loc, cfg.hidden_size);
        return;
    }
    if (lm_head_w.is_fp8_b128()) {
        const size_t n_w = static_cast<size_t>(lm_head_w.rows) * static_cast<size_t>(lm_head_w.cols);
        if (d_fp8_deq != nullptr && n_w <= fp8_deq_elems && (n_w & 3u) == 0u) {
            const size_t total4 = n_w >> 2;
            hy4_cuda::hy4_fp8_b128_dequant_bf16_kernel<<<(total4 + 255u) / 256u, 256, 0, stream>>>(
                lm_head_w.fp8_w, lm_head_w.fp8_scale, d_fp8_deq, lm_head_w.rows, lm_head_w.cols,
                lm_head_w.fp8_block_r, lm_head_w.fp8_block_c);
            linear_bf16_to_f32(1, last_x, d_fp8_deq, y_local, vocab_count_loc, cfg.hidden_size);
            return;
        }
    }
    throw std::runtime_error("Hy4Flash: unsupported lm_head weight format");
}

void Hy4FlashModel::run_forward_chunk(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool need_full_logits, const int32_t* d_pos_ptr) {
    if (T <= 0) return;
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("Hy4Flash invalid slot_id");
    auto& slot = slots[static_cast<size_t>(slot_id)];
    if (start_pos + T > max_seq_len) throw std::runtime_error("Hy4Flash sequence length exceeds max_seq_len");

    if (d_pos_ptr == nullptr) {
        if (static_cast<int>(slot.token_history.size()) < start_pos + T) {
            slot.token_history.resize(static_cast<size_t>(start_pos + T), cfg.engram_pad_id);
        }
        for (int i = 0; i < T; ++i) slot.token_history[static_cast<size_t>(start_pos + i)] = h_tokens[i];
    }

    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int qk_nope = cfg.qk_nope_head_dim;
    const int rope_dim = cfg.qk_rope_head_dim;
    const int v_dim = cfg.v_head_dim;
    const int kv_rank = cfg.kv_lora_rank;
    const int total_eg_heads = cfg.engram_total_heads();

    if (d_pos_ptr == nullptr) {
        hy4_cuda_check(cudaMemcpyAsync(d_tokens, h_tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "toks_h2d");
    }
    {
        const dim3 grid((H + 255) / 256, T);
        hy4_cuda::hy4_embed_ihc_kernel<<<grid, 256, 0, stream>>>(d_tokens, embed_w, d_hc_res, T, hc, H, cfg.vocab_size);
    }

    const int eg_hist_start = std::max(0, start_pos - (cfg.engram_max_ngram_size - 1));
    const int eg_win_len = (start_pos + T) - eg_hist_start;
    const int eg_win_off = start_pos - eg_hist_start;
    std::vector<int32_t> h_eg_win;
    std::vector<int32_t> h_eg_hashes;
    int eg_ord = 0;

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[static_cast<size_t>(l)];

        if (lw.engram.present && engram_enabled) {
            const auto& eg = lw.engram;
            const int32_t* hashes_dev = d_engram_hashes;
            if (d_pos_ptr != nullptr) {
                hashes_dev = d_engram_hashes_all + static_cast<size_t>(eg_ord) * total_eg_heads;
            } else {
                h_eg_win.resize(static_cast<size_t>(eg_win_len) * total_eg_heads);
                hy4_flash_ref::compute_engram_hashes_seq(
                    slot.token_history.data() + eg_hist_start, eg_win_len,
                    engram_token_map.data(), static_cast<int>(engram_token_map.size()),
                    engram_pad_mapped, cfg.engram_pad_id,
                    eg.multipliers.data(), eg.primes.data(), eg.offsets.data(),
                    cfg.engram_max_ngram_size, cfg.engram_n_head_per_ngram,
                    h_eg_win.data());
                h_eg_hashes.assign(
                    h_eg_win.begin() + static_cast<ptrdiff_t>(eg_win_off) * total_eg_heads,
                    h_eg_win.end());
                hy4_cuda_check(
                    cudaMemcpyAsync(d_engram_hashes, h_eg_hashes.data(), h_eg_hashes.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                    "eg_hash_h2d");
            }
            ++eg_ord;

            const dim3 lgrid(eg.local_heads, T);
            hy4_cuda::hy4_engram_lookup_norm_kernel<<<lgrid, 96, 0, stream>>>(
                hashes_dev, eg.table_dev_ptr, eg.table_scale_dev, eg.lookup_norm_w, d_engram_x,
                T, total_eg_heads, eg.head_start, eg.local_heads, eg.vocab_start, eg.vocab_end,
                eg.head_dim, eg.fp8_table, cfg.rms_norm_eps);

            const int local_cols = eg.local_heads * eg.head_dim;
            const int n_proj_rows = (hc + 1) * H;
            if (T == 1 && (local_cols & 7) == 0) {
                constexpr int kWarpsPerBlock = 8;
                hy4_cuda::hy4_bf16_gemv_kernel<false><<<(n_proj_rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
                    d_engram_x, eg.proj_w, d_engram_proj, n_proj_rows, local_cols);
            } else {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                hy4_cublas_check(
                    cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        n_proj_rows, T, local_cols,
                        &alpha,
                        eg.proj_w, CUDA_R_16BF, local_cols,
                        d_engram_x, CUDA_R_16BF, local_cols,
                        &beta,
                        d_engram_proj, CUDA_R_16BF, n_proj_rows,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "engram_proj");
            }
            allreduce_bf16(d_engram_proj, static_cast<size_t>(T) * n_proj_rows);

            hy4_cuda::hy4_engram_gate_add_kernel<<<T, 256, 0, stream>>>(
                d_engram_proj, eg.proj_b, eg.key_norm_w, eg.query_norm_w, eg.unified_pre_gamma,
                eg.hc_scales, d_hc_res, T, hc, H, cfg.rms_norm_eps);
        }

        hy4_cuda::hy4_ihc_pre_kernel<<<T, 256, 0, stream>>>(
            d_hc_res, lw.hc_attn.hc_fn, lw.hc_attn.hc_scale, lw.hc_attn.hc_base,
            d_h, d_hc_post, T, hc, H, cfg.hc_magnitude, cfg.hc_eps, cfg.rms_norm_eps);
        hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
            d_h, lw.input_layernorm, d_norm, T, H, cfg.rms_norm_eps);

        linear_proj(T, d_norm, lw.q_a_proj, d_q_a);
        hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
            d_q_a, lw.q_a_layernorm, d_q_a_norm, T, cfg.q_lora_rank, cfg.rms_norm_eps);
        linear_proj(T, d_q_a_norm, lw.q_b_proj, d_q_b);
        linear_proj(T, d_norm, lw.kv_a_proj_with_mqa, d_kv_a);

        const float rope_theta = cfg.rope_theta_for_layer(l);
        const bool rope_interleaved = cfg.mrope_interleaved;
        hy4_cuda::hy4_mla_prep_kv_rope_kernel<<<T, 256, 0, stream>>>(
            d_kv_a, lw.kv_a_layernorm, slot.kv_cache[static_cast<size_t>(l)],
            T, start_pos, d_pos_ptr, kv_rank, rope_dim, rope_theta, cfg.rms_norm_eps, rope_interleaved);

        {
            const dim3 agrid((kv_rank + 127) / 128, lw.local_heads, T);
            hy4_cuda::hy4_mla_absorb_q_kernel<<<agrid, 128, 0, stream>>>(
                d_q_b, lw.kv_b_proj, d_q_mla, T, lw.local_heads, qk_nope, rope_dim, v_dim, kv_rank);
            const dim3 rgrid(lw.local_heads, T);
            hy4_cuda::hy4_mla_q_rope_write_kernel<<<rgrid, 32, 0, stream>>>(
                d_q_b, d_q_mla, T, lw.local_heads, start_pos, d_pos_ptr, qk_nope, rope_dim, kv_rank, rope_theta, rope_interleaved);
        }

        const int32_t* sparse_ptr = nullptr;
        int sparse_k = 0;
        if (!lw.is_swa && cfg.use_compressed_indexer && lw.idx_token_k_proj.is_valid()) {
            const int D_idx = cfg.compressed_indexer_head_dim;
            const int R = cfg.compressed_indexer_compress_ratio;
            linear_proj(T, d_norm, lw.idx_token_k_proj, d_idx_k);
            hy4_cuda::hy4_indexpool_token_k_kernel<<<T, 128, 0, stream>>>(
                d_idx_k, lw.idx_token_k_norm, slot.idx_token_k_cache[static_cast<size_t>(l)],
                T, start_pos, d_pos_ptr, D_idx, cfg.rms_norm_eps);
            if (d_pos_ptr == nullptr) {
                const int g_start = start_pos / R;
                const int g_end = (start_pos + T) / R;
                if (g_end > g_start) {
                    hy4_cuda::hy4_indexpool_gated_pool_kernel<<<g_end - g_start, D_idx, 0, stream>>>(
                        slot.idx_token_k_cache[static_cast<size_t>(l)],
                        lw.idx_kv_proj, lw.idx_kg_proj, lw.idx_ape, lw.idx_key_norm,
                        slot.idx_pool_k_cache[static_cast<size_t>(l)],
                        g_start, g_end - g_start, R, D_idx, cfg.rms_norm_eps);
                }
                if (start_pos + T > cfg.compressed_indexer_candidate_topk) {
                    linear_proj(T, d_q_a_norm, lw.idx_q_proj, d_idx_q);
                    linear_proj(T, d_norm, lw.idx_head_w_proj, d_idx_w);
                    const int max_groups = (max_seq_len + R - 1) / R;
                    hy4_cuda::hy4_indexpool_score_topk_kernel<<<T, 256, 0, stream>>>(
                        d_idx_q, d_idx_w, slot.idx_pool_k_cache[static_cast<size_t>(l)],
                        d_idx_scores, d_idx_topk, T, start_pos,
                        cfg.compressed_indexer_num_attention_heads, D_idx, R,
                        cfg.compressed_indexer_group_topk, cfg.compressed_indexer_candidate_topk, max_groups);
                    sparse_ptr = d_idx_topk;
                    sparse_k = cfg.compressed_indexer_candidate_topk;
                }
            }
        }

        {
            const dim3 atgrid(lw.local_heads, T);
            const int sw = lw.is_swa ? cfg.sliding_window : 0;
            hy4_cuda::hy4_mla_attn_kernel<<<atgrid, 256, 0, stream>>>(
                d_q_mla, slot.kv_cache[static_cast<size_t>(l)], lw.learnable_sink,
                sparse_ptr, d_attn_lat, T, lw.local_heads, start_pos, d_pos_ptr,
                kv_rank, rope_dim, sw, sparse_k, cfg.attention_softmax_scale(l));
        }

        if (cfg.gated_mla && lw.linear_gate.is_valid()) {
            linear_proj(T, d_norm, lw.linear_gate, d_attn_gate);
        }
        {
            constexpr int kWarpsPerBlock = 8;
            const dim3 ugrid((v_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, lw.local_heads, T);
            hy4_cuda::hy4_mla_unabsorb_v_gate_kernel<<<ugrid, kWarpsPerBlock * 32, 0, stream>>>(
                d_attn_lat, lw.kv_b_proj,
                (cfg.gated_mla && lw.linear_gate.is_valid()) ? d_attn_gate : nullptr,
                d_attn_v, T, lw.local_heads, qk_nope, v_dim, kv_rank);
        }

        linear_proj(T, d_attn_v, lw.o_proj, d_attn_out);
        allreduce_bf16(d_attn_out, static_cast<size_t>(T) * H);
        if (lw.post_proj_norm != nullptr) {
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                d_attn_out, lw.post_proj_norm, d_attn_out, T, H, cfg.rms_norm_eps);
        }
        {
            const dim3 pgrid((H + 255) / 256, T);
            hy4_cuda::hy4_ihc_post_kernel<<<pgrid, 256, 0, stream>>>(d_attn_out, d_hc_post, d_hc_res, T, hc, H);
        }

        hy4_cuda::hy4_ihc_pre_kernel<<<T, 256, 0, stream>>>(
            d_hc_res, lw.hc_mlp.hc_fn, lw.hc_mlp.hc_scale, lw.hc_mlp.hc_base,
            d_h, d_hc_post, T, hc, H, cfg.hc_magnitude, cfg.hc_eps, cfg.rms_norm_eps);
        hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
            d_h, lw.post_attention_layernorm, d_norm, T, H, cfg.rms_norm_eps);

        if (lw.is_dense) {
            const int inter_loc = cfg.intermediate_size / tp_size;
            linear_proj(T, d_norm, lw.dense_gate_proj, d_mlp_gate);
            linear_proj(T, d_norm, lw.dense_up_proj, d_mlp_up);
            const size_t n_act = static_cast<size_t>(T) * inter_loc;
            hy4_cuda::hy4_swiglu_bf16_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
                d_mlp_gate, d_mlp_up, d_mlp_act, n_act, 0.0f);
            linear_proj(T, d_mlp_act, lw.dense_down_proj, d_mlp_out);
            allreduce_bf16(d_mlp_out, static_cast<size_t>(T) * H);
            if (lw.post_fc2_norm != nullptr) {
                hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                    d_mlp_out, lw.post_fc2_norm, d_mlp_out, T, H, cfg.rms_norm_eps);
            }
        } else {
            linear_bf16_to_f32(T, d_norm, lw.moe_gate_w, d_router_logits, cfg.n_routed_experts, H);
            const size_t smem = static_cast<size_t>(2 * cfg.n_routed_experts) * sizeof(float);
            hy4_cuda::hy4_latent_moe_route_kernel<<<T, 256, smem, stream>>>(
                d_router_logits, lw.moe_e_score_bias, d_moe_ids, d_moe_wts,
                T, cfg.n_routed_experts, cfg.num_experts_per_tok,
                cfg.routed_scaling_factor, cfg.norm_topk_prob);

            linear_proj(T, d_norm, lw.routed_down_proj, d_lat_in);
            const int d_lat = cfg.routed_expert_hidden_size;
            const int d_inter = cfg.moe_intermediate_size;
            hy4_cuda_check(cudaMemsetAsync(d_lat_accum, 0, static_cast<size_t>(T) * d_lat * sizeof(float), stream), "lat_zero");

            if (lw.has_packed_ct_int4_experts) {
                constexpr int kWarpsPerBlock = 8;
                const size_t smem_gu = static_cast<size_t>(d_lat) * sizeof(__nv_bfloat16);
                const dim3 gu_grid((d_inter + kWarpsPerBlock - 1) / kWarpsPerBlock, cfg.num_experts_per_tok, T);
                hy4_cuda::hy4_ct_int4_moe_gate_up_swiglu_kernel<<<gu_grid, kWarpsPerBlock * 32, smem_gu, stream>>>(
                    d_lat_in, d_moe_ids, lw.ct_gate_up_packed, lw.ct_gate_up_scale, d_exp_act,
                    T, cfg.num_experts_per_tok, e_start, e_count, d_lat, d_inter,
                    cfg.ct_int4_group_size, cfg.swiglu_limit);

                const size_t smem_dn = static_cast<size_t>(d_inter) * sizeof(__nv_bfloat16);
                const dim3 dn_grid((d_lat + kWarpsPerBlock - 1) / kWarpsPerBlock, cfg.num_experts_per_tok, T);
                hy4_cuda::hy4_ct_int4_moe_down_accum_kernel<<<dn_grid, kWarpsPerBlock * 32, smem_dn, stream>>>(
                    d_exp_act, d_moe_ids, d_moe_wts, lw.ct_down_packed, lw.ct_down_scale, d_lat_accum,
                    T, cfg.num_experts_per_tok, e_start, e_count, d_inter, d_lat, cfg.ct_int4_group_size);
            }

            const size_t n_lat = static_cast<size_t>(T) * d_lat;
            hy4_cuda::hy4_f32_to_bf16_kernel<<<(n_lat + 255) / 256, 256, 0, stream>>>(d_lat_accum, d_lat_out, n_lat);
            linear_proj(T, d_lat_out, lw.routed_up_proj, d_mlp_out);

            const int sh_loc = cfg.moe_intermediate_size / tp_size;
            linear_proj(T, d_norm, lw.shared_gate_proj, d_mlp_gate);
            linear_proj(T, d_norm, lw.shared_up_proj, d_mlp_up);
            const size_t n_sh = static_cast<size_t>(T) * sh_loc;
            hy4_cuda::hy4_swiglu_bf16_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(
                d_mlp_gate, d_mlp_up, d_mlp_act, n_sh, 0.0f);
            linear_proj(T, d_mlp_act, lw.shared_down_proj, d_shared_out);

            const size_t n_th = static_cast<size_t>(T) * H;
            hy4_cuda::hy4_add_bf16_kernel<<<(n_th + 255) / 256, 256, 0, stream>>>(d_mlp_out, d_shared_out, n_th);
            allreduce_bf16(d_mlp_out, n_th);
            if (lw.combine_output_norm != nullptr) {
                hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                    d_mlp_out, lw.combine_output_norm, d_mlp_out, T, H, cfg.rms_norm_eps);
            }
        }

        {
            const dim3 pgrid((H + 255) / 256, T);
            hy4_cuda::hy4_ihc_post_kernel<<<pgrid, 256, 0, stream>>>(d_mlp_out, d_hc_post, d_hc_res, T, hc, H);
        }
    }

    hy4_cuda::hy4_ihc_head_kernel<<<T, 256, 0, stream>>>(
        d_hc_res, hc_head_fn, hc_head_scale, hc_head_base, d_h, T, hc, H, cfg.hc_eps, cfg.rms_norm_eps);
    hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(d_h, final_norm_w, d_norm, T, H, cfg.rms_norm_eps);
    lm_head_proj(T, d_norm, d_logits_local);
    if (!need_full_logits || d_pos_ptr != nullptr) {
        hy4_cuda::hy4_argmax_val_idx_f32_kernel<<<1, 256, 0, stream>>>(
            d_logits_local, d_logits, d_argmax, vocab_count_loc, vocab_start_loc);
    }
    slot.seq_len = std::max(slot.seq_len, start_pos + T);
}

void Hy4FlashModel::execute_reset_cache_local(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    slots[static_cast<size_t>(slot_id)].seq_len = 0;
    slots[static_cast<size_t>(slot_id)].token_history.clear();
}

void Hy4FlashModel::reset_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ResetCache;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd);
    }
    execute_reset_cache_local(slot_id);
}

void Hy4FlashModel::run_forward_decode_m1(int32_t tok, int start_pos, int slot_id, bool need_full_logits) {
    bool rdma_graph_ok = (tp_size == 1);
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size > 1 && tp_comm.rdma.active() &&
        static_cast<size_t>((cfg.hc_mult + 1) * cfg.hidden_size) <= static_cast<size_t>(tp_comm.rdma.max_elems())) {
        rdma_graph_ok = true;
    }
#endif
    const bool graph_eligible =
        rdma_graph_ok &&
        (tp_size > 1 || !need_full_logits) &&
        (start_pos + 1 <= cfg.compressed_indexer_candidate_topk) &&
        (slot_id >= 0 && slot_id < static_cast<int>(decode_graphs.size()));
    if (!graph_eligible) {
        run_forward_chunk(&tok, 1, start_pos, slot_id, need_full_logits, nullptr);
        return;
    }

    auto& slot = slots[static_cast<size_t>(slot_id)];
    if (static_cast<int>(slot.token_history.size()) < start_pos + 1) {
        slot.token_history.resize(static_cast<size_t>(start_pos + 1), cfg.engram_pad_id);
    }
    slot.token_history[static_cast<size_t>(start_pos)] = tok;

    if (engram_enabled) {
        const int total_eg_heads = cfg.engram_total_heads();
        const int eg_hist_start = std::max(0, start_pos - (cfg.engram_max_ngram_size - 1));
        const int eg_win_len = (start_pos + 1) - eg_hist_start;
        const int eg_win_off = start_pos - eg_hist_start;
        std::vector<int32_t> h_all(std::max<size_t>(1u, cfg.engram_layer_ids.size()) * total_eg_heads, -1);
        std::vector<int32_t> h_win(static_cast<size_t>(eg_win_len) * total_eg_heads);
        int eg_ord = 0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& eg = layers[static_cast<size_t>(l)].engram;
            if (!eg.present) continue;
            hy4_flash_ref::compute_engram_hashes_seq(
                slot.token_history.data() + eg_hist_start, eg_win_len,
                engram_token_map.data(), static_cast<int>(engram_token_map.size()),
                engram_pad_mapped, cfg.engram_pad_id,
                eg.multipliers.data(), eg.primes.data(), eg.offsets.data(),
                cfg.engram_max_ngram_size, cfg.engram_n_head_per_ngram,
                h_win.data());
            std::memcpy(
                h_all.data() + static_cast<size_t>(eg_ord) * total_eg_heads,
                h_win.data() + static_cast<size_t>(eg_win_off) * total_eg_heads,
                static_cast<size_t>(total_eg_heads) * sizeof(int32_t));
            ++eg_ord;
        }
        hy4_cuda_check(
            cudaMemcpyAsync(d_engram_hashes_all, h_all.data(), h_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
            "eg_all_h2d");
    }

    hy4_cuda_check(cudaMemcpyAsync(d_tokens, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "tok1_h2d");
    hy4_cuda_check(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pos1_h2d");

    const size_t si = static_cast<size_t>(slot_id);
    if (!decode_graph_warmed[si]) {
        run_forward_chunk(&tok, 1, start_pos, slot_id, need_full_logits, d_pos);
        decode_graph_warmed[si] = true;
    } else {
        if (decode_graphs[si] == nullptr) {
            hy4_cuda_check(cudaStreamSynchronize(stream), "graph_pre_sync");
            cudaGraph_t graph = nullptr;
            hy4_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "graph_begin");
            run_forward_chunk(&tok, 1, start_pos, slot_id, need_full_logits, d_pos);
            hy4_cuda_check(cudaStreamEndCapture(stream, &graph), "graph_end");
            hy4_cuda_check(cudaGraphInstantiate(&decode_graphs[si], graph, nullptr, nullptr, 0), "graph_inst");
            cudaGraphDestroy(graph);
        }
        hy4_cuda_check(cudaGraphLaunch(decode_graphs[si], stream), "graph_launch");
    }
    slot.seq_len = std::max(slot.seq_len, start_pos + 1);

    const int R = cfg.compressed_indexer_compress_ratio;
    if (cfg.use_compressed_indexer && ((start_pos + 1) % R) == 0) {
        const int g = start_pos / R;
        const int D_idx = cfg.compressed_indexer_head_dim;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[static_cast<size_t>(l)];
            if (lw.is_swa || !lw.idx_token_k_proj.is_valid()) continue;
            hy4_cuda::hy4_indexpool_gated_pool_kernel<<<1, D_idx, 0, stream>>>(
                slot.idx_token_k_cache[static_cast<size_t>(l)],
                lw.idx_kv_proj, lw.idx_kg_proj, lw.idx_ape, lw.idx_key_norm,
                slot.idx_pool_k_cache[static_cast<size_t>(l)],
                g, 1, R, D_idx, cfg.rms_norm_eps);
        }
    }
}

int32_t Hy4FlashModel::execute_forward_greedy_local(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    int32_t result = 0;
    for (int off = 0; off < T; off += max_chunk) {
        const int cur = std::min(max_chunk, T - off);
        const bool is_last = (off + cur == T);
        if (cur == 1) {
            run_forward_decode_m1(h_tokens[off], start_pos + off, slot_id, false);
        } else {
            run_forward_chunk(h_tokens + off, cur, start_pos + off, slot_id, false, nullptr);
        }
        if (is_last) {
            if (tp_size == 1) {
                hy4_cuda_check(cudaMemcpyAsync(&result, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "argmax_d2h");
                hy4_cuda_check(cudaStreamSynchronize(stream), "greedy_sync");
            } else {
                struct Pair { float val; int32_t idx; };
                Pair local_p{};
                hy4_cuda_check(cudaMemcpyAsync(&local_p.val, d_logits, sizeof(float), cudaMemcpyDeviceToHost, stream), "tp_maxv_d2h");
                hy4_cuda_check(cudaMemcpyAsync(&local_p.idx, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "tp_maxi_d2h");
                hy4_cuda_check(cudaStreamSynchronize(stream), "tp_greedy_sync");
                check_rdma_ok();
                if (tp_rank == 0) {
                    Pair best = local_p;
                    for (int r = 1; r < tp_size; ++r) {
                        Pair peer{};
                        tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), &peer, sizeof(peer));
                        if (peer.val > best.val || (peer.val == best.val && peer.idx < best.idx)) best = peer;
                    }
                    result = best.idx;
                } else {
                    tp_comm.ctrl.send_to_master(&local_p, sizeof(local_p));
                }
            }
        }
    }
    return result;
}

void Hy4FlashModel::execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id) {
    for (int off = 0; off < T; off += max_chunk) {
        const int cur = std::min(max_chunk, T - off);
        const bool is_last = (off + cur == T);
        if (cur == 1) {
            run_forward_decode_m1(h_tokens[off], start_pos + off, slot_id, true);
        } else {
            run_forward_chunk(h_tokens + off, cur, start_pos + off, slot_id, true, nullptr);
        }
        if (is_last) {
            if (tp_size == 1) {
                std::vector<float> local_logits(static_cast<size_t>(vocab_count_loc));
                hy4_cuda_check(cudaMemcpyAsync(local_logits.data(), d_logits_local, local_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "logits_d2h");
                hy4_cuda_check(cudaStreamSynchronize(stream), "logits_sync");
                if (h_logits != nullptr) *h_logits = std::move(local_logits);
            } else {
                tp_comm.allgather_f32(d_logits_local, d_logits, static_cast<size_t>(vocab_count_loc), stream);
                if (tp_rank == 0 && h_logits != nullptr) {
                    h_logits->resize(static_cast<size_t>(cfg.vocab_size));
                    hy4_cuda_check(cudaMemcpyAsync(h_logits->data(), d_logits, h_logits->size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "tp_logits_d2h");
                }
                hy4_cuda_check(cudaStreamSynchronize(stream), "tp_logits_sync");
                check_rdma_ok();
            }
        }
    }
}

void Hy4FlashModel::bcast_tp_cmd(const DsTpStepCmd& cmd, const int32_t* tokens, int n_toks) {
    if (tp_size <= 1 || tp_rank != 0) return;
    DsTpStepCmd wire = cmd;
    wire.n_toks = n_toks;
    tp_comm.ctrl.broadcast_bytes(&wire, sizeof(wire));
    if (n_toks > 0 && tokens != nullptr) {
        tp_comm.ctrl.broadcast_bytes(tokens, static_cast<size_t>(n_toks) * sizeof(int32_t));
    }
}

int32_t Hy4FlashModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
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

void Hy4FlashModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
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

void Hy4FlashModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
    }
}

void Hy4FlashModel::forward_batch_decode_logits(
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

void Hy4FlashModel::forward_batch_decode_sampled(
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

void Hy4FlashModel::run_tp_worker_loop() {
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

void Hy4FlashModel::shutdown_tp_workers() {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::Shutdown;
        bcast_tp_cmd(cmd);
    }
}

}
