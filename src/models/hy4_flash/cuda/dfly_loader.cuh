#pragma once
#include "models/hy4_flash/cuda/loader.cuh"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

Hy4FlashCtInt4Linear Hy4FlashModel::upload_ct_int4_linear(
    const SafetensorsFile& st,
    const std::string& base_name,
    int total_rows,
    int total_cols,
    int row_start,
    int local_rows,
    int col_start,
    int local_cols,
    int group_size) {
    if ((total_cols % 8) != 0 || (col_start % 8) != 0 || (local_cols % 8) != 0) {
        throw std::runtime_error("Hy4FlashDFly INT4 columns must be multiples of 8: " + base_name);
    }
    if ((total_cols % group_size) != 0 || (col_start % group_size) != 0 || (local_cols % group_size) != 0) {
        throw std::runtime_error("Hy4FlashDFly INT4 columns must be multiples of group_size: " + base_name);
    }
    const std::string p_name = hy4_resolve_name(st, base_name + ".weight_packed");
    const std::string s_name = hy4_resolve_name(st, base_name + ".weight_scale");
    if (p_name.empty() || s_name.empty()) {
        throw std::runtime_error("Hy4FlashDFly missing INT4 packed/scale tensor: " + base_name);
    }

    const int total_words = total_cols / 8;
    const int start_word = col_start / 8;
    const int local_words = local_cols / 8;
    std::vector<uint32_t> h_packed(static_cast<size_t>(local_rows) * local_words);
    if (col_start == 0 && local_cols == total_cols) {
        st.pread_nocache_slice(
            p_name,
            static_cast<size_t>(row_start) * total_words * sizeof(uint32_t),
            h_packed.data(),
            h_packed.size() * sizeof(uint32_t));
    } else {
        for (int r = 0; r < local_rows; ++r) {
            const size_t off =
                (static_cast<size_t>(row_start + r) * total_words + static_cast<size_t>(start_word)) * sizeof(uint32_t);
            st.pread_nocache_slice(
                p_name, off, h_packed.data() + static_cast<size_t>(r) * local_words,
                static_cast<size_t>(local_words) * sizeof(uint32_t));
        }
    }

    const int total_groups = total_cols / group_size;
    const int start_group = col_start / group_size;
    const int local_groups = local_cols / group_size;
    const TensorMeta& sm = st.info(s_name);
    std::vector<uint16_t> h_scale(static_cast<size_t>(local_rows) * local_groups);
    if (sm.dtype == "BF16") {
        for (int r = 0; r < local_rows; ++r) {
            const size_t off =
                (static_cast<size_t>(row_start + r) * total_groups + static_cast<size_t>(start_group)) * 2u;
            st.pread_nocache_slice(
                s_name, off, h_scale.data() + static_cast<size_t>(r) * local_groups,
                static_cast<size_t>(local_groups) * 2u);
        }
    } else if (sm.dtype == "F32") {
        std::vector<float> tmp(static_cast<size_t>(local_groups));
        for (int r = 0; r < local_rows; ++r) {
            const size_t off =
                (static_cast<size_t>(row_start + r) * total_groups + static_cast<size_t>(start_group)) * 4u;
            st.pread_nocache_slice(s_name, off, tmp.data(), static_cast<size_t>(local_groups) * 4u);
            for (int g = 0; g < local_groups; ++g) {
                h_scale[static_cast<size_t>(r) * local_groups + g] = hy4_f32_to_bf16_bits(tmp[static_cast<size_t>(g)]);
            }
        }
    } else {
        throw std::runtime_error("Hy4FlashDFly unsupported INT4 scale dtype: " + sm.dtype);
    }

    Hy4FlashCtInt4Linear out;
    out.rows = local_rows;
    out.cols = local_cols;
    out.group_size = group_size;
    out.packed = static_cast<uint32_t*>(gpu_alloc(h_packed.size() * sizeof(uint32_t)));
    out.scale = static_cast<__nv_bfloat16*>(gpu_alloc(h_scale.size() * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(out.packed, h_packed.data(), h_packed.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "dfly_int4_p");
    hy4_cuda_check(cudaMemcpy(out.scale, h_scale.data(), h_scale.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "dfly_int4_s");
    (void)total_rows;
    return out;
}

void Hy4FlashModel::allocate_dfly_buffers() {
    const int H = cfg.hidden_size;
    const int kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    const int max_k = dfly.cfg.max_speculative_tokens();
    dfly.max_q = std::max(1, dfly.cfg.query_width(max_k));
    dfly.max_verify_l = max_k + 1;
    dfly.max_reuse_k = dfly.cfg.target_index_topk + dfly.cfg.context_local_window + dfly.max_q;

    dfly.d_query_tokens = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(dfly.max_q) * sizeof(int32_t)));
    dfly.d_h = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(dfly.max_q) * H * sizeof(__nv_bfloat16)));
    dfly.d_norm = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(dfly.max_q) * H * sizeof(__nv_bfloat16)));
    dfly.d_comb = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(2 * H) * sizeof(__nv_bfloat16)));
    dfly.d_fused = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
    dfly.d_kv_block = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(dfly.max_q) * kv_stride * sizeof(__nv_bfloat16)));
    dfly.d_reuse_indices = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(dfly.max_q) * dfly.max_reuse_k * sizeof(int32_t)));

    const int lc_inter_loc = std::max(1, dfly.cfg.logit_correction_intermediate_size / tp_size);
    const int lc_rank = std::max(1, dfly.cfg.logit_correction_rank);
    dfly.d_lc_act = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(lc_inter_loc) * sizeof(__nv_bfloat16)));
    dfly.d_lc_low = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(lc_rank) * sizeof(__nv_bfloat16)));
    dfly.d_logits_local = static_cast<float*>(gpu_alloc(static_cast<size_t>(max_k) * vocab_count_loc * sizeof(float)));
    dfly.d_verify_logits_local = static_cast<float*>(gpu_alloc(static_cast<size_t>(dfly.max_verify_l) * vocab_count_loc * sizeof(float)));
    dfly.d_verify_max_vals = static_cast<float*>(gpu_alloc(static_cast<size_t>(dfly.max_verify_l) * sizeof(float)));
    dfly.d_verify_argmax = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(dfly.max_verify_l) * sizeof(int32_t)));
    dfly.d_conf_prob = static_cast<float*>(gpu_alloc(sizeof(float)));

    const int n_dfly = dfly.cfg.num_hidden_layers;
    for (int s = 0; s < max_slots; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        sl.last_target_hidden = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
        hy4_cuda_check(cudaMemset(sl.last_target_hidden, 0, static_cast<size_t>(H) * sizeof(__nv_bfloat16)), "dfly_h_zero");
        sl.dfly_target_topk.resize(static_cast<size_t>(n_dfly), nullptr);
        sl.dfly_verify_topk_scratch.resize(static_cast<size_t>(n_dfly), nullptr);
        sl.dfly_target_topk_len.assign(static_cast<size_t>(n_dfly), 0);
        for (int i = 0; i < n_dfly; ++i) {
            sl.dfly_target_topk[static_cast<size_t>(i)] = static_cast<int32_t*>(
                gpu_alloc(static_cast<size_t>(dfly.cfg.target_index_topk) * sizeof(int32_t)));
            sl.dfly_verify_topk_scratch[static_cast<size_t>(i)] = static_cast<int32_t*>(
                gpu_alloc(static_cast<size_t>(dfly.max_verify_l) * dfly.cfg.target_index_topk * sizeof(int32_t)));
        }
    }
}

void Hy4FlashModel::load_dfly_weights(const std::string& model_path) {
    SafetensorsFile st;
    st.open_dir(model_path);
    const std::string base = "model.dfly_layers.";
    if (hy4_resolve_name(st, base + "0.input_layernorm.weight").empty()) {
        fprintf(stderr, "[hy4_flash rank=%d] DFly2.1 weights not found in checkpoint; disabling --draft-k\n", tp_rank);
        draft_k = 0;
        dfly.loaded = false;
        return;
    }

    const int H = cfg.hidden_size;
    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    const int kv_b_per_head = cfg.qk_nope_head_dim + cfg.v_head_dim;
    const int n_layers = dfly.cfg.num_hidden_layers;
    const int inter = dfly.cfg.intermediate_size;
    const int inter_loc = inter / tp_size;
    const int inter_start = tp_rank * inter_loc;

    dfly.layers.resize(static_cast<size_t>(n_layers));
    for (int i = 0; i < n_layers; ++i) {
        auto& dl = dfly.layers[static_cast<size_t>(i)];
        const std::string pfx = base + std::to_string(i) + ".";
        dl.num_heads = cfg.num_attention_heads;
        dl.local_heads = dl.num_heads / tp_size;
        dl.head_start = tp_rank * dl.local_heads;
        dl.target_kv_layer = dfly.cfg.target_kv_layers[static_cast<size_t>(i)];
        dl.target_index_layer = dfly.cfg.target_index_layers[static_cast<size_t>(i)];

        dl.input_layernorm = upload_bf16(st, pfx + "input_layernorm.weight");
        dl.post_attention_layernorm = upload_bf16(st, pfx + "post_attention_layernorm.weight");
        dl.q_a_proj = upload_linear(st, pfx + "self_attn.q_a_proj", cfg.q_lora_rank, H, 0, cfg.q_lora_rank, 0, H);
        dl.q_a_layernorm = upload_bf16(st, pfx + "self_attn.q_a_layernorm.weight");
        dl.q_b_proj = upload_linear(
            st, pfx + "self_attn.q_b_proj",
            dl.num_heads * qk_dim, cfg.q_lora_rank,
            dl.head_start * qk_dim, dl.local_heads * qk_dim, 0, cfg.q_lora_rank);
        dl.kv_a_proj_with_mqa = upload_linear(st, pfx + "self_attn.kv_a_proj_with_mqa", kv_stride, H, 0, kv_stride, 0, H);
        dl.kv_a_layernorm = upload_bf16(st, pfx + "self_attn.kv_a_layernorm.weight");
        dl.kv_b_proj = upload_bf16(
            st, pfx + "self_attn.kv_b_proj.weight",
            dl.head_start * kv_b_per_head, dl.local_heads * kv_b_per_head, cfg.kv_lora_rank);
        if (cfg.gated_mla && !hy4_resolve_name(st, pfx + "self_attn.linear_gate.weight").empty()) {
            dl.linear_gate = upload_linear(
                st, pfx + "self_attn.linear_gate",
                dl.num_heads * cfg.v_head_dim, H,
                dl.head_start * cfg.v_head_dim, dl.local_heads * cfg.v_head_dim, 0, H);
        }
        dl.o_proj = upload_linear(
            st, pfx + "self_attn.o_proj",
            H, dl.num_heads * cfg.v_head_dim,
            0, H, dl.head_start * cfg.v_head_dim, dl.local_heads * cfg.v_head_dim);
        if (dfly.cfg.attn_post_proj_norm && !hy4_resolve_name(st, pfx + "self_attn.post_proj_norm.weight").empty()) {
            dl.post_proj_norm = upload_bf16(st, pfx + "self_attn.post_proj_norm.weight");
        }
        if (cfg.learnable_sink && !hy4_resolve_name(st, pfx + "self_attn.learnable_sink_param").empty()) {
            dl.learnable_sink = upload_f32(st, pfx + "self_attn.learnable_sink_param", dl.head_start, dl.local_heads);
        }
        dl.mlp_gate_proj = upload_linear(st, pfx + "mlp.gate_proj", inter, H, inter_start, inter_loc, 0, H);
        dl.mlp_up_proj = upload_linear(st, pfx + "mlp.up_proj", inter, H, inter_start, inter_loc, 0, H);
        dl.mlp_down_proj = upload_linear(st, pfx + "mlp.down_proj", H, inter, 0, H, inter_start, inter_loc);
    }

    dfly.final_norm = upload_bf16(st, base + "final_norm.weight");
    if (dfly.cfg.has_own_lm_head && !hy4_resolve_name(st, base + "lm_head.weight").empty()) {
        dfly.lm_head = upload_linear(
            st, base + "lm_head", cfg.vocab_size, H, vocab_start_loc, vocab_count_loc, 0, H);
    } else {
        dfly.lm_head = lm_head_w;
    }

    dfly.mtp_enorm = upload_bf16(st, base + "mtp_fusion.enorm.weight");
    dfly.mtp_hnorm = upload_bf16(st, base + "mtp_fusion.hnorm.weight");
    dfly.mtp_eh_proj = upload_linear(st, base + "mtp_fusion.eh_proj", H, 2 * H, 0, H, 0, 2 * H);
    dfly.mtp_gate = upload_bf16(st, base + "mtp_fusion.gate");
    if (dfly.cfg.is_fuse012()) {
        dfly.mtp_gate1 = upload_bf16(st, base + "mtp_fusion.gate1");
        dfly.mtp_gate2 = upload_bf16(st, base + "mtp_fusion.gate2");
    }

    if (dfly.cfg.enable_logit_correction) {
        const std::string lc = base + "logit_correction.";
        const int lc_inter = dfly.cfg.logit_correction_intermediate_size;
        const int lc_inter_loc = lc_inter / tp_size;
        const int lc_inter_start = tp_rank * lc_inter_loc;
        const int lc_rank = dfly.cfg.logit_correction_rank;
        const int gs = dfly.cfg.lc_int4_group_size;

        dfly.lc_hidden_norm = upload_bf16(st, lc + "hidden_norm.weight");
        dfly.lc_embed_norm = upload_bf16(st, lc + "embed_norm.weight");
        if (dfly.cfg.logit_correction_num_slots > 0 && !hy4_resolve_name(st, lc + "slot_scale").empty()) {
            dfly.lc_slot_scale = upload_f32(st, lc + "slot_scale");
        }
        dfly.lc_gate_proj = upload_ct_int4_linear(
            st, lc + "gate_proj", lc_inter, 2 * H, lc_inter_start, lc_inter_loc, 0, 2 * H, gs);
        dfly.lc_up_proj = upload_ct_int4_linear(
            st, lc + "up_proj", lc_inter, 2 * H, lc_inter_start, lc_inter_loc, 0, 2 * H, gs);
        dfly.lc_down_proj = upload_ct_int4_linear(
            st, lc + "down_proj", lc_rank, lc_inter, 0, lc_rank, lc_inter_start, lc_inter_loc, gs);
        dfly.lc_out_proj = upload_ct_int4_linear(
            st, lc + "out_proj", cfg.vocab_size, lc_rank, vocab_start_loc, vocab_count_loc, 0, lc_rank, gs);
    }

    if (dfly.cfg.enable_confidence_head && !hy4_resolve_name(st, base + "confidence_head.proj.weight").empty()) {
        dfly.conf_proj_w = upload_bf16(st, base + "confidence_head.proj.weight");
        if (!hy4_resolve_name(st, base + "confidence_head.proj.bias").empty()) {
            dfly.conf_proj_b = upload_f32(st, base + "confidence_head.proj.bias");
        }
    }

    st.evict_pages();
    dfly.loaded = true;
    fprintf(stderr,
            "[hy4_flash rank=%d/%d] DFly2.1 ready: layers=%d draft_k=%d fusion=%s lc=%s conf=%s\n",
            tp_rank, tp_size, n_layers, draft_k, dfly.cfg.mtp_fusion.c_str(),
            dfly.cfg.enable_logit_correction ? "int4" : "off",
            dfly.conf_proj_w != nullptr ? "on" : "off");
}

}
