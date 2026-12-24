static void test_hy4_flash_dfly_config_parse_and_validate() {
    const std::string cfg_json = R"({
      "architectures": ["HYV4FlashForConditionalGeneration"],
      "model_type": "hy_v4_flash",
      "dfly_attn_causal": true,
      "dfly_attn_post_proj_norm": true,
      "dfly_block_size": 8,
      "dfly_confidence_head_with_lc": true,
      "dfly_context_local_window": null,
      "dfly_enable_confidence_head": true,
      "dfly_enable_hidden_correction": false,
      "dfly_enable_ihc": false,
      "dfly_enable_lm_head_fp32": false,
      "dfly_enable_logit_correction": true,
      "dfly_has_own_lm_head": true,
      "dfly_intermediate_size": 9216,
      "dfly_logit_correction_intermediate_size": 3072,
      "dfly_logit_correction_num_slots": 7,
      "dfly_logit_correction_rank": 128,
      "dfly_mask_token_id": 120009,
      "dfly_mlp_type": "dense",
      "dfly_mtp_fusion": "fuse012",
      "dfly_num_hidden_layers": 5,
      "dfly_rms_norm_eps": 1e-05,
      "dfly_sample_from_anchor": true,
      "dfly_target_index_layer": [25, 29, 33, 37, 41],
      "dfly_target_index_topk": 2048,
      "dfly_target_kv_layers": [25, 29, 33, 37, 41],
      "dfly_use_mtp_fuse012": true,
      "quantization_config": {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
          "draft_fp8_block_dfly": {
            "weights": {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128]},
            "dfly_lc_proj": {
              "weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128}
            }
          }
        }
      },
      "text_config": {
        "model_type": "hy_v4_flash",
        "vocab_size": 120832,
        "hidden_size": 3072,
        "num_hidden_layers": 42
      }
    })";
    auto root = json::parse(cfg_json);
    auto tcfg = ink::Hy4FlashConfig::parse_json(root);
    auto dcfg = ink::Hy4FlashDFlyConfig::parse_json(root, tcfg);
    dcfg.validate(tcfg);

    EXPECT_TRUE(dcfg.enabled());
    EXPECT_EQ(dcfg.num_hidden_layers, 5);
    EXPECT_EQ(dcfg.intermediate_size, 9216);
    EXPECT_EQ(dcfg.block_size, 8);
    EXPECT_EQ(dcfg.context_local_window, 0);
    EXPECT_EQ(dcfg.mask_token_id, 120009);
    EXPECT_TRUE(dcfg.sample_from_anchor);
    EXPECT_TRUE(dcfg.is_fuse012());
    EXPECT_TRUE(dcfg.has_own_lm_head);
    EXPECT_TRUE(dcfg.enable_logit_correction);
    EXPECT_EQ(dcfg.logit_correction_intermediate_size, 3072);
    EXPECT_EQ(dcfg.logit_correction_rank, 128);
    EXPECT_EQ(dcfg.logit_correction_num_slots, 7);
    EXPECT_TRUE(dcfg.enable_confidence_head);
    EXPECT_TRUE(dcfg.confidence_head_with_lc);
    EXPECT_EQ(dcfg.confidence_input_size(tcfg.hidden_size), 3200);
    EXPECT_EQ(dcfg.max_speculative_tokens(), 7);
    EXPECT_EQ(dcfg.query_width(4), 4);
    EXPECT_EQ(dcfg.slot_offset(), 0);
    EXPECT_EQ(static_cast<int>(dcfg.target_kv_layers.size()), 5);
    EXPECT_EQ(static_cast<int>(dcfg.target_index_layers.size()), 5);
    EXPECT_EQ(dcfg.target_kv_layers[0], 25);
    EXPECT_EQ(dcfg.target_index_layers[4], 41);
    EXPECT_EQ(dcfg.lc_int4_group_size, 128);

    const std::string scalar_idx_json = R"({
      "model_type": "hy_v4_flash",
      "dfly_num_hidden_layers": 2,
      "dfly_target_index_layer": 37,
      "dfly_target_kv_layers": [37, 41],
      "dfly_sample_from_anchor": false,
      "text_config": {"model_type": "hy_v4_flash", "hidden_size": 3072, "num_hidden_layers": 42}
    })";
    auto sroot = json::parse(scalar_idx_json);
    auto stcfg = ink::Hy4FlashConfig::parse_json(sroot);
    auto sdcfg = ink::Hy4FlashDFlyConfig::parse_json(sroot, stcfg);
    sdcfg.validate(stcfg);
    EXPECT_EQ(static_cast<int>(sdcfg.target_index_layers.size()), 2);
    EXPECT_EQ(sdcfg.target_index_layers[0], 37);
    EXPECT_EQ(sdcfg.target_index_layers[1], 37);
    EXPECT_EQ(sdcfg.query_width(3), 4);
    EXPECT_EQ(sdcfg.slot_offset(), 1);

    auto bad_swa = dcfg;
    bad_swa.target_kv_layers[0] = 2;
    bool threw_swa = false;
    try {
        bad_swa.validate(tcfg);
    } catch (const std::invalid_argument&) {
        threw_swa = true;
    }
    EXPECT_TRUE(threw_swa);

    auto bad_both = dcfg;
    bad_both.enable_hidden_correction = true;
    bool threw_both = false;
    try {
        bad_both.validate(tcfg);
    } catch (const std::invalid_argument&) {
        threw_both = true;
    }
    EXPECT_TRUE(threw_both);
}

static void test_hy4_flash_dfly_mtp_fusion_and_query_block() {
    ink::Hy4FlashDFlyConfig dcfg;
    dcfg.num_hidden_layers = 5;
    dcfg.block_size = 8;
    dcfg.mask_token_id = 120009;
    dcfg.sample_from_anchor = true;
    dcfg.mtp_fusion = "fuse012";

    std::vector<int32_t> q_ids;
    std::vector<int> q_pos;
    ink::hy4_flash_dfly_ref::build_query_block(42, 100, 4, dcfg, q_ids, q_pos);
    EXPECT_EQ(static_cast<int>(q_ids.size()), 4);
    EXPECT_EQ(q_ids[0], 42);
    EXPECT_EQ(q_ids[1], 120009);
    EXPECT_EQ(q_ids[3], 120009);
    EXPECT_EQ(q_pos[0], 100);
    EXPECT_EQ(q_pos[3], 103);

    const int Q = 4;
    const int D = 4;
    std::vector<float> blocks = {
        1.0f, 1.0f, 1.0f, 1.0f,
        2.0f, 2.0f, 2.0f, 2.0f,
        3.0f, 3.0f, 3.0f, 3.0f,
        4.0f, 4.0f, 4.0f, 4.0f,
    };
    const std::vector<float> target_h = {2.0f, 2.0f, 2.0f, 2.0f};
    const std::vector<float> enorm_w(D, 1.0f);
    const std::vector<float> hnorm_w(D, 1.0f);
    std::vector<float> eh_proj(D * 2 * D, 0.0f);
    for (int r = 0; r < D; ++r) {
        eh_proj[r * (2 * D) + r] = 0.5f;
        eh_proj[r * (2 * D) + D + r] = 0.5f;
    }
    const std::vector<float> gate(D, 0.25f);
    const std::vector<float> gate1(D, 0.50f);
    const std::vector<float> gate2(D, 0.75f);

    ink::hy4_flash_dfly_ref::mtp_fusion(
        blocks.data(), target_h.data(), enorm_w.data(), hnorm_w.data(),
        eh_proj.data(), gate.data(), gate1.data(), gate2.data(),
        Q, D, 1e-5f, true);

    EXPECT_TRUE(std::abs(blocks[0] - 1.25f) < 1e-4f);
    EXPECT_TRUE(std::abs(blocks[D] - 2.50f) < 1e-4f);
    EXPECT_TRUE(std::abs(blocks[2 * D] - 3.75f) < 1e-4f);
    EXPECT_TRUE(std::abs(blocks[3 * D] - 4.00f) < 1e-4f);
}

static void test_hy4_flash_dfly_mla_reuse_and_sparse_indices() {
    const std::vector<int32_t> target_topk = {1, 5, 9, 12};
    std::vector<int32_t> reuse;
    ink::hy4_flash_dfly_ref::build_reuse_sparse_indices(
        target_topk.data(), static_cast<int>(target_topk.size()), 12, 2, 3, 1, reuse);
    EXPECT_EQ(static_cast<int>(reuse.size()), 4 + 2 + 3);
    EXPECT_EQ(reuse[0], 1);
    EXPECT_EQ(reuse[1], 5);
    EXPECT_EQ(reuse[2], 9);
    EXPECT_EQ(reuse[3], -1);
    EXPECT_EQ(reuse[4], 10);
    EXPECT_EQ(reuse[5], 11);
    EXPECT_EQ(reuse[6], 12);
    EXPECT_EQ(reuse[7], 13);
    EXPECT_EQ(reuse[8], -1);

    const int Q = 2;
    const int H = 1;
    const int anchor = 2;
    const int kv_rank = 4;
    const int rope_dim = 2;
    const int stride = kv_rank + rope_dim;
    std::vector<float> target_kv(anchor * stride, 0.0f);
    target_kv[0 * stride + 0] = 1.0f;
    target_kv[1 * stride + 1] = 2.0f;
    std::vector<float> target_kv_copy = target_kv;

    std::vector<float> draft_kv(Q * stride, 0.0f);
    draft_kv[0 * stride + 2] = 3.0f;
    draft_kv[1 * stride + 3] = 4.0f;

    std::vector<float> q_mla(Q * H * stride, 0.0f);
    q_mla[0 * stride + 2] = 10.0f;
    q_mla[1 * stride + 3] = 10.0f;

    const float sink[1] = {-100.0f};
    std::vector<float> attn_out(Q * H * kv_rank, 0.0f);
    ink::hy4_flash_dfly_ref::mla_draft_attention_reuse(
        q_mla.data(), target_kv.data(), draft_kv.data(), sink,
        nullptr, 0, attn_out.data(), Q, H, anchor, kv_rank, rope_dim, 1.0f);

    EXPECT_TRUE(target_kv == target_kv_copy);
    EXPECT_TRUE(attn_out[0 * kv_rank + 2] > 2.99f);
    EXPECT_TRUE(attn_out[1 * kv_rank + 3] > 3.99f);
}

static void test_hy4_flash_dfly_logit_correction_and_confidence() {
    const int D = 4;
    const int inter = 4;
    const int rank = 2;
    const int V = 6;
    std::vector<float> logits(V, 1.0f);
    const std::vector<float> slot_h = {1.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<float> prev_e = {1.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<float> norm_w(D, 1.0f);
    std::vector<float> gate_w(inter * 2 * D, 0.25f);
    std::vector<float> up_w(inter * 2 * D, 0.5f);
    std::vector<float> down_w(rank * inter, 0.25f);
    std::vector<float> out_w(V * rank, 0.0f);
    for (int v = 0; v < V; ++v) {
        out_w[v * rank + 0] = static_cast<float>(v + 1);
        out_w[v * rank + 1] = 0.5f;
    }

    std::vector<float> lc_low(rank, 0.0f);
    ink::hy4_flash_dfly_ref::logit_correction_step(
        logits.data(), slot_h.data(), prev_e.data(),
        norm_w.data(), norm_w.data(),
        gate_w.data(), up_w.data(), down_w.data(), out_w.data(),
        0.5f, lc_low.data(), D, inter, rank, V, 1e-5f);

    EXPECT_TRUE(lc_low[0] > 0.0f && lc_low[1] > 0.0f);
    EXPECT_TRUE(logits[V - 1] > logits[0]);

    const std::vector<float> conf_w(D + rank, 0.1f);
    const float p_with_lc = ink::hy4_flash_dfly_ref::confidence_head_prob(
        slot_h.data(), lc_low.data(), conf_w.data(), 0.2f, D, rank, true);
    const float p_no_lc = ink::hy4_flash_dfly_ref::confidence_head_prob(
        slot_h.data(), nullptr, conf_w.data(), 0.2f, D, rank, false);
    EXPECT_TRUE(p_with_lc > p_no_lc && p_with_lc < 1.0f && p_no_lc > 0.5f);
}

static void test_hy4_flash_dfly_speculative_verify_and_rollback() {
    const int32_t drafts[4] = {10, 20, 30, 40};
    const int32_t target_partial[5] = {10, 20, 99, 40, 50};
    int seq_len = 15;
    std::vector<int32_t> history = {1, 2, 3, 4, 5, 6, 7, 8, 9, 100, 10, 20, 30, 40, 50};
    int32_t next_tok = -1;
    const int acc = ink::hy4_flash_dfly_ref::verify_greedy_and_rollback(
        drafts, target_partial, 4, 10, seq_len, history, next_tok);
    EXPECT_EQ(acc, 2);
    EXPECT_EQ(next_tok, 99);
    EXPECT_EQ(seq_len, 13);
    EXPECT_EQ(static_cast<int>(history.size()), 13);

    const int32_t target_all[5] = {10, 20, 30, 40, 77};
    seq_len = 15;
    history.resize(15, 0);
    const int acc_all = ink::hy4_flash_dfly_ref::verify_greedy_and_rollback(
        drafts, target_all, 4, 10, seq_len, history, next_tok);
    EXPECT_EQ(acc_all, 4);
    EXPECT_EQ(next_tok, 77);
    EXPECT_EQ(seq_len, 15);

    const int V = 4;
    const std::vector<float> p_same = {
        0.1f, 0.7f, 0.1f, 0.1f,
        0.1f, 0.1f, 0.7f, 0.1f,
        0.8f, 0.05f, 0.05f, 0.1f,
    };
    const std::vector<float> q_same = {
        0.1f, 0.7f, 0.1f, 0.1f,
        0.1f, 0.1f, 0.7f, 0.1f,
    };
    const int32_t s_drafts[2] = {1, 2};
    std::mt19937 rng(12345u);
    seq_len = 8;
    history.assign(8, 1);
    int32_t sampled_next = -1;
    const int s_acc = ink::hy4_flash_dfly_ref::verify_sampled_and_rollback(
        s_drafts, p_same.data(), q_same.data(), 2, V, 5, seq_len, history, rng, sampled_next);
    EXPECT_EQ(s_acc, 2);
    EXPECT_EQ(seq_len, 8);
    EXPECT_TRUE(sampled_next >= 0 && sampled_next < V);

    const std::vector<float> p_reject = {
        0.99f, 0.005f, 0.0025f, 0.0025f,
        0.25f, 0.25f, 0.25f, 0.25f,
    };
    const std::vector<float> q_reject = {
        0.01f, 0.97f, 0.01f, 0.01f,
    };
    const int32_t r_draft[1] = {1};
    seq_len = 7;
    history.assign(7, 1);
    const int r_acc = ink::hy4_flash_dfly_ref::verify_sampled_and_rollback(
        r_draft, p_reject.data(), q_reject.data(), 1, V, 5, seq_len, history, rng, sampled_next);
    EXPECT_EQ(r_acc, 0);
    EXPECT_EQ(sampled_next, 0);
    EXPECT_EQ(seq_len, 6);
    EXPECT_EQ(static_cast<int>(history.size()), 6);
}
