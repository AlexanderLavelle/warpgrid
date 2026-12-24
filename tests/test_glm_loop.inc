static void test_glm_loop_config_defaults_and_layout() {
    ink::GlmLoopConfig cfg;
    EXPECT_EQ(cfg.vocab_size, 154880);
    EXPECT_EQ(cfg.hidden_size, 6144);
    EXPECT_EQ(cfg.num_hidden_layers, 78);
    EXPECT_EQ(cfg.loop_prelude_layers, 26);
    EXPECT_EQ(cfg.loop_layers, 28);
    EXPECT_EQ(cfg.loop_cycles, 2);
    EXPECT_EQ(cfg.loop_coda_layers, 24);
    EXPECT_EQ(cfg.loop_swa_window, 128);
    EXPECT_EQ(cfg.num_attention_heads, 64);
    EXPECT_EQ(cfg.q_lora_rank, 2048);
    EXPECT_EQ(cfg.kv_lora_rank, 512);
    EXPECT_EQ(cfg.qk_nope_head_dim, 192);
    EXPECT_EQ(cfg.qk_rope_head_dim, 64);
    EXPECT_EQ(cfg.v_head_dim, 256);
    EXPECT_EQ(cfg.index_n_heads, 32);
    EXPECT_EQ(cfg.index_head_dim, 128);
    EXPECT_EQ(cfg.index_topk, 2048);
    EXPECT_EQ(cfg.first_k_dense_replace, 3);
    EXPECT_EQ(cfg.n_routed_experts, 256);
    EXPECT_EQ(cfg.n_shared_experts, 1);
    EXPECT_EQ(cfg.num_experts_per_tok, 8);
    EXPECT_TRUE(std::abs(cfg.routed_scaling_factor - 2.5f) < 1e-6f);
    EXPECT_TRUE(cfg.rope_interleave);
    EXPECT_TRUE(cfg.indexer_rope_interleave);

    ink::GlmLoopLayout layout = cfg.resolve_layout();
    EXPECT_EQ(layout.physical_layers, 78);
    EXPECT_EQ(layout.effective_layers, 106);
    EXPECT_EQ(layout.first_cycle_start, 26);
    EXPECT_EQ(layout.first_loop_end(), 54);
    EXPECT_EQ(layout.first_coda_slot, 82);
    EXPECT_EQ(layout.coda_shift(), 28);
    EXPECT_EQ(static_cast<int>(layout.cycle_starts.size()), 2);
    EXPECT_EQ(layout.cycle_starts[0], 26);
    EXPECT_EQ(layout.cycle_starts[1], 54);
    EXPECT_EQ(static_cast<int>(layout.region_boundaries.size()), 3);
    EXPECT_EQ(layout.region_boundaries[0], 26);
    EXPECT_EQ(layout.region_boundaries[1], 54);
    EXPECT_EQ(layout.region_boundaries[2], 82);
    EXPECT_EQ(static_cast<int>(layout.effective_to_physical.size()), 106);
    EXPECT_EQ(layout.effective_to_physical[0], 0);
    EXPECT_EQ(layout.effective_to_physical[25], 25);
    EXPECT_EQ(layout.effective_to_physical[26], 26);
    EXPECT_EQ(layout.effective_to_physical[53], 53);
    EXPECT_EQ(layout.effective_to_physical[54], 26);
    EXPECT_EQ(layout.effective_to_physical[81], 53);
    EXPECT_EQ(layout.effective_to_physical[82], 54);
    EXPECT_EQ(layout.effective_to_physical[105], 77);
    EXPECT_EQ(static_cast<int>(layout.alias_pairs.size()), 28);
    EXPECT_EQ(layout.alias_pairs[0].first, 54);
    EXPECT_EQ(layout.alias_pairs[0].second, 26);
    EXPECT_EQ(layout.alias_pairs[27].first, 81);
    EXPECT_EQ(layout.alias_pairs[27].second, 53);
    EXPECT_TRUE(!layout.is_cycle0_slot(25));
    EXPECT_TRUE(layout.is_cycle0_slot(26));
    EXPECT_TRUE(layout.is_cycle0_slot(53));
    EXPECT_TRUE(!layout.is_cycle0_slot(54));
    EXPECT_TRUE(layout.is_later_cycle_slot(54));
    EXPECT_TRUE(layout.is_later_cycle_slot(81));
    EXPECT_TRUE(!layout.is_later_cycle_slot(82));
    EXPECT_EQ(layout.cycle_index(26), 0);
    EXPECT_EQ(layout.cycle_index(53), 0);
    EXPECT_EQ(layout.cycle_index(54), 1);
    EXPECT_EQ(layout.cycle_index(81), 1);
}

static void test_glm_loop_config_validation_errors() {
    auto expect_throws = [](auto fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        return threw;
    };

    ink::GlmLoopConfig bad_sum;
    bad_sum.num_hidden_layers = 80;
    EXPECT_TRUE(expect_throws([&]() { (void)bad_sum.resolve_layout(); }));

    ink::GlmLoopConfig bad_cycles;
    bad_cycles.loop_cycles = 1;
    EXPECT_TRUE(expect_throws([&]() { (void)bad_cycles.resolve_layout(); }));

    ink::GlmLoopConfig bad_loop;
    bad_loop.loop_layers = 0;
    bad_loop.num_hidden_layers = bad_loop.loop_prelude_layers + bad_loop.loop_coda_layers;
    EXPECT_TRUE(expect_throws([&]() { (void)bad_loop.resolve_layout(); }));

    ink::GlmLoopConfig bad_swa;
    bad_swa.loop_swa_window = 0;
    EXPECT_TRUE(expect_throws([&]() { (void)bad_swa.resolve_layout(); }));

    ink::GlmLoopConfig bad_topk;
    bad_topk.index_topk = 1024;
    EXPECT_TRUE(expect_throws([&]() { (void)bad_topk.resolve_layout(true); }));
    ink::GlmLoopLayout relaxed = bad_topk.resolve_layout(false);
    EXPECT_EQ(relaxed.effective_layers, 106);
}

static void test_glm_loop_config_parse_real_glm54_json() {
    std::string idx_types = "[";
    for (int i = 0; i < 78; ++i) {
        if (i > 0) idx_types += ",";
        bool is_full = (i <= 2) || ((i - 2) % 4 == 0);
        idx_types += is_full ? "\"full\"" : "\"shared\"";
    }
    idx_types += "]";

    std::string mlp_types = "[";
    for (int i = 0; i < 78; ++i) {
        if (i > 0) mlp_types += ",";
        mlp_types += (i < 3) ? "\"dense\"" : "\"sparse\"";
    }
    mlp_types += "]";

    std::string cfg_json = R"({
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "eos_token_id": [154820, 154827, 154829],
        "text_config": {
            "model_type": "glm_loop_text",
            "vocab_size": 154880,
            "hidden_size": 6144,
            "num_hidden_layers": 78,
            "loop_prelude_layers": 26,
            "loop_layers": 28,
            "loop_cycles": 2,
            "loop_coda_layers": 24,
            "loop_swa_window": 128,
            "first_k_dense_replace": 3,
            "intermediate_size": 12288,
            "moe_intermediate_size": 2048,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "n_group": 1,
            "topk_group": 1,
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "q_lora_rank": 2048,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "qk_head_dim": 256,
            "v_head_dim": 256,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
            "rope_interleave": true,
            "indexer_rope_interleave": true,
            "rms_norm_eps": 1e-05,
            "max_position_embeddings": 1048576,
            "num_nextn_predict_layers": 1,
            "pad_token_id": 154820,
            "rope_parameters": {
                "mrope_section": [8, 12, 12],
                "partial_rotary_factor": 1.0,
                "rope_theta": 8000000,
                "rope_type": "default"
            },
            "indexer_types": )" + idx_types + R"(,
            "mlp_layer_types": )" + mlp_types + R"(
        }
    })";

    json::Value parsed = json::parse(cfg_json);
    ink::GlmLoopConfig cfg = ink::GlmLoopConfig::from_json(parsed);
    EXPECT_TRUE(ink::GlmLoopConfig::is_glm_loop_json(parsed));
    EXPECT_TRUE(!ink::GlmLoopConfig::is_glm_loop_json(json::parse(R"({"model_type":"qwen3"})")));
    EXPECT_EQ(cfg.vocab_size, 154880);
    EXPECT_EQ(cfg.hidden_size, 6144);
    EXPECT_EQ(cfg.num_hidden_layers, 78);
    EXPECT_EQ(cfg.loop_prelude_layers, 26);
    EXPECT_EQ(cfg.loop_layers, 28);
    EXPECT_EQ(cfg.loop_cycles, 2);
    EXPECT_EQ(cfg.loop_coda_layers, 24);
    EXPECT_EQ(cfg.loop_swa_window, 128);
    EXPECT_EQ(cfg.num_nextn_predict_layers, 1);
    EXPECT_TRUE(std::abs(cfg.rope_theta - 8000000.0f) < 1.0f);
    EXPECT_EQ(static_cast<int>(cfg.eos_token_ids.size()), 3);
    EXPECT_EQ(cfg.eos_token_ids[0], 154820);
    EXPECT_EQ(cfg.eos_token_ids[2], 154829);
    EXPECT_EQ(static_cast<int>(cfg.indexer_types.size()), 78);
    EXPECT_TRUE(cfg.is_dense_layer(0));
    EXPECT_TRUE(cfg.is_dense_layer(2));
    EXPECT_TRUE(!cfg.is_dense_layer(3));
    EXPECT_TRUE(!cfg.is_dense_layer(77));

    ink::GlmLoopLayout layout = cfg.resolve_layout();
    EXPECT_EQ(static_cast<int>(layout.index_topk_pattern.size()), 106);
    EXPECT_EQ(static_cast<int>(layout.topk_source_slot.size()), 106);
    EXPECT_EQ(layout.index_topk_pattern[0], 'F');
    EXPECT_EQ(layout.index_topk_pattern[1], 'F');
    EXPECT_EQ(layout.index_topk_pattern[2], 'F');
    EXPECT_EQ(layout.index_topk_pattern[3], 'S');
    EXPECT_EQ(layout.topk_source_slot[3], 2);
    EXPECT_EQ(layout.topk_source_slot[5], 2);
    EXPECT_EQ(layout.index_topk_pattern[6], 'F');
    EXPECT_EQ(layout.topk_source_slot[6], 6);

    EXPECT_EQ(layout.index_topk_pattern[26], 'F');
    EXPECT_EQ(layout.topk_source_slot[26], 26);
    EXPECT_EQ(layout.index_topk_pattern[54], 'S');
    EXPECT_EQ(layout.topk_source_slot[54], 26);
    EXPECT_EQ(layout.topk_source_slot[55], 26);
    EXPECT_EQ(layout.topk_source_slot[58], 30);
    EXPECT_EQ(layout.topk_source_slot[81], 50);

    EXPECT_EQ(layout.index_topk_pattern[82], 'F');
    EXPECT_EQ(layout.topk_source_slot[82], 82);
    EXPECT_EQ(layout.index_topk_pattern[83], 'S');
    EXPECT_EQ(layout.topk_source_slot[83], 82);

    ink::GlmLoopConfig coda_shared_cfg = cfg;
    coda_shared_cfg.indexer_types[54] = "shared";
    ink::GlmLoopLayout coda_shared_layout = coda_shared_cfg.resolve_layout();
    EXPECT_EQ(coda_shared_layout.index_topk_pattern[82], 'S');
    EXPECT_EQ(coda_shared_layout.topk_source_slot[82], 50);
}

static void test_glm_loop_weight_name_remapping() {
    ink::GlmLoopConfig cfg;
    ink::GlmLoopLayout layout = cfg.resolve_layout();

    EXPECT_EQ(
        ink::glm_loop_remap_weight_name("model.language_model.layers.0.self_attn.q_a_proj.weight", layout),
        std::string("model.layers.0.self_attn.q_a_proj.weight"));
    EXPECT_EQ(
        ink::glm_loop_remap_weight_name("model.language_model.layers.53.mlp.gate.weight", layout),
        std::string("model.layers.53.mlp.gate.weight"));
    EXPECT_EQ(
        ink::glm_loop_remap_weight_name("model.language_model.layers.54.mlp.gate.weight", layout),
        std::string("model.layers.82.mlp.gate.weight"));
    EXPECT_EQ(
        ink::glm_loop_remap_weight_name("model.language_model.layers.77.self_attn.o_proj.weight", layout),
        std::string("model.layers.105.self_attn.o_proj.weight"));
    EXPECT_EQ(
        ink::glm_loop_remap_weight_name("model.language_model.layers.78.eh_proj.weight", layout),
        std::string(""));
    EXPECT_EQ(
        ink::glm_loop_remap_weight_name("loop_region_gate_1_0.weight", layout),
        std::string("model.loop_damp_gates.0.weight"));
    EXPECT_EQ(
        ink::glm_loop_remap_weight_name("loop_region_gate_1_1.bias", layout),
        std::string("model.loop_damp_gates.1.bias"));
    EXPECT_EQ(
        ink::glm_loop_remap_weight_name("model.language_model.layers.0.self_attn.indexers_proj.weight", layout),
        std::string("model.layers.0.self_attn.indexer.weights_proj.weight"));
}

static void test_glm_loop_damp_beta_and_commit_cycle() {
    const int T = 3;
    const int H = 4;
    std::vector<float> cycle_in = {
        1.0f, -1.0f, 1.0f, -1.0f,
        2.0f,  0.0f, 0.0f,  0.0f,
        0.5f,  0.5f, 0.5f,  0.5f
    };
    std::vector<float> cycle_out = {
        3.0f,  1.0f, 5.0f, -5.0f,
        4.0f,  2.0f, 6.0f,  8.0f,
        1.5f, -0.5f, 2.5f,  0.5f
    };
    std::vector<float> gate_w = {0.5f, -0.25f, 0.5f, -0.25f};
    const float gate_b = 0.2f;

    std::vector<float> beta(static_cast<size_t>(T), 0.0f);
    ink::glm_loop_ref::compute_damp_beta(
        cycle_in.data(), gate_w.data(), gate_b, beta.data(), T, H, 1e-7f);

    float rms0 = std::sqrt(1.0f + 1e-7f);
    float expected_logit0 = (1.0f * 0.5f + (-1.0f) * (-0.25f) + 1.0f * 0.5f + (-1.0f) * (-0.25f)) / rms0 + gate_b;
    float expected_beta0 = 1.0f / (1.0f + std::exp(-expected_logit0));
    EXPECT_TRUE(std::abs(beta[0] - expected_beta0) < 1e-6f);

    float rms1 = std::sqrt(1.0f + 1e-7f);
    float expected_logit1 = (2.0f * 0.5f) / rms1 + gate_b;
    float expected_beta1 = 1.0f / (1.0f + std::exp(-expected_logit1));
    EXPECT_TRUE(std::abs(beta[1] - expected_beta1) < 1e-6f);

    std::vector<float> committed(static_cast<size_t>(T * H), 0.0f);
    ink::glm_loop_ref::commit_cycle(
        cycle_in.data(), cycle_out.data(), beta.data(), committed.data(), T, H);

    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < H; ++d) {
            float expected = cycle_in[t * H + d] + beta[t] * (cycle_out[t * H + d] - cycle_in[t * H + d]);
            EXPECT_TRUE(std::abs(committed[t * H + d] - expected) < 1e-6f);
        }
    }
}

static void test_glm_loop_dual_bank_mla_unified_softmax_parity() {
    const int T = 4;
    const int H = 3;
    const int kv_rank = 8;
    const int rope_dim = 4;
    const int qk_dim = kv_rank + rope_dim;
    const int seq_len = 24;
    const int K_prefix = 6;
    const int swa_window = 5;
    const float scale = 1.0f / std::sqrt(static_cast<float>(qk_dim));

    std::vector<float> q(static_cast<size_t>(T * H * qk_dim));
    std::vector<float> prefix_kv(static_cast<size_t>(seq_len * qk_dim));
    std::vector<float> window_kv(static_cast<size_t>(seq_len * qk_dim));
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.25f * std::sin(static_cast<float>(i) * 0.37f + 0.1f);
    for (size_t i = 0; i < prefix_kv.size(); ++i) prefix_kv[i] = 0.3f * std::cos(static_cast<float>(i) * 0.29f - 0.2f);
    for (size_t i = 0; i < window_kv.size(); ++i) window_kv[i] = 0.3f * std::sin(static_cast<float>(i) * 0.41f + 0.3f);

    std::vector<int32_t> query_pos = {2, 5, 14, 23};
    std::vector<int32_t> prefix_topk = {
        0,  2, -1, -1, -1, -1,
        0,  2,  4,  5, -1, -1,
        1,  3, 10, 12, 13, 14,
        0,  5, 11, 19, 21, 23
    };

    std::vector<float> out_unified(static_cast<size_t>(T * H * kv_rank), 0.0f);
    ink::glm_loop_ref::dual_bank_mla_attention_unified(
        q.data(), prefix_kv.data(), prefix_topk.data(), window_kv.data(),
        query_pos.data(), out_unified.data(),
        T, H, kv_rank, rope_dim, K_prefix, swa_window, scale);

    std::vector<float> out_lse(static_cast<size_t>(T * H * kv_rank), 0.0f);
    ink::glm_loop_ref::dual_bank_mla_attention_lse_merged(
        q.data(), prefix_kv.data(), prefix_topk.data(), window_kv.data(),
        query_pos.data(), out_lse.data(),
        T, H, kv_rank, rope_dim, K_prefix, swa_window, scale);

    float max_diff = 0.0f;
    for (size_t i = 0; i < out_unified.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(out_unified[i] - out_lse[i]));
    }
    EXPECT_TRUE(max_diff < 1e-5f);
}

static void test_glm_loop_indexer_scores_and_shared_reuse() {
    const int T = 3;
    const int seq_len = 8;
    const int n_heads = 4;
    const int head_dim = 8;
    const int rope_dim = 4;
    const int topk = 3;
    const float rope_theta = 8000000.0f;

    std::vector<float> q(static_cast<size_t>(T * n_heads * head_dim));
    std::vector<float> k(static_cast<size_t>(seq_len * head_dim));
    std::vector<float> head_w(static_cast<size_t>(T * n_heads));
    std::vector<float> k_norm_w(static_cast<size_t>(head_dim), 1.0f);
    std::vector<float> k_norm_b(static_cast<size_t>(head_dim), 0.0f);
    for (size_t i = 0; i < q.size(); ++i) q[i] = 0.4f * std::sin(static_cast<float>(i) * 0.51f);
    for (size_t i = 0; i < k.size(); ++i) k[i] = 0.5f * std::cos(static_cast<float>(i) * 0.33f);
    for (size_t i = 0; i < head_w.size(); ++i) head_w[i] = 0.2f + 0.1f * static_cast<float>(i % 4);

    std::vector<int32_t> q_pos = {1, 4, 7};
    std::vector<float> scores(static_cast<size_t>(T * seq_len), 0.0f);
    std::vector<int32_t> topk_idx(static_cast<size_t>(T * topk), -1);

    ink::glm_loop_ref::indexer_scores_and_topk(
        q.data(), k.data(), head_w.data(), k_norm_w.data(), k_norm_b.data(),
        q_pos.data(), scores.data(), topk_idx.data(),
        T, seq_len, n_heads, head_dim, rope_dim, topk, rope_theta, 1e-5f);

    EXPECT_TRUE(std::isinf(scores[0 * seq_len + 2]) && scores[0 * seq_len + 2] < 0.0f);
    EXPECT_EQ(topk_idx[0 * topk + 2], -1);
    EXPECT_TRUE(topk_idx[0 * topk + 0] >= 0 && topk_idx[0 * topk + 0] <= 1);
    EXPECT_TRUE(topk_idx[0 * topk + 1] >= 0 && topk_idx[0 * topk + 1] <= 1);
    EXPECT_TRUE(topk_idx[0 * topk + 0] != topk_idx[0 * topk + 1]);

    for (int t = 1; t < T; ++t) {
        for (int m = 0; m < topk; ++m) {
            EXPECT_TRUE(topk_idx[t * topk + m] >= 0 && topk_idx[t * topk + m] <= q_pos[t]);
        }
        for (int m = 1; m < topk; ++m) {
            float s_prev = scores[t * seq_len + topk_idx[t * topk + m - 1]];
            float s_cur = scores[t * seq_len + topk_idx[t * topk + m]];
            EXPECT_TRUE(s_prev >= s_cur - 1e-6f);
        }
    }
}

static void test_glm_loop_moe_noaux_tc_routing() {
    const int E = 16;
    const int K = 4;
    const float scale = 2.5f;
    std::vector<float> logits(static_cast<size_t>(E));
    std::vector<float> bias(static_cast<size_t>(E), 0.0f);
    for (int e = 0; e < E; ++e) {
        logits[e] = -1.0f + 0.15f * static_cast<float>(e);
    }
    bias[2] = 5.0f;

    std::vector<int32_t> ids(static_cast<size_t>(K), -1);
    std::vector<float> weights(static_cast<size_t>(K), 0.0f);
    ink::glm_loop_ref::moe_route_noaux_tc(
        logits.data(), bias.data(), ids.data(), weights.data(),
        1, E, K, 1, 1, true, scale);

    EXPECT_EQ(ids[0], 2);
    EXPECT_EQ(ids[1], 15);
    EXPECT_EQ(ids[2], 14);
    EXPECT_EQ(ids[3], 13);

    float w_sum = 0.0f;
    for (int k = 0; k < K; ++k) w_sum += weights[k];
    EXPECT_TRUE(std::abs(w_sum - scale) < 1e-5f);
    EXPECT_TRUE(weights[0] < weights[1]);

    ink::Tokenizer tok;
    ink::GlmLoopConfig cfg;
    tok.eos_id = cfg.eos_token_id;
    tok.set_extra_eos_ids(cfg.eos_token_ids);
    EXPECT_TRUE(tok.is_stop_token(154820));
    EXPECT_TRUE(tok.is_stop_token(154827));
    EXPECT_TRUE(tok.is_stop_token(154829));
    EXPECT_TRUE(!tok.is_stop_token(154821));

    auto mf = ink::detect_from_config_json(json::parse(R"({"model_type":"glm_loop","architectures":["GlmLoopForConditionalGeneration"]})"));
    EXPECT_TRUE(mf.family == ink::ModelFamily::GlmLoop);
}

static void test_glm_loop_exl3_padded_rows() {
    EXPECT_EQ(ink::glm_loop_resolve_exl3_padded_rows(576, 640, 0, 576), 640);
    EXPECT_EQ(ink::glm_loop_resolve_exl3_padded_rows(16384, 16384, 8192, 8192), 8192);
    EXPECT_EQ(ink::glm_loop_resolve_exl3_padded_rows(154880, 154880, 77440, 77440), 77440);

    bool threw_short = false;
    try {
        (void)ink::glm_loop_resolve_exl3_padded_rows(576, 512, 0, 576);
    } catch (const std::exception&) {
        threw_short = true;
    }
    EXPECT_TRUE(threw_short);

    bool threw_unaligned = false;
    try {
        (void)ink::glm_loop_resolve_exl3_padded_rows(576, 608, 0, 576);
    } catch (const std::exception&) {
        threw_unaligned = true;
    }
    EXPECT_TRUE(threw_unaligned);

    bool threw_sharded_padded = false;
    try {
        (void)ink::glm_loop_resolve_exl3_padded_rows(576, 640, 288, 288);
    } catch (const std::exception&) {
        threw_sharded_padded = true;
    }
    EXPECT_TRUE(threw_sharded_padded);
}
