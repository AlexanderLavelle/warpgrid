static void test_hy4_flash_config_parsing_int4_and_fitq2() {
    const std::string int4_json = R"({
      "architectures": ["HYV4FlashForConditionalGeneration"],
      "model_type": "hy_v4_flash",
      "dfly_num_hidden_layers": 5,
      "dfly_block_size": 8,
      "dfly_target_index_layer": 37,
      "dfly_target_kv_layers": [29, 33, 37, 41, 41],
      "dfly_enable_logit_correction": true,
      "dfly_enable_confidence_head": true,
      "quantization_config": {
        "quant_method": "compressed-tensors",
        "format": "mixed-precision",
        "config_groups": {
          "linear_fp8": {
            "weights": {"num_bits": 8, "type": "float", "strategy": "block", "block_structure": [128, 128]}
          },
          "moe_int4": {
            "weights": {"num_bits": 4, "type": "int", "strategy": "group", "group_size": 128}
          }
        }
      },
      "text_config": {
        "model_type": "hy_v4_flash",
        "vocab_size": 120832,
        "hidden_size": 3072,
        "num_hidden_layers": 42,
        "num_attention_heads": 32,
        "swa_num_attention_heads": 64,
        "q_lora_rank": 1024,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "v_head_dim": 256,
        "enable_ihc": true,
        "hc_mult": 4,
        "hc_magnitude": 2.0,
        "hc_eps": 1e-6,
        "sliding_window": 512,
        "intermediate_size": 13824,
        "moe_intermediate_size": 1536,
        "routed_expert_hidden_size": 1536,
        "n_routed_experts": 512,
        "n_shared_experts": 1,
        "num_experts_per_tok": 16,
        "routed_scaling_factor": 3.998,
        "swiglu_limit": 10.0,
        "compressed_indexer_compress_ratio": 4,
        "compressed_indexer_group_topk": 512,
        "compressed_indexer_candidate_topk": 2048,
        "compressed_indexer_head_dim": 128,
        "compressed_indexer_num_attention_heads": 16,
        "engram_layer_ids": [2, 12, 22, 32],
        "engram_max_ngram_size": 3,
        "engram_n_embed_per_ngram": 768,
        "engram_n_head_per_ngram": 8,
        "engram_pad_id": 120002,
        "rope_parameters": {
          "sliding_attention": {"rope_theta": 10000, "mrope_interleaved": true, "mrope_section": [12, 10, 10]},
          "deepseek_sparse_attention": {"rope_theta": 10000000, "mrope_interleaved": true, "mrope_section": [12, 10, 10]}
        }
      }
    })";
    auto root = json::parse(int4_json);
    assert(ink::Hy4FlashConfig::is_hy4_flash_json(root));
    auto cfg = ink::Hy4FlashConfig::parse_json(root);
    cfg.validate();
    assert(cfg.vocab_size == 120832);
    assert(cfg.hidden_size == 3072);
    assert(cfg.num_hidden_layers == 42);
    assert(cfg.quant_method == ink::Hy4FlashQuantMethod::CompressedTensors);
    assert(cfg.ct_fp8_block_rows == 128 && cfg.ct_fp8_block_cols == 128);
    assert(cfg.ct_int4_group_size == 128);
    assert(cfg.dfly_num_hidden_layers == 5);
    assert(cfg.dfly_target_kv_layers.size() == 5);
    assert(cfg.rope_theta_sparse == 10000000.0f);
    assert(cfg.rope_theta_swa == 10000.0f);
    assert(!cfg.is_swa_layer(0) && !cfg.is_swa_layer(1) && cfg.is_swa_layer(2) && !cfg.is_swa_layer(5));
    assert(cfg.heads_for_layer(0) == 32 && cfg.heads_for_layer(2) == 64);
    assert(cfg.is_dense_layer(0) && !cfg.is_dense_layer(1));
    assert(cfg.engram_index_for_layer(1) == 0);
    assert(cfg.engram_index_for_layer(11) == 1);
    assert(cfg.engram_index_for_layer(0) == -1);
    assert(cfg.engram_total_heads() == 16 && cfg.engram_head_dim() == 96);

    auto info = ink::detect_from_config_json(root);
    assert(info.family == ink::ModelFamily::Hy4Flash);

    const std::string fitq2_json = R"({
      "architectures": ["HYV4FlashForConditionalGeneration"],
      "model_type": "hy_v4_flash",
      "quantization_config": {"quant_method": "fitq", "version": "2.0-dev", "manifest": "fitq_manifest.json"},
      "text_config": {"model_type": "hy_v4_flash", "hidden_size": 3072, "num_hidden_layers": 42}
    })";
    auto cfg_f2 = ink::Hy4FlashConfig::parse_json(json::parse(fitq2_json));
    cfg_f2.validate();
    assert(cfg_f2.quant_method == ink::Hy4FlashQuantMethod::Fitq2);
    assert(cfg_f2.fitq2_manifest_file == "fitq_manifest.json");
}

static void test_hy4_flash_ihc_pre_post_head() {
    const int T = 2, hc = 4, H = 8;
    std::vector<float> x(T * hc * H);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.1f * static_cast<float>((static_cast<int>(i) % 7) - 3);
    std::vector<float> hc_fn(2 * hc * hc * H, 0.0f);
    for (int m = 0; m < 2 * hc; ++m) hc_fn[m * hc * H + m] = 0.25f;
    float hc_scale[2] = {0.01f, 0.01f};
    std::vector<float> hc_base(2 * hc, 0.0f);
    for (int c = 0; c < hc; ++c) hc_base[c] = -std::log(static_cast<float>(hc - 1));

    std::vector<float> y(T * H, 0.0f);
    std::vector<float> post(T * hc, 0.0f);
    ink::hy4_flash_ref::ihc_pre(x.data(), hc_fn.data(), hc_scale, hc_base.data(), y.data(), post.data(), T, hc, H);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < hc; ++c) {
            assert(post[t * hc + c] > 0.5f && post[t * hc + c] < 1.5f);
        }
    }

    std::vector<float> residual = x;
    std::vector<float> sub_out(T * H, 0.5f);
    ink::hy4_flash_ref::ihc_post(sub_out.data(), post.data(), residual.data(), T, hc, H);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < hc; ++c) {
            for (int d = 0; d < H; ++d) {
                const float expected = x[(t * hc + c) * H + d] + post[t * hc + c] * 0.5f;
                assert(std::abs(residual[(t * hc + c) * H + d] - expected) < 1e-5f);
            }
        }
    }

    std::vector<float> head_fn(hc * hc * H, 0.0f);
    std::vector<float> head_base(hc, -std::log(3.0f));
    std::vector<float> merged(T * H, 0.0f);
    ink::hy4_flash_ref::ihc_head(residual.data(), head_fn.data(), 0.01f, head_base.data(), merged.data(), T, hc, H);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < H; ++d) {
            float avg = 0.0f;
            for (int c = 0; c < hc; ++c) avg += (0.25f + 1e-6f) * residual[(t * hc + c) * H + d];
            assert(std::abs(merged[t * H + d] - avg) < 1e-4f);
        }
    }
}

static void test_hy4_flash_indexpool_gated_pooling() {
    const int R = 4, D = 8;
    std::vector<float> vg(R * 2 * D, 0.0f);
    std::vector<float> ape(R * D, 0.0f);
    std::vector<float> norm_w(D, 1.0f);
    for (int r = 0; r < R; ++r) {
        for (int d = 0; d < D; ++d) {
            vg[r * 2 * D + d] = static_cast<float>(r + 1);
            vg[r * 2 * D + D + d] = (r == 2) ? 20.0f : 0.0f;
        }
    }
    std::vector<float> out(D, 0.0f);
    ink::hy4_flash_ref::indexpool_gated_pool(vg.data(), ape.data(), norm_w.data(), out.data(), R, D, 1e-5f);
    for (int d = 0; d < D; ++d) {
        assert(std::abs(out[d] - 1.0f) < 1e-4f);
    }
}

static void test_hy4_flash_latent_moe_routing_and_clamped_swiglu() {
    const int T = 1, E = 8, K = 2;
    std::vector<float> logits = {-1.0f, 2.0f, 0.5f, -0.5f, 1.5f, 0.0f, -2.0f, 0.2f};
    std::vector<float> bias = {0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f};
    std::vector<int32_t> ids(K);
    std::vector<float> wts(K);
    ink::hy4_flash_ref::latent_moe_route(logits.data(), bias.data(), ids.data(), wts.data(), T, E, K, 3.998f, true);
    assert(ids[0] == 4 || ids[0] == 1);
    assert((ids[0] == 4 && ids[1] == 1) || (ids[0] == 1 && ids[1] == 4));
    assert(std::abs((wts[0] + wts[1]) - 3.998f) < 1e-4f);

    const float clamped = ink::hy4_flash_ref::clamped_swiglu(25.0f, 25.0f, 10.0f);
    const float expected = (10.0f / (1.0f + std::exp(-10.0f))) * 10.0f;
    assert(std::abs(clamped - expected) < 1e-4f);
    const float neg_clamped = ink::hy4_flash_ref::clamped_swiglu(2.0f, -25.0f, 10.0f);
    const float neg_expected = (2.0f / (1.0f + std::exp(-2.0f))) * (-10.0f);
    assert(std::abs(neg_clamped - neg_expected) < 1e-4f);
}

static void test_hy4_flash_engram_hash_and_tp_partition() {
    auto mults = ink::hy4_flash_ref::compute_engram_multipliers(0, 2, 3, 120818);
    assert(mults.size() == 3);
    assert(mults[0] == 62749575316035LL);
    assert(mults[1] == 30426722171175LL);
    assert(mults[2] == 18574837598557LL);

    const std::vector<int32_t> token_map = {10, 20, 30, 40, 50};
    const std::vector<int32_t> input_ids = {1, 2, 4, 3};
    const std::vector<int64_t> primes = {97, 101, 103, 107};
    const std::vector<int64_t> offsets = {0, 97, 198, 301};
    std::vector<int32_t> buckets(4 * 4, 0);
    ink::hy4_flash_ref::compute_engram_hashes_seq(
        input_ids.data(), 4, token_map.data(), 5, 50, 4,
        mults.data(), primes.data(), offsets.data(), 3, 2, buckets.data());
    for (int c = 0; c < 4; ++c) {
        assert(buckets[0 * 4 + c] >= offsets[c] && buckets[0 * 4 + c] < offsets[c] + primes[c]);
        assert(buckets[2 * 4 + c] == -1);
        assert(buckets[3 * 4 + c] >= offsets[c] && buckets[3 * 4 + c] < offsets[c] + primes[c]);
    }

    auto r0 = ink::hy4_flash_ref::engram_head_range(primes, 2, 0);
    auto r1 = ink::hy4_flash_ref::engram_head_range(primes, 2, 1);
    assert(r0.first == 0 && r0.second == 2);
    assert(r1.first == 2 && r1.second == 4);
}

static void test_hy4_flash_compressed_tensors_dequant() {
    const int N = 2, K = 128;
    std::vector<uint32_t> packed(N * (K / 8), 0u);
    for (int r = 0; r < N; ++r) {
        for (int w = 0; w < K / 8; ++w) {
            uint32_t word = 0u;
            for (int i = 0; i < 8; ++i) {
                const uint32_t u4 = static_cast<uint32_t>((r + i) & 0xF);
                word |= (u4 << (4 * i));
            }
            packed[r * (K / 8) + w] = word;
        }
    }
    std::vector<float> scales = {0.25f, 0.5f};
    std::vector<float> deq(N * K, 0.0f);
    ink::hy4_flash_ref::dequant_ct_int4_group(packed.data(), scales.data(), deq.data(), N, K, 128);
    for (int r = 0; r < N; ++r) {
        for (int c = 0; c < K; ++c) {
            const int q = ((r + (c % 8)) & 0xF) - 8;
            assert(std::abs(deq[r * K + c] - static_cast<float>(q) * scales[r]) < 1e-6f);
        }
    }

    const uint8_t fp8_one = 0x38u;
    const uint8_t fp8_neg_two = 0xC0u;
    assert(std::abs(ink::hy4_flash_ref::fp8_e4m3fn_to_f32(fp8_one) - 1.0f) < 1e-6f);
    assert(std::abs(ink::hy4_flash_ref::fp8_e4m3fn_to_f32(fp8_neg_two) - (-2.0f)) < 1e-6f);
    std::vector<uint8_t> w_fp8(2 * 128, fp8_one);
    w_fp8[128] = fp8_neg_two;
    std::vector<float> fp8_scales = {0.5f};
    std::vector<float> fp8_out(2 * 128, 0.0f);
    ink::hy4_flash_ref::dequant_fp8_block128(w_fp8.data(), fp8_scales.data(), fp8_out.data(), 2, 128, 128, 128);
    assert(std::abs(fp8_out[0] - 0.5f) < 1e-6f);
    assert(std::abs(fp8_out[128] - (-1.0f)) < 1e-6f);

    auto desc = ink::ct_int4::CtInt4TensorDesc::from_shapes({2, 16}, {2, 1}, 128);
    assert(desc.rows == 2 && desc.cols == 128 && desc.packed_bytes() == 128u && desc.scale_bf16_bytes() == 4u);
    auto bank = ink::ct_int4::CtInt4ExpertBankDesc::from_shapes({512, 3072, 192}, {512, 3072, 12}, 128);
    assert(bank.num_experts == 512 && bank.per_expert.cols == 1536);

    std::vector<float> orig(2 * 128);
    for (size_t i = 0; i < orig.size(); ++i) orig[i] = static_cast<float>((static_cast<int>(i) % 15) - 7) * 0.125f;
    std::vector<uint32_t> rt_packed;
    std::vector<float> rt_scales;
    ink::ct_int4::pack_matrix_symmetric_int4(orig.data(), 2, 128, 128, rt_packed, rt_scales);
    std::vector<float> rt_deq(2 * 128, 0.0f);
    ink::ct_int4::dequant_matrix_f32(rt_packed.data(), rt_scales.data(), rt_deq.data(), 2, 128, 128);
    for (size_t i = 0; i < orig.size(); ++i) {
        assert(std::abs(rt_deq[i] - orig[i]) < 1e-5f);
    }

    bool threw = false;
    try {
        (void)ink::ct_int4::CtInt4TensorDesc::from_shapes({2, 15}, {2, 1}, 128);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}
