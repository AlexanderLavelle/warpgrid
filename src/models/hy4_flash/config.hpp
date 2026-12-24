#pragma once
#include "json.hpp"
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

static constexpr int kHy4FlashDefaultIndexDim = 128;

/** Quantization format detected from Hy4.1-flash `config.json`. */
enum class Hy4FlashQuantMethod {
    None,
    CompressedTensors,
    Fitq2,
};

/** Configuration for HYV4FlashForConditionalGeneration (`model_type: hy_v4_flash`). */
struct Hy4FlashConfig {
    int vocab_size = 120832;
    int unpadded_vocab_size = 120832;
    int hidden_size = 3072;
    int num_hidden_layers = 42;
    float rms_norm_eps = 1e-5f;
    int max_position_embeddings = 1048576;
    bool tie_word_embeddings = false;
    bool enable_lm_head_fp32 = true;

    bool enable_ihc = true;
    int hc_mult = 4;
    float hc_magnitude = 2.0f;
    float hc_eps = 1e-6f;

    int num_attention_heads = 32;
    int num_key_value_heads = 32;
    int swa_num_attention_heads = 64;
    int q_lora_rank = 1024;
    int kv_lora_rank = 512;
    int qk_nope_head_dim = 192;
    int qk_rope_head_dim = 64;
    int qk_head_dim = 256;
    int v_head_dim = 256;
    int swa_qk_nope_head_dim = 192;
    int swa_qk_rope_head_dim = 64;
    int swa_v_head_dim = 256;
    bool attention_bias = false;
    bool gated_mla = true;
    std::string gating_type = "elementwise";
    bool learnable_sink = true;
    bool sandwich_norm = true;
    bool dsa_skip_attn_post_norm = false;
    bool qk_norm = true;
    int sliding_window = 512;
    int sliding_window_size = 512;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;

    float rope_theta_sparse = 10000000.0f;
    float rope_theta_swa = 10000.0f;
    bool mrope_interleaved = true;
    std::vector<int> mrope_section = {12, 10, 10};

    bool use_compressed_indexer = true;
    int compressed_indexer_compress_ratio = 4;
    int compressed_indexer_num_attention_heads = 16;
    int compressed_indexer_head_dim = 128;
    int compressed_indexer_group_topk = 512;
    int compressed_indexer_candidate_topk = 2048;
    bool compressed_indexer_skip_fine_select = true;
    std::string compressed_indexer_key_pooling = "gated";
    int index_topk = 2048;

    int first_k_dense_replace = 1;
    int intermediate_size = 13824;
    int moe_intermediate_size = 1536;
    int routed_expert_hidden_size = 1536;
    int n_routed_experts = 512;
    int n_shared_experts = 1;
    int num_experts_per_tok = 16;
    int n_group = 1;
    int topk_group = 1;
    bool norm_topk_prob = true;
    bool moe_router_use_sigmoid = true;
    bool moe_router_enable_expert_bias = true;
    float routed_scaling_factor = 3.998f;
    float swiglu_limit = 10.0f;

    std::vector<std::string> layer_types;
    std::vector<std::string> mlp_layer_types;

    std::vector<int> engram_layer_ids = {2, 12, 22, 32};
    int engram_max_ngram_size = 3;
    int engram_n_embed_per_ngram = 768;
    int engram_n_head_per_ngram = 8;
    int engram_pad_id = 120002;
    int engram_seed = 0;
    bool engram_fp8_embedding = false;
    std::map<int, std::vector<std::vector<int64_t>>> engram_layer_head_vocab_sizes;

    int bos_token_id = 120000;
    int pad_token_id = 120002;
    int eos_token_id = 120025;
    int image_token_id = 120120;
    int video_token_id = -1;

    Hy4FlashQuantMethod quant_method = Hy4FlashQuantMethod::None;
    int ct_fp8_block_rows = 128;
    int ct_fp8_block_cols = 128;
    int ct_int4_group_size = 128;
    std::string fitq2_manifest_file = "fitq_manifest.json";

    int dfly_num_hidden_layers = 0;
    int dfly_block_size = 8;
    int dfly_context_local_window = 512;
    int dfly_mask_token_id = 120002;
    int dfly_target_index_layer = 37;
    int dfly_target_index_topk = 2048;
    std::vector<int> dfly_target_kv_layers;
    bool dfly_enable_logit_correction = false;
    bool dfly_enable_confidence_head = false;
    bool dfly_has_own_lm_head = false;

    /** Returns true when 0-based decoder layer `layer_idx` is a sliding-window attention layer. */
    bool is_swa_layer(int layer_idx) const noexcept {
        if (layer_idx >= 0 && layer_idx < static_cast<int>(layer_types.size())) {
            return layer_types[static_cast<size_t>(layer_idx)] == "sliding_attention";
        }
        return !(layer_idx == 0 || layer_idx == 1 || (layer_idx > 1 && (layer_idx - 1) % 4 == 0));
    }

    /** Returns true when 0-based decoder layer `layer_idx` uses a dense FFN instead of LatentMoE. */
    bool is_dense_layer(int layer_idx) const noexcept {
        if (layer_idx >= 0 && layer_idx < static_cast<int>(mlp_layer_types.size())) {
            return mlp_layer_types[static_cast<size_t>(layer_idx)] == "dense";
        }
        return layer_idx < first_k_dense_replace;
    }

    /** Returns the number of attention heads for 0-based decoder layer `layer_idx`. */
    int heads_for_layer(int layer_idx) const noexcept {
        return is_swa_layer(layer_idx) ? swa_num_attention_heads : num_attention_heads;
    }

    /** Returns the RoPE base theta for 0-based decoder layer `layer_idx`. */
    float rope_theta_for_layer(int layer_idx) const noexcept {
        return is_swa_layer(layer_idx) ? rope_theta_swa : rope_theta_sparse;
    }

    /** Returns the attention softmax scale `1 / sqrt(qk_nope_head_dim + qk_rope_head_dim)`. */
    float attention_softmax_scale(int layer_idx) const noexcept {
        const int dim = is_swa_layer(layer_idx)
                            ? (swa_qk_nope_head_dim + swa_qk_rope_head_dim)
                            : (qk_nope_head_dim + qk_rope_head_dim);
        return 1.0f / std::sqrt(static_cast<float>(dim));
    }

    /** Returns the 0-based index into `engram_layer_ids` if layer `layer_idx` has Engram, else -1. */
    int engram_index_for_layer(int layer_idx) const noexcept {
        const int one_based = layer_idx + 1;
        for (size_t i = 0; i < engram_layer_ids.size(); ++i) {
            if (engram_layer_ids[i] == one_based) return static_cast<int>(i);
        }
        return -1;
    }

    /** Returns total number of Engram hash columns `(max_ngram_size - 1) * n_head_per_ngram`. */
    int engram_total_heads() const noexcept {
        return (engram_max_ngram_size > 1 ? (engram_max_ngram_size - 1) : 0) * engram_n_head_per_ngram;
    }

    /** Returns per-head embedding dimension `engram_n_embed_per_ngram / engram_n_head_per_ngram`. */
    int engram_head_dim() const noexcept {
        return engram_n_head_per_ngram > 0 ? (engram_n_embed_per_ngram / engram_n_head_per_ngram) : 0;
    }

    /** Validates structural invariants of the Hy4.1-flash configuration. */
    void validate() const {
        if (num_hidden_layers <= 0) throw std::invalid_argument("Hy4Flash: num_hidden_layers must be > 0");
        if (hidden_size <= 0) throw std::invalid_argument("Hy4Flash: hidden_size must be > 0");
        if (vocab_size <= 0) throw std::invalid_argument("Hy4Flash: vocab_size must be > 0");
        if (kv_lora_rank != 512 || qk_rope_head_dim != 64) {
            throw std::invalid_argument("Hy4Flash: requires kv_lora_rank=512 and qk_rope_head_dim=64");
        }
        if (enable_ihc && hc_mult < 1) throw std::invalid_argument("Hy4Flash: hc_mult must be >= 1");
        if (num_attention_heads <= 0 || swa_num_attention_heads <= 0) {
            throw std::invalid_argument("Hy4Flash: attention head counts must be > 0");
        }
        if (!layer_types.empty() && static_cast<int>(layer_types.size()) != num_hidden_layers) {
            throw std::invalid_argument("Hy4Flash: layer_types length must equal num_hidden_layers");
        }
        if (!mlp_layer_types.empty() && static_cast<int>(mlp_layer_types.size()) != num_hidden_layers) {
            throw std::invalid_argument("Hy4Flash: mlp_layer_types length must equal num_hidden_layers");
        }
        if (compressed_indexer_compress_ratio != 2 && compressed_indexer_compress_ratio != 4 &&
            compressed_indexer_compress_ratio != 8 && compressed_indexer_compress_ratio != 16) {
            throw std::invalid_argument("Hy4Flash: compressed_indexer_compress_ratio must be 2/4/8/16");
        }
        if (compressed_indexer_group_topk < 2) {
            throw std::invalid_argument("Hy4Flash: compressed_indexer_group_topk must be >= 2");
        }
        if (compressed_indexer_head_dim != kHy4FlashDefaultIndexDim) {
            throw std::invalid_argument("Hy4Flash: compressed_indexer_head_dim must be 128");
        }
        if (num_experts_per_tok < 1 || num_experts_per_tok > n_routed_experts) {
            throw std::invalid_argument("Hy4Flash: num_experts_per_tok out of range");
        }
        if (routed_expert_hidden_size <= 0) {
            throw std::invalid_argument("Hy4Flash: routed_expert_hidden_size must be > 0");
        }
        if (!engram_layer_ids.empty()) {
            if (!enable_ihc) throw std::invalid_argument("Hy4Flash: Engram requires enable_ihc=true");
            if (engram_max_ngram_size < 2 || engram_n_head_per_ngram < 1 ||
                (engram_n_embed_per_ngram % engram_n_head_per_ngram) != 0) {
                throw std::invalid_argument("Hy4Flash: invalid Engram n-gram / head dimensions");
            }
            for (int lid : engram_layer_ids) {
                if (lid < 1 || lid > num_hidden_layers) {
                    throw std::invalid_argument("Hy4Flash: engram_layer_ids must be 1-based layer indices");
                }
            }
        }
    }

    /** Returns true if a parsed JSON root describes a `hy_v4_flash` checkpoint. */
    static bool is_hy4_flash_json(const json::Value& root) {
        if (!root.is_object()) return false;
        auto check_mt = [](const json::Value& obj) -> bool {
            if (!obj.is_object()) return false;
            if (obj.contains("model_type") && obj["model_type"].is_string()) {
                const std::string mt = obj["model_type"].as_str();
                if (mt == "hy_v4_flash" || mt == "hy_v4_flash_vl") return true;
            }
            if (obj.contains("architectures") && obj["architectures"].is_array()) {
                for (const auto& a : obj["architectures"].arr) {
                    if (a.is_string()) {
                        const std::string s = a.as_str();
                        if (s == "HYV4FlashForConditionalGeneration" ||
                            s == "HYV4FlashVLForConditionalGeneration" ||
                            s == "HYV4FlashForCausalLM") {
                            return true;
                        }
                    }
                }
            }
            return false;
        };
        if (check_mt(root)) return true;
        if (root.contains("text_config") && check_mt(root["text_config"])) return true;
        return false;
    }

    /** Returns true if `model_dir/config.json` describes a `hy_v4_flash` checkpoint. */
    static bool is_hy4_flash_model_dir(const std::string& model_dir) {
        const std::filesystem::path cfg_path = std::filesystem::path(model_dir) / "config.json";
        std::error_code ec;
        if (!std::filesystem::is_regular_file(cfg_path, ec) || ec) return false;
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        try {
            return is_hy4_flash_json(json::parse(ss.str()));
        } catch (...) {
            return false;
        }
    }

    /** Parses a `Hy4FlashConfig` from a HuggingFace `config.json` root object. */
    static Hy4FlashConfig parse_json(const json::Value& root) {
        Hy4FlashConfig cfg;
        const json::Value& tc = (root.contains("text_config") && root["text_config"].is_object())
                                    ? root["text_config"]
                                    : root;

        auto get_int = [](const json::Value& o, const char* k, int def) -> int {
            return (o.contains(k) && o[k].is_number()) ? static_cast<int>(o[k].as_int()) : def;
        };
        auto get_float = [](const json::Value& o, const char* k, float def) -> float {
            return (o.contains(k) && o[k].is_number()) ? static_cast<float>(o[k].as_double()) : def;
        };
        auto get_bool = [](const json::Value& o, const char* k, bool def) -> bool {
            return (o.contains(k) && o[k].is_bool()) ? o[k].as_bool() : def;
        };
        auto get_str = [](const json::Value& o, const char* k, const std::string& def) -> std::string {
            return (o.contains(k) && o[k].is_string()) ? o[k].as_str() : def;
        };

        cfg.vocab_size = get_int(tc, "vocab_size", cfg.vocab_size);
        cfg.unpadded_vocab_size = cfg.vocab_size;
        cfg.hidden_size = get_int(tc, "hidden_size", cfg.hidden_size);
        cfg.num_hidden_layers = get_int(tc, "num_hidden_layers", cfg.num_hidden_layers);
        cfg.rms_norm_eps = get_float(tc, "rms_norm_eps", cfg.rms_norm_eps);
        cfg.max_position_embeddings = get_int(tc, "max_position_embeddings", cfg.max_position_embeddings);
        cfg.tie_word_embeddings = get_bool(tc, "tie_word_embeddings", cfg.tie_word_embeddings);
        cfg.enable_lm_head_fp32 = get_bool(tc, "enable_lm_head_fp32", cfg.enable_lm_head_fp32);

        cfg.enable_ihc = get_bool(tc, "enable_ihc", cfg.enable_ihc);
        cfg.hc_mult = get_int(tc, "hc_mult", cfg.hc_mult);
        cfg.hc_magnitude = get_float(tc, "hc_magnitude", cfg.hc_magnitude);
        cfg.hc_eps = get_float(tc, "hc_eps", cfg.hc_eps);

        cfg.num_attention_heads = get_int(tc, "num_attention_heads", cfg.num_attention_heads);
        cfg.num_key_value_heads = get_int(tc, "num_key_value_heads", cfg.num_attention_heads);
        cfg.swa_num_attention_heads = get_int(tc, "swa_num_attention_heads", cfg.num_attention_heads);
        cfg.q_lora_rank = get_int(tc, "q_lora_rank", cfg.q_lora_rank);
        cfg.kv_lora_rank = get_int(tc, "kv_lora_rank", cfg.kv_lora_rank);
        cfg.qk_nope_head_dim = get_int(tc, "qk_nope_head_dim", cfg.qk_nope_head_dim);
        cfg.qk_rope_head_dim = get_int(tc, "qk_rope_head_dim", cfg.qk_rope_head_dim);
        cfg.qk_head_dim = get_int(tc, "qk_head_dim", cfg.qk_nope_head_dim + cfg.qk_rope_head_dim);
        cfg.v_head_dim = get_int(tc, "v_head_dim", cfg.v_head_dim);
        cfg.swa_qk_nope_head_dim = get_int(tc, "swa_qk_nope_head_dim", cfg.qk_nope_head_dim);
        cfg.swa_qk_rope_head_dim = get_int(tc, "swa_qk_rope_head_dim", cfg.qk_rope_head_dim);
        cfg.swa_v_head_dim = get_int(tc, "swa_v_head_dim", cfg.v_head_dim);
        cfg.attention_bias = get_bool(tc, "attention_bias", cfg.attention_bias);
        cfg.gated_mla = get_bool(tc, "gated_mla", cfg.gated_mla);
        cfg.gating_type = get_str(tc, "gating_type", cfg.gating_type);
        cfg.learnable_sink = get_bool(tc, "learnable_sink", cfg.learnable_sink);
        cfg.sandwich_norm = get_bool(tc, "sandwich_norm", cfg.sandwich_norm);
        cfg.dsa_skip_attn_post_norm = get_bool(tc, "dsa_skip_attn_post_norm", cfg.dsa_skip_attn_post_norm);
        cfg.qk_norm = get_bool(tc, "qk_norm", cfg.qk_norm);
        cfg.sliding_window = get_int(tc, "sliding_window", cfg.sliding_window);
        cfg.sliding_window_size = cfg.sliding_window;

        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            const auto& rp = tc["rope_parameters"];
            auto parse_rope_sub = [&](const json::Value& sub, float& theta_out) {
                if (!sub.is_object()) return;
                if (sub.contains("rope_theta") && sub["rope_theta"].is_number()) {
                    theta_out = static_cast<float>(sub["rope_theta"].as_double());
                }
                if (sub.contains("mrope_interleaved") && sub["mrope_interleaved"].is_bool()) {
                    cfg.mrope_interleaved = sub["mrope_interleaved"].as_bool();
                }
                if (sub.contains("mrope_section") && sub["mrope_section"].is_array()) {
                    cfg.mrope_section.clear();
                    for (const auto& v : sub["mrope_section"].arr) {
                        if (v.is_number()) cfg.mrope_section.push_back(static_cast<int>(v.as_int()));
                    }
                }
            };
            if (rp.contains("sliding_attention")) parse_rope_sub(rp["sliding_attention"], cfg.rope_theta_swa);
            if (rp.contains("deepseek_sparse_attention")) parse_rope_sub(rp["deepseek_sparse_attention"], cfg.rope_theta_sparse);
            if (rp.contains("indexed_attention")) parse_rope_sub(rp["indexed_attention"], cfg.rope_theta_sparse);
            if (rp.contains("sparse_attention")) parse_rope_sub(rp["sparse_attention"], cfg.rope_theta_sparse);
            if (rp.contains("rope_theta") && rp["rope_theta"].is_number()) {
                cfg.rope_theta_sparse = static_cast<float>(rp["rope_theta"].as_double());
                cfg.rope_theta_swa = cfg.rope_theta_sparse;
            }
        }

        cfg.use_compressed_indexer = get_bool(tc, "use_compressed_indexer", cfg.use_compressed_indexer);
        cfg.compressed_indexer_compress_ratio = get_int(tc, "compressed_indexer_compress_ratio", cfg.compressed_indexer_compress_ratio);
        cfg.compressed_indexer_num_attention_heads = get_int(tc, "compressed_indexer_num_attention_heads",
            get_int(tc, "index_n_heads", cfg.compressed_indexer_num_attention_heads));
        cfg.compressed_indexer_head_dim = get_int(tc, "compressed_indexer_head_dim",
            get_int(tc, "index_head_dim", cfg.compressed_indexer_head_dim));
        cfg.compressed_indexer_group_topk = get_int(tc, "compressed_indexer_group_topk", cfg.compressed_indexer_group_topk);
        cfg.compressed_indexer_candidate_topk = get_int(tc, "compressed_indexer_candidate_topk", cfg.compressed_indexer_candidate_topk);
        cfg.compressed_indexer_skip_fine_select = get_bool(tc, "compressed_indexer_skip_fine_select", cfg.compressed_indexer_skip_fine_select);
        cfg.compressed_indexer_key_pooling = get_str(tc, "compressed_indexer_key_pooling", cfg.compressed_indexer_key_pooling);
        cfg.index_topk = get_int(tc, "index_topk", cfg.compressed_indexer_candidate_topk);

        cfg.first_k_dense_replace = get_int(tc, "first_k_dense_replace", cfg.first_k_dense_replace);
        cfg.intermediate_size = get_int(tc, "intermediate_size", cfg.intermediate_size);
        cfg.moe_intermediate_size = get_int(tc, "moe_intermediate_size", cfg.moe_intermediate_size);
        cfg.routed_expert_hidden_size = get_int(tc, "routed_expert_hidden_size", cfg.hidden_size);
        cfg.n_routed_experts = get_int(tc, "n_routed_experts", cfg.n_routed_experts);
        cfg.n_shared_experts = get_int(tc, "n_shared_experts", cfg.n_shared_experts);
        cfg.num_experts_per_tok = get_int(tc, "num_experts_per_tok", cfg.num_experts_per_tok);
        cfg.n_group = get_int(tc, "n_group", cfg.n_group);
        cfg.topk_group = get_int(tc, "topk_group", cfg.topk_group);
        cfg.norm_topk_prob = get_bool(tc, "norm_topk_prob", cfg.norm_topk_prob);
        cfg.moe_router_use_sigmoid = get_bool(tc, "moe_router_use_sigmoid", cfg.moe_router_use_sigmoid);
        cfg.moe_router_enable_expert_bias = get_bool(tc, "moe_router_enable_expert_bias", cfg.moe_router_enable_expert_bias);
        cfg.routed_scaling_factor = get_float(tc, "routed_scaling_factor", cfg.routed_scaling_factor);
        cfg.swiglu_limit = get_float(tc, "swiglu_limit", cfg.swiglu_limit);

        if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
            cfg.layer_types.clear();
            for (const auto& v : tc["layer_types"].arr) {
                if (v.is_string()) cfg.layer_types.push_back(v.as_str());
            }
        }
        if (tc.contains("mlp_layer_types") && tc["mlp_layer_types"].is_array()) {
            cfg.mlp_layer_types.clear();
            for (const auto& v : tc["mlp_layer_types"].arr) {
                if (v.is_string()) cfg.mlp_layer_types.push_back(v.as_str());
            }
        }

        if (tc.contains("engram_layer_ids")) {
            cfg.engram_layer_ids.clear();
            if (tc["engram_layer_ids"].is_array()) {
                for (const auto& v : tc["engram_layer_ids"].arr) {
                    if (v.is_number()) cfg.engram_layer_ids.push_back(static_cast<int>(v.as_int()));
                }
            }
        }
        cfg.engram_max_ngram_size = get_int(tc, "engram_max_ngram_size", cfg.engram_max_ngram_size);
        cfg.engram_n_embed_per_ngram = get_int(tc, "engram_n_embed_per_ngram", cfg.engram_n_embed_per_ngram);
        cfg.engram_n_head_per_ngram = get_int(tc, "engram_n_head_per_ngram", cfg.engram_n_head_per_ngram);
        cfg.engram_pad_id = get_int(tc, "engram_pad_id", cfg.engram_pad_id);
        cfg.engram_seed = get_int(tc, "engram_seed", cfg.engram_seed);
        cfg.engram_fp8_embedding = get_bool(tc, "engram_fp8_embedding", cfg.engram_fp8_embedding);
        if (tc.contains("engram_layer_head_vocab_sizes") && tc["engram_layer_head_vocab_sizes"].is_object()) {
            cfg.engram_layer_head_vocab_sizes.clear();
            for (const auto& kv : tc["engram_layer_head_vocab_sizes"].obj) {
                int lid = std::stoi(kv.first);
                std::vector<std::vector<int64_t>> orders;
                if (kv.second.is_array()) {
                    for (const auto& order_val : kv.second.arr) {
                        std::vector<int64_t> primes;
                        if (order_val.is_array()) {
                            for (const auto& p : order_val.arr) {
                                if (p.is_number()) primes.push_back(p.as_i64());
                            }
                        }
                        orders.push_back(std::move(primes));
                    }
                }
                cfg.engram_layer_head_vocab_sizes[lid] = std::move(orders);
            }
        }

        cfg.bos_token_id = get_int(tc, "bos_token_id", cfg.bos_token_id);
        cfg.pad_token_id = get_int(tc, "pad_token_id", cfg.pad_token_id);
        cfg.eos_token_id = get_int(tc, "eos_token_id", cfg.eos_token_id);
        cfg.image_token_id = get_int(root, "image_token_id", cfg.image_token_id);
        cfg.video_token_id = get_int(root, "video_token_id", cfg.video_token_id);

        const json::Value* qc = nullptr;
        if (root.contains("quantization_config") && root["quantization_config"].is_object()) {
            qc = &root["quantization_config"];
        } else if (tc.contains("quantization_config") && tc["quantization_config"].is_object()) {
            qc = &tc["quantization_config"];
        }
        if (qc != nullptr) {
            const std::string qm = get_str(*qc, "quant_method", "");
            if (qm == "compressed-tensors") {
                cfg.quant_method = Hy4FlashQuantMethod::CompressedTensors;
                if (qc->contains("config_groups") && (*qc)["config_groups"].is_object()) {
                    const auto& cg = (*qc)["config_groups"];
                    if (cg.contains("linear_fp8") && cg["linear_fp8"].is_object()) {
                        const auto& lf = cg["linear_fp8"];
                        if (lf.contains("weights") && lf["weights"].is_object() &&
                            lf["weights"].contains("block_structure") && lf["weights"]["block_structure"].is_array()) {
                            const auto& bs = lf["weights"]["block_structure"].arr;
                            if (bs.size() >= 2 && bs[0].is_number() && bs[1].is_number()) {
                                cfg.ct_fp8_block_rows = static_cast<int>(bs[0].as_int());
                                cfg.ct_fp8_block_cols = static_cast<int>(bs[1].as_int());
                            }
                        }
                    }
                    if (cg.contains("moe_int4") && cg["moe_int4"].is_object()) {
                        const auto& mi = cg["moe_int4"];
                        if (mi.contains("weights") && mi["weights"].is_object()) {
                            cfg.ct_int4_group_size = get_int(mi["weights"], "group_size", cfg.ct_int4_group_size);
                        }
                    }
                }
            } else if (qm == "fitq") {
                cfg.quant_method = Hy4FlashQuantMethod::Fitq2;
                cfg.fitq2_manifest_file = get_str(*qc, "manifest", cfg.fitq2_manifest_file);
            }
        }

        cfg.dfly_num_hidden_layers = get_int(root, "dfly_num_hidden_layers", cfg.dfly_num_hidden_layers);
        cfg.dfly_block_size = get_int(root, "dfly_block_size", cfg.dfly_block_size);
        cfg.dfly_context_local_window = get_int(root, "dfly_context_local_window", cfg.dfly_context_local_window);
        cfg.dfly_mask_token_id = get_int(root, "dfly_mask_token_id", cfg.dfly_mask_token_id);
        cfg.dfly_target_index_layer = get_int(root, "dfly_target_index_layer", cfg.dfly_target_index_layer);
        cfg.dfly_target_index_topk = get_int(root, "dfly_target_index_topk", cfg.dfly_target_index_topk);
        cfg.dfly_enable_logit_correction = get_bool(root, "dfly_enable_logit_correction", cfg.dfly_enable_logit_correction);
        cfg.dfly_enable_confidence_head = get_bool(root, "dfly_enable_confidence_head", cfg.dfly_enable_confidence_head);
        cfg.dfly_has_own_lm_head = get_bool(root, "dfly_has_own_lm_head", cfg.dfly_has_own_lm_head);
        if (root.contains("dfly_target_kv_layers") && root["dfly_target_kv_layers"].is_array()) {
            cfg.dfly_target_kv_layers.clear();
            for (const auto& v : root["dfly_target_kv_layers"].arr) {
                if (v.is_number()) cfg.dfly_target_kv_layers.push_back(static_cast<int>(v.as_int()));
            }
        }

        return cfg;
    }

    /** Loads and validates `Hy4FlashConfig` from `model_dir/config.json`. */
    static Hy4FlashConfig load(const std::string& model_dir) {
        const std::filesystem::path cfg_path = std::filesystem::path(model_dir) / "config.json";
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) throw std::runtime_error("Hy4Flash: cannot open " + cfg_path.string());
        std::ostringstream ss;
        ss << f.rdbuf();
        Hy4FlashConfig cfg = parse_json(json::parse(ss.str()));
        cfg.validate();
        return cfg;
    }
};

}
