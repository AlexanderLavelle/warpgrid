#pragma once
#include "json.hpp"
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ink {

static constexpr int kGlmLoopRequiredIndexTopk = 2048;
static constexpr int kGlmLoopWindowGranularity = 128;

/** Frozen effective-slot layout derived from GLM-5.4 LoopLM configuration fields. */
struct GlmLoopLayout {
    int prelude_layers = 0;
    int loop_layers = 0;
    int cycles = 0;
    int coda_layers = 0;
    int physical_layers = 0;
    int effective_layers = 0;
    int first_cycle_start = 0;
    int first_coda_slot = 0;
    std::vector<int> cycle_starts;
    std::vector<int> effective_to_physical;
    std::vector<std::pair<int, int>> alias_pairs;
    std::vector<int> region_boundaries;
    std::string index_topk_pattern;
    std::vector<int> topk_source_slot;

    /** Returns the exclusive end slot of cycle 0 (`P + L`). */
    int first_loop_end() const noexcept { return first_cycle_start + loop_layers; }

    /** Returns the slot shift applied to coda physical layers (`(K - 1) * L`). */
    int coda_shift() const noexcept { return (cycles - 1) * loop_layers; }

    /** Returns true when `slot` belongs to cycle 0 (`P <= slot < P + L`). */
    bool is_cycle0_slot(int slot) const noexcept {
        return slot >= first_cycle_start && slot < first_loop_end();
    }

    /** Returns true when `slot` belongs to loop cycle >= 1 (`P + L <= slot < P + K * L`). */
    bool is_later_cycle_slot(int slot) const noexcept {
        return slot >= first_loop_end() && slot < first_coda_slot;
    }

    /** Returns the 0-based loop cycle index for a loop slot. */
    int cycle_index(int slot) const noexcept {
        return (slot - first_cycle_start) / loop_layers;
    }

    /** Returns the paired cycle-0 slot for a later-cycle slot, or `slot` otherwise. */
    int paired_cycle0_slot(int slot) const noexcept {
        if (!is_later_cycle_slot(slot)) return slot;
        return first_cycle_start + ((slot - first_cycle_start) % loop_layers);
    }

    /** Returns true when `slot` starts a loop cycle or the coda region. */
    bool is_region_boundary(int slot) const noexcept {
        for (int b : region_boundaries) {
            if (b == slot) return true;
        }
        return false;
    }

    /** Returns true when `slot` executes a full DSA indexer rather than reusing Top-K. */
    bool is_full_indexer_slot(int slot) const noexcept {
        return slot >= 0 &&
               slot < static_cast<int>(index_topk_pattern.size()) &&
               index_topk_pattern[static_cast<size_t>(slot)] == 'F';
    }
};

/** Configuration for GlmLoopForConditionalGeneration / glm_loop_text (GLM-5.4). */
struct GlmLoopConfig {
    int vocab_size = 154880;
    int unpadded_vocab_size = 154880;
    int hidden_size = 6144;
    int num_hidden_layers = 78;
    float rms_norm_eps = 1e-5f;
    int max_position_embeddings = 1048576;
    bool tie_word_embeddings = false;

    int loop_prelude_layers = 26;
    int loop_layers = 28;
    int loop_cycles = 2;
    int loop_coda_layers = 24;
    int loop_swa_window = 128;

    int num_attention_heads = 64;
    int num_key_value_heads = 64;
    int q_lora_rank = 2048;
    int kv_lora_rank = 512;
    int qk_nope_head_dim = 192;
    int qk_rope_head_dim = 64;
    int qk_head_dim = 256;
    int v_head_dim = 256;
    bool attention_bias = false;
    float rope_theta = 8000000.0f;
    float partial_rotary_factor = 1.0f;
    bool rope_interleave = true;
    std::vector<int> mrope_section = {8, 12, 12};

    int index_n_heads = 32;
    int index_head_dim = 128;
    int index_topk = 2048;
    bool indexer_rope_interleave = true;
    std::vector<std::string> indexer_types;

    int first_k_dense_replace = 3;
    int intermediate_size = 12288;
    int moe_intermediate_size = 2048;
    int n_routed_experts = 256;
    int n_shared_experts = 1;
    int num_experts_per_tok = 8;
    int n_group = 1;
    int topk_group = 1;
    bool norm_topk_prob = true;
    float routed_scaling_factor = 2.5f;
    std::string scoring_func = "sigmoid";
    std::string topk_method = "noaux_tc";
    std::vector<std::string> mlp_layer_types;

    int num_nextn_predict_layers = 1;
    int pad_token_id = 154820;
    int eos_token_id = 154820;
    std::vector<int> eos_token_ids = {154820, 154827, 154829};

    int sliding_window_size = 128;
    int rel_extent = 0;
    float final_logit_softcapping = 0.0f;

    /** Returns the MLA attention softmax scale `1 / sqrt(qk_head_dim)`. */
    float attention_softmax_scale() const noexcept {
        return 1.0f / std::sqrt(static_cast<float>(qk_head_dim));
    }

    /** Returns true when physical layer `physical_layer` uses a dense MLP rather than sparse MoE. */
    bool is_dense_layer(int physical_layer) const noexcept {
        if (physical_layer >= 0 && physical_layer < static_cast<int>(mlp_layer_types.size())) {
            return mlp_layer_types[static_cast<size_t>(physical_layer)] == "dense";
        }
        return physical_layer < first_k_dense_replace;
    }

    /** Validates LoopLM invariants and expands physical layers into effective slots. */
    GlmLoopLayout resolve_layout(bool strict_index_topk = true) const {
        if (loop_prelude_layers < 0) {
            throw std::invalid_argument("loop_prelude_layers must be >= 0");
        }
        if (loop_layers <= 0) {
            throw std::invalid_argument("loop_layers must be > 0");
        }
        if (loop_cycles < 2) {
            throw std::invalid_argument("loop_cycles must be >= 2");
        }
        if (loop_coda_layers < 0) {
            throw std::invalid_argument("loop_coda_layers must be >= 0");
        }
        const int phys = loop_prelude_layers + loop_layers + loop_coda_layers;
        if (phys != num_hidden_layers) {
            throw std::invalid_argument(
                "num_hidden_layers does not match P + L + C (" +
                std::to_string(num_hidden_layers) + " vs " + std::to_string(phys) + ")");
        }
        if (loop_swa_window <= 0) {
            throw std::invalid_argument("loop_swa_window must be > 0");
        }
        if (index_topk <= 0 || (strict_index_topk && index_topk != kGlmLoopRequiredIndexTopk)) {
            throw std::invalid_argument(
                "GLM LoopLM requires index_topk=" + std::to_string(kGlmLoopRequiredIndexTopk));
        }

        GlmLoopLayout layout;
        layout.prelude_layers = loop_prelude_layers;
        layout.loop_layers = loop_layers;
        layout.cycles = loop_cycles;
        layout.coda_layers = loop_coda_layers;
        layout.physical_layers = phys;
        layout.effective_layers = loop_prelude_layers + loop_cycles * loop_layers + loop_coda_layers;
        layout.first_cycle_start = loop_prelude_layers;
        layout.first_coda_slot = loop_prelude_layers + loop_cycles * loop_layers;

        layout.cycle_starts.reserve(static_cast<size_t>(loop_cycles));
        for (int c = 0; c < loop_cycles; ++c) {
            layout.cycle_starts.push_back(loop_prelude_layers + c * loop_layers);
        }

        layout.region_boundaries = layout.cycle_starts;
        layout.region_boundaries.push_back(layout.first_coda_slot);

        layout.effective_to_physical.resize(static_cast<size_t>(layout.effective_layers));
        for (int slot = 0; slot < layout.effective_layers; ++slot) {
            if (slot < loop_prelude_layers) {
                layout.effective_to_physical[static_cast<size_t>(slot)] = slot;
            } else if (slot < layout.first_coda_slot) {
                layout.effective_to_physical[static_cast<size_t>(slot)] =
                    loop_prelude_layers + ((slot - loop_prelude_layers) % loop_layers);
            } else {
                layout.effective_to_physical[static_cast<size_t>(slot)] =
                    slot - layout.coda_shift();
            }
        }

        layout.alias_pairs.reserve(static_cast<size_t>((loop_cycles - 1) * loop_layers));
        for (int c = 1; c < loop_cycles; ++c) {
            for (int off = 0; off < loop_layers; ++off) {
                layout.alias_pairs.emplace_back(
                    layout.cycle_starts[static_cast<size_t>(c)] + off,
                    loop_prelude_layers + off);
            }
        }

        std::string phys_pattern;
        phys_pattern.reserve(static_cast<size_t>(phys));
        if (indexer_types.empty()) {
            for (int i = 0; i < phys; ++i) {
                bool is_full = (i <= 2) || ((i - 2) % 4 == 0);
                phys_pattern.push_back(is_full ? 'F' : 'S');
            }
        } else {
            if (static_cast<int>(indexer_types.size()) != phys) {
                throw std::invalid_argument("indexer_types length must match physical_layers");
            }
            for (const std::string& kind : indexer_types) {
                if (kind == "full") {
                    phys_pattern.push_back('F');
                } else if (kind == "shared") {
                    phys_pattern.push_back('S');
                } else {
                    throw std::invalid_argument("Unknown indexer_type: " + kind);
                }
            }
        }

        layout.index_topk_pattern.reserve(static_cast<size_t>(layout.effective_layers));
        layout.index_topk_pattern.append(phys_pattern, 0u, static_cast<size_t>(layout.first_loop_end()));
        layout.index_topk_pattern.append(static_cast<size_t>(layout.coda_shift()), 'S');
        layout.index_topk_pattern.append(
            phys_pattern,
            static_cast<size_t>(layout.first_loop_end()),
            static_cast<size_t>(phys - layout.first_loop_end()));

        layout.topk_source_slot.assign(static_cast<size_t>(layout.effective_layers), -1);
        int current_full = -1;
        for (int slot = 0; slot < layout.first_loop_end(); ++slot) {
            if (layout.index_topk_pattern[static_cast<size_t>(slot)] == 'F') {
                current_full = slot;
            }
            if (current_full < 0) {
                throw std::invalid_argument("First GLM LoopLM slot must have a full indexer");
            }
            layout.topk_source_slot[static_cast<size_t>(slot)] = current_full;
        }
        for (int slot = layout.first_loop_end(); slot < layout.first_coda_slot; ++slot) {
            const int src = layout.paired_cycle0_slot(slot);
            layout.topk_source_slot[static_cast<size_t>(slot)] =
                layout.topk_source_slot[static_cast<size_t>(src)];
        }
        current_full = layout.topk_source_slot[static_cast<size_t>(layout.first_loop_end() - 1)];
        for (int slot = layout.first_coda_slot; slot < layout.effective_layers; ++slot) {
            if (layout.index_topk_pattern[static_cast<size_t>(slot)] == 'F') {
                current_full = slot;
            }
            layout.topk_source_slot[static_cast<size_t>(slot)] = current_full;
        }

        return layout;
    }

    /** Returns true if the parsed HuggingFace config JSON describes a GLM LoopLM model. */
    static bool is_glm_loop_json(const json::Value& root) {
        if (!root.is_object()) return false;
        if (root.contains("model_type") && root["model_type"].is_string()) {
            const std::string mt = root["model_type"].as_str();
            if (mt == "glm_loop" || mt == "glm_loop_text") return true;
        }
        if (root.contains("text_config") && root["text_config"].is_object()) {
            const auto& tc = root["text_config"];
            if (tc.contains("model_type") && tc["model_type"].is_string()) {
                const std::string mt = tc["model_type"].as_str();
                if (mt == "glm_loop_text" || mt == "glm_loop") return true;
            }
        }
        if (root.contains("architectures") && root["architectures"].is_array()) {
            for (const auto& a : root["architectures"].arr) {
                if (a.is_string()) {
                    const std::string s = a.as_str();
                    if (s == "GlmLoopForConditionalGeneration" || s == "GlmLoopForCausalLM") {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    /** Returns true if `model_dir/config.json` describes a GLM LoopLM model. */
    static bool is_glm_loop_model_dir(const std::string& model_dir) {
        std::filesystem::path p = std::filesystem::path(model_dir) / "config.json";
        std::ifstream f(p);
        if (!f.good()) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        try {
            return is_glm_loop_json(json::parse(ss.str()));
        } catch (...) {
            return false;
        }
    }

    /** Parses a `GlmLoopConfig` from a HuggingFace `config.json` object (root or nested `text_config`). */
    static GlmLoopConfig from_json(const json::Value& root) {
        GlmLoopConfig cfg;
        const json::Value& tc =
            (root.contains("text_config") && root["text_config"].is_object())
                ? root["text_config"]
                : root;

        auto read_int = [&](const char* key, int& dst) {
            if (tc.contains(key) && tc[key].is_number()) {
                dst = static_cast<int>(tc[key].as_int());
            } else if (root.contains(key) && root[key].is_number()) {
                dst = static_cast<int>(root[key].as_int());
            }
        };
        auto read_float = [&](const char* key, float& dst) {
            if (tc.contains(key) && tc[key].is_number()) {
                dst = static_cast<float>(tc[key].as_double());
            } else if (root.contains(key) && root[key].is_number()) {
                dst = static_cast<float>(root[key].as_double());
            }
        };
        auto read_bool = [&](const char* key, bool& dst) {
            if (tc.contains(key) && tc[key].is_bool()) {
                dst = tc[key].as_bool();
            } else if (root.contains(key) && root[key].is_bool()) {
                dst = root[key].as_bool();
            }
        };
        auto read_str = [&](const char* key, std::string& dst) {
            if (tc.contains(key) && tc[key].is_string()) {
                dst = tc[key].as_str();
            } else if (root.contains(key) && root[key].is_string()) {
                dst = root[key].as_str();
            }
        };

        read_int("vocab_size", cfg.vocab_size);
        cfg.unpadded_vocab_size = cfg.vocab_size;
        read_int("hidden_size", cfg.hidden_size);
        read_int("num_hidden_layers", cfg.num_hidden_layers);
        read_float("rms_norm_eps", cfg.rms_norm_eps);
        read_int("max_position_embeddings", cfg.max_position_embeddings);
        read_bool("tie_word_embeddings", cfg.tie_word_embeddings);

        read_int("loop_prelude_layers", cfg.loop_prelude_layers);
        read_int("loop_layers", cfg.loop_layers);
        read_int("loop_cycles", cfg.loop_cycles);
        read_int("loop_coda_layers", cfg.loop_coda_layers);
        read_int("loop_swa_window", cfg.loop_swa_window);
        cfg.sliding_window_size = cfg.loop_swa_window;

        read_int("num_attention_heads", cfg.num_attention_heads);
        read_int("num_key_value_heads", cfg.num_key_value_heads);
        read_int("q_lora_rank", cfg.q_lora_rank);
        read_int("kv_lora_rank", cfg.kv_lora_rank);
        read_int("qk_nope_head_dim", cfg.qk_nope_head_dim);
        read_int("qk_rope_head_dim", cfg.qk_rope_head_dim);
        read_int("qk_head_dim", cfg.qk_head_dim);
        if (!tc.contains("qk_head_dim")) {
            cfg.qk_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        }
        read_int("v_head_dim", cfg.v_head_dim);
        read_bool("attention_bias", cfg.attention_bias);
        read_bool("rope_interleave", cfg.rope_interleave);
        read_float("rope_theta", cfg.rope_theta);

        if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
            const auto& rp = tc["rope_parameters"];
            if (rp.contains("rope_theta") && rp["rope_theta"].is_number()) {
                cfg.rope_theta = static_cast<float>(rp["rope_theta"].as_double());
            }
            if (rp.contains("partial_rotary_factor") && rp["partial_rotary_factor"].is_number()) {
                cfg.partial_rotary_factor = static_cast<float>(rp["partial_rotary_factor"].as_double());
            }
            if (rp.contains("mrope_section") && rp["mrope_section"].is_array()) {
                cfg.mrope_section.clear();
                for (const auto& v : rp["mrope_section"].arr) {
                    if (v.is_number()) cfg.mrope_section.push_back(static_cast<int>(v.as_int()));
                }
            }
        }

        read_int("index_n_heads", cfg.index_n_heads);
        read_int("index_head_dim", cfg.index_head_dim);
        read_int("index_topk", cfg.index_topk);
        read_bool("indexer_rope_interleave", cfg.indexer_rope_interleave);

        if (tc.contains("indexer_types") && tc["indexer_types"].is_array()) {
            cfg.indexer_types.clear();
            for (const auto& v : tc["indexer_types"].arr) {
                if (v.is_string()) cfg.indexer_types.push_back(v.as_str());
            }
        }

        read_int("first_k_dense_replace", cfg.first_k_dense_replace);
        read_int("intermediate_size", cfg.intermediate_size);
        read_int("moe_intermediate_size", cfg.moe_intermediate_size);
        read_int("n_routed_experts", cfg.n_routed_experts);
        read_int("n_shared_experts", cfg.n_shared_experts);
        read_int("num_experts_per_tok", cfg.num_experts_per_tok);
        read_int("n_group", cfg.n_group);
        read_int("topk_group", cfg.topk_group);
        read_bool("norm_topk_prob", cfg.norm_topk_prob);
        read_float("routed_scaling_factor", cfg.routed_scaling_factor);
        read_str("scoring_func", cfg.scoring_func);
        read_str("topk_method", cfg.topk_method);

        if (tc.contains("mlp_layer_types") && tc["mlp_layer_types"].is_array()) {
            cfg.mlp_layer_types.clear();
            for (const auto& v : tc["mlp_layer_types"].arr) {
                if (v.is_string()) cfg.mlp_layer_types.push_back(v.as_str());
            }
        }

        read_int("num_nextn_predict_layers", cfg.num_nextn_predict_layers);
        read_int("pad_token_id", cfg.pad_token_id);

        const json::Value* eos_src = nullptr;
        if (tc.contains("eos_token_id")) {
            eos_src = &tc["eos_token_id"];
        } else if (root.contains("eos_token_id")) {
            eos_src = &root["eos_token_id"];
        }
        if (eos_src != nullptr) {
            cfg.eos_token_ids.clear();
            if (eos_src->is_array()) {
                for (const auto& v : eos_src->arr) {
                    if (v.is_number()) cfg.eos_token_ids.push_back(static_cast<int>(v.as_int()));
                }
            } else if (eos_src->is_number()) {
                cfg.eos_token_ids.push_back(static_cast<int>(eos_src->as_int()));
            }
            if (!cfg.eos_token_ids.empty()) {
                cfg.eos_token_id = cfg.eos_token_ids[0];
            }
        }

        return cfg;
    }

    /** Loads and parses `model_dir/config.json` into a `GlmLoopConfig`. */
    static GlmLoopConfig load_from_dir(const std::string& model_dir) {
        std::filesystem::path p = std::filesystem::path(model_dir) / "config.json";
        std::ifstream f(p);
        if (!f.good()) {
            throw std::runtime_error("Cannot open GLM-5.4 config.json: " + p.string());
        }
        std::ostringstream ss;
        ss << f.rdbuf();
        return from_json(json::parse(ss.str()));
    }
};

/**
 * Remaps a physical GLM-5.4 checkpoint tensor name into the effective-slot namespace.
 * Returns an empty string for target-side MTP layers (`layer_id >= physical_layers`).
 */
inline std::string glm_loop_remap_weight_name(const std::string& raw_name, const GlmLoopLayout& layout) {
    std::string name = raw_name;
    const std::string lm_prefix = "model.language_model.";
    if (name.rfind(lm_prefix, 0u) == 0u) {
        name.replace(0u, lm_prefix.size(), "model.");
    }

    const std::string old_idx_proj = ".self_attn.indexers_proj.";
    const size_t idx_pos = name.find(old_idx_proj);
    if (idx_pos != std::string::npos) {
        name.replace(idx_pos, old_idx_proj.size(), ".self_attn.indexer.weights_proj.");
    }

    const std::string gate_prefix = "loop_region_gate_1_";
    if (name.rfind(gate_prefix, 0u) == 0u) {
        const size_t dot = name.find('.', gate_prefix.size());
        if (dot != std::string::npos) {
            const std::string cycle_str = name.substr(gate_prefix.size(), dot - gate_prefix.size());
            const std::string param = name.substr(dot + 1u);
            if (param == "weight" || param == "bias") {
                return "model.loop_damp_gates." + cycle_str + "." + param;
            }
        }
    }

    const std::string layer_prefix = "model.layers.";
    if (name.rfind(layer_prefix, 0u) == 0u) {
        const size_t dot = name.find('.', layer_prefix.size());
        if (dot != std::string::npos) {
            const std::string id_str = name.substr(layer_prefix.size(), dot - layer_prefix.size());
            bool all_digits = !id_str.empty();
            for (char c : id_str) {
                if (c < '0' || c > '9') {
                    all_digits = false;
                    break;
                }
            }
            if (all_digits) {
                const int layer_id = std::stoi(id_str);
                if (layer_id >= layout.physical_layers) {
                    return std::string();
                }
                if (layer_id >= layout.first_loop_end()) {
                    return layer_prefix +
                           std::to_string(layer_id + layout.coda_shift()) +
                           name.substr(dot);
                }
            }
        }
    }

    return name;
}

/** Validates EXL3 padded output rows and returns the local padded row count for GEMV/prefill. */
inline int glm_loop_resolve_exl3_padded_rows(
    int logical_rows,
    int actual_rows,
    int row_start,
    int local_rows) {
    if (actual_rows < logical_rows) {
        throw std::invalid_argument(
            "EXL3 actual_rows (" + std::to_string(actual_rows) +
            ") < logical_rows (" + std::to_string(logical_rows) + ")");
    }
    if ((actual_rows % 128) != 0) {
        throw std::invalid_argument(
            "EXL3 actual_rows (" + std::to_string(actual_rows) + ") must be divisible by 128");
    }
    if (actual_rows == logical_rows) {
        return local_rows;
    }
    if (row_start != 0 || local_rows != logical_rows) {
        throw std::invalid_argument(
            "EXL3 padded output dim cannot be row-sharded (actual=" +
            std::to_string(actual_rows) + ", logical=" + std::to_string(logical_rows) + ")");
    }
    return actual_rows;
}

}
