#pragma once
#include "json.hpp"
#include "models/hy4_flash/config.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

/** Configuration for Hy4.1-flash's built-in 5-layer DFly2.1 speculative drafter. */
struct Hy4FlashDFlyConfig {
    int num_hidden_layers = 0;
    int intermediate_size = 9216;
    float rms_norm_eps = 1e-5f;
    int block_size = 8;
    int context_local_window = 0;
    int mask_token_id = 120009;
    bool sample_from_anchor = true;
    std::string mtp_fusion = "fuse012";
    std::string mlp_type = "dense";
    bool attn_causal = true;
    bool attn_post_proj_norm = true;
    bool enable_ihc = false;
    bool enable_lm_head_fp32 = false;
    bool has_own_lm_head = false;
    bool enable_hidden_correction = false;
    int hidden_correction_intermediate_size = 0;
    bool enable_logit_correction = false;
    int logit_correction_intermediate_size = 3072;
    int logit_correction_rank = 128;
    int logit_correction_num_slots = 7;
    bool enable_confidence_head = false;
    bool confidence_head_with_lc = false;
    std::vector<int> target_kv_layers;
    std::vector<int> target_index_layers;
    int target_index_topk = 2048;

    int fp8_block_rows = 128;
    int fp8_block_cols = 128;
    int lc_int4_group_size = 128;

    /** Returns true when the checkpoint declares a built-in DFly2.1 draft model. */
    bool enabled() const noexcept { return num_hidden_layers > 0; }

    /** Returns true when MTP fusion uses three slot gates (`gate`, `gate1`, `gate2`). */
    bool is_fuse012() const noexcept { return mtp_fusion == "fuse012"; }

    /** Returns the query block width for `k` speculative tokens. */
    int query_width(int k) const noexcept {
        if (k <= 0) return 0;
        return sample_from_anchor ? k : (k + 1);
    }

    /** Returns the hidden-state slot offset for draft step 0. */
    int slot_offset() const noexcept { return sample_from_anchor ? 0 : 1; }

    /** Returns the maximum number of speculative tokens supported by this DFly config. */
    int max_speculative_tokens() const noexcept {
        if (!enabled()) return 0;
        int cap = std::max(1, block_size - 1);
        if (enable_logit_correction && logit_correction_num_slots > 0) {
            cap = std::min(cap, logit_correction_num_slots);
        }
        return std::min(cap, 7);
    }

    /** Returns the input dimension of `confidence_head.proj`. */
    int confidence_input_size(int hidden_size) const noexcept {
        const int extra = (confidence_head_with_lc && enable_logit_correction) ? logit_correction_rank : 0;
        return hidden_size + extra;
    }

    /** Validates DFly2.1 structural invariants against the target Hy4.1-flash config. */
    void validate(const Hy4FlashConfig& target_cfg) const {
        if (!enabled()) return;
        if (num_hidden_layers < 1) {
            throw std::invalid_argument("Hy4FlashDFly: num_hidden_layers must be >= 1");
        }
        if (intermediate_size < 1) {
            throw std::invalid_argument("Hy4FlashDFly: intermediate_size must be >= 1");
        }
        if (block_size < 2) {
            throw std::invalid_argument("Hy4FlashDFly: block_size must be >= 2");
        }
        if (context_local_window < 0) {
            throw std::invalid_argument("Hy4FlashDFly: context_local_window must be >= 0");
        }
        if (enable_hidden_correction && enable_logit_correction) {
            throw std::invalid_argument(
                "Hy4FlashDFly: enable_hidden_correction and enable_logit_correction are mutually exclusive");
        }
        if (enable_logit_correction) {
            if (logit_correction_rank <= 0 || logit_correction_intermediate_size <= 0) {
                throw std::invalid_argument("Hy4FlashDFly: invalid logit_correction dimensions");
            }
            if (logit_correction_num_slots < 0) {
                throw std::invalid_argument("Hy4FlashDFly: logit_correction_num_slots must be >= 0");
            }
        }
        if (static_cast<int>(target_kv_layers.size()) != num_hidden_layers) {
            throw std::invalid_argument("Hy4FlashDFly: target_kv_layers length must equal num_hidden_layers");
        }
        if (static_cast<int>(target_index_layers.size()) != num_hidden_layers) {
            throw std::invalid_argument("Hy4FlashDFly: target_index_layers length must equal num_hidden_layers");
        }
        auto check_target_layer = [&](int idx, const char* field) {
            if (idx < 1 || idx >= target_cfg.num_hidden_layers) {
                throw std::invalid_argument(
                    std::string("Hy4FlashDFly: ") + field + " out of target layer range: " + std::to_string(idx));
            }
            if (target_cfg.is_swa_layer(idx)) {
                throw std::invalid_argument(
                    std::string("Hy4FlashDFly: ") + field + " must reference a sparse layer, not SWA: " + std::to_string(idx));
            }
        };
        for (int idx : target_kv_layers) check_target_layer(idx, "target_kv_layers");
        for (int idx : target_index_layers) check_target_layer(idx, "target_index_layers");
    }

    /** Parses DFly2.1 metadata from a HuggingFace `config.json` root object. */
    static Hy4FlashDFlyConfig parse_json(const json::Value& root, const Hy4FlashConfig& target_cfg) {
        Hy4FlashDFlyConfig cfg;
        cfg.intermediate_size = target_cfg.intermediate_size;
        cfg.rms_norm_eps = target_cfg.rms_norm_eps;
        cfg.target_index_topk = target_cfg.index_topk;
        cfg.logit_correction_intermediate_size = target_cfg.hidden_size;
        cfg.fp8_block_rows = target_cfg.ct_fp8_block_rows;
        cfg.fp8_block_cols = target_cfg.ct_fp8_block_cols;
        cfg.lc_int4_group_size = target_cfg.ct_int4_group_size;

        const json::Value* src = &root;
        if (root.contains("dfly_config") && root["dfly_config"].is_object()) {
            src = &root["dfly_config"];
        } else if (root.contains("speculator") && root["speculator"].is_object()) {
            src = &root["speculator"];
        }

        auto get_int = [&](const char* k, const char* bare_k, int def) -> int {
            if (root.contains(k) && root[k].is_number()) return static_cast<int>(root[k].as_int());
            if (src != &root && src->contains(bare_k) && (*src)[bare_k].is_number()) {
                return static_cast<int>((*src)[bare_k].as_int());
            }
            if (src != &root && src->contains(k) && (*src)[k].is_number()) {
                return static_cast<int>((*src)[k].as_int());
            }
            return def;
        };
        auto get_float = [&](const char* k, const char* bare_k, float def) -> float {
            if (root.contains(k) && root[k].is_number()) return static_cast<float>(root[k].as_double());
            if (src != &root && src->contains(bare_k) && (*src)[bare_k].is_number()) {
                return static_cast<float>((*src)[bare_k].as_double());
            }
            return def;
        };
        auto get_bool = [&](const char* k, const char* bare_k, bool def) -> bool {
            if (root.contains(k) && root[k].is_bool()) return root[k].as_bool();
            if (src != &root && src->contains(bare_k) && (*src)[bare_k].is_bool()) {
                return (*src)[bare_k].as_bool();
            }
            return def;
        };
        auto get_str = [&](const char* k, const char* bare_k, const std::string& def) -> std::string {
            if (root.contains(k) && root[k].is_string()) return root[k].as_str();
            if (src != &root && src->contains(bare_k) && (*src)[bare_k].is_string()) {
                return (*src)[bare_k].as_str();
            }
            return def;
        };

        cfg.num_hidden_layers = get_int("dfly_num_hidden_layers", "num_hidden_layers", 0);
        cfg.intermediate_size = get_int("dfly_intermediate_size", "intermediate_size", cfg.intermediate_size);
        cfg.rms_norm_eps = get_float("dfly_rms_norm_eps", "rms_norm_eps", cfg.rms_norm_eps);
        cfg.block_size = get_int("dfly_block_size", "block_size", cfg.block_size);
        cfg.context_local_window = get_int("dfly_context_local_window", "context_local_window", 0);
        cfg.mask_token_id = get_int("dfly_mask_token_id", "mask_token_id", cfg.mask_token_id);
        cfg.sample_from_anchor = get_bool("dfly_sample_from_anchor", "sample_from_anchor", false);
        const bool fuse012_flag = get_bool("dfly_use_mtp_fuse012", "use_mtp_fuse012", false);
        cfg.mtp_fusion = get_str("dfly_mtp_fusion", "mtp_fusion", fuse012_flag ? "fuse012" : "slot0");
        cfg.mlp_type = get_str("dfly_mlp_type", "mlp_type", cfg.mlp_type);
        cfg.attn_causal = get_bool("dfly_attn_causal", "attn_causal", true);
        cfg.attn_post_proj_norm = get_bool("dfly_attn_post_proj_norm", "attn_post_proj_norm", true);
        cfg.enable_ihc = get_bool("dfly_enable_ihc", "enable_ihc", false);
        cfg.enable_lm_head_fp32 = get_bool("dfly_enable_lm_head_fp32", "enable_lm_head_fp32", false);
        cfg.has_own_lm_head = get_bool("dfly_has_own_lm_head", "has_own_lm_head", false);
        cfg.enable_logit_correction = get_bool("dfly_enable_logit_correction", "enable_logit_correction", false);
        cfg.enable_hidden_correction = get_bool(
            "dfly_enable_hidden_correction", "enable_hidden_correction", !cfg.enable_logit_correction);
        cfg.hidden_correction_intermediate_size = get_int(
            "dfly_hidden_correction_intermediate_size", "hidden_correction_intermediate_size", target_cfg.hidden_size);
        cfg.logit_correction_intermediate_size = get_int(
            "dfly_logit_correction_intermediate_size", "logit_correction_intermediate_size", target_cfg.hidden_size);
        cfg.logit_correction_rank = get_int("dfly_logit_correction_rank", "logit_correction_rank", cfg.logit_correction_rank);
        cfg.logit_correction_num_slots = get_int(
            "dfly_logit_correction_num_slots", "logit_correction_num_slots", cfg.logit_correction_num_slots);
        cfg.enable_confidence_head = get_bool("dfly_enable_confidence_head", "enable_confidence_head", false);
        cfg.confidence_head_with_lc = get_bool("dfly_confidence_head_with_lc", "confidence_head_with_lc", false);
        cfg.target_index_topk = get_int("dfly_target_index_topk", "target_index_topk", cfg.target_index_topk);

        auto parse_layer_list = [&](const char* k, const char* bare_k, std::vector<int>& out) {
            const json::Value* v = nullptr;
            if (root.contains(k)) v = &root[k];
            else if (src != &root && src->contains(bare_k)) v = &(*src)[bare_k];
            if (v == nullptr) return;
            out.clear();
            if (v->is_array()) {
                for (const auto& elem : v->arr) {
                    if (elem.is_number()) out.push_back(static_cast<int>(elem.as_int()));
                }
            } else if (v->is_number() && cfg.num_hidden_layers > 0) {
                out.assign(static_cast<size_t>(cfg.num_hidden_layers), static_cast<int>(v->as_int()));
            }
        };
        parse_layer_list("dfly_target_kv_layers", "target_kv_layers", cfg.target_kv_layers);
        parse_layer_list("dfly_target_index_layer", "target_index_layer", cfg.target_index_layers);

        if (root.contains("quantization_config") && root["quantization_config"].is_object()) {
            const auto& qc = root["quantization_config"];
            if (qc.contains("config_groups") && qc["config_groups"].is_object()) {
                const auto& cg = qc["config_groups"];
                auto scan_group = [&](const json::Value& g, auto&& self) -> void {
                    if (!g.is_object()) return;
                    if (g.contains("weights") && g["weights"].is_object()) {
                        const auto& w = g["weights"];
                        const int bits = (w.contains("num_bits") && w["num_bits"].is_number())
                                             ? static_cast<int>(w["num_bits"].as_int())
                                             : 0;
                        if (bits == 8 && w.contains("block_structure") && w["block_structure"].is_array() &&
                            w["block_structure"].arr.size() >= 2) {
                            cfg.fp8_block_rows = static_cast<int>(w["block_structure"].arr[0].as_int());
                            cfg.fp8_block_cols = static_cast<int>(w["block_structure"].arr[1].as_int());
                        } else if (bits == 4 && w.contains("group_size") && w["group_size"].is_number()) {
                            cfg.lc_int4_group_size = static_cast<int>(w["group_size"].as_int());
                        }
                    }
                    for (const auto& kv : g.obj) {
                        if (kv.first == "weights" || kv.first == "input_activations" || kv.first == "output_activations") {
                            continue;
                        }
                        if (kv.second.is_object()) self(kv.second, self);
                    }
                };
                if (cg.contains("draft_fp8_block_dfly")) scan_group(cg["draft_fp8_block_dfly"], scan_group);
                if (cg.contains("dfly_lc_proj")) scan_group(cg["dfly_lc_proj"], scan_group);
            }
        }

        return cfg;
    }

    /** Loads and validates `Hy4FlashDFlyConfig` from `model_dir/config.json`. */
    static Hy4FlashDFlyConfig load(const std::string& model_dir, const Hy4FlashConfig& target_cfg) {
        const std::filesystem::path cfg_path = std::filesystem::path(model_dir) / "config.json";
        std::ifstream f(cfg_path, std::ios::binary);
        if (!f) throw std::runtime_error("Hy4FlashDFly: cannot open " + cfg_path.string());
        std::ostringstream ss;
        ss << f.rdbuf();
        Hy4FlashDFlyConfig cfg = parse_json(json::parse(ss.str()), target_cfg);
        cfg.validate(target_cfg);
        return cfg;
    }
};

}
