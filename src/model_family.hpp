#pragma once
// Model family registry + auto-detection for WarpGrid.
//
// Detects the model family from either a HF-style checkpoint directory (config.json [+ tokenizer files])
// or a single-file GGUF model, without loading any weights. main.cpp uses this to route:
//   Inkling2 -> Inkling2Model, Qwen4 -> Qwen4Model (both unchanged),
//   QwenDense / DeepSeekDistill / LlamaGeneric / DeepSeekV2MLA -> GenericTransformerModel (portable CPU engine).
#include "fitq_loader.hpp"
#include "gguf_loader.hpp"
#include "json.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace ink {

enum class ModelFamily {
    Unknown,
    Inkling2,        // inkling2 / inkling2_loop (first-class CUDA/Metal/ROCm Inkling2Model)
    Qwen4,           // qwen4_moe NVFP4 MoE + Gated DeltaNet (first-class CUDA/Metal/ROCm Qwen4Model)
    Ergo,            // Amazon-FMR/Ergo 1.1T/55B active MoE (first-class CUDA ErgoModel)
    MuseGlimmer,
    NemoChonk,
    GlmLoop,
    Hy4Flash,
    QwenDense,       // Qwen 3.7+ (qwen3_7 / qwen3_7_moe; Qwen < 3.7 retired)
    DeepSeekDistill, // (retired: DeepSeek < 4.1 Flash blocked at detection time)
    DeepSeekV2MLA,   // DeepSeek 4.1 Flash+ / Kimi-K2 MLA + MoE (DeepSeek < 4.1 Flash retired)
    LlamaGeneric,    // llama / mistral / smollm3 / gemma3+ (Gemma < 3 retired)
};

enum class ModelSource { None, ConfigJson, Gguf, Fitq };

inline const char* model_family_name(ModelFamily f) {
    switch (f) {
        case ModelFamily::Inkling2: return "Inkling2";
        case ModelFamily::Qwen4: return "Qwen4";
        case ModelFamily::Ergo: return "Ergo";
        case ModelFamily::MuseGlimmer: return "MuseGlimmer";
        case ModelFamily::NemoChonk: return "NemoChonk";
        case ModelFamily::GlmLoop: return "GlmLoop";
        case ModelFamily::Hy4Flash: return "Hy4Flash";
        case ModelFamily::QwenDense: return "QwenDense";
        case ModelFamily::DeepSeekDistill: return "DeepSeekDistill";
        case ModelFamily::DeepSeekV2MLA: return "DeepSeekV2MLA";
        case ModelFamily::LlamaGeneric: return "LlamaGeneric";
        default: return "Unknown";
    }
}

// Multi-head Latent Attention + MoE metadata (DeepSeek-V2/V3)
struct MlaMoeInfo {
    int kv_lora_rank = 0;
    int q_lora_rank = 0; // 0 = no q compression (V2-Lite)
    int qk_rope_head_dim = 0;
    int qk_nope_head_dim = 0;
    int v_head_dim = 0;
    int n_routed_experts = 0;
    int n_shared_experts = 0;
    int num_experts_per_tok = 0;
    int moe_intermediate_size = 0;
    int first_k_dense_replace = 0;
    double routed_scaling_factor = 1.0;
    std::string topk_method;
    int n_group = 0;
    int topk_group = 0;
};

struct ModelFamilyInfo {
    ModelFamily family = ModelFamily::Unknown;
    ModelSource source = ModelSource::None;
    std::string arch;            // config.json model_type or GGUF general.architecture
    std::string name;            // _name_or_path / general.name (best effort)
    int64_t context_length = 0;  // max_position_embeddings / <arch>.context_length
    int num_layers = 0;
    int hidden_size = 0;
    bool is_moe = false;
    bool hybrid_linear_attention = false; // qwen3.5 / qwen3-next style Gated DeltaNet layers
    std::string rope_scaling_type;        // "", "linear", "yarn", "dynamic", "llama3"
    double rope_scaling_factor = 0.0;
    int64_t rope_original_context = 0;
    bool deepseek_r1_template = false;
    int ple_dim = 0;
    int ple_vocab_size = 0;
    int kv_shared_layers = 0;
    MlaMoeInfo mla;
    bool runnable_generic = false; // can GenericTransformerModel execute it?
    std::string note;              // human-readable reason when not runnable
};

inline bool is_gemma_arch(const std::string& arch) {
    return arch == "gemma3" || arch == "gemma4" || arch == "gemma5";
}

namespace detail {

inline bool icontains(const std::string& hay, const std::string& needle) {
    if (needle.empty()) return true;
    auto lower = [](std::string s) {
        for (auto& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        return s;
    };
    return lower(hay).find(lower(needle)) != std::string::npos;
}

inline bool read_text_file(const std::string& path, std::string& out, size_t max_bytes = (64u << 20)) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::streamoff n = f.tellg();
    if (n < 0 || (size_t)n > max_bytes) return false;
    f.seekg(0);
    out.resize((size_t)n);
    f.read(out.data(), n);
    return (bool)f;
}

inline bool resolve_safe_child_path(const std::string& dir, const char* filename, std::string& out) {
    if (dir.empty() || filename == nullptr || filename[0] == '\0') return false;
    if (dir.find('\0') != std::string::npos || dir.find("..") != std::string::npos) return false;
    const std::string fn(filename);
    if (fn == "." || fn == ".." || fn.find('/') != std::string::npos ||
        fn.find('\\') != std::string::npos || fn.find("..") != std::string::npos) {
        return false;
    }
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::weakly_canonical(std::filesystem::path(dir), ec);
    if (ec || base.empty() || !std::filesystem::is_directory(base, ec)) return false;
    const std::filesystem::path candidate = base / fn;
    if (candidate.parent_path() != base) return false;
    const std::string base_s = base.string();
    const std::string cand_s = candidate.string();
    if (cand_s.size() <= base_s.size() || cand_s.compare(0, base_s.size(), base_s) != 0) return false;
    if (!std::filesystem::is_regular_file(candidate, ec) || ec) return false;
    out = cand_s;
    return true;
}

inline bool read_safe_child_text_file(const std::string& dir, const char* filename, std::string& out, size_t max_bytes = (64u << 20)) {
    std::string safe_path;
    if (!resolve_safe_child_path(dir, filename, safe_path)) return false;
    return read_text_file(safe_path, out, max_bytes);
}

// DeepSeek-R1 chat markers (full-width bars). Present in R1 / R1-Distill tokenizers and chat templates.
inline bool has_deepseek_r1_markers(const std::string& s) {
    return s.find("<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>") != std::string::npos ||
           s.find("<\xEF\xBD\x9C" "User\xEF\xBD\x9C>") != std::string::npos;
}

inline void finalize_runnable(ModelFamilyInfo& info) {
    switch (info.family) {
        case ModelFamily::QwenDense:
        case ModelFamily::DeepSeekDistill:
        case ModelFamily::LlamaGeneric:
            info.runnable_generic = true;
            if (info.hybrid_linear_attention) {
                info.runnable_generic = false;
                info.note = "hybrid Gated-DeltaNet linear attention (" + info.arch +
                            ") is detected but not yet executed by the generic CPU engine";
            } else if (info.is_moe) {
                info.note = "routed MoE FFN (" + info.arch + ")";
            }
            break;
        case ModelFamily::DeepSeekV2MLA:
            info.runnable_generic = true;
            info.note = "MLA + MoE (" + info.arch + ")";
            break;
        default:
            break;
    }
}

} // namespace detail

// Explicitly block retired legacy architectures:
//   - No Qwen before 3.7 (use Qwen4 or Qwen 3.7+)
//   - No DeepSeek before 4.1 Flash (use DeepSeek 4.1 Flash+)
//   - No Gemma before 3 (use Gemma 3+)
// Returns empty string if the architecture is allowed.
inline std::string retired_model_reason(const std::string& arch_raw,
                                        const std::string& archs = "",
                                        const std::string& name = "") {
    std::string a = arch_raw;
    for (auto& c : a) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');

    // Qwen < 3.7
    if (a == "qwen" || a == "qwen1" || a == "qwen1_5" || a == "qwen15" ||
        a == "qwen2" || a == "qwen2_5" || a == "qwen25" ||
        a == "qwen2_moe" || a == "qwen2moe" || a == "qwen2_vl" || a == "qwen2_5_vl" ||
        a == "qwen3" || a == "qwen3_moe" || a == "qwen3moe" ||
        a == "qwen3_5" || a == "qwen35" || a == "qwen3_5_text" ||
        a == "qwen3_5_moe" || a == "qwen35moe" ||
        a == "qwen3_next" || a == "qwen3next" || a == "qwen3_6" || a == "qwen36" ||
        detail::icontains(archs, "Qwen2") ||
        (detail::icontains(archs, "Qwen3") && !detail::icontains(archs, "Qwen3_7") && !detail::icontains(archs, "Qwen37"))) {
        return "retired architecture '" + (arch_raw.empty() ? archs : arch_raw) +
               "': Qwen < 3.7 is no longer supported (use Qwen4 or Qwen 3.7+)";
    }

    // DeepSeek < 4.1 Flash
    if (a == "deepseek" || a == "deepseek_v2" || a == "deepseek2" ||
        a == "deepseek_v3" || a == "deepseek3" || a == "deepseek_v3_2" ||
        a == "deepseek_r1" || a == "deepseek_r2" ||
        detail::icontains(archs, "DeepseekForCausalLM") ||
        detail::icontains(archs, "DeepseekV2") ||
        detail::icontains(archs, "DeepseekV3") ||
        detail::icontains(name, "DeepSeek-R1") ||
        detail::icontains(name, "DeepSeek-V2") ||
        detail::icontains(name, "DeepSeek-V3")) {
        return "retired architecture '" + (arch_raw.empty() ? name : arch_raw) +
               "': DeepSeek < 4.1 Flash is no longer supported (use DeepSeek 4.1 Flash+)";
    }

    // Gemma < 3
    if (a == "gemma" || a == "gemma1" || a == "gemma2" ||
        detail::icontains(archs, "GemmaForCausalLM") ||
        detail::icontains(archs, "Gemma2ForCausalLM")) {
        return "retired architecture '" + (arch_raw.empty() ? archs : arch_raw) +
               "': Gemma < 3 is no longer supported (use Gemma 3+)";
    }

    return "";
}

// Classify a HF architecture string (config.json model_type or GGUF general.architecture).
inline ModelFamily classify_arch(const std::string& arch) {
    if (!retired_model_reason(arch).empty()) return ModelFamily::Unknown;
    if (arch == "inkling2" || arch == "inkling2_loop" || arch == "inkling") return ModelFamily::Inkling2;
    if (arch == "qwen4_moe" || arch == "qwen4_moe_text" || arch == "qwen4") return ModelFamily::Qwen4;
    if (arch == "ergo") return ModelFamily::Ergo;
    if (arch == "muse_glimmer" || arch == "muse_glimmer_text") return ModelFamily::MuseGlimmer;
    if (arch == "glm_loop" || arch == "glm_loop_text") return ModelFamily::GlmLoop;
    if (arch == "hy_v4_flash" || arch == "hy_v4_flash_vl") return ModelFamily::Hy4Flash;
    if (arch == "qwen3_7" || arch == "qwen37" || arch == "qwen3_7_moe" || arch == "qwen37moe")
        return ModelFamily::QwenDense;
    if (arch == "deepseek4_flash" || arch == "deepseek41_flash" ||
        arch == "deepseek_v4_flash" || arch == "deepseek_v4_1_flash" ||
        arch == "kimi_k2")
        return ModelFamily::DeepSeekV2MLA;
    if (arch == "llama" || arch == "mistral" || arch == "smollm3" || is_gemma_arch(arch))
        return ModelFamily::LlamaGeneric;
    return ModelFamily::Unknown;
}

inline bool arch_is_moe(const std::string& arch) {
    return arch == "qwen3_7_moe" || arch == "qwen37moe";
}

// ---- config.json ----
inline ModelFamilyInfo detect_from_config_json(const json::Value& root, const std::string& tokenizer_text = "") {
    ModelFamilyInfo info;
    info.source = ModelSource::ConfigJson;
    if (!root.is_object()) return info;
    const json::Value& tc = (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"] : root;
    std::string mt;
    if (root.contains("model_type") && root["model_type"].is_string()) mt = root["model_type"].as_str();
    if (tc.contains("model_type") && tc["model_type"].is_string() && mt.empty()) mt = tc["model_type"].as_str();
    std::string archs;
    if (root.contains("architectures") && root["architectures"].is_array()) {
        for (const auto& a : root["architectures"].arr) if (a.is_string()) archs += a.as_str() + ";";
    }
    info.arch = mt;
    if (root.contains("_name_or_path") && root["_name_or_path"].is_string()) info.name = root["_name_or_path"].as_str();

    // Speculative drafters (e.g. DFlash2DraftModel with model_type qwen3) are never primary models.
    if (detail::icontains(archs, "draft") || detail::icontains(archs, "dflash")) {
        info.family = ModelFamily::Unknown;
        info.note = "speculative draft model (" + archs + ")";
        return info;
    }

    // Explicitly reject retired legacy architectures (Qwen < 3.7, DeepSeek < 4.1 Flash, Gemma < 3).
    if (std::string retired = retired_model_reason(mt, archs, info.name); !retired.empty()) {
        info.family = ModelFamily::Unknown;
        info.runnable_generic = false;
        info.note = std::move(retired);
        return info;
    }

    info.family = classify_arch(mt);
    if (info.family == ModelFamily::Unknown) {
        if (detail::icontains(archs, "Inkling2")) info.family = ModelFamily::Inkling2;
        else if (detail::icontains(archs, "Qwen4Moe")) info.family = ModelFamily::Qwen4;
        else if (detail::icontains(archs, "ErgoForCausalLM")) info.family = ModelFamily::Ergo;
        else if (detail::icontains(archs, "MuseGlimmer")) info.family = ModelFamily::MuseGlimmer;
        else if (detail::icontains(archs, "GlmLoop")) info.family = ModelFamily::GlmLoop;
        else if (detail::icontains(archs, "HYV4Flash")) info.family = ModelFamily::Hy4Flash;
        else if (detail::icontains(archs, "DeepseekV4") || detail::icontains(archs, "Deepseek4")) info.family = ModelFamily::DeepSeekV2MLA;
        else if (detail::icontains(archs, "Qwen3_7") || detail::icontains(archs, "Qwen37")) info.family = ModelFamily::QwenDense;
        else if (detail::icontains(archs, "Gemma3") || detail::icontains(archs, "Gemma4") ||
                 detail::icontains(archs, "Gemma5") || detail::icontains(archs, "Llama") ||
                 detail::icontains(archs, "Mistral") || detail::icontains(archs, "SmolLM3"))
            info.family = ModelFamily::LlamaGeneric;
    }

    info.context_length = tc.contains("max_position_embeddings") ? tc["max_position_embeddings"].as_i64(0) : 0;
    info.num_layers = tc["num_hidden_layers"].as_int(0);
    info.hidden_size = tc["hidden_size"].as_int(0);
    info.is_moe = arch_is_moe(mt) || (tc.contains("num_experts") && tc["num_experts"].as_int(0) > 0 &&
                                      (info.family == ModelFamily::QwenDense || is_gemma_arch(mt)));
    info.hybrid_linear_attention = (tc.contains("layer_types") && tc["layer_types"].is_array() &&
                                    tc["layer_types"].arr.size() > 0 &&
                                    tc["layer_types"].arr[0].is_string() &&
                                    tc["layer_types"].arr[0].as_str() == "linear_attention");
    const json::Value* rs = nullptr;
    if (tc.contains("rope_scaling") && tc["rope_scaling"].is_object()) rs = &tc["rope_scaling"];
    if (rs) {
        const json::Value& r = *rs;
        if (r.contains("type") && r["type"].is_string()) info.rope_scaling_type = r["type"].as_str();
        else if (r.contains("rope_type") && r["rope_type"].is_string()) info.rope_scaling_type = r["rope_type"].as_str();
        info.rope_scaling_factor = r["factor"].as_double(0.0);
        info.rope_original_context = r.contains("original_max_position_embeddings")
            ? r["original_max_position_embeddings"].as_i64(0) : 0;
    }

    if (info.family == ModelFamily::DeepSeekV2MLA) {
        auto& m = info.mla;
        m.kv_lora_rank = tc["kv_lora_rank"].as_int(0);
        m.q_lora_rank = tc.contains("q_lora_rank") && !tc["q_lora_rank"].is_null() ? tc["q_lora_rank"].as_int(0) : 0;
        m.qk_rope_head_dim = tc["qk_rope_head_dim"].as_int(0);
        m.qk_nope_head_dim = tc["qk_nope_head_dim"].as_int(0);
        m.v_head_dim = tc["v_head_dim"].as_int(0);
        m.n_routed_experts = tc["n_routed_experts"].as_int(0);
        m.n_shared_experts = tc["n_shared_experts"].as_int(0);
        m.num_experts_per_tok = tc["num_experts_per_tok"].as_int(0);
        m.moe_intermediate_size = tc["moe_intermediate_size"].as_int(0);
        m.first_k_dense_replace = tc["first_k_dense_replace"].as_int(0);
        m.routed_scaling_factor = tc["routed_scaling_factor"].as_double(1.0);
        if (tc.contains("topk_method") && tc["topk_method"].is_string()) m.topk_method = tc["topk_method"].as_str();
        m.n_group = tc["n_group"].as_int(0);
        m.topk_group = tc["topk_group"].as_int(0);
        info.is_moe = m.n_routed_experts > 0;
    }

    info.deepseek_r1_template = detail::has_deepseek_r1_markers(tokenizer_text);
    detail::finalize_runnable(info);
    return info;
}

// Tokenizer models (GGUF tokenizer.ggml.model) the generic engine's Tokenizer can run: byte-level BPE
// ("gpt2": Qwen, Llama-3, DeepSeek, SmolLM3), SentencePiece ("llama": Gemma 3/4/5, Llama-2, Mistral),
// and native "gemma4".
inline bool gguf_tokenizer_model_supported(const std::string& model) {
    return model == "gpt2" || model == "llama" || model == "gemma4";
}

// ---- GGUF ----
inline ModelFamilyInfo detect_from_gguf(const gguf::GgufFile& g) {
    ModelFamilyInfo info;
    info.source = ModelSource::Gguf;
    info.arch = g.arch();
    info.name = g.get_str("general.name", g.get_str("general.basename"));
    if (std::string retired = retired_model_reason(info.arch, "", info.name); !retired.empty()) {
        info.family = ModelFamily::Unknown;
        info.runnable_generic = false;
        info.note = std::move(retired);
        return info;
    }
    info.family = classify_arch(info.arch);
    info.context_length = g.arch_int("context_length", 0);
    info.num_layers = (int)g.arch_int("block_count", 0);
    info.hidden_size = (int)g.arch_int("embedding_length", 0);
    info.is_moe = arch_is_moe(info.arch) || g.arch_int("expert_count", 0) > 0;
    info.hybrid_linear_attention = g.has(info.arch + ".ssm.inner_size") ||
                                   (!is_gemma_arch(info.arch) && g.has(info.arch + ".full_attention_interval"));
    if (is_gemma_arch(info.arch)) {
        info.ple_dim = (int)g.arch_int("embedding_length_per_layer_input",
                                       g.arch_int("ple.embedding_length", g.arch_int("per_layer_input_dim", 0)));
        info.ple_vocab_size = (int)g.arch_int("vocab_size_per_layer_input", g.arch_int("ple.vocab_size", 0));
        info.kv_shared_layers = (int)g.arch_int("attention.shared_kv_layers", 0);
    }
    info.rope_scaling_type = g.get_str(info.arch + ".rope.scaling.type");
    info.rope_scaling_factor = g.arch_f("rope.scaling.factor", 0.0);
    info.rope_original_context = g.arch_int("rope.scaling.original_context_length", 0);

    if (info.family == ModelFamily::DeepSeekV2MLA) {
        auto& m = info.mla;
        m.kv_lora_rank = (int)g.arch_int("attention.kv_lora_rank", 0);
        m.q_lora_rank = (int)g.arch_int("attention.q_lora_rank", 0);
        m.qk_rope_head_dim = (int)g.arch_int("rope.dimension_count", 0);
        int key_len = (int)g.arch_int("attention.key_length", 0);
        m.qk_nope_head_dim = key_len > m.qk_rope_head_dim ? key_len - m.qk_rope_head_dim : 0;
        m.v_head_dim = (int)g.arch_int("attention.value_length", 0);
        m.n_routed_experts = (int)g.arch_int("expert_count", 0);
        m.n_shared_experts = (int)g.arch_int("expert_shared_count", 0);
        m.num_experts_per_tok = (int)g.arch_int("expert_used_count", 0);
        m.moe_intermediate_size = (int)g.arch_int("expert_feed_forward_length", 0);
        m.first_k_dense_replace = (int)g.arch_int("leading_dense_block_count", 0);
        m.routed_scaling_factor = g.arch_f("expert_weights_scale", 1.0);
        m.n_group = (int)g.arch_int("expert_group_count", 0);
        m.topk_group = (int)g.arch_int("expert_group_used_count", 0);
        info.is_moe = m.n_routed_experts > 0;
    }

    std::string tmpl = g.get_str("tokenizer.chat_template");
    info.deepseek_r1_template = detail::has_deepseek_r1_markers(tmpl);
    detail::finalize_runnable(info);
    if (info.runnable_generic && is_gemma_arch(info.arch) && info.arch != "gemma4") {
        if (info.ple_dim > 0 || info.ple_vocab_size > 0) {
            info.runnable_generic = false;
            info.note = "per-layer embeddings (PLE) in " + info.arch + " are not yet executed by the generic CPU engine";
        } else if (info.kv_shared_layers > 0) {
            info.runnable_generic = false;
            info.note = "shared KV layers in " + info.arch + " are not yet executed by the generic CPU engine";
        } else {
            const int64_t nh = g.arch_int("attention.head_count", 0);
            int64_t kdim = g.arch_int("attention.key_length", 0);
            if (kdim <= 0 && nh > 0) kdim = info.hidden_size / nh;
            int64_t vdim = g.arch_int("attention.value_length", kdim);
            int64_t rdim = g.arch_int("rope.dimension_count", kdim);
            const int64_t kdim_swa = g.arch_int("attention.key_length_swa", 0);
            const int64_t vdim_swa = g.arch_int("attention.value_length_swa", 0);
            const int64_t rdim_swa = g.arch_int("rope.dimension_count_swa", 0);
            if ((kdim_swa > 0 && kdim > 0 && kdim_swa != kdim) ||
                (vdim_swa > 0 && vdim > 0 && vdim_swa != vdim) ||
                (rdim_swa > 0 && rdim > 0 && rdim_swa != rdim)) {
                info.runnable_generic = false;
                info.note = "distinct sliding-window head/RoPE dimensions in " + info.arch +
                            " are not yet supported by the generic CPU engine";
            }
        }
    }
    if (info.runnable_generic) {
        const std::string tok_model = g.get_str("tokenizer.ggml.model");
        const bool tok_ok = (tok_model == "gpt2") || (tok_model == "gemma4") ||
                            (tok_model == "llama" && is_gemma_arch(info.arch));
        if (!tok_ok) {
            info.runnable_generic = false;
            info.note = "tokenizer model '" + tok_model +
                        "' is not supported by the generic engine for arch '" + info.arch + "'";
        }
    }
    return info;
}

inline bool is_gguf_path(const std::string& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    return gguf::GgufFile::has_gguf_magic(path);
}

// Detect from a path: a .gguf file, or a checkpoint directory with config.json.
// Never throws for unreadable/unknown inputs: returns family Unknown with a note.
inline ModelFamilyInfo detect_model_family(const std::string& path) {
    ModelFamilyInfo info;
    try {
        if (is_gguf_path(path)) {
            gguf::GgufFile g;
            g.open(path);
            return detect_from_gguf(g);
        }
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            size_t fitq_count = 0u;
            for (const auto& entry : std::filesystem::directory_iterator(path, ec)) {
                if (ec) break;
                std::error_code fec;
                if (entry.is_regular_file(fec) && entry.path().extension() == ".fitq") {
                    ++fitq_count;
                }
            }
            if (fitq_count > 1u) {
                (void)find_fitq_file(path);
            }
            if (fitq_count == 1u) {
                std::string cfg_text;
                if (detail::read_safe_child_text_file(path, "config.json", cfg_text)) {
                    auto root = json::parse(cfg_text);
                    std::string tok_text;
                    detail::read_safe_child_text_file(path, "tokenizer_config.json", tok_text, 8u << 20);
                    info = detect_from_config_json(root, tok_text);
                    info.source = ModelSource::Fitq;
                    if (info.family == ModelFamily::Unknown && info.note.empty()) {
                        info.family = ModelFamily::LlamaGeneric;
                        info.runnable_generic = true;
                    }
                    return info;
                }
                info.source = ModelSource::Fitq;
                info.family = ModelFamily::Unknown;
                info.runnable_generic = false;
                info.note = "FITQ directory missing config.json at " + path;
                return info;
            }
        }
        std::string cfg_text;
        if (detail::read_text_file(path + "/params.json", cfg_text)) {
            auto root = json::parse(cfg_text);
            if (root.is_object() &&
                root.contains("hybrid_layer_pattern") && root["hybrid_layer_pattern"].is_string() &&
                root.contains("gdp") && root["gdp"].is_object()) {
                info.source = ModelSource::ConfigJson;
                info.family = ModelFamily::NemoChonk;
                info.arch = "nemochonk";
                info.num_layers = root["n_layers"].as_int(0);
                info.hidden_size = root["dim"].as_int(0);
                info.context_length = root.contains("max_position_embeddings")
                    ? root["max_position_embeddings"].as_i64(0) : 0;
                info.is_moe = root.contains("moe") && root["moe"].is_object();
                info.hybrid_linear_attention = true;
                return info;
            }
        }
        if (!detail::read_text_file(path + "/config.json", cfg_text)) {
            info.note = "no config.json or GGUF file at " + path;
            return info;
        }
        auto root = json::parse(cfg_text);
        // Only the small tokenizer_config.json is scanned for the R1 template markers.
        std::string tok_text;
        detail::read_text_file(path + "/tokenizer_config.json", tok_text, 8u << 20);
        return detect_from_config_json(root, tok_text);
    } catch (const std::exception& e) {
        info.family = ModelFamily::Unknown;
        info.note = e.what();
    }
    return info;
}

// Should main.cpp route this model to the portable GenericTransformerModel?
inline bool routes_to_generic(const ModelFamilyInfo& info) {
    if (info.source == ModelSource::Fitq && info.family == ModelFamily::Qwen4) {
        return false;
    }
    return info.source == ModelSource::Gguf || info.source == ModelSource::Fitq ||
           info.family == ModelFamily::QwenDense || info.family == ModelFamily::DeepSeekDistill ||
           info.family == ModelFamily::LlamaGeneric || info.family == ModelFamily::DeepSeekV2MLA;
}

} // namespace ink
