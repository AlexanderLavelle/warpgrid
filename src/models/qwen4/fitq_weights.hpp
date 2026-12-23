#pragma once
#include "fitq_format.hpp"
#include "fitq_loader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

struct Qwen4FitqExpertDesc {
    uint64_t gu_streams_off;
    uint64_t gu_srow_off;
    uint64_t gu_osigns_off;
    uint32_t gu_code_id;
    uint32_t gu_W;
    float    gu_unit;
    float    gu_centre;
    uint64_t dn_streams_off;
    uint64_t dn_srow_off;
    uint64_t dn_osigns_off;
    uint64_t dn_isigns_off;
    uint32_t dn_code_id;
    uint32_t dn_W;
    float    dn_unit;
    float    dn_centre;
};

struct Qwen4FitqPackedLayerExperts {
    uint32_t num_experts = 0u;
    uint32_t hidden_size = 0u;
    uint32_t moe_inter = 0u;
    uint32_t gu_rot_in = 1u;
    uint32_t gu_rot_out = 1u;
    uint32_t dn_rot_in = 1u;
    uint32_t dn_rot_out = 1u;
    bool gu_has_in_signs = false;
    bool gu_has_out_signs = false;
    bool dn_has_in_signs = false;
    bool dn_has_out_signs = false;
    std::vector<Qwen4FitqExpertDesc> descs;
    std::vector<uint32_t> gu_streams;
    std::vector<uint16_t> gu_srow;
    std::vector<uint32_t> gu_out_signs;
    std::vector<uint32_t> gu_in_signs;
    std::vector<uint32_t> dn_streams;
    std::vector<uint16_t> dn_srow;
    std::vector<uint32_t> dn_out_signs;
    std::vector<uint32_t> dn_in_signs;
};

inline uint32_t fitq_code_to_id(FitqCode code) {
    switch (code) {
        case FitqCode::T2: return 0u;
        case FitqCode::T2p5: return 1u;
        case FitqCode::T3: return 2u;
        case FitqCode::T3p5: return 3u;
        case FitqCode::T4: return 4u;
        case FitqCode::T5: return 5u;
        case FitqCode::T6: return 6u;
        default: throw std::runtime_error("Unsupported FITQ trellis code");
    }
}

inline uint16_t fitq_f32_to_bf16_rn(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

inline bool qwen4_fitq_detect_dir(const std::string& model_dir, std::string& out_fitq_path) {
    out_fitq_path.clear();
    std::error_code ec;
    const std::filesystem::path p(model_dir);
    if (!std::filesystem::exists(p, ec)) return false;
    if (std::filesystem::is_regular_file(p, ec)) {
        if (p.extension() == ".fitq") {
            out_fitq_path = p.string();
            return true;
        }
        return false;
    }
    if (!std::filesystem::is_directory(p, ec)) return false;
    std::string found;
    size_t count = 0u;
    for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
        std::error_code fec;
        if (entry.is_regular_file(fec) && entry.path().extension() == ".fitq") {
            found = entry.path().string();
            ++count;
        }
    }
    if (count == 1u) {
        out_fitq_path = found;
        return true;
    }
    return false;
}

inline void qwen4_fitq_resolve_expert_names(int layer, int expert, std::string& out_gu, std::string& out_dn) {
    const std::string prefix = "model.language_model.layers." + std::to_string(layer) +
                               ".mlp.experts." + std::to_string(expert) + ".";
    out_gu = prefix + "gate_up";
    out_dn = prefix + "down";
}

inline void qwen4_fitq_read_exact_as_bf16(
    const FitqFile& ff,
    const std::string& name,
    std::vector<uint16_t>& out) {
    const FitqTensorMeta& m = ff.require_known(name);
    if (m.kind != FitqKind::Exact) {
        throw std::runtime_error("Expected exact FITQ tensor: " + name);
    }
    const size_t nb = static_cast<size_t>(m.parts.at("data").nbytes);
    if (m.dtype == FitqDtype::BF16) {
        if ((nb & 1u) != 0u) throw std::runtime_error("Invalid BF16 byte size for " + name);
        out.resize(nb / 2u);
        if (nb > 0u) ff.read_part(name, "data", out.data(), nb);
        return;
    }
    if (m.dtype == FitqDtype::F32) {
        if ((nb & 3u) != 0u) throw std::runtime_error("Invalid F32 byte size for " + name);
        std::vector<float> tmp(nb / 4u);
        if (nb > 0u) ff.read_part(name, "data", tmp.data(), nb);
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = fitq_f32_to_bf16_rn(tmp[i]);
        return;
    }
    if (m.dtype == FitqDtype::F16) {
        if ((nb & 1u) != 0u) throw std::runtime_error("Invalid F16 byte size for " + name);
        std::vector<uint16_t> tmp(nb / 2u);
        if (nb > 0u) ff.read_part(name, "data", tmp.data(), nb);
        out.resize(tmp.size());
        for (size_t i = 0; i < tmp.size(); ++i) out[i] = fitq_f32_to_bf16_rn(fitq_f16_to_f32(tmp[i]));
        return;
    }
    throw std::runtime_error("Unsupported exact FITQ dtype for BF16 tensor: " + name);
}

inline void qwen4_fitq_dequant_int8row_rows_to_bf16(
    const FitqFile& ff,
    const std::string& name,
    const int64_t* row_indices,
    size_t n_rows,
    uint16_t* out_bf16) {
    const FitqTensorMeta& meta = ff.require_known(name);
    if (meta.kind != FitqKind::Int8Row || meta.shape.size() != 2u) {
        throw std::runtime_error("Expected int8row 2D tensor: " + name);
    }
    const int64_t total_rows = meta.shape[0];
    const size_t d = static_cast<size_t>(meta.shape[1]);
    const uint8_t* u8_base = ff.part_ptr(name, "u8");
    const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(ff.part_ptr(name, "scale"));
    std::vector<uint8_t> tmp_u8;
    if (!u8_base || !sc_base) tmp_u8.resize(d);
    for (size_t i = 0; i < n_rows; ++i) {
        int64_t r = row_indices[i];
        if (r < 0 || r >= total_rows) {
            std::memset(out_bf16 + i * d, 0, d * sizeof(uint16_t));
            continue;
        }
        uint16_t sc_bits = 0u;
        const uint8_t* src = nullptr;
        if (u8_base && sc_base) {
            sc_bits = sc_base[static_cast<size_t>(r)];
            src = u8_base + static_cast<size_t>(r) * d;
        } else {
            ff.read_part(name, "scale", &sc_bits, sizeof(uint16_t), static_cast<size_t>(r) * sizeof(uint16_t));
            ff.read_part(name, "u8", tmp_u8.data(), d, static_cast<size_t>(r) * d);
            src = tmp_u8.data();
        }
        const float sr = fitq_f16_to_f32(sc_bits);
        uint16_t* dst = out_bf16 + i * d;
        for (size_t c = 0; c < d; ++c) {
            dst[c] = fitq_f32_to_bf16_rn(sr * static_cast<float>(static_cast<int>(src[c]) - 128));
        }
    }
}

inline void qwen4_fitq_ple_lookup_bf16(
    const FitqFile& ff,
    const std::vector<std::string>& shard_names,
    int64_t rows_per_shard,
    const int64_t* h_multipliers,
    const int64_t* h_head_vocab_sizes,
    const int64_t* h_head_offsets,
    int32_t eos_token_id,
    const int32_t* tok_hist_in,
    const int32_t* tokens,
    uint32_t T,
    uint16_t* out_bf16) {
    const uint64_t m0 = static_cast<uint64_t>(h_multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(h_multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(h_multipliers[2]);
    const uint64_t eos = static_cast<uint64_t>(eos_token_id);
    const size_t n_shards = shard_names.size();
    uint8_t tmp_row[128];
    for (uint32_t t = 0u; t < T; ++t) {
        const uint64_t x0 = static_cast<uint64_t>(tokens[t]);
        const uint64_t x1 = (t >= 1u) ? static_cast<uint64_t>(tokens[t - 1u])
                                      : ((tok_hist_in[1] >= 0) ? static_cast<uint64_t>(tok_hist_in[1]) : eos);
        const uint64_t x2 = (t >= 2u) ? static_cast<uint64_t>(tokens[t - 2u])
                                      : ((t == 1u) ? ((tok_hist_in[1] >= 0) ? static_cast<uint64_t>(tok_hist_in[1]) : eos)
                                                   : ((tok_hist_in[0] >= 0) ? static_cast<uint64_t>(tok_hist_in[0]) : eos));
        const uint64_t h2 = (x0 * m0) ^ (x1 * m1);
        const uint64_t h3 = h2 ^ (x2 * m2);
        for (uint32_t head = 0u; head < 16u; ++head) {
            const uint64_t raw_h = (head < 8u) ? h2 : h3;
            const uint64_t vs = static_cast<uint64_t>(h_head_vocab_sizes[head]);
            const int64_t global_row = h_head_offsets[head] + static_cast<int64_t>(raw_h % vs);
            const size_t shard_idx = static_cast<size_t>(global_row / rows_per_shard);
            const int64_t local_row = global_row % rows_per_shard;
            uint16_t* dst = out_bf16 + (static_cast<size_t>(t) * 16u + static_cast<size_t>(head)) * 128u;
            if (shard_idx >= n_shards) {
                std::memset(dst, 0, 128u * sizeof(uint16_t));
                continue;
            }
            const std::string& sname = shard_names[shard_idx];
            const uint8_t* u8_base = ff.part_ptr(sname, "u8");
            const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(ff.part_ptr(sname, "scale"));
            uint16_t sc_bits = 0u;
            const uint8_t* src = nullptr;
            if (u8_base && sc_base) {
                sc_bits = sc_base[static_cast<size_t>(local_row)];
                src = u8_base + static_cast<size_t>(local_row) * 128u;
            } else {
                ff.read_part(sname, "scale", &sc_bits, sizeof(uint16_t), static_cast<size_t>(local_row) * sizeof(uint16_t));
                ff.read_part(sname, "u8", tmp_row, 128u, static_cast<size_t>(local_row) * 128u);
                src = tmp_row;
            }
            const float sr = fitq_f16_to_f32(sc_bits);
            for (size_t c = 0u; c < 128u; ++c) {
                dst[c] = fitq_f32_to_bf16_rn(sr * static_cast<float>(static_cast<int>(src[c]) - 128));
            }
        }
    }
}

inline void qwen4_fitq_pack_layer_experts(
    const FitqFile& ff,
    int layer,
    int num_experts,
    int hidden_size,
    int moe_inter,
    Qwen4FitqPackedLayerExperts& out) {
    out = Qwen4FitqPackedLayerExperts{};
    out.num_experts = static_cast<uint32_t>(num_experts);
    out.hidden_size = static_cast<uint32_t>(hidden_size);
    out.moe_inter = static_cast<uint32_t>(moe_inter);
    out.descs.resize(static_cast<size_t>(num_experts));

    size_t gu_stream_words = 0u;
    size_t dn_stream_words = 0u;
    std::string shared_gu_sign_in;
    for (int e = 0; e < num_experts; ++e) {
        std::string gu_name, dn_name;
        qwen4_fitq_resolve_expert_names(layer, e, gu_name, dn_name);
        const FitqTensorMeta& gm = ff.require_known(gu_name);
        const FitqTensorMeta& dm = ff.require_known(dn_name);
        if (gm.kind != FitqKind::Packed || dm.kind != FitqKind::Packed) {
            throw std::runtime_error("Expected packed FITQ expert tensors in layer " + std::to_string(layer));
        }
        if (gm.shape.size() != 2u || gm.shape[0] != 2LL * moe_inter || gm.shape[1] != hidden_size ||
            dm.shape.size() != 2u || dm.shape[0] != hidden_size || dm.shape[1] != moe_inter) {
            throw std::runtime_error("Unexpected FITQ expert shape in layer " + std::to_string(layer));
        }
        if (e == 0) {
            out.gu_rot_in = gm.rot_in;
            out.gu_rot_out = gm.rot_out;
            out.dn_rot_in = dm.rot_in;
            out.dn_rot_out = dm.rot_out;
            out.gu_has_in_signs = gm.has_sign_in;
            out.gu_has_out_signs = gm.parts.count("out_signs") > 0u;
            out.dn_has_in_signs = dm.has_sign_in;
            out.dn_has_out_signs = dm.parts.count("out_signs") > 0u;
            shared_gu_sign_in = gm.sign_in;
            if (gm.has_sign_in) {
                const size_t nw = (static_cast<size_t>(hidden_size) + 31u) / 32u;
                out.gu_in_signs.resize(nw);
                ff.read_part(gm.sign_in, "bits", out.gu_in_signs.data(), nw * sizeof(uint32_t));
            }
        } else {
            if (gm.rot_in != out.gu_rot_in || gm.rot_out != out.gu_rot_out ||
                dm.rot_in != out.dn_rot_in || dm.rot_out != out.dn_rot_out ||
                gm.sign_in != shared_gu_sign_in) {
                throw std::runtime_error("Inconsistent FITQ expert rotation metadata in layer " + std::to_string(layer));
            }
        }
        gu_stream_words += static_cast<size_t>(gm.parts.at("streams").nbytes / 4u);
        dn_stream_words += static_cast<size_t>(dm.parts.at("streams").nbytes / 4u);
    }

    const size_t inter2 = static_cast<size_t>(moe_inter) * 2u;
    const size_t gu_os_words = (inter2 + 31u) / 32u;
    const size_t dn_os_words = (static_cast<size_t>(hidden_size) + 31u) / 32u;
    const size_t dn_is_words = (static_cast<size_t>(moe_inter) + 31u) / 32u;

    out.gu_streams.resize(gu_stream_words);
    out.gu_srow.resize(static_cast<size_t>(num_experts) * inter2);
    if (out.gu_has_out_signs) out.gu_out_signs.resize(static_cast<size_t>(num_experts) * gu_os_words);
    out.dn_streams.resize(dn_stream_words);
    out.dn_srow.resize(static_cast<size_t>(num_experts) * static_cast<size_t>(hidden_size));
    if (out.dn_has_out_signs) out.dn_out_signs.resize(static_cast<size_t>(num_experts) * dn_os_words);
    if (out.dn_has_in_signs) out.dn_in_signs.resize(static_cast<size_t>(num_experts) * dn_is_words);

    auto copy_part = [&](const std::string& tname, const std::string& part, void* dst, size_t nb) {
        if (nb == 0u) return;
        const uint8_t* ptr = ff.part_ptr(tname, part);
        if (ptr != nullptr) {
            std::memcpy(dst, ptr, nb);
        } else {
            ff.read_part(tname, part, dst, nb);
        }
    };

    size_t gu_st_cur = 0u;
    size_t dn_st_cur = 0u;
    for (int e = 0; e < num_experts; ++e) {
        std::string gu_name, dn_name;
        qwen4_fitq_resolve_expert_names(layer, e, gu_name, dn_name);
        const FitqTensorMeta& gm = ff.require_known(gu_name);
        const FitqTensorMeta& dm = ff.require_known(dn_name);
        const FitqCodeSpec* gspec = fitq_code_spec(gm.code);
        const FitqCodeSpec* dspec = fitq_code_spec(dm.code);
        if (!gspec || !dspec) throw std::runtime_error("Missing FITQ code spec for expert");

        Qwen4FitqExpertDesc desc{};
        const size_t gst_n = static_cast<size_t>(gm.parts.at("streams").nbytes / 4u);
        desc.gu_streams_off = gu_st_cur;
        desc.gu_srow_off = static_cast<size_t>(e) * inter2;
        desc.gu_osigns_off = static_cast<size_t>(e) * gu_os_words;
        desc.gu_code_id = fitq_code_to_id(gm.code);
        desc.gu_W = gspec->W;
        desc.gu_unit = gm.unit_f32;
        desc.gu_centre = static_cast<float>(static_cast<double>(gspec->centre256) / 256.0);

        copy_part(gu_name, "streams", out.gu_streams.data() + gu_st_cur, gst_n * sizeof(uint32_t));
        gu_st_cur += gst_n;
        copy_part(gu_name, "s_row", out.gu_srow.data() + desc.gu_srow_off, inter2 * sizeof(uint16_t));
        if (out.gu_has_out_signs) {
            copy_part(gu_name, "out_signs", out.gu_out_signs.data() + desc.gu_osigns_off, gu_os_words * sizeof(uint32_t));
        }

        const size_t dst_n = static_cast<size_t>(dm.parts.at("streams").nbytes / 4u);
        desc.dn_streams_off = dn_st_cur;
        desc.dn_srow_off = static_cast<size_t>(e) * static_cast<size_t>(hidden_size);
        desc.dn_osigns_off = static_cast<size_t>(e) * dn_os_words;
        desc.dn_isigns_off = static_cast<size_t>(e) * dn_is_words;
        desc.dn_code_id = fitq_code_to_id(dm.code);
        desc.dn_W = dspec->W;
        desc.dn_unit = dm.unit_f32;
        desc.dn_centre = static_cast<float>(static_cast<double>(dspec->centre256) / 256.0);

        copy_part(dn_name, "streams", out.dn_streams.data() + dn_st_cur, dst_n * sizeof(uint32_t));
        dn_st_cur += dst_n;
        copy_part(dn_name, "s_row", out.dn_srow.data() + desc.dn_srow_off, static_cast<size_t>(hidden_size) * sizeof(uint16_t));
        if (out.dn_has_out_signs) {
            copy_part(dn_name, "out_signs", out.dn_out_signs.data() + desc.dn_osigns_off, dn_os_words * sizeof(uint32_t));
        }
        if (out.dn_has_in_signs) {
            copy_part(dm.sign_in, "bits", out.dn_in_signs.data() + desc.dn_isigns_off, dn_is_words * sizeof(uint32_t));
        }
        out.descs[static_cast<size_t>(e)] = desc;
    }
}

inline void qwen4_fitq_moe_layer_ref_f32(
    const Qwen4FitqPackedLayerExperts& packed,
    const float* x_f32,
    const int32_t* topk_ids,
    const float* topk_w,
    uint32_t T,
    uint32_t K_top,
    float* y_f32) {
    const uint32_t D = packed.hidden_size;
    const uint32_t inter = packed.moe_inter;
    const uint32_t inter2 = inter * 2u;
    std::fill(y_f32, y_f32 + static_cast<size_t>(T) * D, 0.0f);
    std::vector<float> gu_out(inter2);
    std::vector<float> act(inter);
    std::vector<float> dn_out(D);

    for (uint32_t t = 0u; t < T; ++t) {
        const float* xt = x_f32 + static_cast<size_t>(t) * D;
        float* yt = y_f32 + static_cast<size_t>(t) * D;
        for (uint32_t k = 0u; k < K_top; ++k) {
            const int32_t eid = topk_ids[t * K_top + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= packed.num_experts) continue;
            const float wt = topk_w[t * K_top + k];
            const Qwen4FitqExpertDesc& d = packed.descs[static_cast<size_t>(eid)];

            FitqTensorMeta gm{};
            gm.kind = FitqKind::Packed;
            gm.code = kFitqCodeSpecs[d.gu_code_id].code;
            gm.shape = {static_cast<int64_t>(inter2), static_cast<int64_t>(D)};
            gm.unit = static_cast<double>(d.gu_unit);
            gm.unit_f32 = d.gu_unit;
            gm.rot_in = packed.gu_rot_in;
            gm.rot_out = packed.gu_rot_out;
            gm.has_sign_in = packed.gu_has_in_signs;

            fitq_linear_f32(
                gm,
                reinterpret_cast<const uint8_t*>(packed.gu_streams.data() + d.gu_streams_off),
                packed.gu_srow.data() + d.gu_srow_off,
                packed.gu_has_in_signs ? packed.gu_in_signs.data() : nullptr,
                packed.gu_has_out_signs ? (packed.gu_out_signs.data() + d.gu_osigns_off) : nullptr,
                xt,
                gu_out.data());

            for (uint32_t i = 0u; i < inter; ++i) {
                const float g = gu_out[i];
                const float u = gu_out[inter + i];
                const float silu_g = g / (1.0f + std::exp(-g));
                act[i] = silu_g * u;
            }

            FitqTensorMeta dm{};
            dm.kind = FitqKind::Packed;
            dm.code = kFitqCodeSpecs[d.dn_code_id].code;
            dm.shape = {static_cast<int64_t>(D), static_cast<int64_t>(inter)};
            dm.unit = static_cast<double>(d.dn_unit);
            dm.unit_f32 = d.dn_unit;
            dm.rot_in = packed.dn_rot_in;
            dm.rot_out = packed.dn_rot_out;
            dm.has_sign_in = packed.dn_has_in_signs;

            fitq_linear_f32(
                dm,
                reinterpret_cast<const uint8_t*>(packed.dn_streams.data() + d.dn_streams_off),
                packed.dn_srow.data() + d.dn_srow_off,
                packed.dn_has_in_signs ? (packed.dn_in_signs.data() + d.dn_isigns_off) : nullptr,
                packed.dn_has_out_signs ? (packed.dn_out_signs.data() + d.dn_osigns_off) : nullptr,
                act.data(),
                dn_out.data());

            for (uint32_t i = 0u; i < D; ++i) {
                yt[i] += wt * dn_out[i];
            }
        }
    }
}

}
