#pragma once

#include "fitq2_format.hpp"
#include "safetensors.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {
namespace fitq2 {

inline uint32_t code_idx_from_id(int32_t code_id) {
    for (size_t i = 0u; i < kFitq2CodeCount; ++i) {
        if (FITQ2_CODE_TABLE[i].code_id == code_id) {
            return static_cast<uint32_t>(i);
        }
    }
    throw std::invalid_argument("Unknown FITQ 2.0 code_id: " + std::to_string(code_id));
}

inline float effective_unit(const Fitq2TensorRecord& rec, const Fitq2CodeDesc& desc) noexcept {
    if (rec.has_unit_override) return rec.unit_override;
    if (rec.has_unit) return rec.unit;
    return desc.unit_f32();
}

inline uint16_t f32_to_bf16_rn(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

inline float bf16_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

class Fitq2ModelArchive {
    std::filesystem::path base_dir_;
    Fitq2Manifest manifest_;
    std::vector<SafetensorsFile> shards_;
    bool open_ = false;

public:
    void open(const std::string& model_dir, bool verify_signature = true) {
        base_dir_ = std::filesystem::path(model_dir);
        manifest_ = Fitq2Manifest::load(model_dir, verify_signature);
        shards_.clear();
        shards_.resize(manifest_.meta.shards.size());
        for (size_t i = 0u; i < manifest_.meta.shards.size(); ++i) {
            const std::filesystem::path sp = base_dir_ / manifest_.meta.shards[i].file;
            shards_[i].open(sp.string());
        }
        open_ = true;
    }

    bool is_open() const noexcept { return open_; }
    const Fitq2Manifest& manifest() const noexcept { return manifest_; }

    bool has(const std::string& name) const noexcept {
        return manifest_.tensors.find(name) != manifest_.tensors.end();
    }

    const Fitq2TensorRecord& require(const std::string& name) const {
        auto it = manifest_.tensors.find(name);
        if (it == manifest_.tensors.end()) {
            throw std::runtime_error("Missing FITQ 2.0 tensor in manifest: " + name);
        }
        return it->second;
    }

    const SafetensorsFile& shard_for(const Fitq2TensorRecord& rec) const {
        if (rec.shard < 0 || static_cast<size_t>(rec.shard) >= shards_.size()) {
            throw std::runtime_error("FITQ 2.0 out-of-range shard for tensor: " + rec.name);
        }
        return shards_[static_cast<size_t>(rec.shard)];
    }

    const std::string& part_st_name(const Fitq2TensorRecord& rec, const std::string& part_key) const {
        auto it = rec.parts.find(part_key);
        if (it == rec.parts.end()) {
            throw std::runtime_error("Missing FITQ 2.0 part '" + part_key + "' for tensor: " + rec.name);
        }
        return it->second;
    }

    size_t part_bytes(const std::string& name, const std::string& part_key) const {
        const auto& rec = require(name);
        const auto& sh = shard_for(rec);
        const auto& st_name = part_st_name(rec, part_key);
        return sh.info(st_name).nbytes;
    }

    const uint8_t* part_ptr(const std::string& name, const std::string& part_key) const {
        const auto& rec = require(name);
        const auto& sh = shard_for(rec);
        const auto& st_name = part_st_name(rec, part_key);
        return sh.tensor_ptr(st_name);
    }

    void read_part(const std::string& name, const std::string& part_key, void* dst, size_t nbytes, size_t byte_offset = 0u) const {
        if (nbytes == 0u) return;
        const auto& rec = require(name);
        const auto& sh = shard_for(rec);
        const auto& st_name = part_st_name(rec, part_key);
        sh.read_slice(st_name, byte_offset, dst, nbytes);
    }

    void read_exact_as_bf16(const std::string& name, std::vector<uint16_t>& out) const {
        const auto& rec = require(name);
        if (rec.kind != Fitq2Kind::Exact) {
            throw std::runtime_error("Expected exact FITQ 2.0 tensor: " + name);
        }
        const size_t nb = part_bytes(name, "data");
        if (rec.dtype == Fitq2Dtype::BF16) {
            if ((nb & 1u) != 0u) throw std::runtime_error("Invalid BF16 byte size for " + name);
            out.resize(nb / 2u);
            if (nb > 0u) read_part(name, "data", out.data(), nb);
            return;
        }
        if (rec.dtype == Fitq2Dtype::F32) {
            if ((nb & 3u) != 0u) throw std::runtime_error("Invalid F32 byte size for " + name);
            std::vector<float> tmp(nb / 4u);
            if (nb > 0u) read_part(name, "data", tmp.data(), nb);
            out.resize(tmp.size());
            for (size_t i = 0u; i < tmp.size(); ++i) out[i] = f32_to_bf16_rn(tmp[i]);
            return;
        }
        if (rec.dtype == Fitq2Dtype::F16) {
            if ((nb & 1u) != 0u) throw std::runtime_error("Invalid F16 byte size for " + name);
            std::vector<uint16_t> tmp(nb / 2u);
            if (nb > 0u) read_part(name, "data", tmp.data(), nb);
            out.resize(tmp.size());
            for (size_t i = 0u; i < tmp.size(); ++i) out[i] = f32_to_bf16_rn(f16_to_f32(tmp[i]));
            return;
        }
        throw std::runtime_error("Unsupported exact FITQ 2.0 dtype for BF16 tensor: " + name);
    }

    void read_exact_as_f32(const std::string& name, std::vector<float>& out) const {
        const auto& rec = require(name);
        if (rec.kind != Fitq2Kind::Exact) {
            throw std::runtime_error("Expected exact FITQ 2.0 tensor: " + name);
        }
        const size_t nb = part_bytes(name, "data");
        if (rec.dtype == Fitq2Dtype::F32) {
            if ((nb & 3u) != 0u) throw std::runtime_error("Invalid F32 byte size for " + name);
            out.resize(nb / 4u);
            if (nb > 0u) read_part(name, "data", out.data(), nb);
            return;
        }
        if (rec.dtype == Fitq2Dtype::BF16) {
            if ((nb & 1u) != 0u) throw std::runtime_error("Invalid BF16 byte size for " + name);
            std::vector<uint16_t> tmp(nb / 2u);
            if (nb > 0u) read_part(name, "data", tmp.data(), nb);
            out.resize(tmp.size());
            for (size_t i = 0u; i < tmp.size(); ++i) out[i] = bf16_to_f32(tmp[i]);
            return;
        }
        if (rec.dtype == Fitq2Dtype::F16) {
            if ((nb & 1u) != 0u) throw std::runtime_error("Invalid F16 byte size for " + name);
            std::vector<uint16_t> tmp(nb / 2u);
            if (nb > 0u) read_part(name, "data", tmp.data(), nb);
            out.resize(tmp.size());
            for (size_t i = 0u; i < tmp.size(); ++i) out[i] = f16_to_f32(tmp[i]);
            return;
        }
        throw std::runtime_error("Unsupported exact FITQ 2.0 dtype for F32 tensor: " + name);
    }

    void read_exact_as_i64(const std::string& name, std::vector<int64_t>& out) const {
        const auto& rec = require(name);
        if (rec.kind != Fitq2Kind::Exact) {
            throw std::runtime_error("Expected exact FITQ 2.0 tensor: " + name);
        }
        const size_t nb = part_bytes(name, "data");
        if ((nb & 7u) != 0u) throw std::runtime_error("Invalid I64 byte size for " + name);
        out.resize(nb / 8u);
        if (nb > 0u) read_part(name, "data", out.data(), nb);
    }

    void read_int8row_as_bf16(const std::string& name, std::vector<uint16_t>& out) const {
        const auto& rec = require(name);
        if (rec.kind != Fitq2Kind::Int8Row || rec.shape.size() != 2u) {
            throw std::runtime_error("Expected int8row 2D FITQ 2.0 tensor: " + name);
        }
        const size_t rows = static_cast<size_t>(rec.shape[0]);
        const size_t cols = static_cast<size_t>(rec.shape[1]);
        std::vector<uint8_t> u8(rows * cols);
        std::vector<uint16_t> sc(rows);
        read_part(name, "u8", u8.data(), u8.size());
        read_part(name, "scale", sc.data(), sc.size() * sizeof(uint16_t));
        out.resize(rows * cols);
        for (size_t r = 0u; r < rows; ++r) {
            const float sr = f16_to_f32(sc[r]);
            const uint8_t* src = u8.data() + r * cols;
            uint16_t* dst = out.data() + r * cols;
            for (size_t c = 0u; c < cols; ++c) {
                dst[c] = f32_to_bf16_rn(sr * static_cast<float>(static_cast<int>(src[c]) - 128));
            }
        }
    }

    void dequant_int8row_rows_to_bf16(
        const std::string& name,
        const int64_t* row_indices,
        size_t n_rows,
        uint16_t* out_bf16) const {
        const auto& rec = require(name);
        if (rec.kind != Fitq2Kind::Int8Row || rec.shape.size() != 2u) {
            throw std::runtime_error("Expected int8row 2D FITQ 2.0 tensor: " + name);
        }
        const int64_t total_rows = rec.shape[0];
        const size_t d = static_cast<size_t>(rec.shape[1]);
        const uint8_t* u8_base = part_ptr(name, "u8");
        const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(part_ptr(name, "scale"));
        std::vector<uint8_t> tmp_u8;
        if (!u8_base || !sc_base) tmp_u8.resize(d);
        for (size_t i = 0u; i < n_rows; ++i) {
            const int64_t r = row_indices[i];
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
                read_part(name, "scale", &sc_bits, sizeof(uint16_t), static_cast<size_t>(r) * sizeof(uint16_t));
                read_part(name, "u8", tmp_u8.data(), d, static_cast<size_t>(r) * d);
                src = tmp_u8.data();
            }
            const float sr = f16_to_f32(sc_bits);
            uint16_t* dst = out_bf16 + i * d;
            for (size_t c = 0u; c < d; ++c) {
                dst[c] = f32_to_bf16_rn(sr * static_cast<float>(static_cast<int>(src[c]) - 128));
            }
        }
    }
};

inline void qwen4_fitq2_ple_lookup_bf16(
    const Fitq2ModelArchive& ar,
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
            const uint8_t* u8_base = ar.part_ptr(sname, "u8");
            const uint16_t* sc_base = reinterpret_cast<const uint16_t*>(ar.part_ptr(sname, "scale"));
            uint16_t sc_bits = 0u;
            const uint8_t* src = nullptr;
            if (u8_base && sc_base) {
                sc_bits = sc_base[static_cast<size_t>(local_row)];
                src = u8_base + static_cast<size_t>(local_row) * 128u;
            } else {
                ar.read_part(sname, "scale", &sc_bits, sizeof(uint16_t), static_cast<size_t>(local_row) * sizeof(uint16_t));
                ar.read_part(sname, "u8", tmp_row, 128u, static_cast<size_t>(local_row) * 128u);
                src = tmp_row;
            }
            const float sr = f16_to_f32(sc_bits);
            for (size_t c = 0u; c < 128u; ++c) {
                dst[c] = f32_to_bf16_rn(sr * static_cast<float>(static_cast<int>(src[c]) - 128));
            }
        }
    }
}

inline void qwen4_fitq2_pack_layer_experts(
    const Fitq2ModelArchive& ar,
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
        if (!ar.has(gu_name) && ar.has(gu_name + ".weight")) gu_name += ".weight";
        if (!ar.has(dn_name) && ar.has(dn_name + ".weight")) dn_name += ".weight";
        const auto& gm = ar.require(gu_name);
        const auto& dm = ar.require(dn_name);
        if (gm.kind != Fitq2Kind::Packed || dm.kind != Fitq2Kind::Packed) {
            throw std::runtime_error("Expected packed FITQ 2.0 expert tensors in layer " + std::to_string(layer));
        }
        if (gm.shape.size() != 2u || gm.shape[0] != 2LL * moe_inter || gm.shape[1] != hidden_size ||
            dm.shape.size() != 2u || dm.shape[0] != hidden_size || dm.shape[1] != moe_inter) {
            throw std::runtime_error("Unexpected FITQ 2.0 expert shape in layer " + std::to_string(layer));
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
                ar.read_part(gm.sign_in, "bits", out.gu_in_signs.data(), nw * sizeof(uint32_t));
            }
        } else {
            if (gm.rot_in != out.gu_rot_in || gm.rot_out != out.gu_rot_out ||
                dm.rot_in != out.dn_rot_in || dm.rot_out != out.dn_rot_out ||
                gm.sign_in != shared_gu_sign_in) {
                throw std::runtime_error("Inconsistent FITQ 2.0 expert rotation metadata in layer " + std::to_string(layer));
            }
        }
        gu_stream_words += ar.part_bytes(gu_name, "streams") / 4u;
        dn_stream_words += ar.part_bytes(dn_name, "streams") / 4u;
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

    size_t gu_st_cur = 0u;
    size_t dn_st_cur = 0u;
    for (int e = 0; e < num_experts; ++e) {
        std::string gu_name, dn_name;
        qwen4_fitq_resolve_expert_names(layer, e, gu_name, dn_name);
        if (!ar.has(gu_name) && ar.has(gu_name + ".weight")) gu_name += ".weight";
        if (!ar.has(dn_name) && ar.has(dn_name + ".weight")) dn_name += ".weight";
        const auto& gm = ar.require(gu_name);
        const auto& dm = ar.require(dn_name);
        const uint32_t gci = code_idx_from_id(gm.code_id);
        const uint32_t dci = code_idx_from_id(dm.code_id);
        const auto& gdesc = FITQ2_CODE_TABLE[gci];
        const auto& ddesc = FITQ2_CODE_TABLE[dci];

        Qwen4FitqExpertDesc desc{};
        const size_t gst_n = ar.part_bytes(gu_name, "streams") / 4u;
        desc.gu_streams_off = gu_st_cur;
        desc.gu_srow_off = static_cast<size_t>(e) * inter2;
        desc.gu_osigns_off = static_cast<size_t>(e) * gu_os_words;
        desc.gu_code_id = gci;
        desc.gu_W = static_cast<uint32_t>(gdesc.words());
        desc.gu_unit = effective_unit(gm, gdesc);
        desc.gu_centre = gdesc.centre;

        ar.read_part(gu_name, "streams", out.gu_streams.data() + gu_st_cur, gst_n * sizeof(uint32_t));
        gu_st_cur += gst_n;
        ar.read_part(gu_name, "s_row", out.gu_srow.data() + desc.gu_srow_off, inter2 * sizeof(uint16_t));
        if (out.gu_has_out_signs) {
            ar.read_part(gu_name, "out_signs", out.gu_out_signs.data() + desc.gu_osigns_off, gu_os_words * sizeof(uint32_t));
        }

        const size_t dst_n = ar.part_bytes(dn_name, "streams") / 4u;
        desc.dn_streams_off = dn_st_cur;
        desc.dn_srow_off = static_cast<size_t>(e) * static_cast<size_t>(hidden_size);
        desc.dn_osigns_off = static_cast<size_t>(e) * dn_os_words;
        desc.dn_isigns_off = static_cast<size_t>(e) * dn_is_words;
        desc.dn_code_id = dci;
        desc.dn_W = static_cast<uint32_t>(ddesc.words());
        desc.dn_unit = effective_unit(dm, ddesc);
        desc.dn_centre = ddesc.centre;

        ar.read_part(dn_name, "streams", out.dn_streams.data() + dn_st_cur, dst_n * sizeof(uint32_t));
        dn_st_cur += dst_n;
        ar.read_part(dn_name, "s_row", out.dn_srow.data() + desc.dn_srow_off, static_cast<size_t>(hidden_size) * sizeof(uint16_t));
        if (out.dn_has_out_signs) {
            ar.read_part(dn_name, "out_signs", out.dn_out_signs.data() + desc.dn_osigns_off, dn_os_words * sizeof(uint32_t));
        }
        if (out.dn_has_in_signs) {
            ar.read_part(dm.sign_in, "bits", out.dn_in_signs.data() + desc.dn_isigns_off, dn_is_words * sizeof(uint32_t));
        }
        out.descs[static_cast<size_t>(e)] = desc;
    }
}

}
}
