#pragma once

#include "fitq2_format.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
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

inline uint16_t load_u16_unaligned(const uint8_t* base, size_t elem_idx) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, base + elem_idx * sizeof(uint16_t), sizeof(uint16_t));
    return v;
}

inline uint32_t swar_decode4_u8(const Fitq2CodeDesc& c, const uint32_t* tile_words, uint32_t step) noexcept {
    static constexpr uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const uint32_t v = static_cast<uint32_t>(c.V);
    const uint32_t t = (step << 2u) / v;
    const uint32_t group = ((step << 2u) % v) >> 2u;
    const uint32_t cw = static_cast<uint32_t>(c.coarse_words());
    const uint32_t end = static_cast<uint32_t>(c.kS) * (t + 1u);
    const uint32_t w = (end - 1u) >> 5u;
    const uint32_t w_prev = (w > 0u) ? (w - 1u) : (cw - 1u);
    const uint32_t sh = ((w + 1u) << 5u) - end;
    const uint32_t prev = tile_words[w_prev];
    const uint32_t cur = tile_words[w];
    uint32_t x = (sh == 0u) ? cur : ((prev << (32u - sh)) | (cur >> sh));
    if (c.L < 32) {
        x &= (0xFFFFFFFFu >> (32u - static_cast<uint32_t>(c.L)));
    }
    const uint32_t phase = t & 3u;
    const uint32_t A = x * k0[phase];
    const uint32_t B = x * k1[phase];
    if (c.family == Family::v16_lin) {
        return (A >> (group << 1u)) & 0x03030303u;
    }
    if (c.family == Family::v16_tern) {
        const uint32_t q = (A >> (group << 1u)) & 0x03030303u;
        return (q & 0x01010101u) + ((q >> 1u) & 0x01010101u);
    }
    if (c.family == Family::u4_v8) {
        return (A >> (group << 2u)) & 0x0F0F0F0Fu;
    }
    const uint32_t U = (group != 0u) ? B : A;
    uint32_t cv = (U & 0x0F0F0F0Fu) + ((U >> 4u) & 0x0F0F0F0Fu);
    if (c.family == Family::q3 || c.family == Family::q4) {
        cv += (B & 0x0F0F0F0Fu);
    }
    if (c.family == Family::q4) {
        cv += ((B >> 4u) & 0x0F0F0F0Fu);
    }
    uint32_t fv = 0u;
    if (c.fine_bits == 1) {
        fv = (tile_words[cw + (t >> 3u)] >> (t & 7u)) & 0x01010101u;
    } else if (c.fine_bits == 2) {
        fv = (tile_words[cw + (t >> 2u)] >> ((t & 3u) << 1u)) & 0x03030303u;
    } else if (c.fine_bits == 3) {
        const uint32_t base = cw + 3u * (t >> 3u);
        const uint32_t s = t & 7u;
        if (s < 6u) {
            fv = (tile_words[base + (s >> 1u)] >> (3u * (s & 1u))) & 0x07070707u;
        } else if (s == 6u) {
            fv = ((tile_words[base] >> 6u) & 0x03030303u) |
                 ((tile_words[base + 1u] >> 4u) & 0x04040404u);
        } else {
            fv = ((tile_words[base + 1u] >> 7u) & 0x01010101u) |
                 ((tile_words[base + 2u] >> 5u) & 0x06060606u);
        }
    } else if (c.fine_bits == 4) {
        fv = (tile_words[cw + (t >> 1u)] >> ((t & 1u) << 2u)) & 0x0F0F0F0Fu;
    }
    return static_cast<uint32_t>(c.sc) * cv + static_cast<uint32_t>(c.delta) * fv;
}

class Fitq2ModelArchive {
    std::filesystem::path base_dir_;
    Fitq2Manifest manifest_;
    std::vector<SafetensorsFile> shards_;
    bool open_ = false;

public:
    void close() noexcept {
        shards_.clear();
        manifest_ = Fitq2Manifest{};
        base_dir_.clear();
        open_ = false;
    }

    void open(const std::string& model_dir, bool verify_signature = true, bool verify_shards = false) {
        close();
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path base(model_dir);
        if (fs::is_regular_file(base, ec) && !ec) {
            base = base.parent_path();
        }
        const fs::path base_canon = fs::weakly_canonical(base, ec);
        if (ec) {
            throw std::runtime_error("FITQ 2.0 failed to resolve model directory: " + model_dir);
        }
        manifest_ = Fitq2Manifest::load(model_dir, verify_signature);
        shards_.resize(manifest_.meta.shards.size());
        for (size_t i = 0u; i < manifest_.meta.shards.size(); ++i) {
            const auto& se = manifest_.meta.shards[i];
            if (!detail::is_safe_shard_relpath(se.file)) {
                throw std::runtime_error("FITQ 2.0 unsafe shard path: " + se.file);
            }
            const fs::path full = base / fs::path(se.file);
            const fs::path parent_canon = fs::weakly_canonical(full.parent_path(), ec);
            if (ec) {
                throw std::runtime_error("FITQ 2.0 failed to resolve shard directory: " + se.file);
            }
            auto b_it = base_canon.begin();
            auto p_it = parent_canon.begin();
            for (; b_it != base_canon.end(); ++b_it, ++p_it) {
                if (p_it == parent_canon.end() || *b_it != *p_it) {
                    throw std::runtime_error("FITQ 2.0 shard path escapes model directory: " + se.file);
                }
            }
            const std::string resolved_shard = (parent_canon / full.filename()).string();
            if (verify_shards) {
                if (!detail::is_lower_hex64(se.sha256)) {
                    throw std::runtime_error("FITQ 2.0 missing or invalid shard sha256: " + se.file);
                }
                std::ifstream sf(resolved_shard, std::ios::binary);
                if (!sf) {
                    throw std::runtime_error("FITQ 2.0 failed to open shard for sha256 verification: " + se.file);
                }
                detail::Sha256 hasher;
                std::vector<char> buf(1u << 20);
                while (sf) {
                    sf.read(buf.data(), static_cast<std::streamsize>(buf.size()));
                    const std::streamsize got = sf.gcount();
                    if (got > 0) hasher.update(buf.data(), static_cast<size_t>(got));
                }
                if (hasher.finalize_hex() != se.sha256) {
                    throw std::runtime_error("FITQ 2.0 shard sha256 mismatch: " + se.file);
                }
            }
            shards_[i].open(resolved_shard);
        }
        base_dir_ = base;
        open_ = true;
    }

    bool is_open() const noexcept { return open_; }
    const Fitq2Manifest& manifest() const noexcept { return manifest_; }

    bool has(const std::string& name) const noexcept {
        return open_ && manifest_.tensors.find(name) != manifest_.tensors.end();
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

    size_t part_nbytes(const std::string& name, const std::string& part_key) const {
        return part_bytes(name, part_key);
    }

    const uint8_t* part_ptr(const std::string& name, const std::string& part_key) const {
        const auto& rec = require(name);
        const auto& sh = shard_for(rec);
        const auto& st_name = part_st_name(rec, part_key);
        return sh.tensor_ptr(st_name);
    }

    const std::string& part_dtype(const std::string& name, const std::string& part_key) const {
        const auto& rec = require(name);
        const auto& sh = shard_for(rec);
        const auto& st_name = part_st_name(rec, part_key);
        return sh.info(st_name).dtype;
    }

    void read_srow_as_f16(const std::string& name, uint16_t* dst, size_t count) const {
        const auto& rec = require(name);
        const auto& sh = shard_for(rec);
        const auto& st_name = part_st_name(rec, "s_row");
        const auto& info = sh.info(st_name);
        const uint8_t* ptr = sh.tensor_ptr(st_name);
        if (ptr != nullptr) {
            convert_srow_to_f16(info.dtype, ptr, info.nbytes, dst, count);
        } else {
            std::vector<uint8_t> raw(info.nbytes);
            if (info.nbytes > 0u) sh.read_into(st_name, raw.data(), info.nbytes);
            convert_srow_to_f16(info.dtype, raw.data(), raw.size(), dst, count);
        }
    }

    void read_part(const std::string& name, const std::string& part_key, void* dst, size_t nbytes, size_t byte_offset = 0u) const {
        if (nbytes == 0u) return;
        const auto& rec = require(name);
        const auto& sh = shard_for(rec);
        const auto& st_name = part_st_name(rec, part_key);
        const auto& info = sh.info(st_name);
        if (byte_offset > info.nbytes || nbytes > info.nbytes - byte_offset) {
            throw std::out_of_range("FITQ 2.0 read_part out of bounds for " + name + "." + part_key);
        }
        if (byte_offset == 0u && nbytes == info.nbytes) {
            sh.read_into(st_name, dst, nbytes);
        } else {
            sh.read_slice(st_name, byte_offset, dst, nbytes);
        }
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
        const size_t total = checked_mul(rows, cols, "int8row dequant elements");
        std::vector<uint8_t> u8(total);
        std::vector<uint16_t> sc(rows);
        read_part(name, "u8", u8.data(), u8.size());
        read_part(name, "scale", sc.data(), sc.size() * sizeof(uint16_t));
        out.resize(total);
        for (size_t r = 0u; r < rows; ++r) {
            const float sr = f16_to_f32(sc[r]);
            const uint8_t* src = u8.data() + r * cols;
            uint16_t* dst = out.data() + r * cols;
            for (size_t c = 0u; c < cols; ++c) {
                dst[c] = f32_to_bf16_rn(sr * static_cast<float>(static_cast<int>(src[c]) - 128));
            }
        }
    }

    void dequant_int8row_all_to_bf16(const std::string& name, std::vector<uint16_t>& out_bf16) const {
        read_int8row_as_bf16(name, out_bf16);
    }

    void read_ple_rows_to_bf16(
        const std::string& name,
        const int64_t* row_indices,
        size_t n_rows,
        uint16_t* out_bf16,
        float weight_scale = 1.0f) const {
        const auto& rec = require(name);
        if (rec.kind == Fitq2Kind::Int8Row) {
            dequant_int8row_rows_to_bf16(name, row_indices, n_rows, out_bf16);
            return;
        }
        if (rec.kind != Fitq2Kind::Exact || rec.shape.size() != 2u) {
            throw std::runtime_error("Expected int8row or exact 2D FITQ 2.0 tensor: " + name);
        }
        const int64_t total_rows = rec.shape[0];
        const size_t d = static_cast<size_t>(rec.shape[1]);
        const uint8_t* data_base = part_ptr(name, "data");
        if (rec.dtype == Fitq2Dtype::F8_E4M3) {
            std::vector<uint8_t> tmp;
            if (!data_base) tmp.resize(d);
            for (size_t i = 0u; i < n_rows; ++i) {
                const int64_t r = row_indices[i];
                uint16_t* dst = out_bf16 + i * d;
                if (r < 0 || r >= total_rows) {
                    std::memset(dst, 0, d * sizeof(uint16_t));
                    continue;
                }
                const uint8_t* src = nullptr;
                if (data_base) {
                    src = data_base + static_cast<size_t>(r) * d;
                } else {
                    read_part(name, "data", tmp.data(), d, static_cast<size_t>(r) * d);
                    src = tmp.data();
                }
                for (size_t c = 0u; c < d; ++c) {
                    dst[c] = f32_to_bf16_rn(fitq_f8_e4m3_to_f32(src[c]) * weight_scale);
                }
            }
            return;
        }
        if (rec.dtype == Fitq2Dtype::BF16) {
            const size_t row_bytes = d * sizeof(uint16_t);
            for (size_t i = 0u; i < n_rows; ++i) {
                const int64_t r = row_indices[i];
                uint16_t* dst = out_bf16 + i * d;
                if (r < 0 || r >= total_rows) {
                    std::memset(dst, 0, row_bytes);
                    continue;
                }
                if (data_base) {
                    std::memcpy(dst, data_base + static_cast<size_t>(r) * row_bytes, row_bytes);
                } else {
                    read_part(name, "data", dst, row_bytes, static_cast<size_t>(r) * row_bytes);
                }
            }
            return;
        }
        if (rec.dtype == Fitq2Dtype::F16) {
            const size_t row_bytes = d * sizeof(uint16_t);
            std::vector<uint16_t> tmp;
            if (!data_base) tmp.resize(d);
            for (size_t i = 0u; i < n_rows; ++i) {
                const int64_t r = row_indices[i];
                uint16_t* dst = out_bf16 + i * d;
                if (r < 0 || r >= total_rows) {
                    std::memset(dst, 0, row_bytes);
                    continue;
                }
                if (data_base) {
                    const uint8_t* src = data_base + static_cast<size_t>(r) * row_bytes;
                    for (size_t c = 0u; c < d; ++c) {
                        dst[c] = f32_to_bf16_rn(f16_to_f32(load_u16_unaligned(src, c)));
                    }
                } else {
                    read_part(name, "data", tmp.data(), row_bytes, static_cast<size_t>(r) * row_bytes);
                    for (size_t c = 0u; c < d; ++c) {
                        dst[c] = f32_to_bf16_rn(f16_to_f32(tmp[c]));
                    }
                }
            }
            return;
        }
        if (rec.dtype == Fitq2Dtype::F32) {
            const size_t row_bytes = d * sizeof(float);
            std::vector<float> tmp(d);
            for (size_t i = 0u; i < n_rows; ++i) {
                const int64_t r = row_indices[i];
                uint16_t* dst = out_bf16 + i * d;
                if (r < 0 || r >= total_rows) {
                    std::memset(dst, 0, d * sizeof(uint16_t));
                    continue;
                }
                if (data_base) {
                    std::memcpy(tmp.data(), data_base + static_cast<size_t>(r) * row_bytes, row_bytes);
                } else {
                    read_part(name, "data", tmp.data(), row_bytes, static_cast<size_t>(r) * row_bytes);
                }
                for (size_t c = 0u; c < d; ++c) {
                    dst[c] = f32_to_bf16_rn(tmp[c]);
                }
            }
            return;
        }
        throw std::runtime_error("Unsupported exact FITQ 2.0 PLE shard dtype for " + name);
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
        const uint8_t* sc_base = part_ptr(name, "scale");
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
                sc_bits = load_u16_unaligned(sc_base, static_cast<size_t>(r));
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

using Fitq2Store = Fitq2ModelArchive;

inline void ple_lookup_bf16(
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
    uint16_t* out_bf16,
    float weight_scale = 1.0f) {
    const uint64_t m0 = static_cast<uint64_t>(h_multipliers[0]);
    const uint64_t m1 = static_cast<uint64_t>(h_multipliers[1]);
    const uint64_t m2 = static_cast<uint64_t>(h_multipliers[2]);
    const int64_t eos = static_cast<int64_t>(eos_token_id);
    const size_t n_shards = shard_names.size();
    auto get_hist = [&](int idx) noexcept -> int64_t {
        if (idx == 0) return (tok_hist_in[0] >= 0) ? static_cast<int64_t>(tok_hist_in[0]) : eos;
        if (idx == 1) return (tok_hist_in[1] >= 0) ? static_cast<int64_t>(tok_hist_in[1]) : eos;
        return static_cast<int64_t>(tokens[idx - 2]);
    };
    for (uint32_t t = 0u; t < T; ++t) {
        const int cur_idx = static_cast<int>(t) + 2;
        const int64_t s0 = get_hist(cur_idx);
        const int64_t prev1 = get_hist(cur_idx - 1);
        const int64_t prev2 = get_hist(cur_idx - 2);
        const int64_t s1 = (prev1 == eos) ? eos : prev1;
        const int64_t s2 = (prev1 == eos || prev2 == eos) ? eos : prev2;
        const uint64_t h2 = (static_cast<uint64_t>(s0) * m0) ^ (static_cast<uint64_t>(s1) * m1);
        const uint64_t h3 = h2 ^ (static_cast<uint64_t>(s2) * m2);
        for (uint32_t head = 0u; head < 16u; ++head) {
            const int64_t mixed = static_cast<int64_t>((head < 8u) ? h2 : h3);
            const int64_t vs = h_head_vocab_sizes[head];
            int64_t r = mixed % vs;
            if (r < 0) r += vs;
            const int64_t global_row = h_head_offsets[head] + r;
            const size_t shard_idx = static_cast<size_t>(global_row / rows_per_shard);
            const int64_t local_row = global_row % rows_per_shard;
            uint16_t* dst = out_bf16 + (static_cast<size_t>(t) * 16u + static_cast<size_t>(head)) * 128u;
            if (global_row < 0 || shard_idx >= n_shards) {
                std::memset(dst, 0, 128u * sizeof(uint16_t));
                continue;
            }
            ar.read_ple_rows_to_bf16(shard_names[shard_idx], &local_row, 1u, dst, weight_scale);
        }
    }
}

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
    uint16_t* out_bf16,
    float weight_scale = 1.0f) {
    ple_lookup_bf16(
        ar, shard_names, rows_per_shard, h_multipliers, h_head_vocab_sizes,
        h_head_offsets, eos_token_id, tok_hist_in, tokens, T, out_bf16, weight_scale);
}

template <typename ResolveFn>
inline void pack_layer_experts(
    const Fitq2ModelArchive& store,
    int num_experts,
    uint32_t w1_rows,
    uint32_t w1_cols,
    uint32_t w2_rows,
    uint32_t w2_cols,
    ResolveFn&& resolve_names,
    Qwen4FitqPackedLayerExperts& out,
    bool use_dense_code_idx = false) {
    out = Qwen4FitqPackedLayerExperts{};
    out.num_experts = static_cast<uint32_t>(num_experts);
    out.hidden_size = w2_rows;
    out.moe_inter = w2_cols;
    out.descs.resize(static_cast<size_t>(num_experts));

    size_t w1_stream_words = 0u;
    size_t w2_stream_words = 0u;
    std::string shared_w1_sign_in;
    for (int e = 0; e < num_experts; ++e) {
        std::string w1_name, w2_name;
        resolve_names(e, w1_name, w2_name);
        const auto& gm = store.require(w1_name);
        const auto& dm = store.require(w2_name);
        if (gm.kind != Fitq2Kind::Packed || dm.kind != Fitq2Kind::Packed) {
            throw std::runtime_error("FITQ 2.0 expected packed expert tensors: " + w1_name);
        }
        if (gm.shape.size() != 2u || gm.shape[0] != static_cast<int64_t>(w1_rows) || gm.shape[1] != static_cast<int64_t>(w1_cols) ||
            dm.shape.size() != 2u || dm.shape[0] != static_cast<int64_t>(w2_rows) || dm.shape[1] != static_cast<int64_t>(w2_cols)) {
            throw std::runtime_error("FITQ 2.0 unexpected expert shape: " + w1_name);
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
            shared_w1_sign_in = gm.sign_in;
            if (gm.has_sign_in) {
                const size_t nw = (static_cast<size_t>(w1_cols) + 31u) / 32u;
                out.gu_in_signs.resize(nw);
                store.read_part(gm.sign_in, "bits", out.gu_in_signs.data(), nw * sizeof(uint32_t));
            }
        } else {
            if (gm.rot_in != out.gu_rot_in || gm.rot_out != out.gu_rot_out ||
                dm.rot_in != out.dn_rot_in || dm.rot_out != out.dn_rot_out ||
                gm.sign_in != shared_w1_sign_in ||
                (gm.parts.count("out_signs") > 0u) != out.gu_has_out_signs ||
                dm.has_sign_in != out.dn_has_in_signs ||
                (dm.parts.count("out_signs") > 0u) != out.dn_has_out_signs) {
                throw std::runtime_error("FITQ 2.0 inconsistent expert rotation metadata: " + w1_name);
            }
        }
        w1_stream_words += store.part_nbytes(w1_name, "streams") / sizeof(uint32_t);
        w2_stream_words += store.part_nbytes(w2_name, "streams") / sizeof(uint32_t);
    }

    const size_t w1_os_words = (static_cast<size_t>(w1_rows) + 31u) / 32u;
    const size_t w2_os_words = (static_cast<size_t>(w2_rows) + 31u) / 32u;
    const size_t w2_is_words = (static_cast<size_t>(w2_cols) + 31u) / 32u;

    out.gu_streams.resize(w1_stream_words);
    out.gu_srow.resize(static_cast<size_t>(num_experts) * static_cast<size_t>(w1_rows));
    if (out.gu_has_out_signs) out.gu_out_signs.resize(static_cast<size_t>(num_experts) * w1_os_words);
    out.dn_streams.resize(w2_stream_words);
    out.dn_srow.resize(static_cast<size_t>(num_experts) * static_cast<size_t>(w2_rows));
    if (out.dn_has_out_signs) out.dn_out_signs.resize(static_cast<size_t>(num_experts) * w2_os_words);
    if (out.dn_has_in_signs) out.dn_in_signs.resize(static_cast<size_t>(num_experts) * w2_is_words);

    auto copy_part = [&](const std::string& tname, const std::string& part, void* dst, size_t nb) {
        if (nb == 0u) return;
        const size_t avail = store.part_nbytes(tname, part);
        if (avail != nb) {
            throw std::runtime_error("FITQ 2.0 part byte size mismatch for " + tname + "." + part);
        }
        const uint8_t* ptr = store.part_ptr(tname, part);
        if (ptr != nullptr) {
            std::memcpy(dst, ptr, nb);
        } else {
            store.read_part(tname, part, dst, nb);
        }
    };

    size_t w1_st_cur = 0u;
    size_t w2_st_cur = 0u;
    for (int e = 0; e < num_experts; ++e) {
        std::string w1_name, w2_name;
        resolve_names(e, w1_name, w2_name);
        const auto& gm = store.require(w1_name);
        const auto& dm = store.require(w2_name);
        const uint32_t gci = code_idx_from_id(gm.code_id);
        const uint32_t dci = code_idx_from_id(dm.code_id);
        const Fitq2CodeDesc& gspec = FITQ2_CODE_TABLE[gci];
        const Fitq2CodeDesc& dspec = FITQ2_CODE_TABLE[dci];

        Qwen4FitqExpertDesc desc{};
        const size_t expect_gst_bytes = packed_stream_bytes(gspec, w1_rows, w1_cols);
        const size_t gst_n = expect_gst_bytes / sizeof(uint32_t);
        if (w1_st_cur + gst_n > out.gu_streams.size()) {
            throw std::runtime_error("FITQ 2.0 expert w1 stream size overflow: " + w1_name);
        }
        desc.gu_streams_off = w1_st_cur;
        desc.gu_srow_off = static_cast<size_t>(e) * static_cast<size_t>(w1_rows);
        desc.gu_osigns_off = static_cast<size_t>(e) * w1_os_words;
        desc.gu_code_id = use_dense_code_idx ? gci : static_cast<uint32_t>(gspec.code_id);
        desc.gu_W = static_cast<uint32_t>(gspec.words());
        desc.gu_unit = effective_unit(gm, gspec);
        desc.gu_centre = gspec.centre;

        copy_part(w1_name, "streams", out.gu_streams.data() + w1_st_cur, expect_gst_bytes);
        w1_st_cur += gst_n;
        store.read_srow_as_f16(w1_name, out.gu_srow.data() + desc.gu_srow_off, static_cast<size_t>(w1_rows));
        if (out.gu_has_out_signs) {
            copy_part(w1_name, "out_signs", out.gu_out_signs.data() + desc.gu_osigns_off, w1_os_words * sizeof(uint32_t));
        }

        const size_t expect_dst_bytes = packed_stream_bytes(dspec, w2_rows, w2_cols);
        const size_t dst_n = expect_dst_bytes / sizeof(uint32_t);
        if (w2_st_cur + dst_n > out.dn_streams.size()) {
            throw std::runtime_error("FITQ 2.0 expert w2 stream size overflow: " + w2_name);
        }
        desc.dn_streams_off = w2_st_cur;
        desc.dn_srow_off = static_cast<size_t>(e) * static_cast<size_t>(w2_rows);
        desc.dn_osigns_off = static_cast<size_t>(e) * w2_os_words;
        desc.dn_isigns_off = static_cast<size_t>(e) * w2_is_words;
        desc.dn_code_id = use_dense_code_idx ? dci : static_cast<uint32_t>(dspec.code_id);
        desc.dn_W = static_cast<uint32_t>(dspec.words());
        desc.dn_unit = effective_unit(dm, dspec);
        desc.dn_centre = dspec.centre;

        copy_part(w2_name, "streams", out.dn_streams.data() + w2_st_cur, expect_dst_bytes);
        w2_st_cur += dst_n;
        store.read_srow_as_f16(w2_name, out.dn_srow.data() + desc.dn_srow_off, static_cast<size_t>(w2_rows));
        if (out.dn_has_out_signs) {
            copy_part(w2_name, "out_signs", out.dn_out_signs.data() + desc.dn_osigns_off, w2_os_words * sizeof(uint32_t));
        }
        if (out.dn_has_in_signs) {
            copy_part(dm.sign_in, "bits", out.dn_in_signs.data() + desc.dn_isigns_off, w2_is_words * sizeof(uint32_t));
        }
        out.descs[static_cast<size_t>(e)] = desc;
    }
}

inline void interleave_split_gu_streams_input_major(
    const uint32_t* gate_words,
    const uint32_t* up_words,
    uint32_t* dst_words,
    uint32_t half_rows,
    uint32_t cols,
    uint32_t tile_words) {
    const size_t half_tn = static_cast<size_t>(half_rows) / 16u;
    const size_t tiles_k = static_cast<size_t>(cols) / 16u;
    const size_t strip_words = half_tn * static_cast<size_t>(tile_words);
    const size_t strip_bytes = strip_words * sizeof(uint32_t);
    for (size_t tk = 0u; tk < tiles_k; ++tk) {
        std::memcpy(dst_words + (tk * 2u) * strip_words, gate_words + tk * strip_words, strip_bytes);
        std::memcpy(dst_words + (tk * 2u + 1u) * strip_words, up_words + tk * strip_words, strip_bytes);
    }
}

inline void concat_out_signs_bits(
    const uint32_t* gate_bits,
    const uint32_t* up_bits,
    uint32_t* dst_bits,
    uint32_t half_rows) {
    const size_t total_words = (static_cast<size_t>(half_rows) * 2u + 31u) / 32u;
    if ((half_rows & 31u) == 0u) {
        const size_t half_words = static_cast<size_t>(half_rows) / 32u;
        std::memcpy(dst_bits, gate_bits, half_words * sizeof(uint32_t));
        std::memcpy(dst_bits + half_words, up_bits, half_words * sizeof(uint32_t));
        return;
    }
    std::memset(dst_bits, 0, total_words * sizeof(uint32_t));
    for (uint32_t r = 0u; r < half_rows; ++r) {
        if ((gate_bits[r >> 5u] >> (r & 31u)) & 1u) {
            dst_bits[r >> 5u] |= (1u << (r & 31u));
        }
        const uint32_t ur = half_rows + r;
        if ((up_bits[r >> 5u] >> (r & 31u)) & 1u) {
            dst_bits[ur >> 5u] |= (1u << (ur & 31u));
        }
    }
}

template <typename ResolveSplitFn>
inline void pack_layer_experts_split(
    const Fitq2ModelArchive& store,
    int num_experts,
    uint32_t half_rows,
    uint32_t w1_cols,
    uint32_t w2_rows,
    uint32_t w2_cols,
    ResolveSplitFn&& resolve_split_names,
    Qwen4FitqPackedLayerExperts& out,
    bool use_dense_code_idx = false) {
    const uint32_t w1_rows = half_rows * 2u;
    out = Qwen4FitqPackedLayerExperts{};
    out.num_experts = static_cast<uint32_t>(num_experts);
    out.hidden_size = w2_rows;
    out.moe_inter = w2_cols;
    out.descs.resize(static_cast<size_t>(num_experts));

    size_t w1_stream_words = 0u;
    size_t w2_stream_words = 0u;
    std::string shared_w1_sign_in;
    for (int e = 0; e < num_experts; ++e) {
        std::string g_name, u_name, d_name;
        resolve_split_names(e, g_name, u_name, d_name);
        const auto& gm = store.require(g_name);
        const auto& um = store.require(u_name);
        const auto& dm = store.require(d_name);
        if (gm.kind != Fitq2Kind::Packed || um.kind != Fitq2Kind::Packed || dm.kind != Fitq2Kind::Packed) {
            throw std::runtime_error("FITQ 2.0 expected packed split expert tensors: " + g_name);
        }
        if (gm.shape.size() != 2u || gm.shape[0] != static_cast<int64_t>(half_rows) || gm.shape[1] != static_cast<int64_t>(w1_cols) ||
            um.shape.size() != 2u || um.shape[0] != static_cast<int64_t>(half_rows) || um.shape[1] != static_cast<int64_t>(w1_cols) ||
            dm.shape.size() != 2u || dm.shape[0] != static_cast<int64_t>(w2_rows) || dm.shape[1] != static_cast<int64_t>(w2_cols)) {
            throw std::runtime_error("FITQ 2.0 unexpected split expert shape: " + g_name);
        }
        if (gm.code_id != um.code_id || gm.rot_in != um.rot_in || gm.rot_out != um.rot_out ||
            gm.has_sign_in != um.has_sign_in || gm.sign_in != um.sign_in ||
            (gm.parts.count("out_signs") > 0u) != (um.parts.count("out_signs") > 0u)) {
            throw std::runtime_error("FITQ 2.0 mismatched gate_proj/up_proj metadata: " + g_name);
        }
        if (gm.rot_out > 1u && (half_rows % gm.rot_out) != 0u) {
            throw std::runtime_error("FITQ 2.0 split expert half_rows not divisible by rot_out: " + g_name);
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
            shared_w1_sign_in = gm.sign_in;
            if (gm.has_sign_in) {
                const size_t nw = (static_cast<size_t>(w1_cols) + 31u) / 32u;
                out.gu_in_signs.resize(nw);
                store.read_part(gm.sign_in, "bits", out.gu_in_signs.data(), nw * sizeof(uint32_t));
            }
        } else {
            if (gm.rot_in != out.gu_rot_in || gm.rot_out != out.gu_rot_out ||
                dm.rot_in != out.dn_rot_in || dm.rot_out != out.dn_rot_out ||
                gm.sign_in != shared_w1_sign_in ||
                (gm.parts.count("out_signs") > 0u) != out.gu_has_out_signs ||
                dm.has_sign_in != out.dn_has_in_signs ||
                (dm.parts.count("out_signs") > 0u) != out.dn_has_out_signs) {
                throw std::runtime_error("FITQ 2.0 inconsistent split expert rotation metadata: " + g_name);
            }
        }
        w1_stream_words += (store.part_nbytes(g_name, "streams") + store.part_nbytes(u_name, "streams")) / sizeof(uint32_t);
        w2_stream_words += store.part_nbytes(d_name, "streams") / sizeof(uint32_t);
    }

    const size_t half_os_words = (static_cast<size_t>(half_rows) + 31u) / 32u;
    const size_t w1_os_words = (static_cast<size_t>(w1_rows) + 31u) / 32u;
    const size_t w2_os_words = (static_cast<size_t>(w2_rows) + 31u) / 32u;
    const size_t w2_is_words = (static_cast<size_t>(w2_cols) + 31u) / 32u;

    out.gu_streams.resize(w1_stream_words);
    out.gu_srow.resize(static_cast<size_t>(num_experts) * static_cast<size_t>(w1_rows));
    if (out.gu_has_out_signs) out.gu_out_signs.resize(static_cast<size_t>(num_experts) * w1_os_words);
    out.dn_streams.resize(w2_stream_words);
    out.dn_srow.resize(static_cast<size_t>(num_experts) * static_cast<size_t>(w2_rows));
    if (out.dn_has_out_signs) out.dn_out_signs.resize(static_cast<size_t>(num_experts) * w2_os_words);
    if (out.dn_has_in_signs) out.dn_in_signs.resize(static_cast<size_t>(num_experts) * w2_is_words);

    auto copy_part = [&](const std::string& tname, const std::string& part, void* dst, size_t nb) {
        if (nb == 0u) return;
        const size_t avail = store.part_nbytes(tname, part);
        if (avail != nb) {
            throw std::runtime_error("FITQ 2.0 part byte size mismatch for " + tname + "." + part);
        }
        const uint8_t* ptr = store.part_ptr(tname, part);
        if (ptr != nullptr) {
            std::memcpy(dst, ptr, nb);
        } else {
            store.read_part(tname, part, dst, nb);
        }
    };

    std::vector<uint32_t> tmp_g_st;
    std::vector<uint32_t> tmp_u_st;
    std::vector<uint32_t> tmp_g_os(half_os_words);
    std::vector<uint32_t> tmp_u_os(half_os_words);
    size_t w1_st_cur = 0u;
    size_t w2_st_cur = 0u;
    for (int e = 0; e < num_experts; ++e) {
        std::string g_name, u_name, d_name;
        resolve_split_names(e, g_name, u_name, d_name);
        const auto& gm = store.require(g_name);
        const auto& um = store.require(u_name);
        const auto& dm = store.require(d_name);
        const uint32_t gci = code_idx_from_id(gm.code_id);
        const uint32_t dci = code_idx_from_id(dm.code_id);
        const Fitq2CodeDesc& gspec = FITQ2_CODE_TABLE[gci];
        const Fitq2CodeDesc& dspec = FITQ2_CODE_TABLE[dci];

        const size_t half_st_bytes = packed_stream_bytes(gspec, half_rows, w1_cols);
        const size_t half_st_words = half_st_bytes / sizeof(uint32_t);
        const size_t gu_st_words = half_st_words * 2u;
        if (w1_st_cur + gu_st_words > out.gu_streams.size()) {
            throw std::runtime_error("FITQ 2.0 split expert w1 stream size overflow: " + g_name);
        }

        const float g_unit = effective_unit(gm, gspec);
        const float u_unit = effective_unit(um, gspec);

        Qwen4FitqExpertDesc desc{};
        desc.gu_streams_off = w1_st_cur;
        desc.gu_srow_off = static_cast<size_t>(e) * static_cast<size_t>(w1_rows);
        desc.gu_osigns_off = static_cast<size_t>(e) * w1_os_words;
        desc.gu_code_id = use_dense_code_idx ? gci : static_cast<uint32_t>(gspec.code_id);
        desc.gu_W = static_cast<uint32_t>(gspec.words());
        desc.gu_unit = g_unit;
        desc.gu_centre = gspec.centre;

        tmp_g_st.resize(half_st_words);
        tmp_u_st.resize(half_st_words);
        copy_part(g_name, "streams", tmp_g_st.data(), half_st_bytes);
        copy_part(u_name, "streams", tmp_u_st.data(), half_st_bytes);
        interleave_split_gu_streams_input_major(
            tmp_g_st.data(), tmp_u_st.data(), out.gu_streams.data() + w1_st_cur,
            half_rows, w1_cols, static_cast<uint32_t>(gspec.words()));
        w1_st_cur += gu_st_words;

        store.read_srow_as_f16(g_name, out.gu_srow.data() + desc.gu_srow_off, static_cast<size_t>(half_rows));
        store.read_srow_as_f16(u_name, out.gu_srow.data() + desc.gu_srow_off + static_cast<size_t>(half_rows), static_cast<size_t>(half_rows));
        if (u_unit != g_unit) {
            const float ratio = u_unit / g_unit;
            uint16_t* u_sr = out.gu_srow.data() + desc.gu_srow_off + static_cast<size_t>(half_rows);
            for (uint32_t r = 0u; r < half_rows; ++r) {
                u_sr[r] = f32_to_f16(f16_to_f32(u_sr[r]) * ratio);
            }
        }
        if (out.gu_has_out_signs) {
            copy_part(g_name, "out_signs", tmp_g_os.data(), half_os_words * sizeof(uint32_t));
            copy_part(u_name, "out_signs", tmp_u_os.data(), half_os_words * sizeof(uint32_t));
            concat_out_signs_bits(tmp_g_os.data(), tmp_u_os.data(), out.gu_out_signs.data() + desc.gu_osigns_off, half_rows);
        }

        const size_t expect_dst_bytes = packed_stream_bytes(dspec, w2_rows, w2_cols);
        const size_t dst_n = expect_dst_bytes / sizeof(uint32_t);
        if (w2_st_cur + dst_n > out.dn_streams.size()) {
            throw std::runtime_error("FITQ 2.0 split expert w2 stream size overflow: " + d_name);
        }
        desc.dn_streams_off = w2_st_cur;
        desc.dn_srow_off = static_cast<size_t>(e) * static_cast<size_t>(w2_rows);
        desc.dn_osigns_off = static_cast<size_t>(e) * w2_os_words;
        desc.dn_isigns_off = static_cast<size_t>(e) * w2_is_words;
        desc.dn_code_id = use_dense_code_idx ? dci : static_cast<uint32_t>(dspec.code_id);
        desc.dn_W = static_cast<uint32_t>(dspec.words());
        desc.dn_unit = effective_unit(dm, dspec);
        desc.dn_centre = dspec.centre;

        copy_part(d_name, "streams", out.dn_streams.data() + w2_st_cur, expect_dst_bytes);
        w2_st_cur += dst_n;
        store.read_srow_as_f16(d_name, out.dn_srow.data() + desc.dn_srow_off, static_cast<size_t>(w2_rows));
        if (out.dn_has_out_signs) {
            copy_part(d_name, "out_signs", out.dn_out_signs.data() + desc.dn_osigns_off, w2_os_words * sizeof(uint32_t));
        }
        if (out.dn_has_in_signs) {
            copy_part(dm.sign_in, "bits", out.dn_in_signs.data() + desc.dn_isigns_off, w2_is_words * sizeof(uint32_t));
        }
        out.descs[static_cast<size_t>(e)] = desc;
    }
}

inline void qwen4_fitq2_pack_layer_experts(
    const Fitq2ModelArchive& ar,
    int layer,
    int num_experts,
    int hidden_size,
    int moe_inter,
    Qwen4FitqPackedLayerExperts& out,
    bool use_dense_code_idx = true) {
    std::string probe_gu, probe_dn;
    qwen4_fitq_resolve_expert_names(layer, 0, probe_gu, probe_dn);
    if (ar.has(probe_gu) || ar.has(probe_gu + ".weight")) {
        pack_layer_experts(
            ar, num_experts,
            static_cast<uint32_t>(moe_inter) * 2u, static_cast<uint32_t>(hidden_size),
            static_cast<uint32_t>(hidden_size), static_cast<uint32_t>(moe_inter),
            [&](int e, std::string& out_gu, std::string& out_dn) {
                qwen4_fitq_resolve_expert_names(layer, e, out_gu, out_dn);
                if (!ar.has(out_gu) && ar.has(out_gu + ".weight")) out_gu += ".weight";
                if (!ar.has(out_dn) && ar.has(out_dn + ".weight")) out_dn += ".weight";
            },
            out, use_dense_code_idx);
        return;
    }
    pack_layer_experts_split(
        ar, num_experts,
        static_cast<uint32_t>(moe_inter), static_cast<uint32_t>(hidden_size),
        static_cast<uint32_t>(hidden_size), static_cast<uint32_t>(moe_inter),
        [&](int e, std::string& out_g, std::string& out_u, std::string& out_d) {
            const std::string prefix = "model.language_model.layers." + std::to_string(layer) +
                                       ".mlp.experts." + std::to_string(e) + ".";
            out_g = ar.has(prefix + "gate_proj.weight") ? (prefix + "gate_proj.weight") : (prefix + "gate_proj");
            out_u = ar.has(prefix + "up_proj.weight") ? (prefix + "up_proj.weight") : (prefix + "up_proj");
            out_d = ar.has(prefix + "down_proj.weight") ? (prefix + "down_proj.weight") : (prefix + "down_proj");
        },
        out, use_dense_code_idx);
}

}
}
