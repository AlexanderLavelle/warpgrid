#pragma once
#include "sampling.hpp"
#include "warplink_ws.hpp"
#include "win32_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef _WIN32
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace ink {

constexpr uint32_t kPpMagic = 0x57475050u;
constexpr uint16_t kPpProtocolVersion = 2u;

constexpr uint32_t kPpActFlagWantLogits = 1u << 0;
constexpr uint32_t kPpActFlagAllLogits = 1u << 1;
constexpr uint32_t kPpActFlagFp16 = 1u << 2;
constexpr uint32_t kPpActFlagTailSample = 1u << 3;
constexpr uint32_t kPpActFlagWireQuantInt8 = 1u << 4;
constexpr uint32_t kPpActFlagWireQuantFp8 = 1u << 5;
constexpr uint32_t kPpActFlagWantTaps = 1u << 6;

constexpr uint32_t kPpReturnFlagHasTaps = 1u << 0;
constexpr uint16_t kPpMaxTapLayers = 32u;

constexpr uint32_t kPpFrameCapWireQuantMask = 0x3u;
constexpr uint32_t kPpFrameCapUdpFec = 1u << 2;
constexpr uint32_t kPpFrameCapHedgePath = 1u << 3;
constexpr uint32_t kPpFrameCapUdpPortShift = 16u;
constexpr uint32_t kPpFrameCapUdpPortMask = 0xFFFFu;

constexpr uint32_t kPpUdpFecMagic = 0x57474643u;
constexpr uint16_t kPpUdpFecShardBytes = 1200u;
constexpr uint16_t kPpUdpFecMaxDataShards = 32u;
constexpr uint32_t kPpUdpFecDefaultMaxPayloadBytes = 32768u;

struct PpEndpoint {
    std::string host;
    int port = 0;
};

struct PpUdpFecShardHeader {
    uint32_t magic = kPpUdpFecMagic;
    uint64_t frame_seq = 0;
    uint32_t total_payload_bytes = 0;
    uint16_t msg_type = 0;
    uint16_t shard_index = 0;
    uint16_t num_data_shards = 0;
    uint16_t shard_payload_bytes = 0;
    uint32_t payload_crc32 = 0;
};
static_assert(sizeof(PpUdpFecShardHeader) == 32, "PpUdpFecShardHeader must be 32 bytes");

inline uint32_t pp_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline bool pp_udp_fec_encode(
    uint64_t frame_seq, uint16_t msg_type, const void* payload, size_t payload_bytes,
    std::vector<std::vector<uint8_t>>& out_packets) {
    out_packets.clear();
    if (!payload || payload_bytes == 0u ||
        payload_bytes > static_cast<size_t>(kPpUdpFecMaxDataShards) * static_cast<size_t>(kPpUdpFecShardBytes)) {
        return false;
    }
    const auto* src = static_cast<const uint8_t*>(payload);
    const uint16_t k = static_cast<uint16_t>((payload_bytes + kPpUdpFecShardBytes - 1u) / kPpUdpFecShardBytes);
    const uint16_t shard_len = static_cast<uint16_t>((payload_bytes + k - 1u) / k);
    const uint32_t crc = pp_crc32(src, payload_bytes);

    out_packets.resize(static_cast<size_t>(k) + 1u);
    std::vector<uint8_t> parity(shard_len, 0u);
    for (uint16_t s = 0; s < k; ++s) {
        auto& pkt = out_packets[s];
        pkt.assign(sizeof(PpUdpFecShardHeader) + shard_len, 0u);
        PpUdpFecShardHeader hdr{};
        hdr.magic = kPpUdpFecMagic;
        hdr.frame_seq = frame_seq;
        hdr.total_payload_bytes = static_cast<uint32_t>(payload_bytes);
        hdr.msg_type = msg_type;
        hdr.shard_index = s;
        hdr.num_data_shards = k;
        hdr.shard_payload_bytes = shard_len;
        hdr.payload_crc32 = crc;
        std::memcpy(pkt.data(), &hdr, sizeof(hdr));
        const size_t offset = static_cast<size_t>(s) * static_cast<size_t>(shard_len);
        const size_t avail = (offset < payload_bytes) ? std::min<size_t>(shard_len, payload_bytes - offset) : 0u;
        uint8_t* dst = pkt.data() + sizeof(hdr);
        if (avail > 0u) {
            std::memcpy(dst, src + offset, avail);
        }
        for (uint16_t j = 0; j < shard_len; ++j) {
            parity[j] ^= dst[j];
        }
    }
    auto& ppkt = out_packets[k];
    ppkt.resize(sizeof(PpUdpFecShardHeader) + shard_len);
    PpUdpFecShardHeader phdr{};
    phdr.magic = kPpUdpFecMagic;
    phdr.frame_seq = frame_seq;
    phdr.total_payload_bytes = static_cast<uint32_t>(payload_bytes);
    phdr.msg_type = msg_type;
    phdr.shard_index = k;
    phdr.num_data_shards = k;
    phdr.shard_payload_bytes = shard_len;
    phdr.payload_crc32 = crc;
    std::memcpy(ppkt.data(), &phdr, sizeof(phdr));
    std::memcpy(ppkt.data() + sizeof(phdr), parity.data(), shard_len);
    return true;
}

struct PpUdpFecFrame {
    uint64_t frame_seq = 0;
    uint16_t msg_type = 0;
    std::vector<uint8_t> payload;
};

class PpUdpFecReassembler {
public:
    explicit PpUdpFecReassembler(size_t max_inflight = 16u)
        : slots_(std::max<size_t>(1u, max_inflight)) {}

    bool ingest_packet(const uint8_t* pkt, size_t pkt_len, PpUdpFecFrame& out_frame, bool& out_recovered_via_parity) {
        out_recovered_via_parity = false;
        if (!pkt || pkt_len < sizeof(PpUdpFecShardHeader)) return false;
        PpUdpFecShardHeader hdr{};
        std::memcpy(&hdr, pkt, sizeof(hdr));
        if (hdr.magic != kPpUdpFecMagic || hdr.num_data_shards == 0u ||
            hdr.num_data_shards > kPpUdpFecMaxDataShards ||
            hdr.shard_index > hdr.num_data_shards ||
            hdr.shard_payload_bytes == 0u ||
            hdr.shard_payload_bytes > kPpUdpFecShardBytes ||
            pkt_len != sizeof(PpUdpFecShardHeader) + hdr.shard_payload_bytes ||
            hdr.total_payload_bytes == 0u ||
            hdr.total_payload_bytes > static_cast<uint32_t>(hdr.num_data_shards) * static_cast<uint32_t>(hdr.shard_payload_bytes)) {
            return false;
        }

        Slot* slot = find_or_alloc_slot(hdr);
        if (!slot) return false;
        if (slot->num_data_shards != hdr.num_data_shards ||
            slot->shard_payload_bytes != hdr.shard_payload_bytes ||
            slot->total_payload_bytes != hdr.total_payload_bytes ||
            slot->payload_crc32 != hdr.payload_crc32 ||
            slot->msg_type != hdr.msg_type) {
            return false;
        }
        if (slot->present[hdr.shard_index]) return false;

        slot->present[hdr.shard_index] = 1u;
        std::memcpy(slot->shards[hdr.shard_index].data(), pkt + sizeof(hdr), hdr.shard_payload_bytes);
        ++slot->received_count;
        if (slot->received_count < slot->num_data_shards) {
            return false;
        }

        uint16_t missing_data = slot->num_data_shards;
        uint16_t missing_count = 0u;
        for (uint16_t i = 0; i < slot->num_data_shards; ++i) {
            if (!slot->present[i]) {
                missing_data = i;
                ++missing_count;
            }
        }
        if (missing_count > 1u) return false;
        if (missing_count == 1u) {
            if (!slot->present[slot->num_data_shards]) return false;
            auto& dst = slot->shards[missing_data];
            const auto& parity = slot->shards[slot->num_data_shards];
            std::memcpy(dst.data(), parity.data(), slot->shard_payload_bytes);
            for (uint16_t i = 0; i < slot->num_data_shards; ++i) {
                if (i == missing_data) continue;
                const auto& sh = slot->shards[i];
                for (uint16_t j = 0; j < slot->shard_payload_bytes; ++j) {
                    dst[j] ^= sh[j];
                }
            }
            out_recovered_via_parity = true;
        }

        std::vector<uint8_t> assembled;
        assembled.reserve(static_cast<size_t>(slot->num_data_shards) * static_cast<size_t>(slot->shard_payload_bytes));
        for (uint16_t i = 0; i < slot->num_data_shards; ++i) {
            assembled.insert(assembled.end(), slot->shards[i].begin(), slot->shards[i].end());
        }
        assembled.resize(slot->total_payload_bytes);
        if (pp_crc32(assembled.data(), assembled.size()) != slot->payload_crc32) {
            slot->active = false;
            out_recovered_via_parity = false;
            return false;
        }

        out_frame.frame_seq = slot->frame_seq;
        out_frame.msg_type = slot->msg_type;
        out_frame.payload = std::move(assembled);
        slot->active = false;
        return true;
    }

    void clear() {
        for (auto& s : slots_) s.active = false;
    }

private:
    struct Slot {
        bool active = false;
        uint64_t age = 0;
        uint64_t frame_seq = 0;
        uint32_t total_payload_bytes = 0;
        uint32_t payload_crc32 = 0;
        uint16_t msg_type = 0;
        uint16_t num_data_shards = 0;
        uint16_t shard_payload_bytes = 0;
        uint16_t received_count = 0;
        std::vector<uint8_t> present;
        std::vector<std::vector<uint8_t>> shards;
    };

    Slot* find_or_alloc_slot(const PpUdpFecShardHeader& hdr) {
        Slot* victim = nullptr;
        for (auto& s : slots_) {
            if (s.active && s.frame_seq == hdr.frame_seq) {
                s.age = ++clock_;
                return &s;
            }
            if (!s.active) {
                victim = &s;
            } else if (!victim || (victim->active && s.age < victim->age)) {
                victim = &s;
            }
        }
        if (!victim) return nullptr;
        victim->active = true;
        victim->age = ++clock_;
        victim->frame_seq = hdr.frame_seq;
        victim->total_payload_bytes = hdr.total_payload_bytes;
        victim->payload_crc32 = hdr.payload_crc32;
        victim->msg_type = hdr.msg_type;
        victim->num_data_shards = hdr.num_data_shards;
        victim->shard_payload_bytes = hdr.shard_payload_bytes;
        victim->received_count = 0u;
        const size_t total_shards = static_cast<size_t>(hdr.num_data_shards) + 1u;
        victim->present.assign(total_shards, 0u);
        victim->shards.assign(total_shards, std::vector<uint8_t>(hdr.shard_payload_bytes, 0u));
        return victim;
    }

    std::vector<Slot> slots_;
    uint64_t clock_ = 0;
};

class PpSeqDedupRing {
public:
    explicit PpSeqDedupRing(size_t capacity = 1024u)
        : cap_(std::max<size_t>(1u, capacity)), ring_(cap_, 0u) {}

    bool try_accept(uint64_t seq_id) {
        if (set_.find(seq_id) != set_.end()) return false;
        if (count_ == cap_) {
            set_.erase(ring_[head_]);
        } else {
            ++count_;
        }
        ring_[head_] = seq_id;
        head_ = (head_ + 1u) % cap_;
        set_.insert(seq_id);
        return true;
    }

    bool contains(uint64_t seq_id) const {
        return set_.find(seq_id) != set_.end();
    }

    void clear() {
        set_.clear();
        head_ = 0u;
        count_ = 0u;
    }

private:
    size_t cap_;
    std::vector<uint64_t> ring_;
    size_t head_ = 0u;
    size_t count_ = 0u;
    std::unordered_set<uint64_t> set_;
};

enum class PpWireQuantMode : uint8_t {
    None = 0,
    Int8 = 1,
    Fp8E4M3 = 2,
};

inline bool parse_pp_wire_quant_mode(const std::string& s, PpWireQuantMode& out) {
    if (s == "none") {
        out = PpWireQuantMode::None;
        return true;
    }
    if (s == "int8") {
        out = PpWireQuantMode::Int8;
        return true;
    }
    if (s == "fp8" || s == "fp8_e4m3") {
        out = PpWireQuantMode::Fp8E4M3;
        return true;
    }
    return false;
}

inline const char* pp_wire_quant_mode_name(PpWireQuantMode m) {
    switch (m) {
        case PpWireQuantMode::Int8: return "int8";
        case PpWireQuantMode::Fp8E4M3: return "fp8";
        default: return "none";
    }
}

inline PpWireQuantMode pp_wire_quant_from_u32(uint32_t v) {
    switch (v & kPpFrameCapWireQuantMask) {
        case 1u: return PpWireQuantMode::Int8;
        case 2u: return PpWireQuantMode::Fp8E4M3;
        default: return PpWireQuantMode::None;
    }
}

inline PpWireQuantMode pp_wire_quant_from_act_flags(uint32_t flags) {
    if ((flags & kPpActFlagWireQuantFp8) != 0u) return PpWireQuantMode::Fp8E4M3;
    if ((flags & kPpActFlagWireQuantInt8) != 0u) return PpWireQuantMode::Int8;
    return PpWireQuantMode::None;
}

inline uint32_t pp_act_flags_for_wire_quant(PpWireQuantMode m) {
    switch (m) {
        case PpWireQuantMode::Int8: return kPpActFlagWireQuantInt8;
        case PpWireQuantMode::Fp8E4M3: return kPpActFlagWireQuantFp8;
        default: return 0u;
    }
}

inline PpWireQuantMode pp_negotiate_wire_quant(PpWireQuantMode local, PpWireQuantMode peer) {
    if (local == PpWireQuantMode::None || peer == PpWireQuantMode::None) {
        return PpWireQuantMode::None;
    }
    if (local == peer) return local;
    return PpWireQuantMode::Int8;
}

inline float pp_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t pp_f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float pp_fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t pp_f32_to_fp16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant = u & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -24) {
        return sign;
    }
    if (exp < -14) {
        const uint32_t m = (mant | 0x00800000u) >> static_cast<uint32_t>(-14 - exp + 13);
        return static_cast<uint16_t>(sign | m);
    }
    uint32_t half_exp = static_cast<uint32_t>(exp + 15);
    uint32_t half_mant = (mant + 0x00001000u) >> 13;
    if (half_mant >= 0x0400u) {
        half_mant = 0u;
        ++half_exp;
        if (half_exp >= 31u) {
            return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (half_exp << 10) | half_mant);
}

inline float pp_fp8_e4m3_to_f32(uint8_t b) {
    const uint8_t sign = (b >> 7) & 1u;
    const uint8_t exp = (b >> 3) & 0xFu;
    const uint8_t mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint8_t pp_f32_to_fp8_e4m3(float x) {
    if (!std::isfinite(x) || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 0.015625f) {
        int q = static_cast<int>(std::lrintf(ax * 512.0f));
        if (q <= 0) return 0u;
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    int exp = 0;
    float frac = std::frexp(ax, &exp);
    int biased_exp = exp - 1 + 7;
    float scaled_mant = (frac * 2.0f - 1.0f) * 8.0f;
    int m = static_cast<int>(std::lrintf(scaled_mant));
    if (m >= 8) {
        m = 0;
        ++biased_exp;
    }
    if (biased_exp > 15 || (biased_exp == 15 && m >= 7)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (biased_exp <= 0) {
        return static_cast<uint8_t>(sign | 0x08u);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(biased_exp) << 3) | static_cast<uint8_t>(m & 0x7));
}

inline size_t pp_wire_quant_row_bytes(uint32_t hidden_dim, PpWireQuantMode mode) {
    if (mode == PpWireQuantMode::None) {
        return static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
    }
    return sizeof(float) + static_cast<size_t>(hidden_dim);
}

inline void pp_quantize_rows_f32(
    const float* src, size_t num_rows, uint32_t hidden_dim, PpWireQuantMode mode, std::vector<uint8_t>& out) {
    if (mode == PpWireQuantMode::None) {
        const size_t total = num_rows * static_cast<size_t>(hidden_dim) * sizeof(float);
        out.resize(total);
        if (total > 0u) std::memcpy(out.data(), src, total);
        return;
    }
    const size_t row_bytes = sizeof(float) + static_cast<size_t>(hidden_dim);
    out.resize(num_rows * row_bytes);
    const float max_q = (mode == PpWireQuantMode::Int8) ? 127.0f : 448.0f;
    for (size_t r = 0; r < num_rows; ++r) {
        const float* row = src + r * static_cast<size_t>(hidden_dim);
        uint8_t* dst = out.data() + r * row_bytes;
        float max_abs = 0.0f;
        for (uint32_t j = 0; j < hidden_dim; ++j) {
            const float v = row[j];
            if (std::isfinite(v)) {
                const float av = std::fabs(v);
                if (av > max_abs) max_abs = av;
            }
        }
        const float scale = (max_abs > 0.0f) ? (max_abs / max_q) : 0.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        std::memcpy(dst, &scale, sizeof(float));
        uint8_t* qdst = dst + sizeof(float);
        if (mode == PpWireQuantMode::Int8) {
            for (uint32_t j = 0; j < hidden_dim; ++j) {
                const float v = std::isfinite(row[j]) ? (row[j] * inv_scale) : 0.0f;
                const int qi = std::clamp(static_cast<int>(std::lrintf(v)), -127, 127);
                qdst[j] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            }
        } else {
            for (uint32_t j = 0; j < hidden_dim; ++j) {
                const float v = std::isfinite(row[j]) ? (row[j] * inv_scale) : 0.0f;
                qdst[j] = pp_f32_to_fp8_e4m3(v);
            }
        }
    }
}

inline bool pp_dequantize_rows_f32(
    const uint8_t* src, size_t src_bytes, size_t num_rows, uint32_t hidden_dim, PpWireQuantMode mode, float* dst) {
    if (!src || !dst) return false;
    if (mode == PpWireQuantMode::None) {
        const size_t need = num_rows * static_cast<size_t>(hidden_dim) * sizeof(float);
        if (src_bytes != need) return false;
        if (need > 0u) std::memcpy(dst, src, need);
        return true;
    }
    const size_t row_bytes = sizeof(float) + static_cast<size_t>(hidden_dim);
    if (src_bytes != num_rows * row_bytes) return false;
    for (size_t r = 0; r < num_rows; ++r) {
        const uint8_t* rsrc = src + r * row_bytes;
        float* rdst = dst + r * static_cast<size_t>(hidden_dim);
        float scale = 0.0f;
        std::memcpy(&scale, rsrc, sizeof(float));
        if (!std::isfinite(scale) || scale < 0.0f) scale = 0.0f;
        const uint8_t* qsrc = rsrc + sizeof(float);
        if (mode == PpWireQuantMode::Int8) {
            for (uint32_t j = 0; j < hidden_dim; ++j) {
                rdst[j] = static_cast<float>(static_cast<int8_t>(qsrc[j])) * scale;
            }
        } else {
            for (uint32_t j = 0; j < hidden_dim; ++j) {
                rdst[j] = pp_fp8_e4m3_to_f32(qsrc[j]) * scale;
            }
        }
    }
    return true;
}

inline void pp_quantize_rows_u16(
    const uint16_t* src, size_t num_rows, uint32_t hidden_dim, bool is_fp16,
    PpWireQuantMode mode, std::vector<uint8_t>& out) {
    if (mode == PpWireQuantMode::None) {
        const size_t total = num_rows * static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
        out.resize(total);
        if (total > 0u) std::memcpy(out.data(), src, total);
        return;
    }
    std::vector<float> tmp(num_rows * static_cast<size_t>(hidden_dim));
    const size_t n = tmp.size();
    if (is_fp16) {
        for (size_t i = 0; i < n; ++i) tmp[i] = pp_fp16_to_f32(src[i]);
    } else {
        for (size_t i = 0; i < n; ++i) tmp[i] = pp_bf16_to_f32(src[i]);
    }
    pp_quantize_rows_f32(tmp.data(), num_rows, hidden_dim, mode, out);
}

inline bool pp_dequantize_rows_u16(
    const uint8_t* src, size_t src_bytes, size_t num_rows, uint32_t hidden_dim, bool is_fp16,
    PpWireQuantMode mode, uint16_t* dst) {
    if (!src || !dst) return false;
    if (mode == PpWireQuantMode::None) {
        const size_t need = num_rows * static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
        if (src_bytes != need) return false;
        if (need > 0u) std::memcpy(dst, src, need);
        return true;
    }
    std::vector<float> tmp(num_rows * static_cast<size_t>(hidden_dim));
    if (!pp_dequantize_rows_f32(src, src_bytes, num_rows, hidden_dim, mode, tmp.data())) {
        return false;
    }
    const size_t n = tmp.size();
    if (is_fp16) {
        for (size_t i = 0; i < n; ++i) dst[i] = pp_f32_to_fp16(tmp[i]);
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] = pp_f32_to_bf16(tmp[i]);
    }
    return true;
}

constexpr uint32_t kPpAssignFlagRebalance = 1u << 0;
constexpr uint32_t kPpAssignFlagPromoteToTail = 1u << 1;

constexpr int32_t kPpMaxBatchSize = 256;
constexpr uint32_t kPpMaxVocabSize = 1048576u;
constexpr uint64_t kPpMaxPayloadBytes = 0x7FFFFFFFull;

constexpr uint32_t kPpHandshakeFlagStandby = 1u << 4;
constexpr uint32_t kPpHandshakeFlagAckChain = 1u << 5;
constexpr uint32_t kPpHandshakeFlagRebalanceBypass = 1u << 6;
constexpr uint32_t kPpHandshakeTpSizeShift = 8u;
constexpr uint32_t kPpHandshakeTpSizeMask = 0xFFu;
constexpr uint32_t kPpHandshakeTotalMemShift = 16u;
constexpr uint64_t kPpHandshakeTotalMemUnitBytes = 128ull * 1024ull * 1024ull;

enum class PpRole : uint8_t {
    Disabled = 0,
    Head = 1,
    Worker = 2,
    Tail = 3,
};

enum class PpMsgType : uint16_t {
    PP_MSG_HANDSHAKE = 1,
    PP_MSG_HANDSHAKE_ACK = 2,
    PP_MSG_ACTIVATIONS = 3,
    PP_MSG_TOKEN_RETURN = 4,
    PP_MSG_LOGITS_RETURN = 5,
    PP_MSG_RESET_SLOT = 6,
    PP_MSG_ROLLBACK_SLOT = 7,
    PP_MSG_HEARTBEAT = 8,
    PP_MSG_HEARTBEAT_ACK = 9,
    PP_MSG_SHUTDOWN = 10,
    PP_MSG_BATCH_ACTIVATIONS = 11,
    PP_MSG_BATCH_TOKEN_RETURN = 12,
    PP_MSG_BATCH_LOGITS_RETURN = 13,
    PP_MSG_ASSIGN_LAYERS = 14,
    PP_MSG_ASSIGN_LAYERS_ACK = 15,
    PP_MSG_DOWNSTREAM_FAILED = 16,
};

enum class PpHandshakeStatus : uint32_t {
    Ok = 0,
    BadMagicOrVersion = 1,
    DigestMismatch = 2,
    HiddenDimMismatch = 3,
    NumStreamsMismatch = 4,
    LayerRangeOverlapOrGap = 5,
    InvalidRange = 6,
    VocabMismatch = 7,
    TotalLayersMismatch = 8,
};

struct PpFrameHeader {
    uint32_t magic = kPpMagic;
    uint16_t version = kPpProtocolVersion;
    uint16_t msg_type = 0;
    uint32_t payload_bytes = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(PpFrameHeader) == 16, "PpFrameHeader must be 16 bytes");

struct PpHandshakeInfo {
    uint32_t magic = kPpMagic;
    uint16_t protocol_version = kPpProtocolVersion;
    uint16_t stage_rank = 0;
    uint16_t world_size = 1;
    uint16_t num_streams = 1;
    uint32_t hidden_dim = 0;
    uint64_t model_digest_u64 = 0;
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    int32_t num_hidden_layers = 0;
    uint32_t vocab_size = 0;
    uint64_t free_mem_bytes = 0;
    float bw_gbps = 0.0f;
    uint32_t flags = 0;
};
static_assert(sizeof(PpHandshakeInfo) == 56, "PpHandshakeInfo must be 56 bytes");

struct PpHandshakeAck {
    uint32_t status = 0;
    int32_t peer_layer_start = 0;
    int32_t peer_layer_end = -1;
    uint32_t peer_stage_rank = 0;
    uint64_t peer_free_mem_bytes = 0;
    float peer_bw_gbps = 0.0f;
    uint32_t reserved = 0;
};
static_assert(sizeof(PpHandshakeAck) == 32, "PpHandshakeAck must be 32 bytes");

struct PpActivationHeader {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t pos = 0;
    int32_t T = 0;
    uint32_t flags = 0;
    uint32_t num_streams = 1;
    uint32_t hidden_dim = 0;
};
static_assert(sizeof(PpActivationHeader) == 32, "PpActivationHeader must be 32 bytes");

struct PpResetSlotMsg {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t reserved = 0;
};
static_assert(sizeof(PpResetSlotMsg) == 16, "PpResetSlotMsg must be 16 bytes");

struct PpRollbackSlotMsg {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t new_pos = 0;
};
static_assert(sizeof(PpRollbackSlotMsg) == 16, "PpRollbackSlotMsg must be 16 bytes");

struct PpTokenReturnMsg {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t token_id = 0;
    int32_t accepted_len = 0;
    int32_t num_tokens = 1;
};
static_assert(sizeof(PpTokenReturnMsg) == 24, "PpTokenReturnMsg must be 24 bytes");

struct PpLogitsReturnHeader {
    uint64_t req_seq = 0;
    int32_t slot_id = 0;
    int32_t num_rows = 0;
    uint32_t vocab_size = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(PpLogitsReturnHeader) == 24, "PpLogitsReturnHeader must be 24 bytes");

struct PpHeartbeatMsg {
    uint64_t seq = 0;
    uint64_t timestamp_us = 0;
};
static_assert(sizeof(PpHeartbeatMsg) == 16, "PpHeartbeatMsg must be 16 bytes");

struct PpStageMemReport {
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
};
static_assert(sizeof(PpStageMemReport) == 16, "PpStageMemReport must be 16 bytes");

struct PpBatchActivationHeader {
    uint64_t req_seq = 0;
    int32_t batch_size = 0;
    uint32_t flags = 0;
    uint32_t num_streams = 1;
    uint32_t hidden_dim = 0;
};
static_assert(sizeof(PpBatchActivationHeader) == 24, "PpBatchActivationHeader must be 24 bytes");

struct PpBatchTokenReturnHeader {
    uint64_t req_seq = 0;
    int32_t batch_size = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(PpBatchTokenReturnHeader) == 16, "PpBatchTokenReturnHeader must be 16 bytes");

struct PpBatchLogitsReturnHeader {
    uint64_t req_seq = 0;
    int32_t batch_size = 0;
    uint32_t vocab_size = 0;
};
static_assert(sizeof(PpBatchLogitsReturnHeader) == 16, "PpBatchLogitsReturnHeader must be 16 bytes");

struct PpSamplingParams {
    float temp = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 0;
    uint64_t seed = 0;
};
static_assert(sizeof(PpSamplingParams) == 24, "PpSamplingParams must be 24 bytes");

inline uint64_t draw_pp_step_seed(std::mt19937& rng) {
    const uint64_t lo = static_cast<uint64_t>(rng());
    const uint64_t hi = static_cast<uint64_t>(rng());
    return (hi << 32) | lo;
}

inline int32_t pp_sample_token(
    const float* logits, int vocab_size, const PpSamplingParams& params, float softcap = 0.0f) {
    if (params.temp <= 0.0f) {
        return argmax_token(logits, vocab_size);
    }
    std::mt19937 step_rng(static_cast<uint32_t>(params.seed ^ (params.seed >> 32)));
    return sample_token(logits, vocab_size, params.temp, params.top_p, step_rng,
                        softcap, -1, 0.0f, params.top_k, params.min_p, nullptr);
}

struct PpTapRequestHeader {
    uint16_t num_taps = 0;
    uint16_t reserved = 0;
};
static_assert(sizeof(PpTapRequestHeader) == 4, "PpTapRequestHeader must be 4 bytes");

struct PpTapTrailerHeader {
    uint16_t num_taps = 0;
    uint16_t reserved = 0;
    uint32_t num_rows = 0;
    uint32_t hidden_dim = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(PpTapTrailerHeader) == 16, "PpTapTrailerHeader must be 16 bytes");

struct PpTapBundle {
    uint32_t num_rows = 0;
    uint32_t hidden_dim = 0;
    bool is_fp16 = false;
    std::vector<uint16_t> layer_ids;
    std::vector<uint16_t> data;

    bool empty() const { return layer_ids.empty(); }

    void clear() {
        num_rows = 0u;
        hidden_dim = 0u;
        is_fp16 = false;
        layer_ids.clear();
        data.clear();
    }

    void append_layer(uint16_t layer_id, uint32_t rows, uint32_t dim, bool fp16, const uint16_t* layer_data) {
        if (rows == 0u || dim == 0u || !layer_data || layer_ids.size() >= kPpMaxTapLayers) return;
        if (layer_ids.empty()) {
            num_rows = rows;
            hidden_dim = dim;
            is_fp16 = fp16;
        } else if (num_rows != rows || hidden_dim != dim || is_fp16 != fp16) {
            return;
        }
        layer_ids.push_back(layer_id);
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(dim);
        data.insert(data.end(), layer_data, layer_data + n);
    }

    void append_bundle(const PpTapBundle& other) {
        if (other.empty()) return;
        if (empty()) {
            *this = other;
            return;
        }
        if (num_rows != other.num_rows || hidden_dim != other.hidden_dim || is_fp16 != other.is_fp16) {
            return;
        }
        const size_t elems_per_tap = static_cast<size_t>(num_rows) * static_cast<size_t>(hidden_dim);
        for (size_t i = 0; i < other.layer_ids.size(); ++i) {
            if (layer_ids.size() >= kPpMaxTapLayers) break;
            layer_ids.push_back(other.layer_ids[i]);
            const uint16_t* src = other.data.data() + i * elems_per_tap;
            data.insert(data.end(), src, src + elems_per_tap);
        }
    }
};

struct PpBatchActivationMsg {
    PpBatchActivationHeader hdr{};
    std::vector<int32_t> slot_ids;
    std::vector<int32_t> positions;
    std::vector<PpSamplingParams> sample_params;
    std::vector<uint16_t> tap_layer_ids;
    std::vector<uint16_t> data;
};

struct PpAssignLayersHeader {
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint16_t world_size = 1;
    uint16_t stage_rank = 0;
    uint32_t flags = 0;
};
static_assert(sizeof(PpAssignLayersHeader) == 16, "PpAssignLayersHeader must be 16 bytes");

struct PpAssignLayersAckHeader {
    uint32_t status = 0;
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint32_t reserved = 0;
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
};
static_assert(sizeof(PpAssignLayersAckHeader) == 32, "PpAssignLayersAckHeader must be 32 bytes");

struct PpDownstreamFailedHeader {
    uint64_t req_seq = 0;
    uint32_t failed_stage_rank = 0;
    uint32_t surviving_stages = 0;
};
static_assert(sizeof(PpDownstreamFailedHeader) == 16, "PpDownstreamFailedHeader must be 16 bytes");

struct PpStageCapacityInfo {
    uint32_t stage_rank = 0;
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint32_t flags = 0;
    uint64_t free_mem_bytes = 0;
    float bw_gbps = 0.0f;
    uint16_t listen_port = 0;
    uint16_t reserved = 0;
    char listen_host[256] = {};
};
static_assert(sizeof(PpStageCapacityInfo) == 288, "PpStageCapacityInfo must be 288 bytes");

struct PpNodeCapacity {
    uint64_t free_mem_bytes = 0;
    double bw_gbps = 0.0;
    int32_t pinned_start = -1;
    int32_t pinned_end = -1;
    uint32_t tp_size = 1;
};

inline PpNodeCapacity aggregate_tp_stage_capacity(const std::vector<PpNodeCapacity>& rank_caps) {
    PpNodeCapacity agg{};
    if (rank_caps.empty()) {
        agg.tp_size = 1u;
        return agg;
    }
    agg.tp_size = static_cast<uint32_t>(rank_caps.size());
    uint64_t min_free = rank_caps[0].free_mem_bytes;
    for (const auto& c : rank_caps) {
        if (c.free_mem_bytes < min_free) min_free = c.free_mem_bytes;
        agg.bw_gbps += c.bw_gbps;
    }
    const uint64_t tp_u64 = static_cast<uint64_t>(agg.tp_size);
    agg.free_mem_bytes = (min_free > UINT64_MAX / tp_u64) ? UINT64_MAX : (min_free * tp_u64);
    agg.pinned_start = rank_caps[0].pinned_start;
    agg.pinned_end = rank_caps[0].pinned_end;
    return agg;
}

struct PpLayerSlice {
    int layer_start = 0;
    int layer_end = -1;
    int num_layers() const { return (layer_end >= layer_start) ? (layer_end - layer_start + 1) : 0; }
};

struct PpConfig {
    PpRole role = PpRole::Disabled;
    int layer_start = 0;
    int layer_end = -1;
    bool auto_layers = false;
    std::string next_host;
    int next_port = 0;
    std::string listen_host = "0.0.0.0";
    int listen_port = 0;
    int timeout_ms = 5000;
    int boot_timeout_ms = 120000;
    bool local_fallback = false;
    uint64_t free_mem_bytes = 0;
    uint64_t total_mem_bytes = 0;
    float bw_gbps = 0.0f;
    uint32_t tp_size = 1u;
    PpWireQuantMode wire_quant_mode = PpWireQuantMode::None;
    std::vector<PpEndpoint> hedge_peers;
    int hedge_delay_ms = 0;
    bool udp_fec_enabled = false;
    int udp_port_offset = 100;
    uint32_t udp_fec_max_payload_bytes = kPpUdpFecDefaultMaxPayloadBytes;
    bool ws_enabled = false;

    bool enabled() const { return role != PpRole::Disabled; }
};

struct PpTelemetry {
    std::atomic<uint64_t> handoffs{0};
    std::atomic<uint64_t> activations_sent{0};
    std::atomic<uint64_t> activations_recv{0};
    std::atomic<uint64_t> bytes_sent{0};
    std::atomic<uint64_t> bytes_recv{0};
    std::atomic<uint64_t> errors{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> handoff_ms_ema_bits{0};
    std::atomic<uint64_t> rtt_samples{0};
    std::atomic<uint64_t> rtt_ms_ema_bits{0};
    std::atomic<uint64_t> wire_bytes_raw{0};
    std::atomic<uint64_t> wire_bytes_sent{0};
    std::atomic<uint64_t> hedge_sends{0};
    std::atomic<uint64_t> hedge_wins{0};
    std::atomic<uint64_t> hedge_dedup_drops{0};
    std::atomic<uint64_t> primary_rtt_samples{0};
    std::atomic<uint64_t> primary_rtt_ms_ema_bits{0};
    std::atomic<uint64_t> hedge_rtt_samples{0};
    std::atomic<uint64_t> hedge_rtt_ms_ema_bits{0};
    std::atomic<uint64_t> udp_fec_frames_sent{0};
    std::atomic<uint64_t> udp_fec_frames_recv{0};
    std::atomic<uint64_t> udp_fec_recoveries{0};
    std::atomic<uint64_t> udp_fec_tcp_fallbacks{0};

    double handoff_ms_ema() const {
        uint64_t bits = handoff_ms_ema_bits.load(std::memory_order_relaxed);
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(double));
        return v;
    }

    double rtt_ms_ema() const {
        uint64_t bits = rtt_ms_ema_bits.load(std::memory_order_relaxed);
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(double));
        return v;
    }

    double primary_rtt_ms_ema() const {
        uint64_t bits = primary_rtt_ms_ema_bits.load(std::memory_order_relaxed);
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(double));
        return v;
    }

    double hedge_rtt_ms_ema() const {
        uint64_t bits = hedge_rtt_ms_ema_bits.load(std::memory_order_relaxed);
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(double));
        return v;
    }

    void record_primary_rtt_ms(double ms) {
        if (ms < 0.0) ms = 0.0;
        uint64_t count = primary_rtt_samples.fetch_add(1u, std::memory_order_relaxed) + 1u;
        double cur = primary_rtt_ms_ema();
        double next = (count == 1u) ? ms : (0.8 * cur + 0.2 * ms);
        uint64_t bits = 0;
        std::memcpy(&bits, &next, sizeof(double));
        primary_rtt_ms_ema_bits.store(bits, std::memory_order_relaxed);
    }

    void record_hedge_rtt_ms(double ms) {
        if (ms < 0.0) ms = 0.0;
        uint64_t count = hedge_rtt_samples.fetch_add(1u, std::memory_order_relaxed) + 1u;
        double cur = hedge_rtt_ms_ema();
        double next = (count == 1u) ? ms : (0.8 * cur + 0.2 * ms);
        uint64_t bits = 0;
        std::memcpy(&bits, &next, sizeof(double));
        hedge_rtt_ms_ema_bits.store(bits, std::memory_order_relaxed);
    }

    void record_handoff_ms(double ms) {
        uint64_t count = handoffs.fetch_add(1u, std::memory_order_relaxed) + 1u;
        double cur = handoff_ms_ema();
        double next = (count == 1u) ? ms : (0.8 * cur + 0.2 * ms);
        uint64_t bits = 0;
        std::memcpy(&bits, &next, sizeof(double));
        handoff_ms_ema_bits.store(bits, std::memory_order_relaxed);
    }

    void record_rtt_ms(double ms) {
        if (ms < 0.0) ms = 0.0;
        uint64_t count = rtt_samples.fetch_add(1u, std::memory_order_relaxed) + 1u;
        double cur = rtt_ms_ema();
        double next = (count == 1u) ? ms : (0.8 * cur + 0.2 * ms);
        uint64_t bits = 0;
        std::memcpy(&bits, &next, sizeof(double));
        rtt_ms_ema_bits.store(bits, std::memory_order_relaxed);
    }
};

enum class PpBackendId : uint8_t {
    Unknown = 0,
    Cuda = 1,
    Rocm = 2,
    Metal = 3,
    Cpu = 4,
};

inline const char* pp_backend_name(PpBackendId id) {
    switch (id) {
        case PpBackendId::Cuda: return "cuda";
        case PpBackendId::Rocm: return "rocm";
        case PpBackendId::Metal: return "metal";
        case PpBackendId::Cpu: return "cpu";
        default: return "unknown";
    }
}

inline PpBackendId pp_backend_from_flags(uint32_t flags) {
    switch (flags & 0xFu) {
        case 1u: return PpBackendId::Cuda;
        case 2u: return PpBackendId::Rocm;
        case 3u: return PpBackendId::Metal;
        case 4u: return PpBackendId::Cpu;
        default: return PpBackendId::Unknown;
    }
}

inline PpBackendId pp_detect_local_backend() {
#if defined(WARPGRID_METAL)
    return PpBackendId::Metal;
#elif defined(WARPGRID_ROCM)
    return PpBackendId::Rocm;
#elif !defined(WARPGRID_NO_CUDA)
    return PpBackendId::Cuda;
#else
    return PpBackendId::Cpu;
#endif
}

inline uint32_t pp_encode_handshake_flags(
    PpBackendId backend, bool standby, uint32_t tp_size = 1u, uint64_t total_mem_bytes = 0u) {
    uint32_t f = (static_cast<uint32_t>(backend) & 0xFu) | kPpHandshakeFlagAckChain;
    if (standby) f |= kPpHandshakeFlagStandby;
    const uint32_t clamped_tp = std::min<uint32_t>(std::max<uint32_t>(1u, tp_size), 255u);
    f |= (clamped_tp & kPpHandshakeTpSizeMask) << kPpHandshakeTpSizeShift;
    const uint64_t units = (total_mem_bytes + kPpHandshakeTotalMemUnitBytes - 1u) / kPpHandshakeTotalMemUnitBytes;
    const uint32_t clamped_units = static_cast<uint32_t>(std::min<uint64_t>(units, 0xFFFFull));
    f |= (clamped_units & 0xFFFFu) << kPpHandshakeTotalMemShift;
    return f;
}

inline bool pp_handshake_is_standby(uint32_t flags) {
    return (flags & kPpHandshakeFlagStandby) != 0u;
}

inline uint32_t pp_handshake_tp_size(uint32_t flags) {
    const uint32_t tp = (flags >> kPpHandshakeTpSizeShift) & kPpHandshakeTpSizeMask;
    return tp > 0u ? tp : 1u;
}

inline uint64_t pp_handshake_total_mem_bytes(uint32_t flags) {
    const uint64_t units = static_cast<uint64_t>((flags >> kPpHandshakeTotalMemShift) & 0xFFFFu);
    return units * kPpHandshakeTotalMemUnitBytes;
}

struct PpStageTelemetryNode {
    uint32_t rank = 0;
    std::string role = "head";
    std::string endpoint = "local";
    std::string backend = "unknown";
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    int32_t layer_count = 0;
    uint32_t tp_size = 1;
    std::string status = "READY";
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    uint64_t handoffs = 0;
    uint64_t bytes_tx = 0;
    uint64_t bytes_rx = 0;
    double rtt_ema_ms = 0.0;
    uint64_t fallbacks = 0;
};

struct PpTelemetryTotals {
    std::string split_mode = "dense";
    uint32_t stage_count = 0;
    uint32_t ready_stages = 0;
    uint32_t fallback_stages = 0;
    uint32_t total_layers = 0;
    uint64_t cluster_gpu_mem_used_bytes = 0;
    uint64_t cluster_gpu_mem_total_bytes = 0;
    uint64_t total_handoffs = 0;
    uint64_t activations_sent = 0;
    uint64_t activations_recv = 0;
    uint64_t total_bytes_tx = 0;
    uint64_t total_bytes_rx = 0;
    uint64_t total_fallbacks = 0;
    double stage_rtt_ema_ms = 0.0;
    std::string wire_quant_mode = "none";
    uint64_t wire_bytes_raw = 0;
    uint64_t wire_bytes_sent = 0;
    uint64_t hedge_sends = 0;
    uint64_t hedge_wins = 0;
    uint64_t hedge_dedup_drops = 0;
    double primary_rtt_ema_ms = 0.0;
    double hedge_rtt_ema_ms = 0.0;
    uint64_t udp_fec_frames_sent = 0;
    uint64_t udp_fec_frames_recv = 0;
    uint64_t udp_fec_recoveries = 0;
    uint64_t udp_fec_tcp_fallbacks = 0;
};

struct PpTelemetrySnapshot {
    PpTelemetryTotals totals;
    std::vector<PpStageTelemetryNode> nodes;
};

inline bool parse_pp_role(const std::string& s, PpRole& out) {
    if (s == "head") {
        out = PpRole::Head;
        return true;
    }
    if (s == "worker") {
        out = PpRole::Worker;
        return true;
    }
    if (s == "tail") {
        out = PpRole::Tail;
        return true;
    }
    return false;
}

inline const char* pp_role_name(PpRole r) {
    switch (r) {
        case PpRole::Disabled: return "disabled";
        case PpRole::Head: return "head";
        case PpRole::Worker: return "worker";
        case PpRole::Tail: return "tail";
    }
    return "unknown";
}

inline bool parse_pp_layer_range(const std::string& s, int& start_out, int& end_out) {
    const size_t dash = s.find('-');
    if (dash == std::string::npos || dash == 0 || dash + 1 >= s.size()) return false;
    if (s.find('-', dash + 1) != std::string::npos) return false;
    auto parse_nonneg = [](const std::string& part, int& v) -> bool {
        if (part.empty()) return false;
        for (char c : part) {
            if (c < '0' || c > '9') return false;
        }
        try {
            long long val = std::stoll(part);
            if (val < 0 || val > 1000000) return false;
            v = (int)val;
            return true;
        } catch (...) {
            return false;
        }
    };
    int a = -1, b = -1;
    if (!parse_nonneg(s.substr(0, dash), a) || !parse_nonneg(s.substr(dash + 1), b)) return false;
    if (a > b) return false;
    start_out = a;
    end_out = b;
    return true;
}

inline bool parse_pp_layer_spec(const std::string& s, int& start_out, int& end_out, bool& auto_out) {
    if (s == "auto") {
        auto_out = true;
        start_out = 0;
        end_out = -1;
        return true;
    }
    auto_out = false;
    return parse_pp_layer_range(s, start_out, end_out);
}

inline bool parse_pp_host_port(const std::string& s, std::string& host_out, int& port_out) {
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= s.size()) return false;
    std::string h = s.substr(0, colon);
    std::string p_str = s.substr(colon + 1);
    for (char c : p_str) {
        if (c < '0' || c > '9') return false;
    }
    try {
        long long p = std::stoll(p_str);
        if (p < 1 || p > 65535) return false;
        host_out = std::move(h);
        port_out = (int)p;
        return true;
    } catch (...) {
        return false;
    }
}

inline bool parse_pp_hedge_peers(const std::string& spec, std::vector<PpEndpoint>& out) {
    out.clear();
    if (spec.empty()) return false;
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string item = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
        PpEndpoint ep{};
        if (!parse_pp_host_port(item, ep.host, ep.port)) {
            out.clear();
            return false;
        }
        out.push_back(std::move(ep));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

inline bool parse_pp_next_with_hedges(
    const std::string& spec, std::string& primary_host, int& primary_port, std::vector<PpEndpoint>& hedges) {
    if (spec.empty()) return false;
    const size_t pipe = spec.find('|');
    if (pipe == std::string::npos) {
        return parse_pp_host_port(spec, primary_host, primary_port);
    }
    if (!parse_pp_host_port(spec.substr(0, pipe), primary_host, primary_port)) return false;
    size_t pos = pipe + 1;
    while (pos <= spec.size()) {
        size_t next_pipe = spec.find('|', pos);
        std::string item = (next_pipe == std::string::npos) ? spec.substr(pos) : spec.substr(pos, next_pipe - pos);
        PpEndpoint ep{};
        if (!parse_pp_host_port(item, ep.host, ep.port)) return false;
        hedges.push_back(std::move(ep));
        if (next_pipe == std::string::npos) break;
        pos = next_pipe + 1;
    }
    return true;
}

inline bool parse_pp_listen_spec(const std::string& s, std::string& host_out, int& port_out) {
    if (s.empty()) return false;
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos) {
        for (char c : s) {
            if (c < '0' || c > '9') return false;
        }
        try {
            long long p = std::stoll(s);
            if (p < 1 || p > 65535) return false;
            host_out.clear();
            port_out = (int)p;
            return true;
        } catch (...) {
            return false;
        }
    }
    return parse_pp_host_port(s, host_out, port_out);
}

inline uint64_t compute_pp_model_digest(
    const std::string& arch_name, int vocab_size, int hidden_size, int intermediate_size,
    int num_hidden_layers, int num_attention_heads, int num_key_value_heads, int head_dim) {
    uint64_t h = 14695981039346656037ull;
    auto mix_bytes = [&](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ull;
        }
    };
    auto mix_i32 = [&](int32_t v) { mix_bytes(&v, sizeof(v)); };
    mix_bytes(arch_name.data(), arch_name.size());
    mix_i32(vocab_size);
    mix_i32(hidden_size);
    mix_i32(intermediate_size);
    mix_i32(num_hidden_layers);
    mix_i32(num_attention_heads);
    mix_i32(num_key_value_heads);
    mix_i32(head_dim);
    return h;
}

inline std::vector<PpLayerSlice> compute_proportional_layer_splits_unpinned(
    int num_layers, uint64_t bytes_per_layer, const std::vector<PpNodeCapacity>& nodes) {
    if (num_layers <= 0) {
        throw std::runtime_error("compute_proportional_layer_splits: num_layers must be > 0");
    }
    if (nodes.empty()) {
        throw std::runtime_error("compute_proportional_layer_splits: nodes must be non-empty");
    }
    const size_t n = nodes.size();
    std::vector<int> cap(n, num_layers);
    int64_t total_cap = 0;
    for (size_t i = 0; i < n; ++i) {
        if (bytes_per_layer > 0) {
            uint64_t c = nodes[i].free_mem_bytes / bytes_per_layer;
            cap[i] = (int)std::min<uint64_t>((uint64_t)num_layers, c);
        }
        total_cap += cap[i];
    }
    if (total_cap < num_layers) {
        throw std::runtime_error("compute_proportional_layer_splits: insufficient aggregate memory");
    }

    std::vector<double> weight(n, 0.0);
    double sum_bw = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (nodes[i].bw_gbps > 0.0) {
            weight[i] = nodes[i].bw_gbps;
            sum_bw += nodes[i].bw_gbps;
        }
    }
    if (sum_bw <= 0.0) {
        for (size_t i = 0; i < n; ++i) weight[i] = (double)std::max(1, cap[i]);
    } else {
        for (size_t i = 0; i < n; ++i) {
            if (weight[i] <= 0.0) weight[i] = 1e-6;
        }
    }

    std::vector<int> assigned(n, 0);
    std::vector<bool> active(n, true);
    for (size_t i = 0; i < n; ++i) {
        if (cap[i] <= 0) active[i] = false;
    }

    int remaining = num_layers;
    std::vector<double> exact(n, 0.0);
    while (remaining > 0) {
        double wsum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (active[i]) wsum += weight[i];
        }
        if (wsum <= 0.0) break;

        bool clamped_any = false;
        for (size_t i = 0; i < n; ++i) {
            if (!active[i]) continue;
            exact[i] = (double)remaining * (weight[i] / wsum);
            if (exact[i] >= (double)cap[i]) {
                assigned[i] = cap[i];
                remaining -= cap[i];
                active[i] = false;
                clamped_any = true;
            }
        }
        if (!clamped_any) {
            std::vector<std::pair<double, size_t>> rems;
            int floor_sum = 0;
            for (size_t i = 0; i < n; ++i) {
                if (!active[i]) continue;
                int fl = std::min(cap[i], (int)std::floor(exact[i]));
                assigned[i] = fl;
                floor_sum += fl;
                if (fl < cap[i]) {
                    rems.push_back({exact[i] - (double)fl, i});
                }
            }
            remaining -= floor_sum;
            std::stable_sort(rems.begin(), rems.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            for (size_t k = 0; k < rems.size() && remaining > 0; ++k) {
                size_t idx = rems[k].second;
                if (assigned[idx] < cap[idx]) {
                    assigned[idx] += 1;
                    --remaining;
                }
            }
            break;
        }
    }

    for (size_t i = 0; i < n && remaining > 0; ++i) {
        int room = cap[i] - assigned[i];
        if (room > 0) {
            int take = std::min(room, remaining);
            assigned[i] += take;
            remaining -= take;
        }
    }

    std::vector<PpLayerSlice> out(n);
    int cur = 0;
    for (size_t i = 0; i < n; ++i) {
        if (assigned[i] > 0) {
            out[i].layer_start = cur;
            out[i].layer_end = cur + assigned[i] - 1;
            cur += assigned[i];
        } else {
            out[i].layer_start = cur;
            out[i].layer_end = cur - 1;
        }
    }
    return out;
}

inline std::vector<PpLayerSlice> compute_proportional_layer_splits(
    int num_layers, uint64_t bytes_per_layer, const std::vector<PpNodeCapacity>& nodes) {
    if (num_layers <= 0) {
        throw std::runtime_error("compute_proportional_layer_splits: num_layers must be > 0");
    }
    if (nodes.empty()) {
        throw std::runtime_error("compute_proportional_layer_splits: nodes must be non-empty");
    }
    bool any_pinned = false;
    for (const auto& nd : nodes) {
        if (nd.pinned_start >= 0 || nd.pinned_end >= 0) {
            any_pinned = true;
            break;
        }
    }
    if (!any_pinned) {
        return compute_proportional_layer_splits_unpinned(num_layers, bytes_per_layer, nodes);
    }

    const size_t n = nodes.size();
    std::vector<PpLayerSlice> out(n);
    int prev_end = -1;
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j < n && nodes[j].pinned_start < 0 && nodes[j].pinned_end < 0) {
            ++j;
        }
        if (j < n) {
            const int ps = nodes[j].pinned_start;
            const int pe = nodes[j].pinned_end;
            if (ps < 0 || pe < ps || pe >= num_layers) {
                throw std::runtime_error("compute_proportional_layer_splits: invalid pinned layer range");
            }
            if (j == 0 && ps != 0) {
                throw std::runtime_error("compute_proportional_layer_splits: pinned head stage must start at 0");
            }
            if (j + 1 == n && pe != num_layers - 1) {
                throw std::runtime_error("compute_proportional_layer_splits: pinned tail stage must end at last layer");
            }
            if (ps <= prev_end) {
                throw std::runtime_error("compute_proportional_layer_splits: overlapping pinned layer ranges");
            }
            const int gap_start = prev_end + 1;
            const int gap_layers = ps - gap_start;
            if (j > i) {
                if (gap_layers <= 0) {
                    throw std::runtime_error("compute_proportional_layer_splits: no layers left for standby stages");
                }
                std::vector<PpNodeCapacity> sub(nodes.begin() + (ptrdiff_t)i, nodes.begin() + (ptrdiff_t)j);
                auto sub_splits = compute_proportional_layer_splits_unpinned(gap_layers, bytes_per_layer, sub);
                for (size_t k = 0; k < sub_splits.size(); ++k) {
                    out[i + k].layer_start = gap_start + sub_splits[k].layer_start;
                    out[i + k].layer_end = gap_start + sub_splits[k].layer_end;
                }
            } else if (gap_layers != 0) {
                throw std::runtime_error("compute_proportional_layer_splits: gap between adjacent pinned stages");
            }
            out[j].layer_start = ps;
            out[j].layer_end = pe;
            prev_end = pe;
            i = j + 1;
        } else {
            const int gap_start = prev_end + 1;
            const int gap_layers = num_layers - gap_start;
            if (gap_layers <= 0) {
                throw std::runtime_error("compute_proportional_layer_splits: no trailing layers for standby stages");
            }
            std::vector<PpNodeCapacity> sub(nodes.begin() + (ptrdiff_t)i, nodes.end());
            auto sub_splits = compute_proportional_layer_splits_unpinned(gap_layers, bytes_per_layer, sub);
            for (size_t k = 0; k < sub_splits.size(); ++k) {
                out[i + k].layer_start = gap_start + sub_splits[k].layer_start;
                out[i + k].layer_end = gap_start + sub_splits[k].layer_end;
            }
            prev_end = num_layers - 1;
            i = n;
        }
    }
    if (prev_end != num_layers - 1) {
        throw std::runtime_error("compute_proportional_layer_splits: pinned ranges do not cover all layers");
    }
    return out;
}

inline PpHandshakeStatus validate_pp_assign_layers(
    const PpAssignLayersHeader& hdr, int num_hidden_layers, PpRole role) {
    if (num_hidden_layers <= 0) return PpHandshakeStatus::TotalLayersMismatch;
    if (hdr.layer_start < 0 || hdr.layer_end < hdr.layer_start || hdr.layer_end >= num_hidden_layers) {
        return PpHandshakeStatus::InvalidRange;
    }
    if (hdr.world_size == 0 || hdr.stage_rank >= hdr.world_size) {
        return PpHandshakeStatus::InvalidRange;
    }
    const PpRole effective_role =
        ((hdr.flags & kPpAssignFlagPromoteToTail) != 0u) ? PpRole::Tail : role;
    if (effective_role == PpRole::Head && hdr.layer_start != 0) {
        return PpHandshakeStatus::InvalidRange;
    }
    if (effective_role == PpRole::Tail && hdr.layer_end != num_hidden_layers - 1) {
        return PpHandshakeStatus::InvalidRange;
    }
    return PpHandshakeStatus::Ok;
}

inline PpHandshakeStatus validate_pp_adjacent_handshake(
    const PpHandshakeInfo& upstream, const PpHandshakeInfo& downstream) {
    if (upstream.magic != kPpMagic || downstream.magic != kPpMagic ||
        upstream.protocol_version != kPpProtocolVersion ||
        downstream.protocol_version != kPpProtocolVersion) {
        return PpHandshakeStatus::BadMagicOrVersion;
    }
    if (upstream.model_digest_u64 != downstream.model_digest_u64) {
        return PpHandshakeStatus::DigestMismatch;
    }
    if (upstream.hidden_dim == 0 || upstream.hidden_dim != downstream.hidden_dim) {
        return PpHandshakeStatus::HiddenDimMismatch;
    }
    if (upstream.num_streams == 0 || upstream.num_streams != downstream.num_streams) {
        return PpHandshakeStatus::NumStreamsMismatch;
    }
    if (upstream.vocab_size != downstream.vocab_size) {
        return PpHandshakeStatus::VocabMismatch;
    }
    if (upstream.num_hidden_layers <= 0 || upstream.num_hidden_layers != downstream.num_hidden_layers) {
        return PpHandshakeStatus::TotalLayersMismatch;
    }
    const bool up_standby = pp_handshake_is_standby(upstream.flags);
    const bool dn_standby = pp_handshake_is_standby(downstream.flags);
    if (!up_standby &&
        (upstream.layer_start < 0 || upstream.layer_end < upstream.layer_start ||
         upstream.layer_end >= upstream.num_hidden_layers)) {
        return PpHandshakeStatus::InvalidRange;
    }
    if (!dn_standby &&
        (downstream.layer_start < 0 || downstream.layer_end < downstream.layer_start ||
         downstream.layer_end >= downstream.num_hidden_layers)) {
        return PpHandshakeStatus::InvalidRange;
    }
    const bool bypass_rebalance =
        ((upstream.flags | downstream.flags) & kPpHandshakeFlagRebalanceBypass) != 0u;
    if (!up_standby && !dn_standby && !bypass_rebalance && downstream.layer_start != upstream.layer_end + 1) {
        return PpHandshakeStatus::LayerRangeOverlapOrGap;
    }
    return PpHandshakeStatus::Ok;
}

inline const char* pp_handshake_status_str(PpHandshakeStatus st) {
    switch (st) {
        case PpHandshakeStatus::Ok: return "OK";
        case PpHandshakeStatus::BadMagicOrVersion: return "bad magic or protocol version";
        case PpHandshakeStatus::DigestMismatch: return "model digest mismatch";
        case PpHandshakeStatus::HiddenDimMismatch: return "hidden_dim mismatch";
        case PpHandshakeStatus::NumStreamsMismatch: return "num_streams mismatch";
        case PpHandshakeStatus::LayerRangeOverlapOrGap: return "layer range overlap or gap";
        case PpHandshakeStatus::InvalidRange: return "invalid layer range";
        case PpHandshakeStatus::VocabMismatch: return "vocab_size mismatch";
        case PpHandshakeStatus::TotalLayersMismatch: return "num_hidden_layers mismatch";
    }
    return "unknown";
}

class PpComm {
public:
    explicit PpComm(const PpConfig& cfg) : cfg_(cfg) {}
    ~PpComm() {
        if (cfg_.role == PpRole::Head && !is_failed_over() && !shutdown_sent_ &&
            downstream_fd_ != kInvalidSocket) {
            (void)send_shutdown();
        }
        close_all();
    }

    PpComm(const PpComm&) = delete;
    PpComm& operator=(const PpComm&) = delete;

    const PpConfig& config() const { return cfg_; }
    const PpTelemetry& telemetry() const { return telemetry_; }
    bool is_failed_over() const { return failed_over_.load(std::memory_order_acquire); }
    PpWireQuantMode negotiated_wire_quant_mode() const {
        if (cfg_.role == PpRole::Tail) {
            return upstream_wire_quant_.load(std::memory_order_acquire);
        }
        return downstream_wire_quant_.load(std::memory_order_acquire);
    }
    uint64_t peer_downstream_free_mem_bytes() const { return peer_downstream_free_mem_; }
    float peer_downstream_bw_gbps() const { return peer_downstream_bw_gbps_; }
    uint64_t peer_upstream_free_mem_bytes() const { return peer_upstream_free_mem_; }
    float peer_upstream_bw_gbps() const { return peer_upstream_bw_gbps_; }
    const PpHandshakeInfo& local_info() const { return local_info_; }

    uint32_t active_stage_count() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        uint32_t count = 1u;
        for (const auto& dc : downstream_chain_) {
            if (!dc.failed_over) ++count;
        }
        return count;
    }

    uint32_t max_world_size() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        return static_cast<uint32_t>(1u + downstream_chain_.size());
    }

    bool can_rebalance() const {
        return cfg_.role == PpRole::Head && !is_failed_over() &&
               downstream_fd_ != kInvalidSocket && active_stage_count() >= 3u;
    }

    uint32_t downstream_stage_rank() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        return downstream_peer_.known ? downstream_peer_.stage_rank : (local_info_.stage_rank + 1u);
    }

    bool is_upstream_connected() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        return upstream_fd_ != kInvalidSocket && upstream_peer_.connected;
    }

    bool bypass_direct_downstream_on_failure() {
        size_t dead_idx = static_cast<size_t>(-1);
        size_t next_idx = static_cast<size_t>(-1);
        std::string target_host;
        int target_port = 0;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            for (size_t i = 0; i < downstream_chain_.size(); ++i) {
                if (downstream_chain_[i].failed_over) continue;
                if (dead_idx == static_cast<size_t>(-1)) {
                    dead_idx = i;
                } else {
                    next_idx = i;
                    target_host = downstream_chain_[i].dial_host;
                    target_port = downstream_chain_[i].dial_port;
                    break;
                }
            }
        }
        if (next_idx == static_cast<size_t>(-1) || target_host.empty() || target_port <= 0) {
            close_downstream_on_failure();
            return false;
        }
        if (!connect_downstream_bypass(target_host, target_port)) {
            close_downstream_on_failure();
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            if (dead_idx < downstream_chain_.size()) {
                downstream_chain_[dead_idx].connected = false;
                downstream_chain_[dead_idx].failed_over = true;
                downstream_chain_[dead_idx].layer_start = 0;
                downstream_chain_[dead_idx].layer_end = -1;
            }
            if (next_idx < downstream_chain_.size()) {
                downstream_chain_[next_idx].connected = true;
                downstream_chain_[next_idx].failed_over = false;
                downstream_peer_ = downstream_chain_[next_idx];
            }
            cfg_.next_host = target_host;
            cfg_.next_port = target_port;
        }
        return true;
    }

    void close_downstream_on_failure() {
        close_downstream();
        std::lock_guard<std::mutex> lk(peer_mu_);
        downstream_peer_.connected = false;
        for (auto& dc : downstream_chain_) {
            dc.connected = false;
            dc.failed_over = true;
            dc.layer_start = 0;
            dc.layer_end = -1;
        }
    }

    bool send_downstream_failed(uint64_t req_seq, uint32_t failed_stage_rank, uint32_t surviving_stages) {
        if (upstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpDownstreamFailedHeader df{};
        df.req_seq = req_seq;
        df.failed_stage_rank = failed_stage_rank;
        df.surviving_stages = surviving_stages;
        bool ok = send_frame(upstream_fd_, PpMsgType::PP_MSG_DOWNSTREAM_FAILED, &df, sizeof(df), cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool consume_downstream_failed(PpDownstreamFailedHeader& out) {
        if (!has_downstream_failed_) return false;
        out = last_downstream_failed_;
        has_downstream_failed_ = false;
        last_downstream_failed_ = PpDownstreamFailedHeader{};
        if (cfg_.role != PpRole::Head && out.failed_stage_rank > local_info_.stage_rank) {
            const bool truncate_beyond = (out.surviving_stages <= out.failed_stage_rank);
            std::lock_guard<std::mutex> lk(peer_mu_);
            for (auto& dc : downstream_chain_) {
                if (dc.failed_over) continue;
                const bool is_dead = (dc.stage_rank == out.failed_stage_rank) ||
                                     (truncate_beyond && dc.stage_rank > out.failed_stage_rank);
                if (is_dead) {
                    dc.connected = false;
                    dc.failed_over = true;
                    dc.layer_start = 0;
                    dc.layer_end = -1;
                }
            }
        }
        return true;
    }

    bool wait_for_downstream_failed(PpDownstreamFailedHeader& out, int wait_ms = -1) {
        if (consume_downstream_failed(out)) return true;
        if (cfg_.role != PpRole::Head || is_failed_over() || downstream_fd_ == kInvalidSocket) {
            return false;
        }
        const uint32_t active = active_stage_count();
        if (active < 3u) return false;
        const int tmo = (wait_ms > 0)
            ? wait_ms
            : std::max(cfg_.timeout_ms, 500) * static_cast<int>(active - 1u);
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED ||
            fh.payload_bytes != sizeof(PpDownstreamFailedHeader)) {
            return false;
        }
        return recv_exact_timeout(downstream_fd_, &out, sizeof(out), cfg_.timeout_ms);
    }

    bool rebalance_surviving_stages(
        int total_layers, uint64_t bytes_per_layer, int dead_stage_rank,
        int& new_local_start, int& new_local_end, bool truncate_beyond_dead = false) {
        if (cfg_.role != PpRole::Head || total_layers <= 0 || dead_stage_rank < 1) {
            return false;
        }
        std::vector<PpNodeCapacity> surviving_nodes;
        std::vector<size_t> surviving_chain_indices;
        std::string bypass_host;
        int bypass_port = 0;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            PpNodeCapacity head_cap{};
            head_cap.free_mem_bytes = local_info_.free_mem_bytes;
            head_cap.bw_gbps = static_cast<double>(local_info_.bw_gbps);
            head_cap.tp_size = pp_handshake_tp_size(local_info_.flags);
            surviving_nodes.push_back(head_cap);
            for (size_t i = 0; i < downstream_chain_.size(); ++i) {
                const auto& dc = downstream_chain_[i];
                if (dc.failed_over || dc.stage_rank == static_cast<uint32_t>(dead_stage_rank)) {
                    continue;
                }
                if (truncate_beyond_dead && dead_stage_rank > 1 &&
                    dc.stage_rank > static_cast<uint32_t>(dead_stage_rank)) {
                    continue;
                }
                PpNodeCapacity c{};
                c.free_mem_bytes = dc.free_mem_bytes;
                c.bw_gbps = static_cast<double>(dc.bw_gbps);
                c.tp_size = dc.tp_size;
                surviving_nodes.push_back(c);
                surviving_chain_indices.push_back(i);
                if (dead_stage_rank == 1 && bypass_host.empty()) {
                    bypass_host = dc.dial_host;
                    bypass_port = dc.dial_port;
                }
            }
        }

        if (surviving_nodes.size() == 1u) {
            if (!cfg_.local_fallback) return false;
            if (bytes_per_layer > 0u &&
                surviving_nodes[0].free_mem_bytes / bytes_per_layer < static_cast<uint64_t>(total_layers)) {
                return false;
            }
            mark_failed_over();
            {
                std::lock_guard<std::mutex> lk(peer_mu_);
                cfg_.layer_start = 0;
                cfg_.layer_end = total_layers - 1;
                local_info_.layer_start = 0;
                local_info_.layer_end = total_layers - 1;
                if (local_info_.num_hidden_layers <= 0) {
                    local_info_.num_hidden_layers = total_layers;
                }
                local_info_.world_size = 1u;
            }
            new_local_start = 0;
            new_local_end = total_layers - 1;
            return true;
        }

        if (dead_stage_rank == 1) {
            if (bypass_host.empty() || bypass_port <= 0) return false;
        } else if (downstream_fd_ == kInvalidSocket) {
            return false;
        }

        std::vector<PpLayerSlice> splits;
        try {
            splits = compute_proportional_layer_splits(total_layers, bytes_per_layer, surviving_nodes);
        } catch (...) {
            return false;
        }
        if (splits.size() != surviving_nodes.size()) return false;

        const uint16_t new_world = static_cast<uint16_t>(splits.size());
        PpAssignLayersHeader head_check{};
        head_check.layer_start = splits[0].layer_start;
        head_check.layer_end = splits[0].layer_end;
        head_check.world_size = new_world;
        head_check.stage_rank = 0u;
        head_check.flags = kPpAssignFlagRebalance;
        if (validate_pp_assign_layers(head_check, total_layers, PpRole::Head) != PpHandshakeStatus::Ok) {
            return false;
        }

        std::vector<PpAssignLayersHeader> down_assigns;
        down_assigns.reserve(splits.size() - 1u);
        for (size_t i = 1; i < splits.size(); ++i) {
            PpAssignLayersHeader h{};
            h.layer_start = splits[i].layer_start;
            h.layer_end = splits[i].layer_end;
            h.world_size = new_world;
            h.stage_rank = static_cast<uint16_t>(i);
            h.flags = kPpAssignFlagRebalance;
            const bool is_new_tail = (i + 1u == splits.size());
            if (is_new_tail) {
                h.flags |= kPpAssignFlagPromoteToTail;
            }
            const PpRole r = is_new_tail ? PpRole::Tail : PpRole::Worker;
            if (validate_pp_assign_layers(h, total_layers, r) != PpHandshakeStatus::Ok) {
                return false;
            }
            down_assigns.push_back(h);
        }

        if (dead_stage_rank == 1) {
            if (!connect_downstream_bypass(bypass_host, bypass_port)) {
                return false;
            }
        }

        if (!send_assign_layers(down_assigns)) return false;
        std::vector<PpAssignLayersAckHeader> down_acks;
        if (!recv_assign_layers_ack_chain(down_acks) || down_acks.empty() ||
            down_acks[0].status != static_cast<uint32_t>(PpHandshakeStatus::Ok)) {
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            cfg_.layer_start = splits[0].layer_start;
            cfg_.layer_end = splits[0].layer_end;
            local_info_.layer_start = splits[0].layer_start;
            local_info_.layer_end = splits[0].layer_end;
            local_info_.world_size = new_world;
            local_info_.stage_rank = 0u;
            for (auto& dc : downstream_chain_) {
                if (dc.failed_over) continue;
                const bool is_dead = (dc.stage_rank == static_cast<uint32_t>(dead_stage_rank)) ||
                                     (truncate_beyond_dead && dead_stage_rank > 1 &&
                                      dc.stage_rank > static_cast<uint32_t>(dead_stage_rank));
                if (is_dead) {
                    dc.connected = false;
                    dc.failed_over = true;
                    dc.layer_start = 0;
                    dc.layer_end = -1;
                }
            }
            for (size_t k = 0; k < surviving_chain_indices.size() && k < down_assigns.size(); ++k) {
                auto& dc = downstream_chain_[surviving_chain_indices[k]];
                dc.stage_rank = down_assigns[k].stage_rank;
                dc.layer_start = down_assigns[k].layer_start;
                dc.layer_end = down_assigns[k].layer_end;
                dc.connected = true;
                dc.failed_over = false;
                if (k < down_acks.size() && down_acks[k].gpu_mem_total_bytes > 0u) {
                    dc.gpu_mem_used_bytes = down_acks[k].gpu_mem_used_bytes;
                    dc.gpu_mem_total_bytes = down_acks[k].gpu_mem_total_bytes;
                }
            }
            if (!surviving_chain_indices.empty()) {
                const auto& first = downstream_chain_[surviving_chain_indices[0]];
                downstream_peer_ = first;
                if (dead_stage_rank == 1 && !first.dial_host.empty() && first.dial_port > 0) {
                    cfg_.next_host = first.dial_host;
                    cfg_.next_port = first.dial_port;
                }
            }
        }
        telemetry_.fallbacks.fetch_add(1u, std::memory_order_relaxed);
        errors_baseline_.store(telemetry_.errors.load(std::memory_order_relaxed), std::memory_order_relaxed);
        new_local_start = splits[0].layer_start;
        new_local_end = splits[0].layer_end;
        return true;
    }

    template <typename LoaderFn>
    bool apply_rebalance_assignment(
        const std::vector<PpAssignLayersHeader>& chain,
        PpAssignLayersHeader& out_local_assign,
        LoaderFn&& loader) {
        if (upstream_fd_ == kInvalidSocket || chain.empty()) return false;
        const PpAssignLayersHeader& mine = chain[0];
        const int num_layers = local_info_.num_hidden_layers;
        const PpHandshakeStatus st = validate_pp_assign_layers(mine, num_layers, cfg_.role);
        if (st != PpHandshakeStatus::Ok) {
            PpAssignLayersAckHeader nack{};
            nack.status = static_cast<uint32_t>(st);
            nack.layer_start = mine.layer_start;
            nack.layer_end = mine.layer_end;
            (void)send_assign_layers_ack(nack);
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const bool promote_to_tail = (mine.flags & kPpAssignFlagPromoteToTail) != 0u;
        bool forwarded = false;
        if (promote_to_tail) {
            close_downstream_on_failure();
        } else if (cfg_.role == PpRole::Worker && chain.size() > 1u) {
            std::vector<PpAssignLayersHeader> rest(chain.begin() + 1, chain.end());
            if (!send_assign_layers(rest)) {
                PpAssignLayersAckHeader nack{};
                nack.status = static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
                (void)send_assign_layers_ack(nack);
                return false;
            }
            forwarded = true;
        }

        out_local_assign = mine;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            if (promote_to_tail) {
                cfg_.role = PpRole::Tail;
            }
            cfg_.layer_start = mine.layer_start;
            cfg_.layer_end = mine.layer_end;
            local_info_.layer_start = mine.layer_start;
            local_info_.layer_end = mine.layer_end;
            local_info_.world_size = mine.world_size;
            local_info_.stage_rank = mine.stage_rank;
            if (upstream_peer_.known) {
                upstream_peer_.layer_end = mine.layer_start - 1;
                if (upstream_peer_.stage_rank == 0u) upstream_peer_.layer_start = 0;
            }
            if (!promote_to_tail) {
                size_t assign_idx = 1u;
                for (auto& dc : downstream_chain_) {
                    if (dc.failed_over) continue;
                    if (assign_idx < chain.size()) {
                        dc.stage_rank = chain[assign_idx].stage_rank;
                        dc.layer_start = chain[assign_idx].layer_start;
                        dc.layer_end = chain[assign_idx].layer_end;
                        dc.connected = true;
                        dc.failed_over = false;
                        if (assign_idx == 1u) {
                            downstream_peer_.stage_rank = dc.stage_rank;
                            downstream_peer_.layer_start = dc.layer_start;
                            downstream_peer_.layer_end = dc.layer_end;
                        }
                        ++assign_idx;
                    } else {
                        dc.connected = false;
                        dc.failed_over = true;
                        dc.layer_start = 0;
                        dc.layer_end = -1;
                    }
                }
            }
        }

        uint64_t mem_used = 0, mem_total = cfg_.total_mem_bytes;
        const bool local_ok = loader(mine.layer_start, mine.layer_end, promote_to_tail, mem_used, mem_total);

        bool down_ok = true;
        std::vector<PpAssignLayersAckHeader> down_acks;
        if (forwarded) {
            down_ok = recv_assign_layers_ack_chain(down_acks) && !down_acks.empty() &&
                      down_acks[0].status == static_cast<uint32_t>(PpHandshakeStatus::Ok);
        }
        bool up_supports_ack_chain = false;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            up_supports_ack_chain = (upstream_peer_.flags & kPpHandshakeFlagAckChain) != 0u;
            if (local_ok && mem_total > 0u) {
                local_gpu_mem_used_bytes_ = mem_used;
                local_gpu_mem_total_bytes_ = mem_total;
            }
            if (forwarded && down_ok) {
                apply_downstream_mem_acks_locked(down_acks);
            }
        }

        PpAssignLayersAckHeader ack{};
        ack.status = (local_ok && down_ok)
            ? static_cast<uint32_t>(PpHandshakeStatus::Ok)
            : static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
        ack.layer_start = mine.layer_start;
        ack.layer_end = mine.layer_end;
        ack.gpu_mem_used_bytes = mem_used;
        ack.gpu_mem_total_bytes = mem_total;
        std::vector<PpAssignLayersAckHeader> ack_chain;
        ack_chain.reserve(1u + (up_supports_ack_chain ? down_acks.size() : 0u));
        ack_chain.push_back(ack);
        if (up_supports_ack_chain && forwarded && down_ok) {
            ack_chain.insert(ack_chain.end(), down_acks.begin(), down_acks.end());
        }
        if (!send_assign_layers_ack_chain(ack_chain)) return false;
        if (local_ok && down_ok) {
            errors_baseline_.store(telemetry_.errors.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return local_ok && down_ok;
    }

    void mark_failed_over() {
        bool was_failed = false;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            const int32_t total_layers = infer_total_layers_locked();
            if (cfg_.role == PpRole::Head) {
                if (total_layers > 0) {
                    cfg_.layer_start = 0;
                    cfg_.layer_end = total_layers - 1;
                    local_info_.layer_start = 0;
                    local_info_.layer_end = total_layers - 1;
                    if (local_info_.num_hidden_layers <= 0) {
                        local_info_.num_hidden_layers = total_layers;
                    }
                }
                local_info_.world_size = 1u;
            }
            downstream_peer_.connected = false;
            downstream_peer_.failed_over = true;
            downstream_peer_.layer_start = 0;
            downstream_peer_.layer_end = -1;
            for (auto& dc : downstream_chain_) {
                dc.connected = false;
                dc.failed_over = true;
                dc.layer_start = 0;
                dc.layer_end = -1;
            }
            was_failed = failed_over_.exchange(true, std::memory_order_acq_rel);
        }
        if (!was_failed) {
            telemetry_.fallbacks.fetch_add(1u, std::memory_order_relaxed);
        }
        if (downstream_fd_ != kInvalidSocket) {
            ink::win32::close_socket(downstream_fd_);
            downstream_fd_ = kInvalidSocket;
        }
    }

    bool local_fallback_enabled() const noexcept {
        return cfg_.local_fallback;
    }

    bool try_local_fallback_after_replay_failure(int total_layers, int& out_layer_start, int& out_layer_end) {
        if (cfg_.role != PpRole::Head || !cfg_.local_fallback || total_layers <= 0) {
            return false;
        }
        mark_failed_over();
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            cfg_.layer_start = 0;
            cfg_.layer_end = total_layers - 1;
            local_info_.layer_start = 0;
            local_info_.layer_end = total_layers - 1;
            if (local_info_.num_hidden_layers <= 0) {
                local_info_.num_hidden_layers = total_layers;
            }
            local_info_.world_size = 1u;
        }
        out_layer_start = 0;
        out_layer_end = total_layers - 1;
        return true;
    }

    void set_local_gpu_mem(uint64_t used_bytes, uint64_t total_bytes) {
        std::lock_guard<std::mutex> lk(peer_mu_);
        local_gpu_mem_used_bytes_ = used_bytes;
        local_gpu_mem_total_bytes_ = total_bytes;
    }

    PpTelemetrySnapshot snapshot_telemetry() const {
        PpTelemetrySnapshot snap;
        PpHandshakeInfo local_hs{};
        PeerStageInfo up_peer{};
        PeerStageInfo down_peer{};
        std::vector<PeerStageInfo> down_chain;
        uint64_t local_mem_used = 0u;
        uint64_t local_mem_total = 0u;
        PpRole cfg_role = PpRole::Disabled;
        int32_t cfg_layer_start = 0;
        int32_t cfg_layer_end = -1;
        bool failed_over = false;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_hs = local_info_;
            up_peer = upstream_peer_;
            down_peer = downstream_peer_;
            down_chain = downstream_chain_;
            local_mem_used = local_gpu_mem_used_bytes_;
            local_mem_total = local_gpu_mem_total_bytes_;
            cfg_role = cfg_.role;
            cfg_layer_start = cfg_.layer_start;
            cfg_layer_end = cfg_.layer_end;
            failed_over = failed_over_.load(std::memory_order_acquire);
        }

        const uint64_t sent_acts = telemetry_.activations_sent.load(std::memory_order_relaxed);
        const uint64_t recv_acts = telemetry_.activations_recv.load(std::memory_order_relaxed);
        const uint64_t handoffs = telemetry_.handoffs.load(std::memory_order_relaxed);
        const uint64_t bytes_tx = telemetry_.bytes_sent.load(std::memory_order_relaxed);
        const uint64_t bytes_rx = telemetry_.bytes_recv.load(std::memory_order_relaxed);
        const uint64_t errors = telemetry_.errors.load(std::memory_order_relaxed);
        const bool has_active_errors = (errors > errors_baseline_.load(std::memory_order_relaxed));
        const uint64_t fallbacks = telemetry_.fallbacks.load(std::memory_order_relaxed);
        const double rtt_ema = (telemetry_.rtt_samples.load(std::memory_order_relaxed) > 0u)
            ? telemetry_.rtt_ms_ema()
            : telemetry_.handoff_ms_ema();

        auto calc_layer_count = [](int32_t s, int32_t e) -> int32_t {
            return (e >= s && s >= 0) ? (e - s + 1) : 0;
        };
        auto role_label = [](PpRole r) -> std::string {
            switch (r) {
                case PpRole::Head: return "head";
                case PpRole::Worker: return "middle";
                case PpRole::Tail: return "tail";
                default: return "head";
            }
        };

        if (up_peer.known) {
            PpStageTelemetryNode un;
            un.rank = up_peer.stage_rank;
            un.role = (up_peer.layer_start == 0) ? "head" : "middle";
            un.endpoint = up_peer.endpoint.empty() ? "upstream" : up_peer.endpoint;
            un.backend = pp_backend_name(up_peer.backend);
            un.layer_start = up_peer.layer_start;
            un.layer_end = up_peer.layer_end;
            un.layer_count = calc_layer_count(up_peer.layer_start, up_peer.layer_end);
            un.tp_size = up_peer.tp_size > 0u ? up_peer.tp_size : 1u;
            un.status = up_peer.connected ? (has_active_errors ? "DEGRADED" : "READY") : "DEGRADED";
            un.gpu_mem_used_bytes = up_peer.gpu_mem_used_bytes;
            un.gpu_mem_total_bytes = up_peer.gpu_mem_total_bytes;
            un.handoffs = recv_acts;
            un.bytes_tx = bytes_rx;
            un.bytes_rx = bytes_tx;
            un.rtt_ema_ms = rtt_ema;
            un.fallbacks = 0u;
            snap.nodes.push_back(std::move(un));
        }

        PpStageTelemetryNode local_node;
        int32_t loc_start = (local_hs.layer_end >= local_hs.layer_start) ? local_hs.layer_start : cfg_layer_start;
        int32_t loc_end = (local_hs.layer_end >= local_hs.layer_start) ? local_hs.layer_end : cfg_layer_end;
        if (failed_over && cfg_role == PpRole::Head && local_hs.num_hidden_layers > 0) {
            loc_start = 0;
            loc_end = local_hs.num_hidden_layers - 1;
        }
        local_node.rank = local_hs.stage_rank;
        local_node.role = role_label(cfg_role);
        local_node.endpoint = "local";
        PpBackendId loc_be = pp_backend_from_flags(local_hs.flags);
        if (loc_be == PpBackendId::Unknown) loc_be = pp_detect_local_backend();
        local_node.backend = pp_backend_name(loc_be);
        local_node.layer_start = loc_start;
        local_node.layer_end = loc_end;
        local_node.layer_count = calc_layer_count(loc_start, loc_end);
        local_node.tp_size = (cfg_.tp_size > 1u) ? cfg_.tp_size : pp_handshake_tp_size(local_hs.flags);
        local_node.status = "READY";
        if (local_mem_total > 0u) {
            local_node.gpu_mem_used_bytes = local_mem_used;
            local_node.gpu_mem_total_bytes = local_mem_total;
        } else {
            uint64_t hs_total = pp_handshake_total_mem_bytes(local_hs.flags);
            if (hs_total == 0u) hs_total = cfg_.total_mem_bytes;
            const uint64_t hs_free = (local_hs.free_mem_bytes > 0u) ? local_hs.free_mem_bytes : cfg_.free_mem_bytes;
            compute_mem_from_capacity(hs_total, hs_free, local_node.gpu_mem_used_bytes, local_node.gpu_mem_total_bytes);
        }
        local_node.handoffs = (handoffs > 0u) ? handoffs : recv_acts;
        local_node.bytes_tx = bytes_tx;
        local_node.bytes_rx = bytes_rx;
        local_node.rtt_ema_ms = rtt_ema;
        local_node.fallbacks = 0u;
        snap.nodes.push_back(std::move(local_node));

        if (!down_chain.empty()) {
            bool assigned_direct_bytes = false;
            for (size_t idx = 0; idx < down_chain.size(); ++idx) {
                const auto& dc = down_chain[idx];
                PpStageTelemetryNode dn;
                dn.rank = dc.stage_rank;
                const bool is_last = (idx + 1 == down_chain.size());
                const bool stage_failed = failed_over || dc.failed_over;
                const bool has_more =
                    (!stage_failed && local_hs.num_hidden_layers > 0 && dc.layer_end >= 0 &&
                     dc.layer_end + 1 < local_hs.num_hidden_layers);
                const bool reaches_last_layer =
                    (!stage_failed && local_hs.num_hidden_layers > 0 &&
                     dc.layer_end == local_hs.num_hidden_layers - 1);
                dn.role = (reaches_last_layer || (is_last && !has_more)) ? "tail" : "middle";
                dn.endpoint = !dc.endpoint.empty()
                    ? dc.endpoint
                    : (idx == 0 ? (cfg_.next_host + ":" + std::to_string(cfg_.next_port)) : "downstream");
                dn.backend = pp_backend_name(dc.backend);
                dn.layer_start = stage_failed ? 0 : dc.layer_start;
                dn.layer_end = stage_failed ? -1 : dc.layer_end;
                dn.layer_count = stage_failed ? 0 : calc_layer_count(dc.layer_start, dc.layer_end);
                dn.tp_size = dc.tp_size > 0u ? dc.tp_size : 1u;
                if (stage_failed) {
                    dn.status = "FAILOVER";
                } else if (!down_peer.connected || !dc.connected || has_active_errors) {
                    dn.status = "DEGRADED";
                } else {
                    dn.status = "READY";
                }
                dn.gpu_mem_used_bytes = dc.gpu_mem_used_bytes;
                dn.gpu_mem_total_bytes = dc.gpu_mem_total_bytes;
                dn.handoffs = handoffs;
                if (!stage_failed && !assigned_direct_bytes) {
                    dn.bytes_tx = bytes_rx;
                    dn.bytes_rx = bytes_tx;
                    assigned_direct_bytes = true;
                }
                dn.rtt_ema_ms = rtt_ema;
                dn.fallbacks = fallbacks;
                snap.nodes.push_back(std::move(dn));
            }
            const auto& last_dc = down_chain.back();
            if (!failed_over && !last_dc.failed_over && local_hs.num_hidden_layers > 0 &&
                last_dc.layer_end >= 0 && last_dc.layer_end + 1 < local_hs.num_hidden_layers) {
                PpStageTelemetryNode tail_inferred;
                tail_inferred.rank = last_dc.stage_rank + 1u;
                tail_inferred.role = "tail";
                tail_inferred.endpoint = "downstream";
                tail_inferred.backend = "unknown";
                tail_inferred.layer_start = last_dc.layer_end + 1;
                tail_inferred.layer_end = local_hs.num_hidden_layers - 1;
                tail_inferred.layer_count = calc_layer_count(tail_inferred.layer_start, tail_inferred.layer_end);
                tail_inferred.tp_size = 1u;
                tail_inferred.status = failed_over
                    ? "FAILOVER"
                    : ((!down_peer.connected || has_active_errors) ? "DEGRADED" : "READY");
                tail_inferred.handoffs = handoffs;
                tail_inferred.rtt_ema_ms = rtt_ema;
                tail_inferred.fallbacks = fallbacks;
                snap.nodes.push_back(std::move(tail_inferred));
            }
        } else if (down_peer.known || (!cfg_.next_host.empty() && cfg_.next_port > 0)) {
            PpStageTelemetryNode dn;
            const bool stage_failed = failed_over || down_peer.failed_over;
            dn.rank = down_peer.known ? down_peer.stage_rank : (local_hs.stage_rank + 1u);
            const int32_t d_start = down_peer.known ? down_peer.layer_start : (loc_end >= 0 ? loc_end + 1 : 0);
            const int32_t d_end = down_peer.known ? down_peer.layer_end : (local_hs.num_hidden_layers > 0 ? local_hs.num_hidden_layers - 1 : -1);
            const bool has_remaining_after_down =
                (!stage_failed && local_hs.num_hidden_layers > 0 && d_end >= 0 && d_end + 1 < local_hs.num_hidden_layers);
            const bool is_tail = !has_remaining_after_down &&
                                 ((local_hs.num_hidden_layers > 0 && d_end >= local_hs.num_hidden_layers - 1) ||
                                  (cfg_role == PpRole::Worker) ||
                                  (local_hs.world_size <= 2u));
            dn.role = is_tail ? "tail" : "middle";
            dn.endpoint = !down_peer.endpoint.empty()
                ? down_peer.endpoint
                : (cfg_.next_host + ":" + std::to_string(cfg_.next_port));
            dn.backend = pp_backend_name(down_peer.backend);
            dn.layer_start = stage_failed ? 0 : d_start;
            dn.layer_end = stage_failed ? -1 : d_end;
            dn.layer_count = stage_failed ? 0 : calc_layer_count(d_start, d_end);
            dn.tp_size = down_peer.known && down_peer.tp_size > 0u ? down_peer.tp_size : 1u;
            if (stage_failed) {
                dn.status = "FAILOVER";
            } else if (!down_peer.connected || has_active_errors) {
                dn.status = "DEGRADED";
            } else {
                dn.status = "READY";
            }
            dn.gpu_mem_used_bytes = down_peer.gpu_mem_used_bytes;
            dn.gpu_mem_total_bytes = down_peer.gpu_mem_total_bytes;
            dn.handoffs = handoffs;
            dn.bytes_tx = bytes_rx;
            dn.bytes_rx = bytes_tx;
            dn.rtt_ema_ms = rtt_ema;
            dn.fallbacks = fallbacks;
            snap.nodes.push_back(std::move(dn));

            if (!stage_failed && down_peer.known && local_hs.num_hidden_layers > 0 &&
                down_peer.layer_end >= 0 && down_peer.layer_end + 1 < local_hs.num_hidden_layers) {
                PpStageTelemetryNode tail_inferred;
                tail_inferred.rank = down_peer.stage_rank + 1u;
                tail_inferred.role = "tail";
                tail_inferred.endpoint = "downstream";
                tail_inferred.backend = "unknown";
                tail_inferred.layer_start = down_peer.layer_end + 1;
                tail_inferred.layer_end = local_hs.num_hidden_layers - 1;
                tail_inferred.layer_count = calc_layer_count(tail_inferred.layer_start, tail_inferred.layer_end);
                tail_inferred.tp_size = 1u;
                tail_inferred.status = failed_over
                    ? "FAILOVER"
                    : ((!down_peer.connected || has_active_errors) ? "DEGRADED" : "READY");
                tail_inferred.handoffs = handoffs;
                tail_inferred.rtt_ema_ms = rtt_ema;
                tail_inferred.fallbacks = fallbacks;
                snap.nodes.push_back(std::move(tail_inferred));
            }
        }

        if (!snap.nodes.empty()) {
            if (snap.nodes[0].role == "head") {
                for (size_t i = 0; i < snap.nodes.size(); ++i) {
                    snap.nodes[i].rank = static_cast<uint32_t>(i);
                }
            } else {
                for (size_t i = 1; i < snap.nodes.size(); ++i) {
                    snap.nodes[i].rank = snap.nodes[i - 1].rank + 1u;
                }
            }
        }

        snap.totals.split_mode = "dense";
        snap.totals.stage_count = static_cast<uint32_t>(snap.nodes.size());
        uint32_t sum_layers = 0u;
        for (const auto& n : snap.nodes) {
            if (n.status == "READY") {
                ++snap.totals.ready_stages;
                snap.totals.cluster_gpu_mem_used_bytes += n.gpu_mem_used_bytes;
                snap.totals.cluster_gpu_mem_total_bytes += n.gpu_mem_total_bytes;
            } else if (n.status == "FAILOVER") {
                ++snap.totals.fallback_stages;
            }
            if (n.layer_count > 0) sum_layers += static_cast<uint32_t>(n.layer_count);
        }
        snap.totals.total_layers = (local_hs.num_hidden_layers > 0 &&
                                    static_cast<uint32_t>(local_hs.num_hidden_layers) > sum_layers)
            ? static_cast<uint32_t>(local_hs.num_hidden_layers)
            : sum_layers;
        snap.totals.total_handoffs = (handoffs > 0u) ? handoffs : recv_acts;
        snap.totals.activations_sent = sent_acts;
        snap.totals.activations_recv = recv_acts;
        snap.totals.total_bytes_tx = bytes_tx;
        snap.totals.total_bytes_rx = bytes_rx;
        snap.totals.total_fallbacks = fallbacks;
        snap.totals.stage_rtt_ema_ms = rtt_ema;
        snap.totals.wire_quant_mode = pp_wire_quant_mode_name(negotiated_wire_quant_mode());
        snap.totals.wire_bytes_raw = telemetry_.wire_bytes_raw.load(std::memory_order_relaxed);
        snap.totals.wire_bytes_sent = telemetry_.wire_bytes_sent.load(std::memory_order_relaxed);
        snap.totals.hedge_sends = telemetry_.hedge_sends.load(std::memory_order_relaxed);
        snap.totals.hedge_wins = telemetry_.hedge_wins.load(std::memory_order_relaxed);
        snap.totals.hedge_dedup_drops = telemetry_.hedge_dedup_drops.load(std::memory_order_relaxed);
        snap.totals.primary_rtt_ema_ms = telemetry_.primary_rtt_ms_ema();
        snap.totals.hedge_rtt_ema_ms = telemetry_.hedge_rtt_ms_ema();
        snap.totals.udp_fec_frames_sent = telemetry_.udp_fec_frames_sent.load(std::memory_order_relaxed);
        snap.totals.udp_fec_frames_recv = telemetry_.udp_fec_frames_recv.load(std::memory_order_relaxed);
        snap.totals.udp_fec_recoveries = telemetry_.udp_fec_recoveries.load(std::memory_order_relaxed);
        snap.totals.udp_fec_tcp_fallbacks = telemetry_.udp_fec_tcp_fallbacks.load(std::memory_order_relaxed);
        return snap;
    }

    void close_all() {
        auto shutdown_and_close = [this](socket_t& fd) {
            if (fd != kInvalidSocket) {
                socket_t s = fd;
                fd = kInvalidSocket;
                ws_unregister(s);
#ifdef _WIN32
                ::shutdown(s, SD_BOTH);
#else
                ::shutdown(s, SHUT_RDWR);
#endif
                ink::win32::close_socket(s);
            }
        };
        shutdown_and_close(downstream_fd_);
        shutdown_and_close(upstream_fd_);
        shutdown_and_close(listen_fd_);
        for (auto& hfd : hedge_downstream_fds_) shutdown_and_close(hfd);
        hedge_downstream_fds_.clear();
        for (auto& hfd : hedge_upstream_fds_) shutdown_and_close(hfd);
        hedge_upstream_fds_.clear();
        if (udp_rx_fd_ != kInvalidSocket) {
            ink::win32::close_socket(udp_rx_fd_);
            udp_rx_fd_ = kInvalidSocket;
        }
        if (udp_tx_fd_ != kInvalidSocket) {
            ink::win32::close_socket(udp_tx_fd_);
            udp_tx_fd_ = kInvalidSocket;
        }
        udp_rx_port_ = 0;
        udp_fec_peer_ready_ = false;
    }

    int bind_listener() {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        if (listen_fd_ != kInvalidSocket) {
            ink::win32::close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
        }
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ == kInvalidSocket) {
            throw std::runtime_error("PpComm: socket() failed");
        }
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(cfg_.listen_port));
        if (cfg_.listen_host.empty() || cfg_.listen_host == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, cfg_.listen_host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("PpComm: invalid listen_host: " + cfg_.listen_host);
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("PpComm: bind() failed on port " + std::to_string(cfg_.listen_port));
        }
        if (::listen(listen_fd_, 8) != 0) {
            throw std::runtime_error("PpComm: listen() failed");
        }
        socklen_t len = sizeof(addr);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            throw std::runtime_error("PpComm: getsockname() failed");
        }
        const int bound_tcp_port = (int)ntohs(addr.sin_port);
        if (cfg_.udp_fec_enabled) {
            const int desired_udp_port = (cfg_.listen_port > 0 && cfg_.udp_port_offset != 0)
                ? (bound_tcp_port + cfg_.udp_port_offset)
                : 0;
            (void)bind_udp_receiver(desired_udp_port);
        }
        return bound_tcp_port;
    }

    void accept_upstream(const PpHandshakeInfo& local_hs) {
        if (listen_fd_ == kInvalidSocket) {
            (void)bind_listener();
        }
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_info_ = local_hs;
            local_info_.magic = kPpMagic;
            local_info_.protocol_version = kPpProtocolVersion;
            if ((local_info_.flags & 0xFu) == 0u) {
                local_info_.flags |= static_cast<uint32_t>(pp_detect_local_backend());
            }
            local_info_.flags |= kPpHandshakeFlagAckChain;
        }
        std::string err;
        if (!accept_upstream_impl(effective_boot_timeout_ms(), err)) {
            throw std::runtime_error(err.empty() ? "PpComm: accept_upstream failed" : err);
        }
    }

    bool accept_upstream_reconnection(int wait_timeout_ms = -1) {
        close_upstream();
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            upstream_peer_.connected = false;
        }
        if (listen_fd_ == kInvalidSocket) {
            return false;
        }
        std::string err;
        return accept_upstream_impl(wait_timeout_ms, err);
    }

    void connect_downstream(const PpHandshakeInfo& local_hs) {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_info_ = local_hs;
            local_info_.magic = kPpMagic;
            local_info_.protocol_version = kPpProtocolVersion;
            if ((local_info_.flags & 0xFu) == 0u) {
                local_info_.flags |= static_cast<uint32_t>(pp_detect_local_backend());
            }
            local_info_.flags |= kPpHandshakeFlagAckChain;
        }

        const int boot_tmo = effective_boot_timeout_ms();
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(boot_tmo);
        socket_t fd = kInvalidSocket;
        while (true) {
            fd = try_connect_once(cfg_.next_host, cfg_.next_port);
            if (fd != kInvalidSocket) break;
            if (remaining_ms(deadline) <= 0) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                throw std::runtime_error("PpComm: failed to connect to downstream " +
                                         cfg_.next_host + ":" + std::to_string(cfg_.next_port));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        set_socket_opts(fd);
        if (cfg_.ws_enabled && !ws_client_upgrade(fd, cfg_.next_host, cfg_.next_port, boot_tmo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            ink::win32::close_socket(fd);
            throw std::runtime_error("PpComm: WebSocket client handshake failed");
        }
        downstream_fd_ = fd;
        shutdown_sent_ = false;

        uint32_t local_cap = static_cast<uint32_t>(cfg_.wire_quant_mode) & kPpFrameCapWireQuantMask;
        if (cfg_.udp_fec_enabled) local_cap |= kPpFrameCapUdpFec;
        if (!send_frame_with_reserved(downstream_fd_, PpMsgType::PP_MSG_HANDSHAKE, &local_info_, sizeof(local_info_), boot_tmo, local_cap)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: failed sending downstream handshake");
        }

        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), boot_tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HANDSHAKE_ACK ||
            fh.payload_bytes < sizeof(PpHandshakeAck) ||
            ((fh.payload_bytes - sizeof(PpHandshakeAck)) % sizeof(PpStageCapacityInfo)) != 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: invalid downstream handshake ack");
        }
        PpHandshakeAck ack{};
        if (!recv_exact_timeout(downstream_fd_, &ack, sizeof(ack), boot_tmo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: failed reading downstream handshake ack");
        }
        const size_t extra_count = (fh.payload_bytes - sizeof(PpHandshakeAck)) / sizeof(PpStageCapacityInfo);
        std::vector<PpStageCapacityInfo> extra_caps(extra_count);
        if (extra_count > 0 &&
            !recv_exact_timeout(downstream_fd_, extra_caps.data(),
                                extra_count * sizeof(PpStageCapacityInfo), boot_tmo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: failed reading downstream capacity chain");
        }
        if (ack.status != (uint32_t)PpHandshakeStatus::Ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error(std::string("PpComm: downstream handshake rejected: ") +
                                     pp_handshake_status_str(static_cast<PpHandshakeStatus>(ack.status)));
        }
        const bool any_standby =
            pp_handshake_is_standby(local_info_.flags) || pp_handshake_is_standby(ack.reserved);
        if (!any_standby && ack.peer_layer_start != local_info_.layer_end + 1) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            throw std::runtime_error("PpComm: downstream layer range not adjacent");
        }
        peer_downstream_free_mem_ = ack.peer_free_mem_bytes;
        peer_downstream_bw_gbps_ = ack.peer_bw_gbps;
        downstream_wire_quant_.store(
            pp_negotiate_wire_quant(cfg_.wire_quant_mode, pp_wire_quant_from_u32(fh.reserved)),
            std::memory_order_release);
        if (cfg_.udp_fec_enabled && (fh.reserved & kPpFrameCapUdpFec) != 0u) {
            const int peer_udp_port = static_cast<int>((fh.reserved >> kPpFrameCapUdpPortShift) & kPpFrameCapUdpPortMask);
            if (peer_udp_port > 0) {
                (void)init_udp_sender(cfg_.next_host, peer_udp_port);
            }
        }
        last_downstream_cap_ = local_cap;
        connect_hedge_peers_best_effort(local_cap, std::min(cfg_.timeout_ms, 250));
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            downstream_peer_.known = true;
            downstream_peer_.connected = true;
            downstream_peer_.stage_rank = ack.peer_stage_rank;
            downstream_peer_.layer_start = ack.peer_layer_start;
            downstream_peer_.layer_end = ack.peer_layer_end;
            downstream_peer_.backend = pp_backend_from_flags(ack.reserved);
            downstream_peer_.tp_size = pp_handshake_tp_size(ack.reserved);
            downstream_peer_.flags = ack.reserved;
            downstream_peer_.free_mem_bytes = ack.peer_free_mem_bytes;
            compute_mem_from_capacity(
                pp_handshake_total_mem_bytes(ack.reserved),
                ack.peer_free_mem_bytes,
                downstream_peer_.gpu_mem_used_bytes,
                downstream_peer_.gpu_mem_total_bytes);
            downstream_peer_.bw_gbps = ack.peer_bw_gbps;
            downstream_peer_.dial_host = cfg_.next_host;
            downstream_peer_.dial_port = cfg_.next_port;
            downstream_peer_.endpoint = cfg_.next_host + ":" + std::to_string(cfg_.next_port);

            downstream_chain_.clear();
            downstream_chain_.push_back(downstream_peer_);
            for (const auto& ci : extra_caps) {
                PeerStageInfo pi{};
                pi.known = true;
                pi.connected = true;
                pi.stage_rank = ci.stage_rank;
                pi.layer_start = ci.layer_start;
                pi.layer_end = ci.layer_end;
                pi.backend = pp_backend_from_flags(ci.flags);
                pi.tp_size = pp_handshake_tp_size(ci.flags);
                pi.flags = ci.flags;
                pi.free_mem_bytes = ci.free_mem_bytes;
                compute_mem_from_capacity(
                    pp_handshake_total_mem_bytes(ci.flags),
                    ci.free_mem_bytes,
                    pi.gpu_mem_used_bytes,
                    pi.gpu_mem_total_bytes);
                pi.bw_gbps = ci.bw_gbps;
                const size_t host_len = ::strnlen(ci.listen_host, sizeof(ci.listen_host));
                if (host_len > 0u && ci.listen_port > 0u) {
                    pi.dial_host.assign(ci.listen_host, host_len);
                    pi.dial_port = static_cast<int>(ci.listen_port);
                    pi.endpoint = pi.dial_host + ":" + std::to_string(pi.dial_port);
                } else {
                    pi.endpoint = "downstream";
                }
                downstream_chain_.push_back(std::move(pi));
            }
            for (size_t i = 0; i < downstream_chain_.size(); ++i) {
                downstream_chain_[i].stage_rank = static_cast<uint32_t>(local_info_.stage_rank + 1u + i);
            }
            if (!downstream_chain_.empty()) {
                downstream_peer_.stage_rank = downstream_chain_[0].stage_rank;
            }
            if (cfg_.role == PpRole::Head) {
                local_info_.world_size = static_cast<uint16_t>(1u + downstream_chain_.size());
            }
        }
    }

    bool has_standby_stage() const {
        std::lock_guard<std::mutex> lk(peer_mu_);
        if (pp_handshake_is_standby(local_info_.flags)) return true;
        if (upstream_peer_.known && pp_handshake_is_standby(upstream_peer_.flags)) return true;
        for (const auto& dc : downstream_chain_) {
            if (pp_handshake_is_standby(dc.flags)) return true;
        }
        return false;
    }

    bool send_assign_layers(const std::vector<PpAssignLayersHeader>& chain) {
        if (downstream_fd_ == kInvalidSocket || chain.empty()) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t bytes = static_cast<uint32_t>(chain.size() * sizeof(PpAssignLayersHeader));
        bool ok = send_frame(downstream_fd_, PpMsgType::PP_MSG_ASSIGN_LAYERS, chain.data(), bytes, cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_assign_layers_ack_chain(std::vector<PpAssignLayersAckHeader>& out_acks, int timeout_ms_override = -1) {
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const int tmo = (timeout_ms_override > 0) ? timeout_ms_override : effective_boot_timeout_ms();
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_ASSIGN_LAYERS_ACK ||
            fh.payload_bytes < sizeof(PpAssignLayersAckHeader) ||
            fh.payload_bytes > kPpMaxPayloadBytes ||
            (fh.payload_bytes % sizeof(PpAssignLayersAckHeader)) != 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t count = fh.payload_bytes / sizeof(PpAssignLayersAckHeader);
        out_acks.resize(count);
        if (!recv_exact_timeout(downstream_fd_, out_acks.data(), fh.payload_bytes, tmo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    bool recv_assign_layers_ack(PpAssignLayersAckHeader& out_ack, int timeout_ms_override = -1) {
        std::vector<PpAssignLayersAckHeader> acks;
        if (!recv_assign_layers_ack_chain(acks, timeout_ms_override) || acks.empty()) {
            return false;
        }
        out_ack = acks[0];
        return true;
    }

    bool send_assign_layers_ack_chain(const std::vector<PpAssignLayersAckHeader>& acks) {
        if (upstream_fd_ == kInvalidSocket || acks.empty()) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t bytes = static_cast<uint32_t>(acks.size() * sizeof(PpAssignLayersAckHeader));
        bool ok = send_frame(upstream_fd_, PpMsgType::PP_MSG_ASSIGN_LAYERS_ACK, acks.data(), bytes, cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool send_assign_layers_ack(const PpAssignLayersAckHeader& ack) {
        if (upstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        bool ok = send_frame(upstream_fd_, PpMsgType::PP_MSG_ASSIGN_LAYERS_ACK, &ack, sizeof(ack), cfg_.timeout_ms);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    template <typename LoaderFn>
    bool negotiate_auto_layer_assignment(
        uint64_t bytes_per_layer,
        PpAssignLayersHeader& out_local_assign,
        LoaderFn&& loader) {
        if (cfg_.role != PpRole::Head || downstream_fd_ == kInvalidSocket) return false;
        std::vector<PpNodeCapacity> nodes;
        int num_layers = 0;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            num_layers = local_info_.num_hidden_layers;
            PpNodeCapacity head_cap{};
            head_cap.free_mem_bytes = local_info_.free_mem_bytes;
            head_cap.bw_gbps = static_cast<double>(local_info_.bw_gbps);
            head_cap.tp_size = pp_handshake_tp_size(local_info_.flags);
            if (!pp_handshake_is_standby(local_info_.flags)) {
                head_cap.pinned_start = local_info_.layer_start;
                head_cap.pinned_end = local_info_.layer_end;
            }
            nodes.push_back(head_cap);
            for (const auto& dc : downstream_chain_) {
                PpNodeCapacity c{};
                c.free_mem_bytes = dc.free_mem_bytes;
                c.bw_gbps = static_cast<double>(dc.bw_gbps);
                c.tp_size = dc.tp_size;
                if (!pp_handshake_is_standby(dc.flags)) {
                    c.pinned_start = dc.layer_start;
                    c.pinned_end = dc.layer_end;
                }
                nodes.push_back(c);
            }
        }
        if (nodes.size() < 2u || num_layers <= 0) return false;

        const auto splits = compute_proportional_layer_splits(num_layers, bytes_per_layer, nodes);
        const uint16_t world_size = static_cast<uint16_t>(splits.size());

        out_local_assign.layer_start = splits[0].layer_start;
        out_local_assign.layer_end = splits[0].layer_end;
        out_local_assign.world_size = world_size;
        out_local_assign.stage_rank = 0u;
        out_local_assign.flags = 0u;
        if (validate_pp_assign_layers(out_local_assign, num_layers, PpRole::Head) != PpHandshakeStatus::Ok) {
            return false;
        }

        std::vector<PpAssignLayersHeader> down_assigns;
        down_assigns.reserve(splits.size() - 1u);
        for (size_t i = 1; i < splits.size(); ++i) {
            PpAssignLayersHeader h{};
            h.layer_start = splits[i].layer_start;
            h.layer_end = splits[i].layer_end;
            h.world_size = world_size;
            h.stage_rank = static_cast<uint16_t>(i);
            h.flags = 0u;
            const PpRole r = (i + 1 == splits.size()) ? PpRole::Tail : PpRole::Worker;
            if (validate_pp_assign_layers(h, num_layers, r) != PpHandshakeStatus::Ok) {
                return false;
            }
            down_assigns.push_back(h);
        }

        if (!send_assign_layers(down_assigns)) return false;

        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            cfg_.layer_start = out_local_assign.layer_start;
            cfg_.layer_end = out_local_assign.layer_end;
            local_info_.layer_start = out_local_assign.layer_start;
            local_info_.layer_end = out_local_assign.layer_end;
            local_info_.world_size = world_size;
            local_info_.stage_rank = 0u;
            local_info_.flags &= ~kPpHandshakeFlagStandby;
            for (size_t i = 0; i < downstream_chain_.size() && i < down_assigns.size(); ++i) {
                downstream_chain_[i].stage_rank = down_assigns[i].stage_rank;
                downstream_chain_[i].layer_start = down_assigns[i].layer_start;
                downstream_chain_[i].layer_end = down_assigns[i].layer_end;
                downstream_chain_[i].flags &= ~kPpHandshakeFlagStandby;
            }
            if (!downstream_chain_.empty()) {
                downstream_peer_.stage_rank = downstream_chain_[0].stage_rank;
                downstream_peer_.layer_start = downstream_chain_[0].layer_start;
                downstream_peer_.layer_end = downstream_chain_[0].layer_end;
                downstream_peer_.flags = downstream_chain_[0].flags;
            }
        }

        uint64_t mem_used = 0, mem_total = cfg_.total_mem_bytes;
        const bool local_ok = loader(out_local_assign.layer_start, out_local_assign.layer_end, mem_used, mem_total);
        std::vector<PpAssignLayersAckHeader> acks;
        const bool ack_ok = recv_assign_layers_ack_chain(acks) && !acks.empty();
        const bool status_ok = ack_ok && acks[0].status == static_cast<uint32_t>(PpHandshakeStatus::Ok);
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            if (local_ok && mem_total > 0u) {
                local_gpu_mem_used_bytes_ = mem_used;
                local_gpu_mem_total_bytes_ = mem_total;
            }
            if (status_ok) {
                apply_downstream_mem_acks_locked(acks);
            }
        }
        return local_ok && status_ok;
    }

    template <typename LoaderFn>
    bool wait_and_apply_layer_assignment(PpAssignLayersHeader& out_local_assign, LoaderFn&& loader) {
        if (upstream_fd_ == kInvalidSocket) return false;
        const int wait_tmo = effective_boot_timeout_ms();
        PpFrameHeader fh{};
        if (!recv_exact_timeout(upstream_fd_, &fh, sizeof(fh), wait_tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_ASSIGN_LAYERS ||
            fh.payload_bytes < sizeof(PpAssignLayersHeader) ||
            (fh.payload_bytes % sizeof(PpAssignLayersHeader)) != 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t count = fh.payload_bytes / sizeof(PpAssignLayersHeader);
        std::vector<PpAssignLayersHeader> chain(count);
        if (!recv_exact_timeout(upstream_fd_, chain.data(), fh.payload_bytes, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        const PpAssignLayersHeader& mine = chain[0];
        const int num_layers = local_info_.num_hidden_layers;
        const PpHandshakeStatus st = validate_pp_assign_layers(mine, num_layers, cfg_.role);
        if (st != PpHandshakeStatus::Ok) {
            PpAssignLayersAckHeader nack{};
            nack.status = static_cast<uint32_t>(st);
            nack.layer_start = mine.layer_start;
            nack.layer_end = mine.layer_end;
            (void)send_assign_layers_ack(nack);
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        bool forwarded = false;
        if (cfg_.role == PpRole::Worker && chain.size() > 1u) {
            std::vector<PpAssignLayersHeader> rest(chain.begin() + 1, chain.end());
            if (!send_assign_layers(rest)) {
                PpAssignLayersAckHeader nack{};
                nack.status = static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
                (void)send_assign_layers_ack(nack);
                return false;
            }
            forwarded = true;
        }

        out_local_assign = mine;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            cfg_.layer_start = mine.layer_start;
            cfg_.layer_end = mine.layer_end;
            local_info_.layer_start = mine.layer_start;
            local_info_.layer_end = mine.layer_end;
            local_info_.world_size = mine.world_size;
            local_info_.stage_rank = mine.stage_rank;
            local_info_.flags &= ~kPpHandshakeFlagStandby;
            if (upstream_peer_.known && pp_handshake_is_standby(upstream_peer_.flags)) {
                upstream_peer_.layer_end = mine.layer_start - 1;
                if (upstream_peer_.stage_rank == 0u) upstream_peer_.layer_start = 0;
                upstream_peer_.flags &= ~kPpHandshakeFlagStandby;
            }
            for (size_t i = 0; i < downstream_chain_.size() && (i + 1u) < chain.size(); ++i) {
                downstream_chain_[i].stage_rank = chain[i + 1u].stage_rank;
                downstream_chain_[i].layer_start = chain[i + 1u].layer_start;
                downstream_chain_[i].layer_end = chain[i + 1u].layer_end;
                downstream_chain_[i].flags &= ~kPpHandshakeFlagStandby;
            }
            if (!downstream_chain_.empty() && chain.size() > 1u) {
                downstream_peer_.stage_rank = chain[1].stage_rank;
                downstream_peer_.layer_start = chain[1].layer_start;
                downstream_peer_.layer_end = chain[1].layer_end;
                downstream_peer_.flags &= ~kPpHandshakeFlagStandby;
            }
        }

        uint64_t mem_used = 0, mem_total = cfg_.total_mem_bytes;
        const bool local_ok = loader(mine.layer_start, mine.layer_end, mem_used, mem_total);

        bool down_ok = true;
        std::vector<PpAssignLayersAckHeader> down_acks;
        if (forwarded) {
            down_ok = recv_assign_layers_ack_chain(down_acks) && !down_acks.empty() &&
                      down_acks[0].status == static_cast<uint32_t>(PpHandshakeStatus::Ok);
        }
        bool up_supports_ack_chain = false;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            up_supports_ack_chain = (upstream_peer_.flags & kPpHandshakeFlagAckChain) != 0u;
            if (local_ok && mem_total > 0u) {
                local_gpu_mem_used_bytes_ = mem_used;
                local_gpu_mem_total_bytes_ = mem_total;
            }
            if (forwarded && down_ok) {
                apply_downstream_mem_acks_locked(down_acks);
            }
        }

        PpAssignLayersAckHeader ack{};
        ack.status = (local_ok && down_ok)
            ? static_cast<uint32_t>(PpHandshakeStatus::Ok)
            : static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
        ack.layer_start = mine.layer_start;
        ack.layer_end = mine.layer_end;
        ack.gpu_mem_used_bytes = mem_used;
        ack.gpu_mem_total_bytes = mem_total;
        std::vector<PpAssignLayersAckHeader> ack_chain;
        ack_chain.reserve(1u + (up_supports_ack_chain ? down_acks.size() : 0u));
        ack_chain.push_back(ack);
        if (up_supports_ack_chain && forwarded && down_ok) {
            ack_chain.insert(ack_chain.end(), down_acks.begin(), down_acks.end());
        }
        if (!send_assign_layers_ack_chain(ack_chain)) return false;
        return local_ok && down_ok;
    }

    bool sync_ready_barrier(int timeout_ms_override = -1) {
        const int tmo = (timeout_ms_override > 0) ? timeout_ms_override : effective_boot_timeout_ms();
        if (cfg_.role == PpRole::Head) {
            return send_heartbeat_and_wait(0u, tmo);
        }
        if (cfg_.role == PpRole::Worker) {
            if (!send_heartbeat_and_wait(0u, tmo)) return false;
        }
        if (cfg_.role == PpRole::Worker || cfg_.role == PpRole::Tail) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(tmo);
            while (true) {
                const int rem = remaining_ms(deadline);
                if (rem <= 0) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                socket_t ready_fd = kInvalidSocket;
                bool from_hedge = false, from_udp = false, from_listen = false;
                if (!poll_upstream_sources(rem, ready_fd, from_hedge, from_udp, from_listen)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (from_listen) {
                    accept_hedge_upstream_once();
                    continue;
                }
                if (ready_fd != upstream_fd_) continue;
                PpFrameHeader fh{};
                PpHeartbeatMsg hb{};
                if (!recv_exact_timeout(upstream_fd_, &fh, sizeof(fh), tmo) ||
                    fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
                    fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HEARTBEAT ||
                    fh.payload_bytes != sizeof(hb) ||
                    !recv_exact_timeout(upstream_fd_, &hb, sizeof(hb), tmo)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                return send_heartbeat_ack(hb.seq);
            }
        }
        return true;
    }

    bool send_activations(uint64_t req_seq, int32_t slot_id, int32_t pos, int32_t T,
                          uint32_t flags, const uint16_t* data,
                          const PpSamplingParams* sample_params = nullptr,
                          const std::vector<uint16_t>* tap_layer_ids = nullptr) {
        if (downstream_fd_ == kInvalidSocket || T <= 0 || !data) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool tail_sample = (flags & kPpActFlagTailSample) != 0u;
        if (tail_sample && (!sample_params || (flags & kPpActFlagWantLogits) != 0u)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool has_taps = (tap_layer_ids != nullptr && !tap_layer_ids->empty());
        if (has_taps && tap_layer_ids->size() > kPpMaxTapLayers) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t sample_bytes = tail_sample ? sizeof(PpSamplingParams) : 0ull;
        const uint64_t tap_bytes = has_taps
            ? (sizeof(PpTapRequestHeader) + static_cast<uint64_t>(tap_layer_ids->size()) * sizeof(uint16_t))
            : 0ull;
        const uint64_t num_rows = (uint64_t)T * (uint64_t)local_info_.num_streams;
        const uint64_t elems = num_rows * (uint64_t)local_info_.hidden_dim;
        const uint64_t raw_data_bytes = elems * sizeof(uint16_t);
        const PpWireQuantMode qmode = downstream_wire_quant_.load(std::memory_order_acquire);
        std::vector<uint8_t> quant_buf;
        const void* wire_ptr = data;
        uint64_t data_bytes = raw_data_bytes;
        uint32_t wire_flags = flags & ~(kPpActFlagWireQuantInt8 | kPpActFlagWireQuantFp8 | kPpActFlagWantTaps);
        if (has_taps) wire_flags |= kPpActFlagWantTaps;
        if (qmode != PpWireQuantMode::None) {
            const bool is_fp16 = (flags & kPpActFlagFp16) != 0u;
            pp_quantize_rows_u16(data, static_cast<size_t>(num_rows), local_info_.hidden_dim, is_fp16, qmode, quant_buf);
            wire_ptr = quant_buf.data();
            data_bytes = static_cast<uint64_t>(quant_buf.size());
            wire_flags |= pp_act_flags_for_wire_quant(qmode);
        }
        if (data_bytes > 0x7FFFFFFFull - sizeof(PpActivationHeader) - sample_bytes - tap_bytes) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpActivationHeader ah{};
        ah.req_seq = req_seq;
        ah.slot_id = slot_id;
        ah.pos = pos;
        ah.T = T;
        ah.flags = wire_flags;
        ah.num_streams = local_info_.num_streams;
        ah.hidden_dim = local_info_.hidden_dim;

        PpTapRequestHeader tap_hdr{};
        if (has_taps) {
            tap_hdr.num_taps = static_cast<uint16_t>(tap_layer_ids->size());
        }

        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_ACTIVATIONS;
        fh.payload_bytes = (uint32_t)(sizeof(PpActivationHeader) + sample_bytes + tap_bytes + data_bytes);

        auto t0 = std::chrono::steady_clock::now();
        const uint64_t t0_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count());
        last_act_send_ns_.store(t0_ns, std::memory_order_relaxed);

        const bool use_fast_paths = !pending_control_barrier_.exchange(false, std::memory_order_acq_rel);
        if (use_fast_paths && !cfg_.hedge_peers.empty() && hedge_downstream_fds_.empty()) {
            connect_hedge_peers_best_effort(last_downstream_cap_, std::min(cfg_.timeout_ms, 200));
        }

        if (use_fast_paths && cfg_.udp_fec_enabled && udp_fec_peer_ready_) {
            if (fh.payload_bytes <= cfg_.udp_fec_max_payload_bytes) {
                std::vector<uint8_t> udp_payload(fh.payload_bytes);
                size_t off = 0u;
                std::memcpy(udp_payload.data() + off, &ah, sizeof(ah));
                off += sizeof(ah);
                if (tail_sample) {
                    std::memcpy(udp_payload.data() + off, sample_params, sizeof(PpSamplingParams));
                    off += sizeof(PpSamplingParams);
                }
                if (has_taps) {
                    std::memcpy(udp_payload.data() + off, &tap_hdr, sizeof(tap_hdr));
                    off += sizeof(tap_hdr);
                    const size_t ids_bytes = tap_layer_ids->size() * sizeof(uint16_t);
                    std::memcpy(udp_payload.data() + off, tap_layer_ids->data(), ids_bytes);
                    off += ids_bytes;
                }
                if (data_bytes > 0u) {
                    std::memcpy(udp_payload.data() + off, wire_ptr, static_cast<size_t>(data_bytes));
                }
                if (send_udp_fec_frame(req_seq, static_cast<uint16_t>(PpMsgType::PP_MSG_ACTIVATIONS),
                                       udp_payload.data(), udp_payload.size())) {
                    telemetry_.udp_fec_frames_sent.fetch_add(1u, std::memory_order_relaxed);
                }
            } else {
                telemetry_.udp_fec_tcp_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            }
        }

        const size_t tap_ids_bytes = has_taps ? (tap_layer_ids->size() * sizeof(uint16_t)) : 0u;
        bool primary_ok = send_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                          send_exact_timeout(downstream_fd_, &ah, sizeof(ah), cfg_.timeout_ms) &&
                          (!tail_sample || send_exact_timeout(downstream_fd_, sample_params, sizeof(PpSamplingParams), cfg_.timeout_ms)) &&
                          (!has_taps || (send_exact_timeout(downstream_fd_, &tap_hdr, sizeof(tap_hdr), cfg_.timeout_ms) &&
                                         send_exact_timeout(downstream_fd_, tap_layer_ids->data(), tap_ids_bytes, cfg_.timeout_ms))) &&
                          send_exact_timeout(downstream_fd_, wire_ptr, (size_t)data_bytes, cfg_.timeout_ms);
        if (primary_ok) {
            last_primary_send_ns_.store(t0_ns, std::memory_order_relaxed);
        }

        bool any_hedge_ok = false;
        socket_t surviving_hedge = kInvalidSocket;
        if (use_fast_paths && !hedge_downstream_fds_.empty()) {
            if (cfg_.hedge_delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.hedge_delay_ms));
            }
            const int hedge_tmo = primary_ok ? std::min(cfg_.timeout_ms, 200) : cfg_.timeout_ms;
            for (socket_t hfd : hedge_downstream_fds_) {
                if (hfd == kInvalidSocket) continue;
                bool hok = send_exact_timeout(hfd, &fh, sizeof(fh), hedge_tmo) &&
                           send_exact_timeout(hfd, &ah, sizeof(ah), hedge_tmo) &&
                           (!tail_sample || send_exact_timeout(hfd, sample_params, sizeof(PpSamplingParams), hedge_tmo)) &&
                           (!has_taps || (send_exact_timeout(hfd, &tap_hdr, sizeof(tap_hdr), hedge_tmo) &&
                                          send_exact_timeout(hfd, tap_layer_ids->data(), tap_ids_bytes, hedge_tmo))) &&
                           send_exact_timeout(hfd, wire_ptr, (size_t)data_bytes, hedge_tmo);
                if (hok) {
                    any_hedge_ok = true;
                    if (surviving_hedge == kInvalidSocket) surviving_hedge = hfd;
                    telemetry_.hedge_sends.fetch_add(1u, std::memory_order_relaxed);
                    last_hedge_send_ns_.store(t0_ns, std::memory_order_relaxed);
                }
            }
        }
        if (!primary_ok && any_hedge_ok && surviving_hedge != kInvalidSocket) {
            promote_hedge_downstream(surviving_hedge);
        }
        if (!primary_ok && !any_hedge_ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        telemetry_.activations_sent.fetch_add(1u, std::memory_order_relaxed);
        telemetry_.wire_bytes_raw.fetch_add(raw_data_bytes, std::memory_order_relaxed);
        telemetry_.wire_bytes_sent.fetch_add(data_bytes, std::memory_order_relaxed);
        telemetry_.record_handoff_ms(ms);
        return true;
    }

    bool send_token_return(uint64_t req_seq, int32_t slot_id, int32_t token_id, int32_t accepted_len,
                           const int32_t* extra_tokens = nullptr, int32_t num_tokens = 1,
                           const PpTapBundle* taps = nullptr) {
        if (upstream_fd_ == kInvalidSocket || num_tokens < 1) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t extra_bytes = (num_tokens > 1 && extra_tokens) ? ((size_t)num_tokens * sizeof(int32_t)) : 0u;
        PpTokenReturnMsg tr{};
        tr.req_seq = req_seq;
        tr.slot_id = slot_id;
        tr.token_id = token_id;
        tr.accepted_len = accepted_len;
        tr.num_tokens = (extra_bytes > 0u) ? num_tokens : 1;

        std::vector<uint8_t> tap_wire;
        uint64_t tap_raw_bytes = 0ull;
        const bool has_taps = (taps != nullptr && !taps->empty());
        if (has_taps) {
            const PpWireQuantMode qmode = upstream_wire_quant_.load(std::memory_order_acquire);
            if (!encode_tap_trailer(*taps, qmode, tap_wire, tap_raw_bytes)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }
        const uint64_t total_bytes = static_cast<uint64_t>(sizeof(tr) + extra_bytes + tap_wire.size());
        if (total_bytes > kPpMaxPayloadBytes) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_TOKEN_RETURN;
        fh.payload_bytes = static_cast<uint32_t>(total_bytes);
        fh.reserved = has_taps ? kPpReturnFlagHasTaps : 0u;
        bool ok = send_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, &tr, sizeof(tr), cfg_.timeout_ms) &&
                  (extra_bytes == 0 || send_exact_timeout(upstream_fd_, extra_tokens, extra_bytes, cfg_.timeout_ms)) &&
                  (tap_wire.empty() || send_exact_timeout(upstream_fd_, tap_wire.data(), tap_wire.size(), cfg_.timeout_ms));
        if (ok && has_taps) {
            telemetry_.wire_bytes_raw.fetch_add(tap_raw_bytes, std::memory_order_relaxed);
            telemetry_.wire_bytes_sent.fetch_add(static_cast<uint64_t>(tap_wire.size()), std::memory_order_relaxed);
        }
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_token_return(PpTokenReturnMsg& out_msg, std::vector<int32_t>* out_extra_tokens = nullptr,
                           PpTapBundle* out_taps = nullptr) {
        if (out_taps) out_taps->clear();
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (fh.msg_type == (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED) {
            return capture_downstream_failed_frame(fh);
        }
        if (fh.msg_type != (uint16_t)PpMsgType::PP_MSG_TOKEN_RETURN ||
            fh.payload_bytes < sizeof(PpTokenReturnMsg)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!recv_exact_timeout(downstream_fd_, &out_msg, sizeof(out_msg), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool has_taps = (fh.reserved & kPpReturnFlagHasTaps) != 0u;
        const size_t rem_bytes = fh.payload_bytes - sizeof(PpTokenReturnMsg);
        size_t extra_bytes = 0u;
        size_t trailer_bytes = 0u;
        if (has_taps) {
            if (out_msg.num_tokens > 1) {
                extra_bytes = static_cast<size_t>(out_msg.num_tokens) * sizeof(int32_t);
            }
            if (rem_bytes < extra_bytes) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            trailer_bytes = rem_bytes - extra_bytes;
        } else {
            extra_bytes = rem_bytes;
        }
        if (extra_bytes > 0u) {
            if (extra_bytes % sizeof(int32_t) != 0u) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            std::vector<int32_t> tmp(extra_bytes / sizeof(int32_t));
            if (!recv_exact_timeout(downstream_fd_, tmp.data(), extra_bytes, cfg_.timeout_ms)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (out_extra_tokens) *out_extra_tokens = std::move(tmp);
        } else if (out_extra_tokens) {
            out_extra_tokens->clear();
        }
        if (has_taps && !recv_and_decode_tap_trailer(downstream_fd_, trailer_bytes, cfg_.timeout_ms, out_taps)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        record_roundtrip_if_armed();
        return true;
    }

    bool send_logits_return(uint64_t req_seq, int32_t slot_id, int32_t num_rows, uint32_t vocab_size,
                            const float* logits, const PpTapBundle* taps = nullptr) {
        if (upstream_fd_ == kInvalidSocket || num_rows <= 0 || vocab_size == 0 || !logits) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        std::vector<uint8_t> tap_wire;
        uint64_t tap_raw_bytes = 0ull;
        const bool has_taps = (taps != nullptr && !taps->empty());
        if (has_taps) {
            const PpWireQuantMode qmode = upstream_wire_quant_.load(std::memory_order_acquire);
            if (!encode_tap_trailer(*taps, qmode, tap_wire, tap_raw_bytes)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }
        const uint64_t bytes = (uint64_t)num_rows * (uint64_t)vocab_size * sizeof(float);
        if (bytes > 0x7FFFFFFFull - sizeof(PpLogitsReturnHeader) - static_cast<uint64_t>(tap_wire.size())) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpLogitsReturnHeader lh{};
        lh.req_seq = req_seq;
        lh.slot_id = slot_id;
        lh.num_rows = num_rows;
        lh.vocab_size = vocab_size;
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_LOGITS_RETURN;
        fh.payload_bytes = (uint32_t)(sizeof(lh) + bytes + tap_wire.size());
        fh.reserved = has_taps ? kPpReturnFlagHasTaps : 0u;
        bool ok = send_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, &lh, sizeof(lh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, logits, (size_t)bytes, cfg_.timeout_ms) &&
                  (tap_wire.empty() || send_exact_timeout(upstream_fd_, tap_wire.data(), tap_wire.size(), cfg_.timeout_ms));
        if (ok && has_taps) {
            telemetry_.wire_bytes_raw.fetch_add(tap_raw_bytes, std::memory_order_relaxed);
            telemetry_.wire_bytes_sent.fetch_add(static_cast<uint64_t>(tap_wire.size()), std::memory_order_relaxed);
        }
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_logits_return(PpLogitsReturnHeader& out_hdr, std::vector<float>& out_logits,
                            PpTapBundle* out_taps = nullptr) {
        if (out_taps) out_taps->clear();
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (fh.msg_type == (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED) {
            return capture_downstream_failed_frame(fh);
        }
        if (fh.msg_type != (uint16_t)PpMsgType::PP_MSG_LOGITS_RETURN ||
            fh.payload_bytes < sizeof(PpLogitsReturnHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!recv_exact_timeout(downstream_fd_, &out_hdr, sizeof(out_hdr), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t expected_bytes = (uint64_t)std::max(0, out_hdr.num_rows) *
                                        (uint64_t)out_hdr.vocab_size * sizeof(float);
        const bool has_taps = (fh.reserved & kPpReturnFlagHasTaps) != 0u;
        const uint64_t rem_bytes = fh.payload_bytes - sizeof(PpLogitsReturnHeader);
        if (has_taps ? (rem_bytes < expected_bytes) : (rem_bytes != expected_bytes)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_logits.resize((size_t)out_hdr.num_rows * (size_t)out_hdr.vocab_size);
        if (expected_bytes > 0 &&
            !recv_exact_timeout(downstream_fd_, out_logits.data(), (size_t)expected_bytes, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (has_taps && !recv_and_decode_tap_trailer(
                            downstream_fd_, static_cast<size_t>(rem_bytes - expected_bytes), cfg_.timeout_ms, out_taps)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        record_roundtrip_if_armed();
        return true;
    }

    bool send_batch_activations(uint64_t req_seq, int32_t batch_size, const int32_t* slot_ids,
                                const int32_t* positions, uint32_t flags, const uint16_t* data,
                                const PpSamplingParams* sample_params = nullptr,
                                const std::vector<uint16_t>* tap_layer_ids = nullptr) {
        if (downstream_fd_ == kInvalidSocket || batch_size < 1 || batch_size > kPpMaxBatchSize ||
            !slot_ids || !positions || !data ||
            local_info_.num_streams == 0u || local_info_.hidden_dim == 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool tail_sample = (flags & kPpActFlagTailSample) != 0u;
        if (tail_sample && (!sample_params || (flags & kPpActFlagWantLogits) != 0u)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const bool has_taps = (tap_layer_ids != nullptr && !tap_layer_ids->empty());
        if (has_taps && tap_layer_ids->size() > kPpMaxTapLayers) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t meta_bytes = (uint64_t)batch_size * 2ull * sizeof(int32_t);
        const uint64_t sample_bytes = tail_sample ? ((uint64_t)batch_size * sizeof(PpSamplingParams)) : 0ull;
        const uint64_t tap_bytes = has_taps
            ? (sizeof(PpTapRequestHeader) + static_cast<uint64_t>(tap_layer_ids->size()) * sizeof(uint16_t))
            : 0ull;
        const uint64_t max_act_bytes =
            kPpMaxPayloadBytes - sizeof(PpBatchActivationHeader) - meta_bytes - sample_bytes - tap_bytes;
        const uint64_t max_act_elems = max_act_bytes / sizeof(uint16_t);
        const uint64_t b_streams = (uint64_t)batch_size * (uint64_t)local_info_.num_streams;
        if (b_streams == 0u || (uint64_t)local_info_.hidden_dim > max_act_elems / b_streams) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t raw_data_bytes = b_streams * (uint64_t)local_info_.hidden_dim * sizeof(uint16_t);
        const PpWireQuantMode qmode = downstream_wire_quant_.load(std::memory_order_acquire);
        std::vector<uint8_t> quant_buf;
        const void* wire_ptr = data;
        uint64_t data_bytes = raw_data_bytes;
        uint32_t wire_flags = flags & ~(kPpActFlagWireQuantInt8 | kPpActFlagWireQuantFp8 | kPpActFlagWantTaps);
        if (has_taps) wire_flags |= kPpActFlagWantTaps;
        if (qmode != PpWireQuantMode::None) {
            const bool is_fp16 = (flags & kPpActFlagFp16) != 0u;
            pp_quantize_rows_u16(data, static_cast<size_t>(b_streams), local_info_.hidden_dim, is_fp16, qmode, quant_buf);
            wire_ptr = quant_buf.data();
            data_bytes = static_cast<uint64_t>(quant_buf.size());
            wire_flags |= pp_act_flags_for_wire_quant(qmode);
        }
        if (data_bytes > max_act_bytes) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }

        PpBatchActivationHeader bh{};
        bh.req_seq = req_seq;
        bh.batch_size = batch_size;
        bh.flags = wire_flags;
        bh.num_streams = local_info_.num_streams;
        bh.hidden_dim = local_info_.hidden_dim;

        PpTapRequestHeader tap_hdr{};
        if (has_taps) {
            tap_hdr.num_taps = static_cast<uint16_t>(tap_layer_ids->size());
        }

        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_BATCH_ACTIVATIONS;
        fh.payload_bytes =
            (uint32_t)(sizeof(PpBatchActivationHeader) + meta_bytes + sample_bytes + tap_bytes + data_bytes);

        auto t0 = std::chrono::steady_clock::now();
        const uint64_t t0_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count());
        const size_t idx_bytes = (size_t)batch_size * sizeof(int32_t);
        const size_t tap_ids_bytes = has_taps ? (tap_layer_ids->size() * sizeof(uint16_t)) : 0u;

        const bool use_fast_paths = !pending_control_barrier_.exchange(false, std::memory_order_acq_rel);
        if (use_fast_paths && !cfg_.hedge_peers.empty() && hedge_downstream_fds_.empty()) {
            connect_hedge_peers_best_effort(last_downstream_cap_, std::min(cfg_.timeout_ms, 200));
        }

        if (use_fast_paths && cfg_.udp_fec_enabled && udp_fec_peer_ready_) {
            if (fh.payload_bytes <= cfg_.udp_fec_max_payload_bytes) {
                std::vector<uint8_t> udp_payload(fh.payload_bytes);
                size_t off = 0u;
                std::memcpy(udp_payload.data() + off, &bh, sizeof(bh));
                off += sizeof(bh);
                std::memcpy(udp_payload.data() + off, slot_ids, idx_bytes);
                off += idx_bytes;
                std::memcpy(udp_payload.data() + off, positions, idx_bytes);
                off += idx_bytes;
                if (tail_sample) {
                    std::memcpy(udp_payload.data() + off, sample_params, static_cast<size_t>(sample_bytes));
                    off += static_cast<size_t>(sample_bytes);
                }
                if (has_taps) {
                    std::memcpy(udp_payload.data() + off, &tap_hdr, sizeof(tap_hdr));
                    off += sizeof(tap_hdr);
                    std::memcpy(udp_payload.data() + off, tap_layer_ids->data(), tap_ids_bytes);
                    off += tap_ids_bytes;
                }
                if (data_bytes > 0u) {
                    std::memcpy(udp_payload.data() + off, wire_ptr, static_cast<size_t>(data_bytes));
                }
                if (send_udp_fec_frame(req_seq, static_cast<uint16_t>(PpMsgType::PP_MSG_BATCH_ACTIVATIONS),
                                       udp_payload.data(), udp_payload.size())) {
                    telemetry_.udp_fec_frames_sent.fetch_add(1u, std::memory_order_relaxed);
                }
            } else {
                telemetry_.udp_fec_tcp_fallbacks.fetch_add(1u, std::memory_order_relaxed);
            }
        }

        bool primary_ok = send_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                          send_exact_timeout(downstream_fd_, &bh, sizeof(bh), cfg_.timeout_ms) &&
                          send_exact_timeout(downstream_fd_, slot_ids, idx_bytes, cfg_.timeout_ms) &&
                          send_exact_timeout(downstream_fd_, positions, idx_bytes, cfg_.timeout_ms) &&
                          (!tail_sample || send_exact_timeout(downstream_fd_, sample_params, (size_t)sample_bytes, cfg_.timeout_ms)) &&
                          (!has_taps || (send_exact_timeout(downstream_fd_, &tap_hdr, sizeof(tap_hdr), cfg_.timeout_ms) &&
                                         send_exact_timeout(downstream_fd_, tap_layer_ids->data(), tap_ids_bytes, cfg_.timeout_ms))) &&
                          send_exact_timeout(downstream_fd_, wire_ptr, (size_t)data_bytes, cfg_.timeout_ms);
        if (primary_ok) {
            last_primary_send_ns_.store(t0_ns, std::memory_order_relaxed);
        }

        bool any_hedge_ok = false;
        socket_t surviving_hedge = kInvalidSocket;
        if (use_fast_paths && !hedge_downstream_fds_.empty()) {
            if (cfg_.hedge_delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.hedge_delay_ms));
            }
            const int hedge_tmo = primary_ok ? std::min(cfg_.timeout_ms, 200) : cfg_.timeout_ms;
            for (socket_t hfd : hedge_downstream_fds_) {
                if (hfd == kInvalidSocket) continue;
                bool hok = send_exact_timeout(hfd, &fh, sizeof(fh), hedge_tmo) &&
                           send_exact_timeout(hfd, &bh, sizeof(bh), hedge_tmo) &&
                           send_exact_timeout(hfd, slot_ids, idx_bytes, hedge_tmo) &&
                           send_exact_timeout(hfd, positions, idx_bytes, hedge_tmo) &&
                           (!tail_sample || send_exact_timeout(hfd, sample_params, (size_t)sample_bytes, hedge_tmo)) &&
                           (!has_taps || (send_exact_timeout(hfd, &tap_hdr, sizeof(tap_hdr), hedge_tmo) &&
                                          send_exact_timeout(hfd, tap_layer_ids->data(), tap_ids_bytes, hedge_tmo))) &&
                           send_exact_timeout(hfd, wire_ptr, (size_t)data_bytes, hedge_tmo);
                if (hok) {
                    any_hedge_ok = true;
                    if (surviving_hedge == kInvalidSocket) surviving_hedge = hfd;
                    telemetry_.hedge_sends.fetch_add(1u, std::memory_order_relaxed);
                    last_hedge_send_ns_.store(t0_ns, std::memory_order_relaxed);
                }
            }
        }
        if (!primary_ok && any_hedge_ok && surviving_hedge != kInvalidSocket) {
            promote_hedge_downstream(surviving_hedge);
        }
        if (!primary_ok && !any_hedge_ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        telemetry_.wire_bytes_raw.fetch_add(raw_data_bytes, std::memory_order_relaxed);
        telemetry_.wire_bytes_sent.fetch_add(data_bytes, std::memory_order_relaxed);
        telemetry_.record_handoff_ms(ms);
        return true;
    }

    bool send_batch_token_return(uint64_t req_seq, int32_t batch_size, const int32_t* token_ids,
                                 const PpTapBundle* taps = nullptr) {
        if (upstream_fd_ == kInvalidSocket || batch_size < 1 || batch_size > kPpMaxBatchSize || !token_ids) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        std::vector<uint8_t> tap_wire;
        uint64_t tap_raw_bytes = 0ull;
        const bool has_taps = (taps != nullptr && !taps->empty());
        if (has_taps) {
            const PpWireQuantMode qmode = upstream_wire_quant_.load(std::memory_order_acquire);
            if (!encode_tap_trailer(*taps, qmode, tap_wire, tap_raw_bytes)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }
        const uint64_t tok_bytes = (uint64_t)batch_size * sizeof(int32_t);
        if (tok_bytes > kPpMaxPayloadBytes - sizeof(PpBatchTokenReturnHeader) - static_cast<uint64_t>(tap_wire.size())) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpBatchTokenReturnHeader th{};
        th.req_seq = req_seq;
        th.batch_size = batch_size;
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_BATCH_TOKEN_RETURN;
        fh.payload_bytes = (uint32_t)(sizeof(th) + tok_bytes + tap_wire.size());
        fh.reserved = has_taps ? kPpReturnFlagHasTaps : 0u;
        bool ok = send_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, &th, sizeof(th), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, token_ids, (size_t)tok_bytes, cfg_.timeout_ms) &&
                  (tap_wire.empty() || send_exact_timeout(upstream_fd_, tap_wire.data(), tap_wire.size(), cfg_.timeout_ms));
        if (ok && has_taps) {
            telemetry_.wire_bytes_raw.fetch_add(tap_raw_bytes, std::memory_order_relaxed);
            telemetry_.wire_bytes_sent.fetch_add(static_cast<uint64_t>(tap_wire.size()), std::memory_order_relaxed);
        }
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_batch_token_return(PpBatchTokenReturnHeader& out_hdr, std::vector<int32_t>& out_tokens,
                                 PpTapBundle* out_taps = nullptr) {
        if (out_taps) out_taps->clear();
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (fh.msg_type == (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED) {
            return capture_downstream_failed_frame(fh);
        }
        if (fh.msg_type != (uint16_t)PpMsgType::PP_MSG_BATCH_TOKEN_RETURN ||
            fh.payload_bytes < sizeof(PpBatchTokenReturnHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!recv_exact_timeout(downstream_fd_, &out_hdr, sizeof(out_hdr), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (out_hdr.batch_size < 1 || out_hdr.batch_size > kPpMaxBatchSize) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t expected_bytes = (uint64_t)out_hdr.batch_size * sizeof(int32_t);
        const bool has_taps = (fh.reserved & kPpReturnFlagHasTaps) != 0u;
        const uint64_t rem_bytes = fh.payload_bytes - sizeof(PpBatchTokenReturnHeader);
        if (has_taps ? (rem_bytes < expected_bytes) : (rem_bytes != expected_bytes)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_tokens.resize((size_t)out_hdr.batch_size);
        if (!recv_exact_timeout(downstream_fd_, out_tokens.data(), (size_t)expected_bytes, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (has_taps && !recv_and_decode_tap_trailer(
                            downstream_fd_, static_cast<size_t>(rem_bytes - expected_bytes), cfg_.timeout_ms, out_taps)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    bool send_batch_logits_return(uint64_t req_seq, int32_t batch_size, uint32_t vocab_size, const float* logits,
                                  const PpTapBundle* taps = nullptr) {
        if (upstream_fd_ == kInvalidSocket || batch_size < 1 || batch_size > kPpMaxBatchSize ||
            vocab_size == 0u || vocab_size > kPpMaxVocabSize || !logits) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        std::vector<uint8_t> tap_wire;
        uint64_t tap_raw_bytes = 0ull;
        const bool has_taps = (taps != nullptr && !taps->empty());
        if (has_taps) {
            const PpWireQuantMode qmode = upstream_wire_quant_.load(std::memory_order_acquire);
            if (!encode_tap_trailer(*taps, qmode, tap_wire, tap_raw_bytes)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }
        const uint64_t max_bytes = kPpMaxPayloadBytes - sizeof(PpBatchLogitsReturnHeader) - static_cast<uint64_t>(tap_wire.size());
        if ((uint64_t)vocab_size > (max_bytes / sizeof(float)) / (uint64_t)batch_size) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t bytes = (uint64_t)batch_size * (uint64_t)vocab_size * sizeof(float);
        PpBatchLogitsReturnHeader lh{};
        lh.req_seq = req_seq;
        lh.batch_size = batch_size;
        lh.vocab_size = vocab_size;
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)PpMsgType::PP_MSG_BATCH_LOGITS_RETURN;
        fh.payload_bytes = (uint32_t)(sizeof(lh) + bytes + tap_wire.size());
        fh.reserved = has_taps ? kPpReturnFlagHasTaps : 0u;
        bool ok = send_exact_timeout(upstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, &lh, sizeof(lh), cfg_.timeout_ms) &&
                  send_exact_timeout(upstream_fd_, logits, (size_t)bytes, cfg_.timeout_ms) &&
                  (tap_wire.empty() || send_exact_timeout(upstream_fd_, tap_wire.data(), tap_wire.size(), cfg_.timeout_ms));
        if (ok && has_taps) {
            telemetry_.wire_bytes_raw.fetch_add(tap_raw_bytes, std::memory_order_relaxed);
            telemetry_.wire_bytes_sent.fetch_add(static_cast<uint64_t>(tap_wire.size()), std::memory_order_relaxed);
        }
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool recv_batch_logits_return(PpBatchLogitsReturnHeader& out_hdr, std::vector<float>& out_logits,
                                  PpTapBundle* out_taps = nullptr) {
        if (out_taps) out_taps->clear();
        if (downstream_fd_ == kInvalidSocket) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (fh.msg_type == (uint16_t)PpMsgType::PP_MSG_DOWNSTREAM_FAILED) {
            return capture_downstream_failed_frame(fh);
        }
        if (fh.msg_type != (uint16_t)PpMsgType::PP_MSG_BATCH_LOGITS_RETURN ||
            fh.payload_bytes < sizeof(PpBatchLogitsReturnHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (!recv_exact_timeout(downstream_fd_, &out_hdr, sizeof(out_hdr), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (out_hdr.batch_size < 1 || out_hdr.batch_size > kPpMaxBatchSize ||
            out_hdr.vocab_size == 0u || out_hdr.vocab_size > kPpMaxVocabSize) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t max_bytes = kPpMaxPayloadBytes - sizeof(PpBatchLogitsReturnHeader);
        if ((uint64_t)out_hdr.vocab_size > (max_bytes / sizeof(float)) / (uint64_t)out_hdr.batch_size) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t expected_bytes = (uint64_t)out_hdr.batch_size * (uint64_t)out_hdr.vocab_size * sizeof(float);
        const bool has_taps = (fh.reserved & kPpReturnFlagHasTaps) != 0u;
        const uint64_t rem_bytes = fh.payload_bytes - sizeof(PpBatchLogitsReturnHeader);
        if (has_taps ? (rem_bytes < expected_bytes) : (rem_bytes != expected_bytes)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        out_logits.resize((size_t)out_hdr.batch_size * (size_t)out_hdr.vocab_size);
        if (!recv_exact_timeout(downstream_fd_, out_logits.data(), (size_t)expected_bytes, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (has_taps && !recv_and_decode_tap_trailer(
                            downstream_fd_, static_cast<size_t>(rem_bytes - expected_bytes), cfg_.timeout_ms, out_taps)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        return true;
    }

    bool send_reset_slot(int32_t slot_id, uint64_t req_seq = 0) {
        if (downstream_fd_ == kInvalidSocket) return false;
        PpResetSlotMsg m{};
        m.req_seq = req_seq;
        m.slot_id = slot_id;
        bool ok = send_frame(downstream_fd_, PpMsgType::PP_MSG_RESET_SLOT, &m, sizeof(m), cfg_.timeout_ms);
        if (ok) pending_control_barrier_.store(true, std::memory_order_release);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool send_rollback_slot(int32_t slot_id, int32_t new_pos, uint64_t req_seq = 0) {
        if (downstream_fd_ == kInvalidSocket) return false;
        PpRollbackSlotMsg m{};
        m.req_seq = req_seq;
        m.slot_id = slot_id;
        m.new_pos = new_pos;
        bool ok = send_frame(downstream_fd_, PpMsgType::PP_MSG_ROLLBACK_SLOT, &m, sizeof(m), cfg_.timeout_ms);
        if (ok) pending_control_barrier_.store(true, std::memory_order_release);
        if (!ok) telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
        return ok;
    }

    bool send_heartbeat_and_wait(uint64_t seq, int timeout_ms_override = -1) {
        if (downstream_fd_ == kInvalidSocket) return false;
        const int tmo = (timeout_ms_override > 0) ? timeout_ms_override : cfg_.timeout_ms;
        PpHeartbeatMsg hb{};
        hb.seq = seq;
        hb.timestamp_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
        if (!send_frame(downstream_fd_, PpMsgType::PP_MSG_HEARTBEAT, &hb, sizeof(hb), tmo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpFrameHeader fh{};
        PpHeartbeatMsg ack{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HEARTBEAT_ACK ||
            fh.payload_bytes < sizeof(ack) ||
            fh.payload_bytes > kPpMaxPayloadBytes ||
            ((fh.payload_bytes - sizeof(ack)) % sizeof(PpStageMemReport)) != 0u ||
            !recv_exact_timeout(downstream_fd_, &ack, sizeof(ack), tmo) ||
            ack.seq != seq) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const size_t report_count = (fh.payload_bytes - sizeof(ack)) / sizeof(PpStageMemReport);
        if (report_count > 0u) {
            std::vector<PpStageMemReport> reports(report_count);
            if (!recv_exact_timeout(downstream_fd_, reports.data(),
                                    report_count * sizeof(PpStageMemReport), tmo)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            std::lock_guard<std::mutex> lk(peer_mu_);
            apply_downstream_mem_reports_locked(reports);
        }
        return true;
    }

    bool send_heartbeat_ack(uint64_t seq) {
        if (upstream_fd_ == kInvalidSocket) return false;
        PpHeartbeatMsg ack{};
        ack.seq = seq;
        ack.timestamp_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now().time_since_epoch())
                               .count();
        std::vector<PpStageMemReport> reports;
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            if ((upstream_peer_.flags & kPpHandshakeFlagAckChain) != 0u) {
                PpStageMemReport local_rep{};
                if (local_gpu_mem_total_bytes_ > 0u) {
                    local_rep.gpu_mem_used_bytes = local_gpu_mem_used_bytes_;
                    local_rep.gpu_mem_total_bytes = local_gpu_mem_total_bytes_;
                } else {
                    uint64_t hs_total = pp_handshake_total_mem_bytes(local_info_.flags);
                    if (hs_total == 0u) hs_total = cfg_.total_mem_bytes;
                    const uint64_t hs_free =
                        (local_info_.free_mem_bytes > 0u) ? local_info_.free_mem_bytes : cfg_.free_mem_bytes;
                    compute_mem_from_capacity(hs_total, hs_free, local_rep.gpu_mem_used_bytes, local_rep.gpu_mem_total_bytes);
                }
                reports.push_back(local_rep);
                for (const auto& dc : downstream_chain_) {
                    if (!dc.failed_over) {
                        reports.push_back(PpStageMemReport{dc.gpu_mem_used_bytes, dc.gpu_mem_total_bytes});
                    }
                }
            }
        }
        if (reports.empty()) {
            return send_frame(upstream_fd_, PpMsgType::PP_MSG_HEARTBEAT_ACK, &ack, sizeof(ack), cfg_.timeout_ms);
        }
        const size_t extra_bytes = reports.size() * sizeof(PpStageMemReport);
        std::vector<uint8_t> pkt(sizeof(ack) + extra_bytes);
        std::memcpy(pkt.data(), &ack, sizeof(ack));
        std::memcpy(pkt.data() + sizeof(ack), reports.data(), extra_bytes);
        return send_frame(upstream_fd_, PpMsgType::PP_MSG_HEARTBEAT_ACK, pkt.data(),
                          static_cast<uint32_t>(pkt.size()), cfg_.timeout_ms);
    }

    bool send_shutdown() {
        if (downstream_fd_ == kInvalidSocket) return false;
        shutdown_sent_ = true;
        return send_frame(downstream_fd_, PpMsgType::PP_MSG_SHUTDOWN, nullptr, 0, cfg_.timeout_ms);
    }

    bool recv_next_upstream_message(
        PpMsgType& out_type,
        PpActivationHeader* out_act_hdr,
        std::vector<uint16_t>* out_act_data,
        PpResetSlotMsg* out_reset,
        PpRollbackSlotMsg* out_rollback,
        PpHeartbeatMsg* out_hb,
        int wait_timeout_ms) {
        return recv_next_upstream_message(
            out_type, out_act_hdr, out_act_data, out_reset, out_rollback, out_hb, nullptr, wait_timeout_ms);
    }

    bool recv_next_upstream_message(
        PpMsgType& out_type,
        PpActivationHeader* out_act_hdr,
        std::vector<uint16_t>* out_act_data,
        PpResetSlotMsg* out_reset,
        PpRollbackSlotMsg* out_rollback,
        PpHeartbeatMsg* out_hb,
        PpBatchActivationMsg* out_batch_act = nullptr,
        int wait_timeout_ms = -1,
        PpSamplingParams* out_sample_params = nullptr,
        std::vector<PpAssignLayersHeader>* out_assign_chain = nullptr,
        std::vector<uint16_t>* out_tap_layer_ids = nullptr) {
        if (out_tap_layer_ids) out_tap_layer_ids->clear();
        if (upstream_fd_ == kInvalidSocket) return false;
        const bool has_deadline = (wait_timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(std::max(1, wait_timeout_ms));

        while (true) {
            const int poll_ms = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && poll_ms <= 0) return false;

            socket_t ready_fd = kInvalidSocket;
            bool from_hedge = false;
            bool from_udp = false;
            bool from_listen = false;
            if (!poll_upstream_sources(poll_ms, ready_fd, from_hedge, from_udp, from_listen)) {
                if (has_deadline) return false;
                std::lock_guard<std::mutex> lk(peer_mu_);
                upstream_peer_.connected = false;
                return false;
            }

            if (from_listen) {
                accept_hedge_upstream_once();
                continue;
            }

            if (from_udp) {
                PpUdpFecFrame uframe{};
                bool recovered = false;
                if (!drain_udp_fec_once(uframe, recovered)) {
                    continue;
                }
                telemetry_.udp_fec_frames_recv.fetch_add(1u, std::memory_order_relaxed);
                if (recovered) {
                    telemetry_.udp_fec_recoveries.fetch_add(1u, std::memory_order_relaxed);
                }
                if (uframe.msg_type == static_cast<uint16_t>(PpMsgType::PP_MSG_ACTIVATIONS)) {
                    PpActivationHeader ah{};
                    PpSamplingParams sp{};
                    std::vector<uint16_t> buf;
                    std::vector<uint16_t> tap_ids;
                    if (!decode_activation_payload(uframe.payload.data(), uframe.payload.size(), ah, sp, buf, tap_ids)) {
                        telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    if (!act_dedup_.try_accept(ah.req_seq)) {
                        telemetry_.hedge_dedup_drops.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    out_type = PpMsgType::PP_MSG_ACTIVATIONS;
                    if (out_act_hdr) *out_act_hdr = ah;
                    if (out_act_data) *out_act_data = std::move(buf);
                    if (out_sample_params) *out_sample_params = sp;
                    if (out_tap_layer_ids) *out_tap_layer_ids = std::move(tap_ids);
                    telemetry_.activations_recv.fetch_add(1u, std::memory_order_relaxed);
                    return true;
                }
                if (uframe.msg_type == static_cast<uint16_t>(PpMsgType::PP_MSG_BATCH_ACTIVATIONS)) {
                    PpBatchActivationMsg bm{};
                    if (!decode_batch_activation_payload(uframe.payload.data(), uframe.payload.size(), bm)) {
                        telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    if (!act_dedup_.try_accept(bm.hdr.req_seq)) {
                        telemetry_.hedge_dedup_drops.fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    out_type = PpMsgType::PP_MSG_BATCH_ACTIVATIONS;
                    if (out_batch_act) *out_batch_act = std::move(bm);
                    return true;
                }
                continue;
            }

            PpFrameHeader fh{};
            if (!recv_exact_timeout(ready_fd, &fh, sizeof(fh), cfg_.timeout_ms)) {
                if (from_hedge) {
                    remove_hedge_upstream_fd(ready_fd);
                    continue;
                }
                if (promote_hedge_upstream_on_primary_eof()) {
                    continue;
                }
                std::lock_guard<std::mutex> lk(peer_mu_);
                upstream_peer_.connected = false;
                return false;
            }
            if (fh.magic != kPpMagic || fh.version != kPpProtocolVersion) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                if (from_hedge) {
                    remove_hedge_upstream_fd(ready_fd);
                    continue;
                }
                return false;
            }
            out_type = static_cast<PpMsgType>(fh.msg_type);
            if (out_type == PpMsgType::PP_MSG_ACTIVATIONS) {
                if (fh.payload_bytes > kPpMaxPayloadBytes) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                std::vector<uint8_t> raw(fh.payload_bytes);
                if (fh.payload_bytes > 0u && !recv_exact_timeout(ready_fd, raw.data(), fh.payload_bytes, cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    if (from_hedge) {
                        remove_hedge_upstream_fd(ready_fd);
                        continue;
                    }
                    return false;
                }
                PpActivationHeader ah{};
                PpSamplingParams sp{};
                std::vector<uint16_t> buf;
                std::vector<uint16_t> tap_ids;
                if (!decode_activation_payload(raw.data(), raw.size(), ah, sp, buf, tap_ids)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (dedup_active() && !act_dedup_.try_accept(ah.req_seq)) {
                    telemetry_.hedge_dedup_drops.fetch_add(1u, std::memory_order_relaxed);
                    continue;
                }
                if (from_hedge) {
                    telemetry_.hedge_wins.fetch_add(1u, std::memory_order_relaxed);
                }
                if (out_act_hdr) *out_act_hdr = ah;
                if (out_act_data) *out_act_data = std::move(buf);
                if (out_sample_params) *out_sample_params = sp;
                if (out_tap_layer_ids) *out_tap_layer_ids = std::move(tap_ids);
                telemetry_.activations_recv.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            if (out_type == PpMsgType::PP_MSG_BATCH_ACTIVATIONS) {
                if (fh.payload_bytes > kPpMaxPayloadBytes) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                std::vector<uint8_t> raw(fh.payload_bytes);
                if (fh.payload_bytes > 0u && !recv_exact_timeout(ready_fd, raw.data(), fh.payload_bytes, cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    if (from_hedge) {
                        remove_hedge_upstream_fd(ready_fd);
                        continue;
                    }
                    return false;
                }
                PpBatchActivationMsg bm{};
                if (!decode_batch_activation_payload(raw.data(), raw.size(), bm)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (dedup_active() && !act_dedup_.try_accept(bm.hdr.req_seq)) {
                    telemetry_.hedge_dedup_drops.fetch_add(1u, std::memory_order_relaxed);
                    continue;
                }
                if (from_hedge) {
                    telemetry_.hedge_wins.fetch_add(1u, std::memory_order_relaxed);
                }
                if (out_batch_act) *out_batch_act = std::move(bm);
                return true;
            }
            switch (out_type) {
            case PpMsgType::PP_MSG_RESET_SLOT: {
                PpResetSlotMsg m{};
                if (fh.payload_bytes != sizeof(m) ||
                    !recv_exact_timeout(upstream_fd_, &m, sizeof(m), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_reset) *out_reset = m;
                return true;
            }
            case PpMsgType::PP_MSG_ROLLBACK_SLOT: {
                PpRollbackSlotMsg m{};
                if (fh.payload_bytes != sizeof(m) ||
                    !recv_exact_timeout(upstream_fd_, &m, sizeof(m), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_rollback) *out_rollback = m;
                return true;
            }
            case PpMsgType::PP_MSG_HEARTBEAT: {
                PpHeartbeatMsg m{};
                if (fh.payload_bytes != sizeof(m) ||
                    !recv_exact_timeout(upstream_fd_, &m, sizeof(m), cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if (out_hb) *out_hb = m;
                return true;
            }
            case PpMsgType::PP_MSG_ASSIGN_LAYERS: {
                if (fh.payload_bytes < sizeof(PpAssignLayersHeader) ||
                    (fh.payload_bytes % sizeof(PpAssignLayersHeader)) != 0u) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const size_t count = fh.payload_bytes / sizeof(PpAssignLayersHeader);
                std::vector<PpAssignLayersHeader> chain(count);
                if (!recv_exact_timeout(upstream_fd_, chain.data(), fh.payload_bytes, cfg_.timeout_ms)) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                if ((chain[0].flags & kPpAssignFlagRebalance) != 0u && out_assign_chain != nullptr) {
                    *out_assign_chain = std::move(chain);
                    return true;
                }
                const PpAssignLayersHeader& mine = chain[0];
                PpHandshakeStatus st = validate_pp_assign_layers(mine, local_info_.num_hidden_layers, cfg_.role);
                if (st == PpHandshakeStatus::Ok &&
                    (mine.layer_start != local_info_.layer_start || mine.layer_end != local_info_.layer_end)) {
                    st = PpHandshakeStatus::InvalidRange;
                }
                bool down_ok = true;
                std::vector<PpAssignLayersAckHeader> down_acks;
                if (st == PpHandshakeStatus::Ok && cfg_.role == PpRole::Worker && chain.size() > 1u) {
                    std::vector<PpAssignLayersHeader> rest(chain.begin() + 1, chain.end());
                    down_ok = send_assign_layers(rest) &&
                              recv_assign_layers_ack_chain(down_acks) && !down_acks.empty() &&
                              down_acks[0].status == static_cast<uint32_t>(PpHandshakeStatus::Ok);
                    if (down_ok) {
                        std::lock_guard<std::mutex> lk(peer_mu_);
                        apply_downstream_mem_acks_locked(down_acks);
                    }
                }
                PpAssignLayersAckHeader ack{};
                ack.status = (st == PpHandshakeStatus::Ok && down_ok)
                    ? static_cast<uint32_t>(PpHandshakeStatus::Ok)
                    : static_cast<uint32_t>(PpHandshakeStatus::InvalidRange);
                ack.layer_start = local_info_.layer_start;
                ack.layer_end = local_info_.layer_end;
                bool up_supports_ack_chain = false;
                {
                    std::lock_guard<std::mutex> lk(peer_mu_);
                    up_supports_ack_chain = (upstream_peer_.flags & kPpHandshakeFlagAckChain) != 0u;
                    ack.gpu_mem_used_bytes = local_gpu_mem_used_bytes_;
                    ack.gpu_mem_total_bytes = (local_gpu_mem_total_bytes_ > 0u)
                        ? local_gpu_mem_total_bytes_
                        : cfg_.total_mem_bytes;
                }
                std::vector<PpAssignLayersAckHeader> ack_chain;
                ack_chain.reserve(1u + (up_supports_ack_chain ? down_acks.size() : 0u));
                ack_chain.push_back(ack);
                if (up_supports_ack_chain && down_ok && !down_acks.empty()) {
                    ack_chain.insert(ack_chain.end(), down_acks.begin(), down_acks.end());
                }
                if (!send_assign_layers_ack_chain(ack_chain)) return false;
                return (st == PpHandshakeStatus::Ok && down_ok);
            }
            case PpMsgType::PP_MSG_SHUTDOWN: {
                return fh.payload_bytes == 0;
            }
            default: {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }
        }
    }

private:
    struct PeerStageInfo {
        bool known = false;
        bool connected = false;
        bool failed_over = false;
        uint32_t stage_rank = 0;
        int32_t layer_start = 0;
        int32_t layer_end = -1;
        PpBackendId backend = PpBackendId::Unknown;
        uint32_t tp_size = 1;
        uint32_t flags = 0;
        uint64_t free_mem_bytes = 0;
        uint64_t gpu_mem_used_bytes = 0;
        uint64_t gpu_mem_total_bytes = 0;
        float bw_gbps = 0.0f;
        std::string dial_host;
        int dial_port = 0;
        std::string endpoint;
    };

    int effective_boot_timeout_ms() const {
        return std::max(10, (cfg_.boot_timeout_ms > 0) ? cfg_.boot_timeout_ms : 120000);
    }

    bool accept_upstream_impl(int wait_timeout_ms, std::string& err_out) {
        const bool has_deadline = (wait_timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(std::max(1, wait_timeout_ms));
        while (true) {
            int poll_ms = -1;
            if (has_deadline) {
                poll_ms = remaining_ms(deadline);
                if (poll_ms <= 0) {
                    telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                    err_out = "PpComm: timed out waiting for upstream peer";
                    return false;
                }
            }
            if (!wait_fd(listen_fd_, false, poll_ms)) {
                if (!has_deadline) {
                    err_out = "PpComm: listener closed while waiting for upstream peer";
                    return false;
                }
                continue;
            }
            socket_t fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd == kInvalidSocket) {
#ifndef _WIN32
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
#endif
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                err_out = "PpComm: accept() failed";
                return false;
            }
            set_socket_opts(fd);
            if (cfg_.ws_enabled && !ws_server_upgrade(fd, effective_boot_timeout_ms())) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                ink::win32::close_socket(fd);
                err_out = "PpComm: WebSocket server handshake failed";
                return false;
            }
            upstream_fd_ = fd;
            break;
        }

        const int hs_tmo = (wait_timeout_ms > 0) ? wait_timeout_ms : cfg_.timeout_ms;
        PpFrameHeader fh{};
        if (!recv_exact_timeout(upstream_fd_, &fh, sizeof(fh), hs_tmo) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HANDSHAKE ||
            fh.payload_bytes != sizeof(PpHandshakeInfo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_upstream();
            err_out = "PpComm: invalid upstream handshake frame";
            return false;
        }
        PpHandshakeInfo up_hs{};
        if (!recv_exact_timeout(upstream_fd_, &up_hs, sizeof(up_hs), hs_tmo)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_upstream();
            err_out = "PpComm: failed reading upstream handshake payload";
            return false;
        }

        PpHandshakeInfo local_copy{};
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_copy = local_info_;
        }
        PpHandshakeStatus st = validate_pp_adjacent_handshake(up_hs, local_copy);
        if (st == PpHandshakeStatus::Ok && cfg_.role != PpRole::Head) {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_info_.stage_rank = static_cast<uint16_t>(up_hs.stage_rank + 1u);
            uint32_t next_rank = static_cast<uint32_t>(local_info_.stage_rank + 1u);
            bool set_direct = false;
            for (auto& dc : downstream_chain_) {
                if (dc.failed_over) continue;
                dc.stage_rank = next_rank++;
                if (!set_direct) {
                    downstream_peer_.stage_rank = dc.stage_rank;
                    set_direct = true;
                }
            }
            local_copy = local_info_;
        }
        PpHandshakeAck ack{};
        ack.status = (uint32_t)st;
        ack.peer_layer_start = local_copy.layer_start;
        ack.peer_layer_end = local_copy.layer_end;
        ack.peer_stage_rank = local_copy.stage_rank;
        ack.peer_free_mem_bytes = local_copy.free_mem_bytes;
        ack.peer_bw_gbps = local_copy.bw_gbps;
        ack.reserved = local_copy.flags;

        std::vector<PpStageCapacityInfo> relay_caps;
        if (st == PpHandshakeStatus::Ok) {
            std::lock_guard<std::mutex> lk(peer_mu_);
            for (const auto& dc : downstream_chain_) {
                if (dc.failed_over) continue;
                PpStageCapacityInfo ci{};
                ci.stage_rank = dc.stage_rank;
                ci.layer_start = dc.layer_start;
                ci.layer_end = dc.layer_end;
                ci.flags = dc.flags;
                ci.free_mem_bytes = dc.free_mem_bytes;
                ci.bw_gbps = dc.bw_gbps;
                if (!dc.dial_host.empty() && dc.dial_host.size() < sizeof(ci.listen_host) &&
                    dc.dial_port > 0 && dc.dial_port <= 65535) {
                    std::memcpy(ci.listen_host, dc.dial_host.data(), dc.dial_host.size());
                    ci.listen_host[dc.dial_host.size()] = '\0';
                    ci.listen_port = static_cast<uint16_t>(dc.dial_port);
                }
                relay_caps.push_back(ci);
            }
        }
        const PpWireQuantMode neg_q = pp_negotiate_wire_quant(cfg_.wire_quant_mode, pp_wire_quant_from_u32(fh.reserved));
        uint32_t ack_cap = static_cast<uint32_t>(neg_q) & kPpFrameCapWireQuantMask;
        if (cfg_.udp_fec_enabled && (fh.reserved & kPpFrameCapUdpFec) != 0u && udp_rx_port_ > 0) {
            ack_cap |= kPpFrameCapUdpFec;
            ack_cap |= (static_cast<uint32_t>(udp_rx_port_) & kPpFrameCapUdpPortMask) << kPpFrameCapUdpPortShift;
        }
        if (relay_caps.empty()) {
            (void)send_frame_with_reserved(upstream_fd_, PpMsgType::PP_MSG_HANDSHAKE_ACK, &ack, sizeof(ack), cfg_.timeout_ms, ack_cap);
        } else {
            const size_t extra_bytes = relay_caps.size() * sizeof(PpStageCapacityInfo);
            std::vector<uint8_t> pkt(sizeof(ack) + extra_bytes);
            std::memcpy(pkt.data(), &ack, sizeof(ack));
            std::memcpy(pkt.data() + sizeof(ack), relay_caps.data(), extra_bytes);
            (void)send_frame_with_reserved(upstream_fd_, PpMsgType::PP_MSG_HANDSHAKE_ACK, pkt.data(),
                             static_cast<uint32_t>(pkt.size()), cfg_.timeout_ms, ack_cap);
        }

        if (st != PpHandshakeStatus::Ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_upstream();
            err_out = std::string("PpComm: upstream handshake rejected: ") + pp_handshake_status_str(st);
            return false;
        }
        upstream_wire_quant_.store(neg_q, std::memory_order_release);
        act_dedup_.clear();
        udp_reassembler_.clear();
        for (auto& hfd : hedge_upstream_fds_) {
            if (hfd != kInvalidSocket) ink::win32::close_socket(hfd);
        }
        hedge_upstream_fds_.clear();
        upstream_peer_ip_ = 0u;
        {
            sockaddr_in paddr{};
            socklen_t plen = sizeof(paddr);
            if (::getpeername(upstream_fd_, reinterpret_cast<sockaddr*>(&paddr), &plen) == 0) {
                upstream_peer_ip_ = paddr.sin_addr.s_addr;
            }
        }
        peer_upstream_free_mem_ = up_hs.free_mem_bytes;
        peer_upstream_bw_gbps_ = up_hs.bw_gbps;
        {
            std::string ep = format_peer_endpoint(upstream_fd_);
            std::lock_guard<std::mutex> lk(peer_mu_);
            upstream_peer_.known = true;
            upstream_peer_.connected = true;
            upstream_peer_.stage_rank = up_hs.stage_rank;
            upstream_peer_.layer_start = up_hs.layer_start;
            upstream_peer_.layer_end = up_hs.layer_end;
            upstream_peer_.backend = pp_backend_from_flags(up_hs.flags);
            upstream_peer_.tp_size = pp_handshake_tp_size(up_hs.flags);
            upstream_peer_.flags = up_hs.flags & ~kPpHandshakeFlagRebalanceBypass;
            upstream_peer_.free_mem_bytes = up_hs.free_mem_bytes;
            compute_mem_from_capacity(
                pp_handshake_total_mem_bytes(up_hs.flags),
                up_hs.free_mem_bytes,
                upstream_peer_.gpu_mem_used_bytes,
                upstream_peer_.gpu_mem_total_bytes);
            upstream_peer_.bw_gbps = up_hs.bw_gbps;
            upstream_peer_.endpoint = ep.empty() ? "upstream" : std::move(ep);
        }
        return true;
    }

    bool connect_downstream_bypass(const std::string& host, int port) {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        close_downstream();
        PpHandshakeInfo hs{};
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            hs = local_info_;
            hs.magic = kPpMagic;
            hs.protocol_version = kPpProtocolVersion;
            if ((hs.flags & 0xFu) == 0u) {
                hs.flags |= static_cast<uint32_t>(pp_detect_local_backend());
            }
            hs.flags |= kPpHandshakeFlagAckChain | kPpHandshakeFlagRebalanceBypass;
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(std::max(100, cfg_.timeout_ms));
        socket_t fd = kInvalidSocket;
        while (true) {
            fd = try_connect_once(host, port);
            if (fd != kInvalidSocket) break;
            if (remaining_ms(deadline) <= 0) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        set_socket_opts(fd);
        if (cfg_.ws_enabled && !ws_client_upgrade(fd, host, port, cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            ink::win32::close_socket(fd);
            return false;
        }
        downstream_fd_ = fd;
        shutdown_sent_ = false;

        uint32_t bypass_cap = static_cast<uint32_t>(cfg_.wire_quant_mode) & kPpFrameCapWireQuantMask;
        if (cfg_.udp_fec_enabled) bypass_cap |= kPpFrameCapUdpFec;
        if (!send_frame_with_reserved(downstream_fd_, PpMsgType::PP_MSG_HANDSHAKE, &hs, sizeof(hs), cfg_.timeout_ms, bypass_cap)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            return false;
        }
        PpFrameHeader fh{};
        if (!recv_exact_timeout(downstream_fd_, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != (uint16_t)PpMsgType::PP_MSG_HANDSHAKE_ACK ||
            fh.payload_bytes < sizeof(PpHandshakeAck) ||
            ((fh.payload_bytes - sizeof(PpHandshakeAck)) % sizeof(PpStageCapacityInfo)) != 0u) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            return false;
        }
        PpHandshakeAck ack{};
        if (!recv_exact_timeout(downstream_fd_, &ack, sizeof(ack), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            return false;
        }
        const size_t extra_count = (fh.payload_bytes - sizeof(PpHandshakeAck)) / sizeof(PpStageCapacityInfo);
        if (extra_count > 0u) {
            std::vector<PpStageCapacityInfo> extra_caps(extra_count);
            if (!recv_exact_timeout(downstream_fd_, extra_caps.data(),
                                    extra_count * sizeof(PpStageCapacityInfo), cfg_.timeout_ms)) {
                telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
                close_downstream();
                return false;
            }
        }
        if (ack.status != (uint32_t)PpHandshakeStatus::Ok) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            close_downstream();
            return false;
        }
        peer_downstream_free_mem_ = ack.peer_free_mem_bytes;
        peer_downstream_bw_gbps_ = ack.peer_bw_gbps;
        downstream_wire_quant_.store(
            pp_negotiate_wire_quant(cfg_.wire_quant_mode, pp_wire_quant_from_u32(fh.reserved)),
            std::memory_order_release);
        if (cfg_.udp_fec_enabled && (fh.reserved & kPpFrameCapUdpFec) != 0u) {
            const int peer_udp_port = static_cast<int>((fh.reserved >> kPpFrameCapUdpPortShift) & kPpFrameCapUdpPortMask);
            if (peer_udp_port > 0) {
                (void)init_udp_sender(host, peer_udp_port);
            }
        }
        for (auto& hfd : hedge_downstream_fds_) {
            if (hfd != kInvalidSocket) ink::win32::close_socket(hfd);
        }
        hedge_downstream_fds_.clear();
        return true;
    }

    int32_t infer_total_layers_locked() const {
        if (local_info_.num_hidden_layers > 0) {
            return local_info_.num_hidden_layers;
        }
        int32_t max_end = -1;
        if (local_info_.layer_end > max_end) max_end = local_info_.layer_end;
        if (cfg_.layer_end > max_end) max_end = cfg_.layer_end;
        if (downstream_peer_.known && downstream_peer_.layer_end > max_end) {
            max_end = downstream_peer_.layer_end;
        }
        for (const auto& dc : downstream_chain_) {
            if (dc.layer_end > max_end) max_end = dc.layer_end;
        }
        return (max_end >= 0) ? (max_end + 1) : 0;
    }

    static void compute_mem_from_capacity(
        uint64_t total_bytes, uint64_t free_bytes, uint64_t& out_used, uint64_t& out_total) {
        out_total = total_bytes;
        if (total_bytes > 0u) {
            out_used = (total_bytes >= free_bytes) ? (total_bytes - free_bytes) : 0u;
        } else {
            out_used = 0u;
        }
    }

    void apply_downstream_mem_acks_locked(const std::vector<PpAssignLayersAckHeader>& acks) {
        size_t ack_idx = 0u;
        for (auto& dc : downstream_chain_) {
            if (dc.failed_over) continue;
            if (ack_idx >= acks.size()) break;
            if (acks[ack_idx].gpu_mem_total_bytes > 0u) {
                dc.gpu_mem_used_bytes = acks[ack_idx].gpu_mem_used_bytes;
                dc.gpu_mem_total_bytes = acks[ack_idx].gpu_mem_total_bytes;
            }
            ++ack_idx;
        }
        if (!acks.empty() && acks[0].gpu_mem_total_bytes > 0u) {
            downstream_peer_.gpu_mem_used_bytes = acks[0].gpu_mem_used_bytes;
            downstream_peer_.gpu_mem_total_bytes = acks[0].gpu_mem_total_bytes;
        }
    }

    void apply_downstream_mem_reports_locked(const std::vector<PpStageMemReport>& reports) {
        size_t rep_idx = 0u;
        for (auto& dc : downstream_chain_) {
            if (dc.failed_over) continue;
            if (rep_idx >= reports.size()) break;
            if (reports[rep_idx].gpu_mem_total_bytes > 0u) {
                dc.gpu_mem_used_bytes = reports[rep_idx].gpu_mem_used_bytes;
                dc.gpu_mem_total_bytes = reports[rep_idx].gpu_mem_total_bytes;
            }
            ++rep_idx;
        }
        if (!reports.empty() && reports[0].gpu_mem_total_bytes > 0u) {
            downstream_peer_.gpu_mem_used_bytes = reports[0].gpu_mem_used_bytes;
            downstream_peer_.gpu_mem_total_bytes = reports[0].gpu_mem_total_bytes;
        }
    }

    PpConfig cfg_;
    PpHandshakeInfo local_info_{};
    PpTelemetry telemetry_;
    std::atomic<bool> failed_over_{false};
    std::atomic<PpWireQuantMode> downstream_wire_quant_{PpWireQuantMode::None};
    std::atomic<PpWireQuantMode> upstream_wire_quant_{PpWireQuantMode::None};
    std::atomic<bool> pending_control_barrier_{false};
    std::atomic<uint64_t> errors_baseline_{0};
    std::atomic<uint64_t> last_act_send_ns_{0};
    std::atomic<uint64_t> last_primary_send_ns_{0};
    std::atomic<uint64_t> last_hedge_send_ns_{0};
    uint32_t last_downstream_cap_ = 0u;
    uint32_t upstream_peer_ip_ = 0u;
    bool has_downstream_failed_ = false;
    bool shutdown_sent_ = false;
    PpDownstreamFailedHeader last_downstream_failed_{};
    mutable std::mutex peer_mu_;
    PeerStageInfo upstream_peer_{};
    PeerStageInfo downstream_peer_{};
    std::vector<PeerStageInfo> downstream_chain_;
    uint64_t local_gpu_mem_used_bytes_ = 0;
    uint64_t local_gpu_mem_total_bytes_ = 0;

    socket_t listen_fd_ = kInvalidSocket;
    socket_t upstream_fd_ = kInvalidSocket;
    socket_t downstream_fd_ = kInvalidSocket;
    std::vector<socket_t> hedge_downstream_fds_;
    std::vector<socket_t> hedge_upstream_fds_;
    socket_t udp_rx_fd_ = kInvalidSocket;
    socket_t udp_tx_fd_ = kInvalidSocket;
    int udp_rx_port_ = 0;
    bool udp_fec_peer_ready_ = false;
    sockaddr_in udp_peer_addr_{};
    PpUdpFecReassembler udp_reassembler_{16u};
    PpSeqDedupRing act_dedup_{1024u};
    mutable std::mutex ws_states_mu_;
    std::unordered_map<socket_t, std::shared_ptr<ink::ws::WsConnState>> ws_states_;

    void ws_register(socket_t fd, bool is_client) {
        auto st = std::make_shared<ink::ws::WsConnState>();
        st->is_client = is_client;
        std::lock_guard<std::mutex> lk(ws_states_mu_);
        ws_states_[fd] = std::move(st);
    }

    void ws_unregister(socket_t fd) {
        std::lock_guard<std::mutex> lk(ws_states_mu_);
        ws_states_.erase(fd);
    }

    std::shared_ptr<ink::ws::WsConnState> ws_get(socket_t fd) const {
        std::lock_guard<std::mutex> lk(ws_states_mu_);
        auto it = ws_states_.find(fd);
        return (it != ws_states_.end()) ? it->second : nullptr;
    }

    bool ws_has_buffered_data(socket_t fd) const {
        if (!cfg_.ws_enabled || fd == kInvalidSocket) return false;
        auto st = ws_get(fd);
        return st && st->buffered_bytes() > 0u;
    }

    bool ws_client_upgrade(socket_t fd, const std::string& host, int port, int timeout_ms) {
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        auto send_fn = [&](const void* buf, size_t n) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_send_exact_timeout(fd, buf, n, rem);
        };
        auto recv_fn = [&](void* buf, size_t n) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_recv_exact_timeout(fd, buf, n, rem);
        };
        if (!ink::ws::client_handshake(send_fn, recv_fn, host, port, "/warplink/pp")) {
            return false;
        }
        ws_register(fd, true);
        return true;
    }

    bool ws_server_upgrade(socket_t fd, int timeout_ms) {
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        auto send_fn = [&](const void* buf, size_t n) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_send_exact_timeout(fd, buf, n, rem);
        };
        auto recv_fn = [&](void* buf, size_t n) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_recv_exact_timeout(fd, buf, n, rem);
        };
        if (!ink::ws::server_handshake(send_fn, recv_fn)) {
            return false;
        }
        ws_register(fd, false);
        return true;
    }

    ink::ws::PumpResult ws_pump_one_frame(socket_t fd, int timeout_ms) {
        auto st = ws_get(fd);
        if (!st) return ink::ws::PumpResult::Closed;
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        auto send_fn = [&](const void* p, size_t len) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_send_exact_timeout(fd, p, len, rem);
        };
        auto recv_fn = [&](void* p, size_t len) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_recv_exact_timeout(fd, p, len, rem);
        };
        return ink::ws::pump_one_frame(send_fn, recv_fn, *st);
    }

    bool ws_primary_has_pending_control_frame(bool& closed_out) {
        closed_out = false;
        if (upstream_fd_ == kInvalidSocket) return false;
        auto st = ws_get(upstream_fd_);
        if (!st) return false;
        while (st->buffered_bytes() < sizeof(PpFrameHeader) && wait_fd(upstream_fd_, false, 0)) {
            const auto pr = ws_pump_one_frame(upstream_fd_, cfg_.timeout_ms);
            if (pr == ink::ws::PumpResult::Closed) {
                closed_out = true;
                return false;
            }
        }
        if (st->buffered_bytes() < sizeof(PpFrameHeader)) return false;
        PpFrameHeader peek_fh{};
        std::memcpy(&peek_fh, st->buffered_data(), sizeof(peek_fh));
        if (peek_fh.magic != kPpMagic || peek_fh.version != kPpProtocolVersion) return false;
        return peek_fh.msg_type != static_cast<uint16_t>(PpMsgType::PP_MSG_ACTIVATIONS) &&
               peek_fh.msg_type != static_cast<uint16_t>(PpMsgType::PP_MSG_BATCH_ACTIVATIONS);
    }

    bool dedup_active() const {
        return !hedge_upstream_fds_.empty() || udp_rx_fd_ != kInvalidSocket;
    }

    static bool encode_tap_trailer(
        const PpTapBundle& taps, PpWireQuantMode qmode,
        std::vector<uint8_t>& out_buf, uint64_t& out_raw_bytes) {
        out_buf.clear();
        out_raw_bytes = 0ull;
        if (taps.empty() || taps.layer_ids.size() > kPpMaxTapLayers ||
            taps.num_rows == 0u || taps.hidden_dim == 0u) {
            return false;
        }
        const uint64_t total_rows = static_cast<uint64_t>(taps.layer_ids.size()) * static_cast<uint64_t>(taps.num_rows);
        const uint64_t total_elems = total_rows * static_cast<uint64_t>(taps.hidden_dim);
        if (taps.data.size() != static_cast<size_t>(total_elems)) return false;
        out_raw_bytes = total_elems * sizeof(uint16_t);
        std::vector<uint8_t> quant_data;
        pp_quantize_rows_u16(taps.data.data(), static_cast<size_t>(total_rows), taps.hidden_dim,
                             taps.is_fp16, qmode, quant_data);
        PpTapTrailerHeader th{};
        th.num_taps = static_cast<uint16_t>(taps.layer_ids.size());
        th.num_rows = taps.num_rows;
        th.hidden_dim = taps.hidden_dim;
        th.flags = (taps.is_fp16 ? kPpActFlagFp16 : 0u) | pp_act_flags_for_wire_quant(qmode);
        const size_t ids_bytes = taps.layer_ids.size() * sizeof(uint16_t);
        const uint64_t total_wire = sizeof(th) + static_cast<uint64_t>(ids_bytes) + static_cast<uint64_t>(quant_data.size());
        if (total_wire > kPpMaxPayloadBytes) return false;
        out_buf.resize(static_cast<size_t>(total_wire));
        size_t off = 0u;
        std::memcpy(out_buf.data() + off, &th, sizeof(th));
        off += sizeof(th);
        std::memcpy(out_buf.data() + off, taps.layer_ids.data(), ids_bytes);
        off += ids_bytes;
        if (!quant_data.empty()) {
            std::memcpy(out_buf.data() + off, quant_data.data(), quant_data.size());
        }
        return true;
    }

    bool recv_and_decode_tap_trailer(socket_t fd, size_t trailer_bytes, int timeout_ms, PpTapBundle* out_taps) {
        if (trailer_bytes < sizeof(PpTapTrailerHeader) || trailer_bytes > kPpMaxPayloadBytes) return false;
        std::vector<uint8_t> raw(trailer_bytes);
        if (!recv_exact_timeout(fd, raw.data(), trailer_bytes, timeout_ms)) return false;
        PpTapTrailerHeader th{};
        std::memcpy(&th, raw.data(), sizeof(th));
        if (th.num_taps == 0u || th.num_taps > kPpMaxTapLayers ||
            th.num_rows == 0u || th.hidden_dim == 0u) {
            return false;
        }
        const size_t ids_bytes = static_cast<size_t>(th.num_taps) * sizeof(uint16_t);
        if (trailer_bytes < sizeof(th) + ids_bytes) return false;
        const PpWireQuantMode qmode = pp_wire_quant_from_act_flags(th.flags);
        const uint64_t total_rows = static_cast<uint64_t>(th.num_taps) * static_cast<uint64_t>(th.num_rows);
        const uint64_t row_bytes = static_cast<uint64_t>(pp_wire_quant_row_bytes(th.hidden_dim, qmode));
        if (row_bytes == 0u || total_rows > kPpMaxPayloadBytes / row_bytes) return false;
        const uint64_t expected_data = total_rows * row_bytes;
        if (trailer_bytes - sizeof(th) - ids_bytes != expected_data) return false;
        if (!out_taps) return true;
        out_taps->num_rows = th.num_rows;
        out_taps->hidden_dim = th.hidden_dim;
        out_taps->is_fp16 = (th.flags & kPpActFlagFp16) != 0u;
        out_taps->layer_ids.resize(th.num_taps);
        std::memcpy(out_taps->layer_ids.data(), raw.data() + sizeof(th), ids_bytes);
        out_taps->data.resize(static_cast<size_t>(total_rows * static_cast<uint64_t>(th.hidden_dim)));
        return pp_dequantize_rows_u16(
            raw.data() + sizeof(th) + ids_bytes, static_cast<size_t>(expected_data),
            static_cast<size_t>(total_rows), th.hidden_dim, out_taps->is_fp16, qmode, out_taps->data.data());
    }

    static bool decode_activation_payload(
        const uint8_t* raw, size_t raw_len,
        PpActivationHeader& ah, PpSamplingParams& sp, std::vector<uint16_t>& buf,
        std::vector<uint16_t>& out_tap_layer_ids) {
        out_tap_layer_ids.clear();
        if (!raw || raw_len < sizeof(PpActivationHeader)) return false;
        std::memcpy(&ah, raw, sizeof(ah));
        const bool tail_sample = (ah.flags & kPpActFlagTailSample) != 0u;
        if (tail_sample && (ah.flags & kPpActFlagWantLogits) != 0u) return false;
        const uint64_t sample_bytes = tail_sample ? sizeof(PpSamplingParams) : 0ull;
        if (raw_len < sizeof(PpActivationHeader) + sample_bytes) return false;
        size_t off = sizeof(PpActivationHeader);
        if (tail_sample) {
            std::memcpy(&sp, raw + off, sizeof(sp));
            off += sizeof(sp);
        }
        if ((ah.flags & kPpActFlagWantTaps) != 0u) {
            if (raw_len - off < sizeof(PpTapRequestHeader)) return false;
            PpTapRequestHeader th{};
            std::memcpy(&th, raw + off, sizeof(th));
            off += sizeof(th);
            if (th.num_taps == 0u || th.num_taps > kPpMaxTapLayers) return false;
            const size_t ids_bytes = static_cast<size_t>(th.num_taps) * sizeof(uint16_t);
            if (raw_len - off < ids_bytes) return false;
            out_tap_layer_ids.resize(th.num_taps);
            std::memcpy(out_tap_layer_ids.data(), raw + off, ids_bytes);
            off += ids_bytes;
        }
        const uint64_t num_rows = (uint64_t)std::max(0, ah.T) * (uint64_t)ah.num_streams;
        const PpWireQuantMode qmode = pp_wire_quant_from_act_flags(ah.flags);
        const uint64_t expected = num_rows * static_cast<uint64_t>(pp_wire_quant_row_bytes(ah.hidden_dim, qmode));
        if (raw_len - off != expected) return false;
        buf.resize(static_cast<size_t>(num_rows * (uint64_t)ah.hidden_dim));
        if (expected == 0u) return true;
        if (qmode == PpWireQuantMode::None) {
            std::memcpy(buf.data(), raw + off, static_cast<size_t>(expected));
            return true;
        }
        const bool is_fp16 = (ah.flags & kPpActFlagFp16) != 0u;
        return pp_dequantize_rows_u16(raw + off, static_cast<size_t>(expected),
                                       static_cast<size_t>(num_rows), ah.hidden_dim, is_fp16, qmode, buf.data());
    }

    static bool decode_batch_activation_payload(
        const uint8_t* raw, size_t raw_len, PpBatchActivationMsg& out_msg) {
        out_msg.tap_layer_ids.clear();
        if (!raw || raw_len < sizeof(PpBatchActivationHeader)) return false;
        PpBatchActivationHeader bh{};
        std::memcpy(&bh, raw, sizeof(bh));
        if (bh.batch_size < 1 || bh.batch_size > kPpMaxBatchSize ||
            bh.num_streams == 0u || bh.hidden_dim == 0u) {
            return false;
        }
        const bool tail_sample = (bh.flags & kPpActFlagTailSample) != 0u;
        if (tail_sample && (bh.flags & kPpActFlagWantLogits) != 0u) return false;
        const uint64_t meta_bytes = (uint64_t)bh.batch_size * 2ull * sizeof(int32_t);
        const uint64_t sample_bytes = tail_sample ? ((uint64_t)bh.batch_size * sizeof(PpSamplingParams)) : 0ull;
        if (raw_len - sizeof(PpBatchActivationHeader) < meta_bytes + sample_bytes) return false;
        size_t off = sizeof(PpBatchActivationHeader);
        const size_t idx_bytes = (size_t)bh.batch_size * sizeof(int32_t);
        out_msg.hdr = bh;
        out_msg.slot_ids.resize((size_t)bh.batch_size);
        out_msg.positions.resize((size_t)bh.batch_size);
        std::memcpy(out_msg.slot_ids.data(), raw + off, idx_bytes);
        off += idx_bytes;
        std::memcpy(out_msg.positions.data(), raw + off, idx_bytes);
        off += idx_bytes;
        if (tail_sample) {
            out_msg.sample_params.resize((size_t)bh.batch_size);
            std::memcpy(out_msg.sample_params.data(), raw + off, static_cast<size_t>(sample_bytes));
            off += static_cast<size_t>(sample_bytes);
        } else {
            out_msg.sample_params.clear();
        }
        if ((bh.flags & kPpActFlagWantTaps) != 0u) {
            if (raw_len - off < sizeof(PpTapRequestHeader)) return false;
            PpTapRequestHeader th{};
            std::memcpy(&th, raw + off, sizeof(th));
            off += sizeof(th);
            if (th.num_taps == 0u || th.num_taps > kPpMaxTapLayers) return false;
            const size_t ids_bytes = static_cast<size_t>(th.num_taps) * sizeof(uint16_t);
            if (raw_len - off < ids_bytes) return false;
            out_msg.tap_layer_ids.resize(th.num_taps);
            std::memcpy(out_msg.tap_layer_ids.data(), raw + off, ids_bytes);
            off += ids_bytes;
        }
        const PpWireQuantMode qmode = pp_wire_quant_from_act_flags(bh.flags);
        const uint64_t row_bytes = static_cast<uint64_t>(pp_wire_quant_row_bytes(bh.hidden_dim, qmode));
        const uint64_t max_act_bytes = kPpMaxPayloadBytes - static_cast<uint64_t>(off);
        const uint64_t b_streams = (uint64_t)bh.batch_size * (uint64_t)bh.num_streams;
        if (row_bytes == 0u || b_streams > max_act_bytes / row_bytes) return false;
        const uint64_t act_elems = b_streams * (uint64_t)bh.hidden_dim;
        const uint64_t act_bytes = b_streams * row_bytes;
        if (raw_len - off != act_bytes) return false;
        out_msg.data.resize(static_cast<size_t>(act_elems));
        if (qmode == PpWireQuantMode::None) {
            std::memcpy(out_msg.data.data(), raw + off, static_cast<size_t>(act_bytes));
            return true;
        }
        const bool is_fp16 = (bh.flags & kPpActFlagFp16) != 0u;
        return pp_dequantize_rows_u16(raw + off, static_cast<size_t>(act_bytes),
                                       static_cast<size_t>(b_streams), bh.hidden_dim, is_fp16, qmode, out_msg.data.data());
    }

    static void set_udp_nonblock(socket_t fd) {
#ifdef _WIN32
        u_long nb = 1;
        ::ioctlsocket(fd, FIONBIO, &nb);
#else
        int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
#endif
    }

    bool bind_udp_receiver(int desired_port) {
        if (udp_rx_fd_ != kInvalidSocket) {
            ink::win32::close_socket(udp_rx_fd_);
            udp_rx_fd_ = kInvalidSocket;
            udp_rx_port_ = 0;
        }
        socket_t fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd == kInvalidSocket) return false;
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(std::max(0, desired_port)));
        if (cfg_.listen_host.empty() || cfg_.listen_host == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, cfg_.listen_host.c_str(), &addr.sin_addr) != 1) {
            ink::win32::close_socket(fd);
            return false;
        }
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ink::win32::close_socket(fd);
            return false;
        }
        socklen_t len = sizeof(addr);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            ink::win32::close_socket(fd);
            return false;
        }
        set_udp_nonblock(fd);
        udp_rx_fd_ = fd;
        udp_rx_port_ = static_cast<int>(ntohs(addr.sin_port));
        return true;
    }

    bool init_udp_sender(const std::string& host, int port) {
        if (udp_tx_fd_ != kInvalidSocket) {
            ink::win32::close_socket(udp_tx_fd_);
            udp_tx_fd_ = kInvalidSocket;
        }
        udp_fec_peer_ready_ = false;
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_DGRAM;
        addrinfo* res = nullptr;
        const std::string port_s = std::to_string(port);
        if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
            return false;
        }
        socket_t fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd == kInvalidSocket) {
            ::freeaddrinfo(res);
            return false;
        }
        set_udp_nonblock(fd);
        std::memcpy(&udp_peer_addr_, res->ai_addr, sizeof(sockaddr_in));
        ::freeaddrinfo(res);
        udp_tx_fd_ = fd;
        udp_fec_peer_ready_ = true;
        return true;
    }

    bool send_udp_fec_frame(uint64_t frame_seq, uint16_t msg_type, const void* payload, size_t payload_bytes) {
        if (udp_tx_fd_ == kInvalidSocket || !udp_fec_peer_ready_) return false;
        std::vector<std::vector<uint8_t>> pkts;
        if (!pp_udp_fec_encode(frame_seq, msg_type, payload, payload_bytes, pkts)) return false;
        for (const auto& pkt : pkts) {
            (void)::sendto(udp_tx_fd_, reinterpret_cast<const char*>(pkt.data()),
                           static_cast<int>(pkt.size()), 0,
                           reinterpret_cast<const sockaddr*>(&udp_peer_addr_), sizeof(udp_peer_addr_));
        }
        return true;
    }

    bool drain_udp_fec_once(PpUdpFecFrame& out_frame, bool& out_recovered) {
        if (udp_rx_fd_ == kInvalidSocket || upstream_fd_ == kInvalidSocket) return false;
        uint8_t buf[sizeof(PpUdpFecShardHeader) + kPpUdpFecShardBytes + 64u];
        while (true) {
            sockaddr_in from{};
            socklen_t from_len = sizeof(from);
            const auto r = ::recvfrom(udp_rx_fd_, reinterpret_cast<char*>(buf), sizeof(buf), 0,
                                      reinterpret_cast<sockaddr*>(&from), &from_len);
            if (r <= 0) return false;
            if (upstream_peer_ip_ != 0u && from.sin_addr.s_addr != upstream_peer_ip_) {
                continue;
            }
            if (udp_reassembler_.ingest_packet(buf, static_cast<size_t>(r), out_frame, out_recovered)) {
                return true;
            }
        }
    }

    void promote_hedge_downstream(socket_t hfd) {
        if (downstream_fd_ != kInvalidSocket) {
            ink::win32::close_socket(downstream_fd_);
        }
        downstream_fd_ = hfd;
        for (auto it = hedge_downstream_fds_.begin(); it != hedge_downstream_fds_.end(); ++it) {
            if (*it == hfd) {
                hedge_downstream_fds_.erase(it);
                break;
            }
        }
    }

    bool promote_hedge_upstream_on_primary_eof() {
        if (hedge_upstream_fds_.empty()) return false;
        if (upstream_fd_ != kInvalidSocket) {
            ws_unregister(upstream_fd_);
            ink::win32::close_socket(upstream_fd_);
        }
        upstream_fd_ = hedge_upstream_fds_.front();
        hedge_upstream_fds_.erase(hedge_upstream_fds_.begin());
        sockaddr_in paddr{};
        socklen_t plen = sizeof(paddr);
        if (::getpeername(upstream_fd_, reinterpret_cast<sockaddr*>(&paddr), &plen) == 0) {
            upstream_peer_ip_ = paddr.sin_addr.s_addr;
        }
        return true;
    }

    void connect_hedge_peers_best_effort(uint32_t local_cap, int connect_tmo_ms) {
        for (auto& hfd : hedge_downstream_fds_) {
            if (hfd != kInvalidSocket) {
                ws_unregister(hfd);
                ink::win32::close_socket(hfd);
            }
        }
        hedge_downstream_fds_.clear();
        const int tmo = std::max(50, connect_tmo_ms);
        for (const auto& ep : cfg_.hedge_peers) {
            if (ep.host.empty() || ep.port <= 0) continue;
            socket_t fd = try_connect_once(ep.host, ep.port);
            if (fd == kInvalidSocket) continue;
            set_socket_opts(fd);
            if (cfg_.ws_enabled && !ws_client_upgrade(fd, ep.host, ep.port, tmo)) {
                ink::win32::close_socket(fd);
                continue;
            }
            const uint32_t hcap = local_cap | kPpFrameCapHedgePath;
            PpFrameHeader fh{};
            PpHandshakeAck ack{};
            if (!send_frame_with_reserved(fd, PpMsgType::PP_MSG_HANDSHAKE, &local_info_, sizeof(local_info_), tmo, hcap) ||
                !recv_exact_timeout(fd, &fh, sizeof(fh), tmo) ||
                fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
                fh.msg_type != static_cast<uint16_t>(PpMsgType::PP_MSG_HANDSHAKE_ACK) ||
                fh.payload_bytes < sizeof(PpHandshakeAck) ||
                !recv_exact_timeout(fd, &ack, sizeof(ack), tmo) ||
                ack.status != static_cast<uint32_t>(PpHandshakeStatus::Ok)) {
                ws_unregister(fd);
                ink::win32::close_socket(fd);
                continue;
            }
            const size_t extra = fh.payload_bytes - sizeof(PpHandshakeAck);
            if (extra > 0u) {
                std::vector<uint8_t> drain(extra);
                if (!recv_exact_timeout(fd, drain.data(), extra, tmo)) {
                    ws_unregister(fd);
                    ink::win32::close_socket(fd);
                    continue;
                }
            }
            hedge_downstream_fds_.push_back(fd);
        }
    }

    void accept_hedge_upstream_once() {
        if (listen_fd_ == kInvalidSocket) return;
        socket_t fd = ::accept(listen_fd_, nullptr, nullptr);
        if (fd == kInvalidSocket) return;
        set_socket_opts(fd);
        if (cfg_.ws_enabled && !ws_server_upgrade(fd, cfg_.timeout_ms)) {
            ink::win32::close_socket(fd);
            return;
        }
        PpFrameHeader fh{};
        PpHandshakeInfo up_hs{};
        if (!recv_exact_timeout(fd, &fh, sizeof(fh), cfg_.timeout_ms) ||
            fh.magic != kPpMagic || fh.version != kPpProtocolVersion ||
            fh.msg_type != static_cast<uint16_t>(PpMsgType::PP_MSG_HANDSHAKE) ||
            fh.payload_bytes != sizeof(PpHandshakeInfo) ||
            (fh.reserved & kPpFrameCapHedgePath) == 0u ||
            !recv_exact_timeout(fd, &up_hs, sizeof(up_hs), cfg_.timeout_ms)) {
            ws_unregister(fd);
            ink::win32::close_socket(fd);
            return;
        }
        PpHandshakeInfo local_copy{};
        {
            std::lock_guard<std::mutex> lk(peer_mu_);
            local_copy = local_info_;
        }
        const PpHandshakeStatus st = validate_pp_adjacent_handshake(up_hs, local_copy);
        PpHandshakeAck ack{};
        ack.status = static_cast<uint32_t>(st);
        ack.peer_layer_start = local_copy.layer_start;
        ack.peer_layer_end = local_copy.layer_end;
        ack.peer_stage_rank = local_copy.stage_rank;
        ack.peer_free_mem_bytes = local_copy.free_mem_bytes;
        ack.peer_bw_gbps = local_copy.bw_gbps;
        ack.reserved = local_copy.flags;
        const uint32_t ack_cap = static_cast<uint32_t>(upstream_wire_quant_.load(std::memory_order_acquire)) & kPpFrameCapWireQuantMask;
        if (!send_frame_with_reserved(fd, PpMsgType::PP_MSG_HANDSHAKE_ACK, &ack, sizeof(ack), cfg_.timeout_ms, ack_cap) ||
            st != PpHandshakeStatus::Ok) {
            ws_unregister(fd);
            ink::win32::close_socket(fd);
            return;
        }
        hedge_upstream_fds_.push_back(fd);
    }

    void remove_hedge_upstream_fd(socket_t fd) {
        for (auto it = hedge_upstream_fds_.begin(); it != hedge_upstream_fds_.end(); ++it) {
            if (*it == fd) {
                ws_unregister(*it);
                ink::win32::close_socket(*it);
                hedge_upstream_fds_.erase(it);
                return;
            }
        }
    }

    static bool tcp_has_pending_control_frame(socket_t fd) {
        if (fd == kInvalidSocket) return false;
        PpFrameHeader peek_fh{};
        const auto n = ::recv(fd, reinterpret_cast<char*>(&peek_fh), sizeof(peek_fh), MSG_PEEK);
        if (n < static_cast<decltype(n)>(sizeof(peek_fh))) return false;
        if (peek_fh.magic != kPpMagic || peek_fh.version != kPpProtocolVersion) return false;
        return peek_fh.msg_type != static_cast<uint16_t>(PpMsgType::PP_MSG_ACTIVATIONS) &&
               peek_fh.msg_type != static_cast<uint16_t>(PpMsgType::PP_MSG_BATCH_ACTIVATIONS);
    }

    bool poll_upstream_sources(int timeout_ms, socket_t& ready_fd, bool& from_hedge, bool& from_udp, bool& from_listen) {
        ready_fd = kInvalidSocket;
        from_hedge = false;
        from_udp = false;
        from_listen = false;
        const bool has_deadline = (timeout_ms >= 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));

        for (;;) {
            if (cfg_.ws_enabled) {
                bool primary_closed = false;
                if (ws_primary_has_pending_control_frame(primary_closed) || primary_closed) {
                    ready_fd = upstream_fd_;
                    return true;
                }
                for (socket_t hfd : hedge_upstream_fds_) {
                    if (ws_has_buffered_data(hfd)) {
                        ready_fd = hfd;
                        from_hedge = true;
                        return true;
                    }
                }
                if (ws_has_buffered_data(upstream_fd_)) {
                    ready_fd = upstream_fd_;
                    return true;
                }
            } else if (tcp_has_pending_control_frame(upstream_fd_)) {
                ready_fd = upstream_fd_;
                return true;
            }

            struct PollEntry {
                socket_t fd;
                int kind;
            };
            std::vector<PollEntry> entries;
            entries.reserve(3u + hedge_upstream_fds_.size());
            if (udp_rx_fd_ != kInvalidSocket) entries.push_back({udp_rx_fd_, 2});
            for (socket_t hfd : hedge_upstream_fds_) {
                if (hfd != kInvalidSocket) entries.push_back({hfd, 1});
            }
            if (upstream_fd_ != kInvalidSocket) entries.push_back({upstream_fd_, 0});
            if (listen_fd_ != kInvalidSocket) entries.push_back({listen_fd_, 3});
            if (entries.empty()) return false;

            int wait_ms = -1;
            if (has_deadline) {
                wait_ms = (timeout_ms == 0) ? 0 : remaining_ms(deadline);
                if (timeout_ms > 0 && wait_ms <= 0) return false;
            }

            socket_t cand_fd = kInvalidSocket;
            int cand_kind = -1;
#ifdef _WIN32
            std::vector<WSAPOLLFD> pfds(entries.size());
            for (size_t i = 0; i < entries.size(); ++i) {
                pfds[i].fd = entries[i].fd;
                pfds[i].events = POLLRDNORM;
                pfds[i].revents = 0;
            }
            int r = ::WSAPoll(pfds.data(), static_cast<ULONG>(pfds.size()), wait_ms);
            if (r <= 0) return false;
            for (size_t i = 0; i < entries.size(); ++i) {
                if ((pfds[i].revents & (POLLRDNORM | POLLHUP | POLLERR)) != 0) {
                    cand_fd = entries[i].fd;
                    cand_kind = entries[i].kind;
                    break;
                }
            }
#else
            std::vector<pollfd> pfds(entries.size());
            for (size_t i = 0; i < entries.size(); ++i) {
                pfds[i].fd = entries[i].fd;
                pfds[i].events = POLLIN;
                pfds[i].revents = 0;
            }
            int r = 0;
            for (;;) {
                r = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), wait_ms);
                if (r < 0 && errno == EINTR) continue;
                break;
            }
            if (r <= 0) return false;
            for (size_t i = 0; i < entries.size(); ++i) {
                if ((pfds[i].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0) {
                    cand_fd = entries[i].fd;
                    cand_kind = entries[i].kind;
                    break;
                }
            }
#endif
            if (cand_fd == kInvalidSocket) return false;
            if (cfg_.ws_enabled && (cand_kind == 0 || cand_kind == 1)) {
                const auto pr = ws_pump_one_frame(cand_fd, cfg_.timeout_ms);
                if (pr == ink::ws::PumpResult::ControlOnly) {
                    if (timeout_ms == 0) return false;
                    continue;
                }
            }
            ready_fd = cand_fd;
            from_hedge = (cand_kind == 1);
            from_udp = (cand_kind == 2);
            from_listen = (cand_kind == 3);
            return true;
        }
    }

    uint64_t peer_downstream_free_mem_ = 0;
    float peer_downstream_bw_gbps_ = 0.0f;
    uint64_t peer_upstream_free_mem_ = 0;
    float peer_upstream_bw_gbps_ = 0.0f;

    bool capture_downstream_failed_frame(const PpFrameHeader& fh) {
        if (fh.payload_bytes != sizeof(PpDownstreamFailedHeader)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        PpDownstreamFailedHeader df{};
        if (!recv_exact_timeout(downstream_fd_, &df, sizeof(df), cfg_.timeout_ms)) {
            telemetry_.errors.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        last_downstream_failed_ = df;
        has_downstream_failed_ = true;
        return false;
    }

    void record_roundtrip_if_armed() {
        const uint64_t now_ns = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count());
        const uint64_t start_ns = last_act_send_ns_.exchange(0u, std::memory_order_relaxed);
        if (start_ns != 0u && now_ns >= start_ns) {
            telemetry_.record_rtt_ms(static_cast<double>(now_ns - start_ns) / 1e6);
        }
        const uint64_t p_ns = last_primary_send_ns_.exchange(0u, std::memory_order_relaxed);
        if (p_ns != 0u && now_ns >= p_ns) {
            telemetry_.record_primary_rtt_ms(static_cast<double>(now_ns - p_ns) / 1e6);
        }
        const uint64_t h_ns = last_hedge_send_ns_.exchange(0u, std::memory_order_relaxed);
        if (h_ns != 0u && now_ns >= h_ns) {
            telemetry_.record_hedge_rtt_ms(static_cast<double>(now_ns - h_ns) / 1e6);
        }
    }

    static std::string format_peer_endpoint(socket_t fd) {
        sockaddr_in addr{};
        socklen_t len = sizeof(addr);
        if (::getpeername(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) return {};
        char ip[INET_ADDRSTRLEN] = {0};
        if (!::inet_ntop(AF_INET, &addr.sin_addr, ip, sizeof(ip))) return {};
        return std::string(ip) + ":" + std::to_string(ntohs(addr.sin_port));
    }

    void close_upstream() {
        if (upstream_fd_ != kInvalidSocket) {
            ws_unregister(upstream_fd_);
            ink::win32::close_socket(upstream_fd_);
            upstream_fd_ = kInvalidSocket;
        }
    }

    void close_downstream() {
        if (downstream_fd_ != kInvalidSocket) {
            ws_unregister(downstream_fd_);
            ink::win32::close_socket(downstream_fd_);
            downstream_fd_ = kInvalidSocket;
        }
    }

    static int remaining_ms(std::chrono::steady_clock::time_point deadline) {
        auto d = std::chrono::duration_cast<std::chrono::milliseconds>(
                     deadline - std::chrono::steady_clock::now())
                     .count();
        return (d > 0) ? (int)d : 0;
    }

    static void set_socket_opts(socket_t fd) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
#ifdef _WIN32
        u_long nb = 1;
        ::ioctlsocket(fd, FIONBIO, &nb);
#else
        int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) {
            (void)::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        }
#endif
    }

    static bool wait_fd(socket_t fd, bool for_write, int timeout_ms) {
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd = fd;
        pfd.events = for_write ? POLLWRNORM : POLLRDNORM;
        int r = ::WSAPoll(&pfd, 1, timeout_ms);
        return r > 0 && ((pfd.revents & (for_write ? POLLWRNORM : POLLRDNORM)) ||
                         (pfd.revents & (POLLHUP | POLLERR)));
#else
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = for_write ? POLLOUT : POLLIN;
        for (;;) {
            int r = ::poll(&pfd, 1, timeout_ms);
            if (r < 0 && errno == EINTR) continue;
            return r > 0 && ((pfd.revents & (for_write ? POLLOUT : POLLIN)) ||
                             (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)));
        }
#endif
    }

    static socket_t try_connect_once(const std::string& host, int port) {
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        const std::string port_s = std::to_string(port);
        if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
            return kInvalidSocket;
        }
        socket_t fd = kInvalidSocket;
        for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
            if (fd == kInvalidSocket) continue;
            if (::connect(fd, rp->ai_addr, (int)rp->ai_addrlen) == 0) {
                break;
            }
            ink::win32::close_socket(fd);
            fd = kInvalidSocket;
        }
        ::freeaddrinfo(res);
        return fd;
    }

    bool raw_send_exact_timeout(socket_t fd, const void* buf, size_t n, int timeout_ms) {
        const auto* p = static_cast<const uint8_t*>(buf);
        size_t sent = 0;
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        while (sent < n) {
#ifdef _WIN32
            int chunk = (int)std::min<size_t>(n - sent, 0x7FFFFFFFull);
            int r = ::send(fd, reinterpret_cast<const char*>(p + sent), chunk, flags);
            if (r < 0) {
                int err = WSAGetLastError();
                if (err == WSAEINTR) continue;
                if (err == WSAEWOULDBLOCK) {
                    int rem = has_deadline ? remaining_ms(deadline) : -1;
                    if (has_deadline && rem <= 0) return false;
                    if (!wait_fd(fd, true, rem)) return false;
                    continue;
                }
                return false;
            }
#else
            ssize_t r = ::send(fd, p + sent, n - sent, flags);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    int rem = has_deadline ? remaining_ms(deadline) : -1;
                    if (has_deadline && rem <= 0) return false;
                    if (!wait_fd(fd, true, rem)) return false;
                    continue;
                }
                return false;
            }
#endif
            if (r == 0) return false;
            sent += (size_t)r;
            telemetry_.bytes_sent.fetch_add((uint64_t)r, std::memory_order_relaxed);
        }
        return true;
    }

    bool raw_recv_exact_timeout(socket_t fd, void* buf, size_t n, int timeout_ms) {
        auto* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        while (got < n) {
#ifdef _WIN32
            int chunk = (int)std::min<size_t>(n - got, 0x7FFFFFFFull);
            int r = ::recv(fd, reinterpret_cast<char*>(p + got), chunk, 0);
            if (r < 0) {
                int err = WSAGetLastError();
                if (err == WSAEINTR) continue;
                if (err == WSAEWOULDBLOCK) {
                    int rem = has_deadline ? remaining_ms(deadline) : -1;
                    if (has_deadline && rem <= 0) return false;
                    if (!wait_fd(fd, false, rem)) return false;
                    continue;
                }
                return false;
            }
#else
            ssize_t r = ::recv(fd, p + got, n - got, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    int rem = has_deadline ? remaining_ms(deadline) : -1;
                    if (has_deadline && rem <= 0) return false;
                    if (!wait_fd(fd, false, rem)) return false;
                    continue;
                }
                return false;
            }
#endif
            if (r == 0) return false;
            got += (size_t)r;
            telemetry_.bytes_recv.fetch_add((uint64_t)r, std::memory_order_relaxed);
        }
        return true;
    }

    bool send_exact_timeout(socket_t fd, const void* buf, size_t n, int timeout_ms) {
        if (!cfg_.ws_enabled) {
            return raw_send_exact_timeout(fd, buf, n, timeout_ms);
        }
        auto st = ws_get(fd);
        if (!st) return false;
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        auto send_fn = [&](const void* p, size_t len) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_send_exact_timeout(fd, p, len, rem);
        };
        return ink::ws::send_binary_frame(send_fn, buf, n, *st);
    }

    bool recv_exact_timeout(socket_t fd, void* buf, size_t n, int timeout_ms) {
        if (!cfg_.ws_enabled) {
            return raw_recv_exact_timeout(fd, buf, n, timeout_ms);
        }
        auto st = ws_get(fd);
        if (!st) return false;
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
        auto send_fn = [&](const void* p, size_t len) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_send_exact_timeout(fd, p, len, rem);
        };
        auto recv_fn = [&](void* p, size_t len) {
            int rem = has_deadline ? remaining_ms(deadline) : -1;
            if (has_deadline && rem <= 0) return false;
            return raw_recv_exact_timeout(fd, p, len, rem);
        };
        return ink::ws::recv_binary_bytes(send_fn, recv_fn, buf, n, *st);
    }

    bool send_frame_with_reserved(socket_t fd, PpMsgType type, const void* payload, uint32_t payload_bytes, int timeout_ms, uint32_t reserved) {
        PpFrameHeader fh{};
        fh.magic = kPpMagic;
        fh.version = kPpProtocolVersion;
        fh.msg_type = (uint16_t)type;
        fh.payload_bytes = payload_bytes;
        fh.reserved = reserved;
        if (!send_exact_timeout(fd, &fh, sizeof(fh), timeout_ms)) return false;
        if (payload_bytes > 0 && payload) {
            if (!send_exact_timeout(fd, payload, payload_bytes, timeout_ms)) return false;
        }
        return true;
    }

    bool send_frame(socket_t fd, PpMsgType type, const void* payload, uint32_t payload_bytes, int timeout_ms) {
        return send_frame_with_reserved(fd, type, payload, payload_bytes, timeout_ms, 0u);
    }
};

}
