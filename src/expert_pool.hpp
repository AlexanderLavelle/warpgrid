#pragma once
#include "warplink_ws.hpp"
#include "win32_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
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

static constexpr uint32_t kExpertPoolMagic = 0x57474550u;
static constexpr uint16_t kExpertPoolProtocolVersion = 2u;
static constexpr int kExpertPoolDefaultDeadlineMs = 20;
static constexpr uint32_t kExpertPoolMaxTokens = 4096u;
static constexpr uint32_t kExpertPoolMaxTopK = 64u;
static constexpr uint32_t kExpertPoolMaxHiddenDim = 65536u;
static constexpr uint32_t kExpertPoolFlagStandby = 1u << 0;
static constexpr uint32_t kExpertPoolFlagWireQuantShift = 1u;
static constexpr uint32_t kExpertPoolFlagWireQuantMask = 0x3u << 1;
static constexpr uint32_t kExpertPoolFlagUdpFec = 1u << 3;
static constexpr uint32_t kExpertPoolFlagHedgeDedup = 1u << 4;
static constexpr uint32_t kExpertPoolRpcOpEval = 0u;
static constexpr uint32_t kExpertPoolRpcOpAssignLayers = 1u;
static constexpr uint32_t kExpertPoolRpcOpcodeMask = 0xFFu;
static constexpr uint32_t kExpertPoolRpcFlagWireQuantInt8 = 1u << 8;
static constexpr uint32_t kExpertPoolRpcFlagWireQuantFp8 = 1u << 9;
static constexpr uint32_t kExpertPoolRpcFlagHedgePath = 1u << 10;
static constexpr uint32_t kExpertPoolRpcSessionShift = 16u;
static constexpr uint32_t kExpertPoolRespFlagWireQuantInt8 = 1u << 0;
static constexpr uint32_t kExpertPoolRespFlagWireQuantFp8 = 1u << 1;
static constexpr uint32_t kExpertPoolDegradedTimeoutThreshold = 3u;

static constexpr uint32_t kEpUdpFecMagic = 0x57474546u;
static constexpr uint16_t kEpUdpFecShardBytes = 1200u;
static constexpr uint16_t kEpUdpFecMaxDataShards = 32u;
static constexpr uint32_t kEpUdpFecDefaultMaxPayloadBytes = 32768u;
static constexpr int kEpUdpFecDefaultPortOffset = 100;
static constexpr uint16_t kEpUdpFecMsgRequest = 1u;
static constexpr uint16_t kEpUdpFecMsgResponse = 2u;

enum class EpWireQuantMode : uint8_t {
    None = 0,
    Int8 = 1,
    Fp8E4M3 = 2,
};

inline bool parse_ep_wire_quant_mode(const std::string& s, EpWireQuantMode& out) {
    if (s == "none") {
        out = EpWireQuantMode::None;
        return true;
    }
    if (s == "int8") {
        out = EpWireQuantMode::Int8;
        return true;
    }
    if (s == "fp8" || s == "fp8_e4m3") {
        out = EpWireQuantMode::Fp8E4M3;
        return true;
    }
    return false;
}

inline const char* ep_wire_quant_mode_name(EpWireQuantMode m) {
    switch (m) {
        case EpWireQuantMode::Int8: return "int8";
        case EpWireQuantMode::Fp8E4M3: return "fp8";
        default: return "none";
    }
}

inline EpWireQuantMode ep_wire_quant_from_handshake_flags(uint32_t flags) {
    switch ((flags & kExpertPoolFlagWireQuantMask) >> kExpertPoolFlagWireQuantShift) {
        case 1u: return EpWireQuantMode::Int8;
        case 2u: return EpWireQuantMode::Fp8E4M3;
        default: return EpWireQuantMode::None;
    }
}

inline uint32_t ep_handshake_flags_for_wire_quant(EpWireQuantMode m) {
    return (static_cast<uint32_t>(m) & 0x3u) << kExpertPoolFlagWireQuantShift;
}

inline EpWireQuantMode ep_wire_quant_from_rpc_flags(uint32_t opcode) {
    if ((opcode & kExpertPoolRpcFlagWireQuantFp8) != 0u) return EpWireQuantMode::Fp8E4M3;
    if ((opcode & kExpertPoolRpcFlagWireQuantInt8) != 0u) return EpWireQuantMode::Int8;
    return EpWireQuantMode::None;
}

inline uint32_t ep_rpc_flags_for_wire_quant(EpWireQuantMode m) {
    switch (m) {
        case EpWireQuantMode::Int8: return kExpertPoolRpcFlagWireQuantInt8;
        case EpWireQuantMode::Fp8E4M3: return kExpertPoolRpcFlagWireQuantFp8;
        default: return 0u;
    }
}

inline EpWireQuantMode ep_wire_quant_from_resp_flags(uint32_t reserved) {
    if ((reserved & kExpertPoolRespFlagWireQuantFp8) != 0u) return EpWireQuantMode::Fp8E4M3;
    if ((reserved & kExpertPoolRespFlagWireQuantInt8) != 0u) return EpWireQuantMode::Int8;
    return EpWireQuantMode::None;
}

inline uint32_t ep_resp_flags_for_wire_quant(EpWireQuantMode m) {
    switch (m) {
        case EpWireQuantMode::Int8: return kExpertPoolRespFlagWireQuantInt8;
        case EpWireQuantMode::Fp8E4M3: return kExpertPoolRespFlagWireQuantFp8;
        default: return 0u;
    }
}

inline EpWireQuantMode ep_negotiate_wire_quant(EpWireQuantMode local, EpWireQuantMode peer) {
    if (local == EpWireQuantMode::None || peer == EpWireQuantMode::None) {
        return EpWireQuantMode::None;
    }
    if (local == peer) return local;
    return EpWireQuantMode::Int8;
}

inline float ep_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t ep_f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float ep_fp8_e4m3_to_f32(uint8_t b) {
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

inline uint8_t ep_f32_to_fp8_e4m3(float x) {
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

inline size_t ep_wire_quant_row_bytes(uint32_t hidden_dim, EpWireQuantMode mode) {
    if (mode == EpWireQuantMode::None) {
        return static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
    }
    return sizeof(float) + static_cast<size_t>(hidden_dim);
}

inline void ep_quantize_rows_bf16(
    const uint16_t* src, size_t num_rows, uint32_t hidden_dim, EpWireQuantMode mode, std::vector<uint8_t>& out) {
    if (mode == EpWireQuantMode::None) {
        const size_t total = num_rows * static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
        out.resize(total);
        if (total > 0u) std::memcpy(out.data(), src, total);
        return;
    }
    const size_t row_bytes = sizeof(float) + static_cast<size_t>(hidden_dim);
    out.resize(num_rows * row_bytes);
    const float max_q = (mode == EpWireQuantMode::Int8) ? 127.0f : 448.0f;
    for (size_t r = 0; r < num_rows; ++r) {
        const uint16_t* row = src + r * static_cast<size_t>(hidden_dim);
        uint8_t* dst = out.data() + r * row_bytes;
        float max_abs = 0.0f;
        for (uint32_t j = 0; j < hidden_dim; ++j) {
            const float v = ep_bf16_to_f32(row[j]);
            if (std::isfinite(v)) {
                const float av = std::fabs(v);
                if (av > max_abs) max_abs = av;
            }
        }
        const float scale = (max_abs > 0.0f) ? (max_abs / max_q) : 0.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        std::memcpy(dst, &scale, sizeof(float));
        uint8_t* qdst = dst + sizeof(float);
        if (mode == EpWireQuantMode::Int8) {
            for (uint32_t j = 0; j < hidden_dim; ++j) {
                const float raw_v = ep_bf16_to_f32(row[j]);
                const float v = std::isfinite(raw_v) ? (raw_v * inv_scale) : 0.0f;
                const int qi = std::clamp(static_cast<int>(std::lrintf(v)), -127, 127);
                qdst[j] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            }
        } else {
            for (uint32_t j = 0; j < hidden_dim; ++j) {
                const float raw_v = ep_bf16_to_f32(row[j]);
                const float v = std::isfinite(raw_v) ? (raw_v * inv_scale) : 0.0f;
                qdst[j] = ep_f32_to_fp8_e4m3(v);
            }
        }
    }
}

inline bool ep_dequantize_rows_bf16(
    const uint8_t* src, size_t src_bytes, size_t num_rows, uint32_t hidden_dim, EpWireQuantMode mode, uint16_t* dst) {
    if (!src || !dst) return false;
    if (mode == EpWireQuantMode::None) {
        const size_t need = num_rows * static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
        if (src_bytes != need) return false;
        if (need > 0u) std::memcpy(dst, src, need);
        return true;
    }
    const size_t row_bytes = sizeof(float) + static_cast<size_t>(hidden_dim);
    if (src_bytes != num_rows * row_bytes) return false;
    for (size_t r = 0; r < num_rows; ++r) {
        const uint8_t* rsrc = src + r * row_bytes;
        uint16_t* rdst = dst + r * static_cast<size_t>(hidden_dim);
        float scale = 0.0f;
        std::memcpy(&scale, rsrc, sizeof(float));
        if (!std::isfinite(scale) || scale < 0.0f) scale = 0.0f;
        const uint8_t* qsrc = rsrc + sizeof(float);
        if (mode == EpWireQuantMode::Int8) {
            for (uint32_t j = 0; j < hidden_dim; ++j) {
                rdst[j] = ep_f32_to_bf16(static_cast<float>(static_cast<int8_t>(qsrc[j])) * scale);
            }
        } else {
            for (uint32_t j = 0; j < hidden_dim; ++j) {
                rdst[j] = ep_f32_to_bf16(ep_fp8_e4m3_to_f32(qsrc[j]) * scale);
            }
        }
    }
    return true;
}

struct EpUdpFecShardHeader {
    uint32_t magic = kEpUdpFecMagic;
    uint64_t frame_seq = 0;
    uint32_t total_payload_bytes = 0;
    uint16_t msg_type = 0;
    uint16_t shard_index = 0;
    uint16_t num_data_shards = 0;
    uint16_t shard_payload_bytes = 0;
    uint32_t payload_crc32 = 0;
};
static_assert(sizeof(EpUdpFecShardHeader) == 32, "EpUdpFecShardHeader must be 32 bytes");

inline uint32_t ep_crc32(const uint8_t* data, size_t len) {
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

inline bool ep_udp_fec_encode(
    uint64_t frame_seq, uint16_t msg_type, const void* payload, size_t payload_bytes,
    std::vector<std::vector<uint8_t>>& out_packets) {
    out_packets.clear();
    if (!payload || payload_bytes == 0u ||
        payload_bytes > static_cast<size_t>(kEpUdpFecMaxDataShards) * static_cast<size_t>(kEpUdpFecShardBytes)) {
        return false;
    }
    const auto* src = static_cast<const uint8_t*>(payload);
    const uint16_t k = static_cast<uint16_t>((payload_bytes + kEpUdpFecShardBytes - 1u) / kEpUdpFecShardBytes);
    const uint16_t shard_len = static_cast<uint16_t>((payload_bytes + k - 1u) / k);
    const uint32_t crc = ep_crc32(src, payload_bytes);

    out_packets.resize(static_cast<size_t>(k) + 1u);
    std::vector<uint8_t> parity(shard_len, 0u);
    for (uint16_t s = 0; s < k; ++s) {
        auto& pkt = out_packets[s];
        pkt.assign(sizeof(EpUdpFecShardHeader) + shard_len, 0u);
        EpUdpFecShardHeader hdr{};
        hdr.magic = kEpUdpFecMagic;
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
    ppkt.resize(sizeof(EpUdpFecShardHeader) + shard_len);
    EpUdpFecShardHeader phdr{};
    phdr.magic = kEpUdpFecMagic;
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

struct EpUdpFecFrame {
    uint64_t frame_seq = 0;
    uint16_t msg_type = 0;
    std::vector<uint8_t> payload;
};

class EpUdpFecReassembler {
public:
    explicit EpUdpFecReassembler(size_t max_inflight = 16u)
        : slots_(std::max<size_t>(1u, max_inflight)) {}

    bool ingest_packet(
        const uint8_t* pkt,
        size_t pkt_len,
        EpUdpFecFrame& out_frame,
        bool& out_recovered_via_parity,
        uint64_t sender_tag = 0u) {
        out_recovered_via_parity = false;
        if (!pkt || pkt_len < sizeof(EpUdpFecShardHeader)) return false;
        EpUdpFecShardHeader hdr{};
        std::memcpy(&hdr, pkt, sizeof(hdr));
        if (hdr.magic != kEpUdpFecMagic || hdr.num_data_shards == 0u ||
            hdr.num_data_shards > kEpUdpFecMaxDataShards ||
            hdr.shard_index > hdr.num_data_shards ||
            hdr.shard_payload_bytes == 0u ||
            hdr.shard_payload_bytes > kEpUdpFecShardBytes ||
            pkt_len != sizeof(EpUdpFecShardHeader) + hdr.shard_payload_bytes ||
            hdr.total_payload_bytes == 0u ||
            hdr.total_payload_bytes > static_cast<uint32_t>(hdr.num_data_shards) * static_cast<uint32_t>(hdr.shard_payload_bytes)) {
            return false;
        }

        Slot* slot = find_or_alloc_slot(hdr, sender_tag);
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
        if (ep_crc32(assembled.data(), assembled.size()) != slot->payload_crc32) {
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
        uint64_t sender_tag = 0;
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

    Slot* find_or_alloc_slot(const EpUdpFecShardHeader& hdr, uint64_t sender_tag) {
        Slot* victim = nullptr;
        for (auto& s : slots_) {
            if (s.active && s.sender_tag == sender_tag && s.frame_seq == hdr.frame_seq && s.msg_type == hdr.msg_type) {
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
        victim->sender_tag = sender_tag;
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

inline int effective_expert_pool_deadline_ms(int base_ms, int T) {
    const int clamped_base = std::max(1, base_ms);
    if (T <= 4) return clamped_base;
    const int extra = std::min(5000, (T + 1) / 2);
    return clamped_base + extra;
}

enum class ExpertPoolBackendId : uint16_t {
    Unknown = 0,
    Metal = 1,
    Cuda = 2,
    Rocm = 3,
    Cpu = 4,
};

inline const char* expert_pool_backend_name(uint16_t backend_id) {
    switch (static_cast<ExpertPoolBackendId>(backend_id)) {
        case ExpertPoolBackendId::Metal: return "metal";
        case ExpertPoolBackendId::Cuda: return "cuda";
        case ExpertPoolBackendId::Rocm: return "rocm";
        case ExpertPoolBackendId::Cpu: return "cpu";
        default: return "unknown";
    }
}

inline uint16_t expert_pool_backend_id_from_name(const std::string& name) {
    std::string low;
    low.reserve(name.size());
    for (char c : name) {
        if (c >= 'A' && c <= 'Z') low.push_back(static_cast<char>(c - 'A' + 'a'));
        else low.push_back(c);
    }
    if (low == "metal") return static_cast<uint16_t>(ExpertPoolBackendId::Metal);
    if (low == "cuda") return static_cast<uint16_t>(ExpertPoolBackendId::Cuda);
    if (low == "rocm" || low == "hip") return static_cast<uint16_t>(ExpertPoolBackendId::Rocm);
    if (low == "cpu") return static_cast<uint16_t>(ExpertPoolBackendId::Cpu);
    return static_cast<uint16_t>(ExpertPoolBackendId::Unknown);
}

enum class ExpertPoolNodeStatus : uint8_t {
    Online = 0,
    Degraded = 1,
    Offline = 2,
};

inline const char* expert_pool_node_status_name(ExpertPoolNodeStatus s) {
    switch (s) {
        case ExpertPoolNodeStatus::Online: return "online";
        case ExpertPoolNodeStatus::Degraded: return "degraded";
        case ExpertPoolNodeStatus::Offline: return "offline";
    }
    return "offline";
}

enum class ExpertPoolStatus : uint32_t {
    Ok = 0,
    InvalidRequest = 1,
    DigestMismatch = 2,
    LayerOutOfRange = 3,
    BackendError = 4,
};

struct ExpertPoolHandshake {
    uint32_t magic = kExpertPoolMagic;
    uint16_t protocol_version = kExpertPoolProtocolVersion;
    uint16_t backend_id = 0;
    uint64_t weight_digest_u64 = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_experts = 0;
    int32_t layer_start = 0;
    int32_t layer_end = 0;
    char quant_format[32] = {};
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    float bw_gbps = 0.0f;
    uint32_t flags = 0;
    uint32_t max_chunk = 0;
    uint32_t reserved3 = 0;
};
static_assert(sizeof(ExpertPoolHandshake) == 96, "ExpertPoolHandshake size mismatch");

struct ExpertPoolRpcRequestHeader {
    uint64_t request_seq = 0;
    int32_t layer_idx = 0;
    uint32_t T = 0;
    uint32_t K = 0;
    uint32_t opcode = 0;
    uint64_t weight_digest_tag = 0;
};
static_assert(sizeof(ExpertPoolRpcRequestHeader) == 32, "ExpertPoolRpcRequestHeader size mismatch");

struct ExpertPoolAssignLayersPayload {
    int32_t layer_start = 0;
    int32_t layer_end = -1;
};
static_assert(sizeof(ExpertPoolAssignLayersPayload) == 8, "ExpertPoolAssignLayersPayload size mismatch");

struct ExpertPoolRpcResponseHeader {
    uint64_t request_seq = 0;
    uint32_t status = 0;
    uint32_t T = 0;
    uint32_t hidden_dim = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(ExpertPoolRpcResponseHeader) == 24, "ExpertPoolRpcResponseHeader size mismatch");

struct ExpertPoolTelemetry {
    uint64_t remote_hits = 0;
    uint64_t local_fallbacks = 0;
    uint64_t timeouts = 0;
    uint64_t reconnects = 0;
    uint64_t late_replies_dropped = 0;
    double exposed_wait_ms_ema = 0.0;
};

struct ExpertPoolPeerTelemetry {
    std::string address;
    std::string role = "peer";
    uint16_t backend_id = 0;
    ExpertPoolNodeStatus status = ExpertPoolNodeStatus::Offline;
    int32_t layer_start = 0;
    int32_t layer_end = -1;
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    float bw_gbps = 0.0f;
    uint64_t remote_hits = 0;
    uint64_t local_fallbacks = 0;
    uint64_t timeouts = 0;
    uint64_t reconnects = 0;
    uint64_t late_replies_dropped = 0;
    double exposed_wait_ms_ema = 0.0;
};

struct ExpertPoolClusterTotals {
    uint32_t online_peers = 0;
    uint32_t degraded_peers = 0;
    uint32_t offline_peers = 0;
    uint32_t total_peers = 0;
    uint64_t cluster_gpu_mem_used_bytes = 0;
    uint64_t cluster_gpu_mem_total_bytes = 0;
    float cluster_bw_gbps = 0.0f;
    uint64_t remote_hits = 0;
    uint64_t local_fallbacks = 0;
    uint64_t timeouts = 0;
    uint64_t reconnects = 0;
    uint64_t late_replies_dropped = 0;
    double exposed_wait_ms_ema = 0.0;
    std::string wire_quant_mode = "none";
    uint64_t wire_bytes_raw = 0;
    uint64_t wire_bytes_sent = 0;
    uint64_t udp_fec_frames_sent = 0;
    uint64_t udp_fec_frames_recv = 0;
    uint64_t udp_fec_recoveries = 0;
    uint64_t udp_fec_tcp_fallbacks = 0;
    uint64_t hedge_sends = 0;
    uint64_t hedge_wins = 0;
    uint64_t hedge_dedup_drops = 0;
    double primary_rtt_ema_ms = 0.0;
    double hedge_rtt_ema_ms = 0.0;
};

struct ExpertPoolTelemetrySnapshot {
    ExpertPoolClusterTotals totals;
    std::vector<ExpertPoolPeerTelemetry> peers;
};

struct ExpertPoolCapacityNode {
    std::string id;
    double bw_gbps = 0.0;
    uint64_t free_mem_bytes = 0;
};

struct ExpertPoolLayerSplit {
    std::string id;
    int layer_start = 0;
    int layer_end = -1;
    int num_layers = 0;
};

inline std::vector<ExpertPoolLayerSplit> compute_proportional_expert_layer_splits(
    int num_moe_layers,
    uint64_t bytes_per_layer,
    const std::vector<ExpertPoolCapacityNode>& nodes) {
    const size_t n = nodes.size();
    std::vector<ExpertPoolLayerSplit> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i].id = nodes[i].id;
    }
    if (num_moe_layers <= 0 || n == 0) return out;

    std::vector<int> caps(n, num_moe_layers);
    int total_cap = 0;
    for (size_t i = 0; i < n; ++i) {
        if (bytes_per_layer > 0) {
            uint64_t max_l = nodes[i].free_mem_bytes / bytes_per_layer;
            caps[i] = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(num_moe_layers), max_l));
        }
        total_cap += caps[i];
    }
    int remaining = std::min(num_moe_layers, total_cap);
    if (remaining <= 0) return out;

    std::vector<double> weights(n, 0.0);
    bool any_bw = false;
    for (size_t i = 0; i < n; ++i) {
        if (caps[i] > 0 && nodes[i].bw_gbps > 0.0) any_bw = true;
    }
    for (size_t i = 0; i < n; ++i) {
        if (caps[i] <= 0) continue;
        if (any_bw) {
            weights[i] = std::max(0.0, nodes[i].bw_gbps);
        } else if (nodes[i].free_mem_bytes > 0) {
            weights[i] = static_cast<double>(nodes[i].free_mem_bytes);
        } else {
            weights[i] = 1.0;
        }
    }

    std::vector<int> assigned(n, 0);
    std::vector<bool> capped(n, false);
    for (size_t i = 0; i < n; ++i) {
        if (caps[i] <= 0) capped[i] = true;
    }

    while (remaining > 0) {
        double sum_w = 0.0;
        size_t active_cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!capped[i]) {
                sum_w += weights[i];
                ++active_cnt;
            }
        }
        if (active_cnt == 0) break;

        bool clamped_any = false;
        for (size_t i = 0; i < n; ++i) {
            if (capped[i]) continue;
            double share = (sum_w > 0.0)
                ? (static_cast<double>(remaining) * (weights[i] / sum_w))
                : (static_cast<double>(remaining) / static_cast<double>(active_cnt));
            int avail = caps[i] - assigned[i];
            if (share >= static_cast<double>(avail)) {
                assigned[i] = caps[i];
                remaining -= avail;
                capped[i] = true;
                clamped_any = true;
            }
        }
        if (clamped_any) continue;

        struct RemItem {
            size_t idx;
            double frac;
            double w;
        };
        std::vector<RemItem> rems;
        rems.reserve(active_cnt);
        int floor_sum = 0;
        for (size_t i = 0; i < n; ++i) {
            if (capped[i]) continue;
            double share = (sum_w > 0.0)
                ? (static_cast<double>(remaining) * (weights[i] / sum_w))
                : (static_cast<double>(remaining) / static_cast<double>(active_cnt));
            int fl = static_cast<int>(share);
            int avail = caps[i] - assigned[i];
            if (fl > avail) fl = avail;
            assigned[i] += fl;
            floor_sum += fl;
            rems.push_back(RemItem{i, share - static_cast<double>(fl), weights[i]});
        }
        remaining -= floor_sum;
        std::sort(rems.begin(), rems.end(), [](const RemItem& a, const RemItem& b) {
            if (a.frac != b.frac) return a.frac > b.frac;
            if (a.w != b.w) return a.w > b.w;
            return a.idx < b.idx;
        });
        for (const auto& item : rems) {
            if (remaining <= 0) break;
            if (assigned[item.idx] < caps[item.idx]) {
                assigned[item.idx] += 1;
                --remaining;
            }
        }
        break;
    }

    int cursor = 0;
    for (size_t i = 0; i < n; ++i) {
        out[i].num_layers = assigned[i];
        if (assigned[i] > 0) {
            out[i].layer_start = cursor;
            out[i].layer_end = cursor + assigned[i] - 1;
            cursor += assigned[i];
        } else {
            out[i].layer_start = 0;
            out[i].layer_end = -1;
        }
    }
    return out;
}

struct ExpertPoolPeerPlanInput {
    std::string id;
    double bw_gbps = 0.0;
    uint64_t free_mem_bytes = 0;
    bool pinned = false;
    int pinned_layer_start = 0;
    int pinned_layer_end = -1;
};

struct ExpertPoolClusterPlan {
    std::vector<bool> peer_owned_layers;
    std::vector<ExpertPoolLayerSplit> peer_splits;
    int primary_hot_layers = 0;
    int peer_total_layers = 0;
};

inline ExpertPoolClusterPlan compute_primary_first_expert_pool_splits(
    int num_layers,
    uint64_t bytes_per_layer,
    const ExpertPoolCapacityNode& primary,
    const std::vector<ExpertPoolPeerPlanInput>& peers) {
    ExpertPoolClusterPlan plan;
    if (num_layers <= 0) return plan;
    plan.peer_owned_layers.assign(static_cast<size_t>(num_layers), false);
    plan.peer_splits.resize(peers.size());
    for (size_t i = 0; i < peers.size(); ++i) {
        plan.peer_splits[i].id = peers[i].id;
        plan.peer_splits[i].layer_start = 0;
        plan.peer_splits[i].layer_end = -1;
        plan.peer_splits[i].num_layers = 0;
    }

    std::vector<size_t> standby_indices;
    std::vector<ExpertPoolCapacityNode> standby_nodes;
    for (size_t i = 0; i < peers.size(); ++i) {
        if (peers[i].pinned) {
            if (peers[i].pinned_layer_end >= peers[i].pinned_layer_start) {
                int ls = std::clamp(peers[i].pinned_layer_start, 0, num_layers - 1);
                int le = std::clamp(peers[i].pinned_layer_end, 0, num_layers - 1);
                if (le >= ls) {
                    plan.peer_splits[i].layer_start = ls;
                    plan.peer_splits[i].layer_end = le;
                    plan.peer_splits[i].num_layers = le - ls + 1;
                    for (int l = ls; l <= le; ++l) {
                        plan.peer_owned_layers[static_cast<size_t>(l)] = true;
                    }
                }
            }
        } else {
            standby_indices.push_back(i);
            standby_nodes.push_back(ExpertPoolCapacityNode{
                peers[i].id, peers[i].bw_gbps, peers[i].free_mem_bytes});
        }
    }

    std::vector<int> unassigned;
    unassigned.reserve(static_cast<size_t>(num_layers));
    for (int l = 0; l < num_layers; ++l) {
        if (!plan.peer_owned_layers[static_cast<size_t>(l)]) {
            unassigned.push_back(l);
        }
    }

    int primary_cap = num_layers;
    if (bytes_per_layer > 0) {
        uint64_t max_l = primary.free_mem_bytes / bytes_per_layer;
        primary_cap = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(num_layers), max_l));
    }
    const int primary_keep = std::min(static_cast<int>(unassigned.size()), std::max(0, primary_cap));
    const int overflow = static_cast<int>(unassigned.size()) - primary_keep;

    if (overflow > 0 && !standby_nodes.empty()) {
        auto rel_splits = compute_proportional_expert_layer_splits(overflow, bytes_per_layer, standby_nodes);
        std::vector<std::pair<int, int>> runs;
        for (int idx = primary_keep; idx < static_cast<int>(unassigned.size()); ++idx) {
            int l = unassigned[static_cast<size_t>(idx)];
            if (runs.empty() || l != runs.back().second + 1) {
                runs.emplace_back(l, l);
            } else {
                runs.back().second = l;
            }
        }
        std::vector<int> want_layers(standby_indices.size(), 0);
        std::vector<int> cap_layers(standby_indices.size(), num_layers);
        for (size_t s = 0; s < standby_indices.size(); ++s) {
            want_layers[s] = rel_splits[s].num_layers;
            if (bytes_per_layer > 0) {
                uint64_t ml = standby_nodes[s].free_mem_bytes / bytes_per_layer;
                cap_layers[s] = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(num_layers), ml));
            }
        }
        int leftover = 0;
        for (size_t s = 0; s < standby_indices.size(); ++s) {
            int want = want_layers[s] + leftover;
            leftover = 0;
            if (want > cap_layers[s]) {
                leftover = want - cap_layers[s];
                want = cap_layers[s];
            }
            if (want <= 0) continue;
            size_t best_run = runs.size();
            int best_len = 0;
            for (size_t r = 0; r < runs.size(); ++r) {
                int rlen = runs[r].second - runs[r].first + 1;
                if (rlen <= 0) continue;
                if (rlen >= want) {
                    best_run = r;
                    best_len = rlen;
                    break;
                }
                if (rlen > best_len) {
                    best_run = r;
                    best_len = rlen;
                }
            }
            if (best_run >= runs.size() || best_len <= 0) {
                leftover += want;
                continue;
            }
            int take = std::min(want, best_len);
            if (take < want) {
                leftover += (want - take);
            }
            int ls = runs[best_run].first;
            int le = ls + take - 1;
            runs[best_run].first = le + 1;
            size_t pi = standby_indices[s];
            plan.peer_splits[pi].layer_start = ls;
            plan.peer_splits[pi].layer_end = le;
            plan.peer_splits[pi].num_layers = take;
            for (int l = ls; l <= le; ++l) {
                plan.peer_owned_layers[static_cast<size_t>(l)] = true;
            }
        }
        for (auto& run : runs) {
            if (run.first > run.second) continue;
            for (size_t s = 0; s < standby_indices.size() && run.first <= run.second; ++s) {
                size_t pi = standby_indices[s];
                auto& sp = plan.peer_splits[pi];
                if (sp.num_layers <= 0 || sp.num_layers >= cap_layers[s]) continue;
                int spare = cap_layers[s] - sp.num_layers;
                int rlen = run.second - run.first + 1;
                if (sp.layer_end + 1 == run.first) {
                    int add = std::min(spare, rlen);
                    for (int l = run.first; l < run.first + add; ++l) {
                        plan.peer_owned_layers[static_cast<size_t>(l)] = true;
                    }
                    sp.layer_end += add;
                    sp.num_layers += add;
                    run.first += add;
                } else if (run.second + 1 == sp.layer_start) {
                    int add = std::min(spare, rlen);
                    for (int l = run.second - add + 1; l <= run.second; ++l) {
                        plan.peer_owned_layers[static_cast<size_t>(l)] = true;
                    }
                    sp.layer_start -= add;
                    sp.num_layers += add;
                    run.second -= add;
                }
            }
        }
    }

    int peer_cnt = 0;
    for (bool v : plan.peer_owned_layers) {
        if (v) ++peer_cnt;
    }
    plan.peer_total_layers = peer_cnt;
    plan.primary_hot_layers = num_layers - peer_cnt;
    return plan;
}

using ExpertPoolAssignFn = std::function<bool(int layer_start, int layer_end)>;

struct ExpertPoolServerConfig {
    std::string bind_host = "0.0.0.0";
    uint16_t port = 0;
    uint64_t weight_digest_u64 = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_experts = 0;
    int32_t layer_start = 0;
    int32_t layer_end = 0;
    std::string quant_format;
    uint16_t backend_id = 0;
    uint64_t gpu_mem_used_bytes = 0;
    uint64_t gpu_mem_total_bytes = 0;
    float bw_gbps = 0.0f;
    uint32_t max_chunk = 0;
    bool standby_mode = false;
    EpWireQuantMode wire_quant_mode = EpWireQuantMode::None;
    bool udp_fec_enabled = false;
    int udp_port_offset = kEpUdpFecDefaultPortOffset;
    uint32_t udp_fec_max_payload_bytes = kEpUdpFecDefaultMaxPayloadBytes;
    bool ws_enabled = false;
    ExpertPoolAssignFn assign_layers_fn;
    std::function<void(uint64_t& used_bytes, uint64_t& total_bytes)> gpu_mem_sampler;
};

struct ExpertPoolClientConfig {
    uint64_t weight_digest_u64 = 0;
    uint32_t hidden_dim = 0;
    uint32_t num_experts = 0;
    std::string quant_format;
    int default_deadline_ms = kExpertPoolDefaultDeadlineMs;
    int degraded_probe_ms = 5000;
    int connect_timeout_ms = 1000;
    int reconnect_initial_ms = 50;
    int reconnect_max_ms = 2000;
    EpWireQuantMode wire_quant_mode = EpWireQuantMode::None;
    bool udp_fec_enabled = false;
    int udp_port_offset = kEpUdpFecDefaultPortOffset;
    uint32_t udp_fec_max_payload_bytes = kEpUdpFecDefaultMaxPayloadBytes;
    int udp_fec_timeout_ms = 8;
    int udp_fec_drop_shard_mask_for_test = 0;
    bool ws_enabled = false;
    std::vector<std::string> hedge_peers;
};

using ExpertPoolEvalFn = std::function<bool(
    int layer_idx,
    int T,
    int K,
    const uint16_t* act_bf16,
    const int32_t* ids,
    const float* weights,
    uint16_t* out_bf16)>;

inline bool parse_expert_pool_layer_range(const std::string& spec, int& start_out, int& end_out) {
    if (spec.empty()) return false;
    auto parse_nonneg = [](const std::string& s, int& out) -> bool {
        if (s.empty()) return false;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
        }
        try {
            long long v = std::stoll(s);
            if (v < 0 || v > 100000) return false;
            out = static_cast<int>(v);
            return true;
        } catch (...) {
            return false;
        }
    };
    size_t dash = spec.find('-');
    if (dash == std::string::npos) {
        int v = 0;
        if (!parse_nonneg(spec, v)) return false;
        start_out = v;
        end_out = v;
        return true;
    }
    int a = 0, b = 0;
    if (!parse_nonneg(spec.substr(0, dash), a)) return false;
    if (!parse_nonneg(spec.substr(dash + 1), b)) return false;
    if (a > b) return false;
    start_out = a;
    end_out = b;
    return true;
}

inline uint64_t compute_expert_pool_weight_digest(
    const std::string& model_dir,
    int hidden_dim,
    int num_experts,
    const std::string& quant_format) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&h](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    auto mix_file = [&mix_bytes](const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return;
        char buf[4096];
        while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
            mix_bytes(buf, static_cast<size_t>(f.gcount()));
        }
    };
    uint32_t d = static_cast<uint32_t>(hidden_dim);
    uint32_t e = static_cast<uint32_t>(num_experts);
    mix_bytes(&d, sizeof(d));
    mix_bytes(&e, sizeof(e));
    mix_bytes(quant_format.data(), quant_format.size());
    if (!model_dir.empty()) {
        mix_file(model_dir + "/config.json");
        mix_file(model_dir + "/params.json");
        mix_file(model_dir + "/model.safetensors.index.json");
        mix_file(model_dir + "/consolidated.safetensors.index.json");
        std::error_code ec;
        std::vector<std::pair<std::string, std::string>> shard_paths;
        const std::filesystem::path base_path(model_dir);
        for (const auto& entry : std::filesystem::recursive_directory_iterator(base_path, ec)) {
            if (ec) break;
            if (!entry.is_regular_file(ec)) continue;
            auto p = entry.path();
            if (p.extension() == ".safetensors") {
                std::error_code rec;
                auto rel = std::filesystem::relative(p, base_path, rec);
                std::string rel_s = rec ? p.filename().string() : rel.generic_string();
                shard_paths.emplace_back(std::move(rel_s), p.string());
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());
        for (const auto& sp_pair : shard_paths) {
            const std::string& fname = sp_pair.first;
            const std::string& sp = sp_pair.second;
            mix_bytes(fname.data(), fname.size());
            std::ifstream sf(sp, std::ios::binary | std::ios::ate);
            if (!sf) continue;
            std::streamoff fsize = sf.tellg();
            if (fsize < 8) continue;
            uint64_t fsize_u64 = static_cast<uint64_t>(fsize);
            mix_bytes(&fsize_u64, sizeof(fsize_u64));
            sf.seekg(0, std::ios::beg);
            uint64_t hdr_len = 0;
            sf.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
            if (sf.gcount() != static_cast<std::streamsize>(sizeof(hdr_len))) continue;
            mix_bytes(&hdr_len, sizeof(hdr_len));
            const uint64_t max_hdr = std::min<uint64_t>(hdr_len, 16ULL * 1024ULL * 1024ULL);
            std::vector<char> chunk(65536);
            uint64_t hdr_rem = max_hdr;
            while (hdr_rem > 0) {
                size_t to_read = static_cast<size_t>(std::min<uint64_t>(hdr_rem, chunk.size()));
                sf.read(chunk.data(), static_cast<std::streamsize>(to_read));
                std::streamsize got = sf.gcount();
                if (got <= 0) break;
                mix_bytes(chunk.data(), static_cast<size_t>(got));
                hdr_rem -= static_cast<uint64_t>(got);
            }
            const uint64_t data_start = 8ULL + hdr_len;
            if (data_start < fsize_u64) {
                const uint64_t data_len = fsize_u64 - data_start;
                const uint64_t sample_offsets[3] = {
                    data_start,
                    data_start + data_len / 2ULL,
                    data_start + (data_len > chunk.size() ? data_len - chunk.size() : 0ULL)
                };
                for (uint64_t off : sample_offsets) {
                    if (off >= fsize_u64) continue;
                    size_t to_read = static_cast<size_t>(std::min<uint64_t>(fsize_u64 - off, chunk.size()));
                    sf.clear();
                    sf.seekg(static_cast<std::streamoff>(off), std::ios::beg);
                    sf.read(chunk.data(), static_cast<std::streamsize>(to_read));
                    if (sf.gcount() > 0) {
                        mix_bytes(chunk.data(), static_cast<size_t>(sf.gcount()));
                    }
                }
            }
        }
    }
    return h == 0u ? 1u : h;
}

namespace expert_pool_detail {

inline void set_socket_opts(socket_t fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
}

inline void shutdown_only(socket_t fd) {
    if (fd == kInvalidSocket) return;
#ifdef _WIN32
    ::shutdown(fd, SD_BOTH);
#else
    ::shutdown(fd, SHUT_RDWR);
#endif
}

inline void shutdown_and_close(socket_t fd) {
    if (fd == kInvalidSocket) return;
    shutdown_only(fd);
    ink::win32::close_socket(fd);
}

inline bool parse_host_port(const std::string& host_port, std::string& host_out, uint16_t& port_out) {
    if (host_port.empty()) return false;
    std::string h;
    std::string p_str;
    if (host_port.front() == '[') {
        size_t rb = host_port.find(']');
        if (rb == std::string::npos || rb + 2 > host_port.size() || host_port[rb + 1] != ':') return false;
        h = host_port.substr(1, rb - 1);
        p_str = host_port.substr(rb + 2);
    } else {
        size_t colon = host_port.rfind(':');
        if (colon == std::string::npos) return false;
        h = host_port.substr(0, colon);
        p_str = host_port.substr(colon + 1);
    }
    if (h.empty() || p_str.empty()) return false;
    for (char c : p_str) {
        if (c < '0' || c > '9') return false;
    }
    try {
        long long p = std::stoll(p_str);
        if (p <= 0 || p > 65535) return false;
        host_out = h;
        port_out = static_cast<uint16_t>(p);
        return true;
    } catch (...) {
        return false;
    }
}

inline bool raw_send_all_poll_dynamic(
    socket_t fd,
    const void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag,
    const std::atomic<int>* dynamic_timeout_ms,
    const std::chrono::steady_clock::time_point* start_override = nullptr) {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    const auto t0 = start_override ? *start_override : std::chrono::steady_clock::now();
#ifdef MSG_NOSIGNAL
    const int flags = MSG_NOSIGNAL;
#else
    const int flags = 0;
#endif
    while (sent < n) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) return false;
        int wait_ms = 25;
        if (dynamic_timeout_ms) {
            int cur_timeout = dynamic_timeout_ms->load(std::memory_order_acquire);
            if (cur_timeout >= 0) {
                int elapsed = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
                int rem = cur_timeout - elapsed;
                if (rem <= 0) return false;
                wait_ms = std::min(wait_ms, rem);
            }
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
#ifdef _WIN32
        int pr = ::WSAPoll(&pfd, 1, wait_ms);
#else
        int pr = ::poll(&pfd, 1, wait_ms);
#endif
        if (pr == 0) continue;
        if (pr < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        auto r = ::send(fd, reinterpret_cast<const char*>(p + sent), static_cast<int>(std::min<size_t>(n - sent, 1u << 20)), flags);
        if (r > 0) {
            sent += static_cast<size_t>(r);
            continue;
        }
        if (r < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        return false;
    }
    return true;
}

inline bool send_all_poll_dynamic(
    socket_t fd,
    const void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag,
    const std::atomic<int>* dynamic_timeout_ms,
    ink::ws::WsConnState* ws = nullptr) {
    if (!ws) {
        return raw_send_all_poll_dynamic(fd, buf, n, stop_flag, dynamic_timeout_ms);
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto send_fn = [&](const void* p, size_t len) {
        return raw_send_all_poll_dynamic(fd, p, len, stop_flag, dynamic_timeout_ms, &t0);
    };
    return ink::ws::send_binary_frame(send_fn, buf, n, *ws);
}

inline bool send_all(
    socket_t fd,
    const void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag = nullptr,
    ink::ws::WsConnState* ws = nullptr) {
    return send_all_poll_dynamic(fd, buf, n, stop_flag, nullptr, ws);
}

inline bool raw_recv_all_poll_dynamic(
    socket_t fd,
    void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag,
    const std::atomic<int>* dynamic_timeout_ms,
    const std::chrono::steady_clock::time_point* start_override = nullptr) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    const auto t0 = start_override ? *start_override : std::chrono::steady_clock::now();
    while (got < n) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) return false;
        int wait_ms = 25;
        if (dynamic_timeout_ms) {
            int cur_timeout = dynamic_timeout_ms->load(std::memory_order_acquire);
            if (cur_timeout >= 0) {
                int elapsed = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
                int rem = cur_timeout - elapsed;
                if (rem <= 0) return false;
                wait_ms = std::min(wait_ms, rem);
            }
        }
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
#ifdef _WIN32
        int pr = ::WSAPoll(&pfd, 1, wait_ms);
#else
        int pr = ::poll(&pfd, 1, wait_ms);
#endif
        if (pr == 0) continue;
        if (pr < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        if (pfd.revents & (POLLERR | POLLNVAL)) return false;
        auto r = ::recv(fd, reinterpret_cast<char*>(p + got), static_cast<int>(std::min<size_t>(n - got, 1u << 20)), 0);
        if (r > 0) {
            got += static_cast<size_t>(r);
            continue;
        }
        if (r < 0) {
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
        return false;
    }
    return true;
}

inline bool recv_all_poll_dynamic(
    socket_t fd,
    void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag,
    const std::atomic<int>* dynamic_timeout_ms,
    ink::ws::WsConnState* ws = nullptr) {
    if (!ws) {
        return raw_recv_all_poll_dynamic(fd, buf, n, stop_flag, dynamic_timeout_ms);
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto send_fn = [&](const void* p, size_t len) {
        return raw_send_all_poll_dynamic(fd, p, len, stop_flag, dynamic_timeout_ms, &t0);
    };
    auto recv_fn = [&](void* p, size_t len) {
        return raw_recv_all_poll_dynamic(fd, p, len, stop_flag, dynamic_timeout_ms, &t0);
    };
    return ink::ws::recv_binary_bytes(send_fn, recv_fn, buf, n, *ws);
}

inline bool recv_all_poll(
    socket_t fd,
    void* buf,
    size_t n,
    const std::atomic<bool>* stop_flag,
    int total_timeout_ms = -1,
    ink::ws::WsConnState* ws = nullptr) {
    if (total_timeout_ms < 0) {
        return recv_all_poll_dynamic(fd, buf, n, stop_flag, nullptr, ws);
    }
    std::atomic<int> fixed_timeout{total_timeout_ms};
    return recv_all_poll_dynamic(fd, buf, n, stop_flag, &fixed_timeout, ws);
}

inline bool ws_client_handshake_poll(
    socket_t fd,
    const std::string& host,
    uint16_t port,
    int timeout_ms,
    const std::atomic<bool>* stop_flag) {
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> fixed_timeout{timeout_ms};
    const std::atomic<int>* tmo = (timeout_ms >= 0) ? &fixed_timeout : nullptr;
    auto send_fn = [&](const void* p, size_t len) {
        return raw_send_all_poll_dynamic(fd, p, len, stop_flag, tmo, &t0);
    };
    auto recv_fn = [&](void* p, size_t len) {
        return raw_recv_all_poll_dynamic(fd, p, len, stop_flag, tmo, &t0);
    };
    return ink::ws::client_handshake(send_fn, recv_fn, host, static_cast<int>(port), "/warplink/ep");
}

inline bool ws_server_handshake_poll(
    socket_t fd,
    int timeout_ms,
    const std::atomic<bool>* stop_flag) {
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> fixed_timeout{timeout_ms};
    const std::atomic<int>* tmo = (timeout_ms >= 0) ? &fixed_timeout : nullptr;
    auto send_fn = [&](const void* p, size_t len) {
        return raw_send_all_poll_dynamic(fd, p, len, stop_flag, tmo, &t0);
    };
    auto recv_fn = [&](void* p, size_t len) {
        return raw_recv_all_poll_dynamic(fd, p, len, stop_flag, tmo, &t0);
    };
    return ink::ws::server_handshake(send_fn, recv_fn);
}

inline ink::ws::PumpResult ws_pump_one_frame_poll(
    socket_t fd,
    ink::ws::WsConnState* ws,
    int timeout_ms,
    const std::atomic<bool>* stop_flag) {
    if (!ws) return ink::ws::PumpResult::Closed;
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> fixed_timeout{timeout_ms};
    const std::atomic<int>* tmo = (timeout_ms >= 0) ? &fixed_timeout : nullptr;
    auto send_fn = [&](const void* p, size_t len) {
        return raw_send_all_poll_dynamic(fd, p, len, stop_flag, tmo, &t0);
    };
    auto recv_fn = [&](void* p, size_t len) {
        return raw_recv_all_poll_dynamic(fd, p, len, stop_flag, tmo, &t0);
    };
    return ink::ws::pump_one_frame(send_fn, recv_fn, *ws);
}

inline bool socket_has_readable_data_nonblocking(socket_t fd) {
    if (fd == kInvalidSocket) return false;
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
#ifdef _WIN32
    int pr = ::WSAPoll(&pfd, 1, 0);
#else
    int pr = ::poll(&pfd, 1, 0);
#endif
    return pr > 0 && ((pfd.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0);
}

inline socket_t connect_tcp_with_timeout(
    const std::string& host,
    uint16_t port,
    int timeout_ms,
    const std::atomic<bool>* stop_flag) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || res == nullptr) {
        return kInvalidSocket;
    }

    socket_t out_fd = kInvalidSocket;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) break;
        socket_t fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd == kInvalidSocket) continue;
        set_socket_opts(fd);

#ifdef _WIN32
        u_long nb = 1;
        ::ioctlsocket(fd, FIONBIO, &nb);
        int cr = ::connect(fd, rp->ai_addr, static_cast<int>(rp->ai_addrlen));
        bool in_progress = (cr != 0 && ::WSAGetLastError() == WSAEWOULDBLOCK);
#else
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        int cr = ::connect(fd, rp->ai_addr, rp->ai_addrlen);
        bool in_progress = (cr != 0 && errno == EINPROGRESS);
#endif
        bool connected = (cr == 0);
        if (in_progress) {
            auto t0 = std::chrono::steady_clock::now();
            while (true) {
                if (stop_flag && stop_flag->load(std::memory_order_relaxed)) break;
                int elapsed = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count());
                int rem = timeout_ms - elapsed;
                if (rem <= 0) break;
                pollfd pfd{};
                pfd.fd = fd;
                pfd.events = POLLOUT;
#ifdef _WIN32
                int pr = ::WSAPoll(&pfd, 1, std::min(25, rem));
#else
                int pr = ::poll(&pfd, 1, std::min(25, rem));
#endif
                if (pr == 0) continue;
                if (pr > 0) {
                    int so_err = 0;
                    socklen_t len = sizeof(so_err);
                    if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &len) == 0 && so_err == 0) {
                        connected = true;
                    }
                }
                break;
            }
        }

        if (connected) {
#ifdef _WIN32
            u_long blk = 0;
            ::ioctlsocket(fd, FIONBIO, &blk);
#else
            if (flags >= 0) ::fcntl(fd, F_SETFL, flags);
#endif
            out_fd = fd;
            break;
        }
        ink::win32::close_socket(fd);
    }

    ::freeaddrinfo(res);
    return out_fd;
}

inline void set_udp_nonblock(socket_t fd) {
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

}

inline bool parse_ep_hedge_peers(const std::string& spec, std::vector<std::string>& out) {
    out.clear();
    if (spec.empty()) return false;
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        std::string item = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
        size_t s = 0;
        while (s < item.size() && (item[s] == ' ' || item[s] == '\t')) ++s;
        size_t e = item.size();
        while (e > s && (item[e - 1] == ' ' || item[e - 1] == '\t')) --e;
        item = item.substr(s, e - s);
        if (item.empty()) return false;
        std::string host;
        uint16_t port = 0;
        if (!expert_pool_detail::parse_host_port(item, host, port)) return false;
        out.push_back(item);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return !out.empty();
}

class EpSeqDedupCache {
public:
    static constexpr size_t kDefaultMaxBytes = 32ULL * 1024ULL * 1024ULL;

    struct Key {
        uint32_t peer_ip = 0;
        uint16_t session_id = 0;
        uint64_t seq_id = 0;
        bool operator==(const Key& o) const {
            return peer_ip == o.peer_ip && session_id == o.session_id && seq_id == o.seq_id;
        }
    };

    struct KeyHash {
        size_t operator()(const Key& k) const {
            uint64_t h = k.seq_id;
            h ^= (static_cast<uint64_t>(k.session_id) * 0x9E3779B97F4A7C15ULL);
            h ^= (static_cast<uint64_t>(k.peer_ip) * 0xBF58476D1CE4E5B9ULL);
            return std::hash<uint64_t>{}(h);
        }
    };

    struct Entry {
        bool ready = false;
        int32_t layer_idx = 0;
        uint32_t T = 0;
        uint32_t K = 0;
        size_t bytes = 0;
        ExpertPoolStatus status = ExpertPoolStatus::Ok;
        std::vector<uint16_t> out_bf16;
    };

    explicit EpSeqDedupCache(size_t capacity = 1024u, size_t max_bytes = kDefaultMaxBytes)
        : cap_(std::max<size_t>(1u, capacity)), max_bytes_(std::max<size_t>(4096u, max_bytes)) {}

    bool begin_or_wait(
        const Key& key,
        int32_t layer_idx,
        uint32_t T,
        uint32_t K,
        ExpertPoolStatus& out_status,
        std::vector<uint16_t>& out_bf16,
        bool& is_leader) {
        std::unique_lock<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            auto entry = it->second;
            if (entry->layer_idx == layer_idx && entry->T == T && entry->K == K) {
                dedup_hits_.fetch_add(1u, std::memory_order_relaxed);
                cv_.wait(lk, [&]() { return entry->ready || stopped_; });
                if (!entry->ready) return false;
                out_status = entry->status;
                out_bf16 = entry->out_bf16;
                is_leader = false;
                return true;
            }
        }
        evict_locked(0u);
        auto entry = std::make_shared<Entry>();
        entry->layer_idx = layer_idx;
        entry->T = T;
        entry->K = K;
        map_[key] = entry;
        order_.push_back(key);
        is_leader = true;
        return true;
    }

    void finish(const Key& key, ExpertPoolStatus status, const std::vector<uint16_t>& out_bf16) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = map_.find(key);
            if (it != map_.end()) {
                const size_t entry_bytes = out_bf16.size() * sizeof(uint16_t);
                it->second->status = status;
                it->second->out_bf16 = out_bf16;
                it->second->bytes = entry_bytes;
                it->second->ready = true;
                cached_bytes_ += entry_bytes;
                if (entry_bytes > max_bytes_) {
                    cached_bytes_ -= entry_bytes;
                    map_.erase(it);
                } else {
                    evict_locked(0u);
                }
            }
        }
        cv_.notify_all();
    }

    void reset_for_start() {
        std::lock_guard<std::mutex> lk(mu_);
        stopped_ = false;
        map_.clear();
        order_.clear();
        cached_bytes_ = 0u;
    }

    void notify_stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
    }

    uint64_t dedup_hits() const {
        return dedup_hits_.load(std::memory_order_relaxed);
    }

private:
    void evict_locked(size_t extra_bytes) {
        while (!order_.empty() && (order_.size() >= cap_ || cached_bytes_ + extra_bytes > max_bytes_)) {
            const Key oldest = order_.front();
            auto oit = map_.find(oldest);
            if (oit == map_.end()) {
                order_.pop_front();
                continue;
            }
            if (!oit->second->ready) {
                break;
            }
            if (cached_bytes_ >= oit->second->bytes) {
                cached_bytes_ -= oit->second->bytes;
            } else {
                cached_bytes_ = 0u;
            }
            order_.pop_front();
            map_.erase(oit);
        }
    }

    size_t cap_;
    size_t max_bytes_;
    size_t cached_bytes_ = 0u;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopped_ = false;
    std::unordered_map<Key, std::shared_ptr<Entry>, KeyHash> map_;
    std::deque<Key> order_;
    std::atomic<uint64_t> dedup_hits_{0};
};

class ExpertPoolServer {
public:
    ExpertPoolServer(ExpertPoolServerConfig cfg, ExpertPoolEvalFn eval_fn)
        : cfg_(std::move(cfg)), eval_fn_(std::move(eval_fn)) {}

    ~ExpertPoolServer() {
        stop();
    }

    ExpertPoolServer(const ExpertPoolServer&) = delete;
    ExpertPoolServer& operator=(const ExpertPoolServer&) = delete;

    bool start() {
        if (running_.load(std::memory_order_acquire)) return true;
        if (!eval_fn_ || cfg_.hidden_dim == 0 || cfg_.hidden_dim > kExpertPoolMaxHiddenDim ||
            cfg_.num_experts == 0) {
            return false;
        }
        if (cfg_.standby_mode) {
            if (!cfg_.assign_layers_fn) return false;
            std::lock_guard<std::mutex> alk(assign_mu_);
            is_standby_ = true;
            active_layer_start_ = 0;
            active_layer_end_ = -1;
        } else {
            if (cfg_.layer_start < 0 || cfg_.layer_end < cfg_.layer_start) {
                return false;
            }
            std::lock_guard<std::mutex> alk(assign_mu_);
            is_standby_ = false;
            active_layer_start_ = cfg_.layer_start;
            active_layer_end_ = cfg_.layer_end;
        }

        socket_t lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd == kInvalidSocket) return false;

        int one = 1;
        ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg_.port);
        if (cfg_.bind_host.empty() || cfg_.bind_host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, cfg_.bind_host.c_str(), &addr.sin_addr) != 1) {
            ink::win32::close_socket(lfd);
            return false;
        }

        if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ink::win32::close_socket(lfd);
            return false;
        }
        if (::listen(lfd, 16) != 0) {
            ink::win32::close_socket(lfd);
            return false;
        }
#ifdef _WIN32
        {
            u_long nb = 1;
            ::ioctlsocket(lfd, FIONBIO, &nb);
        }
#else
        {
            int lflags = ::fcntl(lfd, F_GETFL, 0);
            if (lflags >= 0) ::fcntl(lfd, F_SETFL, lflags | O_NONBLOCK);
        }
#endif

        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            bound_port_.store(ntohs(bound.sin_port), std::memory_order_release);
        }

        listen_fd_ = lfd;
        dedup_cache_.reset_for_start();
        if (cfg_.udp_fec_enabled) {
            const uint16_t tcp_port = bound_port_.load(std::memory_order_acquire);
            const uint16_t desired_udp_port = (cfg_.port > 0u && cfg_.udp_port_offset > 0 &&
                static_cast<uint32_t>(tcp_port) + static_cast<uint32_t>(cfg_.udp_port_offset) <= 65535u)
                ? static_cast<uint16_t>(tcp_port + static_cast<uint16_t>(cfg_.udp_port_offset))
                : static_cast<uint16_t>(0u);
            bind_udp_socket(desired_udp_port);
        }
        stop_flag_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        accept_thread_ = std::thread([this]() { accept_loop(); });
        if (udp_fd_ != kInvalidSocket) {
            udp_thread_ = std::thread([this]() { udp_worker_loop(); });
        }
        return true;
    }

    void stop() {
        bool was_running = running_.exchange(false, std::memory_order_acq_rel);
        stop_flag_.store(true, std::memory_order_release);
        dedup_cache_.notify_stop();
        if (listen_fd_ != kInvalidSocket) {
            expert_pool_detail::shutdown_only(listen_fd_);
        }
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            for (socket_t cfd : active_client_fds_) {
                expert_pool_detail::shutdown_only(cfd);
            }
        }
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
        if (udp_thread_.joinable()) {
            udp_thread_.join();
        }
        if (listen_fd_ != kInvalidSocket) {
            ink::win32::close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
        }
        if (udp_fd_ != kInvalidSocket) {
            ink::win32::close_socket(udp_fd_);
            udp_fd_ = kInvalidSocket;
            bound_udp_port_.store(0u, std::memory_order_release);
        }
        std::vector<ClientWorker> workers;
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            workers.swap(client_workers_);
            active_client_fds_.clear();
        }
        for (auto& cw : workers) {
            if (cw.thread.joinable()) cw.thread.join();
        }
        {
            std::lock_guard<std::mutex> lk(allowed_ips_mu_);
            allowed_peer_ips_.clear();
        }
        (void)was_running;
    }

    uint16_t bound_port() const {
        return bound_port_.load(std::memory_order_acquire);
    }

    uint16_t bound_udp_port() const {
        return bound_udp_port_.load(std::memory_order_acquire);
    }

    bool is_running() const {
        return running_.load(std::memory_order_acquire);
    }

    uint64_t dedup_hits() const {
        return dedup_cache_.dedup_hits();
    }

    void set_udp_drop_shard_mask_for_test(int mask) {
        udp_drop_shard_mask_for_test_.store(mask, std::memory_order_release);
    }

private:
    struct ClientWorker {
        std::shared_ptr<std::atomic<bool>> done;
        std::thread thread;
    };

    ExpertPoolServerConfig cfg_;
    ExpertPoolEvalFn eval_fn_;
    socket_t listen_fd_ = kInvalidSocket;
    socket_t udp_fd_ = kInvalidSocket;
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<uint16_t> bound_udp_port_{0};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_flag_{false};
    std::thread accept_thread_;
    std::thread udp_thread_;
    std::mutex clients_mu_;
    std::vector<socket_t> active_client_fds_;
    std::vector<ClientWorker> client_workers_;
    mutable std::mutex assign_mu_;
    bool is_standby_ = false;
    int32_t active_layer_start_ = 0;
    int32_t active_layer_end_ = -1;
    std::mutex allowed_ips_mu_;
    std::unordered_map<uint32_t, int> allowed_peer_ips_;
    EpSeqDedupCache dedup_cache_{1024u};
    std::atomic<int> udp_drop_shard_mask_for_test_{0};

    void bind_udp_socket(uint16_t desired_port) {
        socket_t ufd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (ufd == kInvalidSocket) return;
        int one = 1;
        ::setsockopt(ufd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        sockaddr_in uaddr{};
        uaddr.sin_family = AF_INET;
        uaddr.sin_port = htons(desired_port);
        if (cfg_.bind_host.empty() || cfg_.bind_host == "0.0.0.0") {
            uaddr.sin_addr.s_addr = INADDR_ANY;
        } else if (::inet_pton(AF_INET, cfg_.bind_host.c_str(), &uaddr.sin_addr) != 1) {
            ink::win32::close_socket(ufd);
            return;
        }
        if (::bind(ufd, reinterpret_cast<sockaddr*>(&uaddr), sizeof(uaddr)) != 0) {
            if (desired_port != 0u) {
                uaddr.sin_port = htons(0u);
                if (::bind(ufd, reinterpret_cast<sockaddr*>(&uaddr), sizeof(uaddr)) != 0) {
                    ink::win32::close_socket(ufd);
                    return;
                }
            } else {
                ink::win32::close_socket(ufd);
                return;
            }
        }
        sockaddr_in ubound{};
        socklen_t ublen = sizeof(ubound);
        if (::getsockname(ufd, reinterpret_cast<sockaddr*>(&ubound), &ublen) != 0) {
            ink::win32::close_socket(ufd);
            return;
        }
        expert_pool_detail::set_udp_nonblock(ufd);
        udp_fd_ = ufd;
        bound_udp_port_.store(ntohs(ubound.sin_port), std::memory_order_release);
    }

    void register_peer_ip(uint32_t ip) {
        if (ip == 0u) return;
        std::lock_guard<std::mutex> lk(allowed_ips_mu_);
        allowed_peer_ips_[ip] += 1;
    }

    void unregister_peer_ip(uint32_t ip) {
        if (ip == 0u) return;
        std::lock_guard<std::mutex> lk(allowed_ips_mu_);
        auto it = allowed_peer_ips_.find(ip);
        if (it != allowed_peer_ips_.end()) {
            if (it->second <= 1) allowed_peer_ips_.erase(it);
            else it->second -= 1;
        }
    }

    bool is_peer_ip_allowed(uint32_t ip) {
        std::lock_guard<std::mutex> lk(allowed_ips_mu_);
        auto it = allowed_peer_ips_.find(ip);
        return it != allowed_peer_ips_.end() && it->second > 0;
    }

    ExpertPoolStatus run_eval_with_dedup(
        uint32_t peer_ip,
        const ExpertPoolRpcRequestHeader& req,
        const std::vector<uint16_t>& act_buf,
        const std::vector<int32_t>& ids_buf,
        const std::vector<float>& wts_buf,
        std::vector<uint16_t>& out_buf) {
        if (req.weight_digest_tag != cfg_.weight_digest_u64) {
            return ExpertPoolStatus::DigestMismatch;
        }
        int32_t cur_ls = 0;
        int32_t cur_le = -1;
        {
            std::lock_guard<std::mutex> alk(assign_mu_);
            cur_ls = active_layer_start_;
            cur_le = active_layer_end_;
        }
        if (cfg_.max_chunk > 0u && req.T > cfg_.max_chunk) {
            return ExpertPoolStatus::InvalidRequest;
        }
        if (req.layer_idx < cur_ls || req.layer_idx > cur_le) {
            return ExpertPoolStatus::LayerOutOfRange;
        }
        for (int32_t eid : ids_buf) {
            if (eid < 0 || static_cast<uint32_t>(eid) >= cfg_.num_experts) {
                return ExpertPoolStatus::InvalidRequest;
            }
        }

        const uint16_t session_id = static_cast<uint16_t>((req.opcode >> kExpertPoolRpcSessionShift) & 0xFFFFu);
        const size_t act_elems = static_cast<size_t>(req.T) * static_cast<size_t>(cfg_.hidden_dim);
        if (session_id != 0u) {
            const EpSeqDedupCache::Key dkey{peer_ip, session_id, req.request_seq};
            ExpertPoolStatus cached_status = ExpertPoolStatus::Ok;
            bool is_leader = false;
            if (!dedup_cache_.begin_or_wait(dkey, req.layer_idx, req.T, req.K, cached_status, out_buf, is_leader)) {
                return ExpertPoolStatus::BackendError;
            }
            if (!is_leader) {
                return cached_status;
            }
            out_buf.resize(act_elems);
            bool ok = eval_fn_(
                req.layer_idx,
                static_cast<int>(req.T),
                static_cast<int>(req.K),
                act_buf.data(),
                ids_buf.data(),
                wts_buf.data(),
                out_buf.data());
            ExpertPoolStatus st = ok ? ExpertPoolStatus::Ok : ExpertPoolStatus::BackendError;
            dedup_cache_.finish(dkey, st, out_buf);
            return st;
        }

        out_buf.resize(act_elems);
        bool ok = eval_fn_(
            req.layer_idx,
            static_cast<int>(req.T),
            static_cast<int>(req.K),
            act_buf.data(),
            ids_buf.data(),
            wts_buf.data(),
            out_buf.data());
        return ok ? ExpertPoolStatus::Ok : ExpertPoolStatus::BackendError;
    }

    void udp_worker_loop() {
        EpUdpFecReassembler reasm(32u);
        uint8_t pkt_buf[sizeof(EpUdpFecShardHeader) + kEpUdpFecShardBytes + 64u];
        std::vector<uint16_t> act_buf;
        std::vector<int32_t> ids_buf;
        std::vector<float> wts_buf;
        std::vector<uint16_t> out_buf;
        std::vector<uint8_t> out_wire;
        std::vector<uint8_t> resp_payload;
        std::vector<std::vector<uint8_t>> out_pkts;

        while (!stop_flag_.load(std::memory_order_acquire)) {
            pollfd pfd{};
            pfd.fd = udp_fd_;
            pfd.events = POLLIN;
#ifdef _WIN32
            int pr = ::WSAPoll(&pfd, 1, 25);
#else
            int pr = ::poll(&pfd, 1, 25);
#endif
            if (pr <= 0) continue;
            if (pfd.revents & (POLLERR | POLLNVAL)) break;

            while (!stop_flag_.load(std::memory_order_acquire)) {
                sockaddr_in from{};
                socklen_t from_len = sizeof(from);
                auto r = ::recvfrom(
                    udp_fd_, reinterpret_cast<char*>(pkt_buf), sizeof(pkt_buf), 0,
                    reinterpret_cast<sockaddr*>(&from), &from_len);
                if (r <= 0) break;
                if (!is_peer_ip_allowed(from.sin_addr.s_addr)) continue;

                const uint64_t sender_tag =
                    (static_cast<uint64_t>(from.sin_addr.s_addr) << 16) |
                    static_cast<uint64_t>(from.sin_port);
                EpUdpFecFrame frame{};
                bool recovered = false;
                if (!reasm.ingest_packet(pkt_buf, static_cast<size_t>(r), frame, recovered, sender_tag)) continue;
                if (frame.msg_type != kEpUdpFecMsgRequest || frame.payload.size() < sizeof(ExpertPoolRpcRequestHeader)) {
                    continue;
                }

                ExpertPoolRpcRequestHeader req{};
                std::memcpy(&req, frame.payload.data(), sizeof(req));
                if ((req.opcode & kExpertPoolRpcOpcodeMask) != kExpertPoolRpcOpEval) continue;
                if (req.T == 0u || req.T > kExpertPoolMaxTokens || req.K == 0u || req.K > kExpertPoolMaxTopK) continue;

                const EpWireQuantMode req_qmode = ep_wire_quant_from_rpc_flags(req.opcode);
                const size_t act_elems = static_cast<size_t>(req.T) * static_cast<size_t>(cfg_.hidden_dim);
                const size_t act_wire_bytes = static_cast<size_t>(req.T) * ep_wire_quant_row_bytes(cfg_.hidden_dim, req_qmode);
                const size_t route_elems = static_cast<size_t>(req.T) * static_cast<size_t>(req.K);
                const size_t ids_bytes = route_elems * sizeof(int32_t);
                const size_t wts_bytes = route_elems * sizeof(float);
                if (frame.payload.size() != sizeof(req) + act_wire_bytes + ids_bytes + wts_bytes) continue;

                const uint8_t* ptr = frame.payload.data() + sizeof(req);
                act_buf.resize(act_elems);
                if (!ep_dequantize_rows_bf16(ptr, act_wire_bytes, req.T, cfg_.hidden_dim, req_qmode, act_buf.data())) {
                    continue;
                }
                ptr += act_wire_bytes;
                ids_buf.resize(route_elems);
                std::memcpy(ids_buf.data(), ptr, ids_bytes);
                ptr += ids_bytes;
                wts_buf.resize(route_elems);
                std::memcpy(wts_buf.data(), ptr, wts_bytes);

                const ExpertPoolStatus st = run_eval_with_dedup(from.sin_addr.s_addr, req, act_buf, ids_buf, wts_buf, out_buf);
                ExpertPoolRpcResponseHeader resp{};
                resp.request_seq = req.request_seq;
                resp.status = static_cast<uint32_t>(st);
                resp.T = req.T;
                resp.hidden_dim = cfg_.hidden_dim;
                resp.reserved = (st == ExpertPoolStatus::Ok) ? ep_resp_flags_for_wire_quant(req_qmode) : 0u;

                resp_payload.clear();
                if (st == ExpertPoolStatus::Ok) {
                    ep_quantize_rows_bf16(out_buf.data(), req.T, cfg_.hidden_dim, req_qmode, out_wire);
                    resp_payload.resize(sizeof(resp) + out_wire.size());
                    std::memcpy(resp_payload.data(), &resp, sizeof(resp));
                    if (!out_wire.empty()) {
                        std::memcpy(resp_payload.data() + sizeof(resp), out_wire.data(), out_wire.size());
                    }
                } else {
                    resp_payload.resize(sizeof(resp));
                    std::memcpy(resp_payload.data(), &resp, sizeof(resp));
                }

                if (resp_payload.size() > cfg_.udp_fec_max_payload_bytes) continue;
                if (!ep_udp_fec_encode(req.request_seq, kEpUdpFecMsgResponse, resp_payload.data(), resp_payload.size(), out_pkts)) {
                    continue;
                }
                const int drop_mask = udp_drop_shard_mask_for_test_.load(std::memory_order_acquire);
                for (size_t si = 0; si < out_pkts.size(); ++si) {
                    if (drop_mask != 0 && si < 31u && ((drop_mask & (1 << si)) != 0)) {
                        continue;
                    }
                    (void)::sendto(
                        udp_fd_,
                        reinterpret_cast<const char*>(out_pkts[si].data()),
                        static_cast<int>(out_pkts[si].size()),
                        0,
                        reinterpret_cast<const sockaddr*>(&from),
                        from_len);
                }
            }
        }
    }

    void reap_finished_clients() {
        std::vector<ClientWorker> finished;
        {
            std::lock_guard<std::mutex> lk(clients_mu_);
            auto it = client_workers_.begin();
            while (it != client_workers_.end()) {
                if (it->done && it->done->load(std::memory_order_acquire)) {
                    finished.push_back(std::move(*it));
                    it = client_workers_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& cw : finished) {
            if (cw.thread.joinable()) cw.thread.join();
        }
    }

    void accept_loop() {
        while (!stop_flag_.load(std::memory_order_acquire)) {
            reap_finished_clients();
            pollfd pfd{};
            pfd.fd = listen_fd_;
            pfd.events = POLLIN;
#ifdef _WIN32
            int pr = ::WSAPoll(&pfd, 1, 25);
#else
            int pr = ::poll(&pfd, 1, 25);
#endif
            if (pr <= 0) continue;
            if (pfd.revents & (POLLERR | POLLNVAL)) break;
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            socket_t cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd == kInvalidSocket) continue;
#ifdef _WIN32
            {
                u_long blk = 0;
                ::ioctlsocket(cfd, FIONBIO, &blk);
            }
#else
            {
                int cflags = ::fcntl(cfd, F_GETFL, 0);
                if (cflags >= 0 && (cflags & O_NONBLOCK)) ::fcntl(cfd, F_SETFL, cflags & ~O_NONBLOCK);
            }
#endif
            expert_pool_detail::set_socket_opts(cfd);
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (stop_flag_.load(std::memory_order_acquire)) {
                expert_pool_detail::shutdown_and_close(cfd);
                break;
            }
            active_client_fds_.push_back(cfd);
            auto done_flag = std::make_shared<std::atomic<bool>>(false);
            client_workers_.push_back(ClientWorker{
                done_flag,
                std::thread([this, cfd, done_flag]() {
                    handle_client(cfd);
                    done_flag->store(true, std::memory_order_release);
                })
            });
        }
    }

    void remove_client_fd(socket_t cfd) {
        std::lock_guard<std::mutex> lk(clients_mu_);
        auto it = std::find(active_client_fds_.begin(), active_client_fds_.end(), cfd);
        if (it != active_client_fds_.end()) {
            active_client_fds_.erase(it);
        }
    }

    void handle_client(socket_t cfd) {
        uint32_t peer_ip = 0u;
        {
            sockaddr_in paddr{};
            socklen_t plen = sizeof(paddr);
            if (::getpeername(cfd, reinterpret_cast<sockaddr*>(&paddr), &plen) == 0 &&
                paddr.sin_family == AF_INET) {
                peer_ip = paddr.sin_addr.s_addr;
                register_peer_ip(peer_ip);
            }
        }
        struct PeerIpGuard {
            ExpertPoolServer* self;
            uint32_t ip;
            ~PeerIpGuard() { self->unregister_peer_ip(ip); }
        } ip_guard{this, peer_ip};

        ExpertPoolHandshake hs{};
        hs.magic = kExpertPoolMagic;
        hs.protocol_version = kExpertPoolProtocolVersion;
        hs.backend_id = cfg_.backend_id;
        hs.weight_digest_u64 = cfg_.weight_digest_u64;
        hs.hidden_dim = cfg_.hidden_dim;
        hs.num_experts = cfg_.num_experts;
        {
            std::lock_guard<std::mutex> alk(assign_mu_);
            hs.layer_start = active_layer_start_;
            hs.layer_end = active_layer_end_;
            hs.flags = (is_standby_ ? kExpertPoolFlagStandby : 0u) |
                       ep_handshake_flags_for_wire_quant(cfg_.wire_quant_mode) |
                       kExpertPoolFlagHedgeDedup;
            const uint16_t uport = bound_udp_port_.load(std::memory_order_acquire);
            if (cfg_.udp_fec_enabled && uport > 0u) {
                hs.flags |= kExpertPoolFlagUdpFec;
                hs.reserved3 = static_cast<uint32_t>(uport);
            }
        }
        std::snprintf(hs.quant_format, sizeof(hs.quant_format), "%s", cfg_.quant_format.c_str());
        uint64_t mem_used = cfg_.gpu_mem_used_bytes;
        uint64_t mem_total = cfg_.gpu_mem_total_bytes;
        if (cfg_.gpu_mem_sampler) {
            cfg_.gpu_mem_sampler(mem_used, mem_total);
        }
        hs.gpu_mem_used_bytes = mem_used;
        hs.gpu_mem_total_bytes = mem_total;
        hs.bw_gbps = cfg_.bw_gbps;
        hs.max_chunk = cfg_.max_chunk;

        ink::ws::WsConnState ws_state{};
        ws_state.is_client = false;
        ink::ws::WsConnState* ws_ptr = cfg_.ws_enabled ? &ws_state : nullptr;
        if (cfg_.ws_enabled) {
            if (!expert_pool_detail::ws_server_handshake_poll(cfd, 5000, &stop_flag_)) {
                remove_client_fd(cfd);
                expert_pool_detail::shutdown_and_close(cfd);
                return;
            }
        }

        if (!expert_pool_detail::send_all(cfd, &hs, sizeof(hs), &stop_flag_, ws_ptr)) {
            remove_client_fd(cfd);
            expert_pool_detail::shutdown_and_close(cfd);
            return;
        }

        std::vector<uint8_t> act_wire_buf;
        std::vector<uint16_t> act_buf;
        std::vector<int32_t> ids_buf;
        std::vector<float> wts_buf;
        std::vector<uint16_t> out_buf;
        std::vector<uint8_t> out_wire_buf;

        while (!stop_flag_.load(std::memory_order_acquire)) {
            ExpertPoolRpcRequestHeader req{};
            if (!expert_pool_detail::recv_all_poll(cfd, &req, sizeof(req), &stop_flag_, -1, ws_ptr)) break;

            const uint32_t base_op = req.opcode & kExpertPoolRpcOpcodeMask;
            if (base_op == kExpertPoolRpcOpAssignLayers) {
                ExpertPoolAssignLayersPayload payload{};
                if (!expert_pool_detail::recv_all_poll(cfd, &payload, sizeof(payload), &stop_flag_, -1, ws_ptr)) break;

                ExpertPoolRpcResponseHeader resp{};
                resp.request_seq = req.request_seq;
                resp.T = 0;
                resp.hidden_dim = cfg_.hidden_dim;

                if (req.weight_digest_tag != cfg_.weight_digest_u64) {
                    resp.status = static_cast<uint32_t>(ExpertPoolStatus::DigestMismatch);
                    if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_, ws_ptr)) break;
                    continue;
                }
                bool ok = false;
                {
                    std::lock_guard<std::mutex> alk(assign_mu_);
                    if (!cfg_.assign_layers_fn) {
                        resp.status = static_cast<uint32_t>(ExpertPoolStatus::InvalidRequest);
                        if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_, ws_ptr)) break;
                        continue;
                    }
                    ok = cfg_.assign_layers_fn(payload.layer_start, payload.layer_end);
                    if (ok) {
                        active_layer_start_ = payload.layer_start;
                        active_layer_end_ = payload.layer_end;
                        is_standby_ = (payload.layer_end < payload.layer_start);
                    }
                }
                resp.status = static_cast<uint32_t>(ok ? ExpertPoolStatus::Ok : ExpertPoolStatus::BackendError);
                if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_, ws_ptr)) break;
                continue;
            }

            if (base_op != kExpertPoolRpcOpEval) {
                break;
            }

            if (req.T == 0u || req.T > kExpertPoolMaxTokens || req.K == 0u || req.K > kExpertPoolMaxTopK) {
                break;
            }
            const EpWireQuantMode req_qmode = ep_wire_quant_from_rpc_flags(req.opcode);
            const size_t act_elems = static_cast<size_t>(req.T) * static_cast<size_t>(cfg_.hidden_dim);
            const size_t act_wire_bytes = static_cast<size_t>(req.T) * ep_wire_quant_row_bytes(cfg_.hidden_dim, req_qmode);
            const size_t route_elems = static_cast<size_t>(req.T) * static_cast<size_t>(req.K);
            act_buf.resize(act_elems);
            ids_buf.resize(route_elems);
            wts_buf.resize(route_elems);

            if (req_qmode == EpWireQuantMode::None) {
                if (!expert_pool_detail::recv_all_poll(cfd, act_buf.data(), act_elems * sizeof(uint16_t), &stop_flag_, -1, ws_ptr)) break;
            } else {
                act_wire_buf.resize(act_wire_bytes);
                if (!expert_pool_detail::recv_all_poll(cfd, act_wire_buf.data(), act_wire_bytes, &stop_flag_, -1, ws_ptr)) break;
                if (!ep_dequantize_rows_bf16(act_wire_buf.data(), act_wire_bytes, req.T, cfg_.hidden_dim, req_qmode, act_buf.data())) {
                    break;
                }
            }
            if (!expert_pool_detail::recv_all_poll(cfd, ids_buf.data(), route_elems * sizeof(int32_t), &stop_flag_, -1, ws_ptr)) break;
            if (!expert_pool_detail::recv_all_poll(cfd, wts_buf.data(), route_elems * sizeof(float), &stop_flag_, -1, ws_ptr)) break;

            const ExpertPoolStatus st = run_eval_with_dedup(peer_ip, req, act_buf, ids_buf, wts_buf, out_buf);

            ExpertPoolRpcResponseHeader resp{};
            resp.request_seq = req.request_seq;
            resp.status = static_cast<uint32_t>(st);
            resp.T = req.T;
            resp.hidden_dim = cfg_.hidden_dim;
            resp.reserved = (st == ExpertPoolStatus::Ok) ? ep_resp_flags_for_wire_quant(req_qmode) : 0u;

            if (!expert_pool_detail::send_all(cfd, &resp, sizeof(resp), &stop_flag_, ws_ptr)) break;
            if (st != ExpertPoolStatus::Ok) continue;

            if (req_qmode == EpWireQuantMode::None) {
                if (!expert_pool_detail::send_all(cfd, out_buf.data(), act_elems * sizeof(uint16_t), &stop_flag_, ws_ptr)) break;
            } else {
                ep_quantize_rows_bf16(out_buf.data(), req.T, cfg_.hidden_dim, req_qmode, out_wire_buf);
                if (!expert_pool_detail::send_all(cfd, out_wire_buf.data(), out_wire_buf.size(), &stop_flag_, ws_ptr)) break;
            }
        }

        remove_client_fd(cfd);
        expert_pool_detail::shutdown_and_close(cfd);
    }
};

class ExpertPoolClient {
public:
    explicit ExpertPoolClient(ExpertPoolClientConfig cfg) : cfg_(std::move(cfg)) {
        static std::atomic<uint32_t> s_session_counter{0u};
        const uint32_t c = s_session_counter.fetch_add(1u, std::memory_order_relaxed);
        session_id_ = static_cast<uint16_t>((c % 65535u) + 1u);
    }

    ~ExpertPoolClient() {
        stop();
    }

    ExpertPoolClient(const ExpertPoolClient&) = delete;
    ExpertPoolClient& operator=(const ExpertPoolClient&) = delete;

    bool add_peer(const std::string& host_port, bool keep_offline = false) {
        return add_peer_impl(host_port, keep_offline, false);
    }

    bool add_hedge_peer(const std::string& host_port, bool keep_offline = false) {
        return add_peer_impl(host_port, keep_offline, true);
    }

private:
    bool add_peer_impl(const std::string& host_port, bool keep_offline, bool is_hedge) {
        std::string host;
        uint16_t port = 0;
        if (!expert_pool_detail::parse_host_port(host_port, host, port)) return false;

        socket_t fd = expert_pool_detail::connect_tcp_with_timeout(host, port, cfg_.connect_timeout_ms, &stop_flag_);
        if (fd == kInvalidSocket) {
            if (!keep_offline) return false;
            auto peer = std::make_unique<PeerState>();
            peer->host = host;
            peer->port = port;
            peer->address = host_port;
            peer->is_hedge = is_hedge;
            peer->fd = kInvalidSocket;
            peer->layer_start = 0;
            peer->layer_end = -1;
            peer->connected.store(false, std::memory_order_release);
            peer->degraded.store(false, std::memory_order_release);
            peer->consecutive_timeouts.store(0u, std::memory_order_release);
            PeerState* peer_ptr = peer.get();
            {
                std::lock_guard<std::mutex> lk(peers_mu_);
                peers_.push_back(std::move(peer));
            }
            peer_ptr->worker = std::thread([this, peer_ptr]() { peer_worker_loop(peer_ptr); });
            return false;
        }

        auto peer = std::make_unique<PeerState>();
        peer->host = host;
        peer->port = port;
        peer->address = host_port;
        peer->is_hedge = is_hedge;
        peer->fd = fd;
        peer->ws_state.is_client = true;
        ink::ws::WsConnState* init_ws_ptr = cfg_.ws_enabled ? &peer->ws_state : nullptr;
        if (cfg_.ws_enabled &&
            !expert_pool_detail::ws_client_handshake_poll(fd, host, port, cfg_.connect_timeout_ms, &stop_flag_)) {
            expert_pool_detail::shutdown_and_close(fd);
            return false;
        }

        ExpertPoolHandshake hs{};
        const ExpertPoolHandshakeResult hres = read_and_validate_handshake(fd, hs, host_port, init_ws_ptr);
        if (hres != ExpertPoolHandshakeResult::Ok) {
            expert_pool_detail::shutdown_and_close(fd);
            if (hres == ExpertPoolHandshakeResult::Incompatible) {
                std::lock_guard<std::mutex> lk(peers_mu_);
                incompatible_peers_.insert(host_port);
            }
            return false;
        }
        apply_handshake_to_peer_locked(peer.get(), hs);
        peer->connected.store(true, std::memory_order_release);
        peer->degraded.store(false, std::memory_order_release);
        peer->consecutive_timeouts.store(0u, std::memory_order_release);

        PeerState* peer_ptr = peer.get();
        {
            std::lock_guard<std::mutex> lk(peers_mu_);
            peers_.push_back(std::move(peer));
        }
        peer_ptr->worker = std::thread([this, peer_ptr]() { peer_worker_loop(peer_ptr); });
        return true;
    }

public:

    size_t peer_count() const {
        std::lock_guard<std::mutex> lk(peers_mu_);
        return peers_.size();
    }

    bool is_peer_incompatible(const std::string& host_port) const {
        std::lock_guard<std::mutex> lk(peers_mu_);
        return incompatible_peers_.find(host_port) != incompatible_peers_.end();
    }

    uint64_t peer_reconnect_attempts(const std::string& host_port) const {
        std::lock_guard<std::mutex> lk(peers_mu_);
        for (const auto& p : peers_) {
            if (p && p->address == host_port) {
                return p->reconnect_attempts.load(std::memory_order_relaxed);
            }
        }
        return 0u;
    }

    void stop() {
        stop_flag_.store(true, std::memory_order_release);
        std::vector<PeerState*> raw_peers;
        {
            std::lock_guard<std::mutex> lk(peers_mu_);
            for (auto& p : peers_) raw_peers.push_back(p.get());
        }
        for (PeerState* p : raw_peers) {
            {
                std::lock_guard<std::mutex> lk(p->mu);
                if (p->fd != kInvalidSocket) {
                    expert_pool_detail::shutdown_only(p->fd);
                }
            }
            p->cv.notify_all();
        }
        for (PeerState* p : raw_peers) {
            if (p->worker.joinable()) p->worker.join();
            std::lock_guard<std::mutex> lk(p->mu);
            if (p->fd != kInvalidSocket) {
                ink::win32::close_socket(p->fd);
                p->fd = kInvalidSocket;
            }
            if (p->udp_fd != kInvalidSocket) {
                ink::win32::close_socket(p->udp_fd);
                p->udp_fd = kInvalidSocket;
            }
            p->udp_fec_ready = false;
        }
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            for (auto& kv : pending_) {
                kv.second->done = true;
                kv.second->ok = false;
            }
        }
        pending_cv_.notify_all();
    }

    bool has_peer_for_layer(int layer_idx, int T = 0) const {
        const int64_t now_ms = steady_now_ms();
        std::lock_guard<std::mutex> lk(peers_mu_);
        for (const auto& p : peers_) {
            if (peer_accepts_request_locked(p.get(), layer_idx, now_ms, T)) {
                return true;
            }
        }
        return false;
    }

    int max_tokens_for_layer(int layer_idx) const {
        const int64_t now_ms = steady_now_ms();
        std::lock_guard<std::mutex> lk(peers_mu_);
        uint32_t best = 0u;
        for (const auto& p : peers_) {
            if (!peer_accepts_request_locked(p.get(), layer_idx, now_ms, 1)) continue;
            const uint32_t cap = (p->max_chunk > 0u)
                ? std::min<uint32_t>(p->max_chunk, kExpertPoolMaxTokens)
                : kExpertPoolMaxTokens;
            if (cap > best) best = cap;
        }
        return static_cast<int>(best);
    }

    std::vector<bool> peer_owned_layer_mask(int num_layers) const {
        std::vector<bool> mask(static_cast<size_t>(std::max(0, num_layers)), false);
        if (num_layers <= 0) return mask;
        std::lock_guard<std::mutex> lk(peers_mu_);
        for (const auto& p : peers_) {
            if (p->is_hedge) continue;
            if (!p->connected.load(std::memory_order_acquire)) continue;
            if (p->layer_end < p->layer_start) continue;
            int ls = std::clamp(static_cast<int>(p->layer_start), 0, num_layers - 1);
            int le = std::clamp(static_cast<int>(p->layer_end), 0, num_layers - 1);
            for (int l = ls; l <= le; ++l) {
                mask[static_cast<size_t>(l)] = true;
            }
        }
        return mask;
    }

    bool assign_standby_peers(
        int num_layers,
        uint64_t bytes_per_layer,
        const ExpertPoolCapacityNode& primary_cap,
        int assign_timeout_ms = 600000,
        uint64_t standby_fixed_reserve_bytes = 0ULL) {
        if (num_layers <= 0) return true;
        std::vector<PeerState*> peer_ptrs;
        std::vector<PeerState*> standby_hedge_ptrs;
        std::vector<ExpertPoolPeerPlanInput> inputs;
        bool any_standby = false;
        {
            std::lock_guard<std::mutex> lk(peers_mu_);
            for (const auto& p : peers_) {
                if (!p->connected.load(std::memory_order_acquire)) continue;
                if (p->is_hedge) {
                    if (p->standby) standby_hedge_ptrs.push_back(p.get());
                    continue;
                }
                peer_ptrs.push_back(p.get());
                ExpertPoolPeerPlanInput in{};
                in.id = p->address;
                in.bw_gbps = static_cast<double>(p->bw_gbps);
                uint64_t raw_free = (p->gpu_mem_total_bytes > p->gpu_mem_used_bytes)
                    ? (p->gpu_mem_total_bytes - p->gpu_mem_used_bytes)
                    : 0ULL;
                if (p->standby && standby_fixed_reserve_bytes > 0ULL) {
                    uint64_t res = std::min<uint64_t>(standby_fixed_reserve_bytes, raw_free / uint64_t{2});
                    raw_free = (raw_free > res) ? (raw_free - res) : 0ULL;
                }
                in.free_mem_bytes = raw_free;
                in.pinned = !p->standby;
                in.pinned_layer_start = p->layer_start;
                in.pinned_layer_end = p->layer_end;
                if (p->standby) any_standby = true;
                inputs.push_back(std::move(in));
            }
        }
        if (!any_standby) return true;

        auto plan = compute_primary_first_expert_pool_splits(num_layers, bytes_per_layer, primary_cap, inputs);

        struct PendingAssign {
            PeerState* peer = nullptr;
            uint64_t seq = 0;
            int32_t ls = 0;
            int32_t le = -1;
            std::shared_ptr<PendingRpc> entry;
        };
        std::vector<PendingAssign> pending_assigns;

        for (size_t i = 0; i < peer_ptrs.size(); ++i) {
            if (inputs[i].pinned) continue;
            PeerState* p = peer_ptrs[i];
            const int32_t ls = static_cast<int32_t>(plan.peer_splits[i].layer_start);
            const int32_t le = static_cast<int32_t>(plan.peer_splits[i].layer_end);
            const uint64_t seq = next_seq_.fetch_add(1u, std::memory_order_relaxed);
            auto entry = std::make_shared<PendingRpc>();
            entry->seq = seq;
            entry->expected_elems = 0;
            entry->T = 0;
            entry->peer = p;
            entry->recv_timeout_ms.store(std::max(1000, assign_timeout_ms), std::memory_order_release);

            PeerJob job{};
            job.seq = seq;
            job.opcode = kExpertPoolRpcOpAssignLayers;
            job.assign_start = ls;
            job.assign_end = le;
            job.pending = entry;

            {
                std::lock_guard<std::mutex> lk(pending_mu_);
                pending_[seq] = entry;
            }
            {
                std::lock_guard<std::mutex> lk(p->mu);
                p->queue.push_back(std::move(job));
            }
            p->cv.notify_one();
            pending_assigns.push_back(PendingAssign{p, seq, ls, le, entry});
        }

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, assign_timeout_ms));
        bool all_ok = true;
        for (auto& pa : pending_assigns) {
            bool ok = false;
            {
                std::unique_lock<std::mutex> lk(pending_mu_);
                bool finished = pending_cv_.wait_until(lk, deadline, [&]() { return pa.entry->done; });
                if (finished) {
                    ok = pa.entry->ok;
                    pending_.erase(pa.seq);
                } else {
                    pa.entry->fenced = true;
                    ok = false;
                }
            }
            if (ok) {
                std::lock_guard<std::mutex> plk(peers_mu_);
                pa.peer->layer_start = pa.ls;
                pa.peer->layer_end = pa.le;
                pa.peer->standby = (pa.le < pa.ls);
            } else {
                all_ok = false;
            }
        }
        if (!standby_hedge_ptrs.empty() && !pending_assigns.empty()) {
            const auto& primary_pa = pending_assigns[0];
            std::vector<PendingAssign> hedge_assigns;
            for (PeerState* hp : standby_hedge_ptrs) {
                bool same_endpoint = false;
                int32_t target_ls = primary_pa.ls;
                int32_t target_le = primary_pa.le;
                for (const auto& pa : pending_assigns) {
                    if (pa.peer->address == hp->address) {
                        same_endpoint = true;
                        target_ls = pa.ls;
                        target_le = pa.le;
                        break;
                    }
                }
                if (same_endpoint) {
                    std::lock_guard<std::mutex> plk(peers_mu_);
                    hp->layer_start = target_ls;
                    hp->layer_end = target_le;
                    hp->standby = (target_le < target_ls);
                    continue;
                }
                const uint64_t seq = next_seq_.fetch_add(1u, std::memory_order_relaxed);
                auto entry = std::make_shared<PendingRpc>();
                entry->seq = seq;
                entry->expected_elems = 0;
                entry->T = 0;
                entry->peer = hp;
                entry->recv_timeout_ms.store(std::max(1000, assign_timeout_ms), std::memory_order_release);

                PeerJob job{};
                job.seq = seq;
                job.opcode = kExpertPoolRpcOpAssignLayers;
                job.assign_start = target_ls;
                job.assign_end = target_le;
                job.pending = entry;
                {
                    std::lock_guard<std::mutex> lk(pending_mu_);
                    pending_[seq] = entry;
                }
                {
                    std::lock_guard<std::mutex> lk(hp->mu);
                    hp->queue.push_back(std::move(job));
                }
                hp->cv.notify_one();
                hedge_assigns.push_back(PendingAssign{hp, seq, target_ls, target_le, entry});
            }
            for (auto& ha : hedge_assigns) {
                bool ok = false;
                {
                    std::unique_lock<std::mutex> lk(pending_mu_);
                    bool finished = pending_cv_.wait_until(lk, deadline, [&]() { return ha.entry->done; });
                    if (finished) {
                        ok = ha.entry->ok;
                        pending_.erase(ha.seq);
                    } else {
                        ha.entry->fenced = true;
                        ok = false;
                    }
                }
                if (ok) {
                    std::lock_guard<std::mutex> plk(peers_mu_);
                    ha.peer->layer_start = ha.ls;
                    ha.peer->layer_end = ha.le;
                    ha.peer->standby = (ha.le < ha.ls);
                }
            }
        }
        return all_ok;
    }

    uint64_t submit_async(
        int layer_idx,
        int T,
        int K,
        const uint16_t* act_bf16,
        const int32_t* ids,
        const float* weights) {
        if (stop_flag_.load(std::memory_order_acquire)) return 0u;
        if (T <= 0 || static_cast<uint32_t>(T) > kExpertPoolMaxTokens ||
            K <= 0 || static_cast<uint32_t>(K) > kExpertPoolMaxTopK ||
            !act_bf16 || !ids || !weights) {
            return 0u;
        }

        const int64_t now_ms = steady_now_ms();
        PeerState* chosen = nullptr;
        std::vector<PeerState*> hedges;
        {
            std::lock_guard<std::mutex> lk(peers_mu_);
            for (const auto& p : peers_) {
                if (!p->is_hedge && peer_accepts_request_locked(p.get(), layer_idx, now_ms, T)) {
                    chosen = p.get();
                    break;
                }
            }
            for (const auto& p : peers_) {
                if (p->is_hedge && peer_accepts_request_locked(p.get(), layer_idx, now_ms, T)) {
                    if (!chosen) {
                        chosen = p.get();
                    } else {
                        hedges.push_back(p.get());
                    }
                }
            }
        }
        if (!chosen) return 0u;

        const uint64_t seq = next_seq_.fetch_add(1u, std::memory_order_relaxed);
        const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(cfg_.hidden_dim);
        const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
        const int est_dl = effective_expert_pool_deadline_ms(cfg_.default_deadline_ms, T);

        auto entry = std::make_shared<PendingRpc>();
        entry->seq = seq;
        entry->expected_elems = act_elems;
        entry->T = T;
        entry->peer = chosen;
        entry->remaining_paths = static_cast<uint32_t>(1u + hedges.size());
        entry->submit_time = std::chrono::steady_clock::now();
        entry->recv_timeout_ms.store(std::max(2000, est_dl + 500), std::memory_order_release);

        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            pending_[seq] = entry;
        }

        const bool is_raced = !hedges.empty();
        auto dispatch_to = [&](PeerState* target, bool is_hedge_send) {
            PeerJob job{};
            job.seq = seq;
            job.opcode = kExpertPoolRpcOpEval;
            job.layer_idx = layer_idx;
            job.T = static_cast<uint32_t>(T);
            job.K = static_cast<uint32_t>(K);
            job.is_hedge_send = is_hedge_send;
            job.use_dedup = is_raced;
            job.act_bf16.assign(act_bf16, act_bf16 + act_elems);
            job.ids.assign(ids, ids + route_elems);
            job.weights.assign(weights, weights + route_elems);
            job.pending = entry;
            {
                std::lock_guard<std::mutex> lk(target->mu);
                target->queue.push_back(std::move(job));
            }
            target->cv.notify_one();
        };

        dispatch_to(chosen, chosen->is_hedge);
        for (PeerState* hp : hedges) {
            hedge_sends_.fetch_add(1u, std::memory_order_relaxed);
            dispatch_to(hp, true);
        }
        return seq;
    }

    bool await_or_fallback(uint64_t seq, uint16_t* out_bf16, int deadline_ms = -1) {
        if (seq == 0u || !out_bf16) {
            local_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const int base_deadline = (deadline_ms > 0) ? deadline_ms : cfg_.default_deadline_ms;
        const auto t0 = std::chrono::steady_clock::now();

        std::shared_ptr<PendingRpc> entry;
        std::vector<uint16_t> result_buf;
        PeerState* winning_peer = nullptr;
        bool ok = false;
        {
            std::unique_lock<std::mutex> lk(pending_mu_);
            auto it = pending_.find(seq);
            if (it == pending_.end()) {
                local_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            entry = it->second;
            const int eff_deadline = effective_expert_pool_deadline_ms(base_deadline, entry->T);
            int desired_recv_ms = std::max(2000, eff_deadline + 500);
            int cur_recv_ms = entry->recv_timeout_ms.load(std::memory_order_acquire);
            while (desired_recv_ms > cur_recv_ms &&
                   !entry->recv_timeout_ms.compare_exchange_weak(cur_recv_ms, desired_recv_ms, std::memory_order_acq_rel)) {
            }
            bool finished = pending_cv_.wait_for(
                lk,
                std::chrono::milliseconds(eff_deadline),
                [&]() { return entry->done; });

            double wait_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            update_wait_ema_locked(wait_ms, entry->winning_peer ? entry->winning_peer : entry->peer);

            if (!finished) {
                entry->fenced = true;
                entry->consumed = true;
                if (entry->remaining_paths == 0u) {
                    pending_.erase(seq);
                }
                if (entry->peer) {
                    uint32_t streak = entry->peer->consecutive_timeouts.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                    if (streak >= kExpertPoolDegradedTimeoutThreshold) {
                        entry->peer->degraded_since_ms.store(steady_now_ms(), std::memory_order_release);
                        entry->peer->degraded.store(true, std::memory_order_release);
                    }
                    entry->peer->timeouts.fetch_add(1u, std::memory_order_relaxed);
                    entry->peer->local_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                }
                timeouts_.fetch_add(1u, std::memory_order_relaxed);
                local_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }

            entry->consumed = true;
            if (entry->remaining_paths == 0u) {
                pending_.erase(seq);
            }
            ok = entry->ok && entry->out_bf16.size() == entry->expected_elems;
            winning_peer = entry->winning_peer ? entry->winning_peer : entry->peer;
            if (ok) {
                result_buf = std::move(entry->out_bf16);
            } else {
                if (entry->peer) {
                    entry->peer->local_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                }
                local_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
        }

        std::memcpy(out_bf16, result_buf.data(), entry->expected_elems * sizeof(uint16_t));
        if (winning_peer) {
            winning_peer->consecutive_timeouts.store(0u, std::memory_order_release);
            winning_peer->degraded.store(false, std::memory_order_release);
            winning_peer->remote_hits.fetch_add(1u, std::memory_order_relaxed);
        }
        remote_hits_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    ExpertPoolTelemetry stats() const {
        ExpertPoolTelemetry t{};
        t.remote_hits = remote_hits_.load(std::memory_order_relaxed);
        t.local_fallbacks = local_fallbacks_.load(std::memory_order_relaxed);
        t.timeouts = timeouts_.load(std::memory_order_relaxed);
        t.reconnects = reconnects_.load(std::memory_order_relaxed);
        t.late_replies_dropped = late_replies_dropped_.load(std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            t.exposed_wait_ms_ema = exposed_wait_ms_ema_;
        }
        return t;
    }

    ExpertPoolTelemetrySnapshot snapshot_telemetry() const {
        ExpertPoolTelemetrySnapshot snap{};
        {
            std::lock_guard<std::mutex> plk(peers_mu_);
            std::lock_guard<std::mutex> rlk(pending_mu_);
            snap.peers.reserve(peers_.size());
            snap.totals.total_peers = static_cast<uint32_t>(peers_.size());
            snap.totals.remote_hits = remote_hits_.load(std::memory_order_relaxed);
            snap.totals.local_fallbacks = local_fallbacks_.load(std::memory_order_relaxed);
            snap.totals.timeouts = timeouts_.load(std::memory_order_relaxed);
            snap.totals.reconnects = reconnects_.load(std::memory_order_relaxed);
            snap.totals.late_replies_dropped = late_replies_dropped_.load(std::memory_order_relaxed);
            snap.totals.exposed_wait_ms_ema = exposed_wait_ms_ema_;
            snap.totals.wire_bytes_raw = wire_bytes_raw_.load(std::memory_order_relaxed);
            snap.totals.wire_bytes_sent = wire_bytes_sent_.load(std::memory_order_relaxed);
            snap.totals.udp_fec_frames_sent = udp_fec_frames_sent_.load(std::memory_order_relaxed);
            snap.totals.udp_fec_frames_recv = udp_fec_frames_recv_.load(std::memory_order_relaxed);
            snap.totals.udp_fec_recoveries = udp_fec_recoveries_.load(std::memory_order_relaxed);
            snap.totals.udp_fec_tcp_fallbacks = udp_fec_tcp_fallbacks_.load(std::memory_order_relaxed);
            snap.totals.hedge_sends = hedge_sends_.load(std::memory_order_relaxed);
            snap.totals.hedge_wins = hedge_wins_.load(std::memory_order_relaxed);
            snap.totals.hedge_dedup_drops = hedge_dedup_drops_.load(std::memory_order_relaxed);
            snap.totals.primary_rtt_ema_ms = primary_rtt_ema_ms_;
            snap.totals.hedge_rtt_ema_ms = hedge_rtt_ema_ms_;
            EpWireQuantMode reported_qmode = EpWireQuantMode::None;
            for (const auto& p : peers_) {
                ExpertPoolPeerTelemetry pt{};
                pt.address = p->address;
                pt.role = p->is_hedge ? "hedge" : "peer";
                pt.backend_id = p->backend_id;
                const bool conn = p->connected.load(std::memory_order_acquire);
                const bool deg = p->degraded.load(std::memory_order_acquire);
                if (conn && reported_qmode == EpWireQuantMode::None &&
                    p->negotiated_wire_quant != EpWireQuantMode::None) {
                    reported_qmode = p->negotiated_wire_quant;
                }
                if (!conn) {
                    pt.status = ExpertPoolNodeStatus::Offline;
                    snap.totals.offline_peers += 1u;
                } else if (deg) {
                    pt.status = ExpertPoolNodeStatus::Degraded;
                    snap.totals.degraded_peers += 1u;
                } else {
                    pt.status = ExpertPoolNodeStatus::Online;
                    snap.totals.online_peers += 1u;
                    if (!p->is_hedge) {
                        snap.totals.cluster_gpu_mem_used_bytes += p->gpu_mem_used_bytes;
                        snap.totals.cluster_gpu_mem_total_bytes += p->gpu_mem_total_bytes;
                        snap.totals.cluster_bw_gbps += p->bw_gbps;
                    }
                }
                pt.layer_start = p->layer_start;
                pt.layer_end = p->layer_end;
                pt.gpu_mem_used_bytes = p->gpu_mem_used_bytes;
                pt.gpu_mem_total_bytes = p->gpu_mem_total_bytes;
                pt.bw_gbps = p->bw_gbps;
                pt.remote_hits = p->remote_hits.load(std::memory_order_relaxed);
                pt.local_fallbacks = p->local_fallbacks.load(std::memory_order_relaxed);
                pt.timeouts = p->timeouts.load(std::memory_order_relaxed);
                pt.reconnects = p->reconnects.load(std::memory_order_relaxed);
                pt.late_replies_dropped = p->late_replies_dropped.load(std::memory_order_relaxed);
                pt.exposed_wait_ms_ema = p->exposed_wait_ms_ema;
                snap.peers.push_back(std::move(pt));
            }
            snap.totals.wire_quant_mode = ep_wire_quant_mode_name(reported_qmode);
        }
        return snap;
    }

    int default_deadline_ms() const { return cfg_.default_deadline_ms; }

private:
    struct PeerState;

    struct PendingRpc {
        uint64_t seq = 0;
        size_t expected_elems = 0;
        int T = 0;
        PeerState* peer = nullptr;
        PeerState* winning_peer = nullptr;
        uint32_t remaining_paths = 1u;
        std::chrono::steady_clock::time_point submit_time = std::chrono::steady_clock::now();
        std::atomic<int> recv_timeout_ms{2000};
        bool done = false;
        bool ok = false;
        bool fenced = false;
        bool consumed = false;
        std::vector<uint16_t> out_bf16;
    };

    struct PeerJob {
        uint64_t seq = 0;
        uint32_t opcode = kExpertPoolRpcOpEval;
        int layer_idx = 0;
        int32_t assign_start = 0;
        int32_t assign_end = -1;
        uint32_t T = 0;
        uint32_t K = 0;
        bool is_hedge_send = false;
        bool use_dedup = false;
        std::vector<uint16_t> act_bf16;
        std::vector<int32_t> ids;
        std::vector<float> weights;
        std::shared_ptr<PendingRpc> pending;
    };

    struct PeerState {
        std::string host;
        uint16_t port = 0;
        std::string address;
        bool is_hedge = false;
        int32_t layer_start = 0;
        int32_t layer_end = 0;
        bool standby = false;
        uint32_t max_chunk = 0;
        uint16_t backend_id = 0;
        uint64_t gpu_mem_used_bytes = 0;
        uint64_t gpu_mem_total_bytes = 0;
        float bw_gbps = 0.0f;
        EpWireQuantMode negotiated_wire_quant = EpWireQuantMode::None;
        bool supports_hedge_dedup = false;
        bool udp_fec_ready = false;
        uint16_t peer_udp_port = 0;
        socket_t udp_fd = kInvalidSocket;
        sockaddr_in udp_peer_addr{};
        EpUdpFecReassembler udp_reassembler{16u};
        socket_t fd = kInvalidSocket;
        ink::ws::WsConnState ws_state{};
        std::atomic<bool> connected{false};
        std::atomic<bool> degraded{false};
        std::atomic<bool> incompatible{false};
        std::atomic<uint32_t> consecutive_timeouts{0};
        std::atomic<int64_t> degraded_since_ms{0};
        std::atomic<uint64_t> remote_hits{0};
        std::atomic<uint64_t> local_fallbacks{0};
        std::atomic<uint64_t> timeouts{0};
        std::atomic<uint64_t> reconnects{0};
        std::atomic<uint64_t> reconnect_attempts{0};
        std::atomic<uint64_t> late_replies_dropped{0};
        double exposed_wait_ms_ema = 0.0;
        bool ema_initialized = false;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<PeerJob> queue;
        std::thread worker;
    };

    static int64_t steady_now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool peer_accepts_request_locked(const PeerState* p, int layer_idx, int64_t now_ms, int T = 0) const {
        if (!p || !p->connected.load(std::memory_order_acquire)) return false;
        if (layer_idx < p->layer_start || layer_idx > p->layer_end) return false;
        if (T > 0 && p->max_chunk > 0u && static_cast<uint32_t>(T) > p->max_chunk) return false;
        if (!p->degraded.load(std::memory_order_acquire)) return true;
        int64_t since = p->degraded_since_ms.load(std::memory_order_acquire);
        return (now_ms - since) >= static_cast<int64_t>(std::max(1, cfg_.degraded_probe_ms));
    }

    ExpertPoolClientConfig cfg_;
    uint16_t session_id_ = 1u;
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> next_seq_{1u};

    mutable std::mutex peers_mu_;
    std::vector<std::unique_ptr<PeerState>> peers_;
    std::unordered_set<std::string> incompatible_peers_;

    mutable std::mutex pending_mu_;
    std::condition_variable pending_cv_;
    std::unordered_map<uint64_t, std::shared_ptr<PendingRpc>> pending_;
    double exposed_wait_ms_ema_ = 0.0;
    bool ema_initialized_ = false;
    double primary_rtt_ema_ms_ = 0.0;
    bool primary_rtt_initialized_ = false;
    double hedge_rtt_ema_ms_ = 0.0;
    bool hedge_rtt_initialized_ = false;

    std::atomic<uint64_t> remote_hits_{0};
    std::atomic<uint64_t> local_fallbacks_{0};
    std::atomic<uint64_t> timeouts_{0};
    std::atomic<uint64_t> reconnects_{0};
    std::atomic<uint64_t> late_replies_dropped_{0};
    std::atomic<uint64_t> wire_bytes_raw_{0};
    std::atomic<uint64_t> wire_bytes_sent_{0};
    std::atomic<uint64_t> udp_fec_frames_sent_{0};
    std::atomic<uint64_t> udp_fec_frames_recv_{0};
    std::atomic<uint64_t> udp_fec_recoveries_{0};
    std::atomic<uint64_t> udp_fec_tcp_fallbacks_{0};
    std::atomic<uint64_t> hedge_sends_{0};
    std::atomic<uint64_t> hedge_wins_{0};
    std::atomic<uint64_t> hedge_dedup_drops_{0};

    void close_peer_udp(PeerState* peer) {
        if (!peer) return;
        if (peer->udp_fd != kInvalidSocket) {
            ink::win32::close_socket(peer->udp_fd);
            peer->udp_fd = kInvalidSocket;
        }
        peer->udp_fec_ready = false;
        peer->peer_udp_port = 0u;
        peer->udp_reassembler.clear();
    }

    void init_peer_udp(PeerState* peer, uint16_t udp_port) {
        close_peer_udp(peer);
        if (!peer || !cfg_.udp_fec_enabled || udp_port == 0u) return;
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_DGRAM;
        addrinfo* res = nullptr;
        const std::string port_s = std::to_string(udp_port);
        if (::getaddrinfo(peer->host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
            return;
        }
        socket_t ufd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (ufd == kInvalidSocket) {
            ::freeaddrinfo(res);
            return;
        }
        sockaddr_in local_addr{};
        local_addr.sin_family = AF_INET;
        local_addr.sin_addr.s_addr = INADDR_ANY;
        local_addr.sin_port = htons(0u);
        if (::bind(ufd, reinterpret_cast<sockaddr*>(&local_addr), sizeof(local_addr)) != 0) {
            ink::win32::close_socket(ufd);
            ::freeaddrinfo(res);
            return;
        }
        expert_pool_detail::set_udp_nonblock(ufd);
        std::memcpy(&peer->udp_peer_addr, res->ai_addr, sizeof(sockaddr_in));
        ::freeaddrinfo(res);
        peer->udp_fd = ufd;
        peer->peer_udp_port = udp_port;
        peer->udp_fec_ready = true;
    }

    void apply_handshake_to_peer_locked(PeerState* peer, const ExpertPoolHandshake& hs) {
        peer->layer_start = hs.layer_start;
        peer->layer_end = hs.layer_end;
        peer->standby = ((hs.flags & kExpertPoolFlagStandby) != 0u);
        peer->max_chunk = hs.max_chunk;
        peer->backend_id = hs.backend_id;
        peer->gpu_mem_used_bytes = hs.gpu_mem_used_bytes;
        peer->gpu_mem_total_bytes = hs.gpu_mem_total_bytes;
        peer->bw_gbps = hs.bw_gbps;
        peer->negotiated_wire_quant = ep_negotiate_wire_quant(
            cfg_.wire_quant_mode, ep_wire_quant_from_handshake_flags(hs.flags));
        peer->supports_hedge_dedup = ((hs.flags & kExpertPoolFlagHedgeDedup) != 0u);
        const uint16_t peer_uport = ((hs.flags & kExpertPoolFlagUdpFec) != 0u)
            ? static_cast<uint16_t>(hs.reserved3 & 0xFFFFu)
            : static_cast<uint16_t>(0u);
        if (cfg_.udp_fec_enabled && peer_uport > 0u) {
            init_peer_udp(peer, peer_uport);
        } else {
            close_peer_udp(peer);
        }
    }

    void update_path_rtt_ema_locked(double ms, bool is_hedge_path) {
        if (!std::isfinite(ms) || ms < 0.0) return;
        if (is_hedge_path) {
            if (!hedge_rtt_initialized_) {
                hedge_rtt_ema_ms_ = ms;
                hedge_rtt_initialized_ = true;
            } else {
                hedge_rtt_ema_ms_ = 0.2 * ms + 0.8 * hedge_rtt_ema_ms_;
            }
        } else {
            if (!primary_rtt_initialized_) {
                primary_rtt_ema_ms_ = ms;
                primary_rtt_initialized_ = true;
            } else {
                primary_rtt_ema_ms_ = 0.2 * ms + 0.8 * primary_rtt_ema_ms_;
            }
        }
    }

    void update_wait_ema_locked(double ms, PeerState* peer) {
        if (!ema_initialized_) {
            exposed_wait_ms_ema_ = ms;
            ema_initialized_ = true;
        } else {
            exposed_wait_ms_ema_ = 0.2 * ms + 0.8 * exposed_wait_ms_ema_;
        }
        if (peer) {
            if (!peer->ema_initialized) {
                peer->exposed_wait_ms_ema = ms;
                peer->ema_initialized = true;
            } else {
                peer->exposed_wait_ms_ema = 0.2 * ms + 0.8 * peer->exposed_wait_ms_ema;
            }
        }
    }

    enum class ExpertPoolHandshakeResult {
        Ok,
        IoError,
        Incompatible
    };

    ExpertPoolHandshakeResult read_and_validate_handshake(
        socket_t fd,
        ExpertPoolHandshake& hs,
        const std::string& peer_addr,
        ink::ws::WsConnState* ws = nullptr) {
        if (!expert_pool_detail::recv_all_poll(fd, &hs, sizeof(hs), &stop_flag_, cfg_.connect_timeout_ms, ws)) {
            return ExpertPoolHandshakeResult::IoError;
        }
        hs.quant_format[sizeof(hs.quant_format) - 1] = '\0';
        const std::string peer_quant(hs.quant_format);
        if (hs.magic != kExpertPoolMagic || hs.protocol_version != kExpertPoolProtocolVersion) {
            fprintf(stderr,
                    "[expert-pool] peer %s protocol mismatch (magic=0x%08x version=%u) — refusing incompatible peer and disabling auto-reconnect\n",
                    peer_addr.c_str(), hs.magic, static_cast<unsigned>(hs.protocol_version));
            return ExpertPoolHandshakeResult::Incompatible;
        }
        const bool digest_mismatch = (hs.weight_digest_u64 != cfg_.weight_digest_u64);
        const bool quant_mismatch = (!cfg_.quant_format.empty() && cfg_.quant_format != peer_quant);
        if (digest_mismatch || quant_mismatch) {
            fprintf(stderr,
                    "[expert-pool] peer %s digest mismatch (local=0x%016llx, peer=0x%016llx, local_quant=%s, peer_quant=%s) — refusing incompatible checkpoint and disabling auto-reconnect\n",
                    peer_addr.c_str(),
                    static_cast<unsigned long long>(cfg_.weight_digest_u64),
                    static_cast<unsigned long long>(hs.weight_digest_u64),
                    cfg_.quant_format.empty() ? "any" : cfg_.quant_format.c_str(),
                    peer_quant.empty() ? "unknown" : peer_quant.c_str());
            return ExpertPoolHandshakeResult::Incompatible;
        }
        if (hs.hidden_dim != cfg_.hidden_dim || hs.num_experts != cfg_.num_experts) {
            fprintf(stderr,
                    "[expert-pool] peer %s digest mismatch (local=0x%016llx, peer=0x%016llx, local_quant=%s, peer_quant=%s, local_shape=%ux%u, peer_shape=%ux%u) — refusing incompatible checkpoint and disabling auto-reconnect\n",
                    peer_addr.c_str(),
                    static_cast<unsigned long long>(cfg_.weight_digest_u64),
                    static_cast<unsigned long long>(hs.weight_digest_u64),
                    cfg_.quant_format.empty() ? "any" : cfg_.quant_format.c_str(),
                    peer_quant.empty() ? "unknown" : peer_quant.c_str(),
                    cfg_.hidden_dim, cfg_.num_experts, hs.hidden_dim, hs.num_experts);
            return ExpertPoolHandshakeResult::Incompatible;
        }
        if ((hs.flags & kExpertPoolFlagStandby) == 0u) {
            if (hs.layer_start < 0 || hs.layer_end < hs.layer_start) {
                fprintf(stderr,
                        "[expert-pool] peer %s invalid layer range (%d..%d) — refusing incompatible peer and disabling auto-reconnect\n",
                        peer_addr.c_str(), hs.layer_start, hs.layer_end);
                return ExpertPoolHandshakeResult::Incompatible;
            }
        }
        return ExpertPoolHandshakeResult::Ok;
    }

    void fail_rpc(uint64_t seq) {
        std::lock_guard<std::mutex> lk(pending_mu_);
        auto it = pending_.find(seq);
        if (it == pending_.end()) return;
        auto& entry = it->second;
        if (entry->remaining_paths > 0u) --entry->remaining_paths;
        if (entry->fenced || entry->consumed) {
            if (entry->remaining_paths == 0u) pending_.erase(it);
            return;
        }
        if (entry->done) {
            return;
        }
        if (entry->remaining_paths == 0u) {
            entry->done = true;
            entry->ok = false;
            pending_cv_.notify_all();
        }
    }

    void complete_rpc(
        uint64_t seq,
        bool ok,
        std::vector<uint16_t>&& out,
        bool from_hedge = false,
        PeerState* responder = nullptr,
        double path_rtt_ms = -1.0) {
        std::lock_guard<std::mutex> lk(pending_mu_);
        auto it = pending_.find(seq);
        if (it == pending_.end()) return;
        auto& entry = it->second;
        if (path_rtt_ms >= 0.0) {
            update_path_rtt_ema_locked(path_rtt_ms, from_hedge);
        }
        if (entry->remaining_paths > 0u) --entry->remaining_paths;
        if (entry->fenced) {
            late_replies_dropped_.fetch_add(1u, std::memory_order_relaxed);
            if (responder) {
                responder->late_replies_dropped.fetch_add(1u, std::memory_order_relaxed);
            } else if (entry->peer) {
                entry->peer->late_replies_dropped.fetch_add(1u, std::memory_order_relaxed);
            }
            if (entry->remaining_paths == 0u) pending_.erase(it);
            return;
        }
        if (entry->done) {
            hedge_dedup_drops_.fetch_add(1u, std::memory_order_relaxed);
            if (entry->remaining_paths == 0u && entry->consumed) pending_.erase(it);
            return;
        }
        if (ok) {
            entry->out_bf16 = std::move(out);
            entry->ok = true;
            entry->done = true;
            entry->winning_peer = responder ? responder : entry->peer;
            if (from_hedge) {
                hedge_wins_.fetch_add(1u, std::memory_order_relaxed);
            }
            pending_cv_.notify_all();
        } else if (entry->remaining_paths == 0u) {
            entry->ok = false;
            entry->done = true;
            pending_cv_.notify_all();
        }
    }

    void fail_all_queued(PeerState* peer) {
        std::deque<PeerJob> dropped;
        {
            std::lock_guard<std::mutex> lk(peer->mu);
            dropped.swap(peer->queue);
        }
        for (const auto& j : dropped) {
            fail_rpc(j.seq);
        }
    }

    void sleep_interruptible_ms(int ms) {
        int rem = ms;
        while (rem > 0 && !stop_flag_.load(std::memory_order_acquire)) {
            int step = std::min(rem, 10);
            std::this_thread::sleep_for(std::chrono::milliseconds(step));
            rem -= step;
        }
    }

    void peer_worker_loop(PeerState* peer) {
        int backoff_ms = std::max(10, cfg_.reconnect_initial_ms);

        while (!stop_flag_.load(std::memory_order_acquire)) {
            if (peer->incompatible.load(std::memory_order_acquire)) {
                break;
            }
            if (!peer->connected.load(std::memory_order_acquire)) {
                sleep_interruptible_ms(backoff_ms);
                if (stop_flag_.load(std::memory_order_acquire)) break;

                peer->reconnect_attempts.fetch_add(1u, std::memory_order_relaxed);
                socket_t nfd = expert_pool_detail::connect_tcp_with_timeout(
                    peer->host, peer->port, cfg_.connect_timeout_ms, &stop_flag_);
                if (nfd != kInvalidSocket) {
                    peer->ws_state.reset();
                    peer->ws_state.is_client = true;
                    ink::ws::WsConnState* ws_ptr = cfg_.ws_enabled ? &peer->ws_state : nullptr;
                    const bool ws_ok = !cfg_.ws_enabled ||
                        expert_pool_detail::ws_client_handshake_poll(
                            nfd, peer->host, peer->port, cfg_.connect_timeout_ms, &stop_flag_);
                    ExpertPoolHandshake hs{};
                    const ExpertPoolHandshakeResult hres = ws_ok
                        ? read_and_validate_handshake(nfd, hs, peer->address, ws_ptr)
                        : ExpertPoolHandshakeResult::IoError;
                    if (hres == ExpertPoolHandshakeResult::Ok) {
                        {
                            std::lock_guard<std::mutex> plk(peers_mu_);
                            apply_handshake_to_peer_locked(peer, hs);
                        }
                        {
                            std::lock_guard<std::mutex> lk(peer->mu);
                            peer->fd = nfd;
                        }
                        peer->consecutive_timeouts.store(0u, std::memory_order_release);
                        peer->degraded.store(false, std::memory_order_release);
                        peer->connected.store(true, std::memory_order_release);
                        peer->reconnects.fetch_add(1u, std::memory_order_relaxed);
                        reconnects_.fetch_add(1u, std::memory_order_relaxed);
                        backoff_ms = std::max(10, cfg_.reconnect_initial_ms);
                        continue;
                    }
                    expert_pool_detail::shutdown_and_close(nfd);
                    if (hres == ExpertPoolHandshakeResult::Incompatible) {
                        peer->incompatible.store(true, std::memory_order_release);
                        {
                            std::lock_guard<std::mutex> plk(peers_mu_);
                            incompatible_peers_.insert(peer->address);
                        }
                        break;
                    }
                }
                backoff_ms = std::min(std::max(backoff_ms * 2, 10), std::max(cfg_.reconnect_max_ms, backoff_ms));
                continue;
            }

            PeerJob job{};
            {
                std::unique_lock<std::mutex> lk(peer->mu);
                peer->cv.wait_for(lk, std::chrono::milliseconds(25), [&]() {
                    return stop_flag_.load(std::memory_order_acquire) || !peer->queue.empty();
                });
                if (stop_flag_.load(std::memory_order_acquire)) break;
                if (peer->queue.empty()) {
                    if (cfg_.ws_enabled) {
                        socket_t idle_fd = peer->fd;
                        lk.unlock();
                        if (idle_fd != kInvalidSocket &&
                            expert_pool_detail::socket_has_readable_data_nonblocking(idle_fd)) {
                            const auto pr = expert_pool_detail::ws_pump_one_frame_poll(
                                idle_fd, &peer->ws_state, 2000, &stop_flag_);
                            if (pr == ink::ws::PumpResult::Closed) {
                                peer->connected.store(false, std::memory_order_release);
                                peer->degraded.store(true, std::memory_order_release);
                                peer->consecutive_timeouts.store(0u, std::memory_order_release);
                                std::lock_guard<std::mutex> flk(peer->mu);
                                if (peer->fd != kInvalidSocket) {
                                    expert_pool_detail::shutdown_and_close(peer->fd);
                                    peer->fd = kInvalidSocket;
                                }
                            }
                        }
                    }
                    continue;
                }
                job = std::move(peer->queue.front());
                peer->queue.pop_front();
            }

            socket_t fd = kInvalidSocket;
            {
                std::lock_guard<std::mutex> lk(peer->mu);
                fd = peer->fd;
            }

            ink::ws::WsConnState* ws_ptr = cfg_.ws_enabled ? &peer->ws_state : nullptr;
            const std::atomic<int>* dyn_timeout = job.pending ? &job.pending->recv_timeout_ms : nullptr;
            if (job.opcode == kExpertPoolRpcOpAssignLayers) {
                ExpertPoolRpcRequestHeader req{};
                req.request_seq = job.seq;
                req.layer_idx = job.assign_start;
                req.T = 0;
                req.K = 0;
                req.opcode = kExpertPoolRpcOpAssignLayers;
                req.weight_digest_tag = cfg_.weight_digest_u64;
                ExpertPoolAssignLayersPayload payload{};
                payload.layer_start = job.assign_start;
                payload.layer_end = job.assign_end;
                bool io_ok = (fd != kInvalidSocket) &&
                             expert_pool_detail::send_all_poll_dynamic(fd, &req, sizeof(req), &stop_flag_, dyn_timeout, ws_ptr) &&
                             expert_pool_detail::send_all_poll_dynamic(fd, &payload, sizeof(payload), &stop_flag_, dyn_timeout, ws_ptr);
                ExpertPoolRpcResponseHeader resp{};
                if (io_ok) {
                    io_ok = expert_pool_detail::recv_all_poll_dynamic(fd, &resp, sizeof(resp), &stop_flag_, dyn_timeout, ws_ptr);
                }
                if (io_ok && resp.request_seq == job.seq) {
                    complete_rpc(job.seq, resp.status == static_cast<uint32_t>(ExpertPoolStatus::Ok), {});
                    continue;
                }
                peer->connected.store(false, std::memory_order_release);
                peer->degraded.store(true, std::memory_order_release);
                peer->consecutive_timeouts.store(0u, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(peer->mu);
                    if (peer->fd != kInvalidSocket) {
                        expert_pool_detail::shutdown_and_close(peer->fd);
                        peer->fd = kInvalidSocket;
                    }
                }
                fail_rpc(job.seq);
                fail_all_queued(peer);
                continue;
            }

            const auto path_t0 = std::chrono::steady_clock::now();
            const EpWireQuantMode qmode = peer->negotiated_wire_quant;
            const size_t act_raw_bytes = job.act_bf16.size() * sizeof(uint16_t);
            std::vector<uint8_t> act_wire;
            const void* act_send_ptr = job.act_bf16.data();
            size_t act_send_bytes = act_raw_bytes;
            if (qmode != EpWireQuantMode::None) {
                ep_quantize_rows_bf16(job.act_bf16.data(), job.T, cfg_.hidden_dim, qmode, act_wire);
                act_send_ptr = act_wire.data();
                act_send_bytes = act_wire.size();
            }
            wire_bytes_raw_.fetch_add(act_raw_bytes, std::memory_order_relaxed);
            wire_bytes_sent_.fetch_add(act_send_bytes, std::memory_order_relaxed);

            ExpertPoolRpcRequestHeader req{};
            req.request_seq = job.seq;
            req.layer_idx = job.layer_idx;
            req.T = job.T;
            req.K = job.K;
            req.opcode = kExpertPoolRpcOpEval | ep_rpc_flags_for_wire_quant(qmode);
            if (job.use_dedup && peer->supports_hedge_dedup) {
                req.opcode |= (job.is_hedge_send ? kExpertPoolRpcFlagHedgePath : 0u) |
                              (static_cast<uint32_t>(session_id_) << kExpertPoolRpcSessionShift);
            }
            req.weight_digest_tag = cfg_.weight_digest_u64;

            if (cfg_.udp_fec_enabled && peer->udp_fec_ready && peer->udp_fd != kInvalidSocket) {
                const size_t ids_bytes = job.ids.size() * sizeof(int32_t);
                const size_t wts_bytes = job.weights.size() * sizeof(float);
                const size_t req_udp_bytes = sizeof(req) + act_send_bytes + ids_bytes + wts_bytes;
                const size_t expected_resp_udp_bytes =
                    sizeof(ExpertPoolRpcResponseHeader) +
                    static_cast<size_t>(job.T) * ep_wire_quant_row_bytes(cfg_.hidden_dim, qmode);
                if (req_udp_bytes <= cfg_.udp_fec_max_payload_bytes &&
                    expected_resp_udp_bytes <= cfg_.udp_fec_max_payload_bytes) {
                    std::vector<uint8_t> udp_req(req_udp_bytes);
                    size_t off = 0u;
                    std::memcpy(udp_req.data() + off, &req, sizeof(req));
                    off += sizeof(req);
                    if (act_send_bytes > 0u) {
                        std::memcpy(udp_req.data() + off, act_send_ptr, act_send_bytes);
                        off += act_send_bytes;
                    }
                    if (ids_bytes > 0u) {
                        std::memcpy(udp_req.data() + off, job.ids.data(), ids_bytes);
                        off += ids_bytes;
                    }
                    if (wts_bytes > 0u) {
                        std::memcpy(udp_req.data() + off, job.weights.data(), wts_bytes);
                    }
                    std::vector<std::vector<uint8_t>> pkts;
                    if (ep_udp_fec_encode(job.seq, kEpUdpFecMsgRequest, udp_req.data(), udp_req.size(), pkts)) {
                        const int drop_mask = cfg_.udp_fec_drop_shard_mask_for_test;
                        for (size_t si = 0; si < pkts.size(); ++si) {
                            if (drop_mask != 0 && si < 31u && ((drop_mask & (1 << si)) != 0)) {
                                continue;
                            }
                            (void)::sendto(
                                peer->udp_fd,
                                reinterpret_cast<const char*>(pkts[si].data()),
                                static_cast<int>(pkts[si].size()),
                                0,
                                reinterpret_cast<const sockaddr*>(&peer->udp_peer_addr),
                                sizeof(peer->udp_peer_addr));
                        }
                        udp_fec_frames_sent_.fetch_add(1u, std::memory_order_relaxed);

                        const auto udp_deadline = std::chrono::steady_clock::now() +
                            std::chrono::milliseconds(std::max(2, cfg_.udp_fec_timeout_ms));
                        bool udp_got = false;
                        bool udp_recovered = false;
                        EpUdpFecFrame resp_frame{};
                        uint8_t rx_buf[sizeof(EpUdpFecShardHeader) + kEpUdpFecShardBytes + 64u];
                        while (!stop_flag_.load(std::memory_order_acquire)) {
                            const int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                udp_deadline - std::chrono::steady_clock::now()).count());
                            if (rem_ms <= 0) break;
                            pollfd upfd{};
                            upfd.fd = peer->udp_fd;
                            upfd.events = POLLIN;
#ifdef _WIN32
                            int upr = ::WSAPoll(&upfd, 1, std::min(rem_ms, 10));
#else
                            int upr = ::poll(&upfd, 1, std::min(rem_ms, 10));
#endif
                            if (upr <= 0) continue;
                            while (true) {
                                sockaddr_in from{};
                                socklen_t flen = sizeof(from);
                                auto rr = ::recvfrom(
                                    peer->udp_fd, reinterpret_cast<char*>(rx_buf), sizeof(rx_buf), 0,
                                    reinterpret_cast<sockaddr*>(&from), &flen);
                                if (rr <= 0) break;
                                if (from.sin_addr.s_addr != peer->udp_peer_addr.sin_addr.s_addr) continue;
                                bool rec = false;
                                EpUdpFecFrame cand{};
                                if (peer->udp_reassembler.ingest_packet(rx_buf, static_cast<size_t>(rr), cand, rec)) {
                                    if (cand.msg_type == kEpUdpFecMsgResponse && cand.frame_seq == job.seq) {
                                        resp_frame = std::move(cand);
                                        udp_recovered = rec;
                                        udp_got = true;
                                        break;
                                    }
                                }
                            }
                            if (udp_got) break;
                        }

                        if (udp_got && resp_frame.payload.size() >= sizeof(ExpertPoolRpcResponseHeader)) {
                            udp_fec_frames_recv_.fetch_add(1u, std::memory_order_relaxed);
                            if (udp_recovered) {
                                udp_fec_recoveries_.fetch_add(1u, std::memory_order_relaxed);
                            }
                            ExpertPoolRpcResponseHeader uresp{};
                            std::memcpy(&uresp, resp_frame.payload.data(), sizeof(uresp));
                            if (uresp.request_seq == job.seq) {
                                const double path_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - path_t0).count();
                                if (uresp.status == static_cast<uint32_t>(ExpertPoolStatus::Ok) &&
                                    uresp.T == job.T && uresp.hidden_dim == cfg_.hidden_dim) {
                                    const EpWireQuantMode resp_qmode = ep_wire_quant_from_resp_flags(uresp.reserved);
                                    const size_t resp_wire_bytes =
                                        static_cast<size_t>(uresp.T) * ep_wire_quant_row_bytes(cfg_.hidden_dim, resp_qmode);
                                    if (resp_frame.payload.size() == sizeof(uresp) + resp_wire_bytes) {
                                        std::vector<uint16_t> uout(static_cast<size_t>(uresp.T) * static_cast<size_t>(cfg_.hidden_dim));
                                        if (ep_dequantize_rows_bf16(
                                                resp_frame.payload.data() + sizeof(uresp),
                                                resp_wire_bytes,
                                                uresp.T,
                                                cfg_.hidden_dim,
                                                resp_qmode,
                                                uout.data())) {
                                            wire_bytes_raw_.fetch_add(uout.size() * sizeof(uint16_t), std::memory_order_relaxed);
                                            wire_bytes_sent_.fetch_add(resp_wire_bytes, std::memory_order_relaxed);
                                            complete_rpc(job.seq, true, std::move(uout), job.is_hedge_send, peer, path_ms);
                                            continue;
                                        }
                                    }
                                } else if (uresp.status != static_cast<uint32_t>(ExpertPoolStatus::Ok)) {
                                    complete_rpc(job.seq, false, {}, job.is_hedge_send, peer, path_ms);
                                    continue;
                                }
                            }
                        }
                        udp_fec_tcp_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        udp_fec_tcp_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                    }
                } else {
                    udp_fec_tcp_fallbacks_.fetch_add(1u, std::memory_order_relaxed);
                }
            }

            bool io_ok = (fd != kInvalidSocket) &&
                         expert_pool_detail::send_all_poll_dynamic(fd, &req, sizeof(req), &stop_flag_, dyn_timeout, ws_ptr) &&
                         expert_pool_detail::send_all_poll_dynamic(fd, act_send_ptr, act_send_bytes, &stop_flag_, dyn_timeout, ws_ptr) &&
                         expert_pool_detail::send_all_poll_dynamic(fd, job.ids.data(), job.ids.size() * sizeof(int32_t), &stop_flag_, dyn_timeout, ws_ptr) &&
                         expert_pool_detail::send_all_poll_dynamic(fd, job.weights.data(), job.weights.size() * sizeof(float), &stop_flag_, dyn_timeout, ws_ptr);

            ExpertPoolRpcResponseHeader resp{};
            std::vector<uint16_t> out_buf;
            if (io_ok) {
                io_ok = expert_pool_detail::recv_all_poll_dynamic(fd, &resp, sizeof(resp), &stop_flag_, dyn_timeout, ws_ptr);
            }
            if (io_ok) {
                if (resp.request_seq != job.seq) {
                    io_ok = false;
                } else if (resp.status == static_cast<uint32_t>(ExpertPoolStatus::Ok)) {
                    if (resp.T != job.T || resp.hidden_dim != cfg_.hidden_dim) {
                        io_ok = false;
                    } else {
                        const EpWireQuantMode resp_qmode = ep_wire_quant_from_resp_flags(resp.reserved);
                        const size_t out_elems = static_cast<size_t>(resp.T) * static_cast<size_t>(resp.hidden_dim);
                        const size_t out_raw_bytes = out_elems * sizeof(uint16_t);
                        out_buf.resize(out_elems);
                        if (resp_qmode == EpWireQuantMode::None) {
                            io_ok = expert_pool_detail::recv_all_poll_dynamic(
                                fd, out_buf.data(), out_raw_bytes, &stop_flag_, dyn_timeout, ws_ptr);
                            if (io_ok) {
                                wire_bytes_raw_.fetch_add(out_raw_bytes, std::memory_order_relaxed);
                                wire_bytes_sent_.fetch_add(out_raw_bytes, std::memory_order_relaxed);
                            }
                        } else {
                            const size_t out_wire_bytes = static_cast<size_t>(resp.T) * ep_wire_quant_row_bytes(resp.hidden_dim, resp_qmode);
                            std::vector<uint8_t> out_wire(out_wire_bytes);
                            io_ok = expert_pool_detail::recv_all_poll_dynamic(
                                fd, out_wire.data(), out_wire_bytes, &stop_flag_, dyn_timeout, ws_ptr) &&
                                ep_dequantize_rows_bf16(out_wire.data(), out_wire_bytes, resp.T, resp.hidden_dim, resp_qmode, out_buf.data());
                            if (io_ok) {
                                wire_bytes_raw_.fetch_add(out_raw_bytes, std::memory_order_relaxed);
                                wire_bytes_sent_.fetch_add(out_wire_bytes, std::memory_order_relaxed);
                            }
                        }
                    }
                } else {
                    const double path_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - path_t0).count();
                    complete_rpc(job.seq, false, {}, job.is_hedge_send, peer, path_ms);
                    continue;
                }
            }

            if (io_ok) {
                const double path_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - path_t0).count();
                complete_rpc(job.seq, true, std::move(out_buf), job.is_hedge_send, peer, path_ms);
            } else {
                peer->connected.store(false, std::memory_order_release);
                peer->degraded.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(peer->mu);
                    if (peer->fd != kInvalidSocket) {
                        expert_pool_detail::shutdown_and_close(peer->fd);
                        peer->fd = kInvalidSocket;
                    }
                    close_peer_udp(peer);
                }
                fail_rpc(job.seq);
                fail_all_queued(peer);
            }
        }
    }
};

}
