#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

inline constexpr uint8_t kFitqMagic[4] = {'F', 'I', 'T', 'Q'};
inline constexpr uint32_t kFitqVersion = 1u;
inline constexpr size_t kFitqPrefixBytes = 16u;
inline constexpr size_t kFitqAlignment = 64u;
inline constexpr uint64_t kFitqMaxHeaderBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kFitqMaxRotIn = 4096u;
inline constexpr uint32_t kFitqMaxRotOut = 128u;

enum class FitqKind : uint8_t {
    Packed,
    PackedRow,
    Plain8,
    Int8Row,
    Exact,
    Signs,
    Unknown
};

enum class FitqCode : uint8_t {
    None,
    T2,
    T2p5,
    T3,
    T3p5,
    T4,
    T5,
    T6,
    Unknown
};

enum class FitqDtype : uint8_t {
    None,
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
    F8_E4M3,
    F8_E5M2,
    Unknown
};

struct FitqContainerPrefix {
    uint32_t version = 0;
    uint64_t header_len = 0;
    uint64_t payload_offset = 0;
    uint64_t payload_bytes = 0;
};

struct FitqCodeSpec {
    FitqCode code;
    const char* name;
    uint8_t bits_x2;
    uint8_t V;
    uint8_t L;
    uint8_t kS;
    uint8_t W;
    int32_t centre256;
    uint8_t kS_c;
    uint8_t f_bits;
    bool is_q2;
    uint32_t sc;
    uint32_t delta;
};

struct FitqPartSpan {
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct FitqModelNames {
    std::string layers;
    std::string experts;
    std::string embedding;
    std::string head;
};

struct FitqTensorMeta {
    std::string name;
    FitqKind kind = FitqKind::Unknown;
    std::string kind_str;
    int64_t layer = -1;
    std::string role;
    std::vector<int64_t> shape;
    std::map<std::string, FitqPartSpan> parts;
    FitqCode code = FitqCode::None;
    std::string code_str;
    std::string effort;
    double unit = 0.0;
    float unit_f32 = 0.0f;
    double centre = 0.0;
    uint32_t L = 0;
    uint32_t kS = 0;
    uint32_t V = 0;
    uint32_t rot_in = 1;
    uint32_t rot_out = 1;
    std::string sign_in;
    bool has_sign_in = false;
    FitqDtype dtype = FitqDtype::None;
    std::string dtype_str;
    uint64_t signs_n = 0;
    uint32_t signs_block = 1;
    bool is_unknown = false;
    std::string unknown_reason;
};

inline constexpr bool fitq_is_power_of_two(uint64_t x) noexcept {
    return x > 0ULL && (x & (x - 1ULL)) == 0ULL;
}

inline constexpr uint64_t fitq_align_up_64(uint64_t x) noexcept {
    return (x + 63ULL) & ~63ULL;
}

inline uint16_t fitq_read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t fitq_read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t fitq_read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0ULL;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

inline FitqContainerPrefix fitq_parse_container_prefix(const uint8_t* data, size_t file_size) {
    if (data == nullptr || file_size < kFitqPrefixBytes) {
        throw std::runtime_error("FITQ container truncated: file smaller than 16-byte prefix");
    }
    if (data[0] != kFitqMagic[0] || data[1] != kFitqMagic[1] ||
        data[2] != kFitqMagic[2] || data[3] != kFitqMagic[3]) {
        throw std::runtime_error("FITQ container invalid magic: expected 'FITQ'");
    }
    const uint32_t version = fitq_read_u32_le(data + 4);
    if (version != kFitqVersion) {
        throw std::runtime_error("FITQ container unsupported version: " + std::to_string(version));
    }
    const uint64_t header_len = fitq_read_u64_le(data + 8);
    if (header_len == 0ULL || header_len > kFitqMaxHeaderBytes) {
        throw std::runtime_error("FITQ container invalid header length: " + std::to_string(header_len));
    }
    const uint64_t total_u64 = static_cast<uint64_t>(file_size);
    if (header_len > total_u64 - static_cast<uint64_t>(kFitqPrefixBytes)) {
        throw std::runtime_error("FITQ container header length exceeds file size");
    }
    const uint64_t payload_offset = static_cast<uint64_t>(kFitqPrefixBytes) + header_len;
    if ((payload_offset & 63ULL) != 0ULL) {
        throw std::runtime_error("FITQ container header end is not 64-byte aligned");
    }
    FitqContainerPrefix out;
    out.version = version;
    out.header_len = header_len;
    out.payload_offset = payload_offset;
    out.payload_bytes = total_u64 - payload_offset;
    return out;
}

inline void fitq_validate_header_padding(const char* hdr, size_t hdr_len, size_t& out_json_len) {
    if (hdr == nullptr || hdr_len == 0u || ((kFitqPrefixBytes + hdr_len) & 63u) != 0u) {
        throw std::runtime_error("FITQ header buffer invalid or unaligned");
    }
    size_t json_len = hdr_len;
    while (json_len > 0u && hdr[json_len - 1u] == ' ') {
        --json_len;
    }
    const size_t pad = hdr_len - json_len;
    if (pad >= kFitqAlignment) {
        throw std::runtime_error("FITQ header padding is not minimal");
    }
    if (json_len < 2u || hdr[0] != '{' || hdr[json_len - 1u] != '}') {
        throw std::runtime_error("FITQ header JSON must be a canonical object delimited by '{' and '}'");
    }
    const size_t expected_total = static_cast<size_t>(fitq_align_up_64(static_cast<uint64_t>(kFitqPrefixBytes + json_len)));
    if (expected_total != kFitqPrefixBytes + hdr_len) {
        throw std::runtime_error("FITQ header length does not match minimal 64-byte alignment");
    }
    for (size_t i = 0; i < json_len; ++i) {
        const unsigned char c = static_cast<unsigned char>(hdr[i]);
        if (c < 0x20u || c > 0x7Eu) {
            throw std::runtime_error("FITQ header contains non-ASCII or control byte");
        }
    }
    out_json_len = json_len;
}

inline constexpr FitqCodeSpec kFitqCodeSpecs[7] = {
    {FitqCode::T2,   "t2",    4u, 4u, 32u,  8u, 16u, 32347, 0u, 0u, false, 0u, 0u},
    {FitqCode::T2p5, "t2p5",  5u, 4u, 32u, 10u, 20u, 32347, 0u, 0u, false, 0u, 0u},
    {FitqCode::T3,   "t3",    6u, 4u, 32u, 12u, 24u, 32347, 0u, 0u, false, 0u, 0u},
    {FitqCode::T3p5, "t3p5",  7u, 4u, 24u, 14u, 28u,  5376, 6u, 2u, true,  1u, 4u},
    {FitqCode::T4,   "t4",    8u, 4u, 32u, 16u, 32u,  7296, 8u, 2u, false, 1u, 4u},
    {FitqCode::T5,   "t5",   10u, 4u, 32u, 20u, 40u, 29312, 8u, 3u, false, 4u, 7u},
    {FitqCode::T6,   "t6",   12u, 4u, 32u, 24u, 48u, 28800, 8u, 4u, false, 4u, 3u},
};

inline const FitqCodeSpec* fitq_code_by_name(const std::string& name) noexcept {
    for (const auto& s : kFitqCodeSpecs) {
        if (name == s.name) return &s;
    }
    return nullptr;
}

inline const FitqCodeSpec* fitq_code_spec(FitqCode code) noexcept {
    for (const auto& s : kFitqCodeSpecs) {
        if (s.code == code) return &s;
    }
    return nullptr;
}

inline FitqKind fitq_kind_by_name(const std::string& name) noexcept {
    if (name == "packed") return FitqKind::Packed;
    if (name == "packedrow") return FitqKind::PackedRow;
    if (name == "plain8") return FitqKind::Plain8;
    if (name == "int8row") return FitqKind::Int8Row;
    if (name == "exact") return FitqKind::Exact;
    if (name == "signs") return FitqKind::Signs;
    return FitqKind::Unknown;
}

inline FitqDtype fitq_dtype_by_name(const std::string& name) noexcept {
    if (name == "BOOL") return FitqDtype::Bool;
    if (name == "U8") return FitqDtype::U8;
    if (name == "I8") return FitqDtype::I8;
    if (name == "U16") return FitqDtype::U16;
    if (name == "I16") return FitqDtype::I16;
    if (name == "U32") return FitqDtype::U32;
    if (name == "I32") return FitqDtype::I32;
    if (name == "U64") return FitqDtype::U64;
    if (name == "I64") return FitqDtype::I64;
    if (name == "F16") return FitqDtype::F16;
    if (name == "BF16") return FitqDtype::BF16;
    if (name == "F32") return FitqDtype::F32;
    if (name == "F64") return FitqDtype::F64;
    if (name == "F8_E4M3") return FitqDtype::F8_E4M3;
    if (name == "F8_E5M2") return FitqDtype::F8_E5M2;
    return FitqDtype::Unknown;
}

inline size_t fitq_dtype_itemsize(FitqDtype dt) noexcept {
    switch (dt) {
        case FitqDtype::Bool:
        case FitqDtype::U8:
        case FitqDtype::I8:
        case FitqDtype::F8_E4M3:
        case FitqDtype::F8_E5M2:
            return 1u;
        case FitqDtype::U16:
        case FitqDtype::I16:
        case FitqDtype::F16:
        case FitqDtype::BF16:
            return 2u;
        case FitqDtype::U32:
        case FitqDtype::I32:
        case FitqDtype::F32:
            return 4u;
        case FitqDtype::U64:
        case FitqDtype::I64:
        case FitqDtype::F64:
            return 8u;
        default:
            return 0u;
    }
}

inline uint64_t fitq_ring_words(const FitqCodeSpec& spec, uint64_t nvals) {
    if (nvals == 0ULL || (nvals & 31ULL) != 0ULL) {
        throw std::runtime_error("FITQ ring nvals must be a positive multiple of 32");
    }
    const uint64_t n_steps = nvals / static_cast<uint64_t>(spec.V);
    return (n_steps * static_cast<uint64_t>(spec.kS) + 31ULL) / 32ULL;
}

inline uint64_t fitq_packedrow_stride_words(const FitqCodeSpec& spec, uint64_t d) {
    if (d == 0ULL || (d & 31ULL) != 0ULL) {
        throw std::runtime_error("FITQ packedrow width d must be a positive multiple of 32");
    }
    const uint64_t full_pieces = d / 256ULL;
    const uint64_t rem = d & 255ULL;
    const uint64_t tail_words = (rem > 0ULL) ? fitq_ring_words(spec, rem) : 0ULL;
    return full_pieces * static_cast<uint64_t>(spec.W) + tail_words;
}

inline constexpr int32_t fitq_s8_centre256(const FitqCodeSpec& spec) noexcept {
    return spec.centre256 - 32768;
}

namespace fitq_detail {

inline uint32_t extract_bits_linear(const uint32_t* w, uint32_t bit_pos, uint32_t nbits) noexcept {
    const uint32_t wi = bit_pos >> 5;
    const uint32_t off = bit_pos & 31u;
    const uint32_t val = (off + nbits <= 32u)
                             ? (w[wi] << off)
                             : ((w[wi] << off) | (w[wi + 1u] >> (32u - off)));
    return (nbits == 32u) ? val : (val >> (32u - nbits));
}

inline uint32_t window_ring(const uint32_t* w, int64_t B, int64_t e, int L) noexcept {
    int64_t start = (e - static_cast<int64_t>(L)) % B;
    if (start < 0) start += B;
    const uint32_t ustart = static_cast<uint32_t>(start);
    const uint32_t uB = static_cast<uint32_t>(B);
    const uint32_t uL = static_cast<uint32_t>(L);
    if (ustart + uL <= uB) {
        return extract_bits_linear(w, ustart, uL);
    }
    const uint32_t hi_bits = uB - ustart;
    const uint32_t lo_bits = uL - hi_bits;
    const uint32_t hi = extract_bits_linear(w, ustart, hi_bits);
    const uint32_t lo = extract_bits_linear(w, 0u, lo_bits);
    return (hi << lo_bits) | lo;
}

}

inline uint32_t fitq_word_syav(uint32_t x, int phase) noexcept {
    static constexpr uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    const uint32_t r1 = x * K[phase & 3];
    return (r1 & 0x87878787u) * 0x11u + r1;
}

inline uint32_t fitq_coarse_q2(uint32_t x, int phase) noexcept {
    static constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    const uint32_t A = x * K0[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t fitq_coarse_q3(uint32_t x, int phase) noexcept {
    static constexpr uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const uint32_t A = x * K0[phase & 3];
    const uint32_t B = x * K1[phase & 3];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

inline uint32_t fitq_fine_word(const uint32_t* wf, int t, int f_bits) noexcept {
    if (f_bits == 2) {
        return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    }
    if (f_bits == 3) {
        const int g = t >> 3;
        const int s = t & 7;
        const uint32_t u0 = wf[3 * g + 0];
        const uint32_t u1 = wf[3 * g + 1];
        const uint32_t u2 = wf[3 * g + 2];
        switch (s) {
            case 0: return u0 & 0x07070707u;
            case 1: return (u0 >> 3) & 0x07070707u;
            case 2: return u1 & 0x07070707u;
            case 3: return (u1 >> 3) & 0x07070707u;
            case 4: return u2 & 0x07070707u;
            case 5: return (u2 >> 3) & 0x07070707u;
            case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        const uint32_t u = wf[t >> 1];
        return (u >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    }
    return 0u;
}

inline int fitq_check_pad_bits(const FitqCodeSpec& spec, const uint32_t* w, int nvals) noexcept {
    if (nvals <= 0 || (nvals & 31) != 0) return 3;
    const int n_steps = nvals / static_cast<int>(spec.V);
    if (spec.f_bits != 0u) {
        const int64_t B_c = static_cast<int64_t>(n_steps) * static_cast<int64_t>(spec.kS_c);
        const int W_c = static_cast<int>((B_c + 31) / 32);
        const int cpad = static_cast<int>(32 * static_cast<int64_t>(W_c) - B_c);
        return (cpad > 0 && (w[W_c - 1] & ((1u << cpad) - 1u)) != 0u) ? 1 : 0;
    }
    const int64_t B = static_cast<int64_t>(n_steps) * static_cast<int64_t>(spec.kS);
    const int nw = static_cast<int>((B + 31) / 32);
    const int pad = static_cast<int>(32 * static_cast<int64_t>(nw) - B);
    return (pad > 0 && (w[nw - 1] & ((1u << pad) - 1u)) != 0u) ? 1 : 0;
}

inline uint32_t fitq_decode_step_u32(const FitqCodeSpec& spec, const uint32_t* w, int n_steps, int t) noexcept {
    if (spec.f_bits != 0u) {
        const int64_t B_c = static_cast<int64_t>(n_steps) * static_cast<int64_t>(spec.kS_c);
        const int W_c = static_cast<int>((B_c + 31) / 32);
        const uint32_t* wf = w + W_c;
        const uint32_t x = fitq_detail::window_ring(w, B_c, static_cast<int64_t>(t + 1) * static_cast<int64_t>(spec.kS_c), static_cast<int>(spec.L));
        const uint32_t cv = spec.is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
        const uint32_t fv = fitq_fine_word(wf, t, static_cast<int>(spec.f_bits));
        return spec.sc * cv + spec.delta * fv;
    }
    const int64_t B = static_cast<int64_t>(n_steps) * static_cast<int64_t>(spec.kS);
    const uint32_t x = fitq_detail::window_ring(w, B, static_cast<int64_t>(t + 1) * static_cast<int64_t>(spec.kS), static_cast<int>(spec.L));
    return fitq_word_syav(x, t);
}

inline void fitq_decode_step_i8(const FitqCodeSpec& spec, const uint32_t* w, int n_steps, int t, int8_t out[4]) noexcept {
    const uint32_t r = fitq_decode_step_u32(spec, w, n_steps, t) ^ 0x80808080u;
    out[0] = static_cast<int8_t>(r & 0xFFu);
    out[1] = static_cast<int8_t>((r >> 8) & 0xFFu);
    out[2] = static_cast<int8_t>((r >> 16) & 0xFFu);
    out[3] = static_cast<int8_t>((r >> 24) & 0xFFu);
}

inline void fitq_decode_ring_u8(const FitqCodeSpec& spec, const uint32_t* w, int nvals, uint8_t* q) noexcept {
    const int n_steps = nvals / static_cast<int>(spec.V);
    for (int t = 0; t < n_steps; ++t) {
        const uint32_t r = fitq_decode_step_u32(spec, w, n_steps, t);
        q[4 * t + 0] = static_cast<uint8_t>(r & 0xFFu);
        q[4 * t + 1] = static_cast<uint8_t>((r >> 8) & 0xFFu);
        q[4 * t + 2] = static_cast<uint8_t>((r >> 16) & 0xFFu);
        q[4 * t + 3] = static_cast<uint8_t>((r >> 24) & 0xFFu);
    }
}

inline void fitq_decode_tile_u8(const FitqCodeSpec& spec, const uint32_t* w, uint8_t q[256]) noexcept {
    fitq_decode_ring_u8(spec, w, 256, q);
}

inline void fitq_dequant_tile_i8(const FitqCodeSpec& spec, const uint32_t* w, int8_t q_s8[256]) noexcept {
    for (int t = 0; t < 64; ++t) {
        fitq_decode_step_i8(spec, w, 64, t, q_s8 + 4 * t);
    }
}

inline float fitq_f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f = 0u;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        e = 113u;
        while ((m & 1024u) == 0u) {
            m <<= 1;
            --e;
        }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float fitq_bf16_to_f32(uint16_t h) noexcept {
    const uint32_t f = static_cast<uint32_t>(h) << 16;
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float fitq_f8_e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t s = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    uint32_t f = 0u;
    if (e == 15u && m == 7u) {
        f = s | 0x7FC00000u;
    } else if (e != 0u) {
        f = s | ((e + 120u) << 23) | (m << 20);
    } else if (m == 0u) {
        f = s;
    } else {
        uint32_t mant = m;
        uint32_t exp = 121u;
        while ((mant & 0x08u) == 0u) {
            mant <<= 1;
            --exp;
        }
        f = s | (exp << 23) | ((mant & 0x07u) << 20);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float fitq_f8_e5m2_to_f32(uint8_t b) noexcept {
    const uint32_t s = static_cast<uint32_t>(b >> 7) << 31;
    const uint32_t e = (b >> 2) & 0x1Fu;
    const uint32_t m = b & 0x03u;
    uint32_t f = 0u;
    if (e == 31u) {
        f = s | 0x7F800000u | (m << 21);
    } else if (e != 0u) {
        f = s | ((e + 112u) << 23) | (m << 21);
    } else if (m == 0u) {
        f = s;
    } else {
        uint32_t mant = m;
        uint32_t exp = 113u;
        while ((mant & 0x04u) == 0u) {
            mant <<= 1;
            --exp;
        }
        f = s | (exp << 23) | ((mant & 0x03u) << 21);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float fitq_packed_weight(const FitqCodeSpec& spec, uint8_t q, double unit, uint16_t s_row) noexcept {
    const float v = (static_cast<float>(q) - static_cast<float>(static_cast<double>(spec.centre256) / 256.0)) *
                    static_cast<float>(unit);
    return v * fitq_f16_to_f32(s_row);
}

inline float fitq_sign_at(const uint32_t* bits, size_t idx) noexcept {
    return ((bits[idx >> 5] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

inline bool fitq_check_unused_sign_bits(const uint32_t* bits, size_t n) noexcept {
    if (n == 0u) return true;
    const size_t rem = n & 31u;
    if (rem == 0u) return true;
    const uint32_t last = bits[n >> 5];
    return (last >> rem) == 0u;
}

inline void fitq_fwht_inplace_f64(double* x, size_t len, size_t block) {
    if (block <= 1u) return;
    if (!fitq_is_power_of_two(block) || (len % block) != 0u) {
        throw std::runtime_error("FITQ FWHT block must be a power of two dividing vector length");
    }
    const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(block));
    for (size_t base = 0; base < len; base += block) {
        double* blk = x + base;
        for (size_t h = 1u; h < block; h <<= 1) {
            for (size_t i = 0; i < block; i += (h << 1)) {
                for (size_t j = i; j < i + h; ++j) {
                    const double a = blk[j];
                    const double b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
            }
        }
        for (size_t i = 0; i < block; ++i) {
            blk[i] *= inv_sqrt;
        }
    }
}

inline void fitq_fwht_inplace_f32(float* x, size_t len, size_t block) {
    if (block <= 1u) return;
    if (!fitq_is_power_of_two(block) || (len % block) != 0u) {
        throw std::runtime_error("FITQ FWHT block must be a power of two dividing vector length");
    }
    const float inv_sqrt = static_cast<float>(1.0 / std::sqrt(static_cast<double>(block)));
    for (size_t base = 0; base < len; base += block) {
        float* blk = x + base;
        for (size_t h = 1u; h < block; h <<= 1) {
            for (size_t i = 0; i < block; i += (h << 1)) {
                for (size_t j = i; j < i + h; ++j) {
                    const float a = blk[j];
                    const float b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
            }
        }
        for (size_t i = 0; i < block; ++i) {
            blk[i] *= inv_sqrt;
        }
    }
}

inline void fitq_apply_rot_f64(double* x, size_t len, size_t block, const uint32_t* sign_bits) {
    if (block <= 1u) return;
    if (sign_bits != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            if ((sign_bits[i >> 5] >> (i & 31u)) & 1u) x[i] = -x[i];
        }
    }
    fitq_fwht_inplace_f64(x, len, block);
}

inline void fitq_apply_rot_inv_f64(double* y, size_t len, size_t block, const uint32_t* sign_bits) {
    if (block <= 1u) return;
    fitq_fwht_inplace_f64(y, len, block);
    if (sign_bits != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            if ((sign_bits[i >> 5] >> (i & 31u)) & 1u) y[i] = -y[i];
        }
    }
}

inline void fitq_apply_rot_f32(float* x, size_t len, size_t block, const uint32_t* sign_bits) {
    if (block <= 1u) return;
    if (sign_bits != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            if ((sign_bits[i >> 5] >> (i & 31u)) & 1u) x[i] = -x[i];
        }
    }
    fitq_fwht_inplace_f32(x, len, block);
}

inline void fitq_apply_rot_inv_f32(float* y, size_t len, size_t block, const uint32_t* sign_bits) {
    if (block <= 1u) return;
    fitq_fwht_inplace_f32(y, len, block);
    if (sign_bits != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            if ((sign_bits[i >> 5] >> (i & 31u)) & 1u) y[i] = -y[i];
        }
    }
}

inline void fitq_dequant_packed_rotated_f32(
    const FitqCodeSpec& spec,
    const uint32_t* streams,
    const uint16_t* s_row,
    double unit,
    size_t N,
    size_t K,
    float* out) {
    if ((N & 15u) != 0u || (K & 15u) != 0u) {
        throw std::runtime_error("FITQ packed matrix dimensions must be multiples of 16");
    }
    const size_t nt_n = N / 16u;
    const size_t nt_k = K / 16u;
    const float centre = static_cast<float>(static_cast<double>(spec.centre256) / 256.0);
    const float unit_f = static_cast<float>(unit);
    uint8_t q[256];
    for (size_t ti = 0; ti < nt_n; ++ti) {
        for (size_t tj = 0; tj < nt_k; ++tj) {
            const uint32_t* tw = streams + (ti * nt_k + tj) * static_cast<size_t>(spec.W);
            fitq_decode_tile_u8(spec, tw, q);
            for (size_t lr = 0; lr < 16u; ++lr) {
                const size_t r = ti * 16u + lr;
                const float sr = fitq_f16_to_f32(s_row[r]);
                float* dst = out + r * K + tj * 16u;
                for (size_t lc = 0; lc < 16u; ++lc) {
                    const float v = (static_cast<float>(q[lr * 16u + lc]) - centre) * unit_f;
                    dst[lc] = v * sr;
                }
            }
        }
    }
}

inline void fitq_dequant_plain8_rotated_f32(
    const uint8_t* u8,
    const uint16_t* s_row,
    size_t N,
    size_t K,
    float* out) {
    for (size_t r = 0; r < N; ++r) {
        const float sr = fitq_f16_to_f32(s_row[r]);
        const uint8_t* src = u8 + r * K;
        float* dst = out + r * K;
        for (size_t c = 0; c < K; ++c) {
            dst[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
        }
    }
}

inline void fitq_dequant_int8row_f32(
    const uint8_t* u8,
    const uint16_t* scale,
    size_t R,
    size_t d,
    float* out) {
    fitq_dequant_plain8_rotated_f32(u8, scale, R, d, out);
}

inline void fitq_dequant_packedrow_f32(
    const FitqCodeSpec& spec,
    const uint32_t* streams,
    const uint16_t* scale,
    double unit,
    size_t R,
    size_t d,
    float* out) {
    if (d == 0u || (d & 31u) != 0u) {
        throw std::runtime_error("FITQ packedrow width must be a positive multiple of 32");
    }
    const size_t full_pieces = d / 256u;
    const size_t rem = d & 255u;
    const size_t row_stride = static_cast<size_t>(fitq_packedrow_stride_words(spec, static_cast<uint64_t>(d)));
    const float centre = static_cast<float>(static_cast<double>(spec.centre256) / 256.0);
    const float unit_f = static_cast<float>(unit);
    uint8_t q[256];
    for (size_t r = 0; r < R; ++r) {
        const uint32_t* rw = streams + r * row_stride;
        const float sr = fitq_f16_to_f32(scale[r]);
        float* dst = out + r * d;
        for (size_t p = 0; p < full_pieces; ++p) {
            fitq_decode_tile_u8(spec, rw + p * static_cast<size_t>(spec.W), q);
            for (size_t i = 0; i < 256u; ++i) {
                dst[p * 256u + i] = ((static_cast<float>(q[i]) - centre) * unit_f) * sr;
            }
        }
        if (rem > 0u) {
            const uint32_t* tw = rw + full_pieces * static_cast<size_t>(spec.W);
            if (fitq_check_pad_bits(spec, tw, static_cast<int>(rem)) != 0) {
                throw std::runtime_error("FITQ packedrow non-zero tail pad bits");
            }
            fitq_decode_ring_u8(spec, tw, static_cast<int>(rem), q);
            for (size_t i = 0; i < rem; ++i) {
                dst[full_pieces * 256u + i] = ((static_cast<float>(q[i]) - centre) * unit_f) * sr;
            }
        }
    }
}

inline void fitq_dequant_exact_f32(FitqDtype dtype, const uint8_t* data, size_t count, float* out) {
    switch (dtype) {
        case FitqDtype::F32:
            if (count > 0u) std::memcpy(out, data, count * 4u);
            return;
        case FitqDtype::F16:
            for (size_t i = 0; i < count; ++i) out[i] = fitq_f16_to_f32(fitq_read_u16_le(data + i * 2u));
            return;
        case FitqDtype::BF16:
            for (size_t i = 0; i < count; ++i) out[i] = fitq_bf16_to_f32(fitq_read_u16_le(data + i * 2u));
            return;
        case FitqDtype::F64:
            for (size_t i = 0; i < count; ++i) {
                double v = 0.0;
                std::memcpy(&v, data + i * 8u, 8u);
                out[i] = static_cast<float>(v);
            }
            return;
        case FitqDtype::F8_E4M3:
            for (size_t i = 0; i < count; ++i) out[i] = fitq_f8_e4m3_to_f32(data[i]);
            return;
        case FitqDtype::F8_E5M2:
            for (size_t i = 0; i < count; ++i) out[i] = fitq_f8_e5m2_to_f32(data[i]);
            return;
        case FitqDtype::U8:
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(data[i]);
            return;
        case FitqDtype::I8:
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(static_cast<int8_t>(data[i]));
            return;
        case FitqDtype::Bool:
            for (size_t i = 0; i < count; ++i) out[i] = (data[i] != 0u) ? 1.0f : 0.0f;
            return;
        case FitqDtype::U16:
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(fitq_read_u16_le(data + i * 2u));
            return;
        case FitqDtype::I16:
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(static_cast<int16_t>(fitq_read_u16_le(data + i * 2u)));
            return;
        case FitqDtype::U32:
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(fitq_read_u32_le(data + i * 4u));
            return;
        case FitqDtype::I32:
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(static_cast<int32_t>(fitq_read_u32_le(data + i * 4u)));
            return;
        case FitqDtype::U64:
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(fitq_read_u64_le(data + i * 8u));
            return;
        case FitqDtype::I64:
            for (size_t i = 0; i < count; ++i) out[i] = static_cast<float>(static_cast<int64_t>(fitq_read_u64_le(data + i * 8u)));
            return;
        default:
            throw std::runtime_error("FITQ unsupported exact dtype for fp32 dequantization");
    }
}

inline void fitq_unrotate_matrix_f32(
    const float* w_tilde,
    size_t N,
    size_t K,
    uint32_t rot_in,
    const uint32_t* sign_in,
    uint32_t rot_out,
    const uint32_t* sign_out,
    float* out) {
    if (rot_in <= 1u && rot_out <= 1u) {
        if (out != w_tilde && N * K > 0u) {
            std::memcpy(out, w_tilde, N * K * sizeof(float));
        }
        return;
    }
    std::vector<double> buf(N * K);
    for (size_t i = 0; i < N * K; ++i) buf[i] = static_cast<double>(w_tilde[i]);

    if (rot_in > 1u) {
        for (size_t r = 0; r < N; ++r) {
            fitq_apply_rot_inv_f64(buf.data() + r * K, K, static_cast<size_t>(rot_in), sign_in);
        }
    }
    if (rot_out > 1u) {
        std::vector<double> col(N);
        for (size_t c = 0; c < K; ++c) {
            for (size_t r = 0; r < N; ++r) col[r] = buf[r * K + c];
            fitq_apply_rot_inv_f64(col.data(), N, static_cast<size_t>(rot_out), sign_out);
            for (size_t r = 0; r < N; ++r) buf[r * K + c] = col[r];
        }
    }
    for (size_t i = 0; i < N * K; ++i) out[i] = static_cast<float>(buf[i]);
}

inline void fitq_dequant_matrix_f32(
    const FitqTensorMeta& meta,
    const uint8_t* primary_data,
    const uint16_t* scales,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* out) {
    if (meta.kind == FitqKind::Exact) {
        size_t count = 1u;
        for (int64_t d : meta.shape) {
            if (d < 0) throw std::runtime_error("FITQ negative shape dimension");
            count *= static_cast<size_t>(d);
        }
        fitq_dequant_exact_f32(meta.dtype, primary_data, count, out);
        return;
    }
    if (meta.shape.size() != 2u || meta.shape[0] <= 0 || meta.shape[1] <= 0) {
        throw std::runtime_error("FITQ matrix dequant requires 2D positive shape");
    }
    const size_t N = static_cast<size_t>(meta.shape[0]);
    const size_t K = static_cast<size_t>(meta.shape[1]);
    if (meta.kind == FitqKind::Packed) {
        const FitqCodeSpec* spec = fitq_code_spec(meta.code);
        if (spec == nullptr) throw std::runtime_error("FITQ unknown packed code");
        std::vector<float> tmp(N * K);
        fitq_dequant_packed_rotated_f32(
            *spec, reinterpret_cast<const uint32_t*>(primary_data), scales, meta.unit, N, K, tmp.data());
        fitq_unrotate_matrix_f32(tmp.data(), N, K, meta.rot_in, sign_in_bits, meta.rot_out, sign_out_bits, out);
        return;
    }
    if (meta.kind == FitqKind::Plain8) {
        std::vector<float> tmp(N * K);
        fitq_dequant_plain8_rotated_f32(primary_data, scales, N, K, tmp.data());
        fitq_unrotate_matrix_f32(tmp.data(), N, K, meta.rot_in, sign_in_bits, meta.rot_out, sign_out_bits, out);
        return;
    }
    if (meta.kind == FitqKind::Int8Row) {
        fitq_dequant_int8row_f32(primary_data, scales, N, K, out);
        return;
    }
    if (meta.kind == FitqKind::PackedRow) {
        const FitqCodeSpec* spec = fitq_code_spec(meta.code);
        if (spec == nullptr) throw std::runtime_error("FITQ unknown packedrow code");
        fitq_dequant_packedrow_f32(
            *spec, reinterpret_cast<const uint32_t*>(primary_data), scales, meta.unit, N, K, out);
        return;
    }
    throw std::runtime_error("FITQ unsupported kind for matrix dequantization");
}

inline void fitq_linear_f32(
    const FitqTensorMeta& meta,
    const uint8_t* primary_data,
    const uint16_t* scales,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    const float* x,
    float* y) {
    if (meta.shape.size() != 2u || meta.shape[0] <= 0 || meta.shape[1] <= 0) {
        throw std::runtime_error("FITQ linear requires 2D matrix shape [N, K]");
    }
    const size_t N = static_cast<size_t>(meta.shape[0]);
    const size_t K = static_cast<size_t>(meta.shape[1]);

    if (meta.kind == FitqKind::Packed) {
        const FitqCodeSpec* spec = fitq_code_spec(meta.code);
        if (spec == nullptr) throw std::runtime_error("FITQ unknown packed code");
        std::vector<double> x_rot(K);
        for (size_t j = 0; j < K; ++j) x_rot[j] = static_cast<double>(x[j]);
        if (meta.rot_in > 1u) {
            fitq_apply_rot_f64(x_rot.data(), K, static_cast<size_t>(meta.rot_in), sign_in_bits);
        }
        std::vector<double> y_tilde(N, 0.0);
        const uint32_t* streams = reinterpret_cast<const uint32_t*>(primary_data);
        const size_t nt_n = N / 16u;
        const size_t nt_k = K / 16u;
        const float centre = static_cast<float>(static_cast<double>(spec->centre256) / 256.0);
        const float unit_f = static_cast<float>(meta.unit);
        uint8_t q[256];
        for (size_t ti = 0; ti < nt_n; ++ti) {
            for (size_t tj = 0; tj < nt_k; ++tj) {
                const uint32_t* tw = streams + (ti * nt_k + tj) * static_cast<size_t>(spec->W);
                fitq_decode_tile_u8(*spec, tw, q);
                for (size_t lr = 0; lr < 16u; ++lr) {
                    const size_t r = ti * 16u + lr;
                    const float sr = fitq_f16_to_f32(scales[r]);
                    double acc = 0.0;
                    for (size_t lc = 0; lc < 16u; ++lc) {
                        const float w = ((static_cast<float>(q[lr * 16u + lc]) - centre) * unit_f) * sr;
                        acc += static_cast<double>(w) * x_rot[tj * 16u + lc];
                    }
                    y_tilde[r] += acc;
                }
            }
        }
        if (meta.rot_out > 1u) {
            fitq_apply_rot_inv_f64(y_tilde.data(), N, static_cast<size_t>(meta.rot_out), sign_out_bits);
        }
        for (size_t r = 0; r < N; ++r) y[r] = static_cast<float>(y_tilde[r]);
        return;
    }

    if (meta.kind == FitqKind::Plain8) {
        std::vector<double> x_rot(K);
        for (size_t j = 0; j < K; ++j) x_rot[j] = static_cast<double>(x[j]);
        if (meta.rot_in > 1u) {
            fitq_apply_rot_f64(x_rot.data(), K, static_cast<size_t>(meta.rot_in), sign_in_bits);
        }
        std::vector<double> y_tilde(N, 0.0);
        for (size_t r = 0; r < N; ++r) {
            const float sr = fitq_f16_to_f32(scales[r]);
            const uint8_t* src = primary_data + r * K;
            double acc = 0.0;
            for (size_t c = 0; c < K; ++c) {
                const float w = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
                acc += static_cast<double>(w) * x_rot[c];
            }
            y_tilde[r] = acc;
        }
        if (meta.rot_out > 1u) {
            fitq_apply_rot_inv_f64(y_tilde.data(), N, static_cast<size_t>(meta.rot_out), sign_out_bits);
        }
        for (size_t r = 0; r < N; ++r) y[r] = static_cast<float>(y_tilde[r]);
        return;
    }

    std::vector<float> W(N * K);
    fitq_dequant_matrix_f32(meta, primary_data, scales, sign_in_bits, sign_out_bits, W.data());
    for (size_t r = 0; r < N; ++r) {
        double acc = 0.0;
        for (size_t c = 0; c < K; ++c) {
            acc += static_cast<double>(W[r * K + c]) * static_cast<double>(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
}

inline void fitq_linear_a8_f32(
    const FitqTensorMeta& meta,
    const uint8_t* primary_data,
    const uint16_t* scales,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    const float* x,
    float* y) {
    if ((meta.kind != FitqKind::Packed && meta.kind != FitqKind::Plain8) || meta.rot_in <= 1u) {
        fitq_linear_f32(meta, primary_data, scales, sign_in_bits, sign_out_bits, x, y);
        return;
    }
    const size_t N = static_cast<size_t>(meta.shape[0]);
    const size_t K = static_cast<size_t>(meta.shape[1]);
    std::vector<float> x_rot(x, x + K);
    fitq_apply_rot_f32(x_rot.data(), K, static_cast<size_t>(meta.rot_in), sign_in_bits);

    float amax = 1e-8f;
    for (size_t j = 0; j < K; ++j) {
        const float a = std::fabs(x_rot[j]);
        if (a > amax) amax = a;
    }
    const float inv_s = 127.0f / amax;
    std::vector<int8_t> a_q(K);
    int64_t sum_a = 0;
    for (size_t j = 0; j < K; ++j) {
        const float scaled = x_rot[j] * inv_s;
        int32_t qi = static_cast<int32_t>(std::nearbyint(scaled));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        a_q[j] = static_cast<int8_t>(qi);
        sum_a += qi;
    }

    const double deq_a = static_cast<double>(amax) / 127.0;
    std::vector<double> y_tilde(N, 0.0);

    if (meta.kind == FitqKind::Packed) {
        const FitqCodeSpec* spec = fitq_code_spec(meta.code);
        if (spec == nullptr) throw std::runtime_error("FITQ unknown packed code");
        const uint32_t* streams = reinterpret_cast<const uint32_t*>(primary_data);
        const size_t nt_n = N / 16u;
        const size_t nt_k = K / 16u;
        std::vector<int64_t> acc_rows(N, 0);
        uint8_t q[256];
        for (size_t ti = 0; ti < nt_n; ++ti) {
            for (size_t tj = 0; tj < nt_k; ++tj) {
                const uint32_t* tw = streams + (ti * nt_k + tj) * static_cast<size_t>(spec->W);
                fitq_decode_tile_u8(*spec, tw, q);
                for (size_t lr = 0; lr < 16u; ++lr) {
                    int64_t dot = 0;
                    for (size_t lc = 0; lc < 16u; ++lc) {
                        dot += static_cast<int64_t>(a_q[tj * 16u + lc]) * static_cast<int64_t>(q[lr * 16u + lc]);
                    }
                    acc_rows[ti * 16u + lr] += dot;
                }
            }
        }
        const int64_t c256 = static_cast<int64_t>(spec->centre256);
        for (size_t r = 0; r < N; ++r) {
            const double centered = static_cast<double>(256LL * acc_rows[r] - c256 * sum_a) / 256.0;
            y_tilde[r] = centered * deq_a * static_cast<double>(static_cast<float>(meta.unit)) *
                         static_cast<double>(fitq_f16_to_f32(scales[r]));
        }
    } else {
        for (size_t r = 0; r < N; ++r) {
            const uint8_t* src = primary_data + r * K;
            int64_t dot = 0;
            for (size_t c = 0; c < K; ++c) {
                dot += static_cast<int64_t>(a_q[c]) * static_cast<int64_t>(src[c]);
            }
            const double centered = static_cast<double>(dot - 128LL * sum_a);
            y_tilde[r] = centered * deq_a * static_cast<double>(fitq_f16_to_f32(scales[r]));
        }
    }

    if (meta.rot_out > 1u) {
        fitq_apply_rot_inv_f64(y_tilde.data(), N, static_cast<size_t>(meta.rot_out), sign_out_bits);
    }
    for (size_t r = 0; r < N; ++r) y[r] = static_cast<float>(y_tilde[r]);
}

}
