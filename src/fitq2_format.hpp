#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ink {
namespace fitq2 {

inline constexpr size_t kFitq2MaxManifestBytes = 256u * 1024u * 1024u;
inline constexpr size_t kFitq2MaxSafetensorsHeaderBytes = 64u * 1024u * 1024u;
inline constexpr int kFitq2MaxJsonDepth = 128;

enum class Family : uint8_t {
    v16_lin,
    v16_tern,
    u4_v8,
    q2,
    q3,
    q4,
    plain8
};

struct Fitq2CodeDesc {
    const char* name;
    const char* internal_name;
    int code_id;
    Family family;
    uint8_t bits_x4;
    int V;
    int L;
    int kS;
    int fine_bits;
    int sc;
    int delta;
    float centre;
    uint32_t unit_bits;

    constexpr int coarse_words() const noexcept {
        return V ? (8 * kS) / V : 0;
    }

    constexpr int words() const noexcept {
        return coarse_words() + 8 * fine_bits;
    }

    constexpr float bits() const noexcept {
        return static_cast<float>(bits_x4) * 0.25f;
    }

    inline float unit_f32() const noexcept {
        float out = 0.0f;
        std::memcpy(&out, &unit_bits, sizeof(out));
        return out;
    }
};

inline constexpr size_t kFitq2CodeCount = 16u;

inline constexpr Fitq2CodeDesc FITQ2_CODE_TABLE[kFitq2CodeCount] = {
    {"fq0p5",  "fitq_fq0p5",   20050, Family::v16_lin,   2u, 16, 32,  8, 0, 1, 0,   1.5f, 0x3F40BFF2u},
    {"fq0p75", "fitq_fq0p75",  20075, Family::v16_tern,  3u, 16, 32, 12, 0, 1, 0,   1.0f, 0x3FA43882u},
    {"fq1",    "fitq_fq1",     20100, Family::u4_v8,     4u,  8, 32,  8, 0, 1, 0,   7.5f, 0x3E56958Au},
    {"fq1p25", "fitq_fq1p25",  20125, Family::q2,        5u,  8, 32, 10, 0, 1, 0,  15.0f, 0x3E18AD25u},
    {"fq1p5",  "fitq_fq1p5",   20150, Family::q2,        6u,  8, 32, 12, 0, 1, 0,  15.0f, 0x3E19EED5u},
    {"fq1p75", "fitq_fq1p75",  20175, Family::q2,        7u,  4, 32,  7, 0, 1, 0,  15.0f, 0x3E24ED9Bu},
    {"fq2",    "fitq_fq2",      2020, Family::q3,        8u,  4, 32,  8, 0, 1, 0,  22.5f, 0x3E004030u},
    {"fq2p5",  "fitq_q3k2p5",  10325, Family::q3,       10u,  4, 32, 10, 0, 1, 0,  22.5f, 0x3E05617Au},
    {"fq3",    "fitq_fq3",      2030, Family::q2,       12u,  4, 32,  8, 1, 1, 8,  19.0f, 0x3E18A01Cu},
    {"fq3p5",  "fitq_q2k3p5",  10235, Family::q2,       14u,  4, 24,  6, 2, 1, 4,  21.0f, 0x3E14F4B8u},
    {"fq4",    "fitq_t4",          4, Family::q3,       16u,  4, 32,  8, 2, 1, 4,  28.5f, 0x3DF62ACFu},
    {"fq4p5",  "fitq_q3k4p5",  10345, Family::q3,       18u,  4, 32, 10, 2, 1, 4,  28.5f, 0x3DFCE181u},
    {"fq5",    "fitq_q3k5",     1035, Family::q3,       20u,  4, 32,  8, 3, 4, 7, 114.5f, 0x3D073D59u},
    {"fq5p5",  "fitq_q3k5p5",  10355, Family::q3,       22u,  4, 24,  6, 4, 3, 4,  97.5f, 0x3D1DDC2Bu},
    {"fq6",    "fitq_q4k6",     1046, Family::q4,       24u,  4, 32,  8, 4, 3, 4, 120.0f, 0x3D116618u},
    {"plain8", "fitq_plain8",      8, Family::plain8,   32u,  0,  0,  0, 0, 1, 0, 128.0f, 0x3F800000u},
};

inline int code_index_by_id(int code_id) noexcept {
    for (size_t i = 0; i < kFitq2CodeCount; ++i) {
        if (FITQ2_CODE_TABLE[i].code_id == code_id) return static_cast<int>(i);
    }
    return -1;
}

inline const Fitq2CodeDesc* lookup_by_id(int code_id) noexcept {
    const int idx = code_index_by_id(code_id);
    return (idx >= 0) ? &FITQ2_CODE_TABLE[static_cast<size_t>(idx)] : nullptr;
}

inline const Fitq2CodeDesc* lookup_by_name(std::string_view name) noexcept {
    for (size_t i = 0; i < kFitq2CodeCount; ++i) {
        if (name == FITQ2_CODE_TABLE[i].name) return &FITQ2_CODE_TABLE[i];
    }
    return nullptr;
}

inline Fitq2CodeDesc lookup(int code_id) {
    const Fitq2CodeDesc* p = lookup_by_id(code_id);
    if (p == nullptr) {
        throw std::invalid_argument("Unknown FITQ 2.0 code_id: " + std::to_string(code_id));
    }
    return *p;
}

inline Fitq2CodeDesc lookup(std::string_view name) {
    const Fitq2CodeDesc* p = lookup_by_name(name);
    if (p == nullptr) {
        throw std::invalid_argument("Unknown FITQ 2.0 code name: " + std::string(name));
    }
    return *p;
}

inline constexpr bool is_power_of_two(size_t x) noexcept {
    return x > 0u && (x & (x - 1u)) == 0u;
}

inline bool is_valid_rotation(uint32_t block, size_t length, bool has_signs) noexcept {
    if ((block == 1u) != (!has_signs)) return false;
    if (block == 1u) return true;
    if (block < 16u || !is_power_of_two(static_cast<size_t>(block))) return false;
    return length > 0u && (length % static_cast<size_t>(block)) == 0u;
}

inline void validate_rotation(uint32_t block, size_t length, bool has_signs) {
    if (!is_valid_rotation(block, length, has_signs)) {
        throw std::invalid_argument(
            "Invalid FITQ 2.0 rotation block " + std::to_string(block) +
            " for length " + std::to_string(length));
    }
}

inline constexpr size_t tile_bytes(const Fitq2CodeDesc& c) noexcept {
    return static_cast<size_t>(c.words()) * 4u;
}

inline size_t checked_mul(size_t a, size_t b, const char* what) {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string("FITQ 2.0 integer overflow in ") + what);
    }
    return a * b;
}

inline size_t packed_stream_bytes(const Fitq2CodeDesc& c, size_t N, size_t K) {
    if (c.family == Family::plain8 || c.words() <= 0) {
        throw std::invalid_argument("FITQ 2.0 packed_stream_bytes requires a trellis code");
    }
    if (N == 0u || K == 0u || (N & 15u) != 0u || (K & 15u) != 0u) {
        throw std::invalid_argument("FITQ 2.0 packed matrix dimensions must be positive multiples of 16");
    }
    const size_t tiles_n = N / 16u;
    const size_t tiles_k = K / 16u;
    const size_t tiles = checked_mul(tiles_n, tiles_k, "tile count");
    if (tiles > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::overflow_error("FITQ 2.0 tile count exceeds INT32_MAX");
    }
    return checked_mul(tiles, tile_bytes(c), "stream byte size");
}

inline void slice_packed_rows(
    const Fitq2CodeDesc& c,
    const uint8_t* src,
    size_t full_N,
    size_t K,
    size_t row_start,
    size_t local_rows,
    std::vector<uint8_t>& out) {
    if (src == nullptr) throw std::invalid_argument("FITQ 2.0 slice_packed_rows null source");
    if ((row_start & 15u) != 0u || (local_rows & 15u) != 0u || local_rows == 0u ||
        row_start + local_rows > full_N) {
        throw std::invalid_argument("FITQ 2.0 invalid row slice range");
    }
    (void)packed_stream_bytes(c, full_N, K);
    const size_t out_bytes = packed_stream_bytes(c, local_rows, K);
    out.resize(out_bytes);
    const size_t full_tn = full_N / 16u;
    const size_t loc_tn = local_rows / 16u;
    const size_t tn0 = row_start / 16u;
    const size_t tiles_k = K / 16u;
    const size_t tb = tile_bytes(c);
    const size_t row_strip_bytes = loc_tn * tb;
    for (size_t tk = 0; tk < tiles_k; ++tk) {
        const uint8_t* s = src + (tk * full_tn + tn0) * tb;
        uint8_t* d = out.data() + tk * row_strip_bytes;
        std::memcpy(d, s, row_strip_bytes);
    }
}

inline void slice_packed_cols(
    const Fitq2CodeDesc& c,
    const uint8_t* src,
    size_t N,
    size_t full_K,
    size_t col_start,
    size_t local_cols,
    std::vector<uint8_t>& out) {
    if (src == nullptr) throw std::invalid_argument("FITQ 2.0 slice_packed_cols null source");
    if ((col_start & 15u) != 0u || (local_cols & 15u) != 0u || local_cols == 0u ||
        col_start + local_cols > full_K) {
        throw std::invalid_argument("FITQ 2.0 invalid col slice range");
    }
    (void)packed_stream_bytes(c, N, full_K);
    const size_t out_bytes = packed_stream_bytes(c, N, local_cols);
    out.resize(out_bytes);
    const size_t tiles_n = N / 16u;
    const size_t tk0 = col_start / 16u;
    const size_t tb = tile_bytes(c);
    std::memcpy(out.data(), src + tk0 * tiles_n * tb, out_bytes);
}

inline uint32_t load_u32_le(const uint8_t* src, int i) noexcept {
    const uint8_t* p = src + static_cast<size_t>(i) * 4u;
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline float f16_to_f32(uint16_t h) noexcept {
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

inline uint16_t f32_to_f16(float x) noexcept {
    uint32_t f = 0u;
    std::memcpy(&f, &x, sizeof(f));
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const uint32_t exp = (f >> 23) & 0xFFu;
    const uint32_t mant = f & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | ((mant >> 13) & 0x03FFu));
    }
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return sign;
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t rounded = m >> shift;
        if (rem > half || (rem == half && (rounded & 1u))) ++rounded;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t rounded = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (rounded & 1u))) {
        ++rounded;
        if (rounded == 0x400u) {
            rounded = 0u;
            const int32_t e2 = e + 1;
            if (e2 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | rounded);
}

inline void convert_srow_to_f16(
    std::string_view dtype,
    const uint8_t* src,
    size_t src_bytes,
    uint16_t* dst,
    size_t count) {
    if (dtype == "F16") {
        if (src_bytes != count * 2u) {
            throw std::runtime_error("FITQ 2.0 s_row F16 byte size mismatch");
        }
        if (src_bytes > 0u) std::memcpy(dst, src, src_bytes);
        return;
    }
    if (dtype == "F32") {
        if (src_bytes != count * 4u) {
            throw std::runtime_error("FITQ 2.0 s_row F32 byte size mismatch");
        }
        for (size_t i = 0; i < count; ++i) {
            float v = 0.0f;
            std::memcpy(&v, src + i * 4u, sizeof(v));
            dst[i] = f32_to_f16(v);
        }
        return;
    }
    if (dtype == "BF16") {
        if (src_bytes != count * 2u) {
            throw std::runtime_error("FITQ 2.0 s_row BF16 byte size mismatch");
        }
        for (size_t i = 0; i < count; ++i) {
            uint16_t b = 0u;
            std::memcpy(&b, src + i * 2u, sizeof(b));
            uint32_t f = static_cast<uint32_t>(b) << 16;
            float v = 0.0f;
            std::memcpy(&v, &f, sizeof(v));
            dst[i] = f32_to_f16(v);
        }
        return;
    }
    throw std::runtime_error("FITQ 2.0 unsupported s_row dtype: " + std::string(dtype));
}

inline int decode_fine(const uint8_t* plane, int t, int lane, int bits) noexcept {
    if (bits == 0) return 0;
    if (bits != 3) {
        const int bit = t * bits;
        return (plane[4 * (bit / 8) + lane] >> (bit % 8)) & ((1 << bits) - 1);
    }
    const uint8_t* u = plane + (t / 8) * 12 + lane;
    const int i = t % 8;
    if (i < 6) return (u[4 * (i / 2)] >> (3 * (i % 2))) & 7;
    if (i == 6) return (u[0] >> 6) | ((u[4] >> 4) & 4);
    return (u[4] >> 7) | ((u[8] >> 5) & 6);
}

inline uint8_t decode_elem(const uint8_t* tile, int p, const Fitq2CodeDesc& c) noexcept {
    static constexpr uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const int t = p / c.V;
    const int lane = p % 4;
    const int group = (p % c.V) / 4;
    const int end = c.kS * (t + 1);
    const int w = (end - 1) / 32;
    const uint64_t prev = load_u32_le(tile, w ? w - 1 : c.coarse_words() - 1);
    const uint64_t pair = (prev << 32) | static_cast<uint64_t>(load_u32_le(tile, w));
    const uint32_t x = static_cast<uint32_t>(
        (pair >> (32 * (w + 1) - end)) & (0xFFFFFFFFu >> (32 - c.L)));
    const uint8_t a = static_cast<uint8_t>((x * k0[t % 4]) >> (8 * lane));
    const uint8_t b = static_cast<uint8_t>((x * k1[t % 4]) >> (8 * lane));
    if (c.V == 16) {
        const int v = (a >> (2 * group)) & 3;
        return static_cast<uint8_t>(c.family == Family::v16_lin ? v : (v & 1) + (v >> 1));
    }
    if (c.family == Family::u4_v8) {
        return static_cast<uint8_t>((a >> (4 * group)) & 15);
    }
    const uint8_t u = group ? b : a;
    int coarse = (u & 15) + (u >> 4);
    if (c.family == Family::q3 || c.family == Family::q4) coarse += b & 15;
    if (c.family == Family::q4) coarse += b >> 4;
    return static_cast<uint8_t>(
        c.sc * coarse + c.delta * decode_fine(tile + 4 * c.coarse_words(), t, lane, c.fine_bits));
}

inline float dequant_rotated_elem(uint8_t q, float centre, float unit, float scale) noexcept {
    volatile float centered = static_cast<float>(q) - centre;
    volatile float normalized = centered * unit;
    return normalized * scale;
}

inline void decode_tile_u8(const Fitq2CodeDesc& c, const uint8_t* tile, size_t tile_bytes_avail, uint8_t out[256]) {
    if (c.family == Family::plain8 || c.V <= 0 || c.words() <= 0) {
        throw std::invalid_argument("FITQ 2.0 decode_tile_u8 requires a trellis code");
    }
    if (tile == nullptr || out == nullptr) {
        throw std::invalid_argument("FITQ 2.0 decode_tile_u8 null pointer");
    }
    const size_t need = tile_bytes(c);
    if (tile_bytes_avail < need) {
        throw std::out_of_range("FITQ 2.0 tile buffer truncated");
    }
    for (int p = 0; p < 256; ++p) {
        out[p] = decode_elem(tile, p, c);
    }
}

inline void decode_tiles_u8(
    const Fitq2CodeDesc& c,
    const uint8_t* streams,
    size_t stream_bytes_avail,
    size_t N,
    size_t K,
    uint8_t* q_out,
    size_t q_out_bytes) {
    const size_t need_in = packed_stream_bytes(c, N, K);
    const size_t need_out = checked_mul(N, K, "decoded element count");
    if (streams == nullptr || q_out == nullptr) {
        throw std::invalid_argument("FITQ 2.0 decode_tiles_u8 null pointer");
    }
    if (stream_bytes_avail < need_in) {
        throw std::out_of_range("FITQ 2.0 stream buffer truncated");
    }
    if (q_out_bytes < need_out) {
        throw std::out_of_range("FITQ 2.0 output buffer too small");
    }
    const size_t tb = tile_bytes(c);
    const size_t tiles = (N / 16u) * (K / 16u);
    for (size_t tile = 0; tile < tiles; ++tile) {
        const uint8_t* src_tile = streams + tile * tb;
        uint8_t* dst_tile = q_out + tile * 256u;
        for (int p = 0; p < 256; ++p) {
            dst_tile[p] = decode_elem(src_tile, p, c);
        }
    }
}

namespace detail {

template <typename ScaleFn>
inline void reconstruct_rotated_impl(
    const Fitq2CodeDesc& c,
    const uint8_t* src,
    size_t src_bytes,
    size_t scales_count,
    ScaleFn&& scale_at,
    size_t N,
    size_t K,
    float* out,
    size_t out_count,
    float unit_override) {
    if (src == nullptr || out == nullptr) {
        throw std::invalid_argument("FITQ 2.0 reconstruct_rotated null pointer");
    }
    if (N == 0u || K == 0u || (N & 15u) != 0u || (K & 15u) != 0u) {
        throw std::invalid_argument("FITQ 2.0 matrix dimensions must be positive multiples of 16");
    }
    if (scales_count < N) {
        throw std::out_of_range("FITQ 2.0 scales buffer smaller than N");
    }
    const size_t total = checked_mul(N, K, "matrix element count");
    if (out_count < total) {
        throw std::out_of_range("FITQ 2.0 output buffer smaller than N * K");
    }
    if (!std::isfinite(unit_override) || unit_override < 0.0f) {
        throw std::invalid_argument("FITQ 2.0 invalid unit_override");
    }
    const bool plain = (c.family == Family::plain8);
    if (plain) {
        if (unit_override != 0.0f && unit_override != 1.0f) {
            throw std::invalid_argument("FITQ 2.0 plain8 does not accept custom unit_override");
        }
        if (src_bytes < total) {
            throw std::out_of_range("FITQ 2.0 plain8 source buffer truncated");
        }
        for (size_t row = 0; row < N; ++row) {
            const float sr = scale_at(row);
            const uint8_t* srow = src + row * K;
            float* drow = out + row * K;
            for (size_t col = 0; col < K; ++col) {
                drow[col] = dequant_rotated_elem(srow[col], c.centre, 1.0f, sr);
            }
        }
        return;
    }

    const size_t need_in = packed_stream_bytes(c, N, K);
    if (src_bytes < need_in) {
        throw std::out_of_range("FITQ 2.0 packed stream buffer truncated");
    }
    const float unit = (unit_override == 0.0f) ? c.unit_f32() : unit_override;
    const size_t tiles_n = N / 16u;
    const size_t tiles_k = K / 16u;
    const size_t tb = tile_bytes(c);
    for (size_t tk = 0; tk < tiles_k; ++tk) {
        for (size_t tn = 0; tn < tiles_n; ++tn) {
            const size_t tile = tk * tiles_n + tn;
            const uint8_t* tile_ptr = src + tile * tb;
            for (int p = 0; p < 256; ++p) {
                const size_t row = tn * 16u + static_cast<size_t>(p / 16);
                const size_t col = tk * 16u + static_cast<size_t>(p % 16);
                const uint8_t q = decode_elem(tile_ptr, p, c);
                out[row * K + col] = dequant_rotated_elem(q, c.centre, unit, scale_at(row));
            }
        }
    }
}

struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void* data, size_t nbytes) noexcept {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bits += static_cast<uint64_t>(nbytes) * 8ULL;
        size_t i = 0;
        if (buf_len > 0) {
            const size_t take = std::min(64u - buf_len, nbytes);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (i + 64 <= nbytes) {
            compress(p + i);
            i += 64;
        }
        if (i < nbytes) {
            buf_len = nbytes - i;
            std::memcpy(buf, p + i, buf_len);
        }
    }

    std::string finalize_hex() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xFFu);
        }
        compress(buf);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[static_cast<size_t>(i * 8 + j)] = kHex[(state[i] >> (28 - 4 * j)) & 0xFu];
            }
        }
        return out;
    }
};

inline bool is_lower_hex64(std::string_view s) noexcept {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline bool is_safe_shard_relpath(std::string_view rel) noexcept {
    if (rel.empty()) return false;
    if (rel.find('\0') != std::string_view::npos || rel.find('\\') != std::string_view::npos) return false;
    if (rel[0] == '/') return false;
    std::filesystem::path p(rel);
    if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) return false;
    for (const auto& part : p) {
        if (part == "..") return false;
    }
    return true;
}

}

inline void reconstruct_rotated_f32(
    const Fitq2CodeDesc& c,
    const uint8_t* src,
    size_t src_bytes,
    const float* scales,
    size_t scales_count,
    size_t N,
    size_t K,
    float* out,
    size_t out_count,
    float unit_override = 0.0f) {
    if (scales == nullptr) {
        throw std::invalid_argument("FITQ 2.0 null scales pointer");
    }
    detail::reconstruct_rotated_impl(
        c, src, src_bytes, scales_count,
        [scales](size_t r) noexcept { return scales[r]; },
        N, K, out, out_count, unit_override);
}

inline void reconstruct_rotated_f32(
    const Fitq2CodeDesc& c,
    const uint8_t* src,
    size_t src_bytes,
    const uint16_t* scales_f16,
    size_t scales_count,
    size_t N,
    size_t K,
    float* out,
    size_t out_count,
    float unit_override = 0.0f) {
    if (scales_f16 == nullptr) {
        throw std::invalid_argument("FITQ 2.0 null scales_f16 pointer");
    }
    detail::reconstruct_rotated_impl(
        c, src, src_bytes, scales_count,
        [scales_f16](size_t r) noexcept { return f16_to_f32(scales_f16[r]); },
        N, K, out, out_count, unit_override);
}

inline void fwht_inplace_f64(double* x, size_t len, size_t block) {
    if (block <= 1u) return;
    if (!is_power_of_two(block) || (len % block) != 0u) {
        throw std::invalid_argument("FITQ 2.0 FWHT block must be a power of two dividing length");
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

inline void apply_rot_inv_f64(double* y, size_t len, size_t block, const uint32_t* sign_bits) {
    if (block <= 1u) return;
    fwht_inplace_f64(y, len, block);
    if (sign_bits != nullptr) {
        for (size_t i = 0; i < len; ++i) {
            if ((sign_bits[i >> 5] >> (i & 31u)) & 1u) y[i] = -y[i];
        }
    }
}

inline void unrotate_matrix_f32(
    const float* w_rot,
    size_t N,
    size_t K,
    uint32_t rot_in,
    const uint32_t* sign_in,
    uint32_t rot_out,
    const uint32_t* out_signs,
    float* out) {
    const size_t total = checked_mul(N, K, "unrotate matrix element count");
    if (w_rot == nullptr || out == nullptr) {
        throw std::invalid_argument("FITQ 2.0 unrotate_matrix_f32 null pointer");
    }
    validate_rotation(rot_in, K, sign_in != nullptr);
    validate_rotation(rot_out, N, out_signs != nullptr);
    if (rot_in <= 1u && rot_out <= 1u) {
        if (out != w_rot && total > 0u) {
            std::memcpy(out, w_rot, total * sizeof(float));
        }
        return;
    }
    std::vector<double> buf(total);
    for (size_t i = 0; i < total; ++i) buf[i] = static_cast<double>(w_rot[i]);
    if (rot_in > 1u) {
        for (size_t r = 0; r < N; ++r) {
            apply_rot_inv_f64(buf.data() + r * K, K, static_cast<size_t>(rot_in), sign_in);
        }
    }
    if (rot_out > 1u) {
        std::vector<double> col(N);
        for (size_t c = 0; c < K; ++c) {
            for (size_t r = 0; r < N; ++r) col[r] = buf[r * K + c];
            apply_rot_inv_f64(col.data(), N, static_cast<size_t>(rot_out), out_signs);
            for (size_t r = 0; r < N; ++r) buf[r * K + c] = col[r];
        }
    }
    for (size_t i = 0; i < total; ++i) out[i] = static_cast<float>(buf[i]);
}

inline void reconstruct_unrotated_f32(
    const Fitq2CodeDesc& c,
    const uint8_t* src,
    size_t src_bytes,
    const float* scales,
    size_t scales_count,
    size_t N,
    size_t K,
    uint32_t rot_in,
    const uint32_t* sign_in,
    size_t sign_in_words,
    uint32_t rot_out,
    const uint32_t* out_signs,
    size_t out_signs_words,
    float* out,
    size_t out_count,
    float unit_override = 0.0f) {
    validate_rotation(rot_in, K, sign_in != nullptr);
    validate_rotation(rot_out, N, out_signs != nullptr);
    if (rot_in > 1u && sign_in_words < K / 32u) {
        throw std::out_of_range("FITQ 2.0 sign_in buffer too small");
    }
    if (rot_out > 1u && out_signs_words < N / 32u) {
        throw std::out_of_range("FITQ 2.0 out_signs buffer too small");
    }
    const size_t total = checked_mul(N, K, "unrotated matrix element count");
    if (out == nullptr) {
        throw std::invalid_argument("FITQ 2.0 reconstruct_unrotated_f32 null output pointer");
    }
    if (out_count < total) {
        throw std::out_of_range("FITQ 2.0 output buffer smaller than N * K");
    }
    std::vector<float> tmp(total);
    reconstruct_rotated_f32(c, src, src_bytes, scales, scales_count, N, K, tmp.data(), tmp.size(), unit_override);
    unrotate_matrix_f32(tmp.data(), N, K, rot_in, sign_in, rot_out, out_signs, out);
}

enum class Fitq2Kind : uint8_t {
    Packed,
    PackedRow,
    Plain8,
    Int8Row,
    Exact,
    Signs,
    Unknown
};

enum class Fitq2Dtype : uint8_t {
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

inline Fitq2Kind kind_by_name(std::string_view name) noexcept {
    if (name == "packed") return Fitq2Kind::Packed;
    if (name == "packedrow") return Fitq2Kind::PackedRow;
    if (name == "plain8") return Fitq2Kind::Plain8;
    if (name == "int8row") return Fitq2Kind::Int8Row;
    if (name == "exact") return Fitq2Kind::Exact;
    if (name == "signs") return Fitq2Kind::Signs;
    return Fitq2Kind::Unknown;
}

inline Fitq2Dtype dtype_by_name(std::string_view name) noexcept {
    if (name == "BOOL") return Fitq2Dtype::Bool;
    if (name == "U8") return Fitq2Dtype::U8;
    if (name == "I8") return Fitq2Dtype::I8;
    if (name == "U16") return Fitq2Dtype::U16;
    if (name == "I16") return Fitq2Dtype::I16;
    if (name == "U32") return Fitq2Dtype::U32;
    if (name == "I32") return Fitq2Dtype::I32;
    if (name == "U64") return Fitq2Dtype::U64;
    if (name == "I64") return Fitq2Dtype::I64;
    if (name == "F16") return Fitq2Dtype::F16;
    if (name == "BF16") return Fitq2Dtype::BF16;
    if (name == "F32") return Fitq2Dtype::F32;
    if (name == "F64") return Fitq2Dtype::F64;
    if (name == "F8_E4M3") return Fitq2Dtype::F8_E4M3;
    if (name == "F8_E5M2") return Fitq2Dtype::F8_E5M2;
    return Fitq2Dtype::Unknown;
}

struct Fitq2ShardEntry {
    std::string file;
    uint64_t bytes = 0;
    uint64_t data_offset = 0;
    std::string sha256;
    std::string group;
};

struct Fitq2TensorRecord {
    std::string name;
    Fitq2Kind kind = Fitq2Kind::Unknown;
    std::string kind_str;
    std::vector<int64_t> shape;
    std::unordered_map<std::string, std::string> parts;
    int32_t shard = -1;
    int32_t layer = -1;
    std::string role;
    std::string code;
    int32_t code_id = 0;
    bool has_unit = false;
    float unit = 0.0f;
    bool has_unit_override = false;
    float unit_override = 0.0f;
    std::string effort;
    std::string tile_order;
    uint32_t rot_in = 1u;
    uint32_t rot_out = 1u;
    bool has_sign_in = false;
    std::string sign_in;
    int64_t n = 0;
    uint32_t block = 0u;
    Fitq2Dtype dtype = Fitq2Dtype::None;
    std::string dtype_str;
    uint32_t a8_block_size = 0u;
};

struct Fitq2ManifestMeta {
    std::vector<Fitq2ShardEntry> shards;
    std::vector<std::string> required_features;
    std::string signature;
    std::string weights_sha256;
    std::unordered_map<std::string, std::string> tensor_sha256;
    uint32_t a8_block_size = 0u;
    std::string activation_route;
};

namespace detail {

class StreamJsonCursor {
    const char* p_;
    const char* end_;

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        if (end_ - p_ < 4) throw std::runtime_error("FITQ 2.0 JSON truncated \\u escape");
        uint32_t v = 0u;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("FITQ 2.0 JSON invalid hex digit");
        }
        return v;
    }

public:
    StreamJsonCursor(const char* data, size_t len) noexcept : p_(data), end_(data + len) {}

    void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) ++p_;
    }

    bool eof() noexcept {
        skip_ws();
        return p_ >= end_;
    }

    char peek() {
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("FITQ 2.0 JSON unexpected EOF");
        return *p_;
    }

    void expect_char(char expected) {
        skip_ws();
        if (p_ >= end_ || *p_ != expected) {
            throw std::runtime_error(std::string("FITQ 2.0 JSON expected '") + expected + "'");
        }
        ++p_;
    }

    bool consume_if(char c) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == c) {
            ++p_;
            return true;
        }
        return false;
    }

    bool consume_null() noexcept {
        skip_ws();
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return true;
        }
        return false;
    }

    std::string parse_string() {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') throw std::runtime_error("FITQ 2.0 JSON expected string");
        ++p_;
        const char* start = p_;
        while (p_ < end_ && *p_ != '"' && *p_ != '\\') {
            if (static_cast<unsigned char>(*p_) < 0x20u) {
                throw std::runtime_error("FITQ 2.0 JSON unescaped control char in string");
            }
            ++p_;
        }
        if (p_ < end_ && *p_ == '"') {
            std::string fast(start, static_cast<size_t>(p_ - start));
            ++p_;
            return fast;
        }
        std::string out(start, static_cast<size_t>(p_ - start));
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20u) {
                throw std::runtime_error("FITQ 2.0 JSON unescaped control char in string");
            }
            if (c == '\\') {
                if (p_ >= end_) throw std::runtime_error("FITQ 2.0 JSON truncated escape");
                const char e = *p_++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                            p_ += 2;
                            const uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("FITQ 2.0 JSON invalid escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("FITQ 2.0 JSON unterminated string");
    }

    int64_t parse_i64() {
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("FITQ 2.0 JSON expected integer");
        const char* start = p_;
        bool neg = false;
        if (*p_ == '-') {
            neg = true;
            ++p_;
        }
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
            throw std::runtime_error("FITQ 2.0 JSON invalid integer");
        }
        uint64_t acc = 0u;
        const uint64_t limit = neg
            ? static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1u
            : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        if (*p_ == '0') {
            ++p_;
            if (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
                throw std::runtime_error("FITQ 2.0 JSON leading zero in integer");
            }
        } else {
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
                const uint64_t d = static_cast<uint64_t>(*p_ - '0');
                if (acc > (limit - d) / 10u) {
                    throw std::runtime_error("FITQ 2.0 JSON integer overflow");
                }
                acc = acc * 10u + d;
                ++p_;
            }
        }
        if (p_ < end_ && (*p_ == '.' || *p_ == 'e' || *p_ == 'E')) {
            throw std::runtime_error("FITQ 2.0 JSON expected integer, got float");
        }
        (void)start;
        if (neg) {
            if (acc == static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1u) {
                return std::numeric_limits<int64_t>::min();
            }
            return -static_cast<int64_t>(acc);
        }
        return static_cast<int64_t>(acc);
    }

    double parse_double() {
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("FITQ 2.0 JSON expected number");
        const char* start = p_;
        if (*p_ == '-') ++p_;
        if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
            throw std::runtime_error("FITQ 2.0 JSON invalid number");
        }
        if (*p_ == '0') {
            ++p_;
        } else {
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                throw std::runtime_error("FITQ 2.0 JSON invalid fraction");
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                throw std::runtime_error("FITQ 2.0 JSON invalid exponent");
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        std::string num_str(start, static_cast<size_t>(p_ - start));
        char* ep = nullptr;
        const double v = std::strtod(num_str.c_str(), &ep);
        if (ep != num_str.c_str() + num_str.size() || !std::isfinite(v)) {
            throw std::runtime_error("FITQ 2.0 JSON nonfinite or invalid float");
        }
        return v;
    }

    void skip_value(int depth) {
        if (depth > kFitq2MaxJsonDepth) {
            throw std::runtime_error("FITQ 2.0 JSON nesting depth exceeded");
        }
        const char c = peek();
        if (c == '"') {
            (void)parse_string();
            return;
        }
        if (c == '{') {
            ++p_;
            if (consume_if('}')) return;
            std::unordered_set<std::string> seen;
            while (true) {
                std::string k = parse_string();
                if (!seen.insert(std::move(k)).second) {
                    throw std::runtime_error("FITQ 2.0 JSON duplicate key");
                }
                expect_char(':');
                skip_value(depth + 1);
                if (consume_if(',')) continue;
                expect_char('}');
                return;
            }
        }
        if (c == '[') {
            ++p_;
            if (consume_if(']')) return;
            while (true) {
                skip_value(depth + 1);
                if (consume_if(',')) continue;
                expect_char(']');
                return;
            }
        }
        if (c == 't' && end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            return;
        }
        if (c == 'f' && end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            return;
        }
        if (c == 'n' && end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            (void)parse_double();
            return;
        }
        throw std::runtime_error("FITQ 2.0 JSON unexpected token");
    }
};

inline float parse_positive_exact_f32(double v, const char* field_name) {
    if (!std::isfinite(v) || v <= 0.0 || v > static_cast<double>(std::numeric_limits<float>::max())) {
        throw std::runtime_error(std::string("FITQ 2.0 invalid ") + field_name);
    }
    const float f = static_cast<float>(v);
    if (!std::isfinite(f) || f <= 0.0f) {
        throw std::runtime_error(std::string("FITQ 2.0 invalid ") + field_name);
    }
    return f;
}

inline Fitq2ShardEntry parse_shard_entry(StreamJsonCursor& cur) {
    cur.expect_char('{');
    Fitq2ShardEntry e;
    std::unordered_set<std::string> seen;
    bool has_file = false, has_bytes = false, has_doff = false, has_sha = false, has_group = false;
    if (!cur.consume_if('}')) {
        while (true) {
            std::string k = cur.parse_string();
            if (!seen.insert(k).second) {
                throw std::runtime_error("FITQ 2.0 duplicate key in shard entry: " + k);
            }
            cur.expect_char(':');
            if (k == "file") {
                e.file = cur.parse_string();
                has_file = true;
            } else if (k == "bytes") {
                const int64_t b = cur.parse_i64();
                if (b <= 0) throw std::runtime_error("FITQ 2.0 shard bytes must be positive");
                e.bytes = static_cast<uint64_t>(b);
                has_bytes = true;
            } else if (k == "data_offset") {
                const int64_t d = cur.parse_i64();
                if (d <= 0) throw std::runtime_error("FITQ 2.0 shard data_offset must be positive");
                e.data_offset = static_cast<uint64_t>(d);
                has_doff = true;
            } else if (k == "sha256") {
                e.sha256 = cur.parse_string();
                has_sha = true;
            } else if (k == "group") {
                e.group = cur.parse_string();
                has_group = true;
            } else {
                cur.skip_value(3);
            }
            if (cur.consume_if(',')) continue;
            cur.expect_char('}');
            break;
        }
    }
    if (!has_file || !is_safe_shard_relpath(e.file)) {
        throw std::runtime_error("FITQ 2.0 invalid shard file path");
    }
    if (!has_bytes || !has_doff || e.data_offset > e.bytes) {
        throw std::runtime_error("FITQ 2.0 invalid shard byte range");
    }
    if (!has_sha || !is_lower_hex64(e.sha256)) {
        throw std::runtime_error("FITQ 2.0 invalid shard sha256");
    }
    if (!has_group || e.group.empty()) {
        throw std::runtime_error("FITQ 2.0 invalid shard group");
    }
    return e;
}

inline Fitq2ManifestMeta parse_manifest_meta(StreamJsonCursor& cur) {
    cur.expect_char('{');
    Fitq2ManifestMeta meta;
    std::unordered_set<std::string> seen;
    if (!cur.consume_if('}')) {
        while (true) {
            std::string k = cur.parse_string();
            if (!seen.insert(k).second) {
                throw std::runtime_error("FITQ 2.0 duplicate key in meta: " + k);
            }
            cur.expect_char(':');
            if (k == "shards") {
                cur.expect_char('[');
                std::unordered_set<std::string> shard_files;
                if (!cur.consume_if(']')) {
                    while (true) {
                        Fitq2ShardEntry se = parse_shard_entry(cur);
                        if (!shard_files.insert(se.file).second) {
                            throw std::runtime_error("FITQ 2.0 duplicate shard file: " + se.file);
                        }
                        meta.shards.push_back(std::move(se));
                        if (cur.consume_if(',')) continue;
                        cur.expect_char(']');
                        break;
                    }
                }
            } else if (k == "required_features") {
                cur.expect_char('[');
                if (!cur.consume_if(']')) {
                    while (true) {
                        meta.required_features.push_back(cur.parse_string());
                        if (cur.consume_if(',')) continue;
                        cur.expect_char(']');
                        break;
                    }
                }
            } else if (k == "signature") {
                meta.signature = cur.parse_string();
            } else if (k == "weights_sha256") {
                meta.weights_sha256 = cur.parse_string();
            } else if (k == "tensor_sha256") {
                cur.expect_char('{');
                if (!cur.consume_if('}')) {
                    while (true) {
                        std::string tk = cur.parse_string();
                        cur.expect_char(':');
                        std::string digest = cur.parse_string();
                        if (!is_lower_hex64(digest)) {
                            throw std::runtime_error("FITQ 2.0 invalid tensor_sha256 digest for " + tk);
                        }
                        if (!meta.tensor_sha256.emplace(std::move(tk), std::move(digest)).second) {
                            throw std::runtime_error("FITQ 2.0 duplicate tensor_sha256 key");
                        }
                        if (cur.consume_if(',')) continue;
                        cur.expect_char('}');
                        break;
                    }
                }
            } else if (k == "a8_block_size") {
                if (!cur.consume_null()) {
                    const int64_t bs = cur.parse_i64();
                    if (bs < 0 || bs > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                        throw std::runtime_error("FITQ 2.0 invalid meta.a8_block_size");
                    }
                    meta.a8_block_size = static_cast<uint32_t>(bs);
                }
            } else if (k == "activation_route") {
                if (!cur.consume_null()) {
                    meta.activation_route = cur.parse_string();
                }
            } else {
                cur.skip_value(2);
            }
            if (cur.consume_if(',')) continue;
            cur.expect_char('}');
            break;
        }
    }
    return meta;
}

inline Fitq2TensorRecord parse_tensor_record(const std::string& name, StreamJsonCursor& cur) {
    if (name.empty()) throw std::runtime_error("FITQ 2.0 empty tensor name");
    cur.expect_char('{');
    Fitq2TensorRecord rec;
    rec.name = name;
    std::unordered_set<std::string> seen;
    bool has_shape = false, has_shard = false, has_layer = false, has_rot_in = false, has_rot_out = false;
    bool has_n = false, has_block = false, has_code_id = false;
    if (!cur.consume_if('}')) {
        while (true) {
            std::string k = cur.parse_string();
            if (!seen.insert(k).second) {
                throw std::runtime_error("FITQ 2.0 duplicate key in tensor " + name + ": " + k);
            }
            cur.expect_char(':');
            if (k == "kind") {
                rec.kind_str = cur.parse_string();
                rec.kind = kind_by_name(rec.kind_str);
            } else if (k == "shape") {
                has_shape = true;
                cur.expect_char('[');
                if (!cur.consume_if(']')) {
                    while (true) {
                        const int64_t d = cur.parse_i64();
                        if (d <= 0) throw std::runtime_error("FITQ 2.0 non-positive shape dim in " + name);
                        rec.shape.push_back(d);
                        if (cur.consume_if(',')) continue;
                        cur.expect_char(']');
                        break;
                    }
                }
            } else if (k == "parts") {
                cur.expect_char('{');
                if (!cur.consume_if('}')) {
                    while (true) {
                        std::string pk = cur.parse_string();
                        cur.expect_char(':');
                        std::string pv = cur.parse_string();
                        if (pk.empty() || pv.empty()) {
                            throw std::runtime_error("FITQ 2.0 empty part entry in " + name);
                        }
                        if (!rec.parts.emplace(std::move(pk), std::move(pv)).second) {
                            throw std::runtime_error("FITQ 2.0 duplicate part key in " + name);
                        }
                        if (cur.consume_if(',')) continue;
                        cur.expect_char('}');
                        break;
                    }
                }
            } else if (k == "shard") {
                const int64_t s = cur.parse_i64();
                if (s < 0 || s > std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("FITQ 2.0 invalid shard index in " + name);
                }
                rec.shard = static_cast<int32_t>(s);
                has_shard = true;
            } else if (k == "layer") {
                const int64_t l = cur.parse_i64();
                if (l < std::numeric_limits<int32_t>::min() || l > std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("FITQ 2.0 invalid layer in " + name);
                }
                rec.layer = static_cast<int32_t>(l);
                has_layer = true;
            } else if (k == "role") {
                rec.role = cur.parse_string();
            } else if (k == "code") {
                if (cur.peek() == '"') {
                    rec.code = cur.parse_string();
                } else {
                    const int64_t cid = cur.parse_i64();
                    if (cid < std::numeric_limits<int32_t>::min() || cid > std::numeric_limits<int32_t>::max()) {
                        throw std::runtime_error("FITQ 2.0 invalid code_id in " + name);
                    }
                    rec.code_id = static_cast<int32_t>(cid);
                    has_code_id = true;
                }
            } else if (k == "code_id") {
                const int64_t cid = cur.parse_i64();
                if (cid < std::numeric_limits<int32_t>::min() || cid > std::numeric_limits<int32_t>::max()) {
                    throw std::runtime_error("FITQ 2.0 invalid code_id in " + name);
                }
                rec.code_id = static_cast<int32_t>(cid);
                has_code_id = true;
            } else if (k == "unit") {
                rec.unit = parse_positive_exact_f32(cur.parse_double(), "unit");
                rec.has_unit = true;
            } else if (k == "unit_override") {
                if (!cur.consume_null()) {
                    rec.unit_override = parse_positive_exact_f32(cur.parse_double(), "unit_override");
                    rec.has_unit_override = true;
                }
            } else if (k == "effort") {
                rec.effort = cur.parse_string();
            } else if (k == "tile_order") {
                rec.tile_order = cur.parse_string();
            } else if (k == "rot_in") {
                const int64_t ri = cur.parse_i64();
                if (ri <= 0 || ri > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                    throw std::runtime_error("FITQ 2.0 invalid rot_in in " + name);
                }
                rec.rot_in = static_cast<uint32_t>(ri);
                has_rot_in = true;
            } else if (k == "rot_out") {
                const int64_t ro = cur.parse_i64();
                if (ro <= 0 || ro > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                    throw std::runtime_error("FITQ 2.0 invalid rot_out in " + name);
                }
                rec.rot_out = static_cast<uint32_t>(ro);
                has_rot_out = true;
            } else if (k == "sign_in") {
                if (!cur.consume_null()) {
                    rec.sign_in = cur.parse_string();
                    if (rec.sign_in.empty()) throw std::runtime_error("FITQ 2.0 empty sign_in in " + name);
                    rec.has_sign_in = true;
                }
            } else if (k == "n") {
                rec.n = cur.parse_i64();
                has_n = true;
            } else if (k == "block") {
                const int64_t b = cur.parse_i64();
                if (b <= 0 || b > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                    throw std::runtime_error("FITQ 2.0 invalid block in " + name);
                }
                rec.block = static_cast<uint32_t>(b);
                has_block = true;
            } else if (k == "dtype") {
                rec.dtype_str = cur.parse_string();
                rec.dtype = dtype_by_name(rec.dtype_str);
            } else if (k == "a8_block_size") {
                if (!cur.consume_null()) {
                    const int64_t bs = cur.parse_i64();
                    if (bs < 0 || bs > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
                        throw std::runtime_error("FITQ 2.0 invalid a8_block_size in " + name);
                    }
                    rec.a8_block_size = static_cast<uint32_t>(bs);
                }
            } else {
                throw std::runtime_error("FITQ 2.0 unexpected field in tensor " + name + ": " + k);
            }
            if (cur.consume_if(',')) continue;
            cur.expect_char('}');
            break;
        }
    }

    if (rec.kind == Fitq2Kind::Unknown) {
        throw std::runtime_error("FITQ 2.0 unknown kind in " + name);
    }
    if (!has_shape) {
        throw std::runtime_error("FITQ 2.0 missing shape in " + name);
    }
    {
        size_t numel = 1u;
        for (int64_t d : rec.shape) {
            numel = checked_mul(numel, static_cast<size_t>(d), "tensor shape numel");
        }
    }
    if (!has_shard || !has_layer || rec.role.empty()) {
        throw std::runtime_error("FITQ 2.0 missing shard, layer, or role in " + name);
    }
    if (rec.kind != Fitq2Kind::Packed && rec.kind != Fitq2Kind::Plain8) {
        if (rec.has_sign_in || has_rot_in || has_rot_out) {
            throw std::runtime_error("FITQ 2.0 rotation fields not allowed on kind in " + name);
        }
    }

    std::unordered_set<std::string> expected_parts;
    switch (rec.kind) {
        case Fitq2Kind::Exact:
            expected_parts = {"data"};
            if (rec.dtype == Fitq2Dtype::None || rec.dtype == Fitq2Dtype::Unknown) {
                throw std::runtime_error("FITQ 2.0 invalid exact dtype in " + name);
            }
            break;
        case Fitq2Kind::Signs:
            expected_parts = {"bits"};
            if (!has_n || !has_block || rec.shape.size() != 1u || rec.shape[0] != rec.n) {
                throw std::runtime_error("FITQ 2.0 invalid signs record in " + name);
            }
            validate_rotation(rec.block, static_cast<size_t>(rec.shape[0]), true);
            break;
        case Fitq2Kind::Int8Row:
            expected_parts = {"u8", "scale"};
            if (rec.shape.size() != 2u) {
                throw std::runtime_error("FITQ 2.0 int8row requires 2D shape in " + name);
            }
            break;
        case Fitq2Kind::PackedRow:
        case Fitq2Kind::Packed:
        case Fitq2Kind::Plain8: {
            if (rec.shape.size() != 2u) {
                throw std::runtime_error("FITQ 2.0 matrix record requires 2D shape in " + name);
            }
            const size_t N = static_cast<size_t>(rec.shape[0]);
            const size_t K = static_cast<size_t>(rec.shape[1]);
            if (rec.kind == Fitq2Kind::Packed || rec.kind == Fitq2Kind::PackedRow) {
                const Fitq2CodeDesc* desc = nullptr;
                if (!rec.code.empty()) {
                    desc = lookup_by_name(rec.code);
                    if (desc == nullptr || desc->family == Family::plain8) {
                        throw std::runtime_error("FITQ 2.0 invalid packed code in " + name);
                    }
                    if (has_code_id && rec.code_id != desc->code_id) {
                        throw std::runtime_error("FITQ 2.0 mismatched code and code_id in " + name);
                    }
                    rec.code_id = desc->code_id;
                } else if (has_code_id) {
                    desc = lookup_by_id(rec.code_id);
                    if (desc == nullptr || desc->family == Family::plain8) {
                        throw std::runtime_error("FITQ 2.0 invalid packed code_id in " + name);
                    }
                    rec.code = desc->name;
                } else {
                    throw std::runtime_error("FITQ 2.0 missing packed code in " + name);
                }
                if (!rec.has_unit && !rec.has_unit_override) {
                    throw std::runtime_error("FITQ 2.0 missing unit in " + name);
                }
                if (!rec.has_unit && rec.has_unit_override) {
                    rec.unit = rec.unit_override;
                    rec.has_unit = true;
                }
                if (rec.effort.empty()) {
                    throw std::runtime_error("FITQ 2.0 missing effort in " + name);
                }
            }
            if (rec.kind == Fitq2Kind::PackedRow) {
                expected_parts = {"streams", "scale"};
                if ((K % 32u) != 0u) {
                    throw std::runtime_error("FITQ 2.0 packedrow width must be a multiple of 32 in " + name);
                }
            } else {
                if (rec.kind == Fitq2Kind::Packed) {
                    expected_parts = {"streams", "s_row"};
                    if (rec.tile_order != "input_major") {
                        throw std::runtime_error("FITQ 2.0 packed tile_order must be input_major in " + name);
                    }
                } else {
                    expected_parts = {"u8", "s_row"};
                    rec.code = "plain8";
                    rec.code_id = 8;
                }
                if ((N & 15u) != 0u || (K & 15u) != 0u) {
                    throw std::runtime_error("FITQ 2.0 matrix dimensions must be 16-aligned in " + name);
                }
                if (!has_rot_in || !has_rot_out) {
                    throw std::runtime_error("FITQ 2.0 missing rot_in or rot_out in " + name);
                }
                const bool has_out_signs = rec.parts.find("out_signs") != rec.parts.end();
                validate_rotation(rec.rot_in, K, rec.has_sign_in);
                validate_rotation(rec.rot_out, N, has_out_signs);
                if (rec.rot_out > 1u) expected_parts.insert("out_signs");
            }
            break;
        }
        default:
            break;
    }

    if (rec.parts.size() != expected_parts.size()) {
        throw std::runtime_error("FITQ 2.0 unexpected part count in " + name);
    }
    for (const auto& ep : expected_parts) {
        if (rec.parts.find(ep) == rec.parts.end()) {
            throw std::runtime_error("FITQ 2.0 missing required part '" + ep + "' in " + name);
        }
    }
    return rec;
}

}

struct Fitq2Manifest {
    std::string format;
    int32_t version = 0;
    std::string tile_order;
    Fitq2ManifestMeta meta;
    std::unordered_map<std::string, Fitq2TensorRecord> tensors;

    static std::string sha256_hex(const void* data, size_t len) {
        detail::Sha256 h;
        h.update(data, len);
        return h.finalize_hex();
    }

    static Fitq2Manifest parse_bytes(const char* data, size_t len, bool verify_signature = true) {
        if (data == nullptr || len == 0u) {
            throw std::runtime_error("FITQ 2.0 manifest is empty");
        }
        if (len > kFitq2MaxManifestBytes) {
            throw std::runtime_error("FITQ 2.0 manifest exceeds maximum allowed size");
        }
        for (size_t i = 0; i < len; ++i) {
            if (static_cast<unsigned char>(data[i]) >= 0x80u) {
                throw std::runtime_error("FITQ 2.0 manifest must be valid ASCII");
            }
        }

        detail::StreamJsonCursor cur(data, len);
        cur.expect_char('{');
        Fitq2Manifest out;
        std::unordered_set<std::string> seen;
        bool has_meta = false;
        bool has_tensors = false;
        if (!cur.consume_if('}')) {
            while (true) {
                std::string k = cur.parse_string();
                if (!seen.insert(k).second) {
                    throw std::runtime_error("FITQ 2.0 duplicate top-level key: " + k);
                }
                cur.expect_char(':');
                if (k == "format") {
                    out.format = cur.parse_string();
                } else if (k == "version") {
                    const int64_t v = cur.parse_i64();
                    if (v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max()) {
                        throw std::runtime_error("FITQ 2.0 invalid version");
                    }
                    out.version = static_cast<int32_t>(v);
                } else if (k == "tile_order") {
                    out.tile_order = cur.parse_string();
                } else if (k == "meta") {
                    out.meta = detail::parse_manifest_meta(cur);
                    has_meta = true;
                } else if (k == "tensors") {
                    cur.expect_char('{');
                    if (!cur.consume_if('}')) {
                        while (true) {
                            std::string tname = cur.parse_string();
                            cur.expect_char(':');
                            Fitq2TensorRecord rec = detail::parse_tensor_record(tname, cur);
                            if (!out.tensors.emplace(std::move(tname), std::move(rec)).second) {
                                throw std::runtime_error("FITQ 2.0 duplicate tensor record");
                            }
                            if (cur.consume_if(',')) continue;
                            cur.expect_char('}');
                            break;
                        }
                    }
                    has_tensors = true;
                } else {
                    cur.skip_value(1);
                }
                if (cur.consume_if(',')) continue;
                cur.expect_char('}');
                break;
            }
        }
        if (!cur.eof()) {
            throw std::runtime_error("FITQ 2.0 trailing data after manifest JSON");
        }

        if (out.format != "FITQ" || out.version != 2 || out.tile_order != "input_major") {
            throw std::runtime_error("FITQ 2.0 invalid manifest header");
        }
        if (!has_meta || !has_tensors || out.tensors.empty()) {
            throw std::runtime_error("FITQ 2.0 missing metadata or tensors");
        }
        if (!out.meta.required_features.empty()) {
            throw std::runtime_error("FITQ 2.0 unsupported required_features");
        }
        if (out.meta.shards.empty()) {
            throw std::runtime_error("FITQ 2.0 missing or empty meta.shards");
        }

        if (verify_signature) {
            if (!detail::is_lower_hex64(out.meta.signature)) {
                throw std::runtime_error("FITQ 2.0 missing or malformed manifest signature");
            }
            const std::string token = "\"signature\":\"" + out.meta.signature + "\"";
            const std::string_view raw(data, len);
            const size_t first = raw.find(token);
            if (first == std::string_view::npos || raw.find(token, first + 1u) != std::string_view::npos) {
                throw std::runtime_error("FITQ 2.0 ambiguous or missing signature field");
            }
            const std::string zeros64(64u, '0');
            detail::Sha256 h;
            h.update(data, first + 13u);
            h.update(zeros64.data(), 64u);
            h.update(data + first + 13u + 64u, len - (first + 13u + 64u));
            if (h.finalize_hex() != out.meta.signature) {
                throw std::runtime_error("FITQ 2.0 manifest signature mismatch");
            }
        }

        std::unordered_set<std::string> used_parts;
        for (const auto& kv : out.tensors) {
            const auto& rec = kv.second;
            if (rec.shard < 0 || static_cast<size_t>(rec.shard) >= out.meta.shards.size()) {
                throw std::runtime_error("FITQ 2.0 tensor references out-of-range shard: " + rec.name);
            }
            if (rec.has_sign_in) {
                auto it = out.tensors.find(rec.sign_in);
                if (rec.shape.size() != 2u || it == out.tensors.end() || it->second.kind != Fitq2Kind::Signs ||
                    it->second.n != rec.shape[1] || it->second.block != rec.rot_in) {
                    throw std::runtime_error("FITQ 2.0 missing or incompatible sign_in for " + rec.name);
                }
            }
            for (const auto& pkv : rec.parts) {
                if (!used_parts.insert(pkv.second).second) {
                    throw std::runtime_error("FITQ 2.0 duplicate part name: " + pkv.second);
                }
            }
        }

        if (!out.meta.weights_sha256.empty() && !detail::is_lower_hex64(out.meta.weights_sha256)) {
            throw std::runtime_error("FITQ 2.0 invalid meta.weights_sha256");
        }
        if (!out.meta.tensor_sha256.empty()) {
            if (out.meta.tensor_sha256.size() != out.tensors.size()) {
                throw std::runtime_error("FITQ 2.0 tensor_sha256 key count mismatch");
            }
            for (const auto& kv : out.tensors) {
                if (out.meta.tensor_sha256.find(kv.first) == out.meta.tensor_sha256.end()) {
                    throw std::runtime_error("FITQ 2.0 missing tensor_sha256 entry for " + kv.first);
                }
            }
        }

        return out;
    }

    static Fitq2Manifest load(const std::string& path, bool verify_signature = true) {
        std::error_code ec;
        std::filesystem::path p(path);
        if (std::filesystem::is_directory(p, ec) && !ec) {
            p /= "fitq_manifest.json";
        }
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (!f) {
            throw std::runtime_error("FITQ 2.0 failed to open manifest: " + p.string());
        }
        const std::streamoff sz = f.tellg();
        if (sz <= 0 || static_cast<size_t>(sz) > kFitq2MaxManifestBytes) {
            throw std::runtime_error("FITQ 2.0 invalid manifest file size: " + p.string());
        }
        f.seekg(0, std::ios::beg);
        std::string raw(static_cast<size_t>(sz), '\0');
        if (!f.read(raw.data(), sz)) {
            throw std::runtime_error("FITQ 2.0 failed to read manifest: " + p.string());
        }
        return parse_bytes(raw.data(), raw.size(), verify_signature);
    }
};

inline bool is_fitq2_safetensors_shard(const std::string& path) noexcept {
    try {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint8_t len_buf[8] = {};
        if (!f.read(reinterpret_cast<char*>(len_buf), 8)) return false;
        uint64_t hlen = 0u;
        for (int i = 0; i < 8; ++i) {
            hlen |= static_cast<uint64_t>(len_buf[i]) << (8 * i);
        }
        if (hlen == 0u || hlen > kFitq2MaxSafetensorsHeaderBytes) return false;
        std::string hdr(static_cast<size_t>(hlen), '\0');
        if (!f.read(hdr.data(), static_cast<std::streamsize>(hlen))) return false;

        detail::StreamJsonCursor cur(hdr.data(), hdr.size());
        cur.expect_char('{');
        if (cur.consume_if('}')) return false;
        while (true) {
            std::string k = cur.parse_string();
            cur.expect_char(':');
            if (k == "__metadata__") {
                cur.expect_char('{');
                std::string fmt;
                std::string ver;
                if (!cur.consume_if('}')) {
                    while (true) {
                        std::string mk = cur.parse_string();
                        cur.expect_char(':');
                        if (mk == "format" && cur.peek() == '"') {
                            fmt = cur.parse_string();
                        } else if (mk == "version" && cur.peek() == '"') {
                            ver = cur.parse_string();
                        } else {
                            cur.skip_value(2);
                        }
                        if (cur.consume_if(',')) continue;
                        cur.expect_char('}');
                        break;
                    }
                }
                return fmt == "fitq" && ver.size() >= 2u && ver[0] == '2' && ver[1] == '.';
            }
            cur.skip_value(1);
            if (cur.consume_if(',')) continue;
            cur.expect_char('}');
            break;
        }
        return false;
    } catch (...) {
        return false;
    }
}

inline bool is_fitq2_model_dir(const std::string& dir) noexcept {
    if (dir.empty()) return false;
    std::error_code ec;
    const std::filesystem::path base(dir);
    if (!std::filesystem::is_directory(base, ec) || ec) return false;
    const std::filesystem::path manifest_path = base / "fitq_manifest.json";
    if (!std::filesystem::is_regular_file(manifest_path, ec) || ec) return false;

    std::vector<std::filesystem::path> shards;
    for (const auto& entry : std::filesystem::directory_iterator(base, ec)) {
        if (ec) return false;
        std::error_code fec;
        if (!entry.is_regular_file(fec) || fec) continue;
        if (entry.path().extension() == ".safetensors") {
            shards.push_back(entry.path());
        }
    }
    std::sort(shards.begin(), shards.end());
    for (const auto& sh : shards) {
        if (is_fitq2_safetensors_shard(sh.string())) return true;
    }
    try {
        const Fitq2Manifest m = Fitq2Manifest::load(manifest_path.string(), false);
        for (const auto& se : m.meta.shards) {
            const std::filesystem::path sp = base / se.file;
            std::error_code sec;
            if (std::filesystem::is_regular_file(sp, sec) && !sec &&
                is_fitq2_safetensors_shard(sp.string())) {
                return true;
            }
        }
    } catch (...) {
        return false;
    }
    return false;
}

}

using fitq2::is_fitq2_model_dir;

}
