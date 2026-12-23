#pragma once
#include "fitq_format.hpp"
#include "json.hpp"
#ifdef _WIN32
#include "win32_compat.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ink {

namespace fitq_detail {

struct FitqSha256 {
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

inline bool is_lower_hex64(const std::string& s) noexcept {
    if (s.size() != 64u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline bool is_valid_source_filename(const std::string& name) noexcept {
    if (name.empty() || name == "." || name == "..") return false;
    if (name.size() >= 5u && name.compare(name.size() - 5u, 5u, ".fitq") == 0) return false;
    for (char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline bool is_exact_int64_value(const json::Value& v, int64_t& out) noexcept {
    if (!v.is_number() || !std::isfinite(v.num)) return false;
    if (std::floor(v.num) != v.num) return false;
    if (v.num < -9007199254740992.0 || v.num > 9007199254740992.0) return false;
    out = static_cast<int64_t>(v.num);
    return true;
}

inline bool is_exact_u64_value(const json::Value& v, uint64_t& out) noexcept {
    int64_t i = 0;
    if (!is_exact_int64_value(v, i) || i < 0) return false;
    out = static_cast<uint64_t>(i);
    return true;
}

struct JsonHeaderScan {
    size_t tensors_start = 0;
    size_t tensors_end = 0;
    bool has_tensors = false;
    size_t tensor_sha_start = 0;
    size_t tensor_sha_end = 0;
    bool has_tensor_sha = false;
};

class StrictJsonScanner {
    const char* s_;
    size_t len_;
    size_t pos_ = 0;

    void skip_ws() noexcept {
        while (pos_ < len_ && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) ++pos_;
    }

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
        if (pos_ + 4u > len_) throw std::runtime_error("FITQ header JSON truncated \\u escape");
        uint32_t v = 0u;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("FITQ header JSON invalid hex digit in \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        if (pos_ >= len_ || s_[pos_] != '"') throw std::runtime_error("FITQ header JSON expected string");
        ++pos_;
        std::string out;
        while (pos_ < len_) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= len_) throw std::runtime_error("FITQ header JSON truncated escape");
                char e = s_[pos_++];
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
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 6u <= len_ && s_[pos_] == '\\' && s_[pos_ + 1u] == 'u') {
                            pos_ += 2u;
                            const uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("FITQ header JSON unterminated string");
    }

    void scan_value(int depth, bool in_top_meta, JsonHeaderScan& out) {
        skip_ws();
        if (pos_ >= len_) throw std::runtime_error("FITQ header JSON unexpected EOF");
        if (depth > json::kMaxJsonDepth) throw std::runtime_error("FITQ header JSON nesting too deep");
        char c = s_[pos_];
        if (c == '"') {
            (void)parse_string();
            return;
        }
        if (c == '{') {
            ++pos_;
            skip_ws();
            if (pos_ < len_ && s_[pos_] == '}') {
                ++pos_;
                return;
            }
            std::unordered_set<std::string> seen;
            while (true) {
                skip_ws();
                std::string k = parse_string();
                if (!seen.insert(k).second) {
                    throw std::runtime_error("FITQ header JSON duplicate key: " + k);
                }
                skip_ws();
                if (pos_ >= len_ || s_[pos_] != ':') throw std::runtime_error("FITQ header JSON expected ':'");
                ++pos_;
                skip_ws();
                const size_t val_start = pos_;
                const bool child_is_top_meta = (depth == 0 && k == "meta");
                scan_value(depth + 1, child_is_top_meta, out);
                const size_t val_end = pos_;
                if (depth == 0 && k == "tensors") {
                    out.tensors_start = val_start;
                    out.tensors_end = val_end;
                    out.has_tensors = true;
                } else if (in_top_meta && depth == 1 && k == "tensor_sha256") {
                    out.tensor_sha_start = val_start;
                    out.tensor_sha_end = val_end;
                    out.has_tensor_sha = true;
                }
                skip_ws();
                if (pos_ < len_ && s_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < len_ && s_[pos_] == '}') {
                    ++pos_;
                    return;
                }
                throw std::runtime_error("FITQ header JSON expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++pos_;
            skip_ws();
            if (pos_ < len_ && s_[pos_] == ']') {
                ++pos_;
                return;
            }
            while (true) {
                scan_value(depth + 1, false, out);
                skip_ws();
                if (pos_ < len_ && s_[pos_] == ',') {
                    ++pos_;
                    continue;
                }
                if (pos_ < len_ && s_[pos_] == ']') {
                    ++pos_;
                    return;
                }
                throw std::runtime_error("FITQ header JSON expected ',' or ']'");
            }
        }
        if (c == 't' && pos_ + 4u <= len_ && std::memcmp(s_ + pos_, "true", 4u) == 0) {
            pos_ += 4u;
            return;
        }
        if (c == 'f' && pos_ + 5u <= len_ && std::memcmp(s_ + pos_, "false", 5u) == 0) {
            pos_ += 5u;
            return;
        }
        if (c == 'n' && pos_ + 4u <= len_ && std::memcmp(s_ + pos_, "null", 4u) == 0) {
            pos_ += 4u;
            return;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (s_[pos_] == '-') ++pos_;
            if (pos_ >= len_ || !(s_[pos_] >= '0' && s_[pos_] <= '9')) {
                throw std::runtime_error("FITQ header JSON malformed number");
            }
            while (pos_ < len_ && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            if (pos_ < len_ && s_[pos_] == '.') {
                ++pos_;
                if (pos_ >= len_ || !(s_[pos_] >= '0' && s_[pos_] <= '9')) {
                    throw std::runtime_error("FITQ header JSON malformed fraction");
                }
                while (pos_ < len_ && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            }
            if (pos_ < len_ && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
                ++pos_;
                if (pos_ < len_ && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
                if (pos_ >= len_ || !(s_[pos_] >= '0' && s_[pos_] <= '9')) {
                    throw std::runtime_error("FITQ header JSON malformed exponent");
                }
                while (pos_ < len_ && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
            }
            return;
        }
        throw std::runtime_error("FITQ header JSON unexpected token");
    }

public:
    StrictJsonScanner(const char* s, size_t len) noexcept : s_(s), len_(len) {}

    JsonHeaderScan scan() {
        JsonHeaderScan out;
        scan_value(0, false, out);
        skip_ws();
        if (pos_ != len_) throw std::runtime_error("FITQ header JSON trailing content");
        return out;
    }
};

}

inline std::string find_fitq_file(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir_path(dir);
    if (!fs::is_directory(dir_path, ec)) {
        throw std::runtime_error("FITQ model directory does not exist: " + dir);
    }
    std::vector<fs::path> matches;
    for (const auto& entry : fs::directory_iterator(dir_path, ec)) {
        if (ec) {
            throw std::runtime_error("Failed to iterate FITQ model directory: " + dir);
        }
        std::error_code fec;
        if (!entry.is_regular_file(fec)) continue;
        const fs::path p = entry.path();
        if (p.extension() == ".fitq") {
            matches.push_back(p);
        }
    }
    if (matches.empty()) {
        throw std::runtime_error("No .fitq weights file found in directory: " + dir);
    }
    if (matches.size() > 1u) {
        std::sort(matches.begin(), matches.end());
        throw std::runtime_error(
            "Ambiguous FITQ directory '" + dir + "': found " + std::to_string(matches.size()) +
            " .fitq files (expected exactly 1)");
    }
    return matches[0].string();
}

class FitqFile {
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t file_size_ = 0;
    uint64_t payload_offset_ = 0;
    uint64_t payload_bytes_ = 0;
    std::string path_;
    FitqModelNames names_;
    std::string weights_sha256_;
    std::string signature_;
    json::Value meta_;
    std::map<std::string, FitqTensorMeta> tensors_;
    std::vector<std::pair<std::string, std::string>> skipped_unknown_;

    static void pread_exact(int fd, void* dst, size_t nbytes, int64_t offset, const std::string& ctx) {
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t got = 0;
        while (got < nbytes) {
#ifdef _WIN32
            const ssize_t r = ink::win32::pread_fd(fd, out + got, nbytes - got, offset + static_cast<int64_t>(got));
#else
            const ssize_t r = ::pread(fd, out + got, nbytes - got, static_cast<off_t>(offset + static_cast<int64_t>(got)));
#endif
            if (r <= 0) throw std::runtime_error("FITQ pread failed for " + ctx);
            got += static_cast<size_t>(r);
        }
    }

    void read_file_range(uint64_t file_off, void* dst, size_t nbytes, const std::string& ctx) const {
        if (nbytes == 0u) return;
        if (mapped_ != nullptr) {
            std::memcpy(dst, static_cast<const uint8_t*>(mapped_) + file_off, nbytes);
        } else {
            pread_exact(fd_, dst, nbytes, static_cast<int64_t>(file_off), ctx);
        }
    }

    void verify_zero_range(uint64_t payload_start, uint64_t nbytes) const {
        if (nbytes == 0ULL) return;
        if (mapped_ != nullptr) {
            const uint8_t* p = static_cast<const uint8_t*>(mapped_) + payload_offset_ + payload_start;
            for (uint64_t i = 0; i < nbytes; ++i) {
                if (p[i] != 0u) {
                    throw std::runtime_error("FITQ non-zero gap byte between parts at payload offset " +
                                             std::to_string(payload_start + i));
                }
            }
            return;
        }
        uint8_t buf[64];
        uint64_t done = 0;
        while (done < nbytes) {
            const size_t take = static_cast<size_t>(std::min<uint64_t>(sizeof(buf), nbytes - done));
            pread_exact(fd_, buf, take, static_cast<int64_t>(payload_offset_ + payload_start + done), "gap");
            for (size_t i = 0; i < take; ++i) {
                if (buf[i] != 0u) {
                    throw std::runtime_error("FITQ non-zero gap byte between parts at payload offset " +
                                             std::to_string(payload_start + done + i));
                }
            }
            done += take;
        }
    }

    static bool has_only_allowed_keys(const std::map<std::string, json::Value>& obj,
                                      const std::initializer_list<const char*>& allowed) {
        for (const auto& kv : obj) {
            bool found = false;
            for (const char* k : allowed) {
                if (kv.first == k) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

    static bool has_exact_parts(const std::map<std::string, FitqPartSpan>& parts,
                                const std::initializer_list<const char*>& expected) {
        if (parts.size() != expected.size()) return false;
        for (const char* p : expected) {
            if (parts.find(p) == parts.end()) return false;
        }
        return true;
    }

    static void validate_rot_fields(const std::string& tname,
                                    const json::Value& entry,
                                    uint64_t N,
                                    uint64_t K,
                                    FitqTensorMeta& m) {
        if (!entry.contains("rot_in") || !entry.contains("rot_out") || !entry.contains("sign_in")) {
            throw std::runtime_error("FITQ record '" + tname + "' missing rotation fields");
        }
        uint64_t ri = 0, ro = 0;
        if (!fitq_detail::is_exact_u64_value(entry["rot_in"], ri) ||
            !fitq_detail::is_exact_u64_value(entry["rot_out"], ro)) {
            throw std::runtime_error("FITQ record '" + tname + "' invalid rot_in/rot_out type");
        }
        if (!fitq_is_power_of_two(ri) || (K % ri) != 0ULL ||
            !fitq_is_power_of_two(ro) || (N % ro) != 0ULL ||
            ri > std::numeric_limits<uint32_t>::max() || ro > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("FITQ record '" + tname + "' invalid rot_in/rot_out block size");
        }
        m.rot_in = static_cast<uint32_t>(ri);
        m.rot_out = static_cast<uint32_t>(ro);

        const auto& si = entry["sign_in"];
        if (m.rot_in == 1u) {
            if (!si.is_null()) {
                throw std::runtime_error("FITQ record '" + tname + "' sign_in must be null when rot_in == 1");
            }
            m.has_sign_in = false;
        } else {
            if (!si.is_string() || si.as_str().empty()) {
                throw std::runtime_error("FITQ record '" + tname + "' sign_in must be non-empty string when rot_in > 1");
            }
            m.sign_in = si.as_str();
            m.has_sign_in = true;
        }
    }

    static void validate_code_fields(const std::string& tname,
                                     const json::Value& entry,
                                     const FitqCodeSpec& spec,
                                     FitqTensorMeta& m) {
        if (!entry.contains("effort") || !entry["effort"].is_string() ||
            !entry.contains("unit") || !entry["unit"].is_number() ||
            !entry.contains("centre") || !entry["centre"].is_number() ||
            !entry.contains("L") || !entry.contains("kS") || !entry.contains("V")) {
            throw std::runtime_error("FITQ record '" + tname + "' missing packed code fields");
        }
        m.effort = entry["effort"].as_str();
        const double unit_d = entry["unit"].as_double();
        const float unit_f = static_cast<float>(unit_d);
        if (!std::isfinite(unit_d) || unit_d <= 0.0 || static_cast<double>(unit_f) != unit_d) {
            throw std::runtime_error("FITQ record '" + tname + "' unit must be finite, positive, and exact fp32");
        }
        m.unit = unit_d;
        m.unit_f32 = unit_f;

        const double expected_centre = static_cast<double>(spec.centre256) / 256.0;
        const double centre_d = entry["centre"].as_double();
        if (!std::isfinite(centre_d) || centre_d != expected_centre) {
            throw std::runtime_error("FITQ record '" + tname + "' centre mismatch for code " + spec.name);
        }
        m.centre = centre_d;

        uint64_t l_val = 0, ks_val = 0, v_val = 0;
        if (!fitq_detail::is_exact_u64_value(entry["L"], l_val) ||
            !fitq_detail::is_exact_u64_value(entry["kS"], ks_val) ||
            !fitq_detail::is_exact_u64_value(entry["V"], v_val) ||
            l_val != spec.L || ks_val != spec.kS || v_val != spec.V) {
            throw std::runtime_error("FITQ record '" + tname + "' L/kS/V mismatch for code " + spec.name);
        }
        m.L = static_cast<uint32_t>(l_val);
        m.kS = static_cast<uint32_t>(ks_val);
        m.V = static_cast<uint32_t>(v_val);
    }

    void validate_part_values(const FitqTensorMeta& m) const {
        auto check_scales = [&](const std::string& part_name, size_t n_rows) {
            const auto& sp = m.parts.at(part_name);
            std::vector<uint8_t> tmp;
            const uint8_t* ptr = part_ptr(m.name, part_name);
            if (ptr == nullptr) {
                tmp.resize(static_cast<size_t>(sp.nbytes));
                read_file_range(payload_offset_ + sp.offset, tmp.data(), tmp.size(), m.name);
                ptr = tmp.data();
            }
            for (size_t r = 0; r < n_rows; ++r) {
                const float sf = fitq_f16_to_f32(fitq_read_u16_le(ptr + r * 2u));
                if (!std::isfinite(sf) || sf == 0.0f) {
                    throw std::runtime_error("FITQ record '" + m.name + "' has non-finite or zero scale in " + part_name);
                }
            }
        };

        auto check_signs = [&](const std::string& part_name, size_t n_bits) {
            const auto& sp = m.parts.at(part_name);
            std::vector<uint32_t> tmp(static_cast<size_t>(sp.nbytes) / 4u);
            read_file_range(payload_offset_ + sp.offset, tmp.data(), static_cast<size_t>(sp.nbytes), m.name);
            if (!fitq_check_unused_sign_bits(tmp.data(), n_bits)) {
                throw std::runtime_error("FITQ record '" + m.name + "' has non-zero unused sign bits in " + part_name);
            }
        };

        if (m.kind == FitqKind::Packed || m.kind == FitqKind::Plain8) {
            const size_t N = static_cast<size_t>(m.shape[0]);
            check_scales("s_row", N);
            if (m.rot_out > 1u) {
                check_signs("out_signs", N);
            }
        } else if (m.kind == FitqKind::Int8Row) {
            check_scales("scale", static_cast<size_t>(m.shape[0]));
        } else if (m.kind == FitqKind::Signs) {
            check_signs("bits", static_cast<size_t>(m.signs_n));
        } else if (m.kind == FitqKind::PackedRow) {
            const size_t R = static_cast<size_t>(m.shape[0]);
            const size_t d = static_cast<size_t>(m.shape[1]);
            check_scales("scale", R);
            const size_t rem = d & 255u;
            if (rem > 0u) {
                const FitqCodeSpec* spec = fitq_code_spec(m.code);
                const size_t full_pieces = d / 256u;
                const size_t row_stride = static_cast<size_t>(fitq_packedrow_stride_words(*spec, static_cast<uint64_t>(d)));
                const size_t tail_words = static_cast<size_t>(fitq_ring_words(*spec, static_cast<uint64_t>(rem)));
                const auto& sp = m.parts.at("streams");
                std::vector<uint32_t> tw(tail_words);
                for (size_t r = 0; r < R; ++r) {
                    const uint64_t word_off = static_cast<uint64_t>(r * row_stride + full_pieces * spec->W);
                    read_file_range(payload_offset_ + sp.offset + word_off * 4ULL, tw.data(), tail_words * 4u, m.name);
                    if (fitq_check_pad_bits(*spec, tw.data(), static_cast<int>(rem)) != 0) {
                        throw std::runtime_error("FITQ record '" + m.name + "' has non-zero packedrow tail pad bits");
                    }
                }
            }
        } else if (m.kind == FitqKind::Exact && m.dtype == FitqDtype::Bool) {
            const auto& sp = m.parts.at("data");
            std::vector<uint8_t> tmp(static_cast<size_t>(sp.nbytes));
            read_file_range(payload_offset_ + sp.offset, tmp.data(), tmp.size(), m.name);
            for (uint8_t b : tmp) {
                if (b > 1u) {
                    throw std::runtime_error("FITQ record '" + m.name + "' has invalid BOOL byte");
                }
            }
        }
    }

    struct ResolvedBuffers {
        std::vector<uint8_t> b_primary;
        std::vector<uint8_t> b_scale;
        std::vector<uint8_t> b_sin;
        std::vector<uint8_t> b_sout;
        const uint8_t* primary = nullptr;
        const uint16_t* scales = nullptr;
        const uint32_t* sin_bits = nullptr;
        const uint32_t* sout_bits = nullptr;
    };

    const uint8_t* load_part_view(const std::string& tname,
                                  const std::string& pname,
                                  std::vector<uint8_t>& storage) const {
        const uint8_t* p = part_ptr(tname, pname);
        if (p != nullptr) return p;
        const auto sp = part_span(tname, pname);
        storage.resize(sp.second);
        read_part(tname, pname, storage.data(), sp.second);
        return storage.data();
    }

    ResolvedBuffers resolve_tensor_buffers(const FitqTensorMeta& m, bool allow_table_kinds) const {
        ResolvedBuffers r;
        if (m.kind == FitqKind::Exact) {
            r.primary = load_part_view(m.name, "data", r.b_primary);
        } else if (m.kind == FitqKind::Packed) {
            r.primary = load_part_view(m.name, "streams", r.b_primary);
            r.scales = reinterpret_cast<const uint16_t*>(load_part_view(m.name, "s_row", r.b_scale));
            if (m.has_sign_in) r.sin_bits = reinterpret_cast<const uint32_t*>(load_part_view(m.sign_in, "bits", r.b_sin));
            if (m.rot_out > 1u) r.sout_bits = reinterpret_cast<const uint32_t*>(load_part_view(m.name, "out_signs", r.b_sout));
        } else if (m.kind == FitqKind::Plain8) {
            r.primary = load_part_view(m.name, "u8", r.b_primary);
            r.scales = reinterpret_cast<const uint16_t*>(load_part_view(m.name, "s_row", r.b_scale));
            if (m.has_sign_in) r.sin_bits = reinterpret_cast<const uint32_t*>(load_part_view(m.sign_in, "bits", r.b_sin));
            if (m.rot_out > 1u) r.sout_bits = reinterpret_cast<const uint32_t*>(load_part_view(m.name, "out_signs", r.b_sout));
        } else if (allow_table_kinds && m.kind == FitqKind::Int8Row) {
            r.primary = load_part_view(m.name, "u8", r.b_primary);
            r.scales = reinterpret_cast<const uint16_t*>(load_part_view(m.name, "scale", r.b_scale));
        } else if (allow_table_kinds && m.kind == FitqKind::PackedRow) {
            r.primary = load_part_view(m.name, "streams", r.b_primary);
            r.scales = reinterpret_cast<const uint16_t*>(load_part_view(m.name, "scale", r.b_scale));
        } else {
            throw std::runtime_error("FITQ unsupported operation for tensor '" + m.name + "' of kind " + m.kind_str);
        }
        return r;
    }

public:
    FitqFile() = default;
    ~FitqFile() { close(); }
    FitqFile(const FitqFile&) = delete;
    FitqFile& operator=(const FitqFile&) = delete;

    FitqFile(FitqFile&& other) noexcept
        : fd_(other.fd_),
          mapped_(other.mapped_),
          file_size_(other.file_size_),
          payload_offset_(other.payload_offset_),
          payload_bytes_(other.payload_bytes_),
          path_(std::move(other.path_)),
          names_(std::move(other.names_)),
          weights_sha256_(std::move(other.weights_sha256_)),
          signature_(std::move(other.signature_)),
          meta_(std::move(other.meta_)),
          tensors_(std::move(other.tensors_)),
          skipped_unknown_(std::move(other.skipped_unknown_)) {
        other.fd_ = -1;
        other.mapped_ = nullptr;
        other.file_size_ = 0;
        other.payload_offset_ = 0;
        other.payload_bytes_ = 0;
    }

    FitqFile& operator=(FitqFile&& other) noexcept {
        if (this != &other) {
            close();
            fd_ = other.fd_;
            mapped_ = other.mapped_;
            file_size_ = other.file_size_;
            payload_offset_ = other.payload_offset_;
            payload_bytes_ = other.payload_bytes_;
            path_ = std::move(other.path_);
            names_ = std::move(other.names_);
            weights_sha256_ = std::move(other.weights_sha256_);
            signature_ = std::move(other.signature_);
            meta_ = std::move(other.meta_);
            tensors_ = std::move(other.tensors_);
            skipped_unknown_ = std::move(other.skipped_unknown_);
            other.fd_ = -1;
            other.mapped_ = nullptr;
            other.file_size_ = 0;
            other.payload_offset_ = 0;
            other.payload_bytes_ = 0;
        }
        return *this;
    }

    static std::string sha256_hex(const void* data, size_t nbytes) {
        fitq_detail::FitqSha256 h;
        h.update(data, nbytes);
        return h.finalize_hex();
    }

    void close() noexcept {
#ifdef _WIN32
        if (mapped_ != nullptr && file_size_ > 0u) {
            ink::win32::munmap_readonly(mapped_, file_size_);
        }
        if (fd_ >= 0) {
            ::_close(fd_);
        }
#else
        if (mapped_ != nullptr && file_size_ > 0u) {
            ::munmap(mapped_, file_size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
#endif
        fd_ = -1;
        mapped_ = nullptr;
        file_size_ = 0;
        payload_offset_ = 0;
        payload_bytes_ = 0;
        path_.clear();
        names_ = FitqModelNames{};
        weights_sha256_.clear();
        signature_.clear();
        meta_ = json::Value{};
        tensors_.clear();
        skipped_unknown_.clear();
    }

    void open(const std::string& path_or_dir, bool verify_payload_sha256 = true) {
        close();
        std::string resolved_path = path_or_dir;
        {
            std::error_code ec;
            if (std::filesystem::is_directory(std::filesystem::path(path_or_dir), ec)) {
                resolved_path = find_fitq_file(path_or_dir);
            }
        }

#ifdef _WIN32
        int fd = ::_open(resolved_path.c_str(), _O_RDONLY | _O_BINARY);
        if (fd < 0) throw std::runtime_error("Failed to open FITQ file: " + resolved_path);
        struct __stat64 st_buf{};
        if (::_fstat64(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) || st_buf.st_size < static_cast<int64_t>(kFitqPrefixBytes)) {
            ::_close(fd);
            throw std::runtime_error("Invalid FITQ file: " + resolved_path);
        }
        const size_t file_size = static_cast<size_t>(st_buf.st_size);
        void* mapped = ink::win32::mmap_readonly_fd(fd, file_size);
#else
        int fd = ::open(resolved_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Failed to open FITQ file: " + resolved_path);
        struct stat st_buf{};
        if (::fstat(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) || st_buf.st_size < static_cast<off_t>(kFitqPrefixBytes)) {
            ::close(fd);
            throw std::runtime_error("Invalid FITQ file: " + resolved_path);
        }
        const size_t file_size = static_cast<size_t>(st_buf.st_size);
        void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) mapped = nullptr;
#endif

        fd_ = fd;
        mapped_ = mapped;
        file_size_ = file_size;
        path_ = resolved_path;

        try {
            uint8_t prefix_buf[kFitqPrefixBytes];
            read_file_range(0ULL, prefix_buf, kFitqPrefixBytes, resolved_path);
            const FitqContainerPrefix pref = fitq_parse_container_prefix(prefix_buf, file_size_);
            payload_offset_ = pref.payload_offset;
            payload_bytes_ = pref.payload_bytes;

            std::string raw_hdr(static_cast<size_t>(pref.header_len), '\0');
            read_file_range(static_cast<uint64_t>(kFitqPrefixBytes), raw_hdr.data(), raw_hdr.size(), resolved_path);

            size_t json_len = 0;
            fitq_validate_header_padding(raw_hdr.data(), raw_hdr.size(), json_len);
            const std::string json_text(raw_hdr.data(), json_len);

            fitq_detail::StrictJsonScanner scanner(json_text.data(), json_text.size());
            const fitq_detail::JsonHeaderScan scan = scanner.scan();

            const json::Value root = json::parse(json_text);
            if (!root.is_object() || root.obj.size() != 4u ||
                !root.contains("format") || !root.contains("version") ||
                !root.contains("meta") || !root.contains("tensors")) {
                throw std::runtime_error("FITQ header top-level keys must be exactly format, meta, tensors, version");
            }
            if (!root["format"].is_string() || root["format"].as_str() != "FITQ") {
                throw std::runtime_error("FITQ header format must be 'FITQ'");
            }
            uint64_t hdr_ver = 0;
            if (!fitq_detail::is_exact_u64_value(root["version"], hdr_ver) || hdr_ver != 1ULL) {
                throw std::runtime_error("FITQ header version must be 1");
            }
            const json::Value& meta_v = root["meta"];
            const json::Value& tensors_v = root["tensors"];
            if (!meta_v.is_object() || !tensors_v.is_object() || tensors_v.obj.empty()) {
                throw std::runtime_error("FITQ header meta must be object and tensors must be non-empty object");
            }

            if (meta_v.contains("sizes") || meta_v.contains("stats")) {
                throw std::runtime_error("FITQ 1.0 header must not contain meta.sizes or meta.stats");
            }

            if (!meta_v.contains("names") || !meta_v["names"].is_object() || meta_v["names"].obj.size() != 4u) {
                throw std::runtime_error("FITQ header missing or malformed meta.names");
            }
            const auto& nv = meta_v["names"];
            if (!nv.contains("layers") || !nv.contains("experts") || !nv.contains("embedding") || !nv.contains("head") ||
                !nv["layers"].is_string() || nv["layers"].as_str().empty() ||
                !nv["experts"].is_string() || nv["experts"].as_str().empty() ||
                !nv["embedding"].is_string() || nv["embedding"].as_str().empty() ||
                !nv["head"].is_string() || nv["head"].as_str().empty()) {
                throw std::runtime_error("FITQ meta.names must have 4 non-empty strings: layers, experts, embedding, head");
            }
            names_.layers = nv["layers"].as_str();
            names_.experts = nv["experts"].as_str();
            names_.embedding = nv["embedding"].as_str();
            names_.head = nv["head"].as_str();

            if (!meta_v.contains("signature") || !meta_v["signature"].is_string() ||
                !fitq_detail::is_lower_hex64(meta_v["signature"].as_str())) {
                throw std::runtime_error("FITQ header missing or malformed meta.signature");
            }
            signature_ = meta_v["signature"].as_str();

            if (!meta_v.contains("weights_sha256") || !meta_v["weights_sha256"].is_string() ||
                !fitq_detail::is_lower_hex64(meta_v["weights_sha256"].as_str())) {
                throw std::runtime_error("FITQ header missing or malformed meta.weights_sha256");
            }
            weights_sha256_ = meta_v["weights_sha256"].as_str();

            if (!meta_v.contains("tensor_sha256") || !meta_v["tensor_sha256"].is_object() ||
                !scan.has_tensors || !scan.has_tensor_sha) {
                throw std::runtime_error("FITQ header missing or malformed meta.tensor_sha256");
            }
            const auto& tsha_v = meta_v["tensor_sha256"];
            if (tsha_v.obj.size() != tensors_v.obj.size()) {
                throw std::runtime_error("FITQ meta.tensor_sha256 keys do not match tensors");
            }

            {
                const std::string needle = "\"signature\":\"";
                const size_t first_pos = json_text.find(needle);
                if (first_pos == std::string::npos || json_text.find(needle, first_pos + 1u) != std::string::npos) {
                    throw std::runtime_error("FITQ header '\"signature\":\"' must occur exactly once");
                }
                const size_t val_pos = first_pos + needle.size();
                if (val_pos + 65u > json_text.size() || json_text[val_pos + 64u] != '"' ||
                    json_text.compare(val_pos, 64u, signature_) != 0) {
                    throw std::runtime_error("FITQ header signature field layout invalid");
                }
                std::string sig_input = json_text;
                std::memset(sig_input.data() + val_pos, '0', 64u);
                const std::string computed_sig = sha256_hex(sig_input.data(), sig_input.size());
                if (computed_sig != signature_) {
                    throw std::runtime_error("FITQ header signature verification failed");
                }
            }

            {
                fitq_detail::FitqSha256 wh;
                static constexpr char kP1[] = "{\"tensor_sha256\":";
                static constexpr char kP2[] = ",\"tensors\":";
                static constexpr char kP3[] = "}";
                wh.update(kP1, sizeof(kP1) - 1u);
                wh.update(json_text.data() + scan.tensor_sha_start, scan.tensor_sha_end - scan.tensor_sha_start);
                wh.update(kP2, sizeof(kP2) - 1u);
                wh.update(json_text.data() + scan.tensors_start, scan.tensors_end - scan.tensors_start);
                wh.update(kP3, sizeof(kP3) - 1u);
                if (wh.finalize_hex() != weights_sha256_) {
                    throw std::runtime_error("FITQ header weights_sha256 verification failed");
                }
            }

            if (meta_v.contains("source_files")) {
                const auto& sf = meta_v["source_files"];
                if (!sf.is_object()) {
                    throw std::runtime_error("FITQ meta.source_files must be an object");
                }
                for (const auto& kv : sf.obj) {
                    if (!fitq_detail::is_valid_source_filename(kv.first)) {
                        throw std::runtime_error("FITQ invalid filename in meta.source_files: " + kv.first);
                    }
                    const auto& e = kv.second;
                    uint64_t sb = 0;
                    if (!e.is_object() || e.obj.size() != 2u ||
                        !e.contains("bytes") || !e.contains("sha256") ||
                        !fitq_detail::is_exact_u64_value(e["bytes"], sb) ||
                        !e["sha256"].is_string() || !fitq_detail::is_lower_hex64(e["sha256"].as_str())) {
                        throw std::runtime_error("FITQ malformed entry in meta.source_files: " + kv.first);
                    }
                }
            }

            meta_ = meta_v;

            uint64_t cursor = 0ULL;
            for (const auto& kv : tensors_v.obj) {
                const std::string& tname = kv.first;
                const json::Value& entry = kv.second;
                if (!tsha_v.contains(tname) || !tsha_v[tname].is_string() ||
                    !fitq_detail::is_lower_hex64(tsha_v[tname].as_str())) {
                    throw std::runtime_error("FITQ missing or malformed tensor_sha256 for '" + tname + "'");
                }
                if (!entry.is_object() ||
                    !entry.contains("kind") || !entry["kind"].is_string() ||
                    !entry.contains("layer") ||
                    !entry.contains("role") || !entry["role"].is_string() ||
                    !entry.contains("shape") || !entry["shape"].is_array() ||
                    !entry.contains("parts") || !entry["parts"].is_object() || entry["parts"].obj.empty()) {
                    throw std::runtime_error("FITQ malformed common fields for tensor '" + tname + "'");
                }
                int64_t layer_val = -1;
                if (!fitq_detail::is_exact_int64_value(entry["layer"], layer_val)) {
                    throw std::runtime_error("FITQ invalid layer integer for tensor '" + tname + "'");
                }

                FitqTensorMeta m;
                m.name = tname;
                m.kind_str = entry["kind"].as_str();
                m.kind = fitq_kind_by_name(m.kind_str);
                m.layer = layer_val;
                m.role = entry["role"].as_str();

                for (const auto& sv : entry["shape"].arr) {
                    uint64_t d = 0;
                    if (!fitq_detail::is_exact_u64_value(sv, d) ||
                        d > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        throw std::runtime_error("FITQ invalid shape dimension for tensor '" + tname + "'");
                    }
                    m.shape.push_back(static_cast<int64_t>(d));
                }

                fitq_detail::FitqSha256 part_sha;
                for (const auto& pkv : entry["parts"].obj) {
                    const std::string& pname = pkv.first;
                    const json::Value& pspan = pkv.second;
                    if (!pspan.is_array() || pspan.arr.size() != 2u) {
                        throw std::runtime_error("FITQ malformed part '" + pname + "' in tensor '" + tname + "'");
                    }
                    uint64_t off = 0, nbytes = 0;
                    if (!fitq_detail::is_exact_u64_value(pspan.arr[0], off) ||
                        !fitq_detail::is_exact_u64_value(pspan.arr[1], nbytes) ||
                        nbytes == 0ULL) {
                        throw std::runtime_error("FITQ invalid part span for '" + tname + "." + pname + "'");
                    }
                    const uint64_t expected_off = fitq_align_up_64(cursor);
                    if ((off & 63ULL) != 0ULL || off != expected_off) {
                        throw std::runtime_error("FITQ part '" + tname + "." + pname +
                                                 "' misaligned or out of order (offset " + std::to_string(off) +
                                                 ", expected " + std::to_string(expected_off) + ")");
                    }
                    if (off > payload_bytes_ || nbytes > payload_bytes_ - off) {
                        throw std::runtime_error("FITQ part '" + tname + "." + pname + "' out of file bounds");
                    }
                    verify_zero_range(cursor, off - cursor);
                    cursor = off + nbytes;
                    m.parts.emplace(pname, FitqPartSpan{off, nbytes});

                    if (verify_payload_sha256) {
                        if (mapped_ != nullptr) {
                            part_sha.update(static_cast<const uint8_t*>(mapped_) + payload_offset_ + off,
                                            static_cast<size_t>(nbytes));
                        } else {
                            std::vector<uint8_t> chunk(std::min<size_t>(static_cast<size_t>(nbytes), 65536u));
                            uint64_t done = 0;
                            while (done < nbytes) {
                                const size_t take = static_cast<size_t>(std::min<uint64_t>(chunk.size(), nbytes - done));
                                pread_exact(fd_, chunk.data(), take,
                                            static_cast<int64_t>(payload_offset_ + off + done), tname);
                                part_sha.update(chunk.data(), take);
                                done += take;
                            }
                        }
                    }
                }

                if (verify_payload_sha256 && part_sha.finalize_hex() != tsha_v[tname].as_str()) {
                    throw std::runtime_error("FITQ payload tensor_sha256 mismatch for '" + tname + "'");
                }

                if (m.kind == FitqKind::Unknown) {
                    m.is_unknown = true;
                    m.unknown_reason = "unknown kind '" + m.kind_str + "'";
                    skipped_unknown_.emplace_back(tname, m.unknown_reason);
                } else if (m.kind == FitqKind::Packed) {
                    if (!entry.contains("code") || !entry["code"].is_string()) {
                        throw std::runtime_error("FITQ packed record '" + tname + "' missing code");
                    }
                    m.code_str = entry["code"].as_str();
                    const FitqCodeSpec* spec = fitq_code_by_name(m.code_str);
                    if (spec == nullptr) {
                        m.code = FitqCode::Unknown;
                        m.is_unknown = true;
                        m.unknown_reason = "unknown code '" + m.code_str + "'";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else if (!has_only_allowed_keys(entry.obj,
                                                      {"kind", "layer", "role", "shape", "parts", "code", "effort",
                                                       "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in"})) {
                        m.is_unknown = true;
                        m.unknown_reason = "unknown extra key in packed record";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else {
                        m.code = spec->code;
                        if (m.shape.size() != 2u || m.shape[0] <= 0 || m.shape[1] <= 0 ||
                            (m.shape[0] & 15) != 0 || (m.shape[1] & 15) != 0) {
                            throw std::runtime_error("FITQ packed record '" + tname + "' shape must be 2D multiples of 16");
                        }
                        const uint64_t N = static_cast<uint64_t>(m.shape[0]);
                        const uint64_t K = static_cast<uint64_t>(m.shape[1]);
                        validate_code_fields(tname, entry, *spec, m);
                        validate_rot_fields(tname, entry, N, K, m);

                        const uint64_t nt_n = N / 16ULL;
                        const uint64_t nt_k = K / 16ULL;
                        if (nt_n > std::numeric_limits<uint64_t>::max() / nt_k ||
                            (nt_n * nt_k) > std::numeric_limits<uint64_t>::max() / (static_cast<uint64_t>(spec->W) * 4ULL)) {
                            throw std::runtime_error("FITQ packed streams byte count overflow for '" + tname + "'");
                        }
                        const uint64_t exp_streams = nt_n * nt_k * static_cast<uint64_t>(spec->W) * 4ULL;
                        const uint64_t exp_srow = N * 2ULL;
                        const uint64_t exp_osigns = ((N + 31ULL) / 32ULL) * 4ULL;
                        if (m.rot_out > 1u) {
                            if (!has_exact_parts(m.parts, {"out_signs", "s_row", "streams"}) ||
                                m.parts.at("out_signs").nbytes != exp_osigns) {
                                throw std::runtime_error("FITQ packed record '" + tname + "' invalid parts for rot_out > 1");
                            }
                        } else {
                            if (!has_exact_parts(m.parts, {"s_row", "streams"})) {
                                throw std::runtime_error("FITQ packed record '" + tname + "' invalid parts for rot_out == 1");
                            }
                        }
                        if (m.parts.at("streams").nbytes != exp_streams || m.parts.at("s_row").nbytes != exp_srow) {
                            throw std::runtime_error("FITQ packed record '" + tname + "' part size mismatch");
                        }
                    }
                } else if (m.kind == FitqKind::Plain8) {
                    if (!has_only_allowed_keys(entry.obj,
                                               {"kind", "layer", "role", "shape", "parts", "rot_in", "rot_out", "sign_in"})) {
                        m.is_unknown = true;
                        m.unknown_reason = "unknown extra key in plain8 record";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else {
                        if (m.shape.size() != 2u || m.shape[0] <= 0 || m.shape[1] <= 0 ||
                            (m.shape[0] & 15) != 0 || (m.shape[1] & 15) != 0) {
                            throw std::runtime_error("FITQ plain8 record '" + tname + "' shape must be 2D multiples of 16");
                        }
                        const uint64_t N = static_cast<uint64_t>(m.shape[0]);
                        const uint64_t K = static_cast<uint64_t>(m.shape[1]);
                        validate_rot_fields(tname, entry, N, K, m);
                        if (N > std::numeric_limits<uint64_t>::max() / K) {
                            throw std::runtime_error("FITQ plain8 byte count overflow for '" + tname + "'");
                        }
                        const uint64_t exp_u8 = N * K;
                        const uint64_t exp_srow = N * 2ULL;
                        const uint64_t exp_osigns = ((N + 31ULL) / 32ULL) * 4ULL;
                        if (m.rot_out > 1u) {
                            if (!has_exact_parts(m.parts, {"out_signs", "s_row", "u8"}) ||
                                m.parts.at("out_signs").nbytes != exp_osigns) {
                                throw std::runtime_error("FITQ plain8 record '" + tname + "' invalid parts for rot_out > 1");
                            }
                        } else {
                            if (!has_exact_parts(m.parts, {"s_row", "u8"})) {
                                throw std::runtime_error("FITQ plain8 record '" + tname + "' invalid parts for rot_out == 1");
                            }
                        }
                        if (m.parts.at("u8").nbytes != exp_u8 || m.parts.at("s_row").nbytes != exp_srow) {
                            throw std::runtime_error("FITQ plain8 record '" + tname + "' part size mismatch");
                        }
                    }
                } else if (m.kind == FitqKind::Int8Row) {
                    if (!has_only_allowed_keys(entry.obj, {"kind", "layer", "role", "shape", "parts"})) {
                        m.is_unknown = true;
                        m.unknown_reason = "unknown extra key in int8row record";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else {
                        if (m.shape.size() != 2u || m.shape[0] <= 0 || m.shape[1] <= 0) {
                            throw std::runtime_error("FITQ int8row record '" + tname + "' shape must be 2D positive");
                        }
                        const uint64_t R = static_cast<uint64_t>(m.shape[0]);
                        const uint64_t d = static_cast<uint64_t>(m.shape[1]);
                        if (R > std::numeric_limits<uint64_t>::max() / d) {
                            throw std::runtime_error("FITQ int8row byte count overflow for '" + tname + "'");
                        }
                        if (!has_exact_parts(m.parts, {"scale", "u8"}) ||
                            m.parts.at("scale").nbytes != R * 2ULL ||
                            m.parts.at("u8").nbytes != R * d) {
                            throw std::runtime_error("FITQ int8row record '" + tname + "' part size mismatch");
                        }
                    }
                } else if (m.kind == FitqKind::PackedRow) {
                    if (!entry.contains("code") || !entry["code"].is_string()) {
                        throw std::runtime_error("FITQ packedrow record '" + tname + "' missing code");
                    }
                    m.code_str = entry["code"].as_str();
                    const FitqCodeSpec* spec = fitq_code_by_name(m.code_str);
                    if (spec == nullptr) {
                        m.code = FitqCode::Unknown;
                        m.is_unknown = true;
                        m.unknown_reason = "unknown code '" + m.code_str + "'";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else if (!has_only_allowed_keys(entry.obj,
                                                      {"kind", "layer", "role", "shape", "parts", "code", "effort",
                                                       "unit", "centre", "L", "kS", "V"})) {
                        m.is_unknown = true;
                        m.unknown_reason = "unknown extra key in packedrow record";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else {
                        m.code = spec->code;
                        if (m.shape.size() != 2u || m.shape[0] <= 0 || m.shape[1] <= 0 || (m.shape[1] & 31) != 0) {
                            throw std::runtime_error("FITQ packedrow record '" + tname + "' shape must be [R, 32*m]");
                        }
                        const uint64_t R = static_cast<uint64_t>(m.shape[0]);
                        const uint64_t d = static_cast<uint64_t>(m.shape[1]);
                        validate_code_fields(tname, entry, *spec, m);
                        const uint64_t stride = fitq_packedrow_stride_words(*spec, d);
                        if (R > std::numeric_limits<uint64_t>::max() / (stride * 4ULL)) {
                            throw std::runtime_error("FITQ packedrow streams byte count overflow for '" + tname + "'");
                        }
                        if (!has_exact_parts(m.parts, {"scale", "streams"}) ||
                            m.parts.at("scale").nbytes != R * 2ULL ||
                            m.parts.at("streams").nbytes != R * stride * 4ULL) {
                            throw std::runtime_error("FITQ packedrow record '" + tname + "' part size mismatch");
                        }
                    }
                } else if (m.kind == FitqKind::Exact) {
                    if (!entry.contains("dtype") || !entry["dtype"].is_string()) {
                        throw std::runtime_error("FITQ exact record '" + tname + "' missing dtype");
                    }
                    m.dtype_str = entry["dtype"].as_str();
                    m.dtype = fitq_dtype_by_name(m.dtype_str);
                    if (m.dtype == FitqDtype::Unknown) {
                        m.is_unknown = true;
                        m.unknown_reason = "unknown dtype '" + m.dtype_str + "'";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else if (!has_only_allowed_keys(entry.obj, {"kind", "layer", "role", "shape", "parts", "dtype"})) {
                        m.is_unknown = true;
                        m.unknown_reason = "unknown extra key in exact record";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else {
                        uint64_t numel = 1ULL;
                        for (int64_t d : m.shape) {
                            if (d == 0) {
                                numel = 0ULL;
                            } else if (numel > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(d)) {
                                throw std::runtime_error("FITQ exact shape overflow for '" + tname + "'");
                            } else {
                                numel *= static_cast<uint64_t>(d);
                            }
                        }
                        const uint64_t item_sz = static_cast<uint64_t>(fitq_dtype_itemsize(m.dtype));
                        if (numel > std::numeric_limits<uint64_t>::max() / item_sz ||
                            !has_exact_parts(m.parts, {"data"}) ||
                            m.parts.at("data").nbytes != numel * item_sz) {
                            throw std::runtime_error("FITQ exact record '" + tname + "' part size mismatch");
                        }
                    }
                } else if (m.kind == FitqKind::Signs) {
                    if (!has_only_allowed_keys(entry.obj, {"kind", "layer", "role", "shape", "parts", "n", "block"})) {
                        m.is_unknown = true;
                        m.unknown_reason = "unknown extra key in signs record";
                        skipped_unknown_.emplace_back(tname, m.unknown_reason);
                    } else {
                        uint64_t n_val = 0, b_val = 0;
                        if (m.shape.size() != 1u || m.shape[0] <= 0 ||
                            !entry.contains("n") || !entry.contains("block") ||
                            !fitq_detail::is_exact_u64_value(entry["n"], n_val) ||
                            !fitq_detail::is_exact_u64_value(entry["block"], b_val) ||
                            n_val != static_cast<uint64_t>(m.shape[0]) ||
                            !fitq_is_power_of_two(b_val) || (n_val % b_val) != 0ULL ||
                            b_val > std::numeric_limits<uint32_t>::max()) {
                            throw std::runtime_error("FITQ signs record '" + tname + "' invalid n/block/shape");
                        }
                        m.signs_n = n_val;
                        m.signs_block = static_cast<uint32_t>(b_val);
                        const uint64_t exp_bits = ((n_val + 31ULL) / 32ULL) * 4ULL;
                        if (!has_exact_parts(m.parts, {"bits"}) || m.parts.at("bits").nbytes != exp_bits) {
                            throw std::runtime_error("FITQ signs record '" + tname + "' bits size mismatch");
                        }
                    }
                }

                tensors_.emplace(tname, std::move(m));
            }

            if (cursor != payload_bytes_) {
                throw std::runtime_error("FITQ container has trailing bytes after last part");
            }

            for (const auto& kv : tensors_) {
                const auto& m = kv.second;
                if (m.is_unknown) continue;
                if ((m.kind == FitqKind::Packed || m.kind == FitqKind::Plain8) && m.has_sign_in) {
                    auto sit = tensors_.find(m.sign_in);
                    if (sit == tensors_.end() || sit->second.is_unknown || sit->second.kind != FitqKind::Signs) {
                        throw std::runtime_error("FITQ record '" + m.name + "' sign_in '" + m.sign_in +
                                                 "' does not reference a valid signs record");
                    }
                    const uint64_t K = static_cast<uint64_t>(m.shape[1]);
                    if (sit->second.signs_n != K || sit->second.signs_block != m.rot_in) {
                        throw std::runtime_error("FITQ record '" + m.name + "' sign_in dimensions/block mismatch");
                    }
                }
                if (verify_payload_sha256) {
                    validate_part_values(m);
                }
            }
        } catch (...) {
            close();
            throw;
        }
    }

    bool is_open() const noexcept { return fd_ >= 0; }
    const std::string& path() const noexcept { return path_; }
    size_t file_size() const noexcept { return file_size_; }
    uint64_t payload_offset() const noexcept { return payload_offset_; }
    uint64_t payload_bytes() const noexcept { return payload_bytes_; }
    const FitqModelNames& names() const noexcept { return names_; }
    const std::string& weights_sha256() const noexcept { return weights_sha256_; }
    const std::string& signature() const noexcept { return signature_; }
    const json::Value& meta() const noexcept { return meta_; }
    const std::map<std::string, FitqTensorMeta>& tensors() const noexcept { return tensors_; }
    const std::vector<std::pair<std::string, std::string>>& skipped_unknown_tensors() const noexcept {
        return skipped_unknown_;
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

    const FitqTensorMeta& info(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("FITQ missing tensor: " + name);
        return it->second;
    }

    const FitqTensorMeta& require_known(const std::string& name) const {
        const auto& m = info(name);
        if (m.is_unknown) {
            throw std::runtime_error("FITQ refusing unknown tensor '" + name + "': " + m.unknown_reason);
        }
        return m;
    }

    const uint8_t* part_ptr(const std::string& tensor_name, const std::string& part_name) const {
        const auto& m = info(tensor_name);
        auto pit = m.parts.find(part_name);
        if (pit == m.parts.end()) {
            throw std::runtime_error("FITQ missing part '" + part_name + "' in tensor '" + tensor_name + "'");
        }
        if (mapped_ == nullptr) return nullptr;
        return static_cast<const uint8_t*>(mapped_) + payload_offset_ + pit->second.offset;
    }

    std::pair<const uint8_t*, size_t> part_span(const std::string& tensor_name, const std::string& part_name) const {
        const auto& m = info(tensor_name);
        auto pit = m.parts.find(part_name);
        if (pit == m.parts.end()) {
            throw std::runtime_error("FITQ missing part '" + part_name + "' in tensor '" + tensor_name + "'");
        }
        const uint8_t* ptr = (mapped_ != nullptr)
                                 ? (static_cast<const uint8_t*>(mapped_) + payload_offset_ + pit->second.offset)
                                 : nullptr;
        return {ptr, static_cast<size_t>(pit->second.nbytes)};
    }

    void read_part(const std::string& tensor_name,
                   const std::string& part_name,
                   void* dst,
                   size_t nbytes,
                   size_t byte_offset = 0u) const {
        const auto& m = info(tensor_name);
        auto pit = m.parts.find(part_name);
        if (pit == m.parts.end()) {
            throw std::runtime_error("FITQ missing part '" + part_name + "' in tensor '" + tensor_name + "'");
        }
        if (byte_offset > pit->second.nbytes || nbytes > pit->second.nbytes - byte_offset) {
            throw std::runtime_error("FITQ read_part out of bounds for '" + tensor_name + "." + part_name + "'");
        }
        read_file_range(payload_offset_ + pit->second.offset + static_cast<uint64_t>(byte_offset),
                        dst, nbytes, tensor_name + "." + part_name);
    }

    std::vector<float> dequant_matrix_f32(const std::string& name) const {
        const auto& m = require_known(name);
        size_t numel = 1u;
        for (int64_t d : m.shape) numel *= static_cast<size_t>(d);
        std::vector<float> out(numel);
        const ResolvedBuffers buf = resolve_tensor_buffers(m, true);
        fitq_dequant_matrix_f32(m, buf.primary, buf.scales, buf.sin_bits, buf.sout_bits, out.data());
        return out;
    }

    void linear_f32(const std::string& name, const float* x, float* y) const {
        const auto& m = require_known(name);
        const ResolvedBuffers buf = resolve_tensor_buffers(m, false);
        fitq_linear_f32(m, buf.primary, buf.scales, buf.sin_bits, buf.sout_bits, x, y);
    }
};

}
