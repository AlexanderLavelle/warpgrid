#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace ink {
namespace ws {

constexpr const char* kWsGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
constexpr uint8_t kOpContinuation = 0x0u;
constexpr uint8_t kOpText = 0x1u;
constexpr uint8_t kOpBinary = 0x2u;
constexpr uint8_t kOpClose = 0x8u;
constexpr uint8_t kOpPing = 0x9u;
constexpr uint8_t kOpPong = 0xAu;
constexpr size_t kMaxHttpHeaderBytes = 8192u;
constexpr uint64_t kMaxFramePayloadBytes = 256ULL * 1024ULL * 1024ULL;

namespace detail {

inline uint32_t rotl32(uint32_t x, unsigned int n) {
    return (x << n) | (x >> (32u - n));
}

inline std::array<uint8_t, 20> sha1(const uint8_t* data, size_t len) {
    uint32_t h0 = 0x67452301u;
    uint32_t h1 = 0xEFCDAB89u;
    uint32_t h2 = 0x98BADCFEu;
    uint32_t h3 = 0x10325476u;
    uint32_t h4 = 0xC3D2E1F0u;

    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    const size_t rem = len % 64u;
    const size_t pad_len = (rem < 56u) ? (56u - rem) : (120u - rem);
    const size_t total_len = len + pad_len + 8u;

    std::vector<uint8_t> msg(total_len, 0u);
    if (len > 0u && data) {
        std::memcpy(msg.data(), data, len);
    }
    msg[len] = 0x80u;
    for (int i = 0; i < 8; ++i) {
        msg[total_len - 8u + static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }

    uint32_t w[80];
    for (size_t offset = 0; offset < total_len; offset += 64u) {
        for (int i = 0; i < 16; ++i) {
            const size_t idx = offset + static_cast<size_t>(i) * 4u;
            w[i] = (static_cast<uint32_t>(msg[idx]) << 24) |
                   (static_cast<uint32_t>(msg[idx + 1u]) << 16) |
                   (static_cast<uint32_t>(msg[idx + 2u]) << 8) |
                   static_cast<uint32_t>(msg[idx + 3u]);
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1u);
        }

        uint32_t a = h0;
        uint32_t b = h1;
        uint32_t c = h2;
        uint32_t d = h3;
        uint32_t e = h4;

        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0u;
            uint32_t k = 0u;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const uint32_t temp = rotl32(a, 5u) + f + e + k + w[i];
            e = d;
            d = c;
            c = rotl32(b, 30u);
            b = a;
            a = temp;
        }

        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
    }

    std::array<uint8_t, 20> digest{};
    const uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        digest[static_cast<size_t>(i) * 4u + 0u] = static_cast<uint8_t>((hs[i] >> 24) & 0xFFu);
        digest[static_cast<size_t>(i) * 4u + 1u] = static_cast<uint8_t>((hs[i] >> 16) & 0xFFu);
        digest[static_cast<size_t>(i) * 4u + 2u] = static_cast<uint8_t>((hs[i] >> 8) & 0xFFu);
        digest[static_cast<size_t>(i) * 4u + 3u] = static_cast<uint8_t>(hs[i] & 0xFFu);
    }
    return digest;
}

inline std::array<uint8_t, 20> sha1(std::string_view s) {
    return sha1(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    size_t i = 0u;
    while (i + 3u <= len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1u]) << 8) |
                           static_cast<uint32_t>(data[i + 2u]);
        out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
        out.push_back(kAlphabet[v & 0x3Fu]);
        i += 3u;
    }
    const size_t rem = len - i;
    if (rem == 1u) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2u) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1u]) << 8);
        out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

inline uint32_t next_random_u32() {
    static std::atomic<uint64_t> counter{1ull};
    uint64_t mix = counter.fetch_add(1ull, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull;
    mix ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    try {
        std::random_device rd;
        mix ^= (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
    }
    mix ^= mix >> 30;
    mix *= 0xBF58476D1CE4E5B9ull;
    mix ^= mix >> 27;
    mix *= 0x94D049BB133111EBull;
    mix ^= mix >> 31;
    return static_cast<uint32_t>(mix & 0xFFFFFFFFu);
}

inline std::string generate_sec_websocket_key() {
    uint8_t raw[16];
    for (int i = 0; i < 4; ++i) {
        const uint32_t r = next_random_u32();
        raw[i * 4 + 0] = static_cast<uint8_t>((r >> 24) & 0xFFu);
        raw[i * 4 + 1] = static_cast<uint8_t>((r >> 16) & 0xFFu);
        raw[i * 4 + 2] = static_cast<uint8_t>((r >> 8) & 0xFFu);
        raw[i * 4 + 3] = static_cast<uint8_t>(r & 0xFFu);
    }
    return base64_encode(raw, sizeof(raw));
}

inline std::string_view trim_ows(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1u);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1u);
    return s;
}

inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

inline bool ascii_iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

inline bool header_token_contains(std::string_view value, std::string_view token) {
    size_t pos = 0u;
    while (pos <= value.size()) {
        const size_t comma = value.find(',', pos);
        const std::string_view part = (comma == std::string_view::npos)
            ? value.substr(pos)
            : value.substr(pos, comma - pos);
        if (ascii_iequals(trim_ows(part), token)) return true;
        if (comma == std::string_view::npos) break;
        pos = comma + 1u;
    }
    return false;
}

inline void apply_mask(uint8_t* data, size_t len, const uint8_t mask[4], size_t offset = 0u) {
    for (size_t i = 0; i < len; ++i) {
        data[i] ^= mask[(offset + i) & 3u];
    }
}

}

inline std::string compute_accept_key(std::string_view sec_websocket_key) {
    const std::string_view trimmed = detail::trim_ows(sec_websocket_key);
    std::string combined;
    combined.reserve(trimmed.size() + 36u);
    combined.append(trimmed.data(), trimmed.size());
    combined.append(kWsGuid);
    const auto digest = detail::sha1(combined);
    return detail::base64_encode(digest.data(), digest.size());
}

inline std::string build_client_upgrade_request(
    const std::string& host,
    int port,
    const std::string& path,
    const std::string& sec_key) {
    const std::string req_path = (!path.empty() && path[0] == '/') ? path : ("/" + path);
    std::string host_hdr = host;
    if (host_hdr.find(':') != std::string::npos && host_hdr.front() != '[') {
        host_hdr = "[" + host_hdr + "]";
    }
    if (port > 0) {
        host_hdr += ":" + std::to_string(port);
    }
    std::string req;
    req.reserve(256u);
    req += "GET " + req_path + " HTTP/1.1\r\n";
    req += "Host: " + host_hdr + "\r\n";
    req += "Upgrade: websocket\r\n";
    req += "Connection: Upgrade\r\n";
    req += "Sec-WebSocket-Key: " + sec_key + "\r\n";
    req += "Sec-WebSocket-Version: 13\r\n\r\n";
    return req;
}

inline bool parse_client_upgrade_request(std::string_view raw_http, std::string& out_sec_key) {
    out_sec_key.clear();
    const size_t first_crlf = raw_http.find("\r\n");
    if (first_crlf == std::string_view::npos) return false;
    const std::string_view req_line = raw_http.substr(0u, first_crlf);
    if (req_line.size() < 14u || req_line.substr(0u, 4u) != "GET ") return false;
    const size_t sp2 = req_line.find(' ', 4u);
    if (sp2 == std::string_view::npos || sp2 <= 4u) return false;
    const std::string_view http_ver = req_line.substr(sp2 + 1u);
    if (http_ver != "HTTP/1.1") return false;

    bool has_upgrade = false;
    bool has_connection = false;
    bool has_version = false;
    std::string key;

    size_t pos = first_crlf + 2u;
    while (pos < raw_http.size()) {
        const size_t next = raw_http.find("\r\n", pos);
        if (next == std::string_view::npos) break;
        const std::string_view line = raw_http.substr(pos, next - pos);
        pos = next + 2u;
        if (line.empty()) break;
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const std::string_view name = detail::trim_ows(line.substr(0u, colon));
        const std::string_view val = detail::trim_ows(line.substr(colon + 1u));
        if (detail::ascii_iequals(name, "Upgrade")) {
            if (detail::header_token_contains(val, "websocket")) has_upgrade = true;
        } else if (detail::ascii_iequals(name, "Connection")) {
            if (detail::header_token_contains(val, "upgrade")) has_connection = true;
        } else if (detail::ascii_iequals(name, "Sec-WebSocket-Version")) {
            if (val == "13") has_version = true;
        } else if (detail::ascii_iequals(name, "Sec-WebSocket-Key")) {
            if (!val.empty() && val.find('\r') == std::string_view::npos && val.find('\n') == std::string_view::npos) {
                key.assign(val.data(), val.size());
            }
        }
    }

    if (!has_upgrade || !has_connection || !has_version || key.empty()) return false;
    out_sec_key = std::move(key);
    return true;
}

inline std::string build_server_upgrade_response(std::string_view sec_websocket_key) {
    const std::string accept = compute_accept_key(sec_websocket_key);
    std::string resp;
    resp.reserve(160u);
    resp += "HTTP/1.1 101 Switching Protocols\r\n";
    resp += "Upgrade: websocket\r\n";
    resp += "Connection: Upgrade\r\n";
    resp += "Sec-WebSocket-Accept: " + accept + "\r\n\r\n";
    return resp;
}

inline bool validate_server_upgrade_response(std::string_view raw_http, std::string_view expected_sec_key) {
    const size_t first_crlf = raw_http.find("\r\n");
    if (first_crlf == std::string_view::npos) return false;
    const std::string_view status_line = raw_http.substr(0u, first_crlf);
    if (status_line.size() < 12u || status_line.substr(0u, 12u) != "HTTP/1.1 101") return false;
    if (status_line.size() > 12u && status_line[12u] != ' ') return false;

    const std::string expected_accept = compute_accept_key(expected_sec_key);
    bool has_upgrade = false;
    bool has_connection = false;
    bool has_accept = false;

    size_t pos = first_crlf + 2u;
    while (pos < raw_http.size()) {
        const size_t next = raw_http.find("\r\n", pos);
        if (next == std::string_view::npos) break;
        const std::string_view line = raw_http.substr(pos, next - pos);
        pos = next + 2u;
        if (line.empty()) break;
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) continue;
        const std::string_view name = detail::trim_ows(line.substr(0u, colon));
        const std::string_view val = detail::trim_ows(line.substr(colon + 1u));
        if (detail::ascii_iequals(name, "Upgrade")) {
            if (detail::header_token_contains(val, "websocket")) has_upgrade = true;
        } else if (detail::ascii_iequals(name, "Connection")) {
            if (detail::header_token_contains(val, "upgrade")) has_connection = true;
        } else if (detail::ascii_iequals(name, "Sec-WebSocket-Accept")) {
            if (val == expected_accept) has_accept = true;
        }
    }

    return has_upgrade && has_connection && has_accept;
}

inline void encode_frame(
    uint8_t opcode,
    const uint8_t* payload,
    size_t len,
    bool mask,
    uint32_t mask_key,
    std::vector<uint8_t>& out,
    bool fin = true) {
    const size_t hdr_cap = 2u + (len >= 65536u ? 8u : (len >= 126u ? 2u : 0u)) + (mask ? 4u : 0u);
    out.reserve(out.size() + hdr_cap + len);

    const uint8_t b0 = static_cast<uint8_t>((fin ? 0x80u : 0x00u) | (opcode & 0x0Fu));
    out.push_back(b0);

    const uint8_t mask_bit = mask ? 0x80u : 0x00u;
    if (len < 126u) {
        out.push_back(static_cast<uint8_t>(mask_bit | static_cast<uint8_t>(len)));
    } else if (len <= 0xFFFFu) {
        out.push_back(static_cast<uint8_t>(mask_bit | 126u));
        out.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        out.push_back(static_cast<uint8_t>(len & 0xFFu));
    } else {
        out.push_back(static_cast<uint8_t>(mask_bit | 127u));
        const uint64_t len64 = static_cast<uint64_t>(len);
        for (int i = 7; i >= 0; --i) {
            out.push_back(static_cast<uint8_t>((len64 >> (i * 8)) & 0xFFu));
        }
    }

    uint8_t mbytes[4] = {
        static_cast<uint8_t>((mask_key >> 24) & 0xFFu),
        static_cast<uint8_t>((mask_key >> 16) & 0xFFu),
        static_cast<uint8_t>((mask_key >> 8) & 0xFFu),
        static_cast<uint8_t>(mask_key & 0xFFu)
    };
    if (mask) {
        out.insert(out.end(), mbytes, mbytes + 4);
    }

    if (len > 0u && payload) {
        const size_t base = out.size();
        out.insert(out.end(), payload, payload + len);
        if (mask) {
            detail::apply_mask(out.data() + base, len, mbytes, 0u);
        }
    }
}

struct DecodedFrame {
    bool fin = true;
    uint8_t opcode = 0u;
    bool masked = false;
    std::vector<uint8_t> payload;
};

enum class DecodeStatus {
    Ok,
    Incomplete,
    Error
};

inline DecodeStatus try_decode_frame(
    const uint8_t* data,
    size_t len,
    bool expect_masked,
    DecodedFrame& out,
    size_t& bytes_consumed) {
    bytes_consumed = 0u;
    if (len < 2u) return DecodeStatus::Incomplete;

    const uint8_t b0 = data[0];
    const uint8_t b1 = data[1];
    if ((b0 & 0x70u) != 0u) return DecodeStatus::Error;

    const bool fin = (b0 & 0x80u) != 0u;
    const uint8_t opcode = static_cast<uint8_t>(b0 & 0x0Fu);
    const bool masked = (b1 & 0x80u) != 0u;
    if (masked != expect_masked) return DecodeStatus::Error;

    const bool is_control = (opcode & 0x08u) != 0u;
    uint64_t payload_len = static_cast<uint64_t>(b1 & 0x7Fu);
    size_t pos = 2u;

    if (payload_len == 126u) {
        if (len < pos + 2u) return DecodeStatus::Incomplete;
        payload_len = (static_cast<uint64_t>(data[pos]) << 8) | static_cast<uint64_t>(data[pos + 1u]);
        pos += 2u;
    } else if (payload_len == 127u) {
        if (len < pos + 8u) return DecodeStatus::Incomplete;
        if ((data[pos] & 0x80u) != 0u) return DecodeStatus::Error;
        payload_len = 0u;
        for (int i = 0; i < 8; ++i) {
            payload_len = (payload_len << 8) | static_cast<uint64_t>(data[pos + static_cast<size_t>(i)]);
        }
        pos += 8u;
    }

    if (is_control && (!fin || payload_len > 125u)) return DecodeStatus::Error;
    if (payload_len > kMaxFramePayloadBytes) return DecodeStatus::Error;

    uint8_t mask[4] = {0u, 0u, 0u, 0u};
    if (masked) {
        if (len < pos + 4u) return DecodeStatus::Incomplete;
        std::memcpy(mask, data + pos, 4u);
        pos += 4u;
    }

    if (static_cast<uint64_t>(len - pos) < payload_len) return DecodeStatus::Incomplete;

    out.fin = fin;
    out.opcode = opcode;
    out.masked = masked;
    out.payload.resize(static_cast<size_t>(payload_len));
    if (payload_len > 0u) {
        std::memcpy(out.payload.data(), data + pos, static_cast<size_t>(payload_len));
        if (masked) {
            detail::apply_mask(out.payload.data(), out.payload.size(), mask, 0u);
        }
    }
    bytes_consumed = pos + static_cast<size_t>(payload_len);
    return DecodeStatus::Ok;
}

struct WsConnState {
    bool is_client = false;
    std::vector<uint8_t> rx_buf;
    size_t rx_offset = 0u;
    bool in_fragmented_binary = false;
    std::mutex tx_mu;

    size_t buffered_bytes() const {
        return (rx_buf.size() > rx_offset) ? (rx_buf.size() - rx_offset) : 0u;
    }

    const uint8_t* buffered_data() const {
        return (buffered_bytes() > 0u) ? (rx_buf.data() + rx_offset) : nullptr;
    }

    void compact_if_empty() {
        if (rx_offset >= rx_buf.size()) {
            rx_buf.clear();
            rx_offset = 0u;
        }
    }

    void reset() {
        rx_buf.clear();
        rx_offset = 0u;
        in_fragmented_binary = false;
    }
};

enum class PumpResult {
    DataAvailable,
    ControlOnly,
    Closed
};

template <typename RecvFn>
inline bool read_http_headers(RecvFn&& recv_fn, std::string& out_headers) {
    out_headers.clear();
    out_headers.reserve(256u);
    char ch = 0;
    while (out_headers.size() < kMaxHttpHeaderBytes) {
        if (!recv_fn(&ch, 1u)) return false;
        out_headers.push_back(ch);
        const size_t n = out_headers.size();
        if (n >= 4u &&
            out_headers[n - 4u] == '\r' &&
            out_headers[n - 3u] == '\n' &&
            out_headers[n - 2u] == '\r' &&
            out_headers[n - 1u] == '\n') {
            return true;
        }
    }
    return false;
}

template <typename SendFn, typename RecvFn>
inline bool client_handshake(
    SendFn&& send_fn,
    RecvFn&& recv_fn,
    const std::string& host,
    int port,
    const std::string& path = "/warplink") {
    const std::string key = detail::generate_sec_websocket_key();
    const std::string req = build_client_upgrade_request(host, port, path, key);
    if (!send_fn(req.data(), req.size())) return false;
    std::string resp;
    if (!read_http_headers(recv_fn, resp)) return false;
    return validate_server_upgrade_response(resp, key);
}

template <typename SendFn, typename RecvFn>
inline bool server_handshake(SendFn&& send_fn, RecvFn&& recv_fn) {
    std::string req;
    if (!read_http_headers(recv_fn, req)) return false;
    std::string key;
    if (!parse_client_upgrade_request(req, key)) return false;
    const std::string resp = build_server_upgrade_response(key);
    return send_fn(resp.data(), resp.size());
}

template <typename SendFn>
inline bool send_frame_stream_unlocked(
    SendFn&& send_fn,
    uint8_t opcode,
    const void* data,
    size_t len,
    bool is_client,
    bool fin = true) {
    uint8_t hdr[14];
    size_t hdr_len = 0u;
    hdr[hdr_len++] = static_cast<uint8_t>((fin ? 0x80u : 0x00u) | (opcode & 0x0Fu));
    const uint8_t mask_bit = is_client ? 0x80u : 0x00u;
    if (len < 126u) {
        hdr[hdr_len++] = static_cast<uint8_t>(mask_bit | static_cast<uint8_t>(len));
    } else if (len <= 0xFFFFu) {
        hdr[hdr_len++] = static_cast<uint8_t>(mask_bit | 126u);
        hdr[hdr_len++] = static_cast<uint8_t>((len >> 8) & 0xFFu);
        hdr[hdr_len++] = static_cast<uint8_t>(len & 0xFFu);
    } else {
        hdr[hdr_len++] = static_cast<uint8_t>(mask_bit | 127u);
        const uint64_t len64 = static_cast<uint64_t>(len);
        for (int i = 7; i >= 0; --i) {
            hdr[hdr_len++] = static_cast<uint8_t>((len64 >> (i * 8)) & 0xFFu);
        }
    }

    uint8_t mask[4] = {0u, 0u, 0u, 0u};
    if (is_client) {
        const uint32_t mk = detail::next_random_u32();
        mask[0] = static_cast<uint8_t>((mk >> 24) & 0xFFu);
        mask[1] = static_cast<uint8_t>((mk >> 16) & 0xFFu);
        mask[2] = static_cast<uint8_t>((mk >> 8) & 0xFFu);
        mask[3] = static_cast<uint8_t>(mk & 0xFFu);
        std::memcpy(hdr + hdr_len, mask, 4u);
        hdr_len += 4u;
    }

    if (!send_fn(hdr, hdr_len)) return false;
    if (len == 0u) return true;
    if (!data) return false;

    if (!is_client) {
        return send_fn(data, len);
    }

    const auto* src = static_cast<const uint8_t*>(data);
    uint8_t chunk[16384];
    size_t sent = 0u;
    while (sent < len) {
        const size_t n = std::min<size_t>(sizeof(chunk), len - sent);
        for (size_t i = 0; i < n; ++i) {
            chunk[i] = src[sent + i] ^ mask[(sent + i) & 3u];
        }
        if (!send_fn(chunk, n)) return false;
        sent += n;
    }
    return true;
}

template <typename SendFn>
inline bool send_frame_stream(
    SendFn&& send_fn,
    uint8_t opcode,
    const void* data,
    size_t len,
    WsConnState& state,
    bool fin = true) {
    std::lock_guard<std::mutex> lk(state.tx_mu);
    return send_frame_stream_unlocked(send_fn, opcode, data, len, state.is_client, fin);
}

template <typename SendFn>
inline bool send_binary_frame(
    SendFn&& send_fn,
    const void* data,
    size_t len,
    WsConnState& state,
    size_t max_frame_bytes = static_cast<size_t>(kMaxFramePayloadBytes)) {
    const size_t limit = std::max<size_t>(1u, std::min<size_t>(max_frame_bytes, static_cast<size_t>(kMaxFramePayloadBytes)));
    std::lock_guard<std::mutex> lk(state.tx_mu);
    if (len <= limit) {
        return send_frame_stream_unlocked(send_fn, kOpBinary, data, len, state.is_client, true);
    }
    const auto* src = static_cast<const uint8_t*>(data);
    if (!src) return false;
    size_t offset = 0u;
    bool first = true;
    while (offset < len) {
        const size_t chunk = std::min(limit, len - offset);
        const bool fin = (offset + chunk == len);
        const uint8_t op = first ? kOpBinary : kOpContinuation;
        if (!send_frame_stream_unlocked(send_fn, op, src + offset, chunk, state.is_client, fin)) {
            return false;
        }
        offset += chunk;
        first = false;
    }
    return true;
}

template <typename SendFn, typename RecvFn>
inline PumpResult pump_one_frame(
    SendFn&& send_fn,
    RecvFn&& recv_fn,
    WsConnState& state) {
    const bool expect_masked = !state.is_client;
    uint8_t hdr2[2];
    if (!recv_fn(hdr2, 2u)) return PumpResult::Closed;
    if ((hdr2[0] & 0x70u) != 0u) return PumpResult::Closed;

    const bool fin = (hdr2[0] & 0x80u) != 0u;
    const uint8_t opcode = static_cast<uint8_t>(hdr2[0] & 0x0Fu);
    const bool masked = (hdr2[1] & 0x80u) != 0u;
    if (masked != expect_masked) return PumpResult::Closed;

    uint64_t payload_len = static_cast<uint64_t>(hdr2[1] & 0x7Fu);
    if (payload_len == 126u) {
        uint8_t ext[2];
        if (!recv_fn(ext, 2u)) return PumpResult::Closed;
        payload_len = (static_cast<uint64_t>(ext[0]) << 8) | static_cast<uint64_t>(ext[1]);
    } else if (payload_len == 127u) {
        uint8_t ext[8];
        if (!recv_fn(ext, 8u)) return PumpResult::Closed;
        if ((ext[0] & 0x80u) != 0u) return PumpResult::Closed;
        payload_len = 0u;
        for (int i = 0; i < 8; ++i) {
            payload_len = (payload_len << 8) | static_cast<uint64_t>(ext[i]);
        }
    }

    const bool is_control = (opcode & 0x08u) != 0u;
    if (is_control && (!fin || payload_len > 125u)) return PumpResult::Closed;
    if (payload_len > kMaxFramePayloadBytes) return PumpResult::Closed;

    uint8_t mask[4] = {0u, 0u, 0u, 0u};
    if (masked) {
        if (!recv_fn(mask, 4u)) return PumpResult::Closed;
    }

    if (opcode == kOpPing) {
        uint8_t ctrl[125];
        const size_t clen = static_cast<size_t>(payload_len);
        if (clen > 0u) {
            if (!recv_fn(ctrl, clen)) return PumpResult::Closed;
            if (masked) detail::apply_mask(ctrl, clen, mask, 0u);
        }
        if (!send_frame_stream(send_fn, kOpPong, ctrl, clen, state, true)) {
            return PumpResult::Closed;
        }
        return PumpResult::ControlOnly;
    }
    if (opcode == kOpPong) {
        uint8_t ctrl[125];
        const size_t clen = static_cast<size_t>(payload_len);
        if (clen > 0u && !recv_fn(ctrl, clen)) return PumpResult::Closed;
        return PumpResult::ControlOnly;
    }
    if (opcode == kOpClose) {
        uint8_t ctrl[125];
        const size_t clen = static_cast<size_t>(payload_len);
        if (clen > 0u) {
            if (!recv_fn(ctrl, clen)) return PumpResult::Closed;
            if (masked) detail::apply_mask(ctrl, clen, mask, 0u);
        }
        (void)send_frame_stream(send_fn, kOpClose, ctrl, clen, state, true);
        return PumpResult::Closed;
    }

    if (opcode == kOpBinary) {
        if (state.in_fragmented_binary) return PumpResult::Closed;
        state.in_fragmented_binary = !fin;
    } else if (opcode == kOpContinuation) {
        if (!state.in_fragmented_binary) return PumpResult::Closed;
        if (fin) state.in_fragmented_binary = false;
    } else {
        return PumpResult::Closed;
    }

    const size_t plen = static_cast<size_t>(payload_len);
    if (plen == 0u) return PumpResult::ControlOnly;

    state.compact_if_empty();
    const size_t base = state.rx_buf.size();
    state.rx_buf.resize(base + plen);
    if (!recv_fn(state.rx_buf.data() + base, plen)) {
        state.rx_buf.resize(base);
        return PumpResult::Closed;
    }
    if (masked) detail::apply_mask(state.rx_buf.data() + base, plen, mask, 0u);
    return PumpResult::DataAvailable;
}

template <typename SendFn, typename RecvFn>
inline bool recv_binary_bytes(
    SendFn&& send_fn,
    RecvFn&& recv_fn,
    void* out,
    size_t n,
    WsConnState& state) {
    auto* dst = static_cast<uint8_t*>(out);
    size_t got = 0u;

    if (state.buffered_bytes() > 0u) {
        const size_t take = std::min(n, state.buffered_bytes());
        std::memcpy(dst, state.rx_buf.data() + state.rx_offset, take);
        state.rx_offset += take;
        state.compact_if_empty();
        got += take;
    }

    const bool expect_masked = !state.is_client;
    while (got < n) {
        uint8_t hdr2[2];
        if (!recv_fn(hdr2, 2u)) return false;
        if ((hdr2[0] & 0x70u) != 0u) return false;

        const bool fin = (hdr2[0] & 0x80u) != 0u;
        const uint8_t opcode = static_cast<uint8_t>(hdr2[0] & 0x0Fu);
        const bool masked = (hdr2[1] & 0x80u) != 0u;
        if (masked != expect_masked) return false;

        uint64_t payload_len = static_cast<uint64_t>(hdr2[1] & 0x7Fu);
        if (payload_len == 126u) {
            uint8_t ext[2];
            if (!recv_fn(ext, 2u)) return false;
            payload_len = (static_cast<uint64_t>(ext[0]) << 8) | static_cast<uint64_t>(ext[1]);
        } else if (payload_len == 127u) {
            uint8_t ext[8];
            if (!recv_fn(ext, 8u)) return false;
            if ((ext[0] & 0x80u) != 0u) return false;
            payload_len = 0u;
            for (int i = 0; i < 8; ++i) {
                payload_len = (payload_len << 8) | static_cast<uint64_t>(ext[i]);
            }
        }

        const bool is_control = (opcode & 0x08u) != 0u;
        if (is_control && (!fin || payload_len > 125u)) return false;
        if (payload_len > kMaxFramePayloadBytes) return false;

        uint8_t mask[4] = {0u, 0u, 0u, 0u};
        if (masked) {
            if (!recv_fn(mask, 4u)) return false;
        }

        if (opcode == kOpPing) {
            uint8_t ctrl[125];
            const size_t clen = static_cast<size_t>(payload_len);
            if (clen > 0u) {
                if (!recv_fn(ctrl, clen)) return false;
                if (masked) detail::apply_mask(ctrl, clen, mask, 0u);
            }
            if (!send_frame_stream(send_fn, kOpPong, ctrl, clen, state, true)) {
                return false;
            }
            continue;
        }
        if (opcode == kOpPong) {
            uint8_t ctrl[125];
            const size_t clen = static_cast<size_t>(payload_len);
            if (clen > 0u && !recv_fn(ctrl, clen)) return false;
            continue;
        }
        if (opcode == kOpClose) {
            uint8_t ctrl[125];
            const size_t clen = static_cast<size_t>(payload_len);
            if (clen > 0u) {
                if (!recv_fn(ctrl, clen)) return false;
                if (masked) detail::apply_mask(ctrl, clen, mask, 0u);
            }
            (void)send_frame_stream(send_fn, kOpClose, ctrl, clen, state, true);
            return false;
        }

        if (opcode == kOpBinary) {
            if (state.in_fragmented_binary) return false;
            state.in_fragmented_binary = !fin;
        } else if (opcode == kOpContinuation) {
            if (!state.in_fragmented_binary) return false;
            if (fin) state.in_fragmented_binary = false;
        } else {
            return false;
        }

        const size_t plen = static_cast<size_t>(payload_len);
        if (plen == 0u) continue;

        const size_t need = n - got;
        const size_t direct = std::min(need, plen);
        if (!recv_fn(dst + got, direct)) return false;
        if (masked) detail::apply_mask(dst + got, direct, mask, 0u);
        got += direct;

        const size_t leftover = plen - direct;
        if (leftover > 0u) {
            state.rx_buf.resize(leftover);
            state.rx_offset = 0u;
            if (!recv_fn(state.rx_buf.data(), leftover)) {
                state.rx_buf.clear();
                return false;
            }
            if (masked) detail::apply_mask(state.rx_buf.data(), leftover, mask, direct);
        }
    }
    return true;
}

}
}
