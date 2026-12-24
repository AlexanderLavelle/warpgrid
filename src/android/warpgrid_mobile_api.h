#pragma once
// WarpGrid Mobile C Embedding API (Android / Embedded ARM64 / Desktop Host-Testable).
//
// Zero external SDK dependencies: wraps WarpGrid's pure C++20 GenericTransformerModel,
// GGUF loader, Tokenizer, Sampler, hybrid big.LITTLE thread pool, and optional Vulkan
// compute backend behind a stable C ABI suitable for JNI (libwarpgrid_android.so),
// Kotlin/Java, Swift, Flutter FFI, or C/C++ mobile apps.
//
// Thread-safety & lifetime guarantees:
//   - wg_mobile_generate() does NOT hold the engine mutex during prefill/decode/callbacks:
//     callbacks may safely call wg_mobile_metrics_json(), wg_mobile_hw_info_json(),
//     wg_mobile_cancel(), or wg_mobile_unload() without deadlocking. Reentrant
//     wg_mobile_generate() / wg_mobile_load_model() returns WG_MOBILE_ERR_BUSY (-4).
//   - wg_mobile_unload() never blocks on an active generation; it signals cooperative
//     cancellation and marks deferred unload so the model frees immediately upon exit.
//   - wg_mobile_hw_info_json(), wg_mobile_metrics_json(), and wg_mobile_last_error()
//     return pointers into thread_local storage (valid until the next call to the same
//     function on the same thread; zero cross-thread UAF/race).
//
// Desktop CLI builds (warpgrid / warpgrid-nocuda) do NOT include this header unless
// explicitly enabled (ANDROID_JNI=1 or unit tests), adding zero bytes to CLI binaries.

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define WG_MOBILE_API __attribute__((visibility("default")))
#else
#define WG_MOBILE_API
#endif

#define WG_MOBILE_OK            0
#define WG_MOBILE_ERR_INVALID  -1
#define WG_MOBILE_ERR_LOAD     -2
#define WG_MOBILE_ERR_RUNTIME  -3
#define WG_MOBILE_ERR_BUSY     -4

#ifdef __cplusplus
extern "C" {
#endif

// Streaming token callback invoked during wg_mobile_generate().
// `utf8_piece` is a NUL-terminated strictly valid UTF-8 string chunk.
// Return 0 to continue generation, or non-zero to request immediate cancellation.
typedef int (*wg_mobile_token_cb)(const char* utf8_piece, void* user_data);

// Initialize WarpGrid mobile runtime & probe host CPU/RAM/Vulkan topology.
// Idempotent; returns 0 on success, negative on error.
WG_MOBILE_API int wg_mobile_init(void);

// Load a GGUF model for single-user mobile inference.
//   model_path : absolute path to a .gguf file
//   max_seq    : context length (<= 0 defaults to 2048)
//   threads    : worker thread count (<= 0 uses topology-recommended P-cores)
//   use_vulkan : non-zero to enable Vulkan GPU offload (graceful CPU fallback if unavailable)
//   kv_q8      : 0 = F16 KV, 1 = Q8_0 (INT8) KV, 2 = Q4 (K=Q8_0, V=Q4_1) KV
// Returns 0 on success, negative error code on failure (see wg_mobile_last_error()).
WG_MOBILE_API int wg_mobile_load_model(const char* model_path,
                                       int max_seq,
                                       int threads,
                                       int use_vulkan,
                                       int kv_q8);

// Run prefill + streaming autoregressive decode for `prompt`.
//   prompt     : UTF-8 prompt text (formatted with model chat template when applicable)
//   max_tokens : maximum tokens to generate (<= 0 defaults to 256)
//   temp       : <= 0.0f for greedy decoding; > 0.0f for top-k/top-p temperature sampling
//   callback   : optional streaming token callback (may be NULL)
//   user_data  : opaque pointer passed back to `callback`
// Returns number of generated tokens (>= 0) on success, or negative error code on failure.
WG_MOBILE_API int wg_mobile_generate(const char* prompt,
                                     int max_tokens,
                                     float temp,
                                     wg_mobile_token_cb callback,
                                     void* user_data);

// Thread-safe, lock-free cancellation signal for an in-flight wg_mobile_generate().
// Safe to call from Android UI / main thread while generation runs on a background thread.
WG_MOBILE_API void wg_mobile_cancel(void);

// Unload the active model and release mmap + KV buffers (LMK-friendly, non-blocking).
// If generation is currently active, signals cancellation and defers release to its exit.
WG_MOBILE_API void wg_mobile_unload(void);

// Returns 1 if a model is currently loaded and not pending unload, 0 otherwise.
WG_MOBILE_API int wg_mobile_is_loaded(void);

// Returns JSON describing CPU topology, ISA, RAM budget, and Vulkan devices.
// Backed by thread_local storage; valid until the next call on the same thread.
WG_MOBILE_API const char* wg_mobile_hw_info_json(void);

// Returns JSON describing loaded model state, memory usage (RSS/KV), and last-run tok/s metrics.
// Backed by thread_local storage; valid until the next call on the same thread.
WG_MOBILE_API const char* wg_mobile_metrics_json(void);

WG_MOBILE_API const char* wg_mobile_last_error(void);

WG_MOBILE_API int wg_mobile_server_start(const char* bind_host,
                                         int port,
                                         const char* api_key,
                                         int max_slots);

WG_MOBILE_API void wg_mobile_server_stop(void);

WG_MOBILE_API int wg_mobile_server_is_running(void);

WG_MOBILE_API const char* wg_mobile_server_status_json(void);

WG_MOBILE_API int wg_mobile_on_memory_pressure(int trim_level);

WG_MOBILE_API int wg_mobile_on_ios_memory_warning(void);

WG_MOBILE_API void wg_mobile_clear_memory_pressure(void);

WG_MOBILE_API void wg_mobile_set_thermal_state(int android_thermal_status);

WG_MOBILE_API void wg_mobile_set_memory_budget_override(uint64_t budget_bytes);

WG_MOBILE_API void wg_mobile_set_kv_spill_dir(const char* dir_path, double max_gb);

WG_MOBILE_API const char* wg_mobile_probe_litert_npu(const char* runtime_lib_path,
                                                     const char* dispatch_dir);

WG_MOBILE_API int wg_mobile_set_spec_ngram(int enabled, int draft_k);

WG_MOBILE_API int wg_mobile_get_spec_ngram(int* out_draft_k);

typedef int (*wg_mobile_draft_fn)(void* user_data,
                                  const int32_t* context_tokens,
                                  int32_t context_len,
                                  int32_t max_draft_k,
                                  int32_t* out_draft_tokens,
                                  int32_t* out_draft_len);

typedef void (*wg_mobile_draft_sync_fn)(void* user_data,
                                        const int32_t* accepted_tokens,
                                        int32_t accepted_len);

typedef void (*wg_mobile_draft_reset_fn)(void* user_data);

WG_MOBILE_API int wg_mobile_set_external_drafter(wg_mobile_draft_fn draft_fn,
                                                 wg_mobile_draft_sync_fn sync_fn,
                                                 wg_mobile_draft_reset_fn reset_fn,
                                                 void* user_data,
                                                 int draft_k);

WG_MOBILE_API int wg_mobile_clear_external_drafter(void);

WG_MOBILE_API int wg_mobile_tokenize_draft_text(const char* text,
                                                int32_t* out_tokens,
                                                int32_t max_tokens);

WG_MOBILE_API int wg_mobile_detokenize_tokens(const int32_t* tokens,
                                              int32_t len,
                                              char* out_buf,
                                              int32_t max_bytes);

#ifdef __cplusplus
}  // extern "C"
#endif

// ============================================================================
// Header-only C++20 implementation (compiled into libwarpgrid_android.so or tests)
// ============================================================================
#if defined(__cplusplus) && defined(WARPGRID_MOBILE_API_IMPLEMENTATION)

#include "litert_npu_plugin.hpp"
#include "../auth.hpp"
#include "../generic_model.hpp"
#include "../hw_affinity.hpp"
#include "../json.hpp"
#include "../mobile_memory_policy.hpp"
#include "../model_family.hpp"
#include "../sampling.hpp"
#include "../server.hpp"
#include "../tokenizer.hpp"
#include "../version_stamp.hpp"
#ifdef WARPGRID_VULKAN
#include "../vulkan/vulkan_runtime.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define WG_MOBILE_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "WarpGrid", __VA_ARGS__)
#define WG_MOBILE_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "WarpGrid", __VA_ARGS__)
#else
#define WG_MOBILE_LOGI(...) ((void)0)
#define WG_MOBILE_LOGE(...) ((void)0)
#endif

namespace warpgrid::mobile::detail {

// Strict RFC 3629 UTF-8 classification for one sequence starting at p[0..len-1].
// Returns:
//   > 0 : exact byte length (1..4) of a valid UTF-8 scalar value (codepoint written to `cp`)
//     0 : valid incomplete prefix (need more bytes to complete a 2..4 byte sequence)
//   < 0 : invalid byte sequence; `-ret` (1..3) is the maximal ill-formed subpart to replace with U+FFFD
inline int utf8_classify_one(const unsigned char* p, size_t len, uint32_t& cp) {
    if (len == 0) return 0;
    const unsigned char b0 = p[0];
    if (b0 <= 0x7Fu) {
        cp = b0;
        return 1;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (len < 2) return 0;
        const unsigned char b1 = p[1];
        if ((b1 & 0xC0u) != 0x80u) return -1;
        cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        return 2;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (len < 2) return 0;
        const unsigned char b1 = p[1];
        const unsigned char lo1 = (b0 == 0xE0u) ? 0xA0u : 0x80u;  // reject overlong < U+0800
        const unsigned char hi1 = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;  // reject UTF-16 surrogates U+D800..U+DFFF
        if (b1 < lo1 || b1 > hi1) return -1;
        if (len < 3) return 0;
        const unsigned char b2 = p[2];
        if ((b2 & 0xC0u) != 0x80u) return -2;
        cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        return 3;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (len < 2) return 0;
        const unsigned char b1 = p[1];
        const unsigned char lo1 = (b0 == 0xF0u) ? 0x90u : 0x80u;  // reject overlong < U+10000
        const unsigned char hi1 = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;  // reject > U+10FFFF
        if (b1 < lo1 || b1 > hi1) return -1;
        if (len < 3) return 0;
        const unsigned char b2 = p[2];
        if ((b2 & 0xC0u) != 0x80u) return -2;
        if (len < 4) return 0;
        const unsigned char b3 = p[3];
        if ((b3 & 0xC0u) != 0x80u) return -3;
        cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
             ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        return 4;
    }
    // 0x80..0xC1 (stray continuation or 2-byte overlong lead) and 0xF5..0xFF (> U+10FFFF)
    return -1;
}

inline void append_utf8_replacement(std::string& out) {
    out.push_back(static_cast<char>(0xEFu));
    out.push_back(static_cast<char>(0xBFu));
    out.push_back(static_cast<char>(0xBDu));
}

// Escape arbitrary bytes into strictly valid UTF-8 JSON string content.
// Invalid UTF-8 sequences (overlongs, surrogates, > U+10FFFF, truncated bytes) emit \uFFFD.
inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    const auto* data = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        uint32_t cp = 0;
        const int r = utf8_classify_one(data + i, n - i, cp);
        if (r == 1) {
            const unsigned char c = data[i];
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
            i += 1;
        } else if (r > 1) {
            out.append(s.data() + i, static_cast<size_t>(r));
            i += static_cast<size_t>(r);
        } else if (r == 0) {
            // Truncated trailing UTF-8 prefix at end of string
            out += "\\uFFFD";
            break;
        } else {
            // Ill-formed UTF-8 byte(s)
            out += "\\uFFFD";
            i += static_cast<size_t>(-r);
        }
    }
    return out;
}

inline const char* platform_name() {
#if defined(__ANDROID__)
    return "android";
#elif defined(__APPLE__)
    return "darwin";
#elif defined(__linux__)
    return "linux";
#elif defined(_WIN32)
    return "windows";
#else
    return "unknown";
#endif
}

inline const char* arch_name() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "aarch64";
#elif defined(__x86_64__) || defined(_M_X64)
    return "x86_64";
#elif defined(__riscv) && (__riscv_xlen == 64)
    return "riscv64";
#elif defined(__arm__)
    return "armv7";
#else
    return "unknown";
#endif
}

struct MemStats {
    double ram_total_mb = 0.0;
    double ram_available_mb = 0.0;
    double process_rss_mb = 0.0;
};

inline MemStats read_mem_stats() {
    MemStats st;
#if defined(__linux__)
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        uint64_t kb = 0;
        std::string unit;
        while (f >> key >> kb) {
            std::getline(f, unit);
            if (key == "MemTotal:") st.ram_total_mb = (double)kb / 1024.0;
            else if (key == "MemAvailable:") st.ram_available_mb = (double)kb / 1024.0;
        }
    }
    {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("VmRSS:", 0) == 0) {
                const char* p = line.c_str() + 6;
                while (*p == ' ' || *p == '\t') ++p;
                unsigned long long kb = std::strtoull(p, nullptr, 10);
                st.process_rss_mb = (double)kb / 1024.0;
                break;
            }
        }
    }
#elif defined(__APPLE__)
    const auto probe = ink::probe_mobile_memory_budget();
    st.ram_total_mb = (double)probe.total_ram_bytes / (1024.0 * 1024.0);
    st.ram_available_mb = (double)probe.available_bytes / (1024.0 * 1024.0);
    st.process_rss_mb = (double)probe.process_rss_bytes / (1024.0 * 1024.0);
#endif
    return st;
}

inline std::string read_cpu_brand() {
#if defined(__linux__)
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("Hardware", 0) == 0 || line.rfind("model name", 0) == 0 || line.rfind("Model", 0) == 0) {
            auto colon = line.find(':');
            if (colon != std::string::npos) {
                std::string v = line.substr(colon + 1);
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
                if (!v.empty()) return v;
            }
        }
    }
#endif
    return {};
}

// Strict RFC 3629 UTF-8 streaming accumulator for byte-level BPE token pieces.
// Only buffers valid incomplete trailing prefixes; immediately replaces ill-formed
// sequences (overlongs, encoded surrogates, > U+10FFFF, stray continuations) with U+FFFD.
struct Utf8StreamBuffer {
    std::string pending;

    std::string push(const std::string& piece) {
        pending += piece;
        std::string out;
        out.reserve(pending.size());
        const auto* data = reinterpret_cast<const unsigned char*>(pending.data());
        const size_t n = pending.size();
        size_t i = 0;
        while (i < n) {
            uint32_t cp = 0;
            const int r = utf8_classify_one(data + i, n - i, cp);
            if (r > 0) {
                out.append(pending.data() + i, static_cast<size_t>(r));
                i += static_cast<size_t>(r);
            } else if (r == 0) {
                break;  // valid incomplete UTF-8 prefix at tail; wait for next token
            } else {
                append_utf8_replacement(out);
                i += static_cast<size_t>(-r);
            }
        }
        pending.erase(0, i);
        return out;
    }

    std::string flush() {
        std::string out;
        if (!pending.empty()) {
            const auto* data = reinterpret_cast<const unsigned char*>(pending.data());
            const size_t n = pending.size();
            size_t i = 0;
            while (i < n) {
                uint32_t cp = 0;
                const int r = utf8_classify_one(data + i, n - i, cp);
                if (r > 0) {
                    out.append(pending.data() + i, static_cast<size_t>(r));
                    i += static_cast<size_t>(r);
                } else if (r == 0) {
                    append_utf8_replacement(out);
                    break;
                } else {
                    append_utf8_replacement(out);
                    i += static_cast<size_t>(-r);
                }
            }
            pending.clear();
        }
        return out;
    }
};

struct MobileMetrics {
    double load_time_ms = 0.0;
    double kv_allocated_mb = 0.0;
    int last_prompt_tokens = 0;
    int last_generated_tokens = 0;
    double last_prefill_ms = 0.0;
    double last_decode_ms = 0.0;
    double last_ttft_ms = 0.0;
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    bool last_cancelled = false;
    bool vulkan_requested = false;
    bool vulkan_fallback = false;
    int last_spec_steps = 0;
    int last_spec_drafted = 0;
    int last_spec_accepted = 0;
    double last_spec_mean_a = 0.0;
    int last_external_draft_steps = 0;
    int last_external_draft_accepted = 0;
    double last_external_draft_mean_a = 0.0;
    uint64_t total_requests = 0;
    uint64_t total_generated_tokens = 0;
};

struct ExternalDrafterConfig {
    wg_mobile_draft_fn draft_fn = nullptr;
    wg_mobile_draft_sync_fn sync_fn = nullptr;
    wg_mobile_draft_reset_fn reset_fn = nullptr;
    void* user_data = nullptr;
    int draft_k = 4;
};

inline void sync_model_external_drafter(ink::GenericTransformerModel& m,
                                        const ExternalDrafterConfig& cfg,
                                        bool spec_ngram_enabled,
                                        int spec_draft_k) {
    if (cfg.draft_fn != nullptr) {
        auto fn = cfg.draft_fn;
        void* ud = cfg.user_data;
        const int max_k = cfg.draft_k;
        m.set_external_drafter([fn, ud, max_k](const int32_t* ctx, int32_t ctx_len, int32_t req_k, int32_t* out) -> int {
            const int lim = std::min({static_cast<int>(req_k), max_k, 7});
            if (lim <= 0 || !out) return 0;
            int32_t raw_len = 0;
            const int rc = fn(ud, ctx, ctx_len, static_cast<int32_t>(lim), out, &raw_len);
            if (rc != 0 || raw_len <= 0) return 0;
            return std::min(static_cast<int>(raw_len), lim);
        });
        m.draft_k = std::max(spec_ngram_enabled ? spec_draft_k : 0, max_k);
    } else {
        m.set_external_drafter(nullptr);
        m.draft_k = spec_ngram_enabled ? spec_draft_k : 0;
    }
}

// Immutable snapshot metadata + owned model/tokenizer stored behind std::shared_ptr.
// Allows wg_mobile_generate() to release engine mutex before running prefill/decode/callbacks
// and lets wg_mobile_metrics_json() read static model metadata without blocking on model->mu_.
struct LoadedModel {
    std::unique_ptr<ink::GenericTransformerModel> model;
    std::unique_ptr<ink::Tokenizer> tok;
    std::string model_path;

    // Immutable metadata captured once at load time (lock-free metrics reads during inference)
    std::string model_name;
    std::string model_arch;
    std::string model_family;
    std::string backend;
    std::string cpu_isa;
    std::string kv_format;
    int threads = 0;
    int max_seq_len = 0;
    double model_file_mb = 0.0;
    int vulkan_offloaded_matrices = 0;
    int vulkan_resident_layers = 0;
};

inline bool is_loopback_bind_host(std::string_view host) {
    return host == "127.0.0.1" || host == "::1" || ink::ascii_iequals(host, "localhost");
}

inline bool is_valid_bind_host(std::string_view host) {
    if (host.empty()) return false;
    for (unsigned char c : host) {
        if (c <= 0x20u || c == 0x7Fu) return false;
    }
    if (ink::ascii_iequals(host, "localhost")) return true;
    const std::string s(host);
    in_addr v4{};
    if (::inet_pton(AF_INET, s.c_str(), &v4) == 1) return true;
    in6_addr v6{};
    if (::inet_pton(AF_INET6, s.c_str(), &v6) == 1) return true;
    return false;
}

inline bool validate_server_api_key(const char* api_key,
                                    bool is_loopback,
                                    std::string& out_trimmed,
                                    std::string& err_out) {
    out_trimmed.clear();
    err_out.clear();
    if (!api_key || api_key[0] == '\0') {
        if (!is_loopback) {
            err_out = "non-loopback bind_host requires a non-empty api_key";
            return false;
        }
        return true;
    }
    const std::string_view raw(api_key);
    auto is_ascii_ws = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    size_t start = 0;
    while (start < raw.size() && is_ascii_ws(static_cast<unsigned char>(raw[start]))) ++start;
    size_t end = raw.size();
    while (end > start && is_ascii_ws(static_cast<unsigned char>(raw[end - 1]))) --end;
    if (start == end) {
        err_out = is_loopback ? "api_key must not be whitespace-only"
                              : "non-loopback bind_host requires a non-empty api_key";
        return false;
    }
    for (unsigned char c : raw) {
        if (c < 0x20u || c == 0x7Fu) {
            err_out = "api_key contains invalid control characters";
            return false;
        }
    }
    out_trimmed.assign(raw.substr(start, end - start));
    return true;
}

inline std::string resolve_mobile_model_id(const LoadedModel& lm) {
    std::string raw;
    if (!lm.model_name.empty()) {
        raw = lm.model_name;
    } else {
        const size_t slash = lm.model_path.find_last_of("/\\");
        raw = (slash == std::string::npos) ? lm.model_path : lm.model_path.substr(slash + 1);
    }
    if (raw.empty()) return "warpgrid-mobile";
    Utf8StreamBuffer sb;
    std::string sanitized = sb.push(raw);
    sanitized += sb.flush();
    return sanitized.empty() ? std::string("warpgrid-mobile") : sanitized;
}

struct MobileServerInstance {
    std::mutex srv_mu;
    std::shared_ptr<LoadedModel> model_ref;
    std::unique_ptr<ink::OpenAIServer<ink::GenericTransformerModel>> server;
    std::thread thread;
    std::string bind_host;
    std::string model_id;
    int port = 0;
    bool auth_required = false;
    std::atomic<bool> running{false};
    std::atomic<bool> exited{false};

    void request_stop_nonblocking() {
        std::lock_guard<std::mutex> lk(srv_mu);
        if (server) {
            server->request_stop();
        }
    }

    void request_kv_trim_nonblocking() {
        std::lock_guard<std::mutex> lk(srv_mu);
        if (server) {
            server->request_kv_trim();
        }
    }

    void set_thermal_chunk_cap(int cap) {
        std::lock_guard<std::mutex> lk(srv_mu);
        if (server) {
            server->set_dynamic_prefill_chunk_cap(cap);
        }
    }

    bool read_counts(int64_t& active_out, uint64_t& total_out,
                     double& prefill_tps_out, double& decode_tps_out) {
        std::lock_guard<std::mutex> lk(srv_mu);
        if (!running.load(std::memory_order_acquire) || !server) {
            return false;
        }
        active_out = server->active_requests();
        total_out = server->total_requests();
        prefill_tps_out = server->last_prefill_tps();
        decode_tps_out = server->last_decode_tps();
        return true;
    }

    void stop_and_join() {
        request_stop_nonblocking();
        if (thread.joinable()) {
            thread.join();
        }
        running.store(false, std::memory_order_release);
    }

    ~MobileServerInstance() {
        stop_and_join();
    }
};

struct MobileEngine {
    std::mutex server_lifecycle_mu;
    std::mutex mu;
    std::mutex err_mu;
    std::atomic<bool> initialized{false};
    std::atomic<bool> loaded{false};
    std::atomic<bool> loading{false};
    std::atomic<bool> generating{false};
    std::atomic<bool> unload_pending{false};
    std::atomic<bool> trim_pending{false};
    std::atomic<bool> pressure_from_ios_warning{false};
    std::atomic<bool> cancel_flag{false};
    std::atomic<bool> server_starting{false};
    std::atomic<bool> server_stopping{false};
    std::atomic<int> thermal_state{static_cast<int>(ink::MobileThermalState::Nominal)};
    std::atomic<int> memory_pressure{static_cast<int>(ink::MobileMemoryPressure::Normal)};
    std::atomic<uint64_t> budget_override_bytes{0};
    std::string kv_spill_dir;
    double kv_spill_max_gb = 0.0;
    ink::MobilePlatform detected_platform{ink::MobilePlatform::Unknown};

    std::shared_ptr<LoadedModel> active_model;
    std::shared_ptr<MobileServerInstance> server_inst;
    std::vector<std::shared_ptr<MobileServerInstance>> retired_servers;
    MobileMetrics metrics;
    bool spec_ngram_enabled = true;
    int spec_draft_k = 5;
    ExternalDrafterConfig external_drafter;
    std::atomic<bool> clear_drafter_pending{false};
    std::string last_error;

    void reap_retired_servers() {
        std::vector<std::shared_ptr<MobileServerInstance>> to_join;
        {
            std::lock_guard<std::mutex> lk(mu);
            to_join.swap(retired_servers);
        }
        for (auto& srv : to_join) {
            if (srv) srv->stop_and_join();
        }
    }

    ~MobileEngine() {
        std::shared_ptr<MobileServerInstance> srv;
        std::vector<std::shared_ptr<MobileServerInstance>> retired;
        {
            std::lock_guard<std::mutex> lk(mu);
            srv = std::move(server_inst);
            retired.swap(retired_servers);
        }
        if (srv) {
            srv->stop_and_join();
        }
        for (auto& r : retired) {
            if (r) r->stop_and_join();
        }
    }

    void set_error(const std::string& msg) {
        std::lock_guard<std::mutex> lk(err_mu);
        last_error = msg;
        if (!msg.empty()) {
            WG_MOBILE_LOGE("%s", msg.c_str());
        }
    }

    std::string get_error_copy() {
        std::lock_guard<std::mutex> lk(err_mu);
        return last_error;
    }

    std::string build_hw_info_json() {
        const auto& topo = ink::hw::host_cpu_topology();
        const std::string brand = read_cpu_brand();
        const auto plan = ink::hw::classify_portable_soc_profile(arch_name(), brand, topo, ink::gguf::cpu_has_riscv_rvv());
        const auto mem = read_mem_stats();
        const char* isa = ink::gguf::q8_isa_name(ink::gguf::q8_active_isa());

        std::ostringstream os;
        os << "{";
        os << "\"version\":\"" << json_escape(WARPGRID_VERSION) << "\",";
        os << "\"platform\":\"" << platform_name() << "\",";
        os << "\"arch\":\"" << arch_name() << "\",";
        os << "\"cpu_brand\":\"" << json_escape(brand) << "\",";
        os << "\"cpu_isa\":\"" << json_escape(isa) << "\",";
        os << "\"cpu_logical_cores\":" << topo.cores.size() << ",";
        os << "\"cpu_p_cores\":" << topo.physical_p_cores << ",";
        os << "\"cpu_e_cores\":" << topo.physical_e_cores << ",";
        os << "\"is_hybrid\":" << (topo.is_hybrid ? "true" : "false") << ",";
        os << "\"soc_class\":\"" << ink::hw::portable_soc_class_name(plan.soc_class) << "\",";
        os << "\"recommended_threads\":" << plan.recommended_decode_threads << ",";
        os << "\"ram_total_mb\":" << (int64_t)(mem.ram_total_mb + 0.5) << ",";
        os << "\"ram_available_mb\":" << (int64_t)(mem.ram_available_mb + 0.5) << ",";
        os << "\"process_rss_mb\":" << (int64_t)(mem.process_rss_mb + 0.5) << ",";
#ifdef WARPGRID_VULKAN
        os << "\"vulkan_compiled\":true,\"vulkan_devices\":[";
        try {
            warpgrid::vulkan::Instance inst;
            const auto& devs = inst.devices();
            for (size_t i = 0; i < devs.size(); ++i) {
                if (i) os << ",";
                os << "{\"index\":" << devs[i].index
                   << ",\"name\":\"" << json_escape(devs[i].name) << "\""
                   << ",\"vendor\":\"" << warpgrid::vulkan::vendor_name(devs[i].vendor) << "\""
                   << ",\"type\":\"" << warpgrid::vulkan::device_type_name(devs[i].type) << "\""
                   << ",\"vram_mb\":" << (devs[i].device_local_bytes / (1024ull * 1024ull))
                   << ",\"is_uma\":" << (devs[i].unified_memory ? "true" : "false")
                   << "}";
            }
        } catch (...) {
            // Device without Vulkan driver or disabled in emulator: keep empty list cleanly.
        }
        os << "]";
#else
        os << "\"vulkan_compiled\":false,\"vulkan_devices\":[]";
#endif
        os << "}";
        return os.str();
    }

    std::string build_metrics_json() {
        std::shared_ptr<LoadedModel> lm;
        MobileMetrics m_snap;
        bool is_gen = false;
        bool is_unloading = false;
        bool srv_active = false;
        bool spec_en = false;
        int spec_k = 0;
        bool ext_active = false;
        int ext_k = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            lm = active_model;
            m_snap = metrics;
            is_gen = generating.load(std::memory_order_acquire);
            is_unloading = unload_pending.load(std::memory_order_acquire);
            srv_active = (server_inst != nullptr && server_inst->running.load(std::memory_order_acquire));
            spec_en = spec_ngram_enabled;
            spec_k = spec_draft_k;
            ext_active = (external_drafter.draft_fn != nullptr);
            ext_k = ext_active ? external_drafter.draft_k : 0;
        }
        if (srv_active && !is_gen && lm != nullptr && lm->model != nullptr) {
            size_t live_kv_bytes = 0;
            if (lm->model->try_kv_bytes_allocated(live_kv_bytes)) {
                const double live_mb = static_cast<double>(live_kv_bytes) / (1024.0 * 1024.0);
                m_snap.kv_allocated_mb = live_mb;
                std::lock_guard<std::mutex> lk(mu);
                if (active_model == lm) {
                    metrics.kv_allocated_mb = live_mb;
                }
            }
        }
        const char* spec_mode = ext_active ? "external_tpu" : (spec_en ? "ngram" : "off");

        const auto mem = read_mem_stats();
        std::ostringstream os;
        os.setf(std::ios::fixed);
        os.precision(2);
        const bool is_ld = (lm != nullptr && !is_unloading);
        os << "{";
        os << "\"loaded\":" << (is_ld ? "true" : "false") << ",";
        os << "\"generating\":" << (is_gen ? "true" : "false") << ",";
        os << "\"version\":\"" << json_escape(WARPGRID_VERSION) << "\",";
        os << "\"process_rss_mb\":" << mem.process_rss_mb << ",";
        os << "\"ram_available_mb\":" << mem.ram_available_mb << ",";
        if (lm != nullptr) {
            os << "\"model_name\":\"" << json_escape(lm->model_name) << "\",";
            os << "\"model_arch\":\"" << json_escape(lm->model_arch) << "\",";
            os << "\"model_family\":\"" << json_escape(lm->model_family) << "\",";
            os << "\"backend\":\"" << json_escape(lm->backend) << "\",";
            os << "\"cpu_isa\":\"" << json_escape(lm->cpu_isa) << "\",";
            os << "\"threads\":" << lm->threads << ",";
            os << "\"max_seq_len\":" << lm->max_seq_len << ",";
            os << "\"kv_format\":\"" << json_escape(lm->kv_format) << "\",";
            os << "\"kv_allocated_mb\":" << m_snap.kv_allocated_mb << ",";
            os << "\"model_file_mb\":" << lm->model_file_mb << ",";
            os << "\"vulkan_offloaded_matrices\":" << lm->vulkan_offloaded_matrices << ",";
            os << "\"vulkan_resident_layers\":" << lm->vulkan_resident_layers << ",";
        } else {
            os << "\"model_name\":\"\",\"model_arch\":\"\",\"model_family\":\"None\",\"backend\":\"none\",";
            os << "\"cpu_isa\":\"" << json_escape(ink::gguf::q8_isa_name(ink::gguf::q8_active_isa())) << "\",";
            os << "\"threads\":0,\"max_seq_len\":0,\"kv_format\":\"none\",\"kv_allocated_mb\":0.00,";
            os << "\"model_file_mb\":0.00,\"vulkan_offloaded_matrices\":0,\"vulkan_resident_layers\":0,";
        }
        os << "\"vulkan_requested\":" << (m_snap.vulkan_requested ? "true" : "false") << ",";
        os << "\"vulkan_fallback\":" << (m_snap.vulkan_fallback ? "true" : "false") << ",";
        os << "\"load_time_ms\":" << m_snap.load_time_ms << ",";
        os << "\"last_prompt_tokens\":" << m_snap.last_prompt_tokens << ",";
        os << "\"last_generated_tokens\":" << m_snap.last_generated_tokens << ",";
        os << "\"last_prefill_ms\":" << m_snap.last_prefill_ms << ",";
        os << "\"last_decode_ms\":" << m_snap.last_decode_ms << ",";
        os << "\"last_ttft_ms\":" << m_snap.last_ttft_ms << ",";
        os << "\"last_prefill_tps\":" << m_snap.last_prefill_tps << ",";
        os << "\"last_decode_tps\":" << m_snap.last_decode_tps << ",";
        os << "\"last_cancelled\":" << (m_snap.last_cancelled ? "true" : "false") << ",";
        os << "\"spec_mode\":\"" << spec_mode << "\",";
        os << "\"spec_ngram_enabled\":" << (spec_en ? "true" : "false") << ",";
        os << "\"spec_draft_k\":" << spec_k << ",";
        os << "\"last_spec_steps\":" << m_snap.last_spec_steps << ",";
        os << "\"last_spec_drafted\":" << m_snap.last_spec_drafted << ",";
        os << "\"last_spec_accepted\":" << m_snap.last_spec_accepted << ",";
        os << "\"last_spec_mean_a\":" << m_snap.last_spec_mean_a << ",";
        os << "\"external_draft_k\":" << ext_k << ",";
        os << "\"external_draft_steps\":" << m_snap.last_external_draft_steps << ",";
        os << "\"external_draft_accepted\":" << m_snap.last_external_draft_accepted << ",";
        os << "\"external_draft_mean_a\":" << m_snap.last_external_draft_mean_a << ",";
        os << "\"total_requests\":" << m_snap.total_requests << ",";
        os << "\"total_generated_tokens\":" << m_snap.total_generated_tokens;
        os << "}";
        return os.str();
    }

    std::string build_server_status_json() {
        std::shared_ptr<MobileServerInstance> inst;
        {
            std::lock_guard<std::mutex> lk(mu);
            inst = server_inst;
        }
        int64_t active_reqs = 0;
        uint64_t total_reqs = 0;
        double prefill_tps = 0.0;
        double decode_tps = 0.0;
        const bool is_running = (inst != nullptr && inst->read_counts(active_reqs, total_reqs, prefill_tps, decode_tps));
        std::ostringstream os;
        os.setf(std::ios::fixed);
        os.precision(2);
        os << "{";
        if (is_running) {
            os << "\"running\":true,";
            os << "\"bind_host\":\"" << json_escape(inst->bind_host) << "\",";
            os << "\"port\":" << inst->port << ",";
            os << "\"auth_required\":" << (inst->auth_required ? "true" : "false") << ",";
            os << "\"active_requests\":" << active_reqs << ",";
            os << "\"total_requests\":" << total_reqs << ",";
            os << "\"last_prefill_tps\":" << prefill_tps << ",";
            os << "\"last_decode_tps\":" << decode_tps << ",";
            os << "\"model_id\":\"" << json_escape(inst->model_id) << "\"";
        } else {
            os << "\"running\":false,";
            os << "\"bind_host\":\"\",";
            os << "\"port\":0,";
            os << "\"auth_required\":false,";
            os << "\"active_requests\":0,";
            os << "\"total_requests\":0,";
            os << "\"last_prefill_tps\":0.00,";
            os << "\"last_decode_tps\":0.00,";
            os << "\"model_id\":\"\"";
        }
        os << "}";
        return os.str();
    }
};

inline MobileEngine& engine() {
    static MobileEngine inst;
    return inst;
}

}  // namespace warpgrid::mobile::detail

extern "C" {

WG_MOBILE_API int wg_mobile_init(void) {
    using namespace warpgrid::mobile::detail;
    try {
        auto& eng = engine();
        (void)ink::hw::host_cpu_topology();
        (void)ink::gguf::q8_active_isa();
        eng.initialized.store(true, std::memory_order_release);
        eng.set_error("");
        WG_MOBILE_LOGI("WarpGrid mobile initialized (%s, %s, ISA=%s)",
                       WARPGRID_VERSION, arch_name(),
                       ink::gguf::q8_isa_name(ink::gguf::q8_active_isa()));
        return WG_MOBILE_OK;
    } catch (const std::exception& e) {
        engine().set_error(e.what());
        return WG_MOBILE_ERR_INVALID;
    } catch (...) {
        engine().set_error("unknown error in wg_mobile_init");
        return WG_MOBILE_ERR_INVALID;
    }
}

WG_MOBILE_API int wg_mobile_load_model(const char* model_path,
                                       int max_seq,
                                       int threads,
                                       int use_vulkan,
                                       int kv_q8) {
    using namespace warpgrid::mobile::detail;
    if (!model_path || model_path[0] == '\0') {
        engine().set_error("model_path is null or empty");
        return WG_MOBILE_ERR_INVALID;
    }
    auto& eng = engine();
    if (!eng.initialized.load(std::memory_order_acquire)) {
        const int init_rc = wg_mobile_init();
        if (init_rc != WG_MOBILE_OK) return init_rc;
    }

    // Refuse concurrent load while a generation or another load is actively running; release previous model
    // before mapping the new GGUF so peak RAM never doubles on 4 GB Android devices.
    std::shared_ptr<LoadedModel> prev_model;
    bool use_spec_ngram = true;
    int eff_draft_k = 5;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (eng.generating.load(std::memory_order_acquire) ||
            eng.loading.load(std::memory_order_acquire) ||
            eng.server_starting.load(std::memory_order_acquire) ||
            eng.server_stopping.load(std::memory_order_acquire) ||
            eng.server_inst != nullptr) {
            eng.set_error("cannot load model while generation, another load, or LAN server is active");
            return WG_MOBILE_ERR_BUSY;
        }
        eng.loading.store(true, std::memory_order_release);
        eng.cancel_flag.store(false, std::memory_order_relaxed);
        eng.unload_pending.store(false, std::memory_order_relaxed);
        use_spec_ngram = eng.spec_ngram_enabled;
        eff_draft_k = eng.spec_draft_k;
        prev_model = std::move(eng.active_model);
        eng.loaded.store(false, std::memory_order_release);
    }
    struct LoadGuard {
        MobileEngine& e;
        ~LoadGuard() {
            std::shared_ptr<LoadedModel> doomed;
            {
                std::lock_guard<std::mutex> lk(e.mu);
                e.loading.store(false, std::memory_order_release);
                if (e.clear_drafter_pending.exchange(false, std::memory_order_acq_rel)) {
                    e.external_drafter = ExternalDrafterConfig{};
                }
                if (e.unload_pending.exchange(false, std::memory_order_acq_rel)) {
                    doomed = std::move(e.active_model);
                    e.loaded.store(false, std::memory_order_release);
                }
            }
            doomed.reset();
        }
    } load_guard{eng};
    prev_model.reset();  // free old mmap & KV outside engine mutex

    const int req_seq = (max_seq > 0) ? max_seq : 2048;
    const ink::MobileKvQuant pref_kv =
        (kv_q8 >= 2) ? ink::MobileKvQuant::Q4_1
                     : ((kv_q8 == 1) ? ink::MobileKvQuant::Q8_0 : ink::MobileKvQuant::F16);

    try {
        const auto t0 = std::chrono::steady_clock::now();
        std::string resolved_path(model_path);
        {
            std::error_code ec;
            if (std::filesystem::is_directory(resolved_path, ec) && !ec) {
                resolved_path = ink::find_gguf_in_dir(resolved_path);
            }
        }
        ink::MobileMemoryPlanInput plan_in;
        const ink::MobileMemoryProbe probe = ink::probe_mobile_memory_budget();
        eng.detected_platform = probe.platform;
        if (eng.pressure_from_ios_warning.load(std::memory_order_acquire) && probe.probe_ok) {
            constexpr uint64_t kIosRecoverHeadroomBytes = 512ull * 1024ull * 1024ull;
            if (probe.available_bytes >= kIosRecoverHeadroomBytes &&
                ink::mobile_pressure_from_ios_memory_warning(probe.available_bytes, probe.process_rss_bytes) !=
                    ink::MobileMemoryPressure::Critical) {
                eng.memory_pressure.store(static_cast<int>(ink::MobileMemoryPressure::Normal),
                                          std::memory_order_release);
                eng.pressure_from_ios_warning.store(false, std::memory_order_release);
            }
        }
        plan_in.platform = probe.platform;
        plan_in.total_ram_bytes = probe.total_ram_bytes;
        plan_in.available_ram_bytes = probe.probe_ok ? probe.available_bytes : ink::kMobileRamUnknown;
        plan_in.explicit_budget_bytes = eng.budget_override_bytes.load(std::memory_order_acquire);
        plan_in.thermal_state = static_cast<ink::MobileThermalState>(
            eng.thermal_state.load(std::memory_order_acquire));
        plan_in.memory_pressure = static_cast<ink::MobileMemoryPressure>(
            eng.memory_pressure.load(std::memory_order_acquire));
        if (plan_in.memory_pressure == ink::MobileMemoryPressure::Critical) {
            eng.loaded.store(false, std::memory_order_release);
            eng.set_error("Critical OS memory pressure (Jetsam/LMK): unload model instead of allocating.");
            return WG_MOBILE_ERR_LOAD;
        }
        if (probe.probe_ok && probe.available_bytes == 0) {
            eng.loaded.store(false, std::memory_order_release);
            eng.set_error("Measured available OS memory headroom is 0 bytes (Jetsam/LMK exhausted).");
            return WG_MOBILE_ERR_LOAD;
        }
        const int eff_threads = (threads > 0)
            ? threads
            : std::max(1, ink::hw::host_cpu_topology().recommended_compute_threads());
        plan_in.requested_seq_len = req_seq;
        plan_in.min_seq_len = std::min(req_seq, 512);
        plan_in.requested_chunk_size = std::min(256, req_seq);
        plan_in.preferred_kv_quant = pref_kv;
        plan_in.bounded_local_kv = false;
        plan_in.allow_cold_moe = false;
        plan_in.kv_page_tokens = 256;
        plan_in.q4_sink_per_block = true;
        plan_in.num_threads = eff_threads;
        bool has_qkv_bias = false;
        {
            ink::gguf::GgufFile g_peek;
            g_peek.open(resolved_path);
            plan_in.model_file_bytes = static_cast<uint64_t>(g_peek.file_size());
            const int n_layers = static_cast<int>(g_peek.arch_int("block_count", 0));
            const int n_heads = static_cast<int>(g_peek.arch_int("attention.head_count", 0));
            const int n_kv_heads = static_cast<int>(g_peek.arch_int("attention.head_count_kv", n_heads));
            const int emb = static_cast<int>(g_peek.arch_int("embedding_length", 0));
            int hdim = static_cast<int>(g_peek.arch_int("attention.key_length", 0));
            if (hdim <= 0 && n_heads > 0 && emb > 0) hdim = emb / n_heads;
            if (n_layers > 0) {
                // Account for sliding-window attention (e.g. Gemma 3/4 5:1 local:global ratio):
                // local layers cap KV at sliding_window tokens instead of full max_seq.
                const int sw = static_cast<int>(g_peek.arch_int("attention.sliding_window", 0));
                const std::string arch_str = g_peek.arch();
                const bool is_gemma_swa = (sw > 0 && req_seq > sw &&
                                           (arch_str == "gemma3" || arch_str == "gemma4" || arch_str == "gemma5"));
                if (is_gemma_swa) {
                    const int global_layers = std::max(1, n_layers / 6);
                    const int local_layers = std::max(0, n_layers - global_layers);
                    const int local_equiv = std::max(1, (local_layers * sw + req_seq - 1) / req_seq);
                    plan_in.n_layers = std::min(n_layers, global_layers + local_equiv);
                } else {
                    plan_in.n_layers = n_layers;
                }
            }
            if (n_heads > 0) plan_in.num_q_heads = n_heads;
            if (n_kv_heads > 0) plan_in.num_kv_heads = n_kv_heads;
            if (hdim > 0) plan_in.head_dim = hdim;

            const int kv_lora = static_cast<int>(g_peek.arch_int("attention.kv_lora_rank", 0));
            if (kv_lora > 0) {
                const int rope_dim = static_cast<int>(g_peek.arch_int("rope.dimension_count", 64));
                plan_in.mla_kv_dim = kv_lora + std::max(0, rope_dim);
            }
            has_qkv_bias = (g_peek.tensor("blk.0.attn_q.bias") != nullptr ||
                            g_peek.tensor("blk.0.attn_k.bias") != nullptr ||
                            g_peek.tensor("blk.0.attn_v.bias") != nullptr);
            const int n_exp = static_cast<int>(g_peek.arch_int("expert_count", 0));
            const int n_act = static_cast<int>(g_peek.arch_int("expert_used_count", 0));
            if (n_exp > 0) {
                uint64_t moe_sum = 0;
                std::unordered_set<int> moe_layer_ids;
                auto is_split_expert = [](const std::string& name, const char* prefix) -> bool {
                    const size_t pos = name.find(prefix);
                    if (pos == std::string::npos) return false;
                    const size_t idx = pos + std::strlen(prefix);
                    return idx < name.size() && name[idx] >= '0' && name[idx] <= '9';
                };
                for (const auto& t : g_peek.tensors()) {
                    const bool packed =
                        t.name.find("ffn_gate_exps") != std::string::npos ||
                        t.name.find("ffn_up_exps") != std::string::npos ||
                        t.name.find("ffn_down_exps") != std::string::npos;
                    const bool split = !packed && (
                        is_split_expert(t.name, "ffn_gate.") ||
                        is_split_expert(t.name, "ffn_up.") ||
                        is_split_expert(t.name, "ffn_down."));
                    if (packed || split) {
                        moe_sum += static_cast<uint64_t>(t.nbytes);
                        if (t.name.rfind("blk.", 0) == 0) {
                            moe_layer_ids.insert(std::atoi(t.name.c_str() + 4));
                        }
                    }
                }
                plan_in.moe_weight_bytes = moe_sum;
                plan_in.n_experts_per_layer = n_exp;
                plan_in.n_active_experts = n_act;
                plan_in.n_moe_layers = moe_layer_ids.empty()
                    ? plan_in.n_layers
                    : static_cast<int>(moe_layer_ids.size());
                const uint64_t denom = static_cast<uint64_t>(plan_in.n_moe_layers) * static_cast<uint64_t>(n_exp);
                if (moe_sum > 0 && denom > 0) {
                    plan_in.expert_bytes = std::max<uint64_t>(1ull, moe_sum / denom);
                }
            }
        }
        auto try_load = [&](bool enable_vk) -> std::unique_ptr<ink::GenericTransformerModel> {
            if (eng.unload_pending.load(std::memory_order_acquire) ||
                static_cast<ink::MobileMemoryPressure>(eng.memory_pressure.load(std::memory_order_acquire)) ==
                    ink::MobileMemoryPressure::Critical) {
                throw std::runtime_error("model load cancelled due to unload or critical memory pressure");
            }
            ink::MobileMemoryPlanInput backend_in = plan_in;
            backend_in.memory_pressure = static_cast<ink::MobileMemoryPressure>(
                eng.memory_pressure.load(std::memory_order_acquire));
            backend_in.thermal_state = ink::MobileThermalState::Nominal;
            backend_in.allow_q4_kv = !(enable_vk && has_qkv_bias);
            backend_in.kv_copies = enable_vk ? 2 : 1;
            const ink::MobileMemoryPlan mem_plan = ink::plan_mobile_memory(backend_in);
            if (mem_plan.budget_impossible) {
                throw std::runtime_error(mem_plan.reason);
            }
            const int eff_seq = mem_plan.final_seq_len;
            const int eff_chunk = mem_plan.prefill_chunk_size;
            const ink::KvCacheType kv_type =
                (mem_plan.kv_quant == ink::MobileKvQuant::Q4_1)
                    ? ink::KvCacheType::Q4
                    : ((mem_plan.kv_quant == ink::MobileKvQuant::Q8_0) ? ink::KvCacheType::Q8 : ink::KvCacheType::F16);
            auto m = std::make_unique<ink::GenericTransformerModel>();
            m->quiet = true;
            m->kv_type = kv_type;
            m->n_threads = (threads > 0) ? threads : 0;
            m->cpu_pin = true;
            m->use_vulkan = enable_vk;
            m->spec_ngram = use_spec_ngram;
            {
                std::lock_guard<std::mutex> dlk(eng.mu);
                sync_model_external_drafter(*m, eng.external_drafter, use_spec_ngram, eff_draft_k);
            }
            m->ram_budget_gb = static_cast<double>(mem_plan.safe_budget_bytes) / 1e9;
            // Honor eff_seq already approved by plan_mobile_memory without double-shrinking
            // via kv_pool_max_bytes on Gemma 3/4/5 sliding-window layer tables.
            m->kv_pool_max_bytes = 0;
            {
                std::lock_guard<std::mutex> slk(eng.mu);
                if (!eng.kv_spill_dir.empty() && eng.kv_spill_max_gb > 0.0) {
                    m->ssd_cache_dir = eng.kv_spill_dir;
                    m->ssd_cache_gb = eng.kv_spill_max_gb;
                }
            }
            m->load(resolved_path, eff_seq, eff_chunk, 1);
            return m;
        };

        const bool vk_req = (use_vulkan != 0);
        bool vk_fallback = false;
        std::unique_ptr<ink::GenericTransformerModel> m;

#ifdef WARPGRID_VULKAN
        if (vk_req) {
            try {
                m = try_load(true);
            } catch (const std::exception& vk_err) {
                if (eng.unload_pending.load(std::memory_order_acquire) ||
                    static_cast<ink::MobileMemoryPressure>(eng.memory_pressure.load(std::memory_order_acquire)) ==
                        ink::MobileMemoryPressure::Critical) {
                    throw;
                }
                WG_MOBILE_LOGI("Vulkan load unavailable (%s); falling back to ARM/CPU backend", vk_err.what());
                vk_fallback = true;
                m = try_load(false);
            }
        } else {
            m = try_load(false);
        }
#else
        if (vk_req) vk_fallback = true;
        m = try_load(false);
#endif
        auto tk = std::make_unique<ink::Tokenizer>();
        ink::configure_tokenizer_from_gguf(m->gguf, m->family_info, *tk, /*quiet=*/true);

        const auto t1 = std::chrono::steady_clock::now();
        ink::RuntimeProfile rp;
        m->fill_runtime_profile(rp);

        auto lm = std::make_shared<LoadedModel>();
        lm->model_path = model_path;
        lm->model_name = m->cfg.name;
        lm->model_arch = m->cfg.arch;
        lm->model_family = ink::model_family_name(m->family_info.family);
        lm->backend = m->backend_name();
        lm->cpu_isa = rp.cpu_isa;
        lm->kv_format = rp.kv_format;
        lm->threads = rp.cpu_threads;
        lm->max_seq_len = m->max_seq_len;
        lm->model_file_mb = static_cast<double>(m->gguf.file_size()) / (1024.0 * 1024.0);
        lm->vulkan_offloaded_matrices = m->vulkan_offloaded_matrices();
        lm->vulkan_resident_layers = m->vulkan_resident_layers();
        const bool pool_pinned = m->cpu_pool_pinned();
        std::string cpu_mask_str;
        {
            const auto active = pool_pinned ? m->cpu_pool_cpus() : ink::hw::current_allowed_cpus();
            for (size_t i = 0; i < active.size(); ++i) {
                if (i > 0) cpu_mask_str.push_back(',');
                cpu_mask_str += std::to_string(active[i]);
            }
            if (cpu_mask_str.empty()) cpu_mask_str = "all";
        }
        const double init_kv_mb = static_cast<double>(m->kv_bytes_allocated()) / (1024.0 * 1024.0);
        lm->model = std::move(m);
        lm->tok = std::move(tk);

        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const std::shared_ptr<LoadedModel> installed = lm;
        {
            std::lock_guard<std::mutex> lk(eng.mu);
            if (eng.unload_pending.load(std::memory_order_acquire)) {
                eng.unload_pending.store(false, std::memory_order_relaxed);
                eng.loaded.store(false, std::memory_order_release);
                eng.set_error("model load cancelled by unload");
                return WG_MOBILE_ERR_LOAD;
            }
            if (eng.generating.load(std::memory_order_acquire)) {
                eng.set_error("cannot install model while generation is in progress");
                return WG_MOBILE_ERR_BUSY;
            }
            eng.active_model = std::move(lm);
            eng.metrics = MobileMetrics{};
            eng.metrics.load_time_ms = load_ms;
            eng.metrics.kv_allocated_mb = init_kv_mb;
            eng.metrics.vulkan_requested = vk_req;
            eng.metrics.vulkan_fallback = vk_fallback;
            eng.unload_pending.store(false, std::memory_order_relaxed);
            eng.loaded.store(true, std::memory_order_release);
        }
        eng.set_error("");
        WG_MOBILE_LOGI("Loaded model '%s' (%s, backend=%s, seq=%d, kv=%s, threads=%d, pin=%d, cpus=%s) in %.1f ms",
                       installed->model_name.c_str(), installed->model_arch.c_str(),
                       installed->backend.c_str(), installed->max_seq_len,
                       installed->kv_format.c_str(), installed->threads,
                       pool_pinned ? 1 : 0, cpu_mask_str.c_str(), load_ms);
        return WG_MOBILE_OK;
    } catch (const std::exception& e) {
        eng.loaded.store(false, std::memory_order_release);
        eng.set_error(e.what());
        return WG_MOBILE_ERR_LOAD;
    } catch (...) {
        eng.loaded.store(false, std::memory_order_release);
        eng.set_error("unknown error in wg_mobile_load_model");
        return WG_MOBILE_ERR_LOAD;
    }
}

WG_MOBILE_API int wg_mobile_generate(const char* prompt,
                                     int max_tokens,
                                     float temp,
                                     wg_mobile_token_cb callback,
                                     void* user_data) {
    using namespace warpgrid::mobile::detail;
    if (!prompt) {
        engine().set_error("prompt is null");
        return WG_MOBILE_ERR_INVALID;
    }

    auto& eng = engine();
    std::shared_ptr<LoadedModel> lm;
    ExternalDrafterConfig ext_drafter;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (eng.server_starting.load(std::memory_order_acquire) ||
            eng.server_stopping.load(std::memory_order_acquire) ||
            eng.server_inst != nullptr) {
            eng.set_error("cannot generate while LAN server owns the active model");
            return WG_MOBILE_ERR_BUSY;
        }
        if (eng.generating.load(std::memory_order_acquire)) {
            eng.set_error("generation already in progress");
            return WG_MOBILE_ERR_BUSY;
        }
        if (!eng.active_model || eng.unload_pending.load(std::memory_order_acquire)) {
            eng.set_error("no model loaded");
            return WG_MOBILE_ERR_INVALID;
        }
        lm = eng.active_model;
        ext_drafter = eng.external_drafter;
        eng.cancel_flag.store(false, std::memory_order_release);
        eng.generating.store(true, std::memory_order_release);
    }
    // Engine mutex `eng.mu` is RELEASED before prefill, decode, and callbacks!

    struct RunResult {
        bool valid = false;
        int prompt_tokens = 0;
        int generated_tokens = 0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        double ttft_ms = 0.0;
        double prefill_tps = 0.0;
        double decode_tps = 0.0;
        double kv_allocated_mb = 0.0;
        bool cancelled = false;
        int spec_steps = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        double spec_mean_a = 0.0;
        int ext_steps = 0;
        int ext_accepted = 0;
        double ext_mean_a = 0.0;
    } run_res;

    struct GenFinishGuard {
        MobileEngine& eng;
        RunResult& res;
        std::shared_ptr<LoadedModel>& local_lm;
        ~GenFinishGuard() {
            std::shared_ptr<LoadedModel> doomed;
            {
                std::lock_guard<std::mutex> lk(eng.mu);
                if (res.valid) {
                    eng.metrics.last_prompt_tokens = res.prompt_tokens;
                    eng.metrics.last_generated_tokens = res.generated_tokens;
                    eng.metrics.last_prefill_ms = res.prefill_ms;
                    eng.metrics.last_decode_ms = res.decode_ms;
                    eng.metrics.last_ttft_ms = res.ttft_ms;
                    eng.metrics.last_prefill_tps = res.prefill_tps;
                    eng.metrics.last_decode_tps = res.decode_tps;
                    eng.metrics.kv_allocated_mb = res.kv_allocated_mb;
                    eng.metrics.last_cancelled = res.cancelled;
                    eng.metrics.last_spec_steps = res.spec_steps;
                    eng.metrics.last_spec_drafted = res.spec_drafted;
                    eng.metrics.last_spec_accepted = res.spec_accepted;
                    eng.metrics.last_spec_mean_a = res.spec_mean_a;
                    eng.metrics.last_external_draft_steps = res.ext_steps;
                    eng.metrics.last_external_draft_accepted = res.ext_accepted;
                    eng.metrics.last_external_draft_mean_a = res.ext_mean_a;
                    eng.metrics.total_requests += 1;
                    eng.metrics.total_generated_tokens += static_cast<uint64_t>(res.generated_tokens);
                }
                eng.generating.store(false, std::memory_order_release);
                if (eng.clear_drafter_pending.exchange(false, std::memory_order_acq_rel)) {
                    eng.external_drafter = ExternalDrafterConfig{};
                }
                if (eng.unload_pending.exchange(false, std::memory_order_acq_rel)) {
                    doomed = std::move(eng.active_model);
                    eng.loaded.store(false, std::memory_order_release);
                    eng.trim_pending.store(false, std::memory_order_relaxed);
                } else if (eng.trim_pending.exchange(false, std::memory_order_acq_rel) && local_lm && local_lm->model) {
                    local_lm->model->reset_cache(0);
                    eng.metrics.kv_allocated_mb =
                        static_cast<double>(local_lm->model->kv_bytes_allocated()) / (1024.0 * 1024.0);
                }
            }
            // Drop references outside `eng.mu` so model destruction never holds the lock.
            doomed.reset();
            local_lm.reset();
        }
    } guard{eng, run_res, lm};

    const int limit_tokens = (max_tokens > 0) ? max_tokens : 256;

    try {
        auto& model = *lm->model;
        auto& tok = *lm->tok;
        const std::string prompt_str(prompt);

        std::vector<int32_t> ids;
        const bool looks_formatted =
            (prompt_str.rfind("<|", 0) == 0 || prompt_str.rfind("<bos>", 0) == 0 ||
             prompt_str.rfind("<start_of_turn>", 0) == 0);
        if (!looks_formatted) {
            json::Value req;
            req["messages"].type = json::Value::Array;
            json::Value m;
            m["role"] = json::Value{json::Value::String, false, 0, "user"};
            m["content"] = json::Value{json::Value::String, false, 0, prompt_str};
            req["messages"].arr.push_back(std::move(m));
            ids = tok.encode_chat(req);
        }
        if (ids.empty()) {
            ids = tok.encode(prompt_str, /*allow_special=*/true);
        }
        if (ids.empty()) {
            ids.push_back(tok.bos_id >= 0 ? tok.bos_id : 0);
        }

        if ((int)ids.size() >= model.max_seq_len) {
            eng.set_error("prompt token count exceeds max_seq_len");
            return WG_MOBILE_ERR_LOAD;
        }

        model.reset_cache(0);
        if (ext_drafter.reset_fn != nullptr) {
            ext_drafter.reset_fn(ext_drafter.user_data);
        }
        std::mt19937 rng(static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count() ^ 0x9e3779b9u));
        std::vector<float> logits;

        const auto t_start = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        const int prompt_len = static_cast<int>(ids.size());
        bool cancelled = false;

        for (int p = 0; p < prompt_len;) {
            if (eng.cancel_flag.load(std::memory_order_acquire)) {
                cancelled = true;
                break;
            }
            const int therm_cap = ink::mobile_thermal_prefill_chunk(
                model.max_batch_tokens,
                static_cast<ink::MobileThermalState>(eng.thermal_state.load(std::memory_order_acquire)),
                eng.detected_platform);
            const int n = std::min(std::min(model.max_batch_tokens, therm_cap), prompt_len - p);
            const bool is_last_chunk = (p + n >= prompt_len);
            if (is_last_chunk && temp > 0.0f) {
                model.forward_logits(ids.data() + p, n, p, logits, 0);
                next_tok = ink::sample_token(logits, temp, 0.95f, rng, model.cfg.final_logit_softcapping, -1, 0.0f, 40);
            } else {
                next_tok = model.forward_and_greedy(ids.data() + p, n, p, 0);
            }
            if (model.draft_k > 0) model.commit_dspark_context(n, p, 0);
            p += n;
        }
        const auto t_prefill = std::chrono::steady_clock::now();

        Utf8StreamBuffer utf8;
        int generated = 0;
        int pos = prompt_len;
        int spec_steps = 0;
        int spec_drafted = 0;
        int spec_accepted = 0;
        int ext_steps = 0;
        int ext_accepted = 0;
        const bool has_ext_drafter = (ext_drafter.draft_fn != nullptr);
        ink::DraftCostGate ext_gate;
        const int32_t vocab_limit =
            (model.cfg.n_vocab_tokens > 0) ? model.cfg.n_vocab_tokens : model.cfg.vocab_size;
        std::vector<int32_t> context_tokens;
        if (has_ext_drafter) {
            context_tokens.reserve(ids.size() + static_cast<size_t>(limit_tokens) + 1);
            context_tokens.insert(context_tokens.end(), ids.begin(), ids.end());
        }

        auto emit_token = [&](int32_t tid) -> bool {
            if (callback == nullptr) return true;
            std::string piece = tok.decode_token(tid, /*skip_special=*/true);
            std::string ready = utf8.push(piece);
            if (!ready.empty()) {
                if (callback(ready.c_str(), user_data) != 0) {
                    cancelled = true;
                    return false;
                }
            }
            return true;
        };

        if (!cancelled && !tok.is_stop_token(next_tok)) {
            generated = 1;
            if (has_ext_drafter) {
                context_tokens.push_back(next_tok);
            }
            if (emit_token(next_tok)) {
                int32_t drafts[8], verify_in[9], verify_out[9], committed[9];
                while (!cancelled && generated < limit_tokens && pos < model.max_seq_len) {
                    if (eng.cancel_flag.load(std::memory_order_acquire)) {
                        cancelled = true;
                        break;
                    }
                    const int remaining_gen = limit_tokens - generated;
                    const int remaining_ctx = model.max_seq_len - pos - 1;
                    int n_draft = 0;
                    bool used_external = false;
                    const bool ext_wanted = has_ext_drafter && remaining_gen > 0 && remaining_ctx > 0;
                    const bool ext_allowed = ext_wanted && ext_gate.allow(ink::GenericTransformerModel::now_us(), pos);
                    if (ext_allowed) {
                        ext_gate.began_round();
                        const int ext_k = std::min({ext_drafter.draft_k, 7, remaining_gen, remaining_ctx});
                        if (ext_k > 0) {
                            int32_t raw_len = 0;
                            const int rc = ext_drafter.draft_fn(
                                ext_drafter.user_data,
                                context_tokens.data(),
                                static_cast<int32_t>(context_tokens.size()),
                                ext_k,
                                drafts,
                                &raw_len);
                            if (eng.cancel_flag.load(std::memory_order_acquire)) {
                                cancelled = true;
                                break;
                            }
                            if (rc == 0 && raw_len > 0) {
                                const int capped = std::min<int>(raw_len, ext_k);
                                int valid = 0;
                                for (int j = 0; j < capped; ++j) {
                                    if (drafts[j] < 0 || drafts[j] >= vocab_limit) break;
                                    valid = j + 1;
                                }
                                n_draft = valid;
                                used_external = (n_draft > 0);
                            }
                        }
                    }
                    const bool calibrating = ext_wanted && !ext_allowed && ext_gate.calibrating();
                    if (n_draft == 0 && !calibrating && model.draft_k > 0 && model.spec_ngram && remaining_gen > 0 && remaining_ctx > 0) {
                        const int cur_k = std::min({model.draft_k, 7, remaining_gen, remaining_ctx});
                        n_draft = (cur_k > 0) ? model.try_builtin_draft_tokens(next_tok, pos, cur_k, drafts, 0) : 0;
                    }
                    if (n_draft == 0 && ext_wanted && !ext_allowed) ext_gate.began_plain();
                    if (n_draft > 0) {
                        verify_in[0] = next_tok;
                        for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                        int acc = 0;
                        int32_t bonus_tok = 0;
                        if (temp > 0.0f) {
                            const auto sr = model.forward_verify_sampled(
                                verify_in, n_draft + 1, pos, temp, 0.95f, rng, nullptr, 40, nullptr, 0.0f, nullptr, 0);
                            acc = sr.accepted;
                            bonus_tok = sr.next_token;
                        } else {
                            model.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                            for (int j = 0; j < n_draft; ++j) {
                                if (verify_out[j] == drafts[j]) ++acc;
                                else break;
                            }
                            bonus_tok = verify_out[acc];
                        }
                        const int emitted = acc + 1;
                        if (model.draft_k > 0) {
                            model.commit_dspark_context(emitted, pos, 0);
                        }
                        spec_steps += 1;
                        spec_drafted += n_draft;
                        spec_accepted += acc;
                        if (used_external) {
                            ext_steps += 1;
                            ext_accepted += acc;
                        }
                        int32_t committed_len = 0;
                        bool hit_stop = false;
                        for (int j = 0; j < acc; ++j) {
                            if (eng.cancel_flag.load(std::memory_order_acquire)) {
                                cancelled = true;
                                hit_stop = true;
                                break;
                            }
                            if (tok.is_stop_token(drafts[j])) {
                                hit_stop = true;
                                break;
                            }
                            committed[committed_len++] = drafts[j];
                            ++generated;
                            if (!emit_token(drafts[j]) || generated >= limit_tokens) {
                                hit_stop = true;
                                break;
                            }
                        }
                        if (!hit_stop && !cancelled && generated < limit_tokens) {
                            if (eng.cancel_flag.load(std::memory_order_acquire)) {
                                cancelled = true;
                                hit_stop = true;
                            } else {
                                next_tok = bonus_tok;
                                if (tok.is_stop_token(next_tok)) {
                                    hit_stop = true;
                                } else {
                                    committed[committed_len++] = next_tok;
                                    ++generated;
                                    if (!emit_token(next_tok)) hit_stop = true;
                                }
                            }
                        }
                        if (has_ext_drafter && committed_len > 0) {
                            context_tokens.insert(context_tokens.end(), committed, committed + committed_len);
                            if (ext_drafter.sync_fn != nullptr) {
                                ext_drafter.sync_fn(ext_drafter.user_data, committed, committed_len);
                            }
                        }
                        pos += emitted;
                        if (hit_stop) break;
                        continue;
                    }
                    if (temp > 0.0f) {
                        model.forward_logits(&next_tok, 1, pos++, logits, 0);
                        next_tok = ink::sample_token(logits, temp, 0.95f, rng, model.cfg.final_logit_softcapping, -1, 0.0f, 40);
                    } else {
                        next_tok = model.forward_and_greedy(&next_tok, 1, pos++, 0);
                    }
                    if (tok.is_stop_token(next_tok)) break;
                    ++generated;
                    if (has_ext_drafter) {
                        context_tokens.push_back(next_tok);
                        if (ext_drafter.sync_fn != nullptr) {
                            ext_drafter.sync_fn(ext_drafter.user_data, &next_tok, 1);
                        }
                    }
                    if (!emit_token(next_tok)) break;
                }
            }
            if (!cancelled && callback != nullptr) {
                std::string tail = utf8.flush();
                if (!tail.empty()) {
                    if (callback(tail.c_str(), user_data) != 0) {
                        cancelled = true;
                    }
                }
            }
        }

        const auto t_end = std::chrono::steady_clock::now();
        const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill - t_start).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(t_end - t_prefill).count();
        const int decode_steps = std::max(0, generated - 1);

        run_res.valid = true;
        run_res.prompt_tokens = prompt_len;
        run_res.generated_tokens = generated;
        run_res.prefill_ms = prefill_ms;
        run_res.decode_ms = decode_ms;
        run_res.ttft_ms = prefill_ms;
        run_res.prefill_tps = (prefill_ms > 1e-6) ? ((double)prompt_len * 1000.0 / prefill_ms) : 0.0;
        run_res.decode_tps = (decode_steps > 0 && decode_ms > 1e-6) ? ((double)decode_steps * 1000.0 / decode_ms) : 0.0;
        run_res.kv_allocated_mb = static_cast<double>(model.kv_bytes_allocated()) / (1024.0 * 1024.0);
        run_res.cancelled = cancelled;
        run_res.spec_steps = spec_steps;
        run_res.spec_drafted = spec_drafted;
        run_res.spec_accepted = spec_accepted;
        run_res.spec_mean_a = (spec_steps > 0) ? (static_cast<double>(spec_accepted + spec_steps) / static_cast<double>(spec_steps)) : 0.0;
        run_res.ext_steps = ext_steps;
        run_res.ext_accepted = ext_accepted;
        run_res.ext_mean_a = (ext_steps > 0) ? (static_cast<double>(ext_accepted + ext_steps) / static_cast<double>(ext_steps)) : 0.0;
        eng.set_error("");
        return generated;
    } catch (const std::exception& e) {
        eng.set_error(e.what());
        return WG_MOBILE_ERR_RUNTIME;
    } catch (...) {
        eng.set_error("unknown error in wg_mobile_generate");
        return WG_MOBILE_ERR_RUNTIME;
    }
}

WG_MOBILE_API void wg_mobile_cancel(void) {
    warpgrid::mobile::detail::engine().cancel_flag.store(true, std::memory_order_release);
}

WG_MOBILE_API void wg_mobile_unload(void) {
    auto& eng = warpgrid::mobile::detail::engine();
    eng.cancel_flag.store(true, std::memory_order_release);
    std::shared_ptr<warpgrid::mobile::detail::LoadedModel> doomed;
    std::shared_ptr<warpgrid::mobile::detail::MobileServerInstance> active_srv;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (eng.generating.load(std::memory_order_acquire) ||
            eng.loading.load(std::memory_order_acquire) ||
            eng.server_starting.load(std::memory_order_acquire) ||
            eng.server_stopping.load(std::memory_order_acquire) ||
            eng.server_inst != nullptr) {
            eng.unload_pending.store(true, std::memory_order_release);
            eng.loaded.store(false, std::memory_order_release);
            active_srv = eng.server_inst;
        } else {
            doomed = std::move(eng.active_model);
            eng.unload_pending.store(false, std::memory_order_relaxed);
            eng.loaded.store(false, std::memory_order_release);
        }
    }
    if (active_srv) {
        active_srv->request_stop_nonblocking();
        return;
    }
    doomed.reset();
    eng.set_error("");
}

WG_MOBILE_API int wg_mobile_is_loaded(void) {
    return warpgrid::mobile::detail::engine().loaded.load(std::memory_order_acquire) ? 1 : 0;
}

WG_MOBILE_API const char* wg_mobile_hw_info_json(void) {
    static thread_local std::string tl_hw;
    tl_hw = warpgrid::mobile::detail::engine().build_hw_info_json();
    return tl_hw.c_str();
}

WG_MOBILE_API const char* wg_mobile_metrics_json(void) {
    static thread_local std::string tl_metrics;
    tl_metrics = warpgrid::mobile::detail::engine().build_metrics_json();
    return tl_metrics.c_str();
}

WG_MOBILE_API const char* wg_mobile_last_error(void) {
    static thread_local std::string tl_err;
    tl_err = warpgrid::mobile::detail::engine().get_error_copy();
    return tl_err.c_str();
}

WG_MOBILE_API int wg_mobile_set_spec_ngram(int enabled, int draft_k) {
    auto& eng = warpgrid::mobile::detail::engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    if (eng.generating.load(std::memory_order_acquire) || eng.loading.load(std::memory_order_acquire)) {
        eng.set_error("cannot change spec_ngram while generation or load is in progress");
        return WG_MOBILE_ERR_BUSY;
    }
    const bool en = (enabled != 0);
    const int k = (draft_k <= 0) ? 5 : std::clamp(draft_k, 1, 7);
    eng.spec_ngram_enabled = en;
    eng.spec_draft_k = k;
    if (eng.active_model && eng.active_model->model) {
        eng.active_model->model->spec_ngram = en;
        warpgrid::mobile::detail::sync_model_external_drafter(
            *eng.active_model->model, eng.external_drafter, en, k);
    }
    eng.set_error("");
    return WG_MOBILE_OK;
}

WG_MOBILE_API int wg_mobile_get_spec_ngram(int* out_draft_k) {
    auto& eng = warpgrid::mobile::detail::engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    if (out_draft_k) *out_draft_k = eng.spec_draft_k;
    return eng.spec_ngram_enabled ? 1 : 0;
}

WG_MOBILE_API int wg_mobile_set_external_drafter(wg_mobile_draft_fn draft_fn,
                                                 wg_mobile_draft_sync_fn sync_fn,
                                                 wg_mobile_draft_reset_fn reset_fn,
                                                 void* user_data,
                                                 int draft_k) {
    auto& eng = warpgrid::mobile::detail::engine();
    if (!draft_fn) {
        eng.set_error("draft_fn is null");
        return WG_MOBILE_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lk(eng.mu);
    if (eng.generating.load(std::memory_order_acquire) || eng.loading.load(std::memory_order_acquire)) {
        eng.set_error("cannot change external drafter while generation or load is in progress");
        return WG_MOBILE_ERR_BUSY;
    }
    const int k = (draft_k <= 0) ? 4 : std::clamp(draft_k, 1, 7);
    eng.clear_drafter_pending.store(false, std::memory_order_relaxed);
    eng.external_drafter.draft_fn = draft_fn;
    eng.external_drafter.sync_fn = sync_fn;
    eng.external_drafter.reset_fn = reset_fn;
    eng.external_drafter.user_data = user_data;
    eng.external_drafter.draft_k = k;
    if (eng.active_model && eng.active_model->model) {
        warpgrid::mobile::detail::sync_model_external_drafter(
            *eng.active_model->model, eng.external_drafter, eng.spec_ngram_enabled, eng.spec_draft_k);
    }
    eng.set_error("");
    return WG_MOBILE_OK;
}

WG_MOBILE_API int wg_mobile_clear_external_drafter(void) {
    auto& eng = warpgrid::mobile::detail::engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    if (eng.generating.load(std::memory_order_acquire) || eng.loading.load(std::memory_order_acquire)) {
        eng.set_error("cannot clear external drafter while generation or load is in progress");
        return WG_MOBILE_ERR_BUSY;
    }
    eng.clear_drafter_pending.store(false, std::memory_order_relaxed);
    eng.external_drafter = warpgrid::mobile::detail::ExternalDrafterConfig{};
    if (eng.active_model && eng.active_model->model) {
        warpgrid::mobile::detail::sync_model_external_drafter(
            *eng.active_model->model, eng.external_drafter, eng.spec_ngram_enabled, eng.spec_draft_k);
    }
    eng.set_error("");
    return WG_MOBILE_OK;
}

WG_MOBILE_API int wg_mobile_tokenize_draft_text(const char* text,
                                                int32_t* out_tokens,
                                                int32_t max_tokens) {
    auto& eng = warpgrid::mobile::detail::engine();
    if (!text || max_tokens < 0 || (max_tokens > 0 && !out_tokens)) {
        eng.set_error("invalid arguments to wg_mobile_tokenize_draft_text");
        return WG_MOBILE_ERR_INVALID;
    }
    std::shared_ptr<warpgrid::mobile::detail::LoadedModel> lm;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (!eng.active_model || eng.unload_pending.load(std::memory_order_acquire)) {
            eng.set_error("no model loaded");
            return WG_MOBILE_ERR_INVALID;
        }
        lm = eng.active_model;
    }
    if (!lm || !lm->tok) {
        eng.set_error("no tokenizer loaded");
        return WG_MOBILE_ERR_INVALID;
    }
    if (text[0] == '\0' || max_tokens == 0) {
        return 0;
    }
    try {
        const std::vector<int32_t> ids = lm->tok->encode(std::string(text), true);
        const int32_t n = std::min<int32_t>(static_cast<int32_t>(ids.size()), max_tokens);
        if (n > 0) {
            std::memcpy(out_tokens, ids.data(), static_cast<size_t>(n) * sizeof(int32_t));
        }
        return static_cast<int>(n);
    } catch (const std::exception& e) {
        eng.set_error(e.what());
        return WG_MOBILE_ERR_RUNTIME;
    } catch (...) {
        eng.set_error("unknown error in wg_mobile_tokenize_draft_text");
        return WG_MOBILE_ERR_RUNTIME;
    }
}

WG_MOBILE_API int wg_mobile_detokenize_tokens(const int32_t* tokens,
                                              int32_t len,
                                              char* out_buf,
                                              int32_t max_bytes) {
    auto& eng = warpgrid::mobile::detail::engine();
    if (len < 0 || (len > 0 && !tokens) || max_bytes <= 0 || !out_buf) {
        eng.set_error("invalid arguments to wg_mobile_detokenize_tokens");
        return WG_MOBILE_ERR_INVALID;
    }
    out_buf[0] = '\0';
    if (len == 0) {
        return 0;
    }
    std::shared_ptr<warpgrid::mobile::detail::LoadedModel> lm;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (!eng.active_model || eng.unload_pending.load(std::memory_order_acquire)) {
            eng.set_error("no model loaded");
            return WG_MOBILE_ERR_INVALID;
        }
        lm = eng.active_model;
    }
    if (!lm || !lm->tok) {
        eng.set_error("no tokenizer loaded");
        return WG_MOBILE_ERR_INVALID;
    }
    try {
        warpgrid::mobile::detail::Utf8StreamBuffer utf8;
        std::string out;
        out.reserve(static_cast<size_t>(len) * 4);
        for (int32_t i = 0; i < len; ++i) {
            if (i == 0 && lm->tok->bos_id >= 0 && tokens[i] == lm->tok->bos_id) continue;
            out += utf8.push(lm->tok->decode_token(tokens[i], false));
            if (static_cast<int32_t>(out.size()) >= max_bytes - 1) break;
        }
        out += utf8.flush();
        const int32_t copy_n = std::min<int32_t>(static_cast<int32_t>(out.size()), max_bytes - 1);
        if (copy_n > 0) {
            std::memcpy(out_buf, out.data(), static_cast<size_t>(copy_n));
        }
        out_buf[copy_n] = '\0';
        return static_cast<int>(copy_n);
    } catch (const std::exception& e) {
        eng.set_error(e.what());
        return WG_MOBILE_ERR_RUNTIME;
    } catch (...) {
        eng.set_error("unknown error in wg_mobile_detokenize_tokens");
        return WG_MOBILE_ERR_RUNTIME;
    }
}

WG_MOBILE_API int wg_mobile_server_start(const char* bind_host,
                                         int port,
                                         const char* api_key,
                                         int max_slots) {
    using namespace warpgrid::mobile::detail;
    auto& eng = engine();

    if (port < 0 || port > 65535) {
        eng.set_error("port must be in range 0..65535");
        return WG_MOBILE_ERR_INVALID;
    }
    if (max_slots < 0) {
        eng.set_error("max_slots must be >= 0");
        return WG_MOBILE_ERR_INVALID;
    }

    const std::string host = (bind_host && bind_host[0] != '\0') ? std::string(bind_host) : std::string("127.0.0.1");
    if (!is_valid_bind_host(host)) {
        eng.set_error("invalid bind_host");
        return WG_MOBILE_ERR_INVALID;
    }

    const bool loopback = is_loopback_bind_host(host);
    std::string trimmed_key;
    std::string key_err;
    if (!validate_server_api_key(api_key, loopback, trimmed_key, key_err)) {
        eng.set_error(key_err);
        return WG_MOBILE_ERR_INVALID;
    }

    std::lock_guard<std::mutex> lifecycle_lk(eng.server_lifecycle_mu);
    eng.reap_retired_servers();

    std::shared_ptr<LoadedModel> lm;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (eng.server_inst != nullptr ||
            eng.server_starting.load(std::memory_order_acquire) ||
            eng.server_stopping.load(std::memory_order_acquire)) {
            eng.set_error("embedded server is already running");
            return WG_MOBILE_ERR_BUSY;
        }
        if (eng.generating.load(std::memory_order_acquire) || eng.loading.load(std::memory_order_acquire)) {
            eng.set_error("cannot start server while generation or model load is in progress");
            return WG_MOBILE_ERR_BUSY;
        }
        if (!eng.active_model || eng.unload_pending.load(std::memory_order_acquire)) {
            eng.set_error("no model loaded");
            return WG_MOBILE_ERR_INVALID;
        }
        lm = eng.active_model;
        eng.server_starting.store(true, std::memory_order_release);
    }

    struct StartGuard {
        MobileEngine& e;
        ~StartGuard() {
            std::shared_ptr<LoadedModel> doomed;
            {
                std::lock_guard<std::mutex> lk(e.mu);
                e.server_starting.store(false, std::memory_order_release);
                if (e.server_inst == nullptr &&
                    !e.generating.load(std::memory_order_acquire) &&
                    !e.loading.load(std::memory_order_acquire) &&
                    !e.server_stopping.load(std::memory_order_acquire) &&
                    e.unload_pending.exchange(false, std::memory_order_acq_rel)) {
                    doomed = std::move(e.active_model);
                    e.loaded.store(false, std::memory_order_release);
                }
            }
            doomed.reset();
        }
    } start_guard{eng};

    struct StartSync {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        int bound_port = 0;
        std::string error;
    };

    try {
        auto inst = std::make_shared<MobileServerInstance>();
        inst->model_ref = lm;
        inst->bind_host = host;
        inst->model_id = resolve_mobile_model_id(*lm);
        inst->auth_required = !trimmed_key.empty();

        const int eff_slots = (max_slots > 0) ? std::clamp(max_slots, 1, 16) : 1;
        lm->model->resize_slots(eff_slots);

        inst->server = std::make_unique<ink::OpenAIServer<ink::GenericTransformerModel>>(
            *lm->model, *lm->tok, inst->model_id, port, std::string(), trimmed_key);
        inst->server->set_bind_host(host);
        inst->server->set_install_sigpipe_ignore(false);
        inst->server->set_max_connections(std::clamp(eff_slots * 8, 8, 64));
        const int init_therm_cap = ink::mobile_thermal_prefill_chunk(
            lm->model->max_batch_tokens,
            static_cast<ink::MobileThermalState>(eng.thermal_state.load(std::memory_order_acquire)),
            eng.detected_platform);
        inst->server->set_dynamic_prefill_chunk_cap(init_therm_cap);

        auto sync = std::make_shared<StartSync>();
        std::weak_ptr<MobileServerInstance> weak_inst = inst;
        inst->server->set_on_listening_callback([&eng, weak_inst, sync](int actual_port) {
            bool cancel = false;
            {
                std::lock_guard<std::mutex> lk(eng.mu);
                cancel = eng.unload_pending.load(std::memory_order_acquire);
            }
            if (cancel) {
                if (auto locked = weak_inst.lock()) {
                    locked->request_stop_nonblocking();
                }
            }
            std::lock_guard<std::mutex> lk(sync->mu);
            if (!sync->done) {
                if (cancel) {
                    sync->error = "server start cancelled by unload";
                } else {
                    sync->bound_port = actual_port;
                }
                sync->done = true;
                sync->cv.notify_all();
            }
        });

        inst->thread = std::thread([&eng, inst, sync]() {
            try {
                inst->server->run();
            } catch (const std::exception& e) {
                bool post_start = false;
                {
                    std::lock_guard<std::mutex> lk(sync->mu);
                    if (!sync->done) {
                        sync->error = e.what();
                        sync->done = true;
                        sync->cv.notify_all();
                    } else {
                        post_start = true;
                    }
                }
                if (post_start) {
                    eng.set_error(e.what());
                }
            } catch (...) {
                bool post_start = false;
                {
                    std::lock_guard<std::mutex> lk(sync->mu);
                    if (!sync->done) {
                        sync->error = "unknown error in embedded OpenAI server";
                        sync->done = true;
                        sync->cv.notify_all();
                    } else {
                        post_start = true;
                    }
                }
                if (post_start) {
                    eng.set_error("unknown error in embedded OpenAI server");
                }
            }
            {
                std::lock_guard<std::mutex> lk(sync->mu);
                if (!sync->done) {
                    sync->error = "embedded OpenAI server exited before listening";
                    sync->done = true;
                    sync->cv.notify_all();
                }
            }
            inst->running.store(false, std::memory_order_release);
            std::unique_ptr<ink::OpenAIServer<ink::GenericTransformerModel>> doomed_srv;
            std::shared_ptr<LoadedModel> doomed_lm;
            {
                std::lock_guard<std::mutex> lk(inst->srv_mu);
                doomed_srv = std::move(inst->server);
            }
            doomed_srv.reset();
            {
                std::lock_guard<std::mutex> lk(inst->srv_mu);
                doomed_lm = std::move(inst->model_ref);
            }
            double post_kv_mb = 0.0;
            bool have_post_kv = false;
            if (doomed_lm && doomed_lm->model) {
                for (int s = 0; s < doomed_lm->model->max_slots; ++s) {
                    doomed_lm->model->clear_slot_block_table(s);
                }
                post_kv_mb = static_cast<double>(doomed_lm->model->kv_bytes_allocated()) / (1024.0 * 1024.0);
                have_post_kv = true;
            }
            std::shared_ptr<LoadedModel> doomed_active;
            {
                std::lock_guard<std::mutex> lk(eng.mu);
                if (have_post_kv && eng.active_model == doomed_lm) {
                    eng.metrics.kv_allocated_mb = post_kv_mb;
                }
                inst->exited.store(true, std::memory_order_release);
                if (eng.server_inst == inst) {
                    eng.retired_servers.push_back(std::move(eng.server_inst));
                }
                if (!eng.generating.load(std::memory_order_acquire) &&
                    !eng.loading.load(std::memory_order_acquire) &&
                    !eng.server_starting.load(std::memory_order_acquire) &&
                    !eng.server_stopping.load(std::memory_order_acquire) &&
                    eng.unload_pending.exchange(false, std::memory_order_acq_rel)) {
                    doomed_active = std::move(eng.active_model);
                    eng.loaded.store(false, std::memory_order_release);
                }
            }
            doomed_active.reset();
            doomed_lm.reset();
        });

        {
            std::unique_lock<std::mutex> lk(sync->mu);
            sync->cv.wait(lk, [&]() { return sync->done; });
        }

        if (!sync->error.empty()) {
            inst->stop_and_join();
            eng.set_error(sync->error);
            return WG_MOBILE_ERR_RUNTIME;
        }

        inst->port = sync->bound_port;
        bool cancelled_by_unload = false;
        bool exited_early = false;
        {
            std::lock_guard<std::mutex> lk(eng.mu);
            if (inst->exited.load(std::memory_order_acquire)) {
                exited_early = true;
            } else if (eng.unload_pending.load(std::memory_order_acquire)) {
                cancelled_by_unload = true;
            } else {
                inst->running.store(true, std::memory_order_release);
                const int reconciled_cap = ink::mobile_thermal_prefill_chunk(
                    lm->model->max_batch_tokens,
                    static_cast<ink::MobileThermalState>(eng.thermal_state.load(std::memory_order_acquire)),
                    eng.detected_platform);
                inst->set_thermal_chunk_cap(reconciled_cap);
                eng.server_inst = std::move(inst);
            }
        }
        if (exited_early) {
            inst->stop_and_join();
            if (eng.get_error_copy().empty()) {
                eng.set_error("embedded OpenAI server exited during startup");
            }
            return WG_MOBILE_ERR_RUNTIME;
        }
        if (cancelled_by_unload) {
            inst->stop_and_join();
            eng.set_error("server start cancelled by unload");
            return WG_MOBILE_ERR_RUNTIME;
        }
        eng.set_error("");
        WG_MOBILE_LOGI("Embedded OpenAI server listening on %s:%d (auth=%s)",
                       host.c_str(), sync->bound_port, trimmed_key.empty() ? "OFF" : "ON");
        return WG_MOBILE_OK;
    } catch (const std::exception& e) {
        eng.set_error(e.what());
        return WG_MOBILE_ERR_RUNTIME;
    } catch (...) {
        eng.set_error("unknown error in wg_mobile_server_start");
        return WG_MOBILE_ERR_RUNTIME;
    }
}

WG_MOBILE_API void wg_mobile_server_stop(void) {
    using namespace warpgrid::mobile::detail;
    auto& eng = engine();
    std::lock_guard<std::mutex> lifecycle_lk(eng.server_lifecycle_mu);
    std::shared_ptr<MobileServerInstance> inst;
    std::vector<std::shared_ptr<MobileServerInstance>> retired;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        if (eng.server_inst == nullptr && eng.retired_servers.empty()) {
            return;
        }
        eng.server_stopping.store(true, std::memory_order_release);
        inst = std::move(eng.server_inst);
        retired.swap(eng.retired_servers);
    }
    struct StopGuard {
        MobileEngine& e;
        ~StopGuard() {
            std::shared_ptr<LoadedModel> doomed;
            {
                std::lock_guard<std::mutex> lk(e.mu);
                e.server_stopping.store(false, std::memory_order_release);
                if (!e.generating.load(std::memory_order_acquire) &&
                    !e.loading.load(std::memory_order_acquire) &&
                    !e.server_starting.load(std::memory_order_acquire) &&
                    e.unload_pending.exchange(false, std::memory_order_acq_rel)) {
                    doomed = std::move(e.active_model);
                    e.loaded.store(false, std::memory_order_release);
                }
            }
            doomed.reset();
        }
    } stop_guard{eng};
    if (inst) {
        inst->stop_and_join();
    }
    for (auto& r : retired) {
        if (r) r->stop_and_join();
    }
}

WG_MOBILE_API int wg_mobile_server_is_running(void) {
    using namespace warpgrid::mobile::detail;
    auto& eng = engine();
    std::shared_ptr<MobileServerInstance> inst;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        inst = eng.server_inst;
    }
    return (inst != nullptr && inst->running.load(std::memory_order_acquire)) ? 1 : 0;
}

WG_MOBILE_API const char* wg_mobile_server_status_json(void) {
    static thread_local std::string tl_server_status;
    tl_server_status = warpgrid::mobile::detail::engine().build_server_status_json();
    return tl_server_status.c_str();
}

}  // extern "C"

namespace warpgrid::mobile::detail {

inline int apply_mobile_pressure(ink::MobileMemoryPressure p, bool from_ios_warning) {
    auto& eng = engine();
    const auto prev = static_cast<ink::MobileMemoryPressure>(
        eng.memory_pressure.load(std::memory_order_acquire));
    const ink::MobileMemoryPressure eff_p =
        (prev == ink::MobileMemoryPressure::Critical &&
         p != ink::MobileMemoryPressure::Normal)
            ? ink::MobileMemoryPressure::Critical
            : p;
    eng.memory_pressure.store(static_cast<int>(eff_p), std::memory_order_release);
    eng.pressure_from_ios_warning.store(from_ios_warning && eff_p == ink::MobileMemoryPressure::Critical,
                                        std::memory_order_release);
    ink::MobilePressureAction act = ink::mobile_pressure_action(eff_p);
    if (act == ink::MobilePressureAction::EvictColdExperts) {
        act = ink::MobilePressureAction::None;
    }
    if (act == ink::MobilePressureAction::UnloadModel) {
        wg_mobile_unload();
    } else if (act == ink::MobilePressureAction::ShrinkKvCache) {
        std::shared_ptr<MobileServerInstance> srv_to_trim;
        {
            std::lock_guard<std::mutex> lk(eng.mu);
            if (eng.server_inst != nullptr) {
                srv_to_trim = eng.server_inst;
            } else if (eng.generating.load(std::memory_order_acquire) ||
                       eng.server_starting.load(std::memory_order_acquire) ||
                       eng.server_stopping.load(std::memory_order_acquire)) {
                eng.trim_pending.store(true, std::memory_order_release);
            } else if (eng.active_model && eng.active_model->model) {
                eng.active_model->model->reset_cache(0);
                eng.metrics.kv_allocated_mb =
                    static_cast<double>(eng.active_model->model->kv_bytes_allocated()) / (1024.0 * 1024.0);
            }
        }
        if (srv_to_trim) {
            srv_to_trim->request_kv_trim_nonblocking();
        }
    }
    return static_cast<int>(act);
}

}  // namespace warpgrid::mobile::detail

extern "C" {

WG_MOBILE_API int wg_mobile_on_memory_pressure(int trim_level) {
    return warpgrid::mobile::detail::apply_mobile_pressure(
        ink::mobile_pressure_from_android_trim(trim_level), false);
}

WG_MOBILE_API int wg_mobile_on_ios_memory_warning(void) {
    const ink::MobileMemoryProbe probe = ink::probe_mobile_memory_budget();
    const uint64_t avail = probe.probe_ok ? probe.available_bytes : 0ull;
    return warpgrid::mobile::detail::apply_mobile_pressure(
        ink::mobile_pressure_from_ios_memory_warning(avail, probe.process_rss_bytes), true);
}

WG_MOBILE_API void wg_mobile_clear_memory_pressure(void) {
    auto& eng = warpgrid::mobile::detail::engine();
    eng.memory_pressure.store(static_cast<int>(ink::MobileMemoryPressure::Normal), std::memory_order_release);
    eng.pressure_from_ios_warning.store(false, std::memory_order_release);
}

WG_MOBILE_API void wg_mobile_set_thermal_state(int android_thermal_status) {
    auto& eng = warpgrid::mobile::detail::engine();
    const ink::MobileThermalState st = ink::mobile_thermal_from_android_status(android_thermal_status);
    eng.thermal_state.store(static_cast<int>(st), std::memory_order_release);
    std::shared_ptr<warpgrid::mobile::detail::MobileServerInstance> srv;
    int base_chunk = 256;
    {
        std::lock_guard<std::mutex> lk(eng.mu);
        srv = eng.server_inst;
        if (eng.active_model && eng.active_model->model) {
            base_chunk = eng.active_model->model->max_batch_tokens;
        }
    }
    if (srv) {
        srv->set_thermal_chunk_cap(ink::mobile_thermal_prefill_chunk(base_chunk, st, eng.detected_platform));
    }
}

WG_MOBILE_API void wg_mobile_set_memory_budget_override(uint64_t budget_bytes) {
    warpgrid::mobile::detail::engine().budget_override_bytes.store(budget_bytes, std::memory_order_release);
}

WG_MOBILE_API void wg_mobile_set_kv_spill_dir(const char* dir_path, double max_gb) {
    auto& eng = warpgrid::mobile::detail::engine();
    std::lock_guard<std::mutex> lk(eng.mu);
    eng.kv_spill_dir = (dir_path && dir_path[0]) ? std::string(dir_path) : std::string();
    eng.kv_spill_max_gb = (max_gb > 0.0) ? max_gb : 0.0;
}

WG_MOBILE_API const char* wg_mobile_probe_litert_npu(const char* runtime_lib_path,
                                                     const char* dispatch_dir) {
    static thread_local std::string tl_npu;
    warpgrid::android_npu::LiteRtProbeConfig cfg;
    if (runtime_lib_path && runtime_lib_path[0] != '\0') cfg.runtime_lib_path = runtime_lib_path;
    if (dispatch_dir && dispatch_dir[0] != '\0') cfg.dispatch_library_dir = dispatch_dir;
    warpgrid::android_npu::LiteRtNpuRuntime rt;
    (void)rt.probe(cfg);
    tl_npu = rt.status_json();
    return tl_npu.c_str();
}

}  // extern "C"

#endif  // defined(__cplusplus) && defined(WARPGRID_MOBILE_API_IMPLEMENTATION)
