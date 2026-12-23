#pragma once
// Opt-in dlopen LiteRT CompiledModel C ABI loader for Android NPU/TPU prefill offload.
// Zero static SDK dependencies: probes libLiteRtRuntimeCApi.so and vendor dispatch libraries
// (Google Pixel Tensor G5/G6 TPU, Qualcomm QNN, MediaTek NeuroPilot) at runtime, falling back
// cleanly to Vulkan/NEON when unavailable.

#include "../plugin_loader.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace warpgrid::android_npu {

enum class LiteRtDispatchVendor : int {
    None = 0,
    GoogleTensorTpu = 1,
    QualcommQnn = 2,
    MediaTekNeuroPilot = 3,
};

inline const char* litert_vendor_name(LiteRtDispatchVendor v) {
    switch (v) {
        case LiteRtDispatchVendor::GoogleTensorTpu: return "google_tensor_tpu";
        case LiteRtDispatchVendor::QualcommQnn: return "qualcomm_qnn";
        case LiteRtDispatchVendor::MediaTekNeuroPilot: return "mediatek_neuropilot";
        default: return "none";
    }
}

using LiteRtStatus = int32_t;
constexpr LiteRtStatus kLiteRtStatusOk = 0;

struct LiteRtEnvironmentOpaque;
struct LiteRtModelOpaque;
struct LiteRtCompiledModelOpaque;
struct LiteRtTensorBufferOpaque;

using LiteRtEnvironment = LiteRtEnvironmentOpaque*;
using LiteRtModel = LiteRtModelOpaque*;
using LiteRtCompiledModel = LiteRtCompiledModelOpaque*;
using LiteRtTensorBuffer = LiteRtTensorBufferOpaque*;

enum LiteRtAnyType : int32_t {
    kLiteRtAnyTypeNone = 0,
    kLiteRtAnyTypeBool = 1,
    kLiteRtAnyTypeInt = 2,
    kLiteRtAnyTypeReal = 3,
    kLiteRtAnyTypeString = 8,
    kLiteRtAnyTypeVoidPtr = 9,
};

struct LiteRtAny {
    LiteRtAnyType type = kLiteRtAnyTypeNone;
    union {
        bool bool_value;
        int64_t int_value;
        double real_value;
        const char* str_value;
        const void* ptr_value;
    };
};

struct LiteRtEnvOption {
    int32_t tag = 0;
    LiteRtAny value{};
};

// Matches LiteRT kLiteRtEnvOptionTagDispatchLibraryDir.
constexpr int32_t kLiteRtEnvOptionTagDispatchLibraryDir = 1;

using LiteRtCreateEnvironmentFn = LiteRtStatus (*)(int32_t num_options,
                                                   const LiteRtEnvOption* options,
                                                   LiteRtEnvironment* env_out);
using LiteRtDestroyEnvironmentFn = void (*)(LiteRtEnvironment env);
using LiteRtCreateCompiledModelFn = LiteRtStatus (*)(LiteRtEnvironment env,
                                                     LiteRtModel model,
                                                     void* compilation_options,
                                                     LiteRtCompiledModel* compiled_out);
using LiteRtDestroyCompiledModelFn = void (*)(LiteRtCompiledModel compiled);
using LiteRtRunCompiledModelFn = LiteRtStatus (*)(LiteRtCompiledModel compiled,
                                                  size_t signature_index,
                                                  size_t num_inputs,
                                                  LiteRtTensorBuffer* inputs,
                                                  size_t num_outputs,
                                                  LiteRtTensorBuffer* outputs);
using LiteRtCreateTensorBufferFromAhwbFn = LiteRtStatus (*)(LiteRtEnvironment env,
                                                            const void* tensor_type,
                                                            void* ahwb_handle,
                                                            size_t ahwb_offset,
                                                            LiteRtTensorBuffer* buffer_out);
using LiteRtDestroyTensorBufferFn = void (*)(LiteRtTensorBuffer buffer);

struct LiteRtProbeConfig {
    std::string runtime_lib_path = "libLiteRtRuntimeCApi.so";
    std::string dispatch_library_dir = "/vendor/lib64";
    std::string plugin_lib_path;
    std::string plugin_config;
    uint64_t mem_budget_bytes = 0;
    int min_prefill_tokens = 32;
};

struct LiteRtProbeResult {
    bool available = false;
    bool tpu_hardware_detected = false;
    bool using_c99_plugin = false;
    bool ahwb_zero_copy = false;
    LiteRtDispatchVendor vendor = LiteRtDispatchVendor::None;
    std::string runtime_lib_loaded;
    std::string dispatch_lib_found;
    std::string fallback_backend = "vulkan_or_neon";
    std::string fallback_reason;
};

inline LiteRtDispatchVendor detect_dispatch_vendor_in_dir(const std::string& dir,
                                                          std::string* matched_file_out = nullptr) {
    if (matched_file_out) matched_file_out->clear();
    if (dir.empty()) return LiteRtDispatchVendor::None;

    std::error_code ec;
    const std::filesystem::path base(dir);
    if (!std::filesystem::is_directory(base, ec) || ec) {
        return LiteRtDispatchVendor::None;
    }

    struct Candidate {
        const char* filename;
        LiteRtDispatchVendor vendor;
    };
    static constexpr Candidate kCandidates[] = {
        {"libLiteRtDispatch_GoogleTensor.so", LiteRtDispatchVendor::GoogleTensorTpu},
        {"libedgetpu_litert.so", LiteRtDispatchVendor::GoogleTensorTpu},
        {"libedgetpu_litert_dispatch.so", LiteRtDispatchVendor::GoogleTensorTpu},
        {"libLiteRtDispatch_Qualcomm.so", LiteRtDispatchVendor::QualcommQnn},
        {"libQnnHtp.so", LiteRtDispatchVendor::QualcommQnn},
        {"libLiteRtDispatch_MediaTek.so", LiteRtDispatchVendor::MediaTekNeuroPilot},
        {"libneuron_adapter.so", LiteRtDispatchVendor::MediaTekNeuroPilot},
    };

    for (const auto& c : kCandidates) {
        const auto p = base / c.filename;
        if (std::filesystem::is_regular_file(p, ec) && !ec) {
            if (matched_file_out) *matched_file_out = p.string();
            return c.vendor;
        }
        ec.clear();
    }
    return LiteRtDispatchVendor::None;
}

class LiteRtNpuRuntime {
public:
    LiteRtNpuRuntime() = default;
    ~LiteRtNpuRuntime() { shutdown(); }
    LiteRtNpuRuntime(const LiteRtNpuRuntime&) = delete;
    LiteRtNpuRuntime& operator=(const LiteRtNpuRuntime&) = delete;

    LiteRtProbeResult probe(const LiteRtProbeConfig& cfg) {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_unlocked();

        min_prefill_tokens_ = cfg.min_prefill_tokens > 0 ? cfg.min_prefill_tokens : 32;
        dispatch_dir_ = cfg.dispatch_library_dir;

        LiteRtProbeResult res;
        res.vendor = detect_dispatch_vendor_in_dir(cfg.dispatch_library_dir, &res.dispatch_lib_found);

        // Optional path: WarpGrid C99 AcceleratorPlugin (src/plugin_loader.hpp)
        if (!cfg.plugin_lib_path.empty()) {
            try {
                c99_plugin_.load(cfg.plugin_lib_path, cfg.plugin_config, cfg.mem_budget_bytes);
                if (c99_plugin_.ready() && c99_plugin_.supports_prefill()) {
                    res.available = true;
                    res.using_c99_plugin = true;
                    res.runtime_lib_loaded = cfg.plugin_lib_path;
                    res.fallback_backend = "none";
                    last_probe_ = res;
                    return res;
                }
                c99_plugin_.close();
            } catch (const std::exception& e) {
                res.fallback_reason = std::string("c99 plugin load failed: ") + e.what();
                c99_plugin_.close();
            }
        }

        if (cfg.runtime_lib_path.empty()) {
            res.fallback_reason = "empty runtime_lib_path";
            last_probe_ = res;
            return res;
        }

#ifdef _WIN32
        res.fallback_reason = "LiteRT Android NPU runtime is not supported on Windows host";
        last_probe_ = res;
        return res;
#else

        void* h = ::dlopen(cfg.runtime_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            const char* err = ::dlerror();
            // On Pixel Tensor G5/G6 (Android 16/17), /vendor/lib64/libedgetpu_litert.so is a
            // public vendor library exporting Google's Tachyon Hardware Runtime (thr*) and
            // EdgeTpuCompiler*. Probe it directly so the app accurately surfaces Tensor TPU presence.
            if (res.vendor == LiteRtDispatchVendor::GoogleTensorTpu) {
                const char* edge_candidates[] = {
                    res.dispatch_lib_found.empty() ? nullptr : res.dispatch_lib_found.c_str(),
                    "libedgetpu_litert.so",
                };
                for (const char* cand : edge_candidates) {
                    if (!cand || !cand[0]) continue;
                    void* eh = ::dlopen(cand, RTLD_NOW | RTLD_LOCAL);
                    if (eh) {
                        const bool has_compiler = (::dlsym(eh, "EdgeTpuCompilerCreate") != nullptr);
                        const bool has_thr = (::dlsym(eh, "thrInitialize") != nullptr);
                        ::dlclose(eh);
                        if (has_compiler || has_thr) {
                            res.tpu_hardware_detected = true;
                            res.runtime_lib_loaded = cand;
                            res.fallback_backend = "neon_i8mm";
                            res.fallback_reason =
                                "Google Tensor EdgeTPU runtime (libedgetpu_litert.so) detected; "
                                "GGUF models execute on ARM-NEON-I8MM CPU (LiteRT .tflite/.litertlm "
                                "TPU dispatch activates when libLiteRtRuntimeCApi.so is bundled)";
                            last_probe_ = res;
                            return res;
                        }
                    }
                }
            }
            res.fallback_reason = std::string("dlopen failed for '") + cfg.runtime_lib_path +
                                  "': " + (err ? err : "not found");
            last_probe_ = res;
            return res;
        }

        auto sym_create_env = reinterpret_cast<LiteRtCreateEnvironmentFn>(::dlsym(h, "LiteRtCreateEnvironment"));
        auto sym_destroy_env = reinterpret_cast<LiteRtDestroyEnvironmentFn>(::dlsym(h, "LiteRtDestroyEnvironment"));
        auto sym_create_cm = reinterpret_cast<LiteRtCreateCompiledModelFn>(::dlsym(h, "LiteRtCreateCompiledModel"));
        auto sym_destroy_cm = reinterpret_cast<LiteRtDestroyCompiledModelFn>(::dlsym(h, "LiteRtDestroyCompiledModel"));
        auto sym_run_cm = reinterpret_cast<LiteRtRunCompiledModelFn>(::dlsym(h, "LiteRtRunCompiledModel"));

        if (!sym_create_env || !sym_destroy_env || !sym_create_cm || !sym_destroy_cm || !sym_run_cm) {
            ::dlclose(h);
            res.fallback_reason = "missing required LiteRT CompiledModel C ABI symbols";
            last_probe_ = res;
            return res;
        }

        auto sym_create_ahwb = reinterpret_cast<LiteRtCreateTensorBufferFromAhwbFn>(
            ::dlsym(h, "LiteRtCreateTensorBufferFromAhwb"));
        auto sym_destroy_tb = reinterpret_cast<LiteRtDestroyTensorBufferFn>(
            ::dlsym(h, "LiteRtDestroyTensorBuffer"));

        LiteRtEnvOption opt{};
        opt.tag = kLiteRtEnvOptionTagDispatchLibraryDir;
        opt.value.type = kLiteRtAnyTypeString;
        opt.value.str_value = cfg.dispatch_library_dir.empty() ? nullptr : cfg.dispatch_library_dir.c_str();
        const int32_t num_opts = opt.value.str_value ? 1 : 0;

        if (res.vendor == LiteRtDispatchVendor::None) {
            ::dlclose(h);
            res.fallback_reason = "no vendor NPU/TPU dispatch library found in dispatch_library_dir";
            last_probe_ = res;
            return res;
        }

        LiteRtEnvironment env = nullptr;
        const LiteRtStatus st = sym_create_env(num_opts, num_opts ? &opt : nullptr, &env);
        if (st != kLiteRtStatusOk || env == nullptr) {
            ::dlclose(h);
            res.fallback_reason = "LiteRtCreateEnvironment failed with status " + std::to_string(st);
            last_probe_ = res;
            return res;
        }

        handle_ = h;
        env_ = env;
        fn_create_env_ = sym_create_env;
        fn_destroy_env_ = sym_destroy_env;
        fn_create_cm_ = sym_create_cm;
        fn_destroy_cm_ = sym_destroy_cm;
        fn_run_cm_ = sym_run_cm;
        fn_create_ahwb_ = sym_create_ahwb;
        fn_destroy_tb_ = sym_destroy_tb;

        res.available = true;
        res.tpu_hardware_detected = true;
        res.ahwb_zero_copy = (fn_create_ahwb_ != nullptr && fn_destroy_tb_ != nullptr);
        res.runtime_lib_loaded = cfg.runtime_lib_path;
        res.fallback_backend = "none";
        res.fallback_reason.clear();
        last_probe_ = res;
        return res;
#endif
    }

    bool available() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_probe_.available;
    }

    bool supports_ahwb_zero_copy() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_probe_.available && last_probe_.ahwb_zero_copy;
    }

    bool should_offload_prefill(int seq_len) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!last_probe_.available || seq_len < min_prefill_tokens_) return false;
        if (last_probe_.using_c99_plugin) {
            return c99_plugin_.should_offload(seq_len);
        }
        return env_ != nullptr && fn_run_cm_ != nullptr;
    }

    LiteRtStatus wrap_ahardware_buffer(const void* tensor_type,
                                       void* ahwb_handle,
                                       size_t ahwb_offset,
                                       LiteRtTensorBuffer* buffer_out) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!env_ || !fn_create_ahwb_ || !ahwb_handle || !buffer_out) {
            return -1;
        }
        *buffer_out = nullptr;
        return fn_create_ahwb_(env_, tensor_type, ahwb_handle, ahwb_offset, buffer_out);
    }

    void destroy_tensor_buffer(LiteRtTensorBuffer buf) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (buf && fn_destroy_tb_) {
            fn_destroy_tb_(buf);
        }
    }

    LiteRtProbeResult last_probe() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_probe_;
    }

    std::string status_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        auto esc = [](const std::string& s) {
            std::string out;
            out.reserve(s.size() + 4);
            for (char c : s) {
                if (c == '"' || c == '\\') out.push_back('\\');
                out.push_back(c);
            }
            return out;
        };
        std::ostringstream os;
        os << "{"
           << "\"available\":" << (last_probe_.available ? "true" : "false") << ","
           << "\"tpu_hardware_detected\":" << (last_probe_.tpu_hardware_detected ? "true" : "false") << ","
           << "\"using_c99_plugin\":" << (last_probe_.using_c99_plugin ? "true" : "false") << ","
           << "\"vendor\":\"" << litert_vendor_name(last_probe_.vendor) << "\","
           << "\"runtime_lib\":\"" << esc(last_probe_.runtime_lib_loaded) << "\","
           << "\"dispatch_dir\":\"" << esc(dispatch_dir_) << "\","
           << "\"dispatch_lib\":\"" << esc(last_probe_.dispatch_lib_found) << "\","
           << "\"ahwb_zero_copy\":" << (last_probe_.ahwb_zero_copy ? "true" : "false") << ","
           << "\"min_prefill_tokens\":" << min_prefill_tokens_ << ","
           << "\"fallback_backend\":\"" << esc(last_probe_.fallback_backend) << "\","
           << "\"fallback_reason\":\"" << esc(last_probe_.fallback_reason) << "\""
           << "}";
        return os.str();
    }

    void shutdown() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_unlocked();
    }

private:
    void shutdown_unlocked() noexcept {
        c99_plugin_.close();
        if (env_ && fn_destroy_env_) {
            fn_destroy_env_(env_);
        }
        env_ = nullptr;
        fn_create_env_ = nullptr;
        fn_destroy_env_ = nullptr;
        fn_create_cm_ = nullptr;
        fn_destroy_cm_ = nullptr;
        fn_run_cm_ = nullptr;
        fn_create_ahwb_ = nullptr;
        fn_destroy_tb_ = nullptr;
#ifndef _WIN32
        if (handle_) {
            ::dlclose(handle_);
            handle_ = nullptr;
        }
#endif
        last_probe_ = LiteRtProbeResult{};
    }

    mutable std::mutex mu_;
    ink::AcceleratorPlugin c99_plugin_;
    void* handle_ = nullptr;
    LiteRtEnvironment env_ = nullptr;
    LiteRtCreateEnvironmentFn fn_create_env_ = nullptr;
    LiteRtDestroyEnvironmentFn fn_destroy_env_ = nullptr;
    LiteRtCreateCompiledModelFn fn_create_cm_ = nullptr;
    LiteRtDestroyCompiledModelFn fn_destroy_cm_ = nullptr;
    LiteRtRunCompiledModelFn fn_run_cm_ = nullptr;
    LiteRtCreateTensorBufferFromAhwbFn fn_create_ahwb_ = nullptr;
    LiteRtDestroyTensorBufferFn fn_destroy_tb_ = nullptr;
    int min_prefill_tokens_ = 32;
    std::string dispatch_dir_;
    LiteRtProbeResult last_probe_;
};

}  // namespace warpgrid::android_npu
