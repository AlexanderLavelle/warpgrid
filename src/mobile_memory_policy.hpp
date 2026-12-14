#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ink {

/** Sentinel indicating that live available OS RAM headroom was not measured. */
inline constexpr uint64_t kMobileRamUnknown = std::numeric_limits<uint64_t>::max();

/** Target mobile or host platform class for OS memory headroom policy. */
enum class MobilePlatform {
    Unknown = 0,
    IOS = 1,
    Android = 2,
    Desktop = 3
};

/** KV cache quantization tier ordered from highest precision to lowest memory. */
enum class MobileKvQuant {
    F16 = 0,
    Q8_0 = 1,
    Q4_1 = 2
};

/** Device thermal severity aligned with iOS NSProcessInfoThermalState and normalized Android PowerManager. */
enum class MobileThermalState {
    Nominal = 0,
    Fair = 1,
    Serious = 2,
    Critical = 3
};

/** OS memory pressure tier aligned with Android onTrimMemory and iOS didReceiveMemoryWarning. */
enum class MobileMemoryPressure {
    Normal = 0,
    Moderate = 1,
    Low = 2,
    Critical = 3
};

/** Deterministic mitigation action for a given OS memory pressure level. */
enum class MobilePressureAction {
    None = 0,
    ShrinkKvCache = 1,
    EvictColdExperts = 2,
    UnloadModel = 3
};

/** Weight residency strategy selected by the mobile memory planner. */
enum class MobileWeightMode {
    Resident = 0,
    MmapDirect = 1,
    FlashColdMoe = 2
};

/** Returns a stable ASCII label for a MobilePlatform. */
inline const char* mobile_platform_name(MobilePlatform p) noexcept {
    switch (p) {
        case MobilePlatform::IOS: return "ios";
        case MobilePlatform::Android: return "android";
        case MobilePlatform::Desktop: return "desktop";
        default: return "unknown";
    }
}

/** Returns a stable ASCII label for a MobileKvQuant. */
inline const char* mobile_kv_quant_name(MobileKvQuant q) noexcept {
    switch (q) {
        case MobileKvQuant::F16: return "F16";
        case MobileKvQuant::Q8_0: return "Q8_0";
        case MobileKvQuant::Q4_1: return "Q4_1";
        default: return "unknown";
    }
}

/** Returns a stable ASCII label for a MobileThermalState. */
inline const char* mobile_thermal_state_name(MobileThermalState t) noexcept {
    switch (t) {
        case MobileThermalState::Nominal: return "nominal";
        case MobileThermalState::Fair: return "fair";
        case MobileThermalState::Serious: return "serious";
        case MobileThermalState::Critical: return "critical";
        default: return "unknown";
    }
}

/** Returns a stable ASCII label for a MobilePressureAction. */
inline const char* mobile_pressure_action_name(MobilePressureAction a) noexcept {
    switch (a) {
        case MobilePressureAction::None: return "none";
        case MobilePressureAction::ShrinkKvCache: return "shrink_kv_cache";
        case MobilePressureAction::EvictColdExperts: return "evict_cold_experts";
        case MobilePressureAction::UnloadModel: return "unload_model";
        default: return "unknown";
    }
}

/** Result of probing live OS memory headroom and platform guardrails. */
struct MobileMemoryProbe {
    MobilePlatform platform = MobilePlatform::Unknown;
    uint64_t total_ram_bytes = 0;
    uint64_t available_bytes = kMobileRamUnknown;
    uint64_t process_rss_bytes = 0;
    double safe_headroom_fraction = 0.70;
    bool jetsam_enforced = false;
    bool lmk_enforced = false;
    bool probe_ok = false;
};

/** Parses Linux/Android /proc/meminfo text into total and available bytes. */
inline bool parse_proc_meminfo(const std::string& content,
                               uint64_t& total_bytes,
                               uint64_t& avail_bytes) {
    total_bytes = 0;
    avail_bytes = 0;
    uint64_t mem_total_kb = 0;
    uint64_t mem_avail_kb = 0;
    uint64_t mem_free_kb = 0;
    uint64_t buffers_kb = 0;
    uint64_t cached_kb = 0;
    bool has_total = false;
    bool has_avail = false;
    bool has_free = false;

    std::istringstream iss(content);
    std::string line;
    while (std::getline(iss, line)) {
        std::istringstream ls(line);
        std::string key;
        uint64_t kb = 0;
        if (!(ls >> key >> kb)) continue;
        if (key == "MemTotal:") {
            mem_total_kb = kb;
            has_total = true;
        } else if (key == "MemAvailable:") {
            mem_avail_kb = kb;
            has_avail = true;
        } else if (key == "MemFree:") {
            mem_free_kb = kb;
            has_free = true;
        } else if (key == "Buffers:") {
            buffers_kb = kb;
        } else if (key == "Cached:") {
            cached_kb = kb;
        }
    }

    if (!has_total || mem_total_kb == 0) return false;
    constexpr uint64_t kMaxKb = std::numeric_limits<uint64_t>::max() / 1024ull;
    const uint64_t clamped_total_kb = std::min(mem_total_kb, kMaxKb);
    total_bytes = clamped_total_kb * 1024ull;

    if (has_avail) {
        const uint64_t clamped_avail_kb = std::min(mem_avail_kb, clamped_total_kb);
        avail_bytes = clamped_avail_kb * 1024ull;
        return true;
    }
    if (has_free) {
        uint64_t fallback_kb = mem_free_kb;
        fallback_kb += std::min(buffers_kb, kMaxKb - fallback_kb);
        fallback_kb += std::min(cached_kb, kMaxKb - fallback_kb);
        fallback_kb = std::min(fallback_kb, clamped_total_kb);
        avail_bytes = fallback_kb * 1024ull;
        return true;
    }
    total_bytes = 0;
    avail_bytes = 0;
    return false;
}

/** Probes live OS memory budget using Jetsam on iOS, /proc/meminfo on Android/Linux, or host APIs. */
inline MobileMemoryProbe probe_mobile_memory_budget() {
    MobileMemoryProbe out;
#if defined(__APPLE__) && TARGET_OS_IPHONE
    out.platform = MobilePlatform::IOS;
    out.safe_headroom_fraction = 0.70;
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) == 0) {
        out.total_ram_bytes = memsize;
    }
#if defined(TARGET_OS_SIMULATOR) && TARGET_OS_SIMULATOR
    // Apple's iOS Simulator has no Jetsam daemon, so os_proc_available_memory()
    // always returns 0. Fall back to host VM statistics so Simulator dogfooding works.
    out.jetsam_enforced = false;
    out.available_bytes = static_cast<uint64_t>(os_proc_available_memory());
    if (out.available_bytes == 0) {
        vm_size_t page_size = 0;
        vm_statistics64_data_t vmstat{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_page_size(mach_host_self(), &page_size) == KERN_SUCCESS &&
            host_statistics64(mach_host_self(), HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&vmstat), &count) == KERN_SUCCESS) {
            const uint64_t reclaimable_pages =
                static_cast<uint64_t>(vmstat.free_count) +
                static_cast<uint64_t>(vmstat.inactive_count);
            out.available_bytes = reclaimable_pages * static_cast<uint64_t>(page_size);
        }
    }
#else
    out.jetsam_enforced = true;
    out.available_bytes = static_cast<uint64_t>(os_proc_available_memory());
#endif
    if (out.total_ram_bytes > 0 && out.available_bytes > out.total_ram_bytes) {
        out.available_bytes = out.total_ram_bytes;
    }
    mach_task_basic_info_data_t tinfo{};
    mach_msg_type_number_t tcount = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&tinfo), &tcount) == KERN_SUCCESS) {
        out.process_rss_bytes = static_cast<uint64_t>(tinfo.resident_size);
    }
    out.probe_ok = true;
#elif defined(__APPLE__)
    out.platform = MobilePlatform::Desktop;
    out.safe_headroom_fraction = 0.80;
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) == 0) {
        out.total_ram_bytes = memsize;
    }
    vm_size_t page_size = 0;
    vm_statistics64_data_t vmstat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(mach_host_self(), &page_size) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vmstat), &count) == KERN_SUCCESS) {
        const uint64_t reclaimable_pages =
            static_cast<uint64_t>(vmstat.free_count) +
            static_cast<uint64_t>(vmstat.inactive_count);
        out.available_bytes = reclaimable_pages * static_cast<uint64_t>(page_size);
        if (out.total_ram_bytes > 0 && out.available_bytes > out.total_ram_bytes) {
            out.available_bytes = out.total_ram_bytes;
        }
        out.probe_ok = (out.total_ram_bytes > 0);
    }
    mach_task_basic_info_data_t tinfo{};
    mach_msg_type_number_t tcount = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&tinfo), &tcount) == KERN_SUCCESS) {
        out.process_rss_bytes = static_cast<uint64_t>(tinfo.resident_size);
    }
#elif defined(__linux__)
#if defined(__ANDROID__)
    out.platform = MobilePlatform::Android;
    out.lmk_enforced = true;
    out.safe_headroom_fraction = 0.75;
#else
    out.platform = MobilePlatform::Desktop;
    out.safe_headroom_fraction = 0.80;
#endif
    {
        std::ifstream f("/proc/meminfo");
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            uint64_t parsed_total = 0;
            uint64_t parsed_avail = 0;
            if (parse_proc_meminfo(ss.str(), parsed_total, parsed_avail)) {
                out.total_ram_bytes = parsed_total;
                out.available_bytes = parsed_avail;
                out.probe_ok = true;
            }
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
                out.process_rss_bytes = static_cast<uint64_t>(kb) * 1024ull;
                break;
            }
        }
    }
#elif defined(_WIN32)
    out.platform = MobilePlatform::Desktop;
    out.safe_headroom_fraction = 0.80;
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        out.total_ram_bytes = static_cast<uint64_t>(st.ullTotalPhys);
        out.available_bytes = static_cast<uint64_t>(st.ullAvailPhys);
        out.probe_ok = (out.total_ram_bytes > 0);
    }
#endif
    return out;
}

/** Computes bounded Cold-MoE LRU slot count for a byte budget, returning 0 if below min_slots. */
inline int expert_slot_count(uint64_t pool_budget_bytes,
                             uint64_t expert_bytes,
                             int max_experts,
                             int min_slots = 1) noexcept {
    if (expert_bytes == 0 || max_experts <= 0) return 0;
    const uint64_t raw = pool_budget_bytes / expert_bytes;
    if (raw == 0) return 0;
    const int capped_min = std::max(0, std::min(min_slots, max_experts));
    const int fit = (raw > static_cast<uint64_t>(max_experts))
        ? max_experts
        : static_cast<int>(raw);
    return (fit < capped_min) ? 0 : fit;
}

/** Normalizes an Android PowerManager.THERMAL_STATUS_* integer (0..6+) to MobileThermalState. */
inline MobileThermalState mobile_thermal_from_android_status(int status) noexcept {
    if (status <= 0) return MobileThermalState::Nominal;
    if (status <= 2) return MobileThermalState::Fair;
    if (status == 3) return MobileThermalState::Serious;
    return MobileThermalState::Critical;
}

/** Computes thermal-safe prefill chunk size bounded for sustained mobile decode. */
inline int mobile_thermal_prefill_chunk(int requested_chunk,
                                        MobileThermalState thermal,
                                        MobilePlatform platform) noexcept {
    const int eff_req = (requested_chunk > 0) ? requested_chunk : 256;
    const bool is_mobile = (platform == MobilePlatform::IOS || platform == MobilePlatform::Android);
    int cap = is_mobile ? 256 : 512;
    switch (thermal) {
        case MobileThermalState::Nominal:
            break;
        case MobileThermalState::Fair:
            cap = std::min(cap, 128);
            break;
        case MobileThermalState::Serious:
            cap = std::min(cap, 64);
            break;
        case MobileThermalState::Critical:
        default:
            cap = std::min(cap, 32);
            break;
    }
    return std::max(1, std::min(eff_req, cap));
}

/** Maps an Android ComponentCallbacks2.onTrimMemory level to MobileMemoryPressure. */
inline MobileMemoryPressure mobile_pressure_from_android_trim(int trim_level) noexcept {
    if (trim_level <= 0) return MobileMemoryPressure::Normal;
    if (trim_level >= 80 || trim_level == 15) return MobileMemoryPressure::Critical;
    if (trim_level >= 40 || trim_level == 10) return MobileMemoryPressure::Low;
    return MobileMemoryPressure::Moderate;
}

/** Classifies an iOS didReceiveMemoryWarning event from live Jetsam headroom and RSS. */
inline MobileMemoryPressure mobile_pressure_from_ios_memory_warning(uint64_t available_bytes,
                                                                    uint64_t resident_bytes) noexcept {
    constexpr uint64_t kCriticalHeadroomBytes = 256ull * 1024ull * 1024ull;
    if (available_bytes < kCriticalHeadroomBytes) return MobileMemoryPressure::Critical;
    if (resident_bytes > 0 && available_bytes < resident_bytes / 6ull) {
        return MobileMemoryPressure::Critical;
    }
    return MobileMemoryPressure::Low;
}

/** Maps OS memory pressure to a deterministic LMK/Jetsam mitigation action. */
inline MobilePressureAction mobile_pressure_action(MobileMemoryPressure pressure) noexcept {
    switch (pressure) {
        case MobileMemoryPressure::Normal:   return MobilePressureAction::None;
        case MobileMemoryPressure::Moderate: return MobilePressureAction::EvictColdExperts;
        case MobileMemoryPressure::Low:      return MobilePressureAction::ShrinkKvCache;
        case MobileMemoryPressure::Critical: return MobilePressureAction::UnloadModel;
        default:                             return MobilePressureAction::UnloadModel;
    }
}

/** Returns true if the mobile runtime supports the given KV cache quantization for head_dim. */
inline bool mobile_kv_quant_supported(int head_dim, MobileKvQuant quant) noexcept {
    if (head_dim <= 0) return false;
    if (quant == MobileKvQuant::F16) return true;
    return (head_dim % 32) == 0;
}

/** Input specification for deterministic mobile memory and thermal planning. */
struct MobileMemoryPlanInput {
    MobilePlatform platform = MobilePlatform::Android;
    uint64_t total_ram_bytes = 0;
    uint64_t available_ram_bytes = kMobileRamUnknown;
    uint64_t explicit_budget_bytes = 0;
    MobileThermalState thermal_state = MobileThermalState::Nominal;
    MobileMemoryPressure memory_pressure = MobileMemoryPressure::Normal;

    uint64_t model_file_bytes = 0;
    uint64_t dense_weight_bytes = 0;
    uint64_t moe_weight_bytes = 0;
    uint64_t expert_bytes = 0;
    int n_layers = 32;
    int n_local_layers = 0;
    int sliding_window_size = 0;
    bool bounded_local_kv = false;
    int num_q_heads = 0;
    int num_kv_heads = 8;
    int head_dim = 128;
    int mla_kv_dim = 0;
    int kv_page_tokens = 256;
    int kv_copies = 1;
    int num_threads = 0;
    bool allow_q4_kv = true;
    bool q4_sink_per_block = false;
    int n_moe_layers = 0;
    int n_experts_per_layer = 0;
    int n_active_experts = 0;

    int requested_seq_len = 4096;
    int min_seq_len = 512;
    int requested_chunk_size = 256;
    bool allow_mmap = true;
    bool allow_cold_moe = true;
    bool force_kv_quant = false;
    MobileKvQuant preferred_kv_quant = MobileKvQuant::F16;
};

/** Output plan produced by plan_mobile_memory(). */
struct MobileMemoryPlan {
    bool budget_impossible = false;
    std::string reason;

    MobilePlatform platform = MobilePlatform::Unknown;
    MobileWeightMode weight_mode = MobileWeightMode::Resident;
    bool use_mmap = false;
    bool enable_cold_moe = false;
    int cold_moe_pool_slots = 0;
    int cold_moe_min_slots = 0;

    MobileKvQuant kv_quant = MobileKvQuant::F16;
    int final_seq_len = 0;
    int prefill_chunk_size = 0;

    uint64_t safe_budget_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t est_weights_bytes = 0;
    uint64_t est_cold_moe_bytes = 0;
    uint64_t est_kv_bytes = 0;
    uint64_t est_scratch_bytes = 0;
    uint64_t est_total_bytes = 0;
    uint64_t min_required_bytes = 0;
};

/** Returns KV bytes per single layer and single token for a given quantization tier. */
inline uint64_t mobile_kv_layer_bytes_per_token(int num_kv_heads,
                                                int head_dim,
                                                MobileKvQuant quant,
                                                int mla_kv_dim = 0) noexcept {
    if (mla_kv_dim > 0) {
        const MobileKvQuant eff_quant = mobile_kv_quant_supported(mla_kv_dim, quant)
            ? quant
            : MobileKvQuant::F16;
        const uint64_t dim = static_cast<uint64_t>(mla_kv_dim);
        const uint64_t blocks = dim / 32ull;
        switch (eff_quant) {
            case MobileKvQuant::F16:
                return dim * 2ull;
            case MobileKvQuant::Q8_0:
                return blocks * 34ull;
            case MobileKvQuant::Q4_1:
                return blocks * 20ull;
            default:
                return dim * 2ull;
        }
    }
    if (num_kv_heads <= 0 || head_dim <= 0) return 0;
    const MobileKvQuant eff_quant = mobile_kv_quant_supported(head_dim, quant)
        ? quant
        : MobileKvQuant::F16;
    const uint64_t heads = static_cast<uint64_t>(num_kv_heads);
    const uint64_t dim = static_cast<uint64_t>(head_dim);
    const uint64_t blocks = dim / 32ull;
    switch (eff_quant) {
        case MobileKvQuant::F16:
            return heads * dim * 4ull;
        case MobileKvQuant::Q8_0:
            return heads * blocks * 68ull;
        case MobileKvQuant::Q4_1:
            return heads * blocks * 54ull;
        default:
            return heads * dim * 4ull;
    }
}

/** Estimates total single-slot KV cache bytes matching backend page layout and Q4 sink tokens. */
inline uint64_t estimate_mobile_kv_bytes(const MobileMemoryPlanInput& in,
                                         int seq_len,
                                         MobileKvQuant quant) noexcept {
    const int eff_dim = (in.mla_kv_dim > 0) ? in.mla_kv_dim : in.head_dim;
    if (in.n_layers <= 0 || eff_dim <= 0 || seq_len <= 0) {
        return 0;
    }
    if (in.mla_kv_dim <= 0 && in.num_kv_heads <= 0) {
        return 0;
    }
    const MobileKvQuant eff_quant = (mobile_kv_quant_supported(eff_dim, quant) &&
                                     (quant != MobileKvQuant::Q4_1 || in.allow_q4_kv))
        ? quant
        : ((quant == MobileKvQuant::Q4_1 && mobile_kv_quant_supported(eff_dim, MobileKvQuant::Q8_0))
            ? MobileKvQuant::Q8_0
            : MobileKvQuant::F16);
    const uint64_t per_layer_tok = mobile_kv_layer_bytes_per_token(
        in.num_kv_heads, in.head_dim, eff_quant, in.mla_kv_dim);
    const int clamped_local = (in.bounded_local_kv && in.sliding_window_size > 0)
        ? std::max(0, std::min(in.n_local_layers, in.n_layers))
        : 0;
    const int global_layers = in.n_layers - clamped_local;
    const uint64_t pg = (in.kv_page_tokens > 1) ? static_cast<uint64_t>(in.kv_page_tokens) : 1ull;
    auto align_pages = [pg](uint64_t toks) noexcept -> uint64_t {
        if (toks == 0 || pg <= 1ull) return toks;
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        if (toks > kMax - (pg - 1ull)) return kMax;
        return ((toks + pg - 1ull) / pg) * pg;
    };
    const uint64_t global_toks = align_pages(static_cast<uint64_t>(seq_len));
    const uint64_t local_toks = (clamped_local > 0)
        ? align_pages(static_cast<uint64_t>(std::min(seq_len, in.sliding_window_size)))
        : 0ull;

    constexpr uint64_t kLimit = std::numeric_limits<uint64_t>::max();
    auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        if (a == 0 || b == 0) return 0;
        return (a > kLimit / b) ? kLimit : (a * b);
    };
    auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a > kLimit - b) ? kLimit : (a + b);
    };

    const uint64_t global_bytes = sat_mul(sat_mul(static_cast<uint64_t>(global_layers), global_toks), per_layer_tok);
    const uint64_t local_bytes = sat_mul(sat_mul(static_cast<uint64_t>(clamped_local), local_toks), per_layer_tok);
    uint64_t total = sat_add(global_bytes, local_bytes);

    if (eff_quant == MobileKvQuant::Q4_1) {
        const uint64_t sink_toks = static_cast<uint64_t>(std::min(seq_len, 16));
        const uint64_t f16_per_layer_tok = mobile_kv_layer_bytes_per_token(
            in.num_kv_heads, in.head_dim, MobileKvQuant::F16, in.mla_kv_dim);
        const uint64_t one_sink_bytes = sat_mul(sat_mul(static_cast<uint64_t>(in.n_layers), sink_toks), f16_per_layer_tok);
        const uint64_t sink_count = in.q4_sink_per_block
            ? std::max<uint64_t>(1ull, (global_toks + 63ull) / 64ull)
            : 1ull;
        total = sat_add(total, sat_mul(one_sink_bytes, sink_count));
    }
    const uint64_t copies = static_cast<uint64_t>(std::max(1, in.kv_copies));
    return sat_mul(total, copies);
}

/** Computes a deterministic Jetsam/LMK-safe mobile memory, KV quant, thermal chunk, and Cold-MoE plan. */
inline MobileMemoryPlan plan_mobile_memory(const MobileMemoryPlanInput& in) {
    constexpr uint64_t kMiB = 1024ull * 1024ull;
    constexpr uint64_t kLimit = std::numeric_limits<uint64_t>::max();
    auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a > kLimit - b) ? kLimit : (a + b);
    };
    auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        if (a == 0 || b == 0) return 0;
        return (a > kLimit / b) ? kLimit : (a * b);
    };
    auto fmt_mib = [](uint64_t bytes) -> std::string {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.1f MiB", static_cast<double>(bytes) / (1024.0 * 1024.0));
        return std::string(buf);
    };

    MobileMemoryPlan plan;
    plan.platform = in.platform;

    if (in.memory_pressure == MobileMemoryPressure::Critical) {
        plan.budget_impossible = true;
        plan.reason = "Critical OS memory pressure (Jetsam/LMK): unload model instead of allocating.";
        return plan;
    }

    const int kv_dim_check = (in.mla_kv_dim > 0) ? in.mla_kv_dim : in.head_dim;
    if (in.n_layers <= 0 || kv_dim_check <= 0 || (in.mla_kv_dim <= 0 && in.num_kv_heads <= 0)) {
        plan.budget_impossible = true;
        plan.reason = "Invalid model geometry: n_layers, num_kv_heads, and head_dim must be positive.";
        return plan;
    }

    auto quant_eligible = [&](MobileKvQuant q) noexcept -> bool {
        if (!mobile_kv_quant_supported(kv_dim_check, q)) return false;
        if (q == MobileKvQuant::Q4_1 && !in.allow_q4_kv) return false;
        return true;
    };

    if (in.force_kv_quant && !quant_eligible(in.preferred_kv_quant)) {
        plan.budget_impossible = true;
        plan.reason = "Requested KV quantization " + std::string(mobile_kv_quant_name(in.preferred_kv_quant)) +
            " is unsupported for KV dimension " + std::to_string(kv_dim_check) + ".";
        return plan;
    }

    double base_frac = 0.80;
    if (in.platform == MobilePlatform::IOS) {
        base_frac = 0.70;
    } else if (in.platform == MobilePlatform::Android) {
        base_frac = 0.75;
    }
    if (in.memory_pressure == MobileMemoryPressure::Moderate) {
        base_frac *= 0.85;
    } else if (in.memory_pressure == MobileMemoryPressure::Low) {
        base_frac *= 0.70;
    }

    uint64_t base_avail = 0;
    if (in.available_ram_bytes != kMobileRamUnknown) {
        if (in.available_ram_bytes == 0) {
            plan.budget_impossible = true;
            plan.reason = "Measured available OS memory headroom is 0 bytes (Jetsam/LMK exhausted).";
            return plan;
        }
        base_avail = in.available_ram_bytes;
        if (in.total_ram_bytes > 0 && base_avail > in.total_ram_bytes) {
            base_avail = in.total_ram_bytes;
        }
    } else if (in.total_ram_bytes > 0) {
        const double est_avail_frac = (in.platform == MobilePlatform::IOS)
            ? 0.55
            : ((in.platform == MobilePlatform::Android) ? 0.60 : 0.75);
        base_avail = static_cast<uint64_t>(std::floor(static_cast<double>(in.total_ram_bytes) * est_avail_frac));
    }

    uint64_t safe_budget = static_cast<uint64_t>(std::floor(static_cast<double>(base_avail) * base_frac));
    if (in.explicit_budget_bytes > 0) {
        safe_budget = (safe_budget > 0)
            ? std::min(safe_budget, in.explicit_budget_bytes)
            : in.explicit_budget_bytes;
    }
    plan.safe_budget_bytes = safe_budget;
    plan.reserve_bytes = (base_avail > safe_budget) ? (base_avail - safe_budget) : 0ull;

    const uint64_t moe_bytes = in.moe_weight_bytes;
    const uint64_t dense_bytes = (in.dense_weight_bytes > 0)
        ? in.dense_weight_bytes
        : ((in.model_file_bytes > moe_bytes) ? (in.model_file_bytes - moe_bytes) : in.model_file_bytes);
    const uint64_t total_weights = std::max(in.model_file_bytes, sat_add(dense_bytes, moe_bytes));

    if (safe_budget == 0 || total_weights == 0) {
        plan.budget_impossible = true;
        plan.reason = "Missing memory budget or model weight size.";
        return plan;
    }

    const int req_seq = std::max(1, in.requested_seq_len);
    const int min_seq = std::max(1, std::min(in.min_seq_len > 0 ? in.min_seq_len : std::min(req_seq, 512), req_seq));
    const int thermal_chunk = mobile_thermal_prefill_chunk(in.requested_chunk_size, in.thermal_state, in.platform);
    plan.prefill_chunk_size = std::min(thermal_chunk, req_seq);

    const uint64_t chunk_scratch = (static_cast<uint64_t>(std::min(plan.prefill_chunk_size, 512)) * 64ull * kMiB) / 256ull;
    const uint64_t base_chunk_scratch = std::min<uint64_t>(192ull * kMiB, 64ull * kMiB + chunk_scratch);
    const uint64_t eff_workers = static_cast<uint64_t>(std::max(1, in.num_threads > 0 ? in.num_threads : 4));
    const uint64_t eff_kv_heads = static_cast<uint64_t>(std::max(1, in.num_kv_heads));
    const uint64_t eff_q_heads = static_cast<uint64_t>(std::max(in.num_q_heads, in.num_kv_heads));
    const uint64_t gqa_ratio = std::max<uint64_t>(1ull, (eff_q_heads + eff_kv_heads - 1ull) / eff_kv_heads);
    auto attn_scratch_for_seq = [&](int seq_toks) noexcept -> uint64_t {
        return sat_mul(sat_mul(eff_workers, gqa_ratio), sat_mul(static_cast<uint64_t>(std::max(1, seq_toks)), 4ull));
    };
    auto scratch_for_seq = [&](int seq_toks) noexcept -> uint64_t {
        return sat_add(base_chunk_scratch, attn_scratch_for_seq(seq_toks));
    };
    const uint64_t min_scratch_bytes = scratch_for_seq(min_seq);
    plan.est_scratch_bytes = min_scratch_bytes;

    MobileKvQuant candidates[3];
    int n_cand = 0;
    auto push_if_supported = [&](MobileKvQuant q) {
        if (quant_eligible(q)) {
            candidates[n_cand++] = q;
        }
    };
    if (in.force_kv_quant) {
        push_if_supported(in.preferred_kv_quant);
    } else {
        const MobileKvQuant start_q = quant_eligible(in.preferred_kv_quant)
            ? in.preferred_kv_quant
            : ((in.preferred_kv_quant == MobileKvQuant::Q4_1 && quant_eligible(MobileKvQuant::Q8_0))
                ? MobileKvQuant::Q8_0
                : MobileKvQuant::F16);
        if (start_q == MobileKvQuant::F16) {
            push_if_supported(MobileKvQuant::F16);
            push_if_supported(MobileKvQuant::Q8_0);
            push_if_supported(MobileKvQuant::Q4_1);
        } else if (start_q == MobileKvQuant::Q8_0) {
            push_if_supported(MobileKvQuant::Q8_0);
            push_if_supported(MobileKvQuant::Q4_1);
        } else {
            push_if_supported(MobileKvQuant::Q4_1);
            if (in.q4_sink_per_block) {
                push_if_supported(MobileKvQuant::Q8_0);
            }
        }
    }
    MobileKvQuant lowest_kv_quant = candidates[0];
    uint64_t min_kv_bytes = estimate_mobile_kv_bytes(in, min_seq, candidates[0]);
    for (int i = 1; i < n_cand; ++i) {
        const uint64_t c_bytes = estimate_mobile_kv_bytes(in, min_seq, candidates[i]);
        if (c_bytes < min_kv_bytes) {
            min_kv_bytes = c_bytes;
            lowest_kv_quant = candidates[i];
        }
    }

    const bool is_moe = (moe_bytes > 0 && in.expert_bytes > 0 &&
                         in.n_moe_layers > 0 && in.n_experts_per_layer > 0);
    const uint64_t total_experts_u64 = is_moe
        ? sat_mul(static_cast<uint64_t>(in.n_moe_layers), static_cast<uint64_t>(in.n_experts_per_layer))
        : 0ull;
    const int total_experts = (total_experts_u64 > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        ? std::numeric_limits<int>::max()
        : static_cast<int>(total_experts_u64);

    const int min_cold_slots = is_moe
        ? std::max(1, std::min(total_experts,
            (in.n_active_experts > 0) ? (in.n_active_experts * 2) : std::min(in.n_experts_per_layer, 8)))
        : 0;
    const uint64_t min_cold_pool_bytes = is_moe
        ? sat_mul(static_cast<uint64_t>(min_cold_slots), in.expert_bytes)
        : 0ull;

    const uint64_t resident_min_req = sat_add(sat_add(total_weights, plan.est_scratch_bytes), min_kv_bytes);
    const bool strict_cap = (in.explicit_budget_bytes > 0);
    const uint64_t mmap_dense_working_set = strict_cap ? dense_bytes : ((dense_bytes + 1ull) / 2ull);
    const uint64_t mmap_total_working_set = strict_cap ? total_weights : ((total_weights + 1ull) / 2ull);

    if (resident_min_req <= safe_budget) {
        plan.weight_mode = MobileWeightMode::Resident;
        plan.use_mmap = false;
        plan.enable_cold_moe = false;
        plan.est_weights_bytes = total_weights;
        plan.min_required_bytes = resident_min_req;
    } else if (is_moe && in.allow_cold_moe) {
        const uint64_t cold_resident_dense_req =
            sat_add(sat_add(sat_add(dense_bytes, min_cold_pool_bytes), plan.est_scratch_bytes), min_kv_bytes);
        const uint64_t cold_mmap_dense_req =
            sat_add(sat_add(sat_add(mmap_dense_working_set, min_cold_pool_bytes), plan.est_scratch_bytes), min_kv_bytes);
        if (cold_resident_dense_req <= safe_budget) {
            plan.weight_mode = MobileWeightMode::FlashColdMoe;
            plan.use_mmap = in.allow_mmap;
            plan.enable_cold_moe = true;
            plan.cold_moe_min_slots = min_cold_slots;
            plan.est_weights_bytes = dense_bytes;
            plan.min_required_bytes = cold_resident_dense_req;
        } else if (in.allow_mmap && cold_mmap_dense_req <= safe_budget) {
            plan.weight_mode = MobileWeightMode::FlashColdMoe;
            plan.use_mmap = true;
            plan.enable_cold_moe = true;
            plan.cold_moe_min_slots = min_cold_slots;
            plan.est_weights_bytes = mmap_dense_working_set;
            plan.min_required_bytes = cold_mmap_dense_req;
        } else {
            plan.budget_impossible = true;
            plan.min_required_bytes = in.allow_mmap ? cold_mmap_dense_req : cold_resident_dense_req;
            plan.reason = "Model exceeds " + std::string(mobile_platform_name(in.platform)) +
                " safe budget (" + fmt_mib(safe_budget) + " available vs " +
                fmt_mib(plan.min_required_bytes) + " minimum with flash Cold-MoE + " +
                mobile_kv_quant_name(lowest_kv_quant) + " KV). Use a smaller quantization or shorter context.";
            return plan;
        }
    } else if (in.allow_mmap) {
        const uint64_t mmap_min_req = sat_add(sat_add(mmap_total_working_set, min_scratch_bytes), min_kv_bytes);
        if (mmap_min_req <= safe_budget) {
            plan.weight_mode = MobileWeightMode::MmapDirect;
            plan.use_mmap = true;
            plan.enable_cold_moe = false;
            plan.est_weights_bytes = mmap_total_working_set;
            plan.min_required_bytes = mmap_min_req;
        } else {
            plan.budget_impossible = true;
            plan.min_required_bytes = mmap_min_req;
            plan.reason = "Model exceeds " + std::string(mobile_platform_name(in.platform)) +
                " safe budget (" + fmt_mib(safe_budget) + " available vs " +
                fmt_mib(mmap_min_req) + " minimum with mmap-direct + " +
                mobile_kv_quant_name(lowest_kv_quant) + " KV). Use a smaller quantization or smaller model.";
            return plan;
        }
    } else {
        plan.budget_impossible = true;
        plan.min_required_bytes = resident_min_req;
        plan.reason = "Model exceeds " + std::string(mobile_platform_name(in.platform)) +
            " safe budget (" + fmt_mib(safe_budget) + " available vs " +
            fmt_mib(resident_min_req) + " minimum resident). Enable mmap/Cold-MoE or use a smaller quant.";
        return plan;
    }

    auto avail_kv_for_seq = [&](int seq_toks) noexcept -> uint64_t {
        const uint64_t fixed_seq = sat_add(plan.est_weights_bytes, scratch_for_seq(seq_toks));
        uint64_t rem = (safe_budget > fixed_seq) ? (safe_budget - fixed_seq) : 0ull;
        if (plan.enable_cold_moe) {
            const uint64_t after_min_pool = (rem > min_cold_pool_bytes) ? (rem - min_cold_pool_bytes) : 0ull;
            const uint64_t kv_share = static_cast<uint64_t>(std::floor(static_cast<double>(after_min_pool) * 0.35));
            rem = std::min(after_min_pool, std::max(min_kv_bytes, kv_share));
        }
        return rem;
    };

    bool fitted_full = false;
    const uint64_t req_avail_kv = avail_kv_for_seq(req_seq);
    for (int i = 0; i < n_cand; ++i) {
        const uint64_t kv_b = estimate_mobile_kv_bytes(in, req_seq, candidates[i]);
        if (kv_b <= req_avail_kv) {
            plan.kv_quant = candidates[i];
            plan.final_seq_len = req_seq;
            plan.est_kv_bytes = kv_b;
            plan.est_scratch_bytes = scratch_for_seq(req_seq);
            fitted_full = true;
            break;
        }
    }

    if (!fitted_full) {
        plan.kv_quant = lowest_kv_quant;
        int seq = req_seq;
        while (seq > min_seq && estimate_mobile_kv_bytes(in, seq, plan.kv_quant) > avail_kv_for_seq(seq)) {
            const int halved = seq / 2;
            const int aligned = (halved / 64) * 64;
            seq = std::max(min_seq, aligned > 0 ? aligned : min_seq);
        }
        plan.final_seq_len = seq;
        plan.est_scratch_bytes = scratch_for_seq(seq);
        plan.est_kv_bytes = estimate_mobile_kv_bytes(in, seq, plan.kv_quant);
        if (plan.est_kv_bytes > avail_kv_for_seq(seq)) {
            plan.budget_impossible = true;
            plan.reason = "KV cache cannot fit within " + std::string(mobile_platform_name(in.platform)) +
                " safe budget even at min_seq_len=" + std::to_string(min_seq) +
                " with " + mobile_kv_quant_name(plan.kv_quant) + ".";
            return plan;
        }
    }

    const uint64_t fixed_base = sat_add(plan.est_weights_bytes, plan.est_scratch_bytes);
    if (plan.enable_cold_moe) {
        const uint64_t used_before_pool = sat_add(fixed_base, plan.est_kv_bytes);
        const uint64_t pool_budget = (safe_budget > used_before_pool) ? (safe_budget - used_before_pool) : 0ull;
        plan.cold_moe_pool_slots = expert_slot_count(pool_budget, in.expert_bytes, total_experts, min_cold_slots);
        if (plan.cold_moe_pool_slots < min_cold_slots) {
            plan.budget_impossible = true;
            plan.enable_cold_moe = false;
            plan.reason = "Insufficient RAM for minimum flash Cold-MoE LRU pool (" +
                std::to_string(min_cold_slots) + " slots required).";
            return plan;
        }
        plan.est_cold_moe_bytes = sat_mul(static_cast<uint64_t>(plan.cold_moe_pool_slots), in.expert_bytes);
    }

    plan.prefill_chunk_size = std::min(plan.prefill_chunk_size, plan.final_seq_len);
    plan.est_total_bytes = sat_add(sat_add(fixed_base, plan.est_kv_bytes), plan.est_cold_moe_bytes);
    return plan;
}

}
