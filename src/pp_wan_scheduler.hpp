#pragma once
#include "sampling.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace ink {

struct PpWanSchedulerConfig {
    bool spec_batch_enabled = false;
    bool spec_batch_explicit = false;
    int microbatches = 1;
    bool microbatches_explicit = false;

    bool effective_spec_batch(bool pp_head_active, bool drafter_active) const {
        if (!pp_head_active || !drafter_active) return false;
        return spec_batch_explicit ? spec_batch_enabled : true;
    }

    int effective_microbatches(int batch_size, bool pp_head_active, bool in_failover_or_rebalance = false) const {
        if (!pp_head_active || in_failover_or_rebalance || batch_size < 2) return 1;
        return (microbatches >= 2) ? 2 : 1;
    }
};

struct PpWanTelemetrySnapshot {
    uint64_t pp_spec_rounds = 0;
    uint64_t pp_spec_drafted = 0;
    uint64_t pp_spec_accepted = 0;
    uint64_t pp_spec_rollbacks = 0;
    double pp_spec_rtt_amortization = 0.0;
    uint64_t pp_microbatch_steps = 0;
    double pp_microbatch_overlap_ms = 0.0;
};

struct PpWanTelemetry {
    std::atomic<uint64_t> pp_spec_rounds{0};
    std::atomic<uint64_t> pp_spec_drafted{0};
    std::atomic<uint64_t> pp_spec_accepted{0};
    std::atomic<uint64_t> pp_spec_rollbacks{0};
    std::atomic<uint64_t> pp_microbatch_steps{0};
    std::atomic<uint64_t> pp_microbatch_overlap_ms_bits{0};

    void record_spec_round(int draft_k, int accepted, bool rolled_back) {
        if (draft_k < 0) draft_k = 0;
        if (accepted < 0) accepted = 0;
        if (accepted > draft_k) accepted = draft_k;
        pp_spec_rounds.fetch_add(1u, std::memory_order_relaxed);
        pp_spec_drafted.fetch_add(static_cast<uint64_t>(draft_k), std::memory_order_relaxed);
        pp_spec_accepted.fetch_add(static_cast<uint64_t>(accepted), std::memory_order_relaxed);
        if (rolled_back) {
            pp_spec_rollbacks.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    void record_microbatch_step(double overlap_ms) {
        if (!std::isfinite(overlap_ms) || overlap_ms < 0.0) overlap_ms = 0.0;
        pp_microbatch_steps.fetch_add(1u, std::memory_order_relaxed);
        uint64_t cur_bits = pp_microbatch_overlap_ms_bits.load(std::memory_order_relaxed);
        for (;;) {
            double cur = 0.0;
            std::memcpy(&cur, &cur_bits, sizeof(double));
            double next = cur + overlap_ms;
            uint64_t next_bits = 0;
            std::memcpy(&next_bits, &next, sizeof(double));
            if (pp_microbatch_overlap_ms_bits.compare_exchange_weak(
                    cur_bits, next_bits, std::memory_order_relaxed, std::memory_order_relaxed)) {
                break;
            }
        }
    }

    double pp_spec_rtt_amortization() const {
        const uint64_t rounds = pp_spec_rounds.load(std::memory_order_relaxed);
        if (rounds == 0u) return 0.0;
        const uint64_t accepted = pp_spec_accepted.load(std::memory_order_relaxed);
        return static_cast<double>(accepted + rounds) / static_cast<double>(rounds);
    }

    double pp_microbatch_overlap_ms() const {
        const uint64_t bits = pp_microbatch_overlap_ms_bits.load(std::memory_order_relaxed);
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(double));
        return std::isfinite(v) ? v : 0.0;
    }

    PpWanTelemetrySnapshot snapshot() const {
        PpWanTelemetrySnapshot s{};
        s.pp_spec_rounds = pp_spec_rounds.load(std::memory_order_relaxed);
        s.pp_spec_drafted = pp_spec_drafted.load(std::memory_order_relaxed);
        s.pp_spec_accepted = pp_spec_accepted.load(std::memory_order_relaxed);
        s.pp_spec_rollbacks = pp_spec_rollbacks.load(std::memory_order_relaxed);
        s.pp_spec_rtt_amortization = (s.pp_spec_rounds > 0u)
            ? (static_cast<double>(s.pp_spec_accepted + s.pp_spec_rounds) / static_cast<double>(s.pp_spec_rounds))
            : 0.0;
        s.pp_microbatch_steps = pp_microbatch_steps.load(std::memory_order_relaxed);
        s.pp_microbatch_overlap_ms = pp_microbatch_overlap_ms();
        return s;
    }

    void reset() {
        pp_spec_rounds.store(0u, std::memory_order_relaxed);
        pp_spec_drafted.store(0u, std::memory_order_relaxed);
        pp_spec_accepted.store(0u, std::memory_order_relaxed);
        pp_spec_rollbacks.store(0u, std::memory_order_relaxed);
        pp_microbatch_steps.store(0u, std::memory_order_relaxed);
        pp_microbatch_overlap_ms_bits.store(0u, std::memory_order_relaxed);
    }
};

struct PpSpecBatchAdaptiveGateConfig {
    double ema_alpha = 0.25;
    double low_accept_threshold = 1.5;
    double recover_accept_threshold = 1.5;
    int warmup_rounds = 4;
    int reprobe_interval = 16;
    int reprobe_k = 2;
};

struct PpSpecBatchSlotGateState {
    double mean_a_ema = 0.0;
    uint64_t rounds = 0;
    uint64_t steps_since_probe = 0;
    int cap_k = -1;
    bool initialized = false;
};

class PpSpecBatchAdaptiveGate {
public:
    explicit PpSpecBatchAdaptiveGate(PpSpecBatchAdaptiveGateConfig cfg = {}) : cfg_(cfg) {}

    int effective_draft_k(int slot_id, int requested_k) {
        if (requested_k <= 0) return 0;
        if (slot_id < 0) return requested_k;
        std::lock_guard<std::mutex> lk(mu_);
        auto& st = slot_ref_locked(slot_id);
        if (st.rounds < static_cast<uint64_t>(std::max(0, cfg_.warmup_rounds))) {
            return requested_k;
        }
        if (st.cap_k < 0 || st.cap_k >= requested_k) {
            return requested_k;
        }
        if (st.cap_k == 0) {
            const uint64_t interval = static_cast<uint64_t>(std::max(1, cfg_.reprobe_interval));
            if (st.steps_since_probe + 1u >= interval) {
                st.steps_since_probe = 0u;
                return std::min(requested_k, std::max(1, cfg_.reprobe_k));
            }
            ++st.steps_since_probe;
            return 0;
        }
        return st.cap_k;
    }

    void record_round(int slot_id, int draft_k, int accepted) {
        if (slot_id < 0 || draft_k <= 0) return;
        if (accepted < 0) accepted = 0;
        if (accepted > draft_k) accepted = draft_k;
        std::lock_guard<std::mutex> lk(mu_);
        auto& st = slot_ref_locked(slot_id);
        const double a = static_cast<double>(accepted);
        const double alpha = std::clamp(cfg_.ema_alpha, 0.01, 1.0);
        if (!st.initialized) {
            st.mean_a_ema = a;
            st.initialized = true;
        } else {
            st.mean_a_ema = alpha * a + (1.0 - alpha) * st.mean_a_ema;
        }
        ++st.rounds;
        if (st.rounds < static_cast<uint64_t>(std::max(0, cfg_.warmup_rounds))) {
            return;
        }
        const double eff_low_thresh = std::min(cfg_.low_accept_threshold, static_cast<double>(draft_k));
        const double eff_recover_thresh = std::min(cfg_.recover_accept_threshold, static_cast<double>(draft_k));
        if (st.cap_k == 0) {
            if (a >= eff_recover_thresh) {
                st.mean_a_ema = std::max(st.mean_a_ema, a);
                st.cap_k = std::max(1, draft_k);
                st.steps_since_probe = 0u;
            } else {
                st.steps_since_probe = 0u;
            }
            return;
        }
        if (st.mean_a_ema < eff_low_thresh) {
            if (st.cap_k < 0) {
                st.cap_k = (draft_k > 2) ? (draft_k / 2) : 0;
            } else if (st.cap_k > 2) {
                st.cap_k = st.cap_k / 2;
            } else {
                st.cap_k = 0;
            }
            st.steps_since_probe = 0u;
        } else if (st.mean_a_ema >= eff_recover_thresh && st.cap_k > 0) {
            st.cap_k = -1;
            st.steps_since_probe = 0u;
        }
    }

    void reset_slot(int slot_id) {
        if (slot_id < 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (static_cast<size_t>(slot_id) < slots_.size()) {
            slots_[static_cast<size_t>(slot_id)] = PpSpecBatchSlotGateState{};
        }
    }

    PpSpecBatchSlotGateState slot_state(int slot_id) const {
        if (slot_id < 0) return PpSpecBatchSlotGateState{};
        std::lock_guard<std::mutex> lk(mu_);
        if (static_cast<size_t>(slot_id) >= slots_.size()) return PpSpecBatchSlotGateState{};
        return slots_[static_cast<size_t>(slot_id)];
    }

private:
    PpSpecBatchSlotGateState& slot_ref_locked(int slot_id) {
        const size_t idx = static_cast<size_t>(slot_id);
        if (idx >= slots_.size()) {
            slots_.resize(idx + 1u);
        }
        return slots_[idx];
    }

    PpSpecBatchAdaptiveGateConfig cfg_{};
    mutable std::mutex mu_;
    std::vector<PpSpecBatchSlotGateState> slots_;
};

struct PpSpecBatchPack {
    std::vector<int32_t> tokens;
    std::vector<int32_t> slot_ids;
    std::vector<int32_t> positions;
    int32_t slot_id = 0;
    int32_t base_pos = 0;
    int32_t draft_k = 0;

    int32_t total_tokens() const { return static_cast<int32_t>(tokens.size()); }
};

inline PpSpecBatchPack pack_pp_spec_batch(
    int32_t slot_id, int32_t base_pos, int32_t current_token,
    const int32_t* draft_tokens, int draft_k) {
    PpSpecBatchPack pack{};
    if (draft_k < 0) draft_k = 0;
    if (draft_k > 0 && !draft_tokens) draft_k = 0;
    const int total = draft_k + 1;
    pack.slot_id = slot_id;
    pack.base_pos = base_pos;
    pack.draft_k = draft_k;
    pack.tokens.resize(static_cast<size_t>(total));
    pack.slot_ids.assign(static_cast<size_t>(total), slot_id);
    pack.positions.resize(static_cast<size_t>(total));
    pack.tokens[0] = current_token;
    pack.positions[0] = base_pos;
    for (int i = 0; i < draft_k; ++i) {
        pack.tokens[static_cast<size_t>(i + 1)] = draft_tokens[i];
        pack.positions[static_cast<size_t>(i + 1)] = base_pos + i + 1;
    }
    return pack;
}

inline PpSpecBatchPack pack_pp_spec_multi_slot_batch(
    const int32_t* tokens_flat, const int32_t* slots, const int32_t* base_positions,
    int B, int L) {
    PpSpecBatchPack pack{};
    if (!tokens_flat || !slots || !base_positions || B <= 0 || L <= 0) return pack;
    const int total = B * L;
    pack.slot_id = slots[0];
    pack.base_pos = base_positions[0];
    pack.draft_k = L - 1;
    pack.tokens.resize(static_cast<size_t>(total));
    pack.slot_ids.resize(static_cast<size_t>(total));
    pack.positions.resize(static_cast<size_t>(total));
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < L; ++j) {
            const size_t idx = static_cast<size_t>(b * L + j);
            pack.tokens[idx] = tokens_flat[idx];
            pack.slot_ids[idx] = slots[b];
            pack.positions[idx] = base_positions[b] + j;
        }
    }
    return pack;
}

struct PpSpecVerifyOutcome {
    int32_t accepted = 0;
    int32_t committed_count = 0;
    int32_t next_token = 0;
    bool needs_rollback = false;
    int32_t rollback_pos = 0;
    std::vector<int32_t> committed_tokens;
};

inline PpSpecVerifyOutcome verify_pp_spec_greedy(
    int32_t base_pos, const int32_t* draft_tokens, int draft_k,
    const int32_t* target_tokens) {
    PpSpecVerifyOutcome out{};
    if (!target_tokens) return out;
    if (draft_k < 0) draft_k = 0;
    if (draft_k > 0 && !draft_tokens) draft_k = 0;
    int32_t acc = 0;
    for (int i = 0; i < draft_k; ++i) {
        if (target_tokens[i] == draft_tokens[i]) {
            ++acc;
        } else {
            break;
        }
    }
    out.accepted = acc;
    out.committed_count = acc + 1;
    out.next_token = target_tokens[acc];
    out.needs_rollback = (acc < draft_k);
    out.rollback_pos = base_pos + acc + 1;
    out.committed_tokens.reserve(static_cast<size_t>(out.committed_count));
    for (int i = 0; i < acc; ++i) {
        out.committed_tokens.push_back(draft_tokens[i]);
    }
    out.committed_tokens.push_back(out.next_token);
    return out;
}

inline PpSpecVerifyOutcome verify_pp_spec_sampled(
    int32_t base_pos, const int32_t* draft_tokens, int draft_k,
    const float* target_logits_flat, int vocab_size,
    float temp, float top_p, std::mt19937& rng,
    float softcap = 0.0f,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists = nullptr,
    const ThinkingBudgetTracker* think_tracker = nullptr,
    int top_k = 0, float min_p = 0.0f,
    const DryRepetitionTracker* dry_tracker = nullptr) {
    PpSpecVerifyOutcome out{};
    if (!target_logits_flat || vocab_size <= 0) return out;
    if (draft_k < 0) draft_k = 0;
    if (draft_k > 0 && !draft_tokens) draft_k = 0;
    const SpecVerifyResult sr = speculative_verify_sequence(
        target_logits_flat, draft_k, vocab_size, draft_tokens,
        temp, top_p, rng, softcap,
        draft_dists, think_tracker, top_k, min_p, dry_tracker);
    out.accepted = sr.accepted;
    out.committed_count = sr.accepted + 1;
    out.next_token = sr.next_token;
    out.needs_rollback = (sr.accepted < draft_k);
    out.rollback_pos = base_pos + sr.accepted + 1;
    out.committed_tokens.reserve(static_cast<size_t>(out.committed_count));
    for (int i = 0; i < sr.accepted; ++i) {
        out.committed_tokens.push_back(draft_tokens[i]);
    }
    out.committed_tokens.push_back(out.next_token);
    return out;
}

struct PpMicrobatchSlice {
    int offset = 0;
    int count = 0;
};

struct PpMicrobatchPlan {
    int num_microbatches = 0;
    PpMicrobatchSlice slices[2] = {};
};

inline PpMicrobatchPlan plan_pp_microbatches(int batch_size, int requested_microbatches, bool allow_split = true) {
    PpMicrobatchPlan plan{};
    if (batch_size <= 0) return plan;
    if (!allow_split || requested_microbatches < 2 || batch_size < 2) {
        plan.num_microbatches = 1;
        plan.slices[0] = PpMicrobatchSlice{0, batch_size};
        return plan;
    }
    const int mid = batch_size / 2;
    plan.num_microbatches = 2;
    plan.slices[0] = PpMicrobatchSlice{0, mid};
    plan.slices[1] = PpMicrobatchSlice{mid, batch_size - mid};
    return plan;
}

struct PpMicrobatchRunMetrics {
    int num_microbatches = 1;
    double mb0_stage0_ms = 0.0;
    double mb1_stage0_ms = 0.0;
    double overlap_ms = 0.0;
    double total_ms = 0.0;
};

template <typename Stage0Fn, typename DispatchFn, typename AwaitFn>
inline bool execute_pp_microbatch_pipeline(
    const PpMicrobatchPlan& plan,
    Stage0Fn&& stage0_fn,
    DispatchFn&& dispatch_fn,
    AwaitFn&& await_fn,
    PpWanTelemetry* telemetry = nullptr,
    PpMicrobatchRunMetrics* metrics_out = nullptr) {
    if (plan.num_microbatches <= 0 || plan.num_microbatches > 2) return false;
    PpMicrobatchRunMetrics m{};
    m.num_microbatches = plan.num_microbatches;
    const auto t_start = std::chrono::steady_clock::now();

    if (plan.num_microbatches == 1) {
        const auto t_s0 = std::chrono::steady_clock::now();
        if (!stage0_fn(0, plan.slices[0])) return false;
        m.mb0_stage0_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s0).count();
        if (!dispatch_fn(0, plan.slices[0])) return false;
        if (!await_fn(0, plan.slices[0])) return false;
        m.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
        if (metrics_out) *metrics_out = m;
        return true;
    }

    const auto t_s0 = std::chrono::steady_clock::now();
    if (!stage0_fn(0, plan.slices[0])) return false;
    m.mb0_stage0_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s0).count();

    if (!dispatch_fn(0, plan.slices[0])) return false;
    const auto t_mb0_dispatched = std::chrono::steady_clock::now();

    bool a0_ok = false;
    double mb0_inflight_ms = 0.0;
    std::thread mb0_await_thr([&]() {
        a0_ok = await_fn(0, plan.slices[0]);
        mb0_inflight_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mb0_dispatched).count();
    });
    struct ThreadJoinGuard {
        std::thread& thr;
        ~ThreadJoinGuard() {
            if (thr.joinable()) thr.join();
        }
    } join_guard{mb0_await_thr};

    const bool s1_ok = stage0_fn(1, plan.slices[1]);
    m.mb1_stage0_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mb0_dispatched).count();
    if (!s1_ok) {
        return false;
    }

    const bool d1_ok = dispatch_fn(1, plan.slices[1]);
    mb0_await_thr.join();
    if (!d1_ok) {
        return false;
    }
    if (!a0_ok) {
        (void)await_fn(1, plan.slices[1]);
        return false;
    }

    if (!await_fn(1, plan.slices[1])) return false;

    m.overlap_ms = std::max(0.0, std::min(m.mb1_stage0_ms, mb0_inflight_ms));
    m.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    if (telemetry) telemetry->record_microbatch_step(m.overlap_ms);
    if (metrics_out) *metrics_out = m;
    return true;
}

}
