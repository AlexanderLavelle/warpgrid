#pragma once

#include <algorithm>
#include <cstdint>

namespace ink {

/// Decides whether an external drafter pays for itself. It is asked once per decode step and infers what the
/// previous step cost from the clock and the position reached, so it needs no hook in the verify path. When
/// draft-and-verify emits tokens no faster than plain decoding, drafting pauses for a growing number of steps,
/// which also refreshes the plain-decode cost under the current clocks. Output never depends on it.
class DraftCostGate {
public:
    static constexpr int kWarmupRounds = 4;
    static constexpr int kMinPause = 16;
    static constexpr int kMaxPause = 128;

    /// Called before drafting at `pos`; false means decode this step without the external drafter.
    bool allow(int64_t now_us, int pos) {
        settle(now_us, pos);
        last_us_ = now_us;
        last_pos_ = pos;
        kind_ = Step::None;
        calibrating_ = false;
        if (pause_ > 0) {
            --pause_;
            return false;
        }
        if (rounds_ < kWarmupRounds) return true;
        if (plain_us_ <= 0.0) {
            calibrating_ = true;
            return false;
        }
        if (round_us_ < plain_us_ * emitted_) {
            next_pause_ = kMinPause;
            return true;
        }
        rounds_ = 0;
        pause_ = next_pause_ - 1;
        next_pause_ = std::min(next_pause_ * 2, kMaxPause);
        return false;
    }

    /// True when the step refused by allow() must decode one plain token, so its cost can be measured.
    bool calibrating() const { return calibrating_; }

    /// Records how the step begun by allow() was run. A round is any external attempt, even one with no drafts.
    void began_round() { kind_ = Step::Round; }
    void began_plain() { kind_ = Step::Plain; }

    double plain_us() const { return plain_us_; }

private:
    enum class Step { None, Plain, Round };

    static void track(double& ema, double v) { ema = ema <= 0.0 ? v : ema + 0.3 * (v - ema); }

    void settle(int64_t now_us, int pos) {
        const int emitted = pos - last_pos_;
        const double us = (double)(now_us - last_us_);
        if (last_pos_ < 0 || emitted < 1 || emitted > 9 || us <= 0.0) return;
        if (kind_ == Step::Plain && emitted == 1) track(plain_us_, us);
        if (kind_ == Step::Round) {
            if (rounds_ == 0) round_us_ = emitted_ = 0.0;
            track(round_us_, us);
            track(emitted_, (double)emitted);
            ++rounds_;
        }
    }

    Step kind_ = Step::None;
    int64_t last_us_ = 0;
    int last_pos_ = -1;
    int rounds_ = 0;
    int pause_ = 0;
    int next_pause_ = kMinPause;
    bool calibrating_ = false;
    double plain_us_ = 0.0;
    double round_us_ = 0.0;
    double emitted_ = 0.0;
};

}
