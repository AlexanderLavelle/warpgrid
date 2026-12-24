#pragma once

namespace ink {

// Match sample_token: penalized greedy rows still sample a singleton distribution.
inline bool mg_sample_consumes_draw(float temp, int dry_count, int bias_tok, float bias, int vocab) {
    return temp > 0 || dry_count > 0 || (bias_tok >= 0 && bias_tok < vocab && bias != 0);
}

inline bool mg_should_bypass_b1_stochastic_to_t1_cpu(
    int B, int tp_size, bool pp_enabled, float temp0) {
    return (B == 1) && (tp_size == 1) && !pp_enabled && (temp0 > 0.0f);
}

inline bool mg_should_use_gpu_batch_sampler(
    int B, int tp_size, bool pp_enabled,
    int max_slots, float temp0) {
    if (B <= 0) return false;
    if (mg_should_bypass_b1_stochastic_to_t1_cpu(B, tp_size, pp_enabled, temp0)) {
        return false;
    }
    return (tp_size == 1) && !pp_enabled && (B <= max_slots);
}

}  // namespace ink
