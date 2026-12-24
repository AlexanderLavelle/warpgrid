#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define WG_SIMD_ACT_NEON 1
#else
#define WG_SIMD_ACT_NEON 0
#endif

namespace ink {

constexpr float kGeluSqrt2OverPi = 0.7978845608028654f;

#if WG_SIMD_ACT_NEON
/// tanh for four lanes via expm1(2z) / (expm1(2z) + 2); about 2 ulp, NaN propagates.
inline float32x4_t tanh_f32x4(float32x4_t z) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t y = vminq_f32(vmaxq_f32(vaddq_f32(z, z), vdupq_n_f32(-40.0f)), vdupq_n_f32(40.0f));
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(y, 1.44269504088896341f));
    const float32x4_t r = vfmsq_f32(vfmsq_f32(y, n, vdupq_n_f32(0.693145751953125f)), n, vdupq_n_f32(1.42860682030941723e-6f));
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(r, vmulq_f32(r, r), p);
    const int32x4_t e = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    const float32x4_t s = vreinterpretq_f32_s32(vshlq_n_s32(e, 23));
    const float32x4_t m = vfmaq_f32(vsubq_f32(s, one), s, p);
    return vdivq_f32(m, vaddq_f32(m, vdupq_n_f32(2.0f)));
}
#endif

/// gate[i] = gelu_tanh(gate[i]) * up[i]
inline void geglu_row(float* gate, const float* up, int64_t n) {
    int64_t i = 0;
#if WG_SIMD_ACT_NEON
    const float32x4_t one = vdupq_n_f32(1.0f), half = vdupq_n_f32(0.5f), c = vdupq_n_f32(0.044715f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(gate + i);
        const float32x4_t u = vmulq_n_f32(vfmaq_f32(x, c, vmulq_f32(vmulq_f32(x, x), x)), kGeluSqrt2OverPi);
        const float32x4_t g = vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, tanh_f32x4(u)));
        vst1q_f32(gate + i, vmulq_f32(g, vld1q_f32(up + i)));
    }
#endif
    for (; i < n; ++i) {
        const float x = gate[i];
        gate[i] = 0.5f * x * (1.0f + std::tanh(kGeluSqrt2OverPi * (x + 0.044715f * x * x * x))) * up[i];
    }
}

/// v[i] = cap * tanh(v[i] / cap)
inline void softcap_row(float* v, int64_t n, float cap) {
    const float inv = 1.0f / cap;
    int64_t i = 0;
#if WG_SIMD_ACT_NEON
    for (; i + 4 <= n; i += 4) vst1q_f32(v + i, vmulq_n_f32(tanh_f32x4(vmulq_n_f32(vld1q_f32(v + i), inv)), cap));
#endif
    for (; i < n; ++i) v[i] = cap * std::tanh(v[i] * inv);
}

/// Sum of squares accumulated in f64.
inline double sum_squares_f64(const float* x, int64_t n) {
    int64_t i = 0;
    double ss = 0.0;
#if WG_SIMD_ACT_NEON
    float64x2_t a = vdupq_n_f64(0.0), b = a, c = a, d = a;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
        const float64x2_t p0 = vcvt_f64_f32(vget_low_f32(v0)), p1 = vcvt_high_f64_f32(v0);
        const float64x2_t p2 = vcvt_f64_f32(vget_low_f32(v1)), p3 = vcvt_high_f64_f32(v1);
        a = vfmaq_f64(a, p0, p0);
        b = vfmaq_f64(b, p1, p1);
        c = vfmaq_f64(c, p2, p2);
        d = vfmaq_f64(d, p3, p3);
    }
    ss = vaddvq_f64(vaddq_f64(vaddq_f64(a, b), vaddq_f64(c, d)));
#endif
    for (; i < n; ++i) ss += (double)x[i] * x[i];
    return ss;
}

}
