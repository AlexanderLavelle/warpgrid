#pragma once

#include "gguf_loader.hpp"

namespace ink {
namespace gguf {

using Q8Tile4x1Fn = void (*)(const uint8_t* const* rows, const Q8ActRow& x, int64_t K, float* out);

#if WG_GGUF_ARM64_TILE

/// Per-block scales and minimums of four weight rows, one lane per row.
struct Q8TileScales {
    float32x4_t scl[8];
    float32x4_t mnc[8];
};

inline void q8_tile_widen_k4(uint32x4_t by_row, float32x4_t d, float32x4_t* out) {
    static const uint8_t kTranspose[16] = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    const uint8x16_t t = vqtbl1q_u8(vreinterpretq_u8_u32(by_row), vld1q_u8(kTranspose));
    const uint16x8_t lo = vmovl_u8(vget_low_u8(t)), hi = vmovl_high_u8(t);
    out[0] = vmulq_f32(d, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))));
    out[1] = vmulq_f32(d, vcvtq_f32_u32(vmovl_high_u16(lo)));
    out[2] = vmulq_f32(d, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))));
    out[3] = vmulq_f32(d, vcvtq_f32_u32(vmovl_high_u16(hi)));
}

/// Decodes the Q4_K / Q5_K superblock headers of four rows into row-lane scales and minimums.
inline void q8_tile_scales_k4(const uint8_t* const* p, Q8TileScales& s) {
    const uint32x4_t h0 = vreinterpretq_u32_u8(vld1q_u8(p[0])), h1 = vreinterpretq_u32_u8(vld1q_u8(p[1]));
    const uint32x4_t h2 = vreinterpretq_u32_u8(vld1q_u8(p[2])), h3 = vreinterpretq_u32_u8(vld1q_u8(p[3]));
    const uint64x2_t a = vreinterpretq_u64_u32(vtrn1q_u32(h0, h1)), b = vreinterpretq_u64_u32(vtrn1q_u32(h2, h3));
    const uint64x2_t c = vreinterpretq_u64_u32(vtrn2q_u32(h0, h1)), e = vreinterpretq_u64_u32(vtrn2q_u32(h2, h3));
    const uint16x8_t dd = vreinterpretq_u16_u64(vtrn1q_u64(a, b));
    const uint32x4_t u0 = vreinterpretq_u32_u64(vtrn1q_u64(c, e));
    const uint32x4_t u1 = vreinterpretq_u32_u64(vtrn2q_u64(a, b));
    const uint32x4_t u2 = vreinterpretq_u32_u64(vtrn2q_u64(c, e));
    const float32x4_t d = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(vuzp1q_u16(dd, dd))));
    const float32x4_t dmin = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(vuzp2q_u16(dd, dd))));
    const uint32x4_t k6 = vdupq_n_u32(0x3f3f3f3fu), k4 = vdupq_n_u32(0x0f0f0f0fu), k2 = vdupq_n_u32(0x03030303u);
    q8_tile_widen_k4(vandq_u32(u0, k6), d, s.scl);
    q8_tile_widen_k4(vorrq_u32(vandq_u32(u2, k4), vshlq_n_u32(vandq_u32(vshrq_n_u32(u0, 6), k2), 4)), d, s.scl + 4);
    q8_tile_widen_k4(vandq_u32(u1, k6), dmin, s.mnc);
    q8_tile_widen_k4(vorrq_u32(vandq_u32(vshrq_n_u32(u2, 4), k4), vshlq_n_u32(vandq_u32(vshrq_n_u32(u1, 6), k2), 4)),
                     dmin, s.mnc + 4);
}

/// Signed weight bytes of one row for 32-element block j of a Q6_K superblock.
inline void q8_tile_load_q6k(const uint8_t* p, int j, int8x16_t& w0, int8x16_t& w1) {
    const int half = j >> 2, g = j & 3;
    const uint8_t* ql = p + 64 * half + ((g & 1) ? 32 : 0);
    const uint8_t* qh = p + 128 + 32 * half;
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m30 = vdupq_n_u8(0x30);
    const int8x16_t sh = vdupq_n_s8((int8_t)(4 - 2 * g)), k32 = vdupq_n_s8(32);
    uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
    if (g < 2) {
        l0 = vandq_u8(l0, m4);
        l1 = vandq_u8(l1, m4);
    } else {
        l0 = vshrq_n_u8(l0, 4);
        l1 = vshrq_n_u8(l1, 4);
    }
    const uint8x16_t h0 = vandq_u8(vshlq_u8(vld1q_u8(qh), sh), m30);
    const uint8x16_t h1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), sh), m30);
    w0 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l0, h0)), k32);
    w1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l1, h1)), k32);
}

/// Weight, scale and layout access for four rows of one quantisation group.
template <int kType>
struct Q8TileRows {
    static constexpr bool kQ4K = kType == GGML_Q4_K;
    static constexpr bool kQ6 = kType == GGML_Q6_K;
    static constexpr bool kGroup256 = kQ4K || kQ6 || kType == GGML_Q5_K;
    static constexpr bool kMin = kQ4K || kType == GGML_Q5_K || kType == GGML_Q4_1 || kType == GGML_Q5_1;
    static constexpr bool kDirect = kQ4K || kQ6;
    static constexpr int G = kGroup256 ? 8 : 1;

    const uint8_t* p[4];
    Q8TileScales s;
    int32x4_t sc6[16];
    alignas(16) int8_t wb[kDirect ? 1 : 4][kDirect ? 1 : G * 32];

    inline __attribute__((always_inline)) void open(const uint8_t* const* rows, size_t off) {
        for (int r = 0; r < 4; ++r) p[r] = rows[r] + off;
        if constexpr (kQ4K) {
            q8_tile_scales_k4(p, s);
        } else if constexpr (kQ6) {
            float d[4];
            for (int r = 0; r < 4; ++r) d[r] = f16_scale(p[r] + 208);
            s.scl[0] = vld1q_f32(d);
            const int8x16_t c0 = vld1q_s8(reinterpret_cast<const int8_t*>(p[0] + 192));
            const int8x16_t c1 = vld1q_s8(reinterpret_cast<const int8_t*>(p[1] + 192));
            const int8x16_t c2 = vld1q_s8(reinterpret_cast<const int8_t*>(p[2] + 192));
            const int8x16_t c3 = vld1q_s8(reinterpret_cast<const int8_t*>(p[3] + 192));
            const int8x16x2_t a = vzipq_s8(c0, c2), b = vzipq_s8(c1, c3);
            for (int h = 0; h < 2; ++h) {
                const int8x16x2_t t = vzipq_s8(a.val[h], b.val[h]);
                for (int q = 0; q < 2; ++q) {
                    const int16x8_t lo = vmovl_s8(vget_low_s8(t.val[q])), hi = vmovl_high_s8(t.val[q]);
                    sc6[8 * h + 4 * q + 0] = vmovl_s16(vget_low_s16(lo));
                    sc6[8 * h + 4 * q + 1] = vmovl_high_s16(lo);
                    sc6[8 * h + 4 * q + 2] = vmovl_s16(vget_low_s16(hi));
                    sc6[8 * h + 4 * q + 3] = vmovl_high_s16(hi);
                }
            }
        } else {
            alignas(16) float sc[4][8] = {}, mn[4][8] = {};
            int32_t unused[16];
            for (int r = 0; r < 4; ++r) q8_gemm_decode_signed<kType>(p[r], wb[r], sc[r], mn[r], unused);
            for (int j = 0; j < G; ++j) {
                const float a[4] = {sc[0][j], sc[1][j], sc[2][j], sc[3][j]};
                const float m[4] = {mn[0][j], mn[1][j], mn[2][j], mn[3][j]};
                s.scl[j] = vld1q_f32(a);
                s.mnc[j] = vld1q_f32(m);
            }
        }
    }
    inline __attribute__((always_inline)) float32x4_t scale(int j) const { return s.scl[kQ6 ? 0 : j]; }
    inline __attribute__((always_inline)) void weights(int r, int j, int8x16_t& w0, int8x16_t& w1) const {
        if constexpr (kQ4K) {
            const uint8_t* q = p[r] + 16 + 32 * (j >> 1);
            const uint8x16_t v0 = vld1q_u8(q), v1 = vld1q_u8(q + 16);
            if (j & 1) {
                w0 = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));
                w1 = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));
            } else {
                const uint8x16_t m4 = vdupq_n_u8(0x0F);
                w0 = vreinterpretq_s8_u8(vandq_u8(v0, m4));
                w1 = vreinterpretq_s8_u8(vandq_u8(v1, m4));
            }
        } else if constexpr (kQ6) {
            q8_tile_load_q6k(p[r], j, w0, w1);
        } else {
            w0 = vld1q_s8(wb[r] + 32 * j);
            w1 = vld1q_s8(wb[r] + 32 * j + 16);
        }
    }
};

/// Four weight rows x one token with SDOT: out[r].
template <int kType>
void q8_tile_4x1_kernel(const uint8_t* const* rows, const Q8ActRow& x, int64_t K, float* out) {
    using R = Q8TileRows<kType>;
    constexpr size_t kGB = q8_gemm_group_bytes<kType>();
    const int64_t ngroups = K / (32 * R::G);
    const int32x4_t zero = vdupq_n_s32(0);
    float32x4_t acc = vdupq_n_f32(0.0f), mins = vdupq_n_f32(0.0f);
    R w;
    for (int64_t g = 0; g < ngroups; ++g) {
        w.open(rows, (size_t)g * kGB);
#pragma GCC unroll 8
        for (int j = 0; j < R::G; ++j) {
            const int64_t b = g * R::G + j;
            const int8x16_t y0 = vld1q_s8(x.q + b * 32), y1 = vld1q_s8(x.q + b * 32 + 16);
            int32x4_t a[4], c[4];
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r) {
                int8x16_t w0, w1;
                w.weights(r, j, w0, w1);
                a[r] = vdotq_s32(zero, w0, y0);
                if constexpr (R::kQ6) c[r] = vdotq_s32(zero, w1, y1);
                else a[r] = vdotq_s32(a[r], w1, y1);
            }
            int32x4_t isum = vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3]));
            if constexpr (R::kQ6) {
                const int32x4_t hi = vpaddq_s32(vpaddq_s32(c[0], c[1]), vpaddq_s32(c[2], c[3]));
                isum = vmlaq_s32(vmulq_s32(isum, w.sc6[2 * j]), hi, w.sc6[2 * j + 1]);
            }
            acc = vfmaq_f32(acc, vmulq_n_f32(w.scale(j), x.d[b]), vcvtq_f32_s32(isum));
            if constexpr (R::kMin) mins = vfmaq_n_f32(mins, w.s.mnc[j], x.s[b]);
        }
    }
    vst1q_f32(out, R::kGroup256 ? vsubq_f32(acc, mins) : vaddq_f32(acc, mins));
}

/// Four weight rows x NP token pairs with SMMLA over a pair-interleaved panel: out[8 * r + t].
template <int kType, int NP>
void q8_tile_4xn_kernel(const uint8_t* const* rows, const Q8Panel& x, int64_t K, float* out) {
    using R = Q8TileRows<kType>;
    constexpr size_t kGB = q8_gemm_group_bytes<kType>();
    constexpr int NV = (NP + 1) / 2;
    const int64_t ngroups = K / (32 * R::G);
    float32x4_t acc[4][NV], mins[4][NV];
    for (int r = 0; r < 4; ++r) {
        for (int v = 0; v < NV; ++v) acc[r][v] = mins[r][v] = vdupq_n_f32(0.0f);
    }
    R w;
    for (int64_t g = 0; g < ngroups; ++g) {
        w.open(rows, (size_t)g * kGB);
#pragma GCC unroll 8
        for (int j = 0; j < R::G; ++j) {
            const int64_t b = g * R::G + j;
            const int8_t* aq = x.q + b * 256;
            int32x4_t m[2][NP], h[2][NP];
#pragma GCC unroll 2
            for (int rp = 0; rp < 2; ++rp) {
                int8x16_t a0, a1, b0, b1;
                w.weights(2 * rp, j, a0, a1);
                w.weights(2 * rp + 1, j, b0, b1);
                const int8x16_t wk[4] = {
                    vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a0), vreinterpretq_s64_s8(b0))),
                    vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a0), vreinterpretq_s64_s8(b0))),
                    vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a1), vreinterpretq_s64_s8(b1))),
                    vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a1), vreinterpretq_s64_s8(b1)))};
#pragma GCC unroll 4
                for (int t = 0; t < NP; ++t) {
                    int32x4_t v = vmmlaq_s32(vdupq_n_s32(0), wk[0], vld1q_s8(aq + 16 * t));
                    v = vmmlaq_s32(v, wk[1], vld1q_s8(aq + 64 + 16 * t));
                    if constexpr (R::kQ6) {
                        int32x4_t u = vmmlaq_s32(vdupq_n_s32(0), wk[2], vld1q_s8(aq + 128 + 16 * t));
                        h[rp][t] = vmmlaq_s32(u, wk[3], vld1q_s8(aq + 192 + 16 * t));
                    } else {
                        v = vmmlaq_s32(v, wk[2], vld1q_s8(aq + 128 + 16 * t));
                        v = vmmlaq_s32(v, wk[3], vld1q_s8(aq + 192 + 16 * t));
                    }
                    m[rp][t] = v;
                }
            }
            const float32x4_t scl = w.scale(j);
            auto row_sums = [](const int32x4_t* q, int v, bool odd) __attribute__((always_inline)) {
                const int64x2_t lo = vreinterpretq_s64_s32(q[2 * v]);
                const int64x2_t hi = vreinterpretq_s64_s32(q[std::min(2 * v + 1, NP - 1)]);
                return vreinterpretq_s32_s64(odd ? vzip2q_s64(lo, hi) : vzip1q_s64(lo, hi));
            };
#pragma GCC unroll 2
            for (int v = 0; v < NV; ++v) {
                const float32x4_t dv = vld1q_f32(x.d + b * 8 + 4 * v);
                const float32x4_t sd[4] = {vmulq_laneq_f32(dv, scl, 0), vmulq_laneq_f32(dv, scl, 1),
                                           vmulq_laneq_f32(dv, scl, 2), vmulq_laneq_f32(dv, scl, 3)};
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r) {
                    int32x4_t isum = row_sums(m[r >> 1], v, (r & 1) != 0);
                    if constexpr (R::kQ6) {
                        const int32x4_t hs = row_sums(h[r >> 1], v, (r & 1) != 0);
                        const int32x4_t c0 = vdupq_n_s32(w.sc6[2 * j][r]), c1 = vdupq_n_s32(w.sc6[2 * j + 1][r]);
                        isum = vmlaq_s32(vmulq_s32(isum, c0), hs, c1);
                    }
                    acc[r][v] = vfmaq_f32(acc[r][v], sd[r], vcvtq_f32_s32(isum));
                }
                if constexpr (R::kMin) {
                    const float32x4_t sv = vld1q_f32(x.s + b * 8 + 4 * v), mn = w.s.mnc[j];
                    mins[0][v] = vfmaq_laneq_f32(mins[0][v], sv, mn, 0);
                    mins[1][v] = vfmaq_laneq_f32(mins[1][v], sv, mn, 1);
                    mins[2][v] = vfmaq_laneq_f32(mins[2][v], sv, mn, 2);
                    mins[3][v] = vfmaq_laneq_f32(mins[3][v], sv, mn, 3);
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int v = 0; v < NV; ++v) {
            vst1q_f32(out + 8 * r + 4 * v,
                      R::kGroup256 ? vsubq_f32(acc[r][v], mins[r][v]) : vaddq_f32(acc[r][v], mins[r][v]));
        }
    }
}

template <int kType>
inline Q8GemmFn q8_tile_4xn_pick(int nt) {
    switch ((nt + 1) / 2) {
        case 1: return &q8_tile_4xn_kernel<kType, 1>;
        case 2: return &q8_tile_4xn_kernel<kType, 2>;
        case 3: return &q8_tile_4xn_kernel<kType, 3>;
        default: return &q8_tile_4xn_kernel<kType, 4>;
    }
}
#endif

/// SDOT kernel for four rows x one token, or nullptr when this build or type has none.
inline Q8Tile4x1Fn q8_tile_4x1_fn(uint32_t type) {
#if WG_GGUF_ARM64_TILE
    switch (type) {
        case GGML_Q4_0: return &q8_tile_4x1_kernel<GGML_Q4_0>;
        case GGML_Q4_1: return &q8_tile_4x1_kernel<GGML_Q4_1>;
        case GGML_Q5_0: return &q8_tile_4x1_kernel<GGML_Q5_0>;
        case GGML_Q5_1: return &q8_tile_4x1_kernel<GGML_Q5_1>;
        case GGML_Q8_0: return &q8_tile_4x1_kernel<GGML_Q8_0>;
        case GGML_Q4_K: return &q8_tile_4x1_kernel<GGML_Q4_K>;
        case GGML_Q5_K: return &q8_tile_4x1_kernel<GGML_Q5_K>;
        case GGML_Q6_K: return &q8_tile_4x1_kernel<GGML_Q6_K>;
        default: return nullptr;
    }
#else
    (void)type;
    return nullptr;
#endif
}

/// SMMLA kernel for four rows x nt (1..8) tokens of a tiled panel, or nullptr when unavailable.
inline Q8GemmFn q8_tile_4xn_fn(uint32_t type, int nt) {
#if WG_GGUF_ARM64_TILE
    switch (type) {
        case GGML_Q4_0: return q8_tile_4xn_pick<GGML_Q4_0>(nt);
        case GGML_Q4_1: return q8_tile_4xn_pick<GGML_Q4_1>(nt);
        case GGML_Q5_0: return q8_tile_4xn_pick<GGML_Q5_0>(nt);
        case GGML_Q5_1: return q8_tile_4xn_pick<GGML_Q5_1>(nt);
        case GGML_Q8_0: return q8_tile_4xn_pick<GGML_Q8_0>(nt);
        case GGML_Q4_K: return q8_tile_4xn_pick<GGML_Q4_K>(nt);
        case GGML_Q5_K: return q8_tile_4xn_pick<GGML_Q5_K>(nt);
        case GGML_Q6_K: return q8_tile_4xn_pick<GGML_Q6_K>(nt);
        default: return nullptr;
    }
#else
    (void)type;
    (void)nt;
    return nullptr;
#endif
}

/// Whether the SDOT/SMMLA tiles should serve this request. SME2 is one unit shared by the whole CPU cluster
/// on Linux and Android SoCs, so automatic selection prefers per-core SMMLA there.
inline bool q8_tile_preferred(int requested, const Q8IsaCaps& caps, bool sme_unit_shared) {
    if (!caps.neon_dot || !caps.neon_i8mm) return false;
    const Q8Isa isa = q8_resolve_isa(requested, caps);
    if (isa == Q8Isa::NeonI8mm) return true;
    return requested < 0 && isa == Q8Isa::NeonSme2 && sme_unit_shared;
}

/// Test and diagnostics hook: -1 = automatic, 0 = tiles off, 1 = tiles on where the CPU has them.
inline int& q8_tile_override() {
    static int mode = -1;
    return mode;
}

inline bool q8_tile_active() {
#if WG_GGUF_ARM64_TILE
    if (q8_tile_override() == 0) return false;
    if (q8_tile_override() == 1) return q8_isa_caps().neon_dot && q8_isa_caps().neon_i8mm;
#if defined(__linux__)
    constexpr bool kSmeUnitShared = true;
#else
    constexpr bool kSmeUnitShared = false;
#endif
    return q8_tile_preferred(q8_isa_override(), q8_isa_caps(), kSmeUnitShared);
#else
    return false;
#endif
}

}
}
