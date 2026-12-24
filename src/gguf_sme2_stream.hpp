#pragma once

#include "gguf_arm64_tile.hpp"

#include <atomic>

#if WG_GGUF_ARM64_TILE && WG_GGUF_SME2
#define WG_GGUF_SME2_STREAM 1
#else
#define WG_GGUF_SME2_STREAM 0
#endif

namespace ink {
namespace gguf {

constexpr int kSmeRows = 16;
constexpr int kSmeTokens = 32;
constexpr int kSmeMinT = 16;

/// Rows [0, N) handed out from both ends: the SME2 lane takes 16-row blocks from the front, SMMLA lanes take
/// 4-row tiles from the back and leave a short tail to the faster SME2 lane.
class RowSplit {
public:
    explicit RowSplit(int64_t n) : span_((uint64_t)n) {}
    bool take_front(int64_t want, int64_t& n0, int64_t& n1) {
        uint64_t cur = span_.load(std::memory_order_relaxed);
        for (;;) {
            const int64_t lo = (int64_t)(cur >> 32), hi = (int64_t)(cur & 0xffffffffu);
            if (lo >= hi) return false;
            const int64_t end = std::min(hi, lo + want);
            if (span_.compare_exchange_weak(cur, ((uint64_t)end << 32) | (uint64_t)hi, std::memory_order_relaxed)) {
                n0 = lo;
                n1 = end;
                return true;
            }
        }
    }
    bool take_back(int64_t want, int64_t leave, int64_t& n0, int64_t& n1) {
        uint64_t cur = span_.load(std::memory_order_relaxed);
        for (;;) {
            const int64_t lo = (int64_t)(cur >> 32), hi = (int64_t)(cur & 0xffffffffu);
            if (hi - lo <= leave) return false;
            const int64_t start = std::max(lo, (hi - 1) / want * want);
            if (span_.compare_exchange_weak(cur, ((uint64_t)lo << 32) | (uint64_t)start, std::memory_order_relaxed)) {
                n0 = start;
                n1 = hi;
                return true;
            }
        }
    }

private:
    std::atomic<uint64_t> span_;
};

/// 64-byte aligned scratch storage that only grows.
class AlignedScratch {
public:
    uint8_t* reserve(size_t bytes) {
        if (raw_.size() < bytes + 64) raw_.resize(bytes + 64);
        return data();
    }
    uint8_t* data() { return raw_.data() + pad(); }
    const uint8_t* data() const { return raw_.data() + pad(); }

private:
    size_t pad() const { return (64 - (reinterpret_cast<uintptr_t>(raw_.data()) & 63)) & 63; }
    std::vector<uint8_t> raw_;
};

inline bool sme2_stream_supported(uint32_t type) {
#if WG_GGUF_SME2_STREAM
    return type == GGML_Q4_K || type == GGML_Q6_K;
#else
    (void)type;
    return false;
#endif
}

inline bool sme2_stream_available() {
#if WG_GGUF_SME2_STREAM
    static const bool ok = q8_isa_caps().neon_sme2 && sme2_svl_bytes() == 64;
    return ok;
#else
    return false;
#endif
}

/// Activations of 32-token panels in SMOPA order. Q4_K keeps int8 in 4-element groups, Q6_K widens to int16
/// in 2-element groups because its weights are premultiplied by their int8 block scales.
class Sme2ActPanels {
public:
    void resize(int T, int64_t K, uint32_t type) {
        T_ = T;
        K_ = K;
        wide_ = type == GGML_Q6_K;
        panels_ = (T + kSmeTokens - 1) / kSmeTokens;
        const size_t n = (size_t)panels_ * (size_t)(K / 32);
        q_.reserve(n * tile_bytes());
        d_.reserve(n * kSmeTokens * sizeof(float));
        s_.reserve(n * kSmeTokens * sizeof(float));
    }
    int panels() const { return panels_; }
    int64_t K() const { return K_; }
    void pack(const Q8ActBuffer& A, int p) {
        const int64_t nb = K_ / 32;
        const int t0 = p * kSmeTokens, nt = std::min(kSmeTokens, T_ - t0);
        int8_t* q = q_.data() ? reinterpret_cast<int8_t*>(q_.data()) + (size_t)p * (size_t)nb * tile_bytes() : nullptr;
        float* d = reinterpret_cast<float*>(d_.data()) + (size_t)p * (size_t)nb * kSmeTokens;
        float* s = reinterpret_cast<float*>(s_.data()) + (size_t)p * (size_t)nb * kSmeTokens;
        if (nt < kSmeTokens) {
            std::memset(q, 0, (size_t)nb * tile_bytes());
            std::memset(d, 0, (size_t)nb * kSmeTokens * sizeof(float));
            std::memset(s, 0, (size_t)nb * kSmeTokens * sizeof(float));
        }
        for (int t = 0; t < nt; ++t) {
            const Q8ActRow row = A.row(t0 + t);
            const size_t lane = (size_t)(t >> 4) * 64 + (size_t)(t & 15) * 4;
            for (int64_t b = 0; b < nb; ++b) {
                const int8_t* src = row.q + b * 32;
                int8_t* dst = q + (size_t)b * tile_bytes() + lane;
                if (wide_) {
                    for (int k = 0; k < 16; ++k) {
                        const int16_t pair[2] = {src[2 * k], src[2 * k + 1]};
                        std::memcpy(dst + 128 * k, pair, 4);
                    }
                } else {
                    for (int k = 0; k < 8; ++k) std::memcpy(dst + 128 * k, src + 4 * k, 4);
                }
                d[(size_t)b * kSmeTokens + (size_t)t] = row.d[b];
                s[(size_t)b * kSmeTokens + (size_t)t] = row.s[b];
            }
        }
    }
    const int8_t* q(int p) const {
        return reinterpret_cast<const int8_t*>(q_.data()) + (size_t)p * (size_t)(K_ / 32) * tile_bytes();
    }
    const float* d(int p) const { return reinterpret_cast<const float*>(d_.data()) + (size_t)p * (size_t)K_; }
    const float* s(int p) const { return reinterpret_cast<const float*>(s_.data()) + (size_t)p * (size_t)K_; }

private:
    size_t tile_bytes() const { return wide_ ? 2048 : 1024; }
    AlignedScratch q_, d_, s_;
    int T_ = 0, panels_ = 0;
    int64_t K_ = 0;
    bool wide_ = false;
};

#if WG_GGUF_SME2_STREAM
#define WG_SME_CLOBBERS                                                                                              \
    "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "cc", "memory", "p0", "p1", "p8", "v0",       \
        "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",        \
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

/// Transposes 16 strided rows of n x 64 Q4_K nibble bytes into SMOPA weight vectors [block][k][16 rows][4].
inline __attribute__((noinline)) void sme2_unpack_q4k(const uint8_t* rows, size_t stride, int8_t* dst, int64_t groups) {
    asm volatile(
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p1.s\n"
        "ptrue pn8.b\n"
        "mov z31.b, #15\n"
        "mov x9, %[g]\n"
        "mov x10, %[src]\n"
        "mov x11, %[dst]\n"
        "1:\n"
        "add x13, x10, #16\n"
        "mov x15, #2\n"
        "2:\n"
        "mov x14, x13\n"
        "mov w12, #0\n"
        "3:\n"
        "ld1w {za0h.s[w12, 0]}, p1/z, [x14]\n"
        "add x14, x14, %[st]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lo 3b\n"
        "mov w12, #0\n"
        "4:\n"
        "mova {z0.s-z3.s}, za0v.s[w12, 0:3]\n"
        "add w12, w12, #4\n"
        "mova {z4.s-z7.s}, za0v.s[w12, 0:3]\n"
        "add w12, w12, #4\n"
        "and z16.d, z0.d, z31.d\n"
        "and z17.d, z1.d, z31.d\n"
        "and z18.d, z2.d, z31.d\n"
        "and z19.d, z3.d, z31.d\n"
        "and z20.d, z4.d, z31.d\n"
        "and z21.d, z5.d, z31.d\n"
        "and z22.d, z6.d, z31.d\n"
        "and z23.d, z7.d, z31.d\n"
        "lsr z24.b, z0.b, #4\n"
        "lsr z25.b, z1.b, #4\n"
        "lsr z26.b, z2.b, #4\n"
        "lsr z27.b, z3.b, #4\n"
        "lsr z28.b, z4.b, #4\n"
        "lsr z29.b, z5.b, #4\n"
        "lsr z30.b, z6.b, #4\n"
        "lsr z8.b, z7.b, #4\n"
        "st1b {z16.b-z19.b}, pn8, [x11]\n"
        "st1b {z20.b-z23.b}, pn8, [x11, #4, mul vl]\n"
        "st1b {z24.b-z27.b}, pn8, [x11, #8, mul vl]\n"
        "ptrue p0.b\n"
        "add x16, x11, #768\n"
        "st1b {z28.b}, p0, [x16]\n"
        "st1b {z29.b}, p0, [x16, #1, mul vl]\n"
        "st1b {z30.b}, p0, [x16, #2, mul vl]\n"
        "st1b {z8.b}, p0, [x16, #3, mul vl]\n"
        "add x11, x11, #1024\n"
        "cmp w12, #16\n"
        "b.lo 4b\n"
        "add x13, x13, #64\n"
        "subs x15, x15, #1\n"
        "b.ne 2b\n"
        "add x10, x10, #144\n"
        "subs x9, x9, #1\n"
        "b.ne 1b\n"
        "smstop\n"
        :
        : [src] "r"(rows), [st] "r"(stride), [dst] "r"(dst), [g] "r"(groups)
        : WG_SME_CLOBBERS);
}

/// Transposes n consecutive 16 x 16 matrices of 32-bit words.
inline __attribute__((noinline)) void sme2_transpose_words(const void* src, void* dst, int64_t n) {
    asm volatile(
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue pn8.b\n"
        "mov x9, %[n]\n"
        "mov x10, %[src]\n"
        "mov x11, %[dst]\n"
        "1:\n"
        "mov w12, #0\n"
        "2:\n"
        "ld1b {z0.b-z3.b}, pn8/z, [x10]\n"
        "mova za0h.s[w12, 0:3], {z0.s-z3.s}\n"
        "add x10, x10, #256\n"
        "add w12, w12, #4\n"
        "cmp w12, #16\n"
        "b.lo 2b\n"
        "mov w12, #0\n"
        "3:\n"
        "mova {z0.s-z3.s}, za0v.s[w12, 0:3]\n"
        "st1b {z0.b-z3.b}, pn8, [x11]\n"
        "add x11, x11, #256\n"
        "add w12, w12, #4\n"
        "cmp w12, #16\n"
        "b.lo 3b\n"
        "subs x9, x9, #1\n"
        "b.ne 1b\n"
        "smstop\n"
        :
        : [src] "r"(src), [dst] "r"(dst), [n] "r"(n)
        : WG_SME_CLOBBERS);
}

#define WG_SME_LOAD_W(off0, off1)                                                                                    \
    "ld1b {z0.b-z3.b}, pn8/z, [x10, #" off0 ", mul vl]\n"                                                            \
    "ld1b {z4.b-z7.b}, pn8/z, [x10, #" off1 ", mul vl]\n"
#define WG_SME_LOAD_A(o0, o1, o2, o3)                                                                                \
    "ld1b {z16.b-z19.b}, pn8/z, [x11, #" o0 ", mul vl]\n"                                                            \
    "ld1b {z20.b-z23.b}, pn8/z, [x11, #" o1 ", mul vl]\n"                                                            \
    "ld1b {z24.b-z27.b}, pn8/z, [x11, #" o2 ", mul vl]\n"                                                            \
    "ld1b {z28.b-z31.b}, pn8/z, [x11, #" o3 ", mul vl]\n"
#define WG_SME_MOPA(e, w, a0, a1)                                                                                    \
    "smopa za0.s, p0/m, p0/m, z" w "." e ", z" a0 "." e "\n"                                                         \
    "smopa za1.s, p0/m, p0/m, z" w "." e ", z" a1 "." e "\n"
#define WG_SME_MOPA8(e)                                                                                              \
    WG_SME_MOPA(e, "0", "16", "17") WG_SME_MOPA(e, "1", "18", "19") WG_SME_MOPA(e, "2", "20", "21")                  \
    WG_SME_MOPA(e, "3", "22", "23") WG_SME_MOPA(e, "4", "24", "25") WG_SME_MOPA(e, "5", "26", "27")                  \
    WG_SME_MOPA(e, "6", "28", "29") WG_SME_MOPA(e, "7", "30", "31")
#define WG_SME_SCALE_ROWS(w, o, i0, i1, a0, a1, q)                                                                   \
    "ld1rqw {z0.s}, p1/z, [x13, #" q "]\n"                                                                           \
    "mova {z16.d-z19.d}, za.d[" w ", " i0 ", vgx4]\n"                                                                \
    "mova {z20.d-z23.d}, za.d[" w ", " i1 ", vgx4]\n"                                                                \
    "scvtf {z16.s-z19.s}, {z16.s-z19.s}\n"                                                                           \
    "scvtf {z20.s-z23.s}, {z20.s-z23.s}\n"                                                                           \
    "fmul z24.s, z8.s, z0.s[0]\n"                                                                                    \
    "fmul z25.s, z8.s, z0.s[1]\n"                                                                                    \
    "fmul z26.s, z8.s, z0.s[2]\n"                                                                                    \
    "fmul z27.s, z8.s, z0.s[3]\n"                                                                                    \
    "fmul z28.s, z9.s, z0.s[0]\n"                                                                                    \
    "fmul z29.s, z9.s, z0.s[1]\n"                                                                                    \
    "fmul z30.s, z9.s, z0.s[2]\n"                                                                                    \
    "fmul z31.s, z9.s, z0.s[3]\n"                                                                                    \
    "fmla za.s[" w ", " a0 ", vgx4], {z16.s-z19.s}, {z24.s-z27.s}\n"                                                 \
    "fmla za.s[" w ", " a1 ", vgx4], {z20.s-z23.s}, {z28.s-z31.s}\n"
#define WG_SME_KERNEL(NAME, MULTIPLY, W_STEP, A_STEP)                                                                \
    inline __attribute__((noinline)) void NAME(const int8_t* w, const int8_t* a, const float* scl, const float* d,   \
                                               const float* mnc, const float* s, int64_t nb, float* out) {           \
        asm volatile(                                                                                                \
            ".arch_extension sme2\n"                                                                                 \
            "smstart\n"                                                                                              \
            "ptrue p0.b\n"                                                                                           \
            "ptrue p1.s\n"                                                                                           \
            "ptrue pn8.b\n"                                                                                          \
            "zero {za}\n"                                                                                            \
            "mov w8, #0\n"                                                                                           \
            "mov w9, #8\n"                                                                                           \
            "mov x10, %[w]\n"                                                                                        \
            "mov x11, %[a]\n"                                                                                        \
            "mov x13, %[scl]\n"                                                                                      \
            "mov x14, %[d]\n"                                                                                        \
            "mov x15, %[nb]\n"                                                                                       \
            "1:\n"                                                                                                   \
            "zero {za0.s, za1.s}\n" MULTIPLY                                                                         \
            "ld1b {z8.b-z9.b}, pn8/z, [x14]\n"                                                                       \
            WG_SME_SCALE_ROWS("w8", "", "0", "1", "2", "3", "0")                                                     \
            WG_SME_SCALE_ROWS("w8", "", "4", "5", "6", "7", "16")                                                    \
            WG_SME_SCALE_ROWS("w9", "", "0", "1", "2", "3", "32")                                                    \
            WG_SME_SCALE_ROWS("w9", "", "4", "5", "6", "7", "48")                                                    \
            "add x10, x10, #" W_STEP "\n"                                                                            \
            "add x11, x11, #" A_STEP "\n"                                                                            \
            "add x13, x13, #64\n"                                                                                    \
            "add x14, x14, #128\n"                                                                                   \
            "subs x15, x15, #1\n"                                                                                    \
            "b.ne 1b\n"                                                                                              \
            "zero {za0.s, za1.s}\n"                                                                                  \
            "cbz %[mnc], 3f\n"                                                                                       \
            "mov x10, %[mnc]\n"                                                                                      \
            "mov x11, %[s]\n"                                                                                        \
            "mov x15, %[nb]\n"                                                                                       \
            "2:\n"                                                                                                   \
            "ld1w {z0.s}, p1/z, [x10]\n"                                                                             \
            "ld1b {z2.b-z3.b}, pn8/z, [x11]\n"                                                                       \
            "fmopa za0.s, p1/m, p1/m, z0.s, z2.s\n"                                                                  \
            "fmopa za1.s, p1/m, p1/m, z0.s, z3.s\n"                                                                  \
            "add x10, x10, #64\n"                                                                                    \
            "add x11, x11, #128\n"                                                                                   \
            "subs x15, x15, #1\n"                                                                                    \
            "b.ne 2b\n"                                                                                              \
            "3:\n"                                                                                                   \
            "mov x10, %[out]\n"                                                                                      \
            "add x11, x10, #1024\n"                                                                                  \
            "mov w12, #0\n"                                                                                          \
            "4:\n"                                                                                                   \
            "mova {z0.s-z3.s}, za2v.s[w12, 0:3]\n"                                                                   \
            "mova {z4.s-z7.s}, za0v.s[w12, 0:3]\n"                                                                   \
            "mova {z16.s-z19.s}, za3v.s[w12, 0:3]\n"                                                                 \
            "mova {z20.s-z23.s}, za1v.s[w12, 0:3]\n"                                                                 \
            "fsub z0.s, z0.s, z4.s\n"                                                                                \
            "fsub z1.s, z1.s, z5.s\n"                                                                                \
            "fsub z2.s, z2.s, z6.s\n"                                                                                \
            "fsub z3.s, z3.s, z7.s\n"                                                                                \
            "fsub z16.s, z16.s, z20.s\n"                                                                             \
            "fsub z17.s, z17.s, z21.s\n"                                                                             \
            "fsub z18.s, z18.s, z22.s\n"                                                                             \
            "fsub z19.s, z19.s, z23.s\n"                                                                             \
            "st1b {z0.b-z3.b}, pn8, [x10]\n"                                                                         \
            "st1b {z16.b-z19.b}, pn8, [x11]\n"                                                                       \
            "add x10, x10, #256\n"                                                                                   \
            "add x11, x11, #256\n"                                                                                   \
            "add w12, w12, #4\n"                                                                                     \
            "cmp w12, #16\n"                                                                                         \
            "b.lo 4b\n"                                                                                              \
            "smstop\n"                                                                                               \
            :                                                                                                        \
            : [w] "r"(w), [a] "r"(a), [scl] "r"(scl), [d] "r"(d), [mnc] "r"(mnc), [s] "r"(s), [nb] "r"(nb),          \
              [out] "r"(out)                                                                                         \
            : WG_SME_CLOBBERS);                                                                                      \
    }

WG_SME_KERNEL(sme2_stream_16x32_i8, WG_SME_LOAD_W("0", "4") WG_SME_LOAD_A("0", "4", "8", "12") WG_SME_MOPA8("b"),
              "512", "1024")
WG_SME_KERNEL(sme2_stream_16x32_i16,
              WG_SME_LOAD_W("0", "4") WG_SME_LOAD_A("0", "4", "8", "12") WG_SME_MOPA8("h")
              WG_SME_LOAD_W("8", "12") WG_SME_LOAD_A("16", "20", "24", "28") WG_SME_MOPA8("h"),
              "1024", "2048")

#undef WG_SME_KERNEL
#undef WG_SME_SCALE_ROWS
#undef WG_SME_MOPA8
#undef WG_SME_MOPA
#undef WG_SME_LOAD_A
#undef WG_SME_LOAD_W
#undef WG_SME_CLOBBERS
#endif

/// Sixteen weight rows decoded once into SMOPA order and reused by every token panel.
class Sme2WeightPack {
public:
    void prepare(uint32_t type, const uint8_t* rows, size_t stride, int64_t K) {
#if WG_GGUF_SME2_STREAM
        type_ = type;
        nb_ = K / 32;
        w_.reserve((size_t)nb_ * (type == GGML_Q6_K ? 1024 : 512));
        scl_.reserve((size_t)nb_ * 64);
        if (type == GGML_Q6_K) prepare_q6k(rows, stride);
        else prepare_q4k(rows, stride);
#else
        (void)type; (void)rows; (void)stride; (void)K;
#endif
    }
    uint32_t type() const { return type_; }
    int64_t blocks() const { return nb_; }
    const int8_t* w() const { return reinterpret_cast<const int8_t*>(w_.data()); }
    const float* scl() const { return reinterpret_cast<const float*>(scl_.data()); }
    const float* mnc() const { return type_ == GGML_Q6_K ? nullptr : reinterpret_cast<const float*>(mnc_.data()); }

private:
#if WG_GGUF_SME2_STREAM
    void prepare_q4k(const uint8_t* rows, size_t stride) {
        float* scl = reinterpret_cast<float*>(scl_.data());
        float* mnc = reinterpret_cast<float*>(mnc_.reserve((size_t)nb_ * 64));
        for (int64_t g = 0; g < nb_ / 8; ++g) {
            Q8TileScales q[4];
            for (int i = 0; i < 4; ++i) {
                const uint8_t* p[4];
                for (int r = 0; r < 4; ++r) p[r] = rows + (size_t)(4 * i + r) * stride + (size_t)g * kQ4_KBytes;
                q8_tile_scales_k4(p, q[i]);
            }
            for (int j = 0; j < 8; ++j) {
                const float32x4x4_t v = {{q[0].scl[j], q[1].scl[j], q[2].scl[j], q[3].scl[j]}};
                vst4q_f32(scl + (g * 8 + j) * 16, v);
                for (int i = 0; i < 4; ++i) vst1q_f32(mnc + (g * 8 + j) * 16 + 4 * i, q[i].mnc[j]);
            }
        }
        sme2_unpack_q4k(rows, stride, reinterpret_cast<int8_t*>(w_.data()), nb_ / 8);
    }
    void prepare_q6k(const uint8_t* rows, size_t stride) {
        float* scl = reinterpret_cast<float*>(scl_.data());
        int16_t* tmp = reinterpret_cast<int16_t*>(tmp_.reserve((size_t)nb_ * 1024));
        for (int r = 0; r < kSmeRows; ++r) {
            const int lane = (r & 3) * 4 + (r >> 2);
            for (int64_t g = 0; g < nb_ / 8; ++g) {
                const uint8_t* p = rows + (size_t)r * stride + (size_t)g * kQ6_KBytes;
                const float d = f16_scale(p + 208);
                for (int j = 0; j < 8; ++j) {
                    const int64_t b = g * 8 + j;
                    int8x16_t w0, w1;
                    q8_tile_load_q6k(p, j, w0, w1);
                    const int8x16_t c0 = vdupq_n_s8((int8_t)p[192 + 2 * j]), c1 = vdupq_n_s8((int8_t)p[193 + 2 * j]);
                    int16_t* dst = tmp + b * 512 + r * 32;
                    vst1q_s16(dst, vmull_s8(vget_low_s8(w0), vget_low_s8(c0)));
                    vst1q_s16(dst + 8, vmull_high_s8(w0, c0));
                    vst1q_s16(dst + 16, vmull_s8(vget_low_s8(w1), vget_low_s8(c1)));
                    vst1q_s16(dst + 24, vmull_high_s8(w1, c1));
                    scl[b * 16 + lane] = d;
                }
            }
        }
        sme2_transpose_words(tmp, w_.data(), nb_);
    }
#endif
    AlignedScratch w_, scl_, mnc_, tmp_;
    uint32_t type_ = 0;
    int64_t nb_ = 0;
};

/// out[t * 16 + r] for 16 prepared rows x token panel p; bit-identical to q8_dot_scalar.
inline void sme2_stream_gemm(const Sme2WeightPack& w, const Sme2ActPanels& a, int p, float* out) {
#if WG_GGUF_SME2_STREAM
    if (w.type() == GGML_Q6_K) sme2_stream_16x32_i16(w.w(), a.q(p), w.scl(), a.d(p), w.mnc(), a.s(p), w.blocks(), out);
    else sme2_stream_16x32_i8(w.w(), a.q(p), w.scl(), a.d(p), w.mnc(), a.s(p), w.blocks(), out);
#else
    (void)w; (void)a; (void)p; (void)out;
#endif
}

}
}
