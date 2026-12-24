#include "exl3_math.hpp"
#include "fitq_format.hpp"
#include "fitq2_format.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include "rocm/kernels_exl3.hpp"
#include "rocm/kernels_fitq.hpp"
#include "rocm/quant_skeleton.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_true(const char* name, bool ok) {
    if (ok) {
        ++g_pass;
        printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        printf("[FAIL] %s\n", name);
    }
}

void check_hip(hipError_t err, const char* expr) {
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error %s at %s\n", hipGetErrorString(err), expr);
        std::exit(2);
    }
}

#define CHECK_HIP(x) check_hip((x), #x)

void cpu_fwht_rot(
    const float* x,
    const uint32_t* sign_bits,
    float* y,
    uint32_t M,
    uint32_t D,
    uint32_t B,
    bool is_inv) {
    if (B <= 1u) {
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t i = 0u; i < D; ++i) {
                float v = x[static_cast<size_t>(m) * D + i];
                if (sign_bits != nullptr && (((sign_bits[i >> 5u] >> (i & 31u)) & 1u) != 0u)) v = -v;
                y[static_cast<size_t>(m) * D + i] = v;
            }
        }
        return;
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(B));
    std::vector<float> buf(B);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xrow = x + static_cast<size_t>(m) * D;
        float* yrow = y + static_cast<size_t>(m) * D;
        for (uint32_t base = 0u; base < D; base += B) {
            for (uint32_t i = 0u; i < B; ++i) {
                float v = xrow[base + i];
                if (!is_inv && sign_bits != nullptr) {
                    uint32_t idx = base + i;
                    if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
                }
                buf[i] = v;
            }
            for (uint32_t h = 1u; h < B; h <<= 1u) {
                for (uint32_t i = 0u; i < B; i += (h << 1u)) {
                    for (uint32_t j = 0u; j < h; ++j) {
                        float a = buf[i + j];
                        float b = buf[i + j + h];
                        buf[i + j] = a + b;
                        buf[i + j + h] = a - b;
                    }
                }
            }
            for (uint32_t i = 0u; i < B; ++i) {
                float v = buf[i] * inv_sqrt;
                if (is_inv && sign_bits != nullptr) {
                    uint32_t idx = base + i;
                    if (((sign_bits[idx >> 5u] >> (idx & 31u)) & 1u) != 0u) v = -v;
                }
                yrow[base + i] = v;
            }
        }
    }
}

uint16_t float_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_bits_to_float(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

struct IdentityTile16Decoder {
    static constexpr uint32_t kTileWords = 64u;
    struct StepState {
        uint32_t idx;
    };
    __device__ __forceinline__ static StepState prepare(uint32_t t) {
        return StepState{t};
    }
    __device__ __forceinline__ static uint32_t decode4_u8(const uint32_t* s_tw, const StepState& st) {
        return s_tw[st.idx];
    }
};

void test_custom_decoder_policy_decoupling() {
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_s(0.01f, 0.05f);

    const uint32_t M = 2u;
    const uint32_t N = 256u;
    const uint32_t K = 256u;
    const uint32_t nt_n = N >> 4u;
    const uint32_t nt_k = K >> 4u;
    const float unit = 0.02f;
    const float centre = 128.0f;

    std::vector<float> h_x(static_cast<size_t>(M) * K);
    for (float& v : h_x) v = dist_x(rng);
    std::vector<uint32_t> h_streams(static_cast<size_t>(nt_n) * nt_k * IdentityTile16Decoder::kTileWords);
    for (uint32_t& w : h_streams) w = rng();
    std::vector<uint16_t> h_srow(N);
    for (uint16_t& s : h_srow) s = float_to_f16_bits(dist_s(rng));
    std::vector<uint32_t> h_osigns((N + 31u) / 32u);
    for (uint32_t& b : h_osigns) b = rng();

    std::vector<float> ref_tilde(static_cast<size_t>(M) * N, 0.0f);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t ti = 0u; ti < nt_n; ++ti) {
            for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                const uint32_t* tw = h_streams.data() + (static_cast<size_t>(ti) * nt_k + tj) * 64u;
                for (uint32_t t = 0u; t < 64u; ++t) {
                    uint32_t r = tw[t];
                    uint32_t row = (ti << 4u) + (t >> 2u);
                    uint32_t col = (tj << 4u) + ((t & 3u) << 2u);
                    float acc = 0.0f;
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        float wv = static_cast<float>((r >> (8u * b)) & 0xFFu) - centre;
                        acc += wv * h_x[static_cast<size_t>(m) * K + col + b];
                    }
                    ref_tilde[static_cast<size_t>(m) * N + row] += acc;
                }
            }
            for (uint32_t lr = 0u; lr < 16u; ++lr) {
                uint32_t row = (ti << 4u) + lr;
                ref_tilde[static_cast<size_t>(m) * N + row] *= unit * f16_bits_to_float(h_srow[row]);
            }
        }
    }
    std::vector<float> ref_out(static_cast<size_t>(M) * N, 0.0f);
    cpu_fwht_rot(ref_tilde.data(), h_osigns.data(), ref_out.data(), M, N, 128u, true);

    float *d_x = nullptr, *d_ytilde = nullptr, *d_y = nullptr;
    uint32_t *d_st = nullptr, *d_os = nullptr;
    uint16_t *d_sr = nullptr;
    CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_ytilde, ref_out.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y, ref_out.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_st, h_streams.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_sr, h_srow.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_os, h_osigns.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_st, h_streams.data(), h_streams.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_sr, h_srow.data(), h_srow.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_os, h_osigns.data(), h_osigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    ink::rocm_quant::launch_quant_linear_tile16<IdentityTile16Decoder>(
        d_x, d_st, d_sr, d_os, d_ytilde, nullptr, d_y,
        M, N, K, unit, centre, 128u, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<float> h_y(ref_out.size());
    CHECK_HIP(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), hipMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_err = std::max(max_err, std::fabs(h_y[i] - ref_out[i]));
    }
    check_true("quant_skeleton_custom_decoder_policy_rot128", max_err < 1e-3f);

    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_ytilde));
    CHECK_HIP(hipFree(d_y));
    CHECK_HIP(hipFree(d_st));
    CHECK_HIP(hipFree(d_sr));
    CHECK_HIP(hipFree(d_os));
}

void test_fitq_fwht_all_blocks() {
    std::mt19937 rng(101u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const uint32_t blocks[] = {16u, 64u, 128u, 256u, 512u, 2048u, 8192u};
    bool all_ok = true;
    for (uint32_t B : blocks) {
        const uint32_t M = 2u;
        const uint32_t D = std::max(B, 256u);
        std::vector<float> h_x(static_cast<size_t>(M) * D);
        for (float& v : h_x) v = dist(rng);
        std::vector<uint32_t> h_signs((D + 31u) / 32u);
        for (uint32_t& s : h_signs) s = rng();

        float *d_x = nullptr, *d_y = nullptr;
        uint32_t* d_s = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_y, h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_s, h_signs.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_s, h_signs.data(), h_signs.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

        for (int inv = 0; inv < 2; ++inv) {
            std::vector<float> ref(h_x.size());
            cpu_fwht_rot(h_x.data(), h_signs.data(), ref.data(), M, D, B, inv != 0);
            ink::rocm_fitq::launch_fitq_fwht_rot_f32(d_x, d_s, d_y, M, D, B, inv != 0, nullptr);
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> got(h_x.size());
            CHECK_HIP(hipMemcpy(got.data(), d_y, got.size() * sizeof(float), hipMemcpyDeviceToHost));
            float max_err = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            if (max_err > 1e-4f) {
                printf("  FWHT B=%u inv=%d max_err=%g\n", B, inv, max_err);
                all_ok = false;
            }
        }
        CHECK_HIP(hipFree(d_x));
        CHECK_HIP(hipFree(d_y));
        CHECK_HIP(hipFree(d_s));
    }
    check_true("fitq_fwht_all_block_sizes", all_ok);
}

void cpu_decode_tile_f32(const ink::FitqCodeSpec& spec, const uint32_t* tw, float unit, float out[256]) {
    uint8_t q[256];
    ink::fitq_decode_tile_u8(spec, tw, q);
    const float centre = static_cast<float>(static_cast<double>(spec.centre256) / 256.0);
    for (uint32_t i = 0u; i < 256u; ++i) {
        out[i] = (static_cast<float>(q[i]) - centre) * unit;
    }
}

void test_fitq_packed_all_codes() {
    std::mt19937 rng(777u);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_s(0.01f, 0.08f);
    const char* code_names[] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};
    bool all_ok = true;

    for (uint32_t cid = 0u; cid < 7u; ++cid) {
        const ink::FitqCodeSpec* spec = ink::fitq_code_by_name(code_names[cid]);
        const uint32_t W = spec->W;
        const float centre = static_cast<float>(static_cast<double>(spec->centre256) / 256.0);
        const float unit = 0.015f;

        struct Shape { uint32_t M, N, K, rin, rout; };
        const Shape shapes[] = {
            {1u, 256u, 256u, 256u, 128u},
            {1u, 512u, 512u, 512u, 256u},
            {3u, 256u, 256u, 256u, 128u},
            {1u, 256u, 256u, 1u, 1u},
        };
        for (const Shape& sh : shapes) {
            const uint32_t nt_n = sh.N >> 4u;
            const uint32_t nt_k = sh.K >> 4u;
            std::vector<__hip_bfloat16> h_x_bf16(static_cast<size_t>(sh.M) * sh.K);
            std::vector<float> h_x(static_cast<size_t>(sh.M) * sh.K);
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x_bf16[i] = __float2bfloat16(dist_x(rng));
                h_x[i] = __bfloat162float(h_x_bf16[i]);
            }
            std::vector<uint32_t> h_st(static_cast<size_t>(nt_n) * nt_k * W);
            for (uint32_t& w : h_st) w = rng();
            std::vector<uint16_t> h_sr(sh.N);
            for (uint16_t& s : h_sr) s = float_to_f16_bits(dist_s(rng));
            std::vector<uint32_t> h_is((sh.K + 31u) / 32u);
            for (uint32_t& b : h_is) b = rng();
            std::vector<uint32_t> h_os((sh.N + 31u) / 32u);
            for (uint32_t& b : h_os) b = rng();

            std::vector<float> x_rot(h_x.size());
            if (sh.rin > 1u) cpu_fwht_rot(h_x.data(), h_is.data(), x_rot.data(), sh.M, sh.K, sh.rin, false);
            else x_rot = h_x;

            std::vector<float> y_tilde(static_cast<size_t>(sh.M) * sh.N, 0.0f);
            float tile_w[256];
            for (uint32_t ti = 0u; ti < nt_n; ++ti) {
                for (uint32_t tj = 0u; tj < nt_k; ++tj) {
                    const uint32_t* tw = h_st.data() + (static_cast<size_t>(ti) * nt_k + tj) * W;
                    cpu_decode_tile_f32(*spec, tw, unit, tile_w);
                    for (uint32_t m = 0u; m < sh.M; ++m) {
                        for (uint32_t lr = 0u; lr < 16u; ++lr) {
                            float s = 0.0f;
                            for (uint32_t lc = 0u; lc < 16u; ++lc) {
                                s += tile_w[lr * 16u + lc] * x_rot[static_cast<size_t>(m) * sh.K + (tj << 4u) + lc];
                            }
                            y_tilde[static_cast<size_t>(m) * sh.N + (ti << 4u) + lr] += s;
                        }
                    }
                }
            }
            for (uint32_t m = 0u; m < sh.M; ++m) {
                for (uint32_t r = 0u; r < sh.N; ++r) {
                    y_tilde[static_cast<size_t>(m) * sh.N + r] *= f16_bits_to_float(h_sr[r]);
                }
            }
            std::vector<float> ref_y(y_tilde.size());
            if (sh.rout > 1u) cpu_fwht_rot(y_tilde.data(), h_os.data(), ref_y.data(), sh.M, sh.N, sh.rout, true);
            else ref_y = y_tilde;

            __hip_bfloat16 *d_xbf = nullptr, *d_ybf = nullptr;
            float *d_xrot = nullptr, *d_yt = nullptr, *d_yf = nullptr;
            uint32_t *d_st = nullptr, *d_is = nullptr, *d_os = nullptr;
            uint16_t *d_sr = nullptr;
            CHECK_HIP(hipMalloc(&d_xbf, h_x_bf16.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_ybf, ref_y.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_xrot, h_x.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_yt, ref_y.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_yf, ref_y.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_st, h_st.size() * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_sr, h_sr.size() * sizeof(uint16_t)));
            CHECK_HIP(hipMalloc(&d_is, h_is.size() * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_os, h_os.size() * sizeof(uint32_t)));
            CHECK_HIP(hipMemcpy(d_xbf, h_x_bf16.data(), h_x_bf16.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_st, h_st.data(), h_st.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_sr, h_sr.data(), h_sr.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_is, h_is.data(), h_is.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_os, h_os.data(), h_os.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

            ink::rocm_fitq::launch_fitq_packed_linear_bf16(
                d_xbf, d_st, d_sr,
                (sh.rin > 1u) ? d_is : nullptr,
                (sh.rout > 1u) ? d_os : nullptr,
                d_xrot, d_yt, d_ybf, nullptr,
                sh.M, sh.N, sh.K, cid, W, unit, centre, sh.rin, sh.rout, nullptr);
            ink::rocm_fitq::launch_fitq_packed_linear_bf16(
                d_xbf, d_st, d_sr,
                (sh.rin > 1u) ? d_is : nullptr,
                (sh.rout > 1u) ? d_os : nullptr,
                d_xrot, d_yt, nullptr, d_yf,
                sh.M, sh.N, sh.K, cid, W, unit, centre, sh.rin, sh.rout, nullptr);
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<__hip_bfloat16> got_bf(ref_y.size());
            std::vector<float> got_f(ref_y.size());
            CHECK_HIP(hipMemcpy(got_bf.data(), d_ybf, got_bf.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(got_f.data(), d_yf, got_f.size() * sizeof(float), hipMemcpyDeviceToHost));

            float max_f = 0.0f;
            float max_bf = 0.0f;
            for (size_t i = 0; i < ref_y.size(); ++i) {
                max_f = std::max(max_f, std::fabs(got_f[i] - ref_y[i]));
                float ref_bf = __bfloat162float(__float2bfloat16(ref_y[i]));
                max_bf = std::max(max_bf, std::fabs(__bfloat162float(got_bf[i]) - ref_bf));
            }
            if (max_f > 2e-3f || max_bf > 5e-2f) {
                printf("  packed cid=%u (%s) M=%u N=%u K=%u rin=%u rout=%u max_f=%g max_bf=%g\n",
                       cid, code_names[cid], sh.M, sh.N, sh.K, sh.rin, sh.rout, max_f, max_bf);
                all_ok = false;
            }
            CHECK_HIP(hipFree(d_xbf));
            CHECK_HIP(hipFree(d_ybf));
            CHECK_HIP(hipFree(d_xrot));
            CHECK_HIP(hipFree(d_yt));
            CHECK_HIP(hipFree(d_yf));
            CHECK_HIP(hipFree(d_st));
            CHECK_HIP(hipFree(d_sr));
            CHECK_HIP(hipFree(d_is));
            CHECK_HIP(hipFree(d_os));
        }
    }
    check_true("fitq_packed_linear_all_7_codes_and_shapes", all_ok);
}

void test_fitq_plain8_shapes() {
    std::mt19937 rng(999u);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_s(0.005f, 0.02f);

    struct Shape { uint32_t M, N, K, rin, rout; };
    const Shape shapes[] = {
        {1u, 1024u, 2048u, 2048u, 1u},
        {1u, 256u, 8192u, 8192u, 128u},
        {1u, 1024u, 256u, 256u, 128u},
        {3u, 512u, 512u, 512u, 128u},
    };
    bool all_ok = true;
    for (const Shape& sh : shapes) {
        std::vector<__hip_bfloat16> h_x_bf16(static_cast<size_t>(sh.M) * sh.K);
        std::vector<float> h_x(static_cast<size_t>(sh.M) * sh.K);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x_bf16[i] = __float2bfloat16(dist_x(rng));
            h_x[i] = __bfloat162float(h_x_bf16[i]);
        }
        std::vector<uint8_t> h_u8(static_cast<size_t>(sh.N) * sh.K);
        for (uint8_t& u : h_u8) u = static_cast<uint8_t>(rng() & 0xFFu);
        std::vector<uint16_t> h_sr(sh.N);
        for (uint16_t& s : h_sr) s = float_to_f16_bits(dist_s(rng));
        std::vector<uint32_t> h_is((sh.K + 31u) / 32u);
        for (uint32_t& b : h_is) b = rng();
        std::vector<uint32_t> h_os((sh.N + 31u) / 32u);
        for (uint32_t& b : h_os) b = rng();

        std::vector<float> x_rot(h_x.size());
        cpu_fwht_rot(h_x.data(), h_is.data(), x_rot.data(), sh.M, sh.K, sh.rin, false);
        std::vector<float> y_tilde(static_cast<size_t>(sh.M) * sh.N, 0.0f);
        for (uint32_t m = 0u; m < sh.M; ++m) {
            for (uint32_t r = 0u; r < sh.N; ++r) {
                float acc = 0.0f;
                const uint8_t* wrow = h_u8.data() + static_cast<size_t>(r) * sh.K;
                const float* xm = x_rot.data() + static_cast<size_t>(m) * sh.K;
                for (uint32_t c = 0u; c < sh.K; ++c) {
                    acc += static_cast<float>(static_cast<int>(wrow[c]) - 128) * xm[c];
                }
                y_tilde[static_cast<size_t>(m) * sh.N + r] = acc * f16_bits_to_float(h_sr[r]);
            }
        }
        std::vector<float> ref_y(y_tilde.size());
        if (sh.rout > 1u) cpu_fwht_rot(y_tilde.data(), h_os.data(), ref_y.data(), sh.M, sh.N, sh.rout, true);
        else ref_y = y_tilde;

        __hip_bfloat16 *d_xbf = nullptr, *d_ybf = nullptr;
        float *d_xrot = nullptr, *d_yt = nullptr, *d_yf = nullptr;
        uint8_t* d_u8 = nullptr;
        uint32_t *d_is = nullptr, *d_os = nullptr;
        uint16_t* d_sr = nullptr;
        CHECK_HIP(hipMalloc(&d_xbf, h_x_bf16.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_ybf, ref_y.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_xrot, h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yt, ref_y.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yf, ref_y.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_u8, h_u8.size()));
        CHECK_HIP(hipMalloc(&d_sr, h_sr.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_is, h_is.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_os, h_os.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMemcpy(d_xbf, h_x_bf16.data(), h_x_bf16.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_u8, h_u8.data(), h_u8.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sr, h_sr.data(), h_sr.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_is, h_is.data(), h_is.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_os, h_os.data(), h_os.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

        ink::rocm_fitq::launch_fitq_plain8_linear_bf16(
            d_xbf, d_u8, d_sr, d_is, (sh.rout > 1u) ? d_os : nullptr,
            d_xrot, d_yt, nullptr, d_yf, sh.M, sh.N, sh.K, sh.rin, sh.rout, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> got_f(ref_y.size());
        CHECK_HIP(hipMemcpy(got_f.data(), d_yf, got_f.size() * sizeof(float), hipMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) max_err = std::max(max_err, std::fabs(got_f[i] - ref_y[i]));
        if (max_err > 5e-3f) {
            printf("  plain8 M=%u N=%u K=%u rin=%u rout=%u max_err=%g\n",
                   sh.M, sh.N, sh.K, sh.rin, sh.rout, max_err);
            all_ok = false;
        }
        CHECK_HIP(hipFree(d_xbf));
        CHECK_HIP(hipFree(d_ybf));
        CHECK_HIP(hipFree(d_xrot));
        CHECK_HIP(hipFree(d_yt));
        CHECK_HIP(hipFree(d_yf));
        CHECK_HIP(hipFree(d_u8));
        CHECK_HIP(hipFree(d_sr));
        CHECK_HIP(hipFree(d_is));
        CHECK_HIP(hipFree(d_os));
    }
    check_true("fitq_plain8_linear_all_shapes", all_ok);
}

void test_fitq_qwen4_moe_mixed_codes() {
    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_s(0.05f, 0.15f);

    const uint32_t E = 8u;
    const uint32_t K_top = 8u;
    const uint32_t D = 512u;
    const uint32_t inter = 256u;
    const uint32_t inter2 = inter * 2u;
    const uint32_t gu_rin = 512u;
    const uint32_t gu_rout = 128u;
    const uint32_t dn_rin = 256u;
    const uint32_t dn_rout = 128u;
    const char* code_names[] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};

    std::vector<ink::Qwen4FitqExpertDesc> descs(E);
    std::vector<uint32_t> gu_streams, dn_streams, gu_osigns, dn_osigns, dn_isigns;
    std::vector<uint16_t> gu_srow, dn_srow;
    std::vector<uint32_t> gu_isigns((D + 31u) / 32u);
    for (uint32_t& b : gu_isigns) b = rng();

    for (uint32_t e = 0u; e < E; ++e) {
        uint32_t gu_cid = e % 7u;
        uint32_t dn_cid = (e + 3u) % 7u;
        const ink::FitqCodeSpec* gu_spec = ink::fitq_code_by_name(code_names[gu_cid]);
        const ink::FitqCodeSpec* dn_spec = ink::fitq_code_by_name(code_names[dn_cid]);
        auto& d = descs[e];
        d.gu_code_id = gu_cid;
        d.gu_W = gu_spec->W;
        d.gu_unit = 0.08f;
        d.gu_centre = static_cast<float>(static_cast<double>(gu_spec->centre256) / 256.0);
        d.gu_streams_off = static_cast<uint64_t>(gu_streams.size());
        d.gu_srow_off = static_cast<uint64_t>(gu_srow.size());
        d.gu_osigns_off = static_cast<uint64_t>(gu_osigns.size());
        size_t gu_n = static_cast<size_t>(inter2 >> 4u) * (D >> 4u) * gu_spec->W;
        for (size_t i = 0; i < gu_n; ++i) gu_streams.push_back(rng());
        for (uint32_t i = 0; i < inter2; ++i) gu_srow.push_back(float_to_f16_bits(dist_s(rng)));
        for (uint32_t i = 0; i < (inter2 + 31u) / 32u; ++i) gu_osigns.push_back(rng());

        d.dn_code_id = dn_cid;
        d.dn_W = dn_spec->W;
        d.dn_unit = 0.08f;
        d.dn_centre = static_cast<float>(static_cast<double>(dn_spec->centre256) / 256.0);
        d.dn_streams_off = static_cast<uint64_t>(dn_streams.size());
        d.dn_srow_off = static_cast<uint64_t>(dn_srow.size());
        d.dn_osigns_off = static_cast<uint64_t>(dn_osigns.size());
        d.dn_isigns_off = static_cast<uint64_t>(dn_isigns.size());
        size_t dn_n = static_cast<size_t>(D >> 4u) * (inter >> 4u) * dn_spec->W;
        for (size_t i = 0; i < dn_n; ++i) dn_streams.push_back(rng());
        for (uint32_t i = 0; i < D; ++i) dn_srow.push_back(float_to_f16_bits(dist_s(rng)));
        for (uint32_t i = 0; i < (D + 31u) / 32u; ++i) dn_osigns.push_back(rng());
        for (uint32_t i = 0; i < (inter + 31u) / 32u; ++i) dn_isigns.push_back(rng());
    }

    bool all_ok = true;
    for (uint32_t T : {1u, 3u}) {
        const uint32_t slots = T * K_top;
        std::vector<__hip_bfloat16> h_x_bf16(static_cast<size_t>(T) * D);
        std::vector<float> h_x(static_cast<size_t>(T) * D);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x_bf16[i] = __float2bfloat16(dist_x(rng));
            h_x[i] = __bfloat162float(h_x_bf16[i]);
        }
        std::vector<int32_t> h_ids(slots);
        std::vector<float> h_w(slots);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                h_ids[t * K_top + k] = (t == 1u && k == 7u) ? -1 : static_cast<int32_t>((t + k) % E);
                h_w[t * K_top + k] = 0.125f * (1.0f + 0.1f * static_cast<float>(k));
            }
        }

        std::vector<float> x_rot(h_x.size());
        cpu_fwht_rot(h_x.data(), gu_isigns.data(), x_rot.data(), T, D, gu_rin, false);
        std::vector<float> ref_out(static_cast<size_t>(T) * D, 0.0f);
        float tile_w[256];
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                int32_t eid = h_ids[t * K_top + k];
                if (eid < 0) continue;
                const auto& d = descs[static_cast<uint32_t>(eid)];
                const ink::FitqCodeSpec* gu_spec = ink::fitq_code_by_name(code_names[d.gu_code_id]);
                const ink::FitqCodeSpec* dn_spec = ink::fitq_code_by_name(code_names[d.dn_code_id]);
                std::vector<float> gu_tilde(inter2, 0.0f);
                for (uint32_t ti = 0u; ti < (inter2 >> 4u); ++ti) {
                    for (uint32_t tj = 0u; tj < (D >> 4u); ++tj) {
                        const uint32_t* tw = gu_streams.data() + d.gu_streams_off + (static_cast<size_t>(ti) * (D >> 4u) + tj) * d.gu_W;
                        cpu_decode_tile_f32(*gu_spec, tw, d.gu_unit, tile_w);
                        for (uint32_t lr = 0u; lr < 16u; ++lr) {
                            float s = 0.0f;
                            for (uint32_t lc = 0u; lc < 16u; ++lc) {
                                s += tile_w[lr * 16u + lc] * x_rot[static_cast<size_t>(t) * D + (tj << 4u) + lc];
                            }
                            gu_tilde[(ti << 4u) + lr] += s;
                        }
                    }
                }
                for (uint32_t r = 0u; r < inter2; ++r) gu_tilde[r] *= f16_bits_to_float(gu_srow[d.gu_srow_off + r]);
                std::vector<float> gu(inter2);
                cpu_fwht_rot(gu_tilde.data(), gu_osigns.data() + d.gu_osigns_off, gu.data(), 1u, inter2, gu_rout, true);
                std::vector<float> act(inter);
                for (uint32_t i = 0u; i < inter; ++i) {
                    float g = gu[i];
                    act[i] = (g / (1.0f + std::exp(-g))) * gu[inter + i];
                }
                std::vector<float> act_rot(inter);
                cpu_fwht_rot(act.data(), dn_isigns.data() + d.dn_isigns_off, act_rot.data(), 1u, inter, dn_rin, false);
                std::vector<float> dn_tilde(D, 0.0f);
                for (uint32_t ti = 0u; ti < (D >> 4u); ++ti) {
                    for (uint32_t tj = 0u; tj < (inter >> 4u); ++tj) {
                        const uint32_t* tw = dn_streams.data() + d.dn_streams_off + (static_cast<size_t>(ti) * (inter >> 4u) + tj) * d.dn_W;
                        cpu_decode_tile_f32(*dn_spec, tw, d.dn_unit, tile_w);
                        for (uint32_t lr = 0u; lr < 16u; ++lr) {
                            float s = 0.0f;
                            for (uint32_t lc = 0u; lc < 16u; ++lc) {
                                s += tile_w[lr * 16u + lc] * act_rot[(tj << 4u) + lc];
                            }
                            dn_tilde[(ti << 4u) + lr] += s;
                        }
                    }
                }
                for (uint32_t r = 0u; r < D; ++r) dn_tilde[r] *= f16_bits_to_float(dn_srow[d.dn_srow_off + r]);
                std::vector<float> dn(D);
                cpu_fwht_rot(dn_tilde.data(), dn_osigns.data() + d.dn_osigns_off, dn.data(), 1u, D, dn_rout, true);
                for (uint32_t r = 0u; r < D; ++r) ref_out[static_cast<size_t>(t) * D + r] += h_w[t * K_top + k] * dn[r];
            }
        }

        __hip_bfloat16 *d_x = nullptr, *d_out = nullptr;
        int32_t* d_ids = nullptr;
        float *d_w = nullptr, *d_xrot = nullptr, *d_gut = nullptr, *d_act = nullptr, *d_dnt = nullptr;
        ink::Qwen4FitqExpertDesc* d_descs = nullptr;
        uint32_t *d_gust = nullptr, *d_guos = nullptr, *d_guis = nullptr, *d_dnst = nullptr, *d_dnos = nullptr, *d_dnis = nullptr;
        uint16_t *d_gusr = nullptr, *d_dnsr = nullptr;

        CHECK_HIP(hipMalloc(&d_x, h_x_bf16.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_out, ref_out.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_descs, descs.size() * sizeof(ink::Qwen4FitqExpertDesc)));
        CHECK_HIP(hipMalloc(&d_gust, gu_streams.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_gusr, gu_srow.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_guos, gu_osigns.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_guis, gu_isigns.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dnst, dn_streams.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dnsr, dn_srow.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_dnos, dn_osigns.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dnis, dn_isigns.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_xrot, h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_gut, static_cast<size_t>(slots) * inter2 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_act, static_cast<size_t>(slots) * inter * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_dnt, static_cast<size_t>(slots) * D * sizeof(float)));

        CHECK_HIP(hipMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_descs, descs.data(), descs.size() * sizeof(ink::Qwen4FitqExpertDesc), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_gust, gu_streams.data(), gu_streams.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_gusr, gu_srow.data(), gu_srow.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_guos, gu_osigns.data(), gu_osigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_guis, gu_isigns.data(), gu_isigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dnst, dn_streams.data(), dn_streams.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dnsr, dn_srow.data(), dn_srow.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dnos, dn_osigns.data(), dn_osigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dnis, dn_isigns.data(), dn_isigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

        ink::rocm_fitq::launch_fitq_qwen4_moe_bf16(
            d_x, d_ids, d_w, d_descs,
            d_gust, d_gusr, d_guos, d_guis,
            d_dnst, d_dnsr, d_dnos, d_dnis,
            d_xrot, d_gut, d_act, d_dnt, d_out,
            T, K_top, D, inter, gu_rin, gu_rout, dn_rin, dn_rout, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got(ref_out.size());
        CHECK_HIP(hipMemcpy(got.data(), d_out, got.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        float max_err = 0.0f;
        float max_ref = 0.0f;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            float r = __bfloat162float(__float2bfloat16(ref_out[i]));
            max_ref = std::max(max_ref, std::fabs(r));
            max_err = std::max(max_err, std::fabs(__bfloat162float(got[i]) - r));
        }
        const float tol = std::max(1e-3f, 0.02f * max_ref);
        if (max_ref < 0.05f || max_err > tol) {
            printf("  moe T=%u max_ref=%g max_err=%g tol=%g\n", T, max_ref, max_err, tol);
            all_ok = false;
        }
        CHECK_HIP(hipFree(d_x));
        CHECK_HIP(hipFree(d_out));
        CHECK_HIP(hipFree(d_ids));
        CHECK_HIP(hipFree(d_w));
        CHECK_HIP(hipFree(d_descs));
        CHECK_HIP(hipFree(d_gust));
        CHECK_HIP(hipFree(d_gusr));
        CHECK_HIP(hipFree(d_guos));
        CHECK_HIP(hipFree(d_guis));
        CHECK_HIP(hipFree(d_dnst));
        CHECK_HIP(hipFree(d_dnsr));
        CHECK_HIP(hipFree(d_dnos));
        CHECK_HIP(hipFree(d_dnis));
        CHECK_HIP(hipFree(d_xrot));
        CHECK_HIP(hipFree(d_gut));
        CHECK_HIP(hipFree(d_act));
        CHECK_HIP(hipFree(d_dnt));
    }
    check_true("fitq_qwen4_moe_mixed_codes_parity", all_ok);
}

template <int BITS_X2>
bool verify_exl3_skeleton_bitrate(std::mt19937& rng) {
    using Decoder = ink::rocm_exl3::Exl3TrellisDecoder<BITS_X2>;
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_s(-1.0f, 1.0f);

    const uint32_t M = 3u;
    const uint32_t N = 256u;
    const uint32_t K = 256u;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t tiles_n = N >> 4u;
    const size_t tile_words = static_cast<size_t>(BITS_X2) * 4u;

    std::vector<float> h_x(static_cast<size_t>(M) * K);
    for (float& v : h_x) v = dist_x(rng);
    std::vector<uint16_t> h_suh(K);
    std::vector<uint16_t> h_svh(N);
    for (uint16_t& s : h_suh) s = float_to_f16_bits(dist_s(rng) >= 0.0f ? 1.0f : -1.0f);
    for (uint16_t& s : h_svh) s = float_to_f16_bits(dist_s(rng) >= 0.0f ? 0.5f : -0.5f);

    std::vector<uint32_t> h_trellis_km(static_cast<size_t>(tiles_k) * tiles_n * tile_words);
    for (uint32_t& w : h_trellis_km) w = rng();

    std::vector<uint8_t> h_trellis_nm_bytes(h_trellis_km.size() * sizeof(uint32_t));
    std::memcpy(h_trellis_nm_bytes.data(), h_trellis_km.data(), h_trellis_nm_bytes.size());
    ink::exl3_repack_trellis_n_major(h_trellis_nm_bytes, tiles_k, tiles_n, static_cast<uint32_t>(BITS_X2));

    std::vector<float> h_xh_f32(static_cast<size_t>(M) * K);
    std::vector<uint16_t> h_xh_f16(static_cast<size_t>(M) * K);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            h_xh_f32[static_cast<size_t>(m) * K + k] =
                h_x[static_cast<size_t>(m) * K + k] * f16_bits_to_float(h_suh[k]);
        }
        ink::exl3_fwht128_cpu(h_xh_f32.data() + static_cast<size_t>(m) * K, K);
        for (uint32_t k = 0u; k < K; ++k) {
            h_xh_f16[static_cast<size_t>(m) * K + k] = float_to_f16_bits(h_xh_f32[static_cast<size_t>(m) * K + k]);
        }
    }

    std::vector<float> ref_y(static_cast<size_t>(M) * N, 0.0f);
    ink::exl3_gemv_cpu(h_x.data(), h_trellis_km.data(), h_suh.data(), h_svh.data(), ref_y.data(), M, N, K, BITS_X2);

    uint16_t *d_xh = nullptr, *d_svh = nullptr, *d_w_f16 = nullptr;
    uint32_t *d_tr_km = nullptr, *d_tr_nm = nullptr;
    float *d_y = nullptr, *d_partial = nullptr;
    const uint32_t split_k = 4u;
    CHECK_HIP(hipMalloc(&d_xh, h_xh_f16.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_svh, h_svh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w_f16, static_cast<size_t>(N) * K * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_tr_km, h_trellis_km.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_tr_nm, h_trellis_nm_bytes.size()));
    CHECK_HIP(hipMalloc(&d_y, ref_y.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_partial, static_cast<size_t>(M) * split_k * N * sizeof(float)));

    CHECK_HIP(hipMemcpy(d_xh, h_xh_f16.data(), h_xh_f16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_tr_km, h_trellis_km.data(), h_trellis_km.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_tr_nm, h_trellis_nm_bytes.data(), h_trellis_nm_bytes.size(), hipMemcpyHostToDevice));

    bool ok = true;
    const uint32_t n_blks = (N + 127u) >> 7u;
    std::vector<float> got_y(ref_y.size());

    for (int nm = 0; nm < 2; ++nm) {
        const bool n_major = (nm != 0);
        const uint32_t* d_tr = n_major ? d_tr_nm : d_tr_km;

        hipLaunchKernelGGL(
            (ink::rocm_quant::quant_linear_tile16_f16_rot128_kernel<Decoder, false, false>),
            dim3(n_blks, M, 1u), dim3(256u), 0, nullptr,
            d_xh, d_tr, d_svh, d_y, M, N, K, n_major, 0.0f);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), hipMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) max_err = std::max(max_err, std::fabs(got_y[i] - ref_y[i]));
        if (max_err > 1e-2f) {
            printf("  exl3 rot128 bx2=%d n_major=%d max_err=%g\n", BITS_X2, nm, max_err);
            ok = false;
        }

        hipLaunchKernelGGL(
            (ink::rocm_quant::quant_linear_tile16_f16_m_rot128_kernel<Decoder, 4, false>),
            dim3(n_blks, 1u, 1u), dim3(256u), 0, nullptr,
            d_xh, d_tr, d_svh, d_y, M, N, K, n_major, 0.0f);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), hipMemcpyDeviceToHost));
        max_err = 0.0f;
        for (size_t i = 0; i < ref_y.size(); ++i) max_err = std::max(max_err, std::fabs(got_y[i] - ref_y[i]));
        if (max_err > 1e-2f) {
            printf("  exl3 m_rot128 bx2=%d n_major=%d max_err=%g\n", BITS_X2, nm, max_err);
            ok = false;
        }

        hipLaunchKernelGGL(
            (ink::rocm_quant::quant_linear_tile16_f16_splitk_part_kernel<Decoder>),
            dim3(n_blks, split_k, M), dim3(256u), 0, nullptr,
            d_xh, d_tr, d_partial, M, N, K, split_k, n_major);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> h_part(static_cast<size_t>(M) * split_k * N);
        CHECK_HIP(hipMemcpy(h_part.data(), d_partial, h_part.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<float> yh(N, 0.0f);
            for (uint32_t sk = 0u; sk < split_k; ++sk) {
                for (uint32_t n = 0u; n < N; ++n) {
                    yh[n] += h_part[(static_cast<size_t>(m) * split_k + sk) * N + n];
                }
            }
            ink::exl3_fwht128_cpu(yh.data(), N);
            for (uint32_t n = 0u; n < N; ++n) {
                float v = yh[n] * f16_bits_to_float(h_svh[n]);
                float err = std::fabs(v - ref_y[static_cast<size_t>(m) * N + n]);
                if (err > 1e-2f) {
                    printf("  exl3 splitk bx2=%d n_major=%d m=%u n=%u err=%g\n", BITS_X2, nm, m, n, err);
                    ok = false;
                    break;
                }
            }
        }

        const uint32_t total_tiles = tiles_k * tiles_n;
        hipLaunchKernelGGL(
            (ink::rocm_quant::quant_dequant_tile16_f16_nk_kernel<Decoder>),
            dim3((total_tiles + 7u) / 8u, 1u, 1u), dim3(256u), 0, nullptr,
            d_tr, d_w_f16, N, K, n_major);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<uint16_t> h_w(static_cast<size_t>(N) * K);
        CHECK_HIP(hipMemcpy(h_w.data(), d_w_f16, h_w.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        float tile_ref[16][16];
        for (uint32_t tk = 0u; tk < tiles_k && ok; ++tk) {
            for (uint32_t tn = 0u; tn < tiles_n && ok; ++tn) {
                ink::exl3_decode_tile_cpu(h_trellis_km.data() + (static_cast<size_t>(tk) * tiles_n + tn) * tile_words, BITS_X2, tile_ref);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        float got = f16_bits_to_float(h_w[static_cast<size_t>(tn * 16u + c) * K + (tk * 16u + r)]);
                        if (std::fabs(got - tile_ref[r][c]) > 1e-4f) {
                            printf("  exl3 dequant bx2=%d n_major=%d diff=%g\n", BITS_X2, nm, std::fabs(got - tile_ref[r][c]));
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) break;
                }
            }
        }
    }

    CHECK_HIP(hipFree(d_xh));
    CHECK_HIP(hipFree(d_svh));
    CHECK_HIP(hipFree(d_w_f16));
    CHECK_HIP(hipFree(d_tr_km));
    CHECK_HIP(hipFree(d_tr_nm));
    CHECK_HIP(hipFree(d_y));
    CHECK_HIP(hipFree(d_partial));
    return ok;
}

void test_exl3_decoder_policy_all_bitrates() {
    std::mt19937 rng(314159u);
    bool all_ok = true;
    all_ok &= verify_exl3_skeleton_bitrate<3>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<4>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<5>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<6>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<7>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<8>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<9>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<10>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<12>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<14>(rng);
    all_ok &= verify_exl3_skeleton_bitrate<16>(rng);
    check_true("exl3_decoder_policy_all_bitrates_quant_skeleton", all_ok);
}

void test_fitq2_packed_all_15_codes() {
    std::mt19937 rng(20261224u);
    std::uniform_real_distribution<float> dist_x(-0.75f, 0.75f);
    std::uniform_real_distribution<float> dist_s(0.01f, 0.06f);
    bool all_ok = true;

    for (size_t ci = 0u; ci < ink::fitq2::kFitq2CodeCount; ++ci) {
        const auto& desc = ink::fitq2::FITQ2_CODE_TABLE[ci];
        if (desc.family == ink::fitq2::Family::plain8) continue;
        const uint32_t W = static_cast<uint32_t>(desc.words());
        const float unit = (ci % 2u == 0u) ? desc.unit_f32() : (desc.unit_f32() * 1.125f);
        const float centre = desc.centre;

        struct Shape { uint32_t M, N, K, rin, rout; };
        const Shape shapes[] = {
            {1u, 256u, 256u, 256u, 128u},
            {5u, 256u, 256u, 128u, 1u},
            {1u, 128u, 256u, 1u, 1u},
        };
        for (const Shape& sh : shapes) {
            const uint32_t nt_n = sh.N >> 4u;
            const uint32_t nt_k = sh.K >> 4u;
            std::vector<__hip_bfloat16> h_x_bf16(static_cast<size_t>(sh.M) * sh.K);
            std::vector<float> h_x(static_cast<size_t>(sh.M) * sh.K);
            for (size_t i = 0u; i < h_x.size(); ++i) {
                h_x_bf16[i] = __float2bfloat16(dist_x(rng));
                h_x[i] = __bfloat162float(h_x_bf16[i]);
            }
            std::vector<uint32_t> h_st(static_cast<size_t>(nt_k) * nt_n * W);
            for (uint32_t& w : h_st) w = rng();
            std::vector<uint16_t> h_sr(sh.N);
            for (uint16_t& s : h_sr) s = float_to_f16_bits(dist_s(rng));
            std::vector<uint32_t> h_is((sh.K + 31u) / 32u);
            for (uint32_t& b : h_is) b = rng();
            std::vector<uint32_t> h_os((sh.N + 31u) / 32u);
            for (uint32_t& b : h_os) b = rng();

            std::vector<float> w_rot(static_cast<size_t>(sh.N) * sh.K);
            ink::fitq2::reconstruct_rotated_f32(
                desc,
                reinterpret_cast<const uint8_t*>(h_st.data()),
                h_st.size() * sizeof(uint32_t),
                h_sr.data(),
                h_sr.size(),
                sh.N,
                sh.K,
                w_rot.data(),
                w_rot.size(),
                unit);
            std::vector<float> x_rot(h_x.size());
            if (sh.rin > 1u) cpu_fwht_rot(h_x.data(), h_is.data(), x_rot.data(), sh.M, sh.K, sh.rin, false);
            else x_rot = h_x;

            std::vector<float> y_tilde(static_cast<size_t>(sh.M) * sh.N, 0.0f);
            for (uint32_t m = 0u; m < sh.M; ++m) {
                for (uint32_t r = 0u; r < sh.N; ++r) {
                    float acc = 0.0f;
                    for (uint32_t c = 0u; c < sh.K; ++c) {
                        acc += w_rot[static_cast<size_t>(r) * sh.K + c] * x_rot[static_cast<size_t>(m) * sh.K + c];
                    }
                    y_tilde[static_cast<size_t>(m) * sh.N + r] = acc;
                }
            }
            std::vector<float> ref_y(y_tilde.size());
            if (sh.rout > 1u) cpu_fwht_rot(y_tilde.data(), h_os.data(), ref_y.data(), sh.M, sh.N, sh.rout, true);
            else ref_y = y_tilde;

            __hip_bfloat16 *d_xbf = nullptr, *d_ybf = nullptr;
            float *d_xrot = nullptr, *d_yt = nullptr, *d_yf = nullptr;
            uint32_t *d_st = nullptr, *d_is = nullptr, *d_os = nullptr;
            uint16_t* d_sr = nullptr;
            CHECK_HIP(hipMalloc(&d_xbf, h_x_bf16.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_ybf, ref_y.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_xrot, h_x.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_yt, ref_y.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_yf, ref_y.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_st, h_st.size() * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_sr, h_sr.size() * sizeof(uint16_t)));
            CHECK_HIP(hipMalloc(&d_is, h_is.size() * sizeof(uint32_t)));
            CHECK_HIP(hipMalloc(&d_os, h_os.size() * sizeof(uint32_t)));
            CHECK_HIP(hipMemcpy(d_xbf, h_x_bf16.data(), h_x_bf16.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_st, h_st.data(), h_st.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_sr, h_sr.data(), h_sr.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_is, h_is.data(), h_is.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_os, h_os.data(), h_os.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

            ink::rocm_fitq::launch_fitq2_packed_linear_bf16(
                d_xbf, d_st, d_sr,
                (sh.rin > 1u) ? d_is : nullptr,
                (sh.rout > 1u) ? d_os : nullptr,
                d_xrot, d_yt, nullptr, d_yf,
                sh.M, sh.N, sh.K, static_cast<uint32_t>(desc.code_id), unit, centre, sh.rin, sh.rout, nullptr);
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> got_f(ref_y.size());
            CHECK_HIP(hipMemcpy(got_f.data(), d_yf, got_f.size() * sizeof(float), hipMemcpyDeviceToHost));
            float max_f = 0.0f;
            for (size_t i = 0u; i < ref_y.size(); ++i) {
                max_f = std::max(max_f, std::fabs(got_f[i] - ref_y[i]));
            }
            if (max_f > 3e-3f) {
                printf("  fitq2 code=%s M=%u N=%u K=%u rin=%u rout=%u max_f=%g\n",
                       desc.name, sh.M, sh.N, sh.K, sh.rin, sh.rout, max_f);
                all_ok = false;
            }
            CHECK_HIP(hipFree(d_xbf));
            CHECK_HIP(hipFree(d_ybf));
            CHECK_HIP(hipFree(d_xrot));
            CHECK_HIP(hipFree(d_yt));
            CHECK_HIP(hipFree(d_yf));
            CHECK_HIP(hipFree(d_st));
            CHECK_HIP(hipFree(d_sr));
            CHECK_HIP(hipFree(d_is));
            CHECK_HIP(hipFree(d_os));
        }
    }
    check_true("fitq2_packed_linear_all_15_trellis_codes", all_ok);
}

void test_fitq2_nemochonk_moe_relu2_mixed_codes() {
    std::mt19937 rng(424242u);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_s(0.05f, 0.15f);

    const uint32_t E = 6u;
    const uint32_t K_top = 4u;
    const uint32_t D = 256u;
    const uint32_t inter = 256u;
    const uint32_t w1_rin = 256u;
    const uint32_t w1_rout = 128u;
    const uint32_t w2_rin = 128u;
    const uint32_t w2_rout = 128u;
    const float clamp_scale = 0.0f;
    const int w1_codes[6] = {20050, 20075, 20100, 20125, 2020, 1046};
    const int w2_codes[6] = {20150, 20175, 2030, 10235, 1035, 10355};

    std::vector<ink::Qwen4FitqExpertDesc> descs(E);
    std::vector<uint32_t> w1_streams, w2_streams, w1_osigns, w2_osigns, w2_isigns;
    std::vector<uint16_t> w1_srow, w2_srow;
    std::vector<uint32_t> w1_isigns((D + 31u) / 32u);
    for (uint32_t& b : w1_isigns) b = rng();

    for (uint32_t e = 0u; e < E; ++e) {
        const auto c1 = ink::fitq2::lookup(w1_codes[e]);
        const auto c2 = ink::fitq2::lookup(w2_codes[e]);
        auto& d = descs[e];
        d.gu_code_id = static_cast<uint32_t>(c1.code_id);
        d.gu_W = static_cast<uint32_t>(c1.words());
        d.gu_unit = c1.unit_f32();
        d.gu_centre = c1.centre;
        d.gu_streams_off = static_cast<uint64_t>(w1_streams.size());
        d.gu_srow_off = static_cast<uint64_t>(w1_srow.size());
        d.gu_osigns_off = static_cast<uint64_t>(w1_osigns.size());
        const size_t n1 = static_cast<size_t>(D >> 4u) * (inter >> 4u) * d.gu_W;
        for (size_t i = 0u; i < n1; ++i) w1_streams.push_back(rng());
        for (uint32_t i = 0u; i < inter; ++i) w1_srow.push_back(float_to_f16_bits(dist_s(rng)));
        for (uint32_t i = 0u; i < (inter + 31u) / 32u; ++i) w1_osigns.push_back(rng());

        d.dn_code_id = static_cast<uint32_t>(c2.code_id);
        d.dn_W = static_cast<uint32_t>(c2.words());
        d.dn_unit = c2.unit_f32();
        d.dn_centre = c2.centre;
        d.dn_streams_off = static_cast<uint64_t>(w2_streams.size());
        d.dn_srow_off = static_cast<uint64_t>(w2_srow.size());
        d.dn_osigns_off = static_cast<uint64_t>(w2_osigns.size());
        d.dn_isigns_off = static_cast<uint64_t>(w2_isigns.size());
        const size_t n2 = static_cast<size_t>(inter >> 4u) * (D >> 4u) * d.dn_W;
        for (size_t i = 0u; i < n2; ++i) w2_streams.push_back(rng());
        for (uint32_t i = 0u; i < D; ++i) w2_srow.push_back(float_to_f16_bits(dist_s(rng)));
        for (uint32_t i = 0u; i < (D + 31u) / 32u; ++i) w2_osigns.push_back(rng());
        for (uint32_t i = 0u; i < (inter + 31u) / 32u; ++i) w2_isigns.push_back(rng());
    }

    const uint32_t T = 2u;
    const uint32_t slots = T * K_top;
    std::vector<__hip_bfloat16> h_x_bf16(static_cast<size_t>(T) * D);
    std::vector<float> h_x(static_cast<size_t>(T) * D);
    for (size_t i = 0u; i < h_x.size(); ++i) {
        h_x_bf16[i] = __float2bfloat16(dist_x(rng));
        h_x[i] = __bfloat162float(h_x_bf16[i]);
    }
    std::vector<int32_t> h_ids(slots);
    std::vector<float> h_w(slots);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < K_top; ++k) {
            h_ids[t * K_top + k] = static_cast<int32_t>((t + k) % E);
            h_w[t * K_top + k] = 0.25f;
        }
    }

    std::vector<float> x_rot(h_x.size());
    cpu_fwht_rot(h_x.data(), w1_isigns.data(), x_rot.data(), T, D, w1_rin, false);
    std::vector<float> ref_out(static_cast<size_t>(T) * D, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < K_top; ++k) {
            const uint32_t eid = static_cast<uint32_t>(h_ids[t * K_top + k]);
            const auto& d = descs[eid];
            const auto c1 = ink::fitq2::lookup(static_cast<int>(d.gu_code_id));
            const auto c2 = ink::fitq2::lookup(static_cast<int>(d.dn_code_id));
            std::vector<float> w1_mat(static_cast<size_t>(inter) * D);
            ink::fitq2::reconstruct_rotated_f32(
                c1, reinterpret_cast<const uint8_t*>(w1_streams.data() + d.gu_streams_off),
                static_cast<size_t>(D >> 4u) * (inter >> 4u) * d.gu_W * sizeof(uint32_t),
                w1_srow.data() + d.gu_srow_off, inter, inter, D, w1_mat.data(), w1_mat.size(), d.gu_unit);
            std::vector<float> h1_tilde(inter, 0.0f);
            for (uint32_t r = 0u; r < inter; ++r) {
                float s = 0.0f;
                for (uint32_t c = 0u; c < D; ++c) s += w1_mat[static_cast<size_t>(r) * D + c] * x_rot[static_cast<size_t>(t) * D + c];
                h1_tilde[r] = s;
            }
            std::vector<float> h1(inter);
            cpu_fwht_rot(h1_tilde.data(), w1_osigns.data() + d.gu_osigns_off, h1.data(), 1u, inter, w1_rout, true);
            for (uint32_t i = 0u; i < inter; ++i) h1[i] = (h1[i] > 0.0f) ? (h1[i] * h1[i]) : 0.0f;
            std::vector<float> act_rot(inter);
            cpu_fwht_rot(h1.data(), w2_isigns.data() + d.dn_isigns_off, act_rot.data(), 1u, inter, w2_rin, false);
            std::vector<float> w2_mat(static_cast<size_t>(D) * inter);
            ink::fitq2::reconstruct_rotated_f32(
                c2, reinterpret_cast<const uint8_t*>(w2_streams.data() + d.dn_streams_off),
                static_cast<size_t>(inter >> 4u) * (D >> 4u) * d.dn_W * sizeof(uint32_t),
                w2_srow.data() + d.dn_srow_off, D, D, inter, w2_mat.data(), w2_mat.size(), d.dn_unit);
            std::vector<float> h2_tilde(D, 0.0f);
            for (uint32_t r = 0u; r < D; ++r) {
                float s = 0.0f;
                for (uint32_t c = 0u; c < inter; ++c) s += w2_mat[static_cast<size_t>(r) * inter + c] * act_rot[c];
                h2_tilde[r] = s;
            }
            std::vector<float> h2(D);
            cpu_fwht_rot(h2_tilde.data(), w2_osigns.data() + d.dn_osigns_off, h2.data(), 1u, D, w2_rout, true);
            for (uint32_t r = 0u; r < D; ++r) ref_out[static_cast<size_t>(t) * D + r] += h_w[t * K_top + k] * h2[r];
        }
    }

    __hip_bfloat16 *d_x = nullptr, *d_out = nullptr;
    int32_t* d_ids = nullptr;
    float *d_w = nullptr, *d_xrot = nullptr, *d_w1t = nullptr, *d_act = nullptr, *d_w2t = nullptr;
    ink::Qwen4FitqExpertDesc* d_descs = nullptr;
    uint32_t *d_w1st = nullptr, *d_w1os = nullptr, *d_w1is = nullptr, *d_w2st = nullptr, *d_w2os = nullptr, *d_w2is = nullptr;
    uint16_t *d_w1sr = nullptr, *d_w2sr = nullptr;
    CHECK_HIP(hipMalloc(&d_x, h_x_bf16.size() * sizeof(__hip_bfloat16)));
    CHECK_HIP(hipMalloc(&d_out, ref_out.size() * sizeof(__hip_bfloat16)));
    CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_descs, descs.size() * sizeof(ink::Qwen4FitqExpertDesc)));
    CHECK_HIP(hipMalloc(&d_w1st, w1_streams.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_w1sr, w1_srow.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w1os, w1_osigns.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_w1is, w1_isigns.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_w2st, w2_streams.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_w2sr, w2_srow.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w2os, w2_osigns.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_w2is, w2_isigns.size() * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_xrot, h_x.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_w1t, static_cast<size_t>(slots) * inter * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_act, static_cast<size_t>(slots) * inter * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_w2t, static_cast<size_t>(slots) * D * sizeof(float)));
    CHECK_HIP(hipMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_descs, descs.data(), descs.size() * sizeof(ink::Qwen4FitqExpertDesc), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1st, w1_streams.data(), w1_streams.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1sr, w1_srow.data(), w1_srow.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1os, w1_osigns.data(), w1_osigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1is, w1_isigns.data(), w1_isigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2st, w2_streams.data(), w2_streams.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2sr, w2_srow.data(), w2_srow.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2os, w2_osigns.data(), w2_osigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2is, w2_isigns.data(), w2_isigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    ink::rocm_fitq::launch_fitq2_nemochonk_moe_bf16(
        d_x, d_ids, d_w, d_descs,
        d_w1st, d_w1sr, d_w1os, d_w1is,
        d_w2st, d_w2sr, d_w2os, d_w2is,
        d_xrot, d_w1t, d_act, d_w2t, d_out,
        T, K_top, D, inter, w1_rin, w1_rout, w2_rin, w2_rout, clamp_scale, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> got(ref_out.size());
    CHECK_HIP(hipMemcpy(got.data(), d_out, got.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    float max_err = 0.0f;
    float max_ref = 0.0f;
    for (size_t i = 0u; i < ref_out.size(); ++i) {
        const float r = __bfloat162float(__float2bfloat16(ref_out[i]));
        max_ref = std::max(max_ref, std::fabs(r));
        max_err = std::max(max_err, std::fabs(__bfloat162float(got[i]) - r));
    }
    const float tol = std::max(1e-3f, 0.02f * max_ref);
    check_true("fitq2_nemochonk_moe_relu2_mixed_codes_parity", max_ref > 0.01f && max_err <= tol);

    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_descs));
    CHECK_HIP(hipFree(d_w1st));
    CHECK_HIP(hipFree(d_w1sr));
    CHECK_HIP(hipFree(d_w1os));
    CHECK_HIP(hipFree(d_w1is));
    CHECK_HIP(hipFree(d_w2st));
    CHECK_HIP(hipFree(d_w2sr));
    CHECK_HIP(hipFree(d_w2os));
    CHECK_HIP(hipFree(d_w2is));
    CHECK_HIP(hipFree(d_xrot));
    CHECK_HIP(hipFree(d_w1t));
    CHECK_HIP(hipFree(d_act));
    CHECK_HIP(hipFree(d_w2t));
}

void test_fitq2_prefill_and_qwen4_decode_shapes() {
    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_s(0.01f, 0.04f);

    struct Shape { uint32_t M, N, K, rin, rout; int code_id; };
    const Shape shapes[] = {
        {1u, 512u, 2048u, 128u, 128u, 1046},
        {1u, 2048u, 512u, 128u, 128u, 1046},
        {1u, 2048u, 4096u, 128u, 128u, 1046},
        {20u, 512u, 256u, 128u, 128u, 1046},
        {20u, 256u, 256u, 128u, 1u, 2030},
    };
    bool all_ok = true;
    for (const Shape& sh : shapes) {
        const auto desc = ink::fitq2::lookup(sh.code_id);
        const uint32_t W = static_cast<uint32_t>(desc.words());
        const float unit = desc.unit_f32();
        const float centre = desc.centre;
        const uint32_t nt_n = sh.N >> 4u;
        const uint32_t nt_k = sh.K >> 4u;

        std::vector<__hip_bfloat16> h_x_bf16(static_cast<size_t>(sh.M) * sh.K);
        std::vector<float> h_x(static_cast<size_t>(sh.M) * sh.K);
        for (size_t i = 0u; i < h_x.size(); ++i) {
            h_x_bf16[i] = __float2bfloat16(dist_x(rng));
            h_x[i] = __bfloat162float(h_x_bf16[i]);
        }
        std::vector<uint32_t> h_st(static_cast<size_t>(nt_k) * nt_n * W);
        for (uint32_t& w : h_st) w = rng();
        std::vector<uint16_t> h_sr(sh.N);
        for (uint16_t& s : h_sr) s = float_to_f16_bits(dist_s(rng));
        std::vector<uint32_t> h_is((sh.K + 31u) / 32u);
        for (uint32_t& b : h_is) b = rng();
        std::vector<uint32_t> h_os((sh.N + 31u) / 32u);
        for (uint32_t& b : h_os) b = rng();

        std::vector<float> w_rot(static_cast<size_t>(sh.N) * sh.K);
        ink::fitq2::reconstruct_rotated_f32(
            desc,
            reinterpret_cast<const uint8_t*>(h_st.data()),
            h_st.size() * sizeof(uint32_t),
            h_sr.data(),
            h_sr.size(),
            sh.N,
            sh.K,
            w_rot.data(),
            w_rot.size(),
            unit);
        std::vector<float> x_rot(h_x.size());
        if (sh.rin > 1u) cpu_fwht_rot(h_x.data(), h_is.data(), x_rot.data(), sh.M, sh.K, sh.rin, false);
        else x_rot = h_x;

        std::vector<float> y_tilde(static_cast<size_t>(sh.M) * sh.N, 0.0f);
        for (uint32_t m = 0u; m < sh.M; ++m) {
            for (uint32_t r = 0u; r < sh.N; ++r) {
                float acc = 0.0f;
                for (uint32_t c = 0u; c < sh.K; ++c) {
                    acc += w_rot[static_cast<size_t>(r) * sh.K + c] * x_rot[static_cast<size_t>(m) * sh.K + c];
                }
                y_tilde[static_cast<size_t>(m) * sh.N + r] = acc;
            }
        }
        std::vector<float> ref_y(y_tilde.size());
        if (sh.rout > 1u) cpu_fwht_rot(y_tilde.data(), h_os.data(), ref_y.data(), sh.M, sh.N, sh.rout, true);
        else ref_y = y_tilde;

        __hip_bfloat16 *d_xbf = nullptr, *d_ybf = nullptr;
        float *d_xrot = nullptr, *d_yt = nullptr, *d_yf = nullptr;
        uint32_t *d_st = nullptr, *d_is = nullptr, *d_os = nullptr;
        uint16_t* d_sr = nullptr;
        CHECK_HIP(hipMalloc(&d_xbf, h_x_bf16.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_ybf, ref_y.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_xrot, h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yt, ref_y.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_yf, ref_y.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_st, h_st.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_sr, h_sr.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_is, h_is.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_os, h_os.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMemcpy(d_xbf, h_x_bf16.data(), h_x_bf16.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_st, h_st.data(), h_st.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sr, h_sr.data(), h_sr.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_is, h_is.data(), h_is.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_os, h_os.data(), h_os.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

        ink::rocm_fitq::launch_fitq2_packed_linear_bf16(
            d_xbf, d_st, d_sr,
            (sh.rin > 1u) ? d_is : nullptr,
            (sh.rout > 1u) ? d_os : nullptr,
            d_xrot, d_yt, d_ybf, nullptr,
            sh.M, sh.N, sh.K, static_cast<uint32_t>(sh.code_id), unit, centre, sh.rin, sh.rout, nullptr);
        ink::rocm_fitq::launch_fitq2_packed_linear_bf16(
            d_xbf, d_st, d_sr,
            (sh.rin > 1u) ? d_is : nullptr,
            (sh.rout > 1u) ? d_os : nullptr,
            d_xrot, d_yt, nullptr, d_yf,
            sh.M, sh.N, sh.K, static_cast<uint32_t>(sh.code_id), unit, centre, sh.rin, sh.rout, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got_bf(ref_y.size());
        std::vector<float> got_f(ref_y.size());
        CHECK_HIP(hipMemcpy(got_bf.data(), d_ybf, got_bf.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_f.data(), d_yf, got_f.size() * sizeof(float), hipMemcpyDeviceToHost));

        float max_ref = 0.0f;
        float max_f = 0.0f;
        float max_bf = 0.0f;
        for (size_t i = 0u; i < ref_y.size(); ++i) {
            max_ref = std::max(max_ref, std::fabs(ref_y[i]));
            max_f = std::max(max_f, std::fabs(got_f[i] - ref_y[i]));
            const float ref_bf = __bfloat162float(__float2bfloat16(ref_y[i]));
            max_bf = std::max(max_bf, std::fabs(__bfloat162float(got_bf[i]) - ref_bf));
        }
        const float tol_f = std::max(5e-3f, 0.015f * max_ref);
        const float tol_bf = std::max(2e-2f, 0.025f * max_ref);
        if (max_f > tol_f || max_bf > tol_bf) {
            printf("  fitq2 shape code=%s M=%u N=%u K=%u rin=%u rout=%u max_ref=%g max_f=%g max_bf=%g\n",
                   desc.name, sh.M, sh.N, sh.K, sh.rin, sh.rout, max_ref, max_f, max_bf);
            all_ok = false;
        }
        CHECK_HIP(hipFree(d_xbf));
        CHECK_HIP(hipFree(d_ybf));
        CHECK_HIP(hipFree(d_xrot));
        CHECK_HIP(hipFree(d_yt));
        CHECK_HIP(hipFree(d_yf));
        CHECK_HIP(hipFree(d_st));
        CHECK_HIP(hipFree(d_sr));
        CHECK_HIP(hipFree(d_is));
        CHECK_HIP(hipFree(d_os));
    }
    check_true("fitq2_prefill_and_qwen4_decode_shapes", all_ok);
}

void test_fitq2_qwen4_moe_decode_and_prefill_parity() {
    std::mt19937 rng(515151u);
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_s(0.05f, 0.12f);

    const uint32_t E = 8u;
    const uint32_t K_top = 4u;
    const uint32_t D = 256u;
    const uint32_t inter = 256u;
    const uint32_t inter2 = inter * 2u;
    const uint32_t gu_rin = 128u;
    const uint32_t gu_rout = 128u;
    const uint32_t dn_rin = 128u;
    const uint32_t dn_rout = 128u;
    const int gu_codes[8] = {2020, 10325, 2030, 10235, 4, 2030, 10325, 10235};
    const int dn_codes[8] = {2030, 10235, 4, 2020, 10325, 10235, 2030, 4};

    std::vector<ink::Qwen4FitqExpertDesc> descs(E);
    std::vector<uint32_t> gu_streams, dn_streams, gu_osigns, dn_osigns, dn_isigns;
    std::vector<uint16_t> gu_srow, dn_srow;
    std::vector<uint32_t> gu_isigns((D + 31u) / 32u);
    for (uint32_t& b : gu_isigns) b = rng();

    for (uint32_t e = 0u; e < E; ++e) {
        const auto c1 = ink::fitq2::lookup(gu_codes[e]);
        const auto c2 = ink::fitq2::lookup(dn_codes[e]);
        auto& d = descs[e];
        d.gu_code_id = static_cast<uint32_t>(c1.code_id);
        d.gu_W = static_cast<uint32_t>(c1.words());
        d.gu_unit = c1.unit_f32();
        d.gu_centre = c1.centre;
        d.gu_streams_off = static_cast<uint64_t>(gu_streams.size());
        d.gu_srow_off = static_cast<uint64_t>(gu_srow.size());
        d.gu_osigns_off = static_cast<uint64_t>(gu_osigns.size());
        const size_t n1 = static_cast<size_t>(D >> 4u) * (inter2 >> 4u) * d.gu_W;
        for (size_t i = 0u; i < n1; ++i) gu_streams.push_back(rng());
        for (uint32_t i = 0u; i < inter2; ++i) gu_srow.push_back(float_to_f16_bits(dist_s(rng)));
        for (uint32_t i = 0u; i < (inter2 + 31u) / 32u; ++i) gu_osigns.push_back(rng());

        d.dn_code_id = static_cast<uint32_t>(c2.code_id);
        d.dn_W = static_cast<uint32_t>(c2.words());
        d.dn_unit = c2.unit_f32();
        d.dn_centre = c2.centre;
        d.dn_streams_off = static_cast<uint64_t>(dn_streams.size());
        d.dn_srow_off = static_cast<uint64_t>(dn_srow.size());
        d.dn_osigns_off = static_cast<uint64_t>(dn_osigns.size());
        d.dn_isigns_off = static_cast<uint64_t>(dn_isigns.size());
        const size_t n2 = static_cast<size_t>(inter >> 4u) * (D >> 4u) * d.dn_W;
        for (size_t i = 0u; i < n2; ++i) dn_streams.push_back(rng());
        for (uint32_t i = 0u; i < D; ++i) dn_srow.push_back(float_to_f16_bits(dist_s(rng)));
        for (uint32_t i = 0u; i < (D + 31u) / 32u; ++i) dn_osigns.push_back(rng());
        for (uint32_t i = 0u; i < (inter + 31u) / 32u; ++i) dn_isigns.push_back(rng());
    }

    bool all_ok = true;
    for (uint32_t T : {1u, 20u}) {
        const uint32_t slots = T * K_top;
        std::vector<__hip_bfloat16> h_x_bf16(static_cast<size_t>(T) * D);
        std::vector<float> h_x(static_cast<size_t>(T) * D);
        for (size_t i = 0u; i < h_x.size(); ++i) {
            h_x_bf16[i] = __float2bfloat16(dist_x(rng));
            h_x[i] = __bfloat162float(h_x_bf16[i]);
        }
        std::vector<int32_t> h_ids(slots);
        std::vector<float> h_w(slots);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                h_ids[t * K_top + k] = (t == 3u && k == 3u) ? -1 : static_cast<int32_t>((t * 3u + k) % E);
                h_w[t * K_top + k] = 0.25f * (1.0f + 0.05f * static_cast<float>(k));
            }
        }

        std::vector<float> x_rot(h_x.size());
        cpu_fwht_rot(h_x.data(), gu_isigns.data(), x_rot.data(), T, D, gu_rin, false);
        std::vector<float> ref_out(static_cast<size_t>(T) * D, 0.0f);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K_top; ++k) {
                const int32_t eid = h_ids[t * K_top + k];
                if (eid < 0) continue;
                const auto& d = descs[static_cast<uint32_t>(eid)];
                const auto c1 = ink::fitq2::lookup(static_cast<int>(d.gu_code_id));
                const auto c2 = ink::fitq2::lookup(static_cast<int>(d.dn_code_id));
                std::vector<float> gu_mat(static_cast<size_t>(inter2) * D);
                ink::fitq2::reconstruct_rotated_f32(
                    c1, reinterpret_cast<const uint8_t*>(gu_streams.data() + d.gu_streams_off),
                    static_cast<size_t>(D >> 4u) * (inter2 >> 4u) * d.gu_W * sizeof(uint32_t),
                    gu_srow.data() + d.gu_srow_off, inter2, inter2, D, gu_mat.data(), gu_mat.size(), d.gu_unit);
                std::vector<float> gu_tilde(inter2, 0.0f);
                for (uint32_t r = 0u; r < inter2; ++r) {
                    float s = 0.0f;
                    for (uint32_t c = 0u; c < D; ++c) s += gu_mat[static_cast<size_t>(r) * D + c] * x_rot[static_cast<size_t>(t) * D + c];
                    gu_tilde[r] = s;
                }
                std::vector<float> gu(inter2);
                cpu_fwht_rot(gu_tilde.data(), gu_osigns.data() + d.gu_osigns_off, gu.data(), 1u, inter2, gu_rout, true);
                std::vector<float> act(inter);
                for (uint32_t i = 0u; i < inter; ++i) {
                    const float g = gu[i];
                    act[i] = (g / (1.0f + std::exp(-g))) * gu[inter + i];
                }
                std::vector<float> act_rot(inter);
                cpu_fwht_rot(act.data(), dn_isigns.data() + d.dn_isigns_off, act_rot.data(), 1u, inter, dn_rin, false);
                std::vector<float> dn_mat(static_cast<size_t>(D) * inter);
                ink::fitq2::reconstruct_rotated_f32(
                    c2, reinterpret_cast<const uint8_t*>(dn_streams.data() + d.dn_streams_off),
                    static_cast<size_t>(inter >> 4u) * (D >> 4u) * d.dn_W * sizeof(uint32_t),
                    dn_srow.data() + d.dn_srow_off, D, D, inter, dn_mat.data(), dn_mat.size(), d.dn_unit);
                std::vector<float> dn_tilde(D, 0.0f);
                for (uint32_t r = 0u; r < D; ++r) {
                    float s = 0.0f;
                    for (uint32_t c = 0u; c < inter; ++c) s += dn_mat[static_cast<size_t>(r) * inter + c] * act_rot[c];
                    dn_tilde[r] = s;
                }
                std::vector<float> dn(D);
                cpu_fwht_rot(dn_tilde.data(), dn_osigns.data() + d.dn_osigns_off, dn.data(), 1u, D, dn_rout, true);
                for (uint32_t r = 0u; r < D; ++r) ref_out[static_cast<size_t>(t) * D + r] += h_w[t * K_top + k] * dn[r];
            }
        }

        __hip_bfloat16 *d_x = nullptr, *d_out = nullptr;
        int32_t* d_ids = nullptr;
        float *d_w = nullptr, *d_xrot = nullptr, *d_gut = nullptr, *d_act = nullptr, *d_dnt = nullptr;
        ink::Qwen4FitqExpertDesc* d_descs = nullptr;
        uint32_t *d_gust = nullptr, *d_guos = nullptr, *d_guis = nullptr, *d_dnst = nullptr, *d_dnos = nullptr, *d_dnis = nullptr;
        uint16_t *d_gusr = nullptr, *d_dnsr = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x_bf16.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_out, ref_out.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_descs, descs.size() * sizeof(ink::Qwen4FitqExpertDesc)));
        CHECK_HIP(hipMalloc(&d_gust, gu_streams.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_gusr, gu_srow.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_guos, gu_osigns.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_guis, gu_isigns.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dnst, dn_streams.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dnsr, dn_srow.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_dnos, dn_osigns.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_dnis, dn_isigns.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_xrot, h_x.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_gut, static_cast<size_t>(slots) * inter2 * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_act, static_cast<size_t>(slots) * inter * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_dnt, static_cast<size_t>(slots) * D * sizeof(float)));

        CHECK_HIP(hipMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_descs, descs.data(), descs.size() * sizeof(ink::Qwen4FitqExpertDesc), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_gust, gu_streams.data(), gu_streams.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_gusr, gu_srow.data(), gu_srow.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_guos, gu_osigns.data(), gu_osigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_guis, gu_isigns.data(), gu_isigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dnst, dn_streams.data(), dn_streams.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dnsr, dn_srow.data(), dn_srow.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dnos, dn_osigns.data(), dn_osigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dnis, dn_isigns.data(), dn_isigns.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

        ink::rocm_fitq::launch_fitq2_qwen4_moe_bf16(
            d_x, d_ids, d_w, d_descs,
            d_gust, d_gusr, d_guos, d_guis,
            d_dnst, d_dnsr, d_dnos, d_dnis,
            d_xrot, d_gut, d_act, d_dnt, d_out,
            T, K_top, D, inter, gu_rin, gu_rout, dn_rin, dn_rout, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got(ref_out.size());
        CHECK_HIP(hipMemcpy(got.data(), d_out, got.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        float max_err = 0.0f;
        float max_ref = 0.0f;
        for (size_t i = 0u; i < ref_out.size(); ++i) {
            const float r = __bfloat162float(__float2bfloat16(ref_out[i]));
            max_ref = std::max(max_ref, std::fabs(r));
            max_err = std::max(max_err, std::fabs(__bfloat162float(got[i]) - r));
        }
        const float tol = std::max(1e-3f, 0.02f * max_ref);
        if (max_ref < 0.01f || max_err > tol) {
            printf("  fitq2_qwen4_moe T=%u max_ref=%g max_err=%g tol=%g\n", T, max_ref, max_err, tol);
            all_ok = false;
        }
        CHECK_HIP(hipFree(d_x));
        CHECK_HIP(hipFree(d_out));
        CHECK_HIP(hipFree(d_ids));
        CHECK_HIP(hipFree(d_w));
        CHECK_HIP(hipFree(d_descs));
        CHECK_HIP(hipFree(d_gust));
        CHECK_HIP(hipFree(d_gusr));
        CHECK_HIP(hipFree(d_guos));
        CHECK_HIP(hipFree(d_guis));
        CHECK_HIP(hipFree(d_dnst));
        CHECK_HIP(hipFree(d_dnsr));
        CHECK_HIP(hipFree(d_dnos));
        CHECK_HIP(hipFree(d_dnis));
        CHECK_HIP(hipFree(d_xrot));
        CHECK_HIP(hipFree(d_gut));
        CHECK_HIP(hipFree(d_act));
        CHECK_HIP(hipFree(d_dnt));
    }
    check_true("fitq2_qwen4_moe_decode_and_prefill_parity", all_ok);
}

}

int main() {
    test_custom_decoder_policy_decoupling();
    test_fitq_fwht_all_blocks();
    test_fitq_packed_all_codes();
    test_fitq_plain8_shapes();
    test_fitq_qwen4_moe_mixed_codes();
    test_exl3_decoder_policy_all_bitrates();
    test_fitq2_packed_all_15_codes();
    test_fitq2_nemochonk_moe_relu2_mixed_codes();
    test_fitq2_prefill_and_qwen4_decode_shapes();
    test_fitq2_qwen4_moe_decode_and_prefill_parity();
    printf("=== ROCm Quant Skeleton Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
