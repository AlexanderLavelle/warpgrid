#include "cuda/kernels_fitq.cuh"
#include "cuda/quant_skeleton.cuh"
#include "fitq2_format.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

__nv_bfloat16 f32_to_bf16(float f) {
    return __float2bfloat16(f);
}

float bf16_to_f32(__nv_bfloat16 b) {
    return __bfloat162float(b);
}

float clamped_relu2_ref(float x, float clamp_scale) {
    float c = clamp_scale * std::tanh(x / clamp_scale);
    float cb = bf16_to_f32(f32_to_bf16(c));
    float r = cb > 0.0f ? cb : 0.0f;
    return r * r;
}

std::vector<uint32_t> make_words(size_t n, uint32_t seed) {
    std::vector<uint32_t> out(n);
    uint32_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        out[i] = st;
    }
    return out;
}

std::vector<float> make_floats(size_t n, uint32_t seed, float scale = 0.5f) {
    std::vector<float> out(n);
    uint32_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        int32_t v = static_cast<int32_t>(st >> 16u) - 32768;
        out[i] = (static_cast<float>(v) / 32768.0f) * scale;
    }
    return out;
}

std::vector<uint16_t> make_scales_f16(size_t n, uint32_t seed) {
    std::vector<uint16_t> out(n);
    uint32_t st = seed;
    for (size_t i = 0; i < n; ++i) {
        st = st * 1664525u + 1013904223u;
        float v = 0.02f + 0.08f * (static_cast<float>((st >> 16u) & 0xFFFFu) / 65535.0f);
        out[i] = f32_to_f16_bits(v);
    }
    return out;
}

void ref_matmul_f32(const std::vector<float>& W, size_t N, size_t K, const float* x, size_t M, float* y) {
    for (size_t m = 0; m < M; ++m) {
        for (size_t r = 0; r < N; ++r) {
            double acc = 0.0;
            for (size_t c = 0; c < K; ++c) {
                acc += static_cast<double>(W[r * K + c]) * static_cast<double>(x[m * K + c]);
            }
            y[m * N + r] = static_cast<float>(acc);
        }
    }
}

void check_parity(const char* name, const std::vector<float>& got, const std::vector<float>& ref, float tol) {
    float max_err = 0.0f;
    float max_ref = 1e-6f;
    bool all_finite = (got.size() == ref.size());
    for (size_t i = 0; i < ref.size() && all_finite; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            all_finite = false;
            break;
        }
        float diff = std::fabs(got[i] - ref[i]);
        if (!std::isfinite(diff)) {
            all_finite = false;
            break;
        }
        max_err = std::max(max_err, diff);
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    float rel = max_err / max_ref;
    if (all_finite && std::isfinite(max_err) && (max_err <= tol || rel <= tol)) {
        printf("[PASS] %s (max_err=%.6g, rel=%.6g)\n", name, max_err, rel);
        ++g_pass;
    } else {
        fprintf(stderr, "[FAIL] %s (finite=%d, max_err=%.6g, rel=%.6g, tol=%.6g)\n",
                name, all_finite ? 1 : 0, max_err, rel, tol);
        ++g_fail;
    }
}

void test_fitq2_all_15_trellis_codes_and_plain8() {
    const uint32_t N = 128u;
    const uint32_t K = 256u;
    const uint32_t ms[3] = {1u, 4u, 20u};
    const uint32_t rot_in = 128u;
    const uint32_t rot_out = 128u;

    std::vector<uint32_t> h_sin = make_words(K / 32u, 0x11223344u);
    std::vector<uint32_t> h_sout = make_words(N / 32u, 0x55667788u);
    std::vector<uint16_t> h_srow = make_scales_f16(N, 0x99AABBCCu);
    std::vector<float> h_srow_f32(N);
    for (uint32_t i = 0; i < N; ++i) h_srow_f32[i] = ink::fitq2::f16_to_f32(h_srow[i]);

    uint32_t* d_sin = nullptr;
    uint32_t* d_sout = nullptr;
    uint16_t* d_srow = nullptr;
    float* d_x = nullptr;
    float* d_x_rot = nullptr;
    float* d_y_tilde = nullptr;
    float* d_y = nullptr;
    __nv_bfloat16* d_x_bf16 = nullptr;
    __nv_bfloat16* d_y_bf16 = nullptr;

    check_cuda(cudaMalloc(&d_sin, h_sin.size() * sizeof(uint32_t)), "malloc sin");
    check_cuda(cudaMalloc(&d_sout, h_sout.size() * sizeof(uint32_t)), "malloc sout");
    check_cuda(cudaMalloc(&d_srow, h_srow.size() * sizeof(uint16_t)), "malloc srow");
    check_cuda(cudaMalloc(&d_x, 20u * K * sizeof(float)), "malloc x");
    check_cuda(cudaMalloc(&d_x_rot, 20u * K * sizeof(float)), "malloc x_rot");
    check_cuda(cudaMalloc(&d_y_tilde, 20u * N * sizeof(float)), "malloc y_tilde");
    check_cuda(cudaMalloc(&d_y, 20u * N * sizeof(float)), "malloc y");
    check_cuda(cudaMalloc(&d_x_bf16, 20u * K * sizeof(__nv_bfloat16)), "malloc x_bf16");
    check_cuda(cudaMalloc(&d_y_bf16, 20u * N * sizeof(__nv_bfloat16)), "malloc y_bf16");

    check_cuda(cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "cpy sin");
    check_cuda(cudaMemcpy(d_sout, h_sout.data(), h_sout.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "cpy sout");
    check_cuda(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy srow");

    for (size_t ci = 0; ci < ink::fitq2::kFitq2CodeCount; ++ci) {
        const ink::fitq2::Fitq2CodeDesc& desc = ink::fitq2::FITQ2_CODE_TABLE[ci];
        std::vector<float> W_ref(static_cast<size_t>(N) * K);

        if (desc.family == ink::fitq2::Family::plain8) {
            std::vector<uint8_t> h_u8(static_cast<size_t>(N) * K);
            uint32_t st = 0xCAFEBABEu;
            for (size_t i = 0; i < h_u8.size(); ++i) {
                st = st * 1664525u + 1013904223u;
                h_u8[i] = static_cast<uint8_t>(st >> 24u);
            }
            ink::fitq2::reconstruct_unrotated_f32(
                desc, h_u8.data(), h_u8.size(), h_srow_f32.data(), N, N, K,
                rot_in, h_sin.data(), h_sin.size(), rot_out, h_sout.data(), h_sout.size(),
                W_ref.data(), W_ref.size(), 0.0f);

            uint8_t* d_u8 = nullptr;
            check_cuda(cudaMalloc(&d_u8, h_u8.size()), "malloc u8");
            check_cuda(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice), "cpy u8");

            for (uint32_t M : ms) {
                std::vector<float> h_x = make_floats(static_cast<size_t>(M) * K, 0x100u + M);
                std::vector<float> h_ref(static_cast<size_t>(M) * N);
                std::vector<float> h_got(static_cast<size_t>(M) * N);
                ref_matmul_f32(W_ref, N, K, h_x.data(), M, h_ref.data());
                check_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
                ink::cuda_fitq::launch_fitq2_plain8_linear_f32(
                    d_x, d_u8, d_srow, d_sin, d_sout, d_x_rot, d_y_tilde, d_y,
                    M, N, K, rot_in, rot_out, nullptr);
                check_cuda(cudaDeviceSynchronize(), "sync plain8");
                check_cuda(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
                std::string tname = std::string("fitq2_plain8_f32_M") + std::to_string(M);
                check_parity(tname.c_str(), h_got, h_ref, 5e-4f);
            }
            cudaFree(d_u8);
            continue;
        }

        const size_t n_tiles = static_cast<size_t>(N / 16u) * static_cast<size_t>(K / 16u);
        std::vector<uint32_t> h_st = make_words(n_tiles * static_cast<size_t>(desc.words()), 0x2000u + static_cast<uint32_t>(ci) * 17u);
        const float unit_override = (ci % 3u == 0u) ? (desc.unit_f32() * 1.125f) : 0.0f;
        const float unit_eff = (unit_override > 0.0f) ? unit_override : desc.unit_f32();

        ink::fitq2::reconstruct_unrotated_f32(
            desc, reinterpret_cast<const uint8_t*>(h_st.data()), h_st.size() * sizeof(uint32_t),
            h_srow_f32.data(), N, N, K,
            rot_in, h_sin.data(), h_sin.size(), rot_out, h_sout.data(), h_sout.size(),
            W_ref.data(), W_ref.size(), unit_override);

        uint32_t* d_st = nullptr;
        check_cuda(cudaMalloc(&d_st, h_st.size() * sizeof(uint32_t)), "malloc st");
        check_cuda(cudaMemcpy(d_st, h_st.data(), h_st.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "cpy st");

        for (uint32_t M : ms) {
            std::vector<float> h_x = make_floats(static_cast<size_t>(M) * K, 0x300u + M * 31u + static_cast<uint32_t>(ci));
            std::vector<float> h_ref(static_cast<size_t>(M) * N);
            std::vector<float> h_got(static_cast<size_t>(M) * N);
            ref_matmul_f32(W_ref, N, K, h_x.data(), M, h_ref.data());

            check_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
            ink::cuda_fitq::launch_fitq2_packed_linear_f32(
                d_x, d_st, d_srow, d_sin, d_sout, d_x_rot, d_y_tilde, d_y,
                M, N, K, static_cast<uint32_t>(ci), unit_eff, desc.centre,
                rot_in, rot_out, nullptr);
            check_cuda(cudaDeviceSynchronize(), "sync packed f32");
            check_cuda(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy y");
            std::string tname = std::string("fitq2_") + desc.name + "_f32_M" + std::to_string(M);
            check_parity(tname.c_str(), h_got, h_ref, 5e-4f);

            std::vector<__nv_bfloat16> h_x_bf(h_x.size());
            std::vector<float> h_x_q(h_x.size());
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x_bf[i] = f32_to_bf16(h_x[i]);
                h_x_q[i] = bf16_to_f32(h_x_bf[i]);
            }
            ref_matmul_f32(W_ref, N, K, h_x_q.data(), M, h_ref.data());
            check_cuda(cudaMemcpy(d_x_bf16, h_x_bf.data(), h_x_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cpy x_bf16");
            ink::cuda_fitq::launch_fitq2_packed_linear_bf16(
                d_x_bf16, d_st, d_srow, d_sin, d_sout, d_x_rot, d_y_tilde, d_y_bf16, nullptr,
                M, N, K, static_cast<uint32_t>(ci), unit_eff, desc.centre,
                rot_in, rot_out, nullptr);
            check_cuda(cudaDeviceSynchronize(), "sync packed bf16");
            std::vector<__nv_bfloat16> h_y_bf(static_cast<size_t>(M) * N);
            check_cuda(cudaMemcpy(h_y_bf.data(), d_y_bf16, h_y_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "cpy y_bf16");
            for (size_t i = 0; i < h_y_bf.size(); ++i) h_got[i] = bf16_to_f32(h_y_bf[i]);
            std::string bname = std::string("fitq2_") + desc.name + "_bf16_M" + std::to_string(M);
            check_parity(bname.c_str(), h_got, h_ref, 2e-2f);
        }
        cudaFree(d_st);
    }

    cudaFree(d_sin);
    cudaFree(d_sout);
    cudaFree(d_srow);
    cudaFree(d_x);
    cudaFree(d_x_rot);
    cudaFree(d_y_tilde);
    cudaFree(d_y);
    cudaFree(d_x_bf16);
    cudaFree(d_y_bf16);
}

void test_fitq2_qwen4_moe_mixed_codes() {
    const uint32_t T = 3u;
    const uint32_t K_top = 2u;
    const uint32_t E = 4u;
    const uint32_t D = 128u;
    const uint32_t inter = 128u;
    const uint32_t inter2 = inter * 2u;
    const uint32_t rot = 128u;
    const uint32_t gu_codes[4] = {4u, 6u, 8u, 10u};
    const uint32_t dn_codes[4] = {5u, 7u, 12u, 14u};

    std::vector<ink::Qwen4FitqExpertDesc> descs(E);
    std::vector<uint32_t> h_gu_st, h_dn_st;
    std::vector<uint16_t> h_gu_sr(E * inter2), h_dn_sr(E * D);
    std::vector<uint32_t> h_gu_is = make_words(D / 32u, 0xA1u);
    std::vector<uint32_t> h_gu_os = make_words(E * (inter2 / 32u), 0xB2u);
    std::vector<uint32_t> h_dn_is = make_words(E * (inter / 32u), 0xC3u);
    std::vector<uint32_t> h_dn_os = make_words(E * (D / 32u), 0xD4u);

    std::vector<std::vector<float>> W_gu(E), W_dn(E);
    for (uint32_t e = 0; e < E; ++e) {
        const auto& gd = ink::fitq2::FITQ2_CODE_TABLE[gu_codes[e]];
        const auto& dd = ink::fitq2::FITQ2_CODE_TABLE[dn_codes[e]];
        const size_t g_words = static_cast<size_t>(inter2 / 16u) * static_cast<size_t>(D / 16u) * static_cast<size_t>(gd.words());
        const size_t d_words = static_cast<size_t>(D / 16u) * static_cast<size_t>(inter / 16u) * static_cast<size_t>(dd.words());
        std::vector<uint32_t> gs = make_words(g_words, 0x1000u + e * 13u);
        std::vector<uint32_t> ds = make_words(d_words, 0x2000u + e * 19u);
        std::vector<uint16_t> gsr = make_scales_f16(inter2, 0x3000u + e);
        std::vector<uint16_t> dsr = make_scales_f16(D, 0x4000u + e);
        std::copy(gsr.begin(), gsr.end(), h_gu_sr.begin() + static_cast<size_t>(e) * inter2);
        std::copy(dsr.begin(), dsr.end(), h_dn_sr.begin() + static_cast<size_t>(e) * D);

        ink::Qwen4FitqExpertDesc desc{};
        desc.gu_streams_off = h_gu_st.size();
        desc.gu_srow_off = static_cast<size_t>(e) * inter2;
        desc.gu_osigns_off = static_cast<size_t>(e) * (inter2 / 32u);
        desc.gu_code_id = gu_codes[e];
        desc.gu_W = static_cast<uint32_t>(gd.words());
        desc.gu_unit = gd.unit_f32();
        desc.gu_centre = gd.centre;
        desc.dn_streams_off = h_dn_st.size();
        desc.dn_srow_off = static_cast<size_t>(e) * D;
        desc.dn_osigns_off = static_cast<size_t>(e) * (D / 32u);
        desc.dn_isigns_off = static_cast<size_t>(e) * (inter / 32u);
        desc.dn_code_id = dn_codes[e];
        desc.dn_W = static_cast<uint32_t>(dd.words());
        desc.dn_unit = dd.unit_f32();
        desc.dn_centre = dd.centre;
        descs[e] = desc;

        h_gu_st.insert(h_gu_st.end(), gs.begin(), gs.end());
        h_dn_st.insert(h_dn_st.end(), ds.begin(), ds.end());

        std::vector<float> gsr_f(inter2), dsr_f(D);
        for (uint32_t i = 0; i < inter2; ++i) gsr_f[i] = ink::fitq2::f16_to_f32(gsr[i]);
        for (uint32_t i = 0; i < D; ++i) dsr_f[i] = ink::fitq2::f16_to_f32(dsr[i]);
        W_gu[e].resize(static_cast<size_t>(inter2) * D);
        W_dn[e].resize(static_cast<size_t>(D) * inter);
        ink::fitq2::reconstruct_unrotated_f32(
            gd, reinterpret_cast<const uint8_t*>(gs.data()), gs.size() * 4u,
            gsr_f.data(), inter2, inter2, D,
            rot, h_gu_is.data(), D / 32u, rot, h_gu_os.data() + desc.gu_osigns_off, inter2 / 32u,
            W_gu[e].data(), W_gu[e].size(), 0.0f);
        ink::fitq2::reconstruct_unrotated_f32(
            dd, reinterpret_cast<const uint8_t*>(ds.data()), ds.size() * 4u,
            dsr_f.data(), D, D, inter,
            rot, h_dn_is.data() + desc.dn_isigns_off, inter / 32u, rot, h_dn_os.data() + desc.dn_osigns_off, D / 32u,
            W_dn[e].data(), W_dn[e].size(), 0.0f);
    }

    std::vector<float> h_x = make_floats(T * D, 0x7777u, 0.25f);
    std::vector<__nv_bfloat16> h_x_bf(T * D);
    std::vector<float> h_x_q(T * D);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x_bf[i] = f32_to_bf16(h_x[i]);
        h_x_q[i] = bf16_to_f32(h_x_bf[i]);
    }
    const int32_t h_ids[6] = {0, 3, 1, 2, 2, 0};
    const float h_w[6] = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f};

    std::vector<float> h_ref(T * D, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < K_top; ++k) {
            int32_t eid = h_ids[t * K_top + k];
            float wt = h_w[t * K_top + k];
            std::vector<float> gu(inter2), act(inter), dn(D);
            ref_matmul_f32(W_gu[eid], inter2, D, h_x_q.data() + t * D, 1u, gu.data());
            for (uint32_t i = 0; i < inter; ++i) {
                float g = gu[i];
                act[i] = (g / (1.0f + std::exp(-g))) * gu[inter + i];
            }
            ref_matmul_f32(W_dn[eid], D, inter, act.data(), 1u, dn.data());
            for (uint32_t i = 0; i < D; ++i) h_ref[t * D + i] += wt * dn[i];
        }
    }

    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_out = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    ink::Qwen4FitqExpertDesc* d_descs = nullptr;
    uint32_t *d_gu_st = nullptr, *d_dn_st = nullptr, *d_gu_is = nullptr, *d_gu_os = nullptr, *d_dn_is = nullptr, *d_dn_os = nullptr;
    uint16_t *d_gu_sr = nullptr, *d_dn_sr = nullptr;
    float *d_xrot = nullptr, *d_gut = nullptr, *d_act = nullptr, *d_dnt = nullptr;

    check_cuda(cudaMalloc(&d_x, T * D * sizeof(__nv_bfloat16)), "q4moe x");
    check_cuda(cudaMalloc(&d_out, T * D * sizeof(__nv_bfloat16)), "q4moe out");
    check_cuda(cudaMalloc(&d_ids, T * K_top * sizeof(int32_t)), "q4moe ids");
    check_cuda(cudaMalloc(&d_w, T * K_top * sizeof(float)), "q4moe w");
    check_cuda(cudaMalloc(&d_descs, E * sizeof(ink::Qwen4FitqExpertDesc)), "q4moe descs");
    check_cuda(cudaMalloc(&d_gu_st, h_gu_st.size() * 4u), "q4moe gu_st");
    check_cuda(cudaMalloc(&d_dn_st, h_dn_st.size() * 4u), "q4moe dn_st");
    check_cuda(cudaMalloc(&d_gu_sr, h_gu_sr.size() * 2u), "q4moe gu_sr");
    check_cuda(cudaMalloc(&d_dn_sr, h_dn_sr.size() * 2u), "q4moe dn_sr");
    check_cuda(cudaMalloc(&d_gu_is, h_gu_is.size() * 4u), "q4moe gu_is");
    check_cuda(cudaMalloc(&d_gu_os, h_gu_os.size() * 4u), "q4moe gu_os");
    check_cuda(cudaMalloc(&d_dn_is, h_dn_is.size() * 4u), "q4moe dn_is");
    check_cuda(cudaMalloc(&d_dn_os, h_dn_os.size() * 4u), "q4moe dn_os");
    check_cuda(cudaMalloc(&d_xrot, T * D * sizeof(float)), "q4moe xrot");
    check_cuda(cudaMalloc(&d_gut, T * K_top * inter2 * sizeof(float)), "q4moe gut");
    check_cuda(cudaMalloc(&d_act, T * K_top * inter * sizeof(float)), "q4moe act");
    check_cuda(cudaMalloc(&d_dnt, T * K_top * D * sizeof(float)), "q4moe dnt");

    check_cuda(cudaMemcpy(d_x, h_x_bf.data(), T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cpy x");
    check_cuda(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice), "cpy ids");
    check_cuda(cudaMemcpy(d_w, h_w, sizeof(h_w), cudaMemcpyHostToDevice), "cpy w");
    check_cuda(cudaMemcpy(d_descs, descs.data(), E * sizeof(ink::Qwen4FitqExpertDesc), cudaMemcpyHostToDevice), "cpy descs");
    check_cuda(cudaMemcpy(d_gu_st, h_gu_st.data(), h_gu_st.size() * 4u, cudaMemcpyHostToDevice), "cpy gu_st");
    check_cuda(cudaMemcpy(d_dn_st, h_dn_st.data(), h_dn_st.size() * 4u, cudaMemcpyHostToDevice), "cpy dn_st");
    check_cuda(cudaMemcpy(d_gu_sr, h_gu_sr.data(), h_gu_sr.size() * 2u, cudaMemcpyHostToDevice), "cpy gu_sr");
    check_cuda(cudaMemcpy(d_dn_sr, h_dn_sr.data(), h_dn_sr.size() * 2u, cudaMemcpyHostToDevice), "cpy dn_sr");
    check_cuda(cudaMemcpy(d_gu_is, h_gu_is.data(), h_gu_is.size() * 4u, cudaMemcpyHostToDevice), "cpy gu_is");
    check_cuda(cudaMemcpy(d_gu_os, h_gu_os.data(), h_gu_os.size() * 4u, cudaMemcpyHostToDevice), "cpy gu_os");
    check_cuda(cudaMemcpy(d_dn_is, h_dn_is.data(), h_dn_is.size() * 4u, cudaMemcpyHostToDevice), "cpy dn_is");
    check_cuda(cudaMemcpy(d_dn_os, h_dn_os.data(), h_dn_os.size() * 4u, cudaMemcpyHostToDevice), "cpy dn_os");

    ink::cuda_fitq::launch_fitq2_qwen4_moe_bf16(
        d_x, d_ids, d_w, d_descs,
        d_gu_st, d_gu_sr, d_gu_os, d_gu_is,
        d_dn_st, d_dn_sr, d_dn_os, d_dn_is,
        d_xrot, d_gut, d_act, d_dnt, d_out,
        T, K_top, D, inter, rot, rot, rot, rot, nullptr);
    check_cuda(cudaDeviceSynchronize(), "sync q4moe");

    std::vector<__nv_bfloat16> h_out_bf(T * D);
    std::vector<float> h_got(T * D);
    check_cuda(cudaMemcpy(h_out_bf.data(), d_out, T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "cpy out");
    for (size_t i = 0; i < h_out_bf.size(); ++i) h_got[i] = bf16_to_f32(h_out_bf[i]);
    check_parity("fitq2_qwen4_moe_mixed_codes", h_got, h_ref, 2.5e-2f);

    cudaFree(d_x); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_descs);
    cudaFree(d_gu_st); cudaFree(d_dn_st); cudaFree(d_gu_sr); cudaFree(d_dn_sr);
    cudaFree(d_gu_is); cudaFree(d_gu_os); cudaFree(d_dn_is); cudaFree(d_dn_os);
    cudaFree(d_xrot); cudaFree(d_gut); cudaFree(d_act); cudaFree(d_dnt);
}

void test_fitq2_nemochonk_moe_tp2() {
    const uint32_t T = 2u;
    const uint32_t K_top = 2u;
    const uint32_t E = 4u;
    const uint32_t D_lat = 128u;
    const uint32_t inter = 128u;
    const uint32_t rot = 128u;
    const float clamp_scale = 7.0f;
    const uint32_t w1_codes[4] = {0u, 3u, 6u, 11u};
    const uint32_t w2_codes[4] = {1u, 2u, 9u, 13u};

    std::vector<ink::cuda_fitq::Fitq2NemoChonkExpertDesc> descs(E);
    std::vector<uint32_t> h_w1_st, h_w2_st;
    std::vector<uint16_t> h_w1_sr(E * inter), h_w2_sr(E * D_lat);
    std::vector<uint32_t> h_w1_is = make_words(D_lat / 32u, 0xE1u);
    std::vector<uint32_t> h_w1_os = make_words(E * (inter / 32u), 0xE2u);
    std::vector<uint32_t> h_w2_is = make_words(E * (inter / 32u), 0xE3u);
    std::vector<uint32_t> h_w2_os = make_words(E * (D_lat / 32u), 0xE4u);
    std::vector<std::vector<float>> W1(E), W2(E);

    for (uint32_t e = 0; e < E; ++e) {
        const auto& d1 = ink::fitq2::FITQ2_CODE_TABLE[w1_codes[e]];
        const auto& d2 = ink::fitq2::FITQ2_CODE_TABLE[w2_codes[e]];
        const size_t w1_w = static_cast<size_t>(inter / 16u) * static_cast<size_t>(D_lat / 16u) * static_cast<size_t>(d1.words());
        const size_t w2_w = static_cast<size_t>(D_lat / 16u) * static_cast<size_t>(inter / 16u) * static_cast<size_t>(d2.words());
        std::vector<uint32_t> s1 = make_words(w1_w, 0x5000u + e * 7u);
        std::vector<uint32_t> s2 = make_words(w2_w, 0x6000u + e * 11u);
        std::vector<uint16_t> sr1 = make_scales_f16(inter, 0x7000u + e);
        std::vector<uint16_t> sr2 = make_scales_f16(D_lat, 0x8000u + e);
        std::copy(sr1.begin(), sr1.end(), h_w1_sr.begin() + static_cast<size_t>(e) * inter);
        std::copy(sr2.begin(), sr2.end(), h_w2_sr.begin() + static_cast<size_t>(e) * D_lat);

        ink::cuda_fitq::Fitq2NemoChonkExpertDesc desc{};
        desc.w1_streams_off = h_w1_st.size();
        desc.w1_srow_off = static_cast<size_t>(e) * inter;
        desc.w1_osigns_off = static_cast<size_t>(e) * (inter / 32u);
        desc.w1_code_idx = w1_codes[e];
        desc.w1_unit = d1.unit_f32();
        desc.w1_centre = d1.centre;
        desc.w2_streams_off = h_w2_st.size();
        desc.w2_srow_off = static_cast<size_t>(e) * D_lat;
        desc.w2_osigns_off = static_cast<size_t>(e) * (D_lat / 32u);
        desc.w2_isigns_off = static_cast<size_t>(e) * (inter / 32u);
        desc.w2_code_idx = w2_codes[e];
        desc.w2_unit = d2.unit_f32();
        desc.w2_centre = d2.centre;
        descs[e] = desc;

        h_w1_st.insert(h_w1_st.end(), s1.begin(), s1.end());
        h_w2_st.insert(h_w2_st.end(), s2.begin(), s2.end());

        std::vector<float> sr1_f(inter), sr2_f(D_lat);
        for (uint32_t i = 0; i < inter; ++i) sr1_f[i] = ink::fitq2::f16_to_f32(sr1[i]);
        for (uint32_t i = 0; i < D_lat; ++i) sr2_f[i] = ink::fitq2::f16_to_f32(sr2[i]);
        W1[e].resize(static_cast<size_t>(inter) * D_lat);
        W2[e].resize(static_cast<size_t>(D_lat) * inter);
        ink::fitq2::reconstruct_unrotated_f32(
            d1, reinterpret_cast<const uint8_t*>(s1.data()), s1.size() * 4u,
            sr1_f.data(), inter, inter, D_lat,
            rot, h_w1_is.data(), D_lat / 32u, rot, h_w1_os.data() + desc.w1_osigns_off, inter / 32u,
            W1[e].data(), W1[e].size(), 0.0f);
        ink::fitq2::reconstruct_unrotated_f32(
            d2, reinterpret_cast<const uint8_t*>(s2.data()), s2.size() * 4u,
            sr2_f.data(), D_lat, D_lat, inter,
            rot, h_w2_is.data() + desc.w2_isigns_off, inter / 32u, rot, h_w2_os.data() + desc.w2_osigns_off, D_lat / 32u,
            W2[e].data(), W2[e].size(), 0.0f);
    }

    std::vector<float> h_x = make_floats(T * D_lat, 0x9999u, 0.4f);
    std::vector<__nv_bfloat16> h_x_bf(T * D_lat);
    std::vector<float> h_x_q(T * D_lat);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x_bf[i] = f32_to_bf16(h_x[i]);
        h_x_q[i] = bf16_to_f32(h_x_bf[i]);
    }
    const int32_t h_ids[4] = {0, 2, 1, 3};
    const float h_w[4] = {0.55f, 0.45f, 0.35f, 0.65f};

    std::vector<float> h_ref(T * D_lat, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < K_top; ++k) {
            int32_t eid = h_ids[t * K_top + k];
            float wt = h_w[t * K_top + k];
            std::vector<float> u(inter), act(inter), o(D_lat);
            ref_matmul_f32(W1[eid], inter, D_lat, h_x_q.data() + t * D_lat, 1u, u.data());
            for (uint32_t i = 0; i < inter; ++i) act[i] = clamped_relu2_ref(u[i], clamp_scale);
            ref_matmul_f32(W2[eid], D_lat, inter, act.data(), 1u, o.data());
            for (uint32_t i = 0; i < D_lat; ++i) h_ref[t * D_lat + i] += wt * o[i];
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_out0 = nullptr, *d_out1 = nullptr;
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    ink::cuda_fitq::Fitq2NemoChonkExpertDesc* d_descs = nullptr;
    uint32_t *d_w1_st = nullptr, *d_w2_st = nullptr, *d_w1_is = nullptr, *d_w1_os = nullptr, *d_w2_is = nullptr, *d_w2_os = nullptr;
    uint16_t *d_w1_sr = nullptr, *d_w2_sr = nullptr;
    float *d_xrot = nullptr, *d_w1t = nullptr, *d_act = nullptr, *d_w2t = nullptr;

    check_cuda(cudaMalloc(&d_x, T * D_lat * sizeof(__nv_bfloat16)), "ncmoe x");
    check_cuda(cudaMalloc(&d_out0, T * D_lat * sizeof(__nv_bfloat16)), "ncmoe out0");
    check_cuda(cudaMalloc(&d_out1, T * D_lat * sizeof(__nv_bfloat16)), "ncmoe out1");
    check_cuda(cudaMalloc(&d_ids, T * K_top * sizeof(int32_t)), "ncmoe ids");
    check_cuda(cudaMalloc(&d_w, T * K_top * sizeof(float)), "ncmoe w");
    check_cuda(cudaMalloc(&d_descs, E * sizeof(ink::cuda_fitq::Fitq2NemoChonkExpertDesc)), "ncmoe descs");
    check_cuda(cudaMalloc(&d_w1_st, h_w1_st.size() * 4u), "ncmoe w1_st");
    check_cuda(cudaMalloc(&d_w2_st, h_w2_st.size() * 4u), "ncmoe w2_st");
    check_cuda(cudaMalloc(&d_w1_sr, h_w1_sr.size() * 2u), "ncmoe w1_sr");
    check_cuda(cudaMalloc(&d_w2_sr, h_w2_sr.size() * 2u), "ncmoe w2_sr");
    check_cuda(cudaMalloc(&d_w1_is, h_w1_is.size() * 4u), "ncmoe w1_is");
    check_cuda(cudaMalloc(&d_w1_os, h_w1_os.size() * 4u), "ncmoe w1_os");
    check_cuda(cudaMalloc(&d_w2_is, h_w2_is.size() * 4u), "ncmoe w2_is");
    check_cuda(cudaMalloc(&d_w2_os, h_w2_os.size() * 4u), "ncmoe w2_os");
    check_cuda(cudaMalloc(&d_xrot, T * D_lat * sizeof(float)), "ncmoe xrot");
    check_cuda(cudaMalloc(&d_w1t, T * K_top * inter * sizeof(float)), "ncmoe w1t");
    check_cuda(cudaMalloc(&d_act, T * K_top * inter * sizeof(float)), "ncmoe act");
    check_cuda(cudaMalloc(&d_w2t, T * K_top * D_lat * sizeof(float)), "ncmoe w2t");

    check_cuda(cudaMemcpy(d_x, h_x_bf.data(), T * D_lat * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "cpy x");
    check_cuda(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice), "cpy ids");
    check_cuda(cudaMemcpy(d_w, h_w, sizeof(h_w), cudaMemcpyHostToDevice), "cpy w");
    check_cuda(cudaMemcpy(d_descs, descs.data(), E * sizeof(ink::cuda_fitq::Fitq2NemoChonkExpertDesc), cudaMemcpyHostToDevice), "cpy descs");
    check_cuda(cudaMemcpy(d_w1_st, h_w1_st.data(), h_w1_st.size() * 4u, cudaMemcpyHostToDevice), "cpy w1_st");
    check_cuda(cudaMemcpy(d_w2_st, h_w2_st.data(), h_w2_st.size() * 4u, cudaMemcpyHostToDevice), "cpy w2_st");
    check_cuda(cudaMemcpy(d_w1_sr, h_w1_sr.data(), h_w1_sr.size() * 2u, cudaMemcpyHostToDevice), "cpy w1_sr");
    check_cuda(cudaMemcpy(d_w2_sr, h_w2_sr.data(), h_w2_sr.size() * 2u, cudaMemcpyHostToDevice), "cpy w2_sr");
    check_cuda(cudaMemcpy(d_w1_is, h_w1_is.data(), h_w1_is.size() * 4u, cudaMemcpyHostToDevice), "cpy w1_is");
    check_cuda(cudaMemcpy(d_w1_os, h_w1_os.data(), h_w1_os.size() * 4u, cudaMemcpyHostToDevice), "cpy w1_os");
    check_cuda(cudaMemcpy(d_w2_is, h_w2_is.data(), h_w2_is.size() * 4u, cudaMemcpyHostToDevice), "cpy w2_is");
    check_cuda(cudaMemcpy(d_w2_os, h_w2_os.data(), h_w2_os.size() * 4u, cudaMemcpyHostToDevice), "cpy w2_os");

    ink::cuda_fitq::launch_fitq2_nemochonk_moe_bf16(
        d_x, d_ids, d_w, d_descs,
        d_w1_st, d_w1_sr, d_w1_os, d_w1_is,
        d_w2_st, d_w2_sr, d_w2_os, d_w2_is,
        d_xrot, d_w1t, d_act, d_w2t, d_out0, nullptr,
        T, K_top, D_lat, inter, 0u, 2u,
        rot, rot, rot, rot, clamp_scale, nullptr);
    ink::cuda_fitq::launch_fitq2_nemochonk_moe_bf16(
        d_x, d_ids, d_w, d_descs + 2u,
        d_w1_st, d_w1_sr, d_w1_os, d_w1_is,
        d_w2_st, d_w2_sr, d_w2_os, d_w2_is,
        d_xrot, d_w1t, d_act, d_w2t, d_out1, nullptr,
        T, K_top, D_lat, inter, 2u, 2u,
        rot, rot, rot, rot, clamp_scale, nullptr);
    check_cuda(cudaDeviceSynchronize(), "sync ncmoe tp2");

    std::vector<__nv_bfloat16> h_o0(T * D_lat), h_o1(T * D_lat);
    std::vector<float> h_got(T * D_lat);
    check_cuda(cudaMemcpy(h_o0.data(), d_out0, T * D_lat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "cpy o0");
    check_cuda(cudaMemcpy(h_o1.data(), d_out1, T * D_lat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost), "cpy o1");
    for (size_t i = 0; i < h_got.size(); ++i) h_got[i] = bf16_to_f32(h_o0[i]) + bf16_to_f32(h_o1[i]);
    check_parity("fitq2_nemochonk_moe_tp2_clamped_relu2", h_got, h_ref, 2.5e-2f);

    cudaFree(d_x); cudaFree(d_out0); cudaFree(d_out1); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_descs);
    cudaFree(d_w1_st); cudaFree(d_w2_st); cudaFree(d_w1_sr); cudaFree(d_w2_sr);
    cudaFree(d_w1_is); cudaFree(d_w1_os); cudaFree(d_w2_is); cudaFree(d_w2_os);
    cudaFree(d_xrot); cudaFree(d_w1t); cudaFree(d_act); cudaFree(d_w2t);
}

}

int main() {
    test_fitq2_all_15_trellis_codes_and_plain8();
    test_fitq2_qwen4_moe_mixed_codes();
    test_fitq2_nemochonk_moe_tp2();
    printf("CUDA FITQ 2.0 kernel tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
