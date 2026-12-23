#include "cuda/kernels_exl3.cuh"
#include "cuda/quant_skeleton.cuh"
#include "exl3_math.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                                 \
    do {                                                                                 \
        cudaError_t _e = (call);                                                         \
        if (_e != cudaSuccess) {                                                         \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                \
                    cudaGetErrorString(_e));                                             \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

static void check_close(const char* label, const std::vector<float>& got, const std::vector<float>& ref, float tol) {
    if (got.size() != ref.size()) {
        fprintf(stderr, "FAIL %s: size mismatch %zu vs %zu\n", label, got.size(), ref.size());
        std::exit(1);
    }
    float max_abs = 0.0f;
    size_t max_idx = 0u;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            fprintf(stderr, "FAIL %s: non-finite at %zu\n", label, i);
            std::exit(1);
        }
        float diff = std::fabs(got[i] - ref[i]);
        if (diff > max_abs) {
            max_abs = diff;
            max_idx = i;
        }
    }
    if (max_abs > tol) {
        fprintf(stderr, "FAIL %s: max_abs=%.6f > tol=%.6f at idx=%zu (got=%.6f ref=%.6f)\n",
                label, max_abs, tol, max_idx, got[max_idx], ref[max_idx]);
        std::exit(1);
    }
}

static std::vector<uint32_t> pack_trellis_n_major(
    const std::vector<uint32_t>& k_major,
    uint32_t N,
    uint32_t K,
    uint32_t bits) {
    const uint32_t tiles_n = N >> 4u;
    const uint32_t tiles_k = K >> 4u;
    const uint32_t n_blocks = N >> 7u;
    const size_t tile_words = static_cast<size_t>(bits) * 4u;
    std::vector<uint32_t> out(k_major.size(), 0u);
    for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
        for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
            for (uint32_t w = 0u; w < 8u; ++w) {
                uint32_t tn = nb * 8u + w;
                const uint32_t* src = k_major.data() + (static_cast<size_t>(tk) * tiles_n + tn) * tile_words;
                uint32_t* dst = out.data() + (((static_cast<size_t>(nb) * tiles_k + tk) * 8u + w) * tile_words);
                std::memcpy(dst, src, tile_words * sizeof(uint32_t));
            }
        }
    }
    return out;
}

static void test_hadamard128_scale_pre_parity() {
    std::mt19937 rng(101u);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    const uint32_t ms[] = {1u, 3u, 17u};
    const uint32_t ks[] = {128u, 256u, 3072u};
    for (uint32_t M : ms) {
        for (uint32_t K : ks) {
            std::vector<float> h_x(static_cast<size_t>(M) * K);
            std::vector<uint16_t> h_x_bf16(static_cast<size_t>(M) * K);
            std::vector<float> h_x_bf16_f32(static_cast<size_t>(M) * K);
            std::vector<uint16_t> h_suh(K);
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x[i] = dist(rng);
                __nv_bfloat16 b = __float2bfloat16(h_x[i]);
                std::memcpy(&h_x_bf16[i], &b, sizeof(uint16_t));
                h_x_bf16_f32[i] = __bfloat162float(b);
            }
            for (uint32_t k = 0u; k < K; ++k) {
                h_suh[k] = ink::exl3_f32_to_f16_bits(dist(rng) + 1.0f);
            }

            std::vector<float> ref_f32(h_x.size());
            std::vector<float> ref_bf16(h_x.size());
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t k = 0u; k < K; ++k) {
                    float s = ink::exl3_f16_bits_to_f32(h_suh[k]);
                    ref_f32[static_cast<size_t>(m) * K + k] = h_x[static_cast<size_t>(m) * K + k] * s;
                    ref_bf16[static_cast<size_t>(m) * K + k] = h_x_bf16_f32[static_cast<size_t>(m) * K + k] * s;
                }
                ink::exl3_fwht128_cpu(ref_f32.data() + static_cast<size_t>(m) * K, K);
                ink::exl3_fwht128_cpu(ref_bf16.data() + static_cast<size_t>(m) * K, K);
            }

            float *d_x = nullptr, *d_yf32 = nullptr;
            uint16_t *d_xbf16 = nullptr, *d_suh = nullptr, *d_yf16 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_yf32, h_x.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_xbf16, h_x_bf16.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMalloc(&d_yf16, h_x.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xbf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

            ink::cuda_quant::launch_hadamard128_scale_pre<false, false>(d_x, d_suh, d_yf32, M, K, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> got_f32(h_x.size());
            CHECK_CUDA(cudaMemcpy(got_f32.data(), d_yf32, got_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check_close(("h128_f32_f32_M" + std::to_string(M) + "_K" + std::to_string(K)).c_str(), got_f32, ref_f32, 1e-5f);

            ink::cuda_quant::launch_hadamard128_scale_pre<true, true>(d_xbf16, d_suh, d_yf16, M, K, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<uint16_t> got_f16_raw(h_x.size());
            std::vector<float> got_f16(h_x.size());
            CHECK_CUDA(cudaMemcpy(got_f16_raw.data(), d_yf16, got_f16_raw.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < got_f16.size(); ++i) got_f16[i] = ink::exl3_f16_bits_to_f32(got_f16_raw[i]);
            check_close(("h128_bf16_f16_M" + std::to_string(M) + "_K" + std::to_string(K)).c_str(), got_f16, ref_bf16, 3e-3f);

            CHECK_CUDA(cudaFree(d_x));
            CHECK_CUDA(cudaFree(d_yf32));
            CHECK_CUDA(cudaFree(d_xbf16));
            CHECK_CUDA(cudaFree(d_suh));
            CHECK_CUDA(cudaFree(d_yf16));
        }
    }
    printf("PASS test_hadamard128_scale_pre_parity\n");
}

static void test_exl3_linear_all_bitrates() {
    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    const uint32_t bitrates[] = {3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u};
    const uint32_t shapes[][3] = {
        {1u, 256u, 256u},
        {1u, 256u, 4096u},
        {4u, 256u, 512u},
    };

    for (uint32_t bits : bitrates) {
        for (const auto& sh : shapes) {
            const uint32_t M = sh[0];
            const uint32_t N = sh[1];
            const uint32_t K = sh[2];
            const size_t trellis_words = static_cast<size_t>(K >> 4u) * (N >> 4u) * (bits * 4u);
            std::vector<uint32_t> h_trellis_km(trellis_words);
            for (uint32_t& w : h_trellis_km) w = rng();
            std::vector<uint32_t> h_trellis_nm = pack_trellis_n_major(h_trellis_km, N, K, bits);

            std::vector<float> h_x(static_cast<size_t>(M) * K);
            std::vector<uint16_t> h_x_bf16(static_cast<size_t>(M) * K);
            std::vector<float> h_x_bf16_f32(static_cast<size_t>(M) * K);
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x[i] = dist(rng);
                __nv_bfloat16 b = __float2bfloat16(h_x[i]);
                std::memcpy(&h_x_bf16[i], &b, sizeof(uint16_t));
                h_x_bf16_f32[i] = __bfloat162float(b);
            }
            std::vector<uint16_t> h_suh(K), h_svh(N);
            for (uint16_t& s : h_suh) s = ink::exl3_f32_to_f16_bits(dist(rng) + 1.0f);
            for (uint16_t& s : h_svh) s = ink::exl3_f32_to_f16_bits(dist(rng) + 1.0f);

            std::vector<float> ref_f32(static_cast<size_t>(M) * N, 0.0f);
            std::vector<float> ref_bf16(static_cast<size_t>(M) * N, 0.0f);
            ink::exl3_gemv_cpu(h_x.data(), h_trellis_km.data(), h_suh.data(), h_svh.data(), ref_f32.data(), M, N, K, static_cast<int>(bits));
            ink::exl3_gemv_cpu(h_x_bf16_f32.data(), h_trellis_km.data(), h_suh.data(), h_svh.data(), ref_bf16.data(), M, N, K, static_cast<int>(bits));

            float *d_x = nullptr, *d_xh = nullptr, *d_y = nullptr;
            uint16_t *d_xbf16 = nullptr, *d_suh = nullptr, *d_svh = nullptr;
            uint32_t *d_tkm = nullptr, *d_tnm = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_xh, h_x.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_y, ref_f32.size() * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_xbf16, h_x_bf16.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t)));
            CHECK_CUDA(cudaMalloc(&d_tkm, h_trellis_km.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_tnm, h_trellis_nm.size() * sizeof(uint32_t)));

            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_xbf16, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tkm, h_trellis_km.data(), h_trellis_km.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tnm, h_trellis_nm.data(), h_trellis_nm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            std::vector<float> got(ref_f32.size());
            const float f32_tol = (M > 1u) ? 2.5e-2f : 2e-3f;
            const float bf16_tol = (K >= 4096u) ? 8e-2f : 3e-2f;

            for (bool n_major : {false, true}) {
                const uint8_t* tp = reinterpret_cast<const uint8_t*>(n_major ? d_tnm : d_tkm);
                std::string tag = "b" + std::to_string(bits) + "_M" + std::to_string(M) +
                                  "_K" + std::to_string(K) + (n_major ? "_nm" : "_km");

                ink::cuda_exl3::launch_exl3_gemv(d_x, tp, d_suh, d_svh, d_xh, d_y, M, N, K, bits, nullptr, n_major);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                check_close(("gemv_f32_" + tag).c_str(), got, ref_f32, f32_tol);

                ink::cuda_exl3::launch_exl3_gemv_from_bf16(d_xbf16, tp, d_suh, d_svh, d_xh, d_y, M, N, K, bits, nullptr, n_major);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                check_close(("gemv_bf16_" + tag).c_str(), got, ref_bf16, bf16_tol);
            }

            CHECK_CUDA(cudaFree(d_x));
            CHECK_CUDA(cudaFree(d_xh));
            CHECK_CUDA(cudaFree(d_y));
            CHECK_CUDA(cudaFree(d_xbf16));
            CHECK_CUDA(cudaFree(d_suh));
            CHECK_CUDA(cudaFree(d_svh));
            CHECK_CUDA(cudaFree(d_tkm));
            CHECK_CUDA(cudaFree(d_tnm));
        }
    }
    printf("PASS test_exl3_linear_all_bitrates\n");
}

static void test_exl3_grouped_and_moe() {
    std::mt19937 rng(7777u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const uint32_t bitrates[] = {3u, 4u, 6u, 8u};
    for (uint32_t bits : bitrates) {
        const uint32_t M = 1u, groups = 4u, N = 256u, K = 256u;
        const size_t g_words = static_cast<size_t>(K >> 4u) * (N >> 4u) * (bits * 4u);
        const uint32_t g_stride = static_cast<uint32_t>(g_words * sizeof(uint32_t));
        std::vector<uint32_t> h_t(groups * g_words);
        for (uint32_t& w : h_t) w = rng();
        std::vector<float> h_x(static_cast<size_t>(M) * groups * K);
        for (float& v : h_x) v = dist(rng);
        std::vector<uint16_t> h_suh(groups * K), h_svh(groups * N);
        for (uint16_t& s : h_suh) s = ink::exl3_f32_to_f16_bits(dist(rng) + 1.0f);
        for (uint16_t& s : h_svh) s = ink::exl3_f32_to_f16_bits(dist(rng) + 1.0f);

        std::vector<float> ref(static_cast<size_t>(M) * groups * N, 0.0f);
        for (uint32_t g = 0u; g < groups; ++g) {
            ink::exl3_gemv_cpu(
                h_x.data() + static_cast<size_t>(g) * K,
                h_t.data() + static_cast<size_t>(g) * g_words,
                h_suh.data() + static_cast<size_t>(g) * K,
                h_svh.data() + static_cast<size_t>(g) * N,
                ref.data() + static_cast<size_t>(g) * N,
                1u, N, K, static_cast<int>(bits));
        }

        float *d_x = nullptr, *d_xh = nullptr, *d_y = nullptr;
        uint32_t* d_t = nullptr;
        uint16_t *d_suh = nullptr, *d_svh = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xh, h_x.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, ref.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_t, h_t.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_t, h_t.data(), h_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        ink::cuda_exl3::launch_exl3_grouped_gemv(
            d_x, reinterpret_cast<const uint8_t*>(d_t), d_suh, d_svh, d_xh, d_y,
            M, groups, N, K, bits, g_stride, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> got(ref.size());
        CHECK_CUDA(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check_close(("grouped_b" + std::to_string(bits)).c_str(), got, ref, 2e-3f);

        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_xh));
        CHECK_CUDA(cudaFree(d_y));
        CHECK_CUDA(cudaFree(d_t));
        CHECK_CUDA(cudaFree(d_suh));
        CHECK_CUDA(cudaFree(d_svh));
    }
    printf("PASS test_exl3_grouped_and_moe\n");
}

static void run_microbench() {
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    const uint32_t shapes[][3] = {
        {3072u, 3072u, 6u},
        {6144u, 3072u, 6u},
        {12288u, 3072u, 6u},
        {768u, 3072u, 6u},
        {3072u, 3072u, 8u},
    };
    for (const auto& sh : shapes) {
        const uint32_t N = sh[0];
        const uint32_t K = sh[1];
        const uint32_t bits = sh[2];
        const size_t trellis_bytes = static_cast<size_t>(K >> 4u) * (N >> 4u) * (bits * 16u);
        float *d_x = nullptr, *d_xh = nullptr, *d_y = nullptr;
        uint16_t *d_xbf16 = nullptr, *d_suh = nullptr, *d_svh = nullptr;
        uint8_t* d_t = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xh, K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xbf16, K * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_suh, K * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_svh, N * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_t, trellis_bytes));
        CHECK_CUDA(cudaMemset(d_x, 0x3E, K * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_xbf16, 0x3F, K * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemset(d_suh, 0x3C, K * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemset(d_svh, 0x3C, N * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemset(d_t, 0x55, trellis_bytes));

        for (int i = 0; i < 10; ++i) {
            ink::cuda_exl3::launch_exl3_gemv(d_x, d_t, d_suh, d_svh, d_xh, d_y, 1u, N, K, bits, nullptr, false);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const int iters = 100;
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            ink::cuda_exl3::launch_exl3_gemv(d_x, d_t, d_suh, d_svh, d_xh, d_y, 1u, N, K, bits, nullptr, false);
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_f32 = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_f32, ev0, ev1));
        double us_f32 = (ms_f32 * 1000.0) / iters;
        double gbps_f32 = static_cast<double>(trellis_bytes) / (us_f32 * 1e3);

        for (int i = 0; i < 10; ++i) {
            ink::cuda_exl3::launch_exl3_gemv_from_bf16(d_xbf16, d_t, d_suh, d_svh, d_xh, d_y, 1u, N, K, bits, nullptr, false);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            ink::cuda_exl3::launch_exl3_gemv_from_bf16(d_xbf16, d_t, d_suh, d_svh, d_xh, d_y, 1u, N, K, bits, nullptr, false);
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms_bf16 = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms_bf16, ev0, ev1));
        double us_bf16 = (ms_bf16 * 1000.0) / iters;
        double gbps_bf16 = static_cast<double>(trellis_bytes) / (us_bf16 * 1e3);

        printf("BENCH exl3_b%u_%ux%u_M1: f32=%.1f us (%.1f GB/s), bf16=%.1f us (%.1f GB/s)\n",
               bits, N, K, us_f32, gbps_f32, us_bf16, gbps_bf16);

        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_xh));
        CHECK_CUDA(cudaFree(d_y));
        CHECK_CUDA(cudaFree(d_xbf16));
        CHECK_CUDA(cudaFree(d_suh));
        CHECK_CUDA(cudaFree(d_svh));
        CHECK_CUDA(cudaFree(d_t));
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
}

}

int main(int argc, char** argv) {
    test_hadamard128_scale_pre_parity();
    test_exl3_linear_all_bitrates();
    test_exl3_grouped_and_moe();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_microbench();
        }
    }
    return 0;
}
