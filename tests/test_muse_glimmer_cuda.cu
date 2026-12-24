#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/sampled_dispatch_policy.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include "sampling.hpp"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ink;

static int g_pass = 0;
static int g_fail = 0;

static void check_tol(const char* name, float max_diff, float limit) {
    if (max_diff <= limit) {
        printf("PASS %-40s max_diff=%g (limit=%g)\n", name, max_diff, limit);
        ++g_pass;
    } else {
        printf("FAIL %-40s max_diff=%g (limit=%g)\n", name, max_diff, limit);
        ++g_fail;
    }
}

static uint8_t f32_to_e4m3_host(float v) {
    static constexpr float kVals[128] = {
        0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
        0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
        0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
        0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
        0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
        0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
        0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
        1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
        2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
        4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
        8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
        16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
        32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
        64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
        128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
        256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f
    };
    uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    float av = std::fabs(v);
    uint8_t best = 0;
    float bd = 1e30f;
    for (int i = 0; i < 127; ++i) {
        float d = std::fabs(av - kVals[i]);
        if (d < bd) { bd = d; best = (uint8_t)i; }
    }
    return sign | best;
}

static float e4m3_to_f32_host(uint8_t c) {
    uint32_t mag = c & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    float s = (c & 0x80u) ? -1.0f : 1.0f;
    if (mag < 8u) return s * (float)mag * 0x1p-9f;
    uint32_t bits = ((uint32_t)(c & 0x80u) << 24) | ((mag << 20) + (120u << 23));
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static float e2m1_host(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

__global__ void stream_read_bw_kernel(const uint4* __restrict__ src, float* __restrict__ sink, size_t n_u4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = __ldcs(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[0] = (float)acc;
}

static void measure_bw_ceiling(cudaStream_t stream) {
    const size_t bytes = 1024ull * 1024ull * 1024ull;
    const size_t n_u4 = bytes / sizeof(uint4);
    uint4* d_buf = nullptr;
    float* d_sink = nullptr;
    cudaMalloc(&d_buf, bytes);
    cudaMalloc(&d_sink, sizeof(float));
    cudaMemset(d_buf, 1, bytes);
    stream_read_bw_kernel<<<512, 256, 0, stream>>>(d_buf, d_sink, n_u4);
    cudaStreamSynchronize(stream);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    const int iters = 10;
    for (int i = 0; i < iters; ++i) {
        stream_read_bw_kernel<<<512, 256, 0, stream>>>(d_buf, d_sink, n_u4);
    }
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    double gb_s = ((double)bytes * iters / 1e9) / (ms / 1e3);
    printf("[BW] 1 GiB __ldcs streaming read ceiling: %.2f GB/s (%.2f ms/GiB, 14.85 GB/tok -> %.2f tok/s ceiling)\n",
           gb_s, ms / iters, gb_s / 14.85);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_buf);
    cudaFree(d_sink);
}

static void test_norms(cudaStream_t stream) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int rows = 4, D = 6656;
    std::vector<float> h_sub(rows * D), h_res(rows * D), h_pw(D), h_nw(D);
    for (auto& v : h_sub) v = dist(rng);
    for (auto& v : h_res) v = dist(rng);
    for (auto& v : h_pw) v = dist(rng) * 0.1f;
    for (auto& v : h_nw) v = dist(rng) * 0.1f;

    std::vector<__nv_bfloat16> b_sub(rows * D), b_res(rows * D), b_pw(D), b_nw(D);
    for (int i = 0; i < rows * D; ++i) {
        b_sub[i] = __float2bfloat16(h_sub[i]);
        b_res[i] = __float2bfloat16(h_res[i]);
        h_sub[i] = __bfloat162float(b_sub[i]);
        h_res[i] = __bfloat162float(b_res[i]);
    }
    for (int i = 0; i < D; ++i) {
        b_pw[i] = __float2bfloat16(h_pw[i]);
        b_nw[i] = __float2bfloat16(h_nw[i]);
        h_pw[i] = __bfloat162float(b_pw[i]);
        h_nw[i] = __bfloat162float(b_nw[i]);
    }

    __nv_bfloat16 *d_sub, *d_res, *d_pw, *d_nw, *d_out;
    cudaMalloc(&d_sub, rows * D * 2);
    cudaMalloc(&d_res, rows * D * 2);
    cudaMalloc(&d_pw, D * 2);
    cudaMalloc(&d_nw, D * 2);
    cudaMalloc(&d_out, rows * D * 2);
    cudaMemcpy(d_sub, b_sub.data(), rows * D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_res, b_res.data(), rows * D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pw, b_pw.data(), D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, b_nw.data(), D * 2, cudaMemcpyHostToDevice);

    launch_mg_post_norm_res_pre_norm(d_sub, d_pw, d_res, d_nw, d_out, rows, D, 1e-8f, 1e-5f, true, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got_res(rows * D), got_out(rows * D);
    cudaMemcpy(got_res.data(), d_res, rows * D * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_out.data(), d_out, rows * D * 2, cudaMemcpyDeviceToHost);

    auto host_centered_rmsnorm = [](const float* x, const float* w, float* out, int n, float eps) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
        float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
    };
    float max_diff_res = 0.0f, max_diff_out = 0.0f;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> tmp(D);
        host_centered_rmsnorm(&h_sub[r * D], h_pw.data(), tmp.data(), D, 1e-8f);
        std::vector<float> ref_res(D), ref_out(D);
        for (int i = 0; i < D; ++i) {
            ref_res[i] = __bfloat162float(__float2bfloat16(h_res[r * D + i] + tmp[i]));
            max_diff_res = std::max(max_diff_res, std::fabs(__bfloat162float(got_res[r * D + i]) - ref_res[i]));
        }
        host_centered_rmsnorm(ref_res.data(), h_nw.data(), ref_out.data(), D, 1e-5f);
        for (int i = 0; i < D; ++i) {
            max_diff_out = std::max(max_diff_out, std::fabs(__bfloat162float(got_out[r * D + i]) - ref_out[i]));
        }
    }
    check_tol("mg_post_norm_res_pre_norm_res", max_diff_res, 0.02f);
    check_tol("mg_post_norm_res_pre_norm_out", max_diff_out, 0.02f);

    cudaFree(d_sub); cudaFree(d_res); cudaFree(d_pw); cudaFree(d_nw); cudaFree(d_out);
}

static void test_nvfp4_gemv_and_bench(cudaStream_t stream) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int K = 6656, N = 256, M_max = 4;
    std::vector<__nv_bfloat16> h_x(M_max * K);
    std::vector<float> hf_x(M_max * K);
    for (int i = 0; i < M_max * K; ++i) {
        h_x[i] = __float2bfloat16(xdist(rng));
        hf_x[i] = __bfloat162float(h_x[i]);
    }
    std::vector<uint8_t> h_fp4((size_t)N * (K / 2)), h_sc((size_t)N * (K / 16));
    for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
    for (auto& s : h_sc) s = f32_to_e4m3_host(0.05f + 0.2f * ((float)bdist(rng) / 255.0f));
    const float gscale = 0.02f;

    __nv_bfloat16 *d_x, *d_y, *d_deq;
    uint8_t *d_fp4, *d_sc;
    float* d_logits;
    cudaMalloc(&d_x, M_max * K * 2);
    cudaMalloc(&d_y, M_max * N * 2);
    cudaMalloc(&d_deq, (size_t)N * K * 2);
    cudaMalloc(&d_fp4, h_fp4.size());
    cudaMalloc(&d_sc, h_sc.size());
    cudaMalloc(&d_logits, M_max * N * 4);
    cudaMemcpy(d_x, h_x.data(), M_max * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice);

    std::vector<float> ref(M_max * N, 0.0f);
    for (int m = 0; m < M_max; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < K / 16; ++b) {
                float sc = e4m3_to_f32_host(h_sc[n * (K / 16) + b]);
                float bsum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                    bsum += hf_x[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                    bsum += hf_x[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                }
                acc += bsum * sc;
            }
            ref[m * N + n] = acc * gscale;
        }
    }

    for (int M : {1, 2, 4}) {
        launch_mg_nvfp4_gemv(d_x, d_fp4, d_sc, gscale, d_y, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<__nv_bfloat16> got(M * N);
        cudaMemcpy(got.data(), d_y, M * N * 2, cudaMemcpyDeviceToHost);
        float md = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            md = std::max(md, std::fabs(__bfloat162float(got[i]) - ref[i]));
        }
        char label[64];
        snprintf(label, sizeof(label), "mg_nvfp4_gemv_M%d_K6656", M);
        check_tol(label, md, 0.05f);
    }

    launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, gscale, d_y, 4, N, K, stream);
    cudaStreamSynchronize(stream);
    {
        std::vector<__nv_bfloat16> got(4 * N);
        cudaMemcpy(got.data(), d_y, 4 * N * 2, cudaMemcpyDeviceToHost);
        float md = 0.0f;
        for (int i = 0; i < 4 * N; ++i) {
            md = std::max(md, std::fabs(__bfloat162float(got[i]) - ref[i]));
        }
        check_tol("mg_nvfp4_bf16_tc_gemm_M4_K6656", md, 0.05f);
    }

    launch_mg_nvfp4_lm_head_softcap(d_x, d_fp4, d_sc, gscale, 0.196116f, 20.0f, d_logits, 1, N, K, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> got_l(N);
    cudaMemcpy(got_l.data(), d_logits, N * 4, cudaMemcpyDeviceToHost);
    float mdl = 0.0f;
    for (int i = 0; i < N; ++i) {
        float r = 20.0f * std::tanh(ref[i] * (0.196116f / 20.0f));
        mdl = std::max(mdl, std::fabs(got_l[i] - r));
    }
    check_tol("mg_nvfp4_lm_head_softcap_M1", mdl, 0.01f);

    launch_mg_dequant_nvfp4_to_bf16(d_fp4, d_sc, gscale, d_deq, N, K, stream);
    cudaStreamSynchronize(stream);
    std::vector<__nv_bfloat16> got_deq((size_t)N * K);
    cudaMemcpy(got_deq.data(), d_deq, got_deq.size() * 2, cudaMemcpyDeviceToHost);
    float mdd = 0.0f;
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < K / 16; ++b) {
            float sc = e4m3_to_f32_host(h_sc[n * (K / 16) + b]) * gscale;
            for (int i = 0; i < 8; ++i) {
                uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                mdd = std::max(mdd, std::fabs(__bfloat162float(got_deq[n * K + b * 16 + 2 * i]) - e2m1_host(byte & 0xFu) * sc));
                mdd = std::max(mdd, std::fabs(__bfloat162float(got_deq[n * K + b * 16 + 2 * i + 1]) - e2m1_host((byte >> 4) & 0xFu) * sc));
            }
        }
    }
    check_tol("mg_dequant_nvfp4_to_bf16", mdd, 0.02f);

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_deq); cudaFree(d_fp4); cudaFree(d_sc); cudaFree(d_logits);

    const int BN = 19968, BK = 6656;
    const size_t w_bytes = (size_t)BN * (BK / 2);
    const size_t s_bytes = (size_t)BN * (BK / 16);
    __nv_bfloat16 *bx, *by;
    uint8_t *bfp4, *bsc;
    cudaMalloc(&bx, 1024 * BK * 2);
    cudaMalloc(&by, 1024 * BN * 2);
    cudaMalloc(&bfp4, w_bytes);
    cudaMalloc(&bsc, s_bytes);
    cudaMemset(bx, 0, 1024 * BK * 2);
    cudaMemset(bfp4, 0x21, w_bytes);
    cudaMemset(bsc, 0x38, s_bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int M : {1, 2, 4, 8}) {
        launch_mg_nvfp4_gemv(bx, bfp4, bsc, 1.0f, by, M, BN, BK, stream);
        cudaStreamSynchronize(stream);
        cudaEventRecord(e0, stream);
        const int iters = 20;
        for (int i = 0; i < iters; ++i) {
            launch_mg_nvfp4_gemv(bx, bfp4, bsc, 1.0f, by, M, BN, BK, stream);
        }
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        double gb_s = ((double)(w_bytes + s_bytes) * iters / 1e9) / (ms / 1e3);
        printf("[BENCH] mg_nvfp4_gemv    (N=%d, K=%d, M=%4d): %.3f ms, %.2f GB/s\n", BN, BK, M, ms / iters, gb_s);
    }
    for (int M : {8, 16, 1024}) {
        launch_mg_nvfp4_bf16_tc_gemm(bx, bfp4, bsc, 1.0f, by, M, BN, BK, stream);
        cudaStreamSynchronize(stream);
        cudaEventRecord(e0, stream);
        const int iters = (M >= 1024) ? 5 : 20;
        for (int i = 0; i < iters; ++i) {
            launch_mg_nvfp4_bf16_tc_gemm(bx, bfp4, bsc, 1.0f, by, M, BN, BK, stream);
        }
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        double gb_s = ((double)(w_bytes + s_bytes) * iters / 1e9) / (ms / 1e3);
        double tflops = (2.0 * (double)M * BN * BK * iters / 1e12) / (ms / 1e3);
        printf("[BENCH] mg_nvfp4_tc_gemm (N=%d, K=%d, M=%4d): %.3f ms, %.2f GB/s, %.2f TFLOPS\n", BN, BK, M, ms / iters, gb_s, tflops);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(bx); cudaFree(by); cudaFree(bfp4); cudaFree(bsc);
}

static void test_nvfp4_cublaslt_prefill(cudaStream_t stream) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major < 10) {
        printf("SKIP mg_nvfp4_cublaslt_prefill (sm_%d%d < sm_100)\n", prop.major, prop.minor);
        return;
    }

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int M = 37;
    const int M_pad = ((M + 15) / 16) * 16;
    const int M_s_pad = ((M_pad + 127) / 128) * 128;
    const int N = 256;
    const int K = 6656;
    const int K_s = K / 16;
    const float gscale = 0.02f;

    std::vector<__nv_bfloat16> h_x(M * K);
    std::vector<float> hf_x(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_x[i] = __float2bfloat16(xdist(rng));
        hf_x[i] = __bfloat162float(h_x[i]);
    }
    std::vector<uint8_t> h_fp4((size_t)N * (K / 2)), h_sc((size_t)N * K_s);
    for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
    for (auto& s : h_sc) s = f32_to_e4m3_host(0.05f + 0.2f * ((float)bdist(rng) / 255.0f));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < K_s; ++b) {
                float sc = e4m3_to_f32_host(h_sc[n * K_s + b]);
                float bsum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                    bsum += hf_x[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                    bsum += hf_x[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                }
                acc += bsum * sc;
            }
            ref[m * N + n] = acc * gscale;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr, *d_g = nullptr, *d_u = nullptr;
    uint8_t *d_w_fp4 = nullptr, *d_w_sc = nullptr, *d_w_sc_swiz = nullptr;
    uint8_t *d_x_fp4 = nullptr, *d_x_sc_swiz = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = 32ull * 1024ull * 1024ull;
    cudaMalloc(&d_x, (size_t)M * K * 2);
    cudaMalloc(&d_y, (size_t)M_pad * N * 2);
    cudaMalloc(&d_g, (size_t)M * K * 2);
    cudaMalloc(&d_u, (size_t)M * K * 2);
    cudaMalloc(&d_w_fp4, h_fp4.size());
    cudaMalloc(&d_w_sc, h_sc.size());
    cudaMalloc(&d_w_sc_swiz, h_sc.size());
    cudaMalloc(&d_x_fp4, (size_t)M_pad * (K / 2));
    cudaMalloc(&d_x_sc_swiz, (size_t)M_s_pad * K_s);
    cudaMalloc(&d_ws, ws_bytes);

    cudaMemcpy(d_x, h_x.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice);

    launch_mg_swizzle_nvfp4_scales(d_w_sc, d_w_sc_swiz, N, K_s, stream);
    launch_mg_quant_bf16_to_nvfp4_swiz(d_x, d_x_fp4, d_x_sc_swiz, M, M_pad, M_s_pad, K, stream);

    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtCreate(&lt);
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_sc_swiz, sizeof(d_w_sc_swiz));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_sc_swiz, sizeof(d_x_sc_swiz));
    cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, K, M_pad, K);
    cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, N, M_pad, N);
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layD, layD, pref, 1, &heur, &returned);
    float alpha = gscale, beta = 0.0f;
    cublasLtMatmul(lt, desc, &alpha, d_w_fp4, layA, d_x_fp4, layB, &beta, d_y, layD, d_y, layD,
                   &heur.algo, d_ws, ws_bytes, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got(M * N);
    cudaMemcpy(got.data(), d_y, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (int i = 0; i < M * N; ++i) {
        double d = (double)__bfloat162float(got[i]) - (double)ref[i];
        sum_sq_err += d * d;
        sum_sq_ref += (double)ref[i] * (double)ref[i];
    }
    float rel_rmse = (float)std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
    check_tol("mg_nvfp4_cublaslt_M37_rel_rmse", rel_rmse, 0.12f);

    std::vector<__nv_bfloat16> h_g(M * K), h_u(M * K);
    std::vector<float> hf_act(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_g[i] = __float2bfloat16(xdist(rng));
        h_u[i] = __float2bfloat16(xdist(rng));
        float g = __bfloat162float(h_g[i]);
        float u = __bfloat162float(h_u[i]);
        hf_act[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    cudaMemcpy(d_g, h_g.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, h_u.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    launch_mg_swiglu_quant_nvfp4_swiz(d_g, d_u, d_x_fp4, d_x_sc_swiz, M, M_pad, M_s_pad, K, stream);
    cublasLtMatmul(lt, desc, &alpha, d_w_fp4, layA, d_x_fp4, layB, &beta, d_y, layD, d_y, layD,
                   &heur.algo, d_ws, ws_bytes, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(got.data(), d_y, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    sum_sq_err = 0.0;
    sum_sq_ref = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < K_s; ++b) {
                float sc = e4m3_to_f32_host(h_sc[n * K_s + b]);
                float bsum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                    bsum += hf_act[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                    bsum += hf_act[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                }
                acc += bsum * sc;
            }
            float r = acc * gscale;
            double d = (double)__bfloat162float(got[m * N + n]) - (double)r;
            sum_sq_err += d * d;
            sum_sq_ref += (double)r * (double)r;
        }
    }
    float swiglu_rel_rmse = (float)std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
    check_tol("mg_swiglu_quant_nvfp4_lt_M37_rel_rmse", swiglu_rel_rmse, 0.12f);

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layD);
    cublasLtMatmulDescDestroy(desc);
    cublasLtDestroy(lt);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_g); cudaFree(d_u);
    cudaFree(d_w_fp4); cudaFree(d_w_sc); cudaFree(d_w_sc_swiz);
    cudaFree(d_x_fp4); cudaFree(d_x_sc_swiz); cudaFree(d_ws);
}

static void test_embed_raw_vs_norm(cudaStream_t stream) {
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int V = 16, D = 256, T = 2;
    std::vector<uint8_t> h_fp4((size_t)V * (D / 2)), h_sc((size_t)V * (D / 16));
    for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
    for (auto& s : h_sc) s = f32_to_e4m3_host(0.1f + 0.3f * ((float)bdist(rng) / 255.0f));
    const float gscale = 0.05f;
    const int32_t h_toks[2] = {3, 11};

    int32_t* d_toks = nullptr;
    uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
    __nv_bfloat16 *d_raw = nullptr, *d_norm = nullptr;
    cudaMalloc(&d_toks, T * sizeof(int32_t));
    cudaMalloc(&d_fp4, h_fp4.size());
    cudaMalloc(&d_sc, h_sc.size());
    cudaMalloc(&d_raw, T * D * sizeof(__nv_bfloat16));
    cudaMalloc(&d_norm, T * D * sizeof(__nv_bfloat16));
    cudaMemcpy(d_toks, h_toks, T * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice);

    launch_mg_embed_norm_nvfp4(d_toks, d_fp4, d_sc, gscale, d_raw, T, D, V, -1.0f, stream);
    launch_mg_embed_norm_nvfp4(d_toks, d_fp4, d_sc, gscale, d_norm, T, D, V, 1e-5f, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got_raw(T * D), got_norm(T * D);
    cudaMemcpy(got_raw.data(), d_raw, T * D * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_norm.data(), d_norm, T * D * 2, cudaMemcpyDeviceToHost);

    float max_raw = 0.0f, max_norm = 0.0f;
    for (int t = 0; t < T; ++t) {
        int tok = h_toks[t];
        std::vector<float> ref(D);
        double ss = 0.0;
        for (int b = 0; b < D / 16; ++b) {
            float sc = e4m3_to_f32_host(h_sc[tok * (D / 16) + b]) * gscale;
            for (int i = 0; i < 8; ++i) {
                uint8_t byte = h_fp4[tok * (D / 2) + b * 8 + i];
                ref[b * 16 + 2 * i] = e2m1_host(byte & 0xFu) * sc;
                ref[b * 16 + 2 * i + 1] = e2m1_host((byte >> 4) & 0xFu) * sc;
            }
        }
        for (int i = 0; i < D; ++i) {
            max_raw = std::max(max_raw, std::fabs(__bfloat162float(got_raw[t * D + i]) - ref[i]));
            ss += (double)ref[i] * (double)ref[i];
        }
        float inv_rms = 1.0f / std::sqrt((float)(ss / (double)D) + 1e-5f);
        for (int i = 0; i < D; ++i) {
            max_norm = std::max(max_norm, std::fabs(__bfloat162float(got_norm[t * D + i]) - ref[i] * inv_rms));
        }
    }
    check_tol("mg_embed_raw_eps_neg", max_raw, 0.01f);
    check_tol("mg_embed_norm_eps_1e5", max_norm, 0.02f);
    cudaFree(d_toks); cudaFree(d_fp4); cudaFree(d_sc); cudaFree(d_raw); cudaFree(d_norm);
}

static void test_nvfp4_fused_and_tc(cudaStream_t stream) {
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int K = 6656, N = 256, M_max = 48;
    std::vector<__nv_bfloat16> h_x(M_max * K);
    std::vector<float> hf_x(M_max * K);
    for (int i = 0; i < M_max * K; ++i) {
        h_x[i] = __float2bfloat16(xdist(rng));
        hf_x[i] = __bfloat162float(h_x[i]);
    }
    auto make_w = [&](std::vector<uint8_t>& fp4, std::vector<uint8_t>& sc) {
        fp4.resize((size_t)N * (K / 2));
        sc.resize((size_t)N * (K / 16));
        for (auto& b : fp4) b = (uint8_t)bdist(rng);
        for (auto& s : sc) s = f32_to_e4m3_host(0.05f + 0.2f * ((float)bdist(rng) / 255.0f));
    };
    std::vector<uint8_t> wg_fp4, wg_sc, wu_fp4, wu_sc;
    make_w(wg_fp4, wg_sc);
    make_w(wu_fp4, wu_sc);
    const float gsg = 0.02f, gsu = 0.015f;

    auto ref_mat = [&](const std::vector<uint8_t>& fp4, const std::vector<uint8_t>& sc, float gs) {
        std::vector<float> out(M_max * N, 0.0f);
        for (int m = 0; m < M_max; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int b = 0; b < K / 16; ++b) {
                    float s = e4m3_to_f32_host(sc[n * (K / 16) + b]);
                    float bsum = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        uint8_t byte = fp4[n * (K / 2) + b * 8 + i];
                        bsum += hf_x[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                        bsum += hf_x[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                    }
                    acc += bsum * s;
                }
                out[m * N + n] = acc * gs;
            }
        }
        return out;
    };
    auto ref_g = ref_mat(wg_fp4, wg_sc, gsg);
    auto ref_u = ref_mat(wu_fp4, wu_sc, gsu);

    __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
    uint8_t *dg_fp4 = nullptr, *dg_sc = nullptr, *du_fp4 = nullptr, *du_sc = nullptr;
    float* d_logits = nullptr;
    cudaMalloc(&d_x, M_max * K * 2);
    cudaMalloc(&d_out, M_max * N * 2);
    cudaMalloc(&dg_fp4, wg_fp4.size());
    cudaMalloc(&dg_sc, wg_sc.size());
    cudaMalloc(&du_fp4, wu_fp4.size());
    cudaMalloc(&du_sc, wu_sc.size());
    cudaMalloc(&d_logits, M_max * N * 4);
    cudaMemcpy(d_x, h_x.data(), M_max * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dg_fp4, wg_fp4.data(), wg_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dg_sc, wg_sc.data(), wg_sc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(du_fp4, wu_fp4.data(), wu_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(du_sc, wu_sc.data(), wu_sc.size(), cudaMemcpyHostToDevice);

    for (int M : {1, 4, 8, 16}) {
        launch_mg_nvfp4_gate_up_swiglu(d_x, dg_fp4, dg_sc, gsg, du_fp4, du_sc, gsu, d_out, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<__nv_bfloat16> got(M * N);
        cudaMemcpy(got.data(), d_out, M * N * 2, cudaMemcpyDeviceToHost);
        float md = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            float g = ref_g[i];
            float r = (g / (1.0f + std::exp(-g))) * ref_u[i];
            md = std::max(md, std::fabs(__bfloat162float(got[i]) - r));
        }
        char label[64];
        snprintf(label, sizeof(label), "mg_nvfp4_gate_up_swiglu_M%d", M);
        check_tol(label, md, 0.08f);
    }

    for (int M : {2, 8, 16}) {
        launch_mg_nvfp4_bf16_tc_gemm(d_x, dg_fp4, dg_sc, gsg, d_out, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<__nv_bfloat16> got(M * N);
        cudaMemcpy(got.data(), d_out, M * N * 2, cudaMemcpyDeviceToHost);
        float md = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            md = std::max(md, std::fabs(__bfloat162float(got[i]) - ref_g[i]));
        }
        char label[64];
        snprintf(label, sizeof(label), "mg_nvfp4_tc_gemm_M%d", M);
        check_tol(label, md, 0.08f);
    }

    for (int M : {2, 8, 16, 32, 48}) {
        launch_mg_nvfp4_lm_head_softcap(d_x, dg_fp4, dg_sc, gsg, 0.196116f, 20.0f, d_logits, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> got_l(M * N);
        cudaMemcpy(got_l.data(), d_logits, M * N * 4, cudaMemcpyDeviceToHost);
        float mdl = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            float r = 20.0f * std::tanh(ref_g[i] * (0.196116f / 20.0f));
            mdl = std::max(mdl, std::fabs(got_l[i] - r));
        }
        char label[64];
        snprintf(label, sizeof(label), "mg_nvfp4_lm_head_softcap_M%d", M);
        check_tol(label, mdl, 0.02f);
    }

    cudaFree(d_x); cudaFree(d_out); cudaFree(dg_fp4); cudaFree(dg_sc);
    cudaFree(du_fp4); cudaFree(du_sc); cudaFree(d_logits);
}

static void test_gpu_batched_sampling(cudaStream_t stream) {
    const int B = 7;
    const int V = 4096;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    std::vector<float> h_logits((size_t)B * (size_t)V, 0.0f);
    for (int b = 0; b < 4; ++b) {
        for (int i = 0; i < V; ++i) {
            h_logits[(size_t)b * V + i] = nd(rng);
        }
        // Plant distinct peaks so top_p/top_k candidate sets are sharp and well-tested
        h_logits[(size_t)b * V + 17] = 10.0f;
        h_logits[(size_t)b * V + 513] = 9.4f;
        h_logits[(size_t)b * V + 2049] = 8.9f;
        h_logits[(size_t)b * V + 3333] = 8.2f;
    }
    // Row 4: completely flat distribution (> 1024 surviving candidates) -> must emit -1 sentinel
    for (int i = 0; i < V; ++i) h_logits[(size_t)4 * V + i] = 0.0f;

    std::vector<int32_t> h_dry_toks = {17, 513};
    std::vector<float> h_dry_vals = {4.0f, 1.5f};

    std::vector<MgSampleRowParams> h_params(B);
    // Row 0: greedy
    h_params[0] = {0.0f, 1.0f, 0.0f, 0, -1, 0.0f, 0.0, 0, 0};
    // Row 1: Fast Path A (temp=1.0, top_p=1.0, top_k=0)
    h_params[1] = {1.0f, 1.0f, 0.0f, 0, -1, 0.0f, 0.37, 0, 0};
    // Row 2: Fast Path B (temp=1.0, top_p=0.95, top_k=64, min_p=0.05)
    h_params[2] = {1.0f, 0.95f, 0.05f, 64, -1, 0.0f, 0.61, 0, 0};
    // Row 3: Fast Path B + bias + DRY penalties
    h_params[3] = {0.8f, 0.90f, 0.0f, 0, 2049, 2.5f, 0.23, 0, 2};
    std::fill(h_logits.begin() + 5 * V, h_logits.end(), -40.0f);
    h_logits[5 * V] = h_logits[6 * V] = 0.0f;
    h_logits[5 * V + 1] = 1.0f;
    h_logits[6 * V + 1] = 1e-8f;
    h_params[5] = {1.0f, 1.0f, 0.1f, 64, -1, 0.0f, 0.2, 0, 0};
    h_params[6] = {1.0f, 1.0f, 0.0f, 1, -1, 0.0f, 0.2, 0, 0};
    // Row 4: Flat distribution sentinel check
    h_params[4] = {1.0f, 0.95f, 0.0f, 0, -1, 0.0f, 0.50, 0, 0};

    float* d_logits = nullptr;
    MgSampleRowParams* d_params = nullptr;
    int32_t* d_dry_toks = nullptr;
    float* d_dry_vals = nullptr;
    int32_t* d_out_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_params, h_params.size() * sizeof(MgSampleRowParams));
    cudaMalloc(&d_dry_toks, h_dry_toks.size() * sizeof(int32_t));
    cudaMalloc(&d_dry_vals, h_dry_vals.size() * sizeof(float));
    cudaMalloc(&d_out_ids, (size_t)B * sizeof(int32_t));

    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_params, h_params.data(), h_params.size() * sizeof(MgSampleRowParams), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dry_toks, h_dry_toks.data(), h_dry_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dry_vals, h_dry_vals.data(), h_dry_vals.size() * sizeof(float), cudaMemcpyHostToDevice);

    launch_mg_sample_f32_batch(d_logits, B, V, d_params, d_dry_toks, d_dry_vals, d_out_ids, stream);
    cudaStreamSynchronize(stream);

    std::vector<int32_t> got(B, -999);
    cudaMemcpy(got.data(), d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost);

    for (int b = 0; b < 4; ++b) {
        const auto& rp = h_params[b];
        std::vector<std::pair<int32_t, float>> dp_vec;
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (rp.dry_count > 0) {
            for (int j = 0; j < rp.dry_count; ++j) {
                dp_vec.emplace_back(h_dry_toks[rp.dry_offset + j], h_dry_vals[rp.dry_offset + j]);
            }
            dp = &dp_vec;
        }
        int32_t expected = 0;
        if (rp.temp <= 0.0f) {
            expected = argmax_token(h_logits.data() + (size_t)b * V, V);
        } else {
            auto dist = build_filtered_distribution(
                h_logits.data() + (size_t)b * V, V, rp.temp, rp.top_p,
                0.0f, rp.bias_tok, rp.bias_val, rp.top_k, rp.min_p, dp);
            expected = dist.empty() ? 0 : dist.back().second;
            double acc = 0.0;
            for (const auto& kv : dist) {
                acc += kv.first;
                if (rp.uniform_u < acc) {
                    expected = kv.second;
                    break;
                }
            }
        }
        char label[64];
        snprintf(label, sizeof(label), "mg_gpu_sample_row%d_tok_%d_vs_%d", b, got[b], expected);
        check_tol(label, (got[b] == expected) ? 0.0f : 1.0f, 0.0f);
    }
    check_tol("mg_gpu_sample_preserve_cpu_order", got[5] == -1 ? 0.0f : 1.0f, 0.0f);
    check_tol("mg_gpu_sample_near_tie", got[6] == 1 ? 0.0f : 1.0f, 0.0f);
    check_tol("mg_gpu_sample_flat_sentinel", (got[4] == -1) ? 0.0f : 1.0f, 0.0f);

    cudaFree(d_logits); cudaFree(d_params); cudaFree(d_dry_toks); cudaFree(d_dry_vals); cudaFree(d_out_ids);
}

static void test_cublaslt_nvfp4_graph_cold_start(cudaStream_t stream) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major < 10) {
        printf("SKIP mg_nvfp4_lt_graph_cold_start (sm_%d%d < sm_100)\n", prop.major, prop.minor);
        return;
    }

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int N = 256, K = 512, K_s = K / 16;
    const float gscale = 0.02f;

    std::vector<uint8_t> h_fp4((size_t)N * (K / 2));
    std::vector<uint8_t> h_sc((size_t)N * K_s);
    for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
    for (auto& s : h_sc) s = f32_to_e4m3_host(0.05f + 0.2f * ((float)bdist(rng) / 255.0f));

    const int N_s_pad = ((N + 127) / 128) * 128;
    const int K_s_pad = ((K_s + 3) / 4) * 4;
    uint8_t *d_w_fp4 = nullptr, *d_w_sc = nullptr, *d_w_sc_swiz = nullptr;
    cudaMalloc(&d_w_fp4, h_fp4.size());
    cudaMalloc(&d_w_sc, h_sc.size());
    cudaMalloc(&d_w_sc_swiz, (size_t)N_s_pad * (size_t)K_s_pad);
    cudaMemcpy(d_w_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice);
    launch_mg_swizzle_nvfp4_scales(d_w_sc, d_w_sc_swiz, N, K_s, stream);
    cudaStreamSynchronize(stream);

    for (int B : {8, 16}) {
        const int M_pad = ((B + 15) / 16) * 16;
        const int M_s_pad = ((M_pad + 127) / 128) * 128;
        std::vector<__nv_bfloat16> h_x((size_t)B * K);
        std::vector<float> hf_x((size_t)B * K);
        for (int i = 0; i < B * K; ++i) {
            h_x[i] = __float2bfloat16(xdist(rng));
            hf_x[i] = __bfloat162float(h_x[i]);
        }

        __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
        uint8_t *d_x_fp4 = nullptr, *d_x_sc_swiz = nullptr;
        void* d_ws = nullptr;
        size_t ws_bytes = 32ull * 1024ull * 1024ull;
        cudaMalloc(&d_x, (size_t)M_pad * K * 2);
        cudaMalloc(&d_y, (size_t)M_pad * N * 2);
        cudaMalloc(&d_x_fp4, (size_t)M_pad * (K / 2));
        cudaMalloc(&d_x_sc_swiz, (size_t)M_s_pad * K_s_pad);
        cudaMalloc(&d_ws, ws_bytes);
        cudaMemcpy(d_x, h_x.data(), (size_t)B * K * 2, cudaMemcpyHostToDevice);

        // Fresh cuBLASLt handle & descriptor (cold start, no prior prefill call).
        cublasLtHandle_t lt = nullptr;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtCreate(&lt);
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        // Bind valid A/B scale pointers BEFORE heuristic prewarm.
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_sc_swiz, sizeof(d_w_sc_swiz));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_sc_swiz, sizeof(d_x_sc_swiz));

        cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, K, N, K);
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, K, M_pad, K);
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, N, M_pad, N);
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            lt, desc, layA, layB, layD, layD, pref, 1, &heur, &returned);
        char hlabel[64];
        snprintf(hlabel, sizeof(hlabel), "mg_nvfp4_lt_cold_heur_B%d", B);
        check_tol(hlabel, (st == CUBLAS_STATUS_SUCCESS && returned > 0) ? 0.0f : 1.0f, 0.0f);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        float alpha = gscale, beta = 0.0f;
        cudaError_t c0 = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        launch_mg_quant_bf16_to_nvfp4_swiz(d_x, d_x_fp4, d_x_sc_swiz, B, M_pad, M_s_pad, K, stream);
        cublasStatus_t st_mm = cublasLtMatmul(
            lt, desc, &alpha, d_w_fp4, layA, d_x_fp4, layB, &beta, d_y, layD, d_y, layD,
            &heur.algo, d_ws, ws_bytes, stream);
        cudaError_t c1 = cudaStreamEndCapture(stream, &graph);
        cudaError_t c2 = (c1 == cudaSuccess && graph) ? cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) : c1;
        if (graph) cudaGraphDestroy(graph);
        cudaError_t c3 = (c2 == cudaSuccess && graph_exec) ? cudaGraphLaunch(graph_exec, stream) : c2;
        cudaError_t c4 = cudaStreamSynchronize(stream);

        char glabel[64];
        snprintf(glabel, sizeof(glabel), "mg_nvfp4_lt_graph_replay_B%d", B);
        bool graph_ok = (c0 == cudaSuccess && st_mm == CUBLAS_STATUS_SUCCESS &&
                         c1 == cudaSuccess && c2 == cudaSuccess && c3 == cudaSuccess && c4 == cudaSuccess);
        check_tol(glabel, graph_ok ? 0.0f : 1.0f, 0.0f);

        std::vector<__nv_bfloat16> got((size_t)B * N);
        cudaMemcpy(got.data(), d_y, (size_t)B * N * 2, cudaMemcpyDeviceToHost);
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (int m = 0; m < B; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int b = 0; b < K_s; ++b) {
                    float sc = e4m3_to_f32_host(h_sc[n * K_s + b]);
                    float bsum = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                        bsum += hf_x[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                        bsum += hf_x[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                    }
                    acc += bsum * sc;
                }
                float r = acc * gscale;
                double d = (double)__bfloat162float(got[m * N + n]) - (double)r;
                sum_sq_err += d * d;
                sum_sq_ref += (double)r * (double)r;
            }
        }
        float rel_rmse = (float)std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
        char rlabel[64];
        snprintf(rlabel, sizeof(rlabel), "mg_nvfp4_lt_graph_B%d_rel_rmse", B);
        check_tol(rlabel, rel_rmse, 0.12f);

        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layD);
        cublasLtMatmulDescDestroy(desc);
        cublasLtDestroy(lt);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_x_fp4); cudaFree(d_x_sc_swiz); cudaFree(d_ws);
    }
    cudaFree(d_w_fp4); cudaFree(d_w_sc); cudaFree(d_w_sc_swiz);
}

static void test_b1_sampled_transition_b2_b1_b2(cudaStream_t stream) {
    // Verify B=2 (GPU sampler) -> B=1 (CPU T=1 bypass) -> B=2 (GPU sampler) with shared RNG and armed DRY.
    constexpr int V = 256;
    std::mt19937 gen_logits(2029);
    std::uniform_real_distribution<float> ldist(-2.0f, 2.0f);

    std::mt19937 rng0_mix(7771), rng1_mix(8882);
    std::mt19937 rng0_ref(7771), rng1_ref(8882);

    auto make_dry = []() {
        DryRepetitionTracker d;
        d.multiplier = 0.8f;
        d.base = 1.75f;
        d.allowed_length = 2;
        d.penalty_last_n = 64;
        for (int32_t tok : {12, 24, 36, 12, 24}) d.on_token(tok);
        return d;
    };
    DryRepetitionTracker dry0_mix = make_dry(), dry1_mix = make_dry();
    DryRepetitionTracker dry0_ref = make_dry(), dry1_ref = make_dry();

    float* d_logits = nullptr;
    MgSampleRowParams* d_params = nullptr;
    int32_t* d_dry_toks = nullptr;
    float* d_dry_vals = nullptr;
    int32_t* d_out_ids = nullptr;
    cudaMalloc(&d_logits, (size_t)2 * V * sizeof(float));
    cudaMalloc(&d_params, (size_t)2 * sizeof(MgSampleRowParams));
    cudaMalloc(&d_dry_toks, 128 * sizeof(int32_t));
    cudaMalloc(&d_dry_vals, 128 * sizeof(float));
    cudaMalloc(&d_out_ids, 2 * sizeof(int32_t));

    int mismatches = 0;
    int rng_mismatches = 0;
    const int seq[] = {2, 1, 2};
    for (int step = 0; step < 3; ++step) {
        const int B = seq[step];
        const bool use_gpu = mg_should_use_gpu_batch_sampler(B, 1, false, 16, 1.0f);
        std::vector<float> h_logits((size_t)B * V);
        for (auto& v : h_logits) v = ldist(gen_logits);
        for (int b = 0; b < B; ++b) {
            h_logits[(size_t)b * V + 36] = 6.2f;
            h_logits[(size_t)b * V + 37] = 5.8f;
        }

        std::vector<int32_t> out_mix(B, -1), out_ref(B, -1);
        if (use_gpu) {
            std::vector<MgSampleRowParams> h_params(B);
            std::vector<int32_t> h_dt;
            std::vector<float> h_dv;
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            for (int b = 0; b < B; ++b) {
                std::mt19937& rm = (b == 0) ? rng0_mix : rng1_mix;
                DryRepetitionTracker& dm = (b == 0) ? dry0_mix : dry1_mix;
                MgSampleRowParams rp{};
                rp.temp = 1.0f;
                rp.top_p = 0.95f;
                rp.min_p = 0.0f;
                rp.top_k = 64;
                rp.bias_tok = -1;
                rp.bias_val = 0.0f;
                rp.uniform_u = udist(rm);
                rp.dry_offset = (int32_t)h_dt.size();
                std::vector<std::pair<int32_t, float>> pens;
                dm.compute_penalties(nullptr, 0, pens);
                for (const auto& kv : pens) {
                    h_dt.push_back(kv.first);
                    h_dv.push_back(kv.second);
                }
                rp.dry_count = (int32_t)pens.size();
                h_params[b] = rp;
            }
            cudaMemcpyAsync(d_logits, h_logits.data(), (size_t)B * V * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_params, h_params.data(), (size_t)B * sizeof(MgSampleRowParams), cudaMemcpyHostToDevice, stream);
            if (!h_dt.empty()) {
                cudaMemcpyAsync(d_dry_toks, h_dt.data(), h_dt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_dry_vals, h_dv.data(), h_dv.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            }
            launch_mg_sample_f32_batch(d_logits, B, V, d_params, d_dry_toks, d_dry_vals, d_out_ids, stream);
            cudaMemcpyAsync(out_mix.data(), d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
        } else {
            std::vector<std::pair<int32_t, float>> pens;
            dry0_mix.compute_penalties(nullptr, 0, pens);
            out_mix[0] = sample_token(
                h_logits.data(), V, 1.0f, 0.95f, rng0_mix, 0.0f, -1, 0.0f, 64, 0.0f,
                pens.empty() ? nullptr : &pens);
        }

        for (int b = 0; b < B; ++b) {
            std::mt19937& rr = (b == 0) ? rng0_ref : rng1_ref;
            DryRepetitionTracker& dr = (b == 0) ? dry0_ref : dry1_ref;
            DryRepetitionTracker& dm = (b == 0) ? dry0_mix : dry1_mix;
            std::mt19937& rm = (b == 0) ? rng0_mix : rng1_mix;
            std::vector<std::pair<int32_t, float>> pens;
            dr.compute_penalties(nullptr, 0, pens);
            out_ref[b] = sample_token(
                h_logits.data() + (size_t)b * V, V, 1.0f, 0.95f, rr, 0.0f, -1, 0.0f, 64, 0.0f,
                pens.empty() ? nullptr : &pens);
            if (out_mix[b] != out_ref[b]) ++mismatches;
            if (!(rm == rr)) ++rng_mismatches;
            dm.on_token(out_mix[b]);
            dr.on_token(out_ref[b]);
        }
    }
    check_tol("mg_b1_sampled_transition_b2_b1_b2_tok", (float)mismatches, 0.0f);
    check_tol("mg_b1_sampled_transition_b2_b1_b2_rng", (float)rng_mismatches, 0.0f);

    cudaFree(d_logits);
    cudaFree(d_params);
    cudaFree(d_dry_toks);
    cudaFree(d_dry_vals);
    cudaFree(d_out_ids);
}

static void test_b1_sampled_protocol_v202048_overflow_transition(cudaStream_t stream) {
    // NOTE: Protocol-level CUDA test (NOT MuseGlimmerModel::forward_batch_decode_sampled wiring,
    // which is validated E2E on the RTX server). Exercises mg_should_use_gpu_batch_sampler +
    // launch_mg_sample_f32_batch at real V=202048 across B=2 -> B=1 -> B=2 with:
    //   - Row 0 (slot 0): GPU-resolved (out_gpu[0] >= 0 confirmed)
    //   - Row 1 (slot 1): confirmed kMaxCand overflow (out_gpu[1] == -1), testing exact reuse of
    //                     uniform_u in the CPU fallback vs pure CPU sample_token reference
    //   - Armed non-empty DRY penalties and identical std::mt19937 RNG progression across all steps.
    constexpr int V = 202048;
    std::mt19937 gen_logits(2030);
    std::uniform_real_distribution<float> low_bg(-20.0f, -16.0f);
    std::uniform_real_distribution<float> flat_bg(-2.0f, 2.0f);

    std::mt19937 rng0_mix(5151), rng1_mix(6262);
    std::mt19937 rng0_ref(5151), rng1_ref(6262);

    auto make_dry = []() {
        DryRepetitionTracker d;
        d.multiplier = 0.8f;
        d.base = 1.75f;
        d.allowed_length = 2;
        d.penalty_last_n = 64;
        for (int32_t tok : {12, 24, 36, 12, 24}) d.on_token(tok);
        return d;
    };
    DryRepetitionTracker dry0_mix = make_dry(), dry1_mix = make_dry();
    DryRepetitionTracker dry0_ref = make_dry(), dry1_ref = make_dry();

    float* d_logits = nullptr;
    MgSampleRowParams* d_params = nullptr;
    int32_t* d_dry_toks = nullptr;
    float* d_dry_vals = nullptr;
    int32_t* d_out_ids = nullptr;
    cudaMalloc(&d_logits, (size_t)2 * (size_t)V * sizeof(float));
    cudaMalloc(&d_params, (size_t)2 * sizeof(MgSampleRowParams));
    cudaMalloc(&d_dry_toks, 128 * sizeof(int32_t));
    cudaMalloc(&d_dry_vals, 128 * sizeof(float));
    cudaMalloc(&d_out_ids, 2 * sizeof(int32_t));

    int gpu_row_resolved = 0;
    int overflow_row_hit = 0;
    int dry_nonempty_rows = 0;
    int total_rows = 0;
    int tok_mismatches = 0;
    int rng_mismatches = 0;
    const int seq[] = {2, 1, 2};

    for (int step = 0; step < 3; ++step) {
        const int B = seq[step];
        const bool use_gpu = mg_should_use_gpu_batch_sampler(B, 1, false, 16, 1.0f);

        std::vector<float> h_logits((size_t)B * (size_t)V);
        // Row 0: sparse peaks over low background -> guaranteed <= 16 surviving candidates (GPU-resolved).
        for (int i = 0; i < V; ++i) h_logits[i] = low_bg(gen_logits);
        for (int k = 0; k < 16; ++k) h_logits[30 + k] = 4.5f + 0.1f * (float)k;
        h_logits[36] = 6.2f;  // DRY-penalized token
        h_logits[37] = 5.8f;

        if (B == 2) {
            // Row 1: flat background within 11.51 of max_l with min_p=0 -> guaranteed kMaxCand=1024 overflow (-1).
            float* row1 = h_logits.data() + (size_t)V;
            for (int i = 0; i < V; ++i) row1[i] = flat_bg(gen_logits);
            row1[36] = 6.2f;  // DRY-penalized token
            row1[37] = 5.8f;
        }

        std::vector<int32_t> out_mix(B, -1);
        if (use_gpu) {
            std::vector<MgSampleRowParams> h_params(B);
            std::vector<std::vector<std::pair<int32_t, float>>> step_pens(B);
            std::vector<int32_t> h_dt;
            std::vector<float> h_dv;
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            for (int b = 0; b < B; ++b) {
                std::mt19937& rm = (b == 0) ? rng0_mix : rng1_mix;
                DryRepetitionTracker& dm = (b == 0) ? dry0_mix : dry1_mix;
                MgSampleRowParams rp{};
                rp.temp = 1.0f;
                rp.top_p = 0.95f;
                rp.min_p = (b == 0) ? 0.05f : 0.0f;
                rp.top_k = 64;
                rp.bias_tok = -1;
                rp.bias_val = 0.0f;
                rp.uniform_u = udist(rm);
                rp.dry_offset = (int32_t)h_dt.size();
                dm.compute_penalties(nullptr, 0, step_pens[b]);
                if (!step_pens[b].empty()) ++dry_nonempty_rows;
                for (const auto& kv : step_pens[b]) {
                    h_dt.push_back(kv.first);
                    h_dv.push_back(kv.second);
                }
                rp.dry_count = (int32_t)step_pens[b].size();
                h_params[b] = rp;
            }
            cudaMemcpyAsync(d_logits, h_logits.data(), (size_t)B * (size_t)V * sizeof(float), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_params, h_params.data(), (size_t)B * sizeof(MgSampleRowParams), cudaMemcpyHostToDevice, stream);
            if (!h_dt.empty()) {
                cudaMemcpyAsync(d_dry_toks, h_dt.data(), h_dt.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_dry_vals, h_dv.data(), h_dv.size() * sizeof(float), cudaMemcpyHostToDevice, stream);
            }
            launch_mg_sample_f32_batch(d_logits, B, V, d_params, d_dry_toks, d_dry_vals, d_out_ids, stream);
            cudaMemcpyAsync(out_mix.data(), d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            if (out_mix[0] >= 0) ++gpu_row_resolved;
            if (B == 2 && out_mix[1] < 0) ++overflow_row_hit;

            // Exact fallback protocol of forward_batch_decode_sampled: reuse rp.uniform_u (no extra RNG draw).
            for (int b = 0; b < B; ++b) {
                if (out_mix[b] >= 0) continue;
                const MgSampleRowParams& rp = h_params[b];
                const auto* dp = step_pens[b].empty() ? nullptr : &step_pens[b];
                auto dist = build_filtered_distribution(
                    h_logits.data() + (size_t)b * (size_t)V, V, rp.temp, rp.top_p,
                    0.0f, rp.bias_tok, rp.bias_val, rp.top_k, rp.min_p, dp);
                int32_t tok = dist.empty() ? 0 : dist.back().second;
                double acc = 0.0;
                for (const auto& kv : dist) {
                    acc += kv.first;
                    if (rp.uniform_u < acc) {
                        tok = kv.second;
                        break;
                    }
                }
                out_mix[b] = tok;
            }
        } else {
            // B==1 CPU bypass route (sample_token directly).
            std::vector<std::pair<int32_t, float>> pens;
            dry0_mix.compute_penalties(nullptr, 0, pens);
            if (!pens.empty()) ++dry_nonempty_rows;
            out_mix[0] = sample_token(
                h_logits.data(), V, 1.0f, 0.95f, rng0_mix, 0.0f, -1, 0.0f, 64, 0.05f,
                pens.empty() ? nullptr : &pens);
        }

        for (int b = 0; b < B; ++b) {
            ++total_rows;
            std::mt19937& rr = (b == 0) ? rng0_ref : rng1_ref;
            std::mt19937& rm = (b == 0) ? rng0_mix : rng1_mix;
            DryRepetitionTracker& dr = (b == 0) ? dry0_ref : dry1_ref;
            DryRepetitionTracker& dm = (b == 0) ? dry0_mix : dry1_mix;
            std::vector<std::pair<int32_t, float>> pens;
            dr.compute_penalties(nullptr, 0, pens);
            const float row_min_p = (b == 0) ? 0.05f : 0.0f;
            const int32_t tok_ref = sample_token(
                h_logits.data() + (size_t)b * (size_t)V, V, 1.0f, 0.95f, rr,
                0.0f, -1, 0.0f, 64, row_min_p, pens.empty() ? nullptr : &pens);
            if (out_mix[b] != tok_ref) ++tok_mismatches;
            if (!(rm == rr)) ++rng_mismatches;
            dm.on_token(out_mix[b]);
            dr.on_token(tok_ref);
            // Keep DRY actively armed on subsequent steps across the B=2->1->2 transition.
            for (int32_t rep_tok : {12, 24}) {
                dm.on_token(rep_tok);
                dr.on_token(rep_tok);
            }
        }
    }

    check_tol("mg_b1_proto_v202048_dry_nonempty", (float)(total_rows - dry_nonempty_rows), 0.0f);
    check_tol("mg_b1_proto_v202048_gpu_row_resolved", (float)(2 - gpu_row_resolved), 0.0f);
    check_tol("mg_b1_proto_v202048_overflow_row_hit", (float)(2 - overflow_row_hit), 0.0f);
    check_tol("mg_b1_proto_v202048_tok_parity", (float)tok_mismatches, 0.0f);
    check_tol("mg_b1_proto_v202048_rng_parity", (float)rng_mismatches, 0.0f);

    cudaFree(d_logits);
    cudaFree(d_params);
    cudaFree(d_dry_toks);
    cudaFree(d_dry_vals);
    cudaFree(d_out_ids);
}

int main() {
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    measure_bw_ceiling(stream);
    test_embed_raw_vs_norm(stream);
    test_norms(stream);
    test_nvfp4_gemv_and_bench(stream);
    test_nvfp4_fused_and_tc(stream);
    test_nvfp4_cublaslt_prefill(stream);
    test_cublaslt_nvfp4_graph_cold_start(stream);
    test_gpu_batched_sampling(stream);
    test_b1_sampled_transition_b2_b1_b2(stream);
    test_b1_sampled_protocol_v202048_overflow_transition(stream);
    cudaStreamDestroy(stream);
    printf("=== Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
