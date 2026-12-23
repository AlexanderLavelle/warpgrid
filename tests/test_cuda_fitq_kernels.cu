#include "cuda/kernels_fitq.cuh"
#include "fitq_format.hpp"
#include "models/qwen4/fitq_weights.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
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

static uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static void fill_random_u32(std::vector<uint32_t>& dst, std::mt19937& rng) {
    for (uint32_t& v : dst) v = rng();
}

static void fill_random_f32(std::vector<float>& dst, std::mt19937& rng, float scale = 0.5f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& v : dst) v = dist(rng);
}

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

static void test_fwht_parity() {
    std::mt19937 rng(42u);
    const uint32_t blocks[] = {16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 8192u};
    for (uint32_t B : blocks) {
        const uint32_t M = 3u;
        const uint32_t D = std::max(B * 2u, 2048u);
        std::vector<float> h_x(M * D), h_y(M * D), h_back(M * D), h_ref(M * D);
        std::vector<uint32_t> h_signs((D + 31u) / 32u);
        fill_random_f32(h_x, rng, 1.0f);
        fill_random_u32(h_signs, rng);

        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<float> row(h_x.begin() + m * D, h_x.begin() + (m + 1u) * D);
            for (uint32_t i = 0u; i < D; ++i) {
                if (((h_signs[i >> 5u] >> (i & 31u)) & 1u) != 0u) row[i] = -row[i];
            }
            ink::fitq_fwht_inplace_f32(row.data(), D, B);
            std::copy(row.begin(), row.end(), h_ref.begin() + m * D);
        }

        float *d_x = nullptr, *d_y = nullptr, *d_back = nullptr;
        uint32_t* d_signs = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, h_y.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_back, h_back.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_signs, h_signs.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_signs, h_signs.data(), h_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        ink::cuda_fitq::launch_fitq_fwht_rot_f32(d_x, d_signs, d_y, M, D, B, false, nullptr);
        ink::cuda_fitq::launch_fitq_fwht_rot_f32(d_y, d_signs, d_back, M, D, B, true, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_back.data(), d_back, h_back.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_y));
        CHECK_CUDA(cudaFree(d_back));
        CHECK_CUDA(cudaFree(d_signs));

        std::string lbl = "fwht_B" + std::to_string(B);
        check_close((lbl + "_fwd").c_str(), h_y, h_ref, 1e-4f);
        check_close((lbl + "_inv").c_str(), h_back, h_x, 1e-4f);
    }
    printf("PASS test_fwht_parity\n");
}

static void test_packed_linear_all_codes() {
    std::mt19937 rng(123u);
    const uint32_t N = 256u;
    const uint32_t K = 512u;
    const uint32_t nt = (N >> 4u) * (K >> 4u);
    const uint32_t rots[] = {1u, 32u, 128u, 256u};
    const uint32_t ms[] = {1u, 4u};

    for (uint32_t code_id = 0u; code_id < 7u; ++code_id) {
        const ink::FitqCodeSpec& spec = ink::kFitqCodeSpecs[code_id];
        std::vector<uint32_t> h_streams(nt * spec.W);
        std::vector<uint16_t> h_srow(N);
        std::vector<uint32_t> h_in_signs((K + 31u) / 32u);
        std::vector<uint32_t> h_out_signs((N + 31u) / 32u);
        fill_random_u32(h_streams, rng);
        fill_random_u32(h_in_signs, rng);
        fill_random_u32(h_out_signs, rng);
        std::uniform_real_distribution<float> sdist(0.05f, 0.25f);
        for (uint32_t r = 0u; r < N; ++r) h_srow[r] = f32_to_f16_bits(sdist(rng));

        const float unit = 0.015f;
        const float centre = static_cast<float>(static_cast<double>(spec.centre256) / 256.0);

        uint32_t *d_streams = nullptr, *d_is = nullptr, *d_os = nullptr;
        uint16_t* d_srow = nullptr;
        CHECK_CUDA(cudaMalloc(&d_streams, h_streams.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_srow, h_srow.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_is, h_in_signs.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_os, h_out_signs.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemcpy(d_streams, h_streams.data(), h_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_is, h_in_signs.data(), h_in_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_os, h_out_signs.data(), h_out_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

        for (uint32_t M : ms) {
            std::vector<float> h_x(M * K);
            fill_random_f32(h_x, rng, 0.5f);
            std::vector<__nv_bfloat16> h_x_bf16(M * K);
            std::vector<float> h_x_bf16_f32(M * K);
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x_bf16[i] = __float2bfloat16(h_x[i]);
                h_x_bf16_f32[i] = __bfloat162float(h_x_bf16[i]);
            }

            float *d_x = nullptr, *d_xrot = nullptr, *d_ytilde = nullptr, *d_y = nullptr;
            __nv_bfloat16 *d_x_bf16 = nullptr, *d_y_bf16 = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, M * K * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_xrot, M * K * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_ytilde, M * N * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_y, M * N * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_x_bf16, M * K * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_y_bf16, M * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_x_bf16, h_x_bf16.data(), M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            for (uint32_t rot : rots) {
                ink::FitqTensorMeta meta{};
                meta.kind = ink::FitqKind::Packed;
                meta.code = spec.code;
                meta.shape = {static_cast<int64_t>(N), static_cast<int64_t>(K)};
                meta.unit = static_cast<double>(unit);
                meta.unit_f32 = unit;
                meta.rot_in = rot;
                meta.rot_out = rot;
                meta.has_sign_in = (rot > 1u);

                std::vector<float> ref_f32(M * N), ref_bf16(M * N);
                for (uint32_t m = 0u; m < M; ++m) {
                    ink::fitq_linear_f32(
                        meta,
                        reinterpret_cast<const uint8_t*>(h_streams.data()),
                        h_srow.data(),
                        (rot > 1u) ? h_in_signs.data() : nullptr,
                        (rot > 1u) ? h_out_signs.data() : nullptr,
                        h_x.data() + m * K,
                        ref_f32.data() + m * N);
                    ink::fitq_linear_f32(
                        meta,
                        reinterpret_cast<const uint8_t*>(h_streams.data()),
                        h_srow.data(),
                        (rot > 1u) ? h_in_signs.data() : nullptr,
                        (rot > 1u) ? h_out_signs.data() : nullptr,
                        h_x_bf16_f32.data() + m * K,
                        ref_bf16.data() + m * N);
                }

                ink::cuda_fitq::launch_fitq_packed_linear_f32(
                    d_x, d_streams, d_srow,
                    (rot > 1u) ? d_is : nullptr,
                    (rot > 1u) ? d_os : nullptr,
                    d_xrot, d_ytilde, d_y,
                    M, N, K, code_id, spec.W, unit, centre, rot, rot, nullptr);
                ink::cuda_fitq::launch_fitq_packed_linear_bf16(
                    d_x_bf16, d_streams, d_srow,
                    (rot > 1u) ? d_is : nullptr,
                    (rot > 1u) ? d_os : nullptr,
                    d_xrot, d_ytilde, d_y_bf16, nullptr,
                    M, N, K, code_id, spec.W, unit, centre, rot, rot, nullptr);
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<float> got_f32(M * N);
                std::vector<__nv_bfloat16> got_bf16_raw(M * N);
                std::vector<float> got_bf16(M * N);
                CHECK_CUDA(cudaMemcpy(got_f32.data(), d_y, M * N * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(got_bf16_raw.data(), d_y_bf16, M * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < got_bf16.size(); ++i) got_bf16[i] = __bfloat162float(got_bf16_raw[i]);

                std::string lbl = std::string("packed_") + spec.name + "_M" + std::to_string(M) + "_rot" + std::to_string(rot);
                check_close((lbl + "_f32").c_str(), got_f32, ref_f32, 2e-3f);
                check_close((lbl + "_bf16").c_str(), got_bf16, ref_bf16, 1.5e-1f);
            }

            CHECK_CUDA(cudaFree(d_x));
            CHECK_CUDA(cudaFree(d_xrot));
            CHECK_CUDA(cudaFree(d_ytilde));
            CHECK_CUDA(cudaFree(d_y));
            CHECK_CUDA(cudaFree(d_x_bf16));
            CHECK_CUDA(cudaFree(d_y_bf16));
        }

        CHECK_CUDA(cudaFree(d_streams));
        CHECK_CUDA(cudaFree(d_srow));
        CHECK_CUDA(cudaFree(d_is));
        CHECK_CUDA(cudaFree(d_os));
    }
    printf("PASS test_packed_linear_all_codes\n");
}

static void test_plain8_linear() {
    std::mt19937 rng(777u);
    const uint32_t N = 320u;
    const uint32_t K = 512u;
    std::vector<uint8_t> h_u8(N * K);
    std::vector<uint16_t> h_srow(N);
    std::vector<uint32_t> h_is((K + 31u) / 32u);
    std::vector<uint32_t> h_os((N + 31u) / 32u);
    for (uint8_t& v : h_u8) v = static_cast<uint8_t>(rng() & 0xFFu);
    fill_random_u32(h_is, rng);
    fill_random_u32(h_os, rng);
    std::uniform_real_distribution<float> sdist(0.005f, 0.02f);
    for (uint32_t r = 0u; r < N; ++r) h_srow[r] = f32_to_f16_bits(sdist(rng));

    uint8_t* d_u8 = nullptr;
    uint16_t* d_srow = nullptr;
    uint32_t *d_is = nullptr, *d_os = nullptr;
    CHECK_CUDA(cudaMalloc(&d_u8, h_u8.size()));
    CHECK_CUDA(cudaMalloc(&d_srow, h_srow.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_is, h_is.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_os, h_os.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_is, h_is.data(), h_is.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_os, h_os.data(), h_os.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    for (uint32_t M : {1u, 4u}) {
        std::vector<float> h_x(M * K);
        fill_random_f32(h_x, rng, 0.5f);
        std::vector<__nv_bfloat16> h_x_bf16(M * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x_bf16[i] = __float2bfloat16(h_x[i]);

        float *d_x = nullptr, *d_xrot = nullptr, *d_ytilde = nullptr, *d_y = nullptr;
        __nv_bfloat16 *d_x_bf16 = nullptr, *d_y_bf16 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, M * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xrot, M * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ytilde, M * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, M * N * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_x_bf16, M * K * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_bf16, M * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), M * K * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_x_bf16, h_x_bf16.data(), M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (uint32_t rot : {1u, 64u}) {
            ink::FitqTensorMeta meta{};
            meta.kind = ink::FitqKind::Plain8;
            meta.shape = {static_cast<int64_t>(N), static_cast<int64_t>(K)};
            meta.rot_in = rot;
            meta.rot_out = rot;
            meta.has_sign_in = (rot > 1u);

            std::vector<float> ref(M * N);
            for (uint32_t m = 0u; m < M; ++m) {
                ink::fitq_linear_f32(
                    meta, h_u8.data(), h_srow.data(),
                    (rot > 1u) ? h_is.data() : nullptr,
                    (rot > 1u) ? h_os.data() : nullptr,
                    h_x.data() + m * K, ref.data() + m * N);
            }

            ink::cuda_fitq::launch_fitq_plain8_linear_f32(
                d_x, d_u8, d_srow,
                (rot > 1u) ? d_is : nullptr,
                (rot > 1u) ? d_os : nullptr,
                d_xrot, d_ytilde, d_y, M, N, K, rot, rot, nullptr);
            ink::cuda_fitq::launch_fitq_plain8_linear_bf16(
                d_x_bf16, d_u8, d_srow,
                (rot > 1u) ? d_is : nullptr,
                (rot > 1u) ? d_os : nullptr,
                d_xrot, d_ytilde, d_y_bf16, nullptr, M, N, K, rot, rot, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> got(M * N);
            CHECK_CUDA(cudaMemcpy(got.data(), d_y, M * N * sizeof(float), cudaMemcpyDeviceToHost));
            std::string lbl = "plain8_M" + std::to_string(M) + "_rot" + std::to_string(rot);
            check_close(lbl.c_str(), got, ref, 2e-3f);
        }

        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_xrot));
        CHECK_CUDA(cudaFree(d_ytilde));
        CHECK_CUDA(cudaFree(d_y));
        CHECK_CUDA(cudaFree(d_x_bf16));
        CHECK_CUDA(cudaFree(d_y_bf16));
    }

    CHECK_CUDA(cudaFree(d_u8));
    CHECK_CUDA(cudaFree(d_srow));
    CHECK_CUDA(cudaFree(d_is));
    CHECK_CUDA(cudaFree(d_os));
    printf("PASS test_plain8_linear\n");
}

static void test_qwen4_moe_parity() {
    std::mt19937 rng(999u);
    const uint32_t E = 16u;
    const uint32_t D = 2048u;
    const uint32_t inter = 512u;
    const uint32_t inter2 = inter * 2u;
    const uint32_t K_top = 8u;

    for (uint32_t rot : {1u, 128u, 256u}) {
        ink::Qwen4FitqPackedLayerExperts packed{};
        packed.num_experts = E;
        packed.hidden_size = D;
        packed.moe_inter = inter;
        packed.gu_rot_in = rot;
        packed.gu_rot_out = rot;
        packed.dn_rot_in = rot;
        packed.dn_rot_out = rot;
        packed.gu_has_in_signs = (rot > 1u);
        packed.gu_has_out_signs = (rot > 1u);
        packed.dn_has_in_signs = (rot > 1u);
        packed.dn_has_out_signs = (rot > 1u);
        packed.descs.resize(E);

        const size_t gu_os_w = (inter2 + 31u) / 32u;
        const size_t dn_os_w = (D + 31u) / 32u;
        const size_t dn_is_w = (inter + 31u) / 32u;
        if (rot > 1u) {
            packed.gu_in_signs.resize((D + 31u) / 32u);
            packed.gu_out_signs.resize(E * gu_os_w);
            packed.dn_in_signs.resize(E * dn_is_w);
            packed.dn_out_signs.resize(E * dn_os_w);
            fill_random_u32(packed.gu_in_signs, rng);
            fill_random_u32(packed.gu_out_signs, rng);
            fill_random_u32(packed.dn_in_signs, rng);
            fill_random_u32(packed.dn_out_signs, rng);
        }
        packed.gu_srow.resize(E * inter2);
        packed.dn_srow.resize(E * D);
        std::uniform_real_distribution<float> sdist(0.02f, 0.08f);
        for (uint16_t& v : packed.gu_srow) v = f32_to_f16_bits(sdist(rng));
        for (uint16_t& v : packed.dn_srow) v = f32_to_f16_bits(sdist(rng));

        for (uint32_t e = 0u; e < E; ++e) {
            uint32_t cid_gu = e % 7u;
            uint32_t cid_dn = (e + 3u) % 7u;
            const auto& gspec = ink::kFitqCodeSpecs[cid_gu];
            const auto& dspec = ink::kFitqCodeSpecs[cid_dn];
            ink::Qwen4FitqExpertDesc d{};
            d.gu_streams_off = packed.gu_streams.size();
            d.gu_srow_off = e * inter2;
            d.gu_osigns_off = e * gu_os_w;
            d.gu_code_id = cid_gu;
            d.gu_W = gspec.W;
            d.gu_unit = 0.008f;
            d.gu_centre = static_cast<float>(static_cast<double>(gspec.centre256) / 256.0);
            size_t gu_n = static_cast<size_t>((inter2 >> 4u) * (D >> 4u)) * gspec.W;
            size_t old_g = packed.gu_streams.size();
            packed.gu_streams.resize(old_g + gu_n);
            for (size_t i = old_g; i < packed.gu_streams.size(); ++i) packed.gu_streams[i] = rng();

            d.dn_streams_off = packed.dn_streams.size();
            d.dn_srow_off = e * D;
            d.dn_osigns_off = e * dn_os_w;
            d.dn_isigns_off = e * dn_is_w;
            d.dn_code_id = cid_dn;
            d.dn_W = dspec.W;
            d.dn_unit = 0.008f;
            d.dn_centre = static_cast<float>(static_cast<double>(dspec.centre256) / 256.0);
            size_t dn_n = static_cast<size_t>((D >> 4u) * (inter >> 4u)) * dspec.W;
            size_t old_d = packed.dn_streams.size();
            packed.dn_streams.resize(old_d + dn_n);
            for (size_t i = old_d; i < packed.dn_streams.size(); ++i) packed.dn_streams[i] = rng();
            packed.descs[e] = d;
        }

        ink::Qwen4FitqExpertDesc* d_descs = nullptr;
        uint32_t *d_gu_st = nullptr, *d_dn_st = nullptr;
        uint16_t *d_gu_sr = nullptr, *d_dn_sr = nullptr;
        uint32_t *d_gu_os = nullptr, *d_gu_is = nullptr, *d_dn_os = nullptr, *d_dn_is = nullptr;
        CHECK_CUDA(cudaMalloc(&d_descs, packed.descs.size() * sizeof(ink::Qwen4FitqExpertDesc)));
        CHECK_CUDA(cudaMalloc(&d_gu_st, packed.gu_streams.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_dn_st, packed.dn_streams.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_gu_sr, packed.gu_srow.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_dn_sr, packed.dn_srow.size() * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemcpy(d_descs, packed.descs.data(), packed.descs.size() * sizeof(ink::Qwen4FitqExpertDesc), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gu_st, packed.gu_streams.data(), packed.gu_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dn_st, packed.dn_streams.data(), packed.dn_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gu_sr, packed.gu_srow.data(), packed.gu_srow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dn_sr, packed.dn_srow.data(), packed.dn_srow.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (rot > 1u) {
            CHECK_CUDA(cudaMalloc(&d_gu_os, packed.gu_out_signs.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_gu_is, packed.gu_in_signs.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_dn_os, packed.dn_out_signs.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_dn_is, packed.dn_in_signs.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemcpy(d_gu_os, packed.gu_out_signs.data(), packed.gu_out_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_gu_is, packed.gu_in_signs.data(), packed.gu_in_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_dn_os, packed.dn_out_signs.data(), packed.dn_out_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_dn_is, packed.dn_in_signs.data(), packed.dn_in_signs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }

        for (uint32_t T : {1u, 3u}) {
            std::vector<float> h_x_f32(T * D);
            fill_random_f32(h_x_f32, rng, 0.25f);
            std::vector<__nv_bfloat16> h_x_bf16(T * D);
            for (size_t i = 0; i < h_x_f32.size(); ++i) {
                h_x_bf16[i] = __float2bfloat16(h_x_f32[i]);
                h_x_f32[i] = __bfloat162float(h_x_bf16[i]);
            }
            std::vector<int32_t> h_ids(T * K_top);
            std::vector<float> h_w(T * K_top);
            for (uint32_t t = 0u; t < T; ++t) {
                for (uint32_t k = 0u; k < K_top; ++k) {
                    h_ids[t * K_top + k] = static_cast<int32_t>((t * 3u + k * 2u) % E);
                    h_w[t * K_top + k] = 1.0f / static_cast<float>(K_top);
                }
            }

            std::vector<float> ref(T * D);
            ink::qwen4_fitq_moe_layer_ref_f32(packed, h_x_f32.data(), h_ids.data(), h_w.data(), T, K_top, ref.data());

            __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
            int32_t* d_ids = nullptr;
            float *d_w = nullptr, *d_xrot = nullptr, *d_gu_t = nullptr, *d_act = nullptr, *d_dn_t = nullptr;
            CHECK_CUDA(cudaMalloc(&d_x, T * D * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_out, T * D * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_ids, T * K_top * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_w, T * K_top * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_xrot, T * D * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_gu_t, T * K_top * inter2 * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_act, T * K_top * inter * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_dn_t, T * K_top * D * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_x, h_x_bf16.data(), T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), T * K_top * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), T * K_top * sizeof(float), cudaMemcpyHostToDevice));

            ink::cuda_fitq::launch_fitq_qwen4_moe_bf16(
                d_x, d_ids, d_w, d_descs,
                d_gu_st, d_gu_sr, d_gu_os, d_gu_is,
                d_dn_st, d_dn_sr, d_dn_os, d_dn_is,
                d_xrot, d_gu_t, d_act, d_dn_t, d_out,
                T, K_top, D, inter, rot, rot, rot, rot, nullptr);
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> got_raw(T * D);
            std::vector<float> got(T * D);
            CHECK_CUDA(cudaMemcpy(got_raw.data(), d_out, T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < got.size(); ++i) got[i] = __bfloat162float(got_raw[i]);

            std::string lbl = "moe_T" + std::to_string(T) + "_rot" + std::to_string(rot);
            check_close(lbl.c_str(), got, ref, 2e-2f);

            CHECK_CUDA(cudaFree(d_x));
            CHECK_CUDA(cudaFree(d_out));
            CHECK_CUDA(cudaFree(d_ids));
            CHECK_CUDA(cudaFree(d_w));
            CHECK_CUDA(cudaFree(d_xrot));
            CHECK_CUDA(cudaFree(d_gu_t));
            CHECK_CUDA(cudaFree(d_act));
            CHECK_CUDA(cudaFree(d_dn_t));
        }

        CHECK_CUDA(cudaFree(d_descs));
        CHECK_CUDA(cudaFree(d_gu_st));
        CHECK_CUDA(cudaFree(d_dn_st));
        CHECK_CUDA(cudaFree(d_gu_sr));
        CHECK_CUDA(cudaFree(d_dn_sr));
        if (d_gu_os) CHECK_CUDA(cudaFree(d_gu_os));
        if (d_gu_is) CHECK_CUDA(cudaFree(d_gu_is));
        if (d_dn_os) CHECK_CUDA(cudaFree(d_dn_os));
        if (d_dn_is) CHECK_CUDA(cudaFree(d_dn_is));
    }
    printf("PASS test_qwen4_moe_parity\n");
}

static void run_microbench() {
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    {
        const size_t nbytes = 256ULL * 1024ULL * 1024ULL;
        void *a = nullptr, *b = nullptr;
        CHECK_CUDA(cudaMalloc(&a, nbytes));
        CHECK_CUDA(cudaMalloc(&b, nbytes));
        CHECK_CUDA(cudaMemset(a, 1, nbytes));
        for (int i = 0; i < 3; ++i) CHECK_CUDA(cudaMemcpyAsync(b, a, nbytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < 10; ++i) CHECK_CUDA(cudaMemcpyAsync(b, a, nbytes, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        double gbps = (2.0 * nbytes * 10.0) / (ms * 1e6);
        printf("BENCH d2d_memcpy_256MiB: %.3f ms/iter, %.1f GB/s\n", ms / 10.0, gbps);
        CHECK_CUDA(cudaFree(a));
        CHECK_CUDA(cudaFree(b));
    }

    {
        const uint32_t M = 1u, N = 8192u, K = 2048u;
        const uint32_t code_id = 2u;
        const auto& spec = ink::kFitqCodeSpecs[code_id];
        const size_t st_words = static_cast<size_t>((N >> 4u) * (K >> 4u)) * spec.W;
        __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
        uint32_t *d_st = nullptr, *d_is = nullptr, *d_os = nullptr;
        uint16_t* d_sr = nullptr;
        float *d_xrot = nullptr, *d_yt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, M * K * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y, M * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_st, st_words * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_sr, N * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_is, (K / 32u) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_os, (N / 32u) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_xrot, M * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_yt, M * N * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_st, 0x55, st_words * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_sr, 0x3C, N * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemset(d_x, 0x3F, M * K * sizeof(__nv_bfloat16)));
        const float centre = static_cast<float>(static_cast<double>(spec.centre256) / 256.0);
        for (int i = 0; i < 10; ++i) {
            ink::cuda_fitq::launch_fitq_packed_linear_bf16(
                d_x, d_st, d_sr, d_is, d_os, d_xrot, d_yt, d_y, nullptr,
                M, N, K, code_id, spec.W, 0.01f, centre, 256u, 256u, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const int iters = 100;
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            ink::cuda_fitq::launch_fitq_packed_linear_bf16(
                d_x, d_st, d_sr, d_is, d_os, d_xrot, d_yt, d_y, nullptr,
                M, N, K, code_id, spec.W, 0.01f, centre, 256u, 256u, nullptr);
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        double us = (ms * 1000.0) / iters;
        double gbps = (static_cast<double>(st_words) * 4.0) / (us * 1e3);
        printf("BENCH packed_t3_8192x2048_M1: %.1f us, %.1f GB/s\n", us, gbps);
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_y));
        CHECK_CUDA(cudaFree(d_st));
        CHECK_CUDA(cudaFree(d_sr));
        CHECK_CUDA(cudaFree(d_is));
        CHECK_CUDA(cudaFree(d_os));
        CHECK_CUDA(cudaFree(d_xrot));
        CHECK_CUDA(cudaFree(d_yt));
    }

    {
        const uint32_t M = 1u, N = 248320u, K = 2048u;
        __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
        uint8_t* d_u8 = nullptr;
        uint16_t* d_sr = nullptr;
        float *d_xrot = nullptr, *d_yt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_x, M * K * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y, M * N * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_u8, static_cast<size_t>(N) * K));
        CHECK_CUDA(cudaMalloc(&d_sr, N * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_xrot, M * K * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_yt, M * N * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_u8, 0x80, static_cast<size_t>(N) * K));
        CHECK_CUDA(cudaMemset(d_sr, 0x3C, N * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemset(d_x, 0x3F, M * K * sizeof(__nv_bfloat16)));
        for (int i = 0; i < 3; ++i) {
            ink::cuda_fitq::launch_fitq_plain8_linear_bf16(
                d_x, d_u8, d_sr, nullptr, nullptr, d_xrot, d_yt, d_y, nullptr,
                M, N, K, 1u, 1u, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const int iters = 10;
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            ink::cuda_fitq::launch_fitq_plain8_linear_bf16(
                d_x, d_u8, d_sr, nullptr, nullptr, d_xrot, d_yt, d_y, nullptr,
                M, N, K, 1u, 1u, nullptr);
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        double us = (ms * 1000.0) / iters;
        double gbps = (static_cast<double>(N) * K) / (us * 1e3);
        printf("BENCH plain8_lmhead_248320x2048_M1: %.1f us, %.1f GB/s\n", us, gbps);
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_y));
        CHECK_CUDA(cudaFree(d_u8));
        CHECK_CUDA(cudaFree(d_sr));
        CHECK_CUDA(cudaFree(d_xrot));
        CHECK_CUDA(cudaFree(d_yt));
    }

    {
        const uint32_t T = 1u, K_top = 8u, E = 8u, D = 2048u, inter = 512u, inter2 = 1024u;
        const uint32_t cid = 2u;
        const auto& spec = ink::kFitqCodeSpecs[cid];
        const size_t gu_e = static_cast<size_t>((inter2 >> 4u) * (D >> 4u)) * spec.W;
        const size_t dn_e = static_cast<size_t>((D >> 4u) * (inter >> 4u)) * spec.W;
        std::vector<ink::Qwen4FitqExpertDesc> h_descs(E);
        for (uint32_t e = 0u; e < E; ++e) {
            h_descs[e].gu_streams_off = e * gu_e;
            h_descs[e].gu_srow_off = e * inter2;
            h_descs[e].gu_osigns_off = e * (inter2 / 32u);
            h_descs[e].gu_code_id = cid;
            h_descs[e].gu_W = spec.W;
            h_descs[e].gu_unit = 0.01f;
            h_descs[e].gu_centre = static_cast<float>(static_cast<double>(spec.centre256) / 256.0);
            h_descs[e].dn_streams_off = e * dn_e;
            h_descs[e].dn_srow_off = e * D;
            h_descs[e].dn_osigns_off = e * (D / 32u);
            h_descs[e].dn_isigns_off = e * (inter / 32u);
            h_descs[e].dn_code_id = cid;
            h_descs[e].dn_W = spec.W;
            h_descs[e].dn_unit = 0.01f;
            h_descs[e].dn_centre = static_cast<float>(static_cast<double>(spec.centre256) / 256.0);
        }
        std::vector<int32_t> h_ids(K_top);
        std::vector<float> h_w(K_top, 0.125f);
        for (uint32_t k = 0u; k < K_top; ++k) h_ids[k] = static_cast<int32_t>(k);

        ink::Qwen4FitqExpertDesc* d_descs = nullptr;
        uint32_t *d_gu_st = nullptr, *d_dn_st = nullptr;
        uint16_t *d_gu_sr = nullptr, *d_dn_sr = nullptr;
        uint32_t *d_gu_os = nullptr, *d_gu_is = nullptr, *d_dn_os = nullptr, *d_dn_is = nullptr;
        __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
        int32_t* d_ids = nullptr;
        float *d_w = nullptr, *d_xrot = nullptr, *d_gu_t = nullptr, *d_act = nullptr, *d_dn_t = nullptr;

        CHECK_CUDA(cudaMalloc(&d_descs, E * sizeof(ink::Qwen4FitqExpertDesc)));
        CHECK_CUDA(cudaMalloc(&d_gu_st, E * gu_e * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_dn_st, E * dn_e * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_gu_sr, E * inter2 * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_dn_sr, E * D * sizeof(uint16_t)));
        CHECK_CUDA(cudaMalloc(&d_gu_os, E * (inter2 / 32u) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_gu_is, (D / 32u) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_dn_os, E * (D / 32u) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_dn_is, E * (inter / 32u) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_x, T * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out, T * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_ids, K_top * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_w, K_top * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xrot, T * D * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_gu_t, K_top * inter2 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_act, K_top * inter * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_dn_t, K_top * D * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_descs, h_descs.data(), E * sizeof(ink::Qwen4FitqExpertDesc), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), K_top * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), K_top * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_gu_st, 0x55, E * gu_e * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_dn_st, 0x55, E * dn_e * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_gu_sr, 0x3C, E * inter2 * sizeof(uint16_t)));
        CHECK_CUDA(cudaMemset(d_dn_sr, 0x3C, E * D * sizeof(uint16_t)));

        for (int i = 0; i < 10; ++i) {
            ink::cuda_fitq::launch_fitq_qwen4_moe_bf16(
                d_x, d_ids, d_w, d_descs,
                d_gu_st, d_gu_sr, d_gu_os, d_gu_is,
                d_dn_st, d_dn_sr, d_dn_os, d_dn_is,
                d_xrot, d_gu_t, d_act, d_dn_t, d_out,
                T, K_top, D, inter, 256u, 256u, 256u, 256u, nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const int iters = 100;
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) {
            ink::cuda_fitq::launch_fitq_qwen4_moe_bf16(
                d_x, d_ids, d_w, d_descs,
                d_gu_st, d_gu_sr, d_gu_os, d_gu_is,
                d_dn_st, d_dn_sr, d_dn_os, d_dn_is,
                d_xrot, d_gu_t, d_act, d_dn_t, d_out,
                T, K_top, D, inter, 256u, 256u, 256u, 256u, nullptr);
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        double us = (ms * 1000.0) / iters;
        double bytes = static_cast<double>(E) * static_cast<double>(gu_e + dn_e) * 4.0;
        double gbps = bytes / (us * 1e3);
        printf("BENCH moe_t3_E8_2048x512_T1: %.1f us, %.1f GB/s (%.2f MB)\n", us, gbps, bytes / 1e6);

        CHECK_CUDA(cudaFree(d_descs));
        CHECK_CUDA(cudaFree(d_gu_st));
        CHECK_CUDA(cudaFree(d_dn_st));
        CHECK_CUDA(cudaFree(d_gu_sr));
        CHECK_CUDA(cudaFree(d_dn_sr));
        CHECK_CUDA(cudaFree(d_gu_os));
        CHECK_CUDA(cudaFree(d_gu_is));
        CHECK_CUDA(cudaFree(d_dn_os));
        CHECK_CUDA(cudaFree(d_dn_is));
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_ids));
        CHECK_CUDA(cudaFree(d_w));
        CHECK_CUDA(cudaFree(d_xrot));
        CHECK_CUDA(cudaFree(d_gu_t));
        CHECK_CUDA(cudaFree(d_act));
        CHECK_CUDA(cudaFree(d_dn_t));
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
}

}

int main(int argc, char** argv) {
    test_fwht_parity();
    test_packed_linear_all_codes();
    test_plain8_linear();
    test_qwen4_moe_parity();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_microbench();
        }
    }
    return 0;
}
