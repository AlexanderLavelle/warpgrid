#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {
namespace ct_int4 {

static constexpr int kCtInt4Bits = 4;
static constexpr int kCtInt4PerWord = 8;
static constexpr int kCtInt4ZeroPoint = 8;
static constexpr int kCtInt4DefaultGroupSize = 128;

/** Descriptor for a 2D `compressed-tensors` `pack-quantized` symmetric INT4 matrix `[rows, cols]`. */
struct CtInt4TensorDesc {
    int rows = 0;
    int cols = 0;
    int group_size = kCtInt4DefaultGroupSize;
    int k_words = 0;
    int n_groups = 0;

    /** Validates structural divisibility and dimension bounds for a packed INT4 tensor. */
    void validate() const {
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("ct_int4: rows and cols must be > 0");
        }
        if (group_size <= 0 || (group_size % kCtInt4PerWord) != 0) {
            throw std::invalid_argument("ct_int4: group_size must be a positive multiple of 8");
        }
        if ((cols % kCtInt4PerWord) != 0 || (cols % group_size) != 0) {
            throw std::invalid_argument("ct_int4: cols must be divisible by 8 and group_size");
        }
        if (k_words != cols / kCtInt4PerWord || n_groups != cols / group_size) {
            throw std::invalid_argument("ct_int4: k_words or n_groups mismatch");
        }
    }

    /** Returns total packed payload size in bytes (`rows * k_words * sizeof(uint32_t)`). */
    size_t packed_bytes() const noexcept {
        return static_cast<size_t>(rows) * static_cast<size_t>(k_words) * sizeof(uint32_t);
    }

    /** Returns total BF16/F16 scale payload size in bytes (`rows * n_groups * 2`). */
    size_t scale_bf16_bytes() const noexcept {
        return static_cast<size_t>(rows) * static_cast<size_t>(n_groups) * sizeof(uint16_t);
    }

    /** Constructs and validates a `CtInt4TensorDesc` from `weight_packed` and `weight_scale` shapes. */
    static CtInt4TensorDesc from_shapes(
        const std::vector<int64_t>& packed_shape,
        const std::vector<int64_t>& scale_shape,
        int group_size = kCtInt4DefaultGroupSize) {
        if (packed_shape.size() != 2 || scale_shape.size() != 2) {
            throw std::invalid_argument("ct_int4: expected 2D packed and scale shapes");
        }
        if (packed_shape[0] != scale_shape[0]) {
            throw std::invalid_argument("ct_int4: packed and scale row counts differ");
        }
        CtInt4TensorDesc d;
        d.rows = static_cast<int>(packed_shape[0]);
        d.k_words = static_cast<int>(packed_shape[1]);
        d.cols = d.k_words * kCtInt4PerWord;
        d.group_size = group_size;
        d.n_groups = static_cast<int>(scale_shape[1]);
        d.validate();
        return d;
    }
};

/** Descriptor for a 3D stacked MoE expert bank `[num_experts, rows, cols]` in `compressed-tensors` INT4. */
struct CtInt4ExpertBankDesc {
    int num_experts = 0;
    CtInt4TensorDesc per_expert;

    /** Validates expert count and per-expert matrix dimensions. */
    void validate() const {
        if (num_experts <= 0) {
            throw std::invalid_argument("ct_int4: num_experts must be > 0");
        }
        per_expert.validate();
    }

    /** Constructs and validates a 3D expert bank descriptor from safetensors shapes. */
    static CtInt4ExpertBankDesc from_shapes(
        const std::vector<int64_t>& packed_shape,
        const std::vector<int64_t>& scale_shape,
        int group_size = kCtInt4DefaultGroupSize) {
        if (packed_shape.size() != 3 || scale_shape.size() != 3) {
            throw std::invalid_argument("ct_int4: expected 3D expert bank shapes");
        }
        if (packed_shape[0] != scale_shape[0]) {
            throw std::invalid_argument("ct_int4: expert counts differ between packed and scale");
        }
        CtInt4ExpertBankDesc b;
        b.num_experts = static_cast<int>(packed_shape[0]);
        b.per_expert = CtInt4TensorDesc::from_shapes(
            {packed_shape[1], packed_shape[2]},
            {scale_shape[1], scale_shape[2]},
            group_size);
        b.validate();
        return b;
    }
};

/** Unpacks one `uint32_t` word of 8 symmetric INT4 nibbles (offset-8) into signed integers in `[-8, 7]`. */
inline void unpack_word_symmetric(uint32_t word, int out[kCtInt4PerWord]) noexcept {
    for (int i = 0; i < kCtInt4PerWord; ++i) {
        out[i] = static_cast<int>((word >> (kCtInt4Bits * i)) & 0xFu) - kCtInt4ZeroPoint;
    }
}

/** Dequantizes a `compressed-tensors` `pack-quantized` symmetric INT4 matrix `[N, K]` to FP32. */
inline void dequant_matrix_f32(
    const uint32_t* packed,
    const float* scales,
    float* out_f32,
    int N,
    int K,
    int group_size = kCtInt4DefaultGroupSize) {
    const int k_words = K / kCtInt4PerWord;
    const int n_groups = K / group_size;
    int q[kCtInt4PerWord];
    for (int r = 0; r < N; ++r) {
        for (int w = 0; w < k_words; ++w) {
            unpack_word_symmetric(packed[static_cast<size_t>(r) * k_words + w], q);
            const int base_c = w * kCtInt4PerWord;
            const float s = scales[static_cast<size_t>(r) * n_groups + (base_c / group_size)];
            for (int i = 0; i < kCtInt4PerWord; ++i) {
                out_f32[static_cast<size_t>(r) * K + base_c + i] = static_cast<float>(q[i]) * s;
            }
        }
    }
}

/** Packs an FP32 matrix `[N, K]` into `compressed-tensors` symmetric INT4 group-scaled representation. */
inline void pack_matrix_symmetric_int4(
    const float* src_f32,
    int N,
    int K,
    int group_size,
    std::vector<uint32_t>& out_packed,
    std::vector<float>& out_scales) {
    CtInt4TensorDesc d;
    d.rows = N;
    d.cols = K;
    d.group_size = group_size;
    d.k_words = K / kCtInt4PerWord;
    d.n_groups = K / group_size;
    d.validate();

    out_packed.assign(static_cast<size_t>(N) * d.k_words, 0u);
    out_scales.assign(static_cast<size_t>(N) * d.n_groups, 0.0f);
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < d.n_groups; ++g) {
            const int c0 = g * group_size;
            float amax = 0.0f;
            for (int c = 0; c < group_size; ++c) {
                amax = std::max(amax, std::abs(src_f32[static_cast<size_t>(r) * K + c0 + c]));
            }
            const float scale = (amax > 0.0f) ? (amax / 7.0f) : 1.0f;
            out_scales[static_cast<size_t>(r) * d.n_groups + g] = scale;
            const float inv = 1.0f / scale;
            for (int w = 0; w < group_size / kCtInt4PerWord; ++w) {
                uint32_t word = 0u;
                for (int i = 0; i < kCtInt4PerWord; ++i) {
                    const float v = src_f32[static_cast<size_t>(r) * K + c0 + w * kCtInt4PerWord + i];
                    int q = static_cast<int>(std::lround(v * inv));
                    q = std::clamp(q, -8, 7);
                    const uint32_t u4 = static_cast<uint32_t>(q + kCtInt4ZeroPoint) & 0xFu;
                    word |= (u4 << (kCtInt4Bits * i));
                }
                out_packed[static_cast<size_t>(r) * d.k_words + (c0 / kCtInt4PerWord) + w] = word;
            }
        }
    }
}

}
}
