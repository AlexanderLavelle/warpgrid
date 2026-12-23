#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace ink {
namespace rocm_fitq {

void launch_fitq_fwht_rot_f32(
    const float* x,
    const uint32_t* sign_bits,
    float* y,
    uint32_t M,
    uint32_t D,
    uint32_t block,
    bool is_inv,
    hipStream_t stream);

void launch_fitq_packed_linear_f32(
    const float* x,
    const uint32_t* streams,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    float* y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t code_id,
    uint32_t W,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    hipStream_t stream);

void launch_fitq_plain8_linear_f32(
    const float* x,
    const uint8_t* u8,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    float* y,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t rot_in,
    uint32_t rot_out,
    hipStream_t stream);

}
}
