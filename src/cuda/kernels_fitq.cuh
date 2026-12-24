#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ink {
struct Qwen4FitqExpertDesc;
namespace cuda_fitq {

void launch_fitq_fwht_rot_f32(
    const float* x,
    const uint32_t* sign_bits,
    float* y,
    uint32_t M,
    uint32_t D,
    uint32_t block,
    bool is_inv,
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

void launch_fitq_packed_linear_bf16(
    const __nv_bfloat16* x,
    const uint32_t* streams,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t code_id,
    uint32_t W,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    cudaStream_t stream);

void launch_fitq_plain8_linear_bf16(
    const __nv_bfloat16* x,
    const uint8_t* u8,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t rot_in,
    uint32_t rot_out,
    cudaStream_t stream);

void launch_fitq_embed_int8row_bf16(
    const int32_t* token_ids,
    const uint8_t* u8,
    const uint16_t* scale_f16,
    __nv_bfloat16* out_bf16,
    uint32_t T,
    uint32_t D,
    cudaStream_t stream);

void launch_fitq_qwen4_moe_bf16(
    const __nv_bfloat16* x_bf16,
    const int32_t* topk_ids,
    const float* topk_w,
    const ink::Qwen4FitqExpertDesc* descs,
    const uint32_t* gu_streams,
    const uint16_t* gu_srow_f16,
    const uint32_t* gu_osigns,
    const uint32_t* gu_isigns,
    const uint32_t* dn_streams,
    const uint16_t* dn_srow_f16,
    const uint32_t* dn_osigns,
    const uint32_t* dn_isigns,
    float* x_rot_scratch,
    float* gu_tilde_scratch,
    float* act_rot_scratch,
    float* dn_tilde_scratch,
    __nv_bfloat16* out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t gu_rot_in,
    uint32_t gu_rot_out,
    uint32_t dn_rot_in,
    uint32_t dn_rot_out,
    cudaStream_t stream);

struct Fitq2NemoChonkExpertDesc {
    uint64_t w1_streams_off;
    uint64_t w1_srow_off;
    uint64_t w1_osigns_off;
    uint32_t w1_code_idx;
    float    w1_unit;
    float    w1_centre;
    uint64_t w2_streams_off;
    uint64_t w2_srow_off;
    uint64_t w2_osigns_off;
    uint64_t w2_isigns_off;
    uint32_t w2_code_idx;
    float    w2_unit;
    float    w2_centre;
};

void launch_fitq2_packed_linear_f32(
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
    uint32_t code_idx,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    cudaStream_t stream);

void launch_fitq2_packed_linear_bf16(
    const __nv_bfloat16* x,
    const uint32_t* streams,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t code_idx,
    float unit,
    float centre,
    uint32_t rot_in,
    uint32_t rot_out,
    cudaStream_t stream);

void launch_fitq2_plain8_linear_f32(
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
    cudaStream_t stream);

void launch_fitq2_plain8_linear_bf16(
    const __nv_bfloat16* x,
    const uint8_t* u8,
    const uint16_t* s_row_f16,
    const uint32_t* sign_in_bits,
    const uint32_t* sign_out_bits,
    float* x_rot_scratch,
    float* y_tilde_scratch,
    __nv_bfloat16* y_bf16,
    float* y_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t rot_in,
    uint32_t rot_out,
    cudaStream_t stream);

void launch_fitq2_qwen4_moe_bf16(
    const __nv_bfloat16* x_bf16,
    const int32_t* topk_ids,
    const float* topk_w,
    const ink::Qwen4FitqExpertDesc* descs,
    const uint32_t* gu_streams,
    const uint16_t* gu_srow_f16,
    const uint32_t* gu_osigns,
    const uint32_t* gu_isigns,
    const uint32_t* dn_streams,
    const uint16_t* dn_srow_f16,
    const uint32_t* dn_osigns,
    const uint32_t* dn_isigns,
    float* x_rot_scratch,
    float* gu_tilde_scratch,
    float* act_rot_scratch,
    float* dn_tilde_scratch,
    __nv_bfloat16* out_bf16,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t gu_rot_in,
    uint32_t gu_rot_out,
    uint32_t dn_rot_in,
    uint32_t dn_rot_out,
    cudaStream_t stream);

void launch_fitq2_nemochonk_moe_bf16(
    const __nv_bfloat16* x_bf16,
    const int32_t* topk_ids,
    const float* topk_w,
    const Fitq2NemoChonkExpertDesc* descs,
    const uint32_t* w1_streams,
    const uint16_t* w1_srow_f16,
    const uint32_t* w1_osigns,
    const uint32_t* w1_isigns,
    const uint32_t* w2_streams,
    const uint16_t* w2_srow_f16,
    const uint32_t* w2_osigns,
    const uint32_t* w2_isigns,
    float* x_rot_scratch,
    float* w1_tilde_scratch,
    float* act_rot_scratch,
    float* w2_tilde_scratch,
    __nv_bfloat16* out_bf16,
    float* per_slot_out_f32,
    uint32_t T,
    uint32_t K_top,
    uint32_t D,
    uint32_t inter,
    uint32_t e_start,
    uint32_t e_count,
    uint32_t w1_rot_in,
    uint32_t w1_rot_out,
    uint32_t w2_rot_in,
    uint32_t w2_rot_out,
    float clamp_scale,
    cudaStream_t stream,
    int uniform_w1_code = -1,
    int uniform_w2_code = -1);

}
}
