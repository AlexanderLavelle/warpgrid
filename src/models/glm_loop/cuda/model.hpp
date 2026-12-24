#pragma once
#include "cuda/kernels_exl3.cuh"
#include "cuda/kernels_fitq.cuh"
#include "ds_tp_comm.hpp"
#include "elastic_decode.hpp"
#include "fitq2_format.hpp"
#include "fitq_loader.hpp"
#include "model_backend.hpp"
#include "models/glm_loop/config.hpp"
#include "prefix_cache.hpp"
#include "safetensors.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace ink {

/** Unified quantized/dense linear weight supporting BF16, EXL3, FITQ 1.0, and FITQ 2.0. */
struct GlmLoopLinearWeight {
    __nv_bfloat16* bf16 = nullptr;

    uint8_t* exl3_trellis = nullptr;
    uint16_t* exl3_suh = nullptr;
    uint16_t* exl3_svh = nullptr;
    uint32_t exl3_bits = 0u;
    int exl3_padded_rows = 0;
    bool exl3_n_major = false;

    uint32_t* fitq_streams = nullptr;
    uint8_t* fitq_u8 = nullptr;
    uint16_t* fitq_srow = nullptr;
    uint32_t* fitq_in_signs = nullptr;
    uint32_t* fitq_out_signs = nullptr;
    uint32_t fitq_code_id = 0u;
    uint32_t fitq_W = 0u;
    uint32_t fitq_rot_in = 1u;
    uint32_t fitq_rot_out = 1u;
    float fitq_unit = 0.0f;
    float fitq_centre = 0.0f;

    uint32_t* fitq2_streams = nullptr;
    uint8_t* fitq2_u8 = nullptr;
    uint16_t* fitq2_srow = nullptr;
    uint32_t* fitq2_in_signs = nullptr;
    uint32_t* fitq2_out_signs = nullptr;
    uint32_t fitq2_code_idx = 0u;
    uint32_t fitq2_rot_in = 1u;
    uint32_t fitq2_rot_out = 1u;
    float fitq2_unit = 0.0f;
    float fitq2_centre = 0.0f;

    int rows = 0;
    int cols = 0;

    bool is_valid() const noexcept {
        return bf16 != nullptr || is_exl3() || is_fitq_packed() || is_fitq_plain8() ||
               is_fitq2_packed() || is_fitq2_plain8();
    }
    bool is_exl3() const noexcept { return exl3_trellis != nullptr && exl3_bits > 0u; }
    bool is_fitq_packed() const noexcept { return fitq_streams != nullptr && fitq_srow != nullptr; }
    bool is_fitq_plain8() const noexcept { return fitq_u8 != nullptr && fitq_srow != nullptr; }
    bool is_fitq2_packed() const noexcept { return fitq2_streams != nullptr && fitq2_srow != nullptr; }
    bool is_fitq2_plain8() const noexcept { return fitq2_u8 != nullptr && fitq2_srow != nullptr; }
};

/** Weights for one physical routed expert (`gate_proj`, `up_proj`, `down_proj`). */
struct GlmLoopExpertWeights {
    GlmLoopLinearWeight gate_proj;
    GlmLoopLinearWeight up_proj;
    GlmLoopLinearWeight down_proj;
};

/** Weights for one physical GLM-5.4 decoder layer (shared across loop cycles). */
struct GlmLoopLayerWeights {
    bool is_dense = false;
    bool has_indexer = false;

    __nv_bfloat16* input_layernorm = nullptr;
    __nv_bfloat16* post_attention_layernorm = nullptr;

    GlmLoopLinearWeight q_a_proj;
    __nv_bfloat16* q_a_layernorm = nullptr;
    GlmLoopLinearWeight q_b_proj;
    GlmLoopLinearWeight kv_a_proj_with_mqa;
    __nv_bfloat16* kv_a_layernorm = nullptr;
    __nv_bfloat16* kv_b_proj = nullptr;
    GlmLoopLinearWeight o_proj;

    GlmLoopLinearWeight idx_wq_b;
    GlmLoopLinearWeight idx_wk;
    GlmLoopLinearWeight idx_weights_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;

    GlmLoopLinearWeight dense_gate_proj;
    GlmLoopLinearWeight dense_up_proj;
    GlmLoopLinearWeight dense_down_proj;

    __nv_bfloat16* moe_gate_w = nullptr;
    float* moe_e_score_bias = nullptr;
    GlmLoopLinearWeight shared_gate_proj;
    GlmLoopLinearWeight shared_up_proj;
    GlmLoopLinearWeight shared_down_proj;
    std::vector<GlmLoopExpertWeights> local_experts;

    bool has_packed_exl3_experts = false;
    uint8_t* exl3_exp_gate_trellis = nullptr;
    uint16_t* exl3_exp_gate_suh = nullptr;
    uint16_t* exl3_exp_gate_svh = nullptr;
    uint32_t exl3_exp_gate_bits = 0u;
    uint32_t exl3_exp_gate_stride = 0u;
    uint8_t* exl3_exp_up_trellis = nullptr;
    uint16_t* exl3_exp_up_suh = nullptr;
    uint16_t* exl3_exp_up_svh = nullptr;
    uint32_t exl3_exp_up_bits = 0u;
    uint32_t exl3_exp_up_stride = 0u;
    uint8_t* exl3_exp_down_trellis = nullptr;
    uint16_t* exl3_exp_down_suh = nullptr;
    uint16_t* exl3_exp_down_svh = nullptr;
    uint32_t exl3_exp_down_bits = 0u;
    uint32_t exl3_exp_down_stride = 0u;
};

/** Per-sequence KV and DSA indexer cache state across all effective slots. */
struct GlmLoopSlotState {
    std::vector<__nv_bfloat16*> kv_cache;
    std::vector<__nv_bfloat16*> idx_k_cache;
    int seq_len = 0;
};

/**
 * CUDA sm_121a TP=1/TP=2 inference engine for GlmLoopForConditionalGeneration (GLM-5.4).
 * Supports BF16, EXL3, FITQ 1.0, and FITQ 2.0 weights via WarpGrid's quant_skeleton.
 */
class GlmLoopModel : public ModelBackend {
public:
    GlmLoopConfig cfg;
    GlmLoopLayout layout;
    std::string model_dir;
    std::string quant_format = "bf16";

    int tp_rank = 0;
    int tp_size = 1;
    std::string tp_master;
    int local_heads = 64;
    int head_start = 0;
    int e_start = 0;
    int e_count = 256;
    int vocab_start_loc = 0;
    int vocab_count_loc = 154880;
    int max_chunk = 512;

    DsTpNcclComm tp_comm;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> gpu_allocs;

    __nv_bfloat16* embed_w = nullptr;
    uint8_t* fitq_embed_u8 = nullptr;
    uint16_t* fitq_embed_scale = nullptr;
    __nv_bfloat16* final_norm_w = nullptr;
    GlmLoopLinearWeight lm_head_w;

    std::vector<__nv_bfloat16*> loop_gate_w;
    std::vector<float> loop_gate_b;
    std::vector<GlmLoopLayerWeights> layers;
    std::vector<GlmLoopSlotState> slots;

    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;
    __nv_bfloat16* d_h = nullptr;
    __nv_bfloat16* d_norm = nullptr;
    __nv_bfloat16* d_cycle_input = nullptr;
    float* d_cycle_beta = nullptr;
    __nv_bfloat16* d_q_a = nullptr;
    __nv_bfloat16* d_q_a_norm = nullptr;
    __nv_bfloat16* d_q_b = nullptr;
    __nv_bfloat16* d_kv_a = nullptr;
    __nv_bfloat16* d_q_mla = nullptr;
    __nv_bfloat16* d_attn_lat = nullptr;
    __nv_bfloat16* d_attn_v = nullptr;
    __nv_bfloat16* d_attn_out = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float* d_idx_scores = nullptr;
    std::vector<int32_t*> d_slot_topk;

    __nv_bfloat16* d_mlp_gate = nullptr;
    __nv_bfloat16* d_mlp_up = nullptr;
    __nv_bfloat16* d_mlp_act = nullptr;
    __nv_bfloat16* d_mlp_out = nullptr;
    float* d_moe_accum = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_moe_ids = nullptr;
    float* d_moe_wts = nullptr;
    __nv_bfloat16* d_exp_in = nullptr;
    __nv_bfloat16* d_exp_gate = nullptr;
    __nv_bfloat16* d_exp_up = nullptr;
    __nv_bfloat16* d_exp_out = nullptr;

    float* d_logits_local = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;

    float* d_exl3_xh = nullptr;
    float* d_exl3_y_f32 = nullptr;
    float* d_exl3_moe_xh = nullptr;
    float* d_exl3_moe_act = nullptr;
    float* d_fitq_x_rot = nullptr;
    float* d_fitq_y_tilde = nullptr;

    __nv_bfloat16* d_tp_buf = nullptr;
    size_t tp_buf_elems = 0;

    bool is_fitq1_model = false;
    bool is_fitq2_model = false;
    bool is_exl3_model = false;
    bool all_moe_layers_graph_safe = true;
    fitq2::Fitq2Manifest fitq2_manifest;
    std::vector<cudaGraphExec_t> decode_graphs;
    std::vector<bool> decode_graph_warmed;

    GlmLoopModel() = default;
    ~GlmLoopModel() override;

    std::string arch_name() const override { return "glm_loop"; }
    void load(const std::string& model_path, int max_seq = 32768, int max_chunk_in = 512, int n_slots = 1) override;
    void reset_cache(int slot_id = 0) override;
    void run_tp_worker_loop();
    void shutdown_tp_workers();
    void abort_tp() { if (tp_size > 1) tp_comm.abort(); }

    int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) override;
    void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) override;
    void forward_batch_decode_greedy(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int32_t* h_out_tokens) override;
    void forward_batch_decode_logits(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, std::vector<float>& h_logits_flat);
    void forward_batch_decode_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
        const int* top_ks = nullptr, const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr);

    bool ssd_cache_enabled() const noexcept { return false; }
    bool ssd_only_snapshots() const noexcept { return false; }
    bool snapshots_include_dspark() const noexcept { return false; }
    bool supports_ragged_prefill() const noexcept { return false; }
    int inplace_prefix_max_truncate() const noexcept { return 0; }
    int dspark_swa_window() const noexcept { return 0; }
    int dspark_kv_capacity() const noexcept { return 0; }
    int prefill_mega_chunk_size() const noexcept { return max_chunk; }
    int vision_patch_size() const noexcept { return 14; }
    int vision_merge_size() const noexcept { return 2; }
    void set_common_prefix_pages(int) {}
    void set_next_forward_is_prefill(bool) {}
    void set_prefill_tail_remaining(int) {}
    bool spec_seed_history(int, const int32_t*, int) { return false; }
    void spec_seed_history(int, const std::vector<int32_t>&) {}
    int effective_batch_draft_k(int, int, bool = false) const noexcept { return 0; }
    ElasticDecodePolicy elastic_decode_policy() const {
        return elastic_policy_for(ElasticModelFamily::GenericGguf, false, false);
    }
    template <typename... Args> void prepare_slot_mrope(Args&&...) {}
    template <typename... Args> bool export_prefix_to_ssd(Args&&...) { return false; }
    template <typename... Args> bool import_prefix_from_ssd(Args&&...) { return false; }
    template <typename... Args> void forward_ragged_prefill_greedy(Args&&...) {}
    template <typename... Args> void rollback_conv_states_batch(Args&&...) {}
    using ModelBackend::draft_tokens;
    using ModelBackend::draft_tokens_batch;
    using ModelBackend::forward_batch_decode_sampled;
    using ModelBackend::forward_verify_sampled;
    using ModelBackend::forward_batch_verify_sampled;
    void draft_tokens(
        int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
        const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
        (void)anchor_pos;
        (void)slot_id;
        (void)sel_params;
        for (int i = 0; i < k; ++i) {
            if (h_out_drafts != nullptr) h_out_drafts[i] = anchor_tok;
            if (h_out_q != nullptr) h_out_q[i] = DraftTokenDist{};
        }
    }
    SpecVerifyResult forward_verify_sampled(
        const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p,
        std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
        int top_k = 0, const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists = nullptr,
        float min_p = 0.0f, const DryRepetitionTracker* dry_tracker = nullptr, int slot_id = 0) {
        (void)q_dists;
        SpecVerifyResult r{};
        if (T <= 0) return r;
        int32_t next_tok = 0;
        const std::mt19937* const rng_ptr = &rng;
        forward_batch_decode_sampled(
            h_tokens, &slot_id, &start_pos, 1,
            &temperature, &top_p, const_cast<std::mt19937* const*>(&rng_ptr),
            &think_tracker, &next_tok, &top_k, &min_p, &dry_tracker);
        r.accepted = 0;
        r.next_token = next_tok;
        return r;
    }
    void forward_batch_verify_sampled(
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L,
        const float* temps, const float* top_ps, std::mt19937* const* rngs,
        const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* h_out_results,
        const int* top_ks = nullptr,
        const std::vector<std::vector<std::pair<double, int32_t>>>* const* q_dists = nullptr,
        const float* min_ps = nullptr,
        const DryRepetitionTracker* const* dry_trackers = nullptr) {
        for (int b = 0; b < B; ++b) {
            h_out_results[b] = forward_verify_sampled(
                h_tokens + static_cast<size_t>(b) * L, L, h_positions[b],
                temps != nullptr ? temps[b] : 0.0f,
                top_ps != nullptr ? top_ps[b] : 1.0f,
                *rngs[b],
                think_trackers != nullptr ? think_trackers[b] : nullptr,
                top_ks != nullptr ? top_ks[b] : 0,
                q_dists != nullptr ? q_dists[b] : nullptr,
                min_ps != nullptr ? min_ps[b] : 0.0f,
                dry_trackers != nullptr ? dry_trackers[b] : nullptr,
                h_slots[b]);
        }
    }
    template <typename... Args> void draft_tokens_batch(Args&&...) {}

private:
    void* gpu_alloc(size_t bytes);
    void allocate_runtime_buffers();
    void load_from_safetensors(const std::string& model_path);
    void load_from_fitq1(const std::string& model_path);
    void load_from_fitq2(const std::string& model_path);

    GlmLoopLinearWeight upload_st_linear(
        const SafetensorsFile& st,
        const std::string& base_name,
        int total_rows,
        int total_cols,
        int row_start,
        int local_rows,
        int col_start,
        int local_cols);
    __nv_bfloat16* upload_st_bf16(
        const SafetensorsFile& st,
        const std::string& name,
        int row_start = 0,
        int row_count = -1,
        int row_cols = 0);
    float* upload_st_f32(
        const SafetensorsFile& st,
        const std::string& name,
        int row_start = 0,
        int row_count = -1);

    GlmLoopLinearWeight upload_fitq1_linear(
        FitqFile& ff,
        const std::string& base_name,
        int row_start,
        int local_rows,
        int col_start,
        int local_cols);
    __nv_bfloat16* upload_fitq1_bf16(FitqFile& ff, const std::string& name);

    GlmLoopLinearWeight upload_fitq2_linear(
        const SafetensorsFile& st,
        const std::string& base_name,
        int row_start,
        int local_rows,
        int col_start,
        int local_cols);
    __nv_bfloat16* upload_fitq2_bf16(
        const SafetensorsFile& st,
        const std::string& name,
        int row_start = 0,
        int row_count = -1,
        int row_cols = 0);

    void linear_proj(int T, const __nv_bfloat16* x, const GlmLoopLinearWeight& W, __nv_bfloat16* y);
    void linear_bf16_to_f32(int T, const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int N, int K);
    void allreduce_bf16(__nv_bfloat16* dev_buf, size_t count);
    void check_rdma_ok() const;
    void lm_head_proj(int T, const __nv_bfloat16* x, float* y_local);
    void run_forward_chunk(int T, int start_pos, int slot_id, bool need_full_logits, const int32_t* dev_pos = nullptr);
    void run_forward_decode_m1(int start_pos, int slot_id, bool need_full_logits);
    void execute_reset_cache_local(int slot_id);
    int32_t execute_forward_greedy_local(const int32_t* h_tokens, int T, int start_pos, int slot_id);
    void execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id);
    void bcast_tp_cmd(const DsTpStepCmd& cmd, const int32_t* tokens = nullptr, int n_toks = 0);
};

}
