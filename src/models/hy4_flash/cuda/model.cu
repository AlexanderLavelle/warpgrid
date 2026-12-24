#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/cuda/loader.cuh"
#include "models/hy4_flash/cuda/dfly.cuh"
#include "models/nemochonk/cuda/kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ink {

namespace {

enum Hy4ProfPhase : int {
    kProfEmbed = 0,
    kProfEngramLookup = 1,
    kProfEngramProj = 2,
    kProfEngramRdma = 3,
    kProfEngramGate = 4,
    kProfIhcNorm = 5,
    kProfAttnQkvProj = 6,
    kProfAttnMlaPrep = 7,
    kProfAttnIndexPool = 8,
    kProfAttnCore = 9,
    kProfAttnGateUnabsorb = 10,
    kProfAttnOProj = 11,
    kProfAttnRdma = 12,
    kProfDenseMlp = 13,
    kProfMoeRouterDown = 14,
    kProfMoeCtGu = 15,
    kProfMoeCtDn = 16,
    kProfMoeLatUp = 17,
    kProfMoeShared = 18,
    kProfMoeRdma = 19,
    kProfLmHead = 20,
    kProfNumPhases = 21
};

/** Returns true when env var `HY41_PROFILE=1` is enabled. */
inline bool hy4_profile_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("HY41_PROFILE");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

/** Async CUDA-event phase profiler for Hy4Flash forward chunks. */
struct Hy4AsyncProfiler {
    static constexpr int kMaxMarks = 1536;
    bool active = false;
    bool initialized = false;
    cudaStream_t st = nullptr;
    cudaEvent_t events[kMaxMarks]{};
    int phase_ids[kMaxMarks]{};
    int count = 0;
    double accum_decode_ms[kProfNumPhases]{};
    int decode_steps = 0;

    void begin(bool enable, cudaStream_t stream) {
        active = enable;
        st = stream;
        count = 0;
        if (!active) return;
        if (!initialized) {
            for (int i = 0; i < kMaxMarks; ++i) cudaEventCreate(&events[i]);
            initialized = true;
        }
        cudaEventRecord(events[0], st);
        count = 1;
    }

    void mark(Hy4ProfPhase phase) {
        if (!active || count >= kMaxMarks) return;
        phase_ids[count - 1] = static_cast<int>(phase);
        cudaEventRecord(events[count], st);
        ++count;
    }

    void finish(int T, int start_pos) {
        if (!active || count <= 1) return;
        cudaEventSynchronize(events[count - 1]);
        double ms[kProfNumPhases]{};
        for (int i = 0; i < count - 1; ++i) {
            float dt = 0.0f;
            cudaEventElapsedTime(&dt, events[i], events[i + 1]);
            ms[phase_ids[i]] += static_cast<double>(dt);
        }
        double total = 0.0;
        for (int p = 0; p < kProfNumPhases; ++p) total += ms[p];
        static const char* kNames[kProfNumPhases] = {
            "embed", "eg_lkp", "eg_proj", "eg_rdma", "eg_gate", "ihc_norm",
            "attn_qkv", "attn_prep", "attn_idx", "attn_core", "attn_unabs", "attn_o", "attn_rdma",
            "dense_mlp", "moe_rtr_dn", "moe_ct_gu", "moe_ct_dn", "moe_lat_up", "moe_sh", "moe_rdma", "lm_head"
        };
        if (T > 1) {
            fprintf(stderr, "[HY41_PROFILE prefill T=%d pos=%d total=%.2fms (%.1f tok/s)]", T, start_pos, total, (T * 1000.0) / std::max(total, 1e-6));
            for (int p = 0; p < kProfNumPhases; ++p) {
                if (ms[p] >= 0.05) fprintf(stderr, " %s=%.2f", kNames[p], ms[p]);
            }
            fprintf(stderr, "\n");
        } else {
            for (int p = 0; p < kProfNumPhases; ++p) accum_decode_ms[p] += ms[p];
            ++decode_steps;
            if (decode_steps >= 16) {
                double tot_avg = 0.0;
                for (int p = 0; p < kProfNumPhases; ++p) tot_avg += accum_decode_ms[p] / decode_steps;
                fprintf(stderr, "[HY41_PROFILE decode avg(%d) pos=%d total=%.2fms (%.2f tok/s)]", decode_steps, start_pos, tot_avg, 1000.0 / std::max(tot_avg, 1e-6));
                for (int p = 0; p < kProfNumPhases; ++p) {
                    const double v = accum_decode_ms[p] / decode_steps;
                    if (v >= 0.05) fprintf(stderr, " %s=%.2f", kNames[p], v);
                    accum_decode_ms[p] = 0.0;
                }
                fprintf(stderr, "\n");
                decode_steps = 0;
            }
        }
    }
};

static Hy4AsyncProfiler g_hy4_prof;

}

void Hy4FlashModel::linear_proj(int T, const __nv_bfloat16* x, const Hy4FlashLinearWeight& W, __nv_bfloat16* y) {
    if (W.is_fp8_b128()) {
        if (T >= 2 && T <= 8 && (W.cols & 15) == 0) {
            constexpr int kWarpsPerBlock = 4;
            const int blocks = (W.rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
            auto launch_fp8_batch = [&](auto tag) {
                constexpr int kT = decltype(tag)::value;
                hy4_cuda::hy4_fp8_b128_linear_bf16_batch_kernel<kT><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    x, W.fp8_w, W.fp8_scale, y, W.rows, W.cols, W.fp8_block_r, W.fp8_block_c);
            };
            switch (T) {
                case 2: launch_fp8_batch(std::integral_constant<int, 2>{}); return;
                case 3: launch_fp8_batch(std::integral_constant<int, 3>{}); return;
                case 4: launch_fp8_batch(std::integral_constant<int, 4>{}); return;
                case 5: launch_fp8_batch(std::integral_constant<int, 5>{}); return;
                case 6: launch_fp8_batch(std::integral_constant<int, 6>{}); return;
                case 7: launch_fp8_batch(std::integral_constant<int, 7>{}); return;
                case 8: launch_fp8_batch(std::integral_constant<int, 8>{}); return;
                default: break;
            }
        }
        const size_t n_w = static_cast<size_t>(W.rows) * static_cast<size_t>(W.cols);
        if (T > 8 && d_fp8_deq != nullptr && n_w <= fp8_deq_elems && (n_w & 3u) == 0u) {
            const size_t total4 = n_w >> 2;
            hy4_cuda::hy4_fp8_b128_dequant_bf16_kernel<<<(total4 + 255u) / 256u, 256, 0, stream>>>(
                W.fp8_w, W.fp8_scale, d_fp8_deq, W.rows, W.cols, W.fp8_block_r, W.fp8_block_c);
            const float alpha = 1.0f;
            const float beta = 0.0f;
            hy4_cublas_check(
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    W.rows, T, W.cols,
                    &alpha,
                    d_fp8_deq, CUDA_R_16BF, W.cols,
                    x, CUDA_R_16BF, W.cols,
                    &beta,
                    y, CUDA_R_16BF, W.rows,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "linear_proj_fp8_tc_gemm");
            return;
        }
        if (T == 1 && W.cols <= 1024 && (W.cols & 15) == 0) {
            constexpr int kWarpsPerBlock = 4;
            const dim3 grid((W.rows + kWarpsPerBlock - 1) / kWarpsPerBlock, 1);
            hy4_cuda::hy4_fp8_b128_linear_bf16_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                x, W.fp8_w, W.fp8_scale, y, 1, W.rows, W.cols, W.fp8_block_r, W.fp8_block_c);
            return;
        }
        constexpr int kWarpsPerBlock = 8;
        const dim3 grid((W.rows + kWarpsPerBlock - 1) / kWarpsPerBlock, T);
        hy4_cuda::hy4_fp8_b128_linear_bf16_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            x, W.fp8_w, W.fp8_scale, y, T, W.rows, W.cols, W.fp8_block_r, W.fp8_block_c);
        return;
    }
    if (W.is_fitq2_packed()) {
        cuda_fitq::launch_fitq2_packed_linear_bf16(
            x, W.fitq2_streams, W.fitq2_srow, W.fitq2_in_signs, W.fitq2_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, y, nullptr,
            static_cast<uint32_t>(T), static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols),
            W.fitq2_code_idx, W.fitq2_unit, W.fitq2_centre, W.fitq2_rot_in, W.fitq2_rot_out, stream);
        return;
    }
    if (W.is_fitq2_plain8()) {
        cuda_fitq::launch_fitq2_plain8_linear_bf16(
            x, W.fitq2_u8, W.fitq2_srow, W.fitq2_in_signs, W.fitq2_out_signs,
            d_fitq_x_rot, d_fitq_y_tilde, y, nullptr,
            static_cast<uint32_t>(T), static_cast<uint32_t>(W.rows), static_cast<uint32_t>(W.cols),
            W.fitq2_rot_in, W.fitq2_rot_out, stream);
        return;
    }
    if (T == 1 && (W.cols & 7) == 0) {
        constexpr int kWarpsPerBlock = 8;
        hy4_cuda::hy4_bf16_gemv_kernel<false><<<(W.rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
            x, W.bf16, y, W.rows, W.cols);
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    hy4_cublas_check(
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            W.rows, T, W.cols,
            &alpha,
            W.bf16, CUDA_R_16BF, W.cols,
            x, CUDA_R_16BF, W.cols,
            &beta,
            y, CUDA_R_16BF, W.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "linear_proj_bf16");
}

void Hy4FlashModel::linear_bf16_to_f32(int T, const __nv_bfloat16* x, const __nv_bfloat16* W, float* y, int N, int K) {
    if (T == 1 && (K & 7) == 0) {
        const int warps_per_block = (N <= 1024) ? 4 : 8;
        hy4_cuda::hy4_bf16_gemv_kernel<true><<<(N + warps_per_block - 1) / warps_per_block, warps_per_block * 32, 0, stream>>>(
            x, W, y, N, K);
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    hy4_cublas_check(
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, K,
            &alpha,
            W, CUDA_R_16BF, K,
            x, CUDA_R_16BF, K,
            &beta,
            y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
        "linear_bf16_to_f32");
}

void Hy4FlashModel::check_rdma_ok() const {
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size > 1 && tp_comm.rdma.active()) {
        if (tp_comm.rdma.faulted()) {
            throw std::runtime_error("Hy4Flash Direct ibverbs RDMA AllReduce transport fault");
        }
        uint32_t ab = 0u;
        hy4_cuda_check(cudaMemcpy(&ab, tp_comm.rdma.ctrl_abort_dev(), sizeof(uint32_t), cudaMemcpyDeviceToHost), "rdma_abort_chk");
        if (ab != 0u) {
            throw std::runtime_error("Hy4Flash Direct ibverbs RDMA AllReduce aborted/timed out");
        }
    }
#endif
}

void Hy4FlashModel::allreduce_bf16(__nv_bfloat16* dev_buf, size_t count) {
    if (tp_size <= 1 || count == 0u) return;
#ifdef WARPGRID_USE_IBVERBS
    if (tp_comm.rdma.active() && count <= static_cast<size_t>(tp_comm.rdma.max_elems())) {
        if (tp_comm.rdma.faulted()) {
            throw std::runtime_error("Hy4Flash Direct ibverbs RDMA AllReduce transport fault");
        }
        uint16_t* p = reinterpret_cast<uint16_t*>(dev_buf);
        launch_nemochonk_rdma_send_bf16_signal(
            p, tp_comm.rdma.send_dev(), static_cast<uint32_t>(count),
            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
            tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_elems_dev(), tp_comm.rdma.ctrl_doorbell_dev(), stream);
        launch_nemochonk_rdma_wait_add_bf16(
            tp_comm.rdma.send_dev(), tp_comm.rdma.recv_dev(), p, static_cast<uint32_t>(count),
            DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
            tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_done_dev(), tp_comm.rdma.ctrl_abort_dev(), stream);
        return;
    }
#endif
    tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(dev_buf), count, stream);
}

void Hy4FlashModel::lm_head_proj(int T, const __nv_bfloat16* x, float* y_local) {
    const __nv_bfloat16* last_x = x + static_cast<size_t>(T - 1) * cfg.hidden_size;
    if (lm_head_w.bf16 != nullptr) {
        linear_bf16_to_f32(1, last_x, lm_head_w.bf16, y_local, vocab_count_loc, cfg.hidden_size);
        return;
    }
    if (lm_head_w.is_fp8_b128()) {
        const size_t n_w = static_cast<size_t>(lm_head_w.rows) * static_cast<size_t>(lm_head_w.cols);
        if (d_fp8_deq != nullptr && n_w <= fp8_deq_elems && (n_w & 3u) == 0u) {
            const size_t total4 = n_w >> 2;
            hy4_cuda::hy4_fp8_b128_dequant_bf16_kernel<<<(total4 + 255u) / 256u, 256, 0, stream>>>(
                lm_head_w.fp8_w, lm_head_w.fp8_scale, d_fp8_deq, lm_head_w.rows, lm_head_w.cols,
                lm_head_w.fp8_block_r, lm_head_w.fp8_block_c);
            linear_bf16_to_f32(1, last_x, d_fp8_deq, y_local, vocab_count_loc, cfg.hidden_size);
            return;
        }
    }
    throw std::runtime_error("Hy4Flash: unsupported lm_head weight format");
}

void Hy4FlashModel::run_forward_chunk(
    const int32_t* h_tokens, int T, int start_pos, int slot_id,
    bool need_full_logits, const int32_t* d_pos_ptr, bool all_pos_logits) {
    if (T <= 0) return;
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("Hy4Flash invalid slot_id");
    auto& slot = slots[static_cast<size_t>(slot_id)];
    if (start_pos + T > max_seq_len) throw std::runtime_error("Hy4Flash sequence length exceeds max_seq_len");

    if (d_pos_ptr == nullptr) {
        if (static_cast<int>(slot.token_history.size()) < start_pos + T) {
            slot.token_history.resize(static_cast<size_t>(start_pos + T), cfg.engram_pad_id);
        }
        for (int i = 0; i < T; ++i) slot.token_history[static_cast<size_t>(start_pos + i)] = h_tokens[i];
    }

    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int qk_nope = cfg.qk_nope_head_dim;
    const int rope_dim = cfg.qk_rope_head_dim;
    const int v_dim = cfg.v_head_dim;
    const int kv_rank = cfg.kv_lora_rank;
    const int total_eg_heads = cfg.engram_total_heads();

    const bool prof_on = hy4_profile_enabled() && (tp_rank == 0) && (d_pos_ptr == nullptr);
    g_hy4_prof.begin(prof_on, stream);

    if (d_pos_ptr == nullptr) {
        hy4_cuda_check(cudaMemcpyAsync(d_tokens, h_tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "toks_h2d");
    }
    {
        const dim3 grid((H + 255) / 256, T);
        hy4_cuda::hy4_embed_ihc_kernel<<<grid, 256, 0, stream>>>(d_tokens, embed_w, d_hc_res, T, hc, H, cfg.vocab_size);
    }
    g_hy4_prof.mark(kProfEmbed);

    const int eg_hist_start = std::max(0, start_pos - (cfg.engram_max_ngram_size - 1));
    const int eg_win_len = (start_pos + T) - eg_hist_start;
    const int eg_win_off = start_pos - eg_hist_start;
    std::vector<int32_t> h_eg_win;
    std::vector<int32_t> h_eg_hashes;
    int eg_ord = 0;

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[static_cast<size_t>(l)];

        if (lw.engram.present && engram_enabled) {
            const auto& eg = lw.engram;
            const int32_t* hashes_dev = d_engram_hashes;
            if (d_pos_ptr != nullptr) {
                hashes_dev = d_engram_hashes_all + static_cast<size_t>(eg_ord) * static_cast<size_t>(T) * total_eg_heads;
            } else {
                h_eg_win.resize(static_cast<size_t>(eg_win_len) * total_eg_heads);
                hy4_flash_ref::compute_engram_hashes_seq(
                    slot.token_history.data() + eg_hist_start, eg_win_len,
                    engram_token_map.data(), static_cast<int>(engram_token_map.size()),
                    engram_pad_mapped, cfg.engram_pad_id,
                    eg.multipliers.data(), eg.primes.data(), eg.offsets.data(),
                    cfg.engram_max_ngram_size, cfg.engram_n_head_per_ngram,
                    h_eg_win.data());
                h_eg_hashes.assign(
                    h_eg_win.begin() + static_cast<ptrdiff_t>(eg_win_off) * total_eg_heads,
                    h_eg_win.end());
                hy4_cuda_check(
                    cudaMemcpyAsync(d_engram_hashes, h_eg_hashes.data(), h_eg_hashes.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                    "eg_hash_h2d");
            }
            ++eg_ord;

            const dim3 lgrid(eg.local_heads, T);
            hy4_cuda::hy4_engram_lookup_norm_kernel<<<lgrid, 96, 0, stream>>>(
                hashes_dev, eg.table_dev_ptr, eg.table_scale_dev, eg.lookup_norm_w, d_engram_x,
                T, total_eg_heads, eg.head_start, eg.local_heads, eg.vocab_start, eg.vocab_end,
                eg.head_dim, eg.fp8_table, cfg.rms_norm_eps);
            g_hy4_prof.mark(kProfEngramLookup);

            const int local_cols = eg.local_heads * eg.head_dim;
            const int n_proj_rows = (hc + 1) * H;
            if (T == 1 && (local_cols & 7) == 0) {
                constexpr int kWarpsPerBlock = 8;
                hy4_cuda::hy4_bf16_gemv_kernel<false><<<(n_proj_rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
                    d_engram_x, eg.proj_w, d_engram_proj, n_proj_rows, local_cols);
            } else {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                hy4_cublas_check(
                    cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        n_proj_rows, T, local_cols,
                        &alpha,
                        eg.proj_w, CUDA_R_16BF, local_cols,
                        d_engram_x, CUDA_R_16BF, local_cols,
                        &beta,
                        d_engram_proj, CUDA_R_16BF, n_proj_rows,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "engram_proj");
            }
            g_hy4_prof.mark(kProfEngramProj);
            allreduce_bf16(d_engram_proj, static_cast<size_t>(T) * n_proj_rows);
            g_hy4_prof.mark(kProfEngramRdma);

            if (T == 1 && (H & 7) == 0 && (H >> 3) <= 1024) {
                const int blk = (((H >> 3) + 31) / 32) * 32;
                hy4_cuda::hy4_engram_gate_add_t1_kernel<<<1, blk, 0, stream>>>(
                    d_engram_proj, eg.proj_b, eg.key_norm_w, eg.query_norm_w, eg.unified_pre_gamma,
                    eg.hc_scales, d_hc_res, hc, H, cfg.rms_norm_eps);
            } else {
                hy4_cuda::hy4_engram_gate_add_kernel<<<T, 256, 0, stream>>>(
                    d_engram_proj, eg.proj_b, eg.key_norm_w, eg.query_norm_w, eg.unified_pre_gamma,
                    eg.hc_scales, d_hc_res, T, hc, H, cfg.rms_norm_eps);
            }
            g_hy4_prof.mark(kProfEngramGate);
        }

        if (T >= 1 && T <= 8 && hc == 4 && (H & 7) == 0 && (H >> 3) <= 1024) {
            const int n_blk = (((hc * H) >> 3) + 31) / 32;
            const int blk = (((H >> 3) + 31) / 32) * 32;
            hy4_cuda::hy4_ihc_pre_reduce_t1_kernel<<<dim3(n_blk, T), 128, 0, stream>>>(
                d_hc_res, lw.hc_attn.hc_fn, d_ihc_partial, hc, H);
            hy4_cuda::hy4_ihc_pre_apply_norm_t1_kernel<<<T, blk, 0, stream>>>(
                d_hc_res, d_ihc_partial, n_blk, lw.hc_attn.hc_scale, lw.hc_attn.hc_base,
                lw.input_layernorm, d_norm, d_hc_post, hc, H, cfg.hc_magnitude, cfg.hc_eps, cfg.rms_norm_eps);
        } else {
            hy4_cuda::hy4_ihc_pre_kernel<<<T, 256, 0, stream>>>(
                d_hc_res, lw.hc_attn.hc_fn, lw.hc_attn.hc_scale, lw.hc_attn.hc_base,
                d_h, d_hc_post, T, hc, H, cfg.hc_magnitude, cfg.hc_eps, cfg.rms_norm_eps);
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                d_h, lw.input_layernorm, d_norm, T, H, cfg.rms_norm_eps);
        }
        g_hy4_prof.mark(kProfIhcNorm);

        bool fused_idx_k = false;
        if (T == 1 && lw.q_a_proj.bf16 != nullptr && lw.kv_a_proj_with_mqa.bf16 != nullptr && (H & 7) == 0) {
            constexpr int kWarpsPerBlock = 8;
            const bool do_idx = (!lw.is_swa && cfg.use_compressed_indexer && lw.idx_token_k_proj.bf16 != nullptr);
            const int n_c = do_idx ? lw.idx_token_k_proj.rows : 0;
            const int n_tot = lw.q_a_proj.rows + lw.kv_a_proj_with_mqa.rows + n_c;
            hy4_cuda::hy4_bf16_dual_gemv_t1_kernel<<<(n_tot + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
                d_norm, lw.q_a_proj.bf16, d_q_a, lw.q_a_proj.rows,
                lw.kv_a_proj_with_mqa.bf16, d_kv_a, lw.kv_a_proj_with_mqa.rows,
                do_idx ? lw.idx_token_k_proj.bf16 : nullptr, do_idx ? d_idx_k : nullptr, n_c, H);
            fused_idx_k = do_idx;
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<1, 256, 0, stream>>>(
                d_q_a, lw.q_a_layernorm, d_q_a_norm, 1, cfg.q_lora_rank, cfg.rms_norm_eps);
            linear_proj(1, d_q_a_norm, lw.q_b_proj, d_q_b);
        } else {
            linear_proj(T, d_norm, lw.q_a_proj, d_q_a);
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                d_q_a, lw.q_a_layernorm, d_q_a_norm, T, cfg.q_lora_rank, cfg.rms_norm_eps);
            linear_proj(T, d_q_a_norm, lw.q_b_proj, d_q_b);
            linear_proj(T, d_norm, lw.kv_a_proj_with_mqa, d_kv_a);
        }
        g_hy4_prof.mark(kProfAttnQkvProj);

        const float rope_theta = cfg.rope_theta_for_layer(l);
        const bool rope_interleaved = cfg.mrope_interleaved;
        hy4_cuda::hy4_mla_prep_kv_rope_kernel<<<T, 256, 0, stream>>>(
            d_kv_a, lw.kv_a_layernorm, slot.kv_cache[static_cast<size_t>(l)],
            T, start_pos, d_pos_ptr, kv_rank, rope_dim, rope_theta, cfg.rms_norm_eps, rope_interleaved);

        if (T == 1 && kv_rank == 512 && rope_dim == 64) {
            const dim3 agrid(2, lw.local_heads);
            hy4_cuda::hy4_mla_absorb_q_rope_t1_kernel<<<agrid, 128, 0, stream>>>(
                d_q_b, lw.kv_b_proj, d_q_mla, lw.local_heads, start_pos, d_pos_ptr,
                qk_nope, rope_dim, v_dim, kv_rank, rope_theta, rope_interleaved);
        } else if (T > 1) {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const int qk_dim = qk_nope + rope_dim;
            const int kv_stride = kv_rank + rope_dim;
            const long long stride_a = static_cast<long long>(qk_nope + v_dim) * kv_rank;
            hy4_cublas_check(
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                    kv_rank, T, qk_nope,
                    &alpha,
                    lw.kv_b_proj, CUDA_R_16BF, kv_rank, stride_a,
                    d_q_b, CUDA_R_16BF, lw.local_heads * qk_dim, static_cast<long long>(qk_dim),
                    &beta,
                    d_q_mla, CUDA_R_16BF, lw.local_heads * kv_stride, static_cast<long long>(kv_stride),
                    lw.local_heads,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "mla_absorb_q_batched");
            const dim3 rgrid(lw.local_heads, T);
            hy4_cuda::hy4_mla_q_rope_write_kernel<<<rgrid, 32, 0, stream>>>(
                d_q_b, d_q_mla, T, lw.local_heads, start_pos, d_pos_ptr, qk_nope, rope_dim, kv_rank, rope_theta, rope_interleaved);
        } else if (T >= 2 && T <= 8) {
            const dim3 agrid((kv_rank + 127) / 128, lw.local_heads, 1);
            const size_t smem_a = static_cast<size_t>(T) * qk_nope * sizeof(float);
            auto launch_abs = [&](auto tag) {
                constexpr int kT = decltype(tag)::value;
                hy4_cuda::hy4_mla_absorb_q_batch_kernel<kT><<<agrid, 128, smem_a, stream>>>(
                    d_q_b, lw.kv_b_proj, d_q_mla, lw.local_heads, qk_nope, rope_dim, v_dim, kv_rank);
            };
            switch (T) {
                case 2: launch_abs(std::integral_constant<int, 2>{}); break;
                case 3: launch_abs(std::integral_constant<int, 3>{}); break;
                case 4: launch_abs(std::integral_constant<int, 4>{}); break;
                case 5: launch_abs(std::integral_constant<int, 5>{}); break;
                case 6: launch_abs(std::integral_constant<int, 6>{}); break;
                case 7: launch_abs(std::integral_constant<int, 7>{}); break;
                case 8: launch_abs(std::integral_constant<int, 8>{}); break;
                default: break;
            }
            const dim3 rgrid(lw.local_heads, T);
            hy4_cuda::hy4_mla_q_rope_write_kernel<<<rgrid, 32, 0, stream>>>(
                d_q_b, d_q_mla, T, lw.local_heads, start_pos, d_pos_ptr, qk_nope, rope_dim, kv_rank, rope_theta, rope_interleaved);
        } else {
            const dim3 agrid((kv_rank + 127) / 128, lw.local_heads, T);
            hy4_cuda::hy4_mla_absorb_q_kernel<<<agrid, 128, 0, stream>>>(
                d_q_b, lw.kv_b_proj, d_q_mla, T, lw.local_heads, qk_nope, rope_dim, v_dim, kv_rank);
            const dim3 rgrid(lw.local_heads, T);
            hy4_cuda::hy4_mla_q_rope_write_kernel<<<rgrid, 32, 0, stream>>>(
                d_q_b, d_q_mla, T, lw.local_heads, start_pos, d_pos_ptr, qk_nope, rope_dim, kv_rank, rope_theta, rope_interleaved);
        }
        g_hy4_prof.mark(kProfAttnMlaPrep);

        const int32_t* sparse_ptr = nullptr;
        int sparse_k = 0;
        if (!lw.is_swa && cfg.use_compressed_indexer && lw.idx_token_k_proj.is_valid()) {
            const int D_idx = cfg.compressed_indexer_head_dim;
            const int R = cfg.compressed_indexer_compress_ratio;
            if (!fused_idx_k) linear_proj(T, d_norm, lw.idx_token_k_proj, d_idx_k);
            hy4_cuda::hy4_indexpool_token_k_kernel<<<T, 128, 0, stream>>>(
                d_idx_k, lw.idx_token_k_norm, slot.idx_token_k_cache[static_cast<size_t>(l)],
                T, start_pos, d_pos_ptr, D_idx, cfg.rms_norm_eps);
            if (d_pos_ptr == nullptr) {
                const int g_start = start_pos / R;
                const int g_end = (start_pos + T) / R;
                if (g_end > g_start) {
                    hy4_cuda::hy4_indexpool_gated_pool_kernel<<<g_end - g_start, D_idx, 0, stream>>>(
                        slot.idx_token_k_cache[static_cast<size_t>(l)],
                        lw.idx_kv_proj, lw.idx_kg_proj, lw.idx_ape, lw.idx_key_norm,
                        slot.idx_pool_k_cache[static_cast<size_t>(l)],
                        g_start, g_end - g_start, R, D_idx, cfg.rms_norm_eps);
                }
                if (start_pos + T > cfg.compressed_indexer_candidate_topk) {
                    linear_proj(T, d_q_a_norm, lw.idx_q_proj, d_idx_q);
                    linear_proj(T, d_norm, lw.idx_head_w_proj, d_idx_w);
                    const int max_groups = (max_seq_len + R - 1) / R;
                    hy4_cuda::hy4_indexpool_score_topk_kernel<<<T, 256, 0, stream>>>(
                        d_idx_q, d_idx_w, slot.idx_pool_k_cache[static_cast<size_t>(l)],
                        d_idx_scores, d_idx_topk, T, start_pos,
                        cfg.compressed_indexer_num_attention_heads, D_idx, R,
                        cfg.compressed_indexer_group_topk, cfg.compressed_indexer_candidate_topk, max_groups);
                    sparse_ptr = d_idx_topk;
                    sparse_k = cfg.compressed_indexer_candidate_topk;
                }
            }
            g_hy4_prof.mark(kProfAttnIndexPool);
        }

        if (dfly_active()) {
            const int n_dfly = dfly.cfg.num_hidden_layers;
            for (int di = 0; di < n_dfly; ++di) {
                if (dfly.cfg.target_index_layers[static_cast<size_t>(di)] != l) continue;
                if (sparse_ptr != nullptr && sparse_k > 0) {
                    const int copy_k = std::min(sparse_k, dfly.cfg.target_index_topk);
                    slot.dfly_target_topk_len[static_cast<size_t>(di)] = copy_k;
                    if (all_pos_logits && T <= dfly.max_verify_l) {
                        for (int ti = 0; ti < T; ++ti) {
                            hy4_cuda_check(
                                cudaMemcpyAsync(
                                    slot.dfly_verify_topk_scratch[static_cast<size_t>(di)] +
                                        static_cast<size_t>(ti) * dfly.cfg.target_index_topk,
                                    sparse_ptr + static_cast<size_t>(ti) * sparse_k,
                                    static_cast<size_t>(copy_k) * sizeof(int32_t),
                                    cudaMemcpyDeviceToDevice, stream),
                                "dfly_cap_vtopk");
                        }
                    } else {
                        hy4_cuda_check(
                            cudaMemcpyAsync(
                                slot.dfly_target_topk[static_cast<size_t>(di)],
                                sparse_ptr + static_cast<size_t>(T - 1) * sparse_k,
                                static_cast<size_t>(copy_k) * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, stream),
                            "dfly_cap_topk");
                    }
                } else {
                    slot.dfly_target_topk_len[static_cast<size_t>(di)] = 0;
                }
            }
        }

        {
            const int sw = lw.is_swa ? cfg.sliding_window : 0;
            const int kv_len = start_pos + T;
            const size_t score_elems = static_cast<size_t>(lw.local_heads) * static_cast<size_t>(T) * static_cast<size_t>(kv_len);
            if (T == 1 && kv_rank == 512 && rope_dim == 64) {
                hy4_cuda::hy4_mla_attn_decode_t1_kernel<<<lw.local_heads, 256, 0, stream>>>(
                    d_q_mla, slot.kv_cache[static_cast<size_t>(l)], lw.learnable_sink,
                    sparse_ptr, d_attn_lat, lw.local_heads, start_pos, d_pos_ptr,
                    sw, sparse_k, cfg.attention_softmax_scale(l));
            } else if (T > 1 && sparse_ptr == nullptr && d_pos_ptr == nullptr &&
                       score_elems <= attn_scores_elems && score_elems <= fp8_deq_elems) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                const int kv_stride = kv_rank + rope_dim;
                hy4_cublas_check(
                    cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        kv_len, T, kv_stride,
                        &alpha,
                        slot.kv_cache[static_cast<size_t>(l)], CUDA_R_16BF, kv_stride, 0,
                        d_q_mla, CUDA_R_16BF, lw.local_heads * kv_stride, static_cast<long long>(kv_stride),
                        &beta,
                        d_attn_scores_f32, CUDA_R_32F, kv_len, static_cast<long long>(T) * kv_len,
                        lw.local_heads,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "mla_prefill_qk");
                const dim3 smgrid(T, lw.local_heads);
                hy4_cuda::hy4_mla_prefill_softmax_kernel<<<smgrid, 256, 0, stream>>>(
                    d_attn_scores_f32, lw.learnable_sink, d_fp8_deq,
                    lw.local_heads, T, start_pos, kv_len, sw, cfg.attention_softmax_scale(l));
                hy4_cublas_check(
                    cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        kv_rank, T, kv_len,
                        &alpha,
                        slot.kv_cache[static_cast<size_t>(l)], CUDA_R_16BF, kv_stride, 0,
                        d_fp8_deq, CUDA_R_16BF, kv_len, static_cast<long long>(T) * kv_len,
                        &beta,
                        d_attn_lat, CUDA_R_16BF, lw.local_heads * kv_rank, static_cast<long long>(kv_rank),
                        lw.local_heads,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "mla_prefill_pv");
            } else if (T >= 2 && T <= 8 && sparse_ptr == nullptr && kv_rank <= 512 && (kv_rank + rope_dim) <= 768) {
                const size_t smem_q = static_cast<size_t>(T) * (kv_rank + rope_dim) * sizeof(__nv_bfloat16);
                auto launch_attn = [&](auto tag) {
                    constexpr int kT = decltype(tag)::value;
                    hy4_cuda::hy4_mla_attn_batch_kernel<kT><<<lw.local_heads, 256, smem_q, stream>>>(
                        d_q_mla, slot.kv_cache[static_cast<size_t>(l)], lw.learnable_sink,
                        d_attn_lat, lw.local_heads, start_pos, d_pos_ptr,
                        kv_rank, rope_dim, sw, cfg.attention_softmax_scale(l));
                };
                switch (T) {
                    case 2: launch_attn(std::integral_constant<int, 2>{}); break;
                    case 3: launch_attn(std::integral_constant<int, 3>{}); break;
                    case 4: launch_attn(std::integral_constant<int, 4>{}); break;
                    case 5: launch_attn(std::integral_constant<int, 5>{}); break;
                    case 6: launch_attn(std::integral_constant<int, 6>{}); break;
                    case 7: launch_attn(std::integral_constant<int, 7>{}); break;
                    case 8: launch_attn(std::integral_constant<int, 8>{}); break;
                    default: break;
                }
            } else {
                const dim3 atgrid(lw.local_heads, T);
                hy4_cuda::hy4_mla_attn_kernel<<<atgrid, 256, 0, stream>>>(
                    d_q_mla, slot.kv_cache[static_cast<size_t>(l)], lw.learnable_sink,
                    sparse_ptr, d_attn_lat, T, lw.local_heads, start_pos, d_pos_ptr,
                    kv_rank, rope_dim, sw, sparse_k, cfg.attention_softmax_scale(l));
            }
        }
        g_hy4_prof.mark(kProfAttnCore);

        if (cfg.gated_mla && lw.linear_gate.is_valid()) {
            linear_proj(T, d_norm, lw.linear_gate, d_attn_gate);
        }
        if (T >= 2 && T <= 8 && (kv_rank & 7) == 0) {
            constexpr int kWarpsPerBlock = 8;
            const dim3 ugrid((v_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, lw.local_heads, 1);
            const size_t smem = static_cast<size_t>(T) * kv_rank * sizeof(__nv_bfloat16);
            const __nv_bfloat16* gate_ptr = (cfg.gated_mla && lw.linear_gate.is_valid()) ? d_attn_gate : nullptr;
            auto launch_unabs = [&](auto tag) {
                constexpr int kT = decltype(tag)::value;
                hy4_cuda::hy4_mla_unabsorb_v_gate_batch_kernel<kT><<<ugrid, kWarpsPerBlock * 32, smem, stream>>>(
                    d_attn_lat, lw.kv_b_proj, gate_ptr, d_attn_v, lw.local_heads, qk_nope, v_dim, kv_rank);
            };
            switch (T) {
                case 2: launch_unabs(std::integral_constant<int, 2>{}); break;
                case 3: launch_unabs(std::integral_constant<int, 3>{}); break;
                case 4: launch_unabs(std::integral_constant<int, 4>{}); break;
                case 5: launch_unabs(std::integral_constant<int, 5>{}); break;
                case 6: launch_unabs(std::integral_constant<int, 6>{}); break;
                case 7: launch_unabs(std::integral_constant<int, 7>{}); break;
                case 8: launch_unabs(std::integral_constant<int, 8>{}); break;
                default: break;
            }
        } else if (T > 8) {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const long long stride_a = static_cast<long long>(qk_nope + v_dim) * kv_rank;
            hy4_cublas_check(
                cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    v_dim, T, kv_rank,
                    &alpha,
                    lw.kv_b_proj + static_cast<size_t>(qk_nope) * kv_rank, CUDA_R_16BF, kv_rank, stride_a,
                    d_attn_lat, CUDA_R_16BF, lw.local_heads * kv_rank, static_cast<long long>(kv_rank),
                    &beta,
                    d_attn_v, CUDA_R_16BF, lw.local_heads * v_dim, static_cast<long long>(v_dim),
                    lw.local_heads,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "mla_unabsorb_v_batched");
            if (cfg.gated_mla && lw.linear_gate.is_valid()) {
                const size_t n_v = static_cast<size_t>(T) * lw.local_heads * v_dim;
                hy4_cuda::hy4_mul_sigmoid_inplace_bf16_kernel<<<(n_v + 255u) / 256u, 256, 0, stream>>>(
                    d_attn_v, d_attn_gate, n_v);
            }
        } else {
            constexpr int kWarpsPerBlock = 8;
            const dim3 ugrid((v_dim + kWarpsPerBlock - 1) / kWarpsPerBlock, lw.local_heads, T);
            hy4_cuda::hy4_mla_unabsorb_v_gate_kernel<<<ugrid, kWarpsPerBlock * 32, 0, stream>>>(
                d_attn_lat, lw.kv_b_proj,
                (cfg.gated_mla && lw.linear_gate.is_valid()) ? d_attn_gate : nullptr,
                d_attn_v, T, lw.local_heads, qk_nope, v_dim, kv_rank);
        }
        g_hy4_prof.mark(kProfAttnGateUnabsorb);

        linear_proj(T, d_attn_v, lw.o_proj, d_attn_out);
        g_hy4_prof.mark(kProfAttnOProj);
        allreduce_bf16(d_attn_out, static_cast<size_t>(T) * H);
        g_hy4_prof.mark(kProfAttnRdma);
        if (T >= 1 && T <= 8 && (H & 7) == 0 && (H >> 3) <= 1024) {
            const int blk = (((H >> 3) + 31) / 32) * 32;
            hy4_cuda::hy4_rmsnorm_ihc_post_t1_kernel<<<T, blk, 0, stream>>>(
                d_attn_out, lw.post_proj_norm, d_hc_post, d_hc_res, hc, H, cfg.rms_norm_eps);
        } else {
            if (lw.post_proj_norm != nullptr) {
                hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                    d_attn_out, lw.post_proj_norm, d_attn_out, T, H, cfg.rms_norm_eps);
            }
            const dim3 pgrid((H + 255) / 256, T);
            hy4_cuda::hy4_ihc_post_kernel<<<pgrid, 256, 0, stream>>>(d_attn_out, d_hc_post, d_hc_res, T, hc, H);
        }

        if (T >= 1 && T <= 8 && hc == 4 && (H & 7) == 0 && (H >> 3) <= 1024) {
            const int n_blk = (((hc * H) >> 3) + 31) / 32;
            const int blk = (((H >> 3) + 31) / 32) * 32;
            hy4_cuda::hy4_ihc_pre_reduce_t1_kernel<<<dim3(n_blk, T), 128, 0, stream>>>(
                d_hc_res, lw.hc_mlp.hc_fn, d_ihc_partial, hc, H);
            hy4_cuda::hy4_ihc_pre_apply_norm_t1_kernel<<<T, blk, 0, stream>>>(
                d_hc_res, d_ihc_partial, n_blk, lw.hc_mlp.hc_scale, lw.hc_mlp.hc_base,
                lw.post_attention_layernorm, d_norm, d_hc_post, hc, H, cfg.hc_magnitude, cfg.hc_eps, cfg.rms_norm_eps);
        } else {
            hy4_cuda::hy4_ihc_pre_kernel<<<T, 256, 0, stream>>>(
                d_hc_res, lw.hc_mlp.hc_fn, lw.hc_mlp.hc_scale, lw.hc_mlp.hc_base,
                d_h, d_hc_post, T, hc, H, cfg.hc_magnitude, cfg.hc_eps, cfg.rms_norm_eps);
            hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                d_h, lw.post_attention_layernorm, d_norm, T, H, cfg.rms_norm_eps);
        }
        g_hy4_prof.mark(kProfIhcNorm);

        if (lw.is_dense) {
            const int inter_loc = cfg.intermediate_size / tp_size;
            if (T == 1 && lw.dense_gate_proj.is_fp8_b128() && lw.dense_up_proj.is_fp8_b128() && (H & 15) == 0) {
                constexpr int kWarpsPerBlock = 4;
                hy4_cuda::hy4_fp8_b128_gate_up_swiglu_t1_kernel<<<(inter_loc + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
                    d_norm, lw.dense_gate_proj.fp8_w, lw.dense_gate_proj.fp8_scale,
                    lw.dense_up_proj.fp8_w, lw.dense_up_proj.fp8_scale, d_mlp_act,
                    inter_loc, H, lw.dense_gate_proj.fp8_block_r, lw.dense_gate_proj.fp8_block_c);
            } else {
                linear_proj(T, d_norm, lw.dense_gate_proj, d_mlp_gate);
                linear_proj(T, d_norm, lw.dense_up_proj, d_mlp_up);
                const size_t n_act = static_cast<size_t>(T) * inter_loc;
                hy4_cuda::hy4_swiglu_bf16_kernel<<<(n_act + 255) / 256, 256, 0, stream>>>(
                    d_mlp_gate, d_mlp_up, d_mlp_act, n_act, 0.0f);
            }
            linear_proj(T, d_mlp_act, lw.dense_down_proj, d_mlp_out);
            allreduce_bf16(d_mlp_out, static_cast<size_t>(T) * H);
            if (lw.post_fc2_norm != nullptr) {
                hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                    d_mlp_out, lw.post_fc2_norm, d_mlp_out, T, H, cfg.rms_norm_eps);
            }
            g_hy4_prof.mark(kProfDenseMlp);
        } else {
            const int d_lat = cfg.routed_expert_hidden_size;
            const int d_inter = cfg.moe_intermediate_size;
            if (T == 1 && lw.routed_down_proj.bf16 != nullptr && (H & 7) == 0) {
                constexpr int kWarpsPerBlock = 8;
                const int n_tot = cfg.n_routed_experts + lw.routed_down_proj.rows;
                hy4_cuda::hy4_bf16_router_and_down_t1_kernel<<<(n_tot + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
                    d_norm, lw.moe_gate_w, d_router_logits, cfg.n_routed_experts,
                    lw.routed_down_proj.bf16, d_lat_in, lw.routed_down_proj.rows, H);
                if (cfg.n_routed_experts <= 1024) {
                    hy4_cuda::hy4_latent_moe_route_fast_kernel<<<1, 256, 0, stream>>>(
                        d_router_logits, lw.moe_e_score_bias, d_moe_ids, d_moe_wts,
                        d_lat_accum, d_lat, 1, cfg.n_routed_experts, cfg.num_experts_per_tok,
                        cfg.routed_scaling_factor, cfg.norm_topk_prob);
                } else {
                    const size_t smem = static_cast<size_t>(2 * cfg.n_routed_experts) * sizeof(float);
                    hy4_cuda::hy4_latent_moe_route_kernel<<<1, 256, smem, stream>>>(
                        d_router_logits, lw.moe_e_score_bias, d_moe_ids, d_moe_wts,
                        1, cfg.n_routed_experts, cfg.num_experts_per_tok,
                        cfg.routed_scaling_factor, cfg.norm_topk_prob);
                    hy4_cuda_check(cudaMemsetAsync(d_lat_accum, 0, static_cast<size_t>(d_lat) * sizeof(float), stream), "lat_zero");
                }
            } else {
                linear_bf16_to_f32(T, d_norm, lw.moe_gate_w, d_router_logits, cfg.n_routed_experts, H);
                if (cfg.n_routed_experts <= 1024) {
                    hy4_cuda::hy4_latent_moe_route_fast_kernel<<<T, 256, 0, stream>>>(
                        d_router_logits, lw.moe_e_score_bias, d_moe_ids, d_moe_wts,
                        (T == 1) ? d_lat_accum : nullptr, d_lat,
                        T, cfg.n_routed_experts, cfg.num_experts_per_tok,
                        cfg.routed_scaling_factor, cfg.norm_topk_prob);
                    if (T > 1) {
                        hy4_cuda_check(cudaMemsetAsync(d_lat_accum, 0, static_cast<size_t>(T) * d_lat * sizeof(float), stream), "lat_zero");
                    }
                } else {
                    const size_t smem = static_cast<size_t>(2 * cfg.n_routed_experts) * sizeof(float);
                    hy4_cuda::hy4_latent_moe_route_kernel<<<T, 256, smem, stream>>>(
                        d_router_logits, lw.moe_e_score_bias, d_moe_ids, d_moe_wts,
                        T, cfg.n_routed_experts, cfg.num_experts_per_tok,
                        cfg.routed_scaling_factor, cfg.norm_topk_prob);
                    hy4_cuda_check(cudaMemsetAsync(d_lat_accum, 0, static_cast<size_t>(T) * d_lat * sizeof(float), stream), "lat_zero");
                }
                linear_proj(T, d_norm, lw.routed_down_proj, d_lat_in);
            }
            g_hy4_prof.mark(kProfMoeRouterDown);

            if (lw.has_packed_ct_int4_experts) {
                if (T > 16 && d_fp8_deq != nullptr &&
                    static_cast<size_t>(2 * d_inter) * static_cast<size_t>(d_lat) <= fp8_deq_elems &&
                    (d_lat & 31) == 0 && (d_inter & 31) == 0) {
                    const int K_top = cfg.num_experts_per_tok;
                    const size_t n_tk = static_cast<size_t>(T) * K_top;
                    std::vector<int32_t> h_ids(n_tk);
                    std::vector<float> h_wts(n_tk);
                    hy4_cuda_check(cudaMemcpyAsync(h_ids.data(), d_moe_ids, n_tk * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "moe_ids_d2h");
                    hy4_cuda_check(cudaMemcpyAsync(h_wts.data(), d_moe_wts, n_tk * sizeof(float), cudaMemcpyDeviceToHost, stream), "moe_wts_d2h");
                    hy4_cuda_check(cudaStreamSynchronize(stream), "moe_route_sync");

                    std::vector<int> counts(static_cast<size_t>(e_count), 0);
                    for (size_t i = 0; i < n_tk; ++i) {
                        const int el = h_ids[i] - e_start;
                        if (el >= 0 && el < e_count) ++counts[static_cast<size_t>(el)];
                    }
                    std::vector<int> offsets(static_cast<size_t>(e_count + 1), 0);
                    for (int e = 0; e < e_count; ++e) offsets[static_cast<size_t>(e + 1)] = offsets[static_cast<size_t>(e)] + counts[static_cast<size_t>(e)];
                    const int total_pairs = offsets[static_cast<size_t>(e_count)];
                    if (total_pairs > 0) {
                        std::vector<int> cursor = offsets;
                        std::vector<int32_t> h_perm_tok(static_cast<size_t>(total_pairs));
                        std::vector<float> h_perm_wt(static_cast<size_t>(total_pairs));
                        for (int t = 0; t < T; ++t) {
                            for (int k = 0; k < K_top; ++k) {
                                const size_t idx = static_cast<size_t>(t) * K_top + k;
                                const int el = h_ids[idx] - e_start;
                                if (el >= 0 && el < e_count) {
                                    const int dst = cursor[static_cast<size_t>(el)]++;
                                    h_perm_tok[static_cast<size_t>(dst)] = t;
                                    h_perm_wt[static_cast<size_t>(dst)] = h_wts[idx];
                                }
                            }
                        }
                        hy4_cuda_check(cudaMemcpyAsync(d_moe_perm_tok, h_perm_tok.data(), static_cast<size_t>(total_pairs) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "perm_tok_h2d");
                        hy4_cuda_check(cudaMemcpyAsync(d_moe_perm_wt, h_perm_wt.data(), static_cast<size_t>(total_pairs) * sizeof(float), cudaMemcpyHostToDevice, stream), "perm_wt_h2d");

                        {
                            const dim3 ggrid(total_pairs, ((d_lat >> 3) + 255) / 256);
                            hy4_cuda::hy4_gather_rows_bf16_kernel<<<ggrid, 256, 0, stream>>>(
                                d_lat_in, d_moe_perm_tok, d_moe_x_grouped, total_pairs, d_lat);
                        }

                        const int gu_words = d_lat >> 3;
                        const int gu_groups = d_lat / cfg.ct_int4_group_size;
                        const size_t gu_w_stride = static_cast<size_t>(2 * d_inter) * gu_words;
                        const size_t gu_s_stride = static_cast<size_t>(2 * d_inter) * gu_groups;
                        const int dn_words = d_inter >> 3;
                        const int dn_groups = d_inter / cfg.ct_int4_group_size;
                        const size_t dn_w_stride = static_cast<size_t>(d_lat) * dn_words;
                        const size_t dn_s_stride = static_cast<size_t>(d_lat) * dn_groups;
                        const float alpha = 1.0f;
                        const float beta = 0.0f;

                        for (int e = 0; e < e_count; ++e) {
                            const int m = counts[static_cast<size_t>(e)];
                            if (m == 0) continue;
                            const int off = offsets[static_cast<size_t>(e)];
                            hy4_cuda::hy4_ct_int4_dequant_bf16_kernel<<<((gu_w_stride >> 2) + 255u) / 256u, 256, 0, stream>>>(
                                lw.ct_gate_up_packed + static_cast<size_t>(e) * gu_w_stride,
                                lw.ct_gate_up_scale + static_cast<size_t>(e) * gu_s_stride,
                                d_fp8_deq, 2 * d_inter, d_lat, cfg.ct_int4_group_size);
                            hy4_cublas_check(
                                cublasGemmEx(
                                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    2 * d_inter, m, d_lat,
                                    &alpha,
                                    d_fp8_deq, CUDA_R_16BF, d_lat,
                                    d_moe_x_grouped + static_cast<size_t>(off) * d_lat, CUDA_R_16BF, d_lat,
                                    &beta,
                                    d_moe_gu_scratch, CUDA_R_16BF, 2 * d_inter,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                "moe_prefill_gu");
                            const dim3 swgrid((d_inter + 255) / 256, m);
                            hy4_cuda::hy4_clamped_swiglu_rows_bf16_kernel<<<swgrid, 256, 0, stream>>>(
                                d_moe_gu_scratch, d_moe_act_scratch, m, d_inter, cfg.swiglu_limit);
                            hy4_cuda::hy4_ct_int4_dequant_bf16_kernel<<<((dn_w_stride >> 2) + 255u) / 256u, 256, 0, stream>>>(
                                lw.ct_down_packed + static_cast<size_t>(e) * dn_w_stride,
                                lw.ct_down_scale + static_cast<size_t>(e) * dn_s_stride,
                                d_fp8_deq, d_lat, d_inter, cfg.ct_int4_group_size);
                            hy4_cublas_check(
                                cublasGemmEx(
                                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                    d_lat, m, d_inter,
                                    &alpha,
                                    d_fp8_deq, CUDA_R_16BF, d_inter,
                                    d_moe_act_scratch, CUDA_R_16BF, d_inter,
                                    &beta,
                                    d_moe_y_grouped + static_cast<size_t>(off) * d_lat, CUDA_R_16BF, d_lat,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                "moe_prefill_dn");
                        }
                        const dim3 sgrid(total_pairs, (d_lat + 255) / 256);
                        hy4_cuda::hy4_scatter_weighted_add_bf16_to_f32_kernel<<<sgrid, 256, 0, stream>>>(
                            d_moe_y_grouped, d_moe_perm_tok, d_moe_perm_wt, d_lat_accum, total_pairs, d_lat);
                    }
                    g_hy4_prof.mark(kProfMoeCtGu);
                    g_hy4_prof.mark(kProfMoeCtDn);
                } else if (T >= 2 && T <= 8 && T * cfg.num_experts_per_tok <= 256) {
                    const int max_u = T * cfg.num_experts_per_tok;
                    hy4_cuda::hy4_moe_dedup_small_t_kernel<<<1, 1, 0, stream>>>(
                        d_moe_ids, T, cfg.num_experts_per_tok, e_start, e_count,
                        d_moe_uniq_n, d_moe_uniq_e, d_moe_uniq_cnt, d_moe_uniq_tk);
                    constexpr int kWarpsPerBlock = 4;
                    const dim3 gu_grid((d_inter + kWarpsPerBlock - 1) / kWarpsPerBlock, max_u);
                    hy4_cuda::hy4_ct_int4_moe_gate_up_swiglu_dedup_kernel<<<gu_grid, kWarpsPerBlock * 32, 0, stream>>>(
                        d_lat_in, d_moe_uniq_n, d_moe_uniq_e, d_moe_uniq_cnt, d_moe_uniq_tk,
                        lw.ct_gate_up_packed, lw.ct_gate_up_scale, d_exp_act,
                        cfg.num_experts_per_tok, d_lat, d_inter,
                        cfg.ct_int4_group_size, cfg.swiglu_limit);
                    g_hy4_prof.mark(kProfMoeCtGu);

                    const dim3 dn_grid((d_lat + kWarpsPerBlock - 1) / kWarpsPerBlock, max_u);
                    hy4_cuda::hy4_ct_int4_moe_down_accum_dedup_kernel<<<dn_grid, kWarpsPerBlock * 32, 0, stream>>>(
                        d_exp_act, d_moe_wts, d_moe_uniq_n, d_moe_uniq_e, d_moe_uniq_cnt, d_moe_uniq_tk,
                        lw.ct_down_packed, lw.ct_down_scale, d_lat_accum,
                        cfg.num_experts_per_tok, d_inter, d_lat, cfg.ct_int4_group_size);
                    g_hy4_prof.mark(kProfMoeCtDn);
                } else {
                    constexpr int kWarpsPerBlock = 8;
                    const size_t smem_gu = static_cast<size_t>(d_lat) * sizeof(__nv_bfloat16);
                    const dim3 gu_grid((d_inter + kWarpsPerBlock - 1) / kWarpsPerBlock, cfg.num_experts_per_tok, T);
                    hy4_cuda::hy4_ct_int4_moe_gate_up_swiglu_kernel<<<gu_grid, kWarpsPerBlock * 32, smem_gu, stream>>>(
                        d_lat_in, d_moe_ids, lw.ct_gate_up_packed, lw.ct_gate_up_scale, d_exp_act,
                        T, cfg.num_experts_per_tok, e_start, e_count, d_lat, d_inter,
                        cfg.ct_int4_group_size, cfg.swiglu_limit);
                    g_hy4_prof.mark(kProfMoeCtGu);

                    const size_t smem_dn = static_cast<size_t>(d_inter) * sizeof(__nv_bfloat16);
                    const dim3 dn_grid((d_lat + kWarpsPerBlock - 1) / kWarpsPerBlock, cfg.num_experts_per_tok, T);
                    hy4_cuda::hy4_ct_int4_moe_down_accum_kernel<<<dn_grid, kWarpsPerBlock * 32, smem_dn, stream>>>(
                        d_exp_act, d_moe_ids, d_moe_wts, lw.ct_down_packed, lw.ct_down_scale, d_lat_accum,
                        T, cfg.num_experts_per_tok, e_start, e_count, d_inter, d_lat, cfg.ct_int4_group_size);
                    g_hy4_prof.mark(kProfMoeCtDn);
                }
            }

            if (T == 1 && lw.routed_up_proj.bf16 != nullptr && (d_lat & 7) == 0) {
                constexpr int kWarpsPerBlock = 8;
                hy4_cuda::hy4_bf16_gemv_f32in_t1_kernel<<<(lw.routed_up_proj.rows + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
                    d_lat_accum, lw.routed_up_proj.bf16, d_mlp_out, lw.routed_up_proj.rows, d_lat);
            } else {
                const size_t n_lat = static_cast<size_t>(T) * d_lat;
                hy4_cuda::hy4_f32_to_bf16_kernel<<<(n_lat + 255) / 256, 256, 0, stream>>>(d_lat_accum, d_lat_out, n_lat);
                linear_proj(T, d_lat_out, lw.routed_up_proj, d_mlp_out);
            }
            g_hy4_prof.mark(kProfMoeLatUp);

            const int sh_loc = cfg.moe_intermediate_size / tp_size;
            if (T == 1 && lw.shared_gate_proj.bf16 != nullptr && lw.shared_up_proj.bf16 != nullptr && (H & 7) == 0) {
                constexpr int kWarpsPerBlock = 8;
                hy4_cuda::hy4_bf16_gate_up_swiglu_t1_kernel<<<(sh_loc + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
                    d_norm, lw.shared_gate_proj.bf16, lw.shared_up_proj.bf16, d_mlp_act, sh_loc, H);
            } else if (T >= 2 && T <= 8 && lw.shared_gate_proj.bf16 != nullptr && lw.shared_up_proj.bf16 != nullptr && (H & 7) == 0) {
                constexpr int kWarpsPerBlock = 4;
                const int blocks = (sh_loc + kWarpsPerBlock - 1) / kWarpsPerBlock;
                auto launch_sh = [&](auto tag) {
                    constexpr int kT = decltype(tag)::value;
                    hy4_cuda::hy4_bf16_gate_up_swiglu_batch_kernel<kT><<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                        d_norm, lw.shared_gate_proj.bf16, lw.shared_up_proj.bf16, d_mlp_act, sh_loc, H);
                };
                switch (T) {
                    case 2: launch_sh(std::integral_constant<int, 2>{}); break;
                    case 3: launch_sh(std::integral_constant<int, 3>{}); break;
                    case 4: launch_sh(std::integral_constant<int, 4>{}); break;
                    case 5: launch_sh(std::integral_constant<int, 5>{}); break;
                    case 6: launch_sh(std::integral_constant<int, 6>{}); break;
                    case 7: launch_sh(std::integral_constant<int, 7>{}); break;
                    case 8: launch_sh(std::integral_constant<int, 8>{}); break;
                    default: break;
                }
            } else if (T == 1 && lw.shared_gate_proj.is_fp8_b128() && lw.shared_up_proj.is_fp8_b128() && (H & 15) == 0) {
                constexpr int kWarpsPerBlock = 4;
                hy4_cuda::hy4_fp8_b128_gate_up_swiglu_t1_kernel<<<(sh_loc + kWarpsPerBlock - 1) / kWarpsPerBlock, kWarpsPerBlock * 32, 0, stream>>>(
                    d_norm, lw.shared_gate_proj.fp8_w, lw.shared_gate_proj.fp8_scale,
                    lw.shared_up_proj.fp8_w, lw.shared_up_proj.fp8_scale, d_mlp_act,
                    sh_loc, H, lw.shared_gate_proj.fp8_block_r, lw.shared_gate_proj.fp8_block_c);
            } else {
                linear_proj(T, d_norm, lw.shared_gate_proj, d_mlp_gate);
                linear_proj(T, d_norm, lw.shared_up_proj, d_mlp_up);
                const size_t n_sh = static_cast<size_t>(T) * sh_loc;
                hy4_cuda::hy4_swiglu_bf16_kernel<<<(n_sh + 255) / 256, 256, 0, stream>>>(
                    d_mlp_gate, d_mlp_up, d_mlp_act, n_sh, 0.0f);
            }
            const size_t n_th = static_cast<size_t>(T) * H;
            if (T == 1 && lw.shared_down_proj.bf16 != nullptr && (sh_loc & 7) == 0) {
                constexpr int kWarpsPerBlock = 4;
                hy4_cuda::hy4_bf16_gemv_add_r2_t1_kernel<<<(H + kWarpsPerBlock * 2 - 1) / (kWarpsPerBlock * 2), kWarpsPerBlock * 32, 0, stream>>>(
                    d_mlp_act, lw.shared_down_proj.bf16, d_mlp_out, H, sh_loc);
            } else {
                linear_proj(T, d_mlp_act, lw.shared_down_proj, d_shared_out);
                hy4_cuda::hy4_add_bf16_kernel<<<(n_th + 255) / 256, 256, 0, stream>>>(d_mlp_out, d_shared_out, n_th);
            }
            g_hy4_prof.mark(kProfMoeShared);
            allreduce_bf16(d_mlp_out, n_th);
            g_hy4_prof.mark(kProfMoeRdma);
            if (T >= 1 && T <= 8 && (H & 7) == 0 && (H >> 3) <= 1024) {
                const int blk = (((H >> 3) + 31) / 32) * 32;
                hy4_cuda::hy4_rmsnorm_ihc_post_t1_kernel<<<T, blk, 0, stream>>>(
                    d_mlp_out, lw.combine_output_norm, d_hc_post, d_hc_res, hc, H, cfg.rms_norm_eps);
                g_hy4_prof.mark(kProfIhcNorm);
                continue;
            }
            if (lw.combine_output_norm != nullptr) {
                hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(
                    d_mlp_out, lw.combine_output_norm, d_mlp_out, T, H, cfg.rms_norm_eps);
            }
        }

        {
            const dim3 pgrid((H + 255) / 256, T);
            hy4_cuda::hy4_ihc_post_kernel<<<pgrid, 256, 0, stream>>>(d_mlp_out, d_hc_post, d_hc_res, T, hc, H);
        }
        g_hy4_prof.mark(kProfIhcNorm);
    }

    hy4_cuda::hy4_ihc_head_kernel<<<T, 256, 0, stream>>>(
        d_hc_res, hc_head_fn, hc_head_scale, hc_head_base, d_h, T, hc, H, cfg.hc_eps, cfg.rms_norm_eps);
    hy4_cuda::hy4_rmsnorm_bf16_kernel<<<T, 256, 0, stream>>>(d_h, final_norm_w, d_norm, T, H, cfg.rms_norm_eps);
    g_hy4_prof.mark(kProfIhcNorm);
    if (all_pos_logits && dfly_active()) {
        lm_head_proj_all(T, d_norm, dfly.d_verify_logits_local);
    } else {
        if (dfly_active() && slot.last_target_hidden != nullptr) {
            hy4_cuda_check(
                cudaMemcpyAsync(
                    slot.last_target_hidden,
                    d_norm + static_cast<size_t>(T - 1) * H,
                    static_cast<size_t>(H) * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream),
                "dfly_cap_hidden");
        }
        lm_head_proj(T, d_norm, d_logits_local);
        if (!need_full_logits || d_pos_ptr != nullptr) {
            hy4_cuda::hy4_argmax_val_idx_f32_kernel<<<1, 256, 0, stream>>>(
                d_logits_local, d_logits, d_argmax, vocab_count_loc, vocab_start_loc);
        }
    }
    g_hy4_prof.mark(kProfLmHead);
    g_hy4_prof.finish(T, start_pos);
    slot.seq_len = std::max(slot.seq_len, start_pos + T);
}

void Hy4FlashModel::execute_reset_cache_local(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    auto& slot = slots[static_cast<size_t>(slot_id)];
    slot.seq_len = 0;
    slot.token_history.clear();
    std::fill(slot.dfly_target_topk_len.begin(), slot.dfly_target_topk_len.end(), 0);
}

void Hy4FlashModel::reset_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ResetCache;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd);
    }
    execute_reset_cache_local(slot_id);
}

void Hy4FlashModel::run_forward_decode_m1(int32_t tok, int start_pos, int slot_id, bool need_full_logits) {
    bool rdma_graph_ok = (tp_size == 1);
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size > 1 && tp_comm.rdma.active() &&
        static_cast<size_t>((cfg.hc_mult + 1) * cfg.hidden_size) <= static_cast<size_t>(tp_comm.rdma.max_elems())) {
        rdma_graph_ok = true;
    }
#endif
    const bool graph_eligible =
        !hy4_profile_enabled() &&
        rdma_graph_ok &&
        (tp_size > 1 || !need_full_logits) &&
        (start_pos + 1 <= cfg.compressed_indexer_candidate_topk) &&
        (slot_id >= 0 && slot_id < static_cast<int>(decode_graphs.size()));
    if (!graph_eligible) {
        run_forward_chunk(&tok, 1, start_pos, slot_id, need_full_logits, nullptr);
        return;
    }

    auto& slot = slots[static_cast<size_t>(slot_id)];
    if (static_cast<int>(slot.token_history.size()) < start_pos + 1) {
        slot.token_history.resize(static_cast<size_t>(start_pos + 1), cfg.engram_pad_id);
    }
    slot.token_history[static_cast<size_t>(start_pos)] = tok;

    if (engram_enabled) {
        const int total_eg_heads = cfg.engram_total_heads();
        const int eg_hist_start = std::max(0, start_pos - (cfg.engram_max_ngram_size - 1));
        const int eg_win_len = (start_pos + 1) - eg_hist_start;
        const int eg_win_off = start_pos - eg_hist_start;
        const size_t n_all = std::max<size_t>(1u, cfg.engram_layer_ids.size()) * total_eg_heads;
        h_eg_win_scratch.resize(static_cast<size_t>(eg_win_len) * total_eg_heads);
        int eg_ord = 0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& eg = layers[static_cast<size_t>(l)].engram;
            if (!eg.present) continue;
            hy4_flash_ref::compute_engram_hashes_seq(
                slot.token_history.data() + eg_hist_start, eg_win_len,
                engram_token_map.data(), static_cast<int>(engram_token_map.size()),
                engram_pad_mapped, cfg.engram_pad_id,
                eg.multipliers.data(), eg.primes.data(), eg.offsets.data(),
                cfg.engram_max_ngram_size, cfg.engram_n_head_per_ngram,
                h_eg_win_scratch.data());
            std::memcpy(
                h_pinned_eg_hashes + static_cast<size_t>(eg_ord) * total_eg_heads,
                h_eg_win_scratch.data() + static_cast<size_t>(eg_win_off) * total_eg_heads,
                static_cast<size_t>(total_eg_heads) * sizeof(int32_t));
            ++eg_ord;
        }
        hy4_cuda_check(
            cudaMemcpyAsync(d_engram_hashes_all, h_pinned_eg_hashes, n_all * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
            "eg_all_h2d");
    }

    h_pinned_tok_pos[0] = tok;
    h_pinned_tok_pos[1] = start_pos;
    hy4_cuda_check(cudaMemcpyAsync(d_tokens, &h_pinned_tok_pos[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream), "tok1_h2d");
    hy4_cuda_check(cudaMemcpyAsync(d_pos, &h_pinned_tok_pos[1], sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pos1_h2d");

    const size_t si = static_cast<size_t>(slot_id);
    if (!decode_graph_warmed[si]) {
        run_forward_chunk(&tok, 1, start_pos, slot_id, need_full_logits, d_pos);
        decode_graph_warmed[si] = true;
    } else {
        if (decode_graphs[si] == nullptr) {
            hy4_cuda_check(cudaStreamSynchronize(stream), "graph_pre_sync");
            cudaGraph_t graph = nullptr;
            hy4_cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "graph_begin");
            run_forward_chunk(&tok, 1, start_pos, slot_id, need_full_logits, d_pos);
            hy4_cuda_check(cudaStreamEndCapture(stream, &graph), "graph_end");
            hy4_cuda_check(cudaGraphInstantiate(&decode_graphs[si], graph, nullptr, nullptr, 0), "graph_inst");
            cudaGraphDestroy(graph);
        }
        hy4_cuda_check(cudaGraphLaunch(decode_graphs[si], stream), "graph_launch");
    }
    slot.seq_len = std::max(slot.seq_len, start_pos + 1);

    const int R = cfg.compressed_indexer_compress_ratio;
    if (cfg.use_compressed_indexer && ((start_pos + 1) % R) == 0) {
        const int g = start_pos / R;
        const int D_idx = cfg.compressed_indexer_head_dim;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[static_cast<size_t>(l)];
            if (lw.is_swa || !lw.idx_token_k_proj.is_valid()) continue;
            hy4_cuda::hy4_indexpool_gated_pool_kernel<<<1, D_idx, 0, stream>>>(
                slot.idx_token_k_cache[static_cast<size_t>(l)],
                lw.idx_kv_proj, lw.idx_kg_proj, lw.idx_ape, lw.idx_key_norm,
                slot.idx_pool_k_cache[static_cast<size_t>(l)],
                g, 1, R, D_idx, cfg.rms_norm_eps);
        }
    }
}

int32_t Hy4FlashModel::execute_forward_greedy_local(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    int32_t result = 0;
    for (int off = 0; off < T; off += max_chunk) {
        const int cur = std::min(max_chunk, T - off);
        const bool is_last = (off + cur == T);
        if (cur == 1) {
            run_forward_decode_m1(h_tokens[off], start_pos + off, slot_id, false);
            if (!is_last) {
                hy4_cuda_check(cudaStreamSynchronize(stream), "m1_stage_sync");
            }
        } else {
            run_forward_chunk(h_tokens + off, cur, start_pos + off, slot_id, false, nullptr);
        }
        if (is_last) {
            if (tp_size == 1) {
                hy4_cuda_check(cudaMemcpyAsync(h_pinned_argmax_idx, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "argmax_d2h");
                hy4_cuda_check(cudaStreamSynchronize(stream), "greedy_sync");
                result = *h_pinned_argmax_idx;
            } else {
                struct Pair { float val; int32_t idx; };
                hy4_cuda_check(cudaMemcpyAsync(h_pinned_argmax_val, d_logits, sizeof(float), cudaMemcpyDeviceToHost, stream), "tp_maxv_d2h");
                hy4_cuda_check(cudaMemcpyAsync(h_pinned_argmax_idx, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "tp_maxi_d2h");
#ifdef WARPGRID_USE_IBVERBS
                const bool chk_rdma = tp_comm.rdma.active();
                if (chk_rdma) {
                    hy4_cuda_check(cudaMemcpyAsync(h_pinned_rdma_abort, tp_comm.rdma.ctrl_abort_dev(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "rdma_ab_d2h");
                }
#endif
                hy4_cuda_check(cudaStreamSynchronize(stream), "tp_greedy_sync");
#ifdef WARPGRID_USE_IBVERBS
                if (chk_rdma) {
                    if (tp_comm.rdma.faulted()) {
                        throw std::runtime_error("Hy4Flash Direct ibverbs RDMA AllReduce transport fault");
                    }
                    if (*h_pinned_rdma_abort != 0u) {
                        throw std::runtime_error("Hy4Flash Direct ibverbs RDMA AllReduce aborted/timed out");
                    }
                }
#endif
                Pair local_p{*h_pinned_argmax_val, *h_pinned_argmax_idx};
                if (tp_rank == 0) {
                    Pair best = local_p;
                    for (int r = 1; r < tp_size; ++r) {
                        Pair peer{};
                        tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), &peer, sizeof(peer));
                        if (peer.val > best.val || (peer.val == best.val && peer.idx < best.idx)) best = peer;
                    }
                    result = best.idx;
                } else {
                    tp_comm.ctrl.send_to_master(&local_p, sizeof(local_p));
                }
            }
        }
    }
    return result;
}

void Hy4FlashModel::execute_forward_logits_local(const int32_t* h_tokens, int T, int start_pos, std::vector<float>* h_logits, int slot_id) {
    for (int off = 0; off < T; off += max_chunk) {
        const int cur = std::min(max_chunk, T - off);
        const bool is_last = (off + cur == T);
        if (cur == 1) {
            run_forward_decode_m1(h_tokens[off], start_pos + off, slot_id, true);
            if (!is_last) {
                hy4_cuda_check(cudaStreamSynchronize(stream), "m1_logits_stage_sync");
            }
        } else {
            run_forward_chunk(h_tokens + off, cur, start_pos + off, slot_id, true, nullptr);
        }
        if (is_last) {
            if (tp_size == 1) {
                std::vector<float> local_logits(static_cast<size_t>(vocab_count_loc));
                hy4_cuda_check(cudaMemcpyAsync(local_logits.data(), d_logits_local, local_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "logits_d2h");
                hy4_cuda_check(cudaStreamSynchronize(stream), "logits_sync");
                if (h_logits != nullptr) *h_logits = std::move(local_logits);
            } else {
                tp_comm.allgather_f32(d_logits_local, d_logits, static_cast<size_t>(vocab_count_loc), stream);
                if (tp_rank == 0 && h_logits != nullptr) {
                    h_logits->resize(static_cast<size_t>(cfg.vocab_size));
                    hy4_cuda_check(cudaMemcpyAsync(h_logits->data(), d_logits, h_logits->size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "tp_logits_d2h");
                }
                hy4_cuda_check(cudaStreamSynchronize(stream), "tp_logits_sync");
                check_rdma_ok();
            }
        }
    }
}

void Hy4FlashModel::bcast_tp_cmd(const DsTpStepCmd& cmd, const int32_t* tokens, int n_toks) {
    if (tp_size <= 1 || tp_rank != 0) return;
    DsTpStepCmd wire = cmd;
    wire.n_toks = n_toks;
    tp_comm.ctrl.broadcast_bytes(&wire, sizeof(wire));
    if (n_toks > 0 && tokens != nullptr) {
        tp_comm.ctrl.broadcast_bytes(tokens, static_cast<size_t>(n_toks) * sizeof(int32_t));
    }
}

int32_t Hy4FlashModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardGreedy;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, h_tokens, T);
    }
    return execute_forward_greedy_local(h_tokens, T, start_pos, slot_id);
}

void Hy4FlashModel::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::ForwardLogits;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        bcast_tp_cmd(cmd, h_tokens, T);
    }
    execute_forward_logits_local(h_tokens, T, start_pos, &h_logits, slot_id);
}

void Hy4FlashModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
    }
}

void Hy4FlashModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    h_logits_flat.resize(static_cast<size_t>(B) * cfg.vocab_size);
    std::vector<float> row;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
        std::memcpy(
            h_logits_flat.data() + static_cast<size_t>(b) * cfg.vocab_size,
            row.data(),
            static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
}

void Hy4FlashModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    bool all_greedy = true;
    for (int b = 0; b < B; ++b) {
        const float temp = (temps != nullptr) ? temps[b] : 0.0f;
        const bool has_budget = (think_trackers != nullptr && think_trackers[b] != nullptr && think_trackers[b]->budget > 0);
        const bool has_dry = (dry_trackers != nullptr && dry_trackers[b] != nullptr && dry_trackers[b]->enabled());
        if (temp > 0.0f || has_budget || has_dry) {
            all_greedy = false;
            break;
        }
    }
    if (all_greedy) {
        forward_batch_decode_greedy(h_tokens, h_slots, h_positions, B, h_out_tokens);
        return;
    }
    std::vector<float> logits;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], logits, h_slots[b]);
        const float temp = (temps != nullptr) ? temps[b] : 0.0f;
        const float top_p = (top_ps != nullptr) ? top_ps[b] : 1.0f;
        const int top_k = (top_ks != nullptr) ? top_ks[b] : 0;
        const float min_p = (min_ps != nullptr) ? min_ps[b] : 0.0f;
        int32_t bias_tok = -1;
        float bias_val = 0.0f;
        if (think_trackers != nullptr && think_trackers[b] != nullptr) {
            bias_tok = think_trackers[b]->end_message_id;
            bias_val = think_trackers[b]->end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> dry_pen;
        const std::vector<std::pair<int32_t, float>>* dry_ptr = nullptr;
        if (dry_trackers != nullptr && dry_trackers[b] != nullptr && dry_trackers[b]->enabled()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pen);
            if (!dry_pen.empty()) dry_ptr = &dry_pen;
        }
        h_out_tokens[b] = sample_token(logits, temp, top_p, *rngs[b], 0.0f, bias_tok, bias_val, top_k, min_p, dry_ptr);
    }
}

void Hy4FlashModel::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    std::vector<int32_t> toks;
    while (true) {
        DsTpStepCmd cmd{};
        try {
            tp_comm.ctrl.recv_bytes(&cmd, sizeof(cmd));
            if (cmd.n_toks > 0) {
                toks.resize(static_cast<size_t>(cmd.n_toks));
                tp_comm.ctrl.recv_bytes(toks.data(), toks.size() * sizeof(int32_t));
            } else {
                toks.clear();
            }
        } catch (...) {
            break;
        }
        if (cmd.op == DsTpOp::Shutdown) break;
        if (cmd.op == DsTpOp::ResetCache) {
            execute_reset_cache_local(cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardGreedy) {
            (void)execute_forward_greedy_local(toks.data(), cmd.T, cmd.start_pos, cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardLogits) {
            execute_forward_logits_local(toks.data(), cmd.T, cmd.start_pos, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::DsparkDraft) {
            const int32_t anchor_tok = toks.empty() ? 0 : toks[0];
            execute_draft_tokens_local(anchor_tok, cmd.start_pos, cmd.T, nullptr, cmd.slot_id, nullptr);
        } else if (cmd.op == DsTpOp::ForwardVerify) {
            execute_verify_greedy_local(toks.data(), cmd.T, cmd.start_pos, nullptr, cmd.slot_id);
        } else if (cmd.op == DsTpOp::ForwardVerifyCommitDraftSampled) {
            (void)execute_verify_sampled_local(
                toks.data(), cmd.T, cmd.start_pos, cmd.temp, cmd.top_p,
                nullptr, nullptr, cmd.top_k, nullptr, 0.0f, nullptr, cmd.slot_id, true);
        }
    }
}

void Hy4FlashModel::shutdown_tp_workers() {
    if (tp_size > 1 && tp_rank == 0) {
        DsTpStepCmd cmd{};
        cmd.op = DsTpOp::Shutdown;
        bcast_tp_cmd(cmd);
    }
}

}
