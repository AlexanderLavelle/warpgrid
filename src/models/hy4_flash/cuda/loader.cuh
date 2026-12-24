#pragma once
#include "models/hy4_flash/cuda/model.hpp"
#include "ct_int4_format.hpp"
#include "fitq2_loader.hpp"
#include "prefix_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

namespace {

/** Throws a runtime error if a CUDA API call failed. */
inline void hy4_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Hy4Flash CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

/** Throws a runtime error if a cuBLAS API call failed. */
inline void hy4_cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Hy4Flash cuBLAS error (") + what + "): code " + std::to_string(static_cast<int>(st)));
    }
}

/** Converts a BF16 bit pattern to FP32 on the host. */
inline float hy4_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

/** Converts an FP32 value to BF16 bit pattern on the host. */
inline uint16_t hy4_f32_to_bf16_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

/** Resolves a tensor name trying `canonical` and `language_model.` prefix variants. */
inline std::string hy4_resolve_name(const SafetensorsFile& st, const std::string& canonical) {
    if (st.has(canonical)) return canonical;
    const std::string alt = "language_model." + canonical;
    if (st.has(alt)) return alt;
    if (canonical.rfind("model.", 0u) == 0u) {
        const std::string alt2 = "model.language_model." + canonical.substr(6u);
        if (st.has(alt2)) return alt2;
    }
    return std::string();
}

}

Hy4FlashModel::~Hy4FlashModel() {
    for (cudaGraphExec_t g : decode_graphs) {
        if (g != nullptr) cudaGraphExecDestroy(g);
    }
    if (cublas != nullptr) cublasDestroy(cublas);
    if (stream != nullptr) cudaStreamDestroy(stream);
    for (void* p : gpu_allocs) {
        if (p != nullptr) cudaFree(p);
    }
    for (void* p : host_pinned_allocs) {
        if (p != nullptr) cudaFreeHost(p);
    }
}

void* Hy4FlashModel::gpu_alloc(size_t bytes) {
    if (bytes == 0u) return nullptr;
    void* ptr = nullptr;
    hy4_cuda_check(cudaMalloc(&ptr, bytes), "cudaMalloc");
    gpu_allocs.push_back(ptr);
    return ptr;
}

void* Hy4FlashModel::host_pinned_alloc(size_t bytes, void** out_dev_ptr) {
    if (bytes == 0u) {
        if (out_dev_ptr != nullptr) *out_dev_ptr = nullptr;
        return nullptr;
    }
    void* host_ptr = nullptr;
    hy4_cuda_check(cudaHostAlloc(&host_ptr, bytes, cudaHostAllocMapped), "cudaHostAlloc");
    host_pinned_allocs.push_back(host_ptr);
    if (out_dev_ptr != nullptr) {
        hy4_cuda_check(cudaHostGetDevicePointer(out_dev_ptr, host_ptr, 0), "cudaHostGetDevicePointer");
    }
    return host_ptr;
}

__nv_bfloat16* Hy4FlashModel::upload_bf16(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count,
    int row_cols) {
    const std::string resolved = hy4_resolve_name(st, name);
    if (resolved.empty()) {
        throw std::runtime_error("Hy4Flash missing BF16 tensor: " + name);
    }
    const TensorMeta& m = st.info(resolved);
    size_t total_elems = 1u;
    for (int64_t d : m.shape) total_elems *= static_cast<size_t>(d);
    size_t start_elem = 0u;
    size_t count_elems = total_elems;
    if (row_count >= 0) {
        const size_t cols = (row_cols > 0) ? static_cast<size_t>(row_cols)
                                           : (m.shape.size() >= 2 ? static_cast<size_t>(m.shape[1]) : 1u);
        start_elem = static_cast<size_t>(row_start) * cols;
        count_elems = static_cast<size_t>(row_count) * cols;
    }
    std::vector<uint16_t> h_bf16(count_elems);
    if (m.dtype == "BF16") {
        st.pread_nocache_slice(resolved, start_elem * 2u, h_bf16.data(), count_elems * 2u);
    } else if (m.dtype == "F32") {
        std::vector<float> tmp(count_elems);
        st.pread_nocache_slice(resolved, start_elem * 4u, tmp.data(), count_elems * 4u);
        for (size_t i = 0; i < count_elems; ++i) h_bf16[i] = hy4_f32_to_bf16_bits(tmp[i]);
    } else {
        throw std::runtime_error("Hy4Flash unsupported dtype for BF16 upload (" + resolved + "): " + m.dtype);
    }
    auto* d_ptr = static_cast<__nv_bfloat16*>(gpu_alloc(count_elems * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(d_ptr, h_bf16.data(), count_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16");
    return d_ptr;
}

float* Hy4FlashModel::upload_f32(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count) {
    const std::string resolved = hy4_resolve_name(st, name);
    if (resolved.empty()) {
        throw std::runtime_error("Hy4Flash missing F32 tensor: " + name);
    }
    const TensorMeta& m = st.info(resolved);
    size_t total_elems = 1u;
    for (int64_t d : m.shape) total_elems *= static_cast<size_t>(d);
    size_t start_elem = 0u;
    size_t count_elems = total_elems;
    if (row_count >= 0) {
        const size_t stride = (m.shape.size() >= 2) ? static_cast<size_t>(m.shape[1]) : 1u;
        start_elem = static_cast<size_t>(row_start) * stride;
        count_elems = static_cast<size_t>(row_count) * stride;
    }
    std::vector<float> h_f32(count_elems);
    if (m.dtype == "F32") {
        st.pread_nocache_slice(resolved, start_elem * 4u, h_f32.data(), count_elems * 4u);
    } else if (m.dtype == "BF16") {
        std::vector<uint16_t> tmp(count_elems);
        st.pread_nocache_slice(resolved, start_elem * 2u, tmp.data(), count_elems * 2u);
        for (size_t i = 0; i < count_elems; ++i) h_f32[i] = hy4_bf16_bits_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("Hy4Flash unsupported dtype for F32 upload (" + resolved + "): " + m.dtype);
    }
    auto* d_ptr = static_cast<float*>(gpu_alloc(count_elems * sizeof(float)));
    hy4_cuda_check(cudaMemcpy(d_ptr, h_f32.data(), count_elems * sizeof(float), cudaMemcpyHostToDevice), "upload_f32");
    return d_ptr;
}

Hy4FlashLinearWeight Hy4FlashModel::upload_linear(
    const SafetensorsFile& st,
    const std::string& base_name,
    int total_rows,
    int total_cols,
    int row_start,
    int local_rows,
    int col_start,
    int local_cols) {
    Hy4FlashLinearWeight out;
    out.rows = local_rows;
    out.cols = local_cols;
    const std::string w_name = hy4_resolve_name(st, base_name + ".weight");
    if (w_name.empty()) {
        throw std::runtime_error("Hy4Flash missing linear weight: " + base_name + ".weight");
    }
    const TensorMeta& wm = st.info(w_name);
    if (wm.dtype == "F8_E4M3") {
        const std::string s_name = hy4_resolve_name(st, base_name + ".weight_scale");
        if (s_name.empty()) {
            throw std::runtime_error("Hy4Flash missing FP8 weight_scale: " + base_name + ".weight_scale");
        }
        out.fp8_block_r = cfg.ct_fp8_block_rows;
        out.fp8_block_c = cfg.ct_fp8_block_cols;
        const size_t n_w = static_cast<size_t>(local_rows) * static_cast<size_t>(local_cols);
        std::vector<uint8_t> h_w(n_w);
        if (col_start == 0 && local_cols == total_cols) {
            st.pread_nocache_slice(w_name, static_cast<size_t>(row_start) * total_cols, h_w.data(), n_w);
        } else {
            for (int r = 0; r < local_rows; ++r) {
                const size_t off = static_cast<size_t>(row_start + r) * total_cols + static_cast<size_t>(col_start);
                st.pread_nocache_slice(w_name, off, h_w.data() + static_cast<size_t>(r) * local_cols, static_cast<size_t>(local_cols));
            }
        }
        out.fp8_w = static_cast<uint8_t*>(gpu_alloc(n_w));
        hy4_cuda_check(cudaMemcpy(out.fp8_w, h_w.data(), n_w, cudaMemcpyHostToDevice), "upload_fp8_w");

        const int total_sr = (total_rows + out.fp8_block_r - 1) / out.fp8_block_r;
        const int total_sc = (total_cols + out.fp8_block_c - 1) / out.fp8_block_c;
        const int sr_start = row_start / out.fp8_block_r;
        const int sc_start = col_start / out.fp8_block_c;
        const int local_sr = (local_rows + out.fp8_block_r - 1) / out.fp8_block_r;
        const int local_sc = (local_cols + out.fp8_block_c - 1) / out.fp8_block_c;
        const TensorMeta& sm = st.info(s_name);
        std::vector<uint16_t> h_s(static_cast<size_t>(local_sr) * static_cast<size_t>(local_sc));
        if (sm.dtype == "BF16") {
            for (int sr = 0; sr < local_sr; ++sr) {
                const size_t off = (static_cast<size_t>(sr_start + sr) * total_sc + static_cast<size_t>(sc_start)) * 2u;
                st.pread_nocache_slice(s_name, off, h_s.data() + static_cast<size_t>(sr) * local_sc, static_cast<size_t>(local_sc) * 2u);
            }
        } else if (sm.dtype == "F32") {
            std::vector<float> tmp(static_cast<size_t>(local_sc));
            for (int sr = 0; sr < local_sr; ++sr) {
                const size_t off = (static_cast<size_t>(sr_start + sr) * total_sc + static_cast<size_t>(sc_start)) * 4u;
                st.pread_nocache_slice(s_name, off, tmp.data(), static_cast<size_t>(local_sc) * 4u);
                for (int sc = 0; sc < local_sc; ++sc) {
                    h_s[static_cast<size_t>(sr) * local_sc + sc] = hy4_f32_to_bf16_bits(tmp[static_cast<size_t>(sc)]);
                }
            }
        } else {
            throw std::runtime_error("Hy4Flash unsupported FP8 scale dtype: " + sm.dtype);
        }
        (void)total_sr;
        out.fp8_scale = static_cast<__nv_bfloat16*>(gpu_alloc(h_s.size() * sizeof(__nv_bfloat16)));
        hy4_cuda_check(cudaMemcpy(out.fp8_scale, h_s.data(), h_s.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_fp8_s");
        return out;
    }

    const size_t n_elems = static_cast<size_t>(local_rows) * static_cast<size_t>(local_cols);
    std::vector<uint16_t> h_bf16(n_elems);
    if (wm.dtype == "BF16") {
        if (col_start == 0 && local_cols == total_cols) {
            st.pread_nocache_slice(w_name, static_cast<size_t>(row_start) * total_cols * 2u, h_bf16.data(), n_elems * 2u);
        } else {
            for (int r = 0; r < local_rows; ++r) {
                const size_t off = (static_cast<size_t>(row_start + r) * total_cols + static_cast<size_t>(col_start)) * 2u;
                st.pread_nocache_slice(w_name, off, h_bf16.data() + static_cast<size_t>(r) * local_cols, static_cast<size_t>(local_cols) * 2u);
            }
        }
    } else if (wm.dtype == "F32") {
        std::vector<float> tmp(static_cast<size_t>(local_cols));
        for (int r = 0; r < local_rows; ++r) {
            const size_t off = (static_cast<size_t>(row_start + r) * total_cols + static_cast<size_t>(col_start)) * 4u;
            st.pread_nocache_slice(w_name, off, tmp.data(), static_cast<size_t>(local_cols) * 4u);
            for (int c = 0; c < local_cols; ++c) {
                h_bf16[static_cast<size_t>(r) * local_cols + c] = hy4_f32_to_bf16_bits(tmp[static_cast<size_t>(c)]);
            }
        }
    } else {
        throw std::runtime_error("Hy4Flash unsupported linear dtype (" + w_name + "): " + wm.dtype);
    }
    out.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(n_elems * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(out.bf16, h_bf16.data(), n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_linear_bf16");
    return out;
}

void Hy4FlashModel::load_engram_layer(const SafetensorsFile& st, int layer_idx, int engram_idx) {
    (void)engram_idx;
    if (std::getenv("WARPGRID_HY4_ENGRAM_OFF") != nullptr) return;
    const std::string pfx = "model.layers." + std::to_string(layer_idx) + ".engram_layer.";
    const std::string emb_name = hy4_resolve_name(st, pfx + "multi_head_embedding.embedding.weight");
    if (emb_name.empty()) return;

    auto& eg = layers[static_cast<size_t>(layer_idx)].engram;
    eg.present = true;
    eg.layer_id_one_based = layer_idx + 1;
    eg.head_dim = cfg.engram_head_dim();
    const int total_heads = cfg.engram_total_heads();
    const int hc = cfg.hc_mult;
    const int H = cfg.hidden_size;

    const std::string lut_name = hy4_resolve_name(st, pfx + "lookup_table");
    if (!lut_name.empty() && engram_token_map.empty()) {
        const TensorMeta& lm = st.info(lut_name);
        const size_t n_tok = static_cast<size_t>(lm.nbytes / sizeof(int32_t));
        engram_token_map.resize(n_tok);
        st.pread_nocache_slice(lut_name, 0u, engram_token_map.data(), lm.nbytes);
        if (cfg.engram_pad_id >= 0 && static_cast<size_t>(cfg.engram_pad_id) < engram_token_map.size()) {
            engram_pad_mapped = engram_token_map[static_cast<size_t>(cfg.engram_pad_id)];
        }
    }

    auto it = cfg.engram_layer_head_vocab_sizes.find(eg.layer_id_one_based);
    if (it == cfg.engram_layer_head_vocab_sizes.end()) {
        throw std::runtime_error("Hy4Flash missing engram_layer_head_vocab_sizes for layer " + std::to_string(eg.layer_id_one_based));
    }
    eg.primes.clear();
    eg.offsets.clear();
    int64_t running_off = 0;
    for (const auto& order_vec : it->second) {
        for (int64_t p : order_vec) {
            eg.primes.push_back(p);
            eg.offsets.push_back(running_off);
            running_off += p;
        }
    }
    if (static_cast<int>(eg.primes.size()) != total_heads) {
        throw std::runtime_error("Hy4Flash engram prime count mismatch");
    }
    const int64_t compressed_vocab = engram_token_map.empty() ? cfg.vocab_size : static_cast<int64_t>(engram_token_map.size());
    eg.multipliers = hy4_flash_ref::compute_engram_multipliers(
        cfg.engram_seed, eg.layer_id_one_based, cfg.engram_max_ngram_size, compressed_vocab);

    auto hr = hy4_flash_ref::engram_head_range(eg.primes, tp_size, tp_rank);
    eg.head_start = hr.first;
    eg.head_end = hr.second;
    eg.local_heads = eg.head_end - eg.head_start;
    eg.vocab_start = eg.offsets[static_cast<size_t>(eg.head_start)];
    eg.vocab_end = (eg.head_end < total_heads) ? eg.offsets[static_cast<size_t>(eg.head_end)] : running_off;

    const TensorMeta& em = st.info(emb_name);
    eg.fp8_table = (em.dtype == "F8_E4M3");
    const size_t elem_bytes = eg.fp8_table ? 1u : 2u;
    const size_t local_rows = static_cast<size_t>(eg.vocab_end - eg.vocab_start);
    const size_t local_bytes = local_rows * static_cast<size_t>(eg.head_dim) * elem_bytes;
    eg.host_mapped = true;
    eg.table_ptr = host_pinned_alloc(local_bytes, &eg.table_dev_ptr);

    const size_t base_byte_off = static_cast<size_t>(eg.vocab_start) * static_cast<size_t>(eg.head_dim) * elem_bytes;
    const size_t chunk_bytes = 64ULL << 20;
    for (size_t done = 0; done < local_bytes; done += chunk_bytes) {
        const size_t cur = std::min(chunk_bytes, local_bytes - done);
        st.pread_nocache_slice(emb_name, base_byte_off + done, static_cast<uint8_t*>(eg.table_ptr) + done, cur);
    }

    const int local_cols = eg.local_heads * eg.head_dim;
    const int total_cols = total_heads * eg.head_dim;
    const int col_start = eg.head_start * eg.head_dim;

    std::vector<uint16_t> h_ln(static_cast<size_t>(local_cols));
    for (int lh = 0; lh < eg.local_heads; ++lh) {
        const std::string n = hy4_resolve_name(st, pfx + "lookup_per_head_norms." + std::to_string(eg.head_start + lh) + ".weight");
        st.pread_nocache_slice(n, 0u, h_ln.data() + static_cast<size_t>(lh) * eg.head_dim, static_cast<size_t>(eg.head_dim) * 2u);
    }
    eg.lookup_norm_w = static_cast<__nv_bfloat16*>(gpu_alloc(h_ln.size() * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(eg.lookup_norm_w, h_ln.data(), h_ln.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_ln");

    const int n_proj = hc + 1;
    std::vector<uint16_t> h_pw(static_cast<size_t>(n_proj) * H * local_cols);
    std::vector<uint16_t> h_pb(static_cast<size_t>(n_proj) * H);
    for (int p = 0; p < n_proj; ++p) {
        const std::string wname = (p < hc)
            ? hy4_resolve_name(st, pfx + "key_projs." + std::to_string(p) + ".weight")
            : hy4_resolve_name(st, pfx + "value_proj.weight");
        const std::string bname = (p < hc)
            ? hy4_resolve_name(st, pfx + "key_projs." + std::to_string(p) + ".bias")
            : hy4_resolve_name(st, pfx + "value_proj.bias");
        for (int r = 0; r < H; ++r) {
            const size_t off = (static_cast<size_t>(r) * total_cols + static_cast<size_t>(col_start)) * 2u;
            st.pread_nocache_slice(
                wname, off,
                h_pw.data() + (static_cast<size_t>(p) * H + r) * local_cols,
                static_cast<size_t>(local_cols) * 2u);
        }
        st.pread_nocache_slice(bname, 0u, h_pb.data() + static_cast<size_t>(p) * H, static_cast<size_t>(H) * 2u);
    }
    eg.proj_w = static_cast<__nv_bfloat16*>(gpu_alloc(h_pw.size() * sizeof(__nv_bfloat16)));
    eg.proj_b = static_cast<__nv_bfloat16*>(gpu_alloc(h_pb.size() * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(eg.proj_w, h_pw.data(), h_pw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_pw");
    hy4_cuda_check(cudaMemcpy(eg.proj_b, h_pb.data(), h_pb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_pb");

    std::vector<uint16_t> h_kn(static_cast<size_t>(hc) * H);
    std::vector<uint16_t> h_qn(static_cast<size_t>(hc) * H);
    std::vector<uint16_t> h_sc(static_cast<size_t>(hc) * H);
    for (int c = 0; c < hc; ++c) {
        st.pread_nocache_slice(hy4_resolve_name(st, pfx + "norm_key." + std::to_string(c) + ".weight"), 0u, h_kn.data() + static_cast<size_t>(c) * H, static_cast<size_t>(H) * 2u);
        st.pread_nocache_slice(hy4_resolve_name(st, pfx + "norm_query." + std::to_string(c) + ".weight"), 0u, h_qn.data() + static_cast<size_t>(c) * H, static_cast<size_t>(H) * 2u);
        st.pread_nocache_slice(hy4_resolve_name(st, pfx + "unified_per_hc_scales." + std::to_string(c)), 0u, h_sc.data() + static_cast<size_t>(c) * H, static_cast<size_t>(H) * 2u);
    }
    eg.key_norm_w = static_cast<__nv_bfloat16*>(gpu_alloc(h_kn.size() * sizeof(__nv_bfloat16)));
    eg.query_norm_w = static_cast<__nv_bfloat16*>(gpu_alloc(h_qn.size() * sizeof(__nv_bfloat16)));
    eg.hc_scales = static_cast<__nv_bfloat16*>(gpu_alloc(h_sc.size() * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(eg.key_norm_w, h_kn.data(), h_kn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_kn");
    hy4_cuda_check(cudaMemcpy(eg.query_norm_w, h_qn.data(), h_qn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_qn");
    hy4_cuda_check(cudaMemcpy(eg.hc_scales, h_sc.data(), h_sc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_sc");
    eg.unified_pre_gamma = upload_bf16(st, pfx + "unified_pre_gamma");
    engram_enabled = true;
}

void Hy4FlashModel::allocate_runtime_buffers() {
    const int T = max_chunk;
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int max_local_heads = std::max(cfg.num_attention_heads, cfg.swa_num_attention_heads) / tp_size;
    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    const int max_inter_loc = std::max(cfg.intermediate_size, cfg.moe_intermediate_size) / tp_size;
    const int max_groups = (max_seq_len + cfg.compressed_indexer_compress_ratio - 1) / cfg.compressed_indexer_compress_ratio;

    d_tokens = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * sizeof(int32_t)));
    d_pos = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_engram_hashes = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * cfg.engram_total_heads() * sizeof(int32_t)));
    const size_t n_eg_layers = std::max<size_t>(1u, cfg.engram_layer_ids.size());
    d_engram_hashes_all = static_cast<int32_t*>(gpu_alloc(n_eg_layers * cfg.engram_total_heads() * sizeof(int32_t)));
    h_pinned_tok_pos = static_cast<int32_t*>(host_pinned_alloc(4u * sizeof(int32_t), nullptr));
    h_pinned_eg_hashes = static_cast<int32_t*>(host_pinned_alloc(n_eg_layers * cfg.engram_total_heads() * sizeof(int32_t), nullptr));
    h_pinned_argmax_val = static_cast<float*>(host_pinned_alloc(sizeof(float), nullptr));
    h_pinned_argmax_idx = static_cast<int32_t*>(host_pinned_alloc(sizeof(int32_t), nullptr));
    h_pinned_rdma_abort = static_cast<uint32_t*>(host_pinned_alloc(sizeof(uint32_t), nullptr));
    *h_pinned_rdma_abort = 0u;
    decode_graphs.assign(static_cast<size_t>(max_slots), nullptr);
    decode_graph_warmed.assign(static_cast<size_t>(max_slots), false);
    d_hc_res = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * hc * H * sizeof(__nv_bfloat16)));
    d_hc_post = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * hc * sizeof(float)));
    const size_t ihc_partial_blocks = std::max<size_t>(64u, static_cast<size_t>((((hc * H) >> 3) + 31) / 32));
    d_ihc_partial = static_cast<float*>(gpu_alloc(8u * ihc_partial_blocks * 16u * sizeof(float)));
    hy4_cuda_check(cudaMemset(d_ihc_partial, 0, 8u * ihc_partial_blocks * 16u * sizeof(float)), "ihc_partial_zero");
    d_moe_uniq_n = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_moe_uniq_e = static_cast<int32_t*>(gpu_alloc(256u * sizeof(int32_t)));
    d_moe_uniq_cnt = static_cast<int32_t*>(gpu_alloc(256u * sizeof(int32_t)));
    d_moe_uniq_tk = static_cast<int32_t*>(gpu_alloc(256u * 8u * sizeof(int32_t)));
    d_h = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_norm = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_engram_x = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.engram_total_heads() * cfg.engram_head_dim() * sizeof(__nv_bfloat16)));
    d_engram_proj = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * (hc + 1) * H * sizeof(__nv_bfloat16)));

    d_q_a = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.q_lora_rank * sizeof(__nv_bfloat16)));
    d_q_a_norm = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.q_lora_rank * sizeof(__nv_bfloat16)));
    d_q_b = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * qk_dim * sizeof(__nv_bfloat16)));
    d_kv_a = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * kv_stride * sizeof(__nv_bfloat16)));
    d_q_mla = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * kv_stride * sizeof(__nv_bfloat16)));
    d_attn_lat = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * cfg.kv_lora_rank * sizeof(__nv_bfloat16)));
    d_attn_v = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * cfg.v_head_dim * sizeof(__nv_bfloat16)));
    d_attn_gate = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * cfg.v_head_dim * sizeof(__nv_bfloat16)));
    d_attn_out = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));

    d_idx_q = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.compressed_indexer_num_attention_heads * cfg.compressed_indexer_head_dim * sizeof(__nv_bfloat16)));
    d_idx_k = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.compressed_indexer_head_dim * sizeof(__nv_bfloat16)));
    d_idx_w = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.compressed_indexer_num_attention_heads * sizeof(__nv_bfloat16)));
    d_idx_scores = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * std::max(1, max_groups) * sizeof(float)));
    d_idx_topk = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * cfg.compressed_indexer_candidate_topk * sizeof(int32_t)));

    d_mlp_gate = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter_loc * sizeof(__nv_bfloat16)));
    d_mlp_up = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter_loc * sizeof(__nv_bfloat16)));
    d_mlp_act = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter_loc * sizeof(__nv_bfloat16)));
    d_mlp_out = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_router_logits = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * cfg.n_routed_experts * sizeof(float)));
    d_moe_ids = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(int32_t)));
    d_moe_wts = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(float)));
    d_lat_in = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.routed_expert_hidden_size * sizeof(__nv_bfloat16)));
    d_lat_accum = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * cfg.routed_expert_hidden_size * sizeof(float)));
    d_lat_out = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.routed_expert_hidden_size * sizeof(__nv_bfloat16)));
    d_exp_act = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.num_experts_per_tok * cfg.moe_intermediate_size * sizeof(__nv_bfloat16)));
    d_shared_out = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    fp8_deq_elems = std::max(
        static_cast<size_t>(max_local_heads) * std::max(cfg.v_head_dim, qk_dim) * H,
        static_cast<size_t>(max_local_heads) * static_cast<size_t>(T) * 1024u);
    d_fp8_deq = static_cast<__nv_bfloat16*>(gpu_alloc(fp8_deq_elems * sizeof(__nv_bfloat16)));
    const size_t max_pairs = static_cast<size_t>(T) * cfg.num_experts_per_tok;
    d_moe_perm_tok = static_cast<int32_t*>(gpu_alloc(max_pairs * sizeof(int32_t)));
    d_moe_perm_wt = static_cast<float*>(gpu_alloc(max_pairs * sizeof(float)));
    d_moe_x_grouped = static_cast<__nv_bfloat16*>(gpu_alloc(max_pairs * cfg.routed_expert_hidden_size * sizeof(__nv_bfloat16)));
    d_moe_gu_scratch = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * 2 * cfg.moe_intermediate_size * sizeof(__nv_bfloat16)));
    d_moe_act_scratch = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.moe_intermediate_size * sizeof(__nv_bfloat16)));
    d_moe_y_grouped = static_cast<__nv_bfloat16*>(gpu_alloc(max_pairs * cfg.routed_expert_hidden_size * sizeof(__nv_bfloat16)));
    attn_scores_elems = static_cast<size_t>(max_local_heads) * static_cast<size_t>(T) * 1024u;
    d_attn_scores_f32 = static_cast<float*>(gpu_alloc(attn_scores_elems * sizeof(float)));

    d_logits_local = static_cast<float*>(gpu_alloc(static_cast<size_t>(vocab_count_loc) * sizeof(float)));
    d_logits = static_cast<float*>(gpu_alloc(static_cast<size_t>(cfg.vocab_size) * sizeof(float)));
    d_argmax = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));

    slots.resize(static_cast<size_t>(max_slots));
    for (int s = 0; s < max_slots; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        sl.kv_cache.resize(static_cast<size_t>(cfg.num_hidden_layers), nullptr);
        sl.idx_token_k_cache.resize(static_cast<size_t>(cfg.num_hidden_layers), nullptr);
        sl.idx_pool_k_cache.resize(static_cast<size_t>(cfg.num_hidden_layers), nullptr);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            sl.kv_cache[static_cast<size_t>(l)] = static_cast<__nv_bfloat16*>(
                gpu_alloc(static_cast<size_t>(max_seq_len) * kv_stride * sizeof(__nv_bfloat16)));
            if (!cfg.is_swa_layer(l)) {
                sl.idx_token_k_cache[static_cast<size_t>(l)] = static_cast<__nv_bfloat16*>(
                    gpu_alloc(static_cast<size_t>(max_seq_len) * cfg.compressed_indexer_head_dim * sizeof(__nv_bfloat16)));
                sl.idx_pool_k_cache[static_cast<size_t>(l)] = static_cast<__nv_bfloat16*>(
                    gpu_alloc(static_cast<size_t>(std::max(1, max_groups)) * cfg.compressed_indexer_head_dim * sizeof(__nv_bfloat16)));
            }
        }
        sl.token_history.clear();
        sl.seq_len = 0;
    }
}

void Hy4FlashModel::load_weights(const std::string& model_path) {
    SafetensorsFile st;
    st.open_dir(model_path);

    embed_w = upload_bf16(st, "model.embed_tokens.weight");
    hc_head_fn = upload_f32(st, "model.hc_head.hc_head_fn");
    hc_head_scale = upload_f32(st, "model.hc_head.hc_head_scale");
    hc_head_base = upload_f32(st, "model.hc_head.hc_head_base");
    final_norm_w = upload_bf16(st, "model.norm.weight");
    lm_head_w = upload_linear(st, "lm_head", cfg.vocab_size, cfg.hidden_size, vocab_start_loc, vocab_count_loc, 0, cfg.hidden_size);

    layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    const int H = cfg.hidden_size;
    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    const int kv_b_per_head = cfg.qk_nope_head_dim + cfg.v_head_dim;

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[static_cast<size_t>(l)];
        const std::string pfx = "model.layers." + std::to_string(l) + ".";
        lw.is_swa = cfg.is_swa_layer(l);
        lw.is_dense = cfg.is_dense_layer(l);
        lw.num_heads = cfg.heads_for_layer(l);
        lw.local_heads = lw.num_heads / tp_size;
        lw.head_start = tp_rank * lw.local_heads;

        lw.hc_attn.hc_fn = upload_f32(st, pfx + "hc_attn_layer.hc_pre.hc_fn");
        lw.hc_attn.hc_scale = upload_f32(st, pfx + "hc_attn_layer.hc_pre.hc_scale");
        lw.hc_attn.hc_base = upload_f32(st, pfx + "hc_attn_layer.hc_pre.hc_base");
        lw.hc_mlp.hc_fn = upload_f32(st, pfx + "hc_mlp_layer.hc_pre.hc_fn");
        lw.hc_mlp.hc_scale = upload_f32(st, pfx + "hc_mlp_layer.hc_pre.hc_scale");
        lw.hc_mlp.hc_base = upload_f32(st, pfx + "hc_mlp_layer.hc_pre.hc_base");

        lw.input_layernorm = upload_bf16(st, pfx + "input_layernorm.weight");
        lw.post_attention_layernorm = upload_bf16(st, pfx + "post_attention_layernorm.weight");

        lw.q_a_proj = upload_linear(st, pfx + "self_attn.q_a_proj", cfg.q_lora_rank, H, 0, cfg.q_lora_rank, 0, H);
        lw.q_a_layernorm = upload_bf16(st, pfx + "self_attn.q_a_layernorm.weight");
        lw.q_b_proj = upload_linear(
            st, pfx + "self_attn.q_b_proj",
            lw.num_heads * qk_dim, cfg.q_lora_rank,
            lw.head_start * qk_dim, lw.local_heads * qk_dim, 0, cfg.q_lora_rank);
        lw.kv_a_proj_with_mqa = upload_linear(st, pfx + "self_attn.kv_a_proj_with_mqa", kv_stride, H, 0, kv_stride, 0, H);
        lw.kv_a_layernorm = upload_bf16(st, pfx + "self_attn.kv_a_layernorm.weight");
        lw.kv_b_proj = upload_bf16(
            st, pfx + "self_attn.kv_b_proj.weight",
            lw.head_start * kv_b_per_head, lw.local_heads * kv_b_per_head, cfg.kv_lora_rank);
        if (cfg.gated_mla) {
            lw.linear_gate = upload_linear(
                st, pfx + "self_attn.linear_gate",
                lw.num_heads * cfg.v_head_dim, H,
                lw.head_start * cfg.v_head_dim, lw.local_heads * cfg.v_head_dim, 0, H);
        }
        lw.o_proj = upload_linear(
            st, pfx + "self_attn.o_proj",
            H, lw.num_heads * cfg.v_head_dim,
            0, H, lw.head_start * cfg.v_head_dim, lw.local_heads * cfg.v_head_dim);
        if (cfg.sandwich_norm && !cfg.dsa_skip_attn_post_norm) {
            lw.post_proj_norm = upload_bf16(st, pfx + "self_attn.post_proj_norm.weight");
        }
        if (cfg.learnable_sink) {
            lw.learnable_sink = upload_f32(st, pfx + "self_attn.learnable_sink_param", lw.head_start, lw.local_heads);
        }

        if (!lw.is_swa && cfg.use_compressed_indexer) {
            const std::string ipfx = pfx + "self_attn.compressed_indexer.";
            lw.idx_q_proj = upload_linear(st, ipfx + "query_projection", cfg.compressed_indexer_num_attention_heads * cfg.compressed_indexer_head_dim, cfg.q_lora_rank, 0, cfg.compressed_indexer_num_attention_heads * cfg.compressed_indexer_head_dim, 0, cfg.q_lora_rank);
            lw.idx_head_w_proj = upload_linear(st, ipfx + "head_weight_projection", cfg.compressed_indexer_num_attention_heads, H, 0, cfg.compressed_indexer_num_attention_heads, 0, H);
            lw.idx_token_k_proj = upload_linear(st, ipfx + "token_key_projection", cfg.compressed_indexer_head_dim, H, 0, cfg.compressed_indexer_head_dim, 0, H);
            lw.idx_token_k_norm = upload_bf16(st, ipfx + "token_key_norm.weight");
            lw.idx_kv_proj = upload_f32(st, ipfx + "key_value_projection.weight");
            lw.idx_kg_proj = upload_f32(st, ipfx + "key_gate_projection.weight");
            lw.idx_ape = upload_f32(st, ipfx + "intra_group_ape");
            lw.idx_key_norm = upload_f32(st, ipfx + "key_norm.weight");
        }

        if (lw.is_dense) {
            const int inter_loc = cfg.intermediate_size / tp_size;
            const int inter_start = tp_rank * inter_loc;
            lw.dense_gate_proj = upload_linear(st, pfx + "mlp.gate_proj", cfg.intermediate_size, H, inter_start, inter_loc, 0, H);
            lw.dense_up_proj = upload_linear(st, pfx + "mlp.up_proj", cfg.intermediate_size, H, inter_start, inter_loc, 0, H);
            lw.dense_down_proj = upload_linear(st, pfx + "mlp.down_proj", H, cfg.intermediate_size, 0, H, inter_start, inter_loc);
            lw.post_fc2_norm = upload_bf16(st, pfx + "mlp.post_fc2_norm.weight");
        } else {
            lw.moe_gate_w = upload_bf16(st, pfx + "mlp.gate.weight");
            if (cfg.moe_router_enable_expert_bias) {
                lw.moe_e_score_bias = upload_f32(st, pfx + "mlp.gate.e_score_correction_bias");
            }
            lw.routed_down_proj = upload_linear(st, pfx + "mlp.routed_expert_down_proj", cfg.routed_expert_hidden_size, H, 0, cfg.routed_expert_hidden_size, 0, H);
            lw.routed_up_proj = upload_linear(st, pfx + "mlp.routed_expert_up_proj", H, cfg.routed_expert_hidden_size, 0, H, 0, cfg.routed_expert_hidden_size);
            const int sh_loc = cfg.moe_intermediate_size / tp_size;
            const int sh_start = tp_rank * sh_loc;
            lw.shared_gate_proj = upload_linear(st, pfx + "mlp.shared_experts.gate_proj", cfg.moe_intermediate_size, H, sh_start, sh_loc, 0, H);
            lw.shared_up_proj = upload_linear(st, pfx + "mlp.shared_experts.up_proj", cfg.moe_intermediate_size, H, sh_start, sh_loc, 0, H);
            lw.shared_down_proj = upload_linear(st, pfx + "mlp.shared_experts.down_proj", H, cfg.moe_intermediate_size, 0, H, sh_start, sh_loc);
            lw.combine_output_norm = upload_bf16(st, pfx + "mlp.combine_output_norm.weight");

            const std::string gu_p = hy4_resolve_name(st, pfx + "mlp.experts.gate_up_proj_packed");
            if (!gu_p.empty()) {
                const std::string gu_s = hy4_resolve_name(st, pfx + "mlp.experts.gate_up_proj_scale");
                const std::string dn_p = hy4_resolve_name(st, pfx + "mlp.experts.down_proj_packed");
                const std::string dn_s = hy4_resolve_name(st, pfx + "mlp.experts.down_proj_scale");
                const auto gu_bank = ct_int4::CtInt4ExpertBankDesc::from_shapes(
                    st.info(gu_p).shape, st.info(gu_s).shape, cfg.ct_int4_group_size);
                const auto dn_bank = ct_int4::CtInt4ExpertBankDesc::from_shapes(
                    st.info(dn_p).shape, st.info(dn_s).shape, cfg.ct_int4_group_size);
                const size_t gu_w_per_e = gu_bank.per_expert.packed_bytes();
                const size_t gu_s_per_e = gu_bank.per_expert.scale_bf16_bytes();
                const size_t dn_w_per_e = dn_bank.per_expert.packed_bytes();
                const size_t dn_s_per_e = dn_bank.per_expert.scale_bf16_bytes();

                std::vector<uint8_t> buf;
                buf.resize(static_cast<size_t>(e_count) * gu_w_per_e);
                st.pread_nocache_slice(gu_p, static_cast<size_t>(e_start) * gu_w_per_e, buf.data(), buf.size());
                lw.ct_gate_up_packed = static_cast<uint32_t*>(gpu_alloc(buf.size()));
                hy4_cuda_check(cudaMemcpy(lw.ct_gate_up_packed, buf.data(), buf.size(), cudaMemcpyHostToDevice), "ct_gu_p");

                buf.resize(static_cast<size_t>(e_count) * gu_s_per_e);
                st.pread_nocache_slice(gu_s, static_cast<size_t>(e_start) * gu_s_per_e, buf.data(), buf.size());
                lw.ct_gate_up_scale = static_cast<__nv_bfloat16*>(gpu_alloc(buf.size()));
                hy4_cuda_check(cudaMemcpy(lw.ct_gate_up_scale, buf.data(), buf.size(), cudaMemcpyHostToDevice), "ct_gu_s");

                buf.resize(static_cast<size_t>(e_count) * dn_w_per_e);
                st.pread_nocache_slice(dn_p, static_cast<size_t>(e_start) * dn_w_per_e, buf.data(), buf.size());
                lw.ct_down_packed = static_cast<uint32_t*>(gpu_alloc(buf.size()));
                hy4_cuda_check(cudaMemcpy(lw.ct_down_packed, buf.data(), buf.size(), cudaMemcpyHostToDevice), "ct_dn_p");

                buf.resize(static_cast<size_t>(e_count) * dn_s_per_e);
                st.pread_nocache_slice(dn_s, static_cast<size_t>(e_start) * dn_s_per_e, buf.data(), buf.size());
                lw.ct_down_scale = static_cast<__nv_bfloat16*>(gpu_alloc(buf.size()));
                hy4_cuda_check(cudaMemcpy(lw.ct_down_scale, buf.data(), buf.size(), cudaMemcpyHostToDevice), "ct_dn_s");
                lw.has_packed_ct_int4_experts = true;
            } else {
                throw std::runtime_error("Hy4Flash: missing compressed-tensors INT4 packed experts in layer " + std::to_string(l));
            }
        }

        const int eg_idx = cfg.engram_index_for_layer(l);
        if (eg_idx >= 0) {
            load_engram_layer(st, l, eg_idx);
        }
        if ((l + 1) % 7 == 0 || l + 1 == cfg.num_hidden_layers) {
            fprintf(stderr, "[hy4_flash rank=%d] loaded layer %d/%d\n", tp_rank, l + 1, cfg.num_hidden_layers);
        }
    }
    st.evict_pages();
}

void Hy4FlashModel::load(const std::string& model_path, int max_seq, int max_chunk_in, int n_slots) {
    model_dir = model_path;
    cfg = Hy4FlashConfig::load(model_path);
    if (cfg.quant_method == Hy4FlashQuantMethod::Fitq2) {
        throw std::runtime_error("Hy4Flash: FITQ 2.0 checkpoint loading is not yet supported in Hy4FlashModel");
    }
    if (cfg.routed_expert_hidden_size > 16384 || cfg.moe_intermediate_size > 16384) {
        throw std::runtime_error("Hy4Flash: routed expert width exceeds CUDA shared-memory limit");
    }
    max_seq_len = max_seq;
    max_chunk = std::max(1, max_chunk_in);
    if (draft_k > 0) {
        dfly.cfg = Hy4FlashDFlyConfig::load(model_path, cfg);
        if (dfly.cfg.enabled()) {
            const int max_k = dfly.cfg.max_speculative_tokens();
            if (draft_k > max_k) draft_k = max_k;
            const int min_spec_rows = std::max(dfly.cfg.query_width(draft_k), draft_k + 1);
            max_chunk = std::max(max_chunk, min_spec_rows);
        } else {
            fprintf(stderr, "[hy4_flash rank=%d] checkpoint has no DFly2.1 config; disabling --draft-k\n", tp_rank);
            draft_k = 0;
        }
    }
    max_batch_tokens = max_chunk;
    max_slots = std::max(1, n_slots);
    num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
    num_snapshots = 0;

    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
    }
    const DsEpPlan ep = DsEpPlan::make(cfg.n_routed_experts, tp_size, tp_rank);
    e_start = static_cast<int>(ep.e_start);
    e_count = static_cast<int>(ep.e_count);
    const DsEpPlan vp = DsEpPlan::make(cfg.vocab_size, tp_size, tp_rank);
    vocab_start_loc = static_cast<int>(vp.e_start);
    vocab_count_loc = static_cast<int>(vp.e_count);

    hy4_cuda_check(cudaStreamCreate(&stream), "stream_create");
    hy4_cublas_check(cublasCreate(&cublas), "cublas_create");
    hy4_cublas_check(cublasSetStream(cublas, stream), "cublas_set_stream");

    allocate_runtime_buffers();
    load_weights(model_path);

    if (draft_k > 0 && dfly.cfg.enabled()) {
        allocate_dfly_buffers();
        load_dfly_weights(model_path);
    }

    if (tp_size > 1) {
        (void)tp_comm.ctrl.allreduce_and_u8(1u, tp_rank);
    }
    fprintf(stderr, "[hy4_flash rank=%d/%d] ready: layers=%d hidden=%d experts=%d(local=%d) engram=%s\n",
            tp_rank, tp_size, cfg.num_hidden_layers, cfg.hidden_size, cfg.n_routed_experts, e_count,
            engram_enabled ? "on" : "off");
}

}
