#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/vm_page_size.h>
#include "metal/gguf_metal.hpp"
#include "gguf_loader.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace ink {

namespace {

struct GgufQuantParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t has_bias;
};

enum class GgufMetalFmt : uint8_t {
    Q4_K = 0,
    Q6_K = 1,
    Q8_0 = 2,
    Q4_0 = 3,
    Count = 4
};

inline bool map_ggml_to_metal_fmt(uint32_t ggml_type, GgufMetalFmt& out) {
    switch (ggml_type) {
        case gguf::GGML_Q4_K: out = GgufMetalFmt::Q4_K; return true;
        case gguf::GGML_Q6_K: out = GgufMetalFmt::Q6_K; return true;
        case gguf::GGML_Q8_0: out = GgufMetalFmt::Q8_0; return true;
        case gguf::GGML_Q4_0: out = GgufMetalFmt::Q4_0; return true;
        default: return false;
    }
}

class MetalGgufBackendImpl final : public MetalGgufBackend {
public:
    MetalGgufBackendImpl() {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) return;
            queue_ = [device_ newCommandQueue];
            if (!queue_) return;

            NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
            dispatch_data_t ddata = dispatch_data_create(
                kMetalLibBytes, kMetalLibLen, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            library_ = [device_ newLibraryWithData:ddata error:&err];
#else
            NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes
                                                     length:kMetalSourceLen
                                                   encoding:NSUTF8StringEncoding];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            library_ = [device_ newLibraryWithSource:src options:opts error:&err];
#endif
            if (!library_) {
                if (err) fprintf(stderr, "[generic-metal] library load failed: %s\n", [[err localizedDescription] UTF8String]);
                return;
            }

            const char* gemv_names[4] = {
                "gguf_q4_k_gemv_f32", "gguf_q6_k_gemv_f32", "gguf_q8_0_gemv_f32", "gguf_q4_0_gemv_f32"
            };
            const char* splitk_names[4] = {
                "gguf_q4_k_gemv_splitk4_f32", "gguf_q6_k_gemv_splitk4_f32", "gguf_q8_0_gemv_splitk4_f32", "gguf_q4_0_gemv_splitk4_f32"
            };
            const char* gemm_names[4] = {
                "gguf_q4_k_gemm_mpp_f32", "gguf_q6_k_gemm_mpp_f32", "gguf_q8_0_gemm_mpp_f32", "gguf_q4_0_gemm_mpp_f32"
            };
            for (int i = 0; i < 4; ++i) {
                pso_gemv_[i] = make_pso(gemv_names[i]);
                pso_splitk_[i] = make_pso(splitk_names[i]);
                pso_gemm_[i] = make_pso(gemm_names[i]);
                if (!pso_gemv_[i] || !pso_splitk_[i] || !pso_gemm_[i]) return;
            }

            dummy_bias_ = [device_ newBufferWithLength:16 options:MTLResourceStorageModeShared];
            if (!dummy_bias_) return;
            std::memset(dummy_bias_.contents, 0, 16);
            ready_ = true;
        }
    }

    bool ready() const override { return ready_; }

    std::string device_name() const override {
        if (!device_) return "none";
        return std::string([[device_ name] UTF8String]);
    }

    bool attach_host_mapping(const void* base, size_t size) override {
        if (!ready_ || !base || size == 0) return false;
        const size_t psz = static_cast<size_t>(vm_page_size);
        if ((reinterpret_cast<uintptr_t>(base) & (psz - 1u)) != 0u) return false;
        const size_t aligned_len = (size + psz - 1u) & ~(psz - 1u);
        if (aligned_len > static_cast<size_t>([device_ maxBufferLength])) return false;
        @autoreleasepool {
            id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:const_cast<void*>(base)
                                                          length:aligned_len
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
            if (!buf) return false;
            mmap_buf_ = buf;
            mmap_base_ = static_cast<const uint8_t*>(base);
            mmap_size_ = size;
            return true;
        }
    }

    void set_copy_budget(size_t max_bytes) override { copy_budget_ = max_bytes; }

    int register_matrix(uint32_t ggml_type, const void* data, int64_t K, int64_t N) override {
        if (!ready_ || !data || K <= 0 || N <= 0) return -1;
        GgufMetalFmt fmt;
        if (!map_ggml_to_metal_fmt(ggml_type, fmt)) return -1;
        const size_t block = (fmt == GgufMetalFmt::Q4_K || fmt == GgufMetalFmt::Q6_K) ? 256u : 32u;
        if ((static_cast<uint64_t>(K) % block) != 0u) return -1;
        const size_t rb = gguf::row_bytes(ggml_type, K);
        if (rb == 0) return -1;
        const size_t total_bytes = rb * static_cast<size_t>(N);
        const uint8_t* ptr = static_cast<const uint8_t*>(data);

        MatrixEntry e;
        e.fmt = fmt;
        e.K = static_cast<uint32_t>(K);
        e.N = static_cast<uint32_t>(N);

        if (mmap_buf_ && ptr >= mmap_base_ &&
            static_cast<size_t>(ptr - mmap_base_) + total_bytes <= mmap_size_) {
            e.buf = mmap_buf_;
            e.offset = static_cast<NSUInteger>(ptr - mmap_base_);
            ++zero_copy_count_;
        } else {
            if (total_bytes > copy_budget_ || copied_bytes_ > copy_budget_ - total_bytes) return -1;
            if (total_bytes > static_cast<size_t>([device_ maxBufferLength])) return -1;
            @autoreleasepool {
                id<MTLBuffer> b = [device_ newBufferWithBytes:data
                                                       length:total_bytes
                                                      options:MTLResourceStorageModeShared];
                if (!b) return -1;
                e.buf = b;
                e.offset = 0;
                copied_bytes_ += total_bytes;
            }
        }
        const int id = static_cast<int>(matrices_.size());
        matrices_.push_back(e);
        return id;
    }

    bool matmul(int id, const float* x, int T, float* y, const std::vector<float>* bias) override {
        const std::vector<float>* biases[1] = {bias};
        float* ys[1] = {y};
        return matmul_group(&id, 1, x, T, ys, biases);
    }

    bool matmul_group(const int* ids, int n, const float* x, int T, float* const* y,
                      const std::vector<float>* const* bias) override {
        if (!ready_ || n <= 0 || T <= 0) return false;
        const uint32_t K = matrices_[static_cast<size_t>(ids[0])].K;
        const size_t x_bytes = static_cast<size_t>(T) * K * sizeof(float);
        size_t total_y_elems = 0;
        size_t total_b_elems = 0;
        for (int i = 0; i < n; ++i) {
            const MatrixEntry& m = matrices_[static_cast<size_t>(ids[i])];
            total_y_elems += static_cast<size_t>(T) * m.N;
            if (bias && bias[i] && !bias[i]->empty()) total_b_elems += m.N;
        }
        if (!ensure_buf(x_buf_, x_cap_, x_bytes)) return false;
        if (!ensure_buf(y_buf_, y_cap_, total_y_elems * sizeof(float))) return false;
        if (total_b_elems > 0 && !ensure_buf(bias_buf_, bias_cap_, total_b_elems * sizeof(float))) return false;

        std::memcpy(x_buf_.contents, x, x_bytes);
        if (total_b_elems > 0) {
            float* bp = static_cast<float*>(bias_buf_.contents);
            size_t boff = 0;
            for (int i = 0; i < n; ++i) {
                if (bias && bias[i] && !bias[i]->empty()) {
                    const size_t cnt = matrices_[static_cast<size_t>(ids[i])].N;
                    std::memcpy(bp + boff, bias[i]->data(), cnt * sizeof(float));
                    boff += cnt;
                }
            }
        }

        bool ok = false;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue_ commandBuffer];
            if (!cb) return false;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) return false;
            size_t y_byte_off = 0;
            size_t b_byte_off = 0;
            for (int i = 0; i < n; ++i) {
                const MatrixEntry& m = matrices_[static_cast<size_t>(ids[i])];
                const int fi = static_cast<int>(m.fmt);
                const bool has_bias = (bias && bias[i] && !bias[i]->empty());
                GgufQuantParams params{
                    static_cast<uint32_t>(T),
                    m.N,
                    m.K,
                    has_bias ? 1u : 0u
                };
                id<MTLBuffer> bbuf = has_bias ? bias_buf_ : dummy_bias_;
                NSUInteger boff = has_bias ? static_cast<NSUInteger>(b_byte_off) : 0;

                if (T >= 8) {
                    [enc setComputePipelineState:pso_gemm_[fi]];
                    [enc setBuffer:x_buf_ offset:0 atIndex:0];
                    [enc setBuffer:m.buf offset:m.offset atIndex:1];
                    [enc setBuffer:bbuf offset:boff atIndex:2];
                    [enc setBuffer:y_buf_ offset:static_cast<NSUInteger>(y_byte_off) atIndex:3];
                    [enc setBytes:&params length:sizeof(params) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((m.N + 63u) / 64u, (static_cast<uint32_t>(T) + 31u) / 32u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                } else if (T <= 4 && m.N <= 1024u && m.K >= 2048u) {
                    [enc setComputePipelineState:pso_splitk_[fi]];
                    [enc setBuffer:x_buf_ offset:0 atIndex:0];
                    [enc setBuffer:m.buf offset:m.offset atIndex:1];
                    [enc setBuffer:bbuf offset:boff atIndex:2];
                    [enc setBuffer:y_buf_ offset:static_cast<NSUInteger>(y_byte_off) atIndex:3];
                    [enc setBytes:&params length:sizeof(params) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(m.N, static_cast<uint32_t>(T), 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                } else {
                    [enc setComputePipelineState:pso_gemv_[fi]];
                    [enc setBuffer:x_buf_ offset:0 atIndex:0];
                    [enc setBuffer:m.buf offset:m.offset atIndex:1];
                    [enc setBuffer:bbuf offset:boff atIndex:2];
                    [enc setBuffer:y_buf_ offset:static_cast<NSUInteger>(y_byte_off) atIndex:3];
                    [enc setBytes:&params length:sizeof(params) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((m.N + 3u) / 4u, static_cast<uint32_t>(T), 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }
                y_byte_off += static_cast<size_t>(T) * m.N * sizeof(float);
                if (has_bias) b_byte_off += static_cast<size_t>(m.N) * sizeof(float);
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ok = ([cb status] == MTLCommandBufferStatusCompleted);
        }
        if (!ok) return false;

        const uint8_t* yp = static_cast<const uint8_t*>(y_buf_.contents);
        size_t y_byte_off = 0;
        for (int i = 0; i < n; ++i) {
            const MatrixEntry& m = matrices_[static_cast<size_t>(ids[i])];
            const size_t bytes = static_cast<size_t>(T) * m.N * sizeof(float);
            std::memcpy(y[i], yp + y_byte_off, bytes);
            y_byte_off += bytes;
        }
        return true;
    }

    size_t registered_matrices() const override { return matrices_.size(); }
    size_t zero_copy_matrices() const override { return zero_copy_count_; }
    size_t allocated_bytes() const override { return copied_bytes_ + x_cap_ + y_cap_ + bias_cap_; }

private:
    struct MatrixEntry {
        id<MTLBuffer> buf = nil;
        NSUInteger offset = 0;
        GgufMetalFmt fmt = GgufMetalFmt::Q4_K;
        uint32_t K = 0;
        uint32_t N = 0;
    };

    id<MTLComputePipelineState> make_pso(const char* name) {
        id<MTLFunction> fn = [library_ newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            fprintf(stderr, "[generic-metal] missing Metal kernel '%s'\n", name);
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
        if (!pso && err) {
            fprintf(stderr, "[generic-metal] PSO failed for '%s': %s\n", name, [[err localizedDescription] UTF8String]);
        }
        return pso;
    }

    bool ensure_buf(__strong id<MTLBuffer>& buf, size_t& cap, size_t need) {
        if (need <= cap && buf != nil) return true;
        const size_t max_len = static_cast<size_t>([device_ maxBufferLength]);
        if (need > max_len) return false;
        size_t doubled = (cap > max_len / 2u) ? max_len : (cap * 2u);
        size_t alloc = std::min(std::max<size_t>(std::max(need, doubled), 4096u), max_len);
        id<MTLBuffer> next = [device_ newBufferWithLength:alloc options:MTLResourceStorageModeShared];
        if (!next) return false;
        buf = next;
        cap = alloc;
        return true;
    }

    bool ready_ = false;
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLComputePipelineState> pso_gemv_[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_splitk_[4] = {nil, nil, nil, nil};
    id<MTLComputePipelineState> pso_gemm_[4] = {nil, nil, nil, nil};
    id<MTLBuffer> mmap_buf_ = nil;
    const uint8_t* mmap_base_ = nullptr;
    size_t mmap_size_ = 0;
    id<MTLBuffer> x_buf_ = nil;
    size_t x_cap_ = 0;
    id<MTLBuffer> y_buf_ = nil;
    size_t y_cap_ = 0;
    id<MTLBuffer> bias_buf_ = nil;
    size_t bias_cap_ = 0;
    id<MTLBuffer> dummy_bias_ = nil;
    std::vector<MatrixEntry> matrices_;
    size_t zero_copy_count_ = 0;
    size_t copy_budget_ = 0;
    size_t copied_bytes_ = 0;
};

struct MetalGgufAutoRegister {
    MetalGgufAutoRegister() {
        metal_gguf_backend_factory() = []() -> std::unique_ptr<MetalGgufBackend> {
            auto b = std::make_unique<MetalGgufBackendImpl>();
            return b->ready() ? std::move(b) : nullptr;
        };
    }
};

static MetalGgufAutoRegister g_metal_gguf_auto_register;

}

}
