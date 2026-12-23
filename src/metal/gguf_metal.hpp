#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink {

class MetalGgufBackend {
public:
    virtual ~MetalGgufBackend() = default;
    virtual bool ready() const = 0;
    virtual std::string device_name() const = 0;
    virtual bool attach_host_mapping(const void* base, size_t size) = 0;
    virtual void set_copy_budget(size_t max_bytes) = 0;
    virtual int register_matrix(uint32_t ggml_type, const void* data, int64_t K, int64_t N) = 0;
    virtual bool matmul(int id, const float* x, int T, float* y, const std::vector<float>* bias) = 0;
    virtual bool matmul_group(const int* ids, int n, const float* x, int T, float* const* y,
                              const std::vector<float>* const* bias) = 0;
    virtual size_t registered_matrices() const = 0;
    virtual size_t zero_copy_matrices() const = 0;
    virtual size_t allocated_bytes() const = 0;
};

using MetalGgufFactoryFn = std::unique_ptr<MetalGgufBackend>(*)();

inline MetalGgufFactoryFn& metal_gguf_backend_factory() {
    static MetalGgufFactoryFn fn = nullptr;
    return fn;
}

inline std::unique_ptr<MetalGgufBackend> create_metal_gguf_backend() {
    MetalGgufFactoryFn fn = metal_gguf_backend_factory();
    return fn ? fn() : nullptr;
}

}
