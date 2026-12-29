#pragma once

#include "place.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <variant>

#ifdef VULFORMER_ENABLE_VULKAN
#include "vulkan_runtime.hpp"
#endif

namespace vulformer {

struct CpuBlock32Int16;
class TensorStorage;

enum class GemmBackendKind {
    Cpu,
    Vulkan
};

GemmBackendKind default_gemm_backend_kind();

struct GemmHostRequest {
    float* output = nullptr;
    const float* input = nullptr;
    const float* weight = nullptr;
    const float* bias = nullptr; // Optional bias added to each row of output
    int n = 0; // Input dimension
    int d = 0; // Output dimension
    int b = 0; // Batch size
    std::string label;

    // Documentation:
    // This request represents an immediate synchronous host GEMM operation:
    // output = input * weight^T + bias
    // where input is (b x n), weight is (d x n), bias is (d), and output is (b x d).
    // Raw pointers are borrowed and must not be stored for delayed execution.
    // They are valid only for the duration of the GEMM call.
    // This request does not imply GPU buffer ownership.
};

enum class WeightSourceKind {
    None,
    BorrowedHostPointer,
    FileTensor,
    ModelTensor,
    TransferredBytes,
};

struct WeightSource {
    WeightSourceKind kind = WeightSourceKind::None;
    const float* borrowed_ptr = nullptr;
    std::string path;
    std::string tensor_name;

    static WeightSource none() {
        return WeightSource{};
    }

    static WeightSource borrowed_host_pointer(const float* data) {
        WeightSource src;
        src.kind = WeightSourceKind::BorrowedHostPointer;
        src.borrowed_ptr = data;
        return src;
    }

    // Future: factory methods for FileTensor, ModelTensor, etc.
};

struct PreparedGemmSpec {
    Place place;
    GemmBackendKind backend_kind = default_gemm_backend_kind();
    WeightSource weight_source;
    WeightSource bias_source;
    int input_dim = 0;
    int output_dim = 0;
    std::string label;
    // CPU source arithmetic may include bias in the initial accumulator.
    // Default dense semantics add it after the ordered dot product.
    bool cpu_bias_initial_accumulator = false;
};

struct PreparedGemmExecutionRequest {
    float* output = nullptr;
    const float* input = nullptr;
    int b = 0; // Batch size
    std::string label;

    // Documentation:
    // This request represents an immediate synchronous execution of a prepared GEMM/projection.
    // The weight, bias, and dimensions are already known by the PreparedGemm instance.
    // Raw pointers are borrowed only for the duration of the call.
};

struct PreparedGemmNRangeExecutionRequest {
    float* output = nullptr;
    const float* input = nullptr;
    std::size_t row_count = 0;
    std::size_t output_row_stride = 0;
    std::size_t n_begin = 0;
    std::size_t n_end = 0;
    std::span<const CpuBlock32Int16> converted_input;
};

struct HostBufferSlice {
    Place place = Place::local_cpu();
    void* data = nullptr;
    std::size_t offset_bytes = 0;
    std::size_t size_bytes = 0;
};

#ifdef VULFORMER_ENABLE_VULKAN
struct VulkanBufferSlice {
    Place place;
    VulkanDeviceBuffer buffer;
    std::size_t offset_bytes = 0;
    std::size_t size_bytes = 0;
    // A lowered tensor slice pins its exact pool range through the last
    // prepared command reader. Direct-buffer slices leave this empty.
    std::shared_ptr<TensorStorage> retained_storage;
};
#endif

using PreparedGemmBufferSlice = std::variant<
    HostBufferSlice
#ifdef VULFORMER_ENABLE_VULKAN
    , VulkanBufferSlice
#endif
>;

struct PreparedGemmResidentExecutionRequest {
    PreparedGemmBufferSlice input;
    PreparedGemmBufferSlice output;
    int b = 0; // Batch size
    std::string label;
};

class PreparedGemmImpl {
public:
    virtual ~PreparedGemmImpl() = default;
    virtual void execute(const PreparedGemmExecutionRequest& request) const = 0;
    virtual void execute_n_range(const PreparedGemmNRangeExecutionRequest& request) const = 0;
    virtual void execute_resident(const PreparedGemmResidentExecutionRequest& request) const = 0;
    virtual bool uses_cpu_block32_int16_input() const noexcept { return false; }
    virtual int input_dim() const = 0;
    virtual int output_dim() const = 0;
    virtual GemmBackendKind backend_kind() const = 0;
    virtual const Place& place() const = 0;
    virtual const std::string& label() const = 0;
    // CPU adapters use these optional bindings to reject asynchronous scratch
    // aliases before admission. Backends that own or copy their weights need
    // not expose storage.
    virtual const float* borrowed_weight_data() const noexcept { return nullptr; }
    virtual const float* borrowed_bias_data() const noexcept { return nullptr; }
    virtual std::size_t borrowed_weight_size_bytes() const noexcept { return 0; }
    virtual const void* borrowed_auxiliary_weight_data() const noexcept {
        return nullptr;
    }
    virtual std::size_t borrowed_auxiliary_weight_size_bytes() const noexcept {
        return 0;
    }
};

class PreparedGemm {
public:
    PreparedGemm() = default;
    explicit PreparedGemm(std::shared_ptr<const PreparedGemmImpl> impl);

    static PreparedGemm prepare(const PreparedGemmSpec& spec);

    void execute(const PreparedGemmExecutionRequest& request) const;
    void execute_n_range(const PreparedGemmNRangeExecutionRequest& request) const;
    void execute_resident(const PreparedGemmResidentExecutionRequest& request) const;

    explicit operator bool() const { return static_cast<bool>(impl_); }

    bool uses_cpu_block32_int16_input() const noexcept;

    // Getters for metadata
    int input_dim() const;
    int output_dim() const;
    GemmBackendKind backend_kind() const;
    const Place& place() const;
    const std::string& label() const;
    const float* borrowed_weight_data() const noexcept;
    const float* borrowed_bias_data() const noexcept;
    std::size_t borrowed_weight_size_bytes() const noexcept;
    const void* borrowed_auxiliary_weight_data() const noexcept;
    std::size_t borrowed_auxiliary_weight_size_bytes() const noexcept;

private:
    std::shared_ptr<const PreparedGemmImpl> impl_;
};

class GemmBackend {
public:
    virtual ~GemmBackend() = default;
    virtual void execute(const GemmHostRequest& request) = 0;
};

// Internal factory to get the selected backend instance.
GemmBackend* get_gemm_backend(GemmBackendKind kind);

} // namespace vulformer
