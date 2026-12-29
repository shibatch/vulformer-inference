#include "gemm_backend.hpp"
#include "model_utils.hpp"
#include <stdexcept>
#include <vector>
#include <memory>
#include <atomic>

#ifdef VULFORMER_ENABLE_VULKAN
#include "vulkan_gemm.hpp"
#endif

namespace vulformer {

static std::atomic<uint64_t> g_prepared_gemm_count{0};
uint64_t prepared_gemm_count_for_testing() { return g_prepared_gemm_count.load(); }
void reset_prepared_gemm_count_for_testing() { g_prepared_gemm_count.store(0); }

namespace {

void gemv(float* xout, const float* x, const float* w, int n, int d) {
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) val += w[(size_t)i * n + j] * x[j];
        xout[i] = val;
    }
}

void gemm(float* out, const float* x, const float* w, int n, int d, int b) {
    for (int i = 0; i < b; i++) {
        gemv(out + (size_t)i * d, x + (size_t)i * n, w, n, d);
    }
}

class CpuGemmBackend : public GemmBackend {
public:
    void execute(const GemmHostRequest& request) override {
        if (!request.output || !request.input || !request.weight) {
            std::string msg = "CpuGemmBackend: null pointer in request: ";
            if (!request.output) msg += "output ";
            if (!request.input) msg += "input ";
            if (!request.weight) msg += "weight ";
            throw std::runtime_error(msg);
        }

        gemm(request.output, request.input, request.weight, request.n, request.d, request.b);

        if (request.bias) {
            for (int i = 0; i < request.b; i++) {
                for (int j = 0; j < request.d; j++) {
                    request.output[(size_t)i * request.d + j] += request.bias[j];
                }
            }
        }
    }
};

class VulkanStubGemmBackend : public GemmBackend {
public:
    void execute(const GemmHostRequest&) override {
        throw std::runtime_error("Vulkan GEMM backend is not implemented yet");
    }
};

class CpuPreparedGemmImpl : public PreparedGemmImpl {
public:
  CpuPreparedGemmImpl(const float *weight, const float *bias, int input_dim,
                      int output_dim, const Place &place,
                      const std::string &label, bool bias_initial_accumulator)
      : weight_(weight), bias_(bias), input_dim_(input_dim),
        output_dim_(output_dim), place_(place), label_(label),
        bias_initial_accumulator_(bias_initial_accumulator) {}

  void execute(const PreparedGemmExecutionRequest &request) const override {
    if (!request.output || !request.input) {
      throw std::runtime_error(
          "CpuPreparedGemmImpl::execute: null pointer in request");
    }
    if (request.b <= 0) {
      throw std::runtime_error(
          "CpuPreparedGemmImpl::execute: invalid batch size b=" +
          std::to_string(request.b));
    }

    if (bias_initial_accumulator_) {
      execute_n_range({request.output, request.input,
                       static_cast<std::size_t>(request.b),
                       static_cast<std::size_t>(output_dim_), 0,
                       static_cast<std::size_t>(output_dim_)});
      return;
    }
    GemmHostRequest host_request;
    host_request.output = request.output;
    host_request.input = request.input;
    host_request.weight = weight_;
    host_request.bias = bias_;
    host_request.n = input_dim_;
    host_request.d = output_dim_;
    host_request.b = request.b;
    get_gemm_backend(GemmBackendKind::Cpu)->execute(host_request);
  }

    void execute_n_range(const PreparedGemmNRangeExecutionRequest& request) const override {
        if (!request.output || !request.input || request.row_count == 0 ||
            request.output_row_stride < static_cast<std::size_t>(output_dim_) ||
            request.n_begin >= request.n_end ||
            request.n_end > static_cast<std::size_t>(output_dim_)) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_n_range: invalid request");
        }
        for (std::size_t row = 0; row < request.row_count; ++row) {
            const float* input = request.input + row * static_cast<std::size_t>(input_dim_);
            float* output = request.output + row * request.output_row_stride;
            for (std::size_t n = request.n_begin; n < request.n_end; ++n) {
              float value =
                  bias_initial_accumulator_ && bias_ ? bias_[n] : 0.0f;
              const float *weight =
                  weight_ + n * static_cast<std::size_t>(input_dim_);
              for (int k = 0; k < input_dim_; ++k)
                value += weight[k] * input[k];
              output[n] = bias_initial_accumulator_
                              ? value
                              : value + (bias_ ? bias_[n] : 0.0f);
            }
        }
    }

    void execute_resident(const PreparedGemmResidentExecutionRequest& request) const override {
        if (request.b <= 0) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: invalid batch size b=" + std::to_string(request.b));
        }

        const HostBufferSlice* in_slice = std::get_if<HostBufferSlice>(&request.input);
        const HostBufferSlice* out_slice = std::get_if<HostBufferSlice>(&request.output);

        if (!in_slice || !out_slice) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: CPU backend requires HostBufferSlice");
        }

        if (!in_slice->place.is_cpu() || !out_slice->place.is_cpu()) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: slices must be on CPU");
        }
        if (!place_.is_cpu()) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: PreparedGemm must be on CPU");
        }

        // Validate alignment
        if (in_slice->offset_bytes % sizeof(float) != 0) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: input offset must be aligned to sizeof(float)");
        }
        if (out_slice->offset_bytes % sizeof(float) != 0) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: output offset must be aligned to sizeof(float)");
        }

        // Validate bounds
        size_t needed_in = checked_mul(checked_mul((size_t)request.b, (size_t)input_dim_), sizeof(float));
        size_t needed_out = checked_mul(checked_mul((size_t)request.b, (size_t)output_dim_), sizeof(float));

        if (in_slice->offset_bytes > in_slice->size_bytes || needed_in > in_slice->size_bytes - in_slice->offset_bytes) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: input slice out of bounds");
        }
        if (out_slice->offset_bytes > out_slice->size_bytes || needed_out > out_slice->size_bytes - out_slice->offset_bytes) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: output slice out of bounds");
        }

        if (!in_slice->data || !out_slice->data) {
            throw std::runtime_error("CpuPreparedGemmImpl::execute_resident: null data pointer in slice");
        }

        const float* in_ptr = static_cast<const float*>(in_slice->data) + (in_slice->offset_bytes / sizeof(float));
        float* out_ptr = static_cast<float*>(out_slice->data) + (out_slice->offset_bytes / sizeof(float));

        execute({out_ptr, in_ptr, request.b, {}});
    }

    int input_dim() const override { return input_dim_; }
    int output_dim() const override { return output_dim_; }
    GemmBackendKind backend_kind() const override { return GemmBackendKind::Cpu; }
    const Place& place() const override { return place_; }
    const std::string& label() const override { return label_; }
    const float* borrowed_weight_data() const noexcept override { return weight_; }
    const float* borrowed_bias_data() const noexcept override { return bias_; }
    std::size_t borrowed_weight_size_bytes() const noexcept override {
        return static_cast<std::size_t>(input_dim_) *
               static_cast<std::size_t>(output_dim_) * sizeof(float);
    }

private:
    const float* weight_;
    const float* bias_;
    int input_dim_;
    int output_dim_;
    Place place_;
    std::string label_;
    bool bias_initial_accumulator_;
};

} // namespace

GemmBackendKind default_gemm_backend_kind() {
    return GemmBackendKind::Cpu;
}

GemmBackend* get_gemm_backend(GemmBackendKind kind) {
    static CpuGemmBackend cpu_backend;
    static VulkanStubGemmBackend vulkan_backend;

    switch (kind) {
        case GemmBackendKind::Cpu:
            return &cpu_backend;
        case GemmBackendKind::Vulkan:
            return &vulkan_backend;
    }
    throw std::runtime_error("Unknown GEMM backend kind");
}

PreparedGemm::PreparedGemm(std::shared_ptr<const PreparedGemmImpl> impl) : impl_(std::move(impl)) {}

PreparedGemm PreparedGemm::prepare(const PreparedGemmSpec& spec) {
    g_prepared_gemm_count.fetch_add(1);
    spec.place.validate();

    if (spec.input_dim <= 0 || spec.output_dim <= 0) {
        throw std::runtime_error("PreparedGemm: invalid dimensions input_dim=" + std::to_string(spec.input_dim) +
                                 ", output_dim=" + std::to_string(spec.output_dim));
    }

    if (spec.backend_kind == GemmBackendKind::Cpu) {
        if (!spec.place.is_cpu()) {
            throw std::runtime_error("PreparedGemm: CPU backend requires CPU place");
        }
        if (!spec.place.is_local_only()) {
            throw std::runtime_error("PreparedGemm: CPU backend requires local place for now");
        }

        if (spec.weight_source.kind != WeightSourceKind::BorrowedHostPointer) {
            throw std::runtime_error("PreparedGemm: CPU backend requires BorrowedHostPointer weight source");
        }
        if (!spec.weight_source.borrowed_ptr) {
            throw std::runtime_error("PreparedGemm: BorrowedHostPointer weight source has null pointer");
        }

        const float* weight = spec.weight_source.borrowed_ptr;
        const float* bias = nullptr;

        if (spec.bias_source.kind == WeightSourceKind::BorrowedHostPointer) {
            bias = spec.bias_source.borrowed_ptr;
            if (!bias) {
                throw std::runtime_error("PreparedGemm: BorrowedHostPointer bias source has null pointer");
            }
        } else if (spec.bias_source.kind != WeightSourceKind::None) {
            throw std::runtime_error("PreparedGemm: CPU backend requires BorrowedHostPointer or None bias source");
        }

        return PreparedGemm(std::make_shared<CpuPreparedGemmImpl>(
            weight, bias, spec.input_dim, spec.output_dim, spec.place,
            spec.label, spec.cpu_bias_initial_accumulator));
    } else if (spec.backend_kind == GemmBackendKind::Vulkan) {
#ifdef VULFORMER_ENABLE_VULKAN
        return PreparedGemm(make_vulkan_prepared_gemm_impl(spec));
#else
        throw std::runtime_error("Vulkan support is not enabled in this build");
#endif
    } else {
        throw std::runtime_error("PreparedGemm: unsupported backend kind");
    }
}

void PreparedGemm::execute(const PreparedGemmExecutionRequest& request) const {
    if (!impl_) {
        throw std::runtime_error("PreparedGemm::execute: null implementation");
    }
    impl_->execute(request);
}

void PreparedGemm::execute_n_range(const PreparedGemmNRangeExecutionRequest& request) const {
    if (!impl_)
        throw std::runtime_error("PreparedGemm::execute_n_range: null implementation");
    impl_->execute_n_range(request);
}

void PreparedGemm::execute_resident(const PreparedGemmResidentExecutionRequest& request) const {
    if (!impl_) {
        throw std::runtime_error("PreparedGemm::execute_resident: null implementation");
    }
    impl_->execute_resident(request);
}

int PreparedGemm::input_dim() const {
    if (!impl_) return 0;
    return impl_->input_dim();
}

int PreparedGemm::output_dim() const {
    if (!impl_) return 0;
    return impl_->output_dim();
}

GemmBackendKind PreparedGemm::backend_kind() const {
    if (!impl_) throw std::runtime_error("PreparedGemm::backend_kind: null implementation");
    return impl_->backend_kind();
}

const Place& PreparedGemm::place() const {
    if (!impl_) throw std::runtime_error("PreparedGemm::place: null implementation");
    return impl_->place();
}

const std::string& PreparedGemm::label() const {
    static const std::string empty;
    if (!impl_) return empty;
    return impl_->label();
}

const float* PreparedGemm::borrowed_weight_data() const noexcept {
    return impl_ ? impl_->borrowed_weight_data() : nullptr;
}

const float* PreparedGemm::borrowed_bias_data() const noexcept {
    return impl_ ? impl_->borrowed_bias_data() : nullptr;
}

std::size_t PreparedGemm::borrowed_weight_size_bytes() const noexcept {
    return impl_ ? impl_->borrowed_weight_size_bytes() : 0;
}

const void *PreparedGemm::borrowed_auxiliary_weight_data() const noexcept {
    return impl_ ? impl_->borrowed_auxiliary_weight_data() : nullptr;
}

std::size_t
PreparedGemm::borrowed_auxiliary_weight_size_bytes() const noexcept {
    return impl_ ? impl_->borrowed_auxiliary_weight_size_bytes() : 0;
}

bool PreparedGemm::uses_cpu_block32_int16_input() const noexcept {
  return impl_ && impl_->uses_cpu_block32_int16_input();
}

} // namespace vulformer
