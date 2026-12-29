#pragma once

#include "execution/model_instance/packed_gguf_weight_binding.hpp"
#include "execution/protocol/model_execution_tensor_binding.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vulformer {

// One retained matrix representation shared by architecture packages and
// numerical providers. It carries source facts and lifetime only; provider
// adapters prepare execution without adding operations to this representation.
class TransformerBf16WeightBinding final {
public:
  TransformerBf16WeightBinding(
      std::shared_ptr<const std::vector<std::uint8_t>> owner,
      std::string tensor_name, std::size_t logical_n, std::size_t logical_k);
  TransformerBf16WeightBinding(std::shared_ptr<const void> owner,
                               const std::uint8_t *payload,
                               std::size_t payload_bytes,
                               std::string tensor_name, std::size_t logical_n,
                               std::size_t logical_k);
  const std::shared_ptr<const void> &owner() const noexcept;
  std::string_view tensor_name() const noexcept;
  std::size_t logical_n() const noexcept;
  std::size_t logical_k() const noexcept;
  const std::uint8_t *payload_data() const noexcept;
  std::size_t payload_bytes() const noexcept;
  float value(std::size_t index) const noexcept;
  std::vector<float> to_float32() const;

private:
  std::shared_ptr<const void> owner_;
  const std::uint8_t *payload_ = nullptr;
  std::size_t payload_bytes_ = 0;
  std::string tensor_name_;
  std::size_t logical_n_ = 0;
  std::size_t logical_k_ = 0;
};

// Matrix storage varies independently of architecture semantics and backend.
class TransformerWeightParameter {
public:
  TransformerWeightParameter() = delete;
  TransformerWeightParameter(ModelExecutionTensorBinding binding);
  TransformerWeightParameter(PackedGgufWeightBinding binding);
  TransformerWeightParameter(TransformerBf16WeightBinding binding);

  bool is_packed() const noexcept;
  bool is_bf16() const noexcept;
  bool same_source(const TransformerWeightParameter &other) const noexcept;
  std::string_view source_name() const noexcept;
  std::size_t logical_k() const;
  std::size_t logical_n() const;
  // Select contiguous logical rows, retaining the original source and exact
  // byte span for every representation. Nested views keep the same root.
  TransformerWeightParameter row_subrange(std::size_t begin,
                                          std::size_t count) const;
  const TensorHandle &tensor() const;
  const ModelExecutionTensorBinding &float32_binding() const;
  const ModelExecutionTensorBinding *float32_binding_if() const noexcept;
  const PackedGgufWeightBinding &packed_binding() const;
  const TransformerBf16WeightBinding &bf16_binding() const;

private:
  std::variant<ModelExecutionTensorBinding, PackedGgufWeightBinding,
               TransformerBf16WeightBinding>
      value_;
};

// Binds one expert-major Float32 matrix without copying its source plane.
// The view retains the original storage and its exact subrange identity.
TransformerWeightParameter
bind_transformer_float32_expert_plane(const ModelExecutionTensorBinding &source,
                                      std::size_t expert_index);

} // namespace vulformer
