#include "execution/model_instance/transformer_weight_parameter.hpp"
#include "core/checked/checked.hpp"

#include <bit>
#include <stdexcept>
#include <utility>

namespace vulformer {

// Matrix byte geometry comes from the tensor owner. Adding the source's base
// offset preserves subviews; the returned handle keeps that storage alive.
TransformerWeightParameter
bind_transformer_float32_expert_plane(const ModelExecutionTensorBinding &source,
                                      std::size_t expert_index) {
  source.validate();
  const auto &tensor = source.tensor();
  const auto &shape = tensor.desc().shape;
  if (source.role() != ModelExecutionTensorBindingRole::Parameter ||
      tensor.desc().dtype != TensorDType::Float32 || shape.size() != 3 ||
      shape[0] <= 0 || shape[1] <= 0 || shape[2] <= 0 ||
      std::cmp_greater_equal(expert_index, shape[0]))
    throw std::invalid_argument("invalid retained Float32 expert geometry");
  const auto matrix = TensorDesc::f32({shape[1], shape[2]});
  const auto relative = checked::try_multiply(expert_index, matrix.byte_size);
  const auto offset =
      relative ? checked::try_add(tensor.offset_bytes(), relative.value())
               : checked::Result<std::size_t>::failure();
  if (!offset)
    throw std::invalid_argument("retained Float32 expert range overflows");
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(matrix, tensor.storage(), offset.value(), matrix.byte_size),
      std::string(source.source_name()));
}

TransformerBf16WeightBinding::TransformerBf16WeightBinding(
    std::shared_ptr<const std::vector<std::uint8_t>> owner,
    std::string tensor_name, std::size_t logical_n, std::size_t logical_k)
    : TransformerBf16WeightBinding(
          std::static_pointer_cast<const void>(owner),
          owner ? owner->data() : nullptr, owner ? owner->size() : 0,
          std::move(tensor_name), logical_n, logical_k) {}

TransformerBf16WeightBinding::TransformerBf16WeightBinding(
    std::shared_ptr<const void> owner, const std::uint8_t *payload,
    std::size_t payload_bytes, std::string tensor_name, std::size_t logical_n,
    std::size_t logical_k)
    : owner_(std::move(owner)), payload_(payload),
      payload_bytes_(payload_bytes), tensor_name_(std::move(tensor_name)),
      logical_n_(logical_n), logical_k_(logical_k) {
  const auto elements = checked::try_multiply(logical_n_, logical_k_);
  const auto bytes =
      elements ? checked::try_multiply(elements.value(), std::size_t{2})
               : checked::Result<std::size_t>::failure();
  if (!owner_ || !payload_ || tensor_name_.empty() || !logical_n_ ||
      !logical_k_ || !bytes || payload_bytes_ != bytes.value())
    throw std::invalid_argument("invalid retained BF16 weight binding");
}

const std::shared_ptr<const void> &
TransformerBf16WeightBinding::owner() const noexcept {
  return owner_;
}
std::string_view TransformerBf16WeightBinding::tensor_name() const noexcept {
  return tensor_name_;
}
std::size_t TransformerBf16WeightBinding::logical_n() const noexcept {
  return logical_n_;
}
std::size_t TransformerBf16WeightBinding::logical_k() const noexcept {
  return logical_k_;
}
const std::uint8_t *
TransformerBf16WeightBinding::payload_data() const noexcept {
  return payload_;
}
std::size_t TransformerBf16WeightBinding::payload_bytes() const noexcept {
  return payload_bytes_;
}
float TransformerBf16WeightBinding::value(std::size_t index) const noexcept {
  const auto offset = index * 2;
  const auto bits = (static_cast<std::uint32_t>(payload_[offset]) |
                     (static_cast<std::uint32_t>(payload_[offset + 1]) << 8U))
                    << 16U;
  return std::bit_cast<float>(bits);
}
std::vector<float> TransformerBf16WeightBinding::to_float32() const {
  std::vector<float> result(logical_n_ * logical_k_);
  for (std::size_t index = 0; index < result.size(); ++index)
    result[index] = value(index);
  return result;
}

TransformerWeightParameter::TransformerWeightParameter(
    ModelExecutionTensorBinding binding)
    : value_(std::move(binding)) {}

TransformerWeightParameter::TransformerWeightParameter(
    PackedGgufWeightBinding binding)
    : value_(std::move(binding)) {
  if (!std::get<PackedGgufWeightBinding>(value_).is_valid())
    throw std::invalid_argument("invalid Transformer packed parameter");
}

TransformerWeightParameter::TransformerWeightParameter(
    TransformerBf16WeightBinding binding)
    : value_(std::move(binding)) {}

bool TransformerWeightParameter::is_packed() const noexcept {
  return std::holds_alternative<PackedGgufWeightBinding>(value_);
}
bool TransformerWeightParameter::is_bf16() const noexcept {
  return std::holds_alternative<TransformerBf16WeightBinding>(value_);
}

bool TransformerWeightParameter::same_source(
    const TransformerWeightParameter &other) const noexcept {
  if (const auto *left = std::get_if<ModelExecutionTensorBinding>(&value_)) {
    const auto *right = std::get_if<ModelExecutionTensorBinding>(&other.value_);
    return right &&
           same_model_execution_tensor_view(left->tensor(), right->tensor());
  }
  if (const auto *left = std::get_if<PackedGgufWeightBinding>(&value_)) {
    const auto *right = std::get_if<PackedGgufWeightBinding>(&other.value_);
    return right && left->tensor_identity() == right->tensor_identity() &&
           left->storage_offset() == right->storage_offset() &&
           left->payload_bytes() == right->payload_bytes();
  }
  const auto *left = std::get_if<TransformerBf16WeightBinding>(&value_);
  const auto *right = std::get_if<TransformerBf16WeightBinding>(&other.value_);
  return right && left->owner() == right->owner() &&
         left->payload_data() == right->payload_data() &&
         left->payload_bytes() == right->payload_bytes() &&
         left->logical_n() == right->logical_n() &&
         left->logical_k() == right->logical_k();
}

std::string_view TransformerWeightParameter::source_name() const noexcept {
  if (const auto *packed = std::get_if<PackedGgufWeightBinding>(&value_))
    return packed->tensor_name();
  if (const auto *bf16 = std::get_if<TransformerBf16WeightBinding>(&value_))
    return bf16->tensor_name();
  return std::get<ModelExecutionTensorBinding>(value_).source_name();
}

std::size_t TransformerWeightParameter::logical_k() const {
  if (const auto *packed = std::get_if<PackedGgufWeightBinding>(&value_))
    return packed->logical_k();
  if (const auto *bf16 = std::get_if<TransformerBf16WeightBinding>(&value_))
    return bf16->logical_k();
  const auto &shape =
      std::get<ModelExecutionTensorBinding>(value_).tensor().desc().shape;
  if (shape.size() != 2 || shape[1] <= 0)
    throw std::runtime_error("invalid Transformer Float32 parameter shape");
  return static_cast<std::size_t>(shape[1]);
}

std::size_t TransformerWeightParameter::logical_n() const {
  if (const auto *packed = std::get_if<PackedGgufWeightBinding>(&value_))
    return packed->logical_n();
  if (const auto *bf16 = std::get_if<TransformerBf16WeightBinding>(&value_))
    return bf16->logical_n();
  const auto &shape =
      std::get<ModelExecutionTensorBinding>(value_).tensor().desc().shape;
  if (shape.size() != 2 || shape[0] <= 0)
    throw std::runtime_error("invalid Transformer Float32 parameter shape");
  return static_cast<std::size_t>(shape[0]);
}

// Resolve one row selection from the validated retained matrix extent. Encoded
// rows keep their physical padding; no provider or architecture reconstructs
// block geometry or detaches the view from its original source lifetime.
TransformerWeightParameter
TransformerWeightParameter::row_subrange(std::size_t begin,
                                         std::size_t count) const {
  const auto *float32 = float32_binding_if();
  if (float32) {
    float32->validate();
    if (float32->role() != ModelExecutionTensorBindingRole::Parameter ||
        float32->tensor().desc().dtype != TensorDType::Float32)
      throw std::invalid_argument(
          "invalid retained Transformer Float32 matrix");
  }
  const auto n = logical_n();
  const auto k = logical_k();
  if (!count || begin >= n || count > n - begin)
    throw std::invalid_argument("invalid retained Transformer row range");
  const auto source_bytes = is_packed() ? packed_binding().payload_bytes()
                            : is_bf16() ? bf16_binding().payload_bytes()
                                        : float32->tensor().desc().byte_size;
  const auto row_bytes = source_bytes / n;
  const auto relative = checked::try_multiply(begin, row_bytes);
  const auto bytes = checked::try_multiply(count, row_bytes);
  if (!relative || !bytes)
    throw std::invalid_argument("retained Transformer row range overflows");
  if (is_packed())
    return packed_binding().retained_row_subrange(count, relative.value(),
                                                  bytes.value());
  if (is_bf16()) {
    const auto &source = bf16_binding();
    return TransformerBf16WeightBinding(
        source.owner(), source.payload_data() + relative.value(), bytes.value(),
        std::string(source.tensor_name()), count, k);
  }
  const auto &source = float32->tensor();
  const auto offset = checked::try_add(source.offset_bytes(), relative.value());
  if (!offset)
    throw std::invalid_argument("retained Transformer row range overflows");
  const auto matrix = TensorDesc::f32(
      {static_cast<std::int64_t>(count), static_cast<std::int64_t>(k)});
  return ModelExecutionTensorBinding::parameter(
      TensorHandle(matrix, source.storage(), offset.value(), bytes.value()),
      std::string(float32->source_name()));
}

const TensorHandle &TransformerWeightParameter::tensor() const {
  return float32_binding().tensor();
}

const ModelExecutionTensorBinding &
TransformerWeightParameter::float32_binding() const {
  const auto *binding = std::get_if<ModelExecutionTensorBinding>(&value_);
  if (!binding)
    throw std::logic_error("Transformer parameter is not Float32");
  return *binding;
}

const ModelExecutionTensorBinding *
TransformerWeightParameter::float32_binding_if() const noexcept {
  return std::get_if<ModelExecutionTensorBinding>(&value_);
}

const PackedGgufWeightBinding &
TransformerWeightParameter::packed_binding() const {
  const auto *binding = std::get_if<PackedGgufWeightBinding>(&value_);
  if (!binding)
    throw std::logic_error("Transformer parameter is not packed");
  return *binding;
}

const TransformerBf16WeightBinding &
TransformerWeightParameter::bf16_binding() const {
  const auto *binding = std::get_if<TransformerBf16WeightBinding>(&value_);
  if (!binding)
    throw std::logic_error("Transformer parameter is not retained BF16");
  return *binding;
}

} // namespace vulformer
