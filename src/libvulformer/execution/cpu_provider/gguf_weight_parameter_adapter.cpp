#include "execution/cpu_provider/gguf_weight_parameter_adapter.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/direct_packed_gguf_cpu.hpp"

#include <stdexcept>

namespace vulformer {

// Preserve the canonical descriptor and its source lifetime. Representation
// selects an existing binding owner; it never selects architecture arithmetic.
TransformerWeightParameter make_transformer_packed_gguf_weight_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor, PackedGgufTensorRole role) {
  if (tensor.ggml_type == 30) {
    const auto view = package->bytes(tensor).bytes();
    if (tensor.logical_shape.size() != 2)
      throw std::invalid_argument("retained BF16 GGUF weight is not a matrix");
    std::shared_ptr<const void> owner(package->storage_owner(), view.data());
    return TransformerWeightParameter(TransformerBf16WeightBinding(
        std::move(owner), view.data(), view.size(), tensor.name,
        static_cast<std::size_t>(tensor.logical_shape[1]),
        static_cast<std::size_t>(tensor.logical_shape[0])));
  }
  if (tensor.classification == PackedGgufTensorClass::RetainedFloating)
    return TransformerWeightParameter(
        bind_q3_1_retained_float32_parameter(package, tensor));
  return TransformerWeightParameter(bind_packed_gguf_weight(
      make_packed_gguf_binding_request(package, tensor, role)));
}

ModelExecutionTensorBinding make_transformer_retained_gguf_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor) {
  return bind_retained_gguf_float32_parameter(package, tensor);
}

ModelExecutionTensorBinding make_transformer_materialized_gguf_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor) {
  return materialize_gguf_float32_parameter(package, tensor);
}

PackedGgufWeightBinding make_transformer_packed_gguf_expert_binding(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor, PackedGgufTensorRole role,
    std::size_t expert_index) {
  return bind_packed_gguf_weight(make_packed_gguf_expert_binding_request(
      package, tensor, role, expert_index));
}

// A floating expert plane aliases the same validated three-dimensional source
// as a packed plane. Its exact offset remains part of physical compatibility.
TransformerWeightParameter make_transformer_gguf_expert_weight_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor, PackedGgufTensorRole role,
    std::size_t expert_index) {
  if (!package || tensor.logical_shape.size() != 3 || tensor.role != role ||
      expert_index >= tensor.logical_shape[2])
    throw std::invalid_argument("invalid retained GGUF expert geometry");
  if (tensor.ggml_type != 0 && tensor.ggml_type != 30)
    return make_transformer_packed_gguf_expert_binding(package, tensor, role,
                                                       expert_index);
  if (tensor.ggml_type == 0)
    return bind_transformer_float32_expert_plane(
        bind_q3_1_retained_float32_parameter(package, tensor), expert_index);
  const auto elements =
      checked::try_multiply(tensor.logical_shape[0], tensor.logical_shape[1]);
  const auto plane_bytes =
      elements ? checked::try_multiply(elements.value(), std::uint64_t{2})
               : checked::Result<std::uint64_t>::failure();
  const auto n = checked::try_narrow<std::int64_t>(tensor.logical_shape[1]);
  const auto k = checked::try_narrow<std::int64_t>(tensor.logical_shape[0]);
  const auto bytes = plane_bytes
                         ? checked::try_narrow<std::size_t>(plane_bytes.value())
                         : checked::Result<std::size_t>::failure();
  const auto offset = bytes ? checked::try_multiply(bytes.value(), expert_index)
                            : checked::Result<std::size_t>::failure();
  if (!n || !k || !bytes || !offset)
    throw std::invalid_argument("retained GGUF expert range overflows");
  const auto view =
      package->bytes(tensor).bytes().subspan(offset.value(), bytes.value());
  std::shared_ptr<const void> owner(package->storage_owner(), view.data());
  return TransformerBf16WeightBinding(
      std::move(owner), view.data(), view.size(), tensor.name,
      static_cast<std::size_t>(n.value()), static_cast<std::size_t>(k.value()));
}

} // namespace vulformer
