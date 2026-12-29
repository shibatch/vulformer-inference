#pragma once

#include "execution/model_instance/transformer_weight_parameter.hpp"

namespace vulformer {

// Converts one validated GGUF tensor into the common Transformer weight
// representation. Packed source validation belongs to the lower model-weight
// owner; floating materialization delegates to the common CPU provider.
TransformerWeightParameter make_transformer_packed_gguf_weight_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor, PackedGgufTensorRole role);

// Retains one Float32 GGUF parameter through the common packed-source binding
// owner used by Transformer profile adapters.
ModelExecutionTensorBinding make_transformer_retained_gguf_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor);

// Materializes a validated GGUF matrix only when a Transformer operation
// requires a Float32 parameter view, keeping decoding below package adapters.
ModelExecutionTensorBinding make_transformer_materialized_gguf_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor);

// Resolves one expert submatrix through the same common packed-source owner.
PackedGgufWeightBinding make_transformer_packed_gguf_expert_binding(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor, PackedGgufTensorRole role,
    std::size_t expert_index);

TransformerWeightParameter make_transformer_gguf_expert_weight_parameter(
    const std::shared_ptr<const PackedGgufModelPackage> &package,
    const PackedGgufTensorDescriptor &tensor, PackedGgufTensorRole role,
    std::size_t expert_index);

} // namespace vulformer
