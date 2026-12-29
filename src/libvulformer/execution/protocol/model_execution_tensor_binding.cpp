#include "execution/protocol/model_execution_tensor_binding.hpp"
#include "core/checked/checked.hpp"
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
void validate_desc(const TensorDesc &desc) {
  const auto dtype_size = tensor_dtype_size(desc.dtype);
  if (dtype_size == 0)
    throw std::runtime_error("tensor binding has an unsupported dtype");
  if (desc.shape.empty() || desc.element_count == 0 || desc.byte_size == 0)
    throw std::runtime_error("tensor binding descriptor is invalid");
  std::size_t elements = 1;
  for (const auto dimension : desc.shape) {
    if (dimension <= 0)
      throw std::runtime_error("tensor binding descriptor is invalid");
    const auto next =
        checked::try_multiply(elements, static_cast<std::size_t>(dimension));
    if (!next)
      throw std::runtime_error("tensor binding descriptor is invalid");
    elements = next.value();
  }
  const auto bytes = checked::try_multiply(elements, dtype_size);
  if (elements != desc.element_count || !bytes ||
      bytes.value() != desc.byte_size)
    throw std::runtime_error("tensor binding descriptor metadata mismatch");
}

void validate_tensor_view(const TensorHandle &tensor) {
  if (!tensor.is_valid())
    throw std::runtime_error("tensor binding has no storage");
  validate_desc(tensor.desc());
  const auto dtype_size = tensor_dtype_size(tensor.desc().dtype);
  if (tensor.offset_bytes() % dtype_size != 0)
    throw std::runtime_error("tensor binding offset is not aligned");
  if (tensor.offset_bytes() > tensor.storage()->capacity_bytes() ||
      tensor.accessible_size_bytes() >
          tensor.storage()->capacity_bytes() - tensor.offset_bytes() ||
      tensor.desc().byte_size > tensor.accessible_size_bytes())
    throw std::runtime_error("tensor binding storage range is invalid");
}

} // namespace

ModelExecutionTensorBinding::ModelExecutionTensorBinding(
    TensorHandle tensor, ModelExecutionTensorBindingRole role,
    std::string source_name, bool generated_parameter)
    : tensor_(std::move(tensor)), role_(role),
      source_name_(std::move(source_name)),
      generated_parameter_(generated_parameter) {
  validate();
}
ModelExecutionTensorBinding
ModelExecutionTensorBinding::input(TensorHandle tensor) {
  return {std::move(tensor), ModelExecutionTensorBindingRole::Input};
}
ModelExecutionTensorBinding
ModelExecutionTensorBinding::parameter(TensorHandle tensor) {
  return {std::move(tensor), ModelExecutionTensorBindingRole::Parameter};
}
ModelExecutionTensorBinding
ModelExecutionTensorBinding::parameter(TensorHandle tensor,
                                       std::string source_name) {
  return {std::move(tensor), ModelExecutionTensorBindingRole::Parameter,
          std::move(source_name)};
}
ModelExecutionTensorBinding
ModelExecutionTensorBinding::generated_parameter(TensorHandle tensor) {
  return {std::move(tensor), ModelExecutionTensorBindingRole::Parameter, {},
          true};
}
ModelExecutionTensorBinding
ModelExecutionTensorBinding::output(TensorHandle tensor) {
  return {std::move(tensor), ModelExecutionTensorBindingRole::Output};
}
const TensorHandle &ModelExecutionTensorBinding::tensor() const noexcept {
  return tensor_;
}
ModelExecutionTensorBindingRole
ModelExecutionTensorBinding::role() const noexcept {
  return role_;
}
std::string_view ModelExecutionTensorBinding::source_name() const noexcept {
  return source_name_;
}
bool ModelExecutionTensorBinding::generated_parameter() const noexcept {
  return generated_parameter_;
}
void ModelExecutionTensorBinding::validate() const {
  validate_tensor_view(tensor_);
  if (!source_name_.empty() &&
      role_ != ModelExecutionTensorBindingRole::Parameter)
    throw std::runtime_error("only parameter bindings may retain source names");
  if (generated_parameter_ &&
      (role_ != ModelExecutionTensorBindingRole::Parameter ||
       !source_name_.empty()))
    throw std::runtime_error("generated parameter cannot name a model source");
  switch (role_) {
  case ModelExecutionTensorBindingRole::Input:
  case ModelExecutionTensorBindingRole::Parameter:
  case ModelExecutionTensorBindingRole::Output:
    return;
  }
  throw std::runtime_error("tensor binding role is invalid");
}

bool same_model_execution_tensor_view(const TensorHandle &left,
                                      const TensorHandle &right) noexcept {
  if (!left.is_valid() || !right.is_valid())
    return false;
  return left.storage() == right.storage() && left.desc() == right.desc() &&
         left.desc().element_count == right.desc().element_count &&
         left.desc().byte_size == right.desc().byte_size &&
         left.offset_bytes() == right.offset_bytes() &&
         left.accessible_size_bytes() == right.accessible_size_bytes() &&
         left.place() == right.place() &&
         left.memory_kind() == right.memory_kind();
}

bool model_execution_tensor_views_overlap(const TensorHandle &left,
                                          const TensorHandle &right) noexcept {
  if (!left.is_valid() || !right.is_valid() ||
      left.storage() != right.storage())
    return false;
  // TensorHandle construction and ModelExecutionTensorBinding::validate()
  // prove byte_size <= capacity - offset, so both ends are checked.
  const auto left_begin = left.offset_bytes();
  const auto right_begin = right.offset_bytes();
  const auto left_end = left_begin + left.desc().byte_size;
  const auto right_end = right_begin + right.desc().byte_size;
  return left_begin < right_end && right_begin < left_end;
}

bool is_local_host_pageable_float32_binding(
    const ModelExecutionTensorBinding &binding,
    ModelExecutionTensorBindingRole role, const TensorDesc &expected) noexcept {
  return expected.dtype == TensorDType::Float32 &&
         is_local_host_pageable_activation_binding(binding, role, expected);
}

bool is_local_host_pageable_activation_binding(
    const ModelExecutionTensorBinding &binding,
    ModelExecutionTensorBindingRole role, const TensorDesc &expected) noexcept {
  const auto &tensor = binding.tensor();
  if (!tensor.is_valid() || binding.role() != role ||
      tensor.desc() != expected ||
      (expected.dtype != TensorDType::Float32 &&
       expected.dtype != TensorDType::Float16 &&
       expected.dtype != TensorDType::BFloat16))
    return false;
  const auto &storage = tensor.storage();
  if (!storage || tensor.place() != Place::local_cpu() ||
      tensor.memory_kind() != TensorMemoryKind::HostPageable ||
      !storage->is_host_storage() || !storage->is_host_visible())
    return false;
  const auto *host = storage->host_ptr();
  if (!host || tensor.offset_bytes() > storage->capacity_bytes() ||
      tensor.accessible_size_bytes() >
          storage->capacity_bytes() - tensor.offset_bytes() ||
      tensor.desc().byte_size > tensor.accessible_size_bytes())
    return false;
  const auto address =
      reinterpret_cast<std::uintptr_t>(host + tensor.offset_bytes());
  return address % (expected.dtype == TensorDType::Float32
                        ? alignof(float)
                        : alignof(std::uint16_t)) == 0;
}

void validate_cross_member_tensor_authority(
    std::span<const ModelExecutionTensorAuthoritySet> members) {
  if (members.size() < 2)
    throw std::invalid_argument("cross-member tensor authority needs members");
  for (std::size_t member = 0; member < members.size(); ++member) {
    for (const auto *binding : members[member].writable)
      binding->validate();
    for (const auto *binding : members[member].read_only)
      binding->validate();
    for (const auto *binding : members[member].immutable)
      binding->validate();
    if (members[member].immutable.size() != members.front().immutable.size())
      throw std::runtime_error("cross-member immutable binding count mismatch");
    for (std::size_t index = 0; index < members.front().immutable.size();
         ++index)
      if (!same_model_execution_tensor_view(
              members.front().immutable[index]->tensor(),
              members[member].immutable[index]->tensor()))
        throw std::runtime_error("cross-member immutable binding mismatch");
  }
  for (std::size_t left = 0; left < members.size(); ++left)
    for (std::size_t right = left + 1; right < members.size(); ++right)
      for (const auto *a : members[left].writable)
        for (const auto *b : members[right].writable)
          if (model_execution_tensor_views_overlap(a->tensor(), b->tensor()))
            throw std::runtime_error(
                "cross-member writable tensor views overlap");
  for (std::size_t left = 0; left < members.size(); ++left)
    for (std::size_t right = left + 1; right < members.size(); ++right) {
      for (const auto *writable : members[left].writable)
        for (const auto *read_only : members[right].read_only)
          if (model_execution_tensor_views_overlap(writable->tensor(),
                                                   read_only->tensor()))
            throw std::runtime_error(
                "cross-member writable and read-only tensor views overlap");
      for (const auto *read_only : members[left].read_only)
        for (const auto *writable : members[right].writable)
          if (model_execution_tensor_views_overlap(read_only->tensor(),
                                                   writable->tensor()))
            throw std::runtime_error(
                "cross-member read-only and writable tensor views overlap");
    }
}

ModelExecutionUnitTensorBindings::ModelExecutionUnitTensorBindings(
    ModelExecutionUnitIdentity unit_identity,
    std::optional<ModelExecutionTensorBinding> input,
    ModelExecutionTensorBinding output)
    : unit_identity_(unit_identity), input_(std::move(input)),
      output_(std::move(output)) {
  validate();
}
const ModelExecutionUnitIdentity &
ModelExecutionUnitTensorBindings::unit_identity() const noexcept {
  return unit_identity_;
}
const std::optional<ModelExecutionTensorBinding> &
ModelExecutionUnitTensorBindings::input() const noexcept {
  return input_;
}
const ModelExecutionTensorBinding &
ModelExecutionUnitTensorBindings::output() const noexcept {
  return output_;
}
void ModelExecutionUnitTensorBindings::validate() const {
  if (!unit_identity_.is_valid())
    throw std::runtime_error("unit tensor bindings have an invalid identity");
  output_.validate();
  if (output_.role() != ModelExecutionTensorBindingRole::Output)
    throw std::runtime_error("unit output binding has the wrong role");
  if (input_) {
    input_->validate();
    if (input_->role() != ModelExecutionTensorBindingRole::Input)
      throw std::runtime_error("unit input binding has the wrong role");
    if (model_execution_tensor_views_overlap(input_->tensor(),
                                             output_.tensor()))
      throw std::runtime_error("unit input and output tensor views overlap");
  }
}

ModelExecutionUnitResult::ModelExecutionUnitResult(
    ModelExecutionUnitIdentity unit_identity, TensorHandle output)
    : unit_identity_(unit_identity), output_(std::move(output)) {
  if (!unit_identity_.is_valid())
    throw std::runtime_error("unit result has an invalid identity");
  validate_tensor_view(output_);
}
ModelExecutionUnitResult::ModelExecutionUnitResult(
    ModelExecutionUnitResult &&other) noexcept
    : unit_identity_(other.unit_identity_), output_(std::move(other.output_)) {
  other.unit_identity_ = {};
  other.output_ = {};
}
bool ModelExecutionUnitResult::is_valid() const noexcept {
  return unit_identity_.is_valid() && output_.is_valid();
}
const ModelExecutionUnitIdentity &
ModelExecutionUnitResult::unit_identity() const noexcept {
  return unit_identity_;
}
const TensorHandle &ModelExecutionUnitResult::output() const noexcept {
  return output_;
}

// Transfer the completed unit output without copying its tensor descriptor.
TensorHandle ModelExecutionUnitResult::take_output() && noexcept {
  return std::move(output_);
}
void ModelExecutionUnitResult::validate_against(
    const ModelExecutionUnitTensorBindings &bindings) const {
  if (!is_valid())
    throw std::runtime_error("unit result is moved from or invalid");
  bindings.validate();
  if (unit_identity_ != bindings.unit_identity())
    throw std::runtime_error("unit result identity mismatch");
  if (!same_model_execution_tensor_view(output_, bindings.output().tensor()))
    throw std::runtime_error("unit result output is not the authorized view");
}

} // namespace vulformer
