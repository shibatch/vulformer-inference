#include "execution/request_progression/model_execution_unit_sequence.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include <limits>
#include <stdexcept>

namespace vulformer {
namespace {

ModelExecutionUnitRecipe
checked_sequence_recipe(ModelExecutionRequestId request_id,
                        std::uint64_t layer_count) {
  if (!request_id.is_valid())
    throw std::runtime_error(
        "execution unit sequence requires a valid request");
  return ModelExecutionUnitRecipe(layer_count);
}

} // namespace

ModelExecutionUnitRecipeEntry::ModelExecutionUnitRecipeEntry(
    ModelExecutionUnitKind kind,
    std::optional<std::uint64_t> layer_index) noexcept
    : kind_(kind), layer_index_(layer_index) {}

ModelExecutionUnitKind ModelExecutionUnitRecipeEntry::kind() const noexcept {
  return kind_;
}

std::optional<std::uint64_t>
ModelExecutionUnitRecipeEntry::layer_index() const noexcept {
  return layer_index_;
}

bool ModelExecutionUnitRecipeEntry::operator==(
    const ModelExecutionUnitRecipeEntry &other) const noexcept {
  return kind_ == other.kind_ && layer_index_ == other.layer_index_;
}

ModelExecutionUnitRecipe::ModelExecutionUnitRecipe(std::uint64_t layer_count)
    : layer_count_(layer_count) {
  const auto unit_count = checked::try_add(layer_count_, std::uint64_t{2});
  if (!unit_count)
    throw std::overflow_error("execution unit count overflow");
  unit_count_ = unit_count.value();
}

std::uint64_t ModelExecutionUnitRecipe::layer_count() const noexcept {
  return layer_count_;
}

std::uint64_t ModelExecutionUnitRecipe::unit_count() const noexcept {
  return unit_count_;
}

ModelExecutionUnitRecipeEntry
ModelExecutionUnitRecipe::unit_at(std::uint64_t unit_index) const {
  if (unit_index >= unit_count_)
    throw std::out_of_range("execution unit index is out of range");
  if (unit_index == 0)
    return {ModelExecutionUnitKind::Embedding, {}};
  if (unit_index == unit_count_ - 1)
    return {ModelExecutionUnitKind::Finalization, {}};
  return {ModelExecutionUnitKind::Layer, unit_index - 1};
}

ModelExecutionUnitIdentity
make_embedding_unit_identity(ModelExecutionRequestId request_id) {
  if (!request_id.is_valid())
    throw std::runtime_error("embedding unit requires a valid request");
  return {request_id, 0};
}
ModelExecutionUnitIdentity
make_layer_unit_identity(ModelExecutionRequestId request_id,
                         std::uint64_t layer_index) {
  if (!request_id.is_valid())
    throw std::runtime_error("layer unit requires a valid request");
  if (layer_index == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("layer unit index overflow");
  return {request_id, layer_index + 1};
}
ModelExecutionUnitIdentity
make_finalization_unit_identity(ModelExecutionRequestId request_id,
                                std::uint64_t layer_count) {
  if (!request_id.is_valid())
    throw std::runtime_error("finalization unit requires a valid request");
  if (layer_count > std::numeric_limits<std::uint64_t>::max() - 1)
    throw std::overflow_error("finalization unit index overflow");
  return {request_id, layer_count + 1};
}

ModelExecutionUnitDescriptor::ModelExecutionUnitDescriptor(
    ModelExecutionUnitIdentity identity, ModelExecutionUnitKind kind,
    std::optional<std::uint64_t> layer_index)
    : identity_(identity), kind_(kind), layer_index_(layer_index) {}

const ModelExecutionUnitIdentity &
ModelExecutionUnitDescriptor::identity() const noexcept {
  return identity_;
}
ModelExecutionUnitKind ModelExecutionUnitDescriptor::kind() const noexcept {
  return kind_;
}
std::optional<std::uint64_t>
ModelExecutionUnitDescriptor::layer_index() const noexcept {
  return layer_index_;
}
bool ModelExecutionUnitDescriptor::operator==(
    const ModelExecutionUnitDescriptor &other) const noexcept {
  return identity_ == other.identity_ && kind_ == other.kind_ &&
         layer_index_ == other.layer_index_;
}
void ModelExecutionUnitDescriptor::validate_against(
    const ModelExecutionUnitSequence &sequence) const {
  if (!identity_.is_valid() || identity_.request_id != sequence.request_id())
    throw std::runtime_error("execution unit request identity mismatch");
  if (*this != sequence.unit_at(identity_.unit_index))
    throw std::runtime_error("execution unit descriptor is not canonical");
}

ModelExecutionUnitSequence::ModelExecutionUnitSequence(
    ModelExecutionRequestId request_id, std::uint64_t layer_count)
    : request_id_(request_id),
      recipe_(checked_sequence_recipe(request_id, layer_count)) {}
ModelExecutionRequestId
ModelExecutionUnitSequence::request_id() const noexcept {
  return request_id_;
}
std::uint64_t ModelExecutionUnitSequence::layer_count() const noexcept {
  return recipe_.layer_count();
}
std::uint64_t ModelExecutionUnitSequence::unit_count() const noexcept {
  return recipe_.unit_count();
}
ModelExecutionUnitDescriptor
ModelExecutionUnitSequence::unit_at(std::uint64_t unit_index) const {
  const auto entry = recipe_.unit_at(unit_index);
  switch (entry.kind()) {
  case ModelExecutionUnitKind::Embedding:
    return {make_embedding_unit_identity(request_id_), entry.kind(), {}};
  case ModelExecutionUnitKind::Layer:
    return {make_layer_unit_identity(request_id_, *entry.layer_index()),
            entry.kind(), entry.layer_index()};
  case ModelExecutionUnitKind::Finalization:
    return {make_finalization_unit_identity(request_id_, recipe_.layer_count()),
            entry.kind(),
            {}};
  }
  ::vulformer::process_fatal_invariant("model execution unit sequence invariant");
}

} // namespace vulformer
