#pragma once

#include "execution/protocol/model_execution_task_identity.hpp"
#include <cstdint>
#include <optional>

namespace vulformer {

enum class ModelExecutionUnitKind { Embedding, Layer, Finalization };

class ModelExecutionUnitRecipeEntry {
public:
  ModelExecutionUnitKind kind() const noexcept;
  std::optional<std::uint64_t> layer_index() const noexcept;
  bool operator==(const ModelExecutionUnitRecipeEntry &other) const noexcept;

private:
  ModelExecutionUnitRecipeEntry(
      ModelExecutionUnitKind kind,
      std::optional<std::uint64_t> layer_index) noexcept;
  friend class ModelExecutionUnitRecipe;

  ModelExecutionUnitKind kind_ = ModelExecutionUnitKind::Embedding;
  std::optional<std::uint64_t> layer_index_;
};

class ModelExecutionUnitRecipe {
public:
  explicit ModelExecutionUnitRecipe(std::uint64_t layer_count);

  std::uint64_t layer_count() const noexcept;
  std::uint64_t unit_count() const noexcept;
  ModelExecutionUnitRecipeEntry unit_at(std::uint64_t unit_index) const;

private:
  std::uint64_t layer_count_ = 0;
  std::uint64_t unit_count_ = 0;
};

ModelExecutionUnitIdentity
make_embedding_unit_identity(ModelExecutionRequestId request_id);
ModelExecutionUnitIdentity
make_layer_unit_identity(ModelExecutionRequestId request_id,
                         std::uint64_t layer_index);
ModelExecutionUnitIdentity
make_finalization_unit_identity(ModelExecutionRequestId request_id,
                                std::uint64_t layer_count);

class ModelExecutionUnitSequence;

class ModelExecutionUnitDescriptor {
public:
  const ModelExecutionUnitIdentity &identity() const noexcept;
  ModelExecutionUnitKind kind() const noexcept;
  std::optional<std::uint64_t> layer_index() const noexcept;
  void validate_against(const ModelExecutionUnitSequence &sequence) const;
  bool operator==(const ModelExecutionUnitDescriptor &other) const noexcept;

private:
  ModelExecutionUnitDescriptor(ModelExecutionUnitIdentity identity,
                               ModelExecutionUnitKind kind,
                               std::optional<std::uint64_t> layer_index);
  friend class ModelExecutionUnitSequence;
  friend struct ModelExecutionUnitDescriptorTestPeer;

  ModelExecutionUnitIdentity identity_;
  ModelExecutionUnitKind kind_ = ModelExecutionUnitKind::Embedding;
  std::optional<std::uint64_t> layer_index_;
};

class ModelExecutionUnitSequence {
public:
  ModelExecutionUnitSequence(ModelExecutionRequestId request_id,
                             std::uint64_t layer_count);

  ModelExecutionRequestId request_id() const noexcept;
  std::uint64_t layer_count() const noexcept;
  std::uint64_t unit_count() const noexcept;
  ModelExecutionUnitDescriptor unit_at(std::uint64_t unit_index) const;

private:
  ModelExecutionRequestId request_id_;
  ModelExecutionUnitRecipe recipe_;
};

struct ModelExecutionUnitCandidate {
  ModelExecutionUnitDescriptor unit;
};

} // namespace vulformer
