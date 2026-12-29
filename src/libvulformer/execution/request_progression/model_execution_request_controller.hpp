#pragma once

#include "execution/request_progression/model_execution_unit_sequence.hpp"

namespace vulformer {

enum class ModelExecutionRequestControllerState { Ready, Terminal, MovedFrom };

class ModelExecutionRequestController {
public:
  explicit ModelExecutionRequestController(ModelExecutionUnitSequence sequence);
  ModelExecutionRequestController(const ModelExecutionRequestController &) =
      delete;
  ModelExecutionRequestController &
  operator=(const ModelExecutionRequestController &) = delete;
  ModelExecutionRequestController(
      ModelExecutionRequestController &&other) noexcept;
  ModelExecutionRequestController &
  operator=(ModelExecutionRequestController &&other) noexcept;

  ModelExecutionRequestControllerState state() const noexcept;
  bool is_terminal() const noexcept;
  const ModelExecutionUnitSequence &sequence() const noexcept;
  std::uint64_t completed_unit_count() const noexcept;
  std::uint64_t total_unit_count() const noexcept;
  ModelExecutionUnitDescriptor current_unit() const;
  ModelExecutionUnitIdentity current_unit_identity() const;
  void
  accept_current_unit_candidate(const ModelExecutionUnitCandidate &candidate);

private:
  friend class ModelExecutionRequestRuntimeController;
  // Advances physically completed, prevalidated units through an inclusive
  // endpoint. The runtime owner validates the sealed semantic program and
  // endpoint binding before invoking this.
  void commit_prevalidated_through_unit(std::size_t last_unit_index) noexcept;
  void validate_current_unit_candidate(
      const ModelExecutionUnitCandidate &candidate) const;
  void commit_validated_current_unit_candidate() noexcept;
  void require_ready() const;
  ModelExecutionUnitSequence sequence_;
  ModelExecutionRequestControllerState state_ =
      ModelExecutionRequestControllerState::Ready;
  std::uint64_t completed_unit_count_ = 0;
};

} // namespace vulformer
