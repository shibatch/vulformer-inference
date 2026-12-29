#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/transformer_attention_provider.hpp"
#include "scheduler/serving_scheduler_core.hpp"
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace vulformer {
struct TransformerVulkanLayerBatchMember;

// Immutable invocation geometry, borrowed from already prepared providers.
// This description neither mints grants nor owns scheduler settlement.
class TransformerCohortRowPlan {
public:
  enum class OutputPolicy { None, LastRow, AllRows };

  class Input {
  public:
    Input(TransformerVulkanLayerBatchMember layer, std::size_t caller_index,
          OutputPolicy policy,
          std::optional<ModelExecutionTensorBinding> output = std::nullopt);
    Input(const Input &) = delete;
    Input &operator=(const Input &) = delete;
    Input(Input &&) noexcept = default;
    Input &operator=(Input &&) = delete;

    const ServingOperation &operation() const noexcept { return operation_; }
    std::size_t layer() const noexcept { return layer_; }
    std::span<const int> positions() const noexcept { return positions_; }
    const std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention> &
    cpu_attention() const noexcept {
      return cpu_attention_;
    }
    const std::optional<GpuResidentTransformerAttentionPlan> &
    gpu_attention() const noexcept {
      return gpu_attention_;
    }
    std::size_t caller_index() const noexcept { return caller_index_; }
    OutputPolicy output_policy() const noexcept { return policy_; }
    const std::optional<ModelExecutionTensorBinding> &output() const noexcept {
      return output_;
    }
    RequestId kv_execution_request() const noexcept {
      return kv_execution_request_;
    }
    int kv_layer() const noexcept { return kv_layer_; }
    int candidate_begin() const noexcept { return candidate_begin_; }
    int candidate_end() const noexcept { return candidate_end_; }
    const std::shared_ptr<const RequestPagedKvReservationAuthority> &
    reservation() const noexcept {
      return reservation_;
    }

  private:
    std::vector<int> positions_;
    ServingOperation operation_;
    std::size_t layer_;
    std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
        cpu_attention_;
    std::optional<GpuResidentTransformerAttentionPlan> gpu_attention_;
    std::size_t caller_index_;
    OutputPolicy policy_;
    RequestId kv_execution_request_{};
    int kv_layer_ = -1;
    int candidate_begin_ = -1;
    int candidate_end_ = -1;
    std::shared_ptr<const RequestPagedKvReservationAuthority> reservation_;
    std::optional<ModelExecutionTensorBinding> output_;
  };

  class Member {
  public:
    Member(const Member &) = delete;
    Member &operator=(const Member &) = delete;
    Member(Member &&) noexcept = default;
    Member &operator=(Member &&) = delete;
    const Input &input() const noexcept { return input_; }
    const ServingOperation &operation() const noexcept {
      return input_.operation();
    }
    std::size_t row_begin() const noexcept { return row_begin_; }
    std::size_t rows() const noexcept { return input_.positions().size(); }
    std::size_t output_rows() const noexcept;
    std::size_t first_output_row() const noexcept;

  private:
    friend class TransformerCohortRowPlan;
    Member(Input input, std::size_t begin)
        : input_(std::move(input)), row_begin_(begin) {}
    Input input_;
    std::size_t row_begin_;
  };

  // Inputs follow the backend's canonical physical row order. Caller indices
  // retain the inverse result mapping.
  TransformerCohortRowPlan(std::vector<Input> inputs,
                           std::size_t maximum_members,
                           std::size_t maximum_rows);
  TransformerCohortRowPlan(const TransformerCohortRowPlan &) = delete;
  TransformerCohortRowPlan &
  operator=(const TransformerCohortRowPlan &) = delete;
  TransformerCohortRowPlan(TransformerCohortRowPlan &&) noexcept = default;
  TransformerCohortRowPlan &
  operator=(TransformerCohortRowPlan &&) noexcept = default;

  std::span<const Member> members() const noexcept { return members_; }
  std::size_t total_rows() const noexcept { return total_rows_; }
  std::size_t maximum_member_rows() const noexcept {
    return maximum_member_rows_;
  }
  std::optional<std::size_t> uniform_rows() const noexcept;

private:
  std::vector<Member> members_;
  std::size_t total_rows_ = 0;
  std::size_t maximum_member_rows_ = 0;
};
} // namespace vulformer

#endif
