#pragma once

#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"
#include "transformer_vulkan_backend.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <optional>
#include <stdexcept>

namespace vulformer {

// Resolve token-row cohort ingress through the backend's contiguous embedding
// owner. The family supplies token semantics; incompatible shapes fall back
// before the backend retains a partial producer.
template <class Member, class Token>
bool execute_prepared_decode_embedding(TransformerVulkanBackend &backend,
                                       std::span<const Member> members,
                                       Token token,
                                       std::span<const TensorHandle> draft_tokens = {}) {
  if (members.empty())
    return false;
  std::vector<ServingOperation> operations;
  std::vector<std::int64_t> tokens;
  operations.reserve(members.size());
  tokens.reserve(members.size());
  for (const auto &member : members) {
    const auto value = token(member);
    if (value.empty())
      return false;
    operations.push_back(member.serving_operation);
    tokens.insert(tokens.end(), value.begin(), value.end());
  }
  return backend.execute_decode_embedding_batch(operations, tokens, draft_tokens);
}

// Cold evaluation descriptors borrow the semantic plan through submission or
// settlement. Family policy supplies only layer views; ticket construction,
// group identity reservation and backend row ordering have one common owner.
// Warm direct replay does not construct this layer-sized object.
// A caller with full-logit settlement may admit host selection as well; other
// callers retain their token-only policy until that continuation is connected.
class PreparedDecodeCohort {
public:
  template <class Member, class LayerView>
  PreparedDecodeCohort(std::span<const Member> members,
                       std::shared_ptr<CpuAsyncExecutionRuntime> runtime,
                       std::atomic<std::uint64_t> &next_group,
                       LayerView layer_view,
                       bool require_gpu_selection = true) {
    if (members.empty() || members.size() > entries_.size() || !runtime)
      return;
    const auto units = members.front().evaluation_units.size();
    if (units < 3)
      return;
    const auto layers = units - 2;
    for (std::size_t index = 0; index < members.size(); ++index) {
      const auto &member = members[index];
      if (member.serving_operation.unit_identity.unit_index != 1 ||
          member.evaluation_units.size() != units ||
          member.evaluation_operations.size() != units ||
          (require_gpu_selection && !member.gpu_greedy_selection))
        return;
      auto &views = layers_[index];
      views.reserve(layers);
      for (std::size_t layer = 0; layer < layers; ++layer) {
        auto view = layer_view(member, layer);
        if (!view || view->positions.empty())
          return;
        views.push_back(std::move(*view));
      }
    }
    const auto count =
        checked::try_multiply(static_cast<std::uint64_t>(members.size()),
                              static_cast<std::uint64_t>(layers));
    if (!count)
      throw std::overflow_error("decode cohort group extent overflows");
    const auto first =
        next_group.fetch_add(count.value(), std::memory_order_relaxed);
    if (!first || !checked::try_add(first, count.value()))
      throw std::overflow_error("decode cohort group identity overflows");
    for (std::size_t index = 0; index < members.size(); ++index)
      entries_[index] = {layers_[index],
                         members[index].evaluation_operations,
                         &members[index].evaluation_units.back()->output(),
                         runtime,
                         CpuExecutionGroupIdentity{first + index * layers},
                         members[index].gpu_greedy_selection};
    sampling_row_only_ = std::all_of(members.begin(), members.end(),
        [](const auto &member) { return member.sampling_row_only; });
    count_ = members.size();
  }

  std::optional<std::vector<std::int64_t>>
  try_execute(TransformerVulkanBackend &backend) const {
    if (!count_)
      return std::nullopt;
    return backend.try_execute_compiled_decode_cohort(ticket());
  }
  bool try_begin(TransformerVulkanBackend &backend) const {
    return count_ &&
           backend.try_begin_decode_cohort_evaluation(ticket()).has_value();
  }
  bool try_begin_unified_physical(TransformerVulkanBackend &backend) const {
    return count_ > 1 &&
           backend.try_begin_unified_physical_evaluation(ticket()).has_value();
  }
  std::optional<std::vector<std::optional<std::int64_t>>>
  try_execute_evaluation(TransformerVulkanBackend &backend) const {
    if (!count_)
      return std::nullopt;
    return backend.try_execute_compiled_decode_evaluation(ticket());
  }
  std::vector<std::optional<std::int64_t>>
  complete(TransformerVulkanBackend &backend) const {
    if (!count_)
      throw std::logic_error("completed decode cohort has no semantic views");
    return backend.complete_decode_cohort_evaluation(ticket());
  }

private:
  // Spans inside entries remain valid only while this owner stays in place.
  PreparedDecodeCohort(const PreparedDecodeCohort &) = delete;
  PreparedDecodeCohort &operator=(const PreparedDecodeCohort &) = delete;
  DecodeCohortTicket ticket() const {
    return DecodeCohortTicket(std::span(entries_).first(count_), sampling_row_only_);
  }
  std::array<std::vector<TransformerVulkanDecodeLayerView>, 32> layers_;
  std::array<TransformerVulkanDecodeCohortMember, 32> entries_;
  std::size_t count_ = 0;
  bool sampling_row_only_ = false;
};
} // namespace vulformer
#endif
