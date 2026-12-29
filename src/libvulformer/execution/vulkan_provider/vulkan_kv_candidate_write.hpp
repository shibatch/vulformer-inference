#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "execution/vulkan_provider/vulkan_kv_candidate_queue_predecessor.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "tensor_handle.hpp"
#include "gemm_backend.hpp"
#include "vulkan_runtime.hpp"

#include <memory>

namespace vulformer {

class SingleGpuPagedAttentionAuthority;
class SingleGpuRetainedCommandCache;

// Retains one physical layer's exact candidate pages and source tensors until
// their device-to-device copies settle. Publication remains owned by the
// existing request transaction; abandoning preparation publishes nothing.
class PreparedVulkanKvCandidateWrite {
public:
  PreparedVulkanKvCandidateWrite() noexcept;
  PreparedVulkanKvCandidateWrite(const PreparedVulkanKvCandidateWrite &) =
      delete;
  PreparedVulkanKvCandidateWrite &
  operator=(const PreparedVulkanKvCandidateWrite &) = delete;
  PreparedVulkanKvCandidateWrite(PreparedVulkanKvCandidateWrite &&) noexcept;
  PreparedVulkanKvCandidateWrite &
  operator=(PreparedVulkanKvCandidateWrite &&) noexcept;
  ~PreparedVulkanKvCandidateWrite();

  // Builds all exact page-crossing copy regions before admission. The source
  // tensors use one activation dtype on the retained pages' runtime. Reduced
  // sources widen into Float32 pages through the shared conversion owner.
  static PreparedVulkanKvCandidateWrite
  prepare(RequestPagedKvLayerAuthorization authorization,
          std::shared_ptr<VulkanKvRequestReservation> reservation,
          TensorHandle keys, TensorHandle values,
          bool evaluation_owned_fence = false,
          bool compiler_owned_dispatch = false,
          std::optional<VulkanBufferSlice> invocation_arguments = {},
          std::optional<VulkanBufferSlice> invocation_root = {});
  // A shared semantic layer has no second K/V write. Its publication follows
  // its own attention completion and the physical owner's publication.
  static PreparedVulkanKvCandidateWrite
  prepare_shared_alias(RequestPagedKvLayerAuthorization authorization,
                       std::shared_ptr<VulkanKvRequestReservation> reservation);

  explicit operator bool() const noexcept;
  std::size_t copy_count() const noexcept;
  std::size_t copy_bytes() const noexcept;
  // Execute only after the canonical step begins and its K/V producer has
  // settled. The copy fence precedes transaction publication.
  void submit() noexcept;
  // Allows the matching resident reader to queue behind this copy before the
  // host settles its fence. Ordered-queue execution supplies the physical
  // dependency while logical publication remains completion-gated.
  VulkanKvCandidateQueuePredecessor queue_predecessor() const noexcept;
  // Settle the copy fence without deciding whether the candidate may become
  // visible; cancellation can arrive while this declared wait is in flight.
  void complete_copy() noexcept;
  void complete_copy_covered(
      const VulkanQueueCompletionAuthority &covering_completion) noexcept;
  // Valid only after the encoded copy fence settles. An invalid block has
  // written no bytes; the whole candidate must be discarded, not committed.
  bool encoded_source_finite() const noexcept;
  void publish_completed() noexcept;
  void discard_completed() noexcept;
  // A declared-wait completion owner calls this outside service/backend
  // monitors. It publishes only after the retained copy fence has settled.
  void complete_and_publish() noexcept;
  void execute_and_publish() noexcept;
  // Cancellation after submit still owns the copy fence and both buffers.
  // Drain outside service/backend monitors, then retire without publishing.
  void complete_without_publication() noexcept;
  void discard() noexcept;

private:
  struct Impl;
  explicit PreparedVulkanKvCandidateWrite(std::unique_ptr<Impl>) noexcept;
  bool ready_for_attention_composition(
      const std::shared_ptr<VulkanRuntime> &runtime) const noexcept;
  bool matches_attention_composition(RequestId request,
                                     std::uint64_t transaction,
                                     int layer) const noexcept;
  std::size_t composition_command_count() const noexcept;
  void append_attention_composition_commands(
      std::vector<vk::CommandBuffer> &commands) const noexcept;
  // Borrow compute handles from the covering retained owner; the writer still
  // owns the current invocation's publication and copies.
  // Returns the actual number of conversion operation indices consumed.
  std::size_t prepare_retained_compute(
      std::vector<VulkanRetainedComputeCommand> &commands,
      SingleGpuRetainedCommandCache *cache, std::size_t operation_offset);
  void replay_into_attention_composition(vk::CommandBuffer command) noexcept;
  void mark_attention_composition_pending() noexcept;
  void mark_attention_composition_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  void mark_replayed_attention_composition_submitted(
      const VulkanQueueSubmissionIdentity &submission) noexcept;
  // The constrained compiled-attention owner replaces the token-specific
  // transfer body with one parameterized shader command. These helpers expose
  // only the stable source binding and preserve this object's transaction and
  // publication lifecycle.
  bool ready_for_compiled_attention_write(
      const std::shared_ptr<VulkanRuntime> &runtime) const noexcept;
  bool is_shared_alias() const noexcept;
  const TensorHandle &compiled_key_source() const noexcept;
  const TensorHandle &compiled_value_source() const noexcept;
  void adopt_compiled_attention_write(
      const TensorHandle *parameters, std::size_t status_word_offset) noexcept;
  bool uses_compiled_attention_write() const noexcept;
  std::unique_ptr<Impl> impl_;
  friend class PreparedSingleGpuPagedAttention;
  friend class SingleGpuPagedAttentionAuthority;
  friend class PreparedTransformerAttentionProvider;
};

} // namespace vulformer

#endif
