#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "tensor_handle.hpp"
#include <cstddef>

namespace vulformer {
class VulkanRuntime;
struct VulkanBufferSlice;
struct VulkanBufferAllocationRequirement;

// Resolves an ordinary invocation bank for up to three roots once for stable
// request slots.
// Slot execution ownership, not this immutable layout, serializes a frame's
// writers/readers. Compiled prefixes and cold predecessors own other frames.
class TransformerOrdinaryArgumentsPlan final {
public:
  static constexpr std::size_t recurrent_alpha_projection_stage = 4;
  // A queued child may be prepared while its parent's input copy is unread.
  // This stage uses the existing request/core-bank/layer frame lifetime.
  static constexpr std::size_t cyclic_predecessor_copy_stage = 48;
  static constexpr std::size_t query_unpack_stage = 49;
  static constexpr std::size_t query_gate_copy_stage = 50;
  static constexpr std::size_t attention_output_gate_stage = 51;
  static constexpr std::size_t recurrent_core_stage_begin = 52;
  static constexpr std::size_t compiled_projection_stage_slots = 24;
  static constexpr std::size_t compiled_attention_stage_slot = 23;
  enum class FinalizationStage { Norm, Projection, Softcap, Argmax };
  enum class SamplingStage { Maximum, Radix, Mass, Nucleus, Cdf };
  enum class SamplingData { Parameters, Draw, Result, Peak, Suppression };
  enum class ActivationImportStage { Narrow, Copy };
  enum class Qwen4Stage : std::size_t {
    EmbeddingExpand,
    AttentionNorm, AttentionDown, AttentionActivate, AttentionUp, AttentionMix,
    AttentionInjectionProjection, AttentionInjection,
    FfnNorm, FfnDown, FfnActivate, FfnUp, FfnMix, FfnInjectionProjection, FfnInjection,
    HeadNorm, HeadDown, HeadActivate, HeadUp, HeadMix,
    PleQueryNorm, PleKeyProjection, PleKeyNorm, PleValueProjection, PleGate,
    PleConvolutionNorm, PleConvolution, PleResidual,
    DraftTokenNorm, DraftResidualNorm, DraftTokenProjection, DraftResidualProjection,
    DraftJoin, DraftJoinedProjection, DraftAdd,
    IndexQueryProjection, IndexKeyProjection, IndexPool, IndexQueryTransform,
    IndexKeyTransform, IndexScores, IndexSelection, IndexSummary, IndexReduce,
    Count
  };
  // One block reuses summary and selection scratch independently of GEMM width.
  static constexpr std::size_t qwen4_sparse_rows = 8;
  TransformerOrdinaryArgumentsPlan(
      std::size_t request_slots, std::size_t layer_count = 0,
      std::size_t core_banks = 1, std::size_t routed_banks = 0,
      std::size_t routed_chunks = 0, std::size_t maximum_projection_rows = 1,
      std::size_t sampling_vocabulary_size = 0, bool query_output_gate = false,
      std::size_t recurrent_core_stages = 0,
      bool separate_recurrent_gates = false, std::size_t sampling_rows = 1,
      bool qwen4_stages = false, std::size_t qwen4_sparse_pages = 0,
      bool qwen4_packed_projections = false, std::size_t qwen4_packed_draft_streams = 0);
  // Keep the original offsets and selection state when every indexed axis
  // covers the new layout. Byte size alone cannot prove this for routed banks.
  bool covers(const TransformerOrdinaryArgumentsPlan &next) const noexcept {
    return request_slots_ == next.request_slots_ && layer_count_ == next.layer_count_ &&
           core_banks_ >= next.core_banks_ && routed_banks_ >= next.routed_banks_ &&
           routed_chunks_ >= next.routed_chunks_ && projection_rows_ >= next.projection_rows_ &&
           projection_stage_count_ == next.projection_stage_count_ &&
           recurrent_core_stages_ == next.recurrent_core_stages_ &&
           pointwise_stage_count_ == next.pointwise_stage_count_ &&
           sampling_vocabulary_ == next.sampling_vocabulary_ && sampling_rows_ == next.sampling_rows_ &&
           qwen4_stages_ == next.qwen4_stages_ &&
           qwen4_sparse_pages_ >= next.qwen4_sparse_pages_ &&
           qwen4_packed_projection_stride_ >= next.qwen4_packed_projection_stride_ &&
           qwen4_packed_draft_stride_ >= next.qwen4_packed_draft_stride_;
  }
  std::size_t payload_bytes() const noexcept { return allocation_.byte_size; }
  VulkanBufferAllocationRequirement
  allocation_requirement(const VulkanRuntime &runtime) const;
  std::size_t selected_device_heap_bytes(const VulkanRuntime &runtime) const;
  TensorHandle allocate(VulkanRuntime &runtime) const;
  TensorHandle bind(VulkanInitializedBufferPool::Lease lease) const;
  // Only after all GPU writers have retired. Command frames are rebuilt.
  void inherit_selection(const TensorHandle &destination,
                         const TransformerOrdinaryArgumentsPlan &previous,
                         const TensorHandle &source) const;
  // One stable U32 result per admitted request slot, after all command frames
  // and roots. Selection may write it and an authorized successor may read it;
  // neither operation changes the slot's request/epoch execution authority.
  TensorHandle selected_token_storage(const TensorHandle &backing,
                                      std::size_t request_slot) const;
  // New sampling data/frames follow every old command/root/result region.
  // Vocabulary0 describes a command-only standalone plan, never an admitted
  // model backend. Model planning supplies the exact nonzero vocabulary.
  TensorHandle sampling_storage(const TensorHandle &backing,
                                 std::size_t request_slot, SamplingData role,
                                 std::size_t row = 0) const;
  TensorHandle sampling_results(const TensorHandle &backing,
                                std::size_t request_slot, std::size_t rows) const;
  VulkanBufferSlice sampling_frame(const TensorHandle &backing,
                                    std::size_t request_slot, SamplingStage stage,
                                    std::size_t row = 0) const;
  // Each held request slot can have one live Qwen 4 layer per device.
  // The slot carries these frames through its recorded layer completion.
  VulkanBufferSlice qwen4_frame(const TensorHandle &backing,
                                std::size_t request_slot, Qwen4Stage stage) const;
  VulkanBufferSlice qwen4_sparse_frame(const TensorHandle &backing,
                                       std::size_t request_slot,
                                       std::size_t block, Qwen4Stage stage) const;
  VulkanBufferSlice qwen4_sparse_page_table(const TensorHandle &backing,
                                            std::size_t request_slot) const;
  VulkanBufferSlice qwen4_packed_projection_frame(
      const TensorHandle &backing, std::size_t request_slot, Qwen4Stage stage) const;
  VulkanBufferSlice sampling_suppression_table(const TensorHandle &backing) const;
  VulkanBufferSlice frame(const TensorHandle &backing,
                          std::size_t request_slot) const;
  // Gather and scale coexist in one retained ingress command. Their current
  // invocation addresses must not overwrite one another before submission.
  VulkanBufferSlice embedding_scale_frame(const TensorHandle &backing,
                                          std::size_t request_slot) const;
  // An image overlay shares the covering gather/scale submission and keeps
  // its own address frame until the ingress owner retires.
  VulkanBufferSlice embedding_image_frame(const TensorHandle &backing,
                                          std::size_t request_slot) const;
  VulkanBufferSlice finalization_frame(const TensorHandle &backing,
                                       std::size_t request_slot,
                                       FinalizationStage stage) const;
  // Imported CPU activation may narrow and copy ahead of its GPU consumer.
  // These frames stay separate from that consumer's layer/head arguments.
  VulkanBufferSlice activation_import_frame(
      const TensorHandle &backing, std::size_t request_slot,
      ActivationImportStage stage) const;
  VulkanBufferSlice routed_frame(const TensorHandle &backing,
                                 std::size_t request_slot,
                                 std::size_t layer) const;
  // One formed decode cohort uses its first member's slot. The frame carries
  // complete physical pointers for Q, 32 K, 32 V, output and sink, followed
  // by current token count and first-page token.
  VulkanBufferSlice attention_cohort_frame(const TensorHandle &backing,
                                           std::size_t request_slot,
                                           std::size_t layer) const;
  // Candidate writes and attention reads coexist under one covering fence.
  // Use the existing aligned attention allocation's suffix, never its reader
  // ports; compiled reader formation may overwrite all of those ports.
  VulkanBufferSlice candidate_write_frame(const TensorHandle &backing,
                                          std::size_t request_slot,
                                          std::size_t layer) const;
  // The nine packed-routed stages coexist in one ordinary layer command.
  // Stage zero is also the scalar routed frame when that alternate route is
  // selected; each later stage has a distinct startup-owned argument slice.
  VulkanBufferSlice routed_stage_frame(const TensorHandle &backing,
                                       std::size_t request_slot,
                                       std::size_t layer,
                                       std::size_t stage) const;
  VulkanBufferSlice projection_frame(const TensorHandle &backing,
                                     std::size_t request_slot,
                                     std::size_t core_bank, std::size_t layer,
                                     std::size_t stage) const;
  VulkanBufferSlice pointwise_frame(const TensorHandle &backing,
                                    std::size_t request_slot,
                                    std::size_t core_bank, std::size_t layer,
                                    std::size_t stage) const;
  VulkanBufferSlice batched_ple_frame(const TensorHandle &backing,
                                      std::size_t stage) const;
  VulkanBufferSlice routed_chunk_frame(const TensorHandle &backing,
                                       std::size_t routed_bank,
                                       std::size_t chunk) const;
  // The startup packet exposes one queue-published root to all serving
  // projection and pointwise callers. Each primary publishes its own frame.
  VulkanBufferSlice compiled_projection_packet(
      const TensorHandle &backing) const;
  VulkanBufferSlice compiled_projection_root(const TensorHandle &backing,
                                             std::size_t layer,
                                             std::size_t stage) const;

private:
  const std::size_t request_slots_;
  const std::size_t layer_count_;
  const std::size_t core_banks_;
  const std::size_t routed_banks_;
  const std::size_t routed_chunks_;
  const std::size_t projection_rows_;
  const std::size_t projection_stage_count_;
  const std::size_t recurrent_core_stages_;
  const std::size_t pointwise_stage_count_;
  const std::size_t frame_stride_;
  const std::size_t slot_stride_;
  const std::size_t command_payload_bytes_;
  const std::size_t sampling_vocabulary_;
  const std::size_t sampling_rows_;
  const std::size_t sampling_offset_;
  const std::size_t sampling_slot_stride_;
  const std::size_t sampling_mask_words_;
  const bool qwen4_stages_;
  const std::size_t qwen4_sparse_pages_;
  const std::size_t qwen4_sparse_blocks_;
  const std::size_t qwen4_packed_projection_offset_;
  const std::size_t qwen4_packed_projection_stride_;
  const std::size_t qwen4_packed_draft_stride_;
  const std::size_t qwen4_slot_stride_;
  const TensorDesc ordinary_allocation_;
  const std::size_t qwen4_offset_;
  const TensorDesc allocation_;
};
} // namespace vulformer

#endif
