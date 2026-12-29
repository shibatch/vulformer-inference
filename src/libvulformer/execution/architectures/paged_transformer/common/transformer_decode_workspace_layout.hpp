#pragma once

#include "execution/physical_operation/compiled_program_contract.hpp"
#include "execution/protocol/transformer_output_demand.hpp"
#include "transformer_vulkan_execution_profile.hpp"
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vulformer {
// Typed tensor destinations shared by the inventory and physical adapter.
// Metadata construction leaves these handles empty; only realization fills
// them.
struct TransformerDecodeWorkspace {
  std::array<TensorHandle, 2> hidden;
  TensorHandle projection;
  // Temporary complete-M [Q,gate] projection. Gates are copied to request
  // storage before a CPU-attention departure releases this graph lease.
  TensorHandle fused_query;
  // Packed final projection copies its normalized input into this graph-owned
  // range. Two live compiled graphs must not borrow the backend-wide input.
  TensorHandle packed_epilogue_input;
  // Conversion is serialized inside this graph, while independent graphs
  // retain disjoint precharged ranges through their covering completion.
  TensorHandle packed_converted_input;
  TensorHandle attention;
  TensorHandle routed_output;
  TensorHandle hybrid_dense_norm;
  TensorHandle expert_route_ids;
  TensorHandle expert_route_weights;
  TensorHandle expert_route_logits;
  TensorHandle expert_selected_input;
  TensorHandle expert_products;
  TensorHandle expert_contributions;
  TensorHandle expert_merged;
  TensorHandle expert_converted_input;
  TensorHandle gate;
  TensorHandle up;
  TensorHandle product;
  TensorHandle ple_conditioning;
  TensorHandle ple_unrounded_embedding;
  TensorHandle ple_unrounded_tokens;
  TensorHandle ple_prelude_input;
  TensorHandle ple_prelude_output;
  TensorHandle ple_gate;
  TensorHandle ple_product;
  TensorHandle ple_projected;
  TensorHandle ple_post_norm;
  TensorHandle ple_residual;
  TensorHandle logits;
  TensorHandle compiled_parameters;
  // Current local-span ingress addresses share the existing row lease. Each
  // member's entry has descriptor-compatible alignment, independently of M.
  TensorHandle ingress_arguments;
  // Final normalization has a separate current frame for the same row lease;
  // its covering command also retains ingress and packed projection arguments.
  TensorHandle final_norm_arguments;
  // Present only for a model-declared final logit softcap.
  TensorHandle final_softcap_arguments;
  // Token selection has its own recorded command in the same epilogue.
  TensorHandle argmax_arguments;
  // Required layer input norms retain separate frames through the same
  // covering completion. Layers must not overwrite one shared mutable frame.
  TensorHandle layer_input_norm_arguments;
  // Selected layer operations own separate current frames in this row lease.
  TensorHandle layer_arguments;
  // Selected epilogue arguments share this invocation's existing row lease.
  // They remain distinct from ingress and per-layer attention status words.
  TensorHandle epilogue_arguments;
  TensorHandle token_ids;
  TensorHandle mla_query;
  TensorHandle mla_rotary_query;
  TensorHandle mla_latent;
  TensorHandle mla_context;
  TensorHandle mla_query_ingress;

private:
  friend class TransformerDecodeWorkspacePlan;
  friend class TransformerDecodeWorkspaceLayout;
  // Only the resolved plan may install this backing. Callers borrow checked
  // role frames; simultaneously recorded gathers cannot overwrite each other.
  TensorHandle embedding_arguments_;
};

// One selected immutable inventory for CPU observation and native physical
// construction. Resolving descriptors acquires no storage or runtime grant.
class TransformerDecodeWorkspaceLayout
    : public CompiledProgramResourceRequirements {
public:
  enum class EmbeddingArgumentRole { Token, PleToken, PleUnroundedToken };
  enum class LayerArgumentRole {
    Query,
    Key,
    Value,
    QueryIngress,
    QueryIngressNorm,
    MlaLatentNorm,
    MlaQueryAbsorption,
    MlaValueExpansion,
    QueryNorm,
    QueryUnpack,
    QueryGateCopy,
    AttentionGate,
    KeyNorm,
    Rotary,
    ValueCopy,
    AttentionOutput,
    Gate,
    Up,
    Down,
    FirstResidual,
    PostAttentionNorm,
    PreFeedforwardNorm,
    GatedActivation,
    RoutedSelect,
    RoutedFused,
    RoutedRowMap,
    RoutedGateConversion,
    RoutedGateProjection,
    RoutedUpProjection,
    RoutedGateActivation,
    RoutedDownConversion,
    RoutedDownProjection,
    RoutedMerge,
    PostFeedforwardNorm,
    FinalResidual,
    OutputScale,
    PleGateProjection,
    PleGatedActivation,
    PleProjection,
    PlePostNorm,
    PleResidual,
    PleOutputScale,
    PlePrefixInputScale,
    PleConditioningProjection,
    PlePrefixProjectionScale,
    PlePrefixProjectionNorm,
    PlePrefixResidual,
    PleConditioningStore,
    SharedGateProjection,
    SharedGateMultiply,
    SharedMerge,
    ExpertPreNorm,
    ExpertPostNorm,
    HybridMerge,
    HybridPostNorm,
  };
  std::size_t projection_argument_region_count() const noexcept {
    return projection_argument_region_count_;
  }
  std::size_t layer_argument_region_count() const noexcept {
    return layer_argument_regions_.size();
  }
  // Parameter updates and execution serialize at covering completion.
  static constexpr std::size_t generation_count = 1;
  TransformerDecodeWorkspaceLayout(
      const TransformerVulkanExecutionProfile &profile,
      std::size_t workspace_slots, std::size_t maximum_rows_per_request = 1,
      DenseTransformerOutputDemand output_demand =
          DenseTransformerOutputDemand::FullLogits,
      std::size_t embedding_request_slots = 0,
      bool sampling_only_logits = false);
  // Uses the backend's canonical source inventory and conversion layout;
  // every construction, including appended groups, resolves its own demand.
  static std::size_t
  conversion_row_bytes(const TransformerVulkanExecutionProfile &profile,
                       DenseTransformerOutputDemand output_demand);
  // Ordered gate/up and down consumers share this conversion bank in both
  // request-local preparation and cohort-major compiled construction.
  static std::size_t
  grouped_conversion_bytes(const TransformerVulkanExecutionProfile &profile,
                           std::size_t rows);
  struct CyclicRowStart {
    std::size_t first_request;
    std::size_t compact_row;
  };
  // Distinct hidden-bank starts reachable by a compact cyclic member.
  std::vector<CyclicRowStart> cyclic_row_starts() const;
  std::size_t graph_count() const noexcept { return graph_count_; }
  std::size_t embedding_first_row(std::size_t request_slot) const;
  std::size_t program_capacity() const noexcept { return request_capacity_; }
  std::size_t token_row_capacity() const noexcept {
    return token_row_capacity_;
  }
  std::size_t maximum_rows_per_request() const noexcept {
    return maximum_rows_per_request_;
  }
  std::size_t settlement_capacity() const noexcept {
    return settlement_capacity_;
  }
  std::size_t settlement_capacity_for(std::size_t rows) const;
  std::size_t mapped_staging_bytes() const {
    return tensor_payload_bytes(TensorMemoryKind::GpuHostVisible);
  }
  std::size_t tensor_requirement_count() const noexcept override;
  const CompiledProgramTensorRequirement &
  tensor_requirement(std::size_t index) const override;
  void append_device_layout(TensorArenaLayout &layout) const;

  // The physical owner supplies allocations for these already selected records;
  // this operation chooses no budget, location or grant.
  template <class Allocate>
  TransformerDecodeWorkspace realize_graph(Allocate &&allocate) const {
    if (!graph_count_)
      throw std::logic_error("decode workspace is not selected");
    TransformerDecodeWorkspace workspace;
    for (const auto &resource : graph_resources_)
      resource.destination(workspace) = allocate(resource.requirement);
    return workspace;
  }
  // Caller holds the covering slot grant. Borrow useful rows from that exact
  // backing, preserving padding and per-member resource layout.
  TransformerDecodeWorkspace graph_view(TransformerDecodeWorkspace &backing,
                                        std::size_t first,
                                        std::size_t token_rows,
                                        std::size_t members) const;
  bool has_member_major_resources() const;

private:
  static TensorDesc rows_desc(TensorDType type, std::size_t rows,
                              std::size_t width);
  static std::size_t invocation_argument_stride_bytes(std::size_t bytes);
  static std::size_t norm_argument_stride_bytes();
  static std::size_t
  projection_argument_stride_bytes(const TransformerWeightParameter &weight);
  // Selected topology fixes these stage-major regions. Allocation and current
  // slicing consume this one inventory; no current range owner is retained
  // here.
  struct LayerArgumentRegion {
    std::size_t layer;
    LayerArgumentRole role;
    std::size_t row_offset;
    std::size_t row_stride;
  };
  const LayerArgumentRegion &
  layer_argument_region(std::size_t layer, LayerArgumentRole role) const;
  std::vector<LayerArgumentRegion> layer_argument_regions_;
  std::size_t layer_argument_row_bytes_ = 0;
  std::size_t projection_argument_region_count_ = 0;
  // A destination binds the resource declaration to its typed owner field;
  // there is no independent constructor inventory to keep synchronized.
  friend class TransformerDecodeWorkspacePool;
  friend class TransformerDecodeWorkspacePlan;
  struct Resource {
    TensorDesc desc;
    CompiledProgramTensorRequirement requirement;
    std::size_t reserved_row_bytes;
    bool per_token_row;
    TensorHandle &(*destination)(TransformerDecodeWorkspace &);
  };
  std::vector<Resource> graph_resources_;
  CompiledProgramTensorRequirement embedding_;
  CompiledProgramTensorRequirement embedding_tokens_;
  TensorDesc embedding_token_view_;
  std::size_t cold_embedding_arguments_offset_ = 0;
  std::size_t embedding_request_capacity_ = 0;
  std::size_t request_capacity_ = 0;
  std::size_t token_row_capacity_ = 0;
  std::size_t maximum_rows_per_request_ = 1;
  std::size_t graph_count_ = 0;
  std::size_t settlement_per_row_ = 0;
  std::size_t settlement_capacity_ = 0;
};

} // namespace vulformer
