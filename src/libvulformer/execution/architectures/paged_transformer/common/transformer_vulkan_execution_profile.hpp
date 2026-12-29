#pragma once

#include "transformer_execution_description.hpp"

namespace vulformer {

struct Qwen4MoeModelPackage;

// Architecture adapters declare whether their complete dense evaluation may
// share one dependency-ordered Vulkan submission. The profile, rather than
// backend feature inference, owns this architecture capability.
enum class TransformerVulkanEvaluationComposition {
  PerLayer,
  OrderedDense,
  OrderedDenseDecodeCohort,
};

class TransformerVulkanExecutionProfile final {
public:
  TransformerVulkanExecutionProfile(
      ModelInstanceAuthority model_instance, TransformerExecutionConfig config,
      TransformerGlobalParameters global,
      std::vector<TransformerLayerParameters> layers,
      std::shared_ptr<const void> lifetime_owner,
      std::shared_ptr<const PackedGgufModelPackage> packed_source = {},
      std::shared_ptr<const TransformerPackedExpertAuthority>
          packed_expert_authority = {},
      TransformerVulkanEvaluationComposition evaluation_composition =
          TransformerVulkanEvaluationComposition::PerLayer,
      std::shared_ptr<const Qwen4MoeModelPackage> qwen4 = {});
  ~TransformerVulkanExecutionProfile();
  TransformerVulkanExecutionProfile(const TransformerVulkanExecutionProfile &) =
      delete;
  TransformerVulkanExecutionProfile &
  operator=(const TransformerVulkanExecutionProfile &) = delete;

  ModelInstanceAuthority model_instance() const noexcept;
  const TransformerExecutionConfig &config() const noexcept;
  // Cold layer compilation consumes its resolved topology, while aggregate
  // planning consumes config()'s union. Uniform models borrow the same value.
  const TransformerExecutionConfig &layer_config(std::size_t layer) const;
  const TransformerGlobalParameters &global() const noexcept;
  const std::shared_ptr<const Qwen4MoeModelPackage> &qwen4_source() const noexcept {
    return qwen4_;
  }
  const TransformerLayerParameters &layer(std::size_t index) const;
  bool has_packed_weights() const noexcept;
  // Distinguishes ordinary packed projections from expert-only packed
  // authority when deriving live Vulkan operation capacity.
  bool has_packed_projection_weights() const noexcept;
  // Resolves the architecture-declared composition against the physical
  // request population; callers do not reconstruct family eligibility.
  bool supports_ordered_evaluation(std::size_t request_slots) const noexcept;
  // Architecture-owned admission for the initial constrained decode graph.
  // Physical device and request-state predicates remain backend concerns.
  bool supports_decode_cohort_evaluation(std::size_t request_count,
                                         std::size_t rows) const noexcept;
  // Layer-scoped cyclic replay needs its bounded workspace even when the
  // complete whole-token graph does not represent a routed tail.
  bool supports_cyclic_decode_workspace(std::size_t rows) const noexcept;
  std::optional<const char *>
  decode_cohort_failure(std::size_t request_count,
                        std::size_t rows) const noexcept;
  bool has_bf16_weights() const noexcept;
  const std::shared_ptr<const void> &lifetime_owner() const noexcept;
  const std::shared_ptr<const PackedGgufModelPackage> &
  packed_source() const noexcept;
  const std::shared_ptr<const TransformerPackedExpertAuthority> &
  packed_expert_authority() const noexcept;

private:
  // The semantic state remains one heap allocation; provider lifetime and
  // composition are separate and never become neutral model admission facts.
  TransformerExecutionDescription description_;
  std::shared_ptr<const void> lifetime_owner_;
  TransformerVulkanEvaluationComposition evaluation_composition_;
  std::shared_ptr<const Qwen4MoeModelPackage> qwen4_;
};

bool transformer_vulkan_packed_embedding_supported(
    const TransformerVulkanExecutionProfile &profile) noexcept;
bool transformer_vulkan_packed_weights_supported(
    const TransformerVulkanExecutionProfile &profile) noexcept;

} // namespace vulformer
