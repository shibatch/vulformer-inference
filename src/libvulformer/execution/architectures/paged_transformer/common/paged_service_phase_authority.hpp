#pragma once

#include "execution/architectures/common/service_phase_authority.hpp"

#include <memory>
#include <optional>
#include <vector>

#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/physical_operation/provider_readiness.hpp"
#endif

namespace vulformer {

#ifdef VULFORMER_ENABLE_VULKAN
class TransformerVulkanBackend;
#endif

// Retain the paged-family vocabulary while sharing the neutral one-shot
// mechanism with other service-orchestration owners.
using PagedServicePhaseAuthority = ServicePhaseAuthority;

// These envelopes carry only the common ownership shape. Family member,
// result, metrics, and model types remain concrete template parameters; the
// envelopes contain no dispatch, policy, callbacks, or lifecycle behavior.
template <typename Member, typename Result, typename Metrics, typename Model>
struct PagedServicePhysicalRoundOutcome {
  std::vector<Member> members;
  std::vector<Result> results;
  Metrics metrics;
  std::shared_ptr<const Model> model;
#ifdef VULFORMER_ENABLE_VULKAN
  std::shared_ptr<TransformerVulkanBackend> vulkan_backend;
  std::vector<ProviderSubmissionIdentity> provider_submissions;
#endif
  PagedServicePhaseAuthority authority;
};

#ifdef VULFORMER_ENABLE_VULKAN
template <typename Member, typename Metrics, typename Model>
struct PagedServiceDeferredVulkanRound {
  std::vector<Member> members;
  Metrics metrics;
  std::shared_ptr<const Model> model;
  std::shared_ptr<TransformerVulkanBackend> backend;
  std::vector<ProviderSubmissionIdentity> submissions;
  std::vector<std::optional<ProviderReadyRoute>> ready;
};

template <typename Round> struct PagedServiceDeferredVulkanRoundClaim {
  Round round;
  PagedServicePhaseAuthority authority;
};

template <typename Member, typename Result, typename Metrics, typename Model>
struct PagedServiceDeferredVulkanRoundOutcome {
  std::vector<Member> members;
  std::vector<Result> results;
  Metrics metrics;
  std::shared_ptr<const Model> model;
  std::shared_ptr<TransformerVulkanBackend> backend;
  std::vector<ProviderSubmissionIdentity> submissions;
  PagedServicePhaseAuthority authority;
};
#endif

} // namespace vulformer
