#pragma once
#include "core/checked/checked.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace vulformer {

// Describes the execution-workspace owners that are simultaneously live for
// one service.  Every scale is derived from immutable package geometry.  A
// model family or fixture identity is deliberately not part of this type.
struct ServiceCapacityStructure {
  std::uint64_t provisional_bytes_per_physical_row = 0;
  std::uint64_t physical_bytes_per_physical_row = 0;
  std::uint64_t expert_bytes_per_routed_row = 0;
  std::uint64_t routing_amplification = 1;
  std::uint64_t fixed_bytes_per_concurrent_request = 0;
  // A selected provider may own no host execution workspace at all. This is
  // explicit so an accidentally empty inventory still fails admission.
  bool selected_provider_owns_no_host_workspace = false;
  // Request-owned provisional work (for example PLE conditioning) retains a
  // separate ceiling from expert arenas even when both live for one request.
  std::uint64_t provisional_bytes_per_concurrent_request = 0;
};

struct ServiceCapacityPlan {
  std::uint64_t requested_physical_rows = 0;
  std::uint64_t routed_row_capacity = 0;
  // Retained request selections are independent of one physical cohort.
  std::uint64_t request_routed_row_capacity = 0;
  std::uint64_t prefill_chunk_tokens = 0;
  std::uint64_t provisional_workspace_bytes = 0;
  std::uint64_t physical_workspace_bytes = 0;
  std::uint64_t expert_workspace_bytes = 0;
  std::uint64_t request_workspace_bytes = 0;
  std::uint64_t required_workspace_bytes = 0;
};

inline std::uint64_t checked_service_capacity_add(std::uint64_t left,
                                                  std::uint64_t right) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error("service execution workspace overflows");
  return result.value();
}

inline std::uint64_t checked_service_capacity_multiply(std::uint64_t left,
                                                       std::uint64_t right) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error("service execution workspace overflows");
  return result.value();
}

// Plans forward from the caller-owned row count.  workspace_budget_bytes is
// intentionally absent: a budget validates this result and never selects or
// rewrites an execution capacity.
inline ServiceCapacityPlan
plan_service_capacity(const ServiceCapacityStructure &structure,
                      std::uint64_t requested_physical_rows,
                      std::uint64_t maximum_prompt_tokens,
                      std::uint64_t concurrent_request_capacity) {
  if (!requested_physical_rows || !maximum_prompt_tokens ||
      !concurrent_request_capacity || !structure.routing_amplification ||
      (structure.selected_provider_owns_no_host_workspace
           ? (structure.provisional_bytes_per_physical_row ||
              structure.physical_bytes_per_physical_row ||
              structure.expert_bytes_per_routed_row ||
              structure.fixed_bytes_per_concurrent_request ||
              structure.provisional_bytes_per_concurrent_request)
           : (!structure.provisional_bytes_per_physical_row &&
              !structure.physical_bytes_per_physical_row &&
              !structure.expert_bytes_per_routed_row &&
              !structure.fixed_bytes_per_concurrent_request &&
              !structure.provisional_bytes_per_concurrent_request)))
    throw std::invalid_argument("service capacity planning input is zero");

  ServiceCapacityPlan result;
  result.requested_physical_rows = requested_physical_rows;
  result.routed_row_capacity = checked_service_capacity_multiply(
      requested_physical_rows, structure.routing_amplification);
  result.prefill_chunk_tokens =
      std::min(maximum_prompt_tokens, requested_physical_rows);
  result.request_routed_row_capacity = checked_service_capacity_multiply(
      checked_service_capacity_multiply(concurrent_request_capacity,
                                        result.prefill_chunk_tokens),
      structure.routing_amplification);
  result.provisional_workspace_bytes = checked_service_capacity_add(
      checked_service_capacity_multiply(
          requested_physical_rows,
          structure.provisional_bytes_per_physical_row),
      checked_service_capacity_multiply(
          concurrent_request_capacity,
          structure.provisional_bytes_per_concurrent_request));
  result.physical_workspace_bytes = checked_service_capacity_multiply(
      requested_physical_rows, structure.physical_bytes_per_physical_row);
  result.expert_workspace_bytes = checked_service_capacity_multiply(
      result.routed_row_capacity, structure.expert_bytes_per_routed_row);
  result.request_workspace_bytes = checked_service_capacity_multiply(
      concurrent_request_capacity,
      structure.fixed_bytes_per_concurrent_request);
  result.required_workspace_bytes = checked_service_capacity_add(
      checked_service_capacity_add(result.provisional_workspace_bytes,
                                   result.physical_workspace_bytes),
      checked_service_capacity_add(result.expert_workspace_bytes,
                                   result.request_workspace_bytes));
  return result;
}

} // namespace vulformer
