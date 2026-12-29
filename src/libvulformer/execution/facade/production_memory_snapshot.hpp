#pragma once

#include <cstddef>

namespace vulformer {

// Reports byte counts owned by production allocators without claiming to
// account for process, driver, allocator, or operating-system overhead.
struct ProductionMemorySnapshot {
  bool kv_residency_available = false;
  std::size_t device_live_allocation_bytes = 0;
  std::size_t device_peak_allocation_bytes = 0;
  std::size_t fixed_pool_allocation_bytes = 0;
  std::size_t fixed_pool_free_pages = 0;
  std::size_t fixed_pool_reserved_pages = 0;
  std::size_t fixed_pool_occupied_pages = 0;
  std::size_t fixed_pool_retiring_pages = 0;
  std::size_t gpu_only_default_total_tokens = 0;
  std::size_t resident_gpu_kv_pages = 0, resident_cpu_kv_pages = 0;
  std::size_t resident_gpu_kv_layers = 0, resident_cpu_kv_layers = 0;
  std::size_t resident_cpu_kv_model_layers = 0;
  std::size_t active_cpu_kv_model_layers = 0;
  std::size_t kv_demotion_bytes = 0;
  std::size_t kv_promotion_bytes = 0;
  std::size_t kv_evacuation_bytes = 0;
  std::size_t weight_reload_bytes = 0;
  std::size_t weight_to_kv_transitions = 0;
  bool weight_source_available = false;
  std::size_t weight_source_bytes = 0;
  bool host_kv_available = false;
  std::size_t host_kv_allocated_bytes = 0;
  std::size_t host_kv_capacity_bytes = 0;
  bool device_available = false;
  bool device_weight_breakdown_available = false;
  bool device_workspace_available = false;
  bool staging_capacity_available = false;
  bool device_peak_available = false;
  std::size_t device_model_bytes = 0;
  std::size_t device_weight_bytes = 0;
  std::size_t device_immutable_auxiliary_bytes = 0;
  std::size_t device_shared_workspace_bytes = 0;
  std::size_t device_request_workspace_bytes = 0;
  std::size_t device_peak_request_workspace_bytes = 0;
  std::size_t device_maximum_request_workspace_bytes = 0;
  std::size_t device_transient_capacity_bytes = 0;
  std::size_t device_staging_capacity_bytes = 0;
  std::size_t host_staging_capacity_bytes = 0;
  std::size_t device_construction_peak_bytes = 0;
  std::size_t device_execution_peak_bytes = 0;
  bool selected_activation_transfer_available = false;
  std::size_t selected_activation_d2h_operations = 0;
  std::size_t selected_activation_d2h_bytes = 0;
  std::size_t selected_activation_h2d_operations = 0;
  std::size_t selected_activation_h2d_bytes = 0;
  std::size_t expert_selected_d2h_operations = 0;
  std::size_t expert_selected_d2h_bytes = 0;
  std::size_t expert_selected_h2d_operations = 0;
  std::size_t expert_selected_h2d_bytes = 0;
  std::size_t expert_contribution_d2h_operations = 0;
  std::size_t expert_contribution_d2h_bytes = 0;
  std::size_t expert_merged_h2d_operations = 0;
  std::size_t expert_merged_h2d_bytes = 0;
};

} // namespace vulformer
