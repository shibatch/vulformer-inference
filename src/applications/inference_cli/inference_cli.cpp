#include "../ram_admission.hpp"
#include "../experiment_options.hpp"
#include "core/process_fatal.hpp"
#include "../process_file_descriptor_limit.hpp"
#include "../kv_placement_option.hpp"
#include "../vulkan_device_help.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "inference_cli_application.hpp"
#include "teacher_fixture.hpp"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

bool parse_int(const char *text, int &value) {
  try {
    std::size_t consumed = 0;
    const std::string input(text);
    const int parsed = std::stoi(input, &consumed);
    if (consumed != input.size())
      return false;
    value = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

bool parse_float(const char *text, float &value) {
  try {
    std::size_t consumed = 0;
    const std::string input(text);
    const float parsed = std::stof(input, &consumed);
    if (consumed != input.size())
      return false;
    value = parsed;
    return true;
  } catch (...) {
    return false;
  }
}

bool parse_positive_size(const char *text, std::size_t &value) {
  try {
    std::size_t consumed = 0;
    const std::string input(text);
    if (input.empty() || input.front() == '-')
      return false;
    const auto parsed = std::stoull(input, &consumed);
    if (consumed != input.size() || parsed == 0 ||
        parsed > std::numeric_limits<std::size_t>::max())
      return false;
    value = static_cast<std::size_t>(parsed);
    return true;
  } catch (...) {
    return false;
  }
}

bool parse_unsigned_64(const char *text, std::uint64_t &value) {
  try {
    const std::string input(text);
    if (input.empty() || input.front() == '-')
      return false;
    std::size_t consumed = 0;
    value = std::stoull(input, &consumed);
    return consumed == input.size();
  } catch (...) {
    return false;
  }
}

// Export completed, already-captured intervals only after the serving window.
// This is an opt-in evidence file, not an execution-time log or query read.
void write_diagnostic_device_intervals(
    const std::string &path,
    const std::vector<vulformer::ExecutionDiagnosticDeviceInterval> &items) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output)
    throw std::runtime_error("cannot open diagnostic device interval output");
  output
      << "runtime,request,layer,first_position,position_count,cohort_members,"
         "operation_kind,kernel_id,kernel_revision,stage,execution_unit,"
         "semantic_role,rows,k,n,input_bytes,weight_bytes,output_bytes,"
         "operation_sequence,queue_submission_sequence,device_start_tick,"
         "device_elapsed_ns,prepared_host_ns,submitted_host_ns,"
         "completion_observed_host_ns,queue_submit_begin_host_ns,"
         "queue_submit_end_host_ns,calibration_device_tick,"
         "calibration_host_ns,calibration_max_deviation_ns\n";
  for (const auto &item : items) {
    const auto &p = item.submission_pipeline;
    const auto &w = item.detail.workload;
    output << item.runtime_identity << ',' << p.representative_request << ','
           << p.representative_layer << ',' << p.representative_first_position
           << ',' << p.representative_position_count << ',' << p.cohort_members
           << ',' << static_cast<unsigned>(item.operation.kind) << ','
           << item.operation.stable_id << ',' << item.operation.revision << ','
           << vulformer::vulkan_transformer_stage_name(
                  item.detail.transformer_stage)
           << ',' << item.detail.execution_unit << ','
           << item.detail.semantic_role << ',' << w.rows << ',' << w.k << ','
           << w.n << ',' << w.input_bytes << ',' << w.weight_bytes << ','
           << w.output_bytes << ',' << item.operation_sequence << ','
           << item.queue_submission_sequence << ',' << item.start_tick << ','
           << static_cast<std::uint64_t>(
                  static_cast<double>(item.elapsed_ticks) *
                  item.timestamp_period)
           << ',' << item.prepared_host_nanoseconds << ','
           << item.submitted_host_nanoseconds << ','
           << item.completion_observed_host_nanoseconds << ','
           << item.queue_submit_begin_host_nanoseconds << ','
           << item.queue_submit_end_host_nanoseconds << ','
           << item.calibration_device_tick << ','
           << item.calibration_host_nanoseconds << ','
           << item.calibration_max_deviation_nanoseconds << '\n';
  }
  if (!output)
    throw std::runtime_error("cannot write diagnostic device interval output");
}

class DiagnosticTimingReporter {
public:
  explicit DiagnosticTimingReporter(bool owns_interactive_session)
      : session_(owns_interactive_session),
        started_(owns_interactive_session
                     ? std::chrono::steady_clock::now()
                     : std::chrono::steady_clock::time_point{}) {}

  void report_jsonl(const vulformer::InferenceCliJsonlResult &result) const {
    if (!result.diagnostic_available)
      return;
    std::uint64_t prompt_tokens = 0;
    std::uint64_t generated_tokens = 0;
    for (const auto &record : result.records) {
      checked_accumulate(prompt_tokens, record.usage.prompt_tokens);
      checked_accumulate(generated_tokens, record.usage.completion_tokens);
      std::cerr << "diagnostic_request id=" << std::quoted(record.id)
                << " status="
                << vulformer::inference_cli_jsonl_status_name(record.status)
                << " prompt_tokens=" << record.usage.prompt_tokens
                << " generated_tokens=" << record.usage.completion_tokens
                << " completion_latency_nanoseconds="
                << record.completion_latency_nanoseconds << '\n';
    }
    std::cerr << "diagnostic_run submitted_requests="
              << result.submitted_requests
              << " completed_records=" << result.records.size()
              << " prompt_tokens=" << prompt_tokens
              << " generated_tokens=" << generated_tokens
              << " service_instances=1"
              << " progression="
              << (result.diagnostic_stage_rendezvous ? "stage_rendezvous"
                  : result.diagnostic_cohort_start_alignment
                      ? "cohort_start_aligned"
                      : "ordinary")
              << " cohort_size=" << result.diagnostic_cohort_size
              << " warmup_repetitions="
              << result.diagnostic_warmup_repetitions_completed
              << " service_drained=" << (result.service_drained ? 1 : 0)
              << '\n';
    std::cerr << "diagnostic_timing schema=execution-stage-v19 "
                 "interpretation=measured_serving_window\n";
    std::cerr << "diagnostic_window startup_nanoseconds="
              << result.diagnostic_startup_nanoseconds
              << " warmup_nanoseconds=" << result.diagnostic_warmup_nanoseconds
              << " serving_nanoseconds=" << result.diagnostic_window_nanoseconds
              << " collection_nanoseconds="
              << result.diagnostic_collection_nanoseconds
              << " teardown_nanoseconds="
              << result.diagnostic_teardown_nanoseconds << '\n';
    report_snapshot(result.diagnostic_timing_snapshot,
                    result.diagnostic_observation_snapshot,
                    result.diagnostic_window_nanoseconds, true);
  }

  ~DiagnosticTimingReporter() {
    if (!session_.enabled())
      return;
    const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - started_)
                          .count();
    std::cerr << "diagnostic_timing schema=execution-stage-v2 "
                 "interpretation=aggregate_intervals_may_overlap\n";
    std::cerr << "diagnostic_wall total_nanoseconds=" << wall << '\n';
    report_snapshot(session_.snapshot(), session_.observation_snapshot(),
                    static_cast<std::uint64_t>(wall), false);
  }

private:
  static void report_snapshot(
      const vulformer::ExecutionDiagnosticTimingSnapshot &timing,
      const vulformer::ExecutionDiagnosticObservationSnapshot &observations,
      std::uint64_t window_nanoseconds, bool measured_window) {
    for (const auto &entry : timing)
      std::cerr << "diagnostic_timing stage="
                << vulformer::execution_diagnostic_stage_name(entry.stage)
                << " clock="
                << vulformer::execution_diagnostic_clock_name(entry.clock)
                << " count=" << entry.count
                << " total_nanoseconds=" << entry.total_nanoseconds
                << " maximum_nanoseconds=" << entry.maximum_nanoseconds << '\n';
    std::uint64_t committed_kv_h2d_bytes = 0;
    std::uint64_t runtime_count = 0;
    std::uint64_t single_runtime_busy = 0;
    std::uint64_t single_runtime_timestamp_modulus = 0;
    for (const auto &entry : observations.devices)
      if (entry.occupied &&
          entry.operation.kind ==
              vulformer::VulkanDeviceOperationKind::ComputeDispatch)
        std::cerr << "diagnostic_device_kernel runtime_identity="
                  << entry.runtime_identity
                  << " kernel_id=" << entry.operation.stable_id
                  << " kernel_revision=" << entry.operation.revision
                  << " rows=" << entry.workload.rows
                  << " k=" << entry.workload.k << " n=" << entry.workload.n
                  << " input_bytes=" << entry.workload.input_bytes
                  << " weight_bytes=" << entry.workload.weight_bytes
                  << " output_bytes=" << entry.workload.output_bytes
                  << " useful_arithmetic_operations="
                  << entry.workload.useful_arithmetic_operations
                  << " submitted_dispatches=" << entry.submitted_operations
                  << " timed_dispatches=" << entry.timed_operations
                  << " total_device_nanoseconds="
                  << entry.total_device_nanoseconds << '\n';
      else if (entry.occupied) {
        const auto direction = [&] {
          switch (entry.operation.kind) {
          case vulformer::VulkanDeviceOperationKind::HostToDeviceCopy:
            return "host_to_device";
          case vulformer::VulkanDeviceOperationKind::DeviceToHostCopy:
            return "device_to_host";
          case vulformer::VulkanDeviceOperationKind::DeviceToDeviceCopy:
            return "device_to_device";
          case vulformer::VulkanDeviceOperationKind::ComputeDispatch:
            break;
          }
          return "invalid";
        }();
        std::cerr << "diagnostic_device_copy runtime_identity="
                  << entry.runtime_identity << " direction=" << direction
                  << " bridge_kind=" << entry.operation.stable_id
                  << " revision=" << entry.operation.revision
                  << " submitted_copies=" << entry.submitted_operations
                  << " timed_copies=" << entry.timed_operations
                  << " total_device_nanoseconds="
                  << entry.total_device_nanoseconds << '\n';
      }
    for (const auto &entry : observations.device_details) {
      const auto &work = entry.detail.workload;
      std::cerr
          << "diagnostic_device_detail runtime_identity="
          << entry.runtime_identity
          << " operation_kind=" << static_cast<unsigned>(entry.operation.kind)
          << " stable_id=" << entry.operation.stable_id
          << " revision=" << entry.operation.revision
          << " resource_identity=" << entry.detail.resource_identity
          << " execution_unit=" << entry.detail.execution_unit
          << " semantic_role=" << entry.detail.semantic_role
          << " transformer_stage="
          << vulformer::vulkan_transformer_stage_name(
                 entry.detail.transformer_stage)
          << " cohort_members=" << entry.detail.cohort_members
          << " rows=" << work.rows << " k=" << work.k << " n=" << work.n
          << " input_bytes=" << work.input_bytes
          << " weight_bytes=" << work.weight_bytes
          << " output_bytes=" << work.output_bytes
          << " useful_arithmetic_operations="
          << work.useful_arithmetic_operations
          << " logical_multiplications=" << entry.detail.logical_multiplications
          << " logical_accumulation_additions="
          << entry.detail.logical_accumulation_additions
          << " copy_regions=" << entry.detail.copy_regions
          << " transfer_bytes=" << entry.detail.transfer_bytes
          << " transfer_range_fingerprint="
          << entry.detail.transfer_range_fingerprint
          << " first_source_storage_identity="
          << entry.detail.first_source_storage_identity
          << " first_source_offset_bytes="
          << entry.detail.first_source_offset_bytes
          << " first_destination_storage_identity="
          << entry.detail.first_destination_storage_identity
          << " first_destination_offset_bytes="
          << entry.detail.first_destination_offset_bytes
          << " producer_to_gather_barriers="
          << entry.detail.producer_to_gather_barriers
          << " producer_to_compute_barriers="
          << entry.detail.producer_to_compute_barriers
          << " compute_to_transfer_barriers="
          << entry.detail.compute_to_transfer_barriers
          << " activation_input_implementation="
          << static_cast<unsigned>(entry.detail.activation_input_implementation)
          << " activation_output_implementation="
          << static_cast<unsigned>(
                 entry.detail.activation_output_implementation)
          << " computation_mode="
          << static_cast<unsigned>(entry.detail.computation_mode)
          << " tuning_decision="
          << static_cast<unsigned>(entry.detail.tuning_decision)
          << " tuning_candidate_count="
          << static_cast<unsigned>(entry.detail.tuning_candidate_count)
          << " tuning_probe="
          << static_cast<unsigned>(entry.detail.tuning_probe)
          << " timed_operations=" << entry.timed_operations
          << " total_device_nanoseconds=" << entry.total_device_nanoseconds
          << '\n';
    }
    for (const auto &entry : observations.fence_waits) {
      if (!entry.occupied)
        continue;
      const auto role =
          vulformer::execution_diagnostic_fence_role_name(entry.role);
      std::cerr << "diagnostic_fence_wait runtime_identity="
                << entry.runtime_identity << " role=" << role
                << " waits=" << entry.waits
                << " pre_signaled_waits=" << entry.pre_signaled_waits
                << " blocking_waits=" << entry.blocking_waits
                << " blocking_nanoseconds=" << entry.blocking_nanoseconds
                << " blocking_union_nanoseconds="
                << entry.blocking_union_nanoseconds
                << " overlap_device_work_nanoseconds="
                << entry.overlap_device_work_nanoseconds
                << " overlap_clock_uncertainty_nanoseconds="
                << entry.overlap_clock_uncertainty_nanoseconds
                << " maximum_blocking_nanoseconds="
                << entry.maximum_blocking_nanoseconds
                << " blocking_waits_with_provider_ready_work="
                << entry.blocking_waits_with_provider_ready_work
                << " maximum_provider_ready_post_attention_requests="
                << entry.maximum_provider_ready_post_attention_requests
                << " covered_operations=" << entry.covered_operations
                << " covered_cohort_members=" << entry.covered_cohort_members
                << '\n';
    }
    for (const auto &entry : observations.device_timelines)
      if (entry.occupied) {
        ++runtime_count;
        single_runtime_busy = entry.busy_nanoseconds;
        single_runtime_timestamp_modulus = entry.timestamp_modulus_nanoseconds;
        std::cerr
            << "diagnostic_device_timeline runtime_identity="
            << entry.runtime_identity
            << " timed_operations=" << entry.timed_operations
            << " queue_submissions=" << entry.queue_submissions
            << " queue_submit_nanoseconds=" << entry.queue_submit_nanoseconds
            << " busy_nanoseconds=" << entry.busy_nanoseconds
            << (measured_window ? " inter_operation_idle_nanoseconds="
                                : " idle_nanoseconds=")
            << entry.idle_nanoseconds
            << " first_operation_sequence=" << entry.first_operation_sequence
            << " last_operation_sequence=" << entry.last_operation_sequence
            << " out_of_order_intervals=" << entry.out_of_order_intervals
            << " timestamp_modulus_nanoseconds="
            << entry.timestamp_modulus_nanoseconds
            << " calibration_device_tick=" << entry.calibration_device_tick
            << " calibration_host_nanoseconds="
            << entry.calibration_host_nanoseconds
            << " calibration_max_deviation_nanoseconds="
            << entry.calibration_max_deviation_nanoseconds
            << " calibration_samples=" << entry.calibration_samples
            << " maximum_calibration_age_submissions="
            << entry.maximum_calibration_age_submissions
            << " maximum_calibration_residual_nanoseconds="
            << entry.maximum_calibration_residual_nanoseconds
            << " same_submission_gaps=" << entry.same_submission_gaps
            << " same_submission_gap_nanoseconds="
            << entry.same_submission_gap_nanoseconds
            << " submit_completed_before_gap_gaps="
            << entry.submit_completed_before_gap_gaps
            << " submit_call_overlaps_gap_gaps="
            << entry.submit_call_overlaps_gap_gaps
            << " submit_started_after_gap_gaps="
            << entry.submit_started_after_gap_gaps
            << " before_submit_call_gap_nanoseconds="
            << entry.before_submit_call_gap_nanoseconds
            << " submit_call_overlap_gap_nanoseconds="
            << entry.submit_call_overlap_gap_nanoseconds
            << " after_submit_return_gap_nanoseconds="
            << entry.after_submit_return_gap_nanoseconds
            << " clock_uncertainty_nanoseconds="
            << entry.clock_uncertainty_nanoseconds
            << " clock_residual_nanoseconds="
            << entry.clock_residual_nanoseconds
            << " unmatched_submission_gaps=" << entry.unmatched_submission_gaps
            << " unmatched_submission_gap_nanoseconds="
            << entry.unmatched_submission_gap_nanoseconds
            << " outstanding_submission_gap_nanoseconds="
            << entry.outstanding_submission_gap_nanoseconds
            << " no_outstanding_recorded_independent_cohort_gap_nanoseconds="
            << entry.no_outstanding_recorded_independent_cohort_gap_nanoseconds
            << " no_outstanding_unrecorded_independent_cohort_gap_nanoseconds="
            << entry
                   .no_outstanding_unrecorded_independent_cohort_gap_nanoseconds
            << " no_outstanding_no_independent_cohort_gap_nanoseconds="
            << entry.no_outstanding_no_independent_cohort_gap_nanoseconds
            << " temporal_state_unclassified_gap_nanoseconds="
            << entry.temporal_state_unclassified_gap_nanoseconds
            << " before_submit_cohort_depth_overflow_gaps="
            << entry.before_submit_cohort_depth_overflow_gaps
            << " before_submit_cohort_depth_overflow_nanoseconds="
            << entry.before_submit_cohort_depth_overflow_nanoseconds
            << " submitted_cohort_depth_overflow_gaps="
            << entry.submitted_cohort_depth_overflow_gaps
            << " submitted_cohort_depth_overflow_nanoseconds="
            << entry.submitted_cohort_depth_overflow_nanoseconds
            << " maximum_submitted_gpu_cohort_limit="
            << entry.maximum_submitted_gpu_cohort_limit << '\n';
        for (std::size_t depth = 0;
             depth < entry.post_submit_gap_counts_by_active_cohort_depth.size();
             ++depth) {
          const auto before_gaps =
              entry.before_submit_gap_counts_by_active_cohort_depth[depth];
          const auto before_nanoseconds =
              entry.before_submit_gap_nanoseconds_by_active_cohort_depth[depth];
          const auto post_gaps =
              entry.post_submit_gap_counts_by_active_cohort_depth[depth];
          const auto post_nanoseconds =
              entry.post_submit_gap_nanoseconds_by_active_cohort_depth[depth];
          if (!before_gaps && !before_nanoseconds && !post_gaps &&
              !post_nanoseconds)
            continue;
          std::cerr << "diagnostic_submitted_cohort_depth runtime_identity="
                    << entry.runtime_identity << " active_cohorts=" << depth
                    << " before_submit_gaps=" << before_gaps
                    << " before_submit_gap_nanoseconds=" << before_nanoseconds
                    << " post_submit_gaps=" << post_gaps
                    << " post_submit_gap_nanoseconds=" << post_nanoseconds
                    << '\n';
        }
      }
    for (const auto &entry : observations.device_transfer_timelines) {
      if (!entry.occupied)
        continue;
      const auto direction = [&] {
        using Direction = vulformer::ExecutionDiagnosticTransferDirection;
        switch (entry.direction) {
        case Direction::HostToDevice:
          return "host_to_device";
        case Direction::DeviceToHost:
          return "device_to_host";
        case Direction::DeviceToDevice:
          return "device_to_device";
        }
        return "invalid";
      }();
      std::cerr << "diagnostic_device_transfer_timeline runtime_identity="
                << entry.runtime_identity << " direction=" << direction
                << " timed_batches=" << entry.timed_batches
                << " copy_regions=" << entry.copy_regions
                << " bytes=" << entry.bytes
                << " summed_nanoseconds=" << entry.summed_nanoseconds
                << " union_nanoseconds=" << entry.union_nanoseconds
                << " overlap_compute_nanoseconds="
                << entry.overlap_compute_nanoseconds
                << " overlap_other_transfer_nanoseconds="
                << entry.overlap_other_transfer_nanoseconds
                << " minimum_nanoseconds=" << entry.minimum_nanoseconds
                << " median_nanoseconds=" << entry.median_nanoseconds
                << " p90_nanoseconds=" << entry.p90_nanoseconds
                << " p99_nanoseconds=" << entry.p99_nanoseconds
                << " maximum_nanoseconds=" << entry.maximum_nanoseconds << '\n';
    }
    for (const auto &gap : observations.queue_gaps) {
      if (!gap.occupied)
        continue;
      const auto print_operation_detail = [](const char *prefix,
                                             const auto &detail) {
        std::cerr << " example_" << prefix
                  << "_resource_identity=" << detail.resource_identity
                  << " example_" << prefix
                  << "_detail_execution_unit=" << detail.execution_unit
                  << " example_" << prefix
                  << "_semantic_role=" << detail.semantic_role << " example_"
                  << prefix
                  << "_detail_cohort_members=" << detail.cohort_members
                  << " example_" << prefix
                  << "_copy_regions=" << detail.copy_regions << " example_"
                  << prefix << "_transfer_bytes=" << detail.transfer_bytes
                  << " example_" << prefix << "_transfer_range_fingerprint="
                  << detail.transfer_range_fingerprint << " example_" << prefix
                  << "_first_source_storage_identity="
                  << detail.first_source_storage_identity << " example_"
                  << prefix << "_first_source_offset_bytes="
                  << detail.first_source_offset_bytes << " example_" << prefix
                  << "_first_destination_storage_identity="
                  << detail.first_destination_storage_identity << " example_"
                  << prefix << "_first_destination_offset_bytes="
                  << detail.first_destination_offset_bytes << " example_"
                  << prefix << "_producer_to_gather_barriers="
                  << detail.producer_to_gather_barriers << " example_" << prefix
                  << "_producer_to_compute_barriers="
                  << detail.producer_to_compute_barriers << " example_"
                  << prefix << "_compute_to_transfer_barriers="
                  << detail.compute_to_transfer_barriers;
      };
      const auto print_pipeline = [](const char *prefix, const auto &state) {
        std::cerr
            << ' ' << prefix << "_phase=" << static_cast<unsigned>(state.phase)
            << " example_" << prefix << "_live_requests=" << state.live_requests
            << " example_" << prefix
            << "_prepared_gpu_requests=" << state.prepared_gpu_requests
            << " example_" << prefix
            << "_cpu_attention_requests=" << state.cpu_attention_requests
            << " example_" << prefix
            << "_provider_ready_post_attention_requests="
            << state.provider_ready_post_attention_requests << " example_"
            << prefix << "_backend_lock_waiters=" << state.backend_lock_waiters
            << " example_" << prefix
            << "_cohort_members=" << state.cohort_members << " example_"
            << prefix << "_request=" << state.representative_request
            << " example_" << prefix
            << "_request_epoch=" << state.representative_request_epoch
            << " example_" << prefix
            << "_execution_unit=" << state.representative_execution_unit
            << " example_" << prefix << "_layer=" << state.representative_layer
            << " example_" << prefix
            << "_bridge_bank=" << state.representative_bridge_bank
            << " example_" << prefix
            << "_bridge_generation=" << state.representative_bridge_generation
            << " example_" << prefix
            << "_first_position=" << state.representative_first_position
            << " example_" << prefix
            << "_position_count=" << state.representative_position_count
            << " example_" << prefix << "_backend_entry_host_nanoseconds="
            << state.cohort_backend_entry_host_nanoseconds << " example_"
            << prefix << "_backend_lock_acquired_host_nanoseconds="
            << state.cohort_backend_lock_acquired_host_nanoseconds
            << " example_" << prefix << "_slot_ready_host_nanoseconds="
            << state.cohort_slot_ready_host_nanoseconds << " example_" << prefix
            << "_execution_begin_host_nanoseconds="
            << state.cohort_execution_begin_host_nanoseconds << " example_"
            << prefix << "_recorded_host_nanoseconds="
            << state.cohort_recorded_host_nanoseconds << " example_" << prefix
            << "_locked_preparation_nanoseconds="
            << state.cohort_locked_preparation_nanoseconds << " example_"
            << prefix << "_unlocked_fallback_nanoseconds="
            << state.cohort_unlocked_fallback_nanoseconds << " example_"
            << prefix << "_fallback_reacquire_nanoseconds="
            << state.cohort_fallback_reacquire_nanoseconds << " example_"
            << prefix
            << "_fallback_copy_count=" << state.cohort_fallback_copy_count
            << " example_" << prefix
            << "_cpu_completion_ready_host_nanoseconds="
            << state.cpu_completion_ready_host_nanoseconds << " example_"
            << prefix << "_cpu_completion_observed_host_nanoseconds="
            << state.cpu_completion_observed_host_nanoseconds << " example_"
            << prefix << "_cpu_settlement_finished_host_nanoseconds="
            << state.cpu_settlement_finished_host_nanoseconds << " example_"
            << prefix << "_provider_route_committed_host_nanoseconds="
            << state.provider_route_committed_host_nanoseconds << " example_"
            << prefix << "_provider_route_published_host_nanoseconds="
            << state.provider_route_published_host_nanoseconds << " example_"
            << prefix << "_provider_route_claimed_host_nanoseconds="
            << state.provider_route_claimed_host_nanoseconds << " example_"
            << prefix << "_originating_round_retained_host_nanoseconds="
            << state.originating_round_retained_host_nanoseconds << " example_"
            << prefix << "_complete_cohort_eligible_host_nanoseconds="
            << state.complete_cohort_eligible_host_nanoseconds << " example_"
            << prefix << "_deferred_round_claimed_host_nanoseconds="
            << state.deferred_round_claimed_host_nanoseconds << " example_"
            << prefix << "_primary_work_published_host_nanoseconds="
            << state.primary_work_published_host_nanoseconds << " example_"
            << prefix << "_deferred_worker_started_host_nanoseconds="
            << state.deferred_worker_started_host_nanoseconds << " example_"
            << prefix << "_resume_slot_blocked_host_nanoseconds="
            << state.resume_slot_blocked_host_nanoseconds << " example_"
            << prefix << "_resume_slot_released_host_nanoseconds="
            << state.resume_slot_released_host_nanoseconds << " example_"
            << prefix << "_resume_slot_releasing_claim_identity="
            << state.resume_slot_releasing_claim_identity << " example_"
            << prefix << "_resume_slot_releasing_slot="
            << state.resume_slot_releasing_slot << " example_" << prefix
            << "_active_submitted_gpu_cohorts="
            << state.active_submitted_gpu_cohorts << " example_" << prefix
            << "_submitted_gpu_cohort_limit="
            << state.submitted_gpu_cohort_limit;
      };
      std::cerr << "diagnostic_queue_gap runtime_identity="
                << gap.runtime_identity << " previous_kind="
                << static_cast<unsigned>(gap.previous_operation.kind)
                << " example_previous_stable_id="
                << gap.previous_operation.stable_id << " next_kind="
                << static_cast<unsigned>(gap.next_operation.kind)
                << " example_next_stable_id=" << gap.next_operation.stable_id
                << " gaps=" << gap.gaps
                << " total_nanoseconds=" << gap.total_nanoseconds
                << " maximum_nanoseconds=" << gap.maximum_nanoseconds
                << " example_previous_operation_sequence="
                << gap.previous_operation_sequence
                << " example_next_operation_sequence="
                << gap.next_operation_sequence;
      print_operation_detail("previous", gap.previous_detail);
      print_operation_detail("next", gap.next_detail);
      std::cerr << " example_previous_prepared_host_nanoseconds="
                << gap.previous_prepared_host_nanoseconds
                << " example_previous_submitted_host_nanoseconds="
                << gap.previous_submitted_host_nanoseconds
                << " example_previous_completion_observed_host_nanoseconds="
                << gap.previous_completion_observed_host_nanoseconds
                << " example_next_prepared_host_nanoseconds="
                << gap.next_prepared_host_nanoseconds
                << " example_next_submitted_host_nanoseconds="
                << gap.next_submitted_host_nanoseconds
                << " example_next_completion_observed_host_nanoseconds="
                << gap.next_completion_observed_host_nanoseconds
                << " example_previous_queue_submission_sequence="
                << gap.previous_queue_submission_sequence
                << " example_next_queue_submission_sequence="
                << gap.next_queue_submission_sequence
                << " example_next_queue_submit_begin_host_nanoseconds="
                << gap.next_queue_submit_begin_host_nanoseconds
                << " example_next_queue_submit_end_host_nanoseconds="
                << gap.next_queue_submit_end_host_nanoseconds
                << " example_gap_begin_host_nanoseconds="
                << gap.example_gap_begin_host_nanoseconds
                << " example_gap_end_host_nanoseconds="
                << gap.example_gap_end_host_nanoseconds
                << " example_clock_uncertainty_nanoseconds="
                << gap.example_clock_uncertainty_nanoseconds
                << " example_submit_to_next_start_lower_nanoseconds="
                << gap.example_submit_to_next_start_lower_nanoseconds
                << " example_submit_to_next_start_upper_nanoseconds="
                << gap.example_submit_to_next_start_upper_nanoseconds
                << " example_submission_relation="
                << static_cast<unsigned>(gap.example_submission_relation)
                << " before_submit_call_nanoseconds="
                << gap.before_submit_call_nanoseconds
                << " submit_call_overlap_nanoseconds="
                << gap.submit_call_overlap_nanoseconds
                << " after_submit_return_nanoseconds="
                << gap.after_submit_return_nanoseconds
                << " unmatched_submission_nanoseconds="
                << gap.unmatched_submission_nanoseconds
                << " outstanding_submission_nanoseconds="
                << gap.outstanding_submission_nanoseconds
                << " no_outstanding_recorded_independent_cohort_nanoseconds="
                << gap.no_outstanding_recorded_independent_cohort_nanoseconds
                << " no_outstanding_unrecorded_independent_cohort_nanoseconds="
                << gap.no_outstanding_unrecorded_independent_cohort_nanoseconds
                << " no_outstanding_no_independent_cohort_nanoseconds="
                << gap.no_outstanding_no_independent_cohort_nanoseconds
                << " temporal_state_unclassified_nanoseconds="
                << gap.temporal_state_unclassified_nanoseconds
                << " accumulated_clock_uncertainty_nanoseconds="
                << gap.accumulated_clock_uncertainty_nanoseconds
                << " accumulated_clock_residual_nanoseconds="
                << gap.accumulated_clock_residual_nanoseconds
                << " submit_to_next_start_lower_nanoseconds="
                << gap.submit_to_next_start_lower_nanoseconds
                << " submit_to_next_start_upper_nanoseconds="
                << gap.submit_to_next_start_upper_nanoseconds;
      print_pipeline("previous", gap.previous_pipeline);
      print_pipeline("next", gap.next_pipeline);
      std::cerr << " next_has_prepared_gpu_requests="
                << (gap.next_pipeline.prepared_gpu_requests != 0)
                << " next_has_cpu_attention_requests="
                << (gap.next_pipeline.cpu_attention_requests != 0)
                << " next_has_provider_ready_post_attention_requests="
                << (gap.next_pipeline.provider_ready_post_attention_requests !=
                    0)
                << " next_has_backend_lock_waiters="
                << (gap.next_pipeline.backend_lock_waiters != 0)
                << " next_has_cohort_members="
                << (gap.next_pipeline.cohort_members != 0);
      std::cerr << '\n';
    }
    if (runtime_count != 1)
      single_runtime_timestamp_modulus = 0;
    if (measured_window) {
      const bool within_timestamp_modulus =
          runtime_count == 1 &&
          vulformer::execution_diagnostic_window_within_timestamp_modulus(
              window_nanoseconds, single_runtime_timestamp_modulus);
      const bool available =
          within_timestamp_modulus && single_runtime_busy <= window_nanoseconds;
      if (!available)
        single_runtime_busy = 0;
      const auto idle =
          available ? window_nanoseconds - single_runtime_busy : 0;
      std::cerr << "diagnostic_device_window runtime_count=" << runtime_count
                << " serving_nanoseconds=" << window_nanoseconds
                << " busy_nanoseconds=" << single_runtime_busy
                << " idle_nanoseconds=" << idle
                << " timestamp_modulus_nanoseconds="
                << single_runtime_timestamp_modulus
                << " serving_window_within_timestamp_modulus="
                << (within_timestamp_modulus ? 1 : 0)
                << " queue_coverage_available=" << (available ? 1 : 0) << '\n';
    }
    for (const auto &entry : observations.transfers) {
      if (!entry.occupied)
        continue;
      const auto direction =
          vulformer::execution_diagnostic_transfer_direction_name(entry.direction);
      if (entry.direction ==
          vulformer::ExecutionDiagnosticTransferDirection::HostToDevice)
        checked_accumulate(committed_kv_h2d_bytes,
                           entry.committed_kv_page_bytes);
      std::cerr << "diagnostic_transfer direction=" << direction
                << " bridge_kind=" << entry.bridge_kind
                << " first_semantic_identity=" << entry.first_semantic_identity
                << " last_semantic_identity=" << entry.last_semantic_identity
                << " count=" << entry.count << " bytes=" << entry.bytes
                << " staged_count=" << entry.staged_count
                << " committed_kv_page_bytes=" << entry.committed_kv_page_bytes
                << " direct_write_intervals=" << entry.direct_write_intervals
                << " direct_write_nanoseconds="
                << entry.direct_write_nanoseconds
                << " direct_write_intervals_overlapping_compute="
                << entry.direct_write_intervals_overlapping_compute
                << " direct_write_overlap_compute_nanoseconds="
                << entry.direct_write_overlap_compute_nanoseconds
                << " direct_write_overlap_compute_lower_bound_nanoseconds="
                << entry.direct_write_overlap_compute_lower_bound_nanoseconds
                << " mapped_memory_property_flags="
                << entry.mapped_memory_property_flags
                << " mapped_arena_bytes=" << entry.mapped_arena_bytes
                << " non_coherent_atom_size=" << entry.non_coherent_atom_size
                << '\n';
    }
    for (const auto &entry : observations.batches) {
      if (!entry.occupied)
        continue;
      const auto kind =
          entry.kind == vulformer::ExecutionDiagnosticBatchKind::SingleGpuGemm
              ? "single_gpu_gemm"
              : "vulkan_expert";
      std::cerr << "diagnostic_batch kind=" << kind
                << " first_compatibility_identity="
                << entry.first_compatibility_identity
                << " last_compatibility_identity="
                << entry.last_compatibility_identity
                << " groups=" << entry.groups << " members=" << entry.members
                << " packed_rows=" << entry.packed_rows
                << " member_capacity=" << entry.member_capacity
                << " row_capacity=" << entry.row_capacity
                << " maximum_members=" << entry.maximum_members
                << " maximum_packed_rows=" << entry.maximum_packed_rows
                << " member_histogram=";
      bool first_histogram_entry = true;
      for (std::size_t index = 0; index < entry.member_count_histogram.size();
           ++index) {
        if (!entry.member_count_histogram[index])
          continue;
        if (!first_histogram_entry)
          std::cerr << ',';
        std::cerr << index + 1 << ':' << entry.member_count_histogram[index];
        first_histogram_entry = false;
      }
      std::cerr << '\n';
    }
    std::cerr << "diagnostic_integrity committed_kv_h2d_bytes="
              << committed_kv_h2d_bytes
              << " dropped_device_keys=" << observations.dropped_device_keys
              << " dropped_device_intervals="
              << observations.dropped_device_intervals
              << " dropped_transfer_keys=" << observations.dropped_transfer_keys
              << " dropped_host_transfer_intervals="
              << observations.dropped_host_transfer_intervals
              << " dropped_batch_keys=" << observations.dropped_batch_keys
              << " dropped_batch_histogram_groups="
              << observations.dropped_batch_histogram_groups
              << " dropped_request_keys=" << observations.dropped_request_keys
              << " dropped_fence_wait_keys="
              << observations.dropped_fence_wait_keys
              << " dropped_fence_wait_intervals="
              << observations.dropped_fence_wait_intervals
              << " dropped_queue_gap_groups="
              << observations.dropped_queue_gap_groups
              << " dropped_queue_gap_nanoseconds="
              << observations.dropped_queue_gap_nanoseconds << '\n';
  }

  static void checked_accumulate(std::uint64_t &destination,
                                 std::uint64_t value) noexcept {
    if (value > std::numeric_limits<std::uint64_t>::max() - destination)
      ::vulformer::process_fatal_invariant("inference CLI timing accumulation overflow");
    destination += value;
  }

  vulformer::ExecutionDiagnosticTimingSession session_;
  std::chrono::steady_clock::time_point started_;
};

// Emits stable key/value records to stderr so generated text and JSONL remain
// machine-readable and unchanged.
void report_memory(const vulformer::InferenceCliMemorySnapshot &memory,
                   std::string_view failure) {
  if (!memory.requested)
    return;
  std::cerr << "diagnostic_memory schema=production-memory-v1 "
               "scope=owner_reported_excluding_allocator_driver_os_overhead\n";
  std::cerr << "diagnostic_memory category=model_source available="
            << (memory.model_source_available ? 1 : 0)
            << " container_bytes=" << memory.model_source_bytes << '\n';
  if (!memory.service_snapshot_available) {
    std::cerr << "diagnostic_memory category=service available=0";
    if (!failure.empty())
      std::cerr << " diagnostic=" << std::quoted(std::string(failure));
    std::cerr << '\n';
    return;
  }
  const auto &info = memory.service;
  std::cerr << "diagnostic_memory category=weights available="
            << info.weight_source_available
            << " source_payload_bytes=" << info.weight_source_bytes
            << " device_breakdown_available="
            << info.device_weight_breakdown_available
            << " device_bytes=" << info.device_weight_bytes << '\n';
  std::cerr << "diagnostic_memory category=host_kv available="
            << info.host_kv_memory_available
            << " allocated_bytes=" << info.host_kv_allocated_bytes
            << " capacity_bytes=" << info.host_kv_capacity_bytes << '\n';
  std::cerr << "diagnostic_memory category=device_model available="
            << info.device_memory_available
            << " resident_bytes=" << info.device_model_bytes
            << " immutable_auxiliary_bytes="
            << info.device_immutable_auxiliary_bytes << '\n';
  std::cerr << "diagnostic_memory category=device_workspace available="
            << info.device_workspace_available
            << " shared_bytes=" << info.device_shared_workspace_bytes
            << " request_current_bytes=" << info.device_request_workspace_bytes
            << " request_peak_bytes="
            << info.device_peak_request_workspace_bytes
            << " request_maximum_bytes="
            << info.device_maximum_request_workspace_bytes
            << " transient_capacity_bytes="
            << info.device_transient_capacity_bytes << '\n';
  std::cerr << "diagnostic_memory category=kv_residency available="
            << info.kv_residency_available << " device_live_allocation_bytes="
            << info.device_live_allocation_bytes
            << " device_peak_allocation_bytes="
            << info.device_peak_allocation_bytes
            << " fixed_pool_allocation_bytes="
            << info.fixed_pool_allocation_bytes
            << " fixed_pool_free_pages=" << info.fixed_pool_free_pages
            << " fixed_pool_reserved_pages=" << info.fixed_pool_reserved_pages
            << " fixed_pool_occupied_pages=" << info.fixed_pool_occupied_pages
            << " fixed_pool_retiring_pages=" << info.fixed_pool_retiring_pages
            << " kv_demotion_bytes=" << info.kv_demotion_bytes
            << " kv_promotion_bytes=" << info.kv_promotion_bytes
            << " kv_evacuation_bytes=" << info.kv_evacuation_bytes
            << " weight_reload_bytes=" << info.weight_reload_bytes
            << " weight_to_kv_transitions=" << info.weight_to_kv_transitions
            << '\n';
  std::cerr << "diagnostic_memory category=device_peaks available="
            << info.device_peak_available
            << " construction_bytes=" << info.device_construction_peak_bytes
            << " execution_bytes=" << info.device_execution_peak_bytes << '\n';
  std::cerr << "diagnostic_memory category=staging available="
            << info.staging_capacity_available
            << " device_capacity_bytes=" << info.device_staging_capacity_bytes
            << " host_capacity_bytes=" << info.host_staging_capacity_bytes
            << '\n';
}

void usage() {
  std::cout
      << "Usage: vulformer-cli -m <model_path> [options]\n"
      << "Options:\n"
      << "  -z <tokenizer_path>  Explicit tokenizer override (currently "
         "unsupported)\n"
      << "  -i <prompt>          Input prompt (default: \"\")\n"
      << "  -n <steps>           Maximum new completion tokens\n"
      << "  --mtp-device DEVICE MTP GPU; default: selected GPU with most free VRAM\n"
      << "  --mtp-assistant PATH Matched Gemma 4 assistant GGUF or HF directory\n"
      << "  --mtp-draft-tokens COUNT|auto|disable\n"
      << "                         Draft depth (default: auto for an embedded predictor or a configured assistant).\n"
      << "                         Use disable to turn MTP off.\n"
      << "  --max-tokens <count>  Maximum prompt plus completion tokens "
         "(default: model context window)\n"
      << "  -t, --temperature <value>  Explicit request temperature\n"
      << "  --top-p <value>     Explicit nucleus probability (0, 1]\n"
      << "  --top-k <count>     Explicit top-k; 0 disables it\n"
      << "  --seed <integer>    Explicit 64-bit sampling seed\n"
      << "  --dump               Export Layer 0 internal states to .bin files "
         "(first token)\n"
      << "  --perplexity         Display NLL for each output token and final "
         "overall perplexity\n"
      << "  --trace config|kv|commands|all  Enable the selected trace, repeatable\n"
      << "  --diagnostic-timing  Emit aggregate execution-stage timing to "
         "stderr\n"
      << "  --check <name>      Runtime checks (repeatable, active in Release; "
         "default: off)\n"
      << "                       Available: "
      << vulformer::application::runtime_check_names_text()
      << "; all enables every check\n"
      << "  --verify-logits FILE  Teacher-force a top-3 JSON fixture (auto KV uses f32)\n"
      << "  --logit-tolerance N   Maximum absolute error for --verify-logits (default 0.001)\n"
      << "  --logits-output FILE Save per-step full-vocabulary logits as "
         "JSONL\n"
      << "  --prefill-logits-output FILE Save the first generated token's "
         "full-vocabulary logits as JSONL\n"
      << "  --diagnostic-memory  Emit owner-reported model and buffer byte "
         "counts to stderr\n"
      << "  --diagnostic-web-vram-ceiling  Use Web Chat's default Vulkan "
         "heap headroom for matched timing probes\n"
      << "  --diagnostic-warmup-repetitions <count>  Warm the same JSONL "
         "service before opening the diagnostic serving window\n"
      << "  --diagnostic-device-interval-capacity <count>  Explicit bounded "
         "device-interval storage for diagnostic JSONL measurement "
         "(default: "
      << vulformer::kInferenceCliDiagnosticDeviceIntervalCapacity << ")\n"
      << "  --diagnostic-device-intervals-output <file>  Export completed "
         "GPU intervals after diagnostic JSONL capture\n"
      << "  --diagnostic-cohort-start-alignment  Admit and start one complete "
         "JSONL cohort together (diagnostic measurement only)\n"
      << "  --diagnostic-stage-rendezvous  Also rendezvous compatible Vulkan "
         "GEMM stages across that cohort (diagnostic measurement only)\n"
      << "  --threads <count>    CPU workers (default: all OS-reported "
         "hardware threads)\n"
      << "  --prefill-max-rows <count>  Maximum physical prefill rows (default: 512)\n"
      << "  --max-ram-mib <N>          MiB: positive = RSS ceiling, negative = RAM reserve (default: reserve 25%, 2-8 GiB)\n"
      << "  --host-arena-mib <N>       Total Vulkan host growth budget across GPUs (default: auto)\n"
      << "  --prefill-min-rows <count>  Minimum rows for dynamic prefill (default: up to 8)\n"
      << "  --physical-rows <count>  Physical batch ceiling and default prefill maximum\n"
      << "  --vulkan-preparation-lanes <count>  Concurrent shared-Gemma "
         "Vulkan layer preparations (default: 1, bounded by active requests)\n"
      << "  --vulkan-finalization-lanes <count>  Concurrent shared-Gemma "
         "Vulkan final-logit operations (default: 1)\n"
      << "  --gemm-tuning-budget-ms <count>  GPU time per device and quantized GEMM "
         "shape, including warm-up (ms, default: 500, or 120000 with "
         "--gemm-tuning-save)\n"
      << "  --verbose            Print every quantized Vulkan GEMM tuning "
         "choice, "
         "eligible candidate, and measured median when available\n"
      << "  --gemm-tuning-save <path>  Write editable quantized tuning choices "
         "as "
         "JSONL\n"
      << "  --gemm-tuning-load <path>  Replay exact validated choices without "
         "probes\n"
      << "  --workspace-bytes <count>  Logical execution-capacity planning "
         "budget in bytes; omitted means no explicit ceiling and allocates "
         "only the structurally required execution workspace\n"
      << "  --requests-jsonl <path>  Bounded production multi-request input\n"
      << "  --chat               Apply the model chat template to -i as one "
         "user message\n"
      << "  --no-thinking        Disable thinking in --chat templates that "
         "support it (enabled by default; output remains raw text)\n"
      << "  --no-bos             Disable adding BOS (Beginning of Sequence) "
         "token\n"
      << "  --execution-path <auto|production>  Execution route "
         "(default: auto)\n"
      << "  --execution-backend <cpu|vulkan>  Model execution backend "
         "(default: cpu)\n"
      << "  --kv-placement <cpu|gpu|adaptive|weight-aligned|weight-offload>\n"
         "      KV placement (default: cpu). Weight-offload places whole layers and their KV together.\n"
      << "  --kv-gpu-pool-tokens <N>  Initial GPU KV pool tokens per physical "
         "owner for adaptive and weight-offload (default: automatic)\n"
      << "  --kv-cpu-threshold-tokens <N>  Adaptive KV long-context CPU "
         "preference (default: capacity only)\n"
      << "  --activation-storage <fp32|fp16|bf16>  Retained activation "
         "storage (default: fp32 on every backend; fp16/bf16 require "
         "performance mode)\n"
      << "  --computation-mode <performance|correctness|forced-correctness>  "
         "Arithmetic mode "
         "(default: performance; correctness requires fp32 storage and "
         "near-IEEE-754 FP32 device controls; forced-correctness is a "
         "lavapipe-only diagnostic attempt)\n"
      << "  --correctness       Select correctness computation mode "
         "(shorthand for --computation-mode correctness)\n"
      << "  --cpu-gemm-input <auto|floating>  CPU GEMM input selection "
         "(default: auto; floating disables VNNI without changing mode)\n"
      << "  --kv-storage <auto|f32|q4|q8|q10>  KV storage (default: auto: q10 "
         "for performance, f32 for correctness; ordinary "
         "models support CPU, adaptive, or GPU-only KV; DeepSeek V2 supports "
         "CPU, GPU-only, adaptive, or weight-aligned KV; DeepSeek V3 supports "
         "CPU KV)\n"
      << "  --experimental <gpu-fused-attention|gpu-float32-projections|"
         "gpu-int8-projections|gpu-float16-projections>  "
         "Enable one named experimental feature; may be repeated\n"
      << "  --experiment NAME=VALUE  Experimental setting "
         "(repeatable; cpu.avx512=off|on (allow AVX-512 dispatch; default on; startup only), pref.route=unified, "
         "pref.max-concurrency=N (0: no additional limit), "
         "pref.separate-cpu-kv-cohorts=on|off (default on), "
         "decode.cohorts=grouped|devices (decode-only GPU KV; default grouped; devices requires separate CPU/GPU KV), "
         "kv.maintenance-scope=auto|full-drain, kv.relocation=on|off (GPU-only), "
         "placement.forecast-requests=N (default 8; 0: default, 1: bootstrap "
         "only), "
         "execution.slot-idle-seconds=N (default 60 seconds; one idle slot per interval), "
         "mtp.attention-rows=N (shared attention rows per execution slot; default 4), "
         "tuning.gemm-budget-ms=N (GPU ms per device and quantized GEMM shape; 0: service "
         "default), "
         "pref.cohort-floor=devices|devices-plus-one (prefill physical cohort target), "
         "kv.defer-new-starts-with-cpu-kv=off|on (adaptive KV; default off), "
         "pref.input-conversion=auto|serial (wide Vulkan GEMM; default auto), "
         "pref.tiled-input-conversion=auto|serial (tiled Vulkan GEMM; default auto), "
         "pref.wavefront-inputs=off|on (host preparation; default on), "
         "pref.row-batch=off|on, pref.reader=established|compiled "
         "(compiled requires retained or owned), gpip.banks=1|2, "
         "gpip.layer-composition=off|on, gpip.prefill-overlap=off|on "
         "(enabled GPIP options require two banks), "
         "skv.split=auto|off|"
         "2|4|8|16|32, skv.min-visible-tokens, "
         "skv.tokens-per-partition, skv.max-partitions, "
         "skv.max-base-workgroups, "
         "kv.anv-copy-workaround=off|on (Intel Mesa KV compaction; default on), "
         "kv.relocation-plan=legacy|compressed (default compressed), kv.relocation-amplification-milli=N (default 2000), kv.defrag-scratch-mib=N (per-GPU KV defrag scratch; default 1), "
         "kv.fixed-cpu-layers=N or "
         "kv.fixed-cpu-layer-range=BEGIN:END (adaptive KV; fixed CPU physical "
         "owners), kcr.command-cache-entries=N (one shared recording cache; "
         "default " << vulformer::application::kDefaultCommandCacheEntries
      << "), kcr.capacity-pages=N "
         "(positive pages; default 8))\n"
      << "  --device <device-id>  Execution device: cpu, dvulkan:N, "
         "ivulkan:N, or ovulkan:N; separate multiple GPUs with commas (Vulkan "
         "default: dvulkan:0)\n"
      << "  --cpu-layer-range <begin:end>  Keep these whole layers on CPU; "
         "or COUNT for the first COUNT layers; repeatable\n"
      << "  --cpu-expert-range <layer:begin:end>  Keep these experts on CPU; "
         "repeatable\n"
      << "  --gpu-device <device-id>  Add a peer Vulkan GPU; repeatable\n"
      << "  --gpu-layer-range <begin:end@device-id>  Place layers on a GPU; "
         "or COUNT@device-id for 0:COUNT; repeatable\n"
      << "  --gpu-expert-range <layer:begin:end@device-id>  Place experts on a "
         "GPU; repeatable\n"
      << "  --gpu-memory-mib <MiB>  Vulkan device memory limit for fixed "
         "placement\n"
      << "  --gemm-backend <cpu|vulkan>  Deprecated alias for "
         "--execution-backend\n"
      << "  --experimental-resident-ffn-backend <off|vulkan>  Resident FFN "
         "backend (default: off)\n";
  vulformer::application::print_vulkan_device_help(std::cout);
}

int main(int argc, char *argv[]) {
  if (argc == 2 && (std::strcmp(argv[1], "--help") == 0 ||
                    std::strcmp(argv[1], "-h") == 0)) {
    usage();
    return 0;
  }
  std::string model_path;
  std::string mtp_assistant_path;
  std::string mtp_device;
  std::uint64_t mtp_draft_tokens = VULFORMER_MTP_DRAFT_TOKENS_AUTO;
  std::string tokenizer_path;
  std::string prompt = "";
  int steps = 0;
  std::optional<std::uint64_t> total_token_budget;
  float temperature = 0.0f;
  bool temperature_was_set = false;
  std::optional<float> top_p;
  std::optional<int> top_k;
  std::optional<std::uint64_t> seed;
  bool dump = false;
  bool perplexity = false;
  bool trace_step = false;
  bool trace_anomaly = false;
  bool trace_config = false;
  bool trace_commands = false;
  bool diagnostic_timing = false;
  std::vector<std::string> checks;
  bool diagnostic_memory = false;
  bool diagnostic_web_vram_ceiling = false;
  std::string logits_output;
  std::optional<std::string> verify_path;
  std::optional<float> logit_tolerance;
  bool prefill_logits_only = false;
  std::size_t diagnostic_warmup_repetitions = 0;
  std::optional<std::size_t> diagnostic_device_interval_capacity;
  std::string diagnostic_device_intervals_output;
  bool diagnostic_cohort_start_alignment = false;
  bool diagnostic_stage_rendezvous = false;
  bool chat = false;
  bool thinking = true;
  bool no_bos = false;
  std::string execution_backend = "cpu";
  vulformer_activation_storage activation_storage =
      VULFORMER_ACTIVATION_STORAGE_DEFAULT;
  vulformer_computation_mode computation_mode =
      VULFORMER_COMPUTATION_MODE_PERFORMANCE;
  vulformer_cpu_gemm_input cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_AUTO;
  vulformer_kv_storage_mode kv_storage_mode = VULFORMER_KV_STORAGE_AUTO;
  bool forced_correctness = false;
  vulformer_kv_placement kv_placement = VULFORMER_KV_PLACEMENT_CPU;
  std::uint64_t kv_gpu_pool_tokens = 0, kv_cpu_threshold_tokens = 0;
  vulformer_experimental_features experimental_features = 0;
  vulformer::application::ExperimentOptions experiment_options;
  std::optional<std::string> device_id;
  std::vector<vulformer::InferenceCliCpuPlacement> cpu_placements;
  std::vector<vulformer::application::GpuPlacementRange> gpu_placements;
  std::vector<std::string> gpu_devices;
  std::uint64_t placement_sequence = 0;
  std::optional<std::uint64_t> gpu_memory_limit_bytes;
  std::string resident_ffn_backend = "off";
  vulformer::InferenceCliExecutionPath execution_path =
      vulformer::InferenceCliExecutionPath::Auto;
  std::optional<std::size_t> requested_threads;
  std::optional<std::uint64_t> physical_execution_rows;
  std::int64_t max_ram_mib = 0;
  std::uint64_t host_arena_mib = 0;
  std::uint64_t prefill_min_rows = 0;
  std::uint64_t prefill_max_rows = 0;
  std::optional<std::uint64_t> workspace_budget_bytes;
  std::optional<std::uint64_t> vulkan_layer_preparation_lane_count;
  std::optional<std::uint64_t> vulkan_finalization_lane_count;
  std::optional<std::uint64_t> vulkan_gemm_tuning_budget_ms;
  bool verbose = false;
  std::optional<std::string> vulkan_gemm_tuning_save_path;
  std::optional<std::string> vulkan_gemm_tuning_load_path;
  std::optional<std::string> requests_jsonl_path;
  bool prompt_was_set = false;
  bool steps_was_set = false;

  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "-m") == 0 && i + 1 < argc)
      model_path = argv[++i];
    else if (strcmp(argv[i], "--mtp-device") == 0 && i + 1 < argc)
      mtp_device = argv[++i];
    else if (strcmp(argv[i], "--mtp-assistant") == 0 && i + 1 < argc)
      mtp_assistant_path = argv[++i];
    else if (strcmp(argv[i], "--mtp-draft-tokens") == 0 && i + 1 < argc) {
      const std::string_view mode = argv[++i];
      if (mode == "auto") mtp_draft_tokens = VULFORMER_MTP_DRAFT_TOKENS_AUTO;
      else if (mode == "disable") mtp_draft_tokens = 0;
      else if (!parse_unsigned_64(argv[i], mtp_draft_tokens) || !mtp_draft_tokens ||
               mtp_draft_tokens >= std::numeric_limits<std::size_t>::max()) {
        std::cerr << "Error: invalid MTP draft token count\n";
        return 1;
      }
    }
    else if (strcmp(argv[i], "-z") == 0 && i + 1 < argc)
      tokenizer_path = argv[++i];
    else if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) {
      prompt = argv[++i];
      prompt_was_set = true;
    } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
      if (!parse_int(argv[++i], steps)) {
        std::cerr << "Error: invalid maximum token count\n";
        return 1;
      }
      steps_was_set = true;
    } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid maximum total token budget\n";
        return 1;
      }
      total_token_budget = static_cast<std::uint64_t>(parsed);
    } else if ((strcmp(argv[i], "-t") == 0 ||
                strcmp(argv[i], "--temperature") == 0) &&
               i + 1 < argc) {
      if (!parse_float(argv[++i], temperature)) {
        std::cerr << "Error: invalid temperature\n";
        return 1;
      }
      temperature_was_set = true;
    } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
      float parsed = 0.0f;
      if (!parse_float(argv[++i], parsed) || !std::isfinite(parsed) ||
          parsed <= 0.0f || parsed > 1.0f) {
        std::cerr << "Error: invalid top-p\n";
        return 1;
      }
      top_p = parsed;
    } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
      int parsed = 0;
      if (!parse_int(argv[++i], parsed) || parsed < 0) {
        std::cerr << "Error: invalid top-k\n";
        return 1;
      }
      top_k = parsed;
    } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      std::uint64_t parsed = 0;
      if (!parse_unsigned_64(argv[++i], parsed)) {
        std::cerr << "Error: invalid seed\n";
        return 1;
      }
      seed = parsed;
    } else if (strcmp(argv[i], "--dump") == 0)
      dump = true;
    else if (strcmp(argv[i], "--perplexity") == 0)
      perplexity = true;
    else if (strcmp(argv[i], "--trace") == 0) {
      const std::string_view trace = i + 1 < argc ? argv[++i] : "";
      const bool all = trace == "all";
      if (!all && trace != "config" && trace != "kv" && trace != "commands") {
        std::cerr << "Error: --trace needs config, kv, commands, or all\n";
        return 1;
      }
      trace_config |= all || trace == "config";
      trace_commands |= all || trace == "commands";
      if (all || trace == "kv")
        experiment_options.enable_kv_trace();
    } else if (strcmp(argv[i], "--trace-step") == 0)
      trace_step = true;
    else if (strcmp(argv[i], "--trace-anomaly") == 0)
      trace_anomaly = true;
    else if (strcmp(argv[i], "--trace-config") == 0)
      trace_config = true;
    else if (strcmp(argv[i], "--diagnostic-timing") == 0)
      diagnostic_timing = true;
    else if (strcmp(argv[i], "--check") == 0) {
      if (i + 1 >= argc) {
        std::cerr << "Error: --check requires a name ("
                  << vulformer::application::runtime_check_names_text() << ")\n";
        return 1;
      }
      try {
        vulformer::application::add_runtime_check(checks, argv[++i]);
      } catch (const std::invalid_argument &error) {
        std::cerr << "Error: --check: " << error.what() << '\n';
        return 1;
      }
    }
    else if (strcmp(argv[i], "--diagnostic-memory") == 0)
      diagnostic_memory = true;
    else if (strcmp(argv[i], "--diagnostic-web-vram-ceiling") == 0)
      diagnostic_web_vram_ceiling = true;
    else if (strcmp(argv[i], "--verify-logits") == 0 && i + 1 < argc) {
      verify_path = argv[++i];
    } else if (strcmp(argv[i], "--logit-tolerance") == 0 && i + 1 < argc) {
      float value = 0;
      if (!parse_float(argv[++i], value) || !std::isfinite(value) || value < 0) {
        std::cerr << "Error: invalid --logit-tolerance\n";
        return 1;
      }
      logit_tolerance = value;
    } else if ((strcmp(argv[i], "--logits-output") == 0 ||
              strcmp(argv[i], "--prefill-logits-output") == 0) && i + 1 < argc) {
      const char *option = argv[i];
      prefill_logits_only = strcmp(option, "--prefill-logits-output") == 0;
      logits_output = argv[++i];
      if (logits_output.empty()) {
        std::cerr << "Error: " << option << " requires a nonempty path\n";
        return 1;
      }
    } else if (strcmp(argv[i], "--diagnostic-warmup-repetitions") == 0 &&
               i + 1 < argc) {
      if (!parse_positive_size(argv[++i], diagnostic_warmup_repetitions)) {
        std::cerr << "Error: invalid diagnostic warm-up repetition count\n";
        return 1;
      }
    } else if (strcmp(argv[i], "--diagnostic-device-interval-capacity") == 0 &&
               i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid diagnostic device interval capacity\n";
        return 1;
      }
      diagnostic_device_interval_capacity = parsed;
    } else if (strcmp(argv[i], "--diagnostic-device-intervals-output") == 0 &&
               i + 1 < argc) {
      diagnostic_device_intervals_output = argv[++i];
      if (diagnostic_device_intervals_output.empty()) {
        std::cerr << "Error: diagnostic device interval output needs a file\n";
        return 1;
      }
    } else if (strcmp(argv[i], "--diagnostic-cohort-start-alignment") == 0) {
      diagnostic_cohort_start_alignment = true;
    } else if (strcmp(argv[i], "--diagnostic-stage-rendezvous") == 0) {
      diagnostic_stage_rendezvous = true;
    } else if (strcmp(argv[i], "--chat") == 0)
      chat = true;
    else if (strcmp(argv[i], "--no-thinking") == 0)
      thinking = false;
    else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid CPU thread count\n";
        return 1;
      }
      requested_threads = parsed;
    } else if (strcmp(argv[i], "--physical-rows") == 0 && i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid physical execution row count\n";
        return 1;
      }
      physical_execution_rows = static_cast<std::uint64_t>(parsed);
    } else if (strcmp(argv[i], "--max-ram-mib") == 0 && i + 1 < argc) {
      const auto parsed = vulformer::parse_ram_limit(argv[++i]);
      if (!parsed) {
        std::cerr << "Error: invalid --max-ram-mib value\n";
        return 1;
      }
      max_ram_mib = *parsed;
    } else if (strcmp(argv[i], "--host-arena-mib") == 0 && i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed) ||
          parsed > std::numeric_limits<std::uint64_t>::max() / (1024 * 1024)) {
        std::cerr << "Error: invalid host arena budget in MiB\n";
        return 1;
      }
      host_arena_mib = parsed;
    } else if (strcmp(argv[i], "--prefill-min-rows") == 0 && i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid minimum prefill row count\n";
        return 1;
      }
      prefill_min_rows = static_cast<std::uint64_t>(parsed);
    } else if (strcmp(argv[i], "--prefill-max-rows") == 0 && i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid maximum prefill row count\n";
        return 1;
      }
      prefill_max_rows = static_cast<std::uint64_t>(parsed);
    } else if (strcmp(argv[i], "--workspace-bytes") == 0 && i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid execution workspace byte budget\n";
        return 1;
      }
      workspace_budget_bytes = static_cast<std::uint64_t>(parsed);
    } else if (strcmp(argv[i], "--vulkan-preparation-lanes") == 0 &&
               i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid Vulkan preparation lane count\n";
        return 1;
      }
      vulkan_layer_preparation_lane_count = static_cast<std::uint64_t>(parsed);
    } else if (strcmp(argv[i], "--vulkan-finalization-lanes") == 0 &&
               i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid Vulkan finalization lane count\n";
        return 1;
      }
      vulkan_finalization_lane_count = static_cast<std::uint64_t>(parsed);
    } else if (strcmp(argv[i], "--gemm-tuning-budget-ms") == 0 &&
               i + 1 < argc) {
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid Vulkan GEMM tuning budget\n";
        return 1;
      }
      vulkan_gemm_tuning_budget_ms = static_cast<std::uint64_t>(parsed);
    } else if (strcmp(argv[i], "--verbose") == 0) {
      verbose = true;
    } else if (strcmp(argv[i], "--gemm-tuning-save") == 0 && i + 1 < argc) {
      vulkan_gemm_tuning_save_path = argv[++i];
    } else if (strcmp(argv[i], "--gemm-tuning-load") == 0 && i + 1 < argc) {
      vulkan_gemm_tuning_load_path = argv[++i];
    } else if (strcmp(argv[i], "--requests-jsonl") == 0 && i + 1 < argc)
      requests_jsonl_path = argv[++i];
    else if (strcmp(argv[i], "--no-bos") == 0)
      no_bos = true;
    else if (strcmp(argv[i], "--execution-path") == 0 && i + 1 < argc) {
      const std::string value = argv[++i];
      if (value == "auto")
        execution_path = vulformer::InferenceCliExecutionPath::Auto;
      else if (value == "production")
        execution_path = vulformer::InferenceCliExecutionPath::Production;
      else {
        std::cerr << "Error: invalid --execution-path value '" << value
                  << "'. Expected 'auto' or 'production'.\n";
        return 1;
      }
    } else if ((strcmp(argv[i], "--execution-backend") == 0 ||
                strcmp(argv[i], "--gemm-backend") == 0) &&
               i + 1 < argc)
      execution_backend = argv[++i];
    else if (strcmp(argv[i], "--kv-placement") == 0 && i + 1 < argc) {
      const std::string value = argv[++i];
      const auto placement = vulformer::application::parse_kv_placement(value);
      if (!placement) {
        std::cerr
            << "Error: invalid KV placement value '" << value
            << "'. Expected cpu, gpu, adaptive, weight-aligned, or weight-offload.\n";
        return 1;
      }
      kv_placement = *placement;
    } else if ((strcmp(argv[i], "--kv-gpu-pool-tokens") == 0 ||
                strcmp(argv[i], "--kv-cpu-threshold-tokens") == 0) &&
               i + 1 < argc) {
      const bool pool = strcmp(argv[i], "--kv-gpu-pool-tokens") == 0;
      std::size_t parsed = 0;
      if (!parse_positive_size(argv[++i], parsed)) {
        std::cerr << "Error: invalid adaptive KV token setting\n";
        return 1;
      }
      (pool ? kv_gpu_pool_tokens : kv_cpu_threshold_tokens) = parsed;
    } else if (strcmp(argv[i], "--activation-storage") == 0 && i + 1 < argc) {
      const std::string value = argv[++i];
      if (value == "fp32")
        activation_storage = VULFORMER_ACTIVATION_STORAGE_FLOAT32;
      else if (value == "fp16")
        activation_storage = VULFORMER_ACTIVATION_STORAGE_FLOAT16;
      else if (value == "bf16")
        activation_storage = VULFORMER_ACTIVATION_STORAGE_BFLOAT16;
      else {
        std::cerr << "Error: invalid activation storage value '" << value
                  << "'. Expected 'fp32', 'fp16', or 'bf16'.\n";
        return 1;
      }
    } else if (strcmp(argv[i], "--correctness") == 0) {
      computation_mode = VULFORMER_COMPUTATION_MODE_CORRECTNESS;
      forced_correctness = false;
    } else if (strcmp(argv[i], "--experimental") == 0 && i + 1 < argc) {
      const std::string value = argv[++i];
      if (value == "gpu-fused-attention")
        experimental_features |= VULFORMER_EXPERIMENTAL_GPU_FUSED_ATTENTION;
      else if (value == "gpu-float32-projections")
        experimental_features |= VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS;
      else if (value == "gpu-int8-projections")
        experimental_features |= VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS;
      else if (value == "gpu-float16-projections")
        experimental_features |= VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS;
      else {
        std::cerr << "Error: unknown experimental feature '" << value
                  << "'. Expected 'gpu-fused-attention', "
                     "'gpu-float32-projections', 'gpu-int8-projections', or "
                     "'gpu-float16-projections'.\n";
        return 1;
      }
    } else if (strcmp(argv[i], "--experiment") == 0 && i + 1 < argc) {
      try {
        experiment_options.apply(argv[++i]);
      } catch (const std::invalid_argument &error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
      }
    } else if (strcmp(argv[i], "--computation-mode") == 0 && i + 1 < argc) {
      const std::string value = argv[++i];
      if (value == "performance") {
        computation_mode = VULFORMER_COMPUTATION_MODE_PERFORMANCE;
        forced_correctness = false;
      } else if (value == "correctness") {
        computation_mode = VULFORMER_COMPUTATION_MODE_CORRECTNESS;
        forced_correctness = false;
      } else if (value == "forced-correctness") {
        computation_mode = VULFORMER_COMPUTATION_MODE_CORRECTNESS;
        forced_correctness = true;
      } else {
        std::cerr << "Error: invalid computation mode value '" << value
                  << "'. Expected 'performance', 'correctness', or "
                     "'forced-correctness'.\n";
        return 1;
      }
    } else if (strcmp(argv[i], "--cpu-gemm-input") == 0 && i + 1 < argc) {
      const std::string value = argv[++i];
      if (value == "auto")
        cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_AUTO;
      else if (value == "floating")
        cpu_gemm_input = VULFORMER_CPU_GEMM_INPUT_FLOATING;
      else {
        std::cerr << "Error: invalid CPU GEMM input '" << value
                  << "'. Expected 'auto' or 'floating'.\n";
        return 1;
      }
    } else if (strcmp(argv[i], "--kv-storage") == 0 && i + 1 < argc) {
      const std::string value = argv[++i];
      if (value == "auto")
        kv_storage_mode = VULFORMER_KV_STORAGE_AUTO;
      else if (value == "f32")
        kv_storage_mode = VULFORMER_KV_STORAGE_F32;
      else if (value == "q8")
        kv_storage_mode = VULFORMER_KV_STORAGE_Q8_32_F32;
      else if (value == "q10")
        kv_storage_mode = VULFORMER_KV_STORAGE_Q10_32_F32;
      else if (value == "q4")
        kv_storage_mode = VULFORMER_KV_STORAGE_Q4_16_F16;
      else {
        std::cerr << "Error: invalid KV storage '" << value
                  << "'. Expected 'auto', 'f32', 'q4', 'q8', or 'q10'.\n";
        return 1;
      }
    } else if ((strcmp(argv[i], "--cpu-layer-range") == 0 ||
                strcmp(argv[i], "--cpu-expert-range") == 0) &&
               i + 1 < argc) {
      const bool expert = strcmp(argv[i], "--cpu-expert-range") == 0;
      auto placement =
          vulformer::application::parse_cpu_placement(argv[++i], expert);
      if (!placement) {
        std::cerr << "Error: invalid CPU placement range\n";
        return 1;
      }
      placement->sequence = ++placement_sequence;
      cpu_placements.push_back(*placement);
    } else if ((strcmp(argv[i], "--gpu-layer-range") == 0 ||
                strcmp(argv[i], "--gpu-expert-range") == 0) &&
               i + 1 < argc) {
      const bool expert = strcmp(argv[i], "--gpu-expert-range") == 0;
      auto placement =
          vulformer::application::parse_gpu_placement(argv[++i], expert);
      if (!placement) {
        std::cerr << "Error: invalid GPU placement range\n";
        return 1;
      }
      placement->range.sequence = ++placement_sequence;
      gpu_placements.push_back(*placement);
    } else if (strcmp(argv[i], "--gpu-device") == 0 && i + 1 < argc) {
      gpu_devices.emplace_back(argv[++i]);
    } else if (strcmp(argv[i], "--gpu-memory-mib") == 0 && i + 1 < argc) {
      std::size_t mib = 0;
      if (!parse_positive_size(argv[++i], mib) ||
          mib > std::numeric_limits<std::uint64_t>::max() / (1024 * 1024)) {
        std::cerr << "Error: invalid GPU memory limit\n";
        return 1;
      }
      gpu_memory_limit_bytes = static_cast<std::uint64_t>(mib) * 1024 * 1024;
    } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
      const auto devices = vulformer::application::parse_device_list(argv[++i]);
      if (!devices) {
        std::cerr << "Error: --device expects cpu or comma-separated GPU "
                     "selectors (dvulkan:N, ivulkan:N, ovulkan:N)\n";
        return 1;
      }
      device_id = devices->front();
      for (const auto device : std::span(*devices).subspan(1))
        gpu_devices.emplace_back(device);
    } else if (strcmp(argv[i], "--experimental-resident-ffn-backend") == 0 &&
               i + 1 < argc)
      resident_ffn_backend = argv[++i];
    else {
      usage();
      return 1;
    }
  }

  if (logit_tolerance && !verify_path) {
    std::cerr << "Error: --logit-tolerance requires --verify-logits\n";
    return 1;
  }
  if (verify_path && (requests_jsonl_path || chat || prompt_was_set ||
                      steps_was_set || total_token_budget || !logits_output.empty() ||
                      diagnostic_timing || perplexity || !mtp_assistant_path.empty() ||
                      !mtp_device.empty() || (mtp_draft_tokens &&
                          mtp_draft_tokens != VULFORMER_MTP_DRAFT_TOKENS_AUTO))) {
    std::cerr << "Error: --verify-logits supplies its own prompt and steps and "
                 "requires ordinary generation without other logit outputs\n";
    return 1;
  }
  if (verify_path) {
    mtp_draft_tokens = 0;
    if (kv_storage_mode == VULFORMER_KV_STORAGE_AUTO)
      kv_storage_mode = VULFORMER_KV_STORAGE_F32;
  }
  if (steps_was_set && steps <= 0) {
    std::cerr << "Error: maximum new token count must be positive\n";
    return 1;
  }
  if ((device_id && device_id->starts_with("vulkan:")) ||
      std::any_of(gpu_devices.begin(), gpu_devices.end(),
                  [](const auto &id) { return id.starts_with("vulkan:"); }) ||
      std::any_of(gpu_placements.begin(), gpu_placements.end(),
                  [](const auto &placement) {
                    return placement.device_id.starts_with("vulkan:");
                  })) {
    std::cerr << "Error: choose an explicit Vulkan device class: "
                 "dvulkan:N, ivulkan:N, or ovulkan:N\n";
    return 1;
  }
  if (steps_was_set && total_token_budget) {
    std::cerr << "Error: -n and --max-tokens are mutually exclusive\n";
    return 1;
  }
  if (mtp_draft_tokens && !mtp_device.empty() && mtp_assistant_path.empty()) {
    std::cerr << "Error: --mtp-device requires --mtp-assistant\n";
    return 1;
  }
  if (diagnostic_warmup_repetitions &&
      (!diagnostic_timing || !requests_jsonl_path)) {
    std::cerr << "Error: diagnostic warm-up requires --diagnostic-timing and "
                 "--requests-jsonl\n";
    return 1;
  }
  if (diagnostic_web_vram_ceiling &&
      (!diagnostic_timing || !requests_jsonl_path ||
       execution_backend != "vulkan")) {
    std::cerr << "Error: Web VRAM ceiling probe requires Vulkan diagnostic "
                 "JSONL timing\n";
    return 1;
  }
  if (diagnostic_device_interval_capacity &&
      (!diagnostic_timing || !requests_jsonl_path)) {
    std::cerr << "Error: diagnostic device interval capacity requires "
                 "--diagnostic-timing and --requests-jsonl\n";
    return 1;
  }
  if (!diagnostic_device_intervals_output.empty() &&
      (!diagnostic_timing || !requests_jsonl_path)) {
    std::cerr << "Error: diagnostic device interval output requires "
                 "--diagnostic-timing and --requests-jsonl\n";
    return 1;
  }
  if ((diagnostic_cohort_start_alignment || diagnostic_stage_rendezvous) &&
      (!diagnostic_timing || !requests_jsonl_path)) {
    std::cerr << "Error: diagnostic progression control requires "
                 "--diagnostic-timing and --requests-jsonl\n";
    return 1;
  }
  if (diagnostic_cohort_start_alignment && diagnostic_stage_rendezvous) {
    std::cerr << "Error: diagnostic progression controls are mutually "
                 "exclusive\n";
    return 1;
  }
  // The runtime reads this process diagnostic before it constructs its first
  // selected Vulkan device. The public computation mode remains Correctness.
  if (forced_correctness &&
      ::setenv("VULFORMER_FORCED_CORRECTNESS", "1", 1) != 0) {
    std::cerr << "Error: failed to enable forced-correctness\n";
    return 1;
  }
  vulformer::raise_application_file_descriptor_soft_limit();
  DiagnosticTimingReporter diagnostic_timing_reporter(diagnostic_timing &&
                                                      !requests_jsonl_path);

  vulformer::InferenceCliOptions route_options;
  route_options.checks = std::move(checks);
  route_options.model_path = model_path;
  if (mtp_draft_tokens) {
    route_options.mtp_assistant_path = mtp_assistant_path;
    route_options.mtp_device = mtp_device;
  }
  route_options.mtp_draft_tokens = mtp_draft_tokens;
  route_options.tokenizer_path = tokenizer_path;
  route_options.prompt = prompt;
  route_options.max_tokens = steps;
  route_options.total_token_budget = total_token_budget;
  route_options.temperature = temperature;
  route_options.temperature_was_set = temperature_was_set;
  route_options.top_p = top_p;
  route_options.top_k = top_k;
  route_options.seed = seed;
  route_options.dump = dump;
  route_options.perplexity = perplexity;
  route_options.trace_step = trace_step;
  route_options.trace_anomaly = trace_anomaly;
  route_options.trace_config = trace_config;
  route_options.diagnostic_timing = diagnostic_timing;
  route_options.diagnostic_memory = diagnostic_memory;
  route_options.diagnostic_web_vram_ceiling = diagnostic_web_vram_ceiling;
  route_options.logits_output = logits_output;
  route_options.prefill_logits_only = prefill_logits_only;
  route_options.diagnostic_warmup_repetitions = diagnostic_warmup_repetitions;
  route_options.diagnostic_device_interval_capacity =
      diagnostic_device_interval_capacity;
  route_options.diagnostic_device_intervals_output =
      diagnostic_device_intervals_output;
  route_options.diagnostic_cohort_start_alignment =
      diagnostic_cohort_start_alignment;
  route_options.diagnostic_stage_rendezvous = diagnostic_stage_rendezvous;
  route_options.chat = chat;
  route_options.thinking = thinking;
  route_options.no_bos = no_bos;
  route_options.execution_backend = execution_backend;
  route_options.activation_storage = activation_storage;
  route_options.computation_mode = computation_mode;
  route_options.cpu_gemm_input = cpu_gemm_input;
  experiment_options.apply_cpu_instruction_ceiling();
  route_options.kv_storage_mode = kv_storage_mode;
  route_options.kv_placement = kv_placement;
  route_options.kv_gpu_pool_tokens = kv_gpu_pool_tokens;
  route_options.kv_cpu_threshold_tokens = kv_cpu_threshold_tokens;
  route_options.max_ram_mib = max_ram_mib;
  route_options.host_arena_bytes = host_arena_mib * 1024 * 1024;
  route_options.kv_defrag_scratch_bytes = experiment_options.kv_defrag_scratch_bytes();
  route_options.relocation_plan = experiment_options.relocation_plan();
  route_options.relocation_amplification = experiment_options.relocation_amplification();
  route_options.mtp_attention_rows = experiment_options.mtp_attention_rows();
  vulformer::set_execution_diagnostic_kv_trace_enabled(
      experiment_options.kv_trace());
  vulformer::set_execution_diagnostic_command_trace_enabled(trace_commands);
  route_options.experimental_features = experimental_features;
  if (experiment_options.gpu_admission_extra_specified())
    throw std::invalid_argument("kv.gpu-admission-extra-tokens is a vulformer-server experiment");
  if (experiment_options.queue_gpu_admission())
    throw std::invalid_argument("use --gpu-admission queue with vulformer-server");
  if (experiment_options.separate_cpu_kv_cohorts())
    route_options.experimental_features |= VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS;
  if (experiment_options.spread_decode_only_cohorts())
    route_options.experimental_features |=
        VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS;
  if (experiment_options.defer_new_starts_with_cpu_kv())
    route_options.experimental_features |=
        VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV;
  if (experiment_options.full_drain_repair())
    route_options.experimental_features |= VULFORMER_EXPERIMENTAL_KV_REPAIR_FULL_DRAIN;
  if (!experiment_options.kv_relocation())
    route_options.experimental_features |= VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION;
  if (!experiment_options.anv_copy_workaround())
    route_options.experimental_features |= VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND;
  if (experiment_options.serial_tiled_prefill_input_conversion())
    route_options.experimental_features |= VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION;
  if (experiment_options.serial_prefill_input_conversion())
    route_options.experimental_features |= VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION;
  if (!experiment_options.wavefront_ahead_inputs())
    route_options.experimental_features |=
        VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT;
  if (experiment_options.extra_prefill_cohort_budget())
    route_options.experimental_features |=
        VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET;

  route_options.split_kv_experiment = experiment_options.split_kv();
  route_options.maximum_prefill_requests = experiment_options.max_prefill_requests();
  route_options.execution_slot_idle_seconds = experiment_options.execution_slot_idle_seconds();
  route_options.gpu_placement_forecast_requests =
      experiment_options.gpu_placement_forecast_requests();
  route_options.kv_command_capacity_granularity_pages =
      experiment_options.kv_command_capacity_granularity_pages();
  route_options.kv_fixed_cpu_layer_prefix =
      experiment_options.kv_fixed_cpu_layer_prefix();
  route_options.kv_fixed_cpu_layer_begin =
      experiment_options.kv_fixed_cpu_layer_begin();
  route_options.kv_fixed_cpu_layer_end =
      experiment_options.kv_fixed_cpu_layer_end();
  route_options.gemm_command_cache_entries = experiment_options.gemm_command_cache_entries();
  route_options.attention_command_cache_entries = experiment_options.attention_command_cache_entries();
  route_options.prefill_experiment = experiment_options.prefill();
  route_options.gpip_experiment = experiment_options.gpip();
  route_options.gpip_prefill_overlap =
      experiment_options.gpip_prefill_overlap();
  route_options.pipeline_experiment_explicit =
      experiment_options.pipeline_was_specified();
  route_options.device_id = std::move(device_id);
  route_options.cpu_placements = std::move(cpu_placements);
  route_options.gpu_placements = std::move(gpu_placements);
  route_options.gpu_devices = std::move(gpu_devices);
  route_options.auto_balance_selected_gpus =
      (!route_options.gpu_devices.empty() ||
       !route_options.gpu_placements.empty()) &&
      std::none_of(route_options.cpu_placements.begin(),
                   route_options.cpu_placements.end(),
                   [](const auto &range) {
                     return range.kind == VULFORMER_PLACEMENT_LAYER_RANGE;
                   }) &&
      std::none_of(route_options.gpu_placements.begin(),
                   route_options.gpu_placements.end(), [](const auto &range) {
                     return range.range.kind !=
                            VULFORMER_PLACEMENT_EXPERT_RANGE;
                   });
  route_options.gpu_memory_limit_bytes = gpu_memory_limit_bytes;
  route_options.resident_ffn_backend = resident_ffn_backend;
  route_options.execution_path = execution_path;
  try {
    const auto threads =
        vulformer::resolve_inference_cli_threads(requested_threads);
    route_options.requested_thread_count = requested_threads;
    route_options.effective_thread_count = threads.effective_thread_count;
    route_options.physical_execution_rows = physical_execution_rows;
    route_options.prefill_min_rows = prefill_min_rows;
    route_options.prefill_max_rows = prefill_max_rows;
    route_options.workspace_budget_bytes = workspace_budget_bytes;
    route_options.vulkan_layer_preparation_lane_count =
        vulkan_layer_preparation_lane_count;
    route_options.vulkan_finalization_lane_count =
        vulkan_finalization_lane_count;
    if (experiment_options.gemm_tuning_budget_was_specified()) {
      if (vulkan_gemm_tuning_budget_ms)
        throw std::invalid_argument(
            "specify tuning.gemm-budget-ms or --gemm-tuning-budget-ms only once");
      route_options.vulkan_gemm_tuning_budget_ms =
          experiment_options.gemm_tuning_budget_ms();
    } else {
      route_options.vulkan_gemm_tuning_budget_ms = vulkan_gemm_tuning_budget_ms;
    }
    route_options.verbose = verbose;
    route_options.vulkan_gemm_tuning_save_path = vulkan_gemm_tuning_save_path;
    route_options.vulkan_gemm_tuning_load_path = vulkan_gemm_tuning_load_path;
  } catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
  if (!chat && !thinking) {
    std::cerr << "Error: --no-thinking requires --chat\n";
    return 1;
  }
  if (verify_path) {
    try {
      return vulformer::verify_teacher_fixture(route_options, *verify_path,
                                                logit_tolerance.value_or(0.001F));
    } catch (const std::exception &error) {
      std::cerr << "Error: " << error.what() << '\n';
      return 1;
    }
  }
  if (requests_jsonl_path) {
    if (chat) {
      std::cerr << "Error: --chat cannot be combined with --requests-jsonl\n";
      return 1;
    }
    if (prompt_was_set) {
      std::cerr << "Error: --requests-jsonl cannot be combined with -i\n";
      return 1;
    }
    std::vector<vulformer::InferenceCliJsonlRequest> requests;
    try {
      requests = vulformer::parse_inference_cli_jsonl(
          *requests_jsonl_path, static_cast<std::size_t>(steps));
      for (auto &request : requests)
        if (request.max_tokens == 0)
          request.total_token_budget = total_token_budget;
    } catch (const std::exception &error) {
      if (trace_config) {
        std::cerr
            << "requested_threads="
            << (requested_threads ? std::to_string(*requested_threads)
                                  : "hardware_concurrency")
            << " effective_threads=" << route_options.effective_thread_count
            << "\n"
            << "execution_route=rejected reason=\"JSONL preflight failed\"\n";
      }
      std::cerr << "Error: " << error.what() << "\n";
      return 1;
    }
    auto result = vulformer::run_production_inference_cli_jsonl(
        route_options, std::move(requests));
    diagnostic_timing_reporter.report_jsonl(result);
    if (!diagnostic_device_intervals_output.empty() &&
        result.diagnostic_available) {
      try {
        write_diagnostic_device_intervals(diagnostic_device_intervals_output,
                                          result.diagnostic_device_intervals);
      } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
      }
    }
    report_memory(result.memory, result.error);
    if (trace_config) {
      std::cerr << "requested_threads="
                << (requested_threads ? std::to_string(*requested_threads)
                                      : "hardware_concurrency")
                << " effective_threads=" << route_options.effective_thread_count
                << "\n"
                << "execution_route="
                << vulformer::inference_cli_route_name(result.decision.route)
                << " reason=\"" << result.decision.reason << "\"\n";
      if (result.service_constructed &&
          result.decision.route ==
              vulformer::InferenceCliSelectedRoute::Production) {
        std::cerr << "jsonl_public_api_evidence=model_id:" << result.model_id
                  << ",format:" << result.format
                  << ",execution_backend:" << result.execution_backend
                  << ",effective_device:" << result.effective_device_id
                  << ",submitted:" << result.submitted_requests
                  << ",started_before_wait:" << result.started_requests
                  << ",waited:" << result.waited_requests
                  << ",configured_workers:" << result.effective_worker_count
                  << ",physical_execution_rows:"
                  << result.effective_physical_batch_token_limit
                  << ",gpip_banks:"
                  << ((result.effective_experimental_features &
                       VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS) ? 2 : 1)
                  << ",prefill_route:"
                  << result.effective_prefill_experiment.selection
                  << ",prefill_reader:"
                  << result.effective_prefill_experiment.compiled_reader
                  << ",execution_workspace_bytes:"
                  << result.effective_execution_workspace_bytes
                  << ",activation_storage:"
                  << result.effective_activation_storage
                  << ",computation_mode:" << result.effective_computation_mode
                  << "\n";
      }
    }
    for (const auto &record : result.records) {
      nlohmann::json object{
          {"id", record.id},
          {"status",
           vulformer::inference_cli_jsonl_status_name(record.status)}};
      if (record.status ==
          vulformer::InferenceCliJsonlTerminalStatus::Completed) {
        object["generated_tokens"] = record.generated_tokens;
        object["text"] = record.text;
        object["stop_reason"] = record.finish_reason == VULFORMER_FINISH_STOP
                                    ? "end_of_sequence"
                                    : "maximum_tokens";
      } else if (!record.diagnostic.empty()) {
        object["diagnostic"] = record.diagnostic;
      }
      std::cout << object.dump() << '\n';
    }
    if (!result.error.empty())
      std::cerr << "Error: " << result.error << "\n";
    return result.exit_code;
  }
  const auto route = vulformer::select_inference_cli_route(route_options);
  if (trace_config) {
    std::cerr << "requested_threads="
              << (requested_threads ? std::to_string(*requested_threads)
                                    : "hardware_concurrency")
              << " effective_threads=" << route_options.effective_thread_count
              << "\n";
    std::cerr << "execution_route="
              << vulformer::inference_cli_route_name(route.route)
              << " reason=\"" << route.reason << "\"\n";
  }
  if (route.route == vulformer::InferenceCliSelectedRoute::Rejected) {
    std::cerr << "Error: " << route.reason << std::endl;
    return 1;
  }
  if (route.route == vulformer::InferenceCliSelectedRoute::Production) {
    auto result = vulformer::run_production_inference_cli(
        route_options, [](std::string_view delta) {
          std::cout.write(delta.data(),
                          static_cast<std::streamsize>(delta.size()));
          std::cout.flush();
        });
    report_memory(result.memory, result.error);
    if (result.exit_code != 0) {
      if (trace_config) {
        std::cerr << "execution_route="
                  << vulformer::inference_cli_route_name(result.decision.route)
                  << " reason=\"" << result.decision.reason << "\"\n";
      }
      std::cerr << "Error: " << result.error << std::endl;
      return result.exit_code;
    }
    std::cout << std::endl;
    if (trace_config) {
      std::cerr << "production_public_api_evidence=model_id:" << result.model_id
                << ",format:" << result.format
                << ",execution_backend:" << result.execution_backend
                << ",effective_device:" << result.effective_device_id
                << ",configured_workers:" << result.effective_worker_count
                << ",physical_execution_rows:"
                << result.effective_physical_batch_token_limit
                << ",gpip_banks:"
                << ((result.effective_experimental_features &
                     VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS) ? 2 : 1)
                << ",prefill_route:"
                << result.effective_prefill_experiment.selection
                << ",prefill_reader:"
                << result.effective_prefill_experiment.compiled_reader
                << ",execution_workspace_bytes:"
                << result.effective_execution_workspace_bytes
                << ",activation_storage:" << result.effective_activation_storage
                << ",computation_mode:" << result.effective_computation_mode
                << ",chat_input:" << (chat ? 1 : 0)
                << ",text_events:" << result.text_event_count
                << ",terminal_events:" << result.terminal_event_count << "\n";
    }
    return 0;
  }

  return 1;
}
