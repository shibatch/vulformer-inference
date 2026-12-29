#pragma once

#include <vulformer/vulformer_service.h>
#include "core/cpu_isa_capabilities.hpp"
#include "execution/facade/execution_slot_idle_period.hpp"
#include "kv/kv_defrag_scratch_size.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vulformer::application {

// The compute batch has an independent row limit. A small CPU worker count
// must not silently reduce GPU prefill or decode batch width.
inline constexpr std::uint64_t kDefaultPhysicalRows = 512;
inline constexpr std::uint64_t kDefaultPrefillMinimumRows = 8;
inline constexpr std::uint32_t kDefaultResponseRetentionSeconds = 3600;
inline constexpr std::uint32_t kDefaultCommandCacheEntries = 16384;
inline constexpr std::uint64_t default_physical_rows() noexcept {
  return kDefaultPhysicalRows;
}

struct PhysicalRowOptions {
  std::uint64_t physical;
  std::uint64_t prefill_minimum;
  std::uint64_t prefill_maximum;
};

inline PhysicalRowOptions resolve_physical_rows(std::uint64_t physical,
                                                std::uint64_t minimum,
                                                std::uint64_t maximum) {
  if (!physical)
    physical = std::max(default_physical_rows(), maximum);
  if (!maximum)
    maximum = physical;
  if (maximum > physical)
    throw std::invalid_argument("--prefill-max-rows exceeds --physical-rows");
  if (minimum > maximum)
    throw std::invalid_argument("--prefill-min-rows exceeds --prefill-max-rows");
  return {physical, minimum ? minimum : std::min(kDefaultPrefillMinimumRows, maximum),
          maximum};
}

// CLI spelling for typed experiment settings. Execution policies reach
// production owners through vulformer_service_params; kv.trace configures
// the existing process diagnostic sink before model loading. cpu.avx512 is an
// executable-start instruction ceiling, not a service-specific numerical mode.
class ExperimentOptions {
public:
  void enable_kv_trace() noexcept { kv_trace_ = true; }

  void set_gpu_admission(std::string_view value) {
    if (value != "reject" && value != "queue")
      throw std::invalid_argument("--gpu-admission must be reject or queue");
    if (gpu_admission_specified_)
      throw std::invalid_argument("duplicate --gpu-admission setting");
    gpu_admission_specified_ = true;
    queue_gpu_admission_ = value == "queue";
  }

  void apply(std::string_view assignment) {
    const auto equals = assignment.find('=');
    if (equals == std::string_view::npos || equals == 0 ||
        equals + 1 == assignment.size())
      throw std::invalid_argument("--experiment needs name=value");
    const auto name = assignment.substr(0, equals);
    const auto value = assignment.substr(equals + 1);
    std::uint64_t field = 0;
    std::uint32_t parsed = 0;
    if (name == "cpu.avx512") {
      field = cpu_avx512_field;
      if (value == "on")
        cpu_avx512_ = true;
      else if (value == "off")
        cpu_avx512_ = false;
      else
        throw std::invalid_argument("cpu.avx512 must be off or on");
    } else if (name == "skv.split") {
      field = 1;
      if (value == "auto")
        parsed = 0;
      else if (value == "off")
        parsed = 1;
      else {
        parsed = decimal(value);
        if (parsed != 2 && parsed != 4 && parsed != 8 && parsed != 16 &&
            parsed != 32)
          throw std::invalid_argument(
              "skv.split must be auto, off, 2, 4, 8, 16, or 32");
      }
      split_kv_.selection = parsed;
    } else if (name == "skv.min-visible-tokens") {
      field = 2;
      split_kv_.minimum_visible_tokens = bounded(value, 128, 8192, name);
    } else if (name == "skv.tokens-per-partition") {
      field = 4;
      split_kv_.tokens_per_partition = bounded(value, 64, 4096, name);
    } else if (name == "skv.max-partitions") {
      field = 8;
      split_kv_.maximum_partitions = bounded(value, 2, 32, name);
    } else if (name == "skv.max-base-workgroups") {
      field = 16;
      split_kv_.maximum_base_workgroups = bounded(value, 16, 2048, name);
    } else if (name == "kcr.capacity-pages") {
      field = 2048;
      kv_command_capacity_granularity_pages_ = bounded(
          value, 1, UINT32_MAX, name);
    } else if (name == "kcr.command-cache-entries") {
      // One shared LRU, using the existing append-only ABI inputs. Claim both
      // spelling bits so category aliases cannot configure a competing bound.
      field = 4096u | 8192u;
      gemm_command_cache_entries_ = attention_command_cache_entries_ =
          bounded(value, 1, UINT32_MAX, name);
    } else if (name == "kcr.gemm-cache-entries") {
      field = 4096;
      gemm_command_cache_entries_ = bounded(value, 1, UINT32_MAX, name);
    } else if (name == "kcr.attention-cache-entries") {
      field = 8192;
      attention_command_cache_entries_ = bounded(value, 1, UINT32_MAX, name);
    } else if (name == "kv.demotion-double-buffer") {
      throw std::invalid_argument("kv.demotion-double-buffer was removed; KV "
                                  "movement now uses bulk staging");
    } else if (name == "kv.trace") {
      field = kv_trace_field;
      if (value == "on")
        kv_trace_ = true;
      else if (value == "off")
        kv_trace_ = false;
      else
        throw std::invalid_argument("kv.trace must be off or on");
    } else if (name == "kv.relocation-plan") {
      field = UINT64_C(1) << 40;
      if (value == "legacy") relocation_plan_ = VULFORMER_KV_RELOCATION_LEGACY;
      else if (value == "compressed") relocation_plan_ = VULFORMER_KV_RELOCATION_COMPRESSED;
      else throw std::invalid_argument("kv.relocation-plan must be legacy or compressed");
    } else if (name == "kv.relocation-amplification-milli") {
      field = UINT64_C(1) << 41;
      relocation_amplification_ = bounded(value, 1000, UINT32_MAX, name);
    } else if (name == "kv.defrag-scratch-mib") {
      field = kv_defrag_scratch_field;
      kv_defrag_scratch_mib_ = bounded(value, kDefaultKvDefragScratchMiB,
                                       UINT32_MAX, name);
    } else if (name == "kv.anv-copy-workaround") {
      field = anv_copy_workaround_field;
      if (value != "on" && value != "off")
        throw std::invalid_argument("kv.anv-copy-workaround must be on or off");
      anv_copy_workaround_ = value == "on";
    } else if (name == "kv.maintenance-scope") {
      field = UINT64_C(1) << 32;
      if (value != "auto" && value != "full-drain")
        throw std::invalid_argument("kv.maintenance-scope must be auto or full-drain");
      full_drain_repair_ = value == "full-drain";
    } else if (name == "kv.relocation") {
      field = UINT64_C(1) << 33;
      if (value != "on" && value != "off")
        throw std::invalid_argument("kv.relocation must be on or off");
      kv_relocation_ = value == "on";
    } else if (name == "kv.gpu-admission") {
      // Compatibility spelling for older server launch scripts.
      set_gpu_admission(value);
      return;
    } else if (name == "kv.gpu-admission-extra-tokens") {
      field = UINT64_C(1) << 38;
      gpu_admission_extra_tokens_ = decimal(value);
    } else if (name == "kv.defer-new-starts-with-cpu-kv") {
      field = UINT64_C(1) << 35;
      if (value != "on" && value != "off")
        throw std::invalid_argument(
            "kv.defer-new-starts-with-cpu-kv must be on or off");
      defer_new_starts_with_cpu_kv_ = value == "on";
    } else if (name == "kv.cpu-prefix-cache") {
      field = cpu_prefix_cache_field;
      if (value != "on" && value != "off")
        throw std::invalid_argument("kv.cpu-prefix-cache must be on or off");
      cpu_prefix_cache_ = value == "on";
    } else if (name == "kv.vulkan-prefix-copy") {
      field = vulkan_prefix_copy_field;
      if (value != "on" && value != "off")
        throw std::invalid_argument("kv.vulkan-prefix-copy must be on or off");
      vulkan_prefix_copy_ = value == "on";
    } else if (name == "kv.fixed-cpu-layers") {
      field = 16384;
      kv_fixed_cpu_layer_prefix_ = bounded(value, 0, INT32_MAX, name);
    } else if (name == "kv.fixed-cpu-layer-range") {
      field = 32768;
      const auto colon = value.find(':');
      if (colon == std::string_view::npos)
        throw std::invalid_argument(
            "kv.fixed-cpu-layer-range needs BEGIN:END");
      kv_fixed_cpu_layer_begin_ =
          bounded(value.substr(0, colon), 0, INT32_MAX, name);
      kv_fixed_cpu_layer_end_ =
          bounded(value.substr(colon + 1), 1, INT32_MAX, name);
      if (kv_fixed_cpu_layer_begin_ >= kv_fixed_cpu_layer_end_)
        throw std::invalid_argument(
            "kv.fixed-cpu-layer-range needs BEGIN < END");
    } else if (name == "placement.forecast-requests") {
      field = placement_forecast_field;
      gpu_placement_forecast_requests_ = bounded(value, 0, UINT32_MAX, name);
    } else if (name == "execution.slot-idle-seconds") {
      field = execution_slot_idle_field;
      execution_slot_idle_seconds_ = bounded(value, 1, UINT32_MAX, name);
    } else if (name == "responses.retention-seconds") {
      field = response_retention_field;
      response_retention_seconds_ = bounded(value, 1, UINT32_MAX, name);
    } else if (name == "mtp.attention-rows") {
      field = UINT64_C(1) << 36;
      mtp_attention_rows_ = bounded(value, 1, UINT32_MAX, name);
    } else if (name == "tuning.gemm-budget-ms") {
      field = tuning_budget_field;
      gemm_tuning_budget_ms_ = bounded(value, 0, UINT32_MAX, name);
    } else if (name == "pref.separate-cpu-kv-cohorts") {
      field = UINT64_C(1) << 37;
      if (value != "on" && value != "off")
        throw std::invalid_argument("pref.separate-cpu-kv-cohorts must be on or off");
      separate_cpu_kv_cohorts_ = value == "on";
    } else if (name == "decode.cohorts") {
      field = UINT64_C(1) << 39;
      if (value != "grouped" && value != "devices")
        throw std::invalid_argument("decode.cohorts must be grouped or devices");
      spread_decode_only_cohorts_ = value == "devices";
    } else if (name == "pref.max-concurrency") {
      field = 131072;
      max_prefill_requests_ = bounded(value, 0, UINT32_MAX, name);
    } else if (name == "pref.cohort-floor") {
      field = prefill_cohort_floor_field;
      if (value == "devices-plus-one")
        extra_prefill_cohort_budget_ = true;
      else if (value == "devices")
        extra_prefill_cohort_budget_ = false;
      else
        throw std::invalid_argument(
            "pref.cohort-floor must be devices or devices-plus-one");
    } else if (name == "pref.input-conversion" ||
               name == "pref.tiled-input-conversion") {
      const bool tiled = name == "pref.tiled-input-conversion";
      field = tiled ? tiled_input_conversion_field : prefill_input_conversion_field;
      if (value != "auto" && value != "serial")
        throw std::invalid_argument(std::string(name) + " must be auto or serial");
      auto &serial = tiled ? serial_tiled_prefill_input_conversion_
                           : serial_prefill_input_conversion_;
      serial = value == "serial";
    } else if (name == "pref.wavefront-inputs") {
      field = wavefront_inputs_field;
      if (value == "on")
        wavefront_ahead_inputs_ = true;
      else if (value == "off")
        wavefront_ahead_inputs_ = false;
      else
        throw std::invalid_argument("pref.wavefront-inputs must be off or on");
    } else if (name == "pref.route") {
      field = 32;
      if (value != "unified")
        throw std::invalid_argument(
            "pref.route only accepts unified; off, retained and owned service routes have been retired");
      prefill_.selection = 3;
    } else if (name == "pref.row-batch") {
      field = 64;
      if (value == "off")
        prefill_.row_batch = 0;
      else if (value == "on")
        prefill_.row_batch = 1;
      else
        throw std::invalid_argument("pref.row-batch must be off or on");
    } else if (name == "pref.reader") {
      field = 128;
      if (value == "established")
        prefill_.compiled_reader = 0;
      else if (value == "compiled")
        prefill_.compiled_reader = 1;
      else
        throw std::invalid_argument(
            "pref.reader must be established or compiled");
    } else if (name == "gpip.banks") {
      field = 256;
      parsed = decimal(value);
      if (parsed != 1 && parsed != 2)
        throw std::invalid_argument("gpip.banks must be 1 or 2");
      gpip_.core_banks = parsed;
    } else if (name == "gpip.layer-composition") {
      field = 512;
      if (value == "off")
        gpip_.multi_member_layer_composition = 0;
      else if (value == "on")
        gpip_.multi_member_layer_composition = 1;
      else
        throw std::invalid_argument("gpip.layer-composition must be off or on");
    } else if (name == "gpip.prefill-overlap") {
      field = 1024;
      if (value == "off")
        gpip_prefill_overlap_ = false;
      else if (value == "on")
        gpip_prefill_overlap_ = true;
      else
        throw std::invalid_argument("gpip.prefill-overlap must be off or on");
    } else {
      throw std::invalid_argument("unknown experiment setting: " +
                                  std::string(name));
    }
    if ((seen_ & field) ||
        ((field == 16384 || field == 32768) &&
         (seen_ & (16384u | 32768u))))
      throw std::invalid_argument("duplicate experiment setting: " +
                                  std::string(name));
    seen_ |= field;
  }

  const vulformer_split_kv_experiment &split_kv() const noexcept {
    return split_kv_;
  }
  std::uint32_t max_prefill_requests() const noexcept {
    return max_prefill_requests_;
  }
  bool extra_prefill_cohort_budget() const noexcept { return extra_prefill_cohort_budget_; }
  bool serial_prefill_input_conversion() const noexcept {
    return serial_prefill_input_conversion_;
  }
  bool serial_tiled_prefill_input_conversion() const noexcept {
    return serial_tiled_prefill_input_conversion_;
  }
  bool wavefront_ahead_inputs() const noexcept { return wavefront_ahead_inputs_; }
  const vulformer_prefill_experiment &prefill() const noexcept {
    return prefill_;
  }
  const vulformer_gpip_experiment &gpip() const noexcept { return gpip_; }
  bool gpip_prefill_overlap() const noexcept { return gpip_prefill_overlap_; }

  std::uint32_t execution_slot_idle_seconds() const noexcept {
    return execution_slot_idle_seconds_;
  }
  std::uint32_t mtp_attention_rows() const noexcept { return mtp_attention_rows_; }
  bool kv_trace() const noexcept { return kv_trace_; }
  bool full_drain_repair() const noexcept { return full_drain_repair_; }
  bool queue_gpu_admission() const noexcept { return queue_gpu_admission_; }
  bool gpu_admission_extra_specified() const noexcept {
    return gpu_admission_extra_tokens_ != UINT64_MAX;
  }
  std::uint64_t gpu_admission_extra_tokens(std::uint64_t headroom) const noexcept {
    return gpu_admission_extra_specified() ? gpu_admission_extra_tokens_ : headroom;
  }
  bool separate_cpu_kv_cohorts() const noexcept { return separate_cpu_kv_cohorts_; }
  bool spread_decode_only_cohorts() const noexcept {
    return spread_decode_only_cohorts_;
  }
  bool defer_new_starts_with_cpu_kv() const noexcept {
    return defer_new_starts_with_cpu_kv_;
  }
  bool kv_relocation() const noexcept { return kv_relocation_; }
  bool anv_copy_workaround() const noexcept { return anv_copy_workaround_; }
  std::uint32_t relocation_plan() const noexcept { return relocation_plan_; }
  std::uint32_t relocation_amplification() const noexcept { return relocation_amplification_; }
  std::uint32_t kv_defrag_scratch_mib() const noexcept {
    return kv_defrag_scratch_mib_;
  }
  std::uint64_t kv_defrag_scratch_bytes() const noexcept {
    return kv_defrag_scratch_mib_ * kKvDefragScratchBytesPerMiB;
  }
  bool cpu_prefix_cache() const noexcept { return cpu_prefix_cache_; }
  bool vulkan_prefix_copy() const noexcept { return vulkan_prefix_copy_; }
  bool cpu_avx512() const noexcept { return cpu_avx512_; }
  void apply_cpu_instruction_ceiling() const noexcept {
    if (!cpu_avx512_)
      CpuIsaCapabilities::disable_avx512();
  }
  std::uint32_t response_retention_seconds() const noexcept { return response_retention_seconds_; }
  std::uint32_t gemm_tuning_budget_ms() const noexcept { return gemm_tuning_budget_ms_; }
  bool gemm_tuning_budget_was_specified() const noexcept {
    return (seen_ & tuning_budget_field) != 0;
  }
  std::uint32_t gpu_placement_forecast_requests() const noexcept {
    return gpu_placement_forecast_requests_;
  }
  std::uint32_t kv_command_capacity_granularity_pages() const noexcept {
    return kv_command_capacity_granularity_pages_;
  }
  std::uint32_t gemm_command_cache_entries() const noexcept {
    return gemm_command_cache_entries_ || attention_command_cache_entries_
               ? gemm_command_cache_entries_ : kDefaultCommandCacheEntries;
  }
  std::uint32_t attention_command_cache_entries() const noexcept {
    return gemm_command_cache_entries_ || attention_command_cache_entries_
               ? attention_command_cache_entries_ : kDefaultCommandCacheEntries;
  }
  std::uint32_t command_cache_entries() const noexcept {
    return std::max(gemm_command_cache_entries(), attention_command_cache_entries());
  }
  bool pipeline_was_specified() const noexcept {
    return (seen_ & (32u | 64u | 128u | 256u | 512u | 1024u)) != 0;
  }
  std::uint32_t kv_fixed_cpu_layer_prefix() const noexcept {
    return kv_fixed_cpu_layer_prefix_;
  }
  std::uint32_t kv_fixed_cpu_layer_begin() const noexcept {
    return kv_fixed_cpu_layer_begin_;
  }
  std::uint32_t kv_fixed_cpu_layer_end() const noexcept {
    return kv_fixed_cpu_layer_end_;
  }

private:
  static constexpr std::uint32_t kv_defrag_scratch_field = 1u << 31;
  static constexpr std::uint32_t anv_copy_workaround_field = 1u << 30;
  static constexpr std::uint32_t tiled_input_conversion_field = 1u << 29;
  static constexpr std::uint32_t prefill_input_conversion_field = 1u << 28;
  static constexpr std::uint32_t vulkan_prefix_copy_field = 1u << 27;
  static constexpr std::uint32_t cpu_prefix_cache_field = 1u << 26;
  static constexpr std::uint32_t cpu_avx512_field = 1u << 25;
  static constexpr std::uint32_t kv_trace_field = 1u << 18;
  static constexpr std::uint32_t prefill_cohort_floor_field = 1u << 19;
  static constexpr std::uint32_t wavefront_inputs_field = 1u << 20;
  static constexpr std::uint32_t placement_forecast_field = 1u << 21;
  static constexpr std::uint32_t tuning_budget_field = 1u << 22;
  static constexpr std::uint32_t response_retention_field = 1u << 23;
  static constexpr std::uint32_t execution_slot_idle_field = 1u << 24;

  static std::uint32_t decimal(std::string_view value) {
    std::uint32_t parsed = 0;
    const auto result =
        std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size())
      throw std::invalid_argument("experiment value must be a decimal integer");
    return parsed;
  }

  static std::uint32_t bounded(std::string_view value, std::uint32_t low,
                               std::uint32_t high, std::string_view name) {
    const auto parsed = decimal(value);
    if (parsed < low || parsed > high)
      throw std::invalid_argument("experiment value is out of range: " +
                                  std::string(name));
    return parsed;
  }

  vulformer_split_kv_experiment split_kv_{};
  vulformer_prefill_experiment prefill_{};
  vulformer_gpip_experiment gpip_{};
  bool gpip_prefill_overlap_ = false;
  bool kv_trace_ = false;
  bool full_drain_repair_ = false;
  bool gpu_admission_specified_ = false;
  bool queue_gpu_admission_ = false;
  std::uint64_t gpu_admission_extra_tokens_ = UINT64_MAX;
  bool defer_new_starts_with_cpu_kv_ = false;
  bool separate_cpu_kv_cohorts_ = true;
  bool spread_decode_only_cohorts_ = false;
  bool kv_relocation_ = true;
  bool anv_copy_workaround_ = true;
  std::uint32_t kv_defrag_scratch_mib_ = kDefaultKvDefragScratchMiB;
  bool cpu_prefix_cache_ = false;
  bool vulkan_prefix_copy_ = false;
  bool cpu_avx512_ = true;
  bool extra_prefill_cohort_budget_ = false;
  bool wavefront_ahead_inputs_ = true;
  bool serial_prefill_input_conversion_ = false;
  bool serial_tiled_prefill_input_conversion_ = false;
  std::uint32_t kv_command_capacity_granularity_pages_ = 0;
  std::uint32_t gemm_command_cache_entries_ = 0;
  std::uint32_t attention_command_cache_entries_ = 0;
  std::uint32_t kv_fixed_cpu_layer_prefix_ = 0;
  std::uint32_t kv_fixed_cpu_layer_begin_ = 0;
  std::uint32_t kv_fixed_cpu_layer_end_ = 0;
  std::uint32_t max_prefill_requests_ = 0;
  std::uint32_t gemm_tuning_budget_ms_ = 0;
  std::uint32_t response_retention_seconds_ = kDefaultResponseRetentionSeconds;
  std::uint32_t execution_slot_idle_seconds_ =
      ExecutionSlotIdlePeriod::default_interval.count();
  std::uint32_t gpu_placement_forecast_requests_ =
      VULFORMER_DEFAULT_GPU_PLACEMENT_FORECAST_REQUESTS;
  std::uint32_t mtp_attention_rows_ = 4;
  std::uint64_t seen_ = 0;
  std::uint32_t relocation_plan_ = VULFORMER_DEFAULT_KV_RELOCATION_PLAN;
  std::uint32_t relocation_amplification_ = 2000;
};

// Use the charged two-bank route for GPU performance services by default.
// Explicit pipeline settings always win, including gpip.banks=1.
inline bool
default_gpip_eligible(std::size_t selected_gpu_count,
                      bool pipeline_was_specified,
                      const vulformer_service_params &params) noexcept {
  return selected_gpu_count != 0 && !pipeline_was_specified &&
         params.computation_mode == VULFORMER_COMPUTATION_MODE_PERFORMANCE &&
         (params.experimental_features &
          ~vulformer_experimental_features(
              (VULFORMER_EXPERIMENTAL_KV_DEMOTION_SINGLE_BUFFER |
               VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET |
               VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV |
               VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION |
               VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS |
               VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS |
               VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT |
               VULFORMER_EXPERIMENTAL_DYNAMIC_EXECUTION_SLOTS |
               VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION |
               VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION |
               VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND))) == 0;
}

inline void apply_default_gpip(vulformer_service_params &params) noexcept {
  params.experimental_features |=
      VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS |
      VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION |
      VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP;
  params.prefill_experiment.selection = 3;
  params.prefill_experiment.compiled_reader = 1;
}

} // namespace vulformer::application
