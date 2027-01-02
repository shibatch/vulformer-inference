#include "execution/architectures/paged_transformer/common/dense_transformer_physical_lowering.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_prepared_unit_internal.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "prepared_decode_cohort.hpp"
#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/local_prepared_vulkan_weight_group.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#endif

#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/cpu_provider/cpu_expert_routes.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/cpu_provider/cpu_float32_paged_cached_attention.hpp"
#include "execution/cpu_provider/cpu_gated_delta.hpp"
#include "execution/cpu_provider/cpu_packed_physical_gemm.hpp"
#include "execution/cpu_provider/cpu_paged_cached_attention_runnables.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/cpu_provider/cpu_prepared_gemm_runnables.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "execution/cpu_provider/cpu_rotary.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace vulformer {
namespace {

float rope_frequency(const TransformerExecutionConfig &config, std::size_t pair,
                     std::size_t layer, std::size_t sequence_length) noexcept {
  if (config.uses_resolved_rope_frequencies(layer))
    return config.resolved_rope_frequencies_for_sequence(sequence_length)[pair];
  return std::pow(
             config.layer_theta(layer),
             -static_cast<float>(pair * 2) /
                 static_cast<float>(config.attention_head_dimension(layer))) /
         config.layer_rope_factor(layer);
}

const float *read(const ModelExecutionTensorBinding &binding) noexcept {
  return reinterpret_cast<const float *>(
      static_cast<const TensorStorage &>(*binding.tensor().storage())
          .host_ptr() +
      binding.tensor().offset_bytes());
}

void rms_norm(const ModelExecutionTensorBinding &input_binding,
              const ModelExecutionTensorBinding &weight,
              const ModelExecutionTensorBinding &result, float epsilon,
              bool one_plus_weight = false) {
  CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
      ModelExecutionTensorBinding::input(input_binding.tensor()), weight,
      result, epsilon,
      one_plus_weight ? RmsNormWeightKind::OnePlusWeight
                      : RmsNormWeightKind::Direct));
}

void qwen4_residual_mix(const PreparedDenseTransformerUnit::Impl &prepared,
                        const ModelExecutionTensorBinding &residual,
                        const Qwen4ResidualMixParameters &parameters,
                        const ModelExecutionTensorBinding &output) {
  auto workspace = *prepared.qwen4_mix;
  if (!parameters.injection)
    workspace.injection.reset();
  PreparedQwen4CpuResidualMix(
      prepared.model->config().parallel_residual_streams,
      prepared.model->config().rms_norm_epsilon,
      ModelExecutionTensorBinding::input(residual.tensor()), parameters,
      std::move(workspace), output).execute();
}

void add(const ModelExecutionTensorBinding &left,
         const ModelExecutionTensorBinding &right,
         const ModelExecutionTensorBinding &result) {
  CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32ResidualAdd(
      ModelExecutionTensorBinding::input(left.tensor()),
      ModelExecutionTensorBinding::input(right.tensor()), result));
}

template <class Weight>
std::size_t execute_physical_projection(
    DenseTransformerPhysicalExecutionContext &context,
    std::span<const DenseTransformerPhysicalMember> members,
    std::span<const ModelExecutionTensorBinding> inputs, const Weight &weight,
    std::span<const ModelExecutionTensorBinding> outputs,
    PhysicalGemmSemantic semantic, std::size_t alignment,
    DenseTransformerPhysicalObservation &observation,
    const ModelExecutionTensorBinding *bias = nullptr,
    bool bias_initial_accumulator = false,
    bool retained_bias_after_dot = false) {
  if (members.empty() || members.size() != inputs.size() ||
      members.size() != outputs.size() || !context.batcher)
    throw std::invalid_argument("invalid dense Transformer physical round");
  const auto k = weight.logical_k();
  const auto n = weight.logical_n();
  const auto width = std::min(
      n, dense_transformer_gemm_target_width(n, context.max_n_jobs, alignment));
  auto policy = context.cpu_gemm_policy;
  policy.float32_bias_initial_accumulator = bias_initial_accumulator;
  policy.retained_bias_after_dot = retained_bias_after_dot;
  auto gemm = prepare_transformer_cpu_gemm(
      weight, bias ? std::optional(*bias) : std::nullopt, {}, policy);
  PhysicalGemmCompatibilityKey key;
  key.model_package_identity = context.execution_model_identity;
  key.execution_unit =
      members.front().serving_operation.unit_identity.unit_index;
  key.semantic = semantic;
  key.k = k;
  key.n = n;
  key.input_dtype =
      physical_gemm_activation_dtype(inputs.front().tensor().desc().dtype);
  key.output_dtype =
      physical_gemm_activation_dtype(outputs.front().tensor().desc().dtype);
  bind_cpu_physical_gemm_weight(weight, key);
  if (bias)
    key.bias = cpu_host_physical_range(*bias);
  key.n_split_alignment = alignment;
  key.target_n_job_width = width;
  key.max_n_jobs = context.max_n_jobs;
  key.cpu_block32_int16_input = gemm.uses_cpu_block32_int16_input();
  key.prepared_semantic_identity =
      key.weight.storage_identity ^
      (static_cast<std::uint64_t>(key.execution_unit + 1) << 32) ^
      (static_cast<std::uint64_t>(semantic) << 56);
  if (bias_initial_accumulator)
    key.prepared_semantic_identity ^= (std::uint64_t{1} << 63);
  if (retained_bias_after_dot)
    key.prepared_semantic_identity ^= (std::uint64_t{1} << 62);
  if (!key.prepared_semantic_identity)
    key.prepared_semantic_identity = 1;
  auto backend = std::make_shared<CpuPhysicalGemmBinding>(
      gemm, key.prepared_semantic_identity);
  std::vector<PhysicalGemmOperation> operations;
  operations.reserve(members.size());
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto &serving = members[i].serving_operation;
    const auto rows = inputs[i].tensor().desc().element_count / k;
    if (!rows || outputs[i].tensor().desc().element_count != rows * n ||
        inputs[i].tensor().desc().dtype !=
            inputs.front().tensor().desc().dtype ||
        outputs[i].tensor().desc().dtype !=
            outputs.front().tensor().desc().dtype ||
        serving.unit_identity.unit_index != key.execution_unit)
      throw std::invalid_argument(
          "incompatible dense Transformer physical member");
    auto route = std::make_shared<ExactPhysicalGemmCompletionRoute>(serving);
    operations.push_back({serving.request, serving.job, serving.unit_identity,
                          serving.operation, serving.request_epoch, key, rows,
                          cpu_host_physical_range(inputs[i]),
                          cpu_host_physical_range(outputs[i]), backend, route});
  }
  auto claim = context.ready.publish_batch_and_claim(
      std::move(operations), {context.max_members, context.max_packed_rows});
  if (claim.members().size() != members.size())
    throw std::runtime_error("dense Transformer physical claim failed");
  context.batcher->prepare(std::move(claim));
  ++observation.physical_claims;
  observation.physical_publications += members.size();
  observation.gemm_n_jobs += (n + width - 1) / width;
  for (const auto &input : inputs)
    observation.physical_gemm_rows += input.tensor().desc().element_count / k;
  if (members.size() > 1)
    ++observation.physical_multi_member_claims;
  auto admission = context.batcher->try_admit();
  if (admission == CpuPhysicalBatcherAdmissionStatus::Backpressured)
    admission = context.batcher->wait_admit();
  if (admission != CpuPhysicalBatcherAdmissionStatus::Admitted)
    throw std::runtime_error("dense Transformer physical execution failed");
  context.batcher->wait_settle();
  ++observation.m17_settled_groups;
  observation.physical_deliveries += members.size();
  return (n + width - 1) / width;
}

// Binds one compatible member round to its frozen common-dense work and kind;
// provider admission and result publication remain outside this value.
struct ValidatedDenseTransformerRound {
  std::span<const DenseTransformerPhysicalMember> members;
  std::vector<const PreparedDenseTransformerUnit::Impl *> prepared;
  PreparedDenseTransformerUnitKind kind;
};

// Validates every member association and returns one model- and kind-coherent
// round without claiming either the CPU batcher or Vulkan provider.
ValidatedDenseTransformerRound validate_dense_transformer_round(
    std::span<const DenseTransformerPhysicalMember> members,
    const DenseTransformerPhysicalExecutionContext &physical_context) {
  if (members.empty())
    throw std::invalid_argument("empty dense Transformer unit round");
  std::vector<const PreparedDenseTransformerUnit::Impl *> prepared;
  prepared.reserve(members.size());
  for (const auto &member : members) {
    if (!member.prepared)
      throw std::invalid_argument("incompatible dense Transformer unit round");
    const auto &work = member.prepared->physical_work();
    const auto &operation = member.serving_operation;
    operation.validate();
    if (work.request_id != operation.unit_identity.request_id ||
        work.index != operation.unit_identity.unit_index || !work.model ||
        work.model->model_instance() != operation.model_instance ||
        operation.yielded_kind !=
            ServingYieldedOperationKind::DenseTransformerUnit ||
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(
            work.model.get())) != physical_context.execution_model_identity)
      throw std::invalid_argument("incompatible dense Transformer unit round");
    if (!prepared.empty() &&
        (work.kind != prepared.front()->kind ||
         work.model.get() != prepared.front()->model.get()))
      throw std::invalid_argument("incompatible dense Transformer unit round");
    prepared.push_back(&work);
  }
  const auto kind = prepared.front()->kind;
  return {members, std::move(prepared), kind};
}

// Forms, claims, and executes one exact coalesced physical GEMM binding for
// every member of the validated common-dense round and records its observation.
template <typename InputSelector, typename OutputSelector>
void execute_dense_transformer_projection(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &physical_context,
    const TransformerWeightParameter &weight, InputSelector input_selector,
    OutputSelector output_selector, PhysicalGemmSemantic semantic,
    std::size_t alignment, DenseTransformerPhysicalObservation &observation,
    const ModelExecutionTensorBinding *bias = nullptr) {
  std::vector<ModelExecutionTensorBinding> inputs;
  std::vector<ModelExecutionTensorBinding> outputs;
  inputs.reserve(round.prepared.size());
  outputs.reserve(round.prepared.size());
  for (const auto *prepared : round.prepared) {
    inputs.emplace_back(
        ModelExecutionTensorBinding::input(input_selector(*prepared).tensor()));
    outputs.emplace_back(ModelExecutionTensorBinding::output(
        output_selector(*prepared).tensor()));
  }
  (void)execute_physical_projection(physical_context, round.members, inputs,
                                    weight, outputs, semantic, alignment,
                                    observation, bias, false,
                                    round.prepared.front()
                                        ->model->config()
                                        .cpu_retained_standard_bias_after_dot);
}

#ifdef VULFORMER_ENABLE_VULKAN
void complete_selected_cyclic_layer(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &context,
    DenseTransformerPhysicalObservation &observation);

// Submits the already validated round to the selected common Vulkan backend
// while leaving layer completion and service-owned KV publication deferred.
void execute_dense_transformer_vulkan_round(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &physical_context,
    std::atomic<std::uint64_t> &next_group_identity,
    DenseTransformerPhysicalObservation &observation,
    std::vector<DenseTransformerUnitResult> &results) {
  if (!physical_context.cpu_runtime)
    throw std::invalid_argument(
        "dense Transformer Vulkan CPU attention runtime is absent");
  // Keep the exact representative range through ordinary retained lowering
  // too. Backend-specific scopes may refine this observation, but a cold span
  // must not lose the attribution merely because no compiled replay exists.
  std::optional<ExecutionDiagnosticPipelineScope> diagnostic_pipeline;
  if (execution_diagnostic_queue_timing_enabled()) {
    const auto &operation = round.members.front().serving_operation;
    auto state = current_execution_diagnostic_pipeline_state();
    state.representative_request = operation.request.value;
    state.representative_request_epoch = operation.request_epoch;
    state.representative_execution_unit = operation.unit_identity.unit_index;
    state.representative_layer = round.kind == PreparedDenseTransformerUnitKind::Layer
                                     ? round.prepared.front()->index - 1 : 0;
    state.representative_first_position = operation.logical_token_begin;
    state.representative_position_count = operation.token_count;
    state.cohort_members = round.members.size();
    diagnostic_pipeline.emplace(state);
  }
  std::vector<std::optional<std::int64_t>> selected_tokens;
  if (round.kind == PreparedDenseTransformerUnitKind::Finalization) {
    std::vector<ServingOperation> operations;
    std::vector<ModelExecutionTensorBinding> outputs;
    std::vector<std::uint8_t> device_selection;
    std::vector<std::uint8_t> sampling_rows_only;
    std::vector<TensorHandle> normalized_outputs;
    std::vector<TensorHandle> draft_outputs;
    std::vector<TensorHandle> draft_inputs;
    std::vector<TensorHandle> draft_feedback;
    std::vector<std::vector<std::uint64_t>> draft_draws;
    std::size_t draft_vocabulary = 0;
    const bool preserve_seed = std::ranges::any_of(round.members, [](const auto &member) {
      return member.preserve_draft_seed;
    });
    if (preserve_seed) {
      normalized_outputs.reserve(round.prepared.size());
      draft_feedback.reserve(round.prepared.size());
    }
    const bool selects_drafts = std::ranges::any_of(round.members, [](const auto &member) {
      return member.draft_verification_output.is_valid();
    });
    if (selects_drafts) {
      draft_outputs.reserve(round.prepared.size());
      draft_inputs.reserve(round.prepared.size());
      draft_draws.reserve(round.prepared.size());
    }
    operations.reserve(round.prepared.size());
    outputs.reserve(round.prepared.size());
    device_selection.reserve(round.prepared.size());
    sampling_rows_only.reserve(round.prepared.size());
    for (std::size_t i = 0; i < round.prepared.size(); ++i) {
      operations.push_back(round.members[i].serving_operation);
      outputs.push_back(ModelExecutionTensorBinding::output(
          round.prepared[i]->result->tensor()));
      device_selection.push_back(round.members[i].gpu_greedy_selection);
      sampling_rows_only.push_back(round.members[i].sampling_row_only);
      if (preserve_seed) {
        const auto &member = round.members[i];
        draft_feedback.push_back(member.draft_feedback_output);
        normalized_outputs.push_back(member.draft_seed_output.is_valid()
            ? member.draft_seed_output : member.preserve_draft_seed
                ? round.prepared[i]->final_norm->tensor() : TensorHandle{});
      }
      if (selects_drafts) {
        const auto &member = round.members[i];
        draft_outputs.push_back(member.draft_verification_output);
        draft_inputs.push_back(member.draft_device_input);
        draft_draws.push_back(member.draft_verification_draws);
        if (member.draft_verification_output.is_valid()) {
          if (draft_vocabulary && draft_vocabulary != member.draft_verification_vocabulary)
            process_fatal_invariant("GPU draft verification cohort vocabulary");
          draft_vocabulary = member.draft_verification_vocabulary;
        }
      }
    }
    if (round.prepared.front()->output_demand ==
        DenseTransformerOutputDemand::NormalizedHiddenStates) {
      physical_context.vulkan_backend->execute_hidden_state_finalization_batch(
          operations, outputs, physical_context.gpu_completion);
    } else
      selected_tokens = physical_context.vulkan_backend
                          ->execute_sampling_finalization_batch(
                              operations, outputs, device_selection,
                              physical_context.gpu_completion,
                              sampling_rows_only,
                              normalized_outputs, draft_outputs, draft_vocabulary,
                              draft_inputs, draft_feedback, draft_draws);
  }
  const auto batched_layer =
      round.kind == PreparedDenseTransformerUnitKind::Layer &&
      round.prepared.size() > 1;
  const bool compact_layer =
      round.kind == PreparedDenseTransformerUnitKind::Layer &&
      physical_context.vulkan_backend->profile()->config().mla_attention;
  const bool selected_compact_layer = compact_layer &&
      !physical_context.vulkan_backend->selected_dense_layer_places().empty();
  bool cyclic_layer_completed = false;
  // A whole-token program includes the vocabulary epilogue. Nonfinal
  // prefill chunks have no output demand and must retain only their layer
  // span; their one-element semantic terminal is not a logits destination.
  const bool whole_program_output =
      !round.members.front().evaluation_units.empty() &&
      std::all_of(round.members.begin(), round.members.end(), [](const auto &member) {
        return !member.preserve_draft_seed && !member.evaluation_units.empty() &&
               member.evaluation_units.back()->physical_work().produces_logits();
      });
  // A lent pre or retained evaluation already used its exact KV grants.
  // Adopt it even when this semantic visit otherwise uses synchronous cyclic
  // execution. That route would prepare the same grants a second time.
  const bool has_submitted_layer_preparation =
      !physical_context.ordinary_layer_resume &&
      round.kind == PreparedDenseTransformerUnitKind::Layer &&
      std::any_of(round.members.begin(), round.members.end(),
                  [&](const auto &member) {
                    return physical_context.vulkan_backend
                        ->has_submitted_layer_preparation(
                            member.serving_operation);
                  });
  bool cyclic_preclaim_refused = physical_context.cyclic_preclaim_refused;
  bool evaluation_submitted = false;
  std::size_t attempted_gpu_span_layers = 0;
  bool compiled_decode_completed = false;
  std::vector<std::optional<std::int64_t>> compiled_decode_tokens;
  std::vector<ServingOperation> compiled_span_endpoints;
  std::vector<TensorHandle> compiled_span_downloads;
  const CpuRunnableBody prepare_ahead_inputs = [&] {
    prepare_dense_transformer_ahead_inputs(round.members, observation);
  };
  const auto route_probe_begin = execution_diagnostic_timing_enabled()
      ? execution_diagnostic_now_nanoseconds() : 0;
  if (!physical_context.ordinary_layer_resume &&
      !has_submitted_layer_preparation &&
      round.kind == PreparedDenseTransformerUnitKind::Layer &&
      !selected_compact_layer &&
      std::none_of(round.prepared.begin(), round.prepared.end(),
                   [](const auto *unit) { return unit->image_prefill; }) &&
      !round.prepared.front()->model->config().gated_delta &&
      !round.members.front().evaluation_units.empty()) {
    const bool mixed_token_roles = std::any_of(
        round.members.begin(), round.members.end(), [&](const auto &member) {
          return member.serving_operation.job_kind !=
                 round.members.front().serving_operation.job_kind;
        });
    const bool ragged_rows =
        std::any_of(round.prepared.begin(), round.prepared.end(),
                    [&](const auto *prepared) {
                      return prepared->rows != round.prepared.front()->rows;
                    });
    // A nonfinal prefill chunk needs an activation endpoint, not a vocabulary
    // epilogue. Form the same local span for a physical cohort as for a
    // singleton; otherwise a heterogeneous model falls back to one host
    // completion per layer even when its compiled span is available.
    const bool single_gpu_prefill =
        !physical_context.local_backends &&
        !physical_context.vulkan_backend->profile()->config().ple_enabled &&
        !physical_context.vulkan_backend->profile()->config().mla_attention &&
        (!physical_context.vulkan_backend->profile()->config().has_routed_experts() ||
         !whole_program_output) &&
        round.members.front().serving_operation.job_kind ==
            ServingJobKind::PrefillChunk;
    {
      const auto final_layer_unit =
          round.members.front().evaluation_units.size() - 2;
      const auto selected_places =
          physical_context.dense_layer_places.empty()
              ? physical_context.vulkan_backend->selected_dense_layer_places()
              : physical_context.dense_layer_places;
      const auto release_unused_layer_admission = [&] {
        // A layer-only destination is still unused here. Its reservation
        // must not occupy the very rows needed by the covering span. The
        // service owns retirement and restores any inherited input views.
        // If span selection declines, only the coordinator may re-grant
        // retained per-layer execution; do not use the returned claim.
        if (!cyclic_preclaim_refused && physical_context.release_layer_admission_for_span &&
            physical_context.release_layer_admission_for_span(
                physical_context.ordinary_admission_context))
          cyclic_preclaim_refused = true;
      };
      const auto submit_gpu_span = [&] {
        // A ready CPU/GPU join can carry an aggregate view for only some
        // members. Validate the complete inventory before inspecting peers;
        // ordinary layer composition remains valid without that shared view.
        if (!std::all_of(round.members.begin(), round.members.end(),
                         [&](const auto &member) {
                           return member.evaluation_units.size() ==
                                  round.members.front().evaluation_units.size();
                         }))
          return;
        const auto first_layer = round.prepared.front()->index - 1;
        const auto layer_count = round.members.front().evaluation_units.size() - 2;
        auto segment_end = first_layer;
        // A single selected GPU plus CPU layers has no peer backend group.
        // The traversal's layer placement bounds the local compiler span.
        while (segment_end < layer_count &&
               (physical_context.local_backends || selected_places.empty() ||
                selected_places[segment_end] == FixedWeightPlace::Gpu) &&
               (!physical_context.local_backends ||
                physical_context.local_backends
                        ->backend_for_unit(segment_end + 1)
                        .get() == physical_context.vulkan_backend) &&
               std::all_of(round.members.begin(), round.members.end(),
                           [&](const auto &member) {
                             return member.evaluation_units[segment_end + 1]
                                        ->physical_work().gpu_attention() != nullptr;
                           }))
          ++segment_end;
        // Retain the maximal current GPU-only span. A CPU provider outside
        // this span cannot invalidate its bindings or require one host join
        // per GPU layer. Its endpoint remains an activation, not logits.
        if (segment_end - first_layer > 1) {
          const auto capacity = checked::try_multiply(
              segment_end - first_layer, round.members.size());
          if (!capacity)
            throw std::overflow_error("physical segment size overflows");
          std::vector<TransformerVulkanLayerBatchMember> layers;
          layers.reserve(capacity.value());
          bool all_gpu = true;
          for (auto layer = first_layer; layer < segment_end && all_gpu;
               ++layer)
            for (const auto &member : round.members) {
              const auto &prepared =
                  member.evaluation_units[layer + 1]->physical_work();
              const auto *gpu = prepared.gpu_attention();
              if (!gpu) {
                all_gpu = false;
                break;
              }
              layers.push_back(
                  {member.evaluation_operations[layer + 1], layer,
                   prepared.positions, nullptr, physical_context.cpu_runtime,
                   CpuExecutionGroupIdentity{next_group_identity.fetch_add(
                       1, std::memory_order_relaxed)},
                   GpuResidentTransformerAttentionPlan(*gpu)});
              layers.back().parallel_input_conversion_scratch =
                  member.parallel_input_conversion_scratch;
            }
          if (all_gpu && layers.size() == capacity.value()) {
            attempted_gpu_span_layers = segment_end - first_layer;
            release_unused_layer_admission();
            const auto segment_started = route_probe_begin
                ? execution_diagnostic_now_nanoseconds() : 0;
            if (physical_context.local_backends) {
              const auto destination = physical_context.local_backends->backend_for_unit(segment_end + 1);
              if (destination && destination.get() != physical_context.vulkan_backend) {
                compiled_span_downloads.reserve(round.members.size());
                for (const auto &member : round.members) {
                  if (segment_end >= member.evaluation_outputs.size())
                    process_fatal_invariant("compiled span activation output extent");
                  const bool needs_activation = segment_end < layer_count ||
                      member.evaluation_units.back()->physical_work().produces_output();
                  compiled_span_downloads.push_back(needs_activation
                      ? member.evaluation_outputs[segment_end] : TensorHandle{});
                }
              }
            }
            auto completed = physical_context.vulkan_backend
                                 ->try_submit_compiled_layer_segment(
                                     layers, round.members.size(),
                                     prepare_ahead_inputs, compiled_span_downloads);
            if (completed) {
              compiled_span_endpoints = std::move(completed->first);
              // The service retains this exact submitted owner with its
              // original physical claim. Direct callers still complete here.
              if (physical_context.gpu_completion)
                *physical_context.gpu_completion =
                    std::move(completed->second);
              else
                physical_context.vulkan_backend->complete_compiled_layer_segment(
                    std::move(completed->second));
            }
            const auto compiled_finished = segment_started
                ? execution_diagnostic_now_nanoseconds() : 0;
            if (!completed)
              evaluation_submitted = physical_context.vulkan_backend
                                         ->try_begin_unified_physical_segment(
                                             layers, round.members.size(),
                                             prepare_ahead_inputs)
                                         .has_value();
            if (segment_started) {
              const auto finished = execution_diagnostic_now_nanoseconds();
              if (finished - segment_started >= 5'000'000)
                execution_diagnostic_trace(stderr,
                             "diagnostic_layer_span_route request=%llu "
                             "first_layer=%zu end_layer=%zu members=%zu "
                             "compiled_ns=%llu fallback_ns=%llu "
                             "compiled=%d unified=%d\n",
                             static_cast<unsigned long long>(
                                 round.members.front().serving_operation.request.value),
                             first_layer, segment_end, round.members.size(),
                             static_cast<unsigned long long>(
                                 compiled_finished - segment_started),
                             static_cast<unsigned long long>(
                                 finished - compiled_finished),
                             !compiled_span_endpoints.empty(),
                             evaluation_submitted);
            }
          }
        }
      };
      if (mixed_token_roles || ragged_rows || single_gpu_prefill ||
          (!physical_context.local_backends && round.prepared.front()->index > 1) ||
          (!physical_context.local_backends && !selected_places.empty()) ||
          (physical_context.local_backends &&
           (round.prepared.size() > 1 || round.prepared.front()->index != 1 ||
            physical_context.local_backends->backend_for_unit(final_layer_unit)
                    .get() != physical_context.vulkan_backend))) {
        submit_gpu_span();
      } else {
        const PreparedDecodeCohort cohort(
            round.members, physical_context.cpu_runtime, next_group_identity,
            [](const auto &member, std::size_t layer)
                -> std::optional<TransformerVulkanDecodeLayerView> {
              const auto &prepared =
                  member.evaluation_units[layer + 1]->physical_work();
              const auto *gpu = prepared.gpu_attention();
              return TransformerVulkanDecodeLayerView{
                  member.evaluation_operations[layer + 1], layer,
                  prepared.positions,
                  gpu ? *gpu : GpuResidentTransformerAttentionPlan{},
                  (gpu || prepared.recurrent_step) ? nullptr : prepared.cpu_attention()};
            },
            false);
        // The unified selector owns the route. A decode visit may reuse the
        // common whole-token physical program, whose device-side epilogue and
        // next-token ingress avoid a host-visible gap after the layer span.
        // Prefill still enters the physical-M layer-span owner below.
        // Full-model PLE/routed prefill uses the same qualified compiler and
        // hot generations as decode. It must not lose retention merely because
        // the activation-only local-span form cannot represent its prefix.
        if (whole_program_output) {
          // A whole-token GPU decode covers layer zero too. Holding its
          // preclaim here can occupy the only segment wide enough for the batch.
          if (round.members.front().serving_operation.job_kind == ServingJobKind::DecodeStep &&
              std::ranges::all_of(round.members, [](const auto &member) {
                const auto &units = member.evaluation_units;
                return units.size() > 2 && std::all_of(units.begin() + 1, units.end() - 1,
                    [](const auto &unit) { return unit && unit->physical_work().gpu_attention(); });
              }))
            release_unused_layer_admission();
          if (auto tokens = cohort.try_execute_evaluation(
                  *physical_context.vulkan_backend)) {
            if (tokens->size() != round.members.size())
              process_fatal_invariant("unified physical selected-token count");
            compiled_decode_tokens.assign(tokens->begin(), tokens->end());
            compiled_decode_completed = true;
          }
        }
        if (whole_program_output && !compiled_decode_completed)
          evaluation_submitted =
              cohort.try_begin(*physical_context.vulkan_backend);
        if (!compiled_decode_completed && !evaluation_submitted)
          evaluation_submitted = cohort.try_begin_unified_physical(
              *physical_context.vulkan_backend);
        // A whole-token miss, including a CPU-KV boundary elsewhere in the
        // traversal, does not make this ready GPU suffix ineligible. Reuse the
        // same local-span compiler before falling back to individual layers.
        if (!compiled_decode_completed && !evaluation_submitted)
          submit_gpu_span();
      }
    }
  }

  if (attempted_gpu_span_layers && compiled_span_endpoints.empty() &&
      !compiled_decode_completed && !evaluation_submitted)
    physical_context.vulkan_backend->selected_runtime()->report_feature_fallback(
        "covering GPU layer span", "compiled and retained spans declined",
        "per-layer execution");

  // Separate failed optional span selection from ordinary backend preparation.
  // Successful probes may include execution; they are not selection overhead.
  if (route_probe_begin && round.kind == PreparedDenseTransformerUnitKind::Layer)
    execution_diagnostic_trace(stderr,
                 "diagnostic_layer_route_probe request=%llu layer=%zu members=%zu "
                 "begin_ns=%llu end_ns=%llu submitted=%d\n",
                 static_cast<unsigned long long>(
                     round.members.front().serving_operation.unit_identity.request_id.raw_id()),
                 round.prepared.front()->index - 1, round.members.size(),
                 static_cast<unsigned long long>(route_probe_begin),
                 static_cast<unsigned long long>(execution_diagnostic_now_nanoseconds()),
                 compiled_decode_completed || evaluation_submitted ||
                     !compiled_span_endpoints.empty());
  const auto selected_layer =
      round.kind == PreparedDenseTransformerUnitKind::Layer &&
      !physical_context.vulkan_backend->selected_dense_layer_places().empty();
  const bool cpu_attention_providers = batched_layer && !selected_layer &&
      std::any_of(round.prepared.begin(), round.prepared.end(),
                  [](const auto *prepared) {
                    return prepared->gpu_attention() == nullptr && !prepared->recurrent_step;
                  });
  const auto &profile_config =
      physical_context.vulkan_backend->profile()->config();
  const bool nonpacked_hybrid_layer =
      round.kind == PreparedDenseTransformerUnitKind::Layer &&
      !selected_layer &&
      profile_config.combines_dense_and_routed_experts(
          round.prepared.front()->index - 1) &&
      !physical_context.vulkan_backend->profile()->packed_expert_authority() &&
      !profile_config.ple_enabled && !profile_config.mla_attention;
  const auto current_layer = round.kind == PreparedDenseTransformerUnitKind::Layer
                                 ? round.prepared.front()->index - 1
                                 : std::size_t{0};
  const bool local_complete_tail =
      round.kind == PreparedDenseTransformerUnitKind::Layer &&
      physical_context.vulkan_backend->cyclic_gpu_post_completes_local_tail(
          current_layer);
  const bool reduced_routed_tail =
      round.kind == PreparedDenseTransformerUnitKind::Layer &&
      physical_context.vulkan_backend
          ->cyclic_post_requires_reduced_routed_continuation(current_layer);
  const bool ordered_external_tail = selected_layer &&
      physical_context.vulkan_backend->cyclic_gpu_external_tail_required(
          current_layer);
  // Fresh GPU groups can acquire their first interval through retained pre.
  // A previously composed interval is an optimization, not an entrance rule.
  const bool composed_cyclic_layer =
      (!physical_context.ordinary_layer_resume ||
       physical_context.retained_layer_resume) &&
      !cyclic_preclaim_refused &&
      (batched_layer || physical_context.retained_layer_resume ||
       has_submitted_layer_preparation) &&
      (!selected_layer || physical_context.retained_layer_resume ||
       has_submitted_layer_preparation) &&
      (local_complete_tail || ordered_external_tail || reduced_routed_tail) &&
      physical_context.vulkan_backend->limits().decode_workspace_plan;
  const bool singleton_cyclic_without_gpu_pages =
      round.kind == PreparedDenseTransformerUnitKind::Layer && !batched_layer &&
      !selected_layer && (local_complete_tail || reduced_routed_tail) &&
      physical_context.vulkan_backend->limits().shared_core_banks >= 2 &&
      round.prepared.front()->gpu_attention() == nullptr;
  // PLE conditioning remains request-owned; its selected cyclic post includes
  // the six PLE stages and publishes them at the following semantic unit.
  const auto cyclic_layer =
      (!physical_context.ordinary_layer_resume ||
       physical_context.retained_layer_resume) &&
      !cyclic_preclaim_refused &&
      (compact_layer || composed_cyclic_layer ||
       (round.kind == PreparedDenseTransformerUnitKind::Layer &&
        round.prepared.front()->model->qwen4() &&
        round.prepared.front()->model->qwen4()->draft_input) ||
       singleton_cyclic_without_gpu_pages || nonpacked_hybrid_layer ||
       (selected_layer &&
        physical_context.vulkan_backend->cyclic_gpu_span_enabled(
            round.prepared.front()->index - 1, round.prepared.front()->index,
            physical_context.vulkan_backend->cyclic_gpu_external_tail_required(
                round.prepared.front()->index - 1))));
  // A CPU result is a later physical return, not a reason to hold the
  // traversal's current worker. Local PLE and compact MLA finish inside the
  // covering retained post; PLE's separate continuation observes the
  // completed-cyclic marker. Routed tails with a separate continuation stay
  // on their ordered owner until that final activation is represented here;
  // they can defer CPU attention but cannot lend a successor pre yet.
  const bool deferred_cyclic_cpu =
      cyclic_layer && !physical_context.inline_vulkan_attention &&
      (local_complete_tail || reduced_routed_tail ||
                       (physical_context.retained_layer_resume &&
                        ordered_external_tail)) &&
      std::any_of(round.prepared.begin(), round.prepared.end(),
                  [](const auto *prepared) {
                    return prepared->gpu_attention() == nullptr && !prepared->recurrent_step;
                  });
  // A composed GPU-only layer publishes its retained pre/attention/post
  // completion through the service owner. Its physical worker can prepare
  // another ready layer without waiting for this layer's covering fence.
  const bool deferred_cyclic_gpu =
      composed_cyclic_layer && !cpu_attention_providers &&
      (has_submitted_layer_preparation || physical_context.retained_layer_resume ||
       (!nonpacked_hybrid_layer && !compact_layer));
  // Lend the next already-planned layer before the current deferred provider
  // can publish readiness. The physical claim pins both views; this does not
  // advance the successor's scheduler/KV publication or cross a GPU boundary.
  const auto lend_cyclic_successor =
      [&](TransformerVulkanLayerBatchMember &current,
          const DenseTransformerPhysicalMember &member) {
    // A later physical return may regroup these requests. The backend adopts
    // each submitted successor once before admitting its unprepared peers.
    const auto unit = current.layer + 2;
    if (unit >= member.evaluation_units.size() ||
        unit >= member.evaluation_operations.size() ||
        unit + 1 == member.evaluation_units.size() ||
        (physical_context.local_backends &&
         physical_context.local_backends->backend_for_unit(unit).get() !=
             physical_context.vulkan_backend))
      return;
    const auto layer = unit - 1;
    // Live weight offload changes the traversal's placement independently of
    // the Vulkan backend's startup assignment. A CPU layer will execute its
    // own projections, so lending it a GPU pre would leave that pre unadopted.
    if (layer < physical_context.dense_layer_places.size() &&
        physical_context.dense_layer_places[layer] == FixedWeightPlace::Cpu)
      return;
    const auto &next = member.evaluation_units[unit]->physical_work();
    const auto *gpu = next.gpu_attention();
    current.successor = TransformerVulkanDecodeLayerView{
        member.evaluation_operations[unit], layer, next.positions,
        gpu ? *gpu : GpuResidentTransformerAttentionPlan{},
        (gpu || next.recurrent_step) ? nullptr : next.cpu_attention(),
        CpuExecutionGroupIdentity{
            next_group_identity.fetch_add(1, std::memory_order_relaxed)},
        next.recurrent_step, next.qwen4_auxiliary_step, next.qwen4_ple_tokens};
  };
  // Only the selected retained entrance requests a core bank. Keep compiled
  // route probing ahead of this claim, and let a service retain the frozen
  // round on refusal instead of blocking this execution worker.
  const auto begin_admitted_retained_layer = [&](
      std::span<const TransformerVulkanLayerBatchMember> members) {
    if (physical_context.retained_layer_resume)
      process_fatal_invariant("exact retained continuation declined its grant");
    if (physical_context.admit_ordinary_layer &&
        !physical_context.ordinary_layer_resume) {
      std::vector<ServingOperation> operations;
      operations.reserve(members.size());
      for (const auto &member : members)
        operations.push_back(member.operation);
      if (!physical_context.admit_ordinary_layer(
              physical_context.ordinary_admission_context, operations)) {
        observation.vulkan_ordinary_admission_pending = true;
        return false;
      }
    }
    if (execution_diagnostic_timing_enabled())
      for (const auto &member : members)
        execution_diagnostic_trace(stderr,
                     "diagnostic_layer_retained_admission request=%llu epoch=%llu "
                     "operation=%llu layer=%zu cpu_kv=%d preclaim_refused=%d\n",
                     static_cast<unsigned long long>(
                         member.operation.unit_identity.request_id.raw_id()),
                     static_cast<unsigned long long>(member.operation.request_epoch),
                     static_cast<unsigned long long>(member.operation.operation.value),
                     member.layer, bool(member.attention),
                     cyclic_preclaim_refused);
    (void)physical_context.vulkan_backend->begin_retained_layer_batch(members);
    return true;
  };
  const TransformerVulkanBackend::FreshLayerContinuation fresh_continuation =
      [&](std::span<const TransformerVulkanLayerBatchMember> fresh) {
        // An adopted pre is already submitted. Admission refusal retains only
        // these fresh operations under the unchanged physical-round owner.
        (void)begin_admitted_retained_layer(fresh);
      };
  if (batched_layer && !compiled_decode_completed &&
      compiled_span_endpoints.empty() && !evaluation_submitted) {
    std::vector<TransformerVulkanLayerBatchMember> members;
    members.reserve(round.prepared.size());
    for (std::size_t i = 0; i < round.prepared.size(); ++i) {
      if (physical_context.ordinary_layer_resume &&
          std::none_of(physical_context.ordinary_resume_operations.begin(),
                       physical_context.ordinary_resume_operations.end(),
                       [&](const auto &operation) {
                         return operation.matches_planned_binding(
                             round.members[i].serving_operation);
                       }))
        continue;
      const auto *prepared = round.prepared[i];
      const auto *gpu = prepared->gpu_attention();
      members.push_back(
          {round.members[i].serving_operation, prepared->index - 1,
           prepared->positions, (gpu || prepared->recurrent_step) ? nullptr : prepared->cpu_attention(),
           physical_context.cpu_runtime,
           CpuExecutionGroupIdentity{
               next_group_identity.fetch_add(1, std::memory_order_relaxed)},
           gpu ? std::optional<GpuResidentTransformerAttentionPlan>(*gpu)
               : std::nullopt,
           round.members[i].cancellation_requested,
           round.members[i].physical_cohort_serial});
      members.back().recurrent_step = prepared->recurrent_step;
      members.back().qwen4_auxiliary_step = prepared->qwen4_auxiliary_step;
      members.back().qwen4_ple_tokens = prepared->qwen4_ple_tokens;
      members.back().parallel_input_conversion_scratch =
          round.members[i].parallel_input_conversion_scratch;
      members.back().separate_routed_continuation = reduced_routed_tail;
      if ((deferred_cyclic_cpu || deferred_cyclic_gpu) && !reduced_routed_tail)
        lend_cyclic_successor(members.back(), round.members[i]);
    }
    // Admission resume may retain only the fresh GPU subset of a mixed
    // physical round. Select from the submitted subset, not the original
    // round's CPU member (which may already have been adopted).
    const bool submitted_cpu_attention = std::any_of(
        members.begin(), members.end(),
        [](const auto &member) { return bool(member.attention); });
    if (has_submitted_layer_preparation) {
      if (!physical_context.vulkan_backend->try_begin_cyclic_layer_batch(
              members, fresh_continuation))
        process_fatal_invariant("submitted layer preparation was not adopted");
    } else if (deferred_cyclic_cpu && submitted_cpu_attention) {
      if (selected_layer)
        physical_context.vulkan_backend->begin_cyclic_layer_batch(
            members, fresh_continuation);
      else if (!physical_context.vulkan_backend->try_begin_cyclic_layer_batch(
                   members, fresh_continuation)) {
        if (compact_layer)
          physical_context.vulkan_backend->begin_cyclic_layer_batch(members);
        else if (!begin_admitted_retained_layer(members))
          return;
      }
    } else if (deferred_cyclic_gpu || deferred_cyclic_cpu) {
      if (!physical_context.vulkan_backend->try_begin_cyclic_layer_batch(
              members, fresh_continuation) && !begin_admitted_retained_layer(members))
        return;
    } else if (cyclic_layer) {
      physical_context.vulkan_backend->execute_cyclic_layer_batch(members);
      if (nonpacked_hybrid_layer) {
        std::vector<ServingOperation> operations;
        operations.reserve(members.size());
        for (const auto &member : members)
          operations.push_back(member.operation);
        physical_context.vulkan_backend->execute_dense_and_routed_moe_batch(
            operations, members.front().layer);
      }
      cyclic_layer_completed = true;
    } else if (!begin_admitted_retained_layer(members))
      return;
    if (observation.vulkan_ordinary_admission_pending)
      return;
  }
  bool decode_embedding_batched = false;
  // A CPU first layer needs completed input for its activation download.
  // Only a GPU consumer can adopt the deferred embedding producer.
  if (round.kind == PreparedDenseTransformerUnitKind::Embedding &&
      (physical_context.dense_layer_places.empty() ||
       physical_context.dense_layer_places.front() == FixedWeightPlace::Gpu) &&
      std::none_of(round.prepared.begin(), round.prepared.end(),
                   [](const auto *unit) {
                     return unit->image_prefill || unit->device_canvas_embeddings;
                   })) {
    std::vector<TensorHandle> draft_token_packets;
    if (std::ranges::any_of(round.members, [](const auto &member) {
          return member.draft_device_input.is_valid();
        })) {
      draft_token_packets.reserve(round.members.size());
      for (const auto &member : round.members)
        draft_token_packets.push_back(member.draft_device_input);
    }
    decode_embedding_batched = execute_prepared_decode_embedding(
        *physical_context.vulkan_backend, round.members,
        [](const auto &member) -> std::span<const std::int64_t> {
          return member.prepared->physical_work().tokens;
        }, draft_token_packets);
  }
  for (std::size_t i = 0; i < round.prepared.size(); ++i) {
    const auto *prepared = round.prepared[i];
    const auto &operation = round.members[i].serving_operation;
    if (round.kind == PreparedDenseTransformerUnitKind::Embedding &&
        !decode_embedding_batched)
      physical_context.vulkan_backend->execute_embedding(
          operation, prepared->tokens, prepared->device_image_embeddings,
          prepared->device_canvas_embeddings ? &*prepared->device_canvas_embeddings : nullptr,
          round.members[i].draft_device_input,
          prepared->qwen4_draft_device_residual ? &*prepared->qwen4_draft_device_residual : nullptr);
    else if (round.kind == PreparedDenseTransformerUnitKind::Layer &&
             !batched_layer && !compiled_decode_completed &&
             compiled_span_endpoints.empty() &&
             !evaluation_submitted) {
      const auto *gpu = prepared->gpu_attention();
      TransformerVulkanLayerBatchMember member{
          operation,
          prepared->index - 1,
          prepared->positions,
          (gpu || prepared->recurrent_step) ? nullptr : prepared->cpu_attention(),
          physical_context.cpu_runtime,
          CpuExecutionGroupIdentity{
              next_group_identity.fetch_add(1, std::memory_order_relaxed)},
          gpu ? std::optional<GpuResidentTransformerAttentionPlan>(*gpu)
              : std::nullopt,
          round.members[i].cancellation_requested,
          round.members[i].physical_cohort_serial};
      member.recurrent_step = prepared->recurrent_step;
      member.qwen4_auxiliary_step = prepared->qwen4_auxiliary_step;
      member.qwen4_ple_tokens = prepared->qwen4_ple_tokens;
      member.parallel_input_conversion_scratch =
          round.members[i].parallel_input_conversion_scratch;
      member.separate_routed_continuation = reduced_routed_tail;
      if ((deferred_cyclic_cpu || deferred_cyclic_gpu) && !reduced_routed_tail)
        lend_cyclic_successor(member, round.members[i]);
      // An unbatched mixed round also chooses the route per actual member.
      if (has_submitted_layer_preparation) {
        if (!physical_context.vulkan_backend->try_begin_cyclic_layer_batch(
                std::span(&member, 1)))
          process_fatal_invariant("submitted layer preparation was not adopted");
      } else if (deferred_cyclic_cpu && member.attention) {
        if (selected_layer)
          physical_context.vulkan_backend->begin_cyclic_layer_batch(
              std::span(&member, 1));
        else if (!physical_context.vulkan_backend->try_begin_cyclic_layer_batch(
                     std::span(&member, 1))) {
          if (compact_layer)
            physical_context.vulkan_backend->begin_cyclic_layer_batch(
                std::span(&member, 1));
          else if (!begin_admitted_retained_layer(std::span(&member, 1)))
            return;
        }
      } else if (deferred_cyclic_gpu || deferred_cyclic_cpu) {
        if (!physical_context.vulkan_backend->try_begin_cyclic_layer_batch(
                std::span(&member, 1)) &&
            !begin_admitted_retained_layer(std::span(&member, 1)))
          return;
      } else if (cyclic_layer) {
        physical_context.vulkan_backend->execute_cyclic_layer_batch(
            std::span(&member, 1));
        if (nonpacked_hybrid_layer)
          physical_context.vulkan_backend->execute_dense_and_routed_moe(
              operation, member.layer);
        cyclic_layer_completed = true;
      } else if (!begin_admitted_retained_layer(std::span(&member, 1)))
        return;
    }
    if (round.kind != PreparedDenseTransformerUnitKind::Layer ||
        cyclic_layer_completed)
      results.push_back({prepared->result->tensor(),
                         selected_tokens.empty() ? std::optional<std::int64_t>{}
                                                 : selected_tokens.at(i)});
    else if (!compiled_span_endpoints.empty()) {
      if (compiled_span_endpoints.size() != round.members.size())
        process_fatal_invariant("compiled local span result count");
      const auto last_unit =
          compiled_span_endpoints[i].unit_identity.unit_index;
      const auto &member = round.members[i];
      if (last_unit <= operation.unit_identity.unit_index ||
          last_unit >= member.evaluation_operations.size() ||
          last_unit >= member.evaluation_outputs.size() ||
          compiled_span_endpoints[i] != member.evaluation_operations[last_unit])
        process_fatal_invariant("compiled local span endpoint differs");
      DenseTransformerUnitResult result{prepared->result->tensor()};
      result.covered_local_span.emplace(
          DenseTransformerUnitResult::CoveredLocalSpan{
              last_unit, member.evaluation_outputs[last_unit],
              !compiled_span_downloads.empty() && compiled_span_downloads[i].is_valid()});
      results.push_back(std::move(result));
    } else if (compiled_decode_completed) {
      if (compiled_decode_tokens.size() != round.prepared.size() ||
          compiled_decode_tokens[i].has_value() != round.members[i].gpu_greedy_selection)
        process_fatal_invariant("compiled decode result association");
      results.push_back(
          {prepared->result->tensor(), compiled_decode_tokens[i], true});
    }
  }
  if (cyclic_layer_completed && selected_layer)
    complete_selected_cyclic_layer(round, physical_context, observation);
  // Cold embedding produces both the residual stream and source-declared PLE
  // conditioning. Warm whole-token programs retain and refresh this work.
  if (round.kind == PreparedDenseTransformerUnitKind::Embedding &&
      round.prepared.front()->model->config().ple_enabled)
    for (std::size_t i = 0; i < round.prepared.size(); ++i) {
      const auto operation = round.members[i].serving_operation;
      physical_context.vulkan_backend->execute_ple_conditioning(
          operation, round.prepared[i]->tokens);
      std::vector<std::shared_ptr<TransformerVulkanBackend>> remote_ple;
      if (physical_context.local_backends) {
        const auto producer =
            physical_context.local_backends->device_for_unit(0);
        const auto &places =
            physical_context.local_backends->assignment().dense_layer_places();
        for (std::size_t layer = 0; layer < places.size(); ++layer) {
          const auto destination =
              physical_context.local_backends->device_for_unit(layer + 1);
          if (destination == producer ||
              physical_context.local_backends->assignment()
                      .inventory()
                      .device(destination)
                      .kind != LocalDeviceKind::Vulkan)
            continue;
          auto backend =
              physical_context.local_backends->entry(destination).backend;
          if (std::find(remote_ple.begin(), remote_ple.end(), backend) ==
              remote_ple.end())
            remote_ple.push_back(std::move(backend));
        }
      }
      if (round.prepared[i]->cpu_ple_conditioning || !remote_ple.empty()) {
        const auto &config = round.prepared[i]->model->config();
        const auto host_desc =
            TensorDesc::f32({static_cast<std::int64_t>(round.prepared[i]->rows),
                             static_cast<std::int64_t>(config.layer_count),
                             static_cast<std::int64_t>(config.ple_width)});
        auto host =
            round.prepared[i]->cpu_ple_conditioning
                ? round.prepared[i]->cpu_ple_conditioning->output().tensor()
                : TensorHandle(host_desc, TensorStorage::make_host(
                                              Place::local_cpu(),
                                              TensorMemoryKind::HostPageable,
                                              host_desc.byte_size));
        physical_context.vulkan_backend->download_selected_ple_conditioning(
            operation, ModelExecutionTensorBinding::output(host));
        if (const auto &handoff = round.members[i].ple_export) {
          if (handoff->embedding != operation || handoff->conditioning.is_valid())
            process_fatal_invariant("PLE export does not own this embedding");
          handoff->conditioning = std::move(host);
        } else {
          for (const auto &backend : remote_ple)
            backend->import_local_ple_conditioning(
                operation, ModelExecutionTensorBinding::input(host));
        }
      }
    }
  observation.physical_publications += round.members.size();
  observation.physical_claims += round.members.size();
  observation.physical_deliveries += round.members.size();
  for (const auto *prepared : round.prepared)
    observation.physical_gemm_rows += prepared->rows;
  if (round.members.size() > 1)
    ++observation.physical_multi_member_claims;
  if (round.kind == PreparedDenseTransformerUnitKind::Layer &&
      !compiled_decode_completed && compiled_span_endpoints.empty() &&
      !cyclic_layer_completed)
    observation.vulkan_attention_deferred = true;
}
#endif

// Materializes every validated embedding member into its prepared result;
// packed execution and Float32 lookup retain their existing model authority.
void execute_dense_transformer_embedding(
    const ValidatedDenseTransformerRound &round,
    std::vector<DenseTransformerUnitResult> &results) {
  for (const auto *prepared : round.prepared) {
    if (!prepared->cpu_embedding)
      throw std::logic_error("CPU embedding was not prepared");
    CpuFloat32DensePrimitiveExecutor{}.execute(*prepared->cpu_embedding);
    if (prepared->qwen4_draft_input)
      prepared->qwen4_draft_input->execute();
    else if (prepared->qwen4_embedding) {
      const auto &config = prepared->model->config();
      for (std::size_t row = 0; row < prepared->rows; ++row) {
        const std::span slice(read(*prepared->qwen4_embedding) + row * config.hidden_width,
                              config.hidden_width);
        for (std::size_t stream = 0; stream < config.parallel_residual_streams; ++stream)
          store_cpu_activation_range(
              *prepared->result, row * config.residual_width() + stream * config.hidden_width,
              slice);
      }
    }
    if (prepared->cpu_ple_conditioning)
      CpuFloat32Gemma4PleConditioningExecutor{}.execute(
          *prepared->cpu_ple_conditioning);
    results.push_back({prepared->result->tensor()});
  }
}

// Completes final normalization and one coalesced vocabulary projection, then
// establishes ordered finalization results without publishing service state.
void execute_dense_transformer_finalization(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation,
    std::vector<DenseTransformerUnitResult> &results) {
  for (const auto *prepared : round.prepared) {
    if (const auto *qwen4 = prepared->model->qwen4())
      qwen4_residual_mix(*prepared, *prepared->input, qwen4->head_mix,
                         *prepared->final_norm);
    else
      rms_norm(*prepared->input, prepared->model->global().final_norm_weight,
               *prepared->final_norm, prepared->model->config().rms_norm_epsilon,
               prepared->model->config().one_plus_rms_norm);
  }
  if (round.prepared.front()->produces_logits())
    execute_dense_transformer_projection(
      round, physical_context, round.prepared.front()->model->global().lm_head,
      [](const auto &prepared) -> const auto & { return *prepared.final_norm; },
      [](const auto &prepared) -> const auto & { return *prepared.result; },
      PhysicalGemmSemantic::FinalProjection, 1, observation);
  for (const auto *prepared : round.prepared) {
    const auto softcap = prepared->model->config().final_logit_softcap;
    if (prepared->produces_logits() && softcap > 0.0f) {
      auto *logits = reinterpret_cast<float *>(
          prepared->result->tensor().storage()->host_ptr() +
          prepared->result->tensor().offset_bytes());
      const auto count = prepared->result->tensor().desc().element_count;
      for (std::size_t index = 0; index < count; ++index)
        logits[index] = std::tanh(logits[index] / softcap) * softcap;
    }
    results.push_back({prepared->result->tensor()});
  }
}

// Carries a round whose common input normalization and Q/K/V projections are
// complete, but whose CPU paged-attention claim has not been admitted.
struct PreparedDenseTransformerAttentionRound {
  const ValidatedDenseTransformerRound &round;
  std::size_t layer;
};

// Carries a round whose CPU paged-attention publication was acknowledged and
// whose ordered context rows are ready for output projection.
struct DenseTransformerAttentionRoundOutcome {
  const ValidatedDenseTransformerRound &round;
  std::size_t layer;
};

// Carries a round with projected attention residuals and normalized FFN inputs;
// the common SiLU-gated FFN has not yet executed.
struct PreparedDenseTransformerFfnRound {
  const ValidatedDenseTransformerRound &round;
  std::size_t layer;
};

// Carries a round whose common dense FFN projections are complete and whose
// final residual/result association remains to be established.
struct DenseTransformerFfnRoundOutcome {
  const ValidatedDenseTransformerRound &round;
};

// Compact MLA changes projection layout only. Every dot, normalization, copy
// and rotation delegates to the same CPU physical owners as ordinary attention.
void prepare_dense_transformer_mla(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation, std::size_t layer) {
  const auto &config = round.prepared.front()->model->config();
  const auto &geometry = *config.mla_attention;
  const auto &shape = geometry.projection();
  const auto &parameters = round.prepared.front()->model->layer(layer);
  const auto &mla = *parameters.mla_attention;
  using R = TransformerMlaCpuRegion;
  if (mla.query_ingress_weight) {
    execute_dense_transformer_projection(
        round, physical_context, *mla.query_ingress_weight,
        [](const auto &p) { return p.workspace->input_norm; },
        [](const auto &p) {
          return p.workspace->mla->binding(R::QueryIngress);
        },
        PhysicalGemmSemantic::AttentionProjection, 1, observation);
    for (const auto *p : round.prepared) {
      const auto &ingress = p->workspace->mla->binding(R::QueryIngress);
      rms_norm(ingress, mla.query_latent_norm_weight, ingress,
               config.rms_norm_epsilon);
    }
  }
  execute_dense_transformer_projection(
      round, physical_context, parameters.query_weight,
      [&](const auto &p) {
        return mla.query_ingress_weight
                   ? p.workspace->mla->binding(R::QueryIngress)
                   : p.workspace->input_norm;
      },
      [](const auto &p) { return p.workspace->mla->binding(R::RawQuery); },
      PhysicalGemmSemantic::AttentionProjection, 1, observation);
  execute_dense_transformer_projection(
      round, physical_context, parameters.key_weight,
      [](const auto &p) { return p.workspace->input_norm; },
      [](const auto &p) { return p.workspace->mla->binding(R::RawKv); },
      PhysicalGemmSemantic::AttentionProjection, 1, observation);
  const auto rotary = geometry.rotary_width();
  for (const auto *p : round.prepared) {
    auto &w = *p->workspace;
    const auto &raw_kv = w.mla->binding(R::RawKv);
    const auto &raw_q = w.mla->binding(R::RawQuery);
    const auto &rotary_q = w.mla->binding(R::RotaryQuery);
    for (std::size_t row = 0; row < p->rows; ++row) {
      copy_cpu_activation_range(raw_kv, row * geometry.raw_key_width(), w.key,
                                row * shape.latent_width, shape.latent_width);
      copy_cpu_activation_range(
          raw_kv, row * geometry.raw_key_width() + shape.latent_width, w.value,
          row * rotary, rotary);
      for (std::size_t head = 0; head < shape.heads; ++head)
        copy_cpu_activation_range(
            raw_q,
            row * geometry.raw_query_width() +
                head * geometry.raw_query_head_width() + shape.nonrotary_width,
            rotary_q, (row * shape.heads + head) * rotary, rotary);
    }
    CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
        ModelExecutionTensorBinding::input(w.key.tensor()),
        mla.latent_norm_weight, w.key, config.rms_norm_epsilon, 1,
        RmsNormWeightKind::Direct));
    const auto frequencies = config.resolved_rope_frequencies_for_sequence(
        static_cast<std::size_t>(
            *std::max_element(p->positions.begin(), p->positions.end())) +
        1);
    execute_cpu_rotary(ModelExecutionTensorBinding::input(rotary_q.tensor()),
                       rotary_q, {p->rows, shape.heads, rotary, rotary},
                       frequencies, config.rope_magnitude,
                       config.split_half_rope, p->positions);
    execute_cpu_rotary(ModelExecutionTensorBinding::input(w.value.tensor()),
                       w.value, {p->rows, 1, rotary, rotary}, frequencies,
                       config.rope_magnitude, config.split_half_rope,
                       p->positions);
  }
  // Each head consumes the bank only after its predecessor's GEMM settled.
  // Scatter into the canonical [latent, rotary] query consumed by CPU
  // attention.
  for (std::size_t head = 0; head < shape.heads; ++head) {
    for (const auto *p : round.prepared) {
      auto &bank = *p->workspace->mla;
      const auto input = bank.head_input(shape.nonrotary_width);
      for (std::size_t row = 0; row < p->rows; ++row)
        copy_cpu_activation_range(bank.binding(R::RawQuery),
                                  row * geometry.raw_query_width() +
                                      head * geometry.raw_query_head_width(),
                                  input, row * shape.nonrotary_width,
                                  shape.nonrotary_width);
    }
    execute_dense_transformer_projection(
        round, physical_context, mla.projection_weights.key_transpose[head],
        [&](const auto &p) {
          return p.workspace->mla->head_input(shape.nonrotary_width);
        },
        [&](const auto &p) {
          return p.workspace->mla->head_output(shape.latent_width);
        },
        PhysicalGemmSemantic::AttentionProjection, 1, observation);
    for (const auto *p : round.prepared) {
      auto &w = *p->workspace;
      const auto latent = w.mla->head_output(shape.latent_width);
      for (std::size_t row = 0; row < p->rows; ++row) {
        const auto begin =
            (row * shape.heads + head) * (shape.latent_width + rotary);
        copy_cpu_activation_range(latent, row * shape.latent_width, w.query,
                                  begin, shape.latent_width);
#ifdef VULFORMER_ENABLE_VULKAN
        if (p->gpu_attention())
          copy_cpu_activation_range(
              latent, row * shape.latent_width,
              w.mla->binding(R::LatentQuery),
              (row * shape.heads + head) * shape.latent_width,
              shape.latent_width);
#endif
        copy_cpu_activation_range(w.mla->binding(R::RotaryQuery),
                                  (row * shape.heads + head) * rotary, w.query,
                                  begin + shape.latent_width, rotary);
      }
    }
  }
}

// The canonical attention result is latent-dimensional. Expand one settled
// head at a time into the ordinary merged context used by output projection.
void expand_dense_transformer_mla(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation, std::size_t layer) {
  const auto &geometry = *round.prepared.front()->model->config().mla_attention;
  const auto &shape = geometry.projection();
  const auto &weights = round.prepared.front()
                            ->model->layer(layer)
                            .mla_attention->projection_weights.value;
  for (std::size_t head = 0; head < shape.heads; ++head) {
    for (const auto *p : round.prepared) {
      auto &w = *p->workspace;
      const auto input = w.mla->head_input(shape.latent_width);
      for (std::size_t row = 0; row < p->rows; ++row)
        copy_cpu_activation_range(
            w.context, (row * shape.heads + head) * shape.latent_width, input,
            row * shape.latent_width, shape.latent_width);
    }
    execute_dense_transformer_projection(
        round, physical_context, weights[head],
        [&](const auto &p) {
          return p.workspace->mla->head_input(shape.latent_width);
        },
        [&](const auto &p) {
          return p.workspace->mla->head_output(shape.value_width);
        },
        PhysicalGemmSemantic::AttentionProjection, 1, observation);
    for (const auto *p : round.prepared) {
      auto &w = *p->workspace;
      const auto output = w.mla->head_output(shape.value_width);
      for (std::size_t row = 0; row < p->rows; ++row)
        copy_cpu_activation_range(
            output, row * shape.value_width, w.merged,
            (row * shape.heads + head) * shape.value_width, shape.value_width);
    }
  }
}

// Unpack the grouped fused projection without rewriting retained weights.
// Each K-head group contains Q,K,V,Z and B,A for its consecutive V heads.
void prepare_dense_transformer_gated_delta(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &context,
    DenseTransformerPhysicalObservation &observation, std::size_t layer) {
  using R = TransformerGatedDeltaRegion;
  const auto &parameters =
      *round.prepared.front()->model->layer(layer).gated_delta;
  const bool split = parameters.z_projection_weight.has_value();
  const bool split_gates = parameters.decay_projection_weight.has_value();
  execute_dense_transformer_projection(
      round, context, parameters.input_projection_weight,
      [](const auto &p) -> const auto & { return p.workspace->input_norm; },
      [split](const auto &p) -> const auto & {
        return p.workspace->gated_delta->binding(split ? R::ConvolutionInput : R::Qkvz);
      },
      PhysicalGemmSemantic::AttentionProjection, 1, observation);
  if (split)
    execute_dense_transformer_projection(
        round, context, *parameters.z_projection_weight,
        [](const auto &p) -> const auto & { return p.workspace->input_norm; },
        [](const auto &p) {
          const auto &tensor = p.workspace->gated_delta->binding(R::Z).tensor();
          const auto width = p.model->config().gated_delta->value_width();
          const auto desc = TensorDesc::f32({to_int64_checked(p.rows), to_int64_checked(width)});
          return ModelExecutionTensorBinding::output(TensorHandle(
              desc, tensor.storage(), tensor.offset_bytes(), desc.byte_size));
        }, PhysicalGemmSemantic::AttentionProjection, 1, observation);
  execute_dense_transformer_projection(
      round, context, parameters.gate_projection_weight,
      [](const auto &p) -> const auto & { return p.workspace->input_norm; },
      [split_gates](const auto &p) -> const auto & {
        return p.workspace->gated_delta->binding(split_gates ? R::B : R::BetaDecay);
      },
      PhysicalGemmSemantic::AttentionProjection, 1, observation);
  if (split_gates)
    execute_dense_transformer_projection(
        round, context, *parameters.decay_projection_weight,
        [](const auto &p) -> const auto & { return p.workspace->input_norm; },
        [](const auto &p) -> const auto & { return p.workspace->gated_delta->binding(R::A); },
        PhysicalGemmSemantic::AttentionProjection, 1, observation);
  for (const auto *prepared : round.prepared) {
    const auto &g = *prepared->model->config().gated_delta;
    const auto &bank = *prepared->workspace->gated_delta;
    const auto groups = g.value_heads() / g.key_heads();
    const auto group_values = groups * g.value_dim();
    const auto group_width = g.qkvz_width() / g.key_heads();
    for (std::size_t row = 0; row < prepared->rows; ++row)
      for (std::size_t group = 0; group < g.key_heads(); ++group) {
        if (!split) {
          const auto source = row * g.qkvz_width() + group * group_width;
          const auto convolution = row * g.convolution_width();
          for (std::size_t d = 0; d < g.key_dim(); ++d) {
            store_cpu_activation(
                bank.binding(R::ConvolutionInput),
                convolution + group * g.key_dim() + d,
                load_cpu_activation(bank.binding(R::Qkvz), source + d));
            store_cpu_activation(bank.binding(R::ConvolutionInput),
                                 convolution + g.key_width() +
                                     group * g.key_dim() + d,
                                 load_cpu_activation(bank.binding(R::Qkvz),
                                                     source + g.key_dim() + d));
          }
          const auto value_source = source + g.key_dim() * 2;
          for (std::size_t d = 0; d < group_values; ++d) {
            store_cpu_activation(
                bank.binding(R::ConvolutionInput),
                convolution + g.key_width() * 2 + group * group_values + d,
                load_cpu_activation(bank.binding(R::Qkvz), value_source + d));
            store_cpu_activation(
                bank.binding(R::Z),
                row * g.value_width() + group * group_values + d,
                load_cpu_activation(bank.binding(R::Qkvz),
                                    value_source + group_values + d));
          }
        }
        if (split_gates) continue;
        const auto gate_source =
            row * g.beta_decay_width() + group * groups * 2;
        for (std::size_t head = 0; head < groups; ++head) {
          const auto destination =
              row * g.value_heads() + group * groups + head;
          store_cpu_activation(bank.binding(R::B), destination,
                               load_cpu_activation(bank.binding(R::BetaDecay),
                                                   gate_source + head));
          store_cpu_activation(
              bank.binding(R::A), destination,
              load_cpu_activation(bank.binding(R::BetaDecay),
                                  gate_source + groups + head));
        }
      }
    PreparedCpuFloat32GatedDeltaGates(
        ModelExecutionTensorBinding::input(bank.binding(R::A).tensor()),
        ModelExecutionTensorBinding::input(bank.binding(R::B).tensor()),
        parameters.time_bias, parameters.decay_log_weight,
        bank.binding(R::LogDecay), bank.binding(R::Beta))
        .execute();
  }
}

// Consume the request's active convolution/recurrent state once, then apply
// the common direct-weight head RMSNorm and source-declared gate. Persistent state
// commits only with the surrounding complete model step.
void execute_dense_transformer_gated_delta(
    const PreparedDenseTransformerUnit::Impl &prepared, std::size_t layer) {
  using R = TransformerGatedDeltaRegion;
  const auto &config = prepared.model->config();
  const auto &geometry = *config.gated_delta;
  const auto &parameters = *prepared.model->layer(layer).gated_delta;
  const auto &bank = *prepared.workspace->gated_delta;
  const auto &state = prepared.workspace->qwen4_layer_history
      ? *prepared.workspace->qwen4_layer_history
      : prepared.recurrent_step->begin_layer(layer);
  auto *checkpoints = prepared.workspace->verification_checkpoints;
  const auto &source = parameters.convolution_weight.tensor();
  const auto conv_desc = geometry.history_desc();
  const auto convolution_weight = ModelExecutionTensorBinding::parameter(
      TensorHandle(conv_desc, source.storage(), source.offset_bytes(),
                   conv_desc.byte_size),
      std::string(parameters.convolution_weight.source_name()));
  PreparedCpuFloat32CausalDepthwiseConv1d(
      ModelExecutionTensorBinding::input(
          bank.binding(R::ConvolutionInput).tensor()),
      convolution_weight, state.convolution, bank.binding(R::ConvolutionOutput))
      .execute(checkpoints ? std::span(checkpoints->convolution) : std::span<float>{});
  for (std::size_t row = 0; row < prepared.rows; ++row) {
    const auto base = row * geometry.convolution_width();
    for (std::size_t d = 0; d < geometry.key_width(); ++d) {
      store_cpu_activation(bank.binding(R::Query),
                           row * geometry.key_width() + d,
                           cpu_float32_silu(load_cpu_activation(
                               bank.binding(R::ConvolutionOutput), base + d)));
      store_cpu_activation(bank.binding(R::Key), row * geometry.key_width() + d,
                           cpu_float32_silu(load_cpu_activation(
                               bank.binding(R::ConvolutionOutput),
                               base + geometry.key_width() + d)));
    }
    for (std::size_t d = 0; d < geometry.value_width(); ++d)
      store_cpu_activation(bank.binding(R::Value),
                           row * geometry.value_width() + d,
                           cpu_float32_silu(load_cpu_activation(
                               bank.binding(R::ConvolutionOutput),
                               base + geometry.key_width() * 2 + d)));
  }
  PreparedCpuFloat32GatedDeltaRule(
      ModelExecutionTensorBinding::input(bank.binding(R::Query).tensor()),
      ModelExecutionTensorBinding::input(bank.binding(R::Key).tensor()),
      ModelExecutionTensorBinding::input(bank.binding(R::Value).tensor()),
      ModelExecutionTensorBinding::input(bank.binding(R::LogDecay).tensor()),
      ModelExecutionTensorBinding::input(bank.binding(R::Beta).tensor()),
      state.recurrent, bank.binding(R::Core), geometry.head_order())
      .execute(checkpoints ? std::span(checkpoints->recurrent) : std::span<float>{});
  CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
      ModelExecutionTensorBinding::input(bank.binding(R::Core).tensor()),
      parameters.gated_norm_weight, bank.binding(R::NormalizedCore),
      config.rms_norm_epsilon, geometry.value_heads(),
      RmsNormWeightKind::Direct));
  CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32GatedMultiply(
      ModelExecutionTensorBinding::input(bank.binding(R::Z).tensor()),
      ModelExecutionTensorBinding::input(
          bank.binding(R::NormalizedCore).tensor()),
      bank.binding(R::GatedOutput),
      geometry.output_gate() == GatedDeltaOutputGate::Sigmoid
          ? CpuGatedActivationKind::Sigmoid
          : CpuGatedActivationKind::Silu));
}

const ModelExecutionTensorBinding &prepare_qwen4_residual(
    const PreparedDenseTransformerUnit::Impl &prepared, std::size_t layer,
    const Qwen4MoeLayerPackage &parameters) {
  auto &workspace = *prepared.workspace;
  const auto &step = prepared.recurrent_step
      ? prepared.recurrent_step : prepared.qwen4_auxiliary_step;
  if (step) {
    workspace.qwen4_layer_history = &step->begin_layer(layer);
    workspace.verification_checkpoints = step->prefix_checkpoints(layer);
  }
  if (!workspace.qwen4_ple)
    return *prepared.input;

  const auto &ple = *parameters.ple;
  const auto &scratch = *workspace.qwen4_ple;
  auto &state = *workspace.qwen4_layer_history->qwen4;
  auto &history = state.ple_tokens;
  const auto tokens = std::span(*scratch.tokens);
  const auto &embedding = scratch.embedding.tensor();
  auto *destination = reinterpret_cast<float *>(
      embedding.storage()->host_ptr() + embedding.offset_bytes());
  ple.embedding.gather(history, tokens, {destination, embedding.desc().element_count});
  auto *checkpoints = workspace.verification_checkpoints;
  if (checkpoints) {
    checkpoints->ple_tokens_before.assign(history.begin(), history.end());
    checkpoints->ple_candidates = scratch.tokens;
  }
  append_qwen4_ple_tokens(history, tokens, ple.embedding.preceding_tokens());
  const auto &config = prepared.model->config();
  PreparedQwen4CpuPleLayer(
      config.parallel_residual_streams, ple.dilation, config.rms_norm_epsilon,
      ModelExecutionTensorBinding::input(prepared.input->tensor()),
      ModelExecutionTensorBinding::input(embedding), ple.layer, scratch.scratch,
      *state.ple_convolution, scratch.conditioned)
      .execute(checkpoints ? std::span(checkpoints->ple_convolution) : std::span<float>{});
  return scratch.conditioned;
}

// Prepares common-dense normalized Q/K/V inputs for every member without
// admitting CPU attention or publishing a candidate KV outcome.
PreparedDenseTransformerAttentionRound prepare_dense_transformer_attention(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation) {
  const auto layer = round.prepared.front()->index - 1;
  const auto &parameters = round.prepared.front()->model->layer(layer);
  const auto &config = round.prepared.front()->model->config();
  for (const auto *prepared : round.prepared) {
    if (const auto *qwen4 = prepared->model->qwen4()) {
      const auto &source = qwen4->layers[layer];
      const auto &residual = prepare_qwen4_residual(*prepared, layer, source);
      qwen4_residual_mix(*prepared, residual, source.attention_mix,
                         prepared->workspace->input_norm);
    } else
      rms_norm(*prepared->input, parameters.input_norm_weight,
               prepared->workspace->input_norm, config.rms_norm_epsilon,
               config.one_plus_rms_norm);
  }
  if (config.attention_kind(layer) == TransformerAttentionKind::GatedDelta) {
    prepare_dense_transformer_gated_delta(round, physical_context, observation,
                                          layer);
    return {round, layer};
  }
  if (config.mla_attention) {
    prepare_dense_transformer_mla(round, physical_context, observation, layer);
    return {round, layer};
  }
  execute_dense_transformer_projection(
      round, physical_context, parameters.query_weight,
      [](const auto &prepared) -> const auto & {
        return prepared.workspace->input_norm;
      },
      [](const auto &prepared) -> const auto & {
        return prepared.workspace->raw_gated_query
                   ? *prepared.workspace->raw_gated_query
                   : prepared.workspace->query;
      },
      PhysicalGemmSemantic::AttentionProjection,
      config.attention_head_dimension(layer), observation,
      config.attention_bias ? &parameters.query_bias : nullptr);
  if (config.attention_query_gate) {
    for (const auto *prepared : round.prepared) {
      const auto &raw = *prepared->workspace->raw_gated_query;
      const auto &gate = *prepared->workspace->query_gate;
      const auto width = config.attention_head_dimension(layer);
      const auto heads = config.query_heads(layer);
      for (std::size_t row = 0; row < prepared->rows; ++row)
        for (std::size_t head = 0; head < heads; ++head)
          for (std::size_t d = 0; d < width; ++d) {
            const auto destination = (row * heads + head) * width + d;
            const auto source = (row * heads + head) * width * 2 + d;
            store_cpu_activation(prepared->workspace->query, destination,
                                 load_cpu_activation(raw, source));
            store_cpu_activation(gate, destination,
                                 load_cpu_activation(raw, source + width));
          }
    }
  }
  execute_dense_transformer_projection(
      round, physical_context, parameters.key_weight,
      [](const auto &prepared) -> const auto & {
        return prepared.workspace->input_norm;
      },
      [](const auto &prepared) -> const auto & {
        return prepared.workspace->key;
      },
      PhysicalGemmSemantic::AttentionProjection,
      config.attention_head_dimension(layer), observation,
      config.attention_bias ? &parameters.key_bias : nullptr);
  if (config.value_from_key_projection(layer)) {
    for (const auto *prepared : round.prepared)
      std::memcpy(prepared->workspace->value.tensor().storage()->host_ptr() +
                      prepared->workspace->value.tensor().offset_bytes(),
                  static_cast<const TensorStorage &>(
                      *prepared->workspace->key.tensor().storage())
                          .host_ptr() +
                      prepared->workspace->key.tensor().offset_bytes(),
                  prepared->workspace->value.tensor().desc().byte_size);
  } else {
    execute_dense_transformer_projection(
        round, physical_context, *parameters.value_weight,
        [](const auto &prepared) -> const auto & {
          return prepared.workspace->input_norm;
        },
        [](const auto &prepared) -> const auto & {
          return prepared.workspace->value;
        },
        PhysicalGemmSemantic::AttentionProjection,
        config.attention_head_dimension(layer), observation,
        config.attention_bias ? &parameters.value_bias : nullptr);
  }
  // Q/K head norms consume projected coordinates before RoPE. A key-derived
  // value has already been copied above and must retain its source values.
  // Exact in-place views reuse the selected workspace without private buffers.
  if (config.qk_norm) {
    for (const auto *prepared : round.prepared) {
      auto &w = *prepared->workspace;
      const auto &p = prepared->model->layer(layer);
      CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
          ModelExecutionTensorBinding::input(w.query.tensor()),
          p.query_norm_weight, w.query, config.rms_norm_epsilon,
          config.query_heads(layer),
          config.one_plus_rms_norm ? RmsNormWeightKind::OnePlusWeight
                                   : RmsNormWeightKind::Direct));
      CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
          ModelExecutionTensorBinding::input(w.key.tensor()), p.key_norm_weight,
          w.key, config.rms_norm_epsilon, config.kv_heads(layer),
          config.one_plus_rms_norm ? RmsNormWeightKind::OnePlusWeight
                                   : RmsNormWeightKind::Direct));
    }
  }
  if (config.value_norm) {
    // Normalize V independently of K, including key-derived raw values. The
    // source adapter supplies unit weights for weightless value normalization.
    for (const auto *prepared : round.prepared) {
      auto &w = *prepared->workspace;
      CpuFloat32DensePrimitiveExecutor{}.execute(PreparedCpuFloat32RmsNorm(
          ModelExecutionTensorBinding::input(w.value.tensor()),
          prepared->model->layer(layer).value_norm_weight, w.value,
          config.rms_norm_epsilon, config.kv_heads(layer),
          RmsNormWeightKind::Direct));
    }
  }
  return {round, layer};
}

std::shared_ptr<const PreparedCpuFloat32PagedCachedAttention>
prepare_qwen4_indexed_attention(const PreparedDenseTransformerUnit::Impl &prepared,
                                std::size_t layer) {
  auto &workspace = *prepared.workspace;
  auto &plan = *workspace.qwen4_indexed_attention;
  const auto &indexer = *prepared.model->qwen4()->layers[layer].indexer;
  auto &state = *workspace.qwen4_layer_history->qwen4;
  const auto &config = prepared.model->config();
  const auto first = static_cast<std::size_t>(prepared.positions.front());
  const auto end = first + prepared.rows;
  state.index_keys.resize(checked_mul(end / indexer.group_size, indexer.head_width));
  auto *checkpoints = workspace.verification_checkpoints;
  plan.indexer.execute(
      first, config.resolved_rope_frequencies_for_sequence(end).first(config.rotary_width(layer) / 2),
      config.split_half_rope,
      {state.index_keys, state.index_tail, plan.query, plan.candidates, plan.selected,
       checkpoints ? std::span(checkpoints->index_tail) : std::span<float>{}});
  const auto position_encoded = config.uses_rope.at(layer);
  return std::make_shared<const PreparedCpuFloat32PagedCachedAttention>(
      std::move(plan.authorization), plan.config, prepared.positions,
      ModelExecutionTensorBinding::input(position_encoded
          ? workspace.rotary_query.tensor() : workspace.query.tensor()),
      ModelExecutionTensorBinding::input(position_encoded
          ? workspace.rotary_key.tensor() : workspace.key.tensor()),
      ModelExecutionTensorBinding::input(workspace.value.tensor()), *workspace.paged,
      workspace.context, std::nullopt, std::span<const int>{},
      std::move(plan.selected));
}

// Applies common RoPE policy and settles each exact CPU paged-attention claim,
// leaving service-owned candidate KV commit or discard outside this owner.
DenseTransformerAttentionRoundOutcome execute_dense_transformer_attention(
    PreparedDenseTransformerAttentionRound prepared_attention,
    CpuExecutionProducer &producer,
    std::atomic<std::uint64_t> &next_group_identity,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation) {
  const auto &round = prepared_attention.round;
  const auto layer = prepared_attention.layer;
  for (std::size_t member = 0; member < round.prepared.size(); ++member) {
    const auto *prepared = round.prepared[member];
    const auto &config = prepared->model->config();
    if (prepared->recurrent_step) {
      execute_dense_transformer_gated_delta(*prepared, layer);
      continue;
    }
    if (config.uses_rope.at(layer) && !config.mla_attention) {
      // Q and K consume the same immutable layer frequencies.
      const auto sequence_length =
          static_cast<std::size_t>(*std::max_element(
              prepared->positions.begin(), prepared->positions.end())) +
          1;
      std::vector<float> frequencies(config.rotary_width(layer) / 2);
      for (std::size_t pair = 0; pair < frequencies.size(); ++pair)
        frequencies[pair] =
            rope_frequency(config, pair, layer, sequence_length);
      const auto rotate = [&](const ModelExecutionTensorBinding &source,
                              const ModelExecutionTensorBinding &destination,
                              std::size_t heads) {
        execute_cpu_rotary(
            ModelExecutionTensorBinding::input(source.tensor()), destination,
            {prepared->rows, heads, config.attention_head_dimension(layer),
             config.rotary_width(layer), 0,
             config.rotary_split_half_span
                 ? config.rotary_split_half_span
                 : config.attention_head_dimension(layer)},
            frequencies, config.rope_magnitude, config.split_half_rope,
            prepared->positions);
      };
      rotate(prepared->workspace->query, prepared->workspace->rotary_query,
             config.query_heads(layer));
      rotate(prepared->workspace->key, prepared->workspace->rotary_key,
             config.kv_heads(layer));
    }
    const auto group = CpuExecutionGroupIdentity{
        next_group_identity.fetch_add(1, std::memory_order_relaxed)};
#ifdef VULFORMER_ENABLE_VULKAN
    if (const auto *gpu = prepared->gpu_attention()) {
      if (!physical_context.vulkan_backend || !physical_context.cpu_runtime)
        throw std::invalid_argument(
            "selected CPU dense GPU attention has no physical owner");
      const auto &workspace = *prepared->workspace;
      const auto &parameters = prepared->model->layer(layer);
      const auto mla_query_view = [&](TransformerMlaCpuRegion region,
                                      std::size_t width) {
        const auto &source = workspace.mla->binding(region).tensor();
        return TensorHandle(
            TensorDesc::f32({static_cast<std::int64_t>(prepared->rows),
                             static_cast<std::int64_t>(config.query_heads(layer)),
                             static_cast<std::int64_t>(width)}),
            source.storage(), source.offset_bytes(), source.desc().byte_size);
      };
      const auto attention_backend = physical_context.local_backends
          ? physical_context.local_backends->backend_for_runtime(
                gpu->vulkan_reservation()->runtime()->runtime_identity())
          : std::shared_ptr<TransformerVulkanBackend>{};
      physical_context.vulkan_backend->execute_selected_cpu_dense_gpu_attention(
          attention_backend ? *attention_backend : *physical_context.vulkan_backend,
          round.members[member].serving_operation, layer,
          physical_context.dense_layer_places, prepared->positions, *gpu,
          ModelExecutionTensorBinding::input(
              config.mla_attention
                  ? mla_query_view(TransformerMlaCpuRegion::LatentQuery,
                                   config.mla_attention->projection().latent_width)
                  : config.uses_rope.at(layer) && !config.mla_attention
                  ? workspace.rotary_query.tensor()
                  : workspace.query.tensor()),
          ModelExecutionTensorBinding::input(config.uses_rope.at(layer) &&
                                                     !config.mla_attention
                                                 ? workspace.rotary_key.tensor()
                                                 : workspace.key.tensor()),
          ModelExecutionTensorBinding::input(workspace.value.tensor()),
          ModelExecutionTensorBinding::output(workspace.context.tensor()),
          config.mla_attention
              ? std::optional(ModelExecutionTensorBinding::input(
                    mla_query_view(TransformerMlaCpuRegion::RotaryQuery,
                                   config.mla_attention->rotary_width())))
              : std::nullopt,
          config.attention_sinks
              ? std::optional(ModelExecutionTensorBinding::input(
                    parameters.attention_sinks.tensor()))
              : std::nullopt,
          physical_context.cpu_runtime, producer, group);
    } else
#endif
    {
      auto submission = CpuPagedCachedAttentionRunnableSubmission::prepare(
          group, prepared->workspace->qwen4_indexed_attention
                     ? prepare_qwen4_indexed_attention(*prepared, layer)
                     : prepared->cpu_attention());
      observation.attention_tiles += submission.tile_count();
      auto publication = submission.take_publication();
      const auto completion =
          admit_and_wait_cpu_provider(producer, submission.group());
      if (cpu_planned_admission_failed(completion.admission))
        throw std::runtime_error(
            "dense Transformer attention admission failed");
      require_paged_attention_completion(completion.completion);
      publication.publish_and_acknowledge(producer, completion.record);
    }
    ++observation.m17_settled_groups;
    ++observation.attention_reductions;
    if (!config.mla_attention) {
      const auto context_elements =
          prepared->rows * config.attention_output_width(layer);
      store_cpu_activation_range(
          prepared->workspace->merged, 0,
          {read(prepared->workspace->context), context_elements});
      if (config.attention_query_gate)
        for (std::size_t index = 0; index < context_elements; ++index)
          store_cpu_activation(
              prepared->workspace->merged, index,
              load_cpu_activation(prepared->workspace->merged, index) *
                  cpu_float32_sigmoid(load_cpu_activation(
                      *prepared->workspace->query_gate, index)));
    }
  }
  return {round, layer};
}

// Projects acknowledged attention outputs and prepares the normalized
// common-dense FFN inputs for the complete round.
PreparedDenseTransformerFfnRound prepare_dense_transformer_ffn(
    DenseTransformerAttentionRoundOutcome attention,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation) {
  const auto &round = attention.round;
  const auto layer = attention.layer;
  const auto &parameters = round.prepared.front()->model->layer(layer);
  if (round.prepared.front()->model->config().mla_attention)
    expand_dense_transformer_mla(round, physical_context, observation, layer);
  execute_dense_transformer_projection(
      round, physical_context, parameters.output_weight,
      [](const auto &prepared) -> const auto & {
        return prepared.workspace->merged;
      },
      [](const auto &prepared) -> const auto & {
        return prepared.workspace->projected;
      },
      PhysicalGemmSemantic::AttentionProjection, 1, observation,
      round.prepared.front()->model->config().output_bias &&
              !parameters.gated_delta
          ? &parameters.output_bias
          : nullptr);
  for (const auto *prepared : round.prepared) {
    const auto &config = prepared->model->config();
    const auto &weights = prepared->model->layer(layer);
    if (const auto *qwen4 = prepared->model->qwen4()) {
      const auto &workspace = *prepared->workspace;
      const auto &residual = workspace.qwen4_ple
          ? workspace.qwen4_ple->conditioned : *prepared->input;
      apply_qwen4_cpu_residual_injection(
          qwen4->streams, ModelExecutionTensorBinding::input(residual.tensor()),
          ModelExecutionTensorBinding::input(workspace.projected.tensor()),
          ModelExecutionTensorBinding::input(prepared->qwen4_mix->injection->tensor()),
          workspace.attention_residual);
      qwen4_residual_mix(*prepared, workspace.attention_residual,
                         qwen4->layers[layer].feed_forward_mix, workspace.ffn_norm);
      continue;
    }
    if (config.post_attention_norm_before_residual) {
      rms_norm(prepared->workspace->projected,
               weights.post_attention_norm_weight,
               prepared->workspace->projected, config.rms_norm_epsilon,
               config.one_plus_rms_norm);
      add(*prepared->input, prepared->workspace->projected,
          prepared->workspace->attention_residual);
    } else {
      add(*prepared->input, prepared->workspace->projected,
          prepared->workspace->attention_residual);
    }
    rms_norm(prepared->workspace->attention_residual,
             config.pre_feedforward_norm ? weights.pre_feedforward_norm_weight
                                         : weights.post_attention_norm_weight,
             prepared->workspace->ffn_norm, config.rms_norm_epsilon,
             config.one_plus_rms_norm);
  }
  return {round, layer};
}

// A projection bias is a retained immutable subrange of the model parameter.
// No expert weight or bias payload is expanded or joined by this lowerer.
std::optional<ModelExecutionTensorBinding>
expert_bias(const ModelExecutionTensorBinding &source, std::size_t offset,
            std::size_t width) {
  if (!source.tensor().is_valid())
    return std::nullopt;
  auto desc = TensorDesc::f32({static_cast<std::int64_t>(width)});
  return ModelExecutionTensorBinding::parameter(TensorHandle(
      desc, source.tensor().storage(),
      source.tensor().offset_bytes() + offset * sizeof(float), desc.byte_size));
}

std::span<float> routed_values(const ModelExecutionTensorBinding &binding) {
  if (binding.tensor().desc().dtype != TensorDType::Float32)
    throw std::invalid_argument("CPU routed Float32 bank dtype mismatch");
  return {reinterpret_cast<float *>(binding.tensor().storage()->host_ptr() +
                                    binding.tensor().offset_bytes()),
          binding.tensor().desc().element_count};
}

// Publishes a completed expert bank into its request-local numerical order.
// Slot-ordered consumers retain selected-storage bits until every slot exists;
// ID-ordered consumers can retire this bank immediately after its F32 merge.
void settle_dense_cpu_expert_contributions(
    CpuRoutedWorkspace &workspace, const TransformerExecutionConfig &config) {
  using Region = CpuRoutedRegion;
  const auto hidden = config.hidden_width;
  const auto selected = config.active_expert_count;
  const auto &output = workspace.binding(Region::ExpertOutput);
  const auto weights = routed_values(workspace.binding(Region::Weights));
  auto merged = routed_values(workspace.binding(Region::Merged));
  for (std::size_t index = 0; index < workspace.selected_rows.size(); ++index) {
    const auto row = workspace.selected_rows[index];
    const auto choice = row * selected + workspace.selected_slots[index];
    if (config.cpu_expert_contribution_order ==
        CpuExpertContributionOrder::SelectedSlot) {
      copy_cpu_activation_range(
          output, index * hidden,
          workspace.binding(Region::SelectedContributions), choice * hidden,
          hidden);
    } else {
      const auto weight = weights[choice];
      for (std::size_t column = 0; column < hidden; ++column)
        accumulate_cpu_expert_contribution(
            load_cpu_activation(output, index * hidden + column), weight,
            merged[row * hidden + column]);
    }
  }
}

// Merges the complete selected-slot inventory in the established HF CPU order.
// Weights multiply first and the accumulator stays F32 until the final residual
// store. Expert-ID consumers have already merged and need no retained bank.
void merge_dense_cpu_selected_contributions(
    CpuRoutedWorkspace &workspace, std::size_t rows,
    const TransformerExecutionConfig &config) {
  if (config.cpu_expert_contribution_order !=
      CpuExpertContributionOrder::SelectedSlot)
    return;
  using Region = CpuRoutedRegion;
  const auto hidden = config.hidden_width;
  const auto selected = config.active_expert_count;
  const auto &contributions = workspace.binding(Region::SelectedContributions);
  const auto weights = routed_values(workspace.binding(Region::Weights));
  auto merged = routed_values(workspace.binding(Region::Merged));
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t slot = 0; slot < selected; ++slot)
      for (std::size_t column = 0; column < hidden; ++column) {
        const auto choice = row * selected + slot;
        accumulate_cpu_expert_contribution(
            weights[choice],
            load_cpu_activation(contributions, choice * hidden + column),
            merged[row * hidden + column]);
      }
}

// The common physical batcher owns every packed dot product. This composition
// only selects/gathers rows, supplies existing gate/up/down bindings and merges
// acknowledged contributions in the profile's existing CPU order. A selected
// expert can occur at most once per logical row, so each expert bank needs at
// most R rows.
void execute_dense_transformer_routed_ffn(
    const PreparedDenseTransformerFfnRound &ffn,
    DenseTransformerPhysicalExecutionContext &context,
    DenseTransformerPhysicalObservation &observation) {
  const auto &round = ffn.round;
  const auto &model = *round.prepared.front()->model;
  const auto &config = model.config();
  const auto &parameters = model.layer(ffn.layer);
  const auto experts =
      model.packed_expert_authority()
          ? model.packed_expert_authority()->expert_layer(ffn.layer)
          : TransformerPackedExpertLayerView{};
  const bool scalar_experts = !model.packed_expert_authority();
  const auto hidden = config.hidden_width;
  const auto intermediate = config.intermediate_width;
  const auto selected = config.active_expert_count;
  using Region = CpuRoutedRegion;
  const bool normalized_routing =
      config.routing_transform ==
      TransformerRoutingTransform::NormalizedResidualWithScales;
  if (normalized_routing)
    for (const auto *work : round.prepared) {
      // Dense down is complete. Reuse the dead attention projection for router
      // input, and the consumed dense input for expert normalization. Every
      // normalization/scaling boundary still stores the selected dtype.
      rms_norm(work->workspace->down, parameters.post_feedforward_norm_weight,
               work->workspace->down, config.rms_norm_epsilon,
               config.one_plus_rms_norm);
      prepare_cpu_normalized_router_input(
          work->workspace->attention_residual, parameters.router_scale,
          work->workspace->projected, work->workspace->projected,
          config.rms_norm_epsilon);
      rms_norm(work->workspace->attention_residual,
               parameters.expert_pre_norm_weight, work->workspace->ffn_norm,
               config.rms_norm_epsilon, config.one_plus_rms_norm);
    }
  execute_dense_transformer_projection(
      round, context, TransformerWeightParameter(parameters.router_weight),
      [normalized_routing](const auto &work) -> const auto & {
        return normalized_routing ? work.workspace->projected
                                  : work.workspace->ffn_norm;
      },
      [](const auto &work) -> const auto & {
        return work.workspace->routed->binding(Region::Router);
      },
      PhysicalGemmSemantic::FfnProjection, 1, observation,
      config.routed_bias ? &parameters.router_bias : nullptr);
  for (const auto *work : round.prepared) {
    auto &workspace = *work->workspace->routed;
    const auto &logits = workspace.binding(Region::Router);
    const auto probabilities =
        routed_values(workspace.binding(Region::Probabilities));
    const auto weights = routed_values(workspace.binding(Region::Weights));
    for (std::size_t row = 0; row < work->rows; ++row) {
      load_cpu_activation_range(logits, row * config.expert_count,
                                probabilities);
      const auto ids =
          std::span(workspace.selected_ids).subspan(row * selected, selected);
      const auto selected_weights = weights.subspan(row * selected, selected);
      if (config.cpu_softmax_selected_logits) {
        select_cpu_topk_logit_softmax(probabilities, 1, config.expert_count,
                                      selected, ids, selected_weights);
        for (auto &weight : selected_weights)
          weight *= config.routed_scaling_factor;
      } else {
        select_cpu_softmax_experts(
            probabilities, workspace.expert_order, ids, selected_weights,
            config.normalize_topk_probabilities, config.routed_scaling_factor);
      }
      if (normalized_routing)
        for (std::size_t slot = 0; slot < selected; ++slot) {
          const auto choice = row * selected + slot;
          weights[choice] *= load_cpu_activation(
              parameters.router_expert_scale, workspace.selected_ids[choice]);
        }
    }
    auto merged = routed_values(workspace.binding(Region::Merged));
    std::fill(merged.begin(), merged.end(), 0.0f);
  }

  for (std::size_t expert = 0; expert < config.expert_count; ++expert) {
    std::vector<DenseTransformerPhysicalMember> members;
    members.reserve(round.members.size());
    for (std::size_t index = 0; index < round.prepared.size(); ++index) {
      const auto &work = *round.prepared[index];
      auto &workspace = *work.workspace->routed;
      workspace.selected_rows.clear();
      workspace.selected_slots.clear();
      const auto &input = workspace.binding(Region::Input);
      for (std::size_t row = 0; row < work.rows; ++row)
        for (std::size_t slot = 0; slot < selected; ++slot)
          if (workspace.selected_ids[row * selected + slot] == expert) {
            const auto packed_row = workspace.selected_rows.size();
            workspace.selected_rows.push_back(row);
            workspace.selected_slots.push_back(slot);
            copy_cpu_activation_range(work.workspace->ffn_norm, row * hidden,
                                      input, packed_row * hidden, hidden);
          }
      if (!workspace.selected_rows.empty())
        members.push_back(round.members[index]);
    }
    if (members.empty())
      continue;
    const auto project =
        [&](const auto &weight, Region input, Region output,
            const std::optional<ModelExecutionTensorBinding> &bias) {
          std::vector<ModelExecutionTensorBinding> inputs, outputs;
          inputs.reserve(members.size());
          outputs.reserve(members.size());
          for (const auto &member : members) {
            auto &workspace =
                *member.prepared->physical_work().workspace->routed;
            const auto rows = workspace.selected_rows.size();
            inputs.push_back(workspace.prefix(input, rows, true));
            outputs.push_back(workspace.prefix(output, rows, false));
          }
          execute_physical_projection(
              context, members, inputs, weight, outputs,
              PhysicalGemmSemantic::FfnProjection, 1, observation,
              bias ? &*bias : nullptr,
              config.cpu_expert_bias_initial_accumulator);
        };
    // Fused interleaved sources project once into the shared 2I bank. Split
    // and noninterleaved planes use its disjoint aliases without repacking.
    if (experts.gate_up_interleaved) {
      const auto bias =
          expert_bias(parameters.packed_gate_up_bias, expert * 2 * intermediate,
                      2 * intermediate);
      if (!experts.mlp1.empty())
        project(experts.mlp1[expert], Region::Input, Region::GateUp, bias);
      else
        project(experts.gguf_mlp1[expert], Region::Input, Region::GateUp, bias);
    } else {
      const auto gate_up = scalar_experts
                               ? TransformerWeightParameter(
                                     bind_transformer_float32_expert_plane(
                                         parameters.routed_gate_weight, expert))
                               : experts.gguf_mlp1[expert];
      const bool split = scalar_experts || !experts.gguf_up.empty();
      const auto gate = split ? gate_up : gate_up.row_subrange(0, intermediate);
      const auto up =
          scalar_experts ? TransformerWeightParameter(
                               bind_transformer_float32_expert_plane(
                                   parameters.routed_up_weight, expert))
          : split ? experts.gguf_up[expert]
                  : gate_up.row_subrange(intermediate, intermediate);
      project(gate, Region::Input, Region::Gate,
              scalar_experts
                  ? expert_bias(parameters.gate_bias, expert * intermediate,
                                intermediate)
                  : expert_bias(parameters.packed_gate_up_bias,
                                expert * 2 * intermediate, intermediate));
      project(up, Region::Input, Region::Up,
              scalar_experts
                  ? expert_bias(parameters.up_bias, expert * intermediate,
                                intermediate)
                  : expert_bias(parameters.packed_gate_up_bias,
                                expert * 2 * intermediate + intermediate,
                                intermediate));
    }
    for (const auto &member : members) {
      auto &workspace = *member.prepared->physical_work().workspace->routed;
      const auto rows = workspace.selected_rows.size();
      if (experts.gate_up_interleaved) {
        // The admitted source retains routed intermediates in F32. There is
        // no activated-gate trace consumer, so this path owns only the product.
        apply_cpu_float32_clipped_swiglu(
            routed_values(workspace.prefix(Region::GateUp, rows, true)), rows,
            intermediate, 1.702f, config.routed_activation_limit, {},
            routed_values(workspace.prefix(Region::Product, rows, false)));
      } else {
        const auto activation =
            config.routed_activation ==
                    TransformerRoutedActivation::ClippedSwiGlu
                ? CpuGatedActivationKind::ClippedSwiGlu
            : config.routed_activation ==
                    TransformerRoutedActivation::GeluMultiply
                ? CpuGatedActivationKind::GeluPytorchTanh
                : CpuGatedActivationKind::Silu;
        CpuFloat32DensePrimitiveExecutor{}.execute(
            PreparedCpuFloat32GatedMultiply(
                workspace.prefix(Region::Gate, rows, true),
                workspace.prefix(Region::Up, rows, true),
                workspace.prefix(Region::Product, rows, false), activation,
                1.702f, config.routed_activation_limit));
      }
    }
    const auto down_bias = expert_bias(
        scalar_experts ? parameters.down_bias : parameters.packed_down_bias,
        expert * hidden, hidden);
    if (!experts.mlp2.empty())
      project(experts.mlp2[expert], Region::Product, Region::ExpertOutput,
              down_bias);
    else {
      const auto down = scalar_experts
                            ? TransformerWeightParameter(
                                  bind_transformer_float32_expert_plane(
                                      parameters.routed_down_weight, expert))
                            : experts.gguf_mlp2[expert];
      project(down, Region::Product, Region::ExpertOutput, down_bias);
    }
    for (const auto &member : members) {
      auto &workspace = *member.prepared->physical_work().workspace->routed;
      settle_dense_cpu_expert_contributions(workspace, config);
      // Count delivered expert rows after their projection acknowledges. This
      // is common CPU route attribution, not a predicted top-k or family count.
      observation.cpu_routed_rows += workspace.selected_rows.size();
    }
  }
  for (const auto *work : round.prepared)
    merge_dense_cpu_selected_contributions(*work->workspace->routed, work->rows,
                                           config);
  if (config.shared_expert_gate &&
      config.combines_dense_and_routed_experts(ffn.layer)) {
    const auto &source = parameters.shared_expert_gate_weight.tensor();
    const auto scalar_weight =
        ModelExecutionTensorBinding::parameter(TensorHandle(
            TensorDesc::f32({1, static_cast<std::int64_t>(hidden)}),
            source.storage(), source.offset_bytes(), source.desc().byte_size));
    execute_dense_transformer_projection(
        round, context, TransformerWeightParameter(scalar_weight),
        [](const auto &work) -> const auto & {
          return work.workspace->ffn_norm;
        },
        [](const auto &work) -> const auto & {
          return work.workspace->routed->binding(Region::SharedGate);
        },
        PhysicalGemmSemantic::FfnProjection, 1, observation);
    for (const auto *work : round.prepared)
      CpuFloat32DensePrimitiveExecutor{}.execute(
          PreparedCpuFloat32RowSigmoidMultiply(
              ModelExecutionTensorBinding::input(
                  work->workspace->down.tensor()),
              ModelExecutionTensorBinding::input(
                  work->workspace->routed->binding(Region::SharedGate)
                      .tensor()),
              work->workspace->down));
  }
  if (config.has_dense_feed_forward(ffn.layer))
    for (const auto *work : round.prepared) {
      const auto &merged = work->workspace->routed->binding(Region::Merged);
      // Routing has consumed projected. The same hidden-width bank now holds
      // the branch sum and, for normalized routing, its final hybrid norm.
      if (normalized_routing) {
        rms_norm(merged, parameters.expert_post_norm_weight,
                 work->workspace->projected, config.rms_norm_epsilon,
                 config.one_plus_rms_norm);
        // Residual-add keeps its existing disjoint-output contract. Expert
        // input is now dead and can hold the sum until hybrid normalization.
        add(work->workspace->down, work->workspace->projected,
            work->workspace->ffn_norm);
        rms_norm(work->workspace->ffn_norm, parameters.hybrid_post_norm_weight,
                 work->workspace->projected, config.rms_norm_epsilon,
                 config.one_plus_rms_norm);
      } else {
        add(work->workspace->down, merged, work->workspace->projected);
      }
    }
}

// Executes the common SiLU-gated projections in their existing numerical order
// and returns a round ready for its final residual association.
DenseTransformerFfnRoundOutcome execute_dense_transformer_ffn(
    PreparedDenseTransformerFfnRound prepared_ffn,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation) {
  const auto &round = prepared_ffn.round;
  const auto &parameters =
      round.prepared.front()->model->layer(prepared_ffn.layer);
  const auto &config = round.prepared.front()->model->config();
  if (config.has_dense_feed_forward(prepared_ffn.layer)) {
    execute_dense_transformer_projection(
        round, physical_context, parameters.gate_weight,
        [](const auto &prepared) -> const auto & {
          return prepared.workspace->ffn_norm;
        },
        [](const auto &prepared) -> const auto & {
          return prepared.workspace->gate;
        },
        PhysicalGemmSemantic::FfnProjection, 1, observation);
    execute_dense_transformer_projection(
        round, physical_context, parameters.up_weight,
        [](const auto &prepared) -> const auto & {
          return prepared.workspace->ffn_norm;
        },
        [](const auto &prepared) -> const auto & {
          return prepared.workspace->up;
        },
        PhysicalGemmSemantic::FfnProjection, 1, observation);
    for (const auto *prepared : round.prepared)
      CpuFloat32DensePrimitiveExecutor{}.execute(
          PreparedCpuFloat32GatedMultiply(
              ModelExecutionTensorBinding::input(
                  prepared->workspace->gate.tensor()),
              ModelExecutionTensorBinding::input(
                  prepared->workspace->up.tensor()),
              prepared->workspace->product,
              config.gelu_activation ? CpuGatedActivationKind::GeluPytorchTanh
                                     : CpuGatedActivationKind::Silu));
    execute_dense_transformer_projection(
        round, physical_context, parameters.down_weight,
        [](const auto &prepared) -> const auto & {
          return prepared.workspace->product;
        },
        [](const auto &prepared) -> const auto & {
          return prepared.workspace->down;
        },
        PhysicalGemmSemantic::FfnProjection, 1, observation);
  }
  if (config.has_routed_experts(prepared_ffn.layer))
    execute_dense_transformer_routed_ffn(prepared_ffn, physical_context,
                                         observation);
  return {round};
}

// Applies the final residual and produces results in serving-member order;
// service completion and KV publication remain caller-owned.
void finalize_dense_transformer_layer(
    DenseTransformerFfnRoundOutcome ffn,
    std::vector<DenseTransformerUnitResult> &results) {
  for (const auto *prepared : ffn.round.prepared) {
    const auto &config = prepared->model->config();
    const auto &ffn_output =
        !config.has_routed_experts(prepared->index - 1)
            ? prepared->workspace->down
        : config.has_dense_feed_forward(prepared->index - 1)
            ? prepared->workspace->projected
            : prepared->workspace->routed->binding(CpuRoutedRegion::Merged);
    if (const auto *qwen4 = prepared->model->qwen4()) {
      const auto &workspace = *prepared->workspace;
      apply_qwen4_cpu_residual_injection(
          qwen4->streams, ModelExecutionTensorBinding::input(workspace.attention_residual.tensor()),
          ModelExecutionTensorBinding::input(ffn_output.tensor()),
          ModelExecutionTensorBinding::input(prepared->qwen4_mix->injection->tensor()), workspace.output);
      results.push_back({workspace.output.tensor()});
      continue;
    }
    const auto &residual_output =
        prepared->workspace->ple
            ? prepared->workspace->ple->binding(CpuPleRegion::BeforeTail)
            : prepared->workspace->output;
    const auto &parameters = prepared->model->layer(prepared->index - 1);
    const auto finish_residual =
        [&](const ModelExecutionTensorBinding &ffn_value) {
          if (config.layer_output_scalar && !prepared->workspace->cpu_ple) {
            // Hybrid source semantics retain the residual before the scalar;
            // preserve that extra selected-storage rounding boundary.
            const bool stored_residual =
                config.routing_transform ==
                TransformerRoutingTransform::NormalizedResidualWithScales;
            if (stored_residual)
              add(prepared->workspace->attention_residual, ffn_value,
                  residual_output);
            const auto scalar = load_cpu_activation(parameters.layer_scalar, 0);
            for (std::size_t index = 0;
                 index < prepared->rows * config.hidden_width; ++index)
              if (stored_residual)
                store_cpu_activation(
                    residual_output, index,
                    load_cpu_activation(residual_output, index) * scalar);
              else
                store_cpu_activation_scaled_sum(
                    residual_output, index,
                    prepared->workspace->attention_residual, index, ffn_value,
                    index, scalar);
          } else {
            add(prepared->workspace->attention_residual, ffn_value,
                residual_output);
          }
        };
    if (config.post_feedforward_norm &&
        config.routing_transform !=
            TransformerRoutingTransform::NormalizedResidualWithScales) {
      rms_norm(ffn_output,
               prepared->model->layer(prepared->index - 1)
                   .post_feedforward_norm_weight,
               prepared->workspace->projected, config.rms_norm_epsilon,
               config.one_plus_rms_norm);
      finish_residual(prepared->workspace->projected);
    } else {
      finish_residual(ffn_output);
    }
    if (prepared->workspace->cpu_ple)
      CpuFloat32Gemma4PleExecutor{}.execute(*prepared->workspace->cpu_ple);
    results.push_back({prepared->workspace->output.tensor()});
  }
}

} // namespace

// Prepares future host bindings under the current round's submitted GPU work.
// The unit-round entry below owns validation and execution; both leave service
// settlement and publication with the caller.
void prepare_dense_transformer_ahead_inputs(
    std::span<const DenseTransformerPhysicalMember> members,
    DenseTransformerPhysicalObservation &observation) {
#ifdef VULFORMER_ENABLE_VULKAN
  for (const auto &member : members) {
    if (!member.request_owned_prefill && member.prepared &&
        member.prepared->unit_index() == 1 &&
        member.prepared->physical_work().reusable_gpu_workspace)
      for (const auto &unit : member.evaluation_units)
        unit->prepare_next_gpu_attention_tasks();
    const auto &ahead = member.ahead_input;
    if (!ahead || !ahead->layer_binding_preparation_pending())
      continue;
    const auto trace = [&](const char *stage) {
      if (member.trace_detail)
        emit_diagnostic_printf(
        "PREF stage=ahead_gpu_workspace_%s steady_ns=%llu "
                     "native=%llu token_begin=%d token_count=%zu\n",
                     stage,
                     static_cast<unsigned long long>(
                         execution_diagnostic_now_nanoseconds()),
                     static_cast<unsigned long long>(
                         member.serving_operation.request.value),
                     ahead->logical_positions().front(), ahead->tokens().size());
    };
    trace("begin");
    observation.ahead_prefill_host_bindings_prepared +=
        ahead->prepare_pending_layer_bindings();
    trace("end");
  }
#endif
}

void execute_dense_transformer_unit_round(
    CpuExecutionProducer *producer,
    std::atomic<std::uint64_t> &next_group_identity,
    std::span<const DenseTransformerPhysicalMember> members,
    DenseTransformerPhysicalExecutionContext &physical_context,
    DenseTransformerPhysicalObservation &observation,
    std::vector<DenseTransformerUnitResult> &results) {
  const auto round =
      validate_dense_transformer_round(members, physical_context);
#ifdef VULFORMER_ENABLE_VULKAN
  if (round.kind == PreparedDenseTransformerUnitKind::Layer)
    for (std::size_t index = 0; index < round.members.size(); ++index) {
      const auto &member = round.members[index];
      if (!member.request_owned_prefill)
        continue;
      const auto &operation = member.serving_operation;
      if (operation.job_kind != ServingJobKind::PrefillChunk ||
          operation.unit_identity.unit_index != round.prepared[index]->index ||
          operation.token_count <= 0 ||
          static_cast<std::size_t>(operation.token_count) !=
              round.prepared[index]->rows)
        process_fatal_invariant("request-owned prefill physical identity");
      observation.request_owned_prefill_layer_rows +=
          round.prepared[index]->rows;
    }
#endif
  results.clear();
  if (round.prepared.size() > results.capacity())
    throw std::length_error("dense Transformer result storage is insufficient");
  if (round.kind == PreparedDenseTransformerUnitKind::Finalization) {
#ifdef VULFORMER_ENABLE_VULKAN
    for (const auto &member : round.members)
      if (member.qwen4_pre_head_output.is_valid()) {
        if (!physical_context.vulkan_backend)
          process_fatal_invariant("Qwen 4 feedback has no Vulkan finalization owner");
        physical_context.vulkan_backend->copy_qwen4_pre_head_residual(
            member.serving_operation, member.qwen4_pre_head_output);
      }
#endif
    const auto logits_members = static_cast<std::size_t>(std::count_if(
        round.prepared.begin(), round.prepared.end(),
        [](const auto *prepared) { return prepared->produces_logits(); }));
    const auto hidden_members = static_cast<std::size_t>(std::count_if(
        round.prepared.begin(), round.prepared.end(), [](const auto *prepared) {
          return prepared->output_demand == DenseTransformerOutputDemand::NormalizedHiddenStates;
        }));
    if (logits_members != round.prepared.size() &&
        hidden_members != round.prepared.size()) {
      observation.suppressed_finalization_members +=
          static_cast<std::size_t>(std::count_if(round.prepared.begin(),
              round.prepared.end(), [](const auto *prepared) {
                return !prepared->produces_output();
              }));
      observation.mixed_output_finalization_rounds += logits_members != 0;
#ifdef VULFORMER_ENABLE_VULKAN
      if (logits_members && hidden_members && physical_context.gpu_completion)
        throw std::invalid_argument("one asynchronous finalization round requires one numerical head");
#endif
      std::vector<DenseTransformerPhysicalMember> selected;
      std::vector<DenseTransformerUnitResult> selected_results;
      selected.reserve(logits_members);
      selected_results.reserve(logits_members);
      for (std::size_t index = 0; index < round.prepared.size(); ++index)
        if (round.prepared[index]->produces_logits()) {
          selected.push_back(round.members[index]);
#ifdef VULFORMER_ENABLE_VULKAN
          selected.back().qwen4_pre_head_output = {};
#endif
        }
      if (!selected.empty())
        execute_dense_transformer_unit_round(
            producer, next_group_identity, selected, physical_context,
            observation, selected_results);
      std::vector<DenseTransformerPhysicalMember> hidden_selected;
      std::vector<DenseTransformerUnitResult> hidden_results;
      hidden_selected.reserve(hidden_members);
      hidden_results.reserve(hidden_members);
      for (std::size_t index = 0; index < round.prepared.size(); ++index)
        if (round.prepared[index]->output_demand ==
            DenseTransformerOutputDemand::NormalizedHiddenStates) {
          hidden_selected.push_back(round.members[index]);
#ifdef VULFORMER_ENABLE_VULKAN
          hidden_selected.back().qwen4_pre_head_output = {};
#endif
        }
      if (!hidden_selected.empty())
        execute_dense_transformer_unit_round(producer, next_group_identity,
            hidden_selected, physical_context, observation, hidden_results);
      std::size_t produced_index = 0, hidden_index = 0;
      for (std::size_t index = 0; index < round.prepared.size(); ++index) {
        const auto *prepared = round.prepared[index];
        if (prepared->produces_logits())
          results.push_back(std::move(selected_results.at(produced_index++)));
        else if (prepared->output_demand == DenseTransformerOutputDemand::NormalizedHiddenStates) {
          results.push_back(std::move(hidden_results.at(hidden_index++)));
        } else {
#ifdef VULFORMER_ENABLE_VULKAN
          // A feedback-only epilogue imported the residual. Other suppressed
          // epilogues retire the last layer's actual owner.
          auto terminal_backend = physical_context.vulkan_backend;
          if (physical_context.local_backends &&
              !round.members[index].qwen4_pre_head_output.is_valid())
            terminal_backend = physical_context.local_backends->backend_for_unit(
                prepared->index - 1).get();
          if (terminal_backend)
            terminal_backend->complete_output_free_prefill(
                round.members[index].serving_operation);
#endif
          results.push_back({prepared->result->tensor()});
        }
      }
      return;
    }
  }
  bool selected_cpu_layer = false;
  if (!physical_context.dense_layer_places.empty()) {
    const auto layer_count =
        round.prepared.front()->model->config().layer_count;
    if (physical_context.dense_layer_places.size() != layer_count)
      throw std::invalid_argument("dense weight provider count differs");
    if (round.kind == PreparedDenseTransformerUnitKind::Layer) {
      const auto unit_index = round.prepared.front()->index;
      if (!unit_index || unit_index > layer_count ||
          std::any_of(round.prepared.begin(), round.prepared.end(),
                      [&](const auto *prepared) {
                        return prepared->index != unit_index;
                      }))
        throw std::invalid_argument("selected dense layer round differs");
      selected_cpu_layer =
          physical_context.dense_layer_places[unit_index - 1] ==
          FixedWeightPlace::Cpu;
      if (selected_cpu_layer &&
          std::any_of(round.prepared.begin(), round.prepared.end(),
                      [](const auto *prepared) {
                        // Recurrent layers own convolution/delta state, not a
                        // paged-attention provider, including fixed CPU layers.
                        if (prepared->model->config().attention_kind(prepared->index - 1) ==
                            TransformerAttentionKind::GatedDelta)
                          return false;
                        const auto *cpu = std::get_if<std::shared_ptr<
                            const PreparedCpuFloat32PagedCachedAttention>>(
                            &prepared->attention_plan);
                        bool has_gpu_attention = false;
#ifdef VULFORMER_ENABLE_VULKAN
                        has_gpu_attention =
                            prepared->gpu_attention() != nullptr;
#endif
                        return (!cpu || !*cpu) && !has_gpu_attention;
                      }))
        throw std::invalid_argument(
            "selected CPU dense layer needs one attention provider");
    }
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (physical_context.vulkan_backend && !selected_cpu_layer) {
    execute_dense_transformer_vulkan_round(
        round, physical_context, next_group_identity, observation, results);
    return;
  }
#endif
  if (round.kind == PreparedDenseTransformerUnitKind::Embedding) {
    execute_dense_transformer_embedding(round, results);
    return;
  }
  if (!producer || !*producer || !physical_context.batcher)
    throw std::invalid_argument(
        "dense Transformer compute unit has no CPU producer");
  if (round.kind == PreparedDenseTransformerUnitKind::Finalization) {
    execute_dense_transformer_finalization(round, physical_context, observation,
                                           results);
    return;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  const auto selected_layer = round.prepared.front()->index - 1;
  const bool enter_cpu_region =
      selected_cpu_layer && physical_context.vulkan_backend &&
      !physical_context.local_multi_device_boundaries &&
      (selected_layer == 0 ||
       physical_context.dense_layer_places[selected_layer - 1] ==
           FixedWeightPlace::Gpu);
  if (enter_cpu_region)
    for (std::size_t index = 0; index < round.prepared.size(); ++index) {
      const auto *input = round.prepared[index]->input;
      if (!input)
        throw std::invalid_argument("selected CPU dense input is absent");
      physical_context.vulkan_backend->download_selected_dense_activation(
          round.members[index].serving_operation,
          physical_context.dense_layer_places,
          ModelExecutionTensorBinding::output(input->tensor()));
    }
#endif
  auto attention =
      prepare_dense_transformer_attention(round, physical_context, observation);
  auto attention_outcome = execute_dense_transformer_attention(
      attention, *producer, next_group_identity, physical_context, observation);
  auto ffn = prepare_dense_transformer_ffn(attention_outcome, physical_context,
                                           observation);
  finalize_dense_transformer_layer(
      execute_dense_transformer_ffn(ffn, physical_context, observation),
      results);
#ifdef VULFORMER_ENABLE_VULKAN
  const bool exit_cpu_region =
      selected_cpu_layer && physical_context.vulkan_backend &&
      !physical_context.local_multi_device_boundaries &&
      (selected_layer + 1 == physical_context.dense_layer_places.size() ||
       physical_context.dense_layer_places[selected_layer + 1] ==
           FixedWeightPlace::Gpu);
  if (exit_cpu_region)
    for (std::size_t index = 0; index < round.prepared.size(); ++index)
      physical_context.vulkan_backend->upload_selected_dense_activation(
          round.members[index].serving_operation,
          physical_context.dense_layer_places,
          ModelExecutionTensorBinding::input(results[index].output));
#endif
}

#ifdef VULFORMER_ENABLE_VULKAN
namespace {

std::size_t selected_expert_add(std::size_t left, std::size_t right,
                                const char *message) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

std::size_t selected_expert_multiply(std::size_t left, std::size_t right,
                                     const char *message) {
  const auto result = checked::try_multiply(left, right);
  if (!result)
    throw std::overflow_error(message);
  return result.value();
}

struct SelectedCpuExpertRound {
  std::span<const DenseTransformerPhysicalMember> members;
  DenseTransformerPhysicalExecutionContext *context = nullptr;
  DenseTransformerPhysicalObservation *observation = nullptr;
  const LocalExecutableVulkanBackendGroup *local_backends = nullptr;

  static bool executes_on_gpu(void *opaque, std::size_t layer,
                              std::size_t expert) {
    const auto &round = *static_cast<SelectedCpuExpertRound *>(opaque);
    if (!round.local_backends)
      return false;
    const auto destination = round.local_backends->device_for_expert(layer, expert);
    return round.local_backends->assignment()
               .inventory()
               .device(destination)
               .kind == LocalDeviceKind::Vulkan;
  }

  static void execute_remote(
      SelectedCpuExpertRound &round, LocalDeviceHandle destination,
      std::size_t layer, std::size_t expert,
      std::span<const TransformerVulkanPackedExpertBatchMember> selected) {
    if (selected.empty())
      throw std::invalid_argument("local routed GPU expert has no rows");
    const auto &model = *round.members.front().prepared->physical_work().model;
    const auto &config = model.config();
    const auto source = model.packed_expert_authority();
    if (!source)
      throw std::invalid_argument(
          "local routed GPU expert needs a packed provider");
    auto backend = round.local_backends->entry(destination).backend;
    const auto intermediate = config.intermediate_width;
    const auto hidden = config.hidden_width;
    const auto expert_sources = source->expert_layer(layer);
    const bool separate_up = !expert_sources.gguf_up.empty();
    const bool scalar_expert =
        expert < expert_sources.gguf_mlp1.size() &&
        !expert_sources.gguf_mlp1[expert].is_packed();
    const auto &parameters = model.layer(layer);
    if (separate_up) {
      const auto bias_begin = selected_expert_multiply(
          expert, selected_expert_multiply(intermediate, std::size_t{2},
                                           "local expert bias width overflows"),
          "local expert bias offset overflows");
      const auto gate_bias =
          scalar_expert
              ? expert_bias(parameters.gate_bias, expert * intermediate,
                            intermediate)
              : expert_bias(parameters.packed_gate_up_bias, bias_begin,
                            intermediate);
      const auto up_bias =
          scalar_expert
              ? expert_bias(parameters.up_bias, expert * intermediate,
                            intermediate)
              : expert_bias(
                    parameters.packed_gate_up_bias,
                    selected_expert_add(
                        bias_begin, intermediate,
                        "local expert up bias offset overflows"),
                    intermediate);
      std::vector<TransformerVulkanPackedExpertBatchMember> gate, up;
      gate.reserve(selected.size());
      up.reserve(selected.size());
      for (const auto &item : selected) {
        const auto rows = item.rows.size();
        const auto elements = selected_expert_multiply(
            rows, intermediate, "local expert separate output overflows");
        if (item.output.tensor().desc().element_count !=
            selected_expert_multiply(elements, std::size_t{2},
                                     "local expert output extent overflows") ||
            item.bias.tensor().desc().element_count < intermediate)
          throw std::invalid_argument(
              "local routed GPU expert separate output differs");
        const auto output_view = [&](std::size_t offset) {
          const auto desc = TensorDesc::f32(
              {static_cast<std::int64_t>(rows),
               static_cast<std::int64_t>(intermediate)});
          return ModelExecutionTensorBinding::output(TensorHandle(
              desc, item.output.tensor().storage(),
              selected_expert_add(
                  item.output.tensor().offset_bytes(),
                  selected_expert_multiply(
                      offset, sizeof(float),
                      "local expert separate output byte offset overflows"),
                  "local expert separate output byte offset overflows"),
              desc.byte_size));
        };
        const auto bias_view = [&](const auto &declared) {
          if (declared)
            return *declared;
          return backend->packed_expert_zero_bias(intermediate);
        };
        gate.push_back({item.operation, item.row_begin, item.rows, item.input,
                        bias_view(gate_bias), output_view(0)});
        up.push_back({item.operation, item.row_begin, item.rows, item.input,
                      bias_view(up_bias), output_view(elements)});
      }
      backend->execute_packed_expert_projection_batch(
          gate, layer, expert, VulkanExpertProjection::Gate);
      backend->execute_packed_expert_projection_batch(
          up, layer, expert, VulkanExpertProjection::Up);
    } else {
      backend->execute_packed_expert_projection_batch(selected, layer, expert,
                                                      false);
    }
    const auto activation =
        config.routed_activation == TransformerRoutedActivation::ClippedSwiGlu
            ? CpuGatedActivationKind::ClippedSwiGlu
        : config.routed_activation == TransformerRoutedActivation::GeluMultiply
            ? CpuGatedActivationKind::GeluPytorchTanh
            : CpuGatedActivationKind::Silu;
    const auto declared_down_bias = expert_bias(
        scalar_expert ? parameters.down_bias : parameters.packed_down_bias,
        selected_expert_multiply(expert, hidden,
                                 "local expert down bias offset overflows"),
        hidden);
    std::vector<TransformerVulkanPackedExpertBatchMember> down;
    down.reserve(selected.size());
    for (const auto &item : selected) {
      const auto found = std::find_if(
          round.members.begin(), round.members.end(), [&](const auto &member) {
            const auto &operation = member.serving_operation;
            return operation.request.value == item.operation.request.value &&
                   operation.request_epoch == item.operation.request_epoch &&
                   operation.operation.value == item.operation.operation.value;
          });
      if (found == round.members.end() || item.row_begin != 0 ||
          item.rows.empty())
        throw std::invalid_argument("local routed GPU expert member differs");
      const auto rows = item.rows.size();
      const auto product_elements = selected_expert_multiply(
          rows, intermediate, "local expert product extent overflows");
      const auto output_elements = selected_expert_multiply(
          rows, hidden, "local expert down extent overflows");
      auto product = TensorHandle(
          TensorDesc::f32({static_cast<std::int64_t>(rows),
                           static_cast<std::int64_t>(intermediate)}),
          item.input.tensor().storage(), item.input.tensor().offset_bytes(),
          product_elements * sizeof(float));
      auto output = TensorHandle(
          TensorDesc::f32({static_cast<std::int64_t>(rows),
                           static_cast<std::int64_t>(hidden)}),
          item.output.tensor().storage(), item.output.tensor().offset_bytes(),
          output_elements * sizeof(float));
      auto product_binding = ModelExecutionTensorBinding::output(product);
      if (source->expert_layer(layer).gate_up_interleaved) {
        apply_cpu_float32_clipped_swiglu(
            routed_values(item.output), rows, intermediate, 1.702f,
            config.routed_activation_limit, {}, routed_values(product_binding));
      } else {
        for (std::size_t row = 0; row < rows; ++row) {
          const auto gate_offset = separate_up ? row * intermediate
                                               : row * 2 * intermediate;
          const auto up_offset = separate_up
                                     ? (rows + row) * intermediate
                                     : gate_offset + intermediate;
          const auto product_offset = row * intermediate;
          const auto view = [](const TensorHandle &base, std::size_t width,
                               std::size_t offset) {
            auto desc = TensorDesc::f32({static_cast<std::int64_t>(width)});
            return TensorHandle(desc, base.storage(),
                                base.offset_bytes() + offset * sizeof(float),
                                desc.byte_size);
          };
          CpuFloat32DensePrimitiveExecutor{}.execute(
              PreparedCpuFloat32GatedMultiply(
                  ModelExecutionTensorBinding::input(
                      view(item.output.tensor(), intermediate, gate_offset)),
                  ModelExecutionTensorBinding::input(
                      view(item.output.tensor(), intermediate, up_offset)),
                  ModelExecutionTensorBinding::output(
                      view(product, intermediate, product_offset)),
                  activation, 1.702f, config.routed_activation_limit));
        }
      }
      const auto down_bias = [&]() -> ModelExecutionTensorBinding {
        if (declared_down_bias)
          return *declared_down_bias;
        return backend->packed_expert_zero_bias(hidden);
      }();
      down.push_back({item.operation, item.row_begin, item.rows,
                      ModelExecutionTensorBinding::input(product), down_bias,
                      ModelExecutionTensorBinding::output(output)});
    }
    backend->execute_packed_expert_projection_batch(down, layer, expert, true);
  }

  static void execute(
      void *opaque, std::size_t layer, std::size_t expert,
      std::span<const TransformerVulkanPackedExpertBatchMember> selected) {
    auto &round = *static_cast<SelectedCpuExpertRound *>(opaque);
    if (round.local_backends) {
      const auto destination = round.local_backends->device_for_expert(layer, expert);
      if (round.local_backends->assignment()
              .inventory()
              .device(destination)
              .kind == LocalDeviceKind::Vulkan) {
        execute_remote(round, destination, layer, expert, selected);
        return;
      }
    }
    if (selected.empty() || !round.context || !round.observation ||
        !round.context->batcher)
      throw std::invalid_argument("selected CPU expert has no physical batcher");
    const auto &model = *round.members.front().prepared->physical_work().model;
    const auto &config = model.config();
    if (!model.packed_expert_authority())
      throw std::invalid_argument("selected CPU expert source is absent");
    const auto experts = model.packed_expert_authority()->expert_layer(layer);
    const bool complete_gguf =
        experts.gguf_mlp1.size() == config.expert_count &&
        experts.gguf_mlp2.size() == config.expert_count &&
        (experts.gguf_up.empty() ||
         experts.gguf_up.size() == config.expert_count);
    const bool complete_mxfp4 = experts.mlp1.size() == config.expert_count &&
                                experts.mlp2.size() == config.expert_count &&
                                experts.gguf_mlp1.empty() &&
                                experts.gguf_mlp2.empty() &&
                                experts.gguf_up.empty();
    if (expert >= config.expert_count || (!complete_gguf && !complete_mxfp4) ||
        (experts.gate_up_interleaved &&
         (!experts.gguf_up.empty() ||
          config.routed_activation !=
              TransformerRoutedActivation::ClippedSwiGlu)))
      throw std::invalid_argument("selected CPU expert source is unsupported");
    const auto hidden = config.hidden_width;
    const auto intermediate = config.intermediate_width;
    const bool split = !experts.gguf_up.empty();
    const auto &parameters = model.layer(layer);
    std::vector<DenseTransformerPhysicalMember> members;
    std::vector<ModelExecutionTensorBinding> inputs, gate_outputs, up_outputs;
    std::vector<ModelExecutionTensorBinding> products, down_outputs;
    members.reserve(selected.size());
    inputs.reserve(selected.size());
    gate_outputs.reserve(selected.size());
    up_outputs.reserve(selected.size());
    products.reserve(selected.size());
    down_outputs.reserve(selected.size());
    const auto binding = [](const TensorHandle &base, std::size_t elements,
                            std::size_t offset, bool output) {
      const auto desc = TensorDesc::f32(
          {static_cast<std::int64_t>(elements)});
      const auto start = selected_expert_add(
          base.offset_bytes(),
          selected_expert_multiply(offset, sizeof(float),
                                   "CPU expert view overflows"),
          "CPU expert view overflows");
      TensorHandle view(desc, base.storage(), start, desc.byte_size);
      return output ? ModelExecutionTensorBinding::output(std::move(view))
                    : ModelExecutionTensorBinding::input(std::move(view));
    };
    for (const auto &item : selected) {
      const auto found = std::find_if(
          round.members.begin(), round.members.end(), [&](const auto &member) {
            const auto &operation = member.serving_operation;
            return operation.request.value == item.operation.request.value &&
                   operation.request_epoch == item.operation.request_epoch &&
                   operation.operation.value == item.operation.operation.value;
          });
      if (found == round.members.end() || item.row_begin != 0 ||
          item.rows.empty())
        throw std::invalid_argument("selected CPU expert member differs");
      const auto rows = item.rows.size();
      const auto gate_elements = selected_expert_multiply(
          rows, intermediate, "CPU expert gate extent overflows");
      const auto hidden_elements = selected_expert_multiply(
          rows, hidden, "CPU expert input extent overflows");
      if (item.input.tensor().desc().element_count != hidden_elements ||
          item.output.tensor().desc().element_count !=
              selected_expert_multiply(gate_elements, std::size_t{2},
                               "CPU expert output extent overflows"))
        throw std::invalid_argument("selected CPU expert bindings differ");
      members.push_back(*found);
      inputs.push_back(item.input);
      gate_outputs.push_back(binding(item.output.tensor(), gate_elements, 0,
                                     true));
      up_outputs.push_back(binding(item.output.tensor(), gate_elements,
                                   gate_elements, true));
      products.push_back(binding(item.input.tensor(), gate_elements, 0, true));
      down_outputs.push_back(binding(item.output.tensor(),
                                     selected_expert_multiply(rows, hidden,
                                                      "CPU expert down extent overflows"),
                                     0, true));
    }
    const auto gate_up_bias = expert_bias(
        parameters.packed_gate_up_bias,
        selected_expert_multiply(expert, 2 * intermediate,
                         "CPU expert gate bias offset overflows"),
        split ? intermediate : 2 * intermediate);
    if (split) {
      const auto up_bias = expert_bias(
          parameters.packed_gate_up_bias,
          selected_expert_add(selected_expert_multiply(expert, 2 * intermediate,
                                       "CPU expert up bias offset overflows"),
                      intermediate, "CPU expert up bias offset overflows"),
          intermediate);
      execute_physical_projection(
          *round.context, members, inputs, experts.gguf_mlp1[expert],
          gate_outputs, PhysicalGemmSemantic::FfnProjection, 1,
          *round.observation, gate_up_bias ? &*gate_up_bias : nullptr,
          config.cpu_expert_bias_initial_accumulator);
      execute_physical_projection(
          *round.context, members, inputs, experts.gguf_up[expert], up_outputs,
          PhysicalGemmSemantic::FfnProjection, 1, *round.observation,
          up_bias ? &*up_bias : nullptr,
          config.cpu_expert_bias_initial_accumulator);
    } else {
      std::vector<ModelExecutionTensorBinding> fused_outputs;
      fused_outputs.reserve(selected.size());
      for (const auto &item : selected)
        fused_outputs.push_back(item.output);
      if (complete_mxfp4)
        execute_physical_projection(
            *round.context, members, inputs, experts.mlp1[expert],
            fused_outputs, PhysicalGemmSemantic::FfnProjection, 1,
            *round.observation, gate_up_bias ? &*gate_up_bias : nullptr,
            config.cpu_expert_bias_initial_accumulator);
      else
        execute_physical_projection(
            *round.context, members, inputs, experts.gguf_mlp1[expert],
            fused_outputs, PhysicalGemmSemantic::FfnProjection, 1,
            *round.observation, gate_up_bias ? &*gate_up_bias : nullptr,
            config.cpu_expert_bias_initial_accumulator);
    }
    const auto activation =
        config.routed_activation ==
                TransformerRoutedActivation::ClippedSwiGlu
            ? CpuGatedActivationKind::ClippedSwiGlu
        : config.routed_activation ==
                TransformerRoutedActivation::GeluMultiply
            ? CpuGatedActivationKind::GeluPytorchTanh
            : CpuGatedActivationKind::Silu;
    for (std::size_t member = 0; member < selected.size(); ++member) {
      const auto rows = selected[member].rows.size();
      if (experts.gate_up_interleaved) {
        apply_cpu_float32_clipped_swiglu(routed_values(selected[member].output),
                                         rows, intermediate, 1.702f,
                                         config.routed_activation_limit, {},
                                         routed_values(products[member]));
        continue;
      }
      for (std::size_t row = 0; row < rows; ++row) {
        const auto row_offset = row * intermediate;
        const auto gate_offset = split ? row_offset : 2 * row_offset;
        const auto up_offset = split ? rows * intermediate + row_offset
                                     : gate_offset + intermediate;
        CpuFloat32DensePrimitiveExecutor{}.execute(
            PreparedCpuFloat32GatedMultiply(
                binding(selected[member].output.tensor(), intermediate,
                        gate_offset, false),
                binding(selected[member].output.tensor(), intermediate,
                        up_offset, false),
                binding(selected[member].input.tensor(), intermediate,
                        row_offset, true),
                activation, 1.702f, config.routed_activation_limit));
      }
    }
    std::vector<ModelExecutionTensorBinding> product_inputs;
    product_inputs.reserve(products.size());
    for (const auto &product : products)
      product_inputs.push_back(
          ModelExecutionTensorBinding::input(product.tensor()));
    const auto down_bias = expert_bias(
        parameters.packed_down_bias,
        selected_expert_multiply(expert, hidden,
                         "CPU expert down bias offset overflows"),
        hidden);
    if (complete_mxfp4)
      execute_physical_projection(
          *round.context, members, product_inputs, experts.mlp2[expert],
          down_outputs, PhysicalGemmSemantic::FfnProjection, 1,
          *round.observation, down_bias ? &*down_bias : nullptr,
          config.cpu_expert_bias_initial_accumulator);
    else
      execute_physical_projection(
          *round.context, members, product_inputs, experts.gguf_mlp2[expert],
          down_outputs, PhysicalGemmSemantic::FfnProjection, 1,
          *round.observation, down_bias ? &*down_bias : nullptr,
          config.cpu_expert_bias_initial_accumulator);
    for (const auto &item : selected)
      round.observation->cpu_routed_rows += item.rows.size();
  }
};

void complete_selected_cyclic_layer(
    const ValidatedDenseTransformerRound &round,
    DenseTransformerPhysicalExecutionContext &context,
    DenseTransformerPhysicalObservation &observation) {
  const auto layer = round.prepared.front()->index - 1;
  // A complete single-GPU backend owns every expert; only an explicit
  // selection can require an external CPU or peer-GPU tail.
  if (context.vulkan_backend->selected_dense_layer_places().empty())
    return;
  std::vector<ServingOperation> operations;
  operations.reserve(round.members.size());
  for (const auto &member : round.members)
    operations.push_back(member.serving_operation);
  if (context.local_backends) {
    complete_cyclic_local_gpu_routed_layer(
        *context.vulkan_backend, *context.local_backends, round.members,
        operations, layer, &context, &observation);
    return;
  }
  SelectedCpuExpertRound selected{round.members, &context, &observation,
                                  context.local_backends};
  const auto &profile = *context.vulkan_backend->profile();
  if (profile.config().combines_dense_and_routed_experts(layer) &&
      !profile.packed_expert_authority() &&
      !context.vulkan_backend->cyclic_gpu_external_tail_required(layer))
    context.vulkan_backend->execute_dense_and_routed_moe_batch(operations,
                                                                layer);
  else
    context.vulkan_backend->complete_layer_continuation(
        operations, layer, {&selected, &SelectedCpuExpertRound::execute});
}

struct SelectedSharedFfnRound {
  const LocalExecutableVulkanBackendGroup &backends;

  static void execute(
      void *context, std::size_t layer,
      std::span<const TransformerVulkanSharedFfnBatchMember> members) {
    auto &round = *static_cast<SelectedSharedFfnRound *>(context);
    const auto &assignment = round.backends.assignment();
    const auto places = assignment.shared_expert_places(layer);
    if (places.empty() ||
        std::any_of(places.begin(), places.end(),
                    [&](const auto place) { return place != places.front(); }) ||
        assignment.inventory().device(places.front()).kind !=
            LocalDeviceKind::Vulkan)
      throw std::invalid_argument(
          "remote shared FFN has no whole Vulkan source group");
    auto backend = round.backends.entry(places.front()).backend;
    for (const auto &member : members)
      backend->execute_remote_shared_ffn(member, layer);
  }
};

} // namespace

void complete_cyclic_local_gpu_routed_layer(
    TransformerVulkanBackend &backend,
    const LocalExecutableVulkanBackendGroup &backends,
    std::span<const DenseTransformerPhysicalMember> members,
    std::span<const ServingOperation> operations, std::size_t layer,
    DenseTransformerPhysicalExecutionContext *selected_cpu_context,
    DenseTransformerPhysicalObservation *selected_cpu_observation) {
  if (members.empty() || members.size() != operations.size() ||
      static_cast<bool>(selected_cpu_context) !=
          static_cast<bool>(selected_cpu_observation) ||
      (backends.has_cpu_expert(layer) && !selected_cpu_context))
    throw std::invalid_argument("cyclic selected expert owner is invalid");
  for (std::size_t index = 0; index < members.size(); ++index)
    if (members[index].serving_operation.request != operations[index].request ||
        members[index].serving_operation.request_epoch !=
            operations[index].request_epoch ||
        members[index].serving_operation.operation !=
            operations[index].operation)
      throw std::invalid_argument("cyclic remote expert operation differs");
  SelectedCpuExpertRound selected{members, selected_cpu_context,
                                  selected_cpu_observation, &backends};
  SelectedSharedFfnRound shared{backends};
  const auto &profile = *backend.profile();
  if (profile.config().combines_dense_and_routed_experts(layer) &&
      !profile.packed_expert_authority() &&
      !backend.cyclic_gpu_external_tail_required(layer)) {
    backend.execute_dense_and_routed_moe_batch(operations, layer);
    return;
  }
  backend.complete_layer_continuation(
      operations, layer,
      {&selected, &SelectedCpuExpertRound::execute,
       &SelectedCpuExpertRound::executes_on_gpu},
      {&shared, &SelectedSharedFfnRound::execute});
}

void complete_dense_transformer_unit_round(
    TransformerVulkanBackend &backend,
    const std::shared_ptr<CpuAsyncExecutionRuntime> &runtime,
    std::atomic<std::uint64_t> &next_group_identity,
    DenseTransformerPhysicalContinuation resume,
    TransformerVulkanLayerBatchCompletionAuthority completion,
    DenseTransformerPhysicalExecutionContext *selected_cpu_context,
    DenseTransformerPhysicalObservation *selected_cpu_observation,
    const LocalExecutableVulkanBackendGroup *local_backends) {
  const char *phase = "complete-layer-batch";
  try {
  backend.complete_layer_batch(std::move(completion), resume.resume_dispositions);
  // The backend owns representation-dependent routed and PLE completion.
  // Compiled evaluation submissions already contain those semantic tails;
  // only ordinary resumed members need the separate continuation.
  std::vector<ServingOperation> completed_operations;
  completed_operations.reserve(resume.members.size());
  for (std::size_t index = 0; index < resume.members.size(); ++index)
    if (resume.resume_dispositions[index] ==
            TransformerVulkanLayerResume::Completed &&
        !backend.is_decode_cohort_submission(resume.submissions[index]))
      completed_operations.push_back(resume.members[index].serving_operation);
  if (static_cast<bool>(selected_cpu_context) !=
      static_cast<bool>(selected_cpu_observation))
    throw std::invalid_argument("selected CPU expert owner differs");
  std::optional<SelectedCpuExpertRound> cpu_expert;
  TransformerSelectedCpuExpertDispatch dispatch;
  if (selected_cpu_context) {
    cpu_expert.emplace(
        SelectedCpuExpertRound{resume.members, selected_cpu_context,
                               selected_cpu_observation, local_backends});
    dispatch = {&*cpu_expert, &SelectedCpuExpertRound::execute,
                &SelectedCpuExpertRound::executes_on_gpu};
  }
  std::optional<SelectedSharedFfnRound> shared_ffn;
  TransformerSelectedSharedFfnDispatch shared_dispatch;
  if (local_backends) {
    shared_ffn.emplace(SelectedSharedFfnRound{*local_backends});
    shared_dispatch = {&*shared_ffn, &SelectedSharedFfnRound::execute};
  }
  phase = "complete-layer-continuation";
  backend.complete_layer_continuation(
      completed_operations, resume.members.front().prepared->unit_index() - 1,
      dispatch, shared_dispatch);
  std::vector<std::optional<std::int64_t>> aggregate_tokens;
  // A cancelled peer can leave completed graph members progressing through
  // their already recorded layers individually. That retained graph still
  // suppresses duplicate semantic tails, but only its first-layer completion
  // may settle the whole token through PreparedDecodeCohort.
  const auto aggregate_decode =
      std::all_of(resume.members.begin(), resume.members.end(),
                  [](const auto &member) {
                    return member.serving_operation.unit_identity.unit_index == 1 &&
                           !member.evaluation_units.empty() &&
                           member.evaluation_units.size() ==
                               member.evaluation_operations.size();
                  }) &&
      std::all_of(resume.submissions.begin(), resume.submissions.end(),
                  [&](const auto submission) {
                    return backend.is_decode_cohort_submission(submission);
                  }) &&
      std::all_of(resume.resume_dispositions.begin(),
                  resume.resume_dispositions.end(), [](const auto value) {
                    return value == TransformerVulkanLayerResume::Completed;
                  });
  phase = "aggregate-decode";
  if (aggregate_decode) {
    const PreparedDecodeCohort cohort(
        std::span<const DenseTransformerPhysicalMember>(resume.members),
        runtime, next_group_identity,
        [](const auto &member, std::size_t layer)
            -> std::optional<TransformerVulkanDecodeLayerView> {
          const auto &prepared =
              member.evaluation_units[layer + 1]->physical_work();
          const auto *gpu = prepared.gpu_attention();
          if (!gpu)
            return std::nullopt;
          return TransformerVulkanDecodeLayerView{
              member.evaluation_operations[layer + 1], layer,
              prepared.positions, *gpu};
        },
        false);
    aggregate_tokens = cohort.complete(backend);
    if (aggregate_tokens.size() != resume.members.size())
      process_fatal_invariant("dense Transformer aggregate decode count");
  }
  // A ready post batch is allowed to settle individual results. Publishing
  // a covered suffix for such a subset would strand the rest of its frozen
  // traversal at an earlier layer. Leave the recorded successors available
  // for adoption when the coordinator claims the next complete layer.
  const auto frozen = std::ranges::find_if(resume.members, [](const auto &member) {
    return member.frozen_layer_group_size != 0;
  });
  const bool frozen_traversal = frozen != resume.members.end();
  const bool complete_layer_group = !frozen_traversal ||
      (frozen->frozen_layer_group_size == resume.members.size() &&
       std::ranges::all_of(resume.members, [&](const auto &member) {
         return member.physical_cohort_serial == frozen->physical_cohort_serial &&
                member.frozen_layer_group_size == frozen->frozen_layer_group_size;
       }));
  std::vector<std::optional<ServingOperation>> local_span_endpoints;
  if (!aggregate_decode && complete_layer_group &&
      std::all_of(resume.resume_dispositions.begin(),
                  resume.resume_dispositions.end(), [](const auto value) {
                    return value == TransformerVulkanLayerResume::Completed;
                  })) {
    std::vector<ServingOperation> completed_operations;
    completed_operations.reserve(resume.members.size());
    for (const auto &member : resume.members)
      completed_operations.push_back(member.serving_operation);
    if (auto completed = backend.complete_unified_physical_segment(
            completed_operations, frozen_traversal))
      local_span_endpoints = std::move(*completed);
  }
  phase = "publish-results";
  for (std::size_t index = 0; index < resume.members.size(); ++index) {
    resume.selected_tokens.push_back(aggregate_decode
                                         ? aggregate_tokens[index]
                                         : std::optional<std::int64_t>{});
    resume.aggregate_decode_completed.push_back(
        static_cast<std::uint8_t>(aggregate_decode));
    resume.results.push_back(
        resume.resume_dispositions[index] ==
                TransformerVulkanLayerResume::Completed
            ? DenseTransformerUnitResult{resume.members[index]
                                             .prepared->output()
                                             .tensor(),
                                         aggregate_decode
                                             ? aggregate_tokens[index]
                                             : std::optional<std::int64_t>{},
                                         aggregate_decode}
            : DenseTransformerUnitResult{});
    if (!local_span_endpoints.empty()) {
      const auto &endpoint = local_span_endpoints[index];
      if (!endpoint) {
        if (!resume.members[index].cancellation_requested ||
            !resume.members[index].cancellation_requested->load(
                std::memory_order_acquire))
          process_fatal_invariant("unified local span lost endpoint");
        continue;
      }
      const auto last_unit = endpoint->unit_identity.unit_index;
      const auto &member = resume.members[index];
      // Another member of this ready batch may own a longer cached span.
      // This member already completed its ordinary single-layer result.
      if (*endpoint == member.serving_operation)
        continue;
      if (last_unit <= member.serving_operation.unit_identity.unit_index ||
          last_unit >= member.evaluation_units.size() ||
          last_unit >= member.evaluation_operations.size() ||
          last_unit >= member.evaluation_outputs.size() ||
          *endpoint != member.evaluation_operations[last_unit])
        process_fatal_invariant("unified local span endpoint differs");
      resume.results.back().covered_local_span.emplace(
          DenseTransformerUnitResult::CoveredLocalSpan{
              last_unit, member.evaluation_outputs[last_unit]});
    }
  }
  } catch (const std::exception &error) {
    for (std::size_t index = 0; index < resume.members.size(); ++index) {
      const auto &operation = resume.members[index].serving_operation;
      std::fprintf(stderr,
                   "deferred layer continuation rejected: phase=%s "
                   "request=%llu epoch=%llu unit=%zu token_begin=%d "
                   "disposition=%u output_valid=%d reason=%s\n",
                   phase,
                   static_cast<unsigned long long>(operation.request.value),
                   static_cast<unsigned long long>(operation.request_epoch),
                   operation.unit_identity.unit_index,
                   operation.logical_token_begin,
                   static_cast<unsigned>(resume.resume_dispositions[index]),
                   static_cast<int>(resume.members[index].prepared &&
                                    resume.members[index].prepared->output().tensor().is_valid()),
                   error.what());
    }
    throw;
  }
}
#endif

} // namespace vulformer
