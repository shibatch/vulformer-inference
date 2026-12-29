#include "transformer_cohort_row_plan.hpp"
#include "core/process_fatal.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "core/checked/checked.hpp"
#include "transformer_vulkan_backend.hpp"
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

namespace vulformer {

TransformerCohortRowPlan::Input::Input(
    TransformerVulkanLayerBatchMember layer, std::size_t caller_index,
    OutputPolicy policy, std::optional<ModelExecutionTensorBinding> output)
    : positions_(layer.positions.begin(), layer.positions.end()),
      operation_(std::move(layer.operation)), layer_(layer.layer),
      cpu_attention_(std::move(layer.attention)),
      gpu_attention_(std::move(layer.gpu_attention)),
      caller_index_(caller_index), policy_(policy), output_(std::move(output)) {
  if (gpu_attention_ && gpu_attention_->grants) {
    const auto &grant = *gpu_attention_->grants;
    kv_execution_request_ = grant.execution_request();
    kv_layer_ = grant.layer();
    candidate_begin_ = grant.candidate_begin();
    candidate_end_ = grant.candidate_end();
    reservation_ = gpu_attention_->reservation;
  } else if (cpu_attention_) {
    const auto view =
        PagedCachedAttentionAuthorityAccess::view(*cpu_attention_);
    kv_execution_request_ = view.execution_request;
    kv_layer_ = view.layer;
    candidate_begin_ = view.candidate_begin;
    candidate_end_ = view.candidate_end;
    reservation_ = view.reservation;
  }
}

std::size_t TransformerCohortRowPlan::Member::output_rows() const noexcept {
  switch (input_.output_policy()) {
  case OutputPolicy::None:
    return 0;
  case OutputPolicy::LastRow:
    return 1;
  case OutputPolicy::AllRows:
    return rows();
  }
  ::vulformer::process_fatal_invariant("transformer cohort row plan invariant");
}

std::size_t
TransformerCohortRowPlan::Member::first_output_row() const noexcept {
  return row_begin_ +
         (input_.output_policy() == OutputPolicy::LastRow ? rows() - 1 : 0);
}

TransformerCohortRowPlan::TransformerCohortRowPlan(std::vector<Input> inputs,
                                                   std::size_t maximum_members,
                                                   std::size_t maximum_rows) {
  if (inputs.empty())
    throw std::invalid_argument("transformer cohort row plan: no members");
  if (!maximum_members || inputs.size() > maximum_members)
    throw std::invalid_argument("transformer cohort row plan: members=" +
                                std::to_string(inputs.size()) +
                                " limit=" + std::to_string(maximum_members));
  if (!maximum_rows)
    throw std::invalid_argument("transformer cohort row plan: zero row budget");
  members_.reserve(inputs.size());
  const auto first_unit = inputs.front().operation().unit_identity.unit_index;
  const auto first_layer = inputs.front().layer();
  for (auto &input : inputs) {
    const auto &operation = input.operation();
    const auto rows = input.positions().size();
    const auto reject = [&](const char *reason) {
      throw std::invalid_argument(
          std::string("transformer cohort row plan: ") + reason +
          " request=" + std::to_string(operation.request.value) +
          " epoch=" + std::to_string(operation.request_epoch) +
          " caller=" + std::to_string(input.caller_index()) + " layer=" +
          std::to_string(input.layer()) + " rows=" + std::to_string(rows) +
          " candidate_begin=" + std::to_string(input.candidate_begin()) +
          " candidate_end=" + std::to_string(input.candidate_end()));
    };
    // Direct physical correlations need not carry scheduler-only sequence or
    // token metadata. The provider grant owns this invocation's KV geometry.
    try {
      validate_serving_job_kind(operation.job_kind);
    } catch (const std::runtime_error &) {
      reject("invalid job role");
    }
    if (!operation.request.value)
      reject("missing request");
    if (!operation.operation.value)
      reject("missing operation correlation");
    if (!operation.request_epoch)
      reject("missing request epoch");
    if (!operation.unit_identity.is_valid())
      reject("invalid unit identity");
    if (operation.unit_identity.request_id.raw_id() != operation.request.value)
      reject("unit request mismatch");
    if (!rows)
      reject("no query rows");
    if (operation.job_kind == ServingJobKind::DecodeStep && rows != 1)
      reject("decode has multiple query rows");
    if (input.layer() != first_layer)
      reject("physical layer mismatch");
    if (operation.unit_identity.unit_index != first_unit)
      reject("unit stage mismatch");
    if (input.caller_index() >= inputs.size())
      reject("caller index out of bounds");
    if (!input.cpu_attention() && !input.gpu_attention())
      reject("missing attention provider");
    if (input.cpu_attention() && input.gpu_attention())
      reject("multiple attention providers");
    for (const auto &prior : members_) {
      if (prior.operation().request == operation.request)
        reject("duplicate request");
      if (prior.input().caller_index() == input.caller_index())
        reject("duplicate caller index");
    }
    if (!input.reservation())
      reject("missing KV reservation");
    if (input.kv_execution_request() != operation.request)
      reject("KV request mismatch");
    const auto layer = checked::try_narrow<int>(input.layer());
    if (!layer || input.kv_layer() != layer.value())
      reject("KV layer mismatch");
    if (input.candidate_begin() < 0 ||
        input.candidate_end() < input.candidate_begin())
      reject("invalid KV candidate range");
    if (static_cast<std::size_t>(input.candidate_end() -
                                 input.candidate_begin()) != rows)
      reject("KV candidate does not cover query rows");
    switch (input.output_policy()) {
    case OutputPolicy::None:
      if (input.output())
        reject("output-free member has an output");
      break;
    case OutputPolicy::LastRow:
    case OutputPolicy::AllRows:
      if (!input.output())
        reject("output policy has no binding");
      if (!input.output()->tensor().is_valid())
        reject("output tensor is invalid");
      if (input.output()->role() != ModelExecutionTensorBindingRole::Output)
        reject("binding is not an output");
      break;
    default:
      reject("invalid output policy");
    }
    const auto end = checked::try_add(total_rows_, rows);
    if (!end || end.value() > maximum_rows)
      throw std::length_error(
          "transformer cohort row plan: row budget exceeded request=" +
          std::to_string(operation.request.value) + " before=" +
          std::to_string(total_rows_) + " rows=" + std::to_string(rows) +
          " limit=" + std::to_string(maximum_rows));
    members_.push_back(Member(std::move(input), total_rows_));
    total_rows_ = end.value();
    maximum_member_rows_ = std::max(maximum_member_rows_, rows);
  }
}

std::optional<std::size_t>
TransformerCohortRowPlan::uniform_rows() const noexcept {
  return std::all_of(members_.begin(), members_.end(),
                     [&](const auto &member) {
                       return member.rows() == maximum_member_rows_;
                     })
             ? std::optional{maximum_member_rows_}
             : std::nullopt;
}

} // namespace vulformer
#endif
