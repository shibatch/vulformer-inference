#include "execution/architectures/paged_transformer/routed_experts/cpu_float32_routed_experts.hpp"
#include "core/process_fatal.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_expert_routes.hpp"
#include "execution/cpu_provider/cpu_float32_dense_primitives.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vulformer {
namespace {
const float *read(const ModelExecutionTensorBinding &b) noexcept {
  return reinterpret_cast<const float *>(b.tensor().storage()->host_ptr() +
                                         b.tensor().offset_bytes());
}
float *write(const ModelExecutionTensorBinding &b) noexcept {
  return reinterpret_cast<float *>(b.tensor().storage()->host_ptr() +
                                   b.tensor().offset_bytes());
}
void require(const ModelExecutionTensorBinding &b,
             ModelExecutionTensorBindingRole role, std::vector<int64_t> shape,
             const char *name) {
  b.validate();
  if (!is_local_host_pageable_float32_binding(
          b, role, TensorDesc::f32(std::move(shape))))
    throw std::runtime_error(std::string("invalid routed-expert ") + name);
}
bool overlap(const TensorHandle &a, const TensorHandle &b) {
  const auto a_end = checked::try_add(a.offset_bytes(), a.desc().byte_size);
  const auto b_end = checked::try_add(b.offset_bytes(), b.desc().byte_size);
  if (!a_end || !b_end)
    throw std::runtime_error("routed-expert tensor range overflow");
  return a.storage() == b.storage() && a.offset_bytes() < b_end.value() &&
         b.offset_bytes() < a_end.value();
}
} // namespace


void merge_cpu_float32_routed_expert_outputs(
    std::span<const std::int32_t> selected_logical_experts,
    std::span<const float> selected_weights, std::size_t rows,
    std::size_t expert_count, std::size_t top_k, std::size_t hidden_width,
    std::span<const float> expert_output, std::span<float> weighted_output,
    std::span<float> merged_output) noexcept {
  const auto selected_rows = checked::try_multiply(rows, top_k);
  const auto selected_elements =
      selected_rows ? checked::try_multiply(selected_rows.value(), hidden_width)
                    : checked::Result<std::size_t>::failure();
  const auto merged_elements = checked::try_multiply(rows, hidden_width);
  if (!rows || !expert_count || !top_k || top_k > expert_count ||
      !hidden_width || !selected_rows || !selected_elements ||
      !merged_elements ||
      selected_logical_experts.size() != selected_rows.value() ||
      selected_weights.size() != selected_rows.value() ||
      expert_output.size() != selected_elements.value() ||
      weighted_output.size() != expert_output.size() ||
      merged_output.size() != merged_elements.value())
    ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
  for (std::size_t choice = 0; choice < rows * top_k; ++choice) {
    if (selected_logical_experts[choice] < 0 ||
        static_cast<std::size_t>(selected_logical_experts[choice]) >=
            expert_count ||
        !std::isfinite(selected_weights[choice]))
      ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
    for (std::size_t y = 0; y < hidden_width; ++y) {
      const auto offset = choice * hidden_width + y;
      weighted_output[offset] =
          expert_output[offset] * selected_weights[choice];
      if (!std::isfinite(weighted_output[offset]))
        ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
    }
  }
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t y = 0; y < hidden_width; ++y) {
      float sum = 0;
      for (std::size_t logical = 0; logical < expert_count; ++logical)
        for (std::size_t selected = 0; selected < top_k; ++selected) {
          const auto choice = row * top_k + selected;
          if (static_cast<std::size_t>(selected_logical_experts[choice]) ==
              logical)
            sum += weighted_output[choice * hidden_width + y];
        }
      if (!std::isfinite(sum))
        ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
      merged_output[row * hidden_width + y] = sum;
    }
}

CpuInt32Workspace::Storage::Storage(std::size_t count)
    : values_(count ? std::make_unique<std::int32_t[]>(count) : nullptr),
      count_(count) {}
std::size_t CpuInt32Workspace::Storage::size() const noexcept { return count_; }
CpuInt32Workspace::CpuInt32Workspace(std::shared_ptr<Storage> storage,
                                     std::size_t offset, std::size_t count)
    : storage_(std::move(storage)), offset_(offset), count_(count) {
  if (!storage_ || offset_ > storage_->size() ||
      count_ > storage_->size() - offset_)
    throw std::runtime_error("invalid routed-expert integer workspace");
}
std::span<std::int32_t> CpuInt32Workspace::values() const noexcept {
  return count_ ? std::span<std::int32_t>(storage_->values_.get() + offset_,
                                          count_)
                : std::span<std::int32_t>();
}

class PreparedCpuFloat32RoutedExperts::Impl {
public:
  Impl(CpuFloat32RoutedExpertsConfig config, ModelExecutionTensorBinding input,
       CpuFloat32RoutedExpertsParameters parameters,
       std::span<const int> mapping, CpuFloat32RoutedExpertsWorkspace workspace,
       ModelExecutionTensorBinding output, bool packed_expert_weights)
      : config(config), input(std::move(input)),
        parameters(std::move(parameters)),
        mapping(mapping.begin(), mapping.end()),
        workspace(std::move(workspace)), output(std::move(output)) {
    const auto [r, h, e, k, i, alpha, limit] = config;
    if (r <= 0 || h <= 0 || e <= 0 || k <= 0 || k > e || i <= 0 ||
        !checked::try_multiply(i, 2) || !std::isfinite(alpha) || alpha <= 0 ||
        !std::isfinite(limit) || limit <= 0 ||
        this->mapping.size() != size_t(e))
      throw std::runtime_error("invalid routed-expert configuration");
    const auto checked_product = [](std::size_t a, std::size_t b) {
      const auto product = checked::try_multiply(a, b);
      if (!product)
        throw std::runtime_error("routed-expert dimension overflow");
      return product.value();
    };
    rows = static_cast<std::size_t>(r);
    hidden = static_cast<std::size_t>(h);
    experts = static_cast<std::size_t>(e);
    selected = static_cast<std::size_t>(k);
    intermediate = static_cast<std::size_t>(i);
    row_hidden = checked_product(rows, hidden);
    row_experts = checked_product(rows, experts);
    row_selected = checked_product(rows, selected);
    twice_intermediate = checked_product(2, intermediate);
    selected_gate_up = checked_product(row_selected, twice_intermediate);
    selected_intermediate = checked_product(row_selected, intermediate);
    selected_hidden = checked_product(row_selected, hidden);
    expert_hidden = checked_product(experts, hidden);
    expert_gate_up =
        checked_product(checked_product(experts, hidden), twice_intermediate);
    expert_gate_up_bias = checked_product(experts, twice_intermediate);
    expert_down =
        checked_product(checked_product(experts, intermediate), hidden);
    std::vector<bool> physical(e);
    for (int slot : this->mapping) {
      if (slot < 0 || slot >= e || physical[slot])
        throw std::runtime_error("routed-expert mapping is not a permutation");
      physical[slot] = true;
    }
    require(this->input, ModelExecutionTensorBindingRole::Input, {r, h},
            "input");
    require(this->output, ModelExecutionTensorBindingRole::Output, {r, h},
            "output");
    std::vector<std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
        params{{&this->parameters.router_weight, {e, h}},
               {&this->parameters.router_bias, {e}},
               {&this->parameters.gate_up_bias, {e, 2 * i}},
               {&this->parameters.down_bias, {e, h}}};
    if (!packed_expert_weights) {
      params.push_back({&this->parameters.gate_up_weight, {e, h, 2 * i}});
      params.push_back({&this->parameters.down_weight, {e, i, h}});
    }
    std::vector<std::pair<ModelExecutionTensorBinding *, std::vector<int64_t>>>
        work{{&this->workspace.router_logits, {r, e}},
             {&this->workspace.selected_weights, {r, k}},
             {&this->workspace.gate_up, {r, k, 2 * i}},
             {&this->workspace.activated_gate, {r, k, i}},
             {&this->workspace.gated_product, {r, k, i}},
             {&this->workspace.expert_output, {r, k, h}},
             {&this->workspace.weighted_output, {r, k, h}}};
    for (auto &[b, shape] : params)
      require(*b, ModelExecutionTensorBindingRole::Parameter, shape,
              "parameter");
    for (auto &[b, shape] : work)
      require(*b, ModelExecutionTensorBindingRole::Output, shape, "workspace");
    if (this->workspace.selected_logical_experts.values().size() !=
        size_t(r) * k)
      throw std::runtime_error("invalid routed-expert ID workspace size");
    std::vector<const ModelExecutionTensorBinding *> immutable{&this->input};
    for (auto &[b, _] : params)
      immutable.push_back(b);
    std::vector<ModelExecutionTensorBinding *> writable{&this->output};
    for (auto &[b, _] : work)
      writable.push_back(b);
    for (size_t x = 0; x < writable.size(); ++x) {
      for (const auto *b : immutable)
        if (overlap(writable[x]->tensor(), b->tensor()))
          throw std::runtime_error("routed-expert writable aliases immutable");
      for (size_t y = x + 1; y < writable.size(); ++y)
        if (overlap(writable[x]->tensor(), writable[y]->tensor()))
          throw std::runtime_error("routed-expert writable tensors overlap");
    }
    for (size_t x = 0; x < immutable.size(); ++x)
      for (size_t y = x + 1; y < immutable.size(); ++y)
        if (overlap(immutable[x]->tensor(), immutable[y]->tensor()))
          throw std::runtime_error("routed-expert immutable tensors overlap");
    this->packed_expert_weights = packed_expert_weights;
  }
  CpuFloat32RoutedExpertsConfig config;
  ModelExecutionTensorBinding input;
  CpuFloat32RoutedExpertsParameters parameters;
  std::vector<int> mapping;
  CpuFloat32RoutedExpertsWorkspace workspace;
  ModelExecutionTensorBinding output;
  std::size_t rows, hidden, experts, selected, intermediate, row_hidden,
      row_experts, row_selected, twice_intermediate, selected_gate_up,
      selected_intermediate, selected_hidden, expert_hidden, expert_gate_up,
      expert_gate_up_bias, expert_down;
  bool packed_expert_weights = false;
};

PreparedCpuFloat32RoutedExperts::PreparedCpuFloat32RoutedExperts(
    CpuFloat32RoutedExpertsConfig c, ModelExecutionTensorBinding i,
    CpuFloat32RoutedExpertsParameters p, std::span<const int> m,
    CpuFloat32RoutedExpertsWorkspace w, ModelExecutionTensorBinding o,
    bool packed_expert_weights)
    : impl_(std::make_unique<Impl>(c, std::move(i), std::move(p), m,
                                   std::move(w), std::move(o),
                                   packed_expert_weights)) {}
PreparedCpuFloat32RoutedExperts::~PreparedCpuFloat32RoutedExperts() = default;
const CpuFloat32RoutedExpertsConfig &
PreparedCpuFloat32RoutedExperts::config() const noexcept {
  return impl_->config;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32RoutedExperts::input() const noexcept {
  return impl_->input;
}
const ModelExecutionTensorBinding &
PreparedCpuFloat32RoutedExperts::output() const noexcept {
  return impl_->output;
}
const CpuFloat32RoutedExpertsParameters &
PreparedCpuFloat32RoutedExperts::parameters() const noexcept {
  return impl_->parameters;
}
const CpuFloat32RoutedExpertsWorkspace &
PreparedCpuFloat32RoutedExperts::workspace() const noexcept {
  return impl_->workspace;
}
std::span<const int>
PreparedCpuFloat32RoutedExperts::logical_to_physical() const noexcept {
  return impl_->mapping;
}

void PreparedCpuFloat32RoutedExperts::select_prepared_routes() const noexcept {
  ExecutionDiagnosticTimingScope timing(
      ExecutionDiagnosticStage::RouterSelection);
  const auto &s = *impl_;
  const auto [r, h, e, k, i, alpha, limit] = s.config;
  (void)h;
  (void)i;
  (void)alpha;
  (void)limit;
  const float *logits = read(s.workspace.router_logits);
  float *weights = write(s.workspace.selected_weights);
  auto ids = s.workspace.selected_logical_experts.values();
  select_cpu_topk_logit_softmax(
      {logits, static_cast<std::size_t>(r) * static_cast<std::size_t>(e)},
      static_cast<std::size_t>(r), static_cast<std::size_t>(e),
      static_cast<std::size_t>(k), ids,
      {weights, static_cast<std::size_t>(r) * static_cast<std::size_t>(k)});
}

void CpuFloat32RoutedExpertsExecutor::execute(
    const PreparedCpuFloat32RoutedExperts &prepared) const noexcept {
  const auto &s = *prepared.impl_;
  if (s.packed_expert_weights)
    ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
  const auto [r, h, e, k, i, alpha, limit] = s.config;
  const float *input = read(s.input), *rw = read(s.parameters.router_weight),
              *rb = read(s.parameters.router_bias),
              *guw = read(s.parameters.gate_up_weight),
              *gub = read(s.parameters.gate_up_bias),
              *dw = read(s.parameters.down_weight),
              *db = read(s.parameters.down_bias);
  float *logits = write(s.workspace.router_logits),
        *weights = write(s.workspace.selected_weights),
        *gate_up = write(s.workspace.gate_up),
        *activated = write(s.workspace.activated_gate),
        *product = write(s.workspace.gated_product),
        *expert_out = write(s.workspace.expert_output),
        *weighted = write(s.workspace.weighted_output),
        *merged = write(s.output);
  auto ids = s.workspace.selected_logical_experts.values();
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::RouterSelection);
    for (int row = 0; row < r; ++row) {
      const auto row_e = static_cast<std::size_t>(row) * s.experts;
      const auto row_h = static_cast<std::size_t>(row) * s.hidden;
      const auto row_k = static_cast<std::size_t>(row) * s.selected;
      for (int expert = 0; expert < e; ++expert) {
        float sum = rb[expert];
        for (int x = 0; x < h; ++x)
          sum += input[row_h + x] *
                 rw[static_cast<std::size_t>(expert) * s.hidden + x];
        if (!std::isfinite(sum))
          ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
        logits[row_e + expert] = sum;
      }
      for (int selected = 0; selected < k; ++selected) {
        int best = -1;
        for (int expert = 0; expert < e; ++expert) {
          bool used = false;
          for (int prior = 0; prior < selected; ++prior)
            used |= ids[row_k + prior] == expert;
          if (!used &&
              (best < 0 || logits[row_e + expert] > logits[row_e + best]))
            best = expert;
        }
        ids[row_k + selected] = best;
      }
      float maximum = logits[row_e + ids[row_k]], denominator = 0;
      for (int selected = 1; selected < k; ++selected)
        maximum = std::max(maximum, logits[row_e + ids[row_k + selected]]);
      for (int selected = 0; selected < k; ++selected)
        denominator +=
            std::exp(logits[row_e + ids[row_k + selected]] - maximum);
      if (!std::isfinite(denominator) || denominator <= 0)
        ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
      for (int selected = 0; selected < k; ++selected)
        weights[row_k + selected] =
            std::exp(logits[row_e + ids[row_k + selected]] - maximum) /
            denominator;
      for (int selected = 0; selected < k; ++selected)
        if (!std::isfinite(weights[row_k + selected]))
          ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
    }
  }
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::RoutedExpertExecution);
    for (int row = 0; row < r; ++row)
      for (int selected = 0; selected < k; ++selected) {
        const auto row_k = static_cast<std::size_t>(row) * s.selected;
        const auto row_h = static_cast<std::size_t>(row) * s.hidden;
        const auto choice = row_k + selected;
        const int logical = ids[choice], physical = s.mapping[logical];
        const auto physical_h = static_cast<std::size_t>(physical) * s.hidden;
        const auto physical_2i =
            static_cast<std::size_t>(physical) * s.twice_intermediate;
        const auto choice_2i = choice * s.twice_intermediate;
        const auto choice_i = choice * s.intermediate;
        const auto choice_h = choice * s.hidden;
        for (int z = 0; z < 2 * i; ++z) {
          float sum = gub[physical_2i + z];
          for (int x = 0; x < h; ++x)
            sum += input[row_h + x] *
                   guw[(physical_h + x) * s.twice_intermediate + z];
          if (!std::isfinite(sum))
            ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
          gate_up[choice_2i + z] = sum;
        }
        apply_cpu_float32_clipped_swiglu(
            {gate_up + choice_2i, s.twice_intermediate}, 1, s.intermediate,
            alpha, limit, {activated + choice_i, s.intermediate},
            {product + choice_i, s.intermediate});
        for (int y = 0; y < h; ++y) {
          float sum = db[physical_h + y];
          for (int x = 0; x < i; ++x)
            sum +=
                product[choice_i + x] *
                dw[(static_cast<std::size_t>(physical) * s.intermediate + x) *
                       s.hidden +
                   y];
          if (!std::isfinite(sum))
            ::vulformer::process_fatal_invariant("cpu float32 routed experts invariant");
          expert_out[choice_h + y] = sum;
        }
      }
  }
  {
    ExecutionDiagnosticTimingScope timing(
        ExecutionDiagnosticStage::RoutedExpertMerge);
    merge_cpu_float32_routed_expert_outputs(
        ids, {weights, s.row_selected}, s.rows, s.experts, s.selected, s.hidden,
        {expert_out, s.selected_hidden}, {weighted, s.selected_hidden},
        {merged, s.row_hidden});
  }
}

} // namespace vulformer
