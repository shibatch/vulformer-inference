#include "execution/architectures/diffusion_gemma/diffusion_gemma_generation.hpp"

#include "core/checked/checked.hpp"
#include "execution/architectures/diffusion_gemma/diffusion_gemma_cpu.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_forward.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_physical_lowering.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_semantic_plan.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/cpu_provider/cpu_provider_composition.hpp"
#include "kv/request_paged_kv_state.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

namespace vulformer::diffusion_gemma {
namespace {

std::atomic<std::uint64_t> next_session_request{1};

ModelExecutionRequestId issue_session_request() {
  const auto id = next_session_request.fetch_add(1, std::memory_order_relaxed);
  if (!id)
    throw std::overflow_error("DiffusionGemma CPU request identity exhausted");
  return ModelExecutionRequestId(id);
}

std::size_t sum_capacity(std::size_t left, std::size_t right) {
  const auto result = checked::try_add(left, right);
  if (!result)
    throw std::overflow_error("DiffusionGemma CPU batch capacity overflowed");
  return result.value();
}

std::shared_ptr<CpuLayeredKvPageManager>
make_page_manager(const RequestPagedKvConfig &geometry, int context_tokens) {
  std::vector<KvLayerByteGeometry> layers;
  std::vector<int> resident(geometry.layer_count);
  std::iota(resident.begin(), resident.end(), 0);
  for (int index : resident) {
    const auto &layer = geometry.layer(index);
    layers.push_back({geometry.storage_layer(index), layer.kv_head_count,
                      layer.key_head_dim, layer.value_head_dim});
  }
  const auto pages = 1 + (context_tokens - 1) / geometry.tokens_per_page;
  return std::make_shared<CpuLayeredKvPageManager>(
      geometry.layer_count, pages, geometry.tokens_per_page, layers, resident,
      geometry.block_format);
}

void validate_limits(const ModelPackage &model, CpuGenerationLimits limits) {
  if (!model.encoder || !model.decoder || !model.canvas_length ||
      !limits.prefill_chunk_rows || !limits.worker_count ||
      limits.maximum_context_tokens <= model.canvas_length ||
      limits.prefill_chunk_rows > limits.maximum_context_tokens ||
      limits.maximum_context_tokens >
          model.encoder->config().maximum_sequence_length ||
      !checked::try_narrow<int>(limits.maximum_context_tokens))
    throw std::invalid_argument("Invalid DiffusionGemma CPU session limits");
  model.sampling.validate();
}

std::vector<TensorHandle> dispatch_cpu_forward(
    const DenseTransformerExecutionModel &model,
    std::span<const DenseTransformerForwardMember> members, std::size_t rows,
    std::size_t maximum_gemm_roots, CpuAsyncExecutionRuntime &runtime,
    std::atomic<std::uint64_t> &next_group, DenseTransformerOutputDemand demand,
    std::stop_token cancellation = {}) {
  auto producer = runtime.create_producer(cancellation);
  if (!producer)
    return std::vector<TensorHandle>(members.size());
  struct ReleaseProducer {
    CpuExecutionProducer &value;
    ~ReleaseProducer() { release_cpu_provider(value); }
  } release{*producer};
  CpuPhysicalBatcher batcher(
      plan_dense_transformer_cpu_physical_batcher(
          model, members.size(), rows, maximum_gemm_roots, {}, demand),
      *producer, BorrowCpuPhysicalBatcherProducer{});
  PhysicalGemmReadyBuckets ready;
  DenseTransformerPhysicalExecutionContext physical{
      ready,
      &batcher,
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&model)),
      members.size(),
      rows,
      maximum_gemm_roots};
  return execute_dense_transformer_forward_batch(model, members, &*producer,
                                                 next_group, physical);
}

} // namespace

std::shared_ptr<CpuAsyncExecutionRuntime>
make_cpu_generation_runtime(const ModelPackage &model,
                            CpuGenerationLimits limits,
                            std::size_t batch_members) {
  validate_limits(model, limits);
  auto geometry =
      plan_dense_transformer_paged_kv_geometry(model.encoder->config());
  geometry.tokens_per_page = cpu_kv_tokens_per_page;
  const auto max_context = limits.maximum_context_tokens;
  const auto rows = limits.prefill_chunk_rows;
  const auto canvas = model.canvas_length;
  const auto encoder = plan_dense_transformer_step(
      *model.encoder, &geometry, max_context - rows, rows, limits.worker_count,
      true, DenseTransformerOutputDemand::NormalizedHiddenStates);
  const auto decoder = plan_dense_transformer_step(
      *model.decoder, &geometry, max_context - canvas, canvas,
      limits.worker_count, true, DenseTransformerOutputDemand::FullLogits,
      true);
  const auto across_members = [batch_members](std::size_t left,
                                              std::size_t right) {
    const auto product =
        checked::try_multiply(std::max(left, right), batch_members);
    if (!product || !product.value())
      throw std::invalid_argument(
          "Invalid DiffusionGemma runtime batch capacity");
    return product.value();
  };
  return std::make_shared<CpuAsyncExecutionRuntime>(
      CpuAsyncExecutionRuntimeConfig{
          .worker_count = limits.worker_count,
          .max_admitted_groups =
              across_members(encoder.group_capacity, decoder.group_capacity),
          .external_queue_capacity = across_members(
              encoder.external_root_capacity, decoder.external_root_capacity),
          .internal_queue_capacity = across_members(
              encoder.continuation_capacity, decoder.continuation_capacity),
          .completion_mailbox_capacity = across_members(
              encoder.completion_capacity, decoder.completion_capacity),
          .internal_burst_limit = limits.worker_count,
          .max_producers =
              std::max(encoder.producer_capacity, decoder.producer_capacity),
      });
}

class CpuGenerationSession::Impl {
public:
  Impl(ModelPackage model, CpuGenerationLimits limits, std::uint64_t seed,
       std::shared_ptr<CpuAsyncExecutionRuntime> shared_runtime)
      : model(std::move(model)), limits(limits), random(seed),
        runtime(std::move(shared_runtime)) {
    validate_limits(this->model, limits);
    auto geometry =
        plan_dense_transformer_paged_kv_geometry(this->model.encoder->config());
    geometry.request = RequestId{request.raw_id()};
    geometry.tokens_per_page = cpu_kv_tokens_per_page;
    manager = make_page_manager(
        geometry, static_cast<int>(limits.maximum_context_tokens));
    kv = std::make_shared<RequestPagedKvState>(manager, std::move(geometry));
  }

  CpuAsyncExecutionRuntime &local_runtime() {
    if (!runtime)
      runtime = make_cpu_generation_runtime(model, limits, 1);
    return *runtime;
  }

  void check_open() const {
    if (kv->discarded())
      throw std::logic_error("DiffusionGemma CPU session was cancelled");
  }

  void validate_prefill(std::span<const std::int64_t> tokens,
                        const std::optional<TensorHandle> &image) const {
    check_open();
    if (generation)
      throw std::logic_error(
          "Cannot prefill an unfinished DiffusionGemma canvas");
    if (tokens.empty() || tokens.size() > remaining_context())
      throw std::invalid_argument(
          "DiffusionGemma prompt exceeds the CPU context");
    const auto &config = model.config();
    if (image && (!image->is_valid() || image->place() != Place::local_cpu() ||
                  image->desc().dtype != TensorDType::Float32 ||
                  tokens.size() > limits.prefill_chunk_rows ||
                  image->desc().shape !=
                      std::vector<std::int64_t>{
                          static_cast<std::int64_t>(tokens.size()),
                          static_cast<std::int64_t>(config.hidden_width)}))
      throw std::invalid_argument(
          "DiffusionGemma image must occupy one full encoder chunk");
    for (const auto token : tokens)
      if (token < 0 ||
          static_cast<std::uint64_t>(token) >= config.vocabulary_size)
        throw std::invalid_argument(
            "DiffusionGemma prompt token is outside the vocabulary");
  }

  std::unique_ptr<DenseTransformerStepPlan>
  prepare_prefill(std::span<const std::int64_t> chunk,
                  std::optional<TensorHandle> image) {
    std::vector<DenseTransformerImageEmbedding> projected;
    if (image)
      projected.push_back({0, std::move(*image)});
    return std::make_unique<DenseTransformerStepPlan>(
        model.encoder, kv, request,
        std::vector<std::int64_t>{chunk.begin(), chunk.end()},
        DenseTransformerOutputDemand::NormalizedHiddenStates,
        std::vector<int>{},
        std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>{},
        DenseTransformerStepProgression::Committed, nullptr, nullptr,
        ComputationMode::Correctness, nullptr, std::move(projected));
  }

  TensorHandle encode(std::span<const std::int64_t> tokens,
                      std::stop_token cancellation,
                      std::optional<TensorHandle> image = std::nullopt) {
    TensorHandle output;
    while (!tokens.empty() && !cancellation.stop_requested()) {
      const auto count = std::min(tokens.size(), limits.prefill_chunk_rows);
      constexpr auto demand =
          DenseTransformerOutputDemand::NormalizedHiddenStates;
      const auto capacity = plan_dense_transformer_step(
          *model.encoder, *kv, count, limits.worker_count, true, std::nullopt,
          demand);
      auto plan = prepare_prefill(tokens.first(count), std::move(image));
      const DenseTransformerForwardMember member{*plan, request, cancellation};
      auto batch =
          dispatch_cpu_forward(*model.encoder, std::span(&member, 1), count,
                               capacity.maximum_gemm_roots, local_runtime(),
                               next_group, demand, cancellation);
      output = std::move(batch.front());
      if (!output.is_valid())
        return {};
      tokens = tokens.subspan(count);
    }
    if (cancellation.stop_requested())
      return {};
    return output;
  }

  bool encode_pending(std::stop_token cancellation) {
    if (cancellation.stop_requested())
      return false;
    if (pending_rows.empty())
      return true;
    if (!encode(pending_rows, cancellation).is_valid())
      return false;
    pending_rows.clear();
    return true;
  }

  void cancel() {
    generation.reset();
    pending_rows.clear();
    kv->discard();
  }

  std::size_t remaining_context() const {
    return limits.maximum_context_tokens -
           static_cast<std::size_t>(kv->committed_tokens()) -
           pending_rows.size();
  }

  struct Generation {
    explicit Generation(std::size_t maximum) : maximum_new_tokens(maximum) {}
    std::size_t maximum_new_tokens;
    CpuGenerationResult result;
    std::size_t remaining_steps = 0;
    std::vector<std::int64_t> canvas;
    TensorHandle probabilities;
    CanvasStability stability;
  };

  ModelPackage model;
  CpuGenerationLimits limits;
  const ModelExecutionRequestId request = issue_session_request();
  std::mt19937_64 random;
  std::shared_ptr<CpuLayeredKvPageManager> manager;
  std::shared_ptr<RequestPagedKvState> kv;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime;
  std::atomic<std::uint64_t> next_group{1};
  std::vector<std::int64_t> pending_rows;
  std::vector<std::uint8_t> suppressed_tokens;
  std::optional<Generation> generation;
};

CpuGenerationSession::CpuGenerationSession(
    ModelPackage model, CpuGenerationLimits limits, std::uint64_t seed,
    std::shared_ptr<CpuAsyncExecutionRuntime> runtime)
    : impl_(std::make_unique<Impl>(std::move(model), limits, seed,
                                   std::move(runtime))) {}
CpuGenerationSession::~CpuGenerationSession() = default;

TensorHandle CpuGenerationSession::prefill(std::span<const std::int64_t> tokens,
                                           std::stop_token cancellation,
                                           std::optional<TensorHandle> image) {
  auto &state = *impl_;
  state.validate_prefill(tokens, image);
  if (state.encode_pending(cancellation)) {
    auto output = state.encode(tokens, cancellation, std::move(image));
    if (output.is_valid())
      return output;
  }
  state.cancel();
  return {};
}

std::vector<TensorHandle> CpuGenerationSession::prefill_batch(
    std::span<const CpuPrefillBatchMember> members) {
  std::vector<TensorHandle> result(members.size());
  if (members.empty())
    return result;
  auto &first = *members.front().session.impl_;
  const auto &model = first.model.encoder;
  const auto workers = first.limits.worker_count;
  auto limits = first.limits;
  bool shared = static_cast<bool>(first.runtime);
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto &member = members[i];
    const auto &state = *member.session.impl_;
    state.validate_prefill(member.tokens, member.image);
    if (state.model.encoder != model || state.limits.worker_count != workers ||
        member.tokens.size() > state.limits.prefill_chunk_rows ||
        std::any_of(
            members.begin(), members.begin() + i,
            [&](const auto &seen) { return &seen.session == &member.session; }))
      throw std::invalid_argument(
          "DiffusionGemma prefill batch requires distinct compatible chunks");
    limits.maximum_context_tokens = std::max(
        limits.maximum_context_tokens, state.limits.maximum_context_tokens);
    limits.prefill_chunk_rows =
        std::max(limits.prefill_chunk_rows, state.limits.prefill_chunk_rows);
    shared &= state.runtime == first.runtime;
  }
  std::shared_ptr<CpuAsyncExecutionRuntime> temporary;
  if (members.size() > 1 && !shared)
    temporary =
        make_cpu_generation_runtime(first.model, limits, members.size());
  auto &runtime = temporary ? *temporary : first.local_runtime();

  constexpr auto demand = DenseTransformerOutputDemand::NormalizedHiddenStates;
  std::vector<std::unique_ptr<DenseTransformerStepPlan>> plans;
  std::vector<DenseTransformerForwardMember> batch;
  std::vector<std::size_t> positions;
  plans.reserve(members.size());
  batch.reserve(members.size());
  positions.reserve(members.size());
  std::size_t rows = 0;
  std::size_t maximum_gemm_roots = 0;
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto &member = members[i];
    auto &state = *member.session.impl_;
    if (!state.encode_pending(member.cancellation)) {
      state.cancel();
      continue;
    }
    const auto count = member.tokens.size();
    const auto planned = plan_dense_transformer_step(
        *model, *state.kv, count, workers, true, std::nullopt, demand);
    rows = sum_capacity(rows, count);
    maximum_gemm_roots =
        std::max(maximum_gemm_roots, planned.maximum_gemm_roots);
    plans.push_back(state.prepare_prefill(member.tokens, member.image));
    batch.push_back({*plans.back(), state.request, member.cancellation});
    positions.push_back(i);
  }
  if (batch.empty())
    return result;
  auto outputs = dispatch_cpu_forward(*model, batch, rows, maximum_gemm_roots,
                                      runtime, first.next_group, demand);
  plans
      .clear(); // Release every plan's KV grant before retiring a cancellation.
  for (std::size_t i = 0; i < batch.size(); ++i)
    if (outputs[i].is_valid())
      result[positions[i]] = std::move(outputs[i]);
    else
      members[positions[i]].session.impl_->cancel();
  return result;
}

CpuGenerationResult
CpuGenerationSession::generate(std::size_t maximum_new_tokens,
                               std::stop_token cancellation) {
  const CpuGenerationBatchMember member{*this, maximum_new_tokens,
                                        cancellation};
  auto batch = generate_batch(std::span(&member, 1));
  return std::move(batch.front());
}

std::vector<CpuGenerationResult> CpuGenerationSession::generate_batch(
    std::span<const CpuGenerationBatchMember> members) {
  std::vector<CpuGenerationResult> results(members.size());
  std::vector<CpuGenerationBatchMember> ready;
  std::vector<std::size_t> remaining(members.size());
  std::shared_ptr<CpuAsyncExecutionRuntime> batch_runtime;
  std::iota(remaining.begin(), remaining.end(), 0);
  ready.reserve(members.size());
  while (!remaining.empty()) {
    ready.clear();
    for (const auto index : remaining)
      ready.push_back(members[index]);
    auto progress = advance_generation_batch(ready, batch_runtime);
    std::size_t pending = 0;
    for (std::size_t i = 0; i < remaining.size(); ++i) {
      if (progress[i])
        results[remaining[i]] = std::move(*progress[i]);
      else
        remaining[pending++] = remaining[i];
    }
    remaining.resize(pending);
  }
  return results;
}

std::vector<std::optional<CpuGenerationResult>>
CpuGenerationSession::advance_generation_batch(
    std::span<const CpuGenerationBatchMember> members) {
  std::shared_ptr<CpuAsyncExecutionRuntime> batch_runtime;
  return advance_generation_batch(members, batch_runtime);
}

std::vector<std::optional<CpuGenerationResult>>
CpuGenerationSession::advance_generation_batch(
    std::span<const CpuGenerationBatchMember> members,
    std::shared_ptr<CpuAsyncExecutionRuntime> &batch_runtime) {
  std::vector<std::optional<CpuGenerationResult>> results(members.size());
  if (members.empty())
    return results;

  auto &first = *members.front().session.impl_;
  const auto &package = first.model;
  const auto width = package.canvas_length;
  const auto vocabulary = package.decoder->config().vocabulary_size;
  auto limits = first.limits;
  bool shared = static_cast<bool>(first.runtime);
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto &member = members[i];
    const auto &state = *member.session.impl_;
    state.check_open();
    if (state.model.encoder != package.encoder ||
        state.model.decoder != package.decoder ||
        state.limits.worker_count != first.limits.worker_count ||
        std::any_of(
            members.begin(), members.begin() + i,
            [&](const auto &seen) { return &seen.session == &member.session; }))
      throw std::invalid_argument(
          "DiffusionGemma CPU batch needs distinct compatible sessions");
    if (!state.kv->committed_tokens() ||
        (state.generation
             ? state.generation->maximum_new_tokens != member.maximum_new_tokens
             : !member.session.can_generate_after(0,
                                                  member.maximum_new_tokens)))
      throw std::invalid_argument(
          "DiffusionGemma generation does not match the session or context");
    shared &= state.runtime == first.runtime;
    limits.maximum_context_tokens = std::max(
        limits.maximum_context_tokens, state.limits.maximum_context_tokens);
    limits.prefill_chunk_rows =
        std::max(limits.prefill_chunk_rows, state.limits.prefill_chunk_rows);
  }

  if (!batch_runtime && members.size() > 1 && !shared)
    batch_runtime =
        make_cpu_generation_runtime(package, limits, members.size());
  auto &runtime = batch_runtime ? *batch_runtime : first.local_runtime();

  const auto finish = [&](std::size_t index) {
    auto &state = *members[index].session.impl_;
    results[index] = std::move(state.generation->result);
    state.generation.reset();
  };
  const auto cancel = [&](std::size_t index) {
    auto &state = *members[index].session.impl_;
    state.generation->result.status = TextGenerationStatus::Cancelled;
    finish(index);
    state.cancel();
  };
  const auto fill_noise = [vocabulary](Impl &state,
                                       std::span<std::int64_t> tokens) {
    std::uniform_int_distribution<std::int64_t> distribution(
        0, static_cast<std::int64_t>(vocabulary) - 1);
    for (auto &token : tokens)
      token = distribution(state.random);
  };

  struct ForwardTicket {
    std::size_t member;
    std::unique_ptr<DenseTransformerStepPlan> plan;
  };
  const auto execute = [&](const auto &model, const auto &tickets,
                           DenseTransformerOutputDemand demand) {
    std::vector<DenseTransformerForwardMember> group;
    group.reserve(tickets.size());
    std::size_t rows = 0;
    std::size_t max_gemm_roots = 0;
    for (const auto &ticket : tickets) {
      const auto &member = members[ticket.member];
      auto &state = *member.session.impl_;
      const auto member_rows = ticket.plan->logical_positions().size();
      rows = sum_capacity(rows, member_rows);
      const auto capacity = plan_dense_transformer_step(
          *model, *state.kv, member_rows, limits.worker_count, true,
          std::nullopt, demand, ticket.plan->read_only_canvas());
      max_gemm_roots = std::max(max_gemm_roots, capacity.maximum_gemm_roots);
      group.push_back({*ticket.plan, state.request, member.cancellation});
    }
    return dispatch_cpu_forward(*model, group, rows, max_gemm_roots, runtime,
                                first.next_group, demand);
  };

  std::vector<ForwardTicket> prefixes;
  std::vector<ForwardTicket> denoising;
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto &member = members[i];
    auto &state = *member.session.impl_;
    if (!state.generation)
      state.generation.emplace(member.maximum_new_tokens);
    auto &generation = *state.generation;
    if (member.cancellation.stop_requested()) {
      cancel(i);
      continue;
    }
    if (!generation.remaining_steps && !state.pending_rows.empty()) {
      // The accepted suffix must reach the causal prefix before a new
      // canvas reads it. Leave this member at a scheduling boundary.
      const auto rows =
          std::min(state.limits.prefill_chunk_rows, state.pending_rows.size());
      prefixes.push_back(
          {i, state.prepare_prefill(std::span(state.pending_rows).first(rows),
                                    {})});
      continue;
    }
    if (!generation.remaining_steps) {
      generation.remaining_steps = state.model.sampling.denoising_steps;
      generation.canvas.resize(width);
      fill_noise(state, generation.canvas);
      generation.stability = {};
    }
    const auto &previous = generation.probabilities;
    const auto probabilities =
        previous.is_valid()
            ? std::span<const float>(
                  reinterpret_cast<const float *>(
                      previous.storage()->host_ptr() + previous.offset_bytes()),
                  previous.desc().element_count)
            : std::span<const float>{};
    auto embeddings = prepare_cpu_canvas_embeddings(
        state.model, generation.canvas, probabilities);
    generation.probabilities = {};
    denoising.push_back(
        {i, std::make_unique<DenseTransformerStepPlan>(
                package.decoder, state.kv, state.request, generation.canvas,
                DenseTransformerOutputDemand::FullLogits, std::vector<int>{},
                std::vector<std::shared_ptr<DenseTransformerLayerWorkspace>>{},
                DenseTransformerStepProgression::Committed, nullptr, nullptr,
                ComputationMode::Correctness, nullptr,
                std::vector<DenseTransformerImageEmbedding>{},
                std::move(embeddings))});
  }
  if (!prefixes.empty()) {
    const auto settled =
        execute(package.encoder, prefixes,
                DenseTransformerOutputDemand::NormalizedHiddenStates);
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
      auto &ticket = prefixes[i];
      const auto rows = ticket.plan->logical_positions().size();
      ticket.plan.reset();
      if (!settled[i].is_valid() ||
          members[ticket.member].cancellation.stop_requested()) {
        cancel(ticket.member);
        continue;
      }
      auto &pending = members[ticket.member].session.impl_->pending_rows;
      pending.erase(pending.begin(), pending.begin() + rows);
    }
  }
  if (denoising.empty())
    return results;

  auto logits = execute(package.decoder, denoising,
                        DenseTransformerOutputDemand::FullLogits);
  std::vector<float> uniform(width);
  std::vector<std::int64_t> noise(width);
  for (std::size_t i = 0; i < denoising.size(); ++i) {
    auto &ticket = denoising[i];
    ticket.plan.reset();
    const auto &member = members[ticket.member];
    auto &state = *member.session.impl_;
    auto &generation = *state.generation;
    auto &result = generation.result;
    if (!logits[i].is_valid() || member.cancellation.stop_requested()) {
      cancel(ticket.member);
      continue;
    }
    ++result.denoising_forwards;
    constexpr auto fractional_bits = std::numeric_limits<float>::digits;
    for (auto &draw : uniform)
      draw = std::ldexp(
          static_cast<float>(state.random() >>
                             (std::mt19937_64::word_size - fractional_bits)),
          -fractional_bits);
    fill_noise(state, noise);
    const auto &tensor = logits[i];
    auto scores = std::span<float>(
        reinterpret_cast<float *>(tensor.storage()->host_ptr() +
                                  tensor.offset_bytes()),
        tensor.desc().element_count);
    const auto &policy = state.model.sampling;
    auto sample = sample_canvas(scores, vocabulary, uniform, noise,
                                generation.remaining_steps, policy,
                                state.suppressed_tokens);
    const bool finalized = generation.remaining_steps == 1 ||
                           generation.stability.observe(sample, policy);
    if (member.cancellation.stop_requested()) {
      cancel(ticket.member);
      continue;
    }
    if (!finalized) {
      --generation.remaining_steps;
      generation.canvas = std::move(sample.next);
      generation.probabilities = std::move(logits[i]);
      continue;
    }
    generation.remaining_steps = 0;
    auto &tokens = sample.argmax;
    tokens.resize(std::min(tokens.size(), generation.maximum_new_tokens -
                                              result.tokens.size()));
    const auto &eos = state.model.eos_tokens;
    const auto end = std::find_first_of(tokens.begin(), tokens.end(),
                                        eos.begin(), eos.end());
    if (end != tokens.end()) {
      tokens.erase(end + 1, tokens.end());
      result.status = TextGenerationStatus::EndOfSequence;
    }
    result.tokens.insert(result.tokens.end(), tokens.begin(), tokens.end());
    state.pending_rows = std::move(tokens);
    ++result.completed_canvases;
    if (result.status == TextGenerationStatus::EndOfSequence ||
        result.tokens.size() == generation.maximum_new_tokens)
      finish(ticket.member);
  }
  return results;
}
void CpuGenerationSession::begin_turn(
    std::uint64_t seed, std::vector<std::int64_t> eos_tokens,
    std::vector<std::uint8_t> suppressed_tokens) {
  impl_->check_open();
  if (impl_->generation)
    throw std::logic_error(
        "Cannot start a turn during DiffusionGemma generation");
  impl_->random.seed(seed);
  impl_->model.eos_tokens = std::move(eos_tokens);
  impl_->suppressed_tokens = std::move(suppressed_tokens);
}

bool CpuGenerationSession::can_generate_after(
    std::size_t suffix_tokens, std::size_t maximum_new_tokens) const noexcept {
  const auto capacity = impl_->remaining_context();
  const auto width = impl_->model.canvas_length;
  return maximum_new_tokens && suffix_tokens <= capacity &&
         1 + (maximum_new_tokens - 1) / width <=
             (capacity - suffix_tokens) / width;
}

std::size_t CpuGenerationSession::committed_tokens() const {
  return static_cast<std::size_t>(impl_->kv->committed_tokens());
}

std::size_t CpuGenerationSession::allocated_pages() const noexcept {
  return static_cast<std::size_t>(impl_->manager->used_pages());
}

} // namespace vulformer::diffusion_gemma
