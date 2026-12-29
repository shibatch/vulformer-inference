#include "execution/architectures/paged_transformer/common/dense_transformer_forward.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architecture_semantics/prepared_architecture_semantic_program.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_semantic_plan.hpp"
#include "execution/request_progression/model_execution_request_runtime_controller.hpp"

#include <algorithm>
#include <coroutine>
#include <exception>
#include <stdexcept>
#include <utility>

#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"

#include <condition_variable>
#include <mutex>
#endif

namespace vulformer {
namespace {

#ifdef VULFORMER_ENABLE_VULKAN
// An isolated forward drives the ordinary device provider to its exact
// completion. Readiness publication uses the same notifier contract as serving.
class VulkanForwardSlot final : private ProviderProgressNotifierOwner {
public:
  VulkanForwardSlot(TransformerVulkanBackend &backend,
                    const ServingOperation &entrance)
      : backend_(backend), request_(entrance.unit_identity.request_id),
        epoch_(entrance.request_epoch) {
    backend_.admit_request(request_, epoch_,
                           static_cast<std::size_t>(entrance.token_count));
    backend_.bind_attention_readiness_signal(make_provider_progress_notifier(
        this, [](void *context, ProviderProgressNotifier::Publication publish,
                 void *data) noexcept {
          auto &slot = *static_cast<VulkanForwardSlot *>(context);
          // Serialize publication with the waiter to avoid a lost wake.
          // Publication takes the provider queue lock and may scan the Q
          // queued routes when diagnostics are active. It never waits for a
          // fence.
          std::lock_guard lock(slot.mutex_);
          if (publish(data))
            slot.ready_.notify_one();
        }));
  }

  ~VulkanForwardSlot() {
    backend_.bind_attention_readiness_signal({});
    backend_.release_request(request_, epoch_);
  }

  void finish_layer(const ServingOperation &operation) {
    std::optional<ProviderReadyRoute> route;
    {
      // The condition variable releases this lock while waiting. Each
      // predicate claims the queue front in O(1), nesting only the provider
      // queue lock. Continuation and device work follow after unlock.
      std::unique_lock lock(mutex_);
      ready_.wait(lock, [&] {
        route = backend_.claim_attention_ready_route();
        return route.has_value();
      });
    }
    if (!backend_.attention_ready_operation_matches(*route, operation) ||
        backend_.resume_layer(*route) !=
            TransformerVulkanLayerResume::Completed)
      throw std::logic_error("Dense forward Vulkan completed another layer");
    backend_.complete_layer_continuation(
        std::span(&operation, 1), operation.unit_identity.unit_index - 1);
  }

private:
  TransformerVulkanBackend &backend_;
  ModelExecutionRequestId request_;
  std::uint64_t epoch_;
  std::mutex mutex_;
  std::condition_variable ready_;
};
#endif

} // namespace

struct DenseTransformerForwardBatch::Forward {
  struct promise_type;
  using Handle = std::coroutine_handle<promise_type>;

  struct promise_type {
    std::span<const DenseTransformerPhysicalMember> pending;
    std::span<DenseTransformerUnitResult> completion;
    std::optional<std::vector<TensorHandle>> outputs;
    std::exception_ptr failure;

    Forward get_return_object() noexcept {
      return Forward(Handle::from_promise(*this));
    }
    std::suspend_always initial_suspend() noexcept { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    void return_value(std::vector<TensorHandle> value) noexcept {
      outputs.emplace(std::move(value));
    }
    void unhandled_exception() noexcept { failure = std::current_exception(); }

    struct WaitForRound {
      std::span<DenseTransformerUnitResult> &completion;
      bool await_ready() const noexcept { return false; }
      void await_suspend(Handle) const noexcept {}
      std::span<DenseTransformerUnitResult> await_resume() const noexcept {
        return std::exchange(completion, {});
      }
    };

    WaitForRound yield_value(
        std::span<const DenseTransformerPhysicalMember> round) noexcept {
      pending = round;
      return {completion};
    }
  };

  explicit Forward(Handle frame) noexcept : frame(frame) {}
  Forward(Forward &&other) noexcept : frame(std::exchange(other.frame, {})) {}
  ~Forward() {
    if (frame)
      frame.destroy();
  }

  void resume() {
    frame.promise().pending = {};
    frame.resume();
    if (const auto &failure = frame.promise().failure)
      std::rethrow_exception(failure);
  }

  Handle frame;
};

DenseTransformerForwardBatch::DenseTransformerForwardBatch(
    const DenseTransformerExecutionModel &model,
    std::span<const DenseTransformerForwardMember> members,
    ServingExecutionDomain domain, std::size_t maximum_members,
    std::size_t maximum_rows)
    : forward_(std::make_unique<Forward>(
          run(model, {members.begin(), members.end()}, domain, maximum_members,
              maximum_rows))) {
  forward_->resume();
}

DenseTransformerForwardBatch::~DenseTransformerForwardBatch() {
  if (!forward_->frame.done())
    process_fatal_invariant("Dense forward destroyed with an unsettled round");
}

std::span<const DenseTransformerPhysicalMember>
DenseTransformerForwardBatch::pending_round() const noexcept {
  return forward_->frame.promise().pending;
}

void DenseTransformerForwardBatch::complete_round(
    std::span<DenseTransformerUnitResult> results) {
  const auto round = pending_round();
  if (round.empty() || results.size() != round.size())
    process_fatal_invariant("Dense forward completion cardinality");
  forward_->frame.promise().completion = results;
  forward_->resume();
}

std::vector<TensorHandle> DenseTransformerForwardBatch::take_outputs() {
  auto &outputs = forward_->frame.promise().outputs;
  if (!outputs)
    process_fatal_invariant("Dense forward output is not available");
  auto value = std::move(*outputs);
  outputs.reset();
  return value;
}

DenseTransformerForwardBatch::Forward DenseTransformerForwardBatch::run(
    const DenseTransformerExecutionModel &model,
    std::vector<DenseTransformerForwardMember> input,
    ServingExecutionDomain domain, std::size_t maximum_members,
    std::size_t maximum_rows) {
  std::vector<TensorHandle> output(input.size());
  if (input.empty())
    co_return output;

  struct MemberState {
    std::size_t index;
    RequestId request;
    std::unique_ptr<ModelExecutionRequestRuntimeController> progression;
    std::optional<ServingUnitStart> unit;
    std::optional<PendingModelOperation> pending;
  };
  std::vector<MemberState> active;
  active.reserve(input.size());
  int maximum_end = 0;
  int packed_rows = 0;
  for (std::size_t index = 0; index < input.size(); ++index) {
    const auto &entry = input[index];
    if (entry.cancellation.stop_requested())
      continue;
    const auto positions = entry.plan.logical_positions();
    if (positions.empty() ||
        entry.plan.read_only_canvas() != input.front().plan.read_only_canvas())
      throw std::invalid_argument("Dense forward batch modes differ");
    const RequestId request{entry.request.raw_id()};
    if (std::any_of(active.begin(), active.end(), [&](const auto &other) {
          return other.request == request;
        }))
      throw std::invalid_argument("Dense forward reused a request identity");
    const auto rows = checked::try_narrow<int>(positions.size());
    if (!rows)
      throw std::length_error("Dense forward member rows are unrepresentable");
    const auto packed = checked::try_add(packed_rows, rows.value());
    if (!packed)
      throw std::length_error("Dense forward packed rows are unrepresentable");
    packed_rows = packed.value();
    maximum_end = std::max(maximum_end, positions.back() + 1);
    active.push_back({index, request, {}, {}, {}});
  }
  if (active.empty())
    co_return output;
  if (active.size() > maximum_members ||
      static_cast<std::size_t>(packed_rows) > maximum_rows)
    throw std::length_error("Dense forward batch exceeds physical capacity");
  if (domain == ServingExecutionDomain::Device && active.size() != 1)
    throw std::invalid_argument(
        "Standalone device forward requires one member");

  const auto member_count = checked::try_narrow<int>(active.size()).value();
  ServingRequestSlotTokenReservations slots(member_count, maximum_end);
  const ServingDeviceRoundLimits shape{member_count, packed_rows};
  ServingSchedulerCore scheduler({packed_rows}, slots);
  std::vector<DenseTransformerPhysicalMember> physical_members(active.size());

  // All validated input members are granted together. The cohort is fixed
  // from here through the final layer and finalization.
  try {
    for (auto &member : active) {
      auto &plan = input[member.index].plan;
      member.progression = plan.take_request_progression();
      scheduler.submit({member.request, plan.logical_positions().back() + 1, 0,
                        static_cast<int>(model.config().layer_count),
                        model.model_instance(),
                        ServingUnitSequenceKind::CanonicalModel,
                        ServingKvReleaseOwner::Scheduler,
                        ServingCompletionControl::ExternallyFinalized,
                        plan.logical_positions().front()});
    }

    const auto find = [&](RequestId request) -> MemberState & {
      const auto member =
          std::find_if(active.begin(), active.end(), [&](const auto &state) {
            return state.request == request;
          });
      if (member == active.end())
        process_fatal_invariant("Dense forward returned another request");
      return *member;
    };

    for (std::size_t unit_index = 0;
         unit_index <= model.config().layer_count + 1; ++unit_index) {
      for (std::size_t i = 0; i < active.size(); ++i) {
        const auto next = scheduler.poll_next_unit_start();
        if (next.status != ServingSchedulerPollStatus::UnitStartReady)
          process_fatal_invariant("Dense forward unit is not ready");
        const auto &unit = *next.unit_start;
        auto &member = find(unit.request);
        if (member.unit)
          process_fatal_invariant("Dense forward unit was already claimed");
        input[member.index].plan.semantic_program().start_current_unit(
            *member.progression);
        member.pending = member.progression->get_pending_operation();
        member.unit = unit;
        const auto operation = scheduler.publish_current_unit_operation(
            unit, *member.pending, domain);
        const auto positions = input[member.index].plan.logical_positions();
        if (operation.unit_identity.unit_index != unit_index ||
            operation.logical_token_begin != positions.front() ||
            operation.token_count != static_cast<int>(positions.size()))
          process_fatal_invariant("Dense forward changed a granted row range");
        physical_members[&member - active.data()] = {
            operation,
            std::get<DenseTransformerUnitRequest>(member.pending->payload)
                .prepared};
      }

      const auto validate_claim = [&](const auto &poll) {
        if (!poll.round || poll.round->members.size() != active.size())
          process_fatal_invariant("Dense forward round changed membership");
        for (const auto &claimed : poll.round->members) {
          const auto &member = find(claimed.operation.request);
          if (physical_members[&member - active.data()].serving_operation !=
              claimed.operation)
            process_fatal_invariant(
                "Dense forward claim changed row authority");
        }
      };
      if (domain == ServingExecutionDomain::Device)
        validate_claim(scheduler.poll_next_device_round(shape));
      else
        validate_claim(scheduler.poll_next_cpu_round(shape));

      auto results = co_yield std::span<const DenseTransformerPhysicalMember>(
          physical_members);
      for (std::size_t i = 0; i < active.size(); ++i) {
        auto &member = active[i];
        const auto &operation = physical_members[i].serving_operation;
        auto delivery = ModelExecutionUnitDelivery::bind(
            *member.progression, operation.unit_identity.request_id,
            operation.unit_identity, member.pending->sequence, false);
        delivery.deliver(std::move(results[i]));
        if (scheduler.complete_operation(operation) !=
            ServingCompletionDisposition::Applied)
          process_fatal_invariant("Dense forward completion is stale");
        scheduler.complete_current_unit(*member.unit);
        member.unit.reset();
        member.pending.reset();
        if (!delivery.terminal)
          continue;
        const auto &entry = input[member.index];
        if (entry.cancellation.stop_requested()) {
          (void)scheduler.cancel(member.request);
        } else {
          entry.plan.validate_commit_preflight();
          entry.plan.commit_prevalidated();
          scheduler.finish_request(member.request, 1);
          output[member.index] = std::move(delivery.logits);
        }
        (void)scheduler.take_terminal_request(member.request);
      }
    }
    for (const auto &member : active)
      if (member.progression->state() !=
          ModelExecutionRequestRuntimeState::Terminal)
        process_fatal_invariant("Dense forward did not terminate");
  } catch (...) {
    process_fatal_current_exception("Admitted dense forward", {});
  }
  co_return output;
}

std::vector<TensorHandle> execute_dense_transformer_forward_batch(
    const DenseTransformerExecutionModel &model,
    std::span<const DenseTransformerForwardMember> input,
    CpuExecutionProducer *producer, std::atomic<std::uint64_t> &next_group,
    DenseTransformerPhysicalExecutionContext &physical) {
#ifdef VULFORMER_ENABLE_VULKAN
  const auto domain = physical.vulkan_backend ? ServingExecutionDomain::Device
                                              : ServingExecutionDomain::Cpu;
#else
  constexpr auto domain = ServingExecutionDomain::Cpu;
#endif
  DenseTransformerForwardBatch forward(
      model, input, domain, physical.max_members, physical.max_packed_rows);
#ifdef VULFORMER_ENABLE_VULKAN
  std::optional<VulkanForwardSlot> device;
#endif
  std::vector<DenseTransformerUnitResult> completed;
  completed.reserve(input.size());
  try {
#ifdef VULFORMER_ENABLE_VULKAN
    const auto first = forward.pending_round();
    if (physical.vulkan_backend && !first.empty())
      device.emplace(*physical.vulkan_backend, first.front().serving_operation);
#endif
    for (auto round = forward.pending_round(); !round.empty();
         round = forward.pending_round()) {
      const auto &operation = round.front().serving_operation;
      const auto unit_index = operation.unit_identity.unit_index;
      DenseTransformerPhysicalObservation observation;
      execute_dense_transformer_unit_round(unit_index ? producer : nullptr,
                                           next_group, round, physical,
                                           observation, completed);
#ifdef VULFORMER_ENABLE_VULKAN
      if (observation.vulkan_attention_deferred && device) {
        device->finish_layer(operation);
        completed.push_back({round.front().prepared->output().tensor()});
      }
#endif
      forward.complete_round(completed);
    }
  } catch (...) {
    process_fatal_current_exception("Admitted dense forward execution", {});
  }
  return forward.take_outputs();
}

TensorHandle execute_dense_transformer_forward(
    const DenseTransformerExecutionModel &model, DenseTransformerStepPlan &plan,
    ModelExecutionRequestId request, CpuExecutionProducer *producer,
    std::atomic<std::uint64_t> &next_group,
    DenseTransformerPhysicalExecutionContext &physical,
    std::stop_token cancellation) {
  const DenseTransformerForwardMember member{plan, request, cancellation};
  auto outputs = execute_dense_transformer_forward_batch(
      model, std::span(&member, 1), producer, next_group, physical);
  return std::move(outputs.front());
}

} // namespace vulformer
