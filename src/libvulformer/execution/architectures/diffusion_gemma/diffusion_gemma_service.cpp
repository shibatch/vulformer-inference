#include "execution/architectures/diffusion_gemma/diffusion_gemma_service.hpp"

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_capacity.hpp"
#include "execution/cpu_provider/cpu_physical_batcher.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/service_runtime/bounded_service_runnable_executor.hpp"
#include "execution/service_runtime/bounded_service_state.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"
#include "kv/request_paged_kv_state.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <limits>
#include <utility>

namespace vulformer::diffusion_gemma {
namespace {

using RetentionStatus = RetainedContinuationStore::Status;

[[noreturn]] void reject_capacity(const char *message,
                                  ServiceCapacityCause cause) {
  throw ServiceCapacityRejection(cause, message);
}

class RetainedSession final : public RetainedKvMaterialization {
public:
  explicit RetainedSession(std::unique_ptr<CpuGenerationSession> session)
      : session(std::move(session)) {}

  std::size_t processed_tokens() const noexcept override {
    return session->committed_tokens();
  }

  std::unique_ptr<CpuGenerationSession> session;
};

enum class Phase { Prefill, Canvas, Publish, Finish };
enum class Ingress { Live, Cancelled, Completing, Terminal };

struct Request {
  ProductionServiceSubmission submission;
  ProductionServiceResult result;
  RetainedContinuationStore::Checkout parent;
  RetainedContinuationStore::Reservation retention;
  std::unique_ptr<CpuGenerationSession> session;
  std::vector<std::uint8_t> suppressed_tokens;
  std::stop_source stop;
  std::atomic<Ingress> ingress = Ingress::Live;
  std::atomic<std::uint64_t> resume_generation = 0;
  std::size_t prompt_offset = 0;
  std::size_t next_image = 0;
  std::size_t publication_offset = 0;
  std::optional<std::uint64_t> blocked_at;
  std::atomic<Phase> phase = Phase::Prefill;
  std::atomic<std::size_t> resident_pages = 0;
};

struct Work {
  std::vector<std::shared_ptr<Request>> members;
  BoundedServiceCoordinator::SettlementReservation settlement;
};

class CpuService final : public ProductionServiceBackend {
  using Executor = BoundedServiceRunnableExecutor<Work>;

  class Prepared final : public ProductionServicePreparedBatch {
  public:
    Prepared(CpuService &service, std::size_t size) : service(service) {
      requests.reserve(size);
      handles.reserve(size);
      reservations.reserve(size);
    }

    std::vector<ProductionServiceHandle> commit() override {
      if (attempted)
        process_fatal_invariant("DiffusionGemma batch committed twice");
      attempted = true;
      BoundedServiceSynchronousCall call{
          .action =
              [](void *opaque) {
                auto &batch = *static_cast<Prepared *>(opaque);
                batch.service.admit(batch.requests);
              },
          .context = this};
      std::uint64_t sequence = 0;
      service.coordinator_.publish_pending_batch(
          reservations, {BoundedServiceSynchronousCall::execute, &call},
          sequence);
      call.wait();
      return std::move(handles);
    }

    CpuService &service;
    std::vector<std::shared_ptr<Request>> requests;
    std::vector<ProductionServiceHandle> handles;
    std::vector<BoundedServiceCoordinator::PendingReservation> reservations;
    bool attempted = false;
  };

public:
  explicit CpuService(CpuServiceConfig config)
      : config_(std::move(config)),
        metadata_{
            .model_kind = ProductionEngineModelKind::DiffusionGemma,
            .model_instance = config_.model.encoder->model_instance(),
            .model_id = "diffusion_gemma",
            .model_revision = {},
            .maximum_sequence_length =
                config_.generation.maximum_context_tokens,
            .vocabulary_size = config_.model.encoder->config().vocabulary_size,
            .max_pending_submissions = config_.pending_submissions,
            .max_completed_results = config_.completed_results,
            .tokenizer_vocabulary =
                ProductionServiceMetadata::TokenizerVocabularyBinding::Prefix},
        runtime_(make_cpu_generation_runtime(config_.model, config_.generation,
                                             config_.limits.batch_members)),
        retained_(config_.retention), requests_(config_.completed_results),
        active_limit_(config_.active_requests),
        coordinator_(
            derive_bounded_service_mailbox_requirements(
                config_.active_requests, config_.pending_submissions, 0,
                config_.completed_results),
            {.context = this,
             .request_control =
                 [](void *, std::size_t) noexcept {
                   process_fatal_invariant(
                       "unexpected DiffusionGemma request control lane");
                 },
             // All provider work settles through the batch envelope.
             // This lane is the local wake from public ingress.
             .execution_ready = [](void *, std::size_t,
                                   std::uint64_t) noexcept {},
             .after_event =
                 [](void *opaque) noexcept {
                   static_cast<CpuService *>(opaque)->schedule();
                 },
             .drained_after_close =
                 [](void *opaque) noexcept {
                   const auto &service = *static_cast<CpuService *>(opaque);
                   return service.closing_ && !service.busy_ &&
                          !service.activity_->active();
                 },
             .stopped = [](void *) noexcept {}}),
        executor_(1, runtime_, this, &CpuService::execute) {
    executor_.start();
    try {
      coordinator_.launch();
    } catch (...) {
      executor_.close();
      executor_.join();
      throw;
    }
  }

  ~CpuService() override { shutdown(); }

  const ProductionServiceMetadata &metadata() const noexcept override {
    return metadata_;
  }

  std::shared_ptr<const ServiceExecutionActivity>
  execution_activity() const noexcept override {
    return activity_;
  }

  std::shared_ptr<const ServiceTokenThroughput>
  token_throughput() const override {
    return throughput_;
  }

  std::unique_ptr<ProductionServicePreparedBatch>
  prepare_batch(std::vector<ProductionServiceSubmission> submissions,
                std::stop_token cancelled) override {
    auto batch = std::make_unique<Prepared>(*this, submissions.size());
    for (auto &submission : submissions) {
      const auto unsupported =
          generation_needs_full_logits(submission.generation);
      if (unsupported)
        throw ContinuationReferenceRejected(
            "DiffusionGemma does not yet support per-token constraints, raw "
            "logit observation, or teacher forcing");
      if (cancelled.stop_requested())
        reject_capacity("DiffusionGemma admission cancelled",
                        ServiceCapacityCause::Transient);
      auto credit = coordinator_.try_reserve_pending();
      if (!credit)
        reject_capacity("DiffusionGemma admission queue is full",
                        ServiceCapacityCause::Transient);
      batch->reservations.push_back(std::move(*credit));
      auto request = prepare_request(std::move(submission));
      batch->handles.push_back(request->result.handle);
      batch->requests.push_back(std::move(request));
    }
    return batch;
  }

  ExecutionSlotCapacity reserve_execution_slots(std::size_t target) override {
    struct Growth {
      CpuService &service;
      std::size_t target;
    } growth{*this, target};
    BoundedServiceSynchronousCall call{
        .action =
            [](void *opaque) {
              auto &growth = *static_cast<Growth *>(opaque);
              auto &service = growth.service;
              {
                // O(C) pointer-only registry growth. Numerical work never holds
                // this mutex. Existing indices and shared owners stay valid.
                std::lock_guard lock(service.registry_mutex_);
                if (growth.target > service.requests_.size())
                  service.requests_.resize(growth.target);
              }
              service.coordinator_.reserve_request_slots(
                  growth.target, growth.target, growth.target);
              service.active_limit_ =
                  std::max(service.active_limit_, growth.target);
            },
        .context = &growth};
    if (!coordinator_.publish_snapshot(
            {BoundedServiceSynchronousCall::execute, &call}))
      return ExecutionSlotCapacity::Busy;
    try {
      call.wait();
    } catch (const std::bad_alloc &) {
      return ExecutionSlotCapacity::InsufficientMemory;
    }
    return ExecutionSlotCapacity::Available;
  }

  ExecutionSlotRetirement reclaim_idle_execution_slots(std::size_t current,
                                                        std::size_t minimum) override {
    struct Reclaim {
      CpuService &service;
      std::size_t remaining;
      std::size_t minimum;
    } reclaim{*this, current, minimum};
    BoundedServiceSynchronousCall call{
        .action =
            [](void *opaque) {
              auto &claim = *static_cast<Reclaim *>(opaque);
              auto &service = claim.service;
              if (service.active_limit_ == claim.remaining &&
                  claim.remaining >
                      std::max<std::size_t>(
                          {1, claim.minimum, service.activity_->active()}))
                service.active_limit_ = --claim.remaining;
            },
        .context = &reclaim};
    if (coordinator_.publish_snapshot(
            {BoundedServiceSynchronousCall::execute, &call}))
      call.wait();
    return reclaim.remaining < current ? ExecutionSlotRetirement::Retired
                                       : ExecutionSlotRetirement::Unavailable;
  }

  void start() override {
    BoundedServiceSynchronousCall call{
        .action =
            [](void *opaque) {
              static_cast<CpuService *>(opaque)->started_ = true;
            },
        .context = this};
    coordinator_.publish_start({BoundedServiceSynchronousCall::execute, &call});
    call.wait();
  }

  bool cancel(ProductionServiceHandle handle) override {
    auto request = find(handle);
    if (!request)
      return false;
    auto state = Ingress::Live;
    if (!request->ingress.compare_exchange_strong(state, Ingress::Cancelled))
      return false;
    request->stop.request_stop();
    coordinator_.notify_local_if_running();
    return true;
  }

  void resume_progress(ProductionServiceHandle handle) noexcept override {
    if (auto request = find(handle)) {
      if (request->resume_generation.fetch_add(1) ==
          std::numeric_limits<std::uint64_t>::max())
        process_fatal_invariant("DiffusionGemma progress generation exhausted");
      coordinator_.notify_local_if_running();
    }
  }

  std::optional<ProductionServiceResult>
  wait_result(ProductionServiceHandle handle) override {
    std::shared_ptr<Request> request;
    {
      // O(result capacity) lookup and O(1) withdrawal of the exact terminal
      // owner. The CV releases this mutex while waiting. User input and
      // projected image buffers are destroyed after leaving the lock.
      std::unique_lock lock(registry_mutex_);
      const auto found = find_locked(handle);
      if (found == requests_.end())
        return std::nullopt;
      const auto slot = static_cast<std::size_t>(found - requests_.begin());
      request = *found;
      retired_.wait(lock, [&] {
        return requests_[slot] != request ||
               request->ingress == Ingress::Terminal;
      });
      if (requests_[slot] != request)
        return std::nullopt;
      requests_[slot].reset();
    }
    return std::move(request->result);
  }

  void set_completion_callback(CompletionCallback callback) override {
    completion_ = std::move(callback);
  }

  void set_progress_callback(ProgressCallback callback) override {
    progress_ = std::move(callback);
  }

  ProductionServiceSnapshot snapshot() const override {
    const auto runtime = runtime_->snapshot();
    ProductionServiceSnapshot snapshot;
    snapshot.admitted_requests = admitted_.load();
    snapshot.prefill_tokens = prefilled_.load();
    snapshot.generated_tokens = generated_.load();
    snapshot.executing = activity_->active();
    snapshot.runtime_workers = runtime.worker_count;
    snapshot.runtime_live_workers = runtime.live_workers;
    snapshot.evidence = std::make_shared<
        const ProductionTypedServiceSnapshotEvidence<CpuServiceBatchEvidence>>(
        CpuServiceBatchEvidence{largest_prefill_.load(),
                                largest_canvas_.load()});
    // O(result capacity) metadata only. Numerical workers own cache mutation.
    std::lock_guard lock(registry_mutex_);
    const auto layers = config_.model.config().layer_count;
    for (const auto &request : requests_) {
      if (!request)
        continue;
      if (request->ingress == Ingress::Terminal) {
        ++snapshot.retained_results;
        continue;
      }
      const auto pages =
          request->resident_pages.load(std::memory_order_relaxed);
      if (pages) {
        snapshot.resident_cpu_kv_pages += pages * layers;
        snapshot.resident_cpu_kv_layers += layers;
        snapshot.resident_cpu_kv_model_layers = layers;
        snapshot.active_cpu_kv_model_layers = layers;
      }
    }
    return snapshot;
  }

  std::string request_diagnostics(ProductionServiceHandle handle) override {
    const auto request = find(handle);
    if (!request)
      return "DiffusionGemma request is no longer active";
    if (request->ingress != Ingress::Live)
      return "DiffusionGemma request is retiring";
    const char *phase = nullptr;
    switch (request->phase.load(std::memory_order_acquire)) {
    case Phase::Prefill:
      phase = "prefill";
      break;
    case Phase::Canvas:
      phase = "denoising canvas";
      break;
    case Phase::Publish:
      phase = "publishing completed canvas";
      break;
    case Phase::Finish:
      phase = "settling completed request";
      break;
    }
    return std::string("DiffusionGemma ") + phase +
           ", CPU KV pages=" + std::to_string(request->resident_pages.load());
  }

  bool release_continuation(RetainedContinuationStore::Handle handle) override {
    return retained_.release(handle);
  }

  void shutdown() override {
    if (coordinator_.stopped())
      return;
    BoundedServiceSynchronousCall call{
        .action =
            [](void *opaque) {
              auto &service = *static_cast<CpuService *>(opaque);
              service.closing_ = true;
              // The coordinator is the only slot writer. Public collectors can
              // withdraw a terminal slot, so copy each owner under the registry
              // lock and issue cooperative cancellation outside that lock.
              for (std::size_t i = 0; i < service.requests_.size(); ++i) {
                std::shared_ptr<Request> request;
                {
                  std::lock_guard lock(service.registry_mutex_);
                  request = service.requests_[i];
                }
                if (request && request->ingress == Ingress::Live)
                  request->stop.request_stop();
              }
            },
        .context = this};
    coordinator_.publish_close({BoundedServiceSynchronousCall::execute, &call});
    call.wait();
    coordinator_.join();
    executor_.close();
    executor_.join();
    retained_.close();
    if (runtime_->shutdown() != CpuShutdownStatus::Complete)
      process_fatal_invariant("DiffusionGemma CPU runtime failed to drain");
  }

private:
  std::shared_ptr<Request> prepare_request(ProductionServiceSubmission input) {
    auto request = std::make_shared<Request>();
    request->submission = std::move(input);
    const auto &submission = request->submission;
    const auto &generation = submission.generation;
    request->result.handle = {submission.request_id, 1};
    request->result.prompt_token_count = submission.prompt.size();

    const auto vocabulary = metadata_.vocabulary_size;
    if (!submission.request_id.is_valid() || submission.prompt.empty() ||
        std::any_of(submission.prompt.begin(), submission.prompt.end(),
                    [vocabulary](auto token) {
                      return token < 0 ||
                             static_cast<std::uint64_t>(token) >= vocabulary;
                    }))
      throw ContinuationReferenceRejected(
          "Invalid DiffusionGemma token prompt");

    std::size_t previous_image_end = 0;
    for (const auto &image : generation.image_embeddings) {
      const auto &shape = image.rows.desc().shape;
      if (!image.rows.is_valid() || image.rows.place() != Place::local_cpu() ||
          image.rows.desc().dtype != TensorDType::Float32 ||
          shape.size() != 2 || shape[0] <= 0 ||
          static_cast<std::size_t>(shape[1]) !=
              config_.model.config().hidden_width ||
          static_cast<std::size_t>(shape[0]) >
              config_.generation.prefill_chunk_rows ||
          image.first_row < previous_image_end ||
          image.first_row > submission.prompt.size() ||
          static_cast<std::size_t>(shape[0]) >
              submission.prompt.size() - image.first_row)
        throw ContinuationReferenceRejected(
            "Invalid DiffusionGemma projected image prefill range");
      previous_image_end = image.first_row + shape[0];
    }
    if (!generation.suppressed_token_ids.empty()) {
      request->suppressed_tokens.resize(vocabulary);
      for (const auto token : generation.suppressed_token_ids) {
        if (token < 0 || static_cast<std::uint64_t>(token) >= vocabulary)
          throw ContinuationReferenceRejected(
              "Invalid DiffusionGemma suppressed token index");
        request->suppressed_tokens[token] = 1;
      }
      if (generation.suppressed_token_ids.size() == vocabulary)
        throw ContinuationReferenceRejected(
            "DiffusionGemma needs an allowed output token");
    }
    request->session = std::make_unique<CpuGenerationSession>(
        config_.model, config_.generation, 0, runtime_);
    if (!request->session->can_generate_after(submission.prompt.size(),
                                              generation.max_new_tokens))
      reject_capacity(
          "DiffusionGemma prompt and rounded canvases exceed the model context",
          ServiceCapacityCause::Permanent);
    request->result.generated_token_ids.reserve(generation.max_new_tokens);
    if (!generation.image_embeddings.empty() &&
        (generation.parent_continuation || submission.retention_identity))
      throw ContinuationReferenceRejected(
          "DiffusionGemma image turns require their original image history");
    if (generation.parent_continuation) {
      auto parent = retained_.checkout(generation.parent_continuation);
      if (parent.status == RetentionStatus::Busy)
        reject_capacity(
            "DiffusionGemma continuation already has an active child",
            ServiceCapacityCause::Transient);
      if (parent.status != RetentionStatus::Ready)
        throw ContinuationReferenceRejected(
            "DiffusionGemma continuation is unavailable");
      request->parent = std::move(parent.checkout);
    }
    if (submission.retention_identity) {
      auto reservation = retained_.reserve(*submission.retention_identity,
                                           submission.prompt.size() +
                                               generation.max_new_tokens);
      if (reservation.status != RetentionStatus::Ready)
        reject_capacity("DiffusionGemma retained history capacity exhausted",
                        reservation.status == RetentionStatus::CapacityExceeded
                            ? ServiceCapacityCause::Permanent
                            : ServiceCapacityCause::Transient);
      request->retention = std::move(reservation.reservation);
    }
    return request;
  }

  void admit(const std::vector<std::shared_ptr<Request>> &requests) {
    // O(C+B*C) validation and fixed-slot publication for reservoir C and batch
    // B. No model work, allocations, or consumer callbacks under this mutex.
    std::lock_guard lock(registry_mutex_);
    if (requests.size() > active_limit_ - activity_->active())
      reject_capacity("DiffusionGemma execution slots are occupied",
                      ServiceCapacityCause::Transient);
    const auto available =
        std::count(requests_.begin(), requests_.end(), nullptr);
    if (requests.size() > static_cast<std::size_t>(available))
      reject_capacity("DiffusionGemma completed results need collection",
                      ServiceCapacityCause::Transient);
    for (const auto &request : requests)
      if (find_locked(request->result.handle) != requests_.end())
        process_fatal_invariant("DiffusionGemma admitted duplicate request");
    auto slot = requests_.begin();
    for (const auto &request : requests) {
      slot = std::find(slot, requests_.end(), nullptr);
      *slot++ = request;
      activity_->begin();
    }
    admitted_.fetch_add(requests.size());
  }

  using Registry = std::vector<std::shared_ptr<Request>>;

  Registry::iterator find_locked(ProductionServiceHandle handle) {
    return std::find_if(requests_.begin(), requests_.end(),
                        [&](const auto &request) {
                          return request && request->result.handle == handle;
                        });
  }

  std::shared_ptr<Request> find(ProductionServiceHandle handle) {
    // O(result capacity) lookup, with no wait for computation in this lock.
    std::lock_guard lock(registry_mutex_);
    const auto it = find_locked(handle);
    return it == requests_.end() ? nullptr : *it;
  }

  void schedule() noexcept {
    if (busy_)
      return;
    Work work;
    work.members.reserve(config_.limits.batch_members);
    {
      // O(result capacity) metadata scan. One rotation makes a new prefill,
      // a streaming consumer, and a multi-canvas generation share progress.
      std::lock_guard lock(registry_mutex_);
      for (std::size_t i = 0; i < requests_.size(); ++i) {
        const auto slot = (next_slot_ + i) % requests_.size();
        const auto &request = requests_[slot];
        if (!request || request->ingress == Ingress::Terminal)
          continue;
        if (!closing_ && request->ingress == Ingress::Live &&
            (!started_ ||
             request->blocked_at == request->resume_generation.load()))
          continue;
        work.members.push_back(request);
        if (work.members.size() == config_.limits.batch_members) {
          next_slot_ = (slot + 1) % requests_.size();
          break;
        }
      }
    }
    if (work.members.empty())
      return;
    const auto &first = work.members.front()->result.handle;
    auto settlement = coordinator_.try_acquire_settlement(
        first.request_id.raw_id(), first.request_epoch);
    if (!settlement)
      return; // The previous settlement returns its credit and wakes us.
    work.settlement = std::move(*settlement);
    busy_ = true;
    executor_.publish_authorized(std::move(work));
  }

  std::optional<CpuPrefillBatchMember> prepare_prefill(Request &request) {
    auto &input = request.submission;
    if (!request.prompt_offset) {
      if (request.parent && input.retention_identity &&
          request.parent.identity() == *input.retention_identity) {
        const auto previous = request.parent.tokens();
        if (previous.size() <= input.prompt.size() &&
            std::equal(previous.begin(), previous.end(),
                       input.prompt.begin())) {
          auto cache = request.parent.take_materialization();
          if (cache) {
            auto &owner = static_cast<RetainedSession &>(*cache);
            request.result.reused_prompt_tokens = owner.processed_tokens();
            request.session = std::move(owner.session);
            request.prompt_offset = previous.size();
          }
        }
      }
      const auto &generation = input.generation;
      request.session->begin_turn(
          generation.basic_sampling.seed.value_or(input.request_id.raw_id()),
          std::vector<std::int64_t>(generation.eos_token_ids.begin(),
                                    generation.eos_token_ids.end()),
          std::move(request.suppressed_tokens));
    }
    auto count = std::min({config_.generation.prefill_chunk_rows,
                           config_.model.canvas_length,
                           input.prompt.size() - request.prompt_offset});
    std::optional<TensorHandle> projected;
    const auto &images = input.generation.image_embeddings;
    if (request.next_image < images.size()) {
      const auto &image = images[request.next_image];
      if (image.first_row == request.prompt_offset) {
        projected = image.rows;
        count = static_cast<std::size_t>(image.rows.desc().shape.front());
        ++request.next_image;
      } else {
        count = std::min(count, image.first_row - request.prompt_offset);
      }
    }
    if (!count) {
      request.phase = Phase::Canvas;
      return std::nullopt;
    }
    return CpuPrefillBatchMember{
        *request.session,
        std::span(input.prompt).subspan(request.prompt_offset, count),
        request.stop.get_token(), std::move(projected)};
  }

  void advance_prefill(Request &request, std::size_t count) {
    request.resident_pages.store(request.session->allocated_pages(),
                                 std::memory_order_relaxed);
    prefilled_.fetch_add(count);
    throughput_->record(count, 0);
    request.prompt_offset += count;
    if (request.prompt_offset == request.submission.prompt.size())
      request.phase = Phase::Canvas;
  }

  static void observe_batch_size(std::atomic<std::size_t> &largest,
                                 std::size_t members) noexcept {
    // Only the current numerical worker owns this counter's update.
    largest.store(std::max(members, largest.load(std::memory_order_relaxed)),
                  std::memory_order_relaxed);
  }

  bool try_publish(Request &request) {
    auto &result = request.result;
    while (request.publication_offset < result.generated_token_ids.size() &&
           request.ingress == Ingress::Live) {
      const auto generation = request.resume_generation.load();
      const auto token =
          result.generated_token_ids[request.publication_offset++];
      if (progress_ && !progress_(result.handle.request_id.raw_id(), token)) {
        request.blocked_at = generation;
        return false;
      }
    }
    request.blocked_at.reset();
    return true;
  }

  void compute(Work &work) {
    std::vector<Request *> canvas;
    std::vector<CpuGenerationBatchMember> members;
    std::vector<Request *> prefill_requests;
    std::vector<CpuPrefillBatchMember> prefill;
    prefill_requests.reserve(work.members.size());
    prefill.reserve(work.members.size());
    canvas.reserve(work.members.size());
    members.reserve(work.members.size());
    for (auto &request : work.members) {
      if (request->ingress != Ingress::Live || closing_)
        continue;
      switch (request->phase) {
      case Phase::Prefill:
        if (auto chunk = prepare_prefill(*request)) {
          // An image can exceed the per-member text width. This executes
          // its exact image chunk within the separately funded row ceiling.
          if (chunk->tokens.size() > config_.model.canvas_length) {
            const auto output = chunk->session.prefill(
                chunk->tokens, chunk->cancellation, std::move(chunk->image));
            if (output.is_valid())
              advance_prefill(*request, chunk->tokens.size());
            observe_batch_size(largest_prefill_, 1);
          } else {
            prefill_requests.push_back(request.get());
            prefill.push_back(std::move(*chunk));
          }
        }
        break;
      case Phase::Canvas:
        canvas.push_back(request.get());
        members.emplace_back(CpuGenerationBatchMember{
            *request->session,
            std::min(config_.model.canvas_length,
                     request->submission.generation.max_new_tokens -
                         request->result.generated_token_ids.size()),
            request->stop.get_token()});
        break;
      case Phase::Publish:
      case Phase::Finish:
        break;
      }
    }
    const auto encoded = CpuGenerationSession::prefill_batch(prefill);
    observe_batch_size(largest_prefill_, prefill.size());
    for (std::size_t i = 0; i < prefill.size(); ++i)
      if (encoded[i].is_valid())
        advance_prefill(*prefill_requests[i], prefill[i].tokens.size());

    // Give the coordinator another selection opportunity at each settled
    // denoising step. Provisional canvas state stays with its request.
    const auto generated =
        CpuGenerationSession::advance_generation_batch(members);
    observe_batch_size(largest_canvas_, members.size());
    for (std::size_t i = 0; i < canvas.size(); ++i) {
      auto &request = *canvas[i];
      if (config_.test_after_canvas_advance)
        config_.test_after_canvas_advance(request.result.handle,
                                          generated[i].has_value());
      if (!generated[i])
        continue;
      const auto &completed = *generated[i];
      if (completed.status == TextGenerationStatus::Cancelled || closing_ ||
          request.ingress != Ingress::Live)
        continue;
      request.resident_pages.store(request.session->allocated_pages(),
                                   std::memory_order_relaxed);
      auto &tokens = request.result.generated_token_ids;
      tokens.insert(tokens.end(), completed.tokens.begin(),
                    completed.tokens.end());
      generated_.fetch_add(completed.tokens.size());
      throughput_->record(0, completed.tokens.size());
      if (completed.status == TextGenerationStatus::EndOfSequence)
        request.result.stop_reason = GreedyGenerationStopReason::EndOfSequence;
      request.phase = Phase::Publish;
    }
    for (auto &request : work.members) {
      if (closing_ || request->ingress != Ingress::Live)
        continue;
      if (request->phase == Phase::Publish && try_publish(*request)) {
        const auto at_end = request->result.stop_reason ==
                                GreedyGenerationStopReason::EndOfSequence ||
                            request->result.generated_token_ids.size() ==
                                request->submission.generation.max_new_tokens;
        request->phase = at_end ? Phase::Finish : Phase::Canvas;
      }
    }
  }

  static void execute(void *opaque, Executor::Lease &lease) noexcept {
    auto &service = *static_cast<CpuService *>(opaque);
    auto work = std::move(lease.claim());
    try {
      service.compute(work);
      auto retirement = service.coordinator_.begin_outbound_retirement();
      lease.retire();
      struct Settlement {
        CpuService &service;
        Work &work;
      } context{service, work};
      BoundedServiceSynchronousCall call{
          .action =
              [](void *opaque) {
                auto &settlement = *static_cast<Settlement *>(opaque);
                settlement.service.settle(settlement.work);
              },
          .context = &context};
      const auto ack = service.coordinator_.publish_settlement(
          work.settlement, {BoundedServiceSynchronousCall::execute, &call});
      service.coordinator_.wait_settlement_acknowledged(ack);
      call.wait();
      work.settlement.retire();
      retirement.publish_local_ready();
    } catch (...) {
      const std::array context{
          ProcessFatalContextValue{"batch_members", work.members.size()}};
      process_fatal_current_exception("DiffusionGemma admitted CPU batch",
                                      context);
    }
  }

  void settle(Work &work) {
    for (auto &request : work.members) {
      if (!closing_ && request->ingress == Ingress::Live &&
          request->phase != Phase::Finish)
        continue;
      // Retention is independent of logical execution. The final stage has no
      // live GPU/CPU forward, and publishes before any waiter sees Terminal.
      auto ingress = Ingress::Live;
      const bool success =
          !closing_ && request->ingress.compare_exchange_strong(
                           ingress, Ingress::Completing);
      if (success) {
        if (request->retention)
          request->result.continuation = request->retention.publish(
              request->submission.prompt, request->result.generated_token_ids,
              std::make_unique<RetainedSession>(std::move(request->session)));
      } else {
        request->result.cancelled = true;
        request->result.stop_reason =
            GreedyGenerationStopReason::MaximumNewTokens;
        request->result.generated_token_ids.resize(request->publication_offset);
      }
      request->parent = {};
      request->retention = {};
      request->session.reset();
      activity_->finish();
      {
        // O(1) terminal publication. Waiters may now take the settled result.
        std::lock_guard lock(registry_mutex_);
        request->ingress = Ingress::Terminal;
        retired_.notify_all();
      }
      if (completion_)
        completion_(request->submission.request_id.raw_id());
    }
    busy_ = false;
  }

  CpuServiceConfig config_;
  ProductionServiceMetadata metadata_;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime_;
  RetainedContinuationStore retained_;
  std::shared_ptr<ServiceExecutionActivity> activity_ =
      std::make_shared<ServiceExecutionActivity>();
  std::shared_ptr<ServiceTokenThroughput> throughput_ =
      std::make_shared<ServiceTokenThroughput>();
  std::atomic<std::uint64_t> admitted_{0}, prefilled_{0}, generated_{0};
  std::atomic<std::size_t> largest_prefill_{0}, largest_canvas_{0};
  mutable std::mutex registry_mutex_;
  std::condition_variable retired_;
  Registry requests_;
  std::size_t active_limit_;
  BoundedServiceCoordinator coordinator_;
  Executor executor_;
  CompletionCallback completion_;
  ProgressCallback progress_;
  std::size_t next_slot_ = 0;
  bool started_ = false;
  bool busy_ = false;
  std::atomic<bool> closing_ = false;
};

} // namespace

ServiceCapacityStructure
cpu_service_capacity_structure(const ModelPackage &model,
                               std::size_t physical_rows) {
  using Demand = DenseTransformerOutputDemand;
  const auto &decoder = *model.decoder;
  const auto &config = decoder.config();
  const auto rows = model.canvas_length;
  auto kv = plan_dense_transformer_paged_kv_geometry(config);
  kv.tokens_per_page = cpu_kv_tokens_per_page;
  const auto prefix = config.maximum_sequence_length - rows;
  const auto denoiser = plan_dense_transformer_step(
      decoder, &kv, prefix, rows, 1, true, Demand::FullLogits, true);
  const auto encoder =
      plan_dense_transformer_step(*model.encoder, &kv, prefix, rows, 1, true,
                                  Demand::NormalizedHiddenStates);
  const auto bytes_per_canvas_row = [rows](std::uint64_t elements) {
    return checked_service_capacity_multiply(
        checked::try_ceil_div(elements, static_cast<std::uint64_t>(rows))
            .value(),
        sizeof(float));
  };
  // A suspended request owns its vocabulary-wide probability tensor. Its
  // next forward frees this tensor before allocating the new logits, so one
  // request reservation covers both. Conditioning scratch belongs to the
  // selected physical rows, alongside the encoder or decoder scratch plan.
  const auto probability_elements =
      checked_service_capacity_multiply(rows, config.vocabulary_size);
  if (denoiser.provisional_float_capacity < probability_elements)
    throw std::logic_error("DiffusionGemma denoiser capacity omits logits");
  constexpr std::uint64_t conditioning_hidden_buffers = 3;
  constexpr std::uint64_t conditioning_projection_buffers = 3;
  const auto conditioning_floats = checked_service_capacity_add(
      checked_service_capacity_multiply(config.hidden_width,
                                        conditioning_hidden_buffers),
      checked_service_capacity_multiply(
          model.self_conditioning.gate.logical_n(),
          conditioning_projection_buffers));
  const auto conditioning_row =
      checked_service_capacity_multiply(conditioning_floats, sizeof(float));
  const auto provisional =
      std::max(conditioning_row,
               bytes_per_canvas_row(std::max<std::uint64_t>(
                   denoiser.provisional_float_capacity - probability_elements,
                   encoder.provisional_float_capacity)));
  // The unfinished canvas and the sampler's previous argmax rows survive
  // the yield along with the probabilities.
  constexpr std::uint64_t retained_token_vectors = 2;
  const auto retained_canvas_bytes = checked_service_capacity_add(
      checked_service_capacity_multiply(probability_elements, sizeof(float)),
      checked_service_capacity_multiply(rows, retained_token_vectors *
                                                  sizeof(std::int64_t)));
  const auto planned_rows = std::max(physical_rows, rows);
  const auto physical = plan_dense_transformer_cpu_physical_batcher(
      decoder, 1, planned_rows, 1, {}, Demand::FullLogits);
  return {.provisional_bytes_per_physical_row = provisional,
          .physical_bytes_per_physical_row = checked_service_capacity_multiply(
              checked::try_ceil_div(physical.workspace_float_elements(),
                                    planned_rows)
                  .value(),
              sizeof(float)),
          .provisional_bytes_per_concurrent_request = retained_canvas_bytes};
}

ProductionEngineConstruction
make_cpu_service_construction(CpuServiceConfig config,
                              std::shared_ptr<Tokenizer> tokenizer) {
  if (!config.model.encoder || !config.model.decoder ||
      !config.limits.batch_members || !config.active_requests ||
      !config.pending_submissions ||
      config.completed_results < config.active_requests)
    throw std::invalid_argument("Invalid DiffusionGemma service capacity");
  ProductionEngineConstruction result;
  result.applied_limits = config.limits;
  result.initial_execution_slots = config.active_requests;
  result.tokenizer = std::move(tokenizer);
  result.host_result_retention = config.host_result_retention;
  result.dynamic_execution_slots = config.dynamic_execution_slots;
  result.execution_slot_idle_interval = config.slot_idle_interval;
  result.immediate_prefill_start = true;
  result.backend = std::make_unique<CpuService>(std::move(config));
  return result;
}

} // namespace vulformer::diffusion_gemma
