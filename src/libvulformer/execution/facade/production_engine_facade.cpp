#include "execution/facade/production_engine_facade.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/facade/production_engine_construction.hpp"
#include "execution/service_runtime/cached_token_capacity.hpp"
#include "execution/service_runtime/service_capacity_rejection.hpp"

#include "tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace vulformer {
namespace {

std::atomic<std::uint64_t> next_engine_identity{1};

} // namespace

struct ProductionEngineFacade::Request {
  std::uint64_t identity = 0;
  std::uint64_t epoch = 1;
  std::uint64_t authority = 0;
  std::vector<std::int64_t> prompt;
  ProductionEngineGenerationConfig generation;
  ProductionEngineRequestState state = ProductionEngineRequestState::Submitted;
  std::optional<ProductionServiceHandle> service_handle;
  std::shared_ptr<ProductionEngineResult> prepared_result;
  std::shared_ptr<const ProductionEngineResult> result;
  ProductionEngineProgressObserver observer;
  bool collecting = false;
  std::shared_ptr<std::stop_source> preparing_start;
  bool auto_collect = false;
  bool terminal_observer_complete = false;
};

struct ProductionEngineFacade::AdmissionCohort {
  std::vector<ProductionEngineRequestHandle> handles;
  std::vector<const ProductionEngineRequestHandle *> handle_refs;
  std::chrono::steady_clock::time_point deadline{};
  ProductionEngineSubmitStatus status = ProductionEngineSubmitStatus::Accepted;
  std::string diagnostic;
  std::exception_ptr failure;
  bool preparing = false;
  bool settled = false;
};

ProductionEngineRequestHandle::ProductionEngineRequestHandle(
    std::uint64_t engine_identity, std::uint64_t request_identity,
    std::uint64_t request_epoch, std::uint64_t authority) noexcept
    : engine_identity_(engine_identity), request_identity_(request_identity),
      request_epoch_(request_epoch), authority_(authority) {}

ProductionEngineRequestHandle::ProductionEngineRequestHandle(
    ProductionEngineRequestHandle &&other) noexcept
    : engine_identity_(std::exchange(other.engine_identity_, 0)),
      request_identity_(std::exchange(other.request_identity_, 0)),
      request_epoch_(std::exchange(other.request_epoch_, 0)),
      authority_(std::exchange(other.authority_, 0)) {}

ProductionEngineRequestHandle &ProductionEngineRequestHandle::operator=(
    ProductionEngineRequestHandle &&other) noexcept {
  if (this != &other) {
    engine_identity_ = std::exchange(other.engine_identity_, 0);
    request_identity_ = std::exchange(other.request_identity_, 0);
    request_epoch_ = std::exchange(other.request_epoch_, 0);
    authority_ = std::exchange(other.authority_, 0);
  }
  return *this;
}

ProductionEngineRequestHandle::operator bool() const noexcept {
  return engine_identity_ != 0 && request_identity_ != 0 &&
         request_epoch_ != 0 && authority_ != 0;
}

ProductionEngineFacade::ProductionEngineFacade(
    ProductionEngineConstruction construction)
    : engine_identity_(next_engine_identity.fetch_add(1)),
      model_instance_(construction.backend
                          ? construction.backend->metadata().model_instance
                          : ModelInstanceAuthority{}),
      model_id_(construction.backend ? construction.backend->metadata().model_id
                                     : std::string{}),
      model_revision_(construction.backend
                          ? construction.backend->metadata().model_revision
                          : std::string{}),
      backend_(std::move(construction.backend)),
      token_throughput_(backend_ ? backend_->token_throughput() : nullptr),
      execution_activity_(backend_ ? backend_->execution_activity() : nullptr),
      tokenizer_(std::move(construction.tokenizer)),
      applied_limits_(construction.applied_limits),
      activation_storage_(construction.activation_storage),
      computation_mode_(construction.computation_mode),
      memory_snapshot_(std::move(construction.memory_snapshot)),
      batch_wait_timeout_(construction.batch_wait_timeout),
      immediate_prefill_start_(construction.immediate_prefill_start),
      host_result_retention_(construction.host_result_retention),
      dynamic_execution_slots_(construction.dynamic_execution_slots),
      wait_for_occupied_execution_slots_(construction.wait_for_occupied_execution_slots),
      execution_slot_idle_period_(construction.execution_slot_idle_interval),
      diagnostic_cohort_size_(execution_diagnostic_cohort_size()) {
  if (engine_identity_ == 0)
    throw std::invalid_argument("production engine identity exhausted");
  if (!backend_ || !model_instance_.is_valid())
    throw std::invalid_argument(
        "production engine requires a valid service backend");
  if (!execution_activity_)
    throw std::invalid_argument("production backend has no execution activity owner");
  const auto &metadata = backend_->metadata();
  model_kind_ = metadata.model_kind;
  normalized_hidden_output_ = metadata.normalized_hidden_output;
  maximum_sequence_length_ = metadata.maximum_sequence_length;
  vocabulary_size_ = metadata.vocabulary_size;
  max_pending_submissions_ = metadata.max_pending_submissions;
  max_completed_results_ = metadata.max_completed_results;
  admission_.allocated_slots = construction.initial_execution_slots;
  if (construction.execution_slot_idle_interval <= std::chrono::seconds::zero() ||
      construction.execution_slot_idle_interval >
          std::chrono::seconds(std::numeric_limits<std::uint32_t>::max()))
    throw std::invalid_argument("execution slot idle interval is out of range");
  observe_execution_slot_occupancy_locked();
  if (diagnostic_cohort_size_ > max_pending_submissions_ ||
      diagnostic_cohort_size_ > max_completed_results_)
    throw std::invalid_argument(
        "diagnostic request cohort exceeds facade capacity");
  if (batch_wait_timeout_.count() < 0)
    throw std::invalid_argument("batch wait timeout cannot be negative");
  owns_cpu_runtime_ = metadata.owns_cpu_runtime;
  capability_.model_kind = model_kind_;
  capability_.token_generation = !normalized_hidden_output_;
  capability_.normalized_hidden_output = normalized_hidden_output_;
  capability_.paged_kv = metadata.paged_kv;
  capability_.text_generation = !normalized_hidden_output_ && static_cast<bool>(tokenizer_);
  if (tokenizer_ &&
      (tokenizer_->get_vocab_size() <= 0 ||
       static_cast<std::size_t>(tokenizer_->get_vocab_size()) >
           vocabulary_size_ ||
       (metadata.tokenizer_vocabulary ==
            ProductionServiceMetadata::TokenizerVocabularyBinding::Exact &&
        tokenizer_->get_vocab_size() != static_cast<int>(vocabulary_size_))))
    throw std::invalid_argument("production engine tokenizer/model mismatch");
  test_only_request_preparation_failures_ =
      construction.request_preparation_failures;
  completion_slots_.resize(max_completed_results_);
  completion_ring_.resize(max_completed_results_);
  unpublished_identities_.reserve(max_completed_results_);
  backend_->set_completion_callback([this](std::uint64_t identity) noexcept {
    enqueue_completion(identity);
  });
  backend_->set_progress_callback(
      [this](std::uint64_t identity, std::int64_t token) noexcept {
        return publish_progress(identity, token);
      });
  completion_observer_ =
      std::thread(&ProductionEngineFacade::completion_observer_main, this);
}
ProductionEngineFacade::~ProductionEngineFacade() {
  try {
    if (close() != ProductionEngineCloseStatus::Complete)
      ::vulformer::process_fatal_invariant("production engine facade invariant");
  } catch (...) {
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
}

ProductionEngineFacade::SubmissionClaim::SubmissionClaim(
    ProductionEngineFacade &owner) noexcept
    : owner_(&owner) {
  ++owner_->submission_claims_;
}

ProductionEngineFacade::SubmissionClaim::~SubmissionClaim() {
  if (!owner_)
    return;
  std::lock_guard lock(owner_->mutex_);
  --owner_->submission_claims_;
  owner_->cv_.notify_all();
}

ProductionEngineSubmission ProductionEngineFacade::submit_owned(
    std::vector<std::int64_t> prompt,
    ProductionEngineGenerationConfig generation) {
  std::unique_lock lock(mutex_);
  return submit_owned_locked(std::move(prompt), std::move(generation), true,
                             lock);
}

ProductionEngineSubmitStatus
ProductionEngineFacade::set_admission_limit(std::size_t limit) {
  // O(1) scalar update and wake under the request publication mutex.
  std::lock_guard lock(mutex_);
  if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
    return ProductionEngineSubmitStatus::Closing;
  if (dynamic_execution_slots_)
    return ProductionEngineSubmitStatus::Accepted;
  if (limit && limit < diagnostic_cohort_size_)
    return ProductionEngineSubmitStatus::InvalidInput;
  if (slot_reclamation_in_progress_ && limit > admission_.limit)
    return ProductionEngineSubmitStatus::WouldBlock;
  admission_.limit = limit;
  cv_.notify_all();
  return ProductionEngineSubmitStatus::Accepted;
}

std::optional<ProductionEngineAdmission>
ProductionEngineFacade::try_admission() const {
  // O(1) copy. Status readers can keep their prior sample during a submit.
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock())
    return std::nullopt;
  return admission_;
}

ProductionEngineSubmission ProductionEngineFacade::submit_owned_locked(
    std::vector<std::int64_t> prompt,
    ProductionEngineGenerationConfig generation, bool wait_for_capacity,
    std::unique_lock<std::mutex> &lock) {
  if (!lock.owns_lock())
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
    return {ProductionEngineSubmitStatus::Closing, {}};
  if (prompt.empty() ||
      (normalized_hidden_output_ ? generation.max_new_tokens != 0 : generation.max_new_tokens == 0) ||
      (generation.parent_continuation && !generation.retain_history))
    return {ProductionEngineSubmitStatus::InvalidInput, {}};
  try {
    validate_basic_sampling_policy(generation.basic_sampling);
  } catch (const std::invalid_argument &) {
    return {ProductionEngineSubmitStatus::InvalidInput, {}};
  }
  if ((!generation.teacher_forcing.tokens.empty() &&
       generation.teacher_forcing.tokens.size() != generation.max_new_tokens) ||
      std::any_of(generation.teacher_forcing.tokens.begin(),
                  generation.teacher_forcing.tokens.end(),
                  [&](std::int64_t token) {
                    return token < 0 ||
                           static_cast<std::size_t>(token) >= vocabulary_size_;
                  }))
    return {ProductionEngineSubmitStatus::InvalidInput, {}};
  const auto generated_inputs = cached_generated_input_count(generation.max_new_tokens);
  if (generated_inputs > maximum_sequence_length_ ||
      prompt.size() > maximum_sequence_length_ - generated_inputs ||
      std::any_of(prompt.begin(), prompt.end(),
                  [&](std::int64_t token) {
                    return token < 0 ||
                           static_cast<std::size_t>(token) >= vocabulary_size_;
                  }) ||
      std::any_of(generation.eos_token_ids.begin(),
                  generation.eos_token_ids.end(),
                  [&](std::int64_t token) {
                    return token < 0 ||
                           static_cast<std::size_t>(token) >= vocabulary_size_;
                  }) ||
      std::any_of(generation.suppressed_token_ids.begin(),
                  generation.suppressed_token_ids.end(),
                  [&](std::int64_t token) {
                    return token < 0 ||
                           static_cast<std::size_t>(token) >= vocabulary_size_;
                  }) ||
      generation.suppressed_token_ids.size() == vocabulary_size_)
    return {ProductionEngineSubmitStatus::InvalidInput, {}};

  const auto admission_full = [&] {
    return admission_.limit && admission_.in_use >= admission_.limit;
  };
  const auto available = [&] {
    return lifecycle_ != ProductionEngineLifecycle::Open || close_requested_ ||
           (!admission_full() && !slot_reclamation_in_progress_ &&
            (!dynamic_execution_slots_ || admission_.in_use < admission_.allocated_slots) &&
            (host_result_retention_ ? admission_.in_use : requests_.size()) <
                max_completed_results_);
  };
  // submit_and_start_owned holds a SubmissionClaim across the unlocked call.
  // One coordinator transaction grows by the single slot this arrival needs.
  if (!wait_for_capacity && dynamic_execution_slots_ && !admission_full() &&
      admission_.in_use == admission_.allocated_slots && !slot_growth_in_progress_ &&
      !slot_reclamation_in_progress_ && !slot_growth_waiting_for_reuse_) {
    const auto target = admission_.allocated_slots + 1;
    if (!target)
      throw std::overflow_error("execution slot capacity overflow");
    unpublished_identities_.reserve(target);
    {
      // O(C) on growth only. Preserve chronological order across ring wrap.
      std::lock_guard completion_lock(completion_mutex_);
      if (completion_ring_.size() < target) {
        completion_slots_.resize(target);
        std::rotate(completion_ring_.begin(), completion_ring_.begin() + completion_head_,
                    completion_ring_.end());
        completion_head_ = 0;
        completion_ring_.resize(target);
      }
    }
    slot_growth_in_progress_ = true;
    lock.unlock();
    ExecutionSlotCapacity growth;
    try {
      growth = backend_->reserve_execution_slots(target);
    } catch (...) {
      lock.lock();
      slot_growth_in_progress_ = false;
      cv_.notify_all();
      throw;
    }
    lock.lock();
    slot_growth_in_progress_ = false;
    cv_.notify_all();
    if (growth == ExecutionSlotCapacity::Available) {
      admission_.allocated_slots = target;
      observe_execution_slot_occupancy_locked();
      max_completed_results_ = std::max(max_completed_results_, target);
      max_pending_submissions_ = std::max(max_pending_submissions_, target);
    } else if (!available() && growth == ExecutionSlotCapacity::InsufficientMemory) {
      if (wait_for_occupied_execution_slots_ && admission_.in_use)
        slot_growth_waiting_for_reuse_ = true;
      else
        return {ProductionEngineSubmitStatus::ExecutionSlotsExhausted, {},
                "Insufficient memory for another execution slot. With adaptive KV, eligible KV can move to RAM. GPU execution buffers must fit on each participating GPU."};
    }
  }
  if (wait_for_capacity)
    cv_.wait(lock, available);
  else if (!available()) {
    if (admission_full())
      return {ProductionEngineSubmitStatus::WouldBlock, {},
              "live request admission limit is reached"};
    if (dynamic_execution_slots_)
      return {ProductionEngineSubmitStatus::WouldBlock, {},
              slot_growth_waiting_for_reuse_ ? "admission is waiting for an occupied execution slot" :
              slot_reclamation_in_progress_ ? "idle execution slots are being reclaimed" :
              slot_growth_in_progress_ ? "execution slot growth is in progress" :
                                         "execution slot growth is temporarily unavailable"};
    if (host_result_retention_)
      return {ProductionEngineSubmitStatus::WouldBlock, {},
              "execution result handoff slots are all in use"};
    std::size_t executing = 0;
    std::size_t terminal = 0;
    for (const auto &[_, request] : requests_) {
      executing += request->state == ProductionEngineRequestState::Executing;
      terminal += request->state == ProductionEngineRequestState::Terminal;
    }
    return {ProductionEngineSubmitStatus::WouldBlock,
            {},
            "production request/result capacity is busy: outstanding=" +
                std::to_string(requests_.size()) +
                " limit=" + std::to_string(max_completed_results_) +
                " executing=" + std::to_string(executing) +
                " terminal=" + std::to_string(terminal)};
  }
  if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
    return {ProductionEngineSubmitStatus::Closing, {}};
  slot_growth_waiting_for_reuse_ = false;
  if (test_only_request_preparation_failures_ > 0) {
    --test_only_request_preparation_failures_;
    throw std::runtime_error("injected production request preparation failure");
  }
  auto request = std::make_unique<Request>();
  request->prompt = std::move(prompt);
  request->generation = std::move(generation);
  request->prepared_result = std::make_shared<ProductionEngineResult>();
  request->prepared_result->generated_token_ids.reserve(
      request->generation.max_new_tokens);
  const bool reclaimed = !unpublished_identities_.empty();
  if (reclaimed) {
    request->identity = unpublished_identities_.back().identity;
    request->authority = unpublished_identities_.back().authority;
  } else {
    if (next_request_identity_ == 0 || next_authority_ == 0)
      throw std::overflow_error("production engine request identity exhausted");
    request->identity = next_request_identity_;
    request->authority = next_authority_;
  }
  const auto identity = request->identity;
  const auto authority = request->authority;
  const auto [_, inserted] = requests_.emplace(identity, std::move(request));
  if (!inserted)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  ++admission_.in_use;
  if (reclaimed) {
    unpublished_identities_.pop_back();
  } else {
    ++next_request_identity_;
    ++next_authority_;
  }
  return {
      ProductionEngineSubmitStatus::Accepted,
      ProductionEngineRequestHandle(engine_identity_, identity, 1, authority)};
}

ProductionEngineSubmission ProductionEngineFacade::submit_tokens(
    std::vector<std::int64_t> prompt,
    ProductionEngineGenerationConfig generation) {
  return submit_owned(std::move(prompt), std::move(generation));
}

ProductionEngineSubmission ProductionEngineFacade::submit_text(
    std::string text, ProductionEngineGenerationConfig generation) {
  std::shared_ptr<Tokenizer> tokenizer;
  std::optional<SubmissionClaim> claim;
  {
    std::lock_guard lock(mutex_);
    if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
      return {ProductionEngineSubmitStatus::Closing, {}};
    if (!tokenizer_ || text.empty() || generation.max_new_tokens == 0 ||
        generation.max_new_tokens - 1 > maximum_sequence_length_ ||
        std::any_of(generation.eos_token_ids.begin(),
                    generation.eos_token_ids.end(), [&](std::int64_t token) {
                      return token < 0 || static_cast<std::size_t>(token) >=
                                              vocabulary_size_;
                    }))
      return {ProductionEngineSubmitStatus::InvalidInput, {}};
    tokenizer = tokenizer_;
    claim.emplace(*this);
  }
  {
    std::lock_guard lock(mutex_);
    if (test_only_text_preparation_failures_ > 0) {
      --test_only_text_preparation_failures_;
      throw std::runtime_error("injected production text preparation failure");
    }
  }
  std::vector<int> encoded;
  {
    std::lock_guard tokenizer_lock(tokenizer_mutex_);
    try {
      encoded = tokenizer->encode(text, true, false);
    } catch (const std::bad_alloc &) {
      throw;
    } catch (...) {
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    }
  }
  if (encoded.empty() ||
      std::any_of(encoded.begin(), encoded.end(), [&](int token) {
        return token < 0 || static_cast<std::size_t>(token) >= vocabulary_size_;
      }))
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  std::vector<std::int64_t> prompt(encoded.begin(), encoded.end());
  auto result = submit_owned(std::move(prompt), std::move(generation));
  if (result.status == ProductionEngineSubmitStatus::Accepted) {
    std::unique_lock lock(mutex_);
    test_only_text_accept_waiting_ = true;
    cv_.notify_all();
    cv_.wait(lock, [&] { return !test_only_hold_after_text_accept_; });
    test_only_text_accept_waiting_ = false;
    cv_.notify_all();
  }
  return result;
}

ProductionEngineSubmission ProductionEngineFacade::submit_and_start_forward_tokens(
    std::vector<std::int64_t> prompt, ProductionEngineProgressObserver observer) {
  if (!normalized_hidden_output_)
    return {ProductionEngineSubmitStatus::InvalidInput, {},
            "service is not configured for normalized hidden output"};
  return submit_and_start_owned(std::move(prompt), {}, observer);
}

ProductionEngineBatchSubmission
ProductionEngineFacade::submit_and_start_forward_batch(
    std::vector<ProductionEngineForwardInput> inputs) {
  if (!normalized_hidden_output_ || inputs.empty())
    return {ProductionEngineSubmitStatus::InvalidInput,
            {},
            "forward batch requires a forward service and nonempty inputs"};
  std::optional<SubmissionClaim> claim;
  // O(sum prompt tokens + C log R) preparation under the existing facade lock;
  // start uses the canonical backend's transactional KV/physical admission.
  // It may allocate and call that admission owner, but adds no completion wait.
  std::unique_lock lock(mutex_);
  if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
    return {ProductionEngineSubmitStatus::Closing, {}};
  if (inputs.size() > max_pending_submissions_ ||
      inputs.size() > max_completed_results_)
    return {ProductionEngineSubmitStatus::CapacityExceeded,
            {},
            "forward batch exceeds the declared request/result capacity"};
  claim.emplace(*this);
  auto cohort = std::make_shared<AdmissionCohort>();
  cohort->handles.reserve(inputs.size());
  cohort->handle_refs.reserve(inputs.size());
  const auto rollback = [&] {
    for (const auto &handle : cohort->handles)
      rollback_unpublished_request_locked(handle);
    cv_.notify_all();
  };
  try {
    for (auto &input : inputs) {
      auto submitted =
          submit_owned_locked(std::move(input.prompt), {}, false, lock);
      if (submitted.status != ProductionEngineSubmitStatus::Accepted) {
        rollback();
        return {submitted.status, {}, std::move(submitted.diagnostic)};
      }
      auto *request = find_request_locked(submitted.handle);
      if (!request)
        process_fatal_invariant(
            "forward batch lost its prepared request record");
      cohort->handles.push_back(std::move(submitted.handle));
      request->auto_collect = true;
      request->observer = input.observer;
      if (input.observer.bind_identity)
        input.observer.bind_identity(input.observer.context,
                                     cohort->handles.back().request_identity_);
      register_native_completion(cohort->handles.back().request_identity_,
                                 input.observer);
    }
  } catch (...) {
    rollback();
    throw;
  }
  settle_admission_cohort_locked(cohort, lock);
  if (cohort->failure)
    std::rethrow_exception(cohort->failure);
  if (cohort->status != ProductionEngineSubmitStatus::Accepted)
    return {cohort->status, {}, std::move(cohort->diagnostic)};
  return {ProductionEngineSubmitStatus::Accepted, std::move(cohort->handles)};
}

ProductionEngineSubmission ProductionEngineFacade::submit_and_start_owned(
    std::vector<std::int64_t> prompt,
    ProductionEngineGenerationConfig generation,
    ProductionEngineProgressObserver observer) {
  std::optional<SubmissionClaim> claim;
  std::unique_lock lock(mutex_);
  if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
    return {ProductionEngineSubmitStatus::Closing, {}};
  claim.emplace(*this);
  generation.bounded_token_publication = observer.bounded_token_publication;
  auto submission = submit_owned_locked(std::move(prompt),
                                        std::move(generation), false, lock);
  if (submission.status != ProductionEngineSubmitStatus::Accepted)
    return submission;
  auto *prepared = find_request_locked(submission.handle);
  if (!prepared)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  prepared->auto_collect = true;
  prepared->observer = observer;
  if (observer.bind_identity)
    observer.bind_identity(observer.context,
                           submission.handle.request_identity_);
  register_native_completion(submission.handle.request_identity_, observer);

  const auto rollback_current = [&] {
    rollback_unpublished_request_locked(submission.handle);
    submission.handle = {};
    cv_.notify_all();
  };
  const ProductionEngineRequestHandle *ordinary_handle = &submission.handle;
  std::span<const ProductionEngineRequestHandle *const> handle_refs(
      &ordinary_handle, 1);
  std::vector<ProductionEngineRequestHandle> cohort_handles;
  std::vector<const ProductionEngineRequestHandle *> cohort_handle_refs;
  const auto cohort_size = diagnostic_cohort_size_;
  if (cohort_size != 0) {
    cohort_handles.reserve(cohort_size);
    cohort_handle_refs.reserve(cohort_size);
    for (const auto &[_, candidate] : requests_)
      if (candidate->auto_collect && !candidate->preparing_start &&
          candidate->state == ProductionEngineRequestState::Submitted)
        cohort_handles.push_back(ProductionEngineRequestHandle(
            engine_identity_, candidate->identity, candidate->epoch,
            candidate->authority));
    if (cohort_handles.size() > cohort_size)
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    if (cohort_handles.size() < cohort_size)
      return submission;
    for (const auto &handle : cohort_handles)
      cohort_handle_refs.push_back(&handle);
    handle_refs = cohort_handle_refs;
    ProductionEngineStartStatus started;
    try {
      started = start_batch_locked(handle_refs, lock);
    } catch (const std::bad_alloc &) {
      rollback_current();
      throw;
    }
    if (started != ProductionEngineStartStatus::Started) {
      rollback_current();
      if (started == ProductionEngineStartStatus::Closing)
        return {ProductionEngineSubmitStatus::Closing, {}};
      if (started == ProductionEngineStartStatus::InvalidInput)
        return {ProductionEngineSubmitStatus::InvalidInput,
                {},
                std::move(last_start_capacity_diagnostic_)};
      if (started == ProductionEngineStartStatus::CapacityExceeded)
        return {ProductionEngineSubmitStatus::CapacityExceeded,
                {},
                std::move(last_start_capacity_diagnostic_)};
      if (started == ProductionEngineStartStatus::ExecutionSlotsExhausted)
        return {ProductionEngineSubmitStatus::ExecutionSlotsExhausted,
                {},
                std::move(last_start_capacity_diagnostic_)};
      if (started == ProductionEngineStartStatus::WouldBlock ||
          started == ProductionEngineStartStatus::Terminal ||
          started == ProductionEngineStartStatus::InvalidHandle)
        return {ProductionEngineSubmitStatus::WouldBlock,
                {},
                std::move(last_start_capacity_diagnostic_)};
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    }
  } else {
    std::shared_ptr<AdmissionCohort> cohort;
    try {
      if (!admission_cohort_) {
        admission_cohort_ = std::make_shared<AdmissionCohort>();
        admission_cohort_->handles.reserve(applied_limits_.batch_members);
        admission_cohort_->handle_refs.reserve(applied_limits_.batch_members);
        const auto now = std::chrono::steady_clock::now();
        const auto remaining =
            std::chrono::steady_clock::time_point::max() - now;
        const auto remaining_milliseconds =
            std::chrono::duration_cast<std::chrono::milliseconds>(remaining);
        admission_cohort_->deadline =
            batch_wait_timeout_ >= remaining_milliseconds
                ? std::chrono::steady_clock::time_point::max()
                : now + std::chrono::duration_cast<
                            std::chrono::steady_clock::duration>(
                            batch_wait_timeout_);
      }
      cohort = admission_cohort_;
      ProductionEngineRequestHandle cohort_handle(
          engine_identity_, submission.handle.request_identity_, 1,
          submission.handle.authority_);
      cohort->handles.push_back(std::move(cohort_handle));
    } catch (const std::bad_alloc &) {
      rollback_current();
      throw;
    }
    if (cohort->handles.size() >= applied_limits_.batch_members ||
        batch_wait_timeout_.count() == 0 || immediate_prefill_start_)
      settle_admission_cohort_locked(cohort, lock);
    while (!cohort->settled) {
      if (cohort->preparing) {
        cv_.wait(lock, [&] { return cohort->settled; });
        continue;
      }
      if (close_requested_ ||
          std::chrono::steady_clock::now() >= cohort->deadline) {
        settle_admission_cohort_locked(cohort, lock);
        continue;
      }
      cv_.wait_until(lock, cohort->deadline);
    }
    if (cohort->failure)
      std::rethrow_exception(cohort->failure);
    if (cohort->status != ProductionEngineSubmitStatus::Accepted) {
      submission.handle = {};
      return {cohort->status, {}, cohort->diagnostic};
    }
  }

  {
    if (std::exchange(test_only_wait_for_progress_before_submit_return_,
                      false)) {
      std::unique_lock completion_lock(completion_mutex_);
      completion_cv_.wait(completion_lock, [&] {
        const auto slot = std::find_if(
            completion_slots_.begin(), completion_slots_.end(),
            [&](const auto &candidate) {
              return candidate.registered &&
                     candidate.identity == submission.handle.request_identity_;
            });
        return slot == completion_slots_.end() || slot->progress_seen;
      });
    }
    return submission;
  }
}

void ProductionEngineFacade::settle_admission_cohort_locked(
    const std::shared_ptr<AdmissionCohort> &cohort,
    std::unique_lock<std::mutex> &lock) {
  if (!cohort || cohort->settled || cohort->handles.empty())
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  if (cohort->preparing)
    return;
  // Freeze the chosen unexecuted batch before preparation unlocks publication.
  // Later arrivals gather in another cohort; existing waiters retain this one.
  cohort->preparing = true;
  if (admission_cohort_ == cohort)
    admission_cohort_.reset();
  for (const auto &handle : cohort->handles)
    cohort->handle_refs.push_back(&handle);
  ProductionEngineStartStatus started = ProductionEngineStartStatus::Rejected;
  try {
    started = start_batch_locked(cohort->handle_refs, lock);
  } catch (...) {
    cohort->failure = std::current_exception();
  }
  if (!cohort->failure && started == ProductionEngineStartStatus::Started) {
    cohort->status = ProductionEngineSubmitStatus::Accepted;
  } else {
    if (!cohort->failure) {
      if (started == ProductionEngineStartStatus::Closing)
        cohort->status = ProductionEngineSubmitStatus::Closing;
      else if (started == ProductionEngineStartStatus::CapacityExceeded)
        cohort->status = ProductionEngineSubmitStatus::CapacityExceeded;
      else if (started == ProductionEngineStartStatus::ExecutionSlotsExhausted)
        cohort->status = ProductionEngineSubmitStatus::ExecutionSlotsExhausted;
      else if (started == ProductionEngineStartStatus::WouldBlock ||
               started == ProductionEngineStartStatus::Terminal ||
               started == ProductionEngineStartStatus::InvalidHandle)
        cohort->status = ProductionEngineSubmitStatus::WouldBlock;
      else if (started == ProductionEngineStartStatus::InvalidInput)
        cohort->status = ProductionEngineSubmitStatus::InvalidInput;
      else
        ::vulformer::process_fatal_invariant("production engine facade invariant");
      cohort->diagnostic = last_start_capacity_diagnostic_;
    }
    for (const auto &handle : cohort->handles) {
      rollback_unpublished_request_locked(handle);
    }
  }
  cohort->preparing = false;
  cohort->settled = true;
  cv_.notify_all();
}

void ProductionEngineFacade::rollback_unpublished_request_locked(
    const ProductionEngineRequestHandle &handle) noexcept {
  auto *request = find_request_locked(handle);
  if (!request || request->preparing_start || request->service_handle)
    process_fatal_invariant("unpublished facade request could not be retired");
  const bool cancelled = request->state == ProductionEngineRequestState::Terminal;
  if (cancelled && (!request->result || !request->result->cancelled ||
                    !request->terminal_observer_complete))
    process_fatal_invariant("unpublished facade cancellation is not retired");
  if (!(cancelled && host_result_retention_ && request->auto_collect))
    unregister_native_completion(handle.request_identity_);
  requests_.erase(handle.request_identity_);
  if (!cancelled)
    --admission_.in_use;
  reclaim_unpublished_identity_locked(handle.request_identity_,
                                      handle.authority_);
}

void ProductionEngineFacade::reclaim_unpublished_identity_locked(
    std::uint64_t identity, std::uint64_t authority) noexcept {
  if (!identity || !authority ||
      unpublished_identities_.size() == unpublished_identities_.capacity())
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  try {
    unpublished_identities_.push_back({identity, authority});
  } catch (...) {
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
}

ProductionEngineSubmission ProductionEngineFacade::submit_and_start_tokens(
    std::vector<std::int64_t> prompt,
    ProductionEngineGenerationConfig generation,
    ProductionEngineProgressObserver observer) {
  return submit_and_start_owned(std::move(prompt), std::move(generation),
                                observer);
}

ProductionEngineSubmission ProductionEngineFacade::submit_and_start_text(
    std::string text, ProductionEngineGenerationConfig generation) {
  std::shared_ptr<Tokenizer> tokenizer;
  std::optional<SubmissionClaim> claim;
  {
    std::lock_guard lock(mutex_);
    if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
      return {ProductionEngineSubmitStatus::Closing, {}};
    if (!tokenizer_ || text.empty() || generation.max_new_tokens == 0)
      return {ProductionEngineSubmitStatus::InvalidInput, {}};
    tokenizer = tokenizer_;
    claim.emplace(*this);
  }
  std::vector<int> encoded;
  {
    std::lock_guard tokenizer_lock(tokenizer_mutex_);
    encoded = tokenizer->encode(text, true, false);
  }
  if (encoded.empty())
    return {ProductionEngineSubmitStatus::InvalidInput, {}};
  return submit_and_start_owned(
      std::vector<std::int64_t>(encoded.begin(), encoded.end()),
      std::move(generation), {});
}

ProductionEngineFacade::Request *ProductionEngineFacade::find_request_locked(
    const ProductionEngineRequestHandle &handle) {
  if (handle.engine_identity_ != engine_identity_ || !handle)
    return nullptr;
  const auto it = requests_.find(handle.request_identity_);
  if (it == requests_.end() || it->second->epoch != handle.request_epoch_ ||
      it->second->authority != handle.authority_)
    return nullptr;
  return it->second.get();
}

const ProductionEngineFacade::Request *
ProductionEngineFacade::find_request_locked(
    const ProductionEngineRequestHandle &handle) const {
  return const_cast<ProductionEngineFacade *>(this)->find_request_locked(
      handle);
}

ProductionEngineStartStatus
ProductionEngineFacade::start(const ProductionEngineRequestHandle &handle) {
  const ProductionEngineRequestHandle *handles[]{&handle};
  return start_batch(handles);
}

ProductionEngineStartStatus ProductionEngineFacade::start_batch(
    std::span<const ProductionEngineRequestHandle *const> handles) {
  std::optional<SubmissionClaim> claim;
  std::unique_lock lock(mutex_);
  if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
    return ProductionEngineStartStatus::Closing;
  claim.emplace(*this);
  // For B inputs, R records and T/G copied prompt/generation bytes, locked
  // identity/input preparation is O(B*(log R + log B) + T + G), plus allocation.
  // Native commitment retains its own metadata/coordinator cost below; physical
  // preparation and private-grant disposal do not retain this mutex.
  return start_batch_locked(handles, lock);
}

ProductionEngineStartStatus ProductionEngineFacade::start_batch_locked(
    std::span<const ProductionEngineRequestHandle *const> handles,
    std::unique_lock<std::mutex> &lock) {
  if (handles.empty())
    return ProductionEngineStartStatus::Rejected;
  last_start_capacity_diagnostic_.clear();
  if (handles.size() > max_pending_submissions_)
    return ProductionEngineStartStatus::CapacityExceeded;
  if (lifecycle_ != ProductionEngineLifecycle::Open || close_requested_)
    return ProductionEngineStartStatus::Closing;
  if (test_only_start_preparation_failures_ > 0) {
    --test_only_start_preparation_failures_;
    throw std::bad_alloc();
  }
  std::set<std::uint64_t> identities;
  std::vector<ProductionEngineRequestHandle> selected;
  std::vector<ProductionServiceSubmission> submissions;
  selected.reserve(handles.size());
  submissions.reserve(handles.size());
  for (const auto *handle : handles) {
    if (!handle)
      return ProductionEngineStartStatus::InvalidHandle;
    const auto *request = find_request_locked(*handle);
    if (!request)
      return ProductionEngineStartStatus::InvalidHandle;
    if (!identities.insert(request->identity).second)
      return ProductionEngineStartStatus::Rejected;
    if (request->preparing_start)
      return ProductionEngineStartStatus::WouldBlock;
    if (request->state == ProductionEngineRequestState::Executing)
      return ProductionEngineStartStatus::AlreadyStarted;
    if (request->state == ProductionEngineRequestState::Terminal)
      return ProductionEngineStartStatus::Terminal;
    selected.push_back(ProductionEngineRequestHandle(
        engine_identity_, request->identity, request->epoch, request->authority));
    submissions.push_back(
        {ModelExecutionRequestId(request->identity), request->prompt,
         request->generation,
         request->generation.retain_history
             ? std::optional(ContinuationIdentity{
                   model_instance_, request->generation.rendering_identity,
                   "model"})
             : std::nullopt});
  }
  auto preparation_stop = std::make_shared<std::stop_source>();
  for (const auto &handle : selected)
    find_request_locked(handle)->preparing_start = preparation_stop;

  // Only immutable identities/inputs cross this unlock. The caller's existing
  // SubmissionClaim keeps the backend alive; no numerical work starts here.
  std::unique_ptr<ProductionServicePreparedBatch> prepared;
  std::exception_ptr failure;
  lock.unlock();
  try {
    prepared = backend_->prepare_batch(std::move(submissions),
                                       preparation_stop->get_token());
  } catch (...) {
    failure = std::current_exception();
  }
  lock.lock();
  const auto dispose_prepared = [&] {
    if (!prepared)
      return;
    // Private grant teardown may use service/allocator locks or driver disposal.
    // It must not retain the facade's request/result publication mutex.
    lock.unlock();
    prepared.reset();
    lock.lock();
  };
  const auto retire_preparation = [&] {
    for (const auto &handle : selected)
      if (auto *request = find_request_locked(handle))
        request->preparing_start.reset();
    for (const auto &handle : selected)
      if (auto *request = find_request_locked(handle);
          request && request->result && !request->terminal_observer_complete)
        complete_submitted_cancellation_locked(handle, lock);
    cv_.notify_all();
  };
  const auto report_failure = [&]() -> ProductionEngineStartStatus {
    try {
      std::rethrow_exception(failure);
    } catch (const ContinuationReferenceRejected &error) {
      last_start_capacity_diagnostic_ = error.what();
      return ProductionEngineStartStatus::InvalidInput;
    } catch (const ServiceCapacityRejection &error) {
      if (error.cause() == ServiceCapacityCause::IdlePrefillWorkspaceUnavailable ||
          error.cause() == ServiceCapacityCause::IdleFixedAddressAdmissionUnavailable) {
        // The idle layout cannot fund the initial prompt. Let its
        // coordinator attempt one idle tail retirement
        // even before the normal idle interval. An occupied retirement path
        // may become available once its current owner finishes releasing it.
        const auto retirement = execution_activity_->active()
            ? ExecutionSlotRetirement::Deferred
            : reclaim_idle_execution_slot(lock, true);
        last_start_capacity_diagnostic_ = error.what();
        if (close_requested_ || lifecycle_ != ProductionEngineLifecycle::Open)
          return ProductionEngineStartStatus::Closing;
        return retirement != ExecutionSlotRetirement::Unavailable ||
                       execution_activity_->active()
                   ? ProductionEngineStartStatus::WouldBlock
                   : ProductionEngineStartStatus::CapacityExceeded;
      }
      last_start_capacity_diagnostic_ = error.what();
      if (error.cause() == ServiceCapacityCause::AdmissionExhausted)
        return ProductionEngineStartStatus::ExecutionSlotsExhausted;
      return error.cause() == ServiceCapacityCause::Permanent
                 ? ProductionEngineStartStatus::CapacityExceeded
                 : ProductionEngineStartStatus::WouldBlock;
    } catch (const std::bad_alloc &) {
      throw;
    } catch (...) {
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    }
  };
  bool cancelled = false;
  for (const auto &handle : selected) {
    const auto *request = find_request_locked(handle);
    if (!request || !request->preparing_start)
      process_fatal_invariant("prepared facade start lost its request owner");
    cancelled |= request->state == ProductionEngineRequestState::Terminal;
  }
  if (failure || cancelled || close_requested_ ||
      lifecycle_ != ProductionEngineLifecycle::Open) {
    dispose_prepared();
    retire_preparation();
    if (close_requested_ || lifecycle_ != ProductionEngineLifecycle::Open)
      return ProductionEngineStartStatus::Closing;
    if (cancelled)
      return ProductionEngineStartStatus::Terminal;
    return report_failure();
  }
  if (!prepared)
    process_fatal_invariant("service preparation returned no batch owner");
  std::vector<ProductionServiceHandle> service_handles;
  try {
    // Every GPU grant already exists. The common native owner revalidates and
    // commits it; accepted handle translation is scalar-only and cannot allocate.
    service_handles = prepared->commit();
  } catch (...) {
    failure = std::current_exception();
  }
  if (failure) {
    dispose_prepared();
    retire_preparation();
    if (close_requested_)
      return ProductionEngineStartStatus::Closing;
    return report_failure();
  }
  if (service_handles.size() != selected.size())
    process_fatal_invariant("prepared service batch returned invalid cardinality");
  for (std::size_t index = 0; index < selected.size(); ++index) {
    auto *request = find_request_locked(selected[index]);
    if (!request || request->state != ProductionEngineRequestState::Submitted ||
        !request->preparing_start ||
        service_handles[index].request_id.raw_id() != request->identity ||
        service_handles[index].request_epoch != request->epoch)
      process_fatal_invariant("prepared service batch returned a foreign request");
    request->service_handle.emplace(service_handles[index]);
    request->state = ProductionEngineRequestState::Executing;
    request->preparing_start.reset();
    ++uncollected_service_request_count_;
  }
  observe_execution_slot_occupancy_locked();
  if (!service_started_) {
    try {
      backend_->start();
    } catch (...) {
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    }
    service_started_ = true;
  }
  dispose_prepared();
  cv_.notify_all();
  return ProductionEngineStartStatus::Started;
}

ProductionEngineCancelStatus
ProductionEngineFacade::cancel(const ProductionEngineRequestHandle &handle) {
  std::unique_lock lock(mutex_);
  auto *request = find_request_locked(handle);
  if (!request)
    return ProductionEngineCancelStatus::InvalidHandle;
  if (request->state == ProductionEngineRequestState::Terminal)
    return ProductionEngineCancelStatus::AlreadyTerminal;
  if (request->state == ProductionEngineRequestState::Submitted) {
    if (!request->prepared_result)
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    request->prepared_result->request_identity = request->identity;
    request->prepared_result->prompt_token_count = request->prompt.size();
    request->prepared_result->cancelled = true;
    request->result = request->prepared_result;
    request->prepared_result.reset();
    request->state = ProductionEngineRequestState::Terminal;
    --admission_.in_use;
    if (request->preparing_start)
      request->preparing_start->request_stop();
    else
      complete_submitted_cancellation_locked(handle, lock);
    cv_.notify_all();
    return ProductionEngineCancelStatus::Cancelled;
  }
  if (!request->service_handle)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  const bool cancelled = [&]() noexcept {
    try {
      return backend_->cancel(*request->service_handle);
    } catch (...) {
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    }
  }();
  if (!cancelled)
    return ProductionEngineCancelStatus::AlreadyTerminal;
  return ProductionEngineCancelStatus::Cancelled;
}

// A cancelled queued request may still have a private preparation reading its
// generation inputs. Terminal delivery retires only after that owner is gone.
void ProductionEngineFacade::complete_submitted_cancellation_locked(
    const ProductionEngineRequestHandle &handle,
    std::unique_lock<std::mutex> &lock) {
  auto *request = find_request_locked(handle);
  if (!request || request->preparing_start || !request->result ||
      !request->result->cancelled || request->terminal_observer_complete)
    process_fatal_invariant("queued cancellation still has input readers");
  if (host_result_retention_ && request->auto_collect)
    unregister_native_completion(handle.request_identity_);
  const auto observer = request->observer;
  const auto result = request->result;
  if (observer.publish_terminal) {
    lock.unlock();
    observer.publish_terminal(observer.context, result);
    lock.lock();
    request = find_request_locked(handle);
    if (!request || request->result != result || request->terminal_observer_complete)
      ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
  request->terminal_observer_complete = true;
  cv_.notify_all();
}

void ProductionEngineFacade::translate_result(
    Request &request, ProductionServiceResult &&result) noexcept {
  try {
    const bool prompt_count_valid =
        result.prompt_token_count == request.prompt.size() ||
        (result.cancelled && result.prompt_token_count == 0);
    if (!request.prepared_result ||
        result.handle.request_id.raw_id() != request.identity ||
        result.handle.request_epoch != request.epoch || !prompt_count_valid ||
        result.generated_token_ids.size() > request.generation.max_new_tokens ||
        (result.stop_reason != GreedyGenerationStopReason::MaximumNewTokens &&
         result.stop_reason != GreedyGenerationStopReason::EndOfSequence &&
         result.stop_reason !=
             GreedyGenerationStopReason::OutputConstraintFailure) ||
        (result.stop_reason ==
             GreedyGenerationStopReason::OutputConstraintFailure &&
         (!request.generation.output_constraint || result.cancelled ||
          result.generated_token_ids.size() >=
              request.generation.max_new_tokens ||
          static_cast<bool>(result.continuation))) ||
        (result.cancelled &&
         result.stop_reason != GreedyGenerationStopReason::MaximumNewTokens) ||
        (!result.cancelled &&
         result.stop_reason == GreedyGenerationStopReason::MaximumNewTokens &&
         result.generated_token_ids.size() !=
             request.generation.max_new_tokens) ||
        (!result.cancelled &&
         result.stop_reason == GreedyGenerationStopReason::EndOfSequence &&
         (result.generated_token_ids.empty() ||
          !request.generation.eos_token_ids.count(
              result.generated_token_ids.back()))))
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    auto &translated = *request.prepared_result;
    translated.request_identity = request.identity;
    translated.prompt_token_count = request.prompt.size();
    translated.generated_token_ids.assign(
        std::make_move_iterator(result.generated_token_ids.begin()),
        std::make_move_iterator(result.generated_token_ids.end()));
    translated.stop_reason = result.stop_reason;
    translated.cancelled = result.cancelled;
    translated.continuation = result.continuation;
    translated.reused_prompt_tokens = result.reused_prompt_tokens;
    if (normalized_hidden_output_) {
      if (result.normalized_hidden_states.is_valid() == result.cancelled ||
          !result.generated_token_ids.empty())
        ::vulformer::process_fatal_invariant("production engine facade invariant");
      translated.normalized_hidden_states = std::move(result.normalized_hidden_states);
    } else if (result.normalized_hidden_states.is_valid()) {
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    }
    request.result = request.prepared_result;
    request.prepared_result.reset();
  } catch (...) {
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
}

void ProductionEngineFacade::collect_result(
    std::uint64_t request_identity, ProductionServiceHandle handle) noexcept {
  std::optional<ProductionServiceResult> service_result;
  try {
    service_result = backend_->wait_result(handle);
    if (!service_result)
      ::vulformer::process_fatal_invariant("production engine facade invariant");
  } catch (...) {
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
  std::unique_lock lock(mutex_);
  const auto it = requests_.find(request_identity);
  if (it == requests_.end() || !it->second->collecting ||
      it->second->state != ProductionEngineRequestState::Executing ||
      it->second->result)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  translate_result(*it->second, std::move(*service_result));
  it->second->state = ProductionEngineRequestState::Terminal;
  --uncollected_service_request_count_;
  observe_execution_slot_occupancy_locked();
  if (host_result_retention_ && it->second->auto_collect)
    unregister_native_completion(request_identity);
  --admission_.in_use;
  const auto observer = it->second->observer;
  const auto result = it->second->result;
  lock.unlock();
  if (observer.publish_terminal)
    observer.publish_terminal(observer.context, result);
  lock.lock();
  const auto current = requests_.find(request_identity);
  if (current == requests_.end() || current->second->result != result ||
      current->second->terminal_observer_complete)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  current->second->terminal_observer_complete = true;
  current->second->collecting = false;
  cv_.notify_all();
  if (dynamic_execution_slots_ &&
      execution_slot_idle_period_.due(ExecutionSlotIdlePeriod::Clock::now())) {
    // O(1) notification also covers explicit native wait_result callers.
    std::lock_guard completion_lock(completion_mutex_);
    execution_slot_event_pending_ = true;
    completion_cv_.notify_one();
  }
}

void ProductionEngineFacade::observe_execution_slot_occupancy_locked() noexcept {
  execution_slot_idle_period_.observe(ExecutionSlotIdlePeriod::Clock::now(),
                                     admission_.allocated_slots,
                                     execution_activity_->active());
}

ExecutionSlotRetirement ProductionEngineFacade::reclaim_idle_execution_slot(
    std::unique_lock<std::mutex> &lock, bool admission_pressure) {
  // O(1) policy/floor publication under mutex_. The coordinator RPC and
  // detached resource disposal run with that request mutex unlocked.
  observe_execution_slot_occupancy_locked();
  const auto logical_in_use = admission_.in_use -
      uncollected_service_request_count_ + execution_activity_->active();
  const auto minimum = std::max({logical_in_use, admission_.limit,
                                 diagnostic_cohort_size_});
  if (!dynamic_execution_slots_ || close_requested_ ||
      lifecycle_ != ProductionEngineLifecycle::Open ||
      (!admission_pressure &&
       !execution_slot_idle_period_.due(ExecutionSlotIdlePeriod::Clock::now())))
    return ExecutionSlotRetirement::Unavailable;
  if (slot_growth_in_progress_ || slot_reclamation_in_progress_)
    return ExecutionSlotRetirement::Deferred;
  if (admission_.allocated_slots <= 1 || minimum >= admission_.allocated_slots)
    return ExecutionSlotRetirement::Unavailable;
  const auto current = admission_.allocated_slots;
  slot_reclamation_in_progress_ = true;
  lock.unlock();
  const auto result = backend_->reclaim_idle_execution_slots(current, minimum);
  lock.lock();
  if (result == ExecutionSlotRetirement::Retired) {
    admission_.allocated_slots = current - 1;
    execution_slot_idle_period_.retired(ExecutionSlotIdlePeriod::Clock::now());
    // A smaller capacity may now be full. End its idle period immediately,
    // even when no more progress arrives before the next completion.
    observe_execution_slot_occupancy_locked();
  }
  slot_reclamation_in_progress_ = false;
  cv_.notify_all();
  return result;
}

void ProductionEngineFacade::register_native_completion(
    std::uint64_t request_identity,
    ProductionEngineProgressObserver observer) noexcept {
  std::lock_guard lock(completion_mutex_);
  const auto available =
      std::find_if(completion_slots_.begin(), completion_slots_.end(),
                   [](const auto &slot) { return !slot.registered; });
  if (available == completion_slots_.end())
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  available->identity = request_identity;
  available->observer = observer;
  available->registered = true;
  available->notified = false;
  available->progress_seen = false;
}

bool ProductionEngineFacade::publish_progress(std::uint64_t request_identity,
                                              std::int64_t token) noexcept {
  ProductionEngineProgressObserver observer;
  {
    // O(C) lookup in C completion slots, plus scalar publication only; the
    // observer callback runs outside this mutex and no GPU work is awaited.
    std::lock_guard lock(completion_mutex_);
    const auto slot = std::find_if(
        completion_slots_.begin(), completion_slots_.end(),
        [&](const auto &candidate) {
          return candidate.registered && candidate.identity == request_identity;
        });
    if (slot == completion_slots_.end())
      return true;
    observer = slot->observer;
  }
  const bool ready =
      !observer.publish_token ||
      observer.publish_token(observer.context, request_identity, token);
  {
    // O(C) lookup in C completion slots, plus scalar publication only; the
    // observer callback runs outside this mutex and no GPU work is awaited.
    std::lock_guard lock(completion_mutex_);
    const auto slot = std::find_if(
        completion_slots_.begin(), completion_slots_.end(),
        [&](const auto &candidate) {
          return candidate.registered && candidate.identity == request_identity;
        });
    if (slot != completion_slots_.end())
      slot->progress_seen = true;
    // O(1) coalesced event only; never take the facade/request lock from a
    // provider callback or perform reclamation on its execution worker.
    execution_slot_event_pending_ |= dynamic_execution_slots_;
  }
  completion_cv_.notify_all();
  return ready;
}

void ProductionEngineFacade::unregister_native_completion(
    std::uint64_t request_identity) noexcept {
  std::lock_guard lock(completion_mutex_);
  const auto slot = std::find_if(
      completion_slots_.begin(), completion_slots_.end(),
      [&](const auto &candidate) {
        return candidate.registered && candidate.identity == request_identity;
      });
  if (slot == completion_slots_.end())
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  for (std::size_t offset = 0; offset < completion_count_; ++offset) {
    const auto index = (completion_head_ + offset) % completion_ring_.size();
    if (completion_ring_[index] != request_identity)
      continue;
    for (std::size_t move = offset; move + 1 < completion_count_; ++move) {
      const auto destination =
          (completion_head_ + move) % completion_ring_.size();
      const auto source =
          (completion_head_ + move + 1) % completion_ring_.size();
      completion_ring_[destination] = completion_ring_[source];
    }
    --completion_count_;
    break;
  }
  *slot = {};
}

void ProductionEngineFacade::enqueue_completion(
    std::uint64_t request_identity) noexcept {
  try {
    std::lock_guard lock(completion_mutex_);
    const auto slot = std::find_if(
        completion_slots_.begin(), completion_slots_.end(),
        [&](const auto &candidate) {
          return candidate.registered && candidate.identity == request_identity;
        });
    if (slot == completion_slots_.end())
      return;
    if (slot->notified || completion_count_ >= completion_ring_.size())
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    const auto tail =
        (completion_head_ + completion_count_) % completion_ring_.size();
    completion_ring_[tail] = request_identity;
    ++completion_count_;
    slot->notified = true;
    completion_cv_.notify_one();
  } catch (...) {
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
}

void ProductionEngineFacade::completion_observer_main() noexcept {
  try {
    for (;;) {
      std::uint64_t identity = 0;
      bool slot_event = false;
      {
        std::unique_lock lock(completion_mutex_);
        completion_cv_.wait(lock, [&] {
          return completion_stop_ || completion_count_ != 0 ||
                 execution_slot_event_pending_;
        });
        slot_event = std::exchange(execution_slot_event_pending_, false);
        if (completion_count_ == 0 && completion_stop_)
          return;
        if (completion_count_ != 0) {
          identity = completion_ring_[completion_head_];
          completion_head_ = (completion_head_ + 1) % completion_ring_.size();
          --completion_count_;
        }
      }
      {
        std::unique_lock lock(mutex_);
        if (identity) {
          const auto found = requests_.find(identity);
          if (found != requests_.end() &&
              found->second->state == ProductionEngineRequestState::Executing &&
              found->second->auto_collect && !found->second->result &&
              !found->second->collecting) {
            if (!found->second->service_handle)
              ::vulformer::process_fatal_invariant("production engine facade invariant");
            found->second->collecting = true;
            auto service_handle = *found->second->service_handle;
            lock.unlock();
            collect_result(identity, std::move(service_handle));
            lock.lock();
          }
        }
        // O(1) elapsed/count probe on ordinary completion/progress events;
        // no timer wakeup or wait for an otherwise idle service is required.
        if (slot_event || identity)
          reclaim_idle_execution_slot(lock);
      }
    }
  } catch (...) {
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
}

void ProductionEngineFacade::stop_completion_observer() noexcept {
  {
    std::lock_guard lock(completion_mutex_);
    completion_stop_ = true;
    completion_cv_.notify_all();
  }
  if (completion_observer_.joinable()) {
    if (completion_observer_.get_id() == std::this_thread::get_id())
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    completion_observer_.join();
  }
}

void ProductionEngineFacade::resume_progress(
    const ProductionEngineRequestHandle &handle) noexcept {
  try {
    std::lock_guard lock(mutex_);
    auto *request = find_request_locked(handle);
    if (!request || request->state != ProductionEngineRequestState::Executing ||
        !request->service_handle)
      return;
    backend_->resume_progress(*request->service_handle);
  } catch (...) {
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
}

ProductionEngineWaitResult
ProductionEngineFacade::wait(const ProductionEngineRequestHandle &handle) {
  ProductionServiceHandle service_handle;
  std::uint64_t request_identity = 0;
  {
    std::unique_lock lock(mutex_);
    auto *request = find_request_locked(handle);
    if (!request)
      return {};
    if (request->result && request->terminal_observer_complete)
      return {ProductionEngineWaitStatus::Ready, request->result};
    if (request->result) {
      cv_.wait(lock, [&] {
        auto *current = find_request_locked(handle);
        return !current || current->terminal_observer_complete;
      });
      request = find_request_locked(handle);
      if (!request)
        return {};
      if (!request->result || !request->terminal_observer_complete)
        ::vulformer::process_fatal_invariant("production engine facade invariant");
      return {ProductionEngineWaitStatus::Ready, request->result};
    }
    if (request->state == ProductionEngineRequestState::Submitted)
      return {ProductionEngineWaitStatus::NotStarted, {}};
    if (request->collecting) {
      cv_.wait(lock, [&] {
        auto *current = find_request_locked(handle);
        return !current ||
               (current->result && current->terminal_observer_complete) ||
               !current->collecting;
      });
      request = find_request_locked(handle);
      if (!request)
        return {};
      if (request->result && request->terminal_observer_complete)
        return {ProductionEngineWaitStatus::Ready, request->result};
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    }
    if (!request->service_handle)
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    request->collecting = true;
    service_handle = *request->service_handle;
    request_identity = request->identity;
  }
  collect_result(request_identity, std::move(service_handle));
  std::lock_guard lock(mutex_);
  auto *request = find_request_locked(handle);
  if (!request || !request->result || !request->terminal_observer_complete)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  return {ProductionEngineWaitStatus::Ready, request->result};
}

ProductionEngineTimedWaitResult
ProductionEngineFacade::wait_for(const ProductionEngineRequestHandle &handle,
                                 std::chrono::milliseconds timeout) {
  std::unique_lock lock(mutex_);
  auto *request = find_request_locked(handle);
  if (!request)
    return {};
  if (request->result && request->terminal_observer_complete)
    return {ProductionEngineTimedWaitStatus::Ready, request->result};
  if (timeout.count() == 0)
    return {ProductionEngineTimedWaitStatus::WouldBlock, {}};
  const auto terminal = [&] {
    const auto *current = find_request_locked(handle);
    return !current || (current->result && current->terminal_observer_complete);
  };
  if (!cv_.wait_for(lock, timeout, terminal))
    return {ProductionEngineTimedWaitStatus::Timeout, {}};
  request = find_request_locked(handle);
  if (!request)
    return {};
  if (!request->result || !request->terminal_observer_complete)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  return {ProductionEngineTimedWaitStatus::Ready, request->result};
}

ProductionEngineTakeResult
ProductionEngineFacade::take_result(ProductionEngineRequestHandle &&handle) {
  std::lock_guard lock(mutex_);
  auto *request = find_request_locked(handle);
  if (!request)
    return {};
  if (!request->result || !request->terminal_observer_complete)
    return {ProductionEngineTakeStatus::NotReady, {}};
  auto result = request->result;
  if (request->auto_collect && !host_result_retention_)
    unregister_native_completion(handle.request_identity_);
  requests_.erase(handle.request_identity_);
  handle.engine_identity_ = 0;
  handle.request_identity_ = 0;
  handle.request_epoch_ = 0;
  handle.authority_ = 0;
  ++taken_;
  cv_.notify_all();
  return {ProductionEngineTakeStatus::Taken, std::move(result)};
}

void ProductionEngineFacade::collect_after_shutdown() noexcept {
  for (;;) {
    std::uint64_t identity = 0;
    ProductionServiceHandle handle;
    {
      std::unique_lock lock(mutex_);
      auto it = std::find_if(
          requests_.begin(), requests_.end(), [](const auto &entry) {
            return entry.second->state ==
                       ProductionEngineRequestState::Executing &&
                   !entry.second->result;
          });
      if (it == requests_.end())
        break;
      if (!it->second->service_handle)
        ::vulformer::process_fatal_invariant("production engine facade invariant");
      if (it->second->collecting) {
        const auto waiting_identity = it->first;
        cv_.wait(lock, [&] {
          const auto current = requests_.find(waiting_identity);
          return current == requests_.end() || current->second->result ||
                 !current->second->collecting;
        });
        const auto current = requests_.find(waiting_identity);
        if (current != requests_.end() && !current->second->result)
          ::vulformer::process_fatal_invariant("production engine facade invariant");
        continue;
      }
      it->second->collecting = true;
      identity = it->first;
      handle = *it->second->service_handle;
    }
    collect_result(identity, std::move(handle));
  }
}

ProductionEngineCloseStatus ProductionEngineFacade::close() {
  std::lock_guard close_claim(close_mutex_);
  {
    std::unique_lock lock(mutex_);
    if (lifecycle_ == ProductionEngineLifecycle::Closed)
      return ProductionEngineCloseStatus::Complete;
    close_requested_ = true;
    // Stop callbacks only wake private preparation; they neither dispose its
    // resources nor wait for its retirement under this publication mutex.
    for (const auto &[_, request] : requests_)
      if (request->preparing_start)
        request->preparing_start->request_stop();
    cv_.notify_all();
    cv_.wait(lock, [&] { return submission_claims_ == 0 && !slot_reclamation_in_progress_; });
    lifecycle_ = ProductionEngineLifecycle::Closing;
    for (auto &[identity, request] : requests_)
      if (request->state == ProductionEngineRequestState::Submitted) {
        if (!request->prepared_result)
          ::vulformer::process_fatal_invariant("production engine facade invariant");
        request->prepared_result->request_identity = request->identity;
        request->prepared_result->prompt_token_count = request->prompt.size();
        request->prepared_result->cancelled = true;
        request->result = request->prepared_result;
        request->prepared_result.reset();
        request->state = ProductionEngineRequestState::Terminal;
        --admission_.in_use;
        if (request->auto_collect || request->observer.publish_terminal)
          ::vulformer::process_fatal_invariant("production engine facade invariant");
        request->terminal_observer_complete = true;
      }
    cv_.notify_all();
    cv_.wait(lock, [&] {
      return std::none_of(requests_.begin(), requests_.end(),
                          [](const auto &entry) {
                            return entry.second->auto_collect &&
                                   !entry.second->terminal_observer_complete;
                          });
    });
  }
  if (!service_shutdown_complete_) {
    try {
      backend_->shutdown();
      service_shutdown_complete_ = true;
    } catch (...) {
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    }
  }
  collect_after_shutdown();
  try {
    {
      std::lock_guard lock(mutex_);
      if (!requests_.empty())
        return ProductionEngineCloseStatus::ResultsRetained;
    }
    stop_completion_observer();
    std::lock_guard lock(mutex_);
    final_service_snapshot_ = backend_->snapshot();
    final_observation_ = backend_->request_observation(false);
    final_kv_map_ = backend_->request_observation(true);
    // Release diagnostic-only retained owners together with the backend; a
    // closed facade must not keep KV or device allocations alive for readback.
    memory_snapshot_ = {};
    backend_.reset();
    tokenizer_.reset();
    lifecycle_ = ProductionEngineLifecycle::Closed;
    cv_.notify_all();
  } catch (...) {
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  }
  return ProductionEngineCloseStatus::Complete;
}

// References belong to the backend's independent retained owner. Withdrawal
// must not hold the facade mutex while releasing physical resources.
bool ProductionEngineFacade::release_continuation(
    RetainedContinuationStore::Handle handle) {
  return backend_->release_continuation(handle);
}

std::string ProductionEngineFacade::request_diagnostics(
    const ProductionEngineRequestHandle &handle) {
  ProductionServiceHandle service_handle;
  {
    std::lock_guard lock(mutex_);
    const auto *request = find_request_locked(handle);
    if (!request || !request->service_handle)
      return "request has no live service handle";
    service_handle = *request->service_handle;
  }
  return backend_->request_diagnostics(service_handle);
}

std::vector<AttentionWorkspaceUsage>
ProductionEngineFacade::attention_workspace_usage(bool consume) const {
  // O(D) scalar counters for D devices; registry locks never wait on GPU work.
  std::lock_guard lock(mutex_);
  return backend_ ? backend_->attention_workspace_usage(consume)
                  : std::vector<AttentionWorkspaceUsage>{};
}

ServiceObservationRead
ProductionEngineFacade::request_observation(bool include_kv_slots) const {
  // O(1) detached pointer read and asynchronous refresh request. The
  // observation owner does not join admission, result collection or shutdown.
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock())
    return {};
  if (backend_)
    return backend_->request_observation(include_kv_slots);
  return include_kv_slots ? final_kv_map_ : final_observation_;
}

ProductionEngineSnapshot ProductionEngineFacade::snapshot() const {
  std::lock_guard lock(mutex_);
  ProductionEngineSnapshot result;
  result.engine_identity = engine_identity_;
  result.model_instance = model_instance_;
  result.lifecycle = lifecycle_;
  result.capability = capability_;
  result.owns_cpu_runtime = owns_cpu_runtime_;
  result.facade_capacity = max_completed_results_;
  result.applied_limits = applied_limits_;
  result.activation_storage = activation_storage_;
  result.computation_mode = computation_mode_;
  if (memory_snapshot_)
    result.memory = memory_snapshot_();
  result.executing = execution_activity_->active();
  result.taken = taken_;
  result.model_id = model_id_;
  result.model_revision = model_revision_;
  for (const auto &[identity, request] : requests_) {
    switch (request->state) {
    case ProductionEngineRequestState::Submitted:
      ++result.submitted;
      break;
    case ProductionEngineRequestState::Executing:
      break;
    case ProductionEngineRequestState::Terminal:
      ++result.terminal;
      ++result.retained_results;
      if (request->result && request->result->cancelled)
        ++result.cancelled;
      break;
    }
  }
  if (backend_)
    result.service = backend_->snapshot();
  else if (final_service_snapshot_)
    result.service = *final_service_snapshot_;
  if (backend_ && result.service.fixed_pool) {
    const auto &pool = *result.service.fixed_pool;
    result.memory.fixed_pool_allocation_bytes = pool.physical_bytes;
    result.memory.fixed_pool_free_pages = pool.free_pages;
    result.memory.fixed_pool_reserved_pages = pool.reserved_pages;
    result.memory.fixed_pool_occupied_pages = pool.occupied_pages;
    result.memory.fixed_pool_retiring_pages = pool.retiring_pages;
  }
  result.memory.gpu_only_default_total_tokens =
      result.service.gpu_only_default_total_tokens;
  result.memory.resident_gpu_kv_pages = result.service.resident_gpu_kv_pages;
  result.memory.resident_cpu_kv_pages = result.service.resident_cpu_kv_pages;
  result.memory.resident_gpu_kv_layers = result.service.resident_gpu_kv_layers;
  result.memory.resident_cpu_kv_layers = result.service.resident_cpu_kv_layers;
  result.memory.resident_cpu_kv_model_layers =
      result.service.resident_cpu_kv_model_layers;
  result.memory.active_cpu_kv_model_layers =
      result.service.active_cpu_kv_model_layers;
  return result;
}

void ProductionEngineFacade::test_only_release_before_admission() {
  backend_->test_only_hold_before_admission(false);
}

void ProductionEngineFacade::test_only_wait_for_progress_before_submit_return(
    bool wait) {
  std::lock_guard lock(mutex_);
  test_only_wait_for_progress_before_submit_return_ = wait;
}

void ProductionEngineFacade::test_only_fail_next_start_preparation() {
  std::lock_guard lock(mutex_);
  ++test_only_start_preparation_failures_;
}

void ProductionEngineFacade::test_only_hold_next_before_admission(bool hold) {
  backend_->test_only_hold_before_admission(hold);
}

bool ProductionEngineFacade::test_only_wait_before_admission() {
  return backend_->test_only_wait_before_admission();
}

void ProductionEngineFacade::test_only_hold_next_admitted_work(bool hold) {
  backend_->test_only_hold_admitted_work(hold);
}

void ProductionEngineFacade::test_only_hold_planning_claims(bool hold) {
  backend_->test_only_hold_planning_claims(hold);
}

void ProductionEngineFacade::test_only_hold_new_physical_claims(bool hold) {
  backend_->test_only_hold_new_physical_claims(hold);
}

bool ProductionEngineFacade::test_only_wait_inside_admitted_work() {
  return backend_->test_only_wait_inside_admitted_work();
}

void ProductionEngineFacade::test_only_set_coordinator_event_hook(
    void *context,
    void (*hook)(void *, PagedTransformerCoordinatorTestObservation) noexcept) {
  backend_->test_only_set_coordinator_event_hook(context, hook);
}

#ifdef VULFORMER_ENABLE_VULKAN
void ProductionEngineFacade::test_only_set_physical_after_import_hook(
    void *context,
    void (*hook)(void *, const TransformerVulkanBackend *, std::size_t,
                 int) noexcept) {
  backend_->test_only_set_physical_after_import_hook(context, hook);
}
#endif

void ProductionEngineFacade::test_only_hold_vulkan_expert_dispatch(bool hold) {
  backend_->test_only_hold_vulkan_expert_dispatch(hold);
}

void ProductionEngineFacade::test_only_wait_vulkan_expert_members(
    std::size_t count) {
  backend_->test_only_wait_vulkan_expert_members(count);
}

void ProductionEngineFacade::test_only_stop_dense_gemma_service() {
  if (!backend_ || model_kind_ != ProductionEngineModelKind::DenseGemma4)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  backend_->shutdown();
}

void ProductionEngineFacade::test_only_consume_dense_gemma_result(
    const ProductionEngineRequestHandle &handle) {
  ProductionServiceHandle service_handle;
  {
    std::lock_guard lock(mutex_);
    auto *request = find_request_locked(handle);
    if (!request || !request->service_handle ||
        model_kind_ != ProductionEngineModelKind::DenseGemma4)
      ::vulformer::process_fatal_invariant("production engine facade invariant");
    service_handle = *request->service_handle;
  }
  if (!backend_->wait_result(service_handle))
    ::vulformer::process_fatal_invariant("production engine facade invariant");
}

void ProductionEngineFacade::test_only_mismatch_dense_gemma_result_epoch(
    const ProductionEngineRequestHandle &handle) {
  std::lock_guard lock(mutex_);
  auto *request = find_request_locked(handle);
  if (!request || !request->service_handle ||
      model_kind_ != ProductionEngineModelKind::DenseGemma4)
    ::vulformer::process_fatal_invariant("production engine facade invariant");
  ++request->service_handle->request_epoch;
}

} // namespace vulformer
