#pragma once

#include "execution/architectures/paged_transformer/common/dense_transformer_execution_model.hpp"
#include "execution/protocol/model_execution_protocol.hpp"

#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace vulformer {

class TransformerRecurrentStep;
class RequestPagedKvState;

void append_qwen4_ple_tokens(std::vector<std::int64_t> &history,
                             std::span<const std::int64_t> tokens,
                             std::size_t capacity);

// Request-owned recurrent and convolution history, separate from paged KV.
// Prepared successors share their arenas in exact per-layer token order. Their
// complete-step commits remain ordered by the common request controller;
// neither preparation nor a layer update waits for an unrelated layer.
class TransformerRecurrentState {
public:
  struct Qwen4LayerState {
    std::optional<ModelExecutionTensorBinding> ple_convolution;
    std::optional<ModelExecutionTensorBinding> device_index_keys, device_index_tail;
    std::vector<std::int64_t> ple_tokens;
    std::vector<float> index_keys;
    std::vector<float> index_tail;
  };
  struct ArenaLayout {
    struct Region {
      TensorDesc desc;
      std::size_t offset;
    };
    struct Layer {
      std::size_t logical_layer;
      std::optional<Region> recurrent, convolution, ple, index_keys, index_tail;
      std::optional<Region> recurrent_checkpoints, convolution_checkpoints,
          ple_checkpoints, index_tail_checkpoints;
    };
    std::vector<Layer> layers;
    std::size_t bytes = 0;
  };
  struct DevicePrefixCheckpoints {
    TensorHandle recurrent, convolution, ple_convolution, index_tail;
  };
  struct Layer {
    ModelExecutionTensorBinding recurrent;
    ModelExecutionTensorBinding convolution;
    // Only the step holding the layer entrance may mutate these histories.
    std::unique_ptr<Qwen4LayerState> qwen4;
    DevicePrefixCheckpoints device_checkpoints;
  };
  // One contiguous checkpoint per nonfinal candidate row. Verification
  // owns the range exclusively until the accepted prefix is settled.
  struct PrefixCheckpoints {
    std::vector<float> recurrent, convolution, ple_convolution, index_tail;
    DevicePrefixCheckpoints device;
    std::vector<std::int64_t> ple_tokens_before;
    std::shared_ptr<const std::vector<std::int64_t>> ple_candidates;
  };
  struct DeviceCopy {
    TensorHandle source;
    TensorHandle destination;
  };
  // The arena provider completes the supplied copy batch before returning.
  using CopyDeviceRanges = void (*)(std::span<const DeviceCopy>);
  // A provider supplies storage initialized before its first numerical read
  // (the first GPU consuming command may perform that initialization).
  // This owner resolves both tensor offsets and capacity; storage stays live
  // through the layer bindings and their existing request/range leases.
  struct Arena {
    std::shared_ptr<const ArenaLayout> layout;
    std::shared_ptr<TensorStorage> storage;
    CopyDeviceRanges copy_device_ranges = nullptr;
  };

  TransformerRecurrentState(
      std::shared_ptr<const DenseTransformerExecutionModel> model,
      ModelExecutionRequestId request);
  TransformerRecurrentState(
      std::shared_ptr<const DenseTransformerExecutionModel> model,
      ModelExecutionRequestId request, std::span<const Arena> arenas);
  // Capacity planning and construction resolve the same selected tensor layout.
  static std::size_t required_bytes(const TransformerExecutionConfig &config);
  static std::size_t required_host_bytes(const DenseTransformerExecutionModel &model,
                                         std::size_t token_capacity);
  static std::size_t required_bytes(const TransformerExecutionConfig &config,
                                    std::span<const std::size_t> logical_layers);
  // The device plan retains this inventory through allocation and binding.
  static ArenaLayout plan_arena(const TransformerExecutionConfig &config,
                                std::span<const std::size_t> logical_layers,
                                const Qwen4MoeModelPackage *qwen4 = nullptr,
                                std::size_t token_capacity = 0,
                                std::size_t verification_rows = 0);
  using CheckpointStorageGrant = std::function<std::shared_ptr<TensorStorage>()>;
  using ReserveCheckpointStorage = std::function<CheckpointStorageGrant(
      const TensorHandle &, std::size_t)>;
  // The coordinator funds the next verification before publishing its rows.
  // A miss leaves the startup checkpoints and request history intact.
  bool stage_verification_checkpoints(std::size_t rows, const ReserveCheckpointStorage &reserve);
  void discard_staged_verification_checkpoints() noexcept;
  const Layer &layer(std::size_t logical_layer) const;
  ModelExecutionRequestId request() const noexcept;
  // Exclusive retained-history checkout may assign a new execution identity
  // only while no prepared range remains.
  void rebind_execution(ModelExecutionRequestId request);
  // Probe under an exclusive retained-history checkout; it prevents new
  // steps between this predicate and the later identity publication.
  bool can_rebind_execution() const noexcept;
  ModelInstanceAuthority model_instance() const noexcept;
  std::size_t committed_tokens() const noexcept;
  std::size_t layer_readable_tokens(std::size_t logical_layer) const;
  std::size_t bytes() const noexcept { return bytes_; }
  bool usable() const noexcept;
  bool has_live_steps() const noexcept;
  // Immutable selected arena placement; no numerical progress is implied.
  bool all_layers_on_device() const noexcept { return all_layers_on_device_; }
  // The preparation frontier includes authorized but uncommitted successors.
  std::size_t next_step_begin() const noexcept;

private:
  friend class TransformerRecurrentStep;
  friend class Qwen4MtpDraftSuffix;
  struct Step {
    enum class Progress : unsigned char { Pending, Running, Complete };
    std::size_t begin, end, remaining;
    std::vector<Progress> layers;
    std::vector<PrefixCheckpoints> checkpoints;
    bool consumed = false, retired = false;
  };
  std::shared_ptr<Step> acquire(std::size_t begin, std::size_t rows, bool verification);
  const Layer &begin_layer(Step &step, std::size_t layer);
  void complete_layer(Step &step, std::size_t layer) noexcept;
  void validate_commit(const Step &step) const;
  void commit(Step &step) noexcept;
  void commit_verified_prefix(Step &step, std::size_t rows) noexcept;
  void abandon(Step &step) noexcept;
  void copy_device_ranges(std::span<const DeviceCopy> copies) const;

  bool can_rebind_execution_locked() const noexcept;
  std::shared_ptr<const DenseTransformerExecutionModel> model_;
  ModelExecutionRequestId request_;
  CopyDeviceRanges copy_device_ranges_ = nullptr;
  std::size_t bytes_ = 0;
  std::size_t active_layers_ = 0;
  std::vector<std::unique_ptr<Layer>> layers_;
  // Only metadata is protected. Numerical work and allocation run outside
  // this lock. Each live layer may have just one consuming step at a time.
  mutable std::mutex mutex_;
  std::deque<std::shared_ptr<Step>> steps_;
  std::shared_ptr<const std::vector<DevicePrefixCheckpoints>> staged_verification_checkpoints_;
  std::vector<std::size_t> layer_tokens_;
  std::size_t committed_tokens_ = 0;
  bool usable_ = true;
  bool all_layers_on_device_ = true;
  bool draft_suffix_open_ = false;
};

// A private draft can evaluate multiple one-row steps before the target
// verifies its proposals. Its owner retains one QSA tail and reuses the same
// reserved KV pages. Settling discards every provisional draft row so later
// draft inputs are seeded from the target's accepted residuals.
class Qwen4MtpDraftSuffix final {
public:
  Qwen4MtpDraftSuffix(RequestPagedKvState &paged, TransformerRecurrentState &recurrent);
  ~Qwen4MtpDraftSuffix();
  Qwen4MtpDraftSuffix(const Qwen4MtpDraftSuffix &) = delete;
  Qwen4MtpDraftSuffix &operator=(const Qwen4MtpDraftSuffix &) = delete;

  void discard() noexcept;

private:
  RequestPagedKvState *paged_;
  TransformerRecurrentState *recurrent_;
  std::size_t begin_;
  std::vector<float> initial_tail_;
#ifdef VULFORMER_ENABLE_VULKAN
  TensorHandle initial_device_tail_;
#endif
};

// Exact request/range lease retained by both the StepPlan and its numerical
// units. Old leases can never complete or abandon a later prepared step.
class TransformerRecurrentStep {
public:
  TransformerRecurrentStep(std::shared_ptr<TransformerRecurrentState> state,
                           std::size_t begin, std::size_t rows,
                           bool verification = false);
  ~TransformerRecurrentStep();
  TransformerRecurrentStep(const TransformerRecurrentStep &) = delete;
  TransformerRecurrentStep &
  operator=(const TransformerRecurrentStep &) = delete;
  // Claim the layer immediately before its first persistent write. The caller
  // has already received the predecessor dependency from the common scheduler.
  const TransformerRecurrentState::Layer &begin_layer(std::size_t layer);
  TransformerRecurrentState::PrefixCheckpoints *
  prefix_checkpoints(std::size_t layer) noexcept;
  std::size_t begin() const noexcept;
  std::size_t rows() const noexcept;
  void complete_layer(std::size_t layer) noexcept;
  void validate_commit_preflight() const;
  void commit_prevalidated() noexcept;
  void commit_verified_prefix(std::size_t rows) noexcept;

private:
  std::shared_ptr<TransformerRecurrentState> state_;
  std::shared_ptr<TransformerRecurrentState::Step> step_;
};

} // namespace vulformer
