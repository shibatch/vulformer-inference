#include "execution/architectures/paged_transformer/common/transformer_recurrent_state.hpp"

#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/qwen4_moe/qwen4_moe_model_package.hpp"
#include "execution/protocol/causal_convolution.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "tensor_arena.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace vulformer {

namespace {

TensorDesc qwen4_ple_history_desc(const Qwen4MoePlePackage &ple,
                                 const TransformerExecutionConfig &config) {
  const auto taps = static_cast<std::size_t>(ple.layer.convolution.tensor().desc().shape.at(1));
  const auto length = causal_convolution_history_width(taps, ple.dilation);
  return TensorDesc::f32(
      {to_int64_checked(config.residual_width()), to_int64_checked(length)});
}

std::vector<std::size_t>
recurrent_layers(const TransformerExecutionConfig &config) {
  std::vector<std::size_t> result;
  for (std::size_t layer = 0; layer < config.layer_count; ++layer)
    if (config.attention_kind(layer) == TransformerAttentionKind::GatedDelta)
      result.push_back(layer);
  return result;
}

std::vector<TransformerRecurrentState::Arena> host_arena(
    const std::shared_ptr<const DenseTransformerExecutionModel> &model) {
  if (!model)
    throw std::invalid_argument("recurrent request requires model geometry");
  auto layers = recurrent_layers(model->config());
  if (layers.empty())
    return {};
  auto layout = std::make_shared<const TransformerRecurrentState::ArenaLayout>(
      TransformerRecurrentState::plan_arena(model->config(), layers));
  auto storage = TensorStorage::make_host(
      Place::local_cpu(), TensorMemoryKind::HostPageable, layout->bytes);
  return {{std::move(layout), std::move(storage)}};
}

} // namespace

TransformerRecurrentState::ArenaLayout TransformerRecurrentState::plan_arena(
    const TransformerExecutionConfig &config,
    std::span<const std::size_t> logical_layers, const Qwen4MoeModelPackage *qwen4,
    std::size_t token_capacity, std::size_t verification_rows) {
  if (qwen4 && (qwen4->layers.size() != config.layer_count || !token_capacity))
    throw std::invalid_argument("Qwen 4 device history requires a funded context");
  TensorArenaLayout tensors;
  const auto region = [&](TensorDesc desc) {
    const auto offset = tensors.append(desc);
    return ArenaLayout::Region{std::move(desc), offset};
  };
  const auto checkpoint_region = [&](const std::optional<ArenaLayout::Region> &history)
      -> std::optional<ArenaLayout::Region> {
    if (!history || verification_rows < 2)
      return std::nullopt;
    return region(TensorDesc::f32({to_int64_checked(verification_rows - 1),
                                   to_int64_checked(history->desc.element_count)}));
  };
  ArenaLayout result;
  result.layers.reserve(logical_layers.size());
  std::vector<bool> selected(config.layer_count);
  for (const auto layer : logical_layers) {
    if (layer >= config.layer_count || selected[layer])
      throw std::invalid_argument("recurrent arena requires distinct logical layers");
    selected[layer] = true;
    ArenaLayout::Layer layout{layer};
    if (config.attention_kind(layer) == TransformerAttentionKind::GatedDelta) {
      if (!config.gated_delta)
        throw std::invalid_argument("recurrent state requires gated delta geometry");
      layout.recurrent = region(config.gated_delta->state_desc());
      layout.convolution = region(config.gated_delta->history_desc());
    }
    if (qwen4) {
      const auto &parameters = qwen4->layers[layer];
      if (parameters.ple)
        layout.ple = region(qwen4_ple_history_desc(*parameters.ple, config));
      if (parameters.indexer) {
        const auto width = to_int64_checked(parameters.indexer->head_width);
        const auto groups = token_capacity / parameters.indexer->group_size;
        if (groups)
          layout.index_keys = region(TensorDesc::f32({to_int64_checked(groups), width}));
        layout.index_tail = region(TensorDesc::f32({width}));
      }
    }
    if (!layout.recurrent && !layout.ple && !layout.index_tail)
      throw std::invalid_argument("selected layer has no recurrent history");
    layout.recurrent_checkpoints = checkpoint_region(layout.recurrent);
    layout.convolution_checkpoints = checkpoint_region(layout.convolution);
    layout.ple_checkpoints = checkpoint_region(layout.ple);
    layout.index_tail_checkpoints = checkpoint_region(layout.index_tail);
    result.layers.push_back(std::move(layout));
  }
  result.bytes = tensors.bytes();
  return result;
}

void append_qwen4_ple_tokens(std::vector<std::int64_t> &history,
                             std::span<const std::int64_t> tokens,
                             std::size_t capacity) {
  const auto tail = tokens.last(std::min(tokens.size(), capacity));
  const auto keep = std::min(history.size(), capacity - tail.size());
  history.erase(history.begin(), history.end() - keep);
  history.insert(history.end(), tail.begin(), tail.end());
}

std::size_t TransformerRecurrentState::required_bytes(
    const TransformerExecutionConfig &config) {
  return required_bytes(config, recurrent_layers(config));
}

std::size_t TransformerRecurrentState::required_bytes(
    const TransformerExecutionConfig &config,
    std::span<const std::size_t> logical_layers) {
  return plan_arena(config, logical_layers).bytes;
}

std::size_t TransformerRecurrentState::required_host_bytes(
    const DenseTransformerExecutionModel &model, std::size_t token_capacity) {
  auto bytes = required_bytes(model.config());
  if (const auto *qwen4 = model.qwen4())
    for (const auto &layer : qwen4->layers) {
      if (layer.ple) {
        bytes = checked_add(bytes, qwen4_ple_history_desc(*layer.ple, model.config()).byte_size);
        bytes = checked_add(bytes, checked_mul(layer.ple->embedding.preceding_tokens(),
                                               sizeof(std::int64_t)));
      }
      if (layer.indexer) {
        const auto &indexer = *layer.indexer;
        const auto groups = checked_add(1, token_capacity / indexer.group_size);
        bytes = checked_add(bytes, checked_mul(groups, checked_mul(indexer.head_width, sizeof(float))));
      }
    }
  return bytes;
}

TransformerRecurrentState::TransformerRecurrentState(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    ModelExecutionRequestId request)
    : TransformerRecurrentState(model, request, host_arena(model)) {}

TransformerRecurrentState::TransformerRecurrentState(
    std::shared_ptr<const DenseTransformerExecutionModel> model,
    ModelExecutionRequestId request, std::span<const Arena> arenas)
    : model_(std::move(model)), request_(request) {
  if (!model_ || !request_.is_valid())
    throw std::invalid_argument(
        "recurrent request requires model geometry and request identity");
  const auto &config = model_->config();
  if (!config.gated_delta && !model_->qwen4())
    throw std::invalid_argument("recurrent state requires layered request history");
  layers_.resize(config.layer_count);
  layer_tokens_.resize(config.layer_count);
  for (std::size_t index = 0; index < arenas.size(); ++index) {
    const auto &arena = arenas[index];
    if (!arena.layout || !arena.layout->bytes || !arena.storage ||
        arena.storage->capacity_bytes() < arena.layout->bytes ||
        (arena.storage->is_host_storage() && !arena.storage->is_host_writable()))
      throw std::invalid_argument(
          "recurrent arena requires initialized writable storage of the planned capacity");
    for (const auto &previous : arenas.first(index))
      if (previous.storage->storage_identity() ==
          arena.storage->storage_identity())
        throw std::invalid_argument("recurrent arenas cannot share storage");
    if (arena.copy_device_ranges) {
      if (copy_device_ranges_ && copy_device_ranges_ != arena.copy_device_ranges)
        throw std::invalid_argument("recurrent arenas require one device copy provider");
      copy_device_ranges_ = arena.copy_device_ranges;
    }
    all_layers_on_device_ &=
        arena.storage->memory_kind() == TensorMemoryKind::GpuDeviceLocal;
    bytes_ = checked_add(bytes_, arena.layout->bytes);
    const auto bind = [&](const ArenaLayout::Region &region) {
      return ModelExecutionTensorBinding::output(TensorHandle(
          region.desc, arena.storage, region.offset, region.desc.byte_size));
    };
    for (const auto &offset : arena.layout->layers) {
      if (offset.logical_layer >= config.layer_count || layers_[offset.logical_layer])
        throw std::invalid_argument("invalid or duplicate recurrent arena layer");
      auto layer = offset.recurrent
          ? std::make_unique<Layer>(Layer{bind(*offset.recurrent), bind(*offset.convolution)})
          : std::make_unique<Layer>();
      if (offset.ple || offset.index_tail) {
        layer->qwen4 = std::make_unique<Qwen4LayerState>();
        if (offset.ple)
          layer->qwen4->ple_convolution.emplace(bind(*offset.ple));
        if (offset.index_keys)
          layer->qwen4->device_index_keys.emplace(bind(*offset.index_keys));
        if (offset.index_tail)
          layer->qwen4->device_index_tail.emplace(bind(*offset.index_tail));
      }
      const auto checkpoint = [&](const auto &region) -> TensorHandle {
        return region ? bind(*region).tensor() : TensorHandle{};
      };
      layer->device_checkpoints = {
          checkpoint(offset.recurrent_checkpoints), checkpoint(offset.convolution_checkpoints),
          checkpoint(offset.ple_checkpoints), checkpoint(offset.index_tail_checkpoints)};
      layers_[offset.logical_layer] = std::move(layer);
    }
  }
  for (const auto layer : recurrent_layers(config))
    if (!layers_[layer])
      throw std::invalid_argument("recurrent layer has no selected storage arena");
  if (const auto *qwen4 = model_->qwen4()) {
    for (std::size_t index = 0; index < qwen4->layers.size(); ++index) {
      const auto &source = qwen4->layers[index];
      if (!source.ple && !source.indexer)
        continue;
      if (!layers_[index])
        layers_[index] = std::make_unique<Layer>();
      auto &layer = *layers_[index];
      if (!layer.qwen4)
        layer.qwen4 = std::make_unique<Qwen4LayerState>();
      auto &history = *layer.qwen4;
      if (source.ple) {
        if (!history.ple_convolution) {
          const auto desc = qwen4_ple_history_desc(*source.ple, config);
          auto storage = TensorStorage::make_host(
              Place::local_cpu(), TensorMemoryKind::HostPageable, desc.byte_size);
          history.ple_convolution.emplace(ModelExecutionTensorBinding::output(
              TensorHandle(desc, std::move(storage), 0, desc.byte_size)));
          bytes_ = checked_add(bytes_, desc.byte_size);
          all_layers_on_device_ = false;
        }
        history.ple_tokens.reserve(source.ple->embedding.preceding_tokens());
      }
      if (source.indexer && !history.device_index_tail) {
        history.index_tail.resize(source.indexer->head_width);
        all_layers_on_device_ = false;
      }
    }
  }
  active_layers_ = std::ranges::count_if(layers_, [](const auto &layer) {
    return bool(layer);
  });
}

const TransformerRecurrentState::Layer &
TransformerRecurrentState::layer(std::size_t logical_layer) const {
  // O(1): inspect immutable layer inventory and the request validity bit only.
  std::lock_guard lock(mutex_);
  if (!usable_ || logical_layer >= layers_.size() || !layers_[logical_layer])
    throw std::invalid_argument(
        "request has no usable recurrent state for this layer");
  return *layers_[logical_layer];
}

ModelInstanceAuthority
TransformerRecurrentState::model_instance() const noexcept {
  return model_->model_instance();
}

ModelExecutionRequestId TransformerRecurrentState::request() const noexcept {
  // O(1): execution identity metadata only.
  std::lock_guard lock(mutex_);
  return request_;
}

void TransformerRecurrentState::rebind_execution(
    ModelExecutionRequestId request) {
  // O(1): exclusive settled history changes identity, never its tensor storage.
  std::lock_guard lock(mutex_);
  if (!request.is_valid() || !can_rebind_execution_locked())
    throw std::invalid_argument("cannot rebind unsettled recurrent history");
  request_ = request;
}

bool TransformerRecurrentState::can_rebind_execution_locked() const noexcept {
  return usable_ && steps_.empty() && !draft_suffix_open_;
}

bool TransformerRecurrentState::can_rebind_execution() const noexcept {
  // O(1): settled/usable metadata, no tensor read or prepared-step traversal.
  std::lock_guard lock(mutex_);
  return can_rebind_execution_locked();
}

std::size_t TransformerRecurrentState::committed_tokens() const noexcept {
  // O(1): token metadata only.
  std::lock_guard lock(mutex_);
  return committed_tokens_;
}

bool TransformerRecurrentState::usable() const noexcept {
  // O(1): validity metadata only.
  std::lock_guard lock(mutex_);
  return usable_;
}

bool TransformerRecurrentState::has_live_steps() const noexcept {
  // O(1): prepared-range inventory only.
  std::lock_guard lock(mutex_);
  return !steps_.empty();
}

std::size_t TransformerRecurrentState::layer_readable_tokens(
    std::size_t logical_layer) const {
  // O(1) metadata, matching begin_layer/complete_layer's exact layer frontier.
  std::lock_guard lock(mutex_);
  if (logical_layer >= layers_.size() || !layers_[logical_layer])
    throw std::invalid_argument("recurrent frontier requires a selected recurrent layer");
  return layer_tokens_[logical_layer];
}

std::size_t TransformerRecurrentState::next_step_begin() const noexcept {
  // O(1): the last prepared range defines the next entrance.
  std::lock_guard lock(mutex_);
  return steps_.empty() ? committed_tokens_ : steps_.back()->end;
}

bool TransformerRecurrentState::stage_verification_checkpoints(
    std::size_t rows, const ReserveCheckpointStorage &reserve) {
  struct Region {
    TensorHandle DevicePrefixCheckpoints::*view;
    std::size_t layer;
    TensorDesc desc;
    std::size_t offset;
  };
  struct Device {
    TensorHandle exemplar;
    TensorArenaLayout layout;
    std::vector<Region> regions;
    CheckpointStorageGrant grant;
  };
  std::vector<Device> devices;
  const auto add = [&](std::size_t index, const ModelExecutionTensorBinding &history,
                       TensorHandle DevicePrefixCheckpoints::*view) {
    const auto &tensor = history.tensor();
    if (!tensor.is_valid() || tensor.storage()->is_host_storage())
      return;
    const auto desc = TensorDesc::f32({to_int64_checked(rows - 1),
                                     to_int64_checked(tensor.desc().element_count)});
    const auto &reserved = layers_[index]->device_checkpoints.*view;
    if (reserved.is_valid() && reserved.desc().byte_size >= desc.byte_size)
      return;
    auto owner = std::ranges::find_if(devices, [&](const auto &device) {
      return device.exemplar.storage()->place() == tensor.storage()->place();
    });
    if (owner == devices.end())
      owner = devices.emplace(devices.end(), Device{tensor, TensorArenaLayout{}, {}, {}});
    const auto offset = owner->layout.append(desc);
    owner->regions.push_back({view, index, desc, offset});
  };
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    if (!layers_[index])
      continue;
    const auto &layer = *layers_[index];
    add(index, layer.recurrent, &DevicePrefixCheckpoints::recurrent);
    add(index, layer.convolution, &DevicePrefixCheckpoints::convolution);
    if (layer.qwen4 && layer.qwen4->ple_convolution)
      add(index, *layer.qwen4->ple_convolution, &DevicePrefixCheckpoints::ple_convolution);
    if (layer.qwen4 && layer.qwen4->device_index_tail)
      add(index, *layer.qwen4->device_index_tail, &DevicePrefixCheckpoints::index_tail);
  }
  if (devices.empty())
    return true;
  for (auto &device : devices) {
    device.grant = reserve(device.exemplar, device.layout.bytes());
    if (!device.grant)
      return false;
  }
  auto checkpoints = std::make_shared<std::vector<DevicePrefixCheckpoints>>(layers_.size());
  for (const auto &device : devices) {
    auto storage = device.grant();
    if (!storage)
      process_fatal_invariant("Qwen 4 verification storage grant returned no backing");
    for (const auto &region : device.regions)
      (*checkpoints)[region.layer].*region.view =
          TensorHandle(region.desc, storage, region.offset, region.desc.byte_size);
  }
  std::lock_guard lock(mutex_);
  if (!steps_.empty() || staged_verification_checkpoints_)
    process_fatal_invariant("Qwen 4 verification scratch was staged while another step owned history");
  staged_verification_checkpoints_ = std::move(checkpoints);
  return true;
}

void TransformerRecurrentState::discard_staged_verification_checkpoints() noexcept {
  std::shared_ptr<const std::vector<DevicePrefixCheckpoints>> retired;
  {
    std::lock_guard lock(mutex_);
    retired.swap(staged_verification_checkpoints_);
  }
}

std::shared_ptr<TransformerRecurrentState::Step>
TransformerRecurrentState::acquire(std::size_t begin, std::size_t rows,
                                   bool verification) {
  const auto maximum = model_->config().maximum_sequence_length;
  if (!rows || begin > maximum || rows > maximum - begin)
    throw std::invalid_argument("recurrent step exceeds context capacity");
  // Construct the per-step progress inventory before taking the metadata lock.
  auto step = std::make_shared<Step>();
  step->begin = begin;
  step->end = begin + rows;
  step->remaining = active_layers_;
  step->layers.resize(layers_.size(), Step::Progress::Pending);
  if (verification) {
    if (!model_->qwen4() || rows < 2)
      throw std::invalid_argument("recurrent verification requires a Qwen 4 candidate range");
    step->checkpoints.resize(layers_.size());
    std::shared_ptr<const std::vector<DevicePrefixCheckpoints>> extra;
    {
      std::lock_guard lock(mutex_);
      extra = staged_verification_checkpoints_;
    }
    for (std::size_t index = 0; index < layers_.size(); ++index) {
      if (!layers_[index])
        continue;
      auto &checkpoints = step->checkpoints[index];
      const auto &layer = *layers_[index];
      const auto allocate_for = [&](std::vector<float> &output,
                                    TensorHandle DevicePrefixCheckpoints::*view,
                                    const ModelExecutionTensorBinding &binding) {
        const auto &tensor = binding.tensor();
        if (!tensor.is_valid())
          return;
        const auto elements = tensor.desc().element_count;
        if (tensor.storage()->is_host_storage()) {
          output.resize(checked_mul(rows - 1, elements));
        } else {
          const auto desc = TensorDesc::f32({to_int64_checked(rows - 1), to_int64_checked(elements)});
          const auto &reserved = extra && ((*extra)[index].*view).is_valid()
              ? (*extra)[index].*view : layer.device_checkpoints.*view;
          if (!reserved.is_valid() || reserved.desc().byte_size < desc.byte_size)
            throw std::logic_error("Qwen 4 device verification exceeds its reserved history checkpoints");
          checkpoints.device.*view =
              TensorHandle(desc, reserved.storage(), reserved.offset_bytes(), desc.byte_size);
        }
      };
      allocate_for(checkpoints.recurrent, &DevicePrefixCheckpoints::recurrent, layer.recurrent);
      allocate_for(checkpoints.convolution, &DevicePrefixCheckpoints::convolution, layer.convolution);
      if (!layer.qwen4)
        continue;
      const auto &source = model_->qwen4()->layers[index];
      if (source.ple) {
        allocate_for(checkpoints.ple_convolution, &DevicePrefixCheckpoints::ple_convolution,
                     *layer.qwen4->ple_convolution);
        checkpoints.ple_tokens_before.reserve(source.ple->embedding.preceding_tokens());
      }
      if (source.indexer) {
        if (layer.qwen4->device_index_tail)
          allocate_for(checkpoints.index_tail, &DevicePrefixCheckpoints::index_tail,
                       *layer.qwen4->device_index_tail);
        else
          checkpoints.index_tail.resize(checked_mul(rows - 1, source.indexer->head_width));
      }
    }
  }
  // O(1) metadata plus deque append; no tensor allocation or numerical work.
  std::lock_guard lock(mutex_);
  const auto frontier = steps_.empty() ? committed_tokens_ : steps_.back()->end;
  if (!usable_ || begin != frontier ||
      (!steps_.empty() && (verification || !steps_.back()->checkpoints.empty())))
    throw std::invalid_argument(
        "recurrent step does not follow the exact prepared token range");
  steps_.push_back(step);
  return step;
}

const TransformerRecurrentState::Layer &
TransformerRecurrentState::begin_layer(Step &step, std::size_t logical_layer) {
  // O(1): claim this layer, then release the lock before any persistent write.
  std::lock_guard lock(mutex_);
  if (!usable_ || step.retired || logical_layer >= layers_.size() ||
      !layers_[logical_layer] ||
      step.layers[logical_layer] != Step::Progress::Pending ||
      layer_tokens_[logical_layer] != step.begin)
    process_fatal_invariant(
        "recurrent layer entrance differs from its predecessor token range");
  step.layers[logical_layer] = Step::Progress::Running;
  step.consumed = true;
  return *layers_[logical_layer];
}

void TransformerRecurrentState::complete_layer(
    Step &step, std::size_t logical_layer) noexcept {
  // O(1): publish the exact layer frontier after its physical work completes.
  std::lock_guard lock(mutex_);
  if (!usable_ || step.retired || logical_layer >= layers_.size() ||
      !layers_[logical_layer] ||
      step.layers[logical_layer] != Step::Progress::Running ||
      layer_tokens_[logical_layer] != step.begin || !step.remaining)
    process_fatal_invariant(
        "recurrent layer completion has no exact consuming step");
  step.layers[logical_layer] = Step::Progress::Complete;
  layer_tokens_[logical_layer] = step.end;
  --step.remaining;
}

void TransformerRecurrentState::validate_commit(const Step &step) const {
  // O(1): per-layer completion was accumulated at the owning transition.
  std::lock_guard lock(mutex_);
  if (!usable_ || step.retired || steps_.empty() ||
      steps_.front().get() != &step || step.begin != committed_tokens_ ||
      step.remaining)
    throw std::logic_error(
        "recurrent request cannot commit this unfinished or unordered step");
}

void TransformerRecurrentState::commit(Step &step) noexcept {
  // O(1): retire only this validated front; a successor keeps its own progress.
  std::lock_guard lock(mutex_);
  if (!usable_ || step.retired || steps_.empty() ||
      steps_.front().get() != &step || step.remaining ||
      step.begin != committed_tokens_)
    process_fatal_invariant("recurrent commit lost its exact step authority");
  committed_tokens_ = step.end;
  step.retired = true;
  steps_.pop_front();
}

void TransformerRecurrentState::copy_device_ranges(
    std::span<const DeviceCopy> copies) const {
  if (copies.empty())
    return;
  if (!copy_device_ranges_)
    process_fatal_invariant("recurrent device checkpoint has no copy provider");
  copy_device_ranges_(copies);
}

void TransformerRecurrentState::commit_verified_prefix(
    Step &step, std::size_t rows) noexcept {
  if (step.checkpoints.empty() || !rows || rows > step.end - step.begin)
    process_fatal_invariant("recurrent verification prefix has no matching candidate range");
  if (rows == step.end - step.begin) {
    commit(step);
    return;
  }
  {
    std::lock_guard lock(mutex_);
    if (!usable_ || step.retired || steps_.size() != 1 ||
        steps_.front().get() != &step || step.remaining ||
        step.begin != committed_tokens_)
      process_fatal_invariant("recurrent verification prefix lost its exact step authority");
  }

  // The only live step is verification, so no successor can enter a layer
  // while the coordinator restores the accepted prefix outside the lock.
  const auto end = step.begin + rows;
  std::vector<DeviceCopy> restores;
  const auto restore = [&](const std::vector<float> &values, const TensorHandle &checkpoint,
                           const ModelExecutionTensorBinding &binding) {
    const auto &tensor = binding.tensor();
    if (checkpoint.is_valid()) {
      const auto bytes = tensor.desc().byte_size;
      const auto offset = checked_add(checkpoint.offset_bytes(),
                                      checked_mul(rows - 1, bytes));
      restores.push_back(
          {TensorHandle(tensor.desc(), checkpoint.storage(), offset, bytes), tensor});
      return;
    }
    const auto width = tensor.desc().element_count;
    auto *data = reinterpret_cast<float *>(
        tensor.storage()->host_ptr() + tensor.offset_bytes());
    std::copy_n(values.data() + (rows - 1) * width, width, data);
  };
  for (std::size_t index = 0; index < layers_.size(); ++index) {
    if (!layers_[index])
      continue;
    const auto &layer = *layers_[index];
    const auto &checkpoints = step.checkpoints[index];
    if (layer.recurrent.tensor().is_valid()) {
      restore(checkpoints.recurrent, checkpoints.device.recurrent, layer.recurrent);
      restore(checkpoints.convolution, checkpoints.device.convolution, layer.convolution);
    }
    if (!layer.qwen4)
      continue;
    auto &history = *layer.qwen4;
    const auto &source = model_->qwen4()->layers[index];
    if (source.ple) {
      restore(checkpoints.ple_convolution, checkpoints.device.ple_convolution,
              *history.ple_convolution);
      history.ple_tokens = checkpoints.ple_tokens_before;
      append_qwen4_ple_tokens(history.ple_tokens,
          std::span(*checkpoints.ple_candidates).first(rows),
          source.ple->embedding.preceding_tokens());
    }
    if (source.indexer) {
      const auto width = source.indexer->head_width;
      if (history.device_index_tail) {
        // Future readers address only the committed group count. A completed
        // group in the rejected suffix is overwritten on its next completion.
        restore(checkpoints.index_tail, checkpoints.device.index_tail, *history.device_index_tail);
      } else {
        history.index_keys.resize((end / source.indexer->group_size) * width);
        std::copy_n(checkpoints.index_tail.data() + (rows - 1) * width,
                    width, history.index_tail.data());
      }
    }
  }
  copy_device_ranges(restores);

  std::lock_guard lock(mutex_);
  for (std::size_t index = 0; index < layers_.size(); ++index)
    if (layers_[index])
      layer_tokens_[index] = end;
  committed_tokens_ = end;
  step.retired = true;
  steps_.pop_front();
}

void TransformerRecurrentState::abandon(Step &step) noexcept {
  // O(prepared steps): erase this range and invalidate dependent successors.
  // No state-sized copy or numerical work occurs under the metadata lock.
  std::lock_guard lock(mutex_);
  if (step.retired)
    return;
  const auto found =
      std::find_if(steps_.begin(), steps_.end(),
                   [&](const auto &p) { return p.get() == &step; });
  if (found == steps_.end())
    process_fatal_invariant("recurrent abandoned step lost its range owner");
  // Only an unconsumed tail can be retried. A predecessor's removal also
  // invalidates the already-authorized inputs of any following range.
  if (step.consumed || std::next(found) != steps_.end())
    usable_ = false;
  for (auto next = found; next != steps_.end(); ++next)
    (*next)->retired = true;
  steps_.erase(found, steps_.end());
}

Qwen4MtpDraftSuffix::Qwen4MtpDraftSuffix(
    RequestPagedKvState &paged, TransformerRecurrentState &recurrent)
    : paged_(&paged), recurrent_(&recurrent), begin_(0) {
  const auto *draft = recurrent.model_->qwen4();
  if (!draft || !draft->draft_input || draft->layers.size() != 1 ||
      !draft->layers.front().indexer || draft->layers.front().ple ||
      paged.config().layer_count != 1 ||
      paged.execution_request().value != recurrent.request().raw_id())
    throw std::invalid_argument("Qwen 4 draft suffix requires a private indexer history");

  // This worker owns the draft request. Release the KV placement borrow
  // before copying its settled numerical state.
  {
    auto boundary = paged.try_borrow_placement();
    if (!boundary || boundary.committed_tokens() <= 0)
      throw std::logic_error("Qwen 4 draft suffix requires a settled seed row");
    begin_ = static_cast<std::size_t>(boundary.committed_tokens());
  }

  const auto &layer = *recurrent.layers_.front();
  const auto &history = *layer.qwen4;
#ifdef VULFORMER_ENABLE_VULKAN
  if (history.device_index_tail) {
    const auto &tail = history.device_index_tail->tensor();
    const auto &scratch = layer.device_checkpoints.index_tail;
    if (!scratch.is_valid() || scratch.desc().element_count < tail.desc().element_count)
      throw std::invalid_argument("Qwen 4 draft suffix tail snapshot is not funded");
    initial_device_tail_ = TensorHandle(tail.desc(), scratch.storage(),
                                        scratch.offset_bytes(), tail.desc().byte_size);
  } else
#endif
    initial_tail_.resize(draft->layers.front().indexer->head_width);

  {
    std::lock_guard lock(recurrent.mutex_);
    if (!recurrent.usable_ || recurrent.draft_suffix_open_ ||
        !recurrent.steps_.empty() || recurrent.committed_tokens_ != begin_ ||
        recurrent.layer_tokens_.front() != begin_)
      process_fatal_invariant("Qwen 4 draft suffix frontiers differ");
    if (!initial_tail_.empty()) {
      if (history.index_tail.size() != initial_tail_.size())
        process_fatal_invariant("Qwen 4 draft suffix tail shape");
      std::ranges::copy(history.index_tail, initial_tail_.begin());
    }
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (initial_device_tail_.is_valid()) {
    const std::array copies{TransformerRecurrentState::DeviceCopy{
        history.device_index_tail->tensor(), initial_device_tail_}};
    recurrent.copy_device_ranges(copies);
  }
#endif
  {
    std::lock_guard lock(recurrent.mutex_);
    recurrent.draft_suffix_open_ = true;
  }
}

Qwen4MtpDraftSuffix::~Qwen4MtpDraftSuffix() { discard(); }

void Qwen4MtpDraftSuffix::discard() noexcept {
  auto *recurrent = std::exchange(recurrent_, nullptr);
  if (!recurrent)
    return;
  {
    std::lock_guard lock(recurrent->mutex_);
    if (!recurrent->draft_suffix_open_ || !recurrent->steps_.empty())
      process_fatal_invariant("Qwen 4 draft suffix settlement ownership");
    // A failed numerical step leaves the private history unusable. Its
    // request owner reclaims the complete arena when the request retires.
    if (!recurrent->usable_) {
      recurrent->draft_suffix_open_ = false;
      return;
    }
  }
#ifdef VULFORMER_ENABLE_VULKAN
  if (initial_device_tail_.is_valid()) {
    const std::array copies{TransformerRecurrentState::DeviceCopy{initial_device_tail_,
        recurrent->layers_.front()->qwen4->device_index_tail->tensor()}};
    recurrent->copy_device_ranges(copies);
  }
#endif
  auto boundary = paged_->try_borrow_placement();
  if (!boundary)
    process_fatal_invariant("Qwen 4 draft suffix still has a live KV step");
  const auto current = boundary.committed_tokens();
  {
    std::lock_guard lock(recurrent->mutex_);
    if (current < static_cast<int>(begin_) ||
        recurrent->committed_tokens_ != static_cast<std::size_t>(current) ||
        recurrent->layer_tokens_.front() != recurrent->committed_tokens_)
      process_fatal_invariant("Qwen 4 draft suffix settlement frontiers differ");
    if (!initial_tail_.empty()) {
      const auto &indexer = *recurrent->model_->qwen4()->layers.front().indexer;
      auto &history = *recurrent->layers_.front()->qwen4;
      const auto prefix_values = (begin_ / indexer.group_size) * indexer.head_width;
      if (history.index_keys.size() < prefix_values)
        process_fatal_invariant("Qwen 4 draft suffix lost pooled keys");
      history.index_keys.resize(prefix_values);
      std::ranges::copy(initial_tail_, history.index_tail.begin());
    }
    // On device the logical frontier hides stale completed groups, which
    // are overwritten when their next completion is authorized.
    recurrent->layer_tokens_.front() = begin_;
    recurrent->committed_tokens_ = begin_;
    recurrent->draft_suffix_open_ = false;
  }
  boundary.publish_reused_prefix(static_cast<int>(begin_));
}

TransformerRecurrentStep::TransformerRecurrentStep(
    std::shared_ptr<TransformerRecurrentState> state, std::size_t begin,
    std::size_t rows, bool verification)
    : state_(std::move(state)) {
  if (!state_)
    throw std::invalid_argument("recurrent step requires its request state");
  step_ = state_->acquire(begin, rows, verification);
}

TransformerRecurrentStep::~TransformerRecurrentStep() {
  state_->abandon(*step_);
}

const TransformerRecurrentState::Layer &
TransformerRecurrentStep::begin_layer(std::size_t layer) {
  return state_->begin_layer(*step_, layer);
}

TransformerRecurrentState::PrefixCheckpoints *
TransformerRecurrentStep::prefix_checkpoints(std::size_t layer) noexcept {
  return step_->checkpoints.empty() ? nullptr : &step_->checkpoints[layer];
}

std::size_t TransformerRecurrentStep::begin() const noexcept {
  return step_->begin;
}
std::size_t TransformerRecurrentStep::rows() const noexcept {
  return step_->end - step_->begin;
}

void TransformerRecurrentStep::complete_layer(std::size_t layer) noexcept {
  state_->complete_layer(*step_, layer);
}

void TransformerRecurrentStep::validate_commit_preflight() const {
  state_->validate_commit(*step_);
}

void TransformerRecurrentStep::commit_prevalidated() noexcept {
  state_->commit(*step_);
}

void TransformerRecurrentStep::commit_verified_prefix(std::size_t rows) noexcept {
  state_->commit_verified_prefix(*step_, rows);
}

} // namespace vulformer
