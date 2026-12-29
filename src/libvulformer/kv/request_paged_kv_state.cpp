#include "kv/request_paged_kv_state.hpp"
#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "kv/cpu_kv_page_writer.hpp"
#include "model_utils.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <ranges>
#include <stdexcept>

namespace vulformer {
namespace {

int checked_dim_product(int count, int dimension) {
  if (count <= 0 || dimension <= 0)
    throw std::runtime_error("paged KV head layout is invalid or overflows");
  const auto product = checked::try_multiply(count, dimension);
  if (!product)
    throw std::runtime_error("paged KV head layout is invalid or overflows");
  return product.value();
}

bool same_layout(const KvTensorLayout &a, const KvTensorLayout &b) {
  return a.element_type == b.element_type && a.quantization == b.quantization &&
         a.entry_capacity == b.entry_capacity && a.entry_dim == b.entry_dim &&
         a.group_size == b.group_size &&
         a.data_bytes_per_page == b.data_bytes_per_page &&
         a.metadata_bytes_per_page == b.metadata_bytes_per_page &&
         a.alignment == b.alignment &&
         a.block_format == b.block_format && a.head_count == b.head_count &&
         a.head_dim == b.head_dim && a.rotary_dim == b.rotary_dim &&
         a.entry_stride_bytes == b.entry_stride_bytes;
}

bool byte_ranges_overlap(const float *left, size_t left_count,
                         const float *right, size_t right_count) {
  if (left_count == 0 || right_count == 0)
    return false;
  const auto left_bytes = checked::try_multiply(left_count, sizeof(float));
  const auto right_bytes = checked::try_multiply(right_count, sizeof(float));
  if (!left_bytes || !right_bytes)
    throw std::runtime_error("paged KV publication byte size overflows");
  const auto left_range = bytes::try_address_range(left, left_bytes.value());
  const auto right_range = bytes::try_address_range(right, right_bytes.value());
  if (!left_range || !right_range)
    throw std::runtime_error("paged KV publication address range overflows");
  return bytes::ranges_overlap(left_range.value(), right_range.value());
}

RequestPagedKvHostRange cpu_token_planes(CpuKvTokenRange range) {
  RequestPagedKvHostRange host;
  host.backing = std::move(range.backing);
  host.key_layout = range.key_layout;
  host.value_layout = range.value_layout;
  host.key_bytes = range.keys;
  host.value_bytes = range.values;
  host.key_entry_stride_bytes = range.key_layout.entry_stride_bytes;
  host.value_entry_stride_bytes = range.value_layout.entry_stride_bytes;
  if (!range.key_layout.block_format) {
    host.keys = reinterpret_cast<float *>(range.keys);
    host.key_row_stride = range.key_layout.entry_dim;
  }
  if (!range.value_layout.block_format) {
    host.values = reinterpret_cast<float *>(range.values);
    host.value_row_stride = range.value_layout.entry_dim;
  }
  return host;
}

// The CPU owner lends an exact token interval and holds the backing
// generation through the execution lease.
class CpuRequestPagedKvReservation final
    : public RequestPagedKvReservationAuthority {
public:
  explicit CpuRequestPagedKvReservation(
      std::shared_ptr<CpuLayeredKvPageManager> manager,
      RequestPagedKvConfig config)
      : manager_(std::move(manager)), config_(std::move(config)) {
    if (!manager_)
      throw std::invalid_argument("paged KV manager must not be null");
    config_.resolve_layer_geometry();
    config_.validate();
    if (manager_->n_layers() != config_.physical_layer_count() ||
        manager_->tokens_per_page() != config_.tokens_per_page)
      throw std::runtime_error("paged KV manager geometry mismatch");
    if (manager_->key_dim() !=
            checked_dim_product(config_.kv_head_count, config_.key_head_dim) ||
        manager_->value_dim() !=
            checked_dim_product(config_.kv_head_count, config_.value_head_dim))
      throw std::runtime_error(
          "paged KV manager key/value head layout mismatch");
    if (manager_->block_format() != config_.block_format ||
        manager_->encoded_key_only() != config_.encoded_key_only)
      throw std::runtime_error("paged KV manager storage mode differs");
    for (int layer = 0; layer < config_.physical_layer_count(); ++layer) {
      if (!manager_->owns_layer(layer) ||
          config_.storage_layer(layer) != layer)
        continue;
      const auto &expected = config_.layer(layer);
      const auto &stored = manager_->layer_region(layer);
      const bool matches = config_.block_format
          ? stored.kv_head_count == expected.kv_head_count &&
              stored.key_head_dim == expected.key_head_dim &&
              stored.value_head_dim == expected.value_head_dim
          : stored.kv_head_count * stored.key_head_dim >= expected.key_row_width() &&
              stored.kv_head_count * stored.value_head_dim >= expected.value_row_width();
      if (!matches)
        throw std::runtime_error("paged KV owner storage shape differs");
    }
  }

  const RequestPagedKvConfig &config() const noexcept override {
    return config_;
  }
  int total_pages() const noexcept override { return manager_->total_pages(); }
  KvPageReservationStatus reserve_initial(RequestId request,
                                          int token_capacity) override {
    return manager_->underlying_manager()->reserve_initial(request, token_capacity, committed_);
  }
  void note_committed_tokens(int tokens) noexcept override {
    if (tokens && tokens < prefix_tokens_)
      process_fatal_invariant("CPU KV commit would modify a shared prefix");
    committed_->store(tokens ? tokens - prefix_tokens_ : 0, std::memory_order_relaxed);
  }
  KvPageReservationStatus ensure_capacity(RequestId request,
                                          int logical_tokens, int committed_tokens) override {
    if (logical_tokens < prefix_tokens_ || committed_tokens < prefix_tokens_)
      throw std::logic_error("CPU KV growth cannot precede its shared prefix");
    return manager_->ensure_capacity(request, logical_tokens - prefix_tokens_,
                                     committed_tokens - prefix_tokens_);
  }
  void release(RequestId request) override { manager_->release(request); }
  int request_page_count(RequestId request) const override {
    return manager_->request_page_count(request);
  }
  int request_token_capacity(RequestId request) const override {
    const auto physical = manager_->request_token_capacity(request);
    return prefix_tokens_ + std::min(physical, std::numeric_limits<int>::max() - prefix_tokens_);
  }
  void bind_shared_prefix(std::shared_ptr<const CpuRequestPagedKvReservation> source,
                          int tokens, std::shared_ptr<const void> reader) {
    if (!source || !reader || tokens <= 0 || prefix_source_ ||
        source->prefix_source_ || source->manager_ != manager_ ||
        source->committed_->load(std::memory_order_relaxed) < tokens ||
        manager_->request_token_capacity(config_.request))
      throw std::logic_error("CPU KV shared prefix requires a fresh suffix and a committed source");
    prefix_tokens_ = tokens;
    prefix_source_ = std::move(source);
    prefix_reader_ = std::move(reader);
  }
  int immutable_host_prefix_tokens() const noexcept override { return prefix_tokens_; }
  bool has_host_storage(int layer) const noexcept override {
    return layer >= 0 && layer < config_.layer_count &&
           manager_->owns_layer(config_.storage_layer(layer));
  }
  std::optional<RequestPagedKvHostRange> host_token_range(
      int layer, int begin, int count) const override {
    if (begin < prefix_tokens_) {
      if (begin < 0 || count > prefix_tokens_ - begin)
        throw std::logic_error("CPU KV range crosses the shared-prefix boundary");
      return prefix_source_->host_token_range(layer, begin, count);
    }
    auto range = manager_->layer_token_range(
        config_.request, config_.storage_layer(layer), begin - prefix_tokens_, count);
    if (!range)
      return std::nullopt;
    return cpu_token_planes(std::move(*range));
  }
private:
  std::shared_ptr<CpuLayeredKvPageManager> manager_;
  RequestPagedKvConfig config_;
  std::shared_ptr<std::atomic<int>> committed_ = std::make_shared<std::atomic<int>>(0);
  std::shared_ptr<const CpuRequestPagedKvReservation> prefix_source_;
  std::shared_ptr<const void> prefix_reader_;
  int prefix_tokens_ = 0;
};

// A request uses one transaction over any number of physical owners. Each
// host interval resolves through its layer owner.
class CompositeRequestPagedKvReservation final
    : public RequestPagedKvReservationAuthority {
public:
  CompositeRequestPagedKvReservation(
      std::vector<std::shared_ptr<RequestPagedKvReservationAuthority>> owners,
      std::vector<std::size_t> owner_by_physical_layer,
      RequestPagedKvConfig config)
      : owners_(std::move(owners)),
        owner_by_physical_layer_(std::move(owner_by_physical_layer)),
        config_(std::move(config)) {
    config_.resolve_layer_geometry();
    config_.validate();
    if (owners_.empty() ||
        owner_by_physical_layer_.size() !=
            static_cast<std::size_t>(config_.physical_layer_count()))
      throw std::invalid_argument("composite paged KV owner count");
    std::vector<bool> used(owners_.size());
    for (std::size_t owner = 0; owner < owners_.size(); ++owner) {
      const auto &provider = owners_[owner];
      if (!provider || provider->config().request != config_.request ||
          provider->config().layer_count != config_.layer_count ||
          provider->config().tokens_per_page != config_.tokens_per_page ||
          provider->config().layer_geometry != config_.layer_geometry ||
          provider->config().kv_head_count != config_.kv_head_count ||
          provider->config().key_head_dim != config_.key_head_dim ||
          provider->config().value_head_dim != config_.value_head_dim ||
          provider->config().block_format != config_.block_format ||
          provider->config().encoded_key_only != config_.encoded_key_only ||
          std::find_if(owners_.begin(), owners_.begin() + owner,
                       [&](const auto &earlier) {
                         return earlier.get() == provider.get();
                       }) != owners_.begin() + owner)
        throw std::invalid_argument("composite paged KV provider geometry");
    }
    for (int layer = 0; layer < config_.physical_layer_count(); ++layer) {
      const auto index = owner_by_physical_layer_[static_cast<std::size_t>(layer)];
      if (index >= owners_.size())
        throw std::invalid_argument("composite paged KV physical owner index");
      if (config_.storage_layer(layer) != layer) {
        if (index != owner_by_physical_layer_[static_cast<std::size_t>(
                         config_.storage_layer(layer))])
          throw std::invalid_argument("composite paged KV alias owner differs");
        continue;
      }
      used[index] = true;
      const auto &provider = *owners_[index];
      if (provider.config().residency_for_layer(layer) !=
              config_.residency_for_layer(layer) ||
          provider.has_host_storage(layer) !=
              (config_.residency_for_layer(layer) == KvPageResidencyTier::Cpu))
        throw std::invalid_argument("composite paged KV physical ownership");
    }
    if (std::find(used.begin(), used.end(), false) != used.end())
      throw std::invalid_argument("composite paged KV has unused provider");
  }

  const RequestPagedKvConfig &config() const noexcept override {
    return config_;
  }
  int total_pages() const noexcept override {
    int capacity = owners_.front()->total_pages();
    for (const auto &owner : owners_)
      capacity = std::min(capacity, owner->total_pages());
    return capacity;
  }
  KvPageReservationStatus reserve_initial(RequestId request,
                                          int token_capacity) override {
    KvPageReservationStatus canonical;
    for (std::size_t index = 0; index < owners_.size(); ++index) {
      auto result = owners_[index]->reserve_initial(request, token_capacity);
      if (!result.ok) {
        result.owner_index = index;
        for (std::size_t rollback = index; rollback > 0; --rollback)
          owners_[rollback - 1]->release(request);
        return result;
      }
      if (!index)
        canonical = result;
    }
    return canonical;
  }
  KvPageReservationStatus ensure_capacity(RequestId request,
                                          int logical_tokens, int committed_tokens) override {
    KvPageReservationStatus canonical;
    for (std::size_t index = 0; index < owners_.size(); ++index) {
      auto result = owners_[index]->ensure_capacity(request, logical_tokens, committed_tokens);
      if (!result.ok) {
        result.owner_index = index;
        return result;
      }
      if (!index)
        canonical = result;
    }
    return canonical;
  }
  bool permits_active_gpu_growth() const noexcept override {
    return config_.all_physical_layers_gpu() &&
           std::all_of(owners_.begin(), owners_.end(), [](const auto &owner) {
             return owner->permits_active_gpu_growth();
           });
  }
  std::unique_ptr<RequestPagedKvActiveGrowthPreparation>
  prepare_active_gpu_growth(RequestId request,
                            int required_pages,
                            KvPageReservationStatus *refusal = nullptr) override {
    class CompositePreparation final
        : public RequestPagedKvActiveGrowthPreparation {
    public:
      std::vector<std::unique_ptr<RequestPagedKvActiveGrowthPreparation>>
          owners;
      void commit() noexcept override {
        for (auto &owner : owners)
          owner->commit();
      }
    };
    auto prepared = std::make_unique<CompositePreparation>();
    prepared->owners.reserve(owners_.size());
    for (std::size_t index = 0; index < owners_.size(); ++index) {
      auto physical = owners_[index]->prepare_active_gpu_growth(request, required_pages, refusal);
      if (!physical) {
        if (refusal)
          refusal->owner_index = index;
        return {};
      }
      prepared->owners.push_back(std::move(physical));
    }
    return prepared;
  }
  void note_committed_tokens(int tokens) noexcept override {
    for (const auto &owner : owners_)
      owner->note_committed_tokens(tokens);
  }
  void release(RequestId request) override {
    for (auto owner = owners_.rbegin(); owner != owners_.rend(); ++owner)
      (*owner)->release(request);
  }
  int request_page_count(RequestId request) const override {
    return owners_.front()->request_page_count(request);
  }
  int request_token_capacity(RequestId request) const override {
    int capacity = owners_.front()->request_token_capacity(request);
    for (const auto &owner : owners_)
      capacity = std::min(capacity, owner->request_token_capacity(request));
    return capacity;
  }
  bool binds_backend(const RequestPagedKvReservationAuthority &backend)
      const noexcept override {
    return this == &backend ||
           std::any_of(owners_.begin(), owners_.end(), [&](const auto &owner) {
             return owner.get() == &backend;
           });
  }
  void note_physical_residency(int layer,
                               KvPageResidencyTier tier) noexcept override {
    if (layer < 0 || layer >= config_.physical_layer_count() ||
        config_.physical_layer_residency.empty())
      process_fatal_invariant("mixed KV residency publication geometry");
    config_.physical_layer_residency[static_cast<std::size_t>(layer)] = tier;
  }
  std::shared_ptr<RequestPagedKvReservationAuthority>
  physical_backend(int layer) const noexcept override {
    if (layer < 0 || layer >= config_.layer_count)
      return {};
    return owners_[owner_by_physical_layer_[static_cast<std::size_t>(
        config_.storage_layer(layer))]];
  }
  bool has_host_storage(int layer) const noexcept override {
    return layer >= 0 && layer < config_.layer_count &&
           physical_owner(layer).has_host_storage(layer);
  }
  std::optional<RequestPagedKvHostRange> host_token_range(
      int layer, int begin, int count) const override {
    return physical_owner(layer).host_token_range(layer, begin, count);
  }

private:
  const RequestPagedKvReservationAuthority &physical_owner(int layer) const {
    return *owners_[owner_by_physical_layer_.at(
        static_cast<std::size_t>(config_.storage_layer(layer)))];
  }
  std::vector<std::shared_ptr<RequestPagedKvReservationAuthority>> owners_;
  std::vector<std::size_t> owner_by_physical_layer_;
  RequestPagedKvConfig config_;
};

} // namespace


int RequestPagedKvLayerConfig::key_row_width() const {
  return checked_dim_product(kv_head_count, key_head_dim);
}

int RequestPagedKvLayerConfig::value_row_width() const {
  return checked_dim_product(kv_head_count, value_head_dim);
}

void RequestPagedKvLayerConfig::validate() const {
  (void)key_row_width();
  (void)value_row_width();
}

void RequestPagedKvConfig::resolve_layer_geometry() {
  if (!layer_geometry.empty())
    return;
  if (layer_count <= 0)
    throw std::runtime_error(
        "RequestPagedKvConfig layer count must be positive");
  layer_geometry.assign(
      static_cast<std::size_t>(layer_count),
      RequestPagedKvLayerConfig{kv_head_count, key_head_dim, value_head_dim});
}

KvOwnerTokenLayout RequestPagedKvConfig::token_layout(int physical_layer) const {
  const auto &geometry = layer(physical_layer);
  return {kv_token_byte_layout(geometry.kv_head_count, geometry.key_head_dim,
                               0, block_format),
          kv_token_byte_layout(geometry.kv_head_count, geometry.value_head_dim,
                               0, value_block_format())};
}

KvLayeredPageByteLayout
RequestPagedKvConfig::page_byte_layout(size_t alignment) const {
  if (layer_count <= 0 || tokens_per_page <= 0)
    throw std::invalid_argument("paged KV byte geometry is invalid");
  std::vector<KvLayerByteGeometry> layers;
  layers.reserve(static_cast<size_t>(layer_count));
  if (layer_geometry.empty()) {
    for (int index = 0; index < layer_count; ++index)
      layers.push_back({-1, kv_head_count, key_head_dim, value_head_dim});
  } else {
    if (layer_geometry.size() != static_cast<size_t>(layer_count))
      throw std::invalid_argument("paged KV layer geometry count differs");
    for (const auto &layer : layer_geometry)
      layers.push_back({layer.storage_layer, layer.kv_head_count,
                        layer.key_head_dim, layer.value_head_dim});
  }
  return kv_layered_page_byte_layout(tokens_per_page, layers, block_format,
                                      encoded_key_only, alignment);
}

void RequestPagedKvConfig::fix_cpu_layer_range(int begin, int end) {
  if (begin < 0 || end < begin || end > physical_layer_count())
    throw std::invalid_argument("fixed CPU KV layer range exceeds model geometry");
  if (!physical_layer_residency.empty() &&
      physical_layer_residency.size() !=
          static_cast<std::size_t>(physical_layer_count()))
    throw std::invalid_argument("fixed CPU KV layer placement count mismatch");
  fixed_cpu_layer_begin = begin;
  fixed_cpu_layer_end = end;
  if (begin == end)
    return;
  if (physical_layer_residency.empty())
    physical_layer_residency.assign(physical_layer_count(), residency);
  std::fill(physical_layer_residency.begin() + begin,
            physical_layer_residency.begin() + end, KvPageResidencyTier::Cpu);
}

void RequestPagedKvConfig::fix_cpu_layer_prefix(int prefix) {
  fix_cpu_layer_range(0, prefix);
}

bool RequestPagedKvConfig::is_fixed_cpu_layer(int index) const {
  const auto owner = layer_geometry.empty() ? index : storage_layer(index);
  return owner >= fixed_cpu_layer_begin && owner < fixed_cpu_layer_end;
}

void RequestPagedKvConfig::validate() const {
  request.validate();
  if (block_format)
    (void)kv_block_payload_bytes(*block_format);
  if (encoded_key_only && !block_format)
    throw std::invalid_argument("encoded key-only KV needs a block format");
  if (layer_count <= 0 || tokens_per_page <= 0 || kv_head_count <= 0 ||
      key_head_dim <= 0 || value_head_dim <= 0)
    throw std::runtime_error(
        "RequestPagedKvConfig dimensions must be positive");
  (void)checked_dim_product(kv_head_count, key_head_dim);
  (void)checked_dim_product(kv_head_count, value_head_dim);
  if (!layer_geometry.empty()) {
    if (layer_geometry.size() != static_cast<std::size_t>(layer_count))
      throw std::runtime_error(
          "RequestPagedKvConfig per-layer geometry count mismatch");
    const auto physical_key = checked_dim_product(kv_head_count, key_head_dim);
    const auto physical_value =
        checked_dim_product(kv_head_count, value_head_dim);
    for (std::size_t index = 0; index < layer_geometry.size(); ++index) {
      const auto &geometry = layer_geometry[index];
      geometry.validate();
      if (geometry.key_row_width() > physical_key ||
          geometry.value_row_width() > physical_value)
        throw std::runtime_error("RequestPagedKvConfig per-layer row extent "
                                 "exceeds physical storage");
      const auto source = geometry.storage_layer < 0 ? static_cast<int>(index)
                                                     : geometry.storage_layer;
      if (source < 0 || source > static_cast<int>(index) ||
          source >= layer_count)
        throw std::runtime_error(
            "RequestPagedKvConfig storage layer is invalid");
      const auto &source_geometry =
          layer_geometry[static_cast<std::size_t>(source)];
      const auto source_owner = source_geometry.storage_layer < 0
                                    ? source
                                    : source_geometry.storage_layer;
      if (source_owner != source ||
          geometry.kv_head_count != source_geometry.kv_head_count ||
          geometry.key_head_dim != source_geometry.key_head_dim ||
          geometry.value_head_dim != source_geometry.value_head_dim)
        throw std::runtime_error(
            "RequestPagedKvConfig shared KV geometry is invalid");
    }
  }
  if (!((residency == KvPageResidencyTier::Cpu &&
         backing == KvPageBackingKind::CpuRam) ||
        (residency == KvPageResidencyTier::Gpu &&
         backing == KvPageBackingKind::GpuMemory)))
    throw std::runtime_error("paged KV residency and backing disagree");
  if (!physical_layer_residency.empty()) {
    if (physical_layer_residency.size() !=
        static_cast<std::size_t>(physical_layer_count()))
      throw std::runtime_error("paged KV physical placement count mismatch");
    for (const auto tier : physical_layer_residency)
      if (tier != KvPageResidencyTier::Cpu && tier != KvPageResidencyTier::Gpu)
        throw std::runtime_error("paged KV physical placement is invalid");
  }
  if (fixed_cpu_layer_begin < 0 ||
      fixed_cpu_layer_end < fixed_cpu_layer_begin ||
      fixed_cpu_layer_end > physical_layer_count())
    throw std::invalid_argument("fixed CPU KV layer range exceeds model geometry");
  for (int layer = fixed_cpu_layer_begin; layer < fixed_cpu_layer_end; ++layer)
    if ((physical_layer_residency.empty()
             ? residency
             : physical_layer_residency[static_cast<std::size_t>(layer)]) !=
        KvPageResidencyTier::Cpu)
      throw std::invalid_argument("fixed CPU KV layer has non-CPU residency");
}

const RequestPagedKvLayerConfig &RequestPagedKvConfig::layer(int index) const {
  if (index < 0 || index >= layer_count || layer_geometry.empty())
    throw std::out_of_range("paged KV layer geometry index");
  return layer_geometry.at(static_cast<std::size_t>(index));
}

int RequestPagedKvConfig::storage_layer(int index) const {
  const auto &geometry = layer(index);
  return geometry.storage_layer < 0 ? index : geometry.storage_layer;
}

KvPageResidencyTier RequestPagedKvConfig::residency_for_layer(int index) const {
  const auto owner = storage_layer(index);
  return physical_layer_residency.empty()
             ? residency
             : physical_layer_residency.at(static_cast<std::size_t>(owner));
}

KvPageBackingKind RequestPagedKvConfig::backing_for_layer(int index) const {
  return residency_for_layer(index) == KvPageResidencyTier::Cpu
             ? KvPageBackingKind::CpuRam
             : KvPageBackingKind::GpuMemory;
}

bool RequestPagedKvConfig::all_physical_layers_gpu() const noexcept {
  return residency == KvPageResidencyTier::Gpu &&
         backing == KvPageBackingKind::GpuMemory &&
         std::all_of(physical_layer_residency.begin(),
                     physical_layer_residency.end(), [](auto tier) {
                       return tier == KvPageResidencyTier::Gpu;
                     });
}

int RequestPagedKvConfig::physical_layer_count() const {
  if (layer_geometry.empty())
    return layer_count;
  int result = 0;
  for (int layer_index = 0; layer_index < layer_count; ++layer_index)
    result = std::max(result, storage_layer(layer_index) + 1);
  return result;
}

struct RequestPagedKvStepTransaction::Core {
  // Different workers can publish different layers of adjacent steps.
  // The progress owner serializes their exact step identities and visibility.
  mutable std::recursive_mutex progress_mutex;
  std::shared_ptr<RequestPagedKvReservationAuthority> reservation;
  std::shared_ptr<CpuLayeredKvPageManager> cpu_manager;
  const RequestPagedKvConfig &config;
  RequestId execution_request;

  struct Step {
    std::uint64_t transaction = 0;
    int begin = 0;
    int end = 0;
    bool read_only_canvas = false;
    // Whole-token compiled decode publishes the same interval with one bit.
    bool aggregate_published = false;
    std::vector<bool> published_layers;
    std::vector<std::shared_ptr<RequestPagedKvLayerAuthorization::Core>> authorizations;

    bool layer_readable(std::size_t layer) const noexcept {
      return aggregate_published || published_layers[layer];
    }
  };
  // One ring stores both active steps and the prepared tail. The physical
  // slot of the prepared tail is stable when the oldest active step commits.
  std::vector<Step> steps;
  std::size_t first_step = 0;
  std::size_t active_steps = 0;

  explicit Core(std::shared_ptr<RequestPagedKvReservationAuthority> owner)
      : reservation(std::move(owner)), config(reservation->config()),
        execution_request(config.request), steps(2) {}
  bool placement_borrowed = false;
  int committed = 0;
  std::uint64_t placement_generation = 0;
  std::uint64_t next_transaction = 1;
  std::uint64_t prepared_transaction = 0;
  bool owns_request = false;
  bool discarded = false;

  Step &step_at(std::size_t index) noexcept {
    return steps[(first_step + index) % steps.size()];
  }
  const Step &step_at(std::size_t index) const noexcept {
    return const_cast<Core *>(this)->step_at(index);
  }
  bool has_working_step() const noexcept { return active_steps != 0; }
  bool can_prepare_tail() const noexcept {
    return active_steps < steps.size() && !prepared_transaction;
  }
  bool has_canvas() const noexcept {
    return has_working_step() && step_at(0).read_only_canvas;
  }
  int tail_end() const noexcept {
    return has_working_step() ? step_at(active_steps - 1).end : committed;
  }
  std::optional<std::size_t> find_step(std::uint64_t transaction) const noexcept {
    if (transaction)
      for (std::size_t index = 0; index < active_steps; ++index)
        if (step_at(index).transaction == transaction)
          return index;
    return std::nullopt;
  }
  bool owns_active(std::uint64_t transaction) const noexcept {
    return find_step(transaction).has_value();
  }
  Step &step(std::uint64_t transaction) noexcept {
    const auto index = find_step(transaction);
    if (!index)
      process_fatal_invariant("paged KV transaction has no active slot");
    return step_at(*index);
  }
  const Step &step(std::uint64_t transaction) const noexcept {
    return const_cast<Core *>(this)->step(transaction);
  }
  bool predecessor_readable(std::uint64_t transaction, int layer) const noexcept {
    const auto index = find_step(transaction);
    if (!index)
      return false;
    return !*index || step_at(*index - 1).layer_readable(static_cast<std::size_t>(layer));
  }
  int candidate_begin(std::uint64_t transaction) const noexcept {
    return step(transaction).begin;
  }
  int candidate_end(std::uint64_t transaction) const noexcept {
    return step(transaction).end;
  }
  std::vector<bool> &published(std::uint64_t transaction) noexcept {
    return step(transaction).published_layers;
  }
  const std::vector<bool> &published(std::uint64_t transaction) const noexcept {
    return step(transaction).published_layers;
  }
  bool &aggregate(std::uint64_t transaction) noexcept {
    return step(transaction).aggregate_published;
  }
  const auto &authorizations(std::uint64_t transaction) const noexcept {
    return step(transaction).authorizations;
  }

  void retire_head() noexcept {
    auto &head = step_at(0);
    head.transaction = 0;
    head.read_only_canvas = false;
    --active_steps;
    // Keep sole-step decode storage available for the next reuse.
    if (active_steps || prepared_transaction)
      first_step = (first_step + 1) % steps.size();
  }
  void withdraw_tail() noexcept {
    auto &tail = step_at(active_steps - 1);
    tail.transaction = 0;
    tail.authorizations.clear();
    --active_steps;
  }

  ~Core() {
    if (owns_request)
      reservation->release(config.request);
  }

  void discard() {
    std::lock_guard lock(progress_mutex);
    if (placement_borrowed)
      throw std::logic_error("paged KV placement is borrowed");
    if (discarded)
      return;
    if (owns_request) {
      reservation->note_committed_tokens(0);
      reservation->release(config.request);
      owns_request = false;
    }
    active_steps = 0;
    prepared_transaction = 0;
    steps.clear();
    committed = 0;
    discarded = true;
  }

  void end_read_only_canvas() noexcept {
    if (!has_canvas() || active_steps != 1 || prepared_transaction)
      process_fatal_invariant("paged KV read-only canvas settlement authority");
    // Keep grants visible to the placement lease check until external
    // holders retire them, as with a completed append transaction.
    retire_head();
  }

  void abandon(std::uint64_t transaction) {
    const auto index = find_step(transaction);
    if (!index)
      return;
    if (*index && *index + 1 == active_steps && !prepared_transaction)
      withdraw_tail();
    else if (has_canvas())
      end_read_only_canvas();
    else
      discard();
  }
};

struct RequestPagedKvLayerAuthorization::Core {
  std::weak_ptr<const void> host_backing;
  std::weak_ptr<const void> immutable_host_backing;
  std::weak_ptr<RequestPagedKvStepTransaction::Core> owner;
  std::uint64_t transaction = 0;
  int layer = -1;
  bool read_only_canvas = false;
  std::vector<HostKvTokenRangeView> host_ranges;
  CpuKvCandidateScratch cpu_candidate_scratch;
};

// Both checked publication and prepared execution use this transaction-owned
// writer. Its views refer to the same generation borrowed by attention.
static void write_cpu_candidate(RequestPagedKvStepTransaction::Core &owner,
                                std::uint64_t transaction, int layer,
                                std::span<const HostKvTokenRangeView> ranges,
                                std::span<const float> keys,
                                std::span<const float> values) {
  const auto candidate_begin = owner.candidate_begin(transaction);
  const auto candidate_end = owner.candidate_end(transaction);
  const auto &geometry = owner.config.layer(layer);
  const auto key_row = static_cast<std::size_t>(geometry.key_row_width());
  const auto value_row = static_cast<std::size_t>(geometry.value_row_width());
  int written = 0;
  for (const auto &host : ranges) {
    const auto begin = std::max(host.logical_token_begin, candidate_begin);
    const auto end = std::min(host.logical_token_begin + host.token_count,
                              candidate_end);
    if (begin >= end)
      continue;
    if (!host.keys || !host.values ||
        host.key_row_stride < geometry.key_row_width() ||
        host.value_row_stride < geometry.value_row_width())
      process_fatal_invariant("paged KV host plane geometry");
    for (int token = begin; token < end; ++token) {
      const auto offset =
          static_cast<std::size_t>(token - host.logical_token_begin);
      auto *key = const_cast<float *>(host.keys) + offset * host.key_row_stride;
      auto *value = const_cast<float *>(host.values) + offset * host.value_row_stride;
      const auto source = static_cast<std::size_t>(token - candidate_begin);
      std::copy_n(keys.data() + source * key_row, key_row, key);
      std::fill(key + key_row, key + host.key_row_stride, 0.0F);
      std::copy_n(values.data() + source * value_row, value_row, value);
      std::fill(value + value_row, value + host.value_row_stride, 0.0F);
    }
    written += end - begin;
  }
  if (written != candidate_end - candidate_begin)
    process_fatal_invariant("CPU KV candidate range coverage");
  owner.published(transaction)[static_cast<std::size_t>(layer)] = true;
}

static void write_typed_cpu_candidate(
    RequestPagedKvStepTransaction::Core &owner, std::uint64_t transaction,
    int layer, std::span<const HostKvTokenRangeView> ranges,
    std::span<const float> keys, std::span<const float> values,
    CpuKvCandidateScratch &scratch) {
  const auto candidate_begin = owner.candidate_begin(transaction);
  const auto candidate_end = owner.candidate_end(transaction);
  const auto &geometry = owner.config.layer(layer);
  if (ranges.empty())
    throw std::runtime_error("encoded CPU KV candidate has no host range");
  const auto &first = ranges.front();
  const bool compact = !first.value_layout.block_format;
  if (!first.key_layout.block_format ||
      (!compact && first.key_layout.block_format != first.value_layout.block_format) ||
      first.key_layout.head_count != geometry.kv_head_count ||
      (!compact && first.value_layout.head_count != geometry.kv_head_count) ||
      first.key_layout.head_dim != geometry.key_head_dim ||
      (!compact && first.value_layout.head_dim != geometry.value_head_dim) ||
      (compact && (first.value_layout.element_type != KvElementType::F32 ||
                   first.value_layout.quantization != KvQuantizationKind::None ||
                   first.value_layout.entry_dim != geometry.value_row_width())) ||
      first.key_layout.rotary_dim != 0 || first.value_layout.rotary_dim != 0)
    throw std::runtime_error("encoded CPU KV publication geometry mismatch");
  const size_t key_dimension = static_cast<size_t>(geometry.key_row_width());
  const size_t value_dimension = static_cast<size_t>(geometry.value_row_width());
  const size_t token_count =
      static_cast<size_t>(candidate_end - candidate_begin);
  if (keys.size() != token_count * key_dimension ||
      values.size() != token_count * value_dimension)
    throw std::runtime_error("encoded CPU KV candidate source extent is invalid");
  auto entries = scratch.entry_slots(token_count * 2);
  size_t entry_index = 0;
  for (const auto &host : ranges) {
    const int begin = std::max(candidate_begin, host.logical_token_begin);
    const int end = std::min(candidate_end, host.logical_token_begin + host.token_count);
    if (begin >= end)
      continue;
    if (!same_layout(host.key_layout, first.key_layout) ||
        !same_layout(host.value_layout, first.value_layout) ||
        !host.key_bytes || !host.value_bytes ||
        host.key_entry_stride_bytes != first.key_layout.entry_stride_bytes ||
        host.value_entry_stride_bytes != first.value_layout.entry_stride_bytes)
      throw std::runtime_error("encoded CPU KV candidate range layout changed");
    for (int token = begin; token < end; ++token) {
      const auto offset = static_cast<size_t>(token - host.logical_token_begin);
      const auto source_offset = static_cast<size_t>(token - candidate_begin);
      entries[entry_index++] = {
          {const_cast<std::byte *>(host.key_bytes) + offset * host.key_entry_stride_bytes,
           host.key_entry_stride_bytes},
          keys.subspan(source_offset * key_dimension, key_dimension),
          *first.key_layout.block_format, geometry.kv_head_count,
          geometry.key_head_dim};
      entries[entry_index++] = {
          {const_cast<std::byte *>(host.value_bytes) + offset * host.value_entry_stride_bytes,
           host.value_entry_stride_bytes},
          values.subspan(source_offset * value_dimension, value_dimension),
          first.value_layout.block_format, geometry.kv_head_count,
          geometry.value_head_dim};
    }
  }
  if (entry_index != entries.size())
    throw std::runtime_error("encoded CPU KV candidate range coverage differs");
  write_cpu_kv_candidate_entries(entries, scratch);
  owner.published(transaction)[static_cast<size_t>(layer)] = true;
}

RequestPagedKvState::PlacementBoundary::PlacementBoundary(
    std::shared_ptr<RequestPagedKvStepTransaction::Core> core) noexcept
    : core_(std::move(core)) {}
RequestPagedKvState::PlacementBoundary::PlacementBoundary(
    PlacementBoundary &&) noexcept = default;
RequestPagedKvState::PlacementBoundary &
RequestPagedKvState::PlacementBoundary::operator=(
    PlacementBoundary &&other) noexcept {
  if (this != &other) {
    release();
    core_ = std::move(other.core_);
  }
  return *this;
}
RequestPagedKvState::PlacementBoundary::~PlacementBoundary() { release(); }
void RequestPagedKvState::PlacementBoundary::release() noexcept {
  if (core_) {
    const auto owner = core_;
    std::lock_guard lock(owner->progress_mutex);
    if (!owner->placement_borrowed)
      process_fatal_invariant("paged KV placement boundary ownership");
    owner->placement_borrowed = false;
    core_.reset();
  }
}
RequestPagedKvState::PlacementBoundary::operator bool() const noexcept {
  return static_cast<bool>(core_);
}
bool RequestPagedKvState::PlacementBoundary::binds(
    const RequestPagedKvReservationAuthority &reservation) const noexcept {
  if (!core_)
    return false;
  std::lock_guard lock(core_->progress_mutex);
  return core_->placement_borrowed && core_->reservation.get() == &reservation;
}
bool RequestPagedKvState::PlacementBoundary::binds_backend(
    const RequestPagedKvReservationAuthority &reservation) const noexcept {
  if (!core_)
    return false;
  std::lock_guard lock(core_->progress_mutex);
  return core_->placement_borrowed &&
         core_->reservation->binds_backend(reservation);
}
int RequestPagedKvState::PlacementBoundary::committed_tokens() const {
  if (!core_)
    throw std::logic_error("paged KV placement boundary is empty");
  std::lock_guard lock(core_->progress_mutex);
  return core_->committed;
}
void RequestPagedKvState::PlacementBoundary::publish_reused_prefix(
    int prefix_tokens) const {
  if (!core_)
    throw std::logic_error("invalid retained KV prefix publication");
  std::lock_guard lock(core_->progress_mutex);
  if (!core_ || !core_->placement_borrowed || prefix_tokens <= 0 ||
      prefix_tokens > core_->committed ||
      prefix_tokens < core_->reservation->immutable_host_prefix_tokens())
    throw std::logic_error("invalid retained KV prefix publication");
  core_->committed = prefix_tokens;
  core_->reservation->note_committed_tokens(prefix_tokens);
}
void RequestPagedKvState::PlacementBoundary::publish_execution_request(
    RequestId request) const noexcept {
  if (!core_ || !request.value)
    process_fatal_invariant("paged KV execution publication has no identity");
  // O(1) metadata publication; no allocation or wait for a physical reader.
  std::lock_guard lock(core_->progress_mutex);
  if (!core_->placement_borrowed)
    process_fatal_invariant("paged KV execution publication lost its boundary");
  core_->execution_request = request;
}

void RequestPagedKvState::PlacementBoundary::publish_physical_residency(
    const RequestPagedKvReservationAuthority &backend, int layer,
    KvPageResidencyTier tier) const noexcept {
  if (!core_)
    process_fatal_invariant("paged KV residency publication owner");
  std::lock_guard lock(core_->progress_mutex);
  if (!binds_backend(backend) || layer < 0 ||
      layer >= core_->config.physical_layer_count() ||
      core_->config.storage_layer(layer) != layer ||
      core_->config.physical_layer_residency.empty())
    process_fatal_invariant("paged KV residency publication boundary");
  core_->reservation->note_physical_residency(layer, tier);
  if (core_->placement_generation == std::numeric_limits<std::uint64_t>::max())
    process_fatal_invariant("paged KV placement generation overflow");
  ++core_->placement_generation;
}
RequestPagedKvState::PlacementBoundary
RequestPagedKvState::try_borrow_placement() {
  if (!core_)
    return {};
  std::lock_guard lock(core_->progress_mutex);
  if (!core_ || core_->discarded || core_->placement_borrowed ||
      core_->has_working_step() || core_->prepared_transaction ||
      core_.use_count() != 1 ||
      std::ranges::any_of(core_->steps, [](const auto &step) {
        return std::ranges::any_of(step.authorizations, [](const auto &grant) {
          return grant && grant.use_count() != 1;
        });
      }))
    return {};
  core_->placement_borrowed = true;
  return PlacementBoundary(core_);
}

std::string RequestPagedKvState::placement_diagnostics() const {
  if (!core_)
    return "no transaction owner";
  std::lock_guard lock(core_->progress_mutex);
  std::string result = "core_refs=" + std::to_string(core_.use_count()) +
      " borrowed=" + std::to_string(core_->placement_borrowed) +
      " discarded=" + std::to_string(core_->discarded) +
      " active_steps=" + std::to_string(core_->active_steps) +
      " prepared=" + std::to_string(core_->prepared_transaction);
  for (std::size_t index = 0; index < core_->steps.size(); ++index) {
    const auto &step = core_->step_at(index);
    result += " step" + std::to_string(index) + "=" + std::to_string(step.transaction);
    for (std::size_t layer = 0; layer < step.authorizations.size(); ++layer)
      if (const auto &grant = step.authorizations[layer])
        result += " grant" + std::to_string(layer) + "_refs=" +
                  std::to_string(grant.use_count());
  }
  return result;
}

RequestPagedKvState::RequestPagedKvState(
    std::shared_ptr<CpuLayeredKvPageManager> manager,
    RequestPagedKvConfig config)
    : RequestPagedKvState(
          std::make_shared<CpuRequestPagedKvReservation>(manager, config),
          manager, config) {}

RequestPagedKvState::RequestPagedKvState(
    std::shared_ptr<RequestPagedKvReservationAuthority> reservation,
    RequestPagedKvConfig config)
    : RequestPagedKvState(std::move(reservation), {}, std::move(config)) {}

RequestPagedKvState::RequestPagedKvState(
    std::shared_ptr<CpuLayeredKvPageManager> cpu_manager,
    std::shared_ptr<RequestPagedKvReservationAuthority> gpu_reservation,
    RequestPagedKvConfig config)
    : RequestPagedKvState(
          [&] {
            config.resolve_layer_geometry();
            config.validate();
            if (config.residency != KvPageResidencyTier::Gpu ||
                config.physical_layer_residency.empty())
              throw std::invalid_argument("mixed paged KV geometry");
            auto cpu = std::make_shared<CpuRequestPagedKvReservation>(
                cpu_manager, config);
            std::vector<std::size_t> physical_owners(
                static_cast<std::size_t>(config.physical_layer_count()));
            for (int layer = 0; layer < config.physical_layer_count(); ++layer)
              physical_owners[static_cast<std::size_t>(layer)] =
                  config.residency_for_layer(layer) == KvPageResidencyTier::Cpu
                      ? 1
                      : 0;
            return std::make_shared<CompositeRequestPagedKvReservation>(
                std::vector<std::shared_ptr<RequestPagedKvReservationAuthority>>{
                    gpu_reservation, cpu},
                std::move(physical_owners), config);
          }(),
          cpu_manager, config) {}

RequestPagedKvState::RequestPagedKvState(
    std::vector<std::shared_ptr<RequestPagedKvReservationAuthority>>
        reservations,
    std::vector<std::size_t> owner_by_physical_layer,
    RequestPagedKvConfig config)
    : RequestPagedKvState(std::move(reservations), {},
                          std::move(owner_by_physical_layer),
                          std::move(config)) {}

RequestPagedKvState::RequestPagedKvState(
    std::vector<std::shared_ptr<RequestPagedKvReservationAuthority>>
        gpu_reservations,
    std::shared_ptr<CpuLayeredKvPageManager> cpu_manager,
    std::vector<std::size_t> owner_by_physical_layer,
    RequestPagedKvConfig config)
    : RequestPagedKvState(
          [&] {
            if (cpu_manager)
              gpu_reservations.push_back(
                  std::make_shared<CpuRequestPagedKvReservation>(cpu_manager,
                                                                 config));
            return std::make_shared<CompositeRequestPagedKvReservation>(
                std::move(gpu_reservations), std::move(owner_by_physical_layer),
                config);
          }(),
          cpu_manager, config) {}

RequestPagedKvState::RequestPagedKvState(
    std::shared_ptr<RequestPagedKvReservationAuthority> reservation,
    std::shared_ptr<CpuLayeredKvPageManager> cpu_manager,
    RequestPagedKvConfig config) {
  config.resolve_layer_geometry();
  config.validate();
  if (!reservation)
    throw std::runtime_error("paged KV reservation must not be null");
  if (reservation->config() != config)
    throw std::runtime_error("paged KV reservation configuration mismatch");
  for (int layer = 0; layer < config.layer_count; ++layer)
    if (reservation->has_host_storage(layer) !=
        (config.residency_for_layer(layer) == KvPageResidencyTier::Cpu))
      throw std::runtime_error("paged KV reservation residency mismatch");
  auto core = std::make_shared<RequestPagedKvStepTransaction::Core>(
      std::move(reservation));
  core->cpu_manager = std::move(cpu_manager);
  auto status = core->reservation->reserve_initial(config.request, 0);
  if (!status.ok)
    throw std::runtime_error(
        "failed to establish request-owned paged KV state: " + status.message);
  core->owns_request = true;
  core_ = std::move(core);
}

const RequestPagedKvConfig &RequestPagedKvState::config() const {
  if (!core_)
    throw std::runtime_error("paged KV state is moved from");
  return core_->config;
}
RequestId RequestPagedKvState::execution_request() const {
  config();
  std::lock_guard lock(core_->progress_mutex);
  return core_->execution_request;
}
// All prior grants must have retired. Transaction generations remain monotonic
// across the transfer, so an old physical publication cannot authorize a child.
void RequestPagedKvState::rebind_execution(RequestId request) {
  request.validate();
  auto boundary = try_borrow_placement();
  if (!boundary)
    throw std::logic_error(
        "continuation KV has unsettled readers or candidates");
  boundary.publish_execution_request(request);
}
bool RequestPagedKvState::binds_reservation(
    const RequestPagedKvReservationAuthority &reservation) const noexcept {
  return core_ && core_->reservation->binds_backend(reservation);
}
std::shared_ptr<const RequestPagedKvReservationAuthority>
RequestPagedKvState::reservation_authority() const noexcept {
  return core_ ? core_->reservation : nullptr;
}
std::shared_ptr<RequestPagedKvReservationAuthority>
RequestPagedKvState::physical_reservation(int layer) const {
  config();
  if (layer < 0 || layer >= core_->config.layer_count)
    throw std::out_of_range("paged KV physical reservation layer");
  if (auto owner = core_->reservation->physical_backend(layer))
    return owner;
  return core_->reservation;
}
std::shared_ptr<CpuKvPageManager>
RequestPagedKvState::underlying_page_manager() const {
  config();
  if (!core_->cpu_manager)
    throw std::logic_error("GPU paged KV has no CPU page manager");
  return core_->cpu_manager->underlying_manager();
}
int RequestPagedKvState::committed_tokens() const {
  config();
  std::lock_guard lock(core_->progress_mutex);
  return core_->committed;
}

std::uint64_t RequestPagedKvState::placement_generation() const noexcept {
  if (!core_)
    return 0;
  std::lock_guard lock(core_->progress_mutex);
  return core_->placement_generation;
}
int RequestPagedKvState::reserved_token_capacity() const {
  const auto request = config().request;
  return core_->reservation->request_token_capacity(request);
}
int RequestPagedKvState::reserved_page_count() const {
  return config(),
         core_->reservation->request_page_count(core_->config.request);
}
KvPageReservationStatus
RequestPagedKvState::reserve_token_capacity(int token_capacity) {
  config();
  // This request's progress monitor excludes new writers during growth.
  // Reservation visits the physical providers for this request. A stopped
  // replacement can allocate memory, copy the prefix and wait for its fence.
  std::lock_guard lock(core_->progress_mutex);
  if (core_->placement_borrowed)
    throw std::logic_error("paged KV placement is borrowed");
  if (core_->discarded)
    throw std::runtime_error("paged KV request was discarded");
  if (core_->has_working_step() ||
      core_->prepared_transaction != 0)
    throw std::runtime_error(
        "paged KV capacity cannot change during a request step");
  return core_->reservation->ensure_capacity(core_->config.request,
                                             token_capacity, core_->committed);
}
std::unique_ptr<RequestPagedKvActiveGrowthPreparation>
RequestPagedKvState::try_prepare_gpu_token_horizon(int token_capacity) {
  config();
  // The coordinator never waits for a request's progress/transaction owner.
  // Under this try-only monitor, physical preparation delegates to each
  // reservation owner. A conservative fixed-owner bound is
  // O(sum_i(L_i+H_i+P_i*(P_i+F_i+S_i))) for layers L, held pages H,
  // added pairs P, free extents F and state records S, including selection,
  // metadata allocation and range publication. It nests registry locks but
  // no GPU work/completion wait; this operation count is no latency bound.
  // The composite abandons all claims on any refusal.
  std::unique_lock lock(core_->progress_mutex, std::try_to_lock);
  if (!lock.owns_lock() || core_->discarded || core_->placement_borrowed ||
      core_->has_working_step() ||
      core_->prepared_transaction != 0)
    return {};
  const auto pages =
      ceil_div_tokens_to_pages(token_capacity, core_->config.tokens_per_page);
  return core_->reservation->prepare_active_gpu_growth(
      core_->config.request, pages);
}

std::optional<KvPageReservationStatus>
RequestPagedKvState::try_reserve_active_successor_token_capacity(
    int token_capacity) {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (core_->placement_borrowed || core_->discarded ||
      !core_->has_working_step() || core_->has_canvas() || !core_->can_prepare_tail() ||
      !core_->reservation->permits_active_gpu_growth())
    return std::nullopt;
  const auto pages =
      ceil_div_tokens_to_pages(token_capacity, core_->config.tokens_per_page);
  KvPageReservationStatus refusal;
  auto prepared = core_->reservation->prepare_active_gpu_growth(
      core_->config.request, pages, &refusal);
  if (!prepared) {
    const bool permanent = pages > core_->reservation->total_pages();
    refusal.request_page_count = core_->reservation->request_page_count(core_->config.request);
    refusal.failure_reason = permanent ? KvPageReservationFailureReason::PermanentCapacityExceeded
                                      : KvPageReservationFailureReason::TransientCapacityExceeded;
    if (refusal.message.empty())
      refusal.message = "Future fixed GPU KV horizon cannot claim all physical owners";
    return refusal;
  }
  prepared->commit();
  // Active authorizations own copies of their page views. Append only future
  // logical/physical pages; already submitted descriptors and page objects
  // stay with the predecessor until its exact completion.
  return core_->reservation->ensure_capacity(core_->config.request,
                                             token_capacity, core_->committed);
}
void RequestPagedKvState::reserve_live_steps(std::size_t depth) {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (depth <= core_->steps.size())
    return;
  if (core_->discarded || core_->placement_borrowed || core_->has_working_step() ||
      core_->prepared_transaction || core_->committed)
    throw std::logic_error("paged KV append ring must be sized before execution");
  core_->steps.resize(depth);
}

bool RequestPagedKvState::has_active_transaction() const {
  if (!core_)
    return false;
  std::lock_guard lock(core_->progress_mutex);
  return core_->has_working_step();
}
bool RequestPagedKvState::has_prepared_step() const {
  if (!core_)
    return false;
  std::lock_guard lock(core_->progress_mutex);
  return core_ && core_->prepared_transaction != 0;
}
int RequestPagedKvState::layer_readable_tokens(int layer) const {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (layer < 0 || layer >= core_->config.layer_count)
    throw std::out_of_range("paged KV readable layer");
  const auto index = static_cast<std::size_t>(layer);
  for (std::size_t step = core_->active_steps; step != 0; --step)
    if (core_->step_at(step - 1).layer_readable(index))
      return core_->step_at(step - 1).end;
  return core_->committed;
}
int RequestPagedKvState::successor_begin_tokens() const {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (core_->active_steps == core_->steps.size())
    throw std::runtime_error("paged KV has no available successor slot");
  return core_->tail_end();
}
bool RequestPagedKvState::discarded() const noexcept {
  if (!core_)
    return true;
  std::lock_guard lock(core_->progress_mutex);
  return !core_ || core_->discarded;
}
void RequestPagedKvState::discard() {
  config();
  core_->discard();
}
void RequestPagedKvState::prepare_step(int token_count) {
  prepare_step_impl(token_count, false, false);
}

void RequestPagedKvState::prepare_successor_step(int token_count) {
  prepare_step_impl(token_count, false, true);
}

void RequestPagedKvState::abandon_prepared_successor_step() noexcept {
  if (!core_)
    process_fatal_invariant("paged KV prepared successor rollback owner");
  std::lock_guard lock(core_->progress_mutex);
  if (!core_->prepared_transaction)
    process_fatal_invariant("paged KV prepared successor rollback authority");
  core_->step_at(core_->active_steps).authorizations.clear();
  core_->prepared_transaction = 0;
  ++core_->next_transaction;
}

void RequestPagedKvState::prepare_reusable_decode_step(int token_count) {
  config();
  prepare_step_impl(token_count, true, false);
}

void RequestPagedKvState::prepare_step_impl(int token_count,
                                            bool reuse_authorization_storage,
                                            bool successor,
                                            bool read_only_canvas) {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (core_->placement_borrowed)
    throw std::logic_error("paged KV placement is borrowed");
  if (core_->discarded)
    throw std::runtime_error("paged KV request was discarded");
  if (token_count <= 0)
    throw std::runtime_error("paged KV step must contain tokens");
  if ((!successor && core_->has_working_step()) ||
      core_->active_steps == core_->steps.size() || core_->has_canvas())
    throw std::runtime_error(
        "paged KV request cannot prepare this transaction");
  // A predecessor may commit after the service has selected the next chunk as
  // its successor but before this lock is acquired.
  successor = successor && core_->has_working_step();
  if (core_->prepared_transaction != 0)
    ::vulformer::process_fatal_invariant("new KV step has an outstanding prepared transaction");
  const int begin = core_->tail_end();
  const int end = checked_token_add(begin, token_count);
  auto &slot = core_->step_at(core_->active_steps);
  if (core_->next_transaction == 0)
    throw std::runtime_error("paged KV transaction identity overflow");
  std::vector<std::shared_ptr<RequestPagedKvLayerAuthorization::Core>>
      authorizations;
  const auto layer_count = static_cast<std::size_t>(core_->config.layer_count);
  const bool can_reuse =
      !successor && reuse_authorization_storage &&
      slot.authorizations.size() == layer_count &&
      std::all_of(slot.authorizations.begin(),
                  slot.authorizations.end(),
                  [](const auto &authorization) {
                    return authorization && authorization.use_count() == 1;
                  });
  if (can_reuse)
    authorizations = std::move(slot.authorizations);
  else {
    authorizations.reserve(layer_count);
    for (std::size_t layer = 0; layer < layer_count; ++layer)
      authorizations.push_back(
          std::make_shared<RequestPagedKvLayerAuthorization::Core>());
  }
  for (std::size_t layer = 0; layer < layer_count; ++layer) {
    auto &authorization = *authorizations[layer];
    authorization.owner = core_;
    authorization.transaction = core_->next_transaction;
    authorization.layer = static_cast<int>(layer);
    authorization.read_only_canvas = read_only_canvas;
    authorization.host_ranges.clear();
    authorization.host_backing.reset();
    authorization.immutable_host_backing.reset();
  }
  // Never grow a physical page table while a predecessor command may retain
  // its page views. The ahead horizon must already cover the successor.
  if (successor &&
      core_->reservation->request_token_capacity(core_->config.request) < end)
    throw std::runtime_error("paged KV successor horizon was not reserved");
  if (!successor && !read_only_canvas) {
    auto status =
        core_->reservation->ensure_capacity(core_->config.request, end, core_->committed);
    if (!status.ok)
      throw std::runtime_error("paged KV capacity reservation failed: " +
                               status.message);
  }
  const int visible_end = read_only_canvas ? core_->committed : end;
  if (core_->reservation->request_token_capacity(core_->config.request) < visible_end)
    process_fatal_invariant("KV owner capacity is below the prepared token interval");
  for (int layer = 0; layer < core_->config.layer_count; ++layer) {
    auto &authorization = *authorizations[static_cast<size_t>(layer)];
    if (core_->config.residency_for_layer(layer) != KvPageResidencyTier::Cpu)
      continue;
    const auto append_range = [&](int begin, int end,
                                  std::weak_ptr<const void> &backing) {
      const auto host = core_->reservation->host_token_range(layer, begin, end - begin);
      if (!host || !host->backing)
        process_fatal_invariant("CPU KV owner has no lease for the prepared token interval");
      backing = host->backing;
      HostKvTokenRangeView view{begin, end - begin, host->keys, host->values,
                                host->key_row_stride, host->value_row_stride};
      view.key_bytes = host->key_bytes;
      view.value_bytes = host->value_bytes;
      view.key_entry_stride_bytes = host->key_entry_stride_bytes;
      view.value_entry_stride_bytes = host->value_entry_stride_bytes;
      view.key_layout = host->key_layout;
      view.value_layout = host->value_layout;
      authorization.host_ranges.push_back(std::move(view));
    };
    const int prefix = std::min(visible_end, core_->reservation->immutable_host_prefix_tokens());
    if (prefix > 0)
      append_range(0, prefix, authorization.immutable_host_backing);
    if (visible_end > prefix)
      append_range(prefix, visible_end, authorization.host_backing);
    if (!read_only_canvas &&
        core_->config.storage_layer(layer) == layer &&
        !authorization.host_ranges.empty() &&
        (authorization.host_ranges.front().key_layout.block_format ||
         authorization.host_ranges.front().value_layout.block_format)) {
      const auto &first = authorization.host_ranges.front();
      authorization.cpu_candidate_scratch.prepare_token_entries(
          static_cast<size_t>(token_count), first.key_entry_stride_bytes,
          first.value_entry_stride_bytes);
    }
  }
  slot.begin = begin;
  slot.end = end;
  slot.authorizations = std::move(authorizations);
  core_->prepared_transaction = core_->next_transaction;
}

RequestPagedKvLayerAuthorization
RequestPagedKvState::authorize_prepared_layer(int layer) const {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (layer < 0 || layer >= core_->config.layer_count ||
      core_->prepared_transaction != core_->next_transaction)
    throw std::runtime_error(
        "paged KV prepared layer authorization is unavailable");
  const auto &slot = core_->step_at(core_->active_steps);
  auto authorization = slot.authorizations[static_cast<size_t>(layer)];
  if (!authorization ||
      authorization->transaction != core_->prepared_transaction)
    ::vulformer::process_fatal_invariant("prepared KV transaction lost its layer authorization");
  return RequestPagedKvLayerAuthorization(std::move(authorization));
}

RequestPagedKvStepTransaction RequestPagedKvState::begin_step(int token_count) {
  return begin_step_impl(token_count, false);
}

RequestPagedKvStepTransaction
RequestPagedKvState::begin_read_only_canvas_step(int token_count) {
  config();
  // Capture stable host ranges per layer while excluding placement and append
  // preparation. Validation visits logical references once per distinct
  // reservation table. No copy or worker wait occurs here.
  std::lock_guard lock(core_->progress_mutex);
  if (!core_->committed || core_->prepared_transaction)
    throw std::invalid_argument(
        "read-only canvas requires a settled, nonempty KV prefix");
  for (int layer = 0; layer < core_->config.layer_count; ++layer)
    if (core_->config.storage_layer(layer) != layer)
      throw std::invalid_argument(
          "read-only canvas requires independently projected KV layers");
  prepare_step_impl(token_count, false, false, true);
  return begin_step_impl(token_count, false, true);
}

RequestPagedKvStepTransaction
RequestPagedKvState::begin_successor_step(int token_count) {
  return begin_step_impl(token_count, true);
}

RequestPagedKvStepTransaction
RequestPagedKvState::begin_step_impl(int token_count, bool planned_successor,
                                     bool read_only_canvas) {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (core_->placement_borrowed)
    throw std::logic_error("paged KV placement is borrowed");
  if (core_->discarded)
    throw std::runtime_error("paged KV request was discarded");
  if (token_count <= 0)
    throw std::runtime_error("paged KV step must contain tokens");
  if ((!planned_successor && core_->has_working_step()) ||
      core_->active_steps == core_->steps.size())
    throw std::runtime_error(
        "paged KV request already has an active transaction");
  auto &slot = core_->step_at(core_->active_steps);
  const int end = checked_token_add(core_->tail_end(), token_count);
  if (core_->prepared_transaction != core_->next_transaction ||
      slot.end != end ||
      (!read_only_canvas &&
       core_->reservation->request_token_capacity(core_->config.request) < end))
    throw std::runtime_error("paged KV step capacity was not prepared");
  slot.published_layers.assign(static_cast<std::size_t>(core_->config.layer_count), false);
  slot.transaction = core_->next_transaction;
  slot.read_only_canvas = read_only_canvas;
  slot.aggregate_published = false;
  ++core_->active_steps;
  core_->prepared_transaction = 0;
  ++core_->next_transaction;
  return RequestPagedKvStepTransaction(core_, slot.transaction);
}

std::pair<RequestPagedKvStepTransaction,
          RequestPagedKvCompiledStepPublication>
RequestPagedKvState::begin_compiled_gpu_decode_step(int token_count) {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (!core_->config.all_physical_layers_gpu())
    throw std::logic_error("compiled decode step requires GPU-resident KV");
  if (core_->placement_borrowed)
    throw std::logic_error("paged KV placement is borrowed");
  if (core_->discarded)
    throw std::runtime_error("paged KV request was discarded");
  if (token_count <= 0)
    throw std::runtime_error("paged KV step must contain tokens");
  if (core_->has_working_step() ||
      core_->prepared_transaction != 0)
    throw std::runtime_error("paged KV request already owns a step");
  if (core_->next_transaction == 0)
    throw std::runtime_error("paged KV transaction identity overflow");
  const int begin = core_->committed;
  const int end = checked_token_add(begin, token_count);
  auto status = core_->reservation->ensure_capacity(core_->config.request, end, core_->committed);
  if (!status.ok)
    throw std::runtime_error("paged KV capacity reservation failed: " +
                             status.message);
  if (core_->reservation->request_token_capacity(core_->config.request) < end)
    process_fatal_invariant("compiled GPU KV owner capacity is below the token interval");
  auto &slot = core_->step_at(0);
  slot.begin = begin;
  slot.end = end;
  slot.transaction = core_->next_transaction;
  slot.published_layers.assign(static_cast<std::size_t>(core_->config.layer_count), false);
  slot.aggregate_published = false;
  slot.read_only_canvas = false;
  core_->active_steps = 1;
  ++core_->next_transaction;
  const auto transaction = slot.transaction;
  return {RequestPagedKvStepTransaction(core_, transaction),
          RequestPagedKvCompiledStepPublication(
              core_, core_->config.request, transaction, begin, end,
              core_->config.layer_count)};
}

std::size_t RequestPagedKvState::copy_committed_host_prefix(
    const RequestPagedKvState &source, int tokens) {
  if (!core_ || !source.core_ || core_ == source.core_ ||
      !core_->cpu_manager || core_->cpu_manager != source.core_->cpu_manager ||
      immutable_host_prefix_tokens() || source.immutable_host_prefix_tokens() ||
      !dynamic_cast<CpuRequestPagedKvReservation *>(core_->reservation.get()) ||
      !dynamic_cast<CpuRequestPagedKvReservation *>(source.core_->reservation.get()))
    throw std::logic_error("CPU KV prefix copy requires the same CPU storage owner");
  std::lock_guard lock(core_->progress_mutex);
  if (!core_->owns_request || core_->discarded || core_->committed ||
      core_->has_working_step() || core_->prepared_transaction ||
      core_->placement_borrowed)
    throw std::logic_error("CPU KV prefix destination is not a fresh reservation");
  const auto bytes = core_->cpu_manager->underlying_manager()->copy_committed_prefix(
      core_->config.request, source.core_->config.request, tokens);
  core_->committed = tokens;
  core_->reservation->note_committed_tokens(tokens);
  return bytes;
}

void RequestPagedKvState::share_committed_host_prefix(
    const RequestPagedKvState &source, int tokens,
    std::shared_ptr<const void> reader) {
  if (!core_ || !source.core_ || core_ == source.core_)
    throw std::logic_error("CPU KV prefix cannot share its own owner");
  auto *suffix = dynamic_cast<CpuRequestPagedKvReservation *>(core_->reservation.get());
  auto prefix = std::dynamic_pointer_cast<const CpuRequestPagedKvReservation>(
      source.core_->reservation);
  if (!suffix || !prefix)
    throw std::logic_error("CPU KV shared prefix requires CPU owners");
  std::lock_guard lock(core_->progress_mutex);
  if (!core_->owns_request || core_->discarded || core_->committed ||
      core_->has_working_step() || core_->prepared_transaction ||
      core_->placement_borrowed)
    throw std::logic_error("CPU KV shared-prefix destination is not fresh");
  suffix->bind_shared_prefix(std::move(prefix), tokens, std::move(reader));
  core_->committed = tokens;
  suffix->note_committed_tokens(tokens);
}

int RequestPagedKvState::immutable_host_prefix_tokens() const noexcept {
  return core_ ? core_->reservation->immutable_host_prefix_tokens() : 0;
}

void RequestPagedKvState::publish_copied_device_prefix(int tokens) {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (!core_->owns_request || core_->discarded || core_->committed ||
      core_->has_working_step() || core_->prepared_transaction ||
      core_->placement_borrowed || !core_->config.all_physical_layers_gpu() ||
      tokens <= 0 ||
      tokens > core_->reservation->request_token_capacity(core_->config.request))
    throw std::logic_error("device KV prefix publication requires a fresh allocated range");
  core_->committed = tokens;
  core_->reservation->note_committed_tokens(tokens);
}

RequestPagedKvCommittedHostView RequestPagedKvState::borrow_committed_host_layer(
    int layer, int first_token, int end_token) const {
  config();
  std::lock_guard lock(core_->progress_mutex);
  if (core_->discarded || !core_->owns_request || core_->placement_borrowed ||
      core_->has_working_step() || core_->prepared_transaction ||
      layer < 0 || layer >= core_->config.layer_count || first_token < 0 ||
      end_token <= first_token || end_token > core_->committed ||
      core_->config.residency_for_layer(layer) != KvPageResidencyTier::Cpu)
    process_fatal_invariant("committed CPU KV layer read authority");

  RequestPagedKvCommittedHostView result;
  const auto split = std::clamp(core_->reservation->immutable_host_prefix_tokens(),
                                first_token, end_token);
  const auto retain = [&](int begin, int end) {
    auto range = core_->reservation->host_token_range(layer, begin, end - begin);
    if (!range || !range->backing)
      process_fatal_invariant("committed CPU KV layer backing is unavailable");
    const auto index = result.size++;
    result.owners[index] = std::move(range->backing);
    result.storage[index] = {
        begin, end - begin, range->keys, range->values,
        range->key_row_stride, range->value_row_stride, range->key_bytes,
        range->value_bytes, range->key_entry_stride_bytes,
        range->value_entry_stride_bytes, range->key_layout, range->value_layout};
  };
  if (first_token < split)
    retain(first_token, split);
  if (split < end_token)
    retain(split, end_token);
  return result;
}

static float committed_value_at(const RequestPagedKvStepTransaction::Core &core,
                                bool key, int layer, int token, int head,
                                int vector) {
  const auto &geometry = core.config.layer(layer);
  if (layer < 0 || layer >= core.config.layer_count || token < 0 ||
      token >= core.committed || head < 0 || head >= geometry.kv_head_count)
    throw std::runtime_error("committed paged KV read is out of bounds");
  const int dimension = key ? geometry.key_head_dim : geometry.value_head_dim;
  if (vector < 0 || vector >= dimension)
    throw std::runtime_error(
        "committed paged KV vector index is out of bounds");
  if (core.config.residency_for_layer(layer) != KvPageResidencyTier::Cpu)
    throw std::logic_error("GPU paged KV has no host-readable page values");
  const auto range = core.reservation->host_token_range(layer, token, 1);
  if (!range)
    throw std::runtime_error("committed CPU KV token has no backing");
  const auto &host = *range;
  const auto &layout = key ? host.key_layout : host.value_layout;
  if (layout.block_format) {
    const auto *base = key ? host.key_bytes : host.value_bytes;
    const auto stride = key ? host.key_entry_stride_bytes
                            : host.value_entry_stride_bytes;
    if (!base || stride != layout.entry_stride_bytes ||
        layout.head_count != geometry.kv_head_count ||
        layout.head_dim != dimension || layout.rotary_dim != 0)
      throw std::logic_error("encoded CPU KV committed page geometry changed");
    const size_t groups = (static_cast<size_t>(dimension) + 31) / 32;
    const size_t block_bytes = kv_block_payload_bytes(*layout.block_format);
    const size_t group = static_cast<size_t>(vector) / 32;
    const size_t within = static_cast<size_t>(vector) % 32;
    const size_t block_offset =
        (static_cast<size_t>(head) * groups + group) * block_bytes;
    if (block_offset > stride || block_bytes > stride - block_offset)
      throw std::logic_error("encoded CPU KV committed block exceeds entry");
    std::array<float, 32> decoded{};
    const size_t logical = std::min<size_t>(32, dimension - group * 32);
    decode_kv_block(*layout.block_format,
                    {reinterpret_cast<const std::uint8_t *>(
                         base + block_offset), block_bytes},
                    std::span<float>(decoded).first(logical));
    return decoded[within];
  }
  const float *base = key ? host.keys : host.values;
  return base[head * dimension + vector];
}

float RequestPagedKvState::committed_key(int layer, int token, int head,
                                         int vector) const {
  config();
  std::lock_guard lock(core_->progress_mutex);
  return committed_value_at(*core_, true, layer, token, head, vector);
}
float RequestPagedKvState::committed_value(int layer, int token, int head,
                                           int vector) const {
  config();
  std::lock_guard lock(core_->progress_mutex);
  return committed_value_at(*core_, false, layer, token, head, vector);
}

RequestPagedKvStepTransaction::RequestPagedKvStepTransaction(
    std::shared_ptr<Core> core, std::uint64_t transaction) noexcept
    : core_(std::move(core)), transaction_(transaction) {}
RequestPagedKvStepTransaction::RequestPagedKvStepTransaction(
    RequestPagedKvStepTransaction &&other) noexcept
    : core_(std::move(other.core_)), transaction_(other.transaction_) {
  other.transaction_ = 0;
}
RequestPagedKvStepTransaction &RequestPagedKvStepTransaction::operator=(
    RequestPagedKvStepTransaction &&other) noexcept {
  if (this == &other)
    return *this;
  if (core_) {
    std::lock_guard lock(core_->progress_mutex);
    core_->abandon(transaction_);
  }
  core_ = std::move(other.core_);
  transaction_ = other.transaction_;
  other.transaction_ = 0;
  return *this;
}
RequestPagedKvStepTransaction::~RequestPagedKvStepTransaction() {
  if (core_) {
    std::lock_guard lock(core_->progress_mutex);
    core_->abandon(transaction_);
  }
}
void RequestPagedKvStepTransaction::withdraw_unsubmitted() noexcept {
  auto core = std::move(core_);
  if (!core)
    process_fatal_invariant("unsubmitted KV step has no transaction");
  // This lock serializes layer publication and predecessor promotion. Check
  // and release O(L) layer records for L model layers. The coordinator has
  // already retired the physical readers, so withdrawal has no fence wait.
  std::lock_guard lock(core->progress_mutex);
  if (!core->owns_active(transaction_) || core->discarded ||
      core->placement_borrowed || core->has_canvas() ||
      core->prepared_transaction || core->aggregate(transaction_) ||
      std::ranges::any_of(core->published(transaction_),
                          [](bool published) { return published; }))
    process_fatal_invariant("unsubmitted KV step has published layer work");
  if (core->step_at(core->active_steps - 1).transaction != transaction_)
    process_fatal_invariant("unsubmitted KV step still has a successor");
  core->withdraw_tail();
  transaction_ = 0;
}

bool RequestPagedKvStepTransaction::active() const noexcept {
  if (!core_)
    return false;
  std::lock_guard lock(core_->progress_mutex);
  return core_ && core_->owns_active(transaction_);
}
void RequestPagedKvStepTransaction::require_active() const {
  if (core_) {
    std::lock_guard lock(core_->progress_mutex);
    if (core_->owns_active(transaction_))
      return;
  }
  if (!core_ || !transaction_)
    throw std::runtime_error("paged KV transaction is moved from or settled");
  throw std::runtime_error("stale paged KV transaction");
}
std::uint64_t RequestPagedKvStepTransaction::id() const {
  require_active();
  return transaction_;
}
int RequestPagedKvStepTransaction::logical_token_begin() const {
  if (!core_)
    throw std::runtime_error("paged KV transaction is moved from or settled");
  std::lock_guard lock(core_->progress_mutex);
  require_active();
  return core_->candidate_begin(transaction_);
}
int RequestPagedKvStepTransaction::logical_token_end() const {
  if (!core_)
    throw std::runtime_error("paged KV transaction is moved from or settled");
  std::lock_guard lock(core_->progress_mutex);
  require_active();
  return core_->candidate_end(transaction_);
}

RequestPagedKvLayerAuthorization
RequestPagedKvStepTransaction::authorize_layer(int layer) const {
  if (!core_)
    throw std::runtime_error("paged KV transaction is moved from or settled");
  std::lock_guard lock(core_->progress_mutex);
  require_active();
  if (layer < 0 || layer >= core_->config.layer_count)
    throw std::runtime_error("paged KV layer authorization is out of bounds");
  if (core_->published(transaction_)[static_cast<size_t>(layer)])
    throw std::runtime_error("paged KV layer was already published");
  auto authorization =
      core_->authorizations(transaction_)[static_cast<size_t>(layer)];
  if (!authorization || authorization->transaction != transaction_)
    ::vulformer::process_fatal_invariant("active KV transaction lost its layer authorization");
  return RequestPagedKvLayerAuthorization(std::move(authorization));
}

RequestPagedKvLayerAuthorization::RequestPagedKvLayerAuthorization(
    std::shared_ptr<Core> core)
    : core_(std::move(core)), host_backing_(core_->host_backing.lock()),
      immutable_host_backing_(core_->immutable_host_backing.lock()) {}
bool RequestPagedKvLayerAuthorization::active() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  if (!owner)
    return false;
  std::lock_guard lock(owner->progress_mutex);
  return owner && owner->owns_active(core_->transaction) && core_->layer >= 0 &&
         !owner->published(
             core_->transaction)[static_cast<size_t>(core_->layer)] &&
         owner->predecessor_readable(core_->transaction, core_->layer);
}
bool RequestPagedKvLayerAuthorization::prepared() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  if (!owner)
    return false;
  std::lock_guard lock(owner->progress_mutex);
  return owner && owner->prepared_transaction == core_->transaction &&
         core_->layer >= 0;
}
bool RequestPagedKvLayerAuthorization::live_for_preparation() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  if (!owner || core_->layer < 0 ||
      static_cast<std::size_t>(core_->layer) >=
          static_cast<std::size_t>(owner->config.layer_count))
    return false;
  std::lock_guard lock(owner->progress_mutex);
  return owner->prepared_transaction == core_->transaction ||
         (owner->owns_active(core_->transaction) &&
          !owner->published(core_->transaction)[static_cast<std::size_t>(core_->layer)]);
}
RequestId RequestPagedKvLayerAuthorization::request() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  return owner ? owner->config.request : RequestId{};
}
RequestId RequestPagedKvLayerAuthorization::execution_request() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  return owner ? owner->execution_request : RequestId{};
}
std::uint64_t RequestPagedKvLayerAuthorization::transaction() const noexcept {
  return core_ ? core_->transaction : 0;
}
int RequestPagedKvLayerAuthorization::layer() const noexcept {
  return core_ ? core_->layer : -1;
}
int RequestPagedKvLayerAuthorization::candidate_begin() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  if (!owner)
    return 0;
  std::lock_guard lock(owner->progress_mutex);
  return owner->owns_active(core_->transaction)
             ? owner->candidate_begin(core_->transaction)
             : owner->tail_end();
}
int RequestPagedKvLayerAuthorization::candidate_end() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  if (!owner)
    return 0;
  std::lock_guard lock(owner->progress_mutex);
  return owner->owns_active(core_->transaction)
             ? owner->candidate_end(core_->transaction)
             : (owner->prepared_transaction == core_->transaction
                    ? owner->step_at(owner->active_steps).end : 0);
}
const RequestPagedKvConfig &RequestPagedKvLayerAuthorization::config() const {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  if (!owner)
    throw std::runtime_error(
        "paged KV layer authorization is moved from or absent");
  return owner->config;
}
const RequestPagedKvLayerConfig &
RequestPagedKvLayerAuthorization::layer_config() const {
  return config().layer(layer());
}
bool RequestPagedKvLayerAuthorization::candidate_is_page_resident() const {
  return config().storage_layer(layer()) != layer();
}
bool RequestPagedKvLayerAuthorization::reads_prefix_only() const noexcept {
  return core_ && core_->read_only_canvas;
}
bool RequestPagedKvLayerAuthorization::candidate_published() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  if (!owner)
    return false;
  std::lock_guard lock(owner->progress_mutex);
  return owner && owner->owns_active(core_->transaction) && core_->layer >= 0 &&
         static_cast<std::size_t>(core_->layer) <
             owner->published(core_->transaction).size() &&
         owner->published(
             core_->transaction)[static_cast<std::size_t>(core_->layer)];
}
bool RequestPagedKvLayerAuthorization::binds_reservation(
    const RequestPagedKvReservationAuthority &reservation) const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  return owner && owner->reservation->binds_backend(reservation);
}

RequestPagedKvLayerGrants::RequestPagedKvLayerGrants(
    RequestPagedKvLayerAuthorization candidate,
    RequestPagedKvLayerAuthorization attention,
    const RequestPagedKvReservationAuthority &reservation)
    : candidate_(std::move(candidate)), attention_(std::move(attention)) {
  if (!candidate_->live_for_preparation() ||
      !attention_->live_for_preparation() ||
      !candidate_->binds_reservation(reservation) ||
      !attention_->binds_reservation(reservation) ||
      candidate_->core_.get() != attention_->core_.get() ||
      candidate_->request() != attention_->request() ||
      candidate_->transaction() != attention_->transaction() ||
      candidate_->layer() != attention_->layer() ||
      candidate_->candidate_begin() != attention_->candidate_begin() ||
      candidate_->candidate_end() != attention_->candidate_end())
    throw std::invalid_argument(
        "paged KV grants do not bind one layer transaction");
  request_ = candidate_->request();
  execution_request_ = candidate_->execution_request();
  transaction_ = candidate_->transaction();
  layer_ = candidate_->layer();
  candidate_begin_ = candidate_->candidate_begin();
  candidate_end_ = candidate_->candidate_end();
}

std::pair<RequestPagedKvLayerAuthorization, RequestPagedKvLayerAuthorization>
RequestPagedKvLayerGrants::take(const char *consumer) {
  std::lock_guard lock(mutex_);
  if (!candidate_ || !attention_) {
    std::fprintf(stderr,
                 "paged KV grant duplicate: request=%llu execution_request=%llu "
                 "transaction=%llu layer=%d begin=%d end=%d first=%s second=%s\n",
                 static_cast<unsigned long long>(request_.value),
                 static_cast<unsigned long long>(execution_request_.value),
                 static_cast<unsigned long long>(transaction_), layer_,
                 candidate_begin_, candidate_end_,
                 first_consumer_ ? first_consumer_ : "unknown",
                 consumer ? consumer : "unknown");
    std::fflush(stderr);
    throw std::logic_error("paged KV layer grants were already taken");
  }
  first_consumer_ = consumer;
  auto candidate = std::move(*candidate_);
  auto attention = std::move(*attention_);
  candidate_.reset();
  attention_.reset();
  return {std::move(candidate), std::move(attention)};
}

RequestPagedKvCompiledStepPublication::operator bool() const noexcept {
  return owner_ && sealed_;
}

RequestPagedKvCompiledStepPublication::
    RequestPagedKvCompiledStepPublication(std::shared_ptr<void> owner,
                                          RequestId request,
                                          std::uint64_t transaction,
                                          int candidate_begin,
                                          int candidate_end,
                                          int layer_count) noexcept
    : owner_(std::move(owner)), request_(request), transaction_(transaction),
      candidate_begin_(candidate_begin), candidate_end_(candidate_end),
      consumed_layers_(layer_count), sealed_(true), complete_step_(true) {
  if (!owner_ || request_.value == 0 || !transaction_ ||
      candidate_begin_ < 0 || candidate_end_ <= candidate_begin_ ||
      layer_count <= 0)
    process_fatal_invariant("compiled GPU KV direct publication identity");
}

RequestId RequestPagedKvCompiledStepPublication::request() const noexcept {
  return request_;
}
RequestId
RequestPagedKvCompiledStepPublication::execution_request() const noexcept {
  const auto owner =
      std::static_pointer_cast<RequestPagedKvStepTransaction::Core>(owner_);
  return owner ? owner->execution_request : RequestId{};
}

std::uint64_t
RequestPagedKvCompiledStepPublication::transaction() const noexcept {
  return transaction_;
}

int RequestPagedKvCompiledStepPublication::candidate_begin() const noexcept {
  return candidate_begin_;
}

int RequestPagedKvCompiledStepPublication::candidate_end() const noexcept {
  return candidate_end_;
}

void RequestPagedKvCompiledStepPublication::append_layer(
    const std::shared_ptr<RequestPagedKvLayerGrants> &grants,
    const RequestPagedKvReservationAuthority &reservation,
    int expected_layer) noexcept {
  if (!grants || sealed_ || expected_layer < 0 ||
      (consumed_layers_ &&
       (expected_layer < first_layer_ ||
        expected_layer - first_layer_ != consumed_layers_)) ||
      grants->layer() != expected_layer)
    process_fatal_invariant("compiled GPU KV step grant order");
  if (!consumed_layers_)
    first_layer_ = expected_layer;
  auto [candidate, reader] = [&]() noexcept {
    try {
      return grants->take("compiled");
    } catch (...) {
      process_fatal_invariant("compiled GPU KV step grant consumption");
    }
  }();
  const auto candidate_active = candidate.active();
  const auto reader_active = reader.active();
  const auto candidate_binds = candidate.binds_reservation(reservation);
  const auto reader_binds = reader.binds_reservation(reservation);
  const auto same_identity =
      candidate.request() == reader.request() &&
      candidate.transaction() == reader.transaction() &&
      candidate.layer() == reader.layer() &&
      candidate.candidate_begin() == reader.candidate_begin() &&
      candidate.candidate_end() == reader.candidate_end();
  if (!candidate_active || !reader_active || !candidate_binds ||
      !reader_binds || !same_identity) {
    std::fprintf(stderr,
                 "compiled GPU KV grant mismatch: layer=%d candidate_active=%d "
                 "reader_active=%d candidate_binds=%d reader_binds=%d "
                 "same_identity=%d transaction=%llu candidate=[%d,%d)\n",
                 expected_layer, int(candidate_active), int(reader_active),
                 int(candidate_binds), int(reader_binds), int(same_identity),
                 static_cast<unsigned long long>(candidate.transaction()),
                 candidate.candidate_begin(), candidate.candidate_end());
    process_fatal_invariant("compiled GPU KV step grant identity");
  }
  auto candidate_owner = candidate.core_->owner.lock();
  auto reader_owner = reader.core_->owner.lock();
  if (!candidate_owner || candidate_owner != reader_owner)
    process_fatal_invariant("compiled GPU KV step transaction owner");
  if (!owner_) {
    owner_ = candidate_owner;
    request_ = candidate.request();
    transaction_ = candidate.transaction();
    candidate_begin_ = candidate.candidate_begin();
    candidate_end_ = candidate.candidate_end();
  } else if (owner_.get() != candidate_owner.get() ||
             request_ != candidate.request() ||
             transaction_ != candidate.transaction() ||
             candidate_begin_ != candidate.candidate_begin() ||
             candidate_end_ != candidate.candidate_end()) {
    process_fatal_invariant("compiled GPU KV step layer coherence");
  }
  ++consumed_layers_;
}

void RequestPagedKvCompiledStepPublication::seal(int expected_layers) noexcept {
  if (!owner_ || sealed_ || first_layer_ != 0 || expected_layers <= 0 ||
      consumed_layers_ != expected_layers)
    process_fatal_invariant("compiled GPU KV step layer coverage");
  sealed_ = true;
  complete_step_ = true;
}

void RequestPagedKvCompiledStepPublication::seal_interval(
    int first_layer, int end_layer) noexcept {
  const auto owner =
      std::static_pointer_cast<RequestPagedKvStepTransaction::Core>(owner_);
  if (!owner || sealed_ || first_layer < 0 || end_layer <= first_layer ||
      end_layer > owner->config.layer_count || first_layer_ != first_layer ||
      consumed_layers_ != end_layer - first_layer)
    process_fatal_invariant("compiled GPU KV interval layer coverage");
  sealed_ = true;
  complete_step_ = false;
}

void RequestPagedKvCompiledStepPublication::
    publish_after_device_completion() noexcept {
  if (!owner_ || !sealed_)
    process_fatal_invariant("compiled GPU KV step publication authority");
  auto owner = std::static_pointer_cast<RequestPagedKvStepTransaction::Core>(
      std::move(owner_));
  std::lock_guard lock(owner->progress_mutex);
  if (!owner->owns_active(transaction_) ||
      owner->candidate_begin(transaction_) != candidate_begin_ ||
      owner->candidate_end(transaction_) != candidate_end_ ||
      owner->config.request != request_ ||
      owner->aggregate(transaction_) ||
      first_layer_ < 0 || consumed_layers_ <= 0 ||
      first_layer_ > owner->config.layer_count - consumed_layers_)
    process_fatal_invariant("compiled GPU KV step publication state");
  auto &published = owner->published(transaction_);
  if (complete_step_) {
    if (first_layer_ != 0 ||
        published.size() != static_cast<std::size_t>(consumed_layers_) ||
        owner->config.residency != KvPageResidencyTier::Gpu ||
        owner->config.backing != KvPageBackingKind::GpuMemory ||
        !owner->config.all_physical_layers_gpu() ||
        std::any_of(published.begin(), published.end(),
                    [](bool value) { return value; }))
      process_fatal_invariant("compiled GPU KV complete publication state");
    owner->aggregate(transaction_) = true;
  } else {
    const int end_layer = first_layer_ + consumed_layers_;
    if (published.size() !=
        static_cast<std::size_t>(owner->config.layer_count))
      process_fatal_invariant("compiled GPU KV interval publication shape");
    // Validate the entire interval before changing any visibility bit. A
    // shared layer can follow its already-published owner or an earlier layer
    // of this same completed interval, but never a future GPU command.
    for (int layer = first_layer_; layer < end_layer; ++layer) {
      const auto storage_layer = owner->config.storage_layer(layer);
      if (owner->config.residency_for_layer(layer) !=
              KvPageResidencyTier::Gpu ||
          owner->config.backing_for_layer(layer) !=
              KvPageBackingKind::GpuMemory ||
          !owner->predecessor_readable(transaction_, layer) ||
          published[static_cast<std::size_t>(layer)] ||
          (storage_layer != layer &&
           !published[static_cast<std::size_t>(storage_layer)] &&
           !(storage_layer >= first_layer_ && storage_layer < layer)))
        process_fatal_invariant("compiled GPU KV interval publication order");
    }
    for (int layer = first_layer_; layer < end_layer; ++layer)
      published[static_cast<std::size_t>(layer)] = true;
  }
  sealed_ = false;
}

std::span<const HostKvTokenRangeView>
RequestPagedKvLayerAuthorization::host_token_ranges() const {
  if (config().residency_for_layer(layer()) != KvPageResidencyTier::Cpu)
    throw std::logic_error("GPU KV has no host range views");
  return core_->host_ranges;
}
std::shared_ptr<const RequestPagedKvReservationAuthority>
RequestPagedKvLayerAuthorization::reservation_authority() const noexcept {
  const auto owner = core_ ? core_->owner.lock() : nullptr;
  return owner ? owner->reservation : nullptr;
}
std::shared_ptr<void> RequestPagedKvLayerAuthorization::retained_owner() const {
  auto owner = core_ ? core_->owner.lock() : nullptr;
  if (!owner)
    throw std::runtime_error("paged KV layer owner is unavailable");
  return std::shared_ptr<void>(std::move(owner));
}
void RequestPagedKvLayerAuthorization::publish_prevalidated(
    std::span<const float> keys, std::span<const float> values) const noexcept {
  const auto retained_owner = core_ ? core_->owner.lock() : nullptr;
  if (!retained_owner)
    ::vulformer::process_fatal_invariant("CPU KV candidate publication lost its retained owner");
  std::lock_guard lock(retained_owner->progress_mutex);
  if (reads_prefix_only() || !active())
    ::vulformer::process_fatal_invariant(
        "CPU KV candidate publication lacks an active write authorization");
  auto &owner = *retained_owner;
  const auto transaction = core_->transaction;
  auto &published = owner.published(transaction);
  if (owner.config.residency_for_layer(core_->layer) !=
      KvPageResidencyTier::Cpu)
    ::vulformer::process_fatal_invariant("CPU KV candidate publication targets a GPU layer");
  const auto &geometry = owner.config.layer(core_->layer);
  const auto storage_layer = owner.config.storage_layer(core_->layer);
  if (storage_layer != core_->layer) {
    if (storage_layer < 0 ||
        static_cast<std::size_t>(storage_layer) >= published.size() ||
        !published[static_cast<std::size_t>(storage_layer)])
      ::vulformer::process_fatal_invariant(
          "CPU KV destination layer alias precedes its source publication");
    published[static_cast<std::size_t>(core_->layer)] = true;
    return;
  }
  const size_t key_row = static_cast<size_t>(geometry.key_row_width());
  const size_t value_row = static_cast<size_t>(geometry.value_row_width());
  const size_t tokens = static_cast<size_t>(owner.candidate_end(transaction) -
                                            owner.candidate_begin(transaction));
  const auto key_elements = checked::try_multiply(tokens, key_row);
  const auto value_elements = checked::try_multiply(tokens, value_row);
  if (!key_elements || !value_elements || keys.size() != key_elements.value() ||
      values.size() != value_elements.value())
    ::vulformer::process_fatal_invariant(
        "CPU KV candidate publication has an invalid payload size");
  if (core_->layer < 0 ||
      static_cast<size_t>(core_->layer) >= published.size() ||
      published[static_cast<size_t>(core_->layer)])
    ::vulformer::process_fatal_invariant(
        "CPU KV candidate layer is out of bounds or already published");
  const auto &ranges = core_->host_ranges;
  if (ranges.empty())
    process_fatal_invariant("CPU KV candidate publication has no host range");
  const auto &host = ranges.front();
  if (host.key_layout.block_format || host.value_layout.block_format) {
    try {
      write_typed_cpu_candidate(owner, transaction, core_->layer, ranges, keys, values,
                                core_->cpu_candidate_scratch);
    } catch (...) {
      process_fatal_invariant("encoded CPU KV candidate publication");
    }
    return;
  }
  write_cpu_candidate(owner, transaction, core_->layer, ranges, keys, values);
}

void RequestPagedKvLayerAuthorization::publish_device_prevalidated()
    const noexcept {
  const auto retained_owner = core_ ? core_->owner.lock() : nullptr;
  if (!retained_owner)
    process_fatal_invariant("GPU KV candidate publication owner");
  std::lock_guard lock(retained_owner->progress_mutex);
  if (reads_prefix_only() || !active())
    process_fatal_invariant("GPU KV candidate publication is not active");
  if (!retained_owner || retained_owner->config.residency_for_layer(
                             core_->layer) != KvPageResidencyTier::Gpu)
    process_fatal_invariant("GPU KV candidate publication backing");
  const auto storage_layer = retained_owner->config.storage_layer(core_->layer);
  auto &published = retained_owner->published(core_->transaction);
  if (storage_layer != core_->layer &&
      !published[static_cast<size_t>(storage_layer)])
    process_fatal_invariant("GPU KV shared candidate publication order");
  published[static_cast<size_t>(core_->layer)] = true;
}

void RequestPagedKvStepTransaction::publish_layer(
    const RequestPagedKvLayerPublication &p) {
  if (!core_)
    throw std::runtime_error("paged KV transaction is moved from or settled");
  std::lock_guard lock(core_->progress_mutex);
  require_active();
  if (core_->has_canvas())
    throw std::logic_error("read-only canvas cannot publish candidate KV");
  const auto &c = core_->config;
  const int candidate_begin = core_->candidate_begin(transaction_);
  const int candidate_end = core_->candidate_end(transaction_);
  auto &published = core_->published(transaction_);
  if (p.request != c.request || p.transaction != transaction_ || p.layer < 0 ||
      p.layer >= c.layer_count || p.logical_token_begin != candidate_begin ||
      p.token_count != candidate_end - candidate_begin)
    throw std::runtime_error("paged KV layer publication identity mismatch");
  if (!core_->predecessor_readable(transaction_, p.layer))
    throw std::runtime_error("paged KV predecessor layer is not ready");
  if (c.storage_layer(p.layer) != p.layer)
    throw std::runtime_error(
        "shared paged KV layer requires resident candidate publication");
  if (c.residency_for_layer(p.layer) != KvPageResidencyTier::Cpu)
    throw std::logic_error("GPU paged KV cannot accept host publication");
  const auto &geometry = c.layer(p.layer);
  if (p.kv_head_count != geometry.kv_head_count ||
      p.key_head_dim != geometry.key_head_dim ||
      p.value_head_dim != geometry.value_head_dim ||
      p.residency != c.residency_for_layer(p.layer) ||
      p.backing != c.backing_for_layer(p.layer) ||
      p.source_domain != KvPublicationSourceDomain::HostVisible)
    throw std::runtime_error(
        "paged KV layer publication identity or geometry mismatch");
  if (published[static_cast<size_t>(p.layer)])
    throw std::runtime_error("paged KV layer was already published");
  const auto &authorization = core_->step(transaction_).authorizations.at(
      static_cast<std::size_t>(p.layer));
  if (!authorization || authorization->transaction != transaction_ ||
      authorization->host_ranges.empty())
    throw std::runtime_error("CPU KV candidate host range is unavailable");
  const auto &ranges = authorization->host_ranges;
  const auto &descriptor = ranges.front();
  if (!same_layout(p.key_layout, descriptor.key_layout) ||
      !same_layout(p.value_layout, descriptor.value_layout))
    throw std::runtime_error(
        "paged KV layer publication storage descriptor mismatch");
  const size_t token_count = static_cast<size_t>(p.token_count);
  const size_t key_dimension = static_cast<size_t>(geometry.key_row_width());
  const size_t value_dimension =
      static_cast<size_t>(geometry.value_row_width());
  const auto key_elements = checked::try_multiply(token_count, key_dimension);
  const auto value_elements =
      checked::try_multiply(token_count, value_dimension);
  if (!key_elements || !value_elements)
    throw std::runtime_error("paged KV publication element count overflows");
  if (p.keys.size() != key_elements.value() ||
      p.values.size() != value_elements.value())
    throw std::runtime_error(
        "paged KV publication source element count mismatch");
  if (descriptor.key_layout.block_format || descriptor.value_layout.block_format) {
    write_typed_cpu_candidate(*core_, transaction_, p.layer, ranges, p.keys, p.values,
                              authorization->cpu_candidate_scratch);
    return;
  }
  for (const auto &host : ranges) {
    const int end = std::min(candidate_end, host.logical_token_begin + host.token_count);
    for (int token = std::max(candidate_begin, host.logical_token_begin);
         token < end; ++token) {
      const auto offset =
          static_cast<std::size_t>(token - host.logical_token_begin);
      const float *destination_key = host.keys + offset * host.key_row_stride;
      const float *destination_value = host.values + offset * host.value_row_stride;
      if (byte_ranges_overlap(p.keys.data(), p.keys.size(), destination_key,
                              key_dimension) ||
          byte_ranges_overlap(p.keys.data(), p.keys.size(), destination_value,
                              value_dimension) ||
          byte_ranges_overlap(p.values.data(), p.values.size(), destination_key,
                              key_dimension) ||
          byte_ranges_overlap(p.values.data(), p.values.size(), destination_value,
                              value_dimension))
        throw std::runtime_error(
            "paged KV publication source aliases destination storage");
    }
  }
  write_cpu_candidate(*core_, transaction_, p.layer, ranges, p.keys, p.values);
}

void RequestPagedKvStepTransaction::validate_commit_preflight() const {
  if (!core_)
    throw std::runtime_error("paged KV transaction is moved from or settled");
  std::lock_guard lock(core_->progress_mutex);
  require_active();
  if (transaction_ != core_->step_at(0).transaction)
    throw std::runtime_error(
        "paged KV successor cannot commit before its predecessor");
  if (core_->has_canvas())
    return;
  const auto &published = core_->published(transaction_);
  if (!core_->aggregate(transaction_) &&
      !std::all_of(published.begin(), published.end(),
                   [](bool value) { return value; }))
    throw std::runtime_error(
        "cannot commit incomplete paged KV layer coverage");
}
void RequestPagedKvStepTransaction::commit() {
  validate_commit_preflight();
  commit_prevalidated();
}
void RequestPagedKvStepTransaction::commit_prevalidated() noexcept {
  commit_settled(std::nullopt);
}

void RequestPagedKvStepTransaction::commit_verified_prefix(
    int accepted_tokens) noexcept {
  commit_settled(accepted_tokens);
}

void RequestPagedKvStepTransaction::commit_settled(
    std::optional<int> accepted_tokens) noexcept {
  if (!core_)
    process_fatal_invariant("paged KV prevalidated commit owner");
  const auto owner = core_;
  std::lock_guard lock(owner->progress_mutex);
  if (!active())
    process_fatal_invariant("paged KV prevalidated commit authority");
  if (core_->has_canvas()) {
    if (accepted_tokens)
      process_fatal_invariant("paged KV verified prefix requires an append");
    core_->end_read_only_canvas();
    transaction_ = 0;
    core_.reset();
    return;
  }
  const auto &published = core_->published(transaction_);
  if (transaction_ != core_->step_at(0).transaction ||
      (!core_->aggregate(transaction_) &&
       !std::all_of(published.begin(), published.end(),
                    [](bool value) { return value; })))
    process_fatal_invariant("paged KV prevalidated commit coverage");
  const auto &head = core_->step_at(0);
  if (accepted_tokens &&
      (*accepted_tokens < 0 || *accepted_tokens > head.end - head.begin ||
       core_->active_steps != 1 || core_->prepared_transaction != 0))
    process_fatal_invariant("paged KV verified prefix extent or successor");
  core_->committed = accepted_tokens ? head.begin + *accepted_tokens : head.end;
  core_->reservation->note_committed_tokens(core_->committed);
  core_->retire_head();
  transaction_ = 0;
  core_.reset();
}
} // namespace vulformer
