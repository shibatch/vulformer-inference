#include "kv/cpu_layered_kv_page_manager.hpp"
#include "core/checked/checked.hpp"
#include <stdexcept>
#include <algorithm>
#include <utility>

namespace vulformer {

namespace {

std::vector<KvLayerByteGeometry> uniform_owner_shapes(
    int layers, int key_width, int value_width, int heads) {
  if (layers <= 0 || key_width <= 0 || value_width <= 0 || heads <= 0 ||
      key_width % heads != 0 || value_width % heads != 0)
    throw std::invalid_argument("CPU KV owner shape does not contain whole heads");
  return std::vector<KvLayerByteGeometry>(
      static_cast<std::size_t>(layers), {-1, heads, key_width / heads, value_width / heads});
}

} // namespace

CpuLayeredKvPageManager::CpuLayeredKvPageManager(int n_layers, int total_pages, int tokens_per_page, int kv_dim)
    : CpuLayeredKvPageManager(n_layers, total_pages, tokens_per_page, kv_dim,
                              kv_dim) {}

CpuLayeredKvPageManager::CpuLayeredKvPageManager(int n_layers, int total_pages,
                                                 int tokens_per_page,
                                                 int key_dim, int value_dim)
    : CpuLayeredKvPageManager(n_layers, total_pages, tokens_per_page, key_dim,
                              value_dim, {}) {}

CpuLayeredKvPageManager::CpuLayeredKvPageManager(
    int n_layers, int total_pages, int tokens_per_page, int key_dim,
    int value_dim, std::span<const int> resident_layers,
    std::optional<KvBlockFormat> block_format, int kv_head_count,
    bool encoded_key_only)
    : CpuLayeredKvPageManager(
          n_layers, total_pages, tokens_per_page,
          uniform_owner_shapes(n_layers, key_dim, value_dim, kv_head_count),
          resident_layers, block_format, encoded_key_only) {}

CpuLayeredKvPageManager::CpuLayeredKvPageManager(
    int n_layers, int total_pages, int tokens_per_page,
    std::span<const KvLayerByteGeometry> physical_layers,
    std::span<const int> resident_layers,
    std::optional<KvBlockFormat> block_format, bool encoded_key_only)
    : n_layers_(n_layers), tokens_per_page_(tokens_per_page), key_dim_(0),
      value_dim_(0), block_format_(block_format),
      encoded_key_only_(encoded_key_only) {
  if (n_layers <= 0 || total_pages <= 0 || tokens_per_page <= 0 ||
      physical_layers.size() != static_cast<size_t>(n_layers) ||
      (encoded_key_only && !block_format))
    throw std::invalid_argument("CPU layered KV physical geometry is invalid");
  layer_slots_.assign(static_cast<size_t>(n_layers), -1);
  for (const auto &shape : physical_layers) {
    const auto key_width = checked::try_multiply(shape.kv_head_count,
                                                  shape.key_head_dim);
    const auto value_width = checked::try_multiply(shape.kv_head_count,
                                                    shape.value_head_dim);
    if (!key_width || !value_width || key_width.value() <= 0 ||
        value_width.value() <= 0)
      throw std::overflow_error("CPU layered KV owner width overflows");
    key_dim_ = std::max(key_dim_, key_width.value());
    value_dim_ = std::max(value_dim_, value_width.value());
  }
  std::vector<KvLayerByteGeometry> selected;
  selected.reserve(resident_layers.empty() ? static_cast<size_t>(n_layers)
                                           : resident_layers.size());
  const auto add_layer = [&](int layer) {
    if (layer < 0 || layer >= n_layers ||
        layer_slots_[static_cast<size_t>(layer)] >= 0)
      throw std::invalid_argument("CPU layered KV resident layer is invalid");
    const auto &shape = physical_layers[static_cast<size_t>(layer)];
    if (shape.storage_layer >= 0 && shape.storage_layer != layer)
      throw std::invalid_argument("CPU layered KV input must name physical owners");
    layer_slots_[static_cast<size_t>(layer)] = resident_layer_count_++;
    selected.push_back({-1, shape.kv_head_count, shape.key_head_dim,
                        shape.value_head_dim});
  };
  if (resident_layers.empty()) {
    for (int layer = 0; layer < n_layers; ++layer)
      add_layer(layer);
  } else {
    for (const int layer : resident_layers)
      add_layer(layer);
  }
  layered_layout_ = kv_layered_page_byte_layout(
      tokens_per_page, selected, block_format, encoded_key_only, kCpuKvPlaneAlignment);
  CpuKvPageManagerConfig config;
  config.reservation = {total_pages, tokens_per_page};
  config.storage = {total_pages, layered_layout_, block_format, encoded_key_only_,
                    tokens_per_page};
  manager_ = std::make_shared<CpuKvPageManager>(std::move(config));
}

bool CpuLayeredKvPageManager::owns_layer(int layer) const noexcept {
  return layer >= 0 && layer < n_layers_ &&
         layer_slots_[static_cast<size_t>(layer)] >= 0;
}

const KvOwnerPageRegion &CpuLayeredKvPageManager::layer_region(
    int layer) const {
  if (!owns_layer(layer))
    throw std::out_of_range("CPU KV layered physical owner is unavailable");
  return layered_layout_.for_layer(layer_slots_[static_cast<size_t>(layer)]);
}

std::optional<CpuKvTokenRange> CpuLayeredKvPageManager::layer_token_range(
    RequestId request, int layer, int begin, int count) const {
  if (!owns_layer(layer))
    throw std::out_of_range("CPU KV physical owner is not resident");
  return manager_->layer_token_range(request,
      layer_slots_[static_cast<std::size_t>(layer)], begin, count);
}

std::shared_ptr<CpuLayeredKvPageManager>
make_compact_mla_cpu_layered_kv_page_manager(
    int n_layers, int total_pages, int tokens_per_page, int latent_dim,
    int rotary_dim, KvBlockFormat latent_format,
    std::span<const int> resident_layers) {
  if (n_layers <= 0 || total_pages <= 0 || tokens_per_page <= 0 ||
      latent_dim <= 0 || rotary_dim <= 0)
    throw std::invalid_argument("compact MLA CPU page geometry is invalid");
  const std::vector<KvLayerByteGeometry> owners(
      static_cast<size_t>(n_layers), {-1, 1, latent_dim, rotary_dim});
  return std::make_shared<CpuLayeredKvPageManager>(
      n_layers, total_pages, tokens_per_page, owners, resident_layers,
      latent_format, true);
}

KvPageReservationStatus CpuLayeredKvPageManager::reserve_initial(RequestId request, int token_capacity) {
    return manager_->reserve_initial(request, token_capacity);
}

KvPageReservationStatus CpuLayeredKvPageManager::ensure_capacity(
    RequestId request, int required_logical_tokens, std::optional<int> committed_tokens) {
    return manager_->ensure_capacity(request, required_logical_tokens, committed_tokens);
}

void CpuLayeredKvPageManager::release(RequestId request) {
    manager_->release(request);
}

} // namespace vulformer
