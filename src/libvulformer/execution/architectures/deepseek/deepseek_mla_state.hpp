#pragma once

#include "core/checked/checked.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/deepseek/deepseek_mla_storage_budget.hpp"
#include "kv/kv_block_codec.hpp"
#include "kv/request_paged_kv_state.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vulformer {

struct DeepSeekMlaStateGeometry {
  std::size_t layer_count = 0;
  std::size_t token_capacity = 0;
  std::size_t kv_low_rank_width = 0;
  std::size_t rotary_key_width = 0;
  std::optional<KvBlockFormat> latent_format;
};

struct DeepSeekMlaStateStorageLayout {
  std::size_t logical_float_capacity = 0;
  std::size_t latent_float_capacity = 0;
  std::size_t rotary_float_capacity = 0;
  std::size_t latent_row_bytes = 0;
  std::size_t encoded_latent_bytes = 0;
  std::size_t storage_bytes = 0;

  // Existing service capacity fields use Float32-sized units; the physical
  // byte layout remains authoritative, including a partial final unit.
  std::size_t charged_float_units() const noexcept {
    return storage_bytes / sizeof(float) +
           (storage_bytes % sizeof(float) != 0);
  }
};

// The state and service admission consume the same physical compact-history
// inventory. Encoded latent blocks are per token; rotary remains Float32.
inline DeepSeekMlaStateStorageLayout
plan_deepseek_mla_state_storage(DeepSeekMlaStateGeometry geometry) {
  if (!geometry.layer_count || !geometry.token_capacity ||
      !geometry.kv_low_rank_width || !geometry.rotary_key_width ||
      geometry.rotary_key_width % 2)
    throw std::invalid_argument("invalid compact MLA state geometry");
  const auto add = [](std::size_t left, std::size_t right,
                      const char *diagnostic) {
    const auto result = checked::try_add(left, right);
    if (!result)
      throw std::overflow_error(diagnostic);
    return result.value();
  };
  const auto multiply = [](std::size_t left, std::size_t right,
                           const char *diagnostic) {
    const auto result = checked::try_multiply(left, right);
    if (!result)
      throw std::overflow_error(diagnostic);
    return result.value();
  };
  const auto rows = multiply(geometry.layer_count, geometry.token_capacity,
                             "MLA state rows overflow");
  DeepSeekMlaStateStorageLayout result;
  result.latent_float_capacity = multiply(
      rows, geometry.kv_low_rank_width, "MLA latent capacity overflow");
  result.rotary_float_capacity = multiply(
      rows, geometry.rotary_key_width, "MLA rotary capacity overflow");
  result.logical_float_capacity = add(
      result.latent_float_capacity, result.rotary_float_capacity,
      "MLA state capacity overflow");
  const auto rotary_bytes = multiply(result.rotary_float_capacity,
                                     sizeof(float), "MLA rotary bytes overflow");
  if (geometry.latent_format) {
    const auto blocks = add(geometry.kv_low_rank_width, 31,
                            "MLA latent block count overflow") / 32;
    result.latent_row_bytes = multiply(
        blocks, kv_block_payload_bytes(*geometry.latent_format),
        "MLA latent row bytes overflow");
    result.encoded_latent_bytes =
        multiply(rows, result.latent_row_bytes, "MLA latent bytes overflow");
    result.storage_bytes = add(result.encoded_latent_bytes, rotary_bytes,
                               "MLA state storage bytes overflow");
  } else {
    result.storage_bytes = multiply(result.logical_float_capacity,
                                    sizeof(float),
                                    "MLA state storage bytes overflow");
  }
  return result;
}

template <class ErrorPolicy> class BasicDeepSeekMlaState {
public:
  BasicDeepSeekMlaState(DeepSeekMlaStateGeometry geometry,
                        std::size_t float_capacity,
                        std::shared_ptr<DeepSeekMlaStorageBudget> budget = {})
      : geometry_(geometry), storage_budget_(std::move(budget)) {
    const auto [latent, rotary] = initialize_geometry();
    if (float_capacity < required_float_units_)
      ErrorPolicy::invalid("compact MLA state capacity exceeded");
    if (storage_budget_)
      storage_charge_ = storage_budget_->reserve_bytes(required_storage_bytes_);
    if (geometry_.latent_format)
      encoded_latent_.resize(encoded_latent_bytes_);
    else
      normalized_latent_.resize(latent);
    rotary_key_.resize(rotary);
    candidate_layer_visible_.assign(geometry_.layer_count, 0);
  }

  // The GPU alternative borrows the canonical paged request transaction and
  // allocates no CPU compact-history arrays. Its selected physical reservation
  // remains owned by that request state and by prepared GPU work.
  BasicDeepSeekMlaState(DeepSeekMlaStateGeometry geometry,
                        std::shared_ptr<RequestPagedKvState> gpu_paged,
                        std::shared_ptr<RequestPagedKvReservationAuthority>
                            gpu_reservation)
      : geometry_(geometry), gpu_paged_(std::move(gpu_paged)),
        gpu_reservation_(std::move(gpu_reservation)) {
    (void)initialize_geometry();
    if (geometry_.latent_format)
      ErrorPolicy::invalid("encoded compact MLA GPU state is unavailable");
    if (!gpu_paged_ || !gpu_reservation_ ||
        !gpu_paged_->binds_reservation(*gpu_reservation_))
      ErrorPolicy::invalid("compact MLA GPU request state is missing");
    const auto &config = gpu_paged_->config();
    if (geometry_.layer_count > static_cast<std::size_t>(INT_MAX) ||
        geometry_.token_capacity > static_cast<std::size_t>(INT_MAX) ||
        geometry_.kv_low_rank_width > static_cast<std::size_t>(INT_MAX) ||
        geometry_.rotary_key_width > static_cast<std::size_t>(INT_MAX) ||
        config.layer_count != static_cast<int>(geometry_.layer_count) ||
        config.residency != KvPageResidencyTier::Gpu ||
        config.backing != KvPageBackingKind::GpuMemory)
      ErrorPolicy::invalid("compact MLA GPU request geometry mismatch");
    for (int layer = 0; layer < config.layer_count; ++layer) {
      const auto &shape = config.layer(layer);
      if (shape.kv_head_count != 1 ||
          shape.key_head_dim != static_cast<int>(geometry_.kv_low_rank_width) ||
          shape.value_head_dim != static_cast<int>(geometry_.rotary_key_width) ||
          config.storage_layer(layer) != layer)
        ErrorPolicy::invalid("compact MLA GPU request geometry mismatch");
    }
    gpu_layer_grants_issued_.assign(geometry_.layer_count, 0);
  }

  BasicDeepSeekMlaState(const BasicDeepSeekMlaState &) = delete;
  BasicDeepSeekMlaState &operator=(const BasicDeepSeekMlaState &) = delete;
  BasicDeepSeekMlaState(BasicDeepSeekMlaState &&) noexcept = default;
  BasicDeepSeekMlaState &operator=(BasicDeepSeekMlaState &&) = delete;

  const DeepSeekMlaStateGeometry &geometry() const noexcept {
    return geometry_;
  }
  std::size_t required_float_capacity() const noexcept {
    return required_float_capacity_;
  }
  std::size_t required_storage_bytes() const noexcept {
    return required_storage_bytes_;
  }
  std::size_t required_float_units() const noexcept {
    return required_float_units_;
  }
  std::optional<KvBlockFormat> latent_format() const noexcept {
    return geometry_.latent_format;
  }
  std::size_t committed_tokens() const noexcept {
    return gpu_paged_ ? static_cast<std::size_t>(gpu_paged_->committed_tokens())
                      : committed_tokens_;
  }
  bool has_candidate_step() const noexcept {
    return gpu_paged_ ? gpu_transaction_.has_value() : candidate_active_;
  }
  const std::shared_ptr<RequestPagedKvState> &gpu_paged() const noexcept {
    return gpu_paged_;
  }
  const std::shared_ptr<RequestPagedKvReservationAuthority> &
  gpu_reservation() const noexcept {
    return gpu_reservation_;
  }

  // Grow only settled CPU history. Prepare complete replacement arrays and
  // copy committed rows before swapping; both allocations remain charged until
  // the old arrays are destroyed. Failure leaves the old cache unchanged.
  void reserve_token_capacity(std::size_t tokens) {
    if (gpu_paged_ || has_candidate_step())
      ErrorPolicy::invalid("compact MLA growth requires settled CPU state");
    if (tokens <= geometry_.token_capacity)
      return;
    auto geometry = geometry_;
    geometry.token_capacity = tokens;
    BasicDeepSeekMlaState replacement(
        geometry, std::numeric_limits<std::size_t>::max(), storage_budget_);
    for (std::size_t layer = 0; layer < geometry_.layer_count; ++layer) {
      if (geometry_.latent_format)
        std::copy_n(encoded_latent_.begin() +
                        layer * geometry_.token_capacity * latent_row_bytes_,
                    committed_tokens_ * latent_row_bytes_,
                    replacement.encoded_latent_.begin() +
                        layer * tokens * latent_row_bytes_);
      else
        std::copy_n(normalized_latent_.begin() +
                        layer * geometry_.token_capacity *
                            geometry_.kv_low_rank_width,
                    committed_tokens_ * geometry_.kv_low_rank_width,
                    replacement.normalized_latent_.begin() +
                        layer * tokens * geometry_.kv_low_rank_width);
      std::copy_n(rotary_key_.begin() +
                      layer * geometry_.token_capacity *
                          geometry_.rotary_key_width,
                  committed_tokens_ * geometry_.rotary_key_width,
                  replacement.rotary_key_.begin() +
                      layer * tokens * geometry_.rotary_key_width);
    }
    std::swap(normalized_latent_, replacement.normalized_latent_);
    std::swap(encoded_latent_, replacement.encoded_latent_);
    std::swap(rotary_key_, replacement.rotary_key_);
    std::swap(storage_charge_, replacement.storage_charge_);
    geometry_ = geometry;
    required_float_capacity_ = replacement.required_float_capacity_;
    required_storage_bytes_ = replacement.required_storage_bytes_;
    required_float_units_ = replacement.required_float_units_;
    encoded_latent_bytes_ = replacement.encoded_latent_bytes_;
  }

  // Reserves the next GPU candidate and immutable layer authorizations before
  // the step can begin; CPU compact state already owns its complete arrays.
  void prepare_step(std::size_t expected_prefix, std::size_t rows) {
    if (!gpu_paged_)
      return;
    if (has_candidate_step() || gpu_paged_->has_prepared_step() ||
        expected_prefix != committed_tokens() || !rows ||
        committed_tokens() > geometry_.token_capacity ||
        rows > geometry_.token_capacity - committed_tokens() ||
        rows > static_cast<std::size_t>(INT_MAX))
      ErrorPolicy::invalid("invalid compact MLA candidate step");
    gpu_paged_->prepare_step(static_cast<int>(rows));
  }

  void begin_step(std::size_t expected_prefix, std::size_t rows) {
    if (has_candidate_step() || expected_prefix != committed_tokens() || !rows ||
        committed_tokens() > geometry_.token_capacity ||
        rows > geometry_.token_capacity - committed_tokens())
      ErrorPolicy::invalid("invalid compact MLA candidate step");
    if (gpu_paged_) {
      if (rows > static_cast<std::size_t>(INT_MAX))
        ErrorPolicy::invalid("invalid compact MLA candidate step");
      gpu_transaction_.emplace(
          gpu_paged_->begin_step(static_cast<int>(rows)));
      std::fill(gpu_layer_grants_issued_.begin(),
                gpu_layer_grants_issued_.end(), std::uint8_t{0});
      return;
    }
    candidate_rows_ = rows;
    candidate_active_ = true;
    std::fill(candidate_layer_visible_.begin(), candidate_layer_visible_.end(),
              std::uint8_t{0});
  }

  // Mint one writer/reader pair for each active GPU layer. The paged request
  // remains the sole visibility authority; this flag only prevents a second
  // physical provider from taking the same layer's candidate work.
  std::shared_ptr<RequestPagedKvLayerGrants>
  gpu_layer_grants(std::size_t layer) {
    if (!gpu_transaction_ || layer >= gpu_layer_grants_issued_.size() ||
        gpu_layer_grants_issued_[layer])
      ErrorPolicy::invalid("compact MLA GPU layer grants are unavailable");
    auto grants = std::make_shared<RequestPagedKvLayerGrants>(
        gpu_transaction_->authorize_layer(static_cast<int>(layer)),
        gpu_transaction_->authorize_layer(static_cast<int>(layer)),
        *gpu_reservation_);
    gpu_layer_grants_issued_[layer] = 1;
    return grants;
  }

  void commit_step() {
    if (gpu_paged_) {
      if (!gpu_transaction_)
        ErrorPolicy::invalid("compact MLA candidate step is incomplete");
      gpu_transaction_->validate_commit_preflight();
      gpu_transaction_->commit_prevalidated();
      gpu_transaction_.reset();
      return;
    }
    if (!candidate_active_ ||
        !std::all_of(candidate_layer_visible_.begin(),
                     candidate_layer_visible_.end(),
                     [](std::uint8_t value) { return value == 1; }))
      ErrorPolicy::invalid("compact MLA candidate step is incomplete");
    committed_tokens_ += candidate_rows_;
    candidate_rows_ = 0;
    candidate_active_ = false;
    std::fill(candidate_layer_visible_.begin(), candidate_layer_visible_.end(),
              std::uint8_t{0});
  }

  void discard_step() noexcept {
    if (gpu_paged_) {
      // The canonical GPU transaction aborts the entire request on an
      // uncommitted step; no later step can reuse its released page ownership.
      gpu_transaction_.reset();
      return;
    }
    candidate_rows_ = 0;
    candidate_active_ = false;
    std::fill(candidate_layer_visible_.begin(), candidate_layer_visible_.end(),
              std::uint8_t{0});
  }

  std::span<const float> normalized_latent(std::size_t layer,
                                           std::size_t token) const {
    if (gpu_paged_)
      ErrorPolicy::invalid("GPU compact MLA history has no host latent view");
    if (geometry_.latent_format)
      ErrorPolicy::invalid("encoded compact MLA history requires decoded read");
    validate_index(layer, token, "compact MLA latent index is out of range");
    const auto offset = (layer * geometry_.token_capacity + token) *
                        geometry_.kv_low_rank_width;
    return std::span<const float>(normalized_latent_)
        .subspan(offset, geometry_.kv_low_rank_width);
  }

  void read_normalized_latent(std::size_t layer, std::size_t token,
                              std::span<float> destination) const {
    if (gpu_paged_)
      ErrorPolicy::invalid("GPU compact MLA history has no host latent view");
    validate_index(layer, token, "compact MLA latent index is out of range");
    if (destination.size() != geometry_.kv_low_rank_width)
      ErrorPolicy::invalid("compact MLA latent read width mismatch");
    if (!geometry_.latent_format) {
      const auto source = normalized_latent(layer, token);
      std::copy(source.begin(), source.end(), destination.begin());
      return;
    }
    const auto offset =
        (layer * geometry_.token_capacity + token) * latent_row_bytes_;
    const auto block_bytes = kv_block_payload_bytes(*geometry_.latent_format);
    for (std::size_t channel = 0, block = 0;
         channel < geometry_.kv_low_rank_width; channel += 32, ++block) {
      const auto count = std::min<std::size_t>(
          32, geometry_.kv_low_rank_width - channel);
      decode_kv_block(*geometry_.latent_format,
                      std::span<const std::uint8_t>(encoded_latent_)
                          .subspan(offset + block * block_bytes, block_bytes),
                      destination.subspan(channel, count));
    }
  }

  std::span<const std::uint8_t> encoded_latent_bytes(
      std::size_t layer, std::size_t token) const {
    if (gpu_paged_ || !geometry_.latent_format)
      ErrorPolicy::invalid("compact MLA history has no encoded host view");
    validate_index(layer, token, "compact MLA latent index is out of range");
    const auto offset =
        (layer * geometry_.token_capacity + token) * latent_row_bytes_;
    return std::span<const std::uint8_t>(encoded_latent_)
        .subspan(offset, latent_row_bytes_);
  }

  std::span<const float> rotary_key(std::size_t layer,
                                    std::size_t token) const {
    if (gpu_paged_)
      ErrorPolicy::invalid("GPU compact MLA history has no host rotary view");
    validate_index(layer, token, "compact MLA rotary index is out of range");
    const auto offset =
        (layer * geometry_.token_capacity + token) * geometry_.rotary_key_width;
    return std::span<const float>(rotary_key_)
        .subspan(offset, geometry_.rotary_key_width);
  }

  void publish_candidate_layer(std::size_t layer, std::size_t expected_prefix,
                               std::span<const float> latent,
                               std::span<const float> rotary) {
    if (gpu_paged_)
      process_fatal_invariant(
          "GPU compact MLA candidate requires device writer");
    if (!candidate_active_ || layer >= geometry_.layer_count ||
        candidate_layer_visible_[layer] ||
        expected_prefix != committed_tokens_ ||
        latent.size() % geometry_.kv_low_rank_width ||
        rotary.size() % geometry_.rotary_key_width ||
        latent.size() / geometry_.kv_low_rank_width !=
            rotary.size() / geometry_.rotary_key_width)
      ::vulformer::process_fatal_invariant("deepseek mla state invariant");
    const auto rows = latent.size() / geometry_.kv_low_rank_width;
    if (rows != candidate_rows_ ||
        rows > geometry_.token_capacity - expected_prefix)
      ::vulformer::process_fatal_invariant("deepseek mla state invariant");
    const auto latent_offset =
        (layer * geometry_.token_capacity + expected_prefix) *
        geometry_.kv_low_rank_width;
    const auto rotary_offset =
        (layer * geometry_.token_capacity + expected_prefix) *
        geometry_.rotary_key_width;
    if (geometry_.latent_format) {
      const auto block_bytes = kv_block_payload_bytes(*geometry_.latent_format);
      std::vector<std::uint8_t> staged(
          checked_multiply(rows, latent_row_bytes_, "MLA candidate bytes"));
      for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t channel = 0, block = 0;
             channel < geometry_.kv_low_rank_width; channel += 32, ++block) {
          const auto count = std::min<std::size_t>(
              32, geometry_.kv_low_rank_width - channel);
          encode_kv_block(
              *geometry_.latent_format,
              latent.subspan(row * geometry_.kv_low_rank_width + channel,
                             count),
              std::span<std::uint8_t>(staged).subspan(
                  row * latent_row_bytes_ + block * block_bytes, block_bytes));
        }
      const auto destination =
          (layer * geometry_.token_capacity + expected_prefix) *
          latent_row_bytes_;
      std::copy(staged.begin(), staged.end(),
                encoded_latent_.begin() + destination);
    } else {
      std::copy(latent.begin(), latent.end(),
                normalized_latent_.begin() + latent_offset);
    }
    std::copy(rotary.begin(), rotary.end(),
              rotary_key_.begin() + rotary_offset);
    candidate_layer_visible_[layer] = 1;
  }

private:
  // Derives logical dimensions and physical bytes once for both backings.
  // CPU backing materializes only its selected latent format and FP32 rotary.
  std::pair<std::size_t, std::size_t> initialize_geometry() {
    const auto layout = [&] {
      try {
        return plan_deepseek_mla_state_storage(geometry_);
      } catch (const std::invalid_argument &error) {
        ErrorPolicy::invalid(error.what());
      } catch (const std::overflow_error &error) {
        ErrorPolicy::invalid(error.what());
      }
      ::vulformer::process_fatal_invariant("deepseek mla state invariant");
    }();
    required_float_capacity_ = layout.logical_float_capacity;
    required_storage_bytes_ = layout.storage_bytes;
    required_float_units_ = layout.charged_float_units();
    encoded_latent_bytes_ = layout.encoded_latent_bytes;
    latent_row_bytes_ = layout.latent_row_bytes;
    return {layout.latent_float_capacity, layout.rotary_float_capacity};
  }
  static std::size_t checked_add(std::size_t left, std::size_t right,
                                 const char *owner) {
    const auto result = checked::try_add(left, right);
    if (!result)
      ErrorPolicy::invalid(std::string(owner) + " overflows");
    return result.value();
  }

  static std::size_t checked_multiply(std::size_t left, std::size_t right,
                                      const char *owner) {
    const auto result = checked::try_multiply(left, right);
    if (!result)
      ErrorPolicy::invalid(std::string(owner) + " overflows");
    return result.value();
  }

  void validate_index(std::size_t layer, std::size_t token,
                      const char *diagnostic) const {
    if (layer >= geometry_.layer_count ||
        (token >= committed_tokens_ &&
         (!candidate_active_ || !candidate_layer_visible_.at(layer) ||
          token >= committed_tokens_ + candidate_rows_)))
      ErrorPolicy::invalid(diagnostic);
  }

  DeepSeekMlaStateGeometry geometry_;
  std::size_t required_float_capacity_ = 0;
  std::size_t required_storage_bytes_ = 0;
  std::size_t required_float_units_ = 0;
  std::size_t encoded_latent_bytes_ = 0;
  std::size_t latent_row_bytes_ = 0;
  std::shared_ptr<DeepSeekMlaStorageBudget> storage_budget_;
  std::shared_ptr<DeepSeekMlaStorageBudget::Charge> storage_charge_;
  std::vector<float> normalized_latent_;
  std::vector<std::uint8_t> encoded_latent_;
  std::vector<float> rotary_key_;
  std::vector<std::uint8_t> candidate_layer_visible_;
  std::shared_ptr<RequestPagedKvState> gpu_paged_;
  std::shared_ptr<RequestPagedKvReservationAuthority> gpu_reservation_;
  std::optional<RequestPagedKvStepTransaction> gpu_transaction_;
  std::vector<std::uint8_t> gpu_layer_grants_issued_;
  std::size_t committed_tokens_ = 0;
  std::size_t candidate_rows_ = 0;
  bool candidate_active_ = false;
};

} // namespace vulformer
