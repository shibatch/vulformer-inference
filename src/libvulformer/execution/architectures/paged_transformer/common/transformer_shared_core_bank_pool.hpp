#pragma once

#include "core/process_fatal.hpp"
#include "tensor_handle.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer {

// Owns the lifetime of the charged, model-wide packed core banks. A lease may
// outlive the preparing thread: marking a submission prevents its reuse until
// the covering GPU completion is observed, and retaining the lease after that
// completion protects any remaining result consumer. No bank is allocated or
// selected speculatively by an execution worker.
class TransformerSharedCoreBankPool {
public:
  // Input/output, optional PLE pair and optional reduced-storage F32 pair.
  // Converted input has its own global operation/bridge slot inventory.
  // Holding these handles retains the arena through the last leased reader.
  enum class Role : std::size_t {
    Input, Output, PleInput, PleOutput, Float32Input, Float32Output, Count
  };
  using Resources =
      std::array<TensorHandle, static_cast<std::size_t>(Role::Count)>;

private:
  struct State {
    struct Bank {
      std::uint64_t generation = 0;
      bool claimed = false;
      bool submitted = false;
      Resources resources;
    };
    explicit State(std::size_t selected_count) : count(selected_count) {
      if (count == 0)
        throw std::invalid_argument("shared core bank count must be positive");
      banks.resize(count);
    }
    explicit State(std::span<const Resources> selected)
        : State(selected.size()) {
      for (std::size_t index = 0; index < selected.size(); ++index)
        banks[index].resources = selected[index];
      for (std::size_t index = 0; index < selected.size(); ++index)
        for (std::size_t later = index + 1; later < selected.size(); ++later)
          for (const auto &left : selected[index]) {
            if (!left.is_valid())
              continue;
            const auto left_begin = left.offset_bytes();
            const auto left_bytes = left.desc().byte_size;
            if (left_begin >
                std::numeric_limits<std::size_t>::max() - left_bytes)
              throw std::length_error("shared core bank range overflows");
            const auto left_end = left_begin + left_bytes;
            for (const auto &right : selected[later]) {
              if (!right.is_valid() || left.storage() != right.storage())
                continue;
              const auto right_begin = right.offset_bytes();
              const auto right_bytes = right.desc().byte_size;
              if (right_begin >
                  std::numeric_limits<std::size_t>::max() - right_bytes)
                throw std::length_error("shared core bank range overflows");
              const auto right_end = right_begin + right_bytes;
              if (left_begin < right_end && right_begin < left_end)
                throw std::invalid_argument("shared core banks alias");
            }
          }
    }
    std::mutex mutex;
    const std::size_t count;
    std::vector<Bank> banks;
  };

public:
  struct Identity {
    std::size_t index = 0;
    std::uint64_t generation = 0;
    bool operator==(const Identity &) const = default;
  };

  class Lease {
  public:
    Lease() noexcept = default;
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    Lease(Lease &&other) noexcept
        : state_(std::move(other.state_)), identity_(other.identity_) {
      other.identity_ = {};
    }
    Lease &operator=(Lease &&other) noexcept {
      if (this != &other) {
        release();
        state_ = std::move(other.state_);
        identity_ = other.identity_;
        other.identity_ = {};
      }
      return *this;
    }
    ~Lease() { release(); }

    explicit operator bool() const noexcept { return static_cast<bool>(state_); }
    Identity identity() const {
      if (!state_)
        throw std::logic_error("shared core bank lease is absent");
      return identity_;
    }
    const Resources &resources() const {
      if (!state_)
        throw std::logic_error("shared core bank lease is absent");
      return state_->banks[identity_.index].resources;
    }
    const TensorHandle &resource(Role role) const {
      return resources().at(static_cast<std::size_t>(role));
    }
    void mark_submitted() {
      if (!state_)
        throw std::logic_error("shared core bank lease is absent");
      std::lock_guard lock(state_->mutex);
      auto &bank = state_->banks[identity_.index];
      if (!bank.claimed || bank.generation != identity_.generation ||
          bank.submitted)
        throw std::logic_error("shared core bank submission is stale");
      bank.submitted = true;
    }
    void mark_gpu_complete() {
      if (!state_)
        throw std::logic_error("shared core bank lease is absent");
      std::lock_guard lock(state_->mutex);
      auto &bank = state_->banks[identity_.index];
      if (!bank.claimed || bank.generation != identity_.generation ||
          !bank.submitted)
        throw std::logic_error("shared core bank completion is stale");
      bank.submitted = false;
    }

  private:
    friend class TransformerSharedCoreBankPool;
    Lease(std::shared_ptr<State> state, Identity identity) noexcept
        : state_(std::move(state)), identity_(identity) {}
    void release() noexcept {
      if (!state_)
        return;
      auto state = std::move(state_);
      {
        std::lock_guard lock(state->mutex);
        auto &bank = state->banks[identity_.index];
        if (!bank.claimed || bank.generation != identity_.generation ||
            bank.submitted)
          process_fatal_invariant("shared core bank lease");
        bank.claimed = false;
      }
      identity_ = {};
    }
    std::shared_ptr<State> state_;
    Identity identity_;
  };

  explicit TransformerSharedCoreBankPool(std::size_t count)
      : state_(std::make_shared<State>(count)) {}
  explicit TransformerSharedCoreBankPool(
      std::span<const Resources> resources)
      : state_(std::make_shared<State>(resources)) {}

  std::size_t bank_count() const noexcept { return state_->count; }

  const Resources &resources(std::size_t index) const {
    if (index >= state_->count)
      throw std::out_of_range("shared core bank index exceeds its inventory");
    return state_->banks[index].resources;
  }

  bool has_free_bank() const noexcept {
    std::lock_guard lock(state_->mutex);
    for (std::size_t index = 0; index < state_->count; ++index)
      if (!state_->banks[index].claimed)
        return true;
    return false;
  }

  std::optional<Lease> try_acquire() {
    std::lock_guard lock(state_->mutex);
    for (std::size_t index = 0; index < state_->count; ++index) {
      auto &bank = state_->banks[index];
      if (bank.claimed)
        continue;
      if (bank.generation == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("shared core bank generation exhausted");
      bank.claimed = true;
      return Lease(state_, {index, ++bank.generation});
    }
    return std::nullopt;
  }

  bool is_current(Identity identity) const noexcept {
    std::lock_guard lock(state_->mutex);
    return identity.index < state_->count && identity.generation != 0 &&
           state_->banks[identity.index].claimed &&
           state_->banks[identity.index].generation == identity.generation;
  }

private:
  std::shared_ptr<State> state_;
};

} // namespace vulformer
