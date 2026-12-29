#pragma once

#include "core/process_fatal.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace vulformer {

// Owns the generation and exclusive scratch claim for a backend's admitted
// slots. Its caller holds the backend metadata mutex for every transition;
// this owner does not acquire another lock or perform device work.
class VulkanGenerationScratchOwner {
public:
  struct Binding {
    std::size_t slot = 0;
    std::uint64_t generation = 0;
  };

  explicit VulkanGenerationScratchOwner(std::size_t capacity)
      : slots_(capacity) {
    if (!capacity)
      throw std::invalid_argument("Vulkan scratch slot capacity is zero");
  }

  static constexpr std::size_t slot_entry_bytes() noexcept {
    return sizeof(Slot);
  }
  std::size_t storage_bytes() const noexcept {
    return slots_.capacity() * sizeof(Slot);
  }

  // Starts a new exact slot lifetime before request publication.
  std::uint64_t admit(std::size_t slot) {
    if (slot >= slots_.size() || slots_[slot].occupied)
      throw std::invalid_argument("Vulkan scratch slot is not free");
    auto &entry = slots_[slot];
    if (entry.generation == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("Vulkan scratch slot generation exhausted");
    entry.occupied = true;
    return ++entry.generation;
  }

  // Retires only the generation that admission installed, after its work ends.
  void release(Binding binding) noexcept {
    if (!matches(binding) || slots_[binding.slot].sync_retained ||
        slots_[binding.slot].async_retained)
      process_fatal_invariant("Vulkan scratch slot release mismatch");
    slots_[binding.slot].occupied = false;
  }

  // CPU/provider work may finish before or after the synchronous packed-bank
  // lease. Retirement drops only its own claim; the last owner frees the slot.
  void retire_async(Binding binding) noexcept {
    if (!matches(binding) || !slots_[binding.slot].async_retained)
      process_fatal_invariant("Vulkan scratch async retirement mismatch");
    slots_[binding.slot].async_retained = false;
  }

  // Borrows exact admitted slot generations and, when needed, the one
  // preallocated packed/expert bank until synchronous execution settles.
  class Lease {
  public:
    Lease(VulkanGenerationScratchOwner &owner,
          std::span<const Binding> bindings, bool needs_scratch = true)
        : owner_(owner), bindings_(bindings), needs_scratch_(needs_scratch) {
      if (bindings_.empty() || (needs_scratch_ && owner_.scratch_leased_))
        throw std::invalid_argument("Vulkan scratch is unavailable");
      for (std::size_t i = 0; i < bindings_.size(); ++i) {
        const auto binding = bindings_[i];
        if (!owner_.matches(binding) ||
            owner_.slots_[binding.slot].sync_retained ||
            owner_.slots_[binding.slot].async_retained)
          throw std::invalid_argument("Vulkan scratch slot lease is invalid");
        for (std::size_t j = 0; j < i; ++j)
          if (bindings_[j].slot == binding.slot)
            throw std::invalid_argument("Vulkan scratch slot is duplicated");
      }
      if (needs_scratch_ && owner_.scratch_generation_ ==
                                std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("Vulkan scratch generation exhausted");
      for (const auto binding : bindings_) {
        owner_.slots_[binding.slot].sync_retained = true;
      }
      if (needs_scratch_) {
        owner_.scratch_leased_ = true;
        generation_ = ++owner_.scratch_generation_;
      }
    }

    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    ~Lease() noexcept {
      if (needs_scratch_ && (!generation_ || !owner_.scratch_leased_ ||
                             owner_.scratch_generation_ != generation_))
        process_fatal_invariant("Vulkan scratch lease retirement mismatch");
      for (const auto binding : bindings_) {
        if (!owner_.matches(binding) ||
            !owner_.slots_[binding.slot].sync_retained)
          process_fatal_invariant("Vulkan scratch slot lease lost");
        owner_.slots_[binding.slot].sync_retained = false;
      }
      if (needs_scratch_)
        owner_.scratch_leased_ = false;
    }

    // Checks a transient consumer against the exact retained slot generation.
    void require(Binding binding) const noexcept {
      for (const auto held : bindings_)
        if (held.slot == binding.slot &&
            held.generation == binding.generation && owner_.matches(binding) &&
            owner_.slots_[binding.slot].sync_retained)
          return;
      process_fatal_invariant("Vulkan scratch consumer has no slot lease");
    }

    // Transfers a pinned slot to its already-admitted asynchronous consumer;
    // the packed bank still returns at this lease's end.
    void handoff_async(Binding binding) noexcept {
      require(binding);
      if (owner_.slots_[binding.slot].async_retained)
        process_fatal_invariant("Vulkan scratch slot handed off twice");
      owner_.slots_[binding.slot].async_retained = true;
    }

    const VulkanGenerationScratchOwner *owner() const noexcept {
      return &owner_;
    }
    std::uint64_t generation() const noexcept { return generation_; }

  private:
    VulkanGenerationScratchOwner &owner_;
    std::span<const Binding> bindings_;
    bool needs_scratch_ = true;
    std::uint64_t generation_ = 0;
  };

private:
  struct Slot {
    std::uint64_t generation = 0;
    bool occupied = false;
    // The two owners may retire in either order after async handoff.
    bool sync_retained = false;
    bool async_retained = false;
  };

  bool matches(Binding binding) const noexcept {
    return binding.slot < slots_.size() && binding.generation &&
           slots_[binding.slot].occupied &&
           slots_[binding.slot].generation == binding.generation;
  }

  std::vector<Slot> slots_;
  std::uint64_t scratch_generation_ = 0;
  bool scratch_leased_ = false;
};

// Releases only backend metadata ownership during an exact leased execution
// phase, then restores it before the lease and its slot transitions retire.
class VulkanMetadataExecutionScope {
public:
  explicit VulkanMetadataExecutionScope(std::unique_lock<std::mutex> &lock)
      : lock_(lock) {
    if (!lock_.owns_lock())
      process_fatal_invariant("Vulkan metadata execution lock is absent");
    lock_.unlock();
  }
  VulkanMetadataExecutionScope(const VulkanMetadataExecutionScope &) = delete;
  VulkanMetadataExecutionScope &
  operator=(const VulkanMetadataExecutionScope &) = delete;
  ~VulkanMetadataExecutionScope() noexcept {
    try {
      lock_.lock();
    } catch (...) {
      process_fatal_invariant("Vulkan metadata execution relock failed");
    }
  }

private:
  std::unique_lock<std::mutex> &lock_;
};

// A deterministic test-only hold between real device submission and its fence
// completion. It has no production wait unless explicitly armed by a tester.
class VulkanSubmittedExecutionInterlockForTest {
public:
  void hold(std::uint64_t request, bool enabled) {
    std::lock_guard lock(mutex_);
    request_ = request;
    held_ = enabled;
    armed_.store(enabled, std::memory_order_release);
    if (enabled)
      entered_ = false;
    else
      condition_.notify_all();
  }

  bool wait_entered(std::uint64_t request) {
    std::unique_lock lock(mutex_);
    return condition_.wait_for(lock, std::chrono::seconds(30),
                               [&] { return entered_ && request_ == request; });
  }

  void before_complete(std::uint64_t request) {
    if (!armed_.load(std::memory_order_acquire))
      return;
    std::unique_lock lock(mutex_);
    if (!held_ || request_ != request)
      return;
    entered_ = true;
    condition_.notify_all();
    condition_.wait(lock, [&] { return !held_; });
  }

private:
  std::mutex mutex_;
  std::condition_variable condition_;
  std::atomic<bool> armed_{false};
  std::uint64_t request_ = 0;
  bool held_ = false;
  bool entered_ = false;
};

// Holds the exact metadata-protected member lookup for a tester; its owning
// unique_lock must refer to the backend metadata mutex before the hold begins.
class VulkanMetadataLookupInterlockForTest {
public:
  void hold(std::uint64_t request, bool enabled) {
    std::lock_guard lock(mutex_);
    request_ = request;
    held_ = enabled;
    armed_.store(enabled, std::memory_order_release);
    if (enabled)
      entered_ = false;
    else
      condition_.notify_all();
  }

  bool wait_entered(std::uint64_t request) {
    std::unique_lock lock(mutex_);
    return condition_.wait_for(lock, std::chrono::seconds(30),
                               [&] { return entered_ && request_ == request; });
  }

  void before_lookup(std::uint64_t request,
                     const std::unique_lock<std::mutex> &metadata,
                     const std::mutex &expected_mutex) {
    if (!metadata.owns_lock() || metadata.mutex() != &expected_mutex)
      process_fatal_invariant("Vulkan member lookup metadata lock is absent");
    if (!armed_.load(std::memory_order_acquire))
      return;
    std::unique_lock lock(mutex_);
    if (!held_ || request_ != request)
      return;
    entered_ = true;
    condition_.notify_all();
    condition_.wait(lock, [&] { return !held_; });
  }

private:
  std::mutex mutex_;
  std::condition_variable condition_;
  std::atomic<bool> armed_{false};
  std::uint64_t request_ = 0;
  bool held_ = false;
  bool entered_ = false;
};

} // namespace vulformer
