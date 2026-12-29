#pragma once

#include "physical_attention_bridge_layout.hpp"
#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vulformer {

// Tracks exact-fence ownership from reusable-bank claim through final drain.
enum class PhysicalAttentionBridgeBankState {
  Free,
  PreProducing,
  D2HPending,
  CpuAttention,
  H2DPending,
  PostConsuming,
  RetainedProgram,
};

// Supplies immutable logical identity and positions for one physical member.
struct PhysicalAttentionBridgeMemberSpec {
  std::uint64_t request = 0;
  std::uint64_t request_epoch = 0;
  std::uint64_t unit = 0;
  std::size_t layer = 0;
  std::span<const int> positions;
};

// Prevents a reused bank index from accepting an earlier completion.
struct PhysicalAttentionBridgeBankToken {
  std::size_t bank = 0;
  std::uint64_t generation = 0;

  bool is_valid() const noexcept { return generation != 0; }
  bool
  operator==(const PhysicalAttentionBridgeBankToken &) const noexcept = default;
};

// Retains one member's fixed row interval and exact logical generation.
struct PhysicalAttentionBridgeMemberToken {
  PhysicalAttentionBridgeBankToken bank;
  std::size_t member = 0;
  std::uint64_t request = 0;
  std::uint64_t request_epoch = 0;
  std::uint64_t unit = 0;
  std::size_t layer = 0;
  std::size_t row_begin = 0;
  std::size_t row_count = 0;
  int first_position = -1;

  bool is_valid() const noexcept {
    return bank.is_valid() && request != 0 && request_epoch != 0 &&
           row_count != 0;
  }
};

// Exposes bounded lifecycle evidence without publishing mutable pool state.
struct PhysicalAttentionBridgeBankSnapshot {
  PhysicalAttentionBridgeBankToken token;
  PhysicalAttentionBridgeBankState state =
      PhysicalAttentionBridgeBankState::Free;
  PhysicalAttentionBridgeLayout layout;
  std::size_t members = 0;
  std::size_t cpu_settled_members = 0;
  std::size_t surviving_members = 0;
  std::size_t released_members = 0;
  std::uint64_t device_storage_identity = 0;
  std::uint64_t staging_storage_identity = 0;
};

class PhysicalAttentionBridgeCohortPool;
class PhysicalAttentionBridgeCohortAuthority;
class PhysicalAttentionBridgeProgramLease;

// Local bank ownership for the physical attention bridge.
// The caller serializes all calls and covering retirement; no wait, placement
// decision or device allocation occurs here. Backing owners keep appended
// leaf inventories alive and unaliased until removed. Requested programs use
// available appended banks first; indexed cohorts keep their original banks.
// A local claim scans B banks, O(B), without allocating on its valid path;
// release validates one token, O(1). Construction allocates O(B*M + B*R)
// metadata for M member slots and R rows per bank before the caller publishes
// this owner.
class PhysicalAttentionBridgeBankInventory {
public:
  class ProgramLease {
  public:
    ProgramLease() noexcept = default;
    ProgramLease(const ProgramLease &) = delete;
    ProgramLease &operator=(const ProgramLease &) = delete;
    ProgramLease(ProgramLease &&other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          token_(std::exchange(other.token_, {})) {}
    ProgramLease &operator=(ProgramLease &&other) noexcept {
      if (this != &other) {
        reset();
        owner_ = std::exchange(other.owner_, nullptr);
        token_ = std::exchange(other.token_, {});
      }
      return *this;
    }
    ~ProgramLease() { reset(); }
    explicit operator bool() const noexcept { return owner_ != nullptr; }
    PhysicalAttentionBridgeBankToken token() const noexcept {
      if (!owner_)
        physical_attention_bridge_detail::bridge_invariant_fault();
      return token_;
    }
    const PhysicalAttentionBridgeBankInventory &inventory() const noexcept {
      if (!owner_)
        physical_attention_bridge_detail::bridge_invariant_fault();
      return *owner_;
    }
    void reset() noexcept {
      if (auto *owner = std::exchange(owner_, nullptr))
        owner->release_bank(token_,
                            PhysicalAttentionBridgeBankState::RetainedProgram);
      token_ = {};
    }

  private:
    friend class PhysicalAttentionBridgeBankInventory;
    ProgramLease(PhysicalAttentionBridgeBankInventory &owner,
                 PhysicalAttentionBridgeBankToken token) noexcept
        : owner_(&owner), token_(token) {}
    PhysicalAttentionBridgeBankInventory *owner_ = nullptr;
    PhysicalAttentionBridgeBankToken token_;
  };

  PhysicalAttentionBridgeBankInventory(
      PhysicalAttentionBridgePoolGeometry geometry,
      PhysicalAttentionBridgePoolLimits limits) {
    configure(geometry, limits);
    allocate_metadata();
  }
  PhysicalAttentionBridgeBankInventory(
      const PhysicalAttentionBridgeBankInventory &) = delete;
  PhysicalAttentionBridgeBankInventory &
  operator=(const PhysicalAttentionBridgeBankInventory &) = delete;
  ~PhysicalAttentionBridgeBankInventory() {
    if (live)
      physical_attention_bridge_detail::bridge_invariant_fault();
  }
  std::optional<ProgramLease>
  try_acquire_program(PhysicalAttentionBridgeWidths widths, std::size_t rows) {
    // O(S+B) under caller serialization: inspect S appended leaves before
    // scanning B original banks, preserving indexed cohort capacity.
    for (auto *segment : program_segments_)
      if (segment->live_banks() < segment->capacity()) {
        auto lease = segment->try_acquire_program(widths, rows);
        program_high_water_ =
            std::max(program_high_water_, program_capacity_in_use());
        return lease;
      }
    const auto token = try_acquire_bank(
        widths, rows, PhysicalAttentionBridgeBankState::RetainedProgram);
    if (!token)
      return std::nullopt;
    return ProgramLease(*this, *token);
  }
  bool is_unused_program_segment() const noexcept {
    return !live && program_segments_.empty();
  }
  void prepare_program_segment_append(
      const PhysicalAttentionBridgeBankInventory &segment) {
    using physical_attention_bridge_detail::checked_add;
    if (&segment == this ||
        std::find(program_segments_.begin(), program_segments_.end(),
                  &segment) != program_segments_.end())
      throw std::invalid_argument(
          "bridge program segment aliases an existing owner");
    if (!segment.is_unused_program_segment())
      throw std::invalid_argument("bridge program segment is not unused");
    const auto &left = geometry, &right = segment.geometry;
    const auto a = left.maximum_widths(), b = right.maximum_widths();
    if (left.maximum_rows_per_cohort != right.maximum_rows_per_cohort ||
        left.semantic_alignment_bytes != right.semantic_alignment_bytes ||
        left.row_stride_alignment_bytes != right.row_stride_alignment_bytes ||
        left.share_query_context_staging_rows !=
            right.share_query_context_staging_rows ||
        left.activation_dtype != right.activation_dtype || a.query != b.query ||
        a.key != b.key || a.value != b.value || a.context != b.context)
      throw std::invalid_argument("bridge program segment layout differs");
    (void)checked_add(program_capacity(), segment.capacity(),
                      "bridge program capacity overflows");
    program_segments_.reserve(
        checked_add(program_segments_.size(), std::size_t{1},
                    "bridge program segment inventory overflows"));
  }
  // The backing owner keeps this leaf alive until exact tail retirement.
  // Preparation reserves metadata; adoption cannot move a live bank owner.
  void append_program_segment(PhysicalAttentionBridgeBankInventory &segment) {
    prepare_program_segment_append(segment);
    program_segments_.push_back(&segment);
  }
  bool can_remove_last_program_segment() const noexcept {
    return !program_segments_.empty() &&
           !program_segments_.back()->live_banks();
  }
  PhysicalAttentionBridgeBankInventory &remove_last_program_segment() {
    if (!can_remove_last_program_segment())
      throw std::logic_error("bridge program tail still owns readers");
    auto *segment = program_segments_.back();
    program_segments_.pop_back();
    return *segment;
  }
  std::size_t program_capacity() const noexcept {
    auto count = capacity();
    for (const auto *segment : program_segments_)
      count += segment->capacity();
    return count;
  }
  std::size_t program_capacity_in_use() const noexcept {
    auto count = live_banks();
    for (const auto *segment : program_segments_)
      count += segment->live_banks();
    return count;
  }
  std::size_t program_high_water_banks() const noexcept {
    return program_high_water_;
  }
  std::size_t capacity() const noexcept { return banks.size(); }
  std::size_t live_banks() const noexcept { return live; }
  std::size_t high_water_banks() const noexcept { return high_water; }
  std::size_t capacity_waits() const noexcept { return waits; }
  std::size_t
  state_count(PhysicalAttentionBridgeBankState state) const noexcept {
    return static_cast<std::size_t>(
        std::count_if(banks.begin(), banks.end(), [state](const auto &bank) {
          return bank.state == state;
        }));
  }
  bool contains(PhysicalAttentionBridgeBankToken token) const noexcept {
    return token.is_valid() && token.bank < banks.size() &&
           banks[token.bank].generation == token.generation &&
           banks[token.bank].state != PhysicalAttentionBridgeBankState::Free;
  }

protected:
  // Native backing configures this same metadata at its original constructor
  // boundaries: validate layout before GPU allocation, row records afterward.
  PhysicalAttentionBridgeBankInventory() = default;

private:
  friend class PhysicalAttentionBridgeCohortPool;
  friend class PhysicalAttentionBridgeCohortAuthority;
  friend class PhysicalAttentionBridgeProgramLease;
  struct Member {
    PhysicalAttentionBridgeMemberToken token;
    bool cpu_settled = false;
    bool survives_attention = false;
    bool h2d_pending = false;
    bool post_consuming = false;
    bool released = false;
  };

  struct Bank {
    std::uint64_t generation = 0;
    PhysicalAttentionBridgeBankState state =
        PhysicalAttentionBridgeBankState::Free;
    PhysicalAttentionBridgeLayout layout;
    PhysicalAttentionBridgeLayout staging_layout;
    std::vector<Member> members;
    std::vector<PhysicalAttentionBridgeMemberToken> public_members;
    std::size_t byte_base = 0;
    std::size_t staging_byte_base = 0;
    std::size_t row_base = 0;
    std::size_t member_count = 0;
    std::size_t row_count = 0;
    std::size_t cpu_settled_members = 0;
    std::size_t surviving_members = 0;
    std::size_t released_members = 0;
  };

  PhysicalAttentionBridgePoolGeometry geometry;
  PhysicalAttentionBridgePoolLimits limits;
  PhysicalAttentionBridgeLayout maximum_layout;
  std::size_t bank_stride = 0;
  std::vector<Bank> banks;
  std::vector<int> positions;
  std::size_t live = 0, high_water = 0, waits = 0;
  std::vector<PhysicalAttentionBridgeBankInventory *> program_segments_;
  std::size_t program_high_water_ = 0;

  PhysicalAttentionBridgePoolLimits
  configure(PhysicalAttentionBridgePoolGeometry geometry,
            PhysicalAttentionBridgePoolLimits limits) {
    const auto required = plan_physical_attention_bridge_pool(geometry);
    if (limits.banks < required.banks ||
        limits.member_entries < required.member_entries ||
        limits.row_entries < required.row_entries ||
        limits.device_bytes < required.device_bytes ||
        limits.staging_bytes < required.staging_bytes)
      throw std::length_error(
          "physical attention bridge capacity is one-short");
    this->geometry = geometry;
    this->limits = required;
    maximum_layout = plan_physical_attention_bridge_layout(
        geometry.maximum_rows_per_cohort, geometry.maximum_widths(),
        geometry.semantic_alignment_bytes, geometry.activation_dtype);
    bank_stride = physical_attention_bridge_detail::align_up(
        maximum_layout.total_bytes, geometry.semantic_alignment_bytes);
    return required;
  }
  void allocate_metadata() {
    using physical_attention_bridge_detail::checked_multiply;
    banks.resize(limits.banks);
    positions.resize(limits.row_entries);
    const auto staging_stride = limits.staging_bytes / limits.banks;
    for (std::size_t index = 0; index < banks.size(); ++index) {
      auto &bank = banks[index];
      bank.byte_base =
          checked_multiply(index, bank_stride,
                           "physical attention bridge bank offset overflows");
      bank.staging_byte_base = checked_multiply(
          index, staging_stride,
          "physical attention staging bank offset overflows");
      bank.row_base = checked_multiply(
          index, geometry.maximum_rows_per_cohort,
          "physical attention bridge position offset overflows");
      bank.members.resize(geometry.maximum_members_per_cohort);
      bank.public_members.resize(geometry.maximum_members_per_cohort);
    }
  }
  std::optional<PhysicalAttentionBridgeBankToken>
  try_acquire_bank(PhysicalAttentionBridgeWidths widths, std::size_t rows,
                   PhysicalAttentionBridgeBankState state) {
    using namespace physical_attention_bridge_detail;
    if (!rows || rows > geometry.maximum_rows_per_cohort)
      throw std::invalid_argument("invalid physical attention bridge rows");
    const auto maximum = geometry.maximum_widths();
    if (widths.query > maximum.query || widths.key > maximum.key ||
        widths.value > maximum.value || widths.context > maximum.context)
      throw std::length_error(
          "physical attention bridge geometry exceeds pool: requested=" +
          std::to_string(widths.query) + "/" + std::to_string(widths.key) +
          "/" + std::to_string(widths.value) + "/" +
          std::to_string(widths.context) +
          " maximum=" + std::to_string(maximum.query) + "/" +
          std::to_string(maximum.key) + "/" + std::to_string(maximum.value) +
          "/" + std::to_string(maximum.context));
    const auto local_layout = plan_physical_attention_bridge_layout(
        rows, widths, geometry.semantic_alignment_bytes,
        geometry.activation_dtype);
    const auto staging_layout = plan_staging_layout(
        local_layout, geometry.share_query_context_staging_rows);
    auto found = std::find_if(banks.begin(), banks.end(), [](const auto &bank) {
      return bank.state == PhysicalAttentionBridgeBankState::Free;
    });
    if (found == banks.end()) {
      ++waits;
      return std::nullopt;
    }
    if (found->generation == std::numeric_limits<std::uint64_t>::max())
      throw std::length_error("physical attention bridge generation exhausted");
    ++found->generation;
    found->state = state;
    const auto bank_index = static_cast<std::size_t>(found - banks.begin());
    const auto place_layout = [&](PhysicalAttentionBridgeLayout layout,
                                  std::size_t base) {
      for (auto *slice :
           {&layout.query, &layout.key, &layout.value, &layout.context})
        slice->offset_bytes = checked_add(
            base, slice->offset_bytes,
            "physical attention bridge bank offset overflows");
      return layout;
    };
    found->layout = place_layout(local_layout, found->byte_base);
    found->staging_layout = place_layout(staging_layout, found->staging_byte_base);
    found->member_count = 0;
    found->row_count = rows;
    found->cpu_settled_members = 0;
    found->surviving_members = 0;
    found->released_members = 0;
    const PhysicalAttentionBridgeBankToken bank_token{bank_index,
                                                      found->generation};
    ++live;
    high_water = std::max(high_water, live);
    program_high_water_ =
        std::max(program_high_water_, program_capacity_in_use());
    return bank_token;
  }
  Bank &bank(PhysicalAttentionBridgeBankToken token) noexcept {
    if (!contains(token))
      physical_attention_bridge_detail::bridge_invariant_fault();
    return banks[token.bank];
  }

  const Bank &bank(PhysicalAttentionBridgeBankToken token) const noexcept {
    return const_cast<PhysicalAttentionBridgeBankInventory *>(this)->bank(
        token);
  }

  void release_bank(PhysicalAttentionBridgeBankToken token,
                    PhysicalAttentionBridgeBankState expected) noexcept {
    auto &selected = bank(token);
    if (selected.state != expected || !live)
      physical_attention_bridge_detail::bridge_invariant_fault();
    selected.state = PhysicalAttentionBridgeBankState::Free;
    selected.layout = {};
    selected.staging_layout = {};
    selected.member_count = 0;
    selected.row_count = 0;
    selected.cpu_settled_members = 0;
    selected.surviving_members = 0;
    selected.released_members = 0;
    --live;
  }

  // Resolves one exact fixed-row member within its still-live generation.
  Member &member(const PhysicalAttentionBridgeMemberToken &token) noexcept {
    auto &owner = bank(token.bank);
    if (token.member >= owner.member_count)
      physical_attention_bridge_detail::bridge_invariant_fault();
    auto &result = owner.members[token.member];
    const auto &expected = result.token;
    if (expected.request != token.request ||
        expected.request_epoch != token.request_epoch ||
        expected.unit != token.unit || expected.layer != token.layer ||
        expected.row_begin != token.row_begin ||
        expected.row_count != token.row_count)
      physical_attention_bridge_detail::bridge_invariant_fault();
    return result;
  }
};

} // namespace vulformer
