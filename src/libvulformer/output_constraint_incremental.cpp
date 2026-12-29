#include "output_constraint_incremental.hpp"
#include "core/checked/checked.hpp"
#include "core/native_status.hpp"
#include <algorithm>
#include <array>
#include <limits>
#include <vulformer/output_constraint.hpp>

namespace vulformer::constraints {
namespace {

using Id = uint32_t;
using Kind = GrammarProgram::Kind;
constexpr auto no_id = std::numeric_limits<Id>::max();
constexpr auto first_encoding = no_id;
// Private work item used inside nullable repetition. It can leave the
// configuration once its body consumes a byte. Empty repetitions are removed.
constexpr auto nonempty_guard = no_id;
constexpr auto guarded_root = no_id - 1;

[[noreturn]] void capacity(const char *message) {
  throw output_constraint_error(make_native_status(
      VULFORMER_STATUS_CAPACITY_EXCEEDED, message));
}

std::size_t checked_size(uint64_t value) {
  const auto result = checked::try_narrow<std::size_t>(value);
  if (!result)
    capacity("incremental grammar storage is not representable");
  return result.value();
}

uint64_t add_bytes(uint64_t left, uint64_t right) {
  const auto sum = checked::try_add(left, right);
  if (!sum)
    capacity("incremental grammar storage is not representable");
  return sum.value();
}

struct Frame {
  Id node = 0;
  Id tail = 0;
  uint32_t first = 0;
  uint32_t second = 0;
  bool operator==(const Frame &) const = default;
};

std::size_t hash_frame(const Frame &value) noexcept {
  auto hash = std::hash<Id>{}(value.node);
  const auto mix = [&](std::size_t next) {
    hash ^= next + (hash << 6) + (hash >> 2);
  };
  mix(value.tail);
  mix(value.first);
  mix(value.second);
  return hash;
}

class Configurations final {
public:
  explicit Configurations(uint32_t budget)
      : budget_(budget), slots_(table_size(budget)), seen_(frame_count(budget)) {
    frames_.reserve(frame_count(budget));
    occupied_.reserve(budget);
    roots.reserve(frame_count(budget));
    reset();
  }

  void reset() noexcept {
    for (const auto slot : occupied_)
      slots_[slot] = 0;
    occupied_.clear();
    frames_.clear();
    frames_.emplace_back();
    remaining_work_ = budget_;
    roots.clear();
    seen_[0] = false;
  }

  Id push(Frame value) {
    const auto mask = slots_.size() - 1;
    auto slot = hash_frame(value) & mask;
    for (;;) {
      if (!remaining_work_)
        capacity("incremental grammar transition work exhausted");
      --remaining_work_;
      const auto existing = slots_[slot];
      if (!existing)
        break;
      if (frames_[existing] == value)
        return existing;
      slot = (slot + 1) & mask;
    }
    if (frames_.size() > budget_)
      capacity("incremental grammar transition budget exhausted");
    const auto id = static_cast<Id>(frames_.size());
    frames_.push_back(value);
    slots_[slot] = id;
    occupied_.push_back(static_cast<Id>(slot));
    seen_[id] = false;
    return id;
  }

  bool mark(Id id) noexcept {
    const bool first = !seen_[id];
    seen_[id] = true;
    return first;
  }

  const Frame &frame(Id id) const noexcept { return frames_[id]; }
  std::size_t size() const noexcept { return frames_.size(); }

  static uint64_t storage_bytes(uint32_t budget) {
    return sizeof(Frame) * uint64_t(frame_count(budget)) +
           sizeof(Id) * uint64_t(table_size(budget)) +
           sizeof(Id) * (uint64_t(budget) + uint64_t(frame_count(budget))) +
           sizeof(uint8_t) * uint64_t(frame_count(budget));
  }

  static std::size_t frame_count(uint32_t budget) {
    return checked_size(uint64_t(budget) + 1);
  }

  std::vector<Id> roots;

private:
  static std::size_t table_size(uint32_t budget) {
    // Keep at least one unused slot for termination of open addressing, and
    // use at most half the table for interning live/transient configurations.
    const auto required = 2 * (uint64_t(budget) + 1);
    if (!budget || required > (uint64_t(1) << 31))
      capacity("incremental grammar work budget is not representable");
    std::size_t size = 1;
    while (size < required)
      size <<= 1;
    return size;
  }

  uint32_t budget_;
  uint32_t remaining_work_ = 0;
  std::vector<Frame> frames_;
  std::vector<Id> slots_, occupied_;
  std::vector<uint8_t> seen_;
};

bool matches(unsigned char byte, const text::utf8::EncodedScalarRange &range,
             uint32_t offset) noexcept {
  return byte >= range.lower[offset] && byte <= range.upper[offset];
}

} // namespace

class IncrementalGrammarState::Impl final {
public:
  Impl(std::shared_ptr<const GrammarProgram> program, std::size_t maximum,
       uint32_t budget)
      : program(std::move(program)), maximum(maximum), budget(budget),
        committed(budget), trial{Configurations(budget), Configurations(budget)} {
    const auto count = Configurations::frame_count(budget);
    pending.reserve(count);
    imported.reserve(count);
    import_path.reserve(count);
    const auto root = entry(committed, this->program->root, 0);
    normalize(committed, root);
  }

  bool viable() const noexcept { return !committed.roots.empty(); }

  bool complete() const noexcept {
    return std::any_of(committed.roots.begin(), committed.roots.end(),
                       [&](Id root) { return branch(committed, root).first == 0; });
  }

  bool can_extend() const {
    if (position == maximum)
      return false;
    bool guarded = false;
    for (const auto root : committed.roots) {
      const auto [stack, guards] = branch(committed, root);
      if (!stack)
        continue;
      if (!guards)
        return true;
      guarded = true;
    }
    if (guarded)
      for (unsigned value = 0; value < 256; ++value) {
        const auto byte = static_cast<char>(value);
        if (accepts({&byte, 1}, {}))
          return true;
      }
    return false;
  }

  bool accepts(std::string_view suffix, std::string_view pending_bytes) const {
    return evaluate(suffix, pending_bytes).first != nullptr;
  }

  bool commit(std::string_view suffix) {
    auto [accepted, trial_index] = evaluate(suffix, {});
    if (!accepted)
      return false;
    if (accepted != &committed) {
      std::swap(committed, trial[trial_index]);
      position += suffix.size();
    }
    return true;
  }

  void copy_to(Impl &destination) const {
    destination.committed.reset();
    destination.start_import(committed);
    for (const auto root : committed.roots) {
      const auto [stack, guards] = branch(committed, root);
      auto &target = destination.committed;
      const auto copied_stack = destination.import(target, committed, stack, false);
      const auto copied_guards = destination.import(target, committed, guards, false);
      target.roots.push_back(attach(target, copied_stack, copied_guards));
    }
    destination.position = position;
  }

  const std::shared_ptr<const GrammarProgram> program;
  const std::size_t maximum;
  const uint32_t budget;

private:
  Id entry(Configurations &target, std::size_t node, Id tail) const {
    const auto &operation = program->nodes[node];
    const bool repeat = operation.kind == Kind::Repeat;
    return target.push({static_cast<Id>(node), tail,
                        repeat ? (program->nodes[operation.children.front()].nullable
                                      ? 0 : operation.minimum) : 0,
                        repeat ? operation.maximum : first_encoding});
  }

  void start_import(const Configurations &source) const {
    imported.assign(source.size(), no_id);
    imported[0] = 0;
  }

  Id import(Configurations &target, const Configurations &source, Id id,
            bool consumed_byte) const {
    import_path.clear();
    for (auto next = id; imported[next] == no_id;
         next = source.frame(next).tail)
      import_path.push_back(next);
    for (auto next = import_path.rbegin(); next != import_path.rend(); ++next) {
      auto value = source.frame(*next);
      value.tail = imported[value.tail];
      // A nullable repetition's guard is satisfied when any byte in its
      // body has been consumed. Cloning keeps the guard at the same position.
      imported[*next] = consumed_byte && value.node == nonempty_guard
          ? value.tail : target.push(value);
    }
    return imported[id];
  }

  static std::pair<Id, Id> branch(const Configurations &source, Id root) noexcept {
    const auto &value = source.frame(root);
    if (value.node == guarded_root)
      return {value.first, value.tail};
    return {root, 0};
  }

  static Id attach(Configurations &state, Id stack, Id guards) {
    return guards ? state.push({guarded_root, guards, stack}) : stack;
  }

  void enqueue(Configurations &state, Id stack, Id guards) const {
    const auto root = attach(state, stack, guards);
    if (state.mark(root))
      pending.push_back(root);
  }

  // Convert every reachable epsilon path into a consuming terminal or a
  // complete parse. Each interned configuration is processed once per byte.
  void normalize(Configurations &state, Id root,
                 Id initial_guards = 0) const {
    // A prior rejected query may have exhausted scratch during expansion.
    // Discard its pending work before using IDs from the current arena.
    pending.clear();
    enqueue(state, root, initial_guards);
    while (!pending.empty()) {
      const auto next = pending.back();
      pending.pop_back();
      const auto [stack, guards] = branch(state, next);
      if (!stack) {
        state.roots.push_back(next);
        continue;
      }
      const auto frame = state.frame(stack);
      if (frame.node == nonempty_guard)
        continue;
      const auto &operation = program->nodes[frame.node];
      switch (operation.kind) {
      case Kind::Never:
        break;
      case Kind::Empty:
        enqueue(state, frame.tail, guards);
        break;
      case Kind::Reference:
        enqueue(state, entry(state, operation.reference, frame.tail), guards);
        break;
      case Kind::Sequence: {
        auto child = frame.tail;
        for (auto it = operation.children.rbegin(); it != operation.children.rend(); ++it)
          child = entry(state, *it, child);
        enqueue(state, child, guards);
        break;
      }
      case Kind::Alternative:
        for (const auto child : operation.children)
          enqueue(state, entry(state, child, frame.tail), guards);
        break;
      case Kind::Repeat: {
        if (frame.first == 0)
          enqueue(state, frame.tail, guards);
        if (frame.second == 0)
          break;
        auto continuation = frame;
        if (continuation.first)
          --continuation.first;
        if (continuation.second != no_id)
          --continuation.second;
        auto tail = state.push(continuation);
        if (program->nodes[operation.children.front()].nullable)
          tail = state.push({nonempty_guard, tail});
        enqueue(state, entry(state, operation.children.front(), tail), guards);
        break;
      }
      case Kind::Terminal:
        state.roots.push_back(next);
        break;
      }
    }
  }

  Id advance_guards(const Configurations &from, Configurations &to,
                    Id guards, unsigned char byte) const {
    import_path.clear();
    for (auto id = guards; id; id = from.frame(id).tail) {
      const auto &guard = from.frame(id);
      const auto &delimiter = program->nodes[guard.node].excluded_delimiters[guard.first];
      if (static_cast<unsigned char>(delimiter[guard.second]) != byte)
        continue;
      if (guard.second + 1 == delimiter.size())
        return no_id;
      import_path.push_back(id);
    }
    Id remaining = 0;
    for (auto it = import_path.rbegin(); it != import_path.rend(); ++it) {
      auto guard = from.frame(*it);
      ++guard.second;
      guard.tail = remaining;
      remaining = to.push(guard);
    }
    return remaining;
  }

  Id start_guards(Configurations &state, Id guards, const Frame &frame,
                  unsigned char byte) const {
    if (frame.first != 0)
      return guards;
    const auto &excluded = program->nodes[frame.node].excluded_delimiters;
    for (uint32_t i = 0; i < excluded.size(); ++i) {
      const auto &delimiter = excluded[i];
      if (static_cast<unsigned char>(delimiter.front()) != byte)
        continue;
      if (delimiter.size() == 1)
        return no_id;
      // A delimiter frame stores the terminal, delimiter index and number
      // of matched bytes. Only the guard stack interprets this layout.
      guards = state.push({frame.node, guards, i, 1});
    }
    return guards;
  }

  void advance(const Configurations &from, Configurations &to,
               unsigned char byte) const {
    to.reset();
    start_import(from);
    for (const auto root : from.roots) {
      const auto [stack, previous_guards] = branch(from, root);
      if (!stack)
        continue;
      auto frame = from.frame(stack);
      auto guards = advance_guards(from, to, previous_guards, byte);
      if (guards == no_id)
        continue;
      guards = start_guards(to, guards, frame, byte);
      if (guards == no_id)
        continue;
      const auto &terminal = program->nodes[frame.node];
      if (!terminal.literal.empty()) {
        if (byte != static_cast<unsigned char>(terminal.literal[frame.first]))
          continue;
        frame.tail = import(to, from, frame.tail, true);
        ++frame.first;
        normalize(to, frame.first == terminal.literal.size()
                              ? frame.tail : to.push(frame), guards);
        continue;
      }
      const auto emit = [&](uint32_t encoding) {
        const auto &range = terminal.scalar_ranges[encoding];
        if (!matches(byte, range, frame.first))
          return;
        auto consumed = frame;
        consumed.tail = import(to, from, frame.tail, true);
        consumed.second = encoding;
        ++consumed.first;
        normalize(to, consumed.first == range.size
                              ? consumed.tail : to.push(consumed), guards);
      };
      if (frame.second != first_encoding) {
        emit(frame.second);
      } else {
        for (uint32_t i = 0; i < terminal.scalar_ranges.size(); ++i)
          emit(i);
      }
    }
  }

  std::pair<const Configurations *, unsigned>
  evaluate(std::string_view suffix, std::string_view pending_bytes) const {
    if (suffix.size() > maximum - position ||
        pending_bytes.size() > maximum - position - suffix.size())
      return {};
    const auto *active = &committed;
    unsigned next = 0;
    for (const auto bytes : {suffix, pending_bytes}) {
      for (unsigned char byte : bytes) {
        advance(*active, trial[next], byte);
        active = &trial[next];
        next ^= 1;
        if (active->roots.empty())
          return {};
      }
    }
    return active->roots.empty()
               ? std::pair<const Configurations *, unsigned>{}
               : std::pair<const Configurations *, unsigned>{active, next ^ 1};
  }

  std::size_t position = 0;
  Configurations committed;
  mutable std::array<Configurations, 2> trial;
  mutable std::vector<Id> pending, imported, import_path;
};

IncrementalGrammarState::IncrementalGrammarState(
    std::shared_ptr<const GrammarProgram> program,
    std::size_t maximum_output_bytes, uint32_t transition_budget) {
  if (!program || program->nodes.empty())
    throw output_constraint_error({VULFORMER_STATUS_INVALID_ARGUMENT,
                                   "incremental grammar has no program"});
  impl_ = std::make_unique<Impl>(std::move(program), maximum_output_bytes,
                                 transition_budget);
}

IncrementalGrammarState::~IncrementalGrammarState() = default;

bool IncrementalGrammarState::viable() const noexcept { return impl_->viable(); }
bool IncrementalGrammarState::complete() const noexcept { return impl_->complete(); }
bool IncrementalGrammarState::can_extend() const { return impl_->can_extend(); }

bool IncrementalGrammarState::accepts(std::string_view suffix,
                                     std::string_view pending) const {
  return impl_->accepts(suffix, pending);
}

bool IncrementalGrammarState::commit(std::string_view suffix) {
  return impl_->commit(suffix);
}

std::unique_ptr<IncrementalGrammarState> IncrementalGrammarState::clone() const {
  auto result = std::make_unique<IncrementalGrammarState>(
      impl_->program, impl_->maximum, impl_->budget);
  impl_->copy_to(*result->impl_);
  return result;
}

uint64_t IncrementalGrammarState::state_bytes(uint32_t budget) {
  return sizeof(IncrementalGrammarState) + sizeof(Impl) +
         Configurations::storage_bytes(budget);
}

uint64_t IncrementalGrammarState::scratch_bytes(uint32_t budget) {
  return 2 * Configurations::storage_bytes(budget) +
         3 * sizeof(Id) * uint64_t(Configurations::frame_count(budget));
}

uint64_t IncrementalGrammarState::definition_bytes(const GrammarProgram &program) {
  auto size = sizeof(program) + uint64_t(program.nodes.capacity()) *
                                  sizeof(GrammarProgram::Node);
  for (const auto &node : program.nodes) {
    size = add_bytes(size, node.literal.capacity() + 1);
    size = add_bytes(size, uint64_t(node.children.capacity()) * sizeof(std::size_t));
    size = add_bytes(size, uint64_t(node.scalar_ranges.capacity()) *
                               sizeof(text::utf8::EncodedScalarRange));
    size = add_bytes(size, uint64_t(node.excluded_delimiters.capacity()) *
                               sizeof(std::string));
    for (const auto &delimiter : node.excluded_delimiters)
      size = add_bytes(size, delimiter.capacity() + 1);
  }
  return size;
}

} // namespace vulformer::constraints
