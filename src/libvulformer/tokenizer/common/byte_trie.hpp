#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::tokenizer::common {

// Immutable byte-prefix dictionary. Labels have caller-owned meaning (token
// IDs or language terminals); this owner never decodes UTF-8 or decides which
// canonical decoder effect a raw prefix represents. Duplicate keys keep all
// labels. Construction copies key bytes, never the borrowed Entry views.
class ByteTrie final {
public:
  using Index = std::uint32_t;
  struct Entry {
    const std::string_view bytes;
    const std::int32_t label;
  };
  explicit ByteTrie(std::span<const Entry> entries);
  std::optional<Index> advance(Index node, std::string_view bytes) const noexcept;
  bool terminal(Index node) const noexcept;
  bool has_suffix(Index node) const noexcept { return nodes_[node].child != absent; }
  std::size_t maximum_key_bytes() const noexcept { return maximum_key_bytes_; }
  std::uint64_t heap_bytes() const;

  // Caller scratch is reserved before execution. Prefix returns nullopt on
  // caller failure, false to prune this complete subtree, true to descend.
  // Terminal returns false to stop. No callback runs during construction or
  // under a lock, and traversal does not allocate or mutate the dictionary.
  template <class Prefix, class Terminal>
  bool walk(std::span<Index> stack, std::string &path, Prefix &&prefix,
            Terminal &&emit) const {
    if (stack.size() < maximum_key_bytes_ || path.capacity() < maximum_key_bytes_)
      throw std::logic_error("byte trie traversal scratch was not reserved");
    path.clear();
    const auto root = prefix(std::string_view(path));
    if (!root) return false;
    if (!*root) return true;
    if (!emit_labels(0, emit)) return false;
    Index node = nodes_[0].child;
    std::size_t depth = 0;
    while (node != absent) {
      stack[depth] = node;
      path.push_back(static_cast<char>(nodes_[node].byte));
      const auto descend = prefix(std::string_view(path));
      if (!descend) return false;
      if (*descend) {
        if (!emit_labels(node, emit)) return false;
        if (nodes_[node].child != absent) {
          ++depth;
          node = nodes_[node].child;
          continue;
        }
      }
      path.pop_back();
      while (nodes_[node].sibling == absent) {
        if (!depth) return true;
        node = stack[--depth];
        path.pop_back();
      }
      node = nodes_[node].sibling;
    }
    return true;
  }

private:
  static constexpr Index absent = std::numeric_limits<Index>::max();
  struct Node {
    Index child = absent, sibling = absent, label = absent;
    unsigned char byte = 0;
  };
  struct Label {
    Index next;
    std::int32_t value;
  };
  template <class Emit> bool emit_labels(Index node, Emit &emit) const {
    for (auto label = nodes_[node].label; label != absent; label = labels_[label].next)
      if (!emit(labels_[label].value)) return false;
    return true;
  }
  std::vector<Node> nodes_;
  std::vector<Label> labels_;
  std::size_t maximum_key_bytes_ = 0;
};
} // namespace vulformer::tokenizer::common
