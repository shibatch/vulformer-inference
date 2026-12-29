#include "tokenizer/common/byte_trie.hpp"
#include "core/checked/checked.hpp"
#include <algorithm>
#include <stdexcept>

namespace vulformer::tokenizer::common {

ByteTrie::ByteTrie(std::span<const Entry> entries) {
  // Bound actual node indices, not the sum of input lengths: shared and
  // duplicate prefixes can be much smaller than that pessimistic upper bound.
  if (entries.size() >= absent)
    throw std::length_error("byte trie exceeds its 32-bit label index");
  for (const auto &entry : entries)
    maximum_key_bytes_ = std::max(maximum_key_bytes_, entry.bytes.size());
  nodes_.reserve(entries.size() + 1);
  labels_.reserve(entries.size());
  nodes_.emplace_back();
  for (const auto &entry : entries) {
    Index node = 0;
    for (unsigned char byte : entry.bytes) {
      auto child = nodes_[node].child;
      while (child != absent && nodes_[child].byte != byte)
        child = nodes_[child].sibling;
      if (child == absent) {
        if (nodes_.size() >= absent)
          throw std::length_error("byte trie exceeds its 32-bit node index");
        child = static_cast<Index>(nodes_.size());
        nodes_.push_back({absent, nodes_[node].child, absent, byte});
        nodes_[node].child = child;
      }
      node = child;
    }
    labels_.push_back({nodes_[node].label, entry.label});
    nodes_[node].label = static_cast<Index>(labels_.size() - 1);
  }
}

std::optional<ByteTrie::Index>
ByteTrie::advance(Index node, std::string_view bytes) const noexcept {
  for (unsigned char byte : bytes) {
    auto child = nodes_[node].child;
    while (child != absent && nodes_[child].byte != byte)
      child = nodes_[child].sibling;
    if (child == absent) return std::nullopt;
    node = child;
  }
  return node;
}
bool ByteTrie::terminal(Index node) const noexcept {
  return nodes_[node].label != absent;
}
std::uint64_t ByteTrie::heap_bytes() const {
  const auto nodes = checked::try_multiply<std::uint64_t>(nodes_.capacity(), sizeof(Node));
  const auto labels = checked::try_multiply<std::uint64_t>(labels_.capacity(), sizeof(Label));
  if (!nodes || !labels)
    throw std::length_error("byte trie storage byte count overflows");
  const auto sum = checked::try_add(nodes.value(), labels.value());
  if (!sum) throw std::length_error("byte trie storage byte count overflows");
  return sum.value();
}
} // namespace vulformer::tokenizer::common
