#include "format/gguf/gguf_document_set.hpp"

#include "io/file/file_io.hpp"

#include <cstdint>
#include <stdexcept>

namespace vulformer::gguf {
namespace {

Document map_document(const std::filesystem::path &path, const DocumentSet::Open &open) {
  const auto file = open ? open(path) :
      std::make_shared<const file_io::ReadOnlyMappedFile>(path, "GGUF shard");
  const auto range = bytes::try_byte_range(0, file->bytes().size());
  if (!range)
    throw std::invalid_argument("GGUF shard exceeds addressable size");
  const auto view = bytes::try_immutable_byte_view(file, file->bytes(), range.value());
  if (!view)
    throw std::invalid_argument("Invalid GGUF shard mapping");
  Document document;
  if (!document.load(view.value(), path.string()))
    throw std::invalid_argument("Cannot load GGUF shard");
  return document;
}

constexpr std::int64_t kLargestShardNumber = 99999;

std::string shard_number(std::int64_t number) {
  auto value = std::to_string(number);
  value.insert(0, 5 - value.size(), '0');
  return value;
}

} // namespace

DocumentSet::DocumentSet(const std::filesystem::path &first_file, const Open &open) {
  shards_.push_back(map_document(first_file, open));
  const auto &first = shards_.front();
  const auto count = first.get_metadata().contains("split.count")
      ? first.get_int("split.count", -1) : 1;
  const auto total = first.get_int("split.tensors.count", -1);
  const auto ordinal = first.get_metadata().contains("split.no")
      ? first.get_int("split.no", -1) : 0;
  if (count < 1 || count > kLargestShardNumber || ordinal != 0)
    throw std::invalid_argument("Expected the first GGUF shard and a valid split count");
  if (count > 1) {
    const auto *architecture = first.get_metadata_value<std::string>("general.architecture");
    const auto name = first_file.filename().string();
    const auto suffix = "-of-" + shard_number(count) + ".gguf";
    const auto first_suffix = "-" + shard_number(1) + suffix;
    if (!architecture || architecture->empty() || total <= 0 || !name.ends_with(first_suffix))
      throw std::invalid_argument("Invalid GGUF split metadata or first shard name");
    const auto prefix = name.substr(0, name.size() - first_suffix.size());
    const std::string model_architecture = *architecture;
    shards_.reserve(static_cast<std::size_t>(count));
    for (std::int64_t index = 1; index < count; ++index) {
      auto next = map_document(first_file.parent_path() /
                               (prefix + "-" + shard_number(index + 1) + suffix), open);
      const auto *type = next.get_metadata_value<std::string>("general.architecture");
      if ((type && *type != model_architecture) || next.get_int("split.no", -1) != index ||
          next.get_int("split.count", -1) != count ||
          next.get_int("split.tensors.count", -1) != total)
        throw std::invalid_argument("GGUF shard metadata differs from its split set");
      shards_.push_back(std::move(next));
    }
  }
  for (std::size_t shard = 0; shard < shards_.size(); ++shard)
    for (const auto &[name, info] : shards_[shard].get_tensors())
      if (!tensor_shards_.emplace(name, shard).second)
        throw std::invalid_argument("Duplicate GGUF tensor across shards: " + name);
  if (count > 1 && tensor_shards_.size() != static_cast<std::uint64_t>(total))
    throw std::invalid_argument("GGUF split tensor total differs from its inventory");
}

std::optional<DocumentSet::Tensor> DocumentSet::find_tensor(std::string_view name) const {
  const auto entry = tensor_shards_.find(name);
  if (entry == tensor_shards_.end())
    return std::nullopt;
  const auto &shard = shards_[entry->second];
  const auto &info = shard.get_tensors().at(entry->first);
  return Tensor{info, shard.retained_tensor_view(info)};
}

} // namespace vulformer::gguf
