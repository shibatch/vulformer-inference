#include "package.hpp"

#include "core/checked/checked.hpp"
#include "core/digest/bulk_sha256.hpp"
#include "core/identity/stable_identity.hpp"
#include "core/json/json_document.hpp"
#include "format/gguf/gguf_document_set.hpp"
#include "native_model_service_internal.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>

namespace vulformer::controller {
namespace {
namespace fs = std::filesystem;

void cancelled(std::stop_token stop) {
  if (stop.stop_requested())
    throw std::runtime_error("Worker inventory stopped");
}

// Read every byte, with cancellation between chunks. Release each file's
// resident pages after hashing. There is no large-file sampling in MLS.
std::string hash_file(const file_io::ReadOnlyMappedFile &mapping,
                      std::stop_token stop) {
  const auto hash = digest::bulk_sha256(mapping.bytes(), stop);
  (void)mapping.discard_resident_pages();
  return digest::lowercase_hex(hash);
}

// Own one selection's mappings while reading metadata. Verification
// transfers those mappings to the prepared load to keep the files pinned.
class Inspector {
public:
  Inspector(fs::path path, PackageRef previous, std::stop_token stop,
            file_io::FileLock lock)
      : previous_(std::move(previous)), stop_(stop), lock_(lock) {
    package_.path = fs::absolute(path);
  }
  PackageRef inspect();
  Verified verify();

private:
  using Mapping = file_io::ReadOnlyMappedFile;
  std::shared_ptr<const Mapping> add(const std::string &role,
                                     const fs::path &path);
  bool present(const std::string &name);
  nlohmann::json config(const std::string &name);
  void gguf_files();
  void directory();
  void describe();
  PackageRef previous_;
  std::stop_token stop_;
  file_io::FileLock lock_;
  Package package_;
  std::map<std::string, std::shared_ptr<const Mapping>> files_;
};

// Cache reuse requires the same locked inode, both timestamps and size.
// Record the version before the read and verify every name again at the end.
std::shared_ptr<const Inspector::Mapping>
Inspector::add(const std::string &role, const fs::path &path) {
  cancelled(stop_);
  if (!fs::is_regular_file(path))
    throw std::invalid_argument("missing package file " +
                                path.filename().string());
  auto file = std::make_shared<const Mapping>(path, "local artifact " + role,
                                              lock_, stop_);
  const auto version = file->version();
  auto next = checked::try_add<std::uint64_t>(package_.size, version.size);
  if (!next)
    throw std::length_error("model package size is not representable");
  package_.size = next.value();
  if (!package_.files.emplace(role, Artifact{path, version, {}}).second)
    throw std::invalid_argument("duplicate package component " + role);
  files_.emplace(role, file);
  return file;
}

// Retain negative lookups as well. A new higher-priority tokenizer or single
// weights file changes the loader's choice even if no old artifact changed.
bool Inspector::present(const std::string &name) {
  const auto candidate = package_.path / name;
  if (fs::is_regular_file(candidate))
    return true;
  package_.absent.push_back(candidate);
  return false;
}

nlohmann::json Inspector::config(const std::string &name) {
  const auto bytes = add(name, package_.path / name)->bytes();
  return json::read(
      {reinterpret_cast<const char *>(bytes.data()), bytes.size()}, true);
}

void Inspector::gguf_files() {
  package_.format = "GGUF";
  const auto &path = package_.path;
  // DocumentSet owns shard naming and ordering. Retain each mapping for
  // header reads and for a possible verified load of the same bytes.
  std::size_t index = 0;
  gguf::DocumentSet documents(path, [&](const fs::path &shard) {
    return add("weights/" + std::to_string(index++), shard);
  });
  const auto &first = documents.primary();
  const auto *type =
      first.get_metadata_value<std::string>("general.architecture");
  if (!type)
    throw std::invalid_argument("missing GGUF architecture");
  package_.architecture = *type;
  if (*type == "gemma4-assistant")
    package_.role = Role::Assistant;
  else if (*type == "clip")
    package_.role = Role::Projector;
  else
    package_.layers = native_model_probe(path, &first);
  const auto quantization = first.get_int("general.file_type", -1);
  if (quantization >= 0)
    package_.quantization = "GGUF type " + std::to_string(quantization);
}

void Inspector::directory() {
  const auto &path = package_.path;
  package_.format = "Safetensors";
  if (present("model_index.json") &&
      config("model_index.json").value("_class_name", "") ==
          "ConsistencyModelPipeline") {
    package_.architecture = "consistency";
    package_.role = Role::Image;
    for (auto name : {"unet/config.json", "scheduler/scheduler_config.json",
                      "unet/diffusion_pytorch_model.safetensors"})
      add(name, path / name);
    return;
  }
  const auto description = config("config.json");
  if (description.contains("max_digits") &&
      description.contains("slot_width") &&
      description.contains("token_embedding_dim")) {
    package_.architecture = "digit";
    package_.role = Role::Image;
  } else {
    package_.architecture = description.at("model_type").get<std::string>();
    if (package_.architecture == "gemma4_assistant" ||
        package_.architecture == "gemma4_unified_assistant")
      package_.role = Role::Assistant;
    else
      package_.layers = native_model_probe(path);
    if (present("tokenizer.json"))
      add("tokenizer.json", path / "tokenizer.json");
    else if (present("tokenizer.model"))
      add("tokenizer.model", path / "tokenizer.model");
    for (auto name : {"tokenizer_config.json", "generation_config.json",
                      "chat_template.jinja", "preprocessor_config.json",
                      "processor_config.json", "special_tokens_map.json",
                      "added_tokens.json"})
      if (present(name))
        add(name, path / name);
    if (const auto q = description.find("quantization_config");
        q != description.end() && q->is_object())
      package_.quantization = q->value("quant_method", "");
  }
  if (package_.architecture == "gpt_oss" &&
      present("original/model.safetensors"))
    add("weights/0", path / "original/model.safetensors");
  else if (present("model.safetensors"))
    add("weights/0", path / "model.safetensors");
  else {
    add("index", path / "model.safetensors.index.json");
    std::size_t index = 0;
    for (const auto &shard : native_model_index_shards(path))
      add("weights/" + std::to_string(index++), path / shard);
  }
}

// Inspect just the metadata needed to recognize a package. A browser
// selection stops here, even for very large split weight files.
PackageRef Inspector::inspect() {
  describe();
  package_.check();
  return std::make_shared<const Package>(std::move(package_));
}

// Follow the native file or directory layout once for both operations.
void Inspector::describe() {
  cancelled(stop_);
  const auto status = fs::status(package_.path);
  if (!fs::exists(status))
    throw std::invalid_argument("model path does not exist: " +
                                package_.path.string());
  if (fs::is_directory(status))
    directory();
  else
    gguf_files();
}

// Only a verified catalog or an actual load needs a content identity.
// A prior header-only observation has no digest to reuse.
Verified Inspector::verify() {
  describe();
  // A preview is bound to its observed versions. Refuse stale choices
  // before hashing any replacement weights or withdrawing the old engine.
  if (previous_ && previous_->id.empty() && !previous_->files.empty() &&
      !package_.same_sources(*previous_))
    throw std::invalid_argument("model files changed after selection, rescan");
  identity::LoadedSourceIdentityBuilder manifest("vulformer.package.v1");
  std::vector<std::shared_ptr<const Mapping>> pinned;
  for (auto &[name, file] : package_.files) {
    auto &mapping = files_.at(name);
    if (previous_) {
      const auto old = previous_->files.find(name);
      if (old != previous_->files.end() && old->second.version == file.version)
        file.digest = old->second.digest;
    }
    if (file.digest.empty())
      file.digest = hash_file(*mapping, stop_);
    manifest.record(name, file.digest);
    pinned.push_back(std::move(mapping));
  }
  package_.id = manifest.finish();
  package_.check();
  return {std::make_shared<const Package>(std::move(package_)),
          std::move(pinned)};
}

} // namespace

void Package::check() const {
  for (const auto &[role, file] : files)
    if (file_io::file_version(file.path) != file.version)
      throw std::invalid_argument("package changed during load: " + role);
  for (const auto &path : absent)
    if (std::filesystem::is_regular_file(path))
      throw std::invalid_argument("new package component during load: " +
                                  path.filename().string());
}

// A cached ID can accompany a preview only for the same artifact choices
// and versions. The preview itself supplies no evidence of equal content.
bool Package::same_sources(const Package &other) const {
  if (path != other.path || absent != other.absent ||
      files.size() != other.files.size())
    return false;
  auto previous = other.files.begin();
  for (const auto &[role, file] : files) {
    if (role != previous->first || file.path != previous->second.path ||
        file.version != previous->second.version)
      return false;
    ++previous;
  }
  return true;
}

PackageRef inspect_package(const std::filesystem::path &path,
                           std::stop_token stop) {
  return Inspector(path, {}, stop, file_io::FileLock::Try).inspect();
}

Verified verify_package(const std::filesystem::path &path,
                        const PackageRef &previous, std::stop_token stop,
                        file_io::FileLock lock) {
  return Inspector(path, previous, stop, lock).verify();
}

PackageRef local_path(const std::filesystem::path &path) {
  if (path.empty() || path.native().find('\0') != std::string::npos)
    throw std::invalid_argument("invalid model path");
  auto pending = std::make_shared<Package>();
  pending->path = std::filesystem::absolute(path);
  return pending;
}

Prepared prepare(const Selection &selection, std::stop_token stop,
                 file_io::FileLock lock) {
  Prepared result;
  identity::LoadedSourceIdentityBuilder manifest("vulformer.assignment.v1");
  auto open = [&](const PackageRef &item, Role role, const char *name) {
    auto verified = verify_package(item->path, item, stop, lock);
    const auto &actual = *verified.package;
    if (!item->id.empty() && actual.id != item->id)
      throw std::invalid_argument(
          std::string("local Worker package changed, rescan ") + name);
    if (actual.role != role &&
        !(role == Role::Model && actual.role == Role::Image))
      throw std::invalid_argument(std::string("incorrect package role for ") +
                                  name);
    manifest.record(name, actual.id);
    result.inputs.push_back(std::move(verified));
  };
  if (!selection.model)
    throw std::invalid_argument("missing model package");
  open(selection.model, Role::Model, "model");
  if (selection.assistant)
    open(selection.assistant, Role::Assistant, "assistant");
  if (selection.projector)
    open(selection.projector, Role::Projector, "projector");
  result.id = result.inputs.size() == 1 ? result.inputs.front().package->id
                                        : manifest.finish();
  result.check();
  return result;
}

void Prepared::check() const {
  for (const auto &held : inputs)
    held.package->check();
}

} // namespace vulformer::controller
