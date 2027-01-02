#pragma once

#include "io/file/file_io.hpp"

#include <filesystem>
#include <map>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

namespace vulformer::controller {

enum class Role { Model, Assistant, Projector, Image };

// A preview records the path and version. Only a verified artifact also
// has a byte digest that can participate in a content identity.
struct Artifact {
  std::filesystem::path path;
  file_io::FileVersion version;
  std::string digest;
};
// Immutable after publication. Metadata survives closing the preview
// mappings. Only verification sets the package ID from roles and digests.
struct Package {
  std::filesystem::path path;
  Role role{};
  std::string id, architecture, format, quantization;
  std::uint64_t layers{}, size{};
  std::map<std::string, Artifact> files;
  std::vector<std::filesystem::path> absent;
  void check() const;
  bool same_sources(const Package &) const;
};
using PackageRef = std::shared_ptr<const Package>;

// The inventory holds metadata only. A prepared load owns these shared file
// locks until the engine has closed. Dropping discovery locks retains no pages.
struct Verified {
  PackageRef package;
  std::vector<std::shared_ptr<const file_io::ReadOnlyMappedFile>> files;
};
// Header inspection releases all mappings. The result has file versions for
// preflight, but no component digests or content ID.
PackageRef inspect_package(const std::filesystem::path &,
                           std::stop_token stop = {});
Verified verify_package(const std::filesystem::path &,
                        const PackageRef &previous = {},
                        std::stop_token stop = {},
                        file_io::FileLock lock = file_io::FileLock::Try);

struct Selection {
  PackageRef model, assistant, projector;
};

struct Prepared {
  std::vector<Verified> inputs;
  std::string id;
  void check() const;
};

// Reopen catalog entries and reject stale artifacts before drain. Path-based
// clients also use this builder with an unverified path for each role.
Prepared prepare(const Selection &selection, std::stop_token stop = {},
                 file_io::FileLock lock = file_io::FileLock::Try);
PackageRef local_path(const std::filesystem::path &path);

} // namespace vulformer::controller
