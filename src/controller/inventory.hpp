#pragma once

#include "package.hpp"

#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace vulformer::controller {

class StaleFileSelection final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// A file handle names one candidate in one directory listing. A name alone
// is neither a support check nor a content identity. Only a successful
// inspection or explicit startup load supplies a selectable package.
struct LocalFile {
  std::filesystem::path path;
  std::string name;
  PackageRef inspected;
  PackageRef previous;
};

// One scan's publication. A snapshot retains metadata, never mapped weights.
struct FileList {
  std::map<std::string, LocalFile> files;
  std::vector<std::string> errors;
  std::uint64_t revision{};
  bool scanning{};
};

// The verified catalog remains available to clients that explicitly request
// content IDs. It never contains a provisional file handle as a package ID.
struct InventoryView {
  std::map<std::string, PackageRef> packages;
  std::vector<std::string> errors;
  std::uint64_t revision{};
  bool scanning{};
};

// A single background owner walks directories and services explicit full
// catalog requests. HTTP readers can inspect already published names
// independently. Joining the worker precedes destruction of both views.
class Inventory final {
public:
  Inventory(std::filesystem::path root,
            std::vector<std::filesystem::path> configured);
  ~Inventory();
  Inventory(const Inventory &) = delete;
  Inventory &operator=(const Inventory &) = delete;

  FileList files() const;
  PackageRef inspect(const std::string &id);
  PackageRef selected(const std::string &id, bool by_file) const;
  InventoryView verified_catalog();
  bool rescan();
  void remember(const Prepared &loaded, bool initial);
  void stop();

private:
  void run(std::stop_token);
  void discover(std::stop_token, FileList retired);
  void check_path(const std::filesystem::path &) const;
  void verify_all(std::stop_token, FileList);
  std::filesystem::path root_;
  std::vector<std::filesystem::path> configured_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  FileList listing_;
  InventoryView view_;
  bool verified_ = true;
  std::jthread scanner_;
};

} // namespace vulformer::controller
