#include "inventory.hpp"

#include "execution/model_instance/model_instance_authority.hpp"

#include <algorithm>
#include <set>

namespace vulformer::controller {
namespace {
namespace fs = std::filesystem;

// Non-primary split members are resolved and checked by DocumentSet. Do not
// advertise them as independent choices or charge a second full-file read.
bool later_shard(std::string_view name) {
  constexpr std::string_view pattern = "-00001-of-00002.gguf";
  if (name.size() < pattern.size())
    return false;
  name = name.substr(name.size() - pattern.size());
  auto numbers = [](std::string_view text) {
    return text.find_first_not_of("0123456789") == std::string_view::npos;
  };
  return name[0] == '-' && name.substr(6, 4) == "-of-" &&
         numbers(name.substr(1, 5)) && numbers(name.substr(10, 5)) &&
         name.substr(1, 5) > "00001";
}

// A top-level choice can be useful long before the last subdirectory has
// been read. Visit configured paths first, then each directory's own files
// before its children. Do not wait for a full recursive collection to sort.
void visit_candidates(const fs::path &root,
                      const std::vector<fs::path> &configured,
                      std::stop_token stop, const auto &publish) {
  for (const auto &path : configured)
    if (!path.empty())
      publish(fs::absolute(path));
  if (root.empty())
    return;
  std::vector<fs::path> directories{root};
  while (!directories.empty() && !stop.stop_requested()) {
    const auto directory = std::move(directories.back());
    directories.pop_back();
    if (fs::is_symlink(directory))
      continue;
    for (const auto &entry : fs::directory_iterator(
             directory, fs::directory_options::skip_permission_denied)) {
      if (stop.stop_requested())
        return;
      if (entry.is_symlink())
        continue;
      if (entry.is_directory()) {
        directories.push_back(entry.path());
        continue;
      }
      const auto &file = entry.path();
      if (!entry.is_regular_file())
        continue;
      if (file.extension() == ".gguf" && !later_shard(file.filename().string()))
        publish(file);
      else if (file.filename() == "config.json" ||
               file.filename() == "model_index.json")
        publish(directory);
    }
  }
}

} // namespace

Inventory::Inventory(fs::path root, std::vector<fs::path> configured)
    : root_(root.empty() ? root : fs::canonical(root)),
      configured_(std::move(configured)) {
  if (!root_.empty() && !fs::is_directory(root_))
    throw std::invalid_argument("--model-dir requires a directory");
  scanner_ = std::jthread([this](std::stop_token stop) { run(stop); });
}

Inventory::~Inventory() { stop(); }

// Request cancellation before taking the publication lock. Only the
// constant-work wakeup is inside it. The worker joins at destruction.
void Inventory::stop() {
  scanner_.request_stop();
  std::lock_guard lock(mutex_);
  changed_.notify_one();
}

// Copy O(P + L) nodes and bytes for P paths and L bytes of names and errors.
// Allocations for the snapshot occur under the lock. Inspected artifacts
// remain immutable and shared. No disk I/O or device enumeration here.
FileList Inventory::files() const {
  std::lock_guard lock(mutex_);
  return listing_;
}

// A load resolves only IDs issued by this inventory. An uninspected name
// cannot bypass the role check or become a path supplied by an HTTP client.
// Both indices take O(log(P + 1)) lookups and one shared reference copy.
PackageRef Inventory::selected(const std::string &id, bool by_file) const {
  std::lock_guard lock(mutex_);
  if (by_file) {
    const auto entry = listing_.files.find(id);
    return entry == listing_.files.end() ? nullptr : entry->second.inspected;
  }
  const auto entry = view_.packages.find(id);
  return entry == view_.packages.end() ? nullptr : entry->second;
}

// Keep both forms of deferred inspection inside the directory discovered
// by the scanner. Only paths explicitly supplied at startup can be links.
void Inventory::check_path(const fs::path &path) const {
  if (!root_.empty() && fs::canonical(path) != path &&
      std::ranges::none_of(configured_, [&](const fs::path &configured) {
        return !configured.empty() && fs::absolute(configured) == path;
      }))
    throw StaleFileSelection("Local model path changed. Rescan the directory.");
}

// Read one set of headers outside the lock. A rescan issues fresh handles,
// so a late inspection can neither publish to nor select a different file.
// Keep the first successful observation until rescan, even with two browsers.
PackageRef Inventory::inspect(const std::string &id) {
  const auto lookup = [&]() -> LocalFile & {
    auto pos = listing_.files.find(id);
    if (pos == listing_.files.end())
      throw StaleFileSelection("Model list changed. Select a file again.");
    return pos->second;
  };
  // Two O(log(P + 1)) index visits and one O(L) path copy. All file locks,
  // metadata reads and stamp checks occur between or after these visits.
  LocalFile entry;
  {
    std::lock_guard lock(mutex_);
    entry = lookup();
  }
  check_path(entry.path);
  auto package = inspect_package(entry.path, scanner_.get_stop_token());
  if (entry.previous && package->same_sources(*entry.previous))
    package = entry.previous;
  {
    std::lock_guard lock(mutex_);
    auto &current = lookup();
    if (!current.inspected) {
      current.inspected = package;
      ++listing_.revision;
    }
    entry.inspected = current.inspected;
  }
  if (entry.inspected != package && !package->same_sources(*entry.inspected))
    throw StaleFileSelection("Model files changed. Rescan the directory.");
  return entry.inspected;
}

// The full API retains its asynchronous contract. Only a reader explicitly
// requesting verified packages starts this pass, once per directory scan.
// O(P + E) copy and allocation for P fixed-size IDs, references and E bytes
// of errors. The worker cannot start its I/O until this lock is released.
InventoryView Inventory::verified_catalog() {
  std::lock_guard lock(mutex_);
  if (!verified_ && !view_.scanning &&
      !scanner_.get_stop_token().stop_requested()) {
    view_.scanning = true;
    ++view_.revision;
    changed_.notify_one();
  }
  return view_;
}

// One outstanding directory walk. A concurrent request for the verified
// catalog queues behind the walk on the same worker. O(1) state change.
bool Inventory::rescan() {
  std::lock_guard lock(mutex_);
  if (listing_.scanning || view_.scanning ||
      scanner_.get_stop_token().stop_requested())
    return false;
  verified_ = false;
  listing_.scanning = true;
  ++listing_.revision;
  changed_.notify_one();
  return true;
}

// Startup can have no directory. Later loads populate only the matching
// observations, never a replacement listing. At most three O(P*L + F*L)
// comparisons for P candidates, F artifacts and maximum path length L.
// Initial registration allocates nodes and IDs. The session has already
// initialized the process nonce. Atomic ID retries under contention and
// allocator latency are unmeasured. No file access or nested inventory lock.
void Inventory::remember(const Prepared &loaded, bool initial) {
  std::lock_guard lock(mutex_);
  for (const auto &input : loaded.inputs) {
    const auto &package = input.package;
    if (initial) {
      view_.packages.emplace(package->id, package);
      listing_.files.emplace(
          model_instance_opaque_key(issue_model_instance_authority()),
          LocalFile{package->path, package->path.filename().string(), package,
                    package});
    } else {
      for (auto &[id, file] : listing_.files)
        if (file.inspected && file.inspected->same_sources(*package)) {
          file.previous = file.inspected = package;
          break;
        }
    }
  }
  ++listing_.revision;
  ++view_.revision;
}

// A rescan retires all handles. Carry only the verified digest cache for
// later use if an explicitly selected package still has the same sources.
void Inventory::discover(std::stop_token stop, FileList retired) {
  std::map<fs::path, PackageRef> previous;
  for (const auto &[id, file] : retired.files)
    if (file.previous)
      previous.emplace(file.path, file.previous);
  std::set<fs::path> seen;
  std::map<fs::path, std::string> first;
  const auto qualified = [&](const fs::path &path) {
    const auto relative = path.lexically_relative(root_);
    if (root_.empty() || relative.empty() || *relative.begin() == "..")
      return path.filename().string();
    return relative.string();
  };
  std::vector<std::string> errors;
  try {
    visit_candidates(root_, configured_, stop, [&](const fs::path &path) {
      if (!seen.insert(path).second)
        return;
      auto id = model_instance_opaque_key(issue_model_instance_authority());
      const auto [it, unique] = first.emplace(path.filename(), id);
      LocalFile file{
          path, unique ? path.filename().string() : qualified(path), {}, {}};
      if (const auto old = previous.find(path); old != previous.end())
        file.previous = old->second;
      // Publish each name in O(log(P + 1) + L) work under the listing
      // lock for P candidates and maximum path length L, with allocation
      // for the node and possibly the first duplicate name. Disambiguating
      // the first match is lexical only and preserves its ID and selection.
      std::lock_guard lock(mutex_);
      if (!unique) {
        auto &prior = listing_.files.at(it->second);
        prior.name = qualified(prior.path);
      }
      listing_.files.emplace(std::move(id), std::move(file));
      ++listing_.revision;
    });
  } catch (const fs::filesystem_error &error) {
    errors.push_back(error.what());
  }
  // O(1) completion. All directory reads and metadata retirement run
  // outside the lock. An interrupted walk leaves published names usable.
  std::lock_guard lock(mutex_);
  listing_.errors.swap(errors);
  listing_.scanning = false;
  ++listing_.revision;
}

// Process an explicit full catalog request on a fixed scan generation.
// A failed package leaves its name visible and adds one catalog error.
void Inventory::verify_all(std::stop_token stop, FileList list) {
  InventoryView next;
  next.errors = std::move(list.errors);
  for (const auto &[key, file] : list.files) {
    if (stop.stop_requested())
      return;
    try {
      check_path(file.path);
      auto item = verify_package(file.path, file.previous, stop).package;
      next.packages.emplace(item->id, item);
      // Publish each verified ID without waiting for the remaining files.
      // Two O(log(P + 1)) index operations and O(F*L) metadata comparison
      // for F component paths of maximum length L. The index may allocate
      // a node. No file I/O or device calls occur here.
      std::lock_guard publish(mutex_);
      auto &entry = listing_.files.at(key);
      entry.previous = item;
      if (entry.inspected && entry.inspected->same_sources(*item))
        entry.inspected = item;
      ++listing_.revision;
      if (view_.packages.emplace(item->id, item).second)
        ++view_.revision;
    } catch (const std::exception &error) {
      next.errors.push_back(file.name + ": " + error.what());
    }
  }
  // Swap publication in O(1). Destroy retired metadata after unlocking.
  std::lock_guard lock(mutex_);
  next.revision = view_.revision + 1;
  std::swap(view_, next);
  verified_ = true;
}

// Serialize discovery before any queued full catalog request. The wait
// releases the publication mutex. The predicate does constant work.
void Inventory::run(std::stop_token stop) {
  for (;;) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] {
      return listing_.scanning || view_.scanning || stop.stop_requested();
    });
    if (stop.stop_requested())
      return;
    if (listing_.scanning) {
      // Start publishing a new listing in O(1). An explicit catalog
      // request can already be queued behind this directory scan.
      FileList retired;
      retired.scanning = true;
      retired.revision = listing_.revision + 1;
      std::swap(listing_, retired);
      InventoryView old;
      old.scanning = view_.scanning;
      old.revision = view_.revision + 1;
      std::swap(view_, old);
      lock.unlock();
      discover(stop, std::move(retired));
    } else {
      // Copy O(P + L) file records and path bytes under the publication
      // lock. The worker serializes scans, independent of model transitions.
      auto list = listing_;
      lock.unlock();
      verify_all(stop, std::move(list));
    }
  }
}

} // namespace vulformer::controller
