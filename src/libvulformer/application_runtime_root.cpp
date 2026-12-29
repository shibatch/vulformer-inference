#include "application_runtime_root.hpp"

#include "io/file/file_io.hpp"
#include "templarity_integration_config.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <limits.h>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

#include <unistd.h>

namespace vulformer {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

constexpr std::string_view kSchema = "vulformer-runtime-root-v1";
constexpr std::size_t kMaximumConfigBytes =
    static_cast<std::size_t>(PATH_MAX) * 2 + 1024;

class FileDescriptor {
public:
  explicit FileDescriptor(int value) : value_(value) {}
  ~FileDescriptor() {
    if (value_ >= 0)
      ::close(value_);
  }
  FileDescriptor(const FileDescriptor &) = delete;
  FileDescriptor &operator=(const FileDescriptor &) = delete;
  int get() const noexcept { return value_; }

private:
  int value_;
};

std::string read_configuration(const fs::path &path) {
  const auto descriptor =
      ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (descriptor < 0)
    throw std::runtime_error(
        "runtime-root configuration is missing or symbolic");
  FileDescriptor owner(descriptor);
  auto result = file_io::read_stable_regular_file(
      file_io::BorrowedPosixDescriptor(descriptor), kMaximumConfigBytes);
  if (!result) {
    switch (result.failure()) {
    case file_io::FileReadFailure::DescriptorState:
    case file_io::FileReadFailure::NotRegular:
      throw std::runtime_error(
          "runtime-root configuration is not a regular file");
    case file_io::FileReadFailure::SizeRepresentation:
    case file_io::FileReadFailure::MaximumSizeExceeded:
      throw std::runtime_error(
          "runtime-root configuration exceeds its path-derived bound");
    case file_io::FileReadFailure::ShortRead:
      throw std::runtime_error("runtime-root configuration is truncated");
    case file_io::FileReadFailure::Unstable:
      throw std::runtime_error(
          "runtime-root configuration changed while reading");
    default:
      throw std::runtime_error("runtime-root configuration cannot be read");
    }
  }
  return std::move(result).value();
}

Json parse_configuration(std::string_view bytes) {
  std::set<std::string> keys;
  try {
    auto callback = [&keys](int depth, Json::parse_event_t event,
                            Json &parsed) {
      if ((event == Json::parse_event_t::object_start && depth != 0) ||
          event == Json::parse_event_t::array_start)
        throw std::runtime_error(
            "runtime-root configuration has an invalid schema");
      if (event == Json::parse_event_t::key) {
        const auto key = parsed.get<std::string>();
        if (!keys.insert(key).second)
          throw std::runtime_error(
              "runtime-root configuration has a duplicate key");
      }
      return true;
    };
    return Json::parse(bytes.begin(), bytes.end(), callback);
  } catch (const std::runtime_error &) {
    throw;
  } catch (const std::exception &) {
    throw std::runtime_error("runtime-root configuration is malformed JSON");
  }
}

fs::path executable_path() {
  std::array<char, PATH_MAX + 1> bytes{};
  const auto size = ::readlink("/proc/self/exe", bytes.data(), PATH_MAX);
  if (size <= 0 || size >= PATH_MAX)
    throw std::runtime_error("application executable path cannot be resolved");
  return fs::path(std::string(bytes.data(), static_cast<std::size_t>(size)));
}

} // namespace

fs::path
resolve_application_runtime_root_for_executable(const fs::path &executable) {
  if (!executable.is_absolute() || executable.filename().empty())
    throw std::runtime_error("application executable path is invalid");
  const auto config =
      executable.parent_path() /
      fs::path(
          std::string(templarity_integration::runtime_configuration_filename));
  const auto parsed = parse_configuration(read_configuration(config));
  const std::set<std::string> expected{"root", "schema"};
  if (!parsed.is_object() || parsed.size() != expected.size() ||
      !parsed.contains("schema") || !parsed.contains("root") ||
      !parsed.at("schema").is_string() || !parsed.at("root").is_string() ||
      parsed.at("schema").get<std::string>() != kSchema)
    throw std::runtime_error(
        "runtime-root configuration has an invalid schema");
  const auto encoded_root = parsed.at("root").get<std::string>();
  if (encoded_root.empty() || encoded_root.size() > PATH_MAX ||
      encoded_root.find('\0') != std::string::npos)
    throw std::runtime_error("runtime-root configuration has an invalid root");
  auto root = fs::path(encoded_root);
  if (root.is_relative())
    root = config.parent_path() / root;
  std::error_code error;
  root = fs::canonical(root, error);
  if (error || !root.is_absolute() || !fs::is_directory(root, error) || error)
    throw std::runtime_error(
        "configured runtime root is not an existing directory");
  return root;
}

const fs::path &application_runtime_root() {
  static std::once_flag once;
  static std::optional<fs::path> root;
  static std::exception_ptr failure;
  std::call_once(once, [] {
    try {
      root = resolve_application_runtime_root_for_executable(executable_path());
    } catch (...) {
      failure = std::current_exception();
    }
  });
  if (failure)
    std::rethrow_exception(failure);
  return *root;
}

} // namespace vulformer
