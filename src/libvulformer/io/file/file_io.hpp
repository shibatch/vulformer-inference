#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace vulformer::file_io {

enum class FileReadFailure {
  None,
  Open,
  InitialPosition,
  Seek,
  Position,
  SizeRepresentation,
  OffsetExtentOverflow,
  OffsetRepresentation,
  CountRepresentation,
  ShortRead,
  ReadState,
  InvalidDescriptor,
  DescriptorState,
  NotRegular,
  MaximumSizeExceeded,
  Unstable,
};

template <typename T> class FileReadResult {
public:
  static FileReadResult success(T value) {
    return FileReadResult(std::move(value));
  }
  static FileReadResult failure(FileReadFailure failure) {
    return FileReadResult(failure);
  }

  explicit operator bool() const noexcept { return value_.has_value(); }
  FileReadFailure failure() const noexcept {
    return value_ ? FileReadFailure::None : failure_;
  }
  const T &value() const & { return *value_; }
  T &value() & { return *value_; }
  T &&value() && { return std::move(*value_); }

private:
  explicit FileReadResult(T value) : value_(std::move(value)) {}
  explicit FileReadResult(FileReadFailure failure) : failure_(failure) {}

  std::optional<T> value_;
  FileReadFailure failure_ = FileReadFailure::None;
};

class BorrowedSeekableInput {
public:
  explicit BorrowedSeekableInput(std::istream &stream) noexcept
      : stream_(&stream) {}
  std::istream &get() const noexcept { return *stream_; }

private:
  std::istream *stream_;
};

class BorrowedPosixDescriptor {
public:
  explicit BorrowedPosixDescriptor(int descriptor) noexcept
      : descriptor_(descriptor) {}
  int get() const noexcept { return descriptor_; }

private:
  int descriptor_;
};

// Exact file version on cooperative local storage. Comparing this descriptor
// snapshot with the named file detects both writes and atomic replacement.
struct FileVersion {
  std::uintmax_t device, inode, size;
  std::intmax_t modified, modified_ns, changed, changed_ns;
  bool operator==(const FileVersion &) const = default;
};
FileVersion file_version(const std::filesystem::path &path);

// A live server can decline a package still held by an uploader. Ordinary
// Worker loads retain the existing blocking behavior.
enum class FileLock { Wait, Try };

// Retains one immutable regular file mapping and its cooperative shared lock.
class ReadOnlyMappedFile final {
public:
  ReadOnlyMappedFile(const std::filesystem::path &path,
                     std::string_view diagnostic_subject,
                     FileLock lock = FileLock::Wait, std::stop_token stop = {});
  ~ReadOnlyMappedFile();

  ReadOnlyMappedFile(const ReadOnlyMappedFile &) = delete;
  ReadOnlyMappedFile &operator=(const ReadOnlyMappedFile &) = delete;

  std::span<const std::uint8_t> bytes() const noexcept;
  FileVersion version() const;
  // Release resident pages while retaining the mapping and its file lock.
  std::error_code discard_resident_pages() const noexcept;

private:
  int descriptor_ = -1;
  const std::uint8_t *data_ = nullptr;
  std::size_t size_ = 0;
};

using BinaryBytes = std::vector<std::uint8_t>;

// Create/truncate and write the exact bytes, then close. Parent creation and
// atomic replacement are caller policy. A failure may leave a written prefix.
std::error_code write_binary_file(const std::filesystem::path &path,
                                  std::span<const std::byte> bytes);

FileReadResult<BinaryBytes>
read_binary_snapshot(const std::filesystem::path &path);

FileReadResult<std::string>
read_binary_until_stream_stop(const std::filesystem::path &path);

FileReadResult<std::string>
read_binary_to_eof_checked(BorrowedSeekableInput source);

// Open and consume through EOF without seeking; supports nonregular inputs.
FileReadResult<std::string>
read_binary_to_eof_checked(const std::filesystem::path &path);

FileReadResult<BinaryBytes>
read_prefix_at_most(const std::filesystem::path &path, std::size_t count);

FileReadFailure read_exact_at(BorrowedSeekableInput source,
                              std::uint64_t offset,
                              std::span<std::byte> destination);

// Exact operations write directly into caller-owned storage. A short or failed
// transfer may therefore leave the destination prefix modified. Borrowed
// streams have mutable position/state and require caller-provided exclusive
// access for the complete call.
FileReadFailure read_exact(BorrowedSeekableInput source,
                           std::span<std::byte> destination);

FileReadResult<std::string>
read_stable_regular_file(BorrowedPosixDescriptor source,
                         std::size_t maximum_bytes);

} // namespace vulformer::file_io
