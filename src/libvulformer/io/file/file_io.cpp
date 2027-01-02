#include "io/file/file_io.hpp"

#include "core/bytes/byte_range.hpp"
#include "core/checked/checked.hpp"
#include "io/file/file_io_test_access.hpp"

#include <cerrno>
#include <algorithm>
#include <chrono>
#include <thread>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vulformer::file_io {
namespace {

thread_local test::Hook active_hook = nullptr;
thread_local void *active_hook_context = nullptr;

FileReadFailure read_exact_stream(std::istream &stream,
                                  std::span<std::byte> destination) {
  const auto count = checked::try_narrow<std::streamsize>(destination.size());
  if (!count)
    return FileReadFailure::CountRepresentation;
  if (destination.empty())
    return FileReadFailure::None;
  if (test::invoke(test::HookPoint::ExactBeforeTransfer, 0) ==
      test::HookAction::FailReadState)
    return FileReadFailure::ReadState;
  stream.read(reinterpret_cast<char *>(destination.data()), count.value());
  if (stream.gcount() != count.value())
    return stream.bad() ? FileReadFailure::ReadState
                        : FileReadFailure::ShortRead;
  if (stream.bad())
    return FileReadFailure::ReadState;
  return FileReadFailure::None;
}

ssize_t descriptor_read(int descriptor, void *destination, std::size_t count,
                        std::size_t progress, test::HookPoint point) {
  const auto action = test::invoke(point, progress);
  if (action == test::HookAction::InterruptDescriptorRead) {
    errno = EINTR;
    return -1;
  }
  if (action == test::HookAction::FailDescriptorRead) {
    errno = EIO;
    return -1;
  }
  return ::read(descriptor, destination, count);
}

} // namespace

namespace test {

ScopedHook::ScopedHook(Hook hook, void *context) noexcept
    : previous_hook_(active_hook), previous_context_(active_hook_context) {
  active_hook = hook;
  active_hook_context = context;
}

ScopedHook::~ScopedHook() {
  active_hook = previous_hook_;
  active_hook_context = previous_context_;
}

HookAction invoke(HookPoint point, std::size_t progress) noexcept {
  return active_hook ? active_hook(point, progress, active_hook_context)
                     : HookAction::None;
}

} // namespace test

std::error_code write_binary_file(const std::filesystem::path &path,
                                  std::span<const std::byte> bytes) {
  if (path.native().find('\0') != std::string::npos)
    return std::make_error_code(std::errc::invalid_argument);
  const int descriptor = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
  if (descriptor < 0) return {errno, std::generic_category()};
  std::error_code error;
  for (std::size_t offset = 0; offset < bytes.size();) {
    const auto count = std::min(bytes.size() - offset,
        static_cast<std::size_t>(std::numeric_limits<ssize_t>::max()));
    const auto written = ::write(descriptor, bytes.data() + offset, count);
    if (written < 0 && errno == EINTR) continue;
    if (written <= 0) {
      error = {written ? errno : EIO, std::generic_category()};
      break;
    }
    offset += static_cast<std::size_t>(written);
  }
  // Linux releases the descriptor even if close reports EINTR; never retry
  // and accidentally close a descriptor reused by another thread.
  if (::close(descriptor) != 0 && !error) error = {errno, std::generic_category()};
  return error;
}

namespace {
FileVersion version_of(const struct stat &s) {
  return {s.st_dev, s.st_ino, static_cast<std::uintmax_t>(s.st_size),
          s.st_mtim.tv_sec, s.st_mtim.tv_nsec,
          s.st_ctim.tv_sec, s.st_ctim.tv_nsec};
}
} // namespace

FileVersion file_version(const std::filesystem::path &path) {
  struct stat s {};
  if (::stat(path.c_str(), &s) != 0)
    throw std::filesystem::filesystem_error(
        "cannot inspect package file", path, {errno, std::generic_category()});
  if (!S_ISREG(s.st_mode))
    throw std::invalid_argument("expected a regular package file");
  return version_of(s);
}

FileVersion ReadOnlyMappedFile::version() const {
  struct stat s {};
  if (::fstat(descriptor_, &s) != 0)
    throw std::system_error(errno, std::generic_category(), "file version");
  return version_of(s);
}

ReadOnlyMappedFile::ReadOnlyMappedFile(
    const std::filesystem::path &path, std::string_view diagnostic_subject,
    FileLock lock, std::stop_token stop) {
  const auto fail = [&](std::string_view reason) -> void {
    if (descriptor_ >= 0) {
      ::close(descriptor_);
      descriptor_ = -1;
    }
    throw std::ios_base::failure(std::string(diagnostic_subject) +
                                 std::string(reason));
  };

  descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (descriptor_ < 0)
    fail(" is unreadable");
  // Keep ordinary blocking reads and nonblocking catalog scans separate.
  // An explicit startup load can wait for the writer, but shutdown must still
  // settle. flock has no stop-token API. Check only the same descriptor while
  // another process owns it. The delay bounds polling and never expires a load.
  const bool interruptible = lock == FileLock::Wait && stop.stop_possible();
  const int flags = lock == FileLock::Try || interruptible ? LOCK_SH | LOCK_NB : LOCK_SH;
  while (::flock(descriptor_, flags) != 0) {
    if (errno != EWOULDBLOCK)
      fail(" lock failed");
    if (!interruptible)
      fail(" is locked for writing");
    if (stop.stop_requested())
      fail(" lock wait cancelled");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }

  struct stat status {};
  if (::fstat(descriptor_, &status) != 0 || !S_ISREG(status.st_mode) ||
      status.st_size <= 0 ||
      static_cast<std::uintmax_t>(status.st_size) >
          std::numeric_limits<std::size_t>::max())
    fail(" size is invalid");
  size_ = static_cast<std::size_t>(status.st_size);
  void *mapped = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, descriptor_, 0);
  if (mapped == MAP_FAILED)
    fail(" mapping failed");
  data_ = static_cast<const std::uint8_t *>(mapped);
}

ReadOnlyMappedFile::~ReadOnlyMappedFile() {
  if (data_)
    ::munmap(const_cast<std::uint8_t *>(data_), size_);
  if (descriptor_ >= 0)
    ::close(descriptor_);
}

std::span<const std::uint8_t> ReadOnlyMappedFile::bytes() const noexcept {
  return {data_, size_};
}

std::error_code ReadOnlyMappedFile::discard_resident_pages() const noexcept {
  if (::madvise(const_cast<std::uint8_t *>(data_), size_, MADV_DONTNEED) != 0)
    return {errno, std::generic_category()};
  return {};
}

FileReadResult<BinaryBytes>
read_binary_snapshot(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open())
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::Open);
  if (test::invoke(test::HookPoint::SnapshotBeforeEndSeek, 0) ==
      test::HookAction::FailSeek)
    return FileReadResult<BinaryBytes>::failure(
        FileReadFailure::InitialPosition);
  input.seekg(0, std::ios::end);
  if (!input)
    return FileReadResult<BinaryBytes>::failure(
        FileReadFailure::InitialPosition);
  if (test::invoke(test::HookPoint::SnapshotBeforePosition, 0) ==
      test::HookAction::FailPosition)
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::Position);
  const auto end = input.tellg();
  if (end == std::istream::pos_type(-1))
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::Position);
  const auto numeric_end = static_cast<std::streamoff>(end);
  if (numeric_end < 0)
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::Position);
  if (test::invoke(test::HookPoint::SnapshotBeforeSizeRepresentation, 0) ==
      test::HookAction::FailSizeRepresentation)
    return FileReadResult<BinaryBytes>::failure(
        FileReadFailure::SizeRepresentation);
  const auto count = checked::try_narrow<std::size_t>(numeric_end);
  if (!count)
    return FileReadResult<BinaryBytes>::failure(
        FileReadFailure::SizeRepresentation);
  const auto transfer_count = checked::try_narrow<std::streamsize>(numeric_end);
  if (!transfer_count)
    return FileReadResult<BinaryBytes>::failure(
        FileReadFailure::SizeRepresentation);
  BinaryBytes bytes(count.value());
  test::invoke(test::HookPoint::SnapshotAfterMeasurement, bytes.size());
  if (test::invoke(test::HookPoint::SnapshotBeforeOriginSeek, bytes.size()) ==
      test::HookAction::FailSeek)
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::Seek);
  input.clear();
  input.seekg(0, std::ios::beg);
  if (!input)
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::Seek);
  const auto failure =
      read_exact_stream(input, std::as_writable_bytes(std::span(bytes)));
  if (failure != FileReadFailure::None)
    return FileReadResult<BinaryBytes>::failure(failure);
  return FileReadResult<BinaryBytes>::success(std::move(bytes));
}

FileReadResult<std::string>
read_binary_until_stream_stop(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open())
    return FileReadResult<std::string>::failure(FileReadFailure::Open);
  if (active_hook == nullptr)
    return FileReadResult<std::string>::success(
        std::string(std::istreambuf_iterator<char>(input),
                    std::istreambuf_iterator<char>()));
  std::string bytes;
  std::istreambuf_iterator<char> cursor(input);
  const std::istreambuf_iterator<char> end;
  while (cursor != end) {
    bytes.push_back(*cursor);
    ++cursor;
    if (test::invoke(test::HookPoint::LegacyAfterByte, bytes.size()) ==
        test::HookAction::StopWithReadStateFailure) {
      input.setstate(std::ios::badbit);
      break;
    }
  }
  return FileReadResult<std::string>::success(std::move(bytes));
}

FileReadResult<std::string>
read_binary_to_eof_checked(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open())
    return FileReadResult<std::string>::failure(FileReadFailure::Open);
  return read_binary_to_eof_checked(BorrowedSeekableInput(input));
}

FileReadResult<std::string>
read_binary_to_eof_checked(BorrowedSeekableInput source) {
  auto &input = source.get();
  if (active_hook == nullptr) {
    std::string bytes{std::istreambuf_iterator<char>(input),
                      std::istreambuf_iterator<char>()};
    if (input.bad() || (!input.eof() && input.fail()))
      return FileReadResult<std::string>::failure(FileReadFailure::ReadState);
    return FileReadResult<std::string>::success(std::move(bytes));
  }
  std::string bytes;
  std::istreambuf_iterator<char> cursor(input);
  const std::istreambuf_iterator<char> end;
  while (cursor != end) {
    bytes.push_back(*cursor);
    ++cursor;
    if (test::invoke(test::HookPoint::CheckedAfterByte, bytes.size()) ==
        test::HookAction::StopWithReadStateFailure) {
      input.setstate(std::ios::badbit);
      break;
    }
  }
  if (input.bad() || (!input.eof() && input.fail()))
    return FileReadResult<std::string>::failure(FileReadFailure::ReadState);
  return FileReadResult<std::string>::success(std::move(bytes));
}

FileReadResult<BinaryBytes>
read_prefix_at_most(const std::filesystem::path &path, std::size_t count) {
  const auto stream_count = checked::try_narrow<std::streamsize>(count);
  if (!stream_count)
    return FileReadResult<BinaryBytes>::failure(
        FileReadFailure::CountRepresentation);
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open())
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::Open);
  BinaryBytes bytes(count);
  if (count != 0)
    input.read(reinterpret_cast<char *>(bytes.data()), stream_count.value());
  if (input.bad())
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::ReadState);
  const auto transferred = input.gcount();
  if (transferred < 0)
    return FileReadResult<BinaryBytes>::failure(FileReadFailure::ReadState);
  bytes.resize(static_cast<std::size_t>(transferred));
  return FileReadResult<BinaryBytes>::success(std::move(bytes));
}

FileReadFailure read_exact_at(BorrowedSeekableInput source,
                              std::uint64_t offset,
                              std::span<std::byte> destination) {
  const auto range = bytes::try_byte_range(offset, destination.size());
  if (!range)
    return FileReadFailure::OffsetExtentOverflow;
  const auto stream_offset =
      checked::try_narrow<std::streamoff>(range.value().offset());
  if (!stream_offset)
    return FileReadFailure::OffsetRepresentation;
  const auto extent = checked::try_narrow<std::size_t>(range.value().extent());
  if (!extent)
    return FileReadFailure::CountRepresentation;
  auto &input = source.get();
  if (test::invoke(test::HookPoint::ExactBeforeSeek, 0) ==
      test::HookAction::FailSeek)
    return FileReadFailure::Seek;
  input.clear();
  input.seekg(stream_offset.value(), std::ios::beg);
  if (!input)
    return FileReadFailure::Seek;
  return read_exact_stream(input, destination.first(extent.value()));
}

FileReadFailure read_exact(BorrowedSeekableInput source,
                           std::span<std::byte> destination) {
  return read_exact_stream(source.get(), destination);
}

FileReadResult<std::string>
read_stable_regular_file(BorrowedPosixDescriptor source,
                         std::size_t maximum_bytes) {
  const auto descriptor = source.get();
  if (descriptor < 0)
    return FileReadResult<std::string>::failure(
        FileReadFailure::InvalidDescriptor);
  struct stat initial{};
  if (::fstat(descriptor, &initial) != 0)
    return FileReadResult<std::string>::failure(
        FileReadFailure::DescriptorState);
  if (!S_ISREG(initial.st_mode))
    return FileReadResult<std::string>::failure(FileReadFailure::NotRegular);
  if (initial.st_size < 0)
    return FileReadResult<std::string>::failure(
        FileReadFailure::SizeRepresentation);
  const auto count = checked::try_narrow<std::size_t>(initial.st_size);
  if (!count)
    return FileReadResult<std::string>::failure(
        FileReadFailure::SizeRepresentation);
  if (count.value() > maximum_bytes)
    return FileReadResult<std::string>::failure(
        FileReadFailure::MaximumSizeExceeded);
  std::string bytes(count.value(), '\0');
  std::size_t offset = 0;
  while (offset < bytes.size()) {
    const auto transferred = descriptor_read(
        descriptor, bytes.data() + offset, bytes.size() - offset, offset,
        test::HookPoint::DescriptorBeforeRead);
    if (transferred < 0) {
      if (errno == EINTR)
        continue;
      return FileReadResult<std::string>::failure(FileReadFailure::ReadState);
    }
    if (transferred == 0)
      return FileReadResult<std::string>::failure(FileReadFailure::ShortRead);
    offset += static_cast<std::size_t>(transferred);
  }
  char extra = 0;
  ssize_t trailing = 0;
  do {
    trailing = descriptor_read(descriptor, &extra, 1, bytes.size(),
                               test::HookPoint::DescriptorBeforeTrailingProbe);
  } while (trailing < 0 && errno == EINTR);
  if (trailing < 0)
    return FileReadResult<std::string>::failure(FileReadFailure::Unstable);
  test::invoke(test::HookPoint::DescriptorBeforeFinalStatus, bytes.size());
  struct stat final_status{};
  if (trailing != 0 || ::fstat(descriptor, &final_status) != 0 ||
      final_status.st_size != initial.st_size)
    return FileReadResult<std::string>::failure(FileReadFailure::Unstable);
  return FileReadResult<std::string>::success(std::move(bytes));
}

} // namespace vulformer::file_io
