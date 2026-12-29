#include "diagnostic_archive.hpp"
#include "core/bytes/little_endian.hpp"
#include "core/checked/checked.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

namespace vulformer::web_chat {
namespace {

// ZIP uses little endian on the wire. ZIP64 extra fields and end records
// represent offsets and sizes even when an operator selects large logs.
constexpr std::uint32_t zip32_limit = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint16_t zip16_limit = std::numeric_limits<std::uint16_t>::max();
constexpr std::uint16_t zip64_version = 45;
constexpr std::uint16_t deflate_method = 8;
constexpr std::uint16_t january_1980 = (1U << 5) | 1;
constexpr std::uint16_t zip64_extra_field = 1;
constexpr std::uint16_t local_extra_bytes = 20;
constexpr std::uint16_t directory_extra_bytes = 28;
constexpr std::size_t local_header_bytes = 30 + local_extra_bytes;
constexpr std::size_t directory_header_bytes = 46 + directory_extra_bytes;
constexpr std::size_t end_record_bytes = 56 + 20 + 22;

template <class UInt> void append(std::string &output, UInt value) {
  std::array<std::uint8_t, 8> bytes;
  if constexpr (sizeof(UInt) == 8)
    vulformer::bytes::store_little_u64(value, bytes);
  else
    vulformer::bytes::store_little_u32(
        value, std::span<std::uint8_t, 4>(bytes.data(), 4));
  output.append(reinterpret_cast<const char *>(bytes.data()), sizeof(value));
}

// ZIP method 8 uses raw DEFLATE, without the zlib wrapper.
struct Deflater {
  z_stream stream{};
  Deflater() {
    if (deflateInit2(&stream, 6, Z_DEFLATED, -MAX_WBITS, 8,
                     Z_DEFAULT_STRATEGY) != Z_OK)
      throw std::runtime_error("cannot initialize diagnostic ZIP compression");
  }
  Deflater(const Deflater &) = delete;
  ~Deflater() { deflateEnd(&stream); }
};

class ZipStream {
public:
  explicit ZipStream(int output) : output_(output) {}

  void entry(const DiagnosticArchiveEntry &entry) {
    if (entry.name.size() > zip16_limit ||
        entry.bytes > std::numeric_limits<off_t>::max())
      throw std::overflow_error("diagnostic ZIP entry exceeds file limits");
    const auto name_size = static_cast<std::uint16_t>(entry.name.size());
    const auto local_offset = offset_;
    // Reserve the header and fill in both sizes after a single input pass.
    advance(local_header_bytes + name_size);
    const auto data_offset = offset_;
    auto crc = crc32(0, Z_NULL, 0);
    Deflater compressor;
    auto &stream = compressor.stream;
    std::array<Bytef, 64 * 1024> input, output;
    std::uint64_t read_offset = 0;
    for (;;) {
      if (stream.avail_in == 0 && read_offset < entry.bytes) {
        const auto count =
            std::min<std::uint64_t>(input.size(), entry.bytes - read_offset);
        const auto read = ::pread(entry.descriptor, input.data(), count,
                                  static_cast<off_t>(read_offset));
        if (read < 0 && errno == EINTR)
          continue;
        if (read <= 0)
          throw std::runtime_error("cannot read diagnostic ZIP input");
        read_offset += read;
        stream.next_in = input.data();
        stream.avail_in = static_cast<uInt>(read);
        crc = crc32(crc, input.data(), stream.avail_in);
      }
      stream.next_out = output.data();
      stream.avail_out = static_cast<uInt>(output.size());
      const int flush = read_offset == entry.bytes ? Z_FINISH : Z_NO_FLUSH;
      const int result = deflate(&stream, flush);
      if (result != Z_OK && result != Z_STREAM_END)
        throw std::runtime_error("diagnostic ZIP compression failed");
      write({reinterpret_cast<const char *>(output.data()),
             output.size() - stream.avail_out});
      if (result == Z_STREAM_END)
        break;
    }
    const auto compressed = offset_ - data_offset;
    std::string header;
    header.reserve(local_header_bytes + name_size);
    append(header, std::uint32_t{0x04034b50}); // local file header
    append(header, zip64_version);
    append(header, std::uint16_t{0}); // flags
    append(header, deflate_method);
    append(header, std::uint16_t{0}); // time
    append(header, january_1980);
    append(header, static_cast<std::uint32_t>(crc));
    append(header, zip32_limit);
    append(header, zip32_limit);
    append(header, name_size);
    append(header, local_extra_bytes);
    header += entry.name;
    append(header, zip64_extra_field);
    append(header, std::uint16_t{16});
    append(header, entry.bytes);
    append(header, compressed);
    write_at(header, local_offset);

    std::string directory;
    directory.reserve(directory_header_bytes + name_size);
    append(directory, std::uint32_t{0x02014b50}); // central directory entry
    append(directory, zip64_version);             // version made by
    append(directory, zip64_version);
    append(directory, std::uint16_t{0}); // flags
    append(directory, deflate_method);
    append(directory, std::uint16_t{0});
    append(directory, january_1980);
    append(directory, static_cast<std::uint32_t>(crc));
    append(directory, zip32_limit);
    append(directory, zip32_limit);
    append(directory, name_size);
    append(directory, directory_extra_bytes); // ZIP64 header, sizes and offset
    append(directory, std::uint16_t{0});  // comment length
    append(directory, std::uint16_t{0});  // disk
    append(directory, std::uint16_t{0});  // internal attributes
    append(directory, std::uint32_t{0});  // external attributes
    append(directory, zip32_limit);
    directory += entry.name;
    append(directory, zip64_extra_field);
    append(directory, std::uint16_t{24});
    append(directory, entry.bytes);
    append(directory, compressed);
    append(directory, local_offset);
    directory_ += directory;
    ++entry_count_;
  }

  std::size_t finish() {
    const auto directory_offset = offset_;
    write(directory_);
    const auto zip64_offset = offset_;

    std::string end;
    end.reserve(end_record_bytes);
    append(end, std::uint32_t{0x06064b50}); // ZIP64 end of central directory
    append(end, std::uint64_t{44}); // size of the remainder of this record
    append(end, zip64_version);
    append(end, zip64_version);
    append(end, std::uint32_t{0}); // disk number
    append(end, std::uint32_t{0}); // central directory disk
    append(end, entry_count_);
    append(end, entry_count_);
    append(end, static_cast<std::uint64_t>(directory_.size()));
    append(end, directory_offset);
    append(end, std::uint32_t{0x07064b50}); // ZIP64 locator
    append(end, std::uint32_t{0});
    append(end, zip64_offset);
    append(end, std::uint32_t{1});          // disks
    append(end, std::uint32_t{0x06054b50}); // ZIP32 end of central directory
    append(end, std::uint16_t{0});
    append(end, std::uint16_t{0});
    append(end, zip16_limit);
    append(end, zip16_limit);
    append(end, zip32_limit);
    append(end, zip32_limit);
    append(end, std::uint16_t{0}); // comment length
    write(end);
    return static_cast<std::size_t>(offset_);
  }

private:
  void advance(std::size_t count) {
    const auto next = checked::try_add(offset_, static_cast<std::uint64_t>(count));
    if (!next || next.value() > std::numeric_limits<off_t>::max() ||
        next.value() > std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("diagnostic archive length is not representable");
    offset_ = next.value();
  }

  void write_at(std::string_view bytes, std::uint64_t position) {
    while (!bytes.empty()) {
      const auto written = ::pwrite(output_, bytes.data(), bytes.size(),
                                    static_cast<off_t>(position));
      if (written < 0 && errno == EINTR)
        continue;
      if (written <= 0)
        throw std::system_error(written ? errno : EIO, std::generic_category(),
                                "cannot write diagnostic ZIP");
      bytes.remove_prefix(static_cast<std::size_t>(written));
      position += written;
    }
  }

  void write(std::string_view bytes) {
    const auto position = offset_;
    advance(bytes.size());
    write_at(bytes, position);
  }

  int output_;
  std::uint64_t offset_ = 0;
  std::uint64_t entry_count_ = 0;
  std::string directory_;
};

} // namespace

std::size_t write_diagnostic_archive(
    const std::vector<DiagnosticArchiveEntry> &entries, int output) {
  ZipStream zip(output);
  for (const auto &entry : entries)
    zip.entry(entry);
  return zip.finish();
}
} // namespace vulformer::web_chat
