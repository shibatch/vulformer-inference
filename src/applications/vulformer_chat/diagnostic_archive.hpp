#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vulformer::web_chat {

struct DiagnosticArchiveEntry {
  std::string name;
  int descriptor;
  std::uint64_t bytes;
};

// Write one ZIP64 snapshot into an empty, seekable file. The caller owns
// all descriptors and keeps the input extents readable during compression.
std::size_t write_diagnostic_archive(
    const std::vector<DiagnosticArchiveEntry> &entries, int output);

} // namespace vulformer::web_chat
