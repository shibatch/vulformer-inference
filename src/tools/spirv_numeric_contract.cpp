#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr std::uint32_t kSpirvMagic = 0x07230203U;
constexpr std::uint16_t kOpExtInstImport = 11;
constexpr std::uint16_t kOpExtInst = 12;
constexpr std::uint16_t kOpDecorate = 71;
constexpr std::uint32_t kDecorationNoContraction = 42;
constexpr std::uint32_t kGlslStd450Fma = 50;

// Identifies instructions whose separate arithmetic must remain visible to a
// Correctness module instead of becoming an implementation-selected contract.
bool is_contractible_float_operation(std::uint16_t opcode) noexcept {
  switch (opcode) {
  case 129: // OpFAdd
  case 131: // OpFSub
  case 133: // OpFMul
  case 142: // OpVectorTimesScalar
  case 143: // OpMatrixTimesScalar
  case 144: // OpVectorTimesMatrix
  case 145: // OpMatrixTimesVector
  case 146: // OpMatrixTimesMatrix
  case 147: // OpOuterProduct
  case 148: // OpDot
    return true;
  default:
    return false;
  }
}

std::string decode_string(const std::uint32_t *words,
                          std::size_t word_count) {
  std::string result;
  result.reserve(word_count * sizeof(std::uint32_t));
  for (std::size_t word = 0; word < word_count; ++word) {
    for (unsigned byte = 0; byte < sizeof(std::uint32_t); ++byte) {
      const auto value = static_cast<char>((words[word] >> (byte * 8U)) & 0xffU);
      if (value == '\0')
        return result;
      result.push_back(value);
    }
  }
  throw std::runtime_error("SPIR-V string is not terminated");
}

std::vector<std::uint32_t> read_words(const char *path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    throw std::runtime_error("cannot open input SPIR-V");
  const auto end = input.tellg();
  if (end < 0 || static_cast<std::uint64_t>(end) % sizeof(std::uint32_t) != 0)
    throw std::runtime_error("input SPIR-V has an invalid byte size");
  std::vector<std::uint32_t> words(
      static_cast<std::size_t>(end) / sizeof(std::uint32_t));
  input.seekg(0);
  input.read(reinterpret_cast<char *>(words.data()),
             static_cast<std::streamsize>(end));
  if (!input || words.size() < 5 || words[0] != kSpirvMagic)
    throw std::runtime_error("input SPIR-V is malformed");
  return words;
}

void write_words(const char *path, const std::vector<std::uint32_t> &words) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output)
    throw std::runtime_error("cannot open output SPIR-V");
  output.write(reinterpret_cast<const char *>(words.data()),
               static_cast<std::streamsize>(words.size() *
                                            sizeof(std::uint32_t)));
  if (!output)
    throw std::runtime_error("cannot write output SPIR-V");
}

// Adds the binary NoContraction authority after rejecting an already-fused
// GLSL operation; generated modules therefore cannot rely on source pragmas.
std::vector<std::uint32_t>
apply_correctness_contract(const std::vector<std::uint32_t> &input) {
  std::unordered_set<std::uint32_t> decorated;
  std::vector<std::uint32_t> targets;
  std::uint32_t glsl_std_450 = 0;
  std::size_t insertion = input.size();
  for (std::size_t cursor = 5; cursor < input.size();) {
    const auto word_count = static_cast<std::uint16_t>(input[cursor] >> 16U);
    const auto opcode = static_cast<std::uint16_t>(input[cursor] & 0xffffU);
    if (!word_count || word_count > input.size() - cursor)
      throw std::runtime_error("input SPIR-V instruction is malformed");
    if (opcode == kOpDecorate && word_count >= 3) {
      if (insertion == input.size())
        insertion = cursor;
      if (input[cursor + 2] == kDecorationNoContraction)
        decorated.insert(input[cursor + 1]);
    }
    if (opcode == kOpExtInstImport && word_count >= 3 &&
        decode_string(input.data() + cursor + 2, word_count - 2) ==
            "GLSL.std.450")
      glsl_std_450 = input[cursor + 1];
    if (is_contractible_float_operation(opcode)) {
      if (word_count < 3)
        throw std::runtime_error("floating SPIR-V instruction is malformed");
      targets.push_back(input[cursor + 2]);
    }
    if (opcode == kOpExtInst && word_count >= 5 && glsl_std_450 != 0 &&
        input[cursor + 3] == glsl_std_450 &&
        input[cursor + 4] == kGlslStd450Fma)
      throw std::runtime_error(
          "Correctness SPIR-V already contains a fused multiply-add");
    cursor += word_count;
  }
  if (insertion == input.size()) {
    for (std::size_t cursor = 5; cursor < input.size();) {
      const auto word_count = static_cast<std::uint16_t>(input[cursor] >> 16U);
      const auto opcode = static_cast<std::uint16_t>(input[cursor] & 0xffffU);
      if (opcode >= 19) {
        insertion = cursor;
        break;
      }
      cursor += word_count;
    }
  }
  if (insertion == input.size())
    throw std::runtime_error("SPIR-V has no annotation insertion boundary");

  std::vector<std::uint32_t> output;
  output.reserve(input.size() + targets.size() * 3);
  output.insert(output.end(), input.begin(), input.begin() + insertion);
  for (const auto target : targets) {
    if (decorated.contains(target))
      continue;
    output.push_back((3U << 16U) | kOpDecorate);
    output.push_back(target);
    output.push_back(kDecorationNoContraction);
  }
  output.insert(output.end(), input.begin() + insertion, input.end());
  return output;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <input.spv> <output.spv>\n";
    return 2;
  }
  try {
    write_words(argv[2], apply_correctness_contract(read_words(argv[1])));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "SPIR-V numeric contract failed: " << error.what() << '\n';
    return 1;
  }
}
