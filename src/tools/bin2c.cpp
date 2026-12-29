#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <iomanip>
#include <cstdint>
#include <cstring>

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_header> <variable_name>" << std::endl;
        return 1;
    }

    std::string input_path = argv[1];
    std::string output_header = argv[2];
    std::string var_name = argv[3];

    std::ifstream input(input_path, std::ios::binary);
    if (!input) {
        std::cerr << "Failed to open input file: " << input_path << std::endl;
        return 1;
    }

    std::vector<char> buffer((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    input.close();

    if (buffer.size() % 4 != 0) {
        std::cerr << "Error: SPIR-V file size (" << buffer.size() << ") must be a multiple of 4 bytes." << std::endl;
        return 1;
    }

    size_t word_count = buffer.size() / 4;
    std::vector<uint32_t> words(word_count);
    for (size_t i = 0; i < word_count; ++i) {
        uint32_t word = 0;
        std::memcpy(&word, buffer.data() + i * 4, 4);
        words[i] = word;
    }

    std::ofstream output(output_header);
    if (!output) {
        std::cerr << "Failed to open output file: " << output_header << std::endl;
        return 1;
    }

    output << "#pragma once\n\n";
    output << "#include <cstdint>\n";
    output << "#include <array>\n\n";
    output << "inline constexpr std::array<uint32_t, " << std::dec << word_count << "> " << var_name << " = {\n";

    for (size_t i = 0; i < word_count; ++i) {
        output << "0x" << std::hex << std::setw(8) << std::setfill('0') << words[i] << "u";
        if (i < word_count - 1) {
            output << ", ";
        }
        if ((i + 1) % 6 == 0) {
            output << "\n";
        }
    }

    output << "\n};\n";

    return 0;
}
