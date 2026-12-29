#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>
#include <memory>
#include <filesystem>
#include "model/hf/hf_tokenizer.hpp"
#include "model/gguf/gguf_tokenizer.hpp"
#include "gguf_model.hpp"

void print_usage(const char* prog_name) {
    std::cerr << "Usage: " << prog_name << " --tokenizer <tokenizer.json|model.gguf> --input <input.txt> --output <output.txt> [--bos] [--eos]\n";
}

int main(int argc, char* argv[]) {
    std::string tokenizer_path;
    std::string input_path;
    std::string output_path;
    bool bos = false;
    bool eos = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--tokenizer" && i + 1 < argc) {
            tokenizer_path = argv[++i];
        } else if (arg == "--input" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else if (arg == "--bos") {
            bos = true;
        } else if (arg == "--eos") {
            eos = true;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    if (tokenizer_path.empty() || input_path.empty() || output_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        std::unique_ptr<Tokenizer> tokenizer;

        if (tokenizer_path.ends_with(".json")) {
            tokenizer = std::make_unique<HFTokenizer>(tokenizer_path);
        } else if (tokenizer_path.ends_with(".gguf")) {
            auto model = std::make_unique<GGUFModel>();
            model->load(tokenizer_path);
            tokenizer = std::make_unique<GGUFTokenizer>(*model);
        } else {
            std::cerr << "Error: Unsupported tokenizer format: " << tokenizer_path << "\n";
            return 1;
        }

        std::ifstream input_file(input_path);
        if (!input_file.is_open()) {
            std::cerr << "Error: Could not open input file: " << input_path << "\n";
            return 1;
        }

        std::stringstream buffer;
        buffer << input_file.rdbuf();
        std::string text = buffer.str();

        std::vector<int> tokens = tokenizer->encode(text, bos, eos);

        std::ofstream output_file(output_path);
        if (!output_file.is_open()) {
            std::cerr << "Error: Could not open output file: " << output_path << "\n";
            return 1;
        }

        for (size_t i = 0; i < tokens.size(); ++i) {
            output_file << tokens[i] << (i == tokens.size() - 1 ? "" : " ");
        }
        output_file << "\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
