#include "karpathy_tokenizer.hpp"
#include "debug_utils.hpp"
#include "io/file/file_io.hpp"
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>

KarpathyTokenizer::KarpathyTokenizer(const std::string& path, int vocab_size) {
    if (vocab_size <= 0) {
        throw std::runtime_error("Tokenizer vocabulary size must be positive.");
    }
    this->vocab_size = vocab_size;
    vocab.resize(vocab_size);
    vocab_scores.resize(vocab_size);

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open Karpathy tokenizer: " + path);
    }

    if (vulformer::file_io::read_exact(
            vulformer::file_io::BorrowedSeekableInput(file),
            std::as_writable_bytes(std::span(&max_token_length, 1))) !=
        vulformer::file_io::FileReadFailure::None) {
        throw std::runtime_error("Failed to read max_token_length from: " + path);
    }

    int len;
    for (int i = 0; i < vocab_size; i++) {
        if (vulformer::file_io::read_exact(
                vulformer::file_io::BorrowedSeekableInput(file),
                std::as_writable_bytes(std::span(&vocab_scores[i], 1))) !=
            vulformer::file_io::FileReadFailure::None) {
            throw std::runtime_error("Failed to read vocab score at index " + std::to_string(i) + " from: " + path);
        }
#ifdef DEBUG
        vulformer_debug_check_floats(&vocab_scores[i], 1, path, "Tokenizer Scores");
#endif
        if (vulformer::file_io::read_exact(
                vulformer::file_io::BorrowedSeekableInput(file),
                std::as_writable_bytes(std::span(&len, 1))) !=
            vulformer::file_io::FileReadFailure::None) {
            throw std::runtime_error("Failed to read token length at index " + std::to_string(i) + " from: " + path);
        }
        std::string s(len, '\0');
        if (s.empty() ||
            vulformer::file_io::read_exact(
                vulformer::file_io::BorrowedSeekableInput(file),
                std::as_writable_bytes(std::span(s))) !=
                vulformer::file_io::FileReadFailure::None) {
            throw std::runtime_error("Failed to read token string at index " + std::to_string(i) + " from: " + path);
        }
        vocab[i] = s;
    }
    add_dummy_prefix = true; // Karpathy style models (Llama 2) require dummy prefix
    build_sorted_vocab();
}
