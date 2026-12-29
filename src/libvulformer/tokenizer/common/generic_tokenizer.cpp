#include "tokenizer/common/generic_tokenizer.hpp"
#include "text/utf8/utf8.hpp"
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <sstream>
#include <stdexcept>

int GenericTokenizer::str_lookup(const std::string& str) {
    TokenIndex key = {str, 0};
    auto it = std::lower_bound(sorted_vocab.begin(), sorted_vocab.end(), key);
    if (it != sorted_vocab.end() && it->str == str) {
        return it->id;
    }
    return -1;
}

void GenericTokenizer::build_sorted_vocab() {
    if (vocab.empty()) {
        throw std::runtime_error("Tokenizer vocabulary must not be empty.");
    }
    if (vocab_size <= 0) {
        throw std::runtime_error("Tokenizer vocabulary size must be positive.");
    }
    sorted_vocab.clear();
    special_token_ids.clear();
    if (is_special.size() != (size_t)vocab_size) {
        is_special.resize(vocab_size, false);
    }
    if (lstrip_special.size() != (size_t)vocab_size) {
        lstrip_special.resize(vocab_size, false);
    }
    if (rstrip_special.size() != (size_t)vocab_size) {
        rstrip_special.resize(vocab_size, false);
    }
    has_space_symbol = false;
    max_token_length = 0;
    for (int i = 0; i < vocab_size; i++) {
        sorted_vocab.push_back({vocab[i], i});
        if (vocab[i].length() > max_token_length) {
            max_token_length = (unsigned int)vocab[i].length();
        }
        if (is_special[i]) {
            if (!vocab[i].empty()) {
                special_token_ids.push_back(i);
            }
        }
        // Check for U+2581 (GGUF space replacement character)
        if (!has_space_symbol && vocab[i].find("\xe2\x96\x81") != std::string::npos) {
            has_space_symbol = true;
        }
    }
    std::sort(sorted_vocab.begin(), sorted_vocab.end());
    // Sort special token IDs by content length (descending) for greedy matching
    std::sort(special_token_ids.begin(), special_token_ids.end(), [&](int a, int b) {
        return vocab[a].length() > vocab[b].length();
    });
}

std::vector<int> GenericTokenizer::encode(const std::string& text, bool bos, bool eos) {
    if (vocab.empty() || vocab_size == 0) {
        throw std::runtime_error("Tokenizer vocabulary is empty. Cannot encode text.");
    }
    std::vector<int> tokens;
    std::string normalized_text = text;

    // Check if the raw text already starts with an explicit special token (e.g., <|im_start|>)
    bool starts_with_special = false;
    for (int sid : special_token_ids) {
        if (sid < 0 || sid >= vocab_size) continue;
        const std::string& s = vocab[sid];
        if (!s.empty() && normalized_text.length() >= s.length() &&
            normalized_text.compare(0, s.length(), s) == 0) {
            starts_with_special = true;
            break;
        }
    }

    if (has_space_symbol) {
        // Handle dummy prefix (add_dummy_prefix=True for SentencePiece/Gemma)
        if (bos && add_dummy_prefix && !starts_with_special) {
            if (!normalized_text.empty()) {
                bool starts_with_space = (normalized_text[0] == ' ');
                bool starts_with_u2581 = (normalized_text.length() >= 3 &&
                                         (unsigned char)normalized_text[0] == 0xe2 &&
                                         (unsigned char)normalized_text[1] == 0x96 &&
                                         (unsigned char)normalized_text[2] == 0x81);
                if (!starts_with_space && !starts_with_u2581) {
                    bool starts_with_special = false;
                    for (int sid : special_token_ids) {
                        if (sid < 0 || sid >= vocab_size) continue;
                        const std::string& s = vocab[sid];
                        if (!s.empty() && normalized_text.length() >= s.length() &&
                            normalized_text.compare(0, s.length(), s) == 0) {
                            starts_with_special = true;
                            break;
                        }
                    }
                    if (!starts_with_special) {
                        normalized_text = "\xe2\x96\x81" + normalized_text;
                    }
                }
            } else {
                normalized_text = "\xe2\x96\x81";
            }
        }

        // Replace all spaces with U+2581 - ALWAYS for SentencePiece models
        std::string replaced;
        for (size_t i = 0; i < normalized_text.length(); ++i) {
            if (normalized_text[i] == ' ') {
                replaced += "\xe2\x96\x81";
            } else {
                replaced += normalized_text[i];
            }
        }
        normalized_text = replaced;
    }

    if (bos && !starts_with_special && bos_id != -1) {
        tokens.push_back(bos_id);
    }

    // Initial decomposition: decompose into smallest units (UTF-8 chars or byte fallbacks)
    for (size_t i = 0; i < normalized_text.length(); ) {
        // 1. Greedy match for SPECIAL/ADDED tokens (highest priority)
        int best_special_id = -1;
        size_t best_special_len = 0;
        for (int sid : special_token_ids) {
            if (sid < 0 || sid >= vocab_size) continue;
            const std::string& s = vocab[sid];
            if (normalized_text.length() - i >= s.length() &&
                normalized_text.compare(i, s.length(), s) == 0) {
                best_special_id = sid;
                best_special_len = s.length();
                break; // special_token_ids is already sorted by length descending
            }
        }

        if (best_special_id != -1) {
             tokens.push_back(best_special_id);
             i += best_special_len;
             continue;
        }

        // 2. Identify the next UTF-8 character
        const auto c = static_cast<unsigned char>(normalized_text[i]);
        size_t len = vulformer::text::utf8::structural_sequence_width(c);
        if (len == 0)
          len = 1;

        if (i + len > normalized_text.length()) len = normalized_text.length() - i;
        std::string sub = normalized_text.substr(i, len);

        // 3. Try to find the UTF-8 character in the vocabulary (as a NORMAL token)
        int id = str_lookup(sub);
        if (id != -1 && (id < 0 || id >= vocab_size || !is_special[id])) {
            tokens.push_back(id);
            i += len;
            continue;
        }

        // 4. Character-level fallback: decompose the character into its constituent bytes
        for (size_t j = 0; j < len; ++j) {
            unsigned char b = (unsigned char)normalized_text[i + j];
            std::string b_str(1, (char)b);

            // 4a. Try byte-as-character (if in vocab and NOT special)
            int fid_single = str_lookup(b_str);
            if (fid_single != -1 && (fid_single < 0 || fid_single >= vocab_size || !is_special[fid_single])) {
                tokens.push_back(fid_single);
                continue;
            }

            // 4b. Try hexadecimal byte fallback <0xXX>
            std::stringstream ss;
            ss << "<0x" << std::uppercase << std::hex << std::setw(2) << std::setfill('0') << (int)b << ">";
            int fid = str_lookup(ss.str());
            if (fid != -1 && (fid < 0 || fid >= vocab_size || !is_special[fid])) {
                tokens.push_back(fid);
                continue;
            }

            // 4c. Try Karpathy-style byte tokens (offset 3)
            int fallback_id = (int)b + 3;
            if (fallback_id < vocab_size && (fallback_id < 0 || !is_special[fallback_id])) {
                tokens.push_back(fallback_id);
            } else {
                // 4d. Final resort: UNK token (0)
                tokens.push_back(0);
            }
        }
        i += len;
    }

    // BPE merge: prioritized bottom-up merging
    while (tokens.size() >= 2) {
        float best_score = -1e20f;
        int best_pair_id = -1;
        int left_id_best = -1;
        int right_id_best = -1;

        for (size_t i = 0; i < tokens.size() - 1; ++i) {
            if (is_special[tokens[i]] || is_special[tokens[i+1]]) continue;
            std::string combined = vocab[tokens[i]] + vocab[tokens[i+1]];
            int id = str_lookup(combined);
            if (id != -1 && id != bos_id && id != eos_id && !is_special[id] && vocab_scores[id] > best_score) {
                best_score = vocab_scores[id];
                best_pair_id = id;
                left_id_best = tokens[i];
                right_id_best = tokens[i+1];
            }
        }

        if (best_pair_id == -1) break;

        // Merge all non-overlapping occurrences of the SPECIFIC ID PAIR found
        std::vector<int> next_tokens;
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i < tokens.size() - 1 && tokens[i] == left_id_best && tokens[i+1] == right_id_best) {
                next_tokens.push_back(best_pair_id);
                i++;
            } else {
                next_tokens.push_back(tokens[i]);
            }
        }
        tokens = std::move(next_tokens);
    }

    if (eos && eos_id != -1) tokens.push_back(eos_id);

    return tokens;
}

bool GenericTokenizer::is_eos(int token_id) const {
    if (token_id == eos_id) return true;
    for (int id : eos_ids) {
        if (token_id == id) return true;
    }
    return false;
}

std::string GenericTokenizer::decode(int prev_token, int token) {
    if (token < 0 || token >= vocab_size) return "";
    std::string piece = vocab[token];

    // Replace GGUF space replacement character U+2581 ( )
    std::string result = "";
    for (size_t i = 0; i < piece.length(); ) {
        if (i + 2 < piece.length() && (unsigned char)piece[i] == 0xe2 && (unsigned char)piece[i+1] == 0x96 && (unsigned char)piece[i+2] == 0x81) {
            result += " ";
            i += 3;
        } else {
            result += piece[i];
            i++;
        }
    }

    if (has_space_symbol && prev_token == -1 && !result.empty() && piece.length() >= 3 && (unsigned char)piece[0] == 0xe2 && (unsigned char)piece[1] == 0x96 && (unsigned char)piece[2] == 0x81) {
        result.erase(0, 1);
    }
    piece = result;

    // Handle byte fallback <0xXX>
    if (piece.length() == 6 && piece.substr(0, 3) == "<0x" && piece.back() == '>') {
        unsigned int val;
        if (sscanf(piece.c_str(), "<0x%02X>", &val) == 1) {
            char buf[2];
            buf[0] = (char)val;
            buf[1] = '\0';
            return std::string(buf);
        }
    }

    // Karpathy style byte tokens (offset 3)
    if (token >= 3 && token < 259 && vocab[token].empty()) {
        char buf[2];
        buf[0] = (char)(token - 3);
        buf[1] = '\0';
        return std::string(buf);
    }

    return piece;
}
