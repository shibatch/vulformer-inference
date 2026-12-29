#pragma once
#include "tokenizer.hpp"
#include <vector>
#include <string>

class GenericTokenizer : public Tokenizer {
public:
    GenericTokenizer() = default;
    ~GenericTokenizer() override = default;

    std::vector<int> encode(const std::string& text, bool bos, bool eos) override;
    std::string decode(int prev_token, int token) override;
    int get_vocab_size() const override { return vocab_size; }
    int get_bos_id() const override { return bos_id; }
    int get_eos_id() const override { return eos_id; }
    bool is_eos(int token_id) const override;
    bool token_is_special(int token) const override {
        return Tokenizer::token_is_special(token) ||
               (token >= 0 && static_cast<std::size_t>(token) < is_special.size() && is_special[token]);
    }
    std::string get_chat_template() const override { return chat_template; }
    const std::vector<std::string>& vocabulary_pieces() const noexcept { return vocab; }

protected:
    struct TokenIndex {
        std::string str;
        int id;

        bool operator<(const TokenIndex& other) const {
            return str < other.str;
        }
    };

    std::vector<std::string> vocab;
    std::vector<float> vocab_scores;
    std::vector<int> token_types;
    std::vector<bool> is_special;
    std::vector<bool> lstrip_special;
    std::vector<bool> rstrip_special;
    std::vector<int> special_token_ids;
    std::vector<TokenIndex> sorted_vocab;
    int vocab_size = 0;
    unsigned int max_token_length = 0;
    bool has_space_symbol = false;
    bool add_dummy_prefix = false;
    int bos_id = 1, eos_id = 2;
    std::vector<int> eos_ids;
    std::string chat_template;

    int str_lookup(const std::string& str);
    void build_sorted_vocab();
};
