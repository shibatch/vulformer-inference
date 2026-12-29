#pragma once
#include <string>
#include <vector>
#include <map>
#include <cstdint>
#include <functional>

namespace vulformer {

struct TextSegment {
    bool is_special;
    int id;
    std::string text;
};

std::map<unsigned char, std::string> get_byte_to_unicode();
std::map<std::string, unsigned char> get_unicode_to_byte();
uint32_t decode_utf8(const std::string& str, size_t& i);
int get_cp_class(uint32_t cp);
std::vector<std::string> chunk_raw_text(const std::string& normal_text);
bool is_hf_whitespace(char c);

struct SpecialTokenMatch {
    int id;
    size_t match_end;
};

SpecialTokenMatch find_best_special_token(
    const std::string& text,
    size_t start_pos,
    int vocab_size,
    const std::vector<std::string>& vocab,
    const std::vector<bool>& is_special,
    const std::vector<bool>& lstrip_special,
    const std::vector<bool>& rstrip_special
);

std::string map_to_unicode(const std::string& input, const std::map<unsigned char, std::string>& byte_to_unicode);
std::string decode_gpt2_style(const std::string& piece, const std::map<std::string, unsigned char>& unicode_to_byte);

std::vector<int> encode_shared(
    const std::string& text,
    bool bos,
    bool eos,
    int vocab_size,
    const std::vector<std::string>& vocab,
    const std::vector<bool>& is_special,
    const std::vector<bool>& lstrip_special,
    const std::vector<bool>& rstrip_special,
    const std::map<unsigned char, std::string>& byte_to_unicode,
    std::function<std::vector<int>(const std::string&, bool, bool)> base_encode
);

std::string decode_shared(
    int prev_token,
    int token,
    int vocab_size,
    const std::vector<std::string>& vocab,
    bool has_space_symbol,
    const std::map<std::string, unsigned char>& unicode_to_byte,
    std::function<std::string(int, int)> base_decode
);

} // namespace vulformer
