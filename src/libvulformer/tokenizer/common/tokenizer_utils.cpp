#include "tokenizer/common/tokenizer_utils.hpp"
#include "text/utf8/utf8.hpp"
#include <algorithm>
#include <iomanip>
#include <sstream>

namespace vulformer {

std::map<unsigned char, std::string> get_byte_to_unicode() {
    std::map<unsigned char, int> byte_to_cp;
    int n = 0;

    for (int b = 33; b <= 126; ++b) byte_to_cp[(unsigned char)b] = b;
    for (int b = 161; b <= 172; ++b) byte_to_cp[(unsigned char)b] = b;
    for (int b = 174; b <= 255; ++b) byte_to_cp[(unsigned char)b] = b;

    for (int b = 0; b < 256; ++b) {
        if (byte_to_cp.find((unsigned char)b) == byte_to_cp.end()) {
            byte_to_cp[(unsigned char)b] = 256 + n++;
        }
    }

    std::map<unsigned char, std::string> mapping;
    for (int b = 0; b < 256; ++b) {
        int cp = byte_to_cp[(unsigned char)b];
        std::string s;
        vulformer::text::utf8::append_scalar(s, static_cast<std::uint32_t>(cp));
        mapping[(unsigned char)b] = s;
    }
    return mapping;
}

std::map<std::string, unsigned char> get_unicode_to_byte() {
    auto b2u = get_byte_to_unicode();
    std::map<std::string, unsigned char> u2b;
    for (auto const& [b, u] : b2u) {
        u2b[u] = b;
    }
    return u2b;
}

uint32_t decode_utf8(const std::string& str, size_t& i) {
    if (i >= str.length()) return 0;
    unsigned char c = str[i];
    if (c < 0x80) {
        i += 1;
        return c;
    } else if ((c & 0xE0) == 0xC0) {
        if (i + 1 >= str.length()) { i += 1; return 65533; }
        uint32_t cp = ((c & 0x1F) << 6) | (str[i+1] & 0x3F);
        i += 2;
        return cp;
    } else if ((c & 0xF0) == 0xE0) {
        if (i + 2 >= str.length()) { i += 1; return 65533; }
        uint32_t cp = ((c & 0x0F) << 12) | ((str[i+1] & 0x3F) << 6) | (str[i+2] & 0x3F);
        i += 3;
        return cp;
    } else if ((c & 0xF4) == 0xF0) {
        if (i + 3 >= str.length()) { i += 1; return 65533; }
        uint32_t cp = ((c & 0x07) << 18) | ((str[i+1] & 0x3F) << 12) | ((str[i+2] & 0x3F) << 6) | (str[i+3] & 0x3F);
        i += 4;
        return cp;
    }
    i += 1;
    return 65533;
}

int get_cp_class(uint32_t cp) {
    if (cp == ' ' || cp == '\n' || cp == '\r' || cp == '\t') return 0; // Space
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return 1; // Letter
    if (cp >= '0' && cp <= '9') return 2; // Number
    if (cp < 0x80) return 3; // Other ASCII punctuation/symbols
    if (cp >= 0x300 && cp <= 0x36F) return 3; // Combining Diacritical Marks
    return 1; // Global alphabetic character fallback
}

std::vector<std::string> chunk_raw_text(const std::string& normal_text) {
    struct CPInfo { uint32_t cp; size_t start; size_t len; int cls; };
    std::vector<CPInfo> cps;
    size_t idx = 0;
    while (idx < normal_text.length()) {
        size_t start = idx;
        uint32_t cp = decode_utf8(normal_text, idx);
        cps.push_back({cp, start, idx - start, get_cp_class(cp)});
    }

    std::vector<std::string> chunks;
    size_t c_i = 0;
    while (c_i < cps.size()) {
        if (cps[c_i].cls == 0) {
            if (cps[c_i].cp == ' ' && c_i + 1 < cps.size() && cps[c_i + 1].cls != 0) {
                int next_cls = cps[c_i + 1].cls;
                std::string chunk = normal_text.substr(cps[c_i].start, cps[c_i].len);
                c_i++;
                while (c_i < cps.size() && cps[c_i].cls == next_cls) {
                    chunk += normal_text.substr(cps[c_i].start, cps[c_i].len);
                    c_i++;
                }
                chunks.push_back(chunk);
            } else {
                std::string chunk = normal_text.substr(cps[c_i].start, cps[c_i].len);
                int first_cp = cps[c_i].cp;
                c_i++;
                if (first_cp == ' ') {
                    while (c_i < cps.size() && cps[c_i].cp == ' ') {
                        chunk += normal_text.substr(cps[c_i].start, cps[c_i].len);
                        c_i++;
                    }
                }
                chunks.push_back(chunk);
            }
        } else {
            int cur_cls = cps[c_i].cls;
            std::string chunk = "";
            while (c_i < cps.size() && cps[c_i].cls == cur_cls) {
                chunk += normal_text.substr(cps[c_i].start, cps[c_i].len);
                c_i++;
            }
            chunks.push_back(chunk);
        }
    }
    return chunks;
}

bool is_hf_whitespace(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

SpecialTokenMatch find_best_special_token(
    const std::string& text,
    size_t start_pos,
    int vocab_size,
    const std::vector<std::string>& vocab,
    const std::vector<bool>& is_special,
    const std::vector<bool>& lstrip_special,
    const std::vector<bool>& rstrip_special
) {
    int best_id = -1;
    size_t best_match_end = 0;
    size_t best_content_len = 0;

    for (int id = 0; id < vocab_size; ++id) {
        if (!is_special[id] || vocab[id].empty()) continue;
        const std::string& spec_str = vocab[id];

        bool lstrip = id < (int)lstrip_special.size() ? lstrip_special[id] : false;
        bool rstrip = id < (int)rstrip_special.size() ? rstrip_special[id] : false;

        size_t content_pos = start_pos;
        if (lstrip) {
            while (content_pos < text.length() && is_hf_whitespace(text[content_pos])) {
                if (content_pos + spec_str.length() <= text.length() &&
                    text.compare(content_pos, spec_str.length(), spec_str) == 0) {
                    break;
                }
                content_pos++;
            }
        }

        if (content_pos + spec_str.length() <= text.length() &&
            text.compare(content_pos, spec_str.length(), spec_str) == 0) {

            size_t match_end = content_pos + spec_str.length();
            if (rstrip) {
                while (match_end < text.length() && is_hf_whitespace(text[match_end])) {
                    match_end++;
                }
            }

            if (spec_str.length() > best_content_len ||
                (spec_str.length() == best_content_len && match_end > best_match_end)) {
                best_content_len = spec_str.length();
                best_match_end = match_end;
                best_id = id;
            }
        }
    }

    return {best_id, best_match_end};
}

std::string map_to_unicode(const std::string& input, const std::map<unsigned char, std::string>& byte_to_unicode) {
    std::string mapped = "";
    for (unsigned char c : input) {
        mapped += byte_to_unicode.at(c);
    }
    return mapped;
}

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
) {
    if (byte_to_unicode.empty()) {
        return base_encode(text, bos, eos);
    }

    std::vector<TextSegment> segments;
    size_t i = 0;
    while (i < text.length()) {
        auto match = find_best_special_token(text, i, vocab_size, vocab, is_special, lstrip_special, rstrip_special);

        if (match.id != -1) {
            segments.push_back({true, match.id, ""});
            i = match.match_end;
        } else {
            if (segments.empty() || segments.back().is_special) {
                segments.push_back({false, -1, std::string(1, text[i])});
            } else {
                segments.back().text += text[i];
            }
            i++;
        }
    }

    std::vector<int> final_tokens;
    for (size_t s_idx = 0; s_idx < segments.size(); ++s_idx) {
        if (segments[s_idx].is_special) {
            final_tokens.push_back(segments[s_idx].id);
        } else {
            std::vector<std::string> chunks = chunk_raw_text(segments[s_idx].text);

            for (size_t k = 0; k < chunks.size(); ++k) {
                std::string mapped_text = map_to_unicode(chunks[k], byte_to_unicode);

                std::string final_text;
                for (size_t m = 0; m < mapped_text.length(); ) {
                    unsigned char c1 = (unsigned char)mapped_text[m];
                    if (m + 1 < mapped_text.length()) {
                        unsigned char c2 = (unsigned char)mapped_text[m+1];
                        if (c1 == 0xc4 && c2 == 0xa0) { final_text += "\xe2\x96\x81"; m += 2; continue; }
                        if (c1 == 0xc4 && c2 == 0x8a) { final_text += "\n"; m += 2; continue; }
                    }
                    final_text += mapped_text[m]; m++;
                }

                auto chunk_tokens = base_encode(final_text, (s_idx == 0 && k == 0 && bos), (s_idx == segments.size() - 1 && k == chunks.size() - 1 && eos));
                final_tokens.insert(final_tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
            }
        }
    }
    return final_tokens;
}

std::string decode_gpt2_style(const std::string& piece, const std::map<std::string, unsigned char>& unicode_to_byte) {
    std::string decoded = "";
    for (size_t i = 0; i < piece.length(); ) {
        bool matched = false;
        for (size_t len = 4; len >= 1; --len) {
            if (i + len <= piece.length()) {
                std::string sub = piece.substr(i, len);
                auto it = unicode_to_byte.find(sub);
                if (it != unicode_to_byte.end()) {
                    decoded += (char)it->second;
                    i += len;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            decoded += piece[i];
            i++;
        }
    }
    return decoded;
}

std::string decode_shared(
    int prev_token,
    int token,
    int vocab_size,
    const std::vector<std::string>& vocab,
    bool has_space_symbol,
    const std::map<std::string, unsigned char>& unicode_to_byte,
    std::function<std::string(int, int)> base_decode
) {
    if (token < 0 || token >= vocab_size) return "";
    
    // 1. 各トークナイザー固有の下位デコード処理（存在すれば）を最優先で実行
    std::string piece = "";
    if (base_decode) {
        piece = base_decode(prev_token, token);
    }
    if (piece.empty() && token < (int)vocab.size()) {
        piece = vocab[token];
    }

    if (unicode_to_byte.empty()) {
        // 【A. 純粋 SentencePiece モードの共通共通後処理】
        // ▁ (\xe2\x96\x81) を安全に半角スペースに一括置換
        std::string result = "";
        for (size_t i = 0; i < piece.length(); ) {
            if (i + 2 < piece.length() && 
                (unsigned char)piece[i] == 0xe2 && 
                (unsigned char)piece[i+1] == 0x96 && 
                (unsigned char)piece[i+2] == 0x81) {
                result += " "; i += 3;
            } else {
                result += piece[i]; i++;
            }
        }
        // 先頭トークンのダミープレフィックス除去
        if (has_space_symbol && prev_token == -1 && !result.empty() && result[0] == ' ') {
            result.erase(0, 1);
        }
        piece = result;
    } else {
        // 【B. ByteLevel / GPT-2 モードの共通後処理】
        // GGUF側で ▁ に事前名寄せされているケースを想定し、
        // 文字列内に ▁ や \n の残骸があれば、逆写像が発火するように本来の Ġ や Ċ へと安全に差し戻す
        std::string restored = "";
        for (size_t i = 0; i < piece.length(); ) {
            if (i + 2 < piece.length() && 
                (unsigned char)piece[i] == 0xe2 && 
                (unsigned char)piece[i+1] == 0x96 && 
                (unsigned char)piece[i+2] == 0x81) {
                restored += "\xc4\xa0"; i += 3; // Ġ
            } else if (piece[i] == '\n') {
                restored += "\xc4\x8a"; i += 1; // Ċ
            } else {
                restored += piece[i]; i++;
            }
        }
        // 本来の写像文字に戻った状態で、一気に生の1バイト配列へと一括逆写像をかける
        piece = decode_gpt2_style(restored, unicode_to_byte);
    }

    // 3. バイトフォールバック表現 <0xXX> の最終復元
    if (piece.length() == 6 && piece.substr(0, 3) == "<0x" && piece.back() == '>') {
        unsigned int val;
        if (sscanf(piece.c_str(), "<0x%02X>", &val) == 1) {
            char buf[2] = {(char)val, '\0'};
            return std::string(buf);
        }
    }

    return piece;
}

} // namespace vulformer
