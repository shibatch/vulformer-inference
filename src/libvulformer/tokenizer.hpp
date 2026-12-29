#pragma once
#include <memory>
#include <optional>
#include <cstdint>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer {

struct ChatTemplateSpecialToken {
  std::string name;
  std::string value;
};

// An immutable candidate effect; its bytes borrow the decoder's opt-in scratch
// until the next preview or decoder mutation. No committed state is advanced.
class ExactTokenPreview final {
public:
  ExactTokenPreview(std::string_view bytes, bool can_end,
                    std::string_view pending_utf8 = {},
                    bool pending_known = false) noexcept
      : bytes_(bytes), can_end_(can_end), pending_utf8_(pending_utf8),
        pending_known_(pending_known) {}
  std::string_view bytes() const noexcept { return bytes_; }
  bool can_end() const noexcept { return can_end_; }
  std::string_view pending_utf8() const noexcept { return pending_utf8_; }
  bool pending_utf8_known() const noexcept { return pending_known_; }

private:
  const std::string_view bytes_;
  const bool can_end_;
  const std::string_view pending_utf8_;
  const bool pending_known_;
};

// Borrowed, synchronous prefix-pruned enumeration. Prefix bytes are canonical
// candidate effects, not raw vocabulary spellings. nullopt/false callbacks
// abort without changing committed decoding; traversal scratch is prepared
// separately before request admission. Views expire on the next preview.
struct CanonicalCandidateVisitor {
  void *const context;
  std::optional<bool> (*const prefix)(void *, ExactTokenPreview);
  bool (*const token)(void *, int);
};

class ExactDecodedTextState {
public:
  virtual ~ExactDecodedTextState() = default;
  virtual void append(int token) = 0;
  virtual void finish() = 0;
  virtual std::string_view official_text() const noexcept = 0;
  virtual std::string_view stable_text() const noexcept = 0;
  // Reserve candidate scratch before admission. Ordinary decoding never calls
  // this and retains its existing allocation/streaming path.
  virtual void enable_previews() = 0;
  virtual ExactTokenPreview preview(int token) = 0;
  // Optional optimization: unavailable profiles keep canonical preview, never
  // reinterpret their tokens through an unrelated static byte decoder.
  virtual bool prepare_candidate_index() { return false; }
  virtual bool visit_candidates(const CanonicalCandidateVisitor &) { return false; }
  virtual bool can_end() const noexcept = 0;
  virtual std::uint64_t generation() const noexcept = 0;
};

} // namespace vulformer

class Tokenizer {
public:
  virtual ~Tokenizer() = default;

  // Encode input text into token IDs
  virtual std::vector<int> encode(const std::string &text, bool bos,
                                  bool eos) = 0;

  // Tokenize text rendered from the model's declared chat template. Unlike
  // ordinary user text, rendered text may contain declared control tokens.
  virtual std::vector<int> encode_chat_template(const std::string &text,
                                                bool add_special_tokens) {
    return encode(text, add_special_tokens, add_special_tokens);
  }

  // Decode token ID back into a string representation
  virtual std::string decode(int prev_token, int token) = 0;

  virtual int get_vocab_size() const = 0;
  virtual int get_bos_id() const = 0;
  virtual int get_eos_id() const = 0;
  virtual bool is_eos(int token_id) const = 0;
  virtual std::string get_chat_template() const = 0;
  virtual std::string get_unk_token() const { return {}; }
  virtual std::vector<vulformer::ChatTemplateSpecialToken>
  chat_template_special_tokens() const {
    return {};
  }
  virtual std::string loaded_semantic_identity() const { return {}; }

  virtual bool owns_exact_semantics() const noexcept { return false; }
  virtual std::unique_ptr<vulformer::ExactDecodedTextState>
  make_exact_decode_state(std::size_t, std::size_t, bool = true) const {
    return {};
  }
  virtual std::unique_ptr<vulformer::ExactDecodedTextState>
  make_chat_decode_state(std::size_t maximum_tokens, std::size_t maximum_text_bytes,
                         std::span<const int>) const {
    return make_exact_decode_state(maximum_tokens, maximum_text_bytes, false);
  }
  virtual std::string decode_exact(const std::vector<int> &,
                                   bool = true) const {
    throw std::logic_error("tokenizer has no exact output authority");
  }
  virtual std::string decode_chat_control(int token) const {
    return decode_exact({token}, false);
  }
  virtual std::size_t maximum_decoded_bytes_per_token() const noexcept {
    return 0;
  }
  virtual const std::set<int> &exact_eos_ids() const {
    static const std::set<int> none;
    return none;
  }
  virtual const std::set<int> &exact_suppressed_ids() const {
    static const std::set<int> none;
    return none;
  }
  virtual bool contains_exact_token(int token) const noexcept {
    return token >= 0 && token < get_vocab_size();
  }
  // Token roles are immutable tokenizer metadata. Constraints may opt into
  // legal controls but cannot make an absent/forbidden token generation-legal.
  virtual bool token_is_special(int token) const {
    return token == get_bos_id() || is_eos(token);
  }
  virtual bool token_is_generation_legal(int token) const {
    return contains_exact_token(token) && !exact_suppressed_ids().contains(token);
  }
};
