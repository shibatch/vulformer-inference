#include "qwen3_relevance_profile.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "model_utils.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace vulformer {
namespace {
constexpr std::string_view prefix =
    "<|im_start|>system\nJudge whether the Document meets the requirements "
    "based "
    "on the Query and the Instruct provided. Note that the answer can only be "
    "\"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n";
constexpr std::string_view suffix =
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
constexpr std::string_view retrieval_instruction =
    "Given a web search query, retrieve relevant passages that answer the "
    "query";
} // namespace

std::shared_ptr<const Qwen3RelevanceProfile>
Qwen3RelevanceProfile::bind(Tokenizer &tokenizer,
                            const TransformerWeightParameter &weight,
                            float logit_softcap) {
  if (!tokenizer.owns_exact_semantics())
    return {};
  // Controls must be indivisible render tokens, not coincidentally
  // similar ordinary text. Labels must be the exact one-token output choices.
  for (const auto control : {"<|im_start|>", "<|im_end|>"}) {
    const auto encoded = tokenizer.encode_chat_template(control, false);
    if (encoded.size() != 1 ||
        tokenizer.decode_exact(encoded, false) != control)
      return {};
  }
  const auto no = tokenizer.encode("no", false, false);
  const auto yes = tokenizer.encode("yes", false, false);
  if (no.size() != 1 || yes.size() != 1 || no == yes ||
      tokenizer.decode_exact(no, false) != "no" ||
      tokenizer.decode_exact(yes, false) != "yes")
    return {};
  if (no[0] < 0 || yes[0] < 0 ||
      static_cast<std::size_t>(std::max(no[0], yes[0])) >= weight.logical_n())
    return {};
  const auto width = weight.logical_k();
  if (!width ||
      width > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::length_error(
        "binary relevance hidden width is not representable");
  auto result =
      std::shared_ptr<Qwen3RelevanceProfile>(new Qwen3RelevanceProfile);
  const auto encoded_prefix =
      tokenizer.encode_chat_template(std::string(prefix), false);
  const auto encoded_suffix =
      tokenizer.encode_chat_template(std::string(suffix), false);
  result->prefix_.assign(encoded_prefix.begin(), encoded_prefix.end());
  result->suffix_.assign(encoded_suffix.begin(), encoded_suffix.end());
  result->rows_.resize(checked_mul(label_count, width));
  const std::array labels{no[0], yes[0]};
  for (std::size_t i = 0; i < labels.size(); ++i)
    copy_transformer_cpu_weight_row(
        weight, labels[i], std::span(result->rows_).subspan(i * width, width));
  PreparedGemmSpec spec;
  spec.place = Place::local_cpu();
  spec.backend_kind = GemmBackendKind::Cpu;
  spec.weight_source =
      WeightSource::borrowed_host_pointer(result->rows_.data());
  spec.input_dim = static_cast<int>(width);
  spec.output_dim = label_count;
  spec.label = "binary-relevance-no-yes";
  result->projection_ = PreparedGemm::prepare(spec);
  result->logit_softcap_ = logit_softcap;
  return result;
}

Qwen3RelevanceProfile::Input Qwen3RelevanceProfile::prepare_input(
    Tokenizer &tokenizer, std::string_view instruction, std::string_view query,
    std::string_view document, std::size_t maximum_tokens,
    bool truncate_tail) const {
  const auto framing = checked_add(prefix_.size(), suffix_.size());
  if (framing >= maximum_tokens)
    throw std::length_error(
        "reranking context cannot contain the fixed framing and user body");
  std::string body = "<Instruct>: ";
  body += instruction.empty() ? retrieval_instruction : instruction;
  body += "\n<Query>: ";
  body += query;
  body += "\n<Document>: ";
  body += document;
  auto encoded = tokenizer.encode(body, false, false);
  const auto available = maximum_tokens - framing;
  Input result;
  if (encoded.size() > available) {
    if (!truncate_tail)
      throw std::length_error(
          "reranking formatted input exceeds the service or model context; "
          "select tail truncation explicitly");
    result.truncated_tokens = encoded.size() - available;
    encoded.resize(available);
  }
  result.tokens.reserve(checked_add(framing, encoded.size()));
  result.tokens.insert(result.tokens.end(), prefix_.begin(), prefix_.end());
  result.tokens.insert(result.tokens.end(), encoded.begin(), encoded.end());
  result.tokens.insert(result.tokens.end(), suffix_.begin(), suffix_.end());
  return result;
}

Qwen3RelevanceProfile::Score
Qwen3RelevanceProfile::score(std::span<const float> normalized_hidden) const {
  if (normalized_hidden.size() != hidden_width())
    throw std::invalid_argument(
        "binary relevance hidden output width differs from its head");
  std::array<float, label_count> logits{};
  projection_.execute({logits.data(), normalized_hidden.data(), 1, {}});
  if (logit_softcap_ > 0)
    for (auto &value : logits)
      value = logit_softcap_ * std::tanh(value / logit_softcap_);
  if (!std::isfinite(logits[0]) || !std::isfinite(logits[1]))
    throw std::runtime_error("binary relevance projection is not finite");
  // Stable two-label softmax, with no vocabulary projection or sampled token.
  const auto maximum = std::max(double(logits[0]), double(logits[1]));
  const auto no = std::exp(double(logits[0]) - maximum);
  const auto yes = std::exp(double(logits[1]) - maximum);
  return {logits[0], logits[1], yes / (no + yes)};
}
} // namespace vulformer
