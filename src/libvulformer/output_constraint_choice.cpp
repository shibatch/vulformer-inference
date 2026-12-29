#include <vulformer/output_constraint.hpp>

#include "core/checked/checked.hpp"
#include "output_constraint_tokens.hpp"
#include "core/json/json_document.hpp"
#include "tokenizer/common/byte_trie.hpp"

#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <string_view>
#include <vector>

namespace vulformer::constraints {
namespace {

// Compiled once before admission. All later access is read-only; sibling
// lookup visits at most 256 byte-labelled edges. No vocabulary/model state is
// stored here, so matching depends only on canonical source previews.
class ChoiceTrie final {
public:
  using Index = tokenizer::common::ByteTrie::Index;
  explicit ChoiceTrie(std::string_view parameters) : trie_(compile(parameters)) {}
  std::optional<Index> advance(Index node, std::string_view bytes) const noexcept {
    return trie_.advance(node, bytes);
  }
  bool terminal(Index node) const noexcept { return trie_.terminal(node); }
  bool has_suffix(Index node) const noexcept { return trie_.has_suffix(node); }
  uint64_t storage_bytes() const {
    const auto bytes = checked::try_add<uint64_t>(sizeof(ChoiceTrie), trie_.heap_bytes());
    if (!bytes)
      throw output_constraint_error({VULFORMER_STATUS_CAPACITY_EXCEEDED,
                                     "choice trie byte capacity overflows"});
    return bytes.value();
  }

private:
  static tokenizer::common::ByteTrie compile(std::string_view parameters) {
    const auto json = vulformer::json::read(parameters, true);
    if (!json.is_object() || json.size() != 2 || !json.contains("choices") ||
        !json.contains("allow_empty") || !json.at("allow_empty").is_boolean() ||
        !json.at("choices").is_array() || json.at("choices").empty())
      throw output_constraint_error({VULFORMER_STATUS_INVALID_ARGUMENT,
                                     "choice requires only a nonempty choices "
                                     "array and boolean allow_empty"});
    const bool allow_empty = json.at("allow_empty").get<bool>();
    for (const auto &value : json.at("choices")) {
      if (!value.is_string())
        throw output_constraint_error({VULFORMER_STATUS_INVALID_ARGUMENT,
                                       "each choice must be a UTF-8 string"});
      const auto &bytes = value.get_ref<const std::string &>();
      if ((!allow_empty && bytes.empty()) ||
          bytes.find('\0') != std::string::npos)
        throw output_constraint_error({VULFORMER_STATUS_INVALID_ARGUMENT,
                                       "empty choice requires allow_empty; "
                                       "choices cannot contain embedded NUL"});
    }
    std::vector<tokenizer::common::ByteTrie::Entry> entries;
    entries.reserve(json.at("choices").size());
    for (const auto &value : json.at("choices"))
      entries.push_back({value.get_ref<const std::string &>(), 0});
    return tokenizer::common::ByteTrie(entries);
  }
  const tokenizer::common::ByteTrie trie_;
};

class ChoiceState final {
public:
  explicit ChoiceState(std::shared_ptr<const ChoiceTrie> trie,
                       ChoiceTrie::Index node = 0)
      : trie_(std::move(trie)), node_(node) {}

  vulformer_status_t query(const vulformer_constraint_step_context &context,
                           vulformer_allowed_token_sink &sink) const {
    struct Context {
      const ChoiceState &state;
      vulformer_allowed_token_sink &sink;
    } data{*this, sink};
    const vulformer_constraint_candidate_visitor visitor{
        sizeof(visitor), VULFORMER_API_VERSION, &data,
        [](const void *data, const vulformer_constraint_prefix_preview *prefix,
           uint32_t *descend) noexcept {
          const auto &ctx = *static_cast<const Context *>(data);
          const std::string_view bytes(prefix->emitted_bytes.size ?
              reinterpret_cast<const char *>(prefix->emitted_bytes.data) : "",
              prefix->emitted_bytes.size);
          // Partial keys only prune on stable bytes; complete candidates also
          // validate the existing pending-scalar acceptance policy.
          *descend = ctx.state.trie_->advance(ctx.state.node_, bytes).has_value();
          return vulformer_status_t{};
        },
        [](const void *data, const vulformer_constraint_token_preview *preview) noexcept {
          const auto &ctx = *static_cast<const Context *>(data);
          if (!preview->is_generation_legal || preview->is_special || preview->is_eos ||
              !ctx.state.accepts(*preview)) return vulformer_status_t{};
          return ctx.sink.add_token(ctx.sink.host_context, preview->token);
        }};
    return query_text_candidates(context, sink, visitor);
  }

  vulformer_status_t commit(const vulformer_constraint_token_preview &preview) {
    if (!accepts(preview))
      return {VULFORMER_STATUS_INVALID_STATE,
              "selected token leaves the choice trie"};
    if (preview.emitted_bytes.size)
      node_ = *trie_->advance(node_, bytes(preview));
    return {};
  }
  bool can_end() const noexcept { return trie_->terminal(node_); }
  std::unique_ptr<ChoiceState> clone() const {
    return std::make_unique<ChoiceState>(trie_, node_);
  }

private:
  static std::string_view
  bytes(const vulformer_constraint_token_preview &preview) noexcept {
    if (!preview.emitted_bytes.size)
      return {};
    return {reinterpret_cast<const char *>(preview.emitted_bytes.data),
            preview.emitted_bytes.size};
  }
  bool
  accepts(const vulformer_constraint_token_preview &preview) const noexcept {
    const auto next = trie_->advance(node_, bytes(preview));
    if (!next)
      return false;
    if (preview.pending_utf8_prefix_known && preview.pending_utf8_prefix.size) {
      const std::string_view pending(
          reinterpret_cast<const char *>(preview.pending_utf8_prefix.data),
          preview.pending_utf8_prefix.size);
      return trie_->advance(*next, pending).has_value();
    }
    if (!preview.emitted_bytes.size)
      return !preview.pending_utf8_prefix_known && !preview.decoder_can_end &&
             trie_->has_suffix(node_);
    return true;
  }
  const std::shared_ptr<const ChoiceTrie> trie_;
  ChoiceTrie::Index node_ = 0;
};

output_constraint_definition
make_choice(const vulformer_output_constraint_factory_context &context) {
  auto trie = std::make_shared<const ChoiceTrie>(std::string_view(
      reinterpret_cast<const char *>(context.parameters_json.data),
      context.parameters_json.size));
  vulformer_output_constraint_definition_options options{};
  vulformer_output_constraint_definition_options_init(&options);
  options.maximum_state_bytes = options.maximum_clone_state_bytes =
      sizeof(ChoiceState);
  options.maximum_definition_bytes = trie->storage_bytes();
  options.capability_flags |= VULFORMER_OUTPUT_CONSTRAINT_PREFER_CANDIDATE_INDEX;
  return make_output_constraint_definition(
      options, std::move(trie),
      [](const std::shared_ptr<const ChoiceTrie> &data,
         const vulformer_constraint_create_context &) {
        return std::make_unique<ChoiceState>(data);
      },
      [](const ChoiceState &state,
         const vulformer_constraint_step_context &step,
         vulformer_allowed_token_sink &sink) {
        return state.query(step, sink);
      },
      [](ChoiceState &state,
         const vulformer_constraint_token_preview &preview) {
        return state.commit(preview);
      },
      [](const ChoiceState &state) { return state.can_end(); },
      [](const ChoiceState &state) { return state.clone(); });
}

} // namespace
} // namespace vulformer::constraints

extern "C" vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register_choice(
    vulformer_output_constraint_registry *registry) {
  vulformer_output_constraint_factory_callbacks_v1 callbacks{};
  vulformer_output_constraint_factory_callbacks_v1_init(&callbacks);
  callbacks.create_definition =
      [](const void *,
         const vulformer_output_constraint_factory_context *context,
         vulformer_output_constraint_definition **out) noexcept {
        *out = nullptr;
        return vulformer::constraint_detail::callback([&] {
          auto definition = vulformer::constraints::make_choice(*context);
          *out = definition.release();
          return vulformer_status_t{};
        });
      };
  callbacks.destroy_factory = [](void *) noexcept {};
  constexpr std::string_view name = "vulformer.choice.v1";
  return vulformer_output_constraint_registry_register(
      registry, {name.data(), name.size()}, &callbacks, nullptr);
}
