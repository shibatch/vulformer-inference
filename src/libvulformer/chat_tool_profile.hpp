#pragma once

#include "output_constraint_schema.hpp"
#include "core/json/json_document.hpp"
#include "output_constraint_registry.hpp"
#include "templarity_chat_host.hpp"
#include <optional>
#include <span>
#include <set>
#include <vector>
#include <vulformer/vulformer.h>

namespace vulformer {

// Model protocol policy is immutable literal data. The common lowerer owns
// grammar assembly; schema, tokenization and rendering remain their own owners.
// terminal_marker is an EOS binding requirement, not part of committed bytes.
struct ChatToolWireFormat {
  const std::string call_open, function_prefix, arguments_prefix,
      arguments_suffix, call_close;
  const bool quoted_function_name;
  const constraints::SchemaWireFormat arguments;
  const std::string reasoning_open, reasoning_close, terminal_marker;
  const bool calls_in_reasoning;
  const std::vector<std::string> output_controls, template_controls;
  const bool special_controls_required;
  const std::string assistant_turn_open, history_call_block_end;
  const std::string user_turn_open, user_turn_close;
  const std::string result_open, result_prefix, result_close;
  // Inspect the actual generation suffix without allocating. An absent marker
  // declares no reasoning channel; ordinary historical markers do not open it.
  bool prompt_opens_reasoning(std::string_view rendered) const noexcept;
};
// Published templates differ in null spelling. The native resolver must bind
// the loaded template's actual representation rather than infer it from a name.
const ChatToolWireFormat &gemma4_native_tool_wire(bool null_as_none = false);
const ChatToolWireFormat &qwen3_hermes_tool_wire();
const ChatToolWireFormat &qwen3_coder_tool_wire();

struct ChatReasoningBinding {
  const ChatToolWireFormat *wire = nullptr;
  std::vector<int> visible_controls;
};

// Immutable model-specific facts verified before service publication. The
// renderer is returned through the existing host owner; this object owns only
// protocol data and IDs, never a decoder, request, worker or execution resource.
class ChatToolModelBinding final {
public:
  static std::unique_ptr<TemplarityChatHost> prepare(
      vulformer_tool_profile expected, Tokenizer &tokenizer,
      const TemplarityChatModelFacts &, std::size_t maximum_messages,
      const std::vector<TemplarityChatTool> &catalog,
      std::shared_ptr<const ChatToolModelBinding> &resolved);
  vulformer_tool_profile kind() const noexcept { return kind_; }
  const ChatToolWireFormat *wire() const noexcept { return wire_; }
  const ChatToolWireFormat *output_wire(bool tools) const noexcept {
    return tools ? wire_ : reasoning_.wire;
  }
  const ChatReasoningBinding &reasoning() const noexcept { return reasoning_; }
  const TemplarityChatBinding &context() const noexcept { return context_; }
  const std::vector<vulformer_token> &controls() const noexcept { return controls_; }
  std::span<const int> visible_controls(bool tools) const noexcept {
    return tools ? tool_visible_controls_ : reasoning_.visible_controls;
  }
  std::optional<vulformer_token> tool_end() const noexcept { return tool_end_; }
private:
  ChatToolModelBinding(vulformer_tool_profile kind, const ChatToolWireFormat *wire,
                      ChatReasoningBinding reasoning,
                      TemplarityChatBinding context,
                      std::vector<vulformer_token> controls,
                      std::vector<int> tool_visible_controls,
                      std::optional<vulformer_token> tool_end)
      : kind_(kind), wire_(wire), reasoning_(std::move(reasoning)), context_(context),
        controls_(std::move(controls)), tool_visible_controls_(std::move(tool_visible_controls)),
        tool_end_(tool_end) {}
  const vulformer_tool_profile kind_;
  const ChatToolWireFormat *const wire_;
  const ChatReasoningBinding reasoning_;
  const TemplarityChatBinding context_;
  const std::vector<vulformer_token> controls_;
  const std::vector<int> tool_visible_controls_;
  const std::optional<vulformer_token> tool_end_;
};

enum class ChatToolChoice { None, Auto, Required, Named };
// Name-only subsets retain the service catalog's schemas. Absent is the whole
// catalog; present-empty is no tools. This is not another mutable registry.
struct ChatToolOutputPolicy {
  const ChatToolChoice choice = ChatToolChoice::None;
  const std::string named_tool{};
  const std::optional<std::vector<std::string>> enabled_tools{};
  const uint32_t maximum_calls = 1;
  const bool reasoning = true;
  // The actual generation prompt may already contain the reasoning opener.
  // This is protocol state, not an extra generated token or decoded prefix.
  const bool initial_reasoning = false;
};

// The same selection drives declarations and output assertions. No request
// can replace or edit a service catalog schema.
std::vector<TemplarityChatTool> select_chat_tools(
    std::span<const TemplarityChatTool>, const ChatToolOutputPolicy &);
// A fresh short namespace cannot collide with imported historical call IDs.
// The native request appends its own identity/index; callers must treat IDs as opaque.
std::string unused_chat_tool_call_namespace(std::span<const TemplarityChatMessage>);
constraints::PreparedSelection prepare_chat_tool_constraint(
    const ChatToolModelBinding &, std::span<const TemplarityChatTool>,
    const ChatToolOutputPolicy &, const std::set<int64_t> &effective_eos,
    std::size_t maximum_output_bytes);

// Compile the entire canonical output language, excluding its EOS token.
// Namespaced schema fragments keep argument assertions and nested values with
// the existing compiler. No tokenizer, request state or matcher is created.
constraints::GrammarProgram compile_chat_tool_grammar(
    const ChatToolWireFormat &, std::span<const TemplarityChatTool>,
    const ChatToolOutputPolicy &);
// Compatibility oracle for the request-sampler tests.
std::string compile_chat_tool_pattern(
    const ChatToolWireFormat &, std::span<const TemplarityChatTool>,
    const ChatToolOutputPolicy &);
// The same immutable body exclusions feed grammar lowering and its private
// free-text query hint; callers must not maintain a second marker inventory.
std::vector<std::string> chat_tool_text_delimiters(const ChatToolWireFormat &);

// Projection of a complete, approved canonical output. Raw output remains with
// its native token/result owner. IDs derive from that request's supplied prefix;
// the parser never executes tools or changes conversation/KV state.
struct ParsedChatToolOutput {
  const std::string text;
  const std::optional<std::string> reasoning;
  const std::vector<TemplarityToolCall> calls;
};

// Cursor over one growing canonical raw argument object or parameter list. It
// borrows wire policy and, for parameters, the selected tool schema; it owns
// only derived JSON storage and framing scratch, and never saves
// another raw history. advance() consumes each byte once, retaining incomplete
// delimiter/scalar prefixes at its cursor. Previously returned JSON bytes are
// immutable until reset(); advance()/reset() allocate no storage. value()
// delegates complete validation to the allocating common JSON reader.
class RawToolArgumentReader final {
public:
  RawToolArgumentReader(const constraints::SchemaWireFormat &, const json::ReadLimits &);
  void advance(std::string_view canonical_prefix);
  // Parameter types borrow the selected immutable catalog until the next reset.
  void reset(const nlohmann::ordered_json *parameters = nullptr) noexcept;
  bool complete() const noexcept { return complete_; }
  std::size_t consumed() const noexcept { return position_; }
  std::string_view json_prefix() const noexcept { return {output_.data(), written_}; }
  nlohmann::json value() const;
private:
  void append(std::string_view);
  void append_scalar(std::string_view);
  void consume(std::size_t);
  bool consume_string(std::string_view);
  bool consume_key(std::string_view);
  void advance_parameters(std::string_view);
  void finish_parameter(std::string_view);
  enum class ParameterPhase { Start, Boundary, Name, ValuePrefix, Value, Separator };
  using ParameterType = constraints::SchemaParameterValueKind;
  const constraints::SchemaWireFormat &format_;
  const json::ReadLimits limits_;
  std::vector<char> output_, containers_;
  std::size_t position_ = 0, written_ = 0;
  bool key_next_ = false, key_started_ = false, in_string_ = false, complete_ = false;
  const nlohmann::ordered_json *parameters_ = nullptr;
  ParameterPhase parameter_phase_ = ParameterPhase::Start;
  ParameterType parameter_type_ = ParameterType::String;
  std::size_t parameter_name_begin_ = 0, parameter_value_begin_ = 0, parameter_count_ = 0;
};

enum class ChatToolFragmentKind { Text, Reasoning, CallBegin, Arguments, CallEnd };
// Borrowed only during the synchronous sink call. Arguments are normalized
// JSON prefixes; CallBegin bytes are the immutable catalog's decoded name.
struct ChatToolFragment {
  const ChatToolFragmentKind kind;
  const std::size_t call_index;
  const std::string_view bytes;
};
struct ChatToolFragmentSink {
  void *const context;
  void (*const emit)(void *, const ChatToolFragment &);
};

// One framing cursor for complete and eager projection of approved canonical
// output. Wire/catalog outlive it; it owns no raw history, decoder or schema
// state. Construction prepares name matching and raw-JSON scratch. advance()
// allocates no storage and emits each projected byte once; the sink copies any
// fragment it retains. final=true resolves an ordinary text marker-prefix at
// EOS and requires complete framing for structured calls. A zero call
// limit projects reasoning only, treating call markers as ordinary bytes and
// preserving a reasoning prefix if generation ends before its closing marker.
class ChatToolOutputReader final {
public:
  ChatToolOutputReader(const ChatToolWireFormat &, std::span<const TemplarityChatTool>,
                      std::size_t maximum_calls, const json::ReadLimits &,
                      bool initial_reasoning = false);
  void advance(std::string_view canonical_prefix, ChatToolFragmentSink, bool final = false);
private:
  enum class Phase { Initial, Reasoning, Text, CallPrefix, BeforeName, Name,
                     BeforeArgumentPrefix, BeforeArguments, Arguments,
                     BeforeSuffix, BeforeClose, CallGap };
  bool literal(std::string_view source, std::string_view expected);
  void skip_space(std::string_view) noexcept;
  bool body(std::string_view, ChatToolFragmentSink, bool final);
  bool name(std::string_view, ChatToolFragmentSink);
  bool arguments(std::string_view, ChatToolFragmentSink);
  void begin_name();
  const ChatToolWireFormat &wire_;
  const json::ReadLimits limits_;
  const std::size_t maximum_calls_;
  const bool initial_reasoning_;
  std::vector<std::pair<const TemplarityChatTool *, std::string>> names_;
  std::vector<std::size_t> candidates_;
  std::optional<RawToolArgumentReader> raw_;
  json::ObjectPrefixFrame json_frame_;
  Phase phase_ = Phase::Initial;
  std::size_t position_ = 0, observed_ = 0, call_index_ = 0, name_offset_ = 0;
  std::size_t argument_begin_ = 0, argument_published_ = 0;
  const nlohmann::ordered_json *parameters_ = nullptr;
};
ParsedChatToolOutput parse_chat_tool_output(
    const ChatToolWireFormat &, std::span<const TemplarityChatTool>,
    std::string_view canonical_output,
    std::string_view call_id_prefix, std::size_t maximum_calls,
    const json::ReadLimits &limits, bool initial_reasoning = false);

} // namespace vulformer
