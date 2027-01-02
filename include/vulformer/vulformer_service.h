#ifndef VULFORMER_PUBLIC_H
#include <vulformer/vulformer.h>
#else
#ifndef VULFORMER_SERVICE_H
#define VULFORMER_SERVICE_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct vulformer_service vulformer_service;
typedef struct vulformer_request vulformer_request;
typedef struct vulformer_result vulformer_result;
typedef struct vulformer_event vulformer_event;
typedef struct vulformer_continuation vulformer_continuation;
/* Stable semantic task identity. Capabilities describe executable native
   tasks, not inferred model quality or current service capacity. */
typedef uint64_t vulformer_task_kind;
enum {
  VULFORMER_TASK_TEXT_GENERATION = 1,
  VULFORMER_TASK_CHAT_GENERATION = 2,
  VULFORMER_TASK_EMBEDDING = 3,
  VULFORMER_TASK_RERANKING = 4,
  VULFORMER_TASK_CLASSIFICATION = 5,
  VULFORMER_TASK_TOKEN_CLASSIFICATION = 6,
  VULFORMER_TASK_REWARD = 7,
  VULFORMER_TASK_MULTIMODAL_GENERATION = 8,
  VULFORMER_TASK_SPEECH_RECOGNITION = 9,
  VULFORMER_TASK_DIFFUSION_GENERATION = 10
};
typedef uint64_t vulformer_task_capability_bits;
enum {
  VULFORMER_TASK_CAPABILITY_TEXT_GENERATION = UINT64_C(1) << 0,
  VULFORMER_TASK_CAPABILITY_CHAT_GENERATION = UINT64_C(1) << 1,
  VULFORMER_TASK_CAPABILITY_EMBEDDING = UINT64_C(1) << 2,
  VULFORMER_TASK_CAPABILITY_RERANKING = UINT64_C(1) << 3,
  VULFORMER_TASK_CAPABILITY_CLASSIFICATION = UINT64_C(1) << 4,
  VULFORMER_TASK_CAPABILITY_TOKEN_CLASSIFICATION = UINT64_C(1) << 5,
  VULFORMER_TASK_CAPABILITY_REWARD = UINT64_C(1) << 6,
  VULFORMER_TASK_CAPABILITY_MULTIMODAL_GENERATION = UINT64_C(1) << 7,
  VULFORMER_TASK_CAPABILITY_SPEECH_RECOGNITION = UINT64_C(1) << 8,
  VULFORMER_TASK_CAPABILITY_DIFFUSION_GENERATION = UINT64_C(1) << 9
};
typedef struct vulformer_model_info {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view model_id, format, architecture;
  uint64_t context_limit, vocabulary_size, task_capability_bits;
  uint32_t has_chat_template, loaded, ready;
  vulformer_string_view model_key, display_name;
} vulformer_model_info;
typedef int32_t vulformer_generation_input_kind;
enum {
  VULFORMER_GENERATION_INPUT_TEXT = 1,
  VULFORMER_GENERATION_INPUT_CHAT = 2,
  VULFORMER_GENERATION_INPUT_TOKENS = 3
};
typedef int32_t vulformer_generation_output_mode;
enum {
  VULFORMER_GENERATION_RESULT_ONLY = 1,
  VULFORMER_GENERATION_STREAM_AND_RESULT = 2
};
typedef struct vulformer_service_chat_message {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view role, content;
} vulformer_service_chat_message;
typedef struct vulformer_bytes_view {
  const uint8_t *data;
  size_t size;
} vulformer_bytes_view;
/* Copied historical/generated calls. arguments_json is one strict JSON object.
   Frozen array-element stride; future metadata uses a separate view. */
typedef struct vulformer_service_tool_call {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view id, name;
  vulformer_bytes_view arguments_json;
} vulformer_service_tool_call;
/* Server-owned function catalog, copied during service creation. Schema
   generation/profile support is separate from declaration transport. */
typedef struct vulformer_service_tool_definition {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view name, description;
  vulformer_bytes_view parameters_json;
} vulformer_service_tool_definition;
/* Optional immutable request catalog. Presence replaces this request's current
   declarations, including an explicitly empty catalog; absent retains the
   service catalog. Views are copied during submit and never mutate peers. */
typedef struct vulformer_chat_tool_catalog {
  size_t struct_size;
  uint32_t api_version;
  const vulformer_service_tool_definition *tools;
  size_t tool_count;
} vulformer_chat_tool_catalog;
/* Service wire binding, independent of per-request tool choice. An explicit
   profile verifies the loaded tokenizer/template; it never replaces them. */
typedef int32_t vulformer_tool_profile;
enum {
  VULFORMER_TOOL_PROFILE_NONE = 0,
  VULFORMER_TOOL_PROFILE_AUTO = 1,
  VULFORMER_TOOL_PROFILE_GEMMA4_NATIVE = 2,
  VULFORMER_TOOL_PROFILE_QWEN3_HERMES = 3,
  VULFORMER_TOOL_PROFILE_QWEN3_CODER = 4
};
typedef int32_t vulformer_tool_choice;
enum {
  VULFORMER_TOOL_CHOICE_NONE = 0,
  VULFORMER_TOOL_CHOICE_AUTO = 1,
  VULFORMER_TOOL_CHOICE_REQUIRED = 2,
  VULFORMER_TOOL_CHOICE_NAMED = 3
};
/* Optional request policy over the service's immutable catalog. No replacement
   schemas. Absent enabled-name subset means all tools; present-empty means none. */
typedef struct vulformer_tool_output_options {
  size_t struct_size;
  uint32_t api_version;
  vulformer_tool_choice choice;
  vulformer_string_view named_tool;
  uint32_t has_enabled_tools;
  const vulformer_string_view *enabled_tools;
  size_t enabled_tool_count;
  uint32_t maximum_calls;
} vulformer_tool_output_options;
/* Optional parallel metadata array; the original message layout stays fixed.
   Assistant: reasoning_content and/or tool_calls. Tool: tool_call_id and an
   optional structured response_json (exclusive with nonempty content).
   All views are borrowed only until service_submit returns. */
typedef struct vulformer_service_chat_message_details {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view reasoning_content;
  const vulformer_service_tool_call *tool_calls;
  size_t tool_call_count;
  vulformer_string_view tool_call_id;
  vulformer_bytes_view response_json;
} vulformer_service_chat_message_details;
typedef struct vulformer_output_constraint_selection {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view name;
  vulformer_bytes_view parameters_json;
} vulformer_output_constraint_selection;
/* OC1 callback data is owned only after successful construction/registration.
   destroy callbacks receive the original data value, which may be null.
   Source/sink views are borrowed only during the active callback. A preview's
   emitted bytes expire on the next preview or at callback return. */
typedef struct vulformer_output_constraint_definition vulformer_output_constraint_definition;

typedef uint32_t vulformer_allowed_token_representation;
enum {
    VULFORMER_ALLOWED_TOKEN_ALLOW_LIST = 1,
    VULFORMER_ALLOWED_TOKEN_DENY_LIST = 2,
    VULFORMER_ALLOWED_TOKEN_DENSE_MASK = 3,
};

typedef uint64_t vulformer_output_constraint_capability_flags;
enum {
    VULFORMER_OUTPUT_CONSTRAINT_CLONEABLE_STATE = UINT64_C(1) << 0,
    VULFORMER_OUTPUT_CONSTRAINT_EXPLICIT_SPECIAL_TOKENS = UINT64_C(1) << 1,
    /* Prepare optional canonical candidate enumeration before create_state. */
    VULFORMER_OUTPUT_CONSTRAINT_PREFER_CANDIDATE_INDEX = UINT64_C(1) << 2,
    /* Candidate membership is independent of enumeration order/count. The host
       may query a nominated subset before requesting the complete token set. */
    VULFORMER_OUTPUT_CONSTRAINT_CANDIDATE_LOCAL_QUERY = UINT64_C(1) << 3,
};

typedef struct vulformer_constraint_token_preview {
    size_t struct_size;
    uint32_t api_version;
    vulformer_token token;
    vulformer_bytes_view emitted_bytes;
    uint32_t is_eos;
    uint32_t is_special;
    uint32_t is_generation_legal;
    uint32_t decoder_can_end;
    uint64_t decoder_generation;
    /* Optional un-emitted incomplete UTF-8 suffix from the canonical decoder.
       Borrowed like emitted_bytes. Unknown is distinct from known-empty. */
    vulformer_bytes_view pending_utf8_prefix;
    uint32_t pending_utf8_prefix_known;
} vulformer_constraint_token_preview;

/* A traversal prefix is not a complete token. Its stable emitted bytes can
   prune a subtree; incomplete bytes may change on extension and must not be
   treated as committed. Views expire on the next preview/prefix callback. */
typedef struct vulformer_constraint_prefix_preview {
    size_t struct_size;
    uint32_t api_version;
    vulformer_bytes_view emitted_bytes;
    uint32_t decoder_can_end;
    uint64_t decoder_generation;
    vulformer_bytes_view pending_utf8_prefix;
    uint32_t pending_utf8_prefix_known;
} vulformer_constraint_prefix_preview;

typedef struct vulformer_constraint_candidate_visitor {
    size_t struct_size;
    uint32_t api_version;
    const void * user_context;
    vulformer_status_t (VULFORMER_CALL *prefix)(
        const void *, const vulformer_constraint_prefix_preview *, uint32_t *);
    vulformer_status_t (VULFORMER_CALL *candidate)(
        const void *, const vulformer_constraint_token_preview *);
} vulformer_constraint_candidate_visitor;

typedef struct vulformer_constraint_token_source {
    size_t struct_size;
    uint32_t api_version;
    const void * host_context;

    vulformer_status_t (VULFORMER_CALL *preview)(
        const void * host_context,
        vulformer_token token,
        vulformer_constraint_token_preview * out_preview);
    /* Optional canonical index, prepared before create_state when requested.
       Enumeration is synchronous and not reentrant. Candidate callbacks must
       still validate complete previews; prefix callbacks only prune subtrees. */
    vulformer_status_t (VULFORMER_CALL *enumerate_candidates)(
        const void * host_context,
        const vulformer_constraint_candidate_visitor * visitor);
} vulformer_constraint_token_source;

typedef struct vulformer_allowed_token_sink {
    size_t struct_size;
    uint32_t api_version;
    void * host_context;

    vulformer_status_t (VULFORMER_CALL *begin)(
        void * host_context,
        vulformer_allowed_token_representation representation,
        uint64_t ** out_dense_words,
        size_t * out_dense_word_count);

    vulformer_status_t (VULFORMER_CALL *add_token)(
        void * host_context,
        vulformer_token token);

    vulformer_status_t (VULFORMER_CALL *finish)(
        void * host_context);
    /* Optional denial-only refinement of host EOS eligibility. Call after
       begin, before allowed_tokens returns (also allowed after finish).
       can_end and canonical/model end policy still gate every remaining EOS.
       Providers must check struct_size and this pointer before using it. */
    vulformer_status_t (VULFORMER_CALL *exclude_end_token)(
        void * host_context, vulformer_token token);
} vulformer_allowed_token_sink;

typedef struct vulformer_constraint_create_context {
    size_t struct_size;
    uint32_t api_version;
    vulformer_string_view model_key;
    vulformer_string_view tokenizer_key;
    uint64_t vocabulary_size;
    uint64_t max_new_tokens;
    uint64_t decoder_state_class;
    uint32_t decoder_can_end;
    const vulformer_constraint_token_source * token_source;
} vulformer_constraint_create_context;

typedef struct vulformer_constraint_step_context {
    size_t struct_size;
    uint32_t api_version;
    uint64_t request_step;
    uint64_t vocabulary_size;
    uint64_t decoder_state_class;
    const struct vulformer_constraint_token_source * token_source;
} vulformer_constraint_step_context;

typedef struct vulformer_output_constraint_definition_options {
    size_t struct_size;
    uint32_t api_version;
    vulformer_output_constraint_capability_flags capability_flags;
    uint64_t maximum_state_bytes;
    uint64_t maximum_clone_state_bytes;
    uint64_t maximum_callback_scratch_bytes;
    /* Provider-owned immutable data, including compiled heap storage. Zero
       means no owned payload; fixed host wrappers are accounted separately. */
    uint64_t maximum_definition_bytes;
} vulformer_output_constraint_definition_options;

typedef struct vulformer_output_constraint_callbacks_v1 {
    size_t struct_size;
    uint32_t api_version;

    vulformer_status_t (VULFORMER_CALL *create_state)(
        const void * definition_data,
        const struct vulformer_constraint_create_context * context,
        void ** out_state);

    vulformer_status_t (VULFORMER_CALL *allowed_tokens)(
        const void * state,
        const struct vulformer_constraint_step_context * context,
        struct vulformer_allowed_token_sink * sink);

    vulformer_status_t (VULFORMER_CALL *commit)(
        void * state,
        const struct vulformer_constraint_token_preview * selected);

    vulformer_status_t (VULFORMER_CALL *can_end)(
        const void * state,
        uint32_t * out_can_end);

    vulformer_status_t (VULFORMER_CALL *clone_state)(
        const void * state,
        void ** out_state);

    void (VULFORMER_CALL *destroy_state)(void * state);
    void (VULFORMER_CALL *destroy_definition)(void * definition_data);
} vulformer_output_constraint_callbacks_v1;



typedef struct vulformer_output_constraint_factory_context {
    size_t struct_size;
    uint32_t api_version;
    vulformer_string_view registered_name;
    vulformer_bytes_view parameters_json;
    vulformer_string_view model_key;
    vulformer_string_view tokenizer_key;
    uint64_t vocabulary_size;
    uint64_t max_new_tokens;
    uint64_t decoder_state_class;
    uint32_t decoder_can_end;
    const struct vulformer_constraint_token_source * token_source;
} vulformer_output_constraint_factory_context;

typedef struct vulformer_output_constraint_factory_callbacks_v1 {
    size_t struct_size;
    uint32_t api_version;

    vulformer_status_t (VULFORMER_CALL *create_definition)(
        const void * factory_data,
        const struct vulformer_output_constraint_factory_context * context,
        struct vulformer_output_constraint_definition ** out_definition);

    void (VULFORMER_CALL *destroy_factory)(void * factory_data);
} vulformer_output_constraint_factory_callbacks_v1;

typedef struct vulformer_output_constraint_registry vulformer_output_constraint_registry;

typedef struct vulformer_sampling_params {
  size_t struct_size;
  uint32_t api_version;
  uint64_t max_new_tokens, max_total_tokens;
  float temperature, top_p;
  int32_t top_k;
  uint32_t has_seed;
  uint64_t seed;
  const vulformer_string_view *stop_strings;
  size_t stop_string_count;
  /* Presence of request/server values, including explicit default values.
     For compatibility, non-default numeric values and has_seed also count as
     present when their corresponding bit is clear. */
  uint32_t explicit_fields;
} vulformer_sampling_params;
enum {
  VULFORMER_SAMPLING_EXPLICIT_TEMPERATURE = 1u << 0,
  VULFORMER_SAMPLING_EXPLICIT_TOP_P = 1u << 1,
  VULFORMER_SAMPLING_EXPLICIT_TOP_K = 1u << 2,
  VULFORMER_SAMPLING_EXPLICIT_SEED = 1u << 3
};
typedef int32_t vulformer_chat_thinking_mode;
enum {
  VULFORMER_CHAT_THINKING_ENABLED = 0,
  VULFORMER_CHAT_THINKING_DISABLED = 1
};
typedef int32_t vulformer_task_input_kind;
enum { VULFORMER_TASK_INPUT_TEXT = 1, VULFORMER_TASK_INPUT_TOKENS = 2 };

/* One input per ordinary request handle. Text and token fields are exclusive.
   Pool the final input token after model final normalization. dimensions=0
   retains the full hidden width; otherwise retain that leading prefix.
   normalize=1 applies L2 normalization after prefix selection (default1). */
typedef struct vulformer_embedding_request {
  size_t struct_size;
  uint32_t api_version;
  vulformer_task_input_kind input_kind;
  vulformer_string_view prompt;
  const vulformer_token *tokens;
  size_t token_count;
  uint64_t dimensions;
  uint32_t normalize;
  vulformer_string_view client_request_id;
} vulformer_embedding_request;

typedef struct vulformer_embedding_result {
  size_t struct_size;
  uint32_t api_version;
  const float *values; /* Borrowed until vulformer_result_free(). */
  size_t dimensions;
} vulformer_embedding_result;

struct vulformer_service_params;

VULFORMER_API void VULFORMER_CALL
vulformer_embedding_request_init(vulformer_embedding_request *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_create_for_task(struct vulformer_model *, vulformer_task_kind,
    const struct vulformer_service_params *, struct vulformer_service **);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_submit_embedding(struct vulformer_service *,
    const vulformer_embedding_request *, struct vulformer_request **);
/* One transactional admission, ordinary independent handles in input order.
   On failure no handles are published; output entries are meaningful only on
   success. Each accepted item uses the existing Cancel/Wait/Take/Free calls. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_submit_embeddings(struct vulformer_service *,
                                    const vulformer_embedding_request *,
                                    size_t count, struct vulformer_request **);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_result_get_embedding(const struct vulformer_result *,
    vulformer_embedding_result *);

/* Official Qwen3 binary relevance profile: fixed framing, optional retrieval
   instruction, final-input no/yes logits and probability of yes. Empty
   instruction selects the profile default. Empty query/document strings retain
   literal empty fields in the selected format.
   Truncation applies to the formatted user body, preserving fixed framing. */
typedef int32_t vulformer_reranking_truncation;
enum { VULFORMER_RERANKING_REJECT = 0, VULFORMER_RERANKING_TRUNCATE_TAIL = 1 };
typedef struct vulformer_reranking_request {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view query, document, instruction;
  uint64_t document_index;
  vulformer_reranking_truncation truncation;
  vulformer_string_view client_request_id;
} vulformer_reranking_request;
typedef struct vulformer_reranking_result {
  size_t struct_size;
  uint32_t api_version;
  uint64_t document_index, truncated_tokens;
  float no_logit, yes_logit;
  double score;
} vulformer_reranking_result;
VULFORMER_API void VULFORMER_CALL
vulformer_reranking_request_init(vulformer_reranking_request *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_submit_reranking(struct vulformer_service *,
                                   const vulformer_reranking_request *,
                                   struct vulformer_request **);
/* Same transactional list/independent-handle contract as embeddings. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_submit_rerankings(struct vulformer_service *,
                                    const vulformer_reranking_request *,
                                    size_t count, struct vulformer_request **);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_result_get_reranking(
    const struct vulformer_result *, vulformer_reranking_result *);
/* Returns indices into results, descending score, input order on ties.
   Callers obtain top-N by taking the first N indices. Results are unchanged. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_reranking_sort(const struct vulformer_result *const *results,
                         size_t count, size_t *indices);

/* One CHAT image at a UTF-8 byte boundary in a user message's content.
   Images are ordered by (message_index, text_byte_offset), with ties in
   caller order. The packed top-to-bottom RGB8 payload has width*height*3
   bytes and is borrowed only during vulformer_service_submit. */
typedef struct vulformer_chat_image {
  size_t struct_size;
  uint32_t api_version;
  size_t message_index, text_byte_offset;
  uint32_t width, height;
  vulformer_bytes_view rgb;
} vulformer_chat_image;

typedef struct vulformer_generation_request {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view model_id;
  vulformer_generation_input_kind input_kind;
  vulformer_generation_output_mode output_mode;
  vulformer_string_view prompt;
  const vulformer_service_chat_message *messages;
  size_t message_count;
  const vulformer_token *tokens;
  size_t token_count;
  vulformer_sampling_params sampling;
  vulformer_string_view client_request_id;
  /* Opt-in sampling-row events; requires STREAM_AND_RESULT. Zero is disabled.
   */
  uint32_t output_logits;
  /* CHAT template variable enable_thinking; defaults to enabled. */
  vulformer_chat_thinking_mode chat_thinking_mode;
  /* Optional full-logit diagnostic authority. When nonempty, the count must
     equal max_new_tokens and these tokens, rather than argmax predictions,
     are committed through cached decode. */
  const vulformer_token *teacher_tokens;
  size_t teacher_token_count;
  /* Retain successful canonical history/KV independently of result lifetime.
     With a parent, provide complete newly rendered input, not just a suffix.
     One active child per parent; parent requires retain_history = 1. */
  uint32_t retain_history;
  const vulformer_continuation *parent_continuation;
  /* Opt-in PREF0 host timeline diagnostics: 0 off, 1 request summary, 2
     summary plus per-prefill-chunk events. Events use a monotonic clock and
     client/native request identities; no GPU synchronization is added. */
  uint32_t prefill_trace;
  /* Monotonic nanoseconds at the front-end receive boundary, or zero when
     the caller cannot provide one. Meaningful only with prefill_trace. */
  int64_t prefill_trace_received_ns;
  /* Optional borrowed selector; name and JSON bytes are copied at submit. */
  const vulformer_output_constraint_selection *output_constraint;
  /* CHAT only. Either absent, or exactly one record per messages[] element. */
  const vulformer_service_chat_message_details *message_details;
  size_t message_detail_count;
  /* CHAT-only opt-in. Copied at submit; absence preserves ordinary output. */
  const vulformer_tool_output_options *tool_output;
  const vulformer_chat_tool_catalog *chat_tool_catalog;
  const vulformer_chat_image *images;
  size_t image_count;
  /* Opt-in full vocabulary row for the first generated token only.
     Requires STREAM_AND_RESULT. output_logits continues to capture all rows. */
  uint32_t output_prefill_logits;
} vulformer_generation_request;
typedef int32_t vulformer_request_state;
enum {
  VULFORMER_REQUEST_PENDING = 1,
  VULFORMER_REQUEST_RUNNING = 2,
  VULFORMER_REQUEST_SUCCEEDED = 3,
  VULFORMER_REQUEST_CANCELLED = 4,
  VULFORMER_REQUEST_FAILED = 5
};
typedef int32_t vulformer_finish_reason;
enum {
  VULFORMER_FINISH_NONE = 0,
  VULFORMER_FINISH_STOP = 1,
  VULFORMER_FINISH_LENGTH = 2,
  VULFORMER_FINISH_CANCELLED = 3,
  VULFORMER_FINISH_ERROR = 4,
  VULFORMER_FINISH_TOOL_CALLS = 5
};
typedef struct vulformer_usage {
  uint64_t prompt_tokens, completion_tokens, total_tokens;
} vulformer_usage;
typedef struct vulformer_request_info {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view request_id, client_request_id, model_id;
  vulformer_request_state state;
  vulformer_finish_reason finish_reason;
  vulformer_status_t terminal_status;
  uint64_t generated_tokens;
  uint32_t cancelling, cleanup_blocked;
  /* Immutable across cancellation and result transfer. */
  vulformer_task_kind task_kind;
} vulformer_request_info;
typedef int32_t vulformer_event_kind;
enum {
  VULFORMER_EVENT_TEXT_DELTA = 1,
  VULFORMER_EVENT_TERMINAL = 2,
  VULFORMER_EVENT_LOGITS = 3
};
typedef int32_t vulformer_output_fragment_kind;
enum {
  VULFORMER_OUTPUT_FRAGMENT_TEXT = 1,
  VULFORMER_OUTPUT_FRAGMENT_REASONING = 2,
  VULFORMER_OUTPUT_FRAGMENT_CALL_BEGIN = 3,
  VULFORMER_OUTPUT_FRAGMENT_ARGUMENTS_JSON = 4,
  VULFORMER_OUTPUT_FRAGMENT_CALL_END = 5
};
/* Frozen borrowed array stride. CALL_BEGIN supplies the decoded catalog name;
   all call fragments share call_index/id. ARGUMENTS_JSON deltas concatenate to
   a JSON object. TEXT/REASONING use delta, with call_index=UINT64_MAX and no id.
   Fragments remain provisional, including CALL_END: execute only after a
   successful terminal FINISH_TOOL_CALLS. Limits/errors/cancel may end a prefix. */
typedef struct vulformer_output_fragment {
  size_t struct_size;
  uint32_t api_version;
  vulformer_output_fragment_kind kind;
  uint64_t call_index;
  vulformer_string_view id, name, delta;
} vulformer_output_fragment;
typedef struct vulformer_event_info {
  size_t struct_size;
  uint32_t api_version;
  vulformer_event_kind kind;
  uint64_t sequence_number;
  vulformer_string_view text_delta;
  uint64_t completion_token_delta;
  vulformer_request_state terminal_state;
  vulformer_finish_reason finish_reason;
  vulformer_usage usage;
  vulformer_status_t terminal_status;
  /* LOGITS owns one full vocabulary row until event_free. Its optional UTF-8
     text_delta participates in the same stream concatenation as TEXT_DELTA. */
  const float *logits;
  size_t logit_count;
  uint64_t generation_step, logit_position;
  vulformer_token selected_token;
  /* Same final structured projection as result_info below on TERMINAL.
     Borrowed until event_free, independently of result/request/service. Raw
     deltas are unchanged. Eager fragments are described separately below. */
  vulformer_tool_profile tool_profile;
  vulformer_string_view text_content, reasoning_content;
  uint32_t has_reasoning;
  const vulformer_service_tool_call *tool_calls;
  size_t tool_call_count;
  /* Eager typed projection of this event's newly committed canonical output.
     No extra events or usage. Views remain valid until event_free, independently
     of request/result/service. TERMINAL may flush held ordinary text bytes.
     A non-null view identifies projected events even when the count is zero.
     Reasoning-only projection is available without a tool profile. */
  const vulformer_output_fragment *output_fragments;
  size_t output_fragment_count;
} vulformer_event_info;
typedef struct vulformer_result_info {
  size_t struct_size;
  uint32_t api_version;
  vulformer_string_view request_id, model_id;
  vulformer_request_state terminal_state;
  vulformer_finish_reason finish_reason;
  vulformer_string_view text;
  const vulformer_token *generated_tokens;
  size_t generated_token_count;
  vulformer_usage usage;
  vulformer_status_t terminal_status;
  uint64_t reused_prompt_tokens;
  /* Opt-in structured views over the same approved canonical text above.
     A non-null text_content view identifies a projection, including empty text.
     Borrowed until result_free. Calls use the frozen service-tool-call stride. */
  vulformer_tool_profile tool_profile;
  vulformer_string_view text_content, reasoning_content;
  uint32_t has_reasoning;
  const vulformer_service_tool_call *tool_calls;
  size_t tool_call_count;
  /* Independent result ownership retains the submitted semantic task. */
  vulformer_task_kind task_kind;
} vulformer_result_info;
typedef int32_t vulformer_service_lifecycle;
enum {
  VULFORMER_SERVICE_RUNNING = 1,
  VULFORMER_SERVICE_CLOSING = 2,
  VULFORMER_SERVICE_CLOSED = 3
};
typedef int32_t vulformer_activation_storage;
enum {
  VULFORMER_ACTIVATION_STORAGE_DEFAULT = 0,
  VULFORMER_ACTIVATION_STORAGE_FLOAT32 = 1,
  VULFORMER_ACTIVATION_STORAGE_FLOAT16 = 2,
  VULFORMER_ACTIVATION_STORAGE_BFLOAT16 = 3
};
typedef int32_t vulformer_computation_mode;
enum {
  VULFORMER_COMPUTATION_MODE_PERFORMANCE = 1,
  VULFORMER_COMPUTATION_MODE_CORRECTNESS = 2
};
typedef int32_t vulformer_cpu_gemm_input;
enum {
  VULFORMER_CPU_GEMM_INPUT_AUTO = 0,
  VULFORMER_CPU_GEMM_INPUT_FLOATING = 1
};
/* KV page representation. Quantized blocks have FP32 scales and are not
   GGML Q8_0 or a GGUF tensor type. Zero preserves the historical F32 mode. */
typedef int32_t vulformer_kv_storage_mode;
enum {
  VULFORMER_KV_STORAGE_F32 = 0,
  VULFORMER_KV_STORAGE_Q8_32_F32 = 1,
  VULFORMER_KV_STORAGE_Q10_32_F32 = 2,
  /* Resolve from computation mode: Q10 for performance, F32 for correctness. */
  VULFORMER_KV_STORAGE_AUTO = 3,
  VULFORMER_KV_STORAGE_Q4_16_F16 = 4
};
typedef int32_t vulformer_kv_placement;
enum {
  VULFORMER_KV_PLACEMENT_CPU = 1,
  VULFORMER_KV_PLACEMENT_GPU_ONLY = 2,
  /* Selected Vulkan compute with whole-layer CPU/GPU KV placement. */
  VULFORMER_KV_PLACEMENT_ADAPTIVE = 3,
  /* Fixed KV tier follows the selected dense weight layer provider. */
  VULFORMER_KV_PLACEMENT_WEIGHT_ALIGNED = 4,
  /* Fit complete CPU/GPU layers at startup and move eligible layer weights,
     KV and compute together under serving capacity pressure. */
  VULFORMER_KV_PLACEMENT_WEIGHT_OFFLOAD = 5
};
typedef uint64_t vulformer_experimental_features;
enum {
  /* Enables the numerically relaxed subgroup-fused ordinary GPU-KV attention
     candidate. This is an explicit experiment, not supported default policy. */
  VULFORMER_EXPERIMENTAL_GPU_FUSED_ATTENTION = UINT64_C(1) << 0,
  /* Keeps packed projection activations in their floating representation so
     device comparisons can isolate converted-input kernel selection. */
  VULFORMER_EXPERIMENTAL_GPU_FLOAT32_PROJECTIONS = UINT64_C(1) << 1,
  /* Selects the retained lower-level INT8 projection representation. Its
     numerical quality is not accepted for ordinary production policy. */
  VULFORMER_EXPERIMENTAL_GPU_INT8_PROJECTIONS = UINT64_C(1) << 2,
  /* Permits the retained native-Float16 projection kernels on the dynamic
     Vulkan CPU-KV route. The caller must select Float16 activation storage. */
  VULFORMER_EXPERIMENTAL_GPU_FLOAT16_PROJECTIONS = UINT64_C(1) << 3,
  /* Preflight and retain two shared-core banks for GPIP experiments. */
  VULFORMER_EXPERIMENTAL_GPIP_TWO_BANKS = UINT64_C(1) << 4,
  /* Compose eligible multi-member cyclic layer phases. Requires two banks. */
  VULFORMER_EXPERIMENTAL_GPIP_LAYER_COMPOSITION = UINT64_C(1) << 5,
  /* Use disjoint per-layer banks for independently live prefill rounds. */
  VULFORMER_EXPERIMENTAL_GPIP_PREFILL_OVERLAP = UINT64_C(1) << 6,
  /* Retired compatibility bit: tier movement always uses bulk staging.
     Kept for source/ABI compatibility; the numeric bit is never reused. */
  VULFORMER_EXPERIMENTAL_KV_DEMOTION_SINGLE_BUFFER = UINT64_C(1) << 7,
  /* Raise the combined prefill row-budget floor from execution GPUs to G+1.
     Does not create another live chunk, bank or preparation queue. */
  VULFORMER_EXPERIMENTAL_PREFILL_EXTRA_COHORT_BUDGET = UINT64_C(1) << 8,
  /* Compare wavefront input preparation without changing its scheduler/banks.
     Ordinary settled ahead-input preparation is unaffected. */
  VULFORMER_EXPERIMENTAL_DISABLE_WAVEFRONT_AHEAD_INPUT = UINT64_C(1) << 9,
  /* Grow generation execution slots on demand. Requires host-retained
     results (retained_result_capacity == 0). */
  VULFORMER_EXPERIMENTAL_DYNAMIC_EXECUTION_SLOTS = UINT64_C(1) << 10,
  /* Share immutable committed prefixes in supported CPU generation services.
     Independent requests reserve their writable suffixes. Requires retention. */
  VULFORMER_EXPERIMENTAL_CPU_KV_PREFIX = UINT64_C(1) << 11,
  /* Copy a settled prefix into a fresh request on one fixed Vulkan KV owner.
     Requires GPU-only placement and retained history. */
  VULFORMER_EXPERIMENTAL_VULKAN_KV_PREFIX_COPY = UINT64_C(1) << 12,
  /* Share one converted-input range for wide packed Vulkan prefill. */
  VULFORMER_EXPERIMENTAL_SERIAL_PREFILL_INPUT_CONVERSION = UINT64_C(1) << 13,
  /* Share one tile-sized converted-input range for packed Vulkan prefill. */
  VULFORMER_EXPERIMENTAL_SERIAL_TILED_PREFILL_INPUT_CONVERSION = UINT64_C(1) << 14,
  /* Select native Intel Mesa copy regions for KV compaction comparisons. */
  VULFORMER_EXPERIMENTAL_DISABLE_ANV_KV_COPY_WORKAROUND = UINT64_C(1) << 15,
  /* Route Vulkan paged KV layout repairs through a fully drained service. */
  VULFORMER_EXPERIMENTAL_KV_REPAIR_FULL_DRAIN = UINT64_C(1) << 16,
  /* Prepay GPU-only lifetimes in place and forbid GPU layout relocation. */
  VULFORMER_EXPERIMENTAL_DISABLE_KV_RELOCATION = UINT64_C(1) << 17,
  /* In adaptive Vulkan serving, defer newly admitted starts while already
     authorized requests have active CPU KV. */
  VULFORMER_EXPERIMENTAL_DEFER_NEW_STARTS_WITH_CPU_KV = UINT64_C(1) << 18,
  /* With active adaptive Vulkan requests, report transient capacity
     exhaustion when the current layout is known not to fit incoming GPU KV. */
  VULFORMER_EXPERIMENTAL_WAIT_FOR_GPU_KV_ADMISSION = UINT64_C(1) << 19,
  /* Use separate layer-zero cohorts for active CPU and GPU KV. Enabled by default. */
  VULFORMER_EXPERIMENTAL_SEPARATE_CPU_KV_COHORTS = UINT64_C(1) << 20,
  /* In decode-only serving, spread GPU KV requests across at most one cohort
     per GPU instead of grouping all funded requests into one cohort. */
  VULFORMER_EXPERIMENTAL_SPREAD_DECODE_ONLY_COHORTS = UINT64_C(1) << 21
};
typedef struct vulformer_service_info {
  size_t struct_size;
  uint32_t api_version;
  vulformer_service_lifecycle lifecycle;
  uint32_t admission_enabled, ready, cleanup_blocked;
  uint64_t model_count, active_requests, retained_results;
  /* Owner-reported byte counts exclude allocator, driver, and OS overhead.
     Capacity fields are possible maxima, not necessarily live allocations. */
  uint32_t memory_snapshot_available, weight_source_available,
      host_kv_memory_available, device_memory_available,
      device_weight_breakdown_available, device_workspace_available,
      staging_capacity_available, device_peak_available;
  uint64_t weight_source_bytes, host_kv_allocated_bytes, host_kv_capacity_bytes;
  uint64_t device_model_bytes, device_weight_bytes,
      device_immutable_auxiliary_bytes;
  uint64_t device_shared_workspace_bytes, device_request_workspace_bytes,
      device_peak_request_workspace_bytes,
      device_maximum_request_workspace_bytes;
  uint64_t device_transient_capacity_bytes, device_staging_capacity_bytes,
      host_staging_capacity_bytes, device_construction_peak_bytes,
      device_execution_peak_bytes;
  /* Selected-runtime live/peak physical device-local allocations and movement
     counters; they include other services sharing that runtime. Pool page
     counts are current registry slots; physical buffers remain allocated. */
  uint32_t kv_residency_available;
  uint64_t device_live_allocation_bytes;
  uint64_t device_peak_allocation_bytes;
  uint64_t fixed_pool_allocation_bytes;
  uint64_t fixed_pool_free_pages;
  uint64_t fixed_pool_reserved_pages;
  uint64_t fixed_pool_occupied_pages;
  uint64_t fixed_pool_retiring_pages;
  uint64_t kv_demotion_bytes;
  uint64_t kv_promotion_bytes;
  uint64_t kv_evacuation_bytes;
  uint64_t weight_reload_bytes;
  uint64_t weight_to_kv_transitions;
  /* Current physical K/V page pairs and physical layer owners observed by the
     resident request registry. GPU pool slots above count K and V separately.
   */
  uint64_t resident_gpu_kv_pages, resident_cpu_kv_pages;
  uint64_t resident_gpu_kv_layers, resident_cpu_kv_layers;
  /* Actual completed selected-activation boundaries, accumulated by the
     shared Vulkan backend. Zero counts are valid after service creation. */
  uint32_t selected_activation_transfer_available;
  uint64_t selected_activation_d2h_operations, selected_activation_d2h_bytes;
  uint64_t selected_activation_h2d_operations, selected_activation_h2d_bytes;
  /* Routed row gather, contribution and merge boundaries are separate from
     whole-layer activation crossings above. */
  uint64_t expert_selected_d2h_operations, expert_selected_d2h_bytes;
  uint64_t expert_selected_h2d_operations, expert_selected_h2d_bytes;
  uint64_t expert_contribution_d2h_operations, expert_contribution_d2h_bytes;
  uint64_t expert_merged_h2d_operations, expert_merged_h2d_bytes;
  /* Zero unless a fixed GPU-only paged-KV service can recommend a bounded
     single-request total-token limit for KV and required attention workspace.
     Concurrent requests may not all fit that limit at the same time. */
  uint64_t gpu_only_default_total_tokens;
  /* Cumulative FAST observations for this service. Whole-token member steps
     and GPU-layer visits measure different work units and must not be added.
     Segment CPU/GPU visits and ordinary service-route visits are retired and
     remain zero for Unified execution. Shared backend phase reuse still
     counts actual lower mechanism reuse. Invalidation counts record actual
     retired programs/phases, not every KV page change. */
  uint32_t fast_execution_available;
  uint64_t fast_whole_token_rounds, fast_whole_token_member_steps;
  uint64_t fast_segment_cpu_visits, fast_segment_gpu_visits;
  uint64_t fast_segment_phase_reuses, fast_ordinary_gpu_decode_layer_visits;
  uint64_t fast_direct_program_builds, fast_direct_program_hits;
  uint64_t fast_direct_program_invalidations, fast_segment_phase_invalidations;
  /* Cumulative physical query rows selected into request-owned prefill. */
  uint64_t request_owned_prefill_layer_rows;
  /* Cumulative GPU attention query rows submitted through the experimental
     compiled M-row prefill reader. */
  uint64_t compiled_prefill_layer_rows;
  /* Distinct physical model layers currently using CPU KV in any request.
     Unlike resident_cpu_kv_layers, a layer shared by requests counts once. */
  uint64_t resident_cpu_kv_model_layers;
  /* Distinct CPU-KV model layers belonging to active requests. Held idle
     conversations are excluded; the resident field above still includes them. */
  uint64_t active_cpu_kv_model_layers;
  /* Cumulative work while the execution backend lives; includes requests
     already completed or cancelled. Prefill counts committed new input tokens,
     excluding reused prefixes. Generated tokens include the first output/EOS.
   */
  uint64_t admitted_requests, prefill_tokens, generated_tokens;
  /* Fixed CPU backing plus resident adaptive CPU KV allocations in bytes. */
  uint64_t resident_cpu_kv_bytes;
} vulformer_service_info;

typedef struct vulformer_service_admission_info {
  size_t struct_size;
  uint32_t api_version;
  uint64_t target;
  uint64_t effective_limit;
  uint64_t allocated_capacity;
  uint64_t in_use;
} vulformer_service_admission_info;
/* One entry per physical GPU KV pool, in the service's stable owner order.
   Legacy page counts estimate original registry slots; mixed allocation
   sizes require the exact byte fields. physical_bytes is the physical driver
   allocation charge. device_name is a null-terminated physical-device name. */
typedef struct vulformer_gpu_kv_pool_info {
  size_t struct_size;
  uint32_t api_version;
  uint64_t owner_index;
  char device_name[256];
  uint64_t physical_bytes;
  uint64_t free_pages, reserved_pages, occupied_pages, retiring_pages;
  /* Deprecated reference-slot estimates. Exact attention byte peaks are
     simultaneous charged bytes since the last successful report data call. */
  uint64_t attention_workspace_pages, attention_workspace_peak_pages;
  /* Exact byte accounting for mixed KV/workspace allocation. The preceding
     page fields are legacy reference-slot diagnostics, not token pages. */
  uint64_t capacity_bytes, free_bytes, reserved_bytes, occupied_bytes, retiring_bytes;
  uint64_t attention_workspace_bytes, attention_workspace_peak_bytes;
  uint64_t execution_workspace_bytes;
  uint64_t largest_free_range_bytes;
} vulformer_gpu_kv_pool_info;
/* Cumulative unified recorded-command LRU searches for one GPU pool owner.
   Current-generation replay without a lookup is excluded. Clear retains counts. */
typedef struct vulformer_gpu_command_cache_info {
  size_t struct_size;
  uint32_t api_version;
  uint32_t available;
  uint64_t lookups, hits, misses, insertions, evictions;
} vulformer_gpu_command_cache_info;

typedef int32_t vulformer_weight_placement_kind;
enum { VULFORMER_WEIGHT_PLACEMENT_LAYER=1,
       VULFORMER_WEIGHT_PLACEMENT_EXPERT=2 };
typedef int32_t vulformer_weight_place;
enum { VULFORMER_WEIGHT_PLACE_CPU=1, VULFORMER_WEIGHT_PLACE_GPU=2 };
typedef struct vulformer_weight_placement_entry {
  size_t struct_size;
  uint32_t api_version;
  vulformer_weight_placement_kind kind;
  uint64_t layer, expert;
  vulformer_weight_place place;
} vulformer_weight_placement_entry;
typedef struct vulformer_split_kv_experiment {
  uint32_t selection;
  uint32_t minimum_visible_tokens;
  uint32_t tokens_per_partition;
  uint32_t maximum_partitions;
  uint32_t maximum_base_workgroups;
} vulformer_split_kv_experiment;
typedef struct vulformer_prefill_experiment {
  /* GPU execution uses the unified request-owned route for prefill/decode.
     Values 0/1/2 are legacy numeric aliases of 3, reported as 3 in effective
     GPU parameters. CPU-only execution ignores this optimization selection.
     The field remains for ABI compatibility; it no longer selects old routes. */
  uint32_t selection;
  /* 1 batches compatible prefill query rows in the existing page-summary
     shader. Zero retains the established dispatch organization. */
  uint32_t row_batch;
  /* 1 enables the experimental compiled M-row GPU attention reader where
     its physical preflight succeeds; zero keeps the established reader. */
  uint32_t compiled_reader;
} vulformer_prefill_experiment;
typedef struct vulformer_gpip_experiment {
  /* Zero/one retains one shared-core bank; two selects two charged banks. */
  uint32_t core_banks;
  /* Opt-in same-layer multi-member command composition. Requires two banks. */
  uint32_t multi_member_layer_composition;
} vulformer_gpip_experiment;

enum { VULFORMER_DEFAULT_GPU_PLACEMENT_FORECAST_REQUESTS = 8 };

enum {
  VULFORMER_KV_RELOCATION_LEGACY = 0,
  VULFORMER_KV_RELOCATION_COMPRESSED = 4,
  VULFORMER_DEFAULT_KV_RELOCATION_PLAN = VULFORMER_KV_RELOCATION_COMPRESSED
};

typedef struct vulformer_service_params {
  size_t struct_size;
  uint32_t api_version;
  uint64_t worker_count, active_request_capacity, pending_admission_capacity,
      ready_work_capacity;
  uint64_t physical_batch_member_limit, physical_batch_token_limit;
  /* Zero retains generation results independently of execution capacity.
     Numerical tasks require a positive limit. */
  uint64_t retained_result_capacity;
  uint64_t stream_event_capacity_per_request, failure_diagnostic_capacity;
  /* Optional execution-workspace ceiling; zero means unspecified. */
  uint64_t workspace_limit_bytes;
  uint64_t maximum_message_count, maximum_input_bytes,
      maximum_client_request_id_bytes;
  uint64_t maximum_model_id_bytes, maximum_stop_string_bytes,
      maximum_stop_string_count;
  uint64_t maximum_prompt_tokens, maximum_completion_tokens,
      maximum_retained_text_bytes;
  /* Throughput-first maximum initial admitted-cohort collection delay. A full
     physical-member cohort starts early; zero starts every request
     immediately. */
  uint64_t batch_wait_timeout_ms;
  /* Concurrent shared-Gemma Vulkan layer preparations. Zero selects the
     derived default; effective readback returns the resolved value. */
  uint64_t vulkan_layer_preparation_lane_count;
  /* Concurrent shared-Gemma Vulkan final-logit operations. Zero selects the
     derived default; effective readback returns the resolved value. */
  uint64_t vulkan_finalization_lane_count;
  /* Independent retained-activation representation and computation mode.
     Effective readback returns the exact selected values. */
  vulformer_activation_storage activation_storage;
  vulformer_computation_mode computation_mode;
  /* GPU milliseconds per device and quantized GEMM shape. Includes all
     candidate warm-ups and scored probes. Checked between complete rounds.
     Zero selects 500 ms, or 120000 ms for an explicit table save. */
  uint64_t vulkan_gemm_tuning_budget_ms;
  /* Emit every quantized Vulkan tuning decision and eligible candidate to stderr.
     This diagnostic option does not affect selection or admission. */
  uint32_t vulkan_gemm_tuning_verbose;
  /* Optional UTF-8 JSONL tuning table paths. Recording writes one choice per
     discovered shape; replay requires every encountered shape to be present
     and eligible on the selected device. Paths are copied during creation. */
  const char *vulkan_gemm_tuning_save_path;
  const char *vulkan_gemm_tuning_load_path;
  /* CPU is the default. GPU_ONLY requires selected-device resident KV and
     GPU attention; it never substitutes a CPU KV provider. */
  vulformer_kv_placement kv_placement;
  /* Explicit independent experimental features. Unknown bits reject. */
  vulformer_experimental_features experimental_features;
  /* ADAPTIVE or WEIGHT_OFFLOAD. Zero sizes the pool automatically. A positive
     value sizes its initial KV backing in tokens per physical KV owner,
     rounded to complete pages. Reclaimed weight ranges can add capacity. */
  uint64_t kv_gpu_pool_tokens;
  /* ADAPTIVE only. Zero disables long-context CPU preference. A positive
     threshold excludes projected contexts at/above it from GPU selection. */
  uint64_t kv_cpu_threshold_tokens;
  /* Best-effort contiguous GPU KV runway beyond the prompt at admission and
     defragmentation. The default is 256 tokens; physical pool capacity may
     shorten it without changing the generation limit. */
  uint64_t kv_decode_headroom_tokens;
  /* Independent successful-history budgets. Both zero disable retention.
     Token capacity includes reserved prompt plus maximum generated history;
     physical KV remains bounded by its actual CPU/GPU allocator. */
  uint64_t retained_continuation_capacity, retained_history_token_capacity;
  /* Evict settled, input-waiting GPU KV to CPU while preserving its retained
     continuation. Requires GPU_ONLY or ADAPTIVE KV and retained history;
     zero (the default) preserves the current residency. */
  uint32_t idle_gpu_kv_eviction;
  /* Optional per-service basic sampling defaults. Only fields marked present
     (or carrying a non-default compatibility value) override model metadata. */
  vulformer_sampling_params sampling_defaults;
  /* CPU GEMM input selection within the chosen computation mode. FLOATING
     disables the qualified VNNI converted-input candidate; AUTO retains the
     ordinary selection. This does not change GPU execution. */
  vulformer_cpu_gemm_input cpu_gemm_input;
  /* Appended in ABI 0.1; a shorter caller prefix retains the historical F32. */
  vulformer_kv_storage_mode kv_storage_mode;
  /* Per-service split-KV candidate settings. Zero fields retain defaults;
     selection 1 disables split, 2/4/8/16/32 force that partition count. */
  vulformer_split_kv_experiment split_kv_experiment;
  vulformer_prefill_experiment prefill_experiment;
  /* Recorded attention capacity rounding in pages, not physical KV runway.
     Zero selects the initial eight-page default. */
  uint32_t kv_command_capacity_granularity_pages;
  /* Recording-only LRU entries per physical operation/layer, across banks.
     Zero selects the current default (16); CPU execution ignores these. */
  uint64_t gemm_command_cache_entries;
  uint64_t attention_command_cache_entries;
  /* Debug experiment, ADAPTIVE only: keep physical KV storage owners with
     indices below this prefix on CPU, outside automatic placement decisions.
     Shared readers inherit their owner's tier. Zero disables the experiment. */
  uint32_t kv_fixed_cpu_layer_prefix;
  /* Debug experiment, ADAPTIVE only: pin physical KV owners in the half-open
     range [begin, end) on CPU. Both zero disables this range; it cannot be
     combined with kv_fixed_cpu_layer_prefix. */
  uint32_t kv_fixed_cpu_layer_begin;
  uint32_t kv_fixed_cpu_layer_end;
  /* Borrowed only during creation. The service retains the frozen registry;
     effective readback reports limits but omits this external handle. */
  const vulformer_output_constraint_registry *output_constraint_registry;
  uint64_t maximum_output_constraint_registrations;
  uint64_t maximum_output_constraint_parameter_bytes;
  uint64_t maximum_output_constraint_parameter_nesting;
  uint64_t maximum_output_constraint_parameter_members;
  /* Per-request declared provider byte ceilings, checked before create_state.
     State also bounds each optional clone; zero permits zero bytes only.
     These are admission budgets, not allocations or allocator interception. */
  uint64_t maximum_output_constraint_state_bytes;
  uint64_t maximum_output_constraint_callback_scratch_bytes;
  uint64_t maximum_output_constraint_definition_bytes;
  /* Optional mandatory server policy, copied during service creation. The
     caller's request constraint is intersected with this policy, never a
     replacement. Borrowed selector/JSON pointers are omitted from readback. */
  const vulformer_output_constraint_selection *output_constraint_policy;
  /* Strict JSON nesting ceiling for structured CHAT calls/results. Default64.
     Their source bytes also count against maximum_input_bytes. */
  uint64_t maximum_chat_json_nesting;
  /* CHAT-only construction inputs, omitted together from effective readback.
     The copied immutable catalog is used by readiness and every CHAT render. */
  const vulformer_service_tool_definition *chat_tools;
  size_t chat_tool_count;
  /* Aggregate source name/description/schema bytes; default1MiB. */
  uint64_t maximum_chat_tool_bytes;
  /* Defaults to AUTO; effective readback reports a resolved profile or NONE.
     This verifies CHAT wire binding, not automatic tool execution/enabling. */
  vulformer_tool_profile tool_profile;
  /* Optional simultaneous prefill cap. With dynamic execution slots zero
     leaves prefill unrestricted. Fixed services resolve zero to their capacity. */
  uint64_t maximum_prefill_requests;
  /* Automatic dynamic GPU layer placement prices execution-slot growth to
     this many requests (zero selects the default eight). This is a soft
     placement forecast, not preallocation or an admission ceiling. Fixed
     services retain their explicit capacity; one prices only the bootstrap. */
  uint64_t gpu_placement_forecast_requests;
  /* Dynamic execution-slot idle interval, in seconds. Zero selects the
     default of 60 seconds. Existing progress/completion events attempt one unused-slot
     retirement after this interval; active work is never timed out. */
  uint64_t execution_slot_idle_seconds;
  /* Minimum physical workspace width while a dynamic Vulkan service is
     prefilling. Zero preserves the native default of one row. */
  uint64_t physical_prefill_minimum_rows;
  /* Zero uses physical_batch_token_limit for the prefill maximum. A smaller
     maximum leaves the general physical batch ceiling available to decode. */
  uint64_t physical_prefill_maximum_rows;
  /* Requested Vulkan KV defrag scratch per device, in bytes. The allocation
     covers at least 1 MiB (including for zero) and the largest GPU KV plane
     page. CPU services do not allocate this buffer. */
  uint64_t vulkan_kv_defrag_scratch_bytes;
  /* Shared MTP verification attention rows per execution slot. Zero selects
     four. The coordinator fits all selected drafts to the aggregate budget
     by shortening the longest drafts; this is not a per-request draft cap. */
  uint64_t mtp_attention_rows;
  /* Total additional host-visible Vulkan argument and transfer arena budget
     across the service in bytes. Zero selects automatic sizing. */
  uint64_t vulkan_host_arena_bytes;
  /* Optional UTF-8 cache directory, copied during creation. NULL disables
     startup cache file I/O. */
  const char *vulkan_startup_cache_directory;
  /* Forecast-only margin after decode headroom for each incoming queued
     request. UINT64_MAX uses decode headroom for adaptive WAIT_FOR_GPU_KV_ADMISSION
     and leaves fixed GPU lifetime admission unchanged. A finite value also
     enables the incoming forecast in GPU-only mode. No KV is allocated for it. */
  uint64_t gpu_admission_extra_tokens;
  /* Vulkan KV relocation plan. The initializer selects compressed.
     An explicit VULFORMER_KV_RELOCATION_LEGACY selects DCC.
     Maximum total device writes per thousand moving bytes. Zero selects 2000. */
  uint32_t relocation_plan, relocation_amplification;
} vulformer_service_params;

VULFORMER_API void VULFORMER_CALL
vulformer_output_constraint_definition_options_init(vulformer_output_constraint_definition_options *);
VULFORMER_API void VULFORMER_CALL
vulformer_output_constraint_callbacks_v1_init(vulformer_output_constraint_callbacks_v1 *);
VULFORMER_API void VULFORMER_CALL
vulformer_output_constraint_factory_callbacks_v1_init(vulformer_output_constraint_factory_callbacks_v1 *);
VULFORMER_API void VULFORMER_CALL
vulformer_output_constraint_selection_init(vulformer_output_constraint_selection *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_create_callback(
    const vulformer_output_constraint_callbacks_v1 *,
    const vulformer_output_constraint_definition_options *, void *,
    vulformer_output_constraint_definition **);
VULFORMER_API void VULFORMER_CALL
vulformer_output_constraint_definition_free(vulformer_output_constraint_definition *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_create(vulformer_output_constraint_registry **);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register(
    vulformer_output_constraint_registry *, vulformer_string_view,
    const vulformer_output_constraint_factory_callbacks_v1 *, void *);
/* Explicit server registration of the built-in vulformer.choice.v1 provider.
   Uses ordinary duplicate-name, capacity and pre-service freeze rules. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register_choice(
    vulformer_output_constraint_registry *);
/* Explicit native regex, recursive GBNF and JSON Schema providers. Parameters and
   supported syntax are specified in OUTPUT_CONSTRAINTS Section 15. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register_regex(
    vulformer_output_constraint_registry *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register_gbnf(
    vulformer_output_constraint_registry *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_output_constraint_registry_register_json_schema(
    vulformer_output_constraint_registry *);
VULFORMER_API void VULFORMER_CALL
vulformer_output_constraint_registry_free(vulformer_output_constraint_registry *);

VULFORMER_API void VULFORMER_CALL
vulformer_sampling_params_init(vulformer_sampling_params *);
VULFORMER_API void VULFORMER_CALL
vulformer_generation_request_init(vulformer_generation_request *);
VULFORMER_API void VULFORMER_CALL
vulformer_service_params_init(vulformer_service_params *);
VULFORMER_API void VULFORMER_CALL
vulformer_tool_output_options_init(vulformer_tool_output_options *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_get_effective_params(const vulformer_service *,
                                       vulformer_service_params *);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_service_create(
    struct vulformer_model *, const vulformer_service_params *,
    vulformer_service **);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_close(vulformer_service *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_free(vulformer_service *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_model_count(const vulformer_service *, size_t *);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_service_model_info(
    const vulformer_service *, size_t, vulformer_model_info *);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_model_get_info(
    const struct vulformer_model *, vulformer_model_info *);
/* Checks implemented model task support without creating a service/request
   or reserving execution capacity. Known but unavailable tasks return
   UNSUPPORTED; unknown kind values return INVALID_ARGUMENT. */
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_model_check_task(
    const struct vulformer_model *, vulformer_task_kind);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_service_submit(
    vulformer_service *, const vulformer_generation_request *,
    vulformer_request **);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_request_cancel(vulformer_request *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_request_wait(vulformer_request *, uint64_t);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_request_get_info(const vulformer_request *, vulformer_request_info *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_request_get_effective_sampling(const vulformer_request *,
                                         vulformer_sampling_params *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_request_take_result(vulformer_request *, vulformer_result **);
VULFORMER_API void VULFORMER_CALL vulformer_request_free(vulformer_request *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_request_next_event(vulformer_request *, uint64_t, vulformer_event **);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_event_get_info(const vulformer_event *, vulformer_event_info *);
VULFORMER_API void VULFORMER_CALL vulformer_event_free(vulformer_event *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_result_get_info(const vulformer_result *, vulformer_result_info *);
/* Frees retained history with the result unless get_continuation exported its
   handle. An exported handle retains history until continuation_free. */
VULFORMER_API void VULFORMER_CALL vulformer_result_free(vulformer_result *);
/* Retrieve the same independently owned reference on repeated calls. Freeing
   a result does not release it; release explicitly or close the service. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_result_get_continuation(const vulformer_result *,
                                  vulformer_continuation **);
VULFORMER_API void VULFORMER_CALL
vulformer_continuation_free(vulformer_continuation *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_get_info(const vulformer_service *, vulformer_service_info *);
/* Generation admission readback. A contemporaneous submit may return WOULD_BLOCK. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_get_admission_info(const vulformer_service *,
                                    vulformer_service_admission_info *);
/* Fixed-capacity generation services accept a limit within their allocation.
   Automatic generation services acknowledge the write and keep scaling. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_set_admission_limit(vulformer_service *, uint64_t);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_get_gpu_command_cache_info(
    const vulformer_service *, size_t gpu_owner_index,
    vulformer_gpu_command_cache_info *out);

VULFORMER_API void VULFORMER_CALL
vulformer_gpu_kv_pool_info_init(vulformer_gpu_kv_pool_info *);
/* A null entries pointer with capacity zero returns the required count.
   Values are a current snapshot and can change between the count and data
   calls. CPU-only services return zero entries. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_get_gpu_kv_pools(const vulformer_service *,
                                   vulformer_gpu_kv_pool_info *entries,
                                   size_t entry_capacity,
                                   size_t *required_count);
/* A successful data call begins the next workspace peak interval at the
   current allocation. Count queries and errors do not consume the interval.
   Use one reporting owner per service; get_gpu_kv_pools is non-consuming. */
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_take_gpu_kv_pool_report(
    const vulformer_service *, vulformer_gpu_kv_pool_info *entries,
    size_t entry_capacity, size_t *required_count);
/* A null entries pointer with capacity zero returns the required count.
   Entries are the immutable executed layer/expert providers, not a replay of
   the caller's placement rules. Only selected mixed services expose them. */
VULFORMER_API void VULFORMER_CALL
vulformer_weight_placement_entry_init(vulformer_weight_placement_entry *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_service_get_fixed_weight_placements(
    const vulformer_service *, vulformer_weight_placement_entry *entries,
    size_t entry_capacity, size_t *required_count);
#ifdef __cplusplus
}
#endif
#endif
#endif
