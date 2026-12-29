#ifndef VULFORMER_PUBLIC_H
#include <vulformer/vulformer.h>
#else
#ifndef VULFORMER_MODEL_H
#define VULFORMER_MODEL_H
#ifdef __cplusplus
extern "C" {
#endif

#define VULFORMER_DEFAULT_SEED 0xFFFFFFFFu
#define VULFORMER_TOKEN_NULL (-1)
typedef int32_t vulformer_pos;
typedef int32_t vulformer_token;
typedef int32_t vulformer_seq_id;
typedef struct vulformer_model vulformer_model;
typedef struct vulformer_vocab vulformer_vocab;
struct vulformer_backend_device;
struct vulformer_backend_buffer_type;
typedef struct vulformer_backend_device * vulformer_backend_device_t;
typedef struct vulformer_backend_buffer_type * vulformer_backend_buffer_type_t;
typedef bool (*vulformer_progress_callback)(float, void *);

typedef int32_t vulformer_split_mode;
enum {
    VULFORMER_SPLIT_MODE_NONE = 0,
    VULFORMER_SPLIT_MODE_LAYER = 1,
    VULFORMER_SPLIT_MODE_ROW = 2,
    VULFORMER_SPLIT_MODE_TENSOR = 3
};
typedef struct vulformer_model_tensor_buft_override {
    const char * pattern;
    vulformer_backend_buffer_type_t buft;
} vulformer_model_tensor_buft_override;
typedef struct vulformer_model_kv_override vulformer_model_kv_override;
typedef struct vulformer_model_params {
    vulformer_backend_device_t * devices;
    const vulformer_model_tensor_buft_override * tensor_buft_overrides;
    int32_t n_gpu_layers;
    vulformer_split_mode split_mode;
    int32_t main_gpu;
    const float * tensor_split;
    vulformer_progress_callback progress_callback;
    void * progress_callback_user_data;
    const vulformer_model_kv_override * kv_overrides;
    bool vocab_only;
    bool use_mmap;
    bool use_direct_io;
    bool use_mlock;
    bool check_tensors;
    bool use_extra_bufts;
    bool no_host;
    bool no_alloc;
} vulformer_model_params;

typedef struct vulformer_device_selection {
    size_t struct_size; uint32_t api_version; vulformer_string_view device_id;
    uint64_t memory_limit_bytes; uint32_t required;
} vulformer_device_selection;
typedef int32_t vulformer_placement_target_kind;
enum { VULFORMER_PLACEMENT_ALL=1, VULFORMER_PLACEMENT_LAYER_RANGE=2,
       VULFORMER_PLACEMENT_TENSOR_PREFIX=3,
       VULFORMER_PLACEMENT_EXPERT_RANGE=4 };
typedef struct vulformer_tensor_placement_rule {
    size_t struct_size; uint32_t api_version; vulformer_placement_target_kind target_kind;
    uint64_t layer_begin; uint64_t layer_end; vulformer_string_view tensor_name_prefix;
    size_t device_selection_index;
    uint64_t expert_begin; uint64_t expert_end;
} vulformer_tensor_placement_rule;
/* Select automatic depth, enabling an embedded predictor when the model has one. */
#define VULFORMER_MTP_DRAFT_TOKENS_AUTO UINT64_MAX
typedef struct vulformer_model_load_options {
    size_t struct_size; uint32_t api_version; vulformer_string_view model_id;
    vulformer_string_view format_hint; vulformer_string_view vocabulary_path;
    uint32_t use_mmap; uint32_t use_mlock; uint32_t verify_tensors;
    const vulformer_device_selection * devices; size_t device_count;
    const vulformer_tensor_placement_rule * placement_rules; size_t placement_rule_count;
    uint32_t auto_balance_selected_gpus;
    /* Explicit compatible GGUF image projector for the selected text model. */
    vulformer_string_view image_projector_path;
    /* Optional matched Gemma 4 assistant package for generation. */
    vulformer_string_view mtp_assistant_path;
    /* Draft tokens per round before capacity limits. Zero uses automatic depth
       with a supplied assistant and leaves embedded prediction off.
       VULFORMER_MTP_DRAFT_TOKENS_AUTO enables automatic depth for embedded predictors. */
    uint64_t mtp_draft_tokens;
    /* Optional selected Vulkan GPU for MTP. Empty prefers greatest free budget. */
    vulformer_string_view mtp_device_id;
} vulformer_model_load_options;

VULFORMER_API vulformer_model_params VULFORMER_CALL vulformer_model_default_params(void);
VULFORMER_API void VULFORMER_CALL vulformer_backend_init(void);
VULFORMER_API void VULFORMER_CALL vulformer_backend_free(void);
VULFORMER_API bool VULFORMER_CALL vulformer_supports_mmap(void);
VULFORMER_API bool VULFORMER_CALL vulformer_supports_mlock(void);
VULFORMER_API bool VULFORMER_CALL vulformer_supports_gpu_offload(void);
VULFORMER_API bool VULFORMER_CALL vulformer_supports_rpc(void);
VULFORMER_API struct vulformer_model * VULFORMER_CALL vulformer_model_load_from_file(const char *, vulformer_model_params);
VULFORMER_API void VULFORMER_CALL vulformer_model_free(struct vulformer_model *);
VULFORMER_API const struct vulformer_vocab * VULFORMER_CALL vulformer_model_get_vocab(const struct vulformer_model *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_model_n_ctx_train(const struct vulformer_model *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_model_n_embd(const struct vulformer_model *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_model_n_layer(const struct vulformer_model *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_model_n_head(const struct vulformer_model *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_model_n_head_kv(const struct vulformer_model *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_vocab_n_tokens(const struct vulformer_vocab *);
VULFORMER_API vulformer_token VULFORMER_CALL vulformer_vocab_bos(const struct vulformer_vocab *);
VULFORMER_API vulformer_token VULFORMER_CALL vulformer_vocab_eos(const struct vulformer_vocab *);
VULFORMER_API vulformer_token VULFORMER_CALL vulformer_vocab_eot(const struct vulformer_vocab *);
VULFORMER_API bool VULFORMER_CALL vulformer_vocab_is_eog(const struct vulformer_vocab *, vulformer_token);
VULFORMER_API bool VULFORMER_CALL vulformer_vocab_get_add_bos(const struct vulformer_vocab *);
VULFORMER_API bool VULFORMER_CALL vulformer_vocab_get_add_eos(const struct vulformer_vocab *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_tokenize(const struct vulformer_vocab *, const char *, int32_t, vulformer_token *, int32_t, bool, bool);
VULFORMER_API int32_t VULFORMER_CALL vulformer_token_to_piece(const struct vulformer_vocab *, vulformer_token, char *, int32_t, int32_t, bool);
VULFORMER_API int32_t VULFORMER_CALL vulformer_detokenize(const struct vulformer_vocab *, const vulformer_token *, int32_t, char *, int32_t, bool, bool);
VULFORMER_API void VULFORMER_CALL vulformer_device_selection_init(vulformer_device_selection *);
VULFORMER_API void VULFORMER_CALL vulformer_tensor_placement_rule_init(vulformer_tensor_placement_rule *);
VULFORMER_API void VULFORMER_CALL vulformer_model_load_options_init(vulformer_model_load_options *);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_model_load(vulformer_string_view, const vulformer_model_load_options *, struct vulformer_model **);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_model_get_effective_load_options(const struct vulformer_model *, vulformer_model_load_options *);

#ifdef __cplusplus
}
#endif
#endif
#endif
