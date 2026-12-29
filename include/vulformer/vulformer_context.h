#ifndef VULFORMER_PUBLIC_H
#include <vulformer/vulformer.h>
#else
#ifndef VULFORMER_CONTEXT_H
#define VULFORMER_CONTEXT_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct vulformer_context vulformer_context;
typedef struct vulformer_sampler vulformer_sampler;
typedef bool (*vulformer_abort_callback)(void *);
typedef bool (*vulformer_eval_callback)(void *, bool, void *);
typedef int32_t vulformer_data_type;
typedef int32_t vulformer_context_type;
typedef int32_t vulformer_rope_scaling_type;
typedef int32_t vulformer_pooling_type;
typedef int32_t vulformer_attention_type;
typedef int32_t vulformer_flash_attn_type;
typedef struct vulformer_sampler_seq_config { vulformer_seq_id seq_id; struct vulformer_sampler * sampler; } vulformer_sampler_seq_config;
typedef struct vulformer_context_params {
    uint32_t n_ctx, n_batch, n_ubatch, n_seq_max, n_rs_seq, n_outputs_max;
    int32_t n_threads, n_threads_batch;
    vulformer_context_type ctx_type; vulformer_rope_scaling_type rope_scaling_type;
    vulformer_pooling_type pooling_type; vulformer_attention_type attention_type;
    vulformer_flash_attn_type flash_attn_type;
    float rope_freq_base, rope_freq_scale, yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow;
    uint32_t yarn_orig_ctx; float defrag_thold;
    vulformer_eval_callback cb_eval; void * cb_eval_user_data;
    vulformer_data_type type_k, type_v;
    vulformer_abort_callback abort_callback; void * abort_callback_data;
    bool embeddings, offload_kqv, no_perf, op_offload, swa_full, kv_unified;
    vulformer_sampler_seq_config * samplers; size_t n_samplers;
    struct vulformer_context * ctx_other;
} vulformer_context_params;
typedef struct vulformer_batch {
    int32_t n_tokens; vulformer_token * token; float * embd; vulformer_pos * pos;
    int32_t * n_seq_id; vulformer_seq_id ** seq_id; int8_t * logits;
} vulformer_batch;
typedef struct vulformer_chat_message { const char * role; const char * content; } vulformer_chat_message;

VULFORMER_API vulformer_context_params VULFORMER_CALL vulformer_context_default_params(void);
VULFORMER_API struct vulformer_context * VULFORMER_CALL vulformer_init_from_model(struct vulformer_model *, vulformer_context_params);
VULFORMER_API void VULFORMER_CALL vulformer_free(struct vulformer_context *);
VULFORMER_API const struct vulformer_model * VULFORMER_CALL vulformer_get_model(const struct vulformer_context *);
VULFORMER_API uint32_t VULFORMER_CALL vulformer_n_ctx(const struct vulformer_context *);
VULFORMER_API uint32_t VULFORMER_CALL vulformer_n_batch(const struct vulformer_context *);
VULFORMER_API uint32_t VULFORMER_CALL vulformer_n_ubatch(const struct vulformer_context *);
VULFORMER_API uint32_t VULFORMER_CALL vulformer_n_seq_max(const struct vulformer_context *);
VULFORMER_API vulformer_batch VULFORMER_CALL vulformer_batch_get_one(vulformer_token *, int32_t);
VULFORMER_API vulformer_batch VULFORMER_CALL vulformer_batch_init(int32_t, int32_t, int32_t);
VULFORMER_API void VULFORMER_CALL vulformer_batch_free(vulformer_batch);
VULFORMER_API int32_t VULFORMER_CALL vulformer_decode(struct vulformer_context *, vulformer_batch);
VULFORMER_API float * VULFORMER_CALL vulformer_get_logits(struct vulformer_context *);
VULFORMER_API float * VULFORMER_CALL vulformer_get_logits_ith(struct vulformer_context *, int32_t);
VULFORMER_API void VULFORMER_CALL vulformer_set_n_threads(struct vulformer_context *, int32_t, int32_t);
VULFORMER_API int32_t VULFORMER_CALL vulformer_n_threads(struct vulformer_context *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_n_threads_batch(struct vulformer_context *);
VULFORMER_API void VULFORMER_CALL vulformer_set_abort_callback(struct vulformer_context *, vulformer_abort_callback, void *);
VULFORMER_API void VULFORMER_CALL vulformer_synchronize(struct vulformer_context *);
VULFORMER_API int32_t VULFORMER_CALL vulformer_chat_builtin_templates(const char **, size_t);
VULFORMER_API int32_t VULFORMER_CALL vulformer_chat_apply_template(const char *, const vulformer_chat_message *, size_t, bool, char *, int32_t);

typedef int32_t vulformer_backend_preference;
enum { VULFORMER_BACKEND_PREFERENCE_AUTO=0, VULFORMER_BACKEND_PREFERENCE_CPU=1, VULFORMER_BACKEND_PREFERENCE_VULKAN=2 };
typedef int32_t vulformer_resident_ffn_mode;
enum { VULFORMER_RESIDENT_FFN_OFF=0, VULFORMER_RESIDENT_FFN_AUTO=1, VULFORMER_RESIDENT_FFN_VULKAN=2 };
typedef struct vulformer_context_options {
    size_t struct_size; uint32_t api_version;
    uint64_t context_tokens, logical_batch_tokens, physical_microbatch_tokens, maximum_sequences;
    uint64_t worker_count, kv_memory_limit_bytes;
    vulformer_backend_preference gemm_backend; vulformer_resident_ffn_mode resident_ffn;
    uint64_t trace_flags;
    vulformer_string_view dump_embedding_path, dump_attention_path, dump_mlp_path, dump_logits_path;
    const vulformer_device_selection * devices; size_t device_count;
} vulformer_context_options;
VULFORMER_API void VULFORMER_CALL vulformer_context_options_init(vulformer_context_options *);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_context_create(struct vulformer_model *, const vulformer_context_options *, struct vulformer_context **);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_context_get_effective_options(const struct vulformer_context *, vulformer_context_options *);
#ifdef __cplusplus
}
#endif
#endif
#endif
