#ifndef VULFORMER_H
#define VULFORMER_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handles - All hidden behind opaque pointers (ABI safe) */
typedef struct vulformer_engine* vulformer_engine_t;
typedef struct vulformer_config* vulformer_config_t;
typedef struct vulformer_sampling_params* vulformer_sampling_params_t;
typedef struct vulformer_media_input* vulformer_media_input_t;
typedef struct vulformer_content_block* vulformer_content_block_t;
typedef struct vulformer_multimodal_inputs* vulformer_multimodal_inputs_t;
typedef struct vulformer_output_block* vulformer_output_block_t;
typedef struct vulformer_request_status* vulformer_request_status_t;
typedef struct vulformer_usage_metrics* vulformer_usage_metrics_t;

typedef uint64_t vulformer_request_id_t;

typedef enum {
    VULFORMER_STATUS_PENDING   = 0,
    VULFORMER_STATUS_RUNNING   = 1,
    VULFORMER_STATUS_FINISHED  = 2,
    VULFORMER_STATUS_ABORTED   = 3,
    VULFORMER_STATUS_FAILED    = 4
} vulformer_status_t;

typedef enum {
    VULFORMER_FINISH_STOP_TOKEN = 0,
    VULFORMER_FINISH_LENGTH     = 1,
    VULFORMER_FINISH_ABORTED    = 2
} vulformer_finish_reason_t;

typedef enum {
    VULFORMER_CONTENT_TEXT  = 0,
    VULFORMER_CONTENT_IMAGE = 1,
    VULFORMER_CONTENT_AUDIO = 2
} vulformer_content_type_t;

typedef enum {
    VULFORMER_MODEL_GGUF = 0,
    VULFORMER_MODEL_HF   = 1,
    VULFORMER_MODEL_LEGACY = 2
} vulformer_model_type_t;

typedef enum {
    VULFORMER_BACKEND_CPU    = 0,
    VULFORMER_BACKEND_VULKAN = 1
} vulformer_backend_kind_t;

typedef enum {
    VULFORMER_RESIDENT_FFN_OFF    = 0,
    VULFORMER_RESIDENT_FFN_VULKAN = 1
} vulformer_resident_ffn_backend_t;

typedef enum {
    VULFORMER_OUTPUT_TEXT       = 1 << 0,
    VULFORMER_OUTPUT_LOGITS     = 1 << 1,
    VULFORMER_OUTPUT_PERPLEXITY = 1 << 2,
    VULFORMER_OUTPUT_DUMP       = 1 << 3
} vulformer_output_flags_t;

/* Trace flags for debugging and monitoring */
#define VULFORMER_TRACE_STEP       (1ULL << 0)
#define VULFORMER_TRACE_MODEL      (1ULL << 1)
#define VULFORMER_TRACE_TOKENIZER  (1ULL << 2)
#define VULFORMER_TRACE_ANOMALY    (1ULL << 3)
#define VULFORMER_TRACE_CONFIG     (1ULL << 4)

/* -------------------------------------------------------------------------
   Configuration Management (Opaque)
   ------------------------------------------------------------------------- */
vulformer_config_t vulformer_config_create(void);
void vulformer_config_destroy(vulformer_config_t config);

void vulformer_config_set_trace_flags(vulformer_config_t config, uint64_t flags);
void vulformer_config_set_model_type(vulformer_config_t config, vulformer_model_type_t type);
void vulformer_config_set_model_path(vulformer_config_t config, const char* path);
void vulformer_config_set_vocab_path(vulformer_config_t config, const char* path); /* Note: Set to NULL for GGUF */
void vulformer_config_set_max_batch_size(vulformer_config_t config, int max_batch_size);
void vulformer_config_set_num_threads(vulformer_config_t config, int num_threads);
void vulformer_config_set_gemm_backend(vulformer_config_t config, vulformer_backend_kind_t backend);
void vulformer_config_set_experimental_resident_ffn_backend(vulformer_config_t config, vulformer_resident_ffn_backend_t backend);

void vulformer_config_set_dump_embed_path(vulformer_config_t config, const char* path);
void vulformer_config_set_dump_attn_path(vulformer_config_t config, const char* path);
void vulformer_config_set_dump_mlp_path(vulformer_config_t config, const char* path);
void vulformer_config_set_dump_logits_path(vulformer_config_t config, const char* path);

const char* vulformer_config_get_model_path(vulformer_config_t config);
vulformer_model_type_t vulformer_config_get_model_type(vulformer_config_t config);

const char* vulformer_config_get_dump_embed_path(vulformer_config_t config);
const char* vulformer_config_get_dump_attn_path(vulformer_config_t config);
const char* vulformer_config_get_dump_mlp_path(vulformer_config_t config);
const char* vulformer_config_get_dump_logits_path(vulformer_config_t config);

/* -------------------------------------------------------------------------
   Sampling Parameters (Opaque)
   ------------------------------------------------------------------------- */
vulformer_sampling_params_t vulformer_sampling_params_create(void);
void vulformer_sampling_params_destroy(vulformer_sampling_params_t params);
void vulformer_sampling_params_set_temp(vulformer_sampling_params_t params, float temp);
void vulformer_sampling_params_set_top_p(vulformer_sampling_params_t params, float top_p);
void vulformer_sampling_params_set_max_tokens(vulformer_sampling_params_t params, int max_tokens);
void vulformer_sampling_params_set_output_flags(vulformer_sampling_params_t params, vulformer_output_flags_t flags);
void vulformer_sampling_params_set_add_bos(vulformer_sampling_params_t params, int add_bos);
vulformer_output_flags_t vulformer_sampling_params_get_output_flags(vulformer_sampling_params_t params);

/* -------------------------------------------------------------------------
   Media & Input Management
   ------------------------------------------------------------------------- */
vulformer_media_input_t vulformer_media_input_create(const uint8_t* data, size_t size, const char* mime_type);
void vulformer_media_input_set_image_dimensions(vulformer_media_input_t media, int width, int height);
void vulformer_media_input_destroy(vulformer_media_input_t media);

vulformer_content_block_t vulformer_content_block_create_text(const char* text);
vulformer_content_block_t vulformer_content_block_create_media(vulformer_media_input_t media);
void vulformer_content_block_destroy(vulformer_content_block_t block);

vulformer_multimodal_inputs_t vulformer_multimodal_inputs_create(vulformer_sampling_params_t params);
void vulformer_multimodal_inputs_add_block(vulformer_multimodal_inputs_t inputs, vulformer_content_block_t block);
void vulformer_multimodal_inputs_destroy(vulformer_multimodal_inputs_t inputs);

/* -------------------------------------------------------------------------
   Lifecycle & Engine Specs
   ------------------------------------------------------------------------- */

/**
 * @brief Initializes the model based on the specified configuration.
 * @note Even if initialization (file loading or GPU context creation) fails,
 * it always returns a valid handle (not NULL) containing the error message and an incomplete state.
 */
vulformer_engine_t vulformer_initialize(vulformer_config_t config);

/**
 * @brief Checks if the engine was successfully initialized and is ready for inference.
 * @return 1 (true) if properly initialized, 0 (false) if loading failed or in an error state.
 */
int vulformer_engine_is_initialized(vulformer_engine_t engine);

/**
 * @brief Retrieves the specific reason (error message) for initialization failure.
 * @return Pointer to the error message string. NULL if initialization was successful.
 */
const char* vulformer_engine_get_init_error(vulformer_engine_t engine);

/**
 * @brief Shuts down the engine and releases resources.
 * @note Even for handles where initialization failed, this function must be callable to prevent memory leaks.
 */
void vulformer_shutdown(vulformer_engine_t engine);

vulformer_config_t vulformer_engine_get_config(vulformer_engine_t engine);
int vulformer_engine_get_model_dim(vulformer_engine_t engine);
int vulformer_engine_get_vocab_size(vulformer_engine_t engine);
int vulformer_engine_get_actual_vocab_size(vulformer_engine_t engine);
const char* vulformer_engine_get_chat_template(vulformer_engine_t engine);

/**
 * @brief Pops the oldest log message from the internal log queue.
 * @param engine Engine handle
 * @return Pointer to the log message string, or NULL if the queue is empty.
 * @note The returned pointer is owned by the engine and will be invalidated on the next call to this function or engine destruction.
 */
const char* vulformer_engine_pop_log(vulformer_engine_t engine);

/* -------------------------------------------------------------------------
   Execution & Convenience APIs
   ------------------------------------------------------------------------- */
vulformer_request_id_t vulformer_add_request(vulformer_engine_t engine, vulformer_multimodal_inputs_t inputs);

/* Convenience function to directly submit pure text inference requests */
vulformer_request_id_t vulformer_add_text_request(vulformer_engine_t engine, const char* text, vulformer_sampling_params_t params);

/**
 * @brief Performs fully synchronous text generation (no threading or polling loop required).
 * Blocks the calling thread and does not return until generation is complete or max tokens are reached.
 * @param engine Engine handle
 * @param text Input prompt
 * @param params Sampling parameters
 * @param out_buf Buffer to store the generated text (output after the prompt)
 * @param buf_size Maximum size of the buffer
 * @return 0 on success, negative error code on failure or buffer insufficiency
 */
int vulformer_generate_text_sync(vulformer_engine_t engine, const char* text, vulformer_sampling_params_t params, char* out_buf, size_t buf_size);

void vulformer_abort_request(vulformer_engine_t engine, vulformer_request_id_t request_id);
void vulformer_free_request(vulformer_engine_t engine, vulformer_request_id_t request_id);

/* -------------------------------------------------------------------------
   Output Inspection (Extended with Logits/Perplexity)
   ------------------------------------------------------------------------- */
int vulformer_poll_output(vulformer_engine_t engine, vulformer_request_id_t request_id, vulformer_output_block_t* out_blocks, size_t* count, vulformer_output_flags_t flags);
const char* vulformer_output_block_get_text_delta(vulformer_output_block_t block);
int vulformer_output_block_is_finished(vulformer_output_block_t block);
void vulformer_output_block_destroy(vulformer_output_block_t block);

/* Extended interface for evaluation and debugging */
float vulformer_output_block_get_perplexity(vulformer_output_block_t block);
const float* vulformer_output_block_get_logits(vulformer_output_block_t block, size_t* size);

/* Dump data accessors */
const float* vulformer_output_block_get_dump_embed(vulformer_output_block_t block, size_t* size);
const float* vulformer_output_block_get_dump_attn(vulformer_output_block_t block, size_t* size);
const float* vulformer_output_block_get_dump_mlp(vulformer_output_block_t block, size_t* size);
const float* vulformer_output_block_get_dump_logits(vulformer_output_block_t block, size_t* size);

/* -------------------------------------------------------------------------
   Status & Metrics
   ------------------------------------------------------------------------- */
vulformer_request_status_t vulformer_get_request_status(vulformer_engine_t engine, vulformer_request_id_t request_id);
vulformer_status_t vulformer_request_status_get_code(vulformer_request_status_t status);
vulformer_usage_metrics_t vulformer_request_status_get_usage(vulformer_request_status_t status);
const char* vulformer_request_status_get_error_message(vulformer_request_status_t status);
void vulformer_request_status_destroy(vulformer_request_status_t status);

int vulformer_usage_metrics_get_prompt_tokens(vulformer_usage_metrics_t metrics);
int vulformer_usage_metrics_get_completion_tokens(vulformer_usage_metrics_t metrics);
float vulformer_usage_metrics_get_prefill_time_ms(vulformer_usage_metrics_t metrics);
float vulformer_usage_metrics_get_decode_time_ms(vulformer_usage_metrics_t metrics);
void vulformer_usage_metrics_destroy(vulformer_usage_metrics_t metrics);

#ifdef __cplusplus
}
#endif

#endif // VULFORMER_H
