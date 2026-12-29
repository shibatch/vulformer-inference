#include "vulformer.h"
#include "vulformer_internal.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace {

constexpr const char *kRetiredRuntimeDiagnostic =
    "legacy runtime retired; use the native model/service API";

template <typename T>
void require_handle(T *handle, uint32_t magic, const char *name) {
  if (!handle || handle->magic != magic)
    throw std::runtime_error(std::string("Invalid ") + name + " handle");
}

template <typename T>
const float *vector_data(const T &values, size_t *size) {
  if (size)
    *size = values.size();
  return values.empty() ? nullptr : values.data();
}

} // namespace

extern "C" {

vulformer_config_t vulformer_config_create(void) { return new vulformer_config; }

void vulformer_config_destroy(vulformer_config_t config) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  config->magic = 0;
  delete config;
}

void vulformer_config_set_trace_flags(vulformer_config_t config,
                                      uint64_t flags) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  config->trace_flags = flags;
}

void vulformer_config_set_model_type(vulformer_config_t config,
                                     vulformer_model_type_t type) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  config->model_type = type;
}

void vulformer_config_set_model_path(vulformer_config_t config,
                                     const char *path) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  config->model_path = path ? path : "";
}

void vulformer_config_set_vocab_path(vulformer_config_t config,
                                     const char *path) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  config->vocab_path = path ? path : "";
}

void vulformer_config_set_max_batch_size(vulformer_config_t config,
                                         int max_batch_size) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  config->max_batch_size = max_batch_size;
}

void vulformer_config_set_num_threads(vulformer_config_t config,
                                      int num_threads) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  config->num_threads = num_threads;
}

void vulformer_config_set_gemm_backend(vulformer_config_t config,
                                       vulformer_backend_kind_t backend) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  if (backend != VULFORMER_BACKEND_CPU && backend != VULFORMER_BACKEND_VULKAN)
    throw std::runtime_error("Invalid vulformer_backend_kind_t value");
  config->execution_backend = backend;
}

void vulformer_config_set_experimental_resident_ffn_backend(
    vulformer_config_t config, vulformer_resident_ffn_backend_t backend) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  if (backend != VULFORMER_RESIDENT_FFN_OFF &&
      backend != VULFORMER_RESIDENT_FFN_VULKAN)
    throw std::runtime_error("Invalid vulformer_resident_ffn_backend_t value");
  config->resident_ffn_backend = backend;
}

#define VULFORMER_DEFINE_CONFIG_PATH_SETTER(name, member)                       \
  void name(vulformer_config_t config, const char *path) {                      \
    require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");           \
    config->member = path ? path : "";                                          \
  }

VULFORMER_DEFINE_CONFIG_PATH_SETTER(vulformer_config_set_dump_embed_path,
                                    dump_embed_path)
VULFORMER_DEFINE_CONFIG_PATH_SETTER(vulformer_config_set_dump_attn_path,
                                    dump_attn_path)
VULFORMER_DEFINE_CONFIG_PATH_SETTER(vulformer_config_set_dump_mlp_path,
                                    dump_mlp_path)
VULFORMER_DEFINE_CONFIG_PATH_SETTER(vulformer_config_set_dump_logits_path,
                                    dump_logits_path)

#undef VULFORMER_DEFINE_CONFIG_PATH_SETTER

const char *vulformer_config_get_model_path(vulformer_config_t config) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  return config->model_path.c_str();
}

vulformer_model_type_t
vulformer_config_get_model_type(vulformer_config_t config) {
  require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");
  return config->model_type;
}

#define VULFORMER_DEFINE_CONFIG_PATH_GETTER(name, member)                       \
  const char *name(vulformer_config_t config) {                                 \
    require_handle(config, VULFORMER_MAGIC_CONFIG, "configuration");           \
    return config->member.c_str();                                               \
  }

VULFORMER_DEFINE_CONFIG_PATH_GETTER(vulformer_config_get_dump_embed_path,
                                    dump_embed_path)
VULFORMER_DEFINE_CONFIG_PATH_GETTER(vulformer_config_get_dump_attn_path,
                                    dump_attn_path)
VULFORMER_DEFINE_CONFIG_PATH_GETTER(vulformer_config_get_dump_mlp_path,
                                    dump_mlp_path)
VULFORMER_DEFINE_CONFIG_PATH_GETTER(vulformer_config_get_dump_logits_path,
                                    dump_logits_path)

#undef VULFORMER_DEFINE_CONFIG_PATH_GETTER

vulformer_sampling_params_t vulformer_sampling_params_create(void) {
  return new vulformer_sampling_params;
}

void vulformer_sampling_params_destroy(vulformer_sampling_params_t params) {
  require_handle(params, VULFORMER_MAGIC_PARAMS, "sampling parameters");
  params->magic = 0;
  delete params;
}

void vulformer_sampling_params_set_temp(vulformer_sampling_params_t params,
                                        float temp) {
  require_handle(params, VULFORMER_MAGIC_PARAMS, "sampling parameters");
  params->temperature = temp;
}

void vulformer_sampling_params_set_top_p(vulformer_sampling_params_t params,
                                         float top_p) {
  require_handle(params, VULFORMER_MAGIC_PARAMS, "sampling parameters");
  params->top_p = top_p;
}

void vulformer_sampling_params_set_max_tokens(vulformer_sampling_params_t params,
                                              int max_tokens) {
  require_handle(params, VULFORMER_MAGIC_PARAMS, "sampling parameters");
  params->max_tokens = max_tokens;
}

void vulformer_sampling_params_set_output_flags(
    vulformer_sampling_params_t params, vulformer_output_flags_t flags) {
  require_handle(params, VULFORMER_MAGIC_PARAMS, "sampling parameters");
  params->output_flags = flags;
}

void vulformer_sampling_params_set_add_bos(vulformer_sampling_params_t params,
                                           int add_bos) {
  require_handle(params, VULFORMER_MAGIC_PARAMS, "sampling parameters");
  params->add_bos = add_bos != 0;
}

vulformer_output_flags_t vulformer_sampling_params_get_output_flags(
    vulformer_sampling_params_t params) {
  require_handle(params, VULFORMER_MAGIC_PARAMS, "sampling parameters");
  return params->output_flags;
}

vulformer_media_input_t vulformer_media_input_create(const uint8_t *data,
                                                     size_t size,
                                                     const char *mime_type) {
  auto media = new vulformer_media_input;
  if (size != 0) {
    if (!data) {
      delete media;
      throw std::runtime_error("Media data is null for a nonzero size");
    }
    media->data.assign(data, data + size);
  }
  media->mime_type = mime_type ? mime_type : "";
  return media;
}

void vulformer_media_input_set_image_dimensions(vulformer_media_input_t media,
                                                 int width, int height) {
  require_handle(media, VULFORMER_MAGIC_MEDIA, "media input");
  media->width = width;
  media->height = height;
}

void vulformer_media_input_destroy(vulformer_media_input_t media) {
  require_handle(media, VULFORMER_MAGIC_MEDIA, "media input");
  media->magic = 0;
  delete media;
}

vulformer_content_block_t vulformer_content_block_create_text(const char *text) {
  auto block = new vulformer_content_block;
  block->text = text ? text : "";
  return block;
}

vulformer_content_block_t
vulformer_content_block_create_media(vulformer_media_input_t media) {
  auto block = new vulformer_content_block;
  block->type = VULFORMER_CONTENT_IMAGE;
  block->media = media;
  return block;
}

void vulformer_content_block_destroy(vulformer_content_block_t block) {
  require_handle(block, VULFORMER_MAGIC_BLOCK, "content block");
  block->magic = 0;
  delete block;
}

vulformer_multimodal_inputs_t
vulformer_multimodal_inputs_create(vulformer_sampling_params_t params) {
  auto inputs = new vulformer_multimodal_inputs;
  inputs->params = params;
  return inputs;
}

void vulformer_multimodal_inputs_add_block(vulformer_multimodal_inputs_t inputs,
                                           vulformer_content_block_t block) {
  require_handle(inputs, VULFORMER_MAGIC_INPUTS, "multimodal inputs");
  require_handle(block, VULFORMER_MAGIC_BLOCK, "content block");
  inputs->blocks.push_back(block);
}

void vulformer_multimodal_inputs_destroy(vulformer_multimodal_inputs_t inputs) {
  require_handle(inputs, VULFORMER_MAGIC_INPUTS, "multimodal inputs");
  inputs->magic = 0;
  delete inputs;
}

vulformer_engine_t vulformer_initialize(vulformer_config_t config) {
  auto engine = std::make_unique<vulformer_engine>();
  if (config && config->magic == VULFORMER_MAGIC_CONFIG)
    engine->config_handle = std::make_unique<vulformer_config>(*config);
  engine->init_error = kRetiredRuntimeDiagnostic;
  engine->logs.push_back(engine->init_error);
  return engine.release();
}

int vulformer_engine_is_initialized(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return 0;
}

const char *vulformer_engine_get_init_error(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return engine->init_error.c_str();
}

void vulformer_shutdown(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  engine->magic = 0;
  delete engine;
}

vulformer_config_t vulformer_engine_get_config(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  auto config = new vulformer_config;
  if (engine->config_handle)
    *config = *engine->config_handle;
  return config;
}

int vulformer_engine_get_model_dim(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return 0;
}

int vulformer_engine_get_vocab_size(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return 0;
}

int vulformer_engine_get_actual_vocab_size(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return 0;
}

const char *vulformer_engine_get_chat_template(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return nullptr;
}

const char *vulformer_engine_pop_log(vulformer_engine_t engine) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  std::lock_guard lock(engine->logs_mutex);
  if (engine->logs.empty())
    return nullptr;
  engine->last_popped_log = std::move(engine->logs.front());
  engine->logs.pop_front();
  return engine->last_popped_log.c_str();
}

vulformer_request_id_t vulformer_add_request(vulformer_engine_t engine,
                                             vulformer_multimodal_inputs_t) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return 0;
}

vulformer_request_id_t vulformer_add_text_request(vulformer_engine_t engine,
                                                  const char *,
                                                  vulformer_sampling_params_t) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return 0;
}

int vulformer_generate_text_sync(vulformer_engine_t engine, const char *,
                                 vulformer_sampling_params_t, char *out_buf,
                                 size_t buf_size) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  if (!out_buf || buf_size == 0)
    return -1;
  out_buf[0] = '\0';
  return -1;
}

void vulformer_abort_request(vulformer_engine_t engine,
                             vulformer_request_id_t) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
}

void vulformer_free_request(vulformer_engine_t engine,
                            vulformer_request_id_t) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
}

int vulformer_poll_output(vulformer_engine_t engine, vulformer_request_id_t,
                          vulformer_output_block_t *, size_t *count,
                          vulformer_output_flags_t) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  if (count)
    *count = 0;
  return 0;
}

const char *
vulformer_output_block_get_text_delta(vulformer_output_block_t block) {
  require_handle(block, VULFORMER_MAGIC_OUTPUT, "output block");
  return block->text_delta.c_str();
}

int vulformer_output_block_is_finished(vulformer_output_block_t block) {
  require_handle(block, VULFORMER_MAGIC_OUTPUT, "output block");
  return block->is_finished;
}

void vulformer_output_block_destroy(vulformer_output_block_t block) {
  require_handle(block, VULFORMER_MAGIC_OUTPUT, "output block");
  block->magic = 0;
  delete block;
}

float vulformer_output_block_get_perplexity(vulformer_output_block_t block) {
  require_handle(block, VULFORMER_MAGIC_OUTPUT, "output block");
  return block->perplexity;
}

const float *vulformer_output_block_get_logits(vulformer_output_block_t block,
                                               size_t *size) {
  require_handle(block, VULFORMER_MAGIC_OUTPUT, "output block");
  return vector_data(block->logits, size);
}

#define VULFORMER_DEFINE_DUMP_GETTER(name, member)                              \
  const float *name(vulformer_output_block_t block, size_t *size) {             \
    require_handle(block, VULFORMER_MAGIC_OUTPUT, "output block");             \
    return vector_data(block->member, size);                                    \
  }

VULFORMER_DEFINE_DUMP_GETTER(vulformer_output_block_get_dump_embed, dump_embed)
VULFORMER_DEFINE_DUMP_GETTER(vulformer_output_block_get_dump_attn, dump_attn)
VULFORMER_DEFINE_DUMP_GETTER(vulformer_output_block_get_dump_mlp, dump_mlp)
VULFORMER_DEFINE_DUMP_GETTER(vulformer_output_block_get_dump_logits, dump_logits)

#undef VULFORMER_DEFINE_DUMP_GETTER

vulformer_request_status_t
vulformer_get_request_status(vulformer_engine_t engine, vulformer_request_id_t) {
  require_handle(engine, VULFORMER_MAGIC_ENGINE, "engine");
  return nullptr;
}

vulformer_status_t
vulformer_request_status_get_code(vulformer_request_status_t status) {
  require_handle(status, VULFORMER_MAGIC_STATUS, "request status");
  return status->status;
}

vulformer_usage_metrics_t
vulformer_request_status_get_usage(vulformer_request_status_t status) {
  require_handle(status, VULFORMER_MAGIC_STATUS, "request status");
  return status->usage;
}

const char *vulformer_request_status_get_error_message(
    vulformer_request_status_t status) {
  require_handle(status, VULFORMER_MAGIC_STATUS, "request status");
  return status->error_message.c_str();
}

void vulformer_request_status_destroy(vulformer_request_status_t status) {
  require_handle(status, VULFORMER_MAGIC_STATUS, "request status");
  status->magic = 0;
  delete status;
}

int vulformer_usage_metrics_get_prompt_tokens(vulformer_usage_metrics_t metrics) {
  require_handle(metrics, VULFORMER_MAGIC_METRICS, "usage metrics");
  return metrics->prompt_tokens;
}

int vulformer_usage_metrics_get_completion_tokens(
    vulformer_usage_metrics_t metrics) {
  require_handle(metrics, VULFORMER_MAGIC_METRICS, "usage metrics");
  return metrics->completion_tokens;
}

float vulformer_usage_metrics_get_prefill_time_ms(
    vulformer_usage_metrics_t metrics) {
  require_handle(metrics, VULFORMER_MAGIC_METRICS, "usage metrics");
  return metrics->prefill_time_ms;
}

float vulformer_usage_metrics_get_decode_time_ms(
    vulformer_usage_metrics_t metrics) {
  require_handle(metrics, VULFORMER_MAGIC_METRICS, "usage metrics");
  return metrics->decode_time_ms;
}

void vulformer_usage_metrics_destroy(vulformer_usage_metrics_t metrics) {
  require_handle(metrics, VULFORMER_MAGIC_METRICS, "usage metrics");
  metrics->magic = 0;
  delete metrics;
}

} // extern "C"
