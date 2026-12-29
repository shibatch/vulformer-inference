#pragma once

#include "vulformer.h"

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define VULFORMER_MAGIC_ENGINE 0x454E474E
#define VULFORMER_MAGIC_MEDIA 0x4D454449
#define VULFORMER_MAGIC_BLOCK 0x424C4F4B
#define VULFORMER_MAGIC_INPUTS 0x494E5054
#define VULFORMER_MAGIC_OUTPUT 0x4F555450
#define VULFORMER_MAGIC_STATUS 0x53544154
#define VULFORMER_MAGIC_CONFIG 0x434F4E46
#define VULFORMER_MAGIC_PARAMS 0x5041524D
#define VULFORMER_MAGIC_METRICS 0x4D455452

struct vulformer_config {
  uint32_t magic = VULFORMER_MAGIC_CONFIG;
  vulformer_model_type_t model_type = VULFORMER_MODEL_GGUF;
  std::string model_path;
  std::string vocab_path;
  int max_batch_size = 1;
  int num_threads = 1;
  vulformer_backend_kind_t execution_backend = VULFORMER_BACKEND_CPU;
  vulformer_resident_ffn_backend_t resident_ffn_backend =
      VULFORMER_RESIDENT_FFN_OFF;
  std::string dump_embed_path;
  std::string dump_attn_path;
  std::string dump_mlp_path;
  std::string dump_logits_path;
  uint64_t trace_flags = 0;
};

struct vulformer_sampling_params {
  uint32_t magic = VULFORMER_MAGIC_PARAMS;
  float temperature = 1.0f;
  float top_p = 1.0f;
  int max_tokens = 100;
  vulformer_output_flags_t output_flags = VULFORMER_OUTPUT_TEXT;
  bool add_bos = true;
};

struct vulformer_media_input {
  uint32_t magic = VULFORMER_MAGIC_MEDIA;
  std::vector<uint8_t> data;
  std::string mime_type;
  int width = 0;
  int height = 0;
};

struct vulformer_content_block {
  uint32_t magic = VULFORMER_MAGIC_BLOCK;
  vulformer_content_type_t type = VULFORMER_CONTENT_TEXT;
  std::string text;
  vulformer_media_input_t media = nullptr;
};

struct vulformer_multimodal_inputs {
  uint32_t magic = VULFORMER_MAGIC_INPUTS;
  std::vector<vulformer_content_block_t> blocks;
  vulformer_sampling_params_t params = nullptr;
};

struct vulformer_output_block {
  uint32_t magic = VULFORMER_MAGIC_OUTPUT;
  vulformer_content_type_t type = VULFORMER_CONTENT_TEXT;
  std::string text_delta;
  int is_finished = 0;
  vulformer_finish_reason_t finish_reason = VULFORMER_FINISH_STOP_TOKEN;
  float perplexity = 0.0f;
  std::vector<float> logits;
  std::vector<float> dump_embed;
  std::vector<float> dump_attn;
  std::vector<float> dump_mlp;
  std::vector<float> dump_logits;
};

struct vulformer_usage_metrics {
  uint32_t magic = VULFORMER_MAGIC_METRICS;
  int prompt_tokens = 0;
  int completion_tokens = 0;
  float prefill_time_ms = 0.0f;
  float decode_time_ms = 0.0f;
};

struct vulformer_request_status {
  uint32_t magic = VULFORMER_MAGIC_STATUS;
  vulformer_status_t status = VULFORMER_STATUS_FAILED;
  vulformer_usage_metrics_t usage = nullptr;
  std::string error_message;
};

struct vulformer_engine {
  uint32_t magic = VULFORMER_MAGIC_ENGINE;
  std::unique_ptr<vulformer_config> config_handle;
  bool is_initialized = false;
  std::string init_error;
  std::deque<std::string> logs;
  std::mutex logs_mutex;
  std::string last_popped_log;
};
