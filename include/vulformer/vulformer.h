#ifndef VULFORMER_PUBLIC_H
#define VULFORMER_PUBLIC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define VULFORMER_ABI_MAJOR 0u
#define VULFORMER_ABI_MINOR 1u
#define VULFORMER_API_VERSION ((VULFORMER_ABI_MAJOR << 16) | VULFORMER_ABI_MINOR)

#if defined(_WIN32)
# if defined(VULFORMER_BUILD_SHARED)
#  define VULFORMER_API __declspec(dllexport)
# elif defined(VULFORMER_USE_SHARED)
#  define VULFORMER_API __declspec(dllimport)
# else
#  define VULFORMER_API
# endif
# define VULFORMER_CALL __cdecl
#else
# define VULFORMER_API __attribute__((visibility("default")))
# define VULFORMER_CALL
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vulformer_string_view { const char * data; size_t size; } vulformer_string_view;
typedef int32_t vulformer_status_code_t;
typedef struct vulformer_status {
    vulformer_status_code_t code;
    char reason[256];
} vulformer_status_t;

enum {
    VULFORMER_STATUS_OK = 0,
    VULFORMER_STATUS_INVALID_ARGUMENT = 1,
    VULFORMER_STATUS_INVALID_HANDLE = 2,
    VULFORMER_STATUS_INVALID_STATE = 3,
    VULFORMER_STATUS_NOT_FOUND = 4,
    VULFORMER_STATUS_UNSUPPORTED = 5,
    VULFORMER_STATUS_CAPACITY_EXCEEDED = 6,
    VULFORMER_STATUS_WOULD_BLOCK = 7,
    VULFORMER_STATUS_TIMEOUT = 8,
    VULFORMER_STATUS_CANCELLED = 9,
    VULFORMER_STATUS_BUFFER_TOO_SMALL = 10,
    VULFORMER_STATUS_END_OF_STREAM = 11,
    VULFORMER_STATUS_IO_ERROR = 12,
    VULFORMER_STATUS_FORMAT_UNRECOGNIZED = 13,
    VULFORMER_STATUS_FORMAT_VERSION_UNSUPPORTED = 14,
    VULFORMER_STATUS_ARCHITECTURE_UNSUPPORTED = 15,
    VULFORMER_STATUS_WEIGHT_TYPE_UNSUPPORTED = 16,
    VULFORMER_STATUS_TOKENIZER_UNSUPPORTED = 17,
    VULFORMER_STATUS_BACKEND_UNAVAILABLE = 18,
    VULFORMER_STATUS_MODEL_INCOMPLETE = 19,
    VULFORMER_STATUS_MODEL_INVALID = 20,
    VULFORMER_STATUS_BACKEND_ERROR = 21,
    VULFORMER_STATUS_INTERNAL_ERROR = 22,
    VULFORMER_STATUS_OUT_OF_MEMORY = 23,
    VULFORMER_STATUS_NOT_READY = 24,
    VULFORMER_STATUS_EXECUTION_SLOTS_EXHAUSTED = 25
};

typedef int32_t vulformer_capability_t;
enum {
  VULFORMER_CAPABILITY_CPU = 1 << 0,
  VULFORMER_CAPABILITY_VULKAN = 1 << 1,
  VULFORMER_CAPABILITY_MMAP = 1 << 2,
  VULFORMER_CAPABILITY_MLOCK = 1 << 3,
  VULFORMER_CAPABILITY_GPU_OFFLOAD = 1 << 4,
  VULFORMER_CAPABILITY_RPC = 1 << 5,
  VULFORMER_CAPABILITY_GGUF = 1 << 6,
  VULFORMER_CAPABILITY_HF_DIRECTORY = 1 << 7,
  VULFORMER_CAPABILITY_VULFORMER_PACKAGE = 1 << 8,
  VULFORMER_CAPABILITY_TOKENIZATION = 1 << 9,
  VULFORMER_CAPABILITY_TEXT_GENERATION = 1 << 10,
  VULFORMER_CAPABILITY_CHAT_TEMPLATE = 1 << 11,
  VULFORMER_CAPABILITY_STREAMING = 1 << 12,
  VULFORMER_CAPABILITY_CANCELLATION = 1 << 13,
  VULFORMER_CAPABILITY_SERVICE_SNAPSHOT = 1 << 14,
  VULFORMER_CAPABILITY_LOGITS = 1 << 15
};
typedef int32_t vulformer_device_kind;
enum { VULFORMER_DEVICE_CPU = 1, VULFORMER_DEVICE_VULKAN = 2 };
typedef struct vulformer_device_info {
    size_t struct_size;
    uint32_t api_version;
    vulformer_string_view device_id;
    vulformer_string_view name;
    vulformer_device_kind kind;
    uint64_t memory_capacity_bytes;
    uint64_t capability_bits;
} vulformer_device_info;

VULFORMER_API uint32_t VULFORMER_CALL vulformer_api_version(void);
VULFORMER_API const char * VULFORMER_CALL vulformer_version_string(void);
VULFORMER_API const char * VULFORMER_CALL vulformer_build_info_string(void);
VULFORMER_API const char * VULFORMER_CALL vulformer_llama_compat_profile(void);
VULFORMER_API const char * VULFORMER_CALL vulformer_llama_compat_revision(void);
VULFORMER_API uint32_t VULFORMER_CALL vulformer_has_capability(vulformer_capability_t);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_device_count(size_t *);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_device_get_info(size_t, vulformer_device_info *);
VULFORMER_API uint32_t VULFORMER_CALL vulformer_status_is_ok(vulformer_status_t);
VULFORMER_API uint32_t VULFORMER_CALL vulformer_status_is_retryable(vulformer_status_t);

#ifdef __cplusplus
}
#endif

#include <vulformer/vulformer_model.h>
#include <vulformer/vulformer_context.h>
#include <vulformer/vulformer_sampler.h>
#include <vulformer/vulformer_service.h>
#include <vulformer/vulformer_observability.h>

#endif
