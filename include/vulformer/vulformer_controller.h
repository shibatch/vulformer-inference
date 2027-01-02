#ifndef VULFORMER_CONTROLLER_H
#define VULFORMER_CONTROLLER_H

/* Link Vulformer::controller for the local Controller. vulformer.h remains
   the independent Worker API and never requires a Controller. */
#include <vulformer/vulformer.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vulformer_controller vulformer_controller;
typedef struct vulformer_controller_request vulformer_controller_request;

typedef int32_t vulformer_controller_state;
enum {
  VULFORMER_CONTROLLER_UNLOADED = 0,
  VULFORMER_CONTROLLER_LOADING = 1,
  VULFORMER_CONTROLLER_SERVING = 2,
  VULFORMER_CONTROLLER_UNLOADING = 3,
  VULFORMER_CONTROLLER_LOAD_FAILED = 4,
  VULFORMER_CONTROLLER_CLOSED = 5
};
typedef int32_t vulformer_controller_phase;
enum {
  VULFORMER_CONTROLLER_IDLE = 0,
  VULFORMER_CONTROLLER_VERIFYING = 1,
  VULFORMER_CONTROLLER_DRAINING = 2,
  VULFORMER_CONTROLLER_RELEASING = 3,
  VULFORMER_CONTROLLER_INITIALIZING = 4
};

/* Copy the complete identity when submitting. The session survives reload.
   A zero instance means no model. No pointers refer to Worker state. */
typedef struct vulformer_controller_identity {
  uint64_t worker_id;
  char session[64];
  uint64_t instance;
} vulformer_controller_identity;

/* Initialize struct_size to sizeof(vulformer_controller_info) and
   api_version to VULFORMER_API_VERSION before get_info. */
typedef struct vulformer_controller_info {
  size_t struct_size;
  uint32_t api_version;
  vulformer_controller_state state;
  vulformer_controller_phase phase;
  vulformer_controller_identity current;
  uint64_t operation_id, completed_operation_id;
  vulformer_status_t
      outcome;         /* Last completed operation, not the pending one. */
  uint64_t readers;    /* Includes route lifetime, not an admission count. */
  char package_id[65]; /* SHA-256 manifest or empty when unloaded. */
} vulformer_controller_info;

VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_controller_create(vulformer_controller **out);
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_controller_get_info(
    const vulformer_controller *, vulformer_controller_info *);

/* Asynchronous. Keep options, params and their referenced inputs immutable
   until completed_operation_id >= the returned ID or close returns. The path
   is copied. Only one transition may be outstanding. A replacement verifies
   its package before draining the old service. NULL settings use Worker
   defaults. */
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_controller_load(
    vulformer_controller *, vulformer_string_view path,
    const vulformer_model_load_options *options,
    const vulformer_service_params *params, uint64_t *operation_id);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_controller_unload(vulformer_controller *, uint64_t *operation_id);
/* Returns the terminal status of the named operation, TIMEOUT, or NOT_FOUND
   if its outcome has been superseded. UINT64_MAX waits without a deadline. */
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_controller_wait(
    vulformer_controller *, uint64_t operation_id, uint64_t timeout_ms);

/* The Worker owns admission and the bounded output ring. One consumer must
   read the terminal event (if streaming) and take the result or free the
   request. An outstanding consumer delays graceful unload. Cancellation and
   Controller close are safe during a blocking read. Concurrent consumers of
   the same request are unsupported. Event views expire at the next event
   read, result views at request_free. */
VULFORMER_API vulformer_status_t VULFORMER_CALL vulformer_controller_submit(
    vulformer_controller *, const vulformer_controller_identity *,
    const vulformer_generation_request *, vulformer_controller_request **out);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_controller_cancel(vulformer_controller_request *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_controller_next_event(vulformer_controller_request *,
                                uint64_t timeout_ms, vulformer_event_info *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_controller_result(vulformer_controller_request *, uint64_t timeout_ms,
                            vulformer_result_info *);
/* Frees are exclusive with calls using the same handle. Freeing an unfinished
   request abandons it. Close interrupts outstanding consumers and waits
   for settlement. Controller free joins the local Worker thread. Detached
   requests can still be freed after Controller free. */
VULFORMER_API void VULFORMER_CALL
vulformer_controller_request_free(vulformer_controller_request *);
VULFORMER_API vulformer_status_t VULFORMER_CALL
vulformer_controller_close(vulformer_controller *);
VULFORMER_API void VULFORMER_CALL
vulformer_controller_free(vulformer_controller *);

#ifdef __cplusplus
}
#endif
#endif
