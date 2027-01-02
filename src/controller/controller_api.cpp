#include "core/native_status.hpp"
#include "local_worker.hpp"
#include "native_engine_owner.hpp"

#include <optional>
#include <stop_token>
#include <utility>

using vulformer::make_native_status;
using namespace vulformer::controller;

namespace {

// Direct callers use Worker settings without depending on HTTP configuration.
// The same rollback owner handles a partial load and a fully drained engine.
struct DirectInstance final : Instance {
  vulformer_model *model{};
  vulformer_service *worker{};
  std::stop_source shutdown;
  std::shared_ptr<Prepared> held;

  vulformer_service *service() const noexcept override { return worker; }
  void interrupt() noexcept override { shutdown.request_stop(); }
  Status close() noexcept override {
    return vulformer::retire_native_engine(model, worker);
  }
  ~DirectInstance() override { close(); }
};

// A C entry point cannot expose exception storage or allocate its error text.
template <class Function> Status guard(Function operation) noexcept {
  try {
    return operation();
  } catch (const LoadError &error) {
    return error.status;
  } catch (const std::bad_alloc &) {
    return make_native_status(VULFORMER_STATUS_OUT_OF_MEMORY,
                              "Controller ran out of memory");
  } catch (const std::exception &error) {
    return make_native_status(VULFORMER_STATUS_INTERNAL_ERROR, error.what());
  } catch (...) {
    vulformer::process_fatal_invariant("unclassified Controller failure");
  }
}

Status invalid() {
  return make_native_status(VULFORMER_STATUS_INVALID_ARGUMENT,
                            "invalid Controller argument");
}

template <class T> bool valid_view(const T *value) {
  return value && value->struct_size >= sizeof(T) &&
         value->api_version == VULFORMER_API_VERSION;
}

// Default-initialize omitted settings in Worker-owned code. Borrowing explicit
// settings through completion also preserves caller-owned constraint callbacks.
std::unique_ptr<DirectInstance>
create_engine(const std::string &path,
              const vulformer_model_load_options *options,
              const vulformer_service_params *params) {
  auto engine = std::make_unique<DirectInstance>();
  vulformer_model_load_options default_load{};
  vulformer_service_params default_service{};
  vulformer_model_load_options_init(&default_load);
  vulformer_service_params_init(&default_service);
  auto status =
      vulformer_model_load({path.data(), path.size()},
                           options ? options : &default_load, &engine->model);
  if (status.code)
    throw LoadError{status};
  status = vulformer_service_create(
      engine->model, params ? params : &default_service, &engine->worker);
  if (status.code)
    throw LoadError{status};
  return engine;
}

} // namespace

// Capture absolute component paths once. A working directory change during
// verification must not redirect a companion when the engine opens it.
Assignment vulformer::controller::local_assignment(
    Selection selection, std::stop_token shutdown,
    const vulformer_model_load_options *options,
    const vulformer_service_params *params) {
  auto held = std::make_shared<Prepared>();
  auto path = [](const PackageRef &item) {
    return item ? item->path.string() : std::string{};
  };
  const auto model = path(selection.model);
  const auto assistant = path(selection.assistant);
  const auto projector = path(selection.projector);
  return {
      model,
      [held, selection = std::move(selection), shutdown] {
        *held = prepare(selection, shutdown);
      },
      [held, model, assistant, projector, options, params](const Identity &) {
        held->check();
        vulformer_model_load_options resolved{};
        if (options) {
          resolved = *options;
          resolved.mtp_assistant_path = {assistant.data(), assistant.size()};
          resolved.image_projector_path = {projector.data(), projector.size()};
        }
        auto engine =
            create_engine(model, options ? &resolved : nullptr, params);
        held->check();
        engine->package_id = held->id;
        engine->held = held;
        return engine;
      }};
}

struct vulformer_controller {
  Session session;
};

// Output views have independent native storage. Detach the live route once
// the native result is consumed. A stop callback can cancel while the sole
// reader sleeps in the Worker, even with a full stream ring.
struct vulformer_controller_request {
  struct Interrupt {
    vulformer_controller_request *owner;
    void operator()() const noexcept { owner->abandon(); }
  };
  std::optional<Session::Route> route;
  vulformer_request *request{};
  vulformer_result *result{};
  vulformer_event *event{};
  bool needs_terminal = false;
  // One reader may block in a native event or terminal wait. Access
  // nests native request locks and O(log H) lookups for H live handles.
  // Release can visit E buffered events and T pending tokens or bytes
  // under cancellation, O(E + T) plus unmeasured stop and resume work.
  // No cancellation holder waits for the reader or the route monitor.
  std::mutex reader, cancellation;
  std::optional<std::stop_callback<Interrupt>> shutdown;

  // The cancellation mutex only orders the native cancel and handle release.
  // Never acquire reader until after waking a potentially blocked event read.
  Status cancel() noexcept {
    std::lock_guard lock(cancellation);
    return request ? vulformer_request_cancel(request) : Status{};
  }

  void detach() noexcept {
    {
      std::lock_guard lock(cancellation);
      vulformer_request_free(std::exchange(request, nullptr));
    }
    route.reset();
  }

  void abandon() noexcept {
    cancel();
    std::lock_guard lock(reader);
    detach();
  }

  ~vulformer_controller_request() {
    shutdown.reset();
    abandon();
    vulformer_event_free(event);
    vulformer_result_free(result);
  }
};

extern "C" {

Status VULFORMER_CALL vulformer_controller_create(vulformer_controller **out) {
  if (!out)
    return invalid();
  *out = nullptr;
  return guard([&] {
    *out = new vulformer_controller;
    return Status{};
  });
}

Status VULFORMER_CALL vulformer_controller_get_info(
    const vulformer_controller *controller, Info *out) {
  if (!controller || !valid_view(out))
    return invalid();
  *out = controller->session.snapshot().info;
  return {};
}

Status VULFORMER_CALL vulformer_controller_load(
    vulformer_controller *controller, vulformer_string_view path,
    const vulformer_model_load_options *options,
    const vulformer_service_params *params, uint64_t *operation) {
  if (!controller || !operation || !path.data || !path.size ||
      std::string_view(path.data, path.size).find('\0') !=
          std::string_view::npos)
    return invalid();
  *operation = 0;
  return guard([&] {
    if ((options && !valid_view(options)) || (params && !valid_view(params)))
      return invalid();
    Selection selection{};
    selection.model = local_path(std::string(path.data, path.size));
    if (options) {
      auto companion = [](vulformer_string_view value) -> PackageRef {
        if (!value.size)
          return {};
        if (!value.data ||
            std::string_view(value.data, value.size).find('\0') != std::string_view::npos)
          throw LoadError{invalid()};
        return local_path(std::string(value.data, value.size));
      };
      selection.assistant = companion(options->mtp_assistant_path);
      selection.projector = companion(options->image_projector_path);
    }
    return controller->session.load(
        local_assignment(std::move(selection), controller->session.stop_token(),
                         options, params),
        *operation);
  });
}

Status VULFORMER_CALL vulformer_controller_unload(
    vulformer_controller *controller, uint64_t *operation) {
  if (!controller || !operation)
    return invalid();
  return controller->session.unload(*operation);
}

Status VULFORMER_CALL vulformer_controller_wait(
    vulformer_controller *controller, uint64_t operation, uint64_t timeout_ms) {
  if (!controller)
    return invalid();
  return controller->session.wait(operation, timeout_ms);
}

// Prepare the consumer before attempting admission. A stop racing publication
// runs the callback immediately if the Worker has already begun shutdown.
Status VULFORMER_CALL vulformer_controller_submit(
    vulformer_controller *controller, const Identity *identity,
    const vulformer_generation_request *input,
    vulformer_controller_request **out) {
  if (!out)
    return invalid();
  *out = nullptr;
  if (!controller || !identity || !input)
    return invalid();
  return guard([&] {
    auto call = std::make_unique<vulformer_controller_request>();
    call->route.emplace(controller->session.route(*identity));
    auto &engine = static_cast<DirectInstance &>(call->route->instance());
    auto token = engine.shutdown.get_token();
    const auto result =
        vulformer_service_submit(engine.service(), input, &call->request);
    if (result.code)
      return result;
    call->needs_terminal =
        input->output_mode == VULFORMER_GENERATION_STREAM_AND_RESULT;
    call->shutdown.emplace(token,
                           vulformer_controller_request::Interrupt{call.get()});
    *out = call.release();
    return Status{};
  });
}

Status VULFORMER_CALL
vulformer_controller_cancel(vulformer_controller_request *call) {
  return call ? call->cancel() : invalid();
}

// One Worker event at a time. Native storage remains valid after route
// retirement until the client advances or frees its independent request.
Status VULFORMER_CALL vulformer_controller_next_event(
    vulformer_controller_request *call, uint64_t timeout_ms,
    vulformer_event_info *out) {
  if (!call || !valid_view(out))
    return invalid();
  std::lock_guard lock(call->reader);
  vulformer_event_free(std::exchange(call->event, nullptr));
  if (!call->request)
    return make_native_status(VULFORMER_STATUS_END_OF_STREAM, "stream retired");
  auto status =
      vulformer_request_next_event(call->request, timeout_ms, &call->event);
  if (status.code)
    return status;
  status = vulformer_event_get_info(call->event, out);
  if (!status.code && out->kind == VULFORMER_EVENT_TERMINAL)
    call->needs_terminal = false;
  return status;
}

// Do not block waiting for a result behind a stream the caller has not read.
Status VULFORMER_CALL
vulformer_controller_result(vulformer_controller_request *call,
                            uint64_t timeout_ms, vulformer_result_info *out) {
  if (!call || !valid_view(out))
    return invalid();
  std::lock_guard lock(call->reader);
  if (call->result)
    return vulformer_result_get_info(call->result, out);
  if (!call->request)
    return make_native_status(VULFORMER_STATUS_CANCELLED, "request retired");
  if (call->needs_terminal)
    return make_native_status(VULFORMER_STATUS_WOULD_BLOCK,
                              "read the terminal event first");
  auto status = vulformer_request_wait(call->request, timeout_ms);
  if (status.code)
    return status;
  status = vulformer_request_take_result(call->request, &call->result);
  if (status.code)
    return status;
  call->detach();
  return vulformer_result_get_info(call->result, out);
}

void VULFORMER_CALL
vulformer_controller_request_free(vulformer_controller_request *call) {
  delete call;
}

Status VULFORMER_CALL
vulformer_controller_close(vulformer_controller *controller) {
  return controller ? controller->session.close() : invalid();
}

void VULFORMER_CALL
vulformer_controller_free(vulformer_controller *controller) {
  delete controller;
}

} // extern "C"
