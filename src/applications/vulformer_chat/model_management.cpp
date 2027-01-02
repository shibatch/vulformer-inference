#include "model_management.hpp"
#include "../vulkan_device_help.hpp"
#include "core/json/json_document.hpp"
#include "core/process_fatal.hpp"
#include "native_model_service_internal.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

namespace vulformer::web_chat {
namespace {
using Json = nlohmann::json;
using namespace controller;

const char *state_name(vulformer_controller_state state) {
  switch (state) {
  case VULFORMER_CONTROLLER_UNLOADED:
    return "unloaded";
  case VULFORMER_CONTROLLER_LOADING:
    return "loading";
  case VULFORMER_CONTROLLER_SERVING:
    return "serving";
  case VULFORMER_CONTROLLER_UNLOADING:
    return "unloading";
  case VULFORMER_CONTROLLER_LOAD_FAILED:
    return "load_failed";
  case VULFORMER_CONTROLLER_CLOSED:
    return "closed";
  default:
    process_fatal_invariant("unknown Controller state");
  }
}

const char *phase_name(vulformer_controller_phase phase) {
  switch (phase) {
  case VULFORMER_CONTROLLER_IDLE:
    return "idle";
  case VULFORMER_CONTROLLER_VERIFYING:
    return "verifying";
  case VULFORMER_CONTROLLER_DRAINING:
    return "draining";
  case VULFORMER_CONTROLLER_RELEASING:
    return "releasing";
  case VULFORMER_CONTROLLER_INITIALIZING:
    return "initializing";
  default:
    process_fatal_invariant("unknown Controller phase");
  }
}

const char *role_name(Role role) {
  switch (role) {
  case Role::Model:
    return "model";
  case Role::Image:
    return "image";
  case Role::Assistant:
    return "assistant";
  case Role::Projector:
    return "projector";
  }
  process_fatal_invariant("unknown inventory role");
}

Json lifecycle(const ModelManagement &host) {
  const auto observation = host.session.inspect();
  const auto &snapshot = observation.state;
  const auto &info = snapshot.info;
  Json result{
      {"state", state_name(info.state)},
      {"phase", phase_name(info.phase)},
      {"worker_id", std::to_string(info.current.worker_id)},
      {"session_id", info.current.session},
      {"instance_id", std::to_string(info.current.instance)},
      {"package_id", info.package_id},
      {"readers", info.readers},
      {"current",
       snapshot.selection ? Json(*snapshot.selection) : Json(nullptr)},
      {"target", snapshot.target ? Json(*snapshot.target) : Json(nullptr)},
      {"operation_id", std::to_string(info.operation_id)},
      {"completed_operation_id", std::to_string(info.completed_operation_id)},
      {"outcome",
       {{"code", info.outcome.code}, {"reason", info.outcome.reason}}}};
  if (observation.serving)
    result["model"] = host.describe(observation.serving->instance());
  return result;
}

// Discover devices on first inspection or explicit verified-catalog access.
// A device discovery failure must not prevent selecting a CPU model.
const Json &devices() {
  static const auto options = [] {
    Json result{{"choices", Json::array({{{"id", "cpu"}, {"name", "CPU"}}})}};
    try {
      const auto available = application::vulkan_device_choices();
      if (!available)
        result["error"] = "Vulkan device enumeration unavailable";
      else
        for (const auto &choice : *available)
          result["choices"].push_back(
              {{"id", choice.selector}, {"name", choice.name}});
    } catch (const std::runtime_error &error) {
      result["error"] = error.what();
    }
    return result;
  }();
  return options;
}

Json metadata(const Package &model) {
  return {{"role", role_name(model.role)}, {"format", model.format},
          {"size_bytes", model.size},      {"architecture", model.architecture},
          {"layers", model.layers},        {"quantization", model.quantization},
          {"workers", Json::array({"1"})}};
}

// Keep the original content-ID catalog for clients that request it.
Json models(const ModelManagement &host) {
  auto view = host.inventory.verified_catalog();
  auto packages = Json::array();
  for (const auto &[id, model] : view.packages) {
    auto row = metadata(*model);
    row["id"] = id;
    row["name"] = model->path.filename().string();
    packages.push_back(std::move(row));
  }
  return {{"revision", std::to_string(view.revision)},
          {"scanning", view.scanning},
          {"session_id", host.session.snapshot().info.current.session},
          {"devices", devices()},
          {"packages", std::move(packages)},
          {"errors", std::move(view.errors)}};
}

// Listing names requires neither package I/O nor Vulkan discovery. Previously
// identified companions can still be selected by saved package ID.
Json files(const ModelManagement &host) {
  auto view = host.inventory.files();
  auto entries = Json::array();
  for (const auto &[id, file] : view.files) {
    Json row{{"file_id", id}, {"name", file.name}};
    if (file.inspected) {
      row["role"] = role_name(file.inspected->role);
      if (!file.inspected->id.empty())
        row["package_id"] = file.inspected->id;
    } else if (file.previous) {
      // Only a hint for restoring a saved companion after a rescan.
      row["last_package_id"] = file.previous->id;
    }
    entries.push_back(std::move(row));
  }
  return {{"revision", std::to_string(view.revision)},
          {"scanning", view.scanning},
          {"session_id", host.session.snapshot().info.current.session},
          {"files", std::move(entries)},
          {"errors", std::move(view.errors)}};
}

void reply(httplib::Response &response, int status, const Json &value) {
  response.status = status;
  response.set_header("Cache-Control", "no-store");
  response.set_content(
      value.dump(-1, ' ', false, Json::error_handler_t::replace),
      "application/json; charset=utf-8");
}

void problem(httplib::Response &response, int status, const char *code,
             const std::string &message) {
  reply(response, status, {{"error", {{"code", code}, {"message", message}}}});
}

bool permitted(const httplib::Request &request, httplib::Response &response) {
  if (management_origin_allowed(request))
    return true;
  problem(response, 403, "FORBIDDEN",
          "Open Models from the same server address and port");
  return false;
}

// Inspect a single server-issued handle. Unsupported models and unreadable
// files leave the current engine and the remaining file list untouched.
void inspect(const ModelManagement &host, const Json &input,
             httplib::Response &response) {
  if (input.size() != 1 || !input.contains("file_id") ||
      !input["file_id"].is_string())
    throw std::invalid_argument("expected one file_id");
  const auto &id = input["file_id"].get_ref<const std::string &>();
  try {
    const auto package = host.inventory.inspect(id);
    auto row = metadata(*package);
    row["file_id"] = id;
    if (!package->id.empty())
      row["package_id"] = package->id;
    reply(response, 200, {{"file", std::move(row)}, {"devices", devices()}});
  } catch (const UnsupportedModelSource &error) {
    problem(response, 422, "UNSUPPORTED_MODEL", error.what());
  } catch (const StaleFileSelection &error) {
    problem(response, 409, "MODEL_LIST_CHANGED", error.what());
  } catch (const std::system_error &error) {
    problem(response, 409, "MODEL_UNAVAILABLE", error.what());
  } catch (const std::bad_alloc &) {
    throw;
  } catch (const std::exception &error) {
    problem(response, 422, "MODEL_INVALID", error.what());
  }
}

// Resolve one complete selection from either inspected file handles or
// verified package IDs. Check roles before submitting a lifecycle operation.
Assignment assignment(const ModelManagement &host, const Json &input) {
  const bool by_file = input.contains("file_id");
  const char *base = by_file ? "file_id" : "package_id";
  const char *assistant = by_file ? "assistant_file_id" : "assistant_id";
  const char *projector = by_file ? "projector_file_id" : "projector_id";
  for (const auto &[name, value] : input.items())
    if (name != base && name != assistant && name != projector &&
        name != "settings")
      throw std::invalid_argument("unsupported load field " + name);
  const auto find = [&](const char *key, bool required) -> PackageRef {
    const auto value = input.find(key);
    if (!required && (value == input.end() || value->is_null()))
      return {};
    if (value == input.end() || !value->is_string())
      throw std::invalid_argument(std::string("expected inventory ID for ") +
                                  key);
    auto package =
        host.inventory.selected(value->get_ref<const std::string &>(), by_file);
    if (!package)
      throw std::invalid_argument(std::string("local Worker has no ") + key +
                                  ", select the file again");
    return package;
  };
  Selection selection{find(base, true), find(assistant, false),
                      find(projector, false)};
  if ((selection.model->role != Role::Model &&
       selection.model->role != Role::Image) ||
      (selection.assistant && selection.assistant->role != Role::Assistant) ||
      (selection.projector && selection.projector->role != Role::Projector))
    throw std::invalid_argument("incorrect package role");
  return host.load(std::move(selection),
                   input.value("settings", Json::object()));
}

} // namespace

bool management_origin_allowed(const httplib::Request &request) {
  if (request.get_header_value_count("Host") != 1 ||
      request.get_header_value_count("Sec-Fetch-Site") > 1 ||
      request.get_header_value("Sec-Fetch-Site") == "cross-site")
    return false;
  const auto host = request.get_header_value("Host");
  httplib::detail::UrlComponents authority;
  if (host.empty() || host.back() == ':' ||
      host.find_first_of("/?#@, \t\\") != std::string::npos ||
      !httplib::detail::parse_url(host, authority) || authority.host.empty())
    return false;
  const auto port = authority.port.empty() ? "80" : authority.port;
  if (port != std::to_string(request.local_port))
    return false;

  // Direct clients and same-origin GETs may omit Origin. Shutdown requires
  // it explicitly in addition to the confirmation header.
  return !request.has_header("Origin") ||
         (request.get_header_value_count("Origin") == 1 &&
          request.get_header_value("Origin") == "http://" + host);
}

void ModelManagement::mount(httplib::Server &server) const {
  server.Get("/vulformer/v1/lifecycle",
             [host = *this](const auto &request, auto &response) {
               if (permitted(request, response))
                 reply(response, 200, lifecycle(host));
             });
  server.Get("/vulformer/v1/models",
             [host = *this](const auto &request, auto &response) {
               if (permitted(request, response))
                 reply(response, 200, models(host));
             });
  server.Get("/vulformer/v1/models/files",
             [host = *this](const auto &request, auto &response) {
               if (permitted(request, response))
                 reply(response, 200, files(host));
             });
  server.Post(
      R"(/vulformer/v1/models/(load|unload|rescan|inspect))",
      [host = *this](const httplib::Request &request,
                     httplib::Response &response) {
        if (!permitted(request, response))
          return;
        if (request.get_header_value_count("Content-Type") != 1 ||
            !httplib::detail::case_ignore::equal_to{}(
                httplib::detail::extract_media_type(
                    request.get_header_value("Content-Type")),
                "application/json")) {
          problem(response, 415, "INVALID_REQUEST",
                  "Expected application/json");
          return;
        }
        try {
          const auto input =
              json::read(request.body, true, json::ReadLimits(16384, 4, 64));
          const auto action = request.matches[1].str();
          if (!input.is_object() ||
              ((action == "unload" || action == "rescan") && !input.empty()))
            throw std::invalid_argument(
                "expected a JSON object, empty for unload or rescan");
          if (action == "inspect")
            return inspect(host, input, response);
          if (action == "rescan") {
            if (!host.inventory.rescan())
              problem(response, 409, "SCAN_BUSY",
                      "Model scan is already running");
            else
              reply(response, 202, {{"scanning", true}});
            return;
          }
          std::uint64_t operation{};
          const auto status =
              action == "unload"
                  ? host.session.unload(operation)
                  : host.session.load(assignment(host, input), operation);
          if (status.code) {
            problem(response, 409,
                    status.code == VULFORMER_STATUS_WOULD_BLOCK
                        ? "TRANSITION_BUSY"
                        : "MODEL_UNAVAILABLE",
                    status.reason);
            return;
          }
          reply(response, 202,
                {{"operation_id", std::to_string(operation)},
                 {"session_id", host.session.snapshot().info.current.session}});
        } catch (const std::invalid_argument &e) {
          problem(response, 400, "INVALID_REQUEST", e.what());
        } catch (const Json::exception &e) {
          problem(response, 400, "INVALID_REQUEST", e.what());
        }
      });
}

} // namespace vulformer::web_chat
