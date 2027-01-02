#pragma once

#include <nlohmann/json.hpp>

#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vulformer::web_chat {

// Command-line tokens are retained as pairs by the CLI parser itself. Never
// accept a command, path, log destination, listener or plugin from the Web.
using LaunchDefaults =
    std::vector<std::pair<std::string, std::optional<std::string>>>;

// Translate the public subset back to the one canonical CLI validation path.
// A null override clears that startup setting. The engine retains the returned
// strings, including the backing storage of borrowed device selectors.
inline std::vector<std::string> model_arguments(const LaunchDefaults &base,
                                                const nlohmann::json &settings,
                                                const std::string &model,
                                                const std::string &assistant,
                                                const std::string &projector) {
  static const std::map<std::string, std::string> fields{
      {"device", "--device"},
      {"max_vram_mib", "--max-vram-mib"},
      {"kv_placement", "--kv-placement"},
      {"kv_storage", "--kv-storage"},
      {"threads", "--threads"},
      {"prefill_min_rows", "--prefill-min-rows"},
      {"prefill_max_rows", "--prefill-max-rows"},
      {"physical_rows", "--physical-rows"},
      {"mtp_draft_tokens", "--mtp-draft-tokens"},
      {"mtp_device", "--mtp-device"},
      {"task", "--task"},
      {"reasoning", "--reasoning"},
      {"gpu_admission", "--gpu-admission"},
      {"max_tokens", "--max-tokens"}};
  if (!settings.is_object())
    throw std::invalid_argument("settings must be an object");
  std::map<std::string, std::optional<std::string>> overrides;
  for (const auto &[name, value] : settings.items()) {
    const auto field = fields.find(name);
    if (field == fields.end())
      throw std::invalid_argument("unsupported model setting " + name);
    if (value.is_null()) {
      overrides[field->second] = std::nullopt;
      continue;
    }
    if (!value.is_string() && !value.is_number_integer())
      throw std::invalid_argument("expected a string or integer for " + name);
    auto text = value.is_string() ? value.get<std::string>() : value.dump();
    if (text.empty() || text.size() > 512 ||
        text.find('\0') != std::string::npos)
      throw std::invalid_argument("invalid model setting " + name);
    overrides[field->second] = std::move(text);
  }
  std::string task = "generation";
  if (overrides.contains("--task"))
    task = overrides.at("--task").value_or("generation");
  else
    for (const auto &[key, value] : base)
      if (key == "--task" && value)
        task = *value;
  const bool image = task == "image-generation";
  const bool cpu =
      overrides.contains("--device") && overrides.at("--device") == "cpu";
  std::vector<std::string> result{"vulformer-server", "--model", model};
  for (const auto &[key, value] : base) {
    if (key == "--model" || key == "--model-dir" || key == "--mmproj" ||
        key == "--mtp-assistant" || overrides.contains(key))
      continue;
    if (overrides.contains("--device") &&
        (key == "--gpu-device" || key == "--execution-backend"))
      continue;
    // Drop inherited settings that belong to another task. Explicit
    // overrides still pass through the CLI incompatibility checks.
    if (task != "generation" &&
        (key == "--coding-playground" || key == "--top-logits-output" ||
         key == "-n" || key == "--max-tokens" || key == "--temperature" ||
         key == "--top-p" || key == "--top-k" || (key == "--seed" && !image) ||
         key == "--mtp-device" || key == "--mtp-draft-tokens" ||
         key == "--gpu-admission" || key == "--reasoning" ||
         key.starts_with("--search-")))
      continue;
    if (image && ((key == "--device" && value && value->find(',') != std::string::npos) ||
                  key == "--gpu-device" || key == "--physical-rows" ||
                  key == "--prefill-min-rows" || key == "--prefill-max-rows" ||
                  key == "--kv-storage"))
      continue;
    if (key == "-n" && overrides.contains("--max-tokens") && overrides.at("--max-tokens"))
      continue;
    // An explicit CPU load cannot inherit a GPU placement or ceiling.
    // Explicitly supplied incompatible settings still go to the CLI validator.
    if ((cpu || image) && (key == "--gpu-memory-mib" || key == "--max-vram-mib" ||
                key == "--layer-placement-vram-mib" ||
                key == "--gpu-layer-range" || key == "--gpu-expert-range" ||
                key == "--cpu-layer-range" || key == "--cpu-expert-range" ||
                key == "--kv-placement" || key == "--gpu-admission" ||
                key == "--kv-gpu-pool-tokens" || key == "--mtp-device"))
      continue;
    if (key == "--mtp-device" && (assistant.empty() || overrides.contains("--device")))
      continue;
    result.push_back(key);
    if (value)
      result.push_back(*value);
  }
  for (const auto &[key, value] : overrides)
    if (value) {
      result.push_back(key);
      result.push_back(*value);
    }
  if (!assistant.empty())
    result.insert(result.end(), {"--mtp-assistant", assistant});
  if (!projector.empty())
    result.insert(result.end(), {"--mmproj", projector});
  return result;
}
} // namespace vulformer::web_chat
