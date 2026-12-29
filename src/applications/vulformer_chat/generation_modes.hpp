#pragma once

#include "../chat_tool_history.hpp"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace vulformer::web_chat {

struct GenerationModeInfo {
  std::string id, label;
  // Changes whenever the request semantics of the configured provider change.
  std::string model_key;
  bool text_input, image_input;
  bool text_output, image_output;
  std::string text_input_hint{};
};

struct GenerationInput {
  std::string text;
  // Image offsets preserve their position relative to text in the input.
  std::vector<application::ChatImage> images;
};

enum class GeneratedImageFormat { Png, Jpeg };

struct GeneratedImage {
  GeneratedImageFormat format;
  std::string bytes;
};

using GeneratedPart = std::variant<std::string, GeneratedImage>;
using GenerationResult = std::vector<GeneratedPart>;
using GenerationCancelled = std::function<bool()>;

class GenerationMode {
public:
  virtual ~GenerationMode() = default;
  virtual const GenerationModeInfo &info() const noexcept = 0;
  // The provider owns admission, execution and settlement. The callback is
  // borrowed only for this call. Cancelled work returns an empty result
  // after settling the operation at its next supported boundary.
  virtual GenerationResult
  generate(GenerationInput input,
           const GenerationCancelled &cancelled) const = 0;
};

// Invokes a mode and validates its output against the advertised modalities.
// An empty return denotes cancellation after the provider has settled.
GenerationResult run_generation_mode(const GenerationMode &mode,
                                     GenerationInput input,
                                     const GenerationCancelled &cancelled);

// The application constructs an immutable list before advertising its modes.
// The host can share it across requests. Each adapter owns its concurrency.
class GenerationModes {
public:
  explicit GenerationModes(
      std::vector<std::shared_ptr<const GenerationMode>> modes = {});

  std::span<const std::shared_ptr<const GenerationMode>> all() const noexcept {
    return modes_;
  }
  const GenerationMode *find(std::string_view id) const noexcept;

private:
  std::vector<std::shared_ptr<const GenerationMode>> modes_;
};

} // namespace vulformer::web_chat
