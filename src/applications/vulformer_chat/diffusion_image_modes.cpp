#include "diffusion_image_modes.hpp"

#include "../diffusion_cli_io.hpp"
#include "core/digest/sha256.hpp"
#include "execution/architectures/consistency_image/consistency_generation.hpp"
#include "execution/architectures/digit_diffusion/digit_diffusion_cpu.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/consistency_image/consistency_unet_vulkan.hpp"
#include "vulkan_runtime.hpp"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <initializer_list>
#include <random>
#include <semaphore>
#include <utility>

namespace vulformer::web_chat {
namespace {

namespace cd = consistency_image;
namespace digit = digit_diffusion;
namespace fs = std::filesystem;
using Progress = diffusion::GenerationProgress;

nlohmann::json read_config(const fs::path &path) {
  std::ifstream stream(path);
  if (!stream)
    throw std::invalid_argument("Cannot read image model configuration '" +
                                path.string() + "'");
  return nlohmann::json::parse(stream);
}

std::string model_key(const fs::path &root, std::string_view device,
                      std::uint64_t seed,
                      std::initializer_list<const char *> files) {
  auto identity = nlohmann::json::array({root.string(), device, seed});
  for (const char *name : files) {
    const auto path = root / name;
    identity.push_back({name, fs::file_size(path),
                        fs::last_write_time(path).time_since_epoch().count()});
  }
  return digest::prefixed_sha256(digest::sha256(identity.dump()));
}

std::vector<float> initial_noise(std::size_t elements, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> noise(elements);
  std::ranges::generate(noise, [&] { return normal(rng); });
  return noise;
}

GenerationResult encode_png(int width, int height, png_uint_32 format,
                            std::span<const std::uint8_t> pixels) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  image.width = static_cast<png_uint_32>(width);
  image.height = static_cast<png_uint_32>(height);
  image.format = format;
  const auto free_image = [](png_image *png) { png_image_free(png); };
  const std::unique_ptr<png_image, decltype(free_image)> cleanup(&image,
                                                                 free_image);
  png_alloc_size_t bytes = 0;
  if (!png_image_write_to_memory(&image, nullptr, &bytes, 0, pixels.data(), 0,
                                 nullptr))
    throw std::runtime_error(std::string("Cannot size generated PNG: ") +
                             image.message);
  std::string output(bytes, '\0');
  if (!png_image_write_to_memory(&image, output.data(), &bytes, 0,
                                 pixels.data(), 0, nullptr))
    throw std::runtime_error(std::string("Cannot encode generated PNG: ") +
                             image.message);
  output.resize(bytes);
  GenerationResult result;
  result.emplace_back(
      GeneratedImage{GeneratedImageFormat::Png, std::move(output)});
  return result;
}

template <class Run>
auto finish(Run &run, const GenerationCancelled &cancelled)
    -> decltype(run.take_result()) {
  while (!cancelled()) {
    if (run.advance() != Progress::Continuing) {
      if (!cancelled())
        return run.take_result();
      break;
    }
  }
  return {};
}

class DigitImageMode final : public GenerationMode {
public:
  DigitImageMode(const fs::path &root, std::uint64_t seed)
      : model_(digit::ModelPackage::load(root.string())), seed_(seed),
        info_{
            "digit-diffusion",
            "Digit diffusion",
            model_key(root, "cpu", seed, {"config.json", "model.safetensors"}),
            true,
            false,
            false,
            true,
            "Enter up to " + std::to_string(model_.geometry.max_digits) +
                " digits"} {}

  const GenerationModeInfo &info() const noexcept override { return info_; }

  GenerationResult
  generate(GenerationInput input,
           const GenerationCancelled &cancelled) const override {
    constexpr int default_steps = 50;
    const auto &geometry = model_.geometry;
    const auto noise = initial_noise(
        static_cast<std::size_t>(geometry.height) * geometry.width, seed_);
    digit::CpuGeneration run(model_, input.text, noise,
                             std::min(default_steps, geometry.diffusion_steps));
    if (const auto image = finish(run, cancelled))
      return encode_png(image->width, image->height, PNG_FORMAT_GRAY,
                        image->pixels);
    return {};
  }

private:
  const digit::ModelPackage model_;
  const std::uint64_t seed_;
  const GenerationModeInfo info_;
};

template <class Provider> struct PreparedUnetReference {
  Provider &provider;

  std::span<const float> predict(std::span<const float> input, float time,
                                 int class_id, const cd::Trace &trace) {
    return provider.predict(input, time, class_id, trace);
  }
};

template <class Provider>
class ConsistencyImageMode final : public GenerationMode {
public:
  template <class... Args>
  ConsistencyImageMode(const fs::path &root, std::string_view device,
                       std::uint64_t seed, Args &&...args)
      : config_(cd::SchedulerConfig::load(root)), model_(cd::Unet::load(root)),
        prepared_(model_, std::forward<Args>(args)...), seed_(seed),
        info_{"consistency-image",
              "Consistency image",
              model_key(root, device, seed,
                        {"model_index.json", "unet/config.json",
                         "scheduler/scheduler_config.json",
                         "unet/diffusion_pytorch_model.safetensors"}),
              true,
              false,
              false,
              true,
              "Enter a class ID (0\u2013" +
                  std::to_string(model_->geometry.classes - 1) + ")"} {}

  const GenerationModeInfo &info() const noexcept override { return info_; }

  GenerationResult
  generate(GenerationInput input,
           const GenerationCancelled &cancelled) const override {
    const int class_id =
        diffusion_cli::parse_integer<int>(input.text, "class ID");
    constexpr std::array timesteps{0};
    const auto image = [&] {
      // A single prepared U-Net owns the reusable activation workspace. Its
      // permit spans the inference, while the just-completed image owns pixels
      // independently and can be encoded after the next request acquires it.
      available_.acquire();
      struct Release {
        std::binary_semaphore &permit;
        ~Release() { permit.release(); }
      } release{available_};
      if (cancelled())
        return std::optional<cd::Image>{};
      const auto noise =
          initial_noise(model_->buffers[model_->image].shape.elements(), seed_);
      cd::Generation<PreparedUnetReference<Provider>> run(
          {prepared_}, *model_, config_, class_id, timesteps, noise, {});
      return finish(run, cancelled);
    }();
    if (image && !cancelled())
      return encode_png(image->side, image->side, PNG_FORMAT_RGB, image->rgb());
    return {};
  }

private:
  const cd::SchedulerConfig config_;
  const std::shared_ptr<const cd::Unet> model_;
  mutable Provider prepared_;
  mutable std::binary_semaphore available_{1};
  const std::uint64_t seed_;
  const GenerationModeInfo info_;
};

} // namespace

DiffusionImageMode
load_diffusion_image_mode(const fs::path &path, std::string_view backend,
                          const std::optional<std::string> &device,
                          std::uint64_t seed) {
  if (!fs::is_directory(path))
    throw std::invalid_argument(
        "--task image-generation requires a model directory: '" +
        path.string() + "'");
  const auto root = fs::canonical(path);
  const auto index_path = root / "model_index.json";
  const bool use_vulkan = backend == "vulkan" || (device && *device != "cpu");
  if (fs::is_regular_file(index_path)) {
    const auto pipeline = read_config(index_path);
    if (pipeline.value("_class_name", "") != "ConsistencyModelPipeline")
      throw std::invalid_argument("Unsupported image generation pipeline in '" +
                                  index_path.string() + "'");
    if (!use_vulkan)
      return {std::make_shared<ConsistencyImageMode<cd::CpuUnet>>(root, "cpu",
                                                                  seed),
              "CPU"};
#ifdef VULFORMER_ENABLE_VULKAN
    const auto devices = discover_vulkan_physical_devices();
    const auto selector = device.value_or("dvulkan:0");
    const auto index = resolve_vulkan_device_selector(devices, selector);
    if (!index)
      throw std::invalid_argument("No Vulkan device matches " + selector);
    const auto runtime = get_vulkan_runtime_for_place(
        Place::local_gpu(static_cast<int>(*index)));
    return {std::make_shared<ConsistencyImageMode<cd::VulkanUnet>>(
                root, selector, seed, runtime),
            selector};
#else
    throw std::invalid_argument("Vulkan is disabled in this build");
#endif
  }

  const auto config = read_config(root / "config.json");
  if (!config.contains("max_digits") || !config.contains("slot_width") ||
      !config.contains("token_embedding_dim"))
    throw std::invalid_argument("Unsupported image generation model in '" +
                                root.string() + "'");
  if (use_vulkan)
    throw std::invalid_argument(
        "The digit diffusion architecture runs on CPU; select --device cpu");
  return {std::make_shared<DigitImageMode>(root, seed), "CPU"};
}

} // namespace vulformer::web_chat
