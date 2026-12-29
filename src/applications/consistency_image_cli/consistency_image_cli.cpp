#include "execution/architectures/consistency_image/consistency_generation.hpp"

#include "../diffusion_cli_io.hpp"

#ifdef VULFORMER_ENABLE_VULKAN
#include "execution/architectures/consistency_image/consistency_unet_vulkan.hpp"
#include "vulkan_runtime.hpp"
#endif

#include <iostream>
#include <random>

namespace {

namespace cd = vulformer::consistency_image;
namespace cli = vulformer::diffusion_cli;
using Progress = vulformer::diffusion::GenerationProgress;

constexpr std::string_view usage =
    "Usage: vulformer-consistency-image MODEL_DIR CLASS_ID OUTPUT.png "
    "[--seed N] [--timesteps T1,T2,...] [--device cpu|vulkan:N|dvulkan:N]\n"
    "Generate an RGB PNG using a class-conditional Diffusers consistency "
    "model. "
    "Defaults: --seed 0 --timesteps 0. Try --timesteps 22,0 for two steps.\n";

struct Options {
  std::filesystem::path model;
  int class_id;
  const char *output;
  std::uint64_t seed = 0;
  std::vector<int> timesteps{0};
  std::string_view device = "cpu";
};

std::vector<int> parse_timesteps(std::string_view text) {
  std::vector<int> result;
  for (;;) {
    const auto comma = text.find(',');
    result.push_back(
        cli::parse_integer<int>(text.substr(0, comma), "--timesteps"));
    if (comma == text.npos)
      return result;
    text.remove_prefix(comma + 1);
  }
}

Options parse_options(int argc, char **argv) {
  if (argc < 4)
    throw std::invalid_argument(std::string(usage));
  Options options{argv[1], cli::parse_integer<int>(argv[2], "CLASS_ID"),
                  argv[3]};
  for (int i = 4; i < argc; ++i) {
    const std::string_view name = argv[i];
    if (++i == argc)
      throw std::invalid_argument("Missing value for " + std::string(name));
    if (name == "--seed")
      options.seed = cli::parse_integer<std::uint64_t>(argv[i], name);
    else if (name == "--timesteps")
      options.timesteps = parse_timesteps(argv[i]);
    else if (name == "--device")
      options.device = argv[i];
    else
      throw std::invalid_argument("Unknown option " + std::string(name));
  }
  return options;
}

template <class Provider>
void generate(const Options &options, std::shared_ptr<const cd::Unet> model,
              cd::SchedulerConfig config, Provider provider) {
  const auto elements = model->buffers[model->image].shape.elements();
  std::mt19937_64 rng(options.seed);
  std::normal_distribution<float> distribution;
  const auto draw = [&] { return distribution(rng); };
  std::vector<float> initial(elements);
  std::ranges::generate(initial, draw);
  std::vector<float> noise;
  if (options.timesteps.size() > 1) {
    if (options.timesteps.size() > static_cast<std::size_t>(config.train_steps))
      throw std::invalid_argument("Too many consistency scheduler timesteps");
    noise.resize(elements * options.timesteps.size());
    std::ranges::generate(noise, draw);
  }

  cd::Generation run(std::move(provider), *model, config, options.class_id,
                     options.timesteps, initial, std::move(noise));
  while (run.advance() == Progress::Continuing) {
  }
  const auto result = run.take_result();
  if (!result)
    throw std::runtime_error("Consistency image generation did not complete");
  cli::write_png(options.output, result->side, result->side, PNG_FORMAT_RGB,
                 result->rgb());
}

void generate(const Options &options) {
  const auto config = cd::SchedulerConfig::load(options.model);
  const auto model = cd::Unet::load(options.model);
  if (options.device == "cpu") {
    generate(options, model, config, cd::CpuUnet(model));
    return;
  }
#ifdef VULFORMER_ENABLE_VULKAN
  const auto devices = vulformer::discover_vulkan_physical_devices();
  const auto index =
      vulformer::resolve_vulkan_device_selector(devices, options.device);
  if (!index)
    throw std::invalid_argument("No Vulkan device matches --device " +
                                std::string(options.device));
  const auto runtime = vulformer::get_vulkan_runtime_for_place(
      vulformer::Place::local_gpu(static_cast<int>(*index)));
  generate(options, model, config, cd::VulkanUnet(model, runtime));
#else
  throw std::invalid_argument("Vulkan is disabled in this build");
#endif
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage;
    return 0;
  }
  try {
    generate(parse_options(argc, argv));
  } catch (const std::exception &error) {
    std::cerr << "vulformer-consistency-image: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
