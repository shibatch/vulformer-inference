#include "execution/architectures/digit_diffusion/digit_diffusion_cpu.hpp"

#include "../diffusion_cli_io.hpp"
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace digit = vulformer::digit_diffusion;
namespace shared = vulformer::diffusion_cli;

constexpr std::string_view usage =
    "Usage: vulformer-digit-diffusion MODEL_DIR DIGITS OUTPUT.png "
    "[--steps N] [--seed N]\n"
    "Generate a grayscale PNG with a digit diffusion Safetensors model. "
    "Defaults: --steps 50 --seed 0.\n";

struct Options {
  const char *model;
  const char *digits;
  const char *output;
  int steps = 50;
  std::uint64_t seed = 0;
};

Options parse_options(int argc, char **argv) {
  if (argc < 4)
    throw std::invalid_argument(std::string(usage));
  Options options{argv[1], argv[2], argv[3]};
  for (int index = 4; index < argc; ++index) {
    const std::string_view option = argv[index];
    if (option != "--steps" && option != "--seed")
      throw std::invalid_argument("Unknown option " + std::string(option));
    if (++index == argc)
      throw std::invalid_argument("Missing value for " + std::string(option));
    if (option == "--steps")
      options.steps = shared::parse_integer<int>(argv[index], option);
    else
      options.seed = shared::parse_integer<std::uint64_t>(argv[index], option);
  }
  return options;
}

void generate(const Options &options) {
  const auto model = digit::ModelPackage::load(options.model);
  const auto &shape = model.geometry;
  std::mt19937_64 generator(options.seed);
  std::normal_distribution<float> normal;
  std::vector<float> noise(static_cast<std::size_t>(shape.height) *
                           shape.width);
  for (auto &value : noise)
    value = normal(generator);
  digit::CpuGeneration image(model, options.digits, noise, options.steps);
  while (image.advance() == digit::GenerationProgress::Continuing) {
  }
  const auto output = image.take_result();
  if (!output)
    throw std::runtime_error("Digit diffusion did not complete");
  shared::write_png(options.output, output->width, output->height,
                    PNG_FORMAT_GRAY, output->pixels);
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
    std::cerr << "vulformer-digit-diffusion: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
