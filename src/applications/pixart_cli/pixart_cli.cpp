#include "execution/architectures/pixart/pixart_cpu.hpp"
#include "io/file/file_io.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

constexpr std::string_view usage =
    "Usage: vulformer-pixart PACKAGE_DIR INPUT.safetensors OUTPUT.f32 [STEPS]\n"
    "Generate a CPU FP32 latent from an explicit tensor input and encoded "
    "caption.\n"
    "PACKAGE_DIR contains model/ and scheduler/. Defaults to 2 DDIM steps.\n";

int steps(const char *argument) {
  const std::string_view value(argument);
  const auto end = value.data() + value.size();
  int result = 0;
  const auto parsed = std::from_chars(value.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end || result <= 0)
    throw std::invalid_argument("STEPS must be a positive integer");
  return result;
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage;
    return 0;
  }
  if (argc != 4 && argc != 5) {
    std::cerr << usage;
    return 1;
  }
  try {
    const int count = argc == 5 ? steps(argv[4]) : 2;
    const std::filesystem::path root(argv[1]);
    auto model = vulformer::pixart::ModelPackage::load(root / "model");
    const auto scheduler = vulformer::pixart::load_scheduler(
        root / "scheduler" / "scheduler_config.json");
    const auto input = vulformer::pixart::load_input(argv[2], model->geometry);
    vulformer::pixart::CpuGeneration run(std::move(model), input, scheduler,
                                         count);
    while (run.advance() ==
           vulformer::diffusion::GenerationProgress::Continuing) {
    }
    const auto result = run.take_result();
    if (!result)
      throw std::runtime_error("PixArt did not complete");
    const auto error = vulformer::file_io::write_binary_file(
        argv[3], std::as_bytes(std::span(result->values)));
    if (error)
      throw std::system_error(error, "Cannot write PixArt latent");
  } catch (const std::exception &error) {
    std::cerr << "vulformer-pixart: " << error.what() << '\n';
    return 1;
  }
}
