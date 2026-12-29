#include "execution/architectures/consistency_image/consistency_generation.hpp"

#include "core/checked/checked.hpp"
#include "execution/architectures/common/image_diffusion_pixels.hpp"

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace vulformer::consistency_image {
namespace {

constexpr double model_time_scale = 250.0;
constexpr double model_time_log_floor = 1.0e-44;

void validate(SchedulerConfig c) {
  if (c.train_steps < 2 ||
      !(c.sigma_min > 0.0 && c.sigma_max > c.sigma_min && c.sigma_data > 0.0 &&
        c.rho > 0.0 && c.noise_multiplier >= 0.0) ||
      !std::isfinite(c.sigma_min) || !std::isfinite(c.sigma_max) ||
      !std::isfinite(c.sigma_data) || !std::isfinite(c.rho) ||
      !std::isfinite(c.noise_multiplier))
    throw std::invalid_argument("Invalid consistency scheduler configuration");
}

bool finite(std::span<const float> values) {
  return std::ranges::all_of(values, [](float v) { return std::isfinite(v); });
}

std::size_t noise_elements(std::size_t image_elements, std::size_t steps) {
  const auto count = checked::try_multiply(image_elements, steps);
  if (!count)
    throw std::invalid_argument("Consistency scheduler noise extent overflows");
  return count.value();
}

ConsistencyStep make_step(float time, float sigma, float next,
                          SchedulerConfig config) {
  const auto baseline = static_cast<float>(config.sigma_min);
  const auto data_sigma = static_cast<float>(config.sigma_data);
  const auto data_variance =
      static_cast<float>(config.sigma_data * config.sigma_data);
  const auto shifted = sigma - baseline;
  const float variance = sigma * sigma + data_variance;
  const float denom = std::sqrt(variance);
  // Diffusers subtracts the double config value squared from a Float32
  // square. Keep the terminal factor at zero despite a rounding difference.
  const float baseline_variance =
      static_cast<float>(config.sigma_min * config.sigma_min);
  const float clamped =
      std::clamp(next, baseline, static_cast<float>(config.sigma_max));
  const float noise =
      next <= baseline
          ? 0.0f
          : std::sqrt(std::max(clamped * clamped - baseline_variance, 0.0f));
  const ConsistencyStep result{
      time, denom, data_variance / (shifted * shifted + data_variance),
      shifted * data_sigma / denom, noise};
  if (!std::isfinite(result.model_time) ||
      !std::isfinite(result.input_denominator) ||
      !(result.input_denominator > 0.0f) || !std::isfinite(result.out) ||
      !std::isfinite(result.skip) || !std::isfinite(result.noise_factor))
    throw std::invalid_argument(
        "Consistency scheduler timestep is unrepresentable");
  return result;
}

} // namespace

SchedulerConfig SchedulerConfig::load(const std::filesystem::path &root) {
  std::ifstream stream(root / "scheduler" / "scheduler_config.json");
  if (!stream)
    throw std::invalid_argument(
        "Cannot read consistency scheduler_config.json");
  const auto config = nlohmann::json::parse(stream);
  if (config.at("_class_name") != "CMStochasticIterativeScheduler")
    throw std::invalid_argument("Unsupported Diffusers consistency scheduler");
  const SchedulerConfig result{config.at("num_train_timesteps").get<int>(),
                               config.at("sigma_min").get<double>(),
                               config.at("sigma_max").get<double>(),
                               config.at("sigma_data").get<double>(),
                               config.at("rho").get<double>(),
                               config.at("s_noise").get<double>(),
                               config.at("clip_denoised").get<bool>()};
  validate(result);
  return result;
}

ConsistencySchedule::ConsistencySchedule(SchedulerConfig config,
                                         std::span<const int> indices,
                                         std::size_t elements,
                                         std::vector<float> noise)
    : noise_(std::move(noise)), elements_(elements),
      noise_multiplier_(static_cast<float>(config.noise_multiplier)),
      clip_(config.clip) {
  validate(config);
  if (indices.empty() || indices.front() >= config.train_steps ||
      indices.back() < 0 ||
      std::adjacent_find(indices.begin(), indices.end(),
                         std::less_equal<int>()) != indices.end())
    throw std::invalid_argument(
        "Consistency timesteps must be strictly descending training indices");
  if (noise_.size() !=
          noise_elements(elements_, indices.size() == 1 ? 0 : indices.size()) ||
      !finite(noise_) || !std::isfinite(noise_multiplier_))
    throw std::invalid_argument(
        "Consistency scheduler step noise extent or values differ");

  const double inverse = 1.0 / config.rho;
  const double low = std::pow(config.sigma_min, inverse);
  const double high = std::pow(config.sigma_max, inverse);
  std::vector<double> sigmas;
  for (auto i = indices.rbegin(); i != indices.rend(); ++i) {
    const double ramp = static_cast<double>(*i) / (config.train_steps - 1);
    sigmas.push_back(std::pow(high + ramp * (low - high), config.rho));
  }
  sigmas.push_back(config.sigma_min);
  for (std::size_t i = 0; i < indices.size(); ++i) {
    const float model_time = static_cast<float>(
        model_time_scale * std::log(sigmas[i] + model_time_log_floor));
    steps_.push_back(make_step(model_time, static_cast<float>(sigmas[i]),
                               static_cast<float>(sigmas[i + 1]), config));
  }
}

void ConsistencySchedule::advance(std::size_t step,
                                  std::span<const float> prediction,
                                  std::span<float> latent) const {
  if (step >= steps_.size() || prediction.size() != elements_ ||
      latent.size() != elements_)
    throw std::invalid_argument("Invalid consistency scheduler step bindings");
  const auto &s = steps_[step];
  for (std::size_t index = 0; index < elements_; ++index) {
    const auto denoised = s.out * prediction[index] + s.skip * latent[index];
    const auto clipped = clip_ ? std::clamp(denoised, -1.0f, 1.0f) : denoised;
    latent[index] =
        s.noise_factor == 0.0f
            ? clipped
            : clipped + (noise_[step * elements_ + index] * noise_multiplier_) *
                            s.noise_factor;
  }
}

std::vector<float> initial_sample(const Unet &model, SchedulerConfig config,
                                  std::span<const float> noise) {
  if (noise.size() != model.buffers[model.image].shape.elements())
    throw std::invalid_argument(
        "Consistency scheduler initial noise extent differs");
  std::vector<float> sample(noise.size());
  const float sigma = static_cast<float>(config.sigma_max);
  std::ranges::transform(noise, sample.begin(),
                         [sigma](float value) { return value * sigma; });
  return sample;
}

std::vector<std::uint8_t> Image::rgb() const {
  constexpr std::size_t channels = 3;
  const auto pixels = static_cast<std::size_t>(side) * side;
  std::vector<std::uint8_t> result(values.size());
  for (std::size_t p = 0; p < pixels; ++p)
    for (std::size_t c = 0; c < channels; ++c)
      result[p * channels + c] =
          diffusion::quantize_pixel(values[c * pixels + p]);
  return result;
}

} // namespace vulformer::consistency_image
