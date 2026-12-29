#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vulformer::consistency_image {

struct ImageGeometry {
  int side;
  int channels;
  int classes;
};

struct Shape {
  int channels, height, width;
  int pixels() const noexcept { return height * width; }
  std::size_t elements() const noexcept {
    return static_cast<std::size_t>(channels) * pixels();
  }
};

enum class OperationKind {
  Convolution,
  Projection,
  GroupNorm,
  Silu,
  Add,
  Modulate,
  Reduce,
  Expand,
  Concatenate,
  ToRows,
  ToPlanes,
  Attention,
};

using BufferId = std::size_t;
using ParameterId = std::size_t;

struct Operation {
  OperationKind kind;
  std::array<BufferId, 3> inputs;
  BufferId output;
  std::array<ParameterId, 2> parameters;
  // Convolution kernel width, GroupNorm group count, or attention head count.
  int extent;
  float epsilon;
  std::string checkpoint;
};

struct Buffer {
  Shape shape;
  std::size_t slot;
};

// One Diffusers U-Net composition shared by both providers. Every operator
// writes a distinct live buffer. Slots can be reused after their last use.
struct Unet {
  static std::shared_ptr<const Unet> load(const std::filesystem::path &root);

  ImageGeometry geometry;
  std::vector<Buffer> buffers;
  std::vector<std::size_t> slot_elements;
  std::vector<std::vector<float>> parameters;
  std::vector<Operation> operations;
  BufferId image, time, label, prediction;
  ParameterId class_embedding;
  std::vector<float> time_frequencies;

  // The only per-step inputs besides the CHW sample. The checkpoint's
  // conditioning math uses Float32 even for fractional timestep values.
  void encode_time(float timestep, std::span<float> features) const;
  std::span<const float> class_features(int class_id) const;
};

using Trace = std::function<void(std::string_view, std::span<const float>)>;

class CpuUnet {
public:
  explicit CpuUnet(std::shared_ptr<const Unet> model);
  ~CpuUnet();
  CpuUnet(CpuUnet &&) noexcept;
  CpuUnet &operator=(CpuUnet &&) noexcept;

  // The returned view remains valid until the next call on this invocation.
  std::span<const float> predict(std::span<const float> image, float timestep,
                                 int class_id, const Trace &trace = {});

private:
  class Prepared;
  std::unique_ptr<Prepared> prepared_;
};

} // namespace vulformer::consistency_image
