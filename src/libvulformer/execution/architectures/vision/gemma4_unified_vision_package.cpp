#include "execution/architectures/vision/gemma4_unified_vision.hpp"

#include "core/bytes/binary16.hpp"
#include "core/checked/checked.hpp"
#include "format/gguf/gguf_document.hpp"
#include "io/file/file_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace vulformer {
namespace {

using Binding = ModelExecutionTensorBinding;
using Shape = std::vector<std::int64_t>;
constexpr std::int64_t patch_merge_side = 3;
constexpr std::int64_t position_axes = 2;
constexpr std::uint32_t gguf_float32 = 0;
constexpr std::uint32_t gguf_bfloat16 = 30;

std::int64_t multiply_extent(std::int64_t first, std::int64_t second) {
  const auto extent = checked::try_multiply(first, second);
  if (!extent)
    throw std::invalid_argument("Gemma 4 Unified vision geometry overflows");
  return extent.value();
}

std::int64_t dimension(const gguf::Document &source, const std::string &key) {
  const auto *value = source.get_metadata_value<std::uint32_t>(key);
  if (!value || *value == 0)
    throw std::invalid_argument("Invalid Gemma 4 Unified vision dimension: " +
                                key);
  return *value;
}

const gguf::Document::TensorInfo &tensor(const gguf::Document &source,
                                         const std::string &name) {
  const auto found = source.get_tensors().find(name);
  if (found == source.get_tensors().end())
    throw std::invalid_argument("Missing Gemma 4 Unified vision tensor: " +
                                name);
  return found->second;
}

Binding parameter(const gguf::Document &source, const std::string &name,
                  Shape shape, std::uint32_t type = gguf_float32) {
  const auto &info = tensor(source, name);
  if (!std::equal(shape.rbegin(), shape.rend(), info.dims.begin(),
                  info.dims.end()) ||
      info.type != type)
    throw std::invalid_argument(
        "Invalid Gemma 4 Unified vision tensor shape or dtype: " + name);
  const auto desc = TensorDesc::f32(std::move(shape));
  const auto view = source.retained_tensor_view(info);
  const auto data = view.bytes();
  const auto element_size =
      info.type == gguf_float32 ? sizeof(float) : sizeof(std::uint16_t);
  if (data.size() != desc.element_count * element_size)
    throw std::invalid_argument("Unreadable Gemma 4 Unified vision tensor: " +
                                name);
  auto owner = std::shared_ptr<void>(view.owner(),
                                     const_cast<std::uint8_t *>(data.data()));
  const auto *parameter_bytes =
      reinterpret_cast<const std::byte *>(data.data());
  if (info.type == gguf_bfloat16 ||
      reinterpret_cast<std::uintptr_t>(data.data()) % alignof(float) != 0) {
    auto values = std::make_shared<std::vector<float>>(desc.element_count);
    if (info.type == gguf_float32) {
      std::memcpy(values->data(), data.data(), data.size());
    } else {
      for (std::size_t i = 0; i < values->size(); ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, data.data() + i * sizeof(bits), sizeof(bits));
        (*values)[i] = bytes::bfloat16(bits);
      }
    }
    parameter_bytes = reinterpret_cast<const std::byte *>(values->data());
    owner = std::move(values);
  }
  auto storage = TensorStorage::make_host_read_only_external_view(
      Place::local_cpu(), TensorMemoryKind::HostPageable, std::move(owner),
      parameter_bytes, desc.byte_size);
  return Binding::parameter(
      TensorHandle(desc, std::move(storage), 0, desc.byte_size), name);
}

Gemma4UnifiedVisionAffine affine(const gguf::Document &source,
                                 const std::string &prefix,
                                 const Shape &shape) {
  return {parameter(source, prefix + ".weight", shape),
          parameter(source, prefix + ".bias", {shape.front()})};
}

} // namespace

Gemma4UnifiedVisionPackage::Gemma4UnifiedVisionPackage(
    Gemma4UnifiedImageGeometry geometry, Gemma4UnifiedVisionAffine input_norm,
    Gemma4UnifiedVisionAffine patch_projection,
    Gemma4UnifiedVisionAffine patch_norm, ModelExecutionTensorBinding positions,
    Gemma4UnifiedVisionAffine position_norm,
    ModelExecutionTensorBinding output_projection)
    : geometry(geometry), input_norm(std::move(input_norm)),
      patch_projection(std::move(patch_projection)),
      patch_norm(std::move(patch_norm)), positions(std::move(positions)),
      position_norm(std::move(position_norm)),
      output_projection(std::move(output_projection)) {}

std::shared_ptr<const Gemma4UnifiedVisionPackage>
load_gemma4_unified_vision_package(const std::filesystem::path &path,
                                   std::int64_t text_width) {
  gguf::Document source;
  auto mapping = std::make_shared<const file_io::ReadOnlyMappedFile>(
      path, "Gemma 4 Unified vision GGUF");
  const auto file_bytes = mapping->bytes();
  const auto full_range = bytes::try_byte_range(0, file_bytes.size());
  const auto view =
      bytes::try_immutable_byte_view(mapping, file_bytes, full_range.value());
  if (!view || !source.load(view.value(), path.string()))
    throw std::invalid_argument("Cannot read Gemma 4 Unified vision GGUF");
  const auto *architecture =
      source.get_metadata_value<std::string>("general.architecture");
  const auto *projector =
      source.get_metadata_value<std::string>("clip.vision.projector_type");
  const auto *vision =
      source.get_metadata_value<bool>("clip.has_vision_encoder");
  const auto *blocks =
      source.get_metadata_value<std::uint32_t>("clip.vision.block_count");
  if (!architecture || *architecture != "clip" || !projector ||
      *projector != "gemma4uv" || !vision || !*vision || !blocks ||
      *blocks != 0)
    throw std::invalid_argument(
        "GGUF is not a Gemma 4 Unified image projector");

  const auto side = multiply_extent(dimension(source, "clip.vision.patch_size"),
                                    patch_merge_side);
  const auto patch_width = multiply_extent(Gemma4UnifiedImageGeometry::channels,
                                           multiply_extent(side, side));
  const auto hidden = dimension(source, "clip.vision.embedding_length");
  const auto output = dimension(source, "clip.vision.projection_dim");
  if (output != text_width)
    throw std::invalid_argument(
        "Gemma 4 Unified projector output width disagrees with the text model");
  const auto *epsilon = source.get_metadata_value<float>(
      "clip.vision.attention.layer_norm_epsilon");
  if (!epsilon || !std::isfinite(*epsilon) || *epsilon <= 0)
    throw std::invalid_argument("Invalid Gemma 4 Unified projection epsilon");
  const auto &position_tensor = tensor(source, "v.position_embd.weight");
  if (position_tensor.dims.size() != 3 || position_tensor.dims[1] == 0 ||
      !checked::try_narrow<std::int64_t>(position_tensor.dims[1]))
    throw std::invalid_argument("Invalid Gemma 4 Unified position table");
  const auto position_count =
      static_cast<std::int64_t>(position_tensor.dims[1]);
  return std::shared_ptr<const Gemma4UnifiedVisionPackage>(
      new Gemma4UnifiedVisionPackage(
          {side, patch_width, position_count, hidden, output, *epsilon},
          affine(source, "v.patch_norm.1", {patch_width}),
          affine(source, "v.patch_embd", {hidden, patch_width}),
          affine(source, "v.patch_norm.2", {hidden}),
          parameter(source, "v.position_embd.weight",
                    {position_axes, position_count, hidden}),
          affine(source, "v.patch_norm.3", {hidden}),
          parameter(source, "mm.input_projection.weight", {output, hidden},
                    gguf_bfloat16)));
}

} // namespace vulformer
