#include "core/checked/checked.hpp"
#include "model/gguf/packed_gguf_model_package.hpp"
#include "model/gpt_oss/gpt_oss_mxfp4_packed_model_package.hpp"

#include <memory>
#include <stdexcept>

namespace vulformer {
namespace {

// One exact-size owner holds both planes. The source remains mapped while
// converting; the completed package publishes only after every plane is valid.
struct GgufMxfp4LayoutStorage {
  explicit GgufMxfp4LayoutStorage(std::size_t size)
      : data(new std::uint8_t[size]), size(size) {}
  std::unique_ptr<std::uint8_t[]> data;
  std::size_t size;
};

// Reports unrepresentable serialized geometry before allocating the arena.
std::size_t product(std::size_t a, std::size_t b) {
  const auto result = checked::try_multiply(a, b);
  if (!result)
    throw PackedGgufModelInvalid("GPT-OSS MXFP4 layout size overflows");
  return result.value();
}

// Checks the exact GGUF expert format and extent used by this conversion.
const PackedGgufTensorDescriptor &
expert_source(const PackedGgufModelPackage &source, const std::string &name,
              std::size_t k, std::size_t n, std::size_t e) {
  const auto &tensor = source.tensor(name);
  if (tensor.ggml_type != 39)
    throw PackedGgufRepresentationUnsupported(
        "GPT-OSS GGUF expert format has no retained production provider");
  if (tensor.logical_shape != std::vector<std::uint64_t>{k, n, e} ||
      tensor.block_values != 32 || tensor.encoded_block_bytes != 17 ||
      tensor.byte_size != product(product(product(e, n), k / 32), 17) ||
      k % 32 != 0)
    throw PackedGgufModelInvalid("GPT-OSS GGUF MXFP4 expert layout is invalid");
  return tensor;
}

// GGUF stores low nibbles for lanes 0..15 and high nibbles for 16..31;
// OpenAI's existing provider stores adjacent lanes in each byte instead.
void convert_block(const std::uint8_t *source, std::uint8_t *blocks,
                   std::uint8_t &scale) noexcept {
  scale = source[0];
  for (std::size_t pair = 0; pair < 8; ++pair) {
    const auto a = source[1 + 2 * pair];
    const auto b = source[2 + 2 * pair];
    blocks[pair] = (a & 15U) | ((b & 15U) << 4);
    blocks[8 + pair] = (a >> 4) | (b & 240U);
  }
}

} // namespace

std::shared_ptr<const GptOssMxfp4PackedModelPackage>
make_gpt_oss_mxfp4_layout_from_gguf(
    const std::shared_ptr<const PackedGgufModelPackage> &source) {
  if (!source || source->model_config().architecture != "gpt-oss")
    throw PackedGgufModelInvalid("GPT-OSS GGUF source is absent or foreign");
  const auto &config = source->model_config();
  const auto h = config.embedding_length;
  const auto i = config.expert_feed_forward_length;
  const auto e = config.expert_count;
  const auto l = config.layer_count;
  // Validate every source before allocation. Geometry comes only from the
  // checked parsed package; no fixture size or family capacity participates.
  for (std::size_t layer = 0; layer < l; ++layer) {
    const auto root = "blk." + std::to_string(layer) + ".";
    (void)expert_source(*source, root + "ffn_gate_exps.weight", h, i, e);
    (void)expert_source(*source, root + "ffn_up_exps.weight", h, i, e);
    (void)expert_source(*source, root + "ffn_down_exps.weight", i, h, e);
  }
  const auto total = product(product(product(product(l, e), i), h / 32), 51);
  auto storage = std::make_shared<GgufMxfp4LayoutStorage>(total);
  auto package = std::shared_ptr<GptOssMxfp4PackedModelPackage>(
      new GptOssMxfp4PackedModelPackage);
  package->storage_ =
      bytes::try_immutable_byte_view(
          std::static_pointer_cast<const void>(storage),
          std::span<const std::uint8_t>(storage->data.get(), total),
          bytes::try_byte_range(0, total).value())
          .value();
  package->tensors_.reserve(product(l, 4));
  package->expert_weights_.reserve(product(l, 2));
  std::size_t offset = 0;
  for (std::size_t layer = 0; layer < l; ++layer) {
    const auto root = "blk." + std::to_string(layer) + ".";
    const auto gate =
        source->bytes(source->tensor(root + "ffn_gate_exps.weight"));
    const auto up = source->bytes(source->tensor(root + "ffn_up_exps.weight"));
    const auto down =
        source->bytes(source->tensor(root + "ffn_down_exps.weight"));
    for (const bool combined : {true, false}) {
      const auto k = combined ? h : i;
      const auto n = combined ? product(i, 2) : h;
      const auto rows = product(e, n);
      const auto blocks_per_row = k / 32;
      const auto block_count = product(rows, blocks_per_row);
      const auto blocks_size = product(block_count, 16);
      const auto blocks_offset = offset;
      const auto scales_offset = blocks_offset + blocks_size;
      auto *blocks = storage->data.get() + blocks_offset;
      auto *scales = storage->data.get() + scales_offset;
      for (std::size_t expert = 0; expert < e; ++expert) {
        for (std::size_t row = 0; row < n; ++row) {
          const auto &input = combined ? (row % 2 == 0 ? gate : up) : down;
          const auto input_row =
              expert * (combined ? i : h) + (combined ? row / 2 : row);
          const auto output_row = expert * n + row;
          for (std::size_t block = 0; block < blocks_per_row; ++block) {
            const auto at = output_row * blocks_per_row + block;
            convert_block(input.bytes().data() +
                              (input_row * blocks_per_row + block) * 17,
                          blocks + at * 16, scales[at]);
          }
        }
      }
      const std::string projection = combined ? "mlp1_weight" : "mlp2_weight";
      const auto name = "block." + std::to_string(layer) + ".mlp." + projection;
      const auto add = [&](bool scale_plane) {
        GptOssSafetensorsTensorDescriptor tensor;
        tensor.name = name + (scale_plane ? ".scales" : ".blocks");
        tensor.dtype = "U8";
        tensor.logical_dtype = "MXFP4";
        tensor.shape = {e, n, blocks_per_row};
        if (!scale_plane)
          tensor.shape.push_back(16);
        tensor.file_offset = tensor.data_offset =
            scale_plane ? scales_offset : blocks_offset;
        tensor.byte_size = scale_plane ? block_count : blocks_size;
        tensor.classification =
            scale_plane ? GptOssSafetensorsPhysicalClass::Mxfp4Scales
                        : GptOssSafetensorsPhysicalClass::Mxfp4Blocks;
        tensor.physical_format = "gpt-oss-mxfp4-v1";
        package->tensor_indices_.emplace(tensor.name, package->tensors_.size());
        package->tensors_.push_back(std::move(tensor));
      };
      add(false);
      add(true);
      package->expert_weights_.push_back({name,
                                          layer,
                                          projection,
                                          e,
                                          n,
                                          {rows, k, blocks_per_row, 32, 16,
                                           blocks_per_row * 16, blocks_per_row},
                                          "gpt-oss-mxfp4-v1",
                                          nullptr,
                                          nullptr});
      offset = scales_offset + block_count;
    }
  }
  if (offset != total)
    throw std::logic_error("GPT-OSS MXFP4 layout plan is inconsistent");
  for (auto &weight : package->expert_weights_) {
    weight.blocks = &package->tensor(weight.name + ".blocks");
    weight.scales = &package->tensor(weight.name + ".scales");
    (void)package->physical_view(weight);
  }
  auto &cap = package->capability_;
  cap.capability_id = "gguf-gpt-oss-mxfp4-layout-v1";
  cap.source_file_bytes = source->capability().source_file_bytes;
  cap.source_identity = source->capability().source_identity;
  cap.tensor_count = package->tensors_.size();
  cap.mxfp4_pair_count = cap.mxfp4_block_tensor_count =
      cap.mxfp4_scale_tensor_count = package->expert_weights_.size();
  cap.mxfp4_physical_bytes = cap.data_payload_bytes = total;
  cap.mxfp4_block_bytes = total / 17 * 16;
  cap.mxfp4_scale_bytes = total / 17;
  return package;
}

} // namespace vulformer
