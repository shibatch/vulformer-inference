#include "execution/cpu_provider/cpu_packed_physical_gemm.hpp"
#include "execution/cpu_provider/transformer_weight_preparation.hpp"
#include "execution/model_instance/mxfp4_weight_binding.hpp"
#include "representation/four_bit_import/four_bit_import.hpp"

#include <stdexcept>
#include <string>

namespace vulformer {
namespace {

std::uint64_t projection_identity(std::string_view projection) {
  if (projection == "mlp1_weight")
    return 1;
  if (projection == "mlp2_weight")
    return 2;
  throw std::invalid_argument("MXFP4 physical projection is unsupported");
}

PhysicalStorageRange mapped_range(
    const std::shared_ptr<const GptOssMxfp4PackedModelPackage> &package,
    const std::uint8_t *data, std::size_t bytes,
    std::uint64_t storage_identity) {
  if (!package || !data || !bytes)
    throw std::invalid_argument("MXFP4 mapped range is invalid");
  std::shared_ptr<void> owner(package, const_cast<std::uint8_t *>(data));
  return {std::move(owner),
          reinterpret_cast<std::byte *>(const_cast<std::uint8_t *>(data)),
          0,
          bytes,
          storage_identity,
          PhysicalStorageKind::Host};
}

} // namespace

PhysicalStorageRange
cpu_host_physical_range(const ModelExecutionTensorBinding &binding) {
  auto storage = binding.tensor().storage();
  auto *base = const_cast<std::byte *>(
      static_cast<const TensorStorage &>(*storage).host_ptr());
  std::shared_ptr<void> owner(storage, base);
  return {std::move(owner),
          base ? base + binding.tensor().offset_bytes() : nullptr,
          binding.tensor().offset_bytes(),
          binding.tensor().desc().byte_size,
          static_cast<std::uint64_t>(
              reinterpret_cast<std::uintptr_t>(storage.get())),
          PhysicalStorageKind::Host};
}

void bind_cpu_physical_gemm_weight(const TransformerWeightParameter &weight,
                                   PhysicalGemmCompatibilityKey &key) {
  if (weight.is_packed()) {
    const auto &packed = weight.packed_binding();
    if (packed.format() == PackedGgufWeightFormat::InternalFourBitPalette) {
      const auto palette = packed.four_bit_import_owner();
      const auto bytes = palette->bytes();
      auto *base = const_cast<std::uint8_t *>(bytes.data());
      std::shared_ptr<void> owner(palette, base);
      key.kernel_family = PhysicalGemmKernelFamily::CpuGgufQuantized;
      key.weight_dtype = PhysicalGemmDType::PackedBytes;
      key.weight_layout = PhysicalGemmDenseLayout::PackedRows;
      key.weight = {std::move(owner), reinterpret_cast<std::byte *>(base), 0,
                    bytes.size(),
                    static_cast<std::uint64_t>(
                        reinterpret_cast<std::uintptr_t>(palette.get())),
                    PhysicalStorageKind::Host};
      key.weight_format = PhysicalGemmWeightFormat::InternalFourBitPalette;
      key.weight_representation_revision = 1;
      // Distinguish each checked expert/row slice without copying the shared
      // physical owner or pretending its palette has a per-row byte stride.
      key.weight_tensor_identity = static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(packed.payload_data()));
      return;
    }
    const auto &tensor = packed.package()->tensor(std::string(packed.tensor_name()));
    const auto view = packed.package()->bytes(tensor);
    auto *base = const_cast<std::uint8_t *>(
        view.bytes().data() - tensor.storage_offset);
    std::shared_ptr<void> owner(view.owner(), base);
    key.kernel_family = PhysicalGemmKernelFamily::CpuGgufQuantized;
    key.weight_dtype = PhysicalGemmDType::PackedBytes;
    key.weight_layout = PhysicalGemmDenseLayout::PackedRows;
    key.weight = {std::move(owner),
                  reinterpret_cast<std::byte *>(
                      const_cast<std::uint8_t *>(packed.payload_data())),
                  packed.storage_offset(),
                  packed.payload_bytes(),
                  static_cast<std::uint64_t>(
                      reinterpret_cast<std::uintptr_t>(view.storage_identity())),
                  PhysicalStorageKind::Host};
    key.weight_format = physical_gemm_weight_format(packed.format());
    key.weight_tensor_identity = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(packed.tensor_identity()));
  } else if (weight.is_bf16()) {
    const auto &bf16 = weight.bf16_binding();
    key.kernel_family = PhysicalGemmKernelFamily::CpuBf16;
    key.weight_dtype = PhysicalGemmDType::PackedBytes;
    key.weight_layout = PhysicalGemmDenseLayout::PackedRows;
    key.weight = cpu_transformer_bf16_physical_range(bf16);
    key.weight_format = PhysicalGemmWeightFormat::RetainedBf16;
    key.weight_tensor_identity = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(bf16.payload_data()));
  } else {
    key.weight = cpu_host_physical_range(weight.float32_binding());
  }
}

// Retain both encoded planes: equal block addresses alone do not identify
// MXFP4 values, and the source package must survive every physical reader.
void bind_cpu_physical_gemm_weight(const Mxfp4WeightBinding &weight,
                                   PhysicalGemmCompatibilityKey &key) {
  if (!weight.is_valid())
    throw std::invalid_argument("invalid MXFP4 physical source");
  const auto &package = weight.package();
  const auto storage_identity = static_cast<std::uint64_t>(
      reinterpret_cast<std::uintptr_t>(weight.storage_identity()));
  key.model_package_storage_identity = storage_identity;
  key.kernel_family = PhysicalGemmKernelFamily::CpuMxfp4;
  key.weight_dtype = PhysicalGemmDType::PackedBytes;
  key.weight_layout = PhysicalGemmDenseLayout::PackedRows;
  key.weight_format = PhysicalGemmWeightFormat::Mxfp4E2m1E8m0;
  key.weight_representation_revision = 1;
  key.weight_layer = weight.layer();
  key.weight_projection_identity = projection_identity(weight.projection());
  key.weight_expert = weight.expert();
  key.weight_tensor_identity =
      reinterpret_cast<std::uintptr_t>(weight.blocks_tensor_identity());
  key.weight = mapped_range(package, weight.expert_blocks_data(),
                            weight.expert_blocks_bytes(), storage_identity);
  key.auxiliary_weight_tensor_identity =
      reinterpret_cast<std::uintptr_t>(weight.scales_tensor_identity());
  key.auxiliary_weight =
      mapped_range(package, weight.expert_scales_data(),
                   weight.expert_scales_bytes(), storage_identity);
}

PhysicalGemmWeightFormat
physical_gemm_weight_format(PackedGgufWeightFormat format) {
  switch (format) {
  case PackedGgufWeightFormat::F16:
    return PhysicalGemmWeightFormat::GgufF16;
  case PackedGgufWeightFormat::Q4_0:
    return PhysicalGemmWeightFormat::GgufQ4_0;
  case PackedGgufWeightFormat::Q5_0:
    return PhysicalGemmWeightFormat::GgufQ5_0;
  case PackedGgufWeightFormat::Q5_1:
    return PhysicalGemmWeightFormat::GgufQ5_1;
  case PackedGgufWeightFormat::Q8_0:
    return PhysicalGemmWeightFormat::GgufQ8_0;
  case PackedGgufWeightFormat::Q4_K:
    return PhysicalGemmWeightFormat::GgufQ4_K;
  case PackedGgufWeightFormat::Q5_K:
    return PhysicalGemmWeightFormat::GgufQ5_K;
  case PackedGgufWeightFormat::Q3_K:
    return PhysicalGemmWeightFormat::GgufQ3_K;
  case PackedGgufWeightFormat::IQ4_NL:
    return PhysicalGemmWeightFormat::GgufIQ4_NL;
  case PackedGgufWeightFormat::IQ4_XS:
    return PhysicalGemmWeightFormat::GgufIQ4_XS;
  case PackedGgufWeightFormat::Q6_K:
    return PhysicalGemmWeightFormat::GgufQ6_K;
  case PackedGgufWeightFormat::InternalFourBitPalette:
    return PhysicalGemmWeightFormat::InternalFourBitPalette;
  }
  throw std::logic_error("unknown packed GGUF physical GEMM format");
}

} // namespace vulformer
