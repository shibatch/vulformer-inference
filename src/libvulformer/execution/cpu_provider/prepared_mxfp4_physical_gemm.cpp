#include "execution/cpu_provider/prepared_mxfp4_physical_gemm.hpp"
#include "core/checked/checked.hpp"
#include "execution/cpu_provider/cpu_packed_physical_gemm.hpp"
#include "execution/cpu_provider/direct_mxfp4_cpu.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace vulformer {
namespace {

std::uint64_t pointer_identity(const void *pointer) {
  const auto value =
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(pointer));
  if (!value)
    throw std::invalid_argument("MXFP4 physical identity is null");
  return value;
}

void hash(std::uint64_t &value, std::uint64_t component) noexcept {
  value ^= component;
  value *= 1099511628211ULL;
}

PhysicalStorageRange bias_range(const std::shared_ptr<const float> &bias,
                                std::size_t elements,
                                std::uint64_t storage_identity) {
  const auto bytes = checked::try_multiply(elements, sizeof(float));
  if (!bias || !elements || !storage_identity || !bytes)
    throw std::invalid_argument("MXFP4 physical bias range is invalid");
  std::shared_ptr<void> owner(bias, const_cast<float *>(bias.get()));
  return {std::move(owner),
          reinterpret_cast<std::byte *>(const_cast<float *>(bias.get())),
          0,
          bytes.value(),
          storage_identity,
          PhysicalStorageKind::Host};
}

} // namespace

PreparedMxfp4PhysicalGemm
prepare_mxfp4_physical_gemm(PreparedMxfp4PhysicalGemmRequest request) {
  if (!request.weight.is_valid() || request.execution_unit == 0 ||
      request.n_split_alignment == 0 || request.target_n_job_width == 0 ||
      request.max_n_jobs == 0 ||
      (!!request.bias != (request.bias_elements != 0)) ||
      (request.bias && request.bias_storage_identity == 0) ||
      (!request.bias && request.bias_storage_identity != 0))
    throw std::invalid_argument("invalid MXFP4 physical preparation");

  auto package = request.weight.package();
  const auto package_identity = pointer_identity(package.get());
  const auto storage_identity =
      pointer_identity(request.weight.storage_identity());

  PhysicalGemmCompatibilityKey key;
  key.model_package_identity = package_identity;
  key.model_package_storage_identity = storage_identity;
  key.execution_unit = request.execution_unit;
  key.semantic = request.semantic;
  key.k = request.weight.logical_k();
  key.n = request.weight.logical_n();
  bind_cpu_physical_gemm_weight(request.weight, key);
  if (request.bias)
    key.bias = bias_range(request.bias, request.bias_elements,
                          request.bias_storage_identity);
  key.n_split_alignment = request.n_split_alignment;
  key.target_n_job_width = request.target_n_job_width;
  key.max_n_jobs = request.max_n_jobs;

  std::uint64_t semantic_identity = 1469598103934665603ULL;
  hash(semantic_identity, package_identity);
  hash(semantic_identity, storage_identity);
  hash(semantic_identity, request.execution_unit);
  hash(semantic_identity, static_cast<std::uint64_t>(request.semantic));
  hash(semantic_identity, key.k);
  hash(semantic_identity, key.n);
  hash(semantic_identity, key.weight_layer);
  hash(semantic_identity, key.weight_projection_identity);
  hash(semantic_identity, key.weight_expert);
  hash(semantic_identity, key.weight_tensor_identity);
  hash(semantic_identity, key.auxiliary_weight_tensor_identity);
  hash(semantic_identity, request.bias_storage_identity);
  hash(semantic_identity, request.n_split_alignment);
  hash(semantic_identity, request.target_n_job_width);
  hash(semantic_identity, request.max_n_jobs);
  if (!semantic_identity)
    semantic_identity = 1;
  key.prepared_semantic_identity = semantic_identity;
  key.validate();

  auto gemm = prepare_direct_mxfp4_cpu_as_prepared_gemm(
      std::move(request.weight), request.bias, request.bias_elements,
      "Q3.4-direct-mxfp4");
  auto backend = std::make_shared<CpuPhysicalGemmBinding>(
      std::move(gemm), key.prepared_semantic_identity);
  return {std::move(key), std::move(backend)};
}

} // namespace vulformer
