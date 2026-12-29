#pragma once

#include "execution/architectures/diffusion_gemma/diffusion_gemma_package.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>

namespace vulformer {
class CpuAsyncExecutionRuntime;
}

namespace vulformer::diffusion_gemma {

inline constexpr int cpu_kv_tokens_per_page = 16;

struct CpuGenerationLimits {
  std::size_t maximum_context_tokens;
  std::size_t prefill_chunk_rows;
  std::size_t worker_count;
};

enum class TextGenerationStatus { MaximumNewTokens, EndOfSequence, Cancelled };

struct CpuGenerationResult {
  std::vector<std::int64_t> tokens;
  TextGenerationStatus status = TextGenerationStatus::MaximumNewTokens;
  std::size_t completed_canvases = 0;
  std::size_t denoising_forwards = 0;
};

class CpuGenerationSession;

std::shared_ptr<CpuAsyncExecutionRuntime>
make_cpu_generation_runtime(const ModelPackage &model,
                            CpuGenerationLimits limits,
                            std::size_t batch_members);

struct CpuPrefillBatchMember {
  CpuGenerationSession &session;
  std::span<const std::int64_t> tokens;
  std::stop_token cancellation;
  std::optional<TensorHandle> image;
};

struct CpuGenerationBatchMember {
  CpuGenerationSession &session;
  std::size_t maximum_new_tokens;
  std::stop_token cancellation;
};

// A single CPU request owns one persistent encoder cache. Generation may
// leave its published final rows pending; the next call encodes them once
// before any extension or denoising reads that prefix.
class CpuGenerationSession final {
public:
  CpuGenerationSession(ModelPackage model, CpuGenerationLimits limits,
                       std::uint64_t seed,
                       std::shared_ptr<CpuAsyncExecutionRuntime> runtime = {});
  ~CpuGenerationSession();

  TensorHandle prefill(std::span<const std::int64_t> tokens,
                       std::stop_token cancellation = {},
                       std::optional<TensorHandle> image = std::nullopt);
  static std::vector<TensorHandle>
  prefill_batch(std::span<const CpuPrefillBatchMember> members);
  CpuGenerationResult generate(std::size_t maximum_new_tokens,
                               std::stop_token cancellation = {});
  static std::vector<CpuGenerationResult>
  generate_batch(std::span<const CpuGenerationBatchMember> members);
  // Advance each member through one causal append or denoising step. A
  // pending result retains the same limit, sampler and canvas in its session.
  static std::vector<std::optional<CpuGenerationResult>>
  advance_generation_batch(std::span<const CpuGenerationBatchMember> members);
  void begin_turn(std::uint64_t seed, std::vector<std::int64_t> eos_tokens,
                  std::vector<std::uint8_t> suppressed_tokens = {});
  bool can_generate_after(std::size_t suffix_tokens,
                          std::size_t maximum_new_tokens) const noexcept;
  std::size_t committed_tokens() const;
  std::size_t allocated_pages() const noexcept;

private:
  static std::vector<std::optional<CpuGenerationResult>>
  advance_generation_batch(
      std::span<const CpuGenerationBatchMember> members,
      std::shared_ptr<CpuAsyncExecutionRuntime> &batch_runtime);
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace vulformer::diffusion_gemma
