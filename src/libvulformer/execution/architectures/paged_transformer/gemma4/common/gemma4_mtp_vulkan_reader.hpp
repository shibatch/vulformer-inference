#pragma once

#ifdef VULFORMER_ENABLE_VULKAN

#include "gemma4_mtp_assistant.hpp"

#include "execution/vulkan_provider/single_gpu_paged_attention.hpp"

namespace vulformer {

// One reader borrows the current physical KV owner and its funded summary
// workspace. Colocated projection can bind its device activations directly.
class Gemma4MtpVulkanAttentionReader final : public Gemma4MtpAttentionReader {
public:
  static CpuFloat32PagedCachedAttentionConfig configuration(
      const Gemma4MtpAssistant &assistant, bool sliding,
      const VulkanKvRequestReservation &reservation);

  Gemma4MtpVulkanAttentionReader(
      SingleGpuCommittedPagedAttentionSpec spec, std::uint64_t request_epoch);

  void attend(std::span<const float> query, std::span<float> context) override;

  const VulkanRuntime &runtime() const noexcept;
  const SingleGpuCommittedPagedAttentionSpec &committed_spec() const noexcept { return spec_; }
  void prepare_resident(const VulkanBufferSlice &query, const VulkanBufferSlice &output,
                        SingleGpuPagedAttentionAuthority &authority);

private:
  void prepare(TensorHandle query, TensorHandle output,
               SingleGpuPagedAttentionAuthority &authority);
  SingleGpuCommittedPagedAttentionSpec spec_;
  std::uint64_t request_epoch_;
  std::uint64_t sequence_ = 0;
};

} // namespace vulformer

#endif
