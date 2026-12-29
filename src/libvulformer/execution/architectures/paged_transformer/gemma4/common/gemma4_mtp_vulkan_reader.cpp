#include "gemma4_mtp_vulkan_reader.hpp"

#include "core/diagnostic_record.hpp"
#include "core/process_fatal.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "gemm_backend.hpp"

#include <algorithm>
#include <utility>

namespace vulformer {

CpuFloat32PagedCachedAttentionConfig Gemma4MtpVulkanAttentionReader::configuration(
    const Gemma4MtpAssistant &assistant, bool sliding,
    const VulkanKvRequestReservation &reservation) {
  const auto geometry = assistant.kv_geometry(sliding);
  return {
      1, static_cast<int>(assistant.query_heads(sliding)),
      static_cast<int>(geometry.heads), static_cast<int>(geometry.width),
      static_cast<int>(geometry.width),
      sliding ? PagedCachedAttentionVisibility::SlidingCausal
              : PagedCachedAttentionVisibility::FullCausal,
      sliding ? static_cast<int>(assistant.sliding_window()) : 0,
      1.0F, AttentionScoreTransform::None, 0.0F,
      std::min(256, reservation.config().tokens_per_page)};
}

namespace {

TensorHandle mapped_attention_tensor(
    const std::shared_ptr<VulkanRuntime> &runtime, TensorDesc desc) {
  const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eTransferDst |
                     vk::BufferUsageFlagBits::eTransferSrc;
  auto device_buffer = runtime->create_buffer(
      desc.byte_size, usage,
      vk::MemoryPropertyFlagBits::eHostVisible |
          vk::MemoryPropertyFlagBits::eHostCoherent);
  auto storage = TensorStorage::make_vulkan(
      runtime->place(), TensorMemoryKind::GpuHostVisible,
      std::move(device_buffer));
  return TensorHandle(std::move(desc), std::move(storage));
}

class AttentionCompletion final : public SingleGpuPagedAttentionCompletionRoute {
public:
  explicit AttentionCompletion(SingleGpuPagedAttentionCompletion expected)
      : expected_(expected) {}

  void deliver(const SingleGpuPagedAttentionCompletion &actual) noexcept override {
    if (delivered_ || actual.request != expected_.request ||
        actual.request_epoch != expected_.request_epoch ||
        actual.transaction != expected_.transaction ||
        actual.layer != expected_.layer || actual.operation != expected_.operation)
      process_fatal_invariant("Gemma 4 MTP device attention completion");
    delivered_ = true;
  }

private:
  SingleGpuPagedAttentionCompletion expected_;
  bool delivered_ = false;
};

} // namespace

Gemma4MtpVulkanAttentionReader::Gemma4MtpVulkanAttentionReader(
    SingleGpuCommittedPagedAttentionSpec spec, std::uint64_t request_epoch)
    : spec_(std::move(spec)), request_epoch_(request_epoch) {}

const VulkanRuntime &Gemma4MtpVulkanAttentionReader::runtime() const noexcept {
  return *spec_.reservation->runtime();
}

void Gemma4MtpVulkanAttentionReader::prepare_resident(
    const VulkanBufferSlice &query, const VulkanBufferSlice &output,
    SingleGpuPagedAttentionAuthority &authority) {
  const auto &config = spec_.config;
  const auto tensor = [&](const VulkanBufferSlice &slice, int width) {
    auto desc = TensorDesc::f32({1, config.query_head_count, width});
    if (slice.size_bytes != desc.byte_size)
      process_fatal_invariant("Gemma 4 MTP resident attention extent");
    auto storage = TensorStorage::make_vulkan(
        slice.place, TensorMemoryKind::GpuDeviceLocal, slice.buffer);
    return TensorHandle(std::move(desc), std::move(storage),
                        slice.offset_bytes, slice.size_bytes);
  };
  prepare(tensor(query, config.key_head_dim), tensor(output, config.value_head_dim),
          authority);
}

void Gemma4MtpVulkanAttentionReader::prepare(
    TensorHandle query, TensorHandle output,
    SingleGpuPagedAttentionAuthority &authority) {
  const auto request = spec_.reservation->config().request;
  const auto identity = SingleGpuPagedAttentionIdentity{++sequence_, request_epoch_, 0};
  auto route = std::make_shared<AttentionCompletion>(SingleGpuPagedAttentionCompletion{
      request, request_epoch_, 0, spec_.layer, identity.operation});
  auto operation = spec_;
  operation.queries = std::move(query);
  operation.output = std::move(output);
  authority.prepare(prepare_gpu_committed_paged_attention(
      std::move(operation), identity, std::move(route)));
}

void Gemma4MtpVulkanAttentionReader::attend(std::span<const float> query,
                                            std::span<float> context) {
  if (!spec_.queries.is_valid()) {
    const auto &runtime = spec_.reservation->runtime();
    const auto &config = spec_.config;
    spec_.queries = mapped_attention_tensor(runtime,
        TensorDesc::f32({1, config.query_head_count, config.key_head_dim}));
    spec_.output = mapped_attention_tensor(runtime,
        TensorDesc::f32({1, config.query_head_count, config.value_head_dim}));
  }
  if (query.size_bytes() != spec_.queries.desc().byte_size ||
      context.size_bytes() != spec_.output.desc().byte_size)
    process_fatal_invariant("Gemma 4 MTP device attention extent");
  spec_.queries.storage()->vulkan_buffer().upload(query.data(), query.size_bytes());
  const bool trace = execution_diagnostic_kv_trace_enabled();
  if (trace)
    emit_diagnostic_printf(
        "MTP_KV_READ phase=prepare request=%llu epoch=%llu layer=%d runtime=%llu\n",
        static_cast<unsigned long long>(spec_.reservation->config().request.value),
        static_cast<unsigned long long>(request_epoch_), spec_.layer,
        static_cast<unsigned long long>(runtime().runtime_identity()));
  SingleGpuPagedAttentionAuthority authority;
  prepare(spec_.queries, spec_.output, authority);
  authority.submit();
  if (trace)
    emit_diagnostic_printf(
        "MTP_KV_READ phase=wait request=%llu layer=%d runtime=%llu\n",
        static_cast<unsigned long long>(spec_.reservation->config().request.value),
        spec_.layer, static_cast<unsigned long long>(runtime().runtime_identity()));
  authority.complete();
  spec_.output.storage()->vulkan_buffer().download(context.data(), context.size_bytes());
  if (trace)
    emit_diagnostic_printf("MTP_KV_READ phase=complete request=%llu layer=%d\n",
        static_cast<unsigned long long>(spec_.reservation->config().request.value),
        spec_.layer);
}

} // namespace vulformer
