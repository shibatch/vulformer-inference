#include "execution/architectures/diffusion_gemma/diffusion_gemma_vulkan.hpp"

#include "execution/architectures/paged_transformer/common/dense_transformer_forward.hpp"
#include "execution/architectures/paged_transformer/common/dense_transformer_semantic_plan.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_execution_profile.hpp"
#include "execution/vulkan_provider/float32_vulkan_dispatch_batch.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "kv/request_paged_kv_state.hpp"
#include "shaders/float32_weighted_embedding.spv.hpp"

#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vulformer::diffusion_gemma {

namespace {

using float32_vulkan::device_tensor;
using float32_vulkan::slice;

PhysicalGemmWeightFormat weight_format(const TensorHandle &tensor) {
  return tensor.desc().dtype == TensorDType::UInt32
             ? PhysicalGemmWeightFormat::RetainedBf16
             : PhysicalGemmWeightFormat::Float32;
}

TensorHandle retained_weight(const std::shared_ptr<VulkanRuntime> &runtime,
                             const TransformerWeightParameter &weight) {
  if (const auto *f32 = weight.float32_binding_if())
    return float32_vulkan::upload(runtime, f32->tensor(), f32->tensor().desc());
  const auto &source = weight.bf16_binding();
  const auto bytes = source.payload_bytes();
  auto result = device_tensor(
      runtime, TensorDesc::u32({static_cast<std::int64_t>((bytes + 3) / 4)}));
  const auto allocation = slice(result);
  if (bytes % sizeof(std::uint32_t) == 0) {
    allocation.buffer.upload(source.payload_data(), bytes,
                             allocation.offset_bytes);
  } else {
    // Packed readers address a complete final word even for an odd extent.
    std::vector<std::uint8_t> padded(allocation.size_bytes);
    std::copy_n(source.payload_data(), bytes, padded.begin());
    allocation.buffer.upload(padded.data(), padded.size(),
                             allocation.offset_bytes);
  }
  return result;
}

class ConditioningCommands final : public float32_vulkan::DispatchBatch {
public:
  using DispatchBatch::DispatchBatch;

  void gather(const TensorHandle &tokens, const TensorHandle &embedding,
              const TensorHandle &output, std::span<const std::uint32_t> ids,
              std::size_t vocabulary, float scale) {
    const SingleGpuFloat32TokenEmbeddingGatherSpec spec{
        .token_ids = slice(tokens),
        .embedding = slice(embedding),
        .output = slice(output),
        .rows = ids.size(),
        .vocabulary_size = vocabulary,
        .hidden_width = static_cast<std::size_t>(output.desc().shape[1]),
        .authenticated_token_ids = ids,
        .correlation = dispatch_correlation(),
        .embedding_format = weight_format(embedding),
        .output_scale = scale};
    const auto frame = next_frame();
    append(prepare_single_gpu_float32_token_embedding_gather(spec, &frame));
  }

  void weighted_embedding(const TensorHandle &probabilities,
                          const TensorHandle &embedding,
                          const TensorHandle &output, float scale) {
    struct Push {
      std::uint32_t width;
      std::uint32_t vocabulary;
      std::uint32_t retained_bf16;
      std::uint32_t reserved;
      std::uint64_t argument_address = 0;
    };
    using float32_vulkan::shader_dimension;
    constexpr std::uint32_t local_columns = 32;
    const auto width = shader_dimension(output.desc().shape[1]);
    const auto vocabulary = shader_dimension(probabilities.desc().shape[1]);
    (void)shader_dimension(
        checked_mul(static_cast<std::size_t>(width), vocabulary));
    const std::array parameters{std::bit_cast<std::uint32_t>(scale)};
    shader(
        Push{width, vocabulary,
             weight_format(embedding) == PhysicalGemmWeightFormat::RetainedBf16,
             0},
        k_float32_weighted_embedding_spv,
        VulkanKernelId::Float32WeightedEmbedding,
        {1 + (width - 1) / local_columns,
         shader_dimension(output.desc().shape[0]), 1},
        std::array{slice(probabilities), slice(embedding), slice(output)},
        parameters);
  }

  void rms(const TensorHandle &input, const TensorHandle &weight,
           const TensorHandle &output, float epsilon) {
    const auto &shape = input.desc().shape;
    const SingleGpuFloat32RmsNormSpec spec{
        .input = slice(input),
        .weight = slice(weight),
        .output = slice(output),
        .packed_rows = static_cast<std::size_t>(shape[0]),
        .width = static_cast<std::size_t>(shape[1]),
        .epsilon = epsilon,
        .correlation = dispatch_correlation()};
    const auto frame = next_frame();
    append(prepare_single_gpu_float32_rmsnorm(spec, &frame));
  }

  void linear(const TensorHandle &input, const TensorHandle &weight,
              const TensorHandle &output) {
    const auto width = static_cast<std::size_t>(output.desc().shape[1]);
    const SingleGpuFloat32GemmSpec spec{
        .input = slice(input),
        .weight = slice(weight),
        .output = slice(output),
        .packed_rows = static_cast<std::size_t>(input.desc().shape[0]),
        .k = static_cast<std::size_t>(input.desc().shape[1]),
        .n = width,
        .n_end = width,
        .correlation = dispatch_correlation(),
        .weight_format = weight_format(weight)};
    const auto frame = next_frame();
    append(prepare_single_gpu_float32_gemm(spec, &frame));
  }

  void gelu_product(const TensorHandle &gate, const TensorHandle &up,
                    const TensorHandle &output) {
    const SingleGpuFloat32GeluMultiplySpec spec{
        .gate = slice(gate),
        .up = slice(up),
        .output = slice(output),
        .element_count = output.desc().element_count,
        .correlation = dispatch_correlation()};
    const auto frame = next_frame();
    append(prepare_single_gpu_float32_gelu_multiply(spec, &frame));
  }
};

class VulkanCanvasConditioning final {
public:
  VulkanCanvasConditioning(const ModelPackage &model,
                           const std::shared_ptr<VulkanRuntime> &runtime,
                           TensorHandle embedding)
      : runtime_(runtime), embedding_(std::move(embedding)),
        pre_norm_(float32_vulkan::upload(
            runtime, model.self_conditioning.pre_norm.tensor(),
            model.self_conditioning.pre_norm.tensor().desc())),
        gate_(retained_weight(runtime, model.self_conditioning.gate)),
        up_(retained_weight(runtime, model.self_conditioning.up)),
        down_(retained_weight(runtime, model.self_conditioning.down)),
        canvas_(model.canvas_length),
        hidden_(model.decoder->config().hidden_width),
        vocabulary_(model.decoder->config().vocabulary_size),
        intermediate_(model.self_conditioning.gate.logical_n()),
        epsilon_(model.decoder->config().rms_norm_epsilon),
        scale_(model.decoder->config().embedding_scale) {
    ones_ = device_tensor(
        runtime_, TensorDesc::f32({static_cast<std::int64_t>(hidden_)}));
    const std::vector<float> ones(hidden_, 1.0f);
    const auto destination = slice(ones_);
    destination.buffer.upload(ones.data(), ones.size() * sizeof(float),
                              destination.offset_bytes);
  }

  TensorHandle prepare(std::span<const std::int64_t> tokens,
                       std::span<const float> previous,
                       ModelExecutionRequestId request) {
    if (tokens.size() != canvas_ ||
        (!previous.empty() && (previous.size() % vocabulary_ ||
                               previous.size() / vocabulary_ != canvas_)))
      throw std::invalid_argument(
          "DiffusionGemma conditioning shape differs from the canvas");
    std::vector<std::uint32_t> ids;
    ids.reserve(tokens.size());
    for (const auto token : tokens) {
      if (token < 0 || static_cast<std::uint64_t>(token) >= vocabulary_)
        throw std::invalid_argument(
            "DiffusionGemma canvas token is outside the vocabulary");
      ids.push_back(static_cast<std::uint32_t>(token));
    }
    const auto token_rows = device_tensor(
        runtime_, TensorDesc::u32({static_cast<std::int64_t>(canvas_)}));
    const auto token_range = slice(token_rows);
    token_range.buffer.upload(ids.data(), token_range.size_bytes,
                              token_range.offset_bytes);
    const auto rows = [&](std::size_t width) {
      return device_tensor(runtime_,
                           TensorDesc::f32({static_cast<std::int64_t>(canvas_),
                                            static_cast<std::int64_t>(width)}));
    };
    constexpr std::size_t base_canvas_operations = 2;
    constexpr std::size_t feedback_operations = 7;
    ConditioningCommands program(
        runtime_,
        base_canvas_operations + (previous.empty() ? 0 : feedback_operations));
    program.set_unit({request, 0});
    auto combined = rows(hidden_);
    auto normalized = rows(hidden_);
    program.gather(token_rows, embedding_, combined, ids, vocabulary_, scale_);
    if (!previous.empty()) {
      const auto probability = rows(vocabulary_);
      const auto probability_range = slice(probability);
      probability_range.buffer.upload(previous.data(), previous.size_bytes(),
                                      probability_range.offset_bytes);
      const auto soft = rows(hidden_);
      const auto input = rows(hidden_);
      const auto gate = rows(intermediate_);
      const auto up = rows(intermediate_);
      const auto intermediate = rows(intermediate_);
      const auto contribution = rows(hidden_);
      const auto sum = rows(hidden_);
      program.weighted_embedding(probability, embedding_, soft, scale_);
      program.rms(soft, pre_norm_, input, epsilon_);
      program.linear(input, gate_, gate);
      program.linear(input, up_, up);
      program.gelu_product(gate, up, intermediate);
      program.linear(intermediate, down_, contribution);
      program.add(combined, contribution, sum);
      combined = sum;
    }
    program.rms(combined, ones_, normalized, epsilon_);
    program.submit();
    program.complete();
    return normalized;
  }

private:
  std::shared_ptr<VulkanRuntime> runtime_;
  TensorHandle embedding_;
  TensorHandle pre_norm_;
  TensorHandle gate_;
  TensorHandle up_;
  TensorHandle down_;
  TensorHandle ones_;
  std::size_t canvas_;
  std::size_t hidden_;
  std::size_t vocabulary_;
  std::size_t intermediate_;
  float epsilon_;
  float scale_;
};

} // namespace

class VulkanDenoiser::Impl {
public:
  Impl(ModelPackage package, std::shared_ptr<VulkanRuntime> device,
       ComputationMode computation_mode)
      : model(std::move(package)), mode(computation_mode) {
    if (!model.decoder || !model.canvas_length || !device)
      throw std::invalid_argument("Invalid Vulkan DiffusionGemma model");
    const auto &decoder = *model.decoder;
    std::vector<TransformerLayerParameters> layers;
    layers.reserve(decoder.config().layer_count);
    for (std::size_t index = 0; index < decoder.config().layer_count; ++index)
      layers.push_back(decoder.layer(index));
    const auto profile =
        std::make_shared<const TransformerVulkanExecutionProfile>(
            decoder.model_instance(), decoder.config(), decoder.global(),
            std::move(layers), model.decoder, nullptr,
            decoder.packed_expert_authority());
    auto limits =
        plan_transformer_vulkan_backend(*profile, 1, model.canvas_length);
    backend = std::make_unique<TransformerVulkanBackend>(
        profile, std::move(limits), 0, std::move(device), mode);

    conditioning = std::make_unique<VulkanCanvasConditioning>(
        model, backend->selected_runtime(), backend->static_token_embedding());

    // There is one device layer in flight and one continuation owner.
    // The shared CPU runtime only settles device completions for this path.
    constexpr std::size_t concurrent_device_groups = 1;
    runtime = std::make_shared<CpuAsyncExecutionRuntime>(
        CpuAsyncExecutionRuntimeConfig{
            .worker_count = concurrent_device_groups,
            .max_admitted_groups = concurrent_device_groups,
            .external_queue_capacity = concurrent_device_groups,
            .internal_queue_capacity = concurrent_device_groups,
            .completion_mailbox_capacity = concurrent_device_groups,
            .internal_burst_limit = concurrent_device_groups,
            .max_producers = concurrent_device_groups});
  }

  ~Impl() { backend->release_runnable_sources(); }

  ModelPackage model;
  ComputationMode mode;
  std::shared_ptr<CpuAsyncExecutionRuntime> runtime;
  std::unique_ptr<TransformerVulkanBackend> backend;
  std::unique_ptr<VulkanCanvasConditioning> conditioning;
  std::atomic<std::uint64_t> next_group{1};
};

VulkanDenoiser::VulkanDenoiser(ModelPackage package,
                               std::shared_ptr<VulkanRuntime> device,
                               ComputationMode mode)
    : impl_(std::make_unique<Impl>(std::move(package), std::move(device),
                                   mode)) {}
VulkanDenoiser::~VulkanDenoiser() = default;

TensorHandle
VulkanDenoiser::forward(std::shared_ptr<RequestPagedKvState> prefix,
                        std::shared_ptr<VulkanKvRequestReservation> reservation,
                        std::span<const std::int64_t> tokens,
                        std::span<const float> previous_probabilities,
                        std::stop_token cancellation) {
  auto &gpu = *impl_;
  if (cancellation.stop_requested())
    return {};
  if (!prefix || !reservation ||
      reservation->runtime() != gpu.backend->selected_runtime())
    throw std::invalid_argument(
        "Vulkan DiffusionGemma prefix does not belong to the device");
  const auto selected = gpu.model.decoder;
  const auto id = ModelExecutionRequestId(prefix->execution_request().value);
  auto embeddings =
      gpu.conditioning->prepare(tokens, previous_probabilities, id);
  DenseTransformerStepPlan plan(
      selected, std::move(prefix), id, {tokens.begin(), tokens.end()},
      std::move(reservation), false, {}, {}, {},
      DenseTransformerOutputDemand::FullLogits, {}, {},
      DenseTransformerStepProgression::Committed, nullptr, nullptr, gpu.mode,
      {}, {}, std::move(embeddings));
  PhysicalGemmReadyBuckets ready;
  DenseTransformerPhysicalExecutionContext physical{
      ready,
      nullptr,
      static_cast<std::uint64_t>(
          reinterpret_cast<std::uintptr_t>(selected.get())),
      1,
      tokens.size(),
      1,
      gpu.backend.get(),
      gpu.runtime};
  return execute_dense_transformer_forward(
      *selected, plan, id, nullptr, gpu.next_group, physical, cancellation);
}

} // namespace vulformer::diffusion_gemma
