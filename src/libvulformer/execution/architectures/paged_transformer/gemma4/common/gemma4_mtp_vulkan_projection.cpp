#include "gemma4_mtp_vulkan_projection.hpp"
#include "gemma4_mtp_vulkan_reader.hpp"

#include "core/development_result.hpp"
#include "core/diagnostic_record.hpp"
#include "core/process_fatal.hpp"
#include "execution/architectures/paged_transformer/common/transformer_vulkan_backend.hpp"
#include "execution/cpu_provider/cpu_activation_storage.hpp"
#include "execution/diagnostic_timing/execution_diagnostic_timing.hpp"
#include "execution/vulkan_provider/single_gpu_committed_q10_attention.hpp"
#include "execution/vulkan_provider/vulkan_kv_request_reservation.hpp"
#include "model_utils.hpp"
#include "tensor_slice_lowering.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace vulformer {
namespace {

constexpr auto weight_usage = vk::BufferUsageFlagBits::eStorageBuffer |
                              vk::BufferUsageFlagBits::eTransferDst;
constexpr vk::BufferUsageFlags scratch_usage = vk::BufferUsageFlagBits::eStorageBuffer;
constexpr auto input_usage = scratch_usage | vk::BufferUsageFlagBits::eTransferDst;
constexpr auto intermediate_usage = scratch_usage | vk::BufferUsageFlagBits::eTransferSrc;
constexpr auto proposal_usage = intermediate_usage | vk::BufferUsageFlagBits::eTransferDst;
constexpr auto scratch_properties = vk::MemoryPropertyFlagBits::eHostVisible |
                                    vk::MemoryPropertyFlagBits::eHostCoherent;
constexpr auto local_properties = vk::MemoryPropertyFlagBits::eDeviceLocal;
constexpr auto argument_bytes = std::max({
    RetainedSingleGpuFloat32Program::gemm_argument_bytes,
    RetainedSingleGpuFloat32Program::binary_argument_bytes,
    SingleGpuFloat32RmsNormSpec::argument_bytes,
    SingleGpuFloat32CompiledRopeSpec::argument_bytes});
constexpr std::size_t feed_forward_dispatches = 4;
// Normalize and add the attention result, execute the four FFN stages,
// normalize/add/scale their result, and optionally normalize the final output.
constexpr std::size_t resident_tail_dispatches = 2 + feed_forward_dispatches + 3 + 1;
constexpr std::size_t feed_forward_intermediates = 3;
constexpr std::size_t forward_intermediates = feed_forward_intermediates + 3;
constexpr std::size_t rotary_position_stride = 4;

using MtpClock = std::chrono::steady_clock;

long long mtp_elapsed_ns(MtpClock::time_point begin, MtpClock::time_point end) {
  return static_cast<long long>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}

MtpClock::time_point mtp_diagnostic_now(bool enabled) {
  return enabled ? MtpClock::now() : MtpClock::time_point{};
}


std::size_t rotary_control_bytes(std::size_t rows) {
  return checked::try_multiply(rows, rotary_position_stride * sizeof(std::uint32_t)).value();
}

std::size_t attention_control_bytes(std::size_t rows, bool packed_q10) {
  return checked_add(rotary_control_bytes(rows),
      packed_q10 ? gpu_committed_q10_attention_parameter_bytes(rows) : 0);
}

struct ProjectionPlan {
  std::vector<Gemma4MtpMatrix> matrices;
  std::vector<Gemma4MtpFeedForward> feed_forward;
  std::vector<std::span<const float>> auxiliary_weights;
  std::size_t input_bytes = 0;
  std::size_t output_bytes = 0;
  std::size_t frame_stride = 0;
  std::size_t intermediate_stride = 0;
  std::size_t intermediate_row_bytes = 0;
  std::size_t attention_scratch_row_bytes = 0;
  std::size_t workspace_rows = 0;
  std::size_t maximum_draft_depth = 0;
  std::uint64_t weight_device_bytes = 0;
  std::uint64_t scratch_device_bytes = 0;
  std::uint64_t staging_device_bytes = 0;
  std::uint32_t heap = 0;
};

ProjectionPlan plan_projections(const Gemma4MtpAssistant &assistant,
                                const VulkanRuntime &runtime,
                                std::size_t rows, std::size_t maximum_draft_depth,
                                bool q10_kv) {
  ProjectionPlan plan;
  plan.heap = runtime.selected_device_local_heap_index();
  plan.workspace_rows = rows;
  plan.maximum_draft_depth = maximum_draft_depth;
  plan.matrices = assistant.projection_matrices();
  plan.feed_forward = assistant.feed_forward_matrices();
  plan.auxiliary_weights = assistant.normalization_and_rotary_weights();
  const auto alignment = runtime.capability_snapshot().min_storage_buffer_offset_alignment;
  const auto aligned = [alignment](std::size_t bytes) {
    return checked::try_align_up(bytes, alignment).value();
  };
  const auto batch_bytes = [rows](std::size_t width) {
    const auto bytes = checked::try_multiply(rows, width * sizeof(float));
    if (!bytes)
      throw std::length_error("Gemma 4 MTP projection workspace byte count overflows");
    return bytes.value();
  };
  plan.frame_stride = aligned(argument_bytes);
  for (bool sliding : {true, false}) {
    const auto width = assistant.kv_geometry(sliding).width;
    const auto heads = assistant.query_heads(sliding);
    plan.intermediate_row_bytes = std::max(
        plan.intermediate_row_bytes, width * heads * sizeof(float));
    if (q10_kv && runtime.capability_snapshot().integer_dot) {
      const auto scratch = VulkanAttentionSplitScratchLayout::plan(
          kCommittedQ10AttentionMaxPartitions, 1, width * heads, heads,
          sizeof(float));
      plan.attention_scratch_row_bytes = std::max(
          plan.attention_scratch_row_bytes, scratch.total_bytes);
    }
  }
  const auto charge_weight = [&](std::size_t bytes) {
    const auto allocation =
        runtime.buffer_allocation_requirement(bytes, weight_usage, local_properties);
    if (allocation.heap_index != plan.heap)
      process_fatal_invariant("Gemma 4 MTP device weight allocation heap");
    plan.weight_device_bytes = checked_add(plan.weight_device_bytes, allocation.bytes);
    const auto staging = runtime.buffer_allocation_requirement(
        bytes, vk::BufferUsageFlagBits::eTransferSrc, scratch_properties);
    if (staging.heap_index == plan.heap)
      plan.staging_device_bytes = std::max(plan.staging_device_bytes, staging.bytes);
  };
  for (const auto &matrix : plan.matrices) {
    charge_weight(matrix.values.size_bytes() / 2);
    plan.input_bytes = std::max(plan.input_bytes, batch_bytes(matrix.columns));
    plan.output_bytes = std::max(plan.output_bytes, batch_bytes(matrix.rows));
  }
  for (const auto &layer : plan.feed_forward) {
    charge_weight(layer.gate.size_bytes() / 2);
    charge_weight(layer.up.size_bytes() / 2);
    charge_weight(layer.down.size_bytes() / 2);
    const auto width = layer.gate.size() / layer.hidden_width;
    plan.intermediate_row_bytes = std::max(plan.intermediate_row_bytes, width * sizeof(float));
  }
  for (const auto weight : plan.auxiliary_weights)
    charge_weight(weight.size_bytes());
  plan.intermediate_row_bytes = std::max(
      plan.intermediate_row_bytes,
      std::max(plan.matrices.front().rows, plan.matrices.front().columns) * sizeof(float));
  plan.intermediate_stride = aligned(batch_bytes(plan.intermediate_row_bytes / sizeof(float)));
  const auto intermediate = runtime.buffer_allocation_requirement(
      checked_add(forward_intermediates * plan.intermediate_stride,
                  checked::try_multiply(rows, plan.attention_scratch_row_bytes).value()),
      intermediate_usage, local_properties);
  if (intermediate.heap_index != plan.heap)
    process_fatal_invariant("Gemma 4 MTP device intermediate heap");
  plan.scratch_device_bytes = intermediate.bytes;
  plan.input_bytes = std::max(plan.input_bytes, batch_bytes(maximum_draft_depth));
  const auto proposals = runtime.buffer_allocation_requirement(
      batch_bytes(checked_add(maximum_draft_depth, std::size_t{1})),
      proposal_usage, local_properties);
  if (proposals.heap_index != plan.heap)
    process_fatal_invariant("Gemma 4 MTP device proposal heap");
  plan.scratch_device_bytes = checked_add(plan.scratch_device_bytes, proposals.bytes);
  for (const auto &[bytes, usage] : {
           std::pair{plan.input_bytes, input_usage},
           std::pair{plan.output_bytes, scratch_usage},
           std::pair{attention_control_bytes(rows, plan.attention_scratch_row_bytes != 0),
                     intermediate_usage},
           std::pair{resident_tail_dispatches * plan.frame_stride, scratch_usage}}) {
    const auto allocation = runtime.buffer_allocation_requirement(
        bytes, usage, scratch_properties);
    if (allocation.heap_index == plan.heap)
      plan.scratch_device_bytes = checked_add(plan.scratch_device_bytes, allocation.bytes);
  }
  return plan;
}

class VulkanProjections final : public Gemma4MtpProjectionExecutor {
public:
  VulkanProjections(std::shared_ptr<VulkanRuntime> runtime, ProjectionPlan plan,
                     VulkanFutureDeviceAllocationReservation reserved,
                     std::shared_ptr<TransformerVulkanBackend> embedding_backend)
      : runtime_(std::move(runtime)), frame_stride_(plan.frame_stride),
        intermediate_stride_(plan.intermediate_stride),
        workspace_rows_(plan.workspace_rows), input_row_bytes_(plan.input_bytes / workspace_rows_),
        output_row_bytes_(plan.output_bytes / workspace_rows_),
        intermediate_row_bytes_(plan.intermediate_row_bytes),
        maximum_draft_depth_(plan.maximum_draft_depth),
        attention_scratch_row_bytes_(plan.attention_scratch_row_bytes),
        embedding_backend_(std::move(embedding_backend)) {
    input_ = make_scratch(plan.input_bytes, input_usage, plan.heap, reserved);
    output_ = make_scratch(plan.output_bytes, scratch_usage, plan.heap, reserved);
    arguments_ = make_scratch(resident_tail_dispatches * frame_stride_, scratch_usage,
                              plan.heap, reserved);
    rotary_controls_ = make_scratch(attention_control_bytes(workspace_rows_,
        attention_scratch_row_bytes_ != 0), intermediate_usage, plan.heap, reserved);
    attention_scratch_offset_ = forward_intermediates * intermediate_stride_;
    intermediate_ = runtime_->create_reserved_buffer(
        checked_add(attention_scratch_offset_, attention_scratch_bytes(workspace_rows_)),
        intermediate_usage, local_properties, reserved);
    proposals_ = runtime_->create_reserved_buffer(
        workspace_rows_ * (maximum_draft_depth_ + 1) * sizeof(std::uint32_t),
        proposal_usage, local_properties, reserved);
    command_scratch_.reserve(resident_tail_dispatches);
    for (const auto &matrix : plan.matrices) {
      weights_.emplace(matrix.values.data(),
          upload_weights(matrix.values, matrix.columns, matrix.rows, reserved));
    }
    for (const auto weight : plan.auxiliary_weights) {
      auto buffer = runtime_->create_reserved_buffer(
          weight.size_bytes(), weight_usage, local_properties, reserved);
      buffer.upload(weight.data(), weight.size_bytes());
      auxiliary_weights_.emplace(weight.data(), slice(buffer, weight.size()));
    }
    for (const auto &layer : plan.feed_forward) {
      const auto hidden = layer.hidden_width;
      const auto width = layer.gate.size() / hidden;
      feed_forward_.emplace(layer.gate.data(), ResidentFeedForward{
          upload_weights(layer.gate, hidden, width, reserved),
          upload_weights(layer.up, hidden, width, reserved),
          upload_weights(layer.down, width, hidden, reserved), {}});
    }
  }

  VulkanProjections(const VulkanProjections &source, std::size_t rows,
                    const VulkanInitializedBufferPool::RetainedBackingSpec &backing,
                    VulkanInitializedBufferPool::Lease staging)
      : runtime_(source.runtime_), frame_stride_(source.frame_stride_),
        workspace_rows_(rows), input_row_bytes_(source.input_row_bytes_),
        output_row_bytes_(source.output_row_bytes_),
        intermediate_row_bytes_(source.intermediate_row_bytes_),
        maximum_draft_depth_(source.maximum_draft_depth_),
        attention_scratch_row_bytes_(source.attention_scratch_row_bytes_),
        input_(backing.buffer), output_(backing.buffer), arguments_(source.arguments_),
        intermediate_(backing.buffer), proposals_(backing.buffer),
        workspace_owner_(backing.owner),
        embedding_backend_(source.embedding_backend_),
        auxiliary_weights_(source.auxiliary_weights_),
        scratch_mutex_(source.scratch_mutex_) {
    const auto layout = workspace_layout(rows);
    if (!workspace_owner_ || backing.buffer.runtime() != runtime_ ||
        backing.size != layout.bytes || backing.offset % layout.alignment)
      process_fatal_invariant("Gemma 4 MTP slot workspace grant");
    input_offset_ = backing.offset;
    output_offset_ = checked_add(input_offset_, layout.input_bytes);
    intermediate_offset_ = checked_add(output_offset_, layout.output_bytes);
    proposals_offset_ = checked_add(intermediate_offset_, layout.all_intermediate);
    attention_scratch_offset_ = checked_add(proposals_offset_, layout.proposals_bytes);
    intermediate_stride_ = layout.intermediate_stride;
    const auto bytes = workspace_requirement(rows).staging_bytes;
    if (staging && staging.size() >= bytes && staging.buffer().runtime() == runtime_)
      staging_owner_ = TensorStorage::make_vulkan(
          runtime_->place(), TensorMemoryKind::GpuHostVisible, std::move(staging));
    else if (!staging && source.staging_owner_ && source.staging_owner_->capacity_bytes() >= bytes)
      staging_owner_ = source.staging_owner_;
    else
      process_fatal_invariant("Gemma 4 MTP slot workspace lacks funded staging");
    staging_ = staging_owner_->vulkan_buffer();
    staging_offset_ = staging_owner_->vulkan_base_offset_bytes();
    command_scratch_.reserve(resident_tail_dispatches);
    const auto share = [](const auto &matrix) -> ResidentMatrix {
      return {matrix.weights, matrix.rows, matrix.columns, {}};
    };
    for (const auto &[key, matrix] : source.weights_)
      weights_.emplace(key, share(matrix));
    for (const auto &[key, layer] : source.feed_forward_)
      feed_forward_.emplace(key, ResidentFeedForward{
          share(layer.gate), share(layer.up), share(layer.down), {}});
  }

  const VulkanRuntime &runtime() const noexcept { return *runtime_; }

  Gemma4MtpVulkanWorkspaceRequirement workspace_requirement(std::size_t rows) const {
    const auto layout = workspace_layout(rows);
    return {layout.bytes, layout.alignment,
            std::max({layout.input_bytes, layout.output_bytes, layout.proposals_bytes,
                      attention_control_bytes(rows, attention_scratch_row_bytes_ != 0)})};
  }

  void read_resident_seed(const TensorHandle &seed, std::span<float> hidden) override {
    const std::lock_guard access(*scratch_mutex_);
    if (seed.desc().element_count != hidden.size())
      process_fatal_invariant("Gemma 4 MTP target seed readback extent");
    if (seed.desc().dtype == TensorDType::Float32) {
      read_back(tensor_handle_to_vulkan_buffer_range(seed), hidden.data());
    } else {
      const auto target = slice(input_, hidden.size(), input_offset_);
      auto convert = convert_resident_seed(seed, target);
      run(convert);
      read_back(target, hidden.data());
    }
  }

  void bind_embedding(std::shared_ptr<TransformerVulkanBackend> backend) {
    if (!backend || backend->selected_runtime() != runtime_ || embedding_backend_)
      process_fatal_invariant("Gemma 4 MTP startup embedding owner");
    embedding_backend_ = std::move(backend);
  }

  bool propose_resident(const Gemma4MtpDeviceForward &weights,
                        std::span<const Gemma4MtpDraftMember> members,
                        std::size_t eligible_tokens) override {
    if (!embedding_backend_ || members.empty())
      return false;
    std::vector<std::size_t> order(members.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    // Each depth consumes a prefix of the previous depth's rows. Retain the
    // physical seed and token order while shorter members finish.
    std::stable_sort(order.begin(), order.end(), [&](auto left, auto right) {
      return members[left].proposals.size() > members[right].proposals.size();
    });
    std::vector<Gemma4MtpDraftRow> rows;
    rows.reserve(members.size());
    for (auto index : order) {
      const auto &member = members[index];
      if (member.proposals.empty())
        break;
      rows.push_back({{{}, member.seed.hidden, member.seed.position}, member.readers, {}, {}});
    }
    if (rows.empty())
      return true;
    const auto sliding = resident_readers(rows, true);
    const auto full = resident_readers(rows, false);
    if (sliding.empty() || full.empty())
      return false;
    const auto depth = members[order.front()].proposals.size();
    if (rows.size() > workspace_rows_ || depth > maximum_draft_depth_)
      process_fatal_invariant("Gemma 4 MTP resident recurrence capacity");
    const std::lock_guard access(*scratch_mutex_);
    const auto &pre = weights_.at(weights.pre_projection.data());
    const auto width = pre.columns / 2;
    std::vector<float> host_hidden;
    std::vector<SingleGpuFloat32DeviceCopy> seed_copies;
    std::vector<PreparedSingleGpuFloat32Dispatch> seed_conversions;
    std::vector<std::uint32_t> initial_tokens(rows.size());
    std::size_t resident_seed_rows = 0;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      const auto &seed = members[order[row]].seed;
      if (seed.token < 0 || static_cast<std::uint64_t>(seed.token) >= eligible_tokens)
        process_fatal_invariant("Gemma 4 MTP device recurrence seed token");
      initial_tokens[row] = static_cast<std::uint32_t>(seed.token);
      if (!seed.resident_hidden) {
        if (seed.hidden.size() != width)
          process_fatal_invariant("Gemma 4 MTP host seed width");
        if (host_hidden.empty())
          host_hidden.resize(rows.size() * width);
        std::ranges::copy(seed.hidden, host_hidden.begin() + row * width);
        continue;
      }
      const auto &hidden = *seed.resident_hidden;
      if (hidden.place() != runtime_->place() || !seed.hidden.empty() ||
          hidden.desc().element_count != width)
        process_fatal_invariant("Gemma 4 MTP device seed ownership");
      const auto target = slice(input_, width, input_offset_ + row * width * sizeof(float));
      if (hidden.desc().dtype == TensorDType::Float32)
        seed_copies.push_back({tensor_handle_to_vulkan_buffer_range(hidden), target});
      else
        seed_conversions.push_back(convert_resident_seed(hidden, target));
      ++resident_seed_rows;
    }
    if (!host_hidden.empty())
      upload_input(host_hidden, slice(input_, host_hidden.size(), input_offset_));
    if (!seed_copies.empty()) {
      auto copy = prepare_single_gpu_float32_copy_batch(seed_copies);
      copy.execute();
    }
    if (!seed_conversions.empty()) {
      std::vector<PreparedSingleGpuFloat32Dispatch *> operations;
      std::vector<vk::CommandBuffer> commands;
      operations.reserve(seed_conversions.size());
      commands.reserve(seed_conversions.size());
      for (auto &conversion : seed_conversions)
        operations.push_back(&conversion);
      PreparedSingleGpuFloat32Dispatch::submit_batch(operations, commands);
      PreparedSingleGpuFloat32Dispatch::complete_batch(operations);
    }
    const auto &mapped = staging_.is_valid() ? staging_ : rotary_controls_;
    const auto staged_tokens = slice(mapped, initial_tokens.size(), staging_offset_);
    std::size_t resident_token_rows = 0;
    for (auto index : std::span(order).first(rows.size()))
      resident_token_rows += members[index].seed.resident_token != nullptr;
    if (resident_token_rows < rows.size()) {
      VulkanBufferHostAccess access(mapped, staging_offset_, staged_tokens.size_bytes);
      std::memcpy(access.data(), initial_tokens.data(), staged_tokens.size_bytes);
    }
    auto token_input = resident_token_rows
        ? slice(proposals_, rows.size(),
                proposals_offset_ + workspace_rows_ * maximum_draft_depth_ * sizeof(std::uint32_t))
        : staged_tokens;
    std::vector<VulkanBufferSlice> target_packets(rows.size());
    std::vector<SingleGpuFloat32DeviceCopy> proposal_copies;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      const auto &member = members[order[row]];
      auto token = token_word(staged_tokens, row);
      if (member.seed.resident_token) {
        const auto &resident = *member.seed.resident_token;
        if (resident.place() != runtime_->place() ||
            resident.desc().dtype != TensorDType::UInt32 ||
            resident.desc().element_count != 1)
          process_fatal_invariant("Gemma 4 MTP resident feedback token ownership");
        token = tensor_handle_to_vulkan_buffer_range(resident);
      }
      if (resident_token_rows)
        proposal_copies.push_back({token, token_word(token_input, row)});
      if (member.resident_target_tokens) {
        const auto &packet = *member.resident_target_tokens;
        if (!packet.is_valid() || packet.place() != runtime_->place() ||
            packet.desc().dtype != TensorDType::UInt32 ||
            packet.desc().element_count != member.proposals.size() + 1)
          process_fatal_invariant("Gemma 4 MTP target token packet authority");
        target_packets[row] = tensor_handle_to_vulkan_buffer_range(packet);
        proposal_copies.push_back({token, token_word(target_packets[row], 0)});
      }
    }
    if (!proposal_copies.empty()) {
      auto copy = prepare_single_gpu_float32_copy_batch(proposal_copies);
      copy.execute();
      proposal_copies.clear();
    }
    std::vector<std::size_t> depth_rows;
    depth_rows.reserve(depth);
    std::size_t written = 0;
    auto active = rows.size();
    const bool trace_stages = execution_diagnostic_timing_enabled() ||
                              execution_diagnostic_kv_trace_enabled();
    const auto now = [trace_stages] {
      return mtp_diagnostic_now(trace_stages);
    };
    for (std::size_t step = 0; step < depth; ++step) {
      const auto start = now();
      const auto authenticated = step == 0 && !resident_token_rows
          ? std::span<const std::uint32_t>(initial_tokens) : std::span<const std::uint32_t>{};
      const auto input = gather_embedding_and_concatenate(
          token_input, authenticated, active, slice(input_, active * width, input_offset_), width);
      const auto embedded = now();
      const auto normalized = execute_resident_forward(
          weights, input, std::span(rows).first(active),
          std::span(sliding).first(active), std::span(full).first(active));
      const auto forwarded = now();
      auto continuing = active;
      while (continuing && members[order[continuing - 1]].proposals.size() == step + 1)
        --continuing;
      const auto next = slice(input_, continuing * width, input_offset_);
      const auto selected = slice(proposals_, active,
                                  proposals_offset_ + written * sizeof(std::uint32_t));
      select_draft_device(weights.vocabulary, weights.recurrence, normalized,
                          eligible_tokens, active, selected, continuing ? &next : nullptr);
      if (trace_stages) {
        emit_diagnostic_printf(
            "MTP_DRAFT_STAGES runtime=%llu rows=%zu step=%zu embedding_ns=%lld "
            "layers_ns=%lld head_and_selection_ns=%lld\n",
            static_cast<unsigned long long>(runtime_->runtime_identity()),
            active, step, mtp_elapsed_ns(start, embedded),
            mtp_elapsed_ns(embedded, forwarded), mtp_elapsed_ns(forwarded, now()));
      }
      for (std::size_t row = 0; row < active; ++row)
        if (target_packets[row].buffer.is_valid())
          proposal_copies.push_back({token_word(selected, row),
                                     token_word(target_packets[row], step + 1)});
      depth_rows.push_back(active);
      written += active;
      active = continuing;
      token_input = selected;
      token_input.size_bytes = active * sizeof(std::uint32_t);
    }
    if (!proposal_copies.empty()) {
      auto copy = prepare_single_gpu_float32_copy_batch(proposal_copies);
      copy.execute();
    }
    std::vector<std::uint32_t> ids(written);
    read_back(slice(proposals_, written, proposals_offset_), ids.data());
    std::size_t offset = 0;
    for (std::size_t step = 0; step < depth_rows.size(); ++step) {
      for (std::size_t row = 0; row < depth_rows[step]; ++row) {
        const auto token = ids[offset + row];
        if (token >= eligible_tokens)
          process_fatal_invariant("Gemma 4 MTP device recurrence produced an invalid token");
        members[order[row]].proposals[step] = token;
      }
      offset += depth_rows[step];
    }
    if (execution_diagnostic_timing_enabled() || execution_diagnostic_kv_trace_enabled())
      emit_diagnostic_printf(
          "MTP_DEVICE_RECURRENCE runtime=%llu members=%zu depth=%zu "
          "resident_seed_rows=%zu resident_token_rows=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()), rows.size(),
          depth, resident_seed_rows, resident_token_rows);
    return true;
  }

  bool forward_resident(const Gemma4MtpDeviceForward &weights,
                        std::span<const float> input,
                        std::span<const Gemma4MtpDraftRow> members,
                        std::size_t eligible_tokens, std::span<std::int64_t> tokens,
                        std::span<float> next_hidden) override {
    const auto sliding = resident_readers(members, true);
    const auto full = resident_readers(members, false);
    if (sliding.empty() || full.empty())
      return false;
    const std::lock_guard access(*scratch_mutex_);
    if (tokens.size() != members.size())
      process_fatal_invariant("Gemma 4 MTP resident forward member count");
    const auto input_view = slice(input_, input.size(), input_offset_);
    upload_input(input, input_view);
    const auto normalized = execute_resident_forward(weights, input_view, members, sliding, full);
    finish_draft_device(
        weights.vocabulary, weights.recurrence, normalized,
        eligible_tokens, tokens, next_hidden);
    return true;
  }

  void multiply(std::span<const float> weight,
                std::span<const float> input, std::span<float> output,
                std::size_t rows) override {
    // One ordered queue lane owns these three mapped ranges through the fence.
    // This runs on the planning worker and never holds the service coordinator.
    const bool trace = execution_diagnostic_kv_trace_enabled();
    if (trace)
      emit_diagnostic_printf("MTP_PROJECTION phase=claim runtime=%llu rows=%zu input=%zu output=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()), rows,
          input.size(), output.size());
    const std::lock_guard access(*scratch_mutex_);
    const auto matrix = weights_.find(weight.data());
    if (!rows || rows > workspace_rows_ || matrix == weights_.end() ||
        matrix->second.columns * rows != input.size() ||
        matrix->second.rows * rows != output.size())
      process_fatal_invariant("Gemma 4 MTP device projection extent");
    const auto input_view = slice(input_, input.size(), input_offset_);
    const auto output_view = slice(output_, output.size(), output_offset_);
    if (trace)
      emit_diagnostic_printf("MTP_PROJECTION phase=upload runtime=%llu rows=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()), rows);
    upload_input(input, input_view);
    auto projection = projection_program(matrix->second, input_view, output_view, rows, 0)
                          .bind_invocation(input_view, output_view, arguments());
    projection.submit();
    if (trace)
      emit_diagnostic_printf("MTP_PROJECTION phase=wait runtime=%llu rows=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()), rows);
    projection.complete();
    download_output(output);
    if (trace)
      emit_diagnostic_printf("MTP_PROJECTION phase=complete runtime=%llu rows=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()), rows);
  }

  void feed_forward(const Gemma4MtpFeedForward &weights,
                    std::span<const float> input, std::span<float> output,
                    std::size_t rows) override {
    const bool trace = execution_diagnostic_kv_trace_enabled();
    const auto trace_phase = [&](const char *phase) {
      if (trace)
        emit_diagnostic_printf("MTP_FEED_FORWARD phase=%s runtime=%llu rows=%zu\n",
            phase, static_cast<unsigned long long>(runtime_->runtime_identity()), rows);
    };
    trace_phase("claim");
    const std::lock_guard access(*scratch_mutex_);
    const auto found = feed_forward_.find(weights.gate.data());
    if (!rows || rows > workspace_rows_ || found == feed_forward_.end() ||
        found->second.gate.columns * rows != input.size() ||
        output.size() != input.size())
      process_fatal_invariant("Gemma 4 MTP feed-forward extent");
    const auto input_view = slice(input_, input.size(), input_offset_);
    const auto output_view = slice(output_, output.size(), output_offset_);
    trace_phase("upload");
    upload_input(input, input_view);
    trace_phase("prepare");
    auto stages = prepare_feed_forward(found->second, input_view, output_view, rows);
    std::array batch{&stages[0], &stages[1], &stages[2], &stages[3]};
    trace_phase("submit");
    PreparedSingleGpuFloat32Dispatch::submit_batch(batch, command_scratch_);
    trace_phase("wait");
    PreparedSingleGpuFloat32Dispatch::complete_batch(batch);
    trace_phase("readback");
    download_output(output);
    trace_phase("complete");
  }

  bool project_resident_attention(
      const Gemma4MtpAttentionProjection &weights, std::span<const float> normalized,
      std::span<const Gemma4MtpDraftRow> members,
      std::span<float> output) override {
    const auto readers = resident_readers(members, weights.sliding);
    if (readers.empty())
      return false;
    const std::lock_guard access(*scratch_mutex_);
    const auto input = slice(input_, normalized.size(), input_offset_);
    const auto projected = slice(output_, output.size(), output_offset_);
    upload_input(normalized, input);
    execute_resident_attention(weights, input, members, readers, projected);
    read_back(projected, output.data());
    return true;
  }

  void finish_draft(std::span<const float> vocabulary,
                    std::span<const float> recurrence,
                    std::span<const float> input, std::size_t eligible_tokens,
                    std::span<std::int64_t> tokens,
                    std::span<float> next_hidden) override {
    const std::lock_guard access(*scratch_mutex_);
    const auto input_view = slice(input_, input.size(), input_offset_);
    upload_input(input, input_view);
    finish_draft_device(vocabulary, recurrence, input_view, eligible_tokens, tokens, next_hidden);
  }

private:
  static VulkanBufferSlice token_word(VulkanBufferSlice tokens, std::size_t index) {
    if (index >= tokens.size_bytes / sizeof(std::uint32_t))
      process_fatal_invariant("Gemma 4 MTP token packet word");
    tokens.offset_bytes += index * sizeof(std::uint32_t);
    tokens.size_bytes = sizeof(std::uint32_t);
    return tokens;
  }

  PreparedSingleGpuFloat32Dispatch convert_resident_seed(
      const TensorHandle &seed, const VulkanBufferSlice &output) {
    const auto dtype = seed.desc().dtype;
    if (seed.place() != runtime_->place() ||
        (dtype != TensorDType::Float16 && dtype != TensorDType::BFloat16))
      process_fatal_invariant("Gemma 4 MTP device seed conversion");
    const auto capabilities = runtime_->capability_snapshot();
    const auto mode = ComputationMode::Performance;
    const auto from = select_vulkan_activation_storage(
        dtype == TensorDType::Float16 ? ActivationStorageMode::Float16
                                     : ActivationStorageMode::BFloat16,
        mode, capabilities);
    const auto to = select_vulkan_activation_storage(
        ActivationStorageMode::Float32, mode, capabilities);
    SingleGpuFloat32UnarySpec spec;
    spec.input = tensor_handle_to_vulkan_buffer_range(seed);
    spec.output = output;
    spec.element_count = seed.desc().element_count;
    spec.parameter = 1.0f;
    spec.activation = vulkan_activation_kernel_binding(from, to);
    return prepare_single_gpu_float32_unary(spec);
  }

  VulkanBufferSlice execute_resident_forward(
      const Gemma4MtpDeviceForward &weights, const VulkanBufferSlice &input_view,
      std::span<const Gemma4MtpDraftRow> members,
      std::span<Gemma4MtpVulkanAttentionReader *const> sliding,
      std::span<Gemma4MtpVulkanAttentionReader *const> full) {
    const auto rows = members.size();
    const auto width = weights.output_norm.size();
    auto &pre = weights_.at(weights.pre_projection.data());
    if (rows > workspace_rows_ || width != pre.rows ||
        input_view.size_bytes != rows * pre.columns * sizeof(float))
      process_fatal_invariant("Gemma 4 MTP resident forward extent");
    const bool trace_stages = execution_diagnostic_timing_enabled() ||
                              execution_diagnostic_kv_trace_enabled();
    const auto hidden = intermediate_slice(feed_forward_intermediates, rows * width);
    const auto normalized = intermediate_slice(feed_forward_intermediates + 1, rows * width);
    const auto branch = intermediate_slice(feed_forward_intermediates + 2, rows * width);
    if (weights.layers.empty())
      process_fatal_invariant("Gemma 4 MTP resident forward layers");
    auto project_input = projection_program(pre, input_view, hidden, rows, 5)
                             .bind_invocation(input_view, hidden, arguments(5));
    for (std::size_t index = 0; index < weights.layers.size(); ++index) {
      const auto &layer = weights.layers[index];
      auto input_norm = prepare_norm(layer.input_norm, hidden, normalized,
                                     rows, weights.epsilon, 4);
      const std::array leading{&project_input, &input_norm};
      execute_resident_attention(layer.attention, normalized, members,
                                 layer.attention.sliding ? sliding : full, branch,
                                 std::span(leading).subspan(index != 0));
      const auto prepare_tail_started = mtp_diagnostic_now(trace_stages);
      auto attention_norm = prepare_norm(layer.post_attention_norm, branch, branch,
                                          rows, weights.epsilon, 0);
      SingleGpuFloat32ResidualRmsNormSpec residual_norm;
      residual_norm.lhs = residual_norm.residual_output = hidden;
      residual_norm.rhs = branch;
      residual_norm.norm_output = normalized;
      residual_norm.weight = auxiliary_weights_.at(layer.ffn_norm.data());
      residual_norm.rows = rows;
      residual_norm.width = width;
      residual_norm.epsilon = weights.epsilon;
      const auto residual_frame = arguments(1);
      auto add_and_normalize = prepare_single_gpu_float32_residual_rmsnorm(
          residual_norm, &residual_frame);
      auto stages = prepare_feed_forward(feed_forward_.at(layer.feed_forward.gate.data()),
                                         normalized, branch, rows, 2);
      auto ffn_norm = prepare_norm(layer.post_ffn_norm, branch, branch,
                                   rows, weights.epsilon, 6);
      SingleGpuFloat32ResidualAddSpec residual;
      residual.lhs = residual.output = hidden;
      residual.rhs = branch;
      residual.packed_rows = rows;
      residual.width = width;
      const auto add_frame = arguments(7);
      auto add = prepare_single_gpu_float32_residual_add(residual, &add_frame);
      SingleGpuFloat32UnarySpec scale;
      scale.input = scale.output = hidden;
      scale.kind = SingleGpuFloat32UnaryKind::Scale;
      scale.parameter = layer.output_scale;
      scale.element_count = rows * width;
      const auto scale_frame = arguments(8);
      auto scale_output = prepare_single_gpu_float32_unary(scale, &scale_frame);
      const bool last_layer = index + 1 == weights.layers.size();
      std::optional<PreparedSingleGpuFloat32Dispatch> output_norm;
      if (last_layer)
        output_norm.emplace(prepare_norm(weights.output_norm, hidden, normalized,
                                         rows, weights.epsilon, 9));
      std::array<PreparedSingleGpuFloat32Dispatch *, resident_tail_dispatches> tail{
          &attention_norm, &add_and_normalize, &stages[0], &stages[1],
          &stages[2], &stages[3], &ffn_norm, &add, &scale_output,
          output_norm ? &*output_norm : nullptr};
      const auto tail_prepared = mtp_diagnostic_now(trace_stages);
      run_batch(std::span(tail).first(resident_tail_dispatches - !last_layer));
      if (trace_stages)
        emit_diagnostic_printf(
            "MTP_LAYER_TAIL rows=%zu layer=%zu prepare_ns=%lld submit_and_complete_ns=%lld\n",
            rows, index, mtp_elapsed_ns(prepare_tail_started, tail_prepared),
            mtp_elapsed_ns(tail_prepared, MtpClock::now()));
    }
    return normalized;
  }

  Gemma4MtpVulkanAttentionReader *resident_reader(
      Gemma4MtpAttentionReader &reader) const noexcept {
    auto *device_reader = dynamic_cast<Gemma4MtpVulkanAttentionReader *>(&reader);
    return device_reader && &device_reader->runtime() == runtime_.get()
        ? device_reader : nullptr;
  }

  VulkanBufferSlice gather_embedding_and_concatenate(
      const VulkanBufferSlice &token_ids, std::span<const std::uint32_t> ids,
      std::size_t rows, const VulkanBufferSlice &previous, std::size_t width) {
    if (!embedding_backend_)
      process_fatal_invariant("Gemma 4 MTP has no resident embedding owner");
    const auto embedded = slice(output_, rows * width, output_offset_);
    auto gather = embedding_backend_->prepare_assistant_embedding(token_ids, ids, embedded, rows);
    const auto concatenated = intermediate_slice(0, rows * 2 * width);
    SingleGpuFloat32UnarySpec copy;
    copy.input = embedded;
    copy.output = slice(intermediate_, (2 * rows - 1) * width,
                        concatenated.offset_bytes);
    copy.element_count = rows * width;
    copy.kind = SingleGpuFloat32UnaryKind::Scale;
    copy.parameter = 1.0F;
    copy.row_width = width;
    copy.output_row_stride_elements = 2 * width;
    auto combine_embedding = prepare_single_gpu_float32_unary(copy);
    copy.input = previous;
    copy.output.offset_bytes += width * sizeof(float);
    auto combine_hidden = prepare_single_gpu_float32_unary(copy);
    run(gather, combine_embedding, combine_hidden);
    return concatenated;
  }

  template <typename... Dispatch>
  void run(Dispatch &...stages) {
    std::array batch{&stages...};
    run_batch(batch);
  }

  void run_batch(std::span<PreparedSingleGpuFloat32Dispatch *> batch) {
    PreparedSingleGpuFloat32Dispatch::submit_batch(batch, command_scratch_);
    PreparedSingleGpuFloat32Dispatch::complete_batch(batch);
  }

  PreparedSingleGpuFloat32Dispatch prepare_norm(
      std::span<const float> weight, const VulkanBufferSlice &input,
      const VulkanBufferSlice &output, std::size_t rows,
      float epsilon, std::size_t frame) {
    SingleGpuFloat32RmsNormSpec norm;
    norm.input = input;
    norm.output = output;
    norm.weight = auxiliary_weights_.at(weight.data());
    norm.packed_rows = rows;
    norm.width = weight.size();
    norm.epsilon = epsilon;
    const auto arguments = this->arguments(frame);
    return prepare_single_gpu_float32_rmsnorm(norm, &arguments);
  }

  std::vector<Gemma4MtpVulkanAttentionReader *> resident_readers(
      std::span<const Gemma4MtpDraftRow> members, bool sliding) const {
    std::vector<Gemma4MtpVulkanAttentionReader *> readers;
    readers.reserve(members.size());
    for (const auto &member : members) {
      auto &reader = sliding ? member.readers.sliding : member.readers.full;
      auto *device_reader = resident_reader(reader);
      if (!device_reader)
        return {};
      readers.push_back(device_reader);
    }
    return readers;
  }

  void execute_resident_attention(
      const Gemma4MtpAttentionProjection &weights, const VulkanBufferSlice &input,
      std::span<const Gemma4MtpDraftRow> members,
      std::span<Gemma4MtpVulkanAttentionReader *const> resident,
      const VulkanBufferSlice &projected,
      std::span<PreparedSingleGpuFloat32Dispatch *const> leading = {}) {
    const auto rows = resident.size();
    const auto query_matrix = weights_.find(weights.query.data());
    const auto output_matrix = weights_.find(weights.output.data());
    const auto head_width = weights.query_norm.size();
    const auto width = head_width * weights.query_heads;
    if (!rows || rows > workspace_rows_ || !head_width ||
        weights.inverse_frequencies.size() != head_width / 2 ||
        query_matrix == weights_.end() || output_matrix == weights_.end() ||
        query_matrix->second.rows != width || output_matrix->second.columns != width ||
        input.size_bytes != rows * query_matrix->second.columns * sizeof(float) ||
        projected.size_bytes != rows * output_matrix->second.rows * sizeof(float))
      process_fatal_invariant("Gemma 4 MTP resident attention projection extent");
    const auto query = slice(output_, rows * width, output_offset_);
    const auto rotated = intermediate_slice(0, rows * width);
    const auto contexts = slice(input_, rows * width, input_offset_);
    const bool trace = execution_diagnostic_kv_trace_enabled();
    const bool trace_stages = trace || execution_diagnostic_timing_enabled();
    const auto start = mtp_diagnostic_now(trace_stages);
    if (trace)
      emit_diagnostic_printf("MTP_KV_READ phase=prepare_resident runtime=%llu rows=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()), rows);
    const auto &mapped = staging_.is_valid() ? staging_ : rotary_controls_;
    const auto positions = slice(mapped, rows * rotary_position_stride, staging_offset_);
    std::uint32_t last_position = 0;
    {
      VulkanBufferHostAccess access(mapped, staging_offset_, positions.size_bytes);
      auto *parameters = reinterpret_cast<std::uint32_t *>(access.data());
      for (std::size_t row = 0; row < rows; ++row) {
        const auto position = checked::try_narrow<std::uint32_t>(
            members[row].input.position).value();
        parameters[row * rotary_position_stride + 2] = position;
        last_position = std::max(last_position, position);
      }
    }
    auto project_query = projection_program(query_matrix->second, input, query, rows, 0)
                             .bind_invocation(input, query, arguments());
    auto normalize = prepare_norm(weights.query_norm, query, rotated,
                                  rows * weights.query_heads, weights.epsilon, 1);

    SingleGpuFloat32CompiledRopeSpec rope;
    rope.query = rope.query_output = rotated;
    // The common RoPE ABI still describes an inert single-head K operand.
    rope.key = rope.key_output = intermediate_slice(0, rows * head_width);
    rope.cosine = rope.sine = auxiliary_weights_.at(weights.inverse_frequencies.data());
    rope.parameters = positions;
    rope.rows = rows;
    rope.query_heads = weights.query_heads;
    rope.kv_heads = 1; // Unused when rotating only the query.
    rope.head_dimension = rope.rotary_dimension = head_width;
    rope.position_capacity = static_cast<std::size_t>(last_position) + 1;
    rope.parameter_stride = rotary_position_stride;
    rope.process_key = false;
    rope.use_inverse_frequencies = true;
    const auto rope_frame = arguments(2);
    auto rotate = prepare_single_gpu_float32_compiled_rope(rope, true, &rope_frame);
    const auto q_prepared = mtp_diagnostic_now(trace_stages);

    std::optional<SingleGpuCommittedQ10AttentionBatch> packed_attention;
    if (attention_scratch_row_bytes_) {
      std::vector<const SingleGpuCommittedPagedAttentionSpec *> specs;
      specs.reserve(rows);
      for (const auto *reader : resident)
        specs.push_back(&reader->committed_spec());
      packed_attention = prepare_gpu_committed_q10_attention_batch(
          specs, rotated, contexts,
          {runtime_->place(), mapped, staging_offset_ + rotary_control_bytes(workspace_rows_),
           gpu_committed_q10_attention_parameter_bytes(rows)},
          {runtime_->place(), intermediate_, attention_scratch_offset_,
           attention_scratch_bytes(workspace_rows_)});
    }
    std::unique_ptr<SingleGpuPagedAttentionAuthority[]> attention;
    if (!packed_attention) {
      if (resident.front()->committed_spec().reservation->config().block_format ==
          KvBlockFormat::Q10_32_F32)
        runtime_->report_feature_fallback(
            "gemma4_mtp_committed_q10_attention",
            runtime_->capability_snapshot().integer_dot
                ? "incompatible_committed_attention_geometry"
                : "integer_dot_unavailable",
            "committed_page_summary");
      attention = std::make_unique<SingleGpuPagedAttentionAuthority[]>(rows);
      for (std::size_t row = 0; row < rows; ++row) {
        const auto offset = row * width * sizeof(float);
        resident[row]->prepare_resident(
            slice(intermediate_, width, rotated.offset_bytes + offset),
            slice(input_, width, input_offset_ + offset),
            attention[row]);
      }
    }
    const auto attention_prepared = mtp_diagnostic_now(trace_stages);
    auto projection = projection_program(output_matrix->second, contexts, projected, rows, 3)
                          .bind_invocation(contexts, projected, arguments(3));
    std::array<PreparedSingleGpuFloat32Dispatch *, 8> dispatches{};
    if (leading.size() > 2)
      process_fatal_invariant("Gemma 4 MTP attention input composition");
    auto next = std::ranges::copy(leading, dispatches.begin()).out;
    *next++ = &project_query;
    *next++ = &normalize;
    *next++ = &rotate;
    const auto attention_submit_begin = mtp_diagnostic_now(trace_stages);
    auto q_submitted = attention_submit_begin;
    if (packed_attention) {
      for (auto &dispatch : std::span(packed_attention->dispatches).first(
               packed_attention->dispatch_count))
        *next++ = &dispatch;
      *next++ = &projection;
      const auto batch = std::span(dispatches.begin(), next);
      PreparedSingleGpuFloat32Dispatch::submit_batch(batch, command_scratch_);
    } else {
      PreparedSingleGpuFloat32Dispatch::submit_batch(
          std::span(dispatches.begin(), next), command_scratch_);
      q_submitted = mtp_diagnostic_now(trace_stages);
      for (std::size_t row = 0; row < rows; ++row)
        attention[row].submit();
    }
    const auto attention_submitted = mtp_diagnostic_now(trace_stages);
    std::array batch{&projection};
    if (!packed_attention)
      PreparedSingleGpuFloat32Dispatch::submit_batch(batch, command_scratch_);
    if (trace)
      emit_diagnostic_printf("MTP_KV_READ phase=wait_resident runtime=%llu rows=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()), rows);
    const auto wait_begin = mtp_diagnostic_now(trace_stages);
    if (packed_attention) {
      PreparedSingleGpuFloat32Dispatch::complete_batch(
          std::span(dispatches.begin(), next));
    } else {
      const auto completed = PreparedSingleGpuFloat32Dispatch::complete_batch(
          batch, /*return_queue_completion=*/true);
      PreparedSingleGpuFloat32Dispatch::complete_batch_covered(
          std::span(dispatches.begin(), next), completed);
      for (std::size_t row = 0; row < rows; ++row)
        attention[row].complete_covered(completed);
    }
    const auto complete = mtp_diagnostic_now(trace_stages);
    if (trace_stages)
      emit_diagnostic_printf(
          "MTP_LAYER_ATTENTION rows=%zu sliding=%d packed_q10_dispatches=%zu "
          "q_prepare_ns=%lld kv_prepare_ns=%lld q_submit_ns=%lld kv_submit_ns=%lld "
          "out_submit_ns=%lld packed_submit_ns=%lld wait_ns=%lld settle_ns=%lld\n",
          rows, weights.sliding, packed_attention ? packed_attention->dispatch_count : 0,
          mtp_elapsed_ns(start, q_prepared),
          mtp_elapsed_ns(q_prepared, attention_prepared),
          mtp_elapsed_ns(attention_submit_begin, q_submitted),
          packed_attention ? 0LL : mtp_elapsed_ns(q_submitted, attention_submitted),
          packed_attention ? 0LL : mtp_elapsed_ns(attention_submitted, wait_begin),
          packed_attention ? mtp_elapsed_ns(attention_submit_begin, attention_submitted) : 0LL,
          mtp_elapsed_ns(wait_begin, complete), mtp_elapsed_ns(complete, MtpClock::now()));
    if (trace)
      emit_diagnostic_printf("MTP_KV_READ phase=complete_resident runtime=%llu rows=%zu\n",
          static_cast<unsigned long long>(runtime_->runtime_identity()), rows);
  }


  void select_draft_device(std::span<const float> vocabulary,
                           std::span<const float> recurrence,
                           const VulkanBufferSlice &input_view, std::size_t eligible_tokens,
                           std::size_t rows, const VulkanBufferSlice &selected,
                           const VulkanBufferSlice *next_hidden) {
    const auto matrix = weights_.find(vocabulary.data());
    if (!rows || rows > workspace_rows_ || matrix == weights_.end() ||
        input_view.size_bytes != rows * matrix->second.columns * sizeof(float) ||
        selected.size_bytes != rows * sizeof(std::uint32_t) ||
        !eligible_tokens || eligible_tokens > matrix->second.rows)
      process_fatal_invariant("Gemma 4 MTP vocabulary projection extent");
    const auto logits = slice(output_, rows * matrix->second.rows, output_offset_);
    // Keep the common input until both of its consumers have run. The
    // recurrent projection can overwrite logits once argmax has read them.
    auto projection = projection_program(matrix->second, input_view, logits, rows, 0)
                          .bind_invocation(input_view, logits, arguments());
    SingleGpuFloat32ArgmaxSpec spec;
    spec.input = logits;
    spec.output = selected;
    spec.rows = rows;
    spec.width = matrix->second.rows;
    spec.finite_prefix_columns = eligible_tokens;
    auto select = prepare_single_gpu_float32_argmax(spec);
    if (!next_hidden) {
      std::array batch{&projection, &select};
      PreparedSingleGpuFloat32Dispatch::submit_batch(batch, command_scratch_);
      PreparedSingleGpuFloat32Dispatch::complete_batch(batch);
    } else {
      const auto recurrent = weights_.find(recurrence.data());
      if (recurrent == weights_.end() ||
          recurrent->second.columns != matrix->second.columns ||
          next_hidden->size_bytes % (recurrent->second.rows * sizeof(float)))
        process_fatal_invariant("Gemma 4 MTP recurrent projection extent");
      const auto continuing = next_hidden->size_bytes / (recurrent->second.rows * sizeof(float));
      if (!continuing || continuing > rows)
        process_fatal_invariant("Gemma 4 MTP recurrent projection rows");
      auto normalized_prefix = input_view;
      normalized_prefix.size_bytes = continuing * recurrent->second.columns * sizeof(float);
      auto project_hidden = projection_program(
          recurrent->second, normalized_prefix, *next_hidden, continuing, 1)
                                .bind_invocation(normalized_prefix, *next_hidden, arguments(1));
      std::array batch{&projection, &select, &project_hidden};
      PreparedSingleGpuFloat32Dispatch::submit_batch(batch, command_scratch_);
      PreparedSingleGpuFloat32Dispatch::complete_batch(batch);
    }
  }

  void finish_draft_device(std::span<const float> vocabulary,
                           std::span<const float> recurrence,
                           const VulkanBufferSlice &input_view, std::size_t eligible_tokens,
                           std::span<std::int64_t> tokens, std::span<float> next_hidden) {
    const auto rows = tokens.size();
    const auto selected = next_hidden.empty() ? slice(input_, rows, input_offset_)
                                              : intermediate_slice(0, rows);
    const auto hidden = slice(output_, next_hidden.size(), output_offset_);
    select_draft_device(vocabulary, recurrence, input_view, eligible_tokens,
                        rows, selected, next_hidden.empty() ? nullptr : &hidden);
    if (!next_hidden.empty())
      read_back(hidden, next_hidden.data());
    std::vector<std::uint32_t> ids(rows);
    read_back(selected, ids.data());
    for (std::size_t row = 0; row < rows; ++row) {
      if (ids[row] >= eligible_tokens)
        process_fatal_invariant("Gemma 4 MTP assistant has nonfinite logits");
      tokens[row] = ids[row];
    }
  }

  std::size_t attention_scratch_bytes(std::size_t rows) const {
    return checked::try_multiply(rows, attention_scratch_row_bytes_).value();
  }

  struct WorkspaceLayout {
    std::size_t input_bytes, output_bytes, intermediate_stride, all_intermediate;
    std::size_t proposals_bytes, bytes, alignment;
  };

  WorkspaceLayout workspace_layout(std::size_t rows) const {
    if (!rows)
      throw std::invalid_argument("Gemma 4 MTP slot workspace requires at least one row");
    const auto alignment = runtime_->capability_snapshot().min_storage_buffer_offset_alignment;
    const auto aligned = [&](std::size_t bytes) {
      return checked::try_align_up(checked::try_multiply(rows, bytes).value(),
                                   alignment).value();
    };
    const auto input = aligned(input_row_bytes_);
    const auto output = aligned(output_row_bytes_);
    const auto intermediate = aligned(intermediate_row_bytes_);
    const auto all_intermediate = checked::try_multiply(
        forward_intermediates, intermediate).value();
    const auto proposals = aligned(
        checked_add(maximum_draft_depth_, std::size_t{1}) * sizeof(std::uint32_t));
    return {input, output, intermediate, all_intermediate, proposals,
            checked_add(checked_add(input, output),
                        checked_add(checked_add(all_intermediate, proposals),
                                    aligned(attention_scratch_row_bytes_))), alignment};
  }

  void upload_input(std::span<const float> input, const VulkanBufferSlice &destination) {
    if (!staging_.is_valid()) {
      input_.upload(input.data(), input.size_bytes(), input_offset_);
      return;
    }
    staging_.upload(input.data(), input.size_bytes(), staging_offset_);
    const SingleGpuFloat32DeviceCopy copy{slice(staging_, input.size(), staging_offset_), destination};
    auto prepared = prepare_single_gpu_float32_copy_batch({&copy, 1});
    prepared.submit();
    prepared.complete();
  }

  void download_output(std::span<float> output) {
    read_back(slice(output_, output.size(), output_offset_), output.data());
  }

  void read_back(VulkanBufferSlice source, void *output) {
    if ((source.buffer.memory_properties() & scratch_properties) != scratch_properties) {
      // Retain only this copy's fence. A queue-wide idle wait here waits for
      // unrelated layer work while excluding its submission owner.
      const auto &mapped = staging_.is_valid() ? staging_ : input_;
      const auto destination = slice(mapped, source.size_bytes / sizeof(float), staging_offset_);
      const SingleGpuFloat32DeviceCopy copy{source, destination};
      auto transfer = prepare_single_gpu_float32_copy_batch({&copy, 1});
      transfer.submit();
      transfer.complete();
      source = destination;
    }
    VulkanBufferHostAccess access(source.buffer, source.offset_bytes, source.size_bytes);
    std::memcpy(output, access.data(), source.size_bytes);
  }

  VulkanBufferSlice slice(const VulkanDeviceBuffer &buffer,
                          std::size_t elements, std::size_t offset = 0) const {
    return {runtime_->place(), buffer, offset, elements * sizeof(float)};
  }

  VulkanBufferSlice intermediate_slice(std::size_t index, std::size_t width) const {
    return slice(intermediate_, width, intermediate_offset_ + index * intermediate_stride_);
  }

  VulkanBufferSlice arguments(std::size_t index = 0) const {
    return {runtime_->place(), arguments_, index * frame_stride_, argument_bytes};
  }

  struct ResidentMatrix {
    VulkanBufferSlice weights;
    std::size_t rows;
    std::size_t columns;
    std::map<std::pair<std::size_t, std::size_t>, RetainedSingleGpuFloat32Program> programs;
  };

  ResidentMatrix upload_weights(std::span<const float> values,
                                std::size_t columns, std::size_t rows,
                                VulkanFutureDeviceAllocationReservation &reserved) {
    const auto bytes = values.size_bytes() / 2;
    auto device = runtime_->create_reserved_buffer(
        bytes, weight_usage, local_properties, reserved);
    std::vector<std::uint16_t> compact(values.size());
    std::ranges::transform(values, compact.begin(), cpu_float32_to_bfloat16_rne);
    device.upload(compact.data(), bytes);
    return {{runtime_->place(), std::move(device), 0, bytes}, rows, columns, {}};
  }

  RetainedSingleGpuFloat32Program &projection_program(
      ResidentMatrix &matrix, const VulkanBufferSlice &input,
      const VulkanBufferSlice &output, std::size_t rows, std::size_t frame) {
    const auto key = std::pair{rows, frame};
    const auto existing = matrix.programs.find(key);
    if (existing != matrix.programs.end())
      return existing->second;
    SingleGpuFloat32GemmSpec spec;
    spec.input = input;
    spec.weight = matrix.weights;
    spec.output = output;
    spec.packed_rows = rows;
    spec.k = matrix.columns;
    spec.n = spec.n_end = matrix.rows;
    spec.weight_format = PhysicalGemmWeightFormat::RetainedBf16;
    spec.bf16_rows_per_group = rows > 4 ? 8 : rows > 2 ? 4 : 2;
    return matrix.programs.emplace(
        key, RetainedSingleGpuFloat32Program::prepare(spec, arguments(frame))).first->second;
  }

  VulkanDeviceBuffer make_scratch(std::size_t bytes, vk::BufferUsageFlags usage,
                                  std::uint32_t heap,
                                  VulkanFutureDeviceAllocationReservation &reserved) {
    const auto requirement =
        runtime_->buffer_allocation_requirement(bytes, usage, scratch_properties);
    return VulkanDeviceBuffer(runtime_, bytes, usage, scratch_properties, false,
                              VulkanBufferMappingMode::Persistent,
                              requirement.heap_index == heap ? &reserved : nullptr);
  }

  struct ResidentFeedForward {
    ResidentMatrix gate;
    ResidentMatrix up;
    ResidentMatrix down;
    std::map<std::pair<std::size_t, std::size_t>, RetainedSingleGpuFloat32Program> activation;
  };

  std::array<PreparedSingleGpuFloat32Dispatch, feed_forward_dispatches>
  prepare_feed_forward(ResidentFeedForward &layer,
                       const VulkanBufferSlice &input_view,
                       const VulkanBufferSlice &output_view,
                       std::size_t rows, std::size_t first_frame = 0) {
    const auto width = layer.gate.rows * rows;
    const auto gate = intermediate_slice(0, width);
    const auto up = intermediate_slice(1, width);
    const auto product = intermediate_slice(2, width);
    const auto key = std::pair{rows, first_frame};
    auto activation_program = layer.activation.find(key);
    if (activation_program == layer.activation.end()) {
      SingleGpuFloat32GeluMultiplySpec spec;
      spec.gate = gate;
      spec.up = up;
      spec.output = product;
      spec.element_count = width;
      activation_program = layer.activation.emplace(
          key, RetainedSingleGpuFloat32Program::prepare(
                   spec, SingleGpuFloat32GatedActivationKind::GeluMultiply,
                   arguments(first_frame + 2))).first;
    }
    const std::array activation{gate, product, up};
    auto dispatch_gate = projection_program(layer.gate, input_view, gate, rows, first_frame)
                             .bind_invocation(input_view, gate, arguments(first_frame));
    auto dispatch_up = projection_program(layer.up, input_view, up, rows, first_frame + 1)
                           .bind_invocation(input_view, up, arguments(first_frame + 1));
    auto dispatch_activation =
        activation_program->second.bind_invocation(activation, arguments(first_frame + 2));
    auto dispatch_down = projection_program(layer.down, product, output_view, rows, first_frame + 3)
                             .bind_invocation(product, output_view, arguments(first_frame + 3));
    return {std::move(dispatch_gate), std::move(dispatch_up),
            std::move(dispatch_activation), std::move(dispatch_down)};
  }

  std::shared_ptr<VulkanRuntime> runtime_;
  std::size_t frame_stride_;
  std::size_t intermediate_stride_ = 0;
  std::size_t workspace_rows_;
  std::size_t input_row_bytes_, output_row_bytes_, intermediate_row_bytes_, maximum_draft_depth_;
  std::size_t attention_scratch_row_bytes_ = 0;
  std::size_t input_offset_ = 0, output_offset_ = 0, intermediate_offset_ = 0,
              proposals_offset_ = 0, attention_scratch_offset_ = 0;
  std::shared_ptr<TensorStorage> staging_owner_;
  std::size_t staging_offset_ = 0;
  VulkanDeviceBuffer input_, output_, arguments_, intermediate_, proposals_, staging_,
                     rotary_controls_;
  std::shared_ptr<const void> workspace_owner_;
  std::shared_ptr<TransformerVulkanBackend> embedding_backend_;
  std::vector<vk::CommandBuffer> command_scratch_;
  std::map<const float *, ResidentMatrix> weights_;
  std::map<const float *, ResidentFeedForward> feed_forward_;
  std::map<const float *, VulkanBufferSlice> auxiliary_weights_;
  std::shared_ptr<std::mutex> scratch_mutex_ = std::make_shared<std::mutex>();
};

} // namespace

const VulkanRuntime &gemma4_mtp_projection_runtime(
    const Gemma4MtpProjectionExecutor &executor) {
  return dynamic_cast<const VulkanProjections &>(executor).runtime();
}

Gemma4MtpVulkanWorkspaceRequirement gemma4_mtp_projection_workspace_requirement(
    const Gemma4MtpProjectionExecutor &executor, std::size_t workspace_rows) {
  return dynamic_cast<const VulkanProjections &>(executor).workspace_requirement(workspace_rows);
}

std::shared_ptr<Gemma4MtpProjectionExecutor> bind_gemma4_mtp_projection_workspace(
    const Gemma4MtpProjectionExecutor &executor, std::size_t workspace_rows,
    const VulkanInitializedBufferPool::RetainedBackingSpec &backing,
    VulkanInitializedBufferPool::Lease staging) {
  return std::make_shared<VulkanProjections>(
      dynamic_cast<const VulkanProjections &>(executor), workspace_rows, backing, std::move(staging));
}

void bind_gemma4_mtp_projection_embedding(
    Gemma4MtpProjectionExecutor &executor,
    std::shared_ptr<TransformerVulkanBackend> embedding_backend) {
  dynamic_cast<VulkanProjections &>(executor).bind_embedding(std::move(embedding_backend));
}

Gemma4MtpVulkanProjectionAllocation prepare_gemma4_mtp_vulkan_projections(
    const Gemma4MtpAssistant &assistant,
    const std::shared_ptr<VulkanRuntime> &runtime,
    std::uint64_t available_device_bytes, std::size_t workspace_rows,
    std::shared_ptr<TransformerVulkanBackend> embedding_backend,
    std::size_t maximum_draft_depth, bool q10_kv) {
  if (!workspace_rows || !maximum_draft_depth)
    throw std::invalid_argument("Gemma 4 MTP projection workspace requires at least one row");
  if (runtime->physical_device().getProperties().deviceType == vk::PhysicalDeviceType::eCpu &&
      !VULFORMER_DEVELOPMENT_RESULT(additional_projection_device_allowed, false))
    return {};
  execution_startup_diagnostic("mtp", "projection-plan", "begin",
      runtime->place().device_id, runtime->runtime_identity());
  auto plan = plan_projections(assistant, *runtime, workspace_rows, maximum_draft_depth, q10_kv);
  execution_startup_diagnostic("mtp", "projection-plan", "end",
      runtime->place().device_id, runtime->runtime_identity());
  const auto weights_and_scratch = checked_add(plan.weight_device_bytes, plan.scratch_device_bytes);
  const auto peak = checked_add(plan.weight_device_bytes,
      checked_add(plan.scratch_device_bytes, plan.staging_device_bytes));
  if (execution_diagnostic_startup_logging_enabled())
    emit_diagnostic_printf(
        "MTP_STARTUP_BUDGET device=%d runtime=%llu weights=%llu scratch=%llu "
        "staging=%llu required_peak=%llu available=%llu fits=%d\n",
        runtime->place().device_id,
        static_cast<unsigned long long>(runtime->runtime_identity()),
        static_cast<unsigned long long>(plan.weight_device_bytes),
        static_cast<unsigned long long>(plan.scratch_device_bytes),
        static_cast<unsigned long long>(plan.staging_device_bytes),
        static_cast<unsigned long long>(peak),
        static_cast<unsigned long long>(available_device_bytes),
        peak <= available_device_bytes);
  if (peak > available_device_bytes) {
    execution_startup_diagnostic("mtp", "projection-budget", "insufficient",
        runtime->place().device_id, runtime->runtime_identity(), peak);
    return {};
  }
  execution_startup_diagnostic("mtp", "projection-reservation", "begin",
      runtime->place().device_id, runtime->runtime_identity(), weights_and_scratch);
  auto reserved = runtime->try_reserve_device_local_future_bytes(weights_and_scratch, plan.heap);
  execution_startup_diagnostic("mtp", "projection-reservation",
      reserved ? "end" : "insufficient", runtime->place().device_id,
      runtime->runtime_identity(), weights_and_scratch);
  if (!reserved)
    return {};
  return {std::make_shared<VulkanProjections>(runtime, std::move(plan),
                                             std::move(*reserved), std::move(embedding_backend)),
          weights_and_scratch};
}

} // namespace vulformer
