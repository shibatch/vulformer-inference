#include "transformer_decode_workspace_layout.hpp"
#include "core/checked/checked.hpp"
#include "execution/physical_operation/compiled_attention_parameter_layout.hpp"
#include "execution/physical_operation/vulkan_invocation_layout.hpp"
#include "execution/protocol/activation_storage_mapping.hpp"
#include "execution/vulkan_provider/quantized_vulkan_input_layout.hpp"
#include "execution/vulkan_provider/quantized_vulkan_physical_layout.hpp"
#include "transformer_converted_input_requirements.hpp"
#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <utility>

namespace vulformer {
// Resolve representable tensor extents before allocating any storage.
TensorDesc TransformerDecodeWorkspaceLayout::rows_desc(TensorDType type,
                                                       std::size_t rows,
                                                       std::size_t width) {
  const auto elements = checked::try_multiply(rows, width);
  if (!elements)
    throw std::overflow_error("decode workspace extent overflows");
  const auto extent = checked::try_narrow<std::int64_t>(elements.value());
  if (!extent)
    throw std::overflow_error("decode workspace shape overflows");
  if (!checked::try_multiply(elements.value(), tensor_dtype_size(type)))
    throw std::overflow_error("decode workspace byte extent overflows");
  return TensorDesc(type, {extent.value()});
}

// Every selected provider frame uses this descriptor-compatible stride.
// The operation supplies its ABI bytes; the row pool owns alignment/reuse.
std::size_t TransformerDecodeWorkspaceLayout::invocation_argument_stride_bytes(
    std::size_t bytes) {
  const auto stride =
      checked::try_align_up(bytes, kQuantizedVulkanResidentArenaAlignment);
  if (!stride)
    throw std::overflow_error("decode invocation argument stride overflows");
  return stride.value();
}

// Normalization publishes input, output and weight in its existing row slot.
std::size_t TransformerDecodeWorkspaceLayout::norm_argument_stride_bytes() {
  return invocation_argument_stride_bytes(
      VulkanInvocationFrameLayout::normalization_bytes);
}

// Final and layer matrices share selected scalar/packed provider ABI sizing.
std::size_t TransformerDecodeWorkspaceLayout::projection_argument_stride_bytes(
    const TransformerWeightParameter &weight) {
  return invocation_argument_stride_bytes(
      weight.is_packed()
          ? VulkanInvocationFrameLayout::quantized_projection_bytes
          : VulkanInvocationFrameLayout::gemm_bytes);
}

std::size_t TransformerDecodeWorkspaceLayout::grouped_conversion_bytes(
    const TransformerVulkanExecutionProfile &profile, std::size_t rows) {
  if (!profile.packed_expert_authority() ||
      profile.config().activation_storage != ActivationStorageMode::Float32 ||
      !profile.supports_cyclic_decode_workspace(1))
    return 0;
  const auto &config = profile.config();
  const auto choices = checked::try_multiply(rows, config.active_expert_count);
  if (!choices)
    throw std::overflow_error("grouped conversion rows overflow");
  return std::max(
      quantized_vulkan_int16_input_scratch_layout(rows, config.hidden_width)
          .bytes,
      quantized_vulkan_int16_input_scratch_layout(choices.value(),
                                                  config.intermediate_width)
          .bytes);
}

TransformerDecodeWorkspaceLayout::TransformerDecodeWorkspaceLayout(
    const TransformerVulkanExecutionProfile &profile, std::size_t rows,
    std::size_t maximum_rows_per_request,
    DenseTransformerOutputDemand output_demand,
    std::size_t embedding_request_slots, bool sampling_only_logits) {
  sampling_only_logits = sampling_only_logits &&
                         output_demand == DenseTransformerOutputDemand::FullLogits;
  if (!profile.supports_cyclic_decode_workspace(1))
    return;
  if (!rows || !maximum_rows_per_request || embedding_request_slots > rows)
    throw std::invalid_argument("decode workspace requires request rows");
  maximum_rows_per_request_ = maximum_rows_per_request;
  const auto token_rows = checked::try_multiply(rows, maximum_rows_per_request);
  if (!token_rows)
    throw std::overflow_error("decode workspace token rows overflow");
  const auto &config = profile.config();
  const auto graphs = checked::try_multiply(rows, generation_count);
  const auto settlement_per_row =
      config.layer_count ? config.layer_count - 1 : std::size_t{0};
  const auto settlement = checked::try_multiply(rows, settlement_per_row);
  if (!graphs || !settlement)
    throw std::overflow_error("decode workspace instance capacity overflows");
  request_capacity_ = rows;
  embedding_request_capacity_ =
      embedding_request_slots ? embedding_request_slots : rows;
  token_row_capacity_ = token_rows.value();
  graph_count_ = graphs.value();
  settlement_per_row_ = settlement_per_row;
  settlement_capacity_ = settlement.value();
  const auto activation = activation_tensor_dtype(config.activation_storage);
  // A transition workspace cannot receive a fresh request's token upload.
  // Only published request slots need their own cold embedding range. Its
  // row product fits the checked retained workspace extent above.
  const auto embedding_rows =
      embedding_request_capacity_ * maximum_rows_per_request;
  embedding_ = {rows_desc(activation, embedding_rows, config.hidden_width),
                TensorMemoryKind::GpuDeviceLocal,
                kQuantizedVulkanResidentArenaAlignment, "decode-embedding"};
  // Keep logical token IDs unchanged while declaring cold argument frames in
  // the same persistently mapped allocation. The request slot already protects
  // this backing until its predecessor is consumed. Planning and allocation
  // use this one canonical layout, not an uncharged spare tail.
  embedding_token_view_ = rows_desc(TensorDType::UInt32, embedding_rows, 1);
  TensorArenaLayout cold_embedding_layout;
  cold_embedding_layout.append(embedding_token_view_,
                               kQuantizedVulkanResidentArenaAlignment);
  cold_embedding_arguments_offset_ = cold_embedding_layout.append(
      rows_desc(TensorDType::UInt32, embedding_request_capacity_,
                norm_argument_stride_bytes() / sizeof(std::uint32_t)),
      kQuantizedVulkanResidentArenaAlignment);
  embedding_tokens_ = {
      rows_desc(TensorDType::UInt32,
                cold_embedding_layout.bytes() / sizeof(std::uint32_t), 1),
      TensorMemoryKind::GpuHostVisible, kQuantizedVulkanResidentArenaAlignment,
      "decode-embedding-tokens"};
  const auto add = [&](TensorDesc desc, const char *label,
                       TensorHandle &(*destination)(
                           TransformerDecodeWorkspace &),
                       TensorMemoryKind memory =
                           TensorMemoryKind::GpuDeviceLocal,
                       bool per_token_row = true) {
    if (per_token_row) {
      const auto shaped_width = desc.shape.size() == 2 ? desc.shape[1] : 0;
      desc =
          rows_desc(desc.dtype, maximum_rows_per_request, desc.element_count);
      if (shaped_width)
        desc.shape = {
            static_cast<std::int64_t>(desc.element_count / shaped_width),
            shaped_width};
    }
    // Reserve each request's share at descriptor-compatible alignment.
    // A cohort uses compact rows within its whole reserved interval, so
    // padding separates programs without changing shader row strides.
    const auto row_bytes = desc.byte_size / rows;
    const auto stride = checked::try_align_up(
        row_bytes, kQuantizedVulkanResidentArenaAlignment);
    if (!stride)
      throw std::overflow_error("decode reserved row alignment overflows");
    auto pool_desc = rows_desc(desc.dtype, rows,
                               stride.value() / tensor_dtype_size(desc.dtype));
    graph_resources_.push_back({std::move(desc),
                                {std::move(pool_desc), memory,
                                 kQuantizedVulkanResidentArenaAlignment, label},
                                stride.value(),
                                per_token_row,
                                destination});
  };
  add(rows_desc(activation, rows, config.residual_width()), "decode-hidden-0",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.hidden[0];
      });
  add(rows_desc(activation, rows, config.residual_width()), "decode-hidden-1",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.hidden[1];
      });
  add(rows_desc(activation, rows, config.hidden_width), "decode-projection",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.projection;
      });
  if (config.attention_query_gate)
    add(rows_desc(activation, rows, config.widest_query_weight()),
        "decode-fused-query",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.fused_query;
        });
  if (profile.global().lm_head.is_packed())
    add(rows_desc(activation, rows, config.hidden_width),
        "decode-packed-epilogue-input",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.packed_epilogue_input;
        },
        TensorMemoryKind::GpuDeviceLocal, !sampling_only_logits);
  if (const auto converted_input_bytes_per_row =
          conversion_row_bytes(profile, output_demand)) {
    if (converted_input_bytes_per_row % sizeof(std::uint32_t))
      throw std::invalid_argument("graph conversion row is not word aligned");
    add(rows_desc(TensorDType::UInt32, rows,
                  converted_input_bytes_per_row / sizeof(std::uint32_t)),
        "decode-packed-converted-input",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.packed_converted_input;
        });
  }
  add(rows_desc(activation, rows, config.residual_width()), "decode-attention",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.attention;
      });
  if (config.mla_attention) {
    const auto &mla = *config.mla_attention;
    add(rows_desc(activation, rows, mla.latent_query_width()),
        "decode-mla-query",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.mla_query;
        });
    add(rows_desc(activation, rows, mla.rotary_query_width()),
        "decode-mla-rotary-query",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.mla_rotary_query;
        });
    add(rows_desc(activation, rows, mla.projection().latent_width),
        "decode-mla-latent",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.mla_latent;
        });
    add(rows_desc(TensorDType::Float32, rows, mla.latent_query_width()),
        "decode-mla-context",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.mla_context;
        });
    if (mla.query_low_rank_width())
      add(rows_desc(activation, rows, mla.query_low_rank_width()),
          "decode-mla-query-ingress",
          [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
            return workspace.mla_query_ingress;
          });
  }
  if (config.has_routed_only_layers() &&
      !(profile.packed_expert_authority() &&
        activation != TensorDType::Float32)) {
    add(rows_desc(activation, rows, config.hidden_width),
        "decode-routed-output",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.routed_output;
        });
  }
  // Normalized hybrids retain their dense contribution here; direct shared
  // hybrids retain their common FFN input until both branches have consumed it.
  if (config.combines_dense_and_routed_experts())
    add(rows_desc(activation, rows, config.hidden_width),
        "decode-hybrid-dense-norm",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.hybrid_dense_norm;
        });
  if (profile.packed_expert_authority()) {
    // Weighted expert accumulation is F32 until norm/residual consumes it.
    // F32 programs already have a same-width dead hidden destination.
    if (activation != TensorDType::Float32)
      add(rows_desc(TensorDType::Float32, rows, config.hidden_width),
          "decode-expert-merged",
          [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
            return workspace.expert_merged;
          });
    const auto combined =
        checked::try_multiply(config.intermediate_width, std::size_t{2});
    const auto selected =
        combined ? checked::try_multiply(combined.value(),
                                         config.active_expert_count)
                 : checked::Result<std::size_t>::failure();
    const auto products = checked::try_multiply(config.intermediate_width,
                                                config.active_expert_count);
    const auto contributions =
        checked::try_multiply(config.hidden_width, config.active_expert_count);
    if (!selected || !products || !contributions)
      throw std::overflow_error("compiled routed workspace width overflows");
    add(rows_desc(TensorDType::UInt32, rows, config.active_expert_count),
        "decode-expert-route-ids",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.expert_route_ids;
        });
    add(rows_desc(TensorDType::Float32, rows, config.active_expert_count),
        "decode-expert-route-weights",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.expert_route_weights;
        });
    add(rows_desc(TensorDType::Float32, rows, config.expert_count),
        "decode-expert-route-logits",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.expert_route_logits;
        });
    add(rows_desc(activation, rows, selected.value()),
        "decode-expert-selected-input",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.expert_selected_input;
        });
    add(rows_desc(activation, rows, products.value()), "decode-expert-products",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.expert_products;
        });
    add(rows_desc(activation, rows, contributions.value()),
        "decode-expert-contributions",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.expert_contributions;
        });
    if (const auto converted = grouped_conversion_bytes(profile, 1))
      add(rows_desc(TensorDType::UInt32, rows,
                    converted / sizeof(std::uint32_t)),
          "decode-expert-converted-input",
          [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
            return workspace.expert_converted_input;
          });
  }
  const auto dense_width = config.widest_dense_feed_forward();
  // Dense gate values die after activation, before packed routing starts.
  // Their bank also holds the compact expert row map until both projections
  // finish. The shared resource inventory reserves the larger live consumer.
  const auto gate_or_map_width =
      profile.packed_expert_authority() &&
              config.activation_storage == ActivationStorageMode::Float32
          ? std::max(dense_width, quantized_vulkan_expert_row_map_layout(
                                      config.active_expert_count)
                                          .bytes /
                                      sizeof(float))
          : dense_width;
  if (gate_or_map_width) {
    add(rows_desc(activation, rows, gate_or_map_width),
        "decode-gate-or-expert-map",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.gate;
        });
  }
  if (dense_width) {
    add(rows_desc(activation, rows, dense_width), "decode-up",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.up;
        });
    add(rows_desc(activation, rows, dense_width), "decode-product",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.product;
        });
  }
  if (config.ple_enabled) {
    const auto ple_conditioning_width =
        checked::try_multiply(config.layer_count, config.ple_width);
    if (!ple_conditioning_width)
      throw std::overflow_error("decode PLE conditioning width overflows");
    add(rows_desc(activation, rows, ple_conditioning_width.value()),
        "decode-ple-conditioning",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.ple_conditioning;
        });
    const auto prelude_storage = config.ple_conditioning_final_store_only
                                     ? TensorDType::Float32
                                     : activation;
    if (config.ple_conditioning_final_store_only &&
        config.activation_storage != ActivationStorageMode::Float32) {
      add(rows_desc(TensorDType::Float32, rows, config.hidden_width),
          "decode-ple-unrounded-embedding",
          [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
            return workspace.ple_unrounded_embedding;
          });
      add(rows_desc(TensorDType::Float32, rows, ple_conditioning_width.value()),
          "decode-ple-unrounded-tokens",
          [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
            return workspace.ple_unrounded_tokens;
          });
    }
    add(rows_desc(prelude_storage, rows, config.ple_width),
        "decode-ple-prelude-input",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.ple_prelude_input;
        });
    add(rows_desc(prelude_storage, rows, config.ple_width),
        "decode-ple-prelude-output",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.ple_prelude_output;
        });
    add(rows_desc(activation, rows, config.ple_width), "decode-ple-gate",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.ple_gate;
        });
    add(rows_desc(activation, rows, config.ple_width), "decode-ple-product",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.ple_product;
        });
    add(rows_desc(activation, rows, config.hidden_width),
        "decode-ple-projected",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.ple_projected;
        });
    add(rows_desc(activation, rows, config.hidden_width),
        "decode-ple-post-norm",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.ple_post_norm;
        });
    add(rows_desc(activation, rows, config.hidden_width), "decode-ple-residual",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.ple_residual;
        });
  }
  if (output_demand == DenseTransformerOutputDemand::FullLogits)
    add(rows_desc(TensorDType::Float32, rows, config.vocabulary_size),
        "decode-logits",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.logits;
        }, TensorMemoryKind::GpuDeviceLocal, !sampling_only_logits);
  // Ragged prefill supplies one rotary position per token. Uniform compiled
  // programs use the same table with their existing per-request entries.
  // Keep the four changing words per row first, followed by one
  // twenty-four-word record per row and layer: K/V page strides,
  // encoded-candidate status, current query/output and MLA rotary-query
  // offsets, and candidate source offsets, KV bases, authorized token capacity,
  // split statistics and final offsets, and the attention sink offset.
  // Submitted layers may overlap, so none of these words may alias another
  // layer's record. LongRoPE adds one actual-step-end word per physical query
  // row in the same mapped backing, after all attention records. Ordinary
  // profiles add none.
  const auto parameter_width =
      CompiledAttentionParameterLayout::parameter_row_words(
          config.layer_count,
          config.rope_long_inverse_frequencies.empty() ? 0 : 1);
  if (!parameter_width)
    throw std::overflow_error("decode attention metadata overflows");
  auto parameter_desc =
      rows_desc(TensorDType::UInt32, rows, parameter_width.value());
  parameter_desc.shape = {static_cast<std::int64_t>(rows),
                          static_cast<std::int64_t>(parameter_width.value())};
  add(
      std::move(parameter_desc), "decode-compiled-parameters",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.compiled_parameters;
      },
      TensorMemoryKind::GpuHostVisible);
  // One aligned argument entry per useful token row also covers every
  // logical member (each has at least one row). Keeping it per-token avoids
  // changing the existing compact row lease into a per-request allocation.
  add(
      rows_desc(TensorDType::UInt32, rows,
                kQuantizedVulkanResidentArenaAlignment / sizeof(std::uint32_t)),
      "decode-ingress-arguments",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.ingress_arguments;
      },
      TensorMemoryKind::GpuHostVisible);
  // One program consumes one norm frame. Reserving an aligned frame per row
  // also covers every independent singleton in this existing compact pool.
  const auto norm_argument_stride = norm_argument_stride_bytes();
  // Whole-token embedding and selected PLE gathers coexist in one recorded
  // prefix. Separate aligned frames follow the same compact row lease as the
  // data, including independently live singleton programs. Shape preserves
  // the selected role count for checked access without another layout owner.
  const auto embedding_frames =
      std::size_t{1} + static_cast<std::size_t>(config.ple_enabled) +
      static_cast<std::size_t>(
          config.ple_enabled && config.ple_conditioning_final_store_only &&
          config.activation_storage != ActivationStorageMode::Float32);
  const auto embedding_argument_words = checked::try_multiply(
      embedding_frames, norm_argument_stride / sizeof(std::uint32_t));
  if (!embedding_argument_words)
    throw std::overflow_error("decode embedding argument layout overflows");
  auto embedding_arguments =
      rows_desc(TensorDType::UInt32, rows, embedding_argument_words.value());
  embedding_arguments.shape = {
      static_cast<std::int64_t>(rows),
      static_cast<std::int64_t>(embedding_argument_words.value())};
  add(
      std::move(embedding_arguments), "decode-embedding-arguments",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.embedding_arguments_;
      },
      TensorMemoryKind::GpuHostVisible);
  add(
      rows_desc(TensorDType::UInt32, rows,
                norm_argument_stride / sizeof(std::uint32_t)),
      "decode-final-norm-arguments",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.final_norm_arguments;
      },
      TensorMemoryKind::GpuHostVisible);
  if (config.final_logit_softcap > 0.0f)
    add(
        rows_desc(TensorDType::UInt32, rows,
                  norm_argument_stride / sizeof(std::uint32_t)),
        "decode-final-softcap-arguments",
        [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
          return workspace.final_softcap_arguments;
        },
        TensorMemoryKind::GpuHostVisible);
  add(
      rows_desc(TensorDType::UInt32, rows,
                norm_argument_stride / sizeof(std::uint32_t)),
      "decode-argmax-arguments",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.argmax_arguments;
      },
      TensorMemoryKind::GpuHostVisible);
  // Each layer is recorded before submission. Their frames therefore remain
  // independently addressable, even when their device executions are ordered.
  const auto layer_norm_words = checked::try_multiply(
      config.layer_count, norm_argument_stride / sizeof(std::uint32_t));
  if (!layer_norm_words)
    throw std::overflow_error("decode layer norm argument layout overflows");
  auto layer_norm_desc =
      rows_desc(TensorDType::UInt32, rows, layer_norm_words.value());
  layer_norm_desc.shape = {static_cast<std::int64_t>(rows),
                           static_cast<std::int64_t>(layer_norm_words.value())};
  add(
      std::move(layer_norm_desc), "decode-layer-input-norm-arguments",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.layer_input_norm_arguments;
      },
      TensorMemoryKind::GpuHostVisible);
  // Resolve layer topology once. Distinct recorded consumers need distinct
  // frames even when their ordered conversions or data ranges are shared.
  const auto declare_argument = [&](std::size_t layer, LayerArgumentRole role,
                                    std::size_t stride) {
    const auto end = checked::try_add(layer_argument_row_bytes_, stride);
    if (!end)
      throw std::overflow_error("decode layer argument layout overflows");
    layer_argument_regions_.push_back(
        {layer, role, layer_argument_row_bytes_, stride});
    layer_argument_row_bytes_ = end.value();
  };
  const auto declare_projection =
      [&](std::size_t layer, LayerArgumentRole role,
          const TransformerWeightParameter &weight) {
        declare_argument(layer, role, projection_argument_stride_bytes(weight));
        // The positive aligned region bounds this count before size_t can wrap.
        ++projection_argument_region_count_;
      };
  const auto declare_operand_frame =
      [&](std::size_t layer, LayerArgumentRole role, bool three_ports) {
        declare_argument(layer, role,
                         invocation_argument_stride_bytes(
                             three_ports
                                 ? VulkanInvocationFrameLayout::binary_bytes
                                 : VulkanInvocationFrameLayout::unary_bytes));
      };
  for (std::size_t layer = 0; layer < config.layer_count; ++layer) {
    const auto &selected = profile.layer_config(layer);
    const auto &weights = profile.layer(layer);
    // Recurrence uses the request's charged QKVZ/BA/core argument inventory.
    // This decode graph declares only the actual paged-attention operands.
    if (!weights.gated_delta) {
      if (selected.mla_attention &&
          selected.mla_attention->query_low_rank_width()) {
        if (!weights.mla_attention ||
            !weights.mla_attention->query_ingress_weight)
          throw std::invalid_argument("decode query ingress weight is absent");
        declare_projection(layer, LayerArgumentRole::QueryIngress,
                           *weights.mla_attention->query_ingress_weight);
        declare_operand_frame(layer, LayerArgumentRole::QueryIngressNorm,
                              false);
      }
      // Head/rank geometry remains immutable. Each selected normalization needs
      // its own current roots until this layer's covering command settles.
      if (selected.mla_attention) {
        declare_operand_frame(layer, LayerArgumentRole::MlaLatentNorm, false);
        // Grouped projections bind input/output/head IDs through three ports.
        declare_operand_frame(layer, LayerArgumentRole::MlaQueryAbsorption,
                              true);
        declare_operand_frame(layer, LayerArgumentRole::MlaValueExpansion,
                              true);
      } else if (selected.qk_norm) {
        declare_operand_frame(layer, LayerArgumentRole::QueryNorm, false);
        if (!selected.uses_resident_kv(layer))
          declare_operand_frame(layer, LayerArgumentRole::KeyNorm, false);
      }
      if (selected.mla_attention || selected.uses_rope.at(layer) != 0)
        declare_argument(layer, LayerArgumentRole::Rotary,
                         invocation_argument_stride_bytes(
                             VulkanInvocationFrameLayout::compiled_rope_bytes));
      if (selected.attention_query_gate) {
        declare_operand_frame(layer, LayerArgumentRole::QueryUnpack, false);
        declare_operand_frame(layer, LayerArgumentRole::QueryGateCopy, false);
        declare_operand_frame(layer, LayerArgumentRole::AttentionGate, true);
      }
      declare_projection(layer, LayerArgumentRole::Query, weights.query_weight);
      if (!selected.uses_resident_kv(layer)) {
        declare_projection(layer, LayerArgumentRole::Key, weights.key_weight);
        if (!selected.mla_attention &&
            selected.value_from_key_projection(layer))
          declare_operand_frame(layer, LayerArgumentRole::ValueCopy, false);
        if (!selected.mla_attention &&
            !selected.value_from_key_projection(layer)) {
          if (!weights.value_weight)
            throw std::invalid_argument(
                "decode value projection weight is absent");
          declare_projection(layer, LayerArgumentRole::Value,
                             *weights.value_weight);
        }
      }
    }
    declare_projection(layer, LayerArgumentRole::AttentionOutput,
                       weights.output_weight);
    if (selected.has_dense_feed_forward()) {
      declare_projection(layer, LayerArgumentRole::Gate, weights.gate_weight);
      declare_projection(layer, LayerArgumentRole::Up, weights.up_weight);
      declare_projection(layer, LayerArgumentRole::Down, weights.down_weight);
    }
    declare_operand_frame(layer, LayerArgumentRole::FirstResidual, true);
    declare_operand_frame(layer, LayerArgumentRole::PostAttentionNorm, false);
    const bool normalized_hybrid =
        selected.combines_dense_and_routed_experts() &&
        !selected.uses_direct_shared_experts();
    if (selected.pre_feedforward_norm || normalized_hybrid)
      declare_operand_frame(layer, LayerArgumentRole::PreFeedforwardNorm,
                            false);
    if (selected.has_dense_feed_forward())
      declare_operand_frame(layer, LayerArgumentRole::GatedActivation, true);
    if (selected.has_routed_experts() && profile.packed_expert_authority()) {
      // These physical commands coexist inside the covering layer graph.
      // Reserve distinct checked frames even when a selected codec skips an
      // INT16 conversion or row map for this invocation.
      declare_argument(layer, LayerArgumentRole::RoutedSelect,
                       invocation_argument_stride_bytes(
                           VulkanInvocationFrameLayout::routed_select_bytes));
      declare_operand_frame(layer, LayerArgumentRole::RoutedRowMap, false);
      declare_operand_frame(layer, LayerArgumentRole::RoutedGateConversion,
                            false);
      const auto grouped_stride = invocation_argument_stride_bytes(
          VulkanInvocationFrameLayout::grouped_projection_bytes);
      declare_argument(layer, LayerArgumentRole::RoutedGateProjection,
                       grouped_stride);
      declare_argument(layer, LayerArgumentRole::RoutedUpProjection,
                       grouped_stride);
      declare_operand_frame(layer, LayerArgumentRole::RoutedGateActivation,
                            false);
      declare_operand_frame(layer, LayerArgumentRole::RoutedDownConversion,
                            false);
      declare_argument(layer, LayerArgumentRole::RoutedDownProjection,
                       grouped_stride);
      declare_operand_frame(layer, LayerArgumentRole::RoutedMerge, true);
    }
    if (selected.has_routed_experts() && !profile.packed_expert_authority())
      declare_argument(layer, LayerArgumentRole::RoutedFused,
                       invocation_argument_stride_bytes(
                           VulkanInvocationFrameLayout::routed_float32_bytes));
    if (selected.post_feedforward_norm || normalized_hybrid)
      declare_operand_frame(layer, LayerArgumentRole::PostFeedforwardNorm,
                            false);
    if (normalized_hybrid) {
      declare_operand_frame(layer, LayerArgumentRole::ExpertPreNorm, false);
      declare_operand_frame(layer, LayerArgumentRole::ExpertPostNorm, false);
      declare_operand_frame(layer, LayerArgumentRole::HybridMerge, true);
      declare_operand_frame(layer, LayerArgumentRole::HybridPostNorm, false);
    } else if (selected.uses_direct_shared_experts()) {
      if (selected.shared_expert_gate) {
        declare_projection(layer, LayerArgumentRole::SharedGateProjection,
                           weights.shared_expert_gate_weight);
        declare_operand_frame(layer, LayerArgumentRole::SharedGateMultiply,
                              true);
      }
      declare_operand_frame(layer, LayerArgumentRole::SharedMerge, true);
    }
    if (!selected.has_routed_experts() || profile.packed_expert_authority()) {
      declare_operand_frame(layer, LayerArgumentRole::FinalResidual, true);
      if (selected.layer_output_scalar && !selected.ple_enabled)
        declare_operand_frame(layer, LayerArgumentRole::OutputScale, false);
    }
    if (selected.ple_enabled) {
      declare_operand_frame(layer, LayerArgumentRole::PlePrefixInputScale,
                            false);
      declare_projection(layer, LayerArgumentRole::PleConditioningProjection,
                         weights.ple_conditioning_projection_weight);
      declare_operand_frame(layer, LayerArgumentRole::PlePrefixProjectionScale,
                            false);
      declare_operand_frame(layer, LayerArgumentRole::PlePrefixProjectionNorm,
                            false);
      declare_operand_frame(layer, LayerArgumentRole::PlePrefixResidual, true);
      declare_operand_frame(layer, LayerArgumentRole::PleConditioningStore,
                            false);
      declare_projection(layer, LayerArgumentRole::PleGateProjection,
                         weights.ple_gate_weight);
      declare_operand_frame(layer, LayerArgumentRole::PleGatedActivation, true);
      declare_projection(layer, LayerArgumentRole::PleProjection,
                         weights.ple_projection_weight);
      declare_operand_frame(layer, LayerArgumentRole::PlePostNorm, false);
      declare_operand_frame(layer, LayerArgumentRole::PleResidual, true);
      declare_operand_frame(layer, LayerArgumentRole::PleOutputScale, false);
    }
  }
  auto layer_arguments_desc =
      rows_desc(TensorDType::UInt32, rows,
                layer_argument_row_bytes_ / sizeof(std::uint32_t));
  layer_arguments_desc.shape = {
      static_cast<std::int64_t>(rows),
      static_cast<std::int64_t>(layer_argument_row_bytes_ /
                                sizeof(std::uint32_t))};
  add(
      std::move(layer_arguments_desc), "decode-layer-arguments",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.layer_arguments;
      },
      TensorMemoryKind::GpuHostVisible);
  // Every selected projection tile consumes at least one useful token row.
  // The same row lease covers scalar heads and packed consumer/converter
  // frames; immutable commands never acquire private per-entry workspace.
  const auto projection_argument_stride =
      projection_argument_stride_bytes(profile.global().lm_head);
  add(
      rows_desc(TensorDType::UInt32, rows,
                projection_argument_stride / sizeof(std::uint32_t)),
      "decode-epilogue-arguments",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.epilogue_arguments;
      },
      TensorMemoryKind::GpuHostVisible);
  // The compiled prefix uploads every input token here. The epilogue can
  // overwrite the beginning with one selected ID per member after the gather.
  add(
      rows_desc(TensorDType::UInt32, rows, 1), "decode-token-ids",
      [](TransformerDecodeWorkspace &workspace) -> TensorHandle & {
        return workspace.token_ids;
      },
      TensorMemoryKind::GpuHostVisible);
}

// Select immutable role metadata without exposing a mutable layout authority.
const TransformerDecodeWorkspaceLayout::LayerArgumentRegion &
TransformerDecodeWorkspaceLayout::layer_argument_region(
    std::size_t layer, LayerArgumentRole role) const {
  const auto found =
      std::find_if(layer_argument_regions_.begin(),
                   layer_argument_regions_.end(), [&](const auto &region) {
                     return region.layer == layer && region.role == role;
                   });
  if (found == layer_argument_regions_.end())
    throw std::invalid_argument("decode layer argument role is not selected");
  return *found;
}

std::size_t TransformerDecodeWorkspaceLayout::embedding_first_row(
    std::size_t request_slot) const {
  if (request_slot >= embedding_request_capacity_)
    throw std::invalid_argument("invalid compiled embedding request slot");
  return request_slot * maximum_rows_per_request_;
}

std::size_t TransformerDecodeWorkspaceLayout::settlement_capacity_for(
    std::size_t rows) const {
  if (!rows || rows > token_row_capacity_)
    throw std::invalid_argument("invalid decode settlement row count");
  // Compact one-token members can outnumber the physical workspace banks.
  const auto capacity = checked::try_multiply(rows, settlement_per_row_);
  if (!capacity)
    throw std::overflow_error("decode settlement capacity overflows");
  return capacity.value();
}

// Expose the same declarations used for allocation, including mapped tensors.
std::size_t
TransformerDecodeWorkspaceLayout::tensor_requirement_count() const noexcept {
  return graph_count_ ? graph_resources_.size() + 2 : 0;
}

// Shared embedding precedes the graph bank; its mapped tokens follow it.
const CompiledProgramTensorRequirement &
TransformerDecodeWorkspaceLayout::tensor_requirement(std::size_t index) const {
  if (index >= tensor_requirement_count())
    throw std::out_of_range("decode workspace requirement index");
  if (index == 0)
    return embedding_;
  if (index == graph_resources_.size() + 1)
    return embedding_tokens_;
  return graph_resources_[index - 1].requirement;
}

std::vector<TransformerDecodeWorkspaceLayout::CyclicRowStart>
TransformerDecodeWorkspaceLayout::cyclic_row_starts() const {
  if (graph_resources_.size() < 2)
    return {};
  const auto &hidden = graph_resources_.front();
  const auto token_bytes =
      hidden.desc.byte_size / request_capacity_ / maximum_rows_per_request_;
  std::set<std::size_t> offsets;
  std::vector<CyclicRowStart> result;
  for (std::size_t first = 0; first < request_capacity_; ++first)
    for (std::size_t row = 0;
         row < (request_capacity_ - first) * maximum_rows_per_request_; ++row)
      // All products are within the already represented aggregate inventory.
      if (offsets.insert(first * hidden.reserved_row_bytes + row * token_bytes)
              .second)
        result.push_back({first, row});
  return result;
}

// Compose selected device declarations through the provider-neutral query.
void TransformerDecodeWorkspaceLayout::append_device_layout(
    TensorArenaLayout &layout) const {
  append_arena_layout(TensorMemoryKind::GpuDeviceLocal, layout);
}

// Source inspection and conversion ABI layout already have one backend
// inventory. The workspace owner uses that same demand for every graph lease,
// rather than accepting a caller-provided size that can omit appended work.
std::size_t TransformerDecodeWorkspaceLayout::conversion_row_bytes(
    const TransformerVulkanExecutionProfile &profile,
    DenseTransformerOutputDemand output_demand) {
  return transformer_converted_input_slot_bytes(
      1, transformer_converted_input_width(profile, output_demand));
}

// Shared lowering of a caller's resolved compact grant; no lease is acquired.
TransformerDecodeWorkspace TransformerDecodeWorkspaceLayout::graph_view(
    TransformerDecodeWorkspace &backing, std::size_t first,
    std::size_t token_rows, std::size_t members) const {
  TransformerDecodeWorkspace views;
  for (const auto &resource : graph_resources_) {
    const auto &tensor = resource.destination(backing);
    const auto width = resource.desc.element_count / request_capacity_ /
                       (resource.per_token_row ? maximum_rows_per_request_ : 1);
    // The maximum inventory already proved this smaller product representable.
    const auto selected_rows = resource.per_token_row ? token_rows : members;
    auto desc = TransformerDecodeWorkspaceLayout::rows_desc(
        resource.desc.dtype, selected_rows, width);
    if (resource.desc.shape.size() == 2)
      desc.shape = {static_cast<std::int64_t>(selected_rows),
                    static_cast<std::int64_t>(width)};
    const auto offset = first * resource.reserved_row_bytes;
    const auto bytes = desc.byte_size;
    resource.destination(views) =
        TensorHandle(std::move(desc), tensor.storage(),
                     tensor.offset_bytes() + offset, bytes);
  }
  return views;
}

bool TransformerDecodeWorkspaceLayout::has_member_major_resources() const {
  return std::any_of(
      graph_resources_.begin(), graph_resources_.end(),
      [](const auto &resource) { return !resource.per_token_row; });
}

} // namespace vulformer
