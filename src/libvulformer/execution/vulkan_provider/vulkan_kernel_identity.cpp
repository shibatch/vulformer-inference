#include "execution/vulkan_provider/vulkan_kernel_identity.hpp"
#include "execution/physical_operation/physical_gemm_operation.hpp"
#include "quantized_vulkan_physical_layout.hpp"

#include <stdexcept>

namespace vulformer {
namespace {

constexpr std::array<VulkanKernelIdentity, kVulkanKernelInventorySize>
    kInventory{{
        {VulkanKernelId::PreparedFloat32Gemm, 1, "prepared-float32-gemm"},
        {VulkanKernelId::Float32RmsNorm, 2, "float32-rmsnorm"},
        {VulkanKernelId::Float32ResidualAdd, 1, "float32-residual-add"},
        {VulkanKernelId::Float32ElementwiseMultiply, 1,
         "float32-elementwise-multiply"},
        {VulkanKernelId::Float32SiluMultiply, 1, "float32-silu-multiply"},
        {VulkanKernelId::PagedKvPageSummaryFloat32, 2,
         "paged-kv-page-summary-float32"},
        {VulkanKernelId::PagedKvReductionFloat32, 1,
         "paged-kv-reduction-float32"},
        {VulkanKernelId::Float32SplitHalfRope, 1, "float32-split-half-rope"},
        {VulkanKernelId::Float32TokenEmbeddingGather, 2,
         "float32-token-embedding-gather"},
        {VulkanKernelId::Float32InterleavedRope, 1, "float32-interleaved-rope"},
        {VulkanKernelId::QuantizedQ5_0Private4, 4,
         "quantized-q5-0-vulkan10-private-4"},
        {VulkanKernelId::QuantizedQ5_0Private8, 4,
         "quantized-q5-0-vulkan10-private-8"},
        {VulkanKernelId::QuantizedQ5_0Private16, 4,
         "quantized-q5-0-vulkan10-private-16"},
        {VulkanKernelId::QuantizedQ5_0Private32, 4,
         "quantized-q5-0-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ8_0Private4, 3,
         "quantized-q8-0-vulkan10-private-4"},
        {VulkanKernelId::QuantizedQ8_0Private8, 3,
         "quantized-q8-0-vulkan10-private-8"},
        {VulkanKernelId::QuantizedQ8_0Private16, 3,
         "quantized-q8-0-vulkan10-private-16"},
        {VulkanKernelId::QuantizedQ8_0Private32, 3,
         "quantized-q8-0-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ4_KPrivate4, 3,
         "quantized-q4-k-vulkan10-private-4"},
        {VulkanKernelId::QuantizedQ4_KPrivate8, 3,
         "quantized-q4-k-vulkan10-private-8"},
        {VulkanKernelId::QuantizedQ4_KPrivate16, 3,
         "quantized-q4-k-vulkan10-private-16"},
        {VulkanKernelId::QuantizedQ4_KPrivate32, 3,
         "quantized-q4-k-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ6_KPrivate4, 3,
         "quantized-q6-k-vulkan10-private-4"},
        {VulkanKernelId::QuantizedQ6_KPrivate8, 3,
         "quantized-q6-k-vulkan10-private-8"},
        {VulkanKernelId::QuantizedQ6_KPrivate16, 3,
         "quantized-q6-k-vulkan10-private-16"},
        {VulkanKernelId::QuantizedQ6_KPrivate32, 3,
         "quantized-q6-k-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ8_0EmbeddingGather, 1,
         "quantized-q8-0-embedding-gather"},
        {VulkanKernelId::QuantizedQ5_0EmbeddingGather, 1,
         "quantized-q5-0-embedding-gather"},
        {VulkanKernelId::Float32GeluMultiply, 1, "float32-gelu-multiply"},
        {VulkanKernelId::Float32UnaryTransform, 1, "float32-unary-transform"},
        {VulkanKernelId::Float32RoutedMoe, 2, "float32-routed-moe"},
        {VulkanKernelId::QuantizedMxfp4Private4, 2,
         "quantized-mxfp4-vulkan10-private-4"},
        {VulkanKernelId::QuantizedMxfp4Private8, 2,
         "quantized-mxfp4-vulkan10-private-8"},
        {VulkanKernelId::QuantizedMxfp4Private16, 2,
         "quantized-mxfp4-vulkan10-private-16"},
        {VulkanKernelId::QuantizedMxfp4Private32, 2,
         "quantized-mxfp4-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ4_KEmbeddingGather, 1,
         "quantized-q4-k-embedding-gather"},
        {VulkanKernelId::QuantizedQ6_KEmbeddingGather, 1,
         "quantized-q6-k-embedding-gather"},
        {VulkanKernelId::QuantizedF16Private4, 2,
         "quantized-f16-vulkan10-private-4"},
        {VulkanKernelId::QuantizedF16Private8, 2,
         "quantized-f16-vulkan10-private-8"},
        {VulkanKernelId::QuantizedF16Private16, 2,
         "quantized-f16-vulkan10-private-16"},
        {VulkanKernelId::QuantizedF16Private32, 2,
         "quantized-f16-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ4_0Private4, 2,
         "quantized-q4-0-vulkan10-private-4"},
        {VulkanKernelId::QuantizedQ4_0Private8, 2,
         "quantized-q4-0-vulkan10-private-8"},
        {VulkanKernelId::QuantizedQ4_0Private16, 2,
         "quantized-q4-0-vulkan10-private-16"},
        {VulkanKernelId::QuantizedQ4_0Private32, 2,
         "quantized-q4-0-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ5_1Private4, 2,
         "quantized-q5-1-vulkan10-private-4"},
        {VulkanKernelId::QuantizedQ5_1Private8, 2,
         "quantized-q5-1-vulkan10-private-8"},
        {VulkanKernelId::QuantizedQ5_1Private16, 2,
         "quantized-q5-1-vulkan10-private-16"},
        {VulkanKernelId::QuantizedQ5_1Private32, 2,
         "quantized-q5-1-vulkan10-private-32"},
        {VulkanKernelId::QuantizedF16EmbeddingGather, 1,
         "quantized-f16-embedding-gather"},
        {VulkanKernelId::QuantizedQ4_0EmbeddingGather, 1,
         "quantized-q4-0-embedding-gather"},
        {VulkanKernelId::QuantizedQ5_1EmbeddingGather, 1,
         "quantized-q5-1-embedding-gather"},
        {VulkanKernelId::Float32ExpertRouteSelect, 2,
         "float32-expert-route-select"},
        {VulkanKernelId::Float32GptOssSwiGlu, 1, "float32-gpt-oss-swiglu"},
        {VulkanKernelId::Bf16WeightFloat32Gemm, 1, "bf16-weight-float32-gemm"},
        {VulkanKernelId::Bf16TokenEmbeddingGather, 2,
         "bf16-token-embedding-gather"},
        {VulkanKernelId::QuantizedQ5_KEmbeddingGather, 1,
         "quantized-q5-k-embedding-gather"},
        {VulkanKernelId::QuantizedQ5_0OutputTile4BlockKLocal64, 1,
         "quantized-q5-0-vulkan10-output-tile-4-block-k-local-64"},
        {VulkanKernelId::QuantizedQ5_0RowTile1OutputTile4BlockKLocal64, 1,
         "quantized-q5-0-vulkan10-row-tile-1-output-tile-4-block-k-local-64"},
        {VulkanKernelId::QuantizedQ5_0ScalarRowTile6BlockKLocal32, 1,
         "quantized-q5-0-vulkan10-scalar-row-tile-6-block-k-local-32"},
        {VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal32, 1,
         "quantized-q5-0-vulkan10-scalar-row-tile-8-block-k-local-32"},
        {VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal64, 1,
         "quantized-q5-0-vulkan10-scalar-row-tile-8-block-k-local-64"},
        {VulkanKernelId::Q8Act1InputConversion, 1,
         "q8act1-input-conversion-32"},
        {VulkanKernelId::QuantizedQ5_0Int8InputDirect, 5,
         "quantized-q5-0-int8-input-block-k-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ5_0Int8Local64Column2Row8, 1,
         "quantized-q5-0-int8-row8-column2-local64"},
        {VulkanKernelId::QuantizedQ5_0Int8Local32Column1Row8, 1,
         "quantized-q5-0-int8-row8-column1-local32"},
        {VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row8, 1,
         "quantized-q5-0-int8-row8-column1-local64"},
        {VulkanKernelId::QuantizedQ5_0Int8Local32Column2Row4, 1,
         "quantized-q5-0-int8-row4-column2-local32"},
        {VulkanKernelId::QuantizedQ5_0Int8Local64Column2Row4, 1,
         "quantized-q5-0-int8-row4-column2-local64"},
        {VulkanKernelId::QuantizedQ5_0Int8Local32Column1Row4, 1,
         "quantized-q5-0-int8-row4-column1-local32"},
        {VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row4, 1,
         "quantized-q5-0-int8-row4-column1-local64"},
        {VulkanKernelId::QuantizedQ8_0Int8InputDirect, 1,
         "quantized-q8-0-int8-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ4_0Int8InputDirect, 1,
         "quantized-q4-0-int8-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ5_1Int8InputDirect, 1,
         "quantized-q5-1-int8-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ6_KInt8InputDirect, 1,
         "quantized-q6-k-int8-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ4_KInt8InputDirect, 1,
         "quantized-q4-k-int8-row8-column2-local32"},
        {VulkanKernelId::QuantizedMxfp4Int8InputDirect, 1,
         "quantized-mxfp4-int8-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ5_KPrivate4, 1,
         "quantized-q5-k-vulkan10-private-4"},
        {VulkanKernelId::QuantizedQ5_KPrivate8, 1,
         "quantized-q5-k-vulkan10-private-8"},
        {VulkanKernelId::QuantizedQ5_KPrivate16, 1,
         "quantized-q5-k-vulkan10-private-16"},
        {VulkanKernelId::QuantizedQ5_KPrivate32, 1,
         "quantized-q5-k-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ5_KInt8InputDirect, 1,
         "quantized-q5-k-int8-row8-column2-local32"},
        {VulkanKernelId::CompactMlaPageSummaryFloat32, 1,
         "compact-mla-page-summary-float32"},
        {VulkanKernelId::CompactMlaQueryRopeFloat32, 1,
         "compact-mla-query-rope-float32"},
        {VulkanKernelId::Kvr1_3InputConversion, 1,
         "packed-int16-input-conversion-32"},
        {VulkanKernelId::QuantizedQ5_0Int16InputDirect, 1,
         "quantized-q5-0-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ8_0Int16InputDirect, 1,
         "quantized-q8-0-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ4_0Int16InputDirect, 1,
         "quantized-q4-0-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ5_1Int16InputDirect, 1,
         "quantized-q5-1-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ6_KInt16InputDirect, 1,
         "quantized-q6-k-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ4_KInt16InputDirect, 1,
         "quantized-q4-k-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedQ5_KInt16InputDirect, 1,
         "quantized-q5-k-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedMxfp4Int16InputDirect, 1,
         "quantized-mxfp4-int16-input-row8-column2-local32"},
        {VulkanKernelId::PagedKvFusedPageSummaryFloat32, 2,
         "paged-kv-fused-page-summary-float32"},
        {VulkanKernelId::PagedKvDecodeBlockFloat32, 1,
         "paged-kv-decode-block-float32"},
        {VulkanKernelId::Float32ResidualRmsNorm, 1, "float32-residual-rmsnorm"},
        {VulkanKernelId::QuantizedInt16SiluInputConversion, 1,
         "quantized-int16-silu-input-conversion"},
        {VulkanKernelId::PagedKvDecodeCohortFloat32, 1,
         "paged-kv-decode-cohort-float32"},
        {VulkanKernelId::Float32Argmax, 1, "float32-argmax"},
        {VulkanKernelId::PagedKvCompiledDecodeCohortFloat32, 6,
         "paged-kv-compiled-decode-cohort-float32"},
        {VulkanKernelId::Float32CompiledSplitHalfRope, 3,
         "float32-compiled-split-half-rope"},
        {VulkanKernelId::Float32CompiledInterleavedRope, 3,
         "float32-compiled-interleaved-rope"},
        {VulkanKernelId::QuantizedQ5_0Int16CooperativeTile16, 1,
         "quantized-q5-0-int16-cooperative-row8-column16-local64"},
        {VulkanKernelId::QuantizedQ8_0Int16CooperativeTile16, 1,
         "quantized-q8-0-int16-cooperative-row8-column16-local64"},
        {VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16, 1,
         "quantized-q4-k-int16-cooperative-row8-column16-local64"},
        {VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16, 1,
         "quantized-q6-k-int16-cooperative-row8-column16-local64"},
        {VulkanKernelId::QuantizedQ5_0Int16DirectInputCooperativeTile64, 1,
         "quantized-q5-0-int16-direct-input-row8-column64-local256"},
        {VulkanKernelId::QuantizedQ5_0Int16CooperativeTile64, 1,
         "quantized-q5-0-int16-cooperative-row8-column64-local256"},
        {VulkanKernelId::QuantizedQ5_0Int16CooperativeRow24Tile64, 1,
         "quantized-q5-0-int16-cooperative-row24-column64-local256"},
        {VulkanKernelId::PagedKvCompiledDecodeCandidateWriteFloat32, 5,
         "paged-kv-compiled-decode-candidate-write-float32"},
        {VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64, 1,
         "quantized-q4-k-int16-cooperative-row8-column64-local256"},
        {VulkanKernelId::PagedKvCompiledDecodeCohortCorrectnessFloat32, 6,
         "paged-kv-compiled-decode-cohort-correctness-float32"},
        {VulkanKernelId::Float32ExpertContributionMerge, 1,
         "float32-expert-contribution-merge"},
        {VulkanKernelId::Float32ExpertRouteCompact, 1,
         "float32-expert-route-compact"},
        {VulkanKernelId::DeviceActiveF16Gemm, 1, "device-active-f16-gemm"},
        {VulkanKernelId::DeviceActiveQ4_0Gemm, 1, "device-active-q4-0-gemm"},
        {VulkanKernelId::DeviceActiveQ5_0Gemm, 1, "device-active-q5-0-gemm"},
        {VulkanKernelId::DeviceActiveQ5_1Gemm, 1, "device-active-q5-1-gemm"},
        {VulkanKernelId::DeviceActiveQ8_0Gemm, 1, "device-active-q8-0-gemm"},
        {VulkanKernelId::DeviceActiveQ4_KGemm, 1, "device-active-q4-k-gemm"},
        {VulkanKernelId::DeviceActiveQ5_KGemm, 1, "device-active-q5-k-gemm"},
        {VulkanKernelId::DeviceActiveQ6_KGemm, 1, "device-active-q6-k-gemm"},
        {VulkanKernelId::DeviceActiveMxfp4Gemm, 1, "device-active-mxfp4-gemm"},
        {VulkanKernelId::Float32ExpertRouteScatter, 1,
         "float32-expert-route-scatter"},
        {VulkanKernelId::GroupedExpertF16Gemm, 5, "grouped-expert-f16-gemm"},
        {VulkanKernelId::GroupedExpertQ4_0Gemm, 3, "grouped-expert-q4-0-gemm"},
        {VulkanKernelId::GroupedExpertQ5_0Gemm, 3, "grouped-expert-q5-0-gemm"},
        {VulkanKernelId::GroupedExpertQ5_1Gemm, 3, "grouped-expert-q5-1-gemm"},
        {VulkanKernelId::GroupedExpertQ8_0Gemm, 3, "grouped-expert-q8-0-gemm"},
        {VulkanKernelId::GroupedExpertQ4_KGemm, 3, "grouped-expert-q4-k-gemm"},
        {VulkanKernelId::GroupedExpertQ5_KGemm, 3, "grouped-expert-q5-k-gemm"},
        {VulkanKernelId::GroupedExpertQ6_KGemm, 3, "grouped-expert-q6-k-gemm"},
        {VulkanKernelId::GroupedExpertMxfp4Gemm, 3,
         "grouped-expert-mxfp4-gemm"},
        {VulkanKernelId::Float32GroupedGateActivation, 1,
         "float32-grouped-gate-activation"},
        {VulkanKernelId::GroupedExpertQ4_0Int16Gemm, 5,
         "grouped-expert-q4-0-int16-gemm"},
        {VulkanKernelId::GroupedExpertQ5_0Int16Gemm, 5,
         "grouped-expert-q5-0-int16-gemm"},
        {VulkanKernelId::GroupedExpertQ5_1Int16Gemm, 5,
         "grouped-expert-q5-1-int16-gemm"},
        {VulkanKernelId::GroupedExpertQ8_0Int16Gemm, 5,
         "grouped-expert-q8-0-int16-gemm"},
        {VulkanKernelId::GroupedExpertQ4_KInt16Gemm, 5,
         "grouped-expert-q4-k-int16-gemm"},
        {VulkanKernelId::GroupedExpertQ5_KInt16Gemm, 5,
         "grouped-expert-q5-k-int16-gemm"},
        {VulkanKernelId::GroupedExpertQ6_KInt16Gemm, 5,
         "grouped-expert-q6-k-int16-gemm"},
        {VulkanKernelId::GroupedExpertMxfp4Int16Gemm, 5,
         "grouped-expert-mxfp4-int16-gemm"},
        {VulkanKernelId::QuantizedQ3_KPrivate4, 1,
         "quantized-q3-k-vulkan10-private-4"},
        {VulkanKernelId::QuantizedQ3_KPrivate8, 1,
         "quantized-q3-k-vulkan10-private-8"},
        {VulkanKernelId::QuantizedQ3_KPrivate16, 1,
         "quantized-q3-k-vulkan10-private-16"},
        {VulkanKernelId::QuantizedQ3_KPrivate32, 1,
         "quantized-q3-k-vulkan10-private-32"},
        {VulkanKernelId::QuantizedQ3_KEmbeddingGather, 1,
         "quantized-q3-k-embedding-gather"},
        {VulkanKernelId::QuantizedQ3_KInt16InputDirect, 1,
         "quantized-q3-k-int16-input-row8-column2-local32"},
        {VulkanKernelId::DeviceActiveQ3_KGemm, 1, "device-active-q3-k-gemm"},
        {VulkanKernelId::GroupedExpertQ3_KGemm, 3, "grouped-expert-q3-k-gemm"},
        {VulkanKernelId::GroupedExpertQ3_KInt16Gemm, 5,
         "grouped-expert-q3-k-int16-gemm"},
        {VulkanKernelId::QuantizedQ3_KInt8InputDirect, 1,
         "quantized-q3-k-int8-input-row8-column2-local32"},
        {VulkanKernelId::ExpertRowMap, 1, "expert-row-map"},
        {VulkanKernelId::Float32RowSigmoidMultiply, 1,
         "float32-row-sigmoid-multiply"},
        {VulkanKernelId::GroupedExpertFloat32Gemm, 4,
         "grouped-expert-float32-gemm"},
        {VulkanKernelId::GroupedExpertBf16Gemm, 4, "grouped-expert-bf16-gemm"},
        {VulkanKernelId::QuantizedIQ4_NLPrivate4, 1,
         "quantized-iq4-nl-private-4"},
        {VulkanKernelId::QuantizedIQ4_NLPrivate8, 1,
         "quantized-iq4-nl-private-8"},
        {VulkanKernelId::QuantizedIQ4_NLPrivate16, 1,
         "quantized-iq4-nl-private-16"},
        {VulkanKernelId::QuantizedIQ4_NLPrivate32, 1,
         "quantized-iq4-nl-private-32"},
        {VulkanKernelId::QuantizedIQ4_XSPrivate4, 1,
         "quantized-iq4-xs-private-4"},
        {VulkanKernelId::QuantizedIQ4_XSPrivate8, 1,
         "quantized-iq4-xs-private-8"},
        {VulkanKernelId::QuantizedIQ4_XSPrivate16, 1,
         "quantized-iq4-xs-private-16"},
        {VulkanKernelId::QuantizedIQ4_XSPrivate32, 1,
         "quantized-iq4-xs-private-32"},
        {VulkanKernelId::QuantizedIQ4_NLEmbeddingGather, 1,
         "quantized-iq4-nl-embedding-gather"},
        {VulkanKernelId::QuantizedIQ4_XSEmbeddingGather, 1,
         "quantized-iq4-xs-embedding-gather"},
        {VulkanKernelId::DeviceActiveIQ4_NLGemm, 1,
         "device-active-iq4-nl-gemm"},
        {VulkanKernelId::DeviceActiveIQ4_XSGemm, 1,
         "device-active-iq4-xs-gemm"},
        {VulkanKernelId::GroupedExpertIQ4_NLGemm, 3,
         "grouped-expert-iq4-nl-gemm"},
        {VulkanKernelId::GroupedExpertIQ4_XSGemm, 3,
         "grouped-expert-iq4-xs-gemm"},
        {VulkanKernelId::CommonFourBitPaletteGemm4, 1,
         "common-four-bit-palette-gemm-4"},
        {VulkanKernelId::CommonFourBitPaletteGemm32, 1,
         "common-four-bit-palette-gemm-32"},
        {VulkanKernelId::CommonFourBitPaletteEmbeddingGather, 1,
         "common-four-bit-palette-embedding-gather"},
        {VulkanKernelId::GroupedExpertFourBitPaletteGemm, 3,
         "grouped-expert-common-four-bit-palette-gemm"},
        {VulkanKernelId::PagedKvEncodeBlock, 1, "paged-kv-encode-block"},
        {VulkanKernelId::PagedKvEncodedPageSummaryFloat32, 1,
         "paged-kv-encoded-page-summary-fp32"},
        {VulkanKernelId::PagedKvEncodedFusedPageSummaryFloat32, 1,
         "paged-kv-encoded-fused-page-summary-fp32"},
        {VulkanKernelId::PagedKvEncodedFixedPageSummaryFloat32, 1,
         "paged-kv-encoded-fixed-page-summary-fp32"},
        {VulkanKernelId::PagedKvEncodedFixedFusedPageSummaryFloat32, 1,
         "paged-kv-encoded-fixed-fused-page-summary-fp32"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortFloat32, 1,
         "paged-kv-compiled-encoded-decode-cohort-fp32"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortCorrectnessFloat32,
         1, "paged-kv-compiled-encoded-decode-cohort-correctness-fp32"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCandidateWriteFloat32, 1,
         "paged-kv-compiled-encoded-decode-candidate-write-fp32"},
        {VulkanKernelId::QuantizedQ4_KInt16InputRow1, 1,
         "quantized-q4-k-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedQ6_KInt16InputRow1, 1,
         "quantized-q6-k-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedQ5_0Int16InputRow1, 1,
         "quantized-q5-0-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedQ8_0Int16InputRow1, 1,
         "quantized-q8-0-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedQ4_0Int16InputRow1, 1,
         "quantized-q4-0-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedQ5_1Int16InputRow1, 1,
         "quantized-q5-1-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedQ3_KInt16InputRow1, 1,
         "quantized-q3-k-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedQ5_KInt16InputRow1, 1,
         "quantized-q5-k-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedMxfp4Int16InputRow1, 1,
         "quantized-mxfp4-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedQ4_KInt16InputRow1Column1, 1,
         "quantized-q4-k-int16-input-row1-column1-local32"},
        {VulkanKernelId::QuantizedQ6_KInt16InputRow1Column1, 1,
         "quantized-q6-k-int16-input-row1-column1-local32"},
        {VulkanKernelId::QuantizedQ4_KInt16InputRow1Local64, 1,
         "quantized-q4-k-int16-input-row1-column2-local64"},
        {VulkanKernelId::QuantizedQ6_KInt16InputRow1Local64, 1,
         "quantized-q6-k-int16-input-row1-column2-local64"},
        {VulkanKernelId::QuantizedQ4_KInt16InputRow1Local128, 1,
         "quantized-q4-k-int16-input-row1-column2-local128"},
        {VulkanKernelId::QuantizedQ6_KInt16InputRow1Local128, 1,
         "quantized-q6-k-int16-input-row1-column2-local128"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q10, 1,
         "paged-kv-compiled-encoded-decode-cohort-nv2-q10"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8, 1,
         "paged-kv-compiled-encoded-decode-cohort-nv2-q8"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8Split, 1,
         "paged-kv-compiled-encoded-decode-cohort-nv2-q8-split"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortNv2Q8SplitReduce, 1,
         "paged-kv-compiled-encoded-decode-cohort-nv2-q8-split-reduce"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8IntDot, 2,
         "paged-kv-compiled-encoded-decode-cohort-q8-intdot"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ10IntDot, 2,
         "paged-kv-compiled-encoded-decode-cohort-q10-four-intdot"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8IntDotSplit, 2,
         "paged-kv-compiled-encoded-decode-cohort-q8-intdot-split"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ10IntDotSplit, 1,
         "paged-kv-compiled-encoded-decode-cohort-q10-four-intdot-split"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortQ8ScalarTile, 1,
         "paged-kv-compiled-encoded-decode-cohort-q8-scalar-tile"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortLlamaQ8, 2,
         "paged-kv-compiled-encoded-decode-cohort-llama-q8"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortLlamaQ10, 2,
         "paged-kv-compiled-encoded-decode-cohort-llama-tile-q10-four-intdot"},
        {VulkanKernelId::PagedKvCompiledDecodeCohortSplitFloat32, 1,
         "paged-kv-compiled-decode-cohort-split-float32"},
        {VulkanKernelId::PagedKvCompiledEncodedDecodeCohortSplitFloat32, 1,
         "paged-kv-compiled-encoded-decode-cohort-split-float32"},
        {VulkanKernelId::PagedKvCompiledDecodeCohortSplitReduce, 1,
         "paged-kv-compiled-decode-cohort-split-reduce"},
        {VulkanKernelId::IntegerSamplingCdf, 1, "integer-sampling-cdf"},
        {VulkanKernelId::IntegerSamplingMass, 1, "integer-sampling-mass"},
        {VulkanKernelId::IntegerSamplingHistogram, 1,
         "integer-sampling-histogram"},
        {VulkanKernelId::IntegerSamplingBinPrefix, 1,
         "integer-sampling-bin-prefix"},
        {VulkanKernelId::IntegerSamplingScatter, 1, "integer-sampling-scatter"},
        {VulkanKernelId::IntegerSamplingNucleus, 1, "integer-sampling-nucleus"},
        {VulkanKernelId::QuantizedQ4_KInt16InputRow16, 1,
         "quantized-q4-k-int16-input-row16-column2-local32"},
        {VulkanKernelId::QuantizedQ6_KInt16InputRow16, 1,
         "quantized-q6-k-int16-input-row16-column2-local32"},
        {VulkanKernelId::QuantizedQ3_KInt16InputRow16, 1,
         "quantized-q3-k-int16-input-row16-column2-local32"},
        {VulkanKernelId::QuantizedQ5_0Int16InputRow16, 1,
         "quantized-q5-0-int16-input-row16-column2-local32"},
        {VulkanKernelId::QuantizedQ5_1Int16InputRow16, 1,
         "quantized-q5-1-int16-input-row16-column2-local32"},
        {VulkanKernelId::QuantizedQ5_KInt16InputRow16, 1,
         "quantized-q5-k-int16-input-row16-column2-local32"},
        {VulkanKernelId::QuantizedQ8_0Int16InputRow16, 1,
         "quantized-q8-0-int16-input-row16-column2-local32"},
        {VulkanKernelId::Float32GatedDeltaGates, 1,
         "float32-gated-delta-gates"},
        {VulkanKernelId::Float32CausalDepthwiseConv1d, 1,
         "float32-causal-depthwise-conv1d"},
        {VulkanKernelId::Float32GatedDeltaRule, 1, "float32-gated-delta-rule"},
        {VulkanKernelId::QuantizedIQ4_NLInt16InputDirect, 1,
         "quantized-iq4-nl-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedIQ4_XSInt16InputDirect, 1,
         "quantized-iq4-xs-int16-input-row8-column2-local32"},
        {VulkanKernelId::QuantizedIQ4_NLInt16InputRow1, 1,
         "quantized-iq4-nl-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedIQ4_XSInt16InputRow1, 1,
         "quantized-iq4-xs-int16-input-row1-column2-local32"},
        {VulkanKernelId::QuantizedIQ4_NLInt16InputRow16, 1,
         "quantized-iq4-nl-int16-input-row16-column2-local32"},
        {VulkanKernelId::QuantizedIQ4_XSInt16InputRow16, 1,
         "quantized-iq4-xs-int16-input-row16-column2-local32"},
        {VulkanKernelId::Float32LayerNorm, 2, "float32-layer-norm"},
        {VulkanKernelId::Float32BidirectionalAttention, 1,
         "float32-bidirectional-attention"},
        {VulkanKernelId::VisionUnpackPatches, 2, "vision-unpack-patches"},
        {VulkanKernelId::Gemma4UnifiedVisionPositions, 1,
         "gemma4-unified-vision-positions"},
        {VulkanKernelId::ReverseExchange, 1, "reverse-exchange"},
        {VulkanKernelId::TiledRotation, 1, "tiled-range-rotation"},
        {VulkanKernelId::Float32GroupNorm, 1, "float32-group-norm"},
        {VulkanKernelId::Float32ImageLayout, 1, "float32-image-layout"},
        {VulkanKernelId::Float32WeightedEmbedding, 1,
         "float32-weighted-embedding"},
        {VulkanKernelId::QuantizedQ5_KInt16InputRow1Local128, 1,
         "quantized-q5-k-int16-input-row1-column2-local128"},
        {VulkanKernelId::QuantizedQ4_KInt16InputRow4, 1,
         "quantized-q4-k-int16-input-row4-column2-local32"},
        {VulkanKernelId::QuantizedQ5_KInt16InputRow4, 1,
         "quantized-q5-k-int16-input-row4-column2-local32"},
        {VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64, 1,
         "quantized-q4-k-int16-input-cooperative-matrix-16x64"},
        {VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64, 1,
         "quantized-q5-k-int16-input-cooperative-matrix-16x64"},
        {VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64Local64, 1,
         "quantized-q4-k-int16-input-cooperative-matrix-16x64-local64"},
        {VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64Local64, 1,
         "quantized-q5-k-int16-input-cooperative-matrix-16x64-local64"},
        {VulkanKernelId::QuantizedQ6_KInt16MatrixTile16x64Local64, 1,
         "quantized-q6-k-int16-input-cooperative-matrix-16x64-local64"},
        {VulkanKernelId::QuantizedQ4_KInt16RegisterTile32x64, 1,
         "quantized-q4-k-int16-input-register-tile-32x64"},
        {VulkanKernelId::PagedKvCompiledPrefillTiledFloat32, 1,
         "paged-kv-compiled-prefill-tiled-float32"},
        {VulkanKernelId::PagedKvCompiledPrefillMatrixFloat32, 1,
         "paged-kv-compiled-prefill-matrix-float32"},
        {VulkanKernelId::QuantizedQ4_KInt16RegisterTile64x64, 1,
         "quantized-q4-k-int16-input-register-tile-64x64"},
        {VulkanKernelId::QuantizedQ4_KPrefillMatrixRow128, 1,
         "quantized-q4-k-prefill-matrix-fp32-row128"},
        {VulkanKernelId::QuantizedQ4_KPrefillMatrixRow256, 1,
         "quantized-q4-k-prefill-matrix-fp32-row256"},
        {VulkanKernelId::QuantizedQ6_KPrefillMatrixRow128, 1,
         "quantized-q6-k-prefill-matrix-fp32-row128"},
        {VulkanKernelId::QuantizedQ6_KPrefillMatrixRow256, 1,
         "quantized-q6-k-prefill-matrix-fp32-row256"},
        {VulkanKernelId::QuantizedQ6_KInt16RegisterTile64x64, 1,
         "quantized-q6-k-int16-input-register-tile-64x64"},
        {VulkanKernelId::Gemma4MtpCommittedQ10Attention, 1,
         "gemma4-mtp-committed-q10-attention"},
        {VulkanKernelId::Gemma4MtpCommittedQ10AttentionReduce, 1,
         "gemma4-mtp-committed-q10-attention-reduce"},
        {VulkanKernelId::Float32ParallelResidual, 1,
         "float32-parallel-residual"},
        {VulkanKernelId::Float32Qwen4PoolKeys, 1, "float32-qwen4-pool-keys"},
        {VulkanKernelId::Float32Qwen4ScoreGroups, 1, "float32-qwen4-score-groups"},
        {VulkanKernelId::Uint32Qwen4SelectTokens, 1, "uint32-qwen4-select-tokens"},
        {VulkanKernelId::Float32Qwen4SparseAttention, 1, "float32-qwen4-sparse-attention"},
        {VulkanKernelId::Float32Qwen4IndexerTransform, 1, "float32-qwen4-indexer-transform"},
        {VulkanKernelId::CompressedRelocation, 1, "compressed-interval-relocation"},
        {VulkanKernelId::RelocationMemmove, 1, "interval-relocation-memmove"},
        {VulkanKernelId::RelocationChain, 1, "interval-relocation-chain"},
        {VulkanKernelId::RelocationBands, 1, "interval-relocation-bands"},
        {VulkanKernelId::RelocationWave, 1, "interval-relocation-wave"},
        {VulkanKernelId::QuantizedQ5_KInt16RegisterTile32x64, 1,
         "quantized-q5-k-int16-input-register-tile-32x64"},
        {VulkanKernelId::QuantizedQ5_KInt16RegisterTile64x64, 1,
         "quantized-q5-k-int16-input-register-tile-64x64"},
        {VulkanKernelId::QuantizedQ5_KPrefillMatrixRow128, 1,
         "quantized-q5-k-prefill-matrix-fp32-row128"},
        {VulkanKernelId::QuantizedQ5_KPrefillMatrixRow256, 1,
         "quantized-q5-k-prefill-matrix-fp32-row256"},
        {VulkanKernelId::QuantizedQ4_0Int16RegisterTile32x64, 1,
         "quantized-q4-0-int16-input-register-tile-32x64"},
        {VulkanKernelId::QuantizedQ4_0Int16RegisterTile64x64, 1,
         "quantized-q4-0-int16-input-register-tile-64x64"},
        {VulkanKernelId::QuantizedQ4_0PrefillMatrixRow128, 1,
         "quantized-q4-0-prefill-matrix-fp32-row128"},
        {VulkanKernelId::QuantizedQ4_0PrefillMatrixRow256, 1,
         "quantized-q4-0-prefill-matrix-fp32-row256"},
        {VulkanKernelId::QuantizedQ8_0Int16RegisterTile32x64, 1,
         "quantized-q8-0-int16-input-register-tile-32x64"},
        {VulkanKernelId::QuantizedQ8_0Int16RegisterTile64x64, 1,
         "quantized-q8-0-int16-input-register-tile-64x64"},
        {VulkanKernelId::QuantizedQ8_0PrefillMatrixRow128, 1,
         "quantized-q8-0-prefill-matrix-fp32-row128"},
        {VulkanKernelId::QuantizedQ8_0PrefillMatrixRow256, 1,
         "quantized-q8-0-prefill-matrix-fp32-row256"},
        {VulkanKernelId::QuantizedQ5_0Int16RegisterTile32x64, 1,
         "quantized-q5-0-int16-input-register-tile-32x64"},
        {VulkanKernelId::QuantizedQ5_0Int16RegisterTile64x64, 1,
         "quantized-q5-0-int16-input-register-tile-64x64"},
        {VulkanKernelId::QuantizedQ5_0PrefillMatrixRow128, 1,
         "quantized-q5-0-prefill-matrix-fp32-row128"},
        {VulkanKernelId::QuantizedQ5_0PrefillMatrixRow256, 1,
         "quantized-q5-0-prefill-matrix-fp32-row256"},
        {VulkanKernelId::QuantizedQ5_1Int16RegisterTile32x64, 1,
         "quantized-q5-1-int16-input-register-tile-32x64"},
        {VulkanKernelId::QuantizedQ5_1Int16RegisterTile64x64, 1,
         "quantized-q5-1-int16-input-register-tile-64x64"},
        {VulkanKernelId::QuantizedQ5_1PrefillMatrixRow128, 1,
         "quantized-q5-1-prefill-matrix-fp32-row128"},
        {VulkanKernelId::QuantizedQ5_1PrefillMatrixRow256, 1,
         "quantized-q5-1-prefill-matrix-fp32-row256"},
        {VulkanKernelId::QuantizedIQ4_NLInt16RegisterTile32x64, 1,
         "quantized-iq4-nl-int16-input-register-tile-32x64"},
        {VulkanKernelId::QuantizedIQ4_NLInt16RegisterTile64x64, 1,
         "quantized-iq4-nl-int16-input-register-tile-64x64"},
        {VulkanKernelId::QuantizedIQ4_XSInt16RegisterTile32x64, 1,
         "quantized-iq4-xs-int16-input-register-tile-32x64"},
        {VulkanKernelId::QuantizedIQ4_XSInt16RegisterTile64x64, 1,
         "quantized-iq4-xs-int16-input-register-tile-64x64"},
    }};
static_assert([] {
  for (std::size_t index = 0; index < kInventory.size(); ++index)
    if (static_cast<std::size_t>(kInventory[index].id()) != index + 1)
      return false;
  return true;
}(), "Vulkan kernel inventory must follow identifier order");

} // namespace

const std::array<VulkanKernelIdentity, kVulkanKernelInventorySize> &
vulkan_kernel_inventory() noexcept {
  return kInventory;
}

const VulkanKernelIdentity &vulkan_kernel_identity(VulkanKernelId id) {
  const auto value = static_cast<std::uint32_t>(id);
  if (value == 0 || value > kInventory.size() ||
      static_cast<std::uint32_t>(kInventory[value - 1].id()) != value)
    throw std::invalid_argument("invalid Vulkan kernel identifier");
  return kInventory[value - 1];
}

void validate_vulkan_kernel_identity(const VulkanKernelIdentity &identity) {
  const auto &canonical = vulkan_kernel_identity(identity.id());
  if (identity != canonical || identity.revision() == 0 ||
      identity.name().empty())
    throw std::invalid_argument("non-canonical Vulkan kernel identity");
}

bool is_packed_prefill_matrix_kernel(VulkanKernelId id) noexcept {
  const auto *entry = packed_prefill_kernel(id);
  return entry && !entry->uses_converted_input();
}

bool is_int16_register_tile_kernel(VulkanKernelId id) noexcept {
  const auto *entry = packed_prefill_kernel(id);
  return entry && entry->uses_converted_input();
}

bool is_quantized_vulkan_projection_kernel(VulkanKernelId id) noexcept {
  if (packed_prefill_kernel(id))
    return true;
  switch (id) {
  case VulkanKernelId::QuantizedQ5_0Private4:
  case VulkanKernelId::QuantizedQ5_0Private8:
  case VulkanKernelId::QuantizedQ5_0Private16:
  case VulkanKernelId::QuantizedQ5_0Private32:
  case VulkanKernelId::QuantizedQ8_0Private4:
  case VulkanKernelId::QuantizedQ8_0Private8:
  case VulkanKernelId::QuantizedQ8_0Private16:
  case VulkanKernelId::QuantizedQ8_0Private32:
  case VulkanKernelId::QuantizedQ4_KInt16InputRow16:
  case VulkanKernelId::QuantizedQ6_KInt16InputRow16:
  case VulkanKernelId::QuantizedQ3_KInt16InputRow16:
  case VulkanKernelId::QuantizedQ5_0Int16InputRow16:
  case VulkanKernelId::QuantizedQ5_1Int16InputRow16:
  case VulkanKernelId::QuantizedQ5_KInt16InputRow16:
  case VulkanKernelId::QuantizedQ8_0Int16InputRow16:
  case VulkanKernelId::QuantizedIQ4_NLInt16InputDirect:
  case VulkanKernelId::QuantizedIQ4_XSInt16InputDirect:
  case VulkanKernelId::QuantizedIQ4_NLInt16InputRow1:
  case VulkanKernelId::QuantizedIQ4_XSInt16InputRow1:
  case VulkanKernelId::QuantizedIQ4_NLInt16InputRow16:
  case VulkanKernelId::QuantizedIQ4_XSInt16InputRow16:
  case VulkanKernelId::QuantizedQ4_KPrivate4:
  case VulkanKernelId::QuantizedQ4_KPrivate8:
  case VulkanKernelId::QuantizedQ4_KPrivate16:
  case VulkanKernelId::QuantizedQ4_KPrivate32:
  case VulkanKernelId::QuantizedQ5_KPrivate4:
  case VulkanKernelId::QuantizedQ5_KPrivate8:
  case VulkanKernelId::QuantizedQ5_KPrivate16:
  case VulkanKernelId::QuantizedQ5_KPrivate32:
  case VulkanKernelId::QuantizedQ5_KInt8InputDirect:
  case VulkanKernelId::QuantizedQ6_KPrivate4:
  case VulkanKernelId::QuantizedQ6_KPrivate8:
  case VulkanKernelId::QuantizedQ6_KPrivate16:
  case VulkanKernelId::QuantizedQ6_KPrivate32:
  case VulkanKernelId::QuantizedMxfp4Private4:
  case VulkanKernelId::QuantizedMxfp4Private8:
  case VulkanKernelId::QuantizedMxfp4Private16:
  case VulkanKernelId::QuantizedMxfp4Private32:
  case VulkanKernelId::QuantizedF16Private4:
  case VulkanKernelId::QuantizedF16Private8:
  case VulkanKernelId::QuantizedF16Private16:
  case VulkanKernelId::QuantizedF16Private32:
  case VulkanKernelId::QuantizedQ4_0Private4:
  case VulkanKernelId::QuantizedQ4_0Private8:
  case VulkanKernelId::QuantizedQ4_0Private16:
  case VulkanKernelId::QuantizedQ4_0Private32:
  case VulkanKernelId::QuantizedQ5_1Private4:
  case VulkanKernelId::QuantizedQ5_1Private8:
  case VulkanKernelId::QuantizedQ5_1Private16:
  case VulkanKernelId::QuantizedQ5_1Private32:
  case VulkanKernelId::QuantizedQ5_0OutputTile4BlockKLocal64:
  case VulkanKernelId::QuantizedQ5_0RowTile1OutputTile4BlockKLocal64:
  case VulkanKernelId::QuantizedQ5_0ScalarRowTile6BlockKLocal32:
  case VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal32:
  case VulkanKernelId::QuantizedQ5_0ScalarRowTile8BlockKLocal64:
  case VulkanKernelId::QuantizedQ5_0Int8InputDirect:
  case VulkanKernelId::QuantizedQ5_0Int8Local64Column2Row8:
  case VulkanKernelId::QuantizedQ5_0Int8Local32Column1Row8:
  case VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row8:
  case VulkanKernelId::QuantizedQ5_0Int8Local32Column2Row4:
  case VulkanKernelId::QuantizedQ5_0Int8Local64Column2Row4:
  case VulkanKernelId::QuantizedQ5_0Int8Local32Column1Row4:
  case VulkanKernelId::QuantizedQ5_0Int8Local64Column1Row4:
  case VulkanKernelId::QuantizedQ8_0Int8InputDirect:
  case VulkanKernelId::QuantizedQ4_0Int8InputDirect:
  case VulkanKernelId::QuantizedQ5_1Int8InputDirect:
  case VulkanKernelId::QuantizedQ6_KInt8InputDirect:
  case VulkanKernelId::QuantizedQ4_KInt8InputDirect:
  case VulkanKernelId::QuantizedMxfp4Int8InputDirect:
  case VulkanKernelId::QuantizedQ5_0Int16InputDirect:
  case VulkanKernelId::QuantizedQ8_0Int16InputDirect:
  case VulkanKernelId::QuantizedQ4_0Int16InputDirect:
  case VulkanKernelId::QuantizedQ5_1Int16InputDirect:
  case VulkanKernelId::QuantizedQ6_KInt16InputDirect:
  case VulkanKernelId::QuantizedQ4_KInt16InputDirect:
  case VulkanKernelId::QuantizedQ4_KInt16InputRow1:
  case VulkanKernelId::QuantizedQ6_KInt16InputRow1:
  case VulkanKernelId::QuantizedQ5_0Int16InputRow1:
  case VulkanKernelId::QuantizedQ8_0Int16InputRow1:
  case VulkanKernelId::QuantizedQ4_0Int16InputRow1:
  case VulkanKernelId::QuantizedQ5_1Int16InputRow1:
  case VulkanKernelId::QuantizedQ3_KInt16InputRow1:
  case VulkanKernelId::QuantizedQ5_KInt16InputRow1:
  case VulkanKernelId::QuantizedMxfp4Int16InputRow1:
  case VulkanKernelId::QuantizedQ4_KInt16InputRow1Column1:
  case VulkanKernelId::QuantizedQ6_KInt16InputRow1Column1:
  case VulkanKernelId::QuantizedQ4_KInt16InputRow1Local64:
  case VulkanKernelId::QuantizedQ6_KInt16InputRow1Local64:
  case VulkanKernelId::QuantizedQ4_KInt16InputRow1Local128:
  case VulkanKernelId::QuantizedQ6_KInt16InputRow1Local128:
  case VulkanKernelId::QuantizedQ5_KInt16InputRow1Local128:
  case VulkanKernelId::QuantizedQ4_KInt16InputRow4:
  case VulkanKernelId::QuantizedQ5_KInt16InputRow4:
  case VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64:
  case VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64:
  case VulkanKernelId::QuantizedQ4_KInt16MatrixTile16x64Local64:
  case VulkanKernelId::QuantizedQ5_KInt16MatrixTile16x64Local64:
  case VulkanKernelId::QuantizedQ6_KInt16MatrixTile16x64Local64:
  case VulkanKernelId::QuantizedQ5_KInt16InputDirect:
  case VulkanKernelId::QuantizedMxfp4Int16InputDirect:
  case VulkanKernelId::QuantizedQ5_0Int16CooperativeTile16:
  case VulkanKernelId::QuantizedQ8_0Int16CooperativeTile16:
  case VulkanKernelId::QuantizedQ4_KInt16CooperativeTile16:
  case VulkanKernelId::QuantizedQ6_KInt16CooperativeTile16:
  case VulkanKernelId::QuantizedQ5_0Int16DirectInputCooperativeTile64:
  case VulkanKernelId::QuantizedQ5_0Int16CooperativeTile64:
  case VulkanKernelId::QuantizedQ5_0Int16CooperativeRow24Tile64:
  case VulkanKernelId::QuantizedQ4_KInt16CooperativeTile64:
  case VulkanKernelId::DeviceActiveF16Gemm:
  case VulkanKernelId::DeviceActiveQ4_0Gemm:
  case VulkanKernelId::DeviceActiveQ5_0Gemm:
  case VulkanKernelId::DeviceActiveQ5_1Gemm:
  case VulkanKernelId::DeviceActiveQ8_0Gemm:
  case VulkanKernelId::DeviceActiveQ4_KGemm:
  case VulkanKernelId::DeviceActiveQ5_KGemm:
  case VulkanKernelId::DeviceActiveQ6_KGemm:
  case VulkanKernelId::DeviceActiveMxfp4Gemm:
  case VulkanKernelId::GroupedExpertF16Gemm:
  case VulkanKernelId::GroupedExpertFloat32Gemm:
  case VulkanKernelId::GroupedExpertBf16Gemm:
  case VulkanKernelId::GroupedExpertQ4_0Gemm:
  case VulkanKernelId::GroupedExpertQ5_0Gemm:
  case VulkanKernelId::GroupedExpertQ5_1Gemm:
  case VulkanKernelId::GroupedExpertQ8_0Gemm:
  case VulkanKernelId::GroupedExpertQ4_KGemm:
  case VulkanKernelId::GroupedExpertQ5_KGemm:
  case VulkanKernelId::GroupedExpertQ6_KGemm:
  case VulkanKernelId::GroupedExpertMxfp4Gemm:
  case VulkanKernelId::GroupedExpertQ4_0Int16Gemm:
  case VulkanKernelId::GroupedExpertQ5_0Int16Gemm:
  case VulkanKernelId::GroupedExpertQ5_1Int16Gemm:
  case VulkanKernelId::GroupedExpertQ8_0Int16Gemm:
  case VulkanKernelId::GroupedExpertQ4_KInt16Gemm:
  case VulkanKernelId::GroupedExpertQ5_KInt16Gemm:
  case VulkanKernelId::GroupedExpertQ6_KInt16Gemm:
  case VulkanKernelId::GroupedExpertMxfp4Int16Gemm:
  case VulkanKernelId::QuantizedQ3_KPrivate4:
  case VulkanKernelId::QuantizedQ3_KPrivate8:
  case VulkanKernelId::QuantizedQ3_KPrivate16:
  case VulkanKernelId::QuantizedQ3_KPrivate32:
  case VulkanKernelId::QuantizedQ3_KInt16InputDirect:
  case VulkanKernelId::DeviceActiveQ3_KGemm:
  case VulkanKernelId::GroupedExpertQ3_KGemm:
  case VulkanKernelId::GroupedExpertQ3_KInt16Gemm:
  case VulkanKernelId::QuantizedQ3_KInt8InputDirect:
  case VulkanKernelId::QuantizedIQ4_NLPrivate4:
  case VulkanKernelId::QuantizedIQ4_NLPrivate8:
  case VulkanKernelId::QuantizedIQ4_NLPrivate16:
  case VulkanKernelId::QuantizedIQ4_NLPrivate32:
  case VulkanKernelId::QuantizedIQ4_XSPrivate4:
  case VulkanKernelId::QuantizedIQ4_XSPrivate8:
  case VulkanKernelId::QuantizedIQ4_XSPrivate16:
  case VulkanKernelId::QuantizedIQ4_XSPrivate32:
  case VulkanKernelId::DeviceActiveIQ4_NLGemm:
  case VulkanKernelId::DeviceActiveIQ4_XSGemm:
  case VulkanKernelId::GroupedExpertIQ4_NLGemm:
  case VulkanKernelId::GroupedExpertIQ4_XSGemm:
  case VulkanKernelId::CommonFourBitPaletteGemm4:
  case VulkanKernelId::CommonFourBitPaletteGemm32:
  case VulkanKernelId::GroupedExpertFourBitPaletteGemm:
    return true;
  default:
    return false;
  }
}

const VulkanKernelIdentity &
vulkan_gemm_kernel_identity(PhysicalGemmKernelFamily family,
                            std::uint64_t physical_revision) {
  const auto id = family == PhysicalGemmKernelFamily::VulkanFloat32
                      ? VulkanKernelId::PreparedFloat32Gemm
                  : family == PhysicalGemmKernelFamily::VulkanBf16
                      ? VulkanKernelId::Bf16WeightFloat32Gemm
                      : VulkanKernelId{};
  if (id == VulkanKernelId{} || physical_revision != 1)
    throw std::invalid_argument(
        "physical GEMM family/revision has no Vulkan kernel identity");
  return vulkan_kernel_identity(id);
}

} // namespace vulformer
